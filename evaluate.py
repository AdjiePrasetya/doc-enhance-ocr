"""
Evaluasi batch: perbaiki semua citra, jalankan OCR sebelum & sesudah,
hitung CER/WER terhadap ground truth, dan lakukan uji ablasi.

Contoh:
    python evaluate.py
    python evaluate.py --lang ind
    python evaluate.py --lang ind --compare-methods
    python evaluate.py --params parameter.json --no-ablation

Struktur data yang diharapkan:
    data/input/<nama>.jpg          citra input; awalan nama sebelum "_" menentukan kelompok
                                   data (sintetis_01 -> "sintetis", foto_01 -> "foto")
    data/ground_truth/<nama>.txt   teks asli dokumen (UTF-8)
    data/reference/<nama>.png      (opsional) masker teks bersih, untuk F-measure & PSNR

Keluaran:
    output/enhanced/<nama>.png     citra hasil perbaikan
    output/comparison/<nama>.png   gambar sebelum | sesudah
    output/steps/<nama>.png        gambar semua tahapan
    output/ocr_text/<nama>/*.txt   teks hasil OCR tiap varian
    results/hasil_per_citra.csv    CER/WER per citra per varian
    results/ringkasan.csv          rata-rata CER/WER per kelompok data dan varian
    results/kualitas_citra.csv     rentang latar, persen piksel teks, F-measure, PSNR per varian
    results/ringkasan_kualitas.csv rata-rata ukuran kualitas citra per kelompok data dan varian
    results/grafik_sebelum_sesudah_<kelompok>.png
    results/grafik_ablasi_<kelompok>.png
    results/grafik_metode_<kelompok>.png   (dengan --compare-methods)

Ukuran kualitas citra dihitung tanpa Tesseract, sehingga tetap tersedia
walaupun program Tesseract belum terpasang.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from src import ocr_metrics as om  # noqa: E402
from src import quality as q  # noqa: E402
from src.pipeline import (  # noqa: E402
    OPTIONAL_STEPS, STEP_LABELS, STEP_ORDER, Params, enhance, params_from_dict, read_image, resize_to_work,
    to_grayscale, write_image,
)

ROOT = Path(__file__).resolve().parent
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

ABLATION_NAMES = {
    "illumination": "koreksi pencahayaan",
    "denoise": "reduksi noise",
    "clahe": "CLAHE",
    "sharpen": "penajaman",
    "binarize": "binarisasi",
    "deskew": "koreksi kemiringan",
}

# Warna grafik (palet kategorikal tervalidasi + tinta netral)
SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
SERIES_1, SERIES_2 = "#2a78d6", "#eb6834"
NEUTRAL_BAR = "#c3c2b7"


def dataset_of(name: str) -> str:
    """Kelompok data dari awalan nama berkas: sintetis_01 -> sintetis, foto_03 -> foto."""
    return name.split("_")[0] if "_" in name else "data"


def variants(ablation: bool, methods: bool) -> list[tuple[str, str, list[str] | None, dict, str]]:
    """(kode, label, daftar tahap aktif, parameter yang diganti, kelompok).

    Daftar tahap None = tanpa perbaikan sama sekali. Kelompok: "utama", "ablasi", "metode".
    """
    v = [("asli", "Citra asli (tanpa perbaikan)", None, {}, "utama"),
         ("lengkap", "Pipeline lengkap", STEP_ORDER, {}, "utama")]
    if ablation:
        for s in OPTIONAL_STEPS:
            v.append((f"tanpa_{s}", f"Tanpa {ABLATION_NAMES[s]}", [x for x in STEP_ORDER if x != s], {}, "ablasi"))
    if methods:
        v += [
            ("dasar_otsu", "Grayscale + Otsu saja", ["grayscale", "binarize"], {"binarize_method": "otsu"}, "metode"),
            ("noise_median", "Reduksi noise: median", STEP_ORDER, {"denoise_method": "median"}, "metode"),
            ("noise_nlm", "Reduksi noise: Non-Local Means", STEP_ORDER, {"denoise_method": "nlm"}, "metode"),
            ("biner_otsu", "Binarisasi: Otsu", STEP_ORDER, {"binarize_method": "otsu"}, "metode"),
            ("biner_gaussian", "Binarisasi: adaptive Gaussian", STEP_ORDER, {"binarize_method": "gaussian"}, "metode"),
        ]
    return v


# --------------------------------------------------------------------------- #
# Gambar
# --------------------------------------------------------------------------- #
def _style_axes_image(ax, img, title):
    ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img.ndim == 3 else img, cmap="gray", vmin=0, vmax=255)
    ax.set_title(title, fontsize=11, color=INK)
    ax.axis("off")


def _shrink(img, max_side=1400):
    s = max_side / max(img.shape[:2])
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img


def save_comparison(path: Path, before, after, title_before="Sebelum", title_after="Sesudah"):
    before, after = _shrink(before), _shrink(after)
    h, w = before.shape[:2]
    fig, axes = plt.subplots(1, 2, figsize=(12, 12 * h / (2 * w) + 0.8), facecolor=SURFACE)
    _style_axes_image(axes[0], before, title_before)
    _style_axes_image(axes[1], after, title_after)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def text_rows(stages, margin=60):
    """Rentang baris yang memuat teks (dari citra biner), agar gambar tahapan tidak didominasi ruang kosong."""
    for name in ("binarize", "deskew"):
        img = dict(stages).get(name)
        if img is not None and q.is_binary(img):
            rows = np.where((img == 0).mean(axis=1) > 0.002)[0]
            if len(rows):
                return max(rows[0] - margin, 0), min(rows[-1] + margin, img.shape[0])
    return 0, stages[0][1].shape[0]


def save_steps(path: Path, stages, info, crop: bool = False):
    cols = 4
    if crop:  # potongan daerah teks berbentuk lebar, jadi cukup 2 kolom agar tetap terbaca
        r0, r1 = text_rows(stages)
        stages = [(name, img[r0:r1]) for name, img in stages]
        cols = 2
    n = len(stages)
    rows = (n + cols - 1) // cols
    h, w = stages[0][1].shape[:2]
    fig, axes = plt.subplots(rows, cols, figsize=(16, 16 * rows * h / (cols * w) + 0.6 * rows), facecolor=SURFACE)
    axes = np.atleast_1d(axes).ravel()
    for ax, (name, img) in zip(axes, stages):
        title = STEP_LABELS.get(name, name)
        if name == "deskew" and "deskew_angle" in info:
            title += f" ({info['deskew_angle']:+.1f}°)"
        _style_axes_image(ax, _shrink(img, 900), title)
    for ax in axes[n:]:
        ax.axis("off")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(fig)


def _style_chart(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9, length=0)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def chart_before_after(df: pd.DataFrame, path: Path, title="CER sebelum vs sesudah perbaikan"):
    d = df[df["varian"].isin(["asli", "lengkap"])].pivot(index="citra", columns="varian", values="cer") * 100
    if d.empty:
        return
    x = range(len(d))
    width = 0.38
    fig, ax = plt.subplots(figsize=(max(7.5, 1.1 * len(d) + 2), 4.4), facecolor=SURFACE)
    _style_chart(ax)
    b1 = ax.bar([i - width / 2 for i in x], d["asli"], width, color=SERIES_1, edgecolor=SURFACE, linewidth=1.5, label="Sebelum (citra asli)")
    b2 = ax.bar([i + width / 2 for i in x], d["lengkap"], width, color=SERIES_2, edgecolor=SURFACE, linewidth=1.5, label="Sesudah (pipeline lengkap)")
    if len(d) <= 8:  # label angka hanya kalau tidak terlalu padat
        for bars in (b1, b2):
            ax.bar_label(bars, fmt="%.1f", fontsize=8, color=INK2, padding=2)
    ax.set_xticks(list(x), d.index, rotation=30 if len(d) > 5 else 0, ha="right" if len(d) > 5 else "center")
    ax.set_ylabel("CER (%)", color=INK2)
    ax.set_ylim(0, max(d.values.max() * 1.15, 1))
    ax.set_title(title, fontsize=11, color=INK, loc="left", pad=26)
    ax.text(0, 1.03, "Lebih rendah = lebih baik", transform=ax.transAxes, fontsize=9, color=INK2)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK2, loc="lower right", bbox_to_anchor=(1, 1.0), ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def chart_ablation(summary: pd.DataFrame, path: Path, title="Uji ablasi: pengaruh tiap tahap terhadap CER"):
    s = summary.iloc[::-1]  # urutan dari atas: asli, lengkap, varian lain
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(s) + 1.2), facecolor=SURFACE)
    _style_chart(ax)
    ax.yaxis.grid(False)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    colors = [NEUTRAL_BAR if v == "asli" else SERIES_1 for v in s["varian"]]
    bars = ax.barh(s["label"], s["cer_rata2"] * 100, color=colors, edgecolor=SURFACE, linewidth=1.5, height=0.6)
    ax.bar_label(bars, fmt="%.1f%%", fontsize=8, color=INK2, padding=3)
    ax.set_xlabel("Rata-rata CER (%)", color=INK2)
    ax.set_title(title, fontsize=11, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def quality_row(name, code, label, group, out, binary, params, reference) -> dict:
    """Ukuran kualitas citra satu varian. binary = citra biner sebelum koreksi kemiringan (bisa None)."""
    row = {"citra": name, "dataset": dataset_of(name), "varian": code, "label": label, "kelompok": group,
           "rentang_latar": q.background_range(out, params.illum_kernel, params.illum_blur),
           "persen_hitam": q.dark_percent(out)}
    if reference is not None and binary is not None:
        row.update(q.binarization_scores(binary, reference))
    return row


def main():
    ap = argparse.ArgumentParser(description="Evaluasi perbaikan citra dokumen untuk OCR")
    ap.add_argument("--input", default=ROOT / "data" / "input", type=Path)
    ap.add_argument("--gt", default=ROOT / "data" / "ground_truth", type=Path)
    ap.add_argument("--reference", default=ROOT / "data" / "reference", type=Path,
                    help="folder masker teks bersih (opsional, untuk F-measure dan PSNR)")
    ap.add_argument("--output", default=ROOT / "output", type=Path)
    ap.add_argument("--results", default=ROOT / "results", type=Path)
    ap.add_argument("--params", type=Path, help="file JSON parameter (bisa diunduh dari aplikasi GUI)")
    ap.add_argument("--lang", default="eng", help="bahasa Tesseract, mis. eng, ind, ind+eng")
    ap.add_argument("--psm", default=3, type=int, help="page segmentation mode Tesseract")
    ap.add_argument("--tesseract", help="path tesseract.exe kalau tidak terdeteksi otomatis")
    ap.add_argument("--no-ablation", action="store_true", help="lewati uji ablasi (lebih cepat)")
    ap.add_argument("--compare-methods", action="store_true",
                    help="bandingkan metode alternatif (median/NLM, Otsu/Gaussian) dan pembanding grayscale + Otsu")
    ap.add_argument("--ignore-case", action="store_true", help="abaikan huruf besar/kecil saat menghitung CER/WER")
    args = ap.parse_args()

    params = params_from_dict(json.loads(args.params.read_text(encoding="utf-8"))) if args.params else Params()
    images = sorted(p for p in args.input.glob("*") if p.suffix.lower() in IMG_EXT)
    if not images:
        sys.exit(f"Tidak ada citra di {args.input}")

    ocr_ok, msg = om.setup_tesseract(args.tesseract)
    print(("[OK] " if ocr_ok else "[!] ") + msg)
    if not ocr_ok:
        print("    -> Citra hasil, gambar perbandingan, dan ukuran kualitas citra tetap dibuat, "
              "tetapi evaluasi OCR dilewati.\n")

    var_list = variants(not args.no_ablation, args.compare_methods)
    rows, qrows = [], []
    for path in images:
        name = path.stem
        print(f"- {path.name}")
        img = read_image(path)

        full = enhance(img, params)
        write_image(args.output / "enhanced" / f"{name}.png", full.output)
        save_steps(args.output / "steps" / f"{name}.png", full.stages, full.info)
        save_steps(args.output / "steps_crop" / f"{name}.png", full.stages, full.info, crop=True)

        gt_path = args.gt / f"{name}.txt"
        gt = gt_path.read_text(encoding="utf-8-sig") if gt_path.exists() else None
        if ocr_ok and gt is None:
            print(f"    (ground truth {gt_path.name} tidak ada -> hanya simpan teks OCR, tanpa CER/WER)")
        ref_path = args.reference / f"{name}.png"
        reference = read_image(ref_path) if ref_path.exists() else None
        if reference is not None:
            qrows.append({"citra": name, "dataset": dataset_of(name), "varian": "referensi", "label": "Referensi (teks bersih)",
                          "kelompok": "utama", "persen_hitam": q.dark_percent(reference)})

        cer_title = {}
        for code, label, steps, override, group in var_list:
            if steps is None:  # citra asli: OCR pada file asli, ukuran kualitas pada ukuran kerja
                ocr_input = img
                work = to_grayscale(resize_to_work(img, params.work_max_side)[0])
                out = work
                binary = np.where(q.text_mask(work), 0, 255).astype(np.uint8)  # Otsu, seperti bawaan Tesseract
            else:
                res = full if code == "lengkap" else enhance(img, replace(params, **override), steps)
                ocr_input = out = res.output
                binary = dict(res.stages).get("binarize")
            qrows.append(quality_row(name, code, label, group, out, binary, params, reference))

            if not ocr_ok or (gt is None and code not in ("asli", "lengkap")):
                continue
            text = om.run_ocr(ocr_input, lang=args.lang, psm=args.psm)
            txt_path = args.output / "ocr_text" / name / f"{code}.txt"
            txt_path.parent.mkdir(parents=True, exist_ok=True)
            txt_path.write_text(text, encoding="utf-8")
            if gt is not None:
                c, w = om.cer(gt, text, args.ignore_case), om.wer(gt, text, args.ignore_case)
                rows.append({"citra": name, "dataset": dataset_of(name), "varian": code, "label": label, "kelompok": group, "cer": c, "wer": w,
                             "jumlah_karakter": len(om.normalize_text(gt))})
                cer_title[code] = f"  |  CER {c * 100:.1f}%"
                print(f"    {label:<32} CER {c * 100:6.2f}%   WER {w * 100:6.2f}%")

        save_comparison(
            args.output / "comparison" / f"{name}.png", img, full.output,
            "Sebelum" + cer_title.get("asli", ""), "Sesudah" + cer_title.get("lengkap", ""),
        )

    args.results.mkdir(parents=True, exist_ok=True)
    order = ["referensi"] + [v[0] for v in var_list]

    qdf = pd.DataFrame(qrows)
    qdf.to_csv(args.results / "kualitas_citra.csv", index=False)
    metric_cols = [c for c in ("rentang_latar", "persen_hitam", "f_measure", "presisi", "recall", "psnr") if c in qdf]
    rank = {o: i for i, o in enumerate(order)}
    by_order = lambda c: c.map(rank) if c.name == "varian" else c  # noqa: E731
    qsum = (qdf.groupby(["dataset", "varian", "label"], as_index=False)[metric_cols].mean()
            .sort_values(["dataset", "varian"], key=by_order, kind="stable"))
    qsum.to_csv(args.results / "ringkasan_kualitas.csv", index=False)
    print("\nRingkasan kualitas citra (rata-rata):")
    print(qsum.round(2).to_string(index=False))

    if not rows:
        print(f"\nSelesai. Hasil tersimpan di {args.output} dan {args.results}")
        return

    df = pd.DataFrame(rows)
    df.to_csv(args.results / "hasil_per_citra.csv", index=False)
    summary = (
        df.groupby(["dataset", "varian", "label", "kelompok"], as_index=False)
        .agg(cer_rata2=("cer", "mean"), wer_rata2=("wer", "mean"), jumlah_citra=("citra", "count"))
        .sort_values(["dataset", "varian"], key=by_order, kind="stable")
    )
    summary.to_csv(args.results / "ringkasan.csv", index=False)

    for ds, sub in summary.groupby("dataset", sort=False):
        note = "" if ds == "sintetis" else f" ({ds})"
        chart_before_after(df[df["dataset"] == ds], args.results / f"grafik_sebelum_sesudah_{ds}.png",
                           title="CER sebelum vs sesudah perbaikan" + note)
        if not args.no_ablation:
            chart_ablation(sub[sub["kelompok"] != "metode"], args.results / f"grafik_ablasi_{ds}.png",
                           title="Uji ablasi: pengaruh tiap tahap terhadap CER" + note)
        if args.compare_methods:
            chart_ablation(sub[sub["kelompok"] != "ablasi"], args.results / f"grafik_metode_{ds}.png",
                           title="Perbandingan metode: rata-rata CER" + note)

        print(f"\nRingkasan rata-rata, kelompok data '{ds}':")
        print(sub.drop(columns=["dataset", "kelompok"]).assign(
            cer_rata2=lambda d: (d.cer_rata2 * 100).round(2),
            wer_rata2=lambda d: (d.wer_rata2 * 100).round(2)).to_string(index=False))
        s = sub.set_index("varian")
        if {"asli", "lengkap"} <= set(s.index):
            b, a = s.loc["asli", "cer_rata2"] * 100, s.loc["lengkap", "cer_rata2"] * 100
            print(f"=> Rata-rata CER: {b:.2f}% -> {a:.2f}% (selisih {b - a:.2f} poin persentase)")
    print(f"\nHasil tersimpan di {args.output} dan {args.results}")


if __name__ == "__main__":
    main()
