"""
Evaluasi batch: perbaiki semua citra, jalankan OCR sebelum & sesudah,
hitung CER/WER terhadap ground truth, dan lakukan uji ablasi.

Contoh:
    python evaluate.py
    python evaluate.py --lang ind
    python evaluate.py --params parameter.json --no-ablation

Struktur data yang diharapkan:
    data/input/<nama>.jpg          citra input (foto dokumen)
    data/ground_truth/<nama>.txt   teks asli yang diketik manual (UTF-8)

Keluaran:
    output/enhanced/<nama>.png     citra hasil perbaikan
    output/comparison/<nama>.png   gambar sebelum | sesudah
    output/steps/<nama>.png        gambar semua tahapan
    output/ocr_text/<nama>/*.txt   teks hasil OCR tiap varian
    results/hasil_per_citra.csv    CER/WER per citra per varian
    results/ringkasan.csv          rata-rata CER/WER per varian
    results/grafik_sebelum_sesudah.png
    results/grafik_ablasi.png
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from src import ocr_metrics as om  # noqa: E402
from src.pipeline import (  # noqa: E402
    OPTIONAL_STEPS, STEP_LABELS, STEP_ORDER, Params, enhance, params_from_dict, read_image, write_image,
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


def variants(ablation: bool) -> list[tuple[str, str, list[str] | None]]:
    """(kode, label, daftar tahap aktif). None = tanpa perbaikan sama sekali."""
    v = [("asli", "Citra asli (tanpa perbaikan)", None), ("lengkap", "Pipeline lengkap", STEP_ORDER)]
    if ablation:
        for s in OPTIONAL_STEPS:
            v.append((f"tanpa_{s}", f"Tanpa {ABLATION_NAMES[s]}", [x for x in STEP_ORDER if x != s]))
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


def save_steps(path: Path, stages, info):
    n = len(stages)
    cols = 4
    rows = (n + cols - 1) // cols
    h, w = stages[0][1].shape[:2]
    fig, axes = plt.subplots(rows, cols, figsize=(16, 16 * rows * h / (cols * w) + 0.6 * rows), facecolor=SURFACE)
    axes = axes.ravel()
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


def chart_before_after(df: pd.DataFrame, path: Path):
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
    ax.set_title("CER sebelum vs sesudah perbaikan", fontsize=11, color=INK, loc="left", pad=26)
    ax.text(0, 1.03, "Lebih rendah = lebih baik", transform=ax.transAxes, fontsize=9, color=INK2)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK2, loc="lower right", bbox_to_anchor=(1, 1.0), ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def chart_ablation(summary: pd.DataFrame, path: Path):
    s = summary.iloc[::-1]  # urutan dari atas: asli, lengkap, tanpa_...
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(s) + 1.2), facecolor=SURFACE)
    _style_chart(ax)
    ax.yaxis.grid(False)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    colors = [NEUTRAL_BAR if v == "asli" else SERIES_1 for v in s["varian"]]
    bars = ax.barh(s["label"], s["cer_rata2"] * 100, color=colors, edgecolor=SURFACE, linewidth=1.5, height=0.6)
    ax.bar_label(bars, fmt="%.1f%%", fontsize=8, color=INK2, padding=3)
    ax.set_xlabel("Rata-rata CER (%)", color=INK2)
    ax.set_title("Uji ablasi: pengaruh tiap tahap terhadap CER", fontsize=11, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="Evaluasi perbaikan citra dokumen untuk OCR")
    ap.add_argument("--input", default=ROOT / "data" / "input", type=Path)
    ap.add_argument("--gt", default=ROOT / "data" / "ground_truth", type=Path)
    ap.add_argument("--output", default=ROOT / "output", type=Path)
    ap.add_argument("--results", default=ROOT / "results", type=Path)
    ap.add_argument("--params", type=Path, help="file JSON parameter (bisa diunduh dari aplikasi GUI)")
    ap.add_argument("--lang", default="eng", help="bahasa Tesseract, mis. eng, ind, ind+eng")
    ap.add_argument("--psm", default=3, type=int, help="page segmentation mode Tesseract")
    ap.add_argument("--tesseract", help="path tesseract.exe kalau tidak terdeteksi otomatis")
    ap.add_argument("--no-ablation", action="store_true", help="lewati uji ablasi (lebih cepat)")
    ap.add_argument("--ignore-case", action="store_true", help="abaikan huruf besar/kecil saat menghitung CER/WER")
    args = ap.parse_args()

    params = params_from_dict(json.loads(args.params.read_text(encoding="utf-8"))) if args.params else Params()
    images = sorted(p for p in args.input.glob("*") if p.suffix.lower() in IMG_EXT)
    if not images:
        sys.exit(f"Tidak ada citra di {args.input}")

    ocr_ok, msg = om.setup_tesseract(args.tesseract)
    print(("[OK] " if ocr_ok else "[!] ") + msg)
    if not ocr_ok:
        print("    -> Citra hasil & gambar perbandingan tetap dibuat, tetapi evaluasi OCR dilewati.\n")

    var_list = variants(not args.no_ablation)
    rows = []
    for path in images:
        name = path.stem
        print(f"- {path.name}")
        img = read_image(path)

        full = enhance(img, params)
        write_image(args.output / "enhanced" / f"{name}.png", full.output)
        save_steps(args.output / "steps" / f"{name}.png", full.stages, full.info)

        gt_path = args.gt / f"{name}.txt"
        gt = gt_path.read_text(encoding="utf-8-sig") if gt_path.exists() else None
        if ocr_ok and gt is None:
            print(f"    (ground truth {gt_path.name} tidak ada -> hanya simpan teks OCR, tanpa CER/WER)")

        cer_title = {}
        if ocr_ok:
            for code, label, steps in var_list:
                if gt is None and code not in ("asli", "lengkap"):
                    continue
                out = img if steps is None else (full.output if code == "lengkap" else enhance(img, params, steps).output)
                text = om.run_ocr(out, lang=args.lang, psm=args.psm)
                txt_path = args.output / "ocr_text" / name / f"{code}.txt"
                txt_path.parent.mkdir(parents=True, exist_ok=True)
                txt_path.write_text(text, encoding="utf-8")
                if gt is not None:
                    c, w = om.cer(gt, text, args.ignore_case), om.wer(gt, text, args.ignore_case)
                    rows.append({"citra": name, "varian": code, "label": label, "cer": c, "wer": w,
                                 "jumlah_karakter": len(om.normalize_text(gt))})
                    cer_title[code] = f"  |  CER {c * 100:.1f}%"
                    print(f"    {label:<32} CER {c * 100:6.2f}%   WER {w * 100:6.2f}%")

        save_comparison(
            args.output / "comparison" / f"{name}.png", img, full.output,
            "Sebelum" + cer_title.get("asli", ""), "Sesudah" + cer_title.get("lengkap", ""),
        )

    if not rows:
        print(f"\nSelesai. Citra hasil tersimpan di {args.output}")
        return

    args.results.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(args.results / "hasil_per_citra.csv", index=False)

    order = [v[0] for v in var_list]
    summary = (
        df.groupby(["varian", "label"], as_index=False)
        .agg(cer_rata2=("cer", "mean"), wer_rata2=("wer", "mean"), jumlah_citra=("citra", "count"))
        .set_index("varian").loc[[o for o in order if o in set(df["varian"])]].reset_index()
    )
    summary.to_csv(args.results / "ringkasan.csv", index=False)

    chart_before_after(df, args.results / "grafik_sebelum_sesudah.png")
    if not args.no_ablation:
        chart_ablation(summary, args.results / "grafik_ablasi.png")

    print("\nRingkasan rata-rata:")
    print(summary.assign(cer_rata2=lambda d: (d.cer_rata2 * 100).round(2),
                         wer_rata2=lambda d: (d.wer_rata2 * 100).round(2)).to_string(index=False))
    s = summary.set_index("varian")
    if {"asli", "lengkap"} <= set(s.index):
        b, a = s.loc["asli", "cer_rata2"] * 100, s.loc["lengkap", "cer_rata2"] * 100
        print(f"\n=> Rata-rata CER: {b:.2f}% -> {a:.2f}% (turun {b - a:.2f} poin persentase)")
    print(f"\nHasil tersimpan di {args.output} dan {args.results}")


if __name__ == "__main__":
    main()
