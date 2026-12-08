"""
Buat citra dokumen SINTETIS yang sengaja dirusak (bayangan, kontras rendah,
noise, buram, miring) beserta ground truth-nya.

Citra sintetis berperan sebagai eksperimen terkontrol: teks aslinya diketahui
pasti, dan citra bersihnya tersedia sebagai referensi tingkat piksel.

Keluaran:
    data/input/sintetis_XX.jpg         citra rusak (input pipeline)
    data/ground_truth/sintetis_XX.txt  teks asli
    data/reference/sintetis_XX.png     masker teks bersih (teks hitam, latar putih)
                                       dengan kemiringan yang sama dengan citra input

Jalankan:
    python tools/make_sample.py                   # buat semuanya
    python tools/make_sample.py --reference-only  # hanya masker referensi
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
IN_DIR, GT_DIR, REF_DIR = ROOT / "data" / "input", ROOT / "data" / "ground_truth", ROOT / "data" / "reference"

TEXTS = [
    "Pengolahan citra digital adalah bidang ilmu yang mempelajari cara memperbaiki dan menganalisis "
    "gambar menggunakan komputer. Salah satu penerapannya adalah pengenalan karakter optik atau OCR, "
    "yaitu proses mengubah tulisan pada gambar menjadi teks yang dapat diedit. Kualitas foto dokumen "
    "sangat memengaruhi hasil OCR. Bayangan, pencahayaan yang tidak merata, dan noise dapat membuat "
    "huruf sulit dikenali oleh mesin.",
    "Pada praktikum minggu ketujuh, mahasiswa diminta memotret halaman buku menggunakan kamera ponsel. "
    "Setiap kelompok terdiri atas tiga orang dan wajib mengumpulkan laporan paling lambat tanggal "
    "15 Desember 2026. Nilai akhir dihitung dari 40% tugas, 30% ujian tengah semester, dan 30% ujian "
    "akhir semester. Pertanyaan dapat dikirim melalui grup kelas sebelum pukul 21.00 WIB.",
    "Struk Belanja Toko Sumber Rejeki\nTanggal: 01-12-2026  Kasir: Rina\n"
    "Beras premium 5 kg        Rp 72.500\nMinyak goreng 2 liter     Rp 36.000\n"
    "Gula pasir 1 kg           Rp 17.500\nTelur ayam 1 kg           Rp 29.000\n"
    "Total belanja             Rp 155.000\nTunai                     Rp 200.000\n"
    "Kembalian                 Rp 45.000\nTerima kasih atas kunjungan Anda",
]

# (sudut miring, sigma blur, jenis bayangan, kontras, sigma noise, kualitas JPEG)
DEGRADATIONS = [
    (1.5, 0.9, "linear", 0.55, 10, 70),
    (-4.0, 1.4, "blob", 0.50, 8, 60),
    (2.5, 1.1, "corner", 0.45, 14, 55),
]


def wrap_lines(text, font, max_w, draw):
    lines = []
    for para in text.split("\n"):
        cur = ""
        for word in para.split():
            trial = f"{cur} {word}".strip()
            if draw.textlength(trial, font=font) <= max_w:
                cur = trial
            else:
                lines.append(cur)
                cur = word
        lines.append(cur)
    return lines


def render(text, mono=False, size=(1200, 1600)):
    w, h = size
    font_path = "C:/Windows/Fonts/consola.ttf" if mono else "C:/Windows/Fonts/arial.ttf"
    try:
        font = ImageFont.truetype(font_path, 30)
    except OSError:
        font = ImageFont.load_default(30)
    img = Image.new("L", size, 240)
    draw = ImageDraw.Draw(img)
    lines = wrap_lines(text, font, w - 200, draw)
    y = 140
    for line in lines:
        draw.text((100, y), line, font=font, fill=25)
        y += 46
    return np.asarray(img, dtype=np.float32) / 255.0, "\n".join(lines)


def shading(kind, h, w, rng):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    if kind == "linear":
        return 1.0 - 0.55 * (xx / w * 0.6 + yy / h * 0.4)
    if kind == "blob":  # bayangan tangan/ponsel di tengah-kanan
        cx, cy = w * 0.62, h * 0.2
        d = np.exp(-(((xx - cx) / (w * 0.28)) ** 2 + ((yy - cy) / (h * 0.18)) ** 2))
        return 1.0 - 0.6 * d
    # "corner": pojok kiri atas gelap + vignette
    d = np.sqrt((xx / w) ** 2 + (yy / h) ** 2) / np.sqrt(2)
    vign = 1 - 0.25 * (((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2) / 2
    return (0.35 + 0.65 * d) * vign


def degrade(clean, angle, blur, shade, contrast, noise, quality, rng):
    h, w = clean.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    x = cv2.warpAffine(clean, m, (w, h), flags=cv2.INTER_CUBIC, borderValue=240 / 255)
    x = cv2.GaussianBlur(x, (0, 0), blur)
    x = x * shading(shade, h, w, rng)
    x = 0.5 - contrast / 2 + contrast * x          # kompres kontras
    x = x + rng.normal(0, noise / 255, x.shape)    # noise sensor
    x = np.clip(x, 0, 1)
    bgr = np.stack([x * 0.88, x * 0.97, x * 1.0], axis=-1)  # rona kertas kekuningan
    bgr = (np.clip(bgr, 0, 1) * 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf


def reference_mask(clean, angle):
    """Masker teks bersih: diputar sama seperti citra rusak, tanpa blur/bayangan/noise."""
    h, w = clean.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    x = cv2.warpAffine(clean, m, (w, h), flags=cv2.INTER_CUBIC, borderValue=240 / 255)
    mid = (240 + 25) / 2 / 255  # tengah-tengah nilai latar (240) dan teks (25)
    return np.where(x < mid, 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(description="Buat citra dokumen sintetis")
    ap.add_argument("--reference-only", action="store_true",
                    help="hanya tulis masker referensi; citra input dan ground truth tidak disentuh")
    args = ap.parse_args()

    rng = np.random.default_rng(42)
    for d in (IN_DIR, GT_DIR, REF_DIR):
        d.mkdir(parents=True, exist_ok=True)
    for i, (text, deg) in enumerate(zip(TEXTS, DEGRADATIONS), 1):
        clean, gt = render(text, mono=(i == 3))
        name = f"sintetis_{i:02d}"
        cv2.imencode(".png", reference_mask(clean, deg[0]))[1].tofile(str(REF_DIR / f"{name}.png"))
        if args.reference_only:
            print(f"Tersimpan: data/reference/{name}.png")
            continue
        buf = degrade(clean, *deg, rng)
        buf.tofile(str(IN_DIR / f"{name}.jpg"))
        (GT_DIR / f"{name}.txt").write_text(gt + "\n", encoding="utf-8")
        print(f"Tersimpan: data/input/{name}.jpg, data/ground_truth/{name}.txt, data/reference/{name}.png")


if __name__ == "__main__":
    main()
