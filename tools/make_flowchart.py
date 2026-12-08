"""
Gambar diagram alir proses pengolahan citra -> docs/diagram_alir.png

Jalankan:  python tools/make_flowchart.py
Kalau tahapan di pipeline diubah, ubah juga daftar MAIN di bawah lalu jalankan ulang.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "docs" / "diagram_alir.png"

INK, INK2 = "#0b0b0b", "#52514e"
FILL_PROCESS, FILL_DATA, FILL_TERM = "#ffffff", "#f0efec", "#e1e0d9"
GROUP_FILL, GROUP_EDGE = "#eef4fc", "#86b6ef"

CX, W, H = 4.0, 4.6, 0.95   # kolom utama: pusat-x, lebar, tinggi kotak
SIDE_X = 7.6                # kolom samping (jalur citra asli & ground truth)
GAP = 1.4

# (jenis, judul, keterangan)  jenis: term = mulai/selesai, data = input/output, proc = proses
MAIN = [
    ("term", "Mulai", ""),
    ("data", "Citra input", "foto dokumen"),
    ("proc", "1. Konversi grayscale", "sisi terpanjang ≤ 2000 px, BGR → keabuan"),
    ("proc", "2. Koreksi pencahayaan", "closing + median, citra ÷ latar"),
    ("proc", "3. Reduksi noise", "bilateral filter"),
    ("proc", "4. Peningkatan kontras", "CLAHE"),
    ("proc", "5. Penajaman", "unsharp masking"),
    ("proc", "6. Binarisasi adaptif", "metode Sauvola"),
    ("proc", "7. Koreksi kemiringan", "projection profile"),
    ("data", "Citra hasil perbaikan", ""),
    ("proc", "OCR Tesseract", "pada citra asli dan citra hasil"),
    ("proc", "Hitung CER & WER", "dibandingkan dengan ground truth"),
    ("data", "Perbandingan sebelum–sesudah", "citra, teks OCR, grafik, tabel"),
    ("term", "Selesai", ""),
]
FIRST_STEP, LAST_STEP = 2, 8      # indeks MAIN yang masuk kotak "Sistem perbaikan citra"
IDX_INPUT, IDX_OCR, IDX_METRIC = 1, 10, 11


def draw_node(ax, kind, title, note, x, y, w=W, h=H):
    if kind == "term":
        w, h = 2.4, 0.7
        patch = FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.35",
                               fc=FILL_TERM, ec=INK2, lw=1.2)
    elif kind == "data":
        s = 0.25
        patch = Polygon([(x - w / 2 + s, y + h / 2), (x + w / 2 + s, y + h / 2),
                         (x + w / 2 - s, y - h / 2), (x - w / 2 - s, y - h / 2)],
                        closed=True, fc=FILL_DATA, ec=INK2, lw=1.2)
    else:
        patch = Rectangle((x - w / 2, y - h / 2), w, h, fc=FILL_PROCESS, ec=INK2, lw=1.2)
    ax.add_patch(patch)
    if note:
        ax.text(x, y + 0.14, title, ha="center", va="center", fontsize=10, fontweight="bold", color=INK)
        ax.text(x, y - 0.2, note, ha="center", va="center", fontsize=8.3, color=INK2)
    else:
        ax.text(x, y, title, ha="center", va="center", fontsize=10, fontweight="bold", color=INK)
    return (w, h) if kind != "term" else (2.4, 0.7)


def arrow(ax, x1, y1, x2, y2, style="-|>", ls="-"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle=style, color=INK2, lw=1.2, linestyle=ls, shrinkA=0, shrinkB=0))


def main():
    n = len(MAIN)
    top = n * GAP
    ys = [top - i * GAP for i in range(n)]

    fig, ax = plt.subplots(figsize=(7.4, 0.78 * n + 0.6))
    ax.set_xlim(0, 10.2)
    ax.set_ylim(ys[-1] - 0.8, top + 1.0)
    ax.axis("off")

    ax.text(5.1, top + 0.75, "Diagram Alir Sistem Perbaikan Citra Dokumen untuk OCR",
            ha="center", fontsize=12, fontweight="bold", color=INK)

    # Kotak kelompok tahapan perbaikan citra
    g_top, g_bot = ys[FIRST_STEP] + H / 2 + 0.3, ys[LAST_STEP] - H / 2 - 0.3
    ax.add_patch(Rectangle((CX - W / 2 - 0.45, g_bot), W + 0.9, g_top - g_bot,
                           fc=GROUP_FILL, ec=GROUP_EDGE, lw=1.2, ls="--", zorder=0))
    ax.text(CX - W / 2 - 0.7, (g_top + g_bot) / 2, "Sistem perbaikan citra", rotation=90,
            ha="center", va="center", fontsize=9.5, color=INK2, fontstyle="italic")

    sizes = [draw_node(ax, k, t, nt, CX, y) for (k, t, nt), y in zip(MAIN, ys)]
    for i in range(n - 1):
        arrow(ax, CX, ys[i] - sizes[i][1] / 2, CX, ys[i + 1] + sizes[i + 1][1] / 2)

    # Jalur samping: citra asli langsung ke OCR (sebagai pembanding "sebelum")
    y_in, y_ocr = ys[IDX_INPUT], ys[IDX_OCR]
    ax.plot([CX + W / 2 + 0.25, SIDE_X, SIDE_X], [y_in, y_in, y_ocr + 0.0], color=INK2, lw=1.2, ls="--")
    arrow(ax, SIDE_X, y_ocr, CX + W / 2, y_ocr, ls="--")
    ax.text(SIDE_X + 0.2, (y_in + y_ocr) / 2, "citra asli tanpa perbaikan (pembanding)",
            rotation=-90, ha="center", va="center", fontsize=8.5, color=INK2)

    # Ground truth masuk ke perhitungan metrik
    y_m = ys[IDX_METRIC]
    gx = SIDE_X + 0.8
    draw_node(ax, "data", "Ground truth", "teks asli dokumen", gx, y_m - 1.0, w=2.6)
    ax.plot([gx, gx], [y_m - 1.0 + H / 2, y_m], color=INK2, lw=1.2)
    arrow(ax, gx, y_m, CX + W / 2, y_m)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=200, bbox_inches="tight", facecolor="white")
    print(f"Tersimpan: {OUT}")


if __name__ == "__main__":
    main()
