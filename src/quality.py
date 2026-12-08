"""
Ukuran kualitas citra untuk membuktikan tujuan visual (1) dan pemulihan (5).

Tanpa referensi (bisa dipakai pada foto asli):
    rentang_latar  = persentil ke-98 dikurangi persentil ke-2 dari estimasi latar
                     (closing morfologi + median, sama dengan tahap 2). Makin kecil,
                     makin rata pencahayaannya; 0 = latar rata sempurna.
    persen_hitam   = persentase piksel yang tergolong teks. Citra biner dihitung
                     langsung, citra keabuan dibinarisasi dulu dengan Otsu (cara
                     yang juga dipakai Tesseract secara bawaan).

Dengan referensi (citra sintetis, karena teks bersihnya diketahui):
    F-measure dan PSNR antara citra biner hasil dan masker teks bersih, seperti
    pada kompetisi binarisasi dokumen DIBCO. Teks = 0 (hitam), latar = 255.
"""

from __future__ import annotations

import cv2
import numpy as np

from .pipeline import estimate_background, to_grayscale


def is_binary(img: np.ndarray) -> bool:
    return img.ndim == 2 and bool(np.isin(img, (0, 255)).all())


def text_mask(img: np.ndarray) -> np.ndarray:
    """Masker boolean piksel teks (True = teks)."""
    gray = to_grayscale(img)
    if is_binary(gray):
        return gray == 0
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return bw == 0


def background_range(img: np.ndarray, kernel: int = 25, blur: int = 31) -> float:
    bg = estimate_background(to_grayscale(img), kernel, blur)
    lo, hi = np.percentile(bg, [2, 98])
    return float(hi - lo)


def dark_percent(img: np.ndarray) -> float:
    return float(text_mask(img).mean() * 100)


def binarization_scores(result: np.ndarray, reference: np.ndarray) -> dict:
    """F-measure, presisi, recall (persen) dan PSNR (dB) citra biner terhadap referensi."""
    if reference.shape[:2] != result.shape[:2]:
        reference = cv2.resize(reference, (result.shape[1], result.shape[0]), interpolation=cv2.INTER_NEAREST)
    pred, ref = text_mask(result), text_mask(reference)
    tp = np.logical_and(pred, ref).sum()
    precision = tp / pred.sum() if pred.sum() else 0.0
    recall = tp / ref.sum() if ref.sum() else 0.0
    f = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    mse = np.mean(pred != ref)  # citra biner bernilai 0/1
    psnr = 10 * np.log10(1 / mse) if mse > 0 else float("inf")
    return {"f_measure": f * 100, "presisi": precision * 100, "recall": recall * 100, "psnr": psnr}
