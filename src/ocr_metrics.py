"""
OCR (Tesseract) dan metrik evaluasi CER / WER.

CER (Character Error Rate) = jarak edit level karakter / jumlah karakter teks asli
WER (Word Error Rate)      = jarak edit level kata     / jumlah kata teks asli

Jarak edit (Levenshtein) = jumlah minimum sisip + hapus + ganti agar hasil OCR
sama dengan teks asli. Makin kecil CER/WER, makin akurat OCR-nya.
"""

from __future__ import annotations

import os
import re
import shutil
from pathlib import Path

import numpy as np

try:
    import pytesseract
except ImportError:  # pytesseract belum dipasang
    pytesseract = None

try:
    from rapidfuzz.distance import Levenshtein as _rf_lev
except ImportError:  # rapidfuzz opsional, hanya untuk mempercepat
    _rf_lev = None

# Tesseract portabel di dalam folder proyek (lihat README, bagian Instalasi)
_PROJECT_TESSERACT = Path(__file__).resolve().parents[1] / ".tesseract" / "tesseract.exe"

# Lokasi umum tesseract.exe di Windows (installer UB Mannheim)
_WINDOWS_CANDIDATES = [
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    os.path.expandvars(r"%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe"),
]


# --------------------------------------------------------------------------- #
# Tesseract
# --------------------------------------------------------------------------- #
def setup_tesseract(cmd: str | None = None) -> tuple[bool, str]:
    """Cari tesseract.exe dan pasang ke pytesseract. Return (siap?, pesan)."""
    if pytesseract is None:
        return False, "Paket 'pytesseract' belum terpasang (pip install pytesseract)."

    candidates = [cmd, os.environ.get("TESSERACT_CMD"), str(_PROJECT_TESSERACT), shutil.which("tesseract"),
                  *_WINDOWS_CANDIDATES]
    for c in candidates:
        if c and Path(c).exists():
            pytesseract.pytesseract.tesseract_cmd = c
            try:
                ver = pytesseract.get_tesseract_version()
            except Exception as e:  # noqa: BLE001
                return False, f"Tesseract ditemukan di {c} tetapi gagal dijalankan: {e}"
            return True, f"Tesseract {ver} ({c})"
    return False, (
        "Program Tesseract OCR belum terpasang. Pasang dari "
        "https://github.com/UB-Mannheim/tesseract/wiki atau set variabel TESSERACT_CMD."
    )


def available_languages() -> list[str]:
    if pytesseract is None:
        return []
    try:
        return sorted(pytesseract.get_languages(config=""))
    except Exception:  # noqa: BLE001
        return []


def run_ocr(img: np.ndarray, lang: str = "eng", psm: int = 3) -> str:
    """Jalankan OCR. img boleh BGR / grayscale / biner (uint8)."""
    if pytesseract is None:
        raise RuntimeError("pytesseract belum terpasang")
    if img.ndim == 3:  # OpenCV = BGR, Tesseract = RGB
        img = img[:, :, ::-1]
    return pytesseract.image_to_string(img, lang=lang, config=f"--psm {psm}")


# --------------------------------------------------------------------------- #
# Metrik
# --------------------------------------------------------------------------- #
def normalize_text(text: str, ignore_case: bool = False) -> str:
    """Rapikan spasi/baris baru supaya perbedaan tata letak tidak dihitung sebagai kesalahan."""
    text = re.sub(r"\s+", " ", text).strip()
    return text.lower() if ignore_case else text


def edit_distance(a, b) -> int:
    """Jarak Levenshtein antara dua urutan (string atau list kata)."""
    if _rf_lev is not None:
        return _rf_lev.distance(a, b)
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(reference: str, hypothesis: str, ignore_case: bool = False) -> float:
    ref = normalize_text(reference, ignore_case)
    hyp = normalize_text(hypothesis, ignore_case)
    if not ref:
        return 0.0 if not hyp else 1.0
    return edit_distance(ref, hyp) / len(ref)


def wer(reference: str, hypothesis: str, ignore_case: bool = False) -> float:
    ref = normalize_text(reference, ignore_case).split()
    hyp = normalize_text(hypothesis, ignore_case).split()
    if not ref:
        return 0.0 if not hyp else 1.0
    return edit_distance(ref, hyp) / len(ref)
