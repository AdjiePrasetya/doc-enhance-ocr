"""
Pipeline perbaikan citra dokumen untuk meningkatkan akurasi OCR.

Tahapan (urutan tetap):
    1. Grayscale              -> buang informasi warna yang tidak dibutuhkan OCR
    2. Koreksi pencahayaan    -> hilangkan bayangan / pencahayaan tidak rata
    3. Reduksi noise          -> haluskan bintik noise tanpa merusak tepi huruf
    4. Peningkatan kontras    -> CLAHE, perjelas beda teks dan latar
    5. Penajaman              -> unsharp masking, pertegas tepi huruf yang buram
    6. Binarisasi adaptif     -> Sauvola, ubah ke hitam-putih per daerah lokal
    7. Koreksi kemiringan     -> luruskan baris teks (projection profile, rentang +-90 derajat)

Sebelum tahap 1, citra yang sisi terpanjangnya melebihi `Params.work_max_side`
diperkecil ke ukuran kerja tersebut. Ukuran kernel dan jendela pada tahap 2-6
dinyatakan dalam piksel, sehingga foto beresolusi tinggi (mis. 12 MP) perlu
dibawa ke skala yang sama dengan skala saat parameter disetel.

Setiap tahap bisa dimatikan (untuk uji ablasi), dan semua parameter
dikumpulkan di kelas `Params` supaya mudah diatur dari GUI maupun skrip.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import cv2
import numpy as np
from skimage.filters import threshold_sauvola

# Urutan tahap. "grayscale" selalu dijalankan karena tahap lain bekerja di citra keabuan.
STEP_ORDER = [
    "grayscale",
    "illumination",
    "denoise",
    "clahe",
    "sharpen",
    "binarize",
    "deskew",
]

STEP_LABELS = {
    "input": "Citra asli",
    "grayscale": "1. Grayscale",
    "illumination": "2. Koreksi pencahayaan",
    "denoise": "3. Reduksi noise",
    "clahe": "4. Peningkatan kontras (CLAHE)",
    "sharpen": "5. Penajaman (unsharp mask)",
    "binarize": "6. Binarisasi adaptif",
    "deskew": "7. Koreksi kemiringan",
}

OPTIONAL_STEPS = [s for s in STEP_ORDER if s != "grayscale"]


@dataclass
class Params:
    # Ukuran citra kerja: sisi terpanjang maksimum (piksel). Citra yang lebih besar
    # diperkecil dulu; citra yang lebih kecil tidak diperbesar. 0 = tidak diubah.
    work_max_side: int = 2000

    # 2. Koreksi pencahayaan: ukuran kernel closing morfologi (harus lebih besar
    #    dari tebal goresan huruf agar huruf "terhapus" dan tersisa latarnya saja).
    illum_kernel: int = 25
    illum_blur: int = 31  # median blur untuk menghaluskan estimasi latar (ganjil)

    # 3. Reduksi noise
    denoise_method: str = "bilateral"  # "bilateral" | "nlm" | "median"
    bilateral_d: int = 7
    bilateral_sigma: float = 40.0
    nlm_h: float = 10.0
    median_ksize: int = 3

    # 4. CLAHE
    clahe_clip: float = 1.5
    clahe_tile: int = 8

    # 5. Unsharp masking: hasil = asli + amount * (asli - blur)
    sharpen_amount: float = 0.5  # terlalu besar -> noise ikut diperkuat
    sharpen_sigma: float = 1.5

    # 6. Binarisasi
    binarize_method: str = "sauvola"  # "sauvola" | "gaussian" | "otsu"
    sauvola_window: int = 31
    sauvola_k: float = 0.34  # makin besar -> latar makin bersih, tapi huruf tipis bisa hilang
    gaussian_block: int = 31
    gaussian_c: float = 10.0

    # 7. Koreksi kemiringan: rentang pencarian sudut (derajat). Rentang 90 mencakup
    #    foto yang diambil miring maupun foto yang halamannya terputar ke samping.
    deskew_max_angle: float = 90.0
    # Untuk sudut di atas batas ini kanvas diperluas agar sudut halaman tidak terpotong.
    deskew_expand_angle: float = 10.0


def params_to_dict(p: Params) -> dict:
    return asdict(p)


def params_from_dict(d: dict) -> Params:
    names = {f.name for f in fields(Params)}
    return Params(**{k: v for k, v in d.items() if k in names})


@dataclass
class EnhanceResult:
    output: np.ndarray
    stages: list[tuple[str, np.ndarray]] = field(default_factory=list)  # (nama_tahap, citra)
    info: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Baca / tulis citra (aman untuk path Windows yang berisi spasi / karakter non-ASCII)
# --------------------------------------------------------------------------- #
def read_image(path: str | Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Gagal membaca citra: {path}")
    return img


def write_image(path: str | Path, img: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix or ".png", img)
    if not ok:
        raise ValueError(f"Gagal menyimpan citra: {path}")
    buf.tofile(str(path))


def _odd(n: int) -> int:
    n = max(int(n), 1)
    return n if n % 2 == 1 else n + 1


def resize_to_work(img: np.ndarray, max_side: int = 2000) -> tuple[np.ndarray, float]:
    """Perkecil citra agar sisi terpanjangnya <= max_side. Return (citra, faktor skala)."""
    longest = max(img.shape[:2])
    if max_side <= 0 or longest <= max_side:
        return img, 1.0
    s = max_side / longest
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), s


# --------------------------------------------------------------------------- #
# Tahap-tahap pengolahan
# --------------------------------------------------------------------------- #
def to_grayscale(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img.copy()
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def estimate_background(gray: np.ndarray, kernel: int = 25, blur: int = 31) -> np.ndarray:
    """Perkirakan latar (kertas + bayangan) dengan closing morfologi.

    Closing = dilasi lalu erosi. Huruf gelap yang lebih tipis dari kernel
    akan tertutup oleh piksel latar yang terang, sehingga yang tersisa
    hanyalah pola pencahayaan kertas.
    """
    se = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel, kernel))
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, se)
    return cv2.medianBlur(bg, _odd(blur))


def correct_illumination(gray: np.ndarray, kernel: int = 25, blur: int = 31) -> np.ndarray:
    """Normalisasi pencahayaan: citra / latar * 255 -> latar menjadi putih rata."""
    bg = estimate_background(gray, kernel, blur)
    return cv2.divide(gray, bg, scale=255)


def denoise(gray: np.ndarray, p: Params) -> np.ndarray:
    if p.denoise_method == "nlm":
        return cv2.fastNlMeansDenoising(gray, None, h=p.nlm_h, templateWindowSize=7, searchWindowSize=21)
    if p.denoise_method == "median":
        return cv2.medianBlur(gray, _odd(p.median_ksize))
    return cv2.bilateralFilter(gray, p.bilateral_d, p.bilateral_sigma, p.bilateral_sigma)


def enhance_contrast(gray: np.ndarray, clip: float = 2.0, tile: int = 8) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile))
    return clahe.apply(gray)


def sharpen(gray: np.ndarray, amount: float = 1.0, sigma: float = 1.5) -> np.ndarray:
    blurred = cv2.GaussianBlur(gray, (0, 0), sigma)
    return cv2.addWeighted(gray, 1 + amount, blurred, -amount, 0)


def binarize(gray: np.ndarray, p: Params) -> np.ndarray:
    """Hasil: teks hitam (0) di atas latar putih (255) - format yang disukai Tesseract."""
    if p.binarize_method == "otsu":
        _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return bw
    if p.binarize_method == "gaussian":
        return cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY,
            _odd(p.gaussian_block), p.gaussian_c,
        )
    thresh = threshold_sauvola(gray, window_size=_odd(p.sauvola_window), k=p.sauvola_k)
    return np.where(gray > thresh, 255, 0).astype(np.uint8)


def _rotate(img: np.ndarray, angle: float, interp=cv2.INTER_CUBIC, expand: bool = False) -> np.ndarray:
    """Putar citra terhadap titik tengahnya; area kosong diisi putih.

    expand=True memperbesar kanvas sehingga seluruh citra hasil putaran tetap muat.
    """
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    out_w, out_h = w, h
    if expand:
        cos, sin = abs(m[0, 0]), abs(m[0, 1])
        out_w, out_h = int(round(h * sin + w * cos)), int(round(h * cos + w * sin))
        m[0, 2] += out_w / 2 - w / 2
        m[1, 2] += out_h / 2 - h / 2
    return cv2.warpAffine(img, m, (out_w, out_h), flags=interp, borderMode=cv2.BORDER_CONSTANT, borderValue=255)


def estimate_skew(gray: np.ndarray, max_angle: float = 10.0) -> float:
    """Cari sudut rotasi yang membuat baris teks paling 'rapi' (projection profile).

    Saat teks lurus, jumlah piksel teks per baris berselang-seling tajam
    antara baris teks (tinggi) dan spasi antarbaris (nol), sehingga
    selisih kuadrat antarbaris profil menjadi maksimum.
    """
    # Kecilkan citra agar pencarian cepat, lalu ambil piksel teks (putih = teks).
    scale = 800 / max(gray.shape)
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else gray
    _, inv = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    def score(angle: float) -> float:
        h, w = inv.shape
        m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        rot = cv2.warpAffine(inv, m, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
        profile = rot.sum(axis=1, dtype=np.float64)
        return float(np.sum(np.diff(profile) ** 2))

    # Pencarian kasar (1 derajat) lalu halus (0.1 derajat) di sekitar sudut terbaik.
    coarse = np.arange(-max_angle, max_angle + 1e-9, 1.0)
    best = max(coarse, key=score)
    fine = np.arange(best - 1.0, best + 1.0 + 1e-9, 0.1)
    return float(round(max(fine, key=score), 2))


def deskew(img: np.ndarray, max_angle: float = 90.0, expand_angle: float = 10.0) -> tuple[np.ndarray, float]:
    angle = estimate_skew(img, max_angle)
    if abs(angle) < 0.05:
        return img.copy(), 0.0
    is_binary = np.isin(img, (0, 255)).all()
    interp = cv2.INTER_NEAREST if is_binary else cv2.INTER_CUBIC
    return _rotate(img, angle, interp, expand=abs(angle) > expand_angle), angle


# --------------------------------------------------------------------------- #
# Pipeline lengkap
# --------------------------------------------------------------------------- #
def enhance(img: np.ndarray, params: Params | None = None, steps: list[str] | set[str] | None = None) -> EnhanceResult:
    """Jalankan pipeline perbaikan citra.

    img    : citra BGR / grayscale (uint8)
    params : parameter tiap tahap (default: Params())
    steps  : tahap yang diaktifkan; None = semua tahap. "grayscale" selalu aktif.
    """
    p = params or Params()
    enabled = set(STEP_ORDER if steps is None else steps) | {"grayscale"}

    img, scale = resize_to_work(img, p.work_max_side)
    res = EnhanceResult(output=img)
    res.info["scale"] = scale
    res.stages.append(("input", img))

    x = to_grayscale(img)
    res.stages.append(("grayscale", x))

    if "illumination" in enabled:
        x = correct_illumination(x, p.illum_kernel, p.illum_blur)
        res.stages.append(("illumination", x))
    if "denoise" in enabled:
        x = denoise(x, p)
        res.stages.append(("denoise", x))
    if "clahe" in enabled:
        x = enhance_contrast(x, p.clahe_clip, p.clahe_tile)
        res.stages.append(("clahe", x))
    if "sharpen" in enabled:
        x = sharpen(x, p.sharpen_amount, p.sharpen_sigma)
        res.stages.append(("sharpen", x))
    if "binarize" in enabled:
        x = binarize(x, p)
        res.stages.append(("binarize", x))
    if "deskew" in enabled:
        x, angle = deskew(x, p.deskew_max_angle, p.deskew_expand_angle)
        res.info["deskew_angle"] = angle
        res.stages.append(("deskew", x))

    res.output = x
    return res
