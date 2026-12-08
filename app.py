"""
Aplikasi GUI perbaikan citra dokumen untuk OCR.

Jalankan:
    streamlit run app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from src import ocr_metrics as om
from src.pipeline import OPTIONAL_STEPS, STEP_LABELS, Params, enhance, params_to_dict, read_image

ROOT = Path(__file__).resolve().parent
SAMPLE_DIR = ROOT / "data" / "input"
GT_DIR = ROOT / "data" / "ground_truth"
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

st.set_page_config(page_title="Perbaikan Citra Dokumen untuk OCR", page_icon="📄", layout="wide")


@st.cache_resource
def init_tesseract():
    ok, msg = om.setup_tesseract()
    return ok, msg, om.available_languages() if ok else []


@st.cache_data(show_spinner="Memproses citra...")
def run_pipeline(img_bytes: bytes, params_json: str, steps: tuple[str, ...]):
    img = cv2.imdecode(np.frombuffer(img_bytes, np.uint8), cv2.IMREAD_COLOR)
    res = enhance(img, Params(**json.loads(params_json)), ["grayscale", *steps])
    return img, res.output, res.stages, res.info


@st.cache_data(show_spinner="Menjalankan OCR...")
def cached_ocr(img: np.ndarray, lang: str, psm: int) -> str:
    return om.run_ocr(img, lang=lang, psm=psm)


def to_png(img: np.ndarray) -> bytes:
    return cv2.imencode(".png", img)[1].tobytes()


# --------------------------------------------------------------------------- #
# Sidebar: tahapan & parameter
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.header("Tahapan proses")
    st.caption("Matikan satu tahap untuk melihat pengaruhnya (ablasi).")
    steps = tuple(s for s in OPTIONAL_STEPS if st.checkbox(STEP_LABELS[s], value=True, key=f"on_{s}"))

    st.header("Parameter")
    d = Params()
    with st.expander("Ukuran citra kerja"):
        work_max_side = st.slider("Sisi terpanjang maksimum (piksel)", 0, 4000, d.work_max_side, 100,
                                  help="Citra yang lebih besar diperkecil dulu agar ukuran kernel sesuai. 0 = tidak diubah.")
    with st.expander("2. Koreksi pencahayaan"):
        illum_kernel = st.slider("Kernel closing", 5, 101, d.illum_kernel, 2,
                                 help="Harus lebih besar dari tebal goresan huruf.")
        illum_blur = st.slider("Median blur latar", 3, 101, d.illum_blur, 2)
    with st.expander("3. Reduksi noise"):
        denoise_method = st.selectbox("Metode", ["bilateral", "nlm", "median"],
                                      format_func={"bilateral": "Bilateral filter", "nlm": "Non-Local Means",
                                                   "median": "Median filter"}.get)
        bilateral_d, bilateral_sigma, nlm_h, median_ksize = d.bilateral_d, d.bilateral_sigma, d.nlm_h, d.median_ksize
        if denoise_method == "bilateral":
            bilateral_d = st.slider("Diameter", 3, 15, d.bilateral_d, 2)
            bilateral_sigma = st.slider("Sigma", 5.0, 150.0, d.bilateral_sigma, 5.0)
        elif denoise_method == "nlm":
            nlm_h = st.slider("Kekuatan (h)", 1.0, 30.0, d.nlm_h, 1.0, help="NLM lambat pada citra besar.")
        else:
            median_ksize = st.slider("Ukuran kernel", 3, 9, d.median_ksize, 2)
    with st.expander("4. CLAHE"):
        clahe_clip = st.slider("Clip limit", 0.5, 8.0, d.clahe_clip, 0.5)
        clahe_tile = st.slider("Ukuran grid", 2, 16, d.clahe_tile, 1)
    with st.expander("5. Penajaman"):
        sharpen_amount = st.slider("Amount", 0.0, 3.0, d.sharpen_amount, 0.1)
        sharpen_sigma = st.slider("Sigma blur", 0.5, 5.0, d.sharpen_sigma, 0.5)
    with st.expander("6. Binarisasi"):
        binarize_method = st.selectbox("Metode ", ["sauvola", "gaussian", "otsu"],
                                       format_func={"sauvola": "Sauvola (adaptif)", "gaussian": "Adaptive Gaussian",
                                                    "otsu": "Otsu (global)"}.get)
        sauvola_window, sauvola_k = d.sauvola_window, d.sauvola_k
        gaussian_block, gaussian_c = d.gaussian_block, d.gaussian_c
        if binarize_method == "sauvola":
            sauvola_window = st.slider("Ukuran jendela", 11, 151, d.sauvola_window, 2)
            sauvola_k = st.slider("k", 0.05, 0.5, d.sauvola_k, 0.01)
        elif binarize_method == "gaussian":
            gaussian_block = st.slider("Ukuran blok", 11, 151, d.gaussian_block, 2)
            gaussian_c = st.slider("Konstanta C", 0.0, 30.0, d.gaussian_c, 1.0)
    with st.expander("7. Koreksi kemiringan"):
        deskew_max_angle = st.slider("Sudut maksimum (°)", 1.0, 90.0, d.deskew_max_angle, 1.0)

    params = Params(
        work_max_side=work_max_side,
        illum_kernel=illum_kernel, illum_blur=illum_blur,
        denoise_method=denoise_method, bilateral_d=bilateral_d, bilateral_sigma=bilateral_sigma,
        nlm_h=nlm_h, median_ksize=median_ksize,
        clahe_clip=clahe_clip, clahe_tile=clahe_tile,
        sharpen_amount=sharpen_amount, sharpen_sigma=sharpen_sigma,
        binarize_method=binarize_method, sauvola_window=sauvola_window, sauvola_k=sauvola_k,
        gaussian_block=gaussian_block, gaussian_c=gaussian_c,
        deskew_max_angle=deskew_max_angle,
    )
    params_json = json.dumps(params_to_dict(params), indent=2)
    st.download_button("Unduh parameter (JSON)", params_json, "parameter.json", "application/json",
                       help="Pakai di skrip evaluasi: python evaluate.py --params parameter.json")

# --------------------------------------------------------------------------- #
# Halaman utama
# --------------------------------------------------------------------------- #
st.title("Perbaikan Citra Dokumen untuk OCR")
st.caption("Tujuan: (1) kualitas visual, (2) kemampuan pengenalan komputer (OCR), (5) pemulihan citra rusak")

src_col, pick_col = st.columns([2, 1])
uploaded = src_col.file_uploader("Unggah foto dokumen", type=[e.strip(".") for e in IMG_EXT])
samples = sorted(p for p in SAMPLE_DIR.glob("*") if p.suffix.lower() in IMG_EXT) if SAMPLE_DIR.exists() else []
sample = pick_col.selectbox("...atau pilih dari data/input", [None, *samples],
                            format_func=lambda p: "—" if p is None else p.name)

if uploaded is not None:
    img_bytes, img_name = uploaded.getvalue(), Path(uploaded.name).stem
elif sample is not None:
    img_bytes, img_name = to_png(read_image(sample)), sample.stem
else:
    st.info("Unggah foto dokumen (misalnya hasil foto HP) untuk memulai.")
    st.stop()

img, out, stages, info = run_pipeline(img_bytes, params_json, steps)

c1, c2 = st.columns(2)
c1.subheader("Sebelum")
c1.image(img, channels="BGR", width="stretch")
c2.subheader("Sesudah")
c2.image(out, width="stretch")
if "deskew_angle" in info:
    c2.caption(f"Sudut kemiringan dikoreksi: {info['deskew_angle']:+.2f}°")
c2.download_button("Unduh citra hasil (PNG)", to_png(out), f"{img_name}_hasil.png", "image/png")

with st.expander("Lihat semua tahapan proses"):
    cols = st.columns(4)
    for i, (name, stage) in enumerate(stages):
        cols[i % 4].image(stage, caption=STEP_LABELS.get(name, name), width="stretch",
                          channels="BGR" if stage.ndim == 3 else "RGB")

# --------------------------------------------------------------------------- #
# Evaluasi OCR
# --------------------------------------------------------------------------- #
st.divider()
st.subheader("Evaluasi OCR")
ocr_ok, ocr_msg, langs = init_tesseract()
if not ocr_ok:
    st.warning(ocr_msg)
    st.stop()
st.caption(ocr_msg)

l1, l2 = st.columns(2)
default_lang = "ind" if "ind" in langs else "eng"
lang = l1.selectbox("Bahasa OCR", langs or ["eng"], index=(langs or ["eng"]).index(default_lang) if default_lang in (langs or ["eng"]) else 0)
psm = l2.selectbox("Page segmentation mode (PSM)", [3, 4, 6, 11], index=0,
                   format_func={3: "3 - otomatis (dokumen umum)", 4: "4 - satu kolom", 6: "6 - satu blok teks",
                                11: "11 - teks tersebar (struk, label)"}.get)

gt_file = GT_DIR / f"{img_name}.txt"
gt = st.text_area("Teks asli / ground truth (opsional, untuk menghitung CER & WER)",
                  value=gt_file.read_text(encoding="utf-8-sig") if gt_file.exists() else "", height=150)
ignore_case = st.checkbox("Abaikan huruf besar/kecil")

if st.button("Jalankan OCR", type="primary"):
    text_before = cached_ocr(img, lang, psm)
    text_after = cached_ocr(out, lang, psm)

    if gt.strip():
        cb, ca = om.cer(gt, text_before, ignore_case), om.cer(gt, text_after, ignore_case)
        wb, wa = om.wer(gt, text_before, ignore_case), om.wer(gt, text_after, ignore_case)
        m = st.columns(4)
        m[0].metric("CER sebelum", f"{cb * 100:.2f}%")
        m[1].metric("CER sesudah", f"{ca * 100:.2f}%", f"{(ca - cb) * 100:+.2f} poin", delta_color="inverse")
        m[2].metric("WER sebelum", f"{wb * 100:.2f}%")
        m[3].metric("WER sesudah", f"{wa * 100:.2f}%", f"{(wa - wb) * 100:+.2f} poin", delta_color="inverse")
    else:
        st.info("Isi ground truth untuk menghitung CER/WER.")

    t1, t2 = st.columns(2)
    t1.text_area("Hasil OCR - sebelum", text_before, height=300)
    t2.text_area("Hasil OCR - sesudah", text_after, height=300)
