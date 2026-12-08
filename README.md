# Perbaikan Citra Dokumen untuk OCR

Tugas Akhir Project Pemrosesan Citra Digital (kelas A), Universitas Tanjungpura — **Perbaikan Citra Digital (Image Enhancement)**

| | |
|---|---|
| **Bidang** | Dokumen digital (foto dokumen dan struk dari kamera ponsel) |
| **Masalah citra** | Bayangan dan pencahayaan tidak rata, kontras rendah, noise, sedikit buram, posisi miring |
| **Tujuan** | (1) kualitas visual bagi manusia, (2) kemampuan pengenalan komputer (OCR), (5) memulihkan citra yang rusak |
| **Bukti keberhasilan** | CER/WER hasil OCR Tesseract sebelum dan sesudah perbaikan terhadap teks asli, uji ablasi, perbandingan metode, serta ukuran kualitas citra (rentang latar, F-measure, PSNR) |

## Struktur folder

```
doc-enhance-ocr/
├── app.py                  aplikasi GUI (Streamlit)
├── evaluate.py             evaluasi batch: perbaikan, OCR, CER/WER, ablasi, perbandingan metode, kualitas citra, grafik
├── src/
│   ├── pipeline.py         7 tahap perbaikan citra + parameter (kelas Params)
│   ├── ocr_metrics.py      OCR Tesseract, CER, WER
│   └── quality.py          rentang latar, persen piksel teks, F-measure, PSNR
├── tools/
│   ├── make_flowchart.py   membuat docs/diagram_alir.png
│   └── make_sample.py      membuat citra dokumen sintetis, ground truth, dan masker referensi
├── data/
│   ├── input/              citra input: sintetis_01..03 (sintetis) dan foto_01..06 (foto ponsel)
│   ├── ground_truth/       teks asli per citra (<nama_citra>.txt)
│   └── reference/          masker teks bersih citra sintetis (<nama_citra>.png)
├── output/
│   ├── enhanced/           citra output (sesudah perbaikan)
│   ├── comparison/         gambar sebelum | sesudah
│   ├── steps/              gambar semua tahapan
│   ├── steps_crop/         gambar semua tahapan, dipotong ke daerah teks
│   └── ocr_text/           teks hasil OCR tiap varian
├── results/                tabel CSV dan grafik evaluasi
└── docs/
    ├── diagram_alir.png    diagram alir
    └── diagram_alir.md     diagram alir versi Mermaid
```

## Instalasi

1. Buat lingkungan Python 3.11 dan pasang library dengan versi yang sama seperti saat pengujian:
   ```
   py -3.11 -m venv .venv
   .venv\Scripts\python -m pip install -r requirements.txt
   ```
2. Pasang **Tesseract OCR 5.4.0** (program terpisah dari library Python), pilih salah satu:
   - **Portabel di folder proyek:** taruh `tesseract.exe`, file DLL-nya, dan folder `tessdata/` di `.tesseract/`.
     Lokasi ini dicari pertama kali.
   - **Installer:** unduh `tesseract-ocr-w64-setup-5.4.0.20240606.exe` dari
     https://github.com/UB-Mannheim/tesseract/releases. Lokasi `C:\Program Files\Tesseract-OCR\` dan
     `%LOCALAPPDATA%\Programs\Tesseract-OCR\` terdeteksi otomatis.
   - Lokasi lain: pakai `--tesseract "path\ke\tesseract.exe"` atau variabel lingkungan `TESSERACT_CMD`.
3. Model bahasa Indonesia: salin `ind.traineddata` dari https://github.com/tesseract-ocr/tessdata_fast
   ke folder `tessdata/` milik Tesseract. Hasil di laporan memakai model **tessdata_fast** ini.
   Cek dengan `tesseract --list-langs`.

## Cara menjalankan

**Aplikasi GUI** untuk mencoba tahapan dan parameter:
```
.venv\Scripts\streamlit run app.py
```
Unggah foto atau pilih citra dari `data/input`, atur tahapan dan parameter di sidebar, lihat citra sebelum
dan sesudah serta setiap tahap, lalu jalankan OCR (isi ground truth untuk menghitung CER/WER).
Parameter bisa diunduh sebagai `parameter.json`.

**Evaluasi lengkap** untuk angka dan grafik di laporan:
```
.venv\Scripts\python evaluate.py --lang ind --compare-methods
.venv\Scripts\python evaluate.py --lang ind --params parameter.json     # parameter dari GUI
```
Hasil:
- `results/hasil_per_citra.csv` dan `results/ringkasan.csv`: CER/WER per citra dan rata-ratanya untuk setiap varian,
  dipisah per kelompok data (awalan nama berkas: `sintetis_`, `foto_`)
- `results/kualitas_citra.csv` dan `results/ringkasan_kualitas.csv`: rentang latar, persen piksel teks, F-measure, PSNR
- `results/grafik_sebelum_sesudah_<kelompok>.png`, `results/grafik_ablasi_<kelompok>.png`,
  `results/grafik_metode_<kelompok>.png`
- gambar di `output/`

Ukuran kualitas citra tetap dihitung walaupun Tesseract belum terpasang.

**Citra sintetis dan masker referensi:** `python tools/make_sample.py`
(`--reference-only` hanya menulis masker referensi tanpa mengubah citra input).

**Diagram alir:** `python tools/make_flowchart.py`

## Tahapan pengolahan

Sebelum tahap 1, citra yang sisi terpanjangnya melebihi 2000 piksel diperkecil ke 2000 piksel, karena ukuran
kernel dan jendela pada tahap 2–6 dinyatakan dalam piksel. Citra sintetis (1200 × 1600) tidak diperkecil,
sedangkan foto 2304 × 4096 menjadi 1125 × 2000.

| # | Tahap | Metode | Masalah yang diatasi |
|---|---|---|---|
| 1 | Grayscale | konversi BGR → keabuan | warna tidak dibutuhkan OCR |
| 2 | Koreksi pencahayaan | closing morfologi + median blur untuk mengestimasi latar, lalu citra ÷ latar × 255 | bayangan, cahaya tidak rata |
| 3 | Reduksi noise | bilateral filter (alternatif: Non-Local Means, median) | noise sensor kamera |
| 4 | Peningkatan kontras | CLAHE | kontras rendah / pudar |
| 5 | Penajaman | unsharp masking: `asli + λ·(asli − blur)` | huruf sedikit buram |
| 6 | Binarisasi adaptif | Sauvola: `T = m·(1 + k·(s/R − 1))` per jendela lokal (alternatif: Otsu, adaptive Gaussian) | memisahkan teks dari latar |
| 7 | Koreksi kemiringan | projection profile pada rentang ±90°: cari sudut yang memaksimalkan "ketajaman" profil baris; kanvas diperluas bila sudut > 10° | baris teks miring, halaman terputar ke samping |

## Evaluasi

- **CER** (Character Error Rate) = jarak edit tingkat karakter ÷ jumlah karakter teks asli.
- **WER** (Word Error Rate) = jarak edit tingkat kata ÷ jumlah kata teks asli.
- **Sebelum** = OCR pada citra asli tanpa perbaikan. **Sesudah** = OCR pada citra hasil pipeline.
- **Uji ablasi** = pipeline dijalankan berulang kali dengan satu tahap dimatikan. Jika CER naik saat suatu
  tahap dimatikan, tahap itu berkontribusi.
- **Perbandingan metode** (`--compare-methods`) = tahap reduksi noise dan binarisasi diganti metode
  alternatif, ditambah pembanding sederhana grayscale + Otsu.
- **Kualitas citra** = rentang latar (selisih persentil ke-98 dan ke-2 estimasi latar; 0 = latar rata) dan
  persen piksel teks. Untuk citra sintetis, citra biner hasil dibandingkan dengan masker teks bersih
  menggunakan F-measure dan PSNR.

## Hasil citra sintetis (Tesseract 5.4.0, model `ind` tessdata_fast, PSM 3, parameter bawaan)

| Varian | Rata-rata CER | Rata-rata WER | F-measure | PSNR |
|---|---|---|---|---|
| Citra asli (tanpa perbaikan) | 88,41% | 89,88% | 10,51% | 5,21 dB |
| Grayscale + Otsu saja | 87,84% | 91,07% | 10,51% | 5,21 dB |
| **Pipeline lengkap** | **7,61%** | **28,88%** | **80,44%** | **22,11 dB** |
| Tanpa koreksi pencahayaan | 22,39% | 51,87% | 74,75% | 21,82 dB |
| Tanpa reduksi noise | 47,06% | 70,52% | 34,11% | 11,45 dB |
| Tanpa CLAHE | 66,91% | 68,45% | 35,86% | 20,33 dB |
| Tanpa penajaman | 9,42% | 34,05% | 79,09% | 22,24 dB |
| Tanpa binarisasi | 33,86% | 35,82% | – | – |
| Tanpa koreksi kemiringan | 9,48% | 37,75% | 80,44% | 22,11 dB |
| Reduksi noise: median | 15,21% | 37,87% | 72,05% | 20,14 dB |
| Reduksi noise: Non-Local Means | 34,58% | 39,59% | 65,06% | 18,95 dB |
| Binarisasi: Otsu | 34,77% | 40,88% | 52,38% | 14,54 dB |
| Binarisasi: adaptive Gaussian | 83,48% | 88,69% | 26,06% | 9,88 dB |

F-measure dan PSNR dihitung pada citra biner sebelum koreksi kemiringan, sehingga varian tanpa koreksi
kemiringan bernilai sama dengan pipeline lengkap. Rentang## Hasil foto ponsel

Enam foto JPEG 2304 × 4096 piksel dari tiga dokumen cetak (sampul laporan, halaman laporan berisi tabel dan
diagram alir, dan *boarding pass*). Parameter tahap 2–6 tidak disetel ulang untuk foto; hanya ukuran citra
kerja yang dipilih dari foto ini.

| Foto | Kondisi | Sudut terdeteksi | CER sebelum | CER sesudah | WER sebelum | WER sesudah |
|---|---|---|---|---|---|---|
| foto_01 | sampul, hampir tegak | 3,7° | 23,85% | 8,37% | 35,48% | 12,90% |
| foto_02 | sampul, pantulan cahaya | −0,2° | 12,55% | 35,15% | 25,81% | 45,16% |
| foto_03 | sampul, miring dan perspektif | 17,3° | 100,00% | 20,92% | 100,00% | 48,39% |
| foto_04 | halaman, miring, bertumpuk | 18,8° | 71,35% | 30,21% | 95,95% | 56,76% |
| foto_05 | halaman, foto mendatar | −74,9° | 100,00% | 13,06% | 100,00% | 29,73% |
| foto_06 | *boarding pass* kusut | 23,5° | 100,00% | 59,21% | 100,00% | 85,29% |
| **Rata-rata** | | | **67,96%** | **27,82%** | **76,21%** | **46,37%** |

Pada foto, koreksi kemiringan dan binarisasi adalah tahap yang paling berpengaruh (tanpa keduanya rata-rata
CER 66,02% dan 60,10%). Tahap lain hanya mengubah rata-rata CER beberapa poin, dan filter median (22,48%)
sedikit lebih baik daripada bilateral filter. foto_02 memburuk karena pantulan cahaya memotong baris judul
dan latar di luar kertas ikut terbaca.

Rata-rata CER foto untuk beberapa ukuran citra kerja:

| Ukuran kerja | 1600 | 2000 | 2400 | 3200 | tanpa pengecilan |
|---|---|---|---|---|---|
| Rata-rata CER | 40,56% | 27,82% | 30,68% | 34,00% | 91,18% |

Teks asli foto tidak memuat teks logo dan label di dalam diagram alir. Teks *boarding pass* ditulis per
baris dari kiri ke kanan.

ogo, label di dalam diagram alir, dan blok peringatan *boarding pass*
yang tertumpuk lipatan.

## Citra sintetis

`data/input/sintetis_01..03.jpg` dibuat oleh `tools/make_sample.py`: teks dirender lalu dirusak dengan
bayangan, kontras rendah, noise, blur, kemiringan, dan kompresi JPEG. Teks aslinya diketahui pasti
(`data/ground_truth/`), dan masker teks bersihnya (`data/reference/`) memungkinkan pengukuran kualitas
binarisasi tingkat piksel.
