# Perbaikan Citra Dokumen untuk OCR

Tugas Akhir Pemrosesan Citra Digital — **Perbaikan Citra Digital (Image Enhancement)**

| | |
|---|---|
| **Bidang** | Dokumen digital (foto dokumen / struk dari kamera HP) |
| **Masalah citra** | Bayangan & pencahayaan tidak rata, kontras rendah, noise, sedikit buram, posisi miring |
| **Tujuan** | (1) kualitas visual bagi manusia, (2) kemampuan pengenalan komputer (OCR), (5) memulihkan citra yang rusak |
| **Bukti keberhasilan** | CER/WER hasil OCR Tesseract **sebelum vs sesudah** perbaikan, dibandingkan teks asli (ground truth) + uji ablasi |

## Struktur folder

```
UAS/
├── app.py                  aplikasi GUI (Streamlit)
├── evaluate.py             evaluasi batch: perbaikan + OCR + CER/WER + ablasi + grafik
├── src/
│   ├── pipeline.py         7 tahap perbaikan citra + parameter (kelas Params)
│   └── ocr_metrics.py      OCR Tesseract, CER, WER
├── tools/
│   ├── make_flowchart.py   membuat docs/diagram_alir.png
│   └── make_sample.py      membuat citra dokumen sintetis untuk uji coba
├── data/
│   ├── input/              CITRA INPUT (sebelum perbaikan)  ← taruh foto kalian di sini
│   └── ground_truth/       teks asli per citra (<nama_citra>.txt)
├── output/                 (dibuat otomatis)
│   ├── enhanced/           CITRA OUTPUT (sesudah perbaikan)
│   ├── comparison/         gambar sebelum | sesudah
│   ├── steps/              gambar semua tahapan (untuk laporan)
│   └── ocr_text/           teks hasil OCR tiap varian
├── results/                (dibuat otomatis) tabel CSV + grafik evaluasi
└── docs/
    ├── diagram_alir.png    DIAGRAM ALIR
    └── diagram_alir.md     versi Mermaid (bisa diedit di mermaid.live / draw.io)
```

## Instalasi

1. Pasang library Python:
   ```
   pip install -r requirements.txt
   ```
2. Pasang **program Tesseract OCR** (terpisah dari library Python):
   - Unduh installer Windows dari https://github.com/UB-Mannheim/tesseract/wiki
   - Saat instalasi, di bagian *Additional language data* centang **Indonesian**.
     Kalau terlewat: unduh `ind.traineddata` dari https://github.com/tesseract-ocr/tessdata_fast lalu salin
     ke `C:\Program Files\Tesseract-OCR\tessdata\` (butuh izin admin). Cek dengan `tesseract --list-langs`.
   - Lokasi default `C:\Program Files\Tesseract-OCR\` akan terdeteksi otomatis. Kalau dipasang di tempat lain,
     pakai `--tesseract "path\ke\tesseract.exe"` atau set variabel lingkungan `TESSERACT_CMD`.

## Cara menjalankan

**Aplikasi GUI** — untuk mencoba parameter dan demo saat presentasi:
```
streamlit run app.py
```
Unggah foto, atur tahapan/parameter di sidebar, lihat sebelum–sesudah dan tiap tahap, lalu jalankan OCR
(isi ground truth untuk melihat CER/WER). Parameter terbaik bisa diunduh sebagai `parameter.json`.

**Evaluasi lengkap** — untuk angka dan grafik di laporan:
```
python evaluate.py --lang ind
python evaluate.py --lang ind --params parameter.json     # pakai parameter dari GUI
```
Hasil: `results/hasil_per_citra.csv`, `results/ringkasan.csv`, `results/grafik_sebelum_sesudah.png`,
`results/grafik_ablasi.png`, dan gambar-gambar di `output/`.

**Diagram alir** — buat ulang kalau tahapannya diubah: `python tools/make_flowchart.py`

## Tahapan pengolahan

| # | Tahap | Metode | Masalah yang diatasi |
|---|---|---|---|
| 1 | Grayscale | konversi BGR → keabuan | warna tidak dibutuhkan OCR |
| 2 | Koreksi pencahayaan | closing morfologi + median blur untuk mengestimasi latar, lalu citra ÷ latar × 255 | bayangan, cahaya tidak rata |
| 3 | Reduksi noise | bilateral filter (alternatif: Non-Local Means, median) | noise sensor kamera |
| 4 | Peningkatan kontras | CLAHE | kontras rendah / pudar |
| 5 | Penajaman | unsharp masking: `asli + amount·(asli − blur)` | huruf sedikit buram |
| 6 | Binarisasi adaptif | Sauvola: `T = m·(1 + k·(s/R − 1))` per jendela lokal | memisahkan teks dari latar |
| 7 | Koreksi kemiringan | projection profile: cari sudut yang memaksimalkan "ketajaman" profil baris | baris teks miring |

## Evaluasi

- **CER** (Character Error Rate) = jarak edit level karakter ÷ jumlah karakter teks asli.
- **WER** (Word Error Rate) = jarak edit level kata ÷ jumlah kata teks asli.
- **Sebelum** = OCR pada citra asli tanpa perbaikan. **Sesudah** = OCR pada citra hasil pipeline.
- **Uji ablasi** = pipeline dijalankan berulang kali dengan satu tahap dimatikan. Kalau mematikan suatu tahap
  membuat CER naik, berarti tahap itu berguna. Ini bahan bagus untuk bab pembahasan.

## Langkah kerja kelompok

1. **Kumpulkan data (15–20 foto).** Foto dokumen/halaman buku/struk dengan HP dalam kondisi buruk yang
   bervariasi: bayangan tangan/HP, lampu kuning, ruangan redup, posisi agak miring, kertas lecek, struk
   pudar. Foto dari atas (tidak terlalu serong — koreksi perspektif belum diimplementasikan).
   Simpan di `data/input/`.
2. **Buat ground truth.** Untuk setiap foto, ketik ulang teksnya **persis** ke `data/ground_truth/<nama_foto>.txt`
   (UTF-8). Nama file harus sama dengan nama fotonya. Spasi/baris baru tidak berpengaruh.
3. **Coba parameter di GUI**, unduh `parameter.json` kalau menemukan setelan yang lebih baik.
4. **Jalankan `evaluate.py`**, ambil tabel dan grafiknya untuk laporan.
5. **Tulis laporan**: permasalahan → identifikasi kekurangan citra input → metode & alasan tiap tahap →
   implementasi → hasil (gambar sebelum/sesudah, tabel CER/WER, grafik, ablasi) → kesimpulan.

Usulan pembagian tugas: (A) data & ground truth, (B) kode, GUI, dan tuning parameter, (C) evaluasi, diagram alir, dan laporan.

## Tips menyetel parameter

Ukuran kernel/jendela bergantung pada resolusi foto (tebal huruf dalam piksel).

| Gejala | Coba |
|---|---|
| Bayangan masih tersisa | besarkan *kernel closing* (tahap 2) |
| Huruf tebal jadi berongga | besarkan *ukuran jendela* Sauvola |
| Banyak bintik hitam di latar | besarkan *k* Sauvola, atau perkuat reduksi noise |
| Huruf tipis putus / hilang | kecilkan *k* Sauvola, kurangi *amount* penajaman |

## Hasil uji awal (3 citra sintetis, Tesseract 5.4 bahasa `ind`, parameter default)

| Varian | Rata-rata CER | Rata-rata WER |
|---|---|---|
| Citra asli (tanpa perbaikan) | 88,4% | 89,9% |
| **Pipeline lengkap** | **7,6%** | **28,9%** |
| Tanpa koreksi pencahayaan | 22,4% | 51,9% |
| Tanpa reduksi noise | 47,1% | 70,5% |
| Tanpa CLAHE | 66,7% | 68,5% |
| Tanpa penajaman | 9,4% | 34,1% |
| Tanpa binarisasi | 33,9% | 35,8% |
| Tanpa koreksi kemiringan | 9,5% | 37,8% |

Temuan yang layak dibahas di laporan (ulangi dengan data asli kalian):
- Semua tahap berkontribusi secara rata-rata. Yang paling berpengaruh adalah CLAHE, reduksi noise, dan binarisasi.
- **Binarisasi tidak selalu membantu.** Pada `sintetis_02`, tanpa binarisasi CER malah 1,4% (vs 5,9%), karena
  Tesseract sudah punya binarisasi internal dan Sauvola memutus huruf di area bayangan yang noise-nya diperkuat.
  Pada `sintetis_03` (noise berat), tanpa binarisasi OCR gagal total (CER 100%).
- **Penajaman memperkuat noise.** Pada uji awal, amount 1.0 + CLAHE tinggi membuat latar penuh bintik.
  Penyetelan berbasis CER menunjukkan k Sauvola 0.27 tanpa penajaman bisa menurunkan CER ke ±5%, tetapi
  hasilnya fluktuatif pada 3 citra saja — setel ulang parameter dengan foto asli sebelum menarik kesimpulan.

## Tentang citra `sintetis_*`

`data/input/sintetis_01..03.jpg` dibuat oleh `tools/make_sample.py` (teks dirender lalu sengaja dirusak:
bayangan, kontras rendah, noise, blur, miring, kompresi JPEG). Gunanya untuk menguji program dan sebagai
eksperimen terkontrol karena teks aslinya diketahui pasti. **Data utama proyek tetap foto asli dari HP** —
hapus file sintetis kalau tidak ingin ikut dievaluasi.
