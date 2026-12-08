# Diagram Alir (versi Mermaid)

Versi gambar: `diagram_alir.png` (dibuat oleh `python tools/make_flowchart.py`).
Kode di bawah bisa ditempel ke https://mermaid.live atau draw.io (Arrange → Insert → Advanced → Mermaid)
kalau ingin mengubah tampilannya.

```mermaid
flowchart TD
    A([Mulai]) --> B[/Citra input: foto dokumen/]
    subgraph S[Sistem perbaikan citra]
        C[1. Konversi grayscale<br/>sisi terpanjang ≤ 2000 px] --> D[2. Koreksi pencahayaan<br/>closing morfologi + median blur, citra ÷ latar]
        D --> E[3. Reduksi noise<br/>bilateral filter]
        E --> F[4. Peningkatan kontras<br/>CLAHE]
        F --> G[5. Penajaman<br/>unsharp masking]
        G --> H[6. Binarisasi adaptif<br/>Sauvola]
        H --> I[7. Koreksi kemiringan<br/>projection profile]
    end
    B --> C
    I --> J[/Citra hasil perbaikan/]
    J --> K[OCR Tesseract<br/>pada citra asli dan citra hasil]
    B -. citra asli sebagai pembanding .-> K
    K --> L[Hitung CER & WER]
    GT[/Ground truth: teks asli dokumen/] --> L
    L --> M[/Perbandingan sebelum–sesudah: citra, teks OCR, grafik, tabel/]
    M --> N([Selesai])
```
