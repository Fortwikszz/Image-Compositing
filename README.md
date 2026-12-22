# Tugas CPMK 4 — Computational Photography (Track M: Matting & Compositing)

- **Mata Kuliah:** EA234503 Visi Komputer — Departemen Teknik Informatika ITS
- **NRP:** `5054241017`

---

## 1. Penugasan Berdasarkan 3 Digit Terakhir NRP (`017`)

| Digit | Nilai | Aturan | Penugasan Wajib |
| :---: | :---: | :--- | :--- |
| **D1** | `7` | Ganjil → **Track M** | Image Matting & Compositing (Alpha blending/feathering baseline + Lab harmonization) |
| **D2** | `1` | `1 mod 3 = 1` | Metode blending pembanding: **Poisson Blending (`cv2.NORMAL_CLONE`)** |
| **D3** | `0` | `0 mod 2 = 0` | Variasi eksperimen: **Closed-Form Matting** dengan trimap buatan sendiri |

---

## 2. Struktur Repositori

```text
assign4/
├── data/
│   ├── raw/                 # 13 foto personal asli (EXIF utuh + penanda NRP & tanggal)
│   ├── trimaps/             # Trimap 3-level buatan sendiri (0=BG, 128=Unknown, 255=FG)
│   └── gt_crops/            # Crop 200×200 acuan wilayah unknown untuk evaluasi SAD & MSE
├── src/
│   ├── config.py            # Konfigurasi deterministik (SEED=42), crop ROI, dan 5 pasangan
│   ├── io_utils.py          # I/O citra EXIF-aware dan audit metadata EXIF
│   ├── matting.py           # Closed-Form Matting (Levin et al., 2008) + dekontaminasi tepi
│   ├── harmonization.py     # CIE Lab color harmonization (mean & std per kanal) + statistik
│   ├── blending.py          # Alpha Blending (feathering) & Poisson cv2.NORMAL_CLONE
│   ├── metrics.py           # Evaluasi SAD, MSE, PSNR, SSIM, dan LPIPS
│   ├── trimap_gen.py        # Utilitas pembentuk trimap & crop 200×200
│   └── pipeline.py          # Orkestrasi eksperimen lengkap, ablation, & mode live demo
├── outputs/                 # Dihasilkan otomatis oleh run_all.py (tabel, grid, plot, uji buta)
├── run_all.py               # Satu perintah untuk mereproduksi seluruh hasil + mode live demo
├── experiments.ipynb        # Notebook interaktif untuk inspeksi visual & reproduksi
├── requirements.txt         # Daftar dependensi Python
├── HIPOTESIS.md             # Hipotesis awal (di-commit sebelum eksperimen) & perbandingan hasil
├── LOGBOOK.md               # Catatan progres pengerjaan bertahap
└── AI_DECLARATION.md        # Deklarasi penggunaan AI beserta contoh kesalahan AI
```

---

## 3. Cara Menjalankan (Reproducibility)

### A. Setup Virtual Environment
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
> *Catatan bobot pretrained:* Bobot AlexNet untuk metrik `lpips` tidak di-commit ke repositori dan akan diunduh otomatis oleh pustaka `lpips` saat pertama kali dijalankan.

### B. Reproduksi Seluruh Tabel, Gambar, dan Plot dari `data/raw/`
```powershell
python run_all.py
```
Atau buka dan jalankan **`experiments.ipynb`** menggunakan kernel `.venv` (memanggil modul `src/` dan `SEED = 42` yang sama persis).

### C. Mode Live Demo
Pipeline menerima langsung path citra *foreground*, *mask/trimap* (otomatis mendeteksi trimap 3-level maupun mask biner), dan *background* baru beserta parameter yang dapat diubah di tempat:

```powershell
python run_all.py --demo `
  --fg path/to/unseen_fg.jpg `
  --mask path/to/unseen_mask_or_trimap.png `
  --bg path/to/unseen_bg.jpg `
  --eps 1e-6 `
  --feather 3 `
  --harm-strength 1.0
```

Parameter opsional lain: `--fg-erode`, `--bg-dilate`, `--cx`, `--cy`, `--scale`, `--angle`, `--out`.

---

## 4. Pernyataan Izin Foto & Etika Data

Seluruh 13 foto asli di `data/raw/` dipotret langsung oleh penulis menggunakan kamera ponsel pribadi (`Samsung SM-A236E`, metadata EXIF utuh) di lingkungan kampus ITS (`20-12-2026`) dan tempat tinggal pribadi (`21-12-2026`), masing-masing disertai penanda kertas NRP (`5054241017`) dan tanggal.

- Seluruh subjek utama komposit adalah benda mati milik pribadi (inhaler, gantungan kunci koala, bando telinga kucing, tas ransel, dan dompet); **tidak ada wajah atau identitas orang lain yang ditampilkan** pada hasil eksperimen.
- Pada dua foto acuan ruang kelas (`20261220_114113.jpg` & `20261220_114120.jpg`), bagian tepi atas memuat sebagian tangan/baju rekan yang duduk di meja yang sama; pengambilan foto dilakukan dengan sepengetahuan yang bersangkutan, dan area tepi atas tersebut dipotong (*cropped*) dari area kerja eksperimen. Foto latar lain (`20261220_101653.jpg` dan `20261220_101515.jpg`) tetap disimpan di `data/raw/` sebagai bagian dari koleksi foto personal, namun tidak digunakan dalam 5 pasangan komposit utama.
- Seluruh foto tidak dimanipulasi atau dihasilkan oleh AI generatif.
