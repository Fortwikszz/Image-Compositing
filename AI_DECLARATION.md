# AI Usage Declaration — Tugas CPMK 4

Dokumen ini mencatat seluruh penggunaan alat bantu AI selama pengerjaan Tugas CPMK 4 sesuai kebijakan mata kuliah EA234503 Visi Komputer. Seluruh foto data personal dipotret sendiri, dan analisis kasus gagal serta perbandingan hipotesis vs. hasil ditulis secara mandiri tanpa AI.

## Log Penggunaan AI

| Alat | Tujuan | Prompt Utama | Bagian dari AI | Yang Saya Ubah |
| :--- | :--- | :--- | :--- | :--- |
| Antigravity (Google DeepMind / Gemini) | Memahami ringkasan tugas dan menentukan penugasan berdasarkan 3 digit terakhir NRP (`017`) | `"my last 3 digit is 017, give me overview on what to do"` | Penjelasan ringkasan aturan Track M, metode wajib, metrik evaluasi, dan rubrik penilaian | Memverifikasi langsung kecocokan hasil pembacaan NRP `017` dengan slide contoh tugas dan menyusun rencana pengambilan foto sendiri |
| Antigravity (Google DeepMind / Gemini) | Mengecek kelengkapan 13 foto personal, metadata EXIF, syarat tepi halus, pencahayaan, dan penanda NRP | `"check the photo folder here"` / `"check"` | Skrip inspeksi EXIF sementara & daftar pengecekan foto di `data/raw/` | Mengambil ulang 5 foto objek rumah dengan penanda NRP + tanggal (`21-12-2026`), mengganti beberapa pilihan objek awal menjadi objek berbulu (koala & bando), dan memindahkan seluruh foto asli ke `data/raw/` |
| Antigravity (Google DeepMind / Gemini) | Menyusun draf awal `LOGBOOK.md`, memparafrase draf `HIPOTESIS.md` dari ide penulis, dan membuat format tabel `AI_DECLARATION.md` | `"make logbook.md, what I did yesterday was taking photo, today taking photo and initialize project; hipotesis.md -> ... u may paraphrase it; declare this use of AI"` | Struktur dan parafrase awal pada `LOGBOOK.md` (baris 1–31), `HIPOTESIS.md` (baris 1–27), dan `AI_DECLARATION.md` (baris 1–26) | Meninjau isi logbook agar sesuai kronologi nyata, melengkapi prediksi perbandingan metode secara mandiri pada `HIPOTESIS.md` sebelum commit, serta memastikan bagian perbandingan hasil tidak ditulis oleh AI |
| Antigravity (Google DeepMind / Gemini) | Menyiapkan `.venv`, menginstal dependensi, serta menulis implementasi awal pipeline Track M (`src/*.py`, `run_all.py`, `experiments.ipynb`, `README.md`, `requirements.txt`) | `"make venv here, install all requirement, and start coding, preferably use ipynb for reproducability"` | Implementasi `src/io_utils.py`, `src/matting.py`, `src/harmonization.py`, `src/blending.py`, `src/metrics.py`, `src/trimap_gen.py`, `src/pipeline.py`, `run_all.py`, dan `experiments.ipynb` | Menjalankan eksekusi end-to-end, memperbaiki bug operator precedence di `matting.py`, menambahkan kompatibilitas PyTorch >= 2.6 di `metrics.py`, menambahkan `binary_fill_holes` pada mask objek padat di `trimap_gen.py`, dan menyesuaikan kalkulasi skala Pair 1 GT berdasarkan inspeksi visual |

---

## Contoh Saran AI yang Salah / Kurang Tepat

### Contoh 1 — Bug *Operator Precedence* pada Dekontaminasi Tepi (`src/matting.py`)
1. **Saran AI yang salah / kurang tepat:** Pada `decontaminate_foreground` (`src/matting.py` baris 217), AI menulis ekspresi `(a > 0.01) & (den[..., None] if den.ndim == 2 else den > 1e-4)` yang mengakibatkan perbandingan `> 1e-4` hanya mengikat cabang `else`, sehingga untuk array 2D hasilnya bertipe `float32` bukan `bool`.
2. **Cara mendeteksi:** Terdeteksi langsung saat menjalankan pengujian `python run_all.py`, yang gagal dengan `TypeError: ufunc 'bitwise_and' not supported for the input types`.
3. **Cara memperbaiki:** Memisahkan normalisasi dimensi terlebih dahulu (`den3 = den[..., None] if den.ndim == 2 else den`) lalu melakukan operasi boolean `(a > 0.01) & (den3 > 1e-4)`.

### Contoh 2 — Kegagalan Pemuatan Bobot LPIPS di PyTorch ≥ 2.6 (`src/metrics.py`) & Estimasi Skala GT Pair 1 (`src/pipeline.py`)
1. **Saran AI yang salah / kurang tepat:** (a) AI memanggil `lpips.LPIPS(net="alex")` langsung tanpa mengantisipasi perubahan default `weights_only=True` pada PyTorch ≥ 2.6, serta (b) menaksir ukuran inhaler GT (`114113`) memakai lebar bounding-box × `1.12` yang membuat hasil tempelan terlihat terlalu besar.
2. **Cara mendeteksi:** (a) Terdeteksi saat eksekusi metrik LPIPS memunculkan `_pickle.UnpicklingError`, dan (b) terdeteksi lewat inspeksi visual `outputs/grids/grid_pair1_inhaler_gt.png` dengan membandingkan ukuran inhaler komposit vs. foto acuan nyata `114113`.
3. **Cara memperbaiki:** (a) Menambahkan pembungkus sementara `torch.load(..., weights_only=False)` khusus saat inisialisasi bobot resmi `lpips` dalam blok `try/finally`, dan (b) mengganti perhitungan skala menggunakan rasio panjang sumbu utama (*major-axis eigenvalue*) hasil PCA antara mask GT dan mask FG.

