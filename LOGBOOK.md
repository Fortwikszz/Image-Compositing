# Logbook Pengerjaan — Tugas CPMK 4 (Track M: Matting & Compositing)

- **Nama / NRP:** 5054241017 (`D3=0, D2=1, D1=7`)
- **Track:** Track M — Matting & Compositing
- **Metode Wajib:** Closed-form matting (trimap buatan sendiri), Alpha blending (feathering) vs. Poisson blending (`cv2.NORMAL_CLONE`), Harmonization Lab (pencocokan mean & standar deviasi per kanal)

---

## 20 Desember 2026
- **Apa yang dicoba:**
  - Menghitung penugasan berdasarkan 3 digit terakhir NRP (`017` → Track M, Closed-form matting, `cv2.NORMAL_CLONE`, Lab harmonization).
  - Mengambil 8 foto latar belakang dan foto acuan (*ground truth*) di beberapa lokasi kampus ITS (koridor, gazebo luar ruangan, tangga, ruang kelas, lab komputer, dan meja kelas untuk foto acuan inhaler FreshCare Sakura serta meja kosongnya) lengkap dengan penanda kertas NRP (`5054241017`) dan tanggal (`20-12-2026`).
- **Hasil singkat:**
  - Terkumpul 8 foto asli beresolusi `4080×3060` (Samsung SM-A236E) dengan metadata EXIF utuh, mencakup variasi pencahayaan dalam dan luar ruangan serta 1 pasangan *ground truth* objek nyata di lokasi target (`20261220_114113.jpg` & `20261220_114120.jpg`).
- **Keputusan berikutnya:**
  - Memotret minimal 5 objek foreground di rumah (termasuk minimal 2 objek bertepi halus seperti bulu) dengan pencahayaan dalam ruangan/malam hari agar tercipta perbedaan pencahayaan yang jelas terhadap latar ITS.

## 21 Desember 2026
- **Apa yang dicoba:**
  - Mengambil foto 5 objek foreground di rumah pada malam hari: tas ransel hitam (`20261221_204438.jpg`), bando telinga kucing berbulu (`20261221_204518.jpg`), gantungan kunci koala berbulu (`20261221_204549.jpg`), inhaler FreshCare Sakura (`20261221_204611.jpg`), dan dompet hitam (`20261221_204627.jpg`).
  - Memotret ulang 5 objek rumah tersebut agar seluruhnya memiliki penanda kertas NRP (`5054241017`) dan tanggal (`21-12-2026`) serta memastikan metadata EXIF tetap utuh.
  - Menginisialisasi struktur repositori proyek, memindahkan seluruh 13 foto asli ke `data/raw/`, serta menyusun `LOGBOOK.md`, `HIPOTESIS.md`, dan `AI_DECLARATION.md` sebelum menjalankan eksperimen.
- **Hasil singkat:**
  - Total 13 foto asli dengan EXIF utuh dan penanda NRP tersimpan di `data/raw/`. Syarat minimal 10 foto, minimal 2 objek bertepi halus (koala & bando berbulu), variasi pencahayaan (malam di rumah vs. siang/luar ruangan ITS), dan 1 foto acuan nyata telah terpenuhi.
- **Keputusan berikutnya:**
  - Melakukan commit awal (`HIPOTESIS.md`, `LOGBOOK.md`, `data/raw/`) sebelum implementasi eksperimen.
  - Membuat virtual environment `.venv`, menginstal seluruh dependensi (`requirements.txt`), dan mulai membangun pipeline Track M (`closed-form matting`, `alpha feathering`, `cv2.NORMAL_CLONE`, dan `Lab harmonization`) dalam `src/`, `run_all.py`, dan `experiments.ipynb`.

## 21 Desember 2026 (Lanjutan — Implementasi & Eksperimen Awal)
- **Apa yang dicoba:**
  - Membuat virtual environment `.venv` lokal (Python 3.13.3) dan menginstal dependensi (`numpy`, `scipy`, `opencv-python`, `pillow`, `scikit-image`, `matplotlib`, `pandas`, `pymatting`, `torch`, `torchvision`, `lpips`, `jupyter`).
  - Mengimplementasikan modul modular di `src/` (`io_utils.py`, `matting.py` untuk Closed-Form Matting Levin et al., `harmonization.py` untuk Lab mean/std matching, `blending.py` untuk Alpha Feathering & `cv2.NORMAL_CLONE`, `metrics.py` untuk SAD/MSE/PSNR/SSIM/LPIPS, serta `pipeline.py`), ditambah `run_all.py` (mode reproduksi penuh + mode `--demo` untuk *unseen input*) dan `experiments.ipynb`.
  - Menjalankan eksperimen penuh pada 5 objek personal dan 5 latar belakang ITS, termasuk penyelarasan ECC antara meja kosong (`114120`) dan foto acuan nyata (`114113`), evaluasi SAD/MSE pada 3 crop `200×200`, ablation 5 nilai ($\epsilon$, feather radius, harmonization strength), serta pembuatan lembar uji subyektif buta (`outputs/user_study/`).
- **Hasil singkat:**
  - Seluruh pipeline berjalan deterministik (`SEED=42`) dalam ~46 detik. Closed-form matting menurunkan kesalahan SAD/MSE secara drastis dibanding baseline mask biner pada seluruh crop `200×200` (terutama pada bulu koala dan bando telinga kucing).
  - Visualisasi awal menunjukkan temuan penting: Poisson `NORMAL_CLONE` memicu *color bleeding* / *ghosting* pada objek berbulu (`koala`, `cat_ears`) dan objek gelap di latar terang (`backpack`), sedangkan pencocokan penuh mean/std Lab (`strength=1.0`) mengubah warna intrinsik objek yang kontras tinggi terhadap latar (inhaler pink menjadi kecokelatan, tas hitam menjadi krem).
  - Menemukan dan memperbaiki 3 kendala teknis saat pengujian: *operator precedence bug* di `decontaminate_foreground`, kompatibilitas `torch.load(weights_only=False)` untuk `lpips` di PyTorch 2.6+, serta penyetelan ulang skala panjang sumbu utama Pair 1 GT agar pas dengan `114113`.
- **Keputusan berikutnya:**
  - Mengumpulkan penilaian subyektif buta dari ≥ 5 responden menggunakan gambar di `outputs/user_study/`.
  - Menulis analisis **Perbandingan Hipotesis vs. Hasil** di `HIPOTESIS.md` serta analisis **≥ 3 Kasus Gagal** secara mandiri (tanpa AI).
  - Menyusun slide presentasi 14 halaman (`IF_PPT_Template_1`), merekam video demo ≤ 8 menit, dan berlatih live demo `--demo`.
