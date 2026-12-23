# Hipotesis Eksperimen — Tugas CPMK 4 (Track M)

- **NRP:** 5054241017 (`D3=0, D2=1, D1=7`)

---

## Hipotesis Awal

1. **Pengaruh Ketajaman Tepi Objek terhadap Kualitas Matting & Compositing:**
   - Objek dengan tepi yang tegas dan jelas diperkirakan akan menyatu jauh lebih baik dengan latar belakang baru dibandingkan objek dengan tepi halus atau kurang jelas. Pada objek bertepi halus, batas antara *foreground* dan *background* bersifat semi-transparan sehingga lebih rentan menyisakan artefak latar asal saat proses ekstraksi alpha matte maupun blending.

2. **Keterbatasan Orientasi dan Angle Pengambilan Gambar (*Camera Angle*):**
   - Karena setiap objek hanya dipotret dari satu angle, orientasi 3D objek tidak dapat diubah secara bebas saat ditempelkan ke latar belakang baru. Akibatnya, ketika angle foto latar belakang ITS tidak sama dengan angle foto objek asal, hasil komposit akan sulit terlihat menyatu secara perspektif meskipun warna dan tepinya sudah diolah.

3. **Prediksi Perbandingan Metode:**
   - **Alpha Blending (Feathering) vs. Poisson Blending (`cv2.NORMAL_CLONE`):** Alpha Blending akan lebih unggul pada benda benda dengan tepi yang lebih halus/tidak tajam, dengan masih bisa blending benda dengan tepi yang tajam.
   - **Lab Color Harmonization:** Warna benda foreground akan menyesuaikan background namun tidak akan selalu mendapatkan warna yang cocok untuk setiap benda. Karena beda arah pencahayaan akan berpengaruh ke pencahayaan secara menyeluruh.

---

## Perbandingan Hipotesis vs. Hasil Eksperimen

1. **Matting:**
   - Sebagian Sesuai, karna objek yang memiliki tepi kurang jelas bisa mendapatkan angka dari metrik evaluasi yang kompetitif dengan benda yang memiliki tepi yang jelas
2. **Orientasi:**
   - Sesuai, Gambar foreground mendapatkan perspektif/angle yang kurang bisa menyesuaikan dengan backgroundnya, salah satu contoh dengan Ground Truth mendapatkan skor SSIM 0.5, bisa dibilang hasil kurang dekat dengan ground truth
3. **Perbandingan Metode:**
   - Sebagian sesuai, Alpha Blending lebih unggul dibandingkan Poisson blending, namun Harmonization hampir tidak pernah mendapatkan pencahayaan yang cocok untuk membuat gambar terlihat lebih realistis, dan dibuktikan dengan user study bahwa kebanyakan memilih tanpa harmonization