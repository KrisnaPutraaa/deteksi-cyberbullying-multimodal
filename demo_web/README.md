---
title: Deteksi Cyberbullying Multimodal
emoji: 🛡️
colorFrom: blue
colorTo: gray
sdk: static
app_file: index.html
pinned: false
short_description: Prototype TA deteksi cyberbullying teks + gambar Platform X
---

# Deteksi Cyberbullying Multimodal pada Platform X

Prototype Tugas Akhir — Putu Satya Krisnaputra (1301220260), S1 Informatika, Telkom University.
Pembimbing: Erwin Budi Setiawan.

- Teks: Hybrid CNN-BiLSTM + ekspansi fitur GloVe Top-20 berbobot (konfigurasi final rK3).
- Gambar: VGG16 ImageNet (beku) → Dense 128.
- Late fusion: P = w·P_teks + (1−w)·P_gambar, w = 0,6, ambang 0,5.

Model dilatih ulang pada fold 0 (seed 42). Akurasi uji fold 0: teks 0,8353, gambar 0,6827, late fusion 0,8404.
Semua inferensi berjalan di browser (JavaScript + TensorFlow.js). Hasil di browser sudah dicek sama dengan
model Keras asli: 807 teks data (selisih probabilitas maks 7e-7) dan fitur VGG16 identik dengan fitur di eksperimen.

Stemming memakai [sastrawijs](https://github.com/damzaky/sastrawijs) (MIT) ditambah tabel koreksi agar hasilnya
sama dengan PySastrawi untuk semua kata di data.
