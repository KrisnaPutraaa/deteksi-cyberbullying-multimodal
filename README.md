# Deteksi Cyberbullying Multimodal pada Platform X

Kode Tugas Akhir **Putu Satya Krisnaputra (1301220260)**, S1 Informatika, Fakultas Informatika, Telkom University.
Pembimbing: Dr. Erwin Budi Setiawan, S.Si., M.T.

**Judul:** Deteksi Cyberbullying Multimodal pada Platform X Menggunakan Fitur VGG16 dan Hybrid CNN-BiLSTM dengan Ekspansi Fitur GloVe

**Demo (jalan di browser):** https://huggingface.co/spaces/Krizpakez/deteksi-cyberbullying-multimodal

## Ringkasan

- **Data:** 43.656 unggahan Platform X berbahasa Indonesia (teks + gambar), label cyberbullying / bukan.
  Dibagi dengan *stratified group 5-fold*. Pemenang tiap skenario dipilih dari **Macro-F1 validasi**, bukan dari data uji.
- **Teks:** TF-IDF, lalu ekspansi fitur GloVe (GloVe dilatih sendiri dari korpus X, berita, dan gabungan).
  Metode ekspansi berbobot: fitur TF-IDF yang bernilai 0 diisi dengan TF-IDF kata mirip × skor kemiripan.
- **Model teks:** CNN, BiLSTM, dan Hybrid CNN-BiLSTM.
- **Gambar:** VGG16 ImageNet beku (GAP 512 dimensi) → Dense 128.
- **Gabungan:** *late fusion* P = w·P_teks + (1−w)·P_gambar, dengan w dipilih dari data validasi.

## Hasil (rata-rata akurasi uji 5 fold, versi final rK3)

| Skenario | Isi | CNN | BiLSTM / Hybrid |
|---|---|---|---|
| SK1 | Baseline (unigram, tanpa ekspansi) | 81,56% | 83,15% |
| SK2 | N-gram (pemenang: CNN uni-bi, BiLSTM uni-tri) | 81,79% | 83,11% |
| SK3 | Ekspansi GloVe (CNN: X Top-20 berbobot; BiLSTM: tanpa ekspansi) | 82,13% | 83,11% |
| SK4 | Hybrid gabungan konfigurasi optimal (pemenang) | | 83,24% |
| SK5 | Multimodal: Teks + VGG16 (*late fusion*) | | **83,62%** (Macro-F1 82,80%, AUC 0,894) |

SK4 → SK5 naik +0,38 poin di 5/5 fold (McNemar p = 4,4×10⁻⁸). Rincian lengkap ada di folder `hasil/`.

## Struktur repo

```
persiapan_data/   pra-proses teks, korpus GloVe, latih GloVe, ekstraksi fitur VGG16
kode/             pipeline eksperimen (dipanggil berantai: rK3 → rK2 → rK1 → rS → rF/r3 → inti_r3)
notebook/         notebook Google Colab yang dipakai untuk menjalankan eksperimen
hasil/
  SK1_baseline/  SK2_ngram/  SK3_ekspansi_glove/  SK4_hybrid/  SK5_multimodal/
  uji_dan_data_independen/   (uji signifikansi, data independen, uji ulang OCR)
model_demo/       skrip + notebook untuk melatih ulang model final (fold 0) yang dipakai di demo
demo_web/         kode demo web (inferensi di browser dengan JavaScript + TensorFlow.js)
```

### Skenario dan perintah

Semua skenario dijalankan dari satu pipeline. Skrip `rK3_eksperimen.py` memakai modul-modul sebelumnya tanpa mengubahnya.

| Skenario | Perintah | Hasil |
|---|---|---|
| SK1, SK2 | `python rK2_eksperimen.py s1 s2` (hasil disalin ke awalan rK3) | `hasil/SK1_baseline`, `hasil/SK2_ngram` |
| SK3 | `python rK3_eksperimen.py s3` | `hasil/SK3_ekspansi_glove` |
| SK4 | `python rK3_eksperimen.py s4` | `hasil/SK4_hybrid` |
| SK5 | `python rK3_eksperimen.py s5` | `hasil/SK5_multimodal` |
| Uji signifikansi, data independen | `python rK3_eksperimen.py uji indep` | `hasil/uji_dan_data_independen` |
| Uji ulang Teks+OCR | `python rK3_ulang_ocr.py` | `hasil/uji_dan_data_independen` |

## Cara menjalankan

1. Siapkan data dengan skrip di `persiapan_data/`:
   1. `r2_1_siapkan_data.py`
   2. `r2_2_siapkan_korpus.py`
   3. `latih_glove_r2.py`
   4. `r2_3_ekstrak_vgg16.py`
2. Taruh `data_lengkap.csv`, `fitur_vgg16_gap.npy`, `ocr_v2.csv` di `kode/hasil_r3/`, dan GloVe di `kode/glove/`.
3. Jalankan perintah pada tabel di atas, atau gunakan notebook di `notebook/` (Google Colab GPU).

Lingkungan yang dipakai: Python 3, TensorFlow 2.21 / Keras 3, scikit-learn, pandas, numpy, Sastrawi.

## Data

Dataset dan gambar **tidak disertakan** karena berisi unggahan pengguna Platform X. Folder `hasil/` hanya berisi ringkasan angka.
