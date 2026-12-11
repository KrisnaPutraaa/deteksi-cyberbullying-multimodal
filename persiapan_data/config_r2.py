"""
PENGATURAN REVISI 2  (ubah bagian "LOKASI FILE" sesuai komputer Anda)
=====================================================================
Revisi 2 = data Anda (5.000) + dataset teman (+-40 ribu) digabung, alur skenario mengikuti TA teman:
  Sk1 arsitektur teks + rasio data (+ baseline gambar saja)
  Sk2 komposisi n-gram TF-IDF
  Sk3 ekspansi fitur GloVe (korpus x / berita / gabungan x Top-5/10/15)
  Sk4 multimodal (VGG16) + late fusion
  Sk5 optimasi hyperparameter (Optuna)
"""
import os
from pathlib import Path

DIR_REVISI = Path(os.environ.get("R2_DIR_REVISI", r"D:\TA Krisna Revisi"))
DIR_GAMBAR_SAYA = Path(os.environ.get("R2_GAMBAR_SAYA", r"gambar_saya"))
CSV_TEMAN = Path(os.environ.get("R2_CSV_TEMAN", r"data_teman\dataset_final_v6_1.csv"))
DIR_GAMBAR_TEMAN = Path(os.environ.get("R2_GAMBAR_TEMAN", r"data_teman\images"))

CSV_SAYA = DIR_REVISI / "hasil_v2" / "data_berlabel_v2.csv"
KORPUS_X_LAMA = DIR_REVISI / "hasil_v2" / "korpus_x.txt"
KORPUS_BERITA = DIR_REVISI / "hasil_v2" / "korpus_berita.txt"

# ============================================================== FOLDER HASIL (tidak perlu diubah)
DIR_DATA = Path("hasil_r2")                 # data gabungan, korpus, fitur VGG16
DIR_GLOVE = Path("glove_r2")                # vektor GloVe x / berita / gabungan
DIR_HASIL = Path("hasil_eksperimen_r2")     # hasil Sk1-Sk5

# ============================================================== PENGATURAN EKSPERIMEN
SEEDS = [42]                  # 1 seed seperti TA teman (data uji sudah besar). Bisa [42, 43, 44] kalau waktu cukup.
METRIK_PILIH = "accuracy"     # pemenang tiap skenario dipilih dari metrik ini di data VALIDASI (seperti TA teman)
N_TRIAL_OPTUNA = 10           # jumlah percobaan Sk5 (tiap percobaan melatih 2 model)
KORPUS_EMBEDDING = "gabungan"  # GloVe untuk lapisan embedding cabang sekuensial (tetap di semua skenario)
GLOVE_DIM = 100

# Pembagian data: 20 fold kecil (masing-masing 5%), dibagi menjadi uji / validasi / latih
N_FOLD = 20
SPLIT = {                     # nama: (fold uji, fold validasi); sisanya latih
    "80:10:10": ([0, 1], [2, 3]),
    "70:15:15": ([0, 1, 2], [3, 4, 5]),
    "60:20:20": ([0, 1, 2, 3], [4, 5, 6, 7]),
}
FOLD_AMAN_KORPUS = 8          # fold >= 8 selalu data latih di semua split -> boleh masuk korpus GloVe

# Untuk uji coba cepat saja (0 = pakai semua data)
SAMPEL = int(os.environ.get("R2_SAMPEL", "0"))
