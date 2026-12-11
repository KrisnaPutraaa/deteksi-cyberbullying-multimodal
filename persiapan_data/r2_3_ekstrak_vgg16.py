"""
R2 LANGKAH 4 — EKSTRAKSI FITUR GAMBAR VGG16 (semua data gabungan)
=================================================================
Jalankan SETELAH r2_1_siapkan_data.py :   python r2_3_ekstrak_vgg16.py

VGG16 bobot ImageNet, include_top=False, BEKU (tidak dilatih). Gambar 224x224 RGB -> preprocess_input
VGG16 -> block5_pool -> Global Average Pooling = 512 fitur per gambar.
Bisa DIHENTIKAN dan DILANJUTKAN: progres disimpan tiap beberapa ratus gambar.
Perkiraan waktu di CPU: 1-3 jam untuk +-45 ribu gambar (perkiraan sisa waktu tampil di layar).

Keluaran (hasil_r2/): fitur_vgg16_gap.npy (N, 512), fitur_vgg16_info.json
Urutan baris fitur = urutan baris data_gabungan.csv.
"""
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image

import config_r2 as C

UKURAN, BATCH = 224, 32
P_FITUR = C.DIR_DATA / "fitur_vgg16_gap.npy"
P_PROGRES = C.DIR_DATA / "fitur_vgg16_progres.json"


def muat(p):
    try:
        with Image.open(p) as im:
            return np.asarray(im.convert("RGB").resize((UKURAN, UKURAN), Image.BILINEAR), dtype=np.float32), True
    except Exception:
        return np.zeros((UKURAN, UKURAN, 3), np.float32), False


def selesai():
    if not (P_FITUR.exists() and P_PROGRES.exists()):
        return False
    pr = json.loads(P_PROGRES.read_text())
    return pr["selesai"] >= pr["total"]


def main():
    import tensorflow as tf
    from tensorflow.keras.applications.vgg16 import VGG16, preprocess_input

    d = pd.read_csv(C.DIR_DATA / "data_gabungan.csv", dtype=str)
    n = len(d)
    pr = json.loads(P_PROGRES.read_text()) if P_PROGRES.exists() else {"selesai": 0, "total": n, "gagal": []}
    if pr["total"] != n or not P_FITUR.exists():
        pr = {"selesai": 0, "total": n, "gagal": []}
        np.lib.format.open_memmap(P_FITUR, mode="w+", dtype=np.float32, shape=(n, 512)).flush()
    if pr["selesai"] >= n:
        print("Fitur VGG16 sudah lengkap.")
        return
    fitur = np.load(P_FITUR, mmap_mode="r+")
    bobot = None if os.environ.get("R2_VGG_BOBOT") == "none" else "imagenet"   # "none" hanya untuk uji coba
    model = VGG16(weights=bobot, include_top=False, pooling="avg", input_shape=(UKURAN, UKURAN, 3))
    model.trainable = False
    print(f"TensorFlow {tf.__version__} | {n} gambar | mulai dari {pr['selesai']}", flush=True)

    t0, mulai0 = time.time(), pr["selesai"]
    with ThreadPoolExecutor(4) as ex:
        for s in range(pr["selesai"], n, BATCH):
            jalur = d["gambar"].iloc[s:s + BATCH].tolist()
            hasil = list(ex.map(muat, jalur))
            x = preprocess_input(np.stack([h[0] for h in hasil]))
            fitur[s:s + len(jalur)] = model.predict(x, verbose=0)
            pr["gagal"] += [d["id"].iloc[s + i] for i, h in enumerate(hasil) if not h[1]]
            pr["selesai"] = s + len(jalur)
            if (s // BATCH) % 10 == 0 or pr["selesai"] == n:
                fitur.flush()
                P_PROGRES.write_text(json.dumps(pr))
                laju = (pr["selesai"] - mulai0) / max(time.time() - t0, 1e-6)
                print(f"  {pr['selesai']}/{n} gambar | {laju:.1f} gambar/detik | sisa ~"
                      f"{(n - pr['selesai']) / max(laju, 1e-6) / 60:.0f} menit", flush=True)
    fitur.flush()
    P_PROGRES.write_text(json.dumps(pr))
    info = {"model": "VGG16 ImageNet, include_top=False, pooling=avg (GAP), beku",
            "input": "224x224 RGB, preprocess_input VGG16", "dimensi": 512, "jumlah": n,
            "gagal_dibaca": len(pr["gagal"]), "tensorflow": tf.__version__}
    (C.DIR_DATA / "fitur_vgg16_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"\nSelesai. Gambar gagal dibaca: {len(pr['gagal'])} (fiturnya nol).")


if __name__ == "__main__":
    main()
