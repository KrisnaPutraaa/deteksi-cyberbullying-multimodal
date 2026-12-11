"""
R2 LANGKAH 1 — GABUNGKAN DATA ANDA + DATA TEMAN, PRAPROSES, BAGI DATA
====================================================================
Jalankan dari folder D:\\TA Krisna Revisi 2 :   python r2_1_siapkan_data.py
(atau cukup jalankan jalankan_r2.py, langkah ini otomatis)

Yang dikerjakan:
  1. Data Anda (5.000, sudah dipraproses di revisi sebelumnya) + dataset teman (CSV text, label, filename)
  2. Baris augmentasi teman (filename diawali "aug_") DIBUANG: itu salinan buatan dari tweet asli,
     kalau ikut bisa bocor ke data uji (nilai jadi terlalu tinggi).
  3. Teks teman dipraproses dengan cara yang SAMA (cleaning, case folding, normalisasi slang,
     stopword Sastrawi + kata informal, stemming Sastrawi, negasi dipertahankan)
  4. Baris yang gambarnya tidak ditemukan / teksnya kosong dibuang (jumlahnya dilaporkan)
  5. Data kembar (gambar identik MD5 atau teks bersih sama) dikelompokkan supaya selalu
     berada di bagian yang sama (latih / validasi / uji)
  6. Dibagi menjadi 20 fold kecil (stratified per label & asal data), lalu dibentuk
     split 80:10:10, 70:15:15, 60:20:20 seperti TA teman

Keluaran (folder hasil_r2/):
  data_gabungan.csv        semua data + kolom sumber, teks_v2, gambar, fold, split_*
  ringkasan_data.txt       statistik untuk Bab 3 (kirim ke Claude)
Perkiraan waktu: 10-30 menit (praproses +-40 ribu tweet & MD5 gambar).
"""
import hashlib
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

import config_r2 as C
from praproses_v2 import Praproses, muat_kamus


# sisa URL di data teman sering terpotong spasi ("https:// x.com/akun/status/123") -> dibuang dulu
POLA_URL = r"https?:/+\s*\S+|\b(?:x|twitter)\.com/\S*|\S+/status/\d+\S*|\bpic\.twitter\.com\S*"


def proses_seri(seri, fungsi, nama):
    t0, hasil, n = time.time(), [], len(seri)
    for i, x in enumerate(seri, 1):
        hasil.append(fungsi(x))
        if i % 5000 == 0 or i == n:
            print(f"  {nama}: {i}/{n} | {time.time() - t0:.0f} detik", flush=True)
    return hasil


def md5_file(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for blok in iter(lambda: f.read(1 << 20), b""):
            h.update(blok)
    return h.hexdigest()


def kelompok(df):
    """Union-find: baris dengan MD5 gambar sama ATAU teks bersih sama = satu kelompok."""
    induk = list(range(len(df)))

    def cari(i):
        while induk[i] != i:
            induk[i] = induk[induk[i]]
            i = induk[i]
        return i

    def satukan(idx):
        idx = list(idx)
        for j in idx[1:]:
            a, b = cari(idx[0]), cari(j)
            if a != b:
                induk[b] = a

    for _, idx in df.groupby("md5").indices.items():
        if len(idx) > 1:
            satukan(idx)
    for _, idx in df.reset_index().groupby("teks_v2")["index"]:
        if len(idx) > 1:
            satukan(idx.values)
    return np.array([cari(i) for i in range(len(df))])


def main():
    C.DIR_DATA.mkdir(exist_ok=True)
    L = ["RINGKASAN DATA REVISI 2 (data Anda + data teman)", "=" * 70]

    # ------------------------------------------------------------------ data Anda
    if not C.CSV_SAYA.exists():
        raise SystemExit(f"Tidak ditemukan: {C.CSV_SAYA}\nPeriksa DIR_REVISI di config_r2.py")
    s = pd.read_csv(C.CSV_SAYA, dtype=str).fillna("")
    saya = pd.DataFrame({
        "id": "saya_" + s["tweet_id"], "sumber": "saya", "text": s["text"], "teks_v2": s["teks_v2"],
        "label": s["label"].astype(int), "butuh_gambar": s["butuh_gambar"],
        "gambar": [str(C.DIR_GAMBAR_SAYA / f"{t}.jpg") for t in s["tweet_id"]]})
    L.append(f"Data Anda          : {len(saya)} (cyberbullying {saya.label.mean():.1%}, perlu gambar "
             f"{(saya.butuh_gambar == '1').sum()})")

    # ------------------------------------------------------------------ data teman
    if not C.CSV_TEMAN.exists():
        raise SystemExit(f"Tidak ditemukan: {C.CSV_TEMAN}\nPeriksa CSV_TEMAN di config_r2.py")
    t = pd.read_csv(C.CSV_TEMAN, dtype=str).fillna("")
    n_awal = len(t)
    aug = t["filename"].str.startswith("aug_")
    t = t[~aug].reset_index(drop=True)
    if C.SAMPEL:
        t = t.sample(n=min(C.SAMPEL, len(t)), random_state=42).reset_index(drop=True)
    L.append(f"Data teman (mentah): {n_awal} | augmentasi dibuang: {int(aug.sum())} | dipakai: {len(t)}")
    print(f"Memproses teks data teman ({len(t)} tweet) ...", flush=True)
    P = Praproses(muat_kamus())
    teman = pd.DataFrame({
        "id": "teman_" + t["filename"].str.replace(r"\.\w+$", "", regex=True), "sumber": "teman",
        "text": t["text"],
        "teks_v2": proses_seri(t["text"].str.replace(POLA_URL, " ", regex=True), P.tweet, "teman"),
        "label": t["label"].astype(int), "butuh_gambar": "",
        "gambar": [str(C.DIR_GAMBAR_TEMAN / f) for f in t["filename"]]})

    d = pd.concat([saya, teman], ignore_index=True)

    # ------------------------------------------------------------------ cek gambar & teks
    print("Memeriksa file gambar ...", flush=True)
    ada = d["gambar"].map(lambda p: Path(p).is_file())
    for src in ["saya", "teman"]:
        hilang = int((~ada & (d.sumber == src)).sum())
        L.append(f"  Gambar tidak ditemukan ({src}): {hilang}")
        if hilang and hilang == int((d.sumber == src).sum()):
            folder = C.DIR_GAMBAR_SAYA if src == "saya" else C.DIR_GAMBAR_TEMAN
            raise SystemExit(f"SEMUA gambar {src} tidak ditemukan. Periksa folder di config_r2.py: {folder}")
    d = d[ada].reset_index(drop=True)
    kosong = d["teks_v2"].str.strip().str.len() == 0
    L.append(f"  Teks kosong setelah praproses (dibuang): {int(kosong.sum())}")
    d = d[~kosong].reset_index(drop=True)

    print(f"Menghitung MD5 {len(d)} gambar ...", flush=True)
    t0, md5 = time.time(), []
    for i, p in enumerate(d["gambar"], 1):
        md5.append(md5_file(p))
        if i % 5000 == 0:
            print(f"  MD5: {i}/{len(d)} | {time.time() - t0:.0f} detik", flush=True)
    d["md5"] = md5

    # ------------------------------------------------------------------ kelompok & fold
    grup = kelompok(d)
    ukuran = pd.Series(grup).value_counts()
    konflik = d.groupby(grup)["label"].nunique()
    L.append(f"  Kelompok data kembar: {int((ukuran > 1).sum())} kelompok, {int(ukuran[ukuran > 1].sum())} baris "
             f"(label berbeda dalam kelompok: {int((konflik > 1).sum())})")
    strata = d["label"].astype(str) + "_" + d["sumber"]
    sgkf = StratifiedGroupKFold(n_splits=C.N_FOLD, shuffle=True, random_state=42)
    d["fold"] = -1
    for k, (_, idx) in enumerate(sgkf.split(d, strata, grup)):
        d.loc[idx, "fold"] = k
    for nama, (uji, val) in C.SPLIT.items():
        d[f"split_{nama.replace(':', '_')}"] = np.where(d.fold.isin(uji), "uji",
                                                        np.where(d.fold.isin(val), "validasi", "latih"))

    # ------------------------------------------------------------------ cek kebocoran
    L += ["", f"Total data gabungan: {len(d)} | cyberbullying {int(d.label.sum())} ({d.label.mean():.1%})",
          "", "Pembagian data:"]
    for nama in C.SPLIT:
        kol = f"split_{nama.replace(':', '_')}"
        baris = []
        for b in ["latih", "validasi", "uji"]:
            x = d[d[kol] == b]
            baris.append(f"{b} {len(x)} (cb {x.label.mean():.1%}, data Anda {int((x.sumber == 'saya').sum())}, "
                         f"perlu gambar {int((x.butuh_gambar == '1').sum())})")
        bocor = 0
        for c in ["md5", "teks_v2"]:
            himp = [set(d.loc[d[kol] == b, c]) for b in ["latih", "validasi", "uji"]]
            bocor += len(himp[0] & himp[1]) + len(himp[0] & himp[2]) + len(himp[1] & himp[2])
        L.append(f"  {nama}: " + " | ".join(baris))
        L.append(f"           kebocoran (gambar/teks sama di dua bagian): {bocor}")

    L += ["", f"Rata-rata panjang teks setelah praproses: {d.teks_v2.str.split().str.len().mean():.1f} kata "
              f"(maks {d.teks_v2.str.split().str.len().max()})", "", "Contoh praproses data teman:"]
    for a, b in d.loc[d.sumber == "teman", ["text", "teks_v2"]].head(4).values:
        L += [f"  ASLI : {a[:110]}", f"  BERSIH: {b[:110]}"]

    kolom = ["id", "sumber", "text", "teks_v2", "label", "butuh_gambar", "gambar", "md5", "fold"] + \
            [f"split_{n.replace(':', '_')}" for n in C.SPLIT]
    d[kolom].to_csv(C.DIR_DATA / "data_gabungan.csv", index=False, encoding="utf-8-sig")
    teks = "\n".join(L)
    (C.DIR_DATA / "ringkasan_data.txt").write_text(teks, encoding="utf-8")
    print("\n" + teks)
    print(f"\nTersimpan: {C.DIR_DATA / 'data_gabungan.csv'}")


if __name__ == "__main__":
    main()
