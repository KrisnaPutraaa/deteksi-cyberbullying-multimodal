"""
R2 LANGKAH 2 — KORPUS GLOVE (x / berita / gabungan) TANPA KEBOCORAN
===================================================================
Jalankan SETELAH r2_1_siapkan_data.py :   python r2_2_siapkan_korpus.py

Memakai korpus yang sudah dipraproses di revisi sebelumnya (hasil_v2\\korpus_x.txt dan korpus_berita.txt),
lalu disesuaikan dengan pembagian data yang baru:
  - korpus x       : korpus tweet lama + teks data LATIH gabungan, DIKURANGI semua teks yang menjadi
                     data validasi/uji pada split mana pun (fold 0-7). Sama seperti "xtrain" di TA teman.
  - korpus berita  : korpus berita (tidak berubah)
  - korpus gabungan: x + berita
Keluaran: hasil_r2\\korpus_x.txt, korpus_berita.txt, korpus_gabungan.txt, ringkasan_korpus.txt
"""
import shutil

import pandas as pd

import config_r2 as C


def baca(p):
    if not p.exists():
        raise SystemExit(f"Tidak ditemukan: {p}\nPeriksa DIR_REVISI di config_r2.py")
    return [b for b in p.read_text(encoding="utf-8").splitlines() if b.strip()]


def main():
    d = pd.read_csv(C.DIR_DATA / "data_gabungan.csv", dtype=str).fillna("")
    d["fold"] = d["fold"].astype(int)
    terlarang = set(d.loc[d.fold < C.FOLD_AMAN_KORPUS, "teks_v2"])
    latih_aman = d.loc[d.fold >= C.FOLD_AMAN_KORPUS, "teks_v2"].tolist()

    lama = baca(C.KORPUS_X_LAMA)
    kx = pd.Series(lama + latih_aman)
    n0 = len(kx)
    kx = kx[kx.str.split().str.len() >= 2]
    bocor = int(kx.isin(terlarang).sum())
    kx = kx[~kx.isin(terlarang)].drop_duplicates()
    (C.DIR_DATA / "korpus_x.txt").write_text("\n".join(kx), encoding="utf-8")

    print("Menyalin korpus berita ...", flush=True)
    shutil.copyfile(C.KORPUS_BERITA, C.DIR_DATA / "korpus_berita.txt")
    kb = baca(C.DIR_DATA / "korpus_berita.txt")
    with open(C.DIR_DATA / "korpus_gabungan.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(kx))
        f.write("\n")
        f.write("\n".join(kb))

    tok_x = int(kx.str.split().str.len().sum())
    tok_b = sum(len(b.split()) for b in kb)
    L = ["RINGKASAN KORPUS GLOVE REVISI 2", "=" * 60,
         f"Korpus x       : {len(kx)} dokumen, {tok_x} token "
         f"(awal {n0}; {bocor} dibuang karena sama dengan teks validasi/uji)",
         f"Korpus berita  : {len(kb)} dokumen, {tok_b} token",
         f"Korpus gabungan: {len(kx) + len(kb)} dokumen, {tok_x + tok_b} token",
         f"Persentase dokumen: x {len(kx) / (len(kx) + len(kb)):.2%} | berita {len(kb) / (len(kx) + len(kb)):.2%}"]
    teks = "\n".join(L)
    (C.DIR_DATA / "ringkasan_korpus.txt").write_text(teks, encoding="utf-8")
    print(teks)


if __name__ == "__main__":
    main()
