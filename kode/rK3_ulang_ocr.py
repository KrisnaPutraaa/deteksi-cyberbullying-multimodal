"""
rK3 — RUNNING ULANG Teks + OCR dari nol (permintaan pembimbing, 1 Des 2026)

Tujuan: membuktikan hasil Teks + OCR dengan melatih ulang model, BUKAN membaca cache.
  - Model, data, fold, seed, dan konfigurasi sama persis dengan S5 rK3
    (Hybrid gabungan konfigurasi optimal S4.3; OCR ditambahkan ke teks tweet untuk seluruh data).
  - Hasil latih lama TIDAK dipakai: model Teks + OCR dilatih ulang ke folder baru
    hasil_eksperimen_r3/runs_ulang_ocr/ (folder lama tidak diubah).
  - Teks saja dan VGG16 dibaca dari hasil S5 (pembanding, tidak diubah).
  - Hasil dilaporkan apa adanya, naik atau turun.

Jalankan:  python rK3_ulang_ocr.py
Keluaran:  hasil_eksperimen_r3/rK3_ulang_ocr_ringkasan.txt  dan  r3_rK3_ulang_ocr_oof.csv
"""
import datetime
import shutil

import numpy as np
import pandas as pd

import rK3_eksperimen as K3

I, R, FZ = K3.I, K3.R, K3.FZ


def main():
    mulai = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=7)))
    df = I.muat_data()
    t = K3.teks_akhir_k3()
    to = dict(t, ocr=True)
    print(f"Data: {len(df)} baris | model teks: {I.kunci_teks(t)}", flush=True)

    # 1) Pembanding dari hasil S5 (cache lama, tidak diubah)
    print("\n[1] Teks saja, VGG16, dan Teks + OCR lama (dibaca dari hasil S5) ...", flush=True)
    r_teks = FZ.lf(df, t)
    r_gbr = R.lima_fold(lambda k: I.run_gambar(df, "vgg16", k))
    r_ocr_lama = FZ.lf(df, to)

    # 2) Latih ulang Teks + OCR dari nol ke folder baru
    baru = I.DIR_HASIL / "runs_ulang_ocr"
    if baru.exists():
        shutil.rmtree(baru)
    I.DIR_RUN = baru
    print(f"\n[2] LATIH ULANG Teks + OCR dari nol (5 fold) -> {baru}", flush=True)
    r_ocr = FZ.lf(df, to)
    r_late = [I.late(df, k, r_ocr[k], r_gbr[k]) for k in range(I.N_FOLD)]

    # 3) Ringkasan
    H = {"Teks (S4.3)": r_teks, "Teks + OCR (lama, S5)": r_ocr_lama, "Teks + OCR (ULANG)": r_ocr,
         "Late: Teks + OCR (ULANG) + VGG16": r_late}
    rows, pf, oof = [], [], {}
    for nm, h in H.items():
        d, o = I.rekap(nm, h)
        rows.append(d); pf += I.per_fold(nm, h); oof[nm] = o
    ia, pa = FZ.gabung(r_ocr)
    ib, pb = FZ.gabung(r_teks)
    assert (ia == ib).all()
    y = df.loc[ia, "label"].values
    b, c, p = I.mcnemar(y, pa, pb)
    sel = (((pa >= .5) == y).mean() - ((pb >= .5) == y).mean()) * 100
    fold = sum(a["uji"]["accuracy"] > q["uji"]["accuracy"] for a, q in zip(r_ocr, r_teks))
    fp_t, fn_t = int(((pb >= .5) & (y == 0)).sum()), int(((pb < .5) & (y == 1)).sum())
    fp_o, fn_o = int(((pa >= .5) & (y == 0)).sum()), int(((pa < .5) & (y == 1)).sum())
    selesai = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=7)))
    L = ["rK3 — RUNNING ULANG Teks + OCR dari nol (seluruh data, 5 fold)", "=" * 100,
         f"Mulai   : {mulai:%d-%m-%Y %H:%M:%S} WIB", f"Selesai : {selesai:%d-%m-%Y %H:%M:%S} WIB",
         f"Model teks: {I.kunci_teks(t)}", f"Teks + OCR: {I.kunci_teks(to)}",
         f"Folder hasil latih ulang: {baru}", "",
         "Rata-rata 5 fold (uji)", I.tabel(rows).to_string(index=False), "",
         f"Teks + OCR (ULANG) vs Teks saja: selisih akurasi {sel:+.2f} poin | lebih akurat di {fold}/5 fold | "
         f"McNemar b(hanya OCR benar)={b}, c(hanya Teks benar)={c}, p={p:.2e}",
         f"FP Teks {fp_t} -> Teks+OCR {fp_o} | FN Teks {fn_t} -> Teks+OCR {fn_o}", "",
         "Per fold:", pd.DataFrame(pf).to_string(index=False)]
    I.tulis("rK3_ulang_ocr_ringkasan.txt", "\n".join(L))
    R.simpan_oof("r3_rK3_ulang_ocr_oof.csv", oof, df)
    print("\n" + "\n".join(L), flush=True)


if __name__ == "__main__":
    main()
