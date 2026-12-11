"""
rK2 — rK1 + PERBAIKAN HYBRID: input 1 langkah (sama dengan BiLSTM)
==================================================================
Latar: di rK1 Hybrid memakai input n langkah, padahal BiLSTM n langkah terbukti gagal belajar sehingga
BiLSTM dipakai dengan input 1 langkah. Bagian BiLSTM di dalam Hybrid kena masalah yang sama
(S4.1 rK1 = 80,47). Perbaikan teknis: Hybrid = paper1 (CNN-BiLSTM, input 1 langkah).
Bukti sebelumnya (rP1, 5 fold, unigram): Hybrid input 1 langkah 83,10.

ATURAN (ditetapkan SEBELUM dijalankan; semua hasil dilaporkan):
  S1-S3 : SAMA PERSIS dengan rK1 (dipakai ulang dari cache, tidak dilatih ulang).
  S4    : Hybrid paper1, n-gram Hybrid sama dengan rK1; kandidat = tanpa ekspansi (S4.1) +
          12 varian ekspansi BERBOBOT (3 korpus x Top-5/10/15/20). Metode rujukan tidak diulang
          karena di S3 kalah dari metode berbobot. Pemenang = Macro-F1 VALIDASI (rata-rata 5 fold).
  S5, Uji, Independen : sama dengan rK1, memakai Hybrid pemenang S4.
Jalankan per SK (notebook Colab_rK2_per_SK.ipynb). Hasil berawalan rK2_.
Membutuhkan (TIDAK diubah): rK1_eksperimen.py, rS_eksperimen.py, inti_r3.py, rF_eksperimen.py, r3_eksperimen.py
"""
import sys

import rK1_eksperimen as K
S, I, R, FZ = K.S, K.I, K.R, K.FZ

PFX = "rK2"
K.PFX = S.PFX = PFX
S.HYBRID = "paper1"
VAR_PENUH = list(K.VAR)
VAR_S4 = [v for v in VAR_PENUH if v[1] == 0 or v[2] == "b"]


def s4(df):
    import pandas as pd
    p2 = S._s2()
    t0 = dict(S.DASAR, arsitektur=S.HYBRID, ngram=p2["ngram_hybrid"])
    lab = {K.nm_var(v): v for v in VAR_S4}
    A, i, L = R.skenario(df, f"{PFX}_s4", f"rK2 S4 HYBRID (input 1 langkah) — S4.1 tanpa & S4.2 dengan ekspansi berbobot ({t0['ngram']})",
                         list(lab), lambda s: K.t_var(t0, lab[s]), "ekspansi")
    H = {v: FZ.lf(df, K.t_var(t0, v)) for v in VAR_S4}
    uji = S.holm_isi([FZ.banding(df, f"{K.nm_var(v)} vs tanpa", H[v], H[VAR_S4[0]]) for v in VAR_S4[1:]])
    L.insert(1, "Baris 'tanpa ekspansi' = S4.1; baris lain = S4.2. Hybrid = paper1 (CNN-BiLSTM, input 1 langkah).")
    L += ["", f"McNemar tiap varian vs TANPA ekspansi (koreksi Holm, {len(uji)} uji):", pd.DataFrame(uji).to_string(index=False)]
    I.tulis_json(f"{PFX}_s4_pemenang.json", dict(K._p(VAR_S4[i]), ngram=t0["ngram"]))
    I.tulis(f"{PFX}_s4_ringkasan.txt", "\n".join(L))


LANGKAH = {"s1": K.s1, "s2": K.s2, "s3": K.s3, "s4": s4, "s5": S.s5, "uji": K.uji, "indep": S.indep}

if __name__ == "__main__":
    pilih = [a for a in sys.argv[1:] if a in LANGKAH] or list(LANGKAH)
    df = I.muat_data()
    print(f"Data: {len(df)} baris | rK2: rK1 + Hybrid input 1 langkah (paper1) | 5 fold", flush=True)
    for nama in pilih:
        print(f"\n######## {nama.upper()} (rK2) ########", flush=True)
        LANGKAH[nama](df)
