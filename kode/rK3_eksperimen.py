"""
rK3 — rK2 + S4.3: HYBRID GABUNGAN KONFIGURASI OPTIMAL (permintaan pembimbing, 30 Nov 2026)
==========================================================================================
Permintaan: "CNN yang Top-20 digabungkan dengan BiLSTM yang paling optimal".
Model baru (satu varian, ditetapkan SEBELUM dijalankan):
  Hybrid gabungan = 2 cabang dalam SATU model, dilatih bersama:
    cabang CNN    : input = konfigurasi pemenang CNN di S3   (unigram-bigram + ekspansi X Top-20 berbobot)
                    layer = sama dengan paper_cnn  (Conv1D 64/5 -> MaxPool 5 -> Dropout 0,3 -> Flatten)
    cabang BiLSTM : input = konfigurasi pemenang BiLSTM di S3 (unigram-trigram, tanpa ekspansi)
                    layer = sama dengan paper_bilstm1 (BiLSTM 64 input 1 langkah -> LeakyReLU -> Dropout 0,8 -> GlobalMaxPool)
    gabung        : Concatenate -> Dense 32 ReLU -> Dense 1 sigmoid
  Pengaturan latihan sama dengan jalur paper (10.000 fitur, min_df 25, 5 epoch, seed 42, 5 fold).

ATURAN (dikunci sebelum run; semua hasil dilaporkan):
  S1-S2 : sama dengan rK2 (cache, tidak dilatih ulang).
  S3    : sama dengan rK2 + TAMBAHAN untuk BiLSTM: ekspansi Top-1 (3 korpus x rujukan/berbobot = 6 varian baru).
          Pemenang BiLSTM = Macro-F1 VALIDASI dari 31 varian (bila Top-1 tidak lebih baik, tetap tanpa ekspansi).
          CNN tidak berubah (25 varian, cache).
  S4    : kandidat = 13 varian rK2 (cache) + Hybrid gabungan (baru). Pemenang = Macro-F1 VALIDASI.
  S5, Uji, Independen : sama dengan rK2, memakai pemenang S4 (dilatih ulang HANYA bila pemenang berubah).
Hasil berawalan rK3_ (hasil rK2 tidak ditimpa).
Membutuhkan (TIDAK diubah): rK2_eksperimen.py, rK1_eksperimen.py, rS_eksperimen.py, inti_r3.py, rF_eksperimen.py, r3_eksperimen.py
"""
import shutil
import sys

import pandas as pd

import rK2_eksperimen as K2
K = K2.K
S, I, R, FZ = K.S, K.I, K.R, K.FZ

PFX = "rK3"
K.PFX = S.PFX = K2.PFX = PFX
GAB = "gab_optimal"

# --------------------------------------------------------------- konfigurasi cabang (dibaca dari pemenang S2/S3)
def _salin_dari_rK2():
    for n in ["s1_ringkasan.txt", "s2_pemenang.json", "s2_ringkasan.txt"]:
        a, b = I.DIR_HASIL / f"rK2_{n}", I.DIR_HASIL / f"{PFX}_{n}"
        if a.exists() and not b.exists():
            shutil.copy(a, b)


def cabang():
    p2, p3 = S._s2(), I.baca_json(f"{PFX}_s3_pemenang.json")
    if not p3:
        raise SystemExit("Jalankan rK3 s3 dulu.")
    out = {}
    for a in ["paper_cnn", "paper_bilstm1"]:
        t0 = dict(S.DASAR, arsitektur=a, ngram=p2["per_model"][a])
        out[a] = K.t_var(t0, K.v_dari(p3[a]))
    return out


def t_gab():
    c = cabang()
    return dict(S.DASAR, arsitektur=GAB, cnn=c["paper_cnn"], bil=c["paper_bilstm1"])


# --------------------------------------------------------------- model & run (inti_r3 tidak diubah; run_teks dibungkus)
def model_gab(Fc, Fb, k):
    import keras
    from keras import layers
    ic = keras.Input(shape=(Fc,), name="tfidf_c")
    xc = layers.Reshape((Fc, 1))(ic)
    xc = layers.Conv1D(64, 5, activation="relu", padding="same")(xc)
    xc = layers.MaxPooling1D(k["paper_pool"])(xc)
    xc = layers.Flatten()(layers.Dropout(0.3)(xc))
    ib = keras.Input(shape=(Fb,), name="tfidf_b")
    xb = layers.Reshape((1, Fb))(ib)
    xb = layers.Bidirectional(layers.LSTM(64, return_sequences=True))(xb)
    xb = layers.Dropout(0.8)(layers.LeakyReLU(0.001)(xb))
    xb = layers.GlobalMaxPooling1D()(xb)
    x = layers.Concatenate()([xc, xb])
    x = layers.Dense(k["paper_dense"], activation="relu")(x)
    m = keras.Model({"tfidf_c": ic, "tfidf_b": ib}, layers.Dense(1, activation="sigmoid")(x))
    m.compile(optimizer=keras.optimizers.Adam(learning_rate=k["lr"]), loss="binary_crossentropy")
    return m


def _sub(t, nama):
    return dict(t[nama], ocr=t.get("ocr", False))


def kunci_gab(t):
    return f"{GAB}[{I.kunci_teks(_sub(t, 'cnn'))}][{I.kunci_teks(_sub(t, 'bil'))}]"


_run_asli = I.run_teks
_kunci_asli = I.kunci_teks


def run_teks_k3(df, t, split, k=None, konflik=False):
    if t.get("arsitektur") != GAB:
        return _run_asli(df, t, split, **({"k": k} if k is not None else {}), konflik=konflik)
    k = dict(I.KONFIG_PAPER)
    nama = I.nama_split(split) + ("_konflik" if konflik else "")
    s = I.ambil_split(df, split, konflik)
    y = {b: s[b]["label"].values for b in s}

    def fn():
        Xc, ukc, _, ic = I.fitur_teks(s, _sub(t, "cnn"), k, nama)
        Xb, ukb, _, ib = I.fitur_teks(s, _sub(t, "bil"), k, nama)
        X = {b: {"tfidf_c": Xc[b]["tfidf"], "tfidf_b": Xb[b]["tfidf"]} for b in s}
        I.atur_seed(I.SEED)
        p, ep, dt = I.latih(model_gab(ukc[0], ukb[0], k), X, y, k)
        return p, ep, dt, {"cnn": ic, "bilstm": ib}
    return I.jalankan(f"teks|{kunci_gab(t)}|{nama}", fn, s)


def kunci_teks_k3(t):
    return kunci_gab(t) if t.get("arsitektur") == GAB else _kunci_asli(t)


I.run_teks, I.kunci_teks = run_teks_k3, kunci_teks_k3


# --------------------------------------------------------------- S3: rK2 + Top-1 untuk BiLSTM
TOP1 = [(k, 1, m) for m in K.METODE for k in R.KORPUS]


def s3(df):
    p2, pem, L = S._s2(), {}, []
    asli = K.VAR
    try:
        for a, nama in S.MODEL.items():
            K.VAR = asli + (TOP1 if a == "paper_bilstm1" else [])
            t0 = dict(S.DASAR, arsitektur=a, ngram=p2["per_model"][a])
            judul = f"rK3 S3 EKSPANSI — {nama} ({t0['ngram']})" + (" + Top-1" if a == "paper_bilstm1" else "")
            v, Lx, b = K._blok(df, f"{PFX}_s3_{a}", judul, t0)
            pem[a] = K._p(v)
            L += Lx + [""]
    finally:
        K.VAR = asli
    I.tulis_json(f"{PFX}_s3_pemenang.json", pem)
    I.tulis(f"{PFX}_s3_ringkasan.txt", "\n".join(L))


# --------------------------------------------------------------- S4: 13 varian rK2 + Hybrid gabungan
def s4(df):
    import numpy as np
    p2 = S._s2()
    t0 = dict(S.DASAR, arsitektur=S.HYBRID, ngram=p2["ngram_hybrid"])
    lab = {K.nm_var(v): K.t_var(t0, v) for v in K2.VAR_S4}
    nama_gab = "Hybrid gabungan optimal (CNN S3 + BiLSTM S3)"
    lab[nama_gab] = t_gab()
    H = {n: FZ.lf(df, t) for n, t in lab.items()}
    rows, pf, oof = [], [], {}
    for n, h in H.items():
        d, o = I.rekap(n, h)
        rows.append(d); pf += I.per_fold(n, h); oof[n] = o
    A = pd.DataFrame(rows)
    menang = A.loc[A["val_macro_f1"].idxmax(), "model"]
    uji = S.holm_isi([FZ.banding(df, f"{n} vs tanpa ekspansi", H[n], H["tanpa ekspansi"]) for n in H if n != "tanpa ekspansi"])
    c = cabang()
    L = [f"{PFX} S4 — S4.1 Hybrid tanpa ekspansi, S4.2 ekspansi berbobot, S4.3 Hybrid gabungan konfigurasi optimal", "=" * 110,
         f"Cabang CNN    : {I.kunci_teks(c['paper_cnn'])}", f"Cabang BiLSTM : {I.kunci_teks(c['paper_bilstm1'])}",
         "Rata-rata 5 fold (uji); pemenang = Macro-F1 VALIDASI", I.tabel(rows).to_string(index=False),
         f"PEMENANG S4 (validasi): {menang}", "",
         f"McNemar tiap varian vs TANPA ekspansi (koreksi Holm, {len(uji)} uji):", pd.DataFrame(uji).to_string(index=False),
         "", "Per fold:", pd.DataFrame(pf).to_string(index=False)]
    R.simpan_oof(f"r3_{PFX}_s4_oof.csv", oof, df)
    if menang == nama_gab:
        p = {"arsitektur": GAB, "cnn": lab[menang]["cnn"], "bil": lab[menang]["bil"]}
    else:
        v = {K.nm_var(v_): v_ for v_ in K2.VAR_S4}[menang]
        p = dict(K._p(v), ngram=t0["ngram"])
    I.tulis_json(f"{PFX}_s4_pemenang.json", dict(p, nama=menang))
    I.tulis(f"{PFX}_s4_ringkasan.txt", "\n".join(L))


def teks_akhir_k3():
    p = I.baca_json(f"{PFX}_s4_pemenang.json")
    if not p:
        raise SystemExit("Jalankan s4 dulu.")
    if p.get("arsitektur") == GAB:
        return dict(S.DASAR, arsitektur=GAB, cnn=p["cnn"], bil=p["bil"])
    return K.t_var(dict(S.DASAR, arsitektur=S.HYBRID, ngram=p["ngram"]), K.v_dari(p))


S.teks_akhir = teks_akhir_k3

LANGKAH = {"s3": s3, "s4": s4, "s5": S.s5, "uji": K.uji, "indep": S.indep}

if __name__ == "__main__":
    pilih = [a for a in sys.argv[1:] if a in LANGKAH] or list(LANGKAH)
    _salin_dari_rK2()
    df = I.muat_data()
    print(f"Data: {len(df)} baris | rK3: rK2 + S4.3 Hybrid gabungan konfigurasi optimal | 5 fold", flush=True)
    for nama in pilih:
        print(f"\n######## {nama.upper()} (rK3) ########", flush=True)
        LANGKAH[nama](df)
