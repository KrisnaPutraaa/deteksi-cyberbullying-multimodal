"""
LATIH MODEL UNTUK PROTOTYPE (web demo) — konfigurasi SAMA PERSIS dengan model akhir rK3 di buku TA
==================================================================================================
Model akhir (buku, Bab 4.5):
  Teks  : Hybrid CNN-BiLSTM gabungan konfigurasi optimal (S4.3)
          cabang CNN    = TF-IDF unigram-bigram + ekspansi GloVe korpus X Top-20 BERBOBOT
          cabang BiLSTM = TF-IDF unigram-trigram tanpa ekspansi
          10.000 fitur, min_df 25, 5 epoch tetap, Adam 0,001, batch 64, bobot kelas seimbang, seed 42
  Gambar: VGG16 ImageNet beku -> GAP 512 -> standardisasi -> Dense 128 -> Dropout 0,5 -> sigmoid
  Fusi  : P = w * P_teks + (1 - w) * P_gambar, w dipilih dari Macro-F1 VALIDASI

Untuk demo, model dilatih SEKALI pada pembagian FOLD 0 (latih/validasi/uji sama dengan eksperimen).
Skrip ini TIDAK mengubah hasil penelitian: angka di buku tetap rata-rata 5 fold yang sudah ada.
Di akhir, akurasi uji fold 0 dibandingkan dengan hasil fold 0 yang tersimpan (cek kesesuaian).

Jalankan di Colab dari folder kode_r3 (berisi inti_r3.py, hasil_r3/, glove/):
    !python latih_model_demo.py
Keluaran: demo_model/  (salin isinya ke folder demo/model/ di repo prototype)
"""
import glob
import json
import os
from pathlib import Path

import numpy as np

import inti_r3 as I

FOLD = 0
KORPUS, TOPN = "x", 20
OUT = Path(os.environ.get("DEMO_OUT", I.DIR / "demo_model"))


def bobot_kemiripan(vocab, idx, top, korpus):
    """Skor kosinus GloVe tiap pasangan (fitur, kata mirip ke-r); < 0 dianggap 0 (sama dengan rK1)."""
    g = I.muat_glove(korpus)
    kata = {i: w for w, i in vocab.items()}
    E = np.stack([g[kata[i]] for i in idx]).astype(np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9
    pos = {int(i): p for p, i in enumerate(idx)}
    T = np.vectorize(pos.get)(top)
    return np.clip(np.einsum("fd,frd->fr", E, E[T]), 0.0, None).astype(np.float32)


def ekspansi_berbobot(X, idx, top, W, blok=2000):
    """Fitur bernilai 0 diisi TF-IDF kata mirip x skor kemiripan (metode berbobot, usulan penelitian)."""
    import scipy.sparse as sp
    out = []
    for a in range(0, X.shape[0], blok):
        D = X[a:a + blok].toarray()
        cur = D[:, idx]
        for r in range(top.shape[1]):
            src = D[:, top[:, r]]
            isi = (cur == 0) & (src > 0)
            cur[isi] = (src * W[:, r][None, :])[isi]
        D[:, idx] = cur
        out.append(sp.csr_matrix(D))
    return sp.vstack(out).tocsr().astype(np.float32)


def model_gab(Fc, Fb, k):
    """Sama persis dengan rK3_eksperimen.model_gab."""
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


def tfidf(ngram, k, teks_latih):
    from sklearn.feature_extraction.text import TfidfVectorizer
    vec = TfidfVectorizer(ngram_range=I.NGRAM[ngram], max_features=k["max_fitur"], min_df=k["min_df"],
                          token_pattern=r"(?u)\b[a-z]+\b", dtype=np.float32)
    return vec.fit(teks_latih)


def hasil_tersimpan(pola):
    p = [f for f in glob.glob(str(I.DIR_RUN / pola)) if "_ocr" not in f]
    return json.loads(Path(p[0]).read_text(encoding="utf-8")) if p else None


def main():
    import keras
    import sklearn
    import tensorflow as tf
    OUT.mkdir(parents=True, exist_ok=True)
    k = dict(I.KONFIG_PAPER)
    df = I.muat_data()
    s = I.split_fold(df, FOLD)
    y = {b: s[b]["label"].values for b in s}
    teks = {b: s[b]["teks_v2"].tolist() for b in s}
    print(f"Fold {FOLD}: latih {len(y['latih'])} | validasi {len(y['validasi'])} | uji {len(y['uji'])}", flush=True)

    # ---------- fitur teks
    vc = tfidf("unigram-bigram", k, teks["latih"])
    vb = tfidf("unigram-trigram", k, teks["latih"])
    idx, top = I.peta_mirip(vc.vocabulary_, KORPUS, TOPN)
    W = bobot_kemiripan(vc.vocabulary_, idx, top, KORPUS)
    X = {b: {"tfidf_c": ekspansi_berbobot(vc.transform(teks[b]).astype(np.float32).tocsr(), idx, top, W),
             "tfidf_b": vb.transform(teks[b]).astype(np.float32).tocsr()} for b in s}
    print(f"TF-IDF CNN {len(vc.vocabulary_)} fitur ({len(idx)} punya kata mirip) | BiLSTM {len(vb.vocabulary_)} fitur",
          flush=True)

    # ---------- latih model teks
    I.atur_seed(I.SEED)
    mt = model_gab(len(vc.vocabulary_), len(vb.vocabulary_), k)
    pt, _, dt = I.latih(mt, X, y, k)
    print(f"Model teks selesai ({dt:.0f} detik)", flush=True)

    # ---------- latih model gambar
    G = I.fitur_gambar(s, "vgg16")
    a = np.load(I.F_VGG).astype(np.float32)[s["latih"].index.values]
    mu, sd = a.mean(0), a.std(0) + 1e-6
    I.atur_seed(I.SEED)
    mg = I.model_gambar(I.KONFIG)
    pg, ep, dg = I.latih(mg, {b: {"gambar": G[b]} for b in s}, y, I.KONFIG)
    print(f"Model gambar selesai (epoch terbaik {ep}, {dg:.0f} detik)", flush=True)

    # ---------- late fusion
    w = I.bobot_late(y["validasi"], pt["validasi"], pg["validasi"])
    pf = w * pt["uji"] + (1 - w) * pg["uji"]
    m = {"teks": I.metrik(y["uji"], pt["uji"]), "gambar": I.metrik(y["uji"], pg["uji"]),
         "late": I.metrik(y["uji"], pf)}

    # ---------- cek kesesuaian dengan hasil fold 0 yang tersimpan (eksperimen buku)
    lama_t = hasil_tersimpan("teks_gab_optimal_paper_cnn_unigram-bigram_x_top20_eksTFIDF_bobot__paper_bilstm1"
                             "_unigram-trigram_-_top0__f0.json")
    lama_g = hasil_tersimpan("gambar_vgg16_f0.json")
    print("\nAkurasi UJI fold 0   demo (baru)   |   eksperimen buku (tersimpan)")
    print(f"  Teks Hybrid       : {m['teks']['accuracy']:.4f}   |   "
          f"{lama_t['uji']['accuracy']:.4f}" if lama_t else f"  Teks Hybrid       : {m['teks']['accuracy']:.4f}")
    print(f"  Gambar VGG16      : {m['gambar']['accuracy']:.4f}   |   "
          f"{lama_g['uji']['accuracy']:.4f}" if lama_g else f"  Gambar VGG16      : {m['gambar']['accuracy']:.4f}")
    print(f"  Late fusion (w={w:.2f}): {m['late']['accuracy']:.4f}")

    # ---------- simpan artefak demo
    for nama, v, ng in [("tfidf_cnn", vc, "unigram-bigram"), ("tfidf_bilstm", vb, "unigram-trigram")]:
        kosakata = {w: int(i) for w, i in v.vocabulary_.items()}
        (OUT / f"{nama}.json").write_text(json.dumps({"ngram": I.NGRAM[ng], "vocabulary": kosakata},
                                                      ensure_ascii=False), encoding="utf-8")
        np.save(OUT / f"{nama}_idf.npy", v.idf_.astype(np.float32))
    np.savez_compressed(OUT / "ekspansi.npz", idx=idx, top=top, W=W)
    np.savez_compressed(OUT / "vgg_norm.npz", mu=mu, sd=sd)
    mt.save(OUT / "model_teks.keras")
    mg.save(OUT / "model_gambar.keras")
    info = {"versi": {"tensorflow": tf.__version__, "keras": keras.__version__, "scikit-learn": sklearn.__version__},
            "w_teks": w, "ambang": 0.5, "fold": FOLD, "seed": I.SEED,
            "ekspansi": f"GloVe korpus {KORPUS} Top-{TOPN} berbobot (cabang CNN)",
            "uji_fold0": {n: {kk: round(float(v), 4) for kk, v in d.items()} for n, d in m.items()},
            "uji_fold0_eksperimen_buku": {"teks": lama_t["uji"] if lama_t else None,
                                          "gambar": lama_g["uji"] if lama_g else None}}
    (OUT / "info_model.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nTersimpan di {OUT}:")
    for f in sorted(OUT.iterdir()):
        print(f"  {f.name:24s} {f.stat().st_size / 1e6:7.2f} MB")


if __name__ == "__main__":
    main()
