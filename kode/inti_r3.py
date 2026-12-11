"""
INTI REVISI 3 — fungsi bersama untuk r3_eksperimen.py, r3_indobert.py, r3_analisis.py
=====================================================================================
Perubahan utama dibanding Revisi 2 (menjawab reviewer ICIMCIS 2026):
  * Data bersih: 722 grup konflik (1.748 baris) TIDAK dipakai (kecuali varian sensitivitas "dengan konflik").
  * 5-fold per grup (kolom fold5): tiap fold bergiliran jadi data UJI; dari 4 fold sisanya diambil
    +-12,5% (per grup) sebagai VALIDASI, sisanya LATIH  ->  +-70 : 10 : 20.  Semua data pernah diuji sekali.
  * Pemilihan model/konfigurasi = rata-rata Macro-F1 VALIDASI di 5 fold (bukan akurasi).
  * Modalitas baru: teks OCR (tulisan di gambar) dan fitur CLIP (pembanding modern VGG16).
Arsitektur teks SAMA dengan Revisi 2 (TF-IDF -> Dense  ||  GloVe -> Conv1D -> MaxPool -> BiLSTM).
Semua run disimpan di hasil_eksperimen_r3/runs/ -> bisa dihentikan dan dilanjutkan.
"""
import json
import math
import os
import time
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", message="The structure of `inputs`")

# ============================================================== LOKASI FILE
DIR = Path(__file__).resolve().parent
DIR_DATA = DIR / "hasil_r3"
DIR_HASIL = Path(os.environ.get("R3_DIR_HASIL", DIR / "hasil_eksperimen_r3"))
DIR_RUN, DIR_CACHE = DIR_HASIL / "runs", DIR_HASIL / "cache"


def _cari(*calon):
    for p in calon:
        if Path(p).exists():
            return Path(p)
    return Path(calon[0])


DIR_GLOVE = _cari(DIR / "glove", DIR.parent / "glove_r2")                       # Colab: ./glove ; PC: ../glove_r2
F_VGG = _cari(DIR_DATA / "fitur_vgg16_gap.npy", DIR.parent / "hasil_r2" / "fitur_vgg16_gap.npy")
F_CLIP = DIR_DATA / "fitur_clip_r3.npy"

# ============================================================== PENGATURAN
N_FOLD = 5
SEED = 42
GLOVE_DIM = 100
KORPUS_EMBEDDING = "gabungan"
METRIK_PILIH = "macro_f1"           # dipilih dari VALIDASI
PAKSA_ARSITEKTUR = "hybrid"         # sesuai judul TA; hasil CNN/BiLSTM tetap dilaporkan sebagai pembanding
SAMPEL = int(os.environ.get("R3_SAMPEL", "0"))   # uji coba cepat (0 = semua data)
EPOCH_UJI = int(os.environ.get("R3_EPOCH", "0"))  # uji coba cepat (0 = normal)

NGRAM = {"unigram": (1, 1), "bigram": (2, 2), "trigram": (3, 3),
         "unigram-bigram": (1, 2), "bigram-trigram": (2, 3), "unigram-trigram": (1, 3)}
KONFIG = {
    "max_fitur": 15000, "maks_token": 80, "dense_tfidf": 256, "filter_cnn": 64, "kernel": 5,
    "unit_rnn": 64, "dense_gabung": 128, "dense_gambar": 128,
    "dropout": 0.5, "lr": 1e-3, "batch": 64, "epoch_maks": 30, "patience": 4, "emb_latih": False,
    "fariz_stride": 5, "fariz_pool": 20, "fariz_langkah": 150,   # arsitektur "fariz": 15000 fitur -> Conv1D stride 5 -> 3000 -> MaxPool 20 -> 150 langkah BiLSTM
}
# arsitektur "fariz" = sesuai penelitian rujukan (Fariz & Setiawan): vektor TF-IDF (+ ekspansi GloVe) LANGSUNG masuk
#                      Conv1D -> MaxPool -> BiLSTM. TANPA lapisan embedding dan tanpa cabang urutan kata.
# Jalur "paper": susunan layer & pengaturan SESUAI paper Fariz & Setiawan (JITK 2025, rujukan [7]):
#   TF-IDF max 10.000 fitur, min_df 25, epoch 5 tetap (tanpa early stopping), dropout 0,8 (hybrid/BiLSTM), 0,3 (CNN).
#   Tidak disebut di paper -> pilihan penulis: pool 5 pada hybrid (= pool model CNN di paper), Dense 32 sebelum
#   keluaran hybrid (= Dense model CNN/BiLSTM di paper), optimizer Adam lr 0,001, batch 64, bobot kelas seimbang.
KONFIG_PAPER = dict(KONFIG, max_fitur=10000, min_df=25, epoch_maks=5, tanpa_es=True, paper_pool=5, paper_dense=32)
# Jalur "tl" (analisis tambahan Sk1, ditetapkan SEBELUM dijalankan, sama untuk ketiga model):
#   input TF-IDF sama dengan jalur paper (10.000 fitur, min_df 25, tanpa embedding),
#   pengaturan latihan gaya TA lama: dropout 0,5, Dense 128, early stopping (patience 4, maks 30 epoch).
#   BiLSTM menerima vektor TF-IDF sebagai 1 langkah x 10.000 nilai.
KONFIG_TL = dict(KONFIG, max_fitur=10000, min_df=25, paper_pool=5)
TEKS_BAWAAN = {"arsitektur": "hybrid", "ngram": "unigram", "korpus": "gabungan", "topn": 10, "ocr": False, "metode": "tambah", "emb": "glove"}
# emb: "glove" = embedding dari vektor GloVe (dibekukan); "acak" = embedding acak yang dilatih dari data (tanpa GloVe)
# metode ekspansi: "tambah" = kata mirip ditambahkan ke akhir teks (versi lama)
#                  "tfidf"  = fitur TF-IDF bernilai 0 diisi nilai kata miripnya (sesuai penelitian rujukan); teks asli tidak diubah
PEMISAH_OCR = "ocrteks"      # penanda awal teks OCR di dalam teks gabungan


# ============================================================== data
_df = None


def muat_data():
    """data_lengkap.csv + teks OCR bersih. Index = urutan baris = urutan fitur VGG16/CLIP."""
    global _df
    if _df is None:
        df = pd.read_csv(DIR_DATA / "data_lengkap.csv", dtype=str).fillna("")
        for c in ["label", "konflik", "fold5"]:
            df[c] = df[c].astype(int)
        o = pd.read_csv(DIR_DATA / "ocr_v2.csv", dtype=str).fillna("")
        df = df.merge(o, on="id", how="left").fillna({"ocr_v2": ""})
        df["ada_ocr"] = (df.ocr_v2 != "").astype(int)
        df["teks_ocr"] = [t if not o else f"{t} {PEMISAH_OCR} {o}" for t, o in zip(df.teks_v2, df.ocr_v2)]
        if SAMPEL:
            rng = np.random.default_rng(0)
            df = df.iloc[np.sort(rng.choice(len(df), SAMPEL, replace=False))]
        _df = df
    return _df


def split_fold(df, k, dengan_konflik=False):
    """Fold k = uji. Validasi = +-12,5% grup dari 4 fold lain (acak per grup, tetap untuk tiap k)."""
    from sklearn.model_selection import GroupShuffleSplit
    uji = df[df.fold5 == k]
    sisa = df[(df.fold5 >= 0) & (df.fold5 != k)]
    gss = GroupShuffleSplit(n_splits=1, test_size=0.125, random_state=SEED + k)
    a, b = next(gss.split(sisa, sisa.label, sisa.grup))
    latih, val = sisa.iloc[a], sisa.iloc[b]
    if dengan_konflik:
        latih = pd.concat([latih, df[df.konflik == 1]]).sort_index()
    return {"latih": latih, "validasi": val, "uji": uji}


def split_kolom(df, kolom):
    """Split tetap (split_silang / split_waktu) dari r3_1_siapkan_data.py."""
    return {b: df[df[kolom] == b] for b in ["latih", "validasi", "uji"]}


def nama_split(split):
    return split if isinstance(split, str) else f"f{split}"


def ambil_split(df, split, dengan_konflik=False):
    return split_kolom(df, split) if isinstance(split, str) else split_fold(df, split, dengan_konflik)


# ============================================================== GloVe & ekspansi (sama dengan Revisi 2)
_glove = {}


def muat_glove(korpus):
    if korpus not in _glove:
        p = DIR_GLOVE / f"glove_{korpus}_{GLOVE_DIM}d.txt"
        vek = {}
        with open(p, encoding="utf-8") as f:
            for b in f:
                q = b.rstrip().split(" ")
                vek[q[0]] = np.asarray(q[1:], dtype=np.float32)
        _glove[korpus] = vek
    return _glove[korpus]


def seed_terms(teks, y, min_pos=3, skor_min=1.15):
    pos, neg = Counter(), Counter()
    for t, l in zip(teks, y):
        (pos if l == 1 else neg).update(t.split())
    return {w: (pos[w] + 1) / (neg[w] + 1) for w in pos if pos[w] >= min_pos and (pos[w] + 1) / (neg[w] + 1) >= skor_min}


def tabel_ekspansi(seed, teks_latih, korpus, topn, min_frek=2):
    g = muat_glove(korpus)
    hit = Counter(w for t in teks_latih for w in t.split())
    kandidat = [w for w, c in hit.items() if c >= min_frek and w in g]
    E = np.stack([g[w] for w in kandidat])
    E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9
    pos = {w: i for i, w in enumerate(kandidat)}
    s_ada = [w for w in seed if w in g and w != PEMISAH_OCR]
    tabel = {}
    for a in range(0, len(s_ada), 1000):
        ss = s_ada[a:a + 1000]
        S = np.stack([g[w] for w in ss])
        S /= np.linalg.norm(S, axis=1, keepdims=True) + 1e-9
        sim = S @ E.T
        for i, w in enumerate(ss):
            if w in pos:
                sim[i, pos[w]] = -np.inf
        top = np.argpartition(-sim, topn, axis=1)[:, :topn]
        for i, w in enumerate(ss):
            urut = top[i][np.argsort(-sim[i, top[i]])]
            tabel[w] = [kandidat[j] for j in urut]
    return tabel


def ekspansi_teks(teks, tabel):
    out = []
    for t in teks:
        kata = t.split()
        ada = set(kata)
        tambah = []
        for w in dict.fromkeys(kata):
            for m in tabel.get(w, ()):
                if m not in ada:
                    ada.add(m)
                    tambah.append(m)
        out.append(" ".join(kata + tambah))
    return out


def teks_split(s, t, nama):
    """Teks per bagian (sudah/ belum diekspansi). Ekspansi hanya dihitung dari data LATIH; di-cache."""
    kol = "teks_ocr" if t["ocr"] else "teks_v2"
    if t["topn"] == 0 or t.get("metode") == "tfidf":
        return {b: s[b][kol].tolist() for b in s}, {"seed_term": 0}
    DIR_CACHE.mkdir(parents=True, exist_ok=True)
    p = DIR_CACHE / f"eks_{nama}_{kol}_{t['korpus']}_top{t['topn']}_n{SAMPEL}.json"
    if p.exists():
        c = json.loads(p.read_text(encoding="utf-8"))
        return c["teks"], c["info"]
    latih = s["latih"][kol].tolist()
    seed = seed_terms(latih, s["latih"]["label"].values)
    tabel = tabel_ekspansi(seed, latih, t["korpus"], t["topn"])
    teks = {b: ekspansi_teks(s[b][kol].tolist(), tabel) for b in s}
    info = {"seed_term": len(seed),
            "kata_tambahan": round(float(np.mean([len(a.split()) - len(b.split()) for a, b in zip(teks["latih"], latih)])), 1)}
    p.write_text(json.dumps({"teks": teks, "info": info}, ensure_ascii=False), encoding="utf-8")
    return teks, info


# ============================================================== fitur
def peta_mirip(vocab, korpus, topn):
    """Untuk setiap fitur unigram TF-IDF yang ada di GloVe: Top-N fitur unigram lain yang paling mirip (kosinus)."""
    g = muat_glove(korpus)
    uni = sorted((i, w) for w, i in vocab.items() if " " not in w and w in g)
    idx = np.array([i for i, _ in uni], dtype=np.int64)
    if len(uni) <= topn:          # mis. n-gram tanpa unigram (bigram/trigram saja): tidak ada fitur yang bisa diekspansi
        return idx[:0], np.zeros((0, topn), dtype=np.int64)
    E = np.stack([g[w] for _, w in uni]).astype(np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9
    top = np.zeros((len(uni), topn), dtype=np.int64)
    for a in range(0, len(uni), 2000):
        sim = E[a:a + 2000] @ E.T
        sim[np.arange(sim.shape[0]), np.arange(a, a + sim.shape[0])] = -np.inf
        tp = np.argpartition(-sim, topn, axis=1)[:, :topn]
        urut = np.argsort(-np.take_along_axis(sim, tp, 1), axis=1)
        top[a:a + 2000] = idx[np.take_along_axis(tp, urut, 1)]
    return idx, top


def ekspansi_tfidf(X, idx, top, blok=2000):
    """Fitur bernilai 0 diisi nilai TF-IDF kata mirip (peringkat 1..N, yang pertama ada di dokumen)."""
    import scipy.sparse as sp
    if len(idx) == 0:
        return X
    out = []
    for a in range(0, X.shape[0], blok):
        D = X[a:a + blok].toarray()
        cur = D[:, idx]
        for r in range(top.shape[1]):
            src = D[:, top[:, r]]
            isi = (cur == 0) & (src > 0)
            cur[isi] = src[isi]
        D[:, idx] = cur
        out.append(sp.csr_matrix(D))
    return sp.vstack(out).tocsr().astype(np.float32)


def fitur_teks(s, t, k, nama):
    from sklearn.feature_extraction.text import TfidfVectorizer
    teks, info = teks_split(s, t, nama)
    vec = TfidfVectorizer(ngram_range=NGRAM[t["ngram"]], max_features=k["max_fitur"], min_df=k.get("min_df", 1) if not SAMPEL else min(k.get("min_df", 1), 2),  # uji cepat: data kecil
                          token_pattern=r"(?u)\b[a-z]+\b", dtype=np.float32)
    vec.fit(teks["latih"])
    hit = Counter(w for x in teks["latih"] for w in x.split())
    kosakata = {w: i + 2 for i, (w, _) in enumerate(hit.most_common())}
    g = muat_glove(KORPUS_EMBEDDING)
    rng = np.random.default_rng(0)
    emb = rng.normal(0, 0.1, (len(kosakata) + 2, GLOVE_DIM)).astype(np.float32)
    emb[0] = 0
    if t.get("emb", "glove") == "glove":
        for w, i in kosakata.items():
            if w in g:
                emb[i] = g[w]
    X = {}
    for b in s:
        seq = np.zeros((len(teks[b]), k["maks_token"]), dtype=np.int32)
        for r, x in enumerate(teks[b]):
            ids = [kosakata.get(w, 1) for w in x.split()][:k["maks_token"]]
            seq[r, :len(ids)] = ids
        X[b] = {"tfidf": vec.transform(teks[b]).astype(np.float32).tocsr(), "token": seq}
    if t.get("metode") == "tfidf" and t["topn"]:
        idx, top = peta_mirip(vec.vocabulary_, t["korpus"], t["topn"])
        nol = X["latih"]["tfidf"].nnz
        for b in X:
            X[b]["tfidf"] = ekspansi_tfidf(X[b]["tfidf"], idx, top)
        info = dict(info, metode="tfidf", fitur_ber_glove=int(len(idx)),
                    tambahan_nonnol_per_dok=round((X["latih"]["tfidf"].nnz - nol) / X["latih"]["tfidf"].shape[0], 1))
    return X, (len(vec.vocabulary_), len(kosakata) + 2), emb, dict(info, n_fitur_tfidf=len(vec.vocabulary_))


_gbr = {}


def fitur_gambar(s, jenis):
    """VGG16 GAP (512) atau CLIP (512); dinormalisasi dengan rata-rata & simpangan baku data LATIH."""
    if jenis not in _gbr:
        a = np.load(F_VGG if jenis == "vgg16" else F_CLIP).astype(np.float32)
        if len(a) != len(pd.read_csv(DIR_DATA / "data_lengkap.csv", usecols=["id"])):
            raise SystemExit(f"Jumlah fitur {jenis} tidak sama dengan data_lengkap.csv")
        _gbr[jenis] = a
    G = {b: _gbr[jenis][s[b].index.values] for b in s}
    mu, sd = G["latih"].mean(0), G["latih"].std(0) + 1e-6
    return {b: (g - mu) / sd for b, g in G.items()}


# ============================================================== model (sama dengan Revisi 2)
def atur_seed(seed):
    import keras
    import tensorflow as tf
    tf.get_logger().setLevel("ERROR")
    import gc
    keras.backend.clear_session()      # buang model run sebelumnya dari memori (cegah RAM penuh pada run panjang)
    gc.collect()
    keras.utils.set_random_seed(seed)


def model_teks(ukuran, emb, k, arsitektur="hybrid"):
    import keras
    from keras import layers
    F, V = ukuran
    if arsitektur.startswith("paper"):
        # "paper" = CNN-BiLSTM, "paper_cnn" = CNN, "paper_bilstm" = BiLSTM; susunan mengikuti paper Fariz
        inp_t = keras.Input(shape=(F,), name="tfidf")
        x = layers.Reshape((F, 1))(inp_t)
        if arsitektur in ("paper1", "paper1_cnn"):
            # Uji B (ditetapkan sebelum dijalankan): SEMUA model menerima vektor TF-IDF sebagai 1 langkah x F nilai,
            # sama dengan BiLSTM input 1 langkah; susunan layer lain = paper. Pooling memakai padding "same".
            x = layers.Reshape((1, F))(inp_t)
            x = layers.Conv1D(64, 5, activation="relu", padding="same")(x)
            x = layers.MaxPooling1D(k["paper_pool"], padding="same")(x)
            if arsitektur == "paper1_cnn":
                x = layers.Flatten()(layers.Dropout(0.3)(x))
            else:
                x = layers.Dropout(0.8)(x)
                x = layers.Bidirectional(layers.LSTM(64, return_sequences=True))(x)
                x = layers.Flatten()(layers.LeakyReLU(0.001)(x))
        elif arsitektur == "paper_bilstm1":      # perbaikan BiLSTM: 1 langkah x F nilai (setting lain = paper)
            x = layers.Reshape((1, F))(inp_t)
            x = layers.Bidirectional(layers.LSTM(64, return_sequences=True))(x)
            x = layers.Dropout(0.8)(layers.LeakyReLU(0.001)(x))
            x = layers.GlobalMaxPooling1D()(x)
        elif arsitektur == "paper_cnn":
            x = layers.Conv1D(64, 5, activation="relu", padding="same")(x)
            x = layers.MaxPooling1D(k["paper_pool"])(x)
            x = layers.Flatten()(layers.Dropout(0.3)(x))
        elif arsitektur == "paper_bilstm":
            x = layers.Bidirectional(layers.LSTM(64, return_sequences=True))(x)
            x = layers.Dropout(0.8)(layers.LeakyReLU(0.001)(x))
            x = layers.GlobalMaxPooling1D()(x)
        else:
            x = layers.Conv1D(64, 5, activation="relu", padding="same")(x)
            x = layers.MaxPooling1D(k["paper_pool"])(x)
            x = layers.Dropout(0.8)(x)
            x = layers.Bidirectional(layers.LSTM(64, return_sequences=True))(x)
            x = layers.Flatten()(layers.LeakyReLU(0.001)(x))
        x = layers.Dense(k["paper_dense"], activation="relu")(x)
        m = keras.Model({"tfidf": inp_t}, layers.Dense(1, activation="sigmoid")(x))
        m.compile(optimizer=keras.optimizers.Adam(learning_rate=k["lr"]), loss="binary_crossentropy")
        return m
    if arsitektur.startswith("tl"):
        # "tl" = CNN-BiLSTM, "tl_cnn" = CNN, "tl_bilstm" = BiLSTM; input TF-IDF, pengaturan latihan gaya TA lama
        inp_t = keras.Input(shape=(F,), name="tfidf")
        if arsitektur == "tl_bilstm":
            x = layers.Reshape((1, F))(inp_t)
            x = layers.Bidirectional(layers.LSTM(k["unit_rnn"]))(x)
        else:
            x = layers.Reshape((F, 1))(inp_t)
            x = layers.Conv1D(k["filter_cnn"], k["kernel"], activation="relu", padding="same")(x)
            x = layers.MaxPooling1D(k["paper_pool"])(x)
            x = layers.GlobalMaxPooling1D()(x) if arsitektur == "tl_cnn" else layers.Bidirectional(layers.LSTM(k["unit_rnn"]))(x)
        x = layers.Dropout(k["dropout"])(x)
        x = layers.Dropout(k["dropout"])(layers.Dense(k["dense_gabung"], activation="relu")(x))
        m = keras.Model({"tfidf": inp_t}, layers.Dense(1, activation="sigmoid")(x))
        m.compile(optimizer=keras.optimizers.Adam(learning_rate=k["lr"]), loss="binary_crossentropy")
        return m
    if arsitektur.startswith("fariz"):
        # "fariz" = hybrid CNN-BiLSTM gaya rujukan; "fariz_cnn" = CNN saja; "fariz_bilstm" = BiLSTM saja
        inp_t = keras.Input(shape=(F,), name="tfidf")
        x = layers.Reshape((F, 1))(inp_t)
        if arsitektur == "fariz_bilstm":
            # BiLSTM langsung atas 15000 langkah terlalu lambat -> vektor dipotong jadi 150 langkah x 100 nilai
            L = k["fariz_langkah"]
            n = -(-F // L) * L
            if n > F:
                x = layers.ZeroPadding1D((0, n - F))(x)
            x = layers.Reshape((L, n // L))(x)
            x = layers.Bidirectional(layers.LSTM(k["unit_rnn"]))(x)
        else:
            x = layers.Conv1D(k["filter_cnn"], k["kernel"], strides=k["fariz_stride"], activation="relu", padding="same")(x)
            x = layers.MaxPooling1D(k["fariz_pool"])(x)
            x = layers.GlobalMaxPooling1D()(x) if arsitektur == "fariz_cnn" else layers.Bidirectional(layers.LSTM(k["unit_rnn"]))(x)
        x = layers.Dropout(k["dropout"])(x)
        x = layers.Dropout(k["dropout"])(layers.Dense(k["dense_gabung"], activation="relu")(x))
        m = keras.Model({"tfidf": inp_t}, layers.Dense(1, activation="sigmoid")(x))
        m.compile(optimizer=keras.optimizers.Adam(learning_rate=k["lr"]), loss="binary_crossentropy")
        return m
    inp_t = keras.Input(shape=(F,), name="tfidf")
    a = layers.Dropout(k["dropout"])(layers.Dense(k["dense_tfidf"], activation="relu")(inp_t))
    inp_s = keras.Input(shape=(k["maks_token"],), dtype="int32", name="token")
    e = layers.Embedding(V, emb.shape[1], embeddings_initializer=keras.initializers.Constant(emb),
                         trainable=k["emb_latih"])(inp_s)
    if arsitektur in ("cnn", "hybrid"):
        x = layers.Conv1D(k["filter_cnn"], k["kernel"], activation="relu", padding="same")(e)
        x = layers.MaxPooling1D(2)(x)
        x = layers.GlobalMaxPooling1D()(x) if arsitektur == "cnn" else layers.Bidirectional(layers.LSTM(k["unit_rnn"]))(x)
    else:
        x = layers.Bidirectional(layers.LSTM(k["unit_rnn"]))(e)
    x = layers.Dropout(k["dropout"])(x)
    h = layers.Concatenate()([a, x])
    h = layers.Dropout(k["dropout"])(layers.Dense(k["dense_gabung"], activation="relu")(h))
    m = keras.Model([inp_t, inp_s], layers.Dense(1, activation="sigmoid")(h))
    m.compile(optimizer=keras.optimizers.Adam(learning_rate=k["lr"]), loss="binary_crossentropy")
    return m


def model_gambar(k):
    import keras
    from keras import layers
    inp = keras.Input(shape=(512,), name="gambar")
    x = layers.Dropout(k["dropout"])(layers.Dense(k["dense_gambar"], activation="relu")(inp))
    m = keras.Model(inp, layers.Dense(1, activation="sigmoid")(x))
    m.compile(optimizer=keras.optimizers.Adam(learning_rate=k["lr"]), loss="binary_crossentropy")
    return m


def _kelas_batch():
    import keras

    class Batch(keras.utils.PyDataset):
        def __init__(self, X, y, ukuran, acak=False, bobot=None, seed=0):
            super().__init__()
            self.X, self.y, self.uk, self.acak, self.bobot = X, y, ukuran, acak, bobot
            self.n = len(y)
            self.rng = np.random.default_rng(seed)
            self.urut = self.rng.permutation(self.n) if acak else np.arange(self.n)

        def __len__(self):
            return math.ceil(self.n / self.uk)

        def __getitem__(self, i):
            idx = np.sort(self.urut[i * self.uk:(i + 1) * self.uk])
            xs = {nm: (v[idx].toarray() if hasattr(v, "toarray") else v[idx]) for nm, v in self.X.items()}
            if self.bobot is None:
                return xs, self.y[idx]
            return xs, self.y[idx], self.bobot[self.y[idx].astype(int)]

        def on_epoch_end(self):
            if self.acak:
                self.urut = self.rng.permutation(self.n)

    return Batch


def latih(model, X, y, k, seed=SEED):
    """Bobot kelas seimbang (data tidak dipaksa 50:50); early stopping pada loss validasi."""
    import keras
    Batch = _kelas_batch()
    n, n1 = len(y["latih"]), int(y["latih"].sum())
    bobot = np.array([n / (2 * (n - n1)), n / (2 * n1)], dtype=np.float32)
    dl = Batch(X["latih"], y["latih"].astype(np.float32), k["batch"], acak=True, bobot=bobot, seed=seed)
    dv = Batch(X["validasi"], y["validasi"].astype(np.float32), 512)
    t0 = time.time()
    cb = [] if k.get("tanpa_es") else [keras.callbacks.EarlyStopping(monitor="val_loss", patience=k["patience"],
                                                                      restore_best_weights=True)]
    r = model.fit(dl, validation_data=dv, epochs=EPOCH_UJI or k["epoch_maks"], callbacks=cb, verbose=0)
    p = {b: model.predict(Batch(X[b], y[b], 512), verbose=0).ravel() for b in ["validasi", "uji"]}
    return p, int(np.argmin(r.history["val_loss"])) + 1, round(time.time() - t0, 1)


# ============================================================== evaluasi
def metrik(y, p, ambang=0.5):
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
    yh = (p >= ambang).astype(int)
    return {"accuracy": accuracy_score(y, yh), "precision": precision_score(y, yh, zero_division=0),
            "recall": recall_score(y, yh, zero_division=0), "f1": f1_score(y, yh, zero_division=0),
            "macro_f1": f1_score(y, yh, average="macro", zero_division=0),
            "roc_auc": roc_auc_score(y, p) if len(set(y)) > 1 else float("nan")}


def jalankan(kunci, fungsi, s):
    """fungsi() -> (prob dict, epoch, detik, info). Disimpan (json + npz berisi index & prob); bila ada, dibaca."""
    DIR_RUN.mkdir(parents=True, exist_ok=True)
    kunci = f"{kunci}|n{SAMPEL}" if SAMPEL else kunci
    aman = "".join(c if c.isalnum() or c in "-_+." else "_" for c in kunci)
    pj, pn = DIR_RUN / f"{aman}.json", DIR_RUN / f"{aman}.npz"
    y_val, y_uji = s["validasi"]["label"].values, s["uji"]["label"].values
    if pj.exists() and pn.exists():
        r = json.loads(pj.read_text(encoding="utf-8"))
        z = np.load(pn)
        r["prob"] = {"validasi": z["validasi"], "uji": z["uji"]}
        r["idx_uji"] = z["idx_uji"]
        return r
    print(f"  [latih] {kunci} ...", flush=True)
    prob, ep, detik, info = fungsi()
    r = {"kunci": kunci, "epoch_terbaik": ep, "detik": detik, "info": info,
         "val": metrik(y_val, prob["validasi"]), "uji": metrik(y_uji, prob["uji"])}
    pj.write_text(json.dumps(r, indent=2, ensure_ascii=False), encoding="utf-8")
    np.savez(pn, validasi=prob["validasi"], uji=prob["uji"], idx_uji=s["uji"].index.values)
    print(f"      val macroF1 {r['val']['macro_f1']:.4f} | uji acc {r['uji']['accuracy']:.4f} "
          f"macroF1 {r['uji']['macro_f1']:.4f} | {detik:.0f} detik", flush=True)
    r["prob"], r["idx_uji"] = prob, s["uji"].index.values
    return r


def kunci_teks(t):
    return (f"{t['arsitektur']}|{t['ngram']}|{t['korpus'] if t['topn'] else '-'}|top{t['topn']}"
            + ("|ocr" if t["ocr"] else "") + ("|eksTFIDF" if t.get("metode") == "tfidf" and t["topn"] else "")
            + ("|embAcak" if t.get("emb", "glove") == "acak" and not t["arsitektur"].startswith(("fariz", "paper", "tl")) else "")
            + (f"|s{t['seed']}" if t.get("seed", SEED) != SEED else ""))


_cache_fitur = {}


def run_teks(df, t, split, k=KONFIG, konflik=False):
    if t["arsitektur"].startswith(("paper", "tl")):
        k = dict(KONFIG_PAPER if t["arsitektur"].startswith("paper") else KONFIG_TL, **{a: b for a, b in k.items() if a not in KONFIG or k[a] != KONFIG[a]})
    if t.get("emb", "glove") == "acak":
        k = dict(k, emb_latih=True)          # embedding acak harus dilatih
    nama = nama_split(split) + ("_konflik" if konflik else "")
    s = ambil_split(df, split, konflik)
    y = {b: s[b]["label"].values for b in s}

    def fn():
        ck = (nama, kunci_teks(t))
        if ck not in _cache_fitur:
            _cache_fitur.clear()
            _cache_fitur[ck] = fitur_teks(s, t, k, nama)
        X, uk, emb, info = _cache_fitur[ck]
        if t["arsitektur"].startswith(("fariz", "paper", "tl")):      # hanya vektor TF-IDF yang dipakai (tanpa urutan kata / embedding)
            X = {b: {"tfidf": X[b]["tfidf"]} for b in X}
        sd = t.get("seed", SEED)            # seed lain hanya untuk uji ulang Sk1 (fsk1d); bawaan 42
        atur_seed(sd)
        p, ep, dt = latih(model_teks(uk, emb, k, t["arsitektur"]), X, y, k, seed=sd)
        return p, ep, dt, info
    return jalankan(f"teks|{kunci_teks(t)}|{nama}", fn, s)


def run_gambar(df, jenis, split, k=KONFIG, konflik=False):
    nama = nama_split(split) + ("_konflik" if konflik else "")
    s = ambil_split(df, split, konflik)
    y = {b: s[b]["label"].values for b in s}

    def fn():
        G = fitur_gambar(s, jenis)
        atur_seed(SEED)
        p, ep, dt = latih(model_gambar(k), {b: {"gambar": G[b]} for b in s}, y, k)
        return p, ep, dt, {}
    return jalankan(f"gambar|{jenis}|{nama}", fn, s)


def bobot_late(y_val, pa, pb):
    """w (0..1, langkah 0,05) untuk p = w*p_teks + (1-w)*p_gambar, dipilih dari Macro-F1 VALIDASI."""
    grid = np.round(np.arange(0, 1.0001, 0.05), 2)
    skor = [metrik(y_val, w * pa + (1 - w) * pb)[METRIK_PILIH] for w in grid]
    i = max(range(len(grid)), key=lambda j: (round(skor[j], 6), grid[j]))
    return float(grid[i])


def late(df, split, r_teks, r_gbr, konflik=False):
    """Late fusion per split: w dari validasi, diterapkan ke uji."""
    s = ambil_split(df, split, konflik)
    yv, yu = s["validasi"]["label"].values, s["uji"]["label"].values
    w = bobot_late(yv, r_teks["prob"]["validasi"], r_gbr["prob"]["validasi"])
    pv = w * r_teks["prob"]["validasi"] + (1 - w) * r_gbr["prob"]["validasi"]
    pu = w * r_teks["prob"]["uji"] + (1 - w) * r_gbr["prob"]["uji"]
    return {"w": w, "val": metrik(yv, pv), "uji": metrik(yu, pu), "prob": {"validasi": pv, "uji": pu},
            "idx_uji": s["uji"].index.values}


# ============================================================== rekap 5-fold
def rekap(nama, hasil_fold):
    """hasil_fold: list (1 per fold) -> baris rata-rata ± SD + array prob out-of-fold."""
    d = {"model": nama}
    for bag in ["val", "uji"]:
        for m in ["accuracy", "precision", "recall", "f1", "macro_f1", "roc_auc"]:
            v = [r[bag][m] for r in hasil_fold]
            d[f"{bag}_{m}"] = float(np.mean(v))
            if bag == "uji":
                d[f"sd_{m}"] = float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
    if "w" in hasil_fold[0]:
        d["w_teks"] = "/".join(f"{r['w']:.2f}" for r in hasil_fold)
    idx = np.concatenate([r["idx_uji"] for r in hasil_fold])
    prob = np.concatenate([r["prob"]["uji"] for r in hasil_fold])
    return d, pd.Series(prob, index=idx).sort_index()


def per_fold(nama, hasil_fold):
    return [{"model": nama, "fold": i, **{f"uji_{m}": round(r["uji"][m], 4) for m in ["accuracy", "macro_f1", "f1"]},
             "val_macro_f1": round(r["val"]["macro_f1"], 4), **({"w_teks": r["w"]} if "w" in r else {})}
            for i, r in enumerate(hasil_fold)]


def mcnemar(y, pa, pb):
    """McNemar eksak. b = hanya A benar, c = hanya B benar."""
    from scipy.stats import binomtest
    ba, bb = (pa >= 0.5) == y, (pb >= 0.5) == y
    b, c = int((ba & ~bb).sum()), int((~ba & bb).sum())
    return b, c, float(binomtest(b, b + c, 0.5).pvalue) if b + c else 1.0


def holm(pvals):
    """Koreksi Holm-Bonferroni. pvals: list -> list p terkoreksi (urutan sama)."""
    m = len(pvals)
    urut = np.argsort(pvals)
    out, maks = [0.0] * m, 0.0
    for r, i in enumerate(urut):
        maks = max(maks, min(1.0, (m - r) * pvals[i]))
        out[i] = maks
    return out


def tabel(rows, kolom_awal=("model",)):
    A = pd.DataFrame(rows)
    pilih = list(kolom_awal) + ["val_macro_f1", "uji_accuracy", "sd_accuracy", "uji_precision", "uji_recall",
                                "uji_f1", "uji_macro_f1", "sd_macro_f1", "uji_roc_auc", "w_teks"]
    return A[[c for c in pilih if c in A.columns]].round(4).fillna("")


def tulis(nama, teks):
    DIR_HASIL.mkdir(parents=True, exist_ok=True)
    (DIR_HASIL / nama).write_text(teks, encoding="utf-8")
    print("\n" + teks, flush=True)


def baca_json(nama):
    p = DIR_HASIL / nama
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def tulis_json(nama, obj):
    DIR_HASIL.mkdir(parents=True, exist_ok=True)
    (DIR_HASIL / nama).write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
