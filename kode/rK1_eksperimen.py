"""
rK1 — PERBAIKAN EKSPANSI GloVe: "pembobotan kemiripan" (eksperimen bersama kating)
====================================================================================
Latar: hasil rS (27 Nov 2026) menunjukkan metode ekspansi rujukan (Fariz: fitur TF-IDF bernilai 0
diisi PENUH nilai TF-IDF kata mirip) tidak menaikkan CNN (pemenang X Top-20 -0,09) dan menurunkan
semua varian BiLSTM. Dugaan: kata yang hanya "agak mirip" diberi bobot sama dengan kata aslinya.

PERBAIKAN (satu metode, ditetapkan SEBELUM dijalankan):
  Metode "bobot": fitur bernilai 0 diisi  nilai TF-IDF kata mirip x skor kemiripan kosinus GloVe
                  (skor < 0 dianggap 0). Selain itu SAMA PERSIS dengan metode rujukan
                  (kata mirip, urutan peringkat, Top-N, korpus, vocab, model, latihan, fold, seed).

ATURAN (dikunci sebelum run; semua hasil dilaporkan apa pun hasilnya; tidak menambah varian lain):
  S1, S2        : sama dengan rS (tanpa ekspansi) -> dipakai ulang dari cache bila ada.
  S3            : CNN & BiLSTM (n-gram pemenang S2) x {tanpa, rujukan 3 korpus x Top-5/10/15/20,
                  bobot 3 korpus x Top-5/10/15/20} = 25 varian; pemenang per model = Macro-F1 VALIDASI.
  S4            : Hybrid (n-gram seperti rS) x 25 varian yang sama; pemenang = Macro-F1 VALIDASI.
  S5            : sama dengan rS, memakai konfigurasi Hybrid pemenang S4.
  Uji           : sama dengan rS (McNemar eksak + Holm). Tambahan: per model, metode bobot terbaik
                  (validasi) vs metode rujukan terbaik (validasi) -> menjawab "apakah perbaikan membantu".
  Angka yang dilaporkan = data UJI; pemilihan SELALU dari data VALIDASI.

Jalankan (folder yang sama dengan rS_eksperimen.py):
     !TF_CPP_MIN_LOG_LEVEL=3 python rK1_eksperimen.py 2>&1 | grep -v '^\\s*$'
Hasil berawalan rK1_ -> tidak menimpa hasil rS_. Run rS yang sama dipakai ulang dari cache.
Membutuhkan: rS_eksperimen.py, inti_r3.py, rF_eksperimen.py, r3_eksperimen.py (TIDAK diubah).
"""
import sys

import numpy as np
import pandas as pd

import rS_eksperimen as S          # mengimpor inti_r3, r3, rF dan mengatur R3_JALUR=paper
I, R, FZ = S.I, S.R, S.FZ

PFX = "rK1"
METODE = {"r": "rujukan", "b": "bobot"}
VAR = [("-", 0, "r")] + [(k, n, m) for m in METODE for k in R.KORPUS for n in S.TOPN]

# --------------------------------------------------------------- metode "bobot" (tambahan, inti_r3 tidak diubah)
_MODE = {"bobot": False}
_SIM = {}
_asli = {"fitur_teks": I.fitur_teks, "peta_mirip": I.peta_mirip, "ekspansi_tfidf": I.ekspansi_tfidf, "kunci_teks": I.kunci_teks}


def peta_mirip_k(vocab, korpus, topn):
    idx, top = _asli["peta_mirip"](vocab, korpus, topn)
    if not _MODE["bobot"] or len(idx) == 0:
        return idx, top
    # skor kosinus untuk pasangan (fitur, kata mirip peringkat r) — dihitung dengan cara yang sama seperti peta_mirip
    g = I.muat_glove(korpus)
    kata = {i: w for w, i in vocab.items()}
    E = np.stack([g[kata[i]] for i in idx]).astype(np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9
    pos = {int(i): p for p, i in enumerate(idx)}
    T = np.vectorize(pos.get)(top)
    sim = np.einsum("fd,frd->fr", E, E[T])
    _SIM["w"] = np.clip(sim, 0.0, None).astype(np.float32)
    return idx, top


def ekspansi_tfidf_k(X, idx, top, blok=2000):
    if not _MODE["bobot"]:
        return _asli["ekspansi_tfidf"](X, idx, top, blok)
    import scipy.sparse as sp
    if len(idx) == 0:
        return X
    W = _SIM["w"]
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


def fitur_teks_k(s, t, k, nama):
    _MODE["bobot"] = bool(t.get("bobot"))
    try:
        return _asli["fitur_teks"](s, t, k, nama)
    finally:
        _MODE["bobot"] = False


def kunci_teks_k(t):
    return _asli["kunci_teks"](t) + ("|bobot" if t.get("bobot") and t.get("topn") else "")


I.peta_mirip, I.ekspansi_tfidf, I.fitur_teks, I.kunci_teks = peta_mirip_k, ekspansi_tfidf_k, fitur_teks_k, kunci_teks_k


# --------------------------------------------------------------- varian
def nm_var(v):
    return f"{v[0]} Top-{v[1]} ({METODE[v[2]]})" if v[1] else "tanpa ekspansi"


def t_var(t0, v):
    t = dict(t0, korpus=v[0] if v[1] else S.DASAR["korpus"], topn=v[1], metode="tfidf" if v[1] else "tambah")
    t.pop("bobot", None)
    if v[1] and v[2] == "b":
        t["bobot"] = True
    return t


def v_dari(p):
    return (p["korpus"], p["topn"], p.get("m", "r"))


def _blok(df, kode, judul, t0):
    lab = {nm_var(v): v for v in VAR}                      # label berisi nama metode (rujukan/bobot)
    A, i, L = R.skenario(df, kode, judul, list(lab), lambda s: t_var(t0, lab[s]), "ekspansi")
    H = {v: FZ.lf(df, t_var(t0, v)) for v in VAR}
    uji = S.holm_isi([FZ.banding(df, f"{nm_var(v)} vs tanpa", H[v], H[VAR[0]]) for v in VAR[1:]])
    L += ["", f"McNemar tiap varian vs TANPA ekspansi (koreksi Holm, {len(uji)} uji):", pd.DataFrame(uji).to_string(index=False)]
    # perbandingan metode: terbaik (validasi) bobot vs terbaik (validasi) rujukan
    terbaik = {m: max([v for v in VAR[1:] if v[2] == m], key=lambda v: S.vmf(H[v])) for m in METODE}
    b = FZ.banding(df, f"{nm_var(terbaik['b'])} vs {nm_var(terbaik['r'])}", H[terbaik["b"]], H[terbaik["r"]])
    L += ["", "Bobot terbaik vs rujukan terbaik (dipilih dari validasi, tanpa koreksi):", pd.DataFrame([b]).to_string(index=False)]
    return VAR[i], L, b


def _p(v):
    return {"korpus": v[0], "topn": v[1], "m": v[2]}


def s3(df):
    p2, pem, L, B = S._s2(), {}, [], []
    for a, nama in S.MODEL.items():
        t0 = dict(S.DASAR, arsitektur=a, ngram=p2["per_model"][a])
        v, Lx, b = _blok(df, f"{PFX}_s3_{a}", f"rK1 S3 EKSPANSI (rujukan + bobot) — {nama} ({t0['ngram']})", t0)
        pem[a] = _p(v)
        L += Lx + [""]
    I.tulis_json(f"{PFX}_s3_pemenang.json", pem)
    I.tulis(f"{PFX}_s3_ringkasan.txt", "\n".join(L))


def s4(df):
    p2 = S._s2()
    t0 = dict(S.DASAR, arsitektur=S.HYBRID, ngram=p2["ngram_hybrid"])
    v, L, b = _blok(df, f"{PFX}_s4", f"rK1 S4 HYBRID — S4.1 tanpa & S4.2 dengan ekspansi rujukan/bobot ({t0['ngram']})", t0)
    L.insert(1, "Baris 'tanpa ekspansi' = S4.1; baris lain = S4.2.")
    I.tulis_json(f"{PFX}_s4_pemenang.json", dict(_p(v), ngram=t0["ngram"]))
    I.tulis(f"{PFX}_s4_ringkasan.txt", "\n".join(L))


def teks_akhir():
    p = I.baca_json(f"{PFX}_s4_pemenang.json")
    if not p:
        raise SystemExit("Jalankan s4 dulu.")
    return t_var(dict(S.DASAR, arsitektur=S.HYBRID, ngram=p["ngram"]), v_dari(p))


# S5, uji, indep: memakai fungsi rS dengan awalan & konfigurasi teks rK1
S.PFX = PFX
S.teks_akhir = teks_akhir


def uji(df):
    p2, p3 = S._s2(), I.baca_json(f"{PFX}_s3_pemenang.json")
    p5 = I.baca_json(f"{PFX}_s5_pemenang.json")
    if not (p3 and p5):
        raise SystemExit("Jalankan s3 dan s5 dulu.")
    E, h1, h2, h3 = [], {}, {}, {}
    for a, nama in S.MODEL.items():
        h1[a] = FZ.lf(df, dict(S.DASAR, arsitektur=a))
        t2 = dict(S.DASAR, arsitektur=a, ngram=p2["per_model"][a])
        h2[a] = FZ.lf(df, t2)
        h3[a] = FZ.lf(df, t_var(t2, v_dari(p3[a])))
        E.append(FZ.banding(df, f"S1 -> S2 ({nama}: unigram -> {t2['ngram']})", h2[a], h1[a]))
        E.append(FZ.banding(df, f"S2 -> S3 ({nama}: tanpa -> {nm_var(v_dari(p3[a]))})", h3[a], h2[a]))
    terbaik = max(S.MODEL, key=lambda a: S.vmf(h3[a]))
    h41 = FZ.lf(df, dict(S.DASAR, arsitektur=S.HYBRID, ngram=p2["ngram_hybrid"]))
    t, R5 = S._s5_hasil(df)
    h42 = R5["Teks+OCR" if p5["teks_ocr"] else "Teks"]
    akhir = R5[p5["model"]]
    E.append(FZ.banding(df, f"S3 -> S4.1 ({S.MODEL[terbaik]} terbaik S3 -> Hybrid tanpa ekspansi)", h41, h3[terbaik]))
    E.append(FZ.banding(df, "S4.1 -> S4.2 (Hybrid tanpa -> dengan ekspansi terpilih)", h42, h41))
    E.append(FZ.banding(df, f"S3 -> S4.2 ({S.MODEL[terbaik]} terbaik S3 -> Hybrid terpilih)", h42, h3[terbaik]))
    E.append(FZ.banding(df, "Teks vs Teks+OCR (S5)", R5["Teks"], R5["Teks+OCR"]))
    E = S.holm_isi(E)
    utama = FZ.banding(df, f"S4 -> S5 ({p5['model']} (model akhir) vs teks Hybrid)", akhir, h42)
    awal = FZ.banding(df, f"S1 -> S5 (model akhir vs baseline {S.MODEL[terbaik]})", akhir, h1[terbaik])
    L = [f"{PFX} UJI SIGNIFIKANSI — susunan artikel Fariz + ekspansi berbobot (McNemar eksak, gabungan 5 fold)", "=" * 110,
         "selisih_poin = akurasi sesudah - akurasi sebelum ; fold = jumlah fold 'sesudah' lebih akurat ; b = hanya 'sesudah' benar",
         f"teks S4 terpilih: {I.kunci_teks(t)}",
         "", "UTAMA (tanpa koreksi):", pd.DataFrame([utama]).to_string(index=False),
         "", f"ANTAR SKENARIO (koreksi Holm, {len(E)} uji):", pd.DataFrame(E).to_string(index=False),
         "", "Gambaran keseluruhan (tanpa koreksi):", pd.DataFrame([awal]).to_string(index=False)]
    I.tulis(f"{PFX}_uji_ringkasan.txt", "\n".join(L))


def s1(df):
    S.s1(df)


def s2(df):
    S.s2(df)


LANGKAH = {"s1": s1, "s2": s2, "s3": s3, "s4": s4, "s5": S.s5, "uji": uji, "indep": S.indep}

if __name__ == "__main__":
    pilih = [a for a in sys.argv[1:] if a in LANGKAH] or list(LANGKAH)
    df = I.muat_data()
    print(f"Data: {len(df)} baris | bersih {int((df.konflik == 0).sum())}", flush=True)
    for nama in pilih:
        print(f"\n######## {nama.upper()} (rK1: ekspansi rujukan + berbobot) ########", flush=True)
        LANGKAH[nama](df)
