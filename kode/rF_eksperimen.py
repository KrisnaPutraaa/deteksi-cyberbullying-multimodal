"""
TA VERSI FARIZ — semua skenario diulang dengan jalur penelitian rujukan (Fariz & Setiawan)
=========================================================================================
Jalur teks: TF-IDF (+ ekspansi GloVe isi nilai 0) -> Conv1D -> MaxPool -> BiLSTM, TANPA lapisan embedding.
Gambar (VGG16 beku) dan late fusion SAMA seperti TA lama (hasil gambar dibaca dari cache).

Jalankan semua   :  python rF_eksperimen.py
Sebagian saja    :  python rF_eksperimen.py fsk1 fsk2      (pilihan: fsk1 fsk2 fsk3 fsk4 fuji findep)
Bisa dihentikan & dilanjutkan (setiap run disimpan di hasil_eksperimen_r3/runs, sama seperti r3).
Semua file hasil berawalan "rF_" (atau "rP_" bila R3_JALUR=paper, "rP1_" bila R3_JALUR=paper1)
-> TIDAK menimpa hasil TA lama (r3_...) maupun versi Fariz lainnya.
R3_JALUR=paper1 (TA Fariz versi baru): CNN, BiLSTM, Hybrid semua input 1 langkah x n; Sk1 utama = fsk1d (3 seed);
  model utama Sk2-Sk4 = Hybrid (paper1), seed 42.

  fsk1  Arsitektur teks : CNN | BiLSTM | Hybrid CNN-BiLSTM (gaya rujukan; model utama tetap Hybrid sesuai judul)
  fsk2  N-gram TF-IDF   : 6 komposisi
  fsk3  Ekspansi GloVe  : tanpa + {x, berita, gabungan} x Top-{5,10,15}  (metode rujukan: isi nilai 0)
  fsk4  Multimodal      : Teks | Teks+OCR | Gambar VGG16 | late fusion
  fuji  Uji McNemar (+Holm), susunan sama dengan Tabel 4.5 buku lama, + pembanding model akhir TA lama
  findep Data independen (split_silang, split_waktu)
Sk1 & Sk2 TANPA ekspansi (seperti rujukan Fariz); ekspansi GloVe diuji di Sk3.
"""
import os
import sys

import numpy as np
import pandas as pd

import inti_r3 as I
import r3_eksperimen as R

# R3_JALUR=paper  -> layer sesuai paper Fariz, input n langkah (hasil berawalan rP_)  = TA "Fariz versi lama"
# R3_JALUR=paper1 -> layer sama, SEMUA model input 1 langkah x n (hasil rP1_)        = TA "Fariz versi baru"
# bawaan          -> layer sk3d (hasil rF_)
JALUR = os.environ.get("R3_JALUR", "")
BARU = JALUR == "paper1"
PAPER = JALUR in ("paper", "paper1")
PFX = "rP1" if BARU else "rP" if PAPER else "rF"
if BARU:
    ARS = {"paper1_cnn": "CNN", "paper_bilstm1": "BiLSTM", "paper1": "Hybrid CNN-BiLSTM"}
elif PAPER:
    ARS = {"paper_cnn": "CNN", "paper_bilstm": "BiLSTM", "paper": "Hybrid CNN-BiLSTM"}
else:
    ARS = {"fariz_cnn": "CNN", "fariz_bilstm": "BiLSTM", "fariz": "Hybrid CNN-BiLSTM"}
ARS_CNN, ARS_BILSTM, UTAMA = list(ARS)
# Sama seperti penelitian rujukan: Sk1 & Sk2 TANPA ekspansi (baseline), ekspansi GloVe baru diuji di Sk3.
TEKS_F = dict(I.TEKS_BAWAAN, arsitektur=UTAMA, ngram="unigram", korpus="gabungan", topn=0, metode="tambah", emb="glove")


def teks_F():
    t = dict(TEKS_F)
    for f in [f"{PFX}_sk1_pemenang.json", f"{PFX}_sk2_pemenang.json", f"{PFX}_sk3_pemenang.json"]:
        p = I.baca_json(f)
        if p:
            t.update({k: v for k, v in p.items() if k in t})
    if not t["topn"]:
        t["metode"] = "tambah"      # tanpa ekspansi: kunci run sama dengan sk3d "top0"
    return t


def lf(df, t):
    return R.lima_fold(lambda k: I.run_teks(df, t, k))


def gabung(rs):
    return np.concatenate([r["idx_uji"] for r in rs]), np.concatenate([r["prob"]["uji"] for r in rs])


def banding(df, nama, ha, hb):
    """Selisih akurasi (poin, gabungan 5 fold), jumlah fold A > B, McNemar."""
    ia, pa = gabung(ha)
    ib, pb = gabung(hb)
    assert (ia == ib).all()
    y = df.loc[ia, "label"].values
    sel = (((pa >= .5) == y).mean() - ((pb >= .5) == y).mean()) * 100
    fold = sum(a["uji"]["accuracy"] > b["uji"]["accuracy"] for a, b in zip(ha, hb))
    b, c, p = I.mcnemar(y, pa, pb)
    return {"perbandingan": nama, "selisih_poin": round(sel, 2), "fold": f"{fold}/{len(ha)}", "b": b, "c": c, "p": p}


def fsk1(df):
    A, i, L = R.skenario(df, f"{PFX}_sk1", "VERSI FARIZ — Arsitektur teks", list(ARS),
                         lambda a: dict(TEKS_F, arsitektur=a), "arsitektur")
    terbaik = A.loc[i, "arsitektur"]
    L.insert(1, "Nama: " + ", ".join(f"{k} = {v}" for k, v in ARS.items()))
    if terbaik != UTAMA:
        L.insert(6, f"Catatan: model utama tetap Hybrid sesuai judul TA; {ARS[terbaik]} terbaik keseluruhan.")
    I.tulis_json(f"{PFX}_sk1_pemenang.json", {"arsitektur": UTAMA, "terbaik_keseluruhan": terbaik})
    I.tulis(f"{PFX}_sk1_ringkasan.txt", "\n".join(L))


def fsk1b(df):
    """Analisis tambahan Sk1 (aturan ditetapkan sebelum dijalankan; TIDAK mengubah pemenang/model utama):
    (a) perbaikan BiLSTM jalur paper: input 1 langkah x 10.000 nilai;
    (b) ketiga arsitektur dengan input TF-IDF yang sama tetapi pengaturan latihan gaya TA lama."""
    ars = {"paper_bilstm1": "BiLSTM paper (input 1 langkah)", "tl_cnn": "CNN (latihan gaya TA lama)",
           "tl_bilstm": "BiLSTM (latihan gaya TA lama)", "tl": "Hybrid CNN-BiLSTM (latihan gaya TA lama)"}
    A, i, L = R.skenario(df, f"{PFX}_sk1b", "ANALISIS TAMBAHAN Sk1 — perbaikan BiLSTM & pengaturan latihan gaya TA lama",
                         list(ars), lambda a: dict(TEKS_F, arsitektur=a), "arsitektur")
    L.insert(1, "Nama: " + "; ".join(f"{k} = {v}" for k, v in ars.items()))
    L.insert(2, "Catatan: TIDAK mengubah model utama (Hybrid jalur paper) maupun Sk2-Sk4.")
    tl = {a: lf(df, dict(TEKS_F, arsitektur=a)) for a in ["tl", "tl_cnn", "tl_bilstm"]}
    uji = [banding(df, "Hybrid TL vs CNN TL", tl["tl"], tl["tl_cnn"]), banding(df, "Hybrid TL vs BiLSTM TL", tl["tl"], tl["tl_bilstm"])]
    for u, q in zip(uji, I.holm([u["p"] for u in uji])):
        u["p_holm"] = q
    L += ["", "McNemar (latihan gaya TA lama, koreksi Holm 2 uji):", pd.DataFrame(uji).to_string(index=False)]
    I.tulis(f"{PFX}_sk1b_ringkasan.txt", "\n".join(L))


def fsk1c(df):
    """Uji B (aturan ditetapkan sebelum dijalankan; TIDAK mengubah model utama/Sk2-Sk4):
    CNN, BiLSTM, dan Hybrid CNN-BiLSTM SEMUA menerima input 1 langkah x n nilai; pengaturan lain = paper."""
    ars = {"paper1_cnn": "CNN (input 1 langkah)", "paper_bilstm1": "BiLSTM (input 1 langkah)",
           "paper1": "Hybrid CNN-BiLSTM (input 1 langkah)"}
    A, i, L = R.skenario(df, f"{PFX}_sk1c", "UJI B Sk1 — semua model input 1 langkah", list(ars),
                         lambda a: dict(TEKS_F, arsitektur=a), "arsitektur")
    L.insert(1, "Nama: " + "; ".join(f"{k} = {v}" for k, v in ars.items()))
    L.insert(2, "Catatan: TIDAK mengubah model utama maupun Sk2-Sk4.")
    h = {a: lf(df, dict(TEKS_F, arsitektur=a)) for a in ars}
    uji = [banding(df, "Hybrid vs CNN (input 1 langkah)", h["paper1"], h["paper1_cnn"]),
           banding(df, "Hybrid vs BiLSTM (input 1 langkah)", h["paper1"], h["paper_bilstm1"])]
    for u, q in zip(uji, I.holm([u["p"] for u in uji])):
        u["p_holm"] = q
    L += ["", "McNemar (koreksi Holm 2 uji):", pd.DataFrame(uji).to_string(index=False)]
    I.tulis(f"{PFX}_sk1c_ringkasan.txt", "\n".join(L))


def fsk1d(df):
    """Uji ulang Sk1 dengan 3 seed. ATURAN DITETAPKAN SEBELUM DIJALANKAN (26 Nov 2026), dilaporkan apa pun hasilnya:
    - model sama dengan Uji B (input 1 langkah): paper1_cnn, paper_bilstm1, paper1; fold sama; seed 42 (= Uji B), 43, 44.
    - UKURAN UTAMA: rata-rata akurasi uji dari 3 seed (tiap seed = akurasi gabungan 5 fold).
    - Pendukung: selisih & McNemar per seed, jumlah seed Hybrid > pembanding, dan McNemar pada
      probabilitas rata-rata 3 seed (koreksi Holm 2 uji). Tidak ada seed yang dibuang."""
    SEEDS = [42, 43, 44]
    ars = {"paper1_cnn": "CNN", "paper_bilstm1": "BiLSTM", "paper1": "Hybrid CNN-BiLSTM"}
    h = {(a, sd): lf(df, dict(TEKS_F, arsitektur=a, seed=sd)) for sd in SEEDS for a in ars}
    rows = []
    for a in ars:
        for sd in SEEDS:
            ia, pa = gabung(h[(a, sd)])
            y = df.loc[ia, "label"].values
            from sklearn.metrics import f1_score
            rows.append({"model": ars[a], "seed": sd, "uji_accuracy": round(((pa >= .5) == y).mean() * 100, 2),
                         "uji_macro_f1": round(f1_score(y, (pa >= .5).astype(int), average="macro") * 100, 2)})
    T = pd.DataFrame(rows)
    R1 = T.groupby("model", sort=False)[["uji_accuracy", "uji_macro_f1"]].agg(["mean", "std"]).round(2)
    L = ["R3 " + PFX.upper() + "_SK1D — Uji ulang Sk1 dengan 3 seed (input 1 langkah)",
         "Aturan (ditetapkan sebelum run): ukuran utama = rata-rata akurasi uji 3 seed; tidak ada seed yang dibuang.",
         "=" * 110, "Per seed (akurasi & Macro-F1 gabungan 5 fold, %):", T.to_string(index=False), "",
         "UTAMA — rata-rata 3 seed (std antar seed):", R1.to_string(), ""]
    per = []
    for nm, b in [("Hybrid vs CNN", "paper1_cnn"), ("Hybrid vs BiLSTM", "paper_bilstm1")]:
        for sd in SEEDS:
            per.append(dict(banding(df, nm, h[("paper1", sd)], h[(b, sd)]), seed=sd))
    P = pd.DataFrame(per)
    L += ["Per seed (selisih poin, fold Hybrid menang, McNemar):", P.to_string(index=False), ""]
    for nm in ["Hybrid vs CNN", "Hybrid vs BiLSTM"]:
        q = P[P.perbandingan == nm]
        L.append(f"{nm}: rata-rata selisih {q.selisih_poin.mean():+.2f} poin; Hybrid lebih tinggi di {(q.selisih_poin > 0).sum()}/3 seed")
    rata = {}
    for a in ars:
        ia = gabung(h[(a, SEEDS[0])])[0]
        rata[a] = [{"idx_uji": ia, "prob": {"uji": np.mean([gabung(h[(a, sd)])[1] for sd in SEEDS], 0)}}]
    uji = []
    for nm, b in [("Hybrid vs CNN (prob rata-rata 3 seed)", "paper1_cnn"), ("Hybrid vs BiLSTM (prob rata-rata 3 seed)", "paper_bilstm1")]:
        ia, pa = rata["paper1"][0]["idx_uji"], rata["paper1"][0]["prob"]["uji"]
        pb = rata[b][0]["prob"]["uji"]
        y = df.loc[ia, "label"].values
        bb, cc, p = I.mcnemar(y, pa, pb)
        uji.append({"perbandingan": nm, "selisih_poin": round((((pa >= .5) == y).mean() - ((pb >= .5) == y).mean()) * 100, 2),
                    "b": bb, "c": cc, "p": p})
    for u, q in zip(uji, I.holm([u["p"] for u in uji])):
        u["p_holm"] = q
    L += ["", "Pendukung — McNemar pada probabilitas rata-rata 3 seed (koreksi Holm 2 uji):", pd.DataFrame(uji).to_string(index=False)]
    I.tulis(f"{PFX}_sk1d_ringkasan.txt", "\n".join(L))


def fsk2(df):
    t0 = teks_F()
    A, i, L = R.skenario(df, f"{PFX}_sk2", "VERSI FARIZ — Komposisi n-gram TF-IDF", R.NGRAMS,
                         lambda n: dict(t0, ngram=n), "ngram")
    I.tulis_json(f"{PFX}_sk2_pemenang.json", {"ngram": A.loc[i, "ngram"]})
    I.tulis(f"{PFX}_sk2_ringkasan.txt", "\n".join(L))


def _varian_sk3():
    return [("-", 0)] + [(k, n) for k in R.KORPUS for n in R.TOPN]


def _buat_sk3(t0):
    return lambda v: dict(t0, korpus=v[0] if v[1] else TEKS_F["korpus"], topn=v[1], metode="tfidf" if v[1] else "tambah")


def fsk3(df):
    t0 = dict(teks_F(), topn=0)
    varian, buat = _varian_sk3(), _buat_sk3(t0)
    A, i, L = R.skenario(df, f"{PFX}_sk3", "VERSI FARIZ — Ekspansi GloVe (metode rujukan: isi nilai 0)", varian, buat, "ekspansi")
    H = {v: lf(df, buat(v)) for v in varian}
    uji = [banding(df, f"{v[0]} Top-{v[1]} vs tanpa", H[v], H[varian[0]]) for v in varian[1:]]
    for u, q in zip(uji, I.holm([u["p"] for u in uji])):
        u["p_holm"] = q
    L += ["", "McNemar tiap varian vs TANPA ekspansi (koreksi Holm, 9 uji):", pd.DataFrame(uji).to_string(index=False)]
    v = varian[i]
    I.tulis_json(f"{PFX}_sk3_pemenang.json", {"korpus": v[0] if v[1] else TEKS_F["korpus"], "topn": v[1],
                                          "metode": "tfidf" if v[1] else "tambah"})
    I.tulis(f"{PFX}_sk3_ringkasan.txt", "\n".join(L))


def _sk4_hasil(df):
    t = teks_F()
    to = dict(t, ocr=True)
    R4 = {"Teks": lf(df, t), "Teks+OCR": lf(df, to),
          "Gambar VGG16": R.lima_fold(lambda k: I.run_gambar(df, "vgg16", k))}
    for a in ["Teks", "Teks+OCR"]:
        R4[f"Late: {a} + VGG16"] = [I.late(df, k, R4[a][k], R4["Gambar VGG16"][k]) for k in range(I.N_FOLD)]
    return t, R4


def fsk4(df):
    t, R4 = _sk4_hasil(df)
    rows, pf, oof = [], [], {}
    for nm, h in R4.items():
        d, o = I.rekap(nm, h)
        rows.append(d)
        pf += I.per_fold(nm, h)
        oof[nm] = o
    A = pd.DataFrame(rows)
    mm = A[A.model.str.startswith("Late")]
    menang = mm.loc[mm["val_macro_f1"].idxmax(), "model"]
    L = [f"{PFX} SK4 — VERSI FARIZ — Multimodal (OCR, VGG16) + late fusion | teks: {I.kunci_teks(t)}", "=" * 110,
         "Rata-rata 5 fold (uji) ; w_teks = bobot teks per fold (dipilih dari validasi)",
         I.tabel(rows).to_string(index=False), f"PEMENANG (validasi, di antara model multimodal): {menang}", "",
         "Per fold:", pd.DataFrame(pf).to_string(index=False)]
    R.simpan_oof(f"r3_{PFX}_sk4_oof.csv", oof, df)
    I.tulis_json(f"{PFX}_sk4_pemenang.json", {"model": menang, "teks_ocr": "OCR" in menang, "gambar": "vgg16"})
    I.tulis(f"{PFX}_sk4_ringkasan.txt", "\n".join(L))


def fuji(df):
    p4 = I.baca_json(f"{PFX}_sk4_pemenang.json")
    if not p4:
        raise SystemExit("Jalankan fsk4 dulu.")
    t, R4 = _sk4_hasil(df)
    akhir = R4[p4["model"]]
    acuan = R4["Teks+OCR" if p4["teks_ocr"] else "Teks"]
    utama = banding(df, f"{p4['model']} (model akhir) vs teks", akhir, acuan)
    E = []
    # Sk1: hybrid vs CNN / BiLSTM (dengan konfigurasi Sk1)
    h1 = {a: lf(df, dict(TEKS_F, arsitektur=a)) for a in ARS}
    E += [banding(df, "Hybrid vs CNN (Sk1)", h1[UTAMA], h1[ARS_CNN]),
          banding(df, "Hybrid vs BiLSTM (Sk1)", h1[UTAMA], h1[ARS_BILSTM])]
    # Sk2: pemenang vs pembanding terdekat (unigram; bila pemenang unigram -> runner-up validasi)
    t2 = dict(TEKS_F, **{k: v for k, v in (I.baca_json(f"{PFX}_sk1_pemenang.json") or {}).items() if k in TEKS_F})
    ng = (I.baca_json(f"{PFX}_sk2_pemenang.json") or {}).get("ngram", "unigram")
    h2 = {n: lf(df, dict(t2, ngram=n)) for n in R.NGRAMS}
    if ng == "unigram":
        lawan = max((n for n in R.NGRAMS if n != ng), key=lambda n: np.mean([r["val"]["macro_f1"] for r in h2[n]]))
    else:
        lawan = "unigram"
    E.append(banding(df, f"{ng} vs {lawan} (Sk2)", h2[ng], h2[lawan]))
    # Sk3: pemenang vs tanpa (bila pemenang tanpa -> ekspansi terbaik validasi)
    t3 = dict(t2, ngram=ng, topn=0)
    varian, buat = _varian_sk3(), _buat_sk3(t3)
    h3 = {v: lf(df, buat(v)) for v in varian}
    nm3 = lambda v: f"{v[0]} Top-{v[1]}" if v[1] else "tanpa ekspansi"
    best = max(varian, key=lambda v: np.mean([r["val"]["macro_f1"] for r in h3[v]]))
    if best[1]:
        E.append(banding(df, f"{nm3(best)} vs tanpa ekspansi (Sk3)", h3[best], h3[varian[0]]))
    else:
        lw = max(varian[1:], key=lambda v: np.mean([r["val"]["macro_f1"] for r in h3[v]]))
        E.append(banding(df, f"tanpa ekspansi vs {nm3(lw)} (Sk3)", h3[best], h3[lw]))
    # Sk4
    E += [banding(df, "Teks vs Teks+OCR (Sk4)", R4["Teks"], R4["Teks+OCR"]),
          banding(df, "Teks+VGG16 vs Teks+OCR+VGG16 (Sk4)", R4["Late: Teks + VGG16"], R4["Late: Teks+OCR + VGG16"])]
    for u, q in zip(E, I.holm([u["p"] for u in E])):
        u["p_holm"] = q
    # pembanding transparan: model akhir TA lama (hybrid GloVe embedding + VGG16)
    tl = R.teks_terkini()
    hl = lf(df, tl)
    gl = R4["Gambar VGG16"]
    ll = [I.late(df, k, hl[k], gl[k]) for k in range(I.N_FOLD)]
    lama = [banding(df, "Model akhir versi Fariz vs model akhir TA lama", akhir, ll),
            banding(df, "Teks versi Fariz vs teks TA lama", acuan, hl)]
    if BARU and I.baca_json("rP_sk4_pemenang.json"):
        # pembanding: TA "Fariz versi lama" (jalur paper, input n langkah) -> dibaca dari cache runs/
        tv = dict(TEKS_F, arsitektur="paper")
        for f in ["rP_sk1_pemenang.json", "rP_sk2_pemenang.json", "rP_sk3_pemenang.json"]:
            tv.update({k: v for k, v in (I.baca_json(f) or {}).items() if k in tv})
        if not tv["topn"]:
            tv["metode"] = "tambah"
        pv = I.baca_json("rP_sk4_pemenang.json")
        tvo = dict(tv, ocr=pv["teks_ocr"])
        hv = lf(df, tvo)
        lv = [I.late(df, k, hv[k], gl[k]) for k in range(I.N_FOLD)]
        lama += [banding(df, "Model akhir Fariz baru vs model akhir Fariz lama", akhir, lv),
                 banding(df, "Teks Fariz baru vs teks Fariz lama", acuan, hv)]
    L = [f"{PFX} UJI SIGNIFIKANSI — VERSI FARIZ (McNemar eksak, gabungan 5 fold)", "=" * 110,
         "selisih_poin = akurasi A - akurasi B (gabungan 5 fold) ; fold = jumlah fold A lebih akurat ; b = hanya A benar",
         "", "UTAMA (tanpa koreksi):", pd.DataFrame([utama]).to_string(index=False),
         "", "EKSPLORATIF (koreksi Holm, 6 uji):", pd.DataFrame(E).to_string(index=False),
         "", f"PEMBANDING TA LAMA (teks lama: {I.kunci_teks(tl)}):", pd.DataFrame(lama).to_string(index=False)]
    I.tulis(f"{PFX}_uji_ringkasan.txt", "\n".join(L))


def findep(df):
    p4 = I.baca_json(f"{PFX}_sk4_pemenang.json")
    if not p4:
        raise SystemExit("Jalankan fsk4 dulu.")
    t = teks_F()
    ta = dict(t, ocr=p4["teks_ocr"])
    nm = p4["model"]
    rows, L = [], [f"{PFX} UJI DATA INDEPENDEN — VERSI FARIZ | model akhir: {nm}", "=" * 110,
                   "split_silang : latih/validasi subset A -> uji subset B ; split_waktu : uji = subset B Agustus 2026"]
    for sp in ["split_silang", "split_waktu"]:
        yu = I.split_kolom(df, sp)["uji"]["label"].values
        r_t = I.run_teks(df, t, sp)
        r_to = I.run_teks(df, ta, sp) if ta["ocr"] else r_t
        r_g = I.run_gambar(df, "vgg16", sp)
        r_mm = I.late(df, sp, r_to, r_g)
        for lab, r in [("Teks", r_t)] + ([("Teks+OCR", r_to)] if ta["ocr"] else []) + [("Gambar vgg16", r_g), (nm, r_mm)]:
            rows.append({"split": sp, "model": lab, "n_uji": len(yu),
                         **{f"uji_{m}": round(v, 4) for m, v in r["uji"].items()}, "w_teks": r.get("w", "")})
        b, c, p = I.mcnemar(yu, r_mm["prob"]["uji"], r_t["prob"]["uji"])
        L.append(f"  {sp}: {nm} vs Teks -> b={b} c={c} p={p:.4g}")
    L.insert(3, pd.DataFrame(rows).to_string(index=False))
    I.tulis(f"{PFX}_indep_ringkasan.txt", "\n".join(L))


LANGKAH = {"fsk1": fsk1, "fsk1b": fsk1b, "fsk1c": fsk1c, "fsk1d": fsk1d, "fsk2": fsk2, "fsk3": fsk3, "fsk4": fsk4, "fuji": fuji, "findep": findep}

if __name__ == "__main__":
    lewati = ("fsk1b", "fsk1c") if BARU else ("fsk1b", "fsk1c", "fsk1d")
    pilih = [a for a in sys.argv[1:] if a in LANGKAH] or [x for x in LANGKAH if x not in lewati]
    df = I.muat_data()
    print(f"Data: {len(df)} baris | bersih {int((df.konflik == 0).sum())} | dengan OCR {int(df.ada_ocr.sum())}", flush=True)
    for nama in pilih:
        print(f"\n######## {nama.upper()} (VERSI FARIZ) ########", flush=True)
        LANGKAH[nama](df)
