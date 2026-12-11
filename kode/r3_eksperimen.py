"""
REVISI 3 — EKSPERIMEN ULANG Sk1–Sk4 (5-fold) + SENSITIVITAS + UJI DATA INDEPENDEN
=================================================================================
Jalankan semua      :  python r3_eksperimen.py
Sebagian saja       :  python r3_eksperimen.py sk1 sk2        (pilihan: sk1 sk2 sk3 sk4 sens indep)
Bisa dihentikan & dilanjutkan kapan saja (setiap model yang selesai disimpan di hasil_eksperimen_r3/runs).

Skenario (pemenang tiap skenario = rata-rata Macro-F1 VALIDASI di 5 fold, dibawa ke skenario berikutnya):
  Sk1  Arsitektur teks : CNN | BiLSTM | Hybrid CNN-BiLSTM     (model utama tetap Hybrid, sesuai judul TA)
  Sk2  N-gram TF-IDF   : unigram, bigram, trigram, uni-bi, bi-tri, uni-tri
  Sk3  Ekspansi GloVe  : TANPA ekspansi  +  korpus {x, berita, gabungan} x Top-{5,10,15}
  Sk4  Multimodal      : Teks | Teks+OCR | Gambar VGG16 | Gambar CLIP | late fusion semua kombinasi
  sens Sensitivitas    : model akhir dilatih DENGAN 722 grup konflik vs tanpa (data uji sama)
  indep Data independen: split_silang (latih subset A -> uji subset B) dan split_waktu (uji Agustus 2026)
"""
import sys

import numpy as np
import pandas as pd

import inti_r3 as I

ARSITEKTUR = ["cnn", "bilstm", "hybrid"]
NGRAMS = ["unigram", "bigram", "trigram", "unigram-bigram", "bigram-trigram", "unigram-trigram"]
KORPUS, TOPN = ["x", "berita", "gabungan"], [5, 10, 15]


def lima_fold(fn):
    return [fn(k) for k in range(I.N_FOLD)]


def teks_terkini():
    t = dict(I.TEKS_BAWAAN)
    for f in ["r3_sk1_pemenang.json", "r3_sk2_pemenang.json", "r3_sk3_pemenang.json"]:
        p = I.baca_json(f)
        if p:
            t.update({k: v for k, v in p.items() if k in t})
    return t


def simpan_oof(nama, oof, df):
    A = pd.DataFrame(oof)
    A.insert(0, "label", df.loc[A.index, "label"].values)
    A.insert(0, "fold5", df.loc[A.index, "fold5"].values)
    A.insert(0, "id", df.loc[A.index, "id"].values)
    A.to_csv(I.DIR_HASIL / nama, index_label="baris")


def skenario(df, kode, judul, varian, buat_t, kolom):
    """varian: list nilai; buat_t(v) -> konfigurasi teks. Kembalikan baris rekap & pemenang."""
    rows, pf, oof = [], [], {}
    for v in varian:
        t = buat_t(v)
        hasil = lima_fold(lambda k: I.run_teks(df, t, k))
        nm = I.kunci_teks(t)
        d, o = I.rekap(nm, hasil)
        rows.append({kolom: v if not isinstance(v, tuple) else f"{v[0]} Top-{v[1]}" if v[1] else "tanpa ekspansi", **d})
        pf += I.per_fold(nm, hasil)
        oof[nm] = o
    A = pd.DataFrame(rows)
    i_menang = A["val_macro_f1"].idxmax()
    L = [f"R3 {kode.upper()} — {judul}", "=" * 110,
         "Rata-rata 5 fold (uji) ; sd = simpangan baku antar fold ; pemenang = Macro-F1 VALIDASI tertinggi",
         I.tabel(rows, [kolom]).to_string(index=False), f"PEMENANG (validasi): {A.loc[i_menang, kolom]}", "",
         "Per fold:", pd.DataFrame(pf).to_string(index=False)]
    simpan_oof(f"r3_{kode}_oof.csv", oof, df)
    return A, i_menang, L


def sk1(df):
    A, i, L = skenario(df, "sk1", "Arsitektur teks", ARSITEKTUR, lambda a: dict(I.TEKS_BAWAAN, arsitektur=a), "arsitektur")
    menang = I.PAKSA_ARSITEKTUR or A.loc[i, "arsitektur"]
    if menang != A.loc[i, "arsitektur"]:
        L.insert(5, f"Catatan: model utama tetap '{menang}' sesuai rancangan/judul TA; "
                    f"'{A.loc[i, 'arsitektur']}' dilaporkan sebagai konfigurasi terbaik keseluruhan.")
    I.tulis_json("r3_sk1_pemenang.json", {"arsitektur": menang, "terbaik_keseluruhan": A.loc[i, "arsitektur"]})
    I.tulis("r3_sk1_ringkasan.txt", "\n".join(L))


def sk2(df):
    t0 = teks_terkini()
    A, i, L = skenario(df, "sk2", "Komposisi n-gram TF-IDF", NGRAMS, lambda n: dict(t0, ngram=n), "ngram")
    I.tulis_json("r3_sk2_pemenang.json", {"ngram": A.loc[i, "ngram"]})
    I.tulis("r3_sk2_ringkasan.txt", "\n".join(L))


def sk3(df):
    t0 = teks_terkini()
    varian = [("-", 0)] + [(k, n) for k in KORPUS for n in TOPN]
    A, i, L = skenario(df, "sk3", "Ekspansi fitur GloVe (dengan vs tanpa)", varian,
                       lambda v: dict(t0, korpus=v[0] if v[1] else t0["korpus"], topn=v[1]), "ekspansi")
    v = varian[i]
    I.tulis_json("r3_sk3_pemenang.json", {"korpus": v[0] if v[1] else t0["korpus"], "topn": v[1]})
    I.tulis("r3_sk3_ringkasan.txt", "\n".join(L))


def sk3b(df):
    """Sk3 ulang: ekspansi GloVe sesuai penelitian rujukan (fitur TF-IDF bernilai 0 diisi nilai kata mirip).
    Pembanding 'tanpa ekspansi' = run yang sama dengan Sk3 (dibaca dari cache, tidak dilatih ulang)."""
    t0 = dict(teks_terkini(), topn=0, metode="tambah")
    varian = [("-", 0)] + [(k, n) for k in KORPUS for n in TOPN]
    buat = lambda v: dict(t0, korpus=v[0] if v[1] else t0["korpus"], topn=v[1], metode="tfidf" if v[1] else "tambah")
    A, i, L = skenario(df, "sk3b", "Ekspansi GloVe metode rujukan (isi fitur TF-IDF bernilai 0)", varian, buat, "ekspansi")
    hasil = {v: lima_fold(lambda k: I.run_teks(df, buat(v), k)) for v in varian}
    def gabung(rs):
        idx = np.concatenate([r["idx_uji"] for r in rs]); p = np.concatenate([r["prob"]["uji"] for r in rs])
        return idx, p
    i0, p0 = gabung(hasil[varian[0]]); y = df.loc[i0, "label"].values
    uji = []
    for v in varian[1:]:
        iv, pv = gabung(hasil[v]); assert (iv == i0).all()
        b, c, p = I.mcnemar(y, pv, p0)
        uji.append((f"{v[0]} Top-{v[1]}", b, c, p))
    ph = I.holm([u[3] for u in uji])
    L += ["", "McNemar tiap varian ekspansi vs TANPA ekspansi (b = hanya ekspansi benar, c = hanya tanpa ekspansi benar):"]
    L += [f"  {n:16s} b={b:5d} c={c:5d} p={p:.4g} p_holm={q:.4g}" for (n, b, c, p), q in zip(uji, ph)]
    v = varian[i]
    I.tulis_json("r3_sk3b_pemenang.json", {"korpus": v[0] if v[1] else t0["korpus"], "topn": v[1],
                                           "metode": "tfidf" if v[1] else "tambah"})
    I.tulis("r3_sk3b_ringkasan.txt", "\n".join(L))
    print("\n".join(L), flush=True)


def sk3c(df):
    """Analisis tambahan: Sk3 TANPA GloVe embedding (embedding acak yang dilatih), ekspansi metode rujukan.
    Pembanding: tanpa ekspansi (embedding acak) dan model utama (GloVe embedding, tanpa ekspansi)."""
    t0 = dict(teks_terkini(), topn=0, metode="tambah", emb="acak")
    varian = [("-", 0)] + [(k, n) for k in KORPUS for n in TOPN]
    buat = lambda v: dict(t0, korpus=v[0] if v[1] else t0["korpus"], topn=v[1], metode="tfidf" if v[1] else "tambah")
    A, i, L = skenario(df, "sk3c", "Sk3 TANPA GloVe embedding (embedding acak) + ekspansi metode rujukan", varian, buat, "ekspansi")
    hasil = {v: lima_fold(lambda k: I.run_teks(df, buat(v), k)) for v in varian}
    utama = lima_fold(lambda k: I.run_teks(df, dict(t0, emb="glove"), k))
    def gabung(rs):
        return np.concatenate([r["idx_uji"] for r in rs]), np.concatenate([r["prob"]["uji"] for r in rs])
    i0, p0 = gabung(hasil[varian[0]]); y = df.loc[i0, "label"].values
    iu, pu = gabung(utama); assert (iu == i0).all()
    uji = []
    for v in varian[1:]:
        iv, pv = gabung(hasil[v]); assert (iv == i0).all()
        b, c, p = I.mcnemar(y, pv, p0)
        uji.append((f"{v[0]} Top-{v[1]}", b, c, p))
    ph = I.holm([u[3] for u in uji])
    L += ["", "McNemar tiap varian ekspansi vs TANPA ekspansi (keduanya TANPA GloVe embedding):"]
    L += [f"  {n:16s} b={b:5d} c={c:5d} p={p:.4g} p_holm={q:.4g}" for (n, b, c, p), q in zip(uji, ph)]
    ru, _ = I.rekap("utama", utama)
    L += ["", f"Pembanding MODEL UTAMA (GloVe embedding, tanpa ekspansi): val macroF1 {ru['val_macro_f1']:.4f} | "
              f"uji acc {ru['uji_accuracy']:.4f} | uji macroF1 {ru['uji_macro_f1']:.4f}"]
    v = varian[i]
    iv, pv = gabung(hasil[v]); b, c, p = I.mcnemar(y, pv, pu)
    L.append(f"Pemenang sk3c ({A.loc[i, 'ekspansi']}) vs MODEL UTAMA: b={b} c={c} p={p:.4g} (b = hanya sk3c benar)")
    I.tulis("r3_sk3c_ringkasan.txt", "\n".join(L))
    print("\n".join(L), flush=True)


def sk3d(df):
    """Sk3 dengan arsitektur SAMA seperti penelitian rujukan (Fariz & Setiawan):
    TF-IDF (+ ekspansi GloVe isi nilai 0) -> Conv1D -> MaxPool -> BiLSTM, TANPA embedding.
    Pembanding: tanpa ekspansi (arsitektur sama) dan model utama (hybrid GloVe embedding, tanpa ekspansi)."""
    t0 = dict(teks_terkini(), topn=0, metode="tambah", arsitektur="fariz")
    varian = [("-", 0)] + [(k, n) for k in KORPUS for n in TOPN]
    buat = lambda v: dict(t0, korpus=v[0] if v[1] else t0["korpus"], topn=v[1], metode="tfidf" if v[1] else "tambah")
    A, i, L = skenario(df, "sk3d", "Sk3 arsitektur rujukan: TF-IDF(+ekspansi) -> CNN-BiLSTM tanpa embedding", varian, buat, "ekspansi")
    hasil = {v: lima_fold(lambda k: I.run_teks(df, buat(v), k)) for v in varian}
    utama = lima_fold(lambda k: I.run_teks(df, dict(teks_terkini(), topn=0, metode="tambah"), k))
    def gabung(rs):
        return np.concatenate([r["idx_uji"] for r in rs]), np.concatenate([r["prob"]["uji"] for r in rs])
    i0, p0 = gabung(hasil[varian[0]]); y = df.loc[i0, "label"].values
    iu, pu = gabung(utama); assert (iu == i0).all()
    uji = []
    for v in varian[1:]:
        iv, pv = gabung(hasil[v]); assert (iv == i0).all()
        b, c, p = I.mcnemar(y, pv, p0)
        uji.append((f"{v[0]} Top-{v[1]}", b, c, p))
    ph = I.holm([u[3] for u in uji])
    L += ["", "McNemar tiap varian ekspansi vs TANPA ekspansi (arsitektur rujukan):"]
    L += [f"  {n:16s} b={b:5d} c={c:5d} p={p:.4g} p_holm={q:.4g}" for (n, b, c, p), q in zip(uji, ph)]
    ru, _ = I.rekap("utama", utama)
    L += ["", f"Pembanding MODEL UTAMA (hybrid, GloVe embedding, tanpa ekspansi): val macroF1 {ru['val_macro_f1']:.4f} | "
              f"uji acc {ru['uji_accuracy']:.4f} | uji macroF1 {ru['uji_macro_f1']:.4f}"]
    v = varian[i]
    iv, pv = gabung(hasil[v]); b, c, p = I.mcnemar(y, pv, pu)
    L.append(f"Pemenang sk3d ({A.loc[i, 'ekspansi']}) vs MODEL UTAMA: b={b} c={c} p={p:.4g} (b = hanya sk3d benar)")
    I.tulis("r3_sk3d_ringkasan.txt", "\n".join(L))
    print("\n".join(L), flush=True)


def sk4(df):
    t = teks_terkini()
    to = dict(t, ocr=True)
    R = {"Teks": lima_fold(lambda k: I.run_teks(df, t, k)),
         "Teks+OCR": lima_fold(lambda k: I.run_teks(df, to, k)),
         "Gambar VGG16": lima_fold(lambda k: I.run_gambar(df, "vgg16", k)),
         "Gambar CLIP": lima_fold(lambda k: I.run_gambar(df, "clip", k))}
    for a in ["Teks", "Teks+OCR"]:
        for g in ["Gambar VGG16", "Gambar CLIP"]:
            R[f"Late: {a} + {g.split()[1]}"] = [I.late(df, k, R[a][k], R[g][k]) for k in range(I.N_FOLD)]
    rows, pf, oof = [], [], {}
    for nm, h in R.items():
        d, o = I.rekap(nm, h)
        rows.append(d)
        pf += I.per_fold(nm, h)
        oof[nm] = o
    A = pd.DataFrame(rows)
    mm = A[A.model.str.startswith("Late")]
    menang = mm.loc[mm["val_macro_f1"].idxmax(), "model"]
    acuan = "Teks+OCR" if "Teks+OCR" in menang else "Teks"
    L = [f"R3 SK4 — Multimodal (OCR, VGG16, CLIP) + late fusion | teks: {I.kunci_teks(t)}", "=" * 110,
         "Rata-rata 5 fold (uji) ; w_teks = bobot teks per fold (dipilih dari validasi)",
         I.tabel(rows).to_string(index=False),
         f"PEMENANG (validasi, di antara model multimodal): {menang}", "",
         "Per fold:", pd.DataFrame(pf).to_string(index=False)]
    simpan_oof("r3_sk4_oof.csv", oof, df)
    gbr = "clip" if "CLIP" in menang else "vgg16"
    I.tulis_json("r3_sk4_pemenang.json", {"model": menang, "teks_ocr": "OCR" in menang, "gambar": gbr})
    I.tulis("r3_sk4_ringkasan.txt", "\n".join(L))


def akhir():
    t = teks_terkini()
    p = I.baca_json("r3_sk4_pemenang.json")
    if not p:
        raise SystemExit("Jalankan sk4 dulu.")
    return dict(t, ocr=p["teks_ocr"]), t, p["gambar"], p["model"]


def sens(df):
    ta, _, gbr, nm = akhir()
    rows, L = [], [f"R3 SENSITIVITAS — 722 grup konflik | model akhir: {nm}", "=" * 110,
                   f"Data uji SAMA (data bersih); bedanya hanya data LATIH ditambah {int(df.konflik.sum())} baris konflik atau tidak."]
    oof = {}
    for kf, lab in [(False, "Tanpa konflik (utama)"), (True, "Dengan konflik di data latih")]:
        rt = lima_fold(lambda k: I.run_teks(df, ta, k, konflik=kf))
        rg = lima_fold(lambda k: I.run_gambar(df, gbr, k, konflik=kf))
        h = [I.late(df, k, rt[k], rg[k], konflik=kf) for k in range(I.N_FOLD)]
        d, o = I.rekap(lab, h)
        rows.append(d)
        oof[lab] = o
        # keyakinan model: rata-rata |p - 0,5| dan porsi prediksi di zona ragu 0,4-0,6
        pr = o.values
        d["keyakinan"] = float(np.mean(np.abs(pr - 0.5)))
        d["zona_ragu"] = float(np.mean((pr >= 0.4) & (pr <= 0.6)))
    y = df.loc[oof["Tanpa konflik (utama)"].index, "label"].values
    b, c, p = I.mcnemar(y, oof["Tanpa konflik (utama)"].values, oof["Dengan konflik di data latih"].values)
    L += [I.tabel(rows, ["model"]).join(pd.DataFrame(rows)[["keyakinan", "zona_ragu"]].round(4)).to_string(index=False),
          f"\nMcNemar (gabungan 5 fold): tanpa vs dengan konflik: b={b} c={c} p={p:.4g}"]
    simpan_oof("r3_sens_oof.csv", oof, df)
    I.tulis("r3_sens_ringkasan.txt", "\n".join(L))


def indep(df):
    ta, t, gbr, nm = akhir()
    rows, L = [], [f"R3 UJI DATA INDEPENDEN | model akhir: {nm}", "=" * 110,
                   "split_silang : latih/validasi subset A (dataset kelompok) -> uji subset B (pengumpulan terpisah)",
                   "split_waktu  : uji = subset B periode Agustus 2026; latih/validasi = sisanya (tanpa grup kembar)"]
    for sp in ["split_silang", "split_waktu"]:
        s = I.split_kolom(df, sp)
        yu = s["uji"]["label"].values
        r_t = I.run_teks(df, t, sp)
        r_to = I.run_teks(df, ta, sp) if ta["ocr"] else r_t
        r_g = I.run_gambar(df, gbr, sp)
        r_mm = I.late(df, sp, r_to, r_g)
        for lab, r in [("Teks", r_t), ("Teks+OCR", r_to), (f"Gambar {gbr}", r_g), (nm, r_mm)]:
            if lab == "Teks+OCR" and not ta["ocr"]:
                continue
            rows.append({"split": sp, "model": lab, "n_uji": len(yu), **{f"uji_{m}": round(v, 4) for m, v in r["uji"].items()},
                         "w_teks": r.get("w", "")})
        b, c, p = I.mcnemar(yu, r_mm["prob"]["uji"], r_t["prob"]["uji"])
        L.append(f"  {sp}: {nm} vs Teks -> b={b} c={c} p={p:.4g}")
    L.insert(4, pd.DataFrame(rows).to_string(index=False))
    I.tulis("r3_indep_ringkasan.txt", "\n".join(L))


LANGKAH = {"sk1": sk1, "sk2": sk2, "sk3": sk3, "sk3b": sk3b, "sk3c": sk3c, "sk3d": sk3d, "sk4": sk4, "sens": sens, "indep": indep}

if __name__ == "__main__":
    pilih = [a for a in sys.argv[1:] if a in LANGKAH] or [x for x in LANGKAH if x not in ("sk3b", "sk3c", "sk3d")]
    df = I.muat_data()
    print(f"Data: {len(df)} baris | bersih {int((df.konflik == 0).sum())} | dengan OCR {int(df.ada_ocr.sum())}", flush=True)
    for nama in pilih:
        print(f"\n######## {nama.upper()} ########", flush=True)
        LANGKAH[nama](df)
