"""
TA VERSI FARIZ — SUSUNAN SEPERTI ARTIKEL FARIZ (JITK 2025): Hybrid di skenario akhir
==================================================================================
Revisi pembimbing (27 Nov 2026): susunan skenario mengikuti artikel Fariz; Hybrid diuji belakangan;
uji sampai significance test; ekspansi ditambah Top-20.

ATURAN (ditetapkan SEBELUM dijalankan; semua hasil dilaporkan apa pun hasilnya):
  Model teks pembanding : CNN = paper_cnn (input n langkah, sesuai rujukan)
                          BiLSTM = paper_bilstm1 (input 1 langkah; BiLSTM n langkah gagal belajar)
  Hybrid                : paper (CNN-BiLSTM sesuai rujukan, input n langkah)
  Pengaturan latihan    : sama dengan jalur "paper" (10.000 fitur, min_df 25, 5 epoch, seed 42)
  Pemilihan             : Macro-F1 VALIDASI tertinggi (rata-rata 5 fold); angka dilaporkan = data uji

  S1 Baseline   : CNN & BiLSTM, unigram, tanpa ekspansi
  S2 N-gram     : CNN & BiLSTM x 6 n-gram; pemenang dipilih PER MODEL
  S3 Ekspansi   : CNN & BiLSTM (n-gram pemenang S2 masing-masing) x {tanpa, X/berita/gabungan x Top-5/10/15/20}
                  pemenang per model; McNemar tiap varian vs tanpa (Holm 12 uji per model)
  S4 Hybrid     : S4.1 Hybrid tanpa ekspansi; S4.2 Hybrid dengan ekspansi (3 korpus x Top-5/10/15/20)
                  n-gram Hybrid = n-gram dengan rata-rata Macro-F1 validasi S2 (CNN & BiLSTM) tertinggi
                  model utama = Hybrid (sesuai judul); konfigurasi = Macro-F1 validasi tertinggi di S4
  S5 Multimodal : teks = konfigurasi Hybrid pemenang S4; Teks, Teks+OCR, VGG16, late fusion
                  model akhir = Macro-F1 validasi tertinggi di antara model multimodal
  Uji           : McNemar eksak antar skenario (seperti Tabel 14 Fariz) + koreksi Holm; uji utama S4 -> S5 tanpa koreksi
  Independen    : model akhir pada split_silang & split_waktu

Jalankan (Colab):  R3_JALUR=paper python rS_eksperimen.py            (semua)
                   R3_JALUR=paper python rS_eksperimen.py s2 s3      (sebagian)
Hasil berawalan rS_ -> tidak menimpa hasil lain. Run yang sudah ada (cache runs/) dipakai ulang.
"""
import os
import sys

os.environ["R3_JALUR"] = "paper"          # susunan ini selalu memakai layer jalur paper
import numpy as np
import pandas as pd

import inti_r3 as I
import r3_eksperimen as R
import rF_eksperimen as FZ

PFX = "rS"
MODEL = {"paper_cnn": "CNN", "paper_bilstm1": "BiLSTM (input 1 langkah)"}
HYBRID = "paper"
TOPN = [5, 10, 15, 20]
VAR = [("-", 0)] + [(k, n) for k in R.KORPUS for n in TOPN]
DASAR = dict(FZ.TEKS_F, arsitektur=HYBRID, ngram="unigram", korpus="gabungan", topn=0, metode="tambah")


def nm_var(v):
    return f"{v[0]} Top-{v[1]}" if v[1] else "tanpa ekspansi"


def t_var(t0, v):
    return dict(t0, korpus=v[0] if v[1] else DASAR["korpus"], topn=v[1], metode="tfidf" if v[1] else "tambah")


def vmf(h):
    return float(np.mean([r["val"]["macro_f1"] for r in h]))


def holm_isi(rows):
    for u, q in zip(rows, I.holm([u["p"] for u in rows])):
        u["p_holm"] = q
    return rows


def s1(df):
    L = []
    A, i, L1 = R.skenario(df, f"{PFX}_s1", "S1 BASELINE — CNN & BiLSTM (unigram, tanpa ekspansi)", list(MODEL),
                          lambda a: dict(DASAR, arsitektur=a), "arsitektur")
    L1.insert(1, "Nama: " + "; ".join(f"{k} = {v}" for k, v in MODEL.items()))
    I.tulis(f"{PFX}_s1_ringkasan.txt", "\n".join(L1))


def s2(df):
    pem, L = {}, []
    for a, nama in MODEL.items():
        A, i, Lx = R.skenario(df, f"{PFX}_s2_{a}", f"S2 N-GRAM — {nama}", R.NGRAMS,
                              lambda n, a=a: dict(DASAR, arsitektur=a, ngram=n), "ngram")
        pem[a] = A.loc[i, "ngram"]
        L += Lx + [""]
    # n-gram untuk Hybrid: rata-rata Macro-F1 validasi CNN & BiLSTM tertinggi
    skor = {n: np.mean([vmf(FZ.lf(df, dict(DASAR, arsitektur=a, ngram=n))) for a in MODEL]) for n in R.NGRAMS}
    ng_h = max(R.NGRAMS, key=lambda n: (round(skor[n], 6), -R.NGRAMS.index(n)))
    L += ["Rata-rata Macro-F1 validasi CNN & BiLSTM per n-gram (untuk Hybrid di S4):",
          "  " + " | ".join(f"{n} {skor[n]:.4f}" for n in R.NGRAMS), f"n-gram Hybrid: {ng_h}"]
    I.tulis_json(f"{PFX}_s2_pemenang.json", {"per_model": pem, "ngram_hybrid": ng_h})
    I.tulis(f"{PFX}_s2_ringkasan.txt", "\n".join(L))


def _s2():
    p = I.baca_json(f"{PFX}_s2_pemenang.json")
    if not p:
        raise SystemExit("Jalankan s2 dulu.")
    return p


def _blok_ekspansi(df, kode, judul, t0):
    A, i, L = R.skenario(df, kode, judul, VAR, lambda v: t_var(t0, v), "ekspansi")
    H = {v: FZ.lf(df, t_var(t0, v)) for v in VAR}
    uji = holm_isi([FZ.banding(df, f"{nm_var(v)} vs tanpa", H[v], H[VAR[0]]) for v in VAR[1:]])
    L += ["", f"McNemar tiap varian vs TANPA ekspansi (koreksi Holm, {len(uji)} uji):", pd.DataFrame(uji).to_string(index=False)]
    return VAR[i], L


def s3(df):
    p2, pem, L = _s2(), {}, []
    for a, nama in MODEL.items():
        t0 = dict(DASAR, arsitektur=a, ngram=p2["per_model"][a])
        v, Lx = _blok_ekspansi(df, f"{PFX}_s3_{a}", f"S3 EKSPANSI GloVe — {nama} ({t0['ngram']})", t0)
        pem[a] = {"korpus": v[0], "topn": v[1]}
        L += Lx + [""]
    I.tulis_json(f"{PFX}_s3_pemenang.json", pem)
    I.tulis(f"{PFX}_s3_ringkasan.txt", "\n".join(L))


def s4(df):
    p2 = _s2()
    t0 = dict(DASAR, arsitektur=HYBRID, ngram=p2["ngram_hybrid"])
    v, L = _blok_ekspansi(df, f"{PFX}_s4", f"S4 HYBRID CNN-BiLSTM — S4.1 tanpa ekspansi & S4.2 dengan ekspansi ({t0['ngram']})", t0)
    L.insert(1, "Baris 'tanpa ekspansi' = S4.1; baris lain = S4.2.")
    I.tulis_json(f"{PFX}_s4_pemenang.json", {"arsitektur": HYBRID, "ngram": t0["ngram"], "korpus": v[0] if v[1] else DASAR["korpus"],
                                          "topn": v[1], "metode": "tfidf" if v[1] else "tambah"})
    I.tulis(f"{PFX}_s4_ringkasan.txt", "\n".join(L))


def teks_akhir():
    p = I.baca_json(f"{PFX}_s4_pemenang.json")
    if not p:
        raise SystemExit("Jalankan s4 dulu.")
    return dict(DASAR, **p)


def _s5_hasil(df):
    t = teks_akhir()
    R5 = {"Teks": FZ.lf(df, t), "Teks+OCR": FZ.lf(df, dict(t, ocr=True)),
          "Gambar VGG16": R.lima_fold(lambda k: I.run_gambar(df, "vgg16", k))}
    for a in ["Teks", "Teks+OCR"]:
        R5[f"Late: {a} + VGG16"] = [I.late(df, k, R5[a][k], R5["Gambar VGG16"][k]) for k in range(I.N_FOLD)]
    return t, R5


def s5(df):
    t, R5 = _s5_hasil(df)
    rows, pf, oof = [], [], {}
    for nm, h in R5.items():
        d, o = I.rekap(nm, h)
        rows.append(d); pf += I.per_fold(nm, h); oof[nm] = o
    A = pd.DataFrame(rows)
    mm = A[A.model.str.startswith("Late")]
    menang = mm.loc[mm["val_macro_f1"].idxmax(), "model"]
    L = [f"{PFX} S5 — Multimodal (OCR, VGG16) + late fusion | teks: {I.kunci_teks(t)}", "=" * 110,
         "Rata-rata 5 fold (uji) ; w_teks = bobot teks per fold (dipilih dari validasi)",
         I.tabel(rows).to_string(index=False), f"MODEL AKHIR (validasi, di antara model multimodal): {menang}", "",
         "Per fold:", pd.DataFrame(pf).to_string(index=False)]
    R.simpan_oof(f"r3_{PFX}_s5_oof.csv", oof, df)
    I.tulis_json(f"{PFX}_s5_pemenang.json", {"model": menang, "teks_ocr": "OCR" in menang})
    I.tulis(f"{PFX}_s5_ringkasan.txt", "\n".join(L))


def uji(df):
    p2, p3 = _s2(), I.baca_json(f"{PFX}_s3_pemenang.json")
    p5 = I.baca_json(f"{PFX}_s5_pemenang.json")
    if not (p3 and p5):
        raise SystemExit("Jalankan s3 dan s5 dulu.")
    E = []
    h1, h2, h3 = {}, {}, {}
    for a, nama in MODEL.items():
        h1[a] = FZ.lf(df, dict(DASAR, arsitektur=a))
        t2 = dict(DASAR, arsitektur=a, ngram=p2["per_model"][a])
        h2[a] = FZ.lf(df, t2)
        h3[a] = FZ.lf(df, t_var(t2, (p3[a]["korpus"], p3[a]["topn"])))
        E.append(FZ.banding(df, f"S1 -> S2 ({nama}: unigram -> {t2['ngram']})", h2[a], h1[a]))
        E.append(FZ.banding(df, f"S2 -> S3 ({nama}: tanpa -> {nm_var((p3[a]['korpus'], p3[a]['topn']))})", h3[a], h2[a]))
    terbaik = max(MODEL, key=lambda a: vmf(h3[a]))
    th = dict(DASAR, arsitektur=HYBRID, ngram=p2["ngram_hybrid"])
    h41 = FZ.lf(df, th)
    t, R5 = _s5_hasil(df)
    h42 = R5["Teks+OCR" if p5["teks_ocr"] else "Teks"]
    akhir = R5[p5["model"]]
    E.append(FZ.banding(df, f"S3 -> S4.1 ({MODEL[terbaik]} terbaik S3 -> Hybrid tanpa ekspansi)", h41, h3[terbaik]))
    E.append(FZ.banding(df, f"S4.1 -> S4.2 (Hybrid tanpa -> dengan ekspansi terpilih)", h42, h41))
    E.append(FZ.banding(df, f"S3 -> S4.2 ({MODEL[terbaik]} terbaik S3 -> Hybrid terpilih)", h42, h3[terbaik]))
    E.append(FZ.banding(df, "Teks vs Teks+OCR (S5)", R5["Teks"], R5["Teks+OCR"]))
    E = holm_isi(E)
    utama = FZ.banding(df, f"S4 -> S5 ({p5['model']} (model akhir) vs teks Hybrid)", akhir, h42)
    awal = FZ.banding(df, f"S1 -> S5 (model akhir vs baseline {MODEL[terbaik]})", akhir, h1[terbaik])
    L = [f"{PFX} UJI SIGNIFIKANSI — susunan seperti artikel Fariz (McNemar eksak, gabungan 5 fold)", "=" * 110,
         "selisih_poin = akurasi sesudah - akurasi sebelum ; fold = jumlah fold 'sesudah' lebih akurat ; b = hanya 'sesudah' benar",
         "", "UTAMA (tanpa koreksi):", pd.DataFrame([utama]).to_string(index=False),
         "", f"ANTAR SKENARIO (koreksi Holm, {len(E)} uji):", pd.DataFrame(E).to_string(index=False),
         "", "Gambaran keseluruhan (tanpa koreksi):", pd.DataFrame([awal]).to_string(index=False)]
    I.tulis(f"{PFX}_uji_ringkasan.txt", "\n".join(L))


def indep(df):
    p5 = I.baca_json(f"{PFX}_s5_pemenang.json")
    if not p5:
        raise SystemExit("Jalankan s5 dulu.")
    t = teks_akhir()
    ta = dict(t, ocr=p5["teks_ocr"])
    nm = p5["model"]
    rows, L = [], [f"{PFX} UJI DATA INDEPENDEN | model akhir: {nm}", "=" * 110,
                   "split_silang : latih/validasi sumber 1 -> uji sumber 2 ; split_waktu : uji = data Agustus 2026"]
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


LANGKAH = {"s1": s1, "s2": s2, "s3": s3, "s4": s4, "s5": s5, "uji": uji, "indep": indep}

if __name__ == "__main__":
    pilih = [a for a in sys.argv[1:] if a in LANGKAH] or list(LANGKAH)
    df = I.muat_data()
    print(f"Data: {len(df)} baris | bersih {int((df.konflik == 0).sum())}", flush=True)
    for nama in pilih:
        print(f"\n######## {nama.upper()} (SUSUNAN ARTIKEL FARIZ) ########", flush=True)
        LANGKAH[nama](df)
