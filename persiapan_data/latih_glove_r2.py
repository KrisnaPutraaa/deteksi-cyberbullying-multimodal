"""
LATIH GLOVE (revisi 2) — GloVe dari korpus X, berita, atau gabungan + daftar kata mirip
=======================================================================================
Jalankan dari folder D:\\TA Krisna Revisi 2, SETELAH r2_2_siapkan_korpus.py:
    python latih_glove_r2.py --korpus gabungan --dimensi 100
    python latih_glove_r2.py --korpus x        --dimensi 100
    python latih_glove_r2.py --korpus berita   --dimensi 100
(Bisa beberapa dimensi sekaligus, mis. --dimensi 50 100 300, tapi waktunya bertambah.)

Metode GloVe sama seperti versi lama (Pennington dkk., 2014): jendela 10 berbobot 1/jarak,
x_max=100, alpha=0.75, AdaGrad lr=0.05. Bedanya: matriks ko-okurensi dihitung per potongan
(hemat RAM) karena korpus berita jauh lebih besar (+-15 juta kata).

Keluaran (folder glove_r2/):
    glove_<korpus>_<dim>d.txt               vektor kata (format teks GloVe)
    ringkasan_glove_<korpus>.txt            statistik, loss, dan contoh kata terdekat (cek kualitas similarity)

Perkiraan waktu (CPU): korpus x beberapa menit; gabungan +-30-90 menit per dimensi.
Waktu per epoch dicetak di layar, jadi perkiraan total terlihat setelah epoch pertama.
"""
import argparse
import time
from collections import Counter
from pathlib import Path

import numpy as np

DIR = Path("hasil_r2")
OUT = Path("glove_r2")
KATA_CEK = ["goblok", "tolol", "bodoh", "jelek", "gendut", "burik", "sampah", "hina", "kucing", "makan", "tidak"]


def baca_korpus(nama):
    p = DIR / f"korpus_{nama}.txt"
    if not p.exists():
        raise SystemExit(f"{p} tidak ditemukan. Jalankan dulu: python r2_2_siapkan_korpus.py")
    return [b for b in p.read_text(encoding="utf-8").splitlines() if b.strip()]


def kookurensi(kalimat, idx, jendela, potong_token=3_000_000):
    """Ko-okurensi simetris berbobot 1/jarak, dijumlah per potongan agar RAM aman (scipy.sparse)."""
    from scipy.sparse import coo_matrix
    V = len(idx)
    total = None

    def proses(datar):
        nonlocal total
        a_all, b_all, w_all = [], [], []
        for d in range(1, jendela + 1):
            a, b = datar[:-d], datar[d:]
            m = (a >= 0) & (b >= 0)
            a, b = a[m], b[m]
            w = np.full(len(a), 1.0 / d, dtype=np.float32)
            a_all += [a, b]
            b_all += [b, a]
            w_all += [w, w]
        M = coo_matrix((np.concatenate(w_all), (np.concatenate(a_all), np.concatenate(b_all))),
                       shape=(V, V), dtype=np.float32).tocsr()
        total = M if total is None else total + M

    buf, n_buf, t0 = [], 0, time.time()
    for i, k in enumerate(kalimat, 1):
        ids = [idx[w] for w in k.split() if w in idx]
        if len(ids) >= 2:
            buf.append(np.array(ids, dtype=np.int32))
            buf.append(np.full(jendela, -1, dtype=np.int32))       # pemisah antar-dokumen
            n_buf += len(ids)
        if n_buf >= potong_token or (i == len(kalimat) and buf):
            proses(np.concatenate(buf))
            buf, n_buf = [], 0
            print(f"  ko-okurensi: {i}/{len(kalimat)} dokumen | {time.time() - t0:.0f} detik", flush=True)
    c = total.tocoo()
    return c.row.astype(np.int32), c.col.astype(np.int32), c.data.astype(np.float32)


def latih(baris, kolom, X, V, dim, epoch, seed, lr=0.05, x_max=100.0, alpha=0.75, batch=262144):
    import tensorflow as tf
    tf.random.set_seed(seed)
    rng = np.random.default_rng(seed)
    init = lambda shape: tf.Variable((rng.random(shape, dtype=np.float32) - 0.5) / dim)
    W, Wt, b, bt = init((V, dim)), init((V, dim)), init((V,)), init((V,))
    opt = tf.keras.optimizers.Adagrad(learning_rate=lr, initial_accumulator_value=1.0)
    fx = np.where(X < x_max, (X / x_max) ** alpha, 1.0).astype(np.float32)
    logX = np.log(X).astype(np.float32)
    n = len(X)

    @tf.function
    def langkah(i, j, f, lx):
        with tf.GradientTape() as tape:
            pred = (tf.reduce_sum(tf.gather(W, i) * tf.gather(Wt, j), axis=1)
                    + tf.gather(b, i) + tf.gather(bt, j))
            loss = tf.reduce_sum(f * tf.square(pred - lx))
        g = tape.gradient(loss, [W, Wt, b, bt])
        opt.apply_gradients(zip(g, [W, Wt, b, bt]))
        return loss

    riwayat, t0 = [], time.time()
    for e in range(1, epoch + 1):
        urut = rng.permutation(n)
        total = 0.0
        for s in range(0, n, batch):
            k = urut[s:s + batch]
            total += float(langkah(baris[k], kolom[k], fx[k], logX[k]))
        riwayat.append(total / n)
        lama = time.time() - t0
        if e == 1:
            print(f"    epoch 1 selesai ({lama:.0f} detik) -> perkiraan total {lama * epoch / 60:.0f} menit", flush=True)
        if e % 5 == 0 or e == epoch:
            print(f"    {dim}d epoch {e:>3}/{epoch} | loss {total / n:.4f} | {lama:.0f} detik", flush=True)
    return W.numpy() + Wt.numpy(), riwayat


def kata_terdekat(vek, kata, idx, k=8):
    norm = vek / (np.linalg.norm(vek, axis=1, keepdims=True) + 1e-9)
    hasil = {}
    for w in KATA_CEK:
        if w in idx:
            sim = norm @ norm[idx[w]]
            sim[idx[w]] = -1
            top = np.argsort(-sim)[:k]
            hasil[w] = [f"{kata[i]} ({sim[i]:.2f})" for i in top]
    return hasil


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--korpus", choices=["x", "berita", "gabungan"], default="gabungan")
    ap.add_argument("--dimensi", type=int, nargs="+", default=[100])
    ap.add_argument("--epoch", type=int, default=50)
    ap.add_argument("--min-count", type=int, default=5)
    ap.add_argument("--jendela", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)

    kalimat = baca_korpus(a.korpus)
    hit = Counter(w for k in kalimat for w in k.split())
    kata = [w for w, c in sorted(hit.items(), key=lambda x: (-x[1], x[0])) if c >= a.min_count]
    idx = {w: i for i, w in enumerate(kata)}
    L = [f"RINGKASAN GLOVE R2 — korpus: {a.korpus}", "=" * 60,
         f"Dokumen: {len(kalimat)} | token: {sum(hit.values())} | kata unik: {len(hit)}",
         f"Kosakata GloVe (min_count={a.min_count}): {len(kata)} kata"]
    print("\n".join(L))

    print("\nMenghitung ko-okurensi ...")
    baris, kolom, X = kookurensi(kalimat, idx, a.jendela)
    del kalimat
    L.append(f"Pasangan ko-okurensi non-nol: {len(X)}")
    L.append(f"Parameter: jendela={a.jendela} (1/jarak), x_max=100, alpha=0.75, AdaGrad lr=0.05, "
             f"epoch={a.epoch}, seed={a.seed}")
    print(f"  {len(X)} pasangan non-nol")

    for dim in a.dimensi:
        print(f"\nMelatih GloVe {a.korpus} {dim}d ...")
        t0 = time.time()
        vek, riw = latih(baris, kolom, X, len(kata), dim, a.epoch, a.seed)
        with open(OUT / f"glove_{a.korpus}_{dim}d.txt", "w", encoding="utf-8") as f:
            for w, v in zip(kata, vek):
                f.write(w + " " + " ".join(f"{x:.5f}" for x in v) + "\n")
        L += ["", f"GloVe {dim}d: loss {riw[0]:.4f} -> {riw[-1]:.4f} | {(time.time() - t0) / 60:.1f} menit",
              "Kata terdekat (cek apakah similarity masuk akal):"]
        for w, dekat in kata_terdekat(vek, kata, idx).items():
            L.append(f"  {w:<8} -> {', '.join(dekat)}")

    teks = "\n".join(L)
    (OUT / f"ringkasan_glove_{a.korpus}.txt").write_text(teks, encoding="utf-8")
    print("\n" + teks)
    print(f"\nTersimpan di {OUT}/. Kirim ringkasan_glove_{a.korpus}.txt ke Claude.")


if __name__ == "__main__":
    main()
