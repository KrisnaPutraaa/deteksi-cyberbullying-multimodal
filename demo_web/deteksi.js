/* Multimodal cyberbullying detection — in-browser inference.
 * Port of praproses_v2.py + the rK3 model (Hybrid CNN-BiLSTM + weighted GloVe expansion) + VGG16 late fusion.
 * Model weights are exported from model_teks.keras / model_gambar.keras (fold 0, seed 42). */
(function (root) {
  "use strict";

  function unescapeHtml(s) {
    const named = { amp: "&", lt: "<", gt: ">", quot: '"', apos: "'", nbsp: " " };
    return s.replace(/&(#x[0-9a-fA-F]+|#[0-9]+|[a-zA-Z]+);/g, (m, e) => {
      if (e[0] === "#") {
        const cp = e[1] === "x" || e[1] === "X" ? parseInt(e.slice(2), 16) : parseInt(e.slice(1), 10);
        try { return String.fromCodePoint(cp); } catch (_) { return m; }
      }
      return Object.prototype.hasOwnProperty.call(named, e) ? named[e] : m;
    });
  }

  const POLA_SAMPAH = /^(?:[wk]{3,}|(?:ha|he|hi|hu){2,}h?|[\p{L}\p{N}_]+com)$/u;

  class Detektor {
    constructor(cfg, buf, Stemmer) {
      this.cfg = cfg;
      this.kamus = new Map(Object.entries(cfg.kamus));
      this.stop = new Set(cfg.stop);
      this.koreksi = new Map(Object.entries(cfg.koreksi_stem));
      this.stemmer = new Stemmer();
      this.cacheStem = new Map();
      this.vc = new Map(Object.entries(cfg.vocab_c));
      this.vb = new Map(Object.entries(cfg.vocab_b));
      this.kata_c = [];
      for (const [k, i] of this.vc) this.kata_c[i] = k;
      this.w = {};
      for (const [k, m] of Object.entries(cfg.manifest)) {
        const n = m.shape.reduce((a, b) => a * b, 1);
        const T = m.dtype === "int32" ? Int32Array : Float32Array;
        this.w[k] = new T(buf, m.offset, n);
        this.w[k].shape = m.shape;
      }
      this.Fc = this.w.idf_c.length;
      this.Fb = this.w.idf_b.length;
      this.wTeks = cfg.info.w_teks;
      this.ambang = cfg.info.ambang;
    }

    // ---------------- preprocessing (same as praproses_v2)
    bersihkan(teks) {
      let t = unescapeHtml(String(teks));
      t = t.replace(/https?:\/\/\S+|www\.\S+/g, " ");
      t = t.replace(/@[\p{L}\p{N}_]+/gu, " ");
      t = t.replace(/#([\p{L}\p{N}_]+)/gu, " $1 ");
      t = t.toLowerCase();
      t = t.replace(/[^a-z\s]/g, " ");
      t = t.replace(/(.)\1{2,}/gs, "$1");
      return t.split(/\s+/).filter(Boolean).map(w => (this.kamus.has(w) ? this.kamus.get(w) : w)).join(" ");
    }
    stem(w) {
      if (this.koreksi.has(w)) return this.koreksi.get(w);
      let s = this.cacheStem.get(w);
      if (s === undefined) { s = this.stemmer.stem(w); this.cacheStem.set(w, s); }
      return s;
    }
    stopwordStem(teks) {
      const out = [];
      for (let w of teks.split(/\s+/).filter(Boolean)) {
        if (this.stop.has(w) || POLA_SAMPAH.test(w)) continue;
        if (w.length > 3) w = this.stem(w);
        if (w && !this.stop.has(w)) out.push(w);
      }
      return out.join(" ");
    }
    praproses(teks) { return this.stopwordStem(this.bersihkan(teks)); }

    // ---------------- TF-IDF (sklearn: raw counts x idf, then L2 normalization)
    tfidf(teks, vocab, ngram, idf) {
      const tok = teks.match(/\b[a-z]+\b/g) || [];
      const x = new Float32Array(idf.length);
      const [lo, hi] = ngram;
      for (let n = lo; n <= hi; n++)
        for (let i = 0; i + n <= tok.length; i++) {
          const g = tok.slice(i, i + n).join(" ");
          if (vocab.has(g)) x[vocab.get(g)] += 1;
        }
      let s = 0;
      for (let j = 0; j < x.length; j++) { if (x[j]) { x[j] *= idf[j]; s += x[j] * x[j]; } }
      if (s > 0) { s = Math.sqrt(s); for (let j = 0; j < x.length; j++) if (x[j]) x[j] /= s; }
      return x;
    }

    // ---------------- weighted GloVe expansion (CNN branch)
    ekspansi(x0) {
      const { eks_idx: idx, eks_top: top, eks_W: W } = this.w;
      const K = top.shape[1], J = idx.length;
      const x = Float32Array.from(x0);
      const cur = new Float32Array(J);
      for (let j = 0; j < J; j++) cur[j] = x0[idx[j]];
      const diisi = [];
      for (let r = 0; r < K; r++)
        for (let j = 0; j < J; j++) {
          const src = x0[top[j * K + r]];
          if (cur[j] === 0 && src > 0) {
            diisi.push([this.kata_c[idx[j]], this.kata_c[top[j * K + r]], W[j * K + r]]);
            cur[j] = Math.fround(src * W[j * K + r]);
          }
        }
      for (let j = 0; j < J; j++) x[idx[j]] = cur[j];
      return { x, diisi };
    }

    // ---------------- text model: Conv1D(64,5,same,relu)->MaxPool5->Flatten || BiLSTM(64)->LeakyReLU->GMP -> Dense32 relu -> sigmoid
    modelTeks(xc, xb) {
      const w = this.w, F = this.Fc, NF = 64, P = Math.floor(F / 5);
      const flat = new Float32Array(P * NF + 128);
      const cw = w.conv_w, cb = w.conv_b; // cw: [5][64]
      const kol = new Float32Array(NF);
      for (let p = 0; p < P; p++) {
        kol.fill(-Infinity);
        for (let t = p * 5; t < p * 5 + 5; t++) {
          for (let f = 0; f < NF; f++) {
            let s = cb[f];
            for (let k = 0; k < 5; k++) { const ti = t + k - 2; if (ti >= 0 && ti < F) s += xc[ti] * cw[k * NF + f]; }
            const v = s > 0 ? s : 0;
            if (v > kol[f]) kol[f] = v;
          }
        }
        for (let f = 0; f < NF; f++) flat[p * NF + f] = kol[f];
      }
      // BiLSTM over 1 time step (h0 = c0 = 0)
      const nz = [];
      for (let j = 0; j < xb.length; j++) if (xb[j]) nz.push(j);
      const sig = v => 1 / (1 + Math.exp(-v));
      const lstm = (K, B, o) => {
        const z = Float32Array.from(B);
        for (const j of nz) for (let u = 0; u < 256; u++) z[u] += xb[j] * K[j * 256 + u];
        for (let u = 0; u < 64; u++) {
          const i = sig(z[u]), c = i * Math.tanh(z[128 + u]), og = sig(z[192 + u]);
          const h = og * Math.tanh(c);
          flat[P * NF + o + u] = h > 0 ? h : 0.001 * h; // LeakyReLU 0.001; GlobalMaxPool over 1 step = identity
        }
      };
      lstm(w.lf_k, w.lf_b, 0);
      lstm(w.lb_k, w.lb_b, 64);
      const h = Float32Array.from(w.d0_b);
      for (let i = 0; i < flat.length; i++) { const v = flat[i]; if (v) for (let u = 0; u < 32; u++) h[u] += v * w.d0_w[i * 32 + u]; }
      let s = w.d1_b[0];
      for (let u = 0; u < 32; u++) s += (h[u] > 0 ? h[u] : 0) * w.d1_w[u];
      return sig(s);
    }

    pTeks(teksMentah) {
      const bersih = this.praproses(teksMentah);
      if (!bersih) return { p: null, bersih, diisi: [], dikenal: 0 };
      const xc0 = this.tfidf(bersih, this.vc, this.cfg.ngram_c, this.w.idf_c);
      const xb = this.tfidf(bersih, this.vb, this.cfg.ngram_b, this.w.idf_b);
      let dikenal = 0;
      for (const v of xc0) if (v > 0) dikenal++;
      const { x, diisi } = this.ekspansi(xc0);
      diisi.sort((a, b) => b[2] - a[2]);
      return { p: this.modelTeks(x, xb), bersih, diisi, dikenal };
    }

    // VGG16 GAP features (512) -> standardization -> Dense128 relu -> sigmoid
    pGambarDariFitur(f) {
      const w = this.w, h = Float32Array.from(w.g0_b);
      for (let i = 0; i < 512; i++) {
        const v = (f[i] - w.mu[i]) / w.sd[i];
        for (let u = 0; u < 128; u++) h[u] += v * w.g0_w[i * 128 + u];
      }
      let s = w.g1_b[0];
      for (let u = 0; u < 128; u++) s += (h[u] > 0 ? h[u] : 0) * w.g1_w[u];
      return 1 / (1 + Math.exp(-s));
    }

    gabung(pT, pG) {
      if (pT == null && pG == null) return null;
      if (pG == null) return { p: pT, w: 1 };
      if (pT == null) return { p: pG, w: 0 };
      return { p: this.wTeks * pT + (1 - this.wTeks) * pG, w: this.wTeks };
    }
  }

  root.DeteksiCB = { Detektor };
  if (typeof module !== "undefined") module.exports = { Detektor };
})(typeof window !== "undefined" ? window : globalThis);
