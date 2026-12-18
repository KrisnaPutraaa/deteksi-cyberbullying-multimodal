/* Image branch: PIL-style resize (BILINEAR, same as Image.resize in Python) -> VGG16 preprocess_input (caffe)
 * -> VGG16 ImageNet without top, avg pooling (512 features). Requires TensorFlow.js (tf). */
(function (root) {
  "use strict";
  const PB = 22; // Pillow PRECISION_BITS for 8-bit images

  function koefisien(inSize, outSize) {
    const scale = inSize / outSize, fs = Math.max(scale, 1), support = fs, ss = 1 / fs;
    const ksize = Math.ceil(support) * 2 + 1;
    const bounds = new Int32Array(outSize * 2), kk = new Int32Array(outSize * ksize);
    const tmp = new Float64Array(ksize);
    for (let xx = 0; xx < outSize; xx++) {
      const center = (xx + 0.5) * scale;
      let xmin = Math.trunc(center - support + 0.5); if (xmin < 0) xmin = 0;
      let xmax = Math.trunc(center + support + 0.5); if (xmax > inSize) xmax = inSize;
      xmax -= xmin;
      let ww = 0;
      for (let x = 0; x < xmax; x++) {
        let t = (x + xmin - center + 0.5) * ss; if (t < 0) t = -t;
        const w = t < 1 ? 1 - t : 0; tmp[x] = w; ww += w;
      }
      for (let x = 0; x < xmax; x++) {
        const k = ww !== 0 ? tmp[x] / ww : tmp[x];
        kk[xx * ksize + x] = k < 0 ? Math.trunc(-0.5 + k * (1 << PB)) : Math.trunc(0.5 + k * (1 << PB));
      }
      bounds[xx * 2] = xmin; bounds[xx * 2 + 1] = xmax;
    }
    return { ksize, bounds, kk };
  }
  const clip8 = v => (v <= 0 ? 0 : v >= 255 * 2 ** PB + 2 ** PB ? 255 : Math.floor(v / 2 ** PB));

  // rgb: Uint8Array w*h*3. Returns: Uint8Array 224*224*3 (horizontal first, then vertical — like Pillow)
  function resizePIL(rgb, w, h, W = 224, H = 224) {
    let src = rgb, sw = w;
    if (W !== w) {
      const { ksize, bounds, kk } = koefisien(w, W);
      const out = new Uint8Array(W * h * 3);
      for (let y = 0; y < h; y++)
        for (let xx = 0; xx < W; xx++) {
          const x0 = bounds[xx * 2], n = bounds[xx * 2 + 1];
          for (let c = 0; c < 3; c++) {
            let s = 2 ** (PB - 1);
            for (let x = 0; x < n; x++) s += src[(y * sw + x + x0) * 3 + c] * kk[xx * ksize + x];
            out[(y * W + xx) * 3 + c] = clip8(s);
          }
        }
      src = out; sw = W;
    }
    if (H !== h) {
      const { ksize, bounds, kk } = koefisien(h, H);
      const out = new Uint8Array(sw * H * 3);
      for (let yy = 0; yy < H; yy++) {
        const y0 = bounds[yy * 2], n = bounds[yy * 2 + 1];
        for (let x = 0; x < sw; x++)
          for (let c = 0; c < 3; c++) {
            let s = 2 ** (PB - 1);
            for (let y = 0; y < n; y++) s += src[((y + y0) * sw + x) * 3 + c] * kk[yy * ksize + y];
            out[(yy * sw + x) * 3 + c] = clip8(s);
          }
      }
      src = out;
    }
    return src;
  }

  // RGB uint8 224x224 -> Float32 BGR minus the ImageNet mean (keras preprocess_input, caffe mode)
  function preprocessCaffe(rgb) {
    const out = new Float32Array(224 * 224 * 3), mean = [103.939, 116.779, 123.68];
    for (let i = 0; i < 224 * 224; i++) {
      out[i * 3] = rgb[i * 3 + 2] - mean[0];
      out[i * 3 + 1] = rgb[i * 3 + 1] - mean[1];
      out[i * 3 + 2] = rgb[i * 3] - mean[2];
    }
    return out;
  }

  const BLOK = [[64, 2], [128, 2], [256, 3], [512, 3], [512, 3]];

  // buf: ArrayBuffer of VGG16 weights (float32, ordered block1_conv1 kernel, bias, ...), manifest: list of {name, shape, offset}
  function bangunVGG(tf, buf, manifest) {
    const m = tf.sequential();
    let first = true;
    BLOK.forEach(([f, n], b) => {
      for (let i = 0; i < n; i++) {
        m.add(tf.layers.conv2d({ filters: f, kernelSize: 3, padding: "same", activation: "relu",
          name: `block${b + 1}_conv${i + 1}`, ...(first ? { inputShape: [224, 224, 3] } : {}) }));
        first = false;
      }
      m.add(tf.layers.maxPooling2d({ poolSize: 2, strides: 2, name: `block${b + 1}_pool` }));
    });
    m.add(tf.layers.globalAveragePooling2d({ name: "gap" }));
    const ws = manifest.map(e => tf.tensor(new Float32Array(buf, e.offset, e.shape.reduce((a, c) => a * c, 1)), e.shape));
    m.setWeights(ws);
    ws.forEach(t => t.dispose());
    return m;
  }

  function fitur(tf, model, rgb224) {
    return tf.tidy(() => model.predict(tf.tensor(preprocessCaffe(rgb224), [1, 224, 224, 3])).dataSync().slice());
  }

  const api = { resizePIL, preprocessCaffe, bangunVGG, fitur };
  root.GambarCB = api;
  if (typeof module !== "undefined") module.exports = api;
})(typeof window !== "undefined" ? window : globalThis);
