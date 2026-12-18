# Multimodal Cyberbullying Detection on Platform X

Undergraduate thesis code by **Putu Satya Krisnaputra (1301220260)**, B.Sc. Informatics, School of Computing, Telkom University.
Supervisor: Dr. Erwin Budi Setiawan, S.Si., M.T.

**Title:** Multimodal Cyberbullying Detection on Platform X Using VGG16 Features and a Hybrid CNN-BiLSTM with GloVe Feature Expansion
(original Indonesian title: *Deteksi Cyberbullying Multimodal pada Platform X Menggunakan Fitur VGG16 dan Hybrid CNN-BiLSTM dengan Ekspansi Fitur GloVe*)

**Demo (runs in the browser):** https://huggingface.co/spaces/Krizpakez/deteksi-cyberbullying-multimodal

## Summary

- **Data:** 43,656 Indonesian-language posts from Platform X (text + image), labelled cyberbullying / not cyberbullying.
  Split with *stratified group 5-fold*. The winner of each scenario is chosen by **validation Macro-F1**, not by test data.
- **Text:** TF-IDF, then GloVe feature expansion (GloVe trained from scratch on an X corpus, a news corpus, and both combined).
  Weighted expansion method: TF-IDF features with value 0 are filled with the TF-IDF of a similar word × its similarity score.
- **Text models:** CNN, BiLSTM, and Hybrid CNN-BiLSTM.
- **Image:** frozen ImageNet VGG16 (512-dim GAP) → Dense 128.
- **Fusion:** *late fusion* P = w·P_text + (1−w)·P_image, with w chosen on validation data.

## Results (mean test accuracy over 5 folds, final rK3 version)

| Scenario | Content | CNN | BiLSTM / Hybrid |
|---|---|---|---|
| SK1 | Baseline (unigrams, no expansion) | 81.56% | 83.15% |
| SK2 | N-grams (winners: CNN uni-bi, BiLSTM uni-tri) | 81.79% | 83.11% |
| SK3 | GloVe expansion (CNN: X Top-20 weighted; BiLSTM: no expansion) | 82.13% | 83.11% |
| SK4 | Hybrid combining the optimal configurations (winner) | | 83.24% |
| SK5 | Multimodal: Text + VGG16 (*late fusion*) | | **83.62%** (Macro-F1 82.80%, AUC 0.894) |

SK4 → SK5 improves by +0.38 points on 5/5 folds (McNemar p = 4.4×10⁻⁸). Full details are in the `hasil/` (results) folder.

## Repository structure

Folder and file names are kept in Indonesian because the scripts reference them by path.

```
persiapan_data/   data preparation: text preprocessing, GloVe corpus, GloVe training, VGG16 feature extraction
kode/             experiment pipeline (chained: rK3 → rK2 → rK1 → rS → rF/r3 → inti_r3)
notebook/         Google Colab notebooks used to run the experiments
hasil/            results
  SK1_baseline/  SK2_ngram/  SK3_ekspansi_glove/  SK4_hybrid/  SK5_multimodal/
  uji_dan_data_independen/   (significance tests, independent data, OCR re-test)
model_demo/       script + notebook to retrain the final model (fold 0) used in the demo
demo_web/         web demo code (in-browser inference with JavaScript + TensorFlow.js)
```

### Scenarios and commands

All scenarios run from a single pipeline. `rK3_eksperimen.py` reuses the earlier modules without modifying them.

| Scenario | Command | Output |
|---|---|---|
| SK1, SK2 | `python rK2_eksperimen.py s1 s2` (results copied with the rK3 prefix) | `hasil/SK1_baseline`, `hasil/SK2_ngram` |
| SK3 | `python rK3_eksperimen.py s3` | `hasil/SK3_ekspansi_glove` |
| SK4 | `python rK3_eksperimen.py s4` | `hasil/SK4_hybrid` |
| SK5 | `python rK3_eksperimen.py s5` | `hasil/SK5_multimodal` |
| Significance test, independent data | `python rK3_eksperimen.py uji indep` | `hasil/uji_dan_data_independen` |
| Text+OCR re-test | `python rK3_ulang_ocr.py` | `hasil/uji_dan_data_independen` |

## How to run

1. Prepare the data with the scripts in `persiapan_data/`:
   1. `r2_1_siapkan_data.py`
   2. `r2_2_siapkan_korpus.py`
   3. `latih_glove_r2.py`
   4. `r2_3_ekstrak_vgg16.py`
2. Put `data_lengkap.csv`, `fitur_vgg16_gap.npy` and `ocr_v2.csv` in `kode/hasil_r3/`, and the GloVe vectors in `kode/glove/`.
3. Run the commands in the table above, or use the notebooks in `notebook/` (Google Colab GPU).

Environment: Python 3, TensorFlow 2.21 / Keras 3, scikit-learn, pandas, numpy, Sastrawi.

## Data

The dataset and images are **not included** because they contain Platform X users' posts. The `hasil/` folder only contains numeric summaries.
