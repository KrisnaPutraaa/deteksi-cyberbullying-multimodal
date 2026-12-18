---
title: Multimodal Cyberbullying Detection
emoji: 🛡️
colorFrom: blue
colorTo: gray
sdk: static
app_file: index.html
pinned: false
short_description: Thesis prototype, text + image cyberbullying detection on X
---

# Multimodal Cyberbullying Detection on Platform X

Undergraduate thesis prototype — Putu Satya Krisnaputra (1301220260), B.Sc. Informatics, Telkom University.
Supervisor: Erwin Budi Setiawan.

- Text: Hybrid CNN-BiLSTM + weighted GloVe Top-20 feature expansion (final rK3 configuration).
- Image: ImageNet VGG16 (frozen) → Dense 128.
- Late fusion: P = w·P_text + (1−w)·P_image, w = 0.6, threshold 0.5.

The model was retrained on fold 0 (seed 42). Fold 0 test accuracy: text 0.8353, image 0.6827, late fusion 0.8404.
All inference runs in the browser (JavaScript + TensorFlow.js). The browser results were checked against the original
Keras model: 807 data texts (maximum probability difference 7e-7), and the VGG16 features are identical to the ones used in the experiments.

Stemming uses [sastrawijs](https://github.com/damzaky/sastrawijs) (MIT) plus a correction table so that its output
matches PySastrawi for every word in the data.

The model works on Indonesian-language text, so the example tweets in the demo are in Indonesian.
