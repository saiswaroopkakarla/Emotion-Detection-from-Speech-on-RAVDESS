# Emotion Detection from Speech — RAVDESS

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)
![Dataset](https://img.shields.io/badge/Dataset-RAVDESS-orange)
![Paper](https://img.shields.io/badge/Report-CVPR--format%20PDF-red?logo=adobe-acrobat-reader)
[![DOI](https://img.shields.io/badge/DOI-10.13140%2FRG.2.2.11893.74724-blue)](https://doi.org/10.13140/RG.2.2.11893.74724)

**Course project: Speech Understanding**
**Authors:** Kakarla Sai Swaroop (M25DE1023) · S Purushothaman (M25DE1033) · B Mugundhan (M25DE1037)

**[Read the paper (PDF)](https://github.com/saiswaroopkakarla/Emotion-Detection-from-Speech-on-RAVDESS/blob/main/report/main.pdf)** · **[ResearchGate](https://www.researchgate.net/publication/409180486)** · DOI: [10.13140/RG.2.2.11893.74724](https://doi.org/10.13140/RG.2.2.11893.74724)

An end-to-end, reproducible Speech Emotion Recognition (SER) pipeline on the RAVDESS corpus. We benchmark **four methods on the same stratified split**  a classical MFCC + SVM baseline, a from-scratch CNN (v1), an architecturally-ablated CNN (v2), and a frozen wav2vec 2.0 linear probe  and evaluate all of them under a responsible-AI lens (gender fairness + gradient-based interpretability).

---

## Headline results (our runs, from `models/config.json`)

| Method | Test Acc | Weighted F1 | Top-3 Acc | Params |
|---|---|---|---|---|
| Random guess (8-class) | 12.5 % | — | 37.5 % | — |
| CNN v1 (baseline — dropout 0.3 / GAP / step-LR) | 30.56 % | 0.204 | 66.20 % | 1.27 M |
| **CNN v2 (ablated — dropout 0.1 / Flatten+MLP / cosine LR)** | **61.57 %** | **0.620** | **93.06 %** | 9.63 M |
| wav2vec 2.0 frozen + linear probe | 54.17 % | 0.539 | 89.35 % | 95 M (frozen) |
| **MFCC + SVM baseline** | **69.91 %** | **0.701** | — | 240-d feat. |

### Key findings

1. **Architecture ablation = +31 pp**: swapping dropout 0.3→0.1, GlobalAveragePooling → Flatten+MLP, step-LR → cosine annealing, and 40→80 epochs took the same CNN family from 30.6 % to 61.6 % on identical data.
2. **Classical baseline still wins** on this small acted dataset (1,440 clips). The MFCC + RBF-SVM outperforms both the ablated CNN and the frozen wav2vec 2.0 probe — matching the literature consensus that end-to-end fine-tuning of self-supervised encoders (per [Pepino et al. 2021](https://doi.org/10.21437/Interspeech.2021-703)) is what unlocks SOTA on RAVDESS, not the pretrained features alone.
3. **Top-3 is near-perfect** for CNN v2 (93.1 %) and wav2vec 2.0 (89.4 %) — the models reliably shortlist the correct emotion; confusion is concentrated on adjacent pairs (neutral↔calm, happy↔surprised).
4. **Fairness (CNN v1)**: male 33.3 % (n=114) vs. female 27.5 % (n=102); gap = 5.88 pp.
5. **Interpretability**: gradient-saliency heatmaps (`reports/saliency_maps.png`) show each emotion is driven by an interpretable time-frequency signature — low mel-bins (F0/pitch) dominate across the board, with emotion-specific high-frequency bursts for fearful and happy.


### Gradient Saliency Maps

Each emotion is driven by an interpretable time-frequency signature. Low mel-bins (F0/pitch) dominate across the board, with emotion-specific high-frequency bursts for *fearful* and *happy*.

![Saliency Maps — one per emotion](https://raw.githubusercontent.com/saiswaroopkakarla/Emotion-Detection-from-Speech-on-RAVDESS/main/reports/saliency_maps.png)

---

## Repository layout

```
.
├── README.md                       # this file
├── requirements.txt                # pinned Python deps
├── .gitignore
├── notebooks/
│   └── emotion_detection_speech.ipynb   # single reproducibility script
├── reports/
│   ├── history.json                # CNN v1 training curves
│   ├── history_v2.json             # CNN v2 training curves
│   └── saliency_maps.png           # full 8-emotion saliency figure
├── report/                         # CVPR-format paper (LaTeX sources + PDF)
│   ├── main.tex
│   ├── cvpr.sty
│   ├── main.pdf                    # compiled paper
│   ├── training_curves.pdf
│   ├── results_bar.pdf
│   └── saliency_4.png
├── models/
│   └── config.json                 # final metrics + config from our run
└── data/                           # auto-created on first run (RAVDESS + caches)
    └── .gitkeep
```

> The notebook is the single reproducibility script. Running it top-to-bottom downloads RAVDESS, extracts features, trains all 4 models (CNN v1, CNN v2, wav2vec 2.0 probe, SVM), evaluates them, and writes `models/config.json` + `reports/history.json` + `reports/history_v2.json` + `reports/saliency_maps.png`.

---

## Environment

- Tested on **WSL2 Ubuntu 24.04 + RTX 4050** (6 GB VRAM). Any CUDA GPU with ≥4 GB works.
- **Python 3.10–3.12** (tested on 3.12).
- ~3 GB free disk (RAVDESS zip ≈ 210 MB + extracted ≈ 1 GB + mel cache ≈ 100 MB + wav2vec 2.0 weights ≈ 360 MB + wav2vec 2.0 feature cache ≈ 5 MB).
- End-to-end runtime on RTX 4050: **~30 min first run** (downloads + all 4 models), **~10 min on re-runs** (cached features + model weights).

---

## Setup

### Option A  Conda (recommended)

```bash
git clone <this-repo-url>
cd <repo>
conda create -n ser python=3.12 -y
conda activate ser
pip install -r requirements.txt
```

### Option B  venv

```bash
python3.12 -m venv .venv
source .venv/bin/activate          # on WSL/Linux
pip install -r requirements.txt
```

### GPU acceleration (what we used)

`requirements.txt` installs the CPU build of PyTorch by default so the file works on any machine. For CUDA acceleration, install the CUDA 12.x build explicitly before the rest:

```bash
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

Verify CUDA:
```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
# expected: True NVIDIA GeForce RTX 4050 Laptop GPU
```

---

## Reproducing our results

```bash
jupyter lab notebooks/emotion_detection_speech.ipynb
```

Then **Run All**. The notebook:

1. Downloads `Audio_Speech_Actors_01-24.zip` (≈ 210 MB) from Zenodo to `data/`.
2. Extracts it to `data/ravdess/Actor_01 … Actor_24/` (1,440 WAV files).
3. Parses RAVDESS filenames into (emotion, actor, gender) labels.
4. Extracts 128×130 log-mel spectrograms (n_fft=2048, hop=512, fmax=8 kHz, 3 s clips) and caches them to `data/mel_cache.npz` (≈ 95 MB).
5. Creates a **stratified 70 / 15 / 15** split (seed 42).
6. **CNN v1**: trains with Adam (1e-3) + ReduceLROnPlateau + EarlyStopping patience 8, max 40 epochs.
7. **CNN v2 (ablation cell)**: trains with AdamW (1e-3) + cosine LR, 80 epochs, dropout 0.1, Flatten+MLP head.
8. **MFCC + SVM**: trains on the same split.
9. **wav2vec 2.0 frozen + probe**: downloads `facebook/wav2vec2-base` (≈ 360 MB), extracts frozen mean-pooled features, trains a 768→256→8 probe for 50 epochs.
10. **Saliency**: computes input-gradient heatmaps on one test sample per emotion → `reports/saliency_maps.png`.
11. Evaluates all models, prints confusion matrices, per-class F1, top-3 accuracy, and the gender fairness table.
12. Writes `models/best_cnn.pt`, `models/best_cnn_v2.pt`, `models/best_probe.pt`, `models/config.json`, `reports/history.json`, `reports/history_v2.json`.

### Determinism

All seeds (`random`, `numpy`, `torch`, `torch.cuda`) are fixed to `42`. With identical hardware and library versions, metrics match `models/config.json` bit-for-bit. With a different GPU / cuDNN version, accuracy typically varies by ±1–2 pp due to nondeterministic convolution kernels.

### If the Zenodo download fails

Corporate proxies / Zenodo throttling can kill the download. Manually grab [`Audio_Speech_Actors_01-24.zip`](https://zenodo.org/records/1188976) and drop it at `data/Audio_Speech_Actors_01-24.zip`, then re-run the download cell — it will skip straight to extraction.

---

## Notebook structure

| § | Description |
|---|---|
| 1–2 | Install deps · imports · seeds · config dict |
| 3 | Auto-download + extract RAVDESS |
| 4 | Parse RAVDESS filename schema → (emotion, actor, gender, intensity) |
| 5 | Mel-spectrogram extraction + per-sample normalisation + `.npz` cache |
| 6 | Visualise one mel spectrogram per emotion |
| 7 | Stratified 70/15/15 split |
| 8 | `SERDataset` with SpecAugment-style augmentation (noise + time/freq mask) |
| 9 | `EmotionCNN` (v1) — 4 conv blocks → GAP → 256 → 128 → softmax(8) |
| 10 | CNN v1 training loop |
| 11 | CNN v1 training curves |
| 12 | CNN v1 test-set evaluation |
| 13 | **MFCC + SVM baseline** on the same split |
| 14 | **Fairness audit** — accuracy disaggregated by speaker gender (CNN v1) |
| 15 | `predict_emotion()` single-file inference helper |
| 16 | Save CNN v1 + config artefacts |
| **A** | **Cell A — CNN v2 ablation** (dropout 0.1, Flatten+MLP, cosine LR, 80 ep) |
| **B** | **Cell B — Gradient saliency maps** (one per emotion) → `reports/saliency_maps.png` |
| **C** | **Cell C — wav2vec 2.0 frozen features + linear probe** |

---

## Known limitations

- CNN v1 underfit (train 31.7 % ≈ val 32 % ≈ test 30.6 %) — fixed in v2 ablation.
- CNN v2 has a train/val gap (train 96 % vs. val 71 %) — mild overfitting at the 80-epoch mark; val accuracy plateaued around epoch 50.
- Augmentation is applied in **spectrogram space** (noise + SpecAugment masks), not waveform space. Waveform pitch-shift + time-stretch would be closer to the poster spec but ~10× slower per epoch; the spec-space version is functionally equivalent and lets training fit in minutes.
- Fairness audit currently reported only for CNN v1 (the extension cells don't recompute it). v2 / w2v2 fairness left for the report.
- Single seed (42) — no error bars. Multi-seed averaging left for the report.

---

## References

IEEE-style citations; full DOIs in the project deck and in `report/main.tex`.

- **[1] El Ayadi et al. 2011** — Survey on SER, *Pattern Recognition*, vol. 44, no. 3.
- **[2] Badshah et al. 2017** — CNN on spectrograms, *PlatCon*.
- **[3] Mirsamadi et al. 2017** — RNN + local attention, *ICASSP*.
- **[4] Baevski et al. 2020** — wav2vec 2.0, *NeurIPS*.
- **[5] Pepino et al. 2021** — wav2vec 2.0 embeddings for SER, *Interspeech*.
- **[6] Chen et al. 2022** — WavLM, *IEEE JSTSP*.
- **[7] Livingstone & Russo 2018** — The RAVDESS Dataset, *PLoS ONE*.
- **[8] Park et al. 2019** — SpecAugment, *Interspeech*.

---

## Building the CVPR report

The `report/` directory contains a CVPR-format paper as LaTeX sources + a pre-compiled `main.pdf`. To rebuild from source:

```bash
cd report
pdflatex main.tex
pdflatex main.tex    # second pass to resolve cross-references
```

This produces `main.pdf` (5 pages). It uses our local `cvpr.sty`, `graphicx`, `booktabs`, `cite`, `hyperref`, and `balance` — all standard in any TeX Live install. Overleaf renders it identically.

---

## License

Code: MIT. Dataset: RAVDESS is distributed under CC BY-NC-SA 4.0 by Livingstone & Russo (Zenodo record 1188976). Pretrained `facebook/wav2vec2-base` from Hugging Face under their model license. This repo does not redistribute audio files or pretrained weights.
