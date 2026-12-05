# Dataset Storage & Acquisition Guide

> **Ethics & Licensing Notice:** Never commit raw datasets—especially **IEMOCAP**—to GitHub or public storage. `data/raw/` and `data/processed/` are ignored in `.gitignore`.

## 1. IEMOCAP (Licensed — USC SAIL)
- **Expected folder:** `data/raw/IEMOCAP_full_release/`
- **Expected structure:**
  ```text
  IEMOCAP_full_release/
    Session1/
      dialog/
        avi/DivX/            (*.avi whole-dialog video with both actors)
        EmoEvaluation/       (*.txt utterance labels & timings)
        wav/                 (*.wav whole-dialog stereo audio)
      sentences/
        wav/                 (per-utterance 16kHz mono .wav files)
    Session2/ ... Session5/
  ```
- **Access:** Obtained directly from USC SAIL under signed research license.

## 2. FER2013 (Public — Facial Encoder Pretraining)
- **Expected folder:** `data/raw/fer2013/`
- **Supported layouts:** Either `fer2013.csv` (ICML 2013 CSV with `emotion,pixels,Usage`) OR image folder format (`train/`, `test/` from Kaggle `msambare/fer2013`).
- **Download helper:** `python scripts/download_public_datasets.py --dataset fer2013` (via Hugging Face mirror or Kaggle).

## 3. CMU-MOSEI & CMU-MOSI (Public — Large-Scale Fusion & Cross-Dataset Sentiment Check)
- **Expected folders:** `data/raw/cmu_mosei/` and `data/raw/cmu_mosi/`
- **Format:** Pre-extracted aligned computational sequences (`.csd` HDF5 files: `COVAREP`, `VisualFacet42`/`OpenFace2`, `Labels`) OR aligned `.pkl` bundles from MMSA.
- **Download helper:** `python scripts/download_public_datasets.py --dataset cmu_mosei`
