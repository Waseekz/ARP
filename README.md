# Telehealth-Robust Multimodal Emotion Recognition (MER)

**MSc Applied Research Project (LDS7007M)**  
*Enhancing Multimodal Emotion Recognition through Fusion of Facial and Vocal Cues for Distance Therapy Applications*

## Research Overview
This project designs, implements, and evaluates a bimodal (facial + vocal) emotion recognition framework specifically tested under **simulated telehealth signal degradation** (low resolution, poor lighting, JPEG compression, frame freeze, background noise, narrow-band codec, audio packet loss, and missing modalities) and framed as **non-diagnostic clinician decision support**.

### Core Comparisons
1. **Unimodal Baselines:** Facial-only (`ResNet-50` / `EfficientNet-B0` pretrained on FER2013) & Vocal-only (`eGeMAPS/MFCC` baseline + `wav2vec 2.0 / HuBERT`).
2. **Fusion Strategies (shared encoders, splits, seeds):**
   - `EarlyFusion`: Concatenated embeddings + MLP
   - `LateFusion`: Independent modality heads + learned probability weighting
   - `CrossModalAttentionFusion (MulT-Gate)`: Directional cross-modal attention + explicit modality attention gate `(w_face, w_voice)` trained on clean data
   - `QualityAwareAttentionFusion (QA-MulT)`: Cross-modal attention conditioned on observable telehealth signal-quality cues (face-detection confidence, brightness/sharpness, audio SNR) + modality-dropout regularization

## Repository Layout
```text
configs/        YAML experiment & environment path configurations
data/           Dataset storage (gitignored; see data/README.md)
src/
  utils/        Deterministic seeding, config resolution, logging
  data/         IEMOCAP (5-fold LOSO), FER2013, CMU-MOSEI & CMU-MOSI loaders
  degradation/  8 telehealth physical degradations + Signal Quality Monitor
  models/       Facial/Vocal encoders & interchangeable FusionModel variants
  evaluation/   WA, UA, Macro-F1, McNemar, Wilcoxon, Bootstrap CI, Fairness
scripts/        CLI runners for dataset auditing, downloading, training, eval
tests/          Unit & leakage-integrity verification tests (TC01-TC10)
notebooks/      Google Colab GPU execution notebooks synced with src/
results/        Logged CSV metrics, confusion matrices, degradation plots
```

## Quick Start (Local Windows or Google Colab)
1. Configure dataset locations in `configs/paths.yaml`.
2. Run unit tests (verifies label mapping & strict zero speaker overlap in LOSO folds):
   ```bash
   python -m unittest discover -s tests -v
   ```
3. Audit available datasets:
   ```bash
   python scripts/audit_datasets.py
   ```
