# Telehealth-Robust Multimodal Emotion Recognition (MER)

**MSc Applied Research Project (LDS7007M)**  
*Enhancing Multimodal Emotion Recognition through Fusion of Facial and Vocal Cues for Distance Therapy Applications*

## Research Overview
This project designs, implements, and evaluates a bimodal (facial + vocal) emotion recognition framework specifically tested under **simulated telehealth signal degradation** (low resolution, poor lighting, JPEG compression, frame freeze, background noise, narrow-band codec, audio packet loss, and missing modalities) and framed as **non-diagnostic clinician decision support**.

### Core Comparisons
1. **Unimodal Baselines:** Facial-only (`ResNet-50` / `EfficientNet-B0` pretrained on FER2013) & Vocal-only (`eGeMAPS/MFCC` baseline + `wav2vec 2.0 / HuBERT`).
2. **Fusion Strategies (shared encoders, splits, seeds):**
   - `EarlyFusion`: voice layer mix + pooled face embedding (+ face-seen flag) joined, one MLP
   - Late fusion: voice-only and face-only models, class probabilities averaged with a voice weight tuned on validation speakers
   - `MulT`: directional cross-modal attention (audio tokens <-> face frames, Tsai et al. 2019), trained on clean data
   - *Planned after the review:* quality-aware cross-modal attention conditioned on observable telehealth signal-quality cues (face-detection confidence, brightness/sharpness, audio SNR) + modality-dropout regularization

## Repository Layout
```text
configs/        YAML experiment & environment path configurations
data/           Dataset storage (gitignored; see data/README.md)
docs/           EXPERIMENT_LOG.md: dated record of every run, its settings and results
src/
  utils/        Seeding, config resolution, run logging (run_log.txt + config.json)
  data/         IEMOCAP (5-fold LOSO), FER2013, CMU-MOSEI & CMU-MOSI loaders
  features/     Voice (wav2vec 2.0, eGeMAPS) and face (crops, quality cues) features
  models/       Voice head, FER2013 ResNet-50 face encoder, fusion models (early, MulT)
  training/     Leave-one-session-out fold trainers (pooled baselines, fusion)
  degradation/  Telehealth degradations: audio.py, video.py, protocol.py (levels from config)
  evaluation/   WA, UA, macro-F1, run summaries (statistical tests to come)
scripts/        One runnable script per pipeline step (see below)
notebooks/      01_results_overview.ipynb: every result so far in one place (aggregates only)
tests/          Unit and leakage-integrity tests
results/        One folder per step: run_log.txt, config.json, training_history.csv,
                metrics (summary.json / fold_metrics.csv / test_metrics.json)
```

## Pipeline (run in this order)
| Step | Command | Results folder |
|---|---|---|
| 1. Check datasets | `python scripts/audit_datasets.py` | `data/processed/dataset_audit_report.json` |
| 2. Voice features | `python scripts/extract_audio_features.py` | `data/processed/features/` |
| 3. Voice-only baselines | `python scripts/train_unimodal_baseline.py --features wav2vec2 egemaps` | `results/voice_baseline/` |
| 4. Face encoder on FER2013 | `python scripts/train_face_encoder.py` | `results/face_encoder/` |
| 5. IEMOCAP face crops | `python scripts/extract_face_crops.py` | `results/face_extraction/` |
| 6. Face embeddings | `python scripts/embed_faces.py` | `results/face_embedding/` |
| 7. Face-only baseline | `python scripts/train_unimodal_baseline.py --features face_resnet50 face_ferprobs` | `results/face_baseline/` |
| 8. Figures | `python scripts/plot_results.py` | `results/figures/` |
| 9. Degradation levels: measurements and examples | `python scripts/make_degradation_examples.py` | `results/degradation_examples/` |
| 10. Cache camera panels for degraded video tests | `python scripts/cache_speaker_panels.py` | `results/panel_cache/` |
| 11. Damaged test inputs, every condition (~2 h) | `python scripts/extract_degraded_features.py --modality audio` and `--modality video` | `results/degraded_features/` |
| 12. How much each condition changes the inputs | `python scripts/summarise_degraded_features.py` | `results/degraded_features/feature_change_vs_clean.csv` |
| 13. Face + voice fusion on clean data: voice, face, late, early, MulT (~17 min) | `python scripts/train_fusion.py --models late early mult` | `results/fusion/` |
| 14. Test every saved model on every degradation (~8 min) | `python scripts/evaluate_degraded.py` | `results/degraded_eval/` |
| 15. Results overview notebook (reads results/ only; seconds) | `python scripts/build_results_notebook.py` | `notebooks/01_results_overview.ipynb` |

### Results so far (IEMOCAP 4-class, 5-fold leave-one-session-out, 3 seeds)
Validation for early stopping uses two held-out training speakers (one female, one male), so
validation, like the test, contains only unseen people (see docs/EXPERIMENT_LOG.md, 2026-12-08).

| Model | UA | WA | Macro-F1 |
|---|---|---|---|
| Voice: wav2vec 2.0 (frozen) | 66.6 | 65.6 | 65.7 |
| Voice: eGeMAPS | 57.2 | 53.7 | 53.1 |
| Face: ResNet-50 fine-tuned on FER2013 | 46.5 | 48.6 | 46.0 |
| Late fusion (weighted average of voice and face) | 67.9 | 67.3 | 67.3 |
| Early fusion (joined features, one MLP) | 66.1 | 65.7 | 65.3 |
| **MulT (cross-modal transformer)** | **69.9** | **68.9** | **68.7** |

Under telehealth degradations (clean-trained models, one modality damaged; mean UA, details in `docs/EXPERIMENT_LOG.md` and `results/degraded_eval/`):

| Model | Clean | Damaged audio (9 levels) | Damaged video (12 levels) | Voice missing | Face missing |
|---|---|---|---|---|---|
| Voice only | 66.6 | 52.8 | 66.6 | 24.6 | 66.6 |
| Face only | 46.5 | 46.5 | 37.7 | 46.5 | 25.0 |
| Late fusion | 67.9 | 55.8 | 66.0 | 27.3 | 66.6 |
| Early fusion | 66.1 | 57.8 | 59.0 | 34.7 | 61.2 |
| MulT | 69.9 | 60.3 | 64.4 | 34.6 | 58.4 |

Face encoder on FER2013 PrivateTest: 73.0% accuracy (71.0% on the de-duplicated subset).

Use the project environment: `.venv\Scripts\python.exe`. What each run found is written
up in [docs/EXPERIMENT_LOG.md](docs/EXPERIMENT_LOG.md).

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
