# Experiment Log

A dated record of what was run, why, with which settings, and what came out.
Every entry points to the files that hold the evidence, so any number here can be traced
back to a log and re-run.

## Where things are

| What | Where | In git? |
|---|---|---|
| Code: datasets, features, models, training | `src/` | yes |
| Runnable steps (one script per step) | `scripts/` | yes |
| Settings (seeds, classes, degradation levels) | `configs/experiment.yaml` | yes |
| Unit tests | `tests/` (`python -m pytest tests`) | yes |
| Per-run console log, timestamped | `results/<step>/run_log.txt` | yes |
| Exact settings, command, git commit, versions, GPU | `results/<step>/config.json` | yes |
| Per-epoch training curves | `results/<step>/training_history.csv` | yes |
| Final metrics | `results/<step>/summary.json`, `fold_metrics.csv`, `test_metrics.json` | yes |
| Superseded baseline runs (random validation, before 2026-12-08) | `results/*_baseline/<feature>__random_val/` | yes |
| Per-utterance predictions (contain IEMOCAP labels) | `results/<step>/predictions.csv` | **no** (licence) |
| Model checkpoints (~95 MB) | `results/face_encoder/checkpoints/` | **no** (size) |
| Raw datasets, extracted features | `data/raw/`, `data/processed/` | **no** (licence, size) |
| Images showing IEMOCAP actors | `*_LOCAL_ONLY*` files | **no** (licence, privacy) |

Metric names: **WA** = weighted accuracy (plain accuracy); **UA** = unweighted accuracy
(mean of per-class recalls; the main metric because the classes are unbalanced);
**macro-F1** = mean F1 over classes.

---

## 2026-12-04: Environment and datasets

**Environment.** Python 3.12.10 virtual environment (`.venv`), PyTorch 2.11 + CUDA 12.8,
NVIDIA RTX 4050 Laptop GPU (6 GB). Package list in `requirements.txt`.

**IEMOCAP** (licensed, USC SAIL), extracted to `data/raw/IEMOCAP_full_release/`.
`scripts/audit_datasets.py` parsed all 10,039 utterances. The standard 4-class subset
(neutral, happy + excited merged, angry, sad) has **5,531 utterances**: neutral 1,708,
happy 1,636, angry 1,103, sad 1,084. All wav and avi files are present, and the
leave-one-session-out (LOSO) folds share no speaker, dialog or utterance (test TC04).
Class balance differs a lot by session (e.g. Session 4 has only 143 sad), so results
vary between folds.

**FER2013** (public), from a Hugging Face mirror, at `data/raw/fer2013/fer2013.csv`.
Matches the official split sizes and per-class counts exactly (Training 28,709;
PublicTest 3,589; PrivateTest 3,589). Known flaw of the original data: 1,234 duplicate
rows, and 288 PrivateTest images also appear in Training. We therefore report test
accuracy on the official split *and* on a de-duplicated subset.

**CMU-MOSEI** (public), from a Hugging Face mirror of the official CMU SDK files, at
`data/raw/cmu_mosei/`: Labels (3,293 videos, 23,259 segments, sentiment + 6 emotions),
FACET 4.2 (35 face features per frame), COVAREP (74 voice features per frame). All
files cover the official train/valid/test videos (labels: 676 of the 678 test videos,
a known gap in the public release). COVAREP contains a few infinite values (280 in a
150-video sample), to be set to 0 when loading.

---

## 2026-12-04: Voice-only baselines (IEMOCAP, 4 classes)

**Question.** How well can the voice alone recognise the 4 emotions, and is a
pretrained speech model better than classic hand-crafted voice features?

**Features** (`scripts/extract_audio_features.py`, code in `src/features/audio.py`):
- *wav2vec 2.0* (`facebook/wav2vec2-base`, frozen, not fine-tuned): the hidden states of
  all 13 layers, averaged over time (mean + standard deviation) -> 13 x 1,536 per utterance.
- *eGeMAPS v02* (openSMILE): the standard 88 hand-crafted acoustic parameters.

**Classifier** (`src/models/voice.py`, `src/training/pooled_classifier.py`): a learned
weighted mix of the layers (shows which wav2vec 2.0 layers matter), then a small
2-layer network (256 hidden units, dropout 0.3).

**Protocol** (identical for every feature set): 5-fold leave-one-session-out, so each
test session's two speakers are never seen in training. 10% of the training sessions
(stratified by class) is held out to choose the stopping epoch (early stopping on
validation UA, patience 12, max 100 epochs). Class-weighted cross-entropy, AdamW
(lr 1e-3, weight decay 1e-2), batch 64. Repeated with seeds 42, 123 and 2026.

**Results** (`results/voice_baseline/<feature>/summary.json`; mean +/- std over 15 fold-runs):

| Features | UA | WA | Macro-F1 |
|---|---|---|---|
| wav2vec 2.0 (frozen) | **66.5 +/- 2.7** | 65.3 +/- 1.8 | 65.3 +/- 2.2 |
| eGeMAPS | 57.7 +/- 3.0 | 54.2 +/- 3.9 | 53.7 +/- 4.8 |

**Interpretation.**
- wav2vec 2.0 beats eGeMAPS in all 15 fold-runs (+8.8 UA on average; Wilcoxon p < 0.001,
  though the 15 pairs reuse 5 folds, so they are not fully independent).
- Angry (78%) and sad (73%) are recognised well from the voice; neutral (57%) and happy
  (60%) are confused with each other. This is where the face is expected to help.
- The learned layer weights peak at layers 6-8, matching published findings that
  emotion information sits in the middle of wav2vec 2.0. These layers will be used for
  the sequence features needed by attention-based fusion.
- UA female 68.1% vs male 66.0%.

**Reproducibility check (2026-12-05).** Both baselines were re-run with the new logging
(`run_log.txt`, `config.json`, `training_history.csv`). Every metric matched the first run
to 4 decimal places.

Figures: `results/figures/baseline_ua_by_session.png`, `baseline_confusions.png`,
`wav2vec2_layer_weights.png` (made by `scripts/plot_results.py`).

---

## 2026-12-05: Face encoder (ResNet-50 fine-tuned on FER2013)

**Question.** Build a face model that recognises facial expressions, to use as the face
encoder for IEMOCAP.

**Method** (`scripts/train_face_encoder.py`, `src/models/face.py`, `src/features/face.py`):
ImageNet-pretrained ResNet-50 (torchvision), last layer replaced by dropout 0.3 + a
7-class layer. FER2013 48x48 grayscale images resized to 224x224 (3 channels).
Training-time augmentation on the GPU: rotation +/-10 degrees, scale 0.9-1.1,
shift +/-8%, horizontal flip. SGD with Nesterov momentum 0.9, lr 0.01, 1 warm-up epoch
then cosine decay, weight decay 5e-4, label smoothing 0.1, batch 64, 25 epochs, bf16
mixed precision. Best epoch chosen on PublicTest; PrivateTest used once at the end.

**Results** (`results/face_encoder/test_metrics.json`, `training_history.csv`; 69 min):

| FER2013 split | Accuracy | Macro-F1 |
|---|---|---|
| PublicTest (validation, best epoch 21) | 71.1% | 69.6% |
| **PrivateTest, official** | **73.0%** | **72.3%** |
| PrivateTest, de-duplicated (3,301 images not in Training) | 71.0% | - |

- 73.0% is in the range reported for ResNet-50-type models on FER2013. Removing the test
  images that also appear in Training costs about 2 points, so the official figure is
  slightly inflated by the dataset's duplicates. Report both.
- Per-class recall on PrivateTest: happy 91%, surprise 85%, neutral 77%, disgust 75%,
  angry 64%, sad 59%, fear 53%.
- Training accuracy reached 98% while PublicTest flattened at about 71% after epoch 18
  (`results/figures/fer_training_curves.png`). Picking the best PublicTest epoch avoids
  using an over-fitted final model.
- Checkpoint: `results/face_encoder/checkpoints/fer_resnet50_best.pt` (git-ignored, 95 MB).

---

## 2026-12-05: IEMOCAP face extraction

**What the videos look like.** Each IEMOCAP dialog video (720x480, 29.97 fps) is a
split screen. Checked by eye in all 5 sessions: the **left panel** always shows the actor
wearing motion-capture markers (the gender letter after the session number,
e.g. `Ses01F` = female), the **right panel** the other actor. So the speaker's panel follows
from the metadata (`speaker_side` in `src/features/face.py`, unit-tested).

**Method** (`scripts/extract_face_crops.py`): per utterance, frames are sampled evenly
inside the utterance (about 2 per second, at least 4, at most 16). Faces are detected
with MTCNN in the speaker's panel; a 112x112 crop (20% margin) is saved with per-frame
quality cues: detection confidence, face height in pixels, brightness, sharpness
(variance of the Laplacian) and number of faces. The planned reliability-aware fusion
model will use these cues.

**Problem found and fixed.** A first check on 2 dialogs kept the *largest* detected
face. A visual sample sheet showed some wrong crops: the male actor's arm or hands
while gesturing, and a crew member in the background. Their detection confidences were
0.73-0.89, while real faces were mostly >= 0.94. The selection rule was changed to:
(1) keep candidates with confidence >= 0.90; (2) find where the speaker's face usually
sits in that dialog (median position of very confident faces, >= 0.99); (3) take the
candidate nearest that position, rejecting any farther than 2.5 face heights. A re-check
on 6 dialogs (1,749 frames) found a face in 99.9% of frames, and every crop in the random
sample and in the 32 least confident frames showed the correct speaker.

**Results** (`results/face_extraction/extraction_summary.json`, `per_utterance_quality.csv`; 32 min):

| | Value |
|---|---|
| Frames sampled (5,531 utterances) | 48,621 (8.8 per utterance on average) |
| Frames with the speaker's face found | 47,603 (**97.9%**), mean detection confidence 0.999 |
| Utterances with no face in any frame | 49 (0.9%) |
| Detection rate by session (1-5) | 99.5%, 97.0%, 98.6%, 99.7%, 95.1% |
| Detection rate by panel | left (mocap actor) 99.3%, right 96.4% |
| Mean face height | 47 px |

Why frames have no face: 686 had no detection at all, 213 only low-confidence candidates
(< 0.90), and 119 a confident face too far from the speaker's usual position.
**39 of the 49 face-less utterances come from two dialogs, `Ses05F_script02_1` and
`Ses05F_script02_2`**: checked by eye, the right-hand camera is blank (black) in these
recordings, so the second actor's video is missing in IEMOCAP itself. These are genuine
missing-face cases (relevant to the missing-modality condition); the face-only model
receives an all-zero face vector for them. A random 48-crop sample across all sessions
showed the correct speaker in every tile.

---

## 2026-12-05: Face-only baseline (IEMOCAP, 4 classes)

**Method.** `scripts/embed_faces.py` converts each face crop to the FER2013 format
(grayscale 48x48) and passes it through the trained encoder: a 2,048-d embedding and 7
expression probabilities per frame (per-frame features kept for fusion in
`iemocap_face_resnet50_frames.h5`). Per utterance, the embeddings of frames with a face
are averaged (mean + std -> 4,096 values; all zeros for the 49 face-less utterances).
Classifier and protocol are **identical to the voice baselines** (same head, same 5 LOSO
folds, same 3 seeds, same early stopping), so the numbers are directly comparable.

**Sanity check** (`results/face_embedding/embedding_summary.json`): the average FER2013
"happy" probability is 0.40 for IEMOCAP happy utterances vs about 0.10 for the other
classes. IEMOCAP angry utterances look mostly neutral or sad to the face model (FER
"angry" only 0.07): anger in IEMOCAP is carried mainly by the voice.

**Results** (`results/face_baseline/<feature>/summary.json`; mean +/- std over 15 fold-runs):

| Features | UA | WA | Macro-F1 |
|---|---|---|---|
| Face: ResNet-50 embedding (4,096) | **45.8 +/- 5.1** | 47.4 +/- 5.9 | 44.9 +/- 5.4 |
| Face: 7 FER probabilities only (14) | 43.8 +/- 4.4 | 45.8 +/- 6.0 | 42.3 +/- 4.5 |
| *for reference* Voice: wav2vec 2.0 | 66.5 +/- 2.7 | 65.3 +/- 1.8 | 65.3 +/- 2.2 |

**Interpretation.**
- The face alone is well above chance (25%) but about 21 UA points below the voice. Per-class
  recall: happy 66%, neutral 44%, sad 40%, angry 34%.
- **Face and voice are good at different things** (`results/figures/baseline_confusions.png`):
  voice recognises angry at 77% where the face manages 34%. Happy is the face's strongest class
  (66%), while neutral vs happy is the voice's main confusion. This complementarity is the
  basis for expecting fusion to help.
- **Identity leakage, diagnosed.** With the 4,096-d embedding, validation UA (same actors as
  training) was about 66% but test UA (unseen actors) only 46%. With the 7 probabilities,
  validation (about 48%) and test (44%) agree. So the embedding's extra validation accuracy
  came from recognising *who* the actor is, which does not transfer to new people. The
  embedding is still slightly better on unseen speakers, so it stays the main face baseline.
  A per-speaker (per-client) feature normalisation is a candidate remedy (see open issues).
- Weakest test session: 4 (38.7% UA). UA by gender: female 48.7%, male 42.3%.
- A re-run on the regenerated feature file reproduced every metric exactly.

---

## 2026-12-08: Validation protocol changed to held-out speakers

**Why.** Until now the early-stopping validation set was a random 10% of the training
sessions, so it contained *the same actors* the model was trained on. Validation scores were
therefore much higher than test scores (test actors are always unseen), worst for the face
(66% vs 46%), and the stopping epoch was chosen on a task easier than the real one. All later
models (fusion, degradation tests) reuse this training code, so this was fixed first.

**Change** (`select_validation_speakers` in `src/data/iemocap.py`; `val_mask` in
`src/training/pooled_classifier.py`). In every fold, **two speakers from the four training
sessions are held out as validation: one female and one male, from two different sessions**
(about 1,000 utterances). They are chosen deterministically from the seed and test session,
so different seeds use different validation speakers. The test session is untouched. The
validation speakers of every run are listed in the `val_speakers` column of
`fold_metrics.csv`. Unit tests check that the two speakers are one female and one male, from
different sessions, never from the test session, and reproducible.

**Results.** Same features, classifier, folds and seeds; only the validation set differs.
Mean over 15 fold-runs. The old runs are kept in `results/*/<feature>__random_val/`.

| Model | Test UA, random val | **Test UA, speaker val** | Val-test gap, random val | **Val-test gap, speaker val** | Mean best epoch (random -> speaker) |
|---|---|---|---|---|---|
| Voice: wav2vec 2.0 | 66.5 +/- 2.7 | **66.6 +/- 3.5** | 10.9 | **2.4** | 16.8 -> 14.7 |
| Voice: eGeMAPS | 57.7 +/- 3.0 | **57.2 +/- 3.1** | 7.3 | **1.5** | 18.0 -> 12.4 |
| Face: ResNet-50 embedding | 45.8 +/- 5.1 | **46.5 +/- 3.9** | 20.4 | **2.6** | 21.9 -> 4.0 |
| Face: 7 FER probabilities | 43.8 +/- 4.4 | **43.1 +/- 4.3** | 5.1 | **2.2** | 16.2 -> 11.8 |

**Interpretation.**
- Test accuracy changes by less than 1 UA point for every model (within seed-to-seed noise), so
  the earlier conclusions stand: voice is about 66.6 UA and face about 46.5 UA, and they are
  complementary.
- **The validation score is now an honest estimate of performance on new people**: it lies
  within about 2 UA points of the test score (it was up to 20 points too optimistic). This makes
  validation trustworthy for choosing epochs and settings of the fusion models.
- For the face embedding, the best epoch dropped from about 22 to about 4. Under the old protocol
  the model kept training while it learned to recognise the training actors, which the random
  validation set rewarded. Stopping early gives a slightly better and more stable face model
  (46.5 +/- 3.9 vs 45.8 +/- 5.1).
- Main baseline results from now on: the held-out-speaker runs in
  `results/voice_baseline/<feature>/` and `results/face_baseline/<feature>/`. Figures were regenerated.

---

## Open issues and limitations (to discuss)

- Speaker identity in face embeddings (see face-only baseline). Option: normalise each
  speaker's features by that speaker's own mean/std, which needs no labels and maps to
  calibrating on a client's earlier sessions in telehealth. This changes the protocol, so it
  needs a decision before being used.

- FER2013 duplicates and train/test overlap (handled by also reporting de-duplicated accuracy).
- The left-panel actor wears motion-capture markers on the face, which FER2013 never shows;
  this may lower face accuracy for that actor.
- IEMOCAP video is only 480 pixels high, and faces are small (about 50 px). The
  `low_resolution` levels in `configs/experiment.yaml` (480/360/240 px) assumed HD video:
  480 would be no change. They should be redefined as relative scale factors when the
  degradation module is built.
- MOSEI: 2 test videos lack labels; COVAREP has infinite values to clean.
