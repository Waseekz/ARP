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
| Fusion fold models (one per model, session and seed; ~210 MB) | `results/fusion/<model>/checkpoints/` | **no** (size) |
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

## 2026-12-08: Telehealth degradation module

**Purpose.** Simulate what goes wrong in a real video call, at three controlled severity
levels, so every model can be tested on the same damaged inputs. Degradations are applied
**only at test time** to the raw signal (audio waveform, camera picture). The damaged input
then goes through the same face detection, cropping and frozen encoders as clean data, so
side effects such as a face no longer being found are part of the test.

**Code** (`src/degradation/`): `audio.py` and `video.py` hold the signal operations;
`protocol.py` holds the condition names, reads the levels from `configs/experiment.yaml`,
and seeds randomness by (seed, condition, level, utterance id), so any condition can be
regenerated exactly. 9 unit tests (`tests/test_degradation.py`) check that each condition
does what it claims, gets stronger with level, keeps sizes, and repeats exactly.

| Condition | Level 1 (mild) | Level 2 (moderate) | Level 3 (severe) |
|---|---|---|---|
| Background noise (pink, 1/f) | SNR 20 dB | 10 dB | 0 dB |
| Phone / codec channel | narrowband 8 kHz (0-4 kHz) | landline: 300-3400 Hz + G.711 mu-law | VoIP: 300-3400 Hz + Opus 6 kbit/s |
| Audio packet loss (40 ms packets, silence) | 5% | 15% | 30% |
| Low resolution (sent at a fraction of size, enlarged back) | 1/2 | 1/3 | 1/5 |
| Poor lighting (gamma, brightness) | 1.8, x0.65 | 2.8, x0.40 | 4.2, x0.20 |
| Video compression (JPEG quality) | 50 | 25 | 10 |
| Frame loss (picture freezes on last frame received) | 10% | 25% | 50% |
| Voice missing / face missing | silence / black frames (one level) | | |

**Two settings corrected from the original plan.**
1. *Resolution*: the old levels were frame heights 480/360/240 px, which assume HD video.
   IEMOCAP is already 480 px high, so level 1 would have changed nothing. Now relative scales.
2. *Telephone channel*: the old level 2 ("4 kHz telephone") did not match a real phone line.
   Level 2 now uses the ITU-T telephone band (300-3400 Hz) with G.711 mu-law, the standard
   landline codec. Level 3 uses Opus, the codec of most video-call apps, at its lowest
   speech bitrate (real codec through ffmpeg/libopus, not an imitation).

**What each level means, measured** (`scripts/make_degradation_examples.py` ->
`results/degradation_examples/level_measurements.csv` and `degradation_levels.png`; a fixed
sample of 103 utterances / 886 frames from 10 dialogs, 2 per session):

| Video condition | Face found, L1 / L2 / L3 (clean 99.8%) | Notes |
|---|---|---|
| Low resolution | 98.4 / 95.8 / **65.4%** | face crop sharpness 192 -> 52 / 36 / 17 |
| Poor lighting | 99.0 / 82.6 / **46.3%** | picture brightness 0.53 -> 0.25 / 0.11 / 0.04 |
| Video compression | 99.8 / 99.4 / 94.9% | face still found, but the expression is blocky and smeared |
| Frame loss | frozen frames 8.6 / 23.9 / 48.8% | 0.9 / 4.9 / 10.9% of frames come before any frame arrived (no picture) |

Audio: noise gives exactly its target SNR (20 / 10 / 0 dB). Packet loss silences 4.9 / 14.7 /
29.5% of the audio. The codec levels remove high frequencies: energy above 3.4 kHz falls
from 1.5% (clean) to 0.5% (narrowband) and 0.03% (telephone, Opus).

**Example sheet** (local only, shows IEMOCAP actors): `results/degradation_examples/
video_levels_LOCAL_ONLY.jpg` shows one speaker under every video condition and level, and
`audio_examples_LOCAL_ONLY/` has one utterance at every audio condition and level (WAV files).

**Speed-up for testing.** `scripts/cache_speaker_panels.py` stores the speaker's camera
panel for all 48,621 sampled frames once (`iemocap_speaker_panels.h5`, 7.6 GB, 13 min). Each
damaged video condition can then skip decoding the videos. Check: re-running detection on
the cached panels of 3 random dialogs (1,048 frames) gave 100% agreement with the original
extraction on which frames have a face, and practically identical crops (mean absolute pixel
difference 0.013 out of 255). 15 frames could not be decoded from the video files; they are
stored as black frames (no face), as in the original extraction.

---

## 2026-12-08: Damaged test inputs for every condition (overnight run)

**Purpose.** Produce the model inputs for all 5,531 utterances under every condition and
level, so trained models can be tested on damaged calls without re-running the encoders.
Script: `scripts/extract_degraded_features.py`. Audio and video run as two processes at once.

| Modality | Pipeline (same frozen steps as the clean data) | Saved per utterance |
|---|---|---|
| Audio | waveform -> damage -> wav2vec 2.0 | 13-layer mean+std (voice baseline input); frame sequence = mean of layers 6-8, 50 frames/s (for MulT) |
| Video | cached speaker panel -> damage -> MTCNN -> speaker-face selection -> crop -> FER2013 ResNet-50 | per-frame 2048-d embedding, 7 FER probabilities, quality cues; pooled embedding and pooled FER probabilities |
| Frame loss | each frame shows the last frame received (reuses clean per-frame features) | as video, plus a `frozen` flag per frame |

**A clean reference ("clean_L0") is written for both modalities**, through the same code
with no damage applied. It is a control: any accuracy change between clean_L0 and a damaged
condition is caused by the damage, not by the re-run pipeline.

**Checks before the full run** (40-utterance smoke test, all 25 outputs):
- Audio clean_L0 equals the features the voice baseline was trained on (difference 0.0).
- Video clean_L0 equals the original face extraction: same frames with a face (100%), same
  boxes and quality values (difference 0.0); embeddings differ by at most 0.008 (bf16 rounding).
- Found on the way: MTCNN's face boxes move by up to ~2 px depending on how many images are
  in one batch. The first version used batches of 64 and gave slightly different crops for
  ~2% of frames. Fixed by running MTCNN one utterance at a time, exactly as the clean run did.
- Every damaged audio condition changes the features (mean absolute change 0.06-0.18 vs clean).
- Frame loss L3 froze 50.3% of frames; frames that were not lost are identical to clean.

**Outputs** (git-ignored, derived from licensed data): `data/processed/features/degraded/
{audio,video}/<condition>_L<level>.h5`. Run records: `results/degraded_features/{audio,video}/`
(`run_log.txt`, `config.json`, `condition_summary.csv` with face-found % per condition).
A finished condition is skipped on restart, so an interrupted run can simply be started again.

**Full run** (02:24-04:34): audio 11 files in 74 min, video 14 files in 130 min, no errors.
Poor lighting L1 took 29 min instead of ~10 because it overlapped with the slowest audio
conditions (Opus codec, voice missing); timing was normal again once audio finished.

**Checks on the full run** (`scripts/summarise_degraded_features.py` ->
`results/degraded_features/feature_change_vs_clean.csv`): all 25 files complete, finite and
in the same utterance order. Audio clean_L0 equals the training features exactly (all 5,531).
Video clean_L0 matches the original extraction on 99.93% of frames: 33 frames in 12
utterances differ (1 frame's face no longer passes the 0.90 threshold). Box sizes are the same
for most of them, so the cached picture itself differs slightly for those few frames
(probably decoding). This is why damaged conditions are compared with clean_L0, not with
the original features.

**How much each condition changes the inputs** (1.000 = identical to clean):

| Audio condition | L1 | L2 | L3 |
|---|---|---|---|
| Background noise (layer-7 cosine to clean) | 0.878 | 0.767 | 0.613 |
| Phone / codec channel | 0.928 | 0.839 | 0.804 |
| Packet loss | 0.975 | 0.914 | 0.794 |
| Voice missing | 0.276 | | |

| Video condition | Face found L1 / L2 / L3 (clean 97.9%) | Top FER expression unchanged L1 / L2 / L3 |
|---|---|---|
| Low resolution | 96.8 / 93.9 / 62.5% | 57.6 / 44.5 / 41.2% |
| Poor lighting | 96.7 / 81.1 / 47.4% | 61.3 / 42.7 / 24.4% |
| Video compression | 97.6 / 97.2 / 93.4% | 67.3 / 57.0 / 32.7% |
| Frame loss (frozen 10 / 25 / 50%) | 96.7 / 94.3 / 87.3% | 96.5 / 91.1 / 81.6% |
| Face missing | 0% | - |

**Observations.**
1. Mild background noise (20 dB) changes the voice features more than a narrowband phone
   line, so noise is likely the harder audio condition.
2. **The face encoder is fragile even when the face is still found.** JPEG quality 50 changes
   pixels by only ~3 grey levels on average, yet the top expression changes on a third of
   frames; half-resolution changes it on 42%. Clean predictions are fairly confident (mean
   top probability 0.71), so this is not just noise around a tie. A likely reason: FER2013
   training never showed compressed or rescaled faces. Two consequences: (a) face-only
   accuracy should drop sharply under mild video damage, which the degraded test will show;
   (b) face-found rate alone is not a good reliability signal for fusion; image quality
   cues (sharpness, brightness) are also needed. Training the face encoder with compression
   and scaling augmentation is a possible fix (to discuss; not done, as it changes the
   encoder all results use).
3. Frame loss barely changes pooled features (cosine 0.985 at 50% loss), because a frozen
   frame is still a real face of the same person a moment earlier. Expect a small effect.

---

## 2026-12-09: Face + voice fusion on clean data (early, late, MulT)

**Purpose.** Answer the first research question on clean data: does adding the face help
the voice, and which way of combining them works best? The same models are later tested on
the damaged inputs (next step).

**Protocol** (identical to the baselines): 5-fold leave-one-session-out, 3 seeds (42, 123,
2026), validation = 2 held-out training speakers, early stopping on validation UA,
class-weighted cross-entropy, normalisation from training rows only. Script:
`scripts/train_fusion.py` -> `results/fusion/<model>/`. Every fold model is saved
(`checkpoints/`, git-ignored) with its normalisation, so the damaged-input test reuses
exactly these models.

| Model | How the two modalities are combined |
|---|---|
| Voice only / face only | The baselines, retrained here only to save the fold models. **Check: identical to the baseline results on all 15 fold runs (UA difference 0.000000).** |
| Late fusion | Weighted average of the voice-only and face-only class probabilities. Voice weight chosen per fold on the validation speakers (grid 0-1, step 0.05). If no face was seen, voice decides alone. |
| Early fusion | Voice layer mix + pooled face embedding + "face seen" flag, joined into one vector, one MLP (same head and training as the baselines). |
| MulT | Cross-modal transformer (Tsai et al., 2019) with two modalities: audio tokens (wav2vec 2.0 layers 6-8, 12.5 per second) attend to face frames and vice versa, then self-attention, masked mean pooling, MLP. Width 64, 4 heads, 2 layers, dropout 0.3. A learned "empty" token keeps attention defined when no face is seen; frames without a face are masked. |

**MulT learning rate** (the only setting tuned; chosen on *validation* UA, test sessions 1, 3
and 5, seed 42; `results/fusion/mult_lr_tuning.csv`): 5e-4 -> val UA 0.715, 2e-4 -> 0.702,
1e-4 -> 0.696. Kept 5e-4. Test UA barely changed across the three (0.70-0.71), so the
result does not depend on this choice. MulT reaches its best validation UA within 0-6
epochs (frozen, already strong features), then starts to overfit; early stopping handles it.

**Results** (`results/fusion/comparison.csv`, `results/figures/fusion_comparison.png`):

| Model | UA (mean +/- SD over folds) | WA | Macro-F1 | UA gain vs voice only | Runs better than voice only |
|---|---|---|---|---|---|
| Voice only | 66.6 +/- 3.5 | 65.6 | 65.7 | - | - |
| Face only | 46.5 +/- 3.9 | 48.6 | 46.0 | -20.1 | 0/15 |
| Late fusion | 67.9 +/- 3.6 | 67.3 | 67.3 | +1.3 | 13/15 |
| Early fusion | 66.1 +/- 4.6 | 65.7 | 65.3 | -0.5 | 7/15 |
| **MulT** | **69.9 +/- 3.2** | **68.9** | **68.7** | **+3.3** | **14/15** |

UA per test session (mean of 3 seeds): MulT beats voice only in all 5 sessions (+2.2, +2.2,
+2.6, +2.3, +7.0 points); late fusion in 4 of 5.

| Recall per class (pooled) | neutral | happy | angry | sad |
|---|---|---|---|---|
| Voice only | 60.7 | 56.9 | 78.2 | 73.0 |
| Late fusion | 63.6 | 61.0 | 78.0 | 71.9 |
| Early fusion | 59.0 | 67.0 | 73.0 | 67.4 |
| MulT | 60.6 | 66.5 | 78.5 | 76.3 |

**Observations.**
1. **Adding the face helps when the combination is learned at the right level.** MulT gains
   3.3 UA points over voice alone, in 14 of 15 runs and every session. The gain is mostly on
   *happy* (+9.6 recall), where the face baseline was strongest, without losing *angry*,
   where voice is strong. This is the complementarity seen in the baselines, now used.
2. **Late fusion gives a small, consistent gain (+1.3).** The learned voice weight is 0.66 on
   average (range 0.50-1.00), so the face is treated as the weaker but useful partner.
3. **Early fusion does not help (-0.5, 7/15 runs, and the widest spread).** Its input is
   dominated by the 4,096 face values next to 1,536 voice values, and the face embedding also
   carries speaker identity, so the joint MLP overfits more easily; its stopping epochs vary
   widely (2-18). This matches the usual finding that naive concatenation is a weak fusion.
4. MulT also has the smallest gap between validation and test UA (1.7 points), so its gain
   is not an artefact of the stopping rule.
5. Caution: differences between models (1-3 points) are smaller than the spread between test
   sessions (SD ~3.5), so the claim rests on the *paired* comparison (same session and seed),
   not on the means alone. Formal significance tests (McNemar on predictions, paired tests
   over sessions) are planned after the review.

**Run time**: 16.5 min for all 5 models x 15 runs (MulT ~50 s per run on the RTX 4050).

---

## 2026-12-09: Clean-trained models tested on every telehealth degradation

**Purpose.** The second research question: how do the unimodal and fusion models hold up
when the call is damaged? Nothing is retrained: every saved fold model (5 models x 5 test
sessions x 3 seeds) is run on its own test session with **one modality damaged and the
other clean**, for all 23 condition-levels. Script: `scripts/evaluate_degraded.py` ->
`results/degraded_eval/` (1,875 evaluations, 7.5 min).

**Checks.** On clean inputs every model reproduces its training result exactly (max UA
difference 0.000000, all 75 fold models). The video pipeline control (re-extracted with no
damage) gives the same UA as clean to 0.1 point for every model.

**Results** (UA %, mean of 15 runs; full table `ua_table.csv`, per-run `fold_metrics.csv`,
paired drops `summary.csv`, figure `results/figures/degraded_ua_curves.png`):

| Condition | L | Voice | Face | Late | Early | MulT |
|---|---|---|---|---|---|---|
| **Clean** | | 66.6 | 46.5 | 67.9 | 66.1 | **69.9** |
| Background noise (20 / 10 / 0 dB) | 1 | 58.7 | 46.5 | 60.8 | 59.9 | **66.6** |
| | 2 | 43.1 | 46.5 | 48.5 | 50.1 | **52.1** |
| | 3 | 27.6 | **46.5** | 32.2 | 37.3 | 35.0 |
| Phone / codec (8 kHz / G.711 / Opus) | 3 | 54.6 | 46.5 | 57.3 | 60.5 | **61.1** |
| Audio packet loss (5 / 15 / 30%) | 3 | 44.7 | 46.5 | 49.0 | 55.4 | **59.8** |
| Voice missing | - | 24.6 | **46.5** | 27.3 | 34.7 | 34.6 |
| Low resolution (1/2 / 1/3 / 1/5) | 1 | **66.6** | 37.8 | 65.4 | 56.1 | 62.3 |
| | 3 | **66.6** | 27.1 | 63.7 | 45.6 | 52.1 |
| Poor lighting | 3 | **66.6** | 26.7 | 64.4 | 54.4 | 61.3 |
| Video compression (JPEG q10) | 3 | **66.6** | 33.7 | 65.0 | 58.3 | 63.5 |
| Frame loss (50% frozen) | 3 | 66.6 | 42.0 | 66.9 | 63.4 | **68.6** |
| Face missing | - | **66.6** | 25.0 | **66.6** | 61.2 | 58.4 |

Summary over the 23 damaged condition-levels (`robustness.csv`):

| | Voice | Face | Late | Early | MulT |
|---|---|---|---|---|---|
| Mean UA, 9 damaged-audio levels | 52.8 | 46.5 | 55.8 | 57.8 | **60.3** |
| Mean UA, 12 damaged-video levels | **66.6** | 37.7 | 66.0 | 59.0 | 64.4 |
| Worst case | 24.6 | 25.0 | 27.3 | 34.7 | 34.6 |
| Levels where it is below the better single modality | - | - | 8 | 15 | 9 |
| Levels where it is the best model | 7 | 2 | 0 | 0 | 14 |

**Findings.**
1. **MulT is the most robust model when the audio is damaged.** With mild noise it loses
   only 3.3 points (voice only loses 7.9); with 30% packet loss it keeps 59.8 (voice only
   44.7). The face stream genuinely rescues it when the voice is partly damaged.
2. **But when the face is damaged, the fusion models get worse than voice alone.** At 1/5
   resolution MulT falls to 52.1 and early fusion to 45.6, while voice only stays at 66.6. A
   model trained only on clean data has no way of knowing the face has become unreliable,
   so it keeps trusting it. This happens for MulT on 9 of the 23 damaged levels.
3. **Late fusion is the safest with damaged video** (never more than 4.3 points below clean),
   because voice already carries 2/3 of the weight and it uses voice alone when no face is
   detected. It gains less than MulT from the face on clean data, though.
4. **Nothing falls back properly when a modality is lost.** With the voice missing (or at
   0 dB noise) every fusion model ends at 27-37%, *below the face-only model (46.5%)*. With
   the face missing, MulT (58.4) is 8 points below voice only. The fusion models are
   worse than simply ignoring the lost modality.
5. **Why: confident collapse.** At 0 dB noise the voice model labels 84% of utterances
   *sad*, with the same confidence as on clean speech (mean top probability 0.79 vs 0.82).
   Damaged faces at 1/5 resolution are mostly labelled *happy*. The models do not become
   uncertain; they become confidently wrong, and the fusion follows the confident stream.
6. Frame loss hardly matters (MulT 68.6 at 50% frozen frames), as the feature check predicted.

**What this means for the project.** No clean-trained fusion is best everywhere: MulT wins
on clean and damaged audio, late fusion or voice only on damaged video, face only when the
voice is gone. This is the gap the planned quality-aware model (after the review) is meant
to close: use observable signal-quality cues (face found, sharpness, brightness, audio
level/SNR) to decide how much to trust each modality, and train with modality dropout so the
model learns to fall back on the intact one. Success criteria are now concrete: keep MulT's
clean and damaged-audio results, never fall below the better single modality, and reach at
least face-only UA when the voice is missing and voice-only UA when the face is missing.

**Limitations of this test.** One modality is damaged at a time (real calls can damage
both); degradations are synthetic and stationary; differences of 1-2 points between models
are within the spread between sessions and need the planned significance tests.

---

## 2026-12-09: Results overview notebook for the review

`notebooks/01_results_overview.ipynb` collects every result so far (data and protocol,
encoders, baselines and the validation-protocol change, degradation protocol and its
measured effect, clean fusion, robustness, findings and next steps), with the figures.
It is built and run by `scripts/build_results_notebook.py`, which reads only the aggregate
files committed in `results/`. **No dataset, per-utterance labels or images of IEMOCAP actors
are shown**; the build refuses to save the notebook if any IEMOCAP utterance or dialog id
appears in it. Rebuild after any new result: `python scripts/build_results_notebook.py`.

---

## Open issues and limitations (to discuss)

- Speaker identity in face embeddings (see face-only baseline). Option: normalise each
  speaker's features by that speaker's own mean/std, which needs no labels and maps to
  calibrating on a client's earlier sessions in telehealth. This changes the protocol, so it
  needs a decision before being used.

- FER2013 duplicates and train/test overlap (handled by also reporting de-duplicated accuracy).
- The left-panel actor wears motion-capture markers on the face, which FER2013 never shows;
  this may lower face accuracy for that actor.
- ~~IEMOCAP video is only 480 px high, so the 480/360/240 px resolution levels would not
  degrade level 1.~~ Resolved 2026-12-08: levels are now relative scales (1/2, 1/3, 1/5).
- MOSEI: 2 test videos lack labels; COVAREP has infinite values to clean.
- Degradations are synthetic and stationary (pink noise, independent packet/frame losses).
  Real calls have bursty losses and non-stationary noise; the degradations are a controlled,
  repeatable approximation, not a recording of real calls.
