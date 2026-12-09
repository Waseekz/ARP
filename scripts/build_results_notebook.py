"""Build and run notebooks/01_results_overview.ipynb: one place to review every result so far.

The notebook reads only the aggregate result files committed in results/ (summaries, fold
metrics, figures). It needs no dataset, and shows no per-utterance labels and no images of
IEMOCAP actors (licence). This script writes the notebook, runs it with the project's
Jupyter kernel and saves the outputs, then checks that no IEMOCAP utterance id appears in it.

Usage:
  python scripts/build_results_notebook.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import nbformat
from jupyter_client.manager import start_new_kernel

ROOT = Path(__file__).resolve().parents[1]
NB_PATH = ROOT / "notebooks" / "01_results_overview.ipynb"
KERNEL = "mer-telehealth"

md = nbformat.v4.new_markdown_cell
code = nbformat.v4.new_code_cell

CELLS = [
    md("""# Results overview: telehealth-robust face + voice emotion recognition (IEMOCAP)

MSc Applied Research Project (LDS7007M). Status before the Final Review (10 December 2026).

This notebook collects every result so far in one place, in the order the work was done.
It reads only the **aggregate** result files in `results/` (summaries, per-fold metrics and
figures, all in git). It needs no dataset and shows **no per-utterance labels and no images of
IEMOCAP actors** (IEMOCAP licence).

* Detailed, dated lab notebook with the reasons behind every choice: `docs/EXPERIMENT_LOG.md`
* Every step's console log, settings, git commit and environment: `results/<step>/run_log.txt`, `config.json`
* Regenerate this notebook (runs in seconds): `python scripts/build_results_notebook.py`"""),
    code("""import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
from IPython.display import Image, Markdown, display

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
RES = ROOT / "results"
sys.path.insert(0, str(ROOT))
pd.set_option("display.max_colwidth", 70)


def show(df, digits=1, fine=()):
    # display a table with `digits` decimals, and 3 decimals for the columns named in `fine`
    out = df.copy()
    for c in out.columns:
        if pd.api.types.is_numeric_dtype(out[c]):
            d = 3 if c in fine else (0 if pd.api.types.is_integer_dtype(out[c]) else digits)
            out[c] = out[c].map(lambda x: "" if pd.isna(x) else f"{x:.{d}f}")
    display(out)


def load(rel):
    return json.loads((RES / rel).read_text())


def fig(name, width=900):
    display(Image(filename=str(RES / "figures" / name) if "/" not in name else str(RES / name), width=width))


commit = subprocess.run(["git", "log", "-1", "--format=%h %ad %s", "--date=short"], cwd=ROOT,
                        capture_output=True, text=True).stdout.strip()
print("results as of commit:", commit)"""),

    md("""## 1. Questions and progress

| Research question | Status |
|---|---|
| RQ1: Does adding the face to the voice help, and which fusion works best on clean data (early, late, MulT)? | **Done** (section 6) |
| RQ2: How do these models hold up under realistic telehealth degradations? | **Done** for clean-trained models (sections 5 and 7) |
| RQ3: Can a model that knows when a modality is unreliable (signal-quality cues + modality dropout) do better? | Planned after the review; section 8 states the targets |

Pipeline completed: datasets checked, voice features, voice baselines, face encoder on FER2013,
IEMOCAP face extraction, face baselines, degradation module, damaged inputs for all 23
condition-levels, fusion models, robustness test (README, *Pipeline* table, steps 1-14)."""),

    md("""## 2. Data and evaluation protocol

* **IEMOCAP**, 4 classes (neutral, happy + excited, angry, sad): 5,531 utterances, 10 actors in 5 sessions.
* **Leave-one-session-out**, 5 folds: both test speakers are never seen in training.
* **Validation**: 2 held-out *training* speakers (one female, one male, different sessions) pick
  the stopping epoch. This replaced a random split on 2026-12-08 (section 4 shows why).
* **3 seeds** (42, 123, 2026), so every model has 15 runs: 5 test sessions x 3 seeds.
* **Metrics**: UA (unweighted accuracy = mean recall over classes; the main metric because the
  classes are unbalanced), WA (plain accuracy) and macro-F1. Means are over the 15 runs."""),
    code("""s = load("voice_baseline/wav2vec2/summary.json")
cm = pd.DataFrame(s["confusion_pooled_first_seed"]["matrix"], index=s["confusion_pooled_first_seed"]["rows=true, cols=pred"])
counts = cm.sum(axis=1).rename("utterances").to_frame()
counts["share (%)"] = (100 * counts["utterances"] / counts["utterances"].sum()).round(1)
show(counts)
f = pd.read_csv(RES / "voice_baseline/wav2vec2/fold_metrics.csv")
print("test utterances per held-out session:", f.drop_duplicates("test_session").set_index("test_session")["n_test"].to_dict())"""),

    md("""## 3. Encoders

**Face encoder.** ResNet-50 (ImageNet) fine-tuned on FER2013 (7 expressions, 48x48 grey faces),
then used frozen to embed IEMOCAP faces. **Voice encoder.** wav2vec 2.0 base, frozen, all 13 layers."""),
    code("""t = load("face_encoder/test_metrics.json")
rows = {"PublicTest (validation)": t["public_test"], "PrivateTest (official test)": t["private_test_official"],
        "PrivateTest without train duplicates": t["private_test_dedup"]}
show(pd.DataFrame({k: {"accuracy (%)": 100 * v["wa"], "macro-F1 (%)": 100 * v["macro_f1"], "images": v["n"]}
                   for k, v in rows.items()}).T.astype({"images": int}))
print("best epoch:", t["best_epoch"])
fig("fer_training_curves.png")
fig("fer_confusion.png", 520)"""),
    code("""e = load("face_extraction/extraction_summary.json")
display(pd.Series({"utterances": e["utterances"], "frames sampled (~2 per second)": e["frames_sampled"],
                   "frames with the speaker's face found (%)": round(100 * e["face_detection_rate"], 1),
                   "utterances with no face at all": e["utterances_without_any_face"],
                   "mean face height (px)": round(e["mean_face_height_px"], 1)}, name="IEMOCAP face extraction").to_frame())"""),

    md("""## 4. Unimodal baselines

Same head and protocol for every input: a small MLP on utterance-level (mean + std pooled)
features; for wav2vec 2.0 the MLP also learns how to mix the 13 layers."""),
    code("""base = {"Voice: wav2vec 2.0": "voice_baseline/wav2vec2", "Voice: eGeMAPS (88 hand-crafted)": "voice_baseline/egemaps",
        "Face: ResNet-50 embedding": "face_baseline/face_resnet50", "Face: 7 FER probabilities": "face_baseline/face_ferprobs"}
rows = {}
for name, d in base.items():
    s = load(d + "/summary.json")
    rows[name] = {"UA": 100 * s["fold_mean"]["ua"], "UA SD over runs": 100 * s["fold_std"]["ua"],
                  "WA": 100 * s["fold_mean"]["wa"], "macro-F1": 100 * s["fold_mean"]["macro_f1"],
                  **{f"recall {c}": 100 * v for c, v in s["per_class_recall_pooled"].items()},
                  "val-test UA gap": 100 * s["val_test_ua_gap"]}
show(pd.DataFrame(rows).T)"""),
    md("""**Why validation uses held-out speakers.** With a random validation split, validation
utterances come from speakers the model trains on, so validation scores were far above test
scores (up to 20 points for the face, which also encodes who the person is). Held-out speakers
close the gap while test UA hardly changes:"""),
    code("""gap = {}
for name, d in base.items():
    new, old = (pd.read_csv(RES / (d + sfx) / "fold_metrics.csv") for sfx in ("", "__random_val"))
    gap[name] = {"val-test gap, random split": 100 * (old["val_ua"].mean() - old["ua"].mean()),
                 "val-test gap, held-out speakers": 100 * (new["val_ua"].mean() - new["ua"].mean()),
                 "test UA, random split": 100 * old["ua"].mean(), "test UA, held-out speakers": 100 * new["ua"].mean()}
show(pd.DataFrame(gap).T)
fig("baseline_ua_by_session.png")
fig("baseline_confusions.png")
fig("wav2vec2_layer_weights.png", 750)"""),
    md("""* Voice (wav2vec 2.0, UA 66.6) is the strong modality; the face alone reaches 46.5 (chance is 25).
* They are **complementary**: voice is best on *angry*, the face is best on *happy*.
* The voice model relies most on the middle wav2vec 2.0 layers (6-8), which are reused for MulT."""),

    md("""## 5. Telehealth degradation protocol

Applied **only at test time** to the raw signal (waveform, camera picture). The damaged input
then goes through the same face detection and frozen encoders as clean data, so effects such
as a face no longer being found are part of the test. Randomness is seeded per utterance, so
every condition can be regenerated exactly."""),
    code("""from src.degradation.protocol import all_condition_levels, conditions, describe

table = {}
for c, lv in all_condition_levels():
    table.setdefault((conditions()[c].modality, c), {})[f"L{lv}"] = describe(c, lv)
display(pd.DataFrame(table).T.fillna(""))"""),
    code("""m = pd.read_csv(RES / "degradation_examples/level_measurements.csv")
cols = ["modality", "condition", "level", "signal_to_distortion_db", "audio_lost_pct", "face_found_pct", "face_sharpness", "frames_frozen_pct"]
show(m[cols].set_index(["modality", "condition", "level"]))
fig("degradation_examples/degradation_levels.png")"""),
    md("""**How far each condition moves the model inputs** (all 5,531 utterances, compared with an
undamaged pass through the same pipeline). For video: share of frames where the face is still
found, and share of frames where the face model's top expression stays the same."""),
    code("""ch = pd.read_csv(RES / "degraded_features/feature_change_vs_clean.csv")
a = ch[ch.modality == "audio"].set_index(["condition", "level"])[["layer7_cosine_to_clean", "mean_abs_change"]]
v = ch[ch.modality == "video"].set_index(["condition", "level"])[["face_found_pct", "frozen_pct", "fer_top_label_same_pct", "pooled_embedding_cosine_to_clean"]]
show(a, fine=("layer7_cosine_to_clean", "mean_abs_change"))
show(v, fine=("pooled_embedding_cosine_to_clean",))"""),
    md("""* All 25 damaged-input files are complete and aligned; the undamaged control reproduces the
  clean features (audio exactly; video on 99.93% of frames).
* **The face encoder is fragile even when the face is still found**: JPEG quality 50 changes
  pixels by only ~3 grey levels, yet the top expression changes on a third of frames.
* Mild background noise (20 dB) moves the voice features more than a narrowband phone line."""),

    md("""## 6. Face + voice fusion on clean data (RQ1)

| Model | How the modalities are combined |
|---|---|
| Late fusion | weighted average of the voice-only and face-only class probabilities (voice weight tuned on the validation speakers); voice alone when no face is seen |
| Early fusion | voice layer mix + pooled face embedding joined into one vector, one MLP |
| MulT | cross-modal transformer (Tsai et al., 2019): audio tokens and face frames attend to each other |

Voice only and face only were retrained here with the same code to save each fold model;
they reproduce the baselines exactly."""),
    code("""c = pd.read_csv(RES / "fusion/comparison.csv").set_index("model")
show_df = pd.DataFrame({"UA": 100 * c["ua"], "UA SD": 100 * c["ua_std"], "WA": 100 * c["wa"], "macro-F1": 100 * c["macro_f1"],
                     "UA gain vs voice (paired)": 100 * c["ua_minus_voice"], "runs better than voice": c["fold_runs_better_than_voice"],
                     **{f"recall {k}": 100 * c[f"recall_{k}"] for k in ("neutral", "happy", "angry", "sad")}})
show(show_df)
fig("fusion_comparison.png")
lr = pd.read_csv(RES / "fusion/mult_lr_tuning.csv")
print("MulT learning rate, chosen on validation UA only (test sessions 1, 3, 5; seed 42):")
t = lr.groupby("mult_lr")[["val_ua", "ua", "best_epoch"]].mean()
t.index = [f"{x:g}" for x in t.index]
show(pd.DataFrame({"validation UA (%)": 100 * t["val_ua"], "test UA (%), not used to choose": 100 * t["ua"],
                   "mean best epoch": t["best_epoch"]}))"""),
    md("""* **MulT is best: UA 69.9, +3.3 over voice alone, better in 14 of 15 runs and in every test session.**
  Most of the gain is on *happy* (+9.6 recall), where the face is strongest.
* Late fusion gives a small, consistent gain (+1.3, 13/15); it learns a voice weight of about 2/3.
* Early fusion does not help (-0.5): 4,096 face values next to 1,536 voice values, plus identity
  information in the face embedding, make the joint MLP overfit.
* Model differences (1-3 points) are smaller than the spread between sessions (SD ~3.5), so the
  claims rest on the *paired* comparison; formal significance tests are planned."""),

    md("""## 7. Robustness under telehealth degradations (RQ2)

Every saved clean-trained fold model (75 in total) is run on its own test session with **one
modality damaged and the other clean**, for all 23 condition-levels. Nothing is retrained.
Check: on clean inputs every model reproduces its training result exactly."""),
    code("""r = pd.read_csv(RES / "degraded_eval/robustness.csv", index_col=0)
show(r)
fig("degraded_ua_curves.png", 1000)"""),
    code("""u = pd.read_csv(RES / "degraded_eval/ua_table.csv").set_index(["modality", "name"]) * 100
u["best model"] = u.idxmax(axis=1)
show(u)"""),
    md("""* **MulT is the most robust when the audio is damaged** (mean UA 60.3 vs 52.8 for voice alone):
  the face genuinely rescues it, e.g. 59.8 vs 44.7 at 30% packet loss.
* **When the face is damaged, the fusion models fall below voice alone**: at 1/5 resolution
  MulT reaches 52.1 and early fusion 45.6, while voice alone stays at 66.6. A clean-trained model
  cannot tell that the face has become unreliable.
* **Nothing falls back when a modality is lost**: with the voice missing every fusion model ends
  at 27-37%, below the face-only model (46.5%); with the face missing MulT is 8 points below voice.
* **Cause: confident collapse.** At 0 dB noise the voice model labels 84% of utterances *sad*,
  as confidently as on clean speech; the fusion follows the confident but wrong stream.
* Late fusion is the safest with damaged video (voice weight ~2/3, voice alone when no face is found)."""),

    md("""## 8. Summary for the review and next steps

**Findings so far**
1. Voice is the strong modality (UA 66.6); face alone is weaker (46.5) but complementary.
2. On clean data, cross-modal attention (MulT) is the best fusion: 69.9 UA, +3.3 over voice.
3. Under telehealth degradations, no clean-trained model is best everywhere. MulT wins with
   damaged audio, but with a damaged or missing face it falls below voice alone, and with a
   missing voice every fusion falls below face alone.
4. The failure is *confident*: models collapse onto one class without becoming less certain.

**Next (after the review)**
* Quality-aware fusion (the proposed model): use observable signal-quality cues (face found,
  sharpness, brightness, audio level/SNR) to decide how much to trust each modality, trained
  with modality dropout so it learns to fall back on the intact one. Targets from section 7:
  keep MulT's clean (69.9) and damaged-audio (60.3) results; never fall below the better single
  modality; reach >= 46.5 with the voice missing and >= 66.6 with the face missing.
* Significance tests (McNemar on predictions, paired tests over sessions), both modalities
  damaged together, CMU-MOSEI / MOSI checks, the demo application.

**Limitations to state**: one modality damaged at a time; synthetic, stationary degradations;
IEMOCAP is acted and recorded in a lab; FER2013 has duplicate images (de-duplicated accuracy reported)."""),
    code("""cfg = load("degraded_eval/config.json")
print("environment:", json.dumps(cfg["environment"], indent=1))
print("degradation test run:", cfg["started"], "| command:", cfg["command"], "| commit:", cfg["git_commit"])"""),
]


def run(nb: nbformat.NotebookNode) -> None:
    km, kc = start_new_kernel(kernel_name=KERNEL, cwd=str(NB_PATH.parent))
    try:
        for i, cell in enumerate(nb.cells):
            if cell.cell_type != "code":
                continue
            outputs, count = [], None
            msg_id = kc.execute(cell.source)
            while True:
                msg = kc.get_iopub_msg(timeout=300)
                if msg["parent_header"].get("msg_id") != msg_id:
                    continue
                kind, content = msg["msg_type"], msg["content"]
                if kind == "status" and content["execution_state"] == "idle":
                    break
                if kind == "execute_input":
                    count = content["execution_count"]
                elif kind == "stream":
                    outputs.append(nbformat.v4.new_output("stream", name=content["name"], text=content["text"]))
                elif kind in ("display_data", "execute_result"):
                    out = nbformat.v4.new_output(kind, data=content["data"], metadata=content.get("metadata", {}))
                    if kind == "execute_result":
                        out.execution_count = content["execution_count"]
                    outputs.append(out)
                elif kind == "error":
                    raise RuntimeError(f"cell {i} failed: {content['ename']}: {content['evalue']}")
            cell.outputs, cell.execution_count = outputs, count
    finally:
        kc.stop_channels()
        km.shutdown_kernel(now=True)


def main() -> None:
    nb = nbformat.v4.new_notebook(cells=CELLS)
    nb.metadata["kernelspec"] = {"name": KERNEL, "display_name": "Python (mer-telehealth)", "language": "python"}
    nb.metadata["language_info"] = {"name": "python"}
    NB_PATH.parent.mkdir(exist_ok=True)
    run(nb)
    text = nbformat.writes(nb)
    # privacy check: no IEMOCAP utterance or dialog ids anywhere in the notebook or its outputs
    leaked = set(re.findall(r"Ses0[1-5][FM]_(?:impro|script)\w*", text))
    if leaked:
        sys.exit(f"refusing to save: notebook shows IEMOCAP ids {sorted(leaked)[:5]}")
    NB_PATH.write_text(text, encoding="utf-8")
    n_img = sum(1 for c in nb.cells for o in c.get("outputs", []) if "image/png" in o.get("data", {}))
    print(f"wrote {NB_PATH.relative_to(ROOT)}: {len(nb.cells)} cells, {n_img} figures, no IEMOCAP ids found")


if __name__ == "__main__":
    main()
