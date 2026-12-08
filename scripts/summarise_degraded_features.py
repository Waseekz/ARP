"""How much does each degradation change the model inputs? (no training; runs in ~2 min)

Compares every file in data/processed/features/degraded/ with the clean control (clean_L0,
same pipeline, no damage) and checks that each file is complete and aligned.

  audio: mean |change| of the pooled wav2vec 2.0 features; cosine similarity to clean of
         layer 7 (the layer the voice baseline weighted most)
  video: % of frames with a face found; % of frozen frames; cosine similarity to clean of the
         pooled face embedding; % of frames whose top FER expression stays the same; share of
         FER probability that moves (0 = same, 1 = completely different)

Output: results/degraded_features/feature_change_vs_clean.csv (+ run_log.txt in the same folder)

Usage:
  python scripts/summarise_degraded_features.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.degradation.protocol import describe  # noqa: E402
from src.utils.config import load_paths  # noqa: E402
from src.utils.run_log import RunLog  # noqa: E402

AUDIO_LAYER = 7


def cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.sum(a * b, 1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))


def parse(name: str) -> tuple[str, int]:
    cond, lv = name.rsplit("_L", 1)
    return cond, int(lv)


def main() -> None:
    paths = load_paths()
    root = paths["processed_dir"] / "features" / "degraded"
    out_dir = paths["results_dir"] / "degraded_features"
    log = RunLog(out_dir, "Change of model inputs under each degradation (vs clean_L0)")
    log.save_config({"source": str(root), "audio_layer": AUDIO_LAYER, "reference": "clean_L0 of each modality"})
    rows = []

    with h5py.File(root / "audio" / "clean_L0.h5", "r") as c:
        ids, off = c["utterance_ids"][()], c["seq_offsets"][()]
        clean = c["pooled"][()].astype(np.float32)
    d = clean.shape[2] // 2
    for p in sorted((root / "audio").glob("*.h5")):
        with h5py.File(p, "r") as a:
            x = a["pooled"][()].astype(np.float32)
            ok = bool(np.isfinite(x).all() and np.array_equal(a["utterance_ids"][()], ids)
                      and np.array_equal(a["seq_offsets"][()], off))
        cond, lv = parse(p.stem)
        rows.append({"modality": "audio", "condition": cond, "level": lv,
                     "setting": "original" if cond == "clean" else describe(cond, lv), "complete_and_aligned": ok,
                     "mean_abs_change": round(float(np.abs(x - clean).mean()), 4),
                     f"layer{AUDIO_LAYER}_cosine_to_clean": round(float(np.mean(cosine(
                         x[:, AUDIO_LAYER, :d], clean[:, AUDIO_LAYER, :d]))), 3)})

    with h5py.File(root / "video" / "clean_L0.h5", "r") as c:
        ids, off = c["utterance_ids"][()], c["utt_offsets"][()]
        ce = c["pooled_embed"][()].astype(np.float32)[:, 0, :2048]
        cprob = c["fer_probs"][()].astype(np.float32)
        cfound = c["quality"][:, 0] > 0
    for p in sorted((root / "video").glob("*.h5")):
        with h5py.File(p, "r") as a:
            e = a["pooled_embed"][()].astype(np.float32)[:, 0, :2048]
            prob = a["fer_probs"][()].astype(np.float32)
            found = a["quality"][:, 0] > 0
            frozen = a["frozen"][()].astype(bool)
            ok = bool(np.isfinite(e).all() and np.array_equal(a["utterance_ids"][()], ids)
                      and np.array_equal(a["utt_offsets"][()], off))
        cond, lv = parse(p.stem)
        both_u = (np.linalg.norm(e, axis=1) > 0) & (np.linalg.norm(ce, axis=1) > 0)
        both_f = found & cfound
        rows.append({"modality": "video", "condition": cond, "level": lv,
                     "setting": "original" if cond == "clean" else describe(cond, lv), "complete_and_aligned": ok,
                     "face_found_pct": round(100 * float(found.mean()), 2),
                     "frozen_pct": round(100 * float(frozen.mean()), 2),
                     "utterances_without_face": int((np.linalg.norm(e, axis=1) == 0).sum()),
                     "pooled_embedding_cosine_to_clean": round(float(cosine(e[both_u], ce[both_u]).mean()), 3)
                     if both_u.any() else np.nan,
                     "fer_top_label_same_pct": round(100 * float(np.mean(prob[both_f].argmax(1) == cprob[both_f].argmax(1))), 1)
                     if both_f.any() else np.nan,
                     "fer_probability_moved": round(float(np.abs(prob[both_f] - cprob[both_f]).sum(1).mean() / 2), 3)
                     if both_f.any() else np.nan})

    df = pd.DataFrame(rows)
    df["_damaged"] = df["condition"] != "clean"          # clean reference first in each modality
    df = df.sort_values(["modality", "_damaged", "condition", "level"]).drop(columns="_damaged")
    df.to_csv(out_dir / "feature_change_vs_clean.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        log(df.drop(columns=["setting"]).to_string(index=False))
    log(f"RESULT all files complete and aligned: {bool(df['complete_and_aligned'].all())} -> "
        f"{out_dir / 'feature_change_vs_clean.csv'}")
    log.close()


if __name__ == "__main__":
    main()
