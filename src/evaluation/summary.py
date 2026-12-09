"""Summaries shared by the baseline, fusion and degraded-test scripts."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.evaluation.metrics import classification_metrics

METRICS = ["wa", "ua", "macro_f1", "weighted_f1"]


def summarise_runs(folds: pd.DataFrame, preds: pd.DataFrame, classes: tuple[str, ...]) -> dict:
    """Fold mean/std (main numbers), seed spread, metrics pooled over all utterances, per-class
    recall, confusion matrix (first seed), UA by speaker gender and by test session."""
    k = len(classes)
    seeds = sorted(folds["seed"].unique().tolist())
    per_seed = folds.groupby("seed")[METRICS].mean()
    pooled = {s: classification_metrics(g["label_id"], g["pred_id"], k) for s, g in preds.groupby("seed")}
    gender = {g: float(np.mean([classification_metrics(d["label_id"], d["pred_id"], k)["ua"]
                                for _, d in sub.groupby("seed")]))
              for g, sub in preds.groupby("speaker_gender")}
    return {
        "seeds": seeds,
        "n_utterances": int(preds.groupby("seed").size().iloc[0]),
        "val_test_ua_gap": float(folds["val_ua"].mean() - folds["ua"].mean()),
        "fold_mean": {m: float(folds[m].mean()) for m in METRICS},
        "fold_std": {m: float(folds[m].std(ddof=1)) for m in METRICS},
        "seed_std_of_fold_mean": {m: float(per_seed[m].std(ddof=1)) if len(seeds) > 1 else 0.0 for m in METRICS},
        "pooled_mean_over_seeds": {m: float(np.mean([p[m] for p in pooled.values()])) for m in METRICS},
        "per_class_recall_pooled": dict(zip(classes, np.mean(
            [p["per_class_recall"] for p in pooled.values()], axis=0).round(4).tolist())),
        "confusion_pooled_first_seed": {"rows=true, cols=pred": list(classes), "matrix": pooled[seeds[0]]["confusion"]},
        "ua_by_speaker_gender": gender,
        "per_session_ua": {int(s): round(float(v), 4) for s, v in folds.groupby("test_session")["ua"].mean().items()},
    }


def prediction_frame(meta_rows: pd.DataFrame, probs: np.ndarray, classes: tuple[str, ...], **cols) -> pd.DataFrame:
    pf = pd.DataFrame({**cols, "utterance_id": meta_rows["utterance_id"].to_numpy(),
                       "speaker_gender": meta_rows["speaker_gender"].to_numpy(),
                       "label_id": meta_rows["label_id"].to_numpy(), "pred_id": probs.argmax(1)})
    for c, name in enumerate(classes):
        pf[f"p_{name}"] = probs[:, c]
    return pf
