"""Voice-only IEMOCAP 4-class baselines with 5-fold leave-one-session-out CV.

Runs every seed in configs/experiment.yaml (seeds_multi_run) for each feature set
and writes to results/voice_baseline/<feature>/:
  fold_metrics.csv   one row per (seed, test session)
  predictions.csv    per-utterance labels, predictions and class probabilities
                     (kept for McNemar / bootstrap tests against fusion models)
  layer_weights.csv  learned wav2vec 2.0 layer mix per (seed, fold)
  summary.json       mean +/- std over folds, and pooled metrics over all 5,531 utterances

Usage:
  python scripts/train_voice_baseline.py --features wav2vec2 egemaps
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.iemocap import CLASSES_4, iter_loso_folds, verify_no_speaker_leakage  # noqa: E402
from src.evaluation.metrics import classification_metrics  # noqa: E402
from src.training.pooled_classifier import TrainConfig, train_eval_fold  # noqa: E402
from src.utils.config import load_experiment_config, load_paths  # noqa: E402

FEATURE_FILES = {
    "wav2vec2": "iemocap_wav2vec2_base_pooled.npz",
    "egemaps": "iemocap_egemaps_v02.npz",
}
METRICS = ["wa", "ua", "macro_f1", "weighted_f1"]


def load_aligned(meta: pd.DataFrame, npz_path: Path) -> np.ndarray:
    data = np.load(npz_path, allow_pickle=False)
    pos = {u: i for i, u in enumerate(data["utterance_ids"].tolist())}
    missing = [u for u in meta["utterance_id"] if u not in pos]
    if missing:
        raise KeyError(f"{len(missing)} utterances missing from {npz_path.name}, e.g. {missing[:3]}")
    return data["features"][[pos[u] for u in meta["utterance_id"]]]


def run(feature: str, meta: pd.DataFrame, seeds: list[int], paths: dict, cfg: TrainConfig) -> dict:
    x_all = load_aligned(meta, paths["processed_dir"] / "features" / FEATURE_FILES[feature])
    out_dir = paths["results_dir"] / "voice_baseline" / feature
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n=== {feature}: features {x_all.shape} ===", flush=True)

    fold_rows, pred_frames, weight_rows = [], [], []
    for seed in seeds:
        for test_session, train_df, test_df in iter_loso_folds(meta):
            t0 = time.time()
            tr_idx = meta.index[meta["session"] != test_session].to_numpy()
            te_idx = meta.index[meta["session"] == test_session].to_numpy()
            assert set(meta.loc[tr_idx, "speaker_id"]).isdisjoint(meta.loc[te_idx, "speaker_id"])
            res = train_eval_fold(
                x_all[tr_idx], meta.loc[tr_idx, "label_id"].to_numpy(),
                x_all[te_idx], meta.loc[te_idx, "label_id"].to_numpy(),
                num_classes=len(CLASSES_4), seed=seed, cfg=cfg,
            )
            m = res["metrics"]
            fold_rows.append({"seed": seed, "test_session": test_session,
                              **{k: m[k] for k in METRICS}, "val_ua": res["val_ua"],
                              "best_epoch": res["best_epoch"], "n_test": m["n"]})
            pf = pd.DataFrame({
                "seed": seed, "test_session": test_session,
                "utterance_id": meta.loc[te_idx, "utterance_id"].to_numpy(),
                "speaker_gender": meta.loc[te_idx, "speaker_gender"].to_numpy(),
                "label_id": meta.loc[te_idx, "label_id"].to_numpy(),
                "pred_id": res["probs"].argmax(1),
            })
            for c, name in enumerate(CLASSES_4):
                pf[f"p_{name}"] = res["probs"][:, c]
            pred_frames.append(pf)
            weight_rows.append({"seed": seed, "test_session": test_session,
                                **{f"layer_{i}": float(w) for i, w in enumerate(res["layer_weights"])}})
            print(f"  seed {seed} | test Ses{test_session} | WA {m['wa']:.3f} UA {m['ua']:.3f} "
                  f"F1 {m['macro_f1']:.3f} | best ep {res['best_epoch']} | {time.time() - t0:.0f}s", flush=True)

    folds = pd.DataFrame(fold_rows)
    preds = pd.concat(pred_frames, ignore_index=True)
    folds.to_csv(out_dir / "fold_metrics.csv", index=False)
    preds.to_csv(out_dir / "predictions.csv", index=False)
    pd.DataFrame(weight_rows).to_csv(out_dir / "layer_weights.csv", index=False)

    per_seed = folds.groupby("seed")[METRICS].mean()
    pooled = {s: classification_metrics(g["label_id"], g["pred_id"], len(CLASSES_4))
              for s, g in preds.groupby("seed")}
    gender = {
        g: float(np.mean([classification_metrics(d["label_id"], d["pred_id"], 4)["ua"]
                          for _, d in sub.groupby("seed")]))
        for g, sub in preds.groupby("speaker_gender")
    }
    summary = {
        "feature": feature,
        "protocol": "IEMOCAP 4-class (exc->hap), 5-fold LOSO, 10% stratified val from training sessions",
        "seeds": seeds,
        "n_utterances": int(len(meta)),
        "fold_mean": {k: float(folds[k].mean()) for k in METRICS},
        "fold_std": {k: float(folds[k].std(ddof=1)) for k in METRICS},
        "seed_std_of_fold_mean": {k: float(per_seed[k].std(ddof=1)) for k in METRICS},
        "pooled_mean_over_seeds": {k: float(np.mean([p[k] for p in pooled.values()])) for k in METRICS},
        "per_class_recall_pooled": dict(zip(CLASSES_4, np.mean(
            [p["per_class_recall"] for p in pooled.values()], axis=0).round(4).tolist())),
        "confusion_pooled_seed0": pooled[seeds[0]]["confusion"],
        "ua_by_speaker_gender": gender,
        "per_session_ua": folds.groupby("test_session")["ua"].mean().round(4).to_dict(),
        "train_config": cfg.__dict__,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    fm, fs = summary["fold_mean"], summary["fold_std"]
    print(f"--> {feature}: WA {fm['wa']:.3f}+/-{fs['wa']:.3f}  UA {fm['ua']:.3f}+/-{fs['ua']:.3f}  "
          f"macro-F1 {fm['macro_f1']:.3f}+/-{fs['macro_f1']:.3f}  (saved to {out_dir})", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", nargs="+", choices=list(FEATURE_FILES), default=list(FEATURE_FILES))
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    args = ap.parse_args()

    paths = load_paths()
    seeds = args.seeds or load_experiment_config()["seeds_multi_run"]
    meta = pd.read_csv(paths["processed_dir"] / "iemocap_metadata_4class.csv")
    leak = verify_no_speaker_leakage(meta)
    print(f"{len(meta)} utterances, LOSO leakage check passed: {leak['passed']}", flush=True)
    for feature in args.features:
        run(feature, meta, seeds, paths, TrainConfig())


if __name__ == "__main__":
    main()
