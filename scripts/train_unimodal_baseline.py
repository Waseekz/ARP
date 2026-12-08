"""Unimodal (voice-only or face-only) IEMOCAP 4-class baselines, 5-fold leave-one-session-out.

Runs every seed in configs/experiment.yaml (seeds_multi_run) for each feature set and
writes to results/<voice|face>_baseline/<feature>/:
  run_log.txt           timestamped console log of the run
  config.json           settings, command, git commit, package versions, GPU
  training_history.csv  per-epoch train loss and validation WA/UA/F1 for every (seed, fold)
  fold_metrics.csv      test metrics, one row per (seed, test session)
  layer_weights.csv     learned layer mix per (seed, fold) (wav2vec2 only; 1 layer otherwise)
  summary.json          mean +/- std over folds and pooled metrics over all 5,531 utterances
  predictions.csv       per-utterance predictions and probabilities (git-ignored: carries
                        IEMOCAP labels; used later for McNemar / bootstrap tests)

Usage:
  python scripts/train_unimodal_baseline.py --features wav2vec2 egemaps
  python scripts/train_unimodal_baseline.py --features face_resnet50 face_ferprobs
  python scripts/train_unimodal_baseline.py --features wav2vec2 --val-protocol random   # old protocol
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

from src.data.iemocap import (CLASSES_4, iter_loso_folds, select_validation_speakers,  # noqa: E402
                              verify_no_speaker_leakage)
from src.evaluation.metrics import classification_metrics  # noqa: E402
from src.training.pooled_classifier import TrainConfig, train_eval_fold  # noqa: E402
from src.utils.config import load_experiment_config, load_paths  # noqa: E402
from src.utils.run_log import RunLog  # noqa: E402

# feature name -> (file in data/processed/features, results group, description)
FEATURES = {
    "wav2vec2": ("iemocap_wav2vec2_base_pooled.npz", "voice_baseline",
                 "frozen wav2vec2-base, 13 layers, mean+std pooled over time"),
    "egemaps": ("iemocap_egemaps_v02.npz", "voice_baseline",
                "openSMILE eGeMAPSv02 functionals (88)"),
    "face_resnet50": ("iemocap_face_resnet50_pooled.npz", "face_baseline",
                      "FER2013-fine-tuned ResNet-50 frame embeddings, mean+std pooled over frames"),
    "face_ferprobs": ("iemocap_face_ferprobs_pooled.npz", "face_baseline",
                      "7 FER2013 expression probabilities per frame, mean+std pooled over frames (14)"),
}
METRICS = ["wa", "ua", "macro_f1", "weighted_f1"]


def load_aligned(meta: pd.DataFrame, npz_path: Path) -> np.ndarray:
    data = np.load(npz_path, allow_pickle=False)
    pos = {u: i for i, u in enumerate(data["utterance_ids"].tolist())}
    missing = [u for u in meta["utterance_id"] if u not in pos]
    if missing:
        raise KeyError(f"{len(missing)} utterances missing from {npz_path.name}, e.g. {missing[:3]}")
    return data["features"][[pos[u] for u in meta["utterance_id"]]]


VAL_PROTOCOLS = {
    "speaker": "2 held-out training speakers (1 female, 1 male, different sessions) as validation",
    "random": "10% class-stratified random split of the training sessions as validation (pre-2026-12-08)",
}


def run(feature: str, meta: pd.DataFrame, seeds: list[int], paths: dict, cfg: TrainConfig,
        val_protocol: str = "speaker") -> dict:
    fname, group, desc = FEATURES[feature]
    out_dir = paths["results_dir"] / group / (feature if val_protocol == "speaker" else f"{feature}__random_val")
    log = RunLog(out_dir, f"IEMOCAP 4-class LOSO baseline: {feature} ({desc})")
    x_all = load_aligned(meta, paths["processed_dir"] / "features" / fname)
    log.save_config({"feature": feature, "feature_file": fname, "description": desc,
                     "feature_shape": list(x_all.shape), "seeds": seeds, "train_config": cfg.__dict__,
                     "val_protocol": val_protocol,
                     "protocol": f"5-fold LOSO; {VAL_PROTOCOLS[val_protocol]}; "
                                 "early stopping on val UA; class-weighted CE"})
    log(f"features {x_all.shape} | {len(meta)} utterances | seeds {seeds}")

    fold_rows, pred_frames, weight_rows, hist_rows = [], [], [], []
    for seed in seeds:
        for test_session, _, _ in iter_loso_folds(meta):
            t0 = time.time()
            tr_idx = meta.index[meta["session"] != test_session].to_numpy()
            te_idx = meta.index[meta["session"] == test_session].to_numpy()
            assert set(meta.loc[tr_idx, "speaker_id"]).isdisjoint(meta.loc[te_idx, "speaker_id"])
            val_mask, val_speakers = None, []
            if val_protocol == "speaker":
                val_speakers = select_validation_speakers(
                    sorted(meta.loc[tr_idx, "session"].unique()), seed, test_session)
                val_mask = meta.loc[tr_idx, "speaker_id"].isin(val_speakers).to_numpy()
            res = train_eval_fold(
                x_all[tr_idx], meta.loc[tr_idx, "label_id"].to_numpy(),
                x_all[te_idx], meta.loc[te_idx, "label_id"].to_numpy(),
                num_classes=len(CLASSES_4), seed=seed, cfg=cfg, val_mask=val_mask,
            )
            m = res["metrics"]
            fold_rows.append({"seed": seed, "test_session": test_session,
                              "val_speakers": "+".join(val_speakers) or "random 10%",
                              **{k: m[k] for k in METRICS}, "val_ua": res["val_ua"],
                              "best_epoch": res["best_epoch"], "epochs_run": len(res["history"]),
                              "n_train": res["n_train"], "n_val": res["n_val"], "n_test": m["n"]})
            hist_rows += [{"seed": seed, "test_session": test_session, **h} for h in res["history"]]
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
            log(f"seed {seed} | test Ses{test_session} | val {'+'.join(val_speakers) or 'random'} | "
                f"WA {m['wa']:.3f} UA {m['ua']:.3f} "
                f"F1 {m['macro_f1']:.3f} | val UA {res['val_ua']:.3f} | best epoch {res['best_epoch']} "
                f"of {len(res['history'])} | {time.time() - t0:.0f}s")

    folds = pd.DataFrame(fold_rows)
    preds = pd.concat(pred_frames, ignore_index=True)
    folds.to_csv(out_dir / "fold_metrics.csv", index=False)
    preds.to_csv(out_dir / "predictions.csv", index=False)
    pd.DataFrame(hist_rows).to_csv(out_dir / "training_history.csv", index=False)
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
        "description": desc,
        "protocol": f"IEMOCAP 4-class (exc->hap), 5-fold LOSO; {VAL_PROTOCOLS[val_protocol]}",
        "val_protocol": val_protocol,
        "val_test_ua_gap": float(folds["val_ua"].mean() - folds["ua"].mean()),
        "seeds": seeds,
        "n_utterances": int(len(meta)),
        "fold_mean": {k: float(folds[k].mean()) for k in METRICS},
        "fold_std": {k: float(folds[k].std(ddof=1)) for k in METRICS},
        "seed_std_of_fold_mean": {k: float(per_seed[k].std(ddof=1)) for k in METRICS},
        "pooled_mean_over_seeds": {k: float(np.mean([p[k] for p in pooled.values()])) for k in METRICS},
        "per_class_recall_pooled": dict(zip(CLASSES_4, np.mean(
            [p["per_class_recall"] for p in pooled.values()], axis=0).round(4).tolist())),
        "confusion_pooled_first_seed": {"rows=true, cols=pred": list(CLASSES_4),
                                        "matrix": pooled[seeds[0]]["confusion"]},
        "ua_by_speaker_gender": gender,
        "per_session_ua": folds.groupby("test_session")["ua"].mean().round(4).to_dict(),
        "train_config": cfg.__dict__,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    fm, fs = summary["fold_mean"], summary["fold_std"]
    log(f"RESULT {feature}: WA {fm['wa']:.3f}+/-{fs['wa']:.3f}  UA {fm['ua']:.3f}+/-{fs['ua']:.3f}  "
        f"macro-F1 {fm['macro_f1']:.3f}+/-{fs['macro_f1']:.3f}  -> {out_dir}")
    log.close()
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", nargs="+", choices=list(FEATURES), required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--val-protocol", choices=list(VAL_PROTOCOLS), default="speaker",
                    help="how the early-stopping validation set is chosen (default: held-out speakers)")
    args = ap.parse_args()

    paths = load_paths()
    seeds = args.seeds or load_experiment_config()["seeds_multi_run"]
    meta = pd.read_csv(paths["processed_dir"] / "iemocap_metadata_4class.csv")
    leak = verify_no_speaker_leakage(meta)
    print(f"{len(meta)} utterances, LOSO leakage check passed: {leak['passed']}", flush=True)
    for feature in args.features:
        run(feature, meta, seeds, paths, TrainConfig(), args.val_protocol)


if __name__ == "__main__":
    main()
