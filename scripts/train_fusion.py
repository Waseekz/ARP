"""Face + voice fusion on clean IEMOCAP (4 classes, 5-fold leave-one-session-out, 3 seeds).

Models (same folds, validation speakers, seeds and early-stopping rule as the baselines):
  voice  voice only: wav2vec 2.0 pooled + layer-weighted MLP (the voice baseline, retrained
         here to save each fold model; results must equal results/voice_baseline/wav2vec2)
  face   face only: FER ResNet-50 pooled embedding + MLP (equals results/face_baseline/face_resnet50)
  late   late fusion: weighted average of the voice and face class probabilities; the voice
         weight is chosen per fold on the validation speakers (grid 0, 0.05, ..., 1); when no
         face was seen in an utterance the voice model decides alone
  early  early fusion: voice layer mix + pooled face embedding + "face seen" flag -> one MLP
  mult   MulT cross-modal transformer on the audio token and face frame sequences

Writes results/fusion/<model>/ (fold_metrics.csv, training_history.csv, summary.json,
predictions.csv [git-ignored], checkpoints/ [git-ignored]) and results/fusion/comparison.csv
(all models side by side, with paired fold-by-fold differences against voice only).
Run log: results/fusion/run_log.txt.

Usage:
  python scripts/train_fusion.py --models voice face late early      # minutes
  python scripts/train_fusion.py --models mult                        # ~1 h on the RTX 4050
  python scripts/train_fusion.py --models mult --sessions 1 --seeds 42 --tag smoke   # quick check
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.fusion_inputs import AUDIO_POOL, load_fusion_inputs  # noqa: E402
from src.data.iemocap import CLASSES_4, select_validation_speakers, verify_no_speaker_leakage  # noqa: E402
from src.evaluation.metrics import classification_metrics  # noqa: E402
from src.evaluation.summary import METRICS, prediction_frame, summarise_runs  # noqa: E402
from src.training.fusion_trainer import (MULT_FIT, EarlyBatcher, FitConfig, SequenceBatcher,  # noqa: E402
                                         build_early, build_mult, choose_late_weight, fit_classifier,
                                         fit_stats, late_fuse)
from src.training.pooled_classifier import TrainConfig, train_eval_fold  # noqa: E402
from src.utils.config import load_experiment_config, load_paths  # noqa: E402
from src.utils.run_log import RunLog  # noqa: E402

DESCRIPTIONS = {
    "voice": "voice only: frozen wav2vec 2.0, 13 layers mean+std pooled, layer-weighted MLP",
    "face": "face only: FER2013 ResNet-50 frame embeddings, mean+std pooled, MLP",
    "late": "late fusion: voice-weighted average of voice and face probabilities (weight tuned on "
            "validation speakers per fold); voice alone when no face was seen",
    "early": "early fusion: voice layer mix + pooled face embedding + face-seen flag, one MLP",
    "mult": f"MulT: cross-modal transformer, audio tokens (wav2vec 2.0 layers 6-8, {AUDIO_POOL}-frame "
            "average) <-> face frames (FER ResNet-50), masked mean pooling",
}
BASELINE_DIRS = {"voice": ("voice_baseline", "wav2vec2"), "face": ("face_baseline", "face_resnet50")}


def t(a) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", choices=list(DESCRIPTIONS), required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--sessions", nargs="+", type=int, default=None, help="test sessions (default: all 5)")
    ap.add_argument("--tag", default="", help="suffix for the results folder (e.g. smoke)")
    ap.add_argument("--mult-lr", type=float, default=None, help="override the MulT learning rate (tuning)")
    args = ap.parse_args()
    models = list(dict.fromkeys((["voice", "face"] if "late" in args.models else []) + args.models))

    paths = load_paths()
    exp = load_experiment_config()
    fcfg = exp["models"]["fusion"]
    seeds = args.seeds or exp["seeds_multi_run"]
    root = paths["results_dir"] / ("fusion" + (f"_{args.tag}" if args.tag else ""))
    log = RunLog(root, "IEMOCAP 4-class face + voice fusion (clean data)")
    meta = pd.read_csv(paths["processed_dir"] / "iemocap_metadata_4class.csv")
    leak = verify_no_speaker_leakage(meta)
    sessions = args.sessions or sorted(meta["session"].unique().tolist())
    device = "cuda" if torch.cuda.is_available() else "cpu"
    mult_kw = {"dim": fcfg.get("mult_dim", 64), "heads": fcfg["num_heads"], "layers": fcfg["num_layers"],
               "dropout": fcfg["dropout"], "hidden_dim": fcfg["hidden_dim"]}
    pooled_cfg, early_fit = TrainConfig(), FitConfig()
    mult_fit = MULT_FIT if args.mult_lr is None else FitConfig(**{**MULT_FIT.__dict__, "lr": args.mult_lr})
    log.save_config({"models": {m: DESCRIPTIONS[m] for m in models}, "seeds": seeds, "test_sessions": sessions,
                     "protocol": "5-fold LOSO; validation = 2 held-out training speakers (1 F, 1 M); early "
                                 "stopping on validation UA; class-weighted CE; normalisation from training rows",
                     "pooled_train_config": pooled_cfg.__dict__, "early_fit": early_fit.__dict__,
                     "mult_fit": mult_fit.__dict__, "mult_model": mult_kw, "audio_tokens_per_s": 50 / AUDIO_POOL,
                     "late_weight_grid": "0, 0.05, ..., 1 (voice weight)"})
    log(f"{len(meta)} utterances, leakage check passed: {leak['passed']} | models {models} | seeds {seeds}")

    t0 = time.time()
    data = load_fusion_inputs(meta["utterance_id"], paths["processed_dir"] / "features",
                              sequences="mult" in models)
    has_face = data.face_frames_n > 0
    log(f"inputs loaded in {time.time() - t0:.0f}s | voice {data.voice_pooled.shape} | face {data.face_pooled.shape} | "
        f"utterances without a face {int((~has_face).sum())}"
        + (f" | audio tokens {data.audio_seq.shape} | face frames {data.video_seq.shape}" if data.audio_seq is not None else ""))
    y = meta["label_id"].to_numpy()

    rows = {m: {"folds": [], "preds": [], "hist": []} for m in models}
    for m in models:
        (root / m / "checkpoints").mkdir(parents=True, exist_ok=True)

    for seed in seeds:
        for ts in sessions:
            tr = meta.index[meta["session"] != ts].to_numpy()
            te = meta.index[meta["session"] == ts].to_numpy()
            val_spk = select_validation_speakers(sorted(meta.loc[tr, "session"].unique()), seed, ts)
            vmask = meta.loc[tr, "speaker_id"].isin(val_spk).to_numpy()
            idx_tr, idx_val = tr[~vmask], tr[vmask]
            base = {"seed": seed, "test_session": ts, "val_speakers": "+".join(val_spk)}
            res = {}
            for m in models:
                t1 = time.time()
                ckpt = {"model": m, "description": DESCRIPTIONS[m], **base}
                if m in ("voice", "face"):
                    x = data.voice_pooled if m == "voice" else data.face_pooled[:, None, :]
                    r = train_eval_fold(x[tr], y[tr], x[te], y[te], len(CLASSES_4), seed, pooled_cfg,
                                        device, val_mask=vmask)
                    ckpt.update({"kind": "pooled_mlp", "state_dict": r["state_dict"], "norm_mu": t(r["norm_mu"]),
                                 "norm_sd": t(r["norm_sd"]), "num_layers": int(x.shape[1]), "in_dim": int(x.shape[2]),
                                 "hidden_dim": pooled_cfg.hidden_dim, "dropout": pooled_cfg.dropout})
                    extra = {}
                elif m == "late":
                    pv, pf = res["voice"]["val_probs"], res["face"]["val_probs"]
                    w, val_ua = choose_late_weight(pv, pf, has_face[idx_val], y[idx_val], len(CLASSES_4))
                    probs = late_fuse(res["voice"]["probs"], res["face"]["probs"], has_face[te], w)
                    r = {"metrics": classification_metrics(y[te], probs.argmax(1), len(CLASSES_4)), "probs": probs,
                         "val_ua": val_ua, "best_epoch": -1, "history": [], "n_train": len(idx_tr), "n_val": len(idx_val)}
                    ckpt.update({"kind": "late", "w_voice": w})
                    extra = {"w_voice": w}
                elif m == "early":
                    st = fit_stats(data, idx_tr, sequences=False)
                    batcher = EarlyBatcher(data, st, device)
                    r = fit_classifier(build_early(data, len(CLASSES_4), fcfg["hidden_dim"], fcfg["dropout"]),
                                       batcher, y, idx_tr, idx_val, te, len(CLASSES_4), seed, early_fit, device)
                    ckpt.update({"kind": "early", "state_dict": r["state_dict"],
                                 **{k: t(v) for k, v in st.items()},
                                 "hidden_dim": fcfg["hidden_dim"], "dropout": fcfg["dropout"]})
                    extra = {"voice_layer_weight_peak": int(np.argmax(r["model"].layer_weights().detach().cpu().numpy()))}
                    del batcher
                else:  # mult
                    st = fit_stats(data, idx_tr, sequences=True)
                    batcher = SequenceBatcher(data, st, device)
                    r = fit_classifier(build_mult(data, len(CLASSES_4), **mult_kw), batcher, y, idx_tr, idx_val, te,
                                       len(CLASSES_4), seed, mult_fit, device)
                    ckpt.update({"kind": "mult", "state_dict": r["state_dict"],
                                 **{k: t(v) for k, v in st.items() if k.startswith(("audio", "video"))},
                                 "model_kwargs": mult_kw, "audio_pool": AUDIO_POOL})
                    extra = {}
                    del batcher
                    torch.cuda.empty_cache()
                res[m] = r
                torch.save(ckpt, root / m / "checkpoints" / f"ses{ts}_seed{seed}.pt")
                mt = r["metrics"]
                rows[m]["folds"].append({**base, **{k: mt[k] for k in METRICS}, "val_ua": r["val_ua"],
                                         "best_epoch": r["best_epoch"], "epochs_run": len(r["history"]),
                                         "n_train": r["n_train"], "n_val": r["n_val"], "n_test": mt["n"], **extra})
                rows[m]["hist"] += [{**base, **h} for h in r["history"]]
                rows[m]["preds"].append(prediction_frame(meta.loc[te], r["probs"], CLASSES_4, seed=seed, test_session=ts))
                log(f"{m:5s} | seed {seed} | test Ses{ts} | WA {mt['wa']:.3f} UA {mt['ua']:.3f} F1 {mt['macro_f1']:.3f} | "
                    f"val UA {r['val_ua']:.3f} | best epoch {r['best_epoch']} of {len(r['history'])}"
                    + (f" | voice weight {extra['w_voice']:.2f}" if "w_voice" in extra else "")
                    + f" | {time.time() - t1:.0f}s")

    for m in models:
        out = root / m
        folds, preds = pd.DataFrame(rows[m]["folds"]), pd.concat(rows[m]["preds"], ignore_index=True)
        folds.to_csv(out / "fold_metrics.csv", index=False)
        preds.to_csv(out / "predictions.csv", index=False)
        if rows[m]["hist"]:
            pd.DataFrame(rows[m]["hist"]).to_csv(out / "training_history.csv", index=False)
        summary = {"model": m, "description": DESCRIPTIONS[m],
                   "protocol": "IEMOCAP 4-class (exc->hap), 5-fold LOSO; validation = 2 held-out training speakers",
                   **summarise_runs(folds, preds, CLASSES_4)}
        if m == "late":
            summary["voice_weight_mean"] = float(folds["w_voice"].mean())
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
        fm, fs = summary["fold_mean"], summary["fold_std"]
        log(f"RESULT {m}: WA {fm['wa']:.3f}+/-{fs['wa']:.3f}  UA {fm['ua']:.3f}+/-{fs['ua']:.3f}  "
            f"macro-F1 {fm['macro_f1']:.3f}+/-{fs['macro_f1']:.3f}")
        if m in BASELINE_DIRS and not args.tag:   # retrained unimodal models must reproduce the baselines
            b = pd.read_csv(paths["results_dir"] / BASELINE_DIRS[m][0] / BASELINE_DIRS[m][1] / "fold_metrics.csv")
            j = folds.merge(b, on=["seed", "test_session"], suffixes=("", "_baseline"))
            log(f"CHECK {m} vs {'/'.join(BASELINE_DIRS[m])}: {len(j)} fold runs matched, "
                f"max |UA difference| {np.abs(j['ua'] - j['ua_baseline']).max():.6f}")

    write_comparison(root, log)
    log.close()


def write_comparison(root: Path, log: RunLog) -> None:
    """One row per model found in results/fusion/, with paired fold-by-fold UA differences vs voice only."""
    order = ["voice", "face", "late", "early", "mult"]
    found = [m for m in order if (root / m / "summary.json").exists()]
    if "voice" not in found:
        return
    voice = pd.read_csv(root / "voice" / "fold_metrics.csv")
    rows = []
    for m in found:
        s = json.loads((root / m / "summary.json").read_text())
        f = pd.read_csv(root / m / "fold_metrics.csv").merge(voice, on=["seed", "test_session"], suffixes=("", "_v"))
        d = f["ua"] - f["ua_v"]
        rows.append({"model": m, "ua": s["fold_mean"]["ua"], "ua_std": s["fold_std"]["ua"], "wa": s["fold_mean"]["wa"],
                     "macro_f1": s["fold_mean"]["macro_f1"], "pooled_ua": s["pooled_mean_over_seeds"]["ua"],
                     **{f"recall_{c}": s["per_class_recall_pooled"][c] for c in CLASSES_4},
                     "val_test_ua_gap": s["val_test_ua_gap"], "ua_minus_voice": float(d.mean()),
                     "fold_runs_better_than_voice": f"{int((d > 0).sum())}/{len(d)}", "description": s["description"]})
    df = pd.DataFrame(rows)
    df.to_csv(root / "comparison.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        log("comparison (fold-mean UA; paired difference vs voice only over the same seed x fold runs):\n"
            + df.drop(columns=["description"]).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
