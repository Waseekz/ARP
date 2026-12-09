"""Test every saved fold model on every telehealth degradation (no retraining).

The models are the ones trained on clean data by scripts/train_fusion.py (5 test sessions x
3 seeds per model). Each is run on its own test session with one modality damaged and the
other clean:
  clean                    original clean features (must reproduce the training results)
  video_pipeline_control   video re-run through the degradation pipeline with no damage
                           (reference for the video conditions; see docs/EXPERIMENT_LOG.md)
  <audio condition>_L<n>   damaged audio + clean video
  <video condition>_L<n>   clean audio + damaged video
Damaged inputs come from scripts/extract_degraded_features.py.

Writes results/degraded_eval/:
  run_log.txt, config.json
  fold_metrics.csv     one row per (model, condition, level, seed, test session)
  summary.csv          per (model, condition, level): UA/WA/F1 mean +/- SD over the 15 runs,
                       UA drop from clean (paired, points and % of clean), runs worse than clean
  ua_table.csv         UA per condition-level (rows) x model (columns)
  robustness.csv       per model: clean UA, mean UA over the damaged audio / video conditions,
                       missing modalities, worst case, and how often a fusion model falls
                       below the better single-modality model
  predictions.npz      class probabilities for every utterance (git-ignored: IEMOCAP labels)

Usage:
  python scripts/evaluate_degraded.py                 # all models, all conditions (~15 min)
  python scripts/evaluate_degraded.py --conditions clean background_noise_L3
  python scripts/evaluate_degraded.py --summarise-only   # rebuild the tables from fold_metrics.csv
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.fusion_inputs import load_fusion_inputs  # noqa: E402
from src.data.iemocap import CLASSES_4  # noqa: E402
from src.degradation.protocol import all_condition_levels, conditions, describe  # noqa: E402
from src.evaluation.metrics import classification_metrics  # noqa: E402
from src.evaluation.summary import METRICS  # noqa: E402
from src.models.fusion import EarlyFusion, MulT  # noqa: E402
from src.models.voice import LayerWeightedMLP  # noqa: E402
from src.training.fusion_trainer import EarlyBatcher, SequenceBatcher, late_fuse  # noqa: E402
from src.utils.config import load_experiment_config, load_paths  # noqa: E402
from src.utils.run_log import RunLog  # noqa: E402

MODELS = ["voice", "face", "late", "early", "mult"]
K = len(CLASSES_4)


def condition_plan() -> list[dict]:
    plan = [{"name": "clean", "modality": "none", "condition": "clean", "level": 0, "audio": "clean",
             "video": "clean", "setting": "original clean features"},
            {"name": "video_pipeline_control", "modality": "video", "condition": "video_pipeline_control",
             "level": 0, "audio": "clean", "video": "clean_L0",
             "setting": "video through the degradation pipeline, no damage"}]
    for c, lv in all_condition_levels():
        mod = conditions()[c].modality
        name = f"{c}_L{lv}"
        plan.append({"name": name, "modality": mod, "condition": c, "level": lv,
                     "audio": name if mod == "audio" else "clean", "video": name if mod == "video" else "clean",
                     "setting": describe(c, lv)})
    return plan


def np_stats(ck: dict, prefix: tuple[str, ...]) -> dict:
    return {k: v.numpy() for k, v in ck.items() if k.startswith(prefix) and torch.is_tensor(v)}


def load_models(root: Path, seeds, sessions, device: str) -> dict:
    """{(model, seed, session): (checkpoint dict, nn.Module or None)}"""
    out = {}
    for m in MODELS:
        for seed in seeds:
            for ses in sessions:
                ck = torch.load(root / m / "checkpoints" / f"ses{ses}_seed{seed}.pt", map_location="cpu",
                                weights_only=True)
                if ck["kind"] == "pooled_mlp":
                    net = LayerWeightedMLP(ck["num_layers"], ck["in_dim"], K, ck["hidden_dim"], ck["dropout"])
                elif ck["kind"] == "early":
                    net = EarlyFusion(ck["voice_mu"].shape[0], ck["voice_mu"].shape[1], ck["face_mu"].shape[0], K,
                                      ck["hidden_dim"], ck["dropout"])
                elif ck["kind"] == "mult":
                    net = MulT(ck["audio_mu"].shape[0], ck["video_mu"].shape[0], K, **ck["model_kwargs"])
                else:
                    net = None
                if net is not None:
                    net.load_state_dict(ck["state_dict"])
                    net = net.to(device).eval()
                out[(m, seed, ses)] = (ck, net)
    return out


@torch.no_grad()
def predict_rows(net, batcher, rows: np.ndarray, batch: int = 256) -> np.ndarray:
    return np.concatenate([torch.softmax(batcher(net, rows[i:i + batch]), -1).float().cpu().numpy()
                           for i in range(0, len(rows), batch)])


@torch.no_grad()
def predict_pooled(net, ck: dict, x: np.ndarray, device: str) -> np.ndarray:
    """Same arithmetic as src/training/pooled_classifier.py at test time."""
    xs = (x.astype(np.float32) - ck["norm_mu"].numpy()) / ck["norm_sd"].numpy()
    return torch.softmax(net(torch.from_numpy(xs).to(device)), -1).cpu().numpy()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--conditions", nargs="+", default=None, help="subset of condition names (default: all)")
    ap.add_argument("--summarise-only", action="store_true", help="only rebuild the tables from fold_metrics.csv")
    args = ap.parse_args()
    if args.summarise_only:
        out_dir = load_paths()["results_dir"] / "degraded_eval"
        write_tables(pd.read_csv(out_dir / "fold_metrics.csv"), condition_plan(), out_dir, print)
        return

    paths = load_paths()
    feat = paths["processed_dir"] / "features"
    fusion_root = paths["results_dir"] / "fusion"
    out_dir = paths["results_dir"] / "degraded_eval"
    log = RunLog(out_dir, "Clean-trained models tested on telehealth degradations (IEMOCAP 4-class)")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    seeds = load_experiment_config()["seeds_multi_run"]
    meta = pd.read_csv(paths["processed_dir"] / "iemocap_metadata_4class.csv")
    sessions = sorted(meta["session"].unique().tolist())
    y = meta["label_id"].to_numpy()
    plan = condition_plan()
    if args.conditions:
        plan = [p for p in plan if p["name"] in set(args.conditions)]
    log.save_config({"models": MODELS, "model_source": str(fusion_root), "seeds": seeds, "test_sessions": sessions,
                     "conditions": [{k: p[k] for k in ("name", "audio", "video", "setting")} for p in plan],
                     "rule": "one modality damaged, the other clean; models trained on clean data only"})
    models = load_models(fusion_root, seeds, sessions, device)
    log(f"loaded {len(models)} fold models ({len(MODELS)} models x {len(seeds)} seeds x {len(sessions)} sessions) | "
        f"{len(plan)} conditions")

    probs = np.zeros((len(MODELS), len(plan), len(seeds), len(meta), K), dtype=np.float16)
    rows = []
    for ci, p in enumerate(plan):
        t0 = time.time()
        data = load_fusion_inputs(meta["utterance_id"], feat, audio=p["audio"], video=p["video"], sequences=True)
        has_face = data.face_frames_n > 0
        any_ck = models[("early", seeds[0], sessions[0])][0]
        early_b = EarlyBatcher(data, np_stats(any_ck, ("voice", "face")), device)
        seq_b = SequenceBatcher(data, np_stats(models[("mult", seeds[0], sessions[0])][0], ("audio", "video")), device)
        for si, seed in enumerate(seeds):
            for ses in sessions:
                te = meta.index[meta["session"] == ses].to_numpy()
                out = {}
                ck, net = models[("voice", seed, ses)]
                out["voice"] = predict_pooled(net, ck, data.voice_pooled[te], device)
                ck, net = models[("face", seed, ses)]
                out["face"] = predict_pooled(net, ck, data.face_pooled[te][:, None, :], device)
                ck, _ = models[("late", seed, ses)]
                out["late"] = late_fuse(out["voice"], out["face"], has_face[te], ck["w_voice"])
                ck, net = models[("early", seed, ses)]
                early_b.set_stats(np_stats(ck, ("voice", "face")))
                out["early"] = predict_rows(net, early_b, te)
                ck, net = models[("mult", seed, ses)]
                seq_b.set_stats(np_stats(ck, ("audio", "video")))
                out["mult"] = predict_rows(net, seq_b, te)
                for mi, m in enumerate(MODELS):
                    probs[mi, ci, si, te] = out[m]
                    mt = classification_metrics(y[te], out[m].argmax(1), K)
                    rows.append({"model": m, "condition": p["condition"], "level": p["level"], "modality": p["modality"],
                                 "name": p["name"], "seed": seed, "test_session": ses,
                                 **{k: mt[k] for k in METRICS}, "n": mt["n"],
                                 "utterances_without_face": int((~has_face[te]).sum())})
        del early_b, seq_b, data
        torch.cuda.empty_cache()
        cur = pd.DataFrame([r for r in rows if r["name"] == p["name"]]).groupby("model")["ua"].mean()
        log(f"{p['name']:28s} | " + "  ".join(f"{m} {cur[m] * 100:5.1f}" for m in MODELS) + f" | {time.time() - t0:.0f}s")

    folds = pd.DataFrame(rows)
    folds.to_csv(out_dir / "fold_metrics.csv", index=False)
    np.savez_compressed(out_dir / "predictions.npz", probs=probs, labels=y, models=np.array(MODELS),
                        conditions=np.array([p["name"] for p in plan]), seeds=np.array(seeds),
                        utterance_ids=meta["utterance_id"].to_numpy().astype(str))

    # checks: clean must reproduce the training results exactly
    if "clean" in set(folds["name"]):
        for m in MODELS:
            tr = pd.read_csv(fusion_root / m / "fold_metrics.csv")
            j = folds[(folds["name"] == "clean") & (folds["model"] == m)].merge(tr, on=["seed", "test_session"],
                                                                                  suffixes=("", "_train"))
            log(f"CHECK clean {m}: {len(j)} runs, max |UA - training UA| {np.abs(j['ua'] - j['ua_train']).max():.6f}")

    write_tables(folds, plan, out_dir, log)
    log(f"RESULT {len(folds)} evaluations -> {out_dir}")
    log.close()


def write_tables(folds: pd.DataFrame, plan: list[dict], out_dir: Path, log) -> None:
    summary = summarise(folds, plan)
    summary.to_csv(out_dir / "summary.csv", index=False)
    table = summary.pivot_table(index=["modality", "name"], columns="model", values="ua_mean", sort=False)[MODELS]
    table.to_csv(out_dir / "ua_table.csv")
    rob = robustness(summary)
    rob.to_csv(out_dir / "robustness.csv")
    with pd.option_context("display.width", 200, "display.max_rows", 100):
        log("UA (%) per condition, mean of 15 runs:\n" + (table * 100).round(1).to_string())
        log("robustness summary (UA %, counts of condition-levels):\n" + rob.round(1).to_string())


def robustness(summary: pd.DataFrame) -> pd.DataFrame:
    """Per model: clean UA, mean UA over the graded audio / video conditions, missing modalities,
    worst case, and how often a fusion model falls below the better single-modality model."""
    u = summary.pivot_table(index="name", columns="model", values="ua_mean", sort=False)[MODELS] * 100
    kind = summary.drop_duplicates("name").set_index("name")[["modality", "condition"]]
    damaged = [n for n in u.index if n not in ("clean", "video_pipeline_control")]
    graded = [n for n in damaged if kind.loc[n, "condition"] not in ("voice_missing", "face_missing")]
    audio = [n for n in graded if kind.loc[n, "modality"] == "audio"]
    video = [n for n in graded if kind.loc[n, "modality"] == "video"]
    best_single = u.loc[damaged, ["voice", "face"]].max(axis=1)
    winner = u.loc[damaged].idxmax(axis=1)
    return pd.DataFrame({
        "clean": u.loc["clean"],
        f"mean_audio_damaged_{len(audio)}": u.loc[audio].mean(),
        f"mean_video_damaged_{len(video)}": u.loc[video].mean(),
        f"mean_all_graded_{len(graded)}": u.loc[graded].mean(),
        "voice_missing": u.loc["voice_missing_L1"],
        "face_missing": u.loc["face_missing_L1"],
        "worst": u.loc[damaged].min(),
        f"below_best_single_modality_of_{len(damaged)}": pd.Series(
            {m: float((u.loc[damaged, m] < best_single).sum()) for m in ("late", "early", "mult")}),
        f"best_model_of_{len(damaged)}": pd.Series({m: float((winner == m).sum()) for m in MODELS}),
    }).loc[MODELS]


def summarise(folds: pd.DataFrame, plan: list[dict]) -> pd.DataFrame:
    clean = folds[folds["name"] == "clean"][["model", "seed", "test_session", "ua"]].rename(columns={"ua": "ua_clean"})
    settings = {p["name"]: p["setting"] for p in plan}
    out = []
    for (m, name), g in folds.groupby(["model", "name"], sort=False):
        row = {"model": m, "name": name, "modality": g["modality"].iloc[0], "condition": g["condition"].iloc[0],
               "level": int(g["level"].iloc[0]), "setting": settings[name],
               "ua_mean": g["ua"].mean(), "ua_std": g["ua"].std(ddof=1), "wa_mean": g["wa"].mean(),
               "macro_f1_mean": g["macro_f1"].mean()}
        if len(clean):
            j = g.merge(clean, on=["model", "seed", "test_session"])
            drop = (j["ua_clean"] - j["ua"]) * 100
            row.update({"ua_drop_points": drop.mean(), "ua_drop_pct_of_clean": 100 * drop.mean() / (j["ua_clean"].mean() * 100),
                        "runs_worse_than_clean": f"{int((drop > 0).sum())}/{len(drop)}"})
        out.append(row)
    return pd.DataFrame(out)


if __name__ == "__main__":
    main()
