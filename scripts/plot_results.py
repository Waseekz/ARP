"""Turn the logged results into report-ready figures (PNG) in results/figures/.

Reads only the run records in results/ (no datasets needed), so the figures can be
regenerated any time after a run:
  fer_training_curves.png     face encoder: train vs PublicTest accuracy, and train loss, per epoch
  fer_confusion.png           face encoder: 7-class confusion matrix on FER2013 PrivateTest (%)
  baseline_ua_by_session.png  unimodal baselines: UA per held-out session (mean of 3 seeds)
  baseline_confusions.png     unimodal baselines: row-normalised confusion matrices (%)
  wav2vec2_layer_weights.png  learned wav2vec 2.0 layer mix (mean over 15 fold-runs)
  fusion_comparison.png       clean UA of voice, face, late, early and MulT fusion, and each
                              model's paired gain over voice only (15 fold-runs)
  degraded_ua_curves.png      UA of every model as each telehealth degradation gets worse,
                              and with one modality missing (clean-trained models)

Usage:
  python scripts/plot_results.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils.config import load_paths  # noqa: E402

# Validated reference palette (categorical slots 1-3 pass all-pairs CVD checks), light mode
SERIES = ["#257de0", "#f47230", "#00b894"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE_RAMP = LinearSegmentedColormap.from_list(
    "blue_seq", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#0f4a96"])
CLASSES_4 = ["neutral", "happy", "angry", "sad"]
BASELINES = [("voice_baseline", "wav2vec2", "Voice: wav2vec 2.0"),
             ("voice_baseline", "egemaps", "Voice: eGeMAPS"),
             ("face_baseline", "face_resnet50", "Face: ResNet-50 (FER2013)")]

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10, "text.color": INK,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK, "axes.titlesize": 11,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "xtick.color": INK2, "ytick.color": INK2,
    "legend.frameon": False, "legend.labelcolor": INK2, "figure.dpi": 150, "savefig.bbox": "tight",
})


def fer_curves(res: Path, out: Path) -> None:
    path = res / "face_encoder" / "training_history.csv"
    if not path.exists():
        return
    h = pd.read_csv(path)
    best = h.loc[h["val_acc"].idxmax()]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.6))
    for col, name, color in (("train_acc", "Training (augmented)", SERIES[0]),
                             ("val_acc", "PublicTest (validation)", SERIES[1])):
        a.plot(h["epoch"], h[col] * 100, color=color, lw=2, marker="o", ms=4, label=name)
        a.annotate(name.split(" ")[0], (h["epoch"].iloc[-1], h[col].iloc[-1] * 100), xytext=(6, 0),
                   textcoords="offset points", va="center", color=INK2, fontsize=9)
    a.scatter([best["epoch"]], [best["val_acc"] * 100], s=80, facecolor="none", edgecolor=INK, zorder=5)
    a.annotate(f"best: epoch {int(best['epoch'])}, {best['val_acc'] * 100:.1f}%",
               (best["epoch"], best["val_acc"] * 100), xytext=(0, -18), textcoords="offset points",
               ha="center", color=INK, fontsize=9)
    a.set(title="Face encoder accuracy per epoch", xlabel="Epoch", ylabel="Accuracy (%)",
          xlim=(0.5, h["epoch"].iloc[-1] + max(2.5, len(h) * 0.18)))
    a.legend(loc="lower right")
    b.plot(h["epoch"], h["train_loss"], color=SERIES[0], lw=2, marker="o", ms=4)
    b.set(title="Training loss (label-smoothed cross-entropy)", xlabel="Epoch", ylabel="Loss")
    fig.savefig(out / "fer_training_curves.png")
    plt.close(fig)


def fer_confusion(res: Path, out: Path) -> None:
    path = res / "face_encoder" / "test_metrics.json"
    if not path.exists():
        return
    t = json.loads(path.read_text())
    pt = t["private_test_official"]
    classes = t["classes"]
    cm = np.array(pt["confusion (rows=true, cols=pred)"], dtype=float)
    pct = cm / cm.sum(axis=1, keepdims=True) * 100
    n = len(classes)
    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    ax.imshow(pct, cmap=BLUE_RAMP, vmin=0, vmax=100)
    for r in range(n):
        for c in range(n):
            ax.text(c, r, f"{pct[r, c]:.0f}", ha="center", va="center", fontsize=9,
                    color="#ffffff" if pct[r, c] > 55 else INK)
    ylabels = [f"{name} (n={int(cm[i].sum())})" for i, name in enumerate(classes)]
    ax.set(title=f"Face encoder on FER2013 PrivateTest, % of each true class\n"
                 f"accuracy {pt['wa'] * 100:.1f}%, macro-F1 {pt['macro_f1'] * 100:.1f}% "
                 f"(best epoch {t['best_epoch']})",
           xticks=range(n), yticks=range(n), xticklabels=classes, yticklabels=ylabels,
           xlabel="Predicted", ylabel="True class")
    ax.tick_params(axis="x", labelrotation=30)
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.savefig(out / "fer_confusion.png")
    plt.close(fig)


def available(res: Path):
    return [(g, f, n) for g, f, n in BASELINES if (res / g / f / "summary.json").exists()]


def ua_by_session(res: Path, out: Path) -> None:
    runs = available(res)
    if not runs:
        return
    fig, ax = plt.subplots(figsize=(9, 3.8))
    width = 0.8 / len(runs)
    sessions = np.arange(1, 6)
    for i, (g, f, name) in enumerate(runs):
        fm = pd.read_csv(res / g / f / "fold_metrics.csv")
        ua = fm.groupby("test_session")["ua"].mean().reindex(sessions) * 100
        mean = json.loads((res / g / f / "summary.json").read_text())["fold_mean"]["ua"] * 100
        ax.bar(sessions + (i - (len(runs) - 1) / 2) * width, ua, width=width * 0.92, color=SERIES[i],
               label=f"{name} (mean {mean:.1f}%)")
    ax.axhline(25, color=AXIS, lw=1)
    ax.text(1.005, 25, "chance\n(25%)", transform=ax.get_yaxis_transform(), ha="left", va="center",
            color=INK2, fontsize=8)
    ax.set(title="Unweighted accuracy (UA) on each held-out IEMOCAP session (mean of 3 seeds)",
           xlabel="Test session (both speakers unseen in training)", ylabel="UA (%)",
           xticks=sessions, ylim=(0, 100))
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", ncols=len(runs), fontsize=8.5)
    fig.savefig(out / "baseline_ua_by_session.png")
    plt.close(fig)


def confusions(res: Path, out: Path) -> None:
    runs = available(res)
    if not runs:
        return
    fig, axes = plt.subplots(1, len(runs), figsize=(3.9 * len(runs), 3.8), squeeze=False,
                             gridspec_kw={"wspace": 0.35})
    for k, (ax, (g, f, name)) in enumerate(zip(axes[0], runs)):
        s = json.loads((res / g / f / "summary.json").read_text())
        cm = s.get("confusion_pooled_first_seed", s.get("confusion_pooled_seed0"))
        cm = np.array(cm["matrix"] if isinstance(cm, dict) else cm, dtype=float)
        pct = cm / cm.sum(axis=1, keepdims=True) * 100
        ax.imshow(pct, cmap=BLUE_RAMP, vmin=0, vmax=100)
        for r in range(4):
            for c in range(4):
                ax.text(c, r, f"{pct[r, c]:.0f}", ha="center", va="center", fontsize=9,
                        color="#ffffff" if pct[r, c] > 55 else INK)
        ax.set(title=f"{name}\nUA {s['fold_mean']['ua'] * 100:.1f}%", xticks=range(4), yticks=range(4),
               xticklabels=CLASSES_4, yticklabels=CLASSES_4 if k == 0 else [], xlabel="Predicted",
               ylabel="True class" if k == 0 else "")
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.suptitle("Confusion matrices, % of each true class (all 5 test sessions, first seed)",
                 color=INK, fontsize=11, y=1.04)
    fig.savefig(out / "baseline_confusions.png")
    plt.close(fig)


def layer_weights(res: Path, out: Path) -> None:
    path = res / "voice_baseline" / "wav2vec2" / "layer_weights.csv"
    if not path.exists():
        return
    w = pd.read_csv(path).filter(like="layer_")
    mean, sd = w.mean() * 100, w.std() * 100
    fig, ax = plt.subplots(figsize=(8, 3.2))
    x = np.arange(len(mean))
    ax.bar(x, mean, yerr=sd, color=SERIES[0], width=0.7, error_kw={"ecolor": INK2, "lw": 1, "capsize": 2})
    ax.axhline(100 / len(mean), color=AXIS, lw=1)
    ax.annotate("equal weighting", (len(mean) - 0.5, 100 / len(mean)), xytext=(0, 3),
                textcoords="offset points", ha="right", color=INK2, fontsize=8)
    ax.set(title="Which wav2vec 2.0 layers the voice model relies on (mean +/- SD, 15 fold-runs)",
           xlabel="Layer (0 = CNN features, 1-12 = transformer blocks)", ylabel="Learned weight (%)",
           xticks=x)
    ax.grid(axis="x", visible=False)
    fig.savefig(out / "wav2vec2_layer_weights.png")
    plt.close(fig)


FUSION = [("voice", "Voice only"), ("face", "Face only"), ("late", "Late fusion"),
          ("early", "Early fusion"), ("mult", "MulT")]


def fusion_comparison(res: Path, out: Path) -> None:
    root = res / "fusion"
    found = [(m, n) for m, n in FUSION if (root / m / "fold_metrics.csv").exists()]
    if not any(m == "voice" for m, _ in found):
        return
    voice = pd.read_csv(root / "voice" / "fold_metrics.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 3.6), gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.08})
    ys = np.arange(len(found))[::-1]
    rng = np.random.default_rng(0)
    for yi, (m, name) in zip(ys, found):
        f = pd.read_csv(root / m / "fold_metrics.csv")
        color = INK2 if m in ("voice", "face") else SERIES[0]
        jit = rng.uniform(-0.18, 0.18, len(f))
        a.scatter(f["ua"] * 100, yi + jit, s=14, color=color, alpha=0.35, lw=0)
        mean = f["ua"].mean() * 100
        a.scatter([mean], [yi], s=70, color=color, zorder=3, edgecolor="white", lw=1)
        a.annotate(f"{mean:.1f}", (mean, yi), xytext=(0, 9), textcoords="offset points", ha="center",
                   color=INK, fontsize=9)
        if m in ("voice", "face"):          # reference rows; face only (-20 points) would squash the scale
            if m == "voice":
                b.annotate("reference", (0, yi), xytext=(6, 0), textcoords="offset points", va="center",
                           color=INK2, fontsize=9)
            continue
        d = f.merge(voice, on=["seed", "test_session"], suffixes=("", "_v"))
        diff = (d["ua"] - d["ua_v"]) * 100
        b.scatter(diff, yi + jit, s=14, color=color, alpha=0.35, lw=0)
        b.scatter([diff.mean()], [yi], s=70, color=color, zorder=3, edgecolor="white", lw=1)
        b.annotate(f"{diff.mean():+.1f} ({int((diff > 0).sum())}/{len(diff)} better)", (diff.mean(), yi),
                   xytext=(0, 9), textcoords="offset points", ha="center", color=INK, fontsize=9)
    a.set(yticks=ys, yticklabels=[n for _, n in found], xlabel="UA (%)", ylim=(-0.6, len(found) - 0.4),
          title="Clean test UA (dots: 5 sessions x 3 seeds; large dot: mean)")
    b.axvline(0, color=AXIS, lw=1)
    b.set(yticks=ys, yticklabels=[], xlabel="UA difference from voice only (points)", ylim=a.get_ylim(),
          title="Gain of each fusion over voice only (same seed and fold)")
    for ax in (a, b):
        ax.grid(axis="y", visible=False)
    fig.savefig(out / "fusion_comparison.png")
    plt.close(fig)


GRADED = [("background_noise", "Background noise", ["clean", "20 dB", "10 dB", "0 dB"]),
          ("narrowband_codec", "Phone / codec channel", ["clean", "8 kHz", "G.711", "Opus"]),
          ("audio_packet_loss", "Audio packet loss", ["clean", "5%", "15%", "30%"]),
          ("low_resolution", "Low resolution", ["clean", "1/2", "1/3", "1/5"]),
          ("poor_lighting", "Poor lighting", ["clean", "mild", "moderate", "severe"]),
          ("video_compression", "Video compression (JPEG)", ["clean", "q50", "q25", "q10"]),
          ("frame_loss", "Frame loss (freeze)", ["clean", "10%", "25%", "50%"])]
MODEL_STYLE = {"voice": ("Voice only", "#4d4d4d", "-"), "face": ("Face only", "#9a9a9a", "--"),
               "late": ("Late fusion", SERIES[0], "-"), "early": ("Early fusion", SERIES[1], "-"),
               "mult": ("MulT", SERIES[2], "-")}


def degraded_curves(res: Path, out: Path) -> None:
    path = res / "degraded_eval" / "summary.csv"
    if not path.exists():
        return
    s = pd.read_csv(path)
    ua = {(r.model, r.name): r.ua_mean * 100 for r in s.itertuples()}
    if not any(n == "clean" for _, n in ua):
        return
    fig, axes = plt.subplots(2, 4, figsize=(13.5, 6.4), sharey=True, gridspec_kw={"hspace": 0.45, "wspace": 0.08})
    for ax, (cond, title, ticks) in zip(axes.flat, GRADED):
        ref = "clean" if cond in ("background_noise", "narrowband_codec", "audio_packet_loss") else "video_pipeline_control"
        for m, (name, color, ls) in MODEL_STYLE.items():
            ys = [ua.get((m, ref))] + [ua.get((m, f"{cond}_L{lv}")) for lv in (1, 2, 3)]
            if None in ys:
                continue
            ax.plot(range(4), ys, color=color, ls=ls, lw=2 if m in ("late", "early", "mult") else 1.5,
                    marker="o", ms=3.5, label=name)
        ax.axhline(25, color=AXIS, lw=1)
        ax.set(title=title, xticks=range(4), xticklabels=ticks, ylim=(15, 75))
        ax.grid(axis="x", visible=False)
    for ax in axes[:, 0]:
        ax.set_ylabel("UA (%)")
    axes[1, 0].text(0, 26, "chance (25%)", ha="left", va="bottom", color=INK2, fontsize=8)
    ax = axes.flat[7]
    names = [("clean", "clean"), ("voice_missing_L1", "voice\nmissing"), ("face_missing_L1", "face\nmissing")]
    width = 0.16
    for i, (m, (name, color, _)) in enumerate(MODEL_STYLE.items()):
        vals = [ua.get((m, n), np.nan) for n, _ in names]
        ax.bar(np.arange(3) + (i - 2) * width, vals, width=width * 0.92, color=color)
    ax.axhline(25, color=AXIS, lw=1)
    ax.set(title="One modality missing", xticks=range(3), xticklabels=[t for _, t in names], ylim=(15, 75))
    ax.grid(axis="x", visible=False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncols=5, bbox_to_anchor=(0.5, 1.0), fontsize=9)
    fig.suptitle("Clean-trained models under telehealth degradations (UA, mean of 5 test sessions x 3 seeds)",
                 color=INK, fontsize=12, y=1.04)
    fig.savefig(out / "degraded_ua_curves.png")
    plt.close(fig)


def main() -> None:
    res = load_paths()["results_dir"]
    out = res / "figures"
    out.mkdir(parents=True, exist_ok=True)
    for fn in (fer_curves, fer_confusion, ua_by_session, confusions, layer_weights, fusion_comparison,
               degraded_curves):
        fn(res, out)
    print("figures:", sorted(p.name for p in out.glob("*.png")))


if __name__ == "__main__":
    main()
