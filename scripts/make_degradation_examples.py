"""Show and measure what each degradation level does, on a fixed sample of IEMOCAP utterances.

Committed outputs (numbers only, no IEMOCAP content), in results/degradation_examples/:
  level_measurements.csv   per condition and level: what the level does in measurable terms
                           (audio: signal-to-distortion ratio, energy above 3.4 kHz, audio lost;
                            video: % frames where the speaker's face is still found, detection
                            confidence, brightness, sharpness; frame loss: % frames frozen)
  degradation_levels.png   the same measurements as two charts
  run_log.txt, config.json
Local-only outputs (show IEMOCAP actors; git-ignored via *_LOCAL_ONLY*):
  video_levels_LOCAL_ONLY.jpg        one speaker's picture at every video condition and level
  audio_examples_LOCAL_ONLY/*.wav    one utterance at every audio condition and level

Usage:
  python scripts/make_degradation_examples.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.extract_face_crops import detect_all, read_frames  # noqa: E402
from src.degradation.protocol import (all_condition_levels, conditions, degrade_audio,  # noqa: E402
                                      degrade_frame, describe, frame_sources)
from src.features.audio import load_wav  # noqa: E402
from src.features.face import (dialog_anchor, image_quality, panel, sample_times, select_face,  # noqa: E402
                               speaker_side, square_crop)
from src.utils.config import load_paths  # noqa: E402
from src.utils.run_log import RunLog  # noqa: E402

SR = 16_000
DIALOGS_PER_SESSION = 2      # one dialog recorded with a female, one with a male mocap actor
UTTS_PER_DIALOG = 12


def pick_sample(meta: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for s in range(1, 6):
        for g in "FM":
            d = sorted(meta[(meta.session == s) & (meta.dialog_id.str[5] == g)].dialog_id.unique())
            if d:
                dm = meta[meta.dialog_id == d[0]]
                rows.append(dm.iloc[np.linspace(0, len(dm) - 1, min(UTTS_PER_DIALOG, len(dm))).astype(int)])
    return pd.concat(rows).reset_index(drop=True)


def audio_rows(sample: pd.DataFrame, out_wav: Path) -> list[dict]:
    rows = []
    ex = sample.iloc[len(sample) // 3]
    clean_ex = load_wav(ex.wav_path)
    sf.write(out_wav / "00_clean.wav", clean_ex, SR)
    waves = {r.utterance_id: load_wav(r.wav_path) for r in sample.itertuples()}
    for cond, lv in all_condition_levels():
        if conditions()[cond].modality != "audio":
            continue
        sdr, hi, lost = [], [], []
        for uid, w in waves.items():
            y = degrade_audio(w, cond, lv, uid)
            err = np.mean((y.astype(np.float64) - w) ** 2)
            sdr.append(10 * np.log10(np.mean(w.astype(np.float64) ** 2) / (err + 1e-20)))
            spec = np.abs(np.fft.rfft(y)) ** 2
            f = np.fft.rfftfreq(len(y), 1 / SR)
            hi.append(spec[f > 3400].sum() / (spec.sum() + 1e-20))
            lost.append(np.mean((y == 0) & (w != 0)))   # samples silenced by the degradation
        rows.append({"modality": "audio", "condition": cond, "level": lv, "setting": describe(cond, lv),
                     "signal_to_distortion_db": float(np.median(sdr)),
                     "energy_above_3400hz_pct": 100 * float(np.mean(hi)),
                     "audio_lost_pct": 100 * float(np.mean(lost))})
        sf.write(out_wav / f"{cond}_L{lv}.wav", np.clip(degrade_audio(clean_ex, cond, lv, ex.utterance_id), -1, 1), SR)
    clean_hi = np.mean([(lambda s, f: s[f > 3400].sum() / s.sum())(np.abs(np.fft.rfft(w)) ** 2,
                                                                     np.fft.rfftfreq(len(w), 1 / SR))
                        for w in waves.values()])
    rows.insert(0, {"modality": "audio", "condition": "clean", "level": 0, "setting": "original recording",
                    "signal_to_distortion_db": np.inf, "energy_above_3400hz_pct": 100 * float(clean_hi),
                    "audio_lost_pct": 0.0})
    return rows


def video_rows(sample: pd.DataFrame, mtcnn, sheet_path: Path) -> list[dict]:
    # decode the sampled frames once per dialog
    panels, keys = {}, []
    for dialog, d in sample.groupby("dialog_id", sort=False):
        cap = cv2.VideoCapture(d.video_path.iloc[0])
        fps = cap.get(cv2.CAP_PROP_FPS) or 29.97
        cap.release()
        plan = {r.utterance_id: (speaker_side(r.dialog_id, r.speaker_gender),
                                 np.round(sample_times(r.start_sec, r.end_sec) * fps).astype(int))
                for r in d.itertuples()}
        frames = read_frames(d.video_path.iloc[0], [int(i) for _, ids in plan.values() for i in ids])
        for uid, (side, ids) in plan.items():
            panels[uid] = (dialog, side, [panel(frames[i], side) for i in ids if i in frames])
            keys.append(uid)

    def measure(transform) -> dict:
        found, probs, bright, sharp = [], [], [], []
        by_group: dict = {}
        for uid in keys:
            dialog, side, ps = panels[uid]
            imgs = np.stack([transform(p) for p in ps])
            by_group.setdefault((dialog, side), []).append((uid, imgs, detect_all(mtcnn, imgs)))
        for (dialog, side), items in by_group.items():
            anchor = dialog_anchor([dt for _, _, dets in items for dt in dets])
            for uid, imgs, dets in items:
                for img, (boxes, pr) in zip(imgs, dets):
                    box, prob, _ = select_face(boxes, pr, anchor)
                    bright.append(img.mean() / 255)
                    found.append(box is not None)
                    if box is not None:
                        probs.append(prob)
                        sharp.append(image_quality(square_crop(img, box))[1])
        return {"face_found_pct": 100 * float(np.mean(found)),
                "mean_detection_confidence": float(np.mean(probs)) if probs else 0.0,
                "panel_brightness": float(np.mean(bright)),
                "face_sharpness": float(np.mean(sharp)) if sharp else 0.0, "n_frames": len(found)}

    rows = [{"modality": "video", "condition": "clean", "level": 0, "setting": "original video", **measure(lambda p: p)}]
    for cond, lv in all_condition_levels():
        c = conditions()[cond]
        if c.modality != "video":
            continue
        if c.kind == "sequence":
            frozen, before_first = [], []
            for uid in keys:
                src, lost = frame_sources(len(panels[uid][2]), cond, lv, uid)
                frozen.append(lost.mean())
                before_first.append(np.mean(src < 0))
            rows.append({"modality": "video", "condition": cond, "level": lv, "setting": describe(cond, lv),
                         "frames_frozen_pct": 100 * float(np.mean(frozen)),
                         "frames_before_first_arrival_pct": 100 * float(np.mean(before_first))})
            continue
        rows.append({"modality": "video", "condition": cond, "level": lv, "setting": describe(cond, lv),
                     **measure(lambda p, c=cond, l=lv: degrade_frame(p, c, l))})

    # visual sheet: one speaker, zoomed around the face, clean + 3 levels per condition
    uid = keys[len(keys) // 3]
    p = panels[uid][2][len(panels[uid][2]) // 2]
    boxes, pr = detect_all(mtcnn, p[None])[0]
    box = boxes[int(np.argmax(pr))] if boxes is not None else [0, 0, p.shape[1], p.shape[0]]

    def tile(img, text):
        t = cv2.cvtColor(square_crop(img, box, margin=1.6, size=200), cv2.COLOR_RGB2BGR).copy()
        cv2.rectangle(t, (0, 0), (200, 18), (0, 0, 0), -1)
        cv2.putText(t, text, (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
        return t

    grid = []
    for cond in ("low_resolution", "poor_lighting", "video_compression"):
        grid.append(np.hstack([tile(p, "clean")] + [tile(degrade_frame(p, cond, lv), f"{cond} L{lv}")
                                                    for lv in (1, 2, 3)]))
    grid.append(np.hstack([tile(p, "clean"), tile(degrade_frame(p, "face_missing", 1), "face_missing"),
                           np.zeros((200, 400, 3), np.uint8)]))
    cv2.imwrite(str(sheet_path), np.vstack(grid))
    return rows


def plot(df: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    series = ["#257de0", "#f47230", "#00b894"]
    ink2 = "#666666"
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#c2c2c2", "axes.grid": True,
                         "grid.color": "#e7e7e7", "xtick.color": ink2, "ytick.color": ink2,
                         "axes.labelcolor": ink2, "legend.frameon": False, "figure.dpi": 150})
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.8))
    clean_face = float(df[(df.modality == "video") & (df.condition == "clean")].face_found_pct.iloc[0])
    for i, cond in enumerate(("low_resolution", "poor_lighting", "video_compression")):
        d = df[df.condition == cond].sort_values("level")
        a.plot([0, 1, 2, 3], [clean_face, *d.face_found_pct], color=series[i], lw=2, marker="o", ms=5,
               label=cond.replace("_", " "))
    a.set(title="Video: is the speaker's face still found?", xlabel="Severity level (0 = clean)",
          ylabel="Frames with face found (%)", xticks=[0, 1, 2, 3], ylim=(0, 105))
    a.legend(loc="lower left")
    for i, cond in enumerate(("background_noise", "narrowband_codec", "audio_packet_loss")):
        d = df[df.condition == cond].sort_values("level")
        b.plot([1, 2, 3], d.signal_to_distortion_db, color=series[i], lw=2, marker="o", ms=5,
               label=cond.replace("_", " "))
    b.set(title="Audio: how much of the signal is distortion?", xlabel="Severity level",
          ylabel="Signal-to-distortion ratio (dB)\n(higher = cleaner)", xticks=[1, 2, 3])
    b.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    from facenet_pytorch import MTCNN

    paths = load_paths()
    out = paths["results_dir"] / "degradation_examples"
    wav_dir = out / "audio_examples_LOCAL_ONLY"
    wav_dir.mkdir(parents=True, exist_ok=True)
    log = RunLog(out, "Degradation levels: measurements and examples")
    meta = pd.read_csv(paths["processed_dir"] / "iemocap_metadata_4class.csv")
    sample = pick_sample(meta)
    log.save_config({"sample": f"{len(sample)} utterances from {sample.dialog_id.nunique()} dialogs "
                               f"({DIALOGS_PER_SESSION} per session, {UTTS_PER_DIALOG} utterances each)",
                     "conditions": {c: describe(c, 1 if len(conditions()[c].levels) == 1 else 2)
                                    for c in conditions()}})
    log(f"sample: {len(sample)} utterances, {sample.dialog_id.nunique()} dialogs")
    rows = audio_rows(sample, wav_dir)
    log("audio measured")
    mtcnn = MTCNN(keep_all=True, device="cuda" if torch.cuda.is_available() else "cpu")
    rows += video_rows(sample, mtcnn, out / "video_levels_LOCAL_ONLY.jpg")
    df = pd.DataFrame(rows)
    df.to_csv(out / "level_measurements.csv", index=False, float_format="%.3f")
    plot(df, out / "degradation_levels.png")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        for line in df.drop(columns=["setting"]).round(2).to_string(index=False).splitlines():
            log(line)
    log(f"RESULT measurements -> {out / 'level_measurements.csv'}")
    log.close()


if __name__ == "__main__":
    main()
