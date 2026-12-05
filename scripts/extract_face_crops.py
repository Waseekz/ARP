"""Detect and crop the speaker's face in IEMOCAP videos for every 4-class utterance.

For each utterance: sample frames evenly inside [start, end] (about 2 per second, at
least 4 and at most 16), take the speaker's half of the split-screen video, detect faces
with MTCNN, keep the speaker's face (confident detection nearest the usual face position
in that dialog, which rejects arms, hands and crew in the background), and save a 112x112
RGB crop plus per-frame quality cues.

Output: data/processed/features/iemocap_face_crops.h5 (git-ignored, licensed content)
  crops        (F, 112, 112, 3) uint8    one row per sampled frame (zeros if no face found)
  quality      (F, 6) float32            face_found, det_prob, face_height_px, brightness,
                                         sharpness, n_faces  (see src/features/face.py)
  frame_time   (F,) float32              time in the dialog video (s)
  utt_offsets  (N + 1,) int64            frames of utterance i are rows offsets[i]:offsets[i+1]
  utterance_ids (N,)                     utterance order
Run records: results/face_extraction/ (run_log.txt, config.json, extraction_summary.json,
per_utterance_quality.csv). A visual sample sheet crop_samples_LOCAL_ONLY.jpg is written
for checking by eye; it shows IEMOCAP actors and is git-ignored.

Usage:
  python scripts/extract_face_crops.py                 # all 151 dialogs
  python scripts/extract_face_crops.py --dialogs 2     # quick check on the first 2 dialogs
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import h5py
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.features.face import (ANCHOR_PROB, CROP_SIZE, MAX_ANCHOR_DIST, MIN_DET_PROB, PANELS,  # noqa: E402
                               QUALITY_FIELDS, dialog_anchor, image_quality, panel, sample_times,
                               select_face, speaker_side, square_crop)
from src.utils.config import load_experiment_config, load_paths  # noqa: E402
from src.utils.run_log import RunLog  # noqa: E402


def read_frames(video_path: str, frame_ids: list[int]) -> dict[int, np.ndarray]:
    """Decode a video once, front to back, returning RGB frames for the requested indices."""
    wanted = sorted(set(frame_ids))
    cap = cv2.VideoCapture(video_path)
    out, idx, j = {}, 0, 0
    while j < len(wanted):
        if not cap.grab():
            break
        if idx == wanted[j]:
            ok, bgr = cap.retrieve()
            if ok:
                out[idx] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            j += 1
        idx += 1
    cap.release()
    return out


def detect_all(mtcnn, images: np.ndarray):
    """Run MTCNN on a batch of same-size RGB images; return [(boxes or None, probs or None)]."""
    boxes, probs = mtcnn.detect(images)
    return [(b, p) if b is not None and len(b) else (None, None) for b, p in zip(boxes, probs)]


def sample_sheet(h5_path: Path, meta: pd.DataFrame, out_path: Path, n: int = 48, seed: int = 0) -> None:
    """Grid of random crops (one per utterance) labelled with session, side and emotion."""
    rng = np.random.default_rng(seed)
    with h5py.File(h5_path, "r") as f:
        ids = [u.decode() if isinstance(u, bytes) else u for u in f["utterance_ids"][()]]
        offs = f["utt_offsets"][()]
        pick = rng.choice(len(ids), size=min(n, len(ids)), replace=False)
        tiles = []
        row_of = meta.set_index("utterance_id")
        for i in pick:
            a, b = offs[i], offs[i + 1]
            mid = a + (b - a) // 2
            tile = cv2.cvtColor(f["crops"][mid], cv2.COLOR_RGB2BGR).copy()
            r = row_of.loc[ids[i]]
            side = speaker_side(r["dialog_id"], r["speaker_gender"])[0].upper()
            cv2.putText(tile, f"S{r['session']}{side} {r['label_4class'][:3]}", (2, 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
            if f["quality"][mid][0] == 0:
                cv2.putText(tile, "NO FACE", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            tiles.append(tile)
    while len(tiles) % 8:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.vstack([np.hstack(tiles[r:r + 8]) for r in range(0, len(tiles), 8)])
    cv2.imwrite(str(out_path), grid)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dialogs", type=int, default=None, help="only the first N dialogs (quick check)")
    ap.add_argument("--min-frames", type=int, default=4)
    ap.add_argument("--margin", type=float, default=0.2)
    args = ap.parse_args()

    from facenet_pytorch import MTCNN

    cfg = load_experiment_config()["datasets"]["iemocap"]
    fps_sample, max_frames = cfg["video_fps_sample"], cfg["max_video_frames"]
    paths = load_paths()
    meta = pd.read_csv(paths["processed_dir"] / "iemocap_metadata_4class.csv")
    dialogs = list(dict.fromkeys(meta["dialog_id"]))
    if args.dialogs:
        dialogs = dialogs[:args.dialogs]
        meta = meta[meta["dialog_id"].isin(dialogs)].reset_index(drop=True)

    quick = bool(args.dialogs)
    out_dir = paths["results_dir"] / ("face_extraction_check" if quick else "face_extraction")
    h5_path = paths["processed_dir"] / "features" / ("iemocap_face_crops_check.h5" if quick else "iemocap_face_crops.h5")
    h5_path.parent.mkdir(parents=True, exist_ok=True)
    log = RunLog(out_dir, "IEMOCAP speaker face crops (MTCNN, largest face in speaker's panel)")
    settings = {"fps_sample": fps_sample, "min_frames": args.min_frames, "max_frames": max_frames,
                "crop_size": CROP_SIZE, "margin": args.margin, "panels": PANELS,
                "detector": "facenet-pytorch MTCNN (keep_all)",
                "face_selection": f"candidates with prob >= {MIN_DET_PROB}; nearest to the dialog/panel anchor "
                                  f"(median centre of faces with prob >= {ANCHOR_PROB}); rejected if farther "
                                  f"than {MAX_ANCHOR_DIST} face heights", "quality_fields": QUALITY_FIELDS,
                "n_dialogs": len(dialogs), "n_utterances": len(meta), "output": str(h5_path)}
    log.save_config(settings)
    log(f"{len(meta)} utterances in {len(dialogs)} dialogs -> {h5_path}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    mtcnn = MTCNN(keep_all=True, device=device)

    utt_rows, offsets = [], [0]
    t_start = time.time()
    with h5py.File(h5_path, "w") as f:
        d_crops = f.create_dataset("crops", (0, CROP_SIZE, CROP_SIZE, 3), maxshape=(None, CROP_SIZE, CROP_SIZE, 3),
                                   dtype=np.uint8, chunks=(32, CROP_SIZE, CROP_SIZE, 3), compression="lzf")
        d_q = f.create_dataset("quality", (0, len(QUALITY_FIELDS)), maxshape=(None, len(QUALITY_FIELDS)),
                               dtype=np.float32)
        d_t = f.create_dataset("frame_time", (0,), maxshape=(None,), dtype=np.float32)
        d_q.attrs["fields"] = list(QUALITY_FIELDS)

        for di, dialog in enumerate(dialogs):
            d = meta[meta["dialog_id"] == dialog]
            cap = cv2.VideoCapture(d["video_path"].iloc[0])
            fps = cap.get(cv2.CAP_PROP_FPS) or 29.97
            n_video = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            plan = []
            for _, r in d.iterrows():
                times = sample_times(r["start_sec"], r["end_sec"], fps_sample, args.min_frames, max_frames)
                fids = np.clip(np.round(times * fps).astype(int), 0, max(n_video - 1, 0))
                plan.append((r, speaker_side(r["dialog_id"], r["speaker_gender"]), times, fids))
            frames = read_frames(d["video_path"].iloc[0], [int(x) for p in plan for x in p[3]])

            # pass 1: detect every candidate face; pass 2: pick the speaker's face per frame,
            # using where that panel's face usually sits in this dialog (the anchor)
            panel_sets, det_sets = [], []
            for r, side, times, fids in plan:
                blank = np.zeros(PANELS_SHAPE[side], dtype=np.uint8)
                panel_sets.append(np.stack([panel(frames[i], side) if i in frames else blank for i in fids]))
                det_sets.append(detect_all(mtcnn, panel_sets[-1]))
            anchors = {s: dialog_anchor([dt for (_, s2, _, _), ds in zip(plan, det_sets) if s2 == s for dt in ds])
                       for s in ("left", "right")}

            for (r, side, times, fids), panels_, dets in zip(plan, panel_sets, det_sets):
                crops = np.zeros((len(fids), CROP_SIZE, CROP_SIZE, 3), dtype=np.uint8)
                qual = np.zeros((len(fids), len(QUALITY_FIELDS)), dtype=np.float32)
                for k, (boxes, probs) in enumerate(dets):
                    box, prob, n_faces = select_face(boxes, probs, anchors[side])
                    if box is None:
                        qual[k, 1], qual[k, 5] = prob, n_faces
                        continue
                    crops[k] = square_crop(panels_[k], box, args.margin)
                    bright, sharp = image_quality(crops[k])
                    qual[k] = (1.0, prob, float(box[3] - box[1]), bright, sharp, n_faces)
                n0 = d_crops.shape[0]
                for ds, arr in ((d_crops, crops), (d_q, qual), (d_t, times.astype(np.float32))):
                    ds.resize(n0 + len(arr), axis=0)
                    ds[n0:] = arr
                offsets.append(n0 + len(fids))
                found = qual[:, 0]
                utt_rows.append({"utterance_id": r["utterance_id"], "session": r["session"], "side": side,
                                 "n_frames": len(fids),
                                 "n_face_frames": int(found.sum()),
                                 "mean_det_prob": float(qual[found > 0, 1].mean()) if found.any() else 0.0,
                                 "mean_face_height_px": float(qual[found > 0, 2].mean()) if found.any() else 0.0,
                                 "mean_brightness": float(qual[found > 0, 3].mean()) if found.any() else 0.0,
                                 "mean_sharpness": float(qual[found > 0, 4].mean()) if found.any() else 0.0,
                                 "multi_face_frames": int((qual[:, 5] > 1).sum())})
            done = sum(1 for _ in utt_rows)
            if (di + 1) % 10 == 0 or di + 1 == len(dialogs):
                el = time.time() - t_start
                log(f"dialog {di + 1}/{len(dialogs)} ({dialog}) | utterances {done}/{len(meta)} | "
                    f"frames {offsets[-1]} | {el / 60:.1f} min, ~{el / (di + 1) * (len(dialogs) - di - 1) / 60:.0f} min left")

        f.create_dataset("utt_offsets", data=np.array(offsets, dtype=np.int64))
        f.create_dataset("utterance_ids", data=np.array([u["utterance_id"] for u in utt_rows], dtype="S"))

    per_utt = pd.DataFrame(utt_rows)
    per_utt.to_csv(out_dir / "per_utterance_quality.csv", index=False)
    frames_total = int(per_utt["n_frames"].sum())
    summary = {
        "utterances": int(len(per_utt)),
        "frames_sampled": frames_total,
        "frames_with_face": int(per_utt["n_face_frames"].sum()),
        "face_detection_rate": float(per_utt["n_face_frames"].sum() / frames_total),
        "utterances_without_any_face": int((per_utt["n_face_frames"] == 0).sum()),
        "frames_with_multiple_faces": int(per_utt["multi_face_frames"].sum()),
        "mean_det_prob_when_found": float(per_utt.loc[per_utt["n_face_frames"] > 0, "mean_det_prob"].mean()),
        "detection_rate_by_session": per_utt.groupby("session").apply(
            lambda g: round(g["n_face_frames"].sum() / g["n_frames"].sum(), 4), include_groups=False).to_dict(),
        "detection_rate_by_side": per_utt.groupby("side").apply(
            lambda g: round(g["n_face_frames"].sum() / g["n_frames"].sum(), 4), include_groups=False).to_dict(),
        "mean_face_height_px": float(per_utt.loc[per_utt["n_face_frames"] > 0, "mean_face_height_px"].mean()),
        "minutes": round((time.time() - t_start) / 60, 1),
    }
    (out_dir / "extraction_summary.json").write_text(json.dumps(summary, indent=2))
    sample_sheet(h5_path, meta, out_dir / "crop_samples_LOCAL_ONLY.jpg")
    log(f"RESULT detection rate {summary['face_detection_rate']:.3f} over {frames_total} frames | "
        f"utterances without any face: {summary['utterances_without_any_face']} | "
        f"multi-face frames: {summary['frames_with_multiple_faces']}")
    log.close()


PANELS_SHAPE = {s: (y1 - y0, x1 - x0, 3) for s, (x0, y0, x1, y1) in PANELS.items()}

if __name__ == "__main__":
    main()
