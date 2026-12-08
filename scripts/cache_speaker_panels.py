"""Cache the speaker's camera panel for every sampled IEMOCAP frame (one-time, ~30 min).

Video degradations must be applied to the whole camera picture *before* face detection.
Decoding the 151 dialog videos takes most of the extraction time, so the speaker panels of
exactly the frames in iemocap_face_crops.h5 are decoded once and stored. Each degraded
condition then only needs: degrade panel -> detect face -> crop -> encode (~10 min instead of ~35).

Output: data/processed/features/iemocap_speaker_panels.h5 (git-ignored; ~8 GB, licensed content)
  panels       (F, 246, 360, 3) uint8   speaker panel per frame (left panels are 359 px wide:
                                        the last column is padding, see ``panel_width``)
  panel_width  (F,) int16               real width of each panel
  side         (F,) int8                0 = left panel, 1 = right panel
  utt_offsets, utterance_ids, frame_time   identical to iemocap_face_crops.h5 (same rows)

Usage:
  python scripts/cache_speaker_panels.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.extract_face_crops import read_frames  # noqa: E402
from src.features.face import PANELS, panel, speaker_side  # noqa: E402
from src.utils.config import load_paths  # noqa: E402
from src.utils.run_log import RunLog  # noqa: E402

H = PANELS["left"][3] - PANELS["left"][1]
W = max(x1 - x0 for x0, _, x1, _ in PANELS.values())


def main() -> None:
    paths = load_paths()
    feat = paths["processed_dir"] / "features"
    log = RunLog(paths["results_dir"] / "panel_cache", "Cache speaker panels of all sampled IEMOCAP frames")
    meta = pd.read_csv(paths["processed_dir"] / "iemocap_metadata_4class.csv").set_index("utterance_id")
    with h5py.File(feat / "iemocap_face_crops.h5", "r") as src:
        offsets = src["utt_offsets"][()]
        utt_ids = [u.decode() for u in src["utterance_ids"][()]]
        times = src["frame_time"][()]
    n = int(offsets[-1])
    log.save_config({"source_rows": "data/processed/features/iemocap_face_crops.h5", "frames": n,
                     "panel_shape": [H, W, 3], "panels": PANELS})
    log(f"{len(utt_ids)} utterances, {n} frames -> iemocap_speaker_panels.h5")

    # group utterances by dialog, keeping crop-file row order
    by_dialog: dict[str, list[int]] = {}
    for u, uid in enumerate(utt_ids):
        by_dialog.setdefault(meta.loc[uid, "dialog_id"], []).append(u)

    t0 = time.time()
    with h5py.File(feat / "iemocap_speaker_panels.h5", "w") as f:
        d_p = f.create_dataset("panels", (n, H, W, 3), dtype=np.uint8, chunks=(8, H, W, 3), compression="lzf")
        d_w = f.create_dataset("panel_width", (n,), dtype=np.int16)
        d_s = f.create_dataset("side", (n,), dtype=np.int8)
        f.create_dataset("utt_offsets", data=offsets)
        f.create_dataset("utterance_ids", data=np.array(utt_ids, dtype="S"))
        f.create_dataset("frame_time", data=times)
        missing = 0
        for di, (dialog, us) in enumerate(by_dialog.items()):
            video = meta.loc[utt_ids[us[0]], "video_path"]
            import cv2
            cap = cv2.VideoCapture(video)
            fps = cap.get(cv2.CAP_PROP_FPS) or 29.97
            n_video = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            # same frame-index rule as extract_face_crops.py
            fid = {u: np.clip(np.round(times[offsets[u]:offsets[u + 1]] * fps).astype(int), 0, max(n_video - 1, 0))
                   for u in us}
            frames = read_frames(video, [int(i) for u in us for i in fid[u]])
            for u in us:
                r = meta.loc[utt_ids[u]]
                side = speaker_side(r["dialog_id"], r["speaker_gender"])
                block = np.zeros((len(fid[u]), H, W, 3), dtype=np.uint8)
                for k, i in enumerate(fid[u]):
                    if i in frames:
                        p = panel(frames[i], side)
                        block[k, :, :p.shape[1]] = p
                    else:
                        missing += 1
                a, b = offsets[u], offsets[u + 1]
                d_p[a:b] = block
                d_w[a:b] = PANELS[side][2] - PANELS[side][0]
                d_s[a:b] = 0 if side == "left" else 1
            if (di + 1) % 15 == 0 or di + 1 == len(by_dialog):
                el = time.time() - t0
                log(f"dialog {di + 1}/{len(by_dialog)} | {el / 60:.1f} min, "
                    f"~{el / (di + 1) * (len(by_dialog) - di - 1) / 60:.0f} min left")
    size_gb = (feat / "iemocap_speaker_panels.h5").stat().st_size / 1e9
    log(f"RESULT cached {n} panels ({size_gb:.1f} GB); frames that could not be decoded: {missing}")
    log.close()


if __name__ == "__main__":
    main()
