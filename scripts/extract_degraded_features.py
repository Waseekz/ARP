"""Recompute every model input under every telehealth degradation (test-time inputs).

For each (condition, level) of src/degradation/protocol.py, all 5,531 utterances are
damaged at the raw-signal level and passed through the *same frozen pipeline* as clean data:

  audio: waveform -> degrade -> wav2vec 2.0 (frozen)
         -> pooled 13 layers (N, 13, 1536) for the voice baseline
         -> frame sequence, mean of layers 6-8 (T, 768) per utterance, for sequence fusion (MulT)
  video: cached speaker panel -> degrade -> MTCNN -> speaker-face selection -> crop
         -> FER2013 ResNet-50 (frozen) -> per-frame 2048-d embedding + 7 FER probabilities
         -> pooled per utterance (N, 1, 4096) and (N, 1, 14), plus per-frame quality cues
  frame loss: the shown frame freezes on the last received one (per-frame clean features
         are reused; no new detection needed). Face missing: black frames (no face found).

"clean" (no damage) is also written for both modalities: for audio because the sequence features
did not exist yet; for video as a control that the re-run pipeline reproduces the clean features
(it does: identical face boxes when MTCNN is run one utterance at a time, as in the clean run).

Outputs (git-ignored, derived from licensed data) in data/processed/features/degraded/:
  audio/<condition>_L<level>.h5   pooled, seq, seq_offsets, utterance_ids
  video/<condition>_L<level>.h5   embeddings, fer_probs, quality, frozen, pooled_embed,
                                  pooled_ferprobs, n_face_frames, utt_offsets, utterance_ids
Run records: results/degraded_features/<modality>/ (run_log.txt, config.json, condition_summary.csv)

Finished conditions are skipped on restart (files are written under a temporary name and
renamed only when complete), so an interrupted run loses at most one condition.

Usage:
  python scripts/extract_degraded_features.py                    # everything (several hours)
  python scripts/extract_degraded_features.py --modality audio
  python scripts/extract_degraded_features.py --limit 40 --out-name degraded_smoke   # quick test
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.extract_face_crops import detect_all  # noqa: E402
from src.degradation.protocol import (all_condition_levels, conditions, degrade_audio,  # noqa: E402
                                      degrade_frame, describe, frame_sources)
from src.features.audio import Wav2Vec2LayerExtractor, load_wav, mean_std_pool  # noqa: E402
from src.features.face import (QUALITY_FIELDS, dialog_anchor, fer_input, image_quality,  # noqa: E402
                               pool_face_frames, select_face, square_crop, to_fer_gray48)
from src.models.face import EMBED_DIM, forward_with_embedding, load_fer_checkpoint  # noqa: E402
from src.utils.config import load_paths  # noqa: E402
from src.utils.run_log import RunLog  # noqa: E402

SEQ_LAYERS = (6, 7, 8)       # the wav2vec 2.0 layers the voice baseline weighted most


def order_conditions(modality: str) -> list[tuple[str, int]]:
    """Most informative conditions first, so a partial run is still useful."""
    pairs = [(c, lv) for c, lv in all_condition_levels() if conditions()[c].modality == modality]
    rank = {"background_noise": 0, "narrowband_codec": 1, "audio_packet_loss": 2, "voice_missing": 3,
            "low_resolution": 0, "poor_lighting": 1, "video_compression": 2, "frame_loss": 3, "face_missing": 4}
    pairs.sort(key=lambda p: (rank[p[0]], p[1]))
    return pairs


def finish(tmp: Path, final: Path) -> None:
    tmp.replace(final)


# ------------------------------------------------------------------------------ audio
def run_audio(cond: str | None, level: int, meta: pd.DataFrame, ext: Wav2Vec2LayerExtractor,
              out: Path, log: RunLog) -> dict:
    tmp = out.with_suffix(".tmp")
    n = len(meta)
    t0 = time.time()
    with h5py.File(tmp, "w") as f:
        pooled = f.create_dataset("pooled", (n, ext.num_layers, 2 * ext.hidden_size), dtype=np.float16)
        seq = f.create_dataset("seq", (0, ext.hidden_size), maxshape=(None, ext.hidden_size), dtype=np.float16,
                               chunks=(2048, ext.hidden_size))
        offsets = [0]
        for i, r in enumerate(meta.itertuples()):
            w = load_wav(r.wav_path)
            if cond is not None:
                w = degrade_audio(w, cond, level, r.utterance_id)
            h = ext.hidden_states(w)
            pooled[i] = mean_std_pool(h).astype(np.float16)
            s = h[list(SEQ_LAYERS)].mean(0).astype(np.float16)
            seq.resize(offsets[-1] + len(s), axis=0)
            seq[offsets[-1]:] = s
            offsets.append(offsets[-1] + len(s))
        f.create_dataset("seq_offsets", data=np.array(offsets, dtype=np.int64))
        f.create_dataset("utterance_ids", data=meta["utterance_id"].to_numpy(dtype="S"))
        f.attrs["condition"] = cond or "clean"
        f.attrs["level"] = level
        f.attrs["seq_layers"] = list(SEQ_LAYERS)
    finish(tmp, out)
    return {"seq_frames": offsets[-1], "minutes": round((time.time() - t0) / 60, 1)}


# ------------------------------------------------------------------------------ video
class FaceEncoder:
    def __init__(self, ckpt: Path, device: str) -> None:
        meta = torch.load(ckpt, map_location="cpu", weights_only=True)
        self.size, self.device = int(meta.get("image_size", 224)), device
        self.model = load_fer_checkpoint(ckpt, device)

    @torch.no_grad()
    def __call__(self, crops: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        emb = np.zeros((len(crops), EMBED_DIM), dtype=np.float16)
        probs = np.zeros((len(crops), 7), dtype=np.float16)
        for i in range(0, len(crops), 256):
            x = torch.from_numpy(to_fer_gray48(crops[i:i + 256])).to(self.device)
            with torch.autocast(self.device, dtype=torch.bfloat16, enabled=self.device == "cuda"):
                e, logits = forward_with_embedding(self.model, fer_input(x, self.size))
            emb[i:i + len(x)] = e.float().cpu().numpy()
            probs[i:i + len(x)] = torch.softmax(logits.float(), -1).cpu().numpy()
        return emb, probs


def write_video(out: Path, emb, probs, quality, frozen, offsets, utt_ids, cond, level) -> dict:
    found = quality[:, 0] > 0
    emb[~found] = 0
    probs[~found] = 0
    pe, pp, nf = pool_face_frames(emb, probs, found, offsets)
    tmp = out.with_suffix(".tmp")
    with h5py.File(tmp, "w") as f:
        f.create_dataset("embeddings", data=emb, chunks=(256, EMBED_DIM))
        f.create_dataset("fer_probs", data=probs)
        f.create_dataset("quality", data=quality)
        f.create_dataset("frozen", data=frozen.astype(np.int8))
        f.create_dataset("pooled_embed", data=pe.astype(np.float16))
        f.create_dataset("pooled_ferprobs", data=pp)
        f.create_dataset("n_face_frames", data=nf)
        f.create_dataset("utt_offsets", data=offsets)
        f.create_dataset("utterance_ids", data=np.array(utt_ids, dtype="S"))
        f["quality"].attrs["fields"] = list(QUALITY_FIELDS)
        f.attrs["condition"], f.attrs["level"] = cond or "clean", level
    finish(tmp, out)
    return {"face_found_pct": round(100 * float(found.mean()), 2),
            "utterances_without_face": int((nf == 0).sum())}


def identity_or(cond: str | None, level: int, img: np.ndarray) -> np.ndarray:
    """cond None = the clean control: the same pipeline with no damage applied."""
    return img if cond is None else degrade_frame(img, cond, level)


def dialog_blocks(utt_ids, n_utt: int) -> list[tuple[int, int]]:
    """(first, last+1) utterance index of each dialog; the face files store dialogs contiguously,
    exactly as the clean extraction did, so the speaker anchor is computed per dialog and side."""
    blocks, start = [], 0
    for u in range(1, n_utt + 1):
        if u == n_utt or utt_ids[u].rsplit("_", 1)[0] != utt_ids[start].rsplit("_", 1)[0]:
            blocks.append((start, u))
            start = u
    names = [utt_ids[a].rsplit("_", 1)[0] for a, _ in blocks]
    assert len(names) == len(set(names)), "dialogs are not stored contiguously"
    return blocks


def run_video_signal(cond: str, level: int, panels_h5: h5py.File, utt_ids, offsets, n_utt: int,
                     mtcnn, encoder: FaceEncoder, out: Path, log: RunLog, margin: float = 0.2) -> dict:
    """Per-frame degradations: degrade panel -> detect -> select -> crop -> encode (one dialog at a time).
    Same steps and thresholds as scripts/extract_face_crops.py + scripts/embed_faces.py on clean video."""
    n = int(offsets[n_utt])
    emb = np.zeros((n, EMBED_DIM), dtype=np.float16)
    probs = np.zeros((n, 7), dtype=np.float16)
    quality = np.zeros((n, len(QUALITY_FIELDS)), dtype=np.float32)
    t0 = time.time()
    blocks = [] if cond == "face_missing" else dialog_blocks(utt_ids, n_utt)   # black frames: no face
    for bi, (ua, ub) in enumerate(blocks):
        a0, b0 = int(offsets[ua]), int(offsets[ub])
        raw = panels_h5["panels"][a0:b0]
        widths = panels_h5["panel_width"][a0:b0]
        sides = panels_h5["side"][a0:b0]
        crops = np.zeros((b0 - a0, 112, 112, 3), dtype=np.uint8)
        imgs = [identity_or(cond, level, raw[k, :, :int(widths[k])]) for k in range(b0 - a0)]
        # one utterance per MTCNN call, as in the clean run: MTCNN boxes shift by up to ~2 px with
        # the batch size, and per-utterance batches reproduce the clean boxes exactly (checked)
        dets = []
        for u in range(ua, ub):
            dets += detect_all(mtcnn, np.stack(imgs[int(offsets[u]) - a0:int(offsets[u + 1]) - a0]))
        anchors = {s: dialog_anchor([d for d, sd in zip(dets, sides) if sd == s]) for s in (0, 1)}
        for k, (boxes, pr) in enumerate(dets):
            box, prob, n_faces = select_face(boxes, pr, anchors[int(sides[k])])
            if box is None:
                quality[a0 + k, 1], quality[a0 + k, 5] = prob, n_faces
                continue
            crops[k] = square_crop(imgs[k], box, margin)
            bright, sharp = image_quality(crops[k])
            quality[a0 + k] = (1.0, prob, float(box[3] - box[1]), bright, sharp, n_faces)
        emb[a0:b0], probs[a0:b0] = encoder(crops)
        if (bi + 1) % 25 == 0:
            log(f"    dialog {bi + 1}/{len(blocks)}, {(time.time() - t0) / 60:.1f} min")
    stats = write_video(out, emb, probs, quality, np.zeros(n, dtype=bool), offsets[:n_utt + 1],
                        utt_ids[:n_utt], cond, level)
    return {**stats, "minutes": round((time.time() - t0) / 60, 1), "frames": n}


def run_video_freeze(level: int, clean: dict, utt_ids, offsets, n_utt: int, out: Path) -> dict:
    """Frame loss: each sampled frame shows the last frame received (or nothing yet)."""
    n = int(offsets[n_utt])
    emb = np.zeros((n, EMBED_DIM), dtype=np.float16)
    probs = np.zeros((n, 7), dtype=np.float16)
    quality = np.zeros((n, len(QUALITY_FIELDS)), dtype=np.float32)
    frozen = np.zeros(n, dtype=bool)
    for u in range(n_utt):
        a, b = int(offsets[u]), int(offsets[u + 1])
        src, lost = frame_sources(b - a, "frame_loss", level, utt_ids[u])
        frozen[a:b] = lost
        ok = src >= 0
        idx = a + src[ok]
        emb[a:b][ok] = clean["embeddings"][idx]
        probs[a:b][ok] = clean["fer_probs"][idx]
        quality[a:b][ok] = clean["quality"][idx]
    return write_video(out, emb, probs, quality, frozen, offsets[:n_utt + 1], utt_ids[:n_utt], "frame_loss", level)


# ------------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modality", choices=["audio", "video", "both"], default="both")
    ap.add_argument("--limit", type=int, default=None, help="only the first N utterances (smoke test)")
    ap.add_argument("--out-name", default="degraded")
    args = ap.parse_args()

    paths = load_paths()
    feat = paths["processed_dir"] / "features"
    out_root = feat / args.out_name
    # audio and video can run as two processes at once, each with its own log folder
    base = "degraded_features" if args.out_name == "degraded" else f"{args.out_name}_features"
    res_dir = paths["results_dir"] / base / args.modality
    log = RunLog(res_dir, f"Degraded test inputs ({args.modality})")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    with h5py.File(feat / "iemocap_face_crops.h5", "r") as f:
        offsets = f["utt_offsets"][()]
        utt_ids = [u.decode() for u in f["utterance_ids"][()]]
    n_utt = args.limit or len(utt_ids)
    meta = pd.read_csv(paths["processed_dir"] / "iemocap_metadata_4class.csv").set_index("utterance_id")
    meta = meta.loc[utt_ids[:n_utt]].reset_index()       # same utterance order as the face files

    plan = []
    if args.modality in ("audio", "both"):
        plan += [("audio", None, 0)] + [("audio", c, lv) for c, lv in order_conditions("audio")]
    if args.modality in ("video", "both"):
        plan += [("video", None, 0)] + [("video", c, lv) for c, lv in order_conditions("video")]
    log.save_config({"utterances": n_utt, "conditions": [f"{m}:{c or 'clean'}_L{lv}" for m, c, lv in plan],
                     "seq_layers": SEQ_LAYERS, "mtcnn_calls": "one utterance per call, as in the clean extraction",
                     "seed": "src.degradation.protocol.DEFAULT_SEED (per condition/level/utterance)",
                     "levels": {c: [describe(c, lv) for lv in ((1, 2, 3) if len(conditions()[c].levels) > 1 else (1,))]
                                for c in conditions()}})
    log(f"{n_utt} utterances, {len(plan)} conditions -> {out_root}")

    summary_path = res_dir / "condition_summary.csv"
    summary = pd.read_csv(summary_path).to_dict("records") if summary_path.exists() else []
    ext = mtcnn = encoder = clean_video = panels_h5 = None
    for modality, cond, lv in plan:
        name = f"{cond or 'clean'}_L{lv}"
        out = out_root / modality / f"{name}.h5"
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.exists():
            log(f"skip {modality}/{name} (already done)")
            continue
        log(f"start {modality}/{name}: {describe(cond, lv) if cond else 'no damage (clean reference)'}")
        if modality == "audio":
            ext = ext or Wav2Vec2LayerExtractor(device=device)
            stats = run_audio(cond, lv, meta, ext, out, log)
        elif cond == "frame_loss":
            if clean_video is None:
                with h5py.File(feat / "iemocap_face_resnet50_frames.h5", "r") as f:
                    clean_video = {k: f[k][()] for k in ("embeddings", "fer_probs", "quality")}
            stats = run_video_freeze(lv, clean_video, utt_ids, offsets, n_utt, out)
        else:
            if mtcnn is None:
                from facenet_pytorch import MTCNN
                mtcnn = MTCNN(keep_all=True, device=device)
                encoder = FaceEncoder(paths["results_dir"] / "face_encoder" / "checkpoints" / "fer_resnet50_best.pt", device)
                panels_h5 = h5py.File(feat / "iemocap_speaker_panels.h5", "r")
            stats = run_video_signal(cond, lv, panels_h5, utt_ids, offsets, n_utt, mtcnn, encoder, out, log)
        row = {"modality": modality, "condition": cond or "clean", "level": lv,
               "setting": describe(cond, lv) if cond else "original", **stats}
        summary = [s for s in summary if not (s["modality"] == modality and s["condition"] == row["condition"]
                                              and s["level"] == lv)] + [row]
        pd.DataFrame(summary).to_csv(summary_path, index=False)
        log(f"done  {modality}/{name}: " + ", ".join(f"{k} {v}" for k, v in stats.items()))
    if panels_h5 is not None:
        panels_h5.close()
    log("RESULT all requested conditions done")
    log.close()


if __name__ == "__main__":
    main()
