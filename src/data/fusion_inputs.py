"""Face + voice model inputs for IEMOCAP, clean or under one telehealth degradation.

Every array is in the order of the utterance ids passed in (normally the metadata CSV),
so all models see the same rows. Sources:

  voice pooled  (N, 13, 1536)  wav2vec 2.0, 13 layers, mean+std over time
  face pooled   (N, 4096)      FER ResNet-50 embedding, mean+std over frames with a face
  face_frames_n (N,)           frames with a face (0 = no face seen in the utterance)
  audio seq     flat (Fa, 768) wav2vec 2.0 mean of layers 6-8, averaged over 4 frames
                               (50 -> 12.5 tokens per second); audio_start / audio_len per utterance
  video seq     flat (Fv, 2048) per-frame face embedding (zeros where no face);
                               video_found per frame; video_start / video_len per utterance

``audio`` / ``video`` are "clean" or a degraded file name such as "background_noise_L2"
(data/processed/features/degraded/<modality>/<name>.h5, see scripts/extract_degraded_features.py).
"clean" uses the original feature files the baselines were trained on.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

AUDIO_POOL = 4      # wav2vec 2.0 frames averaged per audio token (50 fps -> 12.5 tokens/s)


@dataclass
class FusionInputs:
    utterance_ids: np.ndarray
    voice_pooled: np.ndarray
    face_pooled: np.ndarray
    face_frames_n: np.ndarray
    audio_seq: np.ndarray | None = None
    audio_start: np.ndarray | None = None
    audio_len: np.ndarray | None = None
    video_seq: np.ndarray | None = None
    video_found: np.ndarray | None = None
    video_start: np.ndarray | None = None
    video_len: np.ndarray | None = None
    audio_source: str = "clean"
    video_source: str = "clean"


def _positions(file_ids, wanted) -> np.ndarray:
    pos = {(u.decode() if isinstance(u, bytes) else str(u)): i for i, u in enumerate(file_ids)}
    missing = [u for u in wanted if u not in pos]
    if missing:
        raise KeyError(f"{len(missing)} utterances missing, e.g. {missing[:3]}")
    return np.array([pos[u] for u in wanted])


def pool_tokens(x: np.ndarray, k: int = AUDIO_POOL) -> np.ndarray:
    """Average every k consecutive frames (the last window may be shorter): (T, D) -> (ceil(T/k), D)."""
    starts = np.arange(0, len(x), k)
    sums = np.add.reduceat(x.astype(np.float32), starts, axis=0)
    counts = np.minimum(k, len(x) - starts)[:, None]
    return sums / counts


def _audio_seq(path: Path, pos: np.ndarray):
    with h5py.File(path, "r") as f:
        off = f["seq_offsets"][()]
        seq = f["seq"]
        n_tok = np.ceil(np.diff(off) / AUDIO_POOL).astype(np.int64)
        start_file = np.concatenate([[0], np.cumsum(n_tok)[:-1]])
        flat = np.zeros((int(n_tok.sum()), seq.shape[1]), dtype=np.float16)
        block = 400                                            # utterances read per h5 call
        for b0 in range(0, len(off) - 1, block):
            b1 = min(b0 + block, len(off) - 1)
            raw = seq[off[b0]:off[b1]]
            for u in range(b0, b1):
                t = pool_tokens(raw[off[u] - off[b0]:off[u + 1] - off[b0]])
                flat[start_file[u]:start_file[u] + len(t)] = t
    return flat, start_file[pos], n_tok[pos]


def load_fusion_inputs(utterance_ids, feat_dir: Path, audio: str = "clean", video: str = "clean",
                       sequences: bool = True) -> FusionInputs:
    feat_dir = Path(feat_dir)
    ids = [str(u) for u in utterance_ids]
    deg = feat_dir / "degraded"

    # voice
    if audio == "clean":
        z = np.load(feat_dir / "iemocap_wav2vec2_base_pooled.npz", allow_pickle=False)
        voice = z["features"][_positions(z["utterance_ids"], ids)]
        a_path = deg / "audio" / "clean_L0.h5"
    else:
        a_path = deg / "audio" / f"{audio}.h5"
        with h5py.File(a_path, "r") as f:
            voice = f["pooled"][()][_positions(f["utterance_ids"][()], ids)]

    # face
    if video == "clean":
        z = np.load(feat_dir / "iemocap_face_resnet50_pooled.npz", allow_pickle=False)
        p = _positions(z["utterance_ids"], ids)
        face, n_face = z["features"][p][:, 0], z["n_face_frames"][p]
        v_path = feat_dir / "iemocap_face_resnet50_frames.h5"
    else:
        v_path = deg / "video" / f"{video}.h5"
        with h5py.File(v_path, "r") as f:
            p = _positions(f["utterance_ids"][()], ids)
            face, n_face = f["pooled_embed"][()][p][:, 0], f["n_face_frames"][()][p]

    out = FusionInputs(np.array(ids), voice.astype(np.float16), face.astype(np.float16),
                       n_face.astype(np.int32), audio_source=audio, video_source=video)
    if not sequences:
        return out

    with h5py.File(a_path, "r") as f:
        pa = _positions(f["utterance_ids"][()], ids)
    out.audio_seq, out.audio_start, out.audio_len = _audio_seq(a_path, pa)

    with h5py.File(v_path, "r") as f:
        pv = _positions(f["utterance_ids"][()], ids)
        off = f["utt_offsets"][()]
        out.video_seq = f["embeddings"][()].astype(np.float16)
        out.video_found = f["quality"][:, 0] > 0
    out.video_start, out.video_len = off[:-1][pv], np.diff(off)[pv]
    return out
