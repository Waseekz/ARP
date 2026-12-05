"""Extract utterance-level vocal features for the IEMOCAP 4-class subset.

Outputs (in <processed_dir>/features/):
  iemocap_wav2vec2_base_pooled.npz  features (N, 13, 1536) float16, utterance_ids (N,)
  iemocap_egemaps_v02.npz           features (N, 88)       float32, utterance_ids, feature_names

Usage:
  python scripts/extract_audio_features.py --features wav2vec2 egemaps
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.features.audio import Wav2Vec2LayerExtractor, egemaps_extractor, load_wav  # noqa: E402
from src.utils.config import load_paths  # noqa: E402


def extract_wav2vec2(meta: pd.DataFrame, out_path: Path) -> None:
    ext = Wav2Vec2LayerExtractor()
    feats = np.zeros((len(meta), ext.num_layers, 2 * ext.hidden_size), dtype=np.float16)
    t0 = time.time()
    for i, wav_path in enumerate(meta["wav_path"]):
        feats[i] = ext.pooled(load_wav(wav_path)).astype(np.float16)
        if (i + 1) % 500 == 0 or i + 1 == len(meta):
            print(f"  wav2vec2 {i + 1}/{len(meta)}  {time.time() - t0:.0f}s", flush=True)
    if not np.isfinite(feats).all():
        raise RuntimeError("non-finite values in wav2vec2 features")
    np.savez(out_path, features=feats, utterance_ids=meta["utterance_id"].to_numpy(dtype=str))
    print(f"saved {out_path}  shape {feats.shape}", flush=True)


def extract_egemaps(meta: pd.DataFrame, out_path: Path) -> None:
    smile = egemaps_extractor()
    rows = []
    t0 = time.time()
    for i, wav_path in enumerate(meta["wav_path"]):
        rows.append(smile.process_signal(load_wav(wav_path), 16_000).to_numpy()[0])
        if (i + 1) % 500 == 0 or i + 1 == len(meta):
            print(f"  eGeMAPS {i + 1}/{len(meta)}  {time.time() - t0:.0f}s", flush=True)
    feats = np.stack(rows).astype(np.float32)
    if not np.isfinite(feats).all():
        raise RuntimeError("non-finite values in eGeMAPS features")
    np.savez(
        out_path,
        features=feats,
        utterance_ids=meta["utterance_id"].to_numpy(dtype=str),
        feature_names=np.array(smile.feature_names, dtype=str),
    )
    print(f"saved {out_path}  shape {feats.shape}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", nargs="+", choices=["wav2vec2", "egemaps"], default=["wav2vec2", "egemaps"])
    ap.add_argument("--limit", type=int, default=None, help="only the first N utterances (smoke test)")
    args = ap.parse_args()

    paths = load_paths()
    meta = pd.read_csv(paths["processed_dir"] / "iemocap_metadata_4class.csv")
    if args.limit:
        meta = meta.head(args.limit)
    missing = (~meta["wav_exists"]).sum()
    if missing:
        raise FileNotFoundError(f"{missing} wav files missing; rerun scripts/audit_datasets.py")

    out_dir = paths["processed_dir"] / "features"
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_first{args.limit}" if args.limit else ""
    print(f"{len(meta)} utterances -> {out_dir}", flush=True)
    if "wav2vec2" in args.features:
        extract_wav2vec2(meta, out_dir / f"iemocap_wav2vec2_base_pooled{suffix}.npz")
    if "egemaps" in args.features:
        extract_egemaps(meta, out_dir / f"iemocap_egemaps_v02{suffix}.npz")


if __name__ == "__main__":
    main()
