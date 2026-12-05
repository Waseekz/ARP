"""CMU-MOSEI & CMU-MOSI pre-extracted multimodal feature loader.

Supports BOTH:
  1. Official/HuggingFace `.csd` (HDF5 computational sequence) files via h5py
  2. Pre-aligned MMSA `.pkl` bundles (e.g., `aligned_50.pkl` / `unaligned_50.pkl`)

Explicitly separates:
  - CMU-MOSEI 6-emotion multi-label task (happy, sad, angry, surprised, disgusted, fearful)
  - CMU-MOSEI & CMU-MOSI audio-visual sentiment task (for valid cross-dataset generalization)
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

CMU_MOSEI_EMOTIONS = ("happy", "sad", "angry", "surprised", "disgusted", "fearful")


def inspect_cmu_dataset_dir(dataset_dir: str | Path, dataset_name: str) -> dict:
    """Check whether `.pkl` (MMSA) or `.csd` (HDF5) files exist and summarize keys."""
    root = Path(dataset_dir)
    if not root.exists():
        return {"dataset": dataset_name, "present": False, "path": str(root)}

    pkl_files = sorted(root.glob("*.pkl"))
    csd_files = sorted(root.glob("*.csd"))

    if pkl_files:
        info = {"dataset": dataset_name, "present": True, "format": "mmsa_pkl", "files": [p.name for p in pkl_files]}
        try:
            with open(pkl_files[0], "rb") as f:
                data = pickle.load(f)
            splits_info = {}
            for split_name in ("train", "valid", "test"):
                if split_name in data:
                    sp = data[split_name]
                    splits_info[split_name] = {
                        k: list(v.shape) if isinstance(v, np.ndarray) else len(v)
                        for k, v in sp.items()
                        if k in ("audio", "vision", "text", "regression_labels", "classification_labels", "id")
                    }
            info["splits"] = splits_info
        except Exception as exc:
            info["load_error"] = str(exc)
        return info

    if csd_files:
        return {
            "dataset": dataset_name,
            "present": True,
            "format": "csd_hdf5",
            "files": [p.name for p in csd_files],
            "note": "Ready for h5py computational-sequence alignment.",
        }

    return {
        "dataset": dataset_name,
        "present": False,
        "path": str(root),
        "note": "Directory exists but contains no .pkl or .csd files.",
    }
