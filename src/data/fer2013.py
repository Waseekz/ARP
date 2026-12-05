"""FER2013 dataset loader, official split verifier, and preprocessing utilities (TC01)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

FER2013_CLASSES = ("angry", "disgust", "fear", "happy", "sad", "surprise", "neutral")
FER2013_SPLITS = ("Training", "PublicTest", "PrivateTest")


def parse_fer2013_csv(csv_path: str | Path) -> dict[str, dict[str, np.ndarray]]:
    """Decode official fer2013.csv into normalized [0, 1] 48x48 splits.

    Returns:
        dict mapping split name ('Training', 'PublicTest', 'PrivateTest') to
        {'images': float32 array (N, 48, 48) in [0, 1], 'labels': int64 array (N,)}.
    """
    df = pd.read_csv(csv_path)
    required_cols = {"emotion", "pixels", "Usage"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"FER2013 CSV missing required columns: {sorted(missing)}")

    splits: dict[str, dict[str, np.ndarray]] = {}
    for usage, group in df.groupby("Usage", sort=False):
        pixels = np.vstack(
            [np.fromstring(p, dtype=np.float32, sep=" ") for p in group["pixels"].values]
        )
        if pixels.shape[1] != 48 * 48:
            raise ValueError(f"Expected 2304 pixels per image, got {pixels.shape[1]}")
        images = (pixels.reshape(-1, 48, 48) / 255.0).astype(np.float32)
        labels = group["emotion"].to_numpy(dtype=np.int64)
        splits[str(usage)] = {"images": images, "labels": labels}
    return splits


def audit_fer2013_dir(fer_dir: str | Path) -> dict:
    """Inspect either fer2013.csv or image-folder format (train/ + test/)."""
    root = Path(fer_dir)
    if not root.exists():
        return {"present": False, "path": str(root)}

    csv_candidates = list(root.glob("*.csv"))
    if csv_candidates:
        csv_path = csv_candidates[0]
        splits = parse_fer2013_csv(csv_path)
        summary = {}
        for split_name, payload in splits.items():
            imgs, labels = payload["images"], payload["labels"]
            counts = {
                FER2013_CLASSES[i]: int((labels == i).sum())
                for i in range(len(FER2013_CLASSES))
            }
            summary[split_name] = {
                "count": int(len(labels)),
                "shape": list(imgs.shape),
                "min": float(imgs.min()),
                "max": float(imgs.max()),
                "class_counts": counts,
            }
        return {"present": True, "format": "csv", "file": str(csv_path), "splits": summary}

    # Image folder format (e.g., Kaggle msambare/fer2013: train/<emotion>/*.jpg, test/<emotion>/*.jpg)
    folder_summary = {}
    for split_folder in ("train", "val", "test"):
        sp = root / split_folder
        if sp.is_dir():
            counts = {}
            total = 0
            for cls_name in FER2013_CLASSES:
                cls_dir = sp / cls_name
                n = len(list(cls_dir.glob("*.*"))) if cls_dir.is_dir() else 0
                counts[cls_name] = n
                total += n
            folder_summary[split_folder] = {"count": total, "class_counts": counts}

    if folder_summary:
        return {"present": True, "format": "image_folder", "path": str(root), "splits": folder_summary}

    return {"present": False, "path": str(root), "note": "Directory exists but no CSV or train/test folders found."}
