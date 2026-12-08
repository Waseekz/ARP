"""Video degradations that simulate a poor telehealth call (RGB uint8 frames in and out).

Per-frame degradations are applied to the speaker's whole camera panel *before* face
detection, so detection, cropping and encoding all see the damaged image, as in a real call.
Frame loss acts on the sequence of sampled frames: a lost frame is replaced by the last
frame that arrived, i.e. the picture freezes.
"""

from __future__ import annotations

import cv2
import numpy as np


def low_resolution(img: np.ndarray, scale: float) -> np.ndarray:
    """Send the picture at ``scale`` of its size and show it enlarged back (blurry, blocky)."""
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def low_light(img: np.ndarray, gamma: float, brightness: float) -> np.ndarray:
    """Under-exposed camera: darken mid-tones with a gamma curve, then scale brightness."""
    x = (img.astype(np.float32) / 255.0) ** gamma * brightness
    return np.clip(np.round(x * 255.0), 0, 255).astype(np.uint8)


def jpeg_compression(img: np.ndarray, quality: int) -> np.ndarray:
    """Heavy lossy compression (JPEG at ``quality``): blocking and smearing artefacts."""
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def blank(img: np.ndarray) -> np.ndarray:
    """Face missing: the video stream is absent (black frame)."""
    return np.zeros_like(img)


def freeze_map(n_frames: int, drop_rate: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Which delivered frame is shown at each step when frames are lost.

    Returns (source index per frame, frozen flag per frame). A lost frame shows the last
    delivered one; if the very first frames are lost there is nothing to show yet (index -1).
    """
    lost = rng.random(n_frames) < drop_rate
    src = np.full(n_frames, -1, dtype=np.int64)
    last = -1
    for i in range(n_frames):
        if not lost[i]:
            last = i
        src[i] = last
    return src, lost
