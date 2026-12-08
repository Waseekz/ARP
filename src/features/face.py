"""Facial-stream preprocessing shared by FER2013 training and IEMOCAP face extraction.

Design choices (all deliberate, see docs/EXPERIMENT_LOG.md):
  * The face encoder is trained on FER2013 (48x48 grayscale). IEMOCAP face crops are
    converted to the same format (grayscale, 48x48) before encoding, so the encoder sees
    the same kind of input at train and test time.
  * IEMOCAP dialog videos are 720x480 split-screen: the LEFT panel shows the actor wearing
    motion-capture markers (gender = letter after the session number in the dialog id,
    e.g. Ses01F -> female), the RIGHT panel shows the other actor. The speaker's panel is
    therefore known from metadata (verified by eye on all 5 sessions).
  * Per-frame quality cues (detection confidence, face size, brightness, sharpness, number
    of faces) are saved now because the planned reliability-aware fusion model uses them.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
import torch
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Split-screen panel rectangles in the 720x480 IEMOCAP frame: (x0, y0, x1, y1)
PANELS = {"left": (0, 118, 359, 364), "right": (360, 118, 720, 364)}
CROP_SIZE = 112
QUALITY_FIELDS = ("face_found", "det_prob", "face_height_px", "brightness", "sharpness", "n_faces")


# --------------------------------------------------------------------------- FER input
def fer_input(x: torch.Tensor, out_size: int = 224, augment: bool = False,
              generator: torch.Generator | None = None) -> torch.Tensor:
    """(B, 1, H, W) uint8/float grayscale -> (B, 3, out, out) ImageNet-normalised tensor.

    With ``augment`` a random affine (rotation +/-10 deg, scale 0.9-1.1, shift +/-8 %,
    horizontal flip) is applied in the same resampling step as the resize, on the GPU.
    """
    x = x.float()
    if x.max() > 1.5:
        x = x / 255.0
    b = x.shape[0]
    if augment:
        dev = x.device

        def rnd(lo, hi):
            return lo + (hi - lo) * torch.rand(b, generator=generator).to(dev)

        ang = rnd(-10, 10) * math.pi / 180
        scale = rnd(0.9, 1.1)
        flip = torch.where(torch.rand(b, generator=generator).to(dev) < 0.5, -1.0, 1.0)
        cos, sin = torch.cos(ang) / scale, torch.sin(ang) / scale
        theta = torch.stack([
            torch.stack([cos * flip, -sin, rnd(-0.08, 0.08)], dim=1),
            torch.stack([sin * flip, cos, rnd(-0.08, 0.08)], dim=1),
        ], dim=1)
        grid = F.affine_grid(theta, (b, 1, out_size, out_size), align_corners=False)
        x = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)
    else:
        x = F.interpolate(x, size=(out_size, out_size), mode="bilinear", align_corners=False)
    x = x.repeat(1, 3, 1, 1)
    mean = torch.tensor(IMAGENET_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


def to_fer_gray48(crops_rgb: np.ndarray) -> np.ndarray:
    """(n, H, W, 3) uint8 RGB face crops -> (n, 1, 48, 48) uint8 grayscale (FER2013 format)."""
    out = np.zeros((len(crops_rgb), 1, 48, 48), dtype=np.uint8)
    for i, c in enumerate(crops_rgb):
        out[i, 0] = cv2.resize(cv2.cvtColor(c, cv2.COLOR_RGB2GRAY), (48, 48), interpolation=cv2.INTER_AREA)
    return out


# ------------------------------------------------------------------ IEMOCAP geometry
def speaker_side(dialog_id: str, speaker_gender: str) -> str:
    """Panel showing the speaker: left = motion-capture actor (gender in the dialog id)."""
    mocap_gender = dialog_id[5]  # 'Ses01F_impro01' -> 'F'
    if mocap_gender not in "FM" or speaker_gender not in "FM":
        raise ValueError(f"cannot parse genders from {dialog_id!r} / {speaker_gender!r}")
    return "left" if speaker_gender == mocap_gender else "right"


def panel(frame: np.ndarray, side: str) -> np.ndarray:
    x0, y0, x1, y1 = PANELS[side]
    return frame[y0:y1, x0:x1]


def sample_times(start: float, end: float, fps: float = 2.0, min_frames: int = 4,
                 max_frames: int = 16) -> np.ndarray:
    """Evenly spaced frame times (s) inside [start, end]: ~fps per second, clamped to [min, max]."""
    dur = max(end - start, 1e-3)
    n = int(min(max_frames, max(min_frames, math.ceil(dur * fps))))
    return start + (np.arange(n) + 0.5) * dur / n


# ------------------------------------------------------------------ face selection
MIN_DET_PROB = 0.90      # false detections (arms, hands, crew) scored 0.73-0.89 in the visual check
ANCHOR_PROB = 0.99       # only very confident faces define where the speaker usually sits
MAX_ANCHOR_DIST = 2.5    # reject candidates farther than this many face-heights from the anchor


def box_center(box) -> np.ndarray:
    return np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2], dtype=np.float64)


def dialog_anchor(detections) -> tuple[np.ndarray, float] | None:
    """Median centre and height of the most confident face per frame (prob >= ANCHOR_PROB).

    ``detections`` is a list of (boxes (k, 4) or None, probs (k,) or None) for one panel side
    of one dialog. Returns None if no frame has a very confident face.
    """
    centers, heights = [], []
    for boxes, probs in detections:
        if boxes is None or len(boxes) == 0:
            continue
        k = int(np.argmax(probs))
        if probs[k] >= ANCHOR_PROB:
            centers.append(box_center(boxes[k]))
            heights.append(boxes[k][3] - boxes[k][1])
    if not centers:
        return None
    return np.median(np.stack(centers), axis=0), float(np.median(heights))


def select_face(boxes, probs, anchor) -> tuple[np.ndarray | None, float, int]:
    """Pick the speaker's face among MTCNN candidates.

    Candidates need prob >= MIN_DET_PROB; with an anchor, the candidate nearest the anchor
    is chosen and rejected if farther than MAX_ANCHOR_DIST face-heights; without an anchor,
    the most confident candidate is chosen. Returns (box or None, prob, n_candidates).
    """
    if boxes is None or len(boxes) == 0:
        return None, 0.0, 0
    keep = np.where(np.asarray(probs) >= MIN_DET_PROB)[0]
    if len(keep) == 0:
        return None, float(np.max(probs)), 0
    if anchor is None:
        k = keep[int(np.argmax(np.asarray(probs)[keep]))]
        return np.asarray(boxes[k]), float(probs[k]), len(keep)
    center, height = anchor
    dists = np.array([np.linalg.norm(box_center(boxes[i]) - center) for i in keep])
    j = int(np.argmin(dists))
    if dists[j] > MAX_ANCHOR_DIST * height:
        return None, float(probs[keep[j]]), len(keep)
    return np.asarray(boxes[keep[j]]), float(probs[keep[j]]), len(keep)


# ----------------------------------------------------------------- crops and quality
def square_crop(img: np.ndarray, box, margin: float = 0.2, size: int = CROP_SIZE) -> np.ndarray:
    """Square crop around a face box (x0, y0, x1, y1) with a relative margin, resized to ``size``."""
    x0, y0, x1, y1 = [float(v) for v in box]
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    half = max(x1 - x0, y1 - y0) * (1 + margin) / 2
    h, w = img.shape[:2]
    a0, b0 = int(round(cx - half)), int(round(cy - half))
    a1, b1 = int(round(cx + half)), int(round(cy + half))
    pad = max(0, -a0, -b0, a1 - w, b1 - h)
    if pad:
        img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        a0, b0, a1, b1 = a0 + pad, b0 + pad, a1 + pad, b1 + pad
    crop = img[b0:b1, a0:a1]
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)


def pool_face_frames(emb: np.ndarray, probs: np.ndarray, found: np.ndarray,
                     offsets: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-utterance pooling over frames with a face: mean + std of embeddings (N, 1, 2D),
    mean + std of FER probabilities (N, 1, 2C), and the number of face frames (N,).
    Utterances without any face get all-zero vectors."""
    n = len(offsets) - 1
    pe = np.zeros((n, 1, 2 * emb.shape[1]), dtype=np.float32)
    pp = np.zeros((n, 1, 2 * probs.shape[1]), dtype=np.float32)
    nf = np.zeros(n, dtype=np.int32)
    for u in range(n):
        a, b = offsets[u], offsets[u + 1]
        m = found[a:b]
        nf[u] = int(m.sum())
        if nf[u]:
            e, p = emb[a:b][m].astype(np.float32), probs[a:b][m].astype(np.float32)
            pe[u, 0] = np.concatenate([e.mean(0), e.std(0)])
            pp[u, 0] = np.concatenate([p.mean(0), p.std(0)])
    return pe, pp, nf


def image_quality(crop_rgb: np.ndarray) -> tuple[float, float]:
    """(brightness in [0, 1], sharpness = variance of the Laplacian) of an RGB crop."""
    gray = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY)
    return float(gray.mean() / 255.0), float(cv2.Laplacian(gray, cv2.CV_64F).var())
