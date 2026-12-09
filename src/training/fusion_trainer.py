"""Training loop and input preparation for the fusion models (one LOSO fold at a time).

The loop follows src/training/pooled_classifier.py exactly (class-weighted cross-entropy,
AdamW, early stopping on validation UA, best-validation weights restored), so fusion and
unimodal results differ only in the model, never in the protocol. Normalisation statistics
come from the training rows only and are saved with each model, so a saved fold model can
later be run on damaged inputs (scripts/evaluate_degraded.py) with the same preprocessing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch
from torch import nn

from src.data.fusion_inputs import FusionInputs
from src.evaluation.metrics import classification_metrics
from src.models.fusion import EarlyFusion, MulT
from src.utils.seed import set_seed


@dataclass
class FitConfig:
    lr: float = 1e-3
    weight_decay: float = 1e-2
    batch_size: int = 64
    max_epochs: int = 100
    patience: int = 12
    grad_clip: float | None = None


# MulT is a transformer: smaller step, gradient clipping and fewer epochs (it converges faster)
MULT_FIT = FitConfig(lr=5e-4, weight_decay=1e-2, batch_size=32, max_epochs=60, patience=10, grad_clip=1.0)


def class_weights(y: np.ndarray, num_classes: int) -> np.ndarray:
    counts = np.bincount(y, minlength=num_classes).astype(np.float32)
    return counts.sum() / (num_classes * np.maximum(counts, 1))


def fit_classifier(build_model: Callable[[], nn.Module], forward: Callable[[nn.Module, np.ndarray], torch.Tensor],
                   y: np.ndarray, idx_tr: np.ndarray, idx_val: np.ndarray, idx_te: np.ndarray,
                   num_classes: int, seed: int, cfg: FitConfig, device: str, eval_batch: int = 256) -> dict:
    """``forward(model, rows)`` returns logits for the given row indices of the full data."""
    set_seed(seed)
    model = build_model().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    loss_fn = nn.CrossEntropyLoss(weight=torch.from_numpy(class_weights(y[idx_tr], num_classes)).to(device))
    yt = torch.from_numpy(y).long().to(device)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    def predict(rows: np.ndarray) -> np.ndarray:
        model.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(rows), eval_batch):
                out.append(torch.softmax(forward(model, rows[i:i + eval_batch]), -1).float().cpu().numpy())
        return np.concatenate(out)

    best_ua, best_state, best_epoch, bad, history = -1.0, None, 0, 0, []
    for epoch in range(cfg.max_epochs):
        model.train()
        perm = idx_tr[torch.randperm(len(idx_tr), generator=gen).numpy()]
        loss_sum = 0.0
        for i in range(0, len(perm), cfg.batch_size):
            rows = perm[i:i + cfg.batch_size]
            opt.zero_grad()
            loss = loss_fn(forward(model, rows), yt[torch.from_numpy(rows).to(device)])
            loss.backward()
            if cfg.grad_clip:
                nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            loss_sum += float(loss.detach()) * len(rows)
        val_m = classification_metrics(y[idx_val], predict(idx_val).argmax(1), num_classes)
        history.append({"epoch": epoch, "train_loss": loss_sum / len(perm), "val_wa": val_m["wa"],
                        "val_ua": val_m["ua"], "val_macro_f1": val_m["macro_f1"]})
        if val_m["ua"] > best_ua:
            best_ua, best_epoch, bad = val_m["ua"], epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    model.load_state_dict(best_state)
    probs = predict(idx_te)
    return {"metrics": classification_metrics(y[idx_te], probs.argmax(1), num_classes), "probs": probs,
            "val_probs": predict(idx_val), "val_ua": best_ua, "best_epoch": best_epoch, "history": history,
            "state_dict": {k: v.cpu() for k, v in best_state.items()}, "model": model,
            "n_train": int(len(idx_tr)), "n_val": int(len(idx_val))}


# ------------------------------------------------------------------ normalisation stats
def fit_stats(data: FusionInputs, train_rows: np.ndarray, sequences: bool) -> dict[str, np.ndarray]:
    """Mean/std per feature from the training rows only (faces: only frames/utterances with a face)."""
    v = data.voice_pooled[train_rows].astype(np.float32)
    has_face = train_rows[data.face_frames_n[train_rows] > 0]
    f = data.face_pooled[has_face].astype(np.float32)
    st = {"voice_mu": v.mean(0), "voice_sd": v.std(0) + 1e-6, "face_mu": f.mean(0), "face_sd": f.std(0) + 1e-6}
    if sequences:
        a_rows = np.concatenate([np.arange(s, s + n) for s, n in zip(data.audio_start[train_rows], data.audio_len[train_rows])])
        v_rows = np.concatenate([np.arange(s, s + n) for s, n in zip(data.video_start[train_rows], data.video_len[train_rows])])
        v_rows = v_rows[data.video_found[v_rows]]
        st["audio_mu"], st["audio_sd"] = _mean_std(data.audio_seq, a_rows)
        st["video_mu"], st["video_sd"] = _mean_std(data.video_seq, v_rows)
    return st


def _mean_std(table: np.ndarray, rows: np.ndarray, chunk: int = 20000) -> tuple[np.ndarray, np.ndarray]:
    """Per-column mean and std of table[rows], in chunks (keeps memory low)."""
    s = np.zeros(table.shape[1], dtype=np.float64)
    s2 = np.zeros(table.shape[1], dtype=np.float64)
    for i in range(0, len(rows), chunk):
        x = table[rows[i:i + chunk]].astype(np.float64)
        s += x.sum(0)
        s2 += (x * x).sum(0)
    mu = s / len(rows)
    sd = np.sqrt(np.maximum(s2 / len(rows) - mu * mu, 0.0)) + 1e-6
    return mu.astype(np.float32), sd.astype(np.float32)


# ------------------------------------------------------------------ model inputs on the GPU
class EarlyBatcher:
    """Standardised pooled voice + face on the device; utterances without a face get the
    training mean (0 after standardisation) and flag 0."""

    def __init__(self, data: FusionInputs, stats: dict, device: str) -> None:
        self.device = device
        self.raw_voice = torch.from_numpy(np.ascontiguousarray(data.voice_pooled)).to(device)   # float16
        self.raw_face = torch.from_numpy(np.ascontiguousarray(data.face_pooled)).to(device)
        self.flag = torch.from_numpy((data.face_frames_n > 0)[:, None].astype(np.float32)).to(device)
        self.set_stats(stats)

    def set_stats(self, stats: dict) -> None:
        """Normalisation of one fold model (from training, or loaded from its checkpoint)."""
        t = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float32), device=self.device)  # noqa: E731
        self.voice = (self.raw_voice.float() - t(stats["voice_mu"])) / t(stats["voice_sd"])
        self.face = (self.raw_face.float() - t(stats["face_mu"])) / t(stats["face_sd"]) * self.flag

    def __call__(self, model: nn.Module, rows: np.ndarray) -> torch.Tensor:
        r = torch.from_numpy(rows).to(self.device)
        return model(self.voice[r], self.face[r], self.flag[r])


class SequenceBatcher:
    """Flat standardised token tables on the device; each batch is gathered and padded."""

    def __init__(self, data: FusionInputs, stats: dict, device: str) -> None:
        t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(device)  # noqa: E731
        self.audio = t(data.audio_seq)                       # float16, standardised per batch
        self.video = t(data.video_seq)
        self.found = t(data.video_found)
        self.a_start, self.a_len = t(data.audio_start.astype(np.int64)), t(data.audio_len.astype(np.int64))
        self.v_start, self.v_len = t(data.video_start.astype(np.int64)), t(data.video_len.astype(np.int64))
        self.device = device
        self.set_stats(stats)

    def set_stats(self, stats: dict) -> None:
        f = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float32), device=self.device)  # noqa: E731
        self.a_mu, self.a_sd = f(stats["audio_mu"]), f(stats["audio_sd"])
        self.v_mu, self.v_sd = f(stats["video_mu"]), f(stats["video_sd"])

    @staticmethod
    def _gather(table, start, length):
        t_max = int(length.max())
        steps = torch.arange(t_max, device=table.device)
        pad = steps[None, :] >= length[:, None]
        idx = torch.where(pad, torch.zeros_like(steps)[None, :], start[:, None] + steps[None, :])
        return idx, pad

    def batch(self, rows: np.ndarray):
        r = torch.from_numpy(rows).to(self.device)
        ia, a_pad = self._gather(self.audio, self.a_start[r], self.a_len[r])
        audio = (self.audio[ia].float() - self.a_mu) / self.a_sd
        iv, v_pad = self._gather(self.video, self.v_start[r], self.v_len[r])
        v_pad = v_pad | ~self.found[iv]                        # frames without a face are hidden
        video = (self.video[iv].float() - self.v_mu) / self.v_sd
        video = video.masked_fill(v_pad.unsqueeze(-1), 0.0)
        audio = audio.masked_fill(a_pad.unsqueeze(-1), 0.0)
        return audio, a_pad, video, v_pad

    def __call__(self, model: nn.Module, rows: np.ndarray) -> torch.Tensor:
        return model(*self.batch(rows))


def build_early(data: FusionInputs, num_classes: int, hidden_dim: int, dropout: float) -> Callable[[], nn.Module]:
    _, layers, vdim = data.voice_pooled.shape
    return lambda: EarlyFusion(layers, vdim, data.face_pooled.shape[1], num_classes, hidden_dim, dropout)


def build_mult(data: FusionInputs, num_classes: int, **kw) -> Callable[[], nn.Module]:
    return lambda: MulT(data.audio_seq.shape[1], data.video_seq.shape[1], num_classes, **kw)


# ------------------------------------------------------------------ late fusion
def late_fuse(p_voice: np.ndarray, p_face: np.ndarray, has_face: np.ndarray, w_voice: float) -> np.ndarray:
    """Weighted average of the two models' class probabilities; voice alone when no face was seen."""
    p = w_voice * p_voice + (1.0 - w_voice) * p_face
    return np.where(has_face[:, None], p, p_voice)


def choose_late_weight(p_voice: np.ndarray, p_face: np.ndarray, has_face: np.ndarray, y: np.ndarray,
                       num_classes: int, grid: np.ndarray | None = None) -> tuple[float, float]:
    """Voice weight with the best validation UA (ties: the weight closest to 0.5)."""
    grid = np.round(np.linspace(0, 1, 21), 2) if grid is None else grid
    scores = [classification_metrics(y, late_fuse(p_voice, p_face, has_face, w).argmax(1), num_classes)["ua"]
              for w in grid]
    best = max(scores)
    w = min((g for g, s in zip(grid, scores) if s == best), key=lambda g: abs(g - 0.5))
    return float(w), float(best)
