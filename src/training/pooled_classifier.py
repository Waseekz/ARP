"""Train/evaluate a LayerWeightedMLP on pooled features for one LOSO fold.

Protocol (kept identical for every feature set so comparisons are fair):
  * the test session is never seen: standardisation statistics, early stopping and
    class weights all come from the four training sessions only;
  * a validation set drawn from the training sessions picks the stopping epoch (early
    stopping on validation UA). Default since 2026-12-08: the caller passes ``val_mask``
    selecting two held-out *speakers* (one female, one male), so validation, like the
    test, contains only people the model never trained on. Without ``val_mask`` a 10 %
    class-stratified random split is used (the original protocol, kept for comparison);
  * class-weighted cross-entropy, AdamW, best-validation checkpoint restored.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch import nn

from src.evaluation.metrics import classification_metrics
from src.models.voice import LayerWeightedMLP
from src.utils.seed import set_seed


@dataclass
class TrainConfig:
    hidden_dim: int = 256
    dropout: float = 0.3
    lr: float = 1e-3
    weight_decay: float = 1e-2
    batch_size: int = 64
    max_epochs: int = 100
    patience: int = 12
    val_fraction: float = 0.1


def _as_layers(x: np.ndarray) -> np.ndarray:
    """Make features (N, L, D); 2-D inputs become a single layer."""
    return x[:, None, :] if x.ndim == 2 else x


def train_eval_fold(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray,
                    y_test: np.ndarray, num_classes: int, seed: int,
                    cfg: TrainConfig | None = None, device: str | None = None,
                    val_mask: np.ndarray | None = None) -> dict:
    """``val_mask``: boolean array over the training rows marking the validation rows."""
    cfg = cfg or TrainConfig()
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(seed)

    x_train = _as_layers(x_train).astype(np.float32)
    x_test = _as_layers(x_test).astype(np.float32)
    if val_mask is not None:
        val_mask = np.asarray(val_mask, dtype=bool)
        if val_mask.shape != (len(y_train),) or val_mask.all() or not val_mask.any():
            raise ValueError("val_mask must mark some, but not all, training rows")
        idx_tr, idx_val = np.where(~val_mask)[0], np.where(val_mask)[0]
    else:
        idx_tr, idx_val = train_test_split(
            np.arange(len(y_train)), test_size=cfg.val_fraction, stratify=y_train, random_state=seed
        )

    mu = x_train[idx_tr].mean(axis=0, keepdims=True)
    sd = x_train[idx_tr].std(axis=0, keepdims=True) + 1e-6

    def to_t(a):
        return torch.from_numpy((a - mu) / sd).to(device)

    xt, xv, xs = to_t(x_train[idx_tr]), to_t(x_train[idx_val]), to_t(x_test)
    yt = torch.from_numpy(y_train[idx_tr]).long().to(device)
    yv = y_train[idx_val]

    counts = np.bincount(y_train[idx_tr], minlength=num_classes).astype(np.float32)
    class_w = torch.from_numpy(counts.sum() / (num_classes * np.maximum(counts, 1))).to(device)

    model = LayerWeightedMLP(xt.shape[1], xt.shape[2], num_classes, cfg.hidden_dim, cfg.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    loss_fn = nn.CrossEntropyLoss(weight=class_w)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    def predict(x):
        model.eval()
        with torch.no_grad():
            return torch.softmax(model(x), dim=-1).cpu().numpy()

    best_ua, best_state, best_epoch, bad = -1.0, None, 0, 0
    history = []
    for epoch in range(cfg.max_epochs):
        model.train()
        perm = torch.randperm(len(yt), generator=gen).to(device)
        loss_sum = 0.0
        for i in range(0, len(perm), cfg.batch_size):
            b = perm[i:i + cfg.batch_size]
            opt.zero_grad()
            loss = loss_fn(model(xt[b]), yt[b])
            loss.backward()
            opt.step()
            loss_sum += float(loss.detach()) * len(b)
        val_m = classification_metrics(yv, predict(xv).argmax(1), num_classes)
        val_ua = val_m["ua"]
        history.append({"epoch": epoch, "train_loss": loss_sum / len(perm), "val_wa": val_m["wa"],
                        "val_ua": val_ua, "val_macro_f1": val_m["macro_f1"]})
        if val_ua > best_ua:
            best_ua, best_epoch, bad = val_ua, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.patience:
                break

    model.load_state_dict(best_state)
    probs = predict(xs)
    return {
        "metrics": classification_metrics(y_test, probs.argmax(1), num_classes),
        "probs": probs,
        "val_ua": best_ua,
        "best_epoch": best_epoch,
        "layer_weights": model.layer_weights().detach().cpu().numpy(),
        "history": history,
        "n_train": int(len(idx_tr)),
        "n_val": int(len(idx_val)),
        # for saving the fold model and for late fusion (added 2026-12-09; results unchanged)
        "state_dict": {k: v.cpu() for k, v in best_state.items()},
        "norm_mu": mu,
        "norm_sd": sd,
        "val_probs": predict(xv),
        "val_rows": idx_val,
    }
