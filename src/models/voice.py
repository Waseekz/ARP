"""Classifier heads for pooled utterance-level features."""

from __future__ import annotations

import torch
from torch import nn


class LayerWeightedMLP(nn.Module):
    """Learned softmax mix over encoder layers, then a small MLP.

    Input: (batch, num_layers, dim). With num_layers == 1 this is a plain MLP,
    so the same head serves hand-crafted features (eGeMAPS) and wav2vec 2.0 layers.
    The learned layer weights show which encoder depths carry emotion information.
    """

    def __init__(self, num_layers: int, in_dim: int, num_classes: int = 4,
                 hidden_dim: int = 256, dropout: float = 0.3) -> None:
        super().__init__()
        self.layer_logits = nn.Parameter(torch.zeros(num_layers))
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def layer_weights(self) -> torch.Tensor:
        return torch.softmax(self.layer_logits, dim=0)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        return torch.einsum("l,bld->bd", self.layer_weights(), x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.embed(x))
