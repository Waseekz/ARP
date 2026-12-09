"""Face + voice fusion models compared in this project (late fusion needs no new module).

EarlyFusion   feature-level: the voice layer mix and the pooled face embedding are joined
              into one vector (plus a "face seen" flag) and classified by one MLP, the same
              head as the unimodal baselines.
MulT          cross-modal transformer (Tsai et al., 2019, "Multimodal Transformer for
              Unaligned Multimodal Language Sequences"), here with two modalities: the audio
              token sequence attends to the face-frame sequence and vice versa, each result
              passes a self-attention encoder, and both are pooled and classified.

Choices for MulT (documented in docs/EXPERIMENT_LOG.md):
  * a learned "empty" token is placed in front of each sequence and is always visible, so
    attention stays defined when an utterance has no face at all (all face frames masked);
  * frames where no face was found are masked out of attention (keys) and pooling;
  * outputs are mean-pooled over valid positions instead of taking the last position,
    because utterances have very different lengths (padding is masked);
  * width 64 (the original used 30-40 on IEMOCAP); heads, layers and dropout from
    configs/experiment.yaml (models.fusion).
"""

from __future__ import annotations

import math

import torch
from torch import nn


class EarlyFusion(nn.Module):
    """Input: voice (B, L, Dv) layer stack, face (B, Df), face_flag (B, 1)."""

    def __init__(self, num_voice_layers: int, voice_dim: int, face_dim: int, num_classes: int = 4,
                 hidden_dim: int = 256, dropout: float = 0.3) -> None:
        super().__init__()
        self.layer_logits = nn.Parameter(torch.zeros(num_voice_layers))
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(voice_dim + face_dim + 1, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def layer_weights(self) -> torch.Tensor:
        return torch.softmax(self.layer_logits, dim=0)

    def forward(self, voice: torch.Tensor, face: torch.Tensor, face_flag: torch.Tensor) -> torch.Tensor:
        v = torch.einsum("l,bld->bd", self.layer_weights(), voice)
        return self.head(torch.cat([v, face, face_flag], dim=-1))


def sinusoidal_positions(length: int, dim: int, device=None) -> torch.Tensor:
    pos = torch.arange(length, device=device, dtype=torch.float32)[:, None]
    div = torch.exp(torch.arange(0, dim, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / dim))
    pe = torch.zeros(length, dim, device=device)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


class CrossModalLayer(nn.Module):
    """Pre-norm block: target queries attend to source keys/values, then a feed-forward."""

    def __init__(self, dim: int, heads: int, dropout: float, attn_dropout: float) -> None:
        super().__init__()
        self.norm_q, self.norm_kv, self.norm_ff = nn.LayerNorm(dim), nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=attn_dropout, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * dim, dim))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, src, src_pad_mask, need_weights: bool = False):
        kv = self.norm_kv(src)
        a, w = self.attn(self.norm_q(x), kv, kv, key_padding_mask=src_pad_mask, need_weights=need_weights)
        x = x + self.drop(a)
        x = x + self.drop(self.ff(self.norm_ff(x)))
        return x, w


class CrossModalEncoder(nn.Module):
    def __init__(self, dim: int, heads: int, layers: int, dropout: float, attn_dropout: float) -> None:
        super().__init__()
        self.layers = nn.ModuleList([CrossModalLayer(dim, heads, dropout, attn_dropout) for _ in range(layers)])
        self.norm = nn.LayerNorm(dim)

    def forward(self, x, src, src_pad_mask):
        for layer in self.layers:
            x, _ = layer(x, src, src_pad_mask)
        return self.norm(x)


class SelfEncoder(nn.Module):
    def __init__(self, dim: int, heads: int, layers: int, dropout: float, attn_dropout: float) -> None:
        super().__init__()
        self.layers = nn.ModuleList([CrossModalLayer(dim, heads, dropout, attn_dropout) for _ in range(layers)])
        self.norm = nn.LayerNorm(dim)

    def forward(self, x, pad_mask):
        for layer in self.layers:
            x, _ = layer(x, x, pad_mask)
        return self.norm(x)


def masked_mean(x: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
    keep = (~pad_mask).unsqueeze(-1).float()
    return (x * keep).sum(1) / keep.sum(1).clamp(min=1.0)


class MulT(nn.Module):
    """Inputs: audio (B, Ta, Da), audio_pad (B, Ta) True = padding;
    video (B, Tv, Dv), video_pad (B, Tv) True = padding or no face in that frame."""

    def __init__(self, audio_dim: int = 768, video_dim: int = 2048, num_classes: int = 4, dim: int = 64,
                 heads: int = 4, layers: int = 2, dropout: float = 0.3, attn_dropout: float = 0.1,
                 hidden_dim: int = 256, embed_dropout: float = 0.1) -> None:
        super().__init__()
        self.dim = dim
        self.proj_a = nn.Linear(audio_dim, dim)
        self.proj_v = nn.Linear(video_dim, dim)
        self.empty_a = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.empty_v = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.embed_drop = nn.Dropout(embed_dropout)
        self.a_from_v = CrossModalEncoder(dim, heads, layers, dropout, attn_dropout)
        self.v_from_a = CrossModalEncoder(dim, heads, layers, dropout, attn_dropout)
        self.self_a = SelfEncoder(dim, heads, layers, dropout, attn_dropout)
        self.self_v = SelfEncoder(dim, heads, layers, dropout, attn_dropout)
        self.head = nn.Sequential(nn.Linear(2 * dim, hidden_dim), nn.GELU(), nn.Dropout(dropout),
                                  nn.Linear(hidden_dim, num_classes))

    def _embed(self, x, pad, proj, empty):
        b, t, _ = x.shape
        h = proj(x) * math.sqrt(self.dim) + sinusoidal_positions(t, self.dim, x.device)
        h = torch.cat([empty.expand(b, 1, self.dim), h], dim=1)
        pad = torch.cat([torch.zeros(b, 1, dtype=torch.bool, device=x.device), pad], dim=1)
        return self.embed_drop(h), pad

    def forward(self, audio, audio_pad, video, video_pad) -> torch.Tensor:
        a, a_pad = self._embed(audio, audio_pad, self.proj_a, self.empty_a)
        v, v_pad = self._embed(video, video_pad, self.proj_v, self.empty_v)
        a2 = self.self_a(self.a_from_v(a, v, v_pad), a_pad)     # audio enriched by face
        v2 = self.self_v(self.v_from_a(v, a, a_pad), v_pad)     # face enriched by audio
        return self.head(torch.cat([masked_mean(a2, a_pad), masked_mean(v2, v_pad)], dim=-1))
