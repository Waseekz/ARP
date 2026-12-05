"""Utterance-level vocal feature extraction for IEMOCAP.

Two feature sets:
  * wav2vec 2.0 (``facebook/wav2vec2-base``, frozen): hidden states of all 13 layers
    (CNN projection + 12 transformer blocks), mean- and std-pooled over time.
    Stored as (N, 13, 1536) so a downstream model can learn which layers carry emotion.
  * eGeMAPS v02 functionals (openSMILE): the 88-dim hand-crafted standard
    acoustic parameter set, used as the classical baseline.

Waveforms are read with soundfile; no pickle-based formats are used anywhere.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

SAMPLE_RATE = 16_000
WAV2VEC2_MODEL = "facebook/wav2vec2-base"


def load_wav(path: str | Path, target_sr: int = SAMPLE_RATE) -> np.ndarray:
    """Load a mono float32 waveform at ``target_sr`` (IEMOCAP is already 16 kHz mono)."""
    wave, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if wave.ndim == 2:
        wave = wave.mean(axis=1)
    if sr != target_sr:
        import librosa

        wave = librosa.resample(wave, orig_sr=sr, target_sr=target_sr)
    return np.ascontiguousarray(wave, dtype=np.float32)


def mean_std_pool(hidden: np.ndarray) -> np.ndarray:
    """Pool (L, T, D) hidden states over time into (L, 2D): [mean, std]."""
    if hidden.ndim != 3:
        raise ValueError(f"expected (layers, time, dim), got shape {hidden.shape}")
    mean = hidden.mean(axis=1)
    std = hidden.std(axis=1) if hidden.shape[1] > 1 else np.zeros_like(mean)
    return np.concatenate([mean, std], axis=-1)


class Wav2Vec2LayerExtractor:
    """Frozen wav2vec 2.0 that returns every layer's hidden states for one utterance."""

    def __init__(self, model_name: str = WAV2VEC2_MODEL, device: str | None = None) -> None:
        import torch
        from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = Wav2Vec2FeatureExtractor.from_pretrained(model_name)
        self.model = Wav2Vec2Model.from_pretrained(model_name).to(self.device).eval()
        self.num_layers = self.model.config.num_hidden_layers + 1
        self.hidden_size = self.model.config.hidden_size

    def hidden_states(self, wave: np.ndarray) -> np.ndarray:
        """Return float32 array (num_layers, T, hidden_size) for a single waveform."""
        torch = self.torch
        inputs = self.processor(wave, sampling_rate=SAMPLE_RATE, return_tensors="pt")
        x = inputs["input_values"].to(self.device)
        with torch.inference_mode(), torch.autocast(
            device_type="cuda", dtype=torch.float16, enabled=self.device == "cuda"
        ):
            out = self.model(x, output_hidden_states=True)
        stacked = torch.stack(out.hidden_states, dim=0)[:, 0]  # (L, T, D)
        return stacked.float().cpu().numpy()

    def pooled(self, wave: np.ndarray) -> np.ndarray:
        """Return (num_layers, 2 * hidden_size) mean+std pooled features."""
        return mean_std_pool(self.hidden_states(wave))


def egemaps_extractor():
    """openSMILE eGeMAPSv02 functionals (88 features per utterance)."""
    import opensmile

    return opensmile.Smile(
        feature_set=opensmile.FeatureSet.eGeMAPSv02,
        feature_level=opensmile.FeatureLevel.Functionals,
    )
