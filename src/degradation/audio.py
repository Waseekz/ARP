"""Audio degradations that simulate a poor telehealth call (16 kHz mono float32 in and out).

All functions take a clean waveform and return a degraded waveform of the same length.
Random choices come from the ``rng`` passed in, so each result is repeatable.
"""

from __future__ import annotations

import shutil
import subprocess

import numpy as np
from scipy import signal

SR = 16_000


# ----------------------------------------------------------------------------- noise
def pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    """Pink (1/f) noise, unit RMS. Closer to real room/background noise than white noise."""
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.arange(len(spec), dtype=np.float64)
    f[0] = 1.0
    x = np.fft.irfft(spec / np.sqrt(f), n=n)
    return (x / (np.sqrt(np.mean(x ** 2)) + 1e-12)).astype(np.float32)


def add_noise(wave: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """Add pink noise so that speech power / noise power equals ``snr_db``."""
    p_speech = float(np.mean(wave.astype(np.float64) ** 2))
    if p_speech <= 0:
        return wave.copy()
    noise = pink_noise(len(wave), rng) * np.sqrt(p_speech / 10 ** (snr_db / 10))
    return (wave + noise).astype(np.float32)


def measured_snr_db(clean: np.ndarray, noisy: np.ndarray) -> float:
    n = noisy.astype(np.float64) - clean
    return float(10 * np.log10(np.mean(clean.astype(np.float64) ** 2) / (np.mean(n ** 2) + 1e-20)))


# ---------------------------------------------------------------------- band / codecs
def _resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    g = np.gcd(sr_in, sr_out)
    return signal.resample_poly(x, sr_out // g, sr_in // g).astype(np.float32)


def _fit_length(x: np.ndarray, n: int) -> np.ndarray:
    return x[:n] if len(x) >= n else np.pad(x, (0, n - len(x)))


def narrowband(wave: np.ndarray) -> np.ndarray:
    """Down-sample to 8 kHz and back: removes everything above 4 kHz (narrowband speech)."""
    return _fit_length(_resample(_resample(wave, SR, 8000), 8000, SR), len(wave))


def telephone_band(x8k: np.ndarray) -> np.ndarray:
    """ITU-T telephone pass-band, 300-3400 Hz, at 8 kHz (4th-order Butterworth, zero phase)."""
    sos = signal.butter(4, [300, 3400], btype="bandpass", fs=8000, output="sos")
    return signal.sosfiltfilt(sos, x8k).astype(np.float32)


def mulaw_codec(x: np.ndarray, mu: int = 255) -> np.ndarray:
    """G.711 mu-law: compand, quantise to 8 bits, expand (the standard landline codec)."""
    x = np.clip(x, -1.0, 1.0)
    y = np.sign(x) * np.log1p(mu * np.abs(x)) / np.log1p(mu)
    q = np.round((y + 1) / 2 * mu) / mu * 2 - 1          # 256 levels
    return (np.sign(q) * ((1 + mu) ** np.abs(q) - 1) / mu).astype(np.float32)


def telephone_pstn(wave: np.ndarray) -> np.ndarray:
    """Landline call: 8 kHz, 300-3400 Hz band, G.711 mu-law."""
    x = mulaw_codec(telephone_band(_resample(wave, SR, 8000)))
    return _fit_length(_resample(x, 8000, SR), len(wave))


def ffmpeg_path() -> str:
    path = shutil.which("ffmpeg")
    if not path:
        raise RuntimeError("ffmpeg not found on PATH (needed for the Opus codec level)")
    return path


def opus_codec(wave: np.ndarray, bitrate: str = "6k") -> np.ndarray:
    """Low-bitrate VoIP call: 300-3400 Hz band at 8 kHz, encoded and decoded with Opus (libopus).

    Opus is the codec used by most video-call apps; at 6 kbit/s it is in its narrowband,
    lowest-quality speech mode.
    """
    ff = ffmpeg_path()
    x8 = telephone_band(_resample(wave, SR, 8000))
    enc = subprocess.run(
        [ff, "-hide_banner", "-loglevel", "error", "-f", "f32le", "-ar", "8000", "-ac", "1", "-i", "pipe:0",
         "-c:a", "libopus", "-b:a", bitrate, "-application", "voip", "-f", "ogg", "pipe:1"],
        input=np.clip(x8, -1, 1).astype("<f4").tobytes(), capture_output=True, check=True).stdout
    dec = subprocess.run(
        [ff, "-hide_banner", "-loglevel", "error", "-i", "pipe:0", "-f", "f32le", "-ar", str(SR), "-ac", "1",
         "pipe:1"], input=enc, capture_output=True, check=True).stdout
    return _fit_length(np.frombuffer(dec, dtype="<f4").copy(), len(wave))


# ----------------------------------------------------------------------- packet loss
def packet_loss(wave: np.ndarray, drop_rate: float, rng: np.random.Generator,
                packet_ms: int = 40) -> tuple[np.ndarray, np.ndarray]:
    """Drop whole ``packet_ms`` packets at random (silence, no concealment).

    Returns (degraded wave, boolean array: which packets were lost).
    """
    plen = int(SR * packet_ms / 1000)
    n_packets = int(np.ceil(len(wave) / plen))
    lost = rng.random(n_packets) < drop_rate
    out = wave.copy()
    for k in np.where(lost)[0]:
        out[k * plen:(k + 1) * plen] = 0.0
    return out, lost


def silence(wave: np.ndarray) -> np.ndarray:
    """Voice missing: the audio stream is absent."""
    return np.zeros_like(wave)
