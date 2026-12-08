"""The telehealth degradation protocol: condition names, severity levels, repeatable seeds.

Levels are read from ``configs/experiment.yaml`` (``degradation_protocol``), so the config
is the single place where severities are defined. Usage:

    from src.degradation.protocol import degrade_audio, degrade_frame, frame_sources
    noisy = degrade_audio(wave, "background_noise", level=2, utt_id="Ses01F_impro01_F000")
    dark = degrade_frame(panel, "poor_lighting", level=3)
    src, frozen = frame_sources(n_frames, "frame_loss", level=1, utt_id=...)

Random choices (noise samples, lost packets, lost frames) depend only on
(seed, condition, level, utterance id), so a condition can be regenerated exactly.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from src.degradation import audio as A
from src.degradation import video as V
from src.utils.config import load_experiment_config

LEVELS = (1, 2, 3)
DEFAULT_SEED = 2026


@dataclass(frozen=True)
class Condition:
    name: str
    modality: str        # "audio" or "video"
    kind: str            # "signal" (per waveform / per frame) or "sequence" (frame loss)
    levels: tuple        # parameter per level 1..3 (a single entry for missing modalities)
    description: str


@lru_cache(maxsize=1)
def conditions() -> dict[str, Condition]:
    p = load_experiment_config()["degradation_protocol"]
    a, v = p["audio"], p["video"]
    c = [
        Condition("background_noise", "audio", "signal", tuple(a["background_noise"]["snr_db"]),
                  "pink noise added at a speech-to-noise ratio of {} dB"),
        Condition("narrowband_codec", "audio", "signal", tuple(a["narrowband_codec"]["levels"]),
                  "phone/VoIP channel: {}"),
        Condition("audio_packet_loss", "audio", "signal", tuple(a["audio_packet_loss"]["drop_rate"]),
                  "{:.0%} of 40 ms audio packets lost (silence)"),
        Condition("voice_missing", "audio", "signal", ("silence",), "no audio at all"),
        Condition("low_resolution", "video", "signal", tuple(v["low_resolution"]["scale"]),
                  "picture sent at {:.2f} of its size and enlarged back"),
        Condition("poor_lighting", "video", "signal",
                  tuple(zip(v["poor_lighting"]["gamma_levels"], v["poor_lighting"]["brightness_scale"])),
                  "under-exposed: gamma {0[0]}, brightness x{0[1]}"),
        Condition("video_compression", "video", "signal", tuple(v["video_compression"]["jpeg_quality"]),
                  "JPEG quality {}"),
        Condition("frame_loss", "video", "sequence", tuple(v["frame_loss"]["drop_rate"]),
                  "{:.0%} of frames lost; the picture freezes on the last frame received"),
        Condition("face_missing", "video", "signal", ("black",), "no video at all (black frames)"),
    ]
    return {x.name: x for x in c}


def level_param(condition: str, level: int):
    cond = conditions()[condition]
    if len(cond.levels) == 1:
        return cond.levels[0]
    if level not in LEVELS:
        raise ValueError(f"level must be 1, 2 or 3, got {level}")
    return cond.levels[level - 1]


def describe(condition: str, level: int) -> str:
    return conditions()[condition].description.format(level_param(condition, level))


def rng_for(condition: str, level: int, utt_id: str, seed: int = DEFAULT_SEED) -> np.random.Generator:
    """Repeatable generator per (seed, condition, level, utterance); stable across Python runs."""
    return np.random.default_rng([seed, zlib.crc32(condition.encode()), level, zlib.crc32(utt_id.encode())])


_CODECS = {"narrowband_8k": A.narrowband, "telephone_pstn_g711": A.telephone_pstn,
           "voip_opus_6kbps": lambda w: A.opus_codec(w, "6k")}


def degrade_audio(wave: np.ndarray, condition: str, level: int, utt_id: str,
                  seed: int = DEFAULT_SEED) -> np.ndarray:
    param = level_param(condition, level)
    if condition == "background_noise":
        return A.add_noise(wave, float(param), rng_for(condition, level, utt_id, seed))
    if condition == "narrowband_codec":
        return _CODECS[param](wave)
    if condition == "audio_packet_loss":
        return A.packet_loss(wave, float(param), rng_for(condition, level, utt_id, seed))[0]
    if condition == "voice_missing":
        return A.silence(wave)
    raise ValueError(f"{condition!r} is not an audio condition")


def degrade_frame(img: np.ndarray, condition: str, level: int) -> np.ndarray:
    """Per-frame video degradations (deterministic; no randomness needed)."""
    param = level_param(condition, level)
    if condition == "low_resolution":
        return V.low_resolution(img, float(param))
    if condition == "poor_lighting":
        return V.low_light(img, *param)
    if condition == "video_compression":
        return V.jpeg_compression(img, int(param))
    if condition == "face_missing":
        return V.blank(img)
    raise ValueError(f"{condition!r} is not a per-frame video condition")


def frame_sources(n_frames: int, condition: str, level: int, utt_id: str,
                  seed: int = DEFAULT_SEED) -> tuple[np.ndarray, np.ndarray]:
    """Frame loss: (index of the frame actually shown, lost flag) for each sampled frame."""
    if condition != "frame_loss":
        raise ValueError(f"{condition!r} is not a sequence condition")
    return V.freeze_map(n_frames, float(level_param(condition, level)), rng_for(condition, level, utt_id, seed))


def all_condition_levels() -> list[tuple[str, int]]:
    """Every (condition, level) pair of the protocol; missing modalities have one level."""
    return [(c.name, lv) for c in conditions().values() for lv in (LEVELS if len(c.levels) > 1 else (1,))]
