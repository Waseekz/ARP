"""Unit tests for the telehealth degradation module: each condition does what it claims,
gets stronger with level, keeps shapes, and is exactly repeatable."""

from __future__ import annotations

import shutil
import unittest

import numpy as np

from src.degradation import audio as A
from src.degradation import video as V
from src.degradation.protocol import (all_condition_levels, conditions, degrade_audio, degrade_frame,
                                      describe, frame_sources, level_param)

SR = 16_000


def band_energy(x: np.ndarray, lo: float, hi: float) -> float:
    spec = np.abs(np.fft.rfft(x)) ** 2
    f = np.fft.rfftfreq(len(x), 1 / SR)
    return float(spec[(f >= lo) & (f < hi)].sum() / spec.sum())


def make_speech(seconds: float = 2.0) -> np.ndarray:
    """Broadband test signal: harmonics from 100 Hz to 7.5 kHz with a syllable-like envelope."""
    t = np.arange(int(SR * seconds)) / SR
    x = sum(np.sin(2 * np.pi * f * t) / (1 + f / 1000) for f in range(100, 7600, 100))
    env = 0.5 * (1 + np.sin(2 * np.pi * 3 * t))
    return (0.3 * x / np.abs(x).max() * env).astype(np.float32)


class TestAudioDegradation(unittest.TestCase):
    def test_noise_hits_target_snr_and_is_pink(self) -> None:
        clean = make_speech()
        for snr in (20, 10, 0):
            noisy = A.add_noise(clean, snr, np.random.default_rng(0))
            self.assertAlmostEqual(A.measured_snr_db(clean, noisy), snr, delta=0.3)
        n = A.pink_noise(SR * 4, np.random.default_rng(1))
        self.assertGreater(band_energy(n, 50, 500), 5 * band_energy(n, 5000, 5450))  # 1/f: more low-frequency power

    def test_narrowband_and_telephone_remove_high_frequencies(self) -> None:
        clean = make_speech()
        self.assertGreater(band_energy(clean, 4200, 8000), 0.02)
        nb = A.narrowband(clean)
        self.assertEqual(len(nb), len(clean))
        self.assertLess(band_energy(nb, 4500, 8000), 1e-3)
        tel = A.telephone_pstn(clean)
        self.assertEqual(len(tel), len(clean))
        self.assertLess(band_energy(tel, 3800, 8000), 1e-3)
        self.assertLess(band_energy(tel, 0, 150), band_energy(clean, 0, 150) * 0.2)  # below 300 Hz cut

    def test_mulaw_is_8bit_and_close(self) -> None:
        x = np.linspace(-0.9, 0.9, 5000).astype(np.float32)
        y = A.mulaw_codec(x)
        self.assertLessEqual(len(np.unique(y)), 256)
        self.assertLess(np.abs(y - x).max(), 0.03)

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg not installed")
    def test_opus_codec_runs_and_keeps_length(self) -> None:
        clean = make_speech(1.0)
        y = A.opus_codec(clean, "6k")
        self.assertEqual(y.shape, clean.shape)
        self.assertLess(band_energy(y, 4200, 8000), 1e-3)
        self.assertGreater(np.sqrt(np.mean(y ** 2)), 0.05 * np.sqrt(np.mean(clean ** 2)))  # not silent

    def test_packet_loss_rate_and_silence(self) -> None:
        clean = make_speech(30.0)
        y, lost = A.packet_loss(clean, 0.3, np.random.default_rng(0))
        self.assertAlmostEqual(lost.mean(), 0.3, delta=0.05)
        plen = SR * 40 // 1000
        k = int(np.where(lost)[0][0])
        self.assertTrue(np.all(y[k * plen:(k + 1) * plen] == 0))
        self.assertTrue(np.all(A.silence(clean) == 0))


class TestVideoDegradation(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(0)
        img = np.full((246, 360, 3), 128, dtype=np.uint8)
        img[60:180, 120:240] = rng.integers(0, 255, (120, 120, 3), dtype=np.uint8)  # detailed "face" area
        self.img = img

    @staticmethod
    def sharpness(img: np.ndarray) -> float:
        import cv2
        return float(cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var())

    def test_degradations_keep_shape_and_grow_with_level(self) -> None:
        for cond in ("low_resolution", "poor_lighting", "video_compression", "face_missing"):
            for lv in (1, 2, 3):
                out = degrade_frame(self.img, cond, lv)
                self.assertEqual(out.shape, self.img.shape)
                self.assertEqual(out.dtype, np.uint8)
        sharp = [self.sharpness(degrade_frame(self.img, "low_resolution", lv)) for lv in (1, 2, 3)]
        self.assertTrue(self.sharpness(self.img) > sharp[0] > sharp[1] > sharp[2])
        bright = [degrade_frame(self.img, "poor_lighting", lv).mean() for lv in (1, 2, 3)]
        self.assertTrue(self.img.mean() > bright[0] > bright[1] > bright[2])
        err = [np.abs(degrade_frame(self.img, "video_compression", lv).astype(int) - self.img).mean()
               for lv in (1, 2, 3)]
        self.assertTrue(0 < err[0] < err[1] < err[2])
        self.assertEqual(int(degrade_frame(self.img, "face_missing", 1).max()), 0)

    def test_freeze_map(self) -> None:
        src, lost = V.freeze_map(2000, 0.25, np.random.default_rng(0))
        self.assertAlmostEqual(lost.mean(), 0.25, delta=0.03)
        for i in range(1, 2000):
            if lost[i]:
                self.assertEqual(src[i], src[i - 1])          # frozen on the previous shown frame
            else:
                self.assertEqual(src[i], i)
        src, lost = V.freeze_map(3, 1.0, np.random.default_rng(0))
        self.assertTrue(np.all(src == -1))                    # nothing received yet


class TestProtocol(unittest.TestCase):
    def test_conditions_and_levels(self) -> None:
        pairs = all_condition_levels()
        self.assertEqual(len(pairs), 7 * 3 + 2)
        self.assertEqual(len(conditions()), 9)
        self.assertEqual(level_param("low_resolution", 3), 0.2)
        self.assertEqual(level_param("narrowband_codec", 2), "telephone_pstn_g711")
        self.assertEqual(level_param("background_noise", 3), 0)
        self.assertIn("JPEG quality 10", describe("video_compression", 3))
        with self.assertRaises(ValueError):
            level_param("poor_lighting", 4)

    def test_repeatable_per_utterance(self) -> None:
        clean = make_speech()
        a = degrade_audio(clean, "background_noise", 2, "Ses01F_impro01_F000")
        b = degrade_audio(clean, "background_noise", 2, "Ses01F_impro01_F000")
        c = degrade_audio(clean, "background_noise", 2, "Ses01F_impro01_F001")
        np.testing.assert_array_equal(a, b)
        self.assertFalse(np.array_equal(a, c))
        s1 = frame_sources(16, "frame_loss", 3, "Ses02M_script01_1_M010")
        s2 = frame_sources(16, "frame_loss", 3, "Ses02M_script01_1_M010")
        np.testing.assert_array_equal(s1[0], s2[0])
        for cond in ("background_noise", "narrowband_codec", "audio_packet_loss", "voice_missing"):
            self.assertEqual(degrade_audio(clean[:8000], cond, 1, "x").shape, (8000,))


if __name__ == "__main__":
    unittest.main()
