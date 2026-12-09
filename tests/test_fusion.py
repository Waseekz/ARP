"""Unit tests for the fusion models and helpers (no IEMOCAP data needed)."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from src.data.fusion_inputs import FusionInputs, pool_tokens
from src.models.fusion import EarlyFusion, MulT
from src.training.fusion_trainer import SequenceBatcher, choose_late_weight, fit_stats, late_fuse


def toy_inputs(n: int = 6, seed: int = 0) -> FusionInputs:
    rng = np.random.default_rng(seed)
    a_len = rng.integers(3, 12, n)
    v_len = rng.integers(4, 8, n)
    found = rng.random(int(v_len.sum())) > 0.2
    found[:v_len[0]] = False                                  # utterance 0: no face at all
    return FusionInputs(
        utterance_ids=np.array([f"u{i}" for i in range(n)]),
        voice_pooled=rng.normal(size=(n, 3, 8)).astype(np.float16),
        face_pooled=rng.normal(size=(n, 10)).astype(np.float16),
        face_frames_n=np.array([0] + [5] * (n - 1)),
        audio_seq=rng.normal(size=(int(a_len.sum()), 8)).astype(np.float16),
        audio_start=np.concatenate([[0], np.cumsum(a_len)[:-1]]), audio_len=a_len,
        video_seq=rng.normal(size=(int(v_len.sum()), 10)).astype(np.float16),
        video_found=found,
        video_start=np.concatenate([[0], np.cumsum(v_len)[:-1]]), video_len=v_len)


class TestFusion(unittest.TestCase):
    def test_pool_tokens_averages_groups_of_four(self) -> None:
        x = np.arange(10, dtype=np.float32)[:, None]            # 10 frames -> 3 tokens
        np.testing.assert_allclose(pool_tokens(x)[:, 0], [1.5, 5.5, 8.5])

    def test_early_fusion_shape(self) -> None:
        m = EarlyFusion(3, 8, 10, num_classes=4, hidden_dim=16)
        out = m(torch.randn(5, 3, 8), torch.randn(5, 10), torch.ones(5, 1))
        self.assertEqual(out.shape, (5, 4))

    def test_mult_handles_no_face_and_ignores_padding(self) -> None:
        data = toy_inputs()
        stats = fit_stats(data, np.arange(6), sequences=True)
        batcher = SequenceBatcher(data, stats, "cpu")
        torch.manual_seed(0)
        model = MulT(audio_dim=8, video_dim=10, num_classes=4, dim=16, heads=2, layers=1).eval()
        with torch.no_grad():
            together = batcher(model, np.arange(6))             # padded to the longest utterance
            alone = torch.cat([batcher(model, np.array([i])) for i in range(6)])
        self.assertTrue(torch.isfinite(together).all())         # utterance 0 has no face frame
        torch.testing.assert_close(together, alone, atol=1e-5, rtol=1e-4)

    def test_mult_masks_frames_without_a_face(self) -> None:
        data = toy_inputs()
        batcher = SequenceBatcher(data, fit_stats(data, np.arange(6), sequences=True), "cpu")
        _, _, video, v_pad = batcher.batch(np.array([0, 1]))
        self.assertTrue(v_pad[0].all())                          # no face anywhere in utterance 0
        self.assertEqual(float(video[v_pad].abs().sum()), 0.0)

    def test_late_fusion_weight_and_no_face_fallback(self) -> None:
        y = np.array([0, 1, 2, 3] * 5)
        p_voice = np.eye(4)[y] * 0.7 + 0.075                     # voice always right
        p_face = np.eye(4)[(y + 1) % 4] * 0.97 + 0.01            # face always wrong, very confident
        has = np.ones(len(y), dtype=bool)
        w, ua = choose_late_weight(p_voice, p_face, has, y, 4)
        self.assertGreater(w, 0.5)
        self.assertEqual(ua, 1.0)
        has[:3] = False                                          # no face -> voice alone
        np.testing.assert_allclose(late_fuse(p_voice, p_face, has, 0.0)[:3], p_voice[:3])


if __name__ == "__main__":
    unittest.main()
