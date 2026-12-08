"""Unit tests for the voice pipeline: pooling, metrics, classifier head and fold trainer."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from src.evaluation.metrics import classification_metrics
from src.features.audio import mean_std_pool
from src.models.voice import LayerWeightedMLP
from src.training.pooled_classifier import TrainConfig, train_eval_fold


class TestVoicePipeline(unittest.TestCase):
    def test_mean_std_pool(self) -> None:
        h = np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4)
        pooled = mean_std_pool(h)
        self.assertEqual(pooled.shape, (2, 8))
        np.testing.assert_allclose(pooled[:, :4], h.mean(axis=1))
        np.testing.assert_allclose(pooled[:, 4:], h.std(axis=1))
        self.assertTrue(np.all(mean_std_pool(h[:, :1])[:, 4:] == 0))  # single frame -> zero std

    def test_metrics_wa_vs_ua(self) -> None:
        # 8 of class 0 all correct, 2 of class 1 both wrong
        y_true = [0] * 8 + [1] * 2
        y_pred = [0] * 10
        m = classification_metrics(y_true, y_pred, num_classes=2)
        self.assertAlmostEqual(m["wa"], 0.8)
        self.assertAlmostEqual(m["ua"], 0.5)  # mean of recalls 1.0 and 0.0
        self.assertEqual(m["confusion"], [[8, 0], [2, 0]])

    def test_layer_weighted_mlp_shapes(self) -> None:
        model = LayerWeightedMLP(num_layers=13, in_dim=32, num_classes=4)
        out = model(torch.randn(5, 13, 32))
        self.assertEqual(tuple(out.shape), (5, 4))
        self.assertAlmostEqual(float(model.layer_weights().detach().sum()), 1.0, places=5)
        single = LayerWeightedMLP(num_layers=1, in_dim=88, num_classes=4)
        self.assertEqual(tuple(single(torch.randn(3, 1, 88)).shape), (3, 4))

    def test_fold_trainer_learns_separable_data(self) -> None:
        rng = np.random.default_rng(0)
        centers = rng.normal(0, 3, size=(4, 3, 16))

        def make(n):
            y = rng.integers(0, 4, size=n)
            return centers[y] + rng.normal(0, 1, size=(n, 3, 16)), y

        x_tr, y_tr = make(400)
        x_te, y_te = make(100)
        res = train_eval_fold(x_tr, y_tr, x_te, y_te, num_classes=4, seed=1,
                              cfg=TrainConfig(max_epochs=20, patience=5), device="cpu")
        self.assertGreater(res["metrics"]["ua"], 0.9)
        self.assertEqual(res["probs"].shape, (100, 4))
        self.assertEqual(res["layer_weights"].shape, (3,))
        self.assertEqual(res["n_train"] + res["n_val"], 400)


    def test_fold_trainer_uses_given_validation_rows(self) -> None:
        rng = np.random.default_rng(1)
        x, y = rng.normal(size=(200, 1, 8)), rng.integers(0, 4, size=200)
        mask = np.zeros(200, dtype=bool)
        mask[:30] = True
        res = train_eval_fold(x, y, x[:10], y[:10], num_classes=4, seed=0,
                              cfg=TrainConfig(max_epochs=2, patience=1), device="cpu", val_mask=mask)
        self.assertEqual((res["n_train"], res["n_val"]), (170, 30))
        with self.assertRaises(ValueError):
            train_eval_fold(x, y, x[:10], y[:10], num_classes=4, seed=0, device="cpu",
                            val_mask=np.ones(200, dtype=bool))

    def test_validation_speakers_are_held_out_and_balanced(self) -> None:
        from src.data.iemocap import select_validation_speakers

        seen = set()
        for test_session in range(1, 6):
            train_sessions = [s for s in range(1, 6) if s != test_session]
            for seed in (42, 123, 2026):
                spk = select_validation_speakers(train_sessions, seed, test_session)
                self.assertEqual(spk, select_validation_speakers(train_sessions, seed, test_session))
                (f, m) = spk
                self.assertTrue(f.endswith("_F") and m.endswith("_M"))
                self.assertNotEqual(f[:5], m[:5])                     # different sessions
                self.assertNotIn(f"Ses{test_session:02d}", f + m)     # never the test session
                seen.add(tuple(spk))
        self.assertGreater(len(seen), 5)                              # seeds/folds vary the choice
        with self.assertRaises(ValueError):
            select_validation_speakers([1, 2, 3, 4], 42, test_session=1)


if __name__ == "__main__":
    unittest.main()
