"""Unit tests for the face pipeline: speaker panel, frame sampling, face selection, crops, encoder I/O."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from src.features.face import (CROP_SIZE, dialog_anchor, fer_input, pool_face_frames, sample_times,
                               select_face, speaker_side, square_crop, to_fer_gray48)
from src.models.face import EMBED_DIM, build_fer_resnet50, forward_with_embedding


class TestFacePipeline(unittest.TestCase):
    def test_speaker_side_follows_mocap_actor(self) -> None:
        self.assertEqual(speaker_side("Ses01F_impro01", "F"), "left")   # mocap actor speaking
        self.assertEqual(speaker_side("Ses01F_impro01", "M"), "right")
        self.assertEqual(speaker_side("Ses05M_script02_2", "M"), "left")
        self.assertEqual(speaker_side("Ses05M_script02_2", "F"), "right")

    def test_pool_face_frames_uses_only_frames_with_a_face(self) -> None:
        emb = np.array([[1.0, 2.0], [3.0, 4.0], [100.0, 100.0], [5.0, 5.0]])
        probs = np.array([[0.2, 0.8], [0.4, 0.6], [0.9, 0.1], [0.5, 0.5]])
        found = np.array([True, True, False, False])   # utterance 0: frames 0-2, utterance 1: frame 3
        pe, pp, nf = pool_face_frames(emb, probs, found, np.array([0, 3, 4]))
        self.assertEqual(pe.shape, (2, 1, 4))
        self.assertEqual(pp.shape, (2, 1, 4))
        np.testing.assert_allclose(pe[0, 0], [2.0, 3.0, 1.0, 1.0])     # mean, std of frames 0-1 only
        np.testing.assert_allclose(pp[0, 0], [0.3, 0.7, 0.1, 0.1], atol=1e-6)
        np.testing.assert_array_equal(nf, [2, 0])
        self.assertFalse(pe[1].any() or pp[1].any())                   # no face -> zeros

    def test_sample_times_bounds(self) -> None:
        short = sample_times(10.0, 10.6)            # 0.6 s -> at least 4 frames
        self.assertEqual(len(short), 4)
        self.assertTrue(np.all((short > 10.0) & (short < 10.6)))
        self.assertEqual(len(sample_times(0.0, 3.0)), 6)    # 2 per second
        self.assertEqual(len(sample_times(0.0, 30.0)), 16)  # capped

    def test_select_face_rejects_low_confidence_and_far_boxes(self) -> None:
        face = np.array([100, 50, 140, 100.0])       # height 50, centre (120, 75)
        arm = np.array([10, 150, 110, 250.0])
        anchor = dialog_anchor([(np.array([face]), np.array([0.999]))])
        np.testing.assert_allclose(anchor[0], [120, 75])
        # arm is low-confidence -> face chosen
        box, prob, n = select_face(np.array([arm, face]), np.array([0.85, 0.97]), anchor)
        np.testing.assert_allclose(box, face)
        self.assertEqual(n, 1)
        # only a confident but far-away box -> rejected
        far = np.array([300, 200, 340, 250.0])
        box, _, _ = select_face(np.array([far]), np.array([0.99]), anchor)
        self.assertIsNone(box)
        # nothing confident -> rejected, best prob reported
        box, prob, n = select_face(np.array([arm]), np.array([0.8]), anchor)
        self.assertIsNone(box)
        self.assertAlmostEqual(prob, 0.8)
        # no anchor -> most confident candidate
        box, _, _ = select_face(np.array([arm, face]), np.array([0.95, 0.99]), None)
        np.testing.assert_allclose(box, face)
        self.assertIsNone(dialog_anchor([(None, None)]))

    def test_square_crop_handles_image_edges(self) -> None:
        img = np.random.default_rng(0).integers(0, 255, (240, 360, 3), dtype=np.uint8)
        for box in ([0, 0, 30, 40], [340, 220, 360, 240], [100, 100, 150, 160]):
            self.assertEqual(square_crop(img, box).shape, (CROP_SIZE, CROP_SIZE, 3))
        self.assertEqual(to_fer_gray48(np.stack([img[:112, :112]] * 2)).shape, (2, 1, 48, 48))

    def test_fer_input_shapes_and_augmentation(self) -> None:
        x = torch.randint(0, 255, (4, 1, 48, 48), dtype=torch.uint8)
        clean = fer_input(x, 64)
        self.assertEqual(tuple(clean.shape), (4, 3, 64, 64))
        a1 = fer_input(x, 64, augment=True, generator=torch.Generator().manual_seed(0))
        a2 = fer_input(x, 64, augment=True, generator=torch.Generator().manual_seed(0))
        torch.testing.assert_close(a1, a2)            # augmentation is reproducible with a seed
        self.assertFalse(torch.allclose(a1, clean))

    def test_encoder_embedding_matches_forward(self) -> None:
        model = build_fer_resnet50(pretrained=False).eval()
        x = fer_input(torch.randint(0, 255, (2, 1, 48, 48), dtype=torch.uint8), 64)
        with torch.no_grad():
            emb, logits = forward_with_embedding(model, x)
            torch.testing.assert_close(logits, model(x))
        self.assertEqual(tuple(emb.shape), (2, EMBED_DIM))


if __name__ == "__main__":
    unittest.main()
