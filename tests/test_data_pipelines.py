"""Unit & data-integrity tests (TC01, TC02, TC04).

Verifies:
  - TC01: FER2013 CSV decoding, official splits, [0, 1] normalization, 48x48 shape
  - TC02: IEMOCAP EmoEvaluation parsing, 4-class mapping (exc -> happy, xxx/fru excluded)
  - TC04: 5-fold LOSO strict zero speaker, dialog, and utterance leakage
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.fer2013 import parse_fer2013_csv
from src.data.iemocap import (
    build_iemocap_metadata,
    filter_4class,
    verify_no_speaker_leakage,
)


class TestDataPipelines(unittest.TestCase):
    def test_tc01_fer2013_synthetic_csv(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "fer2013.csv"
            rng = np.random.default_rng(42)
            rows = []
            for usage, count in [("Training", 6), ("PublicTest", 3), ("PrivateTest", 3)]:
                for i in range(count):
                    px = " ".join(str(int(v)) for v in rng.integers(0, 256, size=48 * 48))
                    rows.append({"emotion": i % 7, "pixels": px, "Usage": usage})
            pd.DataFrame(rows).to_csv(csv_path, index=False)

            splits = parse_fer2013_csv(csv_path)
            self.assertEqual(set(splits.keys()), {"Training", "PublicTest", "PrivateTest"})
            self.assertEqual(splits["Training"]["images"].shape, (6, 48, 48))
            self.assertEqual(splits["PublicTest"]["images"].shape, (3, 48, 48))
            self.assertEqual(splits["PrivateTest"]["images"].shape, (3, 48, 48))
            for payload in splits.values():
                self.assertGreaterEqual(float(payload["images"].min()), 0.0)
                self.assertLessEqual(float(payload["images"].max()), 1.0)

    def test_tc02_and_tc04_iemocap_parsing_and_loso_integrity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "IEMOCAP_full_release"
            sample_tags = [
                ("F000", "neu"),
                ("M001", "hap"),
                ("F002", "exc"),  # must map to happy
                ("M003", "ang"),
                ("F004", "sad"),
                ("M005", "fru"),  # must be excluded
                ("F006", "xxx"),  # must be excluded
            ]
            for s in range(1, 6):
                eval_dir = root / f"Session{s}" / "dialog" / "EmoEvaluation"
                wav_dir = root / f"Session{s}" / "sentences" / "wav" / f"Ses0{s}F_impro01"
                vid_dir = root / f"Session{s}" / "dialog" / "avi" / "DivX"
                eval_dir.mkdir(parents=True)
                wav_dir.mkdir(parents=True)
                vid_dir.mkdir(parents=True)
                (vid_dir / f"Ses0{s}F_impro01.avi").write_bytes(b"fake_avi")

                lines = ["% [START_TIME - END_TIME] TURN_NAME EMOTION [V, A, D]\n\n"]
                for idx, (spk_num, emo) in enumerate(sample_tags):
                    utt_id = f"Ses0{s}F_impro01_{spk_num}"
                    (wav_dir / f"{utt_id}.wav").write_bytes(b"fake_wav")
                    t0 = idx * 2.0
                    t1 = t0 + 1.5
                    lines.append(f"[{t0:.4f} - {t1:.4f}]\t{utt_id}\t{emo}\t[3.0, 3.0, 3.0]\n")
                (eval_dir / f"Ses0{s}F_impro01.txt").write_text("".join(lines), encoding="utf-8")

            df_all = build_iemocap_metadata(root)
            self.assertEqual(len(df_all), 35)  # 5 sessions * 7 utterances
            self.assertTrue(df_all["wav_exists"].all())
            self.assertTrue(df_all["video_exists"].all())

            df_4 = filter_4class(df_all)
            self.assertEqual(len(df_4), 25)  # 5 sessions * 5 valid 4-class utterances
            counts = df_4["label_4class"].value_counts().to_dict()
            self.assertEqual(counts, {"happy": 10, "neutral": 5, "angry": 5, "sad": 5})

            # TC04: strict speaker & dialog disjointness across all 5 LOSO folds
            result = verify_no_speaker_leakage(df_4)
            self.assertTrue(result["passed"])
            self.assertEqual(result["folds_checked"], 5)
            self.assertEqual(result["unique_speakers"], 10)


if __name__ == "__main__":
    unittest.main()
