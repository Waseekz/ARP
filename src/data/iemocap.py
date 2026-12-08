"""IEMOCAP metadata parser, 4-class mapping, and strict 5-fold LOSO split validator.

Satisfies TC02 (EmoEvaluation parsing), TC03 (full dataset metadata build),
and TC04 (zero speaker leakage across LOSO folds).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

# Matches standard IEMOCAP EmoEvaluation header lines:
# [6.2901 - 8.2357]	Ses01F_impro01_F000	neu	[2.5000, 2.5000, 2.5000]
EMO_LINE_RE = re.compile(
    r"^\[(?P<start>\d+(?:\.\d+)?)\s*-\s*(?P<end>\d+(?:\.\d+)?)\]\s+"
    r"(?P<utt_id>\S+)\s+"
    r"(?P<emotion>[a-zA-Z]+)\s+"
    r"\[\s*(?P<val>[\d.\-]+)\s*,\s*(?P<act>[\d.\-]+)\s*,\s*(?P<dom>[\d.\-]+)\s*\]"
)

# Matches utterance IDs like Ses01F_impro01_M003 or Ses05M_script02_2_F014
UTT_ID_RE = re.compile(
    r"^Ses(?P<session>\d{2})(?P<mocap_gender>[FM])_"
    r"(?P<scenario>(?:impro|script)\d+(?:_\d+[a-z]?)?)_"
    r"(?P<speaker_gender>[FM])(?P<utt_num>[A-Za-z0-9]+)$"
)

CLASSES_4 = ("neutral", "happy", "angry", "sad")
CLASS_TO_ID = {name: idx for idx, name in enumerate(CLASSES_4)}

LABEL_MAP_4CLASS: dict[str, str | None] = {
    "neu": "neutral",
    "hap": "happy",
    "exc": "happy",  # Standard IEMOCAP 4-class protocol merges excited into happy
    "ang": "angry",
    "sad": "sad",
    "fru": None,
    "sur": None,
    "fea": None,
    "dis": None,
    "oth": None,
    "xxx": None,  # No majority annotator agreement (~25% of utterances)
}


def parse_utterance_id(utt_id: str) -> dict[str, str | int]:
    """Extract session, actor/speaker IDs, gender, and scenario type from utterance ID."""
    match = UTT_ID_RE.match(utt_id)
    if not match:
        # Fallback parser for rare non-standard suffixes while preserving session & speaker
        parts = utt_id.split("_")
        session = int(parts[0][3:5])
        mocap_gender = parts[0][5:6]
        speaker_gender = parts[-1][0]
        scenario = "_".join(parts[1:-1])
    else:
        session = int(match.group("session"))
        mocap_gender = match.group("mocap_gender")
        speaker_gender = match.group("speaker_gender")
        scenario = match.group("scenario")

    dialog_id = utt_id.rsplit("_", 1)[0]
    scenario_type = "impro" if scenario.startswith("impro") else "script"
    speaker_id = f"Ses{session:02d}_{speaker_gender}"
    return {
        "session": session,
        "dialog_id": dialog_id,
        "mocap_gender": mocap_gender,
        "speaker_gender": speaker_gender,
        "speaker_id": speaker_id,
        "scenario_type": scenario_type,
    }


def parse_emo_eval_file(eval_file: Path, session_dir: Path | None = None) -> list[dict]:
    """Parse one IEMOCAP EmoEvaluation .txt file into utterance dictionaries."""
    records: list[dict] = []
    with open(eval_file, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            m = EMO_LINE_RE.match(line)
            if not m:
                continue
            utt_id = m.group("utt_id")
            raw_label = m.group("emotion").lower()
            meta = parse_utterance_id(utt_id)
            start_sec = float(m.group("start"))
            end_sec = float(m.group("end"))
            label_4 = LABEL_MAP_4CLASS.get(raw_label)

            wav_path = ""
            wav_exists = False
            video_path = ""
            video_exists = False
            if session_dir is not None:
                wp = session_dir / "sentences" / "wav" / meta["dialog_id"] / f"{utt_id}.wav"
                vp = session_dir / "dialog" / "avi" / "DivX" / f"{meta['dialog_id']}.avi"
                wav_path = str(wp)
                wav_exists = wp.is_file()
                video_path = str(vp)
                video_exists = vp.is_file()

            records.append(
                {
                    "utterance_id": utt_id,
                    "dialog_id": meta["dialog_id"],
                    "session": meta["session"],
                    "speaker_id": meta["speaker_id"],
                    "speaker_gender": meta["speaker_gender"],
                    "mocap_gender": meta["mocap_gender"],
                    "scenario_type": meta["scenario_type"],
                    "start_sec": start_sec,
                    "end_sec": end_sec,
                    "duration_sec": round(end_sec - start_sec, 4),
                    "raw_label": raw_label,
                    "label_4class": label_4,
                    "label_id": CLASS_TO_ID[label_4] if label_4 is not None else -1,
                    "valence": float(m.group("val")),
                    "activation": float(m.group("act")),
                    "dominance": float(m.group("dom")),
                    "wav_path": wav_path,
                    "wav_exists": wav_exists,
                    "video_path": video_path,
                    "video_exists": video_exists,
                }
            )
    return records


def build_iemocap_metadata(iemocap_root: str | Path) -> pd.DataFrame:
    """Scan Session1..Session5 and build the complete per-utterance metadata table."""
    root = Path(iemocap_root)
    if not root.exists():
        raise FileNotFoundError(f"IEMOCAP root directory not found: {root}")

    all_records: list[dict] = []
    for session_num in range(1, 6):
        session_dir = root / f"Session{session_num}"
        eval_dir = session_dir / "dialog" / "EmoEvaluation"
        if not eval_dir.exists():
            continue
        for eval_file in sorted(eval_dir.glob("*.txt")):
            # Skip hidden macOS resource fork files like ._Ses01F_impro01.txt
            if eval_file.name.startswith("._"):
                continue
            all_records.extend(parse_emo_eval_file(eval_file, session_dir=session_dir))

    df = pd.DataFrame(all_records)
    if not df.empty:
        df = df.sort_values(["session", "dialog_id", "start_sec", "utterance_id"]).reset_index(drop=True)
    return df


def filter_4class(df: pd.DataFrame) -> pd.DataFrame:
    """Return the standard 4-class subset (neutral, happy+excited, angry, sad)."""
    return df[df["label_4class"].notna()].copy().reset_index(drop=True)


def iter_loso_folds(df: pd.DataFrame) -> Iterator[tuple[int, pd.DataFrame, pd.DataFrame]]:
    """Yield (test_session, train_df, test_df) for 5-fold Leave-One-Session-Out CV."""
    sessions = sorted(df["session"].unique().tolist())
    for test_session in sessions:
        train_df = df[df["session"] != test_session].copy().reset_index(drop=True)
        test_df = df[df["session"] == test_session].copy().reset_index(drop=True)
        yield int(test_session), train_df, test_df


def select_validation_speakers(train_sessions: list[int], seed: int, test_session: int) -> list[str]:
    """Pick two validation speakers from the training sessions: one female, one male,
    from two different sessions, so validation is speaker-independent and gender-balanced.

    Deterministic for a given (seed, test_session); different seeds pick different speakers.
    """
    sessions = sorted(int(s) for s in train_sessions)
    if test_session in sessions or len(sessions) < 2:
        raise ValueError(f"need >= 2 training sessions excluding the test session, got {sessions}")
    rng = np.random.default_rng([seed, test_session])
    s_female, s_male = rng.choice(sessions, size=2, replace=False)
    return [f"Ses{int(s_female):02d}_F", f"Ses{int(s_male):02d}_M"]


def verify_no_speaker_leakage(df: pd.DataFrame) -> dict[str, int | bool]:
    """Assert strict speaker, dialog, and utterance disjointness across every LOSO fold (TC04)."""
    folds_checked = 0
    for test_session, train_df, test_df in iter_loso_folds(df):
        train_speakers = set(train_df["speaker_id"].unique())
        test_speakers = set(test_df["speaker_id"].unique())
        overlap_speakers = train_speakers & test_speakers
        if overlap_speakers:
            raise AssertionError(
                f"Speaker leakage in LOSO fold {test_session}: {sorted(overlap_speakers)}"
            )

        overlap_dialogs = set(train_df["dialog_id"].unique()) & set(test_df["dialog_id"].unique())
        if overlap_dialogs:
            raise AssertionError(
                f"Dialog leakage in LOSO fold {test_session}: {sorted(overlap_dialogs)}"
            )

        overlap_utts = set(train_df["utterance_id"].unique()) & set(test_df["utterance_id"].unique())
        if overlap_utts:
            raise AssertionError(
                f"Utterance leakage in LOSO fold {test_session}: {len(overlap_utts)} overlapping IDs"
            )
        folds_checked += 1

    return {
        "passed": True,
        "folds_checked": folds_checked,
        "unique_speakers": int(df["speaker_id"].nunique()),
        "total_utterances": int(len(df)),
    }
