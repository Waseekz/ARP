"""Audit all four project datasets and build verified IEMOCAP metadata tables if present.

Usage:
    python scripts/audit_datasets.py
    python scripts/audit_datasets.py --iemocap "E:/Datasets/IEMOCAP_full_release"
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.cmu_multimodal import inspect_cmu_dataset_dir
from src.data.fer2013 import audit_fer2013_dir
from src.data.iemocap import (
    build_iemocap_metadata,
    filter_4class,
    verify_no_speaker_leakage,
)
from src.utils.config import load_paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit available research datasets.")
    parser.add_argument("--iemocap", type=str, default=None, help="Override IEMOCAP directory path")
    parser.add_argument("--fer2013", type=str, default=None, help="Override FER2013 directory path")
    parser.add_argument("--mosei", type=str, default=None, help="Override CMU-MOSEI directory path")
    parser.add_argument("--mosi", type=str, default=None, help="Override CMU-MOSI directory path")
    args = parser.parse_args()

    paths = load_paths()
    iemocap_dir = Path(args.iemocap) if args.iemocap else paths["iemocap_dir"]
    fer2013_dir = Path(args.fer2013) if args.fer2013 else paths["fer2013_dir"]
    mosei_dir = Path(args.mosei) if args.mosei else paths["cmu_mosei_dir"]
    mosi_dir = Path(args.mosi) if args.mosi else paths["cmu_mosi_dir"]
    processed_dir = paths["processed_dir"]
    processed_dir.mkdir(parents=True, exist_ok=True)

    report: dict = {}

    # 1. IEMOCAP
    print("=" * 68)
    print("1. IEMOCAP AUDIT")
    print("=" * 68)
    if iemocap_dir.exists():
        df_all = build_iemocap_metadata(iemocap_dir)
        df_4 = filter_4class(df_all)
        loso_check = verify_no_speaker_leakage(df_4) if not df_4.empty else {"passed": False}

        all_csv = processed_dir / "iemocap_metadata_all.csv"
        four_csv = processed_dir / "iemocap_metadata_4class.csv"
        df_all.to_csv(all_csv, index=False)
        df_4.to_csv(four_csv, index=False)

        report["iemocap"] = {
            "present": True,
            "path": str(iemocap_dir),
            "total_utterances": int(len(df_all)),
            "four_class_utterances": int(len(df_4)),
            "raw_label_counts": df_all["raw_label"].value_counts().to_dict(),
            "four_class_counts": df_4["label_4class"].value_counts().to_dict(),
            "wav_found_4class": int(df_4["wav_exists"].sum()),
            "video_found_4class": int(df_4["video_exists"].sum()),
            "loso_leakage_check": loso_check,
            "saved_metadata": [str(all_csv), str(four_csv)],
        }
        print(f"  FOUND at: {iemocap_dir}")
        print(f"  Total utterances parsed : {len(df_all)} (expected: 10,039)")
        print(f"  4-class subset          : {len(df_4)} (expected: 5,531)")
        print(f"  4-class counts          : {report['iemocap']['four_class_counts']}")
        print(f"  WAV files verified      : {report['iemocap']['wav_found_4class']} / {len(df_4)}")
        print(f"  AVI videos verified     : {report['iemocap']['video_found_4class']} / {len(df_4)}")
        print(f"  LOSO leakage check TC04 : {loso_check}")
    else:
        report["iemocap"] = {"present": False, "path": str(iemocap_dir)}
        print(f"  MISSING: {iemocap_dir}")
        print("  -> Place USC SAIL IEMOCAP_full_release there or pass --iemocap <path>")

    # 2. FER2013
    print("\n" + "=" * 68)
    print("2. FER2013 AUDIT")
    print("=" * 68)
    fer_info = audit_fer2013_dir(fer2013_dir)
    report["fer2013"] = fer_info
    print(json.dumps(fer_info, indent=2))

    # 3. CMU-MOSEI
    print("\n" + "=" * 68)
    print("3. CMU-MOSEI AUDIT")
    print("=" * 68)
    mosei_info = inspect_cmu_dataset_dir(mosei_dir, "CMU-MOSEI")
    report["cmu_mosei"] = mosei_info
    print(json.dumps(mosei_info, indent=2))

    # 4. CMU-MOSI
    print("\n" + "=" * 68)
    print("4. CMU-MOSI AUDIT")
    print("=" * 68)
    mosi_info = inspect_cmu_dataset_dir(mosi_dir, "CMU-MOSI")
    report["cmu_mosi"] = mosi_info
    print(json.dumps(mosi_info, indent=2))

    out_json = processed_dir / "dataset_audit_report.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nAudit report saved to: {out_json}")


if __name__ == "__main__":
    main()
