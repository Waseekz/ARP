"""Download helper for public research datasets (FER2013, CMU-MOSEI, CMU-MOSI).

Note: IEMOCAP is licensed by USC SAIL and MUST be placed manually under data/raw/IEMOCAP_full_release/.

Usage:
    python scripts/download_public_datasets.py --dataset fer2013
    python scripts/download_public_datasets.py --dataset cmu_mosei
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import load_paths


def download_cmu_mosei_hf(target_dir: Path) -> None:
    """Download CMU-MOSEI pre-extracted `.csd` sequences from Hugging Face mirror."""
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise RuntimeError(
            "huggingface_hub is required. Install it with: pip install huggingface_hub"
        ) from exc

    target_dir.mkdir(parents=True, exist_ok=True)
    repo_id = "reeha-parkar/cmu-mosei-comp-seq"
    files = [
        "CMU_MOSEI_COVAREP.csd",
        "CMU_MOSEI_VisualFacet42.csd",
        "CMU_MOSEI_Labels.csd",
    ]
    for fname in files:
        print(f"Downloading {fname} from {repo_id} -> {target_dir} ...")
        hf_hub_download(
            repo_id=repo_id,
            repo_type="dataset",
            filename=fname,
            local_dir=str(target_dir),
        )
    print("CMU-MOSEI `.csd` download complete.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download public datasets for the MER project.")
    parser.add_argument(
        "--dataset",
        choices=["fer2013", "cmu_mosei", "cmu_mosi"],
        required=True,
        help="Which public dataset to download",
    )
    args = parser.parse_args()
    paths = load_paths()

    if args.dataset == "cmu_mosei":
        download_cmu_mosei_hf(paths["cmu_mosei_dir"])
    elif args.dataset == "fer2013":
        print("FER2013 download instructions:")
        print("  Option A (Kaggle CLI): kaggle datasets download -d msambare/fer2013 -p data/raw/fer2013 --unzip")
        print("  Option B (ICML CSV)  : Place fer2013.csv inside", paths["fer2013_dir"])
    elif args.dataset == "cmu_mosi":
        print("CMU-MOSI download instructions:")
        print("  Use MMSA pre-aligned bundle or CMU-MultimodalSDK and place files in", paths["cmu_mosi_dir"])


if __name__ == "__main__":
    main()
