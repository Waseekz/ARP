"""YAML configuration loader with automatic local vs. Google Colab path resolution."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def is_colab() -> bool:
    """Detect whether code is executing inside Google Colab."""
    return "COLAB_RELEASE_TAG" in os.environ or Path("/content").exists()


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_experiment_config(config_path: str | Path | None = None) -> dict[str, Any]:
    path = Path(config_path) if config_path else PROJECT_ROOT / "configs" / "experiment.yaml"
    return load_yaml(path)


def load_paths(paths_file: str | Path | None = None, profile: str | None = None) -> dict[str, Path]:
    """Load dataset & output paths with environment-variable overrides.

    Supported env overrides:
      MER_IEMOCAP_DIR, MER_FER2013_DIR, MER_CMU_MOSEI_DIR, MER_CMU_MOSI_DIR,
      MER_PROCESSED_DIR, MER_RESULTS_DIR
    """
    path = Path(paths_file) if paths_file else PROJECT_ROOT / "configs" / "paths.yaml"
    raw = load_yaml(path)
    active = profile or ("colab" if is_colab() else "local")
    section = raw[active]

    env_map = {
        "iemocap_dir": "MER_IEMOCAP_DIR",
        "fer2013_dir": "MER_FER2013_DIR",
        "cmu_mosei_dir": "MER_CMU_MOSEI_DIR",
        "cmu_mosi_dir": "MER_CMU_MOSI_DIR",
        "processed_dir": "MER_PROCESSED_DIR",
        "results_dir": "MER_RESULTS_DIR",
    }

    resolved: dict[str, Path] = {}
    for key, val in section.items():
        override = os.environ.get(env_map.get(key, ""))
        p = Path(override if override else val)
        if not p.is_absolute():
            p = (PROJECT_ROOT / p).resolve()
        resolved[key] = p
    return resolved
