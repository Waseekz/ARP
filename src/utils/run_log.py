"""Run records so every experiment can be reviewed and explained afterwards.

Each run writes into its results folder:
  run_log.txt  timestamped copy of everything printed to the console (appended per run)
  config.json  all settings, the exact command, git commit, package versions and GPU
"""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def git_commit() -> str:
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT,
                             capture_output=True, text=True, timeout=10).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=PROJECT_ROOT,
                               capture_output=True, text=True, timeout=10).stdout.strip()
        return f"{sha}{' (+uncommitted changes)' if dirty else ''}" if sha else "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def environment_info() -> dict[str, Any]:
    info: dict[str, Any] = {"python": platform.python_version(), "platform": platform.platform()}
    try:
        import numpy
        import torch

        info.update(numpy=numpy.__version__, torch=torch.__version__,
                    cuda=torch.version.cuda,
                    gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")
    except ImportError:
        pass
    return info


class RunLog:
    """Print-and-save logger for one experiment folder."""

    def __init__(self, out_dir: str | Path, title: str) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.out_dir / "run_log.txt"
        self._fh = open(self.path, "a", encoding="utf-8")
        self.started = datetime.now()
        bar = "=" * 78
        self._write(f"\n{bar}\n{title}\nstarted {self.started:%Y-%m-%d %H:%M:%S} | "
                    f"command: python {' '.join(sys.argv)}\ngit commit: {git_commit()}\n{bar}")

    def _write(self, text: str) -> None:
        print(text, flush=True)
        self._fh.write(text + "\n")
        self._fh.flush()

    def __call__(self, msg: str) -> None:
        self._write(f"[{datetime.now():%H:%M:%S}] {msg}")

    def save_config(self, settings: dict[str, Any]) -> None:
        record = {
            "started": f"{self.started:%Y-%m-%d %H:%M:%S}",
            "command": "python " + " ".join(sys.argv),
            "git_commit": git_commit(),
            "environment": environment_info(),
            "settings": settings,
        }
        (self.out_dir / "config.json").write_text(json.dumps(record, indent=2, default=str))

    def close(self) -> None:
        mins = (datetime.now() - self.started).total_seconds() / 60
        self._write(f"finished {datetime.now():%Y-%m-%d %H:%M:%S} ({mins:.1f} min)")
        self._fh.close()
