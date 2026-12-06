"""File-based run folders: config, metrics, predictions, environment, git SHA."""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import yaml
from pydantic import BaseModel

from semchange.paths import runs_dir


def git_sha() -> str:
    """Current commit hash, with '+dirty' for uncommitted changes, or 'unknown'."""
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], capture_output=True, text=True, check=True
        ).stdout.strip()
        return sha + ("+dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def environment() -> dict[str, str]:
    """Versions of Python and the main libraries, recorded with every run."""
    import numpy
    import sklearn
    import torch
    import transformers

    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": numpy.__version__,
        "scikit-learn": sklearn.__version__,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda": str(torch.cuda.is_available()),
    }


def new_run(name: str, config: BaseModel, root: Path | None = None) -> Path:
    """Create a timestamped run folder holding config, git hash and environment."""
    root = root or runs_dir()
    folder = root / f"{datetime.now().strftime('%Y%m%d-%H%M%S')}-{name}"
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "config.yaml").write_text(
        yaml.safe_dump(json.loads(config.model_dump_json()), sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    (folder / "git_sha.txt").write_text(git_sha() + "\n", encoding="utf-8")
    (folder / "env.json").write_text(json.dumps(environment(), indent=2) + "\n", encoding="utf-8")
    return folder
