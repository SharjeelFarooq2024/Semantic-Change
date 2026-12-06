"""Filesystem locations, overridable through environment variables.

Resolution order for data and reference results: environment variable, then the working
directory (a repo checkout), then the copy bundled inside the installed wheel.
"""

from __future__ import annotations

import os
from pathlib import Path

DATA_ENV = "SEMCHANGE_DATA_DIR"
REFERENCE_ENV = "SEMCHANGE_REFERENCE_DIR"
RUNS_ENV = "SEMCHANGE_RUNS_DIR"
CACHE_ENV = "SEMCHANGE_CACHE_DIR"

_BUNDLED = Path(__file__).resolve().parent / "_bundled"


def data_dir() -> Path:
    """Directory holding usages.jsonl & friends."""
    if DATA_ENV in os.environ:
        return Path(os.environ[DATA_ENV])
    local = Path("data/raw/dev/SV")
    return local if local.is_dir() else _BUNDLED / "data" / "SV"


def reference_dir() -> Path:
    """Directory holding the committed reference results (legacy golden files, tables)."""
    if REFERENCE_ENV in os.environ:
        return Path(os.environ[REFERENCE_ENV])
    local = Path("reference")
    return local if local.is_dir() else _BUNDLED / "reference"


def runs_dir() -> Path:
    """Where run folders are written (default ./runs)."""
    return Path(os.environ.get(RUNS_ENV, "runs"))


def cache_dir() -> Path:
    """Where the feature cache lives (default ./.cache)."""
    return Path(os.environ.get(CACHE_ENV, ".cache"))


def config_path(path: Path | str) -> Path:
    """An existing config path, or the bundled ``configs/<name>`` of the installed package."""
    path = Path(path)
    if path.exists():
        return path
    bundled = _BUNDLED / "configs" / path.name
    if bundled.exists():
        return bundled
    raise FileNotFoundError(f"Config not found: {path}")


def resolve_data_dir(path: Path | str) -> Path:
    """``path`` if it exists, otherwise the default/bundled dataset directory."""
    path = Path(path)
    return path if (path / "usages.jsonl").exists() else data_dir()
