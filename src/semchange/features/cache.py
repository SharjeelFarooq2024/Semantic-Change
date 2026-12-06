"""Content-addressed per-usage feature cache.

Key = sha256 of everything that determines the vectors: the context window text, the target
span inside it, the maximum token length and the encoder revision. A changed text, offset or
encoder can therefore never hit a stale entry.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

SCHEMA = "layer-means-v1"


def cache_key(window: str, start: int, end: int, max_length: int, revision: str) -> str:
    """Content hash of a context window, target span, token limit and encoder revision."""
    payload = json.dumps(
        [SCHEMA, window, start, end, max_length, revision],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class FeatureCache:
    """On-disk per-usage cache of encoder states, addressed by content hash."""

    def __init__(self, root: Path | str):
        """Create a cache rooted at the given directory."""
        self.root = Path(root)

    def _path(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.npy"

    def get(self, key: str) -> np.ndarray | None:
        """Return the cached array for a key, or None if absent, corrupt or non-finite."""
        path = self._path(key)
        if not path.exists():
            return None
        try:
            value = np.load(path, allow_pickle=False)
        except (OSError, ValueError):
            return None  # truncated/corrupt entry is treated as a miss
        return value if np.isfinite(value).all() else None

    def put(self, key: str, value: np.ndarray) -> None:
        """Atomically store a finite array under a key."""
        if not np.isfinite(value).all():
            raise ValueError("Refusing to cache non-finite features")
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        with tmp.open("wb") as handle:
            np.save(handle, value, allow_pickle=False)
        os.replace(tmp, path)
