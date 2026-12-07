"""Near-duplicate grouping used to keep leaked contexts inside one CV fold."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Sequence

import numpy as np

MAX_BLOCK = 300  # tokens shared by more rows than this are too common to generate candidates


def _normalise(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", str(text).lower())).strip()


def token_set(text: str) -> set[str]:
    """The normalised token set used for near-duplicate matching."""
    return set(_normalise(text).split())


def jaccard(a: set[str], b: set[str]) -> float:
    """Jaccard similarity of two token sets (0 when both are empty)."""
    union = len(a | b)
    return len(a & b) / union if union else 0.0


def near_duplicate_groups(texts: Sequence[str], threshold: float = 0.8) -> np.ndarray:
    """Connected components of rows whose token sets have Jaccard >= ``threshold``.

    Exact (normalised) duplicates are always joined. Component ids are consecutive integers
    ordered by the first row they contain, so the result is deterministic.
    """
    clean = [_normalise(t) for t in texts]
    tokens = [set(t.split()) for t in clean]
    parent = list(range(len(tokens)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def join(a: int, b: int) -> None:
        a, b = find(a), find(b)
        parent[max(a, b)] = min(a, b)

    exact: dict[str, list[int]] = defaultdict(list)
    inverted: dict[str, list[int]] = defaultdict(list)
    for i, text in enumerate(clean):
        exact[text].append(i)
        for token in tokens[i]:
            inverted[token].append(i)
    for indices in exact.values():
        for i in indices[1:]:
            join(indices[0], i)
    candidates: set[tuple[int, int]] = set()
    for indices in inverted.values():
        if 1 < len(indices) < MAX_BLOCK:
            candidates.update(
                (indices[a], indices[b])
                for a in range(len(indices))
                for b in range(a + 1, len(indices))
            )
    for i, j in candidates:
        common = len(tokens[i] & tokens[j])
        union = len(tokens[i]) + len(tokens[j]) - common
        if union and common / union >= threshold:
            join(i, j)
    mapping: dict[int, int] = {}
    result = []
    for i in range(len(tokens)):
        root = find(i)
        mapping.setdefault(root, len(mapping))
        result.append(mapping[root])
    return np.array(result, dtype=int)
