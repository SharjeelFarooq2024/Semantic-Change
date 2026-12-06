"""Turn per-layer pooled states into classifier features."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.preprocessing import normalize

TARGET, CONTEXT = 0, 1  # first axis of the cached (2, 13, 768) per-usage array


@dataclass(frozen=True)
class PoolingSpec:
    """Reference recipe: concat(mean of layers 9-12, mean of layers 5-8) of the target tokens."""

    view: int = TARGET
    upper: tuple[int, ...] = (9, 10, 11, 12)
    middle: tuple[int, ...] = (5, 6, 7, 8)

    @property
    def dimension(self) -> int:
        """Number of feature dimensions this recipe produces."""
        return 768 * (bool(self.upper) + bool(self.middle))


def target_mask(offsets: np.ndarray, start: int, end: int) -> np.ndarray:
    """Boolean mask of sub-word tokens that overlap the half-open character span."""
    return (offsets[:, 0] < end) & (offsets[:, 1] > start) & (offsets[:, 1] > offsets[:, 0])


def layer_group_mean(states: np.ndarray, layers: tuple[int, ...]) -> np.ndarray:
    """``states``: (n, 13, 768) -> (n, 768), mean over the chosen hidden-state indices."""
    return states[:, list(layers), :].mean(axis=1)


def build_features(layer_means: np.ndarray, spec: PoolingSpec = PoolingSpec()) -> np.ndarray:
    """``layer_means``: (n, 2, 13, 768) cached array -> L2-normalised (n, spec.dimension)."""
    states = layer_means[:, spec.view]
    parts = [layer_group_mean(states, g) for g in (spec.upper, spec.middle) if g]
    matrix = normalize(np.hstack(parts).astype(np.float32))
    if not np.isfinite(matrix).all():
        raise ValueError("Non-finite encoder features")
    return matrix
