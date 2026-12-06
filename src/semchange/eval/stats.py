"""Paired uncertainty estimates for comparing systems on the same rows/words."""

from __future__ import annotations

from itertools import product

import numpy as np
from numpy.typing import ArrayLike


def paired_bootstrap(
    diffs: ArrayLike, *, n_boot: int = 10_000, seed: int = 0, alpha: float = 0.05
) -> dict[str, float]:
    """Bootstrap the mean of paired differences (e.g. per-word F1 of system A minus B)."""
    d = np.asarray(diffs, dtype=float)
    if d.size == 0:
        raise ValueError("No paired differences supplied")
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, d.size, size=(n_boot, d.size))].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return {"mean": float(d.mean()), "ci_low": float(lo), "ci_high": float(hi)}


def sign_flip_pvalue(diffs: ArrayLike) -> float:
    """Exact two-sided sign-flip test of mean difference = 0 (feasible for <= ~20 pairs)."""
    d = np.asarray(diffs, dtype=float)
    n = d.size
    if n == 0 or n > 20:
        raise ValueError("Exact sign-flip needs 1..20 pairs")
    observed = abs(d.mean())
    signs = np.array(list(product([-1.0, 1.0], repeat=n)))
    stats = np.abs((signs * d).mean(axis=1))
    return float(np.mean(stats >= observed - 1e-12))


def holm_correction(pvalues: ArrayLike) -> list[float]:
    """Holm step-down adjusted p-values, returned in the input order."""
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (len(p) - rank) * p[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted.tolist()
