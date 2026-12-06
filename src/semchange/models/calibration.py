"""Per-word decision thresholds fitted on inner out-of-fold scores.

Rule (reference protocol): choose a global cutoff on a fixed grid that maximises the mean
per-word macro F1; for each word, choose the best local cutoff among midpoints between
observed scores (only cutoffs that make both predicted classes non-empty when both gold
classes exist); the final threshold is ``shrinkage * global + (1 - shrinkage) * local``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True)
class CalibrationParams:
    """Shrinkage and the global-threshold grid used by `fit_calibration`."""

    shrinkage: float = 0.5
    grid_start: float = 0.025
    grid_end: float = 0.975
    grid_points: int = 77


@dataclass(frozen=True)
class Calibration:
    """Fitted global threshold and per-word thresholds."""

    global_threshold: float
    per_word: dict[str, float]
    shrinkage: float


def binary_macro(y: np.ndarray, prediction: np.ndarray) -> np.ndarray:
    """Two-class macro F1 for one or many prediction columns (classes absent everywhere are skipped)."""
    pred = np.asarray(prediction, dtype=bool)
    if pred.ndim == 1:
        pred = pred[:, None]
    pos = np.asarray(y, dtype=bool)[:, None]
    tp = np.sum(pos & pred, axis=0)
    tn = np.sum(~pos & ~pred, axis=0)
    fp = np.sum(~pos & pred, axis=0)
    fn = np.sum(pos & ~pred, axis=0)
    pos_den, neg_den = 2 * tp + fp + fn, 2 * tn + fp + fn
    pos_f = np.divide(2 * tp, pos_den, out=np.zeros(pos_den.shape), where=pos_den > 0)
    neg_f = np.divide(2 * tn, neg_den, out=np.zeros(neg_den.shape), where=neg_den > 0)
    return (pos_f + neg_f) / ((pos_den > 0).astype(int) + (neg_den > 0).astype(int))


def fit_calibration(
    words: ArrayLike,
    labels: ArrayLike,
    scores: ArrayLike,
    params: CalibrationParams = CalibrationParams(),
) -> Calibration:
    """Fit global and per-word thresholds from out-of-fold scores."""
    w, y, s = np.asarray(words), np.asarray(labels), np.asarray(scores, dtype=float)
    grid = np.linspace(params.grid_start, params.grid_end, params.grid_points)
    pred = s[:, None] >= grid[None, :]
    per_word_scores = [binary_macro(y[w == word], pred[w == word]) for word in np.unique(w)]
    global_t = float(grid[np.argmax(np.mean(per_word_scores, axis=0))])
    thresholds: dict[str, float] = {}
    for word in np.unique(w):
        keep = w == word
        unique = np.unique(s[keep])
        candidates = np.unique(
            np.r_[params.grid_start, (unique[1:] + unique[:-1]) / 2, global_t, params.grid_end]
        )
        local_pred = s[keep, None] >= candidates[None, :]
        local_scores = binary_macro(y[keep], local_pred)
        eligible = np.ones(len(candidates), dtype=bool)
        if len(np.unique(y[keep])) == 2:
            counts = local_pred.sum(axis=0)
            eligible = (counts > 0) & (counts < keep.sum())
            local_scores[~eligible] = -1
        local_t = float(candidates[np.argmax(local_scores)]) if eligible.any() else global_t
        thresholds[str(word)] = params.shrinkage * global_t + (1 - params.shrinkage) * local_t
    return Calibration(global_t, thresholds, params.shrinkage)


def apply_calibration(words: ArrayLike, scores: ArrayLike, calibration: Calibration) -> np.ndarray:
    """Turn scores into 0/1 predictions using per-word thresholds."""
    cutoffs = np.array(
        [calibration.per_word.get(str(w), calibration.global_threshold) for w in np.asarray(words)]
    )
    return (np.asarray(scores) >= cutoffs).astype(int)
