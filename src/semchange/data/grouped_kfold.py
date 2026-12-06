"""Version-independent stratified group k-fold.

This is the algorithm of scikit-learn 1.7.2 ``StratifiedGroupKFold`` (BSD-3-Clause,
Copyright the scikit-learn developers), kept in-tree on purpose: scikit-learn >= 1.8 changed
how ``shuffle=True`` permutes groups, which changes every fold assignment and therefore every
threshold calibrated on inner folds. The reference results of the original project were
produced with the 1.7.2 behaviour, so reproducing them (and keeping splits stable across
library upgrades) requires pinning the algorithm itself. See docs/decisions/0018-own-group-kfold.md.

Known quirk, preserved deliberately: with ``shuffle=True`` the per-group class-count rows are
shuffled without re-mapping group ids. The folds are still valid (no group is split, classes
stay roughly balanced); only *which* groups land together is an arbitrary but deterministic
function of the seed.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator, Sequence

import numpy as np


def stratified_group_folds(
    strata: Sequence[object] | np.ndarray,
    groups: Sequence[object] | np.ndarray,
    *,
    n_splits: int,
    seed: int,
    shuffle: bool = True,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield ``(train_indices, test_indices)`` per fold.

    Rows sharing a group id are never separated; ``strata`` class proportions are balanced
    across folds as much as the groups allow.
    """
    strata = np.asarray(strata)
    groups = np.asarray(groups)
    if len(strata) != len(groups):
        raise ValueError("strata and groups must have the same length")
    _, y_inv, y_cnt = np.unique(strata, return_inverse=True, return_counts=True)
    n_classes = len(y_cnt)
    _, groups_inv, groups_cnt = np.unique(groups, return_inverse=True, return_counts=True)
    if n_splits > len(groups_cnt):
        raise ValueError(f"n_splits={n_splits} exceeds the number of groups ({len(groups_cnt)})")

    y_counts_per_group = np.zeros((len(groups_cnt), n_classes))
    for class_idx, group_idx in zip(y_inv, groups_inv, strict=True):
        y_counts_per_group[group_idx, class_idx] += 1
    y_counts_per_fold = np.zeros((n_splits, n_classes))
    groups_per_fold: dict[int, set[int]] = defaultdict(set)

    if shuffle:
        np.random.RandomState(seed).shuffle(y_counts_per_group)

    order = np.argsort(-np.std(y_counts_per_group, axis=1), kind="mergesort")
    for group_idx in order:
        counts = y_counts_per_group[group_idx]
        best = _best_fold(y_counts_per_fold, y_cnt, counts, n_splits)
        y_counts_per_fold[best] += counts
        groups_per_fold[best].add(int(group_idx))

    everything = np.arange(len(strata))
    for fold in range(n_splits):
        in_fold = np.isin(groups_inv, list(groups_per_fold[fold]))
        yield everything[~in_fold], everything[in_fold]


def _best_fold(
    per_fold: np.ndarray, class_totals: np.ndarray, group_counts: np.ndarray, n_splits: int
) -> int:
    best, best_eval, best_size = 0, np.inf, np.inf
    for i in range(n_splits):
        per_fold[i] += group_counts
        spread = np.std(per_fold / class_totals.reshape(1, -1), axis=0)
        per_fold[i] -= group_counts
        value = float(np.mean(spread))
        size = float(np.sum(per_fold[i]))
        if value < best_eval or (np.isclose(value, best_eval) and size < best_size):
            best, best_eval, best_size = i, value, size
    return best
