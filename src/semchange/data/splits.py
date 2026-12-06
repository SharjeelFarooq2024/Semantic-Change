"""Leakage-safe cross-validation protocols (grouped, stratified by word x label)."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import pandas as pd

from semchange.data.grouped_kfold import stratified_group_folds
from semchange.data.groups import near_duplicate_groups

INNER_SEED_STRIDE = 10  # inner seed = seed + stride * outer_fold (reference protocol)


@dataclass(frozen=True)
class Fold:
    """One train/test split given as positional row indices."""

    index: int
    train: np.ndarray
    test: np.ndarray


def strata(frame: pd.DataFrame) -> np.ndarray:
    """Stratification key per row: the word joined with its binary label."""
    return (frame["word"].astype(str) + "_" + frame["label"].astype(str)).to_numpy()


def outer_folds(
    frame: pd.DataFrame, groups: np.ndarray, *, n_splits: int = 5, seed: int = 42
) -> Iterator[Fold]:
    """Yield leakage-checked outer folds grouped by near-duplicate component."""
    if len(np.unique(groups)) < n_splits:
        raise ValueError("Not enough independent groups for the requested number of folds")
    folds = stratified_group_folds(strata(frame), groups, n_splits=n_splits, seed=seed)
    for i, (train, test) in enumerate(folds):
        _assert_no_overlap(groups, train, test)
        yield Fold(i, train, test)


def inner_folds(
    frame: pd.DataFrame, groups: np.ndarray, *, n_splits: int = 3, seed: int
) -> Iterator[Fold]:
    """Inner calibration folds over an outer-training subset (positional indices of ``frame``)."""
    folds = stratified_group_folds(strata(frame), groups, n_splits=n_splits, seed=seed)
    for i, (train, val) in enumerate(folds):
        _assert_no_overlap(groups, train, val)
        yield Fold(i, train, val)


def inner_seed(seed: int, outer_fold: int) -> int:
    """Seed of the inner calibration split for a given outer fold."""
    return seed + INNER_SEED_STRIDE * outer_fold


def fold_assignment(frame: pd.DataFrame, *, n_splits: int = 5, seed: int = 42) -> pd.DataFrame:
    """Table of (word, sentence_id, label, near_dup, outer_fold), one row per usage."""
    groups = near_duplicate_groups(frame["text"].tolist())
    fold_ids = np.full(len(frame), -1, dtype=int)
    for fold in outer_folds(frame, groups, n_splits=n_splits, seed=seed):
        fold_ids[fold.test] = fold.index
    if (fold_ids < 0).any():
        raise AssertionError("Every row must be tested exactly once")
    table = frame[["word", "sentence_id", "label"]].copy()
    table["near_dup"], table["outer_fold"] = groups, fold_ids
    return table


def leave_one_group_out(values: pd.Series) -> Iterator[Fold]:
    """Generic leave-one-X-out folds (X = lemma for LOLO, period for LOPO)."""
    array = values.to_numpy()
    for i, value in enumerate(sorted(set(array))):
        test = np.flatnonzero(array == value)
        train = np.flatnonzero(array != value)
        yield Fold(i, train, test)


def _assert_no_overlap(groups: np.ndarray, train: np.ndarray, test: np.ndarray) -> None:
    if set(groups[train]) & set(groups[test]):
        raise AssertionError("Group leakage between train and test rows")
