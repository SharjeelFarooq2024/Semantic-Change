"""Tests for grouped kfold."""

import numpy as np
import pytest

from semchange.data.grouped_kfold import stratified_group_folds


def _toy():
    rng = np.random.RandomState(0)
    groups = rng.randint(0, 40, size=300)
    strata = rng.randint(0, 3, size=300)
    return strata, groups


def test_groups_never_split_and_every_row_tested_once():
    """Groups never split and every row tested once."""
    strata, groups = _toy()
    seen = np.zeros(len(groups), dtype=int)
    for train, test in stratified_group_folds(strata, groups, n_splits=5, seed=1):
        assert not set(groups[train]) & set(groups[test])
        seen[test] += 1
    assert (seen == 1).all()


def test_deterministic_per_seed_and_differs_across_seeds():
    """Deterministic per seed and differs across seeds."""
    strata, groups = _toy()

    def first_test(seed):
        return next(stratified_group_folds(strata, groups, n_splits=5, seed=seed))[1]

    assert np.array_equal(first_test(3), first_test(3))
    assert not np.array_equal(first_test(3), first_test(4))


def test_too_many_splits_raises():
    """Too many splits raises."""
    with pytest.raises(ValueError):
        list(stratified_group_folds([0, 1], [0, 1], n_splits=5, seed=0))
