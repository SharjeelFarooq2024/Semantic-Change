"""Tests for data."""

import numpy as np
import pandas as pd
import pytest

from semchange.data.groups import near_duplicate_groups
from semchange.data.load import load_training, load_usages, validate_usages
from semchange.data.splits import fold_assignment, inner_folds, inner_seed, leave_one_group_out

DATA = "data/raw/dev/SV"


def _frame(**overrides):
    row = {"word": "a", "sentence_id": "s1", "text": "hej värld", "start": 0, "end": 3}
    return pd.DataFrame([{**row, **overrides}])


def test_dev_data_loads_and_has_expected_shape():
    """Dev data loads and has expected shape."""
    frame = load_training(DATA)
    assert len(frame) == 1983 and frame.word.nunique() == 10
    assert set(frame.label) == {0, 1}


@pytest.mark.parametrize(
    "bad", [{"start": 5, "end": 3}, {"end": 99}, {"start": -1}, {"start": True}]
)
def test_invalid_offsets_rejected(bad):
    """Invalid offsets rejected."""
    with pytest.raises(ValueError):
        validate_usages(_frame(**bad))


def test_duplicate_identity_rejected():
    """Duplicate identity rejected."""
    with pytest.raises(ValueError):
        validate_usages(pd.concat([_frame(), _frame()]))


def test_near_duplicates_join_and_are_deterministic():
    """Near duplicates join and are deterministic."""
    texts = ["Det var en gång en katt.", "det var en gång en katt", "helt annan mening här"]
    first = near_duplicate_groups(texts)
    assert first[0] == first[1] != first[2]
    assert np.array_equal(first, near_duplicate_groups(texts))


def test_fold_assignment_matches_legacy_seed42():
    """Fold assignment matches legacy seed42."""
    frame = load_training(DATA)
    ours = fold_assignment(frame, seed=42)
    legacy = pd.read_csv("reference/legacy/subtask2/splits_seed42.csv")
    assert ours[["word", "sentence_id"]].equals(legacy[["word", "sentence_id"]])
    assert np.array_equal(ours.near_dup, legacy.near_dup)
    assert np.array_equal(ours.outer_fold, legacy.outer_fold)


def test_no_group_leakage_in_inner_folds():
    """No group leakage in inner folds."""
    frame = load_training(DATA)
    groups = near_duplicate_groups(frame.text.tolist())
    for fold in inner_folds(frame, groups, seed=inner_seed(42, 0)):
        assert not set(groups[fold.train]) & set(groups[fold.test])


def test_leave_one_group_out_partitions_rows():
    """Leave one group out partitions rows."""
    usages = load_usages(DATA)
    folds = list(leave_one_group_out(usages.word))
    assert len(folds) == 10
    assert sum(len(f.test) for f in folds) == len(usages)
