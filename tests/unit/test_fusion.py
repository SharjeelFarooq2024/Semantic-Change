"""Tests for fusion."""

import numpy as np
import pandas as pd
import pytest

from semchange.pipelines import fusion


def test_majority_vote_and_even_count_rejected():
    """Majority vote and even count rejected."""
    a, b, c = np.array([1, 0, 1, 0]), np.array([1, 1, 0, 0]), np.array([0, 1, 1, 0])
    assert fusion.majority_vote([a, b, c]).tolist() == [1, 1, 1, 0]
    with pytest.raises(ValueError):
        fusion.majority_vote([a, b])


def test_evaluate_reports_holm_with_family_size():
    """Evaluate reports holm with family size."""
    rng = np.random.RandomState(0)
    frame = pd.DataFrame(
        {"word": np.repeat(list("abcdefghij"), 20), "label": rng.randint(0, 2, 200)}
    )
    ref = {0: rng.randint(0, 2, 200)}
    better = {0: frame.label.to_numpy()}  # perfect system
    t = fusion.evaluate(frame, ref, {"perfect": better}, family_size=5)
    assert t.loc[0, "diff_vs_reference"] > 0 and t.loc[0, "holm_p"] == pytest.approx(
        min(1.0, 5 * t.loc[0, "sign_flip_p"])
    )
