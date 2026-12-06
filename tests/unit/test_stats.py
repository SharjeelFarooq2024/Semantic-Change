"""Tests for stats."""

import numpy as np
import pytest

from semchange.eval.stats import holm_correction, paired_bootstrap, sign_flip_pvalue


def test_bootstrap_ci_contains_mean_and_is_seeded():
    """Bootstrap ci contains mean and is seeded."""
    d = np.array([0.1, 0.2, 0.15, 0.05, 0.3])
    a, b = paired_bootstrap(d, seed=1), paired_bootstrap(d, seed=1)
    assert a == b and a["ci_low"] <= a["mean"] <= a["ci_high"]


def test_sign_flip_minimum_p_for_five_pairs():
    """Sign flip minimum p for five pairs."""
    assert sign_flip_pvalue([1, 1, 1, 1, 1]) == pytest.approx(2 / 32)


def test_holm_is_monotone_and_bounded():
    """Holm is monotone and bounded."""
    adj = holm_correction([0.01, 0.04, 0.03])
    assert adj == pytest.approx([0.03, 0.06, 0.06]) and max(adj) <= 1.0
