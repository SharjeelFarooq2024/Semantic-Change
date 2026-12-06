"""Tests for models."""

import numpy as np
import pytest

from semchange.eval.metrics import per_word_f1
from semchange.models.calibration import (
    CalibrationParams,
    apply_calibration,
    binary_macro,
    fit_calibration,
)
from semchange.models.frozen_svm import WordSVM


def test_binary_macro_matches_sklearn():
    """Binary macro matches sklearn."""
    from sklearn.metrics import f1_score

    rng = np.random.RandomState(0)
    y, p = rng.randint(0, 2, 200), rng.randint(0, 2, 200)
    assert binary_macro(y, p)[0] == pytest.approx(f1_score(y, p, average="macro"))


def test_binary_macro_single_class_cases():
    """Binary macro single class cases."""
    assert binary_macro(np.zeros(5), np.zeros(5))[0] == pytest.approx(1.0)
    assert binary_macro(np.zeros(5), np.ones(5))[0] == 0.0


def _toy_words(n=60, seed=0):
    rng = np.random.RandomState(seed)
    words = np.array(["a"] * n + ["b"] * n)
    y = np.r_[(rng.rand(n) < 0.3), (rng.rand(n) < 0.7)].astype(int)
    scores = np.clip(0.5 + (y - 0.5) * 0.4 + rng.randn(2 * n) * 0.15, 0.01, 0.99)
    return words, y, scores


def test_calibration_never_degenerate_when_both_classes_exist():
    """Calibration never degenerate when both classes exist."""
    words, y, scores = _toy_words()
    cal = fit_calibration(words, y, scores, CalibrationParams())
    pred = apply_calibration(words, scores, cal)
    for w in ("a", "b"):
        assert 0 < pred[words == w].sum() < (words == w).sum()
    assert per_word_f1(words, y, pred)["a"] > 0.6


def test_calibration_unknown_word_uses_global_threshold():
    """Calibration unknown word uses global threshold."""
    words, y, scores = _toy_words()
    cal = fit_calibration(words, y, scores)
    out = apply_calibration(["zzz"], [cal.global_threshold + 1e-6], cal)
    assert out.tolist() == [1]


def test_word_svm_constant_word_and_unknown_word():
    """Word svm constant word and unknown word."""
    rng = np.random.RandomState(0)
    x = rng.randn(40, 6)
    words = np.array(["a"] * 20 + ["const"] * 20)
    y = np.r_[rng.randint(0, 2, 20), np.ones(20, dtype=int)]
    svm = WordSVM().fit(x, words, y)
    scores = svm.predict_scores(x, words)
    assert (scores[words == "const"] == 1.0).all()
    assert np.isfinite(scores).all()
    with pytest.raises(ValueError):
        svm.predict_scores(x[:2], np.array(["new", "new"]))


def test_multiview_ensemble_averages_per_view_scores():
    """Multiview ensemble averages per view scores."""
    from semchange.models.ensemble import MultiViewWordSVM

    rng = np.random.RandomState(0)
    x = rng.randn(80, 12)
    words = np.array(["a"] * 40 + ["b"] * 40)
    y = rng.randint(0, 2, 80)
    slices = [slice(0, 6), slice(6, 12)]
    ens = MultiViewWordSVM(slices).fit(x, words, y)
    singles = [WordSVM().fit(x[:, s], words, y).predict_scores(x[:, s], words) for s in slices]
    assert np.allclose(ens.predict_scores(x, words), np.mean(singles, axis=0))
