"""Tests for baselines cv."""

import numpy as np
import pytest

from semchange.data.load import load_training
from semchange.eval.protocols import nested_cv
from semchange.models.baselines import PriorHead, TfidfParams, TfidfWordClassifier

DATA = "data/raw/dev/SV"


def test_majority_baseline_cv_is_reproducible_and_complete():
    """Majority baseline cv is reproducible and complete."""
    frame = load_training(DATA)
    texts = frame["text"].to_numpy(dtype=object)
    a = nested_cv(frame, texts, PriorHead, seed=42, calibrate=False)
    b = nested_cv(frame, texts, PriorHead, seed=42, calibrate=False)
    assert np.array_equal(a.prediction, b.prediction)
    assert set(a.prediction) <= {0, 1} and 0.3 < a.report["official_f1"] < 0.7


@pytest.mark.slow
def test_tfidf_logreg_runs_through_nested_cv_with_calibration():
    """Tfidf logreg runs through nested cv with calibration."""
    frame = load_training(DATA)
    texts = frame["text"].to_numpy(dtype=object)
    result = nested_cv(
        frame, texts, lambda: TfidfWordClassifier(TfidfParams(model="logreg")), seed=42
    )
    assert len(result.calibrations) == 5
    assert result.report["official_f1"] > 0.45
