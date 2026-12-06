"""Tests for lolo."""

import numpy as np
import pandas as pd

from semchange.eval.protocols import lolo_cv
from semchange.models.pair_heads import GlobalLogReg, GlobalPrior


def _toy(n_words=5, per_word=60, seed=0):
    rng = np.random.RandomState(seed)
    words = np.repeat([f"w{i}" for i in range(n_words)], per_word)
    y = rng.randint(0, 2, len(words))
    x = rng.randn(len(words), 8) + y[:, None] * 1.5  # a signal shared across words
    return pd.DataFrame({"word": words, "label": y}), x


def test_every_word_is_predicted_by_a_model_that_never_saw_it():
    """Every word is predicted by a model that never saw it."""
    frame, x = _toy()
    seen: list[set[str]] = []

    class Spy(GlobalPrior):
        def fit(self, features, words, labels):
            seen.append(set(np.unique(words)))
            return super().fit(features, words, labels)

    result = lolo_cv(frame, x, Spy, calibrate=False)
    outer = [s for s in seen if len(s) == 4]
    assert len(outer) == 5  # one fit per held-out word, trained on the other four
    for fold_id, word in enumerate(sorted(frame.word.unique())):
        held_out = set(frame.word[result.outer_fold == fold_id])
        assert held_out == {word}
        assert word not in outer[fold_id]


def test_shared_signal_transfers_to_unseen_words():
    """Shared signal transfers to unseen words."""
    frame, x = _toy()
    result = lolo_cv(frame, x, lambda: GlobalLogReg(c=1.0), calibrate=True)
    assert result.report["official_f1"] > 0.85 and len(result.calibrations) == 5


def test_prior_baseline_is_weak_and_prediction_complete():
    """Prior baseline is weak and prediction complete."""
    frame, x = _toy()
    result = lolo_cv(frame, x, GlobalPrior, calibrate=False)
    assert (result.prediction >= 0).all() and result.report["official_f1"] < 0.7
