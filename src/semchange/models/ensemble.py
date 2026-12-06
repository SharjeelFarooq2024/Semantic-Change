"""Score-averaging ensemble of per-word SVMs over different feature views.

Each view is a column block of one concatenated feature matrix. A head is trained per view and
the probability-like scores are averaged, which lowers variance without any tuning.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from semchange.models.frozen_svm import SVMParams, WordSVM


class MultiViewWordSVM:
    """Average per-word SVM scores over several column blocks (feature views)."""

    def __init__(self, slices: list[slice], params: SVMParams | None = None):
        """Set the column slices (one per view) and the SVM parameters."""
        self.slices = slices
        self.params = params or SVMParams()
        self.heads: list[WordSVM] = []

    def fit(self, features: np.ndarray, words: ArrayLike, labels: ArrayLike) -> MultiViewWordSVM:
        """Train one WordSVM per view on its column slice."""
        self.heads = [WordSVM(self.params).fit(features[:, s], words, labels) for s in self.slices]
        return self

    def predict_scores(self, features: np.ndarray, words: ArrayLike) -> np.ndarray:
        """Average the views' scores for each row."""
        scores = [
            h.predict_scores(features[:, s], words)
            for h, s in zip(self.heads, self.slices, strict=True)
        ]
        return np.mean(scores, axis=0)
