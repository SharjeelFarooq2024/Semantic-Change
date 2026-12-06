"""Word-agnostic heads over (usage, definition) pair features: one shared model for all words."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


class GlobalLogReg:
    """Class-balanced logistic regression trained on pooled rows of many words."""

    def __init__(self, c: float = 0.01, max_iter: int = 2000, seed: int = 42):
        """Set the regularisation strength and iteration limit."""
        self.c, self.max_iter, self.seed = c, max_iter, seed
        self.scaler: StandardScaler | None = None
        self.model: LogisticRegression | None = None

    def fit(self, features: np.ndarray, words: ArrayLike, labels: ArrayLike) -> GlobalLogReg:
        """Fit one shared class-balanced logistic regression on pair features."""
        self.scaler = StandardScaler().fit(features)
        self.model = LogisticRegression(
            C=self.c, class_weight="balanced", max_iter=self.max_iter, random_state=self.seed
        ).fit(self.scaler.transform(features), np.asarray(labels))
        return self

    def predict_scores(self, features: np.ndarray, words: ArrayLike) -> np.ndarray:
        """Return the positive-class probability per row."""
        assert self.scaler is not None and self.model is not None
        return self.model.predict_proba(self.scaler.transform(features))[:, 1]


class GlobalPrior:
    """Constant score = positive rate of all training rows (the word-agnostic majority baseline)."""

    def __init__(self) -> None:
        """Start with an uninformative rate of 0.5."""
        self.rate = 0.5

    def fit(self, features: np.ndarray, words: ArrayLike, labels: ArrayLike) -> GlobalPrior:
        """Store the overall positive rate of the training rows."""
        self.rate = float(np.mean(np.asarray(labels)))
        return self

    def predict_scores(self, features: np.ndarray, words: ArrayLike) -> np.ndarray:
        """Return the stored rate for every row."""
        return np.full(len(np.asarray(words)), self.rate)
