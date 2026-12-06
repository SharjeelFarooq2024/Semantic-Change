"""Reference Subtask 2 classifier: one scaled polynomial SVM per target word."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import expit
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


@dataclass(frozen=True)
class SVMParams:
    """Hyper-parameters of the per-word polynomial SVM (reference values by default)."""

    C: float = 1.0
    kernel: str = "poly"
    degree: int = 2
    coef0: float = 1.0
    gamma: str = "scale"
    class_weight: str | None = "balanced"
    cache_size_mb: int = 32
    random_state: int = 42
    scale: bool = True


@dataclass
class _Head:
    constant: float | None = None
    scaler: StandardScaler | None = None
    model: SVC | None = None


class WordSVM:
    """Per-word heads; a word whose training labels are constant gets a constant score."""

    def __init__(self, params: SVMParams = SVMParams()):
        """Create the per-word SVM bank with the given parameters."""
        self.params = params
        self.heads: dict[str, _Head] = {}

    def fit(self, features: np.ndarray, words: ArrayLike, labels: ArrayLike) -> WordSVM:
        """Train one scaled SVM per word; a word with one class gets a constant score."""
        w, y = np.asarray(words), np.asarray(labels)
        p = self.params
        self.heads = {}
        for word in np.unique(w):
            keep = w == word
            target = y[keep]
            if len(np.unique(target)) == 1:
                self.heads[str(word)] = _Head(constant=float(target[0]))
                continue
            scaler = StandardScaler() if p.scale else None
            x = scaler.fit_transform(features[keep]) if scaler else features[keep]
            model = SVC(
                C=p.C,
                kernel=p.kernel,
                degree=p.degree,
                coef0=p.coef0,
                gamma=p.gamma,
                class_weight=p.class_weight,
                cache_size=p.cache_size_mb,
                random_state=p.random_state,
            )
            model.fit(x, target)
            self.heads[str(word)] = _Head(scaler=scaler, model=model)
        return self

    def predict_scores(self, features: np.ndarray, words: ArrayLike) -> np.ndarray:
        """Score rows with their word's head; raises for words without a head."""
        w = np.asarray(words)
        unknown = sorted(set(map(str, w)) - set(self.heads))
        if unknown:
            raise ValueError(
                f"No trained head for words {unknown}; train on labelled examples first"
            )
        scores = np.full(len(w), np.nan)
        for word in np.unique(w):
            keep = w == word
            head = self.heads[str(word)]
            if head.constant is not None:
                scores[keep] = head.constant
            else:
                assert head.model is not None
                x = head.scaler.transform(features[keep]) if head.scaler else features[keep]
                scores[keep] = expit(head.model.decision_function(x))
        if not np.isfinite(scores).all():
            raise ValueError("Non-finite prediction scores")
        return scores
