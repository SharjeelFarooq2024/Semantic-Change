"""Simple and classical comparison systems for Subtask 2.

All heads follow the ``fit(features, words, labels)`` / ``predict_scores(features, words)``
interface used by :func:`semchange.eval.protocols.nested_cv`. Text heads receive an object
array of usage texts as ``features`` so vectorisers are fitted on training folds only.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC


class PriorHead:
    """Score = the word's training positive rate (thresholded at 0.5 this is the majority class)."""

    def __init__(self) -> None:
        """Create an empty prior head (call `fit` before scoring)."""
        self.rate: dict[str, float] = {}

    def fit(self, features: np.ndarray, words: ArrayLike, labels: ArrayLike) -> PriorHead:
        """Record each word's positive rate in the training rows."""
        w, y = np.asarray(words), np.asarray(labels)
        self.rate = {str(word): float(y[w == word].mean()) for word in np.unique(w)}
        return self

    def predict_scores(self, features: np.ndarray, words: ArrayLike) -> np.ndarray:
        """Return each row's word-level positive rate as its score."""
        unknown = sorted(set(map(str, np.asarray(words))) - set(self.rate))
        if unknown:
            raise ValueError(f"No prior for words {unknown}")
        return np.array([self.rate[str(w)] for w in np.asarray(words)])


@dataclass(frozen=True)
class TfidfParams:
    """Settings of the TF-IDF baseline: model type, C and n-gram ranges."""

    model: str = "logreg"  # "logreg" | "linear_svm"
    C: float = 1.0
    char_ngrams: tuple[int, int] = (2, 5)
    word_ngrams: tuple[int, int] = (1, 2)
    random_state: int = 42


@dataclass
class TfidfWordClassifier:
    """Per-word TF-IDF (word + char n-grams) with a linear classifier (Assignment 1 baseline)."""

    params: TfidfParams = field(default_factory=TfidfParams)
    heads: dict[str, object] = field(default_factory=dict)

    def _make(self) -> Pipeline:
        p = self.params
        vec = FeatureUnion(
            [
                (
                    "word",
                    TfidfVectorizer(ngram_range=p.word_ngrams, sublinear_tf=True, lowercase=True),
                ),
                (
                    "char",
                    TfidfVectorizer(
                        analyzer="char_wb",
                        ngram_range=p.char_ngrams,
                        sublinear_tf=True,
                        lowercase=True,
                    ),
                ),
            ]
        )
        if p.model == "logreg":
            clf = LogisticRegression(
                C=p.C, class_weight="balanced", max_iter=2000, random_state=p.random_state
            )
        elif p.model == "linear_svm":
            clf = LinearSVC(C=p.C, class_weight="balanced", random_state=p.random_state)
        else:
            raise ValueError(f"Unknown model {p.model!r}")
        return Pipeline([("tfidf", vec), ("clf", clf)])

    def fit(self, features: np.ndarray, words: ArrayLike, labels: ArrayLike) -> TfidfWordClassifier:
        """Fit one TF-IDF + linear model per word (constant if one class)."""
        w, y = np.asarray(words), np.asarray(labels)
        self.heads = {}
        for word in np.unique(w):
            keep = w == word
            if len(np.unique(y[keep])) == 1:
                self.heads[str(word)] = float(y[keep][0])
            else:
                self.heads[str(word)] = self._make().fit(features[keep], y[keep])
        return self

    def predict_scores(self, features: np.ndarray, words: ArrayLike) -> np.ndarray:
        """Score each row with its word's TF-IDF model."""
        w = np.asarray(words)
        unknown = sorted(set(map(str, w)) - set(self.heads))
        if unknown:
            raise ValueError(f"No trained head for words {unknown}")
        scores = np.zeros(len(w))
        for word in np.unique(w):
            keep = w == word
            head = self.heads[str(word)]
            if isinstance(head, float):
                scores[keep] = head
            else:
                assert isinstance(head, Pipeline)
                if hasattr(head, "predict_proba"):
                    scores[keep] = head.predict_proba(features[keep])[:, 1]
                else:
                    scores[keep] = 1 / (1 + np.exp(-head.decision_function(features[keep])))
        return scores
