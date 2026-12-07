"""Definition-retrieval baselines (the Assignment 2 proposed system), as calibrated heads.

The definition of a word is the query and its usages are the documents. Three scorers:

* ``BM25DefinitionHead``: Okapi BM25 (k1 = 1.5, b = 0.75, as in Assignment 2); document
  frequencies and length statistics are fitted on the *training* usages of each word only.
* ``DenseDefinitionHead``: cosine similarity between frozen XLM-R definition and usage vectors
  (pre-computed, label-free; Assignment 2 used multilingual E5 here, which is not bundled).
* ``RRFDefinitionHead``: reciprocal rank fusion (k = 60) of the two rankings.

None of the scorers uses labels. Raw retrieval scores are not comparable across words, so each
head maps a score to its percentile rank among the word's training usages; the nested-CV
threshold calibration then turns that rank into a decision, which plays the role of the
"train-tuned cut-off" of Assignment 2.

Feature layout (object array, one row per usage): column 0 = usage text, column 1 = cosine of
the usage vector with its word's definition vector.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike

TOKEN = re.compile(r"\w+", re.UNICODE)
RRF_K = 60


def tokenize(text: str) -> list[str]:
    """Lower-cased word tokens (Swedish letters and digits kept)."""
    return TOKEN.findall(str(text).lower())


@dataclass
class BM25:
    """Okapi BM25 over one collection of tokenised documents."""

    k1: float = 1.5
    b: float = 0.75
    doc_freq: Counter = field(default_factory=Counter)
    n_docs: int = 0
    avg_len: float = 1.0

    def fit(self, docs: list[list[str]]) -> BM25:
        """Collect document frequencies and the average length of the collection."""
        self.doc_freq = Counter(term for doc in docs for term in set(doc))
        self.n_docs = len(docs)
        self.avg_len = max(1e-9, float(np.mean([len(d) for d in docs]))) if docs else 1.0
        return self

    def idf(self, term: str) -> float:
        """Non-negative BM25 inverse document frequency."""
        n = self.doc_freq.get(term, 0)
        return math.log(1 + (self.n_docs - n + 0.5) / (n + 0.5))

    def score(self, query: list[str], doc: list[str]) -> float:
        """BM25 score of one document for one query."""
        tf = Counter(doc)
        norm = self.k1 * (1 - self.b + self.b * len(doc) / self.avg_len)
        return float(
            sum(self.idf(t) * tf[t] * (self.k1 + 1) / (tf[t] + norm) for t in set(query) if tf[t])
        )


def _percentile(reference: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Share of reference scores strictly below each value, plus half of the ties (in [0, 1])."""
    ref = np.sort(np.asarray(reference, dtype=float))
    below = np.searchsorted(ref, values, side="left")
    upto = np.searchsorted(ref, values, side="right")
    return (below + 0.5 * (upto - below)) / max(1, len(ref))


def _ranks(reference: np.ndarray, values: np.ndarray) -> np.ndarray:
    """1-based rank each value would get among the reference scores (1 = best)."""
    ref = np.sort(np.asarray(reference, dtype=float))
    return 1 + (len(ref) - np.searchsorted(ref, values, side="right"))


class _PerWordRankHead:
    """Shared plumbing: per-word raw scores -> percentile among that word's training scores."""

    def __init__(self) -> None:
        """Start without training scores (call `fit` first)."""
        self.train_scores: dict[str, np.ndarray] = {}

    def raw(self, features: np.ndarray, word: str) -> np.ndarray:  # pragma: no cover - abstract
        """Raw retrieval score of each row for ``word`` (implemented by subclasses)."""
        raise NotImplementedError

    def _prepare(self, features: np.ndarray, word: str) -> None:
        """Hook for fitting per-word statistics on training rows (default: nothing)."""

    def fit(self, features: np.ndarray, words: ArrayLike, labels: ArrayLike) -> _PerWordRankHead:
        """Fit per-word statistics and remember the training score distribution (labels unused)."""
        w = np.asarray(words)
        self.train_scores = {}
        for word in np.unique(w):
            part = features[w == word]
            self._prepare(part, str(word))
            self.train_scores[str(word)] = self.raw(part, str(word))
        return self

    def predict_scores(self, features: np.ndarray, words: ArrayLike) -> np.ndarray:
        """Percentile of each row's raw score among its word's training scores."""
        w = np.asarray(words)
        unknown = sorted(set(map(str, w)) - set(self.train_scores))
        if unknown:
            raise ValueError(f"No training usages for words {unknown}")
        out = np.zeros(len(w))
        for word in np.unique(w):
            keep = w == word
            out[keep] = _percentile(
                self.train_scores[str(word)], self.raw(features[keep], str(word))
            )
        return out


class BM25DefinitionHead(_PerWordRankHead):
    """BM25 of the word's definition against each usage; statistics from training usages only."""

    def __init__(self, definitions: dict[str, str], k1: float = 1.5, b: float = 0.75) -> None:
        """Store the definition text of every word and the BM25 parameters."""
        super().__init__()
        self.queries = {str(k): tokenize(v) for k, v in definitions.items()}
        self.k1, self.b = k1, b
        self.index: dict[str, BM25] = {}

    def _prepare(self, features: np.ndarray, word: str) -> None:
        self.index[word] = BM25(self.k1, self.b).fit([tokenize(t) for t in features[:, 0]])

    def raw(self, features: np.ndarray, word: str) -> np.ndarray:
        """BM25 score of each usage text for the word's definition."""
        model, query = self.index[word], self.queries[word]
        return np.array([model.score(query, tokenize(t)) for t in features[:, 0]])


class DenseDefinitionHead(_PerWordRankHead):
    """Cosine similarity between frozen definition and usage vectors (feature column 1)."""

    def raw(self, features: np.ndarray, word: str) -> np.ndarray:
        """The pre-computed cosine similarity of each usage with its definition."""
        return features[:, 1].astype(float)


class RRFDefinitionHead(_PerWordRankHead):
    """Reciprocal rank fusion of BM25 and dense ranks among the word's training usages."""

    def __init__(self, definitions: dict[str, str], k: int = RRF_K) -> None:
        """Combine a BM25 and a dense head with RRF smoothing constant ``k``."""
        super().__init__()
        self.k = k
        self.bm25 = BM25DefinitionHead(definitions)
        self.dense = DenseDefinitionHead()
        self.parts: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def _prepare(self, features: np.ndarray, word: str) -> None:
        self.bm25._prepare(features, word)
        self.parts[word] = (self.bm25.raw(features, word), self.dense.raw(features, word))

    def raw(self, features: np.ndarray, word: str) -> np.ndarray:
        """RRF score: sum over both systems of 1 / (k + rank among training usages)."""
        ref_bm25, ref_dense = self.parts[word]
        bm25 = _ranks(ref_bm25, self.bm25.raw(features, word))
        dense = _ranks(ref_dense, self.dense.raw(features, word))
        return 1.0 / (self.k + bm25) + 1.0 / (self.k + dense)


def retrieval_features(texts: ArrayLike, cosine: ArrayLike) -> np.ndarray:
    """Object array with the usage text (column 0) and definition cosine (column 1)."""
    texts, cosine = np.asarray(texts, dtype=object), np.asarray(cosine, dtype=float)
    if len(texts) != len(cosine):
        raise ValueError("texts and cosine must have the same length")
    out = np.empty((len(texts), 2), dtype=object)
    out[:, 0], out[:, 1] = texts, cosine
    return out
