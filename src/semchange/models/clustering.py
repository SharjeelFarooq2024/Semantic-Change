"""Label-free sense discovery: average-linkage clustering on cosine distance.

The number of clusters is chosen per word by maximum silhouette (no gold information).
Words whose best silhouette is below ``minimum_silhouette`` collapse to one cluster.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.spatial.distance import squareform
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import normalize


@dataclass(frozen=True)
class ClusterParams:
    """Linkage, maximum cluster count and silhouette floor for sense discovery."""

    linkage: str = "average"
    max_clusters: int = 40
    minimum_silhouette: float = 0.05


@dataclass
class ClusterDecision:
    """Why a word got its number of clusters, with the silhouette curve."""

    clusters: int
    silhouette: float | None = None
    curve: list[dict[str, float]] = field(default_factory=list)
    reason: str = ""


def cluster_one(
    features: np.ndarray, params: ClusterParams = ClusterParams()
) -> tuple[np.ndarray, ClusterDecision]:
    """Cluster one word's usages; k is the silhouette maximum, with no gold labels."""
    vectors = np.asarray(features)
    if vectors.ndim != 2 or not len(vectors) or not np.isfinite(vectors).all():
        raise ValueError("Supply a non-empty finite feature matrix")
    if np.any(np.linalg.norm(vectors, axis=1) == 0):
        raise ValueError("Zero vectors cannot be compared with cosine distance")
    n = len(vectors)
    if n < 3:
        return np.zeros(n, dtype=int), ClusterDecision(1, reason="fewer than three usages")
    vectors = normalize(vectors)
    distances = np.clip(1 - vectors @ vectors.T, 0, 2)
    np.fill_diagonal(distances, 0)
    tree = linkage(squareform(distances, checks=False), method=params.linkage)
    ks = list(range(2, min(params.max_clusters, n - 1) + 1))
    partitions = cut_tree(tree, n_clusters=ks)
    curve: list[dict[str, float]] = []
    best_score, labels = -1.0, np.zeros(n, dtype=int)
    for column, k in enumerate(ks):
        current = partitions[:, column]
        if not 1 < len(np.unique(current)) < n:
            continue
        score = float(silhouette_score(distances, current, metric="precomputed"))
        curve.append({"clusters": k, "silhouette": score})
        if score > best_score:
            best_score, labels = score, current.copy()
    if best_score < params.minimum_silhouette:
        labels = np.zeros(n, dtype=int)
    decision = ClusterDecision(len(np.unique(labels)), best_score, curve)
    return labels.astype(int), decision


def discover_senses(
    frame: pd.DataFrame, features: np.ndarray, params: ClusterParams = ClusterParams()
) -> tuple[np.ndarray, dict[str, ClusterDecision]]:
    """Cluster each word's usages independently; returns labels aligned with ``frame`` rows."""
    labels = np.full(len(frame), -1, dtype=int)
    decisions: dict[str, ClusterDecision] = {}
    for word, part in frame.groupby("word", sort=True):
        idx = part.index.to_numpy()
        idx = idx[np.argsort(frame.loc[idx, "sentence_id"].to_numpy(), kind="stable")]
        labels[idx], decisions[str(word)] = cluster_one(features[idx], params)
    if (labels < 0).any():
        raise AssertionError("Incomplete sense assignments")
    return labels, decisions
