"""Tests for clustering."""

import numpy as np
import pandas as pd
import pytest

from semchange.models.clustering import ClusterParams, cluster_one, discover_senses


def _blobs(n=30, d=8, seed=0):
    rng = np.random.RandomState(seed)
    a = rng.randn(n, d) * 0.05 + np.eye(d)[0]
    b = rng.randn(n, d) * 0.05 + np.eye(d)[1]
    return np.vstack([a, b])


def test_two_clean_blobs_give_two_clusters_without_gold_k():
    """Two clean blobs give two clusters without gold k."""
    labels, decision = cluster_one(_blobs())
    assert decision.clusters == 2
    assert len(set(labels[:30])) == 1 and set(labels[:30]) != set(labels[30:])


def test_unstructured_noise_collapses_to_one_cluster():
    """Unstructured noise collapses to one cluster."""
    rng = np.random.RandomState(0)
    labels, decision = cluster_one(rng.randn(40, 64), ClusterParams(minimum_silhouette=0.6))
    assert decision.clusters == 1 and (labels == 0).all()


def test_tiny_and_invalid_inputs():
    """Tiny and invalid inputs."""
    assert cluster_one(np.ones((2, 4)))[1].clusters == 1
    with pytest.raises(ValueError):
        cluster_one(np.zeros((5, 4)))


def test_discover_senses_clusters_each_word_independently():
    """Discover senses clusters each word independently."""
    feats = _blobs()
    frame = pd.DataFrame(
        {"word": ["a"] * 30 + ["b"] * 30, "sentence_id": [f"s{i:03d}" for i in range(60)]}
    )
    labels, decisions = discover_senses(frame, feats, ClusterParams())
    assert set(decisions) == {"a", "b"} and (labels >= 0).all()
