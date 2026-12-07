"""Subtask 1: unsupervised sense discovery (1a) and semantic change (1b)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from semchange.data.load import load_sense_labels, load_usages
from semchange.eval import metrics
from semchange.models.clustering import ClusterParams, discover_senses


def evaluate(gold: pd.DataFrame, clusters: np.ndarray) -> dict[str, float]:
    """1a (B-cubed) and 1b (Spearman of adjacent-period JSD) against multi-sense gold."""
    pred = [(int(c),) for c in clusters]
    words = gold["word"].tolist()
    periods = gold["period_label"].tolist()
    senses = gold["senses"].tolist()
    bcubed = metrics.bcubed_f1(words, senses, pred)
    gold_counts = metrics.period_counts(words, periods, senses)
    pred_counts = metrics.period_counts(words, periods, pred)
    return {
        "bcubed_precision": bcubed["precision"],
        "bcubed_recall": bcubed["recall"],
        "bcubed_f1": bcubed["fcubed"],
        "spearman_1b": metrics.spearman_change(gold_counts, pred_counts),
    }


def load_gold(data_dir: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Usages and their multi-sense gold, in the same (usage) row order."""
    usages = load_usages(data_dir)
    gold = usages[["word", "sentence_id"]].merge(
        load_sense_labels(data_dir), on=["word", "sentence_id"], validate="one_to_one"
    )
    if not gold[["word", "sentence_id"]].equals(usages[["word", "sentence_id"]]):
        raise AssertionError("Gold rows must follow usage order")
    return usages, gold


def run_subtask1(
    features: np.ndarray, data_dir: str, params: ClusterParams | None = None
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Cluster usages without labels and score them for Subtask 1a/1b."""
    usages, gold = load_gold(data_dir)
    labels, _ = discover_senses(usages, features, params or ClusterParams())
    table = gold[["word", "sentence_id", "period_label"]].assign(cluster=labels)
    return table, evaluate(gold, labels)


def random_partition(words: np.ndarray, clusters_per_word: dict[str, int], seed: int) -> np.ndarray:
    """Assign each usage uniformly to one of its word's ``k`` clusters (no features, no gold)."""
    rng = np.random.default_rng(seed)
    return np.array([int(rng.integers(clusters_per_word[str(w)])) for w in words])


def baselines(gold: pd.DataFrame, system_clusters: np.ndarray, n_random: int = 20) -> pd.DataFrame:
    """Label-free trivial baselines for Subtask 1, next to the system itself.

    * ``one_cluster``: every usage of a word in one cluster (predicts no change, so rho = 0).
    * ``singletons``: every usage its own cluster (maximal precision; adjacent JSD is constant).
    * ``random_same_k``: random assignment to as many clusters per word as the system chose,
      averaged over ``n_random`` seeds; tells whether the clusters beat chance at that granularity.
    """
    words = gold["word"].to_numpy()
    rows: list[dict[str, object]] = [
        {"system": "silhouette_clustering", **evaluate(gold, system_clusters)},
        {"system": "one_cluster", **evaluate(gold, np.zeros(len(gold), dtype=int))},
        {"system": "singletons", **evaluate(gold, np.arange(len(gold)))},
    ]
    k = {str(w): int(n) for w, n in pd.Series(system_clusters).groupby(words).nunique().items()}
    runs = [evaluate(gold, random_partition(words, k, seed)) for seed in range(n_random)]
    rows.append(
        {
            "system": "random_same_k",
            **{key: float(np.mean([r[key] for r in runs])) for key in runs[0]},
            "bcubed_f1_sd": float(np.std([r["bcubed_f1"] for r in runs], ddof=1)),
            "spearman_1b_sd": float(np.std([r["spearman_1b"] for r in runs], ddof=1)),
        }
    )
    return pd.DataFrame(rows)
