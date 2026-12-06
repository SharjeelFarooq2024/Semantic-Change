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


def run_subtask1(
    features: np.ndarray, data_dir: str, params: ClusterParams | None = None
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Cluster usages without labels and score them for Subtask 1a/1b."""
    usages = load_usages(data_dir)
    gold = usages[["word", "sentence_id"]].merge(
        load_sense_labels(data_dir), on=["word", "sentence_id"], validate="one_to_one"
    )
    if not gold[["word", "sentence_id"]].equals(usages[["word", "sentence_id"]]):
        raise AssertionError("Gold rows must follow usage order")
    labels, _ = discover_senses(usages, features, params or ClusterParams())
    table = gold[["word", "sentence_id", "period_label"]].assign(cluster=labels)
    return table, evaluate(gold, labels)
