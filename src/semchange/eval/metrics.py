"""Official-metric re-implementations (validated against the vendored official evaluator)."""

from __future__ import annotations

import itertools
import math
import re
from collections import Counter, defaultdict
from collections.abc import Hashable, Mapping, Sequence

import bcubed
import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy.spatial.distance import jensenshannon
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, f1_score

MIN_INSTANCES_PER_PERIOD = 10  # official Subtask 1b filter


# --------------------------------------------------------------------------- Subtask 2
def per_word_f1(words: ArrayLike, gold: ArrayLike, pred: ArrayLike) -> dict[str, float]:
    """Two-class macro F1 within each word (labels absent from gold and pred are ignored)."""
    w, g, p = np.asarray(words), np.asarray(gold), np.asarray(pred)
    if not (len(w) == len(g) == len(p)):
        raise ValueError("words, gold and pred must have the same length")
    return {
        str(word): float(f1_score(g[w == word], p[w == word], average="macro", zero_division=0))
        for word in np.unique(w)
    }


def official_f1(words: ArrayLike, gold: ArrayLike, pred: ArrayLike) -> float:
    """Official Subtask 2 score: macro F1 per word, then an unweighted mean over words."""
    scores = per_word_f1(words, gold, pred)
    return float(np.mean(list(scores.values())))


def subtask2_report(frame: pd.DataFrame, pred: ArrayLike) -> dict[str, object]:
    """Official score plus secondary metrics for a frame with ``word`` and ``label`` columns."""
    per_word = per_word_f1(frame["word"], frame["label"], pred)
    return {
        "official_f1": float(np.mean(list(per_word.values()))),
        "pooled_macro_f1": float(f1_score(frame["label"], pred, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(frame["label"], pred)),
        "per_word_f1": per_word,
    }


# --------------------------------------------------------------------------- Subtask 1a
Senses = Sequence[Sequence[Hashable]]  # per usage: one or more sense/cluster ids


def bcubed_f1(words: ArrayLike, gold: Senses, pred: Senses) -> dict[str, float]:
    """B-cubed precision/recall/F1 per word (multi-sense aware), macro-averaged over words."""
    w = np.asarray(words)
    rows = defaultdict(list)
    for word in np.unique(w):
        idx = np.flatnonzero(w == word)
        gold_c = {j: set(gold[int(i)]) for j, i in enumerate(idx)}
        pred_c = {j: set(pred[int(i)]) for j, i in enumerate(idx)}
        prec = float(bcubed.precision(pred_c, gold_c))
        rec = float(bcubed.recall(pred_c, gold_c))
        rows["precision"].append(prec)
        rows["recall"].append(rec)
        rows["fcubed"].append(float(bcubed.fscore(prec, rec, beta=1.0)))
    return {k: float(np.mean(v)) for k, v in rows.items()}


# --------------------------------------------------------------------------- Subtask 1b
def period_key(label: str) -> tuple[float, str]:
    """Sort key for a period label such as '1880-1883' (first four-digit year)."""
    match = re.search(r"\d{4}", label)
    return (float(match.group()), label) if match else (math.inf, label)


def period_counts(
    words: Sequence[str], periods: Sequence[str], senses: Senses
) -> dict[str, dict[str, Counter]]:
    """Fractional sense counts per word and period (a usage with k senses adds 1/k to each)."""
    counts: dict[str, dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
    for word, period, labels in zip(words, periods, senses, strict=True):
        for label in labels:
            counts[str(word)][str(period)][label] += 1.0 / len(labels)  # type: ignore[assignment]
    return counts


def adjacent_jsd(counts: Mapping[str, Mapping[str, Counter]]) -> dict[str, float]:
    """Base-2 Jensen-Shannon distance between adjacent observed periods, per word."""
    result: dict[str, float] = {}
    for word in sorted(counts):
        ordered = sorted(counts[word], key=period_key)
        for left, right in itertools.pairwise(ordered):
            a, b = counts[word][left], counts[word][right]
            labels = sorted(set(a) | set(b), key=lambda v: (str(type(v)), str(v)))
            pa = np.array([a.get(x, 0.0) for x in labels]) / sum(a.values())
            pb = np.array([b.get(x, 0.0) for x in labels]) / sum(b.values())
            result[f"{word}_{left}_{right}"] = float(jensenshannon(pa, pb, base=2.0))
    return result


def spearman_change(
    gold: Mapping[str, Mapping[str, Counter]],
    pred: Mapping[str, Mapping[str, Counter]],
    *,
    min_instances: int = MIN_INSTANCES_PER_PERIOD,
) -> float:
    """Spearman rho between gold and predicted adjacent-period JSD (official filtering)."""
    gold_jsd = adjacent_jsd(gold)
    pred_jsd = adjacent_jsd(pred)
    keys = []
    for key in gold_jsd:
        word, left, right = key.rsplit("_", 2)
        n_left, n_right = sum(gold[word][left].values()), sum(gold[word][right].values())
        if n_left >= min_instances and n_right >= min_instances:
            keys.append(key)
    if not keys:
        raise ValueError("No eligible adjacent period pairs")
    missing = [k for k in keys if k not in pred_jsd]
    if missing:
        raise ValueError(f"Predicted distribution missing for {missing[:3]}")
    rho, _ = spearmanr([gold_jsd[k] for k in keys], [pred_jsd[k] for k in keys])
    return 0.0 if np.isnan(rho) else float(rho)
