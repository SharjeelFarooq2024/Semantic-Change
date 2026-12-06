"""Error-analysis tables (pure functions over a frame and a prediction vector)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from semchange.data import stats


def error_table(
    frame: pd.DataFrame, prediction: np.ndarray, score: np.ndarray, definitions: pd.DataFrame
) -> pd.DataFrame:
    """One row per usage with the error category and the descriptive features used to slice it."""
    table = frame[["word", "sentence_id", "period_label", "text", "label"]].copy()
    table["prediction"] = prediction
    table["score"] = score
    table["category"] = np.select(
        [
            (table.label == 1) & (table.prediction == 1),
            (table.label == 0) & (table.prediction == 0),
            (table.label == 0) & (table.prediction == 1),
        ],
        ["true_positive", "true_negative", "false_positive"],
        default="false_negative",
    )
    table["chars"] = frame["text"].str.len()
    table["definition_overlap"] = stats.definition_overlap(frame, definitions)
    table["has_definition_overlap"] = table["definition_overlap"] > 0
    table["minority"] = table.groupby("word")["label"].transform(
        lambda y: (y == (0 if y.mean() > 0.5 else 1)).astype(int)
    )
    return table


def errors_by_word(table: pd.DataFrame) -> pd.DataFrame:
    """Per-word confusion counts, error rate and recall of each class."""
    counts = table.pivot_table(
        index="word", columns="category", values="label", aggfunc="size", fill_value=0
    )
    for col in ("true_positive", "true_negative", "false_positive", "false_negative"):
        if col not in counts:
            counts[col] = 0
    counts["error_rate"] = (counts.false_positive + counts.false_negative) / counts.sum(axis=1)
    pos = counts.true_positive + counts.false_negative
    counts["positive_recall"] = counts.true_positive / pos.replace(0, np.nan)
    neg = counts.true_negative + counts.false_positive
    counts["negative_recall"] = counts.true_negative / neg.replace(0, np.nan)
    return counts.sort_values("error_rate", ascending=False)


def error_rate_by(table: pd.DataFrame, column: str, bins: int | None = None) -> pd.DataFrame:
    """Error rate and size of each slice (``bins`` quantile-bins a numeric column)."""
    key = pd.qcut(table[column], bins, duplicates="drop") if bins else table[column]
    wrong = table["category"].isin(["false_positive", "false_negative"])
    return wrong.groupby(key, observed=True).agg(error_rate="mean", usages="size").reset_index()


def margin_examples(table: pd.DataFrame, category: str, n: int = 5) -> pd.DataFrame:
    """The most confidently wrong usages of a category (false_positive / false_negative)."""
    sub = table[table.category == category].copy()
    sub["confidence"] = (sub.score - 0.5).abs()
    return sub.sort_values("confidence", ascending=False).head(n)[
        ["word", "period_label", "score", "text"]
    ]
