"""Dataset statistics used by the EDA notebooks (pure functions, no plotting)."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from semchange.data.groups import near_duplicate_groups


def overview(frame: pd.DataFrame) -> pd.DataFrame:
    """Per-word usage count, positives, positive rate and number of observed periods."""
    g = frame.groupby("word")
    out = pd.DataFrame(
        {
            "usages": g.size(),
            "positives": g["label"].sum(),
            "positive_rate": g["label"].mean(),
            "periods": g["period_label"].nunique(),
        }
    )
    out["minority_count"] = np.minimum(out["positives"], out["usages"] - out["positives"])
    return out.sort_values("positive_rate")


def text_length(frame: pd.DataFrame) -> pd.DataFrame:
    """Character and whitespace-token lengths of each usage, plus the target length."""
    return pd.DataFrame(
        {
            "word": frame["word"],
            "label": frame["label"],
            "chars": frame["text"].str.len(),
            "tokens": frame["text"].map(lambda t: len(t.split())),
            "target_chars": frame["end"] - frame["start"],
        }
    )


def target_position(frame: pd.DataFrame) -> pd.Series:
    """Relative position (0 = start, 1 = end) of the target inside its sentence."""
    return (frame["start"] / frame["text"].str.len()).rename("relative_position")


def duplicate_summary(frame: pd.DataFrame) -> dict[str, float]:
    """Count near-duplicate groups and how many usages sit in multi-member groups."""
    groups = near_duplicate_groups(frame["text"].tolist())
    sizes = pd.Series(groups).value_counts()
    return {
        "usages": len(frame),
        "near_duplicate_groups": len(sizes),
        "usages_in_multi_member_groups": int(sizes[sizes > 1].sum()),
        "largest_group": int(sizes.max()),
    }


def period_label_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Positive rate and count per (word, period)."""
    return (
        frame.groupby(["word", "period_label"])["label"]
        .agg(usages="size", positive_rate="mean")
        .reset_index()
    )


def _content_tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"\w+", text.lower()) if len(t) > 3}


def definition_overlap(frame: pd.DataFrame, definitions: pd.DataFrame) -> pd.Series:
    """Jaccard overlap between a usage's content tokens and its word's definition."""
    defs = {
        w: _content_tokens(d)
        for w, d in zip(definitions["word"], definitions["definition"], strict=True)
    }
    scores = []
    for word, text in zip(frame["word"], frame["text"], strict=True):
        a, b = _content_tokens(text), defs[word]
        scores.append(len(a & b) / len(a | b) if a | b else 0.0)
    return pd.Series(scores, index=frame.index, name="definition_overlap")
