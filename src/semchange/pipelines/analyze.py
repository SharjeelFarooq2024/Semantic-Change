"""Error-analysis tables (pure functions over a frame and a prediction vector).

The error attributes are defined from metadata and text *before* any example is inspected
(``ATTRIBUTES``); each comes with a hypothesis about why it could cause errors. Effects are
reported both pooled (risk ratio, Fisher exact test, Holm-corrected) and *within words*, because
word, era and class balance are confounded in this data set.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy.stats import fisher_exact

from semchange.data import stats
from semchange.data.groups import near_duplicate_groups
from semchange.eval.protocols import NestedResult
from semchange.eval.stats import holm_correction

ERRORS = ("false_positive", "false_negative")

# name -> (description, hypothesis). Defined before looking at any example.
ATTRIBUTES: dict[str, tuple[str, str]] = {
    "minority": (
        "Minority label within its word",
        "rare classes have few training examples, so they are missed more often",
    ),
    "multi_sense": (
        "Several gold senses",
        "usages annotated with more than one sense are ambiguous",
    ),
    "mixed_target": (
        "Target sense plus another sense",
        "a positive that also expresses another sense looks partly negative",
    ),
    "historical": (
        "Historical period (before 1950)",
        "older language, register and senses are under-represented in the encoder",
    ),
    "old_spelling": (
        "Pre-1906 spelling cues",
        "pre-reform orthography (hv-, -fv, -dt) fragments the sub-words",
    ),
    "ocr_noise": (
        "OCR-garbled tokens (>= 3%)",
        "digitisation errors corrupt the context",
    ),
    "inflected": (
        "Inflected target form",
        "the surface form differs from the lemma",
    ),
    "near_duplicate": (
        "Has a near-duplicate context",
        "repeated texts behave differently",
    ),
}

# Fixed priority order used to give every error one primary category.
PRIMARY_ORDER: tuple[tuple[str | None, str], ...] = (
    ("mixed_target", "mixed-sense usage (annotation ambiguity)"),
    ("ocr_noise", "OCR-noisy text"),
    ("minority", "minority-label miss"),
    (None, "neighbouring-sense confusion / other"),
)

_OLD_SPELLING = re.compile(r"\b(?:hv|qv)|fv\b|öfver|\b\w+dt\b", re.IGNORECASE)
# A token that mixes letters with digits or stray symbols ("folkhög:ko", "vilkl<ld").
# Pure numbers and dates ("1994-1998") do not count.
_NOISY_TOKEN = re.compile(r"^(?=.*[A-Za-zÅÄÖåäö])(?=.*[0-9<>|\\/{}\[\]@#$%^*_=+~:])\S+$")


def ocr_noise_rate(text: str) -> float:
    """Share of whitespace tokens that mix letters with digits or stray symbols."""
    tokens = [t.strip(".,;!?()\"'„“”»«") for t in str(text).split()]
    tokens = [t for t in tokens if t]
    return sum(bool(_NOISY_TOKEN.match(t)) for t in tokens) / max(1, len(tokens))


def row_thresholds(result: NestedResult, words: ArrayLike) -> np.ndarray:
    """The calibrated threshold each out-of-fold prediction was actually made with."""
    words = np.asarray(words)
    if not result.calibrations:
        return np.full(len(words), 0.5)
    return np.array(
        [
            result.calibrations[int(fold)].per_word.get(
                str(word), result.calibrations[int(fold)].global_threshold
            )
            for fold, word in zip(result.outer_fold, words, strict=True)
        ]
    )


def error_table(
    frame: pd.DataFrame,
    prediction: np.ndarray,
    score: np.ndarray,
    definitions: pd.DataFrame,
    threshold: np.ndarray | None = None,
) -> pd.DataFrame:
    """One row per usage with the error category and the descriptive features used to slice it.

    ``threshold`` is the per-row decision threshold (see `row_thresholds`); without it the
    margin is measured from 0.5, which is wrong for calibrated systems.
    """
    table = frame[["word", "sentence_id", "period_label", "text", "label"]].copy()
    table["prediction"] = prediction
    table["score"] = score
    table["threshold"] = 0.5 if threshold is None else np.asarray(threshold, dtype=float)
    table["margin"] = table["score"] - table["threshold"]
    table["category"] = np.select(
        [
            (table.label == 1) & (table.prediction == 1),
            (table.label == 0) & (table.prediction == 0),
            (table.label == 0) & (table.prediction == 1),
        ],
        ["true_positive", "true_negative", "false_positive"],
        default="false_negative",
    )
    table["error"] = table["category"].isin(ERRORS)
    table["chars"] = frame["text"].str.len()
    table["definition_overlap"] = stats.definition_overlap(frame, definitions)
    table["has_definition_overlap"] = table["definition_overlap"] > 0
    table["minority"] = table.groupby("word")["label"].transform(
        lambda y: (y == (0 if y.mean() > 0.5 else 1)).astype(int)
    )
    return table


def target_senses(frame: pd.DataFrame, senses: Sequence[Sequence[int]]) -> dict[str, int]:
    """Recover, per word, the Subtask 1 sense id whose presence reproduces the binary label.

    Raises if no sense reproduces every label of a word (the projection would be ambiguous).
    """
    out: dict[str, int] = {}
    frame = frame.copy()
    frame["_senses"] = pd.Series([tuple(s) for s in senses], index=frame.index, dtype=object)
    for word, part in frame.groupby("word"):
        candidates = sorted({s for ss in part["_senses"] for s in ss})
        for sense in candidates:
            pairs = zip(part["_senses"], part["label"], strict=True)
            if all((sense in ss) == bool(y) for ss, y in pairs):
                out[str(word)] = int(sense)
                break
        else:
            raise ValueError(f"No single sense reproduces the binary labels of {word!r}")
    return out


def add_attributes(
    table: pd.DataFrame, frame: pd.DataFrame, senses: Sequence[Sequence[int]]
) -> pd.DataFrame:
    """Add the pre-defined boolean attributes of ``ATTRIBUTES`` to an error table."""
    out = table.copy()
    sense_list = [tuple(s) for s in senses]
    target = target_senses(frame, sense_list)
    out["senses"] = sense_list
    out["target_sense"] = out["word"].map(target)
    out["multi_sense"] = [len(s) > 1 for s in sense_list]
    out["mixed_target"] = [
        len(s) > 1 and t in s for s, t in zip(sense_list, out["target_sense"], strict=True)
    ]
    out["minority"] = out["minority"].astype(bool)
    first_year = out["period_label"].astype(str).str.extract(r"(\d{4})", expand=False).astype(float)
    out["historical"] = first_year < 1950
    window = frame["text"].astype(str)
    out["old_spelling"] = window.str.contains(_OLD_SPELLING).to_numpy()
    out["ocr_noise"] = (window.map(ocr_noise_rate) >= 0.03).to_numpy()
    spans = zip(frame["text"], frame["start"], frame["end"], strict=True)
    surface = [t[s:e].lower() for t, s, e in spans]
    out["inflected"] = [
        form != str(w).lower() for form, w in zip(surface, out["word"], strict=True)
    ]
    groups = pd.Series(near_duplicate_groups(frame["text"].tolist()))
    out["near_duplicate"] = groups.map(groups.value_counts()).gt(1).to_numpy()
    return out


def attribute_effects(
    table: pd.DataFrame, attributes: Sequence[str] = tuple(ATTRIBUTES), min_per_side: int = 5
) -> pd.DataFrame:
    """Error rate with vs without each attribute: risk ratio, Fisher p (Holm), within-word gap.

    The within-word gap averages, over words with at least ``min_per_side`` usages on each
    side, the difference in error rate; it removes differences that only reflect which words
    carry the attribute.
    """
    rows = []
    for name in attributes:
        has = table[name].astype(bool)
        a, b = table[has], table[~has]
        if a.empty:
            continue
        _, p = fisher_exact(
            [[a.error.sum(), len(a) - a.error.sum()], [b.error.sum(), len(b) - b.error.sum()]]
        )
        gaps = [
            part[part[name].astype(bool)].error.mean() - part[~part[name].astype(bool)].error.mean()
            for _, part in table.groupby("word")
            if part[name].astype(bool).sum() >= min_per_side
            and (~part[name].astype(bool)).sum() >= min_per_side
        ]
        rate_b = b.error.mean() if len(b) else np.nan
        rows.append(
            {
                "attribute": name,
                "description": ATTRIBUTES.get(name, (name, ""))[0],
                "hypothesis": ATTRIBUTES.get(name, ("", ""))[1],
                "usages": len(a),
                "errors": int(a.error.sum()),
                "error_rate": float(a.error.mean()),
                "error_rate_rest": float(rate_b),
                "risk_ratio": float(a.error.mean() / rate_b) if rate_b else np.nan,
                "fisher_p": float(p),
                "within_word_gap": float(np.mean(gaps)) if gaps else np.nan,
                "words_compared": len(gaps),
            }
        )
    effects = pd.DataFrame(rows)
    effects["holm_p"] = holm_correction(effects["fisher_p"].tolist())
    return effects.sort_values("risk_ratio", ascending=False).reset_index(drop=True)


def primary_categories(table: pd.DataFrame) -> pd.DataFrame:
    """Assign every error one category by the fixed priority order ``PRIMARY_ORDER``."""
    errors = table[table.error].copy()
    labels = []
    for _, row in errors.iterrows():
        for attribute, label in PRIMARY_ORDER:
            if attribute is None or bool(row[attribute]):
                labels.append(label)
                break
    errors["primary_category"] = labels
    counts = (
        errors.groupby(["primary_category", "category"])
        .size()
        .unstack(fill_value=0)
        .reindex([label for _, label in PRIMARY_ORDER], fill_value=0)
    )
    for col in ERRORS:
        if col not in counts:
            counts[col] = 0
    counts = counts[list(ERRORS)]
    counts["total"] = counts.sum(axis=1)
    counts["share"] = counts["total"] / max(1, counts["total"].sum())
    return counts


def false_positive_senses(table: pd.DataFrame) -> pd.DataFrame:
    """Per word: how concentrated false positives are on one non-target gold sense."""
    rows = []
    for word, part in table[table.category == "false_positive"].groupby("word"):
        other = Counter(
            tuple(s for s in senses if s != target)
            for senses, target in zip(part["senses"], part["target_sense"], strict=True)
        )
        top, count = other.most_common(1)[0]
        rows.append(
            {
                "word": word,
                "false_positives": len(part),
                "top_other_senses": "+".join(map(str, top)),
                "top_share": count / len(part),
            }
        )
    return pd.DataFrame(rows).sort_values("top_share", ascending=False).reset_index(drop=True)


def error_rate_by_margin(
    table: pd.DataFrame, edges: Sequence[float] = (0.0, 0.05, 0.1, 0.2, 0.3, 1.0)
) -> pd.DataFrame:
    """Error rate by distance between score and the row's own threshold."""
    key = pd.cut(table["margin"].abs(), list(edges), include_lowest=True)
    return (
        table["error"]
        .groupby(key, observed=True)
        .agg(error_rate="mean", usages="size")
        .reset_index()
    )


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
    wrong = table["category"].isin(ERRORS)
    return wrong.groupby(key, observed=True).agg(error_rate="mean", usages="size").reset_index()


def margin_examples(table: pd.DataFrame, category: str, n: int = 5) -> pd.DataFrame:
    """The most confidently wrong usages of a category, by distance from their own threshold."""
    sub = table[table.category == category].copy()
    sub["confidence"] = sub["margin"].abs()
    return sub.sort_values("confidence", ascending=False).head(n)[
        ["word", "period_label", "score", "threshold", "text"]
    ]
