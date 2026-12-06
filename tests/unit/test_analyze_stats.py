"""Tests for analyze stats."""

import numpy as np
import pandas as pd

from semchange.data import stats
from semchange.pipelines import analyze


def _frame():
    return pd.DataFrame(
        {
            "word": ["a"] * 4 + ["b"] * 4,
            "sentence_id": [f"s{i}" for i in range(8)],
            "period_label": ["1900-1901"] * 8,
            "text": ["en katt sover", "en hund äter", "ett hus brinner", "en bil kör"] * 2,
            "start": [3] * 8,
            "end": [7] * 8,
            "label": [1, 0, 0, 0, 1, 1, 1, 0],
        }
    )


def test_overview_counts_and_minority():
    """Overview counts and minority."""
    out = stats.overview(_frame())
    assert out.loc["a", "positives"] == 1 and out.loc["b", "minority_count"] == 1


def test_error_table_categories_and_by_word_rates():
    """Error table categories and by word rates."""
    f = _frame()
    defs = pd.DataFrame({"word": ["a", "b"], "definition": ["katt djur", "bil fordon"]})
    pred = np.array([1, 1, 0, 0, 1, 0, 1, 0])
    t = analyze.error_table(f, pred, np.linspace(0.1, 0.9, 8), defs)
    assert t.category.value_counts().to_dict() == {
        "true_negative": 3,
        "true_positive": 3,
        "false_positive": 1,
        "false_negative": 1,
    }
    by = analyze.errors_by_word(t)
    assert by.loc["a", "error_rate"] == 0.25 and by.loc["b", "error_rate"] == 0.25
    assert len(analyze.margin_examples(t, "false_positive", 1)) == 1


def test_duplicate_summary_counts_near_duplicates():
    """Duplicate summary counts near duplicates."""
    s = stats.duplicate_summary(_frame())
    assert s["usages"] == 8 and s["largest_group"] >= 2
