"""Tests for the pre-defined error attributes, Holm columns, Subtask 1 baselines and live flags."""

import numpy as np
import pandas as pd
import pytest

from semchange.eval.protocols import NestedResult
from semchange.models.calibration import Calibration
from semchange.pipelines import analyze, subtask1
from semchange.pipelines.compare import add_holm
from semchange.ui.live import training_match


def _frame():
    texts = [
        "en katt sover hvad",
        "en hund äter",
        "ett hus folkhög:ko brinner nu här",
        "en bil kör",
        "katten jagar",
        "musen springer",
        "hunden skäller",
        "katten sover",
    ]
    return pd.DataFrame(
        {
            "word": ["a"] * 4 + ["b"] * 4,
            "sentence_id": [f"s{i}" for i in range(8)],
            "period_label": ["1880-1883", "2010-2011"] * 4,
            "text": texts,
            "start": [3, 3, 4, 3, 0, 0, 0, 0],
            "end": [7, 7, 7, 6, 6, 5, 6, 6],
            "label": [1, 0, 0, 0, 1, 1, 1, 0],
        }
    )


SENSES = [(1, 2), (2,), (3,), (2,), (5,), (5, 6), (5,), (6,)]


def test_ocr_noise_counts_garbled_tokens_not_numbers():
    """Letter-digit/symbol mixtures count as noise; plain years and ranges do not."""
    assert analyze.ocr_noise_rate("folkhög:ko b1l text") == pytest.approx(2 / 3)
    assert analyze.ocr_noise_rate("född 1994-1998 i Lund") == 0.0


def test_target_senses_recovers_the_projected_sense():
    """The sense whose presence reproduces every binary label is found per word."""
    assert analyze.target_senses(_frame(), SENSES) == {"a": 1, "b": 5}


def test_target_senses_rejects_ambiguous_projection():
    """If no single sense reproduces the labels the projection is refused."""
    bad = [(9,)] * 8
    with pytest.raises(ValueError, match="No single sense"):
        analyze.target_senses(_frame(), bad)


def test_attributes_effects_and_primary_categories():
    """Attributes are derived from metadata; every error gets exactly one primary category."""
    f = _frame()
    pred = np.array([0, 0, 1, 0, 1, 0, 1, 1])
    table = analyze.error_table(
        f,
        pred,
        np.linspace(0.1, 0.9, 8),
        pd.DataFrame({"word": ["a", "b"], "definition": ["katt", "katt"]}),
        threshold=np.full(8, 0.45),
    )
    table = analyze.add_attributes(table, f, SENSES)
    assert table["mixed_target"].tolist()[:2] == [True, False]
    assert table["historical"].sum() == 4 and table["old_spelling"].iloc[0]
    effects = analyze.attribute_effects(table)
    assert {"risk_ratio", "within_word_gap", "holm_p"} <= set(effects.columns)
    primary = analyze.primary_categories(table)
    assert primary["total"].sum() == table["error"].sum()


def test_margin_uses_the_row_threshold():
    """Confidence is the distance to the row's own threshold, not to 0.5."""
    f = _frame()
    pred = np.array([0, 1, 0, 0, 1, 1, 1, 1])
    score = np.array([0.4, 0.46, 0.1, 0.1, 0.9, 0.9, 0.9, 0.9])
    table = analyze.error_table(
        f,
        pred,
        score,
        pd.DataFrame({"word": ["a", "b"], "definition": ["x", "y"]}),
        threshold=np.array([0.45, 0.45, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]),
    )
    top = analyze.margin_examples(table, "false_negative", 1)
    assert top["score"].iloc[0] == pytest.approx(0.4)
    assert "threshold" in top


def test_row_thresholds_follow_fold_and_word():
    """Each row gets the threshold its outer fold calibrated for its word."""
    cals = [Calibration(0.5, {"a": 0.4}, 0.5), Calibration(0.6, {"b": 0.7}, 0.5)]
    result = NestedResult(42, np.zeros(3), np.zeros(3), np.array([0, 1, 1]), np.arange(3), cals)
    assert analyze.row_thresholds(result, ["a", "b", "a"]).tolist() == [0.4, 0.7, 0.6]


def test_holm_is_applied_within_each_group():
    """Baselines and ablations are separate Holm families."""
    t = pd.DataFrame(
        {
            "group": ["baseline", "baseline", "ablation", "reference"],
            "sign_flip_p": [0.01, 0.04, 0.01, np.nan],
        }
    )
    out = add_holm(t)
    assert out["holm_p"].tolist()[:3] == pytest.approx([0.02, 0.04, 0.01])
    assert np.isnan(out["holm_p"].iloc[3])


def test_subtask1_baselines_one_cluster_has_zero_change():
    """One cluster per word predicts no change (rho 0) and full B-cubed recall."""
    gold = _frame()[["word", "sentence_id", "period_label"]].assign(senses=SENSES)
    gold = pd.concat([gold] * 5, ignore_index=True)  # 10 usages per word and period for 1b
    gold["sentence_id"] = [f"s{i}" for i in range(len(gold))]
    table = subtask1.baselines(gold, np.tile([0, 1, 0, 1, 0, 0, 1, 1], 5), n_random=3)
    by = table.set_index("system")
    # Multi-sense gold keeps one-cluster recall below 1, but it is the highest-recall system.
    assert by.loc["one_cluster", "spearman_1b"] == 0.0
    assert by.loc["one_cluster", "bcubed_recall"] == by["bcubed_recall"].max()
    assert by.loc["singletons", "bcubed_precision"] == pytest.approx(1.0)
    assert set(table.system) == {
        "silhouette_clustering",
        "one_cluster",
        "singletons",
        "random_same_k",
    }


def test_training_match_flags_in_sample_text():
    """A (near-)copy of a dev usage is flagged; a new sentence is not."""
    f = _frame()
    hit = training_match(f, "a", "En katt sover, hvad!")
    assert hit is not None and hit["sentence_id"] == "s0" and hit["gold_label"] == 1
    assert training_match(f, "a", "helt ny mening om något annat") is None
