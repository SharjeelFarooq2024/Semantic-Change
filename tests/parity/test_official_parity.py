"""Our metrics must agree with the vendored official evaluator on identical inputs."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from semchange.data.load import load_binary_labels, load_sense_labels
from semchange.eval import metrics

DATA = "data/raw/dev/SV"


@pytest.fixture()
def official(monkeypatch):
    """Import the vendored official evaluator modules."""
    import importlib

    import semchange._vendor.official as pkg

    monkeypatch.syspath_prepend(str(pkg.__path__[0]))
    importlib.invalidate_caches()
    return importlib.import_module("evaluation"), importlib.import_module("evaluation_utils")


def _write(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), "utf-8")


def test_subtask2_matches_official_on_noisy_predictions(tmp_path, official):
    """Subtask2 matches official on noisy predictions."""
    ev, _ = official
    gold = load_binary_labels(DATA)
    rng = np.random.RandomState(0)
    pred = np.where(rng.rand(len(gold)) < 0.25, 1 - gold.label, gold.label)
    _write(
        tmp_path / "pred.jsonl",
        [
            {"word": w, "sentence_id": s, "label": int(p)}
            for w, s, p in zip(gold.word, gold.sentence_id, pred, strict=True)
        ],
    )
    expected = ev.evaluate_subtask2(Path(DATA) / "subtask2.jsonl", tmp_path / "pred.jsonl")
    assert metrics.official_f1(gold.word, gold.label, pred) == pytest.approx(expected)


def test_subtask1_matches_official_on_perturbed_clusters(tmp_path, official):
    """Subtask1 matches official on perturbed clusters."""
    ev, _ = official
    gold = load_sense_labels(DATA)
    rng = np.random.RandomState(1)
    flip = rng.rand(len(gold)) < 0.3
    pred = [
        (int(rng.randint(0, 4)),) if f else senses
        for f, senses in zip(flip, gold.senses, strict=True)
    ]
    _write(
        tmp_path / "pred.jsonl",
        [
            {
                "word": r.word,
                "sentence_id": r.sentence_id,
                "period_label": r.period_label,
                "label": list(p),
            }
            for r, p in zip(gold.itertuples(), pred, strict=True)
        ],
    )
    fcubed, rho = ev.evaluate_subtask1(Path(DATA) / "subtask1.jsonl", tmp_path / "pred.jsonl")
    ours = metrics.bcubed_f1(gold.word, gold.senses, pred)
    assert ours["fcubed"] == pytest.approx(fcubed["fcubed"])
    assert ours["precision"] == pytest.approx(fcubed["precision"])
    assert ours["recall"] == pytest.approx(fcubed["recall"])
    gold_counts = metrics.period_counts(gold.word, gold.period_label, gold.senses)
    pred_counts = metrics.period_counts(gold.word, gold.period_label, pred)
    assert metrics.spearman_change(gold_counts, pred_counts) == pytest.approx(rho)


def test_legacy_reference_predictions_score_0_76328():
    """Legacy reference predictions score 0 76328."""
    ref = __import__("pandas").read_csv("reference/legacy/subtask2/oof_predictions.csv")
    assert metrics.official_f1(ref.word, ref.label, ref.prediction) == pytest.approx(
        0.7632764947919356, abs=1e-9
    )


def test_degenerate_word_does_not_crash():
    # all-negative gold with all-negative prediction: macro over one observed class
    """Degenerate word does not crash."""
    assert metrics.official_f1(["a", "a"], [0, 0], [0, 0]) == pytest.approx(1.0)


def test_adjacent_jsd_zero_for_identical_distributions():
    """Adjacent jsd zero for identical distributions."""
    counts = {"w": {"1900-1901": Counter({0: 5, 1: 5}), "1950-1951": Counter({0: 3, 1: 3})}}
    assert list(metrics.adjacent_jsd(counts).values()) == pytest.approx([0.0])
