"""End-to-end parity with the original project's reference numbers.

Needs the pinned encoder (downloaded on first use), hence the ``network`` and ``slow`` markers:
    uv run pytest -m "slow or network" tests/parity/test_reference_reproduction.py
"""

import numpy as np
import pandas as pd
import pytest

from semchange.config import load_config
from semchange.data.load import load_training
from semchange.pipelines import reproduce
from semchange.pipelines.subtask1 import run_subtask1
from semchange.pipelines.subtask2 import build_dev_features, run_cv

pytestmark = [pytest.mark.slow, pytest.mark.network]


@pytest.fixture(scope="module")
def setup():
    """Config, dev frame and cached/extracted features shared by the parity tests."""
    cfg = load_config("configs/frozen_svm.yaml")
    frame = load_training(cfg.data_dir)
    return cfg, frame, build_dev_features(cfg, frame)


def test_subtask2_reproduces_reference_predictions_exactly(setup):
    """Subtask2 reproduces reference predictions exactly."""
    cfg, frame, features = setup
    (result,) = run_cv(cfg, frame, features)
    table = frame[["word", "sentence_id", "label"]].assign(prediction_seed42=result.prediction)
    report = reproduce.compare_subtask2(table)
    assert report["label_disagreements"] == 0
    assert report["official_f1"] == pytest.approx(0.7632764947919356, abs=1e-9)


def test_subtask1_reproduces_reference_clusters_and_scores(setup):
    """Subtask1 reproduces reference clusters and scores."""
    cfg, _, features = setup
    table, scores = run_subtask1(features, str(cfg.data_dir))
    legacy = pd.read_csv("reference/legacy/subtask1/SV_cluster_assignments.csv")
    assert np.array_equal(table["cluster"].to_numpy(), legacy["cluster"].to_numpy())
    assert scores["bcubed_f1"] == pytest.approx(0.6694384712011272, abs=1e-9)
    assert scores["spearman_1b"] == pytest.approx(0.42287637187948574, abs=1e-9)
