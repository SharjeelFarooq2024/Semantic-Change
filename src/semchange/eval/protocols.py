"""Evaluation protocols: nested grouped CV (reference), leave-one-lemma/period-out."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
import pandas as pd

from semchange.data.groups import near_duplicate_groups
from semchange.data.splits import inner_folds, inner_seed, outer_folds
from semchange.eval.metrics import subtask2_report
from semchange.models.calibration import (
    Calibration,
    CalibrationParams,
    apply_calibration,
    fit_calibration,
)


class ScoreHead(Protocol):
    """Protocol for heads that fit on rows and return a score per row."""

    def fit(self, features: np.ndarray, words: np.ndarray, labels: np.ndarray) -> ScoreHead:
        """Fit the head on feature rows, their words and labels; return self."""
        ...

    def predict_scores(self, features: np.ndarray, words: np.ndarray) -> np.ndarray:
        """Return one score in [0, 1] per row; higher means the defined sense."""
        ...


@dataclass
class NestedResult:
    """Out-of-fold predictions, scores, fold ids and metrics of one protocol run."""

    seed: int
    prediction: np.ndarray
    score: np.ndarray
    outer_fold: np.ndarray
    groups: np.ndarray
    calibrations: list[Calibration] = field(default_factory=list)
    report: dict[str, object] = field(default_factory=dict)


def calibrated_fit(
    make_head: Callable[[], ScoreHead],
    features: np.ndarray,
    frame: pd.DataFrame,
    groups: np.ndarray,
    *,
    inner_splits: int,
    seed: int,
    params: CalibrationParams,
) -> tuple[ScoreHead, Calibration, np.ndarray]:
    """Fit on all rows; thresholds come from inner out-of-fold scores of the same rows."""
    words, labels = frame["word"].to_numpy(), frame["label"].to_numpy()
    oof = np.full(len(frame), np.nan)
    for fold in inner_folds(frame, groups, n_splits=inner_splits, seed=seed):
        head = make_head().fit(features[fold.train], words[fold.train], labels[fold.train])
        oof[fold.test] = head.predict_scores(features[fold.test], words[fold.test])
    if not np.isfinite(oof).all():
        raise AssertionError("Incomplete inner out-of-fold scores")
    calibration = fit_calibration(words, labels, oof, params)
    return make_head().fit(features, words, labels), calibration, oof


def nested_cv(
    frame: pd.DataFrame,
    features: np.ndarray,
    make_head: Callable[[], ScoreHead],
    *,
    seed: int = 42,
    outer_splits: int = 5,
    inner_splits: int = 3,
    params: CalibrationParams | None = None,
    groups: np.ndarray | None = None,
    calibrate: bool = True,
) -> NestedResult:
    """Reference protocol: grouped outer folds, thresholds fitted on inner OOF scores only.

    With ``calibrate=False`` no inner folds are run and predictions are ``score >= 0.5``.
    """
    params = params or CalibrationParams()
    groups = near_duplicate_groups(frame["text"].tolist()) if groups is None else groups
    words = frame["word"].to_numpy()
    prediction = np.full(len(frame), -1, dtype=int)
    score = np.full(len(frame), np.nan)
    fold_ids = np.full(len(frame), -1, dtype=int)
    calibrations: list[Calibration] = []
    for fold in outer_folds(frame, groups, n_splits=outer_splits, seed=seed):
        train_frame = frame.iloc[fold.train].reset_index(drop=True)
        if calibrate:
            head, calibration, _ = calibrated_fit(
                make_head,
                features[fold.train],
                train_frame,
                groups[fold.train],
                inner_splits=inner_splits,
                seed=inner_seed(seed, fold.index),
                params=params,
            )
            calibrations.append(calibration)
        else:
            head = make_head().fit(
                features[fold.train], words[fold.train], train_frame["label"].to_numpy()
            )
        test_scores = head.predict_scores(features[fold.test], words[fold.test])
        score[fold.test] = test_scores
        if calibrate:
            prediction[fold.test] = apply_calibration(words[fold.test], test_scores, calibration)
        else:
            prediction[fold.test] = (test_scores >= 0.5).astype(int)
        fold_ids[fold.test] = fold.index
    if (prediction < 0).any():
        raise AssertionError("Incomplete outer out-of-fold predictions")
    report = subtask2_report(frame, prediction)
    return NestedResult(seed, prediction, score, fold_ids, groups, calibrations, report)


def lolo_cv(
    frame: pd.DataFrame,
    features: np.ndarray,
    make_head: Callable[[], ScoreHead],
    *,
    calibrate: bool = True,
    params: CalibrationParams | None = None,
    progress: Callable[[int, str], None] | None = None,
) -> NestedResult:
    """Leave-one-lemma-out: every word is predicted by a model that never saw it.

    Models must be word-agnostic (one shared head). With ``calibrate=True`` a single *global*
    threshold is fitted on leave-one-word-out scores of the training words (an unseen word has
    no labels to tune a local threshold on); otherwise predictions are ``score >= 0.5``.
    """
    from semchange.data.splits import leave_one_group_out

    params = params or CalibrationParams(shrinkage=1.0)
    words = frame["word"].to_numpy()
    labels = frame["label"].to_numpy()
    prediction = np.full(len(frame), -1, dtype=int)
    score = np.full(len(frame), np.nan)
    fold_ids = np.full(len(frame), -1, dtype=int)
    calibrations: list[Calibration] = []
    for fold in leave_one_group_out(frame["word"]):
        if progress:
            progress(fold.index, str(words[fold.test][0]))
        head = make_head().fit(features[fold.train], words[fold.train], labels[fold.train])
        test_scores = head.predict_scores(features[fold.test], words[fold.test])
        score[fold.test] = test_scores
        fold_ids[fold.test] = fold.index
        if calibrate:
            train_words = words[fold.train]
            oof = np.full(len(fold.train), np.nan)
            for inner in leave_one_group_out(pd.Series(train_words)):
                inner_head = make_head().fit(
                    features[fold.train][inner.train],
                    train_words[inner.train],
                    labels[fold.train][inner.train],
                )
                oof[inner.test] = inner_head.predict_scores(
                    features[fold.train][inner.test], train_words[inner.test]
                )
            calibration = fit_calibration(train_words, labels[fold.train], oof, params)
            calibrations.append(calibration)
            prediction[fold.test] = apply_calibration(words[fold.test], test_scores, calibration)
        else:
            prediction[fold.test] = (test_scores >= 0.5).astype(int)
    report = subtask2_report(frame, prediction)
    return NestedResult(0, prediction, score, fold_ids, np.arange(len(frame)), calibrations, report)
