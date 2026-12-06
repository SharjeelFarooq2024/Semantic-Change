"""Subtask 2 pipeline: features -> per-word SVM -> nested grouped CV."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from semchange.config import Subtask2Config
from semchange.data.load import load_training
from semchange.eval.protocols import NestedResult, nested_cv
from semchange.features.encoder import load_encoder
from semchange.features.extract import extract_layer_means
from semchange.features.pooling import CONTEXT, TARGET, PoolingSpec, build_features
from semchange.models.calibration import CalibrationParams
from semchange.models.frozen_svm import SVMParams, WordSVM
from semchange.paths import resolve_data_dir
from semchange.runs import new_run


def pooling_spec(cfg: Subtask2Config) -> PoolingSpec:
    """Translate the pooling config into a `PoolingSpec`."""
    p = cfg.pooling
    return PoolingSpec(
        view=TARGET if p.view == "target" else CONTEXT, upper=p.upper, middle=p.middle
    )


def build_dev_features(cfg: Subtask2Config, frame: pd.DataFrame) -> np.ndarray:
    """Encode the dev usages (cached) and pool them into classifier features."""
    encoder = load_encoder(cfg.device)
    layer_means = extract_layer_means(
        frame,
        encoder,
        radius=cfg.pooling.radius,
        max_length=cfg.pooling.max_length,
        batch_size=cfg.batch_size,
    )
    return build_features(layer_means, pooling_spec(cfg))


def run_cv(cfg: Subtask2Config, frame: pd.DataFrame, features: np.ndarray) -> list[NestedResult]:
    """Run the nested grouped CV once per configured seed."""
    svm = SVMParams(**cfg.svm.model_dump())
    calib = CalibrationParams(**cfg.calibration.model_dump())
    return [
        nested_cv(
            frame,
            features,
            lambda: WordSVM(svm),
            seed=seed,
            outer_splits=cfg.cv.outer_splits,
            inner_splits=cfg.cv.inner_splits,
            params=calib,
        )
        for seed in cfg.cv.seeds
    ]


def write_run(
    cfg: Subtask2Config, frame: pd.DataFrame, results: list[NestedResult], root: Path | None = None
) -> Path:
    """Write metrics and predictions of a Subtask 2 run to a new run folder."""
    folder = new_run(cfg.name, cfg, root)
    scores = [float(r.report["official_f1"]) for r in results]  # type: ignore[arg-type]
    summary = {
        "task": "subtask2",
        "scope": "Grouped development cross-validation; not a hidden-test score",
        "official_f1_by_seed": dict(zip(map(str, cfg.cv.seeds), scores, strict=True)),
        "official_f1_mean": float(np.mean(scores)),
        "official_f1_sd": float(np.std(scores, ddof=1)) if len(scores) > 1 else None,
        "per_seed": {str(r.seed): r.report for r in results},
    }
    (folder / "metrics.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", "utf-8"
    )
    table = frame[["word", "sentence_id", "label"]].copy()
    for r in results:
        table[f"prediction_seed{r.seed}"] = r.prediction
        table[f"score_seed{r.seed}"] = r.score
        table[f"outer_fold_seed{r.seed}"] = r.outer_fold
    table.to_csv(folder / "predictions.csv", index=False)
    return folder


def run(cfg: Subtask2Config, root: Path | None = None) -> Path:
    """End-to-end Subtask 2 run: load data, build features, cross-validate, save."""
    frame = load_training(resolve_data_dir(cfg.data_dir))
    features = build_dev_features(cfg, frame)
    return write_run(cfg, frame, run_cv(cfg, frame, features), root)
