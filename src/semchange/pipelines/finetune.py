"""Nested grouped CV for the multi-task fine-tuned model (same protocol as the SVM reference)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from semchange.config import FinetuneConfig
from semchange.data.load import load_training
from semchange.eval.protocols import nested_cv
from semchange.models.calibration import CalibrationParams
from semchange.models.finetune import FineTuneHead, FineTuneParams
from semchange.paths import resolve_data_dir
from semchange.runs import new_run


def run(cfg: FinetuneConfig, root: Path | None = None) -> Path:
    """Run nested CV for the multi-task fine-tune and write a run folder."""
    frame = load_training(resolve_data_dir(cfg.data_dir))
    calib = CalibrationParams(**cfg.calibration.model_dump())
    results = []
    for seed in cfg.seeds:
        params = FineTuneParams(
            epochs=cfg.epochs,
            lr=cfg.lr,
            head_lr=cfg.head_lr,
            batch_size=cfg.batch_size,
            max_length=cfg.max_length,
            radius=cfg.radius,
            layers=cfg.layers,
            seed=seed,
        )
        result = nested_cv(
            frame,
            np.arange(len(frame)),
            lambda p=params: FineTuneHead(frame, p, cfg.device),  # type: ignore[misc]
            seed=seed,
            outer_splits=cfg.cv.outer_splits,
            inner_splits=cfg.cv.inner_splits,
            params=calib,
        )
        print(f"seed {seed}: official F1 {result.report['official_f1']:.4f}", flush=True)
        results.append((seed, result))
    scores = [float(r.report["official_f1"]) for _, r in results]  # type: ignore[arg-type]
    folder = new_run(cfg.name, cfg, root)
    summary = {
        "task": "finetune",
        "scope": "Grouped development cross-validation (same protocol as the SVM reference); not a hidden-test score",
        "official_f1_by_seed": {str(s): v for (s, _), v in zip(results, scores, strict=True)},
        "official_f1_mean": float(np.mean(scores)),
        "official_f1_sd": float(np.std(scores, ddof=1)) if len(scores) > 1 else None,
        "per_seed": {str(s): r.report for s, r in results},
    }
    (folder / "metrics.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", "utf-8"
    )
    table = frame[["word", "sentence_id", "label"]].copy()
    for s, r in results:
        table[f"prediction_seed{s}"], table[f"score_seed{s}"] = r.prediction, r.score
        table[f"outer_fold_seed{s}"] = r.outer_fold
    table.to_csv(folder / "predictions.csv", index=False)
    return folder
