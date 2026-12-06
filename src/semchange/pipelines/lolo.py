"""Unseen-word generalisation: leave-one-lemma-out for word-agnostic systems."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from semchange.config import LoloConfig
from semchange.data.load import load_definitions, load_training
from semchange.eval.protocols import NestedResult, lolo_cv
from semchange.models.pair_heads import GlobalLogReg, GlobalPrior
from semchange.paths import resolve_data_dir
from semchange.runs import new_run


def _say(fold: int, word: str) -> None:
    print(f"  held-out word {fold + 1}: {word}", flush=True)


def _run_seed(
    cfg: LoloConfig, frame: pd.DataFrame, definitions: pd.DataFrame, seed: int
) -> NestedResult:
    if cfg.system == "prior":
        return lolo_cv(
            frame, np.zeros((len(frame), 1)), GlobalPrior, calibrate=cfg.calibrate, progress=_say
        )
    if cfg.system == "pair_lr":
        from semchange.features.definitions import build_pair_matrix, definition_features
        from semchange.features.encoder import load_encoder
        from semchange.features.extract import extract_layer_means
        from semchange.features.pooling import PoolingSpec, build_features

        encoder = load_encoder(cfg.device)
        usage = build_features(extract_layer_means(frame, encoder, log=False), PoolingSpec())
        features = build_pair_matrix(
            frame["word"], usage, definition_features(definitions, encoder)
        )
        return lolo_cv(
            frame,
            features,
            lambda: GlobalLogReg(c=cfg.pair_lr_c, seed=seed),
            calibrate=cfg.calibrate,
        )
    from semchange.models.cross_encoder import CrossEncoderHead, CrossEncoderParams, pair_texts

    ce = cfg.cross_encoder
    params = CrossEncoderParams(
        epochs=ce.epochs,
        lr=ce.lr,
        batch_size=ce.batch_size,
        max_length=ce.max_length,
        radius=ce.radius,
        seed=seed,
    )
    pairs = pair_texts(frame, definitions, ce.radius)
    return lolo_cv(
        frame,
        np.arange(len(frame)),
        lambda: CrossEncoderHead(pairs, params, cfg.device),
        calibrate=cfg.calibrate,
        progress=_say,
    )


def run(cfg: LoloConfig, root: Path | None = None) -> Path:
    """Run leave-one-word-out for the configured system and write a run folder."""
    data = resolve_data_dir(cfg.data_dir)
    frame, definitions = load_training(data), load_definitions(data)
    results = []
    for seed in cfg.seeds:
        result = _run_seed(cfg, frame, definitions, seed)
        print(f"seed {seed}: official F1 {result.report['official_f1']:.4f}", flush=True)
        results.append((seed, result))
    scores = [float(r.report["official_f1"]) for _, r in results]  # type: ignore[arg-type]
    folder = new_run(cfg.name, cfg, root)
    summary = {
        "task": "lolo",
        "system": cfg.system,
        "scope": "Leave-one-lemma-out on the Swedish dev set: every word predicted by a model that never "
        "saw it. Development result, not a hidden-test score.",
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
    table.to_csv(folder / "predictions.csv", index=False)
    return folder
