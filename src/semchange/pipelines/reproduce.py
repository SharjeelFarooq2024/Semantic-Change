"""Compare a fresh run with the golden outputs of the original project."""

from __future__ import annotations

import numpy as np
import pandas as pd

from semchange.paths import reference_dir

LEGACY_OFFICIAL_F1 = 0.7632764947919356


def compare_subtask2(predictions: pd.DataFrame, seed: int = 42) -> dict[str, float | int]:
    """Agreement of a run's seed-42 predictions with the legacy out-of-fold predictions."""
    legacy = pd.read_csv(reference_dir() / "legacy/subtask2/oof_predictions.csv")
    keys = ["word", "sentence_id"]
    merged = legacy.merge(predictions, on=keys, suffixes=("_legacy", ""), validate="one_to_one")
    if len(merged) != len(legacy):
        raise ValueError("Run does not cover the legacy rows")
    ours = merged[f"prediction_seed{seed}"].to_numpy()
    disagreements = int((ours != merged["prediction"].to_numpy()).sum())
    from semchange.eval.metrics import official_f1

    score = official_f1(merged["word"], merged["label_legacy"], ours)
    return {
        "rows": len(merged),
        "label_disagreements": disagreements,
        "agreement": float(np.mean(ours == merged["prediction"].to_numpy())),
        "official_f1": score,
        "legacy_official_f1": LEGACY_OFFICIAL_F1,
        "delta": score - LEGACY_OFFICIAL_F1,
    }
