"""Majority-vote fusion of calibrated systems, evaluated against the reference (ADR 0025)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from semchange.eval.metrics import official_f1, per_word_f1
from semchange.eval.stats import holm_correction, paired_bootstrap, sign_flip_pvalue


def majority_vote(predictions: Sequence[np.ndarray]) -> np.ndarray:
    """Per-row majority of binary predictions (odd number of systems, so no ties)."""
    stack = np.stack([np.asarray(p, dtype=int) for p in predictions])
    if stack.shape[0] % 2 == 0:
        raise ValueError("Use an odd number of systems so the vote cannot tie")
    return (stack.mean(axis=0) > 0.5).astype(int)


def word_means(frame: pd.DataFrame, preds_by_seed: dict[int, np.ndarray]) -> np.ndarray:
    """Per-word F1 averaged over seeds, as a vector in word order."""
    runs = [
        list(per_word_f1(frame["word"], frame["label"], p).values()) for p in preds_by_seed.values()
    ]
    return np.mean(runs, axis=0)


def evaluate(
    frame: pd.DataFrame,
    reference: dict[int, np.ndarray],
    candidates: dict[str, dict[int, np.ndarray]],
    family_size: int,
) -> pd.DataFrame:
    """Compare each candidate with the reference; Holm correction uses ``family_size`` tests."""
    ref_words = word_means(frame, reference)
    rows = []
    for name, preds in candidates.items():
        diff = word_means(frame, preds) - ref_words
        ci = paired_bootstrap(diff, seed=0)
        scores = [official_f1(frame["word"], frame["label"], p) for p in preds.values()]
        rows.append(
            {
                "system": name,
                "official_f1_mean": float(np.mean(scores)),
                "diff_vs_reference": ci["mean"],
                "ci_low": ci["ci_low"],
                "ci_high": ci["ci_high"],
                "sign_flip_p": sign_flip_pvalue(diff),
                "words_improved": int((diff > 0).sum()),
            }
        )
    table = pd.DataFrame(rows)
    # Holm over the full pre-registered family: pad with p=1 for comparisons made elsewhere.
    padded = [*table["sign_flip_p"], *([1.0] * max(0, family_size - len(table)))]
    table["holm_p"] = holm_correction(padded)[: len(table)]
    return table
