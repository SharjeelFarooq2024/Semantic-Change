"""Comparison systems and ablations on identical splits and seeds."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from semchange.eval.metrics import per_word_f1
from semchange.eval.protocols import NestedResult, ScoreHead, nested_cv
from semchange.eval.stats import paired_bootstrap
from semchange.features.pooling import CONTEXT, PoolingSpec, build_features
from semchange.models.baselines import PriorHead, TfidfParams, TfidfWordClassifier
from semchange.models.calibration import CalibrationParams
from semchange.models.frozen_svm import SVMParams, WordSVM

REFERENCE = "frozen_svm"


@dataclass(frozen=True)
class Variant:
    """One system: how features are built, which head is trained, how thresholds are chosen."""

    name: str
    group: str  # "baseline" | "reference" | "ablation"
    make_head: Callable[[], ScoreHead]
    pooling: PoolingSpec | None = field(default_factory=PoolingSpec)  # None => raw text
    views: tuple[PoolingSpec, ...] = ()  # non-empty => concatenated multi-view features
    calibration: CalibrationParams = field(default_factory=CalibrationParams)
    calibrate: bool = True
    note: str = ""


def default_variants(svm: SVMParams | None = None) -> list[Variant]:
    """The baselines, reference and ablation systems compared on identical splits."""
    svm = svm or SVMParams()

    def word_svm(p: SVMParams) -> Callable[[], ScoreHead]:
        return lambda: WordSVM(p)

    return [
        Variant(
            "majority",
            "baseline",
            PriorHead,
            None,
            calibrate=False,
            note="word-wise majority class",
        ),
        Variant(
            "tfidf_logreg",
            "baseline",
            lambda: TfidfWordClassifier(TfidfParams(model="logreg")),
            None,
            note="word+char TF-IDF, per-word logistic regression",
        ),
        Variant(
            "tfidf_linear_svm",
            "baseline",
            lambda: TfidfWordClassifier(TfidfParams(model="linear_svm")),
            None,
            note="word+char TF-IDF, per-word linear SVM",
        ),
        Variant(REFERENCE, "reference", word_svm(svm), note="frozen XLM-R, per-word poly SVM"),
        Variant(
            "abl_upper_only",
            "ablation",
            word_svm(svm),
            PoolingSpec(middle=()),
            note="layers 9-12 only",
        ),
        Variant(
            "abl_middle_only",
            "ablation",
            word_svm(svm),
            PoolingSpec(upper=()),
            note="layers 5-8 only",
        ),
        Variant(
            "abl_context_pooling",
            "ablation",
            word_svm(svm),
            PoolingSpec(view=CONTEXT),
            note="mean over the whole window instead of target sub-words",
        ),
        Variant(
            "abl_no_scaling",
            "ablation",
            word_svm(replace(svm, scale=False)),
            note="no StandardScaler",
        ),
        Variant(
            "abl_linear_kernel",
            "ablation",
            word_svm(replace(svm, kernel="linear")),
            note="linear instead of polynomial kernel",
        ),
        Variant(
            "abl_no_class_weight",
            "ablation",
            word_svm(replace(svm, class_weight=None)),
            note="no balanced class weights",
        ),
        Variant(
            "abl_global_threshold",
            "ablation",
            word_svm(svm),
            calibration=CalibrationParams(shrinkage=1.0),
            note="global threshold only",
        ),
        Variant(
            "abl_local_threshold",
            "ablation",
            word_svm(svm),
            calibration=CalibrationParams(shrinkage=0.0),
            note="per-word threshold only",
        ),
        Variant(
            "abl_fixed_threshold",
            "ablation",
            word_svm(svm),
            calibrate=False,
            note="no calibration (score >= 0.5)",
        ),
    ]


def _features(variant: Variant, frame: pd.DataFrame, layer_means: np.ndarray) -> np.ndarray:
    if variant.views:
        return np.hstack([build_features(layer_means, v) for v in variant.views])
    if variant.pooling is None:
        return frame["text"].to_numpy(dtype=object)
    return build_features(layer_means, variant.pooling)


def _one(variant: Variant, frame: pd.DataFrame, layer_means: np.ndarray, seed: int) -> NestedResult:
    return nested_cv(
        frame,
        _features(variant, frame, layer_means),
        variant.make_head,
        seed=seed,
        params=variant.calibration,
        calibrate=variant.calibrate,
    )


def run_comparison(
    frame: pd.DataFrame,
    layer_means: np.ndarray,
    variants: list[Variant],
    seeds: tuple[int, ...] = (42, 100, 2026),
    n_jobs: int = -1,
) -> dict[tuple[str, int], NestedResult]:
    """Run every variant for every seed in parallel and return their results."""
    jobs = [(v, s) for v in variants for s in seeds]
    results = Parallel(n_jobs=n_jobs)(delayed(_one)(v, frame, layer_means, s) for v, s in jobs)
    return {(v.name, s): r for (v, s), r in zip(jobs, results, strict=True)}


def summarize(
    frame: pd.DataFrame,
    variants: list[Variant],
    results: dict[tuple[str, int], NestedResult],
    seeds: tuple[int, ...],
) -> pd.DataFrame:
    """Mean +- SD over seeds plus a paired bootstrap against the reference (per-word F1)."""
    words = frame["word"].to_numpy()
    labels = frame["label"].to_numpy()

    def word_means(name: str) -> np.ndarray:
        runs = [
            list(per_word_f1(words, labels, results[(name, s)].prediction).values()) for s in seeds
        ]
        return np.mean(runs, axis=0)

    reference = word_means(REFERENCE)
    rows = []
    for v in variants:
        reports = [results[(v.name, s)].report for s in seeds]
        f1 = np.array([float(r["official_f1"]) for r in reports])  # type: ignore[arg-type]
        row = {
            "system": v.name,
            "group": v.group,
            "official_f1_mean": f1.mean(),
            "official_f1_sd": f1.std(ddof=1) if len(f1) > 1 else np.nan,
            "pooled_macro_f1": np.mean([float(r["pooled_macro_f1"]) for r in reports]),  # type: ignore[arg-type]
            "accuracy": np.mean([float(r["accuracy"]) for r in reports]),  # type: ignore[arg-type]
            "note": v.note,
        }
        if v.name != REFERENCE:
            ci = paired_bootstrap(word_means(v.name) - reference, seed=0)
            row.update(diff_vs_ref=ci["mean"], diff_ci_low=ci["ci_low"], diff_ci_high=ci["ci_high"])
        rows.append(row)
    return pd.DataFrame(rows)
