"""Hyper-parameter and layer sweeps on the frozen-feature reference system.

Selection warning: picking the best of many variants on the development data is optimistic.
Winners must be re-checked on seeds that were not used for the sweep (see ``confirm``).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

from semchange.features.pooling import PoolingSpec
from semchange.models.ensemble import MultiViewWordSVM
from semchange.models.frozen_svm import SVMParams, WordSVM
from semchange.pipelines.compare import REFERENCE, Variant

REFERENCE_SPEC = PoolingSpec()


def _svm(p: SVMParams):
    return lambda: WordSVM(p)


def layer_variants(svm: SVMParams | None = None) -> list[Variant]:
    """Reference plus single layers and alternative layer groups (hidden-state indices 1..12)."""
    svm = svm or SVMParams()
    out = [Variant(REFERENCE, "reference", _svm(svm), REFERENCE_SPEC, note="layers 9-12 + 5-8")]
    for layer in range(1, 13):
        out.append(
            Variant(
                f"layer_{layer:02d}",
                "sweep",
                _svm(svm),
                PoolingSpec(upper=(layer,), middle=()),
                note=f"layer {layer} only",
            )
        )
    groups = {
        "last4": ((9, 10, 11, 12), ()),
        "last2": ((11, 12), ()),
        "mid4": ((5, 6, 7, 8), ()),
        "low4": ((1, 2, 3, 4), ()),
        "all12": (tuple(range(1, 13)), ()),
        "l8_12": ((8, 9, 10, 11, 12), ()),
        "l6_9_plus_12": ((6, 7, 8, 9), (12,)),
        "upper+low": ((9, 10, 11, 12), (1, 2, 3, 4)),
        "upper+mid+low": ((9, 10, 11, 12), (5, 6, 7, 8)),  # == reference, sanity duplicate
    }
    for name, (upper, middle) in groups.items():
        if name == "upper+mid+low":
            continue
        out.append(
            Variant(
                f"group_{name}",
                "sweep",
                _svm(svm),
                PoolingSpec(upper=upper, middle=middle),
                note=f"upper={upper} middle={middle}",
            )
        )
    return out


def svm_variants(svm: SVMParams | None = None) -> list[Variant]:
    """Reference features with different classifier hyper-parameters."""
    svm = svm or SVMParams()
    out = [Variant(REFERENCE, "reference", _svm(svm), REFERENCE_SPEC, note="C=1, poly deg 2")]
    for c in (0.1, 0.3, 3.0, 10.0):
        out.append(
            Variant(f"svm_C{c}", "sweep", _svm(replace(svm, C=c)), REFERENCE_SPEC, note=f"C={c}")
        )
    for degree in (1, 3):
        out.append(
            Variant(
                f"svm_deg{degree}",
                "sweep",
                _svm(replace(svm, degree=degree)),
                REFERENCE_SPEC,
                note=f"poly degree {degree}",
            )
        )
    out.append(
        Variant(
            "svm_rbf", "sweep", _svm(replace(svm, kernel="rbf")), REFERENCE_SPEC, note="RBF kernel"
        )
    )
    for c in (0.1, 10.0):
        out.append(
            Variant(
                f"svm_rbf_C{c}",
                "sweep",
                _svm(replace(svm, kernel="rbf", C=c)),
                REFERENCE_SPEC,
                note=f"RBF, C={c}",
            )
        )
    return out


KINDS = {"layers": layer_variants, "svm": svm_variants}


# Pre-declared before any ensemble was run (no tuning): exactly these three are evaluated.
LAST2 = PoolingSpec(upper=(11, 12), middle=())
SPLIT = PoolingSpec(upper=(6, 7, 8, 9), middle=(12,))
LAYER11 = PoolingSpec(upper=(11,), middle=())
ENSEMBLES = {
    "ens_ref_last2": (REFERENCE_SPEC, LAST2),
    "ens_ref_last2_split": (REFERENCE_SPEC, LAST2, SPLIT),
    "ens_four_views": (REFERENCE_SPEC, LAST2, SPLIT, LAYER11),
}


def _ensemble_factory(slices: list[slice], svm: SVMParams) -> Callable[[], MultiViewWordSVM]:
    return lambda: MultiViewWordSVM(slices, svm)


def ensemble_variants(svm: SVMParams | None = None) -> list[Variant]:
    """Reference plus the three pre-declared ensembles (score averaging over feature views)."""
    svm = svm or SVMParams()
    out = [Variant(REFERENCE, "reference", _svm(svm), REFERENCE_SPEC, note="single view")]
    for name, views in ENSEMBLES.items():
        slices, start = [], 0
        for v in views:
            slices.append(slice(start, start + v.dimension))
            start += v.dimension
        out.append(
            Variant(
                name,
                "ensemble",
                _ensemble_factory(slices, svm),
                None,
                views=views,
                note=f"{len(views)} views, score average",
            )
        )
    return out


KINDS["ensembles"] = ensemble_variants
