"""Validated experiment configuration (YAML -> pydantic)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from semchange.paths import config_path


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class PoolingConfig(_Strict):
    """Feature recipe: which view, which layer groups, and the context window size."""

    view: Literal["target", "context"] = "target"
    upper: tuple[int, ...] = (9, 10, 11, 12)
    middle: tuple[int, ...] = (5, 6, 7, 8)
    radius: int = 160
    max_length: int = 512


class SVMConfig(_Strict):
    """Hyper-parameters of the per-word SVM heads."""

    C: float = 1.0
    kernel: Literal["poly", "linear", "rbf"] = "poly"
    degree: int = 2
    coef0: float = 1.0
    gamma: str = "scale"
    class_weight: Literal["balanced"] | None = "balanced"
    scale: bool = True
    random_state: int = 42


class CalibrationConfig(_Strict):
    """Threshold-calibration settings (shrinkage and the global search grid)."""

    shrinkage: float = Field(default=0.5, ge=0, le=1)
    grid_start: float = 0.025
    grid_end: float = 0.975
    grid_points: int = 77


class CVConfig(_Strict):
    """Cross-validation shape and the seeds to run."""

    outer_splits: int = 5
    inner_splits: int = 3
    seeds: tuple[int, ...] = (42,)


class Subtask2Config(_Strict):
    """Reference Subtask 2 experiment: frozen features, per-word SVMs, nested CV."""

    name: str
    task: Literal["subtask2"] = "subtask2"
    data_dir: Path = Path("data/raw/dev/SV")
    pooling: PoolingConfig = PoolingConfig()
    svm: SVMConfig = SVMConfig()
    calibration: CalibrationConfig = CalibrationConfig()
    cv: CVConfig = CVConfig()
    batch_size: int = 8
    device: str | None = None


class CrossEncoderConfig(_Strict):
    """Cross-encoder training settings used by the LOLO experiment."""

    epochs: int = 4
    lr: float = 2e-5
    batch_size: int = 16
    max_length: int = 256
    radius: int = 160


class LoloConfig(_Strict):
    """Leave-one-lemma-out evaluation of a word-agnostic system (unseen-word generalisation)."""

    name: str
    task: Literal["lolo"] = "lolo"
    system: Literal["prior", "pair_lr", "cross_encoder"]
    data_dir: Path = Path("data/raw/dev/SV")
    seeds: tuple[int, ...] = (42,)
    calibrate: bool = (
        False  # global threshold from leave-one-word-out scores (costly for fine-tuning)
    )
    pair_lr_c: float = 0.01
    cross_encoder: CrossEncoderConfig = CrossEncoderConfig()
    device: str | None = None


class FinetuneConfig(_Strict):
    """Multi-task fine-tuning (per-word heads on a shared encoder) under the nested protocol."""

    name: str
    task: Literal["finetune"] = "finetune"
    data_dir: Path = Path("data/raw/dev/SV")
    seeds: tuple[int, ...] = (42,)
    epochs: int = 4
    lr: float = 2e-5
    head_lr: float = 1e-3
    batch_size: int = 16
    max_length: int = 256
    radius: int = 160
    layers: tuple[int, ...] = (9, 10, 11, 12)
    calibration: CalibrationConfig = CalibrationConfig()
    cv: CVConfig = CVConfig()
    device: str | None = None


class TransferConfig(_Strict):
    """Train a definition matcher on English pairs, test zero-shot on the Swedish dev words (ADR 0026)."""

    name: str
    task: Literal["transfer"] = "transfer"
    data_dir: Path = Path("data/raw/dev/SV")
    english_cache_dir: Path = Path(".cache/english")
    seeds: tuple[int, ...] = (42,)
    n_train_usages: int = 30000
    n_val_usages: int = 2000
    val_lemma_fraction: float = Field(default=0.1, gt=0, lt=1)
    epochs: int = 2
    lr: float = 2e-5
    batch_size: int = 32
    max_length: int = 192
    radius: int = 160
    # Recipe repair: never score the Swedish test (ADR 0026, amendment A).
    english_only: bool = False
    # English-only diagnostic: frozen features + logistic regression, no fine-tuning.
    probe: bool = False
    log_every: int = 200
    # "cross_encoder" fine-tunes XLM-R; "frozen_lr" trains a logistic regression on frozen features (ADR 0027).
    system: Literal["cross_encoder", "frozen_lr"] = "cross_encoder"
    lr_c: float = 0.01
    device: str | None = None


def load_config(path: Path | str) -> Subtask2Config:
    """Load and validate a `task: subtask2` YAML config (bundled configs are found too)."""
    data = yaml.safe_load(config_path(path).read_text(encoding="utf-8"))
    return Subtask2Config.model_validate(data)


def load_lolo_config(path: Path | str) -> LoloConfig:
    """Load and validate a `task: lolo` YAML config."""
    return LoloConfig.model_validate(yaml.safe_load(config_path(path).read_text(encoding="utf-8")))


def load_finetune_config(path: Path | str) -> FinetuneConfig:
    """Load and validate a `task: finetune` YAML config."""
    return FinetuneConfig.model_validate(
        yaml.safe_load(config_path(path).read_text(encoding="utf-8"))
    )


def load_transfer_config(path: Path | str) -> TransferConfig:
    """Load and validate a `task: transfer` YAML config."""
    return TransferConfig.model_validate(
        yaml.safe_load(config_path(path).read_text(encoding="utf-8"))
    )
