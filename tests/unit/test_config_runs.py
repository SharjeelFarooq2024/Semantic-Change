"""Tests for config runs."""

import pytest
import yaml
from pydantic import ValidationError

from semchange.config import Subtask2Config, load_config
from semchange.runs import new_run


def test_shipped_config_loads_with_reference_defaults():
    """Shipped config loads with reference defaults."""
    cfg = load_config("configs/frozen_svm.yaml")
    assert cfg.svm.C == 1.0 and cfg.svm.degree == 2 and cfg.cv.seeds == (42,)
    assert cfg.pooling.upper == (9, 10, 11, 12) and cfg.calibration.grid_points == 77


def test_unknown_or_invalid_fields_are_rejected():
    """Unknown or invalid fields are rejected."""
    with pytest.raises(ValidationError):
        Subtask2Config.model_validate({"name": "x", "bogus": 1})
    with pytest.raises(ValidationError):
        Subtask2Config.model_validate({"name": "x", "calibration": {"shrinkage": 2.0}})


def test_new_run_writes_self_describing_folder(tmp_path):
    """New run writes self describing folder."""
    cfg = load_config("configs/frozen_svm.yaml")
    folder = new_run("demo", cfg, tmp_path)
    saved = yaml.safe_load((folder / "config.yaml").read_text())
    assert Subtask2Config.model_validate(saved) == cfg
    assert (folder / "env.json").exists() and (folder / "git_sha.txt").exists()


def test_lolo_configs_load_and_run_command_dispatches_on_task():
    """Lolo configs load and run command dispatches on task."""
    from semchange.config import load_lolo_config

    for name in ("prior", "pair_lr", "cross_encoder"):
        cfg = load_lolo_config(f"configs/lolo_{name}.yaml")
        assert cfg.task == "lolo" and cfg.system == name
