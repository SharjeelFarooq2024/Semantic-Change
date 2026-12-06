"""Loading and validation of the shared-task development files."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from semchange.paths import data_dir

REQUIRED_USAGE_COLUMNS = ("word", "sentence_id", "text", "start", "end")
KEY = ["word", "sentence_id"]


def validate_usages(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate usage rows and return a clean copy with integer offsets.

    Offsets are zero-based, half-open character offsets: ``text[start:end]`` is the target.
    """
    frame = frame.copy().reset_index(drop=True)
    missing = [c for c in REQUIRED_USAGE_COLUMNS if c not in frame]
    if missing:
        raise ValueError(
            f"Usages require columns {list(REQUIRED_USAGE_COLUMNS)}; missing {missing}"
        )
    if frame.empty or frame[list(REQUIRED_USAGE_COLUMNS)].isna().any().any():
        raise ValueError("Usages must be non-empty and required fields must not be null")
    for column in ("word", "sentence_id", "text"):
        frame[column] = frame[column].astype(str)
    if frame.duplicated(KEY).any():
        raise ValueError("Duplicate (word, sentence_id) identities")
    for sid, text, raw_start, raw_end in zip(
        frame["sentence_id"], frame["text"], frame["start"], frame["end"], strict=True
    ):
        if isinstance(raw_start, bool | np.bool_) or isinstance(raw_end, bool | np.bool_):
            raise ValueError(f"Boolean character offsets for {sid}")
        try:
            start, end = int(raw_start), int(raw_end)
            valid = float(raw_start) == start and float(raw_end) == end
            valid = valid and 0 <= start < end <= len(text)
        except (TypeError, ValueError, OverflowError):
            valid = False
        if not valid or not text[start:end].strip():
            raise ValueError(f"Invalid half-open character offsets for {sid}")
    frame["start"], frame["end"] = frame["start"].astype(int), frame["end"].astype(int)
    return frame


def load_usages(directory: Path | str | None = None) -> pd.DataFrame:
    """Load and validate the dev usages (text, target offsets, period)."""
    directory = Path(directory) if directory is not None else data_dir()
    return validate_usages(pd.read_json(directory / "usages.jsonl", lines=True))


def load_definitions(directory: Path | str | None = None) -> pd.DataFrame:
    """Load the one-definition-per-word table used by Subtask 2."""
    directory = Path(directory) if directory is not None else data_dir()
    frame = pd.read_json(directory / "definitions.jsonl", lines=True)
    if frame.word.duplicated().any():
        raise ValueError("Duplicate words in definitions")
    return frame


def load_binary_labels(directory: Path | str | None = None) -> pd.DataFrame:
    """Subtask 2 labels: 1 if the usage carries the defined target sense."""
    directory = Path(directory) if directory is not None else data_dir()
    labels = pd.read_json(directory / "subtask2.jsonl", lines=True)
    if not {"word", "sentence_id", "label"} <= set(labels):
        raise ValueError("subtask2.jsonl requires word, sentence_id and label")
    labels = labels[["word", "sentence_id", "label"]].copy()
    labels["word"], labels["sentence_id"] = labels.word.astype(str), labels.sentence_id.astype(str)
    if labels.duplicated(KEY).any() or not labels.label.isin([0, 1]).all():
        raise ValueError("Gold labels must have unique identities and binary labels 0/1")
    return labels


def load_sense_labels(directory: Path | str | None = None) -> pd.DataFrame:
    """Subtask 1 gold: ``senses`` is a tuple of sense ids (262 of 1983 usages carry 2-3)."""
    directory = Path(directory) if directory is not None else data_dir()
    frame = pd.read_json(directory / "subtask1.jsonl", lines=True)
    frame["senses"] = frame["label"].map(lambda v: tuple(int(x) for x in v))
    if (frame["senses"].map(len) == 0).any():
        raise ValueError("Every usage needs at least one gold sense")
    return frame[[*KEY, "period_label", "senses"]]


def load_training(directory: Path | str | None = None) -> pd.DataFrame:
    """Usages joined with binary labels, in raw usage order. Coverage must match exactly."""
    usages = load_usages(directory)
    labels = load_binary_labels(directory)
    merged = usages.merge(labels, on=KEY, how="outer", validate="one_to_one", indicator=True)
    if not (merged["_merge"] == "both").all():
        raise ValueError("Usages and labels must cover exactly the same identities")
    data = usages.merge(labels, on=KEY, validate="one_to_one", sort=False)
    data["label"] = data["label"].astype(int)
    if "period_label" not in data:
        data["period_label"] = "unknown"
    return data
