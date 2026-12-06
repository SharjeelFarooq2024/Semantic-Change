"""Data service behind the workbench: reads committed reference results, never mutates them."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from semchange.data.load import load_definitions, load_sense_labels, load_training
from semchange.eval import metrics
from semchange.paths import data_dir, reference_dir

MAX_TEXT_LENGTH = 8000
PAGE_LIMIT = 100


def _clean(value: Any) -> Any:
    """Make numpy/pandas scalars JSON-safe (NaN -> None)."""
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_clean(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


class Workbench:
    """Read-only data service behind the UI, backed by committed reference results."""

    def __init__(self, data: Path | None = None, reference: Path | None = None) -> None:
        """Locate the dataset and reference results (bundled or local)."""
        self.data = Path(data) if data else data_dir()
        self.reference = Path(reference) if reference else reference_dir()
        self._lock = threading.Lock()
        self._cache: dict[str, Any] = {}
        self._live: Any = None

    # ------------------------------------------------------------------ loading
    def _frame(self) -> pd.DataFrame:
        with self._lock:
            if "frame" not in self._cache:
                frame = load_training(self.data)
                oof = pd.read_csv(self.reference / "legacy/subtask2/oof_predictions.csv")
                merged = frame.merge(
                    oof[["word", "sentence_id", "prediction", "outer_fold"]],
                    on=["word", "sentence_id"],
                    validate="one_to_one",
                )
                merged["outcome"] = np.select(
                    [
                        (merged.label == 1) & (merged.prediction == 1),
                        (merged.label == 0) & (merged.prediction == 0),
                        (merged.label == 0) & (merged.prediction == 1),
                    ],
                    ["true_positive", "true_negative", "false_positive"],
                    default="false_negative",
                )
                self._cache["frame"] = merged
            return self._cache["frame"]

    def _senses(self) -> pd.DataFrame:
        with self._lock:
            if "senses" not in self._cache:
                gold = load_sense_labels(self.data)
                clusters = pd.read_csv(
                    self.reference / "legacy/subtask1/SV_cluster_assignments.csv"
                )
                self._cache["senses"] = gold.merge(
                    clusters, on=["word", "sentence_id"], validate="one_to_one"
                )
            return self._cache["senses"]

    def _json(self, relative: str) -> Any:
        return json.loads((self.reference / relative).read_text(encoding="utf-8"))

    # ------------------------------------------------------------------ endpoints
    def health(self) -> dict[str, Any]:
        """Basic liveness information: usage and word counts."""
        frame = self._frame()
        return {"status": "ok", "usages": len(frame), "words": int(frame.word.nunique())}

    def overview(self) -> dict[str, Any]:
        """Headline task scores, the seed mean and the systems comparison."""
        s1 = self._json("legacy/subtask1/metrics.json")
        s2 = self._json("legacy/subtask2/metrics.json")
        comparison = pd.read_csv(self.reference / "results/comparison_dev_cv_seeds_42_100_2026.csv")
        ref = comparison[comparison.group == "reference"].iloc[0]
        return _clean(
            {
                "tasks": {
                    "1a": {"label": "B-cubed F1", "value": s1["subtask1a"]["fcubed"]},
                    "1b": {
                        "label": "Spearman (adjacent-period JSD)",
                        "value": s1["subtask1b"]["spearman"],
                    },
                    "2": {"label": "Official macro-F1 (seed 42)", "value": s2["official_f1"]},
                },
                "seed_mean": {
                    "mean": ref.official_f1_mean,
                    "sd": ref.official_f1_sd,
                    "seeds": [42, 100, 2026],
                },
                "per_word_f1": s2["per_word"],
                "comparison": comparison[
                    ["system", "group", "official_f1_mean", "official_f1_sd"]
                ].to_dict("records"),
                "scope": "Grouped development cross-validation; not a hidden-test result.",
            }
        )

    def ablations(self) -> dict[str, Any]:
        """Rows of the comparison/ablation table with paired intervals."""
        table = pd.read_csv(self.reference / "results/comparison_dev_cv_seeds_42_100_2026.csv")
        return _clean({"rows": table.to_dict("records")})

    def words(self) -> list[str]:
        """Sorted list of the ten target words."""
        return sorted(self._frame().word.unique())

    def senses(self, word: str) -> dict[str, Any]:
        """Cluster/sense proportions per period and adjacent-period change for one word."""
        table = self._senses()
        if word not in set(table.word):
            raise ValueError(f"Unknown word: {word!r}")
        part = table[table.word == word].reset_index(drop=True)
        periods = sorted(part.period_label.unique(), key=metrics.period_key)
        pred = [(int(c),) for c in part.cluster]
        gold = part.senses.tolist()
        words, per = part.word.tolist(), part.period_label.tolist()
        gold_counts = metrics.period_counts(words, per, gold)
        pred_counts = metrics.period_counts(words, per, pred)

        def shares(counts: Any) -> dict[str, dict[str, float]]:
            out: dict[str, dict[str, float]] = {}
            for p in periods:
                c = counts[word][p]
                total = sum(c.values())
                out[p] = {str(k): v / total for k, v in sorted(c.items())}
            return out

        gold_jsd = metrics.adjacent_jsd(gold_counts) if len(periods) > 1 else {}
        pred_jsd = metrics.adjacent_jsd(pred_counts) if len(periods) > 1 else {}
        transitions = []
        for key, g in gold_jsd.items():
            _, left, right = key.rsplit("_", 2)
            eligible = (
                sum(gold_counts[word][left].values()) >= metrics.MIN_INSTANCES_PER_PERIOD
                and sum(gold_counts[word][right].values()) >= metrics.MIN_INSTANCES_PER_PERIOD
            )
            transitions.append(
                {
                    "from": left,
                    "to": right,
                    "gold_jsd": g,
                    "predicted_jsd": pred_jsd[key],
                    "eligible": eligible,
                }
            )
        b3 = metrics.bcubed_f1(words, gold, pred)
        return _clean(
            {
                "word": word,
                "usages": len(part),
                "clusters": int(part.cluster.nunique()),
                "bcubed": b3,
                "periods": periods,
                "predicted_shares": shares(pred_counts),
                "gold_shares": shares(gold_counts),
                "transitions": transitions,
            }
        )

    def usages(
        self,
        word: str = "all",
        period: str = "all",
        outcome: str = "all",
        query: str = "",
        offset: int = 0,
        limit: int = 25,
    ) -> dict[str, Any]:
        """Filtered, paged usages with their out-of-fold predictions and outcomes."""
        frame = self._frame()
        mask = pd.Series(True, index=frame.index)
        if word != "all":
            mask &= frame.word == word
        if period != "all":
            mask &= frame.period_label == period
        if outcome == "errors":
            mask &= frame.outcome.isin(["false_positive", "false_negative"])
        elif outcome != "all":
            mask &= frame.outcome == outcome
        if query.strip():
            mask &= frame.text.str.contains(query.strip(), case=False, regex=False)
        part = frame[mask]
        offset, limit = max(0, int(offset)), min(max(1, int(limit)), PAGE_LIMIT)
        rows = part.iloc[offset : offset + limit]
        return _clean(
            {
                "total": len(part),
                "offset": offset,
                "rows": rows[
                    [
                        "word",
                        "sentence_id",
                        "period_label",
                        "text",
                        "start",
                        "end",
                        "label",
                        "prediction",
                        "outcome",
                        "outer_fold",
                    ]
                ].to_dict("records"),
            }
        )

    def definitions(self) -> dict[str, str]:
        """Map each word to its Subtask 2 definition."""
        d = load_definitions(self.data)
        return dict(zip(d.word, d.definition, strict=True))

    def predict(self, word: str, text: str, start: Any, end: Any) -> dict[str, Any]:
        """Validate input and classify a custom usage with the live model."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a non-empty string")
        if len(text) > MAX_TEXT_LENGTH:
            raise ValueError(f"text exceeds {MAX_TEXT_LENGTH} characters")
        if isinstance(start, bool) or isinstance(end, bool) or start is None or end is None:
            raise ValueError("start and end must be integers")
        if self._live is None:
            from semchange.ui.live import LiveModel

            with self._lock:
                self._live = self._live or LiveModel(self.data)
        return _clean(self._live.predict(word, text, int(start), int(end)))
