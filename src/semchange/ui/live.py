"""Live Subtask 2 inference: train once on the dev data, then classify custom usages."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from semchange.data.groups import near_duplicate_groups
from semchange.data.load import load_training, validate_usages
from semchange.eval.protocols import calibrated_fit
from semchange.features.encoder import load_encoder
from semchange.features.extract import extract_layer_means, load_cached_layer_means
from semchange.features.pooling import PoolingSpec, build_features
from semchange.models.calibration import CalibrationParams
from semchange.models.frozen_svm import WordSVM


class LiveModel:
    """Reference system fitted on all dev rows (per-word SVM + inner-OOF thresholds)."""

    def __init__(self, data: Path) -> None:
        """Train the reference model on all dev rows and load the encoder."""
        self.frame = load_training(data)
        self.spec = PoolingSpec()
        features = build_features(load_cached_layer_means(self.frame), self.spec)
        groups = near_duplicate_groups(self.frame["text"].tolist())
        self.head, self.calibration, _ = calibrated_fit(
            WordSVM,
            features,
            self.frame,
            groups,
            inner_splits=3,
            seed=42,
            params=CalibrationParams(),
        )
        self.encoder = load_encoder("cpu")
        self.words = sorted(self.frame.word.unique())

    def predict(self, word: str, text: str, start: int, end: int) -> dict[str, object]:
        """Classify one custom usage of a trained word; returns score, threshold, label."""
        if word not in self.words:
            raise ValueError(f"No trained head for {word!r}; choose one of {self.words}")
        row = validate_usages(
            pd.DataFrame(
                [{"word": word, "sentence_id": "live", "text": text, "start": start, "end": end}]
            )
        )
        features = build_features(extract_layer_means(row, self.encoder, log=False), self.spec)
        score = float(self.head.predict_scores(features, np.array([word]))[0])
        threshold = self.calibration.per_word.get(word, self.calibration.global_threshold)
        return {
            "word": word,
            "target": text[start:end],
            "score": score,
            "threshold": threshold,
            "label": int(score >= threshold),
            "meaning": "usage carries the defined sense" if score >= threshold else "other sense",
        }
