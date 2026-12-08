"""Live Subtask 2 inference: train once on the dev data, then classify custom usages."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from semchange.data.groups import jaccard, near_duplicate_groups, token_set
from semchange.data.load import load_training, validate_usages
from semchange.eval.protocols import calibrated_fit
from semchange.features.encoder import load_encoder
from semchange.features.extract import extract_layer_means, load_cached_layer_means
from semchange.features.pooling import PoolingSpec, build_features
from semchange.models.calibration import CalibrationParams
from semchange.models.frozen_svm import WordSVM

NEAR_DUPLICATE = 0.8  # same rule as the CV grouping


def training_match(
    frame: pd.DataFrame, word: str, text: str, threshold: float = NEAR_DUPLICATE
) -> dict[str, object] | None:
    """The most similar training usage of ``word`` if ``text`` is (nearly) one of them.

    The live model is fitted on every dev usage, so its answer for such a text is an in-sample
    prediction and says nothing about accuracy; the out-of-fold prediction is the honest one.
    """
    tokens = token_set(text)
    part = frame[frame["word"] == word]
    best_index, best_sim = -1, 0.0
    for i, other in enumerate(part["text"].astype(str)):
        sim = jaccard(tokens, token_set(other))
        if sim > best_sim:
            best_index, best_sim = i, sim
    if best_index < 0 or best_sim < threshold:
        return None
    hit = part.iloc[best_index]
    return {
        "sentence_id": str(hit["sentence_id"]),
        "similarity": best_sim,
        "gold_label": int(hit["label"]),
    }


class LiveModel:
    """Reference system fitted on all dev rows (per-word SVM + inner-OOF thresholds)."""

    def __init__(self, data: Path) -> None:
        """Train the reference model on all dev rows and load the encoder."""
        self.frame = load_training(data)
        self.spec = PoolingSpec()
        self.encoder = load_encoder("cpu")
        try:
            layer_means = load_cached_layer_means(self.frame)
        except FileNotFoundError:
            layer_means = extract_layer_means(self.frame, self.encoder, batch_size=16)
        features = build_features(layer_means, self.spec)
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
            # Non-null => the text is (nearly) a training usage: an in-sample answer, not a test.
            "training_match": training_match(self.frame, word, text),
        }
