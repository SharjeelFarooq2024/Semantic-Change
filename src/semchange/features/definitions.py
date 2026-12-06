"""Definition embeddings and (usage, definition) pair features for word-agnostic models."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from semchange.features.encoder import Encoder
from semchange.features.extract import DEFAULT_MAX_LENGTH, extract_layer_means
from semchange.features.pooling import PoolingSpec, build_features


def _definition_frame(definitions: pd.DataFrame) -> pd.DataFrame:
    text = definitions["definition"].astype(str)
    return pd.DataFrame(
        {
            "word": definitions["word"],
            "sentence_id": "definition",
            "text": text,
            "start": 0,
            "end": text.str.len(),
        }
    )


def definition_features(
    definitions: pd.DataFrame,
    encoder: Encoder,
    spec: PoolingSpec | None = None,
    *,
    max_length: int = DEFAULT_MAX_LENGTH,
    batch_size: int = 8,
    cache_root: Path | str | None = None,
) -> dict[str, np.ndarray]:
    """Encode each definition with the usage recipe (all definition tokens form the 'target')."""
    frame = _definition_frame(definitions)
    layer_means = extract_layer_means(
        frame,
        encoder,
        radius=10_000,
        max_length=max_length,
        batch_size=batch_size,
        cache_root=cache_root,
        log=False,
    )
    vectors = build_features(layer_means, spec or PoolingSpec())
    return dict(zip(definitions["word"], vectors, strict=True))


def pair_features(usage: np.ndarray, definition: np.ndarray) -> np.ndarray:
    """[u, d, u*d, |u-d|]: the standard interaction features for a sentence-pair classifier."""
    return np.hstack([usage, definition, usage * definition, np.abs(usage - definition)])


def build_pair_matrix(
    words: pd.Series, usage_features: np.ndarray, definition_vectors: dict[str, np.ndarray]
) -> np.ndarray:
    """Pair features for each usage against its word's definition vector."""
    defs = np.stack([definition_vectors[w] for w in words])
    return pair_features(usage_features, defs)
