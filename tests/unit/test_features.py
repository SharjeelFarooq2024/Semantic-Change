"""Tests for features."""

import numpy as np
import pandas as pd
import pytest

from semchange.features.cache import FeatureCache, cache_key
from semchange.features.extract import context_windows
from semchange.features.pooling import PoolingSpec, build_features, target_mask


def test_target_mask_selects_overlapping_subwords_only():
    """Target mask selects overlapping subwords only."""
    offsets = np.array([[0, 0], [0, 3], [4, 7], [7, 9], [10, 12], [0, 0]])
    assert target_mask(offsets, 4, 9).tolist() == [False, False, True, True, False, False]


def test_context_windows_clip_and_keep_relative_span():
    """Context windows clip and keep relative span."""
    frame = pd.DataFrame({"text": ["x" * 50 + "mål" + "y" * 50], "start": [50], "end": [53]})
    ((window, start, end),) = context_windows(frame, radius=10)
    assert window[start:end] == "mål" and len(window) == 23


def test_build_features_is_unit_norm_and_uses_layer_groups():
    """Build features is unit norm and uses layer groups."""
    rng = np.random.RandomState(0)
    arr = rng.randn(4, 2, 13, 768).astype(np.float32)
    feats = build_features(arr)
    assert feats.shape == (4, 1536)
    assert np.allclose(np.linalg.norm(feats, axis=1), 1.0, atol=1e-5)
    upper = arr[:, 0, 9:13].mean(1)
    expect = np.hstack([upper, arr[:, 0, 5:9].mean(1)])
    expect /= np.linalg.norm(expect, axis=1, keepdims=True)
    assert np.allclose(feats, expect, atol=1e-5)
    assert build_features(arr, PoolingSpec(middle=())).shape == (4, 768)


def test_cache_roundtrip_and_key_sensitivity(tmp_path):
    """Cache roundtrip and key sensitivity."""
    cache = FeatureCache(tmp_path)
    key = cache_key("hej världen", 0, 3, 512, "rev")
    assert cache.get(key) is None
    value = np.ones((2, 13, 768), dtype=np.float32)
    cache.put(key, value)
    assert np.array_equal(cache.get(key), value)
    others = [
        cache_key("hej världen!", 0, 3, 512, "rev"),
        cache_key("hej världen", 1, 3, 512, "rev"),
        cache_key("hej världen", 0, 4, 512, "rev"),
        cache_key("hej världen", 0, 3, 256, "rev"),
        cache_key("hej världen", 0, 3, 512, "rev2"),
    ]
    assert key not in others and len(set(others)) == 5


def test_cache_rejects_nonfinite_and_ignores_corrupt(tmp_path):
    """Cache rejects nonfinite and ignores corrupt."""
    cache = FeatureCache(tmp_path)
    with pytest.raises(ValueError):
        cache.put("ab" + "0" * 62, np.full((2, 13, 768), np.nan, dtype=np.float32))
    key = cache_key("a", 0, 1, 512, "r")
    cache.put(key, np.ones((2, 13, 768), dtype=np.float32))
    cache._path(key).write_bytes(b"garbage")
    assert cache.get(key) is None
