"""Extract per-layer target/context mean states for a table of usages."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from semchange.features.cache import FeatureCache, cache_key
from semchange.features.encoder import HIDDEN, N_STATES, Encoder
from semchange.features.pooling import CONTEXT, TARGET, target_mask
from semchange.paths import cache_dir

DEFAULT_RADIUS = 160  # characters kept on each side of the target
DEFAULT_MAX_LENGTH = 512


def context_windows(
    frame: pd.DataFrame, radius: int = DEFAULT_RADIUS
) -> list[tuple[str, int, int]]:
    """(window text, span start, span end) per usage, span relative to the window."""
    out = []
    for text, start, end in zip(frame["text"], frame["start"], frame["end"], strict=True):
        left, right = max(0, int(start) - radius), min(len(text), int(end) + radius)
        out.append((text[left:right], int(start) - left, int(end) - left))
    return out


def extract_layer_means(
    frame: pd.DataFrame,
    encoder: Encoder,
    *,
    radius: int = DEFAULT_RADIUS,
    max_length: int = DEFAULT_MAX_LENGTH,
    batch_size: int = 8,
    cache_root: Path | str | None = None,
    log: bool = True,
) -> np.ndarray:
    """Return ``(n, 2, 13, 768)`` float32: [target, context] x hidden state x dimension.

    Row order follows ``frame``. Cached rows are reused; only misses hit the encoder.
    """
    import torch

    cache = FeatureCache(Path(cache_root) if cache_root else cache_dir() / "features")
    windows = context_windows(frame, radius)
    keys = [cache_key(w, s, e, max_length, encoder.revision) for w, s, e in windows]
    result = np.full((len(frame), 2, N_STATES, HIDDEN), np.nan, dtype=np.float32)
    missing = []
    for i, key in enumerate(keys):
        hit = cache.get(key)
        if hit is None:
            missing.append(i)
        else:
            result[i] = hit
    if not missing:
        return result

    missing.sort(key=lambda i: len(windows[i][0]))  # similar lengths per batch, less padding
    started = time.perf_counter()
    for offset in range(0, len(missing), batch_size):
        idx = missing[offset : offset + batch_size]
        batch = encoder.tokenizer(  # type: ignore[operator]
            [windows[i][0] for i in idx],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
            return_offsets_mapping=True,
        )
        offsets = batch.pop("offset_mapping").numpy()
        masks = np.stack(
            [target_mask(offsets[j], windows[i][1], windows[i][2]) for j, i in enumerate(idx)]
        )
        for j, i in enumerate(idx):
            if not masks[j].any():
                raise ValueError(f"Target lost during tokenization: {frame.iloc[i]['sentence_id']}")
        batch = {k: v.to(encoder.device) for k, v in batch.items()}
        with torch.inference_mode():
            hidden = encoder.model(**batch, output_hidden_states=True).hidden_states  # type: ignore[operator]
            states = torch.stack(hidden, dim=1)  # (b, 13, seq, 768)
            tmask = torch.from_numpy(masks).to(encoder.device)[:, None, :, None].to(states.dtype)
            cmask = batch["attention_mask"][:, None, :, None].to(states.dtype)
            target = (states * tmask).sum(2) / tmask.sum(2)
            context = (states * cmask).sum(2) / cmask.sum(2)
            pooled = torch.stack([target, context], dim=1).float().cpu().numpy()
        for j, i in enumerate(idx):
            result[i] = pooled[j]
            cache.put(keys[i], pooled[j])
        if log and (offset // batch_size) % 20 == 0:
            done = min(offset + batch_size, len(missing))
            print(
                f"encoded {done}/{len(missing)} ({time.perf_counter() - started:.0f}s)", flush=True
            )
    if not np.isfinite(result).all():
        raise ValueError("Non-finite encoder output")
    return result


__all__ = ["CONTEXT", "TARGET", "context_windows", "extract_layer_means"]


def load_cached_layer_means(
    frame: pd.DataFrame,
    *,
    radius: int = DEFAULT_RADIUS,
    max_length: int = DEFAULT_MAX_LENGTH,
    cache_root: Path | str | None = None,
) -> np.ndarray:
    """Like :func:`extract_layer_means` but never loads the encoder; fails if any row is missing."""
    from semchange.features.encoder import REVISION

    cache = FeatureCache(Path(cache_root) if cache_root else cache_dir() / "features")
    rows = []
    for window, start, end in context_windows(frame, radius):
        hit = cache.get(cache_key(window, start, end, max_length, REVISION))
        if hit is None:
            raise FileNotFoundError(
                "Feature cache is incomplete; run `semchange features` (needs the encoder) first."
            )
        rows.append(hit)
    return np.stack(rows)
