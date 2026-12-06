"""Word-agnostic cross-encoder: fine-tuned XLM-R scores (usage with marked target, definition).

One shared model for every word and language: the input carries the word's definition, so no
per-word head is needed and unseen words can be scored (the hidden test set uses other words).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from semchange.features.encoder import default_device, fetch, load_tokenizer

MARK_OPEN, MARK_CLOSE = "«", "»"


def mark_target(text: str, start: int, end: int, radius: int = 160) -> str:
    """Window the sentence around the target and wrap the target in guillemets."""
    left, right = max(0, start - radius), min(len(text), end + radius)
    return f"{text[left:start]}{MARK_OPEN}{text[start:end]}{MARK_CLOSE}{text[end:right]}"


def pair_texts(
    frame: pd.DataFrame, definitions: pd.DataFrame, radius: int = 160
) -> tuple[list[str], list[str]]:
    """(definition side, usage side) text per row: ``"word: definition"`` and the marked sentence."""
    defs = dict(zip(definitions["word"], definitions["definition"], strict=True))
    left = [f"{w}: {defs[w]}" for w in frame["word"]]
    right = [
        mark_target(t, int(s), int(e), radius)
        for t, s, e in zip(frame["text"], frame["start"], frame["end"], strict=True)
    ]
    return left, right


@dataclass(frozen=True)
class CrossEncoderParams:
    """Fine-tuning settings for the definition/usage cross-encoder."""

    epochs: int = 4
    lr: float = 2e-5
    batch_size: int = 16
    max_length: int = 256
    warmup: float = 0.1
    weight_decay: float = 0.01
    radius: int = 160
    seed: int = 42


class CrossEncoderHead:
    """``fit(idx, words, labels)`` / ``predict_scores(idx, words)`` over row indices into ``pairs``.

    ``pairs`` is the (definition side, usage side) text lists for the whole frame; rows are
    selected by index so the head fits the same protocol interface as the feature-based heads.
    """

    def __init__(
        self,
        pairs: tuple[list[str], list[str]],
        params: CrossEncoderParams,
        device: str | None = None,
        log_every: int = 0,
    ):
        """Bind the text pairs, training settings and device (nothing is trained yet)."""
        self.pairs, self.params, self.device, self.log_every = pairs, params, device, log_every
        self.model: Any = None
        self.tokenizer: Any = None

    def _batch(self, idx: np.ndarray) -> Any:
        assert self.tokenizer is not None
        return self.tokenizer(
            [self.pairs[0][i] for i in idx],
            [self.pairs[1][i] for i in idx],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.params.max_length,
        )

    def fit(self, features: np.ndarray, words: object, labels: object) -> CrossEncoderHead:
        """Fine-tune a sequence classifier on the selected pair indices."""
        import torch
        from transformers import AutoModelForSequenceClassification, get_linear_schedule_with_warmup

        p = self.params
        torch.manual_seed(p.seed)
        device = self.device or default_device()
        self.tokenizer = load_tokenizer()
        model = AutoModelForSequenceClassification.from_pretrained(str(fetch()), num_labels=2).to(
            device
        )
        y = np.asarray(labels)
        idx_all = np.asarray(features, dtype=int)
        counts = np.bincount(y, minlength=2).astype(float)
        weight = torch.tensor(
            counts.sum() / (2 * np.maximum(counts, 1)), dtype=torch.float32, device=device
        )
        loss_fn = torch.nn.CrossEntropyLoss(weight=weight)
        optim = torch.optim.AdamW(model.parameters(), lr=p.lr, weight_decay=p.weight_decay)
        steps = p.epochs * int(np.ceil(len(idx_all) / p.batch_size))
        sched = get_linear_schedule_with_warmup(optim, int(p.warmup * steps), steps)
        use_amp = str(device).startswith("cuda")
        scaler = torch.amp.GradScaler(enabled=use_amp)
        rng = np.random.RandomState(p.seed)
        step, running = 0, 0.0
        model.train()
        for _ in range(p.epochs):
            order = rng.permutation(len(idx_all))
            for start in range(0, len(order), p.batch_size):
                take = order[start : start + p.batch_size]
                batch = {k: v.to(device) for k, v in self._batch(idx_all[take]).items()}
                target = torch.tensor(y[take], dtype=torch.long, device=device)
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                    logits = model(**batch).logits
                loss = loss_fn(logits.float(), target)
                optim.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(optim)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optim)
                scaler.update()
                sched.step()
                step += 1
                running += float(loss)
                if self.log_every and step % self.log_every == 0:
                    print(f"  step {step}/{steps} loss {running / self.log_every:.4f}", flush=True)
                    running = 0.0
        self.model = model.eval()
        return self

    def predict_pairs(self, left: list[str], right: list[str]) -> np.ndarray:
        """Score arbitrary (definition side, usage side) text pairs, e.g. another language."""
        saved = self.pairs
        self.pairs = (left, right)
        try:
            return self.predict_scores(np.arange(len(left)), None)
        finally:
            self.pairs = saved

    def predict_scores(self, features: np.ndarray, words: object) -> np.ndarray:
        """Score the selected pair indices with the fine-tuned model."""
        import torch

        assert self.model is not None
        idx = np.asarray(features, dtype=int)
        device = next(self.model.parameters()).device
        out = []
        with torch.inference_mode():
            for start in range(0, len(idx), 64):
                batch = {k: v.to(device) for k, v in self._batch(idx[start : start + 64]).items()}
                out.append(
                    torch.softmax(self.model(**batch).logits.float(), dim=-1)[:, 1].cpu().numpy()
                )
        return np.concatenate(out)
