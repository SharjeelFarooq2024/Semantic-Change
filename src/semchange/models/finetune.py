"""Multi-task fine-tuning for the in-vocabulary setting.

One XLM-R encoder is fine-tuned jointly on all words. Features are the mean of the target
sub-word states over the upper layers (the reference pooling), and each word has its own linear
head, so the output is a per-word score exactly like the SVM heads. Class-weighted BCE handles the
per-word imbalance.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from semchange.features.encoder import default_device, fetch, load_tokenizer
from semchange.features.extract import context_windows
from semchange.features.pooling import target_mask


@dataclass(frozen=True)
class FineTuneParams:
    """Settings for the multi-task fine-tune (learning rates, epochs, layers)."""

    epochs: int = 4
    lr: float = 2e-5
    head_lr: float = 1e-3
    batch_size: int = 16
    max_length: int = 256
    radius: int = 160
    layers: tuple[int, ...] = (9, 10, 11, 12)
    warmup: float = 0.1
    weight_decay: float = 0.01
    seed: int = 42


class FineTuneHead:
    """``fit(idx, words, labels)`` / ``predict_scores(idx, words)`` over row indices into ``frame``."""

    def __init__(self, frame: pd.DataFrame, params: FineTuneParams, device: str | None = None):
        """Prepare context windows and the word vocabulary for fine-tuning."""
        self.params, self.device = params, device
        self.windows = context_windows(frame, params.radius)
        self.words_all = frame["word"].to_numpy()
        self.vocab = {w: i for i, w in enumerate(sorted(set(self.words_all)))}
        self.tokenizer: Any = None
        self.encoder: Any = None
        self.heads: Any = None

    def _batch(self, idx: np.ndarray, device: str) -> tuple[dict[str, Any], Any, Any]:
        import torch

        enc = self.tokenizer(
            [self.windows[i][0] for i in idx],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.params.max_length,
            return_offsets_mapping=True,
        )
        offsets = enc.pop("offset_mapping").numpy()
        masks = np.stack(
            [
                target_mask(offsets[j], self.windows[i][1], self.windows[i][2])
                for j, i in enumerate(idx)
            ]
        )
        for j, i in enumerate(idx):
            if not masks[j].any():
                raise ValueError(f"Target lost during tokenization (row {i})")
        word_ids = torch.tensor([self.vocab[self.words_all[i]] for i in idx], device=device)
        return (
            {k: v.to(device) for k, v in enc.items()},
            torch.from_numpy(masks).to(device),
            word_ids,
        )

    def _logits(self, batch: dict[str, Any], mask: Any, word_ids: Any) -> Any:
        import torch

        hidden = self.encoder(**batch, output_hidden_states=True).hidden_states
        states = torch.stack([hidden[layer] for layer in self.params.layers]).mean(
            0
        )  # (b, seq, 768)
        m = mask.unsqueeze(-1).to(states.dtype)
        pooled = (states * m).sum(1) / m.sum(1)
        weights = self.heads.weight[word_ids]  # (b, 768): each row's word-specific head
        return (pooled * weights).sum(-1) + self.heads.bias[word_ids]

    def fit(self, features: np.ndarray, words: object, labels: object) -> FineTuneHead:
        """Fine-tune the shared encoder and per-word heads on the selected rows."""
        import torch
        from transformers import AutoModel, get_linear_schedule_with_warmup

        p = self.params
        torch.manual_seed(p.seed)
        device = self.device or default_device()
        self.tokenizer = load_tokenizer()
        self.encoder = AutoModel.from_pretrained(str(fetch()), add_pooling_layer=False).to(device)
        self.heads = torch.nn.Embedding(len(self.vocab), 768).to(
            device
        )  # weight rows act as linear heads
        self.heads.bias = torch.nn.Parameter(torch.zeros(len(self.vocab), device=device))
        torch.nn.init.normal_(self.heads.weight, std=0.02)
        idx_all = np.asarray(features, dtype=int)
        y = np.asarray(labels).astype(np.float32)
        w_all = self.words_all[idx_all]
        pos_weight = np.ones(len(self.vocab), dtype=np.float32)
        for word, k in self.vocab.items():
            sel = w_all == word
            if sel.any() and 0 < y[sel].sum() < sel.sum():
                pos_weight[k] = (sel.sum() - y[sel].sum()) / y[sel].sum()
        pw = torch.tensor(pos_weight, device=device)
        optim = torch.optim.AdamW(
            [
                {"params": self.encoder.parameters(), "lr": p.lr},
                {"params": self.heads.parameters(), "lr": p.head_lr},
            ],
            weight_decay=p.weight_decay,
        )
        steps = p.epochs * int(np.ceil(len(idx_all) / p.batch_size))
        sched = get_linear_schedule_with_warmup(optim, int(p.warmup * steps), steps)
        use_amp = str(device).startswith("cuda")
        scaler = torch.amp.GradScaler(enabled=use_amp)
        rng = np.random.RandomState(p.seed)
        self.encoder.train()
        for _ in range(p.epochs):
            order = rng.permutation(len(idx_all))
            for start in range(0, len(order), p.batch_size):
                take = order[start : start + p.batch_size]
                batch, mask, word_ids = self._batch(idx_all[take], device)
                target = torch.tensor(y[take], device=device)
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                    logits = self._logits(batch, mask, word_ids)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    logits.float(), target, pos_weight=pw[word_ids]
                )
                optim.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(optim)
                torch.nn.utils.clip_grad_norm_(self.encoder.parameters(), 1.0)
                scaler.step(optim)
                scaler.update()
                sched.step()
        self.encoder.eval()
        return self

    def predict_scores(self, features: np.ndarray, words: object) -> np.ndarray:
        """Return per-word sigmoid scores for the selected rows."""
        import torch

        idx = np.asarray(features, dtype=int)
        device = next(self.encoder.parameters()).device
        out = []
        with torch.inference_mode():
            for start in range(0, len(idx), 64):
                batch, mask, word_ids = self._batch(idx[start : start + 64], str(device))
                out.append(torch.sigmoid(self._logits(batch, mask, word_ids).float()).cpu().numpy())
        return np.concatenate(out)
