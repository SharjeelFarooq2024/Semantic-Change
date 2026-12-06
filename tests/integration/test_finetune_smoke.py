"""Tests for finetune smoke."""

import numpy as np
import pytest

from semchange.data.load import load_training
from semchange.models.finetune import FineTuneHead, FineTuneParams

pytestmark = [pytest.mark.slow, pytest.mark.network]


def test_multitask_head_trains_and_scores_two_words_on_cpu():
    """Multitask head trains and scores two words on cpu."""
    frame = load_training("data/raw/dev/SV")
    frame = (
        frame[frame.word.isin(["herre", "exportera"])]
        .groupby("word")
        .head(24)
        .reset_index(drop=True)
    )
    head = FineTuneHead(frame, FineTuneParams(epochs=3, batch_size=8, max_length=96), "cpu")
    idx = np.arange(len(frame))
    head.fit(idx, frame.word.to_numpy(), frame.label.to_numpy())
    scores = head.predict_scores(idx, frame.word.to_numpy())
    assert scores.shape == (len(frame),) and ((scores > 0) & (scores < 1)).all()
    # it should at least fit its own training rows better than chance
    pos, neg = scores[frame.label == 1], scores[frame.label == 0]
    assert len(pos) and len(neg) and pos.mean() > neg.mean()
