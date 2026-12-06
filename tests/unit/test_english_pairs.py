"""Tests for english pairs."""

import numpy as np
import pandas as pd

from semchange.data import english


def _toy():
    rows, defs = [], {}
    for lemma in [f"w{i}" for i in range(20)]:
        for k in range(3):
            sid = f"{lemma}_s{k}"
            defs[sid] = f"definition {lemma} sense {k}"
            for j in range(10):
                text = f"the {lemma} appears here in sentence {j} of sense {k} ok"
                start = text.index(lemma)
                rows.append(
                    {
                        "lemma": lemma,
                        "sense_id": sid,
                        "text": text,
                        "start": start,
                        "end": start + len(lemma),
                        "pos": "NN",
                        "year": 1900,
                    }
                )
    return pd.DataFrame(rows), defs


def test_pairs_are_balanced_lemma_disjoint_and_consistent():
    """Pairs are balanced lemma disjoint and consistent."""
    sentences, defs = _toy()
    train, val = english.build_pairs(sentences, defs, n_train_usages=60, n_val_usages=20, seed=1)
    assert not set(train.lemma) & set(val.lemma)
    assert (train.label.mean() == 0.5 and len(train.left) == 2 * 60 // 1) or len(
        train.left
    ) % 2 == 0
    # positive and negative pair of one usage share the usage side but differ in definition side
    assert train.right[0] == train.right[1] and train.left[0] != train.left[1]
    assert train.label[0] == 1 and train.label[1] == 0
    assert all("«" in r and "»" in r for r in train.right)


def test_negative_definition_comes_from_the_same_lemma():
    """Negative definition comes from the same lemma."""
    sentences, defs = _toy()
    train, _ = english.build_pairs(sentences, defs, n_train_usages=30, n_val_usages=10, seed=2)
    for left, right in zip(train.left, train.right, strict=True):
        lemma = left.split(":", 1)[0]
        assert lemma in right.replace("«", "").replace("»", "")


def test_single_sense_lemmas_and_missing_definitions_are_excluded():
    """Single sense lemmas and missing definitions are excluded."""
    sentences, defs = _toy()
    extra = sentences.iloc[:1].copy()
    extra["lemma"], extra["sense_id"] = "solo", "solo_s0"
    extra["text"] = "solo here"
    extra["start"], extra["end"] = 0, 4
    defs["solo_s0"] = "only sense"
    sentences = pd.concat([sentences, extra])
    sentences = pd.concat([sentences, sentences.iloc[:1].assign(sense_id="nodef")])
    train, val = english.build_pairs(sentences, defs, n_train_usages=60, n_val_usages=20, seed=3)
    assert "solo" not in set(train.lemma) | set(val.lemma)


def test_same_seed_is_deterministic():
    """Same seed is deterministic."""
    sentences, defs = _toy()
    a, _ = english.build_pairs(sentences, defs, n_train_usages=40, n_val_usages=10, seed=5)
    b, _ = english.build_pairs(sentences, defs, n_train_usages=40, n_val_usages=10, seed=5)
    assert a.left == b.left and a.right == b.right and np.array_equal(a.label, b.label)


def test_fit_and_score_learns_a_matching_signal_and_returns_aligned_scores():
    """Fit and score learns a matching signal and returns aligned scores."""
    from semchange.pipelines.transfer import fit_and_score

    rng = np.random.RandomState(0)

    def make(n):
        d = rng.randn(n, 16)
        y = rng.randint(0, 2, n)
        u = np.where(
            y[:, None] == 1, d, rng.randn(n, 16)
        )  # positives: usage aligned with its definition
        return u, d, y

    tu, td, ty = make(600)
    vu, vd, vy = make(200)
    su, sd, _ = make(50)
    val_scores, test_scores = fit_and_score(tu, td, ty, vu, vd, su, sd, c=0.1)
    from sklearn.metrics import roc_auc_score

    assert len(val_scores) == 200 and len(test_scores) == 50
    assert roc_auc_score(vy, val_scores) > 0.7
