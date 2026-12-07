"""Tests for the definition-retrieval baselines."""

import numpy as np
import pandas as pd
import pytest

from semchange.models.retrieval import (
    BM25,
    BM25DefinitionHead,
    DenseDefinitionHead,
    RRFDefinitionHead,
    _percentile,
    _ranks,
    retrieval_features,
    tokenize,
)
from semchange.pipelines.compare import RetrievalInputs, default_variants


def _rows():
    texts = [
        "katten sover i huset",
        "hunden springer ute",
        "en katt och en hund",
        "bilen kör fort",
        "katten jagar musen",
        "vädret är fint",
    ]
    return retrieval_features(texts, [0.9, 0.1, 0.6, 0.0, 0.8, 0.2])


def test_tokenize_keeps_swedish_letters():
    """Tokens are lower-cased and keep å, ä and ö."""
    assert tokenize("Fröken Åsa, ÄR här!") == ["fröken", "åsa", "är", "här"]


def test_bm25_prefers_documents_with_rare_query_terms():
    """A document containing the query term scores higher than one without it."""
    docs = [tokenize(t) for t in ["katt hund", "hund hund", "bil"]]
    model = BM25().fit(docs)
    assert model.score(["katt"], docs[0]) > model.score(["katt"], docs[1]) == 0.0


def test_percentile_and_ranks_are_monotone():
    """Higher raw scores give higher percentiles and better (smaller) ranks."""
    ref = np.array([0.1, 0.2, 0.3, 0.4])
    pct = _percentile(ref, np.array([0.0, 0.25, 1.0]))
    assert pct[0] == 0.0 and pct[-1] == 1.0 and np.all(np.diff(pct) > 0)
    assert _ranks(ref, np.array([1.0, 0.25, 0.0])).tolist() == [1, 3, 5]


@pytest.mark.parametrize(
    "make", [lambda d: BM25DefinitionHead(d), lambda d: DenseDefinitionHead(), RRFDefinitionHead]
)
def test_heads_score_in_unit_interval_and_ignore_labels(make):
    """Scores lie in [0, 1], rank query-matching usages high, and do not depend on labels."""
    feats = _rows()
    words = np.array(["katt"] * 6)
    definitions = {"katt": "katten ett djur som jagar möss"}
    a = make(definitions).fit(feats[:5], words[:5], np.array([1, 0, 1, 0, 1]))
    b = make(definitions).fit(feats[:5], words[:5], np.array([0, 0, 0, 0, 0]))
    sa = a.predict_scores(feats, words)
    assert np.all((sa >= 0) & (sa <= 1))
    assert np.array_equal(sa, b.predict_scores(feats, words))
    assert sa[0] > sa[3]  # "katten ..." beats "bilen ..."


def test_unknown_word_raises():
    """A word without training usages cannot be scored."""
    head = DenseDefinitionHead().fit(_rows(), np.array(["katt"] * 6), np.zeros(6))
    with pytest.raises(ValueError, match="No training usages"):
        head.predict_scores(_rows()[:1], np.array(["hund"]))


def test_retrieval_variants_are_optional_calibrated_baselines():
    """Retrieval systems join the baselines only when their inputs are supplied."""
    frame = pd.DataFrame({"word": ["katt"] * 6, "text": _rows()[:, 0]})
    plain = {v.name for v in default_variants()}
    inputs = RetrievalInputs({"katt": "katt djur"}, np.linspace(0, 1, 6))
    full = default_variants(frame=frame, retrieval=inputs)
    added = [v for v in full if v.name not in plain]
    assert {v.name for v in added} == {"retrieval_bm25", "retrieval_dense", "retrieval_rrf"}
    assert all(v.group == "baseline" and v.calibrate and v.features is not None for v in added)
