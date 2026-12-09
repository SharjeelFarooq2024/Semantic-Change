"""Tests for ui."""

import json

import pytest

from semchange.ui import server
from semchange.ui.service import Workbench


@pytest.fixture(scope="module")
def wb():
    """A workbench over the bundled reference data."""
    return Workbench()


def _get(wb, path):
    status, ctype, body = server.dispatch_get(wb, path)
    return status, ctype, body


def test_health_and_overview_expose_reference_numbers(wb):
    """Health and overview expose reference numbers."""
    status, _, body = _get(wb, "/api/overview")
    data = json.loads(body)
    assert status == 200
    assert data["tasks"]["2"]["value"] == pytest.approx(0.7632764947919356)
    assert data["tasks"]["1a"]["value"] == pytest.approx(0.6694384712011272)
    assert data["tasks"]["1b"]["value"] == pytest.approx(0.42287637187948574)
    health = json.loads(_get(wb, "/api/health")[2])
    assert health["usages"] == 1983 and isinstance(health["live_ready"], bool)


def test_senses_shares_sum_to_one_and_transitions_present(wb):
    """Senses shares sum to one and transitions include usage counts."""
    data = json.loads(_get(wb, "/api/senses?word=motiv")[2])
    assert all(abs(sum(s.values()) - 1) < 1e-9 for s in data["predicted_shares"].values())
    assert data["usages"] == 291 and data["transitions"]
    assert 0.0 < data["bcubed"]["fcubed"] <= 1.0
    assert all(t["count_1"] > 0 and t["count_2"] > 0 for t in data["transitions"])


def test_exemplary_outcomes_and_ablations_scope(wb):
    """Exemplary outcomes expose valid wins/errors and ablations include LOLO/taxonomy."""
    status_ex, _, raw_ex = _get(wb, "/api/exemplary")
    assert status_ex == 200
    items = json.loads(raw_ex)["items"]
    kinds = {it["kind"] for it in items}
    assert {"success", "error"}.issubset(kinds)
    for it in items:
        assert 0 <= it["start"] < it["end"] <= len(it["text"])
        assert it["why_en"]

    status_ab, _, raw_ab = _get(wb, "/api/ablations")
    assert status_ab == 200
    ab = json.loads(raw_ab)
    assert len(ab["rows"]) == 16
    assert len(ab["lolo"]) >= 4
    assert len(ab["error_taxonomy"]) == 4
    assert ab["seed_stability"]["wrong_in_0_of_3_seeds"] == 1653


def test_unknown_word_and_endpoint_are_clean_errors(wb):
    """Unknown word and endpoint are clean errors."""
    assert _get(wb, "/api/senses?word=nope")[0] == 400
    assert _get(wb, "/api/nothing")[0] == 404


def test_usages_filtering_and_page_limit(wb):
    """Usages filtering and page limit."""
    data = json.loads(_get(wb, "/api/usages?word=herre&outcome=false_negative&limit=500")[2])
    assert data["total"] > 0 and len(data["rows"]) <= 100
    assert all(r["word"] == "herre" and r["outcome"] == "false_negative" for r in data["rows"])


def test_static_serving_and_path_traversal_blocked(wb):
    """Static serving and path traversal blocked."""
    status, _, raw_html = _get(wb, "/")
    assert status == 200
    html = raw_html.decode("utf-8")
    assert "SemEval-SV Workbench" in html
    assert "Plain English: ON" in html
    assert "Start Here" in html

    ctype_js, raw_js = _get(wb, "/app.js")[1:]
    assert ctype_js.startswith("text/javascript") or "javascript" in ctype_js
    js_text = raw_js.decode("utf-8")
    assert "WORD_INFO" in js_text and "STUDIO_PRESETS" in js_text
    assert "16-Model" in js_text and "17-Model" not in js_text
    assert "abl_fixed_threshold" in js_text
    for word in (
        "dumpa", "exportera", "fru", "fröken", "förort",
        "herre", "kvinna", "motiv", "skär", "suga",
    ):
        assert word in js_text

    ctype_css, raw_css = _get(wb, "/styles.css")[1:]
    assert "text/css" in ctype_css
    css_text = raw_css.decode("utf-8")
    assert "@media (max-width: 640px)" in css_text and ".usage-text" in css_text

    assert _get(wb, "/../service.py")[0] == 404
    assert _get(wb, "/%2e%2e/service.py")[0] == 404


def test_post_validation(wb):
    """Post validation."""
    assert server.dispatch_post(wb, "/api/predict", b"")[0] == 400
    assert server.dispatch_post(wb, "/api/predict", b"[1]")[0] == 400
    assert server.dispatch_post(wb, "/api/predict", b"x" * 70000)[0] == 413
    bad = json.dumps({"word": "motiv", "text": "", "start": 0, "end": 1}).encode()
    assert server.dispatch_post(wb, "/api/predict", bad)[0] == 400
    boolean = json.dumps({"word": "motiv", "text": "ett motiv", "start": True, "end": 4}).encode()
    assert server.dispatch_post(wb, "/api/predict", boolean)[0] == 400


@pytest.mark.slow
@pytest.mark.network
def test_live_prediction_returns_label(wb):
    """Live prediction returns label."""
    text = "Ett vackert motiv i tavlan."
    start = text.index("motiv")
    body = json.dumps({"word": "motiv", "text": text, "start": start, "end": start + 5}).encode()
    status, _, raw = server.dispatch_post(wb, "/api/predict", body)
    assert status == 200 and json.loads(raw)["label"] in (0, 1)
