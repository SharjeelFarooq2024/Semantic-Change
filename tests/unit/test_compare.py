"""Tests for compare."""

from semchange.pipelines.compare import REFERENCE, default_variants


def test_variants_have_unique_names_and_one_reference():
    """Variants have unique names and one reference."""
    variants = default_variants()
    names = [v.name for v in variants]
    assert len(names) == len(set(names))
    assert [v.name for v in variants if v.group == "reference"] == [REFERENCE]
    assert all(v.name.startswith("abl_") for v in variants if v.group == "ablation")


def test_text_systems_have_no_pooling_and_majority_is_uncalibrated():
    """Text systems have no pooling and majority is uncalibrated."""
    by_name = {v.name: v for v in default_variants()}
    assert by_name["tfidf_logreg"].pooling is None
    assert by_name["majority"].calibrate is False
