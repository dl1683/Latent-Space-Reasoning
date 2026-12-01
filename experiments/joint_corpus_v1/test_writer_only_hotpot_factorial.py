import hashlib

import pytest

from experiments.joint_corpus_v1.writer_only_hotpot_factorial import (
    MAP_REFERENCE_HEADER,
    _generate_batches,
    _paired_effect,
    build_factorial_cells,
    source_text_from_receipt,
)


def test_factorial_runner_resolves_the_existing_local_generation_backend():
    assert callable(_generate_batches)


def receipt_for(text):
    raw = text.encode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()
    return {
        "collection": "fixture",
        "source_id": "fixture:one",
        "source_uri": "fixture://one",
        "revision": "rev-1",
        "start_byte": 0,
        "end_byte": len(raw),
        "span_sha256": digest,
        "text_sha256": digest,
        "text_utf8_bytes": len(raw),
        "text_tokens": 4,
        "lane": "search",
    }


def test_saved_read_reconstruction_checks_exact_utf8_bytes():
    receipt = receipt_for("café evidence")
    recovered = source_text_from_receipt(receipt, {("fixture", "fixture:one"): "café evidence"})
    assert recovered["text"] == "café evidence"
    assert recovered["span_sha256"] == receipt["span_sha256"]
    assert recovered["end_byte"] == len("café evidence".encode("utf-8"))


def test_saved_read_reconstruction_rejects_changed_bytes():
    receipt = receipt_for("pinned evidence")
    with pytest.raises(ValueError, match="do not match"):
        source_text_from_receipt(receipt, {("fixture", "fixture:one"): "changed evidence"})


def test_factorial_holds_evidence_fixed_when_orientation_changes():
    search = [{"source_id": "c:search", "text": "search bytes"}]
    atlas = [{"source_id": "c:map", "text": "map bytes"},
             {"source_id": "c:search-atlas", "text": "atlas search bytes"}]
    orientation = "Atlas orientation (uncalibrated): two source areas"
    cells = build_factorial_cells("Which fact?", search, atlas, orientation)
    assert [row["source_id"] for row in cells["search_no_map"]["reads"]] == [
        row["source_id"] for row in cells["search_orientation"]["reads"]
    ] == ["c:search"]
    assert [row["source_id"] for row in cells["atlas_no_map"]["reads"]] == [
        row["source_id"] for row in cells["atlas_orientation"]["reads"]
    ] == ["c:map", "c:search-atlas"]
    assert cells["search_orientation"]["orientation"] == orientation
    assert cells["atlas_no_map"]["orientation"] == ""


def test_factorial_rejects_map_examples_inside_orientation_factor():
    with pytest.raises(ValueError, match="map-reference passages"):
        build_factorial_cells("Which fact?", [], [], MAP_REFERENCE_HEADER + "\ntext")


def test_paired_effect_reports_paired_counts_and_mean():
    result = _paired_effect([0.0, 0.5, 1.0], [0.5, 0.5, 0.25])
    assert result["task_deltas"] == [0.5, 0.0, -0.75]
    assert result["wins_ties_losses"] == [1, 1, 1]
    assert result["mean_delta"] == pytest.approx(-0.0833333333333)
