from __future__ import annotations

import pytest

from latent_atlas.atlas import DetailRef, Source, _make_handle
from latent_atlas.shared_pool_eval import (
    PooledQuery,
    bm25_window_scores,
    build_shared_pool,
    evaluate_open_set,
)


def _row(row_id, question, titles, sentences, support_titles, support_ids):
    return {
        "id": row_id,
        "question": question,
        "context": {"title": titles, "sentences": sentences},
        "supporting_facts": {"title": support_titles, "sent_id": support_ids},
    }


def test_shared_pool_deduplicates_exact_sources_and_remaps_sentence_spans():
    rows = [
        _row("q1", "Where?", ["A", "B"], [["first", "évidence one"], ["other"]], ["A", "B"], [1, 0]),
        _row("q2", "Why?", ["A", "C"], [["first", "évidence one"], ["different"]], ["A"], [1]),
    ]

    sources, queries = build_shared_pool(rows)

    assert len(sources) == 3
    assert len(queries) == 2
    assert len(queries[0].gold_spans) == 2
    assert len(queries[1].gold_spans) == 1
    source = next(source for source in sources if source.text.startswith("A\n"))
    first_query_source_ids = {source_id for source_id, _, _ in queries[0].gold_spans}
    second_query_source_id = queries[1].gold_spans[0][0]
    assert second_query_source_id in first_query_source_ids
    source_id, start, end = next(
        span for span in queries[0].gold_spans if span[0] == source.source_id
    )
    assert source_id == second_query_source_id
    assert source.text.encode("utf-8")[start:end] == "évidence one".encode("utf-8")


def test_shared_pool_rejects_ambiguous_title_to_source_mapping():
    row = _row(
        "q1",
        "Where?",
        ["A", "A"],
        [["first version"], ["second version"]],
        ["A"],
        [0],
    )
    with pytest.raises(ValueError, match="ambiguous supporting title"):
        build_shared_pool([row])


def test_bm25_scores_the_same_span_windows_used_by_the_harness():
    scores = bm25_window_scores(
        "capital city France",
        ["The capital city is Paris", "A whale is a large mammal"],
    )
    assert len(scores) == 2
    assert scores[0] > scores[1]


def test_open_budget_counts_each_attempt_and_sentence_coverage_unions_spans():
    source = Source("source-A", "abcdefghij")
    raw = source.text.encode("utf-8")
    first = DetailRef(
        handle=_make_handle(source.source_id, source.content_hash, 0, 5),
        source_id=source.source_id,
        content_hash=source.content_hash,
        start_byte=0,
        end_byte=5,
    )
    second = DetailRef(
        handle=_make_handle(source.source_id, source.content_hash, 5, 10),
        source_id=source.source_id,
        content_hash=source.content_hash,
        start_byte=5,
        end_byte=10,
    )
    query = PooledQuery(
        row_hash="q",
        question_hash="qh",
        question="question",
        gold_spans=((source.source_id, 0, 10),),
    )

    full = evaluate_open_set(query, [first, second], {source.source_id: raw}, 2)
    partial = evaluate_open_set(query, [first, second], {source.source_id: raw}, 1)

    assert full["attempted_open_count"] == full["verified_open_count"] == 2
    assert full["all_gold_spans_covered"]
    assert full["gold_byte_coverage"] == 1.0
    assert partial["attempted_open_count"] == 1
    assert partial["verified_open_count"] == 1
    assert not partial["all_gold_spans_covered"]
    assert partial["gold_byte_coverage"] == 0.5


def test_failed_pointer_open_still_consumes_the_fixed_budget():
    source = Source("source-A", "abcdefghij")
    valid = source.text.encode("utf-8")
    invalid = DetailRef(
        handle=_make_handle(source.source_id, "0" * 64, 0, 5),
        source_id=source.source_id,
        content_hash="0" * 64,
        start_byte=0,
        end_byte=5,
    )
    query = PooledQuery(
        row_hash="q",
        question_hash="qh",
        question="question",
        gold_spans=((source.source_id, 0, 5),),
    )

    result = evaluate_open_set(query, [invalid], {source.source_id: valid}, 1)

    assert result["attempted_open_count"] == 1
    assert result["verified_open_count"] == 0
    assert result["opened_handles"] == [invalid.handle]
    assert result["verified_handles"] == []
