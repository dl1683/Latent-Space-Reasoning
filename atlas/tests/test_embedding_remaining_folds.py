import numpy as np
import pytest

from atlas.benchmarks.embedding_remaining_folds import _combine, lexical_control


def _group(text):
    return [text], np.ones((1, 4096)), np.ones((1, 4096)), [{0}]


def test_rebuild_mention_edges_without_other_folds_and_rebase_labels():
    a = _group(b"Alpha Beta\nA first entry.")
    b = _group(b"Other Title\nRelated to Alpha Beta.")
    c = _group(b"Alpha Beta\nA different entry.")
    _, _, links, _, labels = _combine([a, b])
    assert links[1, 0] > 0 and labels == [{0}, {1}]
    assert not _combine([a, b, c])[2].nnz
    assert not _combine([b])[2].nnz
    with pytest.raises(ValueError, match="duplicate"):
        _combine([a, a])


def test_lexical_control_respects_per_question_spend_and_reports_token_gaps():
    data = {"a": b"apple juice", "b": b"banana", "c": b"pie"}
    results = [dict(question_bytes=11), dict(question_bytes=6)]
    lexical_control(data, [("apple", {"a"}), ("apple", {"c"})], results)
    assert results[0]["bm25"] and not results[0]["zero_overlap"]
    assert not results[1]["bm25"] and results[1]["zero_overlap"]
    assert [r["bm25_bytes"] for r in results] == [11, 6]
    assert [r["bm25_opens"] for r in results] == [1, 1]
