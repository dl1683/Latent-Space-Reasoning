import csv
from hashlib import sha256
from pathlib import Path

import pytest

from atlas.benchmarks.native_shared_lead import _hops, build_bank, collect, controls


def test_annotation_ids_and_target_title_filter():
    first = dict(idx=8, is_supporting=True, title="River")
    second = dict(idx=2, is_supporting=True, title="North Shore")
    record = dict(question="Which shore?", paragraphs=[second, first],
                  question_decomposition=[dict(paragraph_support_idx=i) for i in (8, 2)])
    assert _hops(record) == (first, second)
    assert _hops(dict(record, question="Is NORTH  SHORE nearby?")) is None
    assert _hops(dict(record, question_decomposition=record["question_decomposition"][:1]*2)) is None


def test_original_bytes_and_shared_rank_budget(tmp_path):
    data = {sha256(raw).hexdigest()+".txt": raw for raw in
            (b"Origin\nOne common fact", b"West\n"+b"blue "*270, b"East\ngreen trees")}
    lead, a, b = data
    _, _, _, pointers = build_bank(data, tmp_path)
    assert pointers[a].byte_end == len(data[a])
    rows = controls([(data, lead, ("blue", "green"), (a, b))])
    assert [r["question_hit"] for r in rows] == [1, 1]
    assert sum(r["lead_hit"] for r in rows) == 1
    assert rows[0]["question_bytes"] == len(data[lead]) + len(data[a])
    with pytest.raises(ValueError, match="source identity"):
        build_bank({a: data[b]}, tmp_path)


def test_public_receipt():
    with (Path(__file__).parents[1]/"benchmarks/native_shared_lead.csv").open() as f:
        rows = [{k: int(v) for k, v in r.items()} for r in csv.DictReader(f)]
    assert [(r["bank"], r["question"]) for r in rows] == list(divmod(i, 2) for i in range(78))
    assert sum(r["sources"] for r in rows[::2]) == 1333
    for prefix, hits, pairs in (("question", 11, 1), ("lead", 6, 0), ("both", 9, 0)):
        values = [r[prefix+"_hit"] for r in rows]
        assert sum(values) == hits
        assert sum(a*b for a, b in zip(values[::2], values[1::2])) == pairs
        assert all(0 < r[prefix+"_bytes"] <= 4096 for r in rows)


@pytest.mark.parametrize("reverse", (True, False))
def test_order_and_cleanup_on_writer_interruption(reverse):
    from types import SimpleNamespace
    from atlas.custody import Pin, Publication

    data = {sha256(raw).hexdigest()+".txt": raw for raw in (b"one", b"two", b"three")}
    visited = []

    def load(docs, binding, ranking_names):
        binding.validate()
        assert list(ranking_names) == sorted(data, reverse=reverse)
        assert docs == [data[k].decode() for k in ranking_names]
        visited.append("writer")
        raise RuntimeError("interrupted")

    session = SimpleNamespace(_worlds=Publication(Pin(0, 0, None)), _slot_only_limit=8192,
                              _load=load, invalidate=lambda: visited.append("invalidate"))
    with pytest.raises(RuntimeError, match="interrupted"):
        collect(session, data, next(iter(data)), ("a", "b"), reverse=reverse, before=None)
    assert visited == ["writer", "invalidate"]
