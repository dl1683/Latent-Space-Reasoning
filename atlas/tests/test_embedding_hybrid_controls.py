import numpy as np
import pytest

from atlas.benchmarks.embedding_hybrid_controls import assess, plans, wrong_targets
from atlas.benchmarks.embedding_map_session import LocalSearch
from atlas.benchmarks.embedding_source_map import SourceMap, prepare
from atlas.engine import Atlas


def test_graph_control_preserves_origins_and_session_plan(tmp_path):
    data = {str(i): f"Lake Place {i}\nLake Place {(i + 1) % 6}".encode() for i in range(6)}
    atlas = Atlas()
    atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=tmp_path)
    rows = np.random.default_rng(27).normal(size=(6, 4096)).astype(np.float32)
    prepared = prepare(atlas, tmp_path, data, lambda texts: rows)
    banks = {mode: SourceMap(prepared, mode) for mode in ("bits", "float", "live")}
    bank = banks["bits"]
    before = bank.mentions.links.copy()
    wrong = wrong_targets(bank)
    assert (before != bank.mentions.links).nnz == 0
    assert before.nnz == 6 and before.multiply(wrong.mentions.links).nnz == 0
    assert np.array_equal(before.sum(axis=1), wrong.mentions.links.sum(axis=1))
    search = LocalSearch(bank, data)("Lake Place 1")
    arms = dict(plans(banks, prepared[2], rows[0], search, wrong))
    assert len(arms) == 13 and arms["search"] == search
    for name, model in banks.items():
        assert arms[name] == model.hybrid_plan(rows[0], search, expand=False)
        assert arms[name + "_linked"] == model.hybrid_plan(rows[0], search, rerank_links=True)
    assert arms["bits_wrong"] == wrong.hybrid_plan(rows[0], search, rerank_links=True)
    empty = SourceMap((*prepared[:3], before * 0))
    empty.mentions.links.eliminate_zeros()
    with pytest.raises(ValueError, match="two heading targets"):
        wrong_targets(empty)


def test_prefix_grade_charges_distractors_and_keeps_changed_misses():
    labels = [{"a": {(0, 3)}}, {"b": {(0, 2)}}]
    rows = [{"raw": [("z", 0, 4), ("a", 0, 3)], "bits": [("a", 0, 3)]},
            {"raw": [("b", 0, 2)], "bits": []}]
    totals, scores = assess(labels, rows, {"b"}, prefix=1)
    assert totals["changed"] == 1 and scores["bits"]["win_raw"] == 1
    assert scores["raw"]["bytes"] == 6 and scores["raw"]["irrelevant"] == 4
    assert assess(labels, rows, {"b"})[1]["raw"]["full"] == 1
    with pytest.raises(ValueError, match="inconsistent"):
        assess(labels, [rows[0], {"raw": []}], set())
