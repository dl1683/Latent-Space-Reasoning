import pytest

from atlas.benchmarks.embedding_code_transfer import assess, code_panel


def test_hits_require_verified_unchanged_source_and_separate_full_read():
    data = {"a": b"1234", "b": b"abcd", "c": b"test"}
    cases = [(s, {s}) for s in data]
    rows = []
    for s in data:
        row = dict(heading={}, search={}, bm25={}, map={s: [(0, 2)]}, hybrid={s: [(0, 2), (2, 4)]})
        rows.append((row, ()))
    rows[0][0]["bm25"] = {"a": [(0, 1)]}
    rows[1][0]["heading"] = {"b": [(0, 4)]}
    totals, stats = assess(data, cases, {"b"}, rows, code_ids=set(data))
    assert stats["hybrid"]["label_first"] == 2 and stats["hybrid"]["code_first"] == 3
    assert totals["changed"] == 1 and stats["heading"]["hit"] == 0
    assert stats["map"]["hit"] == 2 and stats["map"]["whole"] == 0
    assert stats["hybrid"]["whole"] == 2 and stats["hybrid"]["beyond_lexical"] == 1
    assert stats["hybrid"]["calls"] == 6 and stats["hybrid"]["size"] == 12


def test_reject_changed_training_file(tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "data/train-00000-of-00001.parquet").write_bytes(b"other")
    with pytest.raises(ValueError, match="pinned CosQA train"):
        code_panel(tmp_path)
