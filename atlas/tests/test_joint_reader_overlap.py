import numpy as np
import pytest

from atlas.benchmarks.joint_reader_overlap import rankings, replay, uncommon


def test_frequency_counts_sources_and_includes_boundary():
    rows = ["common boundary rare rare rare rare rare"] + ["common boundary"]*3 + ["common"]
    assert uncommon(rows)[0] == {"boundary", "rare"}


def test_diagnostic_orders_exclude_first_and_use_previous_control():
    matrix = np.eye(10, dtype=np.float32)
    query = matrix[0]+matrix[9]
    orders = rankings(matrix, query, 0, 8)
    assert all(len(ids) == len(set(ids)) == 7 and 0 not in ids for ids in orders.values())
    assert orders["query"][0] == orders["residual"][0] == 9
    assert orders["shuffled"][0] == 8


def test_overlap_flags_and_labels_do_not_set_lead():
    texts = [b"copper lighthouse", b"silver lighthouse", b"maple", b"walnut", b"oak"]
    x = np.random.default_rng(93).normal(size=(5, 4096))
    bank = texts, x, None, x[:2], [{0, 1}, {0, 2}]
    questions = {"test": ["copper", "maple"]}
    rows = list(replay({"test": bank}, questions))
    assert sorted((r["shared"], r["direct"]) for r in rows) == [(0, 0), (0, 1), (1, 0), (1, 1)]
    assert sum(r["first"] for r in rows) == 1
    assert all(r["good_lead"] == (r["ordinal"] == 0) for r in rows)
    with pytest.raises(ValueError, match="duplicate"):
        list(replay({"test": bank, "other": bank}, questions))
