import csv
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from atlas.benchmarks.portable_parallel import choose, options, question_options, reachable, sketch


def test_conditioning_preserves_prefix_and_gathers_union_once():
    rows = np.eye(7, 4096, dtype=np.float32)
    graph = csr_matrix(([1., .8, 1., .8], ([0, 0, 1, 1], [2, 3, 2, 4])), shape=(7, 7))
    calls = []

    def gather(ids):
        calls.append(ids.tolist())
        return rows[ids]

    plan, sizes = [0, 1, 5, 6], [1]*7
    choices = question_options(plan, sizes, graph, gather, rows[3]+rows[4], rows[2]+rows[4])
    assert calls == [[2, 3, 4]]
    arms = choose(plan, sizes, choices, full=False)
    for name in ("query", "composed"):
        assert arms[name] == [0, 1, 3, 4]
        assert arms["wrong_"+name] == [0, 1, 2, 4]
    assert arms["rank"] == [0, 1, 2, 4]
    choices[-1]["composed"][:] = -np.inf
    assert choose(plan, sizes, choices, full=False)["composed"] == plan


def test_conditioned_replay_keeps_controls_and_read_limits():
    root = Path(__file__).resolve().parents[1]/"benchmarks"
    with (root/"portable_conditioned.csv").open() as new, (root/"portable_parallel.csv").open() as old:
        for row, ref in zip(csv.DictReader(new), csv.DictReader(old), strict=True):
            assert all(row[k] == ref[k] for k in ref.keys() & row.keys())
            assert 0 <= int(row["additional_positions"]) <= 64
            for prefix, calls, size in (("matched", int(row["base_calls"]), int(row["base_bytes"])),
                                        ("cap", 8, 4096)):
                for arm in ("query", "composed", "fused", "wrong_query", "wrong_composed", "wrong_fused"):
                    key = f"{prefix}_{arm}_"
                    assert int(row[key+"calls"]) <= calls
                    assert int(row[key+"bytes"]) <= size
                    assert int(row[key+"early"]) <= int(row[key+"full"])
                    assert int(row[key+"early"]) <= int(row[prefix+"_reachable"])


def test_parallel_edges_and_budget():
    rows = np.eye(7, 4096, dtype=np.float32)
    codes = sketch(rows)
    assert codes.shape == (7, 256) and codes.dtype == np.int8
    assert np.array_equal(codes[:2], sketch(rows[:2]))
    codes = np.array([[1, 0], [0, -1], [-1, 0], [0, 1], [1, 0], [0, 1], [0, -1]], dtype=np.int8)
    graph = csr_matrix(([1., .8, 1., .8], ([0, 0, 1, 1], [2, 3, 2, 4])), shape=(7, 7))
    plan = [0, 1, 5, 6]
    sizes = [1, 1, 1, 3, 1, 1, 1]
    choices = options(plan, sizes, graph, codes, np.arange(7))
    arms = choose(plan, sizes, choices, full=False)
    assert all(p == [0, 1, 2, 4] for p in arms.values())
    assert not reachable(plan, {3, 4}, sizes, choices, full=False)
    assert reachable(plan, {3, 4}, sizes, choices, full=True)
    assert not reachable(plan, {2, 3, 4}, sizes, choices, full=True)
    assert choose(plan, sizes, None, full=True) == {}
    assert reachable(plan, {0, 5}, sizes, None, full=True)


def test_parallel_rows_match_existing_verified_reference():
    root = Path(__file__).resolve().parents[1]/"benchmarks"
    with (root/"portable_parallel.csv").open() as new, (root/"portable_pointer_prose.csv").open() as prior:
        for row, ref in zip(csv.DictReader(new), csv.DictReader(prior), strict=True):
            assert (row["panel"], row["ordinal"]) == (ref["panel"], ref["ordinal"])
            for k in ("calls", "bytes", "full"):
                assert row["base_"+k] == ref["matched8_"+k]
            for k, value in row.items():
                if k.startswith("matched_") and k.endswith(("_bytes", "_calls")):
                    assert int(value) <= int(row["base_"+k.split("_")[-1]])
                if k.endswith("_early") and not k.startswith("base_"):
                    assert int(value) <= int(row[k.split("_")[0]+"_reachable"])
