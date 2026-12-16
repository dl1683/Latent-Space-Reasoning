import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.sparse import csr_matrix

from atlas.benchmarks.portable_competition import ceiling, weights


def test_other_sources_change_pointer_priority_without_changing_edges():
    links = csr_matrix(([2., 1., 9.], [3, 2, 3], [0, 2, 3, 3, 3]), shape=(4, 4))
    result = weights(links)
    assert result.indices.tolist() == [3, 2, 3]
    assert result.data[0] < result.data[1]
    assert links.data.tolist() == [2., 1., 9.]
    rows = np.eye(4, 4096, dtype=np.float32)
    rows[3] = rows[0]
    assert weights(links, rows, compete=False).data[0] > links.data[0]


def test_bound_allows_skipping_and_enforces_tail_budget():
    table = SimpleNamespace(neighbors=lambda i: [[6, 7], [8]][i])
    sizes = [1]*8 + [2]
    plan = list(range(6))
    assert ceiling(plan, sizes, table, plan, {4, 7})
    assert ceiling(plan, sizes, table, plan, {8})
    assert not ceiling(plan, sizes, table, plan, {6, 7})
    assert not ceiling(plan, sizes, table, plan, {6, 8})
    assert not ceiling(plan, sizes, table, plan, {5, 7})


def test_competition_respects_per_question_controls():
    root = Path(__file__).resolve().parents[1]/"benchmarks"
    with (root/"portable_competition.csv").open() as new, (root/"portable_pointer_prose.csv").open() as old:
        for r, p in zip(csv.DictReader(new), csv.DictReader(old), strict=True):
            assert (r["panel"], r["ordinal"]) == (p["panel"], p["ordinal"])
            for k in ("full", "bytes", "calls", "new_hits"):
                assert r["raw8_"+k] == r["base8_"+k] == p["matched8_"+k]
                for arm in ("local", "graph", "joint", "shuffled"):
                    assert r[arm+"4_"+k] == r["base4_"+k]
                    if k in ("calls", "bytes"):
                        assert int(r[arm+"8_"+k]) <= int(r["base8_"+k])
            for arm in ("base", "local", "graph", "joint", "shuffled"):
                assert int(r[arm+"8_full"]) <= int(r["reachable"])
