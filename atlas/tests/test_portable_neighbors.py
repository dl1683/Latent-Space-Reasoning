import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.sparse import csr_matrix

from atlas.benchmarks.portable_neighbors import contextualize, diagnose, interleave, nearest, ordered_links, seed_bounds


def test_alternate_seeds_can_expose_new_sources_without_extra_reads():
    table = SimpleNamespace(neighbors=lambda i: iter([[4], [5], [6, 8], [7]][i]))
    plan = list(range(6))
    assert seed_bounds(plan, [1]*9, table, plan, {6, 7}) == (1, 1)
    assert seed_bounds(plan, [1]*9, table, plan, {8, 7}) == (0, 1)
    assert seed_bounds(plan, [1]*9, table, plan, {6, 8}) == (0, 0)
    assert seed_bounds(plan, [1]*8+[2], table, plan, {8, 7}) == (0, 0)


def test_new_neighbors_can_come_from_shared_context():
    x = np.eye(36, dtype=np.float32)
    graph = csr_matrix(([1., 1.], ([0, 35], [34, 34])), shape=(36, 36))
    assert 35 not in nearest(x)[0]
    mixed = contextualize(x, graph)
    assert np.array_equal(mixed[1:35], x[1:35])
    ids = nearest(mixed, block=5)
    assert ids[0, :2].tolist() == [34, 35]
    assert np.array_equal(ids, nearest(mixed, block=36))
    assert all(i not in row and len(set(row)) == 32 for i, row in enumerate(ids))
    assert np.array_equal(ordered_links(ids).indices, ids.ravel())


def test_interleaving_short_rows_duplicates_and_cancellation():
    x = np.array([[1., 0.], [-1., 0.], [0., 1.], [0., -1.]])
    links = csr_matrix(([1.], ([0], [1])), shape=(4, 4))
    assert np.array_equal(contextualize(x, links), x)
    table = SimpleNamespace(neighbors=lambda i: iter([3, 2] if i == 0 else []))
    ids = nearest(x)
    mixed = interleave(table, ids)
    assert mixed[0].tolist() == [3, 2, 1]
    assert np.array_equal(mixed[1:], ids[1:])


def test_neighbor_replay_preserves_budget_and_hindsight_bound():
    root = Path(__file__).resolve().parents[1]/"benchmarks"
    with (root/"portable_neighbors.csv").open() as new, (root/"portable_incoming.csv").open() as costs:
        from collections import Counter
        counts = Counter(diagnose(csv.DictReader(new), csv.DictReader(costs), "mix_joint"))
        assert counts == dict(budget=36, absent=12, selection=31, complete=481)
    with (root/"portable_neighbors.csv").open() as new, (root/"portable_competition.csv").open() as old:
        for r, p in zip(csv.DictReader(new), csv.DictReader(old), strict=True):
            assert (r["panel"], r["ordinal"]) == (p["panel"], p["ordinal"])
            assert r["raw_reachable"] == p["reachable"]
            for name in ("raw", "mix_dense", "mix_joint"):
                assert int(r[name+"8_full"]) <= int(r[name+"_seed_switch"]) <= int(r[name+"_seed_bound"])
                assert int(r[name+"_reachable"]) <= int(r[name+"_seed_bound"])
            for metric in ("full", "calls", "bytes", "new_hits"):
                assert r["raw8_"+metric] == p["base8_"+metric]
            for key in ("raw", "dense", "joint", "shuffled", "mix_dense", "mix_joint", "mix_shuffled"):
                assert int(r[key+"8_full"]) <= int(r[key+"_reachable"]) <= int(r[key+"_available"])
                for metric in ("calls", "bytes"):
                    assert int(r[key+"8_"+metric]) <= int(r["base8_"+metric])
                for metric in ("full", "calls", "bytes", "new_hits"):
                    assert r[key+"4_"+metric] == r["base4_"+metric]
