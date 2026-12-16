import csv
from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from atlas.benchmarks.portable_incoming import context, opportunity, propose


def test_incoming_view_uses_predecessors_without_own_row():
    rows = np.eye(4, 4096, dtype=np.float32)
    edges = csr_matrix(([1., 2.], ([0, 1], [2, 2])), shape=(4, 4))
    values = context(rows, edges)
    np.testing.assert_allclose(values[2], (rows[0]+2*rows[1])/np.sqrt(5), rtol=1e-6)
    np.testing.assert_array_equal(values[[0, 1, 3]], rows[[0, 1, 3]])
    with pytest.raises(ValueError):
        context(rows, csr_matrix(np.eye(4)))


def test_prefix_cost_and_indirect_evidence_are_separate():
    sizes = [100, 200, 100, 150, 201, 80]
    plan = [0, 1, 2, 3]
    edges = csr_matrix(([1., 1.], ([0, 4], [4, 0])), shape=(6, 6))
    assert opportunity(plan, {4, 5}, sizes, edges, 2) == dict(
        left=2, indirect=1, call_gap=0, byte_gap=31, possible=1)
    assert opportunity(plan, {4, 5}, sizes, edges, 3)["call_gap"] == 1
    assert propose(plan, sizes, [4, 5], protect=2) == [0, 1, 4]
    assert propose(plan, sizes, [4, 5], protect=2, exclude={4}) == [0, 1, 5, 2]
    assert propose(plan, sizes, [4]) == plan


def test_ceilings_decrease_and_bound_each_verified_policy():
    root = Path(__file__).resolve().parents[1] / "benchmarks"
    with (root/"portable_incoming.csv").open() as six, (root/"portable_incoming_pair.csv").open() as two:
        for late, early in zip(csv.DictReader(six), csv.DictReader(two), strict=True):
            assert all(late[k] == early[k] for k in ("panel", "ordinal", "base_full", "base_bytes"))
            ceiling = [int(late[f"p{n}_possible"]) for n in range(7)]
            fixed = [int(late[f"p{n}_byte_gap"]) + int(late[f"p{n}_call_gap"]) == 0 for n in range(7)]
            assert fixed == sorted(fixed, reverse=True)
            assert ceiling == sorted(ceiling, reverse=True)
            for n, row in ((2, early), (6, late)):
                assert fixed[n] == int(row["feasible"]) <= ceiling[n]
                for key in row:
                    if key.endswith("_full"):
                        assert int(row[key]) <= fixed[n]
                    if key.endswith(("_calls", "_bytes")):
                        assert int(row[key]) <= int(row["base_"+key.split("_")[-1]])
