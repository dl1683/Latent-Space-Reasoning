import csv
from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from atlas.benchmarks.portable_directory import Directory, build_additive
from atlas.benchmarks.portable_residual import Refinement, export


def test_revise_without_prior_dense_rows():
    rows = np.random.default_rng(27).standard_normal((5, 4096), dtype=np.float32)
    old = ("a", "b", "c")
    old_pin, new_pin = "aa"*32, "bb"*32
    raw, digest = build_additive(rows[:3], csr_matrix((3, 3)), row_keys=old, bank_digest=old_pin, fixed=True)
    directory = Directory(raw, digest=digest, bank_digest=old_pin)
    blob, receipt = export(directory, rows[:3], bank_digest=old_pin, residual=False)
    store = Refinement(directory, blob, digest=receipt)
    for ids in ([4, 1, 3], [2, 0], [4, 3], [3, 1, 0, 2]):
        keys = tuple("abcde"[i] for i in ids)
        graph = csr_matrix((len(ids), len(ids)))
        added = {k: rows[i] for k, i in zip(keys, ids) if k not in old}
        updated, refined = store.revise(added, graph, prior_keys=old, removed=set(old)-set(keys),
                                        row_keys=keys, bank_digest=new_pin)
        assert updated == build_additive(rows[ids], graph, row_keys=keys, bank_digest=new_pin, fixed=True)
        current = Directory(updated[0], digest=updated[1], bank_digest=new_pin)
        assert refined == export(current, rows[ids], bank_digest=new_pin, residual=False)
        with pytest.raises(ValueError):
            Refinement(current, blob, digest=receipt)
    with pytest.raises(ValueError, match="prior key order"):
        store.revise({}, csr_matrix((2, 2)), prior_keys=old[::-1], removed=["a"],
                     row_keys=old[1:], bank_digest=new_pin)
    with pytest.raises(ValueError):
        store.revise({"a": rows[4]}, csr_matrix((3, 3)), prior_keys=old, removed=["a"],
                     row_keys=old, bank_digest=new_pin)


def test_edited_costs_and_no_intervention_before_change():
    path = Path(__file__).resolve().parents[1]/"benchmarks"/"portable_revision.csv"
    with path.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 192
    for a, b in zip(rows[:96], rows[96:], strict=True):
        assert a["ordinal"] == b["ordinal"] and a["changed"] == b["changed"]
        assert (a["edited"], b["edited"]) == ("0", "1")
        for k in ("full", "other", "calls", "bytes"):
            assert a["current_"+k] == a["stale_"+k]
        for r in (a, b):
            for arm in ("current", "stale"):
                assert int(r[arm+"_calls"]) <= int(r["base_calls"]) <= 8
                assert int(r[arm+"_bytes"]) <= int(r["base_bytes"]) <= 4096
