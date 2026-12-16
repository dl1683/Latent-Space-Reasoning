import csv
from pathlib import Path

import numpy as np
import pytest

from atlas.benchmarks.portable_subspace import Subspace, build


def test_pinned_projection_and_partial_gather():
    rng = np.random.default_rng(51)
    rows = rng.standard_normal((280, 4096), dtype=np.float32)
    pin = "ad"*32
    blob, digest = build(rows, bank_digest=pin)
    index = Subspace(blob, digest=digest, bank_digest=pin)
    with pytest.raises(ValueError):
        Subspace(blob, digest=digest, bank_digest="ff"*32)
    with pytest.raises(ValueError):
        Subspace(blob[:-1], digest=digest, bank_digest=pin)
    query = rows[74]
    order = index.order(query)
    assert order[0] == 74
    calls = []

    def gather(ids):
        calls.append(ids.tolist())
        return rows[ids]

    reranked = index.rerank(query, gather, keep_tail=True)
    assert calls == [order[:32].tolist()]
    assert set(reranked[:32]) == set(order[:32])
    np.testing.assert_array_equal(reranked[32:], order[32:])
    np.testing.assert_array_equal(index.rerank(query, gather), reranked[:32])
    with pytest.raises(ValueError):
        index.rerank(query, lambda ids: rows[ids[:-1]])
    with pytest.raises(ValueError):
        index.order(np.zeros(4096))


def test_replay_preserves_transfer_controls_and_candidate_sets():
    root = Path(__file__).resolve().parents[1]/"benchmarks"
    with (root/"portable_subspace.csv").open() as new, (root/"portable_transfer.csv").open() as old:
        for r, ref in zip(csv.DictReader(new), csv.DictReader(old), strict=True):
            assert all(r[k] == ref[k] for k in ref.keys() & r.keys())
            assert r["resume_pool"] == r["mixed_pool"]
            assert r["fixed_resume_pool"] == r["codes_pool"]
            assert r["resume_lead"] == r["rerank32_lead"]
            for arm in ("mixed", "random", "prose", "uncentered", "resume", "rerank32", "fixed_resume"):
                assert int(r[arm+"_calls"]) <= 8
                assert int(r[arm+"_bytes"]) <= 4096
                assert int(r[arm+"_full"]) <= int(r[arm+"_pool"]) <= 1-int(r["changed_target"])
