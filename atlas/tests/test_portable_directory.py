from hashlib import sha256

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from atlas.benchmarks.portable_directory import Directory, build


def test_directory_boundaries_and_full_row_budget():
    rows = np.random.default_rng(9).normal(size=(180, 4096)).astype(np.float32)
    graph = csr_matrix(([1], ([3], [179])), shape=(180, 180))
    bank = sha256(rows.tobytes()).hexdigest()
    blob, digest = build(rows, graph, bank_digest=bank)
    with pytest.raises(ValueError, match="digest"):
        Directory(blob[:-1], digest=digest, bank_digest=bank)
    with pytest.raises(ValueError, match="bank"):
        Directory(blob, digest=digest, bank_digest="0"*64)
    directory = Directory(blob, digest=digest, bank_digest=bank)
    seen = []

    def gather(ids):
        seen.extend(ids)
        return rows[ids]

    ranking = directory.route(rows[3], gather)
    assert len(seen) == len(set(seen)) == 128
    assert ranking[0] == 3 and 179 in ranking
    assert directory.plan(ranking, [100]*180, limit=2) == [3, 179]
    assert directory.plan(ranking, [100]*180, max_bytes=99) == []
    assert directory.plan(ranking, [100]*180, max_bytes=199) == [3]
    with pytest.raises(ValueError, match="gather"):
        directory.route(rows[3], lambda _: rows[:1])


def test_small_identical_bank_stable_ties_and_budget_skips():
    rows = np.ones((4, 4096), dtype=np.float32)
    graph = csr_matrix((4, 4))
    blob, digest = build(rows, graph, bank_digest="a"*64)
    index = Directory(blob, digest=digest, bank_digest="a"*64)
    ranked = index.route(rows[0], lambda ids: rows[ids])
    assert ranked.tolist() == [0, 1, 2, 3]
    assert index.plan(ranked, [6, 2, 8, 3], max_bytes=5) == [1, 3]
    with pytest.raises(ValueError):
        index.order(np.zeros(4096))
