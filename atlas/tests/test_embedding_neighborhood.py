from collections import namedtuple
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from atlas.benchmarks.embedding_neighborhood import neighbors, plans


def test_binary_neighbors_match_hamming_distance_and_exclude_self():
    codes = np.random.default_rng(31).integers(0, 256, (135, 512), dtype=np.uint8)
    codes[1] = codes[0]
    ids, weights = neighbors(codes)
    for i in (0, 1, 128, 134):
        distance = np.unpackbits(codes ^ codes[i], axis=1).sum(axis=1).astype(int)
        distance[i] = 4097
        expected = np.argsort(distance, kind="stable")[:32]
        np.testing.assert_array_equal(ids[i], expected)
        np.testing.assert_allclose(weights[i], np.maximum(1 - distance[expected] / 2048, 0))
    with pytest.raises(ValueError):
        neighbors(codes, len(codes))


def test_shared_plan_excludes_both_directions_and_protects_first_four():
    pointer = namedtuple("Pointer", "source_id byte_start")
    docs = [pointer(i, 0) for i in range(12)]
    links = csr_matrix(([1., 1.], ([0, 7], [6, 1])), shape=(12, 12))
    bank = SimpleNamespace(_source_pos={i: i for i in range(12)},
                           mentions=SimpleNamespace(links=links),
                           _rerank_links=lambda order, scores: order)
    ids = np.array([[9, 10]] * 4 + [[0, 1]] * 2 + [[9, 10]] * 3 + [[2, 3]] * 3)
    arms = plans(bank, docs[:6], docs[:6], docs, [], ids, np.ones_like(ids), np.arange(12))
    assert arms["shared"] == tuple(docs[:4] + [docs[8]] + docs[4:6])
    assert arms["fixed"] == arms["base"] == tuple(docs[:6])
    assert all(plan[:4] == tuple(docs[:4]) for plan in arms.values())
