from collections import Counter

import numpy as np
import pytest
import torch

from atlas.benchmarks.embedding_context_rows import route_slots
from atlas.benchmarks.embedding_shipping import FROZEN, world
from atlas.benchmarks.embedding_shipping_replay import edge_ranks, grade, replay


def test_public_shipping_worlds():
    seen = set()
    for seed in FROZEN:
        data, cases = world(seed)
        assert len(data) == 24 and list(data) == sorted(data)
        assert not seen.intersection(data)
        seen.update(data)
        assert len(cases) == 16
        assert Counter(k for _, gold, _ in cases for k in gold) == {
            k: 1 if v.startswith(b"Dispatch") else 2 for k, v in data.items()}
        for i in range(0, 16, 2):
            _, pair, depot = cases[i]
            _, triple, city = cases[i+1]
            assert len(pair) == 2 and pair < triple and len(triple) == 3
            assert depot.encode() in next(data[p] for p in pair if data[p].startswith(b"Berthing"))
            last = data[next(iter(triple - pair))]
            assert depot.encode() in last and city.encode() in last


def test_shuffled_control_reassigns_before_exclusion():
    c = torch.eye(9)
    j = c + c.roll(1, 0)
    sources = tuple(range(9))
    ids, scores = route_slots(c, j, sources, mode="shuffled")
    perm = np.random.default_rng(42).permutation(9)
    for i in range(9):
        target = int(np.flatnonzero(perm == (i + 1) % 9)[0])
        assert ids[i, 0] == (9 if target == i else target)
        assert scores[i, 0] == int(target != i)


def test_shipping_replay_requires_parity_and_grades_verified_evidence():
    arrays = dict(digest=FROZEN[17], parity=np.array([1., .9]), docs=np.eye(24, dtype=np.float32),
                  q=np.eye(24, dtype=np.float32)[:16])
    for view in ("merged", "forward", "reverse"):
        arrays[view] = arrays["docs"]
    inputs = {}
    with pytest.raises(ValueError, match="endpoint"):
        replay(17, arrays, inputs)
    arrays["parity"][:] = 1.
    traces, _, overlap, _ = replay(17, arrays, inputs)
    assert len(traces) == 16 and overlap == 0
    assert all(len(passages) == 8 for _, passages in inputs.values())
    results = grade(traces, dict.fromkeys(inputs, "UNKNOWN"))
    assert len(results) == 8
    assert results["center"]["complete"] == results["merged"]["complete"]
    assert results["native"]["gain"] == results["native"]["loss"] == 0
    assert results["center"]["exact"] == results["center"]["grounded"] == 0
    assert len(edge_ranks(17, arrays)) == 24
