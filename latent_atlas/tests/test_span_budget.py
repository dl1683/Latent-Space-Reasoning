import itertools
import random

import pytest

from latent_atlas.span_budget import minimum_span_opens


def test_fragmentation_and_gaps():
    gold = [("a", 1, 9), ("b", 0, 3)]
    windows = [("a", 0, 4), ("a", 4, 8), ("a", 8, 12), ("b", 0, 3)]
    assert minimum_span_opens(gold, windows) == 4
    assert minimum_span_opens(gold, windows[:1] + windows[2:]) is None
    assert minimum_span_opens(gold, windows + [("a", 1, 9)]) == 2


def test_disjoint_targets_and_duplicate_windows():
    gold = [("a", 0, 2), ("a", 5, 6), ("a", 1, 3)]
    assert minimum_span_opens(gold, [("a", 0, 6)] * 2) == 1
    assert minimum_span_opens([], []) == 0
    with pytest.raises(ValueError):
        minimum_span_opens([("a", 0, 0)], [])


def test_greedy_matches_exhaustive_subset_search():
    rng = random.Random(20261202)

    def sample():
        start = rng.randrange(7)
        return rng.choice(("a", "b")), start, rng.randrange(start + 1, 9)

    def byte_set(spans):
        return {(s, i) for s, a, b in spans for i in range(a, b)}

    for _ in range(2000):
        gold = [sample() for _ in range(rng.randrange(5))]
        windows = [sample() for _ in range(rng.randrange(9))]
        required = byte_set(gold)
        exact = next((k for k in range(len(windows) + 1)
                      if any(required <= byte_set(subset)
                             for subset in itertools.combinations(windows, k))), None)
        assert minimum_span_opens(gold, windows) == exact
