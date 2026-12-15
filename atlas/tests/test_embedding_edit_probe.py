from collections import namedtuple
from dataclasses import replace

import pytest

from atlas.benchmarks.embedding_edit_probe import capture_neighbors, compare_neighbors, locator

Pointer = namedtuple("Pointer", "source_id byte_start byte_end sha256 generation")


class RecordingRank:
    def __init__(self, pointers, order, follow=None):
        self._pointers = pointers
        self._order = order
        self._follow = follow
        self._binding = self
        self.valid = True
        self.calls = []

    def validate(self):
        if not self.valid:
            raise RuntimeError("stale")

    def neighbors(self, pointer, *, k):
        self.validate()
        assert pointer in self._pointers
        self.calls.append(pointer)
        return self._order[:k]


def fixture(generation, changed):
    a, b, c, d = (Pointer(n, 0, 10, digest, generation)
                   for n, digest in zip("abcd", ("a", changed, "c", "d")))
    pointers = (a, b, c, d)
    centered = RecordingRank(pointers, (c, d))
    joint = RecordingRank(pointers, (b, c) if generation == 2 else (c, d), centered)
    return joint, locator(a), locator(b)


def test_capture_edit_uses_current_pointers_and_distinguishes_churn():
    old, anchor, retired = fixture(1, "old")
    new, _, introduced = fixture(2, "new")
    before = capture_neighbors(old, (anchor,), k=2)
    old.valid = False
    after = capture_neighbors(new, (anchor,), k=2)
    joint, centered = compare_neighbors(before, after, edited_sources=("b",))
    assert joint["introduced"] == (introduced,)
    assert joint["retired"] == ()  # old b was not in top k
    assert joint["edited_shifts"] == ((introduced, None, 1),)
    assert len(joint["collateral_shifts"]) == 2
    assert centered["edited_shifts"] == centered["collateral_shifts"] == ()
    assert new.calls[0].generation == 2
    with pytest.raises(RuntimeError, match="stale"):
        capture_neighbors(old, (anchor,), k=2)
    with pytest.raises(ValueError, match="undeclared"):
        compare_neighbors(before, after, edited_sources=("d",))
    with pytest.raises(ValueError, match="edited anchor"):
        compare_neighbors(before, after, edited_sources=("a", "b"))
    with pytest.raises(ValueError, match="same anchors"):
        compare_neighbors(before, replace(after, k=3), edited_sources=("b",))


def test_retired_neighbor_and_missing_anchor_are_not_silently_dropped():
    old, anchor, retired = fixture(1, "old")
    old._order = (old._pointers[1], old._pointers[2])
    new, _, introduced = fixture(2, "new")
    before = capture_neighbors(old, (anchor,), k=2)
    after = capture_neighbors(new, (anchor,), k=2)
    joint, _ = compare_neighbors(before, after, edited_sources=("b",))
    assert joint["retired"] == (retired,)
    assert joint["introduced"] == (introduced,)
    with pytest.raises(ValueError, match="current anchor"):
        capture_neighbors(new, (retired,), k=2)
    with pytest.raises(ValueError, match="distinct"):
        capture_neighbors(new, (anchor, anchor), k=2)
