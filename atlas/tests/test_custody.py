"""Publication pins: a read is answered from one live generation or not at all."""
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import numpy as np
import pytest

from atlas.custody import Pin, Publication
from atlas.snapshot import _topk_dot_indices


def test_withdrawal_during_a_read_retries_on_the_new_pin():
    old = Pin(0, 0, ("bridge", "target"))
    p, calls = Publication(old), []

    def route(pin):
        calls.append(pin.version)
        if pin is old:
            assert p.publish(pin, Pin(0, 1, ("target",)))
        return pin.payload

    r = p.read(route)
    assert (calls, r.value, r.version, r.attempts, r.partial) == ([0, 1], ("target",), 1, 2, False)
    assert old.payload == ("bridge", "target")


def test_repeated_churn_abstains():
    p = Publication(Pin(0, 0, ("a",)))
    r = p.read(lambda pin: p.publish(pin, Pin(0, pin.version + 1, ())) and "must not escape")
    assert (r.version, r.value, r.partial, r.attempts) == (2, None, True, 2)


def test_stale_writer_and_version_rules():
    old = Pin(0, 0, ())
    p = Publication(old)
    assert not p.publish(Pin(0, 0, ()), Pin(0, 1, ("x",)))  # equal value, different identity
    assert p.publish(old, Pin(1, 1, ("a",)))
    assert not p.publish(old, Pin(0, 1, ("b",)))
    for replacement in (Pin(1, 1, ()), Pin(0, 2, ()), Pin(3, 2, ())):
        with pytest.raises(ValueError):
            p.publish(p.head(), replacement)
    assert p.head().payload == ("a",)


def test_concurrent_writers_commit_exactly_one():
    old, barrier = Pin(0, 0, ()), Barrier(2)
    p = Publication(old)

    def write(value):
        barrier.wait(timeout=5)
        return p.publish(old, Pin(0, 1, (value,)))

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(write, "ab")) == [False, True]
    assert p.head().version == 1


def test_topk_cutoff_ties_do_not_depend_on_block_size():
    Q, Z = np.ones((2, 1)), np.array([[5.0], [4], [4], [4], [3], [2], [4], [1], [4], [0], [4]])
    for col_block in (2, 3, 7, 64):
        idx, scores = _topk_dot_indices(Q, Z, 5, col_block=col_block)
        np.testing.assert_array_equal(idx, [[0, 1, 2, 3, 6]] * 2)
        np.testing.assert_array_equal(scores, np.take_along_axis(Q @ Z.T, idx, axis=1))
