"""Offline co-evolution review aid; no model calls, fit, or panel loading.

The frozen reader ranks each query by d_i + .15*tanh(h_i). Even arbitrary
independent residuals cannot escape the corresponding score intervals. Given
inclusive intervals, best_set_rank is exact for the relaxed *single ranking*
problem. RRF bounds are conservative because ranks are jointly dependent.
Neither result is a prediction of learned retrieval or answer quality.
"""
from bisect import bisect_left
from itertools import product

import numpy as np


def _inputs(lo, hi, keys):
    lo, hi = np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)
    keys = tuple(keys)
    if (lo.ndim != 1 or lo.shape != hi.shape or len(lo) != len(keys)
            or not len(keys) or len(set(keys)) != len(keys)
            or not np.isfinite(lo).all() or not np.isfinite(hi).all()
            or np.any(lo > hi)):
        raise ValueError("Invalid score intervals or nonunique tie keys")
    return lo, hi, keys


def residual_intervals(dense, cap=0.15):
    """Outward-rounded intervals in the actual float32/64 score dtype."""
    x = np.asarray(dense)
    if (x.dtype not in (np.dtype('float32'), np.dtype('float64'))
            or not np.isfinite(x).all() or not np.isfinite(cap) or cap < 0):
        raise ValueError("Expected finite float scores and nonnegative cap")
    c = np.nextafter(x.dtype.type(cap), x.dtype.type(np.inf))
    lo = np.nextafter(x - c, x.dtype.type(-np.inf))
    hi = np.nextafter(x + c, x.dtype.type(np.inf))
    return lo, hi


def rank_intervals(lo, hi, keys):
    """One-based best/worst possible ranks with ascending-key tie breaks."""
    lo, hi, keys = _inputs(lo, hi, keys)
    low_order = sorted(zip(-lo, keys))
    high_order = sorted(zip(-hi, keys))
    best = [1 + bisect_left(low_order, (-h, k)) for h, k in zip(hi, keys)]
    # The row's own upper endpoint precedes its lower endpoint if unequal.
    worst = [1 + bisect_left(high_order, (-l, k)) - int(h > l)
             for l, h, k in zip(lo, hi, keys)]
    return np.asarray(best), np.asarray(worst)


def best_set_rank(lo, hi, keys, required):
    """Smallest possible top-k containing ALL required row indices.

    Move every required score to its upper bound and all others to their lower
    bound. This simultaneously maximizes each required row against outsiders.
    The returned k is exact under independently adjustable inclusive scores.
    For a shared-weight model it is only an optimistic lower bound.
    """
    lo, hi, keys = _inputs(lo, hi, keys)
    required = tuple(required)
    if (not required or len(set(required)) != len(required)
            or any(not isinstance(i, (int, np.integer)) or not 0 <= i < len(lo)
                   for i in required)):
        raise ValueError("Expected a nonempty set of valid required row indices")
    target = set(required)
    scores = np.array([hi[i] if i in target else lo[i] for i in range(len(lo))])
    order = sorted(range(len(lo)), key=lambda i: (-scores[i], keys[i]))
    return max(rank for rank, i in enumerate(order, 1) if i in target)


def rrf_intervals(per_query, keys, offset=60):
    """Conservative RRF score bounds for the LocalReader's 1/(60+rank).

    Each input is a (lower, upper) score vector for one query. Accumulation is
    outward-rounded in float64. Use best_set_rank on the returned intervals for
    an optimistic necessary top-k condition, not a sufficient condition.
    """
    keys, per_query = tuple(keys), tuple(per_query)
    if not per_query or not np.isfinite(offset) or offset < 0:
        raise ValueError("Expected at least one ranking and nonnegative offset")
    lower = np.zeros(len(keys), dtype=float)
    upper = lower.copy()
    for lo, hi in per_query:
        best, worst = rank_intervals(lo, hi, keys)
        low_vote = np.nextafter(1.0 / (offset + worst), -np.inf)
        high_vote = np.nextafter(1.0 / (offset + best), np.inf)
        lower = np.nextafter(lower + low_vote, -np.inf)
        upper = np.nextafter(upper + high_vote, np.inf)
    return lower, upper


def self_check():
    """Exhaustive tiny corner checks; these are mechanics, not a corpus result."""
    keys = ('d', 'a', 'c', 'b')
    lo, hi = np.array([0., 0., 1., 2.]), np.array([1., 2., 1., 3.])
    worlds = []
    for scores in product(*zip(lo, hi)):
        order = sorted(range(4), key=lambda i: (-scores[i], keys[i]))
        worlds.append(np.argsort(order) + 1)
    worlds = np.asarray(worlds)
    best, worst = rank_intervals(lo, hi, keys)
    assert np.array_equal(best, worlds.min(axis=0))
    assert np.array_equal(worst, worlds.max(axis=0))
    for mask in product((False, True), repeat=4):
        target = np.flatnonzero(mask)
        if len(target):
            assert best_set_rank(lo, hi, keys, target) == worlds[:, target].max(axis=1).min()
    low, high = rrf_intervals([(lo, hi), (lo, hi)], keys)
    for a, b in product(worlds, repeat=2):
        scores = 1.0 / (60 + a) + 1.0 / (60 + b)
        assert np.all(low <= scores) and np.all(scores <= high)
    for dtype in (np.float32, np.float64):
        x = np.linspace(-1, 1, 1001, dtype=dtype)
        lower, upper = residual_intervals(x)
        for z in (-100., -2., 0., 2., 100.):
            score = x + .15 * np.tanh(np.full_like(x, z))
            assert np.all(lower <= score) and np.all(score <= upper)
    print('16 rank corners, 15 required sets, 256 RRF corner pairs, 10 dtype/residual checks passed')


if __name__ == '__main__':
    self_check()
