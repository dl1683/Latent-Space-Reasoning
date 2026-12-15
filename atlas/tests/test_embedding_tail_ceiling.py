from itertools import permutations

import pytest

from atlas.benchmarks.embedding_tail_ceiling import audit


def test_ceiling_matches_exhaustive_orders_with_split_support_and_joint_caps():
    trace = (("x", 0, 3), ("a", 0, 1), ("y", 0, 2),
             ("a", 1, 4), ("b", 0, 1), ("a", 0, 8))
    label = {"a": {(0, 4)}, "b": {(0, 1)}}
    caps = [(n, b) for n in range(1, 7) for b in range(1, 19)]

    def complete(order, n, budget):
        seen = set()
        for source, a, b in order[:n]:
            budget -= b - a
            if budget < 0:
                break
            seen.update((source, i) for i in range(a, b))
        return {("a", i) for i in range(4)} | {("b", 0)} <= seen

    for fixed in (0, 1, 2, 5, 6):
        report = audit([label], [trace], set(), fixed=fixed, caps=caps)
        orders = [trace[:fixed] + tail for tail in permutations(trace[fixed:])]
        for n, b in caps:
            assert report["caps"][f"{n}/{b}"] == dict(
                actual=int(complete(trace, n, b)),
                ceiling=int(any(complete(order, n, b) for order in orders)))


def test_unreachable_and_changed_remain_in_denominator():
    labels = [{s: {(0, 2)}} for s in ("a", "b", "c")]
    traces = [[("a", 0, 2), ("b", 0, 2)]] * 3
    report = audit(labels, traces, {"b"})
    assert report["questions"] == 3
    assert report["caps"]["8/3072"] == dict(actual=1, ceiling=1)
    with pytest.raises(ValueError):
        audit(labels, traces[:-1], set())
    with pytest.raises(ValueError):
        audit(labels, traces, set(), caps=((3, 5), (3, 5)))
    for trace in [[("a", 0, 3073)], [("a", 0, 1)] * 2, [("a", 0, 0)]]:
        with pytest.raises(ValueError):
            audit(labels[:1], [trace], set())


def test_matched_prefix_and_set_required_even_for_misses():
    a, b, c, d = [(s, 0, n) for n, s in enumerate("abcd", 1)]
    labels = [{"c": {(0, 1)}}, {"d": {(0, 1)}}]
    base = [(a, b, c, d)] * 2
    alt = [(a, b, d, c)] * 2
    result = audit(labels, base, set(), challenger=alt, caps=((3, 6), (3, 7)))
    assert result["caps"]["3/6"] == dict(actual=1, challenger=0, wins=0, losses=1, ceiling=1)
    assert result["caps"]["3/7"] == dict(actual=1, challenger=1, wins=1, losses=1, ceiling=2)
    for bad in [(a, c, b, d), (a, b, c), (a, b, c, c)]:
        with pytest.raises(ValueError, match="matching prefix"):
            audit(labels, base, {"c", "d"}, challenger=[bad] * 2)
