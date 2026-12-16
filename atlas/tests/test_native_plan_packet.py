import csv
from itertools import permutations
from pathlib import Path
from types import SimpleNamespace

import pytest

from atlas.benchmarks.native_plan_packet import Packet


def sample():
    original = [0, 1, 2, 3, 4, 5, 6]
    baseline = [0, 1, 2, 3, 7, 8, 4]
    sizes = [10]*12
    sizes[10] = 25
    sizes[11] = 31
    links = [[1, 7, 9, 10, 11], [8, 7], [9], []]
    packet = Packet.build(original, baseline, sizes, links.__getitem__)
    return packet, tuple(SimpleNamespace(source_id=str(i), byte_start=0, byte_end=n)
                         for i, n in enumerate(sizes))


def test_action_language_matches_exhaustive_enumeration():
    host, pointers = sample()
    received = Packet.decode(host.encode())
    assert host == received
    assert received.resolve("base") == host.baseline
    assert received.resolve([]) == host.original
    assert received.resolve([7, 9]) == (0, 1, 2, 3, 7, 9, 4)
    assert received.resolve([10]) == (0, 1, 2, 3, 10)
    actions = {host.baseline, host.original}
    for length in (1, 2):
        for action in permutations(range(7, 12), length):
            try:
                actions.add(host.resolve(action))
            except ValueError:
                pass
    assert actions == set(received.expand(pointers).plans)


def test_reject_unaffordable_invalid_and_same_branch_actions():
    packet, pointers = sample()
    for action in ([7, 7], [0], [123], [True], [8, 10], [11], [8, 9, 10], "unknown"):
        with pytest.raises(ValueError):
            packet.resolve(action)
    with pytest.raises(ValueError):
        packet.expand(pointers[:-1])
    with pytest.raises(ValueError):
        Packet.decode(packet.encode().replace(b'"v":1', b'"v":2'))
    exclusive = Packet.build([0, 1, 2, 3, 4, 5], [0, 1, 2, 3, 4, 5], [1]*6,
                             lambda i: [4, 5] if i == 0 else [])
    with pytest.raises(ValueError):
        exclusive.resolve([4, 5])


def test_short_prefix_only_allows_original():
    plan = [2, 1, 0]
    packet = Packet.build(plan, plan, [1]*5, lambda _: [3, 4])
    assert packet.resolve([]) == packet.resolve("base") == tuple(plan)
    with pytest.raises(ValueError):
        packet.resolve([3])


def test_depth_curve_matches_full_menu():
    root = Path(__file__).resolve().parents[1]/"benchmarks"
    with (root/"native_plan_packet.csv").open() as new, (root/"native_plan_menu.csv").open() as old:
        for r, p in zip(csv.DictReader(new), csv.DictReader(old), strict=True):
            assert (r["panel"], r["ordinal"]) == (p["panel"], p["ordinal"])
            assert r["d32_plans"] == p["plans"] and r["d32_bound"] == p["reachable"]
            assert int(r["d0_bound"]) >= int(p["base_full"])
            for name in ("plans", "bound", "bytes"):
                values = [int(r[f"d{d}_{name}"]) for d in (0, 1, 2, 4, 8, 16, 32)]
                assert values == sorted(values)
