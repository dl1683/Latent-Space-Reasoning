import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from atlas.benchmarks.native_plan_packet import Packet
from atlas.benchmarks.native_plan_residual import choose
from atlas.benchmarks.native_plan_schedule import schedule


def test_order_and_fallback_invariants():
    original = [0, 1, 2, 3, 4, 5]
    packet = Packet.build(original, [0, 1, 2, 3, 6, 7], [1]*10,
                          [[6, 8], [7, 9], [], []].__getitem__)
    pointers = tuple(SimpleNamespace(source_id=str(i), byte_start=0, byte_end=1) for i in range(10))
    menu = packet.expand(pointers)
    sub = schedule(packet, menu, limit=2)
    assert sub.first == (6, 4)
    assert packet.baseline in sub.plans and packet.resolve([]) in sub.plans
    assert set(sub.plans) == {p for p in menu.plans if p[4] in (6, 4)}
    full = schedule(packet, menu)
    assert full.plans == menu.plans
    assert packet.resolve([6, 7]) in full.plans and packet.resolve([7, 6]) in full.plans
    true = list(full.transitions())
    swapped = list(full.transitions(swap=True))
    assert all(x == y == i != j and a == b
               for (x, y, a), (i, j, b) in zip(true, swapped, strict=True))
    assert {x for x, _, _ in true} == {j for _, j, _ in swapped}
    rows = np.eye(10, 4096, dtype=np.float32)
    results, ids = choose(full, rows[6], lambda ix: rows[ix])
    assert ids == list(range(4, 10))
    for p in results.values():
        assert packet.resolve(packet.action_for(p)) == p


def test_no_remaining_reads():
    packet = Packet.build([0], [0], [1], lambda _: [])
    sub = schedule(packet, packet.expand((SimpleNamespace(source_id="x", byte_start=0, byte_end=1),)))
    assert not sub.first
    with pytest.raises(ValueError):
        list(sub.transitions(swap=True))
    choices, ids = choose(sub, None, None)
    assert set(choices.values()) == {(0,)} and ids == []


def test_cached_results_against_original_packets():
    def load(name):
        path = Path(__file__).resolve().parents[1]/"benchmarks"/f"native_plan_{name}.csv"
        with path.open() as f:
            return {(r["panel"], r["ordinal"]): r for r in csv.DictReader(f)}

    base, sched, residual = map(load, ("menu", "schedule", "residual"))
    assert base.keys() == sched.keys() == residual.keys() and len(base) == 560
    for key, old in base.items():
        r, seen = sched[key], residual[key]
        assert (r["plans"], r["bound"]) == (old["plans"], old["reachable"])
        assert int(r["states"]) <= int(r["first"]) <= int(old["vectors"])
        for field in ("plans", "bound", "states"):
            values = [int(r[f"k{k}_{field}"]) for k in (2, 4, 8, 16, 32, 64)] + [int(r[field])]
            assert values == sorted(values)
        assert seen["states"] == r["k8_states"]
        if int(seen["states"]) < 2:
            assert seen["swap_changed"] == "0"
        for arm in ("fixed", "residual", "swap"):
            assert int(seen[arm+"_calls"]) <= int(old["base_calls"])
            assert int(seen[arm+"_bytes"]) <= int(old["base_bytes"])
            assert int(seen[arm+"_full"]) <= int(r["k8_bound"])
