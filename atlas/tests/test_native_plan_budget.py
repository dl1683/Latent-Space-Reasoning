import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from atlas.benchmarks.native_plan_budget import restrict, select
from atlas.benchmarks.native_plan_packet import Packet
from atlas.benchmarks.native_plan_schedule import schedule


def test_limit_charges_only_uncached_positions_and_keeps_actions():
    original = [0, 1, 2, 3, 4, 5]
    packet = Packet.build(original, [0, 1, 2, 3, 6, 7], [1]*10,
                          [[6, 8], [7, 9], [], []].__getitem__)
    pointers = tuple(SimpleNamespace(source_id=str(i), byte_start=0, byte_end=1) for i in range(10))
    full = schedule(packet, packet.expand(pointers))
    with pytest.raises(ValueError, match="fallback"):
        restrict(packet, full, original, cap=1)
    small, ids = restrict(packet, full, original, cap=2)
    assert ids == (6, 7)
    assert small.plans[0] == packet.baseline and packet.resolve([]) in small.plans
    assert small.plans == tuple(p for p in full.plans if max(p) < 8)
    assert all(x < 8 and max(ys) < 8 for x, _, ys in small.transitions())
    other, ids = restrict(packet, full, original+[6, 7], cap=0)
    assert other == small and not ids
    assert restrict(packet, full, original, cap=4)[0] == full
    vectors = np.eye(10, 4096, dtype=np.float32)
    cached = dict(enumerate(vectors[:6]))
    calls = []

    def gather(indices):
        calls.append(indices)
        return vectors[indices]

    sub, extra, choices = select(packet, full, cached, vectors[6], gather, cap=2)
    assert calls == [[6, 7]] and extra == (6, 7) and sub == small
    assert all(p in small.plans for p in choices.values())
    assert len(cached) == 6
    with pytest.raises(ValueError):
        select(packet, full, cached, vectors[6], lambda ids: [], cap=2)


def test_budgeted_replay():
    def load(name):
        path = Path(__file__).resolve().parents[1]/"benchmarks"/f"native_plan_{name}.csv"
        with path.open() as f:
            return {(r["panel"], r["ordinal"]): r for r in csv.DictReader(f)}

    base, sched, rows = map(load, ("menu", "schedule", "budget"))
    assert rows.keys() == base.keys() == sched.keys() and len(rows) == 560
    for key, r in rows.items():
        previous = [0, 0, 0, 0]
        for cap in (2, 4, 8, 16, 32, 64):
            prefix = f"v{cap}_"
            current = [int(r[prefix+k]) for k in ("extra", "states", "plans", "bound")]
            assert all(b >= a for a, b in zip(previous, current))
            previous = current
            assert current[0] <= cap
            assert int(base[key]["base_full"]) <= current[-1] <= int(sched[key]["k8_bound"])
            for arm in ("residual", "fixed", "swap"):
                assert int(r[prefix+arm]) <= current[-1]
            for cost in ("calls", "bytes"):
                assert int(r[prefix+cost]) <= int(base[key]["base_"+cost])
