import csv
from hashlib import sha256
from pathlib import Path

import pytest

from atlas.benchmarks.native_plan_packet import Packet
from atlas.benchmarks.native_plan_session import PlanSession
from atlas.snapshot import Pointer


def fixture():
    bodies = {str(i): bytes([i])*2 for i in range(8)}
    pointers = tuple(Pointer(i, k, "v", 0, len(b), sha256(b).hexdigest(), 1, 1)
                     for i, (k, b) in enumerate(bodies.items()))
    calls = []

    def fetch(snapshot, key, version, start, end):
        assert (snapshot, version, start, end) == ("snapshot", "v", 0, 2)
        calls.append(key)
        return bodies[key]

    packet = Packet.build(range(6), [0, 1, 2, 3, 6, 7], [2]*8, [[6], [7], [], []].__getitem__)
    return packet, pointers, fetch, bodies, calls


def test_one_shot_verified_action():
    packet, pointers, fetch, bodies, calls = fixture()
    host = PlanSession(packet, pointers, "snapshot", fetch)
    other = PlanSession(packet, pointers, "snapshot", fetch)
    stale, _, _ = other.start()
    ticket, payload, prefix = host.start()
    assert Packet.decode(payload) == packet and [i for i, _ in prefix] == list(range(4))
    with pytest.raises(ValueError):
        host.finish(stale, "base")
    with pytest.raises(ValueError):
        host.finish(ticket, [7, 7])
    with pytest.raises(RuntimeError):
        host.start()
    assert host.costs == (4, 8)
    assert host.finish(ticket, [7]) == ((7, bodies["7"]), (4, bodies["4"]))
    assert [x["id"] for x in host.opened] == calls[4:] == list("012374")
    with pytest.raises(RuntimeError):
        host.finish(ticket, [])
    assert host.costs == (6, 12)


def test_changed_bytes_charge_and_end_session():
    packet, pointers, fetch, bodies, calls = fixture()
    host = PlanSession(packet, pointers, "snapshot", fetch)
    ticket, _, _ = host.start()
    bodies["6"] = b"xx"
    with pytest.raises(ValueError, match="unverified"):
        host.finish(ticket, "base")
    assert host.costs == (5, 10) and len(host.opened) == 4
    with pytest.raises(RuntimeError):
        host.finish(ticket, [])
    assert calls == list("01236")


def test_inverse_actions_preserve_each_menu_order():
    packet, pointers, *_ = fixture()
    for plan in packet.expand(pointers).plans:
        assert packet.resolve(packet.action_for(plan)) == plan
    with pytest.raises(ValueError):
        packet.action_for([0, 1, 2, 3, 5, 4])


def test_sessions_reconcile_adaptive_and_original_reads():
    root = Path(__file__).resolve().parents[1]/"benchmarks"
    with (root/"native_plan_session.csv").open() as f, (root/"portable_seed_policy.csv").open() as g, (
            root/"native_plan_packet.csv").open() as h:
        for row, old, bound in zip(*map(csv.DictReader, (f, g, h)), strict=True):
            for k in ("panel", "ordinal"):
                assert row[k] == old[k] == bound[k]
            for name in ("base", "fused"):
                for k in ("calls", "bytes", "full"):
                    assert row[name+"_"+k] == old[name+"8_"+k]
            assert max(row["base_full"], row["abstain_full"]) == bound["d0_bound"]
            for k in ("calls", "bytes"):
                assert int(row["abstain_"+k]) <= int(row["base_"+k])
