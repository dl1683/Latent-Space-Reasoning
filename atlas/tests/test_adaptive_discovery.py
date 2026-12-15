from hashlib import sha256

from atlas.benchmarks.adaptive_discovery import diagnose, record
from atlas.benchmarks.embedding_adaptive_control import continuation
from atlas.benchmarks.verified_opens import OpenLedger
from atlas.snapshot import Pointer


def test_charge_verified_prefix_and_exclude_abandoned_candidates(tmp_path):
    paths = {s: tmp_path / s for s in "abc"}
    for p in paths.values():
        p.write_bytes(b"1234")

    def span(i, s, a=0, b=2):
        return Pointer(i, s, "v", a, b, sha256(b"1234"[a:b]).hexdigest(), 0, 0)

    a, b, c, tail = span(0, "a"), span(1, "b"), span(2, "c"), span(3, "a", 2, 4)
    gold = {"a": [(0, 2)], "b": [(0, 2)]}
    for calls, budget in [(2, 6), (3, 4), (3, 6)]:
        _, trace = record(OpenLedger(paths, calls, budget), "q", lambda _: (c, a, b),
                          replan=lambda _: iter((a, b)))
        outcome = diagnose(gold, trace)
        assert outcome["initial_feasible"]
        assert outcome["after_prefix_feasible"] == outcome["complete"] == (calls == 3 and budget == 6)
    _, trace = record(OpenLedger(paths, 3, 6), "q", lambda _: (a, b), replan=lambda _: ())
    assert trace.prefix_count == 1 and trace.replacement == ()
    assert diagnose(gold, trace)["after_prefix_feasible"] is False
    _, trace = record(OpenLedger(paths, 3, 6), "q", lambda _: (a, c),
                      replan=lambda _: (a, tail, b))
    result = diagnose({"a": [(1, 4)], "b": [(0, 2)]}, trace)
    assert result["new_sources"] == result["new_spans"] == 1
    assert result["complete"] and result["after_prefix_feasible"] and not result["initial_feasible"]
    assert not diagnose(gold, trace, changed={"a"})["complete"]
    follow = continuation([a, tail], 1)
    _, trace = record(OpenLedger(paths, 2, 4), "q", lambda _: (a,),
                      replan=lambda opened: follow(opened, (a,)))
    assert trace.opened == (("a", 0, 2), ("a", 2, 4))
    assert diagnose({"a": [(1, 3)]}, trace)["new_spans"] == 1
    _, trace = record(OpenLedger(paths, 2, 4), "q", lambda _: (a,),
                      replan=lambda opened: follow(opened, (a,)), stop=lambda _: True)
    assert trace.replacement is None and diagnose(gold, trace)["after_prefix_feasible"] is None
