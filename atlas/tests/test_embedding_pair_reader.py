from collections import namedtuple
from hashlib import sha256
from types import SimpleNamespace

import pytest
import torch

from atlas.benchmarks.embedding_pair_reader import read_pair
from atlas.benchmarks.verified_opens import OpenLedger


Pointer = namedtuple("Pointer", "source_id byte_start byte_end sha256")


def fixture(tmp_path):
    data = {"a": b"lead", "b": b"pair", "c": b"other", "d": b"too long to fit"}
    paths = {k: tmp_path / k for k in data}
    for k, raw in data.items():
        paths[k].write_bytes(raw)
    pointers = tuple(Pointer(k, 0, len(raw), sha256(raw).hexdigest()) for k, raw in data.items())
    codes = torch.tensor([[1, 0], [0, 1], [0, 2], [0, 9]], dtype=torch.int8)
    rows = SimpleNamespace(codes=codes, project=lambda q: codes.float() @ q)
    state = {"stale": False, "queries": [], "followups": []}

    def validate():
        if state["stale"]:
            raise RuntimeError("stale generation")

    rank = SimpleNamespace(_binding=SimpleNamespace(validate=validate), _pointers=pointers,
                           _query=lambda q: q,
                           _follow=SimpleNamespace(_rows=SimpleNamespace(documents=rows)))
    planner = SimpleNamespace(rank=rank, plan=lambda q, max_bytes: pointers[:2])

    def query(text):
        state["queries"].append(text)
        return torch.tensor([1., 1.])

    def followup(text):
        state["followups"].append(text)
        return torch.tensor([8., 1.])

    return planner, paths, state, query, followup


def test_pair_default_and_decline(tmp_path):
    planner, paths, state, query, followup = fixture(tmp_path)
    for decision in (None, lambda *_: False):
        ledger = OpenLedger(paths, 2, 9)
        kwargs = {} if decision is None else dict(request_followup=decision, encode_followup=followup)
        pairs = read_pair(planner, "q", ledger, query, **kwargs)
        assert [p.source_id for p, _ in pairs] == ["a", "b"]
        assert (ledger.calls, ledger.bytes_read) == (2, 8)
    assert state["queries"] == ["q", "q"] and not state["followups"]


def test_online_matched_controls():
    from atlas.benchmarks.embedding_online_replay import compare

    report = compare([(0, 1, 1), (1, 0, 1)], [True, False])
    assert report["online"] == 2 and report["wins"] == 1 and report["losses"] == 0
    for request in (True, False):
        report = compare([(0, 1, int(request))], [request])
        assert report["random_mean"] == int(request)
    with pytest.raises(ValueError, match="branch replay"):
        compare([(0, 1, 0)], [True])


def test_online_uses_only_affordable_scores_and_verified_bytes(tmp_path):
    from atlas.benchmarks.embedding_online import read_adaptive

    planner, paths, state, query, followup = fixture(tmp_path)
    pointers = planner.rank._pointers

    def parts(vector, budget):
        # The highest two global scores are ineligible. B and C differ
        # by one after including the context boost, two without it.
        scores = torch.tensor([10., 3., 1., 9.9])
        boost = torch.tensor([0., 0., 1., 0.])
        allowed = torch.tensor([False, True, budget >= 9, False])
        return pointers[:2], (scores, boost, vector, allowed)

    planner._parts = parts
    planner._select = lambda base, scores, allowed: base
    for threshold, centered, size, expected in ((1., False, 9, "c"), (.99, False, 9, "b"),
                                                (1., True, 9, "b"), (2., True, 9, "c"),
                                                (5., False, 8, "b")):
        pairs = read_adaptive(planner, "q", OpenLedger(paths, 2, size), query, followup,
                              threshold=threshold, centered=centered)
        assert pairs[-1][0].source_id == expected
    assert len(state["queries"]) == 5
    assert state["followups"] == ["q\nAlready read passage:\nlead"] * 2
    paths["a"].write_bytes(b"FAIL")
    with pytest.raises(RuntimeError, match="unverified"):
        read_adaptive(planner, "q", OpenLedger(paths, 2, 9), query, followup, threshold=1.)
    assert len(state["followups"]) == 2
    for invalid in (-1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="threshold"):
            read_adaptive(planner, "q", OpenLedger(paths, 2, 9), query, followup, threshold=invalid)


def test_pair_correction_and_budget(tmp_path):
    planner, paths, state, query, followup = fixture(tmp_path)
    seen = []

    def decide(q, opened, fallback):
        seen.append((q, opened[0][1], fallback.source_id))
        return True

    ledger = OpenLedger(paths, 2, 9)
    pairs = read_pair(planner, "q", ledger, query, request_followup=decide, encode_followup=followup)
    assert [p.source_id for p, _ in pairs] == ["a", "c"]
    assert seen == [("q", b"lead", "b")]
    assert state["queries"] == ["q"] and state["followups"] == ["q\nAlready read passage:\nlead"]
    assert (ledger.calls, ledger.bytes_read, ledger.verified) == (2, 9, 2)


def test_pair_stop_or_budget_avoids_followup(tmp_path):
    planner, paths, state, query, followup = fixture(tmp_path)

    def unexpected(*args):
        pytest.fail("no follow-up decision should run")

    for calls, size, stop, expected in [(0, 9, None, 0), (1, 9, None, 1),
                                        (2, 8, None, 2), (2, 9, lambda _: True, 1)]:
        ledger = OpenLedger(paths, calls, size)
        pairs = read_pair(planner, "q", ledger, query, request_followup=unexpected,
                          encode_followup=followup, stop=stop)
        assert len(pairs) == expected
    assert not state["followups"] and len(state["queries"]) == 3


def test_pair_keeps_fallback_on_nonpositive_correction(tmp_path):
    planner, paths, _, query, _ = fixture(tmp_path)
    ledger = OpenLedger(paths, 2, 9)
    pairs = read_pair(planner, "q", ledger, query, request_followup=lambda *_: True,
                      encode_followup=lambda _: torch.tensor([2., -1.]))
    assert [p.source_id for p, _ in pairs] == ["a", "b"]


def test_pair_rejects_stale_or_wrong_bytes_before_followup(tmp_path):
    planner, paths, state, query, followup = fixture(tmp_path)
    paths["a"].write_bytes(b"FAIL")
    ledger = OpenLedger(paths, 2, 9)
    with pytest.raises(RuntimeError, match="unverified"):
        read_pair(planner, "q", ledger, query, request_followup=lambda *_: True,
                  encode_followup=followup)
    assert ledger.calls == 1 and ledger.rejected == 1 and not state["followups"]
    paths["a"].write_bytes(b"lead")

    def decide(*args):
        state["stale"] = True
        return True

    ledger = OpenLedger(paths, 2, 9)
    with pytest.raises(RuntimeError, match="stale"):
        read_pair(planner, "q", ledger, query, request_followup=decide, encode_followup=followup)
    assert ledger.calls == 1 and not state["followups"]
