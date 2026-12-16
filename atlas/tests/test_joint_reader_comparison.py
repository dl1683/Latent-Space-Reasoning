from hashlib import sha256

import numpy as np
import pytest

from atlas.benchmarks.joint_reader import Source
from atlas.benchmarks.joint_reader_comparison import _check_bank, _pack, _verify, check_panel, replay


def test_shared_read_limits_and_failed_digest(tmp_path):
    raw = b"x"*4096
    key = sha256(raw).hexdigest()
    paths = {key: tmp_path/"body"}
    paths[key].write_bytes(raw)
    p = Source(key, key, 0, 4096, key)
    huge = Source("huge", "v", 0, 4097, "a"*64)
    assert _pack([0, 1], [huge, p]) == (p,)
    assert _verify(paths, (p,)) == ({key}, 1, 4096)
    with pytest.raises(ValueError):
        _verify(paths, (p, p))
    paths[key].write_bytes(b"z"*4096)
    with pytest.raises(ValueError):
        _verify(paths, (p,))


def test_final_bank_identity_and_recomputed_frequencies():
    def source(b):
        return {sha256(b).hexdigest(): b}

    prior = source(b"copper copper")
    addition = source(b"copper meadow")
    ref = sha256(next(iter(prior)).encode()).hexdigest()
    support = next(iter(addition))
    cases = [("demo", "copper", {support}, {support: 2})]
    bank = {**prior, **addition}
    _check_bank(addition, cases, bank, ref)
    for modified in ({**source(b"copper other"), **addition},
                     {**prior, support: b"changed"}, prior):
        with pytest.raises(ValueError, match="inventory"):
            _check_bank(addition, cases, modified, ref)
    cases[0][3][support] = 1
    with pytest.raises(ValueError, match="frequencies"):
        _check_bank(addition, cases, bank, ref)


def test_labels_only_change_scoring():
    data = {}
    for i in range(110):
        raw = f"unique{i} event".encode()
        data[sha256(raw).hexdigest()] = raw
    keys = list(data)
    rng = np.random.default_rng(55)
    vectors = {k: rng.normal(size=4096) for k in keys}
    q = "unique0"
    queries = {q: vectors[keys[0]]}
    cases = [("one", q, {keys[0]}, {keys[0]: n}) for n in (1, 2, 6)]
    with pytest.raises(ValueError, match="different screened panel"):
        check_panel(data, cases, data)
    rows = list(replay(data, vectors, queries, cases))
    assert [(r["weak"], r["strict"]) for r in rows] == [(0, 0), (1, 0), (1, 1)]
    for arm in ("bm25", "dense", "reader", "follow"):
        assert len({r[arm+"_bytes"] for r in rows}) == 1
        for r in rows:
            assert r[arm+"_calls"] == 8
            assert r[arm+"_full"] == 1
            assert r[arm+"_strict"] == r["strict"]
            assert r[arm+"_weak"] == r["weak"]
    with pytest.raises(ValueError, match="content-addressed"):
        list(replay({**data, keys[0]: b"other"}, vectors, queries, cases))


def test_link_expansion_and_planning_are_separate():
    rng = np.random.default_rng(32)
    texts = [b"Festival\nRide the Maple Express today.", b"Maple Express\nDock 12."]
    texts.extend(f"unrelated {i}".encode() for i in range(150))
    data = {sha256(b).hexdigest(): b for b in texts}
    lead, trip, *_ = data
    vectors = {k: rng.normal(size=4096) for k in data}
    q = vectors[lead]
    vectors[trip] = -q
    cases = [("demo", "Festival", {lead, trip}, {lead: 1, trip: 2})]
    row, = replay(data, vectors, {"Festival": q}, cases, controls=True)
    for codec in ("float", "block"):
        for policy in ("plain", "links"):
            for suffix in ("", "_plan"):
                arm = codec+"_"+policy+suffix
                assert row[arm+"_full"] == int(policy == "links" and suffix == "_plan")
                assert row[arm+"_calls"] <= 8
                assert row[arm+"_bytes"] <= 4096
    assert row["reader_full"] == 1
    assert row["center128_plan_full"] == row["raw128_plan_full"] == 0
    assert row["center_links_plan_full"] == row["raw_links_plan_full"] == 1
    assert row["center_links_full"] == row["raw_links_full"] == 0
