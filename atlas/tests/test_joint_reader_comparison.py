from hashlib import sha256

import numpy as np
import pytest

from atlas.benchmarks.joint_reader import Source
from atlas.benchmarks.joint_reader_comparison import _pack, _verify, check_panel, replay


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
        check_panel(data, cases)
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
