from hashlib import sha256
import json
import subprocess
import sys

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from atlas.benchmarks import portable_remaining as portable


def fixture():
    rows = np.eye(4, 4096, dtype=np.float32)
    weights = np.zeros((4, 4096), dtype=np.float32)
    weights[0] = weights[3] = 1
    links = csr_matrix(([1], ([0], [3])), shape=(4, 4))
    return portable.export(tuple("abcd"), [b"hello", b"abc", b"xyz", b"ok"], rows,
                           links, weights, runtime="fixture")


def test_pinned_map_and_two_stage_limits():
    blob, digest = fixture()
    with pytest.raises(ValueError, match="digest"):
        portable.Reader(blob[:-1], digest=digest, runtime="fixture")
    with pytest.raises(ValueError, match="runtime"):
        portable.Reader(blob, digest=digest, runtime="other")
    reader = portable.Reader(blob, digest=digest, runtime="fixture")
    q = [.9, .8, .7, 0.] + [0.]*4092
    lead, = reader.plan(vector=q, max_bytes=8)
    assert lead == dict(id="a", bytes=5, sha256=sha256(b"hello").hexdigest())
    assert reader.plan(vector=q, max_bytes=0) == []
    assert reader.plan(vector=q, max_bytes=8, verified=lead, limit=1) == []
    for policy, want in (("question", "b"), ("joint", "d"), ("endpoint", "d"), ("fused", "d")):
        candidate, = reader.plan(vector=q, max_bytes=8, verified=lead, policy=policy)
        assert candidate["id"] == want
    for bad in (dict(lead, bytes=4), dict(lead, id="b"), dict(lead, sha256="bad")):
        with pytest.raises(ValueError, match="receipt"):
            reader.plan(vector=q, max_bytes=8, verified=bad)
    small, = reader.plan(vector=q, max_bytes=4)
    assert small["id"] == "b"
    assert not reader.plan(vector=q, max_bytes=4, verified=small)


def test_standalone_continuation_from_receipt(tmp_path):
    blob, digest = fixture()
    path = tmp_path / "index.npz"
    path.write_bytes(blob)
    req = dict(vector=[1.] + [0.]*4095, max_bytes=7, policy="joint")
    receipt = dict(id="a", bytes=5, sha256=sha256(b"hello").hexdigest())
    requests = [req, dict(req, verified={}), dict(req, verified=receipt)]
    proc = subprocess.run([sys.executable, "-I", portable.__file__, str(path),
                           "--digest", digest, "--runtime", "fixture"],
                          input="\n".join(map(json.dumps, requests)), capture_output=True,
                          text=True, check=True)
    first, bad, last = map(json.loads, proc.stdout.splitlines())
    assert first["candidates"] == [receipt]
    assert "error" in bad
    assert last["candidates"] == [dict(id="d", bytes=2, sha256=sha256(b"ok").hexdigest())]
