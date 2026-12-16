from dataclasses import replace
from hashlib import sha256

import numpy as np
import pytest

from atlas.benchmarks.joint_reader import JointReader, Source


@pytest.fixture
def corpus():
    bodies = {str(i): f"Heading {i}\nSee Heading {i+1}".encode() for i in range(12)}
    ps = [Source(k, "v1", 0, len(b), sha256(b).hexdigest()) for k, b in bodies.items()]
    rng = np.random.default_rng(91)
    vectors = {k: rng.normal(size=4096) for k in reversed(bodies)}
    return bodies, ps, vectors


def test_host_read_only_selected_verified_bytes(corpus):
    data, ps, vectors = corpus
    reader = JointReader("s", ps, data, vectors)
    for proposals in ((), ps[::-1]):
        seen = []

        def fetch(snapshot, key, version, start, end):
            assert (snapshot, version, start, end) == ("s", "v1", 0, len(data[key]))
            seen.append(key)
            return data[key]

        caps = dict(calls=4, max_bytes=62)
        plan = reader.plan("s", vectors["4"], proposals, **caps)
        if not proposals:
            assert plan[0] == ps[4]
        assert 0 < len(plan) <= 4 and sum(p.byte_end for p in plan) <= 62
        reads = reader.read("s", vectors["4"], fetch, proposals, **caps)
        assert tuple(p for p, raw in reads if raw == data[p.source_id]) == plan
        assert seen == [p.source_id for p in plan]
        assert len(set(seen)) == len(plan)
    assert reader.plan("s", vectors["4"], ps, calls=0) == ()
    assert reader.plan("s", vectors["4"], ps, max_bytes=1) == ()


def test_reject_drift_before_reads_and_corrupt_response(corpus):
    data, ps, vectors = corpus
    reader = JointReader("s", ps, data, vectors)
    args = "s", vectors["0"]
    with pytest.raises(ValueError, match="snapshot"):
        reader.plan("other", vectors["0"])
    for invalid in ([ps[0]]*2, [replace(ps[0], source_version="v2")],
                    [replace(ps[0], sha256="a"*64)], [replace(ps[0], source_id="other")]):
        with pytest.raises(ValueError, match="proposal"):
            reader.plan(*args, invalid)
    for kwargs in (dict(calls=9), dict(max_bytes=4097), dict(calls=True)):
        with pytest.raises(ValueError, match="caps"):
            reader.plan(*args, **kwargs)
    with pytest.raises(ValueError, match="unverified"):
        reader.read(*args, lambda s, k, v, a, b: b"!"*b)
    with pytest.raises(ValueError, match="pointer"):
        JointReader("s", ps[1:], data, vectors)
    with pytest.raises(ValueError, match="verified"):
        JointReader("s", ps, {**data, "1": data["2"]}, vectors)
