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


def test_compact_title_route_protects_link_then_votes():
    rows = np.eye(6, 4096, dtype=np.float32)
    links = csr_matrix(([1, 1], ([0, 1], [4, 5])), shape=(6, 6))
    blob, digest = portable.export(tuple("abcdef"), [b"aa"]*6, rows, links, runtime="test")
    reader = portable.Reader(blob, digest=digest, runtime="test")
    assert reader.neighbors is reader.weights is None
    request = dict(vector=rows[0], policy="multi_title", max_bytes=7)
    lead, = reader.plan(**request)
    with pytest.raises(ValueError):
        reader.plan(**request, followup=rows[1])
    with pytest.raises(ValueError):
        reader.plan(**request, verified=lead)
    with pytest.raises(ValueError):
        reader.plan(**request, verified=lead, followup=np.zeros(4096))
    with pytest.raises(ValueError):
        reader.plan(vector=rows[0], max_bytes=7, policy="joint")
    request.update(verified=lead, followup=rows[1])
    assert [x["id"] for x in reader.plan(**request)] == ["e", "f"]
    assert [x["id"] for x in reader.plan(**request, limit=2)] == ["e"]
    assert [x["id"] for x in reader.plan(**dict(request, policy="text"))] == ["b", "c"]


def test_portable_replay_verifies_and_grades_unlinked_miss():
    from atlas.benchmarks.portable_route_replay import audit_rows, replay

    rows = np.eye(10, 4096, dtype=np.float32)
    bank = [b"hello"]*10, rows, csr_matrix((10, 10)), rows[:1], [{0, 9}]
    result, = replay(bank, ["Q"], lambda _: rows[1], {0: (8, 40)}, runtime="test")
    assert result["unlinked_after_reads"] == result["missing"] == result["fits"] == 1
    assert result["matched"] == dict(full=0, calls=8, spent=40, off_support=35)
    baseline = {0: {"text_" + k: str(v) for k, v in result["text"].items()}}
    routed = {0: {"multi_title_" + k: str(v) for k, v in result["matched"].items()}}
    row, = audit_rows("fixture", [result], baseline, routed)
    assert row["matched_unlinked"] == 1
    with pytest.raises(ValueError, match="incomplete"):
        list(audit_rows("fixture", [], baseline, routed))
    routed[0]["multi_title_spent"] = "41"
    with pytest.raises(ValueError, match="mismatch"):
        list(audit_rows("fixture", [result], baseline, routed))


@pytest.mark.parametrize("codec", ["corpus4", "block4"])
def test_nibble_snapshot_and_standalone_receipts(codec, tmp_path):
    rng = np.random.default_rng(7)
    rows = rng.normal(size=(130, 4096)).astype(np.float32)
    rows[:, :64] = 0
    rows[0] = 0
    rows[0, 64:66] = [1, -1]
    links = csr_matrix(([1], ([0], [129])), shape=(130, 130))
    blob, digest = portable.export(list(map(str, range(130))), [b"a"]*130, rows,
                                   links, runtime="r", codec=codec)
    reader = portable.Reader(blob, digest=digest, runtime="r")
    assert reader.rows is None and reader.packed.nbytes == 130 * 2048
    decoded = reader._decode(0, 130)
    fast = portable.Reader(blob, digest=digest, runtime="r", pair_table=True)
    # Independent reference decoder from the original packed format.
    codes = np.empty((130, 4096), dtype=np.uint8)
    codes[:, ::2] = reader.packed & 15
    codes[:, 1::2] = reader.packed >> 4
    if codec == "corpus4":
        reference = reader.centers[np.arange(4096), codes]
        assert reader.pairs is None and fast.pairs.nbytes == 4194304
    else:
        reference = codes.astype(np.float32) - 7
        blocks = reference.reshape(130, 64, 64)
        blocks *= reader.scales[:, :, None]
        assert fast.pairs.nbytes == 2048
    reference /= np.linalg.norm(reference, axis=1)[:, None]
    np.testing.assert_array_equal(decoded, reference)
    np.testing.assert_array_equal(fast._decode(0, 130), reference)
    assert np.isfinite(decoded).all() and not decoded[:, :64].any()
    assert decoded[0, 64] > 0 and decoded[0, 65] < 0
    assert (np.sum(decoded * portable._unit(rows[0]), axis=1).argmax() == 0)
    assert reader.scores(portable._unit(rows[-1])).argmax() == 129
    req = dict(vector=rows[0].tolist(), max_bytes=2, policy="multi_title")
    first, = reader.plan(**req)
    assert first["id"] == "0"
    path = tmp_path / "packed.npz"
    path.write_bytes(blob)
    proc = subprocess.run([sys.executable, "-I", portable.__file__, str(path), "--pair-table",
                           "--digest", digest, "--runtime", "r"],
                          input=json.dumps(dict(req, verified=first, followup=rows[1].tolist())),
                          text=True, capture_output=True, check=True)
    assert json.loads(proc.stdout)["candidates"][0]["id"] == "129"
    count = []
    decode = fast._decode

    def watched(start, stop):
        count.append(start)
        return decode(start, stop)

    fast._decode = watched
    continuation = dict(req, verified=first, followup=rows[1].tolist())
    assert fast.plan(**continuation) == reader.plan(**continuation)
    assert count == [0, 32, 64, 96, 128]
    with pytest.raises(ValueError, match="receipt"):
        fast.plan(**dict(continuation, verified=dict(first, sha256="bad")))


def test_codec_constraints():
    args = (["a"], [b"source"], np.eye(1, 4096), csr_matrix((1, 1)))
    with pytest.raises(ValueError, match="codec"):
        portable.export(*args, runtime="test", codec="bad")
    with pytest.raises(ValueError, match="without learned weights"):
        portable.export(*args, np.zeros((4, 4096)), runtime="test", codec="block4")
