"""Check the no-dependency client against the in-memory benchmark index."""
import json
import subprocess
import sys

import pytest
import torch

from atlas.benchmarks import portable_joint_map as portable
from atlas.benchmarks.native_multimodal_map import SourceMap
from atlas.benchmarks.native_multimodal_reads import Sources


def test_private_map_roundtrip_and_budgeted_neighbors(tmp_path):
    bank = Sources.bind(("lead", "a", "b", "c"),
                        (("sensitive text", None), ("private photo", b"large image"),
                         ("another photo", b"small"), ("text", None)))
    x, y = torch.eye(2, 4096)
    rows = torch.stack([x, x, x + y, y])
    index = SourceMap.build(bank, rows, rows)
    blob, digest = portable.export(index, runtime="pinned", view="hidden/joint")
    assert all(body not in blob for body in (b"sensitive text", b"private photo", b"large image"))
    reader = portable.Reader(blob, digest=digest, runtime="pinned")
    result = reader.plan(vector=x.tolist())
    assert [r["id"] for r in result["candidates"]] == [s for s, _ in index.rank(x)]
    assert [r["score"] for r in result["candidates"]] == pytest.approx(
        [score for _, score in index.rank(x)])
    assert reader.plan(anchor="lead", max_bytes=0)["candidates"] == []
    assert reader.plan(anchor="lead", kind="nonimage")["candidates"][0]["id"] == "c"
    nearby = reader.plan(anchor="lead", kind="image", max_bytes=5)
    assert nearby["planned_bytes"] == 5 and len(nearby["candidates"]) == 1
    hit, = nearby["candidates"]
    assert hit["id"] == "b" and hit["sha256"] == bank.receipts[2][1]
    with pytest.raises(ValueError, match="digest"):
        portable.Reader(blob[:-1], digest=digest, runtime="pinned")
    with pytest.raises(ValueError, match="runtime"):
        portable.Reader(blob, digest=digest, runtime="other")
    for bad in (dict(vector=[0.]*4096), dict(vector=[float("nan")]*4096),
                dict(anchor="absent"), dict(vector=x.tolist(), anchor="lead"),
                dict(anchor="lead", max_bytes=-1)):
        with pytest.raises(ValueError):
            reader.plan(**bad)
    path = tmp_path / "private.map"
    path.write_bytes(blob)
    lines = ['{}', '{"anchor":"lead","kind":"image","max_bytes":5}', json.dumps(dict(vector=x.tolist()))]
    proc = subprocess.run([sys.executable, "-I", "-S", portable.__file__, str(path),
                           "--digest", digest, "--runtime", "pinned"],
                          input="\n".join(lines), capture_output=True, text=True, check=True)
    assert list(map(json.loads, proc.stdout.splitlines())) == [{"error": "invalid request"}, nearby, result]
    proc = subprocess.run([sys.executable, "-I", portable.__file__, str(path),
                           "--digest", digest, "--runtime", "pinned", "--fast"],
                          input="\n".join(lines), capture_output=True, text=True, check=True)
    assert list(map(json.loads, proc.stdout.splitlines())) == [{"error": "invalid request"}, nearby, result]


def test_fast_reader_preserves_close_scores_ties_and_budget_order():
    bank = Sources.bind(("a", "b", "c", "d", "e"),
                        (("large", None), ("small", b"xy"), ("c", None),
                         ("d", None), ("e", b"z")))
    x, y, z = torch.eye(3, 4096)
    index = SourceMap.build(bank, torch.stack([x, x, y, y, z]))
    blob, digest = portable.export(index, runtime="test", view="test")
    slow, fast = [portable.Reader(blob, digest=digest, runtime="test", fast=f) for f in (False, True)]
    assert not fast.matrix.flags.writeable
    v = [1., 1. + 1e-12, 0.] + [0.]*4093
    for request in (dict(vector=v), dict(anchor="a"), dict(vector=y.tolist(), kind="image")):
        for budget in (None, 0, 1, 3, 7):
            assert slow.plan(**request, max_bytes=budget) == fast.plan(**request, max_bytes=budget)
    assert [c["id"] for c in fast.plan(vector=v, max_bytes=4)["candidates"]] == ["c", "d", "b"]


@pytest.mark.parametrize("fast", [False, True])
def test_continuation_excludes_only_matching_receipts_before_budget(fast):
    bank = Sources.bind(("lead", "next", "photo"), (("abc", None), ("def", None), ("title", b"ghi")))
    x, y = torch.eye(2, 4096)
    index = SourceMap.build(bank, torch.stack([x, x+y, y]))
    blob, digest = portable.export(index, runtime="test", view="test")
    reader = portable.Reader(blob, digest=digest, runtime="test", fast=fast)
    vector = x.tolist()
    lead, second, photo = reader.plan(vector=vector)["candidates"]
    assert reader.plan(vector=vector, opened=[lead], max_bytes=3, limit=1)["candidates"] == [second]
    assert reader.plan(anchor="lead", opened=[second], max_bytes=3)["candidates"] == [photo]
    assert reader.plan(vector=vector, opened=[lead, second, photo])["planned_bytes"] == 0
    for invalid in (None, "lead", [None], [{}], [dict(lead, id="missing")],
                    [dict(lead, bytes=True)], [dict(lead, bytes=2)], [dict(lead, sha256=second["sha256"])]):
        with pytest.raises(ValueError):
            reader.plan(vector=vector, opened=invalid)
    assert reader.plan(vector=vector, limit=1)["candidates"] == [lead]
