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
