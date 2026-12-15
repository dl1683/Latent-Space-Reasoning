"""Exercise the public caller with real Atlas persistence and no model."""
import hashlib

import pytest

from atlas.benchmarks.native_session import bind_navigation
from atlas.engine import Atlas


def test_navigation(tmp_path):
    data = {"one": b"Where does the ferry depart? Follow the waterfront path.",
            "two": b"The waterfront path leads to the harbor terminal.",
            "three": b"The terminal is beside a public library."}
    atlas = Atlas()
    atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=tmp_path)
    with pytest.raises(ValueError, match="unverified"):
        bind_navigation(atlas, tmp_path, dict(data, one=b"changed"))
    navigate = bind_navigation(atlas, tmp_path, data)
    query = "ferry"
    limit = sum(map(len, data.values()))
    hits = navigate(query, max_bytes=limit)
    assert hits[0].source_id == "one"
    assert any(p.source_id == "two" for p in hits)
    assert len({p.unit_id for p in hits}) == len(hits)
    for p in hits:
        assert hashlib.sha256(data[p.source_id][p.byte_start:p.byte_end]).hexdigest() == p.sha256
    for method in ("local", "region", "bm25"):
        for cap in (1, len(data["one"]), limit):
            row = navigate(query, max_bytes=cap, method=method)
            assert sum(p.byte_end - p.byte_start for p in row) <= cap
    assert not navigate("zzzzzzzzzzzz", max_bytes=limit)
    assert navigate(query, max_bytes=limit, method="bm25", linked=False) == hits[:1]
    with pytest.raises(ValueError):
        navigate(query, max_bytes=True)
    atlas.maintain(add_or_edit_sources=[("three", b"Replaced.")])
    with pytest.raises(RuntimeError, match="generation changed"):
        navigate(query, max_bytes=limit)
