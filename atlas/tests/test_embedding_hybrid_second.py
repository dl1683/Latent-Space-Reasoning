import numpy as np
import pytest

from atlas.benchmarks.embedding_hybrid_second import _orders, read
from atlas.benchmarks.embedding_source_map import SourceMap, prepare
from atlas.benchmarks.verified_opens import OpenLedger
from atlas.engine import Atlas


def test_promote_preserves_ledger_cost_and_snapshot(tmp_path):
    data = {str(i): f"River Delta {i}\nText.".encode() for i in range(9)}
    data["0"] += b" a long passage" * 18
    paths = {s: tmp_path / s for s in data}
    for s, raw in data.items():
        paths[s].write_bytes(raw)
    atlas = Atlas()
    directory = tmp_path / "index"
    atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=directory)
    rows = np.random.default_rng(123).normal(size=(9, 4096)).astype(np.float32)
    prepared = prepare(atlas, directory, data, lambda _: rows)
    bank = SourceMap(prepared)
    q = rows[0]
    preview = bank.preview(q, max_calls=5, max_bytes=160, search_order=bank.rank(q),
                           rerank_links=True)
    assert preview.describe()["candidates"][0]["skip"] == "byte_limit"
    original = preview.read(OpenLedger(paths, 5, 160), "q")
    ledger = OpenLedger(paths, 5, 160)
    pending = read(bank, q, preview, ledger, "q", stream=True)
    assert not ledger.calls and next(pending) == original[0]
    assert set(pending) == set(original[1:])
    assert ledger.bytes_read == preview.describe()["planned_bytes"]
    assert ledger.calls == ledger.verified == 5
    with pytest.raises(ValueError, match="limits"):
        read(bank, q, preview, OpenLedger(paths, 6, 160), "q")
    with pytest.raises(ValueError, match="binary bank"):
        _orders(SourceMap(prepared, "float"), q, preview)
    empty = bank.preview(q, max_calls=0, max_bytes=160)
    assert read(bank, q, empty, OpenLedger(paths, 0, 160), "q") == ()
    atlas.maintain(withdraw_sources=["0"], persist_dir=directory)
    with pytest.raises(RuntimeError, match="generation"):
        read(bank, q, preview, OpenLedger(paths, 5, 160), "q")
