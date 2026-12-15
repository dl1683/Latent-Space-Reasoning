import pytest
import torch

from atlas.benchmarks.embedding_context_rows import bind_context_rows
from atlas.benchmarks.embedding_coverage import CoverageSelector, coverage
from atlas.benchmarks.verified_opens import OpenLedger
from atlas.engine import Atlas


def test_ridge_identity_and_redundancy():
    q = torch.tensor([1., 0.])
    assert coverage(torch.eye(2), q) == pytest.approx(.5)
    assert coverage(torch.tensor([[9, 0], [3, 0]]), q) == pytest.approx(2 / 3)
    assert coverage(torch.tensor([[-1, 0]]), q) == pytest.approx(.5)
    assert coverage(torch.tensor([[0, 2]]), q) == 0


def test_preopen_selection_verifies_only_selected_bytes_and_rejects_stale(tmp_path):
    atlas = Atlas()
    data = {"a": b"short", "b": b"other", "c": b"too long to read"}
    directory = tmp_path / "snapshot"
    atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=directory)
    local = torch.eye(3)
    rank = bind_context_rows(atlas, directory, data, lambda _: local, lambda _: local[[1, 0, 2]])
    a, b, c = rank._pointers
    selector = CoverageSelector(rank)
    plans = {"first": (c, a), "other": (b, b)}
    q = local[0]
    assert selector.plan(q, plans, max_bytes=5, max_opens=1, joint=False) == ("first", (a,))
    assert selector.plan(q, plans, max_bytes=5, max_opens=1) == ("other", (b,))
    assert selector.plan(q, plans, max_bytes=0, max_opens=0) == ("first", ())
    with pytest.raises(ValueError, match="duplicate"):
        selector.choose(q, plans)
    with pytest.raises(ValueError, match="unknown"):
        selector.plan(q, {"bad": [a, None]}, max_bytes=5, max_opens=1)
    path = tmp_path / "b"
    path.write_bytes(data["b"])
    ledger = OpenLedger({"b": path}, 2, 10)
    assert selector.read(ledger, "q", q, plans) == ("other", ((b, data["b"]),))
    assert (ledger.calls, ledger.bytes_read, ledger.verified) == (1, 5, 1)
    path.write_bytes(b"edit!")
    with pytest.raises(ValueError, match="fresh ledger"):
        selector.read(ledger, "q", q, plans)
    with pytest.raises(RuntimeError):
        selector.read(OpenLedger({"b": path}, 2, 10), "q", q, plans)
    atlas.maintain(add_or_edit_sources=[("b", b"edit!")], persist_dir=directory)
    with pytest.raises(RuntimeError, match="generation"):
        selector.choose(q, {"plan": (b,)})
