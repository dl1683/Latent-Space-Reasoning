import numpy as np
import pytest

from atlas.benchmarks.embedding_source_map import BinaryRows, SourceMap, prepare, rotate
from atlas.benchmarks.verified_opens import OpenLedger
from atlas.engine import Atlas


def test_packed_lookup_matches_unpacked_sign_dot_product():
    rng = np.random.default_rng(4)
    rows = rng.normal(size=(301, 4096)).astype(np.float32)
    q = rows[-1].copy()
    bank = BinaryRows(rows)
    rotated = rotate(rows, bank.signs)
    np.testing.assert_allclose(np.linalg.norm(rotated, axis=1), np.linalg.norm(rows, axis=1), rtol=1e-5)
    expected = np.where(rotated >= 0, 1., -1.) @ rotate(q, bank.signs)
    np.testing.assert_allclose(bank.scores(q), expected, rtol=1e-5, atol=1e-4)
    np.testing.assert_array_equal(bank.scores(q), bank.scores_rotated(rotate(q, bank.signs)))
    assert bank.tensor_bytes == 301 * 512 + 4096 * 4


def test_bound_map_uses_one_query_and_rejects_edits(tmp_path):
    data = {str(i): f"Frost Lake {i}\nGlacier mountain river Frost Lake 5.".encode() for i in range(6)}
    paths = {s: tmp_path / s for s in data}
    for s, raw in data.items():
        paths[s].write_bytes(raw)
    atlas = Atlas()
    directory = tmp_path / "index"
    atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=directory)
    rows = np.random.default_rng(1).normal(size=(6, 4096)).astype(np.float32)
    bank = SourceMap(prepare(atlas, directory, data, lambda texts: rows))
    ledger = OpenLedger(paths, 1, 512)
    assert bank.read(ledger, "q", rows[0])[0][1] == data["0"]
    assert ledger.verified == 1
    runtime = "c" * 64
    blob, receipt = bank.export(runtime_sha256=runtime)
    loaded = Atlas.load(directory, atlas.encoder)
    restored = SourceMap.restore(loaded, directory, blob, receipt=receipt, runtime_sha256=runtime)
    assert restored.nbytes == bank.nbytes
    assert restored.rank(rows[0]) == bank.rank(rows[0])
    assert restored.expand(restored.rank(rows[0])) == bank.expand(bank.rank(rows[0]))
    assert restored.read(OpenLedger(paths, 1, 512), "q", rows[0])[0][1] == data["0"]
    order = restored.rank(rows[0])
    # Agreement on the second pointer promotes it. Repetition cannot add votes.
    assert restored.hybrid_plan(rows[0], [order[1]] * 3, expand=False)[0] == order[1]
    assert restored.hybrid_plan(rows[0], [order[-1]] * 3, expand=False)[0] == order[-1]
    assert restored.hybrid_plan(rows[0], [order[0], order[1], order[1]],
                                expand=False) == order
    ledger = OpenLedger(paths, 1, 512)
    assert restored.read(ledger, "q", rows[0], search_order=[order[1]])[0][0] == order[1]
    assert ledger.calls == ledger.verified == 1
    from dataclasses import replace
    promoted = restored.hybrid_plan(rows[0], order, rerank_links=True)
    assert set(promoted) == set(order)
    assert promoted == bank.hybrid_plan(rows[0], order, rerank_links=True)
    ledger = OpenLedger(paths, 1, 512)
    with pytest.raises(ValueError, match="search order"):
        bank.read(ledger, "q", rows[0], rerank_links=True)
    pairs = restored.read(ledger, "q", rows[0], search_order=order, rerank_links=True)
    assert pairs[0][0] == promoted[0] and ledger.verified == 1
    ledger = OpenLedger(paths, 3, 512)
    pending = restored.read(ledger, "q", rows[0], search_order=order, rerank_links=True, stream=True)
    assert ledger.calls == 0
    assert next(pending)[0] == promoted[0]
    assert ledger.calls == ledger.verified == 1
    assert tuple(p for p, _ in pending) == promoted[1:3]
    assert ledger.calls == ledger.verified == 3
    ledger = OpenLedger(paths, 3, 512)
    stopped = restored.read(ledger, "q", rows[0], search_order=order, rerank_links=True,
                            stream=True, stop=lambda opened: len(opened) == 2)
    assert tuple(p for p, _ in stopped) == promoted[:2]
    assert ledger.calls == ledger.verified == 2
    ledger = OpenLedger(paths, 3, 512)
    pending = bank.read(ledger, "q", rows[0], stream=True)
    next(pending)
    # Two spans from one source give only the first vote. A destination
    # outside the plan must never be inserted by the reranker.
    a, b, target = (next(p for p in order if p.source_id == s) for s in ("0", "1", "5"))
    sibling = replace(a, byte_start=1)
    assert restored._rerank_links((a, sibling), {a: 1., sibling: .9}) == (a, sibling)
    ranked = (a, sibling, b, target)
    scores = dict(zip(ranked, (1., .98, .8, .01)))
    assert restored._rerank_links(ranked, scores) == (a, sibling, target, b)
    with pytest.raises(ValueError, match="generation"):
        restored.hybrid_plan(rows[0], [*order, replace(order[0], sha256="f" * 64)])
    with pytest.raises(ValueError, match="receipt"):
        SourceMap.restore(loaded, directory, blob + b"!", receipt=receipt, runtime_sha256=runtime)
    with pytest.raises(ValueError, match="receipt"):
        SourceMap.restore(loaded, directory, blob, receipt=receipt, runtime_sha256="a" * 64)
    with pytest.raises(ValueError):
        bank.rank(np.full(4096, np.nan))
    atlas.maintain(add_or_edit_sources=[("0", b"changed")], persist_dir=directory)
    with pytest.raises(RuntimeError, match="generation"):
        next(pending)
    assert ledger.calls == 1
    with pytest.raises(RuntimeError, match="generation"):
        bank.rank(rows[0])
    with pytest.raises(RuntimeError, match="generation"):
        restored.rank(rows[0])
    with pytest.raises(RuntimeError, match="generation"):
        restored.hybrid_plan(rows[0], order)
