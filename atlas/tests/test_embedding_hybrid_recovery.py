from dataclasses import replace
from hashlib import sha256

import numpy as np
import pytest

from atlas.benchmarks.embedding_hybrid_recovery import HybridCheckpoint
from atlas.benchmarks.embedding_map_session import LocalSearch, MapSession
from atlas.benchmarks.embedding_source_map import prepare
from atlas.benchmarks.embedding_source_update import SourceMapUpdater
from atlas.engine import Atlas


def test_recover_after_atlas_commit_and_interrupted_search(tmp_path, monkeypatch):
    runtime = "f" * 64
    calls = []

    def docs(texts):
        calls.extend(texts)
        return np.stack([np.random.default_rng(int(sha256(t.encode()).hexdigest(), 16))
                         .standard_normal(4096, dtype=np.float32) for t in texts])

    def build():
        bank, writer = SourceMapUpdater.centered(prepare(atlas, directory, data, docs), docs,
                                                index_sources=data)
        return bank, writer, LocalSearch(bank, data, retain_stats=True)

    directory = tmp_path / "index"
    data = {"a": b"Valley Road\nCopper Hill is nearby.", "b": b"Copper Hill\nObsolete river.",
            "c": b"Third Town\n" + b"A bridge to Valley Road. " * 90}
    atlas = Atlas()
    atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=directory)
    bank, writer, search = build()
    with pytest.raises(ValueError, match="matching"):
        HybridCheckpoint.capture(writer, build()[2], runtime_sha256=runtime)
    checkpoint, proof = HybridCheckpoint.capture(writer, search, runtime_sha256=runtime)
    for key in ("cache", "search", "layout"):
        (tmp_path / key).write_bytes(getattr(checkpoint, key))
    previous = bank._binding.digest
    changes = {"a": b"Valley Road\nNew river.", "0": b"New River\nValley Road."}
    atlas.maintain(add_or_edit_sources=list(changes.items()), withdraw_sources=["b"],
                   persist_dir=directory)
    data.update(changes)
    del data["b"]
    bank, _ = writer.refresh_delta(atlas, changes)
    target = bank._binding.digest
    with pytest.raises(RuntimeError, match="generation"):
        HybridCheckpoint.capture(writer, search, runtime_sha256=runtime)
    del bank, writer, search, checkpoint
    atlas = Atlas.load(directory, atlas.encoder)
    checkpoint = HybridCheckpoint(**{key: (tmp_path / key).read_bytes()
                                     for key in ("cache", "search", "layout")})

    def recover(pair=checkpoint, delta=changes, digest=target, recipe=runtime):
        return pair.recover(atlas, directory, docs, delta, target_sha256=digest,
                            receipt=proof, runtime_sha256=recipe)

    calls.clear()
    for key in ("cache", "search", "layout"):
        with pytest.raises(ValueError, match="receipt"):
            recover(replace(checkpoint, **{key: getattr(checkpoint, key)[:-1]}))
    with pytest.raises(ValueError, match="target"):
        recover(digest=previous)
    with pytest.raises(ValueError, match="receipt"):
        recover(recipe="b" * 64)
    with pytest.raises(ValueError, match="changed"):
        recover(delta={"a": changes["a"]})
    with pytest.raises(ValueError, match="unverified"):
        recover(delta={**changes, "0": b"wrong"})
    assert not calls
    with monkeypatch.context() as patch:
        def interrupt(*args):
            raise RuntimeError("interrupted")
        patch.setattr(LocalSearch, "_refresh_stats", interrupt)
        with pytest.raises(RuntimeError, match="interrupted"):
            recover()
    calls.clear()
    bank, writer, search, work = recover()
    assert work == (3, 1, 2, True)
    assert sorted(calls) == sorted(raw.decode() for raw in changes.values())
    assert "obsolete" not in search._index.vocab
    clean, other, fresh = build()
    assert bank.export(runtime_sha256=runtime) == clean.export(runtime_sha256=runtime)
    assert HybridCheckpoint.capture(writer, search, runtime_sha256=runtime) == (
        HybridCheckpoint.capture(other, fresh, runtime_sha256=runtime))

    def query(q):
        return docs([q])[0]

    assert MapSession(bank, query, search=search).plan("river").describe() == (
        MapSession(clean, query, search=fresh).plan("river").describe())

    checkpoint, proof = HybridCheckpoint.capture(writer, search, runtime_sha256=runtime)
    atlas.maintain(withdraw_sources=["0"], persist_dir=directory)
    calls.clear()
    current = sha256((directory / "manifest.json").read_bytes()).hexdigest()
    _, _, recovered, work = recover(checkpoint, delta={}, digest=current)
    assert work == (2, 2, 0, True) and not calls
    assert all(p.source_id != "0" for p in recovered._index.pointers)
    atlas.maintain(withdraw_sources=["a"], persist_dir=directory)
    current = sha256((directory / "manifest.json").read_bytes()).hexdigest()
    # Only one unchanged source remains. A centered map cannot normalize it.
    with pytest.raises(ValueError, match="nonzero"):
        recover(checkpoint, delta={}, digest=current)
    assert not calls
