from hashlib import sha256

import numpy as np
import pytest

from atlas.benchmarks.embedding_source_map import SourceMap, prepare
from atlas.benchmarks.embedding_source_update import SourceMapUpdater
from atlas.engine import Atlas


def test_audit_retention_counts_same_pairs_and_unions_intervals():
    from atlas.benchmarks.embedding_map_audit import compare

    labels = [{"a": [(0, 4)], "b": [(0, 4)], "c": [(0, 4)]}]
    ordinary = [{"search": {"a": [(0, 2)]}, "heading": {"a": [(2, 4)]}}]
    full = {"a": [(0, 4)], "b": [(0, 4)]}
    fixed = {"a": [(0, 4)], "c": [(0, 4)]}
    maps = [{k: full for k in ("bits_links", "float_links", "int8_links", "rank512_links")}]
    result = compare(labels, set(), ordinary, maps, [{"fixed": fixed, "refit": full}])
    assert result["fixed"]["novel_pairs"] == result["bits_links"]["novel_pairs"] == 1
    assert result["fixed"]["retained_float"] == 0
    assert result["bits_links"]["retained_float"] == 1
    with pytest.raises(ValueError, match="budget"):
        compare(labels, set(), ordinary, maps, [{"fixed": {"b": [(0, 3073)]}, "refit": full}])


def test_refresh_rebinds_incoming_links_and_forgets_retired_rows(tmp_path):
    encoded = []

    def docs(texts):
        encoded.extend(texts)
        return np.stack([np.random.default_rng(int(sha256(t.encode()).hexdigest(), 16))
                         .standard_normal(4096).astype(np.float32) for t in texts])

    data = {"b": b"Blue Plum\nOrange Fox sleeps.", "c": b"Blue Tree\nAnother story."}
    atlas = Atlas()
    atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=tmp_path)
    original = SourceMap(prepare(atlas, tmp_path, data, docs))
    writer = SourceMapUpdater(original, docs)
    assert original.mentions.links.nnz == 0

    def change(key, raw):
        if raw is None:
            atlas.maintain(withdraw_sources=[key], persist_dir=tmp_path)
            del data[key]
        else:
            atlas.maintain(add_or_edit_sources=[(key, raw)], persist_dir=tmp_path)
            data[key] = raw
        encoded.clear()
        return writer.refresh(atlas, data)

    added, work = change("a", b"Orange Fox\nThe fox.")
    assert work == (3, 2, 1, False) and len(encoded) == 1
    np.testing.assert_array_equal(original.table.codes, added.table.codes[1:])
    assert added.mentions.links[1, 0] > 0
    with pytest.raises(RuntimeError, match="generation"):
        original.rank(np.ones(4096))
    before = added.table.codes[0].copy()
    edited, work = change("a", b"Green Valley\nNew text.")
    assert work == (3, 2, 1, False) and len(encoded) == 1
    assert not np.array_equal(before, edited.table.codes[0])
    assert edited.mentions.links.nnz == 0
    removed, work = change("a", None)
    assert work == (2, 2, 0, False) and not encoded
    np.testing.assert_array_equal(original.table.codes, removed.table.codes)
    refitted, work = change("b", b"Updated heading\nChanged.")
    assert work == (2, 0, 2, True) and len(encoded) == 2
    full = SourceMap(prepare(atlas, tmp_path, data, docs))
    assert full.export(runtime_sha256="a"*64) == refitted.export(runtime_sha256="a"*64)
    _, work = change("a", b"New source\nLater addition.")
    retired, work = change("c", None)
    assert work == (2, 0, 2, True)
    assert all(p.source_id != "c" for p in retired.pointers)
    with pytest.raises(ValueError, match="publication"):
        writer.refresh(Atlas.load(tmp_path, atlas.encoder), data)


def test_centered_writer_restores_and_refits_without_old_documents(tmp_path):
    calls = []

    def encode(texts):
        calls.extend(texts)
        return np.stack([np.random.default_rng(int.from_bytes(sha256(t.encode()).digest()))
                         .standard_normal(4096, dtype=np.float32) for t in texts])

    data = {"a": b"Amber Lake\nBlue Valley next to the mountain.",
            "b": b"Blue Valley\nCopper Hills. " * 80, "c": b"Copper Hills\nAmber Lake."}
    atlas = Atlas()
    atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=tmp_path)
    prepared = prepare(atlas, tmp_path, data, encode)
    bank, writer = SourceMapUpdater.centered(prepared, encode, index_sources=data)
    prepared[2].fill(0)
    runtime = "3" * 64
    blob, proof = writer.export_cache(runtime_sha256=runtime)
    assert writer.row_bytes == 3 * 4096 * 4
    with pytest.raises(ValueError, match="runtime"):
        writer.export_cache(runtime_sha256="2" * 64)
    atlas = Atlas.load(tmp_path, atlas.encoder)
    calls.clear()
    for bad, recipe in [(blob[:-1], runtime), (blob, "4" * 64)]:
        with pytest.raises(ValueError, match="receipt"):
            SourceMapUpdater.restore_cache(atlas, tmp_path, encode, bad,
                                           receipt=proof, runtime_sha256=recipe)
    original, writer = SourceMapUpdater.restore_cache(
        atlas, tmp_path, encode, blob, receipt=proof, runtime_sha256=runtime)
    assert not calls and writer.export_cache(runtime_sha256=runtime) == (blob, proof)
    assert original.export(runtime_sha256=runtime) == bank.export(runtime_sha256=runtime)

    for changes, withdrawals in [({}, ["b"]), ({"a": b"Red Lake\nNew valley."}, []),
                                 ({"0": b"New Valley\nCopper Hills. " * 70}, [])]:
        atlas.maintain(add_or_edit_sources=list(changes.items()), withdraw_sources=withdrawals,
                       persist_dir=tmp_path)
        with pytest.raises(RuntimeError, match="generation"):
            writer.export_cache(runtime_sha256=runtime)
        with pytest.raises(ValueError, match="receipt"):
            SourceMapUpdater.restore_cache(atlas, tmp_path, encode, blob,
                                           receipt=proof, runtime_sha256=runtime)
        calls.clear()
        with pytest.raises(ValueError):
            writer.refresh_delta(atlas, {**changes, "extra": b"bad"})
        assert not calls
        result, work = writer.refresh_delta(atlas, changes)
        assert work.encoded_spans == len(calls)
        assert bool(calls) == bool(changes)
        for key in withdrawals:
            del data[key]
        data.update(changes)
        assert work.refit and work.reused_sources == len(data) - len(changes)
        assert writer.row_bytes == len(data) * 4096 * 4
        ref, other = SourceMapUpdater.centered(prepare(atlas, tmp_path, data, encode),
                                                encode, index_sources=data)
        assert result.export(runtime_sha256=runtime) == ref.export(runtime_sha256=runtime)
        blob, proof = writer.export_cache(runtime_sha256=runtime)
        assert (blob, proof) == other.export_cache(runtime_sha256=runtime)
        calls.clear()
        restored, writer = SourceMapUpdater.restore_cache(
            atlas, tmp_path, encode, blob, receipt=proof, runtime_sha256=runtime)
        assert not calls and restored.export(runtime_sha256=runtime) == ref.export(runtime_sha256=runtime)
