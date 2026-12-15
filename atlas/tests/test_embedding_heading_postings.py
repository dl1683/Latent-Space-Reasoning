from hashlib import sha256

import numpy as np
import pytest

from atlas.benchmarks.embedding_heading_postings import HeadingPostings
from atlas.benchmarks.embedding_source_map import SourceMap, prepare
from atlas.benchmarks.embedding_source_update import SourceMapUpdater
from atlas.engine import Atlas


def test_phrases_are_verified_in_one_body_and_drop_ambiguity():
    data = {"a": b"Silver Town\nBright", "b": b"Quiet Lake\nSun rises",
            "c": b"Empty Star\n", "d": b"Orange Beach\nbright sky Bright Sun Bright Sun"}
    index = HeadingPostings().update(data, data)
    data["e"] = b"Bright Sun\nBright sun"
    index = index.update({"e": data["e"]}, data)
    links = index.links(data)
    assert links.nnz == 1 and links[3, 4] == pytest.approx(1 / 3 ** .5)
    data["f"] = b"BRIGHT SUN\nInteresting."
    index = index.update({"f": data["f"]}, data)
    assert index.links(data).nnz == 0
    del data["f"]
    index = index.update({}, data)
    assert (links != index.links(data)).nnz == 0


def test_compaction_preserves_earliest_occurrence_and_drops_removed_entries():
    index = HeadingPostings()
    data = {}
    for i in range(17):
        key = str(i)
        data[key] = b"Green Apple\n" if not i else b"Example Title\nGreen apple green apple"
        index = index.update({key: data[key]}, data)
    assert len(index.blocks) == 1
    links = index.links(data)
    assert links.nnz == 16 and links.sum() == 16
    del data["0"]
    smaller = index.update({}, data)
    assert smaller.nbytes < index.nbytes
    assert smaller.links(data).nnz == 0


def test_delta_consumes_only_verified_changes_and_recovers_after_rejection(tmp_path):
    encoded = []

    def encode(texts):
        encoded.extend(texts)
        return np.stack([np.random.default_rng(int(sha256(t.encode()).hexdigest(), 16))
                         .standard_normal(4096).astype(np.float32) for t in texts])

    atlas = Atlas()
    data = {"a": b"River Town\nOrange Fox lives here.", "b": b"Cold Shore\nQuiet."}
    atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=tmp_path)
    original = SourceMap(prepare(atlas, tmp_path, data, encode))
    writer = SourceMapUpdater(original, encode, index_sources=data)
    reference = SourceMapUpdater(original, encode)
    assert writer.posting_bytes > 0 and not reference.posting_bytes
    for key, raw in (("d", b"Orange Fox\nFour paws."), ("c", b"Orange Fox\nAmbiguous."),
                     ("c", b"Lonely Pine\nForest."), ("d", None)):
        if raw is not None:
            data[key] = raw
            atlas.maintain(add_or_edit_sources=[(key, raw)], persist_dir=tmp_path)
        else:
            del data[key]
            atlas.maintain(withdraw_sources=[key], persist_dir=tmp_path)
        encoded.clear()
        if raw is not None:
            with pytest.raises(ValueError, match="exactly"):
                writer.refresh_delta(atlas, {})
            with pytest.raises(ValueError, match="unverified"):
                writer.refresh_delta(atlas, {key: b"wrong"})
            assert not encoded
        bank, work = writer.refresh_delta(atlas, {key: raw} if raw else {})
        assert len(encoded) == work.encoded_spans == int(raw is not None)
        full, _ = reference.refresh(atlas, data)
        assert bank.export(runtime_sha256="e"*64) == full.export(runtime_sha256="e"*64)
    data["b"] = b"Silver Moon\nChanged."
    atlas.maintain(add_or_edit_sources=[("b", data["b"])], persist_dir=tmp_path)
    with pytest.raises(ValueError, match="contributors"):
        writer.refresh_delta(atlas, {"b": data["b"]})
    assert writer.refresh(atlas, data)[1].refit
    assert writer.refresh_delta(atlas, {})[1].encoded_spans == 0
