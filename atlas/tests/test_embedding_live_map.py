from hashlib import sha256

import numpy as np
import pytest

from atlas.benchmarks.embedding_source_map import SourceMap, live_center, prepare, rotate, sign_sum
from atlas.benchmarks.embedding_source_update import SourceMapUpdater
from atlas.engine import Atlas


def test_exact_sign_sum_and_inverse_transform():
    rng = np.random.default_rng(31)
    codes = rng.integers(256, size=(517, 512), dtype=np.uint8)
    signs = rng.choice([-1, 1], size=4096).astype(np.float32)
    total = sign_sum(codes)
    np.testing.assert_array_equal(total, sign_sum(codes[:133]) + sign_sum(codes[133:]))
    assert not sign_sum(codes[:0]).any()
    center = live_center(total, len(codes), signs)
    expected = (np.unpackbits(codes, axis=1).mean(0) * 2 - 1) * np.sqrt(np.pi / 8192)
    np.testing.assert_allclose(rotate(center, signs), expected, atol=1e-8)


def test_live_original_edits_withdrawal_retry_and_restart(tmp_path):
    texts = []
    reject = False

    def encode(batch):
        if reject:
            raise RuntimeError("encoder unavailable")
        texts.extend(batch)
        return np.stack([np.random.default_rng(int(sha256(t.encode()).hexdigest(), 16))
                         .standard_normal(4096).astype(np.float32) for t in batch])

    data = {"a": b"Lake Town\nOrange Fox runs.", "b": b"Orange Fox\nRed sky.",
            "c": b"Water Lake\nClear day."}
    atlas = Atlas()
    atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=tmp_path)
    initial = SourceMap(prepare(atlas, tmp_path, data, encode), "live")
    runtime = "d"*64
    blob, receipt = initial.export(runtime_sha256=runtime)
    atlas = Atlas.load(tmp_path, atlas.encoder)
    restored = SourceMap.restore(atlas, tmp_path, blob, receipt=receipt, runtime_sha256=runtime)
    assert restored.live
    writer = SourceMapUpdater(restored, encode, index_sources=data)
    for key, raw in [("b", b"Renamed Source\n" + b"Another sentence. " * 180),
                     ("a", None), ("b", None), ("a", b"Restored Lake\nSnow falls.")]:
        texts.clear()
        if raw is None:
            del data[key]
            atlas.maintain(withdraw_sources=[key], persist_dir=tmp_path)
            change = {}
        else:
            data[key] = raw
            change = {key: raw}
            atlas.maintain(add_or_edit_sources=list(change.items()), persist_dir=tmp_path)
            reject = True
            with pytest.raises(RuntimeError, match="encoder unavailable"):
                writer.refresh_delta(atlas, change)
            reject = False
        updated, work = writer.refresh_delta(atlas, change)
        assert not work.refit
        assert len(texts) == work.encoded_spans
        if raw is None:
            assert not texts
        elif len(raw) > 1024:
            assert len(texts) > 1
        assert work.reused_sources == len(data) - len(change)
        full = SourceMap(prepare(atlas, tmp_path, data, encode), "live")
        assert updated.export(runtime_sha256=runtime) == full.export(runtime_sha256=runtime)
        assert updated.live
    rebuilt, work = writer.refresh(atlas, data, refit=True)
    assert rebuilt.live and work.refit
