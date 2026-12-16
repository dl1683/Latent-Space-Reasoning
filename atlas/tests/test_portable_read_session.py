from dataclasses import replace
from hashlib import sha256

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from atlas.benchmarks.portable_directory import Directory, build_additive
from atlas.benchmarks.portable_read_session import ReadSession
from atlas.benchmarks.portable_remaining import Reader, export
from atlas.chunk import chunk_bytes


def source():
    raw = b"x"*1024 + b"y"*1024 + b"z"*200
    candidate = dict(id="a", bytes=len(raw), sha256=sha256(raw).hexdigest())
    return raw, candidate, chunk_bytes("a", raw, source_version="v1")


def test_resume_from_middle_and_pass_completed_receipt_to_follow():
    raw, candidate, spans = source()
    ids = ["a", "b"]
    vectors = np.eye(2, 4096, dtype=np.float32)
    graph = csr_matrix((2, 2))
    blob, pin = export(ids, [raw, b"next"], vectors, graph, runtime="test")
    reader = Reader(blob, digest=pin, runtime="test")
    packed, receipt = build_additive(vectors, graph, bank_digest=pin, row_keys=ids, fixed=True)
    directory = Directory(packed, digest=receipt, bank_digest=pin)
    calls = []

    def fetch(snapshot, key, version, start, end):
        assert (snapshot, key, version) == (pin, "a", "v1")
        calls.append((start, end))
        return raw[start:end]

    session = ReadSession(pin, fetch)
    end = spans[1].byte_end
    assert session.read(candidate, spans, start=1024, max_range=1024) == (1024, raw[1024:end])
    assert session.read(candidate, spans, start=1024) is None
    assert session.read(candidate, spans) == (0, b"x"*1024)
    assert session.opened == []
    with pytest.raises(ValueError, match="prior receipt"):
        reader.orient(directory, vector=vectors[0], opened=session.opened, follow_id="a")
    assert session.read(candidate, spans) == (end, raw[end:])
    assert session.read(candidate, spans) is None
    assert calls == [(1024, end), (0, 1024), (end, len(raw))]
    assert session.spent == len(raw) and session.opened == [candidate]
    next_read, = reader.orient(directory, vector=vectors[0], opened=session.opened, follow_id="a")
    assert next_read["id"] == "b"


def test_corrupt_second_chunk_does_not_commit_first():
    raw, candidate, spans = source()
    end = spans[1].byte_end
    replies = iter([b"x"*end, raw[:1024]])
    session = ReadSession("pin", lambda *args: next(replies), max_bytes=end+1024)
    with pytest.raises(ValueError, match="unverified"):
        session.read(candidate, spans, max_range=2048)
    assert session.opened == [] and session.spent == end and session.calls == 1
    assert session.read(candidate, spans) == (0, raw[:1024])
    assert session.read(candidate, spans) is None
    session = ReadSession("pin", lambda *args: raw)
    with pytest.raises(ValueError, match="whole-source"):
        session.read(dict(candidate, sha256="a"*64), spans)
    assert not session.opened


def test_version_changes_partial_span_sets_and_invalid_starts():
    raw, candidate, spans = source()
    session = ReadSession("pin", lambda *args: raw[args[-2]:args[-1]], calls=1)
    assert session.read(candidate, spans, max_range=1023) is None
    assert session.read(candidate, spans, max_range=2048) == (0, raw[:spans[1].byte_end])
    assert session.read(candidate, spans) is None
    with pytest.raises(ValueError, match="changed"):
        session.read(candidate, [replace(s, source_version="v2") for s in spans])
    partial = ReadSession("pin", lambda *args: raw[args[-2]:args[-1]])
    assert partial.read(candidate, [spans[1]], start=spans[1].byte_start) == (
        spans[1].byte_start, raw[spans[1].byte_start:spans[1].byte_end]
    )
    assert partial.opened == []
    with pytest.raises(ValueError, match="invalid start"):
        session.read(candidate, spans, start=2)
    assert session.calls == 1 and not session.opened


def test_overlapping_spans_are_read_and_verified():
    raw = b"x" * 1100 + b"y" * 1100
    candidate = dict(id="a", bytes=len(raw), sha256=sha256(raw).hexdigest())
    spans = chunk_bytes("a", raw, source_version=sha256(raw).hexdigest()[:16],
                        min_bytes=512, max_bytes=1024, overlap_bytes=64)
    calls = []
    session = ReadSession("pin", lambda pin, key, version, start, end: (
        calls.append((start, end)) or raw[start:end]
    ), max_bytes=len(raw))
    start, fetched = session.read(candidate, spans)
    assert (start, fetched) == (0, raw)
    assert session.opened == [candidate]
    assert len(calls) == 1


def test_newly_offered_spans_extend_one_read_session():
    raw, candidate, spans = source()
    session = ReadSession("pin", lambda pin, key, version, start, end: raw[start:end],
                          max_bytes=4096)
    middle = spans[1]
    assert session.read(candidate, [middle], start=middle.byte_start) == (
        middle.byte_start, raw[middle.byte_start:middle.byte_end]
    )
    assert session.opened == []
    assert session.read(candidate, spans) == (0, raw[:spans[0].byte_end])
    assert session.opened == []
    final = spans[2]
    assert session.read(candidate, spans) == (
        final.byte_start, raw[final.byte_start:final.byte_end]
    )
    assert session.opened == [candidate]


def test_core_receipts_bind_exact_overlapping_spans_to_generation():
    from types import SimpleNamespace

    raw = b"x" * 1100 + b"y" * 1100
    digest = sha256(raw).hexdigest()
    candidate = dict(id="a", bytes=len(raw), sha256=digest)
    spans = chunk_bytes("a", raw, source_version=digest[:16], min_bytes=512,
                        max_bytes=1024, overlap_bytes=64)
    pinned = [SimpleNamespace(**{**s.__dict__, "epoch_id": 4, "data_version": 9}) for s in spans]
    session = ReadSession("pin", lambda *a: raw[a[-2]:a[-1]], max_bytes=len(raw),
                          core_pin=(4, 9))
    session.read(candidate, pinned)
    receipts = session.core_opened
    assert len(receipts) == len(spans)
    assert all(r["epoch_id"] == 4 and r["data_version"] == 9 for r in receipts)
    assert all(r["byte_start"] == s.byte_start and r["byte_end"] == s.byte_end
               and r["sha256"] == s.sha256 and r["chunk_sha256s"] == [s.sha256]
               for r, s in zip(receipts, spans, strict=True))
