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


def test_version_changes_and_invalid_partitions_are_rejected():
    raw, candidate, spans = source()
    session = ReadSession("pin", lambda *args: raw[args[-2]:args[-1]], calls=1)
    assert session.read(candidate, spans, max_range=1023) is None
    assert session.read(candidate, spans, max_range=2048) == (0, raw[:spans[1].byte_end])
    assert session.read(candidate, spans) is None
    with pytest.raises(ValueError, match="changed"):
        session.read(candidate, [replace(s, source_version="v2") for s in spans])
    with pytest.raises(ValueError, match="partition"):
        session.read(candidate, [spans[0], spans[2]])
    with pytest.raises(ValueError, match="invalid start"):
        session.read(candidate, spans, start=2)
    assert session.calls == 1 and not session.opened
