from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import pytest

from atlas.benchmarks.embedding_mentions import MentionIndex, compile_mentions


def test_cross_span_mentions_exclude_ambiguity_and_self(tmp_path):
    from atlas.benchmarks.verified_opens import OpenLedger

    raw = {"a": b"Orange Tiger\nOrange Tiger Crimson Bear Silver Fox",
           "b": b"Crimson Bear\nStory", "c": b"Silver Fox\nStory",
           "d": b"silver fox\nOther", "e": b"Yellow Rabbit\nStory"}
    pointers = []
    from collections import namedtuple

    Span = namedtuple("Span", "source_id byte_start byte_end sha256")
    for key, data in raw.items():
        cuts = [0, len(data)]
        if key == "a":
            cuts.insert(1, data.index(b"Bear"))
        for left, right in zip(cuts, cuts[1:]):
            pointers.append(Span(key, left, right, sha256(data[left:right]).hexdigest()))
    bank = SimpleNamespace(rank=SimpleNamespace(_binding=SimpleNamespace(validate=lambda: None)),
                           pointers=pointers, pos={p: i for i, p in enumerate(pointers)})
    index = MentionIndex(bank, raw)
    assert index.links.nnz == 2
    assert index.nbytes == 2 * 8 + 7 * 4
    seeds = (pointers[1], *pointers[3:])
    assert index.propose(seeds) == (pointers[2],)
    assert index.propose(seeds, np.zeros(6)) == ()
    assert index.propose(pointers[:4]) == ()
    paths = {key: tmp_path / key for key in raw}
    for key, path in paths.items():
        path.write_bytes(raw[key])
    ledger = OpenLedger(paths, 5, 1024)
    pairs = index.read(ledger, "q", seeds, [pointers[0]])
    assert [p for p, _ in pairs] == [*seeds, pointers[2]]
    assert pairs[-1][1] == raw["b"] and ledger.verified == 5
    paths["b"].write_bytes(b"edited")
    with pytest.raises(RuntimeError, match="unverified"):
        index.read(OpenLedger(paths, 5, 1024), "q", seeds)
    with pytest.raises(ValueError, match="contiguous"):
        compile_mentions(pointers, {**raw, "a": b"altered"})
