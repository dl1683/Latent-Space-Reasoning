from hashlib import sha256

import numpy as np
import pytest

from atlas.benchmarks.embedding_mentions import compile_mentions
from atlas.benchmarks.embedding_phrase_route import PhraseRoute
from atlas.benchmarks.portable_directory import build_additive
from atlas.benchmarks.portable_maintenance import Builder, compare
from atlas.benchmarks.portable_pointers import build
from atlas.snapshot import Pointer


def test_revision_rechecks_unchanged_sources_and_preserves_old_snapshot():
    texts = [b"Crimson Bear meets Silver Fox", b"Silver Fox\nStory",
             b"silver fox\nAnother story", b"Crimson Bear\nOther text"]
    data = {sha256(t).hexdigest(): t for t in texts}
    keys = tuple(data)
    rng = np.random.default_rng(42)
    rows = {k: rng.standard_normal(4096, dtype=np.float32) for k in keys}
    prior = None
    for i, (order, edges) in enumerate(((keys[:2], 1), (keys, 1),
                                        ((keys[3], keys[0], keys[1]), 2))):
        pin = sha256(bytes([i])).hexdigest()
        added = set(order).difference(prior.parts if prior else ())
        current = Builder(order, {k: data[k] for k in added}, {k: rows[k] for k in added},
                          bank_digest=pin, prior=prior)
        clean = Builder(order, {k: data[k] for k in order}, {k: rows[k] for k in order},
                        bank_digest=pin)
        assert current.artifacts == clean.artifacts
        spans = [Pointer(j, k, "1", 0, len(data[k]), k, 1, 1) for j, k in enumerate(order)]
        links = compile_mentions(spans, data)
        assert links.nnz == edges
        assert current.artifacts[0] == build_additive(
            np.stack([rows[k] for k in order]), links, row_keys=order, bank_digest=pin, fixed=True)
        assert current.artifacts[2] == build(PhraseRoute([data[k] for k in order]),
                                             bank_digest=pin, source_digests=order)
        if prior:
            assert current.parts[keys[0]] is prior.parts[keys[0]]
        prior = current
    k = keys[2]
    with pytest.raises(ValueError, match="new bank"):
        Builder(keys, {k: data[k]}, {k: rows[k]}, bank_digest=pin, prior=prior)
    with pytest.raises(ValueError, match="digest mismatch"):
        Builder(keys, {k: b"wrong"}, {k: rows[k]}, bank_digest="aa"*32, prior=prior)
    with pytest.raises(ValueError, match="matching"):
        Builder(keys, {k: data[k]}, {}, bank_digest="aa"*32, prior=prior)
    assert prior.artifacts == clean.artifacts
    trials = compare((order, {k: data[k] for k in order}, {k: rows[k] for k in order}, pin),
                     (keys, data, rows, "aa"*32))
    assert len(trials) == 6 and sum(t[0] for t in trials) == 3
