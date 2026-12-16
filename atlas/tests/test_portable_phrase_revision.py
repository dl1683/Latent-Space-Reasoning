from hashlib import sha256

import numpy as np
import pytest

from atlas.benchmarks.embedding_phrase_route import PhraseRoute
from atlas.benchmarks.portable_phrase_revision import PhraseState
from atlas.benchmarks.portable_pointers import Pointers, build


def update(texts, prior=None):
    bodies = [t.encode() for t in texts]
    data = {sha256(b).hexdigest(): b for b in bodies}
    additions = {k: b for k, b in data.items() if prior is None or k not in prior.digests}
    result = PhraseState(data, additions, prior=prior)
    clean = PhraseRoute(bodies)
    for field in ("indptr", "indices", "data"):
        np.testing.assert_array_equal(getattr(result.links, field), getattr(clean.links, field))
    opts = dict(bank_digest="ab"*32, source_digests=data)
    assert build(result, **opts) == build(clean, **opts)
    return result


def test_crossing_frequency_threshold_in_both_directions():
    texts = ["pear alder", "pear maple", "pear willow", "pear birch", "orange", "peach"]
    first = update(texts)
    assert first.links.nnz == 12
    more = texts[:4] + ["pear plum", "peach"]
    second = update(more, first)
    assert second.links.nnz == 0 and second.rescored == 5
    third = update(texts, second)
    assert third.rescored == 5 and third.links.nnz == 12
    assert update(texts, third).rescored == 0


def test_reordering_and_resize_rebuild_scores_without_requiring_old_bytes():
    texts = ["dog rose", "rose flower", "flower blue", "apple", "orange"]
    state = update(texts)
    for batch in (texts[::-1], texts + ["pear"], texts[1:]):
        assert update(batch, state).rescored == len(batch)
    moved = update(["peach", *texts[:-1]], state)
    assert moved.rescored == 1
    blob, pin = build(moved, bank_digest="ab"*32, source_digests=moved.digests)
    with pytest.raises(ValueError):
        Pointers(blob, digest=pin, bank_digest="bc"*32, count=len(texts))
    with pytest.raises(ValueError):
        PhraseState(["ff"*32], {"ff"*32: b"bad"}, prior=state)


def test_equivalence_across_repeated_replacements():
    rng = np.random.default_rng(702)
    words = "orange oak cotton blue pear granite bay cedar north lake plum hill stream moss barley".split()
    state = None
    texts = {}
    for i in range(18):
        for _ in range(86 if i == 0 else 3):
            body = " ".join(rng.choice(words, 8))
            texts[sha256(body.encode()).hexdigest()] = body
        if i:
            for k in rng.choice(list(texts), 3, replace=False):
                del texts[k]
        state = update([texts[k] for k in sorted(texts)], state)
