from types import SimpleNamespace

import numpy as np
import pytest
from scipy.sparse import csr_matrix
import torch

from atlas.benchmarks.embedding_corpus_votes import Incoming, assess


def test_incoming_order_and_local_ablation():
    active = [True]

    def validate():
        if not active[0]:
            raise RuntimeError("stale")

    docs = SimpleNamespace(project=lambda q: torch.tensor([0., 0., 1., 0., 0., 0., .5]))
    rank = SimpleNamespace(_binding=SimpleNamespace(validate=validate), _pointers=tuple(reversed(range(7))),
                           _query=lambda v: v, _follow=object(), _rows=SimpleNamespace(documents=docs))
    links = csr_matrix(([.8, .2, 1.], ([0, 0, 4], [5, 1, 6])), shape=(7, 7))
    graph = SimpleNamespace(index=SimpleNamespace(pointers=tuple(range(7))), links=links)
    bank = Incoming(rank, graph)
    scores = bank.scores(None, joint=True)
    seeds = (0, 1, 2, 3)
    assert bank.propose(scores, seeds) == (6, 5)
    assert bank.propose(scores, seeds, mode="local") == (5,)
    assert bank.propose(scores, seeds, mode="direct") == (4,)
    with pytest.raises(ValueError, match="nonnegative"):
        bank.propose(np.full(7, np.nan), seeds)
    active[0] = False
    with pytest.raises(RuntimeError, match="stale"):
        bank.propose(scores, seeds)


def test_outside_scores_use_verified_sentence_ranges_and_subtract_base():
    labels = [{"a": {(2, 4)}, "b": {(4, 6)}, "c": {(2, 4)}}]
    arms = {"base": {"a": [(2, 4)], "b": [(4, 5)]},
            "vote": {"b": [(4, 6)], "c": [(2, 4)]}}
    totals, scores = assess(labels, [(arms, {"c"})], set(), dict.fromkeys("abc", b"x\ntext"))
    assert (totals["missing"], totals["outside"], totals["later"]) == (1, 2, 1)
    assert (scores["vote"]["extra"], scores["vote"]["lost"]) == (1, 1)
    assert scores["vote"]["recovered"] == 0
