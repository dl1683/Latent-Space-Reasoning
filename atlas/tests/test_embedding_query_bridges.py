from collections import namedtuple
from types import SimpleNamespace

import numpy as np
from scipy.sparse import csr_matrix

from atlas.benchmarks.embedding_query_bridges import bridge_plans


def test_counterfactual_changes_only_the_connector_weight():
    pointer = namedtuple("Pointer", "source_id byte_start")
    docs = [pointer(i, 0) for i in range(12)]
    links = csr_matrix(([1., 1.], ([0, 7], [6, 1])), shape=(12, 12))
    bank = SimpleNamespace(_source_pos={i: i for i in range(12)},
                           mentions=SimpleNamespace(links=links),
                           _rerank_links=lambda order, scores: order)
    # Leads share neighbors 8 and 9. Documents 6 and 7 have direct links
    # and must be ineligible even though they match both intermediaries.
    ids = np.array([[8, 9]] * 4 + [[8, 0], [9, 0]] + [[8, 9]] * 2 + [[2, 3]] * 4)
    raw = tuple(docs[i] for i in (6, 7, 4, 5, 9, 0, 1, 2, 3, 8))
    previous = tuple(docs[i] for i in (6, 7, 4, 5, 8, 0, 1, 2, 3, 9))
    arms = bridge_plans(bank, docs[:4], docs[:4], raw, [], previous, ids)
    assert all(plan[:4] == tuple(docs[:4]) for plan in arms.values())
    assert arms["bridge"][4:] == (docs[5], docs[4])
    for name in ("previous", "uniform", "query", "connected"):
        assert arms[name][4:] == (docs[4], docs[5])
    assert bridge_plans(bank, docs[:4], docs[:4], raw, [], (), ids)["previous"] == arms["base"]
