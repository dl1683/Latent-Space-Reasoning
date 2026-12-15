import numpy as np
from scipy.sparse import csr_matrix

from atlas.benchmarks.embedding_anchor_navigation import evaluate, orders


def test_anchor_keeps_lead_and_promotes_incoming_mentions_by_query():
    rows = np.eye(5)
    q = np.array([1., .7, .6, .4, .5])
    links = csr_matrix(([1., 1.], ([3, 0], [0, 4])), shape=(5, 5))
    plans = orders(rows, links.maximum(links.T), q)
    assert plans["question"] == [0, 1, 2, 4, 3]
    assert plans["anchor"] == [0, 1, 2, 3, 4]
    assert plans["mentions"] == [0, 4, 3, 1, 2]
    a, totals = evaluate(rows, links, [q], [{0, 3, 4}], limits=(2, 3), permutations=20)
    assert not a[0]["mentions"] and a[0]["mentions_extra"]
    assert a[1]["mentions"] and not a[1]["question"] and not a[1]["anchor"]
    assert not totals[2].any() and 0 < totals[3].sum() < 20


def test_no_mentions_preserves_query_and_wrong_lead_is_charged():
    rows = np.eye(4)
    q = np.array([1., .1, .7, .6])
    a, totals = evaluate(rows, csr_matrix((4, 4)), [q], [{2, 3}], limits=(2, 3), permutations=5)
    assert not a[0]["first"] and a[0]["question_extra"] and not a[0]["anchor_extra"]
    assert not a[0]["mentions"] and a[1]["mentions"] == a[1]["question"] == 1
    assert not totals[2].any() and totals[3].all()
