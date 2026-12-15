import numpy as np
import pytest

from atlas.benchmarks.embedding_implicit import Relation, evaluate, plans, unit


def test_relation_matches_primal_and_keeps_candidate_identity():
    rng = np.random.default_rng(27)
    rows = unit(rng.normal(size=(12, 7)))
    # Seed 27 swaps the first two rows at this size. Use distinct origins.
    edges = [(0, 1), (3, 8), (0, 2), (5, 9), (10, 11)]
    model = Relation(rows, edges)
    x = unit(rows - rows.mean(0))
    start, end = np.array(edges).T
    a, b = x[start], x[end]
    primal = np.linalg.solve(a.T @ a + np.eye(7), a.T @ b)
    np.testing.assert_allclose(model.predict(rows), unit(x @ primal), atol=1e-5)
    assert not np.allclose(model.predict(rows), model.predict(rows, shuffled=True))
    q = rows[0]
    orders = plans(model, rows, edges, q)
    for order in orders.values():
        assert sorted(order) == list(range(len(rows)))
        assert tuple(order[:4]) == tuple(orders["query"][:4])
    with pytest.raises(ValueError, match="source overlap"):
        evaluate(model, {"a"}, ({"a": b"data"}, [], set()), None, None)


def test_empty_edges_and_invalid_vectors_fail():
    with pytest.raises(ValueError, match="no training"):
        Relation(np.eye(2), [])
    with pytest.raises(ValueError, match="nonzero"):
        unit(np.zeros(3))
