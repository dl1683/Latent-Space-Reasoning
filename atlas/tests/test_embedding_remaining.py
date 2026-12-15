import numpy as np
import pytest
from scipy.sparse import csr_matrix

from atlas.benchmarks import embedding_remaining as remaining


def test_training_removes_actual_lead_even_when_it_is_irrelevant():
    rows = np.eye(66, 4096, dtype=np.float32)
    queries = rows[[0, 1]]
    bank = ([b"record"]*66, rows, csr_matrix((66, 66)), queries, [{0, 65}, {2, 65}])
    _, _, _, leads, pool, labels = remaining.examples(bank)
    assert np.array_equal(leads.numpy(), queries)
    assert 0 not in pool[0] and 1 not in pool[1]
    assert pool[0][labels[0] > 0].tolist() == [65]
    assert pool[1][labels[1] > 0].tolist() == [2, 65]
    assert labels.sum(dim=1).tolist() == [1., 1.]
    assert len(set(pool[0].tolist())) == 64
    with pytest.raises(ValueError, match="remaining"):
        remaining.examples((*bank[:-1], [{0}, {1, 2}]))


def test_conditional_scores_match_precomputed_two_row_map():
    rng = np.random.default_rng(27)
    rows, neighbors = rng.normal(size=(2, 32, 4096))
    weights = rng.normal(size=(4, 4096))
    query = rng.normal(size=4096)
    question_map = rows*weights[0] + neighbors*weights[2]
    lead_map = rows*weights[1] + neighbors*weights[3]
    for lead in (0, 4):
        expected = np.argsort(-(question_map @ query + lead_map @ rows[lead]), kind="stable")
        assert np.array_equal(remaining.rank(rows, neighbors, query, lead, weights), expected)


def test_first_read_is_verified_before_reranking(monkeypatch):
    rows = np.eye(10, 4096, dtype=np.float32)
    bank = ([b"1234"]*10, rows, csr_matrix((10, 10)), rows[:1], [{0, 1}])
    weights = np.zeros((4, 4, 4096), dtype=np.float32)
    weights[:, 0] = 1
    row, = remaining.evaluate(weights, bank)
    for name in remaining.ARMS:
        assert row[name] and row[name+"_opens"] == 8 and row[name+"_bytes"] == 32
    monkeypatch.setattr(remaining.OpenLedger, "open", lambda *args: None)
    monkeypatch.setattr(remaining, "rank", lambda *args: pytest.fail("unverified read"))
    with pytest.raises(RuntimeError, match="unverified lead"):
        remaining.evaluate(weights, bank)
