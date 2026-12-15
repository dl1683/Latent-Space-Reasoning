from hashlib import sha256

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from atlas.benchmarks.embedding_pair_rows import PairRows, diagnose, evaluate, read
from atlas.benchmarks.verified_opens import OpenLedger


def test_pair_scores_equal_materialized_rows_and_keep_lead():
    rows = np.eye(5, dtype=np.float32)
    graph = csr_matrix(([1, 1, 1], ([2, 3, 3], [3, 2, 4])), shape=(5, 5))
    pairs = PairRows(rows, graph)
    assert len(pairs.a) == 2
    scores = np.array([.55, .51, .49, .45, .01], dtype=np.float32)
    dense = rows[pairs.a] + rows[pairs.b]
    dense /= np.linalg.norm(dense, axis=1, keepdims=True)
    assert np.allclose(dense @ scores, (scores[pairs.a]+scores[pairs.b])*pairs.inverse)
    assert pairs.rank(scores, np.arange(5)).tolist() == [0, 2, 3, 1, 4]
    rows[3] = -rows[2]
    with pytest.raises(ValueError, match="pair norm"):
        PairRows(rows, graph)


def test_charge_only_affordable_distinct_verified_whole_sources(tmp_path):
    bodies = [b"too big", b"ab", b"abcd", b"c"]
    paths = {i: tmp_path / str(i) for i in range(len(bodies))}
    for i, path in paths.items():
        path.write_bytes(bodies[i])
    receipts = [(len(b), sha256(b).hexdigest()) for b in bodies]
    ledger = OpenLedger(paths, 2, 3)
    assert read(ledger, receipts, [1, 0, 1, 2, 3]) == {1, 3}
    assert ledger.calls == ledger.verified == 2 and ledger.bytes_read == 3
    paths[3].write_bytes(b"x")
    with pytest.raises(RuntimeError, match="unverified"):
        read(OpenLedger(paths, 2, 3), receipts, range(4))


def test_affordable_lead_and_actual_question_spend():
    bodies = [b"over budget", b"x", b"yy", b"zzzz", b"w"]
    graph = csr_matrix(([1], ([1], [3])), shape=(5, 5))
    args = (bodies, np.eye(5, dtype=np.float32), graph, [[1., .9, .4, .3, .2]], [{1, 3}])
    full, _, _ = evaluate(*args, budgets=((2, 6),))
    capped, _, _ = evaluate(*args, budgets=((2, 6),), matched=True)
    assert full[0]["question_bytes"] == capped[0]["question_bytes"] == 3
    for arm in ("mentions", "pairs", "endpoint"):
        assert full[0][arm] and full[0][arm+"_bytes"] == 5
        assert not capped[0][arm] and capped[0][arm+"_bytes"] <= 3
        assert capped[0][arm+"_opens"] == 2


def test_diagnosis_separates_link_availability_from_affordability():
    rows = np.eye(12, dtype=np.float32)
    query = np.arange(12, 0, -1, dtype=np.float32)
    links = csr_matrix(([1], ([0], [9])), shape=(12, 12))
    sizes = [1]*12
    sizes[9] = 10
    blocked, missing, complete = diagnose(
        sizes, rows, links, [query]*3, [{0, 9}, {0, 11}, {0, 1}])
    assert blocked["missing_linked"] and not blocked["fits"]
    assert not blocked["endpoint"] and blocked["at_cap"]
    assert not missing["missing_linked"] and missing["fits"]
    assert missing["latent_count"] == 3
    assert missing["latent_reach"] and missing["question_reach"]
    assert complete["question"] and not complete["latent_count"]
    assert not blocked["latent_reach"] and not complete["question_reach"]
