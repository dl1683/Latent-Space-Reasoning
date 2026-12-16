import numpy as np
import pytest
from scipy.sparse import csr_matrix

from atlas.benchmarks.embedding_phrase_route import PhraseRoute, expansion, title_order
from atlas.benchmarks.embedding_verified_frontier import replay


def test_union_counts_distributed_evidence_and_excludes_duplicates():
    lists = dict(early_titles=list(range(32)), direct=list(range(4, 32)),
                 route=list(range(12)) + [31] + list(range(12, 31)))
    assert expansion(lists, {1, 11, 31}) == dict(
        pool_size=12, outside=1, early_titles=1, direct=1, route=0)


def test_title_order_splits_mass_and_falls_back_to_stable_fused_order():
    scores = np.array([1., .9, .9, .1, .2, .3, .4, .5, .6, .7, .8, .85])
    graph = csr_matrix((np.ones(4), ([0, 0, 0, 1], [3, 4, 5, 6])), shape=(12, 12))
    graph = graph.maximum(graph.T)
    assert title_order(scores, graph)[:7].tolist() == [6, 5, 4, 3, 0, 1, 2]
    with pytest.raises(ValueError):
        title_order(scores[:-1], graph)


def test_seeds_transfer_evidence_and_title_mask_removes_edge():
    bodies = [b"North"] + [b"rare island"] + [str(i).encode() for i in range(2, 9)]
    bodies += [b"rare island sea"]
    router = PhraseRoute(bodies)
    graph = csr_matrix(([1], ([1], [9])), shape=(10, 10))
    result = router.priorities(-np.arange(10.), 0, graph)
    assert np.argmax(result["route"]) == np.argmax(result["multi_title"]) == 9
    for name in ("lead_only", "masked"):
        np.testing.assert_array_equal(np.argsort(-result[name]), np.arange(10))


def test_replay_checks_binding_and_budget():
    bodies = [str(i).encode() for i in range(10)]
    router = PhraseRoute(bodies)
    vectors = np.eye(10, 4096, dtype=np.float32)
    bank = bodies, vectors, csr_matrix((10, 10)), vectors[:1], [{0, 9}]

    def run():
        return next(replay(bank, ["Q"], lambda _: vectors[0], residual=True, route=router))

    row = run()
    for name in ("route", "masked", "multi_title", "permuted", "lead_only"):
        assert row[name]["spent"] == row["text"]["spent"]
        assert row[name]["calls"] == 8 and not row[name]["full"]
    bodies.reverse()
    with pytest.raises(ValueError, match="source order"):
        run()
