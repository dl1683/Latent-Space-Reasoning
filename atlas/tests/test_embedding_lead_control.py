import numpy as np

from atlas.benchmarks.embedding_lead_control import features, intervention


def test_unchanged_lead_nearest_rival_and_eligibility():
    scores = np.array([.8, .61, .59, .6, .1])
    assert intervention(scores, {0, 3, 4}) == (0, 3, 1)
    assert intervention(scores, {3, 4}) is None
    assert intervention(scores, {0}) is None


def test_hidden_row_contributes_no_affinity_or_link():
    scores = np.array([.8, .6, .5, .2])
    affinity = np.array([1., .9, .4, .1])
    edges = np.array([0., 1., 0., 0.])
    result = features(scores, affinity, edges, 1)
    assert result["second"] == .5 and result["linked"] == 0
    assert result["related"] == .4
    assert features(scores, affinity, edges, 2)["linked"] == 1
    affinity[1] = -1.
    edges[1] = 0.
    assert features(scores, affinity, edges, 1) == result


def test_promotion_uses_only_the_active_lead_and_preserves_order():
    from types import SimpleNamespace
    from atlas.benchmarks.embedding_lead_control import read_orders
    codes = np.zeros((17, 512), dtype=np.uint8)
    codes[2] = 255
    table = SimpleNamespace(codes=codes, signs=np.ones(4096),
                            scores=lambda _: np.arange(17., 0., -1))
    bank = SimpleNamespace(_binding=SimpleNamespace(validate=lambda: None),
                           table=table, pointers=tuple(range(17)), expand=lambda order: order)
    plans = read_orders(bank, np.ones(4096))
    assert plans["base"] == tuple(range(16))
    assert plans["residual"] == (0, 2, 1, *range(3, 16))
    assert plans["rotated"][:2] == (0, 10)
