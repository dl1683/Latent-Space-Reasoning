import numpy as np
import pytest
from scipy.sparse import csr_matrix

from atlas.benchmarks.portable_pointer_expansion import discoveries, expand


def test_outside_pointers_and_prefix_protection():
    graph = csr_matrix(([.3, .7, .2, .6], ([0, 0, 1, 1], [3, 8, 8, 9])), shape=(10, 10))
    plan = list(range(8))
    sizes = [1]*8 + [4, 2]
    assert expand(plan, sizes, graph) == [0, 1, 8, 9, 2, 3, 4, 5]
    assert expand(plan, sizes, graph, pool=set(plan)) == [0, 1, 3, 2, 4, 5, 6, 7]
    assert expand(plan, sizes, graph, policy="lead") == [0, 8, 3, 1, 2, 4, 5, 6]
    assert expand(plan, sizes, graph, policy="delayed") == [0, 1, 2, 3, 8, 9, 4, 5]
    assert expand(plan, sizes, graph, policy="delayed", matched=True) == [0, 1, 2, 3, 8]
    assert expand(plan[:2], sizes, graph, matched=True) == plan[:2]
    assert expand([], sizes, graph) == []
    with pytest.raises(ValueError):
        expand(plan, sizes[:-1], graph)
    with pytest.raises(ValueError):
        expand(plan, sizes, graph, policy="other")


def test_matched_budget_skips_oversized_and_duplicate_destinations():
    graph = csr_matrix(([.2, .9, .8], ([0, 0, 1], [8, 9, 8])), shape=(10, 10))
    sizes = [1]*9 + [4096]
    plan = list(range(8))
    assert expand(plan, sizes, graph, matched=True) == [0, 1, 8, 2, 3, 4, 5, 6]
    assert expand(plan, sizes, graph, permutation=np.arange(10)) == expand(plan, sizes, graph)


def test_credit_only_full_budget_discoveries():
    row = dict(panel="p", ordinal=0, supports=2, lead_hit=1, in_pool=1,
               base4_full=0, matched4_full=0, base4_calls=4, matched4_calls=4,
               base4_bytes=12, matched4_bytes=12, base8_calls=8, matched8_calls=7,
               base8_bytes=24, matched8_bytes=22, base8_full=0, matched8_full=1)
    prior = dict(panel="p", ordinal="0", supports=2, missing="0", dense_8=1, joint_8=0, base_8=0)
    result, = discoveries([row], [prior])
    assert result["gain"] == 1 and result["new_vs_union"] == 0
    prior["dense_8"] = 0
    result, = discoveries([row], [prior])
    assert result["new_vs_union"] == 1
    with pytest.raises(ValueError):
        list(discoveries([dict(row, matched8_calls=9)], [prior]))
