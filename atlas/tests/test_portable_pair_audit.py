import numpy as np
import pytest
from scipy.sparse import csr_matrix

from atlas.benchmarks.portable_directory import Directory, build_additive
from atlas.benchmarks.portable_pair_audit import audit, orient, partner_first


def test_partner_adds_a_direction_missing_from_the_lead():
    a, b, c = np.eye(3, 4096, dtype=np.float32)
    rows = np.stack([a, a + .1*c, b, -b, a])
    snapshot, pin = build_additive(rows, csr_matrix((5, 5)), bank_digest="a"*64,
                                   row_keys=list("abcde"), fixed=True)
    directory = Directory(snapshot, digest=pin, bank_digest="a"*64)
    calls = []

    def gather(ids):
        calls.extend(ids)
        return rows[ids]

    ranking, scores = orient(directory, 4*a+3*b, gather)
    assert sorted(calls) == list(range(5))
    assert scores["gain"] == pytest.approx(.36)
    assert scores["pair"] == pytest.approx(1.)
    rank = scores["partner_rank"]
    assert ranking[rank-1] == 2
    assert partner_first(directory, ranking, [1]*5, rank) == [0, 2, 4, 1, 3]
    sizes = [3000, 1, 1100, 1, 1]
    assert partner_first(directory, ranking, sizes, rank) == directory.plan(ranking, sizes)
    _, absent = orient(directory, 4*a+3*b, gather, exclude=[2])
    assert absent["gain"] == 0


def test_paired_open_budget_and_weakest_exclusion():
    a, b, c = np.eye(3, 4096, dtype=np.float32)
    bank = ([b"a", b"b", b"c"], np.stack([a, b, a+.1*c]), None,
            np.stack([4*a+3*b]), [{0, 1}])
    intact, missing = audit({"test": bank})
    assert intact["joint_2"] == intact["base_8"] == 1
    assert intact["matched_2"] == 1
    longer, _ = audit({"test": ([b"a", b"longer", b"c"], *bank[1:])})
    assert longer["joint_2"] == 1 and longer["matched_2"] == longer["dense_2"] == 0
    assert intact["dense_2"] == missing["joint_8"] == 0
    assert missing["joint_calls"] == missing["joint_bytes"] == 2
    assert intact["lead"] == missing["lead"]
