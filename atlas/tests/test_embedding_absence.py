import numpy as np
import pytest

from atlas.benchmarks.embedding_absence import assignment, compare, signals


def test_assignment_keeps_other_supports():
    cases = [("q", {"a", "b"}), ("p", {"c", "d"})]
    assert assignment(cases) == ({"a"}, {"c"})
    with pytest.raises(ValueError):
        assignment([("q", {"a", "b"}), ("p", {"b"})])


def test_signals_do_not_infer_evidence_from_constant_scores():
    flat = signals(np.zeros(16))
    assert set(flat.values()) == {0.}
    x = signals(np.arange(20)[::-1])
    assert x["peak"] == 19 and x["second"] == 18 and x["gap"] == 1
    assert x["local"] == pytest.approx(1/14)
    with pytest.raises(ValueError):
        signals([np.nan] * 16)


def test_only_present_scores_set_threshold_and_auc_counts_ties():
    def pair(a, b):
        return ({"live": {"gap": a}}, {"live": {"gap": b}})
    cal = [pair(n, 1000) for n in range(20)]
    result = compare(cal, [pair(0, 0), pair(2, 1)], "live", "gap")
    assert result == dict(count=2, threshold=1, false_alarm=1, detected=1,
                          auc=.625, paired=1, ties=1)
