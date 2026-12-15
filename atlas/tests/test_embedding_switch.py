import pytest

from atlas.benchmarks.embedding_switch import panel, summarize


@pytest.mark.parametrize("seed", [None, 17, 43, 91])
def test_switch_keeps_both_destinations_searchable(seed):
    old, original = panel(False, seed=seed)
    new, edited = panel(True, seed=seed)
    assert len(old) == len(new) == 576
    assert old.keys() == new.keys()
    changes = {k for k in old if old[k] != new[k]}
    assert len(original) == len(edited) == 96
    assert len(changes) == 64
    assert changes == {d for _, d, _, _, switched in original if switched}
    for before, after in zip(original, edited, strict=True):
        q, dispatch, prior, place, switched = before
        assert after[:2] == (q, dispatch)
        assert (after[2] != prior) == (after[3] != place) == switched
        for data, (_, _, target, answer, _) in ((old, before), (new, after)):
            assert old[target] == new[target]
            assert answer in data[target]
            service = data[target].split(b" departs from ")[0]
            assert service in data[dispatch]
            assert service not in q.encode()


def test_former_target_cannot_count_as_current_support():
    _, cases = panel(False)
    traces = {("plan", q): (d, target) for q, d, target, *_ in cases}
    rows, recovered = summarize([(None, traces)] * 3)
    assert recovered
    assert rows["plan", 4, True] == [64, 0, 0, 64]
    assert rows["plan", 4, False] == [32, 32, 32, 0]


def test_hints_truncate_positive_edges_in_stable_ranker_order():
    from scipy.sparse import csr_matrix

    from atlas.benchmarks.embedding_link_hints import _top_three

    # Deliberately unsorted, including a tie at the cutoff and an explicit zero.
    matrix = csr_matrix(([.2, .2, .8, .4, 0., .7], [4, 2, 3, 1, 0, 0], [0, 5, 6, 6, 6, 6]),
                        shape=(5, 5))
    hints = _top_three(matrix)
    assert hints.tolist() == [[3, 1, 2], [0, 5, 5], [5]*3, [5]*3, [5]*3]
    assert not hints.flags.writeable
    assert hints.nbytes == 30
