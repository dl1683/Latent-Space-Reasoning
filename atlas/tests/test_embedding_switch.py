from atlas.benchmarks.embedding_switch import panel, summarize


def test_switch_keeps_both_destinations_searchable():
    old, original = panel(False)
    new, edited = panel(True)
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
