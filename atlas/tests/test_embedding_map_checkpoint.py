import pytest

from atlas.benchmarks.embedding_map_checkpoint import matched_stop_control, term_checkpoint


def test_token_checkpoint_is_once_and_abstains_on_empty_terms():
    stop = term_checkpoint("Frost Glacier", 2)
    one = ((None, b"frost"),)
    two = one + ((None, b"GLACIER"),)
    assert not stop(one)
    assert not stop(one + one)
    assert stop(two)
    assert not stop(two + one)
    assert not term_checkpoint("?", 2)(two)
    with pytest.raises(ValueError):
        term_checkpoint("Frost", 0)


def test_matching_conditions_on_remaining_call_count():
    events = [(1, True, False), (1, False, True), (2, True, True),
              (2, False, False), (2, False, False)]
    expected, zero = matched_stop_control(events)
    assert expected == pytest.approx(1/2 + 1/3)
    assert zero == pytest.approx(1/2 * 2/3)
    assert matched_stop_control([(2, True, True)]) == (1., 0.)
    with pytest.raises(ValueError):
        matched_stop_control([(0, True, False)])
