import numpy as np

from atlas.benchmarks.embedding_intervention import WORLDS
from atlas.benchmarks.embedding_reference import contrasts, edit_choices, paired_records


def test_ordinal_swap_keeps_all_names_in_position():
    for i, (_, names, _, _, links, _) in enumerate(WORLDS):
        for subject in (0, 1):
            for value in (0, 1):
                normal, flipped = (paired_records(i, subject, value, swapped=s) for s in (0, 1))
                assert normal[0] == flipped[0] and normal[3:] == flipped[3:]
                for k, link in enumerate(links):
                    pos = 1 + (k ^ (i % 2))
                    a, b = normal[pos], flipped[pos]
                    assert all(a.index(n) == b.index(n) for n in names)
                    assert a.split(". ")[0] == normal[1].split(". ")[0]
                    assert link in a and link in b
                    prefix = a.split(". ")[0]
                    order = sorted(names, key=prefix.index)
                    assert order[int("second" in a)] == names[k]
                    assert order[int("second" in b)] == names[1 - k]
                    assert a.replace("first", "second") == b or b.replace("first", "second") == a


def test_fixed_position_signal_cancels_but_reassignment_survives():
    rows = np.zeros((2, len(WORLDS), 4, 5, 2))
    rows[:, :, ::2, 0, 0] = 1.
    rows[:, :, 0, 1, 0] = 2.
    a, b, avg = contrasts(rows)
    assert np.any(a)
    np.testing.assert_allclose(a, -b)
    np.testing.assert_allclose(avg, 0.)
    rows[:, :, :, 1:] = 0.
    for swap in (0, 1):
        for i in range(len(WORLDS)):
            for s in (0, 1):
                rows[swap, i, 2*s, 1 + (s ^ swap ^ (i % 2)), 0] = 1.
                rows[swap, i, 2*s, 3 + (s ^ swap ^ (i // 2 % 2)), 0] = .5
    for result in contrasts(rows):
        np.testing.assert_allclose(result[:, 0], 1.)
        np.testing.assert_allclose(result[:, 1], .5)
    assert (edit_choices(rows[0]) > 0).all()
    assert (edit_choices(rows[1]) < 0).all()
    assert (edit_choices(rows[1], swapped=True) > 0).all()
    np.testing.assert_allclose(edit_choices(rows[0] * 0), 0.)
    with np.testing.assert_raises(ValueError):
        edit_choices(rows)
