import numpy as np
import pytest

from atlas.benchmarks.embedding_intervention import WORLDS, assess, records


def test_intervention_keeps_downstream_bytes_and_positions_fixed():
    for i, (_, subjects, _, _, links, _) in enumerate(WORLDS):
        normal = records(i, 0, 0)
        for s in (0, 1):
            for v in (0, 1):
                texts = records(i, s, v)
                assert texts[1:] == normal[1:]
                assert subjects[s] in texts[0]
                direct = texts[1 + (s ^ (i % 2))]
                assert subjects[s] in direct and links[s] in direct
                assert links[s] in texts[3 + (s ^ ((i // 2) % 2))]


def test_assessment_cancels_shared_position_effect_and_uses_other_subject():
    rows = np.zeros((len(WORLDS), 4, 5, 2))
    rows[:, 0, 0] = (1., 0.)
    rows[:, 2, 0] = (0., 1.)
    for j in range(1, 5):
        rows[:, ::2, j] = (j, j)
    out = assess(rows)
    np.testing.assert_allclose(out[:, :, 0], out[:, :, 1])
    rows[:, :, 1:] = 0
    for i, world in enumerate(rows):
        world[0, 1 + i % 2] = (0., 1.)
        world[2, 1 + (1 ^ (i % 2))] = (1., 0.)
    out = assess(rows)
    np.testing.assert_allclose(out[:, 0, 1], 1)
    np.testing.assert_allclose(out[:, 0, 0], 0)
    np.testing.assert_allclose(out[:, 1], 0)
    rows[0, 0, 0] = 0
    with pytest.raises(ValueError, match="contrast"):
        assess(rows)
