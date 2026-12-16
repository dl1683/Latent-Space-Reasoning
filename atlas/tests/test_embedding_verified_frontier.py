import numpy as np
from scipy.sparse import csr_matrix

from atlas.benchmarks.embedding_verified_frontier import audit_rows, replay, residual_scores
from atlas.benchmarks.verified_opens import follow_prompt


def bank(target):
    rows = np.eye(10, 4096, dtype=np.float32)
    links = csr_matrix(([1], ([9], [0])), shape=(10, 10))
    bodies = [bytes([65+i])*100 for i in range(10)]
    return bodies, rows, links, rows[:1], [target]


def test_exact_prompt_or_skip():
    prompts = []
    assert list(replay(bank({0, 9}), ["Q"], prompts.append)) == [None]
    assert prompts == [follow_prompt("Q", b"A"*100)]


def test_title_rescue_and_loss_without_changing_selection():
    def grade(target):
        data = bank(target)
        return next(replay(data, ["Q"], lambda _: data[1][0]))

    gain = grade({0, 9})
    loss = grade({0, 7})
    assert gain["repairable"] and not gain["text"]["full"]
    assert loss["text"]["full"]
    for arm in ("titles", "early_titles"):
        assert gain[arm]["full"] and not loss[arm]["full"]
    for arm in ("titles", "latent", "shuffled", "early_titles", "early_latent", "early_shuffled"):
        assert gain[arm]["calls"] == gain["text"]["calls"] == 8
        assert gain[arm]["spent"] == gain["text"]["spent"] == 800


def test_too_large_for_last_slot():
    data = bank({0, 9})
    data[0][9] *= 2
    result = next(replay(data, ["Q"], lambda _: data[1][0]))
    assert result["early_possible"] and not result["repairable"]
    assert result["early_titles"]["full"] and not result["titles"]["changed"]
    assert result["early_titles"]["spent"] <= result["text"]["spent"]


def test_corpus_slope_excludes_lead_and_preserves_constant_profiles():
    scores = np.array([100., 2., 4., 6.])
    affinity = np.array([1., 0., .25, .5])
    np.testing.assert_allclose(residual_scores(scores, affinity, 0)[1:], [2., 2., 2.])
    np.testing.assert_array_equal(residual_scores(scores, np.ones(4), 0), scores)


def test_residual_arms_protect_title_and_match_actual_cost():
    data = bank({0, 9})
    data[0][9] *= 2
    row = next(replay(data, ["Q"], lambda _: data[1][0], residual=True, linked_cap=True))
    assert row["fits_budget"] and not row["missing_link"]
    for name in ("direct", "corpus", "question_first", "follow_first"):
        assert row[name]["full"]
        assert row[name]["calls"] <= row["early_titles"]["calls"] < 8
        assert row[name]["spent"] <= row["early_titles"]["spent"]


def test_proposal_reach_is_distinct_from_verified_reads():
    data = bank({0, 7, 8})
    row = next(replay(data, ["Q"], lambda _: data[1][0], residual=True))
    assert row["fits_budget"] and not row["missing_link"]
    assert row["corpus"]["completion_rank"] == 2
    assert not row["corpus"]["full"]
    trace, = audit_rows("test", [None, row])
    assert trace["ordinal"] == 1 and trace["corpus_rank"] == 2
    assert trace["corpus_full"] == 0


def test_missing_link_only_counts_unopened_targets():
    data = bank({0, 8, 9})
    links = csr_matrix(([1, 1], ([0, 0], [8, 9])), shape=(10, 10))
    data = data[:2] + (links,) + data[3:]
    row = next(replay(data, ["Q"], lambda _: data[1][0], residual=True))
    assert row["missing_link"] and row["fits_budget"]
