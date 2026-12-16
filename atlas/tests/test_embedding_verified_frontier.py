import numpy as np
from scipy.sparse import csr_matrix

from atlas.benchmarks.embedding_verified_frontier import replay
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
