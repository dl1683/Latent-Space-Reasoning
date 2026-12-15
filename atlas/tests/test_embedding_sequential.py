import numpy as np
import pytest

from atlas.benchmarks.embedding_search_seeds import replay
from atlas.benchmarks.embedding_sequential import _plans
from atlas.benchmarks.embedding_shipping import world


def test_second_step_does_not_return_to_lead():
    order = tuple("abcdefgh")
    links = {"a": ("x", "y"), "x": ("a", "z")}
    plans = _plans(order, links, {"a": ()}, ("x", "z"))
    assert plans["center"] == plans["joint"] == order
    assert plans["one"][:3] == ("a", "x", "b")
    assert plans["siblings"][:3] == ("a", "x", "y")
    assert plans["walk"][:3] == ("a", "x", "z")
    assert plans["weighted"][:6] == ("a", "b", "c", "d", "x", "z")


def test_walk_replay_matches_spend_and_requires_whole_unchanged_sources(monkeypatch):
    from atlas.benchmarks import embedding_search_seeds as module
    from atlas.benchmarks.native_session import bind_embeddings

    def bind_fixture(*args, **kwargs):
        kwargs["projection_rank"] = 12
        return bind_embeddings(*args, **kwargs)

    monkeypatch.setattr(module, "bind_embeddings", bind_fixture)
    data, questions = world(17)
    cases = [(q, gold) for q, gold, _ in questions[:2]]
    vectors = np.eye(len(data), 512, dtype=np.float32)
    calls = []

    def query(q):
        calls.append(q)
        return vectors[0]

    args = (data, cases, set(data), lambda _: vectors, query)
    with pytest.raises(ValueError, match="matched-spend"):
        replay(*args, sequential=True, match_spend=False)
    report = replay(*args, sequential=True)
    assert calls == [q for q, _ in cases]
    assert len(report) == 16
    assert report[8, "replan"] == report[8, "center"]
    for (cap, _), counts in report.items():
        assert counts["full"] == counts["gain"] == 0
        assert counts["size"] <= report[cap, "search"]["size"]
        assert counts["opens"] <= report[cap, "search"]["opens"]
