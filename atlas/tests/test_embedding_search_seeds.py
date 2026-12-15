import pytest

from atlas.benchmarks import embedding_2wiki, embedding_search_seeds as seeds


def test_seed_orders_keep_unique_candidates_and_stable_ties():
    lexical = ("a", "b", "c")
    latent = ("d", "b", "e")
    assert seeds.preserve(lexical, latent) == ("a", "b", "d", "e", "c")
    assert seeds.fuse(lexical, latent) == ("b", "a", "d", "c", "e")
    assert seeds.preserve((), latent) == latent
    assert seeds.fuse(lexical, ()) == lexical


def test_pooled_train_rejects_repeated_sources(monkeypatch):
    panel = ({"a": b"one"}, [], set())
    monkeypatch.setattr(embedding_2wiki, "_training_panels", lambda *_: [panel, panel])
    with pytest.raises(ValueError, match="share sources"):
        seeds.pooled_train(None, None)


def test_replay_caps_every_arm_and_grades_only_unchanged_sources(monkeypatch):
    data = {"a": b"volcano", "b": b"ocean", "c": b"hill", "d": b"island"}
    queries = []

    class Ranking:
        def __init__(self, pointers):
            self.pointers = tuple(pointers)
            self._follow = self

        def __call__(self, vector, *, k):
            return self.pointers[:k]

    monkeypatch.setattr(seeds, "bind_embeddings",
                        lambda atlas, *args, **kwargs: Ranking(atlas.snapshot.pointers))
    cases = [("volcano ocean", {"a", "b"}), ("unknownword", {"a", "b", "c"})]
    result = seeds.replay(data, cases, {"b"}, None, queries.append)
    assert queries == [q for q, _ in cases]
    for group in result.values():
        assert len(group) == 7
        for row in group.values():
            assert row["opens"] <= group["search"]["opens"]
            assert row["bytes"] <= group["search"]["bytes"]
            assert row["complete"] == 0
    assert result["pair"]["search"]["hits"] == 1
    assert result["multi"]["joint"]["opens"] == 0
