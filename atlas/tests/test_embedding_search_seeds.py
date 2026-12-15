import pytest

from atlas.benchmarks import embedding_2wiki, embedding_search_seeds as seeds


def test_seed_orders_keep_unique_candidates_and_stable_ties():
    lexical = ("a", "b", "c")
    latent = ("d", "b", "e")
    assert seeds.preserve(lexical, latent) == ("a", "b", "d", "e", "c")
    assert seeds.fuse(lexical, latent) == ("b", "a", "d", "c", "e")
    assert seeds.preserve((), latent) == latent
    assert seeds.fuse(lexical, ()) == lexical


def test_restore_preserves_shared_slots_and_returns_displaced_candidates():
    from atlas.benchmarks.embedding_seed_audit import restore_candidates

    assert restore_candidates("abcd", "dxby") == tuple("dabc")
    assert restore_candidates("abcd", "dcba") == tuple("dcba")
    for left, right in (("", ""), ("ab", "a"), ("aa", "ab"), ("ab", "bb")):
        with pytest.raises(ValueError):
            restore_candidates(left, right)


def test_audit_distinguishes_discovered_source_from_displaced_seed(tmp_path):
    from collections import namedtuple
    from hashlib import sha256

    from atlas.benchmarks.embedding_seed_audit import diagnose

    Pointer = namedtuple("Pointer", "source_id byte_start byte_end sha256 unit_id")
    data = {n: n.encode() for n in "abcdefghxy"}
    paths = {n: tmp_path / n for n in data}
    for n, path in paths.items():
        path.write_bytes(data[n])
    pointers = {n: Pointer(n, 0, 1, sha256(raw).hexdigest(), n) for n, raw in data.items()}

    def row(keys):
        return tuple(pointers[n] for n in keys)

    class Rank:
        def _follow(self, vector, k):
            return row("abcd")

        def __call__(self, vector, k):
            return row("xbcd")

    class Index:
        def shortlist(self, question, budget, method, linked, *, max_opens, ranked=None):
            if method == "bm25":
                return ()
            if ranked is None:
                return row("abcdefgh")
            return ranked + row("efgy" if ranked[0] == pointers["x"] else "efgh")

    cases = [("first", {"y", "b"}), ("second", {"a", "b"})]
    result = diagnose(Index(), Rank(), paths, data, cases, set(), str)
    assert result["wins_restored"] == result["losses_restored"] == 1
    assert result["gain_decisive_outside_candidates"] == result["loss_decisive_seed"] == 1
    assert result["gain_absent_other_pool"] == result["loss_absent_other_pool"] == 1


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
