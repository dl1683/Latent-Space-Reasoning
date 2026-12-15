"""Selection invariants for the one-query corpus expansion check."""
import pytest

from atlas.benchmarks import embedding_2wiki


def _panels():
    return [({"p1": b"West\nFirst"}, [("Where?", {"p1"})], {"p1"}),
            ({"p2": b"East\nSecond"}, [("Who?", {"p2"})], set()),
            ({"p3": b"North\nThird"}, [("Why?", {"p3"})], set())]


def test_pair_corpora_keep_only_new_questions(monkeypatch):
    def panels(path, train, offsets):
        assert offsets == (0, 80, 160)
        return _panels()

    monkeypatch.setattr(embedding_2wiki, "_training_panels", panels)
    expanded, isolated = embedding_2wiki.pair_corpora(None, None)
    assert isolated == _panels()[-1]
    assert set(expanded[0]) == {"p1", "p2", "p3"}
    assert expanded[1] == isolated[1]
    assert expanded[2] == {"p1"}


@pytest.mark.parametrize("raw,question", [(b" WEST \nThird", "Why?"),
                                           (b"North\n second ", "Why?"),
                                           (b"North\nThird", "  WHO? ")])
def test_pair_corpora_refuse_normalized_overlap(monkeypatch, raw, question):
    panels = _panels()
    panels[-1] = ({"p3": raw}, [(question, {"p3"})], set())
    monkeypatch.setattr(embedding_2wiki, "_training_panels", lambda *args: panels)
    with pytest.raises(ValueError, match="overlap"):
        embedding_2wiki.pair_corpora(None, None)
