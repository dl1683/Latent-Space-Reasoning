from collections import Counter

from atlas.benchmarks.native_binding_panels import _articles, _assignments
from atlas.engine import Atlas


def test_distinct_article_sources_exclude_redactions_and_normalized_overlap():
    rows = {"a": b"First\nBody", "b": b" FIRST \nNovel", "c": b"Other\n body ",
            "d": b"Redacted\nRemoved", "e": b"Another\nNew"}
    assert list(dict(_articles(rows, {"d"}))) == ["a", "e"]


def test_binding_changes_line_order_without_changing_any_target_or_candidate():
    articles = {str(i): f"Title {i}\nBody {i}".encode() for i in range(40)}
    atlas = Atlas()
    atlas.maintain(add_or_edit_sources=list(articles.items()))
    pointers = tuple(atlas.snapshot.pointers)
    desks = ("Delta", "Elm", "Flint")

    def build(reorder):
        return list(_assignments(articles, pointers, desks, "XYZ", reorder=reorder, temperature=.1, weight=1.))

    original, shuffled = build(False), build(True)
    assert len(original) == len(shuffled) == 18
    for (docs, plan), (other, same) in zip(original, shuffled, strict=True):
        assert plan == same and docs[1:-1] == other[1:-1]
        assert plan.pointers == pointers
        for endpoint in (0, -1):
            assert docs[endpoint] != other[endpoint]
            assert sorted(docs[endpoint].splitlines()) == sorted(other[endpoint].splitlines())
        assert len({pos[0] for pos, _ in plan.labels.values()}) == 3
        for question, ((target,), rivals) in plan.labels.items():
            assert set(rivals) == set(pointers) - {target}
            desk = next(d for d in desks if d in question)
            title = articles[target.source_id].decode().splitlines()[0]
            for texts in (docs, other):
                line = next(s for s in texts[0].splitlines() if s.startswith(desk))
                code = line[-2]
                directory = texts[-1].splitlines()
                expected = f"Code {code} selects the article «{title}»."
                assert expected in directory
                # A lookup using only the code's ordinal for the final hop
                # succeeds on every canonical case and fails every reorder.
                assert (directory["XYZ".index(code)] == expected) == (texts is docs)
    for question in original[0][1].labels:
        answers = [p.labels[question][0][0] for _, p in original]
        for row in range(3):
            assert sorted(Counter(answers[row * 6:row * 6 + 6]).values()) == [2, 2, 2]
        for column in range(6):
            assert len(set(answers[column::6])) == 3
