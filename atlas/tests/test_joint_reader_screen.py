from collections import Counter

from atlas.benchmarks.joint_reader_screen import overlap, screen


def test_checks_question_and_all_supports_but_ignores_distractor():
    docs = {0: b"cedar maple", 1: b"lighthouse", 2: b"maple", 3: b"cedar"}
    df = Counter(cedar=3, maple=8, lighthouse=2)
    assert overlap("lighthouse", docs, [0, 1, 2], df, 100) == {0: 8, 1: 2, 2: 8}
    assert overlap("lighthouse", docs, [0, 1], df, 100) == {0: 100, 1: 2}


def test_panel_excludes_prior_questions_and_distractors_and_duplicate_candidates():
    reference = [b"Prior\nPreviously indexed"]
    context = [("Cedar", "Green meadow", True), ("Copper", "Brown metal", True),
               ("Valley", "Local stream", False)]
    stream = [
        ("wiki", "a", "Old question", context),
        ("wiki", "b", "shared title", context[:2]+[("prior", "title match", False)]),
        ("wiki", "c", "shared body", context[:2]+[("Different", "previously indexed", False)]),
        ("wiki", "d", "Cedar copper", context),
        ("wiki", "e", "Cedar mountain", context),
        ("wiki", "f", "Cedar summit", context),
    ]
    counts, data, cases = screen(reference, ["old QUESTION"], stream)
    assert counts["wiki", "disjoint"] == 3 and counts["wiki", "eligible"] == 2
    assert len(data) == 3 and len(cases) == 1
    _, _, gold, scores = cases[0]
    assert set(scores) == gold and len(gold) == 2
    assert sorted(scores.values()) == [1, 4]
    assert screen(reference, ["Old question"], reversed(stream)) == (counts, data, cases)
