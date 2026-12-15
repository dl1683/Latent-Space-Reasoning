from collections import Counter, defaultdict

import pytest

from atlas.benchmarks.native_answer_loss import _assignment_targets, _check_binding_targets
from atlas.benchmarks.native_binding_panels import (
    _articles, _assignments, binding_fit_batches, binding_order_pairs, crossed_binding_orders, score_binding_orders,
)
from atlas.engine import Atlas


def test_assignment_only_uses_each_questions_own_alternatives():
    pool = frozenset("abcde")
    targets = [[(frozenset(p), pool - {p}) for p in row] for row in ("ac", "bd", "bd", "ac")]
    _check_binding_targets(targets, 2, 2)
    focused = _assignment_targets(targets)
    for cell, original in zip(focused, targets, strict=True):
        for (pos, neg), (before, _), pair in zip(cell, original, ("ab", "cd"), strict=True):
            assert pos == before and neg == set(pair) - pos
    assert targets[0][0][1] == frozenset("bcde")
    with pytest.raises(ValueError, match="one target"):
        _assignment_targets([[(frozenset("ab"), frozenset("cd"))]])


def test_distinct_article_sources_exclude_redactions_and_normalized_overlap():
    rows = {"a": b"First\nBody", "b": b" FIRST \nNovel", "c": b"Other\n body ",
            "d": b"Redacted\nRemoved", "e": b"Another\nNew"}
    assert list(dict(_articles(rows, {"d"}))) == ["a", "e"]


@pytest.mark.parametrize("size,steps", [(12, 4), (13, 13), (14, 14)])
def test_binding_batches_cover_all_destinations_without_changing_the_corpus_table(size, steps):
    articles = {str(i): f"Title {i}\nBody {i}".encode() for i in range(size)}
    atlas = Atlas()
    atlas.maintain(add_or_edit_sources=list(articles.items()))
    pointers = tuple(atlas.snapshot.pointers)
    options = dict(reorder=False, temperature=.1, weight=1.)
    original = list(_assignments(articles, pointers, ("Amber", "Birch", "Cedar"), "ABC", **options))
    batches = list(binding_fit_batches(original))
    assert batches[0] == original
    assert len(batches) == steps
    exposures = Counter()
    for grid in batches:
        targets = []
        for (docs, plan), (reference, base) in zip(grid, original, strict=True):
            assert docs[:-1] == reference[:-1]
            assert plan.pointers is base.pointers and plan.labels.keys() == base.labels.keys()
            targets.append([(frozenset(pos), frozenset(neg)) for pos, neg in plan.labels.values()])
            for (target,), rivals in plan.labels.values():
                assert {target, *rivals} == set(pointers)
                assert f"«Title {target.source_id}»" in docs[-1]
                exposures[target] += 1
        _check_binding_targets(targets, 3, 6)
    assert set(exposures) == set(pointers)
    assert set(exposures.values()) == {54 * steps // size}
    transfer = list(_assignments(articles, pointers, ("Delta", "Elm", "Flint"), "XYZ", **options))
    with pytest.raises(ValueError, match="never a transfer"):
        next(binding_fit_batches(transfer))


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


def test_order_balanced_fit_requires_both_labels_and_the_question():
    articles = {str(i): f"Title {i}\nBody {i}".encode() for i in range(12)}
    atlas = Atlas()
    atlas.maintain(add_or_edit_sources=list(articles.items()))
    original = list(_assignments(articles, tuple(atlas.snapshot.pointers), ("Amber", "Birch", "Cedar"),
                                 "ABC", reorder=False, temperature=.1, weight=1.))
    plain = binding_fit_batches(original)
    for base, (control, grid) in zip(plain, binding_order_pairs(original), strict=True):
        assert len(grid) == len(control) == 54
        groups = [defaultdict(Counter) for _ in range(4)]
        without_codes = defaultdict(Counter)
        labels = []
        for i, (docs, plan) in enumerate(grid):
            old, expected = base[(i // 18) * 6 + i % 6]
            assert plan == expected and docs[1:-1] == old[1:-1]
            other, paired_plan = control[i]
            assert paired_plan == plan and other[:-1] == docs[:-1]
            assert other[-1] == old[-1]
            for j in (0, -1):
                assert sorted(docs[j].splitlines()) == sorted(old[j].splitlines())
            desks = tuple(s.split()[0] for s in docs[0].splitlines())
            keys = tuple(s[-2] for s in docs[0].splitlines())
            titles = tuple(s.split("«")[1] for s in docs[-1].splitlines())
            control_titles = tuple(s.split("«")[1] for s in other[-1].splitlines())
            labels.append([(frozenset(pos), frozenset(neg)) for pos, neg in plan.labels.values()])
            for q, ((target,), _) in plan.labels.items():
                without_codes[q, other[0], control_titles][target] += 1
                observations = [(q, keys, docs[-1]), (q, desks, docs[-1]),
                                (q, docs[0], titles), (docs[0], docs[-1])]
                for counts, observation in zip(groups, observations, strict=True):
                    counts[observation][target] += 1
        _check_binding_targets(labels, 9, 6)
        assert sum(max(c.values()) for c in without_codes.values()) == 162
        for counts in groups:
            assert sum(max(c.values()) for c in counts.values()) == 54


def test_crossed_orders_remove_the_shared_rotation_cue():
    articles = {str(i): f"Title {i}\nBody {i}".encode() for i in range(40)}
    atlas = Atlas()
    atlas.maintain(add_or_edit_sources=list(articles.items()))
    pointers = tuple(atlas.snapshot.pointers)
    desks = ("Delta", "Elm", "Flint")
    original = list(_assignments(articles, pointers, desks, "XYZ", reorder=False, temperature=.1, weight=1.))
    worlds = crossed_binding_orders(original)
    assert len(worlds) == 162
    positions = {articles[p.source_id].decode().splitlines()[0]: i for i, p in enumerate(pointers)}
    questions = [dict(targets=[], picks=dict(linked=[], named=[], abstain=[])) for _ in desks]
    masked = [defaultdict(Counter) for _ in range(3)]
    for docs, plan in worlds:
        first, last = docs[0].splitlines(), docs[-1].splitlines()
        rotation = desks.index(first[0].split()[0])
        codes = tuple(s[-2] for s in first)
        titles = tuple(s.split("«")[1].split("»")[0] for s in last)
        for record, desk, ((p,), _) in zip(questions, desks, plan.labels.values(), strict=True):
            key = next(s for s in first if s.startswith(desk))[-2]
            target = pointers.index(p)
            record["targets"].append(target)
            named = next(i for i, s in enumerate(last) if s.startswith(f"Code {key} "))
            record["picks"]["named"].append(positions[titles[named]])
            record["picks"]["linked"].append(positions[titles[("XYZ".index(key) + rotation) % 3]])
            record["picks"]["abstain"].append(None)
            masked[0][desk, docs[0], titles][target] += 1
            masked[1][desk, codes, docs[-1]][target] += 1
            masked[2][docs[0], docs[-1]][target] += 1
    # Best possible lookup from each partial observation, even with all labels.
    for groups in masked:
        assert sum(max(counts.values()) for counts in groups.values()) == 162
    report = dict(grid=(9, 18), questions=questions)
    arms = score_binding_orders(report)["arms"]
    assert arms["named"]["all_orders_correct"] == 54
    assert arms["abstain"]["all_orders_correct"] == 0
    assert arms["linked"]["canonical_correct"] == arms["linked"]["lost_on_reorder"] == 54
    for q in questions:
        for i, target in enumerate(q["targets"]):
            if (i // 18 % 3, i % 3) in ((0, 0), (1, 2)):
                assert q["picks"]["linked"][i] == target
    questions[0]["targets"][1] = -1
    with pytest.raises(ValueError, match="changed the target"):
        score_binding_orders(report)
