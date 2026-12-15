import pytest

from atlas.benchmarks.embedding_region_budget import allocate, assess_extensions, signals


def pair(n, score):
    candidates = [dict(read=i, map_rank=i, search_rank=i, expanded_from=[], link_votes=[],
                       final_score=1/i) for i in range(1, n+1)]
    plan = dict(snapshot="bound", planned_calls=n, candidates=candidates)
    shared = dict(term="shared", regions=2)
    regions = [dict(score=3., planned_reads=[1], matches=[shared]),
               dict(score=score, planned_reads=list(range(5, n+1)),
                    matches=[shared, dict(term="new", regions=4)])]
    return plan, dict(snapshot="bound", regions=regions, outside_reads=[2, 3, 4])


def test_extension_never_counts_a_query_term_already_represented():
    plan, guide = pair(8, 2.)
    assert signals(plan, guide) == dict(region=2., uncovered=.25, agreement=4, relative=.2, link=0)
    guide["regions"][1]["planned_reads"].append(2)
    with pytest.raises(ValueError, match="schedule"):
        signals(plan, guide)
    guide["snapshot"] = "other"
    with pytest.raises(ValueError, match="snapshot"):
        signals(plan, guide)


def test_extension_matches_calls_and_splits_ties_within_each_group():
    plans = [pair(4, 3), pair(5, 2), pair(5, 1), pair(8, 1), pair(8, 2), pair(8, 2)]
    weights = allocate(plans, fraction=.5)
    assert weights["region"] == [0, 1, 0, 0, .5, .5]
    assert weights["random"] == weights["agreement"] == [0, .5, .5, 1/3, 1/3, 1/3]
    for values in weights.values():
        assert sum(w*(p["planned_calls"]-4) for w, (p, _) in zip(values, plans)) == pytest.approx(5)
    assert all(sum(row) == 0 for row in allocate(plans, fraction=0).values())


def test_extension_grades_tie_expectation_and_rejects_reordered_reads():
    plans = [pair(5, 2), pair(5, 1)]
    trace = tuple((str(i), 0, i) for i in range(1, 6))
    for plan, _ in plans:
        for row, (s, a, b) in zip(plan["candidates"], trace, strict=True):
            row["pointer"] = dict(source_id=s, byte_start=a, byte_end=b)
    labels = [{"5": [(0, 5)]}, {"1": [(0, 1)]}]
    reports = assess_extensions(plans, [trace, trace], labels, set(), fraction=.5)
    assert reports["four"]["full"] == 1
    assert reports["random"]["full"] == 1.5
    assert reports["region"] == dict(full=2, calls=9, bytes=25, irrelevant=19)
    assert reports["full"]["bytes"] == 30
    with pytest.raises(ValueError, match="differs"):
        assess_extensions(plans, [trace, trace[::-1]], labels, set())
