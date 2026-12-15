from itertools import permutations, product
from statistics import mean, pstdev

import pytest

from atlas.benchmarks.embedding_map_agreement import matched_prefix_control, selections


def test_selection_counts_only_affordable_rows_and_protects_first_two():
    def row(n, m=None, s=None, link=False, extra=False):
        return dict(read=n, map_rank=m, search_rank=s, link_votes=link,
                    expanded_from=extra, fusion_score=.1)

    report = dict(candidates=[row(1, 9), row(None, 1, 1), row(2, s=15),
                              row(3, 7, 8), row(4, 5, extra=True), row(5, s=4),
                              row(6, 10, link=True), row(7, s=6)])
    assert selections(report) == dict(full=[1, 2, 3, 4, 5, 6, 7], both=[1, 2, 3],
                                      links=[1, 2, 3, 4, 6], leads=[1, 2, 3, 5],
                                      union=[1, 2, 3, 4, 5, 6], no_agreement=[1, 2, 4, 5, 6])
    with pytest.raises(ValueError):
        selections(dict(candidates=[row(2)]))
    with pytest.raises(ValueError):
        selections(dict(candidates=[dict(row(1), fusion_score=None)]))


def test_matched_control_against_every_permutation_with_repeated_caps():
    groups = [[(4, 2, 1), (4, 3, 4), (4, 3, None), (4, 4, 3)],
              [(3, 2, 3), (3, 3, 2), (3, 1, 3)], [(1, 1, 1)]]
    events = sum(groups, [])
    counts = []
    for assignment in product(*(permutations([a for _, a, _ in group]) for group in groups)):
        counts.append(sum(k is not None and n >= k
                          for n, (_, _, k) in zip(sum(assignment, ()), events, strict=True)))
    assert matched_prefix_control(events) == pytest.approx((mean(counts), pstdev(counts)))
    with pytest.raises(ValueError):
        matched_prefix_control([(3, 4, 3)])
