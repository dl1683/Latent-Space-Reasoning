import pytest

from latent_atlas.atlas import DetailRef, Source
from latent_atlas.shared_pool_cpu_eval import (
    _rank_indices,
    build_sparse_signatures,
    combine_two_hop_indices,
    sparse_signature_clue,
)


def test_sparse_signature_excludes_single_source_and_query_terms():
    sources = [
        Source("a", "alpha bridge question"),
        Source("b", "alpha bridge neighbor"),
        Source("c", "alpha unrelated"),
    ]
    signatures = build_sparse_signatures(
        sources,
        ["alpha bridge question", "alpha bridge neighbor", "alpha unrelated"],
    )

    assert signatures[0] == {"bridge": pytest.approx(1.0)}
    assert sparse_signature_clue(signatures, [0], "alpha") == ["bridge"]
    assert sparse_signature_clue(signatures, [0], "bridge") == []


def test_two_hop_combination_respects_budget_and_deduplicates():
    selected = combine_two_hop_indices(
        [0, 1, 2, 3], [1, 4, 0, 5], budget=4, hop1_count=2
    )

    assert selected == [0, 1, 4, 5]
    assert len(selected) == len(set(selected)) == 4


def test_two_hop_combination_backfills_from_first_rank():
    assert combine_two_hop_indices([0, 1, 2], [0], budget=3, hop1_count=2) == [
        0,
        1,
        2,
    ]


def test_tied_scores_use_handle_order():
    refs = [
        DetailRef("window-z", "source", "hash", 0, 4),
        DetailRef("window-a", "source", "hash", 4, 8),
    ]

    assert _rank_indices(refs, [0.5, 0.5]) == [1, 0]


@pytest.mark.parametrize(
    ("budget", "hop1_count"),
    [(-1, 0), (1, 2), (2, -1)],
)
def test_two_hop_combination_rejects_invalid_budgets(budget, hop1_count):
    with pytest.raises(ValueError):
        combine_two_hop_indices([0, 1], [2], budget=budget, hop1_count=hop1_count)
