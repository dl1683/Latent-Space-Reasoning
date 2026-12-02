import pytest
import torch

from latent_atlas.atlas import DetailRef, rank_detail_candidates


def _refs():
    return [
        DetailRef("a1", "a", "hash-a", 0, 10),
        DetailRef("b1", "b", "hash-b", 0, 10),
        DetailRef("a2", "a", "hash-a", 20, 30),
        DetailRef("c1", "c", "hash-c", 0, 10),
    ]


def test_handle_budget_can_cover_two_disjoint_facts_in_one_source():
    refs = _refs()
    scores = torch.tensor([[9.0, 7.0, 8.0, 1.0]])
    legacy = rank_detail_candidates(refs, scores, top_sources=2)
    multiple = rank_detail_candidates(refs, scores, top_handles=2)
    assert [c["handle"] for c in legacy] == ["a1", "b1"]
    assert [c["handle"] for c in multiple] == ["a1", "a2"]
    assert len(multiple) == len(legacy) == 2
    assert multiple[1] == {"source_id": "a", "handle": "a2", "score": 8.0}


def test_source_and_handle_ties_keep_pin_order():
    refs = _refs()
    scores = torch.tensor([[1.0, 2.0, 2.0, 2.0]])
    assert [c["handle"] for c in rank_detail_candidates(refs, scores)] == ["a2", "b1", "c1"]
    assert [c["handle"] for c in rank_detail_candidates(refs, scores, top_handles=3)] == ["b1", "a2", "c1"]
    assert rank_detail_candidates(refs, scores, top_handles=0) == []
    assert rank_detail_candidates([], None, top_handles=5) == []
    assert len(rank_detail_candidates(refs, scores, top_handles=50)) == 4


@pytest.mark.parametrize("budget", [-1, 1.5, True])
def test_reject_invalid_handle_budget(budget):
    with pytest.raises(ValueError, match="nonnegative integer"):
        rank_detail_candidates(_refs(), torch.zeros(1, 4), top_handles=budget)


@pytest.mark.parametrize("scores", [None, torch.zeros(4), torch.zeros(1, 3), torch.tensor([[0., 1., float('nan'), 2.]])])
def test_reject_missing_misaligned_or_nonfinite_scores(scores):
    with pytest.raises(ValueError):
        rank_detail_candidates(_refs(), scores, top_handles=2)
