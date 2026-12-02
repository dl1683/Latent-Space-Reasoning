"""CPU-only checks of the optional query-conditioned latent read path."""
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from latent_atlas.maintenance import orient_iterated, propose_global_refresh


@dataclass
class Pin:
    global_slots: torch.Tensor
    detail_vectors: torch.Tensor
    sources: list
    detail_refs: list
    reader_revision: str = "r1"
    encoder_mode: str = "joint"

    @property
    def snapshot_id(self):
        return str(self.global_slots.tolist()) + str(self.detail_vectors.tolist())

    def validate(self):
        assert len(self.detail_vectors) == len(self.detail_refs)


class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.memory_token_count = 2
        self.hidden_size = 3
        self.device = torch.device("cpu")
        self.backbone = nn.Embedding(5, 3)
        self.backbone.weight.data.copy_(torch.arange(15).reshape(5, 3))
        self.backbone.get_input_embeddings = lambda: self.backbone
        self.backbone.config = SimpleNamespace(max_position_embeddings=20)
        self.memory_token_embeddings = nn.Parameter(torch.zeros(2, 3))
        self.slot_type = nn.Embedding(2, 3)
        self.slot_type.weight.data.zero_()
        self.memory_adapter = nn.Identity()
        self.events = []

    def _validate_snapshot(self, pin):
        assert pin.reader_revision == "r1"

    def _prompt_ids(self, query):
        return {"a": [1, 2], "b": [3, 4]}[query]

    def _encoder_hidden(self, inputs, mask):
        self.events.append(("update", inputs.clone()))
        assert mask.shape == inputs.shape[:2]
        return inputs.cumsum(dim=1) / torch.arange(1, inputs.shape[1] + 1).view(1, -1, 1)

    def orient(self, query, pin, **kwargs):
        self.events.append(("orient", query, pin, kwargs))
        return {"guidance": "mock", "candidates": list(pin.detail_refs)}


def fixture():
    return Reader().eval(), Pin(torch.ones(2, 3).half(), torch.arange(9).reshape(3, 3).half(),
                                ["a", "b"], ["a:1", "b:1", "b:2"])


def test_two_query_conditioned_updates_before_final_read():
    atlas, pin = fixture()
    parent = pin.snapshot_id
    result = orient_iterated(atlas, "a", pin, top_handles=3)
    assert [e[0] for e in atlas.events] == ["update", "update", "orient"]
    first, second = (e[1] for e in atlas.events[:2])
    assert not torch.equal(first[:, :2], second[:, :2])
    assert torch.equal(first[:, 2:], second[:, 2:])
    assert torch.equal(first[0, 5:7], atlas.backbone.weight[1:3])
    _, query, working, kwargs = atlas.events[-1]
    assert query == "a" and kwargs == {"top_handles": 3}
    assert result["parent_snapshot_id"] == parent == pin.snapshot_id
    assert result["working_snapshot_id"] == working.snapshot_id != parent
    assert working.detail_refs == pin.detail_refs and working.sources == pin.sources
    assert torch.equal(working.detail_vectors, pin.detail_vectors)
    assert result["latent_steps"] == 2 and result["query_conditioned"]


def test_query_changes_working_state_but_blind_control_is_query_invariant():
    atlas, pin = fixture()
    a = orient_iterated(atlas, "a", pin)
    b = orient_iterated(atlas, "b", pin)
    assert a["working_snapshot_id"] != b["working_snapshot_id"]
    control_a = orient_iterated(atlas, "a", pin, query_conditioned=False)
    control_b = orient_iterated(atlas, "b", pin, query_conditioned=False)
    assert control_a["working_snapshot_id"] == control_b["working_snapshot_id"]
    assert control_a["working_snapshot_id"] == propose_global_refresh(atlas, pin).snapshot_id
    assert not control_a["query_conditioned"]
    assert a["parent_snapshot_id"] == b["parent_snapshot_id"] == pin.snapshot_id


def test_query_tokens_count_against_context_and_fail_before_read():
    atlas, pin = fixture()
    atlas.backbone.config.max_position_embeddings = 8
    with pytest.raises(ValueError, match="context"):
        orient_iterated(atlas, "a", pin)
    assert atlas.events == []
    assert orient_iterated(atlas, "a", pin, query_conditioned=False)["latent_steps"] == 2
    with pytest.raises(ValueError, match="nonempty"):
        orient_iterated(atlas, " ", pin)
