"""CPU-only test of the no-decode readout with a tiny causal backbone."""
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from latent_atlas.atlas import DetailRef, ICAEAtlas


class TinyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(5, 3)
        self.embedding.weight.data.copy_(torch.arange(15).reshape(5, 3))
        self.model = self.trunk
        self.trunk_calls = self.full_calls = self.generate_calls = 0

    def get_input_embeddings(self):
        return self.embedding

    def trunk(self, *, inputs_embeds, attention_mask, use_cache):
        self.trunk_calls += 1
        return SimpleNamespace(last_hidden_state=inputs_embeds.cumsum(dim=1))

    def forward(self, *, inputs_embeds, attention_mask, labels, output_hidden_states, use_cache):
        self.full_calls += 1
        h = self.trunk(inputs_embeds=inputs_embeds, attention_mask=attention_mask, use_cache=use_cache).last_hidden_state
        return SimpleNamespace(hidden_states=(h,), logits=h, loss=None)

    def generate(self, **kwargs):
        self.generate_calls += 1
        return torch.cat([kwargs["input_ids"], torch.tensor([[1]])], dim=1)


class TinyReader:
    reader_forward = ICAEAtlas.reader_forward
    _encoder_hidden = ICAEAtlas._encoder_hidden
    orient = ICAEAtlas.orient

    def __init__(self):
        self.backbone = TinyBackbone()
        self.device = torch.device("cpu")
        self.tokenizer = SimpleNamespace(eos_token_id=2, pad_token_id=0, decode=lambda *a, **k: "guidance")
        self.slot_type = nn.Embedding(2, 3)
        self.slot_type.weight.data.zero_()
        self.memory_adapter = nn.Identity()
        self.pointer_query = self.pointer_key = nn.Identity()
        self.pointer_scale = 1.0

    def _prompt_ids(self, query):
        return [1, 2]

    def _validate_snapshot(self, snapshot):
        assert snapshot.reader_revision == "r1"


def pin():
    return SimpleNamespace(global_slots=torch.ones(2, 3),
                           detail_vectors=torch.tensor([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]),
                           detail_refs=[DetailRef("a1", "a", "hash-a", 0, 10),
                                        DetailRef("b1", "b", "hash-b", 0, 10),
                                        DetailRef("a2", "a", "hash-a", 10, 20)],
                           reader_revision="r1")


def test_pointer_only_matches_full_readout_without_lm_head_or_generation():
    atlas, snapshot = TinyReader(), pin()
    p = atlas.reader_forward("query", snapshot, pointer_only=True)
    assert p["logits"] is None and p["loss"] is None
    assert atlas.backbone.full_calls == 0 and atlas.backbone.trunk_calls == 1
    full = atlas.reader_forward("query", snapshot)
    assert torch.equal(p["pointer_scores"], full["pointer_scores"])
    atlas.backbone.full_calls = atlas.backbone.trunk_calls = 0
    no_decode = atlas.orient("query", snapshot, top_handles=2, decode_guidance=False)
    assert atlas.backbone.full_calls == atlas.backbone.generate_calls == 0
    assert atlas.backbone.trunk_calls == 1
    assert no_decode["guidance"] == "" and no_decode["guidance_decoded"] is False
    ordinary = atlas.orient("query", snapshot, top_handles=2)
    assert ordinary["candidates"] == no_decode["candidates"]
    assert ordinary["guidance"] == "guidance" and atlas.backbone.generate_calls == 1


def test_pointer_only_memory_off_and_target_rejection():
    atlas = TinyReader()
    assert atlas.orient("query", None, decode_guidance=False)["candidates"] == []
    assert atlas.backbone.generate_calls == atlas.backbone.full_calls == 0
    with pytest.raises(ValueError, match="target_text"):
        atlas.reader_forward("query", pin(), pointer_only=True, target_text="answer")
