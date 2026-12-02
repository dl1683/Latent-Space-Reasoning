"""Hermetic refresh wiring checks; no pretrained weights or evaluation data."""
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from safetensors.torch import save_file, load_file

from latent_atlas.maintenance import propose_global_refresh, refresh_and_save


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
        assert len(self.detail_refs) == len(self.detail_vectors)

    def save(self, destination):
        path = Path(destination)
        path.mkdir()
        save_file({"global": self.global_slots}, str(path / "slots.safetensors"))
        return path


class TinyAtlas(nn.Module):
    def __init__(self):
        super().__init__()
        self.memory_token_count = 2
        self.hidden_size = 3
        self.device = torch.device("cpu")
        self.backbone = nn.Embedding(5, 3)
        self.backbone.get_input_embeddings = lambda: self.backbone
        self.backbone.config = SimpleNamespace(max_position_embeddings=20)
        self.memory_token_embeddings = nn.Parameter(torch.zeros(2, 3))
        self.slot_type = nn.Embedding(2, 3)
        self.slot_type.weight.data.zero_()
        self.memory_adapter = nn.Identity()
        self.calls = []

    def _validate_snapshot(self, pin):
        if pin.reader_revision != "r1":
            raise ValueError("adapter mismatch")

    def _encoder_hidden(self, inputs, mask):
        self.calls.append(inputs.clone())
        assert mask.shape == inputs.shape[:2]
        return inputs.cumsum(dim=1) / torch.arange(1, inputs.shape[1]+1).view(1, -1, 1)


def fixture():
    return TinyAtlas().eval(), Pin(torch.ones(2, 3), torch.arange(9).reshape(3, 3).float(),
                                  ["a", "b"], ["a:1", "b:1", "b:2"])


def test_two_actual_updates_preserve_detail_and_parent():
    atlas, pin = fixture()
    out = propose_global_refresh(atlas, pin)
    assert len(atlas.calls) == 2
    assert not torch.equal(atlas.calls[0][:, :2], atlas.calls[1][:, :2])
    assert torch.equal(atlas.calls[0][:, 2:5], atlas.calls[1][:, 2:5])
    assert torch.equal(out.detail_vectors, pin.detail_vectors.half())
    assert out.detail_refs == pin.detail_refs and out.sources == pin.sources
    assert torch.equal(pin.global_slots, torch.ones(2, 3))
    assert not torch.equal(out.global_slots, pin.global_slots)
    assert out.global_slots.dtype == torch.float16
    out.detail_vectors.zero_()
    assert torch.count_nonzero(pin.detail_vectors) == 8


def test_latent_detail_intervention_changes_proposal():
    atlas, pin = fixture()
    a = propose_global_refresh(atlas, pin)
    pin.detail_vectors += 10
    b = propose_global_refresh(atlas, pin)
    assert not torch.equal(a.global_slots, b.global_slots)


def test_rejected_or_accepted_candidate(tmp_path):
    atlas, pin = fixture()
    path = tmp_path / "new"
    reject = refresh_and_save(atlas, pin, path, validate=lambda a, b: False)
    assert not reject.accepted and not path.exists()
    expected = propose_global_refresh(atlas, pin).global_slots
    def validator(a, b):
        assert a.snapshot_id != b.snapshot_id
        b.global_slots.zero_()
        a.detail_vectors.zero_()
        return True
    with pytest.raises(ValueError, match="validator mutated"):
        refresh_and_save(atlas, pin, path, validate=validator)
    assert not path.exists()
    accept = refresh_and_save(atlas, pin, path, validate=lambda a, b: True)
    assert accept.accepted and accept.path == path
    assert torch.equal(load_file(str(path / "slots.safetensors"))["global"], expected)
    assert torch.count_nonzero(pin.detail_vectors) == 8


def test_reject_wrong_adapter_context_nonfinite():
    atlas, pin = fixture()
    pin.reader_revision = "bad"
    with pytest.raises(ValueError, match="adapter mismatch"):
        propose_global_refresh(atlas, pin)
    pin.reader_revision = "r1"
    atlas.backbone.config.max_position_embeddings = 6
    with pytest.raises(ValueError, match="context"):
        propose_global_refresh(atlas, pin)
    atlas.backbone.config.max_position_embeddings = 20
    pin.detail_vectors[0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        propose_global_refresh(atlas, pin)
