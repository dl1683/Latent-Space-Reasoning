from dataclasses import dataclass, replace
from types import SimpleNamespace

import pytest
import torch

from latent_atlas import pin_diagnostic as d


@dataclass
class Pin:
    global_slots: torch.Tensor
    detail_vectors: torch.Tensor
    detail_refs: tuple = ("a", "b")
    sources: tuple = ("s",)
    corpus_hash: str = "corpus"
    encoder_mode: str = "joint"
    reader_revision: str = "r1"

    @property
    def snapshot_id(self):
        return str(self.global_slots.tolist()) + str(self.detail_vectors.tolist())

    def validate(self):
        assert len(self.detail_refs) == len(self.detail_vectors)


class Atlas:
    training = False

    def __init__(self):
        self.reads = []

    def _validate_snapshot(self, pin):
        assert pin.reader_revision == "r1"

    def _prompt_ids(self, query):
        return list(query.encode())

    def orient(self, query, pin, **kwargs):
        self.reads.append((query, pin, kwargs))
        return {"candidates": [float(pin.global_slots.sum())]}


def test_matched_readouts(monkeypatch):
    atlas = Atlas()
    pin = Pin(torch.ones(2, 3).half(), torch.eye(2, 3).half())
    calls = []

    def refresh(atlas, pin, *, query=None):
        calls.append(query)
        return replace(pin, global_slots=pin.global_slots + (2 if query is None else ord(query[0])))

    monkeypatch.setattr(d, "propose_global_refresh", refresh)
    monkeypatch.setattr(d, "_propose_global_refresh", refresh)
    result = d.compare_pin_readouts(atlas, pin, [("ab", "cd"), ("ef", "gh")], top_handles=2)
    assert calls == [None, "ab", "cd", "ef", "gh"]
    assert len(atlas.reads) == 10
    for q, state, kwargs in atlas.reads:
        assert q in {"ab", "ef"}
        assert torch.equal(state.detail_vectors, pin.detail_vectors)
        assert kwargs == {"top_handles": 2, "decode_guidance": False}
    for row in result["rows"]:
        a = row["arms"]
        assert a["fixed"]["candidates"] == [6.0]
        assert a["constant_global"]["candidates"] == [0.0]
        assert a["conditioned"]["candidates"] != a["unrelated"]["candidates"]
    assert result["parent_snapshot_id"] == pin.snapshot_id


def test_bad_control_rejected_before_updates(monkeypatch):
    atlas = Atlas()
    pin = Pin(torch.ones(2, 3).half(), torch.eye(2, 3).half())
    monkeypatch.setattr(d, "propose_global_refresh", lambda *a: pytest.fail("unexpected refresh"))
    for pairs in [[("ab", "c")], [("ab", "ab")], []]:
        with pytest.raises(ValueError):
            d.compare_pin_readouts(atlas, pin, pairs)
    assert not atlas.reads


def test_changed_detail_bank_rejected(monkeypatch):
    atlas = Atlas()
    pin = Pin(torch.ones(2, 3).half(), torch.eye(2, 3).half())
    monkeypatch.setattr(d, "propose_global_refresh", lambda a, p: replace(p, detail_vectors=p.detail_vectors + 1))
    monkeypatch.setattr(d, "_propose_global_refresh", lambda a, p, **k: p)
    with pytest.raises(ValueError, match="detail bank changed"):
        d.compare_pin_readouts(atlas, pin, [("ab", "cd")])
