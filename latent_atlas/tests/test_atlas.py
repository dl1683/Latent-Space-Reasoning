from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from latent_atlas.atlas import (
    AtlasSnapshot,
    DetailRef,
    ICAEAtlas,
    Source,
    SourceManifest,
    SourceVersionError,
    _corpus_hash,
    _make_handle,
    open_pointer,
)


class TinyTokenizer:
    bos_token_id = 1
    eos_token_id = 2
    pad_token_id = 0

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        ids = [3 + (ord(char) % 23) for char in text]
        result = {"input_ids": ids}
        if return_offsets_mapping:
            result["offset_mapping"] = [(i, i + 1) for i in range(len(text))]
        return result

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kwargs):
        return " ".join(message["content"] for message in messages) + " assistant:"


class TinyCausalLM(nn.Module):
    def __init__(self, hidden_size=16, vocab_size=32):
        super().__init__()
        self.config = SimpleNamespace(
            hidden_size=hidden_size,
            initializer_range=0.02,
            max_position_embeddings=4096,
        )
        self.embedding = nn.Embedding(vocab_size, hidden_size)
        self.output = nn.Linear(hidden_size, vocab_size)
        self.position_history = []
        self.last_seq_len = 0

    def get_input_embeddings(self):
        return self.embedding

    def forward(
        self,
        *,
        inputs_embeds,
        attention_mask=None,
        position_ids=None,
        labels=None,
        output_hidden_states=True,
        use_cache=False,
    ):
        self.last_seq_len = int(inputs_embeds.shape[1])
        if position_ids is not None:
            self.position_history.append(
                (position_ids.detach().cpu().clone(), attention_mask.detach().cpu().clone())
            )
        mask = (
            attention_mask.unsqueeze(-1).to(inputs_embeds.dtype)
            if attention_mask is not None
            else torch.ones_like(inputs_embeds[..., :1])
        )
        positions = mask.cumsum(dim=1).clamp_min(1)
        hidden = (inputs_embeds * mask).cumsum(dim=1) / positions
        logits = self.output(hidden)
        loss = None
        if labels is not None:
            loss = nn.functional.cross_entropy(
                logits[:, :-1].reshape(-1, logits.shape[-1]),
                labels[:, 1:].reshape(-1),
                ignore_index=-100,
            )
        return SimpleNamespace(loss=loss, logits=logits, hidden_states=(hidden,))


def _sample_snapshot():
    raw = b"alpha supports a claim."
    source = Source("alpha", raw.decode("utf-8"))
    pointer = DetailRef(
        handle=_make_handle(source.source_id, source.content_hash, 0, len(raw)),
        source_id=source.source_id,
        content_hash=source.content_hash,
        start_byte=0,
        end_byte=len(raw),
    )
    return AtlasSnapshot(
        global_slots=torch.randn(2, 4),
        detail_vectors=torch.randn(1, 4),
        detail_refs=[pointer],
        sources=[SourceManifest(source.source_id, source.content_hash)],
        model_id="test/model",
        model_revision="abc123",
        corpus_hash=_corpus_hash([SourceManifest(source.source_id, source.content_hash)]),
    ), source, raw


def test_pointer_requires_matching_identity_and_hash():
    snapshot, source, raw = _sample_snapshot()
    pointer = snapshot.detail_refs[0]
    assert open_pointer(raw, pointer, source_id=source.source_id) == raw
    with pytest.raises(SourceVersionError, match="does not match"):
        open_pointer(raw, pointer, source_id="another-source")
    with pytest.raises(SourceVersionError, match="has changed"):
        open_pointer(raw + b" edited", pointer, source_id=source.source_id)


def test_snapshot_round_trip_is_content_addressed_and_contains_no_text(tmp_path):
    snapshot, _, _ = _sample_snapshot()
    destination = snapshot.save(tmp_path / "pin")
    manifest = (destination / "manifest.json").read_text(encoding="utf-8")
    assert "alpha supports" not in manifest
    loaded = AtlasSnapshot.load(destination)
    assert loaded.snapshot_id == snapshot.snapshot_id
    assert torch.equal(loaded.global_slots, snapshot.global_slots.to(torch.float16))
    changed = AtlasSnapshot(
        global_slots=loaded.global_slots + 1,
        detail_vectors=loaded.detail_vectors,
        detail_refs=loaded.detail_refs,
        sources=loaded.sources,
        model_id=loaded.model_id,
        model_revision=loaded.model_revision,
        corpus_hash=loaded.corpus_hash,
    )
    assert changed.snapshot_id != loaded.snapshot_id


def test_snapshot_load_rejects_forged_detail_handle(tmp_path):
    snapshot, _, _ = _sample_snapshot()
    destination = snapshot.save(tmp_path / "pin")
    manifest_path = destination / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["detail_refs"][0]["handle"] = "0" * 24
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="detail handle does not match"):
        AtlasSnapshot.load(destination)


def test_snapshot_id_binds_ordered_source_to_detail_mapping(tmp_path):
    sources = [Source("alpha", "alpha supports a claim."), Source("beta", "beta supports a claim.")]
    refs = []
    for source in sources:
        raw = source.text.encode("utf-8")
        refs.append(
            DetailRef(
                handle=_make_handle(source.source_id, source.content_hash, 0, len(raw)),
                source_id=source.source_id,
                content_hash=source.content_hash,
                start_byte=0,
                end_byte=len(raw),
            )
        )
    manifests = [SourceManifest(source.source_id, source.content_hash) for source in sources]
    snapshot = AtlasSnapshot(
        global_slots=torch.randn(2, 4),
        detail_vectors=torch.randn(2, 4),
        detail_refs=refs,
        sources=manifests,
        model_id="test/model",
        model_revision="abc123",
        corpus_hash=_corpus_hash(manifests),
    )
    destination = snapshot.save(tmp_path / "pin")
    manifest_path = destination / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["detail_refs"].reverse()
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="snapshot id does not match"):
        AtlasSnapshot.load(destination)


def test_snapshot_rejects_detail_vector_reference_count_mismatch():
    snapshot, _, _ = _sample_snapshot()
    snapshot.detail_vectors = torch.randn(2, 4)
    with pytest.raises(ValueError, match="detail vector count"):
        snapshot.validate()


def test_joint_encoder_and_reader_train_only_small_modules():
    model = TinyCausalLM()
    atlas = ICAEAtlas(
        model,
        TinyTokenizer(),
        memory_tokens=3,
        detail_tokens=4,
        model_id="tiny",
        model_revision="test",
    )
    sources = [Source("left", "the left fact"), Source("right", "the right fact")]
    snapshot = atlas.encode_corpus(sources, with_grad=True)
    result = atlas.reader_forward(
        "which source should be checked?",
        snapshot,
        target_text="check the right source",
        support_source_ids=[sources[1].source_id],
        support_ref_indices=[
            index
            for index, ref in enumerate(snapshot.detail_refs)
            if ref.source_id == sources[1].source_id
        ][:1],
    )
    assert result["loss"] is not None
    assert result["pointer_loss"] is not None
    assert result["pointer_scores"].shape[1] == len(snapshot.detail_refs)
    (result["loss"] + result["pointer_loss"]).backward()
    assert atlas.memory_token_embeddings.grad is not None
    assert atlas.memory_adapter[1].weight.grad is not None
    assert atlas.pointer_query.weight.grad is not None
    assert all(parameter.grad is None for parameter in atlas.backbone.parameters())


def test_joint_and_independent_modes_keep_equal_reader_budgets():
    atlas = ICAEAtlas(
        TinyCausalLM(), TinyTokenizer(), memory_tokens=4, detail_tokens=4
    )
    sources = [Source("a", "alpha has one fact"), Source("b", "beta has another fact")]
    joint = atlas.encode_corpus(sources, mode="joint", source_batch_size=1)
    independent = atlas.encode_corpus(sources, mode="independent", source_batch_size=2)
    assert joint.global_slots.shape == independent.global_slots.shape == (4, 16)
    assert joint.detail_vectors.shape == independent.detail_vectors.shape
    assert torch.equal(joint.detail_vectors, independent.detail_vectors)
    assert len(joint.detail_refs) == len(independent.detail_refs)
    assert joint.encoder_mode == "joint"
    assert independent.encoder_mode == "independent"
    assert not torch.allclose(joint.global_slots, independent.global_slots)


def test_position_matched_independent_uses_corpus_positions_without_cross_source_content(
    tmp_path,
):
    model = TinyCausalLM()
    atlas = ICAEAtlas(
        model, TinyTokenizer(), memory_tokens=3, detail_tokens=4,
        model_id="tiny", model_revision="test",
    )
    sources = [
        Source("a", "alpha fact"),
        Source("b", "beta fact"),
        Source("c", "gamma fact"),
    ]
    joint = atlas.encode_corpus(sources, mode="joint", source_batch_size=2)
    matched = atlas.encode_corpus(
        sources, mode="independent_position_matched", source_batch_size=2
    )
    matched_one_at_a_time = atlas.encode_corpus(
        sources, mode="independent_position_matched", source_batch_size=1
    )

    assert matched.encoder_mode == "independent_position_matched"
    assert torch.equal(joint.detail_vectors, matched.detail_vectors)
    assert torch.allclose(matched.global_slots, matched_one_at_a_time.global_slots)
    assert not torch.allclose(joint.global_slots, matched.global_slots)
    loaded = AtlasSnapshot.load(matched.save(tmp_path / "position-matched"))
    assert loaded.encoder_mode == "independent_position_matched"

    # The final recorded source batch is the one-row batch for source C. Its
    # visible positions include BOS, the preceding EOS separator, its own text,
    # and memory slots at the same absolute corpus-end positions as joint mode.
    positions, attention_mask = model.position_history[-1]
    corpus_length = 1 + sum(len(source.text) for source in sources) + 2
    visible_positions = positions[0, attention_mask[0].bool()]
    assert visible_positions.tolist() == [
        0,
        corpus_length - len(sources[-1].text) - 1,
        *range(corpus_length - len(sources[-1].text), corpus_length),
        *range(corpus_length, corpus_length + 3),
    ]


def test_invalid_source_batch_size_is_rejected():
    atlas = ICAEAtlas(TinyCausalLM(), TinyTokenizer(), memory_tokens=2, detail_tokens=4)
    with pytest.raises(ValueError, match="source_batch_size must be positive"):
        atlas.encode_corpus([Source("one", "one fact")], source_batch_size=0)


def test_no_corpus_content_control_matches_query_only_reader():
    model = TinyCausalLM().eval()
    atlas = ICAEAtlas(
        model, TinyTokenizer(), memory_tokens=3, detail_tokens=4,
        model_id="tiny", model_revision="test",
    )
    sources = [Source("left", "left evidence"), Source("right", "right evidence")]
    snapshot = atlas.encode_corpus(sources)

    with_global = atlas.reader_forward("which source?", snapshot)
    full_prefix_length = model.last_seq_len

    ablated = atlas.reader_forward("which source?", snapshot, memory_enabled=False)
    query_only = atlas.reader_forward("which source?", None)

    assert torch.allclose(ablated["logits"], query_only["logits"])
    assert torch.count_nonzero(ablated["pointer_scores"]) == 0
    assert set(ablated["source_scores"].values()) == {0.0}
    assert ablated["detail_refs"] == snapshot.detail_refs

    details_only = atlas.reader_forward(
        "which source?", snapshot, global_slots_enabled=False
    )
    assert model.last_seq_len == full_prefix_length
    assert details_only["logits"].shape == with_global["logits"].shape
    assert not torch.allclose(details_only["logits"], with_global["logits"])
    assert details_only["pointer_scores"].shape == ablated["pointer_scores"].shape
    assert details_only["detail_refs"] == snapshot.detail_refs


def test_reader_adapter_round_trip_and_pin_compatibility(tmp_path):
    base = TinyCausalLM()
    second_base = TinyCausalLM()
    second_base.load_state_dict(base.state_dict())
    atlas = ICAEAtlas(
        base,
        TinyTokenizer(),
        memory_tokens=3,
        detail_tokens=4,
        model_id="tiny",
        model_revision="test-revision",
    )
    other = ICAEAtlas(
        second_base,
        TinyTokenizer(),
        memory_tokens=3,
        detail_tokens=4,
        model_id="tiny",
        model_revision="test-revision",
    )
    sources = [Source("one", "one fact"), Source("two", "another fact")]
    snapshot = atlas.encode_corpus(sources)
    with pytest.raises(ValueError, match="different reader adapter"):
        other.reader_forward("which source?", snapshot)
    adapter_path = atlas.save_adapter(tmp_path / "adapter.safetensors")
    other.load_adapter(adapter_path)
    assert other.reader_revision == atlas.reader_revision == snapshot.reader_revision
    result = other.reader_forward("which source?", snapshot)
    assert result["source_scores"]
