import json

import numpy as np
import pytest
import torch

from experiments.joint_corpus_v1.joint_corpus import (
    CorpusChunk,
    JointCorpusModel,
    load_world,
    normalize_chunks,
    publish_world,
)


def small_model() -> JointCorpusModel:
    torch.manual_seed(19)
    return JointCorpusModel(input_width=12, width=16, slots=4, memory_layers=2, heads=4)


def test_joint_encoder_is_permutation_equivariant_and_cross_document():
    model = small_model().eval()
    vectors = torch.randn(7, 12)
    with torch.inference_mode():
        states, slots = model.encoder(vectors)
        permutation = torch.tensor([4, 0, 6, 2, 5, 1, 3])
        permuted_states, permuted_slots = model.encoder(vectors[permutation])
        changed = vectors.clone()
        changed[0] += 3.0
        changed_states, _ = model.encoder(changed)

    assert torch.allclose(permuted_states, states[permutation], atol=1e-6, rtol=1e-6)
    assert torch.allclose(permuted_slots, slots, atol=1e-6, rtol=1e-6)
    assert not torch.allclose(changed_states[1:], states[1:], atol=1e-7, rtol=1e-7)


def test_recurrent_reader_backpropagates_on_a_two_evidence_query():
    model = small_model()
    document_vectors = torch.nn.functional.normalize(torch.randn(9, 12), dim=-1)
    query_vectors = torch.nn.functional.normalize(torch.randn(3, 12), dim=-1)
    document_states, slots = model.encoder(document_vectors)
    targets = torch.tensor([[1, 4], [0, 0], [5, 8]])
    counts = torch.tensor([2, 1, 2])
    loss = model.teacher_forced_loss(
        query_vectors, document_states, slots, targets, counts
    )
    loss.backward()

    assert torch.isfinite(loss)
    assert model.encoder.slot_seed.grad is not None
    assert torch.isfinite(model.encoder.slot_seed.grad).all()
    assert model.read_evidence.weight_ih.grad is not None


def test_publish_reload_and_revise_preserve_history(tmp_path):
    model = small_model().eval()
    items = [
        CorpusChunk("c0", "s0", "the first source says a blue bird migrates north", "https://example.test/a", "r1"),
        CorpusChunk("c1", "s1", "the second source says it rests near a wetland", "https://example.test/b", "r1"),
        CorpusChunk("c2", "s2", "an unrelated document describes a mountain", "https://example.test/c", "r1"),
    ]
    vectors = torch.nn.functional.normalize(torch.randn(3, 12), dim=-1)
    first_id = publish_world(
        tmp_path,
        model,
        items,
        vectors,
        embedder_id="test-embedder",
        embedder_revision="test-revision",
    )
    first = load_world(tmp_path, generation_id=first_id)
    query = torch.nn.functional.normalize(torch.randn(12), dim=-1)
    hits = first.query(query, hops=2)
    assert len(hits) == 2
    assert hits[0]["chunk_id"] != hits[1]["chunk_id"]
    assert hits[0]["world_generation"] == first_id
    assert all(hit["text"] and hit["source_uri"] for hit in hits)

    revised = [items[0], CorpusChunk("c1", "s1", "the corrected source says it rests by a lake", "https://example.test/b", "r2"), items[2]]
    second_id = publish_world(
        tmp_path,
        model,
        revised,
        vectors,
        embedder_id="test-embedder",
        embedder_revision="test-revision",
    )
    current = load_world(tmp_path)
    preserved = load_world(tmp_path, generation_id=first_id)

    assert second_id != first_id
    assert current.generation_id == second_id
    assert current.chunks[1].text.endswith("a lake")
    assert preserved.chunks[1].text.endswith("a wetland")
    assert json.loads((tmp_path / "generations" / first_id / "manifest.json").read_text())["source_sha256"]


def test_invalid_and_duplicate_chunks_are_refused():
    with pytest.raises(ValueError):
        CorpusChunk("", "source", "text")
    with pytest.raises(ValueError):
        normalize_chunks(
            [
                CorpusChunk("same", "s0", "first"),
                CorpusChunk("same", "s1", "second"),
            ]
        )
