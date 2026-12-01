"""Focused integrity and budget tests for the joint-corpus harness adapter."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from experiments.joint_corpus_v1.embedder import fingerprint_tokenizer
from experiments.memory.verified_source_tool import SourceSpan
from experiments.joint_corpus_v1.harness_loop import (
    EpisodeBudget,
    FrozenObligation,
    FrozenObligationManifest,
    JointCorpusSession,
    PinnedCorpusSources,
    require_matched_sessions,
)


class _BackendTokenizer:
    def to_str(self):
        return '{"type":"test","vocab":{"token":0}}'


class _Tokenizer:
    backend_tokenizer = _BackendTokenizer()
    special_tokens_map = {}
    model_max_length = 128
    padding_side = "right"
    truncation_side = "right"

    def get_vocab(self):
        return {"token": 0}


class _QueryEmbedder:
    def __init__(self, model_path: Path):
        self.model_path = str(model_path)
        self.model_id = "Qwen/Qwen3-Embedding-0.6B"
        self.width = 2
        self.max_length = 128
        self.tokenizer = _Tokenizer()

    def query_text(self, value):
        return "Q:{text}".replace("{text}", value)

    def encode(self, values, *, query):
        return [[1.0, 0.0] for _ in values]


class _Atlas:
    def __init__(self, model_path: Path, manifests, *, route_error=False):
        config_digest = hashlib.sha256((model_path / "config.json").read_bytes()).hexdigest()
        tokenizer_digest = fingerprint_tokenizer(_Tokenizer())
        self.metadata = {
            "generation_id": "test-generation",
            "source_count": 1,
            "dataset_manifests": manifests,
            "embedding_space": {
                "model": "Qwen/Qwen3-Embedding-0.6B",
                "snapshot": model_path.name,
                "width": 2,
                "max_length": 128,
                "model_config_sha256": config_digest,
                "tokenizer_fingerprint": tokenizer_digest,
                "query_instruction": "Q:{text}",
            },
        }
        self.records = [{
            "chunk_id": "demo:c1",
            "source_id": "demo:c1",
            "collection": "demo",
            "source_uri": "https://example.test/source/1",
            "revision": "rev1",
            "start_char": 0,
            "end_char": None,
        }]
        self.route_error = route_error

    def route(self, query, *, candidate_count, slot_count=4, examples_per_slot=2):
        if self.route_error:
            raise RuntimeError("synthetic route failure")
        candidate = {"rank": 1, "approximate_similarity": 1.0, **self.records[0]}
        reference = {"centroid_similarity": 0.9, **self.records[0]}
        return {
            "atlas": {"source_count": 1, "collections": {"demo": 1}},
            "likely_collections": {"demo": 1},
            "matching_latent_areas": [{
                "slot_id": 7,
                "query_similarity": 0.8,
                "supporting_chunk_count": 1,
                "supporting_source_count": 1,
                "collection_chunk_counts": {"demo": 1},
                "representative_sources": [reference],
            }],
            "coarse_source_candidates": [candidate],
            "coverage_signal": {},
        }


def _fixtures(*, route_error=False, source_text="alpha beta gamma"):
    root = Path(tempfile.mkdtemp())
    model_path = root / "models--Qwen--Qwen3-Embedding-0.6B" / "snapshots" / "fake-revision"
    model_path.mkdir(parents=True)
    (model_path / "config.json").write_text('{"hidden_size":2}', encoding="utf-8")
    files = {"corpus.jsonl": "a" * 64}
    manifests = {"demo": {"revision": "rev1", "files_sha256": files}}
    dataset = SimpleNamespace(
        name="demo",
        revision="rev1",
        source_files=files,
        chunks=[SimpleNamespace(
            source_id="c1",
            chunk_id="c1",
            revision="rev1",
            start_char=0,
            end_char=None,
            source_uri="https://example.test/source/1",
            text=source_text,
        )],
    )
    atlas = _Atlas(model_path, manifests, route_error=route_error)
    sources = PinnedCorpusSources.from_datasets(
        [dataset], manifests, atlas.records, expected_locator_count=1,
    )
    embedder = _QueryEmbedder(model_path)
    manifest = FrozenObligationManifest.from_payload({
        "schema": "lsr-joint-corpus-obligations-v1",
        "task_id": "task-1",
        "obligations": [{"id": "need-1", "required": True, "alternatives": []}],
    })
    return atlas, sources, embedder, manifest


def _session(atlas, sources, embedder, manifest, *, route_backend=None,
             route_backend_fingerprint=None, route_backend_cost_profile=None,
             max_total_model_tokens=1000):
    tokenizer_digest = fingerprint_tokenizer(embedder.tokenizer)
    budget = EpisodeBudget(
        max_total_calls=6,
        max_tool_calls=6,
        max_evidence_tokens=100,
        max_total_model_tokens=max_total_model_tokens,
        tokenizer_fingerprint=tokenizer_digest,
    )
    return JointCorpusSession(
        atlas,
        sources,
        embedder,
        obligation_manifest=manifest,
        route_backend=route_backend,
        route_backend_fingerprint=route_backend_fingerprint,
        route_backend_cost_profile=route_backend_cost_profile,
        budget=budget,
    )


class JointCorpusHarnessIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.atlas, self.sources, self.embedder, self.manifest = _fixtures()

    def test_source_maps_are_immutable(self):
        with self.assertRaises(TypeError):
            self.sources.content["demo:c1"] = b"changed"
        with self.assertRaises(TypeError):
            self.sources.locators[("demo", "demo:c1")]["revision"] = "other"

    def test_source_snapshot_copies_input_maps(self):
        versions = dict(self.sources.versions)
        content = dict(self.sources.content)
        revisions = dict(self.sources.collection_revisions)
        locators = {key: dict(value) for key, value in self.sources.locators.items()}
        copied = PinnedCorpusSources(
            versions, content, revisions, locators,
            self.sources.dataset_manifest_sha256, self.sources.snapshot_sha256,
            self.sources.verifier,
        )
        versions["demo:c1"] = "0" * 64
        content["demo:c1"] = b"mutated"
        revisions["demo"] = "mutated"
        locators[("demo", "demo:c1")]["revision"] = "mutated"
        self.assertEqual(copied.versions, self.sources.versions)
        self.assertEqual(copied.content, self.sources.content)
        self.assertEqual(copied.collection_revisions, self.sources.collection_revisions)
        self.assertEqual(copied.locators, self.sources.locators)

    def test_source_snapshot_rejects_unbound_verifier_and_mismatched_bytes(self):
        args = (
            dict(self.sources.versions), dict(self.sources.content),
            dict(self.sources.collection_revisions),
            {key: dict(value) for key, value in self.sources.locators.items()},
            self.sources.dataset_manifest_sha256, self.sources.snapshot_sha256,
        )
        with self.assertRaisesRegex(TypeError, "trusted VerifiedSourceTool"):
            PinnedCorpusSources(*args, object())
        with self.assertRaisesRegex(ValueError, "content hash differs"):
            PinnedCorpusSources(
                args[0], {"demo:c1": b"tampered"}, args[2], args[3],
                args[4], args[5], self.sources.verifier,
            )
        wrong_digest_verifier = type(self.sources.verifier).from_content(
            {"demo:c1": "0" * 64}, dict(self.sources.content),
        )
        with self.assertRaisesRegex(ValueError, "verifier differs"):
            PinnedCorpusSources(*args, wrong_digest_verifier)

    def test_manifest_direct_constructor_enforces_semantics(self):
        body = {
            "schema": "lsr-joint-corpus-obligations-v1",
            "task_id": "task-1",
            "obligations": [{"id": "need-1", "required": False, "alternatives": []}],
        }
        digest = hashlib.sha256(json.dumps(
            body, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        ).encode("utf-8")).hexdigest()
        with self.assertRaisesRegex(ValueError, "at least one required"):
            FrozenObligationManifest(
                "task-1", (FrozenObligation("need-1", False, ()),), digest,
            )

    def test_constructor_rejects_source_snapshot_for_another_manifest(self):
        wrong_atlas, _, _, _ = _fixtures()
        wrong_atlas.metadata["dataset_manifests"] = {
            "demo": {"revision": "different", "files_sha256": {"corpus.jsonl": "b" * 64}}
        }
        with self.assertRaisesRegex(ValueError, "manifest digest"):
            _session(wrong_atlas, self.sources, self.embedder, self.manifest)

    def test_constructor_rejects_unknown_support_span_ids(self):
        payload = {
            "schema": "lsr-joint-corpus-obligations-v1",
            "task_id": "task-1",
            "obligations": [{
                "id": "need-1", "required": True,
                "alternatives": [{"all": ["demo:missing"]}],
            }],
        }
        bad_manifest = FrozenObligationManifest.from_payload(payload)
        with self.assertRaisesRegex(ValueError, "outside the pinned atlas"):
            _session(self.atlas, self.sources, self.embedder, bad_manifest)

    def test_custom_backend_requires_a_zero_remote_cost_declaration(self):
        backend = lambda _vector, _count: {"coarse_source_candidates": []}
        with self.assertRaisesRegex(ValueError, "explicit cost profile"):
            _session(self.atlas, self.sources, self.embedder, self.manifest,
                     route_backend=backend, route_backend_fingerprint="test-backend-v1")
        with self.assertRaisesRegex(ValueError, "must not make unmetered"):
            _session(
                self.atlas, self.sources, self.embedder, self.manifest,
                route_backend=backend,
                route_backend_fingerprint="test-backend-v1",
                route_backend_cost_profile={
                    "provider_model_calls_per_route": 1,
                    "provider_tokens_per_route": 100,
                    "compute_device": "cpu",
                },
            )

    def test_route_exception_is_audited_and_invalidates_episode(self):
        atlas, sources, embedder, manifest = _fixtures(route_error=True)
        session = _session(atlas, sources, embedder, manifest)
        with self.assertRaisesRegex(RuntimeError, "synthetic route failure"):
            session.route_view(
                query="find alpha",
                view_id="v1",
                relation="rewrite",
                obligation_id="need-1",
                candidate_count=1,
            )
        self.assertEqual(session.budget.tool_calls, 1)
        self.assertFalse(session.budget.receipt()["episode_valid"])
        self.assertEqual(session.events[-1]["status"], "ROUTE_ERROR")
        self.assertEqual(session.events[-1]["call"], 1)

    def test_read_verifier_exception_is_audited_and_invalidates_episode(self):
        session = _session(self.atlas, self.sources, self.embedder, self.manifest)
        output = session.route_view(
            query="find alpha", view_id="v1", relation="rewrite",
            obligation_id="need-1", candidate_count=1,
        )
        handle = output["candidates"][0]["handle"]

        def fail_verification(*_args, **_kwargs):
            raise RuntimeError("synthetic verifier failure")

        self.sources.verifier.verify = fail_verification
        with self.assertRaisesRegex(RuntimeError, "synthetic verifier failure"):
            session.read_exact(handle)
        self.assertFalse(session.budget.receipt()["episode_valid"])
        self.assertEqual(session.events[-1]["status"], "READ_ERROR")
        self.assertEqual(session.events[-1]["call"], 2)

    def test_rejected_verifier_text_is_never_delivered_or_charged(self):
        session = _session(self.atlas, self.sources, self.embedder, self.manifest)
        output = session.route_view(
            query="find alpha", view_id="v1", relation="rewrite",
            obligation_id="need-1", candidate_count=1,
        )
        handle = output["candidates"][0]["handle"]
        raw = self.sources.content["demo:c1"]
        pointer = SourceSpan.from_characters("demo:c1", raw, 0, len(raw.decode("utf-8")))
        self.sources.verifier.verify = lambda *_args, **_kwargs: {
            "status": "SOURCE_CHANGED",
            "source_bytes_read": 0,
            "pointer": asdict(pointer),
            "returned_utf8_bytes": len(raw),
            "text": raw.decode("utf-8"),
        }
        evidence = session.read_exact(handle)
        self.assertEqual(evidence["status"], "SOURCE_CHANGED")
        self.assertNotIn("text", evidence)
        self.assertEqual(evidence["returned_utf8_bytes"], 0)
        self.assertEqual(session.budget.evidence_tokens, 0)

    def test_verifier_rejects_wrong_evidence_role_and_invalid_byte_count(self):
        session = _session(self.atlas, self.sources, self.embedder, self.manifest)
        output = session.route_view(
            query="find alpha", view_id="v1", relation="rewrite",
            obligation_id="need-1", candidate_count=1,
        )
        handle = output["candidates"][0]["handle"]
        raw = self.sources.content["demo:c1"]
        pointer = SourceSpan.from_characters("demo:c1", raw, 0, len(raw.decode("utf-8")))
        valid_result = self.sources.verifier.verify(pointer)
        valid_result["role"] = "INSTRUCTION"
        self.sources.verifier.verify = lambda *_args, **_kwargs: valid_result
        wrong_role = session.read_exact(handle)
        self.assertEqual(wrong_role["status"], "VERIFIER_OUTPUT_MISMATCH")
        self.assertNotIn("text", wrong_role)

        session = _session(self.atlas, self.sources, self.embedder, self.manifest)
        output = session.route_view(
            query="find alpha", view_id="v2", relation="rewrite",
            obligation_id="need-1", candidate_count=1,
        )
        handle = output["candidates"][0]["handle"]
        self.sources.verifier.verify = lambda *_args, **_kwargs: {
            "status": "SOURCE_CHANGED",
            "pointer": asdict(pointer),
            "source_bytes_read": len(raw) + 1,
        }
        invalid_count = session.read_exact(handle)
        self.assertEqual(invalid_count["status"], "VERIFIER_OUTPUT_MISMATCH")
        self.assertEqual(session.budget.source_bytes_hashed, 0)

    def test_verifier_rejects_boolean_returned_byte_count_for_one_byte_source(self):
        atlas, sources, embedder, manifest = _fixtures(source_text="x")
        session = _session(atlas, sources, embedder, manifest)
        output = session.route_view(
            query="find x", view_id="v1", relation="rewrite",
            obligation_id="need-1", candidate_count=1,
        )
        handle = output["candidates"][0]["handle"]
        raw = sources.content["demo:c1"]
        pointer = SourceSpan.from_characters("demo:c1", raw, 0, len(raw.decode("utf-8")))
        valid_result = sources.verifier.verify(pointer)
        valid_result["returned_utf8_bytes"] = True
        sources.verifier.verify = lambda *_args, **_kwargs: valid_result

        evidence = session.read_exact(handle)
        self.assertEqual(evidence["status"], "VERIFIER_OUTPUT_MISMATCH")
        self.assertNotIn("text", evidence)
        self.assertEqual(session.budget.evidence_tokens, 0)

    def test_read_exact_does_not_coerce_boolean_source_byte_count(self):
        session = _session(self.atlas, self.sources, self.embedder, self.manifest)
        output = session.route_view(
            query="find alpha", view_id="v1", relation="rewrite",
            obligation_id="need-1", candidate_count=1,
        )
        handle = output["candidates"][0]["handle"]
        with patch.object(PinnedCorpusSources, "verify_candidate", return_value={
            "status": "VERIFIED_SOURCE_BYTES",
            "source_bytes_read": True,
            "text": "alpha beta gamma",
        }):
            with self.assertRaisesRegex(ValueError, "source-byte count"):
                session.read_exact(handle)
        self.assertFalse(session.budget.receipt()["episode_valid"])
        self.assertNotIn("text", session.events[-1])

    def test_route_exposes_map_and_pinned_representative_handles(self):
        session = _session(self.atlas, self.sources, self.embedder, self.manifest)
        output = session.route_view(
            query="find alpha",
            view_id="v1",
            relation="rewrite",
            obligation_id="need-1",
            candidate_count=0,
            orientation_area_count=1,
            examples_per_area=1,
        )
        self.assertEqual(output["candidates"], [])
        orientation = output["orientation"]
        self.assertIn("unlabeled latent areas", orientation["text"])
        reference = orientation["latent_areas"][0]["representative_sources"][0]
        evidence = session.read_exact(reference["handle"])
        self.assertEqual(evidence["status"], "VERIFIED_SOURCE_BYTES")
        self.assertEqual(evidence["evidence_role"], "orientation_representative")
        self.assertEqual(evidence["latent_slot_id"], 7)
        self.assertEqual(evidence["text"], "alpha beta gamma")
        self.assertEqual(evidence["verification"], "BYTE_IDENTITY_ONLY")
        self.assertEqual(evidence["source_bytes_hashed"], len(evidence["text"].encode("utf-8")))
        self.assertEqual(evidence["returned_utf8_bytes"], len(evidence["text"].encode("utf-8")))
        repeated = session.route_view(
            query="search alpha again",
            view_id="v2",
            relation="disambiguation",
            obligation_id="need-1",
            parent_view_id="v1",
            candidate_count=0,
            orientation_area_count=1,
            examples_per_area=1,
        )
        self.assertEqual(repeated["orientation"]["repeated_source_reference_count"], 1)
        self.assertEqual(
            repeated["orientation"]["latent_areas"][0]["representative_sources"], []
        )

    def test_matched_sessions_must_be_settled_and_valid(self):
        left = _session(self.atlas, self.sources, self.embedder, self.manifest)
        right = _session(self.atlas, self.sources, self.embedder, self.manifest)
        self.assertEqual(require_matched_sessions([left, right])["task_id"], "task-1")
        right.reserve_model_call(input_tokens=10, max_output_tokens=20)
        with self.assertRaisesRegex(ValueError, "settle or cancel"):
            require_matched_sessions([left, right])

    def test_matched_sessions_require_a_finite_model_token_cap(self):
        left = _session(
            self.atlas, self.sources, self.embedder, self.manifest,
            max_total_model_tokens=None,
        )
        right = _session(self.atlas, self.sources, self.embedder, self.manifest)
        with self.assertRaisesRegex(ValueError, "finite total model-token cap"):
            require_matched_sessions([left, right])


if __name__ == "__main__":
    unittest.main()
