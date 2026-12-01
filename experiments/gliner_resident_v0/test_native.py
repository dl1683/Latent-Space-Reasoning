"""Resident-reader contract tests, with fake weights and the real native decoder.

Run from the repository root in the pinned GLiNER runtime::

    python -m unittest experiments.gliner_resident_v0.test_native -v

These tests exercise persistence, packed decoding, provenance and replay refusal.
They do not establish pretrained-model quality or replace the real-corpus smoke.
Only the joint encoder call is stubbed when constructing the numerical fixture.
"""
from __future__ import annotations

import copy
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from gliner.decoding.decoder import SpanDecoder

from experiments.gliner_resident_v0 import cli, native


MODEL_PIN = "unit-fixture:fixed-weights-v1"


class _LabelTokenizer:
    model_max_length = 10

    def __init__(self):
        self.calls = []
        self.change_padded_sequence = False

    def __call__(self, labels, **kwargs):
        self.calls.append(dict(kwargs))
        vocabulary = {"person": 11, "place": 12}
        rows = [[1] + [vocabulary.get(word, 13) for word in label.split()] + [2]
                for label in labels]
        if not kwargs.get("padding"):
            return {"input_ids": rows}
        if self.change_padded_sequence:
            rows[0][1] = 13
        longest = max(map(len, rows))
        ids = [row + [0] * (longest - len(row)) for row in rows]
        masks = [[1] * len(row) + [0] * (longest - len(row)) for row in rows]
        return {"input_ids": torch.tensor(ids), "attention_mask": torch.tensor(masks)}


class _TextTokenizer:
    model_max_length = 128

    def __call__(self, *_args, **_kwargs):
        raise AssertionError("The fixture must not tokenize source text")


class _BackboneWrapper(torch.nn.Module):
    def __init__(self, positions):
        super().__init__()
        self.model = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=positions))
        self.calls = 0

    def forward(self, *_args, **_kwargs):
        self.calls += 1
        raise AssertionError("The fixture must not call the source encoder")


class _TokenRep(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.bert_layer = _BackboneWrapper(128)
        self.labels_encoder = _BackboneWrapper(8)
        self.label_calls = 0

    def encode_labels(self, input_ids, attention_mask):
        self.label_calls += 1
        self.last_ids = input_ids.clone()
        self.last_mask = attention_mask.clone()
        # Known labels have orthogonal vectors. Unknown labels have neither.
        return torch.stack(((input_ids[:, 1] == 11).float(),
                            (input_ids[:, 1] == 12).float()), dim=-1)


class _Network(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.token_rep_layer = _TokenRep()
        self.span_rep_layer = torch.nn.Identity()
        # Nonidentity projection exposes missing or repeated prompt projection.
        self.prompt_rep_layer = torch.nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            self.prompt_rep_layer.weight.copy_(torch.diag(torch.tensor([2.0, 3.0])))


class _Model:
    def __init__(self):
        self.config = SimpleNamespace(
            hidden_size=2, max_width=2, max_len=128, span_mode="markerV0",
            labels_encoder="unit-label-encoder", post_fusion_schema="",
            subtoken_pooling="first", use_calibrator=False,
            logit_temperature=2.0, logit_bias=-0.25,
        )
        self.model = _Network()
        self.data_processor = SimpleNamespace(
            transformer_tokenizer=_TextTokenizer(), labels_tokenizer=_LabelTokenizer(),
        )
        self.decoder = SpanDecoder(self.config)
        self.device = torch.device("cpu")
        self._resident_model_pin = MODEL_PIN

    def eval(self):
        self.model.eval()
        return self


class ResidentNativeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.world_dir = Path(self.temp.name) / "world"
        self.docs = [
            {"source_id": "a", "text": "Åda Lovelace"},
            {"source_id": "b", "text": "Paris France"},
        ]
        joined = "Åda Lovelace\n|\nParis France"
        self.metadata = {
            "sources": [
                {"source_id": "a", "char_start": 0, "char_end": 12,
                 "source_sha256": hashlib.sha256(self.docs[0]["text"].encode()).hexdigest(),
                 "source_bytes": len(self.docs[0]["text"].encode())},
                {"source_id": "b", "char_start": 15, "char_end": 27,
                 "source_sha256": hashlib.sha256(self.docs[1]["text"].encode()).hexdigest(),
                 "source_bytes": len(self.docs[1]["text"].encode())},
            ],
            "word_starts": [0, 4, 13, 15, 21],
            "word_ends": [3, 12, 14, 20, 27],
            "word_owners": [0, 0, -1, 1, 1],
            "grid_shape": [5, 2],
            "joined_source_sha256": hashlib.sha256(joined.encode()).hexdigest(),
        }
        # Retain singles and within-source pairs, with holes around the boundary.
        self.positions = np.array([0, 1, 2, 6, 7, 8], dtype=np.int64)
        self.vectors = np.array([
            [2, -4], [4, -3], [1, -2], [-4, 4], [-3, 1], [-4, 2],
        ], dtype=np.float32)
        self.grid = np.zeros((5, 2, 2), dtype=np.float32)
        self.grid.reshape(-1, 2)[self.positions] = self.vectors
        self.valid = np.zeros((5, 2), dtype=np.bool_)
        self.valid.flat[self.positions] = True
        self.model = _Model()
        prepared = (self.grid, self.valid, copy.deepcopy(self.metadata),
                    np.zeros((6, 1), dtype=np.float32), {"text_encoder_calls": 1}, None)
        with patch.object(native, "_prepare_native", return_value=prepared) as encoder:
            self.manifest = native.build_world(self.model, self.docs, self.world_dir, MODEL_PIN)
        encoder.assert_called_once()

    def load(self, model=None):
        return native.ResidentWorld.load(model or self.model, self.world_dir,
                                        expected_world_pin=self.manifest["world_pin"],
                                        expected_model_pin=MODEL_PIN)

    def test_packed_decode_matches_native_dense_grid_and_exact_locators(self):
        world = self.load()
        result = world.query(["person", "place"], threshold=0.7)
        self.assertEqual(native.candidate_signature(result["candidates"]), [
            ("a", 0, 12, "person"), ("b", 0, 5, "place"), ("b", 6, 12, "place"),
        ])
        self.assertEqual([row["candidate_id"] for row in result["candidates"]],
                         ["span:1", "span:6", "span:8"])
        self.assertEqual([world.read_exact(row, self.docs) for row in result["candidates"]],
                         ["Åda Lovelace", "Paris", "France"])
        expected_logits = self.vectors @ np.diag(np.array([2.0, 3.0], dtype=np.float32))
        np.testing.assert_array_equal(world.last_logits, expected_logits)
        expected_scores = torch.sigmoid(torch.tensor([8.0, 12.0, 6.0]) / 2.0 - 0.25).numpy()
        np.testing.assert_allclose([row["score"] for row in result["candidates"]],
                                   expected_scores, rtol=0, atol=1e-7)

        # Separate ordinary grid route: no explicit span indices or resident helper.
        dense_logits = torch.full((1, 5, 2, 2), -1e6)
        dense_logits.view(-1, 2)[self.positions] = torch.from_numpy(expected_logits)
        dense = self.model.decoder.decode(
            tokens=[["Åda", "Lovelace", "|", "Paris", "France"]],
            id_to_classes={1: "person", 2: "place"}, model_output=dense_logits,
            flat_ner=True, multi_label=False, threshold=0.7,
        )[0]
        self.assertEqual(sorted((row.start, row.end, row.entity_type) for row in dense),
                         sorted((row["word_start"], row["word_end"], row["label"])
                                for row in result["candidates"]))

    def test_reuses_numeric_world_for_changed_labels_without_source_replay(self):
        archive_before = (self.world_dir / "bank.npz").read_bytes()
        manifest_before = (self.world_dir / "manifest.json").read_bytes()
        world = self.load()
        first = world.query(["person", "place"], threshold=0.7)
        logits = world.last_logits.copy()
        second = world.query(["place", "person"], threshold=0.7)
        self.assertEqual(native.candidate_signature(first["candidates"]),
                         native.candidate_signature(second["candidates"]))
        np.testing.assert_array_equal(world.last_logits, logits[:, ::-1])
        third = world.query(["unrelated"], threshold=0.7)
        self.assertEqual(third["candidates"], [])
        self.assertEqual(self.model.model.token_rep_layer.label_calls, 3)
        self.assertEqual(self.model.model.token_rep_layer.bert_layer.calls, 0)
        for result in (first, second, third):
            for field in ("warm_text_encoder_calls", "text_encoder_attempts",
                          "text_tokenizer_attempts", "fallback_calls", "source_reads"):
                self.assertEqual(result["stats"][field], 0)
        self.assertEqual((self.world_dir / "bank.npz").read_bytes(), archive_before)
        self.assertEqual((self.world_dir / "manifest.json").read_bytes(), manifest_before)

    def test_persisted_artifacts_exclude_source_text_tokens_and_query_labels(self):
        for path in self.world_dir.iterdir():
            data = path.read_bytes()
            for doc in self.docs:
                self.assertNotIn(doc["text"].encode(), data)
        with np.load(self.world_dir / "bank.npz", allow_pickle=False) as bank:
            self.assertEqual(set(bank.files),
                             {"vectors", "positions", "grid_shape", "world_pin", "model_pin"})
            self.assertTrue(all(bank[key].dtype.kind != "O" for key in bank.files))
            np.testing.assert_array_equal(bank["positions"], self.positions)

        def keys(value):
            if isinstance(value, dict):
                for key, child in value.items():
                    yield key
                    yield from keys(child)
            elif isinstance(value, list):
                for child in value:
                    yield from keys(child)

        self.assertFalse(set(keys(self.manifest)) & {"text", "tokens", "input_ids", "labels"})

    def test_refuses_stale_world_model_calibration_and_checkpoint_identity(self):
        for kwargs, message in (
            ({"expected_world_pin": "stale-world"}, "Stale world"),
            ({"expected_model_pin": "wrong-model"}, "Incompatible model"),
        ):
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(ValueError, message):
                native.ResidentWorld.load(_Model(), self.world_dir, **kwargs)
        changed = _Model()
        changed.config.logit_bias = 0.0
        with self.assertRaisesRegex(ValueError, "calibration"):
            native.ResidentWorld.load(changed, self.world_dir)
        wrong_weights = _Model()
        wrong_weights._resident_model_pin = "different-checkpoint"
        with self.assertRaisesRegex(ValueError, "checkpoint model pin"):
            native.ResidentWorld.load(wrong_weights, self.world_dir)
        world = self.load()
        self.model.config.logit_temperature = 1.0
        with self.assertRaisesRegex(ValueError, "configuration changed"):
            world.query(["person"])
        self.model.config.logit_temperature = 2.0
        self.model._resident_model_pin = "different-checkpoint"
        with self.assertRaisesRegex(ValueError, "checkpoint model pin"):
            world.query(["person"])

    def test_refuses_altered_manifest_or_archive(self):
        manifest_path = self.world_dir / "manifest.json"
        original = manifest_path.read_bytes()
        altered = copy.deepcopy(self.manifest)
        altered["word_ends"][0] += 1
        manifest_path.write_text(json.dumps(altered), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "manifest pin mismatch"):
            self.load()
        manifest_path.write_bytes(original)
        archive_path = self.world_dir / "bank.npz"
        archive_path.write_bytes(archive_path.read_bytes() + b"changed")
        with self.assertRaisesRegex(ValueError, "[Dd]igest|[Hh]ash|SHA|sha"):
            self.load()

    def test_exact_read_refuses_changed_source_and_tampered_candidate(self):
        world = self.load()
        candidate = world.query(["person"], threshold=0.7)["candidates"][0]
        self.assertEqual(world.read_exact(candidate, {"a": "Åda Lovelace"}), "Åda Lovelace")
        with self.assertRaisesRegex(ValueError, "Source revision/hash mismatch"):
            world.read_exact(candidate, {"a": "Ada Lovelace"})
        with self.assertRaisesRegex(ValueError, "Pinned source unavailable"):
            world.read_exact(candidate, {})
        changes = ({"world_pin": "stale"}, {"model_pin": "stale"},
                   {"start": 1}, {"source_sha256": "altered"},
                   {"candidate_id": "span:4"}, {"candidate_id": "not-a-span"})
        for changed_fields in changes:
            with self.subTest(changed_fields=changed_fields), self.assertRaises(ValueError):
                world.read_exact({**candidate, **changed_fields}, self.docs)

    def test_label_validation_and_no_silent_truncation(self):
        world = self.load()
        invalid = ([], [""], [" person"], ["person "], ["person", "person"], [3], "person")
        for labels in invalid:
            with self.subTest(labels=labels), self.assertRaises(ValueError):
                world.query(labels)
        with self.assertRaisesRegex(ValueError, "Label subword limit exceeded"):
            world.query(["one two three four five six seven"])
        self.assertEqual(self.model.model.token_rep_layer.label_calls, 0)
        tokenizer = self.model.data_processor.labels_tokenizer
        tokenizer.change_padded_sequence = True
        with self.assertRaisesRegex(ValueError, "changed the complete sequence"):
            world.query(["person"])
        self.assertEqual(self.model.model.token_rep_layer.label_calls, 0)
        self.assertTrue(all(call.get("truncation") is False for call in tokenizer.calls))

    def test_text_replay_guards_refuse_direct_and_swallowed_attempts(self):
        world = self.load()
        rep = self.model.model.token_rep_layer
        original = rep.encode_labels
        for route in ("encoder", "tokenizer"):
            def replay(ids, mask, route=route):
                if route == "encoder":
                    rep.bert_layer(ids)
                else:
                    self.model.data_processor.transformer_tokenizer("source text")
                return original(ids, mask)

            with self.subTest(route=route), patch.object(rep, "encode_labels", side_effect=replay):
                with self.assertRaisesRegex(RuntimeError, "forbids corpus text"):
                    world.query(["person"])

        def swallowed(ids, mask):
            try:
                rep.bert_layer(ids)
            except RuntimeError:
                pass
            return original(ids, mask)

        with patch.object(rep, "encode_labels", side_effect=swallowed):
            with self.assertRaisesRegex(RuntimeError, "attempted source replay"):
                world.query(["person"])
        recovered = world.query(["person"], threshold=0.7)
        self.assertEqual(len(recovered["candidates"]), 1)
        self.assertEqual(recovered["stats"]["text_encoder_attempts"], 0)
        self.assertEqual(recovered["stats"]["text_tokenizer_attempts"], 0)
        self.assertEqual(rep.bert_layer.calls, 0)

    def run_server(self, world, requests, source_path=None):
        argv = ["resident", "serve", "--model", "unused-model", "--world", str(self.world_dir)]
        if source_path is not None:
            argv += ["--sources", str(source_path)]
        stdin = io.StringIO("".join(json.dumps(request) + "\n" for request in requests))
        stdout = io.StringIO()
        # Keep the real resident world/query/read logic; replace model loading only.
        with patch.object(cli, "load_model", return_value=self.model) as loader, \
                patch.object(cli.ResidentWorld, "load", return_value=world), \
                patch.object(cli, "MODEL_PIN", MODEL_PIN), \
                patch.object(cli.sys, "argv", argv), \
                patch.object(cli.sys, "stdin", stdin), \
                patch.object(cli.sys, "stdout", stdout):
            cli.main()
        loader.assert_called_once()
        return [json.loads(line) for line in stdout.getvalue().splitlines()]

    def test_server_survives_nonobject_requests_and_reuses_resident_world(self):
        world = self.load()
        responses = self.run_server(world, [
            [], None, 42,
            {"id": "next", "op": "query", "labels": ["person"], "threshold": 0.7},
            {"id": "status", "op": "status"},
        ])
        self.assertEqual(len(responses), 5)
        for response in responses[:3]:
            self.assertFalse(response["ok"])
            self.assertIn("JSON object", response["error"])
        self.assertTrue(responses[3]["ok"])
        self.assertEqual(responses[3]["id"], "next")
        self.assertEqual(len(responses[3]["result"]["candidates"]), 1)
        self.assertEqual(responses[4]["result"]["counters"],
                         {"queries": 1, "source_opens": 0, "returned_characters": 0})

    def test_server_counts_source_open_even_when_revision_check_refuses(self):
        world = self.load()
        candidate = world.query(["person"], threshold=0.7)["candidates"][0]
        source_path = Path(self.temp.name) / "edited-sources.json"
        revised = copy.deepcopy(self.docs)
        revised[0]["text"] += " revised"
        source_path.write_text(json.dumps({"documents": revised}), encoding="utf-8")
        responses = self.run_server(world, [
            {"id": "read", "op": "read", "candidate": candidate},
            {"id": "next", "op": "query", "labels": ["person"], "threshold": 0.7},
            {"id": "status", "op": "status"},
        ], source_path)
        self.assertFalse(responses[0]["ok"])
        self.assertIn("Source revision/hash mismatch", responses[0]["error"])
        self.assertTrue(responses[1]["ok"])
        self.assertEqual(responses[2]["result"]["counters"],
                         {"queries": 1, "source_opens": 1, "returned_characters": 0})

    def test_orientation_caps_audited_terms_and_separates_numeric_read_accounting(self):
        world = self.load()
        source_path = Path(self.temp.name) / "sources.json"
        source_path.write_text(json.dumps({"documents": self.docs}), encoding="utf-8")
        responses = self.run_server(world, [
            {"id": "map", "op": "orient", "labels": ["person", "place"],
             "threshold": 0.7, "max_candidates": 2},
            {"id": "status", "op": "status"},
        ], source_path)
        self.assertTrue(responses[0]["ok"])
        orientation = responses[0]["result"]
        self.assertEqual([row["text"] for row in orientation["evidence"]], ["Paris", "Åda Lovelace"])
        self.assertEqual([(row["candidate"]["source_id"], row["candidate"]["start"],
                           row["candidate"]["end"]) for row in orientation["evidence"]],
                         [("b", 0, 5), ("a", 0, 12)])
        self.assertEqual(orientation["summary"],
                         "Candidate corpus terms for person, place:\n"
                         "- Paris (place); b characters 0:5\n"
                         "- Åda Lovelace (person); a characters 0:12")
        self.assertEqual(orientation["world_pin"], self.manifest["world_pin"])
        self.assertEqual(orientation["omitted_candidates"], 1)
        self.assertEqual(orientation["orientation_source_opens"], 2)
        for field in ("source_reads", "warm_text_encoder_calls", "text_encoder_attempts",
                      "text_tokenizer_attempts", "fallback_calls"):
            self.assertEqual(orientation["query_stats"][field], 0)
        self.assertEqual(responses[1]["result"]["counters"],
                         {"queries": 1, "source_opens": 2, "returned_characters": 17})


if __name__ == "__main__":
    unittest.main()
