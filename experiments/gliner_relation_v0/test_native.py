"""Behavioral checks for retained relation readout and explicit composition.

Run with ``python -m unittest experiments.gliner_relation_v0.test_native -v``.
Synthetic numerical fixtures test software contracts only. They do not establish
pretrained relation extraction, learned recurrence, or real-document quality.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from experiments.gliner_relation_v0 import native
from experiments.gliner_relation_v0.composition import compose, identity_hash, witness_candidates


def _fixture():
    def candidate(identifier, source, surface, start):
        return {"id": identifier, "source_id": source, "start": start,
                "end": start + len(surface), "source_sha256": f"source-hash-{source}",
                "identity_sha256": identity_hash(surface)}

    def edge(identifier, head, tail, relation, probability):
        return {"id": identifier, "head_id": head, "tail_id": tail,
                "relation": relation, "score": probability}

    return {
        "world_pin": "world:unit-v1", "model_pin": "model:unit-v1",
        "schema": ["parent", "location"],
        "candidates": [
            candidate("a1", "doc-a", "Ada", 0),
            candidate("b1", "doc-a", "Bridge", 10),
            candidate("d1", "doc-a", "Delta", 20),
            candidate("b2", "doc-b", "Bridge", 0),
            candidate("d2", "doc-b", "Delta", 10),
            candidate("x2", "doc-b", "Other", 20),
            candidate("c2", "doc-b", "Result", 30),
            candidate("f2", "doc-b", "Alternative", 40),
            candidate("z2", "doc-b", "False destination", 60),
        ],
        "relations": [
            edge("first-main", "a1", "b1", "parent", 0.8),
            edge("first-independent", "a1", "d1", "parent", 0.6),
            edge("second-main", "b2", "c2", "location", 0.9),
            edge("second-independent", "d2", "f2", "location", 0.7),
            edge("same-doc-distractor", "x2", "z2", "location", 0.99),
        ],
    }


class CompositionTests(unittest.TestCase):
    def setUp(self):
        self.readout = _fixture()
        self.path = ["parent", "location"]

    def run_path(self, readout=None, **kwargs):
        return compose(self.readout if readout is None else readout, "Ada", self.path,
                       minimum_score=0.4, **kwargs)

    def test_two_steps_bind_across_documents_and_preserve_occurrence_witnesses(self):
        result = self.run_path()
        self.assertTrue(result["completed"])
        self.assertEqual(len(result["updates"]), 2)
        self.assertEqual([row["candidate_id"] for row in result["answers"]], ["c2", "f2"])
        self.assertAlmostEqual(result["answers"][0]["score"], 0.72)
        self.assertAlmostEqual(result["answers"][1]["score"], 0.42)
        self.assertEqual(result["answers"][0]["relation_ids"], ["first-main", "second-main"])
        self.assertEqual(result["answers"][1]["relation_ids"],
                         ["first-independent", "second-independent"])
        self.assertNotEqual(result["updates"][0]["state_sha256"],
                            result["updates"][1]["state_sha256"])
        self.assertEqual(result["source_reads"], 0)
        self.assertEqual(result["text_fallbacks"], 0)
        # Both occurrences of the transported identity must remain auditable.
        audited = {row["id"] for row in witness_candidates(self.readout, result)}
        self.assertEqual(audited, {"a1", "b1", "b2", "c2", "d1", "d2", "f2"})
        normalized_seed = compose(self.readout, "  ＡＤＡ  ", self.path, minimum_score=0.4)
        self.assertEqual(normalized_seed["answers"], result["answers"])

    def test_same_document_and_reversed_roles_do_not_supply_binding(self):
        # Bridge and Other share doc-b, but only Bridge receives first-hop state.
        self.assertNotIn("z2", [row["candidate_id"] for row in self.run_path()["answers"]])
        variants = []
        missing_join = copy.deepcopy(self.readout)
        missing_join["relations"] = [row for row in missing_join["relations"]
                                     if row["id"] != "second-main"]
        variants.append(("missing_join", missing_join))
        reversed_role = copy.deepcopy(self.readout)
        row = next(row for row in reversed_role["relations"] if row["id"] == "second-main")
        row["head_id"], row["tail_id"] = row["tail_id"], row["head_id"]
        variants.append(("reversed_role", reversed_role))
        for name, readout in variants:
            with self.subTest(name=name):
                self.assertEqual([row["candidate_id"] for row in self.run_path(readout)["answers"]],
                                 ["f2"])

    def test_thresholded_and_binary_controls_use_the_same_retained_inventory(self):
        original = copy.deepcopy(self.readout)
        weighted = self.run_path(edge_threshold=0.65)
        binary = self.run_path(edge_threshold=0.65, binary_edges=True)
        self.assertEqual([row["candidate_id"] for row in weighted["answers"]], ["c2"])
        self.assertEqual([row["candidate_id"] for row in binary["answers"]], ["c2"])
        self.assertAlmostEqual(weighted["answers"][0]["score"], 0.72)
        self.assertEqual(binary["answers"][0]["score"], 1.0)
        self.assertEqual(weighted["answers"][0]["relation_ids"],
                         binary["answers"][0]["relation_ids"])
        self.assertEqual(weighted["seed_occurrences"], binary["seed_occurrences"])
        self.assertEqual(self.readout, original)
        with self.assertRaisesRegex(ValueError, "explicit edge_threshold"):
            self.run_path(binary_edges=True)

    def test_suppression_and_restore_preserve_independent_path_and_inputs(self):
        original = copy.deepcopy(self.readout)
        baseline = self.run_path()
        disabled = self.run_path(disabled_relation_ids=["first-main"])
        self.assertEqual([row["candidate_id"] for row in disabled["answers"]], ["f2"])
        self.assertAlmostEqual(disabled["answers"][0]["score"], 0.42)
        self.assertEqual(disabled["answers"][0]["relation_ids"],
                         ["first-independent", "second-independent"])
        restored = self.run_path()
        self.assertEqual(restored["answers"], baseline["answers"])
        self.assertEqual(restored["updates"], baseline["updates"])
        self.assertEqual(self.readout, original)

    def test_incomplete_path_does_not_decode_a_final_answer(self):
        for budget in (0, 1):
            with self.subTest(budget=budget):
                stopped = self.run_path(max_updates=budget)
                self.assertFalse(stopped["completed"])
                self.assertEqual(len(stopped["updates"]), budget)
                self.assertEqual(stopped["answers"], [])
        self.assertTrue(self.run_path(max_updates=2)["completed"])
        self.assertEqual(compose(self.readout, "absent", self.path)["answers"], [])

    def test_rejects_invalid_inventory_and_undeclared_programs(self):
        changes = [
            ("nonfinite", lambda data: data["relations"][0].update(score=float("nan"))),
            ("out_of_range", lambda data: data["relations"][0].update(score=1.1)),
            ("missing_endpoint", lambda data: data["relations"][0].update(tail_id="absent")),
            ("cross_source", lambda data: data["relations"][0].update(tail_id="b2")),
            ("duplicate_candidate", lambda data: data["candidates"].append(data["candidates"][0])),
            ("duplicate_relation", lambda data: data["relations"].append(data["relations"][0])),
        ]
        for name, change in changes:
            with self.subTest(name=name):
                altered = copy.deepcopy(self.readout)
                change(altered)
                with self.assertRaises(ValueError):
                    self.run_path(altered)
        with self.assertRaisesRegex(ValueError, "absent from this world"):
            self.run_path(disabled_relation_ids=["absent"])
        with self.assertRaisesRegex(ValueError, "requires rebuilding"):
            compose(self.readout, "Ada", ["new-schema"])

    def test_witness_audit_refuses_stale_world_and_model_outputs(self):
        result = self.run_path()
        for field in ("world_pin", "model_pin"):
            with self.subTest(field=field):
                stale = {**result, field: "stale"}
                with self.assertRaises(ValueError):
                    witness_candidates(self.readout, stale)


class _TinyBoundaryModel(torch.nn.Module):
    """Fake encoder with a real GLiNER2 relation-head class and fixed tiny weights."""

    def __init__(self):
        super().__init__()
        from gliner2.models.boundary.relations import SparseRelationScorer

        self.hidden_size = 2
        self.boundary_settings = SimpleNamespace(
            relation_temperature=2.0, directional_relation_states=True,
        )
        self.config = SimpleNamespace(token_pooling="mean", architecture="boundary")
        self.encoder = torch.nn.Identity()
        self.processor = SimpleNamespace()
        self._resident_model_pin = "test:tiny-boundary-v1"
        self.relation_scorer = SparseRelationScorer(
            2, dropout=0.0, relation_query_dim=4, use_biaffine_content=False,
        )
        with torch.no_grad():
            for parameter in self.relation_scorer.parameters():
                parameter.zero_()
            # Ordered head/tail content and one relation coordinate affect output.
            self.relation_scorer.mlp[0].weight[0, 0] = 1.0
            self.relation_scorer.mlp[0].weight[0, 4] = -1.0
            self.relation_scorer.mlp[0].weight[1, 8] = 1.0
            self.relation_scorer.mlp[3].weight[0, 0] = 1.0
            self.relation_scorer.mlp[3].weight[0, 1] = 0.5

    def encode_tokens(self, *_args, **_kwargs):
        raise AssertionError("A retained fixture must not run the corpus encoder")


class NativePersistenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.world_dir = Path(self.temp.name) / "world"
        self.model = _TinyBoundaryModel()
        self.docs = [{"source_id": "a", "text": "Ada Bridge"},
                     {"source_id": "b", "text": "Bridge Result"}]
        self.schema = ["parent", "location"]
        text, sources = native._join(self.docs)
        starts, ends = [0, 4, 12, 19], [3, 10, 18, 25]
        self.inventory = [native._candidate(sources, starts, ends, text, i, i + 1)
                          for i in range(4)]
        rows = []
        for i, (h, t) in enumerate(((0, 1), (2, 3))):
            row = {"head_id": self.inventory[h]["id"], "tail_id": self.inventory[t]["id"],
                   "relation": self.schema[i], "pair_index": i}
            rows.append({**row, "id": native._hash(native._canonical(row))})
        self.arrays = {
            "text_states": np.array([[[3, 0], [1, 0], [2, 0], [-1, 0]]], dtype=np.float32),
            "relation_states": np.array([[[1, 0, 0, 0], [0, 1, 0, 0]]], dtype=np.float32),
            "batch_index": np.array([0, 0], dtype=np.int64),
            "relation_index": np.array([0, 1], dtype=np.int64),
            "head_start": np.array([0, 2], dtype=np.int64),
            "head_end": np.array([1, 3], dtype=np.int64),
            "tail_start": np.array([1, 3], dtype=np.int64),
            "tail_end": np.array([2, 4], dtype=np.int64),
            "head_prob": np.array([0.8, 0.9], dtype=np.float32),
            "tail_prob": np.array([0.7, 0.6], dtype=np.float32),
        }
        batch = SimpleNamespace(start_mappings=[starts], end_mappings=[ends])
        prepared = (text, sources, self.schema, batch, {}, None, None,
                    {"joint_encoder_calls": 1, "words": 4})
        admitted = (self.arrays, self.inventory, rows, {"retained_pair_rows": 2})
        # Encoder/proposals are fixture seams; persistence and head scoring are real.
        with patch.object(native, "_prepare", return_value=prepared), \
                patch.object(native, "_admit", return_value=admitted):
            self.manifest = native.build_world(
                self.model, self.docs, self.schema, self.world_dir, self.model._resident_model_pin,
            )

    def load(self, model=None):
        return native.ResidentRelations.load(
            model or self.model, self.world_dir,
            expected_world_pin=self.manifest["world_pin"],
            expected_model_pin=self.manifest["model_pin"],
        )

    def test_roundtrip_rescores_real_head_and_keeps_sources_separate(self):
        from gliner2.models.boundary.relations import RelationPairBatch

        tensors = {key: torch.from_numpy(value.copy()) for key, value in self.arrays.items()}
        pairs = RelationPairBatch(**{key: tensors[key] for key in native._ARRAYS[2:]})
        with torch.inference_mode():
            direct = self.model.relation_scorer(
                tensors["text_states"], tensors["relation_states"], None, pairs,
            ).numpy()
        world = self.load()
        before = (self.world_dir / "state.npz").read_bytes()
        readout = world.infer()
        np.testing.assert_array_equal(world.last_logits, direct)
        np.testing.assert_array_equal(
            np.array([row["score"] for row in readout["relations"]], dtype=np.float32),
            torch.sigmoid(torch.from_numpy(direct) / 2.0).numpy(),
        )
        self.assertEqual(readout["schema"], self.schema)
        answer = compose(readout, "Ada", self.schema, minimum_score=0.4)
        self.assertEqual(len(answer["answers"]), 1)
        by_id = {row["id"]: row for row in readout["candidates"]}
        candidate = by_id[answer["answers"][0]["candidate_id"]]
        self.assertEqual(world.read_exact(candidate, self.docs), "Result")
        self.assertEqual((candidate["source_id"], candidate["start"], candidate["end"]), ("b", 7, 13))
        swapped = world.infer("swap_roles")
        self.assertEqual(compose(swapped, "Ada", self.schema, minimum_score=0.4)["answers"], [])
        restored = world.infer()
        self.assertEqual(restored["relations"], readout["relations"])
        self.assertEqual((self.world_dir / "state.npz").read_bytes(), before)
        for field in ("warm_text_encoder_calls", "source_reads", "fallback_calls",
                      "encoder_attempts", "tokenizer_attempts"):
            self.assertEqual(readout["stats"][field], 0)
        for path in self.world_dir.iterdir():
            for doc in self.docs:
                self.assertNotIn(doc["text"].encode(), path.read_bytes())
        with np.load(self.world_dir / "state.npz", allow_pickle=False) as bank:
            self.assertEqual(set(bank.files), set(native._ARRAYS))
            self.assertTrue(all(bank[key].dtype.kind != "O" for key in bank.files))

    def test_pins_source_versions_and_locator_coherence_fail_closed(self):
        for kwargs in ({"expected_world_pin": "stale"}, {"expected_model_pin": "wrong"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                native.ResidentRelations.load(_TinyBoundaryModel(), self.world_dir, **kwargs)
        changed_model = _TinyBoundaryModel()
        changed_model._resident_model_pin = "different-weights"
        with self.assertRaises(ValueError):
            native.ResidentRelations.load(changed_model, self.world_dir)
        changed_model = _TinyBoundaryModel()
        changed_model.boundary_settings.relation_temperature = 1.0
        with self.assertRaises(ValueError):
            native.ResidentRelations.load(changed_model, self.world_dir)
        world = self.load()
        candidate = world.infer()["candidates"][0]
        for mutation in ({"world_pin": "stale"}, {"start": 1}, {"identity_sha256": "0" * 64}):
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                world.read_exact({**candidate, **mutation}, self.docs)
        unpinned = {key: value for key, value in candidate.items() if key != "world_pin"}
        with self.assertRaises(ValueError):
            world.read_exact(unpinned, self.docs)
        with self.assertRaisesRegex(ValueError, "source version/hash"):
            world.read_exact(candidate, {"a": "Ada Bridge revised"})
        with self.assertRaises((KeyError, ValueError)):
            world.read_exact(candidate, {})

        # Even a new internally hashed manifest must have coherent word/char locators.
        altered = copy.deepcopy(self.manifest)
        altered["candidates"][0]["start"] += 1
        altered["world_pin"] = native._world_pin(altered)
        path = self.world_dir / "manifest.json"
        original = path.read_bytes()
        path.write_text(json.dumps(altered), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "locator mismatch"):
            native.ResidentRelations.load(_TinyBoundaryModel(), self.world_dir)
        path.write_bytes(original)
        artifact = self.world_dir / "state.npz"
        artifact.write_bytes(artifact.read_bytes() + b"changed")
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.load(_TinyBoundaryModel())

    def test_invalid_endpoint_arrays_are_rejected_before_native_clamping(self):
        mutations = [
            ("head_start", np.array([-1, 2], dtype=np.int64)),
            ("tail_end", np.array([99, 4], dtype=np.int64)),
            ("relation_index", np.array([0, 9], dtype=np.int64)),
            ("batch_index", np.array([0, 1], dtype=np.int64)),
            ("head_prob", np.array([1.1, 0.9], dtype=np.float32)),
            ("tail_prob", np.array([0.7, np.nan], dtype=np.float32)),
            ("head_end", np.array([1, 3], dtype=np.int32)),
        ]
        for name, value in mutations:
            with self.subTest(name=name), self.assertRaises(ValueError):
                native._validate_arrays(self.manifest, {**self.arrays, name: value})
        incomplete = copy.deepcopy(self.manifest)
        incomplete["word_ends"].pop()
        with self.assertRaisesRegex(ValueError, "Incomplete retained word offsets"):
            native._validate_arrays(incomplete, self.arrays)

    def test_warm_guard_rejects_even_swallowed_source_replay(self):
        for route in ("encoder", "encode_tokens", "processor"):
            with self.subTest(route=route):
                model = _TinyBoundaryModel()
                world = self.load(model)
                actual_head = model.relation_scorer.forward

                def replay(*args, **kwargs):
                    try:
                        if route == "encoder":
                            model.encoder(torch.zeros(1))
                        elif route == "encode_tokens":
                            model.encode_tokens(None)
                        else:
                            model.processor.tokenizer("source text")
                    except RuntimeError:
                        pass
                    return actual_head(*args, **kwargs)

                with patch.object(model.relation_scorer, "forward", side_effect=replay):
                    with self.assertRaisesRegex(RuntimeError, "forbidden replay attempt"):
                        world.infer()
                # This guard deliberately invalidates the resident process.
                with self.assertRaisesRegex(RuntimeError, "invalidated this resident process"):
                    world.infer()


class RelexStructureTests(unittest.TestCase):
    """Portable archive checks; no pretrained model or semantic fixture runs."""

    def setUp(self):
        from experiments.gliner_relation_v0 import relex
        self.relex = relex
        text, sources = native._join([
            {"source_id": "first", "text": "Ada Bridge unused"},
            {"source_id": "second", "text": "Bridge Result"},
        ])
        starts, ends = [0, 4, 11, 19, 26], [3, 10, 17, 25, 32]
        candidates = [native._candidate(sources, starts, ends, text, i, i + 1)
                      for i in (0, 1, 3, 4)]
        rows = []
        for i, (head, tail, relation) in enumerate(((0, 1, "parent"), (2, 3, "location"))):
            row = {"head_id": candidates[head]["id"], "tail_id": candidates[tail]["id"],
                   "relation": relation, "pair_index": i, "native_pair_index": i,
                   "relation_index": i}
            row["id"] = native._hash(native._canonical(row))
            rows.append(row)
        self.manifest = {"format": relex.FORMAT, "model_signature": {"hidden_size": 2},
                         "relations": ["parent", "location"], "sources": sources,
                         "word_starts": starts, "word_ends": ends,
                         "candidates": candidates, "pair_rows": rows}
        endpoints = np.arange(8, dtype=np.float32).reshape(1, 4, 2)
        self.arrays = {
            "pair_inputs": np.concatenate((endpoints[:, [0, 2]], endpoints[:, [1, 3]]), -1),
            "relation_states": np.ones((1, 2, 2), dtype=np.float32),
            "endpoint_vectors": endpoints,
            "entity_spans": np.array([[[0, 0], [1, 1], [3, 3], [4, 4]]], dtype=np.int64),
            "entity_mask": np.ones((1, 4), dtype=np.bool_),
            "pair_indices": np.array([[[0, 1], [2, 3]]], dtype=np.int64),
            "pair_mask": np.ones((1, 2), dtype=np.bool_),
            "word_states": np.ones((1, 5, 2), dtype=np.float32),
            "word_mask": np.ones((1, 5), dtype=np.bool_),
            "entity_prompt_states": np.ones((1, 3, 2), dtype=np.float32),
            "entity_prompt_mask": np.ones((1, 3), dtype=np.bool_),
        }

    def test_complete_anchor_and_declared_legacy_inventory_validate(self):
        self.relex._validate(self.manifest, self.arrays)
        legacy = {**self.manifest, "format": self.relex.LEGACY_FORMAT}
        legacy_arrays = {k: self.arrays[k] for k in self.relex._BASE_ARRAYS}
        self.relex._validate(legacy, legacy_arrays)
        with self.assertRaises(ValueError):
            self.relex._validate(self.manifest, legacy_arrays)
        with self.assertRaises(ValueError):
            self.relex._validate(legacy, self.arrays)

    def test_every_word_locator_is_validated_including_non_candidates(self):
        # Word 2 is deliberately absent from every admitted entity endpoint.
        for start, end in ((-1, 17), (11, 11), (9, 17), (17, 18), (33, 35)):
            with self.subTest(start=start, end=end):
                manifest = copy.deepcopy(self.manifest)
                manifest["word_starts"][2], manifest["word_ends"][2] = start, end
                with self.assertRaises(ValueError):
                    self.relex._validate(manifest, self.arrays)

    def test_source_ranges_and_hashes_cannot_corrupt_anchor_provenance(self):
        cases = (("char_start", 16), ("char_end", 19),
                 ("source_sha256", "g" * 64), ("source_id", ""))
        for key, value in cases:
            with self.subTest(field=key, value=value):
                manifest = copy.deepcopy(self.manifest)
                manifest["sources"][1][key] = value
                with self.assertRaises(ValueError):
                    self.relex._validate(manifest, self.arrays)

    def test_missing_word_masks_and_invalid_array_ranks_fail_closed(self):
        for name in ("word_mask", "entity_prompt_mask"):
            with self.subTest(mask=name):
                arrays = {k: v.copy() for k, v in self.arrays.items()}
                arrays[name][0, 0] = False
                with self.assertRaises(ValueError):
                    self.relex._validate(self.manifest, arrays)
        for name in ("entity_spans", "pair_indices"):
            with self.subTest(rank=name):
                arrays = {**self.arrays, name: np.array(0, dtype=np.int64)}
                with self.assertRaises(ValueError):
                    self.relex._validate(self.manifest, arrays)


if __name__ == "__main__":
    unittest.main()
