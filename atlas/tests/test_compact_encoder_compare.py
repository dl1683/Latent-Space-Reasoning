from __future__ import annotations

import hashlib
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from atlas.benchmarks.compact_encoder_compare import (
    _build_paired,
    _file_identity,
    _group_rows,
    _model_hub_manifest_digest,
    _make_panel,
    _metric_row,
    _new_output_dir,
    _npy_memmap_from_open_handle,
    _paired_metric,
    _hash_hub_manifest_file,
    _rank,
    _snapshot_inventory,
    _source_provenance,
    _summary,
    _update_vector_diagnostics,
    MODEL_HUB_FILE_MANIFESTS,
    MODEL_PROFILES,
    MODEL_REQUIRED_HUB_FILES,
    SCHEMA,
)


class CompactEncoderCompareTests(unittest.TestCase):
    def test_update_gate_separates_batch_shape_drift_from_edit_signal(self) -> None:
        batch_vector = np.asarray([1.0, 0.0], dtype=np.float32)
        unchanged_singleton = np.asarray([0.0, 1.0], dtype=np.float32)
        repeated_singleton = unchanged_singleton.copy()
        diagnostics = _update_vector_diagnostics(
            batch_vector, unchanged_singleton, repeated_singleton, unchanged_singleton.copy(),
            updated_input_truncated=False,
        )
        self.assertGreater(diagnostics["batch_to_singleton_l2_delta"], 0.0)
        self.assertEqual(diagnostics["repeat_singleton_l2_delta"], 0.0)
        self.assertEqual(diagnostics["edited_vs_unchanged_singleton_l2_delta"], 0.0)
        self.assertFalse(diagnostics["post_update_quality_interpretable"])

        edited_singleton = np.asarray([0.6, 0.8], dtype=np.float32)
        edited = _update_vector_diagnostics(
            batch_vector, unchanged_singleton, repeated_singleton, edited_singleton,
            updated_input_truncated=False,
        )
        self.assertTrue(edited["edit_delta_exceeds_observed_repeat_drift"])
        self.assertTrue(edited["post_update_quality_interpretable"])

        unchanged_persisted = _update_vector_diagnostics(
            unchanged_singleton, batch_vector, batch_vector, unchanged_singleton.copy(),
            updated_input_truncated=False,
        )
        self.assertFalse(unchanged_persisted["persisted_row_changed_vs_batched_vector"])
        self.assertFalse(unchanged_persisted["post_update_quality_interpretable"])

        equal_repeat_drift = _update_vector_diagnostics(
            np.asarray([0.0, 0.0], dtype=np.float32),
            np.asarray([0.0, 0.0], dtype=np.float32),
            np.asarray([0.1, 0.0], dtype=np.float32),
            np.asarray([0.1, 0.0], dtype=np.float32),
            updated_input_truncated=False,
        )
        self.assertEqual(equal_repeat_drift["edited_vs_unchanged_singleton_l2_delta"],
                         equal_repeat_drift["repeat_singleton_l2_delta"])
        self.assertFalse(equal_repeat_drift["edit_delta_exceeds_observed_repeat_drift"])
        self.assertFalse(equal_repeat_drift["post_update_quality_interpretable"])

        truncated_edit = _update_vector_diagnostics(
            np.asarray([0.0, 0.0], dtype=np.float32),
            np.asarray([0.0, 0.0], dtype=np.float32),
            np.asarray([0.0, 0.0], dtype=np.float32),
            np.asarray([1.0, 0.0], dtype=np.float32),
            updated_input_truncated=True,
        )
        self.assertTrue(truncated_edit["persisted_row_changed_vs_batched_vector"])
        self.assertFalse(truncated_edit["post_update_quality_interpretable"])

    def test_rank_breaks_score_ties_by_opaque_document_id(self) -> None:
        doc_ids = ["z", "a", "m"]
        vectors = np.asarray([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        ids, scores = _rank(doc_ids, vectors, np.asarray([1.0, 0.0], dtype=np.float32), 2)
        self.assertEqual(ids, ["a", "z"])
        np.testing.assert_array_equal(scores, [1.0, 1.0, 0.0])

    def test_support_metrics_include_missing_or_changed_gold_as_misses(self) -> None:
        row = _metric_row({"case_id": "c", "query": "q", "gold": {"a", "b"}}, ["a", "b"], {"b"})
        self.assertTrue(row["labeled_source_recall_at8"])
        self.assertEqual(row["support_recall_at8"], 0.5)
        self.assertFalse(row["full_support_at8"])
        one = _metric_row({"case_id": "d", "query": "q", "gold": {"a"}}, ["a"], set())
        self.assertTrue(one["full_support_at8"])

    def test_grouping_keeps_relation_and_query_id_support_results_separate(self) -> None:
        query_id_hash = hashlib.sha256(b"original query id").hexdigest()
        cases = [
            {"case_id": "r1", "query_id_sha256": query_id_hash, "query": "same query", "gold": {"a"}},
            {"case_id": "r2", "query_id_sha256": query_id_hash, "query": "same query", "gold": {"b"}},
        ]
        group = {"group_id": "qid:" + query_id_hash, "query_id_sha256": query_id_hash,
                 "query": "same query", "gold": {"a", "b"},
                 "positive_sources_all_train": 2, "positive_sources_in_pool": 2}
        panel = _make_panel("cosqa_code", {"a": b"a", "b": b"b"}, cases, set(), [group], metadata={})
        query_id_rows, text_rows = _group_rows(panel, {"r1": ["a"], "r2": ["a"]})
        self.assertEqual(len(query_id_rows), 1)
        self.assertEqual(query_id_rows[0]["support_recall_at8"], 0.5)
        self.assertEqual(query_id_rows[0]["query_group_id"], "qid:" + query_id_hash)
        self.assertFalse(query_id_rows[0]["full_support_at8"])
        self.assertEqual(text_rows[0]["member_query_id_groups"], 1)
        self.assertEqual(panel["exact_normalized_query_group_count"], 1)
        self.assertEqual(panel["cases_in_repeated_exact_query_groups"], 2)
        self.assertEqual(_summary(text_rows)["mean_support_recall_at8"], 0.5)

    def test_panel_digest_is_order_independent_but_content_sensitive(self) -> None:
        case = {"case_id": "case", "query": "q", "gold": {"a"}}
        group = {"group_id": "text:q", "query": "q", "gold": {"a"},
                 "positive_sources_all_train": 1, "positive_sources_in_pool": 1}
        first = _make_panel("p", {"b": b"b", "a": b"a"}, [case], set(), [group], metadata={})
        same = _make_panel("p", {"a": b"a", "b": b"b"}, [case], set(), [group], metadata={})
        changed = _make_panel("p", {"a": b"changed", "b": b"b"}, [case], set(), [group], metadata={})
        self.assertEqual(first["input_digest"], same["input_digest"])
        self.assertNotEqual(first["input_digest"], changed["input_digest"])

    def test_paired_metric_and_input_mismatch_fail_closed(self) -> None:
        paired = _paired_metric([{"case_id": "x", "support_recall_at8": 1.0}],
                                [{"case_id": "x", "support_recall_at8": 0.0}],
                                "support_recall_at8", "case_id")
        self.assertEqual(paired["qwen_win_tie_loss"], {"win": 1, "tie": 0, "loss": 0})
        with self.assertRaises(ValueError):
            _paired_metric([], [], "support_recall_at8", "case_id")
        with self.assertRaises(ValueError):
            _paired_metric([{"case_id": "x", "support_recall_at8": 1.0},
                            {"case_id": "x", "support_recall_at8": 0.0}],
                           [{"case_id": "x", "support_recall_at8": 1.0}],
                           "support_recall_at8", "case_id")
        with self.assertRaises(ValueError):
            _build_paired({"bge": {"panels": {"p": {"input_digest": "left"}}},
                           "qwen": {"panels": {"p": {"input_digest": "right"}}}}, "same-source")
        def model_row(score: float, model: str, *, eligible: bool = False) -> dict:
            profile = dict(MODEL_PROFILES[model])
            profile.update({"max_length_tokens": 256, "device": "cpu", "precision": "torch.float32"})
            profile["encoder_model_id"] = (
                f"hf:test:compact-encoder-compare:{model}@{MODEL_PROFILES[model]['revision']}:content-hash"
            )
            panels = {}
            updates = {}
            for panel_name, document_count, case_count in (("cosqa_code", 512, 160), ("wiki_2hop", 800, 80)):
                relation = [{"case_id": f"{panel_name}-case-{i}", "labeled_source_recall_at8": score,
                             "support_recall_at8": score, "full_support_at8": bool(score)}
                            for i in range(case_count)]
                post = [dict(row) for row in relation[:8]]
                group_count = 80 if panel_name == "wiki_2hop" else 1
                grouped = [{"group_id": f"{panel_name}-group-{i}", "labeled_source_recall_at8": score,
                            "support_recall_at8": score, "full_support_at8": bool(score)}
                           for i in range(group_count)]
                panels[panel_name] = {
                    "input_digest": "a" * 64, "documents": document_count,
                    "relation_case_count": case_count, "query_group_count": group_count,
                    "exact_normalized_query_group_count": group_count,
                    "exact_normalized_text_group_count": group_count,
                    "relation_case_metrics": relation, "query_id_group_metrics": grouped,
                    "exact_normalized_text_group_metrics": grouped, "post_update_case_metrics": post,
                }
                updates[panel_name] = {
                    "source_key": "source-" + panel_name,
                    "updated_source_bytes_sha256": "b" * 64,
                    "updated_input_truncated": False,
                    "unchanged_singleton_control_count": 2,
                    "batch_to_singleton_l2_delta": 0.25 if eligible else 0.0,
                    "repeat_singleton_l2_delta": 0.0,
                    "edited_vs_unchanged_singleton_l2_delta": 1.0 if eligible else 0.0,
                    "edit_embedding_changed_vs_unchanged_singleton": eligible,
                    "edit_delta_exceeds_observed_repeat_drift": eligible,
                    "persisted_row_l2_delta_from_batched_vector": 1.0 if eligible else 0.0,
                    "persisted_row_changed_vs_batched_vector": eligible,
                    "post_update_quality_interpretable": eligible,
                    "unchanged_singleton_control_encode_seconds": 0.1,
                    "unchanged_singleton_control_guard_pacing_seconds": 0.0,
                    "unchanged_singleton_control_concatenate_seconds": 0.0,
                    "unchanged_singleton_control_total_seconds_excluded_from_edit_timer": 0.1,
                    "update_vector_diagnostic_seconds_excluded_from_edit_timer": 0.0,
                    "total_seconds": 0.2,
                    "edit_plus_singleton_controls_and_vector_diagnostics_seconds": 0.3,
                }
            return {
                "schema": SCHEMA, "status": "complete", "model": model, "model_profile": profile,
                "model_artifact": {"repository": MODEL_PROFILES[model]["repo"],
                                   "revision": MODEL_PROFILES[model]["revision"],
                                   "hub_manifest_sha256": _model_hub_manifest_digest(model),
                                   "inventory_sha256": "c" * 64},
                "source_provenance": {"source_bundle_sha256": "same-source"},
                "environment": {"python": "3.13.14", "platform": "TestOS", "device_name": "TestCPU",
                                "batch_size": 16, "query_batch_size": 1,
                                "query_cache": False, "one_query_warmup_per_panel": True},
                "aggregate_costs": {"synthetic_single_document_edit_per_panel": updates},
                "panels": panels,
            }
        same = _build_paired({"bge": model_row(0.0, "bge"), "qwen": model_row(1.0, "qwen")}, "same-source")
        self.assertTrue(same["input_digests_match"])
        self.assertEqual(same["comparisons"]["cosqa_code"]["relation_case_metrics"][0]["qwen_win_tie_loss"],
                         {"win": 160, "tie": 0, "loss": 0})
        cost_only = same["comparisons"]["cosqa_code"]["post_update_case_metrics"]
        self.assertEqual(cost_only["interpretation"], "cost_only")
        self.assertIsNone(cost_only["metrics"])
        quality = _build_paired({"bge": model_row(0.0, "bge", eligible=True),
                                 "qwen": model_row(1.0, "qwen", eligible=True)}, "same-source")
        self.assertEqual(quality["comparisons"]["cosqa_code"]["post_update_case_metrics"]["interpretation"],
                         "paired_quality_diagnostic")
        inconsistent_update = {"bge": model_row(0.0, "bge"), "qwen": model_row(1.0, "qwen")}
        inconsistent_update["bge"]["aggregate_costs"]["synthetic_single_document_edit_per_panel"][
            "cosqa_code"]["post_update_quality_interpretable"] = True
        with self.assertRaisesRegex(ValueError, "inconsistent update quality eligibility"):
            _build_paired(inconsistent_update, "same-source")
        contradictory_delta = {"bge": model_row(0.0, "bge", eligible=True),
                               "qwen": model_row(1.0, "qwen", eligible=True)}
        contradictory_delta["bge"]["aggregate_costs"]["synthetic_single_document_edit_per_panel"][
            "cosqa_code"]["persisted_row_l2_delta_from_batched_vector"] = 0.0
        with self.assertRaisesRegex(ValueError, "inconsistent update change flags/deltas"):
            _build_paired(contradictory_delta, "same-source")
        digest_mismatch = {"bge": model_row(0.0, "bge"), "qwen": model_row(1.0, "qwen")}
        digest_mismatch["qwen"]["panels"]["cosqa_code"]["input_digest"] = "d" * 64
        with self.assertRaisesRegex(ValueError, "input digests differ"):
            _build_paired(digest_mismatch, "same-source")
        wrong_post_cases = {"bge": model_row(0.0, "bge"), "qwen": model_row(1.0, "qwen")}
        wrong_post_cases["qwen"]["panels"]["cosqa_code"]["post_update_case_metrics"][0]["case_id"] = "wrong"
        with self.assertRaisesRegex(ValueError, "first eight paired panel cases"):
            _build_paired(wrong_post_cases, "same-source")
        wrong_2wiki_groups = {"bge": model_row(0.0, "bge"), "qwen": model_row(1.0, "qwen")}
        wiki_panel = wrong_2wiki_groups["qwen"]["panels"]["wiki_2hop"]
        wiki_panel["query_group_count"] = 79
        wiki_panel["query_id_group_metrics"] = wiki_panel["query_id_group_metrics"][:-1]
        wiki_panel["exact_normalized_text_group_count"] = 79
        wiki_panel["exact_normalized_text_group_metrics"] = wiki_panel["exact_normalized_text_group_metrics"][:-1]
        with self.assertRaisesRegex(ValueError, "all 80 eligible unique query groups"):
            _build_paired(wrong_2wiki_groups, "same-source")
        wrong_runtime = {"bge": model_row(0.0, "bge"), "qwen": model_row(1.0, "qwen")}
        wrong_runtime["qwen"]["model_profile"].update({"device": "cuda:0", "precision": "torch.bfloat16"})
        wrong_runtime["qwen"]["environment"]["device_name"] = "TestGPU"
        with self.assertRaisesRegex(ValueError, "matched device/precision"):
            _build_paired(wrong_runtime, "same-source")
        incomplete = {"bge": model_row(0.0, "bge"), "qwen": model_row(1.0, "qwen")}
        incomplete["qwen"]["aggregate_costs"]["synthetic_single_document_edit_per_panel"] = {}
        with self.assertRaises(ValueError):
            _build_paired(incomplete, "same-source")
        mislabeled = {"bge": model_row(0.0, "bge"), "qwen": model_row(1.0, "qwen")}
        mislabeled["qwen"]["model"] = "bge"
        with self.assertRaises(ValueError):
            _build_paired(mislabeled, "same-source")

    def test_source_provenance_pins_transitive_chunk_helper(self) -> None:
        provenance = _source_provenance()
        self.assertIn("atlas/chunk.py", provenance["source_files_sha256"])
        self.assertEqual(provenance["runner_sha256"],
                         provenance["source_files_sha256"]["atlas/benchmarks/compact_encoder_compare.py"])

    def test_snapshot_inventory_requires_exact_hf_snapshot_path(self) -> None:
        profile = MODEL_PROFILES["bge"]
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            snapshot = root / profile["cache_dir"] / "snapshots" / profile["revision"]
            snapshot.mkdir(parents=True)
            config = b"{}"
            (snapshot / "config.json").write_bytes(config)
            blob_sha1 = hashlib.sha1(b"blob 2\0" + config).hexdigest()
            with patch.dict(MODEL_HUB_FILE_MANIFESTS, {"bge": {"config.json": (2, "git: " + blob_sha1)}}), \
                    patch.dict(MODEL_REQUIRED_HUB_FILES, {"bge": {"config.json"}}):
                inventory = _snapshot_inventory(snapshot, "bge")
                self.assertEqual(inventory["revision"], profile["revision"])
                self.assertEqual(inventory["snapshot_logical_file_bytes"], 2)
                self.assertEqual(inventory["file_count"], 1)
                (snapshot / "unknown.txt").write_text("extra", encoding="utf-8")
                with self.assertRaises(ValueError):
                    _snapshot_inventory(snapshot, "bge")
            with self.assertRaises(ValueError):
                _snapshot_inventory(root / profile["cache_dir"] / profile["revision"], "bge")

    def test_snapshot_manifest_uses_git_blob_and_lfs_content_hashes(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "manifest-file"
            content = b"pinned bytes"
            path.write_bytes(content)
            git_oid = hashlib.sha1(b"blob " + str(len(content)).encode() + b"\0" + content).hexdigest()
            actual_sha256, actual_oid = _hash_hub_manifest_file(path, len(content), "git: " + git_oid)
            self.assertEqual(actual_oid, git_oid)
            self.assertEqual(actual_sha256, hashlib.sha256(content).hexdigest())
            lfs_oid = hashlib.sha256(content).hexdigest()
            _, actual_lfs_oid = _hash_hub_manifest_file(path, len(content), "lfs: " + lfs_oid)
            self.assertEqual(actual_lfs_oid, lfs_oid)
            with self.assertRaises(ValueError):
                _hash_hub_manifest_file(path, len(content), "lfs: " + "0" * 64)

    def test_npy_row_update_maps_the_verified_open_file_handle(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "vectors.npy"
            np.save(path, np.zeros((2, 3), dtype=np.float32), allow_pickle=False)
            with path.open("r+b") as handle:
                expected_identity = _file_identity(handle)
                mapped = _npy_memmap_from_open_handle(handle)
                mapped[1] = [1.0, 2.0, 3.0]
                mapped.flush()
                mapped._mmap.close()
                del mapped
                handle.flush()
                os.fsync(handle.fileno())
                self.assertEqual(_file_identity(handle), expected_identity)
            np.testing.assert_array_equal(np.load(path), [[0, 0, 0], [1, 2, 3]])

    def test_output_guard_never_overwrites(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "fresh"
            _new_output_dir(path)
            with self.assertRaises(ValueError):
                _new_output_dir(path)
            from atlas.benchmarks._output_guard import TRACKED_RESULTS_DIR
            with self.assertRaises(ValueError):
                _new_output_dir(TRACKED_RESULTS_DIR / "should-never-be-created")

    def test_summary_uses_case_and_support_denominators(self) -> None:
        summary = _summary([
            {"labeled_source_recall_at8": True, "support_recall_at8": 0.5, "full_support_at8": False},
            {"labeled_source_recall_at8": False, "support_recall_at8": 0.0, "full_support_at8": False},
        ])
        self.assertEqual(summary["count"], 2)
        self.assertEqual(summary["labeled_source_recall_at8"], 0.5)
        self.assertEqual(summary["mean_support_recall_at8"], 0.25)
        self.assertEqual(summary["full_support_at8"], 0.0)


if __name__ == "__main__":
    unittest.main()
