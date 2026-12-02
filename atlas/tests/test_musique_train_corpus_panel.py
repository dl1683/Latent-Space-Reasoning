import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from atlas.benchmarks.joint_multihop_router_core import run_on_inputs
from atlas.benchmarks.source_pointer_store import SourcePointerStore
from atlas.benchmarks.musique_train_corpus_panel import (
    ROUTING_ARMS,
    SHUFFLE_ARMS,
    _ArmLedgerBank,
    _PanelSourceAuditor,
    _full_qrel_metrics,
)


class MuSiQueTrainCorpusPanelTests(unittest.TestCase):
    def test_missing_corpus_supports_count_as_misses_in_full_qrel_metrics(self):
        verified = {"covered": ["support-present"], "missing": ["support-present"]}
        metrics, arrays = _full_qrel_metrics(
            verified,
            query_ids=["covered", "missing"],
            support_hashes={
                "covered": {"support-present"},
                "missing": {"support-absent"},
            },
            zero_overlap_hashes={
                "covered": {"support-present"},
                "missing": {"support-absent"},
            },
            corpus_row_by_id={"support-present": 0},
        )
        self.assertEqual(metrics["support_recall_micro_at_10"], 0.5)
        self.assertEqual(metrics["support_present_gold_occurrences"], 1)
        self.assertEqual(metrics["support_present_hits_at_10"], 1)
        self.assertEqual(metrics["support_present_recall_micro_at_10"], 1.0)
        self.assertEqual(metrics["support_present_recall_macro_at_10"], 1.0)
        self.assertEqual(metrics["complete_support_queries_at_10"], 1)
        self.assertEqual(metrics["queries_with_all_gold_supports_in_corpus"], 1)
        self.assertEqual(metrics["complete_support_rate_among_fully_covered_at_10"], 1.0)
        self.assertEqual(arrays["support_recall_macro"], [1.0, 0.0])
        self.assertEqual(arrays["support_present_recall_macro"], [1.0])
        self.assertEqual(arrays["support_present_hits_by_query"], [1, 0])
        self.assertEqual(arrays["support_present_totals_by_query"], [1, 0])

    def test_runner_audits_every_arm_from_disk_and_accepts_empty_in_corpus_gold(self):
        rng = np.random.default_rng(73)
        vectors = rng.normal(size=(1024, 16)).astype(np.float32)
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        texts = [f"Title {row}\nshared topic bridge token{row}" for row in range(1024)]
        document_ids = [hashlib.sha256(text.encode("utf-8")).hexdigest() for text in texts]
        query_ids = ["q1", "q2"]
        query_vectors = rng.normal(size=(2, 16)).astype(np.float32)
        query_vectors /= np.linalg.norm(query_vectors, axis=1, keepdims=True)
        inputs = {
            "dataset_id": "fixture",
            "dataset_revision": "fixture-v1",
            "dataset_license": "test",
            "source_hashes": {"fixture": "0" * 64},
            "qrels_sha256": "0" * 64,
            "document_ids": document_ids,
            "document_texts": texts,
            "document_hashes": document_ids,
            "document_vectors": vectors,
            "query_ids": query_ids,
            "query_texts": ["shared topic", "unmatched question"],
            "query_vectors": query_vectors,
            "supports": {"q1": {0, 1}, "q2": set()},
            "zero_overlap_supports": {"q1": {0}, "q2": set()},
            "embedding_manifest": {
                "model_id": "fixture-model",
                "model_revision": "fixture-rev",
                "query_instruction": "fixture instruction",
            },
            "embedding_sha256": "1" * 64,
            "qrel_rows": 2,
            "task_scope": "unit test",
        }
        with tempfile.TemporaryDirectory() as temporary:
            store = SourcePointerStore.freeze(
                Path(temporary),
                document_ids=document_ids,
                document_texts=texts,
                dataset_id="fixture",
                dataset_revision="fixture-v1",
                source_file_name="fixture.jsonl",
                source_file_sha256="0" * 64,
                source_file_bytes=1,
                corpus_selection="all fixture documents before query panel selection",
            )
            source_paths = store.freeze_arm_sources((*ROUTING_ARMS, *SHUFFLE_ARMS))
            bank = _ArmLedgerBank(
                store,
                query_ids=query_ids,
                arm_source_paths=source_paths,
            )

            auditor = _PanelSourceAuditor(
                store,
                query_ids=query_ids,
                document_ids=document_ids,
                support_hashes={"q1": {document_ids[0], document_ids[1]}, "q2": set()},
                zero_overlap_hashes={"q1": {document_ids[0]}, "q2": set()},
                corpus_row_by_id={document_id: row for row, document_id in enumerate(document_ids)},
                coverage={"gold_support_occurrences_present_in_train_corpus": 2},
                query_panel_manifest={"schema": "fixture-panel-v1", "query_count": 2},
                query_panel_manifest_sha256="2" * 64,
                ledger_bank=bank,
            )

            result = run_on_inputs(
                inputs,
                seed=19,
                source_pointer_auditor=auditor,
                feedback_opener=bank.open_feedback,
            )
            json.dumps(result, sort_keys=True)
        opens = result["source_open_audit"]["open_ledger_accounting_by_arm"]
        self.assertEqual(len(opens), 15)
        self.assertTrue(all(row["final_pointer_attempts"] == 20 for row in opens.values()))
        self.assertTrue(all(row["ledger_count"] == 2 for row in opens.values()))
        iterative = opens["iterative_dense_bm25_prf"]
        self.assertEqual(iterative["feedback_pointer_attempts"], 10)
        self.assertEqual(iterative["attempted_open_calls_including_budget_denials"], 30)
        self.assertTrue(all(
            row["attempted_open_calls_including_budget_denials"] == 20
            for name, row in opens.items()
            if name != "iterative_dense_bm25_prf"
        ))
        self.assertEqual(result["arms"]["dense_centered"]["queries_with_in_corpus_support"], 1)
        self.assertEqual(
            result["source_open_audit"]["full_dev_qrel_metrics_by_arm"]["centroid_true_graph"][
                "support_present_gold_occurrences"
            ],
            2,
        )


if __name__ == "__main__":
    unittest.main()
