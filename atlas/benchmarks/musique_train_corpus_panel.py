"""Evaluate the full MuSiQue dev query panel against a frozen train-only corpus.

The corpus manifest is written from the complete train split before the dev
queries or their qrels are loaded. Dev candidate paragraphs are never added to
the search corpus. Returned top-10 pointers are reopened from the frozen JSONL
file and their record and text hashes are checked before any score is reported.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np

from atlas.benchmarks.embed_musique import (
    DATASET_ID,
    DATASET_LICENSE,
    DATASET_SOURCE,
    MODEL_ID,
    MODEL_REVISION,
    QUERY_INSTRUCTION,
    _sha256_file,
)
from atlas.benchmarks.embed_musique_train_corpus import _prepare_train_corpus
from atlas.benchmarks.musique_gate1_pilot import (
    EXPECTED_QUESTIONS,
    _load_stopwords,
    _record_documents_and_supports,
    _zero_overlap_supports,
)
from atlas.benchmarks.joint_multihop_router_core import _normalize_rows, run_on_inputs
from atlas.benchmarks.source_pointer_store import SourcePointerStore
from atlas.benchmarks.verified_opens import OpenLedger


TOP_K = 10
BOOTSTRAP_REPLICATES = 20_000
BOOTSTRAP_SEED = 20261202
ROUTING_ARMS = (
    "dense_centered",
    "bm25",
    "dense_bm25_rrf",
    "iterative_dense_bm25_prf",
    "centroid_route",
    "centroid_seed_top10",
    "centroid_true_graph",
)
SHUFFLE_ARMS = tuple(f"degree_matched_shuffle_{index}" for index in range(1, 9))


def _bootstrap_paired_delta(
    left: Sequence[float], right: Sequence[float], *, seed: int
) -> dict[str, Any]:
    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    if a.shape != b.shape or not a.size:
        return {"available": False, "reason": "no_aligned_queries"}
    delta = a - b
    rng = np.random.default_rng(seed)
    samples = np.empty(BOOTSTRAP_REPLICATES, dtype=np.float64)
    for start in range(0, BOOTSTRAP_REPLICATES, 512):
        stop = min(start + 512, BOOTSTRAP_REPLICATES)
        rows = rng.integers(0, len(delta), size=(stop - start, len(delta)))
        samples[start:stop] = delta[rows].mean(axis=1)
    low, high = np.quantile(samples, [0.025, 0.975])
    return {
        "available": True,
        "mean_macro_delta": float(delta.mean()),
        "paired_query_bootstrap_95pct_low": float(low),
        "paired_query_bootstrap_95pct_high": float(high),
        "queries": int(len(delta)),
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
    }


def _bootstrap_paired_micro_delta(
    left_hits: Sequence[float],
    right_hits: Sequence[float],
    support_totals: Sequence[float],
    *,
    seed: int,
) -> dict[str, Any]:
    left = np.asarray(left_hits, dtype=np.float64)
    right = np.asarray(right_hits, dtype=np.float64)
    totals = np.asarray(support_totals, dtype=np.float64)
    if left.shape != right.shape or left.shape != totals.shape or not left.size or totals.sum() <= 0:
        return {"available": False, "reason": "no_aligned_supports"}
    rng = np.random.default_rng(seed)
    samples = np.empty(BOOTSTRAP_REPLICATES, dtype=np.float64)
    for start in range(0, BOOTSTRAP_REPLICATES, 512):
        stop = min(start + 512, BOOTSTRAP_REPLICATES)
        rows = rng.integers(0, len(left), size=(stop - start, len(left)))
        denominators = totals[rows].sum(axis=1)
        while np.any(denominators <= 0):
            invalid = np.flatnonzero(denominators <= 0)
            rows[invalid] = rng.integers(0, len(left), size=(len(invalid), len(left)))
            denominators[invalid] = totals[rows[invalid]].sum(axis=1)
        samples[start:stop] = (left[rows].sum(axis=1) - right[rows].sum(axis=1)) / denominators
    low, high = np.quantile(samples, [0.025, 0.975])
    left_rate = float(left.sum() / totals.sum())
    right_rate = float(right.sum() / totals.sum())
    return {
        "available": True,
        "left_micro_recall": left_rate,
        "right_micro_recall": right_rate,
        "mean_micro_delta": left_rate - right_rate,
        "paired_query_bootstrap_95pct_low": float(low),
        "paired_query_bootstrap_95pct_high": float(high),
        "queries": int(len(left)),
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
    }


def _load_train_vectors(
    cache_path: Path,
    *,
    expected_ids: list[str],
    expected_source_sha256: str,
) -> tuple[np.ndarray, dict[str, Any]]:
    with np.load(cache_path, allow_pickle=False) as cache:
        cache_ids = [str(value) for value in cache["document_ids"].tolist()]
        vectors = np.asarray(cache["document_vectors"], dtype=np.float32)
        manifest = json.loads(str(cache["manifest_json"].item()))
    if manifest.get("schema") != "musique-train-corpus-qwen-cache-v1":
        raise ValueError("train corpus embedding cache schema is unknown")
    if manifest.get("input_file_sha256") != expected_source_sha256:
        raise ValueError("train corpus embedding cache uses a different source file")
    if manifest.get("model_id") != MODEL_ID or manifest.get("model_revision") != MODEL_REVISION:
        raise ValueError("train corpus embedding cache model pin changed")
    if manifest.get("query_instruction") != QUERY_INSTRUCTION:
        raise ValueError("train corpus embedding cache instruction changed")
    if cache_ids != expected_ids or vectors.shape != (len(expected_ids), 1024):
        raise ValueError("train corpus embedding cache order or shape changed")
    return _normalize_rows(vectors), manifest


def _load_dev_query_vectors(
    cache_path: Path,
    *,
    expected_query_ids: list[str],
    expected_source_sha256: str,
) -> tuple[np.ndarray, dict[str, Any]]:
    with np.load(cache_path, allow_pickle=False) as cache:
        cache_ids = [str(value) for value in cache["query_ids"].tolist()]
        vectors = np.asarray(cache["query_vectors"], dtype=np.float32)
        manifest = json.loads(str(cache["manifest_json"].item()))
    if manifest.get("schema") != "musique-qwen-embedding-cache-v1":
        raise ValueError("dev query embedding cache schema is unknown")
    if manifest.get("input_file_sha256") != expected_source_sha256:
        raise ValueError("dev query embedding cache uses a different query source")
    if manifest.get("model_id") != MODEL_ID or manifest.get("model_revision") != MODEL_REVISION:
        raise ValueError("dev query embedding cache model pin changed")
    if manifest.get("query_instruction") != QUERY_INSTRUCTION:
        raise ValueError("dev query embedding cache instruction changed")
    if cache_ids != expected_query_ids or vectors.shape != (len(expected_query_ids), 1024):
        raise ValueError("dev query embedding cache order or shape changed")
    return _normalize_rows(vectors), manifest


def _freeze_query_panel(
    directory: Path,
    *,
    query_ids: Sequence[str],
    dev_source_name: str,
    dev_source_sha256: str,
    source_manifest_sha256: str,
) -> tuple[dict[str, Any], str]:
    panel = {
        "schema": "atlas-late-query-panel-v1",
        "dataset_id": DATASET_ID,
        "dataset_split": "dev",
        "query_source_file": dev_source_name,
        "query_source_sha256": dev_source_sha256,
        "source_manifest_sha256": source_manifest_sha256,
        "selection": "all official MuSiQue-Ans v1.0 dev questions in source-file order",
        "selection_uses_retrieval_outcomes": False,
        "query_count": len(query_ids),
        "query_ids_sha256": hashlib.sha256("\n".join(query_ids).encode("utf-8")).hexdigest(),
    }
    payload = json.dumps(panel, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8") + b"\n"
    path = directory / "query_panel_manifest.json"
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as target:
        target.write(payload)
        target.flush()
    temporary.replace(path)
    return panel, hashlib.sha256(payload).hexdigest()


def _full_qrel_metrics(
    verified_source_ids: Mapping[str, Sequence[str]],
    *,
    query_ids: Sequence[str],
    support_hashes: Mapping[str, set[str]],
    zero_overlap_hashes: Mapping[str, set[str]],
    corpus_row_by_id: Mapping[str, int],
) -> tuple[dict[str, Any], dict[str, list[float]]]:
    macro_recall: list[float] = []
    complete: list[float] = []
    zero_macro: list[float] = []
    support_hits_by_query: list[int] = []
    zero_hits_by_query: list[int] = []
    zero_total_by_query: list[int] = []
    support_present_macro: list[float] = []
    support_present_hits_by_query: list[int] = []
    support_present_totals_by_query: list[int] = []
    all_hits = all_supports = 0
    support_present_hits = support_present_total = 0
    zero_hits = zero_total = 0
    covered_queries = 0
    fully_covered_queries = 0
    complete_fully_covered = 0
    for query_id in query_ids:
        gold = support_hashes[query_id]
        chosen = set(verified_source_ids[query_id])
        hits = len(chosen & gold)
        all_hits += hits
        all_supports += len(gold)
        support_hits_by_query.append(hits)
        if gold:
            macro_recall.append(hits / len(gold))
            complete.append(float(gold.issubset(chosen)))

        in_corpus = sum(document_id in corpus_row_by_id for document_id in gold)
        present_gold = {document_id for document_id in gold if document_id in corpus_row_by_id}
        present_hits = len(chosen & present_gold)
        support_present_hits += present_hits
        support_present_total += len(present_gold)
        support_present_hits_by_query.append(present_hits)
        support_present_totals_by_query.append(len(present_gold))
        if present_gold:
            support_present_macro.append(present_hits / len(present_gold))
        if in_corpus:
            covered_queries += 1
        if gold and in_corpus == len(gold):
            fully_covered_queries += 1
            complete_fully_covered += int(gold.issubset(chosen))

        zero_gold = zero_overlap_hashes[query_id]
        zero_query_hits = len(chosen & zero_gold)
        zero_hits += zero_query_hits
        zero_total += len(zero_gold)
        zero_hits_by_query.append(zero_query_hits)
        zero_total_by_query.append(len(zero_gold))
        if zero_gold:
            zero_macro.append(zero_query_hits / len(zero_gold))

    return {
        "queries": len(query_ids),
        "queries_with_annotated_support": len(macro_recall),
        "query_source_open_budget": TOP_K,
        "gold_support_occurrences": all_supports,
        "support_hits_at_10": all_hits,
        "support_recall_macro_at_10": float(np.mean(macro_recall)),
        "support_recall_micro_at_10": all_hits / all_supports if all_supports else None,
        "support_present_gold_occurrences": support_present_total,
        "support_present_hits_at_10": support_present_hits,
        "support_present_recall_macro_at_10": (
            float(np.mean(support_present_macro)) if support_present_macro else None
        ),
        "support_present_recall_micro_at_10": (
            support_present_hits / support_present_total if support_present_total else None
        ),
        "complete_support_queries_at_10": int(sum(complete)),
        "complete_support_rate_at_10": float(np.mean(complete)) if complete else None,
        "queries_with_any_gold_support_in_corpus": covered_queries,
        "queries_with_all_gold_supports_in_corpus": fully_covered_queries,
        "complete_support_queries_among_fully_covered_at_10": complete_fully_covered,
        "complete_support_rate_among_fully_covered_at_10": (
            complete_fully_covered / fully_covered_queries if fully_covered_queries else None
        ),
        "zero_overlap_support_occurrences": zero_total,
        "zero_overlap_support_hits_at_10": zero_hits,
        "zero_overlap_support_recall_at_10": zero_hits / zero_total if zero_total else None,
        "zero_overlap_support_recall_macro_at_10": float(np.mean(zero_macro)) if zero_macro else None,
    }, {
        "support_recall_macro": macro_recall,
        "complete_support": complete,
        "support_present_recall_macro": support_present_macro,
        "support_present_hits_by_query": support_present_hits_by_query,
        "support_present_totals_by_query": support_present_totals_by_query,
        "zero_overlap_support_recall_macro": zero_macro,
        "support_hits_by_query": support_hits_by_query,
        "support_totals_by_query": [len(support_hashes[query_id]) for query_id in query_ids],
        "zero_overlap_hits_by_query": zero_hits_by_query,
        "zero_overlap_total_by_query": zero_total_by_query,
    }


class _ArmLedgerBank:
    """One budgeted OpenLedger per query and arm, with separate arm corpus files."""

    def __init__(
        self,
        store: SourcePointerStore,
        *,
        query_ids: Sequence[str],
        arm_source_paths: Mapping[str, Path],
    ) -> None:
        self.store = store
        self.query_ids = list(query_ids)
        self.arm_source_paths = dict(arm_source_paths)
        self.max_calls_per_task = TOP_K + 5
        self.max_bytes_per_task = self.max_calls_per_task * max(
            int(entry["length"]) for entry in store.entries.values()
        )
        self.ledgers: dict[tuple[str, str], OpenLedger] = {}
        self.final_calls: defaultdict[tuple[str, str], int] = defaultdict(int)
        self.final_verified: defaultdict[tuple[str, str], int] = defaultdict(int)
        self.final_rejected: defaultdict[tuple[str, str], int] = defaultdict(int)
        self.final_denied: defaultdict[tuple[str, str], int] = defaultdict(int)
        self.final_bytes: defaultdict[tuple[str, str], int] = defaultdict(int)
        self.feedback_calls: defaultdict[tuple[str, str], int] = defaultdict(int)
        self.feedback_verified: defaultdict[tuple[str, str], int] = defaultdict(int)
        self.feedback_rejected: defaultdict[tuple[str, str], int] = defaultdict(int)
        self.feedback_denied: defaultdict[tuple[str, str], int] = defaultdict(int)
        self.feedback_bytes: defaultdict[tuple[str, str], int] = defaultdict(int)
        self.verified_by_task: defaultdict[tuple[str, str], set[str]] = defaultdict(set)
        self.final_verified_by_task: defaultdict[tuple[str, str], set[str]] = defaultdict(set)

    def ledger(self, arm: str, query_id: str) -> OpenLedger:
        key = (arm, query_id)
        if key not in self.ledgers:
            try:
                path = self.arm_source_paths[arm]
            except KeyError as exc:
                raise ValueError(f"no separately frozen source file for arm {arm}") from exc
            self.ledgers[key] = OpenLedger(
                {"corpus": path},
                max_calls=self.max_calls_per_task,
                max_bytes=self.max_bytes_per_task,
            )
        return self.ledgers[key]

    def _open(self, arm: str, query_id: str, row: int, *, phase: str) -> dict[str, Any] | None:
        ledger = self.ledger(arm, query_id)
        before = (ledger.calls, ledger.bytes_read, ledger.verified, ledger.rejected, ledger.budget_denied)
        opened = self.store.open_row(row, ledger)
        after = (ledger.calls, ledger.bytes_read, ledger.verified, ledger.rejected, ledger.budget_denied)
        key = (arm, query_id)
        counters = {
            "final": (self.final_calls, self.final_bytes, self.final_verified, self.final_rejected, self.final_denied),
            "feedback": (self.feedback_calls, self.feedback_bytes, self.feedback_verified, self.feedback_rejected, self.feedback_denied),
        }
        calls, byte_counts, verified, rejected, denied = counters[phase]
        calls[key] += 1
        byte_counts[key] += after[1] - before[1]
        verified[key] += after[2] - before[2]
        rejected[key] += after[3] - before[3]
        denied[key] += after[4] - before[4]
        if opened is not None:
            self.verified_by_task[key].add(str(opened["document_id"]))
            if phase == "final":
                self.final_verified_by_task[key].add(str(opened["document_id"]))
        return opened

    def open_feedback(self, query_id: str, row: int) -> str | None:
        opened = self._open("iterative_dense_bm25_prf", query_id, row, phase="feedback")
        return str(opened["text"]) if opened is not None else None

    def open_final(self, arm: str, query_id: str, row: int) -> dict[str, Any] | None:
        return self._open(arm, query_id, row, phase="final")

    def audit_arm(
        self,
        arm: str,
        selected_by_query: Mapping[str, Sequence[int]],
    ) -> tuple[dict[str, list[str]], dict[str, Any]]:
        if set(selected_by_query) != set(self.query_ids):
            raise ValueError(f"arm {arm} omitted or added query IDs")
        verified_by_query: dict[str, list[str]] = {}
        for query_id in self.query_ids:
            verified_ids: list[str] = []
            for row in selected_by_query[query_id]:
                opened = self.open_final(arm, query_id, int(row))
                if opened is not None:
                    verified_ids.append(str(opened["document_id"]))
            verified_by_query[query_id] = verified_ids
        return verified_by_query, self.summary(
            arm,
            verified_by_query,
            feedback_arm=(arm == "iterative_dense_bm25_prf"),
        )

    def summary(
        self,
        arm: str,
        verified_final_by_query: Mapping[str, Sequence[str]],
        *,
        feedback_arm: bool = False,
    ) -> dict[str, Any]:
        ledgers = [self.ledger(arm, query_id) for query_id in self.query_ids]
        all_verified_ids = set().union(*(
            self.verified_by_task[(arm, query_id)] for query_id in self.query_ids
        ))
        final_ids = set().union(*(set(verified_final_by_query[query_id]) for query_id in self.query_ids))
        final_calls = sum(self.final_calls[(arm, query_id)] for query_id in self.query_ids)
        feedback_calls = sum(self.feedback_calls[(arm, query_id)] for query_id in self.query_ids)
        final_bytes = sum(self.final_bytes[(arm, query_id)] for query_id in self.query_ids)
        feedback_bytes = sum(self.feedback_bytes[(arm, query_id)] for query_id in self.query_ids)
        return {
            "query_tasks": len(self.query_ids),
            "one_ledger_per_query_arm": True,
            "ledger_count": len(ledgers),
            "ledger_max_calls_per_task": self.max_calls_per_task,
            "ledger_max_bytes_per_task": self.max_bytes_per_task,
            "separately_frozen_source_file": str(self.arm_source_paths[arm].relative_to(self.store.directory)),
            "source_file_sha256": self.store.manifest["corpus_file_sha256"],
            "source_file_bytes": self.store.manifest["corpus_file_bytes"],
            "attempted_open_calls_including_budget_denials": sum(
                ledger.calls + ledger.budget_denied for ledger in ledgers
            ),
            "ledger_calls_accepted_for_io": sum(ledger.calls for ledger in ledgers),
            "bytes_read_including_rejected_records": sum(ledger.bytes_read for ledger in ledgers),
            "verified_record_opens_including_feedback": sum(ledger.verified for ledger in ledgers),
            "rejected_record_opens": sum(ledger.rejected for ledger in ledgers),
            "budget_denied_open_calls": sum(ledger.budget_denied for ledger in ledgers),
            "final_pointer_attempts": final_calls,
            "final_pointer_verified": sum(self.final_verified[(arm, query_id)] for query_id in self.query_ids),
            "final_pointer_rejected": sum(self.final_rejected[(arm, query_id)] for query_id in self.query_ids),
            "final_pointer_budget_denied": sum(self.final_denied[(arm, query_id)] for query_id in self.query_ids),
            "final_pointer_bytes_read": final_bytes,
            "feedback_pointer_attempts": feedback_calls,
            "feedback_pointer_verified": sum(self.feedback_verified[(arm, query_id)] for query_id in self.query_ids),
            "feedback_pointer_rejected": sum(self.feedback_rejected[(arm, query_id)] for query_id in self.query_ids),
            "feedback_pointer_budget_denied": sum(self.feedback_denied[(arm, query_id)] for query_id in self.query_ids),
            "feedback_pointer_bytes_read": feedback_bytes,
            "unique_verified_source_records_including_feedback": len(all_verified_ids),
            "unique_verified_source_records_in_final_results": len(final_ids),
            "unique_verified_source_ids_sha256_in_final_results": hashlib.sha256(
                "\n".join(sorted(final_ids)).encode("utf-8")
            ).hexdigest(),
            "bytes_for_unique_verified_final_records": sum(
                int(self.store.entries[document_id]["length"]) for document_id in final_ids
            ),
            "feedback_reads_are_part_of_this_arm": feedback_arm,
        }


class _PanelSourceAuditor:
    def __init__(
        self,
        store: SourcePointerStore,
        *,
        query_ids: Sequence[str],
        document_ids: Sequence[str],
        support_hashes: Mapping[str, set[str]],
        zero_overlap_hashes: Mapping[str, set[str]],
        corpus_row_by_id: Mapping[str, int],
        coverage: Mapping[str, Any],
        query_panel_manifest: Mapping[str, Any],
        query_panel_manifest_sha256: str,
        ledger_bank: _ArmLedgerBank,
    ) -> None:
        self.store = store
        self.query_ids = list(query_ids)
        self.document_ids = list(document_ids)
        self.support_hashes = support_hashes
        self.zero_overlap_hashes = zero_overlap_hashes
        self.corpus_row_by_id = corpus_row_by_id
        self.coverage = dict(coverage)
        self.query_panel_manifest = dict(query_panel_manifest)
        self.query_panel_manifest_sha256 = query_panel_manifest_sha256
        self.ledger_bank = ledger_bank

    def __call__(
        self,
        query_ids: Sequence[str],
        result_sets: Mapping[str, Mapping[str, Sequence[int]]],
        shuffled_results: Sequence[Mapping[str, Sequence[int]]],
    ) -> dict[str, Any]:
        if list(query_ids) != self.query_ids:
            raise ValueError("retrieval query order changed after the panel was frozen")
        pointer_audit: dict[str, Any] = {}
        qrel_metrics: dict[str, Any] = {}
        metric_arrays: dict[str, dict[str, list[float]]] = {}
        all_results: dict[str, Mapping[str, Sequence[int]]] = dict(result_sets)
        for index, selected in enumerate(shuffled_results, start=1):
            all_results[f"degree_matched_shuffle_{index}"] = selected
        for arm_name, selected in all_results.items():
            verified_by_query, pointer_audit[arm_name] = self.ledger_bank.audit_arm(
                arm_name, selected
            )
            qrel_metrics[arm_name], metric_arrays[arm_name] = _full_qrel_metrics(
                verified_by_query,
                query_ids=self.query_ids,
                support_hashes=self.support_hashes,
                zero_overlap_hashes=self.zero_overlap_hashes,
                corpus_row_by_id=self.corpus_row_by_id,
            )
        unique_across_arms = set().union(*(
            self.ledger_bank.verified_by_task[(arm_name, query_id)]
            for arm_name in all_results
            for query_id in self.query_ids
        ))
        total_actual_reads = sum(
            audit["attempted_open_calls_including_budget_denials"]
            for audit in pointer_audit.values()
        )
        unique_bytes_across_arms = sum(
            int(self.store.entries[document_id]["length"])
            for document_id in unique_across_arms
        )
        shuffle_macro = np.mean(
            [metric_arrays[f"degree_matched_shuffle_{i}"]["support_recall_macro"] for i in range(1, len(shuffled_results) + 1)],
            axis=0,
        ).tolist()
        shuffle_complete = np.mean(
            [metric_arrays[f"degree_matched_shuffle_{i}"]["complete_support"] for i in range(1, len(shuffled_results) + 1)],
            axis=0,
        ).tolist()
        shuffle_support_present_macro = np.mean(
            [metric_arrays[f"degree_matched_shuffle_{i}"]["support_present_recall_macro"] for i in range(1, len(shuffled_results) + 1)],
            axis=0,
        ).tolist()
        shuffle_support_present_hits = np.mean(
            [metric_arrays[f"degree_matched_shuffle_{i}"]["support_present_hits_by_query"] for i in range(1, len(shuffled_results) + 1)],
            axis=0,
        ).tolist()
        support_present_totals = metric_arrays["centroid_true_graph"]["support_present_totals_by_query"]
        comparisons = {
            "true_graph_minus_seed_only_macro_support_recall": _bootstrap_paired_delta(
                metric_arrays["centroid_true_graph"]["support_recall_macro"],
                metric_arrays["centroid_seed_top10"]["support_recall_macro"],
                seed=BOOTSTRAP_SEED,
            ),
            "true_graph_minus_iterative_hybrid_macro_support_recall": _bootstrap_paired_delta(
                metric_arrays["centroid_true_graph"]["support_recall_macro"],
                metric_arrays["iterative_dense_bm25_prf"]["support_recall_macro"],
                seed=BOOTSTRAP_SEED + 1,
            ),
            "true_graph_minus_mean_degree_matched_shuffle_macro_support_recall": _bootstrap_paired_delta(
                metric_arrays["centroid_true_graph"]["support_recall_macro"],
                shuffle_macro,
                seed=BOOTSTRAP_SEED + 2,
            ),
            "true_graph_minus_seed_only_support_present_macro_recall": _bootstrap_paired_delta(
                metric_arrays["centroid_true_graph"]["support_present_recall_macro"],
                metric_arrays["centroid_seed_top10"]["support_present_recall_macro"],
                seed=BOOTSTRAP_SEED + 6,
            ),
            "true_graph_minus_iterative_hybrid_support_present_macro_recall": _bootstrap_paired_delta(
                metric_arrays["centroid_true_graph"]["support_present_recall_macro"],
                metric_arrays["iterative_dense_bm25_prf"]["support_present_recall_macro"],
                seed=BOOTSTRAP_SEED + 7,
            ),
            "true_graph_minus_mean_degree_matched_shuffle_support_present_macro_recall": _bootstrap_paired_delta(
                metric_arrays["centroid_true_graph"]["support_present_recall_macro"],
                shuffle_support_present_macro,
                seed=BOOTSTRAP_SEED + 8,
            ),
            "true_graph_minus_seed_only_support_present_micro_recall": _bootstrap_paired_micro_delta(
                metric_arrays["centroid_true_graph"]["support_present_hits_by_query"],
                metric_arrays["centroid_seed_top10"]["support_present_hits_by_query"],
                support_present_totals,
                seed=BOOTSTRAP_SEED + 9,
            ),
            "true_graph_minus_iterative_hybrid_support_present_micro_recall": _bootstrap_paired_micro_delta(
                metric_arrays["centroid_true_graph"]["support_present_hits_by_query"],
                metric_arrays["iterative_dense_bm25_prf"]["support_present_hits_by_query"],
                support_present_totals,
                seed=BOOTSTRAP_SEED + 10,
            ),
            "true_graph_minus_mean_degree_matched_shuffle_support_present_micro_recall": _bootstrap_paired_micro_delta(
                metric_arrays["centroid_true_graph"]["support_present_hits_by_query"],
                shuffle_support_present_hits,
                support_present_totals,
                seed=BOOTSTRAP_SEED + 11,
            ),
            "true_graph_minus_seed_only_complete_support": _bootstrap_paired_delta(
                metric_arrays["centroid_true_graph"]["complete_support"],
                metric_arrays["centroid_seed_top10"]["complete_support"],
                seed=BOOTSTRAP_SEED + 3,
            ),
            "true_graph_minus_iterative_hybrid_complete_support": _bootstrap_paired_delta(
                metric_arrays["centroid_true_graph"]["complete_support"],
                metric_arrays["iterative_dense_bm25_prf"]["complete_support"],
                seed=BOOTSTRAP_SEED + 4,
            ),
            "true_graph_minus_mean_degree_matched_shuffle_complete_support": _bootstrap_paired_delta(
                metric_arrays["centroid_true_graph"]["complete_support"],
                shuffle_complete,
                seed=BOOTSTRAP_SEED + 5,
            ),
        }
        return {
            "source_manifest": {
                **self.store.manifest,
                "source_manifest_sha256": self.store.manifest_sha256,
            },
            "query_panel_manifest": {
                **self.query_panel_manifest,
                "query_panel_manifest_sha256": self.query_panel_manifest_sha256,
            },
            "source_coverage": self.coverage,
            "open_ledger_accounting_by_arm": pointer_audit,
            "all_arms_attempted_open_calls_total": total_actual_reads,
            "unique_verified_source_records_across_all_arms_including_feedback": len(unique_across_arms),
            "unique_verified_source_ids_sha256_across_all_arms": hashlib.sha256(
                "\n".join(sorted(unique_across_arms)).encode("utf-8")
            ).hexdigest(),
            "bytes_for_unique_verified_records_across_all_arms": unique_bytes_across_arms,
            "full_dev_qrel_metrics_by_arm": qrel_metrics,
            "paired_full_dev_qrel_bootstrap_contrasts": comparisons,
            "verification_policy": [
                "only returned bytes passing a disk read, record SHA-256 check, document-ID check, and text SHA-256 check reach reseeding or qrel scoring",
                "failed or budget-denied reads return no bytes; attempted calls and actual bytes read, including rejected records, are charged",
                "each query/arm has an independent OpenLedger and each arm reads its own separately frozen source file",
                "all arms have the same ten-final-pointer budget; the iterative arm also opens up to five verified BM25-selected feedback records per query, and those opens and bytes count against its 15-call task cap",
                "BM25 ranking is in-memory index work, while iterative feedback content is separately reopened and verified from disk; the receipt reports both costs separately",
                "the primary route comparison matches ten final pointers; total opens are reported per arm because iterative feedback adds five actual source reads",
                "read-byte totals are file API bytes; operating-system page-cache state is not measured",
            ],
        }


def run(
    train_path: Path,
    dev_path: Path,
    train_embedding_path: Path,
    dev_query_embedding_path: Path,
    source_store_dir: Path,
    *,
    seed: int = 481516,
) -> dict[str, Any]:
    started = time.perf_counter()
    # Freeze all train-split source rows before loading the late dev query panel.
    train_doc_ids, train_doc_texts, train_metadata = _prepare_train_corpus(train_path)
    train_source_sha256 = str(train_metadata["input_file_sha256"])
    store = SourcePointerStore.freeze(
        source_store_dir,
        document_ids=train_doc_ids,
        document_texts=train_doc_texts,
        dataset_id=DATASET_ID,
        dataset_revision=(
            "musique_v1.0.zip / musique_ans_v1.0_train.jsonl;"
            f"source_sha256={train_source_sha256}"
        ),
        source_file_name=train_path.name,
        source_file_sha256=train_source_sha256,
        source_file_bytes=int(train_metadata["input_file_bytes"]),
        corpus_selection=(
            "all unique title+paragraph records from the complete official train split; "
            "no dev candidate paragraphs or selected query IDs are admitted"
        ),
    )
    arm_source_paths = store.freeze_arm_sources((*ROUTING_ARMS, *SHUFFLE_ARMS))
    (
        _dev_records,
        dev_document_ids,
        dev_document_texts,
        query_ids,
        query_texts,
        dev_support_rows,
        dev_metadata,
    ) = _record_documents_and_supports(dev_path)
    if len(query_ids) != EXPECTED_QUESTIONS:
        raise ValueError("the full official MuSiQue dev query panel is required")
    query_panel, query_panel_sha256 = _freeze_query_panel(
        source_store_dir,
        query_ids=query_ids,
        dev_source_name=dev_path.name,
        dev_source_sha256=dev_metadata["input_file_sha256"],
        source_manifest_sha256=store.manifest_sha256,
    )

    document_vectors, corpus_embedding_manifest = _load_train_vectors(
        train_embedding_path,
        expected_ids=train_doc_ids,
        expected_source_sha256=train_source_sha256,
    )
    query_vectors, query_embedding_manifest = _load_dev_query_vectors(
        dev_query_embedding_path,
        expected_query_ids=query_ids,
        expected_source_sha256=dev_metadata["input_file_sha256"],
    )
    corpus_row_by_id = {document_id: row for row, document_id in enumerate(train_doc_ids)}
    support_hashes = {
        query_id: {dev_document_ids[row] for row in dev_support_rows[query_id]}
        for query_id in query_ids
    }
    zero_overlap_rows = _zero_overlap_supports(
        query_ids,
        query_texts,
        dev_document_texts,
        dev_support_rows,
        _load_stopwords(Path(__file__).with_name("english_stopwords_sklearn_1_9_1.txt"))[0],
    )
    zero_overlap_hashes = {
        query_id: {dev_document_ids[row] for row in zero_overlap_rows[query_id]}
        for query_id in query_ids
    }
    supports = {
        query_id: {corpus_row_by_id[value] for value in support_hashes[query_id] if value in corpus_row_by_id}
        for query_id in query_ids
    }
    zero_supports = {
        query_id: {corpus_row_by_id[value] for value in zero_overlap_hashes[query_id] if value in corpus_row_by_id}
        for query_id in query_ids
    }
    total_support_occurrences = sum(map(len, support_hashes.values()))
    covered_support_occurrences = sum(map(len, supports.values()))
    total_zero_occurrences = sum(map(len, zero_overlap_hashes.values()))
    covered_zero_occurrences = sum(map(len, zero_supports.values()))
    fully_covered = [
        query_id for query_id in query_ids
        if len(supports[query_id]) == len(support_hashes[query_id])
    ]
    hop_counts = {
        str(hops): sum(len(support_hashes[query_id]) == hops for query_id in fully_covered)
        for hops in sorted({len(value) for value in support_hashes.values()})
    }
    coverage = {
        "dev_queries": len(query_ids),
        "gold_support_occurrences": total_support_occurrences,
        "gold_support_occurrences_present_in_train_corpus": covered_support_occurrences,
        "gold_support_occurrence_coverage": (
            covered_support_occurrences / total_support_occurrences if total_support_occurrences else None
        ),
        "unique_dev_gold_support_documents": len(set().union(*support_hashes.values())),
        "unique_dev_gold_support_documents_present_in_train_corpus": len(
            set().union(*support_hashes.values()) & set(corpus_row_by_id)
        ),
        "queries_with_any_gold_support_in_train_corpus": sum(bool(supports[qid]) for qid in query_ids),
        "queries_with_all_gold_supports_in_train_corpus": len(fully_covered),
        "fully_covered_query_hop_distribution": hop_counts,
        "zero_overlap_support_occurrences": total_zero_occurrences,
        "zero_overlap_support_occurrences_present_in_train_corpus": covered_zero_occurrences,
        "zero_overlap_support_coverage": (
            covered_zero_occurrences / total_zero_occurrences if total_zero_occurrences else None
        ),
    }
    combined_embedding_manifest = {
        "schema": "musique-train-corpus-dev-query-qwen-v1",
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "query_instruction": QUERY_INSTRUCTION,
        "corpus_embedding_cache": corpus_embedding_manifest,
        "query_embedding_cache": query_embedding_manifest,
    }
    combined_embedding_sha256 = hashlib.sha256(
        (_sha256_file(train_embedding_path) + _sha256_file(dev_query_embedding_path)).encode("ascii")
    ).hexdigest()
    inputs: dict[str, Any] = {
        "dataset_id": DATASET_ID,
        "dataset_revision": store.manifest["dataset_revision"],
        "dataset_license": DATASET_LICENSE,
        "source_hashes": {
            "train_corpus_source": train_source_sha256,
            "dev_query_and_qrels_source": dev_metadata["input_file_sha256"],
        },
        "qrels_sha256": dev_metadata["input_file_sha256"],
        "document_ids": train_doc_ids,
        "document_texts": train_doc_texts,
        "document_hashes": train_doc_ids,
        "document_vectors": document_vectors,
        "query_ids": query_ids,
        "query_texts": query_texts,
        "query_vectors": query_vectors,
        "supports": supports,
        "zero_overlap_supports": zero_supports,
        "zero_overlap_definition": (
            "full dev support passage; zero lexical overlap after case-folding and removal of pinned scikit-learn 1.9.1 English stopwords"
        ),
        "task_scope": (
            "cross-split public retrieval pilot: the full train-split corpus is frozen before all 2,417 dev queries; "
            "dev candidate paragraphs are excluded from the indexed source universe"
        ),
        "embedding_manifest": combined_embedding_manifest,
        "embedding_sha256": combined_embedding_sha256,
        "qrel_rows": dev_metadata["qrel_rows"],
        "source_metadata": {
            "train": train_metadata,
            "dev": dev_metadata,
        },
        "official_source": DATASET_SOURCE,
    }
    auditor = _PanelSourceAuditor(
        store,
        query_ids=query_ids,
        document_ids=train_doc_ids,
        support_hashes=support_hashes,
        zero_overlap_hashes=zero_overlap_hashes,
        corpus_row_by_id=corpus_row_by_id,
        coverage=coverage,
        query_panel_manifest=query_panel,
        query_panel_manifest_sha256=query_panel_sha256,
        ledger_bank=_ArmLedgerBank(
            store,
            query_ids=query_ids,
            arm_source_paths=arm_source_paths,
        ),
    )
    ledger_bank = auditor.ledger_bank
    result = run_on_inputs(
        inputs,
        seed=seed,
        source_pointer_auditor=auditor,
        feedback_opener=ledger_bank.open_feedback,
    )
    result["in_memory_source_pointer_checks_total"] = result["verified_source_opens_total"]
    actual_opens = result["source_open_audit"]["open_ledger_accounting_by_arm"]
    result["source_open_attempts_total"] = result["source_open_audit"][
        "all_arms_attempted_open_calls_total"
    ]
    result["verified_source_opens_total"] = sum(
        audit["verified_record_opens_including_feedback"] for audit in actual_opens.values()
    )
    result["source_bytes_read_total"] = sum(
        audit["bytes_read_including_rejected_records"] for audit in actual_opens.values()
    )
    result.pop("all_arms_verified_opens_per_arm", None)
    result["equal_final_pointer_attempt_budget_per_arm"] = len(query_ids) * TOP_K
    result["open_counts_by_arm"] = {
        arm: audit["attempted_open_calls_including_budget_denials"]
        for arm, audit in actual_opens.items()
    }
    result["arms_in_corpus_support_only"] = result.pop("arms")
    result["arms"] = result["source_open_audit"]["full_dev_qrel_metrics_by_arm"]
    result["paired_query_bootstrap_contrasts_in_corpus_support_only"] = result.pop(
        "paired_query_bootstrap_contrasts"
    )
    result["paired_query_bootstrap_contrasts"] = result["source_open_audit"][
        "paired_full_dev_qrel_bootstrap_contrasts"
    ]
    result["scope"]["corpus_source_manifest"] = (
        "all unique MuSiQue train-split paragraphs; frozen before opening the dev query/qrel file"
    )
    result["scope"]["source_open_protocol"] = (
        "each query/arm has its own OpenLedger over that arm's separately frozen corpus file; "
        "only bytes passing record SHA-256, document-ID, and UTF-8 text SHA-256 checks reach reseeding or qrel scoring"
    )
    result["scope"]["not_claimed"].extend([
        "Gate 1 pass or three-domain generality",
        "blinded grounded-answer quality or reader competence",
        "complete support coverage for every dev query (the train-only corpus omits some dev gold passages)",
        "trained joint embeddings or learned graph edges",
        "persistent revision maintenance, restart, or atomic publication",
    ])
    result["dataset"].update({
        "corpus_split": "train",
        "query_split": "dev",
        "corpus_documents": len(train_doc_ids),
        "query_panel": query_panel,
        "source_manifest_sha256": store.manifest_sha256,
        "corpus_coverage": coverage,
        "candidate_dev_paragraphs_added_to_corpus": 0,
    })
    result["protocol"]["source_pointer_open_budget"] = {
        "final_pointers_per_query_per_arm": TOP_K,
        "all_result_arms_share_the_same_budget": True,
        "bm25_index_work": "BM25 postings and scores use the in-memory index built once over the frozen train corpus",
        "iterative_feedback_reads": (
            "up to five BM25-selected documents are reopened per query through that arm's OpenLedger; only verified text reaches PRF, and actual opens and bytes are charged"
        ),
        "matched_budget_scope": (
            "all arms receive ten final pointers; iterative feedback adds up to five source opens, so total calls and bytes are reported per arm rather than described as matched"
        ),
    }
    result["runtime_seconds_excluding_embedding"] = time.perf_counter() - started
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--train-embeddings", type=Path, required=True)
    parser.add_argument("--dev-query-embeddings", type=Path, required=True)
    parser.add_argument("--source-store", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=481516)
    args = parser.parse_args()
    result = run(
        args.train,
        args.dev,
        args.train_embeddings,
        args.dev_query_embeddings,
        args.source_store,
        seed=args.seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "pin_id": result["pin_id"],
        "corpus_coverage": result["dataset"]["corpus_coverage"],
        "arms": result["arms"],
        "source_open_audit": result["source_open_audit"]["open_ledger_accounting_by_arm"],
        "paired_query_bootstrap_contrasts": result["paired_query_bootstrap_contrasts"],
    }, indent=2))
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
