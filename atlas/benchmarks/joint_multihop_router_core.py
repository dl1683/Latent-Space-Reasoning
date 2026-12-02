"""Shared bounded multi-hop retrieval and graph ablation runner."""

from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations
import hashlib
import json
import math
import time
from types import MappingProxyType
from typing import Any, Iterable, Mapping

import numpy as np

from atlas.transport import Transport, diffuse, select_candidates
from atlas.benchmarks.joint_mteb_diffusion import (
    BM25Index,
    _deterministic_topk,
    _rrf,
    _tokens,
)
from atlas.benchmarks.joint_mteb_router import _spherical_kmeans

TOP_K = 10

DENSE_CUTOFF = 64

SEED_COUNT = 32

CENTROID_COUNT = 64

ROUTE_CENTROIDS = 4

GRAPH_DEGREE = 16

GRAPH_STEPS = 3

FRONTIER_CAP = 512

EDGE_BUDGET = FRONTIER_CAP * GRAPH_STEPS * GRAPH_DEGREE

DENSE_CANDIDATES = 32

SPARSE_CANDIDATES = 32

MAX_TERM_POSTINGS = 64

GRAPH_DENSE_WEIGHT = 0.5

GRAPH_SPARSE_WEIGHT = 0.5

GRAPH_TEMPERATURE = 0.10

SHUFFLE_REPLICATES = 8

SHUFFLE_SWAPS_PER_EDGE = 2

BOOTSTRAP_REPLICATES = 20_000

BOOTSTRAP_SEED = 20261202

def _normalize_rows(values: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if not np.isfinite(values).all() or np.any(norms <= 1e-12):
        raise ValueError("embedding matrix contains invalid or zero vectors")
    return (values / norms).astype(np.float32, copy=False)

def _build_sparse_rows(
    index: BM25Index, *, max_postings: int, top_k: int
) -> tuple[list[dict[int, float]], list[dict[str, float]], dict[str, int]]:
    """Build normalized rare-IDF signatures and deterministic sparse neighbors."""
    n_docs = len(index.tokens_by_document)
    row_weights: list[dict[str, float]] = []
    inverted: dict[str, list[tuple[int, float]]] = defaultdict(list)
    eligible_terms = 0
    skipped_common_terms = 0
    for document_id, tokens in enumerate(index.tokens_by_document):
        weights: dict[str, float] = {}
        for term, frequency in Counter(tokens).items():
            posting = index.postings.get(term)
            if posting is None:
                continue
            df = int(posting[0].size)
            if df < 2:
                continue
            if df > max_postings:
                skipped_common_terms += 1
                continue
            weights[term] = (1.0 + math.log(frequency)) * index.idf[term]
        norm = math.sqrt(sum(value * value for value in weights.values()))
        if norm:
            weights = {term: value / norm for term, value in weights.items()}
        row_weights.append(weights)
        for term, value in weights.items():
            inverted[term].append((document_id, value))
            eligible_terms += 1

    score_rows: list[dict[int, float]] = []
    candidate_rows: list[dict[int, float]] = []
    for document_id, weights in enumerate(row_weights):
        pair_scores: dict[int, float] = defaultdict(float)
        for term, left_weight in weights.items():
            for neighbor_id, right_weight in inverted[term]:
                if neighbor_id != document_id:
                    pair_scores[neighbor_id] += left_weight * right_weight
        ordered_ids = sorted(pair_scores)
        values = np.asarray([pair_scores[neighbor_id] for neighbor_id in ordered_ids], dtype=np.float64)
        if not values.size:
            score_rows.append({})
            candidate_rows.append({})
            continue
        selected = _deterministic_topk(values, min(top_k, values.size))
        chosen = {
            ordered_ids[int(local_id)]: float(values[int(local_id)])
            for local_id in selected
        }
        score_rows.append(dict(pair_scores))
        candidate_rows.append(chosen)
    return score_rows, candidate_rows, {
        "eligible_document_term_weights": eligible_terms,
        "skipped_common_document_terms": skipped_common_terms,
        "terms_with_postings": len(inverted),
        "max_postings_per_term": max_postings,
    }

def _build_candidate_graph(
    vectors: np.ndarray,
    sparse_scores: list[dict[int, float]],
    sparse_candidates: list[dict[int, float]],
    *,
    degree: int,
    dense_k: int,
    block_rows: int = 128,
) -> tuple[list[dict[int, float]], list[set[int]], dict[str, Any]]:
    n_docs = vectors.shape[0]
    dense_rows: list[dict[int, float]] = [{} for _ in range(n_docs)]
    dense_started = time.perf_counter()
    for start in range(0, n_docs, block_rows):
        end = min(start + block_rows, n_docs)
        similarities = vectors[start:end] @ vectors.T
        for local_row, document_id in enumerate(range(start, end)):
            scores = similarities[local_row].astype(np.float64, copy=True)
            scores[document_id] = -np.inf
            neighbors = _deterministic_topk(scores, min(dense_k, n_docs - 1))
            dense_rows[document_id] = {
                int(neighbor_id): float(scores[neighbor_id]) for neighbor_id in neighbors
            }
        del similarities
    dense_seconds = time.perf_counter() - dense_started

    selected_rows: list[dict[int, float]] = []
    candidate_sets: list[set[int]] = []
    union_sizes: list[int] = []
    sparse_sizes = [len(row) for row in sparse_candidates]
    dense_only = sparse_only = both = 0
    selection_started = time.perf_counter()
    for document_id in range(n_docs):
        dense_ids = set(dense_rows[document_id])
        sparse_ids = set(sparse_candidates[document_id])
        candidate_ids = sorted(dense_ids | sparse_ids)
        if len(candidate_ids) < degree:
            raise ValueError("candidate union is smaller than the required graph degree")
        candidate_sets.append(set(candidate_ids))
        union_sizes.append(len(candidate_ids))
        combined_scores = np.empty(len(candidate_ids), dtype=np.float64)
        for local_index, neighbor_id in enumerate(candidate_ids):
            cosine = dense_rows[document_id].get(neighbor_id)
            if cosine is None:
                cosine = float(vectors[document_id] @ vectors[neighbor_id])
            lexical = sparse_scores[document_id].get(neighbor_id, 0.0)
            combined_scores[local_index] = GRAPH_DENSE_WEIGHT * cosine + GRAPH_SPARSE_WEIGHT * lexical
        selected_local = _deterministic_topk(combined_scores, degree)
        selected_ids = [candidate_ids[int(local_id)] for local_id in selected_local]
        max_score = float(np.max(combined_scores[selected_local]))
        selected = {
            neighbor_id: float(math.exp((float(combined_scores[local_id]) - max_score) / GRAPH_TEMPERATURE))
            for local_id, neighbor_id in zip(selected_local, selected_ids)
        }
        selected_rows.append(selected)
        for neighbor_id in selected_ids:
            in_dense = neighbor_id in dense_ids
            in_sparse = neighbor_id in sparse_ids
            both += int(in_dense and in_sparse)
            dense_only += int(in_dense and not in_sparse)
            sparse_only += int(in_sparse and not in_dense)
    selection_seconds = time.perf_counter() - selection_started
    edge_count = sum(len(row) for row in selected_rows)
    packed_bytes = edge_count * 8 + (n_docs + 1) * 8
    return selected_rows, candidate_sets, {
        "nodes": n_docs,
        "degree_min": min(map(len, selected_rows)),
        "degree_max": max(map(len, selected_rows)),
        "edges": edge_count,
        "dense_candidates_per_row": dense_k,
        "sparse_candidates_per_row_mean": float(np.mean(sparse_sizes)),
        "sparse_candidates_per_row_p95": float(np.quantile(sparse_sizes, 0.95)),
        "candidate_union_size_mean": float(np.mean(union_sizes)),
        "candidate_union_size_p95": float(np.quantile(union_sizes, 0.95)),
        "selected_edges_dense_only": dense_only,
        "selected_edges_sparse_only": sparse_only,
        "selected_edges_both_sources": both,
        "selected_edge_sparse_source_fraction": sparse_only / edge_count,
        "packed_csr_uint32_ids_float32_weights_uint64_offsets_bytes": packed_bytes,
        "weight_rule": "exp((0.5*centered_cosine + 0.5*rare_tfidf_cosine - row_max)/0.10)",
        "dense_candidate_seconds": dense_seconds,
        "edge_selection_seconds": selection_seconds,
    }

def _degree_preserving_shuffle(
    rows: list[dict[int, float]], *, swaps: int, seed: int
) -> tuple[list[dict[int, float]], dict[str, int]]:
    """Randomize a directed graph with exact per-node in/out-degree preservation."""
    edge_rows: list[list[tuple[int, float]]] = [
        sorted(((int(target), float(weight)) for target, weight in row.items()))
        for row in rows
    ]
    neighbor_sets = [{target for target, _ in row} for row in edge_rows]
    rng = np.random.default_rng(seed)
    accepted = attempts = 0
    max_attempts = max(swaps * 12, 1000)
    node_count = len(edge_rows)
    while accepted < swaps and attempts < max_attempts:
        attempts += 1
        left = int(rng.integers(node_count))
        right = int(rng.integers(node_count))
        if left == right or not edge_rows[left] or not edge_rows[right]:
            continue
        left_slot = int(rng.integers(len(edge_rows[left])))
        right_slot = int(rng.integers(len(edge_rows[right])))
        old_left, left_weight = edge_rows[left][left_slot]
        old_right, right_weight = edge_rows[right][right_slot]
        if (
            old_left == old_right
            or old_right == left
            or old_left == right
            or old_right in neighbor_sets[left]
            or old_left in neighbor_sets[right]
        ):
            continue
        neighbor_sets[left].remove(old_left)
        neighbor_sets[right].remove(old_right)
        neighbor_sets[left].add(old_right)
        neighbor_sets[right].add(old_left)
        edge_rows[left][left_slot] = (old_right, left_weight)
        edge_rows[right][right_slot] = (old_left, right_weight)
        accepted += 1
    if accepted != swaps:
        raise RuntimeError(f"degree-preserving shuffle stopped after {accepted}/{swaps} swaps")

    shuffled = [dict(sorted(row)) for row in edge_rows]
    in_degree_before = np.zeros(node_count, dtype=np.int64)
    in_degree_after = np.zeros(node_count, dtype=np.int64)
    for row in rows:
        for target in row:
            in_degree_before[target] += 1
    for row in shuffled:
        for target in row:
            in_degree_after[target] += 1
    if not np.array_equal(in_degree_before, in_degree_after):
        raise AssertionError("directed shuffle changed per-node in-degree")
    if [len(row) for row in rows] != [len(row) for row in shuffled]:
        raise AssertionError("directed shuffle changed per-node out-degree")
    if any(set(before) & set(after) for before, after in zip(rows, shuffled)):
        # Some retained edges are allowed, but a shuffle that preserved every row is not.
        if sum(len(set(before) & set(after)) for before, after in zip(rows, shuffled)) == sum(map(len, rows)):
            raise AssertionError("directed shuffle did not change the topology")
    return shuffled, {"accepted_swaps": accepted, "attempts": attempts}

def _centroid_seeds(
    query: np.ndarray,
    vectors: np.ndarray,
    centers: np.ndarray,
    assignments: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    started = time.perf_counter()
    center_scores = centers @ query
    chosen_centers = _deterministic_topk(center_scores, ROUTE_CENTROIDS)
    candidate_ids = np.flatnonzero(np.isin(assignments, chosen_centers)).astype(np.int32)
    if candidate_ids.size < TOP_K:
        raise ValueError("centroid route returned fewer than K source candidates")
    candidate_scores = vectors[candidate_ids] @ query
    local_seeds = _deterministic_topk(candidate_scores, min(SEED_COUNT, candidate_ids.size))
    seed_ids = candidate_ids[local_seeds]
    seed_scores = candidate_scores[local_seeds]
    return candidate_ids, candidate_scores, seed_ids, time.perf_counter() - started

def _fit_centroid_index(
    vectors: np.ndarray, *, clusters: int, seed: int, iterations: int = 12
) -> tuple[np.ndarray, np.ndarray]:
    """Return centers then assignments for the routing helpers below."""
    assignments, centers = _spherical_kmeans(
        vectors, clusters, seed=seed, iterations=iterations
    )
    if centers.ndim != 2 or centers.shape[1] != vectors.shape[1]:
        raise ValueError("spherical k-means returned centers with an invalid dimension")
    if assignments.shape != (vectors.shape[0],):
        raise ValueError("spherical k-means returned an invalid assignment vector")
    return centers, assignments

def _rank_positive_exact(scores: np.ndarray, k: int) -> np.ndarray:
    matched = np.flatnonzero(scores > 0)
    if not matched.size:
        return np.empty(0, dtype=np.int32)
    selected = _deterministic_topk(scores[matched], min(k, matched.size))
    return matched[selected].astype(np.int32)

def _query_zero_overlap_supports(
    query_texts: list[str],
    query_ids: list[str],
    document_texts: list[str],
    supports: dict[str, set[int]],
) -> dict[str, set[int]]:
    document_tokens = [set(_tokens(text)) for text in document_texts]
    result: dict[str, set[int]] = {}
    for query_id, query_text in zip(query_ids, query_texts):
        query_tokens = set(_tokens(query_text))
        result[query_id] = {
            document_id
            for document_id in supports[query_id]
            if not (query_tokens & document_tokens[document_id])
        }
    return result

def _verified_open_ids(
    selected: dict[str, list[int]],
    *,
    document_ids: list[str],
    document_texts: list[str],
    document_hashes: list[str],
) -> int:
    opened = 0
    for row_ids in selected.values():
        if len(row_ids) != TOP_K or len(set(row_ids)) != TOP_K:
            raise AssertionError("each query must return exactly K distinct source pointers")
        for row_id in row_ids:
            if row_id < 0 or row_id >= len(document_ids):
                raise AssertionError("pointer row is outside the pinned source table")
            actual = hashlib.sha256(document_texts[row_id].encode("utf-8")).hexdigest()
            if actual != document_hashes[row_id]:
                raise AssertionError("source pointer digest does not match the pinned corpus record")
            opened += 1
    return opened

def _quality(
    selected: dict[str, list[int]],
    *,
    query_ids: list[str],
    supports: dict[str, set[int]],
    zero_supports: dict[str, set[int]],
    opens: int,
) -> tuple[dict[str, Any], dict[str, list[float]]]:
    recall: list[float] = []
    complete: list[float] = []
    zero_recall: list[float] = []
    support_hits_by_query: list[int] = []
    support_total_by_query: list[int] = []
    zero_hits_by_query: list[int] = []
    zero_total_by_query: list[int] = []
    zero_hits = zero_total = 0
    for query_id in query_ids:
        chosen = set(selected[query_id])
        gold = supports.get(query_id, set())
        if not gold:
            continue
        support_hits = len(chosen & gold)
        support_hits_by_query.append(support_hits)
        support_total_by_query.append(len(gold))
        recall.append(support_hits / len(gold))
        complete.append(float(gold.issubset(chosen)))
        zero_gold = zero_supports.get(query_id, set())
        zero_query_hits = len(chosen & zero_gold)
        zero_hits_by_query.append(zero_query_hits)
        zero_total_by_query.append(len(zero_gold))
        zero_hits += zero_query_hits
        zero_total += len(zero_gold)
        if zero_gold:
            zero_recall.append(zero_query_hits / len(zero_gold))
    return {
        "queries": len(query_ids),
        "queries_with_in_corpus_support": len(recall),
        "opens_per_query": TOP_K,
        "verified_source_opens": opens,
        "gold_support_records": sum(len(supports[qid]) for qid in query_ids),
        "support_recall_at_10": float(np.mean(recall)) if recall else None,
        "support_recall_micro_at_10": (
            sum(support_hits_by_query) / sum(support_total_by_query)
            if sum(support_total_by_query) else None
        ),
        "complete_support_queries_at_10": int(sum(complete)),
        "complete_support_rate_at_10": float(np.mean(complete)) if complete else None,
        "zero_query_word_overlap_supports": zero_total,
        "queries_with_zero_overlap_support": len(zero_recall),
        "zero_overlap_support_hits_at_10": zero_hits,
        "zero_overlap_support_recall_at_10": (zero_hits / zero_total) if zero_total else None,
    }, {
        "support_recall": recall,
        "complete_support": complete,
        "zero_overlap_query_recall": zero_recall,
        "support_hits_by_query": support_hits_by_query,
        "support_total_by_query": support_total_by_query,
        "zero_overlap_hits_by_query": zero_hits_by_query,
        "zero_overlap_total_by_query": zero_total_by_query,
    }

def _funnel(
    stages: dict[str, dict[str, set[int]]],
    *,
    query_ids: list[str],
    supports: dict[str, set[int]],
    zero_supports: dict[str, set[int]],
) -> dict[str, Any]:
    report: dict[str, Any] = {}
    for name, per_query in stages.items():
        hits = total = zero_hits = zero_total = complete = 0
        per_query_recall = []
        supported_queries = 0
        for query_id in query_ids:
            gold = supports.get(query_id, set())
            retrieved = per_query[query_id]
            matched = retrieved & gold
            hits += len(matched)
            total += len(gold)
            if gold:
                supported_queries += 1
                per_query_recall.append(len(matched) / len(gold))
                complete += int(gold.issubset(retrieved))
            zero_gold = zero_supports.get(query_id, set())
            zero_hits += len(retrieved & zero_gold)
            zero_total += len(zero_gold)
        report[name] = {
            "queries_with_in_corpus_support": supported_queries,
            "support_recall_micro": hits / total if total else 0.0,
            "support_recall_macro": float(np.mean(per_query_recall)) if per_query_recall else None,
            "complete_support_queries": complete,
            "complete_support_rate": complete / supported_queries if supported_queries else None,
            "zero_overlap_support_hits": zero_hits,
            "zero_overlap_support_total": zero_total,
            "zero_overlap_support_recall": zero_hits / zero_total if zero_total else None,
        }
    return report

def _bootstrap_delta(left: Iterable[float], right: Iterable[float], seed: int) -> dict[str, Any]:
    a = np.asarray(list(left), dtype=np.float64)
    b = np.asarray(list(right), dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError("paired bootstrap inputs must be equally sized")
    if not a.size:
        return {"available": False, "reason": "no_queries_with_zero_overlap_supports"}
    delta = a - b
    rng = np.random.default_rng(seed)
    samples = np.empty(BOOTSTRAP_REPLICATES, dtype=np.float64)
    for start in range(0, BOOTSTRAP_REPLICATES, 512):
        stop = min(start + 512, BOOTSTRAP_REPLICATES)
        indices = rng.integers(0, len(delta), size=(stop - start, len(delta)))
        samples[start:stop] = delta[indices].mean(axis=1)
    low, high = np.quantile(samples, [0.025, 0.975])
    return {
        "available": True,
        "mean_delta": float(delta.mean()),
        "paired_query_bootstrap_95pct_low": float(low),
        "paired_query_bootstrap_95pct_high": float(high),
        "queries": int(len(delta)),
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
    }

def _bootstrap_micro_recall_delta(
    left_hits: Iterable[float],
    right_hits: Iterable[float],
    support_totals: Iterable[float],
    seed: int,
) -> dict[str, Any]:
    """Paired query bootstrap for pooled support recall."""
    left = np.asarray(list(left_hits), dtype=np.float64)
    right = np.asarray(list(right_hits), dtype=np.float64)
    totals = np.asarray(list(support_totals), dtype=np.float64)
    if left.shape != right.shape or left.shape != totals.shape or not left.size:
        raise ValueError("micro-recall bootstrap inputs must be nonempty and equally sized")
    if totals.sum() <= 0:
        return {"available": False, "reason": "no_supports_in_subset"}
    rng = np.random.default_rng(seed)
    samples = np.empty(BOOTSTRAP_REPLICATES, dtype=np.float64)
    for start in range(0, BOOTSTRAP_REPLICATES, 512):
        stop = min(start + 512, BOOTSTRAP_REPLICATES)
        indices = rng.integers(0, len(left), size=(stop - start, len(left)))
        denominators = totals[indices].sum(axis=1)
        while np.any(denominators <= 0):
            invalid = np.flatnonzero(denominators <= 0)
            indices[invalid] = rng.integers(0, len(left), size=(len(invalid), len(left)))
            denominators[invalid] = totals[indices[invalid]].sum(axis=1)
        samples[start:stop] = (
            left[indices].sum(axis=1) - right[indices].sum(axis=1)
        ) / denominators
    low, high = np.quantile(samples, [0.025, 0.975])
    left_rate = float(left.sum() / totals.sum())
    right_rate = float(right.sum() / totals.sum())
    return {
        "available": True,
        "mean_delta": left_rate - right_rate,
        "left_pooled_recall": left_rate,
        "right_pooled_recall": right_rate,
        "paired_query_bootstrap_95pct_low": float(low),
        "paired_query_bootstrap_95pct_high": float(high),
        "queries": int(len(left)),
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
    }

def _transport_summary(results: list[Transport]) -> dict[str, Any]:
    edges = [result.edges_examined for result in results]
    frontiers = [len(result.frontier) for result in results]
    return {
        "partial_queries": int(sum(result.partial for result in results)),
        "edges_examined_mean": float(np.mean(edges)),
        "edges_examined_p95": float(np.quantile(edges, 0.95)),
        "frontier_size_mean": float(np.mean(frontiers)),
        "frontier_size_p95": float(np.quantile(frontiers, 0.95)),
        "reached_size_mean": float(np.mean([len(result.reached) for result in results])),
        "completed_steps_min": int(min(len(result.dropped_mass) for result in results)),
        "completed_steps_max": int(max(len(result.dropped_mass) for result in results)),
        "edge_budget": EDGE_BUDGET,
        "row_degree_limit": GRAPH_DEGREE,
    }

def _support_pair_edge_rate(
    rows: list[dict[int, float]], supports: dict[str, set[int]], query_ids: list[str]
) -> float:
    connected = total_pairs = 0
    for query_id in query_ids:
        for left, right in combinations(sorted(supports[query_id]), 2):
            total_pairs += 1
            connected += int(right in rows[left] or left in rows[right])
    return connected / total_pairs if total_pairs else 0.0

def _run_transport_arm(
    graph: Mapping[int, Mapping[int, float]],
    candidate_sets: list[set[int]],
    *,
    query: np.ndarray,
    document_vectors: np.ndarray,
    active_ids: frozenset[int],
    seed_ids: np.ndarray,
    seed_scores: np.ndarray,
) -> tuple[list[int], Transport, dict[str, set[int]], float, int]:
    started = time.perf_counter()
    seed_set = set(int(value) for value in seed_ids)
    if seed_ids.ndim != 1 or seed_scores.shape != seed_ids.shape or not seed_ids.size:
        raise ValueError("transport seed IDs and scores must be aligned nonempty vectors")
    seed_values = seed_scores.astype(np.float64)
    seed_weights = {
        int(document_id): float(weight)
        for document_id, weight in zip(
            seed_ids,
            np.exp((seed_values - seed_values.max()) / 0.05),
        )
    }
    result = diffuse(
        seed_weights,
        graph,
        active_ids,
        alpha=0.45,
        steps=GRAPH_STEPS,
        cap=FRONTIER_CAP,
        max_degree=GRAPH_DEGREE,
        edge_budget=EDGE_BUDGET,
    )
    frontier_ids = np.asarray([document_id for document_id, _ in result.frontier], dtype=np.int32)
    direct = document_vectors[frontier_ids] @ query
    direct_map = {int(document_id): float(score) for document_id, score in zip(frontier_ids, direct)}
    final_ids = list(
        select_candidates(result, direct_map, seed_set, budget=TOP_K, transport_quota=0)
    )
    candidate_union = set(seed_set)
    edge_reach = set(seed_set)
    for seed_id in seed_set:
        candidate_union.update(candidate_sets[seed_id])
        edge_reach.update(graph[seed_id])
    frontier = set(int(value) for value in frontier_ids)
    funnel_sets = {
        "candidate_union": candidate_union,
        "selected_edges_from_seeds": edge_reach,
        "multi_hop_reached": set(result.reached),
        "final_transport_frontier": frontier,
        "final_top_10": set(final_ids),
    }
    return final_ids, result, funnel_sets, time.perf_counter() - started, len(frontier_ids)

def run_on_inputs(
    inputs: dict[str, Any],
    *,
    seed: int = 481516,
    source_pointer_auditor: Any | None = None,
    feedback_opener: Any | None = None,
) -> dict[str, Any]:
    started_all = time.perf_counter()
    query_ids = inputs["query_ids"]
    supports = inputs["supports"]
    document_ids = inputs["document_ids"]
    document_texts = inputs["document_texts"]
    document_vectors = inputs["document_vectors"]
    query_vectors = inputs["query_vectors"]
    zero_supports = inputs.get("zero_overlap_supports")
    if zero_supports is None:
        zero_supports = _query_zero_overlap_supports(
            inputs["query_texts"], query_ids, document_texts, supports
        )

    # Frozen epoch-centering rule: compute once from all corpus vectors, with no qrel input.
    corpus_center = document_vectors.mean(axis=0)
    centered_documents = _normalize_rows(document_vectors - corpus_center)
    centered_queries = _normalize_rows(query_vectors - corpus_center)

    index_started = time.perf_counter()
    bm25 = BM25Index.build(document_texts)
    bm25_build_seconds = time.perf_counter() - index_started

    sparse_started = time.perf_counter()
    sparse_scores, sparse_candidates, sparse_stats = _build_sparse_rows(
        bm25, max_postings=MAX_TERM_POSTINGS, top_k=SPARSE_CANDIDATES
    )
    sparse_build_seconds = time.perf_counter() - sparse_started
    graph, candidate_sets, graph_stats = _build_candidate_graph(
        centered_documents,
        sparse_scores,
        sparse_candidates,
        degree=GRAPH_DEGREE,
        dense_k=DENSE_CANDIDATES,
    )
    graph_provider = MappingProxyType({
        document_id: MappingProxyType(row)
        for document_id, row in enumerate(graph)
    })
    active_ids = frozenset(range(len(document_ids)))
    graph_stats["rare_signature_build_seconds"] = sparse_build_seconds
    graph_stats["bm25_build_seconds"] = bm25_build_seconds
    graph_stats["sparse_signature"] = sparse_stats
    graph_stats["support_pair_adjacency_rate_true_graph"] = _support_pair_edge_rate(
        graph, supports, query_ids
    )

    center_started = time.perf_counter()
    centroid_centers, centroid_assignments = _fit_centroid_index(
        centered_documents, clusters=CENTROID_COUNT, seed=seed, iterations=12
    )
    centroid_build_seconds = time.perf_counter() - center_started

    dense_results: dict[str, list[int]] = {}
    bm25_results: dict[str, list[int]] = {}
    rrf_results: dict[str, list[int]] = {}
    iterative_results: dict[str, list[int]] = {}
    centroid_results: dict[str, list[int]] = {}
    centroid_seed_results: dict[str, list[int]] = {}
    true_graph_results: dict[str, list[int]] = {}
    true_funnel: dict[str, dict[str, set[int]]] = {}
    true_transports: list[Transport] = []
    true_route_seconds: list[float] = []
    centroid_candidate_sizes: list[int] = []
    work: dict[str, dict[str, list[float]]] = {
        name: defaultdict(list)
        for name in (
            "dense_centered",
            "bm25",
            "dense_bm25_rrf",
            "iterative_dense_bm25_prf",
            "centroid_route",
            "centroid_seed_top10",
            "centroid_true_graph",
        )
    }
    bm25_padding_query_count = 0
    per_query_diagnostics: list[dict[str, Any]] = []

    for query_index, query_id in enumerate(query_ids):
        q_text = inputs["query_texts"][query_index]
        query = centered_queries[query_index]
        q_tokens = _tokens(q_text)
        query_started = time.perf_counter()
        dense_scores = centered_documents @ query
        dense_elapsed = time.perf_counter() - query_started
        dense_top = _deterministic_topk(dense_scores, TOP_K).astype(np.int32)
        dense_top64 = _deterministic_topk(dense_scores, DENSE_CUTOFF).astype(np.int32)
        dense_results[query_id] = [int(value) for value in dense_top]
        work["dense_centered"]["route_seconds"].append(dense_elapsed)
        work["dense_centered"]["vector_score_rows"].append(len(document_ids))
        work["dense_centered"]["candidate_pool"].append(len(document_ids))

        bm_started = time.perf_counter()
        bm25_scores, bm25_postings = bm25.score(q_tokens)
        bm_elapsed = time.perf_counter() - bm_started
        bm25_top = _deterministic_topk(bm25_scores, TOP_K).astype(np.int32)
        bm25_top64 = _rank_positive_exact(bm25_scores, DENSE_CUTOFF)
        bm25_padding_query_count += int(np.count_nonzero(bm25_scores > 0) < TOP_K)
        bm25_results[query_id] = [int(value) for value in bm25_top]
        work["bm25"]["route_seconds"].append(bm_elapsed)
        work["bm25"]["postings_examined"].append(bm25_postings)
        work["bm25"]["candidate_pool"].append(int(np.count_nonzero(bm25_scores > 0)))

        rrf_started = time.perf_counter()
        first_rank, _ = _rrf([dense_top64, bm25_top64])
        rrf_elapsed = time.perf_counter() - rrf_started
        rrf_results[query_id] = [int(value) for value in first_rank[:TOP_K]]
        work["dense_bm25_rrf"]["route_seconds"].append(dense_elapsed + bm_elapsed + rrf_elapsed)
        work["dense_bm25_rrf"]["vector_score_rows"].append(len(document_ids))
        work["dense_bm25_rrf"]["postings_examined"].append(bm25_postings)
        work["dense_bm25_rrf"]["candidate_pool"].append(len(set(dense_top64) | set(bm25_top64)))

        feedback_ids = first_rank[:5]
        verified_feedback_ids: list[int] = []
        query_terms = set(q_tokens)
        expansion_counts: Counter[str] = Counter()
        feedback_tokens_scanned = 0
        feedback_open_started = time.perf_counter()
        for document_id in feedback_ids:
            if feedback_opener is None:
                terms = bm25.tokens_by_document[int(document_id)]
            else:
                feedback_text = feedback_opener(query_id, int(document_id))
                if feedback_text is None:
                    continue
                terms = _tokens(feedback_text)
            verified_feedback_ids.append(int(document_id))
            feedback_tokens_scanned += len(terms)
            expansion_counts.update(term for term in terms if term not in query_terms)
        feedback_open_elapsed = time.perf_counter() - feedback_open_started
        expansion_candidates = [term for term in expansion_counts if term in bm25.idf]
        expansion_terms = sorted(
            expansion_candidates, key=lambda term: (-bm25.idf[term], term)
        )[:3]
        if verified_feedback_ids:
            expanded_query = _normalize_rows(
                (query + 0.25 * centered_documents[np.asarray(verified_feedback_ids)].mean(axis=0))[None, :]
            )[0]
        else:
            expanded_query = query
        prf_dense_started = time.perf_counter()
        expanded_dense_scores = centered_documents @ expanded_query
        prf_dense_elapsed = time.perf_counter() - prf_dense_started
        expanded_dense_top64 = _deterministic_topk(
            expanded_dense_scores, DENSE_CUTOFF
        ).astype(np.int32)
        prf_bm_started = time.perf_counter()
        expanded_bm25_scores, expanded_postings = bm25.score(
            q_tokens, extra_terms=expansion_terms, extra_weight=0.5
        )
        prf_bm_elapsed = time.perf_counter() - prf_bm_started
        expanded_bm25_top64 = _rank_positive_exact(expanded_bm25_scores, DENSE_CUTOFF)
        prf_started = time.perf_counter()
        iterative_rank, _ = _rrf(
            [dense_top64, bm25_top64, expanded_dense_top64, expanded_bm25_top64]
        )
        prf_fusion_elapsed = time.perf_counter() - prf_started
        iterative_results[query_id] = [int(value) for value in iterative_rank[:TOP_K]]
        work["iterative_dense_bm25_prf"]["route_seconds"].append(
            dense_elapsed + bm_elapsed + feedback_open_elapsed + prf_dense_elapsed + prf_bm_elapsed + prf_fusion_elapsed
        )
        work["iterative_dense_bm25_prf"]["feedback_open_seconds"].append(feedback_open_elapsed)
        work["iterative_dense_bm25_prf"]["vector_score_rows"].append(2 * len(document_ids))
        work["iterative_dense_bm25_prf"]["postings_examined"].append(
            bm25_postings + expanded_postings
        )
        work["iterative_dense_bm25_prf"]["candidate_pool"].append(
            len(set(dense_top64) | set(bm25_top64) | set(expanded_dense_top64) | set(expanded_bm25_top64))
        )
        work["iterative_dense_bm25_prf"]["feedback_documents_consulted"].append(len(verified_feedback_ids))
        work["iterative_dense_bm25_prf"]["feedback_tokens_scanned"].append(feedback_tokens_scanned)

        candidate_ids, candidate_scores, seed_ids, centroid_elapsed = _centroid_seeds(
            query, centered_documents, centroid_centers, centroid_assignments
        )
        centroid_selected = _deterministic_topk(candidate_scores, TOP_K)
        centroid_results[query_id] = [int(candidate_ids[index]) for index in centroid_selected]
        centroid_seed_results[query_id] = [int(value) for value in seed_ids[:TOP_K]]
        centroid_candidate_sizes.append(int(candidate_ids.size))
        work["centroid_route"]["route_seconds"].append(centroid_elapsed)
        work["centroid_route"]["vector_score_rows"].append(int(candidate_ids.size))
        work["centroid_route"]["centroid_score_rows"].append(CENTROID_COUNT)
        work["centroid_route"]["candidate_pool"].append(int(candidate_ids.size))
        work["centroid_seed_top10"]["route_seconds"].append(centroid_elapsed)
        work["centroid_seed_top10"]["vector_score_rows"].append(int(candidate_ids.size))
        work["centroid_seed_top10"]["centroid_score_rows"].append(CENTROID_COUNT)
        work["centroid_seed_top10"]["candidate_pool"].append(int(len(seed_ids)))

        graph_started = time.perf_counter()
        true_final, true_transport, true_stages, _, frontier_count = _run_transport_arm(
            graph_provider,
            candidate_sets,
            query=query,
            document_vectors=centered_documents,
            active_ids=active_ids,
            seed_ids=seed_ids,
            seed_scores=candidate_scores[
                np.searchsorted(candidate_ids, seed_ids)
            ] if np.all(candidate_ids[:-1] <= candidate_ids[1:]) else
            np.asarray([centered_documents[int(i)] @ query for i in seed_ids]),
        )
        # The centroid candidate IDs are sorted, so the fast branch above maps seed IDs
        # back to their dense scores without rescanning the corpus.
        graph_elapsed = time.perf_counter() - graph_started
        true_graph_results[query_id] = true_final
        true_funnel[query_id] = true_stages
        true_transports.append(true_transport)
        true_route_seconds.append(centroid_elapsed + graph_elapsed)
        work["centroid_true_graph"]["route_seconds"].append(centroid_elapsed + graph_elapsed)
        work["centroid_true_graph"]["vector_score_rows"].append(int(candidate_ids.size) + frontier_count)
        work["centroid_true_graph"]["centroid_score_rows"].append(CENTROID_COUNT)
        work["centroid_true_graph"]["candidate_pool"].append(frontier_count)
        per_query_diagnostics.append({
            "query_id": query_id,
            "seed_count": int(len(seed_ids)),
            "centroid_candidate_count": int(candidate_ids.size),
            "graph_frontier_count": frontier_count,
            "partial": bool(true_transport.partial),
            "edges_examined": int(true_transport.edges_examined),
            "expansion_terms": expansion_terms,
        })
        if (query_index + 1) % 250 == 0 or query_index + 1 == len(query_ids):
            print(f"router queries: {query_index + 1}/{len(query_ids)}", flush=True)

    open_counts = {}
    result_sets = {
        "dense_centered": dense_results,
        "bm25": bm25_results,
        "dense_bm25_rrf": rrf_results,
        "iterative_dense_bm25_prf": iterative_results,
        "centroid_route": centroid_results,
        "centroid_seed_top10": centroid_seed_results,
        "centroid_true_graph": true_graph_results,
    }
    qualities: dict[str, Any] = {}
    quality_arrays: dict[str, dict[str, list[float]]] = {}
    for name, selected in result_sets.items():
        opens = _verified_open_ids(
            selected,
            document_ids=document_ids,
            document_texts=document_texts,
            document_hashes=inputs["document_hashes"],
        )
        open_counts[name] = opens
        qualities[name], quality_arrays[name] = _quality(
            selected,
            query_ids=query_ids,
            supports=supports,
            zero_supports=zero_supports,
            opens=opens,
        )

    true_funnel_by_stage = {
        stage: {qid: values[stage] for qid, values in true_funnel.items()}
        for stage in (
            "candidate_union",
            "selected_edges_from_seeds",
            "multi_hop_reached",
            "final_transport_frontier",
            "final_top_10",
        )
    }
    funnel_quality = _funnel(
        true_funnel_by_stage,
        query_ids=query_ids,
        supports=supports,
        zero_supports=zero_supports,
    )

    shuffled_quality_arrays: list[dict[str, dict[str, list[float]]]] = []
    shuffled_funnels: list[dict[str, Any]] = []
    shuffled_transport_summaries: list[dict[str, Any]] = []
    shuffled_top_records: list[dict[str, list[int]]] = []
    shuffle_build_stats: list[dict[str, int]] = []
    shuffle_pair_edge_rates: list[float] = []
    shuffle_seconds = []
    shuffle_route_seconds: list[list[float]] = []
    swaps_per_graph = int(graph_stats["edges"] * SHUFFLE_SWAPS_PER_EDGE)
    for replicate in range(SHUFFLE_REPLICATES):
        shuffle_started = time.perf_counter()
        print(f"degree-matched shuffle {replicate + 1}/{SHUFFLE_REPLICATES}: building", flush=True)
        shuffled, swap_stats = _degree_preserving_shuffle(
            graph, swaps=swaps_per_graph, seed=seed + 10_000 + replicate
        )
        shuffled_provider = MappingProxyType({
            document_id: MappingProxyType(row)
            for document_id, row in enumerate(shuffled)
        })
        shuffle_seconds.append(time.perf_counter() - shuffle_started)
        shuffle_build_stats.append(swap_stats)
        shuffled_results: dict[str, list[int]] = {}
        shuffled_funnel: dict[str, dict[str, set[int]]] = {}
        shuffled_transports: list[Transport] = []
        replicate_route_seconds: list[float] = []
        shuffle_pair_edge_rates.append(_support_pair_edge_rate(shuffled, supports, query_ids))
        for query_index, query_id in enumerate(query_ids):
            query = centered_queries[query_index]
            candidate_ids, candidate_scores, seed_ids, centroid_elapsed = _centroid_seeds(
                query, centered_documents, centroid_centers, centroid_assignments
            )
            seed_order = _deterministic_topk(candidate_scores, min(SEED_COUNT, candidate_ids.size))
            ordered_seed_ids = candidate_ids[seed_order]
            ordered_seed_scores = candidate_scores[seed_order]
            final_ids, transport, stages, route_seconds, _ = _run_transport_arm(
                shuffled_provider,
                candidate_sets,
                query=query,
                document_vectors=centered_documents,
                active_ids=active_ids,
                seed_ids=ordered_seed_ids,
                seed_scores=ordered_seed_scores,
            )
            shuffled_results[query_id] = final_ids
            shuffled_funnel[query_id] = stages
            shuffled_transports.append(transport)
            replicate_route_seconds.append(centroid_elapsed + route_seconds)
        shuffle_route_seconds.append(replicate_route_seconds)
        opens = _verified_open_ids(
            shuffled_results,
            document_ids=document_ids,
            document_texts=document_texts,
            document_hashes=inputs["document_hashes"],
        )
        shuffled_top_records.append(shuffled_results)
        _, arrays = _quality(
            shuffled_results,
            query_ids=query_ids,
            supports=supports,
            zero_supports=zero_supports,
            opens=opens,
        )
        shuffled_quality_arrays.append({"degree_matched_shuffle": arrays})
        stages_by_query = {
            stage: {qid: values[stage] for qid, values in shuffled_funnel.items()}
            for stage in (
                "candidate_union",
                "selected_edges_from_seeds",
                "multi_hop_reached",
                "final_transport_frontier",
                "final_top_10",
            )
        }
        shuffled_funnels.append(
            _funnel(stages_by_query, query_ids=query_ids, supports=supports, zero_supports=zero_supports)
        )
        shuffled_transport_summaries.append(_transport_summary(shuffled_transports))
        print(
            f"degree-matched shuffle {replicate + 1}/{SHUFFLE_REPLICATES}: "
            f"complete in {time.perf_counter() - shuffle_started:.1f}s",
            flush=True,
        )

    shuffle_recall = np.asarray([
        arrays["degree_matched_shuffle"]["support_recall"] for arrays in shuffled_quality_arrays
    ], dtype=np.float64)
    shuffle_complete = np.asarray([
        arrays["degree_matched_shuffle"]["complete_support"] for arrays in shuffled_quality_arrays
    ], dtype=np.float64)
    shuffle_zero_recall_by_replicate = []
    for result in shuffled_top_records:
        hits = total = 0
        for query_id in query_ids:
            hits += len(set(result[query_id]) & zero_supports[query_id])
            total += len(zero_supports[query_id])
        shuffle_zero_recall_by_replicate.append(hits / total if total else None)
    shuffled_mean_arrays = {
        "support_recall": np.mean(shuffle_recall, axis=0).tolist(),
        "complete_support": np.mean(shuffle_complete, axis=0).tolist(),
    }
    shuffled_zero_query_recall = np.mean(
        np.asarray([
            arrays["degree_matched_shuffle"]["zero_overlap_query_recall"]
            for arrays in shuffled_quality_arrays
        ], dtype=np.float64),
        axis=0,
    ).tolist()
    shuffle_mean_support_hits_by_query = np.mean([
        arrays["degree_matched_shuffle"]["support_hits_by_query"]
        for arrays in shuffled_quality_arrays
    ], axis=0)
    shuffle_mean_zero_hits_by_query = np.mean([
        arrays["degree_matched_shuffle"]["zero_overlap_hits_by_query"]
        for arrays in shuffled_quality_arrays
    ], axis=0)
    true_arrays = quality_arrays["centroid_true_graph"]
    paired = {
        "true_graph_minus_centroid_seed_top10_support_recall": _bootstrap_delta(
            true_arrays["support_recall"], quality_arrays["centroid_seed_top10"]["support_recall"], BOOTSTRAP_SEED + 12
        ),
        "true_graph_minus_centroid_seed_top10_complete_support": _bootstrap_delta(
            true_arrays["complete_support"], quality_arrays["centroid_seed_top10"]["complete_support"], BOOTSTRAP_SEED + 13
        ),
        "true_graph_minus_centroid_route_support_recall": _bootstrap_delta(
            true_arrays["support_recall"], quality_arrays["centroid_route"]["support_recall"], BOOTSTRAP_SEED
        ),
        "true_graph_minus_centroid_route_complete_support": _bootstrap_delta(
            true_arrays["complete_support"], quality_arrays["centroid_route"]["complete_support"], BOOTSTRAP_SEED + 1
        ),
        "true_graph_minus_iterative_hybrid_support_recall": _bootstrap_delta(
            true_arrays["support_recall"], quality_arrays["iterative_dense_bm25_prf"]["support_recall"], BOOTSTRAP_SEED + 2
        ),
        "true_graph_minus_iterative_hybrid_complete_support": _bootstrap_delta(
            true_arrays["complete_support"], quality_arrays["iterative_dense_bm25_prf"]["complete_support"], BOOTSTRAP_SEED + 3
        ),
        "true_graph_minus_mean_degree_matched_shuffle_support_recall": _bootstrap_delta(
            true_arrays["support_recall"], shuffled_mean_arrays["support_recall"], BOOTSTRAP_SEED + 4
        ),
        "true_graph_minus_mean_degree_matched_shuffle_complete_support": _bootstrap_delta(
            true_arrays["complete_support"], shuffled_mean_arrays["complete_support"], BOOTSTRAP_SEED + 5
        ),
        "true_graph_minus_iterative_hybrid_zero_overlap_query_recall": _bootstrap_delta(
            true_arrays["zero_overlap_query_recall"],
            quality_arrays["iterative_dense_bm25_prf"]["zero_overlap_query_recall"],
            BOOTSTRAP_SEED + 6,
        ),
        "true_graph_minus_mean_degree_matched_shuffle_zero_overlap_query_recall": _bootstrap_delta(
            true_arrays["zero_overlap_query_recall"],
            shuffled_zero_query_recall,
            BOOTSTRAP_SEED + 7,
        ),
        "true_graph_minus_iterative_hybrid_support_recall_micro": _bootstrap_micro_recall_delta(
            true_arrays["support_hits_by_query"],
            quality_arrays["iterative_dense_bm25_prf"]["support_hits_by_query"],
            true_arrays["support_total_by_query"],
            BOOTSTRAP_SEED + 8,
        ),
        "true_graph_minus_mean_degree_matched_shuffle_support_recall_micro": _bootstrap_micro_recall_delta(
            true_arrays["support_hits_by_query"],
            shuffle_mean_support_hits_by_query,
            true_arrays["support_total_by_query"],
            BOOTSTRAP_SEED + 9,
        ),
        "true_graph_minus_iterative_hybrid_zero_overlap_support_recall_micro": _bootstrap_micro_recall_delta(
            true_arrays["zero_overlap_hits_by_query"],
            quality_arrays["iterative_dense_bm25_prf"]["zero_overlap_hits_by_query"],
            true_arrays["zero_overlap_total_by_query"],
            BOOTSTRAP_SEED + 10,
        ),
        "true_graph_minus_mean_degree_matched_shuffle_zero_overlap_support_recall_micro": _bootstrap_micro_recall_delta(
            true_arrays["zero_overlap_hits_by_query"],
            shuffle_mean_zero_hits_by_query,
            true_arrays["zero_overlap_total_by_query"],
            BOOTSTRAP_SEED + 11,
        ),
    }

    shuffle_mean_funnel: dict[str, Any] = {}
    for stage in funnel_quality:
        shuffle_mean_funnel[stage] = {}
        for metric in funnel_quality[stage]:
            values = [funnel[stage][metric] for funnel in shuffled_funnels]
            numeric_values = [value for value in values if isinstance(value, (int, float))]
            shuffle_mean_funnel[stage][metric] = (
                float(np.mean(numeric_values)) if numeric_values else None
            )

    for name, samples in work.items():
        for metric, values in list(samples.items()):
            if values:
                samples[metric] = {
                    "mean": float(np.mean(values)),
                    "p95": float(np.quantile(values, 0.95)),
                }
        if "route_seconds" in samples:
            samples["route_ms_per_query"] = {
                "mean": samples["route_seconds"]["mean"] * 1000,
                "p95": samples["route_seconds"]["p95"] * 1000,
            }
            del samples["route_seconds"]
        if "feedback_open_seconds" in samples:
            samples["feedback_open_ms_per_query"] = {
                "mean": samples["feedback_open_seconds"]["mean"] * 1000,
                "p95": samples["feedback_open_seconds"]["p95"] * 1000,
            }
            del samples["feedback_open_seconds"]

    query_open_count = len(query_ids) * TOP_K
    if any(value != query_open_count for value in open_counts.values()):
        raise AssertionError("retrieval arms do not have equal verified source-open budgets")
    if any(summary["partial_queries"] for summary in [
        _transport_summary(true_transports), *shuffled_transport_summaries
    ]):
        raise AssertionError("a graph route returned partial transport under the preregistered budget")

    dataset_id = inputs["dataset_id"]
    dataset_revision = inputs["dataset_revision"]
    embedding_manifest = inputs["embedding_manifest"]
    source_hashes = inputs["source_hashes"]
    qrels_sha256 = inputs.get("qrels_sha256", source_hashes.get("qrels", source_hashes.get("source")))
    pin = {
        "dataset_id": dataset_id,
        "dataset_revision": dataset_revision,
        "source_file_sha256": inputs["source_hashes"],
        "qrels_sha256": qrels_sha256,
        "embedding_cache_sha256": inputs["embedding_sha256"],
        "model_id": embedding_manifest["model_id"],
        "model_revision": embedding_manifest["model_revision"],
        "query_instruction": embedding_manifest["query_instruction"],
        "query_order_sha256": hashlib.sha256("\n".join(query_ids).encode()).hexdigest(),
        "document_order_sha256": hashlib.sha256("\n".join(document_ids).encode()).hexdigest(),
    }
    pin_id = hashlib.sha256(
        json.dumps(pin, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:24]
    total_opens = query_open_count * (len(result_sets) + SHUFFLE_REPLICATES)
    support_distribution = Counter(len(supports[qid]) for qid in query_ids)
    zero_definition = inputs.get(
        "zero_overlap_definition",
        "a positive qrel document whose case-folded Unicode word-token set has empty intersection with the original query token set; stopwords are not removed",
    )
    return {
        "schema": "joint-multihop-router-pilot-v1",
        "pin_id": pin_id,
        "pin": pin,
        "scope": {
            "claim": inputs.get(
                "task_scope",
                "public multi-hop retrieval pilot with complete-qrel support and query-word-overlap diagnostics",
            ),
            "not_claimed": [
                "Gate 1 pass or three-domain generality",
                "answer quality or local reader quality",
                "trained joint embeddings or learned graph edges",
                "persistent orient/maintain behavior, revision restart, or atomic publication",
                "causal sufficiency beyond the dataset's annotated complete-support sets",
            ],
            "zero_overlap_definition": zero_definition,
            "source_open_protocol": "each top-10 row ID is dereferenced against the pinned corpus table and its UTF-8 text SHA-256 is verified",
        },
        "dataset": {
            "id": dataset_id,
            "revision": dataset_revision,
            "license": inputs.get("dataset_license", embedding_manifest.get("dataset_license_from_card")),
            "documents": len(document_ids),
            "queries": len(query_ids),
            "positive_qrel_rows": inputs["qrel_rows"],
            "positive_supports_per_query_distribution": {
                str(count): frequency for count, frequency in sorted(support_distribution.items())
            },
            "zero_overlap_supports": sum(len(value) for value in zero_supports.values()),
            "queries_with_zero_overlap_support": sum(bool(value) for value in zero_supports.values()),
            "file_sha256": inputs["source_hashes"],
        },
        "embedding": embedding_manifest,
        "protocol": {
            "top_k_open_budget": TOP_K,
            "centroid_count": CENTROID_COUNT,
            "centroids_routed_per_query": ROUTE_CENTROIDS,
            "centroid_seed_count": SEED_COUNT,
            "centroid_seed_arm": "top 10 of the 32 top-ranked documents across four routed centroid clusters",
            "centroid_seed_arm": "top 10 of the 32 top-ranked documents across four routed centroid clusters",
            "graph_degree": GRAPH_DEGREE,
            "graph_steps": GRAPH_STEPS,
            "graph_frontier_cap": FRONTIER_CAP,
            "graph_edge_budget": EDGE_BUDGET,
            "dense_candidate_union_k": DENSE_CANDIDATES,
            "rare_sparse_candidate_union_k": SPARSE_CANDIDATES,
            "maximum_document_frequency_for_sparse_edges": MAX_TERM_POSTINGS,
            "graph_edge_score": "0.5 centered cosine + 0.5 normalized rare-IDF token cosine",
            "graph_weight_temperature": GRAPH_TEMPERATURE,
            "degree_matched_shuffles": SHUFFLE_REPLICATES,
            "accepted_double_edge_swaps_per_shuffle": swaps_per_graph,
            "bm25": {"k1": bm25.k1, "b": bm25.b, "tokenizer": "Unicode word runs, case-folded"},
            "rrf_k": 60,
            "iterative_feedback": {
                "initial_fused_results": 5,
                "feedback_text_source": (
                    "per-task OpenLedger verified source bytes"
                    if feedback_opener is not None
                    else "cached BM25 tokens_by_document rows from the corpus index"
                ),
                "expansion_terms": 3,
                "query_vector_feedback_weight": 0.25,
                "bm25_feedback_term_weight": 0.5,
                "final_fusion": "RRF over initial and expanded dense/BM25 rankings",
            },
            "transport": {"alpha": 0.45, "steps": GRAPH_STEPS, "partial_results_allowed": False},
            "parameters_used_qrels": False,
            "bm25_zero_match_padding_queries": bm25_padding_query_count,
            "bootstrap": {"replicates": BOOTSTRAP_REPLICATES, "seed": BOOTSTRAP_SEED},
        },
        "graph": graph_stats,
        "centroid_index": {
            "clusters": CENTROID_COUNT,
            "iterations": 12,
            "seed": seed,
            "build_seconds": centroid_build_seconds,
            "routed_candidate_count_mean": float(np.mean(centroid_candidate_sizes)),
            "routed_candidate_count_p95": float(np.quantile(centroid_candidate_sizes, 0.95)),
        },
        "shuffle": {
            "degree_preserving": True,
            "per_node_out_degree_preserved": True,
            "per_node_in_degree_preserved": True,
            "weight_multiset_preserved_within_each_source_row": True,
            "replicate_swap_stats": shuffle_build_stats,
            "build_seconds_mean": float(np.mean(shuffle_seconds)),
            "support_pair_adjacency_rate_mean": float(np.mean(shuffle_pair_edge_rates)),
            "support_pair_adjacency_rate_by_replicate": shuffle_pair_edge_rates,
            "zero_overlap_support_recall_micro_by_replicate": shuffle_zero_recall_by_replicate,
            "route_ms_per_query_mean_across_replicates": float(np.mean(shuffle_route_seconds) * 1000),
            "route_ms_per_query_p95_across_replicates": float(np.quantile(shuffle_route_seconds, 0.95) * 1000),
        },
        "arms": qualities,
        "graph_funnel_true": funnel_quality,
        "graph_funnel_degree_matched_shuffle_mean": shuffle_mean_funnel,
        "transport_true": _transport_summary(true_transports),
        "transport_degree_matched_shuffle_mean": {
            key: float(np.mean([summary[key] for summary in shuffled_transport_summaries]))
            for key in shuffled_transport_summaries[0]
            if isinstance(shuffled_transport_summaries[0][key], (int, float))
        },
        "work": work,
        "paired_query_bootstrap_contrasts": paired,
        "query_diagnostics": per_query_diagnostics,
        "verified_source_opens_total": total_opens,
        "all_arms_verified_opens_per_arm": query_open_count,
        "partial_transport_queries_total": int(
            _transport_summary(true_transports)["partial_queries"]
            + sum(summary["partial_queries"] for summary in shuffled_transport_summaries)
        ),
        "runtime_seconds_excluding_embedding": time.perf_counter() - started_all,
        "index_build_seconds": {
            "bm25": bm25_build_seconds,
            "sparse_signatures": sparse_build_seconds,
            "dense_candidates_and_true_graph": graph_stats["dense_candidate_seconds"]
            + graph_stats["edge_selection_seconds"],
            "centroid": centroid_build_seconds,
        },
        "open_counts_by_arm": {
            **open_counts,
            "degree_matched_shuffle_each": query_open_count,
            "degree_matched_shuffle_replicates": SHUFFLE_REPLICATES,
        },
        "source_open_audit": (
            source_pointer_auditor(query_ids, result_sets, shuffled_top_records)
            if source_pointer_auditor is not None else None
        ),
    }
