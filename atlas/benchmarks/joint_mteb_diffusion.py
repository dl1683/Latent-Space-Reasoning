"""Joint MTEB retrieval controls for the bounded Atlas transport primitive.

Builds query-blind exact kNN rows from the pinned Qwen vectors, then compares
centroid-seeded sparse diffusion with dense, BM25, RRF, and fixed two-pass
pseudo-relevance-feedback controls. All arms use the same source pin and open
10 verified records per query. This is a single-hop router ablation, not Gate 1.

Run:

    python -m atlas.benchmarks.joint_mteb_diffusion --output result.json
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import tempfile
import time
from typing import Any, Iterable

import numpy as np

from atlas.transport import Transport, diffuse, select_candidates
from atlas.benchmarks.joint_mteb_router import (
    DATASET_REVISIONS,
    Query,
    VerifiedSourceOpen,
    _load_joint_inputs,
    _metrics,
    _normalize_rows,
    _paired_comparison,
    _read_jsonl,
    _score_batch,
    _snapshot_path,
    _stratified_bootstrap_delta,
    _topk,
    _spherical_kmeans,
)


TOP_K = 10
SEED_COUNT = 32
GRAPH_DEGREE = 16
GRAPH_STEPS = 3
FRONTIER_CAP = 512
EDGE_BUDGET = FRONTIER_CAP * GRAPH_STEPS * GRAPH_DEGREE
ALPHA = 0.45
RRF_K = 60
RANK_CUTOFF = 64
PRF_TOP_DOCUMENTS = 5
PRF_EXPANSION_TERMS = 3
PRF_DENSE_MIX = 0.25
PRF_BM25_TERM_WEIGHT = 0.5
RBF_FEATURES = 32
PROJECTION_DIM = 128
TARGET_LEAF_SIZE = 64
PARENT_FANOUT = 16
ROUTE_PARENTS = 4
ROUTE_LEAVES = 4
TOKEN_PATTERN = re.compile(r"[\w]+", flags=re.UNICODE)


def _tokens(text: str) -> list[str]:
    return [match.group(0).casefold() for match in TOKEN_PATTERN.finditer(text)]


def _record_text(record: dict[str, Any]) -> str:
    parts = []
    for field in ("title", "text", "body"):
        value = record.get(field)
        if isinstance(value, str) and value:
            parts.append(value)
    return "\n".join(parts)


def _read_texts(document_keys: list[str], query_keys: set[str], hub_cache: Path):
    documents: list[str] = []
    queries: dict[str, str] = {}
    for dataset in DATASET_REVISIONS:
        snapshot = _snapshot_path(hub_cache, dataset)
        corpus = {
            str(record["_id"]): _record_text(record)
            for record, _, _, _ in _read_jsonl(snapshot / "corpus.jsonl")
        }
        for key in document_keys:
            prefix, doc_id = key.split("/", 1)
            if prefix == dataset:
                documents.append(corpus[doc_id])
        for record, _, _, _ in _read_jsonl(snapshot / "queries.jsonl"):
            key = f"{dataset}/{record['_id']}"
            if key in query_keys:
                queries[key] = _record_text(record)
    if len(documents) != len(document_keys):
        raise AssertionError("document text order does not match the pinned vector order")
    if set(queries) != query_keys:
        raise AssertionError("query text IDs do not match the evaluable query vectors")
    return documents, queries


@dataclass
class BM25Index:
    tokens_by_document: list[list[str]]
    lengths: np.ndarray
    average_length: float
    postings: dict[str, tuple[np.ndarray, np.ndarray]]
    idf: dict[str, float]
    k1: float = 1.2
    b: float = 0.75

    @classmethod
    def build(cls, document_texts: list[str]) -> "BM25Index":
        token_rows = [_tokens(text) for text in document_texts]
        lengths = np.asarray([len(row) for row in token_rows], dtype=np.float32)
        average_length = float(np.mean(lengths)) if len(lengths) else 0.0
        raw_postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for document_id, row in enumerate(token_rows):
            for token, frequency in Counter(row).items():
                raw_postings[token].append((document_id, frequency))
        count = len(document_texts)
        postings: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        idf: dict[str, float] = {}
        for token, rows in raw_postings.items():
            doc_ids = np.fromiter((row[0] for row in rows), dtype=np.int32)
            frequencies = np.fromiter((row[1] for row in rows), dtype=np.float32)
            df = len(rows)
            postings[token] = (doc_ids, frequencies)
            idf[token] = math.log1p((count - df + 0.5) / (df + 0.5))
        return cls(token_rows, lengths, average_length, postings, idf)

    def score(
        self,
        query_tokens: Iterable[str],
        *,
        extra_terms: Iterable[str] = (),
        extra_weight: float = PRF_BM25_TERM_WEIGHT,
    ) -> tuple[np.ndarray, int]:
        if extra_weight < 0:
            raise ValueError("extra_weight must be nonnegative")
        weighted_terms = Counter(query_tokens)
        for token in extra_terms:
            weighted_terms[token] += extra_weight
        scores = np.zeros(self.lengths.size, dtype=np.float32)
        posting_rows_touched = 0
        for token, query_weight in weighted_terms.items():
            posting = self.postings.get(token)
            if posting is None:
                continue
            doc_ids, frequencies = posting
            posting_rows_touched += int(doc_ids.size)
            denominator = frequencies + self.k1 * (
                1.0 - self.b + self.b * self.lengths[doc_ids] / max(self.average_length, 1.0)
            )
            scores[doc_ids] += (
                query_weight
                * self.idf[token]
                * frequencies
                * (self.k1 + 1.0)
                / denominator
            )
        return scores, posting_rows_touched


def _rank_positive(scores: np.ndarray, k: int) -> np.ndarray:
    matched = np.flatnonzero(scores > 0)
    if matched.size == 0:
        return np.empty(0, dtype=np.int32)
    return matched[_topk(scores[matched], min(k, matched.size))].astype(np.int32)


def _rrf(
    rankings: Iterable[Iterable[int]], *, k: int = RRF_K
) -> tuple[list[int], dict[int, float]]:
    scores: dict[int, float] = defaultdict(float)
    for ranking in rankings:
        for rank, document_id in enumerate(ranking, start=1):
            scores[int(document_id)] += 1.0 / (k + rank)
    order = sorted(scores, key=lambda document_id: (-scores[document_id], document_id))
    return order, dict(scores)


def _deterministic_topk(values: np.ndarray, k: int) -> np.ndarray:
    """Exact score-descending, ID-ascending top-k with cutoff tie handling."""
    k = min(max(1, k), values.size)
    threshold = np.partition(values, values.size - k)[values.size - k]
    above = np.flatnonzero(values > threshold)
    ties = np.flatnonzero(values == threshold)
    selected = np.concatenate((above, ties[: k - above.size]))
    return selected[np.lexsort((selected, -values[selected]))]


def _build_knn_graph(
    vectors: np.ndarray,
    domains: np.ndarray,
    *,
    degree: int = GRAPH_DEGREE,
    block_rows: int = 512,
    temperature: float = 0.10,
) -> tuple[dict[int, dict[int, float]], dict[str, Any]]:
    """Build exact directed cosine kNN with bounded scratch memory."""
    if vectors.ndim != 2 or domains.shape != (vectors.shape[0],):
        raise ValueError("vectors and domain labels disagree")
    count, dimension = vectors.shape
    if count <= degree or block_rows <= 0 or temperature <= 0:
        raise ValueError("invalid kNN configuration")
    rows: dict[int, dict[int, float]] = {}
    cross_domain = edge_count = 0
    cosine_sum = 0.0
    started = time.perf_counter()
    for start in range(0, count, block_rows):
        end = min(start + block_rows, count)
        similarities = vectors[start:end] @ vectors.T
        for local_row, row_id in enumerate(range(start, end)):
            scores = similarities[local_row]
            scores[row_id] = -np.inf
            neighbor_ids = _deterministic_topk(scores, degree)
            neighbor_scores = scores[neighbor_ids].astype(np.float64)
            weights = np.exp((neighbor_scores - float(neighbor_scores.max())) / temperature)
            rows[row_id] = {
                int(neighbor): float(weight)
                for neighbor, weight in zip(neighbor_ids, weights)
            }
            cross_domain += int(np.count_nonzero(domains[neighbor_ids] != domains[row_id]))
            cosine_sum += float(neighbor_scores.sum())
            edge_count += int(neighbor_ids.size)
        del similarities
    if len(rows) != count or any(len(row) != degree for row in rows.values()):
        raise AssertionError("kNN graph has an unexpected row degree")
    packed_csr_bytes = count * degree * 8 + (count + 1) * 8
    return rows, {
        "nodes": count,
        "dimension": dimension,
        "edges": edge_count,
        "degree_min": min(map(len, rows.values())),
        "degree_max": max(map(len, rows.values())),
        "mean_edge_cosine": cosine_sum / edge_count,
        "cross_domain_edge_fraction": cross_domain / edge_count,
        "packed_csr_float32_weight_uint32_id_bytes": packed_csr_bytes,
        "exact_pairwise_cosines": count * (count - 1),
        "build_seconds": time.perf_counter() - started,
        "scratch_block_rows": block_rows,
        "weight": "exp((cosine - row_max_cosine) / 0.10)",
    }


def _hierarchy_candidates(
    q_projected: np.ndarray,
    parent_centers: np.ndarray,
    leaf_centers: np.ndarray,
    leaf_parent: np.ndarray,
    leaf_assignment: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    parent_order = _topk(parent_centers @ q_projected, ROUTE_PARENTS)
    leaves_by_parent: dict[int, list[int]] = defaultdict(list)
    for leaf, parent in enumerate(leaf_parent):
        leaves_by_parent[int(parent)].append(leaf)
    candidate_leaf_ids = [
        leaf for parent in parent_order for leaf in leaves_by_parent[int(parent)]
    ]
    selected_local = _topk(
        leaf_centers[candidate_leaf_ids] @ q_projected,
        min(ROUTE_LEAVES, len(candidate_leaf_ids)),
    )
    selected_leaves = [candidate_leaf_ids[int(index)] for index in selected_local]
    candidate_ids = np.concatenate(
        [np.flatnonzero(leaf_assignment == leaf) for leaf in selected_leaves]
    ).astype(np.int32)
    return candidate_ids, _topk(
        leaf_centers[candidate_leaf_ids] @ q_projected,
        min(ROUTE_LEAVES, len(candidate_leaf_ids)),
    )


def _seed_weights(ids: np.ndarray, scores: np.ndarray, temperature: float = 0.05):
    values = scores[ids].astype(np.float64)
    weights = np.exp((values - values.max()) / temperature)
    return {int(document_id): float(weight) for document_id, weight in zip(ids, weights)}


def _transport_stats(results: list[Transport]) -> dict[str, Any]:
    partial_count = int(sum(result.partial for result in results))
    return {
        "queries": len(results),
        "partial_queries": partial_count,
        "stop_reasons": {"edge_budget": partial_count} if partial_count else {},
        "edges_examined_total": int(sum(result.edges_examined for result in results)),
        "edges_examined_mean": float(np.mean([result.edges_examined for result in results])),
        "edges_examined_p95": float(np.quantile([result.edges_examined for result in results], 0.95)),
        "expanded_rows_total": int(sum(result.expanded_rows for result in results)),
        "frontier_rows_mean": float(np.mean([len(result.frontier) for result in results])),
        "frontier_rows_p95": float(np.quantile([len(result.frontier) for result in results], 0.95)),
        "peak_reached_max": int(max(len(result.reached) for result in results)),
        "peak_reached_mean": float(np.mean([len(result.reached) for result in results])),
        "steps_completed_min": int(min(len(result.dropped_mass) for result in results)),
        "steps_completed_max": int(max(len(result.dropped_mass) for result in results)),
        "edge_budget": EDGE_BUDGET,
        "max_row_degree": GRAPH_DEGREE,
    }


def run(cache_dir: Path, hub_cache: Path, *, seed: int = 481516) -> dict[str, Any]:
    load_started = time.perf_counter()
    loaded, queries = _load_joint_inputs(cache_dir, hub_cache)
    receipt = loaded["receipt"]
    docs = loaded["vectors"]
    document_keys = receipt.pop("_document_keys")
    document_pointers = receipt.pop("_document_pointers")
    corpus_paths = receipt.pop("_corpus_paths")
    query_keys = {query.key for query in queries}
    document_count = len(document_keys)
    query_count = len(queries)
    load_seconds = time.perf_counter() - load_started

    domain_names = np.asarray([key.split("/", 1)[0] for key in document_keys])
    document_texts, query_text_by_key = _read_texts(document_keys, query_keys, hub_cache)

    rng = np.random.default_rng(seed)
    random_basis = rng.standard_normal((docs.shape[1], PROJECTION_DIM)).astype(np.float32)
    random_basis, _ = np.linalg.qr(random_basis, mode="reduced")
    projected_docs = _normalize_rows(docs @ random_basis).astype(np.float32)
    query_matrix = np.stack([query.vector for query in queries])
    projected_queries = _normalize_rows(query_matrix @ random_basis).astype(np.float32)

    layout_started = time.perf_counter()
    leaf_count = max(1, int(np.ceil(document_count / TARGET_LEAF_SIZE)))
    leaf_assignment, leaf_centers = _spherical_kmeans(
        projected_docs, leaf_count, seed=seed + 1
    )
    parent_count = max(1, int(np.ceil(leaf_centers.shape[0] / PARENT_FANOUT)))
    leaf_parent, parent_centers = _spherical_kmeans(
        leaf_centers, parent_count, seed=seed + 2
    )
    layout_seconds = time.perf_counter() - layout_started

    bm25_started = time.perf_counter()
    bm25 = BM25Index.build(document_texts)
    bm25_build_seconds = time.perf_counter() - bm25_started

    graph_full, graph_full_receipt = _build_knn_graph(docs, domain_names)
    graph_projected, graph_projected_receipt = _build_knn_graph(
        projected_docs, domain_names
    )
    edge_overlap = float(
        np.mean(
            [
                len(set(graph_full[index]).intersection(graph_projected[index]))
                / GRAPH_DEGREE
                for index in range(document_count)
            ]
        )
    )
    active = frozenset(range(document_count))

    method_names = (
        "joint_dense_qwen1024",
        "flat_random_projection128",
        "hierarchical_centroid128",
        "joint_bm25",
        "dense_bm25_rrf",
        "iterative_hybrid_prf",
        "graph_qwen1024_seeded_centroid",
        "graph_qwen1024_seeded_centroid_quota2",
        "graph_projected128_seeded_centroid",
        "graph_qwen1024_seeded_rrf",
    )
    predictions: dict[str, list[np.ndarray]] = {name: [] for name in method_names}
    candidate_sizes: dict[str, list[int]] = {name: [] for name in method_names}
    pool_recalls: dict[str, list[float]] = {name: [] for name in method_names}
    route_seconds: dict[str, float] = {name: 0.0 for name in method_names}
    transport_results: dict[str, list[Transport]] = {
        "graph_qwen1024_seeded_centroid": [],
        "graph_qwen1024_seeded_centroid_quota2": [],
        "graph_projected128_seeded_centroid": [],
        "graph_qwen1024_seeded_rrf": [],
    }
    posting_rows_touched = []
    initial_bm25_postings = []
    expanded_bm25_postings = []
    seed_candidate_rows = []
    bm25_fallback_counts = []
    bm25_backfill_dense_seconds = 0.0

    for query_index, query in enumerate(queries):
        q_full = query.vector
        q_projected = projected_queries[query_index]
        relevant = query.relevant
        relevant_ids = set(relevant)
        original_dense_started = time.perf_counter()
        dense_scores = docs @ q_full
        dense_order = _topk(dense_scores, min(RANK_CUTOFF, document_count)).astype(np.int32)
        dense_query_seconds = time.perf_counter() - original_dense_started
        route_seconds["joint_dense_qwen1024"] += dense_query_seconds
        predictions["joint_dense_qwen1024"].append(dense_order[:TOP_K])
        candidate_sizes["joint_dense_qwen1024"].append(document_count)
        pool_recalls["joint_dense_qwen1024"].append(1.0)

        projected_started = time.perf_counter()
        projected_scores = projected_docs @ q_projected
        projected_order = _topk(projected_scores, RANK_CUTOFF).astype(np.int32)
        route_seconds["flat_random_projection128"] += time.perf_counter() - projected_started
        predictions["flat_random_projection128"].append(projected_order[:TOP_K])
        candidate_sizes["flat_random_projection128"].append(document_count)
        pool_recalls["flat_random_projection128"].append(1.0)

        hierarchy_started = time.perf_counter()
        candidate_ids, _ = _hierarchy_candidates(
            q_projected,
            parent_centers,
            leaf_centers,
            leaf_parent,
            leaf_assignment,
        )
        centroid_scores = projected_docs[candidate_ids] @ q_projected
        centroid_order = _topk(centroid_scores, TOP_K)
        centroid_top = candidate_ids[centroid_order]
        hierarchy_seconds = time.perf_counter() - hierarchy_started
        route_seconds["hierarchical_centroid128"] += hierarchy_seconds
        predictions["hierarchical_centroid128"].append(centroid_top.astype(np.int32))
        candidate_sizes["hierarchical_centroid128"].append(int(candidate_ids.size))
        pool_recalls["hierarchical_centroid128"].append(
            len(relevant_ids.intersection(map(int, candidate_ids))) / len(relevant_ids)
        )
        seed_ids = candidate_ids[_topk(centroid_scores, min(SEED_COUNT, candidate_ids.size))]
        dense_seed_scores = np.zeros(document_count, dtype=np.float32)
        dense_seed_scores[candidate_ids] = centroid_scores
        dense_seed_weights = _seed_weights(seed_ids, dense_seed_scores)
        seed_set = set(map(int, seed_ids))
        seed_candidate_rows.append(int(candidate_ids.size))

        bm25_started = time.perf_counter()
        text_tokens = _tokens(query_text_by_key[query.key])
        bm25_scores, touched = bm25.score(text_tokens)
        bm25_order = _rank_positive(bm25_scores, RANK_CUTOFF)
        bm25_query_seconds = time.perf_counter() - bm25_started
        posting_rows_touched.append(touched)
        initial_bm25_postings.append(touched)
        route_seconds["joint_bm25"] += bm25_query_seconds
        bm25_pool = bm25_order[:RANK_CUTOFF]
        bm25_top = bm25_order[:TOP_K]
        bm25_pool_ids = set(map(int, bm25_pool))
        bm25_fallback = [int(index) for index in dense_order if int(index) not in bm25_pool_ids]
        bm25_result = list(map(int, bm25_top))
        for index in bm25_fallback:
            if len(bm25_result) >= TOP_K:
                break
            if index not in bm25_result:
                bm25_result.append(index)
        bm25_backfill = bm25_fallback[: max(0, TOP_K - len(bm25_top))]
        bm25_fallback_counts.append(len(bm25_backfill))
        if bm25_backfill:
            bm25_backfill_dense_seconds += dense_query_seconds
            route_seconds["joint_bm25"] += dense_query_seconds
        bm25_pool_set = bm25_pool_ids | set(bm25_backfill)
        predictions["joint_bm25"].append(np.asarray(bm25_result[:TOP_K], dtype=np.int32))
        candidate_sizes["joint_bm25"].append(len(bm25_pool_set))
        pool_recalls["joint_bm25"].append(
            len(relevant_ids.intersection(bm25_pool_set)) / len(relevant_ids)
        )

        rrf_started = time.perf_counter()
        initial_rrf_order, initial_rrf_scores = _rrf((dense_order, bm25_order))
        initial_rrf_pool = np.asarray(initial_rrf_order[:RANK_CUTOFF], dtype=np.int32)
        predictions["dense_bm25_rrf"].append(initial_rrf_pool[:TOP_K])
        candidate_sizes["dense_bm25_rrf"].append(int(initial_rrf_pool.size))
        pool_recalls["dense_bm25_rrf"].append(
            len(relevant_ids.intersection(map(int, initial_rrf_pool))) / len(relevant_ids)
        )
        rrf_fusion_seconds = time.perf_counter() - rrf_started
        route_seconds["dense_bm25_rrf"] += (
            dense_query_seconds + bm25_query_seconds + rrf_fusion_seconds
        )

        # Two-pass, fixed-parameter PRF: expand from the top five initial RRF
        # results, then fuse first- and second-pass dense/BM25 rankings.
        prf_started = time.perf_counter()
        feedback_docs = initial_rrf_order[:PRF_TOP_DOCUMENTS]
        feedback_query_vector = _normalize_rows(
            (q_full + PRF_DENSE_MIX * np.mean(docs[feedback_docs], axis=0))[None, :]
        )[0]
        expanded_dense_scores = docs @ feedback_query_vector
        expanded_dense_order = _topk(
            expanded_dense_scores, RANK_CUTOFF
        ).astype(np.int32)
        query_term_set = set(text_tokens)
        term_counts: Counter[str] = Counter()
        for document_id in feedback_docs:
            term_counts.update(set(bm25.tokens_by_document[document_id]))
        expansion_terms = [
            token
            for token, _ in sorted(
                term_counts.items(),
                key=lambda pair: (-bm25.idf.get(pair[0], 0.0) * pair[1], pair[0]),
            )
            if token not in query_term_set and token in bm25.idf
        ][:PRF_EXPANSION_TERMS]
        expanded_bm25_scores, expanded_touched = bm25.score(
            text_tokens,
            extra_terms=expansion_terms,
            extra_weight=PRF_BM25_TERM_WEIGHT,
        )
        posting_rows_touched[-1] += expanded_touched
        expanded_bm25_postings.append(expanded_touched)
        expanded_bm25_order = _rank_positive(expanded_bm25_scores, RANK_CUTOFF)
        hybrid_order, _ = _rrf(
            (dense_order, bm25_order, expanded_dense_order, expanded_bm25_order)
        )
        hybrid_pool = np.asarray(hybrid_order[: 4 * RANK_CUTOFF], dtype=np.int32)
        predictions["iterative_hybrid_prf"].append(hybrid_pool[:TOP_K])
        candidate_sizes["iterative_hybrid_prf"].append(int(hybrid_pool.size))
        pool_recalls["iterative_hybrid_prf"].append(
            len(relevant_ids.intersection(map(int, hybrid_pool))) / len(relevant_ids)
        )
        prf_extra_seconds = time.perf_counter() - prf_started
        route_seconds["iterative_hybrid_prf"] += (
            dense_query_seconds
            + bm25_query_seconds
            + rrf_fusion_seconds
            + prf_extra_seconds
        )

        def apply_graph(
            graph: dict[int, dict[int, float]],
            seeds: dict[int, float],
            name: str,
            *,
            quota: int = 0,
            final_rrf: bool = False,
            upstream_seconds: float = 0.0,
        ):
            started = time.perf_counter()
            result = diffuse(
                seeds,
                graph,
                active,
                alpha=ALPHA,
                steps=GRAPH_STEPS,
                cap=FRONTIER_CAP,
                max_degree=GRAPH_DEGREE,
                edge_budget=EDGE_BUDGET,
            )
            transport_results[name].append(result)
            if result.partial:
                raise RuntimeError("cannot score a partial diffusion frontier")
            frontier_ids = np.asarray([index for index, _ in result.frontier], dtype=np.int32)
            if final_rrf:
                graph_rank = {int(index): rank for rank, index in enumerate(frontier_ids, start=1)}
                dense_rank = {int(index): rank for rank, index in enumerate(dense_order, start=1)}
                bm25_rank = {int(index): rank for rank, index in enumerate(bm25_order, start=1)}
                final_scores = np.asarray(
                    [
                        (
                            1.0 / (RRF_K + dense_rank[int(index)])
                            if int(index) in dense_rank
                            else 0.0
                        )
                        + (
                            1.0 / (RRF_K + bm25_rank[int(index)])
                            if int(index) in bm25_rank
                            else 0.0
                        )
                        + 1.0 / (RRF_K + graph_rank[int(index)])
                        for index in frontier_ids
                    ],
                    dtype=np.float64,
                )
                selected = frontier_ids[_topk(final_scores, min(TOP_K, len(frontier_ids)))]
            else:
                direct = {
                    int(index): float(score)
                    for index, score in zip(frontier_ids, projected_docs[frontier_ids] @ q_projected)
                }
                selected = np.asarray(
                    select_candidates(
                        result,
                        direct,
                        set(seeds),
                        budget=TOP_K,
                        transport_quota=quota,
                    ),
                    dtype=np.int32,
                )
            predictions[name].append(selected)
            candidate_sizes[name].append(int(frontier_ids.size))
            pool_recalls[name].append(
                len(relevant_ids.intersection(map(int, frontier_ids))) / len(relevant_ids)
            )
            route_seconds[name] += upstream_seconds + time.perf_counter() - started

        apply_graph(
            graph_full,
            dense_seed_weights,
            "graph_qwen1024_seeded_centroid",
            upstream_seconds=hierarchy_seconds,
        )
        apply_graph(
            graph_full,
            dense_seed_weights,
            "graph_qwen1024_seeded_centroid_quota2",
            quota=2,
            upstream_seconds=hierarchy_seconds,
        )
        apply_graph(
            graph_projected,
            dense_seed_weights,
            "graph_projected128_seeded_centroid",
            upstream_seconds=hierarchy_seconds,
        )

        hybrid_seeds_order = initial_rrf_order[:SEED_COUNT]
        hybrid_seed_weights = {
            int(index): float(initial_rrf_scores[index]) for index in hybrid_seeds_order
        }
        apply_graph(
            graph_full,
            hybrid_seed_weights,
            "graph_qwen1024_seeded_rrf",
            final_rrf=True,
            upstream_seconds=(
                dense_query_seconds + bm25_query_seconds + rrf_fusion_seconds
            ),
        )

    expected_file_hashes = {
        dataset: receipt["datasets"][dataset]["corpus_sha256"]
        for dataset in DATASET_REVISIONS
    }
    results: dict[str, Any] = {}
    with VerifiedSourceOpen(corpus_paths, expected_file_hashes, document_pointers) as source:
        for name in method_names:
            results[name] = _score_batch(
                predictions[name],
                candidate_sizes[name],
                pool_recalls[name],
                queries,
                source.open,
                document_keys,
                k=TOP_K,
            )
            results[name]["query_route_seconds"] = route_seconds[name]
            results[name]["query_route_ms_per_query"] = 1000.0 * route_seconds[name] / query_count
        source.verify_source_heads()

    contrasts = {
        "graph_qwen1024_seeded_centroid_minus_centroid": _paired_comparison(
            predictions["graph_qwen1024_seeded_centroid"],
            predictions["hierarchical_centroid128"],
            queries,
            seed=seed + 100,
        ),
        "graph_projected128_seeded_centroid_minus_centroid": _paired_comparison(
            predictions["graph_projected128_seeded_centroid"],
            predictions["hierarchical_centroid128"],
            queries,
            seed=seed + 200,
        ),
        "graph_qwen1024_seeded_centroid_minus_flat_projection": _paired_comparison(
            predictions["graph_qwen1024_seeded_centroid"],
            predictions["flat_random_projection128"],
            queries,
            seed=seed + 250,
        ),
        "graph_projected128_minus_graph_qwen1024": _paired_comparison(
            predictions["graph_projected128_seeded_centroid"],
            predictions["graph_qwen1024_seeded_centroid"],
            queries,
            seed=seed + 275,
        ),
        "graph_qwen1024_quota2_minus_quota0": _paired_comparison(
            predictions["graph_qwen1024_seeded_centroid_quota2"],
            predictions["graph_qwen1024_seeded_centroid"],
            queries,
            seed=seed + 300,
        ),
        "graph_qwen1024_seeded_rrf_minus_rrf": _paired_comparison(
            predictions["graph_qwen1024_seeded_rrf"],
            predictions["dense_bm25_rrf"],
            queries,
            seed=seed + 400,
        ),
        "iterative_hybrid_prf_minus_rrf": _paired_comparison(
            predictions["iterative_hybrid_prf"],
            predictions["dense_bm25_rrf"],
            queries,
            seed=seed + 500,
        ),
        "graph_seeded_rrf_minus_iterative_hybrid_prf": _paired_comparison(
            predictions["graph_qwen1024_seeded_rrf"],
            predictions["iterative_hybrid_prf"],
            queries,
            seed=seed + 550,
        ),
    }
    for name, left, right, bootstrap_seed in (
        (
            "graph_qwen1024_seeded_centroid_minus_centroid",
            "graph_qwen1024_seeded_centroid",
            "hierarchical_centroid128",
            seed + 600,
        ),
        (
            "graph_projected128_seeded_centroid_minus_centroid",
            "graph_projected128_seeded_centroid",
            "hierarchical_centroid128",
            seed + 700,
        ),
        (
            "graph_qwen1024_seeded_rrf_minus_rrf",
            "graph_qwen1024_seeded_rrf",
            "dense_bm25_rrf",
            seed + 800,
        ),
        (
            "graph_seeded_rrf_minus_iterative_hybrid_prf",
            "graph_qwen1024_seeded_rrf",
            "iterative_hybrid_prf",
            seed + 850,
        ),
    ):
        contrasts[name]["candidate_pool_recall"] = _stratified_bootstrap_delta(
            np.asarray(pool_recalls[left]),
            np.asarray(pool_recalls[right]),
            queries,
            seed=bootstrap_seed,
        )

    mean_frontier = {
        name: float(np.mean(candidate_sizes[name])) for name in candidate_sizes
    }
    mean_seed_rows = float(np.mean(seed_candidate_rows))
    mean_initial_postings = float(np.mean(initial_bm25_postings))
    mean_expanded_postings = float(np.mean(expanded_bm25_postings))
    backfill_fraction = float(np.mean(np.asarray(bm25_fallback_counts) > 0))
    mean_transport_edges = {
        name: float(np.mean([row.edges_examined for row in rows]))
        for name, rows in transport_results.items()
    }
    route_work = {
        "joint_dense_qwen1024": {
            "unit_vector_score_evaluations_mean": document_count,
            "unit_vector_dimension": int(docs.shape[1]),
        },
        "flat_random_projection128": {
            "unit_vector_score_evaluations_mean": document_count,
            "unit_vector_dimension": PROJECTION_DIM,
        },
        "hierarchical_centroid128": {
            "unit_vector_score_evaluations_mean": mean_seed_rows,
            "unit_vector_dimension": PROJECTION_DIM,
        },
        "joint_bm25": {
            "posting_entries_touched_mean": mean_initial_postings,
            "dense_backfill_fraction": backfill_fraction,
            "dense_backfill_vector_rows_mean": document_count * backfill_fraction,
        },
        "dense_bm25_rrf": {
            "unit_vector_score_evaluations_mean": document_count,
            "unit_vector_dimension": int(docs.shape[1]),
            "posting_entries_touched_mean": mean_initial_postings,
        },
        "iterative_hybrid_prf": {
            "unit_vector_score_evaluations_mean": 2 * document_count,
            "unit_vector_dimension": int(docs.shape[1]),
            "posting_entries_touched_mean": mean_initial_postings + mean_expanded_postings,
        },
        "graph_qwen1024_seeded_centroid": {
            "projected_unit_vector_score_evaluations_mean": (
                mean_seed_rows + mean_frontier["graph_qwen1024_seeded_centroid"]
            ),
            "transport_edges_examined_mean": mean_transport_edges[
                "graph_qwen1024_seeded_centroid"
            ],
        },
        "graph_qwen1024_seeded_centroid_quota2": {
            "projected_unit_vector_score_evaluations_mean": (
                mean_seed_rows + mean_frontier["graph_qwen1024_seeded_centroid_quota2"]
            ),
            "transport_edges_examined_mean": mean_transport_edges[
                "graph_qwen1024_seeded_centroid_quota2"
            ],
        },
        "graph_projected128_seeded_centroid": {
            "projected_unit_vector_score_evaluations_mean": (
                mean_seed_rows + mean_frontier["graph_projected128_seeded_centroid"]
            ),
            "transport_edges_examined_mean": mean_transport_edges[
                "graph_projected128_seeded_centroid"
            ],
        },
        "graph_qwen1024_seeded_rrf": {
            "unit_vector_score_evaluations_mean": document_count,
            "unit_vector_dimension": int(docs.shape[1]),
            "posting_entries_touched_mean": mean_initial_postings,
            "transport_edges_examined_mean": mean_transport_edges[
                "graph_qwen1024_seeded_rrf"
            ],
        },
    }

    return {
        "schema": "atlas-m1-joint-mteb-bounded-diffusion-pilot-v1",
        "scope": (
            "One pinned joint three-domain index. Exact query-blind kNN graphs "
            "are seeded through the fixed 128d hierarchy and compared with dense, "
            "BM25, RRF, and two-pass pseudo-relevance feedback controls."
        ),
        "pin": receipt,
        "config": {
            "seed": seed,
            "projection_dim": PROJECTION_DIM,
            "graph_degree": GRAPH_DEGREE,
            "graph_steps": GRAPH_STEPS,
            "frontier_cap": FRONTIER_CAP,
            "transport_edge_budget": EDGE_BUDGET,
            "transport_max_row_degree": GRAPH_DEGREE,
            "seed_count": SEED_COUNT,
            "alpha": ALPHA,
            "source_opens_per_query": TOP_K,
            "bm25": {"k1": 1.2, "b": 0.75, "tokenizer": "Unicode word runs, case-folded"},
            "rrf_k": RRF_K,
            "rank_cutoff": RANK_CUTOFF,
            "prf": {
                "passes": 2,
                "feedback_documents": PRF_TOP_DOCUMENTS,
                "added_terms": PRF_EXPANSION_TERMS,
                "dense_feedback_mix": PRF_DENSE_MIX,
                "bm25_feedback_term_weight": PRF_BM25_TERM_WEIGHT,
            },
            "settings_selected_using_qrels": False,
        },
        "graph_indexes": {
            "qwen1024": graph_full_receipt,
            "random_projection128": graph_projected_receipt,
            "mean_directed_neighbor_overlap_fraction": edge_overlap,
        },
        "transport": {
            name: _transport_stats(rows) for name, rows in transport_results.items()
        },
        "index_timing_seconds": {
            "load_vectors_and_pinned_qrels": load_seconds,
            "projection_and_hierarchy": layout_seconds,
            "joint_bm25_build": bm25_build_seconds,
            "exact_qwen1024_knn_build": graph_full_receipt["build_seconds"],
            "exact_projected128_knn_build": graph_projected_receipt["build_seconds"],
        },
        "posting_rows_touched": {
            "total": int(sum(posting_rows_touched)),
            "mean_per_query_including_prf_pass": float(np.mean(posting_rows_touched)),
            "p95_per_query_including_prf_pass": float(np.quantile(posting_rows_touched, 0.95)),
        },
        "bm25_dense_backfill_queries": {
            "queries_with_any_backfill": int(sum(count > 0 for count in bm25_fallback_counts)),
            "backfilled_pointers_total": int(sum(bm25_fallback_counts)),
            "max_backfill_per_query": int(max(bm25_fallback_counts, default=0)),
            "dense_scan_seconds_charged": bm25_backfill_dense_seconds,
            "dense_scan_ms_per_query_amortized": 1000.0 * bm25_backfill_dense_seconds / query_count,
        },
        "seed_route_candidate_rows": {
            "mean": float(np.mean(seed_candidate_rows)),
            "p95": float(np.quantile(seed_candidate_rows, 0.95)),
        },
        "query_work": route_work,
        "results": results,
        "paired_stratified_bootstrap_contrasts": contrasts,
        "limits": [
            "This is single-hop MTEB retrieval, not complete multi-hop support or zero-overlap bridge recall.",
            "Graph rows are exact semantic kNN over cached Qwen vectors; no lexical or adjacent-window edges are included.",
            "The 128d projection is seeded random, not a learned low-rank joint embedding.",
            "BM25 uses a deliberately simple Unicode word tokenizer without stemming or stop-word removal.",
            "The two-pass feedback control is a fixed pseudo-relevance expansion recipe, not an exhaustive hybrid-retrieval search.",
            "No reader, persistence/restart, atomic manifest publication, or online source updates are measured.",
        ],
        "environment": {
            "python": __import__("platform").python_version(),
            "platform": __import__("platform").platform(),
            "numpy": np.__version__,
            "logical_cpu_count": __import__("os").cpu_count(),
            "openblas_threads_requested": __import__("os").environ.get(
                "OPENBLAS_NUM_THREADS"
            ),
            "gpu_used": False,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(tempfile.gettempdir()) / "lsr_joint_corpus_v1",
    )
    parser.add_argument(
        "--hub-cache",
        type=Path,
        default=Path.home() / ".cache" / "huggingface" / "hub",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = run(args.cache_dir, args.hub_cache)
    rendered = json.dumps(result, indent=2, sort_keys=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
        print(
            json.dumps(
                {
                    "output": str(args.output),
                    "schema": result["schema"],
                    "pin_id": result["pin"].get("pin_id"),
                    "results": {
                        name: {
                            "metrics_macro_query": row["metrics_macro_query"],
                            "candidate_rows_mean": row["candidate_rows_mean"],
                            "query_route_ms_per_query": row["query_route_ms_per_query"],
                        }
                        for name, row in result["results"].items()
                    },
                    "transport": result["transport"],
                },
                indent=2,
                sort_keys=True,
            )
        )
    else:
        print(rendered)


if __name__ == "__main__":
    main()
