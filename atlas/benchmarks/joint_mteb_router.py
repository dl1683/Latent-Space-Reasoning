"""Joint-corpus M1 router ablation over cached Qwen3/MTEB vectors.

Uses one mixed ArguAna + NFCorpus + SciFact corpus and each dataset's public
test qrels. The models are fixed and query blind: a random orthogonal value
projection, spherical k-means hierarchy, positive RBF anchors, and additive
moments. This is a CPU numeric/index experiment, not a reader or Gate 1 claim.

The vector caches and Hugging Face datasets must already exist locally. Run:

    python -m atlas.benchmarks.joint_mteb_router --output result.json
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
from typing import Any, Callable

import numpy as np

from atlas.moments import FixedPositiveRbfMap, MomentForest


DATASET_REVISIONS = {
    "arguana": "c22ab2a51041ffd869aaddef7af8d8215647e41a",
    "nfcorpus": "ec0fa4fe99da2ff19ca1214b7966684033a58814",
    "scifact": "d56462d0e63a25450459c4f213e49ffdb866f7f9",
}
EMBEDDER_REVISION = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
QUERY_INSTRUCTION = (
    "Instruct: Retrieve the passages that together provide evidence for answering the question.\n"
    "Query:"
)


@dataclass(frozen=True)
class Query:
    key: str
    dataset: str
    vector: np.ndarray
    relevant: dict[int, float]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_jsonl(path: Path) -> list[tuple[dict[str, Any], bytes, int, int]]:
    records: list[tuple[dict[str, Any], bytes, int, int]] = []
    with path.open("rb") as stream:
        for raw in stream:
            offset = stream.tell() - len(raw)
            line = raw.rstrip(b"\r\n")
            if line:
                records.append((json.loads(line), line, offset, len(raw)))
    return records


class VerifiedSourceOpen:
    """Resolve pointers to pinned JSONL byte records and verify each read."""

    def __init__(
        self,
        paths: dict[str, Path],
        expected_file_hashes: dict[str, str],
        pointers: dict[str, tuple[str, int, int, str]],
    ) -> None:
        self.paths = paths
        self.expected_file_hashes = expected_file_hashes
        self.pointers = pointers
        self._handles: dict[str, Any] = {}

    def __enter__(self) -> "VerifiedSourceOpen":
        self.verify_source_heads()
        self._handles = {dataset: path.open("rb") for dataset, path in self.paths.items()}
        return self

    def __exit__(self, *_: object) -> None:
        for handle in self._handles.values():
            handle.close()
        self._handles.clear()

    def verify_source_heads(self) -> None:
        for dataset, path in self.paths.items():
            if _sha256(path) != self.expected_file_hashes[dataset]:
                raise ValueError(f"pinned source generation changed for {dataset}")

    def open(self, key: str) -> bytes:
        dataset, offset, byte_length, expected_record_hash = self.pointers[key]
        handle = self._handles[dataset]
        handle.seek(offset)
        raw = handle.read(byte_length)
        record = raw.rstrip(b"\r\n")
        if hashlib.sha256(record).hexdigest() != expected_record_hash:
            raise ValueError(f"source pointer digest mismatch: {key}")
        return record


def _snapshot_path(hub_cache: Path, dataset: str) -> Path:
    path = hub_cache / f"datasets--mteb--{dataset}" / "snapshots" / DATASET_REVISIONS[dataset]
    if not path.is_dir():
        raise FileNotFoundError(f"missing pinned MTEB snapshot: {path}")
    return path


def _embedding_path(cache_dir: Path, dataset: str) -> Path:
    matches = sorted(cache_dir.glob(f"{dataset}-*.npz"))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"expected exactly one cached {dataset} embedding .npz in {cache_dir}; found {len(matches)}"
        )
    return matches[0]


def _load_joint_inputs(cache_dir: Path, hub_cache: Path) -> tuple[dict[str, Any], list[Query]]:
    document_vectors: list[np.ndarray] = []
    document_keys: list[str] = []
    document_row_by_key: dict[str, int] = {}
    document_pointers: dict[str, tuple[str, int, int, str]] = {}
    corpus_paths: dict[str, Path] = {}
    query_records: dict[str, tuple[str, np.ndarray]] = {}
    positives_by_query: dict[str, dict[int, float]] = defaultdict(dict)
    dataset_receipts: dict[str, Any] = {}
    missing_qrel_documents: dict[str, int] = {}

    for dataset in DATASET_REVISIONS:
        embedding_path = _embedding_path(cache_dir, dataset)
        snapshot = _snapshot_path(hub_cache, dataset)
        corpus_path = snapshot / "corpus.jsonl"
        query_path = snapshot / "queries.jsonl"
        qrel_path = snapshot / "qrels" / "test.jsonl"
        if not all(path.is_file() for path in (corpus_path, query_path, qrel_path)):
            raise FileNotFoundError(f"incomplete pinned test data for {dataset}: {snapshot}")

        with np.load(embedding_path, allow_pickle=False) as cache:
            cached_doc_ids = [str(value) for value in cache["document_ids"]]
            cached_docs = np.asarray(cache["document_vectors"], dtype=np.float32)
            cached_query_ids = [str(value) for value in cache["query_ids"]]
            cached_queries = np.asarray(cache["query_vectors"], dtype=np.float32)
        if len(set(cached_doc_ids)) != len(cached_doc_ids):
            raise ValueError(f"duplicate document IDs in {embedding_path}")
        if len(set(cached_query_ids)) != len(cached_query_ids):
            raise ValueError(f"duplicate query IDs in {embedding_path}")
        if cached_docs.ndim != 2 or cached_queries.ndim != 2:
            raise ValueError(f"embedding matrices must be rank 2 in {embedding_path}")
        if cached_docs.shape[0] != len(cached_doc_ids) or cached_queries.shape[0] != len(cached_query_ids):
            raise ValueError(f"embedding IDs and rows disagree in {embedding_path}")
        if cached_docs.shape[1] != cached_queries.shape[1]:
            raise ValueError(f"query/document dimensions disagree in {embedding_path}")

        doc_row = {doc_id: index for index, doc_id in enumerate(cached_doc_ids)}
        source_rows = _read_jsonl(corpus_path)
        source_ids = [str(record["_id"]) for record, _, _, _ in source_rows]
        if len(set(source_ids)) != len(source_ids):
            raise ValueError(f"duplicate source IDs in {corpus_path}")
        if set(source_ids) != set(doc_row):
            raise ValueError(
                f"source/embedding document IDs differ for {dataset}: "
                f"source_only={len(set(source_ids)-set(doc_row))}, "
                f"embedding_only={len(set(doc_row)-set(source_ids))}"
            )

        query_row = {query_id: index for index, query_id in enumerate(cached_query_ids)}
        source_queries = _read_jsonl(query_path)
        source_query_ids = {str(record["_id"]) for record, _, _, _ in source_queries}
        if source_query_ids != set(query_row):
            raise ValueError(f"source/embedding query IDs differ for {dataset}")

        order = sorted(range(len(source_rows)), key=lambda index: source_ids[index])
        for row_index in order:
            record, raw, offset, byte_length = source_rows[row_index]
            doc_id = source_ids[row_index]
            key = f"{dataset}/{doc_id}"
            document_row_by_key[key] = len(document_keys)
            document_keys.append(key)
            document_vectors.append(cached_docs[doc_row[doc_id]])
            document_pointers[key] = (
                dataset,
                offset,
                byte_length,
                hashlib.sha256(raw).hexdigest(),
            )
        corpus_paths[dataset] = corpus_path

        for query_id in sorted(source_query_ids):
            key = f"{dataset}/{query_id}"
            query_records[key] = (dataset, cached_queries[query_row[query_id]])

        qrel_rows = _read_jsonl(qrel_path)
        missing = 0
        for record, _, _, _ in qrel_rows:
            if float(record["score"]) <= 0:
                continue
            doc_id = str(record["corpus-id"])
            query_id = str(record["query-id"])
            global_key = f"{dataset}/{doc_id}"
            global_index = document_row_by_key.get(global_key)
            if global_index is None:
                missing += 1
                continue
            query_key = f"{dataset}/{query_id}"
            if query_key not in query_records:
                continue
            positives_by_query[query_key][global_index] = float(record["score"])
        missing_qrel_documents[dataset] = missing

        dataset_receipts[dataset] = {
            "dataset_revision": DATASET_REVISIONS[dataset],
            "corpus_sha256": _sha256(corpus_path),
            "queries_sha256": _sha256(query_path),
            "test_qrels_sha256": _sha256(qrel_path),
            "embedding_cache_sha256": _sha256(embedding_path),
            "source_documents": len(source_rows),
            "cached_queries": len(cached_query_ids),
            "test_qrel_rows": len(qrel_rows),
            "test_qrel_rows_missing_source_document": missing,
        }

    vectors = np.asarray(document_vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1)
    if not np.isfinite(vectors).all() or np.any(norms <= 0):
        raise ValueError("document embeddings must be finite and nonzero")
    vectors /= norms[:, None]
    queries: list[Query] = []
    for key in sorted(positives_by_query):
        dataset, vector = query_records[key]
        query_norm = float(np.linalg.norm(vector))
        if not np.isfinite(vector).all() or query_norm <= 0:
            raise ValueError(f"invalid query embedding {key}")
        relevant = positives_by_query[key]
        queries.append(
            Query(
                key=key,
                dataset=dataset,
                vector=np.asarray(vector / query_norm, dtype=np.float32),
                relevant=relevant,
            )
        )

    receipt: dict[str, Any] = {
        "embedder": "Qwen/Qwen3-Embedding-0.6B",
        "embedder_revision": EMBEDDER_REVISION,
        "query_instruction": QUERY_INSTRUCTION,
        "datasets": dataset_receipts,
        "joint_document_count": len(document_keys),
        "evaluable_test_query_count": len(queries),
        "missing_positive_qrel_rows": missing_qrel_documents,
        "joint_document_key_sha256": hashlib.sha256(
            "\n".join(document_keys).encode("utf-8")
        ).hexdigest(),
    }
    receipt["pin_id"] = hashlib.sha256(
        json.dumps(receipt, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:24]
    receipt["_document_pointers"] = document_pointers
    receipt["_corpus_paths"] = corpus_paths
    receipt["_document_keys"] = document_keys
    return {"receipt": receipt, "vectors": vectors}, queries


def _normalize_rows(values: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return values / np.maximum(norms, 1e-12)


def _spherical_kmeans(
    vectors: np.ndarray, clusters: int, *, seed: int, iterations: int = 12
) -> tuple[np.ndarray, np.ndarray]:
    count = vectors.shape[0]
    clusters = min(max(1, clusters), count)
    rng = np.random.default_rng(seed)
    centers = vectors[rng.choice(count, size=clusters, replace=False)].copy()
    assignment = np.zeros(count, dtype=np.int32)

    for _ in range(iterations):
        scores = vectors @ centers.T
        new_assignment = np.argmax(scores, axis=1).astype(np.int32)
        sums = np.zeros_like(centers)
        np.add.at(sums, new_assignment, vectors)
        sizes = np.bincount(new_assignment, minlength=clusters)
        nonempty = sizes > 0
        centers[nonempty] = _normalize_rows(
            sums[nonempty] / sizes[nonempty, None]
        )
        empty = np.flatnonzero(~nonempty)
        if empty.size:
            residual = 1.0 - scores[np.arange(count), new_assignment]
            farthest = np.argsort(residual, kind="stable")[-empty.size :]
            centers[empty] = vectors[farthest]
        if np.array_equal(new_assignment, assignment):
            break
        assignment = new_assignment

    used = np.unique(assignment)
    remap = np.full(clusters, -1, dtype=np.int32)
    remap[used] = np.arange(used.size, dtype=np.int32)
    assignment = remap[assignment]
    sums = np.zeros((used.size, vectors.shape[1]), dtype=np.float32)
    np.add.at(sums, assignment, vectors)
    sizes = np.bincount(assignment, minlength=used.size)
    centers = _normalize_rows(sums / sizes[:, None])
    return assignment, centers.astype(np.float32, copy=False)


def _topk(scores: np.ndarray, k: int) -> np.ndarray:
    k = min(max(1, k), scores.size)
    selected = np.argpartition(-scores, k - 1)[:k]
    return selected[np.argsort(-scores[selected], kind="stable")]


def _metrics(predicted: np.ndarray, relevant: dict[int, float], k: int) -> dict[str, float]:
    selected = [int(index) for index in predicted[:k]]
    relevant_count = len(relevant)
    hits = [index for index in selected if index in relevant]
    reciprocal_rank = next(
        (1.0 / rank for rank, index in enumerate(selected, start=1) if index in relevant),
        0.0,
    )
    dcg = sum(
        (2.0 ** relevant[index] - 1.0) / np.log2(rank + 1.0)
        for rank, index in enumerate(selected, start=1)
        if index in relevant
    )
    ideal = sorted(relevant.values(), reverse=True)[:k]
    idcg = sum(
        (2.0 ** score - 1.0) / np.log2(rank + 1.0)
        for rank, score in enumerate(ideal, start=1)
    )
    return {
        "recall_at_10": len(hits) / relevant_count if relevant_count else 0.0,
        "mrr_at_10": reciprocal_rank,
        "ndcg_at_10": dcg / idcg if idcg else 0.0,
        "all_relevant_at_10": float(len(hits) == relevant_count),
    }


def _stratified_bootstrap_delta(
    left: np.ndarray,
    right: np.ndarray,
    queries: list[Query],
    *,
    seed: int,
    replicates: int = 2000,
) -> dict[str, Any]:
    deltas = left - right
    groups: dict[str, np.ndarray] = {}
    for dataset in sorted({query.dataset for query in queries}):
        groups[dataset] = np.asarray(
            [index for index, query in enumerate(queries) if query.dataset == dataset],
            dtype=np.int32,
        )
    rng = np.random.default_rng(seed)
    samples = np.empty(replicates, dtype=np.float64)
    for replicate in range(replicates):
        draw = np.concatenate(
            [rng.choice(indices, size=indices.size, replace=True) for indices in groups.values()]
        )
        samples[replicate] = float(np.mean(deltas[draw]))
    return {
        "mean_delta": float(np.mean(deltas)),
        "stratified_bootstrap_95pct_ci": [
            float(np.quantile(samples, 0.025)),
            float(np.quantile(samples, 0.975)),
        ],
        "replicates": replicates,
        "seed": seed,
    }


def _paired_comparison(
    left_predictions: list[np.ndarray],
    right_predictions: list[np.ndarray],
    queries: list[Query],
    *,
    seed: int,
) -> dict[str, Any]:
    metrics = ["recall_at_10", "mrr_at_10", "ndcg_at_10", "all_relevant_at_10"]
    left_values = {name: [] for name in metrics}
    right_values = {name: [] for name in metrics}
    for query, left, right in zip(queries, left_predictions, right_predictions):
        left_row = _metrics(left, query.relevant, 10)
        right_row = _metrics(right, query.relevant, 10)
        for metric in metrics:
            left_values[metric].append(left_row[metric])
            right_values[metric].append(right_row[metric])
    return {
        metric: _stratified_bootstrap_delta(
            np.asarray(left_values[metric]),
            np.asarray(right_values[metric]),
            queries,
            seed=seed + index,
        )
        for index, metric in enumerate(metrics)
    }


def _score_batch(
    predictions: list[np.ndarray],
    candidate_sizes: list[int],
    pool_recall: list[float],
    queries: list[Query],
    source_open: Callable[[str], bytes],
    document_keys: list[str],
    *,
    k: int = 10,
) -> dict[str, Any]:
    per_dataset: dict[str, list[dict[str, float]]] = defaultdict(list)
    pointer_count = 0
    pointer_ok = 0
    opened_bytes = 0
    for query, predicted in zip(queries, predictions):
        per_dataset[query.dataset].append(_metrics(predicted, query.relevant, k))
        for index in predicted[:k]:
            key = document_keys[int(index)]
            raw = source_open(key)
            pointer_count += 1
            pointer_ok += 1
            opened_bytes += len(raw)

    all_values = [m for values in per_dataset.values() for m in values]
    metrics = {
        name: float(np.mean([row[name] for row in all_values]))
        for name in all_values[0]
    }
    return {
        "metrics_macro_query": metrics,
        "metrics_by_dataset": {
            name: {
                "query_count": len(rows),
                **{
                    metric: float(np.mean([row[metric] for row in rows]))
                    for metric in rows[0]
                },
            }
            for name, rows in sorted(per_dataset.items())
        },
        "candidate_rows_mean": float(np.mean(candidate_sizes)),
        "candidate_pool_recall_mean": float(np.mean(pool_recall)),
        "verified_open_pointers": pointer_ok,
        "attempted_open_pointers": pointer_count,
        "opened_source_bytes": opened_bytes,
    }


def run(
    cache_dir: Path,
    hub_cache: Path,
    *,
    seed: int = 481516,
    projection_dim: int = 128,
    rbf_features: int = 32,
    target_leaf_size: int = 64,
    parent_fanout: int = 16,
    route_parents: int = 4,
    route_leaves: int = 4,
) -> dict[str, Any]:
    load_started = time.perf_counter()
    loaded, queries = _load_joint_inputs(cache_dir, hub_cache)
    receipt = loaded["receipt"]
    docs = loaded["vectors"]
    document_keys = receipt.pop("_document_keys")
    document_pointers = receipt.pop("_document_pointers")
    corpus_paths = receipt.pop("_corpus_paths")
    load_seconds = time.perf_counter() - load_started
    query_count, document_count = len(queries), len(document_keys)
    original_dim = docs.shape[1]
    domain_rows: dict[str, list[int]] = defaultdict(list)
    for index, key in enumerate(document_keys):
        domain_rows[key.split("/", 1)[0]].append(index)
    domain_spans = {
        dataset: (int(indices[0]), int(indices[-1]) + 1)
        for dataset, indices in domain_rows.items()
    }
    for dataset, (start_index, end_index) in domain_spans.items():
        if end_index - start_index != len(domain_rows[dataset]):
            raise AssertionError(f"joint corpus rows are not contiguous for {dataset}")

    if not 0 < projection_dim <= original_dim:
        raise ValueError("projection_dim must be in [1, embedding dimension]")
    if not 0 < rbf_features or not 0 < target_leaf_size or not 0 < parent_fanout:
        raise ValueError("feature, leaf, and fanout sizes must be positive")

    rng = np.random.default_rng(seed)
    random_basis = rng.standard_normal((original_dim, projection_dim)).astype(np.float32)
    random_basis, _ = np.linalg.qr(random_basis, mode="reduced")
    projected_docs = _normalize_rows(docs @ random_basis).astype(np.float32)
    query_matrix = np.stack([query.vector for query in queries])
    projected_queries = _normalize_rows(query_matrix @ random_basis).astype(np.float32)

    layout_started = time.perf_counter()
    leaf_count = max(1, int(np.ceil(document_count / target_leaf_size)))
    leaf_assignment, leaf_centers = _spherical_kmeans(
        projected_docs, leaf_count, seed=seed + 1
    )
    parent_count = max(1, int(np.ceil(leaf_centers.shape[0] / parent_fanout)))
    leaf_parent, parent_centers = _spherical_kmeans(
        leaf_centers, parent_count, seed=seed + 2
    )
    leaf_to_docs: dict[int, np.ndarray] = {}
    for leaf in range(leaf_centers.shape[0]):
        leaf_to_docs[leaf] = np.flatnonzero(leaf_assignment == leaf)
    parent_to_leaves: dict[int, list[int]] = defaultdict(list)
    for leaf, parent in enumerate(leaf_parent):
        parent_to_leaves[int(parent)].append(leaf)
    doc_paths = [
        ("root", f"parent:{int(leaf_parent[leaf])}", f"leaf:{leaf}")
        for leaf in leaf_assignment
    ]
    layout_seconds = time.perf_counter() - layout_started

    map_started = time.perf_counter()
    feature_map = FixedPositiveRbfMap.fit(
        docs,
        unit_ids=document_keys,
        n_features=rbf_features,
        seed=seed,
    )
    map_fit_seconds = time.perf_counter() - map_started

    moment_started = time.perf_counter()
    forest = MomentForest(feature_map, value_dim=projection_dim)
    for index, key in enumerate(document_keys):
        forest.add(key, doc_paths[index], docs[index], projected_docs[index])
    moment_build_seconds = time.perf_counter() - moment_started

    leaf_sizes = np.asarray([len(leaf_to_docs[leaf]) for leaf in leaf_to_docs])
    parent_centers_for_score = parent_centers
    moment_scores_by_method: dict[str, list[np.ndarray]] = {
        "per_domain_dense_1024": [],
        "flat_dense_1024": [],
        "flat_random_basis_128": [],
        "hierarchical_centroid_128": [],
        "hierarchical_positive_moment_128": [],
    }
    candidate_sizes: dict[str, list[int]] = {name: [] for name in moment_scores_by_method}
    pool_recalls: dict[str, list[float]] = {name: [] for name in moment_scores_by_method}
    method_seconds = {name: 0.0 for name in moment_scores_by_method}
    top_k = 10

    for query_index, query in enumerate(queries):
        q_full = query.vector
        q_projected = projected_queries[query_index]
        relevant_indices = set(query.relevant)

        start = time.perf_counter()
        local_start, local_end = domain_spans[query.dataset]
        local_scores = docs[local_start:local_end] @ q_full
        local_top = local_start + _topk(local_scores, top_k)
        method_seconds["per_domain_dense_1024"] += time.perf_counter() - start
        moment_scores_by_method["per_domain_dense_1024"].append(local_top)
        candidate_sizes["per_domain_dense_1024"].append(local_end - local_start)
        pool_recalls["per_domain_dense_1024"].append(1.0)

        start = time.perf_counter()
        dense_scores = docs @ q_full
        dense_top = _topk(dense_scores, top_k)
        method_seconds["flat_dense_1024"] += time.perf_counter() - start
        moment_scores_by_method["flat_dense_1024"].append(dense_top)
        candidate_sizes["flat_dense_1024"].append(document_count)
        pool_recalls["flat_dense_1024"].append(1.0)

        start = time.perf_counter()
        projected_scores = projected_docs @ q_projected
        projected_top = _topk(projected_scores, top_k)
        method_seconds["flat_random_basis_128"] += time.perf_counter() - start
        moment_scores_by_method["flat_random_basis_128"].append(projected_top)
        candidate_sizes["flat_random_basis_128"].append(document_count)
        pool_recalls["flat_random_basis_128"].append(1.0)

        start = time.perf_counter()
        parent_order = _topk(parent_centers_for_score @ q_projected, route_parents)
        candidate_leaf_ids = [
            leaf for parent in parent_order for leaf in parent_to_leaves[int(parent)]
        ]
        leaf_order = _topk(
            leaf_centers[candidate_leaf_ids] @ q_projected,
            min(route_leaves, len(candidate_leaf_ids)),
        )
        selected_leaves = [candidate_leaf_ids[int(local)] for local in leaf_order]
        centroid_candidates = np.concatenate([leaf_to_docs[leaf] for leaf in selected_leaves])
        centroid_scores = projected_docs[centroid_candidates] @ q_projected
        centroid_top = centroid_candidates[_topk(centroid_scores, top_k)]
        method_seconds["hierarchical_centroid_128"] += time.perf_counter() - start
        moment_scores_by_method["hierarchical_centroid_128"].append(centroid_top)
        candidate_sizes["hierarchical_centroid_128"].append(int(centroid_candidates.size))
        pool_recalls["hierarchical_centroid_128"].append(
            len(relevant_indices.intersection(int(i) for i in centroid_candidates))
            / len(relevant_indices)
        )

        start = time.perf_counter()
        query_features = feature_map(q_full)
        parent_scores = []
        for parent in range(parent_centers.shape[0]):
            summary = forest.summary_from_features(f"parent:{parent}", query_features)
            if summary.abstain or summary.value is None:
                parent_scores.append(float("-inf"))
                continue
            value_norm = float(np.linalg.norm(summary.value))
            parent_scores.append(
                float(np.dot(q_projected, summary.value) / value_norm)
                if value_norm > 0
                else float("-inf")
            )
        selected_parent_ids = _topk(np.asarray(parent_scores), route_parents)
        candidate_leaf_ids = [
            leaf
            for parent in selected_parent_ids
            for leaf in parent_to_leaves[int(parent)]
        ]
        leaf_scores = []
        for leaf in candidate_leaf_ids:
            summary = forest.summary_from_features(f"leaf:{leaf}", query_features)
            if summary.abstain or summary.value is None:
                leaf_scores.append(float("-inf"))
                continue
            value_norm = float(np.linalg.norm(summary.value))
            leaf_scores.append(
                float(np.dot(q_projected, summary.value) / value_norm)
                if value_norm > 0
                else float("-inf")
            )
        leaf_order = _topk(
            np.asarray(leaf_scores), min(route_leaves, len(candidate_leaf_ids))
        )
        selected_leaves = [candidate_leaf_ids[int(local)] for local in leaf_order]
        moment_candidates = np.concatenate([leaf_to_docs[leaf] for leaf in selected_leaves])
        moment_candidate_scores = projected_docs[moment_candidates] @ q_projected
        moment_top = moment_candidates[_topk(moment_candidate_scores, top_k)]
        method_seconds["hierarchical_positive_moment_128"] += time.perf_counter() - start
        moment_scores_by_method["hierarchical_positive_moment_128"].append(moment_top)
        candidate_sizes["hierarchical_positive_moment_128"].append(
            int(moment_candidates.size)
        )
        pool_recalls["hierarchical_positive_moment_128"].append(
            len(relevant_indices.intersection(int(i) for i in moment_candidates))
            / len(relevant_indices)
        )

    expected_file_hashes = {
        dataset: receipt["datasets"][dataset]["corpus_sha256"]
        for dataset in DATASET_REVISIONS
    }
    results: dict[str, Any] = {}
    with VerifiedSourceOpen(corpus_paths, expected_file_hashes, document_pointers) as source:
        for method, predictions in moment_scores_by_method.items():
            results[method] = _score_batch(
                predictions,
                candidate_sizes[method],
                pool_recalls[method],
                queries,
                source.open,
                document_keys,
                k=top_k,
            )
            results[method]["query_route_seconds"] = method_seconds[method]
            results[method]["query_route_ms_per_query"] = (
                1000.0 * method_seconds[method] / query_count
            )
        source.verify_source_heads()

    contrasts = {
        "hierarchical_positive_moment_128_minus_hierarchical_centroid_128": _paired_comparison(
            moment_scores_by_method["hierarchical_positive_moment_128"],
            moment_scores_by_method["hierarchical_centroid_128"],
            queries,
            seed=seed + 100,
        ),
        "flat_joint_dense_1024_minus_per_domain_dense_1024": _paired_comparison(
            moment_scores_by_method["flat_dense_1024"],
            moment_scores_by_method["per_domain_dense_1024"],
            queries,
            seed=seed + 200,
        ),
    }
    contrasts[
        "hierarchical_positive_moment_128_minus_hierarchical_centroid_128"
    ]["candidate_pool_recall"] = _stratified_bootstrap_delta(
        np.asarray(pool_recalls["hierarchical_positive_moment_128"]),
        np.asarray(pool_recalls["hierarchical_centroid_128"]),
        queries,
        seed=seed + 300,
    )

    return {
        "schema": "atlas-m1-joint-mteb-router-pilot-v1",
        "scope": (
            "One query-blind in-memory index over a joint three-domain corpus. "
            "Cached Qwen3 vectors, randomized low-rank values, centroid and "
            "positive-moment hierarchy are compared on held-out public test qrels."
        ),
        "pin": receipt,
        "config": {
            "seed": seed,
            "projection_dim": projection_dim,
            "rbf_features": rbf_features,
            "target_leaf_size": target_leaf_size,
            "parent_fanout": parent_fanout,
            "route_parents": route_parents,
            "route_leaves": route_leaves,
            "top_k_opened": top_k,
            "routing_layout_fit_uses_queries_or_qrels": False,
        },
        "layout": {
            "leaf_count": len(leaf_to_docs),
            "parent_count": len(parent_to_leaves),
            "leaf_size_min": int(leaf_sizes.min()),
            "leaf_size_median": float(np.median(leaf_sizes)),
            "leaf_size_p95": float(np.quantile(leaf_sizes, 0.95)),
            "leaf_size_max": int(leaf_sizes.max()),
            "active_moment_blocks": len(forest.block_ids),
            "fp64_moment_accumulator_bytes": sum(
                total.nbytes + mass.nbytes
                for block_id in forest.block_ids
                for total, mass, _ in [forest.block_state(block_id)]
                if total is not None and mass is not None
            ),
        },
        "timing_seconds": {
            "load_local_inputs": load_seconds,
            "query_blind_random_projection_and_clustering": layout_seconds,
            "positive_map_fit": map_fit_seconds,
            "moment_build": moment_build_seconds,
        },
        "results": results,
        "paired_stratified_bootstrap_contrasts": contrasts,
        "limits": [
            "The vectors were precomputed by a separately recorded Qwen3-Embedding run; this script does not load or call the encoder.",
            "No graph diffusion, BM25, iterative reseeding, persistent save/reload, or reader is included.",
            "Centroid and moment arms return the same number of opened pointers (10) but may scan different numbers of projected unit vectors; both counts and route time are reported.",
            "The random 128-dimensional projection is a control, not a trained low-rank bridge.",
            "MTEB retrieval qrels are not multi-hop complete-support annotations or zero-overlap bridge labels.",
        ],
        "environment": {
            "python": __import__("platform").python_version(),
            "platform": __import__("platform").platform(),
            "numpy": np.__version__,
            "logical_cpu_count": os.cpu_count(),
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
    parser.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args()
    if args.repeats <= 0:
        parser.error("--repeats must be positive")
    runs = [run(args.cache_dir, args.hub_cache) for _ in range(args.repeats)]
    result = runs[-1]
    for repeated in runs[:-1]:
        if repeated["pin"]["pin_id"] != result["pin"]["pin_id"]:
            raise AssertionError("input pin changed between repeated runs")
        for method in result["results"]:
            if repeated["results"][method]["metrics_macro_query"] != result["results"][method]["metrics_macro_query"]:
                raise AssertionError(f"retrieval metrics changed between runs for {method}")

    repeated_timings = [
        {
            "build_seconds": run_result["timing_seconds"],
            "query_route_ms_per_query": {
                method: metrics["query_route_ms_per_query"]
                for method, metrics in run_result["results"].items()
            },
        }
        for run_result in runs
    ]
    timing_names = list(result["timing_seconds"])
    timing_ranges = {
        name: {
            "min": float(min(row["build_seconds"][name] for row in repeated_timings)),
            "median": float(np.median([row["build_seconds"][name] for row in repeated_timings])),
            "max": float(max(row["build_seconds"][name] for row in repeated_timings)),
        }
        for name in timing_names
    }
    for method in result["results"]:
        values = [row["query_route_ms_per_query"][method] for row in repeated_timings]
        timing_ranges.setdefault("query_route_ms_per_query", {})[method] = {
            "min": float(min(values)),
            "median": float(np.median(values)),
            "max": float(max(values)),
        }
    result["timing_repeats"] = repeated_timings
    result["timing_summary"] = timing_ranges
    rendered = json.dumps(result, indent=2, sort_keys=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
