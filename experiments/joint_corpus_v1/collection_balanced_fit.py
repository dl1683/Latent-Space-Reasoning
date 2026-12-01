"""Compare pooled and equal-collection-weighted PCA fits on the pinned corpus.

The fit uses only the three frozen training corpora. It never reads query
relevance labels while constructing either map. Evaluation uses the same
four pinned collections, held-out queries, source universe, slots, and fp16
Atlas codes as the checked-in rank sweep.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import tempfile
import time
from typing import Any

import numpy as np
import torch

from experiments.joint_corpus_v1.atlas import CorpusAtlas, LowRankCorpusMap
from experiments.joint_corpus_v1.atlas_eval import _records
from experiments.joint_corpus_v1.rank_sweep_bootstrap import (
    COLLECTIONS,
    FIT_COLLECTIONS,
)
from experiments.joint_corpus_v1.train_eval import (
    DEFAULT_EMBEDDER_PATH,
    CorpusDataset,
    _embedding_cache_key_v2,
    _embedding_manifest_json,
    _load_mteb,
    _load_nano_hotpot,
    _positive_ids,
    _query_index,
)


DEFAULT_CACHE_DIR = Path(tempfile.gettempdir()) / "lsr_joint_corpus_v2_cache"
DEFAULT_WORK_DIR = Path(tempfile.gettempdir()) / "lsr_joint_corpus_rank_sweep_v2"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def fit_equal_collection_pca(
    collection_embeddings: dict[str, np.ndarray | torch.Tensor],
    *,
    rank: int,
    device: str | torch.device = "cpu",
) -> tuple[LowRankCorpusMap, dict[str, Any]]:
    """Fit PCA to a uniform mixture over collections, including mean shifts.

    A document is sampled by first choosing a collection uniformly, then a
    row uniformly within that collection. The covariance therefore contains
    both within-collection variation and between-collection mean variation.
    This is the PCA optimum for that explicitly balanced sampling objective.
    """
    names = tuple(sorted(collection_embeddings))
    if len(names) < 2:
        raise ValueError("equal-collection PCA needs at least two collections")
    values = [
        torch.as_tensor(collection_embeddings[name], dtype=torch.float32, device=device)
        for name in names
    ]
    if any(row.ndim != 2 or row.shape[0] == 0 for row in values):
        raise ValueError("each collection needs a nonempty [rows, width] matrix")
    widths = {int(row.shape[1]) for row in values}
    if len(widths) != 1:
        raise ValueError("collection embedding widths differ")
    width = widths.pop()
    if any(not bool(torch.isfinite(row).all()) for row in values):
        raise ValueError("fit embeddings must be finite")
    if type(rank) is not int or rank <= 0 or rank >= width:
        raise ValueError("rank must be positive and smaller than the embedding width")

    means = [row.mean(dim=0) for row in values]
    mean = torch.stack(means).mean(dim=0)
    covariance = torch.zeros((width, width), dtype=torch.float32, device=device)
    for row, collection_mean in zip(values, means, strict=True):
        centered = row - collection_mean
        within = centered.T @ centered / row.shape[0]
        shift = collection_mean - mean
        between = torch.outer(shift, shift)
        covariance += (within + between) / len(values)
    eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
    order = torch.argsort(eigenvalues, descending=True)
    eigenvalues = eigenvalues[order].clamp_min(0)
    components = eigenvectors[:, order[:rank]].T.contiguous()
    pivots = components.abs().argmax(dim=1)
    signs = torch.sign(components[torch.arange(rank, device=components.device), pivots])
    signs = torch.where(signs == 0, torch.ones_like(signs), signs)
    components *= signs.unsqueeze(1)
    total_energy = eigenvalues.sum().clamp_min(torch.finfo(torch.float32).eps)

    model = LowRankCorpusMap(input_width=width, rank=rank)
    model.mean.copy_(mean.to(model.mean.device))
    model.components.copy_(components.to(model.components.device))
    model.explained_variance_ratio.copy_(
        (eigenvalues[:rank].sum() / total_energy).to(model.explained_variance_ratio.device)
    )
    model.is_fitted.fill_(True)
    fit_receipt = {
        "objective": "PCA of a uniform mixture over the listed collections; includes within- and between-collection covariance",
        "collection_weights": {name: 1.0 / len(names) for name in names},
        "collection_rows": {name: int(row.shape[0]) for name, row in zip(names, values, strict=True)},
        "input_width": width,
        "rank": rank,
        "explained_variance_ratio": float(model.explained_variance_ratio.item()),
        "mean_sha256": _sha256_bytes(model.mean.detach().cpu().contiguous().numpy().tobytes()),
        "components_sha256": _sha256_bytes(model.components.detach().cpu().contiguous().numpy().tobytes()),
    }
    return model, fit_receipt


def _load_pinned_datasets(
    *,
    cache_dir: Path,
    receipts: dict[str, dict[str, Any]],
    model_path: Path,
) -> dict[str, CorpusDataset]:
    datasets = {
        "scifact": _load_mteb("scifact", "train", "test"),
        "nfcorpus": _load_mteb("nfcorpus", "train", "test"),
        "nano_hotpotqa": _load_nano_hotpot(),
        "arguana": _load_mteb("arguana", "test", "test"),
    }
    for name in COLLECTIONS:
        data = datasets[name]
        receipt = receipts[name]
        path = cache_dir / receipt["cache_file"]
        if not path.is_file() or _sha256(path) != receipt["cache_sha256"]:
            raise ValueError(f"pinned embedding cache is missing or changed for {name}")
        manifest = receipt["execution_manifest"]
        if _embedding_cache_key_v2(data, manifest) != receipt["cache_key"]:
            raise ValueError(f"pinned embedding cache key differs for {name}")
        if manifest["model"]["snapshot"] != model_path.name:
            raise ValueError(f"model snapshot differs for {name}")
        with np.load(path, allow_pickle=False) as cache:
            if str(cache["cache_key"].item()) != receipt["cache_key"]:
                raise ValueError(f"cache key receipt differs for {name}")
            if str(cache["execution_manifest_json"].item()) != _embedding_manifest_json(manifest):
                raise ValueError(f"execution manifest differs for {name}")
            if not np.array_equal(cache["document_ids"], np.asarray(data.document_ids, dtype=np.str_)):
                raise ValueError(f"document order differs for {name}")
            if not np.array_equal(cache["query_ids"], np.asarray(sorted(data.queries), dtype=np.str_)):
                raise ValueError(f"query order differs for {name}")
            document_vectors = cache["document_vectors"]
            query_vectors = cache["query_vectors"]
            if (
                document_vectors.dtype != np.float32
                or query_vectors.dtype != np.float32
                or document_vectors.shape != (len(data.chunks), manifest["model"]["output_width"])
                or query_vectors.shape != (len(data.queries), manifest["model"]["output_width"])
                or not np.isfinite(document_vectors).all()
                or not np.isfinite(query_vectors).all()
            ):
                raise ValueError(f"embedding arrays are invalid for {name}")
            data.document_vectors = document_vectors.copy()
            data.query_vectors = query_vectors.copy()
    return datasets


@torch.inference_mode()
def _query_stats(
    pooled_atlas: CorpusAtlas,
    balanced_atlas: CorpusAtlas,
    datasets: dict[str, CorpusDataset],
    all_vectors: torch.Tensor,
    *,
    device: torch.device,
    shortlist_size: int = 100,
) -> dict[str, dict[str, np.ndarray]]:
    """Collect query-cluster statistics using one joint candidate universe."""
    if pooled_atlas.records != balanced_atlas.records:
        raise ValueError("pooled and balanced maps do not share the same source roster")
    if shortlist_size <= 0 or shortlist_size > len(pooled_atlas.records):
        raise ValueError("shortlist size must be within the joined corpus")
    pooled_codes = pooled_atlas.codes.to(device=device, dtype=torch.float32)
    balanced_codes = balanced_atlas.codes.to(device=device, dtype=torch.float32)
    all_vectors = all_vectors.to(device=device, dtype=torch.float32)
    result: dict[str, dict[str, np.ndarray]] = {}
    offset = 0
    for name, data in datasets.items():
        start = offset
        stop = start + len(data.chunks)
        if stop > len(pooled_atlas.records):
            raise ValueError("dataset rows exceed joined Atlas rows")
        offset = stop
        query_ids = data.query_ids("test")
        query_lookup = _query_index(data)
        query_rows = np.asarray([query_lookup[qid] for qid in query_ids], dtype=np.int64)
        query_np = data.query_vectors[query_rows]
        query_vectors = torch.as_tensor(query_np, dtype=torch.float32, device=device)
        pooled_query_codes = pooled_atlas.model.encode(query_vectors)
        balanced_query_codes = balanced_atlas.model.encode(query_vectors)
        pooled_scores = pooled_query_codes @ pooled_codes.T
        balanced_scores = balanced_query_codes @ balanced_codes.T
        dense_scores = query_vectors @ all_vectors.T
        pooled_top = torch.topk(pooled_scores, k=shortlist_size, dim=1).indices.cpu().numpy()
        balanced_top = torch.topk(balanced_scores, k=shortlist_size, dim=1).indices.cpu().numpy()
        dense_top100 = torch.topk(dense_scores, k=min(shortlist_size, dense_scores.shape[1]), dim=1).indices.cpu().numpy()
        dense_top10 = torch.topk(dense_scores, k=min(10, dense_scores.shape[1]), dim=1).indices.cpu().numpy()
        doc_lookup = {doc_id: index for index, doc_id in enumerate(data.document_ids)}
        gold_total = np.zeros(len(query_ids), dtype=np.int64)
        gold_pooled = np.zeros(len(query_ids), dtype=np.int64)
        gold_balanced = np.zeros(len(query_ids), dtype=np.int64)
        gold_dense = np.zeros(len(query_ids), dtype=np.int64)
        candidate_retention_pooled = np.zeros(len(query_ids), dtype=np.float64)
        candidate_retention_balanced = np.zeros(len(query_ids), dtype=np.float64)

        for row_index, query_id in enumerate(query_ids):
            gold_ids = _positive_ids(data, query_id)
            gold_positions = {
                start + doc_lookup[doc_id]
                for doc_id in gold_ids
                if doc_id in doc_lookup
            }
            gold_total[row_index] = len(gold_positions)
            dense_positions = set(dense_top100[row_index].tolist())
            gold_pooled[row_index] = len(gold_positions & set(pooled_top[row_index].tolist()))
            gold_balanced[row_index] = len(gold_positions & set(balanced_top[row_index].tolist()))
            gold_dense[row_index] = len(gold_positions & dense_positions)
            dense10 = set(dense_top10[row_index].tolist())
            candidate_retention_pooled[row_index] = len(
                dense10 & set(pooled_top[row_index].tolist())
            ) / max(len(dense10), 1)
            candidate_retention_balanced[row_index] = len(
                dense10 & set(balanced_top[row_index].tolist())
            ) / max(len(dense10), 1)
        result[name] = {
            "gold_total": gold_total,
            "gold_pooled": gold_pooled,
            "gold_balanced": gold_balanced,
            "gold_dense": gold_dense,
            "candidate_retention_pooled": candidate_retention_pooled,
            "candidate_retention_balanced": candidate_retention_balanced,
        }
    if offset != len(pooled_atlas.records):
        raise ValueError("Atlas rows remain after traversing all collections")
    return result


def _summarize_arm(
    stats: dict[str, dict[str, np.ndarray]],
    *,
    arm: str,
) -> dict[str, Any]:
    hit_key = {
        "pooled_pca": "gold_pooled",
        "collection_balanced_pca": "gold_balanced",
        "dense_qwen": "gold_dense",
    }[arm]
    per_collection: dict[str, dict[str, Any]] = {}
    pooled_hits = 0
    pooled_support = 0
    for name in COLLECTIONS:
        row = stats[name]
        hits = int(row[hit_key].sum())
        support = int(row["gold_total"].sum())
        pooled_hits += hits
        pooled_support += support
        result_row: dict[str, Any] = {
            "heldout_queries": int(len(row["gold_total"])),
            "queries_with_positive_qrel_support": int(np.count_nonzero(row["gold_total"] > 0)),
            "positive_qrel_rows": support,
            "gold_micro_recall_at_100": hits / max(support, 1),
        }
        if arm != "dense_qwen":
            candidate_key = f"candidate_retention_{'pooled' if arm == 'pooled_pca' else 'balanced'}"
            result_row["dense_top10_candidate_recall_at_100"] = float(
                row[candidate_key].mean()
            )
        per_collection[name] = result_row
    per_collection_micro = [
        per_collection[name]["gold_micro_recall_at_100"] for name in COLLECTIONS
    ]
    summary: dict[str, Any] = {
        "pooled_gold_micro_recall_at_100": pooled_hits / max(pooled_support, 1),
        "mean_collection_micro_qrel_recall_at_100": float(np.mean(per_collection_micro)),
        "positive_qrel_rows": pooled_support,
        "per_collection": per_collection,
    }
    if arm != "dense_qwen":
        candidate_values = [
            stats[name][
                f"candidate_retention_{'pooled' if arm == 'pooled_pca' else 'balanced'}"
            ]
            for name in COLLECTIONS
        ]
        query_counts = [len(values) for values in candidate_values]
        summary["query_weighted_dense_top10_candidate_recall_at_100"] = float(
            sum(float(values.mean()) * count for values, count in zip(candidate_values, query_counts, strict=True))
            / sum(query_counts)
        )
        summary["mean_collection_dense_top10_candidate_recall_at_100"] = float(
            np.mean([float(values.mean()) for values in candidate_values])
        )
    return summary


def paired_query_bootstrap(
    stats_by_rank: dict[int, dict[str, dict[str, np.ndarray]]],
    *,
    replicates: int = 10_000,
    seed: int = 20261201,
    chunk_size: int = 500,
) -> dict[str, Any]:
    """Paired fixed-stratum bootstrap; map fits and corpora remain fixed."""
    if replicates <= 0 or chunk_size <= 0:
        raise ValueError("replicates and chunk size must be positive")
    collections = tuple(COLLECTIONS)
    if not stats_by_rank:
        raise ValueError("at least one rank is required")
    expected_ranks = tuple(sorted(stats_by_rank))
    for rank, stats in stats_by_rank.items():
        if tuple(stats) != collections:
            raise ValueError(f"rank-{rank} collections are not in the pinned order")
        for name in collections:
            n = len(stats[name]["gold_total"])
            if n == 0:
                raise ValueError(f"rank-{rank} has an empty query stratum: {name}")
            for key in (
                "gold_total", "gold_pooled", "gold_balanced", "gold_dense",
                "candidate_retention_pooled", "candidate_retention_balanced",
            ):
                if len(stats[name][key]) != n:
                    raise ValueError(f"rank-{rank} {name} array length differs for {key}")
            if np.any(stats[name]["gold_total"] <= 0):
                raise ValueError(
                    f"rank-{rank} {name} contains a query with no positive qrel support; "
                    "the paired micro-recall bootstrap would have undefined empty-support draws"
                )

    metric_names = (
        "pooled_gold_micro_recall_at_100",
        "mean_collection_micro_qrel_recall_at_100",
        "query_weighted_dense_top10_candidate_recall_at_100",
        "mean_collection_dense_top10_candidate_recall_at_100",
    )
    deltas = {
        str(rank): {name: np.empty(replicates, dtype=np.float64) for name in metric_names}
        for rank in expected_ranks
    }
    rng = np.random.default_rng(seed)
    for batch_start in range(0, replicates, chunk_size):
        count = min(chunk_size, replicates - batch_start)
        draws = {
            name: rng.integers(
                0, len(stats_by_rank[expected_ranks[0]][name]["gold_total"]),
                size=(count, len(stats_by_rank[expected_ranks[0]][name]["gold_total"])),
                endpoint=False,
            )
            for name in collections
        }
        stop = batch_start + count
        for rank in expected_ranks:
            stats = stats_by_rank[rank]
            hit_keys = {
                "pooled_pca": "gold_pooled",
                "collection_balanced_pca": "gold_balanced",
                "dense_qwen": "gold_dense",
            }
            arm_hits = {
                arm: {
                    name: stats[name][hit_key][draws[name]].sum(axis=1)
                    for name in collections
                }
                for arm, hit_key in hit_keys.items()
            }
            support_by_collection = {
                name: stats[name]["gold_total"][draws[name]].sum(axis=1)
                for name in collections
            }
            sampled_support = sum(support_by_collection.values())
            macro_by_arm: dict[str, np.ndarray] = {}
            pooled_by_arm: dict[str, np.ndarray] = {}
            for arm in arm_hits:
                per_collection = [
                    arm_hits[arm][name] / np.maximum(support_by_collection[name], 1)
                    for name in collections
                ]
                macro_by_arm[arm] = np.mean(per_collection, axis=0)
                pooled_by_arm[arm] = sum(arm_hits[arm].values()) / np.maximum(sampled_support, 1)

            candidate_collection: dict[str, dict[str, np.ndarray]] = {
                "pooled_pca": {},
                "collection_balanced_pca": {},
            }
            for arm, key in (
                ("pooled_pca", "candidate_retention_pooled"),
                ("collection_balanced_pca", "candidate_retention_balanced"),
            ):
                for name in collections:
                    candidate_collection[arm][name] = stats[name][key][draws[name]].mean(axis=1)
            query_weighted_candidate = {
                arm: sum(
                    candidate_collection[arm][name] * len(stats[name]["gold_total"])
                    for name in collections
                ) / sum(len(stats[name]["gold_total"]) for name in collections)
                for arm in candidate_collection
            }
            equal_collection_candidate = {
                arm: np.mean(list(candidate_collection[arm].values()), axis=0)
                for arm in candidate_collection
            }
            deltas[str(rank)]["pooled_gold_micro_recall_at_100"][batch_start:stop] = (
                pooled_by_arm["collection_balanced_pca"] - pooled_by_arm["pooled_pca"]
            )
            deltas[str(rank)]["mean_collection_micro_qrel_recall_at_100"][batch_start:stop] = (
                macro_by_arm["collection_balanced_pca"] - macro_by_arm["pooled_pca"]
            )
            deltas[str(rank)]["query_weighted_dense_top10_candidate_recall_at_100"][batch_start:stop] = (
                query_weighted_candidate["collection_balanced_pca"] - query_weighted_candidate["pooled_pca"]
            )
            deltas[str(rank)]["mean_collection_dense_top10_candidate_recall_at_100"][batch_start:stop] = (
                equal_collection_candidate["collection_balanced_pca"] - equal_collection_candidate["pooled_pca"]
            )

    summary: dict[str, Any] = {
        "replicates": replicates,
        "seed": seed,
        "resampling_unit": "held-out query cluster within each fixed collection; all qrel rows for a query stay together",
        "pairing": "the same sampled queries are used for pooled/balanced fits and all tested ranks",
        "conditioning": "conditional on the pinned document embeddings, fixed corpus mixture, fitted maps, and held-out query populations",
        "limitations": [
            "Intervals do not include fit-corpus sampling, embedding, map-fit, or collection-selection uncertainty.",
            "The four public datasets do not establish performance on arbitrary corpora or answer quality.",
            "Collection-balanced weighting is a design choice; NanoHotpotQA has only 10 held-out queries and receives 25% of the equal-collection qrel estimand.",
        ],
        "ranks": {},
    }
    for rank in expected_ranks:
        by_metric = {}
        for metric, values in deltas[str(rank)].items():
            by_metric[metric] = {
                "estimate": float(values.mean()),
                "ci95_percentile": [float(value) for value in np.percentile(values, [2.5, 97.5])],
                "units": "fraction; multiply by 100 for percentage points",
            }
        summary["ranks"][str(rank)] = {"balanced_minus_pooled": by_metric}
    return summary


def _cache_counts(datasets: dict[str, CorpusDataset]) -> dict[str, dict[str, int]]:
    return {
        name: {
            "documents": len(data.chunks),
            "heldout_queries": len(data.query_ids("test")),
        }
        for name, data in datasets.items()
    }


def run_collection_balanced_fit(
    *,
    sweep_path: Path,
    bootstrap_path: Path,
    seed_sensitivity_path: Path,
    cache_dir: Path,
    work_dir: Path,
    output_path: Path,
    model_path: Path = DEFAULT_EMBEDDER_PATH,
    ranks: tuple[int, ...] = (128, 256),
    device_name: str = "cuda",
    replicates: int = 10_000,
    seed: int = 20261201,
) -> dict[str, Any]:
    started = time.perf_counter()
    for path in (sweep_path, bootstrap_path, seed_sensitivity_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    sweep = json.loads(sweep_path.read_text(encoding="utf-8"))
    bootstrap = json.loads(bootstrap_path.read_text(encoding="utf-8"))
    seed_sensitivity = json.loads(seed_sensitivity_path.read_text(encoding="utf-8"))
    if not ranks or len(set(ranks)) != len(ranks):
        raise ValueError("ranks must be a nonempty sequence of unique values")
    if any(type(rank) is not int or rank <= 0 for rank in ranks):
        raise ValueError("ranks must be positive integers")
    sweep_hash = _sha256(sweep_path)
    if bootstrap["inputs"]["sweep_sha256"] != sweep_hash:
        raise ValueError("bootstrap and rank sweep do not pin the same sweep file")
    if seed_sensitivity["inputs"]["sweep_sha256"] != sweep_hash:
        raise ValueError("seed-sensitivity and rank sweep do not pin the same sweep file")
    if not model_path.is_dir():
        raise FileNotFoundError(f"cached model snapshot is missing: {model_path}")
    if not torch.cuda.is_available() and device_name.startswith("cuda"):
        device_name = "cpu"
    device = torch.device(device_name)

    cache_receipts = sweep["dataset_embedding_caches"]
    bootstrap_caches = bootstrap["inputs"]["dataset_embedding_caches"]
    for name in COLLECTIONS:
        for field in ("cache_file", "cache_sha256"):
            if cache_receipts[name][field] != bootstrap_caches[name][field]:
                raise ValueError(f"rank sweep and bootstrap {name} {field} differ")
            if (
                seed_sensitivity["inputs"]["dataset_embedding_caches"][name][field]
                != cache_receipts[name][field]
            ):
                raise ValueError(f"seed-sensitivity {name} {field} differs from the sweep")
    datasets = _load_pinned_datasets(
        cache_dir=cache_dir,
        receipts=cache_receipts,
        model_path=model_path,
    )
    fit_vectors = {
        name: datasets[name].document_vectors
        for name in FIT_COLLECTIONS
    }
    if any(value is None for value in fit_vectors.values()):
        raise ValueError("a pinned fit collection is missing document vectors")
    all_vectors_np = np.concatenate(
        [datasets[name].document_vectors for name in COLLECTIONS], axis=0
    )
    all_vectors = torch.as_tensor(all_vectors_np, dtype=torch.float32)
    records = [row for name in COLLECTIONS for row in _records(datasets[name])]
    rows_by_rank = {int(row["rank"]): row for row in sweep["ranks"]}
    stats_by_rank: dict[int, dict[str, dict[str, np.ndarray]]] = {}
    results_by_rank: dict[str, Any] = {}
    bootstrap_ranks: dict[str, Any] = {}

    for rank in ranks:
        rank_key = str(rank)
        if rank not in rows_by_rank or rank_key not in bootstrap["inputs"]["rank_artifacts"]:
            raise ValueError(f"rank-{rank} baseline artifacts are not pinned")
        sweep_row = rows_by_rank[rank]
        artifact_receipt = bootstrap["inputs"]["rank_artifacts"][rank_key]
        seed_artifact_receipt = seed_sensitivity["inputs"]["rank_artifacts"][rank_key]
        for field in ("generation_id", "generation_manifest_sha256"):
            if seed_artifact_receipt[field] != artifact_receipt[field]:
                raise ValueError(f"rank-{rank} seed-sensitivity {field} differs")
        generation_id = sweep_row["generation_id"]
        if generation_id != artifact_receipt["generation_id"]:
            raise ValueError(f"rank-{rank} sweep and bootstrap generation IDs differ")
        generation_root = work_dir / f"rank{rank}_atlas"
        manifest_path = generation_root / "generations" / generation_id / "manifest.json"
        if not manifest_path.is_file() or _sha256(manifest_path) != artifact_receipt["generation_manifest_sha256"]:
            raise ValueError(f"rank-{rank} baseline manifest hash differs")
        pooled_atlas = CorpusAtlas.load(
            generation_root,
            generation_id=generation_id,
            device=device,
        )
        if pooled_atlas.metadata["source_count"] != len(records):
            raise ValueError(f"rank-{rank} baseline source count differs")
        expected_routing = sweep_row["pca"]
        expected_seed = seed_sensitivity["ranks"][rank_key]
        for name in COLLECTIONS:
            sweep_queries = expected_routing["per_collection"][name]["heldout_queries"]
            sensitivity_queries = expected_seed["per_collection"][name]["support"]["heldout_queries"]
            if sweep_queries != sensitivity_queries:
                raise ValueError(f"rank-{rank} {name} query supports disagree before evaluation")

        balanced_model, fit_receipt = fit_equal_collection_pca(
            fit_vectors,
            rank=rank,
            device=device,
        )
        balanced_atlas = CorpusAtlas.build(
            balanced_model,
            all_vectors,
            records,
            slot_count=int(sweep["slot_count"]),
            device=device,
            seed=11,
        )
        balanced_atlas.metadata["fit_corpora"] = list(FIT_COLLECTIONS)
        balanced_atlas.metadata["fit_objective"] = fit_receipt["objective"]
        balanced_atlas.metadata["fit_collection_weights"] = fit_receipt["collection_weights"]
        balanced_atlas.metadata["fit_collection_rows"] = fit_receipt["collection_rows"]
        balanced_atlas.metadata["dataset_embedding_caches"] = cache_receipts
        balanced_root = work_dir / f"collection_balanced_rank{rank}_atlas"
        balanced_generation_id = balanced_atlas.save(balanced_root)
        balanced_manifest_path = (
            balanced_root / "generations" / balanced_generation_id / "manifest.json"
        )
        balanced_manifest_hash = _sha256(balanced_manifest_path)
        balanced_atlas = CorpusAtlas.load(
            balanced_root,
            generation_id=balanced_generation_id,
            device=device,
        )
        rank_stats = _query_stats(
            pooled_atlas,
            balanced_atlas,
            datasets,
            all_vectors,
            device=device,
            shortlist_size=100,
        )
        stats_by_rank[rank] = rank_stats
        arm_summaries = {
            arm: _summarize_arm(rank_stats, arm=arm)
            for arm in ("pooled_pca", "collection_balanced_pca", "dense_qwen")
        }

        # Independent check: existing rank-sweep and 100-seed receipts must
        # match this runner's pooled PCA calculations before the new arm counts.
        point_checks = {
            "pooled_pca_qrel": {
                "expected": expected_routing["gold_micro_recall_at_100"],
                "actual": arm_summaries["pooled_pca"]["pooled_gold_micro_recall_at_100"],
            },
            "pooled_pca_dense_top10_candidate": {
                "expected": expected_routing["dense_top10_candidate_recall_at_100"],
                "actual": arm_summaries["pooled_pca"]["query_weighted_dense_top10_candidate_recall_at_100"],
            },
            "dense_qwen_qrel": {
                "expected": expected_routing["dense_gold_micro_recall_at_100"],
                "actual": arm_summaries["dense_qwen"]["pooled_gold_micro_recall_at_100"],
            },
        }
        per_collection_checks = {}
        for name in COLLECTIONS:
            per_collection_checks[name] = {
                "qrel": {
                    "expected": expected_seed["per_collection"][name]["pca_reference"]["gold_micro_recall_at_100"],
                    "actual": arm_summaries["pooled_pca"]["per_collection"][name]["gold_micro_recall_at_100"],
                },
                "candidate": {
                    "expected": expected_seed["per_collection"][name]["pca_reference"]["dense_top10_candidate_recall_at_100"],
                    "actual": arm_summaries["pooled_pca"]["per_collection"][name]["dense_top10_candidate_recall_at_100"],
                },
            }
        max_error = max(
            abs(item["expected"] - item["actual"])
            for item in point_checks.values()
        )
        max_error = max(
            max_error,
            max(
                abs(item[metric]["expected"] - item[metric]["actual"])
                for item in per_collection_checks.values()
                for metric in ("qrel", "candidate")
            ),
        )
        if max_error > 1e-12:
            raise ValueError(f"rank-{rank} pooled baseline validation error {max_error:.3g}")

        # Independent evaluator parity for the new map, including the dense
        # baseline and pooled qrel denominator.
        from experiments.joint_corpus_v1.atlas_eval import _measure

        balanced_measure = _measure(
            balanced_atlas,
            datasets,
            all_vectors,
            device=device,
        )
        balanced_gold = balanced_measure["gold_evidence_routing"]["at_100"]
        balanced_candidate = balanced_measure["joint_collection_routing"][
            "dense_qwen_top10_recall_in_low_rank_shortlist"
        ]["recall_at_100"]
        parity_errors = {
            "balanced_qrel_micro": abs(
                balanced_gold["micro_recall_low_rank_atlas"]
                - arm_summaries["collection_balanced_pca"]["pooled_gold_micro_recall_at_100"]
            ),
            "dense_qrel_micro": abs(
                balanced_gold["micro_recall_dense_qwen"]
                - arm_summaries["dense_qwen"]["pooled_gold_micro_recall_at_100"]
            ),
            "balanced_candidate_recall": abs(
                balanced_candidate
                - arm_summaries["collection_balanced_pca"]["query_weighted_dense_top10_candidate_recall_at_100"]
            ),
            "qrel_support": abs(
                balanced_gold["gold_support_rows"]
                - arm_summaries["collection_balanced_pca"]["positive_qrel_rows"]
            ),
        }
        if max(parity_errors.values()) > 1e-12:
            raise ValueError(f"rank-{rank} balanced map evaluator parity failed: {parity_errors}")
        results_by_rank[rank_key] = {
            "fit": fit_receipt,
            "pooled_pca_generation": {
                "generation_id": generation_id,
                "manifest_sha256": _sha256(manifest_path),
            },
            "collection_balanced_pca_generation": {
                "generation_id": balanced_generation_id,
                "manifest_sha256": balanced_manifest_hash,
            },
            "point_estimates": arm_summaries,
            "pooled_pca_reproduction_validation": {
                "max_abs_metric_error": max_error,
                "status": "matched",
                "checks": {**point_checks, "per_collection": per_collection_checks},
            },
            "balanced_evaluator_parity": {
                "max_abs_metric_error": max(parity_errors.values()),
                "status": "matched",
                "checks": parity_errors,
            },
        }
        if device.type == "cuda":
            torch.cuda.empty_cache()

    bootstrap_result = paired_query_bootstrap(
        stats_by_rank,
        replicates=replicates,
        seed=seed,
    )
    payload = {
        "schema": "lsr-joint-corpus-collection-balanced-fit-v1",
        "inputs": {
            "sweep_file": sweep_path.name,
            "sweep_sha256": sweep_hash,
            "paired_bootstrap_file": bootstrap_path.name,
            "paired_bootstrap_sha256": _sha256(bootstrap_path),
            "seed_sensitivity_file": seed_sensitivity_path.name,
            "seed_sensitivity_sha256": _sha256(seed_sensitivity_path),
            "dataset_embedding_caches": {
                name: {
                    "cache_file": cache_receipts[name]["cache_file"],
                    "cache_sha256": cache_receipts[name]["cache_sha256"],
                    "cache_key": cache_receipts[name]["cache_key"],
                }
                for name in COLLECTIONS
            },
            "analysis_implementation": {
                "file": Path(__file__).name,
                "sha256": _sha256(Path(__file__).resolve()),
                "atlas_file": "atlas.py",
                "atlas_sha256": _sha256(Path(__file__).with_name("atlas.py")),
                "atlas_eval_file": "atlas_eval.py",
                "atlas_eval_sha256": _sha256(Path(__file__).with_name("atlas_eval.py")),
                "bootstrap_helper_file": "rank_sweep_bootstrap.py",
                "bootstrap_helper_sha256": _sha256(Path(__file__).with_name("rank_sweep_bootstrap.py")),
                "numpy_version": np.__version__,
                "torch_version": str(torch.__version__),
            },
        },
        "protocol": {
            "fit_corpora": list(FIT_COLLECTIONS),
            "fit_objective": "PCA under a uniform collection mixture: choose a collection uniformly, then a passage uniformly; covariance includes within- and between-collection means.",
            "evaluation_collections": list(COLLECTIONS),
            "query_evaluation_splits": {
                "scifact": "MTEB test qrels; all SciFact corpus documents participate in the unsupervised fit and joined index",
                "nfcorpus": "MTEB test qrels; all NFCorpus corpus documents participate in the unsupervised fit and joined index",
                "nano_hotpotqa": "SHA256(query_id).digest()[0] mod 5 == 0; not an official test split; all NanoHotpotQA documents participate in the unsupervised fit and joined index",
                "arguana": "MTEB test qrels; ArguAna documents are in the joined index but excluded from PCA fitting",
            },
            "query_strata": _cache_counts(datasets),
            "query_qrel_support": {
                name: {
                    "queries_with_positive_qrels": int(np.count_nonzero(stats_by_rank[ranks[0]][name]["gold_total"] > 0)),
                    "positive_qrel_rows": int(stats_by_rank[ranks[0]][name]["gold_total"].sum()),
                }
                for name in COLLECTIONS
            },
            "ranks": list(ranks),
            "slot_count": int(sweep["slot_count"]),
            "stored_document_code_dtype": "float16",
            "shortlist_size": 100,
            "qrel_metric": "micro recall over positive qrel rows local to each collection, retrieved from the top 100 in the full joined candidate universe",
            "mean_collection_qrel_metric": "arithmetic mean of four collection-specific qrel micro recalls, equal 25% weight each",
            "candidate_metric": "mean per-query fraction of dense Qwen top-10 retained in the top-100 joined Atlas shortlist",
            "bootstrap": bootstrap_result,
            "limitations": [
                "The weighted map changes only the unsupervised PCA fit objective; embeddings, documents, queries, qrels, and Atlas slot count remain fixed.",
                "The paired query intervals are conditional on the already-fitted maps, fit corpora, and four fixed held-out collections.",
                "NanoHotpotQA has 10 held-out queries and 20 positive qrel rows but receives 25% of the equal-collection estimand.",
                "Cross-collection candidates are unjudged; the qrel analysis is not an arbitrary-corpus quality claim.",
                "This is a low-rank retrieval/control experiment, not evidence of answer quality or persistent latent-world reasoning.",
            ],
        },
        "ranks": results_by_rank,
        "runtime": {
            "device": str(device),
            "cuda_device": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "cuda_version": torch.version.cuda,
            "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
            "elapsed_seconds": time.perf_counter() - started,
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parent = Path(__file__).resolve().parent
    parser.add_argument(
        "--sweep",
        type=Path,
        default=parent / "results" / "joint_corpus_atlas_rank_sweep_v2.json",
    )
    parser.add_argument(
        "--bootstrap",
        type=Path,
        default=parent / "results" / "joint_corpus_atlas_rank_sweep_v2_bootstrap.json",
    )
    parser.add_argument(
        "--seed-sensitivity",
        type=Path,
        default=parent / "results" / "joint_corpus_atlas_random_projection_seed_sensitivity_v1.json",
    )
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_EMBEDDER_PATH)
    parser.add_argument(
        "--output",
        type=Path,
        default=parent / "results" / "joint_corpus_atlas_collection_balanced_fit_v1.json",
    )
    parser.add_argument("--ranks", type=int, nargs="+", default=[128, 256])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--replicates", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20261201)
    args = parser.parse_args()
    result = run_collection_balanced_fit(
        sweep_path=args.sweep,
        bootstrap_path=args.bootstrap,
        seed_sensitivity_path=args.seed_sensitivity,
        cache_dir=args.cache_dir,
        work_dir=args.work_dir,
        output_path=args.output,
        model_path=args.model_path,
        ranks=tuple(args.ranks),
        device_name=args.device,
        replicates=args.replicates,
        seed=args.seed,
    )
    print(json.dumps({
        "ranks": {
            rank: {
                "pooled_pca": row["point_estimates"]["pooled_pca"],
                "collection_balanced_pca": row["point_estimates"]["collection_balanced_pca"],
                "dense_qwen": row["point_estimates"]["dense_qwen"],
                "validation": row["pooled_pca_reproduction_validation"],
                "paired_bootstrap": result["protocol"]["bootstrap"]["ranks"][rank],
            }
            for rank, row in result["ranks"].items()
        },
        "runtime": result["runtime"],
    }, sort_keys=True), flush=True)
    print(f"Wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
