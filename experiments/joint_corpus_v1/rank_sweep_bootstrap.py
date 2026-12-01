"""Paired, collection-stratified query bootstrap for the Atlas rank sweep.

This is conditional uncertainty for the already-fitted rank maps and the one
saved random projection per rank. It does not measure map-fitting, random-map,
corpus, or rank-selection uncertainty.
"""
from __future__ import annotations

import argparse
import gc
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
from experiments.joint_corpus_v1.atlas_eval import _load_cached_embeddings
from experiments.joint_corpus_v1.train_eval import (
    _load_mteb,
    _load_nano_hotpot,
    _positive_ids,
    _sha256_file,
)


COLLECTIONS = ("scifact", "nfcorpus", "nano_hotpotqa", "arguana")
FIT_COLLECTIONS = ("scifact", "nfcorpus", "nano_hotpotqa")
RANDOM_PROJECTION_SEED = 31


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tensor_fingerprint(named_tensors: tuple[tuple[str, torch.Tensor], ...]) -> str:
    digest = hashlib.sha256()
    for name, tensor in named_tensors:
        array = tensor.detach().cpu().contiguous().numpy()
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(array.dtype.str.encode("ascii") + b"\0")
        digest.update(json.dumps(list(array.shape)).encode("ascii") + b"\0")
        digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def _load_datasets(reference: dict[str, Any], cache_dir: Path) -> dict[str, Any]:
    receipts = reference["dataset_embedding_caches"]
    datasets = {}
    for name in COLLECTIONS:
        receipt = receipts[name]
        manifest = receipt["execution_manifest"]
        expected_revision = manifest["dataset"]["revision"]
        if name == "scifact":
            data = _load_mteb("scifact", "train", "test", revision=expected_revision)
        elif name == "nfcorpus":
            data = _load_mteb("nfcorpus", "train", "test", revision=expected_revision)
        elif name == "nano_hotpotqa":
            data = _load_nano_hotpot(revision=expected_revision)
        else:
            data = _load_mteb("arguana", "test", "test", revision=expected_revision)
        if data.revision != expected_revision or data.source_files != manifest["dataset"]["source_files_sha256"]:
            raise ValueError(f"pinned dataset source files differ for {name}")
        cache_path = cache_dir / receipt["cache_file"]
        if not cache_path.is_file() or _sha256_file(cache_path) != receipt["cache_sha256"]:
            raise ValueError(f"pinned v2 cache hash differs for {name}")
        if not _load_cached_embeddings(
            data, cache_dir=cache_dir, execution_manifest=manifest
        ):
            raise FileNotFoundError(f"pinned v2 cache could not be loaded for {name}")
        if data.document_vectors.shape[1] != 1024:
            raise ValueError(f"unexpected embedding width for {name}")
        datasets[name] = data
    return datasets


def _query_gold_positions(data: Any, local_start: int) -> tuple[list[str], list[set[int]], list[set[int]]]:
    query_ids = list(data.query_ids("test"))
    document_lookup = {doc_id: index for index, doc_id in enumerate(data.document_ids)}
    gold_positions: list[set[int]] = []
    zero_overlap_positions: list[set[int]] = []
    for query_id in query_ids:
        gold_ids = _positive_ids(data, query_id)
        positions = {
            local_start + document_lookup[doc_id]
            for doc_id in gold_ids
            if doc_id in document_lookup
        }
        terms = set(re.findall(r"[\w]+", data.queries[query_id].casefold()))
        zero_positions = {
            local_start + document_lookup[doc_id]
            for doc_id in gold_ids
            if doc_id in document_lookup
            and not terms.intersection(
                re.findall(r"[\w]+", data.chunks[document_lookup[doc_id]].text.casefold())
            )
        }
        gold_positions.append(positions)
        zero_overlap_positions.append(zero_positions)
    return query_ids, gold_positions, zero_overlap_positions


@torch.inference_mode()
def _dense_reference(
    data: Any,
    all_vectors: torch.Tensor,
    query_ids: list[str],
    gold_positions: list[set[int]],
    zero_positions: list[set[int]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    query_lookup = {query_id: index for index, query_id in enumerate(sorted(data.queries))}
    query_rows = np.asarray([query_lookup[query_id] for query_id in query_ids], dtype=np.int64)
    query_vectors = torch.as_tensor(data.query_vectors[query_rows], dtype=torch.float32, device=all_vectors.device)
    scores = query_vectors @ all_vectors.T
    top10 = torch.topk(scores, k=10, dim=1).indices.cpu().numpy()
    top100 = torch.topk(scores, k=min(100, scores.shape[1]), dim=1).indices.cpu().numpy()
    del scores, query_vectors
    dense_gold_hits = np.asarray(
        [len(gold_positions[i].intersection(top100[i].tolist())) for i in range(len(query_ids))],
        dtype=np.int32,
    )
    dense_zero_hits = np.asarray(
        [len(zero_positions[i].intersection(top100[i].tolist())) for i in range(len(query_ids))],
        dtype=np.int32,
    )
    return (
        top10,
        np.asarray([len(x) for x in gold_positions], dtype=np.int32),
        dense_gold_hits,
        np.asarray([len(x) for x in zero_positions], dtype=np.int32),
        dense_zero_hits,
    )


@torch.inference_mode()
def _atlas_hits(
    model: LowRankCorpusMap,
    codes: torch.Tensor,
    data: Any,
    query_ids: list[str],
    gold_positions: list[set[int]],
    zero_positions: list[set[int]],
    dense_top10: np.ndarray,
    *,
    device: torch.device,
) -> dict[str, np.ndarray]:
    query_lookup = {query_id: index for index, query_id in enumerate(sorted(data.queries))}
    query_rows = np.asarray([query_lookup[query_id] for query_id in query_ids], dtype=np.int64)
    query_vectors = torch.as_tensor(data.query_vectors[query_rows], dtype=torch.float32, device=device)
    query_codes = model.encode(query_vectors)
    top100 = torch.topk(query_codes @ codes.T, k=min(100, codes.shape[0]), dim=1).indices.cpu().numpy()
    candidate_hits = np.zeros(len(query_ids), dtype=np.int32)
    gold_hits = np.zeros(len(query_ids), dtype=np.int32)
    zero_hits = np.zeros(len(query_ids), dtype=np.int32)
    for i, row in enumerate(top100):
        predicted = set(row.tolist())
        candidate_hits[i] = len(set(dense_top10[i].tolist()).intersection(predicted))
        gold_hits[i] = len(gold_positions[i].intersection(predicted))
        zero_hits[i] = len(zero_positions[i].intersection(predicted))
    del query_vectors, query_codes, top100
    return {"candidate_hits": candidate_hits, "gold_hits": gold_hits, "zero_hits": zero_hits}


def _point_metrics(stats: dict[str, dict[str, dict[str, np.ndarray]]]) -> dict[str, Any]:
    total_queries = sum(len(row["gold_total"]) for row in stats["pca"].values())
    result: dict[str, Any] = {"query_count": total_queries}
    for arm, rows in stats.items():
        candidate_num = sum(int(row["candidate_hits"].sum()) for row in rows.values())
        gold_den = sum(int(row["gold_total"].sum()) for row in rows.values())
        gold_num = sum(int(row["gold_hits"].sum()) for row in rows.values())
        zero_den = sum(int(row["zero_total"].sum()) for row in rows.values())
        zero_num = sum(int(row["zero_hits"].sum()) for row in rows.values())
        result[arm] = {
            "dense_top10_candidate_recall_at_100": candidate_num / (10 * total_queries),
            "gold_micro_recall_at_100": gold_num / max(gold_den, 1),
            "dense_gold_micro_recall_at_100": sum(
                int(row["dense_gold_hits"].sum()) for row in rows.values()
            ) / max(gold_den, 1),
            "zero_overlap_gold_recall_at_100": zero_num / max(zero_den, 1),
            "dense_zero_overlap_gold_recall_at_100": sum(
                int(row["dense_zero_hits"].sum()) for row in rows.values()
            ) / max(zero_den, 1),
            "gold_support_rows": gold_den,
            "zero_overlap_support_rows": zero_den,
        }
    return result


def _mean_collection_micro_qrel(
    collection_stats: dict[str, dict[str, np.ndarray]],
    *,
    hit_field: str = "gold_hits",
) -> float:
    recalls = []
    for row in collection_stats.values():
        denominator = int(row["gold_total"].sum())
        if denominator <= 0:
            raise ValueError("mean-collection qrel recall requires positive support in every collection")
        recalls.append(int(row[hit_field].sum()) / denominator)
    if not recalls:
        raise ValueError("mean-collection qrel recall needs at least one collection")
    return float(np.mean(recalls))


def _bootstrap(
    stats_by_rank: dict[int, dict[str, dict[str, dict[str, np.ndarray]]]],
    *,
    replicates: int,
    seed: int,
    chunk_size: int = 500,
) -> dict[str, np.ndarray]:
    ranks = tuple(stats_by_rank)
    collections = tuple(next(iter(stats_by_rank.values()))["pca"])
    rng = np.random.default_rng(seed)
    total_queries = sum(
        len(stats_by_rank[ranks[0]]["pca"][name]["gold_total"])
        for name in collections
    )
    output: dict[str, np.ndarray] = {}
    for rank in ranks:
        for arm in ("pca", "random_orthogonal"):
            for metric in ("candidate", "gold", "zero"):
                output[f"rank{rank}.{arm}.{metric}"] = np.empty(replicates, dtype=np.float64)
        output[f"rank{rank}.dense.gold"] = np.empty(replicates, dtype=np.float64)
        output[f"rank{rank}.dense.zero"] = np.empty(replicates, dtype=np.float64)
        output[f"rank{rank}.pca_minus_dense.gold"] = np.empty(replicates, dtype=np.float64)
        output[f"rank{rank}.pca_minus_random.gold"] = np.empty(replicates, dtype=np.float64)
        output[f"rank{rank}.pca_minus_dense.zero"] = np.empty(replicates, dtype=np.float64)
        output[f"rank{rank}.pca_minus_random.zero"] = np.empty(replicates, dtype=np.float64)
        for arm in ("pca", "random_orthogonal", "dense"):
            output[f"rank{rank}.mean_collection_micro_qrel.{arm}"] = np.empty(replicates, dtype=np.float64)
        output[f"rank{rank}.mean_collection_micro_qrel.pca_minus_dense"] = np.empty(replicates, dtype=np.float64)
        output[f"rank{rank}.mean_collection_micro_qrel.pca_minus_random"] = np.empty(replicates, dtype=np.float64)

    for batch_start in range(0, replicates, chunk_size):
        count = min(chunk_size, replicates - batch_start)
        totals: dict[str, dict[str, np.ndarray]] = {}
        for rank in ranks:
            totals[f"rank{rank}"] = {
                "candidate_pca": np.zeros(count), "candidate_random_orthogonal": np.zeros(count),
                "gold_den": np.zeros(count), "gold_dense": np.zeros(count),
                "gold_pca": np.zeros(count), "gold_random_orthogonal": np.zeros(count),
                "zero_den": np.zeros(count), "zero_dense": np.zeros(count),
                "zero_pca": np.zeros(count), "zero_random_orthogonal": np.zeros(count),
                "mean_collection_pca": np.zeros(count),
                "mean_collection_dense": np.zeros(count),
                "mean_collection_random_orthogonal": np.zeros(count),
            }
        for collection in collections:
            n = len(stats_by_rank[ranks[0]]["pca"][collection]["gold_total"])
            draw = rng.integers(0, n, size=(count, n), endpoint=False)
            for rank in ranks:
                record = totals[f"rank{rank}"]
                pca = stats_by_rank[rank]["pca"][collection]
                random = stats_by_rank[rank]["random_orthogonal"][collection]
                record["candidate_pca"] += pca["candidate_hits"][draw].sum(axis=1)
                record["candidate_random_orthogonal"] += random["candidate_hits"][draw].sum(axis=1)
                record["gold_den"] += pca["gold_total"][draw].sum(axis=1)
                record["gold_dense"] += pca["dense_gold_hits"][draw].sum(axis=1)
                record["gold_pca"] += pca["gold_hits"][draw].sum(axis=1)
                record["gold_random_orthogonal"] += random["gold_hits"][draw].sum(axis=1)
                sampled_gold_den = np.maximum(pca["gold_total"][draw].sum(axis=1), 1)
                record["mean_collection_pca"] += pca["gold_hits"][draw].sum(axis=1) / sampled_gold_den
                record["mean_collection_dense"] += pca["dense_gold_hits"][draw].sum(axis=1) / sampled_gold_den
                record["mean_collection_random_orthogonal"] += random["gold_hits"][draw].sum(axis=1) / sampled_gold_den
                record["zero_den"] += pca["zero_total"][draw].sum(axis=1)
                record["zero_dense"] += pca["dense_zero_hits"][draw].sum(axis=1)
                record["zero_pca"] += pca["zero_hits"][draw].sum(axis=1)
                record["zero_random_orthogonal"] += random["zero_hits"][draw].sum(axis=1)

        for rank in ranks:
            record = totals[f"rank{rank}"]
            start = batch_start
            stop = start + count
            pca_candidate = record["candidate_pca"] / (10 * total_queries)
            random_candidate = record["candidate_random_orthogonal"] / (10 * total_queries)
            gold_den = np.maximum(record["gold_den"], 1)
            pca_gold = record["gold_pca"] / gold_den
            random_gold = record["gold_random_orthogonal"] / gold_den
            dense_gold = record["gold_dense"] / gold_den
            zero_den = np.maximum(record["zero_den"], 1)
            pca_zero = record["zero_pca"] / zero_den
            random_zero = record["zero_random_orthogonal"] / zero_den
            dense_zero = record["zero_dense"] / zero_den
            key = f"rank{rank}"
            output[f"{key}.pca.candidate"][start:stop] = pca_candidate
            output[f"{key}.random_orthogonal.candidate"][start:stop] = random_candidate
            output[f"{key}.pca.gold"][start:stop] = pca_gold
            output[f"{key}.random_orthogonal.gold"][start:stop] = random_gold
            output[f"{key}.dense.gold"][start:stop] = dense_gold
            output[f"{key}.pca.zero"][start:stop] = pca_zero
            output[f"{key}.random_orthogonal.zero"][start:stop] = random_zero
            output[f"{key}.dense.zero"][start:stop] = dense_zero
            output[f"{key}.pca_minus_dense.gold"][start:stop] = pca_gold - dense_gold
            output[f"{key}.pca_minus_random.gold"][start:stop] = pca_gold - random_gold
            output[f"{key}.pca_minus_dense.zero"][start:stop] = pca_zero - dense_zero
            output[f"{key}.pca_minus_random.zero"][start:stop] = pca_zero - random_zero
            mean_pca = record["mean_collection_pca"] / len(collections)
            mean_dense = record["mean_collection_dense"] / len(collections)
            mean_random = record["mean_collection_random_orthogonal"] / len(collections)
            output[f"{key}.mean_collection_micro_qrel.pca"][start:stop] = mean_pca
            output[f"{key}.mean_collection_micro_qrel.dense"][start:stop] = mean_dense
            output[f"{key}.mean_collection_micro_qrel.random_orthogonal"][start:stop] = mean_random
            output[f"{key}.mean_collection_micro_qrel.pca_minus_dense"][start:stop] = mean_pca - mean_dense
            output[f"{key}.mean_collection_micro_qrel.pca_minus_random"][start:stop] = mean_pca - mean_random
    return output


def _estimate(point: float, samples: np.ndarray, *, scale: float = 1.0) -> dict[str, float]:
    lower, upper = np.quantile(samples, [0.025, 0.975])
    return {"estimate": float(point * scale), "ci95_percentile": [float(lower * scale), float(upper * scale)]}


def run_bootstrap(
    *,
    sweep_path: Path,
    cache_dir: Path | None = None,
    work_dir: Path | None = None,
    output_path: Path | None = None,
    device_name: str = "cuda",
    replicates: int = 10_000,
    seed: int = 20261201,
) -> dict[str, Any]:
    started = time.perf_counter()
    sweep_path = sweep_path.resolve()
    sweep = json.loads(sweep_path.read_text(encoding="utf-8"))
    cache_dir = cache_dir or Path(tempfile.gettempdir()) / sweep["cache_directory_name"]
    work_dir = work_dir or Path(tempfile.gettempdir()) / "lsr_joint_corpus_rank_sweep_v2"
    output_path = output_path or sweep_path.with_name("joint_corpus_atlas_rank_sweep_v2_bootstrap.json")
    ranks = tuple(row["rank"] for row in sweep["ranks"])
    if len(ranks) != 5 or len(set(ranks)) != len(ranks):
        raise ValueError("expected the five unique checked-in rank-sweep arms")
    if replicates < 2_000:
        raise ValueError("use at least 2,000 bootstrap replicates")
    if not torch.cuda.is_available() and device_name.startswith("cuda"):
        device_name = "cpu"
    device = torch.device(device_name)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        torch.cuda.reset_peak_memory_stats(device)

    datasets = _load_datasets(sweep, cache_dir)
    all_vectors_np = np.concatenate([datasets[name].document_vectors for name in COLLECTIONS], axis=0)
    all_vectors = torch.as_tensor(all_vectors_np, dtype=torch.float32, device=device)
    fit_matrix = np.concatenate([datasets[name].document_vectors for name in FIT_COLLECTIONS], axis=0)

    dense_by_collection: dict[str, dict[str, np.ndarray]] = {}
    query_gold: dict[str, tuple[list[str], list[set[int]], list[set[int]]]] = {}
    offset = 0
    for name in COLLECTIONS:
        data = datasets[name]
        query_ids, gold_positions, zero_positions = _query_gold_positions(data, offset)
        query_gold[name] = (query_ids, gold_positions, zero_positions)
        top10, gold_total, dense_gold_hits, zero_total, dense_zero_hits = _dense_reference(
            data, all_vectors, query_ids, gold_positions, zero_positions
        )
        dense_by_collection[name] = {
            "top10": top10,
            "gold_total": gold_total,
            "dense_gold_hits": dense_gold_hits,
            "zero_total": zero_total,
            "dense_zero_hits": dense_zero_hits,
        }
        offset += len(data.chunks)

    stats_by_rank: dict[int, dict[str, dict[str, dict[str, np.ndarray]]]] = {}
    provenance: dict[str, Any] = {}
    reference_rows = {row["rank"]: row for row in sweep["ranks"]}
    for rank in ranks:
        rank_dir = work_dir / f"rank{rank}_atlas"
        generation_id = (rank_dir / "CURRENT").read_text(encoding="utf-8").strip()
        expected_generation_id = reference_rows[rank].get("generation_id")
        if generation_id != expected_generation_id:
            raise ValueError(
                f"rank-{rank} Atlas generation differs from the checked-in sweep: "
                f"expected {expected_generation_id!r}, got {generation_id!r}"
            )
        atlas = CorpusAtlas.load(rank_dir, generation_id=generation_id, device=device)
        if atlas.model.rank != rank or len(atlas.records) != len(all_vectors_np):
            raise ValueError(f"saved rank-{rank} Atlas has unexpected shape")
        ref_result_path = work_dir / f"rank{rank}_result.json"
        ref_result = json.loads(ref_result_path.read_text(encoding="utf-8"))
        if ref_result["generation_id"] != generation_id:
            raise ValueError(f"rank-{rank} summary points at a different Atlas generation")
        generation_manifest_path = rank_dir / "generations" / generation_id / "manifest.json"
        provenance[str(rank)] = {
            "generation_id": generation_id,
            "generation_manifest_sha256": _sha256(generation_manifest_path),
            "rank_result_sha256": _sha256(ref_result_path),
            "rank_result_generation_id": ref_result["generation_id"],
        }

        rank_stats = {"pca": {}, "random_orthogonal": {}}
        random_map_fingerprint = None
        for arm, model, codes in (
            ("pca", atlas.model, atlas.codes.to(device=device, dtype=torch.float32)),
            ("random_orthogonal", None, None),
        ):
            if arm == "random_orthogonal":
                model = LowRankCorpusMap(input_width=all_vectors.shape[1], rank=rank)
                model.fit_random(torch.as_tensor(fit_matrix), seed=RANDOM_PROJECTION_SEED, device=device)
                random_map_fingerprint = _tensor_fingerprint((
                    ("mean", model.mean),
                    ("components", model.components),
                    ("explained_variance_ratio", model.explained_variance_ratio),
                ))
                # CorpusAtlas.build stores source codes as float16, and _measure
                # promotes those stored codes back to float32 for scoring.
                codes = model.encode(all_vectors).detach().to(device="cpu", dtype=torch.float16).to(device=device, dtype=torch.float32)
            for name in COLLECTIONS:
                data = datasets[name]
                query_ids, gold_positions, zero_positions = query_gold[name]
                measured = _atlas_hits(
                    model,
                    codes,
                    data,
                    query_ids,
                    gold_positions,
                    zero_positions,
                    dense_by_collection[name]["top10"],
                    device=device,
                )
                rank_stats[arm][name] = {
                    **measured,
                    "gold_total": dense_by_collection[name]["gold_total"],
                    "dense_gold_hits": dense_by_collection[name]["dense_gold_hits"],
                    "zero_total": dense_by_collection[name]["zero_total"],
                    "dense_zero_hits": dense_by_collection[name]["dense_zero_hits"],
                }
            del model, codes
            if device.type == "cuda":
                torch.cuda.empty_cache()
            gc.collect()
        provenance[str(rank)]["random_projection_control"] = {
            "seed": RANDOM_PROJECTION_SEED,
            "device": str(device),
            "map_tensor_sha256": random_map_fingerprint,
            "stored_code_dtype": "float16",
        }
        stats_by_rank[rank] = rank_stats
        del atlas
        if device.type == "cuda":
            torch.cuda.empty_cache()

    points = {rank: _point_metrics(stats_by_rank[rank]) for rank in ranks}
    first = points[ranks[0]]["pca"]
    query_count = points[ranks[0]]["query_count"]
    if query_count != 2034:
        raise ValueError(f"held-out query count changed: {query_count}")
    if first["gold_support_rows"] != 14094:
        raise ValueError(f"positive qrel support changed: {first['gold_support_rows']}")
    if first["zero_overlap_support_rows"] != 7617:
        raise ValueError(f"zero-overlap support changed: {first['zero_overlap_support_rows']}")

    max_abs_error = 0.0
    validation: dict[str, Any] = {
        "query_count": query_count,
        "gold_support_rows": first["gold_support_rows"],
        "zero_overlap_support_rows": first["zero_overlap_support_rows"],
        "ranks": {},
    }
    for rank in ranks:
        row = reference_rows[rank]
        validation["ranks"][str(rank)] = {}
        for arm, key in (("pca", "pca"), ("random_orthogonal", "random_orthogonal")):
            actual = points[rank][arm]
            expected = row[key]
            fields = (
                "dense_top10_candidate_recall_at_100",
                "gold_micro_recall_at_100",
                "dense_gold_micro_recall_at_100",
                "zero_overlap_gold_recall_at_100",
                "dense_zero_overlap_gold_recall_at_100",
            )
            errors = {field: abs(actual[field] - float(expected[field])) for field in fields}
            max_abs_error = max(max_abs_error, *errors.values())
            if actual["gold_support_rows"] != expected["gold_support_rows"]:
                raise ValueError(f"rank-{rank} {arm} gold support disagrees with checked-in sweep")
            if actual["zero_overlap_support_rows"] != expected["zero_overlap_support_rows"]:
                raise ValueError(f"rank-{rank} {arm} zero-overlap support disagrees with checked-in sweep")
            if max(errors.values()) > 1e-9:
                raise ValueError(f"rank-{rank} {arm} point estimates differ from sweep: {errors}")
            validation["ranks"][str(rank)][arm] = {"max_abs_metric_error": max(errors.values()), "status": "matched"}
    validation["max_abs_metric_error"] = max_abs_error
    validation["status"] = "passed"

    bootstrap = _bootstrap(stats_by_rank, replicates=replicates, seed=seed)
    result_ranks: dict[str, Any] = {}

    def add_metric(point: float, key: str, *, scale: float = 1.0) -> dict[str, float]:
        return _estimate(point, bootstrap[key], scale=scale)

    for rank in ranks:
        point = points[rank]
        key = f"rank{rank}"
        pca_mean_collection_qrel = _mean_collection_micro_qrel(stats_by_rank[rank]["pca"])
        random_mean_collection_qrel = _mean_collection_micro_qrel(
            stats_by_rank[rank]["random_orthogonal"]
        )
        dense_mean_collection_qrel = _mean_collection_micro_qrel(
            stats_by_rank[rank]["pca"], hit_field="dense_gold_hits"
        )
        per_collection_qrel = {}
        for name in COLLECTIONS:
            pca_row = stats_by_rank[rank]["pca"][name]
            random_row = stats_by_rank[rank]["random_orthogonal"][name]
            support = int(pca_row["gold_total"].sum())
            per_collection_qrel[name] = {
                "positive_qrel_rows": support,
                "pca_recall": int(pca_row["gold_hits"].sum()) / support,
                "random_orthogonal_recall": int(random_row["gold_hits"].sum()) / support,
                "dense_recall": int(pca_row["dense_gold_hits"].sum()) / support,
            }
        result_ranks[str(rank)] = {
            "pca": {
                "dense_top10_candidate_recall_at_100": add_metric(
                    point["pca"]["dense_top10_candidate_recall_at_100"], f"{key}.pca.candidate"
                ),
                "gold_micro_recall_at_100": add_metric(
                    point["pca"]["gold_micro_recall_at_100"], f"{key}.pca.gold"
                ),
                "zero_overlap_gold_recall_at_100": add_metric(
                    point["pca"]["zero_overlap_gold_recall_at_100"], f"{key}.pca.zero"
                ),
                "gold_micro_delta_vs_dense_percentage_points": add_metric(
                    point["pca"]["gold_micro_recall_at_100"] - point["pca"]["dense_gold_micro_recall_at_100"],
                    f"{key}.pca_minus_dense.gold",
                    scale=100,
                ),
                "gold_micro_delta_vs_random_percentage_points": add_metric(
                    point["pca"]["gold_micro_recall_at_100"] - point["random_orthogonal"]["gold_micro_recall_at_100"],
                    f"{key}.pca_minus_random.gold",
                    scale=100,
                ),
                "zero_overlap_delta_vs_dense_percentage_points": add_metric(
                    point["pca"]["zero_overlap_gold_recall_at_100"] - point["pca"]["dense_zero_overlap_gold_recall_at_100"],
                    f"{key}.pca_minus_dense.zero",
                    scale=100,
                ),
                "zero_overlap_delta_vs_random_percentage_points": add_metric(
                    point["pca"]["zero_overlap_gold_recall_at_100"] - point["random_orthogonal"]["zero_overlap_gold_recall_at_100"],
                    f"{key}.pca_minus_random.zero",
                    scale=100,
                ),
                "support": {
                    "queries": point["query_count"],
                    "positive_qrel_rows": point["pca"]["gold_support_rows"],
                    "zero_overlap_positive_rows": point["pca"]["zero_overlap_support_rows"],
                },
            },
            "random_orthogonal": {
                "dense_top10_candidate_recall_at_100": add_metric(
                    point["random_orthogonal"]["dense_top10_candidate_recall_at_100"],
                    f"{key}.random_orthogonal.candidate",
                ),
                "gold_micro_recall_at_100": add_metric(
                    point["random_orthogonal"]["gold_micro_recall_at_100"], f"{key}.random_orthogonal.gold"
                ),
                "zero_overlap_gold_recall_at_100": add_metric(
                    point["random_orthogonal"]["zero_overlap_gold_recall_at_100"], f"{key}.random_orthogonal.zero"
                ),
            },
            "dense_baseline": {
                "gold_micro_recall_at_100": add_metric(
                    point["pca"]["dense_gold_micro_recall_at_100"], f"{key}.dense.gold"
                ),
                "zero_overlap_gold_recall_at_100": add_metric(
                    point["pca"]["dense_zero_overlap_gold_recall_at_100"], f"{key}.dense.zero"
                ),
            },
            "mean_collection_micro_qrel_recall_at_100": {
                "definition": "unweighted mean of the four collection-specific micro qrel recalls; each fixed collection has 25% weight",
                "pca": add_metric(
                    pca_mean_collection_qrel,
                    f"{key}.mean_collection_micro_qrel.pca",
                ),
                "random_orthogonal": add_metric(
                    random_mean_collection_qrel,
                    f"{key}.mean_collection_micro_qrel.random_orthogonal",
                ),
                "dense_baseline": add_metric(
                    dense_mean_collection_qrel,
                    f"{key}.mean_collection_micro_qrel.dense",
                ),
                "pca_delta_vs_dense_percentage_points": add_metric(
                    pca_mean_collection_qrel - dense_mean_collection_qrel,
                    f"{key}.mean_collection_micro_qrel.pca_minus_dense",
                    scale=100,
                ),
                "pca_delta_vs_random_percentage_points": add_metric(
                    pca_mean_collection_qrel - random_mean_collection_qrel,
                    f"{key}.mean_collection_micro_qrel.pca_minus_random",
                    scale=100,
                ),
                "per_collection": per_collection_qrel,
                "support": {
                    name: {
                        "queries": len(stats_by_rank[rank]["pca"][name]["gold_total"]),
                        "positive_qrel_rows": int(stats_by_rank[rank]["pca"][name]["gold_total"].sum()),
                    }
                    for name in COLLECTIONS
                },
                "caveat": "NanoHotpotQA has only 10 queries and receives 25% weight in this fixed-four-collection mean.",
            },
        }

    rank_contrasts: dict[str, Any] = {}
    def paired_rank_delta(metric: str, low: int, high: int, scale: float = 100) -> dict[str, Any]:
        if metric == "mean_collection_micro_qrel":
            samples = (
                bootstrap[f"rank{high}.mean_collection_micro_qrel.pca"]
                - bootstrap[f"rank{low}.mean_collection_micro_qrel.pca"]
            )
            low_point = _mean_collection_micro_qrel(stats_by_rank[low]["pca"])
            high_point = _mean_collection_micro_qrel(stats_by_rank[high]["pca"])
        else:
            samples = bootstrap[f"rank{high}.pca.{metric}"] - bootstrap[f"rank{low}.pca.{metric}"]
            field = {
                "gold": "gold_micro_recall_at_100",
                "zero": "zero_overlap_gold_recall_at_100",
                "candidate": "dense_top10_candidate_recall_at_100",
            }[metric]
            low_point = points[low]["pca"][field]
            high_point = points[high]["pca"][field]
        lower, upper = np.quantile(samples, [0.025, 0.975])
        return {
            "estimate": float((high_point - low_point) * scale),
            "ci95_percentile": [float(lower * scale), float(upper * scale)],
        }

    for low, high in ((128, 256), (128, 512)):
        if low not in points or high not in points:
            continue
        rank_contrasts[f"rank{high}_minus_rank{low}"] = {
            "pca_gold_micro_recall_at_100_delta_percentage_points": paired_rank_delta("gold", low, high),
            "pca_mean_collection_micro_qrel_delta_percentage_points": paired_rank_delta(
                "mean_collection_micro_qrel", low, high
            ),
            "pca_zero_overlap_recall_at_100_delta_percentage_points": paired_rank_delta("zero", low, high),
            "pca_candidate_recall_at_100_delta_percentage_points": paired_rank_delta("candidate", low, high),
        }

    receipts = sweep["dataset_embedding_caches"]
    output = {
        "schema": "lsr-joint-corpus-rank-sweep-query-bootstrap-v1",
        "inputs": {
            "sweep_file": sweep_path.name,
            "sweep_sha256": _sha256(sweep_path),
            "analysis_implementation": {
                "file": Path(__file__).name,
                "sha256": _sha256(Path(__file__).resolve()),
                "numpy_version": np.__version__,
                "torch_version": str(torch.__version__),
            },
            "cache_directory_name": cache_dir.name,
            "dataset_embedding_caches": {
                name: {"cache_file": receipts[name]["cache_file"], "cache_sha256": receipts[name]["cache_sha256"]}
                for name in COLLECTIONS
            },
            "rank_artifacts": provenance,
        },
        "protocol": {
            "resampling_unit": "held-out query cluster; all positive qrel rows for a query stay together",
            "strata": {name: len(datasets[name].query_ids("test")) for name in COLLECTIONS},
            "draws_per_stratum": "fixed to the observed held-out query count in that collection",
            "pairing": "same within-collection query draws are reused for all ranks, PCA, random, and dense arms",
            "replicates": replicates,
            "seed": seed,
            "interval": "95% percentile bootstrap interval",
            "candidate_metric": "mean per-query overlap fraction: dense Qwen top-10 present in joined Atlas top-100",
            "qrel_metrics": "ratio of summed retrieved positive qrel rows to summed positive qrel rows; query-cluster draws, then recompute the ratio",
            "mean_collection_micro_qrel": "within each bootstrap replicate compute each collection's micro qrel ratio, then average the four ratios with equal collection weight; same query draws across arms/ranks",
            "zero_overlap": "same micro ratio over positive qrel rows with no exact casefolded Unicode-word overlap",
            "paired_delta_units": "percentage points",
            "conditioning": "conditional on fixed v2 embeddings, saved PCA maps/Atlas generations, and one fixed random orthogonal map per rank",
            "limitations": [
                "Bootstrap intervals do not include map fitting, random projection seed, corpus sampling, or embedding uncertainty.",
                "NanoHotpotQA contributes only 10 held-out queries, so its stratum is especially unstable.",
                "No equal-collection zero-overlap mean is reported: ArguAna and NanoHotpotQA have no zero-overlap support, and SciFact contributes only two such rows.",
                "The rank and metric family was inspected before this post-hoc bootstrap; intervals are descriptive and do not correct rank selection or multiple comparisons.",
                "The four public retrieval collections do not establish performance on arbitrary private corpora or answer quality.",
            ],
        },
        "point_estimate_validation": validation,
        "ranks": result_ranks,
        "paired_rank_contrasts": rank_contrasts,
        "runtime": {
            "device": str(device),
            "torch": torch.__version__,
            "cuda_device": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
            "elapsed_seconds": time.perf_counter() - started,
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep", type=Path, default=Path(__file__).resolve().parent / "results" / "joint_corpus_atlas_rank_sweep_v2.json")
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--work-dir", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--replicates", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20261201)
    args = parser.parse_args()
    result = run_bootstrap(
        sweep_path=args.sweep,
        cache_dir=args.cache_dir,
        work_dir=args.work_dir,
        output_path=args.output,
        device_name=args.device,
        replicates=args.replicates,
        seed=args.seed,
    )
    print(json.dumps({"validation": result["point_estimate_validation"], "ranks": result["ranks"], "rank_contrasts": result["paired_rank_contrasts"], "runtime": result["runtime"]}, sort_keys=True), flush=True)
    print(f"Wrote {args.output or Path(args.sweep).resolve().with_name('joint_corpus_atlas_rank_sweep_v2_bootstrap.json')}", flush=True)


if __name__ == "__main__":
    main()
