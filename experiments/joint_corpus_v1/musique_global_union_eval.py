"""Search one global, source-disjoint MuSiQue paragraph union with a frozen map.

Unlike ``musique_transfer_eval``, this ranks each question against every
paragraph contributed by the clean task slice, not only its original pool.
The benchmark labels positives only inside each task's supplied pool, so
metrics are known-support recall, not precision over the cross-task union.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time

import numpy as np
import torch

from experiments.joint_corpus_v1.atlas import LowRankCorpusMap
from experiments.joint_corpus_v1.embedder import Qwen3TextEmbedder
from experiments.joint_corpus_v1.musique_transfer_eval import (
    DATASET_REVISION,
    DEFAULT_CACHE,
    DEFAULT_EMBEDDER_PATH,
    DEFAULT_MAP,
    _cluster_bootstrap_delta,
    _sha256_bytes,
    _support_cluster_ids,
    audit_fit_overlap,
    load_pinned_fit_corpora,
    prepare_inputs,
    validate_embedding_manifest_against_fit,
)
from experiments.joint_corpus_v1.train_eval import (
    build_embedding_execution_manifest,
    embed_dataset,
)


DEFAULT_OUTPUT = Path(__file__).resolve().parent / "results" / "joint_corpus_musique_global_union_v1.json"
CUTOFFS = (1, 4, 8, 16, 20, 32, 64, 100, 256, 512)
BOOTSTRAP_CUTOFFS = (4, 8, 16, 20, 100)
MAX_LENGTH = 384


@torch.inference_mode()
def _global_topk(
    queries: torch.Tensor,
    documents: torch.Tensor,
    *,
    top_k: int,
    batch_size: int = 32,
) -> np.ndarray:
    """Stable inner-product rankings over the same global document list."""
    if queries.ndim != 2 or documents.ndim != 2 or queries.shape[1] != documents.shape[1]:
        raise ValueError("query and document vectors must be compatible matrices")
    if top_k <= 0 or not len(documents) or top_k > len(documents):
        raise ValueError("top_k must fit the nonempty global document list")
    rankings = []
    for start in range(0, len(queries), batch_size):
        scores = queries[start:start + batch_size] @ documents.T
        rankings.append(torch.argsort(scores, dim=1, descending=True, stable=True)[:, :top_k]
                        .cpu().numpy().astype(np.int32, copy=False))
    return np.concatenate(rankings, axis=0)


def _arm_stats(
    rankings: np.ndarray,
    support_mask: np.ndarray,
    dense_rankings: np.ndarray,
    dense_sets_by_cutoff: dict[int, list[set[int]]],
) -> tuple[dict[str, dict], dict[int, dict[str, np.ndarray]]]:
    if rankings.ndim != 2 or support_mask.ndim != 2 or rankings.shape[0] != support_mask.shape[0]:
        raise ValueError("rankings and support mask must share the query dimension")
    support_total = support_mask.sum(axis=1).astype(np.int32)
    if np.any(support_total == 0):
        raise ValueError("every evaluated query needs at least one known support passage")
    row_ids = np.arange(len(rankings))[:, None]
    summaries: dict[str, dict] = {}
    task_values: dict[int, dict[str, np.ndarray]] = {}
    for cutoff in CUTOFFS:
        top = rankings[:, :cutoff]
        hits = support_mask[row_ids, top].sum(axis=1).astype(np.int32)
        # Compare identities at the same cutoff, not against the wider dense
        # receipt retained for the largest cutoff.
        dense_sets = dense_sets_by_cutoff[cutoff]
        retained = np.fromiter(
            (len(set(row.tolist()) & dense_sets[index])
             for index, row in enumerate(top)),
            dtype=np.int32,
            count=len(top),
        )
        recall = hits / support_total
        complete = hits == support_total
        total_support = int(support_total.sum())
        summaries[str(cutoff)] = {
            "task_count": len(rankings),
            "support_documents": total_support,
            "support_recall_micro": float(hits.sum() / total_support),
            "support_recall_query_macro": float(recall.mean()),
            "complete_support_rate": float(complete.mean()),
            "dense_topk_retention_micro": float(retained.sum() / (len(top) * cutoff)),
        }
        task_values[cutoff] = {
            "support_hits": hits,
            "support_total": support_total,
            "support_recall": recall,
            "complete_support": complete,
            "dense_topk_retained": retained,
        }
    return summaries, task_values


def _gpu_temperature() -> int | None:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            check=True, capture_output=True, text=True, timeout=5,
        )
        return int(result.stdout.strip().splitlines()[0])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def _cool_if_needed(threshold_c: int = 82, resume_c: int = 78) -> tuple[int | None, float]:
    temperature = _gpu_temperature()
    cooldown = 0.0
    if temperature is None or temperature < threshold_c:
        return temperature, cooldown
    print(f"GPU reached {temperature} C; pausing projections until below {resume_c} C", flush=True)
    while temperature is not None and temperature >= resume_c:
        time.sleep(10)
        cooldown += 10.0
        temperature = _gpu_temperature()
    return temperature, cooldown


def run(
    *,
    dataset_path: Path,
    map_path: Path = DEFAULT_MAP,
    embedder_path: Path = DEFAULT_EMBEDDER_PATH,
    cache_dir: Path = DEFAULT_CACHE,
    output_path: Path = DEFAULT_OUTPUT,
    device_name: str = "cuda",
    batch_size: int = 4,
    shard_size: int = 128,
    start_index: int = 150,
) -> dict:
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite existing result: {output_path}")
    started = time.perf_counter()
    inputs = prepare_inputs(dataset_path, start_index=start_index)
    map_manifest, fit_corpora = load_pinned_fit_corpora(map_path)
    overlap = audit_fit_overlap(inputs, fit_corpora)
    group_indices = {
        "source_disjoint": np.asarray([
            index for index, task_id in enumerate(inputs.task_ids)
            if not overlap["task_flags"][task_id]["any_candidate_fit_overlap"]
        ], dtype=np.int32),
    }
    if not len(group_indices["source_disjoint"]):
        raise ValueError("source-disjoint MuSiQue retrieval slice is empty")

    device = torch.device(device_name)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was selected but is unavailable")
        torch.cuda.reset_peak_memory_stats()
    embedder = Qwen3TextEmbedder(
        embedder_path, device=device_name, batch_size=batch_size,
        max_length=MAX_LENGTH, local_files_only=True,
    )
    live_manifest = build_embedding_execution_manifest(
        inputs.dataset, model_path=Path(embedder.model_path), tokenizer=embedder.tokenizer,
        device=embedder.device, batch_size=embedder.batch_size,
        max_length=MAX_LENGTH, shard_size=shard_size,
    )
    validate_embedding_manifest_against_fit(map_manifest, live_manifest)
    embedding_receipt = embed_dataset(
        inputs.dataset, embedder, cache_dir=cache_dir, max_length=MAX_LENGTH,
        shard_size=shard_size, pause_seconds=0.0, execution_manifest=live_manifest,
    )
    embedding_max_temperature = embedder.maximum_temperature_c
    embedding_cooldown_seconds = embedder.cooldown_seconds
    del embedder
    if device.type == "cuda":
        torch.cuda.empty_cache()

    query_vector_index = {task_id: index for index, task_id in enumerate(sorted(inputs.dataset.queries))}
    group_data = {}
    ranking_start = time.perf_counter()
    map_model = LowRankCorpusMap.load(map_path, device=device)
    if map_model.input_width != 1024 or map_model.rank != 128:
        raise ValueError("global-union assay is registered for the frozen rank-128, width-1024 map")
    mean = map_model.mean.to(device=device, dtype=torch.float32)
    components = map_model.components.to(device=device, dtype=torch.float32)
    peak_temperature = embedding_max_temperature
    current_temperature = _gpu_temperature()
    if current_temperature is not None:
        peak_temperature = max(peak_temperature or current_temperature, current_temperature)
    total_cooldown_seconds = embedding_cooldown_seconds
    for group, selected_indices in group_indices.items():
        task_ids = tuple(inputs.task_ids[index] for index in selected_indices)
        input_to_union = sorted(set(
            int(inputs.task_document_positions[index, position])
            for index in selected_indices
            for position in np.flatnonzero(inputs.task_valid_positions[index])
        ))
        if len(input_to_union) < max(CUTOFFS):
            raise ValueError(f"{group} global union is smaller than the largest requested cutoff")
        query_vectors = np.stack([
            inputs.dataset.query_vectors[query_vector_index[task_id]] for task_id in task_ids
        ]).astype(np.float32, copy=False)
        document_vectors = inputs.dataset.document_vectors[input_to_union].astype(np.float32, copy=False)
        if not np.isfinite(query_vectors).all() or not np.isfinite(document_vectors).all():
            raise ValueError("embedding cache contains nonfinite vectors")
        query = torch.as_tensor(query_vectors, dtype=torch.float32, device=device)
        documents = torch.as_tensor(document_vectors, dtype=torch.float32, device=device)
        dense_rank = _global_topk(query, documents, top_k=max(CUTOFFS))
        pca_query = (query - mean) @ components.T
        pca_documents = ((documents - mean) @ components.T).to(torch.float16).to(torch.float32)
        pca_rank = _global_topk(pca_query, pca_documents, top_k=max(CUTOFFS))

        # Read gold support IDs only after both complete-union rankings are frozen.
        union_position = {source_position: index for index, source_position in enumerate(input_to_union)}
        support_mask = np.zeros((len(task_ids), len(input_to_union)), dtype=np.bool_)
        selected_supports = {task_id: inputs.gold_supports[task_id] for task_id in task_ids}
        support_occurrences = 0
        for output_index, input_index in enumerate(selected_indices):
            source_row = inputs.source_rows[int(input_index)]
            task_id = source_row["id"]
            support_ids = selected_supports[task_id]
            support_occurrences += len(support_ids)
            available = {paragraph["idx"] for paragraph in source_row["paragraphs"]}
            if not support_ids or not support_ids <= available:
                raise ValueError(f"{task_id}: a gold support ID is missing from its supplied task pool")
            for paragraph_position, paragraph in enumerate(source_row["paragraphs"]):
                if paragraph["idx"] in support_ids:
                    original_position = int(inputs.task_document_positions[input_index, paragraph_position])
                    if original_position not in union_position:
                        raise ValueError(f"{task_id}: a gold support was excluded from the global union")
                    support_mask[output_index, union_position[original_position]] = True
        if np.any(support_mask.sum(axis=1) == 0):
            raise ValueError(f"{group}: a query has no known support in the global union")

        dense_sets = {
            cutoff: [set(row[:cutoff].tolist()) for row in dense_rank]
            for cutoff in CUTOFFS
        }
        dense_stats, dense_task = _arm_stats(dense_rank, support_mask, dense_rank, dense_sets)
        pca_stats, pca_task = _arm_stats(pca_rank, support_mask, dense_rank, dense_sets)
        clusters = _support_cluster_ids(
            [inputs.source_rows[index] for index in selected_indices],
            task_ids, np.arange(len(task_ids)), selected_supports,
        )
        paired_bootstrap = {}
        for cutoff in BOOTSTRAP_CUTOFFS:
            for metric, delta in (
                ("support_recall_query_macro", pca_task[cutoff]["support_recall"]
                 - dense_task[cutoff]["support_recall"]),
                ("complete_support_rate", pca_task[cutoff]["complete_support"].astype(np.float64)
                 - dense_task[cutoff]["complete_support"].astype(np.float64)),
            ):
                paired_bootstrap[f"{metric}.k{cutoff}"] = _cluster_bootstrap_delta(
                    delta, clusters, iterations=10000,
                    seed=(1733 if metric == "support_recall_query_macro" else 2733) + cutoff,
                )

        task_metrics = []
        for row_index, task_id in enumerate(task_ids):
            by_arm = {}
            for arm, values in (("dense_qwen", dense_task), ("frozen_pca_rank128", pca_task)):
                by_arm[arm] = {"support_hits": {}, "complete_support": {}}
                if arm == "frozen_pca_rank128":
                    by_arm[arm]["dense_topk_retained"] = {}
                for cutoff in BOOTSTRAP_CUTOFFS:
                    metrics = values[cutoff]
                    key = str(cutoff)
                    by_arm[arm]["support_hits"][key] = int(metrics["support_hits"][row_index])
                    by_arm[arm]["complete_support"][key] = bool(metrics["complete_support"][row_index])
                    if arm == "frozen_pca_rank128":
                        by_arm[arm]["dense_topk_retained"][key] = int(
                            metrics["dense_topk_retained"][row_index]
                        )
            task_metrics.append({
                "task_id": task_id,
                "hop_count": inputs.task_hops[int(selected_indices[row_index])],
                "support_total": int(dense_task[BOOTSTRAP_CUTOFFS[0]]["support_total"][row_index]),
                "arms": by_arm,
            })
        group_data[group] = {
            "task_count": len(task_ids),
            "task_ids_sha256": _sha256_bytes(
                json.dumps(task_ids, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            ),
            "global_unique_candidate_passages": len(input_to_union),
            "global_candidate_passage_occurrences": int(
                inputs.task_valid_positions[selected_indices].sum()
            ),
            "gold_support_passage_occurrences": support_occurrences,
            "gold_support_unique_task_document_pairs": int(support_mask.sum()),
            "document_ids_sha256": _sha256_bytes(json.dumps(
                [inputs.document_keys[index] for index in input_to_union],
                ensure_ascii=False, separators=(",", ":"),
            ).encode("utf-8")),
        }
        group_data[group]["metrics"] = {
            "dense_qwen": dense_stats,
            "frozen_pca_rank128": pca_stats,
        }
        group_data[group]["paired_cluster_bootstrap"] = paired_bootstrap
        group_data[group]["task_metrics"] = task_metrics
        del query, documents, pca_query, pca_documents, dense_rank, pca_rank
        if device.type == "cuda":
            torch.cuda.empty_cache()
        temperature, cooldown = _cool_if_needed()
        total_cooldown_seconds += cooldown
        if temperature is not None:
            peak_temperature = max(peak_temperature or temperature, temperature)
        print(f"{group}: {len(task_ids)} queries x {len(input_to_union)} global docs; GPU {temperature} C",
              flush=True)

    ranking_seconds = time.perf_counter() - ranking_start
    result = {
        "schema": "lsr-joint-corpus-musique-global-union-v1",
        "status": "completed",
        "scope": "global dense/PCA search over the source-disjoint MuSiQue task-pool passage union",
        "data": {
            "dataset": "dgslibisey/MuSiQue/musique_ans_v1.0_dev.jsonl",
            "dataset_revision": DATASET_REVISION,
            "dataset_sha256": inputs.dataset.source_files["musique_ans_v1.0_dev.jsonl"],
            "rows_before_start_index_excluded": start_index,
            "groups": {key: {name: value for name, value in info.items()
                             if name not in ("metrics", "paired_cluster_bootstrap", "task_metrics")}
                       for key, info in group_data.items()},
            "query_ids_sha256": live_manifest["dataset"]["ordered_query_ids_sha256"],
            "document_ids_sha256": _sha256_bytes(json.dumps(
                [inputs.document_keys[index] for index in input_to_union],
                ensure_ascii=False, separators=(",", ":"),
            ).encode("utf-8")),
            "fit_overlap_counts": overlap["task_counts"],
            "overlap_rule": "exclude a task if any supplied paragraph has an exact normalized fit-text match, exact fit-text first-line title proxy, or five-word-shingle Jaccard >= 0.80",
            "pretraining_exposure": "Cannot be ruled out; this is a reused public development benchmark.",
        },
        "frozen_map": {
            "weights_sha256": map_manifest["weights_sha256"],
            "rank": map_model.rank,
            "input_width": map_model.input_width,
            "fit_was_refit": False,
            "fit_corpora": map_manifest["metadata"]["fit_corpora"],
            "fit_objective": map_manifest["metadata"]["fit_objective"],
            "query_and_document_encoding": "same pinned Qwen3 model, instructions, tokenizer and runtime recipe as map fit",
            "document_codes": "projected codes stored as fp16, promoted to fp32 for inner-product search",
            "score": "raw inner product in projected code space, matching the joint-corpus rank-sweep path",
        },
        "embedding": {
            "cache_receipt": {key: value for key, value in embedding_receipt.items()
                              if key != "execution_manifest"},
            "execution_manifest": embedding_receipt["execution_manifest"],
        },
        "retrieval_protocol": {
            "query_count": len(task_ids),
            "candidate_count_per_query": len(input_to_union),
            "candidate_universe": "one global unique union of paragraphs from every source-disjoint task pool; each query may retrieve any union passage",
            "arms": ["full-precision normalized Qwen dense dot product",
                     "frozen rank-128 PCA projected inner product with fp16 document codes"],
            "cutoffs": list(CUTOFFS),
            "tie_break": "stable global document order",
            "labels_to_ranker": False,
            "metric_limit": "MuSiQue labels identify supporting passages only within each task's original pool. Cross-task passages are unjudged; report known-support recall and complete-known-support rate, not precision or judged-negative rate.",
            "primary_cutoff": 20,
            "secondary_cutoff": 100,
            "uncertainty": "10,000 paired support-title connected-component bootstrap replicates for PCA minus dense at k=4, 8, 16, 20 and 100.",
        },
        "group_results": group_data,
        "runtime": {
            "device": device_name,
            "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "total_seconds": time.perf_counter() - started,
            "ranking_seconds": ranking_seconds,
            "peak_cuda_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
            "maximum_gpu_temperature_c": peak_temperature,
            "gpu_cooldown_seconds": total_cooldown_seconds,
            "embedding_cache_reused": bool(embedding_receipt["reused"]),
        },
        "implementation_sha256": _sha256_bytes(Path(__file__).read_bytes()),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_suffix(output_path.suffix + ".pending")
    temp_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temp_path.replace(output_path)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--map", type=Path, default=DEFAULT_MAP)
    parser.add_argument("--embedder", type=Path, default=DEFAULT_EMBEDDER_PATH)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--shard-size", type=int, default=128)
    parser.add_argument("--start-index", type=int, default=150)
    args = parser.parse_args()
    result = run(
        dataset_path=args.dataset, map_path=args.map, embedder_path=args.embedder,
        cache_dir=args.cache_dir, output_path=args.output, device_name=args.device,
        batch_size=args.batch_size, shard_size=args.shard_size,
        start_index=args.start_index,
    )
    print(json.dumps({
        "group_results": {group: {
            "task_count": result["group_results"][group]["task_count"],
            "global_unique_candidate_passages": result["group_results"][group]["global_unique_candidate_passages"],
            "metrics": result["group_results"][group]["metrics"],
            "paired_cluster_bootstrap": result["group_results"][group]["paired_cluster_bootstrap"],
        } for group in result["group_results"]},
        "runtime": result["runtime"],
        "output": str(args.output),
    }, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
