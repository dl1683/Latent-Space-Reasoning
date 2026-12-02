"""Test whether a frozen low-rank map adds signal to global dense retrieval.

The evaluator uses a fixed RRF constant and no relevance-guided tuning. Each
arm returns its top ``rank_depth`` documents. The default depth measures
zero-tail truncated-list RRF. Setting depth to the global corpus size measures
ordinary full-list RRF over that complete finite corpus.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from experiments.joint_corpus_v1.atlas import LowRankCorpusMap
from experiments.joint_corpus_v1.embedder import Qwen3TextEmbedder
from experiments.joint_corpus_v1.musique_global_union_eval import (
    _global_topk,
    _gpu_temperature,
)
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


DEFAULT_OUTPUT = Path(__file__).resolve().parent / "results" / "joint_corpus_musique_global_union_fusion_v1.json"
RRF_CONSTANT = 60
RANK_DEPTH = 512
CUTOFFS = (4, 8, 16, 20, 100)
MAX_LENGTH = 384


def _rrf_topk(
    first: np.ndarray,
    second: np.ndarray,
    *,
    top_k: int,
    constant: int = RRF_CONSTANT,
) -> np.ndarray:
    """Return exact top-k under supplied-list RRF with deterministic ties.

    IDs and ranks omitted from the supplied lists contribute zero. Supplying
    complete rankings over the corpus therefore gives ordinary full-list RRF.
    """
    if first.ndim != 2 or second.shape != first.shape:
        raise ValueError("RRF inputs must be equal-shaped query-by-rank matrices")
    if constant < 0 or top_k <= 0 or top_k > first.shape[1]:
        raise ValueError("invalid RRF constant or cutoff")
    output = np.empty((len(first), top_k), dtype=np.int32)
    depth = first.shape[1]
    rank_weight = 1.0 / (constant + np.arange(1, depth + 1, dtype=np.float64))
    for query_index, (left, right) in enumerate(zip(first, second)):
        if len(np.unique(left)) != depth or len(np.unique(right)) != depth:
            raise ValueError("each rank list must contain unique document IDs")
        doc_ids, inverse = np.unique(np.concatenate((left, right)), return_inverse=True)
        weights = np.concatenate((rank_weight, rank_weight))
        scores = np.bincount(inverse, weights=weights, minlength=len(doc_ids))
        order = np.lexsort((doc_ids, -scores))
        if len(order) < top_k or np.any(scores[order[:top_k]] <= 0):
            raise ValueError("requested cutoff exceeds the positive-score RRF candidate set")
        output[query_index] = doc_ids[order[:top_k]].astype(np.int32, copy=False)
    return output


def _measure(
    rankings: np.ndarray,
    support_mask: np.ndarray,
    dense_rankings: np.ndarray,
) -> tuple[dict[str, dict], dict[int, dict[str, np.ndarray]]]:
    if rankings.ndim != 2 or rankings.shape[0] != support_mask.shape[0]:
        raise ValueError("ranking and support matrices must share the query dimension")
    support_total = support_mask.sum(axis=1).astype(np.int32)
    if np.any(support_total == 0):
        raise ValueError("each query must have at least one known support")
    row_ids = np.arange(len(rankings))[:, None]
    summaries: dict[str, dict] = {}
    task_metrics: dict[int, dict[str, np.ndarray]] = {}
    for cutoff in CUTOFFS:
        top = rankings[:, :cutoff]
        hits = support_mask[row_ids, top].sum(axis=1).astype(np.int32)
        dense_overlap = np.fromiter(
            (len(set(row.tolist()) & set(dense_rankings[index, :cutoff].tolist()))
             for index, row in enumerate(top)),
            dtype=np.int32,
            count=len(top),
        )
        recall = hits / support_total
        complete = hits == support_total
        summaries[str(cutoff)] = {
            "task_count": len(rankings),
            "known_support_documents": int(support_total.sum()),
            "support_recall_micro": float(hits.sum() / support_total.sum()),
            "support_recall_query_macro": float(recall.mean()),
            "complete_known_support_rate": float(complete.mean()),
            "dense_topk_overlap_micro": float(dense_overlap.sum() / (len(top) * cutoff)),
        }
        task_metrics[cutoff] = {
            "support_hits": hits,
            "support_total": support_total,
            "support_recall": recall,
            "complete_support": complete,
            "dense_topk_overlap": dense_overlap,
        }
    return summaries, task_metrics


def _cool_if_needed(threshold_c: int = 82, resume_c: int = 78) -> tuple[int | None, float]:
    temperature = _gpu_temperature()
    cooldown = 0.0
    if temperature is None or temperature < threshold_c:
        return temperature, cooldown
    print(f"GPU reached {temperature} C; pausing until below {resume_c} C", flush=True)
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
    rank_depth: int = RANK_DEPTH,
) -> dict:
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite existing result: {output_path}")
    if rank_depth < max(CUTOFFS):
        raise ValueError("rank depth must be at least the largest evaluation cutoff")
    started = time.perf_counter()
    inputs = prepare_inputs(dataset_path, start_index=start_index)
    map_manifest, fit_corpora = load_pinned_fit_corpora(map_path)
    overlap = audit_fit_overlap(inputs, fit_corpora)
    selected_indices = np.asarray([
        index for index, task_id in enumerate(inputs.task_ids)
        if not overlap["task_flags"][task_id]["any_candidate_fit_overlap"]
    ], dtype=np.int32)
    if not len(selected_indices):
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
    embedding_temperature = embedder.maximum_temperature_c
    embedding_cooldown = embedder.cooldown_seconds
    del embedder
    if device.type == "cuda":
        torch.cuda.empty_cache()

    query_vector_index = {task_id: index for index, task_id in enumerate(sorted(inputs.dataset.queries))}
    task_ids = tuple(inputs.task_ids[index] for index in selected_indices)
    input_to_union = sorted(set(
        int(inputs.task_document_positions[index, position])
        for index in selected_indices
        for position in np.flatnonzero(inputs.task_valid_positions[index])
    ))
    if len(input_to_union) < rank_depth:
        raise ValueError("global union is smaller than the registered RRF rank depth")
    full_list_rrf = rank_depth == len(input_to_union)
    query_vectors = np.stack([
        inputs.dataset.query_vectors[query_vector_index[task_id]] for task_id in task_ids
    ]).astype(np.float32, copy=False)
    document_vectors = inputs.dataset.document_vectors[input_to_union].astype(np.float32, copy=False)
    if not np.isfinite(query_vectors).all() or not np.isfinite(document_vectors).all():
        raise ValueError("embedding cache contains nonfinite vectors")

    temperature, cooldown = _cool_if_needed()
    ranking_started = time.perf_counter()
    map_model = LowRankCorpusMap.load(map_path, device=device)
    if map_model.input_width != 1024 or map_model.rank != 128:
        raise ValueError("fusion assay requires the frozen rank-128, width-1024 map")
    mean = map_model.mean.to(device=device, dtype=torch.float32)
    components = map_model.components.to(device=device, dtype=torch.float32)
    query = torch.as_tensor(query_vectors, dtype=torch.float32, device=device)
    documents = torch.as_tensor(document_vectors, dtype=torch.float32, device=device)
    dense_rank = _global_topk(query, documents, top_k=rank_depth)
    projected_query = (query - mean) @ components.T
    projected_docs = ((documents - mean) @ components.T).to(torch.float16).to(torch.float32)
    map_rank = _global_topk(projected_query, projected_docs, top_k=rank_depth)
    fusion_rank = _rrf_topk(dense_rank, map_rank, top_k=max(CUTOFFS))
    del query, documents, projected_query, projected_docs
    if device.type == "cuda":
        torch.cuda.empty_cache()
    current_temperature = _gpu_temperature()
    peak_temperature = max(
        [value for value in (embedding_temperature, temperature, current_temperature)
         if value is not None],
        default=None,
    )
    if device.type == "cuda":
        peak_cuda_bytes = int(torch.cuda.max_memory_allocated(device))
    else:
        peak_cuda_bytes = 0

    # Gold support IDs are read only after the dense, map, and fusion ranks exist.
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
            raise ValueError(f"{task_id}: a support passage is missing from its supplied pool")
        for paragraph_position, paragraph in enumerate(source_row["paragraphs"]):
            if paragraph["idx"] in support_ids:
                original_position = int(inputs.task_document_positions[input_index, paragraph_position])
                if original_position not in union_position:
                    raise ValueError(f"{task_id}: a support passage is absent from the global union")
                support_mask[output_index, union_position[original_position]] = True
    if np.any(support_mask.sum(axis=1) == 0):
        raise ValueError("a query has no known support in the global union")

    dense_stats, dense_task = _measure(dense_rank, support_mask, dense_rank)
    map_stats, map_task = _measure(map_rank, support_mask, dense_rank)
    fusion_stats, fusion_task = _measure(fusion_rank, support_mask, dense_rank)
    clusters = _support_cluster_ids(
        [inputs.source_rows[index] for index in selected_indices], task_ids,
        np.arange(len(task_ids)), selected_supports,
    )
    bootstrap = {}
    for cutoff in CUTOFFS:
        for metric, delta in (
            ("support_recall_query_macro", fusion_task[cutoff]["support_recall"]
             - dense_task[cutoff]["support_recall"]),
            ("complete_known_support_rate", fusion_task[cutoff]["complete_support"].astype(np.float64)
             - dense_task[cutoff]["complete_support"].astype(np.float64)),
        ):
            bootstrap[f"{metric}.k{cutoff}"] = _cluster_bootstrap_delta(
                delta, clusters, iterations=10000,
                seed=(4733 if metric == "support_recall_query_macro" else 5733) + cutoff,
            )

    per_task = []
    for row_index, task_id in enumerate(task_ids):
        arms = {}
        for arm, values in (("dense_qwen", dense_task), ("frozen_pca_rank128", map_task),
                            ("dense_pca_rrf_k60", fusion_task)):
            arms[arm] = {"support_hits": {}, "complete_known_support": {},
                         "dense_topk_overlap": {}}
            for cutoff in CUTOFFS:
                key = str(cutoff)
                arms[arm]["support_hits"][key] = int(values[cutoff]["support_hits"][row_index])
                arms[arm]["complete_known_support"][key] = bool(
                    values[cutoff]["complete_support"][row_index]
                )
                arms[arm]["dense_topk_overlap"][key] = int(
                    values[cutoff]["dense_topk_overlap"][row_index]
                )
        per_task.append({
            "task_id": task_id,
            "support_total": int(dense_task[CUTOFFS[0]]["support_total"][row_index]),
            "arms": arms,
        })

    temperature, final_cooldown = _cool_if_needed()
    cooldown += final_cooldown
    peak_temperature = max(
        [value for value in (peak_temperature, temperature) if value is not None], default=None
    )
    document_ids = [inputs.document_keys[index] for index in input_to_union]
    result = {
        "schema": "lsr-joint-corpus-musique-global-union-fusion-v1",
        "status": "completed",
        "scope": ("full-list RRF of dense Qwen and the frozen PCA map over the complete source-disjoint MuSiQue union"
                  if full_list_rrf else
                  "zero-tail truncated-list RRF of dense Qwen and the frozen PCA map on the source-disjoint MuSiQue paragraph union"),
        "data": {
            "dataset": "dgslibisey/MuSiQue/musique_ans_v1.0_dev.jsonl",
            "dataset_revision": DATASET_REVISION,
            "dataset_sha256": inputs.dataset.source_files["musique_ans_v1.0_dev.jsonl"],
            "rows_before_start_index_excluded": start_index,
            "task_count": len(task_ids),
            "task_ids_sha256": _sha256_bytes(json.dumps(task_ids, ensure_ascii=False,
                                                         separators=(",", ":")).encode("utf-8")),
            "global_unique_candidate_passages": len(input_to_union),
            "global_candidate_passage_occurrences": int(inputs.task_valid_positions[selected_indices].sum()),
            "gold_support_passage_occurrences": support_occurrences,
            "document_ids_sha256": _sha256_bytes(json.dumps(
                document_ids, ensure_ascii=False, separators=(",", ":"),
            ).encode("utf-8")),
            "fit_overlap_counts": overlap["task_counts"],
            "overlap_rule": "exclude tasks with an exact normalized fit-text match, exact fit-text first-line title proxy, or five-word-shingle Jaccard >= 0.80",
            "pretraining_exposure": "Cannot be ruled out; this is a reused public development benchmark.",
        },
        "frozen_map": {
            "weights_sha256": map_manifest["weights_sha256"],
            "rank": map_model.rank,
            "input_width": map_model.input_width,
            "fit_was_refit": False,
            "fit_corpora": map_manifest["metadata"]["fit_corpora"],
        },
        "embedding": {
            "cache_receipt": {key: value for key, value in embedding_receipt.items()
                              if key != "execution_manifest"},
            "execution_manifest": embedding_receipt["execution_manifest"],
        },
        "retrieval_protocol": {
            "candidate_universe": "one global unique union of paragraphs from all screened task pools",
            "arms": ["full-precision normalized Qwen dot-product ranking",
                     "frozen rank-128 PCA ranking using fp16 document codes",
                     "unweighted reciprocal-rank fusion of the dense and PCA lists"],
            "rrf_constant": RRF_CONSTANT,
            "rank_depth_per_arm": rank_depth,
            "rrf_cutoffs": list(CUTOFFS),
            "rrf_full_list": full_list_rrf,
            "rrf_variant": ("ordinary full-list reciprocal-rank fusion over every document in the global union"
                            if full_list_rrf else
                            "zero-tail truncated-list reciprocal-rank fusion; omitted documents receive zero"),
            "rrf_exactness": ("Exact full-list RRF over the complete finite global union; every document has a rank in both input lists."
                              if full_list_rrf else
                              "Exact for the specified truncated-list score through every reported cutoff: documents outside both rank_depth lists are assigned zero; at least rank_depth distinct candidates have positive scores. This differs from ordinary full-list RRF because rank-depth tail items are omitted."),
            "tie_break": "ascending global document ID after RRF score",
            "labels_to_ranker": False,
            "metric_limit": "Known-support recall only. Cross-task union documents without a task qrel are unjudged, not negatives.",
            "evaluation_status": "Exploratory follow-up on public MuSiQue development data; support qrels had already been examined in preceding experiments.",
            "uncertainty": "10,000 paired support-title connected-component bootstrap replicates; nominal pointwise 95% intervals with no simultaneous or family-wise adjustment across cutoffs and outcomes.",
        },
        "group_results": {
            "source_disjoint": {
                "task_count": len(task_ids),
                "global_unique_candidate_passages": len(input_to_union),
                "metrics": {
                    "dense_qwen": dense_stats,
                    "frozen_pca_rank128": map_stats,
                    "dense_pca_rrf_k60": fusion_stats,
                },
                "paired_cluster_bootstrap_rrf_minus_dense": bootstrap,
                "task_metrics": per_task,
            }
        },
        "runtime": {
            "device": device_name,
            "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "total_seconds": time.perf_counter() - started,
            "ranking_seconds": time.perf_counter() - ranking_started,
            "peak_cuda_bytes": peak_cuda_bytes,
            "maximum_gpu_temperature_c": peak_temperature,
            "gpu_cooldown_seconds": embedding_cooldown + cooldown,
            "embedding_cache_reused": bool(embedding_receipt["reused"]),
        },
        "implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".pending")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(output_path)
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
    parser.add_argument("--rank-depth", type=int, default=RANK_DEPTH)
    args = parser.parse_args()
    result = run(
        dataset_path=args.dataset, map_path=args.map, embedder_path=args.embedder,
        cache_dir=args.cache_dir, output_path=args.output, device_name=args.device,
        batch_size=args.batch_size, shard_size=args.shard_size,
        start_index=args.start_index, rank_depth=args.rank_depth,
    )
    group = result["group_results"]["source_disjoint"]
    print(json.dumps({
        "metrics": group["metrics"],
        "paired_cluster_bootstrap_rrf_minus_dense": group["paired_cluster_bootstrap_rrf_minus_dense"],
        "runtime": result["runtime"],
        "output": str(args.output),
    }, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
