"""Compare a frozen map with a qrel-blind map fitted to the indexed corpus.

The target-fitted PCA sees only document embeddings from the source-screened
MuSiQue union. It does not see questions, support labels, or qrels. This is a
transductive index-build diagnostic on public development data, not an
independent held-out evaluation.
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
from experiments.joint_corpus_v1.musique_global_union_fusion_eval import (
    CUTOFFS,
    _cool_if_needed,
    _measure,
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


DEFAULT_OUTPUT = Path(__file__).resolve().parent / "results" / "joint_corpus_musique_global_union_target_pca_v1.json"
MAX_LENGTH = 384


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
    if len(input_to_union) < max(CUTOFFS):
        raise ValueError("global union is smaller than the maximum evaluation cutoff")
    query_vectors = np.stack([
        inputs.dataset.query_vectors[query_vector_index[task_id]] for task_id in task_ids
    ]).astype(np.float32, copy=False)
    document_vectors = inputs.dataset.document_vectors[input_to_union].astype(np.float32, copy=False)
    if not np.isfinite(query_vectors).all() or not np.isfinite(document_vectors).all():
        raise ValueError("embedding cache contains nonfinite vectors")

    temperature, cooldown = _cool_if_needed()
    ranking_started = time.perf_counter()
    frozen_map = LowRankCorpusMap.load(map_path, device=device)
    if frozen_map.input_width != 1024 or frozen_map.rank != 128:
        raise ValueError("target-PCA assay requires the registered width-1024, rank-128 map")
    query = torch.as_tensor(query_vectors, dtype=torch.float32, device=device)
    documents = torch.as_tensor(document_vectors, dtype=torch.float32, device=device)

    target_map = LowRankCorpusMap(input_width=1024, rank=128).to(device)
    # The fit is unsupervised and uses only the document side of the indexed
    # corpus; support IDs remain outside the model and ranking calls below.
    fit_started = time.perf_counter()
    target_map.fit(documents, device=device)
    fit_seconds = time.perf_counter() - fit_started

    dense_rank = _global_topk(query, documents, top_k=max(CUTOFFS))
    frozen_query = (query - frozen_map.mean.to(device=device, dtype=torch.float32)) @ frozen_map.components.to(
        device=device, dtype=torch.float32
    ).T
    frozen_docs = ((documents - frozen_map.mean.to(device=device, dtype=torch.float32)) @ frozen_map.components.to(
        device=device, dtype=torch.float32
    ).T).to(torch.float16).to(torch.float32)
    frozen_rank = _global_topk(frozen_query, frozen_docs, top_k=max(CUTOFFS))
    target_query = target_map.encode(query)
    target_docs = target_map.encode(documents).to(torch.float16).to(torch.float32)
    target_rank = _global_topk(target_query, target_docs, top_k=max(CUTOFFS))
    del query, documents, frozen_query, frozen_docs, target_query, target_docs
    if device.type == "cuda":
        torch.cuda.empty_cache()
    current_temperature = _gpu_temperature()
    peak_temperature = max(
        [value for value in (embedding_temperature, temperature, current_temperature)
         if value is not None],
        default=None,
    )
    peak_cuda_bytes = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0

    # Apply task-specific support annotations only after all global ranks exist.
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
    frozen_stats, frozen_task = _measure(frozen_rank, support_mask, dense_rank)
    target_stats, target_task = _measure(target_rank, support_mask, dense_rank)
    clusters = _support_cluster_ids(
        [inputs.source_rows[index] for index in selected_indices], task_ids,
        np.arange(len(task_ids)), selected_supports,
    )
    bootstrap = {}
    for arm, values, base_seed in (("frozen_pca_rank128", frozen_task, 6733),
                                   ("target_corpus_pca_rank128", target_task, 7733)):
        for cutoff in CUTOFFS:
            for metric, delta in (
                ("support_recall_query_macro", values[cutoff]["support_recall"]
                 - dense_task[cutoff]["support_recall"]),
                ("complete_known_support_rate", values[cutoff]["complete_support"].astype(np.float64)
                 - dense_task[cutoff]["complete_support"].astype(np.float64)),
            ):
                bootstrap[f"{arm}.{metric}.k{cutoff}"] = _cluster_bootstrap_delta(
                    delta, clusters, iterations=10000,
                    seed=base_seed + (100 if metric == "support_recall_query_macro" else 200) + cutoff,
                )
    target_minus_frozen = {}
    for cutoff in CUTOFFS:
        for metric, delta in (
            ("support_recall_query_macro", target_task[cutoff]["support_recall"]
             - frozen_task[cutoff]["support_recall"]),
            ("complete_known_support_rate", target_task[cutoff]["complete_support"].astype(np.float64)
             - frozen_task[cutoff]["complete_support"].astype(np.float64)),
        ):
            target_minus_frozen[f"{metric}.k{cutoff}"] = _cluster_bootstrap_delta(
                delta, clusters, iterations=10000,
                seed=(8733 if metric == "support_recall_query_macro" else 9733) + cutoff,
            )

    per_task = []
    for row_index, task_id in enumerate(task_ids):
        arms = {}
        for arm, values in (("dense_qwen", dense_task),
                            ("frozen_pca_rank128", frozen_task),
                            ("target_corpus_pca_rank128", target_task)):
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

    final_temperature, final_cooldown = _cool_if_needed()
    cooldown += final_cooldown
    peak_temperature = max(
        [value for value in (peak_temperature, final_temperature) if value is not None],
        default=None,
    )
    document_ids = [inputs.document_keys[index] for index in input_to_union]
    result = {
        "schema": "lsr-joint-corpus-musique-global-union-target-pca-v1",
        "status": "completed",
        "scope": "global retrieval comparison of frozen cross-corpus PCA and qrel-blind corpus-fitted PCA",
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
            "rank": frozen_map.rank,
            "input_width": frozen_map.input_width,
            "fit_was_refit": False,
            "explained_variance_ratio": float(frozen_map.explained_variance_ratio.item()),
        },
        "target_corpus_map": {
            "rank": target_map.rank,
            "input_width": target_map.input_width,
            "fit_was_refit": True,
            "fit_documents": len(input_to_union),
            "fit_document_ids_sha256": _sha256_bytes(json.dumps(
                document_ids, ensure_ascii=False, separators=(",", ":"),
            ).encode("utf-8")),
            "fit_inputs": "Qwen document embeddings from the screened global corpus union only; no question vectors, support labels, or qrels.",
            "explained_variance_ratio": float(target_map.explained_variance_ratio.item()),
            "precision": "fp32 mean/covariance/eigenvectors; fp16 projected document codes promoted to fp32 for scoring",
        },
        "embedding": {
            "cache_receipt": {key: value for key, value in embedding_receipt.items()
                              if key != "execution_manifest"},
            "execution_manifest": embedding_receipt["execution_manifest"],
        },
        "retrieval_protocol": {
            "candidate_universe": "one global unique union of paragraphs from all screened task pools",
            "arms": ["full-precision normalized Qwen dot product",
                     "frozen rank-128 PCA map fitted on separate corpora",
                     "rank-128 PCA refit on the target document union without query or label access"],
            "cutoffs": list(CUTOFFS),
            "tie_break": "stable global document order",
            "labels_to_fit_or_ranker": False,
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
                    "frozen_pca_rank128": frozen_stats,
                    "target_corpus_pca_rank128": target_stats,
                },
                "paired_cluster_bootstrap_minus_dense": bootstrap,
                "paired_cluster_bootstrap_target_minus_frozen": target_minus_frozen,
                "task_metrics": per_task,
            }
        },
        "runtime": {
            "device": device_name,
            "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "total_seconds": time.perf_counter() - started,
            "ranking_and_fit_seconds": time.perf_counter() - ranking_started,
            "target_map_fit_seconds": fit_seconds,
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
    args = parser.parse_args()
    result = run(
        dataset_path=args.dataset, map_path=args.map, embedder_path=args.embedder,
        cache_dir=args.cache_dir, output_path=args.output, device_name=args.device,
        batch_size=args.batch_size, shard_size=args.shard_size,
        start_index=args.start_index,
    )
    print(json.dumps({
        "metrics": result["group_results"]["source_disjoint"]["metrics"],
        "paired_cluster_bootstrap_minus_dense": result["group_results"]["source_disjoint"]["paired_cluster_bootstrap_minus_dense"],
        "target_map_fit": result["target_corpus_map"],
        "runtime": result["runtime"],
        "output": str(args.output),
    }, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
