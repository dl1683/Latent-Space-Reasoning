"""Measure the PCA atlas compression/coverage curve against same-rank controls.

The script requires the pinned v2 embedding caches produced by ``atlas_eval``.
Each rank gets a PCA map and an independent same-rank random orthogonal map;
all arms use the same joined rows, held-out queries, and slot count.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile
from typing import Any

from .atlas_eval import DEFAULT_EMBEDDER_PATH, run as run_atlas_eval


def _arm_summary(
    result: dict[str, Any],
    evaluation: dict[str, Any],
    *,
    model_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    gold = evaluation["gold_evidence_routing"]["at_100"]
    retention = evaluation["joint_collection_routing"][
        "dense_qwen_top10_recall_in_low_rank_shortlist"
    ]
    datasets = {}
    for name, row in evaluation["datasets"].items():
        datasets[name] = {
            "heldout_queries": row["heldout_queries"],
            "dense_qwen_recall_at_10": row["dense_exact_qwen_retrieval"]["recall_at_10"],
            "atlas_recall_at_10": row["low_rank_atlas_retrieval_within_collection"]["recall_at_10"],
        }
    return {
        "explained_variance_ratio": (model_metadata or result["model"])[
            "explained_variance_ratio"
        ],
        "compression_ratio_vs_float32": result["storage"]["compression_ratio_vs_float32"],
        "per_source_code_compression_ratio_vs_float32": result["storage"][
            "per_source_code_compression_ratio_vs_float32"
        ],
        "dense_top10_candidate_recall_at_100": retention["recall_at_100"],
        "gold_micro_recall_at_100": gold["micro_recall_low_rank_atlas"],
        "dense_gold_micro_recall_at_100": gold["micro_recall_dense_qwen"],
        "zero_overlap_gold_recall_at_100": gold["zero_overlap_recall_low_rank_atlas"],
        "dense_zero_overlap_gold_recall_at_100": gold["zero_overlap_recall_dense_qwen"],
        "gold_support_rows": gold["gold_support_rows"],
        "zero_overlap_support_rows": gold["zero_lexical_overlap_support_rows"],
        "atlas_only_gold_rows_at_100": gold["atlas_only_gold_rows_in_shortlist"],
        "dense_only_gold_rows_at_100": gold["dense_only_gold_rows_in_shortlist"],
        "per_collection": datasets,
    }


def run_rank_sweep(
    *,
    cache_dir: Path,
    output_path: Path,
    model_path: Path = DEFAULT_EMBEDDER_PATH,
    device: str = "cuda",
    ranks: tuple[int, ...] = (32, 64, 128, 256, 512),
    slots: int = 48,
    embed_batch_size: int = 4,
    embed_shard_size: int = 128,
    work_dir: Path | None = None,
) -> dict[str, Any]:
    if not ranks or len(set(ranks)) != len(ranks):
        raise ValueError("ranks must be a nonempty sequence of unique values")
    if any(type(rank) is not int or rank < 1 for rank in ranks):
        raise ValueError("ranks must be positive integers")
    work_dir = work_dir or (Path(tempfile.gettempdir()) / "lsr_joint_corpus_rank_sweep_v2")
    work_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    base_caches: dict[str, Any] | None = None
    for rank in ranks:
        stem = f"rank{rank}"
        result = run_atlas_eval(
            rank=rank,
            slots=slots,
            device_name=device,
            cache_dir=cache_dir,
            model_path=model_path,
            map_model_path=work_dir / f"{stem}_map.safetensors",
            artifact_root=work_dir / f"{stem}_atlas",
            result_path=work_dir / f"{stem}_result.json",
            embed_batch_size=embed_batch_size,
            embed_shard_size=embed_shard_size,
            pause_seconds=0.0,
        )
        if base_caches is None:
            base_caches = result["dataset_embedding_caches"]
        elif result["dataset_embedding_caches"] != base_caches:
            raise RuntimeError("rank arms did not reuse the same pinned v2 cache receipts")
        rows.append({
            "rank": rank,
            "generation_id": result["generation_id"],
            "pca": _arm_summary(result, result["evaluation"]),
            "random_orthogonal": _arm_summary(
                result, result["random_projection_control"]["evaluation"],
                model_metadata=result["random_projection_control"]["model"],
            ),
        })

    payload = {
        "schema": "lsr-joint-corpus-rank-sweep-v1",
        "fit_objective": "unsupervised PCA over the same three frozen fit corpora; no qrels used",
        "cache_directory_name": cache_dir.name,
        "model_snapshot": model_path.name,
        "cache_format": "v2",
        "internal_batch_size": embed_batch_size,
        "outer_shard_size": embed_shard_size,
        "slot_count": slots,
        "dataset_embedding_caches": base_caches,
        "evaluation_protocol": {
            "heldout_query_count": sum(row["pca"]["per_collection"][name]["heldout_queries"]
                                         for row in rows[:1]
                                         for name in row["pca"]["per_collection"]),
            "candidate_recall": "per-query fraction of dense Qwen top-10 found in the joined atlas top-100",
            "gold_recall": "micro recall over positive held-out qrel rows at 100 joined candidates",
            "zero_overlap": "positive held-out qrel rows whose source text has no exact query-token overlap",
            "uncertainty": "exploratory point estimates; no bootstrap intervals",
        },
        "ranks": rows,
        "limits": [
            "This measures a static low-rank routing index, not latent reasoning or answer quality.",
            "Qrel recall is collection-local; cross-collection candidates are unjudged.",
            "The random control is a random orthogonal projection at the same rank, fitted on the same corpus mean.",
        ],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent
                        / "results" / "joint_corpus_atlas_rank_sweep_v2.json")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_EMBEDDER_PATH)
    parser.add_argument("--work-dir", type=Path, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--ranks", type=int, nargs="+", default=[32, 64, 128, 256, 512])
    parser.add_argument("--slots", type=int, default=48)
    parser.add_argument("--embed-batch-size", type=int, default=4)
    parser.add_argument("--embed-shard-size", type=int, default=128)
    args = parser.parse_args()
    payload = run_rank_sweep(
        cache_dir=args.cache_dir,
        output_path=args.output,
        model_path=args.model_path,
        device=args.device,
        ranks=tuple(args.ranks),
        slots=args.slots,
        embed_batch_size=args.embed_batch_size,
        embed_shard_size=args.embed_shard_size,
        work_dir=args.work_dir,
    )
    for row in payload["ranks"]:
        print(json.dumps({"rank": row["rank"], "pca": row["pca"],
                          "random_orthogonal": row["random_orthogonal"]}, sort_keys=True), flush=True)
    print(f"Wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
