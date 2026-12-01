"""Measure random-orthogonal control variability across independent seeds.

This holds the v2 embeddings, fit corpus, test queries and scoring protocol
fixed while varying only the random projection seed. The reported distribution
is over random maps, not a confidence interval over corpora or queries.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
import platform
import tempfile
import time
from typing import Any

import numpy as np
import torch

from experiments.joint_corpus_v1.atlas import CorpusAtlas, LowRankCorpusMap
from experiments.joint_corpus_v1.rank_sweep_bootstrap import (
    COLLECTIONS,
    FIT_COLLECTIONS,
    _atlas_hits,
    _dense_reference,
    _load_datasets,
    _query_gold_positions,
    _sha256,
    _tensor_fingerprint,
)


METRICS = (
    "dense_top10_candidate_recall_at_100",
    "gold_micro_recall_at_100",
    "zero_overlap_gold_recall_at_100",
)


def _summarize_arm(rows: dict[str, dict[str, np.ndarray]]) -> dict[str, float | int]:
    query_count = sum(len(row["candidate_hits"]) for row in rows.values())
    gold_den = sum(int(row["gold_total"].sum()) for row in rows.values())
    zero_den = sum(int(row["zero_total"].sum()) for row in rows.values())
    return {
        "dense_top10_candidate_recall_at_100": sum(
            int(row["candidate_hits"].sum()) for row in rows.values()
        ) / (10 * query_count),
        "gold_micro_recall_at_100": sum(
            int(row["gold_hits"].sum()) for row in rows.values()
        ) / max(gold_den, 1),
        "dense_gold_micro_recall_at_100": sum(
            int(row["dense_gold_hits"].sum()) for row in rows.values()
        ) / max(gold_den, 1),
        "zero_overlap_gold_recall_at_100": sum(
            int(row["zero_hits"].sum()) for row in rows.values()
        ) / max(zero_den, 1),
        "dense_zero_overlap_gold_recall_at_100": sum(
            int(row["dense_zero_hits"].sum()) for row in rows.values()
        ) / max(zero_den, 1),
        "heldout_queries": query_count,
        "gold_support_rows": gold_den,
        "zero_overlap_support_rows": zero_den,
    }


def _summarize_collection(row: dict[str, np.ndarray]) -> dict[str, float | int | None]:
    query_count = len(row["candidate_hits"])
    gold_den = int(row["gold_total"].sum())
    zero_den = int(row["zero_total"].sum())
    return {
        "dense_top10_candidate_recall_at_100": int(row["candidate_hits"].sum()) / (10 * query_count),
        "gold_micro_recall_at_100": int(row["gold_hits"].sum()) / max(gold_den, 1),
        "dense_gold_micro_recall_at_100": int(row["dense_gold_hits"].sum()) / max(gold_den, 1),
        "zero_overlap_gold_recall_at_100": (
            int(row["zero_hits"].sum()) / zero_den if zero_den else None
        ),
        "dense_zero_overlap_gold_recall_at_100": (
            int(row["dense_zero_hits"].sum()) / zero_den if zero_den else None
        ),
        "heldout_queries": query_count,
        "gold_support_rows": gold_den,
        "zero_overlap_support_rows": zero_den,
    }


def _seed_distribution(values: list[float], pca_reference: float) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "population_std": float(array.std(ddof=0)),
        "median": float(np.median(array)),
        "p05_p95_seed_range": [float(x) for x in np.quantile(array, [0.05, 0.95])],
        "min_max": [float(array.min()), float(array.max())],
        "random_seeds_at_least_pca": int(np.count_nonzero(array >= pca_reference)),
        "observed_random_seed_fraction_at_least_pca": float(np.mean(array >= pca_reference)),
    }


def run_sensitivity(
    *,
    sweep_path: Path,
    cache_dir: Path | None = None,
    output_path: Path | None = None,
    device_name: str = "cuda",
    seeds: tuple[int, ...] = tuple(range(100)),
) -> dict[str, Any]:
    started = time.perf_counter()
    sweep_path = sweep_path.resolve()
    sweep = json.loads(sweep_path.read_text(encoding="utf-8"))
    cache_dir = cache_dir or Path(tempfile.gettempdir()) / sweep["cache_directory_name"]
    output_path = output_path or sweep_path.with_name(
        "joint_corpus_atlas_random_projection_seed_sensitivity_v1.json"
    )
    if not seeds or len(set(seeds)) != len(seeds) or any(type(seed) is not int or seed < 0 for seed in seeds):
        raise ValueError("seeds must be a nonempty sequence of unique nonnegative integers")
    if 31 not in seeds:
        raise ValueError("the seed list must include 31 to validate the original random control")
    if not torch.cuda.is_available() and device_name.startswith("cuda"):
        device_name = "cpu"
    device = torch.device(device_name)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        torch.cuda.reset_peak_memory_stats(device)

    datasets = _load_datasets(sweep, cache_dir)
    all_vectors_np = np.concatenate(
        [datasets[name].document_vectors for name in COLLECTIONS], axis=0
    )
    all_vectors = torch.as_tensor(all_vectors_np, dtype=torch.float32, device=device)
    fit_matrix = np.concatenate(
        [datasets[name].document_vectors for name in FIT_COLLECTIONS], axis=0
    )

    query_gold: dict[str, tuple[list[str], list[set[int]], list[set[int]]]] = {}
    dense_by_collection: dict[str, dict[str, np.ndarray]] = {}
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

    reference_rows = {row["rank"]: row for row in sweep["ranks"]}
    rank_results: dict[str, Any] = {}
    rank_artifacts: dict[str, Any] = {}
    total_seed_maps = len(reference_rows) * len(seeds)
    completed_seed_maps = 0
    for rank, reference in reference_rows.items():
        rank_dir = Path(tempfile.gettempdir()) / "lsr_joint_corpus_rank_sweep_v2" / f"rank{rank}_atlas"
        generation_id = (rank_dir / "CURRENT").read_text(encoding="utf-8").strip()
        expected_generation_id = reference.get("generation_id")
        if generation_id != expected_generation_id:
            raise ValueError(
                f"rank-{rank} Atlas generation differs from the checked-in sweep: "
                f"expected {expected_generation_id!r}, got {generation_id!r}"
            )
        manifest_path = rank_dir / "generations" / generation_id / "manifest.json"
        atlas = CorpusAtlas.load(rank_dir, generation_id=generation_id, device=device)
        pca_codes = atlas.codes.to(device=device, dtype=torch.float32)
        pca_by_collection: dict[str, dict[str, float | int | None]] = {}
        for name in COLLECTIONS:
            data = datasets[name]
            query_ids, gold_positions, zero_positions = query_gold[name]
            pca_rows = _atlas_hits(
                atlas.model,
                pca_codes,
                data,
                query_ids,
                gold_positions,
                zero_positions,
                dense_by_collection[name]["top10"],
                device=device,
            )
            pca_by_collection[name] = _summarize_collection({
                **pca_rows,
                "gold_total": dense_by_collection[name]["gold_total"],
                "dense_gold_hits": dense_by_collection[name]["dense_gold_hits"],
                "zero_total": dense_by_collection[name]["zero_total"],
                "dense_zero_hits": dense_by_collection[name]["dense_zero_hits"],
            })
        rank_artifacts[str(rank)] = {
            "generation_id": generation_id,
            "generation_manifest_sha256": _sha256(manifest_path),
        }
        del atlas, pca_codes
        if device.type == "cuda":
            torch.cuda.empty_cache()

        seed_rows: list[dict[str, Any]] = []
        collection_seed_rows: dict[str, list[dict[str, Any]]] = {
            name: [] for name in COLLECTIONS
        }
        for seed in seeds:
            model = LowRankCorpusMap(input_width=all_vectors.shape[1], rank=rank)
            model.fit_random(torch.as_tensor(fit_matrix), seed=seed, device=device)
            map_hash = _tensor_fingerprint((
                ("mean", model.mean),
                ("components", model.components),
                ("explained_variance_ratio", model.explained_variance_ratio),
            ))
            # Atlas persists codes as fp16 and promotes them for scoring.
            # Keeping the cast on device yields the same quantized values.
            codes = model.encode(all_vectors).to(torch.float16).to(torch.float32)
            collection_stats: dict[str, dict[str, np.ndarray]] = {}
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
                collection_stats[name] = {
                    **measured,
                    "gold_total": dense_by_collection[name]["gold_total"],
                    "dense_gold_hits": dense_by_collection[name]["dense_gold_hits"],
                    "zero_total": dense_by_collection[name]["zero_total"],
                    "dense_zero_hits": dense_by_collection[name]["dense_zero_hits"],
                }
                collection_seed_rows[name].append({
                    "seed": seed,
                    **_summarize_collection(collection_stats[name]),
                })
            measured = _summarize_arm(collection_stats)
            seed_rows.append({"seed": seed, "map_tensor_sha256": map_hash, **measured})
            del model, codes, collection_stats
            if device.type == "cuda":
                torch.cuda.empty_cache()
            gc.collect()
            completed_seed_maps += 1
            if completed_seed_maps % 25 == 0:
                print(
                    f"Evaluated {completed_seed_maps}/{total_seed_maps} random maps",
                    flush=True,
                )

        pca_reference = reference["pca"]
        control_reference = reference["random_orthogonal"]
        seed31 = next(row for row in seed_rows if row["seed"] == 31)
        seed31_errors = {
            field: abs(float(seed31[field]) - float(control_reference[field]))
            for field in (
                "dense_top10_candidate_recall_at_100",
                "gold_micro_recall_at_100",
                "dense_gold_micro_recall_at_100",
                "zero_overlap_gold_recall_at_100",
                "dense_zero_overlap_gold_recall_at_100",
            )
        }
        if max(seed31_errors.values()) > 1e-9:
            raise ValueError(f"rank-{rank} seed-31 control does not reproduce sweep: {seed31_errors}")
        if seed31["gold_support_rows"] != control_reference["gold_support_rows"]:
            raise ValueError(f"rank-{rank} seed-31 positive-qrel support differs")
        if seed31["zero_overlap_support_rows"] != control_reference["zero_overlap_support_rows"]:
            raise ValueError(f"rank-{rank} seed-31 zero-overlap support differs")

        per_collection_results = {
            name: {
                "pca_reference": {
                    metric: pca_by_collection[name][metric]
                    for metric in METRICS
                },
                "dense_baseline": {
                    "gold_micro_recall_at_100": pca_by_collection[name]["dense_gold_micro_recall_at_100"],
                    "zero_overlap_gold_recall_at_100": pca_by_collection[name]["dense_zero_overlap_gold_recall_at_100"],
                },
                "random_seed_distribution": {
                    metric: (
                        _seed_distribution(
                            [float(seed_row[metric]) for seed_row in collection_seed_rows[name]],
                            float(pca_by_collection[name][metric]),
                        )
                        if pca_by_collection[name][metric] is not None
                        else None
                    )
                    for metric in METRICS
                },
                "support": {
                    "heldout_queries": pca_by_collection[name]["heldout_queries"],
                    "positive_qrel_rows": pca_by_collection[name]["gold_support_rows"],
                    "zero_overlap_positive_rows": pca_by_collection[name]["zero_overlap_support_rows"],
                },
                "seed_results": collection_seed_rows[name],
            }
            for name in COLLECTIONS
        }
        pca_macro_qrel = float(np.mean([
            float(per_collection_results[name]["pca_reference"]["gold_micro_recall_at_100"])
            for name in COLLECTIONS
        ]))
        macro_seed_rows = [
            {
                "seed": seed,
                "mean_collection_micro_qrel_recall_at_100": float(np.mean([
                    float(per_collection_results[name]["seed_results"][seed_index]["gold_micro_recall_at_100"])
                    for name in COLLECTIONS
                ])),
            }
            for seed_index, seed in enumerate(seeds)
        ]
        rank_results[str(rank)] = {
            "pca_reference": {
                metric: float(pca_reference[metric])
                for metric in METRICS
            },
            "seed31_validation": {
                "status": "matched",
                "max_abs_metric_error": max(seed31_errors.values()),
                "map_tensor_sha256": seed31["map_tensor_sha256"],
            },
            "random_seed_distribution": {
                metric: _seed_distribution(
                    [float(row[metric]) for row in seed_rows],
                    float(pca_reference[metric]),
                )
                for metric in METRICS
            },
            "support": {
                "heldout_queries": seed31["heldout_queries"],
                "positive_qrel_rows": seed31["gold_support_rows"],
                "zero_overlap_positive_rows": seed31["zero_overlap_support_rows"],
            },
            "mean_collection_micro_qrel_recall_at_100": {
                "definition": "arithmetic mean of the four within-collection micro qrel recalls",
                "pca": pca_macro_qrel,
                "random_seed_distribution": _seed_distribution(
                    [row["mean_collection_micro_qrel_recall_at_100"] for row in macro_seed_rows],
                    pca_macro_qrel,
                ),
                "seed_results": macro_seed_rows,
            },
            "per_collection": per_collection_results,
            "seed_results": seed_rows,
        }
        del seed_rows
        if device.type == "cuda":
            torch.cuda.empty_cache()

    receipts = sweep["dataset_embedding_caches"]
    helper_path = Path(__file__).with_name("rank_sweep_bootstrap.py")
    atlas_path = Path(__file__).with_name("atlas.py")
    embedding_numerics = receipts[COLLECTIONS[0]]["execution_manifest"]["numerics"]
    output = {
        "schema": "lsr-joint-corpus-random-projection-seed-sensitivity-v1",
        "inputs": {
            "sweep_file": sweep_path.name,
            "sweep_sha256": _sha256(sweep_path),
            "dataset_embedding_caches": {
                name: {"cache_file": receipts[name]["cache_file"], "cache_sha256": receipts[name]["cache_sha256"]}
                for name in COLLECTIONS
            },
            "rank_artifacts": rank_artifacts,
            "analysis_implementation": {
                "file": Path(__file__).name,
                "sha256": _sha256(Path(__file__).resolve()),
                "metric_helper_file": helper_path.name,
                "metric_helper_sha256": _sha256(helper_path),
                "map_implementation_file": atlas_path.name,
                "map_implementation_sha256": _sha256(atlas_path),
                "numpy_version": np.__version__,
                "torch_version": str(torch.__version__),
                "python_version": platform.python_version(),
            },
        },
        "protocol": {
            "ranks": list(reference_rows),
            "random_projection_seeds": list(seeds),
            "fit_corpora": list(FIT_COLLECTIONS),
            "strata": {name: len(datasets[name].query_ids("test")) for name in COLLECTIONS},
            "metric_population": "fixed held-out queries and qrels from the four pinned collections",
            "mean_collection_micro_qrel": "unweighted mean of the four within-collection micro qrel recalls, alongside pooled qrel micro; each collection gets 25% weight, including NanoHotpotQA's 10 queries and 20 positive rows",
            "zero_overlap_aggregation": "no four-collection macro is reported because ArguAna and NanoHotpotQA have no support and SciFact has only two rows; see the per-collection and pooled-micro metrics",
            "stored_document_code_dtype": "float16",
            "summary_range": "5th to 95th percentile across random map seeds, not a confidence interval",
            "limitations": [
                "This varies only the random orthogonal map; embeddings, fit corpus and held-out queries remain fixed.",
                "The seed distribution does not estimate uncertainty across corpora, queries, embedding runs, or fitted PCA maps.",
                "The fraction of seeds at or above PCA is an observed fraction in this finite seed set, not a p-value or estimated tail probability.",
                "The four public retrieval collections do not establish arbitrary-corpus performance or answer quality.",
            ],
        },
        "ranks": rank_results,
        "runtime": {
            "device": str(device),
            "cuda_device": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "cuda_version": torch.version.cuda,
            "cuda_compute_capability": list(torch.cuda.get_device_capability(device)) if device.type == "cuda" else None,
            "embedding_manifest_cuda_driver": embedding_numerics.get("cuda_driver"),
            "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
            "elapsed_seconds": time.perf_counter() - started,
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sweep",
        type=Path,
        default=Path(__file__).resolve().parent / "results" / "joint_corpus_atlas_rank_sweep_v2.json",
    )
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed-count", type=int, default=100)
    args = parser.parse_args()
    if args.seed_count < 32:
        parser.error("--seed-count must be at least 32 so seed 31 is included")
    output = run_sensitivity(
        sweep_path=args.sweep,
        cache_dir=args.cache_dir,
        output_path=args.output,
        device_name=args.device,
        seeds=tuple(range(args.seed_count)),
    )
    brief = {
        "ranks": {
            rank: {
                metric: row["random_seed_distribution"][metric]
                for metric in METRICS
            }
            for rank, row in output["ranks"].items()
        },
        "mean_collection_micro_qrel": {
            rank: row["mean_collection_micro_qrel_recall_at_100"]
            for rank, row in output["ranks"].items()
        },
        "runtime": output["runtime"],
    }
    print(json.dumps(brief, sort_keys=True), flush=True)
    print(
        f"Wrote {args.output or Path(args.sweep).resolve().with_name('joint_corpus_atlas_random_projection_seed_sensitivity_v1.json')}",
        flush=True,
    )


if __name__ == "__main__":
    main()
