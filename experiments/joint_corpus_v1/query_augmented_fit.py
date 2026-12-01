"""Test query-distribution choices for a corpus-fitted low-rank map.

The baseline PCA sees only the three frozen document corpora. Each treatment
adds a declared fraction of covariance mass from training-query embeddings,
without reading relevance labels. Query rows are mixed either in proportion
to their collection counts or equally across the three fit collections.
Evaluation stays on the pinned test-query sets and joined Atlas universe.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from experiments.joint_corpus_v1.atlas import CorpusAtlas, LowRankCorpusMap
from experiments.joint_corpus_v1.atlas_eval import _measure, _records
from experiments.joint_corpus_v1.collection_balanced_fit import (
    DEFAULT_CACHE_DIR,
    DEFAULT_WORK_DIR,
    _load_pinned_datasets,
    _query_stats,
    _summarize_arm,
    paired_query_bootstrap,
)
from experiments.joint_corpus_v1.rank_sweep_bootstrap import COLLECTIONS, FIT_COLLECTIONS
from experiments.joint_corpus_v1.train_eval import (
    DEFAULT_EMBEDDER_PATH,
    _query_index,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tensor_sha256(tensor: torch.Tensor) -> str:
    return hashlib.sha256(
        tensor.detach().cpu().contiguous().numpy().tobytes()
    ).hexdigest()


def _mass_label(mass: float) -> str:
    return f"{mass:.6f}".rstrip("0").rstrip(".")


def fit_document_query_mixture_pca(
    document_embeddings: np.ndarray | torch.Tensor,
    training_query_embeddings: (
        np.ndarray | torch.Tensor | dict[str, np.ndarray | torch.Tensor]
    ),
    *,
    rank: int,
    query_mass: float,
    query_collection_weights: dict[str, float] | None = None,
    device: str | torch.device = "cpu",
) -> tuple[LowRankCorpusMap, dict[str, Any]]:
    """Fit PCA to (1-q)*document + q*training-query mixture covariance.

    Both components are treated as population distributions. Their means are
    mixed with the same weights, so covariance includes the between-view mean
    shift. Query embeddings may be pooled by query row or first mixed across
    collections with explicit weights. Qrel values are never read here.
    """
    if not 0.0 < query_mass < 1.0:
        raise ValueError("query_mass must be strictly between zero and one")
    if type(rank) is not int or rank <= 0:
        raise ValueError("rank must be a positive integer")
    docs = torch.as_tensor(document_embeddings, dtype=torch.float32, device=device)
    if docs.ndim != 2 or docs.shape[0] == 0:
        raise ValueError("document embeddings must be a nonempty matrix")
    width = int(docs.shape[1])
    if rank >= width:
        raise ValueError("rank must be smaller than the embedding width")
    if not bool(torch.isfinite(docs).all()):
        raise ValueError("fit embeddings must be finite")

    query_groups: dict[str, torch.Tensor] | None = None
    if isinstance(training_query_embeddings, dict):
        if not training_query_embeddings:
            raise ValueError("training query group mapping must not be empty")
        query_groups = {
            name: torch.as_tensor(training_query_embeddings[name], dtype=torch.float32, device=device)
            for name in sorted(training_query_embeddings)
        }
        if any(values.ndim != 2 or values.shape[0] == 0 for values in query_groups.values()):
            raise ValueError("each training query group must be a nonempty matrix")
        if any(values.shape[1] != width for values in query_groups.values()):
            raise ValueError("document and query embedding widths differ")
        if any(not bool(torch.isfinite(values).all()) for values in query_groups.values()):
            raise ValueError("fit embeddings must be finite")
        row_counts = {name: int(values.shape[0]) for name, values in query_groups.items()}
        if query_collection_weights is None:
            query_weights = {
                name: count / sum(row_counts.values()) for name, count in row_counts.items()
            }
            query_distribution_mode = "pooled_by_query_row"
        else:
            if set(query_collection_weights) != set(query_groups):
                raise ValueError("query collection weights must name every query group exactly")
            if any(not np.isfinite(weight) or weight < 0 for weight in query_collection_weights.values()):
                raise ValueError("query collection weights must be finite and nonnegative")
            weight_sum = sum(query_collection_weights.values())
            if not np.isclose(weight_sum, 1.0, rtol=0.0, atol=1e-12):
                raise ValueError("query collection weights must sum to one")
            query_weights = {
                name: float(query_collection_weights[name]) for name in sorted(query_groups)
            }
            query_distribution_mode = "explicit_collection_mixture"
        query_means = {name: values.mean(dim=0) for name, values in query_groups.items()}
        query_mean = sum(
            query_means[name] * query_weights[name] for name in query_groups
        )
        query_covariance = torch.zeros((width, width), dtype=torch.float32, device=device)
        for name, values in query_groups.items():
            centered = values - query_means[name]
            within = centered.T @ centered / values.shape[0]
            shift = query_means[name] - query_mean
            query_covariance += query_weights[name] * (within + torch.outer(shift, shift))
        query_row_count = sum(row_counts.values())
    else:
        if query_collection_weights is not None:
            raise ValueError("query collection weights require a collection-to-matrix mapping")
        queries = torch.as_tensor(training_query_embeddings, dtype=torch.float32, device=device)
        if queries.ndim != 2 or queries.shape[0] == 0:
            raise ValueError("training query embeddings must be a nonempty matrix")
        if queries.shape[1] != width:
            raise ValueError("document and query embedding widths differ")
        if not bool(torch.isfinite(queries).all()):
            raise ValueError("fit embeddings must be finite")
        query_mean = queries.mean(dim=0)
        query_centered = queries - query_mean
        query_covariance = query_centered.T @ query_centered / queries.shape[0]
        query_row_count = int(queries.shape[0])
        query_weights = {"pooled_query_rows": 1.0}
        query_distribution_mode = "pooled_by_query_row"

    document_mean = docs.mean(dim=0)
    document_centered = docs - document_mean
    document_covariance = document_centered.T @ document_centered / docs.shape[0]
    document_mass = 1.0 - query_mass
    mixture_mean = document_mass * document_mean + query_mass * query_mean
    document_shift = document_mean - mixture_mean
    query_shift = query_mean - mixture_mean
    covariance = (
        document_mass * (document_covariance + torch.outer(document_shift, document_shift))
        + query_mass * (query_covariance + torch.outer(query_shift, query_shift))
    )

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
    model.mean.copy_(mixture_mean.to(model.mean.device))
    model.components.copy_(components.to(model.components.device))
    model.explained_variance_ratio.copy_(
        (eigenvalues[:rank].sum() / total_energy).to(model.explained_variance_ratio.device)
    )
    model.is_fitted.fill_(True)
    receipt = {
        "objective": "PCA of a document/training-query mixture with the recorded query-distribution weighting; no relevance values enter the fit",
        "document_mass": document_mass,
        "query_mass": query_mass,
        "document_rows": int(docs.shape[0]),
        "training_query_rows": query_row_count,
        "query_distribution_mode": query_distribution_mode,
        "query_collection_weights": query_weights,
        "input_width": width,
        "rank": rank,
        "explained_variance_ratio": float(model.explained_variance_ratio.item()),
        "mean_sha256": _tensor_sha256(model.mean),
        "components_sha256": _tensor_sha256(model.components),
    }
    return model, receipt


def _training_query_pool(
    datasets: dict[str, Any],
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, Any]]]:
    vectors: dict[str, np.ndarray] = {}
    receipt = {}
    for name in FIT_COLLECTIONS:
        data = datasets[name]
        query_ids = data.query_ids("train")
        test_query_ids = data.query_ids("test")
        if not query_ids:
            raise ValueError(f"fit collection {name} has no training queries")
        overlap = set(query_ids).intersection(test_query_ids)
        if overlap:
            raise ValueError(f"fit collection {name} train/test query IDs overlap")
        lookup = _query_index(data)
        rows = np.asarray([lookup[qid] for qid in query_ids], dtype=np.int64)
        matrix = data.query_vectors[rows]
        vectors[name] = matrix
        id_bytes = "\n".join(query_ids).encode("utf-8")
        receipt[name] = {
            "training_query_count": len(query_ids),
            "test_query_count": len(test_query_ids),
            "training_query_ids_sha256": hashlib.sha256(id_bytes).hexdigest(),
            "test_query_ids_sha256": hashlib.sha256(
                "\n".join(test_query_ids).encode("utf-8")
            ).hexdigest(),
            "train_test_query_id_overlap": 0,
            "training_query_vector_rows": int(matrix.shape[0]),
        }
    return vectors, receipt


def _validate_baseline(
    *,
    rank: int,
    atlas: CorpusAtlas,
    datasets: dict[str, Any],
    all_vectors: torch.Tensor,
    sweep_row: dict[str, Any],
    seed_rank: dict[str, Any],
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, Any]]:
    stats = _query_stats(
        atlas,
        atlas,
        datasets,
        all_vectors,
        device=device,
        shortlist_size=100,
    )
    summary = _summarize_arm(stats, arm="pooled_pca")
    expected = sweep_row["pca"]
    checks: dict[str, Any] = {
        "pooled_qrel": {
            "expected": expected["gold_micro_recall_at_100"],
            "actual": summary["pooled_gold_micro_recall_at_100"],
        },
        "query_weighted_dense_top10_retention": {
            "expected": expected["dense_top10_candidate_recall_at_100"],
            "actual": summary["query_weighted_dense_top10_candidate_recall_at_100"],
        },
    }
    for name in COLLECTIONS:
        checks[f"{name}.qrel"] = {
            "expected": seed_rank["per_collection"][name]["pca_reference"]["gold_micro_recall_at_100"],
            "actual": summary["per_collection"][name]["gold_micro_recall_at_100"],
        }
        checks[f"{name}.candidate"] = {
            "expected": seed_rank["per_collection"][name]["pca_reference"]["dense_top10_candidate_recall_at_100"],
            "actual": summary["per_collection"][name]["dense_top10_candidate_recall_at_100"],
        }
    max_error = max(abs(row["expected"] - row["actual"]) for row in checks.values())
    if max_error > 1e-12:
        raise ValueError(f"rank-{rank} baseline does not reproduce the pinned sweep: {max_error}")
    return stats, {
        "status": "matched",
        "max_abs_metric_error": max_error,
        "checks": checks,
    }


def run_query_augmented_fit(
    *,
    sweep_path: Path,
    bootstrap_path: Path,
    seed_sensitivity_path: Path,
    cache_dir: Path,
    work_dir: Path,
    output_path: Path,
    model_path: Path = DEFAULT_EMBEDDER_PATH,
    ranks: tuple[int, ...] = (128, 256),
    query_masses: tuple[float, ...] = (0.001, 0.01, 0.025, 0.05, 0.075, 0.10, 0.25, 0.50),
    query_distribution_modes: tuple[str, ...] = (
        "pooled_by_query_row",
        "equal_weight_by_fit_collection",
    ),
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
    if not ranks or len(set(ranks)) != len(ranks) or any(type(rank) is not int or rank <= 0 for rank in ranks):
        raise ValueError("ranks must be a nonempty sequence of unique positive integers")
    if not query_masses or len(set(query_masses)) != len(query_masses):
        raise ValueError("query_masses must be nonempty and unique")
    if any(not 0.0 < mass < 1.0 for mass in query_masses):
        raise ValueError("query masses must lie strictly between zero and one")
    if len({_mass_label(mass) for mass in query_masses}) != len(query_masses):
        raise ValueError("query masses must remain unique when formatted for result keys")
    valid_modes = {"pooled_by_query_row", "equal_weight_by_fit_collection"}
    if (
        not query_distribution_modes
        or len(set(query_distribution_modes)) != len(query_distribution_modes)
        or any(mode not in valid_modes for mode in query_distribution_modes)
    ):
        raise ValueError("query distribution modes must be unique supported names")
    sweep_hash = _sha256(sweep_path)
    if bootstrap["inputs"]["sweep_sha256"] != sweep_hash or seed_sensitivity["inputs"]["sweep_sha256"] != sweep_hash:
        raise ValueError("sweep/bootstrap/seed-sensitivity artifacts do not pin one sweep")
    if not model_path.is_dir():
        raise FileNotFoundError(f"cached embedding model snapshot is missing: {model_path}")
    if not torch.cuda.is_available() and device_name.startswith("cuda"):
        device_name = "cpu"
    device = torch.device(device_name)

    cache_receipts = sweep["dataset_embedding_caches"]
    bootstrap_caches = bootstrap["inputs"]["dataset_embedding_caches"]
    seed_caches = seed_sensitivity["inputs"]["dataset_embedding_caches"]
    for name in COLLECTIONS:
        for field in ("cache_file", "cache_sha256"):
            if cache_receipts[name][field] != bootstrap_caches[name][field]:
                raise ValueError(f"rank sweep and bootstrap {name} {field} differ")
            if cache_receipts[name][field] != seed_caches[name][field]:
                raise ValueError(f"seed sensitivity {name} {field} differs from the sweep")
    datasets = _load_pinned_datasets(
        cache_dir=cache_dir,
        receipts=cache_receipts,
        model_path=model_path,
    )
    document_pool = np.concatenate(
        [datasets[name].document_vectors for name in FIT_COLLECTIONS], axis=0
    )
    query_pool, query_receipt = _training_query_pool(datasets)
    query_counts = {
        name: query_receipt[name]["training_query_count"] for name in FIT_COLLECTIONS
    }
    total_query_count = sum(query_counts.values())
    query_mode_weights = {
        "pooled_by_query_row": {
            name: query_counts[name] / total_query_count for name in FIT_COLLECTIONS
        },
        "equal_weight_by_fit_collection": {
            name: 1.0 / len(FIT_COLLECTIONS) for name in FIT_COLLECTIONS
        },
    }
    all_vectors_np = np.concatenate(
        [datasets[name].document_vectors for name in COLLECTIONS], axis=0
    )
    all_vectors = torch.as_tensor(all_vectors_np, dtype=torch.float32)
    records = [row for name in COLLECTIONS for row in _records(datasets[name])]
    sweep_rows = {int(row["rank"]): row for row in sweep["ranks"]}
    per_rank: dict[str, Any] = {}
    for rank in ranks:
        rank_key = str(rank)
        if rank not in sweep_rows or rank_key not in bootstrap["inputs"]["rank_artifacts"]:
            raise ValueError(f"rank-{rank} baseline artifacts are not pinned")
        baseline_ref = bootstrap["inputs"]["rank_artifacts"][rank_key]
        seed_ref = seed_sensitivity["inputs"]["rank_artifacts"][rank_key]
        for field in ("generation_id", "generation_manifest_sha256"):
            if baseline_ref[field] != seed_ref[field]:
                raise ValueError(f"rank-{rank} seed/baseline {field} differs")
        generation_id = baseline_ref["generation_id"]
        baseline_root = work_dir / f"rank{rank}_atlas"
        baseline_manifest = baseline_root / "generations" / generation_id / "manifest.json"
        if not baseline_manifest.is_file() or _sha256(baseline_manifest) != baseline_ref["generation_manifest_sha256"]:
            raise ValueError(f"rank-{rank} pooled PCA generation manifest hash differs")
        baseline_atlas = CorpusAtlas.load(
            baseline_root,
            generation_id=generation_id,
            device=device,
        )
        seed_rank = seed_sensitivity["ranks"][rank_key]
        baseline_stats, baseline_validation = _validate_baseline(
            rank=rank,
            atlas=baseline_atlas,
            datasets=datasets,
            all_vectors=all_vectors,
            sweep_row=sweep_rows[rank],
            seed_rank=seed_rank,
            device=device,
        )
        baseline_summary = _summarize_arm(baseline_stats, arm="pooled_pca")
        mode_rows: dict[str, Any] = {}
        variant_stats_by_mode: dict[str, dict[str, dict[str, Any]]] = {}
        for mode in query_distribution_modes:
            mode_weights = query_mode_weights[mode]
            variant_rows: dict[str, Any] = {}
            mode_stats: dict[str, dict[str, Any]] = {}
            for mass in query_masses:
                mass_label = _mass_label(mass)
                model, fit_receipt = fit_document_query_mixture_pca(
                    document_pool,
                    query_pool,
                    rank=rank,
                    query_mass=mass,
                    query_collection_weights=mode_weights,
                    device=device,
                )
                fit_receipt["query_distribution_mode"] = mode
                atlas = CorpusAtlas.build(
                    model,
                    all_vectors,
                    records,
                    slot_count=int(sweep["slot_count"]),
                    device=device,
                    seed=11,
                )
                atlas.metadata["fit_corpora"] = list(FIT_COLLECTIONS)
                atlas.metadata["fit_objective"] = fit_receipt["objective"]
                atlas.metadata["fit_document_mass"] = fit_receipt["document_mass"]
                atlas.metadata["fit_training_query_mass"] = fit_receipt["query_mass"]
                atlas.metadata["fit_training_query_distribution_mode"] = mode
                atlas.metadata["fit_training_query_collection_weights"] = mode_weights
                atlas.metadata["fit_training_query_counts"] = query_counts
                atlas.metadata["dataset_embedding_caches"] = cache_receipts
                generation_mass_label = mass_label.replace(".", "p")
                generation_root = (
                    work_dir
                    / f"query_augmented_rank{rank}_{mode}_qmass{generation_mass_label}_atlas"
                )
                variant_generation_id = atlas.save(generation_root)
                manifest_path = generation_root / "generations" / variant_generation_id / "manifest.json"
                manifest_hash = _sha256(manifest_path)
                atlas = CorpusAtlas.load(
                    generation_root,
                    generation_id=variant_generation_id,
                    device=device,
                )
                variant_stats = _query_stats(
                    baseline_atlas,
                    atlas,
                    datasets,
                    all_vectors,
                    device=device,
                    shortlist_size=100,
                )
                variant_summary = _summarize_arm(variant_stats, arm="collection_balanced_pca")
                stats_for_bootstrap = {
                    name: {
                        **variant_stats[name],
                        "gold_balanced": variant_stats[name]["gold_balanced"],
                    }
                    for name in COLLECTIONS
                }
                paired = paired_query_bootstrap(
                    {rank: stats_for_bootstrap},
                    replicates=replicates,
                    seed=seed,
                )["ranks"][rank_key]["balanced_minus_pooled"]

                measured = _measure(
                    atlas,
                    datasets,
                    all_vectors,
                    device=device,
                )
                measured_gold = measured["gold_evidence_routing"]["at_100"]
                measured_candidate = measured["joint_collection_routing"][
                    "dense_qwen_top10_recall_in_low_rank_shortlist"
                ]["recall_at_100"]
                parity = {
                    "qrel_micro": abs(
                        measured_gold["micro_recall_low_rank_atlas"]
                        - variant_summary["pooled_gold_micro_recall_at_100"]
                    ),
                    "dense_baseline_qrel_micro": abs(
                        measured_gold["micro_recall_dense_qwen"]
                        - _summarize_arm(variant_stats, arm="dense_qwen")["pooled_gold_micro_recall_at_100"]
                    ),
                    "dense_top10_candidate_retention": abs(
                        measured_candidate
                        - variant_summary["query_weighted_dense_top10_candidate_recall_at_100"]
                    ),
                    "qrel_support_rows": abs(
                        measured_gold["gold_support_rows"]
                        - variant_summary["positive_qrel_rows"]
                    ),
                }
                if max(parity.values()) > 1e-12:
                    raise ValueError(
                        f"rank-{rank} {mode} query-mass-{mass_label} evaluator parity failed"
                    )
                variant_rows[mass_label] = {
                    "fit": fit_receipt,
                    "training_query_pool": query_receipt,
                    "atlas_generation": {
                        "generation_id": variant_generation_id,
                        "manifest_sha256": manifest_hash,
                    },
                    "point_estimates": {
                        "document_pca": baseline_summary,
                        "query_augmented_pca": variant_summary,
                        "dense_qwen": _summarize_arm(variant_stats, arm="dense_qwen"),
                    },
                    "paired_query_bootstrap_delta": {
                        "definition": "query-augmented minus document-only pooled PCA",
                        "metrics": paired,
                    },
                    "evaluator_parity": {
                        "status": "matched",
                        "max_abs_metric_error": max(parity.values()),
                        "checks": parity,
                    },
                }
                mode_stats[mass_label] = variant_stats
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            variant_stats_by_mode[mode] = mode_stats
            mode_rows[mode] = {
                "query_collection_weights": mode_weights,
                "query_mass_variants": variant_rows,
            }
        distribution_comparisons: dict[str, Any] = {}
        if {
            "pooled_by_query_row",
            "equal_weight_by_fit_collection",
        }.issubset(query_distribution_modes):
            for mass in query_masses:
                mass_label = _mass_label(mass)
                pooled_stats = variant_stats_by_mode["pooled_by_query_row"][mass_label]
                equal_stats = variant_stats_by_mode["equal_weight_by_fit_collection"][mass_label]
                contrast_stats = {
                    name: {
                        "gold_total": pooled_stats[name]["gold_total"],
                        "gold_pooled": pooled_stats[name]["gold_balanced"],
                        "gold_balanced": equal_stats[name]["gold_balanced"],
                        "gold_dense": pooled_stats[name]["gold_dense"],
                        "candidate_retention_pooled": pooled_stats[name]["candidate_retention_balanced"],
                        "candidate_retention_balanced": equal_stats[name]["candidate_retention_balanced"],
                    }
                    for name in COLLECTIONS
                }
                paired = paired_query_bootstrap(
                    {rank: contrast_stats},
                    replicates=replicates,
                    seed=seed,
                )["ranks"][rank_key]["balanced_minus_pooled"]
                pooled_summary = mode_rows["pooled_by_query_row"]["query_mass_variants"][mass_label][
                    "point_estimates"
                ]["query_augmented_pca"]
                equal_summary = mode_rows["equal_weight_by_fit_collection"]["query_mass_variants"][mass_label][
                    "point_estimates"
                ]["query_augmented_pca"]
                comparison_metrics = (
                    "pooled_gold_micro_recall_at_100",
                    "mean_collection_micro_qrel_recall_at_100",
                    "query_weighted_dense_top10_candidate_recall_at_100",
                    "mean_collection_dense_top10_candidate_recall_at_100",
                )
                distribution_comparisons[mass_label] = {
                    "definition": "equal-weight-by-fit-collection query PCA minus pooled-by-query-row query PCA",
                    "point_estimate_deltas": {
                        metric: equal_summary[metric] - pooled_summary[metric]
                        for metric in comparison_metrics
                    },
                    "per_collection_qrel_recall_deltas": {
                        name: (
                            equal_summary["per_collection"][name]["gold_micro_recall_at_100"]
                            - pooled_summary["per_collection"][name]["gold_micro_recall_at_100"]
                        )
                        for name in COLLECTIONS
                    },
                    "paired_query_bootstrap_delta": {"metrics": paired},
                }
        per_rank[rank_key] = {
            "document_fit": {
                "generation_id": generation_id,
                "manifest_sha256": _sha256(baseline_manifest),
                "point_estimates": baseline_summary,
                "reproduction_validation": baseline_validation,
            },
            "training_query_pool": query_receipt,
            "query_distribution_modes": mode_rows,
            "query_distribution_comparisons": distribution_comparisons,
        }

    payload = {
        "schema": "lsr-joint-corpus-query-augmented-fit-v2",
        "inputs": {
            "sweep_file": sweep_path.name,
            "sweep_sha256": sweep_hash,
            "bootstrap_file": bootstrap_path.name,
            "bootstrap_sha256": _sha256(bootstrap_path),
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
                "collection_fit_helper_file": "collection_balanced_fit.py",
                "collection_fit_helper_sha256": _sha256(Path(__file__).with_name("collection_balanced_fit.py")),
                "bootstrap_helper_file": "rank_sweep_bootstrap.py",
                "bootstrap_helper_sha256": _sha256(Path(__file__).with_name("rank_sweep_bootstrap.py")),
                "train_eval_file": "train_eval.py",
                "train_eval_sha256": _sha256(Path(__file__).with_name("train_eval.py")),
                "numpy_version": np.__version__,
                "torch_version": str(torch.__version__),
            },
        },
        "protocol": {
            "fit_corpora": list(FIT_COLLECTIONS),
            "fit_documents": "all document vectors from the three fit corpora; no qrels consumed",
            "fit_queries": "training-split query vectors from the three fit corpora, selected by query ID only; query relevance values are not consumed",
            "query_mass_variants": list(query_masses),
            "query_mass_definition": "fraction of covariance mass assigned to the training-query embedding distribution; document distribution receives the remaining mass",
            "query_distribution_modes": {
                mode: {
                    "query_collection_weights": query_mode_weights[mode],
                    "definition": (
                        "each fit collection has equal mixture probability"
                        if mode == "equal_weight_by_fit_collection"
                        else "each training-query row has equal mixture probability"
                    ),
                }
                for mode in query_distribution_modes
            },
            "query_distribution_contrast": {
                "definition": "equal-weight-by-fit-collection minus pooled-by-query-row",
                "paired_bootstrap": "same seed and fixed collection/query ordering produce identical held-out query draws for all treatment-vs-document and direct weighting contrasts",
                "multiplicity": "exploratory descriptive intervals; no multiple-comparison adjustment; no winner claim",
            },
            "evaluation_collections": list(COLLECTIONS),
            "evaluation_query_splits": {
                "scifact": "MTEB test qrels",
                "nfcorpus": "MTEB test qrels",
                "nano_hotpotqa": "SHA256(query_id).digest()[0] mod 5 == 0; deterministic, not an official test split",
                "arguana": "MTEB test qrels; documents excluded from PCA fit but included in joined candidate universe",
            },
            "shortlist_size": 100,
            "stored_document_code_dtype": "float16",
            "qrel_metric": "micro recall over positive qrel rows from each collection in the full joined top-100 candidate universe",
            "mean_collection_qrel_metric": "equal-weight mean of four collection-specific micro qrel recalls; NanoHotpotQA has 10 test queries and 20 positive qrel rows",
            "bootstrap": {
                "replicates": replicates,
                "seed": seed,
                "resampling_unit": "held-out query cluster within each fixed collection; all qrel rows for a query stay together",
                "pairing": "same fixed-stratum query draws across document-only fit, every query mass, and all ranks",
                "conditioning": "conditional on the fixed corpus, cached query vectors, and fitted maps",
                "limitations": [
                    "Intervals do not include query-distribution, fit-corpus, embedding, or PCA-map sampling uncertainty.",
                    "This is a post-hoc comparison of four query masses at two ranks; intervals are exploratory and do not correct multiplicity or rank/mass selection.",
                    "The four benchmark collections do not establish performance on arbitrary corpora or answer quality.",
                    "The NanoHotpotQA test query split is a deterministic hash partition of a compact subset, not an official test set.",
                ],
            },
            "limitations": [
                "This is transductive within the three fit corpora at the document level; only query/qrel examples are held out for evaluation.",
                "Training query embeddings change the PCA basis but query relevance labels are not used.",
                "Equal weighting applies only to the query distribution; document covariance remains pooled by document row count, and ArguAna contributes no fit queries.",
                "The experiment measures low-rank retrieval and dense-neighbor retention, not final answers or persistent latent-world reasoning.",
            ],
        },
        "ranks": per_rank,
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
    parent = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep", type=Path, default=parent / "results" / "joint_corpus_atlas_rank_sweep_v2.json")
    parser.add_argument("--bootstrap", type=Path, default=parent / "results" / "joint_corpus_atlas_rank_sweep_v2_bootstrap.json")
    parser.add_argument("--seed-sensitivity", type=Path, default=parent / "results" / "joint_corpus_atlas_random_projection_seed_sensitivity_v1.json")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_EMBEDDER_PATH)
    parser.add_argument("--output", type=Path, default=parent / "results" / "joint_corpus_atlas_query_augmented_fit_v2.json")
    parser.add_argument("--ranks", type=int, nargs="+", default=[128, 256])
    parser.add_argument(
        "--query-masses",
        type=float,
        nargs="+",
        default=[0.001, 0.01, 0.025, 0.05, 0.075, 0.10, 0.25, 0.50],
    )
    parser.add_argument(
        "--query-distribution-modes",
        nargs="+",
        choices=("pooled_by_query_row", "equal_weight_by_fit_collection"),
        default=("pooled_by_query_row", "equal_weight_by_fit_collection"),
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--replicates", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20261201)
    args = parser.parse_args()
    result = run_query_augmented_fit(
        sweep_path=args.sweep,
        bootstrap_path=args.bootstrap,
        seed_sensitivity_path=args.seed_sensitivity,
        cache_dir=args.cache_dir,
        work_dir=args.work_dir,
        output_path=args.output,
        model_path=args.model_path,
        ranks=tuple(args.ranks),
        query_masses=tuple(args.query_masses),
        query_distribution_modes=tuple(args.query_distribution_modes),
        device_name=args.device,
        replicates=args.replicates,
        seed=args.seed,
    )
    brief = {}
    for rank, row in result["ranks"].items():
        brief[rank] = {
            "modes": {
                mode: {
                    mass: {
                        "document_qrel_macro": values["point_estimates"]["document_pca"]["mean_collection_micro_qrel_recall_at_100"],
                        "query_augmented_qrel_macro": values["point_estimates"]["query_augmented_pca"]["mean_collection_micro_qrel_recall_at_100"],
                        "delta_ci_vs_document_fit": values["paired_query_bootstrap_delta"]["metrics"]["mean_collection_micro_qrel_recall_at_100"],
                    }
                    for mass, values in mode_values["query_mass_variants"].items()
                }
                for mode, mode_values in row["query_distribution_modes"].items()
            },
            "equal_minus_pooled_query_distribution": row["query_distribution_comparisons"],
        }
    print(json.dumps({"ranks": brief, "runtime": result["runtime"]}, sort_keys=True), flush=True)
    print(f"Wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
