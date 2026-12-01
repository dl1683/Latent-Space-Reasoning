"""Fit and measure the source-linked low-rank corpus atlas on cached data."""

from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import re
import tempfile
import time

import numpy as np
import torch

from experiments.joint_corpus_v1.atlas import CorpusAtlas, LowRankCorpusMap
from experiments.joint_corpus_v1.embedder import Qwen3TextEmbedder, fingerprint_tokenizer
from experiments.joint_corpus_v1.train_eval import (
    DEFAULT_EMBEDDER_PATH,
    CorpusDataset,
    _embedding_cache_key_v2,
    _embedding_manifest_json,
    _sha256_file,
    build_embedding_execution_manifest,
    embed_dataset,
    _load_mteb,
    _load_nano_hotpot,
    model_snapshot_file_hashes,
    _query_index,
    _positive_ids,
    _ranking_metrics,
)


def _load_cached_embeddings(
    data: CorpusDataset,
    *,
    cache_dir: Path,
    execution_manifest: dict,
) -> bool:
    key = _embedding_cache_key_v2(data, execution_manifest)
    path = cache_dir / f"{data.name}-v2-{key}.npz"
    if not path.is_file():
        return False
    with np.load(path, allow_pickle=False) as cache:
        if (str(cache["cache_key"].item()) != key
                or str(cache["execution_manifest_json"].item())
                != _embedding_manifest_json(execution_manifest)):
            raise ValueError(f"v2 embedding cache manifest differs for {data.name}")
        if not np.array_equal(cache["document_ids"], np.asarray(data.document_ids, dtype=np.str_)):
            raise ValueError(f"cached document IDs differ for {data.name}")
        if not np.array_equal(cache["query_ids"], np.asarray(sorted(data.queries), dtype=np.str_)):
            raise ValueError(f"cached query IDs differ for {data.name}")
        document_vectors = cache["document_vectors"]
        query_vectors = cache["query_vectors"]
        if (document_vectors.dtype != np.float32 or query_vectors.dtype != np.float32
                or document_vectors.shape[0] != len(data.chunks)
                or query_vectors.shape[0] != len(data.queries)
                or document_vectors.ndim != 2 or query_vectors.ndim != 2
                or document_vectors.shape[1] != query_vectors.shape[1]
                or document_vectors.shape[1] != execution_manifest["model"]["output_width"]
                or not np.isfinite(document_vectors).all()
                or not np.isfinite(query_vectors).all()):
            raise ValueError(f"cached vectors are invalid for {data.name}")
        data.document_vectors = document_vectors
        data.query_vectors = query_vectors
    return True


def _records(data: CorpusDataset) -> list[dict]:
    rows = []
    for chunk in data.chunks:
        row = asdict(chunk)
        row["collection"] = data.name
        # IDs are qualified because corpora may reuse local document IDs.
        row["chunk_id"] = f"{data.name}:{chunk.chunk_id}"
        row["source_id"] = f"{data.name}:{chunk.source_id}"
        row.pop("text", None)
        rows.append(row)
    return rows


@torch.inference_mode()
def _measure(
    atlas: CorpusAtlas,
    datasets: dict[str, CorpusDataset],
    all_embeddings: torch.Tensor,
    *,
    device: torch.device,
) -> dict:
    all_codes = atlas.codes.to(device=device, dtype=torch.float32)
    all_vectors = all_embeddings.to(device=device, dtype=torch.float32)
    result = {"datasets": {}, "joint_collection_routing": {}}
    exact_top10_recall = {k: [] for k in (24, 50, 100, 250)}
    max_exact_top10_rank: list[int] = []
    gold_routing = {
        k: {
            "query_recall_dense": [],
            "query_recall_atlas": [],
            "gold_total": 0,
            "dense_hits": 0,
            "atlas_hits": 0,
            "zero_overlap_total": 0,
            "zero_overlap_dense_hits": 0,
            "zero_overlap_atlas_hits": 0,
            "atlas_only_gold_hits": 0,
            "dense_only_gold_hits": 0,
        }
        for k in exact_top10_recall
    }

    offset = 0
    for name, data in datasets.items():
        if data.document_vectors is None or data.query_vectors is None:
            raise ValueError(f"{name} embeddings are not loaded")
        local_start = offset
        local_end = offset + len(data.chunks)
        local_codes = all_codes[local_start:local_end]
        local_vectors = all_vectors[local_start:local_end]
        offset = local_end

        query_ids = data.query_ids("test")
        query_lookup = _query_index(data)
        query_rows = np.asarray([query_lookup[qid] for qid in query_ids], dtype=np.int64)
        query_np = data.query_vectors[query_rows]
        query_vectors = torch.as_tensor(query_np, dtype=torch.float32, device=device)
        query_codes = atlas.model.encode(query_vectors)

        exact_local = query_vectors @ local_vectors.T
        approx_local = query_codes @ local_codes.T
        exact_metrics = _ranking_metrics(exact_local.float().cpu().numpy(), query_ids, data)
        approx_metrics = _ranking_metrics(approx_local.float().cpu().numpy(), query_ids, data)

        reconstructed = atlas.model.decode(local_codes)
        original_norm = torch.nn.functional.normalize(local_vectors, dim=-1)
        reconstructed_norm = torch.nn.functional.normalize(reconstructed, dim=-1)
        reconstruction_cosine = (original_norm * reconstructed_norm).sum(dim=-1).mean()
        dataset_row = {
            "heldout_queries": len(query_ids),
            "collection_rows": len(data.chunks),
            "dense_exact_qwen_retrieval": exact_metrics,
            "low_rank_atlas_retrieval_within_collection": approx_metrics,
            "mean_reconstruction_cosine": float(reconstruction_cosine.item()),
        }

        # The full union is the harness's target world. Compare low-rank top-K
        # against dense Qwen top-10 without using qrels to fit the map.
        exact_union = query_vectors @ all_vectors.T
        approx_union = query_codes @ all_codes.T
        exact10 = torch.topk(exact_union, k=10, dim=1).indices
        max_rank_for_row = torch.full(
            (len(query_ids),), all_vectors.shape[0], dtype=torch.long, device=device
        )
        union_recalls = {k: [] for k in exact_top10_recall}
        for k in exact_top10_recall:
            approximate_top = torch.topk(
                approx_union, k=min(k, approx_union.shape[1]), dim=1
            ).indices
            for row_index in range(len(query_ids)):
                exact_set = set(exact10[row_index].tolist())
                approximate_set = set(approximate_top[row_index].tolist())
                union_recalls[k].append(len(exact_set & approximate_set) / 10.0)
        order = torch.argsort(approx_union, dim=1, descending=True)
        ranks = torch.empty_like(order)
        ranks.scatter_(1, order, torch.arange(order.shape[1], device=device).expand_as(order))
        for row_index in range(len(query_ids)):
            max_rank_for_row[row_index] = ranks[row_index, exact10[row_index]].max() + 1
        for k in exact_top10_recall:
            exact_top10_recall[k].extend(union_recalls[k])
        max_exact_top10_rank.extend(max_rank_for_row.cpu().tolist())

        dense_gold_top = {
            k: torch.topk(exact_union, k=min(k, exact_union.shape[1]), dim=1).indices
            for k in exact_top10_recall
        }
        atlas_gold_top = {
            k: torch.topk(approx_union, k=min(k, approx_union.shape[1]), dim=1).indices
            for k in exact_top10_recall
        }
        doc_lookup = {doc_id: index for index, doc_id in enumerate(data.document_ids)}
        for row_index, query_id in enumerate(query_ids):
            gold_ids = _positive_ids(data, query_id)
            if not gold_ids:
                continue
            gold_positions = {
                local_start + doc_lookup[doc_id]
                for doc_id in gold_ids
                if doc_id in doc_lookup
            }
            query_terms = set(re.findall(r"[\w]+", data.queries[query_id].casefold()))
            zero_overlap_positions = {
                local_start + doc_lookup[doc_id]
                for doc_id in gold_ids
                if doc_id in doc_lookup
                and not query_terms.intersection(
                    re.findall(
                        r"[\w]+",
                        data.chunks[doc_lookup[doc_id]].text.casefold(),
                    )
                )
            }
            if not gold_positions:
                continue
            for k in exact_top10_recall:
                dense_set = set(dense_gold_top[k][row_index].tolist())
                atlas_set = set(atlas_gold_top[k][row_index].tolist())
                stats = gold_routing[k]
                stats["query_recall_dense"].append(
                    len(gold_positions & dense_set) / len(gold_positions)
                )
                stats["query_recall_atlas"].append(
                    len(gold_positions & atlas_set) / len(gold_positions)
                )
                stats["gold_total"] += len(gold_positions)
                stats["dense_hits"] += len(gold_positions & dense_set)
                stats["atlas_hits"] += len(gold_positions & atlas_set)
                stats["zero_overlap_total"] += len(zero_overlap_positions)
                stats["zero_overlap_dense_hits"] += len(zero_overlap_positions & dense_set)
                stats["zero_overlap_atlas_hits"] += len(zero_overlap_positions & atlas_set)
                stats["atlas_only_gold_hits"] += len(
                    gold_positions & (atlas_set - dense_set)
                )
                stats["dense_only_gold_hits"] += len(
                    gold_positions & (dense_set - atlas_set)
                )
        dataset_row["joint_union_exact_top10_candidate_recall"] = {
            f"recall_at_{k}": float(np.mean(union_recalls[k]))
            for k in exact_top10_recall
        }
        dataset_row["joint_union_exact_top10_worst_rank_median"] = float(
            np.median(max_rank_for_row.cpu().numpy())
        )

        sample_query_id = query_ids[0]
        sample_query_vector = data.query_vectors[query_lookup[sample_query_id]]
        route = atlas.route(sample_query_vector, candidate_count=8, slot_count=3, examples_per_slot=2)
        dataset_row["sample_route"] = {
            "query_id": sample_query_id,
            "coverage_signal": route["coverage_signal"],
            "likely_collections": route["likely_collections"],
            "matching_latent_areas": route["matching_latent_areas"],
            "coarse_source_candidates": route["coarse_source_candidates"][:5],
            "handoff": route["handoff"],
        }
        result["datasets"][name] = dataset_row

    result["joint_collection_routing"] = {
        "query_count": len(max_exact_top10_rank),
        "dense_qwen_top10_recall_in_low_rank_shortlist": {
            f"recall_at_{k}": float(np.mean(values))
            for k, values in exact_top10_recall.items()
        },
        "median_worst_rank_of_dense_top10": float(np.median(max_exact_top10_rank)),
        "worst_dense_top10_rank_percentiles": {
            f"p{percentile}": float(np.percentile(max_exact_top10_rank, percentile))
            for percentile in (90, 95, 99, 100)
        },
        "interpretation": (
            "Candidate recall measures whether the compact atlas points a harness "
            "toward passages found by dense Qwen search over the full joined corpus."
        ),
    }
    result["gold_evidence_routing"] = {
        f"at_{k}": {
            "query_count": len(gold_routing[k]["query_recall_dense"]),
            "gold_support_rows": gold_routing[k]["gold_total"],
            "mean_query_recall_dense_qwen": float(
                np.mean(gold_routing[k]["query_recall_dense"])
            ),
            "mean_query_recall_low_rank_atlas": float(
                np.mean(gold_routing[k]["query_recall_atlas"])
            ),
            "micro_recall_dense_qwen": gold_routing[k]["dense_hits"]
            / max(gold_routing[k]["gold_total"], 1),
            "micro_recall_low_rank_atlas": gold_routing[k]["atlas_hits"]
            / max(gold_routing[k]["gold_total"], 1),
            "zero_lexical_overlap_support_rows": gold_routing[k]["zero_overlap_total"],
            "zero_overlap_recall_dense_qwen": gold_routing[k]["zero_overlap_dense_hits"]
            / max(gold_routing[k]["zero_overlap_total"], 1),
            "zero_overlap_recall_low_rank_atlas": gold_routing[k]["zero_overlap_atlas_hits"]
            / max(gold_routing[k]["zero_overlap_total"], 1),
            "atlas_only_gold_rows_in_shortlist": gold_routing[k]["atlas_only_gold_hits"],
            "dense_only_gold_rows_in_shortlist": gold_routing[k]["dense_only_gold_hits"],
        }
        for k in exact_top10_recall
    }
    return result


def run(
    *,
    rank: int = 128,
    slots: int = 48,
    device_name: str = "cuda",
    cache_dir: Path | None = None,
    model_path: Path = DEFAULT_EMBEDDER_PATH,
    map_model_path: Path | None = None,
    artifact_root: Path | None = None,
    result_path: Path | None = None,
    embed_batch_size: int = 4,
    embed_shard_size: int = 128,
    pause_seconds: float = 0.3,
) -> dict:
    cache_dir = cache_dir or Path(tempfile.gettempdir()) / "lsr_joint_corpus_v1"
    artifact_root = artifact_root or Path(tempfile.gettempdir()) / "lsr_joint_corpus_atlas_v1"
    map_model_path = map_model_path or Path(__file__).resolve().parent / "artifacts" / "joint_corpus_map_v1.safetensors"
    result_path = result_path or Path(__file__).resolve().parent / "results" / "joint_corpus_atlas_v1.json"
    if not model_path.is_dir():
        raise FileNotFoundError(f"cached embedding model snapshot is missing: {model_path}")
    config_path = model_path / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"embedding model config is missing: {config_path}")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        model_path, local_files_only=True, trust_remote_code=False, use_fast=True,
    )
    tokenizer.padding_side = "right"
    tokenizer_fingerprint = fingerprint_tokenizer(tokenizer)
    model_config_sha256 = hashlib.sha256(config_path.read_bytes()).hexdigest()
    model_file_hashes = model_snapshot_file_hashes(model_path)
    if not torch.cuda.is_available() and device_name.startswith("cuda"):
        device_name = "cpu"
    device = torch.device(device_name)

    datasets = {
        "scifact": _load_mteb("scifact", "train", "test"),
        "nfcorpus": _load_mteb("nfcorpus", "train", "test"),
        "nano_hotpotqa": _load_nano_hotpot(),
        "arguana": _load_mteb("arguana", "test", "test"),
    }
    execution_manifests = {
        name: build_embedding_execution_manifest(
            data,
            model_path=model_path,
            tokenizer=tokenizer,
            device=device,
            batch_size=embed_batch_size,
            max_length=384,
            shard_size=embed_shard_size,
            model_file_hashes=model_file_hashes,
        )
        for name, data in datasets.items()
    }
    missing = []
    for data in datasets.values():
        if not _load_cached_embeddings(
            data,
            cache_dir=cache_dir,
            execution_manifest=execution_manifests[data.name],
        ):
            missing.append(data)
    if missing:
        embedder = Qwen3TextEmbedder(
            model_path,
            device=str(device),
            batch_size=embed_batch_size,
            max_length=384,
            local_files_only=True,
        )
        for data in missing:
            stats = embed_dataset(
                data,
                embedder,
                cache_dir=cache_dir,
                max_length=384,
                shard_size=embed_shard_size,
                pause_seconds=pause_seconds,
                execution_manifest=execution_manifests[data.name],
            )
            print(
                f"Embedded {data.name}: {stats['document_count']} passages, "
                f"{stats['query_count']} queries, cache_reused={stats['reused']}",
                flush=True,
            )

    dataset_embedding_caches = {}
    for name, data in datasets.items():
        manifest = execution_manifests[name]
        key = _embedding_cache_key_v2(data, manifest)
        cache_path = cache_dir / f"{name}-v2-{key}.npz"
        if not cache_path.is_file():
            raise FileNotFoundError(f"v2 embedding cache is missing for {name}: {cache_path}")
        dataset_embedding_caches[name] = {
            "cache_format": "v2",
            "cache_key": key,
            "cache_sha256": _sha256_file(cache_path),
            "cache_file": cache_path.name,
            "execution_manifest": manifest,
            "vector_shape": [len(data.chunks), int(data.document_vectors.shape[1])],
            "vector_dtype": str(data.document_vectors.dtype),
        }

    fit_names = ("scifact", "nfcorpus", "nano_hotpotqa")
    fit_matrix = np.concatenate(
        [datasets[name].document_vectors for name in fit_names], axis=0
    )
    all_vectors = np.concatenate(
        [data.document_vectors for data in datasets.values()], axis=0
    )
    records = [row for data in datasets.values() for row in _records(data)]
    print(
        f"Fitting rank-{rank} corpus map on {len(fit_matrix)} source vectors; "
        f"building one joined atlas over {len(all_vectors)} sources on {device}.",
        flush=True,
    )

    start = time.perf_counter()
    model = LowRankCorpusMap(input_width=all_vectors.shape[1], rank=rank)
    model.fit(torch.as_tensor(fit_matrix), device=device)
    atlas = CorpusAtlas.build(
        model,
        torch.as_tensor(all_vectors),
        records,
        slot_count=slots,
        device=device,
    )
    fit_seconds = time.perf_counter() - start
    atlas.metadata["fit_seconds"] = fit_seconds
    atlas.metadata["fit_corpora"] = list(fit_names)
    atlas.metadata["fit_objective"] = (
        "unsupervised least-squares reconstruction of frozen passage embeddings; "
        "no relevance labels or query judgments used"
    )
    atlas.metadata["embedding_space"] = {
        "model": "Qwen/Qwen3-Embedding-0.6B",
        "snapshot": model_path.name,
        "model_config_sha256": model_config_sha256,
        "tokenizer_fingerprint": tokenizer_fingerprint,
        "width": int(all_vectors.shape[1]),
        "document_pooling": "last attended token, L2-normalized",
        "query_instruction": Qwen3TextEmbedder.query_text("{text}"),
        "max_length": 384,
    }
    atlas.metadata["dataset_embedding_caches"] = dataset_embedding_caches
    atlas.metadata["dataset_manifests"] = {
        name: {"revision": data.revision, "files_sha256": data.source_files}
        for name, data in datasets.items()
    }
    model.save(
        map_model_path,
        metadata={
            "fit_corpora": list(fit_names),
            "fit_objective": atlas.metadata["fit_objective"],
            "embedding_space": atlas.metadata["embedding_space"],
            "dataset_manifests": atlas.metadata["dataset_manifests"],
            "dataset_embedding_caches": atlas.metadata["dataset_embedding_caches"],
        },
    )
    generation_id = atlas.save(artifact_root)
    atlas = CorpusAtlas.load(artifact_root, generation_id=generation_id)

    measured = _measure(
        atlas,
        datasets,
        torch.as_tensor(all_vectors),
        device=device,
    )
    print("Fitting same-rank random orthogonal control.", flush=True)
    random_start = time.perf_counter()
    random_model = LowRankCorpusMap(input_width=all_vectors.shape[1], rank=rank)
    random_model.fit_random(torch.as_tensor(fit_matrix), seed=31, device=device)
    random_atlas = CorpusAtlas.build(
        random_model,
        torch.as_tensor(all_vectors),
        records,
        slot_count=slots,
        device=device,
        seed=31,
    )
    random_fit_seconds = time.perf_counter() - random_start
    random_measured = _measure(
        random_atlas,
        datasets,
        torch.as_tensor(all_vectors),
        device=device,
    )
    result = {
        "schema": "lsr-joint-corpus-atlas-v1-results",
        "atlas_root": str(artifact_root),
        "map_model_path": str(map_model_path),
        "generation_id": generation_id,
        "dataset_embedding_caches": dataset_embedding_caches,
        "model": atlas.metadata["model"],
        "storage": atlas.metadata["storage"],
        "fit_corpora": list(fit_names),
        "fit_objective": atlas.metadata["fit_objective"],
        "fit_seconds": fit_seconds,
        "joined_collection_rows": len(records),
        "joined_collection_counts": atlas.metadata["collection_counts"],
        "corpus_overview": atlas.overview(area_count=12, examples_per_area=2),
        "evaluation": measured,
        "random_projection_control": {
            "model": random_atlas.metadata["model"],
            "fit_seconds": random_fit_seconds,
            "fit_objective": "same-rank mean-centered random orthogonal projection",
            "evaluation": random_measured,
        },
        "limits": [
            "The atlas is a coarse routing/index map, not final retrieval or answer evidence.",
            "A weak latent match is not proof that a corpus lacks the requested information.",
            "The slot names are latent IDs; representative source previews ground them for a harness.",
            "Quality is measured on cached public retrieval corpora, not arbitrary private corpora.",
        ],
    }
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"Atlas ready: rank={rank}, rows={len(records)}, "
        f"compression={atlas.metadata['storage']['compression_ratio_vs_float32']:.1f}x, "
        f"variance={atlas.metadata['model']['explained_variance_ratio']:.3f}.",
        flush=True,
    )
    print(f"Wrote {artifact_root} and {result_path}", flush=True)
    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rank", type=int, default=128)
    parser.add_argument("--slots", type=int, default=48)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--map-model", type=Path, default=None)
    parser.add_argument("--artifact-root", type=Path, default=None)
    parser.add_argument("--embed-batch-size", type=int, default=4)
    parser.add_argument("--embed-shard-size", type=int, default=128)
    parser.add_argument("--pause-seconds", type=float, default=0.3)
    args = parser.parse_args()
    run(
        rank=args.rank,
        slots=args.slots,
        device_name=args.device,
        cache_dir=args.cache_dir,
        map_model_path=args.map_model,
        artifact_root=args.artifact_root,
        embed_batch_size=args.embed_batch_size,
        embed_shard_size=args.embed_shard_size,
        pause_seconds=args.pause_seconds,
    )
