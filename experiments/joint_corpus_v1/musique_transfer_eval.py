"""No-refit MuSiQue candidate-pool reranking check for the frozen joint map.

This is a transfer diagnostic for the representation layer. Every question is
ranked only within its supplied paragraph pool. It is not large-corpus search,
answer-quality evidence, or a clean generalization claim when source overlap is
present. Gold support fields are withheld from the embedding and ranking
functions and are read only after all three ranking arms have been produced.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import time
import unicodedata

import numpy as np
import torch

from experiments.joint_corpus_v1.atlas import LowRankCorpusMap
from experiments.joint_corpus_v1.embedder import Qwen3TextEmbedder
from experiments.joint_corpus_v1.train_eval import (
    DEFAULT_EMBEDDER_PATH,
    CorpusDataset,
    _load_mteb,
    _load_nano_hotpot,
    build_embedding_execution_manifest,
    embed_dataset,
)
from experiments.joint_corpus_v1.joint_corpus import CorpusChunk


DATASET_SHA256 = "15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b"
DATASET_REVISION = "763b65f844118a148e92bb88e7de5cb191b4c5dc"
DEFAULT_MAP = Path(__file__).resolve().parent / "artifacts" / "joint_corpus_map_v2.safetensors"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "results" / "joint_corpus_musique_transfer_v1.json"
DEFAULT_CACHE = Path(os.environ.get("TEMP", ".")) / "lsr_joint_corpus_musique_transfer_v1"
K_VALUES = (1, 2, 4, 8, 16)
FIT_DATASETS = ("scifact", "nfcorpus", "nano_hotpotqa")


@dataclass
class TransferInputs:
    source_rows: list[dict]
    gold_supports: dict[str, set[int]]
    dataset: CorpusDataset
    document_keys: tuple[str, ...]
    document_titles: tuple[str, ...]
    document_texts: tuple[str, ...]
    task_document_positions: np.ndarray
    task_valid_positions: np.ndarray
    task_ids: tuple[str, ...]
    task_hops: tuple[int, ...]


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _normalized(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _canonical_source(row: dict) -> dict:
    """Copy only fields allowed to reach the encoder or ranker."""
    paragraphs = []
    for paragraph in row["paragraphs"]:
        paragraphs.append({
            "idx": int(paragraph["idx"]),
            "title": str(paragraph["title"]),
            "paragraph_text": str(paragraph["paragraph_text"]),
        })
    return {"id": str(row["id"]), "question": str(row["question"]),
            "paragraphs": paragraphs}


def prepare_inputs(
    dataset_path: Path,
    *,
    start_index: int = 150,
    limit: int | None = None,
) -> TransferInputs:
    raw = dataset_path.read_bytes()
    digest = _sha256_bytes(raw)
    if digest != DATASET_SHA256:
        raise ValueError("unexpected MuSiQue development snapshot")
    all_rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    if len(all_rows) != 2417 or start_index < 0 or start_index >= len(all_rows):
        raise ValueError("unexpected dataset size or invalid file-order selection")
    selected = all_rows[start_index:]
    if limit is not None:
        if limit <= 0:
            raise ValueError("limit must be positive")
        selected = selected[:limit]
    source_rows = [_canonical_source(row) for row in selected]
    task_ids = [row["id"] for row in source_rows]
    if len(task_ids) != len(set(task_ids)) or any(not row["question"].strip() for row in source_rows):
        raise ValueError("selected MuSiQue rows must have unique IDs and nonempty questions")

    # Keep annotations in a distinct evaluator-only value. The embedding
    # dataset and all ranking functions below receive source fields only.
    gold_supports = {
        str(raw_row["id"]): {
            int(paragraph["idx"])
            for paragraph in raw_row["paragraphs"]
            if paragraph.get("is_supporting") is True
        }
        for raw_row in selected
    }

    doc_records: dict[str, tuple[str, str]] = {}
    row_doc_positions: list[list[int]] = []
    for row in source_rows:
        positions = []
        for paragraph in row["paragraphs"]:
            title = paragraph["title"]
            body = paragraph["paragraph_text"]
            text = title + "\n" + body
            key = _sha256_bytes(text.encode("utf-8"))
            if key in doc_records and doc_records[key] != (title, text):
                raise ValueError("SHA-256 collision while deduplicating MuSiQue passages")
            doc_records[key] = (title, text)
            positions.append(key)
        row_doc_positions.append(positions)

    document_keys = tuple(sorted(doc_records))
    key_to_index = {key: index for index, key in enumerate(document_keys)}
    document_titles = tuple(doc_records[key][0] for key in document_keys)
    document_texts = tuple(doc_records[key][1] for key in document_keys)
    chunks = tuple(
        CorpusChunk(
            chunk_id=key,
            source_id=key,
            text=doc_records[key][1],
            source_uri=f"musique_ans_v1.0_dev.jsonl#content-sha256={key}",
            revision=digest,
        )
        for key in document_keys
    )
    queries = {row["id"]: row["question"] for row in source_rows}
    dataset = CorpusDataset(
        name="musique_dev_tail150",
        revision=digest,
        chunks=chunks,
        queries=queries,
        qrels={},
        splits={"all": tuple(sorted(queries))},
        source_files={
            "musique_ans_v1.0_dev.jsonl": digest,
            "file_order_start_index": _sha256_bytes(str(start_index).encode("ascii")),
        },
    )
    max_pool = max(len(positions) for positions in row_doc_positions)
    task_document_positions = np.full((len(source_rows), max_pool), -1, dtype=np.int32)
    task_valid_positions = np.zeros((len(source_rows), max_pool), dtype=np.bool_)
    for row_index, positions in enumerate(row_doc_positions):
        mapped = [key_to_index[key] for key in positions]
        task_document_positions[row_index, :len(mapped)] = mapped
        task_valid_positions[row_index, :len(mapped)] = True
    task_hops = tuple(int(re.match(r"([234])hop", row["id"]).group(1))
                      for row in source_rows)
    return TransferInputs(
        source_rows=source_rows,
        gold_supports=gold_supports,
        dataset=dataset,
        document_keys=document_keys,
        document_titles=document_titles,
        document_texts=document_texts,
        task_document_positions=task_document_positions,
        task_valid_positions=task_valid_positions,
        task_ids=tuple(row["id"] for row in source_rows),
        task_hops=task_hops,
    )


def load_pinned_fit_corpora(map_path: Path) -> tuple[dict, list[CorpusDataset]]:
    manifest = json.loads(map_path.with_suffix(".json").read_text(encoding="utf-8"))
    if manifest.get("schema") != "lsr-low-rank-corpus-map-v1":
        raise ValueError("unknown frozen corpus-map manifest")
    metadata = manifest.get("metadata", {})
    revisions = {
        name: metadata.get("dataset_manifests", {}).get(name, {}).get("revision")
        for name in FIT_DATASETS
    }
    if any(not revisions[name] for name in FIT_DATASETS):
        raise ValueError("map manifest is missing a fit-corpus revision")
    corpora = [
        _load_mteb("scifact", "train", "test", revision=revisions["scifact"]),
        _load_mteb("nfcorpus", "train", "test", revision=revisions["nfcorpus"]),
        _load_nano_hotpot(revision=revisions["nano_hotpotqa"]),
    ]
    for corpus in corpora:
        expected = metadata["dataset_manifests"][corpus.name]["files_sha256"]
        actual = {key.replace("\\", "/"): value for key, value in corpus.source_files.items()}
        expected = {key.replace("\\", "/"): value for key, value in expected.items()}
        # Some pinned manifests name train/test qrels separately while the
        # loader records only the paths it consumed. Every consumed file must
        # match exactly; a missing fit source file is a hard stop.
        if any(expected.get(key) != value for key, value in actual.items()):
            raise ValueError(f"{corpus.name} source-file hashes differ from the frozen map manifest")
        if any(key not in expected for key in actual):
            raise ValueError(f"{corpus.name} uses an unrecorded fit-corpus file")
    return manifest, corpora


def validate_embedding_manifest_against_fit(
    map_manifest: dict, live_manifest: dict
) -> None:
    """Require byte-compatible encoder/runtime settings with the frozen fit."""
    cache_receipts = map_manifest.get("metadata", {}).get("dataset_embedding_caches", {})
    reference = cache_receipts.get("scifact", {}).get("execution_manifest")
    if not isinstance(reference, dict):
        raise ValueError("map manifest is missing the frozen Qwen execution recipe")
    mismatches = [
        key for key, expected in reference.items()
        if key != "dataset" and live_manifest.get(key) != expected
    ]
    if mismatches:
        raise ValueError(
            "live MuSiQue embedding recipe differs from the frozen fit: "
            + ", ".join(sorted(mismatches))
        )


def _shingles(text: str, width: int = 5) -> frozenset[int]:
    tokens = re.findall(r"(?u)\w+", _normalized(text))
    if len(tokens) < width:
        return frozenset()
    return frozenset(
        int.from_bytes(
            hashlib.blake2b(
                " ".join(tokens[index:index + width]).encode("utf-8"),
                digest_size=8,
                person=b"lsr5gram",
            ).digest(),
            "big",
        )
        for index in range(len(tokens) - width + 1)
    )


def audit_fit_overlap(
    inputs: TransferInputs,
    corpora: list[CorpusDataset],
    *,
    near_duplicate_threshold: float = 0.80,
) -> dict:
    """Screen exact text, first-line title proxies, exact questions, and 5-gram Jaccard."""
    fit_texts = [chunk.text for corpus in corpora for chunk in corpus.chunks]
    fit_queries = { _normalized(query)
                    for corpus in corpora for query in corpus.queries.values() }
    normalized_fit = {_normalized(text) for text in fit_texts}
    fit_title_prefixes = {
        _normalized(text.splitlines()[0])
        for text in fit_texts
        if text.splitlines() and len(text.splitlines()[0].split()) <= 30
    }
    unique_fit_texts = sorted(normalized_fit)
    fit_shingle_sets = [_shingles(text) for text in unique_fit_texts]
    postings: dict[int, list[int]] = defaultdict(list)
    for fit_index, shingles in enumerate(fit_shingle_sets):
        for shingle in shingles:
            postings[shingle].append(fit_index)

    overlap_by_key: dict[str, dict] = {}
    near_counts = Counter()
    started = time.perf_counter()
    for index, key in enumerate(inputs.document_keys):
        title = inputs.document_titles[index]
        text = inputs.document_texts[index]
        body = text.split("\n", 1)[1]
        exact = _normalized(text) in normalized_fit or _normalized(body) in normalized_fit
        title_prefix = _normalized(title) in fit_title_prefixes
        target_shingles = _shingles(text)
        intersections: dict[int, int] = {}
        for shingle in target_shingles:
            for fit_index in postings.get(shingle, ()):
                intersections[fit_index] = intersections.get(fit_index, 0) + 1
        best_jaccard = 0.0
        best_fit_index = None
        for fit_index, shared in intersections.items():
            union = len(target_shingles) + len(fit_shingle_sets[fit_index]) - shared
            similarity = shared / union if union else 0.0
            if similarity > best_jaccard:
                best_jaccard, best_fit_index = similarity, fit_index
        near = best_jaccard >= near_duplicate_threshold
        near_counts["unique_target_docs_checked"] += 1
        near_counts["docs_with_any_shared_5gram"] += bool(intersections)
        near_counts["docs_near_duplicate"] += near
        overlap_by_key[key] = {
            "exact_text_overlap": exact,
            "fit_text_first_line_title_prefix": title_prefix,
            "max_fit_5gram_jaccard": best_jaccard,
            "near_duplicate": near,
            "nearest_fit_text_index": best_fit_index if near else None,
        }
        if index and index % 2500 == 0:
            print(f"Overlap audit: {index}/{len(inputs.document_keys)} unique passages",
                  flush=True)

    task_flags = []
    exact_question_count = 0
    for row in inputs.source_rows:
        passage_flags = []
        for paragraph in row["paragraphs"]:
            key = _sha256_bytes(
                (paragraph["title"] + "\n" + paragraph["paragraph_text"]).encode("utf-8")
            )
            flags = overlap_by_key[key]
            passage_flags.append((paragraph, flags))
        any_candidate = any(
            flag["exact_text_overlap"]
            or flag["fit_text_first_line_title_prefix"]
            or flag["near_duplicate"]
            for _, flag in passage_flags
        )
        exact_question_count += _normalized(row["question"]) in fit_queries
        task_flags.append({
            "task_id": row["id"],
            "any_candidate_fit_overlap": any_candidate,
            "candidate_exact_text_overlap": any(
                flag["exact_text_overlap"] for _, flag in passage_flags),
            "candidate_title_prefix_overlap": any(
                flag["fit_text_first_line_title_prefix"] for _, flag in passage_flags),
            "candidate_near_duplicate": any(
                flag["near_duplicate"] for _, flag in passage_flags),
        })
    return {
        "fit_document_rows": len(fit_texts),
        "fit_unique_normalized_texts": len(unique_fit_texts),
        "fit_query_count": sum(len(corpus.queries) for corpus in corpora),
        "exact_question_overlap_count": exact_question_count,
        "title_proxy": "exact normalized MuSiQue title == first line of any frozen fit document text; for NanoHotpotQA this is only a text-prefix proxy, not an authoritative page ID",
        "near_duplicate_method": "maximum Jaccard over unique five-word shingle sets against each full frozen fit document text",
        "near_duplicate_threshold": near_duplicate_threshold,
        "near_duplicate_screen": dict(near_counts),
        "overlap_audit_seconds": time.perf_counter() - started,
        "passage_flags": overlap_by_key,
        "task_flags": {row["id"]: flag for row, flag in zip(inputs.source_rows, task_flags)},
        "task_counts": {
            "tasks": len(task_flags),
            "any_candidate_fit_overlap": sum(row["any_candidate_fit_overlap"] for row in task_flags),
            "candidate_exact_text_overlap": sum(row["candidate_exact_text_overlap"] for row in task_flags),
            "candidate_title_prefix_overlap": sum(row["candidate_title_prefix_overlap"] for row in task_flags),
            "candidate_near_duplicate": sum(row["candidate_near_duplicate"] for row in task_flags),
        },
    }


def attach_support_overlap(overlap: dict, inputs: TransferInputs) -> None:
    """Use support labels only after the ranking arms have been computed."""
    for row in inputs.source_rows:
        flags = overlap["task_flags"][row["id"]]
        support_flags = []
        for paragraph in row["paragraphs"]:
            if paragraph["idx"] not in inputs.gold_supports[row["id"]]:
                continue
            key = _sha256_bytes(
                (paragraph["title"] + "\n" + paragraph["paragraph_text"]).encode("utf-8")
            )
            support_flags.append(overlap["passage_flags"][key])
        flags.update({
            "any_support_fit_overlap": any(
                value["exact_text_overlap"]
                or value["fit_text_first_line_title_prefix"]
                or value["near_duplicate"]
                for value in support_flags
            ),
            "support_exact_text_overlap": any(
                value["exact_text_overlap"] for value in support_flags),
            "support_title_prefix_overlap": any(
                value["fit_text_first_line_title_prefix"] for value in support_flags),
            "support_near_duplicate": any(
                value["near_duplicate"] for value in support_flags),
        })
    overlap["task_counts"].update({
        "any_support_fit_overlap": sum(
            row["any_support_fit_overlap"] for row in overlap["task_flags"].values()),
        "support_exact_text_overlap": sum(
            row["support_exact_text_overlap"] for row in overlap["task_flags"].values()),
        "support_title_prefix_overlap": sum(
            row["support_title_prefix_overlap"] for row in overlap["task_flags"].values()),
        "support_near_duplicate": sum(
            row["support_near_duplicate"] for row in overlap["task_flags"].values()),
    })


@torch.inference_mode()
def _rank_candidates(
    query_vectors: torch.Tensor,
    document_vectors: torch.Tensor,
    candidate_positions: np.ndarray,
    *,
    device: torch.device,
    batch_size: int = 128,
) -> np.ndarray:
    query_vectors = query_vectors.to(device=device, dtype=torch.float32)
    document_vectors = document_vectors.to(device=device, dtype=torch.float32)
    candidate_tensor = torch.as_tensor(candidate_positions, dtype=torch.long, device=device)
    valid = candidate_tensor >= 0
    candidate_tensor = candidate_tensor.clamp_min(0)
    rankings = []
    for start in range(0, query_vectors.shape[0], batch_size):
        stop = min(start + batch_size, query_vectors.shape[0])
        ids = candidate_tensor[start:stop]
        candidate_docs = document_vectors[ids]
        scores = (candidate_docs * query_vectors[start:stop, None, :]).sum(dim=-1)
        scores.masked_fill_(~valid[start:stop], -torch.inf)
        order = torch.argsort(scores, dim=1, descending=True, stable=True)
        rankings.append(order.cpu().numpy().astype(np.int32, copy=False))
    return np.concatenate(rankings, axis=0)


@torch.inference_mode()
def rank_all_arms(
    map_model: LowRankCorpusMap,
    document_vectors: np.ndarray,
    query_vectors_by_id: dict[str, np.ndarray],
    task_ids: tuple[str, ...],
    candidate_positions: np.ndarray,
    *,
    device_name: str = "cuda",
    random_seeds: tuple[int, ...] = tuple(range(100)),
) -> tuple[dict[str, np.ndarray], list[dict]]:
    device = torch.device(device_name)
    doc = torch.as_tensor(document_vectors, dtype=torch.float32, device=device)
    query = torch.as_tensor(
        np.stack([query_vectors_by_id[task_id] for task_id in task_ids]),
        dtype=torch.float32,
        device=device,
    )
    dense_rank = _rank_candidates(query, doc, candidate_positions, device=device)
    mean = map_model.mean.to(device)
    components = map_model.components.to(device)
    pca_query = (query - mean) @ components.T
    pca_doc = ((doc - mean) @ components.T).to(torch.float16).to(torch.float32)
    pca_rank = _rank_candidates(pca_query, pca_doc, candidate_positions, device=device)
    rankings = {"dense_qwen": dense_rank, "frozen_pca_rank128": pca_rank}

    random_receipts = []
    for seed in random_seeds:
        generator = torch.Generator(device=device).manual_seed(seed)
        random_matrix = torch.randn(
            (map_model.input_width, map_model.rank),
            generator=generator,
            device=device,
            dtype=torch.float32,
        )
        random_components = torch.linalg.qr(random_matrix, mode="reduced").Q.T.contiguous()
        random_query = (query - mean) @ random_components.T
        random_doc = ((doc - mean) @ random_components.T).to(torch.float16).to(torch.float32)
        random_rank = _rank_candidates(
            random_query, random_doc, candidate_positions, device=device
        )
        random_receipts.append({
            "seed": seed,
            "components_sha256": _sha256_bytes(
                random_components.detach().to("cpu").contiguous().numpy().tobytes()
            ),
            "ranking": random_rank,
        })
        del random_matrix, random_components, random_query, random_doc, random_rank
    return rankings, random_receipts


def _task_overlap_groups(overlap: dict, task_ids: tuple[str, ...]) -> dict[str, np.ndarray]:
    task_flags = overlap["task_flags"]
    candidate_overlap = np.asarray([
        task_flags[task_id]["any_candidate_fit_overlap"] for task_id in task_ids
    ], dtype=np.bool_)
    support_overlap = np.asarray([
        task_flags[task_id]["any_support_fit_overlap"] for task_id in task_ids
    ], dtype=np.bool_)
    return {
        "all": np.ones(len(task_ids), dtype=np.bool_),
        "source_disjoint": ~candidate_overlap,
        "support_disjoint": ~support_overlap,
        "candidate_overlap": candidate_overlap,
        "support_overlap": support_overlap,
    }


def _per_task_arrays(
    rankings: np.ndarray,
    support_mask: np.ndarray,
    valid_mask: np.ndarray,
    dense_rankings: np.ndarray,
) -> dict[int, dict[str, np.ndarray]]:
    row_ids = np.arange(rankings.shape[0])[:, None]
    result = {}
    for k in K_VALUES:
        top = rankings[:, :k]
        top_valid = valid_mask[row_ids, top]
        hits = (support_mask[row_ids, top] & top_valid).sum(axis=1)
        support_total = support_mask.sum(axis=1).clip(min=1)
        dense_top = dense_rankings[:, :k]
        dense_valid = valid_mask[row_ids, dense_top]
        dense_hits = (support_mask[row_ids, dense_top] & dense_valid).sum(axis=1)
        # Compare the selected source IDs by their stable paragraph position.
        selected = np.zeros_like(valid_mask, dtype=np.bool_)
        selected[row_ids, top] = top_valid
        dense_selected = np.zeros_like(valid_mask, dtype=np.bool_)
        dense_selected[row_ids, dense_top] = dense_valid
        retained = (selected & dense_selected).sum(axis=1)
        dense_k = np.minimum(valid_mask.sum(axis=1), k).clip(min=1)
        result[k] = {
            "support_recall": hits / support_total,
            "complete_support": hits == support_mask.sum(axis=1),
            "support_hits": hits.astype(np.int32),
            "support_total": support_mask.sum(axis=1).astype(np.int32),
            "dense_topk_retained": retained.astype(np.int32),
            "dense_topk_total": dense_k.astype(np.int32),
            "dense_support_recall": dense_hits / support_total,
            "dense_complete_support": dense_hits == support_mask.sum(axis=1),
            "dense_topk_retention": retained / dense_k,
        }
    return result


def _summarize_rows(per_task: dict, indexes: np.ndarray) -> dict:
    selected = np.asarray(indexes, dtype=np.int64)
    result = {}
    for k, metrics in per_task.items():
        if not len(selected):
            result[str(k)] = {"task_count": 0}
            continue
        supports = metrics["support_total"][selected].sum()
        hits = metrics["support_hits"][selected].sum()
        result[str(k)] = {
            "task_count": len(selected),
            "support_rows": int(supports),
            "support_recall_micro": float(hits / max(supports, 1)),
            "support_recall_query_macro": float(metrics["support_recall"][selected].mean()),
            "complete_support_rate": float(metrics["complete_support"][selected].mean()),
            "dense_topk_retention_micro": float(
                metrics["dense_topk_retained"][selected].sum()
                / max(metrics["dense_topk_total"][selected].sum(), 1)
            ),
            "pca_minus_dense_query_macro_recall": float(
                (metrics["support_recall"][selected]
                 - metrics["dense_support_recall"][selected]).mean()
            ),
            "pca_minus_dense_complete_rate": float(
                (metrics["complete_support"][selected].astype(float)
                 - metrics["dense_complete_support"][selected].astype(float)).mean()
            ),
            "paired_recall_wins_ties_losses": {
                "wins": int(np.sum(metrics["support_recall"][selected]
                                   > metrics["dense_support_recall"][selected])),
                "ties": int(np.sum(metrics["support_recall"][selected]
                                   == metrics["dense_support_recall"][selected])),
                "losses": int(np.sum(metrics["support_recall"][selected]
                                     < metrics["dense_support_recall"][selected])),
            },
        }
    return result


def _support_cluster_ids(source_rows: list[dict], task_ids: tuple[str, ...],
                         selected: np.ndarray, supports: dict[str, set[int]]) -> list[list[int]]:
    parent = {int(index): int(index) for index in selected}

    def find(value: int) -> int:
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = parent[value]
        return value

    def union(left: int, right: int) -> None:
        a, b = find(left), find(right)
        if a != b:
            parent[b] = a

    titles_by_task = []
    first_for_title: dict[str, int] = {}
    task_index = {task_id: index for index, task_id in enumerate(task_ids)}
    row_by_id = {row["id"]: row for row in source_rows}
    for task_id in task_ids:
        index = task_index[task_id]
        if index not in parent:
            continue
        titles = {
            _normalized(paragraph["title"])
            for paragraph in row_by_id[task_id]["paragraphs"]
            if paragraph["idx"] in supports[task_id]
        }
        titles_by_task.append((index, titles))
        for title in titles:
            if title in first_for_title:
                union(index, first_for_title[title])
            else:
                first_for_title[title] = index
    clusters: dict[int, list[int]] = defaultdict(list)
    for index, _ in titles_by_task:
        clusters[find(index)].append(index)
    return list(clusters.values())


def _cluster_bootstrap_delta(
    delta: np.ndarray,
    clusters: list[list[int]],
    *,
    iterations: int = 10000,
    seed: int = 1729,
) -> dict:
    if len(clusters) < 2:
        return {"available": False, "cluster_count": len(clusters),
                "reason": "fewer than two independent support-title clusters"}
    sizes = np.asarray([len(cluster) for cluster in clusters], dtype=np.float64)
    sums = np.asarray([delta[cluster].sum() for cluster in clusters], dtype=np.float64)
    included = np.asarray(
        sorted(index for cluster in clusters for index in cluster), dtype=np.int64
    )
    rng = np.random.default_rng(seed)
    means = np.empty(iterations, dtype=np.float64)
    done = 0
    batch = 256
    while done < iterations:
        count = min(batch, iterations - done)
        draw = rng.integers(0, len(clusters), size=(count, len(clusters)))
        denominator = sizes[draw].sum(axis=1)
        means[done:done + count] = sums[draw].sum(axis=1) / denominator
        done += count
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {
        "available": True,
        "cluster_count": len(clusters),
        "largest_cluster_tasks": max(len(cluster) for cluster in clusters),
        "iterations": iterations,
        "seed": seed,
        "query_macro_delta": float(delta[included].mean()),
        "ci95": [float(lo), float(hi)],
        "unit": "support-title connected component",
        "limitation": "Conditional paired cluster bootstrap; clusters are defined by shared gold-support page titles.",
    }


def _random_summaries(
    random_receipts: list[dict],
    support_mask: np.ndarray,
    valid_mask: np.ndarray,
    dense_rankings: np.ndarray,
    groups: dict[str, np.ndarray],
    pca_summaries: dict[str, dict[str, dict]],
) -> dict:
    collected: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for receipt in random_receipts:
        per_task = _per_task_arrays(
            receipt["ranking"], support_mask, valid_mask, dense_rankings
        )
        for group, group_mask in groups.items():
            indexes = np.flatnonzero(group_mask)
            for k, metrics in per_task.items():
                if not len(indexes):
                    continue
                support_total = metrics["support_total"][indexes].sum()
                support_hits = metrics["support_hits"][indexes].sum()
                prefix = f"{group}.k{k}"
                collected[prefix]["support_recall_micro"].append(
                    float(support_hits / max(support_total, 1))
                )
                collected[prefix]["support_recall_query_macro"].append(
                    float(metrics["support_recall"][indexes].mean())
                )
                collected[prefix]["complete_support_rate"].append(
                    float(metrics["complete_support"][indexes].mean())
                )
                collected[prefix]["dense_topk_retention_micro"].append(
                    float(metrics["dense_topk_retained"][indexes].sum()
                          / max(metrics["dense_topk_total"][indexes].sum(), 1))
                )
    return {
        key: {
            metric: {
                "map_count": len(values),
                "mean": float(statistics.mean(values)),
                "sd": float(statistics.stdev(values)) if len(values) > 1 else 0.0,
                "quantiles_2_5_50_97_5": [
                    float(x) for x in np.quantile(values, [0.025, 0.5, 0.975])
                ],
                "maps_at_or_above_frozen_pca": int(sum(
                    value >= pca_summaries[key.split(".k")[0]][
                        key.split(".k")[1]
                    ][metric]
                    for value in values
                )),
            }
            for metric, values in metrics.items()
        }
        for key, metrics in collected.items()
    }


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
    limit: int | None = None,
    random_map_count: int = 100,
) -> dict:
    if random_map_count < 1:
        raise ValueError("at least one random map control is required")
    total_start = time.perf_counter()
    inputs = prepare_inputs(dataset_path, start_index=start_index, limit=limit)
    map_manifest, fit_corpora = load_pinned_fit_corpora(map_path)
    map_model = LowRankCorpusMap.load(map_path, device="cpu")
    if map_model.input_width != 1024 or map_model.rank != 128:
        raise ValueError("this transfer assay is registered for the frozen rank-128 Qwen map")
    overlap = audit_fit_overlap(inputs, fit_corpora)

    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite existing result: {output_path}")
    device = torch.device(device_name)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was selected but is unavailable")
        torch.cuda.reset_peak_memory_stats()
    embedder = Qwen3TextEmbedder(
        embedder_path,
        device=device_name,
        batch_size=batch_size,
        max_length=384,
        local_files_only=True,
    )
    live_manifest = build_embedding_execution_manifest(
        inputs.dataset,
        model_path=Path(embedder.model_path),
        tokenizer=embedder.tokenizer,
        device=embedder.device,
        batch_size=embedder.batch_size,
        max_length=384,
        shard_size=shard_size,
    )
    validate_embedding_manifest_against_fit(map_manifest, live_manifest)
    embedding_start = time.perf_counter()
    embedding_receipt = embed_dataset(
        inputs.dataset,
        embedder,
        cache_dir=cache_dir,
        max_length=384,
        shard_size=shard_size,
        pause_seconds=0.0,
        execution_manifest=live_manifest,
    )
    embedding_seconds = time.perf_counter() - embedding_start
    processed_tokens = embedder.token_positions_processed
    max_temperature = embedder.maximum_temperature_c
    cooldown_seconds = embedder.cooldown_seconds
    del embedder
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Embed cache stores sorted query IDs; expose a task-ID lookup and retain
    # the evaluator-only support annotations until after rankings exist.
    query_vectors_by_id = {
        task_id: inputs.dataset.query_vectors[index]
        for index, task_id in enumerate(sorted(inputs.dataset.queries))
    }
    ranking_start = time.perf_counter()
    ranking_arms, random_receipts = rank_all_arms(
        map_model,
        inputs.dataset.document_vectors,
        query_vectors_by_id,
        inputs.task_ids,
        inputs.task_document_positions,
        device_name=device_name,
        random_seeds=tuple(range(random_map_count)),
    )
    ranking_seconds = time.perf_counter() - ranking_start

    # Gold support labels enter only after every ranking arm is frozen.
    attach_support_overlap(overlap, inputs)
    support_mask = np.zeros_like(inputs.task_valid_positions)
    for row_index, row in enumerate(inputs.source_rows):
        support = inputs.gold_supports[row["id"]]
        available = {paragraph["idx"] for paragraph in row["paragraphs"]}
        if not support <= available:
            raise ValueError(f"{row['id']}: gold support ID absent from its supplied pool")
        for position, paragraph in enumerate(row["paragraphs"]):
            support_mask[row_index, position] = paragraph["idx"] in support
        if not support or (support_mask[row_index] & ~inputs.task_valid_positions[row_index]).any():
            raise ValueError(f"{row['id']}: invalid or absent supporting paragraphs")

    groups = _task_overlap_groups(overlap, inputs.task_ids)
    groups.update({
        f"hop_{hop}": np.asarray([value == hop for value in inputs.task_hops], dtype=np.bool_)
        for hop in (2, 3, 4)
    })
    arm_summaries = {}
    per_task_by_arm = {}
    for arm, ranking in ranking_arms.items():
        per_task = _per_task_arrays(ranking, support_mask, inputs.task_valid_positions,
                                    ranking_arms["dense_qwen"])
        per_task_by_arm[arm] = per_task
        arm_summaries[arm] = {
            group: _summarize_rows(per_task, np.flatnonzero(mask))
            for group, mask in groups.items()
        }
    random_summaries = _random_summaries(
        random_receipts,
        support_mask,
        inputs.task_valid_positions,
        ranking_arms["dense_qwen"],
        groups,
        arm_summaries["frozen_pca_rank128"],
    )

    paired_bootstrap = {}
    pca_metrics = per_task_by_arm["frozen_pca_rank128"]
    dense_metrics = per_task_by_arm["dense_qwen"]
    for group in ("source_disjoint", "support_disjoint", "all"):
        selected = np.flatnonzero(groups[group])
        clusters = _support_cluster_ids(
            inputs.source_rows, inputs.task_ids, selected, inputs.gold_supports
        )
        for k in (4, 8):
            recall_delta = (
                pca_metrics[k]["support_recall"] - dense_metrics[k]["support_recall"]
            )
            complete_delta = (
                pca_metrics[k]["complete_support"].astype(np.float64)
                - dense_metrics[k]["complete_support"].astype(np.float64)
            )
            paired_bootstrap[f"{group}.k{k}"] = {
                "support_recall_query_macro": _cluster_bootstrap_delta(
                    recall_delta, clusters, seed=1729 + k
                ),
                "complete_support_rate": _cluster_bootstrap_delta(
                    complete_delta, clusters, seed=2729 + k
                ),
            }

    random_control_comparison = {}
    for group in ("all", "source_disjoint", "support_disjoint", "hop_2", "hop_3", "hop_4"):
        for k in K_VALUES:
            key = f"{group}.k{k}"
            if key not in random_summaries:
                continue
            pca = arm_summaries["frozen_pca_rank128"][group][str(k)]
            random_control_comparison[key] = {
                metric: {
                    "pca": pca[metric],
                    "random_mean": random_summaries[key][metric]["mean"],
                    "random_95_percentile_band":
                        random_summaries[key][metric]["quantiles_2_5_50_97_5"][::2],
                    "random_maps_at_or_above_pca":
                        random_summaries[key][metric]["maps_at_or_above_frozen_pca"],
                    "random_maps_tested": random_map_count,
                }
                for metric in ("support_recall_micro", "support_recall_query_macro",
                               "complete_support_rate", "dense_topk_retention_micro")
            }

    task_metrics = []
    for index, task_id in enumerate(inputs.task_ids):
        row_flags = overlap["task_flags"][task_id]
        record = {
            "task_id": task_id,
            "hop_count": inputs.task_hops[index],
            "support_count": int(support_mask[index].sum()),
            "fit_overlap": row_flags,
            "arms": {},
        }
        for arm, per_task in per_task_by_arm.items():
            record["arms"][arm] = {
                str(k): {
                    "support_recall": float(per_task[k]["support_recall"][index]),
                    "complete_support": bool(per_task[k]["complete_support"][index]),
                    "dense_topk_retention": float(per_task[k]["dense_topk_retention"][index]),
                }
                for k in K_VALUES
            }
        task_metrics.append(record)

    payload = {
        "schema": "lsr-joint-corpus-musique-transfer-v1",
        "status": "COMPLETED",
        "scope": "Exploratory no-refit candidate-pool reranking transfer diagnostic; not large-corpus discovery, end-to-end Atlas efficacy, or answer quality.",
        "data": {
            "dataset": "dgslibisey/MuSiQue/musique_ans_v1.0_dev.jsonl",
            "dataset_revision": DATASET_REVISION,
            "dataset_sha256": DATASET_SHA256,
            "dataset_rows": 2417,
            "file_order_start_index": start_index,
            "selected_task_count": len(inputs.source_rows),
            "task_ids_sha256": _sha256_bytes(
                "\n".join(inputs.task_ids).encode("utf-8")
            ),
            "unique_candidate_passages": len(inputs.document_keys),
            "candidate_passage_occurrences": int(inputs.task_valid_positions.sum()),
            "candidate_pool_size_min_mean_max": [
                int(inputs.task_valid_positions.sum(axis=1).min()),
                float(inputs.task_valid_positions.sum(axis=1).mean()),
                int(inputs.task_valid_positions.sum(axis=1).max()),
            ],
            "hop_counts": dict(Counter(inputs.task_hops)),
            "rows_before_start_index_excluded": start_index,
            "overlap_note": "Rows 0-149 are excluded because the repository's prior MuSiQue preparation defaults to the first 150 file-order rows. This is still a reused public development benchmark.",
            "pretraining_exposure": "Cannot be ruled out.",
        },
        "frozen_map": {
            "weights_sha256": map_manifest["weights_sha256"],
            "manifest_sha256": _sha256_bytes(map_path.with_suffix(".json").read_bytes()),
            "rank": map_model.rank,
            "input_width": map_model.input_width,
            "explained_variance_ratio": float(map_model.explained_variance_ratio.item()),
            "fit_corpora": map_manifest["metadata"]["fit_corpora"],
            "fit_objective": map_manifest["metadata"]["fit_objective"],
            "fit_source_revisions": {
                name: map_manifest["metadata"]["dataset_manifests"][name]["revision"]
                for name in FIT_DATASETS
            },
            "fit_was_refit": False,
            "code_storage": "frozen-map document codes cast to fp16 then promoted to fp32 for score calculation; queries remain fp32",
            "score": "raw inner product in the projected code space, matching the joint-corpus rank-sweep retrieval path",
        },
        "embedding": {
            "cache_receipt": {key: value for key, value in embedding_receipt.items()
                              if key != "execution_manifest"},
            "execution_manifest": embedding_receipt["execution_manifest"],
            "token_positions_processed": processed_tokens,
            "seconds": embedding_seconds,
            "maximum_gpu_temperature_c": max_temperature,
            "gpu_cooldown_seconds": cooldown_seconds,
        },
        "overlap_screen": {
            key: value for key, value in overlap.items()
            if key not in ("passage_flags", "task_flags")
        },
        "retrieval_protocol": {
            "candidate_universe": "each question's supplied paragraphs only; all rows are scored within their own pool",
            "arms": ["full-precision normalized Qwen dense dot product",
                     "byte-frozen rank-128 PCA map with fp16 stored passage codes",
                     "100 same-mean, same-rank random orthogonal projection controls"],
            "top_k": list(K_VALUES),
            "tie_break": "stable source-paragraph input order",
            "labels_to_ranker": False,
            "answer_generation": False,
            "primary_overlap_stratum": "source_disjoint: excludes a task if any supplied paragraph has an exact normalized fit-text match, exact fit-text first-line title proxy, or five-word-shingle Jaccard >= 0.80 against a frozen fit passage",
            "support_disjoint_stratum": "excludes tasks if any gold supporting paragraph triggers the same passage overlap screen",
            "metrics": ["support-row micro recall", "query-macro support recall",
                        "complete supporting-set rate", "dense top-k candidate retention"],
            "uncertainty": "10,000 paired support-title connected-component bootstrap replicates for PCA minus dense at k=4 and k=8; random-map distribution is a conditional projection control",
        },
        "metrics": arm_summaries,
        "paired_cluster_bootstrap": paired_bootstrap,
        "random_projection_control": {
            "seed_range_inclusive": [0, random_map_count - 1],
            "map_count": random_map_count,
            "summaries": random_summaries,
            "pca_vs_random": random_control_comparison,
            "interpretation": "The random-map exceedance count is a finite conditional subspace control, not a task-level significance test.",
            "map_component_hashes": [
                {"seed": receipt["seed"], "sha256": receipt["components_sha256"]}
                for receipt in random_receipts
            ],
        },
        "runtime": {
            "device": device_name,
            "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "peak_cuda_bytes": int(torch.cuda.max_memory_allocated(device))
                if device.type == "cuda" else 0,
            "ranking_seconds": ranking_seconds,
            "total_seconds": time.perf_counter() - total_start,
        },
        "task_metrics": task_metrics,
        "implementation_sha256": _sha256_bytes(Path(__file__).read_bytes()),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_suffix(output_path.suffix + ".pending")
    temp_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n",
                         encoding="utf-8")
    temp_path.replace(output_path)
    return payload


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
    parser.add_argument("--limit", type=int)
    parser.add_argument("--random-maps", type=int, default=100)
    args = parser.parse_args()
    payload = run(
        dataset_path=args.dataset,
        map_path=args.map,
        embedder_path=args.embedder,
        cache_dir=args.cache_dir,
        output_path=args.output,
        device_name=args.device,
        batch_size=args.batch_size,
        shard_size=args.shard_size,
        start_index=args.start_index,
        limit=args.limit,
        random_map_count=args.random_maps,
    )
    print(json.dumps({
        "selected_tasks": payload["data"]["selected_task_count"],
        "unique_candidate_passages": payload["data"]["unique_candidate_passages"],
        "overlap_counts": payload["overlap_screen"]["task_counts"],
        "metrics": payload["metrics"],
        "runtime": payload["runtime"],
        "output": str(args.output),
    }, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
