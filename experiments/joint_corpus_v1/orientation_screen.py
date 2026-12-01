"""Deterministic, budget-matched diagnostic of Atlas orientation before flat search.

This is an evidence-acquisition screen, not an answer-quality evaluation. Qrels
are read only in the final scoring section and are never passed to routing,
query expansion, ranking, or evidence selection.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from typing import Mapping

import numpy as np
import torch

from experiments.joint_corpus_v1.atlas import CorpusAtlas
from experiments.joint_corpus_v1.embedder import (
    Qwen3TextEmbedder,
    fingerprint_tokenizer,
)
from experiments.joint_corpus_v1.harness_loop import PinnedCorpusSources
from experiments.joint_corpus_v1.train_eval import (
    DEFAULT_EMBEDDER_PATH,
    CorpusDataset,
    _embedding_cache_key_v1,
    _embedding_cache_key_v2,
    _embedding_manifest_json,
    embedding_runtime_fields,
    _load_mteb,
    _load_nano_hotpot,
    _sha256_file,
)


DATASET_ORDER = ("scifact", "nfcorpus", "nano_hotpotqa", "arguana")
QUERY_VIEWS = (
    ("original", "{question}"),
    ("evidence", "Find direct evidence, mechanisms, and reported outcomes relevant to: {question}"),
    ("limits", "Find limitations, counterevidence, exceptions, and alternative explanations for: {question}"),
)
MAX_TOOL_CALLS = 12
MAX_EVIDENCE_TOKENS = 2048
MAX_SOURCE_BYTES = 32 * 1024 * 1024
SEARCH_CANDIDATE_COUNT = 100
SEARCH_OUTPUT_COUNT = 12
MAP_AREAS = 3
MAP_EXAMPLES_PER_AREA = 1
FOLLOWUP_TERMS = 4
RRF_K = 60
BOOTSTRAP_REPS = 4000
BOOTSTRAP_SEED = 20261201
MAX_QUERY_LENGTH = 384
EMBED_BATCH = 16
EMBED_CACHE_CHUNK = 512
STOP_WORDS = frozenset({
    "a", "about", "above", "after", "again", "against", "all", "also", "am",
    "an", "and", "any", "are", "as", "at", "be", "because", "been", "before",
    "being", "below", "between", "both", "but", "by", "can", "could", "did",
    "do", "does", "doing", "down", "during", "each", "few", "for", "from",
    "further", "had", "has", "have", "having", "he", "her", "here", "hers",
    "herself", "him", "himself", "his", "how", "i", "if", "in", "into", "is",
    "it", "its", "itself", "just", "me", "more", "most", "my", "myself", "no",
    "nor", "not", "of", "off", "on", "once", "only", "or", "other", "our",
    "ours", "ourselves", "out", "over", "own", "same", "she", "should", "so",
    "some", "such", "than", "that", "the", "their", "theirs", "them", "themselves",
    "then", "there", "these", "they", "this", "those", "through", "to", "too",
    "under", "until", "up", "very", "was", "we", "were", "what", "when", "where",
    "which", "while", "who", "whom", "why", "will", "with", "would", "you", "your",
    "yours", "yourself", "yourselves",
})
TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_-]{1,}")

PROTOCOL = {
    "schema": "lsr-joint-corpus-orientation-screen-v1",
    "arms": ["search_only", "atlas_then_search"],
    "initial_views": QUERY_VIEWS,
    "initial_call_allocation": "three task-only views: flat search in search_only; map-only Atlas in atlas_then_search",
    "seed_read_allocation": "one exact source read per initial view",
    "followup_call_allocation": "three ordinary flat searches, each conditioned on the exact seed read for that view",
    "query_expansion": "same deterministic top-IDF unigrams from opened text in both arms; no qrels",
    "flat_search": "Qwen dense + plain BM25, reciprocal-rank fusion with k=60 over the joined corpus",
    "tool_call_cap": MAX_TOOL_CALLS,
    "delivered_evidence_token_cap": MAX_EVIDENCE_TOKENS,
    "verified_source_byte_cap": MAX_SOURCE_BYTES,
    "candidate_pool_per_search": SEARCH_CANDIDATE_COUNT,
    "search_result_handles_returned": SEARCH_OUTPUT_COUNT,
    "atlas_map_areas": MAP_AREAS,
    "atlas_examples_per_area": MAP_EXAMPLES_PER_AREA,
    "followup_terms": FOLLOWUP_TERMS,
    "answer_model_calls": 0,
    "training": False,
    "qrel_use": (
        "the controller sees query text and frozen pins only; relevance labels are joined after "
        "routing, query expansion, search, and exact reads are frozen"
    ),
    "primary_metric": "paired per-task qrel support-row recall in the exact delivered-text set",
    "interpretation_limit": "retrieval diagnostic only; not a final-answer or coverage result",
    "test_family_note": "these held-out qrels were already used in prior aggregate retrieval reporting",
    "task_selection": "all pinned test-split query IDs in fixed collection/query-ID order; optional task limit is smoke-only",
    "budget_scope": (
        "both arms have the same 12-tool-call ceiling, 2048 exact-delivery evidence-token cap, "
        "and 32 MiB verified-source-byte cap; tool-payload tokens are measured but not hard-capped"
    ),
}


def canonical_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def tokenize(text: str) -> list[str]:
    return [term for term in TOKEN_RE.findall(text.casefold()) if term not in STOP_WORDS]


class BM25Index:
    """Plain BM25 over every pinned source, with sparse per-term postings."""

    def __init__(self, texts: list[str]):
        self.count = len(texts)
        self.lengths = np.zeros(self.count, dtype=np.float32)
        rows: dict[str, list[int]] = defaultdict(list)
        frequencies: dict[str, list[int]] = defaultdict(list)
        for row, text in enumerate(texts):
            bag = Counter(tokenize(text))
            self.lengths[row] = sum(bag.values())
            for term, frequency in bag.items():
                rows[term].append(row)
                frequencies[term].append(frequency)
        self.average_length = max(float(self.lengths.mean()), 1.0)
        self.postings: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
        for term, doc_rows in rows.items():
            df = len(doc_rows)
            inverse_frequency = math.log1p((self.count - df + 0.5) / (df + 0.5))
            self.postings[term] = (
                np.asarray(doc_rows, dtype=np.int32),
                np.asarray(frequencies[term], dtype=np.float32),
                inverse_frequency,
            )

    def score(self, query: str) -> np.ndarray:
        scores = np.zeros(self.count, dtype=np.float32)
        for term in set(tokenize(query)):
            posting = self.postings.get(term)
            if posting is None:
                continue
            rows, frequency, inverse_frequency = posting
            normalization = 1.2 * (0.25 + 0.75 * self.lengths[rows] / self.average_length)
            scores[rows] += inverse_frequency * (2.2 * frequency / (frequency + normalization))
        return scores

    def top(self, query: str, count: int) -> list[int]:
        scores = self.score(query)
        positive = np.flatnonzero(scores > 0)
        if positive.size == 0:
            return []
        keep = min(count, int(positive.size))
        if keep < positive.size:
            pool = positive[np.argpartition(scores[positive], -keep)[-keep:]]
        else:
            pool = positive
        order = np.lexsort((pool, -scores[pool]))
        return pool[order].astype(np.int64, copy=False).tolist()

    def expansion_terms(self, evidence: str, query: str, count: int = FOLLOWUP_TERMS) -> list[str]:
        counts = Counter(tokenize(evidence))
        excluded = set(tokenize(query))
        ranked = []
        for term, frequency in counts.items():
            if term in excluded:
                continue
            posting = self.postings.get(term)
            if posting is None:
                continue
            rows, _, inverse_frequency = posting
            if len(rows) > self.count * 0.6:
                continue
            ranked.append((frequency * inverse_frequency, inverse_frequency, term))
        ranked.sort(key=lambda item: (-item[0], -item[1], item[2]))
        return [term for _, _, term in ranked[:count]]


@dataclass(frozen=True)
class Task:
    collection: str
    query_id: str
    question: str
    views: tuple[str, ...]


def _load_pinned_datasets(
    atlas: CorpusAtlas,
    cache_dir: Path,
    model_path: Path,
    *,
    legacy_v1_cache: bool = False,
) -> dict[str, CorpusDataset]:
    manifests = atlas.metadata.get("dataset_manifests")
    if not isinstance(manifests, dict) or set(manifests) != set(DATASET_ORDER):
        raise ValueError("the frozen atlas must contain the four expected collection manifests")
    datasets = {}
    for name in DATASET_ORDER:
        manifest = manifests[name]
        revision = str(manifest.get("revision", ""))
        file_paths = {str(key).replace("\\", "/") for key in manifest["files_sha256"]}
        if name == "nano_hotpotqa":
            data = _load_nano_hotpot(revision=revision)
        else:
            train_split = "train" if "qrels/train.jsonl" in file_paths else "test"
            test_split = "test" if "qrels/test.jsonl" in file_paths else train_split
            data = _load_mteb(name, train_split, test_split, revision=revision)
        expected_files = {str(key).replace("\\", "/"): value
                          for key, value in manifest["files_sha256"].items()}
        actual_files = {str(key).replace("\\", "/"): value
                        for key, value in data.source_files.items()}
        if data.revision != revision or actual_files != expected_files:
            raise ValueError(f"loaded {name} data do not match the atlas's frozen files and revision")
        cache_records = atlas.metadata.get("dataset_embedding_caches")
        if isinstance(cache_records, Mapping):
            cache_record = cache_records.get(name)
            if not isinstance(cache_record, Mapping) or cache_record.get("cache_format") != "v2":
                raise ValueError(f"the Atlas v2 cache receipt is missing for {name}")
            execution_manifest = cache_record.get("execution_manifest")
            if not isinstance(execution_manifest, Mapping):
                raise ValueError(f"the Atlas v2 execution manifest is missing for {name}")
            cache_key = _embedding_cache_key_v2(data, dict(execution_manifest))
            if cache_record.get("cache_key") != cache_key:
                raise ValueError(f"the Atlas v2 cache key does not match its manifest for {name}")
            cache_path = cache_dir / f"{name}-v2-{cache_key}.npz"
            if cache_record.get("cache_file") not in (None, cache_path.name):
                raise ValueError(f"the Atlas cache filename differs for {name}")
            if not cache_path.is_file():
                raise FileNotFoundError(f"pinned v2 document-embedding cache is missing: {cache_path}")
            if _sha256_file(cache_path) != cache_record.get("cache_sha256"):
                raise ValueError(f"pinned v2 document-embedding cache hash differs for {name}")
        else:
            if not legacy_v1_cache:
                raise ValueError(
                    "this Atlas generation predates v2 cache manifests; pass --legacy-v1-cache "
                    "to read its explicitly pinned legacy cache"
                )
            cache_key = _embedding_cache_key_v1(data, model_path, MAX_QUERY_LENGTH)
            cache_path = cache_dir / f"{name}-{cache_key}.npz"
        if not cache_path.is_file():
            raise FileNotFoundError(f"pinned document-embedding cache is missing: {cache_path}")
        with np.load(cache_path, allow_pickle=False) as cache:
            if isinstance(cache_records, Mapping):
                if (str(cache["cache_key"].item()) != cache_key
                        or str(cache["execution_manifest_json"].item())
                        != _embedding_manifest_json(dict(execution_manifest))):
                    raise ValueError(f"pinned v2 cache contents differ from the Atlas manifest for {name}")
            if not np.array_equal(cache["document_ids"], np.asarray(data.document_ids, dtype=np.str_)):
                raise ValueError(f"cached document order differs from pinned {name} corpus")
            vectors = cache["document_vectors"]
            if (vectors.ndim != 2 or vectors.shape[0] != len(data.chunks)
                    or vectors.shape[1] != atlas.model.input_width
                    or vectors.dtype != np.float32 or not np.isfinite(vectors).all()):
                raise ValueError(f"cached document vectors are invalid for {name}")
            data.document_vectors = vectors
        datasets[name] = data
        print(f"Loaded {name}: {len(data.chunks)} pinned sources", flush=True)
    return datasets


def _build_source_tables(atlas: CorpusAtlas, datasets: dict[str, CorpusDataset]):
    ordered_records = list(atlas.records)
    locator_index = {
        (str(row.get("collection", "")), str(row.get("chunk_id", ""))): index
        for index, row in enumerate(ordered_records)
    }
    if len(locator_index) != len(ordered_records):
        raise ValueError("atlas source locator keys are not unique")
    doc_vectors = np.empty(
        (len(ordered_records), atlas.model.input_width), dtype=np.float32,
    )
    for name in DATASET_ORDER:
        data = datasets[name]
        assert data.document_vectors is not None
        for local_index, chunk in enumerate(data.chunks):
            key = (name, f"{name}:{chunk.chunk_id}")
            global_index = locator_index.get(key)
            if global_index is None:
                raise ValueError(f"atlas is missing the frozen corpus row {key[1]}")
            doc_vectors[global_index] = data.document_vectors[local_index]
    return ordered_records, locator_index, doc_vectors


def _make_tasks(datasets: dict[str, CorpusDataset]) -> list[Task]:
    tasks = []
    for name in DATASET_ORDER:
        data = datasets[name]
        for query_id in data.query_ids("test"):
            question = data.queries[query_id]
            views = tuple(template.format(question=question) for _, template in QUERY_VIEWS)
            if any(not value.strip() for value in views):
                raise ValueError(f"frozen query view is invalid for {name}/{query_id}")
            tasks.append(Task(name, query_id, question, views))
    return tasks


def _encode_cached(
    texts: list[str],
    embedder: Qwen3TextEmbedder,
    cache_root: Path,
    label: str,
    model_fingerprint: str,
) -> np.ndarray:
    encoder_key = {
        "model_path": Path(embedder.model_path).name,
        "model_fingerprint": model_fingerprint,
        "max_length": embedder.max_length,
        "tokenizer_fingerprint": fingerprint_tokenizer(embedder.tokenizer),
        "query_instruction": embedder.query_text("{text}"),
        "texts_sha256": hashlib.sha256(canonical_json(texts).encode("utf-8")).hexdigest(),
        "chunk_size": EMBED_CACHE_CHUNK,
        "internal_batch_size": embedder.batch_size,
        "device": str(embedder.device),
        "model_dtype": "bfloat16" if embedder.device.type == "cuda" else "float32",
        "output_dtype": "float32",
        "attention_implementation": "sdpa",
        "torch": str(torch.__version__),
        "torch_cuda": torch.version.cuda,
        "allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "encoder_code_sha256": hashlib.sha256(
            Path(__file__).with_name("embedder.py").read_bytes()
        ).hexdigest(),
        "cache_identity_code_sha256": hashlib.sha256(
            Path(__file__).with_name("train_eval.py").read_bytes()
        ).hexdigest(),
        "query_cache_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "runtime": embedding_runtime_fields(embedder.device),
    }
    key = hashlib.sha256(canonical_json(encoder_key).encode("utf-8")).hexdigest()
    cache_path = cache_root / f"{label}-{key}.npy"
    metadata_path = cache_path.with_suffix(".json")
    if cache_path.is_file():
        try:
            result = np.load(cache_path, allow_pickle=False)
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if (result.shape == (len(texts), embedder.width)
                    and result.dtype == np.float32 and np.isfinite(result).all()
                    and metadata.get("cache_key") == key
                    and metadata.get("encoder_key") == encoder_key
                    and metadata.get("shape") == list(result.shape)
                    and metadata.get("dtype") == str(result.dtype)
                    and metadata.get("cache_sha256") == _sha256_file(cache_path)):
                print(f"Reused {label} query vectors: {len(texts)}", flush=True)
                return result
        except (OSError, ValueError, KeyError, json.JSONDecodeError):
            pass
        cache_path.unlink(missing_ok=True)
        metadata_path.unlink(missing_ok=True)

    chunk_dir = cache_root / f"{label}-{key}.chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    parts = []
    for chunk_index, begin in enumerate(range(0, len(texts), EMBED_CACHE_CHUNK)):
        end = min(begin + EMBED_CACHE_CHUNK, len(texts))
        chunk_path = chunk_dir / f"block-{chunk_index:05d}.npy"
        part = None
        if chunk_path.is_file():
            try:
                cached_part = np.load(chunk_path, allow_pickle=False)
                if (cached_part.shape == (end - begin, embedder.width)
                        and cached_part.dtype == np.float32
                        and np.isfinite(cached_part).all()):
                    part = cached_part
                else:
                    chunk_path.unlink()
            except (OSError, ValueError):
                chunk_path.unlink(missing_ok=True)
        if part is None:
            part = embedder.encode(texts[begin:end], query=True)
            if (part.shape != (end - begin, embedder.width)
                    or not np.isfinite(part).all()):
                raise ValueError(f"{label} query encoder returned a malformed vector block")
            part = part.astype(np.float32, copy=False)
            pending = chunk_path.with_suffix(".pending")
            with pending.open("wb") as stream:
                np.save(stream, part, allow_pickle=False)
            os.replace(pending, chunk_path)
        parts.append(part)
        print(f"Prepared {label}: {end}/{len(texts)}", flush=True)
    result = np.concatenate(parts, axis=0).astype(np.float32, copy=False)
    if not np.isfinite(result).all():
        raise ValueError(f"{label} query cache contains non-finite vectors")
    pending = cache_path.with_suffix(".pending")
    with pending.open("wb") as stream:
        np.save(stream, result, allow_pickle=False)
    os.replace(pending, cache_path)
    metadata_pending = metadata_path.with_suffix(".pending")
    metadata_pending.write_text(canonical_json({
        "cache_key": key,
        "encoder_key": encoder_key,
        "shape": list(result.shape),
        "dtype": str(result.dtype),
        "cache_sha256": _sha256_file(cache_path),
    }) + "\n", encoding="utf-8")
    os.replace(metadata_pending, metadata_path)
    return result


def _model_snapshot_fingerprint(model_path: Path) -> tuple[str, dict[str, str]]:
    file_hashes = {}
    for path in sorted(item for item in model_path.rglob("*") if item.is_file()):
        relative = path.relative_to(model_path).as_posix()
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(block)
        file_hashes[relative] = digest.hexdigest()
    if not file_hashes:
        raise ValueError("the local query-encoder snapshot contains no files")
    fingerprint = hashlib.sha256(canonical_json(file_hashes).encode("utf-8")).hexdigest()
    return fingerprint, file_hashes


def _implementation_hashes() -> dict[str, str]:
    root = Path(__file__).resolve().parents[2]
    relative_files = (
        "experiments/joint_corpus_v1/orientation_screen.py",
        "experiments/joint_corpus_v1/harness_loop.py",
        "experiments/joint_corpus_v1/atlas.py",
        "experiments/joint_corpus_v1/embedder.py",
        "experiments/joint_corpus_v1/train_eval.py",
        "experiments/joint_corpus_v1/joint_corpus.py",
    )
    return {
        relative: hashlib.sha256((root / relative).read_bytes()).hexdigest()
        for relative in relative_files
    }


def _validate_embedding_space(
    atlas_metadata: Mapping[str, object],
    *,
    snapshot: str,
    model_config_sha256: str,
    tokenizer_fingerprint: str,
    query_instruction: str,
    max_length: int,
    width: int,
) -> dict:
    stored = atlas_metadata.get("embedding_space")
    if not isinstance(stored, Mapping):
        raise ValueError("the pinned atlas has no embedding-space manifest")
    actual = {
        "model": "Qwen/Qwen3-Embedding-0.6B",
        "snapshot": snapshot,
        "model_config_sha256": model_config_sha256,
        "tokenizer_fingerprint": tokenizer_fingerprint,
        "query_instruction": query_instruction,
        "max_length": max_length,
        "width": width,
    }
    mismatches = {
        key: {"atlas": stored.get(key), "runtime": value}
        for key, value in actual.items()
        if stored.get(key) != value
    }
    if mismatches:
        raise ValueError(f"live query encoder differs from the pinned atlas embedding space: {mismatches}")
    return {"status": "matched", "checked_fields": actual}


def _spotcheck_document_vectors(
    datasets: Mapping[str, CorpusDataset],
    embedder: Qwen3TextEmbedder,
) -> dict:
    texts = []
    cached_rows = []
    for name in DATASET_ORDER:
        data = datasets[name]
        if data.document_vectors is None or len(data.chunks) != len(data.document_vectors):
            raise ValueError(f"{name} document cache is missing or has the wrong row count")
        indices = sorted({0, len(data.chunks) // 2, len(data.chunks) - 1})
        for index in indices:
            texts.append(data.chunks[index].text)
            cached_rows.append(data.document_vectors[index])
    expected = np.asarray(cached_rows, dtype=np.float32)
    actual = embedder.encode(texts, query=False)
    if actual.shape != expected.shape or not np.isfinite(actual).all():
        raise ValueError("document-cache spot check produced invalid embeddings")
    cosine = np.sum(actual * expected, axis=1)
    max_absolute_error = float(np.max(np.abs(actual - expected)))
    minimum_cosine = float(np.min(cosine))
    if minimum_cosine < 0.999:
        raise ValueError(
            "current encoder does not reproduce the pinned document-vector cache sample: "
            f"minimum cosine {minimum_cosine:.8f}"
        )
    return {
        "status": "passed",
        "sampled_rows": len(texts),
        "max_absolute_error": max_absolute_error,
        "minimum_cosine": minimum_cosine,
        "selection": "first, middle, and last cached source in each pinned dataset",
    }


def _document_vector_cache_receipt(
    datasets: Mapping[str, CorpusDataset],
    cache_dir: Path,
    model_path: Path,
    *,
    cache_records: Mapping[str, object] | None = None,
    legacy_v1_cache: bool = False,
) -> dict:
    caches = {}
    for name in DATASET_ORDER:
        data = datasets[name]
        if isinstance(cache_records, Mapping):
            cache_record = cache_records.get(name)
            if not isinstance(cache_record, Mapping) or cache_record.get("cache_format") != "v2":
                raise ValueError(f"the Atlas v2 cache receipt is missing for {name}")
            execution_manifest = cache_record.get("execution_manifest")
            if not isinstance(execution_manifest, Mapping):
                raise ValueError(f"the Atlas v2 execution manifest is missing for {name}")
            key = str(cache_record.get("cache_key", ""))
            cache_path = cache_dir / f"{name}-v2-{key}.npz"
            if not key or not cache_path.is_file():
                raise FileNotFoundError(f"pinned v2 {name} document-vector cache disappeared")
            cache_sha256 = _sha256_file(cache_path)
            if cache_sha256 != cache_record.get("cache_sha256"):
                raise ValueError(f"pinned v2 {name} cache hash differs from the Atlas manifest")
        else:
            if not legacy_v1_cache:
                raise ValueError("legacy cache receipt requires explicit legacy-v1 mode")
            key = _embedding_cache_key_v1(data, model_path, MAX_QUERY_LENGTH)
            cache_path = cache_dir / f"{name}-{key}.npz"
            if not cache_path.is_file():
                raise FileNotFoundError(f"pinned {name} document-vector cache disappeared: {cache_path}")
            cache_sha256 = _sha256_file(cache_path)
        caches[name] = {
            "dataset_revision": data.revision,
            "model_snapshot": model_path.name,
            "cache_key": key,
            "cache_sha256": cache_sha256,
            "dataset_file_count": len(data.source_files),
        }
        if isinstance(cache_records, Mapping):
            caches[name].update({
                "cache_format": "v2",
                "internal_batch_size": execution_manifest["internal_batch_size"],
                "outer_shard_size": execution_manifest["outer_shard_size"],
            })
        else:
            caches[name].update({
                "cache_format": "legacy-v1",
                "builder_batch_size": None,
            })
    return caches


def _fuse_dense_bm25(dense_rows: list[int], lexical_rows: list[int], *, keep: int) -> list[int]:
    scores: dict[int, float] = defaultdict(float)
    for rank, index in enumerate(dense_rows, start=1):
        scores[index] += 1.0 / (RRF_K + rank)
    for rank, index in enumerate(lexical_rows, start=1):
        scores[index] += 1.0 / (RRF_K + rank)
    return sorted(scores, key=lambda index: (-scores[index], index))[:keep]


def _rank_searches(
    query_vectors: np.ndarray,
    query_texts: list[str],
    doc_vectors: np.ndarray,
    bm25: BM25Index,
    *,
    device: torch.device,
    label: str,
) -> list[list[int]]:
    if len(query_vectors) != len(query_texts):
        raise ValueError("search query vectors and texts differ in length")
    docs = torch.as_tensor(doc_vectors, dtype=torch.float32, device=device)
    output = []
    with torch.inference_mode():
        for begin in range(0, len(query_texts), 64):
            end = min(begin + 64, len(query_texts))
            queries = torch.as_tensor(
                query_vectors[begin:end], dtype=torch.float32, device=device,
            )
            dense_scores = queries @ docs.T
            dense_indices = torch.topk(
                dense_scores,
                k=min(SEARCH_CANDIDATE_COUNT, docs.shape[0]),
                dim=1,
                sorted=True,
            ).indices.cpu().numpy()
            for local, global_query_index in enumerate(range(begin, end)):
                dense_order = dense_indices[local].astype(np.int64, copy=False).tolist()
                lexical_order = bm25.top(query_texts[global_query_index], SEARCH_CANDIDATE_COUNT)
                output.append(_fuse_dense_bm25(
                    dense_order, lexical_order, keep=SEARCH_CANDIDATE_COUNT,
                ))
            print(f"Ranked {label}: {end}/{len(query_texts)}", flush=True)
    return output


def _map_view(
    atlas: CorpusAtlas,
    query_text: str,
    query_slot_ids: list[int],
    query_slot_similarities: list[float],
    sources: PinnedCorpusSources,
    slot_examples: dict[int, list[dict]],
    selected_seed_sources: set[str],
    *,
    task_id: str,
    view_id: str,
    relation: str,
    parent_view_id: str | None,
    scan_round: int,
    token_count,
) -> tuple[dict, list[dict], int]:
    similarities = query_slot_similarities
    slot_ids = query_slot_ids
    weights = torch.softmax(torch.as_tensor(similarities), dim=0).tolist()
    areas = []
    opened_for_view = []
    repeated_refs = 0
    ref_index = 0
    selected_in_view: set[str] = set()
    scan_count = MAP_EXAMPLES_PER_AREA * (scan_round + 2)
    for weight, similarity, slot_id in zip(weights, similarities, slot_ids):
        slot_id = int(slot_id)
        members = torch.nonzero(atlas.assignments == slot_id, as_tuple=False).flatten().tolist()
        collection_counts: dict[str, int] = {}
        source_ids: set[str] = set()
        for member in members:
            row = atlas.records[member]
            name = str(row.get("collection", "default"))
            collection_counts[name] = collection_counts.get(name, 0) + 1
            source_ids.add(str(row.get("source_id", row.get("chunk_id", member))))

        selected = None
        for reference in slot_examples[slot_id][:scan_count]:
            key = (str(reference.get("collection", "")), str(reference.get("chunk_id", "")))
            locator = sources.locators.get(key)
            if locator is None:
                raise ValueError("Atlas representative does not resolve in the pinned source snapshot")
            source_id = str(reference.get("source_id", ""))
            if source_id in selected_seed_sources or source_id in selected_in_view:
                repeated_refs += 1
                continue
            selected = reference
            selected_in_view.add(source_id)
            break
        representatives = []
        if selected is not None:
            ref_index += 1
            source_id = str(selected["source_id"])
            item = {
                "handle": f"atlas-reference-{scan_round}-{slot_id}-{ref_index}",
                "collection": str(selected["collection"]),
                "source_id": source_id,
            }
            representatives.append(item)
            opened_for_view.append(selected)
        areas.append({
            "slot_id": slot_id,
            "query_similarity": float(similarity),
            "supporting_chunk_count": len(members),
            "supporting_source_count": len(source_ids),
            "collection_chunk_counts": dict(sorted(collection_counts.items())),
            "representative_sources": representatives,
        })

    collection_mix: dict[str, float] = defaultdict(float)
    for weight, area in zip(weights, areas):
        counts = area["collection_chunk_counts"]
        total = sum(counts.values())
        if total:
            for name, count in counts.items():
                collection_mix[name] += float(weight) * count / total
    collection_summary = ", ".join(
        f"{name} {value:.0%}"
        for name, value in sorted(collection_mix.items(), key=lambda item: (-item[1], item[0]))[:3]
    ) or "not available"
    orientation = {
        "text": (
            f"The pinned corpus map covers {atlas.metadata['source_count']} source rows across "
            f"{len(atlas.metadata['collection_counts'])} collections. This query matched "
            f"{len(areas)} unlabeled latent areas. Their uncalibrated collection mix is "
            f"{collection_summary}. Open representative-source handles to inspect exact pinned text, "
            "then use ordinary search for precise evidence. Area matches are routing hints, not proof of coverage."
        ),
        "corpus": {
            "source_count": atlas.metadata["source_count"],
            "collections": atlas.metadata["collection_counts"],
            "latent_rank": atlas.metadata["model"]["rank"],
            "slot_count": atlas.metadata["slot_count"],
        },
        "likely_collections": {},
        "area_collection_mix": dict(sorted(collection_mix.items())),
        "area_collection_mix_interpretation": (
            "Uncalibrated composition of selected latent areas, not a probability of relevance."
        ),
        "latent_areas": areas,
        "source_reference_count": sum(len(area["representative_sources"]) for area in areas),
        "repeated_source_reference_count": repeated_refs,
        "repeat_policy": "previously offered exact source spans are omitted across views",
        "status": "orientation_only_unresolved",
    }
    request = {
        "operation": "route_view",
        "view_id": view_id,
        "obligation_id": task_id,
        "unscored_need_id": None,
        "relation": relation,
        "parent_view_id": parent_view_id,
        "query": query_text,
        "candidate_count": 0,
        "route_mode": "orientation_only",
        "orientation_area_count": MAP_AREAS,
        "examples_per_area": MAP_EXAMPLES_PER_AREA,
    }
    result = {
        "status": "ROUTED_UNRESOLVED",
        "generation_id": atlas.metadata["generation_id"],
        "route_backend_fingerprint": f"atlas-generation:{atlas.metadata['generation_id']}",
        "source_snapshot_sha256": sources.snapshot_sha256,
        "view_id": view_id,
        "coverage_status": "unresolved",
        "orientation": orientation,
        "candidates": [],
    }
    map_payload_tokens = token_count(canonical_json(request)) + token_count(canonical_json(result))
    return orientation, opened_for_view, map_payload_tokens


def _deliver(
    sources: PinnedCorpusSources,
    reference: Mapping[str, object],
    *,
    evidence_tokens_used: int,
    source_bytes_used: int,
    token_count,
) -> dict:
    locator = dict(reference)
    verified = sources.verify_candidate(
        locator,
        max_source_bytes=max(0, MAX_SOURCE_BYTES - source_bytes_used),
    )
    source_bytes = int(verified.get("source_bytes_read", 0))
    result = {
        "status": verified["status"],
        "source_id": locator.get("source_id"),
        "collection": locator.get("collection"),
        "source_uri": locator.get("source_uri"),
        "revision": locator.get("revision"),
        "span_sha256": verified.get("pointer", {}).get("span_sha256"),
        "source_bytes_hashed": source_bytes,
        "verification": verified.get("verification", "NONE"),
        "coverage_status": "unresolved",
    }
    source_bytes_used += source_bytes
    delivered_text = verified.get("text")
    evidence_tokens = 0
    if isinstance(delivered_text, str):
        evidence_tokens = token_count(canonical_json({**result, "text": delivered_text}))
        if evidence_tokens_used + evidence_tokens > MAX_EVIDENCE_TOKENS:
            result["status"] = "EVIDENCE_TOKEN_BUDGET_EXHAUSTED"
            result["text"] = None
        else:
            result["text"] = delivered_text
            result["delivered_evidence_tokens"] = evidence_tokens
    result["source_bytes_used_after"] = source_bytes_used
    result["evidence_tokens_used_after"] = (
        evidence_tokens_used + evidence_tokens
        if result["status"] != "EVIDENCE_TOKEN_BUDGET_EXHAUSTED" else evidence_tokens_used
    )
    result["tool_payload_tokens"] = token_count(canonical_json({
        "operation": "read_exact", "handle": str(locator.get("chunk_id", "")),
    })) + token_count(canonical_json(result))
    return result


def _search_payload_tokens(query: str, order: list[int], records: list[dict], token_count) -> int:
    result = {
        "status": "RANKED_UNGRADED",
        "query": query,
        "candidates": [
            {
                "rank": rank,
                "chunk_id": records[index].get("chunk_id"),
                "collection": records[index].get("collection"),
                "source_id": records[index].get("source_id"),
                "source_uri": records[index].get("source_uri"),
                "revision": records[index].get("revision"),
                "start_char": records[index].get("start_char"),
                "end_char": records[index].get("end_char"),
            }
            for rank, index in enumerate(order[:SEARCH_OUTPUT_COUNT], start=1)
        ],
    }
    request = {"operation": "search", "query": query}
    return token_count(canonical_json(request)) + token_count(canonical_json(result))


def _select_search_reference(order: list[int], records: list[dict], seen_sources: set[str]) -> dict | None:
    # The simulated harness can select only from handles returned by the tool.
    for index in order[:SEARCH_OUTPUT_COUNT]:
        row = records[index]
        source_id = str(row.get("source_id", ""))
        if source_id and source_id not in seen_sources:
            return row
    return None


def _make_followup_query(view: str, evidence: dict | None, bm25: BM25Index) -> tuple[str, list[str]]:
    if evidence is None or evidence.get("status") != "VERIFIED_SOURCE_BYTES":
        return view, []
    terms = bm25.expansion_terms(str(evidence.get("text", "")), view)
    if not terms:
        return view, []
    return view + "\nKey corpus terms: " + " ".join(terms), terms


def _count_tokenizer(tokenizer):
    def count(text: str) -> int:
        return len(tokenizer(text, add_special_tokens=False)["input_ids"])
    return count


def _open_evidence(
    arm_state: dict,
    references_by_view: list[Mapping[str, object] | None],
    sources: PinnedCorpusSources,
    token_count,
    *,
    phase: str,
) -> list[dict | None]:
    output = []
    for view_index, reference in enumerate(references_by_view):
        if reference is None:
            output.append(None)
            continue
        result = _deliver(
            sources,
            reference,
            evidence_tokens_used=arm_state["evidence_tokens"],
            source_bytes_used=arm_state["source_bytes"],
            token_count=token_count,
        )
        arm_state["calls"] += 1
        arm_state["tool_payload_tokens"] += result["tool_payload_tokens"]
        arm_state["read_result_payload_tokens"] += result["tool_payload_tokens"]
        arm_state["source_bytes"] = result["source_bytes_used_after"]
        arm_state["evidence_tokens"] = result["evidence_tokens_used_after"]
        source_id = str(result.get("source_id", ""))
        if source_id:
            arm_state["seen_sources"].add(source_id)
        if result.get("status") == "VERIFIED_SOURCE_BYTES":
            arm_state["opened_source_ids"].append(source_id)
            if result.get("text") is None:
                raise AssertionError("verified evidence must include delivered text")
            arm_state["opened_text_by_source"][source_id] = str(result["text"])
        result["phase"] = phase
        result["view_index"] = view_index
        output.append(result)
    return output


def _new_arm_state(arm: str) -> dict:
    """Create fully independent mutable bookkeeping for one comparison arm."""
    return {
        "arm": arm,
        "calls": 0,
        "tool_payload_tokens": 0,
        "search_result_payload_tokens": 0,
        "map_result_payload_tokens": 0,
        "read_result_payload_tokens": 0,
        "evidence_tokens": 0,
        "source_bytes": 0,
        "seen_sources": set(),
        "reserved_sources": set(),
        "opened_source_ids": [],
        "opened_text_by_source": {},
        "seed_candidates": [],
        "seed_reads": [],
        "followup_terms": [],
        "map_area_ids": [],
        "map_references": [],
        "map_repeated_reference_count": 0,
        "map_reference_count": 0,
    }


def _bootstrap_difference(by_dataset: dict[str, list[float]]) -> dict:
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    dataset_names = [name for name in DATASET_ORDER if by_dataset.get(name)]
    all_values = [value for name in dataset_names for value in by_dataset[name]]
    observed = float(np.mean(all_values)) if all_values else 0.0
    samples = np.empty(BOOTSTRAP_REPS, dtype=np.float64)
    for replicate in range(BOOTSTRAP_REPS):
        sample_values = []
        for name in dataset_names:
            values = np.asarray(by_dataset[name], dtype=np.float64)
            picked = rng.integers(0, len(values), size=len(values))
            sample_values.extend(values[picked].tolist())
        samples[replicate] = float(np.mean(sample_values)) if sample_values else 0.0
    return {
        "mean_paired_difference_atlas_minus_search": observed,
        "stratified_percentile_95_ci": [
            float(np.percentile(samples, 2.5)),
            float(np.percentile(samples, 97.5)),
        ],
        "replicates": BOOTSTRAP_REPS,
        "seed": BOOTSTRAP_SEED,
    }


def _metrics(task_rows: list[dict], arm: str) -> dict:
    rows = [row[arm] for row in task_rows]
    recalls = [row["qrel_support_recall"] for row in rows]
    qrel_count = sum(row["qrel_count"] for row in rows)
    hit_count = sum(row["qrel_hits"] for row in rows)
    return {
        "tasks": len(rows),
        "annotated_qrel_rows": qrel_count,
        "qrel_rows_opened": hit_count,
        "micro_qrel_support_recall": hit_count / max(qrel_count, 1),
        "macro_per_task_qrel_support_recall": float(np.mean(recalls)) if recalls else 0.0,
        "tasks_with_any_qrel_source_opened": sum(row["qrel_hits"] > 0 for row in rows),
        "fraction_tasks_with_any_qrel_source_opened": (
            sum(row["qrel_hits"] > 0 for row in rows) / max(len(rows), 1)
        ),
        "tasks_with_all_listed_qrels_opened": sum(row["all_listed_qrels_opened"] for row in rows),
        "mean_distinct_sources_opened": float(np.mean([row["distinct_sources_opened"] for row in rows])) if rows else 0.0,
        "mean_delivered_evidence_tokens": float(np.mean([row["evidence_tokens"] for row in rows])) if rows else 0.0,
        "mean_tool_payload_tokens": float(np.mean([row["tool_payload_tokens"] for row in rows])) if rows else 0.0,
        "mean_search_result_payload_tokens": float(np.mean([row["search_result_payload_tokens"] for row in rows])) if rows else 0.0,
        "mean_map_result_payload_tokens": float(np.mean([row["map_result_payload_tokens"] for row in rows])) if rows else 0.0,
        "mean_read_result_payload_tokens": float(np.mean([row["read_result_payload_tokens"] for row in rows])) if rows else 0.0,
        "mean_tool_calls": float(np.mean([row["tool_calls"] for row in rows])) if rows else 0.0,
        "zero_lexical_overlap": {
            "qrel_rows": sum(row["zero_overlap_qrel_count"] for row in rows),
            "opened_qrel_rows": sum(row["zero_overlap_qrel_hits"] for row in rows),
            "micro_recall": (
                sum(row["zero_overlap_qrel_hits"] for row in rows)
                / max(sum(row["zero_overlap_qrel_count"] for row in rows), 1)
            ),
        },
    }


def _run(args) -> dict:
    if not args.embedder.is_dir():
        raise FileNotFoundError(f"local Qwen snapshot not found: {args.embedder}")
    if not args.cache_dir.is_dir():
        raise FileNotFoundError(f"pinned embedding cache directory not found: {args.cache_dir}")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.backends.cuda.matmul.allow_tf32 = True

    started_wall, started_cpu = time.perf_counter(), time.process_time()
    atlas = CorpusAtlas.load(args.atlas_root, generation_id=args.generation_id, device=device)
    if atlas.metadata.get("generation_id") != args.generation_id:
        raise ValueError("loaded atlas generation does not match the requested pin")
    datasets = _load_pinned_datasets(
        atlas, args.cache_dir, args.embedder,
        legacy_v1_cache=args.legacy_v1_cache,
    )
    records, locator_index, doc_vectors = _build_source_tables(atlas, datasets)
    source_manifest = atlas.metadata["dataset_manifests"]
    sources = PinnedCorpusSources.from_datasets(
        [datasets[name] for name in DATASET_ORDER],
        source_manifest,
        records,
        expected_locator_count=atlas.metadata["source_count"],
    )
    sources.validate_against_atlas(atlas)
    document_texts = [sources.content[str(row["source_id"])].decode("utf-8") for row in records]
    tasks = _make_tasks(datasets)
    if args.task_limit is not None:
        if args.task_limit <= 0:
            raise ValueError("task limit must be positive when supplied")
        tasks = tasks[:args.task_limit]
    if not tasks:
        raise ValueError("pinned test split contains no labeled task rows")
    print(f"Building flat BM25 over {len(document_texts)} joined sources", flush=True)
    bm25 = BM25Index(document_texts)

    embedder = Qwen3TextEmbedder(
        args.embedder,
        device=str(device),
        batch_size=EMBED_BATCH,
        max_length=MAX_QUERY_LENGTH,
        local_files_only=True,
    )
    tokenizer_fingerprint = fingerprint_tokenizer(embedder.tokenizer)
    token_count = _count_tokenizer(embedder.tokenizer)
    config_path = args.embedder / "config.json"
    model_config_sha256 = hashlib.sha256(config_path.read_bytes()).hexdigest()
    model_fingerprint, model_file_hashes = _model_snapshot_fingerprint(args.embedder)
    embedding_space_validation = _validate_embedding_space(
        atlas.metadata,
        snapshot=args.embedder.name,
        model_config_sha256=model_config_sha256,
        tokenizer_fingerprint=tokenizer_fingerprint,
        query_instruction=embedder.query_text("{text}"),
        max_length=embedder.max_length,
        width=embedder.width,
    )
    document_cache_spotcheck = _spotcheck_document_vectors(datasets, embedder)
    document_vector_caches = _document_vector_cache_receipt(
        datasets, args.cache_dir, args.embedder,
        cache_records=atlas.metadata.get("dataset_embedding_caches"),
        legacy_v1_cache=args.legacy_v1_cache,
    )
    initial_texts = [view for task in tasks for view in task.views]
    initial_vectors = _encode_cached(
        initial_texts, embedder, args.query_cache, "initial_views", model_fingerprint,
    )
    initial_orders = _rank_searches(
        initial_vectors,
        initial_texts,
        doc_vectors,
        bm25,
        device=device,
        label="initial flat views",
    )

    slot_examples = {
        slot: atlas._slot_examples(slot, limit=MAP_AREAS + 2)
        for slot in range(atlas.metadata["slot_count"])
    }
    query_vectors_cuda = torch.as_tensor(initial_vectors, dtype=torch.float32, device=device)
    with torch.inference_mode():
        query_codes = atlas.model.encode(query_vectors_cuda)
        centers = atlas.slot_centers.to(device=device, dtype=torch.float32)
        map_scores = torch.nn.functional.normalize(query_codes, dim=-1) @ centers.T
        map_values, map_slots = torch.topk(map_scores, k=MAP_AREAS, dim=1)
        map_slots = map_slots.cpu().numpy()
        map_values = map_values.cpu().numpy()
    del query_vectors_cuda, query_codes, map_scores
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    task_states = []
    initial_query_cursor = 0
    for task_index, task in enumerate(tasks):
        initial_orders_for_task = initial_orders[initial_query_cursor : initial_query_cursor + len(task.views)]
        view_vectors = initial_vectors[initial_query_cursor : initial_query_cursor + len(task.views)]
        slots_for_task = map_slots[initial_query_cursor : initial_query_cursor + len(task.views)]
        task_states.append({
            "task": task,
            "initial_orders": initial_orders_for_task,
            "initial_vectors": view_vectors,
            "initial_slots": slots_for_task,
            "initial_slot_similarities": map_values[initial_query_cursor : initial_query_cursor + len(task.views)],
            "task_index": task_index,
        })
        initial_query_cursor += len(task.views)

    search_arm_states = []
    atlas_arm_states = []
    search_followup_texts = []
    atlas_followup_texts = []
    for state in task_states:
        task = state["task"]
        search_state = _new_arm_state("search_only")
        atlas_state = _new_arm_state("atlas_then_search")
        mutable_keys = (
            "seen_sources", "reserved_sources", "opened_source_ids", "opened_text_by_source",
            "seed_candidates", "seed_reads", "followup_terms", "map_area_ids", "map_references",
        )
        if any(search_state[key] is atlas_state[key] for key in mutable_keys):
            raise AssertionError("comparison arms must have independent mutable bookkeeping")
        search_arm_states.append(search_state)
        atlas_arm_states.append(atlas_state)

        selected_seed_sources: set[str] = set()
        map_candidates = []
        map_tool_tokens = 0
        for view_index, view in enumerate(task.views):
            slots = [int(slot) for slot in state["initial_slots"][view_index].tolist()]
            orientation, references, payload_tokens = _map_view(
                atlas,
                view,
                slots,
                [float(value) for value in state["initial_slot_similarities"][view_index].tolist()],
                sources,
                slot_examples,
                selected_seed_sources,
                task_id=f"{task.collection}/{task.query_id}",
                view_id=f"{task.query_id}-view-{view_index + 1}",
                relation="rewrite" if view_index == 0 else "disambiguation",
                parent_view_id=(f"{task.query_id}-view-{view_index}" if view_index else None),
                scan_round=view_index,
                token_count=token_count,
            )
            # The batch slot calculation and per-query route implementation must agree.
            if [int(area["slot_id"]) for area in orientation["latent_areas"]] != slots:
                raise AssertionError("batched map slots differ from route semantics")
            atlas_state["calls"] += 1
            atlas_state["tool_payload_tokens"] += payload_tokens
            atlas_state["map_result_payload_tokens"] += payload_tokens
            atlas_state["map_area_ids"].append(slots)
            atlas_state["map_reference_count"] += orientation["source_reference_count"]
            atlas_state["map_repeated_reference_count"] += orientation[
                "repeated_source_reference_count"
            ]
            map_tool_tokens += payload_tokens
            seed_reference = references[0] if references else None
            if seed_reference is not None:
                selected_seed_sources.add(str(seed_reference["source_id"]))
            map_candidates.append(seed_reference)
            atlas_state["map_references"].append(references)

            search_order = state["initial_orders"][view_index]
            payload_tokens = _search_payload_tokens(view, search_order, records, token_count)
            search_state["calls"] += 1
            search_state["tool_payload_tokens"] += payload_tokens
            search_state["search_result_payload_tokens"] += payload_tokens
            reserved_sources = search_state.setdefault("reserved_sources", set())
            ref = _select_search_reference(
                search_order, records, search_state["seen_sources"] | reserved_sources,
            )
            if ref is not None:
                reserved_sources.add(str(ref["source_id"]))
            search_state.setdefault("seed_candidates", []).append(ref)

        search_seed_reads = _open_evidence(
            search_state,
            search_state["seed_candidates"],
            sources,
            token_count,
            phase="initial_search_seed",
        )
        atlas_seed_reads = _open_evidence(
            atlas_state,
            map_candidates,
            sources,
            token_count,
            phase="atlas_map_seed",
        )
        for view_index, view in enumerate(task.views):
            search_seed = search_seed_reads[view_index]
            atlas_seed = atlas_seed_reads[view_index]
            search_query, search_terms = _make_followup_query(view, search_seed, bm25)
            atlas_query, atlas_terms = _make_followup_query(view, atlas_seed, bm25)
            search_followup_texts.append(search_query)
            atlas_followup_texts.append(atlas_query)
            search_state.setdefault("followup_terms", []).append(search_terms)
            atlas_state.setdefault("followup_terms", []).append(atlas_terms)
            search_state.setdefault("seed_reads", []).append(search_seed)
            atlas_state.setdefault("seed_reads", []).append(atlas_seed)
        state["search_seed_reads"] = search_seed_reads
        state["atlas_seed_reads"] = atlas_seed_reads
        atlas_state["map_result_payload_tokens"] = map_tool_tokens

    followup_texts = search_followup_texts + atlas_followup_texts
    followup_vectors = _encode_cached(
        followup_texts, embedder, args.query_cache, "adaptive_followups", model_fingerprint,
    )
    split = len(search_followup_texts)
    search_followup_vectors = followup_vectors[:split]
    atlas_followup_vectors = followup_vectors[split:]
    search_followup_orders = _rank_searches(
        search_followup_vectors,
        search_followup_texts,
        doc_vectors,
        bm25,
        device=device,
        label="search-only adaptive followups",
    )
    atlas_followup_orders = _rank_searches(
        atlas_followup_vectors,
        atlas_followup_texts,
        doc_vectors,
        bm25,
        device=device,
        label="atlas-oriented adaptive followups",
    )

    per_task = []
    search_followup_cursor = 0
    atlas_followup_cursor = 0
    for state, search_state, atlas_state in zip(task_states, search_arm_states, atlas_arm_states):
        task = state["task"]
        search_references, atlas_references = [], []
        search_reserved = search_state.setdefault("reserved_sources", set())
        atlas_reserved = atlas_state.setdefault("reserved_sources", set())
        for view_index, view in enumerate(task.views):
            search_order = search_followup_orders[search_followup_cursor + view_index]
            atlas_order = atlas_followup_orders[atlas_followup_cursor + view_index]
            search_state["calls"] += 1
            atlas_state["calls"] += 1
            search_payload_tokens = _search_payload_tokens(
                search_followup_texts[search_followup_cursor + view_index], search_order, records, token_count,
            )
            atlas_payload_tokens = _search_payload_tokens(
                atlas_followup_texts[atlas_followup_cursor + view_index], atlas_order, records, token_count,
            )
            search_state["tool_payload_tokens"] += search_payload_tokens
            search_state["search_result_payload_tokens"] += search_payload_tokens
            atlas_state["tool_payload_tokens"] += atlas_payload_tokens
            atlas_state["search_result_payload_tokens"] += atlas_payload_tokens
            search_ref = _select_search_reference(
                search_order, records, search_state["seen_sources"] | search_reserved,
            )
            atlas_ref = _select_search_reference(
                atlas_order, records, atlas_state["seen_sources"] | atlas_reserved,
            )
            search_references.append(search_ref)
            atlas_references.append(atlas_ref)
            if search_ref is not None:
                search_reserved.add(str(search_ref["source_id"]))
            if atlas_ref is not None:
                atlas_reserved.add(str(atlas_ref["source_id"]))
        search_reads = _open_evidence(
            search_state, search_references, sources, token_count, phase="adaptive_flat_search",
        )
        atlas_reads = _open_evidence(
            atlas_state, atlas_references, sources, token_count, phase="adaptive_flat_search",
        )
        search_followup_cursor += len(task.views)
        atlas_followup_cursor += len(task.views)
        if search_state["calls"] > MAX_TOOL_CALLS or atlas_state["calls"] > MAX_TOOL_CALLS:
            raise AssertionError("an arm exceeded the frozen per-task tool-call cap")

        # Qrel document labels are joined only after each arm's selected and
        # exactly opened source set has been frozen.
        relevant = {
            f"{task.collection}:{doc_id}"
            for doc_id, score in datasets[task.collection].qrels.get(task.query_id, [])
            if score > 0
        }
        search_found = set(search_state["opened_source_ids"]) & relevant
        atlas_found = set(atlas_state["opened_source_ids"]) & relevant
        question_terms = set(tokenize(task.question))
        zero_overlap = {
            source_id for source_id in relevant
            if not question_terms.intersection(tokenize(sources.content[source_id].decode("utf-8")))
        }
        search_zero_hits = len(search_found & zero_overlap)
        atlas_zero_hits = len(atlas_found & zero_overlap)
        qrel_count = len(relevant)
        search_seed_ids = [
            read.get("source_id") if read and read.get("status") == "VERIFIED_SOURCE_BYTES" else None
            for read in search_state.get("seed_reads", [])
        ]
        atlas_seed_ids = [
            read.get("source_id") if read and read.get("status") == "VERIFIED_SOURCE_BYTES" else None
            for read in atlas_state.get("seed_reads", [])
        ]
        seed_choice_views_differing = sum(
            search_id != atlas_id for search_id, atlas_id in zip(search_seed_ids, atlas_seed_ids)
        )
        followup_term_views_differing = sum(
            search_terms != atlas_terms
            for search_terms, atlas_terms in zip(
                search_state.get("followup_terms", []), atlas_state.get("followup_terms", []),
            )
        )
        for arm_state in (search_state, atlas_state):
            decomposed_payload_tokens = sum(
                arm_state[key] for key in (
                    "search_result_payload_tokens", "map_result_payload_tokens",
                    "read_result_payload_tokens",
                )
            )
            if decomposed_payload_tokens != arm_state["tool_payload_tokens"]:
                raise AssertionError("tool payload token components do not sum to the arm total")
            arm_state["qrel_hits"] = len(
                set(arm_state["opened_source_ids"]) & relevant
            )
            arm_state["qrel_support_recall"] = arm_state["qrel_hits"] / max(qrel_count, 1)
            arm_state["qrel_count"] = qrel_count
            arm_state["all_listed_qrels_opened"] = relevant.issubset(
                set(arm_state["opened_source_ids"])
            )
            arm_state["distinct_sources_opened"] = len(set(arm_state["opened_source_ids"]))
            arm_state["zero_overlap_qrel_count"] = len(zero_overlap)
            arm_state["zero_overlap_qrel_hits"] = len(
                set(arm_state["opened_source_ids"]) & zero_overlap
            )
            arm_state["cross_collection_sources_opened"] = sum(
                not source_id.startswith(task.collection + ":")
                for source_id in arm_state["opened_source_ids"]
            )
            arm_state["search_calls"] = 6 if arm_state["arm"] == "search_only" else 3
            arm_state["atlas_map_calls"] = 0 if arm_state["arm"] == "search_only" else 3
            arm_state["answer_model_calls"] = 0
            arm_state["input_output_token_usage"] = None
            arm_state["tool_calls"] = arm_state["calls"]
            arm_state["source_bytes_hashed_in_memory"] = arm_state["source_bytes"]

        task_result = {
            "collection": task.collection,
            "query_id": task.query_id,
            "qrel_count": qrel_count,
            "zero_overlap_qrel_count": len(zero_overlap),
            "search_only": {
                key: search_state[key]
                for key in (
                    "qrel_hits", "qrel_support_recall", "qrel_count", "all_listed_qrels_opened",
                    "distinct_sources_opened", "evidence_tokens", "tool_payload_tokens", "tool_calls",
                    "search_result_payload_tokens", "map_result_payload_tokens", "read_result_payload_tokens",
                    "search_calls", "atlas_map_calls", "source_bytes_hashed_in_memory",
                    "cross_collection_sources_opened", "zero_overlap_qrel_count", "zero_overlap_qrel_hits",
                    "opened_source_ids", "followup_terms",
                )
            },
            "atlas_then_search": {
                key: atlas_state[key]
                for key in (
                    "qrel_hits", "qrel_support_recall", "qrel_count", "all_listed_qrels_opened",
                    "distinct_sources_opened", "evidence_tokens", "tool_payload_tokens", "tool_calls",
                    "search_result_payload_tokens", "map_result_payload_tokens", "read_result_payload_tokens",
                    "search_calls", "atlas_map_calls", "source_bytes_hashed_in_memory",
                    "cross_collection_sources_opened", "zero_overlap_qrel_count", "zero_overlap_qrel_hits",
                    "opened_source_ids", "followup_terms", "map_area_ids", "map_reference_count",
                    "map_repeated_reference_count",
                )
            },
            "treatment_check": {
                "search_seed_source_ids": search_seed_ids,
                "atlas_seed_source_ids": atlas_seed_ids,
                "seed_choice_views_differing": seed_choice_views_differing,
                "followup_term_views_differing": followup_term_views_differing,
            },
            "paired_qrel_recall_difference_atlas_minus_search": (
                atlas_state["qrel_support_recall"] - search_state["qrel_support_recall"]
            ),
            "qrel_sources_found_only_by_atlas": sorted(atlas_found - search_found),
            "qrel_sources_found_only_by_search": sorted(search_found - atlas_found),
        }
        per_task.append(task_result)
        print(
            f"Scored {task.collection}/{task.query_id}: "
            f"search={search_state['qrel_hits']}/{qrel_count}, "
            f"atlas={atlas_state['qrel_hits']}/{qrel_count}",
            flush=True,
        )

    difference_by_dataset = {
        name: [row["paired_qrel_recall_difference_atlas_minus_search"]
               for row in per_task if row["collection"] == name]
        for name in DATASET_ORDER
    }
    paired_rescues = {
        "queries_with_atlas_only_qrel_source_opened": sum(
            bool(row["qrel_sources_found_only_by_atlas"]) for row in per_task
        ),
        "queries_with_search_only_qrel_source_opened": sum(
            bool(row["qrel_sources_found_only_by_search"]) for row in per_task
        ),
        "qrel_sources_found_only_by_atlas": sum(
            len(row["qrel_sources_found_only_by_atlas"]) for row in per_task
        ),
        "qrel_sources_found_only_by_search": sum(
            len(row["qrel_sources_found_only_by_search"]) for row in per_task
        ),
    }
    treatment_summary = {
        "initial_seed_views": sum(len(row["treatment_check"]["search_seed_source_ids"]) for row in per_task),
        "initial_seed_choice_views_differing": sum(
            row["treatment_check"]["seed_choice_views_differing"] for row in per_task
        ),
        "followup_views": sum(len(row["search_only"]["followup_terms"]) for row in per_task),
        "followup_term_views_differing": sum(
            row["treatment_check"]["followup_term_views_differing"] for row in per_task
        ),
    }
    per_collection = {}
    for name in DATASET_ORDER:
        rows = [row for row in per_task if row["collection"] == name]
        per_collection[name] = {
            "search_only": _metrics(rows, "search_only"),
            "atlas_then_search": _metrics(rows, "atlas_then_search"),
            "paired_macro_recall_difference_atlas_minus_search": (
                float(np.mean(difference_by_dataset[name])) if difference_by_dataset[name] else 0.0
            ),
        }
    protocol_hash = hashlib.sha256(canonical_json(PROTOCOL).encode("utf-8")).hexdigest()
    try:
        code_revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[2], text=True,
        ).strip()
    except Exception:
        code_revision = "unknown"
    result = {
        "protocol": PROTOCOL,
        "protocol_sha256": protocol_hash,
        "code_revision": code_revision,
        "implementation_sha256": _implementation_hashes(),
        "atlas_generation_id": atlas.metadata["generation_id"],
        "atlas_manifest_sha256": hashlib.sha256(
            canonical_json(atlas.metadata).encode("utf-8")
        ).hexdigest(),
        "source_snapshot_sha256": sources.snapshot_sha256,
        "dataset_manifests": source_manifest,
        "embedding_space_validation": embedding_space_validation,
        "document_cache_spotcheck": document_cache_spotcheck,
        "document_vector_caches": document_vector_caches,
        "query_encoder": {
            "model": "Qwen/Qwen3-Embedding-0.6B",
            "snapshot": args.embedder.name,
            "model_fingerprint_sha256": model_fingerprint,
            "model_files_sha256": model_file_hashes,
            "model_config_sha256": model_config_sha256,
            "tokenizer_fingerprint": tokenizer_fingerprint,
            "query_instruction": embedder.query_text("{text}"),
            "query_vector_count": len(initial_texts) + len(followup_texts),
            "attended_query_token_positions": embedder.token_positions_processed,
            "temperature_checks": embedder.temperature_checks,
            "max_observed_temperature_c": embedder.maximum_temperature_c,
            "cooldown_seconds": embedder.cooldown_seconds,
        },
        "device": {
            "name": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "python_version": sys.version,
            "numpy_version": np.__version__,
            "peak_allocated_bytes": (
                int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None
            ),
            "peak_reserved_bytes": (
                int(torch.cuda.max_memory_reserved(device)) if device.type == "cuda" else None
            ),
        },
        "runtime": {
            "wall_seconds": time.perf_counter() - started_wall,
            "process_cpu_seconds": time.process_time() - started_cpu,
            "tasks_per_second": len(per_task) / max(time.perf_counter() - started_wall, 1e-6),
        },
        "sample": {
            "task_count": len(per_task),
            "query_count_per_view": len(per_task),
            "qrel_source_count": sum(row["qrel_count"] for row in per_task),
            "test_family_already_used_for_prior_aggregate_retrieval_metrics": True,
            "relevance_labels_joined_after_evidence_set_frozen": True,
            "task_limit": args.task_limit,
            "smoke_subset_only": args.task_limit is not None,
        },
        "primary": {
            "search_only": _metrics(per_task, "search_only"),
            "atlas_then_search": _metrics(per_task, "atlas_then_search"),
            "paired_macro_recall_difference": _bootstrap_difference(difference_by_dataset),
            "paired_qrel_rescues": paired_rescues,
            "treatment_checks": treatment_summary,
            "per_collection": per_collection,
        },
        "limits": [
            "This is a deterministic retrieval-controller diagnostic with no writer or answer model calls.",
            "The retrieval controller receives no relevance labels; labels are joined after the exact opened-source sets are frozen.",
            "It scores only exact opened text against the dataset's listed qrels; qrels are not proof of answer completeness.",
            "Tool-payload token counts are reported, but the protocol caps calls, verified evidence tokens, and source bytes rather than total model context tokens.",
            "Cross-collection opened sources are unjudged because each benchmark qrel roster is collection-local.",
            "The test family was already used in the existing aggregate retrieval report; this is not a fresh confirmatory holdout.",
            "No final grounded answer was generated or graded; the active E2E grader remains unqualified.",
        ],
        "per_task": per_task,
    }
    return result


def main() -> None:
    import argparse

    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atlas-root", type=Path,
                        default=Path(tempfile.gettempdir()) / "lsr_joint_corpus_harness_1796139628751557900")
    parser.add_argument("--generation-id", required=True)
    parser.add_argument("--embedder", type=Path, default=DEFAULT_EMBEDDER_PATH)
    parser.add_argument("--cache-dir", type=Path,
                        default=Path(tempfile.gettempdir()) / "lsr_joint_corpus_v1")
    parser.add_argument("--query-cache", type=Path,
                        default=Path(tempfile.gettempdir()) / "lsr_joint_corpus_orientation_v1")
    parser.add_argument("--output", type=Path,
                        default=root / "results" / "joint_corpus_orientation_screen_v1.json")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--legacy-v1-cache", action="store_true",
        help="allow explicit loading of an Atlas generation with no v2 cache manifest",
    )
    parser.add_argument("--task-limit", type=int, default=None,
                        help="smoke-check only the first N frozen tasks; omit to run the complete screen")
    args = parser.parse_args()
    args.query_cache.mkdir(parents=True, exist_ok=True)
    result = _run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {args.output}", flush=True)
    print(f"Protocol SHA-256 {result['protocol_sha256']}", flush=True)
    print(json.dumps(result["primary"], indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
