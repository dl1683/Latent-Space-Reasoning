"""Fit and evaluate the reusable joint-corpus memory on cached public datasets."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass, field
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import random
import subprocess
import tempfile
import shutil
import time
from time import perf_counter

import numpy as np
import torch
from safetensors.torch import save_file

from experiments.joint_corpus_v1.embedder import Qwen3TextEmbedder, fingerprint_tokenizer
from experiments.joint_corpus_v1.joint_corpus import (
    CorpusChunk,
    JointCorpusModel,
    load_world,
    publish_world,
)


DEFAULT_EMBEDDER_REVISION = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
DEFAULT_EMBEDDER_PATH = (
    Path.home()
    / ".cache"
    / "huggingface"
    / "hub"
    / "models--Qwen--Qwen3-Embedding-0.6B"
    / "snapshots"
    / DEFAULT_EMBEDDER_REVISION
)
DEFAULT_CACHE = Path(tempfile.gettempdir()) / "lsr_joint_corpus_v1"


@dataclass
class CorpusDataset:
    name: str
    revision: str
    chunks: tuple[CorpusChunk, ...]
    queries: dict[str, str]
    qrels: dict[str, list[tuple[str, float]]]
    splits: dict[str, tuple[str, ...]]
    source_files: dict[str, str]
    data_quality: dict[str, int] = field(default_factory=dict)
    document_vectors: np.ndarray | None = None
    query_vectors: np.ndarray | None = None

    @property
    def document_ids(self) -> tuple[str, ...]:
        return tuple(chunk.chunk_id for chunk in self.chunks)

    def query_ids(self, split: str) -> tuple[str, ...]:
        if split not in self.splits:
            raise KeyError(f"{self.name} has no {split!r} split")
        return self.splits[split]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _snapshot(dataset_name: str, revision: str | None = None) -> Path:
    root = (
        Path.home()
        / ".cache"
        / "huggingface"
        / "hub"
        / f"datasets--{dataset_name.replace('/', '--')}"
        / "snapshots"
    )
    if revision is not None:
        pinned = root / revision
        if pinned.is_dir():
            return pinned
        raise FileNotFoundError(f"pinned HuggingFace dataset revision is not cached: {pinned}")
    snapshots = sorted(path for path in root.glob("*") if path.is_dir())
    if not snapshots:
        raise FileNotFoundError(f"cached HuggingFace dataset snapshot not found: {root}")
    return snapshots[-1]


def _load_mteb(
    name: str,
    train_split: str,
    test_split: str,
    *,
    revision: str | None = None,
) -> CorpusDataset:
    root = _snapshot(f"mteb--{name}", revision=revision)
    corpus_path = root / "corpus.jsonl"
    queries_path = root / "queries.jsonl"
    train_qrels_path = root / "qrels" / f"{train_split}.jsonl"
    test_qrels_path = root / "qrels" / f"{test_split}.jsonl"
    for path in (corpus_path, queries_path, train_qrels_path, test_qrels_path):
        if not path.is_file():
            raise FileNotFoundError(f"required {name} dataset file is missing: {path}")

    rows = _read_jsonl(corpus_path)
    chunks = tuple(
        CorpusChunk(
            chunk_id=str(row["_id"]),
            source_id=str(row["_id"]),
            text="\n\n".join(part for part in (row.get("title", ""), row.get("text", "")) if part),
            source_uri=f"https://huggingface.co/datasets/mteb/{name}/corpus/{row['_id']}",
            revision=root.name,
        )
        for row in rows
    )
    queries = {str(row["_id"]): str(row["text"]) for row in _read_jsonl(queries_path)}

    qrels: dict[str, list[tuple[str, float]]] = defaultdict(list)
    splits: dict[str, list[str]] = {"train": [], "test": []}
    if train_qrels_path == test_qrels_path:
        grouped: dict[str, list[tuple[str, float]]] = defaultdict(list)
        for row in _read_jsonl(test_qrels_path):
            query_id = str(row["query-id"])
            doc_id = str(row["corpus-id"])
            score = float(row.get("score", 1))
            grouped[query_id].append((doc_id, score))
        qrels.update(grouped)
        splits["test"] = sorted(grouped)
    else:
        seen_queries: set[str] = set()
        for split_name, qrels_path in (("train", train_qrels_path), ("test", test_qrels_path)):
            grouped = defaultdict(list)
            for row in _read_jsonl(qrels_path):
                query_id = str(row["query-id"])
                doc_id = str(row["corpus-id"])
                score = float(row.get("score", 1))
                grouped[query_id].append((doc_id, score))
            overlap = seen_queries.intersection(grouped)
            if overlap:
                raise ValueError(f"{name} train and test queries overlap: {sorted(overlap)[:3]}")
            seen_queries.update(grouped)
            qrels.update(grouped)
            splits[split_name] = sorted(grouped)

    if set(qrels).difference(queries):
        raise ValueError(f"{name} qrels contain unknown query IDs")
    doc_ids = {chunk.chunk_id for chunk in chunks}
    missing_qrels = 0
    for query_id, pairs in list(qrels.items()):
        valid = [(doc_id, score) for doc_id, score in pairs if doc_id in doc_ids]
        missing_qrels += len(pairs) - len(valid)
        if valid:
            qrels[query_id] = valid
        else:
            del qrels[query_id]
    if missing_qrels:
        splits = {
            split: [query_id for query_id in query_ids if query_id in qrels]
            for split, query_ids in splits.items()
        }
    used_files = {
        str(path.relative_to(root)): _sha256(path)
        for path in (corpus_path, queries_path, train_qrels_path, test_qrels_path)
    }
    return CorpusDataset(
        name=name,
        revision=root.name,
        chunks=chunks,
        queries=queries,
        qrels=dict(qrels),
        splits={key: tuple(value) for key, value in splits.items()},
        source_files=used_files,
        data_quality={"qrels_with_missing_corpus_id_filtered": missing_qrels},
    )


def _load_nano_hotpot(*, revision: str | None = None) -> CorpusDataset:
    from pyarrow import parquet

    root = _snapshot("zeta-alpha-ai--NanoHotpotQA", revision=revision)
    corpus_path = root / "corpus" / "train-00000-of-00001.parquet"
    queries_path = root / "queries" / "train-00000-of-00001.parquet"
    qrels_path = root / "qrels" / "train-00000-of-00001.parquet"
    for path in (corpus_path, queries_path, qrels_path):
        if not path.is_file():
            raise FileNotFoundError(f"required NanoHotpotQA dataset file is missing: {path}")
    chunks = tuple(
        CorpusChunk(
            chunk_id=str(row["_id"]),
            source_id=str(row["_id"]),
            text=str(row["text"]),
            source_uri=f"https://huggingface.co/datasets/zeta-alpha-ai/NanoHotpotQA/corpus/{row['_id']}",
            revision=root.name,
        )
        for row in parquet.read_table(corpus_path).to_pylist()
    )
    queries = {
        str(row["_id"]): str(row["text"])
        for row in parquet.read_table(queries_path).to_pylist()
    }
    qrels: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for row in parquet.read_table(qrels_path).to_pylist():
        qrels[str(row["query-id"])].append((str(row["corpus-id"]), 1.0))
    if set(qrels).difference(queries):
        raise ValueError("NanoHotpotQA qrels contain unknown query IDs")
    doc_ids = {chunk.chunk_id for chunk in chunks}
    if any(doc_id not in doc_ids for pairs in qrels.values() for doc_id, _ in pairs):
        raise ValueError("NanoHotpotQA qrels contain unknown corpus IDs")

    # The compact public subset has no official held-out split. Hash the
    # question ID so this split is deterministic and never depends on answers.
    train_ids, test_ids = [], []
    for query_id in sorted(qrels):
        bucket = hashlib.sha256(query_id.encode("utf-8")).digest()[0] % 5
        (test_ids if bucket == 0 else train_ids).append(query_id)
    used_files = {
        str(path.relative_to(root)): _sha256(path)
        for path in (corpus_path, queries_path, qrels_path)
    }
    return CorpusDataset(
        name="nano_hotpotqa",
        revision=root.name,
        chunks=chunks,
        queries=queries,
        qrels=dict(qrels),
        splits={"train": tuple(train_ids), "test": tuple(test_ids)},
        source_files=used_files,
        data_quality={"qrels_with_missing_corpus_id_filtered": 0},
    )


def _embedding_cache_key_v1(data: CorpusDataset, model_path: Path, max_length: int) -> str:
    """Frozen legacy cache identity; keep this byte-for-byte stable."""
    digest = hashlib.sha256()
    digest.update(model_path.name.encode("ascii"))
    digest.update(str(max_length).encode("ascii"))
    digest.update(data.name.encode("utf-8"))
    for name, value in sorted(data.source_files.items()):
        digest.update(name.encode("utf-8"))
        digest.update(value.encode("ascii"))
    return digest.hexdigest()


# Existing Atlas generations refer to this exact pre-manifest cache path.
_embedding_cache_key = _embedding_cache_key_v1


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def model_snapshot_file_hashes(model_path: Path) -> dict[str, str]:
    files = {
        item.relative_to(model_path).as_posix(): _sha256_file(item)
        for item in sorted(path for path in model_path.rglob("*") if path.is_file())
    }
    if not files:
        raise ValueError("the local embedding-model snapshot contains no files")
    return files


def _dataset_embedding_identity(data: CorpusDataset) -> dict:
    document_ids = list(data.document_ids)
    query_ids = sorted(data.queries)
    return {
        "name": data.name,
        "revision": data.revision,
        "source_files_sha256": dict(sorted(data.source_files.items())),
        "document_count": len(document_ids),
        "query_count": len(query_ids),
        "ordered_document_ids_sha256": hashlib.sha256(
            json.dumps(document_ids, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
        "ordered_query_ids_sha256": hashlib.sha256(
            json.dumps(query_ids, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
    }


def embedding_runtime_fields(device: str | torch.device) -> dict:
    """Capture numerical runtime settings shared by document and query caches."""
    selected_device = torch.device(device)
    try:
        transformers_version = importlib.metadata.version("transformers")
        tokenizers_version = importlib.metadata.version("tokenizers")
    except importlib.metadata.PackageNotFoundError as exc:
        raise RuntimeError("Transformers and Tokenizers versions are required for cache identity") from exc
    device_name = None
    compute_capability = None
    driver_version = None
    if selected_device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA cache identity requested while CUDA is unavailable")
        device_name = torch.cuda.get_device_name(selected_device)
        compute_capability = list(torch.cuda.get_device_capability(selected_device))
        try:
            gpu_index = selected_device.index
            if gpu_index is None:
                gpu_index = torch.cuda.current_device()
            driver = subprocess.run(
                ["nvidia-smi", f"--id={gpu_index}", "--query-gpu=driver_version", "--format=csv,noheader"],
                check=True, capture_output=True, text=True, timeout=5,
            )
            driver_version = driver.stdout.strip().splitlines()[0].strip()
        except (OSError, IndexError, subprocess.SubprocessError):
            driver_version = "unavailable"
    return {
        "device_type": selected_device.type,
        "device_index": selected_device.index,
        "device_name": device_name,
        "compute_capability": compute_capability,
        "cuda_driver": driver_version,
        "torch": str(torch.__version__),
        "torch_cuda": torch.version.cuda,
        "transformers": transformers_version,
        "tokenizers": tokenizers_version,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "cudnn": torch.backends.cudnn.version(),
        "allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "sdpa_kernels_enabled": {
            "flash": bool(torch.backends.cuda.flash_sdp_enabled()),
            "memory_efficient": bool(torch.backends.cuda.mem_efficient_sdp_enabled()),
            "math": bool(torch.backends.cuda.math_sdp_enabled()),
        },
    }


def build_embedding_execution_manifest(
    data: CorpusDataset,
    *,
    model_path: Path,
    tokenizer: object,
    device: str | torch.device,
    batch_size: int,
    max_length: int,
    shard_size: int,
    model_file_hashes: dict[str, str] | None = None,
) -> dict:
    """Describe every setting that can change one dataset's encoded vectors."""
    if batch_size <= 0 or max_length <= 0 or shard_size <= 0:
        raise ValueError("embedding batch, maximum length, and shard size must be positive")
    selected_device = torch.device(device)
    model_path = Path(model_path).resolve()
    files = model_file_hashes or model_snapshot_file_hashes(model_path)
    config_path = model_path / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {}
    output_width = config.get("hidden_size")
    if type(output_width) is not int or output_width <= 0:
        raise ValueError("model config must expose a positive hidden_size for cache identity")
    tokenizer_id = fingerprint_tokenizer(tokenizer)
    numerics = embedding_runtime_fields(selected_device)
    implementation_root = Path(__file__).resolve().parent
    implementation_files = (
        implementation_root / "embedder.py",
        Path(__file__).resolve(),
    )
    return {
        "schema": "lsr-joint-corpus-embedding-execution-v2",
        "dataset": _dataset_embedding_identity(data),
        "model": {
            "snapshot": model_path.name,
            "files_sha256": dict(sorted(files.items())),
            "output_width": output_width,
        },
        "tokenizer_fingerprint": tokenizer_id,
        "instructions": {
            "document": "",
            "query": Qwen3TextEmbedder.query_text("{text}"),
        },
        "tokenization": {
            "max_length": max_length,
            "padding": True,
            "truncation": True,
            "padding_side": getattr(tokenizer, "padding_side", None),
            "truncation_side": getattr(tokenizer, "truncation_side", None),
        },
        "pooling": "last-attended-token",
        "normalization": "l2",
        "internal_batch_size": batch_size,
        "outer_shard_size": shard_size,
        "model_dtype": "bfloat16" if selected_device.type == "cuda" else "float32",
        "output_dtype": "float32",
        "attention_implementation": "sdpa",
        "numerics": numerics,
        "implementation_sha256": {
            path.name: _sha256_file(path) for path in implementation_files
        },
    }


def _embedding_cache_key_v2(data: CorpusDataset, execution_manifest: dict) -> str:
    if execution_manifest.get("schema") != "lsr-joint-corpus-embedding-execution-v2":
        raise ValueError("v2 cache identity requires an execution manifest")
    if execution_manifest.get("dataset") != _dataset_embedding_identity(data):
        raise ValueError("embedding execution manifest belongs to another dataset")
    canonical = json.dumps(
        execution_manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _embedding_manifest_json(execution_manifest: dict) -> str:
    return json.dumps(
        execution_manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )


def embed_dataset(
    data: CorpusDataset,
    embedder: Qwen3TextEmbedder,
    *,
    cache_dir: Path,
    max_length: int,
    shard_size: int = 128,
    pause_seconds: float = 0.15,
    execution_manifest: dict | None = None,
) -> dict:
    if shard_size <= 0 or pause_seconds < 0:
        raise ValueError("embedding shard size must be positive and pause nonnegative")
    if max_length != embedder.max_length:
        raise ValueError("requested max_length differs from the embedder configuration")
    if execution_manifest is not None and not isinstance(execution_manifest, dict):
        raise TypeError("execution manifest must be an object")
    expected_manifest = build_embedding_execution_manifest(
        data,
        model_path=Path(embedder.model_path),
        tokenizer=embedder.tokenizer,
        device=embedder.device,
        batch_size=embedder.batch_size,
        max_length=max_length,
        shard_size=shard_size,
    )
    if (execution_manifest is not None
            and _embedding_manifest_json(execution_manifest) != _embedding_manifest_json(expected_manifest)):
        raise ValueError("execution manifest differs from the live model/tokenizer/runtime")
    execution_manifest = expected_manifest
    if embedder.width != execution_manifest["model"]["output_width"]:
        raise ValueError("embedder output width differs from the model execution manifest")
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = _embedding_cache_key_v2(data, execution_manifest)
    manifest_json = _embedding_manifest_json(execution_manifest)
    cache_path = cache_dir / f"{data.name}-v2-{key}.npz"
    document_ids = np.asarray(data.document_ids, dtype=np.str_)
    query_ids = np.asarray(sorted(data.queries), dtype=np.str_)
    if cache_path.is_file():
        with np.load(cache_path, allow_pickle=False) as cache:
            if str(cache["cache_key"].item()) != key or str(cache["execution_manifest_json"].item()) != manifest_json:
                raise ValueError(f"v2 embedding cache manifest differs for {data.name}")
            if (not np.array_equal(cache["document_ids"], document_ids)
                    or not np.array_equal(cache["query_ids"], query_ids)):
                raise ValueError(f"v2 embedding cache source order differs for {data.name}")
            document_vectors = cache["document_vectors"]
            query_vectors = cache["query_vectors"]
            if (document_vectors.shape != (len(document_ids), embedder.width)
                    or query_vectors.shape != (len(query_ids), embedder.width)
                    or document_vectors.dtype != np.float32 or query_vectors.dtype != np.float32
                    or not np.isfinite(document_vectors).all()
                    or not np.isfinite(query_vectors).all()):
                raise ValueError(f"v2 embedding cache vectors are invalid for {data.name}")
            data.document_vectors = document_vectors
            data.query_vectors = query_vectors
            return {
                "cache": str(cache_path),
                "cache_key": key,
                "cache_format": "v2",
                "execution_manifest": execution_manifest,
                "reused": True,
                "document_count": len(document_ids),
                "query_count": len(query_ids),
            }

    before_tokens = embedder.token_positions_processed
    start = perf_counter()
    part_dir = cache_dir / "embedding_parts" / f"{data.name}-v2-{key}"
    part_dir.mkdir(parents=True, exist_ok=True)

    def encode_collection(label: str, texts: list[str], *, query: bool) -> np.ndarray:
        encoded_parts = []
        total = len(texts)
        for part_index, part_start in enumerate(range(0, total, shard_size)):
            part_stop = min(part_start + shard_size, total)
            part_path = part_dir / f"{label}-{part_start:08d}.npy"
            expected_shape = (part_stop - part_start, embedder.width)
            if part_path.is_file():
                part = np.load(part_path, allow_pickle=False)
                if (part.shape != expected_shape or part.dtype != np.float32
                        or not np.isfinite(part).all()):
                    part_path.unlink()
                    part = None
            else:
                part = None
            if part is None:
                part = embedder.encode(texts[part_start:part_stop], query=query)
                if part.shape != expected_shape or not np.isfinite(part).all():
                    raise ValueError(f"{data.name} {label} embedding shard has an invalid shape/value")
                fd, temp_name = tempfile.mkstemp(
                    prefix=part_path.name, suffix=".pending", dir=part_dir
                )
                os.close(fd)
                temp_path = Path(temp_name)
                try:
                    with temp_path.open("wb") as stream:
                        np.save(stream, part, allow_pickle=False)
                    os.replace(temp_path, part_path)
                finally:
                    if temp_path.exists():
                        temp_path.unlink()
            encoded_parts.append(part)
            completed = part_stop
            if completed % 512 < shard_size or completed == total:
                print(
                    f"  {data.name} {label} embedded {completed}/{total}",
                    flush=True,
                )
            if pause_seconds:
                time.sleep(pause_seconds)
        return np.concatenate(encoded_parts, axis=0)

    data.document_vectors = encode_collection(
        "documents", [chunk.text for chunk in data.chunks], query=False
    )
    data.query_vectors = encode_collection(
        "queries", [data.queries[query_id] for query_id in query_ids], query=True
    )
    elapsed = perf_counter() - start
    fd, temp_name = tempfile.mkstemp(prefix=cache_path.name, suffix=".pending", dir=cache_dir)
    os.close(fd)
    temp_path = Path(temp_name)
    try:
        with temp_path.open("wb") as stream:
            np.savez_compressed(
                stream,
                cache_key=np.asarray(key),
                execution_manifest_json=np.asarray(manifest_json),
                document_ids=document_ids,
                query_ids=query_ids,
                document_vectors=data.document_vectors,
                query_vectors=data.query_vectors,
            )
        os.replace(temp_path, cache_path)
    finally:
        if temp_path.exists():
            temp_path.unlink()
    shutil.rmtree(part_dir)
    try:
        part_dir.parent.rmdir()
    except OSError:
        pass
    return {
        "cache": str(cache_path),
        "cache_key": key,
        "cache_format": "v2",
        "execution_manifest": execution_manifest,
        "reused": False,
        "document_count": len(document_ids),
        "query_count": len(query_ids),
        "token_positions": embedder.token_positions_processed - before_tokens,
        "embedding_seconds": elapsed,
            "shard_size": shard_size,
            "pause_seconds_per_shard": pause_seconds,
    }


def _query_index(data: CorpusDataset) -> dict[str, int]:
    return {query_id: index for index, query_id in enumerate(sorted(data.queries))}


def _document_index(data: CorpusDataset) -> dict[str, int]:
    return {doc_id: index for index, doc_id in enumerate(data.document_ids)}


def _positive_ids(data: CorpusDataset, query_id: str) -> list[str]:
    return sorted(
        doc_id
        for doc_id, score in data.qrels.get(query_id, [])
        if score > 0
    )


def _training_rows(data: CorpusDataset, split: str) -> list[tuple[int, list[int]]]:
    q_index = _query_index(data)
    d_index = _document_index(data)
    rows = []
    for query_id in data.query_ids(split):
        positives = _positive_ids(data, query_id)
        if positives:
            rows.append((q_index[query_id], [d_index[doc_id] for doc_id in positives]))
    return rows


def _training_batch(
    rows: list[tuple[int, list[int]]],
    query_vectors: np.ndarray,
    *,
    rng: random.Random,
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor]:
    queries, targets, counts = [], [], []
    for query_index, positives in rows:
        chosen = rng.sample(positives, min(2, len(positives)))
        queries.append(query_vectors[query_index])
        targets.append(chosen)
        counts.append(len(chosen))
    max_targets = max(counts)
    target_tensor = torch.zeros((len(rows), max_targets), dtype=torch.long, device=device)
    for index, row in enumerate(targets):
        target_tensor[index, : len(row)] = torch.tensor(row, dtype=torch.long, device=device)
    return (
        torch.as_tensor(np.stack(queries), dtype=torch.float32, device=device),
        target_tensor,
        torch.tensor(counts, dtype=torch.long, device=device),
    )


def _train(
    model: JointCorpusModel,
    corpora: list[CorpusDataset],
    *,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
    device: torch.device,
) -> list[dict]:
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=1.0e-4
    )
    history = []
    for epoch in range(epochs):
        model.train()
        rng = random.Random(seed + epoch)
        epoch_start = perf_counter()
        totals = defaultdict(float)
        for data in corpora:
            if data.document_vectors is None or data.query_vectors is None:
                raise ValueError(f"{data.name} must be embedded before training")
            rows = _training_rows(data, "train")
            rng.shuffle(rows)
            doc_vectors = torch.as_tensor(
                data.document_vectors, dtype=torch.float32, device=device
            )
            for start in range(0, len(rows), batch_size):
                batch_rows = rows[start : start + batch_size]
                q_vectors, targets, counts = _training_batch(
                    batch_rows, data.query_vectors, rng=rng, device=device
                )
                optimizer.zero_grad(set_to_none=True)
                doc_states, slots = model.encoder(doc_vectors)
                loss = model.teacher_forced_loss(
                    q_vectors, doc_states, slots, targets, counts
                )
                if not torch.isfinite(loss):
                    raise FloatingPointError("nonfinite training loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                totals["loss_sum"] += float(loss.detach()) * len(batch_rows)
                totals["query_batches"] += 1
                totals["queries"] += len(batch_rows)
            print(
                f"  epoch {epoch + 1}/{epochs} {data.name}: "
                f"{len(rows)} training queries",
                flush=True,
            )
        record = {
            "epoch": epoch + 1,
            "mean_loss": totals["loss_sum"] / max(totals["queries"], 1),
            "query_count": int(totals["queries"]),
            "batch_count": int(totals["query_batches"]),
            "seconds": perf_counter() - epoch_start,
        }
        history.append(record)
        print(
            f"epoch {epoch + 1}: loss={record['mean_loss']:.4f}, "
            f"queries={record['query_count']}, {record['seconds']:.1f}s",
            flush=True,
        )
    return history


def _ranking_metrics(scores: np.ndarray, query_ids: tuple[str, ...], data: CorpusDataset) -> dict:
    doc_index = _document_index(data)
    reciprocal_ranks = []
    recall = []
    ndcg = []
    top1 = []
    q_count = 0
    for row, query_id in enumerate(query_ids):
        relevant = {
            doc_index[doc_id]: score
            for doc_id, score in data.qrels.get(query_id, [])
            if score > 0 and doc_id in doc_index
        }
        if not relevant:
            continue
        q_count += 1
        order = np.argsort(-scores[row], kind="stable")
        relevant_ranks = [rank + 1 for rank, index in enumerate(order) if index in relevant]
        reciprocal_ranks.append(1.0 / relevant_ranks[0] if relevant_ranks and relevant_ranks[0] <= 10 else 0.0)
        first_ten = order[:10]
        hits = sum(int(index in relevant) for index in first_ten)
        recall.append(hits / len(relevant))
        top1.append(float(order[0] in relevant))

        def gain(rank: int, doc_index_value: int) -> float:
            return (2.0 ** relevant[doc_index_value] - 1.0) / math.log2(rank + 1)

        dcg = sum(
            gain(rank + 1, int(index))
            for rank, index in enumerate(first_ten)
            if int(index) in relevant
        )
        ideal_grades = sorted(relevant.values(), reverse=True)[:10]
        ideal = sum((2.0**grade - 1.0) / math.log2(rank + 2) for rank, grade in enumerate(ideal_grades))
        ndcg.append(dcg / ideal if ideal else 0.0)
    return {
        "query_count": q_count,
        "mrr_at_10": float(np.mean(reciprocal_ranks)) if reciprocal_ranks else 0.0,
        "recall_at_10": float(np.mean(recall)) if recall else 0.0,
        "ndcg_at_10": float(np.mean(ndcg)) if ndcg else 0.0,
        "hit_at_1": float(np.mean(top1)) if top1 else 0.0,
    }


def _score_numpy(model, query_vectors, doc_states, slots, *, device, batch_size=64):
    model.eval()
    rows = []
    with torch.inference_mode():
        for start in range(0, len(query_vectors), batch_size):
            batch = torch.as_tensor(
                query_vectors[start : start + batch_size],
                dtype=torch.float32,
                device=device,
            )
            scores = model.first_step_scores(batch, doc_states, slots)
            rows.append(scores.float().cpu().numpy())
    return np.concatenate(rows, axis=0)


def _evaluate_dataset(model, data: CorpusDataset, split: str, device: torch.device) -> dict:
    if data.document_vectors is None or data.query_vectors is None:
        raise ValueError("evaluation data must be embedded")
    q_index = _query_index(data)
    query_ids = data.query_ids(split)
    selected_query_rows = np.asarray([q_index[query_id] for query_id in query_ids], dtype=np.int64)
    query_vectors = data.query_vectors[selected_query_rows]
    document_vectors = torch.as_tensor(
        data.document_vectors, dtype=torch.float32, device=device
    )
    model.eval()
    start = perf_counter()
    with torch.inference_mode():
        joint_docs, slots = model.encoder(document_vectors)
        independent_docs, empty_slots = model.encoder.independent_rows(document_vectors)

    base_scores = query_vectors @ data.document_vectors.T
    joint_scores = _score_numpy(model, query_vectors, joint_docs, slots, device=device)
    independent_scores = _score_numpy(
        model, query_vectors, independent_docs, empty_slots, device=device
    )
    query_readwrite_scores = _score_numpy(
        model, query_vectors, joint_docs, torch.zeros_like(slots), device=device
    )

    hotpot_prediction = None
    if data.name == "nano_hotpotqa":
        batch_predictions = []
        with torch.inference_mode():
            for begin in range(0, len(query_vectors), 32):
                batch = torch.as_tensor(
                    query_vectors[begin : begin + 32],
                    dtype=torch.float32,
                    device=device,
                )
                predictions, _ = model.read(
                    batch, joint_docs, slots, hops=2
                )
                batch_predictions.append(torch.stack(predictions, dim=1).cpu().numpy())
        hotpot_prediction = np.concatenate(batch_predictions, axis=0)

    qwen_metrics = _ranking_metrics(base_scores, query_ids, data)
    joint_metrics = _ranking_metrics(joint_scores, query_ids, data)
    independent_metrics = _ranking_metrics(independent_scores, query_ids, data)
    no_slot_metrics = _ranking_metrics(query_readwrite_scores, query_ids, data)
    result = {
        "split": split,
        "qwen_independent_embedding": qwen_metrics,
        "joint_corpus_latent_one_step": joint_metrics,
        "independent_rows_same_reader": independent_metrics,
        "joint_rows_no_persistent_slots": no_slot_metrics,
        "state_build_seconds": perf_counter() - start,
        "corpus_rows": len(data.chunks),
    }
    if hotpot_prediction is not None:
        doc_index = _document_index(data)
        support_recalls = []
        exact_two = []
        for row, query_id in enumerate(query_ids):
            gold = set(_positive_ids(data, query_id))
            predicted_ids = {
                data.document_ids[int(index)]
                for index in hotpot_prediction[row]
            }
            if gold:
                support_recalls.append(len(gold & predicted_ids) / len(gold))
                exact_two.append(float(gold <= predicted_ids))
        result["recurrent_two_hop_support"] = {
            "queries": len(support_recalls),
            "support_recall_at_2": float(np.mean(support_recalls)) if support_recalls else 0.0,
            "both_supports_retrieved": float(np.mean(exact_two)) if exact_two else 0.0,
        }
    return result


def _load_model_checkpoint(path: Path, device: torch.device) -> JointCorpusModel:
    from safetensors.torch import load_file

    manifest_path = path.with_suffix(".json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    model = JointCorpusModel(**manifest["architecture"])
    model.load_state_dict(load_file(str(path), device="cpu"), strict=True)
    return model.to(device).eval()


def run(args: argparse.Namespace) -> dict:
    if not args.embedder.is_dir():
        raise FileNotFoundError(f"local embedding model snapshot is missing: {args.embedder}")
    if args.epochs <= 0 or args.batch_size <= 0:
        raise ValueError("epochs and batch size must be positive")
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.set_float32_matmul_precision("high")
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")

    datasets = {
        "scifact": _load_mteb("scifact", "train", "test"),
        "nfcorpus": _load_mteb("nfcorpus", "train", "test"),
        "nano_hotpotqa": _load_nano_hotpot(),
        "arguana": _load_mteb("arguana", "test", "test"),
    }
    embedder = Qwen3TextEmbedder(
        args.embedder,
        device=str(device),
        batch_size=args.embed_batch_size,
        max_length=args.max_length,
        local_files_only=True,
    )
    print(
        f"Loaded {embedder.model_id} ({embedder.width}d) on {device}; "
        f"embedding {sum(len(data.chunks) for data in datasets.values())} corpus rows.",
        flush=True,
    )
    model_files = model_snapshot_file_hashes(Path(embedder.model_path))
    embedding_stats = {}
    for data in datasets.values():
        execution_manifest = build_embedding_execution_manifest(
            data,
            model_path=Path(embedder.model_path),
            tokenizer=embedder.tokenizer,
            device=embedder.device,
            batch_size=embedder.batch_size,
            max_length=args.max_length,
            shard_size=args.embed_shard_size,
            model_file_hashes=model_files,
        )
        embedding_stats[data.name] = embed_dataset(
            data,
            embedder,
            cache_dir=args.cache_dir,
            max_length=args.max_length,
            shard_size=args.embed_shard_size,
            pause_seconds=args.pause_seconds,
            execution_manifest=execution_manifest,
        )
        print(
            f"Embedded {data.name}: {len(data.chunks)} sources, "
            f"{len(data.queries)} questions, cache_reused={embedding_stats[data.name]['reused']}",
            flush=True,
        )

    model = JointCorpusModel(
        input_width=embedder.width,
        width=args.width,
        slots=args.slots,
        memory_layers=args.memory_layers,
        heads=args.heads,
    ).to(device)
    training_data = [datasets["scifact"], datasets["nfcorpus"], datasets["nano_hotpotqa"]]
    training_history = _train(
        model,
        training_data,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        seed=args.seed,
        device=device,
    )

    evaluation = {}
    for name, split in (
        ("scifact", "test"),
        ("nfcorpus", "test"),
        ("nano_hotpotqa", "test"),
        ("arguana", "test"),
    ):
        result = _evaluate_dataset(model, datasets[name], split, device)
        evaluation[name] = result
        print(
            f"Evaluated {name}: Qwen MRR@10={result['qwen_independent_embedding']['mrr_at_10']:.4f}, "
            f"joint MRR@10={result['joint_corpus_latent_one_step']['mrr_at_10']:.4f}",
            flush=True,
        )

    args.artifact_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = args.artifact_dir / "joint_corpus_v1.safetensors"
    save_file(
        {name: tensor.detach().cpu().contiguous() for name, tensor in model.state_dict().items()},
        str(checkpoint),
    )
    try:
        code_revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[2], text=True
        ).strip()
    except Exception:
        code_revision = "unknown"
    model_manifest = {
        "schema": "lsr-joint-corpus-model-v1",
        "architecture": model.architecture,
        "embedder_id": embedder.model_id,
        "embedder_revision": args.embedder.name,
        "query_instruction": embedder.query_text(""),
        "training_datasets": {
            data.name: {
                "revision": data.revision,
                "source_files": data.source_files,
                "data_quality": data.data_quality,
                "training_queries": len(data.query_ids("train")),
            }
            for data in training_data
        },
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "training_history": training_history,
        "code_revision": code_revision,
    }
    checkpoint.with_suffix(".json").write_text(
        json.dumps(model_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    world_root = args.cache_dir / "smoke-world"
    world_root.mkdir(parents=True, exist_ok=True)
    scifact = datasets["scifact"]
    generation_id = publish_world(
        world_root,
        model,
        scifact.chunks,
        torch.as_tensor(scifact.document_vectors),
        embedder_id=embedder.model_id,
        embedder_revision=args.embedder.name,
        source_manifest={
            "dataset": "mteb/scifact",
            "dataset_revision": scifact.revision,
            "corpus_files": scifact.source_files,
        },
    )
    loaded_world = load_world(world_root, generation_id=generation_id, device=device)
    sample_query_id = scifact.query_ids("test")[0]
    sample_query_index = _query_index(scifact)[sample_query_id]
    reloaded_hits = loaded_world.query(
        torch.as_tensor(scifact.query_vectors[sample_query_index]),
        hops=2,
        include_text=True,
    )
    if len(reloaded_hits) != 2 or any(not hit["text"] for hit in reloaded_hits):
        raise RuntimeError("persisted world failed its two-hop source-backed query")

    results = {
        "schema": "lsr-joint-corpus-v1-results",
        "code_revision": code_revision,
        "embedder": {
            "id": embedder.model_id,
            "snapshot": args.embedder.name,
            "width": embedder.width,
            "max_length": args.max_length,
        "embedding_token_positions_processed_this_run": embedder.token_positions_processed,
        },
        "device": {
            "name": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
            "torch": torch.__version__,
            "cuda": torch.version.cuda if torch.cuda.is_available() else None,
        },
        "resource_guard": {
            "gpu_temperature_guard_enabled": embedder.gpu_temperature_guard,
            "gpu_stop_temperature_c": embedder.temperature_limit_c,
            "gpu_cooldown_start_c": embedder.cooldown_start_c,
            "gpu_cooldown_target_c": embedder.cooldown_target_c,
            "gpu_max_observed_temperature_c": embedder.maximum_temperature_c,
            "gpu_temperature_checks": embedder.temperature_checks,
            "gpu_cooldown_seconds": embedder.cooldown_seconds,
        },
        "training": training_history,
        "embedding_runs": embedding_stats,
        "evaluation": evaluation,
        "persistent_world_smoke": {
            "generation_id": generation_id,
            "chunk_count": len(loaded_world.chunks),
            "source_sha256": loaded_world.metadata["source_sha256"],
            "model_fingerprint": loaded_world.metadata["model_fingerprint"],
            "joint_state_bytes": loaded_world.metadata["joint_state_bytes"],
            "base_vector_bytes": loaded_world.metadata["base_vector_bytes"],
            "query_hops": len(reloaded_hits),
            "source_text_returned": all(bool(hit["text"]) for hit in reloaded_hits),
        },
        "limitations": [
            "Frozen Qwen3 document and query embeddings are independent at the input boundary.",
            "The learned latent slots and source-aligned rows are jointly conditioned on the complete corpus.",
            "The reader returns evidence selections; it is not a natural-language answer generator or general planner.",
            "Source edits rebuild the complete corpus state in this prototype.",
            "Evaluation measures evidence retrieval, not broad latent-world reasoning.",
        ],
    }
    args.result.write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"Wrote model: {checkpoint}", flush=True)
    print(f"Wrote results: {args.result}", flush=True)
    return results


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embedder", type=Path, default=DEFAULT_EMBEDDER_PATH)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--embed-batch-size", type=int, default=8)
    parser.add_argument("--embed-shard-size", type=int, default=128)
    parser.add_argument("--pause-seconds", type=float, default=0.15)
    parser.add_argument("--max-length", type=int, default=384)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--slots", type=int, default=32)
    parser.add_argument("--memory-layers", type=int, default=1)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=2.0e-4)
    parser.add_argument("--seed", type=int, default=481516)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument(
        "--artifact-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "artifacts",
    )
    parser.add_argument(
        "--result",
        type=Path,
        default=Path(__file__).resolve().parent / "results" / "joint_corpus_v1_pilot.json",
    )
    return parser


if __name__ == "__main__":
    arguments = _parser().parse_args()
    arguments.result.parent.mkdir(parents=True, exist_ok=True)
    run(arguments)
