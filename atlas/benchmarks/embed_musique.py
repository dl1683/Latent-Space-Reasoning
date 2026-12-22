"""Build a qrel-blind, pinned Qwen embedding cache for MuSiQue-Ans dev.

The official MuSiQue JSONL keeps each question's 20 candidate paragraphs.
This builder deduplicates title+paragraph records across the complete dev set,
embeds every distinct paragraph and question, and never reads ``is_supporting``
to create vectors. PyTorch/Transformers are optional benchmark dependencies.

CPU is the default; explicit --device cuda uses canonical admission and thermal supervision:

    python -m atlas.benchmarks.embed_musique --input <musique_ans_v1.0_dev.jsonl> --output <cache.npz>
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Iterator
import contextlib
import gc
import hashlib
import json
from pathlib import Path
import time
import traceback
from typing import Any

import numpy as np

from atlas.benchmarks.qwen_embedding import embed_texts as _embed, sha256_file as _sha256_file


MODEL_ID = "Qwen/Qwen3-Embedding-0.6B"
MODEL_REVISION = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
QUERY_INSTRUCTION = "Given a multi-hop question, retrieve all passages needed to answer it."


DATASET_ID = "StonyBrookNLP/MuSiQue-Ans"
DATASET_RELEASE = "musique_v1.0.zip / musique_ans_v1.0_dev.jsonl"
DATASET_SOURCE = "https://github.com/StonyBrookNLP/musique/blob/main/download_data.sh"
DATASET_LICENSE = "CC BY 4.0"
EXPECTED_ROWS = 2417


@contextlib.contextmanager
def _device_guard(device: str) -> Iterator[Any]:
    """CPU is a no-op; explicit CUDA holds canonical admission and the workstation safety envelope."""
    if not device.startswith("cuda"):
        yield None
        return
    from atlas.gpu_guard import GpuThermalGuard, cuda_admission

    with cuda_admission(device) as gpu_index:
        with GpuThermalGuard(
            gpu_index=gpu_index, max_temp_c=76.0, soft_temp_c=72.0, resume_temp_c=65.0,
            max_burst_seconds=90.0, require_ac=True,
            max_ram_gib=56.0, pace_ram_gib=52.0, resume_ram_gib=50.0,
        ) as guard:
            yield guard


def _prepare_records(path: Path) -> tuple[list[str], list[str], list[str], list[str], dict[str, Any]]:
    document_ids: list[str] = []
    document_texts: list[str] = []
    seen: set[str] = set()
    query_ids: list[str] = []
    query_texts: list[str] = []
    row_count = 0
    candidate_count_distribution: Counter[int] = Counter()
    total_candidate_rows = 0
    with path.open("r", encoding="utf-8") as source:
        for line in source:
            record = json.loads(line)
            row_count += 1
            query_id = str(record["id"])
            if query_id in query_ids:
                raise ValueError(f"duplicate query ID: {query_id}")
            query_ids.append(query_id)
            query_texts.append(str(record["question"]))
            paragraphs = record.get("paragraphs", [])
            if not paragraphs:
                raise ValueError("MuSiQue-Ans dev question has no candidate paragraphs")
            candidate_count_distribution[len(paragraphs)] += 1
            total_candidate_rows += len(paragraphs)
            for paragraph in paragraphs:
                text = f"{paragraph['title']}\n{paragraph['paragraph_text']}"
                document_id = hashlib.sha256(text.encode("utf-8")).hexdigest()
                if document_id not in seen:
                    seen.add(document_id)
                    document_ids.append(document_id)
                    document_texts.append(text)
    if row_count != EXPECTED_ROWS:
        raise ValueError(f"expected {EXPECTED_ROWS} MuSiQue-Ans dev rows, found {row_count}")
    manifest = {
        "dataset_id": DATASET_ID,
        "dataset_release": DATASET_RELEASE,
        "dataset_source": DATASET_SOURCE,
        "dataset_license": DATASET_LICENSE,
        "input_file": path.name,
        "input_file_sha256": _sha256_file(path),
        "input_file_bytes": path.stat().st_size,
        "questions": row_count,
        "candidate_paragraph_rows": total_candidate_rows,
        "candidate_paragraph_count_distribution": {
            str(count): frequency for count, frequency in sorted(candidate_count_distribution.items())
        },
        "unique_corpus_paragraphs": len(document_ids),
        "paragraph_deduplication": "SHA-256 of UTF-8 title + newline + paragraph_text",
        "embedding_uses_support_labels": False,
    }
    return document_ids, document_texts, query_ids, query_texts, manifest


def build_cache(
    input_path: Path,
    output_path: Path,
    *,
    device: str = "cpu",
    batch_size: int = 16,
    max_length: int = 8192,
) -> dict[str, Any]:
    if batch_size < 1 or max_length < 1:
        raise ValueError("batch_size and max_length must be positive")
    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    dataset_started = time.perf_counter()
    document_ids, document_texts, query_ids, query_texts, dataset_manifest = _prepare_records(input_path)
    dataset_manifest["prepare_seconds"] = time.perf_counter() - dataset_started
    try:
        import torch
        import transformers
        from transformers import AutoModel, AutoTokenizer
    except ImportError as exc:  # pragma: no cover - depends on optional CLI environment
        raise RuntimeError("MuSiQue embedding requires torch and transformers") from exc
    with _device_guard(device) as guard:
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested, but torch cannot access a CUDA device")
        if guard is not None:
            guard.checkpoint("before_model_load", force_poll=True)
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                MODEL_ID, revision=MODEL_REVISION, padding_side="left"
            )
            if tokenizer.pad_token_id is None:
                tokenizer.pad_token = tokenizer.eos_token
            if guard is not None:
                guard.pace()  # honor any latched pause (host RAM / thermal) before the model allocates
            dtype = torch.bfloat16 if device.startswith("cuda") and torch.cuda.is_bf16_supported() else torch.float16
            model = AutoModel.from_pretrained(
                MODEL_ID,
                revision=MODEL_REVISION,
                torch_dtype=dtype,
                attn_implementation="sdpa",
            ).to(device)
            model.eval()
            if guard is not None:
                torch.cuda.reset_peak_memory_stats()
                guard.checkpoint("after_model_load", force_poll=True)
                guard.pace()

            document_vectors, document_stats = _embed(
                document_texts,
                tokenizer=tokenizer,
                model=model,
                torch=torch,
                device=device,
                batch_size=batch_size,
                max_length=max_length,
                query_side=False,
                query_instruction=QUERY_INSTRUCTION,
                progress_label="unique MuSiQue passages",
                on_batch=guard.pace if guard is not None else None,
            )
            if guard is not None:
                guard.pace()
            query_vectors, query_stats = _embed(
                query_texts,
                tokenizer=tokenizer,
                model=model,
                torch=torch,
                device=device,
                batch_size=batch_size,
                max_length=max_length,
                query_side=True,
                query_instruction=QUERY_INSTRUCTION,
                progress_label="MuSiQue questions",
                on_batch=guard.pace if guard is not None else None,
            )
            model_commit_hash = getattr(model.config, "_commit_hash", None)
            gpu_name = torch.cuda.get_device_name(0) if guard is not None else None
            peak_cuda_bytes = int(torch.cuda.max_memory_allocated()) if guard is not None else 0
            if guard is not None:
                guard.checkpoint("after_embedding", force_poll=True)
        except BaseException as exc:
            model = None
            traceback.clear_frames(exc.__traceback__)
            gc.collect()
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
            raise
        finally:
            model = None
            gc.collect()
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
    if document_vectors.shape != (len(document_ids), 1024):
        raise ValueError("unexpected MuSiQue document embedding shape")
    if query_vectors.shape != (len(query_ids), 1024):
        raise ValueError("unexpected MuSiQue query embedding shape")
    if not np.isfinite(document_vectors).all() or not np.isfinite(query_vectors).all():
        raise ValueError("embedding output contains non-finite values")

    manifest: dict[str, Any] = {
        "schema": "musique-qwen-embedding-cache-v1",
        **dataset_manifest,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "model_commit_hash": model_commit_hash,
        "query_instruction": QUERY_INSTRUCTION,
        "document_instruction": None,
        "pooling": "last non-padding token; L2-normalized",
        "max_length_tokens": max_length,
        "batch_size": batch_size,
        "dtype": str(dtype),
        "device": device,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda_runtime": torch.version.cuda,
        "gpu": gpu_name,
        "peak_cuda_bytes": peak_cuda_bytes,
        "encoding": {"documents": document_stats, "queries": query_stats},
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        document_ids=np.asarray(document_ids),
        query_ids=np.asarray(query_ids),
        document_vectors=document_vectors,
        query_vectors=query_vectors,
        manifest_json=np.asarray(json.dumps(manifest, sort_keys=True)),
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    print(f"wrote {output_path}")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=8192)
    args = parser.parse_args()
    build_cache(
        args.input,
        args.output,
        device=args.device,
        batch_size=args.batch_size,
        max_length=args.max_length,
    )


if __name__ == "__main__":
    main()
