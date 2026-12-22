"""Build Qwen vectors for the complete MuSiQue train-split paragraph corpus.

The encoder reads paragraph title/text only. It does not use support labels or
questions to choose, order, or encode corpus rows.
"""

from __future__ import annotations

import argparse
from collections import Counter
import gc
import hashlib
import json
from pathlib import Path
import time
import traceback
from typing import Any

import numpy as np

from atlas.benchmarks.embed_musique import (
    DATASET_ID,
    MODEL_ID,
    MODEL_REVISION,
    QUERY_INSTRUCTION,
    _device_guard,
)
from atlas.benchmarks.qwen_embedding import embed_texts as _embed, sha256_file as _sha256_file


EXPECTED_QUESTIONS = 19938
EXPECTED_CANDIDATE_ROWS = 398724
EXPECTED_UNIQUE_DOCUMENTS = 84559


def _prepare_train_corpus(path: Path) -> tuple[list[str], list[str], dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    document_ids: list[str] = []
    document_texts: list[str] = []
    seen: set[str] = set()
    candidate_counts: Counter[int] = Counter()
    questions = candidate_rows = 0
    started = time.perf_counter()
    with path.open("r", encoding="utf-8") as source:
        for line in source:
            record = json.loads(line)
            questions += 1
            paragraphs = record.get("paragraphs", [])
            candidate_counts[len(paragraphs)] += 1
            candidate_rows += len(paragraphs)
            for paragraph in paragraphs:
                text = f"{paragraph['title']}\n{paragraph['paragraph_text']}"
                document_id = hashlib.sha256(text.encode("utf-8")).hexdigest()
                if document_id not in seen:
                    seen.add(document_id)
                    document_ids.append(document_id)
                    document_texts.append(text)
    if questions != EXPECTED_QUESTIONS:
        raise ValueError(f"expected {EXPECTED_QUESTIONS} train questions, found {questions}")
    if candidate_rows != EXPECTED_CANDIDATE_ROWS:
        raise ValueError(f"expected {EXPECTED_CANDIDATE_ROWS} candidate rows, found {candidate_rows}")
    if len(document_ids) != EXPECTED_UNIQUE_DOCUMENTS:
        raise ValueError(f"expected {EXPECTED_UNIQUE_DOCUMENTS} unique paragraphs, found {len(document_ids)}")
    source_sha256 = _sha256_file(path)
    metadata = {
        "dataset_id": DATASET_ID,
        "dataset_split": "train",
        "input_file": path.name,
        "input_file_bytes": path.stat().st_size,
        "input_file_sha256": source_sha256,
        "questions": questions,
        "candidate_paragraph_rows": candidate_rows,
        "unique_corpus_paragraphs": len(document_ids),
        "candidate_paragraph_count_distribution": {
            str(count): frequency for count, frequency in sorted(candidate_counts.items())
        },
        "document_identity": "sha256(UTF-8 title + newline + paragraph_text)",
        "embedding_uses_question_or_support_labels": False,
        "prepare_seconds": time.perf_counter() - started,
    }
    return document_ids, document_texts, metadata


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
    document_ids, document_texts, source_metadata = _prepare_train_corpus(input_path)
    try:
        import torch
        import transformers
        from transformers import AutoModel, AutoTokenizer
    except ImportError as exc:  # pragma: no cover - optional CUDA CLI dependencies
        raise RuntimeError("MuSiQue train-corpus embedding requires torch and transformers") from exc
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
            document_vectors, encoding = _embed(
                document_texts,
                tokenizer=tokenizer,
                model=model,
                torch=torch,
                device=device,
                batch_size=batch_size,
                max_length=max_length,
                query_side=False,
                query_instruction=QUERY_INSTRUCTION,
                progress_label="unique MuSiQue train passages",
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
        raise ValueError("unexpected MuSiQue train-corpus embedding shape")
    if not np.isfinite(document_vectors).all():
        raise ValueError("embedding output contains non-finite values")

    manifest: dict[str, Any] = {
        "schema": "musique-train-corpus-qwen-cache-v1",
        **source_metadata,
        "dataset_revision": (
            "musique_v1.0.zip / musique_ans_v1.0_train.jsonl;"
            f"source_sha256={source_metadata['input_file_sha256']}"
        ),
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
        "encoding": encoding,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        document_ids=np.asarray(document_ids),
        document_vectors=document_vectors,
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
