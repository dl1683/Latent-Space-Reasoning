"""Optional-dependency-free Qwen pooling helpers shared by cache builders."""

from __future__ import annotations

from collections.abc import Callable
import hashlib
from pathlib import Path
import time
from typing import Any

import numpy as np


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def embed_texts(
    texts: list[str],
    *,
    tokenizer: Any,
    model: Any,
    torch: Any,
    device: str,
    batch_size: int,
    max_length: int,
    query_side: bool,
    query_instruction: str,
    progress_label: str,
    on_batch: Callable[[], None] | None = None,
) -> tuple[np.ndarray, dict[str, int | float]]:
    task_prefix = f"Instruct: {query_instruction}\nQuery:"
    inputs = [f"{task_prefix} {text}" for text in texts] if query_side else texts
    vectors: list[np.ndarray] = []
    truncated = 0
    maximum_untruncated_length = 0
    started = time.perf_counter()
    try:
        for start in range(0, len(inputs), batch_size):
            batch = inputs[start : start + batch_size]
            raw_tokens = tokenizer(batch, add_special_tokens=True, truncation=False)["input_ids"]
            raw_lengths = [len(row) for row in raw_tokens]
            truncated += sum(length > max_length for length in raw_lengths)
            maximum_untruncated_length = max(maximum_untruncated_length, max(raw_lengths, default=0))
            encoded = tokenizer(
                batch,
                add_special_tokens=True,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            encoded = {name: tensor.to(device) for name, tensor in encoded.items()}
            with torch.inference_mode():
                hidden = model(**encoded).last_hidden_state
                pooled = hidden[:, -1, :]
                pooled = torch.nn.functional.normalize(pooled.float(), p=2, dim=-1)
            vectors.append(pooled.cpu().numpy().astype(np.float32, copy=False))
            finished = min(start + len(batch), len(inputs))
            if finished == len(inputs) or finished % max(batch_size * 32, 1) == 0:
                print(f"{progress_label}: {finished}/{len(inputs)}", flush=True)
            if on_batch is not None:
                on_batch()
    finally:
        # A live exception traceback must not retain the model or batch tensors through GPU admission release.
        model = encoded = hidden = pooled = None
        on_batch = None
    result = np.concatenate(vectors, axis=0) if vectors else np.empty((0, 0), dtype=np.float32)
    return result, {
        "items": len(inputs),
        "truncated_items": truncated,
        "max_untruncated_tokens": maximum_untruncated_length,
        "seconds": time.perf_counter() - started,
    }
