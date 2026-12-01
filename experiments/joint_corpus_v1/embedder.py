"""Local Qwen3 embedding boundary for the joint-corpus prototype."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import time

import numpy as np
import torch
import torch.nn.functional as F

from experiments.joint_corpus_v1.joint_corpus import QUERY_INSTRUCTION, CorpusChunk


def fingerprint_tokenizer(tokenizer: object) -> str:
    """Hash the active vocabulary and settings used by a fast HF tokenizer."""
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None or not hasattr(tokenizer, "get_vocab"):
        raise TypeError("a fast tokenizer with an inspectable vocabulary is required")
    backend_state = json.loads(backend.to_str())
    # FastTokenizers mutates these fields to reflect the most recent call to
    # tokenizer(..., padding=..., truncation=...). They are call settings, not
    # part of the saved tokenizer identity; hashing them made the fingerprint
    # change after the first encode.
    if isinstance(backend_state, dict):
        backend_state["padding"] = None
        backend_state["truncation"] = None
    stable_backend_json = json.dumps(
        backend_state, ensure_ascii=False, separators=(",", ":")
    )
    payload = {
        "backend": stable_backend_json,
        "vocabulary": sorted(tokenizer.get_vocab().items()),
        "special_tokens": {key: str(value) for key, value in
                           sorted(getattr(tokenizer, "special_tokens_map", {}).items())},
        "model_max_length": getattr(tokenizer, "model_max_length", None),
        "padding_side": getattr(tokenizer, "padding_side", None),
        "truncation_side": getattr(tokenizer, "truncation_side", None),
    }
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return f"sha256:{hashlib.sha256(canonical.encode('utf-8')).hexdigest()}"


class Qwen3TextEmbedder:
    """Frozen general-purpose text encoder used only at corpus-write/query time."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        device: str = "cuda",
        batch_size: int = 8,
        max_length: int = 384,
        local_files_only: bool = True,
        gpu_temperature_guard: bool = True,
        temperature_limit_c: int = 82,
        cooldown_start_c: int = 76,
        cooldown_target_c: int = 72,
    ) -> None:
        if batch_size <= 0 or max_length <= 0:
            raise ValueError("batch_size and max_length must be positive")
        from transformers import AutoModel, AutoTokenizer

        self.model_path = str(Path(model_path).resolve())
        self.device = torch.device(device)
        self.batch_size = batch_size
        self.max_length = max_length
        self.gpu_temperature_guard = gpu_temperature_guard
        self.temperature_limit_c = temperature_limit_c
        self.cooldown_start_c = cooldown_start_c
        self.cooldown_target_c = cooldown_target_c
        self.temperature_checks = 0
        self.cooldown_seconds = 0.0
        self.maximum_temperature_c: int | None = None
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path,
            local_files_only=local_files_only,
            trust_remote_code=False,
            use_fast=True,
        )
        self.tokenizer.padding_side = "right"
        dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self.model = AutoModel.from_pretrained(
            self.model_path,
            local_files_only=local_files_only,
            trust_remote_code=False,
            dtype=dtype,
            attn_implementation="sdpa",
        ).to(self.device).eval()
        self.width = int(self.model.config.hidden_size)
        self.model_id = self.model.config._name_or_path
        self.token_positions_processed = 0

    def _gpu_temperature(self) -> int | None:
        if not self.gpu_temperature_guard or self.device.type != "cuda":
            return None
        try:
            result = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=temperature.gpu",
                    "--format=csv,noheader,nounits",
                ],
                check=False,
                capture_output=True,
                text=True,
                timeout=5,
            )
            value = result.stdout.strip().splitlines()[0].strip()
            if result.returncode != 0 or not value.isdigit():
                return None
            temperature = int(value)
            self.temperature_checks += 1
            if self.maximum_temperature_c is None:
                self.maximum_temperature_c = temperature
            else:
                self.maximum_temperature_c = max(self.maximum_temperature_c, temperature)
            return temperature
        except (OSError, IndexError, subprocess.TimeoutExpired):
            return None

    def _cool_if_needed(self) -> None:
        temperature = self._gpu_temperature()
        if temperature is None:
            return
        if temperature >= self.temperature_limit_c:
            raise RuntimeError(
                f"GPU reached the configured {self.temperature_limit_c} C stop guard"
            )
        if temperature < self.cooldown_start_c:
            return
        waited = 0.0
        while temperature > self.cooldown_target_c:
            start = time.perf_counter()
            time.sleep(2.0)
            elapsed = time.perf_counter() - start
            self.cooldown_seconds += elapsed
            waited += elapsed
            if waited >= 60.0:
                raise RuntimeError("GPU did not cool below the configured target within 60 seconds")
            temperature = self._gpu_temperature()
            if temperature is None:
                return
            if temperature >= self.temperature_limit_c:
                raise RuntimeError(
                    f"GPU reached the configured {self.temperature_limit_c} C stop guard"
                )

    @staticmethod
    def query_text(text: str) -> str:
        return f"Instruct: {QUERY_INSTRUCTION}\nQuery:{text}"

    @torch.inference_mode()
    def encode(
        self,
        texts: list[str],
        *,
        query: bool = False,
        progress=None,
    ) -> np.ndarray:
        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("all encoded texts must be nonempty strings")
        if not texts:
            return np.zeros((0, self.width), dtype=np.float32)
        rows = []
        for batch_index, start in enumerate(range(0, len(texts), self.batch_size), start=1):
            batch = texts[start : start + self.batch_size]
            if query:
                batch = [self.query_text(text) for text in batch]
            tokens = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            tokens = {key: value.to(self.device) for key, value in tokens.items()}
            self.token_positions_processed += int(tokens["attention_mask"].sum().item())
            output = self.model(**tokens, use_cache=False, return_dict=True)
            lengths = tokens["attention_mask"].sum(dim=-1) - 1
            indices = torch.arange(len(batch), device=self.device)
            vectors = output.last_hidden_state[indices, lengths].float()
            vectors = F.normalize(vectors, dim=-1)
            rows.append(vectors.to("cpu", dtype=torch.float32).numpy())
            if progress is not None:
                progress(min(start + len(batch), len(texts)), len(texts))
            if batch_index % 4 == 0:
                self._cool_if_needed()
        return np.concatenate(rows, axis=0)


def chunk_documents(
    records: list[dict],
    tokenizer,
    *,
    chunk_tokens: int = 320,
    overlap_tokens: int = 48,
) -> list[CorpusChunk]:
    """Split long sources into overlapping token spans with exact character links."""
    if chunk_tokens <= 0 or not 0 <= overlap_tokens < chunk_tokens:
        raise ValueError("overlap must be nonnegative and smaller than chunk_tokens")
    chunks = []
    for record in records:
        source_id = str(record.get("source_id", record.get("id", "")))
        text = str(record.get("text", ""))
        if not source_id or not text.strip():
            raise ValueError("each source needs an ID and nonempty text")
        encoded = tokenizer(
            text,
            add_special_tokens=False,
            truncation=False,
            return_offsets_mapping=True,
        )
        offsets = [(int(a), int(b)) for a, b in encoded["offset_mapping"] if b > a]
        if not offsets:
            raise ValueError(f"source {source_id} produced no text-token spans")
        start = 0
        ordinal = 0
        while start < len(offsets):
            stop = min(start + chunk_tokens, len(offsets))
            char_start = offsets[start][0]
            char_end = offsets[stop - 1][1]
            body = text[char_start:char_end]
            if body.strip():
                chunks.append(
                    CorpusChunk(
                        chunk_id=f"{source_id}::chunk:{ordinal:05d}",
                        source_id=source_id,
                        text=body,
                        source_uri=record.get("source_uri", record.get("uri")),
                        revision=record.get("revision"),
                        start_char=char_start,
                        end_char=char_end,
                    )
                )
            if stop == len(offsets):
                break
            start = stop - overlap_tokens
            ordinal += 1
    if not chunks:
        raise ValueError("chunking produced an empty corpus")
    return chunks
