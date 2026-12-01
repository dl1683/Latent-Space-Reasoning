"""Pinned offline encoders matching precompute/MANIFEST.json (CPU-first, GPU optional)."""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import defaultdict
import os
from pathlib import Path
from threading import Lock
from typing import Any, Callable, Sequence

import numpy as np

from .safety import checked_path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

HUB_ROOT = Path.home() / ".cache" / "huggingface" / "hub"

# Exact model revisions and pooling parameters pinned in precompute/MANIFEST.json.
ENCODER_SPECS: dict[str, dict[str, Any]] = {
    "bge_isolated": {
        "name": "bge_isolated",
        "model": "bge",
        "mode": "isolated",
        "repo": "BAAI/bge-small-en-v1.5",
        "revision": "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
        "code_revision": None,
        "doc_prefix": "",
        "query_prefix": "Represent this sentence for searching relevant passages: ",
        "pooling": "cls",
        "max_length": 256,
        "dim": 384,
    },
    "nomic_isolated": {
        "name": "nomic_isolated",
        "model": "nomic",
        "mode": "isolated",
        "repo": "nomic-ai/nomic-embed-text-v1.5",
        "revision": "e9b6763023c676ca8431644204f50c2b100d9aab",
        "code_revision": "7710840340a098cfb869c4f65e87cf2b1b70caca",
        "doc_prefix": "search_document: ",
        "query_prefix": "search_query: ",
        "pooling": "mean",
        "max_length": 256,
        "dim": 768,
    },
    "nomic_late": {
        "name": "nomic_late",
        "model": "nomic",
        "mode": "late",
        "repo": "nomic-ai/nomic-embed-text-v1.5",
        "revision": "e9b6763023c676ca8431644204f50c2b100d9aab",
        "code_revision": "7710840340a098cfb869c4f65e87cf2b1b70caca",
        "doc_prefix": "search_document: ",
        "query_prefix": "search_query: ",
        "pooling": "late_span_mean",
        "max_length": 256,
        "max_positions": 2048,
        "dim": 768,
    },
}


def local_snapshot_path(encoder_name: str) -> Path:
    spec = ENCODER_SPECS[encoder_name]
    repo_dir = "models--" + spec["repo"].replace("/", "--")
    return checked_path(HUB_ROOT / repo_dir / "snapshots" / spec["revision"], must_exist=True)


def l2_normalize_np(arr: np.ndarray, *, allow_zero: bool = False) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    if not np.isfinite(arr).all():
        raise ValueError("Non-finite values in embedding array")
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        if norm <= 1e-12:
            if allow_zero:
                return np.zeros_like(arr)
            raise ValueError("Degenerate zero-norm embedding vector")
        return arr / norm
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    if not allow_zero and bool((norms <= 1e-12).any()):
        raise ValueError("Degenerate zero-norm row in embedding batch")
    return arr / np.maximum(norms, 1e-12)


class BaseEncoder:
    """Minimal encoder interface for Atlas build, query, and update."""

    name: str
    dim: int

    def encode_queries(self, queries: Sequence[str]) -> np.ndarray:
        raise NotImplementedError

    def encode_units(self, texts: Sequence[str]) -> np.ndarray:
        raise NotImplementedError

    def encode_late_document(self, text: str, spans: Sequence[tuple[int, int]]) -> np.ndarray:
        raise NotImplementedError(f"Encoder {self.name!r} does not implement contextual late-chunk encoding")


class CallableEncoder(BaseEncoder):
    """Wraps a user-supplied embedding callable (e.g., for fast unit tests or e2e0 GPU reuse)."""

    def __init__(
        self,
        fn: Callable[[Sequence[str], bool], np.ndarray] | Callable[[str], np.ndarray],
        *,
        dim: int,
        name: str = "custom",
        batch_mode: bool = True,
    ) -> None:
        self.fn = fn
        self.dim = int(dim)
        self.name = name
        self.batch_mode = batch_mode

    def _call(self, texts: Sequence[str], is_query: bool) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        if self.batch_mode:
            out = np.asarray(self.fn(list(texts), is_query), dtype=np.float32)  # type: ignore[arg-type]
        else:
            out = np.stack([np.asarray(self.fn(t), dtype=np.float32).reshape(-1) for t in texts], axis=0)  # type: ignore[arg-type]
        if out.ndim == 1:
            out = out[None, :]
        if out.shape != (len(texts), self.dim):
            raise ValueError(f"Encoder {self.name} returned shape {out.shape}, expected ({len(texts)}, {self.dim})")
        return l2_normalize_np(out)

    def encode_queries(self, queries: Sequence[str]) -> np.ndarray:
        return self._call(queries, True)

    def encode_units(self, texts: Sequence[str]) -> np.ndarray:
        return self._call(texts, False)


_LOADED_MODELS: dict[tuple[str, str], tuple[Any, Any]] = {}
_LOAD_LOCK = Lock()


def _load_hf_model(model_key: str, device: str) -> tuple[Any, Any]:
    cache_key = (model_key, device)
    with _LOAD_LOCK:
        cached = _LOADED_MODELS.get(cache_key)
        if cached is not None:
            return cached
        import torch
        from transformers import AutoModel, AutoTokenizer

        torch.set_num_threads(4)
        enc_name = "bge_isolated" if model_key == "bge" else "nomic_isolated"
        spec = ENCODER_SPECS[enc_name]
        snap = local_snapshot_path(enc_name)
        tok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
        tok.padding_side = "right"
        model_kwargs: dict[str, Any] = {"local_files_only": True}
        if spec.get("code_revision"):
            model_kwargs["trust_remote_code"] = True
            model_kwargs["code_revision"] = spec["code_revision"]
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        model = AutoModel.from_pretrained(str(snap), dtype=dtype, **model_kwargs)
        model.eval().to(device)
        _LOADED_MODELS[cache_key] = (tok, model)
        return tok, model


class LocalHFEncoder(BaseEncoder):
    """Offline HuggingFace encoder pinned to the exact revisions in precompute/MANIFEST.json."""

    def __init__(self, encoder_name: str = "bge_isolated", *, device: str = "cpu", batch_size: int = 64) -> None:
        if encoder_name not in ENCODER_SPECS:
            raise ValueError(f"Unknown encoder {encoder_name!r}; expected one of {sorted(ENCODER_SPECS)}")
        self.spec = ENCODER_SPECS[encoder_name]
        self.name = encoder_name
        self.dim = int(self.spec["dim"])
        self.device = device
        self.batch_size = max(1, int(batch_size))
        self._tok: Any = None
        self._model: Any = None
        self._lock = Lock()
        self._query_cache: dict[str, np.ndarray] = {}

    def _ensure_loaded(self) -> tuple[Any, Any]:
        if self._tok is None or self._model is None:
            self._tok, self._model = _load_hf_model(self.spec["model"], self.device)
        return self._tok, self._model

    def _encode_batch(self, texts: Sequence[str], prefix: str) -> np.ndarray:
        import torch

        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        tok, model = self._ensure_loaded()
        outputs = np.empty((len(texts), self.dim), dtype=np.float32)
        prefixed = [prefix + t for t in texts]
        max_len = int(self.spec["max_length"])
        pooling = self.spec["pooling"]
        with self._lock, torch.inference_mode():
            for start in range(0, len(prefixed), self.batch_size):
                chunk = prefixed[start : start + self.batch_size]
                batch = tok(
                    chunk,
                    padding=True,
                    truncation=True,
                    max_length=max_len,
                    return_tensors="pt",
                )
                batch = {k: v.to(self.device) for k, v in batch.items()}
                hidden = model(**batch).last_hidden_state
                if pooling == "cls":
                    vec = hidden[:, 0].float()
                else:
                    mask = batch["attention_mask"].unsqueeze(-1).float()
                    vec = (hidden.float() * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
                vec = vec / vec.norm(dim=1, keepdim=True).clamp_min(1e-12)
                outputs[start : start + len(chunk)] = vec.cpu().numpy()
        return outputs

    def encode_queries(self, queries: Sequence[str]) -> np.ndarray:
        if not queries:
            return np.zeros((0, self.dim), dtype=np.float32)
        missing = [q for q in dict.fromkeys(queries) if q not in self._query_cache]
        if missing:
            vecs = self._encode_batch(missing, self.spec["query_prefix"])
            for q, v in zip(missing, vecs, strict=True):
                self._query_cache[q] = v
        return np.stack([self._query_cache[q] for q in queries], axis=0)

    def encode_units(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode_batch(texts, self.spec["doc_prefix"])

    def encode_late_document(self, text: str, spans: Sequence[tuple[int, int]]) -> np.ndarray:
        """Document-windowed late span-mean pooling matching precompute.py / p10.py."""
        import torch

        if not spans:
            return np.zeros((0, self.dim), dtype=np.float32)
        if self.spec["model"] != "nomic":
            raise ValueError(
                f"Contextual late-chunk encoding is supported only for Nomic encoders, not {self.name!r}"
            )
        tok, model = self._ensure_loaded()
        prefix_ids = tok(self.spec["doc_prefix"], add_special_tokens=False)["input_ids"]
        max_pos = int(self.spec.get("max_positions", 2048))
        usable = max_pos - len(prefix_ids) - 2
        halo = usable // 8
        core = usable - 2 * halo
        encoded = tok(text, add_special_tokens=False, return_offsets_mapping=True, verbose=False)
        token_ids = encoded["input_ids"]
        offsets = encoded["offset_mapping"]
        if not token_ids:
            return self.encode_units([text[s:e] for s, e in spans])
        starts = [o[0] for o in offsets]
        ends = [o[1] for o in offsets]
        core_size = len(token_ids) if len(token_ids) <= usable else core

        pieces: dict[int, list[tuple[int, int, int]]] = defaultdict(list)
        fallback_indices: list[int] = []
        for idx, (char_s, char_e) in enumerate(spans):
            a = bisect_right(ends, char_s)
            b = bisect_left(starts, char_e)
            if a >= b:
                fallback_indices.append(idx)
                continue
            for w_start in range((a // core_size) * core_size, b, core_size):
                pieces[w_start].append((idx, max(a, w_start), min(b, w_start + core_size)))

        sums = np.zeros((len(spans), self.dim), dtype=np.float32)
        counts = np.zeros(len(spans), dtype=np.int32)
        with self._lock, torch.inference_mode():
            for w_start, items in sorted(pieces.items()):
                lo = max(w_start - halo, 0)
                hi = min(len(token_ids), w_start + core_size + halo)
                ids = [tok.cls_token_id, *prefix_ids, *token_ids[lo:hi], tok.sep_token_id]
                shift = 1 + len(prefix_ids) - lo
                input_ids = torch.tensor([ids], dtype=torch.long, device=self.device)
                attn = torch.ones_like(input_ids)
                hidden = model(input_ids=input_ids, attention_mask=attn).last_hidden_state[0].float().cpu().numpy()
                for idx, a, b in items:
                    tok_slice = hidden[a + shift : b + shift]
                    if len(tok_slice):
                        sums[idx] += tok_slice.sum(axis=0)
                        counts[idx] += len(tok_slice)

        out = np.zeros((len(spans), self.dim), dtype=np.float32)
        valid = counts > 0
        if valid.any():
            out[valid] = l2_normalize_np(sums[valid] / counts[valid, None])
        need_fb = [i for i in range(len(spans)) if not valid[i]]
        if need_fb:
            out[need_fb] = self.encode_units([text[spans[i][0] : spans[i][1]] for i in need_fb])
        return out


def make_encoder(
    encoder_name: str = "bge_isolated",
    *,
    device: str = "cpu",
    custom_encoder: BaseEncoder | Callable | None = None,
    dim: int | None = None,
) -> BaseEncoder:
    if isinstance(custom_encoder, BaseEncoder):
        if dim is not None and int(custom_encoder.dim) != int(dim):
            raise ValueError(f"Custom encoder dim={custom_encoder.dim} does not match expected dim={dim}")
        return custom_encoder
    if callable(custom_encoder):
        if dim is None:
            raise ValueError("dim must be provided when supplying a callable custom_encoder")
        return CallableEncoder(custom_encoder, dim=dim, name=encoder_name)
    enc = LocalHFEncoder(encoder_name, device=device)
    if dim is not None and enc.dim != int(dim):
        raise ValueError(f"Encoder {encoder_name!r} dim={enc.dim} does not match expected dim={dim}")
    return enc
