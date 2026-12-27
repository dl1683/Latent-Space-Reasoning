"""Pluggable local encoders for the Latent Atlas (zero cloud calls).

Supports:
  - HashingEncoder: zero-dependency fast CPU encoder for unit tests / offline fallback.
  - LocalTransformerEncoder: offline HF transformer encoder (e.g. nomic-embed-text-v1.5,
    bge-small-en-v1.5, Qwen3-Embedding-0.6B, harrier-oss-v1-0.6b) with optional
    Matryoshka/orthogonal projection to target dimension d (default 256) and sub-span
    multivector codes E_i.
  - OnnxCpuEncoder: torch-free ONNX Runtime CPU encoder (CLS pooling + optional seeded QR
    projection), artifact-bound model_id.

`validate_encoder_for_snapshot` is the ONE encoder/snapshot compatibility rule every entry point
(Atlas init/load/refresh/maintain, CLI, MCP) applies.
"""
from __future__ import annotations

from dataclasses import dataclass
import functools
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import sys
import threading
from typing import Any, Callable, Mapping, Protocol, Sequence

import numpy as np

from ._moonshine import _safe_local_path
from .chunk import _STOPWORDS_V1, subspan_texts, tokenize_generic

_CAMEL_PIECE_RE = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|[0-9]+")


class Encoder(Protocol):
    """Minimal local encoder contract."""

    @property
    def dim(self) -> int: ...

    @property
    def model_id(self) -> str: ...

    def encode_units(
        self, texts: Sequence[str], *, max_subspans: int = 4
    ) -> tuple[np.ndarray, list[np.ndarray]]:
        """Return (routing_vecs [N, d] unit-norm fp32, multivecs list of [m_i, d] unit-norm fp32)."""
        ...

    def encode_queries(self, queries: Sequence[str]) -> np.ndarray:
        """Return query vectors [Q, d] unit-norm fp32."""
        ...


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return (x / np.maximum(norms, 1e-12)).astype(np.float32, copy=False)


QR_PROJECTION_SEED = 20261202  # legacy deterministic orthogonal projection seed (never change)
BGE_DOC_PREFIX = ""
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def qr_projection(native_dim: int, dim: int, seed: int = QR_PROJECTION_SEED) -> np.ndarray:
    """Deterministic `(native_dim, dim)` orthonormal-column projection (the legacy BGE-256 recipe)."""
    rng = np.random.default_rng(seed)
    mat = rng.standard_normal((native_dim, dim)).astype(np.float32)
    q, _ = np.linalg.qr(mat)
    return q[:, :dim].astype(np.float32)


def _hf_slug(path: Path) -> str:
    """Readable HF repo slug (e.g. `BAAI--bge-small-en-v1.5@<rev12>`) for `.../snapshots/<rev>` paths."""
    parts = path.parts
    if len(parts) >= 3 and parts[-2] == "snapshots" and parts[-3].startswith("models--"):
        return f"{parts[-3][len('models--'):]}@{path.name[:12]}"
    return path.name


def _encode_units_with(
    encode_docs: Any, texts: Sequence[str], max_subspans: int, dim: int
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Shared routing + sub-span multivector plan for transformer-style encoders.

    `encode_docs(list[str]) -> [N, dim]` must return rows in input order."""
    routing = encode_docs(list(texts))
    if max_subspans <= 1:
        return routing, [routing[i : i + 1] for i in range(len(texts))]
    flat_subs: list[str] = []
    plan: list[tuple[bool, int]] = []  # (reuse_routing, count)
    for t in texts:
        subs = subspan_texts(t, max_subspans=max_subspans)
        if len(subs) == 1 and subs[0] == t:
            plan.append((True, 1))
        else:
            flat_subs.extend(subs)
            plan.append((False, len(subs)))
    sub_vecs = encode_docs(flat_subs) if flat_subs else np.zeros((0, dim), dtype=np.float32)
    multivecs: list[np.ndarray] = []
    pos = 0
    for idx, (reuse_routing, c) in enumerate(plan):
        if reuse_routing:
            multivecs.append(routing[idx : idx + 1])
        else:
            multivecs.append(sub_vecs[pos : pos + c])
            pos += c
    return routing, multivecs


def _is_strict_encoder(encoder: Any, encoder_id: str) -> bool:
    """Versioned-profile and artifact-bound (ONNX) encoders never accept a blank on-disk id."""
    return (
        getattr(encoder, "profile", None) is not None
        or is_versioned_encoder_id(encoder_id)
        or encoder_id.startswith("onnx:")
    )


def validate_encoder_for_snapshot(
    snapshot_encoder_id: str | None,
    snapshot_dim: int | None,
    encoder: Any,
    *,
    allow_legacy_readonly: bool = True,
    for_write: bool = False,
) -> None:
    """THE encoder/snapshot compatibility rule (fail-closed `ValueError`).

    Exact `model_id` + `dim` match is the default. Explicit exceptions only:
      * encoderless readers (`encoder is None` or `encoder.is_no_encoder`): read-only;
      * read-only (`for_write=False` and `allow_legacy_readonly`): a pre-seed legacy `hash-v1`
        snapshot served by any `hash-v1:` encoder, or a blank on-disk id served by a non-strict
        encoder.
    Writes (`for_write=True`) always require the exact id: two same-width encoders (or two
    `hash-v1` seeds) can never write into one lineage.
    `snapshot_dim=None` checks the id only (e.g. a manifest identity read before the arrays load).
    """
    if encoder is None or getattr(encoder, "is_no_encoder", False):
        if for_write:
            raise ValueError(
                "encoderless (BM25-only) reader cannot encode or write a snapshot (fail-closed)"
            )
        return
    sid = "" if snapshot_encoder_id is None else str(snapshot_encoder_id)
    eid = str(encoder.model_id)
    readonly_ok = allow_legacy_readonly and not for_write
    id_ok = (
        sid == eid
        or (readonly_ok and sid == "hash-v1" and eid.startswith("hash-v1:"))
        or (readonly_ok and not sid and not _is_strict_encoder(encoder, eid))
    )
    if not id_ok:
        mode = "write" if for_write else "read"
        raise ValueError(f"Snapshot encoder_id {sid!r} != encoder {eid!r} ({mode}; fail-closed)")
    if snapshot_dim is not None and int(snapshot_dim) != int(encoder.dim):
        raise ValueError(f"Snapshot dim={int(snapshot_dim)} != attached encoder dim={int(encoder.dim)} (fail-closed)")


# Sentence-Transformers pooling metadata (1_Pooling/config.json) -> our supported pooling names.
_POOLING_MODE_STR = {"lasttoken": "last_token", "last_token": "last_token", "cls": "cls", "mean": "mean"}
_POOLING_BOOL_KEYS = (
    "pooling_mode_lasttoken",
    "pooling_mode_cls_token",
    "pooling_mode_mean_tokens",
    "pooling_mode_max_tokens",
    "pooling_mode_mean_sqrt_len_tokens",
    "pooling_mode_weightedmean_tokens",
)
_POOLING_BOOL_SUPPORTED = {
    "pooling_mode_lasttoken": "last_token",
    "pooling_mode_cls_token": "cls",
    "pooling_mode_mean_tokens": "mean",
}
_QUERY_PROMPT_KEYS = ("web_search_query", "query", "Retrieval-query")
_DOC_PROMPT_KEYS = ("document", "Retrieval-document", "Document")


def _read_json_dict(path: Path) -> dict[str, Any] | None:
    """Parsed JSON object at `path`, or None if missing, unreadable, malformed, or not a dict."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _detect_pooling_from_config(model_path: Path) -> str | None:
    """Pooling declared by `<model_path>/1_Pooling/config.json`, or None if absent/undeclared.

    Raises ValueError for an unsupported mode or several enabled modes (never silently
    mean-pools a concatenated or unsupported pooling head).
    """
    cfg = _read_json_dict(Path(model_path) / "1_Pooling" / "config.json")
    if cfg is None:
        return None
    if "pooling_mode" in cfg:
        mode = cfg["pooling_mode"]
        if not isinstance(mode, str) or mode not in _POOLING_MODE_STR:
            raise ValueError(f"Unsupported pooling_mode={mode!r} in {model_path}/1_Pooling/config.json")
        return _POOLING_MODE_STR[mode]
    enabled = [k for k in _POOLING_BOOL_KEYS if isinstance(cfg.get(k), bool) and cfg[k] is True]
    if not enabled:
        return None
    if len(enabled) > 1:
        raise ValueError(f"Multiple pooling modes enabled {enabled} in {model_path}/1_Pooling/config.json")
    if enabled[0] not in _POOLING_BOOL_SUPPORTED:
        raise ValueError(f"Unsupported pooling mode {enabled[0]!r} in {model_path}/1_Pooling/config.json")
    return _POOLING_BOOL_SUPPORTED[enabled[0]]


def resolve_encoder_prompts(model_path: Path) -> tuple[str, str]:
    """(query_prefix, doc_prefix) from `config_sentence_transformers.json` prompts, verbatim.

    First string-valued key wins (exact whitespace and explicit "" preserved); ("", "") when
    the file is missing or `prompts` is absent / not a mapping.
    """
    cfg = _read_json_dict(Path(model_path) / "config_sentence_transformers.json")
    prompts = cfg.get("prompts") if cfg is not None else None
    if not isinstance(prompts, dict):
        return "", ""

    def _first(keys: tuple[str, ...]) -> str:
        for k in keys:
            if k in prompts and isinstance(prompts[k], str):
                return prompts[k]
        return ""

    return _first(_QUERY_PROMPT_KEYS), _first(_DOC_PROMPT_KEYS)


@functools.lru_cache(maxsize=65_536)
def _hash_token_contributions(token: str, dim: int, seed: int, version: int) -> tuple[tuple[int, float], ...]:
    """Ordered sparse updates for one token; collisions remain separate so cached accumulation is bit-identical."""
    digest = hashlib.blake2b(f"{seed}:{token}".encode("utf-8"), digest_size=8).digest()
    value = int.from_bytes(digest, "little")
    contributions = [(value % dim, 1.0 if ((value >> 16) & 1) else -1.0)]
    if len(token) >= 4:
        gram_cap = 8 if version == 1 else 48
        for k in range(0, min(len(token) - 3, gram_cap)):
            gram = token[k:k + 4]
            digest = hashlib.blake2b(f"{seed}:g:{gram}".encode("utf-8"), digest_size=8).digest()
            gram_value = int.from_bytes(digest, "little")
            contributions.append((gram_value % dim, 0.35 if ((gram_value >> 16) & 1) else -0.35))
    return tuple(contributions)


class HashingEncoder:
    """Deterministic char-ngram + word-token signed random projection encoder (CPU, <1ms)."""

    def __init__(self, dim: int = 256, seed: int = 20261202, *, version: int = 1) -> None:
        if type(version) is not int or version not in (1, 2):
            raise ValueError(f"unsupported hashing version {version!r}; expected 1 or 2")
        self._dim = int(dim)
        self._seed = int(seed)
        self._version = version

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def model_id(self) -> str:
        return f"hash-v{self._version}:d={self._dim}:s={self._seed}"

    @staticmethod
    def _tokens_v2(text: str) -> list[str]:
        toks: list[str] = []
        for match in re.finditer(r"[A-Za-z0-9_]+", text):
            original = match.group(0)
            full = original.lower()
            if len(full) <= 2 or full in _STOPWORDS_V1:
                continue
            toks.append(full)
            pieces = [piece for snake in original.split("_") for piece in _CAMEL_PIECE_RE.findall(snake)]
            if len(pieces) > 1 or "_" in original:
                toks.extend(
                    piece.lower() for piece in pieces
                    if len(piece) > 2 and piece.lower() not in _STOPWORDS_V1
                )
        return toks

    def _embed_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self._dim, dtype=np.float32)
        if self._version == 1:
            toks = tokenize_generic(text, version=1)  # pinned: `hash-v1` vectors never change with the lexical tokenizer
        else:
            toks = self._tokens_v2(text)
        if not toks:
            toks = [text.lower().strip()[:32] or "_empty_"]
        for t in toks:
            for idx, delta in _hash_token_contributions(t, self._dim, self._seed, self._version):
                vec[idx] += delta
        n = float(np.linalg.norm(vec))
        if n > 1e-12:
            vec /= n
        return vec

    def encode_units(
        self, texts: Sequence[str], *, max_subspans: int = 4
    ) -> tuple[np.ndarray, list[np.ndarray]]:
        routing = np.zeros((len(texts), self._dim), dtype=np.float32)
        multivecs: list[np.ndarray] = []
        for i, t in enumerate(texts):
            v = self._embed_one(t)
            routing[i] = v
            subs = subspan_texts(t, max_subspans=max_subspans)
            if len(subs) == 1:
                multivecs.append(v[None, :])
            else:
                mv = np.stack([self._embed_one(s) for s in subs], axis=0)
                multivecs.append(mv)
        return routing, multivecs

    def encode_queries(self, queries: Sequence[str]) -> np.ndarray:
        if not queries:
            return np.zeros((0, self._dim), dtype=np.float32)
        return np.stack([self._embed_one(q) for q in queries], axis=0)


class LocalTransformerEncoder:
    """Offline local HuggingFace embedding encoder (e.g. nomic-embed-text-v1.5 or bge-small).

    Supports Matryoshka truncation (for nomic) or deterministic orthogonal projection
    to target dimension ``dim``. Runs in bounded batches with explicit VRAM cleanup.
    """

    def __init__(
        self,
        model_path: str | Path,
        *,
        dim: int = 256,
        device: str | None = None,
        batch_size: int = 32,
        max_length: int = 512,
        doc_prefix: str = "search_document: ",
        query_prefix: str = "search_query: ",
        trust_remote_code: bool = True,
        matryoshka: bool = True,
        pooling: str = "auto",
        checkpoint_fn: Any | None = None,
        profile: str | None = None,
    ) -> None:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

        self._path = Path(model_path)
        if not self._path.exists():
            raise FileNotFoundError(f"Local model snapshot not found: {self._path}")
        self._dim = int(dim)
        self._batch_size = int(batch_size)
        self._max_length = int(max_length)
        if doc_prefix == "auto" or query_prefix == "auto":
            auto_query, auto_doc = resolve_encoder_prompts(self._path)
            doc_prefix = auto_doc if doc_prefix == "auto" else doc_prefix
            query_prefix = auto_query if query_prefix == "auto" else query_prefix
        self._doc_prefix = doc_prefix
        self._query_prefix = query_prefix
        self._matryoshka = matryoshka
        self._trust_remote_code = trust_remote_code
        self._profile = profile
        if pooling == "auto":
            detected = _detect_pooling_from_config(self._path)
            low = str(self._path).lower()
            if detected is not None:
                self._pooling = detected
            elif "bge" in low:
                self._pooling = "cls"
            elif "qwen" in low:
                self._pooling = "last_token"
            else:
                self._pooling = "mean"
        elif pooling in ("cls", "mean", "last_token"):
            self._pooling = pooling
        else:
            raise ValueError(f"Unsupported pooling={pooling!r}; expected 'auto', 'cls', 'mean', or 'last_token'.")
        self._checkpoint_fn = checkpoint_fn
        self._device_arg = device
        self._device: str | None = device
        self._torch: Any = None
        self._tok: Any = None
        self._model: Any = None
        self._proj: np.ndarray | None = None
        self._model_id_cache: str | None = None
        # Checkpoint file digests an encoder-reuse fingerprint was bound to (None = unbound). Bound before
        # the weights load, verified on both sides of the load, and released with them on close().
        self._reuse_digests: dict[str, str] | None = None

    def _ensure_loaded(self) -> None:
        """Lazily load tokenizer and transformer weights on first non-empty encode.

        Transactional: the loaded model is published only after every check passes. Any failure,
        including an I/O error while re-hashing the checkpoint, releases everything (and any reuse
        binding) and re-raises, so a retry starts clean and is verified again."""
        if self._model is not None:
            return
        bound = self._reuse_digests
        tok: Any = None
        model: Any = None
        try:
            if bound is not None and _checkpoint_digests(self._path) != bound:
                raise ValueError(f"checkpoint files in {self._path} changed after the reuse fingerprint was bound "
                                 "(fail-closed)")
            import torch
            from transformers import AutoModel, AutoTokenizer

            if bound is not None and not _torch_cpu_fp32_clean():
                raise ValueError(_REDUCED_PRECISION_MSG)
            self._torch = torch
            # CPU unless the caller explicitly asks for CUDA: a GPU shared with other work is never
            # picked implicitly.
            self._device = self._device_arg or "cpu"
            tok_kw: dict[str, Any] = {
                "local_files_only": True,
                "trust_remote_code": self._trust_remote_code,
            }
            if self._pooling == "last_token":
                tok_kw["padding_side"] = "left"
            tok = AutoTokenizer.from_pretrained(str(self._path), **tok_kw)
            if self._pooling == "last_token":
                tok.padding_side = "left"
                if tok.pad_token_id is None and tok.eos_token_id is not None:
                    tok.pad_token = tok.eos_token
            if bound is not None and getattr(tok, "padding_side", None) != "right":
                # The bound recipe pools position 0 as CLS, which holds only under right padding.
                raise ValueError(f"tokenizer in {self._path} pads on the {getattr(tok, 'padding_side', None)!r} "
                                 "side, but the reuse fingerprint assumes right padding (fail-closed)")
            load_kwargs: dict[str, Any] = {
                "local_files_only": True,
                "trust_remote_code": self._trust_remote_code,
            }
            if str(self._device).startswith("cuda"):
                load_kwargs["dtype"] = torch.bfloat16
            model = AutoModel.from_pretrained(str(self._path), **load_kwargs).to(self._device).eval()
            if self._pooling == "last_token" and hasattr(model, "config"):
                model.config.use_cache = False
            native_dim = int(getattr(model.config, "hidden_size", self._dim))
            if self._profile is not None and native_dim != self._dim:
                raise ValueError(
                    f"Profile {self._profile!r} requires native hidden_size={self._dim}, but checkpoint "
                    f"{self._path} has hidden_size={native_dim} (fail-closed)."
                )
            if not self._matryoshka and native_dim != self._dim:  # legacy profile=None encoders only
                proj = qr_projection(native_dim, self._dim)
            else:
                proj = None
            if bound is not None and not _torch_cpu_fp32_clean(model):
                raise ValueError(_REDUCED_PRECISION_MSG)
            if bound is not None and not all(
                getattr(getattr(model, "config", None), k, None) == v for k, v in _REUSE_TRANSFORMER_CONFIG.items()
            ):
                raise ValueError(f"loaded model config in {self._path} is not the supported reuse recipe (fail-closed)")
            if bound is not None and _checkpoint_digests(self._path) != bound:
                raise ValueError(f"checkpoint files in {self._path} changed while loading (fail-closed)")
        except BaseException:
            tok = model = None  # drop the half-loaded objects before close() empties the device cache
            self.close()
            raise
        self._tok, self._proj = tok, proj
        self._model = model  # published last: a set model always means a fully verified load

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def profile(self) -> str | None:
        return self._profile

    @property
    def model_id(self) -> str:
        if self._model_id_cache is not None:
            return self._model_id_cache
        # Preserve readable HF repo slug (e.g. BAAI--bge-small-en-v1.5) when path is .../snapshots/<hash>
        legacy = f"hf:{_hf_slug(self._path)}:d={self._dim}:pool={self._pooling}"
        if self._profile is None:
            self._model_id_cache = legacy  # unchanged for existing BGE/Qwen/Nomic snapshots
            return legacy
        # Versioned profile: pin every encoding-relevant knob + local checkpoint content hashes so a
        # silent weight/tokenizer/config change or custom-dir basename collision fails closed.
        ckpt_meta: dict[str, Any] = {}
        for fname in ("config.json", "tokenizer.json", "tokenizer_config.json", "1_Pooling/config.json"):
            fpath = self._path / fname
            if fpath.is_file():
                ckpt_meta[fname] = hashlib.sha256(fpath.read_bytes()).hexdigest()[:16]
        shards: dict[str, str] = {}
        for sp in sorted(self._path.glob("*.safetensors")):
            h = hashlib.sha256()
            with sp.open("rb") as fh:
                for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
                    h.update(chunk)
            shards[sp.name] = h.hexdigest()[:16]
        if shards:
            ckpt_meta["safetensors"] = shards
        canon = json.dumps(
            {
                "profile": self._profile,
                "dim": self._dim,
                "pooling": self._pooling,
                "doc_prefix": self._doc_prefix,
                "query_prefix": self._query_prefix,
                "max_length": self._max_length,
                "matryoshka": bool(self._matryoshka),
                "ckpt": ckpt_meta,
            },
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        )
        fp12 = hashlib.sha256(canon.encode("utf-8")).hexdigest()[:12]
        self._model_id_cache = f"{legacy}:{self._profile}:{fp12}"
        return self._model_id_cache

    def _encode_raw(self, texts: Sequence[str], prefix: str) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        self._ensure_loaded()
        torch = self._torch
        out_chunks: list[np.ndarray] = []
        prefixed = [prefix + t for t in texts]
        with torch.inference_mode():
            for i in range(0, len(prefixed), self._batch_size):
                if self._checkpoint_fn is not None:
                    self._checkpoint_fn(f"embed_batch_{i}")
                # A reuse-bound encoder must stay strict FP32 around EVERY batch, not only at load: this covers
                # an already-loaded encoder and any flip that reverses before the final batch ends.
                if self._reuse_digests is not None and not _torch_cpu_fp32_clean(self._model):
                    raise ValueError(_REDUCED_PRECISION_MSG)
                batch = prefixed[i : i + self._batch_size]
                enc = self._tok(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self._max_length,
                    return_tensors="pt",
                ).to(self._device)
                fwd_kw = {"use_cache": False} if self._pooling == "last_token" else {}
                hs = self._model(**enc, **fwd_kw).last_hidden_state
                if self._pooling == "cls":
                    pooled = hs[:, 0].float()
                elif self._pooling == "last_token":
                    if getattr(self._tok, "padding_side", "right") == "left":
                        pooled = hs[:, -1].float()
                    else:
                        seq_idx = enc["attention_mask"].sum(dim=1).clamp(min=1) - 1
                        batch_idx = torch.arange(hs.shape[0], device=hs.device)
                        pooled = hs[batch_idx, seq_idx].float()
                else:
                    hs_f = hs.float()
                    mask = enc["attention_mask"].unsqueeze(-1).float()
                    pooled = (hs_f * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
                arr = pooled.detach().cpu().numpy().astype(np.float32)
                if self._matryoshka and arr.shape[1] >= self._dim:
                    arr = arr[:, : self._dim]
                elif self._proj is not None:
                    arr = arr @ self._proj
                if self._reuse_digests is not None and not _torch_cpu_fp32_clean(self._model):
                    raise ValueError(_REDUCED_PRECISION_MSG)
                out_chunks.append(_l2_normalize(arr))
        return np.vstack(out_chunks)

    def encode_units(
        self, texts: Sequence[str], *, max_subspans: int = 4
    ) -> tuple[np.ndarray, list[np.ndarray]]:
        return _encode_units_with(lambda xs: self._encode_raw(xs, self._doc_prefix), texts, max_subspans, self._dim)

    def encode_queries(self, queries: Sequence[str]) -> np.ndarray:
        return self._encode_raw(queries, self._query_prefix)

    def close(self) -> None:
        """Release weights; idempotent, safe before load, and the next encode lazily reloads."""
        self._model = None
        self._tok = None
        self._proj = None
        self._reuse_digests = None  # a reloaded checkpoint must be fingerprinted afresh
        if self._torch is not None and str(self._device or "").startswith("cuda"):
            self._torch.cuda.empty_cache()


def _dist_version(name: str) -> str:
    from importlib import metadata

    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return ""


# The one supported transformer recipe for reuse: the CLI's CPU small BERT-style CLS encoder (native 384-d).
_REUSE_TRANSFORMER_CONFIG = {"model_type": "bert", "hidden_size": 384, "num_hidden_layers": 12, "num_attention_heads": 12}
# Bumped whenever the reuse recipe's guarantees change, so keys minted under an older (here: unguarded
# ambient-precision) recipe never match. 2 = strict-FP32 ambient + weight checks and TOCTOU-safe reads.
_REUSE_TRANSFORMER_RECIPE_VERSION = 2
_FPMATH_ENV_VARS = ("ONEDNN_DEFAULT_FPMATH_MODE", "DNNL_DEFAULT_FPMATH_MODE")
_IEEE_FP32_PRECISIONS = (None, "none", "ieee")
_REDUCED_PRECISION_MSG = ("ambient CPU reduced-precision state (autocast, float32 matmul precision, oneDNN fpmath, "
                          "default dtype, or non-FP32 weights) breaks the strict-FP32 reuse recipe (fail-closed)")


def _torch_cpu_fp32_clean(model: Any = None) -> bool:
    """True only when nothing ambient can run the CPU transformer reuse recipe below strict IEEE FP32.

    Never imports torch: without a loaded torch only the oneDNN fpmath environment can be checked (and
    a `model` cannot be verified, so it fails). Checks: oneDNN/DNNL fpmath env vars unset or "STRICT";
    default dtype float32; CPU autocast off; float32 matmul precision "highest"; the backend-wide,
    oneDNN-wide and oneDNN-matmul fp32 precisions "none"/"ieee"; oneDNN TF32 off (None = unset); and,
    for `model`, every floating-point parameter and buffer float32. Any error inspecting the state fails.
    """
    for key in _FPMATH_ENV_VARS:
        if os.environ.get(key, "").strip().upper() not in ("", "STRICT"):
            return False
    torch = sys.modules.get("torch")
    if torch is None:
        return model is None
    try:
        if torch.get_default_dtype() != torch.float32:
            return False
        try:
            cpu_autocast = torch.is_autocast_enabled("cpu")
        except TypeError:  # older torch: device-less is_autocast_enabled()
            cpu_autocast = torch.is_autocast_cpu_enabled()
        if cpu_autocast:
            return False
        if getattr(torch, "get_float32_matmul_precision", lambda: "highest")() != "highest":
            return False
        backends = getattr(torch, "backends", None)
        mkldnn = getattr(backends, "mkldnn", None)
        if getattr(backends, "fp32_precision", None) not in _IEEE_FP32_PRECISIONS:
            return False
        # The oneDNN backend default applies to matmul whenever the matmul setting is "none".
        if getattr(mkldnn, "fp32_precision", None) not in _IEEE_FP32_PRECISIONS:
            return False
        if getattr(getattr(mkldnn, "matmul", None), "fp32_precision", None) not in _IEEE_FP32_PRECISIONS:
            return False
        if getattr(mkldnn, "allow_tf32", False) not in (None, False):  # torch 2.12 reports None when unset
            return False
        if model is not None:
            params, buffers = getattr(model, "parameters", None), getattr(model, "buffers", None)
            if not callable(params) or not callable(buffers):
                return False
            for t in (*params(), *buffers()):
                if t.is_floating_point() and t.dtype != torch.float32:
                    return False
    except Exception:
        return False
    return True


def _checkpoint_digests(path: Path) -> dict[str, str]:
    """SHA-256 of every top-level checkpoint file plus the pooling config."""
    files = {p.name: _file_sha256(p) for p in sorted(path.iterdir()) if p.is_file()}
    pool_cfg = path / "1_Pooling" / "config.json"
    if pool_cfg.is_file():
        files["1_Pooling/config.json"] = _file_sha256(pool_cfg)
    return files


def _tokenizer_pads_right(path: Path) -> bool:
    """True when the checkpoint's tokenizer config leaves padding on the right (the default); False when
    it asks for left padding or the config exists but cannot be read. The loaded tokenizer is checked
    again in _ensure_loaded."""
    cfg_path = path / "tokenizer_config.json"
    if not cfg_path.exists():
        return True
    cfg = _read_json_dict(cfg_path)
    return cfg is not None and cfg.get("padding_side", "right") == "right"


def _transformer_fingerprint_fields(enc: LocalTransformerEncoder) -> dict[str, Any] | None:
    """Recipe fields of a supported CPU transformer encoder, or None (unsupported, or a recipe that cannot
    be established: weights already loaded without a bound checkpoint). Never loads the weights."""
    if not (enc._device_arg == "cpu" and enc._pooling == "cls" and enc._profile is None
            and not enc._matryoshka and not enc._trust_remote_code and enc._doc_prefix == BGE_DOC_PREFIX
            and 1 <= enc._dim <= _REUSE_TRANSFORMER_CONFIG["hidden_size"]):
        return None
    if enc._model is not None and enc._reuse_digests is None:
        return None  # the in-memory weights were never bound to checkpoint digests
    if not _torch_cpu_fp32_clean(enc._model):
        return None  # ambient reduced precision (or non-FP32 loaded weights): vectors would not be strict FP32
    bound = enc._reuse_digests
    try:
        # Unbound: digest BEFORE the config reads and again after them (below); a mismatch binds nothing.
        # This double digest detects a swap that is concurrent with, or persists across, the config reads.
        # It cannot detect a change-and-restore (ABA) between the two digests: the bytes the config reads
        # saw are not themselves hashed. Bound: the binding stays authoritative until close() (the next
        # weight load re-verifies it on both sides).
        digests = bound if bound is not None else _checkpoint_digests(enc._path)
    except OSError:
        return None  # checkpoint files cannot be read: no binding, full encoding
    cfg = _read_json_dict(enc._path / "config.json")
    if cfg is None or any(cfg.get(k) != v for k, v in _REUSE_TRANSFORMER_CONFIG.items()):
        return None
    if any(cfg.get(k) not in (None, "float32") for k in ("torch_dtype", "dtype")):
        return None  # a reduced-precision checkpoint declaration (it may load in that dtype)
    try:
        if _detect_pooling_from_config(enc._path) not in (None, "cls"):
            return None
    except ValueError:
        return None
    if not any(n.endswith((".safetensors", ".bin")) for n in digests):
        return None
    if not _tokenizer_pads_right(enc._path):
        return None  # CLS pooling reads position 0, which holds the CLS token only under right padding
    if bound is None:
        try:
            if _checkpoint_digests(enc._path) != digests:
                return None  # a file changed between the digest and the config reads: bind nothing
        except OSError:
            return None
    enc._reuse_digests = digests  # bound: the next weight load must see exactly these files
    native = _REUSE_TRANSFORMER_CONFIG["hidden_size"]
    projection = {"kind": "none"} if enc._dim == native else {"kind": "qr", "seed": QR_PROJECTION_SEED, "native_dim": native}
    return {
        "class": "LocalTransformerEncoder",
        "model_id": enc.model_id,
        "checkpoint": digests,
        "doc_prefix": enc._doc_prefix,
        "pooling": enc._pooling,
        "max_length": enc._max_length,
        "projection": projection,
        "dim": enc._dim,
        "backend": "torch-cpu",
        "precision": "float32",
        "recipe_version": _REUSE_TRANSFORMER_RECIPE_VERSION,
        "libs": {n: _dist_version(n) for n in ("torch", "transformers", "tokenizers")},
    }


_REUSE_ONNX_RECIPE_VERSION = 1
_HEX64 = frozenset("0123456789abcdef")


def _is_sha256_hex(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and set(value) <= _HEX64


def _onnx_fingerprint_fields(enc: "OnnxCpuEncoder") -> dict[str, Any] | None:
    """Recipe fields of an ONNX CPU encoder bound to its pinned ONNX + tokenizer digests, or None (reuse
    disabled, full encoding).

    Reuse is `singleton_bs1` only: at `batch_size == 1` every `sess.run` sees `B == 1` and
    `seq == len(ids)`, so there is no padding and no cross-row interaction by construction. No finite probe
    can certify batch-invariance of an arbitrary graph (dynamic INT8 quantization over `[B, T, H]`, a
    nonzero `[PAD]` row, an `If(B > 2)` branch), so any other batch size returns None before anything is
    hashed or loaded. Also None: missing runtime metadata, unreadable / unloadable artifacts, a session
    that fails the cached singleton determinism check, or unpinned digests.

    The digests are pinned once per encoder and survive close(), so every (re)load verifies the exact
    bound bytes (fail-closed on change). An already-loaded session or an all-reuse update does not
    re-read disk: the fingerprint guarantees artifact identity across load/reload, not continuous
    filesystem monitoring. Thread count is runtime-only."""
    with enc._load_lock:
        if enc._batch_size != 1:
            return None
    ort_ver, tok_ver = _dist_version("onnxruntime"), _dist_version("tokenizers")
    if not ort_ver or not tok_ver:
        return None
    try:
        mid = enc.model_id  # takes _load_lock itself (non-reentrant): never called while holding it
    except OSError:
        return None
    if enc._singleton_deterministic is None:
        try:  # the one-time singleton determinism check runs on (verified) load
            enc._ensure_loaded()
        except (OSError, ValueError, RuntimeError):  # ORT / tokenizer load errors arrive as ValueError
            return None
    with enc._load_lock:
        onnx_sha, tok_sha, batch_size, det = (
            enc._onnx_sha256, enc._tok_sha256, enc._batch_size, enc._singleton_deterministic,
        )
    if batch_size != 1 or det is not True or not (_is_sha256_hex(onnx_sha) and _is_sha256_hex(tok_sha)):
        return None
    return {
        "class": "OnnxCpuEncoder",
        "model_id": mid,
        "onnx_sha256": onnx_sha,
        "tokenizer_sha256": tok_sha,
        "pooling": enc._pooling,
        "doc_prefix": enc._doc_prefix,
        "max_length": enc._max_length,
        "native_dim": enc._native_dim,
        "dim": enc._dim,
        "projection": {"kind": "qr", "seed": enc._seed} if enc._proj is not None else {"kind": "none"},
        "backend": "onnxruntime-cpu",
        "reuse_mode": "singleton_bs1",
        "recipe_version": _REUSE_ONNX_RECIPE_VERSION,
        "libs": {"onnxruntime": ort_ver, "tokenizers": tok_ver},
    }


def _wrapped_onnx_encoder(encoder: Any) -> OnnxCpuEncoder | None:
    candidate = encoder
    for _ in range(8):
        if type(candidate) is OnnxCpuEncoder:
            return candidate
        candidate = getattr(candidate, "_encoder", None)
        if candidate is None:
            break
    return None


def _encoder_fingerprint(encoder: Any) -> str | None:
    """Content fingerprint of everything a unit vector depends on besides its input text, or None
    when reuse is unsupported for this encoder (only the exact built-in hashing class, the supported
    CPU transformer recipe and the exact ONNX CPU class qualify; subclasses and other backends always
    re-encode). A transformer fingerprint is bound to checkpoint digests for the lifetime of its loaded
    weights (see close()); an ONNX fingerprint to the encoder's pinned artifact digests."""
    if type(encoder) is HashingEncoder:
        fields: dict[str, Any] | None = {
            "class": "HashingEncoder",
            "model_id": encoder.model_id,
            "algorithm": "blake2b-8/word+4gram-0.35/l2" if encoder._version == 1 else "blake2b-8/subword+4gram48-0.35/l2",
            "tokenizer_version": encoder._version,
            "dim": encoder.dim,
            "seed": encoder._seed,
        }
    elif type(encoder) is LocalTransformerEncoder:
        fields = _transformer_fingerprint_fields(encoder)
    elif (onnx := _wrapped_onnx_encoder(encoder)) is not None:
        fields = _onnx_fingerprint_fields(onnx)
    else:
        fields = None
    if fields is None:
        return None
    return hashlib.sha256(
        json.dumps(fields, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()


def _encoder_tx_state(
    encoder: Any, fingerprint: Callable[[Any], str | None] = _encoder_fingerprint,
) -> tuple[str | None, int | None]:
    """`(fingerprint, runtime generation)` bracketing one encode transaction. Callers compare the value
    taken before `encode_units` with the one taken after it and abort on any difference.

    For the exact ONNX CPU class the generation is `_batch_gen`, which every `set_batch_size` bumps, so an
    ABA interleaving (`1 -> 16 -> 1` while encoding) is detected even though the fingerprint before and
    after is identical. The fingerprint is sandwiched between two generation reads under `_load_lock` (it
    cannot hold that non-reentrant lock itself); if the generation moved, ValueError is raised (fail-closed:
    an unstable capture never silently disables the drift check). The generation is never part of a
    persisted reuse key. `fingerprint` is injectable so callers keep resolving it through their own module
    global."""
    if _wrapped_onnx_encoder(encoder) is None:
        return fingerprint(encoder), None
    gen = _encoder_batch_gen(encoder)
    fp = fingerprint(encoder)
    if _encoder_batch_gen(encoder) != gen:
        raise ValueError(_BATCH_GEN_DRIFT_MSG)
    return fp, gen


_BATCH_GEN_DRIFT_MSG = "encoder batch_size changed concurrently during fingerprinting/encoding (fail-closed)"


def _encoder_batch_gen(encoder: Any) -> int | None:
    """The exact ONNX CPU class's runtime batch-size generation (read under `_load_lock`), else None.
    Snapshot transactions bracket every `encode_units` with it, reuse-eligible or not (INT8, keyless)."""
    onnx = _wrapped_onnx_encoder(encoder)
    if onnx is None:
        return None
    with onnx._load_lock:
        return onnx._batch_gen


def _local(path: str | Path) -> Path | None:
    """`path` if it is on this computer, else None, before anything looks at it: `_safe_local_path` tells. A `..` is taken from
    where the link before it leads, as that did, because Windows would drop both. The last link stays as it is: the files of a
    Hugging Face snapshot are links to its blobs, and what belongs to a model is looked for beside the link."""
    try:
        if (safe := _safe_local_path(path)) is None:
            return None
        path = Path(path)
        if ".." not in path.parts:
            return path
        return safe if path.name == ".." else _safe_local_path(path.parent) / path.name
    except OSError:  # too many links, or one that cannot be read
        return None


def _require_local(path: str | Path, what: str) -> Path:
    if (local := _local(path)) is None:
        raise PermissionError(f"the {what} is on another computer, or behind too many links, and is not opened; copy it to this one")
    return local


def discover_default_nomic_snapshot() -> Path | None:
    """Locate cached local nomic-embed-text-v1.5 snapshot if present."""
    base = Path.home() / ".cache/huggingface/hub/models--nomic-ai--nomic-embed-text-v1.5/snapshots"
    if not base.exists():
        return None
    snaps = [p for p in sorted(base.iterdir()) if p.is_dir()]
    return snaps[0] if snaps else None


def discover_default_bge_snapshot() -> Path | None:
    """Locate cached local bge-small-en-v1.5 snapshot if present."""
    base = _local(Path.home() / ".cache/huggingface/hub/models--BAAI--bge-small-en-v1.5/snapshots")
    if base is None or not base.exists():
        return None
    snaps = [p for p in sorted(base.iterdir()) if _local(p) and p.is_dir()]
    return snaps[0] if snaps else None


def discover_default_qwen_embedding_snapshot() -> Path | None:
    """Locate cached local Qwen3-Embedding-0.6B snapshot if present."""
    base = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3-Embedding-0.6B/snapshots"
    if not base.exists():
        return None
    snaps = [p for p in sorted(base.iterdir()) if p.is_dir()]
    return snaps[0] if snaps else None


# microsoft/harrier-oss-v1-0.6b: last-token pooled, 1024-d native, query-side instruction only.
HARRIER_PROFILE = "harrier-v1"
HARRIER_DEFAULT_QUERY_PREFIX = (
    "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: "
)
HARRIER_NATIVE_DIM = 1024


def is_versioned_encoder_id(encoder_id: str) -> bool:
    """True iff `encoder_id` carries a versioned profile tag (`:<profile>:<12-hex>`)."""
    parts = str(encoder_id).split(":")
    if len(parts) < 6 or parts[0] != "hf":
        return False
    fp = parts[-1]
    return len(fp) == 12 and all(c in "0123456789abcdef" for c in fp) and bool(parts[-2])


def discover_default_harrier_snapshot(revision_prefix: str | None = None) -> Path | None:
    """Locate cached local microsoft/harrier-oss-v1-0.6b snapshot if present."""
    base = Path.home() / ".cache/huggingface/hub/models--microsoft--harrier-oss-v1-0.6b/snapshots"
    if not base.exists():
        return None
    snaps = [p for p in sorted(base.iterdir()) if p.is_dir()]
    if revision_prefix:
        matches = [p for p in snaps if p.name.startswith(revision_prefix)]
        return matches[0] if matches else None
    return snaps[0] if snaps else None


def make_harrier_encoder(
    model_path: str | Path | None = None,
    *,
    dim: int = HARRIER_NATIVE_DIM,
    max_length: int = 512,
    device: str | None = None,
    batch_size: int = 32,
    checkpoint_fn: Any | None = None,
) -> LocalTransformerEncoder:
    """Versioned `harrier-v1` encoder at native 1024-d; fails closed on any metadata gap.

    Prompts come verbatim from the snapshot's `config_sentence_transformers.json` and are
    fingerprinted into `model_id`, so a snapshot with different prompts cannot silently
    reuse an atlas built under another one.
    """
    if isinstance(dim, bool) or not isinstance(dim, int) or dim != HARRIER_NATIVE_DIM:
        raise ValueError(
            f"Harrier encoder is pinned to native dim={HARRIER_NATIVE_DIM}; got dim={dim!r} "
            "(refusing silent truncation/projection)."
        )
    if model_path is None:
        model_path = discover_default_harrier_snapshot()
        if model_path is None:
            raise FileNotFoundError("Local microsoft/harrier-oss-v1-0.6b snapshot not found in HF cache.")
    path = Path(model_path)
    if not (path / "1_Pooling" / "config.json").is_file():
        raise ValueError(f"Harrier snapshot {path} is missing 1_Pooling/config.json (fail-closed).")
    pooling = _detect_pooling_from_config(path)
    if pooling != "last_token":
        raise ValueError(f"Harrier snapshot {path} declares pooling={pooling!r}; expected 'last_token'.")
    if not (path / "config_sentence_transformers.json").is_file():
        raise ValueError(f"Harrier snapshot {path} is missing config_sentence_transformers.json (fail-closed).")
    query_prefix, doc_prefix = resolve_encoder_prompts(path)
    if not query_prefix:
        raise ValueError(f"Harrier snapshot {path} resolves to an empty query prompt (fail-closed).")
    if doc_prefix != "":
        raise ValueError(f"Harrier snapshot {path} declares a non-empty document prompt {doc_prefix!r}.")
    return LocalTransformerEncoder(
        path,
        dim=HARRIER_NATIVE_DIM,
        device=device,
        batch_size=batch_size,
        max_length=max_length,
        doc_prefix=doc_prefix,
        query_prefix=query_prefix,
        trust_remote_code=False,
        matryoshka=False,
        pooling="last_token",
        checkpoint_fn=checkpoint_fn,
        profile=HARRIER_PROFILE,
    )


ONNX_MAX_THREADS = 8  # hard ceiling; the effective default is capped by the process-available CPUs
ONNX_MAX_BATCH = 32
_IS_WINDOWS = os.name == "nt"
_IS_LINUX = sys.platform.startswith("linux")
_PROC_SELF_CGROUP = Path("/proc/self/cgroup")
_CGROUP_ROOT = Path("/sys/fs/cgroup")
_PROC_SELF_MOUNTINFO = Path("/proc/self/mountinfo")


def _load_kernel32() -> Any:
    """`kernel32` with pointer-sized `GetProcessAffinityMask` prototypes (DWORD_PTR = size_t)."""
    import ctypes
    from ctypes import wintypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentProcess.argtypes = ()
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.GetProcessAffinityMask.argtypes = (
        wintypes.HANDLE, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t),
    )
    k32.GetProcessAffinityMask.restype = wintypes.BOOL
    return k32


def _windows_affinity_count(kernel32: Any = None) -> int | None:
    """CPUs in this process's Windows affinity mask; None when unavailable (call failure, zero mask, e.g.
    a process spanning several processor groups)."""
    import ctypes

    try:
        k32 = _load_kernel32() if kernel32 is None else kernel32
        proc_mask, sys_mask = ctypes.c_size_t(0), ctypes.c_size_t(0)
        ok = k32.GetProcessAffinityMask(k32.GetCurrentProcess(), ctypes.byref(proc_mask), ctypes.byref(sys_mask))
    except (OSError, AttributeError, TypeError, ValueError, ctypes.ArgumentError):
        return None
    n = int(proc_mask.value).bit_count()
    return n if ok and n > 0 else None


def _sched_affinity_count() -> int | None:
    """CPUs in this process's POSIX affinity set (`os.sched_getaffinity(0)`); None when unavailable."""
    getaff = getattr(os, "sched_getaffinity", None)
    if getaff is None:
        return None
    try:
        n = len(getaff(0))
    except OSError:
        return None
    return n if n > 0 else None


def _cgroup_mounts(mountinfo_path: Path) -> list[tuple[str, str, frozenset[str], Path]] | None:
    """`(fstype, mount root, super options, mount point)` for every `cgroup` / `cgroup2` mount listed in a
    `/proc/<pid>/mountinfo` file (octal escapes such as `\040` decoded); None when it cannot be read. Raw
    non-UTF-8 bytes decode via `surrogateescape`, so one odd unrelated mount never discards the table."""
    try:
        text = mountinfo_path.read_text(encoding="utf-8", errors="surrogateescape")
    except OSError:
        return None

    def unescape(field: str) -> str:
        return re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), field)

    out = []
    for line in text.split("\n"):
        f = line.rstrip("\r\n").split(" ")
        try:
            sep = f.index("-", 6)  # id parent dev root mount_point options [optional...] - fstype source super
        except ValueError:
            continue
        if len(f) >= sep + 4 and f[sep + 1] in ("cgroup", "cgroup2"):
            out.append((f[sep + 1], unescape(f[3]), frozenset(f[sep + 3].split(",")), Path(unescape(f[4]))))
    return out


def _cgroup_cpu_quota(
    proc_cgroup: Path | None = None, root: Path | None = None, mountinfo_path: Path | None = None,
) -> int | None:
    """Tightest whole-CPU quota (`max(1, floor(quota / period))`) along THIS process's cgroup path: v2
    `cpu.max` and v1 `cpu.cfs_quota_us` / `cpu.cfs_period_us`, each read from the process's own cgroup up
    to its mount point (a container's view may only expose the mount root). Mounts come from `mountinfo`
    (`cgroup2`, and `cgroup` carrying the `cpu` controller); the process path is mapped relative to each
    mount's root, so a subtree mount (root `/kubepods/pod1` at `/sys/fs/cgroup`) still finds the nested
    quota. A subtree mount whose root is not a whole-component prefix of the process path is rejected (an
    unrelated `/pod1` mount never lends its quota to `/pod10/ctr`). Only an unreadable `mountinfo` falls
    back to the conventional layout under `root`. Non-UTF-8 bytes decode via `surrogateescape`. None = no
    finite quota found. Paths default to `/proc/self/cgroup`, `/sys/fs/cgroup` and `/proc/self/mountinfo`."""
    proc_cgroup = _PROC_SELF_CGROUP if proc_cgroup is None else proc_cgroup
    root = _CGROUP_ROOT if root is None else root
    mountinfo_path = _PROC_SELF_MOUNTINFO if mountinfo_path is None else mountinfo_path
    try:
        lines = proc_cgroup.read_text(encoding="utf-8", errors="surrogateescape").split("\n")
    except OSError:
        return None
    mounts = _cgroup_mounts(mountinfo_path)
    best: int | None = None

    def take(quota: int, period: int) -> None:
        nonlocal best
        if quota > 0 and period > 0:
            n = max(1, math.floor(quota / period))
            best = n if best is None else min(best, n)

    def bases(v2: bool, controllers: str) -> list[tuple[Path, str]]:  # (mount point, mount root)
        if mounts is None:  # no mountinfo: the conventional layout under `root`
            dirs = (root,) if v2 else (root / controllers, root / "cpu", root / "cpu,cpuacct")
            return [(d, "/") for d in dict.fromkeys(dirs)]
        if v2:
            return [(mp, mr) for fs, mr, _, mp in mounts if fs == "cgroup2"]
        return [(mp, mr) for fs, mr, opts, mp in mounts if fs == "cgroup" and "cpu" in opts]

    def chain(base: Path, mount_root: str, rel: str) -> list[Path]:  # base/<rel under mount root>, ..., base
        parts = [x for x in rel.split("/") if x and x not in (".", "..")]
        head = [x for x in mount_root.split("/") if x and x not in (".", "..")]
        if head and parts[:len(head)] != head:  # an unrelated subtree mount: never read its quota
            return []
        sub = parts[len(head):]
        return [base.joinpath(*sub[:i]) for i in range(len(sub), -1, -1)]

    for line in lines:
        fields = line.rstrip("\r\n").split(":", 2)  # never strip(): cgroup names may end in whitespace
        if len(fields) != 3:
            continue
        hier, controllers, rel = fields
        if hier == "0" and controllers == "":  # cgroup v2 unified hierarchy
            for base, mount_root in bases(True, controllers):
                for d in chain(base, mount_root, rel):
                    try:
                        quota, period = (d / "cpu.max").read_text(encoding="utf-8").split()[:2]
                        if quota != "max":
                            take(int(quota), int(period))
                    except (OSError, ValueError, UnicodeDecodeError):
                        continue
        elif "cpu" in controllers.split(","):  # cgroup v1 cpu controller
            for base, mount_root in bases(False, controllers):
                for d in chain(base, mount_root, rel):
                    try:
                        take(int((d / "cpu.cfs_quota_us").read_text(encoding="utf-8").strip()),
                             int((d / "cpu.cfs_period_us").read_text(encoding="utf-8").strip()))
                    except (OSError, ValueError, UnicodeDecodeError):
                        continue
    return best


def _available_cpu_count() -> int:
    """CPUs this process may actually use: `os.process_cpu_count()` (else `os.cpu_count()`, also when the
    affinity query underneath raises OSError), capped by the Windows affinity mask, the POSIX affinity set
    and Linux cgroup CPU quotas; always >= 1."""
    pcc = getattr(os, "process_cpu_count", None)
    try:
        n = pcc() if pcc is not None else None
    except OSError:  # e.g. sched_getaffinity(0) refused: never abort encoder construction
        n = None
    n = n or os.cpu_count() or 1
    caps = [_windows_affinity_count() if _IS_WINDOWS else None, _sched_affinity_count(),
            _cgroup_cpu_quota() if _IS_LINUX else None]
    for cap in caps:
        if cap is not None:
            n = min(n, cap)
    return max(1, int(n))


def default_onnx_threads() -> int:
    """Default ONNX intra-op threads: `min(ONNX_MAX_THREADS, process-available CPUs)`."""
    return min(ONNX_MAX_THREADS, _available_cpu_count())


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class OnnxCpuEncoder:
    """Torch-free ONNX Runtime CPU encoder (imports only `onnxruntime` + `tokenizers`, lazily).

    CLS pooling over a BERT-style export (rank-2 pre-pooled `[B, H]` or rank-3
    `last_hidden_state`), then either native width (`dim == native_dim`) or the legacy seeded QR
    projection (`dim < native_dim`, identical matrix to `LocalTransformerEncoder`), then L2 norm.
    CPU safety: CPUExecutionProvider only, <= ONNX_MAX_THREADS intra-op threads (capped by the
    process-available CPUs, `default_onnx_threads()`), 1 inter-op thread, sequential execution, no idle
    spinning; length-sorted mini-batches with exact input order restored.

    `model_id` is artifact-bound (ONNX + tokenizer SHA-256 and the full encoding recipe), so a
    different export, tokenizer, prefix or projection can never share an id; it serves only
    snapshots built under that exact id (never a PyTorch `hf:` snapshot). The digests are pinned
    once (by `model_id` or the first load, whichever runs first); the session and tokenizer are
    built from the exact in-memory bytes that were hashed, and a file that changed on disk after
    the id was bound fails closed.
    """

    def __init__(
        self,
        onnx_path: str | Path,
        tokenizer_path: str | Path,
        *,
        dim: int = 256,
        native_dim: int = 384,
        pooling: str = "cls",
        doc_prefix: str = BGE_DOC_PREFIX,
        query_prefix: str = BGE_QUERY_PREFIX,
        max_length: int = 512,
        batch_size: int = 16,
        threads: int | None = None,
        max_batch_tokens: int | None = None,
        on_batch: Callable[[int, int], None] | None = None,
        projection_seed: int = QR_PROJECTION_SEED,
        slug: str | None = None,
    ) -> None:
        self._onnx_path = _require_local(onnx_path, "ONNX model")
        self._tok_path = _require_local(tokenizer_path, "tokenizer.json")
        for what, path in (("ONNX model", self._onnx_path), ("tokenizer.json", self._tok_path)):
            if not path.is_file():
                raise FileNotFoundError(f"{what} not found: {path}")
        if pooling != "cls":
            raise ValueError(f"OnnxCpuEncoder supports pooling='cls' only (got {pooling!r})")
        for name, val in (("dim", dim), ("native_dim", native_dim), ("max_length", max_length)):
            if isinstance(val, bool) or not isinstance(val, int) or val < 1:
                raise ValueError(f"{name} must be a positive int (got {val!r})")
        if dim > native_dim:
            raise ValueError(f"dim={dim} exceeds native_dim={native_dim} (no up-projection)")
        self._dim = int(dim)
        self._native_dim = int(native_dim)
        self._pooling = pooling
        self._doc_prefix = doc_prefix
        self._query_prefix = query_prefix
        self._max_length = int(max_length)
        if max_batch_tokens is not None and (
            isinstance(max_batch_tokens, bool) or not isinstance(max_batch_tokens, int) or max_batch_tokens < 1
        ):
            raise ValueError("max_batch_tokens must be a positive int or None")
        batch_cap = 16 if max_batch_tokens is not None else ONNX_MAX_BATCH
        self._batch_size = min(max(1, int(batch_size)), batch_cap)
        self._max_batch_tokens = max_batch_tokens
        self._on_batch = on_batch
        cap = default_onnx_threads()  # runtime-only: never part of `model_id`
        self._threads = cap if threads is None else min(max(1, int(threads)), cap)
        self._seed = int(projection_seed)
        self._proj = qr_projection(native_dim, dim, self._seed) if dim != native_dim else None
        self._slug = slug or self._onnx_path.stem
        self._load_lock = threading.Lock()
        self._model_id_cache: str | None = None
        self._onnx_sha256: str | None = None  # pinned digests: the id and the executed bytes agree
        self._tok_sha256: str | None = None
        self._sess: Any = None
        self._tok: Any = None
        self._inputs: frozenset[str] = frozenset()
        self._out_name = ""
        self._pad_id = 0
        # One-time singleton (batch_size == 1) determinism check on first load; survives close() because a
        # reload must verify the same pinned bytes (fail-closed otherwise).
        self._singleton_deterministic: bool | None = None
        self._batch_gen = 0  # bumped by every set_batch_size: the ABA-proof encode transaction token
        self.session_options: Any = None  # the exact ort.SessionOptions used (inspectable)

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def reuse_fingerprint(self) -> str | None:
        """Exact singleton reuse key; padded multi-row encoding intentionally has none."""
        return _encoder_fingerprint(self)

    @property
    def model_id(self) -> str:
        cached = self._model_id_cache
        if cached is not None:
            return cached
        with self._load_lock:
            if self._model_id_cache is None:
                if self._onnx_sha256 is None or self._tok_sha256 is None:
                    onnx_sha = _file_sha256(_require_local(self._onnx_path, "ONNX model"))
                    tok_sha = _file_sha256(_require_local(self._tok_path, "tokenizer.json"))
                    self._onnx_sha256, self._tok_sha256 = onnx_sha, tok_sha
                canon = json.dumps(
                    {
                        "backend": "onnxruntime-cpu",
                        "onnx_sha256": self._onnx_sha256,
                        "tokenizer_sha256": self._tok_sha256,
                        "pooling": self._pooling,
                        "doc_prefix": self._doc_prefix,
                        "query_prefix": self._query_prefix,
                        "max_length": self._max_length,
                        "native_dim": self._native_dim,
                        "dim": self._dim,
                        "projection": {"kind": "qr", "seed": self._seed} if self._proj is not None else {"kind": "none"},
                    },
                    sort_keys=True,
                    separators=(",", ":"),
                    ensure_ascii=True,
                )
                fp12 = hashlib.sha256(canon.encode("utf-8")).hexdigest()[:12]
                self._model_id_cache = f"onnx:{self._slug}:d={self._dim}:pool={self._pooling}:{fp12}"
            return self._model_id_cache

    def set_batch_size(self, batch_size: int) -> None:
        """Runtime mini-batch size (1..ONNX_MAX_BATCH). Never part of `model_id`; reuse requires exactly 1.
        Every call (even an unchanged value) bumps `_batch_gen`, so an in-flight encode transaction aborts."""
        batch_cap = 16 if self._max_batch_tokens is not None else ONNX_MAX_BATCH
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or not 1 <= batch_size <= batch_cap:
            raise ValueError(f"batch_size must be an int in 1..{batch_cap} (got {batch_size!r})")
        with self._load_lock:
            self._batch_size = int(batch_size)
            self._batch_gen += 1

    def _ensure_loaded(self) -> None:
        if self._sess is not None:
            return
        with self._load_lock:
            self._ensure_loaded_locked()

    def _ensure_loaded_locked(self) -> None:
        """Load the session; the caller already holds `_load_lock` (non-reentrant: never reacquired)."""
        if self._sess is not None:
            return
        import onnxruntime as ort
        from tokenizers import Tokenizer

        # Hash-then-execute from ONE read under _load_lock: model_id and executed bytes cannot race.
        onnx_bytes = _require_local(self._onnx_path, "ONNX model").read_bytes()
        tok_bytes = _require_local(self._tok_path, "tokenizer.json").read_bytes()
        onnx_sha = hashlib.sha256(onnx_bytes).hexdigest()
        tok_sha = hashlib.sha256(tok_bytes).hexdigest()
        if self._onnx_sha256 is not None and (onnx_sha, tok_sha) != (self._onnx_sha256, self._tok_sha256):
            raise ValueError("ONNX model or tokenizer changed on disk after encoder id was bound (fail-closed)")
        try:
            tok = Tokenizer.from_buffer(tok_bytes)
        except Exception as exc:  # noqa: BLE001 - tokenizers raises bare Exception subclasses
            raise ValueError(f"tokenizer {self._tok_path} failed to load: {exc} (fail-closed)") from exc
        tok.no_padding()
        tok.enable_truncation(max_length=self._max_length)
        pad = tok.token_to_id("[PAD]")
        so = ort.SessionOptions()
        so.intra_op_num_threads = self._threads
        so.inter_op_num_threads = 1
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        # The arena would keep the largest batch's memory for the life of the session; results are identical.
        so.enable_cpu_mem_arena = False
        so.enable_mem_pattern = False
        so.add_session_config_entry("session.intra_op.allow_spinning", "0")
        so.add_session_config_entry("session.inter_op.allow_spinning", "0")
        try:
            sess = ort.InferenceSession(onnx_bytes, sess_options=so, providers=["CPUExecutionProvider"])
        except Exception as exc:  # noqa: BLE001 - ORT errors (e.g. InvalidProtobuf) derive from bare Exception
            raise ValueError(f"ONNX model {self._onnx_path} failed to load: {exc} (fail-closed)") from exc
        del onnx_bytes, tok_bytes
        inputs = frozenset(i.name for i in sess.get_inputs())
        if "input_ids" not in inputs:
            raise ValueError(f"ONNX model {self._onnx_path} has no 'input_ids' input (fail-closed)")
        out = sess.get_outputs()[0]
        width = out.shape[-1] if out.shape else None
        if isinstance(width, int) and width != self._native_dim:
            raise ValueError(f"ONNX output width {width} != native_dim {self._native_dim} (fail-closed)")
        pad_id = 0 if pad is None else int(pad)
        if self._singleton_deterministic is None:
            self._singleton_deterministic = self._probe_singleton_locked(sess, tok, inputs, out.name, pad_id)
        if self._onnx_sha256 is None:
            self._onnx_sha256, self._tok_sha256 = onnx_sha, tok_sha  # pin atomically on successful load
        self._tok, self._pad_id = tok, pad_id
        self._inputs, self._out_name = inputs, out.name
        self.session_options = so
        self._sess = sess

    def supports_singleton_reuse(self) -> bool:
        """True iff the loaded artifact passed the singleton determinism check (loads it; load errors raise)."""
        with self._load_lock:
            self._ensure_loaded_locked()
            return self._singleton_deterministic is True

    def _probe_singleton_locked(
        self, sess: Any, tok: Any, inputs: frozenset[str], out_name: str, pad_id: int,
    ) -> bool:
        """Singleton determinism of a freshly built session (caller holds `_load_lock`): two distinct
        non-pad vocabulary tokens, each encoded twice at batch size 1, give finite, non-degenerate
        (norm > 0.5) vectors that repeat within max_abs 1e-6. Any probe error fails closed (False)."""
        try:
            vocab = sorted(tok.get_vocab().items(), key=lambda kv: kv[1])
            cands = [w for w, i in vocab if i != pad_id and w.isascii() and w.isalpha() and len(w) >= 3]
            if len(cands) < 2:
                cands = [w for w, i in vocab if i != pad_id and w and w.isprintable() and not w.isspace()]
            cands = list(dict.fromkeys(cands))
            if len(cands) < 2:
                return False
            # Prefer the 1/3 and 2/3 vocabulary positions, then scan the rest. Distinct strings can collapse
            # to one token sequence (a lowercasing normalizer maps "Alpha" and "alpha" to the same id), so
            # the two probes must differ in their ENCODED ids, which must be non-empty and pad-free.
            first = (len(cands) // 3, (2 * len(cands)) // 3)
            order = list(dict.fromkeys([*first, *range(len(cands))]))
            picked: list[str] = []
            seen: set[tuple[int, ...]] = set()
            for idx in order:
                ids = tuple(int(t) for t in tok.encode(self._doc_prefix + cands[idx]).ids)
                if not ids or any(t == pad_id for t in ids) or ids in seen:
                    continue
                seen.add(ids)
                picked.append(cands[idx])
                if len(picked) == 2:
                    break
            if len(picked) < 2:
                return False
            s1, s2 = picked

            def run(text: str) -> np.ndarray:
                return self._run_batch_raw(sess, tok, inputs, out_name, pad_id, [text], self._doc_prefix, 1)[0]

            for text in (s1, s2):
                va, vb = run(text), run(text)
                for v in (va, vb):
                    if not (bool(np.isfinite(v).all()) and float(np.linalg.norm(v)) > 0.5):
                        return False
                if float(np.abs(va - vb).max()) > 1e-6:
                    return False
            return True
        except Exception:  # noqa: BLE001 - a check that cannot run never certifies reuse (fail-closed)
            return False

    def _encode_raw(
        self, texts: Sequence[str], prefix: str, *, on_batch: Callable[[int, int], None] | None = None,
    ) -> np.ndarray:
        n = len(texts)
        if n == 0:
            return np.zeros((0, self._dim), dtype=np.float32)
        with self._load_lock:  # one consistent session snapshot; a concurrent close() cannot tear it
            self._ensure_loaded_locked()
            sess, tok, inputs = self._sess, self._tok, self._inputs
            out_name, pad_id, batch_size = self._out_name, self._pad_id, self._batch_size
        callback = on_batch
        if on_batch is not None and self._on_batch is not None:
            def callback(done: int, total: int) -> None:
                self._on_batch(done, total)
                on_batch(done, total)
        if callback is None:
            return self._run_batch_raw(sess, tok, inputs, out_name, pad_id, texts, prefix, batch_size)
        return self._run_batch_raw(
            sess, tok, inputs, out_name, pad_id, texts, prefix, batch_size, on_batch=callback)

    def _run_batch_raw(
        self, sess: Any, tok: Any, inputs: frozenset[str], out_name: str, pad_id: int,
        texts: Sequence[str], prefix: str, batch_size: int,
        on_batch: Callable[[int, int], None] | None = None,
    ) -> np.ndarray:
        """Pure forward over explicit session references (never takes `_load_lock`): length-sorted
        mini-batches of `batch_size`, exact input order restored, projected + L2-normalized `[N, dim]`."""
        n = len(texts)
        if n == 0:
            return np.zeros((0, self._dim), dtype=np.float32)
        if on_batch is None:
            on_batch = self._on_batch
        encs = tok.encode_batch([prefix + t for t in texts])
        lens = np.fromiter((len(e.ids) for e in encs), dtype=np.int64, count=n)
        order = np.argsort(-lens, kind="stable")  # longest first: minimal padding per batch
        raw = np.empty((n, self._native_dim), dtype=np.float32)
        b0 = 0
        while b0 < n:
            seq = int(lens[order[b0]])
            allowed = batch_size
            if self._max_batch_tokens is not None:
                allowed = min(allowed, max(1, self._max_batch_tokens // seq))
            sel = order[b0 : b0 + allowed]
            seq = int(lens[sel].max())
            ids = np.full((sel.size, seq), pad_id, dtype=np.int64)
            mask = np.zeros((sel.size, seq), dtype=np.int64)
            tt = np.zeros((sel.size, seq), dtype=np.int64)
            for r, i in enumerate(sel.tolist()):
                e = encs[i]
                m = len(e.ids)
                ids[r, :m] = e.ids
                mask[r, :m] = e.attention_mask
                tt[r, :m] = e.type_ids
            feed = {
                k: v for k, v in (("input_ids", ids), ("attention_mask", mask), ("token_type_ids", tt))
                if k in inputs
            }
            if on_batch is not None:
                on_batch(b0, n)
            out = np.asarray(sess.run([out_name], feed)[0], dtype=np.float32)
            # Fail closed on any shape but [B, H] or [B, T>=1, H]: a [1, H] row would otherwise broadcast
            # into every row of the batch.
            if out.ndim not in (2, 3):
                raise ValueError(f"ONNX output rank {out.ndim} is not 2 or 3 (fail-closed)")
            if out.ndim == 3:
                if out.shape[1] < 1:
                    raise ValueError(f"ONNX output {out.shape} has an empty sequence axis (fail-closed)")
                out = out[:, 0]  # CLS of last_hidden_state
            if out.shape != (sel.size, self._native_dim):
                raise ValueError(f"ONNX output shape {out.shape} != expected {(sel.size, self._native_dim)} "
                                 "(fail-closed)")
            raw[sel] = out  # scatter back: exact original input order
            b0 += len(sel)
        return _l2_normalize(raw @ self._proj if self._proj is not None else raw)

    def encode_units(
        self, texts: Sequence[str], *, max_subspans: int = 4
    ) -> tuple[np.ndarray, list[np.ndarray]]:
        return _encode_units_with(lambda xs: self._encode_raw(xs, self._doc_prefix), texts, max_subspans, self._dim)

    def encode_queries(self, queries: Sequence[str]) -> np.ndarray:
        return self._encode_raw(list(queries), self._query_prefix)

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Document routing vectors `[N, dim]` (alias of `encode_units(...)[0]` without sub-spans)."""
        return self._encode_raw(list(texts), self._doc_prefix)

    def encode_texts(
        self, texts: Sequence[str], *, on_batch: Callable[[int, int], None] | None = None,
    ) -> np.ndarray:
        """Encode documents, reporting `(completed, total)` immediately before each inference."""
        return self._encode_raw(list(texts), self._doc_prefix, on_batch=on_batch)

    def encode_query(self, text: str) -> np.ndarray:
        return self.encode_queries([text])[0]

    def close(self) -> None:
        """Release the session; idempotent, and the next encode lazily reloads. The id and the pinned
        artifact digests survive, so a reload verifies exactly the bound bytes (fail-closed on change)."""
        with self._load_lock:
            self._sess = None
            self._tok = None


BGE_NATIVE_DIM = 384


def validate_bge_dim(dim: Any) -> int:
    """A BGE-small routing width: an int in 1..384 (384 = native, no projection); ValueError otherwise."""
    if isinstance(dim, bool) or not isinstance(dim, (int, np.integer)) or not 1 <= int(dim) <= BGE_NATIVE_DIM:
        raise ValueError(f"BGE dim must be an integer in 1..{BGE_NATIVE_DIM} (got {dim!r})")
    return int(dim)


def _bge_tokenizer_path(onnx_path: Path) -> Path:
    """The model's own `tokenizer.json`, beside it or above its `onnx` folder, else the cached bge-small snapshot's
    (it may not exist). One on another computer is passed over; `PermissionError` when there is no other place left."""
    own = [onnx_path.parent / "tokenizer.json"]
    if onnx_path.parent.name == "onnx":
        own.append(onnx_path.parent.parent / "tokenizer.json")
    if found := next((p for at in own if (p := _local(at)) and p.is_file()), None):
        return found
    snap = discover_default_bge_snapshot()
    return _require_local(own[0] if snap is None else snap / "tokenizer.json", "tokenizer.json")


def make_bge_onnx_encoder(
    onnx_path: str | Path,
    *,
    dim: int = BGE_NATIVE_DIM,
    tokenizer_path: str | Path | None = None,
    batch_size: int = 16,
    threads: int | None = None,
    max_batch_tokens: int | None = None,
    on_batch: Callable[[int, int], None] | None = None,
) -> OnnxCpuEncoder:
    """BGE-small ONNX CPU encoder (native 384-d by default; `dim` in 1..384 selects the legacy QR
    projection); tokenizer from `tokenizer_path`, a sibling `tokenizer.json`, or the cached bge-small
    snapshot (fail-closed if none). `threads` (None = `default_onnx_threads()`) is clamped to that cap."""
    dim = validate_bge_dim(dim)
    cap = default_onnx_threads()
    threads = cap if threads is None else min(max(1, int(threads)), cap)
    onnx_p = _require_local(onnx_path, "ONNX model")
    if tokenizer_path is None:
        tokenizer_path = _bge_tokenizer_path(onnx_p)
    return OnnxCpuEncoder(
        onnx_p,
        tokenizer_path,
        dim=dim,
        native_dim=384,
        slug="bge-small-en-v1.5",
        batch_size=batch_size,
        threads=threads,
        max_batch_tokens=max_batch_tokens,
        on_batch=on_batch,
    )


BGE_ONNX_ENV = "ATLAS_BGE_ONNX"  # path of a local bge_small_int8 export, instead of the places below
BGE_ONNX_REPO = "models--Xenova--bge-small-en-v1.5"  # a published INT8 export, as the Hugging Face cache names it


def _local_bge_onnx_paths() -> list[Path]:
    """Where a local model may be, best first, and never on another computer: no such place is looked at, not even to list
    it. A model named by the environment is never replaced by another."""
    if named := os.environ.get(BGE_ONNX_ENV):
        places = [named]
    else:
        home = Path(os.environ.get("HF_HOME") or Path.home() / ".cache/huggingface")
        snapshots = _local(Path(os.environ.get("HF_HUB_CACHE") or home / "hub") / BGE_ONNX_REPO / "snapshots")
        places = [Path.home() / ".cache/atlas/bge_small_int8/model.onnx",
                  *(at / "onnx/model_quantized.onnx" for at in (sorted(snapshots.glob("*")) if snapshots else ()))]
    return [local for place in places if (local := _local(place))]


def _looks_like_bge_onnx(model: Path) -> bool:
    try:
        with model.open("rb") as fh:
            if fh.read(1) != b"\x08":  # an ONNX file starts with its `ir_version` field; a Git LFS stub does not
                return False
        tokenizer = _read_json_dict(_bge_tokenizer_path(model))
    except OSError:
        return False
    return tokenizer is not None and isinstance(tokenizer.get("model"), dict)


def local_bge_onnx() -> Path | None:
    """Where the local `bge_small_int8` model is, or None. Never downloads.

    Looked for at `$ATLAS_BGE_ONNX`, else in `~/.cache/atlas/bge_small_int8/` and then the Hugging Face cache; its
    tokenizer is found as in `make_bge_onnx_encoder`. Only the file headers are checked, which is enough to find the model
    an existing index names by its digest. A fresh index uses `usable_local_bge_onnx`."""
    return next(filter(_looks_like_bge_onnx, _local_bge_onnx_paths()), None) if _onnx_runtime_installed() else None


_BGE_CHECKS: dict[tuple[Any, ...], str] = {}  # (path, mtime, size) of a model and its tokenizer -> why it is unusable, or ""
_BGE_CHECK_LOCK = threading.Lock()


def _why_unusable(model: Path) -> str:
    """Load the model and its tokenizer on the CPU and encode one query: the reason that fails, or "". Done once for the
    same files; whatever goes wrong here would otherwise go wrong while indexing."""
    try:
        files = model, _bge_tokenizer_path(model)
        key = tuple(v for p in files for st in [p.stat()] for v in (str(p), st.st_mtime_ns, st.st_size))
    except OSError as exc:
        return f"{type(exc).__name__}: {exc}"
    with _BGE_CHECK_LOCK:
        if key not in _BGE_CHECKS:
            try:
                encoder = make_bge_onnx_encoder(files[0], tokenizer_path=files[1], batch_size=1)
                try:
                    vector = encoder.encode_query("is this model usable")
                finally:
                    encoder.close()
                why = "" if np.isfinite(vector).all() and np.linalg.norm(vector) > 0.5 else "it gives no usable vectors"
            except MemoryError:
                return "there is not enough memory to load it"  # perhaps there is next time
            except Exception as exc:  # noqa: BLE001 - the model runtimes raise bare Exception subclasses
                why = " ".join(f"{type(exc).__name__}: {exc}".split())[:300]
            _BGE_CHECKS[key] = why
        return _BGE_CHECKS[key]


def usable_local_bge_onnx() -> tuple[Path | None, str]:
    """`(model, "")` for the first local `bge_small_int8` model that loads and encodes, else `(None, reason)`."""
    named = os.environ.get(BGE_ONNX_ENV)
    reason = f"{BGE_ONNX_ENV} names a place on another computer, where nothing is opened" if named and _local(named) is None else (
        "no local bge_small_int8 model")
    for model in filter(_looks_like_bge_onnx, _local_bge_onnx_paths()) if _onnx_runtime_installed() else ():
        if not (why := _why_unusable(model)):
            return model, ""
        reason = "the local bge_small_int8 model cannot be used"
    return None, reason


def has_local_bge_onnx() -> bool:
    """Whether a fresh index would get the local model. No network. It loads the model the first time it sees the files."""
    return usable_local_bge_onnx()[0] is not None


def _onnx_runtime_installed() -> bool:
    return all(importlib.util.find_spec(name) is not None for name in ("onnxruntime", "tokenizers"))


@dataclass(frozen=True)
class LivingEncoderSpec:
    """Which encoder serves a living index.

    `encoder_mode` is "hash", "onnx" (load `onnx_model` with `make_bge_onnx_encoder`) or "lexical": the index
    needs an encoder that is not available, so it is served by word search only and must not be written."""

    encoder_mode: str
    dim: int
    reason: str
    encoder_id: str | None = None  # exact recorded or fresh-index hash id; None for a fresh ONNX index
    onnx_model: Path | None = None

    @property
    def read_only(self) -> bool:
        return self.encoder_mode == "lexical"


def make_living_onnx_encoder(
    spec: LivingEncoderSpec, *, on_batch: Callable[[int, int], None] | None = None,
) -> OnnxCpuEncoder:
    """The encoder of an "onnx" spec. It encodes one text at a time, for the first build too: only vectors made that
    way can be reused, so an edit re-encodes just the passages that changed."""
    assert spec.onnx_model is not None
    return make_bge_onnx_encoder(spec.onnx_model, dim=spec.dim, batch_size=1, on_batch=on_batch)


def make_interruptible_onnx_encoder(
    model_path: str | Path,
    *,
    dim: int = BGE_NATIVE_DIM,
    tokenizer_path: str | Path | None = None,
    threads: int | None = None,
    on_batch: Callable[[int, int], None] | None = None,
) -> OnnxCpuEncoder:
    """A reuse-bearing singleton encoder that checks before every inference."""
    return make_bge_onnx_encoder(
        model_path, dim=dim, tokenizer_path=tokenizer_path, batch_size=1, threads=threads, on_batch=on_batch)


def make_bulk_onnx_encoder(
    model_path: str | Path,
    *,
    dim: int = BGE_NATIVE_DIM,
    tokenizer_path: str | Path | None = None,
    max_batch_size: int = 16,
    max_batch_tokens: int = 4096,
    threads: int | None = None,
    on_batch: Callable[[int, int], None] | None = None,
) -> OnnxCpuEncoder:
    """A length-bucketed full-corpus encoder with bounded padded batches and no retained CPU arena."""
    if isinstance(max_batch_size, bool) or not isinstance(max_batch_size, int) or not 1 <= max_batch_size <= 16:
        raise ValueError("max_batch_size must be an int in 1..16")
    if (
        isinstance(max_batch_tokens, bool)
        or not isinstance(max_batch_tokens, int)
        or not 512 <= max_batch_tokens <= 4096
    ):
        raise ValueError("max_batch_tokens must be an int in 512..4096")
    return make_bge_onnx_encoder(
        model_path,
        dim=dim,
        tokenizer_path=tokenizer_path,
        batch_size=max_batch_size,
        threads=threads,
        # Attention activations dominate bulk-session RSS, so keep headroom below the hard padded-token ceiling.
        max_batch_tokens=min(max_batch_tokens, 2048),
        on_batch=on_batch,
    )


def resolve_living_encoder_spec(
    existing_manifest_encoder: Mapping[str, Any] | None, explicit_spec: Mapping[str, Any] | None = None,
) -> LivingEncoderSpec:
    """Choose the encoder of a living index. Downloads nothing, and loads a model only to check, once, that one found for a
    fresh index works.

    `existing_manifest_encoder` is the index manifest (`encoder_id`, `dim`), or None for a fresh index.
    `explicit_spec` holds the user's options: `encoder` ("hash" or "onnx") and `onnx_model` (a path).

    Fresh index: the options win, and a named model that is missing is an error. Without options the local
    `bge_small_int8` model is used when there is one that loads and encodes, else hashing; `reason` says why.
    Existing index: it keeps its recorded encoder and width whatever the options say; they can only point at the
    model it needs, or switch that model off. When the exact encoder is unavailable the result is read-only."""
    options = explicit_spec or {}
    wanted, named = options.get("encoder"), options.get("onnx_model")
    if wanted is None and named:
        wanted = "onnx"
    if wanted not in (None, "hash", "onnx"):
        raise ValueError(f"unknown encoder {wanted!r} (use hash or onnx)")
    if existing_manifest_encoder is not None:
        return _existing_encoder_spec(existing_manifest_encoder, wanted, named)
    if wanted == "hash":
        return LivingEncoderSpec("hash", 256, "chosen explicitly", HashingEncoder(version=2).model_id)
    if wanted == "onnx":
        model, why = (_require_local(named, "ONNX model"), "") if named else usable_local_bge_onnx()
        if model is None or not model.is_file():
            raise FileNotFoundError(f"the ONNX model asked for was not found: {model or why}")
        return LivingEncoderSpec("onnx", BGE_NATIVE_DIM, "chosen explicitly", onnx_model=model)
    model, why = usable_local_bge_onnx()
    if model is None:
        return LivingEncoderSpec("hash", 256, why, HashingEncoder(version=2).model_id)
    return LivingEncoderSpec("onnx", BGE_NATIVE_DIM, "local bge_small_int8 model found", onnx_model=model)


def _existing_encoder_spec(manifest: Mapping[str, Any], wanted: str | None, named: Any) -> LivingEncoderSpec:
    encoder_id, dim = str(manifest.get("encoder_id") or ""), manifest.get("dim")
    if isinstance(dim, bool) or not isinstance(dim, int) or dim < 1:
        raise ValueError(f"the index manifest has no valid dim (got {dim!r})")

    def lexical(reason: str) -> LivingEncoderSpec:
        return LivingEncoderSpec("lexical", dim, reason, encoder_id)

    kind = encoder_id.split(":")[0]
    if kind in ("hash-v1", "hash-v2"):
        reason = "built without an ONNX model, so none is used" if wanted == "onnx" else "recorded in the index"
        return LivingEncoderSpec("hash", dim, reason, encoder_id)
    if kind != "onnx":
        return lexical(f"this index needs its {kind!r} encoder, which is not loaded")
    if wanted == "hash":
        return lexical("this index needs its ONNX model, which was switched off")
    try:  # the id covers the model and tokenizer bytes; computing it hashes files but loads no model
        model = _require_local(named, "ONNX model") if named else local_bge_onnx()
        if model is None or not _onnx_runtime_installed():
            return lexical("this index needs its ONNX model or runtime, which was not found")
        found_id = make_bge_onnx_encoder(model, dim=dim).model_id
    except PermissionError:
        return lexical("this index needs its ONNX model, which is on another computer")
    except (OSError, ValueError):
        return lexical("this index needs its ONNX model, which could not be loaded")
    if found_id != encoder_id:
        return lexical("this index was built with a different ONNX model or tokenizer")
    return LivingEncoderSpec("onnx", dim, "recorded in the index", encoder_id, model)
