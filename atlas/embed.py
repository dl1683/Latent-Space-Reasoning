"""Pluggable local encoders for the Latent Atlas (zero cloud calls).

Supports:
  - HashingEncoder: zero-dependency fast CPU encoder for unit tests / offline fallback.
  - LocalTransformerEncoder: offline HF transformer encoder (e.g. nomic-embed-text-v1.5,
    bge-small-en-v1.5, Qwen3-Embedding-0.6B, harrier-oss-v1-0.6b) with optional
    Matryoshka/orthogonal projection to target dimension d (default 256) and sub-span
    multivector codes E_i.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Protocol, Sequence

import numpy as np

from .chunk import subspan_texts, tokenize_generic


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


class HashingEncoder:
    """Deterministic char-ngram + word-token signed random projection encoder (CPU, <1ms)."""

    def __init__(self, dim: int = 256, seed: int = 20261202) -> None:
        self._dim = int(dim)
        self._seed = int(seed)

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def model_id(self) -> str:
        return f"hash-v1:d={self._dim}:s={self._seed}"

    def _embed_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self._dim, dtype=np.float32)
        toks = tokenize_generic(text, version=1)  # pinned: `hash-v1` vectors never change with the lexical tokenizer
        if not toks:
            toks = [text.lower().strip()[:32] or "_empty_"]
        for t in toks:
            h = hashlib.blake2b(f"{self._seed}:{t}".encode("utf-8"), digest_size=8).digest()
            val = int.from_bytes(h, "little")
            idx = val % self._dim
            sign = 1.0 if ((val >> 16) & 1) else -1.0
            vec[idx] += sign
            # Also hash 4-char trigrams for morphology/symbol similarity
            if len(t) >= 4:
                for k in range(0, min(len(t) - 3, 8)):
                    ng = t[k : k + 4]
                    h2 = hashlib.blake2b(
                        f"{self._seed}:g:{ng}".encode("utf-8"), digest_size=8
                    ).digest()
                    v2 = int.from_bytes(h2, "little")
                    vec[v2 % self._dim] += 0.35 if ((v2 >> 16) & 1) else -0.35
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

    def _ensure_loaded(self) -> None:
        """Lazily load tokenizer and transformer weights on first non-empty encode."""
        if self._model is not None:
            return
        import torch
        from transformers import AutoModel, AutoTokenizer

        self._torch = torch
        self._device = self._device_arg or ("cuda" if torch.cuda.is_available() else "cpu")
        tok_kw: dict[str, Any] = {
            "local_files_only": True,
            "trust_remote_code": self._trust_remote_code,
        }
        if self._pooling == "last_token":
            tok_kw["padding_side"] = "left"
        self._tok = AutoTokenizer.from_pretrained(str(self._path), **tok_kw)
        if self._pooling == "last_token":
            self._tok.padding_side = "left"
            if self._tok.pad_token_id is None and self._tok.eos_token_id is not None:
                self._tok.pad_token = self._tok.eos_token
        load_kwargs: dict[str, Any] = {
            "local_files_only": True,
            "trust_remote_code": self._trust_remote_code,
        }
        if str(self._device).startswith("cuda"):
            load_kwargs["dtype"] = torch.bfloat16
        self._model = AutoModel.from_pretrained(str(self._path), **load_kwargs).to(self._device).eval()
        if self._pooling == "last_token" and hasattr(self._model, "config"):
            self._model.config.use_cache = False
        native_dim = int(getattr(self._model.config, "hidden_size", self._dim))
        if self._profile is not None and native_dim != self._dim:
            self.close()  # never leave a half-loaded model that would skip this check on the next encode
            raise ValueError(
                f"Profile {self._profile!r} requires native hidden_size={self._dim}, but checkpoint "
                f"{self._path} has hidden_size={native_dim} (fail-closed)."
            )
        if not self._matryoshka and native_dim != self._dim:  # legacy profile=None encoders only
            rng = np.random.default_rng(20261202)
            mat = rng.standard_normal((native_dim, self._dim)).astype(np.float32)
            q, _ = np.linalg.qr(mat)
            self._proj = q[:, : self._dim].astype(np.float32)
        else:
            self._proj = None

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
        parts = self._path.parts
        slug = self._path.name
        if len(parts) >= 3 and parts[-2] == "snapshots" and parts[-3].startswith("models--"):
            slug = f"{parts[-3][len('models--'):]}@{self._path.name[:12]}"
        legacy = f"hf:{slug}:d={self._dim}:pool={self._pooling}"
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
                out_chunks.append(_l2_normalize(arr))
        return np.vstack(out_chunks)

    def encode_units(
        self, texts: Sequence[str], *, max_subspans: int = 4
    ) -> tuple[np.ndarray, list[np.ndarray]]:
        routing = self._encode_raw(texts, self._doc_prefix)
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
        sub_vecs = self._encode_raw(flat_subs, self._doc_prefix) if flat_subs else np.zeros((0, self._dim), dtype=np.float32)
        multivecs: list[np.ndarray] = []
        pos = 0
        for idx, (reuse_routing, c) in enumerate(plan):
            if reuse_routing:
                multivecs.append(routing[idx : idx + 1])
            else:
                multivecs.append(sub_vecs[pos : pos + c])
                pos += c
        return routing, multivecs

    def encode_queries(self, queries: Sequence[str]) -> np.ndarray:
        return self._encode_raw(queries, self._query_prefix)

    def close(self) -> None:
        """Release weights; idempotent, safe before load, and the next encode lazily reloads."""
        self._model = None
        self._tok = None
        self._proj = None
        if self._torch is not None and str(self._device or "").startswith("cuda"):
            self._torch.cuda.empty_cache()


def discover_default_nomic_snapshot() -> Path | None:
    """Locate cached local nomic-embed-text-v1.5 snapshot if present."""
    base = Path.home() / ".cache/huggingface/hub/models--nomic-ai--nomic-embed-text-v1.5/snapshots"
    if not base.exists():
        return None
    snaps = [p for p in sorted(base.iterdir()) if p.is_dir()]
    return snaps[0] if snaps else None


def discover_default_bge_snapshot() -> Path | None:
    """Locate cached local bge-small-en-v1.5 snapshot if present."""
    base = Path.home() / ".cache/huggingface/hub/models--BAAI--bge-small-en-v1.5/snapshots"
    if not base.exists():
        return None
    snaps = [p for p in sorted(base.iterdir()) if p.is_dir()]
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
