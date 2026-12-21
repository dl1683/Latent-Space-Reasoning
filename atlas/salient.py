"""Salient-(1+K) INT8 token-state bank: model-agnostic unit representation + query-time 2-hop reader.

Each live unit stores one L2-normalized global summary and its K highest-IDF contextual token
whole-word states (frozen per-epoch IDF over stable word ids), all symmetric INT8; up to K//2 slots are
reserved for df>=2 cross-unit connectors. Query scoring is pure NumPy float32: hop 1 = IDF^2-weighted
masked MaxSim + summary cosine; hop 2 = non-query connector slots near the best query-matching slot
of the top hop-1 anchors, scored by whole-corpus masked MaxSim (median excess). Optional persistent world
state G = J(U) (`compile_world_state`, query-blind, at maintain() time) lets `score_one_pass` read 2-hop
structure in ONE query pass; it lives in the same .npz and is dropped (r_slots=0) whenever U is rebuilt.
Custody: only rows whose (unit_id, binding_sha256) match the caller's live bindings are scored. A withheld
path (`snapshot.is_withheld_path`) is never encoded, scored or returned, and every encoded span is the
whole-source v3 redaction (`chunk.redact_source_bytes_v3`) of hash-verified raw bytes.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import hmac
import json
import os
import re
from pathlib import Path
import time
import uuid
from typing import Any, Callable, Mapping, Protocol, Sequence

import numpy as np

from .chunk import redact_source_bytes_v3
from .snapshot import Pointer, is_withheld_path

# v2 = the first format whose rows are built only from redacted slices of public (non-withheld) sources.
# Earlier banks may hold raw secret spans or withheld-path rows: load() rejects them (StaleSalientBankError).
FORMAT = "atlas-salient-v2"
_LEGACY_FORMATS = frozenset({"atlas-salient-v1"})
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
W_TOK, W_SEM, W_HOP2, ANCHOR_TEMP = 0.55, 0.45, 1.0, 20.0
_MASK_FILL = np.float32(-2.0)  # finite sentinel: 0-weight query tokens never produce 0 * -inf = NaN
_WORD_RE = re.compile(r"[A-Za-z0-9_]+")
_HEX64_RE = re.compile(r"[0-9a-f]{64}")
_SEAL_DOMAIN = b"atlas-salient-content-v1\x00"


class StaleSalientBankError(ValueError):
    """A bank written by a pre-custody format: rebuild it from the live snapshot (never served)."""


def public_pointers(pointers: Mapping[int, Pointer]) -> dict[int, Pointer]:
    """`{unit_id: pointer}` minus every withheld path: the only units a salient bank may encode, score or return."""
    withheld: dict[str, bool] = {}
    out: dict[int, Pointer] = {}
    for u, p in pointers.items():
        sid = p.source_id
        if sid not in withheld:
            withheld[sid] = is_withheld_path(sid)
        if not withheld[sid]:
            out[int(u)] = p
    return out


def census_digest(census: Mapping[str, Any], source_id: str) -> str | None:
    """The snapshot's recorded whole-file sha256 for `source_id` (64 lowercase hex), else None (unverifiable)."""
    full = (census.get(source_id) or {}).get("content_sha256")
    return full if isinstance(full, str) and _HEX64_RE.fullmatch(full) else None


def expected_provenance_map(live_pointers: Mapping[int, Pointer], census: Mapping[str, Any]
                            ) -> dict[int, tuple[str, str]]:
    """`{unit_id: (span_sha256, whole_source_sha256)}` a served bank row must carry, for every live pointer whose
    span digest and census whole-file digest are both valid 64-hex (a unit without one is never servable)."""
    out: dict[int, tuple[str, str]] = {}
    for u, p in live_pointers.items():
        full = census_digest(census, p.source_id)
        if full is not None and isinstance(p.sha256, str) and _HEX64_RE.fullmatch(p.sha256):
            out[int(u)] = (p.sha256, full)
    return out


def word_id(word: str) -> int:
    """Stable 62-bit id of a lowercased word/identifier (tokenizer-independent)."""
    return int.from_bytes(hashlib.blake2b(word.lower().encode("utf-8"), digest_size=8).digest(), "little") & (
        (1 << 62) - 1)


@dataclass(frozen=True)
class TokenStates:
    summary: np.ndarray  # [H] fp32, L2-normalized
    token_vecs: np.ndarray  # [T, H] fp32, L2-normalized, one per word/identifier
    token_ids: np.ndarray  # [T] int64 (stable word ids)
    positions: np.ndarray  # [T] uint16 word positions


class TokenStateEncoder(Protocol):
    @property
    def model_id(self) -> str: ...

    @property
    def dim(self) -> int: ...

    def encode_tokens(self, texts: Sequence[str], *, is_query: bool = False) -> list[TokenStates]: ...


def _l2(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return np.divide(x, n, out=np.zeros_like(x), where=n > 0)


class LocalTokenStateEncoder:
    """Offline HF AutoModel/AutoTokenizer wrapper returning whole-word contextual states (zero downloads).

    Each `[A-Za-z0-9_]+` word/identifier = L2(l0_alpha * mean layer-0 + (1 - l0_alpha) * mean last-layer)
    over its overlapping subword tokens (each mean L2-normalized)."""

    def __init__(self, model_path: str | Path, *, pooling: str = "cls", doc_prefix: str = "",
                 query_prefix: str = BGE_QUERY_PREFIX, max_length: int = 256, batch_size: int = 32,
                 device: str = "cpu", trust_remote_code: bool = False, l0_alpha: float = 0.25,
                 pace_fn: Callable[[str], None] | None = None) -> None:
        if model_path is None:
            raise RuntimeError("local model snapshot not found")
        if pooling not in ("cls", "mean"):
            raise ValueError(f"pooling must be 'cls' or 'mean', got {pooling!r}")
        if not 0.0 <= float(l0_alpha) <= 1.0:
            raise ValueError(f"l0_alpha must be in [0, 1], got {l0_alpha!r}")
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        import torch
        from transformers import AutoModel, AutoTokenizer

        self._torch, self._path, self._device = torch, Path(model_path), device
        self._pooling, self._doc_prefix, self._query_prefix = pooling, doc_prefix, query_prefix
        self._max_length, self._batch_size, self._pace = int(max_length), int(batch_size), pace_fn
        self._l0_alpha = float(l0_alpha)
        kw = {"local_files_only": True, "trust_remote_code": trust_remote_code}
        self._tok = AutoTokenizer.from_pretrained(str(self._path), **kw)
        self._model = AutoModel.from_pretrained(str(self._path), **kw).to(device).eval()
        self._dim = int(self._model.config.hidden_size)
        self._special = np.array(sorted(set(self._tok.all_special_ids)), dtype=np.int64)

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def model_id(self) -> str:
        parts, slug = self._path.parts, self._path.name
        if len(parts) >= 3 and parts[-2] == "snapshots" and parts[-3].startswith("models--"):
            slug = f"{parts[-3][len('models--'):]}@{self._path.name[:12]}"
        return (f"hf-tok:{slug}:d={self._dim}:pool={self._pooling}:ml={self._max_length}:ws=1"
                f":l0={self._l0_alpha:.2f}")

    def encode_tokens(self, texts: Sequence[str], *, is_query: bool = False) -> list[TokenStates]:
        prefix = self._query_prefix if is_query else self._doc_prefix
        out: list[TokenStates] = []
        emb = getattr(self._model, "embeddings", None)  # layer-0 module (hidden_states[0]) on BERT-family
        if not isinstance(emb, self._torch.nn.Module):
            emb = None
        with self._torch.inference_mode():
            for i in range(0, len(texts), self._batch_size):
                if self._pace is not None:
                    self._pace(f"salient_tok_batch_{i}")
                batch = texts[i:i + self._batch_size]
                enc = self._tok([prefix + t for t in batch], padding=True, truncation=True,
                                max_length=self._max_length, return_tensors="pt", return_offsets_mapping=True)
                offs = enc.pop("offset_mapping").numpy()
                enc = enc.to(self._device)
                h0 = None
                if self._l0_alpha > 0.0 and emb is not None:
                    # hook == hidden_states[0] bit-exactly, without materializing every layer
                    cap: list[Any] = []
                    hook = emb.register_forward_hook(lambda _m, _i, o: cap.append(o))
                    try:
                        res = self._model(**enc)
                    finally:
                        hook.remove()
                    h0 = cap[0].float().cpu().numpy()
                else:
                    res = self._model(**enc, output_hidden_states=self._l0_alpha > 0.0)
                    if self._l0_alpha > 0.0:
                        h0 = res.hidden_states[0].float().cpu().numpy()
                hs = res.last_hidden_state.float()
                mask = enc["attention_mask"]
                if self._pooling == "cls":
                    pooled = hs[:, 0]
                else:
                    m = mask.unsqueeze(-1).float()
                    pooled = (hs * m).sum(1) / m.sum(1).clamp(min=1e-9)
                hs_np, pooled_np = hs.cpu().numpy(), _l2(pooled.cpu().numpy())
                ids, valid = enc["input_ids"].cpu().numpy(), mask.cpu().numpy().astype(bool)
                for r in range(hs_np.shape[0]):
                    # non-empty, non-special, non-pad subwords in text order (prefix words are never matched)
                    keep = valid[r] & ~np.isin(ids[r], self._special) & (offs[r, :, 1] > offs[r, :, 0])
                    st, en = offs[r, keep, 0], offs[r, keep, 1]
                    vl, v0, wids = self._word_pool(batch[r], len(prefix), st, en, hs_np[r][keep],
                                                   None if h0 is None else h0[r][keep])
                    vecs = vl if v0 is None else _l2(self._l0_alpha * v0 + (1.0 - self._l0_alpha) * vl)
                    n = len(wids)
                    out.append(TokenStates(pooled_np[r], vecs.reshape(n, self._dim), np.asarray(wids, np.int64),
                                           np.minimum(np.arange(n), 65535).astype(np.uint16)))
        return out

    @staticmethod
    def _word_pool(raw: str, shift: int, st: np.ndarray, en: np.ndarray, hl: np.ndarray, h0: np.ndarray | None
                   ) -> tuple[np.ndarray, np.ndarray | None, list[int]]:
        """Mean-pool subword states over each word span (offsets are monotone, so spans are contiguous)."""
        spans = [(m.start() + shift, m.end() + shift, m.group()) for m in _WORD_RE.finditer(raw)]
        if not spans or st.size == 0:
            z = np.zeros((0, hl.shape[-1]), np.float32)
            return z, None if h0 is None else z, []
        ws = np.array([a for a, _, _ in spans], np.int64)
        we = np.array([b for _, b, _ in spans], np.int64)
        lo = np.searchsorted(en, ws, side="right")  # first subword ending after the word start
        hi = np.searchsorted(st, we, side="left")  # first subword starting at/after the word end
        ok = hi > lo  # words truncated past max_length have no subwords -> dropped
        lo, hi, cnt = lo[ok], hi[ok], (hi - lo)[ok].astype(np.float64)[:, None]

        def pool(h: np.ndarray) -> np.ndarray:
            cs = np.concatenate([np.zeros((1, h.shape[-1])), np.cumsum(h.astype(np.float64), axis=0)])
            return _l2(((cs[hi] - cs[lo]) / cnt).astype(np.float32))

        wids = [word_id(w) for (_, _, w), k in zip(spans, ok) if k]
        return pool(hl), None if h0 is None else pool(h0), wids

    def close(self) -> None:
        self._model = None


def _quantize_int8(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=np.float32)
    scale = np.maximum(np.abs(x).max(axis=-1) / 127.0, 1e-6).astype(np.float16)
    q = np.clip(np.round(x / scale.astype(np.float32)[..., None]), -127, 127).astype(np.int8)
    return q, scale


def _dequantize_l2(q: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return _l2(q.astype(np.float32) * scale.astype(np.float32)[..., None])


# --------------------------------------------------------------------------- array-level reader


def masked_maxsim(slots: np.ndarray, mask: np.ndarray, q: np.ndarray, *, block_units: int = 512) -> np.ndarray:
    """[N, K, H] x [Q, H] -> [N, Q]: max over VALID slots only (units with no valid slot score 0)."""
    n, q_n = slots.shape[0], q.shape[0]
    out = np.zeros((n, q_n), dtype=np.float32)
    if n == 0 or q_n == 0 or slots.shape[1] == 0:
        return out
    has = mask.any(axis=1)
    k, h, step = slots.shape[1], slots.shape[2], max(int(block_units), 1)
    qt = q.T
    for s in range(0, n, step):
        e = min(s + step, n)
        flat = np.ascontiguousarray(slots[s:e]).reshape((e - s) * k, h)  # copies only if non-contiguous
        sim = np.where(mask[s:e, :, None], (flat @ qt).reshape(e - s, k, q_n), _MASK_FILL).max(axis=1)
        out[s:e] = np.where(has[s:e, None], sim, 0.0)
    return out


def hop1_arrays(summ: np.ndarray, slots: np.ndarray, mask: np.ndarray, q_sum: np.ndarray, q_tok: np.ndarray,
                q_idf: np.ndarray, *, block_units: int = 512) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    w = np.asarray(q_idf, dtype=np.float32) ** 2
    if w.size == 0 or float(w.sum()) <= 0.0:
        w = np.ones(q_tok.shape[0], dtype=np.float32)
    tok = (masked_maxsim(slots, mask, q_tok, block_units=block_units) @ w / max(float(w.sum()), 1e-12)
           if q_tok.shape[0] else np.zeros(slots.shape[0], dtype=np.float32))
    sem = (summ @ q_sum).astype(np.float32)
    return tok.astype(np.float32), sem, (W_TOK * tok + W_SEM * sem).astype(np.float32)


def hop2_arrays(slots: np.ndarray, mask: np.ndarray, pos: np.ndarray, slot_w: np.ndarray, slot_tid: np.ndarray,
                slot_is_bridge: np.ndarray, q_tok: np.ndarray, q_tids: np.ndarray, anchors: Sequence[int],
                anchor_w: Sequence[float], *, bridge_window: int = 12, block_units: int = 512) -> np.ndarray:
    """Non-query df>=2 connector slots near each anchor's best query-matching slot -> MaxSim median excess.

    Selection cascade per anchor (first non-empty wins): connector & near; near; connector; any
    non-query slot; any valid slot. `bridge_window` is in word positions."""
    q_tids = np.asarray(q_tids, dtype=np.int64)
    hop2 = np.zeros(slots.shape[0], dtype=np.float32)
    for a, wa in zip(anchors, anchor_w):
        valid = mask[a]
        if not valid.any():
            continue
        sq = (slots[a] @ q_tok.T).max(axis=1) if q_tok.shape[0] else np.zeros(valid.shape, np.float32)
        sq = np.where(valid, sq, _MASK_FILL)
        p = pos[a].astype(np.int64)
        near = np.abs(p - p[int(np.argmax(sq))]) <= int(bridge_window)
        not_q = ~np.isin(slot_tid[a], q_tids) if q_tids.size else np.ones_like(valid)
        br = slot_is_bridge[a]
        for sel in (valid & not_q & br & near, valid & not_q & near, valid & not_q & br, valid & not_q, valid):
            if sel.any():
                break
        bw = slot_w[a, sel].astype(np.float32) ** 2
        if float(bw.sum()) <= 0.0:
            bw = np.ones_like(bw)
        b_sc = masked_maxsim(slots, mask, slots[a, sel], block_units=block_units) @ bw / float(bw.sum())
        if b_sc.size > 1:
            other = np.delete(b_sc, a)
            base = float(np.median(other))
        else:
            base = 0.0
        b_excess = np.maximum(0.0, b_sc - base).astype(np.float32)
        b_excess[a] = 0.0  # neutral on anchor: never self-boosts and never penalizes hop-1 winners
        hop2 += np.float32(wa) * b_excess
    return hop2


def _ranked(uids: np.ndarray, score: np.ndarray) -> list[int]:
    return [int(uids[i]) for i in np.lexsort((uids, -score.astype(np.float64)))]


# --------------------------------------------------------------------------- bank


class SalientBank:
    """Immutable-on-read, custody-bound INT8 salient token-state bank (one atomic .npz).

    `integrity_verified`: True for an in-memory bank (built / synced / compiled) and for a loaded file whose
    `content_sha256` seal verified; False for a loaded file with no seal. An unsealed bank is never served
    (`has_unverified_rows`), never provenance-current, and never lends rows or IDF to `sync_from_snapshot`.
    The seal is an UNKEYED digest: it detects corruption and partial edits, not a writer who recomputes it."""

    _ARRAYS = ("unit_ids", "bindings", "summary_q", "summary_s", "slots_q", "slots_s", "slot_mask",
               "slot_pos", "slot_w", "slot_tid", "slot_is_bridge", "idf_token_ids", "idf_weights", "idf_df",
               "span_sha256", "source_sha256")
    # Per-row redaction provenance: the raw span digest and the census whole-file digest the row's whole-source
    # redaction was verified against ("" = unverified, e.g. a direct build(); such a row is never reused by sync).
    _PROVENANCE = ("span_sha256", "source_sha256")
    _G_ARRAYS = ("g_summary_q", "g_summary_s", "g_slots_q", "g_slots_s", "g_slot_mask")  # optional G = J(U)

    def __init__(self, meta: Mapping[str, Any], arrays: Mapping[str, np.ndarray], *,
                 integrity_verified: bool = True) -> None:
        self.model_id, self.dim = str(meta["model_id"]), int(meta["dim"])
        self.k_slots, self.epoch_id = int(meta["k_slots"]), int(meta["epoch_id"])
        self.n_idf_docs, self.idf_default = int(meta["n_idf_docs"]), float(meta["idf_default"])
        self.df_max_frac = float(meta["df_max_frac"])
        n = int(np.asarray(arrays["unit_ids"]).shape[0])
        if "g_slots_q" not in arrays:  # legacy v1 / uncompiled bank: empty world state (r_slots = 0)
            arrays = dict(arrays, g_summary_q=np.zeros((n, self.dim), np.int8), g_summary_s=np.ones(n, np.float16),
                          g_slots_q=np.zeros((n, 0, self.dim), np.int8), g_slots_s=np.zeros((n, 0), np.float16),
                          g_slot_mask=np.zeros((n, 0), bool))
        if any(k not in arrays for k in self._PROVENANCE):  # no recorded provenance: unverified, never reused
            arrays = {**{k: np.full(n, "", dtype="<U64") for k in self._PROVENANCE}, **arrays}
        for name in self._ARRAYS + self._G_ARRAYS:
            arr = np.array(arrays[name])
            arr.setflags(write=False)
            setattr(self, name, arr)
        self.r_slots = int(self.g_slots_q.shape[1])  # from the arrays, never from (possibly stale) metadata
        self._cache: tuple[np.ndarray, np.ndarray] | None = None
        self._g_cache: tuple[np.ndarray, np.ndarray] | None = None
        self.integrity_verified = bool(integrity_verified)

    def metadata(self) -> dict[str, Any]:
        return {"format": FORMAT, "model_id": self.model_id, "dim": self.dim, "k_slots": self.k_slots,
                "epoch_id": self.epoch_id, "n_idf_docs": self.n_idf_docs, "idf_default": self.idf_default,
                "df_max_frac": self.df_max_frac, "r_slots": self.r_slots}

    def __len__(self) -> int:
        return int(self.unit_ids.shape[0])

    def content_sha256(self) -> str:
        """Canonical digest of `metadata()` and every array in `_ARRAYS + _G_ARRAYS` (name, dtype, shape, raw
        bytes), each length-prefixed: the seal `save()` writes and `load()` verifies."""
        h = hashlib.sha256(_SEAL_DOMAIN)
        meta = json.dumps(self.metadata(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        h.update(len(meta).to_bytes(8, "little") + meta)
        for name in self._ARRAYS + self._G_ARRAYS:
            raw = np.asarray(getattr(self, name))  # hash the ORIGINAL shape: ascontiguousarray promotes 0-D to (1,)
            a = np.ascontiguousarray(raw)
            head = json.dumps([name, raw.dtype.str, list(raw.shape)], separators=(",", ":")).encode("utf-8")
            h.update(len(head).to_bytes(8, "little") + head + int(a.nbytes).to_bytes(8, "little"))
            h.update(a.reshape(-1).view(np.uint8))  # zero-copy byte view
        return h.hexdigest()

    # ---- construction
    @staticmethod
    def _idf_table(states: Sequence[TokenStates], df_max_frac: float
                   ) -> tuple[np.ndarray, np.ndarray, int, float, np.ndarray]:
        n = len(states)
        ids, df = (np.unique(np.concatenate([np.unique(s.token_ids) for s in states]), return_counts=True)
                   if n else (np.zeros(0, np.int64), np.zeros(0, np.int64)))
        df_cap = max(df_max_frac * n, min(0.5 * n, 4.0)) if n else 0.0
        w = np.where(df > df_cap, 0.0, np.log((n + 1.0) / (df + 1.0))).astype(np.float32)
        pos = w[w > 0.0]
        # Unseen query tokens get gentle below-median weight so OOV punctuation/question words
        # never swamp real corpus entities while still permitting semantic fallback.
        default = float(0.35 * np.median(pos)) if pos.size else 1.0
        return ids.astype(np.int64), w, n, default, df.astype(np.int64)

    @staticmethod
    def _idf_of(tok: np.ndarray, ids: np.ndarray, w: np.ndarray, default: float) -> np.ndarray:
        if ids.size == 0:
            return np.full(tok.shape, default, dtype=np.float32)
        j = np.clip(np.searchsorted(ids, tok), 0, ids.size - 1)
        return np.where(ids[j] == tok, w[j], default).astype(np.float32)

    @classmethod
    def _rows(cls, states: Sequence[TokenStates], k: int, dim: int,
              idf: tuple[np.ndarray, np.ndarray, float, np.ndarray]) -> dict[str, np.ndarray]:
        """Per unit: up to k//2 rare df>=2 connectors, then df<2 anchors, then connector backfill;
        each group by (-idf, pos); slots kept in text order. df is the frozen epoch table (unseen -> 0)."""
        ids, w_tab, default, df_tab = idf
        n = len(states)
        summ = np.zeros((n, dim), np.float32)
        slots = np.zeros((n, k, dim), np.float32)
        mask, spos, sw = np.zeros((n, k), bool), np.zeros((n, k), np.uint16), np.zeros((n, k), np.float16)
        tid, isb = np.full((n, k), -1, np.int64), np.zeros((n, k), bool)
        for i, s in enumerate(states):
            summ[i] = s.summary
            w = cls._idf_of(s.token_ids, ids, w_tab, default)
            d = cls._idf_of(s.token_ids, ids, df_tab, 0.0)  # same table lookup, frozen document frequency
            _, first = np.unique(s.token_ids, return_index=True)  # one slot per distinct token id
            cand = first[w[first] > 0.0]
            cand = cand[np.lexsort((cand, s.positions[cand], -w[cand]))]
            shared, uniq = cand[d[cand] >= 2], cand[d[cand] < 2]
            n_sh = min(shared.size, k // 2)
            take_u = uniq[:k - n_sh]
            cand = np.concatenate([shared[:n_sh], take_u, shared[n_sh:n_sh + k - n_sh - take_u.size]])
            cand.sort()  # preserve token order
            m = cand.size
            slots[i, :m], mask[i, :m] = s.token_vecs[cand], True
            spos[i, :m], sw[i, :m] = s.positions[cand], w[cand]
            tid[i, :m], isb[i, :m] = s.token_ids[cand], d[cand] >= 2
        sq, ss = _quantize_int8(summ)
        lq, ls = _quantize_int8(slots)
        return {"summary_q": sq, "summary_s": ss, "slots_q": lq, "slots_s": ls, "slot_mask": mask,
                "slot_pos": spos, "slot_w": sw, "slot_tid": tid, "slot_is_bridge": isb}

    @classmethod
    def _assemble(cls, meta: dict[str, Any], uids: Sequence[int], binds: Sequence[str],
                  rows: Mapping[str, np.ndarray], idf_ids: np.ndarray, idf_w: np.ndarray, idf_df: np.ndarray,
                  provenance: Sequence[tuple[str, str]]) -> "SalientBank":
        u = np.asarray(uids, dtype=np.int64)
        if np.unique(u).size != u.size:
            raise ValueError("duplicate unit_ids")
        if len(provenance) != u.size:
            raise ValueError("one (span_sha256, source_sha256) provenance pair per row")
        order = np.argsort(u, kind="stable")
        prov = np.asarray([tuple(x) for x in provenance], dtype="<U64").reshape(u.size, 2)
        arrays = {k: np.asarray(v)[order] for k, v in rows.items()}
        arrays.update(unit_ids=u[order], bindings=np.asarray(list(binds), dtype="<U64")[order],
                      idf_token_ids=idf_ids, idf_weights=idf_w, idf_df=idf_df,
                      span_sha256=prov[order, 0], source_sha256=prov[order, 1])
        return cls(meta, arrays)

    @classmethod
    def _build_rows(cls, uids: Sequence[int], binds: Sequence[str], texts: Sequence[str],
                    provenance: Sequence[tuple[str, str]], encoder: TokenStateEncoder, *, k_slots: int,
                    epoch_id: int, df_max_frac: float) -> "SalientBank":
        """Fresh epoch bank over texts that are ALREADY public and redacted (callers: build, sync_from_snapshot)."""
        order = np.argsort(np.asarray(uids, dtype=np.int64), kind="stable")
        states = encoder.encode_tokens([texts[i] for i in order]) if len(order) else []
        ids, w, n_docs, default, df = cls._idf_table(states, float(df_max_frac))
        meta = {"model_id": encoder.model_id, "dim": int(encoder.dim), "k_slots": int(k_slots),
                "epoch_id": int(epoch_id), "n_idf_docs": n_docs, "idf_default": default,
                "df_max_frac": float(df_max_frac)}
        return cls._assemble(meta, [int(uids[i]) for i in order], [str(binds[i]) for i in order],
                             cls._rows(states, int(k_slots), int(encoder.dim), (ids, w, default, df)), ids, w, df,
                             [provenance[i] for i in order])

    @classmethod
    def build(cls, unit_ids: Sequence[int], bindings: Sequence[str], texts: Sequence[str],
              encoder: TokenStateEncoder, *, source_ids: Sequence[str], k_slots: int = 16, epoch_id: int = 0,
              df_max_frac: float = 0.15) -> "SalientBank":
        """Bank over caller-supplied texts, which are untrusted: units on a withheld path (`is_withheld_path`) are
        dropped, every text is v3-redacted (`redact_source_bytes_v3`) before encoding, and every row records EMPTY
        (unverified) provenance, so `sync_from_snapshot` never reuses it and re-encodes it from verified bytes."""
        if not (len(unit_ids) == len(bindings) == len(texts) == len(source_ids)):
            raise ValueError("unit_ids, bindings, texts, source_ids must align")
        keep = [i for i in range(len(unit_ids)) if not is_withheld_path(str(source_ids[i]))]
        texts_red = [redact_source_bytes_v3(str(texts[i]).encode("utf-8", "surrogatepass"))[0]
                     .decode("utf-8", errors="replace") for i in keep]
        return cls._build_rows([int(unit_ids[i]) for i in keep], [str(bindings[i]) for i in keep], texts_red,
                               [("", "")] * len(keep), encoder, k_slots=int(k_slots), epoch_id=int(epoch_id),
                               df_max_frac=float(df_max_frac))

    @classmethod
    def sync_from_snapshot(cls, snapshot: Any, sources_bytes: Mapping[str, bytes], encoder: TokenStateEncoder,
                           *, existing: "SalientBank | None" = None, k_slots: int = 16,
                           df_max_frac: float = 0.15) -> tuple["SalientBank", dict[str, int]]:
        """Sync U to the live snapshot. Withheld paths are excluded before anything is read. Each source's raw
        bytes must match its snapshot census whole-file digest (a missing or malformed digest fails closed:
        context-dependent redaction cannot be verified) and each span its sha256, BEFORE the shared whole-source
        v3 redaction is computed once and sliced at the span: raw bytes are never encoded. An existing row is
        reused only when its binding, its recorded span digest and its recorded verified whole-file digest all
        still match the snapshot (rows from a direct `build()` carry no verified provenance: never reused), and
        only from an `integrity_verified` bank (an unsealed file lends neither rows nor its IDF table).
        Same-epoch sync is incremental: kept rows and the frozen epoch IDF / connector table are reused, so a
        withdrawn source's rows are dropped but its IDF statistics persist until the epoch rotates. Full IDF and
        connector unlearning of withdrawn sources requires `snapshot.maintain(rotate_epoch=True)`, which forces
        a fresh rebuild here."""
        snap = snapshot.freeze()  # single pin
        all_live = {int(u): snap.pointers[int(u)] for u in snap.active_ids}
        live = public_pointers(all_live)
        epoch = int(snap.epoch_id)
        census = getattr(snap, "source_census", None) or {}
        # An unsealed (unverified-integrity) bank never lends rows, its IDF table, or a no-op return.
        reuse = existing is not None and existing.integrity_verified and (
            existing.model_id, existing.k_slots, existing.epoch_id, existing.df_max_frac) == (
            encoder.model_id, int(k_slots), epoch, float(df_max_frac))
        n_old = len(existing) if existing is not None else 0
        keep = existing._reusable_rows(live, census) if reuse and existing is not None else []
        kept_ids = {int(existing.unit_ids[i]) for i in keep} if keep and existing is not None else set()
        # Same-config empty bank and nothing live to encode below: a clean no-op (no re-encode, no new epoch).
        noop_empty = reuse and n_old == 0
        # Zero verified rows to keep: rebuild fresh, never inheriting an IDF table derived from unverified rows
        # (nor an EMPTY one from an empty bank: new rows always get a fresh, non-empty epoch IDF table).
        reuse = reuse and bool(keep)
        report = {"n_live": len(live), "reused": len(keep), "encoded": 0, "dropped": n_old - len(keep),
                  "skipped_mismatch": 0, "skipped_missing": 0, "skipped_unverified": 0,
                  "skipped_withheld": len(all_live) - len(live), "rebuilt_epoch": int(not reuse)}
        redacted: dict[str, bytes | None] = {}  # source_id -> whole-source redaction (None: source failed its digest)
        todo: list[tuple[int, str, str, tuple[str, str]]] = []
        for u in sorted(live):
            if u in kept_ids:
                continue
            p, raw = live[u], sources_bytes.get(live[u].source_id)
            if raw is None:
                report["skipped_missing"] += 1
                continue
            full = census_digest(census, p.source_id)
            if full is None:
                report["skipped_unverified"] += 1  # fail closed: no whole-file digest, redaction context unverifiable
                continue
            if p.source_id not in redacted:  # once per source: whole-file digest, then ONE shared redaction
                whole = bytes(raw)
                ok = hmac.compare_digest(hashlib.sha256(whole).hexdigest(), full)
                redacted[p.source_id] = redact_source_bytes_v3(whole)[0] if ok else None
            red = redacted[p.source_id]
            if red is None or hashlib.sha256(raw[p.byte_start:p.byte_end]).hexdigest() != p.sha256:
                report["skipped_mismatch"] += 1  # fail closed: never encode unverified bytes
                continue
            todo.append((u, p.binding_sha256, red[p.byte_start:p.byte_end].decode("utf-8", errors="replace"),
                         (p.sha256, full)))
        report["encoded"] = len(todo)
        if noop_empty and not todo:
            assert existing is not None
            report["rebuilt_epoch"] = 0
            return existing, report
        if not reuse:
            bank = cls._build_rows([t[0] for t in todo], [t[1] for t in todo], [t[2] for t in todo],
                                   [t[3] for t in todo], encoder, k_slots=int(k_slots), epoch_id=epoch,
                                   df_max_frac=float(df_max_frac))
            return bank, report
        assert existing is not None
        if not todo and report["dropped"] == 0:
            return existing, report  # no-op: nothing to add or drop -> reuse the immutable bank as-is
        states = encoder.encode_tokens([t[2] for t in todo]) if todo else []
        new = cls._rows(states, existing.k_slots, existing.dim,
                        (existing.idf_token_ids, existing.idf_weights, existing.idf_default, existing.idf_df))
        rows = {k: np.concatenate([getattr(existing, k)[keep], new[k]]) for k in new}
        uids = [int(existing.unit_ids[i]) for i in keep] + [t[0] for t in todo]
        binds = [str(existing.bindings[i]) for i in keep] + [t[1] for t in todo]
        prov = [(str(existing.span_sha256[i]), str(existing.source_sha256[i])) for i in keep] + [t[3] for t in todo]
        meta = {k: v for k, v in existing.metadata().items() if k != "format"}
        return cls._assemble(meta, uids, binds, rows, existing.idf_token_ids, existing.idf_weights,
                             existing.idf_df, prov), report

    def _reusable_rows(self, live: Mapping[int, Pointer], census: Mapping[str, Any]) -> list[int]:
        """Row indices whose unit is live with the same binding, the same span digest, and a recorded VERIFIED
        whole-file digest equal to the snapshot's census digest (missing census digest -> never reusable).
        An unsealed bank has no reusable rows."""
        out: list[int] = []
        if not self.integrity_verified:
            return out
        for i, u in enumerate(self.unit_ids.tolist()):
            p = live.get(int(u))
            if p is None or str(self.bindings[i]) != p.binding_sha256 or str(self.span_sha256[i]) != p.sha256:
                continue
            full = census_digest(census, p.source_id)
            if full is not None and str(self.source_sha256[i]) == full:
                out.append(i)
        return out

    def provenance_current(self, snapshot: Any) -> bool:
        """True when EVERY row is reusable against `snapshot` (public, same binding, verified redaction provenance
        matching its census): the only condition under which a bank may skip `sync_from_snapshot`."""
        if not self.integrity_verified:
            return False  # an unsealed bank never skips sync (even an empty one)
        snap = snapshot.freeze()
        live = public_pointers({int(u): snap.pointers[int(u)] for u in snap.active_ids})
        return len(self._reusable_rows(live, getattr(snap, "source_census", None) or {})) == len(self)

    def _provenance_ok(self, expected: Mapping[int, tuple[str, str]]) -> np.ndarray:
        """Per row: unit in `expected`, both recorded digests valid 64-hex, and equal to `expected[unit]`."""
        ok = np.zeros(len(self), dtype=bool)
        for i, (u, sp, so) in enumerate(zip(self.unit_ids.tolist(), self.span_sha256.tolist(),
                                            self.source_sha256.tolist())):
            want = expected.get(int(u))
            ok[i] = bool(want is not None and _HEX64_RE.fullmatch(sp) and _HEX64_RE.fullmatch(so)
                         and hmac.compare_digest(sp, str(want[0])) and hmac.compare_digest(so, str(want[1])))
        return ok

    def _admission_mask(self, active_bindings: Mapping[int, str], *,
                        expected_provenance: Mapping[int, tuple[str, str]] | None,
                        allow_unverified: bool, caller: str) -> np.ndarray:
        """Apply the same integrity/provenance gate before any public scoring path encodes a query."""
        if expected_provenance is None and not allow_unverified:
            raise ValueError(f"{caller} requires expected_provenance (or explicit allow_unverified=True for "
                             "synthetic tests)")
        if expected_provenance is not None and not self.integrity_verified:
            raise ValueError(f"{caller} refuses an unsealed salient bank (no verified content_sha256); "
                             "re-run maintain")
        admit = np.array([int(u) in active_bindings and active_bindings[int(u)] == b
                          for u, b in zip(self.unit_ids.tolist(), self.bindings.tolist())], dtype=bool)
        if expected_provenance is not None:
            admit &= self._provenance_ok(expected_provenance)
        return admit

    def has_unverified_rows(self, live_pointers: Mapping[int, Pointer], census: Mapping[str, Any]) -> bool:
        """True when any row whose unit is live in `live_pointers` lacks valid verified provenance or disagrees with
        the live span digest / census whole-file digest (rows of non-live units stay the custody gate's job).
        Always True for an unsealed bank (no verified `content_sha256`): it is never servable."""
        if not self.integrity_verified:
            return True
        ok = self._provenance_ok(expected_provenance_map(live_pointers, census))
        return any(int(u) in live_pointers and not ok[i] for i, u in enumerate(self.unit_ids.tolist()))

    # ---- persistence
    def save(self, path: str | Path) -> Path:
        """Atomic write of every U and G array plus metadata. An `integrity_verified` bank is sealed with
        `content_sha256`; an unsealed bank is written unsealed (a load/save round trip never launders it)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.tmp-{os.getpid()}-{uuid.uuid4().hex[:8]}")
        try:
            with open(tmp, "wb") as f:
                meta = self.metadata()
                if self.integrity_verified:
                    meta["content_sha256"] = self.content_sha256()
                np.savez(f, metadata_json=np.array(json.dumps(meta, sort_keys=True)),
                         **{k: getattr(self, k) for k in self._ARRAYS + self._G_ARRAYS})
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)
        finally:
            if tmp.exists():
                tmp.unlink()
        return path

    @classmethod
    def load(cls, path: str | Path) -> "SalientBank":
        with np.load(Path(path), allow_pickle=False) as z:
            meta = json.loads(str(z["metadata_json"]))
            if meta.get("format") in _LEGACY_FORMATS:
                raise StaleSalientBankError(f"pre-custody salient bank {meta.get('format')!r} (may hold unredacted "
                                            f"or withheld spans); rebuild it as {FORMAT}")
            if meta.get("format") != FORMAT:
                raise ValueError(f"not an {FORMAT} bank: {meta.get('format')!r}")
            names = cls._ARRAYS + (cls._G_ARRAYS if "g_slots_q" in z.files else ())
            # A missing seal (legacy / stripped file) loads UNSEALED: never served, reused or provenance-current.
            sealed = "content_sha256" in meta
            seal = meta.pop("content_sha256", None)
            # Provenance columns may be absent (an early v2 bank): __init__ marks those rows unverified.
            bank = cls(meta, {k: z[k] for k in names if k in z.files or k not in cls._PROVENANCE},
                       integrity_verified=sealed)
        if sealed and not (isinstance(seal, str) and _HEX64_RE.fullmatch(seal)
                           and hmac.compare_digest(seal, bank.content_sha256())):
            raise ValueError("Salient bank integrity check failed (content_sha256 mismatch)")
        return bank

    # ---- query
    def _mats(self) -> tuple[np.ndarray, np.ndarray]:
        if self._cache is None:
            self._cache = (_dequantize_l2(self.summary_q, self.summary_s), _dequantize_l2(self.slots_q, self.slots_s))
        return self._cache

    def _g_mats(self) -> tuple[np.ndarray, np.ndarray]:
        if self._g_cache is None:
            self._g_cache = (_dequantize_l2(self.g_summary_q, self.g_summary_s),
                             _dequantize_l2(self.g_slots_q, self.g_slots_s))
        return self._g_cache

    def compile_world_state(self, *, r_slots: int = 8, local_window: int = 16, min_excess: float = 0.06,
                            dense_cands: int = 48, top_per_connector: int = 2) -> "SalientBank":
        """Query-independent, row-permutation-invariant world state G = J(U), compiled once at maintain() time.

        For unit i and each df>=2 connector slot c, the top `top_per_connector` candidate units j (by best valid
        slot cosine, ties by unit_id) whose score beats the candidate median by >= `min_excess` propagate their
        valid slots within `local_window` word positions of the match (tids already in i excluded), priority
        ex * sw[i, c] * sw[j, k]. G[i] = top `r_slots` distinct tids by (-priority, tid) (U's INT8 codes copied
        verbatim); g_summary[i] = L2(sum of ex * sw[i, c] * summary[j]) over donor picks. Orderings use
        unit_id / tid / slot index only, never row index. Reads only U: zero raw bytes, zero queries."""
        summ, slots = self._mats()
        uids, mask, spos = self.unit_ids, self.slot_mask, self.slot_pos.astype(np.int64)
        sw, stids, conn_m = self.slot_w.astype(np.float32), self.slot_tid, self.slot_mask & self.slot_is_bridge
        n, k, h, r, dc = len(self), self.k_slots, self.dim, max(int(r_slots), 0), int(dense_cands)
        gq, gs, gm = np.zeros((n, r, h), np.int8), np.zeros((n, r), np.float16), np.zeros((n, r), bool)
        g_summ, live = np.zeros((n, h), np.float32), mask.any(axis=1)
        canon = np.argsort(uids, kind="stable")  # rows in unit_id order
        dense = n > dc + 1
        if dense:
            c_mean = _l2(np.einsum("nk,nkh->nh", sw**2 * conn_m, slots))
            inv: dict[int, list[int]] = {}
            for row in canon.tolist():  # tid -> rows in unit_id order
                for t in np.unique(stids[row, conn_m[row]]).tolist():
                    inv.setdefault(t, []).append(row)
            cap = max(32.0, 0.05 * n)  # boilerplate connectors never blow up the candidate pool
            inv = {t: v for t, v in inv.items() if len(v) <= cap}
        for i in range(n if r else 0):
            conn = np.flatnonzero(conn_m[i])
            if not conn.size:
                continue
            if dense:
                sc = (0.5 * (summ @ summ[i]) + 0.5 * (c_mean @ c_mean[i])).astype(np.float64)
                sc[i] = -np.inf
                shared = [row for t in stids[i, conn].tolist() for row in inv.get(t, ())]
                js = np.unique(np.concatenate([np.lexsort((uids, -sc))[:dc], np.asarray(shared, np.int64)]))
                js = js[(js != i) & live[js]]
                js = js[np.argsort(uids[js], kind="stable")]
            else:
                js = canon[(canon != i) & live[canon]]
            if not js.size:
                continue
            m_n, ujs = js.size, uids[js]
            sim = (np.ascontiguousarray(slots[js]).reshape(m_n * k, h) @ slots[i, conn].T).reshape(m_n, k, conn.size)
            sim = np.where(mask[js][:, :, None], sim, _MASK_FILL)
            best_k = sim.argmax(axis=1)  # [M, C]; ties -> lowest slot index (slot order is per-unit canonical)
            best_s = np.take_along_axis(sim, best_k[:, None, :], axis=1)[:, 0, :].astype(np.float64)
            own, ent = stids[i, mask[i]], {}
            for c in range(conn.size):
                col = best_s[:, c]
                med, cw = float(np.median(col)), float(sw[i, conn[c]])
                for m in np.lexsort((ujs, -col))[:int(top_per_connector)].tolist():
                    ex = float(col[m]) - med
                    if ex < float(min_excess):
                        break  # sorted by score: every later candidate has a smaller excess
                    j, couple = int(js[m]), ex * cw
                    g_summ[i] += np.float32(couple) * summ[j]
                    near = mask[j] & (np.abs(spos[j] - spos[j, best_k[m, c]]) <= int(local_window))
                    for kk in np.flatnonzero(near & ~np.isin(stids[j], own)).tolist():
                        t = int(stids[j, kk])
                        key = (-couple * float(sw[j, kk]), t, int(uids[j]), kk)
                        if t not in ent or key < ent[t][0]:
                            ent[t] = (key, j)  # dedupe by tid, keep max priority
            for s, (key, j) in enumerate(sorted(ent.values())[:r]):
                gq[i, s], gs[i, s], gm[i, s] = self.slots_q[j, key[3]], self.slots_s[j, key[3]], True
        sq, ss = _quantize_int8(_l2(g_summ))
        arrays = {name: getattr(self, name) for name in self._ARRAYS}
        arrays.update(g_summary_q=sq, g_summary_s=ss, g_slots_q=gq, g_slots_s=gs, g_slot_mask=gm)
        return type(self)({k_: v for k_, v in self.metadata().items() if k_ != "format"}, arrays,
                          integrity_verified=self.integrity_verified)

    def score_one_pass(self, query_text: str, encoder: TokenStateEncoder, active_bindings: Mapping[int, str], *,
                       use_world_state: bool = True, g_weight: float = 0.85, block_units: int = 512,
                       expected_epoch_id: int | None = None,
                       expected_provenance: Mapping[int, tuple[str, str]] | None = None,
                       allow_unverified: bool = False) -> dict[str, Any]:
        """ONE query pass, zero query-time hops: total = hop1(U) + g_weight * median-excess hop1(G).
        Same fail-closed custody gate and all-admitted zero-copy fast path as `score_two_hop`.
        `expected_epoch_id` (the live snapshot epoch) fences G when the bank was built for another epoch.
        `expected_provenance` (`expected_provenance_map`; snapshot-backed serving always passes it): a row is
        admitted only when its recorded (span, whole-source) digests are valid and equal its entry; a failing row
        is excluded from direct scoring and, like any excluded row, fences G. Fail-closed default: omitting it
        raises unless `allow_unverified=True` (synthetic / offline use only); passing it on an unsealed bank
        (`integrity_verified` False) always raises."""
        t0 = time.perf_counter()
        admit = self._admission_mask(active_bindings, expected_provenance=expected_provenance,
                                     allow_unverified=allow_unverified, caller="score_one_pass")
        if encoder.model_id != self.model_id:
            raise ValueError(f"encoder {encoder.model_id!r} does not match bank {self.model_id!r}")
        rows = np.flatnonzero(admit)  # custody gate BEFORE any scoring
        sel = (lambda a: a) if rows.size == admit.size else (lambda a: a[rows])  # noqa: E731
        qs = encoder.encode_tokens([query_text], is_query=True)[0]
        summ_all, slots_all = self._mats()
        uids, binds, summ, slots, mask = (sel(a) for a in (self.unit_ids, self.bindings, summ_all, slots_all,
                                                           self.slot_mask))
        q_sum, q_tok = np.asarray(qs.summary, np.float32), np.asarray(qs.token_vecs, np.float32).reshape(-1, self.dim)
        q_idf = self.query_idf(qs.token_ids)
        _, _, u_sc = hop1_arrays(summ, slots, mask, q_sum, q_tok, q_idf, block_units=block_units)
        g_ex = np.zeros(uids.shape[0], np.float32)
        bank_ids, active_ids = set(self.unit_ids.tolist()), set(active_bindings)
        # The compiled G is a function of the complete active U, not only of the rows that
        # happen to remain in this bank. Fence it when the active map contains additions too.
        epoch_ok = expected_epoch_id is None or int(expected_epoch_id) == self.epoch_id
        all_admitted = rows.size == admit.size and active_ids == bank_ids and epoch_ok
        # Fail-closed G custody: G carries cross-unit slots from compiled donors; if any bank row
        # changed, the active set differs, or the snapshot epoch rotated, fence G off until recompiled.
        g_fenced = bool(use_world_state and self.r_slots > 0 and not all_admitted)
        if use_world_state and self.r_slots > 0 and all_admitted:
            g_summ, g_slots = self._g_mats()
            g_mask = self.g_slot_mask
            _, _, g_sc = hop1_arrays(g_summ, g_slots, g_mask, q_sum, q_tok, q_idf, block_units=block_units)
            has = g_mask.any(axis=1)
            if has.any():
                med = np.float32(np.median(g_sc[has]))
                g_ex = np.where(has, np.maximum(0.0, g_sc - med), 0.0).astype(np.float32)
        total = (u_sc + np.float32(g_weight) * g_ex).astype(np.float32)
        ranked_g = _ranked(uids, g_ex)
        return {"unit_ids": [int(u) for u in uids], "bindings": binds, "u_scores": u_sc, "g_scores": g_ex,
                "hop2_scores": g_ex, "total_scores": total, "ranked_u": _ranked(uids, u_sc), "ranked_g": ranked_g,
                "ranked_hop2": ranked_g, "ranked_total": _ranked(uids, total), "n_admitted": int(rows.size),
                "n_excluded": int(admit.size - rows.size),
                "n_active_unrepresented": len(active_ids - bank_ids), "g_fenced": g_fenced,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3)}

    def query_idf(self, token_ids: np.ndarray) -> np.ndarray:
        return self._idf_of(np.asarray(token_ids, np.int64), self.idf_token_ids, self.idf_weights, self.idf_default)

    def score_two_hop(self, query_text: str, encoder: TokenStateEncoder, active_bindings: Mapping[int, str], *,
                      top_anchors: int = 4, bridge_window: int = 12, block_units: int = 512,
                      anchor_unit_ids: Sequence[int] | None = None,
                      expected_provenance: Mapping[int, tuple[str, str]] | None = None,
                      allow_unverified: bool = False) -> dict[str, Any]:
        """`anchor_unit_ids` (optional): live unit ids to use as hop-2 anchors (admitted only, order kept,
        up to `top_anchors`); falls back to the top hop-1 anchors when none is admitted.
        `expected_provenance` uses the same span/whole-source digests as `score_one_pass` and is required by
        default. Rows with a stale or malformed digest are excluded before query encoding. An unsealed bank is
        refused whenever provenance is supplied. `allow_unverified=True` is only for explicit synthetic/offline
        comparisons that cannot provide snapshot-backed provenance."""
        t0 = time.perf_counter()
        admit = self._admission_mask(active_bindings, expected_provenance=expected_provenance,
                                     allow_unverified=allow_unverified, caller="score_two_hop")
        if encoder.model_id != self.model_id:
            raise ValueError(f"encoder {encoder.model_id!r} does not match bank {self.model_id!r}")
        rows = np.flatnonzero(admit)  # custody gate BEFORE any scoring
        qs = encoder.encode_tokens([query_text], is_query=True)[0]
        summ_all, slots_all = self._mats()
        if rows.size == admit.size:  # all admitted: zero-copy views
            uids, binds, summ, slots = self.unit_ids, self.bindings, summ_all, slots_all
            mask, pos, sw = self.slot_mask, self.slot_pos, self.slot_w
            stids, sbridge = self.slot_tid, self.slot_is_bridge
        else:
            uids, binds, summ, slots = self.unit_ids[rows], self.bindings[rows], summ_all[rows], slots_all[rows]
            mask, pos, sw = self.slot_mask[rows], self.slot_pos[rows], self.slot_w[rows]
            stids, sbridge = self.slot_tid[rows], self.slot_is_bridge[rows]
        q_tok = np.asarray(qs.token_vecs, np.float32).reshape(-1, self.dim)
        tok, sem, hop1 = hop1_arrays(summ, slots, mask, np.asarray(qs.summary, np.float32), q_tok,
                                     self.query_idf(qs.token_ids), block_units=block_units)
        n_top = max(int(top_anchors), 0)
        top = np.zeros(0, np.int64)
        if anchor_unit_ids is not None and n_top:
            row_of = {int(u): i for i, u in enumerate(uids.tolist())}
            top = np.array(list(dict.fromkeys(row_of[int(u)] for u in anchor_unit_ids if int(u) in row_of))[:n_top],
                           dtype=np.int64)
        if not top.size:
            top = np.lexsort((uids, -hop1.astype(np.float64)))[:n_top]
        if top.size:
            z = hop1[top].astype(np.float64) * ANCHOR_TEMP
            u_w = np.exp(z - z.max())
            u_w /= u_w.sum()
        else:
            u_w = np.zeros(0)
        hop2 = hop2_arrays(slots, mask, pos, sw, stids, sbridge, q_tok, qs.token_ids,
                           top.tolist(), u_w.tolist(), bridge_window=bridge_window, block_units=block_units)
        total = (hop1 + W_HOP2 * hop2).astype(np.float32)
        return {"unit_ids": [int(u) for u in uids], "bindings": binds,  # array view, aligned with unit_ids
                "hop1_scores": hop1, "hop2_scores": hop2, "tok_scores": tok, "sem_scores": sem,
                "total_scores": total, "ranked_hop1": _ranked(uids, hop1), "ranked_hop2": _ranked(uids, hop2),
                "ranked_total": _ranked(uids, total), "n_admitted": int(rows.size),
                "n_excluded": int(admit.size - rows.size), "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3)}


def merge_salient_hop2(hop1_res: Any, salient_out: Mapping[str, Any], snapshot_pointers_map: Mapping[int, Pointer],
                       *, k: int = 10, hop2_quota: int = 3, max_per_source: int | None = None
                       ) -> tuple[tuple[Pointer, ...], tuple[str, ...], tuple[float, ...], int]:
    """`engine.merge_two_hop` contract with salient hop-2: first k-q2 hop-1 pointers, up to q2 NEW
    hop-2 pointers (absent from every hop-1 pointer; uids without a live pointer, or whose live binding
    differs from the scored `bindings`, are skipped fail-closed), then the hop-1 tail as backfill.
    A fenced G (`g_fenced`) returns pure hop-1; hop-2 candidates with score <= 0 never displace hop-1.
    A withheld-path pointer (`is_withheld_path`) is never returned, from hop-1 or hop-2.
    Optional `max_per_source` is a soft cap across the merged result: over-cap pointers backfill only
    when fewer than `k` under-cap candidates exist. Zero fitted weights."""
    k = max(int(k), 0)
    cap = None if (max_per_source is None or int(max_per_source) < 1) else int(max_per_source)
    h1 = [item for item in zip(hop1_res.pointers, hop1_res.pointer_roles, hop1_res.pointer_scores)
          if not is_withheld_path(item[0].source_id)]
    if salient_out.get("g_fenced"):
        if cap is None:
            out = h1[:k]
        else:
            out = []
            overflow: list[tuple[Pointer, str, float]] = []
            source_counts: dict[str, int] = {}
            for item in h1:
                if len(out) >= k:
                    break
                source_id = item[0].source_id
                if source_counts.get(source_id, 0) < cap:
                    out.append(item)
                    source_counts[source_id] = source_counts.get(source_id, 0) + 1
                else:
                    overflow.append(item)
            if len(out) < k:
                out.extend(overflow[: k - len(out)])
        return (tuple(p for p, _, _ in out), tuple(r for _, r, _ in out),
                tuple(float(s) for _, _, s in out), 0)
    q2 = min(max(int(hop2_quota), 0), k)
    n1 = k - q2
    out: list[tuple[Pointer, str, float]] = []
    src_counts: dict[str, int] = {}
    overflow_h1_head: list[tuple[Pointer, str, float]] = []
    for item in h1[:n1]:
        source_id = item[0].source_id
        if cap is not None and src_counts.get(source_id, 0) >= cap:
            overflow_h1_head.append(item)
            continue
        out.append(item)
        src_counts[source_id] = src_counts.get(source_id, 0) + 1
    hop1_ids = {p.unit_id for p in hop1_res.pointers}
    score = dict(zip(salient_out["unit_ids"], np.asarray(salient_out["hop2_scores"]).tolist()))
    scored_bind = dict(zip(salient_out["unit_ids"], np.asarray(salient_out["bindings"]).tolist()))
    added = 0
    overflow_h2: list[tuple[Pointer, str, float]] = []
    for uid in salient_out["ranked_hop2"]:
        if added >= q2:
            break
        if float(score[uid]) <= 0.0:
            continue  # never inject a 0-score hop-2 pointer; the hop-1 tail backfills instead
        p = snapshot_pointers_map.get(int(uid))
        if p is None or p.binding_sha256 != scored_bind.get(int(uid)) or is_withheld_path(p.source_id):
            continue  # no live pointer, binding changed since scoring, or withheld path -> fail closed
        if p.unit_id in hop1_ids or any(p.unit_id == o[0].unit_id for o in out):
            continue
        if cap is not None and src_counts.get(p.source_id, 0) >= cap:
            overflow_h2.append((p, "hop2", float(score[uid])))
            continue
        out.append((p, "hop2", float(score[uid])))
        src_counts[p.source_id] = src_counts.get(p.source_id, 0) + 1
        added += 1
    overflow_h1: list[tuple[Pointer, str, float]] = []
    for item in h1[n1:]:
        if len(out) >= k:
            break
        if cap is not None and src_counts.get(item[0].source_id, 0) >= cap:
            overflow_h1.append(item)
            continue
        out.append(item)
        src_counts[item[0].source_id] = src_counts.get(item[0].source_id, 0) + 1
    if len(out) < k and cap is not None:
        for item in overflow_h1_head:
            if len(out) >= k:
                break
            out.append(item)
        for item in overflow_h2:
            if len(out) >= k or added >= q2:
                break
            out.append(item)
            added += 1
        for item in overflow_h1:
            if len(out) >= k:
                break
            out.append(item)
    return (tuple(p for p, _, _ in out), tuple(r for _, r, _ in out), tuple(float(s) for _, _, s in out), added)
