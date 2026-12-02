"""Co-evolution V2: directed, identity-preserving, scalable latent state and local WSP reader.

Redesigns v1 (frozen in model.py) to close every structural ceiling found in Round 1 reviews:
- 4 typed directed relation channels (SEQ_NEXT, SEQ_PREV, CROSS_BRIDGE, AUTHORITY) with
  asymmetric outgoing/incoming projections (fixing left<->right and source<->target invariance).
- Corpus-centered, focal-identity-preserving latent codes z_out / z_in that satisfy the
  A/reader/FIX_ROUND2.md >= 80% identity bar without relying on the frozen donor skip path.
- Asymmetric query-to-document projection and closed-form residual-need operator
  r_need(q, s) = norm(q @ W_q2 - f_s @ W_sub) fit on real search_query -> evidence pairs.
- Unbounded-reach focal-conditioned transport with equal-width deduplicated metered union
  (breaking v1's +/-0.15*tanh reachability ceiling from coevolve_score_envelope.py).
- Packed int4 direct donor keys + int8 role states + bounded sparse CSR edges so full
  4.73M-unit ICICI deployment stays <= 4.00 GB.
- Zero-collision semantic corpus-term scoring preserving structured domain identifiers
  (RBI/..., MCB/..., RFC ..., hyphenated IDs) and 6-dim witness-conditioned authority features.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import math
import re
from typing import Any, Sequence

import numpy as np

from ..atlas.learn.wsp import fit_within_task_ridge

# Directed typed relation channels.
REL_SEQ_NEXT = 0
REL_SEQ_PREV = 1
REL_CROSS_BRIDGE = 2
REL_AUTHORITY = 3
NUM_RELS = 4

# Core dimensions (sized for <= 4.00 GB total deployed state at 4.73M ICICI units).
REL_DIM = 96
RANK_FEAT_DIM = 5
AUTH_FEAT_DIM = 6
AUTH_CLASSES = ("current_witnessed", "obsolete_with_witness", "unresolved_verify")
SET_HEAD_DIM = 32
UNIT_TERM_CAP = 4
LEXICON_CAP = 4096
Z_CLIP = 5.0
DEFAULT_TEMP = 0.07

STOP_WORDS = frozenset(
    "the a an and or of to in on for by at from with is are was were be been being as that this "
    "these those it its he she they them their his her we you our your not no but if when where "
    "who which what how why can could would should may might will shall has have had do does did "
    "into over under about after before between through during also such more most other some any "
    "all each one two three first second new than then there here out up down only very just like "
    "well known called named used made part based using upon within near once since both another "
    "again among itself many much same able does side uses carried doing cause insist jun jan feb "
    "mar apr may jul aug sep oct nov dec".split()
)

# Domain-preserving structured identifiers (aligned with atlas/core.py _CODE_TOKEN_RE).
CODE_TOKEN_RE = re.compile(
    r"\b(?:RFC\s*\d{3,5}|(?:RBI|SEBI|IRDAI|NPCI|MCB|INC|PR|ISSUE|SOP|CIR|DIR)[-/][A-Za-z0-9./-]+|"
    r"[A-Za-z_][A-Za-z0-9_]*\.[A-Za-z_][A-Za-z0-9_]*|"
    r"[a-z][a-z0-9]*(?:-[a-z0-9]+){1,4}|--[a-z0-9-]+)\b",
    re.ASCII | re.I,
)
CAP_PHRASE_RE = re.compile(
    r"\b[A-Z][A-Za-z0-9']+(?:\s+(?:of|the|de|la|du|in|for|and|&)?\s*[A-Z][A-Za-z0-9']+){0,4}\b"
)
CONTENT_WORD_RE = re.compile(r"\b[a-zA-Z][a-zA-Z0-9_-]{3,47}\b", re.ASCII)
ISO_TS_RE = re.compile(r"^\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2})?")
YEAR_RE = re.compile(r"\b(19[5-9]\d|20[0-3]\d)\b")
OBSOLETES_RE = re.compile(r"(?im)^Obsoletes:\s*([0-9,\s]+)\b")
SUPERSEDED_BY_RE = re.compile(
    r"(?i)\b(?:superseded|replaced|substituted|rescinded|withdrawn)\s+(?:by|vide)\s+"
    r"([A-Za-z0-9_./-]{3,48})"
)
WITHDRAWN_MARKER_RE = re.compile(
    r"(?i)\b(?:withdrawn|rescinded|superseded|repealed|obsoleted|revoked)\b"
)
RFC_NUM_RE = re.compile(r"\bRFC\s*(\d{3,5})\b", re.I)


def unit_norm(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    if arr.size == 0:
        return arr
    if not np.isfinite(arr).all():
        raise ValueError("Nonfinite donor or latent vector")
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    if (norms <= 1e-12).any():
        raise ValueError("Zero-norm observed vector encountered where unit norm is required")
    return arr / norms


def unit_norm_nz(values: np.ndarray) -> np.ndarray:
    """Normalize nonzero rows to unit length while leaving exact zero rows as zero."""
    arr = np.asarray(values, dtype=np.float32)
    if arr.size == 0:
        return arr
    if not np.isfinite(arr).all():
        raise ValueError("Nonfinite vector in unit_norm_nz")
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    safe = np.where(norms > 1e-8, norms, 1.0)
    return np.where(norms > 1e-8, arr / safe, 0.0).astype(np.float32)


def sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    arr = np.asarray(x, dtype=np.float64)
    out = np.where(arr >= 0, 1.0 / (1.0 + np.exp(-arr)), np.exp(arr) / (1.0 + np.exp(arr)))
    return float(out) if np.ndim(x) == 0 else out.astype(np.float32)


# ---------------------------------------------------------------------------
# Scalable Quantized Storage (<= 4.00 GB at 4.73M ICICI units)
# ---------------------------------------------------------------------------

def quantize_q4(vectors: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-row affine 4-bit quantization packed 2 nibbles/byte (388 B/row for d=768)."""
    vecs = np.asarray(vectors, dtype=np.float32)
    if vecs.ndim != 2 or vecs.shape[1] % 2 != 0:
        raise ValueError(f"quantize_q4 expects 2D even-width array, got {vecs.shape}")
    if not np.isfinite(vecs).all():
        raise ValueError("Nonfinite vector passed to quantize_q4")
    vmin = vecs.min(axis=1).astype(np.float16)
    vmax = vecs.max(axis=1).astype(np.float16)
    vmin_f = vmin.astype(np.float32)[:, None]
    vscale = np.maximum((vmax.astype(np.float32) - vmin.astype(np.float32)) / 15.0, 1e-6).astype(np.float16)
    scale_f = vscale.astype(np.float32)[:, None]
    q = np.clip(np.round((vecs - vmin_f) / scale_f), 0, 15).astype(np.uint8)
    packed = (q[:, 0::2] | (q[:, 1::2] << 4)).astype(np.uint8)
    return packed, vmin, vscale


def dequantize_q4(packed: np.ndarray, vmin: np.ndarray, vscale: np.ndarray) -> np.ndarray:
    """Reconstruct unit-normalized float32 rows from packed int4."""
    lo = (packed & 0x0F).astype(np.float32)
    hi = ((packed >> 4) & 0x0F).astype(np.float32)
    n, half = packed.shape
    out = np.empty((n, half * 2), dtype=np.float32)
    out[:, 0::2] = lo
    out[:, 1::2] = hi
    out *= vscale.astype(np.float32)[:, None]
    out += vmin.astype(np.float32)[:, None]
    return unit_norm_nz(out)


def dot_q4(query: np.ndarray, packed: np.ndarray, vmin: np.ndarray, vscale: np.ndarray,
           block_size: int = 16384) -> np.ndarray:
    """Blockwise exact dot product against packed int4 donor rows without full float32 materialization."""
    q = np.asarray(query, dtype=np.float32)
    n = packed.shape[0]
    out = np.empty(n, dtype=np.float32)
    for start in range(0, n, block_size):
        end = min(start + block_size, n)
        chunk = dequantize_q4(packed[start:end], vmin[start:end], vscale[start:end])
        out[start:end] = chunk @ q
    return out


def quantize_i8(vectors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-row int8 quantization (r + 2 bytes/row)."""
    vecs = np.asarray(vectors, dtype=np.float32)
    if vecs.ndim != 2 or not np.isfinite(vecs).all():
        raise ValueError("quantize_i8 expects finite 2D array")
    max_abs = np.abs(vecs).max(axis=1)
    scale = np.where(max_abs > 1e-8, max_abs / 127.0, 1.0).astype(np.float16)
    q = np.clip(np.round(vecs / scale.astype(np.float32)[:, None]), -127, 127).astype(np.int8)
    return q, scale


def dequantize_i8(q: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return (q.astype(np.float32) * scale.astype(np.float32)[:, None]).astype(np.float32)


def dot_i8(query: np.ndarray, q8: np.ndarray, scale: np.ndarray, block_size: int = 32768) -> np.ndarray:
    """Blockwise dot product against packed int8 rows without expanding full float32 arrays."""
    q = np.asarray(query, dtype=np.float32)
    n = q8.shape[0]
    out = np.empty(n, dtype=np.float32)
    for start in range(0, n, block_size):
        end = min(start + block_size, n)
        chunk = q8[start:end].astype(np.float32) * scale[start:end].astype(np.float32)[:, None]
        out[start:end] = chunk @ q
    return out


def take_i8(indices: np.ndarray | Sequence[int], q8: np.ndarray, scale: np.ndarray) -> np.ndarray:
    idx = np.asarray(indices, dtype=np.int64)
    return (q8[idx].astype(np.float32) * scale[idx].astype(np.float32)[:, None]).astype(np.float32)


def projected_icici_bytes(n_units: int = 4_732_633, dim: int = 768, rel_dim: int = REL_DIM,
                          avg_out_edges: float = 8.0) -> dict[str, int]:
    """Exact ALL-FIELD storage and resident-RAM accounting at full ICICI 4.73M-unit scale (<= 4.00 GB).

    Counts every persisted numeric tensor (packed int4 direct keys + 3 packed int8 role/focal
    codes f_id/z_out/z_in + 1 CSR outgoing direction + compact authority index + auth_feat +
    edge_mask + doc_indices + unit_terms uint16 + row_ids + stable 8-byte tie keys + lexicon).
    Contextual residuals ctx_out/ctx_in are recovered algebraically from z_out/z_in and f_id
    without persisting or expanding separate float32 buffers.
    """
    u_q4 = n_units * (dim // 2 + 4)                                    # 388 B/row -> 1.836 GB
    codes_i8_3 = n_units * 3 * (rel_dim + 2)                           # 3 * 98 = 294 B/row -> 1.391 GB
    edges_out_csr = int(n_units * avg_out_edges * (4 + 1 + 2)) + (n_units + 1) * 4  # 60 B/row -> 0.284 GB
    meta_arrays = n_units * (AUTH_FEAT_DIM * 2 + 1 + 4 + UNIT_TERM_CAP * 2 + 4 + 8) # 37 B/row -> 0.175 GB
    lexicon = LEXICON_CAP * (rel_dim * 2 + 32)                         # ~0.9 MB
    total = u_q4 + codes_i8_3 + edges_out_csr + meta_arrays + lexicon
    return dict(
        u_q4_bytes=u_q4,
        codes_i8_3_bytes=codes_i8_3,
        edges_out_csr_bytes=edges_out_csr,
        meta_arrays_bytes=meta_arrays,
        lexicon_bytes=lexicon,
        total_persisted_and_resident_bytes=total,
        total_bytes=total,
        within_4gb_cap=int(total <= 4_000_000_000),
    )


# ---------------------------------------------------------------------------
# Directed Typed Graph, Term Lexicon, Weights, and State Dataclasses
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DirectedGraph:
    """Sparse CSR directed multi-relation graph + explicit witness/mask arrays.

    Supports both full bidirectional CSR (construction/encoding) and compact 1-CSR serving mode
    (where in_* arrays are omitted and document-lineage authority witnesses are indexed in
    auth_doc_witness, keeping 4.73M ICICI deployment <= 3.69 GB).
    """
    num_units: int
    out_indptr: np.ndarray   # int32 or int64[N+1]
    out_dst: np.ndarray      # int32[E]
    out_rel: np.ndarray      # uint8[E]
    out_weight: np.ndarray   # float16[E]
    in_indptr: np.ndarray | None    # optional int32/int64[N+1]
    in_src: np.ndarray | None       # optional int32[E]
    in_rel: np.ndarray | None       # optional uint8[E]
    in_weight: np.ndarray | None    # optional float16[E]
    edge_mask: np.ndarray    # uint8[N] bit r (0..3)=has_out_r, bit r+4 (4..7)=has_in_r
    auth_feat: np.ndarray    # float16[N, AUTH_FEAT_DIM]
    doc_indices: np.ndarray  # int32[N]
    auth_doc_witness: np.ndarray | None = None  # sorted int32[M, 2]: (old_doc_idx, witness_unit_pos)
    auth_doc_weight: np.ndarray | None = None   # float16[M]

    def has_out(self) -> np.ndarray:
        return (self.edge_mask & 0x0F) != 0

    def has_in(self) -> np.ndarray:
        return (self.edge_mask & 0xF0) != 0

    def has_any(self) -> np.ndarray:
        return self.edge_mask != 0

    def authority_witnesses_for_doc(self, doc_idx: int) -> list[tuple[int, float]]:
        """O(log M) lookup of active superseding witness units for ANY unit (header or body) of doc_idx."""
        if self.auth_doc_witness is None or len(self.auth_doc_witness) == 0:
            return []
        col0 = self.auth_doc_witness[:, 0]
        lo = int(np.searchsorted(col0, doc_idx, side="left"))
        hi = int(np.searchsorted(col0, doc_idx, side="right"))
        if lo >= hi:
            return []
        wts = self.auth_doc_weight
        return [
            (int(self.auth_doc_witness[p, 1]), float(wts[p]) if wts is not None else 1.0)
            for p in range(lo, hi)
        ]

    def validate(self) -> None:
        n = self.num_units
        if n <= 0:
            raise ValueError("DirectedGraph requires num_units > 0")
        if self.out_indptr.shape != (n + 1,):
            raise ValueError("CSR out_indptr shape mismatch")
        if self.out_indptr[0] != 0:
            raise ValueError("CSR out_indptr must start at 0")
        if (np.diff(self.out_indptr) < 0).any():
            raise ValueError("CSR out_indptr must be non-decreasing")
        e = int(self.out_indptr[-1])
        if self.out_dst.shape != (e,) or self.out_rel.shape != (e,) or self.out_weight.shape != (e,):
            raise ValueError("Outgoing edge array length mismatch")
        if e > 0:
            if (self.out_dst < 0).any() or (self.out_dst >= n).any():
                raise ValueError("Outgoing edge target index out of range")
            if (self.out_rel >= NUM_RELS).any():
                raise ValueError("Invalid outgoing relation type ID")
            if not np.isfinite(self.out_weight).all() or (self.out_weight < 0).any():
                raise ValueError("Nonfinite or negative outgoing edge weight")
        has_in_arrays = (
            self.in_indptr is not None or self.in_src is not None
            or self.in_rel is not None or self.in_weight is not None
        )
        if has_in_arrays:
            if (self.in_indptr is None or self.in_src is None
                    or self.in_rel is None or self.in_weight is None):
                raise ValueError("Partial incoming CSR arrays provided")
            if self.in_indptr.shape != (n + 1,) or self.in_indptr[0] != 0 or (np.diff(self.in_indptr) < 0).any():
                raise ValueError("Invalid incoming CSR indptr")
            if int(self.in_indptr[-1]) != e:
                raise ValueError("CSR outgoing and incoming edge counts disagree")
            if self.in_src.shape != (e,) or self.in_rel.shape != (e,) or self.in_weight.shape != (e,):
                raise ValueError("Incoming edge array length mismatch")
            if e > 0:
                if (self.in_src < 0).any() or (self.in_src >= n).any():
                    raise ValueError("Incoming edge source index out of range")
                if (self.in_rel >= NUM_RELS).any():
                    raise ValueError("Invalid incoming relation type ID")
                if not np.isfinite(self.in_weight).all() or (self.in_weight < 0).any():
                    raise ValueError("Nonfinite or negative incoming edge weight")
        if self.edge_mask.shape != (n,) or self.doc_indices.shape != (n,):
            raise ValueError("Per-unit graph metadata shape mismatch")
        if self.auth_feat.shape != (n, AUTH_FEAT_DIM) or not np.isfinite(self.auth_feat).all():
            raise ValueError("Invalid authority feature array")
        if self.auth_doc_witness is not None:
            if self.auth_doc_witness.ndim != 2 or self.auth_doc_witness.shape[1] != 2:
                raise ValueError("auth_doc_witness must have shape (M, 2)")
            m = self.auth_doc_witness.shape[0]
            if self.auth_doc_weight is not None and self.auth_doc_weight.shape != (m,):
                raise ValueError("auth_doc_weight length mismatch")
            if m > 0:
                if (self.auth_doc_witness[:, 1] < 0).any() or (self.auth_doc_witness[:, 1] >= n).any():
                    raise ValueError("auth_doc_witness unit index out of range")


def build_auth_doc_witness_index(
    out_indptr: np.ndarray,
    out_dst: np.ndarray,
    out_rel: np.ndarray,
    out_weight: np.ndarray,
    doc_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Build sorted compact (old_doc_idx -> witness_unit_pos, weight) table from REL_AUTHORITY edges."""
    n = len(doc_indices)
    if len(out_dst) == 0:
        return np.zeros((0, 2), dtype=np.int32), np.zeros((0,), dtype=np.float16)
    sel = out_rel == REL_AUTHORITY
    if not sel.any():
        return np.zeros((0, 2), dtype=np.int32), np.zeros((0,), dtype=np.float16)
    counts = np.diff(out_indptr)
    src_rows = np.repeat(np.arange(n, dtype=np.int32), counts)
    auth_srcs = src_rows[sel]
    auth_dsts = out_dst[sel]
    auth_wts = out_weight[sel]
    pairs: dict[tuple[int, int], float] = {}
    for s_u, d_u, wt in zip(auth_srcs, auth_dsts, auth_wts, strict=True):
        old_doc = int(doc_indices[int(d_u)])
        key = (old_doc, int(s_u))
        w = float(wt)
        if w > pairs.get(key, 0.0):
            pairs[key] = w
    items = sorted(pairs.items(), key=lambda kv: (kv[0][0], kv[0][1]))
    table = np.asarray([k for k, _ in items], dtype=np.int32).reshape(-1, 2)
    weights = np.asarray([v for _, v in items], dtype=np.float16)
    return table, weights


@dataclass(frozen=True)
class TermLexicon:
    """Zero-collision compact semantic term lexicon (no 256-bucket SHA-256 hashing)."""
    vocab: tuple[str, ...]      # length V <= LEXICON_CAP
    term_idf: np.ndarray        # float32[V]
    term_proto: np.ndarray      # float32[V, REL_DIM] unit-normalized prototype in f-space
    unit_terms: np.ndarray      # int32[N, UNIT_TERM_CAP], -1 padded


@dataclass(frozen=True)
class WeightsV2:
    """Complete parameter pack shared bit-for-bit between NumPy WSP and Torch JointReaderV2."""
    w_id: np.ndarray          # (D, R) focal identity projection
    a_out: np.ndarray         # (NUM_RELS, R, R) directed outgoing relation operators
    a_in: np.ndarray          # (NUM_RELS, R, R) directed incoming relation operators
    omega_out: np.ndarray     # (NUM_RELS,) outgoing relation channel weights
    omega_in: np.ndarray      # (NUM_RELS,) incoming relation channel weights
    logit_self: np.ndarray    # (1,) focal identity retention gate logit (sigmoid ~ 0.72)
    r_query: np.ndarray       # (D, R) asymmetric query -> focal/state projector
    w_q2: np.ndarray          # (D, R) residual-need query map
    w_sub: np.ndarray         # (R, R) residual-need focal subtraction map
    m_bind: np.ndarray        # (NUM_RELS, R, R) directed bilinear binding compatibility
    rank_w: np.ndarray        # (RANK_FEAT_DIM,) within-task relevance weights
    rank_mean: np.ndarray     # (RANK_FEAT_DIM,) feature standardization mean
    rank_scale: np.ndarray    # (RANK_FEAT_DIM,) feature standardization scale (> 0)
    beta_ctx: np.ndarray      # (1,) contextual direct-score mixing scale
    lambda_rel: np.ndarray    # (NUM_RELS,) per-relation transport weights
    eta_bind: np.ndarray      # (1,) directed binding compatibility weight in transport
    eta_dir: np.ndarray       # (1,) direct target compatibility weight in transport
    log_temp: np.ndarray      # (1,) calibrated logit temperature log(tau), tau in [0.02, 0.50]
    w_set_q: np.ndarray       # (R, SET_HEAD_DIM) cross-candidate set attention Q
    w_set_k: np.ndarray       # (R, SET_HEAD_DIM) cross-candidate set attention K
    w_set_v: np.ndarray       # (R, SET_HEAD_DIM) cross-candidate set attention V
    w_set_o: np.ndarray       # (SET_HEAD_DIM, R) cross-candidate set attention output
    set_edge_bias: np.ndarray # (NUM_RELS + 1,) attention bias per edge type + same_doc
    w_set_rank: np.ndarray    # (R,) set-context score refinement head (0-init at WSP)
    w_term: np.ndarray        # (R, R) zero-collision semantic term alignment matrix
    w_auth: np.ndarray        # (R + AUTH_FEAT_DIM, 3) witness-conditioned authority head
    b_auth: np.ndarray        # (3,) authority class bias

    def validate(self) -> None:
        if self.w_id.ndim != 2:
            raise ValueError("w_id must be 2D")
        d, r = self.w_id.shape
        expected = {
            "w_id": (d, r),
            "a_out": (NUM_RELS, r, r),
            "a_in": (NUM_RELS, r, r),
            "omega_out": (NUM_RELS,),
            "omega_in": (NUM_RELS,),
            "logit_self": (1,),
            "r_query": (d, r),
            "w_q2": (d, r),
            "w_sub": (r, r),
            "m_bind": (NUM_RELS, r, r),
            "rank_w": (RANK_FEAT_DIM,),
            "rank_mean": (RANK_FEAT_DIM,),
            "rank_scale": (RANK_FEAT_DIM,),
            "beta_ctx": (1,),
            "lambda_rel": (NUM_RELS,),
            "eta_bind": (1,),
            "eta_dir": (1,),
            "log_temp": (1,),
            "w_set_q": (r, SET_HEAD_DIM),
            "w_set_k": (r, SET_HEAD_DIM),
            "w_set_v": (r, SET_HEAD_DIM),
            "w_set_o": (SET_HEAD_DIM, r),
            "set_edge_bias": (NUM_RELS + 1,),
            "w_set_rank": (r,),
            "w_term": (r, r),
            "w_auth": (r + AUTH_FEAT_DIM, 3),
            "b_auth": (3,),
        }
        for name, shape in expected.items():
            val = np.asarray(getattr(self, name))
            if val.shape != shape:
                raise ValueError(f"Weight {name} shape {val.shape} != expected {shape}")
            if not np.isfinite(val).all():
                raise ValueError(f"Weight {name} contains nonfinite values")
        if (self.rank_scale <= 1e-8).any():
            raise ValueError("rank_scale must be strictly positive (> 1e-8)")
        tau = float(np.exp(self.log_temp[0]))
        if not (0.01 <= tau <= 1.0):
            raise ValueError(f"Calibrated temperature tau={tau} outside [0.01, 1.0]")


@dataclass(frozen=True)
class StateV2:
    """Materialized per-corpus numeric latent state (supports float32 or packed int4/int8).

    When packed int8 arrays (f_id_q8, z_out_q8, z_in_q8) are populated, scoring runs blockwise
    with zero float32 full-corpus expansion, keeping resident RAM <= 3.70 GB at 4.73M ICICI scale.
    """
    keys: np.ndarray            # str[N] stable tie-break hashes
    mu_bg: np.ndarray           # float32[D] corpus background mean
    graph: DirectedGraph
    alpha_self: float = 0.72    # sigmoid(logit_self) for algebraic ctx recovery when packed
    f_id: np.ndarray | None = None         # optional float32[N, R]
    z_out: np.ndarray | None = None        # optional float32[N, R]
    z_in: np.ndarray | None = None         # optional float32[N, R]
    ctx_out: np.ndarray | None = None      # optional float32[N, R]
    ctx_in: np.ndarray | None = None       # optional float32[N, R]
    f_id_q8: np.ndarray | None = None      # packed int8[N, R]
    f_id_sc: np.ndarray | None = None      # float16[N]
    z_out_q8: np.ndarray | None = None     # packed int8[N, R]
    z_out_sc: np.ndarray | None = None     # float16[N]
    z_in_q8: np.ndarray | None = None      # packed int8[N, R]
    z_in_sc: np.ndarray | None = None      # float16[N]
    units: np.ndarray | None = None        # optional float32[N, D]
    u_q4: np.ndarray | None = None         # optional uint8[N, D//2]
    u_min: np.ndarray | None = None        # optional float16[N]
    u_scale: np.ndarray | None = None      # optional float16[N]

    @property
    def num_units(self) -> int:
        return len(self.keys)

    @property
    def rel_dim(self) -> int:
        if self.f_id is not None:
            return int(self.f_id.shape[1])
        if self.f_id_q8 is not None:
            return int(self.f_id_q8.shape[1])
        raise ValueError("StateV2 has neither float32 nor packed int8 role codes")

    def direct_dots(self, query: np.ndarray) -> np.ndarray:
        if self.units is not None:
            return (self.units @ query).astype(np.float32)
        if self.u_q4 is not None and self.u_min is not None and self.u_scale is not None:
            return dot_q4(query, self.u_q4, self.u_min, self.u_scale)
        raise ValueError("StateV2 has neither float32 units nor packed int4 donor keys")

    def role_dots(self, q_proj: np.ndarray, block_size: int = 32768) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute (z_in@q, z_out@q, f_id@q, ctx_in@q, ctx_out@q) blockwise without full float32 blowup.

        In packed int8 mode, recovers ctx_out@q and ctx_in@q algebraically from the exact spherical
        mix norm r = alpha*d + sqrt(max(beta^2 - alpha^2*(1 - d^2), 0)) where d = f_id · z,
        so zero extra ctx_out_q8/ctx_in_q8 buffers need to be stored on disk or in RAM.
        """
        a = float(self.alpha_self)
        b = max(1.0 - a, 1e-4)
        if self.f_id is not None and self.z_out is not None and self.z_in is not None:
            df = (self.f_id @ q_proj).astype(np.float32)
            do = (self.z_out @ q_proj).astype(np.float32)
            di = (self.z_in @ q_proj).astype(np.float32)
            if self.ctx_out is not None and self.ctx_in is not None:
                co = (self.ctx_out @ q_proj).astype(np.float32)
                ci = (self.ctx_in @ q_proj).astype(np.float32)
                return di, do, df, ci, co
            d_o = np.clip((self.f_id * self.z_out).sum(axis=1), -1.0, 1.0)
            d_i = np.clip((self.f_id * self.z_in).sum(axis=1), -1.0, 1.0)
            r_o = a * d_o + np.sqrt(np.maximum(b * b - a * a * (1.0 - d_o * d_o), 0.0))
            r_i = a * d_i + np.sqrt(np.maximum(b * b - a * a * (1.0 - d_i * d_i), 0.0))
            co = np.clip((r_o * do - a * df) / b, -1.0, 1.0).astype(np.float32)
            ci = np.clip((r_i * di - a * df) / b, -1.0, 1.0).astype(np.float32)
            return di, do, df, ci, co
        if self.f_id_q8 is not None and self.z_out_q8 is not None and self.z_in_q8 is not None:
            n = self.f_id_q8.shape[0]
            q = np.asarray(q_proj, dtype=np.float32)
            df = np.empty(n, dtype=np.float32)
            do = np.empty(n, dtype=np.float32)
            di = np.empty(n, dtype=np.float32)
            co = np.empty(n, dtype=np.float32)
            ci = np.empty(n, dtype=np.float32)
            for start in range(0, n, block_size):
                end = min(start + block_size, n)
                fc = unit_norm_nz(self.f_id_q8[start:end].astype(np.float32) * self.f_id_sc[start:end].astype(np.float32)[:, None])
                zo = unit_norm_nz(self.z_out_q8[start:end].astype(np.float32) * self.z_out_sc[start:end].astype(np.float32)[:, None])
                zi = unit_norm_nz(self.z_in_q8[start:end].astype(np.float32) * self.z_in_sc[start:end].astype(np.float32)[:, None])
                df_c = fc @ q
                do_c = zo @ q
                di_c = zi @ q
                d_o = np.clip((fc * zo).sum(axis=1), -1.0, 1.0)
                d_i = np.clip((fc * zi).sum(axis=1), -1.0, 1.0)
                r_o = a * d_o + np.sqrt(np.maximum(b * b - a * a * (1.0 - d_o * d_o), 0.0))
                r_i = a * d_i + np.sqrt(np.maximum(b * b - a * a * (1.0 - d_i * d_i), 0.0))
                df[start:end] = df_c
                do[start:end] = do_c
                di[start:end] = di_c
                co[start:end] = np.clip((r_o * do_c - a * df_c) / b, -1.0, 1.0)
                ci[start:end] = np.clip((r_i * di_c - a * df_c) / b, -1.0, 1.0)
            return di, do, df, ci, co
        raise ValueError("StateV2 missing role code arrays")

    def take_ctx_out(self, indices: np.ndarray | Sequence[int]) -> np.ndarray:
        if self.ctx_out is not None:
            return self.ctx_out[indices]
        f = self.take_f(indices)
        zo = self.take_z_out(indices)
        a = float(self.alpha_self)
        b = max(1.0 - a, 1e-4)
        d = np.clip((f * zo).sum(axis=1), -1.0, 1.0)
        r = a * d + np.sqrt(np.maximum(b * b - a * a * (1.0 - d * d), 0.0))
        has_o = self.graph.has_out()[indices]
        rec = unit_norm_nz((r[:, None] * zo - a * f) / b)
        rec[~has_o] = 0.0
        return rec

    def take_ctx_in(self, indices: np.ndarray | Sequence[int]) -> np.ndarray:
        if self.ctx_in is not None:
            return self.ctx_in[indices]
        f = self.take_f(indices)
        zi = self.take_z_in(indices)
        a = float(self.alpha_self)
        b = max(1.0 - a, 1e-4)
        d = np.clip((f * zi).sum(axis=1), -1.0, 1.0)
        r = a * d + np.sqrt(np.maximum(b * b - a * a * (1.0 - d * d), 0.0))
        has_i = self.graph.has_in()[indices]
        rec = unit_norm_nz((r[:, None] * zi - a * f) / b)
        rec[~has_i] = 0.0
        return rec

    def take_f(self, indices: np.ndarray | Sequence[int]) -> np.ndarray:
        if self.f_id is not None:
            return self.f_id[indices]
        return unit_norm_nz(take_i8(indices, self.f_id_q8, self.f_id_sc))

    def take_z_out(self, indices: np.ndarray | Sequence[int]) -> np.ndarray:
        if self.z_out is not None:
            return self.z_out[indices]
        return unit_norm_nz(take_i8(indices, self.z_out_q8, self.z_out_sc))

    def take_z_in(self, indices: np.ndarray | Sequence[int]) -> np.ndarray:
        if self.z_in is not None:
            return self.z_in[indices]
        return unit_norm_nz(take_i8(indices, self.z_in_q8, self.z_in_sc))

    def numeric_bytes_compact(self) -> int:
        """Exact ALL-FIELD byte footprint of the quantized deployable state (disk & resident)."""
        n = self.num_units
        d = self.mu_bg.shape[0]
        r = self.rel_dim
        g = self.graph
        u_bytes = (
            self.u_q4.nbytes + self.u_min.nbytes + self.u_scale.nbytes
            if self.u_q4 is not None else n * (d // 2 + 4)
        )
        z_bytes = n * 3 * (r + 2)  # 3 packed int8 code arrays: f_id, z_out, z_in
        e_bytes = (
            (n + 1) * 4 + g.out_dst.nbytes + g.out_rel.nbytes + g.out_weight.nbytes
            + g.edge_mask.nbytes + g.auth_feat.nbytes + g.doc_indices.nbytes
            + n * (UNIT_TERM_CAP * 2 + 12)
        )
        return int(u_bytes + z_bytes + e_bytes + self.mu_bg.nbytes)


# ---------------------------------------------------------------------------
# General-Purpose Anchor Extraction & Directed Graph Construction
# ---------------------------------------------------------------------------

def _canonical_title(title: str) -> str:
    if not title or ISO_TS_RE.match(title):
        return ""
    clean = re.sub(r"\s*(?:\([^)]*\)|\[[^\]]*\])\s*$", "", title).strip().lstrip("#").strip()
    clean = re.sub(r"\s+", " ", clean).lower()
    if len(clean) < 3 or clean in STOP_WORDS:
        return ""
    return clean


def _extract_unit_anchors(text: str, title: str = "") -> set[str]:
    anchors: set[str] = set()
    for m in CODE_TOKEN_RE.finditer(text):
        tok = re.sub(r"\s+", " ", m.group().strip().lower())
        if len(tok) >= 4 and tok not in STOP_WORDS:
            anchors.add("code:" + tok)
    for m in CAP_PHRASE_RE.finditer(text):
        phrase = re.sub(r"\s+", " ", m.group().strip().lower())
        parts = phrase.split()
        if len(parts) >= 2 and len(phrase) >= 5:
            anchors.add("ent:" + phrase)
            for w in parts:
                if len(w) >= 4 and w not in STOP_WORDS:
                    anchors.add("tok:" + w)
        elif len(phrase) >= 4 and phrase not in STOP_WORDS:
            anchors.add("tok:" + phrase)
    ct = _canonical_title(title)
    if ct:
        anchors.add("title:" + ct)
        for m in CODE_TOKEN_RE.finditer(title):
            tok = re.sub(r"\s+", " ", m.group().strip().lower())
            if len(tok) >= 4:
                anchors.add("code:" + tok)
    return anchors


def _extract_year(title: str, text: str, env_date: str = "") -> float:
    for src in (env_date, title, text[:240]):
        if not src:
            continue
        m = YEAR_RE.search(src)
        if m:
            yr = int(m.group(1))
            return float(np.clip((yr - 1990) / 40.0, 0.0, 1.0))
    return 0.5


def _parse_csr(n: int, edge_lists: Sequence[list[tuple[int, int, float]]]) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray,
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
    """Convert per-source [(dst, rel, wt)] lists into validated forward + reverse CSR arrays."""
    out_indptr = np.zeros(n + 1, dtype=np.int64)
    in_counts = np.zeros(n, dtype=np.int64)
    edge_mask = np.zeros(n, dtype=np.uint8)
    for i, elist in enumerate(edge_lists):
        out_indptr[i + 1] = out_indptr[i] + len(elist)
        for dst, rel, _ in elist:
            in_counts[dst] += 1
            edge_mask[i] |= np.uint8(1 << rel)
            edge_mask[dst] |= np.uint8(1 << (rel + 4))
    total_e = int(out_indptr[-1])
    out_dst = np.empty(total_e, dtype=np.int32)
    out_rel = np.empty(total_e, dtype=np.uint8)
    out_weight = np.empty(total_e, dtype=np.float16)
    in_indptr = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(in_counts, out=in_indptr[1:])
    in_src = np.empty(total_e, dtype=np.int32)
    in_rel = np.empty(total_e, dtype=np.uint8)
    in_weight = np.empty(total_e, dtype=np.float16)
    in_cursor = in_indptr[:-1].copy()

    cursor = 0
    for i, elist in enumerate(edge_lists):
        for dst, rel, wt in elist:
            w16 = np.float16(max(1e-4, float(wt)))
            out_dst[cursor] = dst
            out_rel[cursor] = rel
            out_weight[cursor] = w16
            cursor += 1
            pos = int(in_cursor[dst])
            in_src[pos] = i
            in_rel[pos] = rel
            in_weight[pos] = w16
            in_cursor[dst] = pos + 1
    return (
        out_indptr, out_dst, out_rel, out_weight,
        in_indptr, in_src, in_rel, in_weight, edge_mask,
    )


def _latent_cross_doc_neighbors(
    f_vecs: np.ndarray,
    doc_indices: np.ndarray,
    k: int = 2,
    min_cos: float = 0.40,
    block_size: int = 1024,
) -> list[list[tuple[int, float]]]:
    """Find top-k cross-document semantic neighbors in centered latent space f_vecs.

    Uses exact blockwise scan for N <= 40,000 and bounded random-hyperplane bucketing for larger
    corpora so offline construction remains O(N) on 4.73M-unit corpora.
    """
    n = len(f_vecs)
    result: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    if n < 2 or k <= 0 or len(np.unique(doc_indices)) < 2:
        return result

    if n <= 40_000:
        for start in range(0, n, block_size):
            end = min(start + block_size, n)
            sims = f_vecs[start:end] @ f_vecs.T  # (B, N)
            same = doc_indices[start:end, None] == doc_indices[None, :]
            sims[same] = -np.inf
            take = min(k, n - 1)
            part = np.argpartition(-sims, take - 1, axis=1)[:, :take]
            for bi in range(end - start):
                row_idx = start + bi
                cands = part[bi]
                cands = cands[np.argsort(-sims[bi, cands], kind="stable")]
                hits = []
                for j in cands:
                    val = float(sims[bi, j])
                    if val >= min_cos:
                        hits.append((int(j), val))
                result[row_idx] = hits
        return result

    # Large-corpus O(N) LSH bucketing fallback (12-bit deterministic sign hash).
    rng = np.random.default_rng(20261201)
    planes = rng.normal(size=(f_vecs.shape[1], 12)).astype(np.float32)
    bits = (f_vecs @ planes) > 0
    codes = np.zeros(n, dtype=np.int32)
    for b in range(12):
        codes |= bits[:, b].astype(np.int32) << b
    buckets: dict[int, list[int]] = defaultdict(list)
    for i, c in enumerate(codes):
        buckets[int(c)].append(i)
    for members in buckets.values():
        if len(members) < 2:
            continue
        # Query 100% of rows in every bucket against a bounded deterministic candidate sample (fixes LSH coverage!).
        cand = np.asarray(members[:256], dtype=np.int32)
        cand_f = f_vecs[cand]
        cand_d = doc_indices[cand]
        take = min(k, len(cand))
        for q_start in range(0, len(members), 256):
            q_sub = np.asarray(members[q_start:q_start + 256], dtype=np.int32)
            sims = f_vecs[q_sub] @ cand_f.T
            sims[doc_indices[q_sub, None] == cand_d[None, :]] = -np.inf
            for bi, row_idx in enumerate(q_sub):
                cands = np.argsort(-sims[bi], kind="stable")[:take]
                hits = [(int(cand[j]), float(sims[bi, j])) for j in cands if sims[bi, j] >= min_cos]
                result[int(row_idx)] = hits
    return result


def build_directed_graph(
    documents: Sequence[str],
    starts: Sequence[int],
    keys: Sequence[str],
    titles: Sequence[str],
    texts: Sequence[str],
    vectors: np.ndarray,
    *,
    envelopes: Sequence[dict[str, Any]] | None = None,
    w_id: np.ndarray | None = None,
    include_seq: bool = True,
    include_lexical_bridges: bool = True,
    include_latent_bridges: bool = True,
    include_authority: bool = True,
    max_df: int = 24,
    max_cross_lex: int = 4,
    max_cross_lat: int = 2,
) -> DirectedGraph:
    """Construct the 4-channel directed typed sparse graph from pinned corpus observations.

    All persistent edges are numeric CSR tuples; zero text strings are retained in the graph.
    """
    n = len(documents)
    if not (len(starts) == len(keys) == len(titles) == len(texts) == len(vectors) == n):
        raise ValueError("Mismatched unit metadata and vector lengths in build_directed_graph")
    if n == 0:
        raise ValueError("Cannot build directed graph over empty corpus")

    doc_ids_arr = np.asarray(documents)
    starts_arr = np.asarray(starts, dtype=np.int64)
    keys_arr = np.asarray(keys)
    unique_docs, doc_indices = np.unique(doc_ids_arr, return_inverse=True)
    doc_indices = doc_indices.astype(np.int32)
    doc_to_idx = {str(d): int(i) for i, d in enumerate(unique_docs)}

    # Canonical within-document occurrence order.
    order = np.lexsort((keys_arr, starts_arr, doc_ids_arr))
    doc_spans: dict[int, list[int]] = defaultdict(list)
    for idx in order:
        doc_spans[int(doc_indices[idx])].append(int(idx))
    doc_head = {d: spans[0] for d, spans in doc_spans.items()}

    # Per-document metadata & authority cues (envelope + opening header spans).
    env_by_doc: dict[int, dict[str, Any]] = {}
    if envelopes is not None:
        if len(envelopes) != n:
            raise ValueError("envelopes must align 1-to-1 with units")
        for i, env in enumerate(envelopes):
            d = int(doc_indices[i])
            if d not in env_by_doc and env:
                env_by_doc[d] = env

    doc_title = {d: titles[head] for d, head in doc_head.items()}
    doc_year = {}
    doc_ts = {}
    doc_status_withdrawn = {}
    doc_status_active = {}
    doc_ref_codes: dict[int, set[str]] = defaultdict(set)
    code_to_docs: dict[str, list[int]] = defaultdict(list)
    title_to_head: dict[str, list[int]] = defaultdict(list)
    rfc_to_doc: dict[str, int] = {}

    for d, spans in doc_spans.items():
        head = spans[0]
        env = env_by_doc.get(d, {})
        header_text = " ".join(texts[s] for s in spans[:3])
        t_str = str(env.get("title") or titles[head] or "")
        env_date = str(env.get("date") or "")
        doc_year[d] = _extract_year(t_str, header_text, env_date)
        doc_ts[d] = t_str if ISO_TS_RE.match(t_str) else env_date
        status_str = str(env.get("status") or "").lower()
        has_withdrawn = (
            status_str in {"withdrawn", "superseded", "rescinded", "repealed", "obsolete"}
            or bool(WITHDRAWN_MARKER_RE.search(t_str))
            or bool(WITHDRAWN_MARKER_RE.search(header_text[:400]))
        )
        doc_status_withdrawn[d] = has_withdrawn
        doc_status_active[d] = (status_str in {"active", "current", "operative"}) and not has_withdrawn

        ct = _canonical_title(t_str)
        if ct:
            title_to_head[ct].append(head)
        # Register structured codes from envelope ref_no, doc_id, title, and first 2 spans.
        for src_str in (str(env.get("ref_no") or ""), str(unique_docs[d]), t_str, header_text[:300]):
            for m in CODE_TOKEN_RE.finditer(src_str):
                code = re.sub(r"\s+", " ", m.group().strip().lower())
                if len(code) >= 4:
                    doc_ref_codes[d].add(code)
            for m in RFC_NUM_RE.finditer(src_str):
                rfc_key = f"rfc {m.group(1)}"
                doc_ref_codes[d].add(rfc_key)
                if m.group(1) in str(unique_docs[d]) or f"rfc {m.group(1)}" in t_str.lower():
                    rfc_to_doc[m.group(1)] = d
        for code in doc_ref_codes[d]:
            code_to_docs[code].append(d)

    # Edge containers: per-source dict[(dst, rel)] -> weight.
    per_src: list[dict[tuple[int, int], float]] = [{} for _ in range(n)]

    def add_edge(src: int, dst: int, rel: int, wt: float) -> None:
        if src == dst or wt <= 0:
            return
        k_edge = (dst, rel)
        if wt > per_src[src].get(k_edge, 0.0):
            per_src[src][k_edge] = float(wt)

    # 1. Within-document directed sequence channels (SEQ_NEXT=0 vs SEQ_PREV=1).
    if include_seq:
        for d, spans in doc_spans.items():
            m_len = len(spans)
            if m_len < 2:
                continue
            head = spans[0]
            for pos, cur in enumerate(spans):
                if pos + 1 < m_len:
                    add_edge(cur, spans[pos + 1], REL_SEQ_NEXT, 1.0)
                if pos + 2 < m_len:
                    add_edge(cur, spans[pos + 2], REL_SEQ_NEXT, 0.6)
                if pos - 1 >= 0:
                    add_edge(cur, spans[pos - 1], REL_SEQ_PREV, 1.0)
                if pos - 2 >= 0:
                    add_edge(cur, spans[pos - 2], REL_SEQ_PREV, 0.6)
                # Deep clauses carry a directed backward link to their document header/scope anchor.
                if pos >= 3:
                    add_edge(cur, head, REL_SEQ_PREV, 0.5)

    # 2. Cross-document directed lexical/reference/chronological bridges (REL_CROSS_BRIDGE=2).
    if include_lexical_bridges and len(unique_docs) >= 2:
        unit_anchors = [_extract_unit_anchors(texts[i], titles[i]) for i in range(n)]
        anchor_docs: dict[str, set[int]] = defaultdict(set)
        anchor_units: dict[str, list[int]] = defaultdict(list)
        for i, aset in enumerate(unit_anchors):
            di = int(doc_indices[i])
            for a in aset:
                anchor_docs[a].add(di)
                anchor_units[a].append(i)

        for i in range(n):
            di = int(doc_indices[i])
            ts_i = doc_ts[di]
            cand_w: dict[int, float] = defaultdict(float)
            for a in unit_anchors[i]:
                kind, val = a.split(":", 1)
                # (a) Explicit title or structured-code reference -> directed REF_TO target head.
                if kind in ("ent", "tok", "code") and val in title_to_head:
                    targets = title_to_head[val]
                    if len(targets) <= max_df:
                        idf = math.log((n + 1.0) / (len(targets) + 1.0))
                        for j in targets:
                            if int(doc_indices[j]) != di:
                                cand_w[j] += 2.2 * idf
                if kind == "code" and val in code_to_docs:
                    tdocs = code_to_docs[val]
                    if len(tdocs) <= max_df:
                        idf = math.log((n + 1.0) / (len(tdocs) + 1.0))
                        for td in tdocs:
                            if td != di:
                                cand_w[doc_head[td]] += 2.4 * idf
                # (b) Rare cross-document entity/code anchor bridge.
                df = len(anchor_docs[a])
                if 2 <= df <= max_df and kind in ("code", "ent", "tok"):
                    idf = math.log((n + 1.0) / (df + 1.0))
                    base = 2.0 if kind in ("code", "ent") else 0.7
                    for j in anchor_units[a]:
                        dj = int(doc_indices[j])
                        if dj == di:
                            continue
                        # Orient chronologically when ISO timestamps exist (e.g. Dolphin sessions).
                        ts_j = doc_ts[dj]
                        if ts_i and ts_j and ts_i != ts_j:
                            dir_mult = 1.0 if ts_i < ts_j else 0.45
                        else:
                            dir_mult = 1.0
                        cand_w[j] += base * idf * dir_mult
            if cand_w:
                top = sorted(cand_w.items(), key=lambda kv: (-kv[1], keys_arr[kv[0]]))[:max_cross_lex]
                mx = max(top[0][1], 1e-6)
                for j, wt in top:
                    add_edge(i, j, REL_CROSS_BRIDGE, float(wt / mx))

    # 3. Pure centered-latent cross-document semantic bridges (zero-overlap connectivity).
    if include_latent_bridges and len(unique_docs) >= 2:
        mu = vectors.mean(axis=0, keepdims=True)
        vc = unit_norm_nz(vectors - mu)
        f_proj = unit_norm_nz(vc @ w_id) if w_id is not None else vc
        lat_nbrs = _latent_cross_doc_neighbors(f_proj, doc_indices, k=max_cross_lat, min_cos=0.40)
        for i, hits in enumerate(lat_nbrs):
            for j, cos_val in hits:
                add_edge(i, j, REL_CROSS_BRIDGE, 0.5 * cos_val)

    # 4. Directed authority/supersession/withdrawal edges (REL_AUTHORITY=3) + 6-dim witness features.
    doc_has_in_sup: dict[int, bool] = defaultdict(bool)
    doc_has_out_sup: dict[int, bool] = defaultdict(bool)
    doc_missing_successor: dict[int, bool] = defaultdict(bool)

    def _resolve_unique_active_doc(ref_str: str, self_doc: int) -> int | None:
        """Resolve a unique active successor doc; refuse ambiguous multi-doc code matches or withdrawn docs."""
        exact = doc_to_idx.get(ref_str)
        if exact is not None:
            if exact != self_doc and not doc_status_withdrawn.get(exact, False):
                return exact
            return None
        cands = [cd for cd in code_to_docs.get(ref_str.lower(), [])
                 if cd != self_doc and not doc_status_withdrawn.get(cd, False)]
        uniq = sorted(set(cands))
        return uniq[0] if len(uniq) == 1 else None

    if include_authority:
        for d, spans in doc_spans.items():
            head = spans[0]
            env = env_by_doc.get(d, {})
            header_text = " ".join(texts[s] for s in spans[:3])

            # (a) Explicit envelope superseded_by pointers: unique active successor_doc -> old_doc (d).
            sup_refs = list(env.get("superseded_by") or ())
            if sup_refs:
                found_active_succ = False
                for ref in sup_refs:
                    ref_s = str(ref).strip()
                    if not ref_s:
                        continue
                    target_d = _resolve_unique_active_doc(ref_s, d)
                    if target_d is not None:
                        add_edge(doc_head[target_d], head, REL_AUTHORITY, 1.0)
                        doc_has_out_sup[target_d] = True
                        doc_has_in_sup[d] = True
                        found_active_succ = True
                if not found_active_succ:
                    # Named successor is absent, ambiguous, or withdrawn at this pin -> tombstone, NEVER revive!
                    doc_missing_successor[d] = True

            # (b) Explicit header "Obsoletes: 7234, ..." (RFC / standard format): active d -> old_doc.
            if not doc_status_withdrawn.get(d, False):
                for m in OBSOLETES_RE.finditer(header_text[:600]):
                    for num in re.findall(r"\d{3,5}", m.group(1)):
                        old_d = rfc_to_doc.get(num)
                        if old_d is not None and old_d != d:
                            add_edge(head, doc_head[old_d], REL_AUTHORITY, 1.0)
                            doc_has_out_sup[d] = True
                            doc_has_in_sup[old_d] = True

            # (c) Explicit "superseded/withdrawn by <ref>" in header text (unique active match only!).
            for m in SUPERSEDED_BY_RE.finditer(header_text[:600]):
                ref = m.group(1).strip().rstrip(".,;:")
                target_d = _resolve_unique_active_doc(ref, d)
                if target_d is not None:
                    add_edge(doc_head[target_d], head, REL_AUTHORITY, 1.0)
                    doc_has_out_sup[target_d] = True
                    doc_has_in_sup[d] = True
                elif doc_status_withdrawn[d]:
                    doc_missing_successor[d] = True

            # (d) Explicit withdrawal tombstone from envelope (e.g. successor withdrawn at current pin).
            if env.get("missing_successor_tombstone") or (
                doc_status_withdrawn[d] and not doc_has_in_sup[d]
            ):
                doc_missing_successor[d] = True

    auth_feat = np.zeros((n, AUTH_FEAT_DIM), dtype=np.float16)
    for i in range(n):
        d = int(doc_indices[i])
        auth_feat[i, 0] = np.float16(1.0 if doc_status_active[d] else 0.0)
        auth_feat[i, 1] = np.float16(1.0 if doc_status_withdrawn[d] else 0.0)
        auth_feat[i, 2] = np.float16(1.0 if doc_has_in_sup[d] else 0.0)
        auth_feat[i, 3] = np.float16(1.0 if doc_missing_successor[d] else 0.0)
        auth_feat[i, 4] = np.float16(1.0 if doc_has_out_sup[d] else 0.0)
        auth_feat[i, 5] = np.float16(doc_year[d])

    # Convert per_src dicts to bounded deterministic lists (preserving all AUTHORITY edges).
    edge_lists: list[list[tuple[int, int, float]]] = []
    for i in range(n):
        items = [(dst, rel, wt) for (dst, rel), wt in per_src[i].items()]
        auth_items = [it for it in items if it[1] == REL_AUTHORITY]
        other_items = [it for it in items if it[1] != REL_AUTHORITY]
        other_items.sort(key=lambda it: (it[1], -it[2], keys_arr[it[0]]))
        kept = auth_items + other_items[:8]
        kept.sort(key=lambda it: (it[1], keys_arr[it[0]]))
        edge_lists.append(kept)

    csr = _parse_csr(n, edge_lists)
    out_indptr, out_dst, out_rel, out_weight = csr[:4]
    auth_doc_w, auth_doc_wt = build_auth_doc_witness_index(
        out_indptr, out_dst, out_rel, out_weight, doc_indices
    )
    graph = DirectedGraph(
        n, *csr, auth_feat=auth_feat, doc_indices=doc_indices,
        auth_doc_witness=auth_doc_w, auth_doc_weight=auth_doc_wt,
    )
    graph.validate()
    return graph


# ---------------------------------------------------------------------------
# Zero-Collision Semantic Term Lexicon
# ---------------------------------------------------------------------------

def extract_span_terms(text: str, title: str = "") -> list[str]:
    """Extract clean domain-preserving terms (regulatory codes, RFCs, entities, content words)."""
    found: list[str] = []
    seen: set[str] = set()
    for src in (title, text):
        if not src:
            continue
        for m in CODE_TOKEN_RE.finditer(src):
            tok = re.sub(r"\s+", " ", m.group().strip())
            key = tok.lower()
            if len(key) >= 4 and key not in STOP_WORDS and key not in seen:
                seen.add(key)
                found.append(tok)
        for m in CAP_PHRASE_RE.finditer(src):
            phrase = re.sub(r"\s+", " ", m.group().strip())
            key = phrase.lower()
            words = key.split()
            if len(words) >= 2 and len(key) >= 6 and key not in seen:
                seen.add(key)
                found.append(phrase)
        for m in CONTENT_WORD_RE.finditer(src):
            w = m.group().lower()
            if w not in STOP_WORDS and not w.isdigit() and w not in seen:
                seen.add(w)
                found.append(w)
    return found


def build_term_lexicon(
    texts: Sequence[str],
    titles: Sequence[str],
    f_id: np.ndarray,
    *,
    vocab_cap: int = LEXICON_CAP,
) -> TermLexicon:
    """Build a compact zero-collision semantic lexicon with prototypes in f_id space."""
    n, r = f_id.shape
    per_unit = [extract_span_terms(texts[i], titles[i]) for i in range(n)]
    # Canonical case-insensitive term frequency while retaining cleanest surface form.
    df: Counter[str] = Counter()
    display: dict[str, str] = {}
    postings: dict[str, list[int]] = defaultdict(list)
    for i, terms in enumerate(per_unit):
        for t in terms:
            k = t.lower()
            df[k] += 1
            if k not in display or (any(c.isupper() for c in t) and not any(c.isupper() for c in display[k])):
                display[k] = t
            postings[k].append(i)

    # Prefer structured codes & informative mid-frequency terms (drop ultra-common noise and 1-char junk).
    max_allowed_df = max(4, int(0.35 * n))
    candidates = []
    for k, freq in df.items():
        if freq > max_allowed_df:
            continue
        is_code = bool(CODE_TOKEN_RE.fullmatch(display[k]))
        idf = math.log((n + 1.0) / (freq + 1.0))
        # Slightly prefer terms seen >= 2 times or structured codes/multi-word phrases.
        salience = idf * (1.8 if is_code else (1.3 if " " in k else (1.0 if freq >= 2 else 0.75)))
        candidates.append((salience, k))
    candidates.sort(key=lambda pair: (-pair[0], pair[1]))
    chosen = candidates[:vocab_cap]
    vocab = tuple(display[k] for _, k in chosen)
    term_to_id = {k: tid for tid, (_, k) in enumerate(chosen)}
    v = len(vocab)

    term_idf = np.zeros(v, dtype=np.float32)
    term_proto = np.zeros((v, r), dtype=np.float32)
    for tid, (_, k) in enumerate(chosen):
        rows = postings[k]
        term_idf[tid] = float(math.log((n + 1.0) / (len(rows) + 1.0)))
        term_proto[tid] = unit_norm_nz(f_id[rows].mean(axis=0))

    unit_terms = np.full((n, UNIT_TERM_CAP), -1, dtype=np.int32)
    for i, terms in enumerate(per_unit):
        tids = [term_to_id[t.lower()] for t in terms if t.lower() in term_to_id]
        # Keep highest-salience unique terms for this unit.
        tids = sorted(set(tids), key=lambda tid: (-term_idf[tid], tid))[:UNIT_TERM_CAP]
        for j, tid in enumerate(tids):
            unit_terms[i, j] = tid
    return TermLexicon(vocab=vocab, term_idf=term_idf, term_proto=term_proto, unit_terms=unit_terms)


# ---------------------------------------------------------------------------
# Identity-Preserving State Encoding, Scoring, Transport, Set Readout & Audits
# ---------------------------------------------------------------------------

def _aggregate_neighbors_by_rel(
    f_id: np.ndarray,
    indptr: np.ndarray,
    nbr_idx: np.ndarray,
    rel: np.ndarray,
    weight: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute weighted mean of neighbor focal codes per relation type r in 0..NUM_RELS-1."""
    n, r_dim = f_id.shape
    agg = np.zeros((NUM_RELS, n, r_dim), dtype=np.float32)
    mask = np.zeros((NUM_RELS, n), dtype=np.float32)
    if len(nbr_idx) == 0:
        return agg, mask
    counts = np.diff(indptr)
    src_rows = np.repeat(np.arange(n, dtype=np.int32), counts)
    wt_f = weight.astype(np.float32)
    for r_type in range(NUM_RELS):
        sel = rel == r_type
        if not sel.any():
            continue
        s = src_rows[sel]
        t = nbr_idx[sel]
        w = wt_f[sel]
        w_sum = np.zeros(n, dtype=np.float32)
        np.add.at(w_sum, s, w)
        np.add.at(agg[r_type], s, f_id[t] * w[:, None])
        has = w_sum > 1e-8
        agg[r_type, has] /= w_sum[has, None]
        mask[r_type, has] = 1.0
    return agg, mask


def encode_state_v2(
    vectors: np.ndarray,
    graph: DirectedGraph,
    keys: np.ndarray,
    weights: WeightsV2,
    *,
    quantize_direct: bool = False,
    pack_i8: bool = False,
) -> StateV2:
    """Materialize identity-preserving directed role states z_out / z_in from donor vectors + graph."""
    weights.validate()
    graph.validate()
    if graph.in_indptr is None or graph.in_src is None or graph.in_rel is None or graph.in_weight is None:
        raise ValueError("encode_state_v2 requires bidirectional CSR graph (in_* arrays present)")
    vecs = unit_norm(vectors)
    mu_bg = vecs.mean(axis=0).astype(np.float32)
    vc = unit_norm_nz(vecs - mu_bg[None, :])
    f_id = unit_norm_nz(vc @ weights.w_id)

    agg_out, mask_out = _aggregate_neighbors_by_rel(
        f_id, graph.out_indptr, graph.out_dst, graph.out_rel, graph.out_weight
    )
    agg_in, mask_in = _aggregate_neighbors_by_rel(
        f_id, graph.in_indptr, graph.in_src, graph.in_rel, graph.in_weight
    )

    c_out = np.zeros_like(f_id)
    c_in = np.zeros_like(f_id)
    for r_type in range(NUM_RELS):
        if mask_out[r_type].any():
            c_out += float(weights.omega_out[r_type]) * (agg_out[r_type] @ weights.a_out[r_type]) * mask_out[r_type, :, None]
        if mask_in[r_type].any():
            c_in += float(weights.omega_in[r_type]) * (agg_in[r_type] @ weights.a_in[r_type]) * mask_in[r_type, :, None]

    ctx_out = unit_norm_nz(c_out)
    ctx_in = unit_norm_nz(c_in)
    alpha = float(sigmoid(weights.logit_self[0]))
    z_out = unit_norm_nz(alpha * f_id + (1.0 - alpha) * ctx_out)
    z_in = unit_norm_nz(alpha * f_id + (1.0 - alpha) * ctx_in)

    direct_kwargs: dict[str, Any]
    if quantize_direct:
        u_q4, u_min, u_scale = quantize_q4(vecs)
        direct_kwargs = dict(units=None, u_q4=u_q4, u_min=u_min, u_scale=u_scale)
    else:
        direct_kwargs = dict(units=vecs)

    if pack_i8:
        f_q8, f_sc = quantize_i8(f_id)
        zo_q8, zo_sc = quantize_i8(z_out)
        zi_q8, zi_sc = quantize_i8(z_in)
        return StateV2(
            keys=np.asarray(keys), mu_bg=mu_bg, graph=graph, alpha_self=alpha,
            f_id_q8=f_q8, f_id_sc=f_sc, z_out_q8=zo_q8, z_out_sc=zo_sc,
            z_in_q8=zi_q8, z_in_sc=zi_sc, **direct_kwargs,
        )
    return StateV2(
        keys=np.asarray(keys), mu_bg=mu_bg, graph=graph, alpha_self=alpha,
        f_id=f_id, z_out=z_out, z_in=z_in, ctx_out=ctx_out, ctx_in=ctx_in,
        **direct_kwargs,
    )


def identity_audit(
    state: StateV2,
    *,
    bar: float = 0.80,
    ctx_wrong_bar: float = 0.65,
    ctx_mean_bar: float = 0.60,
    require_contextual: bool = True,
    max_sample: int = 16384,
) -> dict[str, Any]:
    """Run the A/reader/FIX_ROUND2.md Amendment 1 §3-4 identity test on learned states z_out & z_in.

    Works on BOTH float32 and packed int8 StateV2 (without expanding full float32 buffers) and
    requires BOTH:
      1. Full identity-preserving role states z_out & z_in pass self > wrong >= bar & self > mean >= bar.
      2. Non-trivial directional contextual relation signal (linked_fraction >= 0.50,
         mean_direction_asymmetry_l2 > 1e-4, and pure contextual ctx_out / ctx_in passing
         self > wrong >= ctx_wrong_bar and self > mean >= ctx_mean_bar on active linked rows).
    """
    n = state.num_units
    docs = state.graph.doc_indices
    # Deterministic cross-document derangement for wrong-witness comparison.
    stable = np.lexsort((state.keys, docs))
    _, counts = np.unique(docs, return_counts=True)
    shift = int(max(counts)) if len(counts) > 1 and 2 * int(max(counts)) <= n else max(1, n // 3)
    wrong_idx = np.empty(n, dtype=np.int64)
    wrong_idx[stable] = np.roll(stable, shift)

    if n > max_sample:
        step = max(1, n // max_sample)
        eval_rows = np.arange(0, n, step, dtype=np.int64)[:max_sample]
    else:
        eval_rows = np.arange(n, dtype=np.int64)

    f_eval = state.take_f(eval_rows)
    zo_eval = state.take_z_out(eval_rows)
    zi_eval = state.take_z_in(eval_rows)
    co_eval = state.take_ctx_out(eval_rows)
    ci_eval = state.take_ctx_in(eval_rows)

    w_rows = wrong_idx[eval_rows]
    zo_wrong = state.take_z_out(w_rows)
    zi_wrong = state.take_z_in(w_rows)
    co_wrong = state.take_ctx_out(w_rows)
    ci_wrong = state.take_ctx_in(w_rows)

    def _measure(z_self: np.ndarray, z_w: np.ndarray, active_mask: np.ndarray,
                 w_bar: float, m_bar: float) -> dict[str, float | int | bool]:
        idx = np.flatnonzero(active_mask)
        if len(idx) == 0:
            return dict(active=0, total=int(len(eval_rows)), self_gt_wrong=0.0, self_gt_mean=0.0,
                        med_self=0.0, med_wrong=0.0, med_mean=0.0, passed=False)
        za = z_self[idx]
        fa = f_eval[idx]
        zw = z_w[idx]
        z_mean = unit_norm_nz(za.mean(axis=0, keepdims=True))[0]
        c_self = (za * fa).sum(axis=1)
        c_wrong = (zw * fa).sum(axis=1)
        c_mean = za @ z_mean
        sgw = float((c_self > c_wrong).mean())
        sgm = float((c_self > c_mean).mean())
        return dict(
            active=int(len(idx)),
            total=int(len(eval_rows)),
            self_gt_wrong=round(sgw, 5),
            self_gt_mean=round(sgm, 5),
            med_self=round(float(np.median(c_self)), 5),
            med_wrong=round(float(np.median(c_wrong)), 5),
            med_mean=round(float(np.median(c_mean)), 5),
            passed=bool(sgw >= w_bar and sgm >= m_bar),
        )

    all_mask = np.ones(len(eval_rows), dtype=bool)
    out_full = _measure(zo_eval, zo_wrong, all_mask, bar, bar)
    in_full = _measure(zi_eval, zi_wrong, all_mask, bar, bar)
    ctx_out_mask = np.linalg.norm(co_eval, axis=1) > 1e-6
    ctx_in_mask = np.linalg.norm(ci_eval, axis=1) > 1e-6
    ctx_out_stats = _measure(co_eval, co_wrong, ctx_out_mask, ctx_wrong_bar, ctx_mean_bar)
    ctx_in_stats = _measure(ci_eval, ci_wrong, ctx_in_mask, ctx_wrong_bar, ctx_mean_bar)

    linked = state.graph.has_any()[eval_rows]
    linked_frac = float(linked.mean())
    dir_diff = float(np.linalg.norm(zo_eval[linked] - zi_eval[linked], axis=1).mean()) if linked.any() else 0.0
    ctx_signal_ok = (
        linked_frac >= 0.50
        and dir_diff > 1e-4
        and (ctx_out_stats["active"] > 0 or ctx_in_stats["active"] > 0)
        and (ctx_out_stats["active"] == 0 or bool(ctx_out_stats["passed"]))
        and (ctx_in_stats["active"] == 0 or bool(ctx_in_stats["passed"]))
    )
    overall_pass = bool(out_full["passed"] and in_full["passed"] and (ctx_signal_ok if require_contextual else True))
    return dict(
        bar=bar,
        ctx_wrong_bar=ctx_wrong_bar,
        ctx_mean_bar=ctx_mean_bar,
        z_out=out_full,
        z_in=in_full,
        ctx_out=ctx_out_stats,
        ctx_in=ctx_in_stats,
        linked_fraction=round(linked_frac, 5),
        mean_direction_asymmetry_l2=round(dir_diff, 5),
        contextual_signal_passed=bool(ctx_signal_ok),
        passed=overall_pass,
    )


def rank_features_v2(
    q_proj: np.ndarray,
    state: StateV2,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute 5 masked directional relevance features + explicit binary presence mask."""
    has_in = state.graph.has_in().astype(np.float32)
    has_out = state.graph.has_out().astype(np.float32)
    di, do, df, ci, co = state.role_dots(q_proj)
    f0 = di * has_in
    f1 = do * has_out
    f2 = df
    f3 = ci * has_in
    f4 = co * has_out
    feats = np.stack((f0, f1, f2, f3, f4), axis=-1).astype(np.float32)
    mask = np.stack((has_in, has_out, np.ones_like(has_in), has_in, has_out), axis=-1).astype(np.float32)
    return feats, mask


def direct_score_v2(query: np.ndarray, state: StateV2, weights: WeightsV2) -> tuple[np.ndarray, np.ndarray]:
    """Compute direct donor cosine + strictly masked, clipped contextual score (fixing B1/B2)."""
    weights.validate()
    q = unit_norm(query)
    q_proj = unit_norm_nz(q @ weights.r_query)
    dense = state.direct_dots(q)
    feats, mask = rank_features_v2(q_proj, state)
    z = np.clip((feats - weights.rank_mean) / weights.rank_scale, -Z_CLIP, Z_CLIP) * mask
    ctx_lift = float(weights.beta_ctx[0]) * (z @ weights.rank_w)
    return (dense + ctx_lift).astype(np.float32), q_proj


def transport_score_v2(
    query: np.ndarray,
    direct_scores: np.ndarray,
    state: StateV2,
    weights: WeightsV2,
    *,
    num_seeds: int = 16,
    seed_temp: float = 14.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Directed focal-conditioned latent transport with residual-need composition.

    Works identically on float32 and packed int8 StateV2 AND in compact 1-CSR serving mode
    (resolving document-lineage superseding witnesses for both header and body spans).
    """
    n = state.num_units
    transport = np.zeros(n, dtype=np.float32)
    auth_triggered = np.zeros(n, dtype=bool)
    if n == 0:
        return transport, auth_triggered
    g = state.graph
    has_out_edges = len(g.out_dst) > 0
    has_auth_idx = g.auth_doc_witness is not None and len(g.auth_doc_witness) > 0
    if not has_out_edges and not has_auth_idx:
        return transport, auth_triggered

    q = unit_norm(query)
    m = min(num_seeds, n)
    order = np.lexsort((state.keys, -direct_scores))
    seeds = order[:m]
    s_vals = direct_scores[seeds].astype(np.float64)
    shifted = (s_vals - s_vals[0]) * seed_temp
    seed_w = np.exp(np.clip(shifted, -40.0, 0.0))
    seed_w = (seed_w / max(seed_w.sum(), 1e-12)).astype(np.float32)

    q_hop2 = (q @ weights.w_q2).astype(np.float32)
    eta_bind = float(weights.eta_bind[0])
    eta_dir = float(weights.eta_dir[0])
    lam = weights.lambda_rel.astype(np.float32)

    seed_f = state.take_f(seeds)
    seed_zo = state.take_z_out(seeds)

    for si, (s_idx, sw) in enumerate(zip(seeds, seed_w, strict=True)):
        s = int(s_idx)
        r_need = unit_norm_nz(q_hop2 - seed_f[si] @ weights.w_sub)
        # 1. Propagate along directed outgoing edges (s --r--> t).
        e0, e1 = int(g.out_indptr[s]), int(g.out_indptr[s + 1])
        if e1 > e0:
            dsts = g.out_dst[e0:e1]
            rels = g.out_rel[e0:e1]
            wts = g.out_weight[e0:e1].astype(np.float32)
            dst_zi = state.take_z_in(dsts)
            res_align = np.maximum(0.0, dst_zi @ r_need)
            dir_align = np.maximum(0.0, direct_scores[dsts])
            for k_e in range(len(dsts)):
                t = int(dsts[k_e])
                r_type = int(rels[k_e])
                bind = max(0.0, float((seed_zo[si] @ weights.m_bind[r_type]) @ dst_zi[k_e]))
                compat = float(res_align[k_e]) + eta_bind * bind + eta_dir * float(dir_align[k_e])
                if r_type == REL_AUTHORITY:
                    compat += 0.50
                    auth_triggered[t] = True
                transport[t] += float(sw) * float(lam[r_type]) * float(wts[k_e]) * compat

        # 2. Document-lineage incoming AUTHORITY witnesses: if ANY span (header OR body!) of an
        #    obsolete document is a seed, surface its active superseding witness t_new immediately!
        surfaced_for_seed: set[int] = set()
        for t_new, wt_a in g.authority_witnesses_for_doc(int(g.doc_indices[s])):
            if t_new != s:
                auth_triggered[t_new] = True
                transport[t_new] += float(sw) * float(lam[REL_AUTHORITY]) * float(wt_a) * 1.5
                surfaced_for_seed.add(t_new)
        if g.in_indptr is not None and g.in_rel is not None and g.in_src is not None and g.in_weight is not None:
            ie0, ie1 = int(g.in_indptr[s]), int(g.in_indptr[s + 1])
            if ie1 > ie0:
                in_rels = g.in_rel[ie0:ie1]
                if (in_rels == REL_AUTHORITY).any():
                    in_srcs = g.in_src[ie0:ie1]
                    in_wts = g.in_weight[ie0:ie1].astype(np.float32)
                    for k_e in range(len(in_srcs)):
                        if int(in_rels[k_e]) == REL_AUTHORITY:
                            t_new = int(in_srcs[k_e])
                            if t_new not in surfaced_for_seed:
                                auth_triggered[t_new] = True
                                transport[t_new] += float(sw) * float(lam[REL_AUTHORITY]) * float(in_wts[k_e]) * 1.5
    return transport, auth_triggered


def metered_slate_base(
    slate_indices: np.ndarray,
    direct_scores: np.ndarray,
    transport_scores: np.ndarray,
    channels: dict[int, str],
) -> np.ndarray:
    """Compute monotone-calibrated cosine-scale base scores preserving metered-union reachability.

    Direct candidates receive direct_scores + 0.25*transport_scores. Metered authority_witness and
    transport candidates receive max(raw, interpolated surrounding direct envelope) so:
      - At w_set_rank == 0 (WSP init), set_relation_readout_np preserves metered union & unbounded reach.
      - When w_set_rank != 0 (trained), h_set @ w_set_rank directly reorders the served top-K slate.
    """
    k = len(slate_indices)
    if k == 0:
        return np.empty(0, dtype=np.float32)
    raw = (direct_scores[slate_indices] + 0.25 * transport_scores[slate_indices]).astype(np.float32)
    is_direct = np.array([channels.get(int(row), "direct") == "direct" for row in slate_indices], dtype=bool)
    if is_direct.all() or not is_direct.any():
        return raw

    out = raw.copy()
    dir_pos = np.flatnonzero(is_direct)
    for j in range(k):
        if is_direct[j]:
            continue
        # Find nearest surrounding direct slots in the metered slate.
        prev_candidates = dir_pos[dir_pos < j]
        next_candidates = dir_pos[dir_pos > j]
        if len(prev_candidates) and len(next_candidates):
            p = int(prev_candidates[-1])
            q = int(next_candidates[0])
            frac = float(j - p) / float(q - p)
            hi = float(direct_scores[slate_indices[p]])
            lo = float(direct_scores[slate_indices[q]])
            anchor = hi - frac * max(hi - lo, 1e-4)
        elif len(prev_candidates):
            p = int(prev_candidates[-1])
            anchor = float(direct_scores[slate_indices[p]]) - 1e-3 * float(j - p)
        else:
            q = int(next_candidates[0])
            anchor = float(direct_scores[slate_indices[q]]) + 1e-3 * float(q - j)
        out[j] = np.float32(max(float(raw[j]), anchor))
    return out


def merge_direct_and_transport(
    direct_scores: np.ndarray,
    transport: np.ndarray,
    auth_triggered: np.ndarray,
    keys: np.ndarray,
    *,
    direct_per_transport: int = 3,
    transport_floor: float = 1e-4,
) -> tuple[np.ndarray, dict[int, str]]:
    """Equal-width deduplicated metered union breaking the +/-0.15 cosine reachability ceiling.

    Admits mandatory triggered authority witnesses first, then interleaves direct_per_transport
    direct candidates with 1 transported candidate, deduplicating deterministically.
    """
    n = len(keys)
    direct_order = np.lexsort((keys, -direct_scores))
    auth_idx = np.flatnonzero(auth_triggered)
    auth_order = auth_idx[np.lexsort((keys[auth_idx], -transport[auth_idx]))] if len(auth_idx) else np.empty(0, dtype=np.int64)
    tr_idx = np.flatnonzero((transport > transport_floor) & ~auth_triggered)
    tr_order = tr_idx[np.lexsort((keys[tr_idx], -transport[tr_idx]))] if len(tr_idx) else np.empty(0, dtype=np.int64)

    if len(auth_order) == 0 and len(tr_order) == 0:
        return direct_order, {}

    merged = np.empty(n, dtype=np.int64)
    seen = np.zeros(n, dtype=bool)
    channel: dict[int, str] = {}
    out_pos = 0

    # Reserve at most 2 immediate slots for triggered authority witnesses after the top direct hit.
    d_ptr = 0
    if n > 0:
        first = int(direct_order[0])
        merged[out_pos] = first
        seen[first] = True
        channel[first] = "direct"
        out_pos += 1
        d_ptr = 1

    for a_row in auth_order[:2]:
        idx = int(a_row)
        if not seen[idx]:
            merged[out_pos] = idx
            seen[idx] = True
            channel[idx] = "authority_witness"
            out_pos += 1

    # Remaining authority witnesses join the front of transport order.
    tr_queue = np.concatenate((auth_order[2:], tr_order)) if len(auth_order) > 2 else tr_order
    t_ptr = 0

    while out_pos < n:
        added_d = 0
        while added_d < direct_per_transport and d_ptr < n and out_pos < n:
            idx = int(direct_order[d_ptr])
            d_ptr += 1
            if not seen[idx]:
                merged[out_pos] = idx
                seen[idx] = True
                channel[idx] = "direct"
                out_pos += 1
                added_d += 1
        while t_ptr < len(tr_queue) and out_pos < n:
            idx = int(tr_queue[t_ptr])
            t_ptr += 1
            if not seen[idx]:
                merged[out_pos] = idx
                seen[idx] = True
                channel[idx] = "transport"
                out_pos += 1
                break
        if d_ptr >= n and t_ptr >= len(tr_queue):
            break
    return merged, channel


def set_relation_readout_np(
    slate_indices: np.ndarray,
    base_scores: np.ndarray,
    state: StateV2,
    weights: WeightsV2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cross-candidate 1-layer Set-Relation Attention over top-K admitted candidates (NumPy).

    Mirrors JointReaderV2.set_readout() bit-for-bit in float32 and works on packed int8 StateV2.
    Returns (calibrated_logits[K], auth_logits[K, 3], set_hidden[K, R]).
    """
    k = len(slate_indices)
    if k == 0:
        return np.empty(0, dtype=np.float32), np.empty((0, 3), dtype=np.float32), np.empty((0, weights.w_id.shape[1]), dtype=np.float32)

    h0 = unit_norm_nz(state.take_f(slate_indices) + 0.5 * state.take_z_out(slate_indices) + 0.5 * state.take_z_in(slate_indices))
    q_s = h0 @ weights.w_set_q  # (K, H)
    k_s = h0 @ weights.w_set_k  # (K, H)
    v_s = h0 @ weights.w_set_v  # (K, H)
    attn_logits = (q_s @ k_s.T) / math.sqrt(float(SET_HEAD_DIM))

    # Pairwise directed-edge & same-document attention bias.
    pos_map = {int(row): idx for idx, row in enumerate(slate_indices)}
    g = state.graph
    docs = g.doc_indices[slate_indices]
    same_doc = (docs[:, None] == docs[None, :]) & (~np.eye(k, dtype=bool))
    attn_logits = attn_logits + same_doc.astype(np.float32) * float(weights.set_edge_bias[NUM_RELS])
    for j_pos, row in enumerate(slate_indices):
        e0, e1 = int(g.out_indptr[int(row)]), int(g.out_indptr[int(row) + 1])
        for e in range(e0, e1):
            dst = int(g.out_dst[e])
            if dst in pos_map:
                attn_logits[j_pos, pos_map[dst]] += float(weights.set_edge_bias[int(g.out_rel[e])])

    attn_logits = attn_logits - attn_logits.max(axis=1, keepdims=True)
    attn = np.exp(attn_logits)
    attn = attn / np.maximum(attn.sum(axis=1, keepdims=True), 1e-8)
    h_set = h0 + (attn @ v_s) @ weights.w_set_o  # (K, R)

    tau = float(np.exp(weights.log_temp[0]))
    refined = base_scores.astype(np.float32) + (h_set @ weights.w_set_rank).astype(np.float32)
    cal_logits = (refined / tau).astype(np.float32)
    auth_in = np.concatenate([h_set, g.auth_feat[slate_indices].astype(np.float32)], axis=-1)
    auth_logits = (auth_in @ weights.w_auth + weights.b_auth[None, :]).astype(np.float32)
    return cal_logits, auth_logits, h_set.astype(np.float32)


def score_terms_v2(
    q_proj: np.ndarray,
    state: StateV2,
    weights: WeightsV2,
    lexicon: TermLexicon,
    order: Sequence[int],
    *,
    cap: int = 8,
) -> list[str]:
    """Zero-collision semantic term scoring over exact terms attached to selected occurrences."""
    if not lexicon.vocab or len(order) == 0:
        return []
    rows_arr = np.asarray([int(r) for r in order], dtype=np.int64)
    zo_rows = state.take_z_out(rows_arr)
    zi_rows = state.take_z_in(rows_arr)
    vocab_n = len(lexicon.vocab)
    scored: dict[str, tuple[float, int]] = {}
    for rank_pos, r_idx in enumerate(rows_arr):
        tids = lexicon.unit_terms[int(r_idx)].astype(np.int64)
        valid = tids[(tids >= 0) & (tids < vocab_n)]
        if len(valid) == 0:
            continue
        ctx = unit_norm_nz(q_proj + zo_rows[rank_pos] + zi_rows[rank_pos])
        proj_ctx = ctx @ weights.w_term  # (R,)
        dots = lexicon.term_proto[valid] @ proj_ctx
        for tid, dot_v in zip(valid, dots, strict=True):
            tid_i = int(tid)
            term = lexicon.vocab[tid_i]
            pri = float(dot_v) + 1.0 / (rank_pos + 1.0) + 0.12 * float(lexicon.term_idf[tid_i])
            cand = (pri, -rank_pos)
            if term not in scored or cand > scored[term]:
                scored[term] = cand
    return sorted(scored, key=lambda t: (-scored[t][0], -scored[t][1], t))[:cap]


def rank_v2(
    query: np.ndarray,
    state: StateV2,
    weights: WeightsV2,
    *,
    num_seeds: int = 16,
    direct_per_transport: int = 3,
    slate_k: int = 32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[int, str], np.ndarray]:
    """Full V2 ranking: Direct + Masked Context -> Directed Transport -> Metered Union -> Set Rerank."""
    dir_scores, q_proj = direct_score_v2(query, state, weights)
    tr_scores, auth_trig = transport_score_v2(query, dir_scores, state, weights, num_seeds=num_seeds)
    order, channels = merge_direct_and_transport(
        dir_scores, tr_scores, auth_trig, state.keys,
        direct_per_transport=direct_per_transport,
    )
    if slate_k > 1 and len(order) > 1 and np.any(weights.w_set_rank != 0.0):
        k_eff = min(slate_k, len(order))
        slate = order[:k_eff]
        base = metered_slate_base(slate, dir_scores, tr_scores, channels)
        cal_logits, _, _ = set_relation_readout_np(slate, base, state, weights)
        rerank = np.lexsort((state.keys[slate], -cal_logits))
        order = order.copy()
        order[:k_eff] = slate[rerank]
    return order, dir_scores, tr_scores, channels, q_proj


# ---------------------------------------------------------------------------
# Closed-Form Zero-SGD WSP V2 Initializer (Fixing B1 & B2)
# ---------------------------------------------------------------------------

def _ridge_map(X: np.ndarray, Y: np.ndarray, *, lam: float = 32.0, anchor: np.ndarray | None = None) -> np.ndarray:
    X64 = np.asarray(X, dtype=np.float64)
    Y64 = np.asarray(Y, dtype=np.float64)
    d_in = X64.shape[1]
    if anchor is not None:
        A0 = np.asarray(anchor, dtype=np.float64)
        rhs = X64.T @ (Y64 - X64 @ A0)
        delta = np.linalg.solve(X64.T @ X64 + lam * np.eye(d_in), rhs)
        return (A0 + delta).astype(np.float32)
    return np.linalg.solve(X64.T @ X64 + lam * np.eye(d_in), X64.T @ Y64).astype(np.float32)


def fit_wsp_v2(
    *,
    source_units: np.ndarray,
    source_graph: DirectedGraph,
    fit_worlds: Sequence[dict[str, Any]],
    rel_dim: int = REL_DIM,
) -> tuple[WeightsV2, dict[str, Any]]:
    """Closed-form zero-SGD WSP initialization from non-SMOKE source + audited multi-hop worlds.

    Args:
        source_units: unit-normalized donor vectors of source-only corpus (e.g. loong_paper).
        source_graph: DirectedGraph for source_units (SEQ_NEXT / SEQ_PREV / CROSS_BRIDGE).
        fit_worlds: audited non-SMOKE multi-hop worlds (e.g. family_train_v2), each dict with:
            units: float32[N_w, D], graph: DirectedGraph, keys: str[N_w],
            tasks: list of dict(query: float32[D], pos_indices: list[int], neg_indices: list[int],
                                hop_pair: tuple[int, int] | None, lexicon: TermLexicon | None)
    Returns:
        (WeightsV2, diagnostics_dict) with mandatory B1 non-negativity & margin verification.
    """
    if not fit_worlds:
        raise ValueError("fit_wsp_v2 requires audited asymmetric query->evidence fit_worlds (fixing B2)")
    d = source_units.shape[1]

    # 1. Centered SVD basis W_id (D -> rel_dim) across all fit-corpus units.
    u_blocks = [unit_norm(source_units)] + [unit_norm(w["units"]) for w in fit_worlds]
    u_all = np.concatenate(u_blocks, axis=0)
    mu_all = u_all.mean(axis=0, keepdims=True)
    uc_all = unit_norm_nz(u_all - mu_all)
    cov = (uc_all.T @ uc_all) / max(len(uc_all), 1)
    eigvals, eigvecs = np.linalg.eigh(cov.astype(np.float64))
    top_idx = np.argsort(eigvals)[::-1][:rel_dim]
    w_id = eigvecs[:, top_idx].astype(np.float32)
    explained_var = float(eigvals[top_idx].sum() / max(eigvals.sum(), 1e-12))

    # Project source_units & each fit world into centered f_id space.
    f_src = unit_norm_nz(unit_norm_nz(unit_norm(source_units) - source_units.mean(axis=0, keepdims=True)) @ w_id)
    world_f = []
    for w in fit_worlds:
        uw = unit_norm(w["units"])
        world_f.append(unit_norm_nz(unit_norm_nz(uw - uw.mean(axis=0, keepdims=True)) @ w_id))

    # 2. Fit distinct asymmetric directed relation operators A_out[r] and A_in[r].
    eye_r = np.eye(rel_dim, dtype=np.float32)
    a_out = np.stack([eye_r.copy() for _ in range(NUM_RELS)], axis=0)
    a_in = np.stack([eye_r.copy() for _ in range(NUM_RELS)], axis=0)

    # Extract directed pairs from source_graph (capped deterministically at 8192 per type).
    src_counts = np.diff(source_graph.out_indptr)
    src_rows = np.repeat(np.arange(source_graph.num_units, dtype=np.int32), src_counts)
    for r_type in (REL_SEQ_NEXT, REL_SEQ_PREV, REL_CROSS_BRIDGE):
        sel = source_graph.out_rel == r_type
        s_list, t_list = [], []
        if sel.any():
            s_idx = src_rows[sel][:8192]
            t_idx = source_graph.out_dst[sel][:8192]
            s_list.append(f_src[s_idx])
            t_list.append(f_src[t_idx])
        if r_type == REL_CROSS_BRIDGE:
            # Add audited directed hop1 -> hop2 pairs from fit_worlds!
            for fw, w in zip(world_f, fit_worlds, strict=True):
                h1, h2 = [], []
                for task in w["tasks"]:
                    hp = task.get("hop_pair")
                    if hp is not None:
                        h1.append(fw[hp[0]])
                        h2.append(fw[hp[1]])
                if h1:
                    s_list.append(np.stack(h1))
                    t_list.append(np.stack(h2))
        if s_list:
            Xs = np.concatenate(s_list, axis=0)
            Xt = np.concatenate(t_list, axis=0)
            # Outgoing predicts target from source; incoming predicts source from target (strictly asymmetric!).
            a_out[r_type] = _ridge_map(Xs, Xt, lam=32.0, anchor=eye_r)
            a_in[r_type] = _ridge_map(Xt, Xs, lam=32.0, anchor=eye_r)

    # Authority channel starts with mild asymmetric directional prior (distinct out vs in).
    # Rotate two subspaces slightly in opposite directions so superseding != superseded even pre-SGD.
    rot = eye_r.copy()
    rot[0, 0] = rot[1, 1] = 0.96
    rot[0, 1] = 0.28
    rot[1, 0] = -0.28
    a_out[REL_AUTHORITY] = rot
    a_in[REL_AUTHORITY] = rot.T

    omega_out = np.array([1.0, 0.75, 1.15, 1.35], dtype=np.float32)
    omega_in = np.array([0.85, 1.05, 1.10, 1.40], dtype=np.float32)
    logit_self = np.array([math.log(0.72 / 0.28)], dtype=np.float32)  # sigmoid = 0.72

    # 3. Fit asymmetric query projector R_q & residual-need operator (W_q2, W_sub) on REAL queries!
    q_list, pos_f_list = [], []
    q_h2_list, f1_list, f2_list = [], [], []
    for fw, w in zip(world_f, fit_worlds, strict=True):
        for task in w["tasks"]:
            q = unit_norm(task["query"])
            for pi in task["pos_indices"]:
                q_list.append(q)
                pos_f_list.append(fw[pi])
            hp = task.get("hop_pair")
            if hp is not None:
                q_h2_list.append(q)
                f1_list.append(fw[hp[0]])
                f2_list.append(fw[hp[1]])
    if len(q_list) < 8:
        raise ValueError("Insufficient audited asymmetric query->evidence pairs for WSP fit")
    Q_all = np.stack(q_list)
    F_pos_all = np.stack(pos_f_list)
    r_query = _ridge_map(Q_all, F_pos_all, lam=32.0, anchor=w_id)

    if len(q_h2_list) >= 8:
        Qh = np.stack(q_h2_list)
        F1 = np.stack(f1_list)
        F2 = np.stack(f2_list)
        X_res = np.concatenate([Qh, -F1], axis=1)  # predicts F2 = Qh @ W_q2 - F1 @ W_sub
        anchor_res = np.concatenate([r_query, 0.25 * eye_r], axis=0)
        W_res = _ridge_map(X_res, F2, lam=48.0, anchor=anchor_res)
        w_q2 = W_res[:d]
        w_sub = W_res[d:]
    else:
        w_q2 = r_query.copy()
        w_sub = (0.25 * eye_r).astype(np.float32)

    # 4. Fit directed bilinear binding compatibility M_bind[r] + within-task rank weights on audited tasks!
    # Provisional weights to encode fit-world states for contrast extraction.
    m_bind = np.stack([eye_r.copy() for _ in range(NUM_RELS)], axis=0)
    provisional = WeightsV2(
        w_id=w_id, a_out=a_out, a_in=a_in, omega_out=omega_out, omega_in=omega_in,
        logit_self=logit_self, r_query=r_query, w_q2=w_q2, w_sub=w_sub, m_bind=m_bind,
        rank_w=np.ones(RANK_FEAT_DIM, dtype=np.float32),
        rank_mean=np.zeros(RANK_FEAT_DIM, dtype=np.float32),
        rank_scale=np.ones(RANK_FEAT_DIM, dtype=np.float32),
        beta_ctx=np.array([0.08], dtype=np.float32),
        lambda_rel=np.array([0.85, 0.70, 1.00, 1.50], dtype=np.float32),
        eta_bind=np.array([0.35], dtype=np.float32),
        eta_dir=np.array([0.35], dtype=np.float32),
        log_temp=np.array([math.log(DEFAULT_TEMP)], dtype=np.float32),
        w_set_q=np.zeros((rel_dim, SET_HEAD_DIM), dtype=np.float32),
        w_set_k=np.zeros((rel_dim, SET_HEAD_DIM), dtype=np.float32),
        w_set_v=np.zeros((rel_dim, SET_HEAD_DIM), dtype=np.float32),
        w_set_o=np.zeros((SET_HEAD_DIM, rel_dim), dtype=np.float32),
        set_edge_bias=np.array([0.1, 0.1, 0.25, 0.5, -0.15], dtype=np.float32),
        w_set_rank=np.zeros(rel_dim, dtype=np.float32),
        w_term=eye_r.copy(),
        w_auth=np.zeros((rel_dim + AUTH_FEAT_DIM, 3), dtype=np.float32),
        b_auth=np.zeros(3, dtype=np.float32),
    )

    # Encode fit worlds and gather audited (pos vs verified_neg) rank contrasts & binding pairs.
    rank_X_list, rank_y_list, rank_w_list = [], [], []
    bind_pos_s, bind_pos_t = [], []
    term_X_list, term_Y_list = [], []
    pos_feat_acc, neg_feat_acc = [], []

    for w in fit_worlds:
        st = encode_state_v2(w["units"], w["graph"], w["keys"], provisional)
        lex: TermLexicon | None = w.get("lexicon")
        if lex is None and w.get("texts") is not None and w.get("titles") is not None:
            lex = build_term_lexicon(w["texts"], w["titles"], st.f_id)
        for task in w["tasks"]:
            q = unit_norm(task["query"])
            qp = unit_norm_nz(q @ r_query)
            pos_idx = list(task["pos_indices"])
            neg_idx = list(task["neg_indices"])
            if not pos_idx or not neg_idx:
                continue
            feats, mask = rank_features_v2(qp, st)
            cands = pos_idx + neg_idx
            X_c = feats[cands]
            y_c = np.r_[np.ones(len(pos_idx), dtype=np.float64), np.zeros(len(neg_idx), dtype=np.float64)]
            # Balance positive and negative total weight per task.
            wt_c = np.r_[np.full(len(pos_idx), 1.0 / len(pos_idx)), np.full(len(neg_idx), 1.0 / len(neg_idx))]
            rank_X_list.append(X_c)
            rank_y_list.append(y_c)
            rank_w_list.append(wt_c)
            pos_feat_acc.append(feats[pos_idx].mean(axis=0))
            neg_feat_acc.append(feats[neg_idx].mean(axis=0))

            hp = task.get("hop_pair")
            if hp is not None:
                bind_pos_s.append(st.z_out[hp[0]])
                bind_pos_t.append(st.z_in[hp[1]])

            # Term alignment pairs using the EXACT SAME normalized 3-vector context as serving!
            if lex is not None and lex.vocab:
                for pi in pos_idx:
                    tids = lex.unit_terms[pi]
                    valid = tids[tids >= 0]
                    if len(valid) > 0:
                        ctx_t = unit_norm_nz(qp + st.z_out[pi] + st.z_in[pi])
                        for tid in valid:
                            term_X_list.append(ctx_t)
                            term_Y_list.append(lex.term_proto[int(tid)])

    if not rank_X_list:
        raise ValueError("No audited within-task contrasts available for WSP rank fitting")

    # B1 MANDATORY POSITIVITY CHECK: verify audited positives strictly exceed negatives on primary features!
    pos_means = np.mean(pos_feat_acc, axis=0)
    neg_means = np.mean(neg_feat_acc, axis=0)
    margins = pos_means - neg_means
    if float(margins[2]) <= 0.0:
        raise ValueError(f"B1 sanity check failed: negative focal query margin {margins.tolist()}")

    raw_rank_w, r_mean, r_scale = fit_within_task_ridge(rank_X_list, rank_y_list, rank_w_list, lam=2.0)
    # Clamp tiny collinear negative noise to 0 while requiring strictly positive total weight!
    rank_w = np.maximum(raw_rank_w.astype(np.float32), 0.0)
    if float(rank_w.sum()) <= 1e-6:
        raise ValueError(f"B1 sanity check failed: fit_within_task_ridge produced non-positive weights {raw_rank_w}")
    # Normalize rank_w to unit L1 scale so beta_ctx directly controls contextual contribution scale.
    rank_w = (rank_w / float(rank_w.sum())).astype(np.float32)

    if len(bind_pos_s) >= 8:
        m_bind[REL_CROSS_BRIDGE] = _ridge_map(
            np.stack(bind_pos_s), np.stack(bind_pos_t), lam=32.0, anchor=eye_r
        )
    # Also fit directional compatibility for SEQ_NEXT / SEQ_PREV from source_graph pairs.
    for r_type in (REL_SEQ_NEXT, REL_SEQ_PREV):
        m_bind[r_type] = a_out[r_type].copy()
    m_bind[REL_AUTHORITY] = a_out[REL_AUTHORITY].copy()

    # 5. Fit zero-collision semantic term projection W_term on identical 3-vector serving context!
    if len(term_X_list) >= 8:
        w_term = _ridge_map(np.stack(term_X_list), np.stack(term_Y_list), lam=24.0, anchor=eye_r)
    else:
        w_term = eye_r.copy()

    # 6. Initialize cross-candidate set attention with deterministic small orthogonal projection
    #    (w_set_rank starts at 0 so WSP starts unperturbed and SGD unlocks cross-candidate reranking).
    rng = np.random.default_rng(20261201)
    q_init = rng.normal(scale=1.0 / math.sqrt(rel_dim), size=(rel_dim, SET_HEAD_DIM)).astype(np.float32)
    k_init = q_init.copy()
    v_init = rng.normal(scale=1.0 / math.sqrt(rel_dim), size=(rel_dim, SET_HEAD_DIM)).astype(np.float32)
    o_init = rng.normal(scale=0.1 / math.sqrt(SET_HEAD_DIM), size=(SET_HEAD_DIM, rel_dim)).astype(np.float32)

    # 7. Witness-conditioned 3-class authority head (classes: 0=current_witnessed, 1=obsolete_with_witness, 2=unresolved_verify).
    #    Initialized purely from the 6 explicit witness features so zero-SGD authority triage
    #    never revives an obsolete source when its successor is withdrawn!
    w_auth = np.zeros((rel_dim + AUTH_FEAT_DIM, 3), dtype=np.float32)
    b_auth = np.array([-0.5, -1.0, 0.8], dtype=np.float32)  # conservative default: unresolved_verify
    # Feature 0: is_active_env -> supports current_witnessed
    w_auth[rel_dim + 0, :] = [2.2, -1.5, -0.5]
    # Feature 1: is_withdrawn_or_superseded -> strongly suppresses current, supports obsolete
    w_auth[rel_dim + 1, :] = [-3.5, 2.2, 0.6]
    # Feature 2: has_incoming_supersedes -> confirms obsolete_with_witness!
    w_auth[rel_dim + 2, :] = [-3.0, 3.2, -0.8]
    # Feature 3: missing_successor_tombstone -> FORCES unresolved_verify (NON-REVIVAL!)
    w_auth[rel_dim + 3, :] = [-4.0, -0.8, 4.2]
    # Feature 4: has_outgoing_supersedes -> corroborates current_witnessed
    w_auth[rel_dim + 4, :] = [1.8, -1.2, -0.4]
    # Feature 5: recency (mild tie-breaker only)
    w_auth[rel_dim + 5, :] = [0.3, -0.2, 0.0]

    weights = WeightsV2(
        w_id=w_id,
        a_out=a_out,
        a_in=a_in,
        omega_out=omega_out,
        omega_in=omega_in,
        logit_self=logit_self,
        r_query=r_query,
        w_q2=w_q2,
        w_sub=w_sub,
        m_bind=m_bind,
        rank_w=rank_w,
        rank_mean=r_mean.astype(np.float32),
        rank_scale=np.maximum(r_scale.astype(np.float32), 1e-4),
        beta_ctx=np.array([0.08], dtype=np.float32),
        lambda_rel=np.array([0.85, 0.70, 1.00, 1.50], dtype=np.float32),
        eta_bind=np.array([0.35], dtype=np.float32),
        eta_dir=np.array([0.35], dtype=np.float32),
        log_temp=np.array([math.log(DEFAULT_TEMP)], dtype=np.float32),
        w_set_q=q_init,
        w_set_k=k_init,
        w_set_v=v_init,
        w_set_o=o_init,
        set_edge_bias=np.array([0.10, 0.10, 0.25, 0.50, -0.15], dtype=np.float32),
        w_set_rank=np.zeros(rel_dim, dtype=np.float32),
        w_term=w_term,
        w_auth=w_auth,
        b_auth=b_auth,
    )
    weights.validate()

    diagnostics = dict(
        rel_dim=rel_dim,
        svd_explained_variance=round(explained_var, 5),
        asymmetric_query_pairs=len(q_list),
        hop2_residual_triples=len(q_h2_list),
        audited_contrast_tasks=len(rank_X_list),
        term_alignment_pairs=len(term_X_list),
        pos_feature_means=[round(float(v), 5) for v in pos_means],
        neg_feature_means=[round(float(v), 5) for v in neg_means],
        feature_margins=[round(float(v), 5) for v in margins],
        raw_rank_w=[round(float(v), 5) for v in raw_rank_w],
        rank_w=[round(float(v), 5) for v in rank_w],
        a_out_vs_in_fro_diff=[
            round(float(np.linalg.norm(a_out[r] - a_in[r])), 5) for r in range(NUM_RELS)
        ],
        seq_next_vs_prev_fro_diff=round(float(np.linalg.norm(a_out[REL_SEQ_NEXT] - a_out[REL_SEQ_PREV])), 5),
    )
    return weights, diagnostics
