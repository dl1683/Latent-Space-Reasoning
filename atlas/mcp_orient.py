"""Stdio MCP server exposing ONE tool, `atlas_orient`, over one trusted local Atlas snapshot.

  python -B -P -m atlas.mcp_orient --index <atlas_dir> [--encoder auto] [--default-k 12] [--max-per-source 1]
      [--sig-2hop] [--lean-mcp --hybrid-bm25 --lazy-anchors [--max-bridges <n>]]
      [--backend-factory module:callable --receipt-log <jsonl> --run-id <question-id>]

Stdlib-only JSON-RPC 2.0 over newline-delimited UTF-8. The protocol owns a private dup of the
original stdout; fd 1 / sys.stdout are pointed at stderr for the whole process so library
warnings can never corrupt the stream. Zero raw corpus reads, no open/read tool, snapshot is
never mutated: the calling harness opens raw files itself with its own tools.

Warm mode: `--serve-tcp 127.0.0.1:0` loads the encoder/snapshot once and serves per-connection MCP sessions on
loopback after a bearer-token handshake (token from env ATLAS_MCP_TOKEN); `python -B -P <abs>/atlas/mcp_orient.py
--connect-tcp 127.0.0.1:<port>` is the stdlib-only stdio<->TCP proxy (no atlas/numpy/torch import).

An adapter factory is trusted local code called once at startup as factory(atlas=..., index=..., encoder=...).
It returns an object with kind="tier1", name, and orient(query, *, k, hop2_quota, max_per_source), which
returns (OrientationResult, receipt). The receipt is persisted outside the prompt and requires exact
source-manifest/pin identities, admitted and actually used item IDs, reader invocations, status/fallback,
raw-source reads, latent steps, and the actual memory budget. The MCP tool arguments stay unchanged across arms.
"""
from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Mapping
import contextlib
import hashlib
import hmac
import importlib
import json
import os
from pathlib import Path
import math
import socket
import socketserver
import sys
import threading
import time
import unicodedata
import uuid
from typing import Any

TOOL = "atlas_orient"
PROTOCOLS = ("2025-11-25", "2025-06-18")  # non-batching versions only
MAX_QUERY_CHARS, MAX_K, TOP_FOLDERS = 2000, 30, 16
MAX_SUBQUERIES, MAX_SUBQUERY_CHARS = 6, 400
TOKEN_ENV, AUTH_TIMEOUT_S, MAX_FRAME_BYTES = "ATLAS_MCP_TOKEN", 5.0, 1 << 20
MAX_LAZY_FRAME_BYTES = 2048  # --lazy-anchors: one whole serialized tools/call reply frame, newline included
MAX_CONNECTIONS = 16  # warm daemon: concurrent connections (incl. pre-auth); excess are closed at accept
_DIGEST = {"type": "string", "pattern": "^[0-9a-f]{64}$", "maxLength": 64}
_RECEIPT_FIELDS = {
    "source_id": {"type": "string", "minLength": 1, "pattern": r"\S"},
    "byte_start": {"type": "integer", "minimum": 0},
    "byte_end": {"type": "integer", "minimum": 1},
    "sha256": _DIGEST,
    "epoch_id": {"type": "integer", "minimum": 0},
    "data_version": {"type": "integer", "minimum": 0},
}
# A DERIVED receipt (PDF / DOCX unit): the exact derived identity, never raw offsets.
_LOCATOR_PATTERN = r"^(pdf:page|docx:para)=(0|[1-9][0-9]*)$"
_DERIVED_RECEIPT_FIELDS = {
    "source_id": {"type": "string", "minLength": 1, "pattern": r"\S"},
    "file_sha256": _DIGEST,
    "extractor_spec_sha256": _DIGEST,
    "locator": {"type": "string", "pattern": _LOCATOR_PATTERN},
    "utf8_start": {"type": "integer", "minimum": 0},
    "utf8_end": {"type": "integer", "minimum": 1},
    "derived_span_sha256": _DIGEST,
    "epoch_id": {"type": "integer", "minimum": 0},
    "data_version": {"type": "integer", "minimum": 0},
}
_DERIVED_OPTIONAL = {"unit_id": {"type": "integer", "minimum": 0}, "kind": {"type": "string", "enum": ["derived"]}}
_DERIVED_ONLY_KEYS = frozenset(_DERIVED_RECEIPT_FIELDS) - {"source_id", "epoch_id", "data_version"}
# Optional snapshot binding of either variant, as `core_read_session` emits and validates it: absent (legacy
# receipt), or lineage + manifest together (never null, not both empty unless a generation is named).
_BINDING_FIELDS = {
    "snapshot_lineage_id": {"type": "string"},
    "loaded_manifest_sha256": {"type": "string", "anyOf": [{"maxLength": 0}, _DIGEST]},
    "generation_instance_id": {"type": "string", "minLength": 1},
}
_BINDING_RULE = [
    {"not": {"anyOf": [{"required": [k]} for k in _BINDING_FIELDS]}},
    {"required": ["snapshot_lineage_id", "loaded_manifest_sha256"], "anyOf": [
        {"properties": {"snapshot_lineage_id": {"minLength": 1}}},
        {"properties": {"loaded_manifest_sha256": {"minLength": 1}}},
        {"required": ["generation_instance_id"]},
    ]},
]
_IMPACT_PROPERTIES = {
    "opened": {
        "type": ["array", "null"], "maxItems": 16,
        # ONE closed object over the union of both variants' fields; `oneOf` picks the variant by its
        # required set and forbids the other variant's exclusive fields (no mixed receipts).
        "items": {
            "type": "object", "additionalProperties": False,
            "properties": {
                **_RECEIPT_FIELDS, "chunk_sha256s": {"type": "array", "minItems": 1, "items": _DIGEST},
                **_DERIVED_RECEIPT_FIELDS, **_DERIVED_OPTIONAL, **_BINDING_FIELDS,
            },
            "anyOf": _BINDING_RULE,
            "oneOf": [
                {"required": list(_RECEIPT_FIELDS),
                 "not": {"anyOf": [{"required": [k]} for k in sorted(_DERIVED_ONLY_KEYS | {"kind", "unit_id"})]}},
                {"required": list(_DERIVED_RECEIPT_FIELDS),
                 "not": {"anyOf": [{"required": [k]} for k in ("byte_end", "byte_start", "chunk_sha256s", "sha256")]}},
            ],
        },
    },
    "follow_id": {"type": ["string", "integer", "null"], "minLength": 1, "minimum": 0},
}
SCHEMA = {
    "type": "object",
    "properties": {
        **_IMPACT_PROPERTIES,
        "query": {"type": "string", "minLength": 1, "maxLength": MAX_QUERY_CHARS,
                  "description": "Question or follow-up lead to orient over the corpus."},
        # Matches call_orient exactly: `k: null` is the server default (a whole float like 1.0 is a JSON
        # Schema integer), `subqueries: null` / `[]` ask for no facets, items need a non-space char.
        "k": {"type": ["integer", "null"], "minimum": 1, "maximum": MAX_K, "description": "Number of pointers."},
        "subqueries": {
            "type": ["array", "null"], "minItems": 0, "maxItems": MAX_SUBQUERIES,
            "items": {"type": "string", "minLength": 1, "maxLength": MAX_SUBQUERY_CHARS, "pattern": r"\S"},
            "description": "Optional extra facets of the question; each gets a reserved evidence slot.",
        },
    },
    "required": ["query"],
}
SOURCE_ID_HINT = (
    "Resolve source_id relative to the indexed corpus root; preserve every directory component exactly as returned."
)
DESCRIPTION = (
    "Orient over the persistent latent snapshot of the corpus (no raw file reads): returns ranked "
    "hash-pinned pointers first (source_id, line/byte span, sha256, epoch_id, data_version), followed "
    f"by orientation and coverage notes. {SOURCE_ID_HINT} "
    "Open and verify cited spans yourself with bounded targeted "
    "reads (for short files known to be <= 250 lines, a single full-file read is fine; avoid full-file "
    "reads on longer files). When line_start/line_end are present, read source_id with a bounded "
    "file-read tool (offset=max(1, line_start-10) and limit=line_end-line_start+60) or bounded shell line "
    "slice (one read per pointer; extend once if a table, list, or clause continues); otherwise use the "
    "byte span with a byte-aware tool. "
    "A pointer with a locator (pdf:page=N / docx:para=N) names extracted document text, not raw bytes: "
    "pdf:page=N is zero-based (pdf:page=0 is the first page); add 1 when selecting it in a 1-based PDF viewer. "
    "read that page or paragraph with a PDF/DOCX-aware tool (utf8_start/utf8_end index its extracted UTF-8 text). "
    "Preserve pointer order and roles, call atlas_orient again with new terms from "
    "opened files, and reserve Grep for facets not covered by the returned pointers and notes."
    " additional_sources (when present) are lower-ranked, unverified candidate paths without spans: "
    "only check them with targeted Grep for uncovered facets — never full-Read them."
    " For multi-part questions pass each part in `subqueries`."
)
INSTRUCTIONS = (  # MCP initialize `instructions`: zero-config routing hint for clients
    "Call atlas_orient first, before broad Grep/Glob searches over the indexed corpus. It returns ranked "
    "pointers whose source_id is corpus-relative (resolve it against the indexed corpus root). Text pointers "
    "carry line/byte spans: open those spans directly with your own file-reading tools. Document pointers "
    "carry a derived locator (pdf:page=N / docx:para=N) over extracted text, not raw bytes: open that page "
    "or paragraph with a PDF/DOCX-aware tool."
)
LAZY_INSTRUCTIONS = (  # --lazy-anchors: facts only, no routing nudge
    "Optional local corpus map (`atlas_orient`): returns ranked corpus-relative pointers to open directly with your "
    "own file-reading tools. Text pointers carry line/byte spans; document pointers carry a derived locator "
    "(pdf:page=N / docx:para=N) over extracted text."
)
SUBQUERIES_HINT = " For multi-part questions pass each part in `subqueries`."  # stripped when not offered
# Same literal as atlas.engine.ABSENCE_CLAUSE (kept local: this module must stay importable stdlib-only).
ABSENCE_CLAUSE = (
    "NOT exhaustive: absence from this list never implies absence from the corpus; "
    "check unlisted sibling/newer files or verify absence with Grep/Glob."
)
BUSY_TEXT = "atlas_orient busy: inference queue timeout; retry shortly"
# Missing-dependency wire text: only allowlisted top-level module names ever reach the client
# (ImportError.name can be path-valued); hints follow pyproject.toml dependency groups.
_CORE_HINT = "install core dependencies with pip install -e ."
_SEMANTIC_HINT = "install semantic extras with pip install -e '.[semantic]'"
_ONNX_HINT = "install onnx extras with pip install -e '.[onnx]'"
_PDF_HINT = "install pdf extras with pip install -e '.[pdf]'"
# Groups mirror pyproject.toml (DOCX needs no extra: atlas/extract.py reads it with stdlib zipfile + xml.etree).
_DEPENDENCY_HINTS = {
    "numpy": _CORE_HINT, "scipy": _CORE_HINT,
    **dict.fromkeys(("torch", "transformers", "huggingface_hub", "safetensors"),
                    _SEMANTIC_HINT),
    **dict.fromkeys(("onnxruntime", "tokenizers"), _ONNX_HINT),
    **dict.fromkeys(("fitz", "pymupdf"), _PDF_HINT),
}
_UNKNOWN_DEPENDENCY_HINT = "check the server stderr for the missing package"


def _missing_dependency_text(exc: ImportError) -> str:
    """Client-safe error text: an allowlisted module name + group hint, else a generic stderr pointer."""
    name = exc.name if isinstance(exc.name, str) else ""
    top = name.split(".")[0]
    hint = _DEPENDENCY_HINTS.get(top)
    if hint is None:
        top, hint = "unknown module", _UNKNOWN_DEPENDENCY_HINT
    return f"atlas_orient failed: missing dependency ({top}); {hint}"
# Standard MCP tool annotations: the tool reads one pinned local snapshot and never writes.
TOOL_ANNOTATIONS = {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False}
MAX_CENSUS_SHOWN = 8
# Hard cap on one committed receipt row (newline included): enforced before every append AND on
# every replayed line, so a writer can never commit a row that restart/replay would reject.
_MAX_RECEIPT_LINE_BYTES = 1_048_576
_RECEIPT_SCAN_CHUNK = 65_536
# Integer `run_totals` counters: replay folds a row's cumulative `run_totals` by max (legacy rows)
# and ADDS its `carryover_totals` (calls whose own row never committed), so independent writers' lost
# calls all survive replay.
_MONOTONIC_RUN_TOTALS = ("calls", "reader_invocations", "partial_calls", "no_memory_calls",
                         "fallback_calls", "raw_source_reads", "latent_steps")
# Meaning of a schema-1 row's work counters: every attempt that returned within the call, discarded
# stale-generation attempts included. Rows lacking this marker (or carrying another value) have
# unverified or incompatible accounting semantics; replay refuses to fold them into this run, so
# resuming across the boundary must use a fresh run_id or receipt path.
_ACCOUNTING_SEMANTICS = "all_returned_attempts"


def _last_newline_end(stream: Any, start: int, end: int) -> int:
    """Offset just past the last `\\n` in `[start, end)` of `stream` (`start` when there is none),
    scanning backwards in bounded 64 KB chunks (never reads an unbounded suffix into memory)."""
    pos = end
    while pos > start:
        lo = max(start, pos - _RECEIPT_SCAN_CHUNK)
        stream.seek(lo)
        i = stream.read(pos - lo).rfind(b"\n")
        if i != -1:
            return lo + i + 1
        pos = lo
    return start


def _committed_lines(stream: Any, start: int, committed_end: int) -> Any:
    """Yield each `\\n`-terminated committed line in `[start, committed_end)` WITHOUT its newline,
    reading at most `_MAX_RECEIPT_LINE_BYTES + 1` bytes per line (ValueError on an oversized row)."""
    stream.seek(start)
    while stream.tell() < committed_end:
        raw = stream.readline(min(_MAX_RECEIPT_LINE_BYTES + 1, committed_end - stream.tell()))
        if len(raw) > _MAX_RECEIPT_LINE_BYTES or not raw.endswith(b"\n"):
            raise ValueError("receipt line exceeds maximum size")
        yield raw[:-1]


def _shown(source_id: Any) -> str:
    """Displayed source_id with control/format/line-separator characters escaped (text only).

    Ordinary non-ASCII (incl. NBSP and other spaces) is kept so the shown path stays openable."""
    return "".join(repr(c)[1:-1] if unicodedata.category(c) in ("Cc", "Cf", "Zl", "Zp") else c
                   for c in str(source_id))


class RpcError(Exception):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code, self.message = code, message


def _json_integer(value: Any) -> Any:
    return int(value) if isinstance(value, float) and value.is_integer() else value


def _encode_frame(reply: Any) -> str:
    """The one serialization of an outgoing JSON-RPC frame (ASCII, so its length is its UTF-8 byte count)."""
    return json.dumps(reply, allow_nan=False, ensure_ascii=True, separators=(",", ":"))


def _pack_lanes(n_direct: int, n_bridges: int, fits: Any) -> tuple[list[int], list[int]]:
    """Indices of the whole leads to serve from two ranked lanes, rank order kept: one of each lane first (the best
    pair that fits), then both in turn. `fits(direct, bridges)` measures a selection; what does not fit is skipped."""
    pairs = sorted(((i, j) for i in range(n_direct) for j in range(n_bridges)), key=lambda p: (sum(p), p))
    lanes: tuple[list[int], list[int]] = next((([i], [j]) for i, j in pairs if fits([i], [j])), ([], []))
    for rank in range(max(n_direct, n_bridges)):
        for lane, size in ((0, n_direct), (1, n_bridges)):
            if rank < size and rank not in lanes[lane]:
                trial = list(lanes)
                trial[lane] = sorted([*lanes[lane], rank])
                if fits(*trial):
                    lanes = (trial[0], trial[1])
    return lanes


def _supports_impact_orient(backend: Any) -> bool:
    return getattr(backend, "supports_impact_orient", False) is True


def _is_derived(p: dict[str, Any]) -> bool:
    return "locator" in p


def _custody_fields(p: dict[str, Any]) -> dict[str, Any]:
    """The receipt-grade custody fields of one serialized pointer: raw or derived, never mixed."""
    if _is_derived(p):
        return {k: p[k] for k in _DERIVED_RECEIPT_FIELDS}
    return {k: p[k] for k in _RECEIPT_FIELDS}


def _location(source: str, p: dict[str, Any], *, line_sep: str = ":L", line_mid: str = "-L") -> str:
    """Human location: `[pdf:page=N]` / `[docx:para=N]` + UTF-8 span for derived, lines or bytes for raw."""
    if _is_derived(p):
        return f"{source} [{p['locator']}] utf8=[{p['utf8_start']}:{p['utf8_end']}]"
    if "line_start" in p:
        return f"{source}{line_sep}{p['line_start']}{line_mid}{p['line_end']}"
    return f"{source}:bytes=[{p['byte_start']}:{p['byte_end']}]"


def _span_digest(p: dict[str, Any]) -> str:
    return p["derived_span_sha256"] if _is_derived(p) else p["sha256"]


def _impact_kwargs(opened: Any, follow_id: Any) -> dict[str, Any]:
    if opened is None and follow_id is None:
        return {}
    from .core_read_session import normalize_json_opened_receipts  # lazy: module top level stays stdlib-only

    invalid = RpcError(-32602, "Invalid opened receipts or follow_id")
    try:
        receipts = normalize_json_opened_receipts(
            opened, max_items=_IMPACT_PROPERTIES["opened"]["maxItems"], coerce_whole_floats=True,
        )
    except ValueError:
        raise invalid from None
    extra: dict[str, Any] = {"opened": receipts}
    if follow_id is not None:
        follow_id = _json_integer(follow_id)
        if isinstance(follow_id, str):
            if not follow_id.strip() or sum(
                follow_id in (r.get("sha256", r.get("derived_span_sha256")), r["source_id"]) for r in receipts
            ) != 1:
                raise invalid
        elif type(follow_id) is not int or not 0 <= follow_id < len(receipts):
            raise invalid
        extra["follow_id"] = follow_id
    return extra


class _NoEncoder:
    """Fail-closed encoder stub for the prompt-matched BM25-only startup mode."""

    is_no_encoder = True  # read-only encoderless reader (validate_encoder_for_snapshot); writes fail closed

    def encode_queries(self, *args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        raise RuntimeError("encoder called in --bm25-only mode")


class AtlasBackend:
    """The built-in Atlas path; adapters are selected at process startup."""

    kind = "tier0"
    supports_impact_orient = True

    def __init__(
        self, atlas: Any, *, sig_2hop: bool = False, hybrid_bm25: bool = False, folder_diversity: bool = False,
        evidence_set: bool = False, tail_sources: int = 0, dedup_revisions: bool = False,
        csr_tail: bool = False, lexical_only: bool = False, fusion_mode: str = "rrf",
        diversify_cad21: bool = True, lazy_anchors: bool = False, max_bridges: int | None = None,
    ) -> None:
        self.atlas = atlas
        self.diversify_cad21 = bool(diversify_cad21)
        self.lazy_anchors = bool(lazy_anchors)
        if self.lazy_anchors and (evidence_set or sig_2hop or tail_sources or dedup_revisions or csr_tail
                                  or lexical_only or fusion_mode != "rrf"):
            raise ValueError("lazy_anchors=True serves the plain route only (hybrid_bm25 / folder_diversity allowed)")
        if self.lazy_anchors and not hybrid_bm25:
            raise ValueError("lazy_anchors=True requires hybrid_bm25=True (one lane alone can never report agreement)")
        if max_bridges is not None and (type(max_bridges) is not int or max_bridges < 0):
            raise ValueError(f"max_bridges must be an integer >= 0 (got {max_bridges!r})")
        if max_bridges is not None and not self.lazy_anchors:
            raise ValueError("max_bridges requires lazy_anchors=True")
        self.max_bridges = max_bridges  # None: the engine default (k); 0: direct leads only, no row is built
        # sig_2hop alone has no facets (evidence_set + sig_2hop does); adapter factories keep the 4-kwarg contract
        self.supports_subqueries = bool(evidence_set or not sig_2hop) and not self.lazy_anchors
        self.evidence_set = evidence_set
        self.dedup_revisions = bool(dedup_revisions)
        self.csr_tail = bool(csr_tail)
        self.lexical_only = bool(lexical_only)
        self.fusion_mode = str(fusion_mode)
        if self.fusion_mode not in ("rrf", "tail_lift", "bounded_rrf"):
            raise ValueError(f"Unsupported fusion_mode={self.fusion_mode!r}")
        self.tail_sources = int(tail_sources)
        if self.tail_sources < 0:
            raise ValueError("tail_sources must be >= 0")
        self.sig_2hop = sig_2hop
        self.hybrid_bm25 = hybrid_bm25
        self.folder_diversity = folder_diversity
        from .engine import _TAIL_LIFT_NEEDS_BM25F, _validate_bounded_rrf_options  # lazy: proxy stays stdlib-only

        if self.fusion_mode == "bounded_rrf":
            if not self.evidence_set:
                raise ValueError("fusion_mode='bounded_rrf' requires evidence_set=True")
            _validate_bounded_rrf_options(
                lexical_only=self.lexical_only, hybrid_bm25=self.hybrid_bm25, dense_weight=None,
                sig_2hop=self.sig_2hop, dedup_revisions=self.dedup_revisions, tail_sources=self.tail_sources,
            )
            if self.csr_tail:
                raise ValueError("fusion_mode='bounded_rrf' is incompatible with csr_tail=True")
            self.diversify_cad21 = False
        if self.fusion_mode == "tail_lift" and not self.evidence_set:
            raise ValueError("fusion_mode='tail_lift' requires evidence_set=True")
        if self.fusion_mode == "tail_lift" and not self.lexical_only and not self.hybrid_bm25:
            raise ValueError(_TAIL_LIFT_NEEDS_BM25F)
        self.name = (
            "tier0_bounded_rrf" if self.fusion_mode == "bounded_rrf"
            else ("tier0_lexical" if self.lexical_only
                  else ("tier0_tail_lift" if (self.fusion_mode == "tail_lift" and self.evidence_set)
                        else ("tier0_signature" if sig_2hop
                              else "tier0_lazy_anchors" if self.lazy_anchors else "tier0_structural")))
        )

    def orient(
        self, query: str, *, k: int, hop2_quota: int, max_per_source: int, subqueries: list[str] | None = None,
        opened: list[dict[str, Any]] | None = None, follow_id: str | int | None = None,
        include_pointer_terms: bool = True,
    ) -> tuple[Any, Mapping[str, Any]]:
        extra: dict[str, Any] = {}
        if not include_pointer_terms:
            extra["include_pointer_terms"] = False  # the engine refuses it without an evidence set
        if opened is not None:
            extra["opened"] = opened
        if follow_id is not None:
            extra["follow_id"] = follow_id
        if subqueries:
            extra["subqueries"] = subqueries
        if self.fusion_mode == "bounded_rrf":
            result = self.atlas.orient(
                query, k=k, n_seeds=max(8, int(k)), sig_2hop=False, hop2_quota=0,
                max_per_source=max_per_source, hybrid_bm25=True, folder_diversity=self.folder_diversity,
                evidence_set=True, fusion_mode="bounded_rrf", diversify_cad21=False, **extra,
            )
            return result, {}
        if self.evidence_set:
            extra["evidence_set"] = True
        if self.tail_sources:
            extra["tail_sources"] = self.tail_sources
        if self.dedup_revisions:
            extra["dedup_revisions"] = True
        if self.csr_tail:
            extra["csr_tail"] = True
        if self.lexical_only:
            extra["lexical_only"] = True
        if self.fusion_mode != "rrf":
            extra["fusion_mode"] = self.fusion_mode
        if self.lazy_anchors:
            extra["lazy_anchors"] = True
            extra["dense_transport"] = True  # locked contract: dense-only seeds and zero-overlap bridge scores
            if self.max_bridges is not None:
                extra["max_bridges"] = self.max_bridges
        extra["diversify_cad21"] = self.diversify_cad21  # Cad21 set-cover fill (single-facet tail_lift only)
        # Seeds never fewer than the pointer budget, so graph-free (steps=0) frontiers can fill k sources.
        result = self.atlas.orient(
            query, k=k, n_seeds=max(8, int(k)), sig_2hop=self.sig_2hop, hop2_quota=hop2_quota,
            max_per_source=max_per_source, hybrid_bm25=self.hybrid_bm25, folder_diversity=self.folder_diversity,
            **extra,
        )
        return result, {}


_TIER1_RECEIPT_FIELDS = {
    "actual_backend", "source_manifest_id", "pin_identity", "admitted_items", "used_items",
    "reader_invocations", "status", "fallback", "raw_source_reads", "latent_steps", "memory_budget",
}
# Numeric adapter work a call accumulates over EVERY attempt (discarded stale attempts included).
_TIER1_WORK_COUNTERS = ("reader_invocations", "raw_source_reads", "latent_steps")


def _validate_tier1_backend(backend: Any) -> None:
    if getattr(backend, "kind", None) != "tier1":
        raise ValueError("backend factory must return an object with kind='tier1'")
    if not isinstance(getattr(backend, "name", None), str) or not backend.name.strip():
        raise ValueError("adapter backend must expose a non-empty name")
    if not callable(getattr(backend, "orient", None)):
        raise ValueError("adapter backend must expose orient(query, *, k, hop2_quota, max_per_source)")


def _load_backend_factory(spec: str) -> Any:
    module_name, separator, attribute = spec.partition(":")
    if not separator or not module_name or not attribute:
        raise ValueError("backend factory must use module:callable syntax")
    factory = getattr(importlib.import_module(module_name), attribute, None)
    if not callable(factory):
        raise ValueError(f"backend factory {spec!r} is not callable")
    return factory


def folder_counts(source_ids: Any, top: int = TOP_FOLDERS) -> dict[str, int]:
    """Top-level folder -> file count, derived purely from persisted source_id strings."""
    c = Counter(s.split("/", 1)[0] if "/" in s else "." for s in source_ids)
    return dict(sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[:top])


def _lean_result_fields(res: Any) -> dict[str, Any]:
    """The `to_dict()` keys the lean wire reads, taken straight from the result's attributes (same
    values, so the lean wire and its receipt stay byte-identical to the full serialization)."""
    funnel = res.funnel
    return {
        "pointers": [p.to_dict() for p in res.pointers],
        "partial": res.partial,
        "epoch_id": res.epoch_id,
        "data_version": res.data_version,
        "funnel": {"route_ms": getattr(funnel, "route_ms", None),
                   "n_active_units": getattr(funnel, "n_active_units", 0)},
        "pointer_dup_counts": [int(c) for c in getattr(res, "pointer_dup_counts", ()) or ()],
        "sibling_sources": [list(s) for s in getattr(res, "sibling_sources", ()) or ()],
        "unlisted_siblings": list(getattr(res, "unlisted_siblings", ()) or ()),
        "warnings": list(getattr(res, "warnings", ()) or ()),
    }


def _head_payload(atlas: Any) -> Any:
    """The currently published pin state, or None for a backend atlas without a publication head."""
    head = getattr(atlas, "head", None)
    return getattr(head(), "payload", None) if callable(head) else None


def _accepted_identity(res: Any, *states: Any) -> dict[str, str]:
    """Receipt binding of the pin `res` was accepted on (`CoreReadSession` semantics), or {}.

    Manifest and generation are the result's own accepted-pin values; only the lineage comes from a
    captured pin state, and only from one that provably IS that pin. A newer head never matches."""
    manifest = str(getattr(res, "loaded_manifest_sha256", "") or "")
    generation = "" if manifest else str(getattr(res, "generation_instance_id", "") or "")
    if not manifest and not generation:
        return {}  # no accepted pin (fenced / churned read)
    for state in states:
        if state is None or (state.epoch_id, state.data_version) != (res.epoch_id, res.data_version):
            continue
        if (state.loaded_manifest_sha256 == manifest if manifest
                else state.generation_instance_id == generation):
            identity = {"snapshot_lineage_id": str(state.snapshot_lineage_id), "loaded_manifest_sha256": manifest}
            if generation:
                identity["generation_instance_id"] = generation
            return identity
    return {}


def _is_unbound(res: Any, identity: Mapping[str, str], *states: Any) -> bool:
    """True when a non-empty answer matched none of the captured publication heads (publications landed on
    both sides of its read): its receipts would carry no generation binding, so it must not be served.
    A fenced read (no pin, no pointers), an empty snapshot and a backend atlas without heads are not."""
    if identity or all(state is None for state in states):
        return False
    pinned = getattr(res, "loaded_manifest_sha256", "") or getattr(res, "generation_instance_id", "")
    n_units = int(getattr(getattr(res, "funnel", None), "n_active_units", 0) or 0)
    return bool(getattr(res, "pointers", ())) or bool(pinned and n_units > 0)


def _route_ms(funnel: Any) -> float | None:
    """Backend-reported route_ms when a finite non-negative number, else None."""
    v = funnel.get("route_ms") if isinstance(funnel, Mapping) else None
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        try:
            fv = float(v)
        except OverflowError:
            return None
        if math.isfinite(fv) and fv >= 0.0:
            return fv
    return None


class OrientServer:
    def __init__(
        self,
        atlas: Any,
        default_k: int = 12,
        sig_2hop: bool = False,
        *,
        max_per_source: int = 1,
        backend: Any | None = None,
        receipt_path: str | Path | None = None,
        run_id: str | None = None,
        hybrid_bm25: bool = False,
        folder_diversity: bool = False,
        evidence_set: bool = False,
        tail_sources: int = 0,
        orient_wait_s: float = 15.0,
        dedup_revisions: bool = False,
        compact: bool = False,
        csr_tail: bool = False,
        lexical_only: bool = False,
        fusion_mode: str = "rrf",
        lean_mcp: bool = False,
        output_style: str = "compact_facts",
        index_dir: str | Path | None = None,
        include_structured_content: bool | None = None,
        diversify_cad21: bool = True,
        lazy_anchors: bool = False,
        max_bridges: int | None = None,
    ) -> None:
        if fusion_mode == "bounded_rrf":
            if dedup_revisions:
                raise ValueError("fusion_mode='bounded_rrf' is incompatible with dedup_revisions=True")
            if tail_sources > 0:
                raise ValueError("fusion_mode='bounded_rrf' is incompatible with tail_sources > 0")
        self.atlas, self.default_k, self.sig_2hop = atlas, default_k, sig_2hop
        self.max_per_source = int(max_per_source)  # soft per-source pointer cap (0 = uncapped)
        self.compact = bool(compact)
        self.lean_mcp = bool(lean_mcp)
        # Lean-MCP text is the lossless JSON payload, so structuredContent is an opt-in copy.
        # Legacy text omits custody fields, so legacy mode always carries structuredContent.
        if not self.lean_mcp:
            if include_structured_content is False:
                raise ValueError(
                    "text-only mode requires lean_mcp=True (legacy text omits lossless custody fields)"
                )
            self.include_structured_content = True
        else:
            self.include_structured_content = bool(include_structured_content)
        self.output_style = str(output_style)
        if self.output_style not in ("compact_facts", "free_form", "pointers_only"):
            raise ValueError(f"Unsupported output_style={self.output_style!r}")
        self._receipt_lock = threading.Lock()
        # Serializes backend inference only (warm daemon: one CPU orient at a time); never held
        # across receipt writing or socket I/O. Waiters give up after orient_wait_s.
        self._orient_lock = threading.Lock()
        self.orient_wait_s = max(0.0, float(orient_wait_s))
        self.diversify_cad21 = bool(diversify_cad21)
        self.backend = backend if backend is not None else AtlasBackend(
            atlas, sig_2hop=sig_2hop, hybrid_bm25=hybrid_bm25, folder_diversity=folder_diversity,
            evidence_set=evidence_set, tail_sources=tail_sources, dedup_revisions=dedup_revisions,
            csr_tail=csr_tail, lexical_only=lexical_only, fusion_mode=fusion_mode,
            diversify_cad21=self.diversify_cad21, lazy_anchors=lazy_anchors, max_bridges=max_bridges,
        )
        self.lazy_anchors = getattr(self.backend, "lazy_anchors", False) is True
        if lazy_anchors and not self.lazy_anchors:
            raise ValueError("lazy_anchors=True needs the built-in Tier-0 backend")
        if self.lazy_anchors and not self.lean_mcp:
            raise ValueError("lazy_anchors=True requires lean_mcp=True (its wire is the bounded lean JSON payload)")
        if self.lazy_anchors and self.include_structured_content:
            raise ValueError("lazy_anchors=True is text-only: a structuredContent copy would halve its bounded frame")
        if backend is not None and max_bridges is not None:
            raise ValueError("max_bridges configures the built-in Tier-0 backend: set it on the supplied backend")
        self.receipt_path = Path(receipt_path) if receipt_path is not None else None
        self.run_id = run_id or (str(uuid.uuid4()) if self.receipt_path is not None else None)
        if getattr(self.backend, "kind", None) == "tier1":
            _validate_tier1_backend(self.backend)
            if self.receipt_path is None or not self.run_id:
                raise ValueError("adapter mode requires an out-of-prompt receipt path and run_id")
        self._call_index = 0
        self._run_totals = {
            "calls": 0, "admitted_item_ids": set(), "used_item_ids": set(), "reader_invocations": 0,
            "partial_calls": 0, "no_memory_calls": 0, "fallback_calls": 0,
            "raw_source_reads": 0, "latent_steps": 0,
        }
        # Offset of an unverified receipt tail; while set, every append is blocked until repaired.
        self._receipt_tainted_offset: int | None = None
        # `(offset, exact row bytes, call_index, settles)` of the row left unverified at the tainted
        # offset, already counted into `_run_totals`: if repair finds it committed, it is adopted, not
        # re-folded, and `settles` (its own deltas + the carryover baked into it) leaves `_unpersisted_totals`.
        self._tainted_counted_row: tuple[int, bytes, int, dict[str, int]] | None = None
        # This server's counted calls whose rows never committed; carried on its next committed normal row.
        self._unpersisted_totals = dict.fromkeys(_MONOTONIC_RUN_TOTALS, 0)
        # End of the committed rows already folded into _call_index/_run_totals (any writer's).
        self._receipt_synced_offset = 0
        self._receipt_synced_lines = 0
        self._restore_run_receipts()
        snap = atlas.snapshot
        # Warm disk linearization: an Atlas loaded from disk follows that directory's committed
        # generations; in-memory atlases (no index dir) never touch the disk.
        loaded = index_dir if index_dir is not None else getattr(snap, "_loaded_dir", None)
        self._index_dir = Path(loaded).resolve() if loaded is not None else None
        self._adopted_disk_token = self._memory_disk_token()

    def _restore_run_receipts(self) -> None:
        """Resume this question's aggregate after a server restart (under the cross-process
        receipt lock, so startup never truncates a live writer's in-flight row)."""
        if self.receipt_path is None or not self.receipt_path.exists() or not self.run_id:
            return
        with self._receipt_lock, self._receipt_file_lock():
            self._sync_receipts_locked(startup=True)

    @contextlib.contextmanager
    def _receipt_file_lock(self, timeout_s: float = 30.0) -> Any:
        """Exclusive OS lock on `<receipt_path>.lock`, shared by every OrientServer instance and
        process writing this log (released by the kernel if the holder dies)."""
        from .snapshot import _os_unlock, _try_os_lock

        lock_path = self.receipt_path.with_name(self.receipt_path.name + ".lock")
        fd = os.open(str(lock_path), os.O_RDWR | os.O_CREAT, 0o644)
        try:
            deadline = None  # clock read only under contention
            while not _try_os_lock(fd):
                deadline = deadline if deadline is not None else time.monotonic() + max(float(timeout_s), 0.0)
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"receipt log lock busy: {lock_path}")
                time.sleep(0.005)
            try:
                yield
            finally:
                _os_unlock(fd)
        finally:
            os.close(fd)

    def _sync_receipts_locked(self, *, startup: bool) -> None:
        """Fold committed rows appended since `_receipt_synced_offset` (by this or any other
        writer) into `_call_index` / `_run_totals`; caller holds the cross-process receipt lock.

        `\\n` commits a receipt row. Bytes after the final newline (a torn partial row, or a
        parseable JSON object that never got its newline) were never committed; with the lock
        held no writer is mid-append, so they are truncated away and the next append can never
        join two records. A malformed or blank committed row rejects the log (ValueError)."""
        start = self._receipt_synced_offset
        try:
            with open(self.receipt_path, "rb") as stream:
                size = os.fstat(stream.fileno()).st_size
                if size < start:
                    raise ValueError(f"receipt log {self.receipt_path} shrank below its committed rows")
                committed_end = _last_newline_end(stream, start, size)
        except FileNotFoundError:
            if start:
                raise ValueError(f"receipt log {self.receipt_path} disappeared") from None
            return
        if committed_end < size:
            try:
                self._truncate_receipt(committed_end)
            except OSError as exc:
                if startup:
                    raise ValueError(f"cannot truncate uncommitted receipt tail at {self.receipt_path}") from exc
                raise OSError("receipt log has an unrepaired torn tail; append blocked") from exc
        # Transactional replay: fold into staged copies; publish all four fields only after
        # every committed line through `committed_end` validates.
        call_index, totals, lines = self._call_index, self._run_totals, self._receipt_synced_lines
        if committed_end > start:
            with open(self.receipt_path, "rb") as stream:
                for line in _committed_lines(stream, start, committed_end):
                    lines += 1
                    call_index, totals = self._fold_receipt_line(line, lines, call_index, totals)
        self._call_index, self._run_totals = call_index, totals
        self._receipt_synced_lines, self._receipt_synced_offset = lines, committed_end

    def _fold_receipt_line(
        self, line: bytes, line_no: int, call_index: int, totals: dict[str, Any],
    ) -> tuple[int, dict[str, Any]]:
        """Staged `(call_index, totals)` after one committed line (never reads or mutates `self`'s
        aggregate, so a multi-row replay batch builds on its own earlier rows)."""
        if not line.strip():
            raise ValueError(f"blank committed receipt line at {self.receipt_path}:{line_no}")
        try:
            record = json.loads(line)
        except ValueError as exc:  # JSONDecodeError and UnicodeDecodeError
            raise ValueError(f"invalid receipt JSON at {self.receipt_path}:{line_no}") from exc
        if not isinstance(record, dict) or record.get("run_id") != self.run_id:
            return call_index, totals
        if record.get("schema_version") != 1:
            raise ValueError(f"unsupported receipt schema for run {self.run_id!r} at line {line_no}")
        if record.get("accounting_semantics") != _ACCOUNTING_SEMANTICS:
            raise ValueError(
                f"incompatible receipt accounting_semantics for run {self.run_id!r} at line {line_no}; "
                "resume with a fresh run_id or receipt path"
            )
        index = record.get("call_index")
        if isinstance(index, bool) or not isinstance(index, int) or index < 1:
            raise ValueError(f"invalid call_index for run {self.run_id!r} at line {line_no}")
        admitted = record.get("admitted_items", [])
        used = record.get("used_items", [])
        if (
            not isinstance(admitted, list) or not isinstance(used, list)
            or any(not isinstance(item, (str, int)) or isinstance(item, bool) for item in admitted + used)
        ):
            raise ValueError(f"invalid item lists for run {self.run_id!r} at line {line_no}")
        for key in ("reader_invocations", "raw_source_reads", "latent_steps"):
            value = record.get(key, 0)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"invalid {key} for run {self.run_id!r} at line {line_no}")
        nxt = self._next_run_totals(
            totals, admitted, used, reader_invocations=record.get("reader_invocations", 0),
            partial=record.get("partial", False), no_memory=record.get("memory_status") == "no_memory",
            fallback=record.get("fallback", False), raw_source_reads=record.get("raw_source_reads", 0),
            latent_steps=record.get("latent_steps", 0),
        )
        # `carryover_totals`: this writer's earlier calls whose own rows never committed (a failed append
        # still counts). Added, so independent writers' lost calls never collapse into one another.
        if "carryover_totals" in record:
            carry = record["carryover_totals"]
            if not isinstance(carry, Mapping) or any(key not in _MONOTONIC_RUN_TOTALS for key in carry):
                raise ValueError(f"invalid carryover_totals for run {self.run_id!r} at line {line_no}")
            for key, value in carry.items():
                if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                    raise ValueError(f"invalid carryover_totals.{key} for run {self.run_id!r} at line {line_no}")
                nxt[key] += value
        # A writer's cumulative `run_totals` (legacy rows without carryover included) is folded by max.
        rt = record.get("run_totals")
        if "run_totals" in record and not isinstance(rt, Mapping):
            raise ValueError(f"invalid run_totals for run {self.run_id!r} at line {line_no}")
        for key in _MONOTONIC_RUN_TOTALS if rt is not None else ():
            if key not in rt:
                continue
            value = rt[key]
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"invalid run_totals.{key} for run {self.run_id!r} at line {line_no}")
            nxt[key] = max(nxt[key], value)
        return max(call_index, index), nxt

    @staticmethod
    def _next_run_totals(t: Mapping[str, Any], admitted: Any, used: Any, *, reader_invocations: int = 0,
                         partial: Any = False, no_memory: bool = False, fallback: Any = False,
                         raw_source_reads: int = 0, latent_steps: int = 0) -> dict[str, Any]:
        """Aggregate `t` after one more call (never mutates `t`)."""
        return {
            "calls": t["calls"] + 1,
            "admitted_item_ids": t["admitted_item_ids"] | set(admitted),
            "used_item_ids": t["used_item_ids"] | set(used),
            "reader_invocations": t["reader_invocations"] + int(reader_invocations),
            "partial_calls": t["partial_calls"] + int(bool(partial)),
            "no_memory_calls": t["no_memory_calls"] + int(bool(no_memory)),
            "fallback_calls": t["fallback_calls"] + int(bool(fallback)),
            "raw_source_reads": t["raw_source_reads"] + int(raw_source_reads),
            "latent_steps": t["latent_steps"] + int(latent_steps),
        }

    # Receipt file seams (small so tests can inject partial writes and rollback/stat failures).
    def _receipt_size(self) -> int:
        try:
            return os.stat(self.receipt_path).st_size
        except FileNotFoundError:
            return 0

    def _truncate_receipt(self, offset: int) -> None:
        with open(self.receipt_path, "r+b") as stream:
            stream.truncate(offset)
            stream.flush()
            os.fsync(stream.fileno())

    def _open_receipt_append(self) -> Any:
        return open(self.receipt_path, "ab", buffering=0)  # unbuffered: write() reports real bytes

    def _repair_tainted_receipt_locked(self) -> bool:
        """Remove this server's remembered unverified tail (caller holds both receipt locks);
        True once clean. Only a newline-free tail is ours alone to truncate: committed rows past
        the offset (this row's verified bytes, or another writer's rows appended after it
        repaired the tail) are never erased; the following sync adopts them. If the unverified
        row this server already counted is there byte-for-byte, it is adopted as synced (never
        folded a second time) and only rows after it are left for the sync."""
        offset = self._receipt_tainted_offset
        if offset is None:
            return True
        try:
            row = self._tainted_counted_row
            if row is not None and row[0] == offset == self._receipt_synced_offset:
                _, encoded, index, settles = row
                try:
                    with open(self.receipt_path, "rb") as stream:
                        stream.seek(offset)
                        head = stream.read(len(encoded))
                except FileNotFoundError:
                    head = b""
                if head == encoded:  # `encoded` ends in `\n`: the counted row did commit
                    for key, value in settles.items():  # its deltas + baked carryover are now persisted
                        self._unpersisted_totals[key] -= value
                    self._receipt_synced_offset = offset + len(encoded)
                    self._receipt_synced_lines += 1
                    self._call_index = max(self._call_index, index)
                    self._receipt_tainted_offset = self._tainted_counted_row = None
                    return True
            size = self._receipt_size()
            if size > offset:
                with open(self.receipt_path, "rb") as stream:
                    committed_end = _last_newline_end(stream, offset, size)
                    for _line in _committed_lines(stream, offset, committed_end):
                        pass  # bounded verification: an oversized committed row fails closed (ValueError)
                if committed_end == offset:  # newline-free tail: ours alone to truncate
                    self._truncate_receipt(offset)
                    if self._receipt_size() != offset:
                        return False
        except OSError:
            return False
        # Torn (truncated) or not ours: the counted row never committed, so it stays counted once.
        self._receipt_tainted_offset = self._tainted_counted_row = None
        return True

    @contextlib.contextmanager
    def _receipt_append_txn(self) -> Any:
        """Cross-process append section (caller holds `_receipt_lock`): under the receipt file
        lock, repair this server's tainted tail, then fold every row any writer committed since
        the last sync BEFORE the caller allocates `call_index` and captures the append offset."""
        self.receipt_path.parent.mkdir(parents=True, exist_ok=True)
        with self._receipt_file_lock():
            if not self._repair_tainted_receipt_locked():
                raise OSError("receipt log has an unrepaired torn tail; append blocked")
            self._sync_receipts_locked(startup=False)
            yield

    def _append_receipt_row_locked(self, record: Mapping[str, Any],
                                   settles: Mapping[str, int] | None = None) -> None:
        """Append exactly one `\\n`-terminated JSONL row (caller is inside `_receipt_append_txn`).

        Returns only when the row is committed; raises OSError otherwise. A short write is a
        failure (a row missing its delimiter is never counted). A failed append is rolled back
        to the previous size; if rollback fails, an exact byte readback of this row counts as
        committed. Anything left unverified taints the log, and every later append is blocked
        until `_repair_tainted_receipt_locked()` succeeds. `settles` is what adopting this row later
        clears from `_unpersisted_totals`."""
        encoded = (json.dumps(record, ensure_ascii=True, allow_nan=False, separators=(",", ":")) + "\n").encode("utf-8")
        if len(encoded) > _MAX_RECEIPT_LINE_BYTES:  # same bound (newline included) replay enforces
            raise ValueError(f"receipt row exceeds {_MAX_RECEIPT_LINE_BYTES} bytes")
        prev_size = self._receipt_size()
        if prev_size != self._receipt_synced_offset:
            raise OSError("receipt log changed outside the receipt lock; append blocked")
        total = 0
        try:
            with self._open_receipt_append() as stream:
                view = memoryview(encoded)
                while total < len(encoded):
                    n = stream.write(view[total:])
                    if n is None or n <= 0:
                        raise OSError("short write")
                    total += n
                stream.flush()
        except OSError:
            committed, rolled_back = self._reconcile_failed_append_locked(prev_size, encoded)
            if not committed:
                # Only a fully written, never rolled-back row can be on disk unverified. A torn or
                # truncated one never committed, and another writer may commit byte-identical bytes there
                # (stale-abort rows carry no query digest): folded as THEIR call, never adopted as ours.
                if total == len(encoded) and not rolled_back and self._receipt_tainted_offset == prev_size:
                    self._tainted_counted_row = (prev_size, encoded, int(record.get("call_index", 0)), dict(settles or {}))
                raise
        self._receipt_synced_offset = prev_size + len(encoded)
        self._receipt_synced_lines += 1

    def _reconcile_failed_append_locked(self, prev_size: int, encoded: bytes) -> tuple[bool, bool]:
        """After a failed append: `(committed, rolled_back)`; `committed` iff exactly `encoded` is
        verifiably committed at `prev_size`, `rolled_back` iff the truncate to `prev_size` succeeded."""
        rolled_back = False
        with contextlib.suppress(OSError):
            self._truncate_receipt(prev_size)
            rolled_back = True
        try:
            size = self._receipt_size()
            if rolled_back and size == prev_size:  # verified rollback: nothing of this row remains
                self._receipt_tainted_offset = None
                return False, True
            if not rolled_back and size == prev_size + len(encoded):
                with open(self.receipt_path, "rb") as stream:
                    stream.seek(prev_size)
                    if stream.read() == encoded:
                        self._receipt_tainted_offset = None
                        return True, False
        except OSError:
            pass
        self._receipt_tainted_offset = prev_size
        return False, rolled_back

    def _tier1_receipt(self, value: Any) -> dict[str, Any]:
        if not isinstance(value, Mapping):
            raise ValueError("adapter backend did not return a receipt mapping")
        missing = sorted(_TIER1_RECEIPT_FIELDS - set(value))
        if missing:
            raise ValueError(f"adapter receipt is missing fields: {', '.join(missing)}")
        receipt = {key: value[key] for key in _TIER1_RECEIPT_FIELDS}
        for key in ("actual_backend", "source_manifest_id", "pin_identity", "status"):
            if not isinstance(receipt[key], str) or not receipt[key].strip():
                raise ValueError(f"adapter receipt {key} must be a non-empty string")
        for key in ("admitted_items", "used_items"):
            if not isinstance(receipt[key], (list, tuple)) or any(
                not isinstance(item, (str, int)) or isinstance(item, bool) for item in receipt[key]
            ):
                raise ValueError(f"adapter receipt {key} must be a list of string/integer item IDs")
            receipt[key] = list(receipt[key])
        if not set(receipt["used_items"]).issubset(set(receipt["admitted_items"])):
            raise ValueError("adapter receipt used_items must be a subset of admitted_items")
        for key in ("reader_invocations", "raw_source_reads", "latent_steps"):
            if isinstance(receipt[key], bool) or not isinstance(receipt[key], int) or receipt[key] < 0:
                raise ValueError(f"adapter receipt {key} must be a non-negative integer")
        if not isinstance(receipt["fallback"], bool):
            raise ValueError("adapter receipt fallback must be a boolean")
        try:
            if receipt["memory_budget"] is None:
                raise ValueError("missing budget")
            json.dumps(receipt["memory_budget"], allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError("adapter receipt memory_budget must be JSON serializable and finite") from exc
        return receipt

    def _write_receipt(self, query: str, result: Any, *, memory_status: str, partial: bool,
                       tier1_receipt: Mapping[str, Any] | None, native_success: bool,
                       backend_wall_ms: float, route_ms: float | None,
                       backend_invocations: int = 1, total_backend_ms: float | None = None) -> None:
        with self._receipt_lock:
            self._write_receipt_locked(query, result, memory_status=memory_status, partial=partial,
                                       tier1_receipt=tier1_receipt, native_success=native_success,
                                       backend_wall_ms=backend_wall_ms, route_ms=route_ms,
                                       backend_invocations=backend_invocations, total_backend_ms=total_backend_ms)

    def _write_receipt_locked(self, query: str, result: Any, *, memory_status: str, partial: bool,
                              tier1_receipt: Mapping[str, Any] | None, native_success: bool,
                              backend_wall_ms: float, route_ms: float | None,
                              backend_invocations: int = 1, total_backend_ms: float | None = None) -> None:
        """`backend_wall_ms` is the accepted attempt's backend execution time; `backend_invocations`
        and `total_backend_ms` cover every attempt of this call (a stale-generation retry included,
        `_orient_lock` queue wait excluded). Raises unless the row is committed; the call (raw-source
        reads included) is counted in `_run_totals` either way."""
        if self.receipt_path is None:
            self._call_index += 1
            return
        t1 = tier1_receipt
        admitted = list(t1["admitted_items"]) if t1 else []
        used = list(t1["used_items"]) if t1 else []

        def count(t: Mapping[str, Any]) -> dict[str, Any]:
            return self._next_run_totals(
                t, admitted, used,
                reader_invocations=int(t1["reader_invocations"]) if t1 else 0,
                partial=partial, no_memory=memory_status == "no_memory",
                fallback=bool(t1 and t1["fallback"]),
                raw_source_reads=int(t1["raw_source_reads"]) if t1 else 0,
                latent_steps=int(t1["latent_steps"]) if t1 else 0,
            )

        def build(next_index: int, totals: Mapping[str, Any]) -> dict[str, Any]:
            return {
                "schema_version": 1,
                "accounting_semantics": _ACCOUNTING_SEMANTICS,
                "run_id": self.run_id,
                "call_index": next_index,
                "query_sha256": hashlib.sha256(query.encode("utf-8", "replace")).hexdigest(),
                "requested_backend": getattr(self.backend, "name", "tier0"),
                "actual_backend": t1["actual_backend"] if t1 else getattr(self.backend, "name", "tier0"),
                "source_manifest_id": t1.get("source_manifest_id") if t1 else None,
                "pin_identity": t1.get("pin_identity") if t1 else
                    f"epoch:{result.epoch_id}:data:{result.data_version}",
                # Manifest the ACCEPTED pin was loaded from (None = never loaded): an A->B->A swap is
                # visible per call even when (epoch, data_version) repeat.
                "loaded_manifest_sha256": getattr(result, "loaded_manifest_sha256", None) or None,
                "admitted_items": admitted,
                "used_items": used,
                "reader_invocations": t1["reader_invocations"] if t1 else 0,
                "memory_status": memory_status,
                "native_memory_success": native_success,
                "partial": partial,
                "fallback": t1["fallback"] if t1 else False,
                "raw_source_reads": t1["raw_source_reads"] if t1 else 0,
                "latent_steps": t1["latent_steps"] if t1 else 0,
                "memory_budget": t1["memory_budget"] if t1 else None,
                "backend_wall_ms": round(backend_wall_ms, 3),
                "backend_invocations": int(backend_invocations),
                "total_backend_ms": round(backend_wall_ms if total_backend_ms is None else total_backend_ms, 3),
                "route_ms": None if route_ms is None else round(route_ms, 3),
                "run_totals": {
                    "calls": totals["calls"],
                    "unique_admitted_items": len(totals["admitted_item_ids"]),
                    "unique_used_items": len(totals["used_item_ids"]),
                    **{key: totals[key] for key in _MONOTONIC_RUN_TOTALS if key != "calls"},
                },
            }

        self._append_counted_row_locked(count, build, carries=True)

    def _append_counted_row_locked(self, count: Any, build: Any, *, carries: bool = False) -> None:
        """Commit one call's receipt row and count the call in `_run_totals` EXACTLY once, whether or
        not the row commits (caller holds `_receipt_lock`; raises OSError/ValueError unless committed).

        `count(totals) -> totals` runs after the txn's cross-process sync (other writers' rows fold
        underneath it, never on top of an early increment), or on the in-memory aggregate if the txn
        fails before its body. `build(call_index, totals) -> record`. `call_index` advances only with
        a committed row (committed indices stay gap-free); a row left unverified on disk is remembered
        in `_tainted_counted_row`, so a later repair adopts it instead of folding it again.

        A call whose row does not commit adds its deltas to `_unpersisted_totals`; with `carries`
        (normal call rows only; stale-abort rows keep their exact schema) a non-zero
        `_unpersisted_totals` rides on this row as `carryover_totals` and clears once it commits."""
        delta: dict[str, int] = {}

        def count_call() -> None:
            base = self._run_totals
            self._run_totals = count(base)
            delta.update({key: self._run_totals[key] - base[key] for key in _MONOTONIC_RUN_TOTALS})

        committed = False
        try:
            with self._receipt_append_txn():
                next_index = self._call_index + 1  # allocated only after the cross-process sync
                count_call()
                record = build(next_index, self._run_totals)
                carried = {k: v for k, v in self._unpersisted_totals.items() if v} if carries else {}
                if carried:
                    record["carryover_totals"] = carried
                settles = {key: delta[key] + carried.get(key, 0) for key in _MONOTONIC_RUN_TOTALS}
                self._append_receipt_row_locked(record, settles)
                committed = True
                self._call_index = next_index
                for key, value in carried.items():
                    self._unpersisted_totals[key] -= value
        except (OSError, ValueError):
            if committed:
                raise
            if not delta:  # lock/mkdir/repair/sync failed before the body: still count the call
                count_call()
            for key, value in delta.items():
                self._unpersisted_totals[key] += value
            raise

    def _write_stale_abort_receipt(self, *, backend_invocations: int, abort_reason: str,
                                   adopted_before_abort: bool, backend_wall_ms: float,
                                   raw_source_reads: int = 0, reader_invocations: int = 0,
                                   latent_steps: int = 0) -> None:
        """Terminal out-of-prompt record of a discarded stale-generation call; never raises.

        Restart-compatible schema-v1 row with no manifest token, discarded path/source/unit ID,
        backend exception text, query text, or query digest. The numeric work of every discarded
        attempt (raw-source reads, reader invocations, latent steps) is recorded and counted in
        `_run_totals` even when the row cannot be committed; no pointer identity is retained."""
        work = {"raw_source_reads": raw_source_reads, "reader_invocations": reader_invocations,
                "latent_steps": latent_steps}
        if backend_invocations not in (0, 1, 2) or abort_reason not in (
            "refresh_failed", "manifest_unreadable", "generation_changed", "unpersisted_pin",
            "pin_manifest_mismatch",
        ) or any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in work.values()):
            raise AssertionError("invalid stale-abort receipt fields")
        with self._receipt_lock:
            if self.receipt_path is None:
                self._call_index += 1
                return

            def build(next_index: int, _totals: Mapping[str, Any]) -> dict[str, Any]:
                name = getattr(self.backend, "name", "tier0")
                return {
                    "schema_version": 1,
                    "accounting_semantics": _ACCOUNTING_SEMANTICS,
                    "run_id": self.run_id,
                    "call_index": next_index,
                    "event": "stale_aborted",
                    "requested_backend": name,
                    "actual_backend": name,
                    "source_manifest_id": None,
                    "pin_identity": None,
                    "admitted_items": [],
                    "used_items": [],
                    "reader_invocations": int(reader_invocations),
                    "memory_status": "raw_source_read_violation" if raw_source_reads else "stale_aborted",
                    "native_memory_success": False,
                    "partial": True,
                    "fallback": False,
                    "raw_source_reads": int(raw_source_reads),
                    "latent_steps": int(latent_steps),
                    "memory_budget": None,
                    "backend_invocations": int(backend_invocations),
                    "abort_reason": abort_reason,
                    "adopted_before_abort": bool(adopted_before_abort),
                    "backend_wall_ms": round(float(backend_wall_ms), 3),
                }

            try:
                self._append_counted_row_locked(
                    lambda t: self._next_run_totals(t, (), (), partial=True, **work),
                    build,
                )
            except (OSError, ValueError):
                return  # fail closed: the stale response still releases nothing

    def _public_backend_name(self) -> str:
        """In-prompt backend name (`serverInfo.backend` and structured results): arm-neutral for every
        built-in Tier-0 configuration; the detailed name (`tier0_tail_lift`, `tier0_lexical`, ...) stays
        in the out-of-prompt receipt log and the daemon ready line."""
        return "tier0" if getattr(self.backend, "kind", None) == "tier0" else getattr(self.backend, "name", "tier0")

    def _memory_disk_token(self) -> str | None:
        if self._index_dir is None:
            return None
        from .snapshot import _disk_key

        return self.atlas.snapshot.__dict__.get("_disk_bases", {}).get(_disk_key(self._index_dir))

    def _disk_token_now(self) -> str | None:
        from .snapshot import _disk_manifest_token

        try:
            return _disk_manifest_token(self._index_dir)
        except OSError:
            return None

    def _sync_disk_generation(self) -> bool:
        """Adopt a changed on-disk generation (caller holds `_orient_lock`); False = refresh failed.

        Compares the exact manifest-bytes token (so same-mtime replacements, same-version
        rebuilds and metadata-only edits are all caught), never mtimes or (epoch, data_version)
        alone. A fresh in-place rebuild (new lineage, restarted versions) is adopted whole. The
        adopted token is only ever the one the live snapshot actually loaded or committed."""
        if self._index_dir is None:
            return True
        token = self._disk_token_now()
        if token is not None and token == self._adopted_disk_token:
            return True
        try:
            self.atlas.refresh(self._index_dir, allow_epoch_jump=True, allow_lineage_reset=True)
        except Exception:
            return False
        # Never adopt a token without loading it: memory's own token, which refresh() just
        # proved equal to the disk (False) or replaced by the loaded generation (True).
        self._adopted_disk_token = self._memory_disk_token()
        return self._adopted_disk_token is not None

    def _stale_generation_response(self) -> dict[str, Any]:
        """Brand-new empty partial answer: no pointer or content from any generation is released."""
        note = "ORIENTATION_ABORTED: the on-disk snapshot changed during this query; retry."
        if self.lean_mcp and self.output_style == "pointers_only" and not self.lazy_anchors:
            # pointers_only keeps its exact non-identity snapshot keys, always with null identity/counts: the
            # generation changed mid-query, so no head (accepted, fenced or rejected) is read and no
            # epoch/version/count of any pin is released. `partial` + zero pointers mark the abort.
            ident: dict[str, Any] = {"epoch_id": None, "data_version": None, "n_sources": None, "n_units": None}
            payload: dict[str, Any] = {"pointers": [], "snapshot": {
                **ident, "partial": True, "top_k_only": True, "live_disk": False,
            }}
            text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        elif self.lean_mcp:
            payload = {"pointers": [], "snapshot": {
                "partial": True, "top_k_only": True, "live_disk": False, "generation_changed": True,
            }}
            if self.lazy_anchors:
                payload.update(bridges=[], truncated=False)
            text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        else:
            payload = {"pointers": [], "orientation_text": note, "warnings": ["PARTIAL_RESULT", ABSENCE_CLAUSE],
                       "partial": True, "partial_flag": True}
            text = f"{note}\n{ABSENCE_CLAUSE}"
        return self._mcp_tool_result(text, payload)

    def _mcp_tool_result(self, text: str, payload: Mapping[str, Any] | None = None, *,
                         is_error: bool = False) -> dict[str, Any]:
        """The ONE MCP tool-result envelope. `structuredContent` is attached only when this
        server emits it (always in legacy mode; opt-in in lean-MCP mode, whose text already
        carries the lossless JSON payload)."""
        out: dict[str, Any] = {"content": [{"type": "text", "text": text}]}
        if payload is not None and self.include_structured_content:
            out["structuredContent"] = payload
        out["isError"] = bool(is_error)
        return out

    def _lazy_result(self, res: Any, pointers: list[dict[str, Any]], snapshot: Mapping[str, Any],
                     request_id: Any) -> dict[str, Any]:
        """The --lazy-anchors wire: direct leads (`pointers`) and relational leads (`bridges`) apart, whole records
        only, packed so the complete reply frame for `request_id` stays within `MAX_LAZY_FRAME_BYTES`.

        Every record carries full custody; `via` holds the unit ids of the anchors that proposed a bridge, strongest
        first, and `anchors` maps each id a served bridge names to its source. Any lead left out sets `truncated` and
        its lane's flag. Only a request id too long for an empty answer can exceed the bound."""
        def lead(p: dict[str, Any]) -> dict[str, Any]:
            lines = {key: p[key] for key in ("line_start", "line_end") if "line_start" in p}
            return {**_custody_fields(p), **lines}

        direct = [{**lead(p), **({"agreement": True} if agreed else {})}
                  for p, agreed in zip(pointers, res.pointer_agreement, strict=True)]
        anchor_sources = {int(p.unit_id): p.source_id for p in res.bridge_anchors}
        bridges = [
            {**lead(self._wire_pointer(p.to_dict(), res.epoch_id, res.data_version)), "via": [int(u) for u in via]}
            for p, via in zip(res.bridge_pointers, res.bridge_via, strict=True)
        ]
        facts = {key: value for key, value in snapshot.items() if key not in ("top_k_only", "live_disk")}

        def result(d_idx: list[int], b_idx: list[int]) -> dict[str, Any]:
            cut_direct, cut_bridges = len(d_idx) < len(direct), len(b_idx) < len(bridges)
            named = dict.fromkeys(u for i in b_idx for u in bridges[i]["via"])
            payload: dict[str, Any] = {
                "pointers": [direct[i] for i in d_idx], "bridges": [bridges[i] for i in b_idx],
                **({"anchors": {str(u): anchor_sources[u] for u in named}} if named else {}),
                "truncated": cut_direct or cut_bridges,
                **({"direct_truncated": True} if cut_direct else {}),
                **({"bridges_truncated": True} if cut_bridges else {}),
                "snapshot": facts,
            }
            return self._mcp_tool_result(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), payload)

        def fits(d_idx: list[int], b_idx: list[int]) -> bool:
            frame = _encode_frame({"jsonrpc": "2.0", "id": request_id, "result": result(d_idx, b_idx)})
            return len(frame) + 1 <= MAX_LAZY_FRAME_BYTES

        return result(*_pack_lanes(len(direct), len(bridges), fits))

    @staticmethod
    def _wire_pointer(p: Mapping[str, Any], epoch_id: int, data_version: int) -> dict[str, Any]:
        """A served copy of one serialized pointer, bound to the answer's generation, without empty line spans."""
        p = dict(p)
        # Receipt binding = the accepted orientation generation (core_read_session parity): an
        # unchanged unit keeps its first-observed data_version, which the engine would reject
        # when echoed back as `opened`. Span custody (source_id, span, sha256) is untouched.
        p["epoch_id"], p["data_version"] = epoch_id, data_version
        line_start = int(p.get("line_start", 0) or 0)
        line_end = int(p.get("line_end", 0) or 0)
        if line_start > 0 and line_end >= line_start:
            p["line_start"], p["line_end"] = line_start, line_end
        else:
            p.pop("line_start", None)
            p.pop("line_end", None)
        return p

    def call_orient(self, args: Any, *, request_id: Any = 2**63) -> dict[str, Any]:
        """One tools/call. `request_id` is the JSON-RPC id the reply will carry (default: the widest 64-bit one)."""
        if not isinstance(args, dict):
            raise RpcError(-32602, "arguments must be an object")
        q, k = args.get("query"), args.get("k")
        if k is None:  # absent or JSON null: the server default
            k = self.default_k
        k = _json_integer(k)
        if not isinstance(q, str) or not q.strip():
            raise RpcError(-32602, "query must be a non-empty string")
        q = q.strip()
        if len(q) > MAX_QUERY_CHARS:
            raise RpcError(-32602, f"query exceeds {MAX_QUERY_CHARS} chars")
        if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= MAX_K:
            raise RpcError(-32602, f"k must be an integer in [1, {MAX_K}]")
        subs = args.get("subqueries")
        if subs == []:  # an empty list asks for no extra facets
            subs = None
        if subs is not None:
            if (not isinstance(subs, list) or not 1 <= len(subs) <= MAX_SUBQUERIES
                    or any(not isinstance(x, str) or not x.strip() or len(x.strip()) > MAX_SUBQUERY_CHARS
                           for x in subs)):
                raise RpcError(-32602, f"subqueries must be 1..{MAX_SUBQUERIES} non-empty strings "
                                       f"(<= {MAX_SUBQUERY_CHARS} chars each)")
            subs = [x.strip() for x in subs]
        use_subs = bool(subs) and bool(getattr(self.backend, "supports_subqueries", False))
        extra = _impact_kwargs(args.get("opened"), args.get("follow_id"))
        if extra and not _supports_impact_orient(self.backend):
            raise RpcError(-32602, "Backend does not support opened or follow_id")
        if use_subs:
            extra["subqueries"] = subs
        if not self._orient_lock.acquire(timeout=self.orient_wait_s):
            busy = "atlas_orient busy: inference queue timeout" if self.lean_mcp else BUSY_TEXT
            return self._mcp_tool_result(busy, is_error=True)
        stale = False
        abort_reason = ""
        backend_invocations, total_backend_ms = 0, 0.0
        tier1_receipt: dict[str, Any] | None = None
        identity: dict[str, str] = {}  # the accepted pin's receipt binding, captured before the lock is released
        work = dict.fromkeys(_TIER1_WORK_COUNTERS, 0)  # accumulated over EVERY attempt, discarded ones included
        try:
            is_tier1 = getattr(self.backend, "kind", None) == "tier1"  # a raising `kind` still releases the lock
            for _attempt in (1, 2):
                if not self._sync_disk_generation():  # pre-check: route on the adopted generation
                    stale, abort_reason = True, "refresh_failed"
                    break
                generation = self._adopted_disk_token
                state0 = _head_payload(self.atlas)
                t0 = time.perf_counter()  # after acquisition: backend execution only, never queue wait
                try:
                    call = self.backend.orient(
                        q, k=k, hop2_quota=min(3, k), max_per_source=self.max_per_source, **extra,
                    )
                except ValueError:
                    if "opened" in extra:
                        raise RpcError(-32602, "Invalid opened receipts or follow_id") from None
                    raise
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                backend_invocations += 1
                total_backend_ms += elapsed_ms
                # Custody before staleness: validate this attempt's receipt now, so a raw-source read
                # on an attempt that is later discarded can never be hidden by a clean retry.
                if not isinstance(call, tuple) or len(call) != 2:
                    raise ValueError("backend orient() must return (orientation_result, receipt_mapping)")
                tier1_receipt = self._tier1_receipt(call[1]) if is_tier1 else None
                if tier1_receipt is not None:
                    for key in _TIER1_WORK_COUNTERS:
                        work[key] += tier1_receipt[key]
                # Post-check before any output or receipt: a generation committed mid-query
                # discards the whole result, then refreshes and retries once.
                if self._index_dir is not None:
                    disk_now = self._disk_token_now()
                    stale = disk_now != generation
                    if stale:
                        abort_reason = "manifest_unreadable" if disk_now is None else "generation_changed"
                    else:
                        # The ACCEPTED pin must be exactly the checked on-disk manifest: an in-memory
                        # maintain() leaves an unpersisted pin (empty digest) the disk token cannot
                        # vouch for. A retry would route on the same live pin, so fail closed now.
                        res0 = call[0]  # shape validated above
                        pin_sha = str(getattr(res0, "loaded_manifest_sha256", "") or "")
                        if not pin_sha or f"sha256:{pin_sha}" != disk_now:
                            stale = True
                            abort_reason = "unpersisted_pin" if not pin_sha else "pin_manifest_mismatch"
                            call = None  # release the discarded result (never served)
                            break
                if not stale or work["raw_source_reads"] > 0:
                    break  # a raw-source read is terminal: never retry it away
                call = None
            adopted_before_abort = self._adopted_disk_token is not None
            if not stale:  # a publication may have landed on either side of the accepted read
                state1 = _head_payload(self.atlas)
                identity = _accepted_identity(call[0], state0, state1)
                if _is_unbound(call[0], identity, state0, state1):
                    stale, abort_reason = True, "generation_changed"
                    call = None  # release the discarded result (never served)
            state0 = state1 = None
        except BaseException:
            if abort_reason:  # an earlier returned attempt was discarded as stale: its work must not vanish
                self._write_stale_abort_receipt(
                    backend_invocations=backend_invocations, abort_reason=abort_reason,
                    adopted_before_abort=self._adopted_disk_token is not None, backend_wall_ms=total_backend_ms,
                    **work,
                )
            raise
        finally:
            self._orient_lock.release()
        if stale:
            self._write_stale_abort_receipt(
                backend_invocations=backend_invocations, abort_reason=abort_reason,
                adopted_before_abort=adopted_before_abort, backend_wall_ms=total_backend_ms, **work,
            )
            return self._stale_generation_response()
        res, _ = call
        # The lean wire reads only the result fields it serves (no full `to_dict()`, no `pointer_terms`
        # / `why`); the legacy wire serializes the whole result.
        d = _lean_result_fields(res) if self.lean_mcp else res.to_dict()
        funnel = d.get("funnel") or {}
        result_partial = bool(d.get("partial", getattr(res, "partial", False)))
        if tier1_receipt is not None:
            tier1_receipt["raw_source_reads"] = work["raw_source_reads"]  # every attempt of this call
        tier1_memory_status = "not_configured"
        native_success = False
        if tier1_receipt is not None:
            tier1_memory_status = tier1_receipt["status"]
            if not tier1_receipt["used_items"] and tier1_memory_status == "ok":
                tier1_memory_status = "no_memory"
            elif tier1_receipt["used_items"] and tier1_receipt["reader_invocations"] == 0:
                tier1_memory_status = "reader_not_invoked"
            if result_partial and tier1_memory_status == "ok":
                tier1_memory_status = "partial_memory"
            if tier1_receipt["fallback"] and tier1_memory_status == "ok":
                tier1_memory_status = "fallback"
            if tier1_receipt["raw_source_reads"] > 0:
                tier1_memory_status = "raw_source_read_violation"
            native_success = bool(
                tier1_receipt["used_items"] and tier1_receipt["reader_invocations"] > 0
                and not tier1_receipt["fallback"] and tier1_receipt["raw_source_reads"] == 0
                and tier1_memory_status == "ok" and not result_partial
            )
            # Status above judged the ACCEPTED attempt; the receipt and run totals count every attempt's
            # reader/latent work, while pointer identities stay the accepted attempt's alone.
            tier1_receipt.update({key: work[key] for key in ("reader_invocations", "latent_steps")})
        partial = result_partial or tier1_memory_status in (
            "partial_memory", "no_memory", "reader_not_invoked", "fallback", "unavailable", "error",
            "raw_source_read_violation",
        )
        route_ms = _route_ms(funnel)
        self._write_receipt(q, res, memory_status=tier1_memory_status, partial=partial,
                            tier1_receipt=tier1_receipt, native_success=native_success,
                            backend_wall_ms=elapsed_ms, route_ms=route_ms,
                            backend_invocations=backend_invocations, total_backend_ms=total_backend_ms)
        terms, dups = d.get("pointer_terms") or [], d.get("pointer_dup_counts") or []
        sibs = d.get("sibling_sources") or []
        listed = {p.get("source_id") for p in d["pointers"]}  # adapters may append pointers late
        unlisted = [s for s in d.get("unlisted_siblings") or [] if s not in listed]
        warnings = list(d.get("warnings") or [])
        pointers = []
        for i, p in enumerate(d["pointers"]):
            p = self._wire_pointer(p, d["epoch_id"], d["data_version"])
            if i < len(sibs) and sibs[i]:
                p["sibling_sources"] = list(sibs[i])
            if i < len(terms) and terms[i]:
                p["why"] = list(terms[i])
            pointers.append(p)
        n_units = int(funnel.get("n_active_units", getattr(res.funnel, "n_active_units", 0)))
        n_sources = int(getattr(res, "active_source_count", 0) or 0)
        accepted_folders = tuple(getattr(res, "active_folder_counts", ()) or ())
        if n_units <= 0:  # an empty snapshot stays identity-free
            identity = {}
        # Lean wire first: it never builds the legacy payload / folder census / backend metadata below.
        if self.lean_mcp:
            snapshot_facts = {
                "epoch_id": d["epoch_id"],
                "data_version": d["data_version"],
                "n_sources": n_sources,
                "n_units": n_units,
                "partial": partial,
                "top_k_only": True,
                "live_disk": False,
                **identity,
            }
            if self.lazy_anchors:
                return self._lazy_result(res, pointers, snapshot_facts, request_id)
            matched_all = list(getattr(res, "pointer_matched_terms", ()) or ())
            lanes_all = list(getattr(res, "pointer_lanes", ()) or ())
            overlap_all = list(getattr(res, "pointer_q_overlap", ()) or ())
            obs_all = list(getattr(res, "pointer_obs", ()) or ())
            edited_all = list(getattr(res, "pointer_edited_lines", ()) or ())
            delta_all = list(getattr(res, "pointer_delta_status", ()) or ())
            hot_bands_all = list(getattr(res, "pointer_hot_bands", ()) or ())
            adds_all = list(getattr(res, "pointer_adds", ()) or ())
            indexed_all = list(getattr(res, "pointer_indexed_lines", ()) or ())
            wire_lane_free = getattr(self.backend, "fusion_mode", "rrf") in ("tail_lift", "bounded_rrf")
            bl_pointers = []
            for idx_p, p in enumerate(pointers):
                item: dict[str, Any] = _custody_fields(p)
                if "line_start" in p:
                    item["line_start"], item["line_end"] = p["line_start"], p["line_end"]
                if self.output_style != "pointers_only":
                    if idx_p < len(indexed_all) and int(indexed_all[idx_p]) > 0:
                        item["indexed_lines"] = int(indexed_all[idx_p])
                    bands = hot_bands_all[idx_p] if idx_p < len(hot_bands_all) else ()
                    if bands and "line_start" in p:
                        primary = (int(p["line_start"]), int(p["line_end"]))
                        wider = any(int(a) < primary[0] or int(b) > primary[1] for a, b in bands)
                        if wider or len(bands) > 1:
                            item["hot_bands"] = [[int(a), int(b)] for a, b in bands]
                    if idx_p < len(matched_all) and matched_all[idx_p]:
                        item["matched"] = list(matched_all[idx_p])[:6]
                    if p.get("sibling_sources"):
                        item["siblings"] = list(p["sibling_sources"])[:2]
                    if idx_p < len(dups) and dups[idx_p]:
                        item["dup_copies"] = int(dups[idx_p])
                    if idx_p < len(adds_all) and adds_all[idx_p]:
                        item["adds"] = list(adds_all[idx_p])
                    if idx_p < len(lanes_all):
                        # Commit 2.1: tail_lift drops the wire `lane` (a lex/hybrid arm tell between
                        # dense weights); legacy rrf keeps it. `pointer_lanes` stays on the result.
                        if not wire_lane_free:
                            item["lane"] = str(lanes_all[idx_p])
                        # Counterfactual provenance: reached only through the dense lane, with no
                        # query term in the span's indexed body or path. Lane-free wires (tail_lift,
                        # every style) omit it too: it would be a dense-arm tell.
                        if (not wire_lane_free and lanes_all[idx_p] == "dense" and idx_p < len(overlap_all)
                                and int(overlap_all[idx_p]) == 0):
                            item["latent_only"] = True
                    obs = obs_all[idx_p] if idx_p < len(obs_all) else None
                    # Only a source whose content changed after it was first observed carries
                    # provenance (no `obs:[1,1]` bloat on static builds or untouched legacy files).
                    if obs is not None and int(obs[1]) > int(obs[0]):
                        item["obs"] = [int(obs[0]), int(obs[1])]
                        edited = edited_all[idx_p] if idx_p < len(edited_all) else ()
                        if edited:
                            item["edited_lines"] = [[int(a), int(b)] for a, b in edited]
                        if idx_p < len(delta_all) and delta_all[idx_p] == "unknown":
                            item["delta_status"] = "unknown"  # edited, but which lines is unknown
                bl_pointers.append(item)
            bl_payload: dict[str, Any] = {
                "pointers": bl_pointers,
                "snapshot": snapshot_facts,
            }
            zero_terms = list(getattr(res, "zero_hit_terms", ()) or ())
            uncov = list(getattr(res, "uncovered_terms", ()) or ())
            if self.output_style != "pointers_only":  # pointers_only keeps its exact contract (+ identity)
                n_observed = getattr(res, "n_observed_sources", None)
                if n_observed is not None and int(n_observed) != n_sources:
                    bl_payload["snapshot"]["n_observed_sources"] = int(n_observed)
                query_terms = {
                    str(t): [int(corpus), int(in_k)]
                    for t, corpus, in_k in (getattr(res, "query_term_coverage", ()) or ())
                }
                unshown = {
                    str(t): list(sources)
                    for t, sources in (getattr(res, "unshown_term_sources", ()) or ())
                }
                unjoined = list(getattr(res, "unjoined_terms", ()) or ())
                if query_terms:
                    bl_payload["query_terms"] = query_terms
                bridge_terms = [
                    [str(t), int(df), int(n_new)] for t, df, n_new in (getattr(res, "bridge_terms", ()) or ())
                ]
                if bridge_terms:
                    bl_payload["bridge_terms"] = bridge_terms
                if unshown:
                    bl_payload["unshown_term_sources"] = unshown
                if unjoined:
                    bl_payload["unjoined_terms"] = unjoined
                if zero_terms:
                    bl_payload["zero_hit_terms"] = zero_terms
                score_tail = getattr(res, "score_tail", None)
                if score_tail is not None:
                    bl_payload["score_tail"] = list(score_tail)
                if accepted_folders:
                    in_k_by_dir = Counter(
                        p["source_id"].split("/", 1)[0] if "/" in p["source_id"] else "."
                        for p in bl_pointers
                    )
                    bl_payload["dirs"] = [
                        [str(folder), int(total), int(in_k_by_dir.get(str(folder), 0))]
                        for folder, total in accepted_folders[:6]
                    ]
                # Engine facts only, never on an empty snapshot (its fixed wire stays byte-identical):
                # the engine-ordered unlisted siblings (late adapter pointers excluded above), capped here
                # only, and the raw engine warning tokens (never the ABSENCE_CLAUSE prose).
                if n_units > 0:
                    if unlisted:
                        bl_payload["unlisted_siblings"] = unlisted[:6]
                    if warnings:
                        bl_payload["warnings"] = warnings
            if self.output_style == "free_form":
                unique_srcs = list(dict.fromkeys(p["source_id"] for p in bl_pointers))
                fact_bits = [f"{len(bl_pointers)} spans across {len(unique_srcs)} files in snapshot e{d['epoch_id']}.v{d['data_version']}"]
                if zero_terms:
                    fact_bits.append(f"{len(zero_terms)} query term(s) have 0 hits in snapshot")
                if uncov:
                    fact_bits.append(f"{len(uncov)} rare query term(s) absent from top-k")
                if partial:
                    fact_bits.append("partial frontier")
                bl_payload["orientation_text"] = "; ".join(fact_bits) + "."
            bl_text = json.dumps(bl_payload, ensure_ascii=False, separators=(",", ":"))
            return self._mcp_tool_result(bl_text, bl_payload)
        # Legacy payload. Installed Claude Code serializes structuredContent (not content[0].text) to
        # the model: ranked actionable pointers and the optional source-only tail come first;
        # orientation, warnings, sibling/coverage notes, and telemetry stay below them.
        census = d.get("path_census") or []
        flags = warnings + (["PARTIAL_RESULT"] if partial and "PARTIAL_FRONTIER" not in warnings else [])
        payload: dict[str, Any] = {"pointers": pointers}
        candidate_tail = getattr(res, "candidate_tail", ())
        if candidate_tail:
            payload["additional_sources"] = list(candidate_tail)
        payload["orientation_text"] = d["orientation_text"]
        payload["warnings"] = [*flags, ABSENCE_CLAUSE]
        if unlisted:
            payload["unlisted_siblings"] = unlisted
        if terms:
            payload["pointer_terms"] = terms
        if census:
            payload["path_census"] = census
        active_count = getattr(res, "active_source_count", None)
        pinned_folders = (
            dict(accepted_folders) if accepted_folders or active_count is not None
            else folder_counts(p["source_id"] for p in pointers)
        )
        payload.update({
            "partial": partial, "partial_flag": partial,
            "atlas_version": f"e{d['epoch_id']}.v{d['data_version']}",
            "backend": self._public_backend_name(),
            "backend_wall_ms": float(elapsed_ms), "route_ms": route_ms, "orient_ms": float(elapsed_ms),
            "encode_ms": float(getattr(res, "encode_ms", 0.0)),
            "epoch_id": d["epoch_id"], "data_version": d["data_version"], **identity,
            "n_active_units": n_units, "n_active_sources": n_sources, "folder_counts": pinned_folders,
            "pointer_roles": d["pointer_roles"], "pointer_scores": d["pointer_scores"],
            "tier1_memory_status": tier1_memory_status,
        })
        if any(sibs):
            payload["sibling_sources"] = sibs  # parallel per-pointer list (kept for existing consumers)
        if dups:
            payload["pointer_dup_counts"] = dups
        if subs:
            payload["subqueries_applied"] = use_subs
        if self.compact:
            compact_pointers = []
            for p in pointers:
                item = {"unit_id": p["unit_id"], **_custody_fields(p)} if _is_derived(p) else {key: p[key] for key in (
                    "unit_id", "source_id", "source_version", "byte_start", "byte_end",
                    "sha256", "epoch_id", "data_version",
                )}
                if "line_start" in p:
                    item["line_start"], item["line_end"] = p["line_start"], p["line_end"]
                item["why"] = p.get("why", [])
                item["sibling_sources"] = p.get("sibling_sources", [])[:3]
                compact_pointers.append(item)
            compact_payload: dict[str, Any] = {"pointers": compact_pointers}
            if candidate_tail:
                compact_payload["additional_sources"] = list(candidate_tail)
            compact_payload["warnings"] = payload["warnings"]
            if not pointers:
                compact_payload["orientation_text"] = d["orientation_text"]
            compact_payload.update({key: payload[key] for key in (
                "partial", "atlas_version", "epoch_id", "data_version", *identity, "orient_ms",
            )})
            payload = compact_payload
        text = d["orientation_text"]
        lines = []
        if self.compact:
            for i, p in enumerate(pointers, start=1):
                location = _location(_shown(p["source_id"]), p)
                line = f"[{i}] {location} sha={_span_digest(p)[:12]}..."
                siblings = p.get("sibling_sources") or []
                if siblings:
                    line += f" (sibs: {', '.join(_shown(s) for s in siblings[:3])})"
                lines.append(line)
            if not pointers:
                lines.append(text)
            if pointers or ABSENCE_CLAUSE not in text:
                lines.append(ABSENCE_CLAUSE)
        else:
            for i, (p, role, sc) in enumerate(zip(pointers, d["pointer_roles"], d["pointer_scores"])):
                location = _location(_shown(p["source_id"]), p, line_sep=":", line_mid="-")
                custody = (f" bytes=[{p['byte_start']}:{p['byte_end']}]"
                           if not _is_derived(p) and "line_start" in p else "")
                line = f"[{role}] {sc:.3f} {location}{custody} sha256={_span_digest(p)}"
                if i < len(terms) and terms[i]:
                    line += f" terms=[{', '.join(terms[i])}]"
                if i < len(dups) and dups[i]:
                    line += f" (+{dups[i]} identical copies)"
                if i < len(sibs) and sibs[i]:
                    line += f" siblings=[{', '.join(_shown(s) for s in sibs[i])}]"
                lines.append(line)
            if candidate_tail:
                lines.append(f"additional_sources=[{', '.join(_shown(s) for s in candidate_tail)}]")
            lines.extend([
                f"{len(pointers)} hash-pinned candidate span(s) above; open and verify each yourself.",
                text,
                f"epoch={d['epoch_id']} data_version={d['data_version']} files={n_sources} folders={json.dumps(pinned_folders)}",
            ])
            if flags:
                lines.append(f"warnings={','.join(_shown(w) for w in flags)}")
            if census:
                shown = ", ".join(f"{_shown(p)} ({c})" for p, c in census[:MAX_CENSUS_SHOWN])
                more = f" +{len(census) - MAX_CENSUS_SHOWN} more" if len(census) > MAX_CENSUS_SHOWN else ""
                lines.append(f"path_census (distinct sources in top candidates): {shown}{more}")
            if unlisted:
                lines.append(f"unlisted_siblings (not opened above): {', '.join(_shown(s) for s in unlisted)}")
            lines.append(f"tier1_memory_status={tier1_memory_status} partial={str(partial).lower()}")
            if ABSENCE_CLAUSE not in text:  # adapter backends may not carry it
                lines.append(ABSENCE_CLAUSE)
        return self._mcp_tool_result("\n".join(lines), payload)

    def handle(self, msg: Any) -> dict[str, Any] | None:
        invalid = {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request"}}
        if (not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0" or not isinstance(msg.get("method"), str)):
            return invalid
        if "id" not in msg:
            return None  # notification (e.g. notifications/initialized): never answered
        rid = msg["id"]
        if isinstance(rid, bool) or not isinstance(rid, (str, int)):
            return invalid
        mid, method, params = rid, msg["method"], msg.get("params") or {}
        try:
            if method == "initialize":
                want = params.get("protocolVersion") if isinstance(params, dict) else None
                result: dict[str, Any] = {
                    "protocolVersion": want if want in PROTOCOLS else PROTOCOLS[0],
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {
                        "name": "atlas-orient", "version": "1.0",
                        "backend": self._public_backend_name(),
                    },
                    "instructions": LAZY_INSTRUCTIONS if self.lazy_anchors else INSTRUCTIONS,
                }
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                if self.lean_mcp:
                    from .engine import _ensure_cartography
                    # Sync, pin capture, and the final disk check are one server-locked custody step.
                    if not self._orient_lock.acquire(timeout=self.orient_wait_s):
                        raise RpcError(-32000, "atlas_orient busy: cannot verify the on-disk snapshot")
                    try:
                        if not self._sync_disk_generation():
                            raise RpcError(-32000, "atlas_orient: on-disk snapshot refresh failed (fail-closed)")
                        generation = self._adopted_disk_token
                        read = self.atlas._publication.read(lambda pin: pin.payload)
                        head_state = None if read.partial else read.value
                        if head_state is not None and self._index_dir is not None:
                            pin_sha = str(getattr(head_state, "loaded_manifest_sha256", "") or "")
                            if (not pin_sha or generation is None or f"sha256:{pin_sha}" != generation
                                    or self._disk_token_now() != generation):
                                head_state = None
                    finally:
                        self._orient_lock.release()
                    if head_state is not None:
                        _ensure_cartography(head_state)
                    schema = {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "minLength": 1, "maxLength": MAX_QUERY_CHARS,
                                      "description": "Query string over the indexed corpus snapshot."},
                            "k": {"type": ["integer", "null"], "minimum": 1, "maximum": MAX_K,
                                  "default": int(self.default_k), "description": "Maximum number of spans to return."},
                        },
                        "required": ["query"],
                    }
                    if _supports_impact_orient(self.backend):
                        schema["properties"].update(_IMPACT_PROPERTIES)
                    if getattr(self.backend, "supports_subqueries", False):
                        schema["properties"]["subqueries"] = {
                            "type": ["array", "null"], "minItems": 0, "maxItems": MAX_SUBQUERIES,
                            "items": {"type": "string", "minLength": 1, "maxLength": MAX_SUBQUERY_CHARS,
                                      "pattern": r"\S"},
                            "description": "Optional distinct sub-queries or aspects of the question (up to 6).",
                        }
                    lane_desc = "" if getattr(self.backend, "fusion_mode", "rrf") in ("tail_lift", "bounded_rrf") else "lane, "
                    custody_desc, spans, line_note = "", "exact line/byte spans", ""
                    if head_state is not None:
                        top_dirs = ", ".join(folder for folder, _ in head_state._top_safe_folders[:6]) or "corpus root"
                        custody_desc = (
                            f" ({int(head_state._src_safe_mask.sum())} files across {top_dirs}; "
                            f"{int(head_state.public_n_units)} spans; epoch {int(head_state.epoch_id)}."
                            f"v{int(head_state.data_version)}; zero live disk reads)"
                        )
                        # Only PUBLIC derived containers may shape the text (a private one never leaks its kind).
                        if any(safe and (head_state.source_obs.get(name) or {}).get("kind") == "derived"
                               for name, safe in zip(head_state._src_names, head_state._src_safe_mask)):
                            spans = ("exact line/byte spans for raw files, 0-indexed page/paragraph locators "
                                     "(add 1 for 1-indexed PDF page tools) with UTF-8 spans for PDF/DOCX")
                            if self.output_style != "pointers_only":
                                line_note = " Hot bands, indexed line extents and edited_lines apply to raw files only."
                    if self.output_style == "pointers_only":
                        returns_desc = f"Returns top-k ranked pointers (source_id, {spans}, sha256) and snapshot metadata."
                    elif self.output_style == "free_form":
                        returns_desc = (
                            f"Returns top-k ranked pointers (source_id, {spans}, matched terms, merged hot bands, "
                            f"indexed line extents, siblings, {lane_desc}terms each adds beyond earlier pointers, "
                            "obs/edited_lines when edited), "
                            "safe-source query-term counts, bridge terms that also occur "
                            "in unreturned sources, score-tail facts, unlisted sibling paths and coverage warnings "
                            "(when present), and a brief factual summary."
                        )
                    else:
                        returns_desc = (
                            f"Returns top-k ranked pointers (source_id, {spans}, matched terms, merged hot bands, "
                            f"indexed line extents, siblings, {lane_desc}terms each adds beyond earlier pointers, "
                            "obs/edited_lines when edited), "
                            "safe-source query-term counts, bridge terms that also occur "
                            "in unreturned sources, score-tail facts, and unlisted sibling paths and coverage "
                            "warnings (when present)."
                        )
                    if self.lazy_anchors:
                        returns_desc = (
                            f"Returns two separate ranked lists: `pointers`, direct leads (source_id, {spans}, sha256; "
                            "agreement=true when lexical and dense retrieval both found the span), and `bridges`, "
                            "relational leads with the same fields plus `via`, the unit ids of the anchor spans whose "
                            "neighborhood proposed them, strongest first (a lead to check, not a claim that they are "
                            "related). `anchors`, present when a bridge is, maps each `via` unit id to its source_id. "
                            "`truncated` reports leads left out of this bounded reply."
                        )
                        line_note = ""
                    elif self.output_style != "pointers_only":
                        returns_desc += " For short files with indexed_lines <= 250, a single full read avoids re-slicing."
                    returns_desc += line_note
                    # Arm-neutral: one factual text per wire; --lazy-anchors also drops the when-to-query sentence.
                    usage = "" if self.lazy_anchors else (
                        "Query it before broad directory listings or recursive greps: one compact "
                        "call returns ranked candidate files and spans. "
                    )
                    desc = (
                        f"Corpus map: ranked span search over a pre-built local latent snapshot of this corpus"
                        f"{custody_desc}. {usage}{returns_desc} "
                        f"{SOURCE_ID_HINT} "
                        "Returns pointers, not raw file text; non-exhaustive (top-k only) and does not reflect "
                        "unsaved disk edits, so verify exact text directly in the source files."
                    )
                    result = {"tools": [{"name": TOOL, "description": desc, "inputSchema": schema,
                                         "annotations": dict(TOOL_ANNOTATIONS)}]}
                else:
                    supports_subs = bool(getattr(self.backend, "supports_subqueries", False))
                    props = {
                        **SCHEMA["properties"], "k": {**SCHEMA["properties"]["k"], "default": int(self.default_k)},
                    }
                    if not supports_subs:  # never advertise what is ignored
                        props.pop("subqueries")
                    if not _supports_impact_orient(self.backend):
                        for field in _IMPACT_PROPERTIES:
                            props.pop(field)
                    schema = {**SCHEMA, "properties": props}
                    desc = DESCRIPTION if supports_subs else DESCRIPTION.replace(SUBQUERIES_HINT, "")
                    result = {"tools": [{"name": TOOL, "description": desc, "inputSchema": schema,
                                         "annotations": dict(TOOL_ANNOTATIONS)}]}
            elif method == "tools/call":
                if not isinstance(params, dict) or params.get("name") != TOOL:
                    raise RpcError(-32601, f"Tool not found: {params.get('name') if isinstance(params, dict) else None}")
                try:
                    result = self.call_orient(params.get("arguments", {}), request_id=mid)
                except RpcError:
                    raise
                except ImportError as exc:  # e.g. torch/transformers absent for a semantic index
                    # Allowlisted module name only: ImportError text and .name can embed local file paths.
                    sys.stderr.write(f"atlas_orient missing dependency: {type(exc).__name__}: {exc}\n")
                    result = self._mcp_tool_result(_missing_dependency_text(exc), is_error=True)
                except Exception as exc:  # tool-execution failure, not a protocol error
                    # Opaque, arm-neutral wire text; the diagnostic goes to the operator's stderr only.
                    sys.stderr.write(f"atlas_orient internal error: {type(exc).__name__}: {exc}\n")
                    result = self._mcp_tool_result("atlas_orient failed: internal error", is_error=True)
            else:
                raise RpcError(-32601, f"Method not found: {method}")
            return {"jsonrpc": "2.0", "id": mid, "result": result}
        except RpcError as e:
            return {"jsonrpc": "2.0", "id": mid, "error": {"code": e.code, "message": e.message}}


def _reply_text(server: Any, raw: Any) -> str | None:
    """One newline-delimited JSON-RPC frame -> serialized reply (None for blanks/notifications)."""
    line = raw.decode("utf-8", "replace").strip() if isinstance(raw, bytes) else raw.strip()
    if not line:
        return None
    try:
        reply = server.handle(json.loads(line))
    except (json.JSONDecodeError, ValueError):
        reply = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}}
    if reply is None:
        return None
    try:
        return _encode_frame(reply)
    except ValueError:  # NaN/inf in a result: report instead of crashing the server
        return json.dumps({"jsonrpc": "2.0", "id": reply.get("id"), "error": {
            "code": -32603, "message": "Internal error: non-finite value in result"}})


def serve(server: OrientServer, stdin: Any, out: Any) -> None:
    for raw in stdin:
        text = _reply_text(server, raw)
        if text is not None:
            out.write(text + "\n")
            out.flush()


class _ConnSession:
    """Fresh per-connection MCP protocol state over the shared, immutable warm OrientServer."""

    def __init__(self, server: OrientServer) -> None:
        self.server, self.protocol_version = server, None

    def handle(self, msg: Any) -> dict[str, Any] | None:
        reply = self.server.handle(msg)
        if isinstance(msg, dict) and msg.get("method") == "initialize" and reply and "result" in reply:
            self.protocol_version = reply["result"].get("protocolVersion")
        return reply


def _read_line(sock: socket.socket, limit: int, deadline: float) -> bytes | None:
    """Byte-wise bounded line read (never over-reads past the newline); None on EOF/overflow/timeout."""
    buf = bytearray()
    while len(buf) < limit:
        left = deadline - time.monotonic()
        if left <= 0:
            return None
        sock.settimeout(left)
        try:
            ch = sock.recv(1)
        except OSError:
            return None
        if not ch:
            return None
        if ch == b"\n":
            return bytes(buf)
        buf += ch
    return None


def read_hello(conn: socket.socket, token: bytes) -> dict[str, Any] | None:
    """A new connection's first line if it carries `token`. Otherwise the peer is told so, and no RPC frame is read."""
    line = _read_line(conn, 512, time.monotonic() + AUTH_TIMEOUT_S)
    try:
        hello = json.loads(line) if line is not None else None
        got = hello.get("auth")
    except (ValueError, AttributeError):
        got = None
    if isinstance(got, str) and hmac.compare_digest(got.encode("utf-8"), token):
        return hello
    with contextlib.suppress(OSError):
        conn.sendall(b'{"auth":"denied"}\n')
    return None


def serve_frames(conn: socket.socket, session: Any, gate: Any = contextlib.nullcontext()) -> None:
    """Answer newline-delimited frames, each under `gate`, until the peer closes, stalls or sends an oversized one."""
    with conn.makefile("rb") as rfile:
        while True:
            try:
                raw = rfile.readline(MAX_FRAME_BYTES + 1)
            except OSError:  # idle timeout / reset
                return
            if not raw or len(raw) > MAX_FRAME_BYTES:
                return
            with gate:
                text = _reply_text(session, raw)
                if text is not None:
                    try:
                        conn.sendall(text.encode("utf-8") + b"\n")
                    except OSError:
                        return


def _parse_loopback(spec: str, *, allow_port_zero: bool) -> tuple[str, int]:
    host, sep, port_s = spec.rpartition(":")
    if not sep or host not in ("127.0.0.1", "localhost") or not port_s.isdigit():
        raise SystemExit(f"{spec!r}: need literal loopback host:port (127.0.0.1:<port>)")
    port = int(port_s)
    if not (0 if allow_port_zero else 1) <= port <= 65535:
        raise SystemExit(f"{spec!r}: invalid port")
    return "127.0.0.1", port


def _proxy_main(argv: list[str]) -> int:
    """stdio <-> loopback TCP bridge. Stdlib only: must never import atlas, numpy or torch."""
    ap = argparse.ArgumentParser(prog="mcp_orient.py --connect-tcp")
    ap.add_argument("--connect-tcp", required=True)
    ap.add_argument("--dedup-revisions", action="store_true")
    ap.add_argument("--csr-tail", action="store_true")
    ap.add_argument("--evidence-set", action="store_true")
    ap.add_argument("--bm25-only", action="store_true")
    ap.add_argument("--lazy-anchors", action="store_true")
    ap.add_argument("--max-bridges")
    ap.add_argument("--backend-factory")
    args, _ = ap.parse_known_args(argv)
    if args.bm25_only:
        ap.error("--bm25-only is a daemon startup option and cannot be set on --connect-tcp proxy")
    if args.csr_tail:
        ap.error("--csr-tail is a daemon startup option and cannot be set on --connect-tcp proxy")
    if args.lazy_anchors:
        ap.error("--lazy-anchors is a daemon startup option and cannot be set on --connect-tcp proxy")
    if args.max_bridges is not None:
        ap.error("--max-bridges is a daemon startup option and cannot be set on --connect-tcp proxy")
    if args.dedup_revisions and (args.backend_factory is not None or not args.evidence_set):
        ap.error("--dedup-revisions requires --evidence-set and cannot be used with --backend-factory")
    host, port = _parse_loopback(args.connect_tcp, allow_port_zero=False)
    token = os.environ.get(TOKEN_ENV, "")
    if not token:
        print(f"{TOKEN_ENV} is not set", file=sys.stderr)
        return 2
    try:
        sock = socket.create_connection((host, port), timeout=AUTH_TIMEOUT_S)
    except OSError as exc:
        print(f"cannot connect to {host}:{port}: {exc}", file=sys.stderr)
        return 2
    try:
        sock.sendall(json.dumps({"auth": token}).encode("utf-8") + b"\n")
        resp = _read_line(sock, 256, time.monotonic() + AUTH_TIMEOUT_S)
        try:
            ok = resp is not None and json.loads(resp).get("auth") == "ok"
        except (ValueError, AttributeError):
            ok = False
        if not ok:
            print("atlas daemon rejected the handshake", file=sys.stderr)
            return 3
    except OSError as exc:
        print(f"handshake failed: {exc}", file=sys.stderr)
        return 3
    return pump_stdio(sock, sys.stdout.buffer)


def pump_stdio(sock: socket.socket, out: Any) -> int:
    """Copy stdin to an authenticated connection and its replies to `out` until the server ends the session.
    End of stdin closes only this connection."""
    sock.settimeout(None)

    def pump_in() -> None:
        try:
            while True:
                chunk = os.read(0, 65536)
                if not chunk:
                    break
                sock.sendall(chunk)
        except OSError:
            pass
        try:
            sock.shutdown(socket.SHUT_WR)  # clean half-close: daemon drains and ends the session
        except OSError:
            pass

    threading.Thread(target=pump_in, daemon=True).start()
    try:
        while True:
            data = sock.recv(65536)
            if not data:
                break
            out.write(data)
            out.flush()
    except OSError:
        pass
    finally:
        sock.close()
    return 0


def _warmup_server(server: OrientServer, atlas: Any, enc: Any, args: Any) -> dict[str, Any]:
    """Pre-warm the encoder / binary BM25 / path index and return ONLY scalar ready identity.

    The startup pin and its BM25 die with this frame, before `_serve_tcp` blocks, so a later
    `refresh()` can release the startup generation (and its Windows mmap handles)."""
    if not args.bm25_only:
        enc.encode_queries(["warmup"])  # pre-warm the encoder
    head_state = atlas.head().payload
    b = server.backend  # warmup only for built-in AtlasBackend (never probe attributes on adapter backends)
    if isinstance(b, AtlasBackend) and (b.hybrid_bm25 or b.evidence_set):
        bm25_warm = atlas._bm25_for(head_state)  # pre-build binary BM25 once
        if b.fusion_mode in ("tail_lift", "bounded_rrf"):
            bm25_warm._ensure_path_index(head_state)  # prewarm path index before ready announcement
    snap = atlas.snapshot
    return {"epoch_id": int(snap.epoch_id), "data_version": int(snap.data_version),
            "snapshot_sha256": str(snapshot_content_digest(snap)),
            "loaded_manifest_sha256": str(head_state.loaded_manifest_sha256) or None,
            "backend": str(getattr(server.backend, "name", "tier0"))}


class LoopbackServer(socketserver.ThreadingTCPServer):
    """One thread per loopback connection, at most `MAX_CONNECTIONS` of them; bound to an exclusive port."""

    allow_reuse_address = False
    daemon_threads = True

    def __init__(self, port: int, handler: Any) -> None:
        super().__init__(("127.0.0.1", port), handler, bind_and_activate=False)
        self.slots = threading.BoundedSemaphore(MAX_CONNECTIONS)
        try:
            if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):  # Windows: no port sharing/hijack
                self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            self.server_bind()
            self.server_activate()
        except BaseException:
            self.server_close()
            raise

    def process_request(self, request: Any, client_address: Any) -> None:
        if not self.slots.acquire(blocking=False):  # saturated: close before any thread is spawned
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self.slots.release()
            raise

    def process_request_thread(self, request: Any, client_address: Any) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.slots.release()

    def handle_error(self, request: Any, client_address: Any) -> None:
        print(f"connection error from {client_address}", file=sys.stderr)


def _serve_tcp(server: OrientServer, spec: str, ready_out: Any, startup_t0: float, idle_s: float,
               ready_extra: Mapping[str, Any] | None = None) -> None:
    token = os.environ.get(TOKEN_ENV, "")
    if not token:
        raise SystemExit(f"{TOKEN_ENV} must be set (non-empty) for --serve-tcp (fail closed)")
    expected = token.encode("utf-8")
    host, port = _parse_loopback(spec, allow_port_zero=True)

    class Handler(socketserver.BaseRequestHandler):
        def handle(self) -> None:
            if read_hello(self.request, expected) is not None:
                self.request.sendall(b'{"auth":"ok"}\n')
                self.request.settimeout(idle_s)
                serve_frames(self.request, _ConnSession(server))

    srv = LoopbackServer(port, Handler)

    def watch_stdin() -> None:  # parent closing our stdin (or exiting) is the clean shutdown signal
        try:
            while sys.stdin.buffer.read(4096):
                pass
        except (OSError, ValueError):
            pass
        srv.shutdown()

    threading.Thread(target=watch_stdin, daemon=True).start()
    ready_out.write(json.dumps({
        "ready": True, "host": host, "port": srv.server_address[1],
        "warm_startup_ms": round((time.perf_counter() - startup_t0) * 1000.0, 1), **(ready_extra or {}),
    }) + "\n")
    ready_out.flush()
    try:
        srv.serve_forever()
    finally:
        srv.server_close()


def snapshot_content_digest(snap: Any) -> str:
    """TOCTOU-proof SHA-256 of the IN-MEMORY loaded AtlasSnapshot generation and active pointers."""
    h = hashlib.sha256()
    h.update(f"{int(snap.epoch_id)}:{int(snap.data_version)}:{snap.encoder_id}:{int(snap.dim)}\n".encode("utf-8"))
    h.update(b"whiten=False:shrinkage=oas:alpha=None:lambda=None\n")  # fixed: keeps digests of existing indexes stable
    items = [(uid, snap._pointer_at(uid)) for uid in sorted(int(u) for u in snap.active_ids)]
    if any(getattr(p, "kind", "raw") == "derived" for _uid, p in items):
        # Generations serving derived (PDF / DOCX) units: versioned canonical identity of EVERY pointer
        # (raw and derived), never raw byte offsets for a derived span. Raw-only stays legacy below.
        from .snapshot import CANONICAL_PIN_DIGEST_TAG, update_canonical_pointer_digest  # lazy: stdlib-only import

        h.update(f"pointers-{CANONICAL_PIN_DIGEST_TAG}\n".encode("ascii"))
        update_canonical_pointer_digest(h, items, snap.source_census)
        return h.hexdigest()
    for uid, p in items:
        h.update(f"{uid}:{p.source_id}:{p.byte_start}:{p.byte_end}:{p.sha256}\n".encode("utf-8"))
    return h.hexdigest()


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m atlas.mcp_orient", description=__doc__)
    ap.add_argument("--index", required=True)
    ap.add_argument("--encoder", default="auto", choices=("auto", "bge", "nomic", "qwen", "harrier", "hashing", "hash"))
    ap.add_argument("--onnx-model", help="torch-free BGE ONNX CPU encoder (.onnx export; BGE manifests only)")
    ap.add_argument("--default-k", type=int, default=12)
    ap.add_argument("--max-per-source", type=int, default=1, help="soft per-source pointer cap (0 = uncapped)")
    ap.add_argument("--sig-2hop", action="store_true")
    ap.add_argument("--hybrid-bm25", action="store_true", help="RRF-fuse snapshot binary BM25 (Tier-0 only)")
    ap.add_argument("--folder-diversity", action="store_true", help="reserve one slot per top-level folder (Tier-0 only)")
    ap.add_argument("--evidence-set", action="store_true", help="multi-facet evidence-set selector (Tier-0 only)")
    ap.add_argument("--bm25-only", action="store_true", help="prompt-matched binary-BM25 evidence-set control")
    ap.add_argument("--tail-sources", type=int, default=0, help="ranked additional sources (Tier-0 evidence-set only)")
    ap.add_argument("--dedup-revisions", action="store_true", help="collapse revision clusters and balance facets (Tier-0 only)")
    ap.add_argument("--csr-tail", action="store_true", help="blend a one-hop token-CSR frontier into the source tail")
    ap.add_argument("--fusion-mode", action="append", default=None, choices=("rrf", "tail_lift", "bounded_rrf"),
                    help="Tier-0 evidence-set fusion mode (rrf, tail_lift, or bounded_rrf)")
    ap.add_argument("--bounded-rrf", action="store_true",
                    help="= --evidence-set --hybrid-bm25 --folder-diversity --fusion-mode bounded_rrf")
    ap.add_argument("--no-diversify-cad21", action="store_true",
                    help="disable the Cad21 single-facet set-cover fill (tail_lift ablation control)")
    ap.add_argument("--lean-mcp", dest="lean_mcp", action="store_true",
                    help="lean factual MCP description and compact lossless JSON payload")
    ap.add_argument("--output-style", default="compact_facts", choices=("compact_facts", "free_form", "pointers_only"),
                    help="payload style for --lean-mcp mode")
    ap.add_argument("--structured-content", action="store_true",
                    help="--lean-mcp only: also emit structuredContent beside the lossless JSON text "
                         "(legacy mode always emits it)")
    ap.add_argument("--lazy-anchors", action="store_true",
                    help="--lean-mcp --hybrid-bm25 only: separate direct and relational leads (exact rows of three "
                         f"anchors, rebuilt per call) in one text-only reply of at most {MAX_LAZY_FRAME_BYTES} bytes")
    ap.add_argument("--max-bridges", type=int, default=None,
                    help="--lazy-anchors only: most relational leads per call (default: k; 0 = direct leads only)")
    ap.add_argument("--compact", action="store_true", help="compact structuredContent and terse saccade-card text")
    ap.add_argument("--serve-tcp", metavar="127.0.0.1:PORT", help="warm loopback daemon (token in ATLAS_MCP_TOKEN)")
    ap.add_argument("--idle-timeout-s", type=float, default=900.0, help="daemon per-connection idle bound")
    ap.add_argument("--backend-factory", help="trusted local adapter factory as module:callable")
    ap.add_argument("--receipt-log", help="out-of-prompt JSONL receipt path (required for adapter)")
    ap.add_argument("--run-id", help="question/run identifier used to aggregate multiple tool calls")
    return ap


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if "--connect-tcp" in argv:  # stdlib-only proxy: branch before any atlas/numpy/torch import
        return _proxy_main(argv)
    startup_t0 = time.perf_counter()
    ap = _build_parser()
    args = ap.parse_args(argv)
    if not 1 <= args.default_k <= MAX_K:
        ap.error(f"--default-k must be in [1, {MAX_K}]")
    if args.max_per_source < 0:
        ap.error("--max-per-source must be >= 0 (0 = uncapped)")
    from .engine import Atlas, _normalize_orient_options  # after the proxy branch: the proxy stays stdlib-only

    try:
        encoder, fusion, evidence, hybrid, folder = _normalize_orient_options(
            encoder=args.encoder, fusion_mode=args.fusion_mode, bounded_rrf=args.bounded_rrf,
            evidence_set=args.evidence_set, hybrid_bm25=args.hybrid_bm25, folder_diversity=args.folder_diversity,
            lexical_only=args.bm25_only, sig_2hop=args.sig_2hop, dedup_revisions=args.dedup_revisions,
            tail_sources=args.tail_sources, csr_tail=args.csr_tail,
        )
    except ValueError as exc:
        ap.error(str(exc))
    if args.onnx_model and (args.bm25_only or args.encoder not in ("auto", "bge")):
        ap.error("--onnx-model serves the BGE dense lane only; cannot combine with --bm25-only or a non-BGE --encoder")
    if args.bm25_only and (args.csr_tail or args.backend_factory):
        ap.error("--bm25-only cannot combine with --csr-tail or --backend-factory")
    if args.csr_tail and (not evidence or args.tail_sources <= 0 or args.backend_factory is not None):
        ap.error("--csr-tail requires --evidence-set and --tail-sources > 0 without --backend-factory")
    if args.backend_factory and args.sig_2hop:
        ap.error("--backend-factory and --sig-2hop select different startup backends")
    if args.backend_factory and (hybrid or folder or evidence or args.dedup_revisions):
        ap.error("--hybrid-bm25/--folder-diversity/--evidence-set/--dedup-revisions apply to the built-in Tier-0 backend only")
    if args.lazy_anchors and (not args.lean_mcp or args.backend_factory or args.bm25_only or args.sig_2hop or evidence
                              or args.dedup_revisions or args.tail_sources or args.csr_tail or fusion != "rrf"):
        ap.error("--lazy-anchors requires --lean-mcp and the plain Tier-0 route "
                 "(only --hybrid-bm25 / --folder-diversity combine with it)")
    if args.lazy_anchors and not hybrid:
        ap.error("--lazy-anchors requires --hybrid-bm25 (one lane alone can never report agreement)")
    if args.lazy_anchors and args.structured_content:
        ap.error("--lazy-anchors cannot combine with --structured-content (its bounded reply is text-only)")
    if args.max_bridges is not None and args.max_bridges < 0:
        ap.error("--max-bridges must be >= 0 (0 = direct leads only)")
    if args.max_bridges is not None and not args.lazy_anchors:
        ap.error("--max-bridges requires --lazy-anchors")
    if bool(args.receipt_log) != bool(args.run_id):
        ap.error("--receipt-log and --run-id must be supplied together")
    if args.backend_factory and not args.receipt_log:
        ap.error("adapter backend mode requires --receipt-log and --run-id")
    proto_fd = os.dup(1)  # private protocol channel; fd 1 / sys.stdout now belong to stderr
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    out = os.fdopen(proto_fd, "w", encoding="utf-8", newline="\n")
    index = Path(args.index).resolve()
    if not (index / "manifest.json").exists():
        raise SystemExit(f"No atlas at {index}")
    if args.bm25_only:
        enc = _NoEncoder()
        # Dense-free: raw_x / z_epoch / sub-span columns are never opened, and refresh() keeps the mode.
        atlas = Atlas.load(index, enc, mmap=bool(args.serve_tcp), load_dense=False)
    else:
        from .__main__ import verify_snapshot_encoder
        from .cli import _encoder

        enc = _encoder(index, encoder, Path(args.onnx_model) if args.onnx_model else None)
        atlas = Atlas.load(index, enc, mmap=bool(args.serve_tcp))
        try:
            verify_snapshot_encoder(atlas.snapshot, enc)
        except ValueError as exc:
            raise SystemExit(f"Encoder/snapshot mismatch: {exc} (fail-closed)") from exc
    backend = None
    receipt_path = Path(args.receipt_log).resolve() if args.receipt_log else None
    if receipt_path is not None and receipt_path.is_relative_to(index):
        ap.error("--receipt-log must be outside the Atlas snapshot directory")
    if args.backend_factory:
        try:
            factory = _load_backend_factory(args.backend_factory)
            backend = factory(atlas=atlas, index=index, encoder=enc)
            _validate_tier1_backend(backend)
        except Exception as exc:
            raise SystemExit(f"Could not initialize adapter backend: {exc}") from exc
    server = OrientServer(
        atlas, args.default_k, args.sig_2hop, max_per_source=args.max_per_source, backend=backend,
        receipt_path=receipt_path, run_id=args.run_id,
        hybrid_bm25=hybrid, folder_diversity=folder, evidence_set=evidence, tail_sources=args.tail_sources,
        dedup_revisions=args.dedup_revisions, compact=args.compact, csr_tail=args.csr_tail,
        lexical_only=args.bm25_only, fusion_mode=fusion,
        lean_mcp=args.lean_mcp, output_style=args.output_style,
        include_structured_content=True if args.structured_content else None,
        diversify_cad21=not (args.no_diversify_cad21 or args.bounded_rrf), lazy_anchors=args.lazy_anchors,
        max_bridges=args.max_bridges,
    )
    if args.serve_tcp:
        ident = _warmup_server(server, atlas, enc, args)
        _serve_tcp(server, args.serve_tcp, out, startup_t0, args.idle_timeout_s, ready_extra=ident)
        return 0
    serve(server, sys.stdin.buffer, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
