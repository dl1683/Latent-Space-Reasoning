"""Epoch-versioned persistent Latent Atlas snapshot (orient + maintain).

Implements the persistent mathematical object A_{e,v} from DESIGN.md:
  - Frozen representation epoch parameters Theta_e (center mu_e, pinned IDF)
  - Compressed multivector fine codes E_i (int8 + fp16 per-code scale)
  - Epoch-centered routing vectors z_i^{(e)} and rare-term sparse signatures s_i^{(e)}
  - Decoupled sparse co-inspection operator G_{e,v} (fixed-width base + bounded delta)
  - Atomic manifest (epoch_id, data_version) + disk save/load persistence
  - O(1) copy-on-write frozen read views (freeze()) for lock-free pinned orientation

Storage is columnar: per-unit vectors, pointer fields, and adjacency live in
growable numpy arrays; multivectors, sparse signatures, and token sets are CSR.
The legacy per-unit attributes (``_z_epoch[u]``, ``_mv_q[u]``, ``_sparse_sigs[u]``,
``pointers[u]``, ``active_ids``...) remain available as read views.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping as _MappingABC, Set as _SetABC
import contextlib
from dataclasses import asdict, dataclass, replace as _dc_replace
import hashlib
import itertools
import json
import math
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import secrets
import shutil
import struct
import sys
import threading
import time
from typing import Any, Callable, Container, Iterable, Iterator, Mapping, Sequence
import uuid

import numpy as np

from .chunk import (
    TOKENIZER_VERSION_CURRENT,
    TOKENIZER_VERSION_V1,
    TOKENIZER_VERSION_V2,
    TOKENIZER_VERSION_V3,
    RawUnit,
    _check_tokenizer_version,
    _is_link_or_junction,
    chunk_bytes,
    chunk_derived,
    container_kind,
    derived_logical_document,
    has_secret_prefix_v2,
    is_secret_path_v3,
    redact_path_v3,
    redact_source_bytes_v3,
    tokenize_generic,
)
from .custody import Publication, is_plain_identity
from .embed import (
    Encoder, _encoder_batch_gen, _encoder_fingerprint, _encoder_tx_state, validate_encoder_for_snapshot,
)
from .extract import (
    ContainerExtractionError,
    ExtractorUnavailableError,
    active_spec_sha256,
    canonical_pointer_identity,
    container_reader,
    parse_locator,
)
from .quant import Int8UnitRows, dequantize_unit_int8, quantize_unit_int8, validate_unit_int8_chunk
from . import ram_guard

FORMAT_V1 = "latent-atlas-v1"
FORMAT_V2 = "latent-atlas-v2"
# v3 = v2 columns + an explicit pinned lexical tokenizer (int 2 or 3). A pre-v3 reader dispatches it
# to `_load_v1`, which fails closed (no `arrays.npz` in a clean dir; a leftover `arrays.npz` still lacks
# the v1 JSON keys); a pre-1c v3 reader refuses `tokenizer_version` 3 in its validator.
FORMAT_V3 = "latent-atlas-v3"
_V3_ARRAYS_DIR_RE = re.compile(r"arrays_e[0-9]+_v[0-9]+_[0-9a-f]{8}", re.ASCII)
_V3_TRASH_ARRAYS_DIR_RE = re.compile(r"\.trash_arrays_e[0-9]+_v[0-9]+_[0-9a-f]{8}_[0-9a-f]{8}", re.ASCII)
# v4 = v3 lineage rules + dual-channel unit-norm INT8 dense columns (`raw_x_q8`/`raw_x_inv`,
# `z_epoch_q8`/`z_epoch_inv`) and a persisted `live_x_sum`; `"dense_storage": "int8"` is required.
FORMAT_V4 = "latent-atlas-v4"
# Derived-capable formats: the FORMAT_V3 (FP32) / FORMAT_V4 (INT8) column layouts plus PDF / DOCX
# container sources, whose units carry UTF-8 spans of extracted text (NOT raw byte offsets) in the
# shared p_b0 / p_b1 / p_sha columns, bound by a checksum-pinned derived-unit sidecar. Every pre-derived
# reader rejects these strings in `validate_manifest_format_and_tokenizer` (fail closed: never reads
# derived spans as raw offsets). Tokenizer v3 only (whole logical-document v3 redaction).
FORMAT_V4_DERIVED = "atlas-v4-derived"  # FP32 dense columns
FORMAT_V5_INT8_DERIVED = "atlas-v5-int8-derived"  # INT8 dense columns (`dense_storage: "int8"`)
FORMAT_V6_ACTIVE_DENSE = "atlas-v6-active-dense"  # FP32 dense rows stored for active unit IDs only
_DERIVED_FORMATS = (FORMAT_V4_DERIVED, FORMAT_V5_INT8_DERIVED)
_MINTED_ARRAYS_FORMATS = (FORMAT_V3, FORMAT_V4, FORMAT_V6_ACTIVE_DENSE, *_DERIVED_FORMATS)
_INT8_FORMATS = (FORMAT_V4, FORMAT_V5_INT8_DERIVED)
DENSE_STORAGE_MODES = ("fp32", "int8")
_ACTIVE_DENSE_LAYOUT = "active-uid-ordered"
_ACTIVE_DENSE_SCHEMA = 1
# Immutable format <-> tokenizer table (never derived from TOKENIZER_VERSION_CURRENT).
_FORMAT_TOKENIZERS: dict[str, tuple[int, ...]] = {
    FORMAT_V1: (TOKENIZER_VERSION_V1,),
    FORMAT_V2: (TOKENIZER_VERSION_V1,),
    FORMAT_V3: (TOKENIZER_VERSION_V2, TOKENIZER_VERSION_V3),
    FORMAT_V4: (TOKENIZER_VERSION_V2, TOKENIZER_VERSION_V3),
    FORMAT_V4_DERIVED: (TOKENIZER_VERSION_V3,),
    FORMAT_V5_INT8_DERIVED: (TOKENIZER_VERSION_V3,),
    FORMAT_V6_ACTIVE_DENSE: (TOKENIZER_VERSION_V1, TOKENIZER_VERSION_V2, TOKENIZER_VERSION_V3),
}
_DECODE_CHUNK_ROWS = 4096


def _manifest_format_fields(
    tokenizer_version: int, dense_storage: str = "fp32", *, derived: bool = False,
    active_dense: bool = False,
) -> dict[str, Any]:
    """Format keys save() writes for a lineage's tokenizer: v1 keeps bit-compatible FORMAT_V2 (no
    tokenizer key); v2 and v3 write FORMAT_V3 with their exact version (never downgraded). INT8
    dense storage writes FORMAT_V4 + `dense_storage` (v2 / v3 tokenizers only). A `derived`
    (container-capable) generation writes FORMAT_V4_DERIVED (FP32) / FORMAT_V5_INT8_DERIVED (INT8),
    tokenizer v3 only. `active_dense` is an explicit one-way FP32 disk layout that preserves unit IDs
    and stores dense rows only for active IDs; derived rows and INT8 are not supported."""
    if active_dense:
        if derived:
            raise ValueError("active-only dense persistence does not support derived generations")
        if dense_storage != "fp32":
            raise ValueError("active-only dense persistence requires FP32 storage")
        if tokenizer_version not in _FORMAT_TOKENIZERS[FORMAT_V6_ACTIVE_DENSE]:
            raise ValueError(
                f"{FORMAT_V6_ACTIVE_DENSE} does not support tokenizer {tokenizer_version!r}"
            )
        return {
            "format": FORMAT_V6_ACTIVE_DENSE,
            "tokenizer_version": int(tokenizer_version),
            "dense_layout": _ACTIVE_DENSE_LAYOUT,
        }
    if derived:
        if tokenizer_version != TOKENIZER_VERSION_V3:
            raise ValueError(f"derived container formats require tokenizer v3 (got {tokenizer_version!r})")
        if dense_storage == "int8":
            return {"format": FORMAT_V5_INT8_DERIVED, "tokenizer_version": 3, "dense_storage": "int8"}
        return {"format": FORMAT_V4_DERIVED, "tokenizer_version": 3}
    if dense_storage == "int8":
        if tokenizer_version not in (TOKENIZER_VERSION_V2, TOKENIZER_VERSION_V3):
            raise ValueError(f"{FORMAT_V4} requires tokenizer v2 or v3 (got {tokenizer_version!r})")
        return {"format": FORMAT_V4, "tokenizer_version": int(tokenizer_version), "dense_storage": "int8"}
    if tokenizer_version == TOKENIZER_VERSION_V1:
        return {"format": FORMAT_V2}
    if tokenizer_version in (TOKENIZER_VERSION_V2, TOKENIZER_VERSION_V3):
        return {"format": FORMAT_V3, "tokenizer_version": int(tokenizer_version)}
    raise ValueError(f"no manifest format for tokenizer version {tokenizer_version!r}")


def _sanitized_units(units: list[RawUnit], data: bytes, tokenizer_version: int) -> list[RawUnit]:
    """Units of ONE whole source whose `text` every lexical and dense consumer reads. On v3 it is the
    whole-source redaction sliced at each raw byte span (`redact_source_bytes_v3` is same-length), so a
    secret straddling a chunk boundary is caught; pointers (bytes, lines, sha256) stay raw."""
    if tokenizer_version < TOKENIZER_VERSION_V3 or not units:
        return units
    return _sanitized_units_from_redacted(units, *redact_source_bytes_v3(data), tokenizer_version)


def _sanitized_units_from_redacted(
    units: list[RawUnit], redacted: bytes, intervals: Sequence[tuple[int, int]], tokenizer_version: int,
) -> list[RawUnit]:
    """`_sanitized_units` over an already computed whole-source `redact_source_bytes_v3(raw)` result."""
    if tokenizer_version < TOKENIZER_VERSION_V3 or not units or not intervals:
        return units
    return [
        _dc_replace(u, text=redacted[u.byte_start:u.byte_end].decode("utf-8", errors="replace")) for u in units
    ]


def _redact_units_and_lines(
    source_id: str, data: bytes, units: list[RawUnit], tokenizer_version: int,
) -> tuple[list[RawUnit], tuple[bytes, ...] | None]:
    """Sanitized units plus redacted line digests (None for a withheld path) of ONE source from at most
    ONE `redact_source_bytes_v3` pass, shared by both consumers (identical to the two wrappers)."""
    lines: tuple[bytes, ...] | None = None if is_withheld_path(source_id) else ()
    need_units = tokenizer_version >= TOKENIZER_VERSION_V3 and bool(units)
    if not data or not (need_units or lines is not None):
        return units, lines
    redacted, intervals = redact_source_bytes_v3(data)
    if need_units:
        units = _sanitized_units_from_redacted(units, redacted, intervals, tokenizer_version)
    if lines is not None:
        lines = _redacted_line_hashes_from_redacted(redacted, intervals)
    return units, lines


# Census keys only a container (derived) source entry carries; a raw entry never has any of them.
# `ocr_candidates` is the one key an older manifest may lack: it then loads as 0.
# `sheet_count` is of a workbook only: all its tabs, also those without cells, or None if it could not be read.
_CONTAINER_CENSUS_KEYS = ("kind", "container", "extractor_spec_sha256", "container_status", "uncovered_pages",
                          "ocr_candidates", "sheet_count")
_HEX64_RE = re.compile(r"[0-9a-f]{64}", re.ASCII)
GUARD_FAILED = "excluded:guard_failed_xlsx"
# What only says that a file could not be read or judged at that moment. Nothing is known of it, so it is staged again each
# time it is met, whether or not a byte, its size or its time changed.
_UNSETTLED_STATUSES = frozenset({"extractor_unavailable", GUARD_FAILED})


def _active_extractor_spec(container: str) -> str:
    """Pinned spec digest of the ACTIVE extractor for `container` (ExtractorUnavailableError for a
    PDF without PyMuPDF)."""
    return active_spec_sha256(container)


def _redact_container(source_id: str, extracted: Any, joined: bytes) -> tuple[bytes, Sequence[tuple[int, int]]]:
    """`redact_source_bytes_v3` of the joined text of a container. Of a workbook, all that `_open_guard.workbook_findings`
    protects is blanked in the same way, so that nothing made from the text for the index ever holds it."""
    if extracted.container != "xlsx":
        return redact_source_bytes_v3(joined)
    from ._open_guard import masked, workbook_findings

    intervals = workbook_findings(extracted.segments, source_id=source_id, file_sha256=extracted.file_sha256,
                                  extractor_spec_sha256=extracted.extractor_spec_sha256)
    return masked(joined, intervals), intervals


def source_unchanged(snapshot: "AtlasSnapshot", source_id: str, file_sha256: str, *, include_containers: bool) -> bool:
    """True when a scanned `source_id` (FULL whole-file digest `file_sha256`) needs no re-staging under
    `include_containers`: same variant, same full digest and, for a container, the same ACTIVE
    extractor spec (spec drift re-extracts). Never a truncated-version comparison: a raw census entry
    without a full 64-hex `content_sha256` (legacy / precomputed) is "changed" and re-staged.
    A container whose extractor is unavailable is "changed" (its re-staging then aborts the sync when
    it was indexed), except a record that was itself only ever `extractor_unavailable`. So is a workbook on
    which the search for credentials failed: that may pass."""
    entry = snapshot.source_census.get(source_id) or {}
    container = container_kind(source_id) if include_containers else None
    if container is None:
        uids = snapshot.source_to_units.get(source_id) or ()
        if entry.get("kind") == "derived" or not uids:
            return False
        # Only a full 64-hex census digest can prove "unchanged"; a missing one (legacy / precomputed
        # untracked entry) re-stages the source (fail closed, never a 16-hex source_version match).
        full = entry.get("content_sha256")
        return isinstance(full, str) and _HEX64_RE.fullmatch(full) is not None and full == file_sha256
    if entry.get("kind") != "derived" or entry.get("container") != container or entry.get("content_sha256") != file_sha256:
        return False
    try:
        spec = _active_extractor_spec(container)
    except ExtractorUnavailableError:
        return entry.get("container_status") == "extractor_unavailable"
    return entry.get("container_status") not in _UNSETTLED_STATUSES and entry.get("extractor_spec_sha256") == spec


def _stage_source(
    source_id: str, data: bytes, *, tokenizer_version: int, include_containers: bool,
    min_bytes: int, max_bytes: int, overlap_bytes: int, previously_indexed: bool,
) -> tuple[list[RawUnit], tuple[bytes, ...] | None, dict[str, Any] | None]:
    """`(units, line digests | None, container census fields | None)` of ONE source.

    Raw sources (any source while `include_containers` is off): `chunk_bytes` + whole-source v3
    redaction, exactly as before. A container source (`.pdf` / `.docx` / `.xlsx` under `include_containers`):
    full fail-closed extraction, UTF-8-safe derived chunking per segment, and ONE v3 redaction over the
    WHOLE logical document (all segments joined, so a secret crossing a page / paragraph boundary is
    caught); unit `text` is the redacted slice while each unit's `derived_span_sha256` stays bound to
    the ORIGINAL segment bytes; line digests fingerprint the extracted text (never raw PDF / ZIP
    bytes). A deterministic extraction failure (corrupt / encrypted / oversized / unsafe) yields zero
    units and an explicit `excluded:<reason>` status (the source is retired, never served stale). A
    missing extractor aborts the transaction (ExtractorUnavailableError) when the source was already
    indexed, and is recorded as `extractor_unavailable` (zero units) otherwise. A workbook whose search for
    credentials fails is excluded too, until a later sync can judge it: what was not judged is not indexed."""
    container = container_kind(source_id) if include_containers else None
    if container is None:
        return (*_redact_units_and_lines(
            source_id, data,
            chunk_bytes(source_id, data, min_bytes=min_bytes, max_bytes=max_bytes, overlap_bytes=overlap_bytes),
            tokenizer_version,
        ), None)
    if tokenizer_version != TOKENIZER_VERSION_V3:
        raise ValueError("container (derived) sources require a tokenizer-v3 lineage (fail-closed)")
    lines: tuple[bytes, ...] | None = None if is_withheld_path(source_id) else ()
    info: dict[str, Any] = {"kind": "derived", "container": container, "extractor_spec_sha256": "",
                            "container_status": "", "uncovered_pages": None, "ocr_candidates": 0,
                            **({"sheet_count": None} if container == "xlsx" else {})}
    try:
        extracted = container_reader(container)[1](data)
    except ExtractorUnavailableError:
        if previously_indexed:
            raise  # never retire / revoke an indexed container because the extractor vanished
        info["container_status"] = "extractor_unavailable"
        return [], lines, info
    except ContainerExtractionError as exc:
        info["extractor_spec_sha256"] = _active_extractor_spec(container)
        info["container_status"] = f"excluded:{exc.reason}"
        return [], lines, info
    info["extractor_spec_sha256"] = extracted.extractor_spec_sha256
    info["container_status"] = extracted.status
    if container == "pdf":
        info["uncovered_pages"] = int(extracted.uncovered_pages or 0)
        info["ocr_candidates"] = int(extracted.ocr_candidates or 0)
    elif container == "xlsx":
        info["sheet_count"] = len(extracted.sheets)
    units = chunk_derived(
        source_id, extracted, min_bytes=min_bytes, max_bytes=max_bytes, overlap_bytes=overlap_bytes,
    )
    joined, offsets = derived_logical_document(extracted.segments)
    if joined:
        try:
            redacted, intervals = _redact_container(source_id, extracted, joined)
        except Exception as exc:
            if container != "xlsx" or isinstance(exc, MemoryError):  # memory may be there the next time
                raise
            info["container_status"] = GUARD_FAILED
            return [], lines, info
        if intervals:
            seg_off = {seg.locator: off for seg, off in zip(extracted.segments, offsets)}
            units = [
                _dc_replace(u, text=redacted[seg_off[u.locator] + u.byte_start: seg_off[u.locator] + u.byte_end]
                            .decode("utf-8", errors="strict"))
                for u in units
            ]
        if lines is not None:
            lines = _redacted_line_hashes_from_redacted(redacted, intervals)
    return units, lines, info


def _container_fields(entry: Mapping[str, Any]) -> dict[str, Any]:
    return {k: entry[k] for k in _CONTAINER_CENSUS_KEYS if k in entry}


def generation_cursor(snapshot: Any) -> str:
    """`lineage:epoch_id:data_version:manifest_sha[:16]` of a committed generation (a snapshot or an engine
    pin). ValueError when it was never saved or changed since: only a committed manifest has a cursor."""
    from .traces import Generation

    return Generation.of(snapshot).cursor


@dataclass(frozen=True, slots=True)
class _SourceIdentity:
    """What the source census keeps of one staged source once its bytes are dropped."""

    sha256: str
    byte_len: int


_EMPTY_SOURCE = _SourceIdentity(hashlib.sha256(b"").hexdigest(), 0)


def _iter_frozen_sources(sources: Iterable[tuple[str, Any]], taken: Mapping[str, str]) -> Iterator[tuple[str, bytes]]:
    """Immutable `(source_id, bytes)` of caller-owned sources, each read exactly once and never retained, so
    a lazy iterable keeps one payload resident at a time. A non-bytes-like payload raises TypeError
    (fail-closed, never `bytes(int)` zero-fill); a repeated id, or one in `taken` (id -> why), ValueError."""
    seen: set[str] = set()
    for sid, data in sources:
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise TypeError(f"source {sid!r}: data must be bytes-like (got {type(data).__name__})")
        if sid in seen:
            raise ValueError(f"duplicate source_id {sid!r}")
        if sid in taken:
            raise ValueError(taken[sid])
        seen.add(sid)
        frozen = bytes(data)
        del data
        yield sid, frozen
        del frozen


# Historical chunking / sub-span defaults: also what a legacy manifest omitting the keys was built with.
_CHUNK_CONFIG_DEFAULTS = {"max_subspans": 4, "min_bytes": 300, "max_bytes": 1024, "overlap_bytes": 0}


def _check_chunk_config(max_subspans: Any, min_bytes: Any, max_bytes: Any, overlap_bytes: Any) -> tuple[int, int, int, int]:
    """Validated `(max_subspans, min_bytes, max_bytes, overlap_bytes)` (the `chunk_bytes` bounds plus
    max_subspans >= 1); ValueError on a bool, a non-int or an out-of-range value (fail-closed)."""
    vals = {"max_subspans": max_subspans, "min_bytes": min_bytes, "max_bytes": max_bytes, "overlap_bytes": overlap_bytes}
    for name, v in vals.items():
        if isinstance(v, bool) or not isinstance(v, (int, np.integer)):
            raise ValueError(f"{name} must be an int (got {v!r})")
    ms, lo, hi, ov = (int(v) for v in vals.values())
    if ms < 1 or lo < 1 or hi < lo or not 0 <= ov < lo:
        raise ValueError(
            f"invalid chunk config {vals!r}: require max_subspans >= 1, 0 < min_bytes <= max_bytes, "
            "0 <= overlap_bytes < min_bytes"
        )
    return ms, lo, hi, ov


def _encoder_texts(units: Sequence[RawUnit], use_ctx: bool, tokenizer_version: int) -> list[str]:
    """Dense encoder inputs; on v3 the source-path context prefix is the `redact_path_v3` view."""
    if not use_ctx:
        return [u.text for u in units]
    if tokenizer_version >= TOKENIZER_VERSION_V3:
        paths = {sid: redact_path_v3(sid) for sid in dict.fromkeys(u.source_id for u in units)}  # once per source
        return [f"{paths[u.source_id]}\n{u.text}" for u in units]
    return [f"{u.source_id}\n{u.text}" for u in units]


# Content-addressed encoder reuse: a generation-local key per active unit (uint8 [n_active, 32], ordered
# by active unit id). An all-zero row means "no key" (withheld path) and never matches.
_REUSE_SCHEMA_VERSION = 1
# Manifest marker of a stored graph whose rows were all ranked by exact FP64 scores (`_topk_exact`) under the default
# edge scorer. Incremental repair relies on both; a custom scorer is not persisted, so its graph is never marked, and
# a manifest without the marker (or with another value) certifies nothing. Neither does one whose graph parameters
# differ from the configuration stored beside the marker, under which its rows were ranked.
_GRAPH_ORDER_KEY = "graph_order"
_GRAPH_ORDER_CFG_KEY = "graph_order_cfg"
_GRAPH_ORDER_EXACT = "fp64-exact-1"
_SUBSPAN_ALGORITHM_VERSION = 1
_REUSE_KEY_BYTES = 32
_KEY_TEXT_CHARS = 4096  # characters encoded at a time while hashing a key field of any length
_REUSE_LOOKUP = True  # False: keys are still computed and persisted, but every unit is re-encoded


def _utf8_slices(text: str) -> Iterator[bytes]:
    """UTF-8 (`surrogatepass`) bytes of `text`, encoded `_KEY_TEXT_CHARS` characters at a time."""
    return (text[a : a + _KEY_TEXT_CHARS].encode("utf-8", "surrogatepass")
            for a in range(0, len(text), _KEY_TEXT_CHARS))


def _reuse_key(
    source_id: str, raw_sha256: str, encoder_text: str, fingerprint: str,
    tokenizer_version: int, include_source_context: bool, max_subspans: int,
) -> bytes:
    """SHA256 over a length-delimited canonical encoding of everything a unit's vectors depend on. Fields are
    streamed, so the scratch does not grow with the text or the source id."""
    text_hash = hashlib.sha256()
    for b in _utf8_slices(encoder_text):
        text_hash.update(b)
    h = hashlib.sha256()
    for field in (
        str(_REUSE_SCHEMA_VERSION), source_id, raw_sha256,
        text_hash.hexdigest(),
        fingerprint, str(int(tokenizer_version)), "1" if include_source_context else "0",
        str(int(max_subspans)), str(_SUBSPAN_ALGORITHM_VERSION),
    ):
        h.update(sum(map(len, _utf8_slices(field))).to_bytes(8, "big"))
        for b in _utf8_slices(field):
            h.update(b)
    return h.digest()


def _unit_reuse_keys(
    units: Sequence[RawUnit], texts: Sequence[str], fingerprint: str,
    tokenizer_version: int, include_source_context: bool, max_subspans: int, public_sources: Container[str],
) -> np.ndarray:
    """Read-only uint8 [len(units), 32] key rows. A source missing from `public_sources` (those staging did not
    find withheld, i.e. with line digests) gets the all-zero "no key" row; no path is parsed again here."""
    out = np.zeros((len(units), _REUSE_KEY_BYTES), dtype=np.uint8)
    for i, (u, t) in enumerate(zip(units, texts)):
        if u.source_id in public_sources:
            out[i] = np.frombuffer(_reuse_key(
                u.source_id, u.sha256, t, fingerprint, tokenizer_version, include_source_context, max_subspans,
            ), dtype=np.uint8)
    out.setflags(write=False)
    return out


def _reuse_lookup_peak_bytes(n_rows: int, n_units: int) -> int:
    """Peak host bytes of keying `n_units` staged units and `_reuse_hits` over a table of `n_rows` unit rows."""
    return (n_units * _REUSE_UNIT_BYTES + min(n_rows, _ACTIVE_SCAN_ROWS) * _REUSE_SCAN_ROW_BYTES
            + _DENSE_RELOAD_OVERHEAD_BYTES)


def _reuse_hits(active: np.ndarray, keys: np.ndarray, staged: np.ndarray) -> dict[int, int]:
    """{staged row -> active unit id} of the `staged` keys present in `keys` (one row per set bit of `active`, in
    unit-id order; the highest id wins among equal keys). All-zero rows never match.

    Only the staged keys are indexed. The table is scanned in `_ACTIVE_SCAN_ROWS` mask blocks, comparing the first
    8 key bytes before any full key, so the workspace never grows with the table. `keys` is C-contiguous: its blocks
    are views, never copies."""
    keyed = np.any(staged, axis=1)
    found: dict[bytes, int | None] = {k.tobytes(): None for k, ok in zip(staged, keyed) if ok}
    if not found:
        return {}
    prefixes = np.sort(staged[keyed].view(np.uint64)[:, 0])
    row = 0
    for a in range(0, active.shape[0], _ACTIVE_SCAN_ROWS):
        mask = active[a : a + _ACTIVE_SCAN_ROWS]
        count = int(np.count_nonzero(mask))
        block = keys[row : row + count]
        row += count
        prefix = block.view(np.uint64)[:, 0]
        at = np.searchsorted(prefixes, prefix)
        np.minimum(at, prefixes.shape[0] - 1, out=at)
        matched = np.flatnonzero(prefixes[at] == prefix)
        if matched.shape[0]:
            uids = np.flatnonzero(mask)[matched]
            for j, uid in zip(matched, uids):
                k = block[j].tobytes()
                if k in found:
                    found[k] = a + int(uid)
            del uids
        del block, prefix, at, matched  # a block's scratch never coexists with its successor's
    hits: dict[int, int] = {}
    for i, k in enumerate(staged):
        hit = found.get(k.tobytes())
        if hit is not None:
            hits[i] = hit
    return hits


def _surviving_reuse_keys(before: np.ndarray, after: np.ndarray, keys: np.ndarray) -> np.ndarray:
    """The rows of `keys` (one per set bit of `before`, in unit-id order) whose units are still set in `after`, a
    subset of `before`. Streams `_ACTIVE_SCAN_ROWS` blocks of both masks: beyond the returned table, the workspace
    grows neither with the table nor with the number of retired units."""
    if keys.shape[0] != int(np.count_nonzero(before)):
        raise RuntimeError("reuse keys do not line up with the active mask (fail-closed)")
    out = np.empty((int(np.count_nonzero(after)), _REUSE_KEY_BYTES), dtype=np.uint8)
    row = kept = 0
    for a in range(0, before.shape[0], _ACTIVE_SCAN_ROWS):
        keep = after[a : a + _ACTIVE_SCAN_ROWS][before[a : a + _ACTIVE_SCAN_ROWS]]
        n_keep = int(np.count_nonzero(keep))
        np.compress(keep, keys[row : row + keep.shape[0]], axis=0, out=out[kept : kept + n_keep])
        row, kept = row + keep.shape[0], kept + n_keep
        del keep  # a block's scratch never coexists with its successor's
    return out


_TRASH_TOKEN_RE = re.compile(r"[0-9a-f]{32}", re.ASCII)
_TRASH_OWNER_MARKER = ".atlas_trash_owner"
_ARRAYS_OWNER_MARKER = ".atlas_generation_owner"


def _parse_retained_trash(raw: bytes | None) -> dict[str, str]:
    """`{trash_basename: owner_token}` a writer minted and recorded in `retained_trash`.

    Only these names are ever deleted as trash, and only while the directory still carries the
    writer's owner marker with that exact token: a `.trash_*` directory that merely shares an
    owned generation prefix, or occupies a recorded name without the marker, is never touched.
    Any other shape (a list, a non-literal name, a malformed token) records nothing.
    """
    if raw is None:
        return {}
    try:
        meta = json.loads(raw.decode("utf-8"))
    except ValueError:
        return {}
    entries = meta.get("retained_trash") if isinstance(meta, dict) else None
    if not isinstance(entries, dict):
        return {}
    return {
        n: t for n, t in sorted(entries.items())
        if isinstance(n, str) and _V3_TRASH_ARRAYS_DIR_RE.fullmatch(n)
        and isinstance(t, str) and _TRASH_TOKEN_RE.fullmatch(t)
    }


def _parse_generation_owner_tokens(raw: bytes | None) -> dict[str, str]:
    """Read exact writer-created generation markers from one published manifest."""
    if raw is None:
        return {}
    try:
        meta = json.loads(raw.decode("utf-8"))
    except ValueError:
        return {}
    entries = meta.get("generation_owner_tokens") if isinstance(meta, dict) else None
    if not isinstance(entries, dict):
        return {}
    return {
        name: token for name, token in sorted(entries.items())
        if isinstance(name, str) and _V3_ARRAYS_DIR_RE.fullmatch(name)
        and isinstance(token, str) and _TRASH_TOKEN_RE.fullmatch(token)
    }


def _trash_source_arrays_name(trash_name: str) -> str | None:
    """Return the exact source generation named by a writer-minted trash ticket."""
    if _V3_TRASH_ARRAYS_DIR_RE.fullmatch(trash_name) is None:
        return None
    source, separator, nonce = trash_name[len(".trash_"):].rpartition("_")
    if separator and re.fullmatch(r"[0-9a-f]{8}", nonce, re.ASCII) and _V3_ARRAYS_DIR_RE.fullmatch(source):
        return source
    return None


def _write_owner_marker(directory: Path, marker_name: str, token: str) -> bool:
    """Create a fresh owner marker holding `token` inside `directory`; False if any entry (a file,
    link, or hard link to another file) already occupies the marker name, which is never overwritten.
    A marker this call created but failed to fill is unlinked, so no partial marker blocks rmdir."""
    if _TRASH_TOKEN_RE.fullmatch(token) is None:
        return False
    marker = directory / marker_name
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    created = False
    try:
        if _is_link_or_junction(marker):
            return False
        fd = os.open(marker, flags, 0o600)
        created = True  # only now is `marker` ours: an O_EXCL failure never unlinks a prior entry
        try:
            fh = os.fdopen(fd, "wb")
        except BaseException:
            with contextlib.suppress(OSError):
                os.close(fd)
            raise
        with fh:
            fh.write(token.encode("utf-8"))
            fh.flush()
            os.fsync(fh.fileno())
    except OSError:
        if created:
            with contextlib.suppress(OSError):
                os.unlink(marker)
        return False
    return True


def _write_trash_owner(directory: Path, token: str) -> bool:
    return _write_owner_marker(directory, _TRASH_OWNER_MARKER, token)


def _arrays_owner_token(directory: Path) -> str | None:
    """Read an exact generation identity marker without following a link or junction."""
    marker = directory / _ARRAYS_OWNER_MARKER
    try:
        if (_is_link_or_junction(directory) or not directory.is_dir()
                or _is_link_or_junction(marker) or not marker.is_file()):
            return None
        raw = marker.read_bytes()
    except OSError:
        return None
    try:
        token = raw.decode("ascii")
    except UnicodeDecodeError:
        return None
    return token if _TRASH_TOKEN_RE.fullmatch(token) else None


def _arrays_has_owner_token(directory: Path, expected_token: str | None) -> bool:
    return (isinstance(expected_token, str) and _TRASH_TOKEN_RE.fullmatch(expected_token) is not None
            and _arrays_owner_token(directory) == expected_token)


def _trash_has_owner_token(trash: Path, expected_token: str) -> bool:
    """True iff `trash` holds a regular, non-link owner marker whose exact content is the token."""
    marker = trash / _TRASH_OWNER_MARKER
    try:
        if _is_link_or_junction(marker) or not marker.is_file():
            return False
        return marker.read_bytes() == expected_token.encode("utf-8")
    except OSError:
        return False


def _purge_dir_entries(directory: Path, *, keep: str | set[str] | None = None) -> bool:
    """Delete every entry under `directory` except `keep`, removing links/junctions themselves and
    never following them. True iff nothing but `keep` remains."""
    keep_names = ({keep} if isinstance(keep, str) else (set(keep) if keep is not None else set()))
    try:
        entries = list(os.scandir(directory))
    except OSError:
        return False
    clean = True
    for entry in entries:
        if entry.name in keep_names:
            continue
        p = Path(entry.path)
        try:
            if not _is_link_or_junction(p) and entry.is_dir(follow_symlinks=False):
                if _purge_dir_entries(p):
                    os.rmdir(p)
                else:
                    clean = False
            else:
                os.unlink(p)
        except OSError:
            clean = False
    return clean


def _remove_owned_trash(
    trash: Path, expected_token: str, *, source_name: str | None = None,
    expected_generation_token: str | None = None,
) -> bool:
    """Delete an owned trash directory without trusting its outer marker alone.

    For new generations the exact moved child must retain its generation marker. That marker is
    kept until every other child entry is gone, so a partial delete remains attributable on retry.
    Legacy trash without a generation token can be removed only after its source child is absent.
    Unexpected siblings or a replaced child fail closed.
    """
    try:
        if _is_link_or_junction(trash) or not trash.is_dir():
            return False
    except OSError:
        return False
    if not _trash_has_owner_token(trash, expected_token):
        return False
    ticket_source = _trash_source_arrays_name(trash.name)
    if source_name is None:
        source_name = ticket_source
    elif source_name != ticket_source:
        return False
    if source_name is None:
        return False
    child = trash / source_name
    try:
        entries = list(os.scandir(trash))
    except OSError:
        return False
    if any(entry.name not in (source_name, _TRASH_OWNER_MARKER) for entry in entries):
        return False
    if os.path.lexists(child):
        if not _arrays_has_owner_token(child, expected_generation_token):
            return False
        if not _purge_dir_entries(child, keep=_ARRAYS_OWNER_MARKER):
            return False
        if not _arrays_has_owner_token(child, expected_generation_token):
            return False
        try:
            child_stat = child.stat()
            child_identity = (child_stat.st_dev, child_stat.st_ino) if child_stat.st_ino else None
        except OSError:
            child_identity = None
        try:
            os.unlink(child / _ARRAYS_OWNER_MARKER)
            os.rmdir(child)
        except OSError:
            # Restore the marker only if this is still the exact emptied directory we inspected.
            if child_identity is not None:
                with contextlib.suppress(OSError):
                    current_stat = child.stat()
                    with os.scandir(child) as entries:
                        child_empty = not any(entries)
                    if (not _is_link_or_junction(child)
                            and (current_stat.st_dev, current_stat.st_ino) == child_identity
                            and child_empty):
                        _write_owner_marker(child, _ARRAYS_OWNER_MARKER, expected_generation_token)
            return False
    try:
        if any(e.name != _TRASH_OWNER_MARKER for e in os.scandir(trash)):
            return False
        trash_stat = trash.stat()
        trash_identity = (trash_stat.st_dev, trash_stat.st_ino) if trash_stat.st_ino else None
        os.unlink(trash / _TRASH_OWNER_MARKER)
    except OSError:
        return False
    try:
        os.rmdir(trash)
    except OSError:
        # Restore only on the exact emptied outer directory inspected above. A replacement or
        # late sibling remains unowned and is never swept by a later retry.
        if trash_identity is not None:
            with contextlib.suppress(OSError):
                current_stat = trash.stat()
                with os.scandir(trash) as entries:
                    trash_empty = not any(entries)
                if (not _is_link_or_junction(trash)
                        and (current_stat.st_dev, current_stat.st_ino) == trash_identity
                        and trash_empty):
                    _write_trash_owner(trash, expected_token)
        return False
    return True


def validate_manifest_format_and_tokenizer(meta: Any) -> tuple[str, int]:
    """`(format, tokenizer_version)` of one parsed manifest, checked BEFORE any column is opened.

    A keyless manifest is FORMAT_V1. FORMAT_V1 / FORMAT_V2 pin tokenizer v1 (`tokenizer_version`
    absent or exactly int 1); FORMAT_V3 requires exactly int 2 or 3. A non-dict manifest, a
    non-string or unknown format, a non-int (bool included) tokenizer_version, or any other pair
    raises ValueError (fail closed)."""
    if not isinstance(meta, dict):
        raise ValueError("manifest is not a JSON object")
    fmt = meta.get("format", FORMAT_V1)
    if not isinstance(fmt, str) or fmt not in _FORMAT_TOKENIZERS:
        raise ValueError(f"unsupported manifest format {fmt!r}")
    allowed = _FORMAT_TOKENIZERS[fmt]
    if fmt in _INT8_FORMATS:
        if meta.get("dense_storage") != "int8":
            raise ValueError(f"{fmt} manifest requires dense_storage 'int8' (got {meta.get('dense_storage')!r})")
        adir = meta.get("arrays_dir")
        if not isinstance(adir, str) or _V3_ARRAYS_DIR_RE.fullmatch(adir) is None:
            raise ValueError(f"{fmt} manifest arrays_dir is not a writer-minted column set")
    elif fmt == FORMAT_V6_ACTIVE_DENSE:
        if meta.get("dense_layout") != _ACTIVE_DENSE_LAYOUT:
            raise ValueError(
                f"{fmt} manifest requires dense_layout {_ACTIVE_DENSE_LAYOUT!r}"
            )
        if "dense_storage" in meta:
            raise ValueError(f"{fmt} manifest cannot carry dense_storage")
        spec = meta.get("active_dense_rows")
        if not isinstance(spec, dict):
            raise ValueError(f"{fmt} manifest is missing active_dense_rows")
        if type(spec.get("schema")) is not int or spec["schema"] != _ACTIVE_DENSE_SCHEMA:
            raise ValueError(f"{fmt} active_dense_rows has an unsupported schema")
        for key in ("rows", "dim"):
            if type(spec.get(key)) is not int or spec[key] < 0:
                raise ValueError(f"{fmt} active_dense_rows.{key} must be a non-negative int")
        if spec.get("dtype") != "float32":
            raise ValueError(f"{fmt} active_dense_rows requires dtype 'float32'")
        if type(meta.get("n_active")) is not int or spec["rows"] != meta["n_active"]:
            raise ValueError(f"{fmt} active_dense_rows count must match n_active")
        if type(meta.get("dim")) is not int or spec["dim"] != meta["dim"]:
            raise ValueError(f"{fmt} active_dense_rows dimension must match dim")
        for key in ("unit_ids_sha256", "raw_x_sha256", "z_epoch_sha256"):
            value = spec.get(key)
            if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value, re.ASCII) is None:
                raise ValueError(f"{fmt} active_dense_rows.{key} must be a lowercase SHA-256 digest")
    elif "dense_storage" in meta:
        raise ValueError(f"manifest format {fmt!r} cannot carry dense_storage {meta['dense_storage']!r}")
    if fmt != FORMAT_V6_ACTIVE_DENSE and "dense_layout" in meta:
        raise ValueError(f"manifest format {fmt!r} cannot carry dense_layout")
    if fmt != FORMAT_V6_ACTIVE_DENSE and "active_dense_rows" in meta:
        raise ValueError(f"manifest format {fmt!r} cannot carry active_dense_rows")
    if fmt in _DERIVED_FORMATS:
        if not isinstance(meta.get("derived_units"), dict) or type(meta.get("include_containers")) is not bool:
            raise ValueError(f"{fmt} manifest requires a derived_units sidecar spec and a bool include_containers")
    elif "derived_units" in meta:
        raise ValueError(f"manifest format {fmt!r} cannot carry derived container metadata")
    elif "include_containers" in meta and (meta["include_containers"] is not True
                                           or meta.get("tokenizer_version") != TOKENIZER_VERSION_V3):
        # A raw generation may persist an ON policy (text-only so far) and nothing else.
        raise ValueError(f"manifest format {fmt!r} carries an invalid include_containers policy")
    if "tokenizer_version" not in meta:
        if fmt in _MINTED_ARRAYS_FORMATS:
            raise ValueError(f"{fmt} manifest is missing tokenizer_version")
        _check_arrays_dir_name(fmt, meta)
        return fmt, allowed[0]
    tv = meta["tokenizer_version"]
    if type(tv) is not int or tv not in allowed:
        raise ValueError(f"manifest format {fmt!r} cannot carry tokenizer_version {tv!r}")
    _check_arrays_dir_name(fmt, meta)
    return fmt, tv


def _check_arrays_dir_name(fmt: str, meta: Mapping[str, Any]) -> None:
    """A present FORMAT_V2 / FORMAT_V3 `arrays_dir` must be ONE plain directory name under the atlas
    root: no slash or backslash separator, no `..` / `.`, no drive or absolute spelling (ValueError)."""
    if fmt not in (FORMAT_V2, *_MINTED_ARRAYS_FORMATS) or "arrays_dir" not in meta:
        return
    name = meta["arrays_dir"]
    if not isinstance(name, str):
        raise ValueError(f"manifest arrays_dir {name!r} is not a string")
    if (
        "/" in name or "\\" in name or ":" in name or ".." in name or name.strip() in ("", ".")
        or os.path.isabs(name) or "\x00" in name
    ):
        raise ValueError(f"manifest arrays_dir {name!r} escapes the atlas directory")


_MMAP_MIN_BYTES = 1 << 16
_DERIVED_SIDECAR_SCHEMA = 1
# Derived generations persist an independent per-unit variant column (0 = raw, 1 = derived) covering
# EVERY append-only row (active AND retired); the sidecar's uid set must equal its 1-rows exactly.
_UNIT_KIND_COLUMN = "unit_kind"
_UNIT_KIND_RAW, _UNIT_KIND_DERIVED = 0, 1


def _sum_rows_f64(
    X: np.ndarray,
    row_ids: Sequence[int] | np.ndarray | None = None,
    chunk_size: int = 4096,
) -> np.ndarray:
    """Sum selected rows with float64 accumulation and bounded temporary storage."""
    total = np.zeros(X.shape[1], dtype=np.float64)
    n_rows = X.shape[0] if row_ids is None else len(row_ids)
    for start in range(0, n_rows, chunk_size):
        stop = min(start + chunk_size, n_rows)
        rows = X[start:stop] if row_ids is None else X[np.asarray(row_ids[start:stop], dtype=np.int64)]
        total += np.sum(rows, axis=0, dtype=np.float64)
        del rows  # a decoded block never coexists with its successor
    return total


def _array_sha256(array: np.ndarray) -> str:
    """Hash a contiguous array's raw data without a second full-size byte copy."""
    contiguous = np.ascontiguousarray(array)
    if contiguous.nbytes == 0:
        return hashlib.sha256(b"").hexdigest()
    return hashlib.sha256(memoryview(contiguous).cast("B")).hexdigest()


_DENSE_BLOCK_ROWS = 4096  # packed active dense rows gathered, hashed, written or scattered per block


def _admit_dense_host_bytes(nbytes: int, label: str) -> None:
    """Fail closed (MemoryError) BEFORE a dense FP32 host allocation of `nbytes` using ram_guard's adaptive
    host-RAM reserve and ceiling (e.g., 1 GiB reserve on an 8 GiB laptop, overridable via ATLAS_RAM_RESERVE_GIB)."""
    if nbytes <= 0:
        return
    from .ram_guard import admit_host_ram_allocation

    try:
        admit_host_ram_allocation(nbytes, label)
    except Exception as e:
        raise MemoryError(str(e)) from e


# Peak bytes per matrix cell of one rotation row block (FP64 decode + validation / centering / quantization
# temporaries).
_ROTATE_BLOCK_CELL_BYTES = 40  # worst case: `center_matrix`'s fallback when every INT8 row is degenerate
# Per-row vectors and containers: offsets, id lists, norms / masks and signature holders of one rotated row.
_ROTATE_ROW_BYTES = 768
_ACTIVE_SCAN_ROWS = 65536  # rows per bounded scan block
# Reuse lookup: per staged unit, its key row, the key's index entry and its hit; per scanned table row, the key
# prefix, its probe positions and values, and the matching row / unit ids.
_REUSE_UNIT_BYTES = 320
_REUSE_SCAN_ROW_BYTES = 40
# Dense graph retrieval: target rows per batch, candidate columns per block (FP32 storage; INT8 decodes
# `_DECODE_CHUNK_ROWS`), bytes per score cell (FP32 scores, their negation, int64 partition indices), per
# decoded INT8 candidate cell, per query-batch cell, and per retained / merged top-k entry.
_EDGE_BATCH_ROWS = 256
_EDGE_COL_BLOCK = 65536
_EDGE_SCORE_CELL_BYTES = 16
_EDGE_DECODE_CELL_BYTES = 12
_EDGE_QUERY_CELL_BYTES = 12
_EDGE_TOPK_BYTES = 96
# Exact boundary refinement: extra FP32 candidates kept past the cutoff, pairs scored per FP64 block, and bytes per
# cell of such a block (its FP32 gather or decode, its FP64 copy).
_EDGE_TIE_SLACK = 16
_EDGE_PAIR_ROWS = 256
_EDGE_PAIR_CELL_BYTES = 24


def _rotation_dense_peak_bytes(
    n: int, dim: int, *, detach: int, n_total: int | None = None, graph_topk: int = 0, q8: bool = False,
) -> int:
    """Peak incremental dense host bytes of an epoch rotation over `n` active of `n_total` rows.

    `detach` is every column copied or rebuilt beside its predecessor. On top of it (and the retained active row ids)
    the phases run one after another, so the peak is the larger of the streamed row blocks and dense graph retrieval
    (`graph_topk` = 0 disables it). The sparse lexical structures (postings, signatures, CSR scores) scale with the
    text, not with the dense columns, and are not part of this."""
    n_total = n if n_total is None else n_total
    active_idx_bytes = n * np.dtype(np.intp).itemsize  # `active_arr`, resident through every phase
    base = (detach + active_idx_bytes + n_total * _ROTATE_ROW_BYTES + dim * _EPOCH_VECTOR_CELL_BYTES
            + _DENSE_RELOAD_OVERHEAD_BYTES)
    peak = min(n, _DECODE_CHUNK_ROWS) * dim * _ROTATE_BLOCK_CELL_BYTES
    if graph_topk and n > 1:
        peak = max(peak, _graph_dense_peak_bytes(n, dim, n_total=n_total, topk=graph_topk, q8=q8))
    return base + peak


def _graph_dense_peak_bytes(
    n: int, dim: int, *, n_total: int, topk: int, q8: bool, targets: int | None = None,
) -> int:
    """Dense graph retrieval over `n` active of `n_total` rows: the packed serving view and one query batch.
    `targets` bounds a read of that many rows over a view that is already resident (the workspace alone)."""
    rows, cols = min(n, _EDGE_BATCH_ROWS), min(n, _DECODE_CHUNK_ROWS if q8 else _EDGE_COL_BLOCK)
    topk = topk + _EDGE_TIE_SLACK if topk > 0 else 0
    view = n * (dim + 4 if q8 else dim * 4) + n * 12 + n_total * 4  # packed active rows + id maps
    if targets is not None:
        rows, view = min(rows, targets), 0
    return (view + rows * cols * _EDGE_SCORE_CELL_BYTES + (cols * dim * _EDGE_DECODE_CELL_BYTES if q8 else 0)
            + rows * (dim * _EDGE_QUERY_CELL_BYTES + min(topk, n) * _EDGE_TOPK_BYTES)
            + min(cols, _EDGE_PAIR_ROWS) * dim * _EDGE_PAIR_CELL_BYTES)


# Unit-level columns `_append_unit` grows one row at a time (name, fill), and the CSR offset columns.
_UNIT_COLUMN_FILLS = (
    ("_active", False), ("_X", 0), ("_Zb", 0), ("_X_inv", 0), ("_Zb_inv", 0), ("_p_src", 0), ("_p_ver", 0),
    ("_p_b0", 0), ("_p_b1", 0), ("_p_lstart", 0), ("_p_lend", 0), ("_p_sha", b""), ("_p_epoch", 0), ("_p_dv", 0),
    ("_adj_dst", -1), ("_adj_w", 0), ("_adj_len", 0),
)
_UNIT_OFFSET_COLUMNS = ("_mv_off", "_sig_off", "_tok_off")
_MIN_COLUMN_ROWS = 16  # `_grow`'s smallest capacity
# Unit staging, per matrix cell: `quantize_multivec` temporaries of one unit; routing rows beside their FP32
# normalization, and beside `quantize_unit_int8` of the result. Per staged unit: the quantized pair's array
# headers, tuples and index entries.
_STAGE_MV_CELL_BYTES = 20
_STAGE_NORM_CELL_BYTES = 16
_STAGE_NORM_Q8_CELL_BYTES = 48
_STAGE_ROW_BYTES = 512
# Maintenance ingest: id lists, reuse keys and set / dict slots per table row; the reverse edge scan per base cell; one delta-overlay edge.
_INGEST_TABLE_ROW_BYTES = 160
_INCOMING_CELL_BYTES = 32
_DELTA_EDGE_BYTES = 128
# Incremental graph invalidation: per vocabulary term its recorded posting length and changed mark; the vocabulary
# rows of one scanned block and, per row, its mask, id and boxed list entry; per unit row of a reverse edge scan its
# hit mask, id and boxed list entry; per unit row of a repair scan its mask, ids and the carried batch; per signature
# entry of a scanned owner block its hit mask, hit offset and owner row; and the first candidate block of the
# reverse dense screen (most rows exclude an addition within a few hundred candidates; the block then doubles).
_CHANGED_TERM_BYTES = 8
_TERM_SCAN_ROWS = 4096
_TERM_SCAN_BYTES = 64
_INCOMING_ROW_BYTES = 64
_REPAIR_SCAN_BYTES = 32
_OWNER_CELL_BYTES = 40
_SCREEN_FIRST_BLOCK = 512
# Provenance, which grows with the observed sources (0-byte ones included) and not with the units: one new or
# rewritten census entry with its staging; one entry's slots in the copied census and line-digest tables; one
# copied retirement record.
_CENSUS_ENTRY_BYTES = 1024
_CENSUS_SLOT_BYTES = 128
_RETIRED_ROW_BYTES = 96
_FREEZE_OVERHEAD_BYTES = 4096  # a frozen view's object, lock, array header and small sets
# Epoch vectors, which grow with the dimension and not with the rows: a snapshot's FP32 center and FP64 live sum,
# plus one FP64 running total and one FP64 partial sum while a center or live sum is being replaced.
_EPOCH_VECTOR_CELL_BYTES = 28


def _dense_row_bytes(n: int, dim: int, q8: bool) -> int:
    """`n` stored dense rows: FP32, or INT8 codes with their FP32 inverse norms."""
    return n * (dim + 4 if q8 else dim * 4)


def _staging_encode_peak_bytes(
    n_units: int, n_misses: int, dim: int, *, max_subspans: int, q8: bool, hit_subspans: int = 0, commit: int = 0,
    provenance: int = 0,
) -> int:
    """Peak incremental dense host bytes of staging `n_units` units, `n_misses` of them freshly encoded.

    The staged raw rows and quantized multivectors (int8 codes + FP16 scales) are held throughout. On top of them the
    phases run one after another, so the peak is the largest of: one encoder chunk (FP32 routing and sub-span rows,
    one unit being quantized); normalizing that chunk into the staged rows; centering ALL staged rows (reused ones
    included) in chunks beside their centered twin; and `commit`, the caller's peak from there on beyond the held
    arrays, its own epoch vectors included. `provenance` bytes (census tables) are added to every phase. Zero units
    still stage minimum-capacity arrays and initialize the epoch vectors, so an admission is never empty. The encoder's internal workspace, the unit texts and the sparse lexical
    structures are not part of this. Chunks follow `_DECODE_CHUNK_ROWS` at call time."""
    raw = _dense_row_bytes(max(n_units, _MIN_COLUMN_ROWS), dim, q8)
    held = (raw + max(n_misses * max_subspans + hit_subspans, _MIN_COLUMN_ROWS) * (dim + 2)
            + n_units * _STAGE_ROW_BYTES + _DENSE_RELOAD_OVERHEAD_BYTES + provenance)
    enc_chunk, cen_chunk = min(n_misses, _DECODE_CHUNK_ROWS), min(n_units, _DECODE_CHUNK_ROWS)
    encode = enc_chunk * dim * 4 * (1 + max_subspans)
    if enc_chunk:
        encode += max_subspans * dim * _STAGE_MV_CELL_BYTES
    normalize = enc_chunk * dim * (_STAGE_NORM_Q8_CELL_BYTES if q8 else _STAGE_NORM_CELL_BYTES)
    center = raw + cen_chunk * dim * _ROTATE_BLOCK_CELL_BYTES
    return held + max(dim * _EPOCH_VECTOR_CELL_BYTES + max(encode, normalize, center), commit)


class _StagedMultivecs:
    """Quantized multivectors of `n` units, written once each in unit order straight into the flat CSR columns
    (codes, scales, offsets) a fresh snapshot adopts without a copy. `rows` bounds their total sub-span count."""

    def __init__(self, n: int, dim: int, rows: int) -> None:
        rows = max(rows, _MIN_COLUMN_ROWS)
        self.q = np.zeros((rows, dim), dtype=np.int8)
        self.s = np.zeros(rows, dtype=np.float16)
        self.off = np.zeros(max(n + 1, _MIN_COLUMN_ROWS), dtype=np.int64)
        self._n = 0

    def __len__(self) -> int:
        return self._n

    def __setitem__(self, i: int, pair: tuple[np.ndarray, np.ndarray]) -> None:
        if i != self._n:
            raise IndexError(f"multivectors must be staged in unit order (got {i}, expected {self._n})")
        a = int(self.off[i])
        b = a + pair[0].shape[0]
        self.q[a:b], self.s[a:b] = pair
        self.off[i + 1] = b
        self._n = i + 1

    def __getitem__(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        a, b = int(self.off[i]), int(self.off[i + 1])
        return self.q[a:b], self.s[a:b]

    def trim(self) -> None:
        """Give the unused tail of the sub-span bound back, in place. Call before any row is viewed."""
        rows = max(int(self.off[self._n]), _MIN_COLUMN_ROWS)
        self.q.resize((rows, self.q.shape[1]), refcheck=False)
        self.s.resize(rows, refcheck=False)


def _encode_units_chunked(
    encoder: Encoder, texts: Sequence[str], *, max_subspans: int, dim: int, X: np.ndarray, X_inv: np.ndarray | None,
    mv_out: list[Any] | _StagedMultivecs, rows: np.ndarray | None = None,
) -> None:
    """Encode `texts` in `_DECODE_CHUNK_ROWS` chunks into caller-owned staging: text `i` fills row `rows[i]`
    (default `i`) of `X` (FP32, or INT8 codes paired with `X_inv`) and `mv_out`.

    A multivector may alias its routing row (`_encode_units_with` returns `routing[i:i+1]`), so every chunk is
    validated, then its multivectors are quantized, and only then is routing normalized, out of place. No chunk array
    outlives its iteration, and no texts means no encoder call. The caller owns the batch-size / recipe bracket around
    the whole call."""
    for a in range(0, len(texts), _DECODE_CHUNK_ROWS):
        chunk = list(texts[a : a + _DECODE_CHUNK_ROWS])
        m = len(chunk)
        routing, multivecs = encoder.encode_units(chunk, max_subspans=max_subspans)
        if len(routing) != m or len(multivecs) != m:
            raise ValueError("encoder returned mismatched unit vector counts")
        routing = np.asarray(routing, dtype=np.float32)
        if routing.shape != (m, dim):
            raise ValueError(f"encoder returned routing vectors of shape {routing.shape}, expected {(m, dim)}")
        for shape in map(np.shape, multivecs):
            if len(shape) != 2 or not 1 <= shape[0] <= max_subspans or shape[1] != dim:
                raise ValueError(f"encoder returned a multivector of shape {shape}, expected "
                                 f"[1..{max_subspans}, {dim}]")
        sel = np.arange(a, a + m) if rows is None else rows[a : a + m]
        for j, i in enumerate(sel.tolist()):
            mv_out[i] = quantize_multivec(multivecs[j])
        del multivecs
        norms = np.maximum(np.linalg.norm(routing, axis=1, keepdims=True), 1e-12)
        x = (routing / norms).astype(np.float32, copy=False)
        del routing
        if X_inv is None:
            X[sel] = x
        else:
            X[sel], X_inv[sel] = quantize_unit_int8(x)
        del x


def _sum_rows_f64_streamed(rows: "_ActiveRawRows") -> np.ndarray:
    """`_sum_rows_f64` of the materialized FP64 rows, bit for bit, decoding `_DECODE_CHUNK_ROWS` at a time: its
    4096-row partial sums are folded row by row, so the result does not depend on the decode chunk."""
    n = rows.shape[0]
    total = np.zeros(rows.shape[1], dtype=np.float64)
    for g in range(0, n, 4096):
        stop, part = min(g + 4096, n), None
        for a in range(g, stop, _DECODE_CHUNK_ROWS):
            part = _fold_rows(rows[a : min(a + _DECODE_CHUNK_ROWS, stop)], part)
        total += part
    return total


def _fold_rows(block: np.ndarray, total: np.ndarray | None) -> np.ndarray:
    """Continue a row-by-row axis-0 sum over a PRIVATE `block` (its first row is overwritten): folding
    consecutive blocks adds the rows in the same order as one full-matrix sum."""
    if total is not None:
        block[0] += total
    return np.add.reduce(block, axis=0)


class _ActiveRawRows:
    """Row-sliceable view of a snapshot's canonical raw rows `uids` (FP64 X_hat for INT8 storage, FP32 rows
    otherwise): each slice is gathered / decoded on demand, so an epoch fit never holds the full matrix."""

    def __init__(self, snap: "AtlasSnapshot", uids: np.ndarray) -> None:
        self.snap, self.uids = snap, uids
        self.shape = (int(uids.shape[0]), int(snap.dim))
        self.dtype = np.dtype(np.float64 if snap._is_q8 else np.float32)

    def __getitem__(self, rows: slice) -> np.ndarray:
        return self.snap._decode_x_rows(self.uids[rows], dtype=self.dtype)

    def mean(self, axis: int = 0) -> np.ndarray:
        """`ndarray.mean(axis=0)` in the rows' own dtype, one block at a time."""
        if axis != 0:
            raise ValueError("_ActiveRawRows.mean supports axis=0 only")
        total: np.ndarray | None = None
        for a in range(0, self.shape[0], _DECODE_CHUNK_ROWS):
            total = _fold_rows(self[a : a + _DECODE_CHUNK_ROWS], total)
        assert total is not None
        return (total / self.shape[0]).astype(self.dtype, copy=False)


class _StagedQ8Rows:
    """Row-sliceable FP64 X_hat view of staged INT8 codes and inverse norms, decoded per slice."""

    def __init__(self, codes: np.ndarray, inv: np.ndarray) -> None:
        self.codes, self.inv, self.shape = codes, inv, codes.shape

    def __getitem__(self, rows: slice) -> np.ndarray:
        return dequantize_unit_int8(self.codes[rows], self.inv[rows], dtype=np.float64)


class _PackedDenseRows:
    """Active rows `src[uids]` of a float32 [N, dim] matrix, gathered _DENSE_BLOCK_ROWS at a time (never one
    full packed copy). `digest()` checks finiteness and hashes the packed bytes (equal to _array_sha256 of
    the materialized pack); `write_npy()` streams np.save's exact .npy bytes and re-verifies that digest,
    failing closed if the rows changed in between."""

    def __init__(self, src: np.ndarray, uids: np.ndarray) -> None:
        self.src, self.uids = src, uids
        self.shape = (int(uids.shape[0]), int(src.shape[1]))
        self.sha256: str | None = None

    def _blocks(self) -> Iterator[np.ndarray]:
        for s in range(0, self.shape[0], _DENSE_BLOCK_ROWS):
            yield np.ascontiguousarray(self.src[self.uids[s:s + _DENSE_BLOCK_ROWS]], dtype=np.float32)

    def digest(self) -> str:
        h = hashlib.sha256()
        for blk in self._blocks():
            if not np.all(np.isfinite(blk)):
                raise ValueError("active-only dense packing requires finite active FP32 rows")
            h.update(memoryview(blk).cast("B"))
        self.sha256 = h.hexdigest()
        return self.sha256

    def write_npy(self, fh: Any) -> None:
        np.lib.format.write_array_header_1_0(fh, {
            "descr": np.lib.format.dtype_to_descr(np.dtype(np.float32)),
            "fortran_order": False, "shape": self.shape,
        })
        h = hashlib.sha256()
        for blk in self._blocks():
            buf = memoryview(blk).cast("B")
            h.update(buf)
            fh.write(buf)
        if self.sha256 is None or h.hexdigest() != self.sha256:
            raise ValueError("active dense rows changed between digest and write (fail-closed)")


_NPY_MAX_HEADER_BYTES = 65536  # np.save headers are < 4 KiB; anything near this bound is malformed


_DENSE_RELOAD_OVERHEAD_BYTES = 64 * 1024  # array headers, hash states, iterator scratch (measured ~2-4 KiB)


def _active_dense_reload_peak_bytes(n: int, block: int, dim: int) -> int:
    """Peak host bytes of the active-only dense reload: two FP32 [n, dim] destinations, two reused FP32
    [block, dim] read buffers, one bounded int64 UID-sidecar buffer (summed conservatively though its lifetime is
    separate), the in-loop FP64 [dim] live-row sum, the FP64 [dim] block-sum reduction output that coexists with it,
    the larger of two per-block transients (bool [block, dim] finiteness mask or a worst-case FP64 [block, dim]
    cast for the block sum; never live together), and a fixed object overhead."""
    return (2 * n * dim * 4 + 2 * block * dim * 4 + block * 8 + 2 * dim * 8
            + max(block * dim, block * dim * 8)
            + _DENSE_RELOAD_OVERHEAD_BYTES)


def _open_npy_header(fh: Any, name: str) -> tuple[tuple[int, ...], bool, np.dtype]:
    """Read a bounded NPY header and return (shape, fortran_order, dtype), leaving `fh` at array data."""
    version = np.lib.format.read_magic(fh)
    spec = {(1, 0): ("<H", np.lib.format.read_array_header_1_0),
            (2, 0): ("<I", np.lib.format.read_array_header_2_0)}.get(version)
    if spec is None:
        raise ValueError(f"{name} has unsupported .npy version {version} (fail-closed)")
    len_fmt, read_header = spec
    # Bound the declared header length BEFORE numpy reads (and allocates) it: a crafted length must fail closed.
    len_size = struct.calcsize(len_fmt)
    raw_len = fh.read(len_size)
    if len(raw_len) != len_size:
        raise ValueError(f"{name} has a truncated .npy header (fail-closed)")
    header_len = struct.unpack(len_fmt, raw_len)[0]
    if header_len > _NPY_MAX_HEADER_BYTES:
        raise ValueError(f"{name} declares a {header_len}-byte .npy header > {_NPY_MAX_HEADER_BYTES} (fail-closed)")
    fh.seek(-len_size, 1)
    shape, fortran_order, dtype = read_header(fh)
    return tuple(shape), bool(fortran_order), dtype


def _open_npy_rows(fh: Any, name: str, rows: int, dim: int) -> None:
    """Read and validate a C-ordered float32 [rows, dim] .npy header, leaving `fh` at the row data."""
    shape, fortran_order, dtype = _open_npy_header(fh, name)
    if dtype != np.float32 or tuple(shape) != (rows, dim) or fortran_order:
        raise ValueError(f"{name} must be float32 of shape ({rows}, {dim}) (got {dtype} {tuple(shape)}"
                         f"{', fortran order' if fortran_order else ''})")


def _open_npy_int64_vector(fh: Any, name: str, count: int) -> None:
    """Read and validate a C-ordered int64 [count] .npy header before any payload allocation/read."""
    shape, fortran_order, dtype = _open_npy_header(fh, name)
    if dtype != np.int64 or shape != (count,) or fortran_order:
        raise ValueError(f"{name} must be int64 of shape ({count},) (got {dtype} {shape}"
                         f"{', fortran order' if fortran_order else ''})")


def _read_npy_rows_into(fh: Any, name: str, out: np.ndarray) -> np.ndarray:
    """Fill the C-contiguous float32 view `out` from `fh` in place (no allocation); fail closed on truncation."""
    if out.nbytes and fh.readinto(memoryview(out).cast("B")) != out.nbytes:
        raise ValueError(f"{name} is truncated (fail-closed)")
    return out


def _read_npy_int64_into(fh: Any, name: str, out: np.ndarray) -> np.ndarray:
    """Fill an int64 vector view from `fh` in place; fail closed on truncation."""
    if out.nbytes and fh.readinto(memoryview(out).cast("B")) != out.nbytes:
        raise ValueError(f"{name} is truncated (fail-closed)")
    return out


def _reject_npy_trailing_bytes(fh: Any, name: str) -> None:
    if fh.read(1):
        raise ValueError(f"{name} has unexpected trailing bytes (fail-closed)")


_NO_REPAIR = (np.zeros(0, dtype=np.bool_), np.zeros(0, dtype=np.int32))  # a commit without incremental graph work


def _select_topk_row_tiebreak(
    scores: np.ndarray,
    col_ids: np.ndarray,
    k: int,
    *,
    _phase_stats: dict[str, Any] | None = None,
    _phase_name: str = "selection",
    _final_output: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Return top-k columns, resolving cutoff ties by ascending column index."""
    # Partition ascending at -k instead of negating the full score block (avoids a full matrix copy).
    local_idx = np.argpartition(scores, -k, axis=1)[:, -k:].copy()
    selected_scores = np.take_along_axis(scores, local_idx, axis=1)
    selected_cols = np.take_along_axis(col_ids, local_idx, axis=1)
    kth_values = np.min(selected_scores, axis=1)
    tie_rows = np.flatnonzero(
        np.sum(scores >= kth_values[:, None], axis=1) > k
    )
    if _phase_stats is not None:
        prefix = f"{_phase_name}_"
        _phase_stats[prefix + "selector_calls"] = int(
            _phase_stats.get(prefix + "selector_calls", 0)
        ) + 1
        _phase_stats[prefix + "selector_rows"] = int(
            _phase_stats.get(prefix + "selector_rows", 0)
        ) + int(scores.shape[0])
        _phase_stats[prefix + "cutoff_tied_rows"] = int(
            _phase_stats.get(prefix + "cutoff_tied_rows", 0)
        ) + int(tie_rows.size)
        histogram = _phase_stats.setdefault(prefix + "cutoff_tie_size_histogram", {})
        if not isinstance(histogram, dict):  # defensive for profiler callers
            raise TypeError("top-k cutoff tie histogram must be a dict")
        if _final_output:
            _phase_stats["final_output_selector_calls"] = int(
                _phase_stats.get("final_output_selector_calls", 0)
            ) + 1
            _phase_stats["final_output_selector_rows"] = int(
                _phase_stats.get("final_output_selector_rows", 0)
            ) + int(scores.shape[0])
            _phase_stats["final_output_cutoff_tied_rows"] = int(
                _phase_stats.get("final_output_cutoff_tied_rows", 0)
            ) + int(tie_rows.size)
            final_histogram = _phase_stats.setdefault(
                "final_output_cutoff_tie_size_histogram", {}
            )
            if not isinstance(final_histogram, dict):
                raise TypeError("final top-k cutoff tie histogram must be a dict")
        tie_profile_started = time.perf_counter()
        tie_sizes: list[tuple[int, int]] = []
        for row in tie_rows:
            tied = int(np.count_nonzero(scores[row] == kth_values[row]))
            selected_tied = int(np.count_nonzero(selected_scores[row] == kth_values[row]))
            tie_sizes.append((tied, max(0, tied - selected_tied)))
        for tied, _extra in tie_sizes:
            histogram[tied] = int(histogram.get(tied, 0)) + 1
        _phase_stats[prefix + "cutoff_tie_extra_entries"] = int(
            _phase_stats.get(prefix + "cutoff_tie_extra_entries", 0)
        ) + sum(extra for _tied, extra in tie_sizes)
        if _final_output:
            for tied, _extra in tie_sizes:
                final_histogram[tied] = int(final_histogram.get(tied, 0)) + 1
        _phase_stats["tie_stats_instrumentation_seconds"] = float(
            _phase_stats.get("tie_stats_instrumentation_seconds", 0.0)
        ) + time.perf_counter() - tie_profile_started
        sort_started = time.perf_counter()
        for row in tie_rows:
            order = np.lexsort((col_ids[row], -scores[row]))[:k]
            selected_cols[row] = col_ids[row, order]
            selected_scores[row] = scores[row, order]
        _phase_stats["cutoff_tie_lexsort_seconds"] = float(
            _phase_stats.get("cutoff_tie_lexsort_seconds", 0.0)
        ) + time.perf_counter() - sort_started
    else:
        for row in tie_rows:
            order = np.lexsort((col_ids[row], -scores[row]))[:k]
            selected_cols[row] = col_ids[row, order]
            selected_scores[row] = scores[row, order]
    return selected_cols, selected_scores


def _score_block(Q: np.ndarray, C: np.ndarray) -> np.ndarray:
    """Dot products of one query batch against one bounded candidate block (the reverse dense screen)."""
    return Q @ C.T


def _exact_dots(q: np.ndarray, Z: Any, cols: Any, block: int) -> np.ndarray:
    """FP64 dot products of `q` with rows `cols` of `Z`, gathered `block` rows at a time.

    FP32 products are exact in FP64 and every row is summed on its own in one fixed order, so a value depends
    only on its two vectors: never on which, or how many, rows are scored beside it."""
    out = np.empty(len(cols), dtype=np.float64)
    q64 = np.asarray(q, dtype=np.float64)
    for a in range(0, len(cols), block):
        rows = np.array(Z[cols[a:a + block]], dtype=np.float64, order="C")
        rows *= q64
        out[a:a + block] = rows.sum(axis=1)
    return out


def _dense_score_tolerance(dim: int) -> float:
    """FP32 scores of unit rows further apart than this order exactly like their exact values. One FP32 dot
    product is off by at most `dim * eps / 2` whatever its block shape, so two are by `dim * eps`; doubled."""
    return 2.0 * dim * float(np.finfo(np.float32).eps)


class _RowSubset:
    """Rows `at` of `rows`, gathered only as they are asked for: a block of them at a time, never all."""

    __slots__ = ("rows", "at")

    def __init__(self, rows: Any, at: np.ndarray) -> None:
        self.rows, self.at = rows, at

    @property
    def shape(self) -> tuple[int, int]:
        return (int(self.at.size), int(self.rows.shape[1]))

    def __getitem__(self, key: Any) -> np.ndarray:
        return self.rows[self.at[key]]


def _topk_exact(
    Q: np.ndarray, Z: Any, k: int, col_block: int, *, _phase_stats: dict[str, Any] | None = None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Per row of `Q`, its top `k` columns of the unit rows `Z` by (exact FP64 score descending, column), with
    those scores.

    FP32 matrix scores change with the matrix shape, so they only shortlist: every column within their rounding of
    the k-th one is re-scored by `_exact_dots`. A row with more such near-ties than the shortlist holds rescans all
    columns in blocks, once per distinct vector. The workspace stays one score block, one decoded block and one
    pair block. `k <= 0` (a nonpositive candidate setting) selects nothing."""
    if k <= 0:
        return [(np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64))] * Q.shape[0]
    n_cols, tol = Z.shape[0], _dense_score_tolerance(Q.shape[1])
    pair_rows = min(_EDGE_PAIR_ROWS, col_block)
    idx, approx = _topk_dot_indices(Q, Z, min(k + _EDGE_TIE_SLACK, n_cols), col_block=col_block,
                                    _phase_stats=_phase_stats)
    floors = np.partition(approx, -k, axis=1)[:, -k].astype(np.float64) - tol

    def best(cols: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        order = np.lexsort((cols, -scores))[:k]
        return cols[order], scores[order]

    out: list[Any] = [None] * Q.shape[0]
    crowded: dict[bytes, list[int]] = {}
    for i, floor in enumerate(floors):
        near = approx[i] >= floor
        if near.all() and idx.shape[1] < n_cols:  # the near-ties may continue past the shortlist
            crowded.setdefault(Q[i].tobytes(), []).append(i)
        else:
            cols = idx[i][near]
            out[i] = best(cols, _exact_dots(Q[i], Z, cols, pair_rows))
    if crowded:
        reps = [rows[0] for rows in crowded.values()]
        found = [(np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64))] * len(reps)
        for c0 in range(0, n_cols, col_block):
            block = Z[c0:min(c0 + col_block, n_cols)]
            scores = Q[reps] @ block.T
            for j, i in enumerate(reps):
                near_cols = np.flatnonzero(scores[j] >= floors[i])
                if near_cols.size:
                    cols, exact = found[j]
                    found[j] = best(np.concatenate((cols, near_cols + c0)),
                                    np.concatenate((exact, _exact_dots(Q[i], block, near_cols, pair_rows))))
        for rows, result in zip(crowded.values(), found):
            for i in rows:
                out[i] = result
    return out


def _topk_dot_indices(
    Q: np.ndarray,
    Z: np.ndarray,
    k_d: int,
    col_block: int = 65536,
    *,
    _phase_stats: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return top-k dot-product columns and scores with bounded temporary storage."""

    def add_phase_time(name: str, started: float) -> None:
        if _phase_stats is not None:
            key = name + "_seconds"
            _phase_stats[key] = float(_phase_stats.get(key, 0.0)) + time.perf_counter() - started

    def get_score_block(c0: int, c1: int) -> np.ndarray:
        if _phase_stats is None:
            return Q @ Z[c0:c1].T
        started = time.perf_counter()
        z_block = Z[c0:c1]
        add_phase_time("candidate_block_access_decode", started)
        started = time.perf_counter()
        scores = Q @ z_block.T
        add_phase_time("dot_product", started)
        _phase_stats["dot_blocks"] = int(_phase_stats.get("dot_blocks", 0)) + 1
        return scores

    def select_block(
        scores: np.ndarray,
        col_ids: np.ndarray,
        k: int,
        *,
        phase_name: str,
        final_output: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        if _phase_stats is None:
            return _select_topk_row_tiebreak(scores, col_ids, k)
        started = time.perf_counter()
        result = _select_topk_row_tiebreak(
            scores,
            col_ids,
            k,
            _phase_stats=_phase_stats,
            _phase_name=phase_name,
            _final_output=final_output,
        )
        add_phase_time(phase_name + "_selection", started)
        return result

    n_cols = Z.shape[0]
    if k_d <= 0:
        return (
            np.empty((Q.shape[0], 0), dtype=np.int64),
            np.empty((Q.shape[0], 0), dtype=np.result_type(Q.dtype, Z.dtype)),
        )
    # `Z[0:n_cols]` is a no-copy view of an ndarray and a bounded decode of an INT8 row view.
    if k_d >= n_cols and (n_cols <= col_block or isinstance(Z, np.ndarray)):
        indices = np.broadcast_to(
            np.arange(n_cols, dtype=np.int64)[None, :], (Q.shape[0], n_cols)
        )
        return indices, get_score_block(0, n_cols)
    if n_cols <= col_block:
        scores = get_score_block(0, n_cols)
        col_ids = np.broadcast_to(
            np.arange(n_cols, dtype=np.int64)[None, :], scores.shape
        )
        return select_block(scores, col_ids, k_d, phase_name="block", final_output=True)

    best_scores = np.empty(
        (Q.shape[0], 0), dtype=np.result_type(Q.dtype, Z.dtype)
    )
    best_idx = np.empty((Q.shape[0], 0), dtype=np.int64)
    for c0 in range(0, n_cols, col_block):
        c1 = min(c0 + col_block, n_cols)
        block_scores = get_score_block(c0, c1)
        k_blk = min(k_d, c1 - c0)
        if k_blk < c1 - c0:
            col_ids = np.broadcast_to(
                np.arange(c0, c1, dtype=np.int64)[None, :], block_scores.shape
            )
            block_idx, local_scores = select_block(
                block_scores,
                col_ids,
                k_blk,
                phase_name="block",
            )
        else:
            local_idx = np.broadcast_to(
                np.arange(c1 - c0, dtype=np.int64)[None, :],
                (Q.shape[0], c1 - c0),
            )
            block_idx = local_idx + c0
            local_scores = block_scores
        if _phase_stats is None:
            merged_idx = np.concatenate((best_idx, block_idx), axis=1)
            merged_scores = np.concatenate((best_scores, local_scores), axis=1)
        else:
            merge_started = time.perf_counter()
            merged_idx = np.concatenate((best_idx, block_idx), axis=1)
            merged_scores = np.concatenate((best_scores, local_scores), axis=1)
            add_phase_time("merge_assembly", merge_started)
        if merged_scores.shape[1] > k_d:
            best_idx, best_scores = select_block(
                merged_scores,
                merged_idx,
                k_d,
                phase_name="merge",
                final_output=(c1 == n_cols),
            )
        else:
            best_idx, best_scores = merged_idx, merged_scores
    return best_idx, best_scores


# Containers a frozen view shares with the live snapshot that maintain() would
# otherwise mutate in place below the frozen unit count (copied on first write).
# Engine pins also require _X rows below _n to remain append-only, never mutated in place.
# Provenance containers are replaced entry-wise (inner census dicts are never mutated in place).
# INT8 storage pairs every code column with its inv-norm column (`_X`/`_X_inv`, `_Zb`/`_Zb_inv`):
# both detach together, so a frozen view or pin never observes a half-written row.
_COW_FIELDS = frozenset({
    "_X", "_X_inv", "_active", "_Zb", "_Zb_inv", "_p_epoch", "_p_dv", "_adj_dst", "_adj_w", "_adj_len",
    "_delta_adj", "postings", "source_to_units",
    "source_census", "_active_line_hashes", "retired_occurrences",
})


@dataclass(frozen=True)
class Pointer:
    """Dumb verified RAW source pointer emitted by orient(). Never opened by Atlas.

    `[byte_start, byte_end)` are raw file byte offsets and `sha256` hashes those raw bytes. A PDF /
    DOCX / XLSX container unit is a `DerivedPointer` instead (no raw offsets at all)."""

    unit_id: int
    source_id: str
    source_version: str
    byte_start: int
    byte_end: int
    sha256: str
    epoch_id: int
    data_version: int
    line_start: int = 0  # 1-indexed inclusive line span (0 = unknown); not part of the binding
    line_end: int = 0

    @property
    def kind(self) -> str:
        return "raw"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def binding_sha256(self) -> str:
        """Content-and-identity binding of this unit for external-reader custody.

        sha256 over the canonical JSON of (unit_id, source_id, source_version, byte_start,
        byte_end, sha256). Unit ids are append-only and never reused, so identical span bytes
        in two files (or a file withdrawn and re-added) bind differently, and revoking one
        binding never blocks another. Epoch rotation does not change it (epoch_id and
        data_version are excluded: latent KV content depends only on the span).
        """
        payload = json.dumps(
            ["atlas-pointer-binding-v1", int(self.unit_id), self.source_id, self.source_version,
             int(self.byte_start), int(self.byte_end), self.sha256],
            separators=(",", ":"), ensure_ascii=True,
        )
        return hashlib.sha256(payload.encode("ascii")).hexdigest()


_RAW_ONLY_FIELDS = frozenset({"byte_start", "byte_end", "sha256"})
_DERIVED_WIRE_FIELDS = (
    "unit_id", "source_id", "file_sha256", "extractor_spec_sha256", "locator", "utf8_start", "utf8_end",
    "derived_span_sha256", "epoch_id", "data_version",
)
_RAW_WIRE_FIELDS = ("unit_id", "source_id", "source_version", "byte_start", "byte_end", "sha256", "epoch_id",
                    "data_version")


@dataclass(frozen=True)
class DerivedPointer:
    """Dumb verified DERIVED pointer into a PDF / DOCX / XLSX container. Never opened by Atlas.

    `[utf8_start, utf8_end)` is a UTF-8 byte span of the extracted text of `locator` (`pdf:page=N` /
    `docx:para=N` / `xlsx:sheet=S;rows=A-B`) under the pinned extractor `extractor_spec_sha256`, `derived_span_sha256` hashes
    that span, and `file_sha256` (full 64-hex) is the container file's identity. There are NO raw
    file offsets: `.byte_start` / `.byte_end` / `.sha256` raise AttributeError (as `.utf8_start`,
    `.locator`, ... do on a raw `Pointer`). `source_version` (= `file_sha256[:16]`) is display /
    staleness only; lines are always 0 (unknown)."""

    unit_id: int
    source_id: str
    source_version: str
    file_sha256: str
    extractor_spec_sha256: str
    locator: str
    utf8_start: int
    utf8_end: int
    derived_span_sha256: str
    epoch_id: int
    data_version: int
    line_start: int = 0
    line_end: int = 0

    def __getattr__(self, name: str) -> Any:  # only reached when normal lookup fails
        if name in _RAW_ONLY_FIELDS:
            raise AttributeError(
                f"derived pointer ({self.__dict__.get('locator')!r}) has no raw {name!r}: it names a UTF-8 span "
                "of extracted text (utf8_start / utf8_end / derived_span_sha256), never raw file bytes"
            )
        raise AttributeError(name)

    @property
    def kind(self) -> str:
        return "derived"

    def to_dict(self) -> dict[str, Any]:
        return pointer_to_wire_dict(self)

    @property
    def binding_sha256(self) -> str:
        """External-reader binding (`atlas-pointer-binding-v2-derived`): unit_id + the full derived identity."""
        payload = json.dumps(
            ["atlas-pointer-binding-v2-derived", int(self.unit_id), self.source_id, self.file_sha256,
             self.extractor_spec_sha256, self.locator, int(self.utf8_start), int(self.utf8_end),
             self.derived_span_sha256],
            separators=(",", ":"), ensure_ascii=True,
        )
        return hashlib.sha256(payload.encode("ascii")).hexdigest()


AnyPointer = Pointer | DerivedPointer


def is_derived_pointer(ptr: Any) -> bool:
    return isinstance(ptr, DerivedPointer)


def pointer_span_len(ptr: AnyPointer) -> int:
    """Byte length of the pointed span (raw bytes, or UTF-8 bytes of extracted text)."""
    if isinstance(ptr, DerivedPointer):
        return int(ptr.utf8_end) - int(ptr.utf8_start)
    return int(ptr.byte_end) - int(ptr.byte_start)


def pointer_content_sha256(ptr: AnyPointer) -> str:
    """The span-content digest (raw `sha256` / `derived_span_sha256`) for RANKING / CONTENT-GROUPING
    ONLY (dedup, near-duplicate collapse). NEVER receipt equivalence or custody: identical text on two
    pages (or in two files) shares it; use `pointer_canonical_identity` / `pointer_binding_sha256`."""
    return ptr.derived_span_sha256 if isinstance(ptr, DerivedPointer) else ptr.sha256


def pointer_binding_sha256(ptr: AnyPointer) -> str:
    """External-reader binding: `atlas-pointer-binding-v1` (raw) / `atlas-pointer-binding-v2-derived`."""
    return ptr.binding_sha256


def pointer_r5_identity_dict(ptr: AnyPointer, *, file_sha256: str) -> dict[str, Any]:
    """Salon R5 section 5 identity (exact key set, transport-only `unit_id` stripped).

    `file_sha256` is the FULL 64-hex whole-file digest from the verified census (never the 16-hex
    `source_version`); it must agree with the pointer's own identity (ValueError otherwise)."""
    if not isinstance(file_sha256, str) or len(file_sha256) != 64:
        raise ValueError("pointer identity requires the full 64-hex file_sha256")
    if isinstance(ptr, DerivedPointer):
        if file_sha256 != ptr.file_sha256:
            raise ValueError("derived pointer file_sha256 disagrees with the verified census")
        return {
            "kind": "derived", "source_id": ptr.source_id, "epoch_id": int(ptr.epoch_id),
            "data_version": int(ptr.data_version), "file_sha256": ptr.file_sha256,
            "extractor_spec_sha256": ptr.extractor_spec_sha256, "locator": ptr.locator,
            "utf8_start": int(ptr.utf8_start), "utf8_end": int(ptr.utf8_end),
            "derived_span_sha256": ptr.derived_span_sha256,
        }
    if file_sha256[:16] != ptr.source_version:
        raise ValueError("raw pointer source_version disagrees with the verified census file_sha256")
    return {
        "kind": "raw", "source_id": ptr.source_id, "file_sha256": file_sha256, "epoch_id": int(ptr.epoch_id),
        "data_version": int(ptr.data_version), "byte_start": int(ptr.byte_start), "byte_end": int(ptr.byte_end),
        "span_sha256": ptr.sha256,
    }


def pointer_canonical_identity(ptr: AnyPointer, *, file_sha256: str) -> bytes:
    """`extract.canonical_pointer_identity` of `pointer_r5_identity_dict` (strict, exact key set)."""
    return canonical_pointer_identity(pointer_r5_identity_dict(ptr, file_sha256=file_sha256))


def pointer_location_identity(ptr: AnyPointer, *, file_sha256: str) -> bytes:
    """Canonical native location identity excluding transport `unit_id` and `data_version`.

    Unlike `pointer_content_sha256` (grouping-only digest), this binds exact raw byte offsets (or
    derived `extractor_spec_sha256` + `locator` + UTF-8 offsets) together with the full 64-hex
    `file_sha256` and `epoch_id`, so identical passages at distinct locators never alias during
    UID-remap verification.
    """
    ident = pointer_r5_identity_dict(ptr, file_sha256=file_sha256)
    ident.pop("data_version", None)
    return json.dumps(ident, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


CANONICAL_PIN_DIGEST_TAG = "v2-canonical"


def update_canonical_pointer_digest(
    h: Any, items: Iterable[tuple[int, AnyPointer]], census: Mapping[str, Mapping[str, Any]],
) -> None:
    """Feed `uid:canonical_pointer_identity\n` for every (uid, pointer) into hasher `h` (the shared
    `v2-canonical` pin-digest body for generations serving derived units). Every pointer's full 64-hex
    `file_sha256` comes from the verified census (never the 16-hex `source_version`); a derived pointer
    must ALSO independently agree with it (and with a `derived` census record). A missing, malformed or
    inconsistent one raises ValueError (fail closed)."""
    for uid, p in items:
        entry = census.get(p.source_id) or {}
        fsha = entry.get("content_sha256")
        if not (isinstance(fsha, str) and _HEX64_RE.fullmatch(fsha)):
            raise ValueError(f"census for {p.source_id!r} lacks a full 64-hex file_sha256 (fail-closed)")
        if isinstance(p, DerivedPointer) and (entry.get("kind") != "derived" or p.file_sha256 != fsha):
            raise ValueError(f"derived pointer {int(uid)} file_sha256 disagrees with the census (fail-closed)")
        h.update(f"{int(uid)}:".encode("ascii") + pointer_canonical_identity(p, file_sha256=fsha) + b"\n")


def pointer_to_wire_dict(ptr: AnyPointer, *, include_unit_id: bool = True) -> dict[str, Any]:
    """Wire form: the exact 8-field raw schema (legacy `Pointer.to_dict` minus the line span) or the
    exact 10-field derived schema. Raw and derived keys never mix."""
    fields = _DERIVED_WIRE_FIELDS if isinstance(ptr, DerivedPointer) else _RAW_WIRE_FIELDS
    return {f: getattr(ptr, f) for f in fields if include_unit_id or f != "unit_id"}


# ----------------------------------------------------------------------
# Cross-process save lock (one writer per atlas directory)
# ----------------------------------------------------------------------

_SAVE_LOCK_NAME = ".atlas-save.lock"
_PROCESS_SAVE_LOCKS: dict[str, threading.Lock] = {}
_PROCESS_SAVE_LOCKS_GUARD = threading.Lock()

_DAEMON_LOCK_NAME = "daemon.lock"
_PROCESS_DAEMON_LOCKS: dict[str, threading.Lock] = {}
_PROCESS_DAEMON_LOCKS_GUARD = threading.Lock()

COMPACTION_MIGRATION_FILENAME = "compaction_migration.v1.json"
COMPACTION_MIGRATION_SCHEMA = "atlas.compaction_migration.v1"
_MAX_MIGRATION_RECORD_BYTES = 8 * 1024 * 1024


def _process_daemon_lock(directory: str | Path) -> threading.Lock:
    key = os.path.normcase(str(Path(directory).resolve()))
    with _PROCESS_DAEMON_LOCKS_GUARD:
        return _PROCESS_DAEMON_LOCKS.setdefault(key, threading.Lock())


@contextlib.contextmanager
def _exclusive_maintenance_lock(directory: str | Path, *, action: str = "maintenance") -> Iterator[None]:
    """Non-blocking exclusive lock on `<directory>/daemon.lock`, shared with the live daemon.

    Refuses immediately with `SnapshotConflict` when a live daemon or another maintenance
    operation holds the directory (across threads AND processes). The OS releases the kernel
    lock automatically if a holder crashes or is terminated, so there is no stale-lock state.
    Lock ordering matches `Daemon.run()` exactly: OS `daemon.lock` -> in-process `tlock` ->
    `.atlas-save.lock`. Releases in exact reverse order on every exit or exception path.
    """
    root = Path(directory)
    tlock = _process_daemon_lock(root)
    os_locked = False
    tlock_held = False
    fd = os.open(str(root / _DAEMON_LOCK_NAME), os.O_RDWR | os.O_CREAT, 0o600)
    try:
        if not _try_os_lock(fd):
            raise SnapshotConflict(
                f"{action} refused: {root} is currently held by a live daemon or maintenance process "
                f"({_DAEMON_LOCK_NAME} busy)"
            )
        os_locked = True
        if not tlock.acquire(blocking=False):
            raise SnapshotConflict(
                f"{action} refused: {root} is currently held in-process by a live daemon or maintenance operation"
            )
        tlock_held = True
        yield
    finally:
        try:
            if tlock_held:
                tlock.release()
        finally:
            try:
                if os_locked:
                    _os_unlock(fd)
            finally:
                os.close(fd)


def _census_digest(census: Mapping[str, Mapping[str, Any]]) -> str:
    """Deterministic SHA-256 of canonical JSON of a `source_census` mapping."""
    text = json.dumps(census, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def _encode_compaction_migration(payload: Mapping[str, Any]) -> bytes:
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    digest = hashlib.sha256(text.encode("ascii")).hexdigest()
    return f'{{"payload":{text},"sha256":"{digest}"}}\n'.encode("ascii")


def _write_compaction_migration(directory: Path, payload: Mapping[str, Any]) -> None:
    raw = _encode_compaction_migration(payload)
    if len(raw) > _MAX_MIGRATION_RECORD_BYTES:
        raise ValueError(f"compaction migration record exceeds {_MAX_MIGRATION_RECORD_BYTES} bytes")
    write_sidecar_atomic(directory / COMPACTION_MIGRATION_FILENAME, raw)


def _read_compaction_migration(directory: Path) -> tuple[dict[str, Any] | None, str]:
    """Read and integrity-verify `compaction_migration.v1.json`. Returns `(payload, status)`."""
    path = directory / COMPACTION_MIGRATION_FILENAME
    try:
        with open(path, "rb") as fh:
            raw = fh.read(_MAX_MIGRATION_RECORD_BYTES + 1)
    except FileNotFoundError:
        return None, "none"
    except OSError:
        return None, "corrupt_migration_record"
    if len(raw) > _MAX_MIGRATION_RECORD_BYTES:
        return None, "corrupt_migration_record"
    try:
        outer = json.loads(raw)
        if not isinstance(outer, dict) or set(outer.keys()) != {"payload", "sha256"}:
            return None, "corrupt_migration_record"
        payload = outer["payload"]
        if not isinstance(payload, dict):
            return None, "corrupt_migration_record"
        if _encode_compaction_migration(payload) != raw:
            return None, "corrupt_migration_record"
        if payload.get("schema") != COMPACTION_MIGRATION_SCHEMA:
            return None, "corrupt_migration_record"
        from_gen = payload.get("from_generation")
        if (
            not isinstance(from_gen, list) or len(from_gen) != 4
            or not isinstance(from_gen[0], str)
            or type(from_gen[1]) is not int or type(from_gen[2]) is not int
            or not isinstance(from_gen[3], str) or len(from_gen[3]) != 64
        ):
            return None, "corrupt_migration_record"
        for k in ("to_epoch_id", "to_data_version", "to_uid_epoch", "expected_to_n_units"):
            if type(payload.get(k)) is not int or payload[k] < 0:
                return None, "corrupt_migration_record"
        if not (isinstance(payload.get("from_census_sha256"), str) and len(payload["from_census_sha256"]) == 64):
            return None, "corrupt_migration_record"
        to_gen = payload.get("to_generation")
        if to_gen is not None:
            if (
                not isinstance(to_gen, list) or len(to_gen) != 4
                or not isinstance(to_gen[0], str)
                or type(to_gen[1]) is not int or type(to_gen[2]) is not int
                or not isinstance(to_gen[3], str) or len(to_gen[3]) != 64
            ):
                return None, "corrupt_migration_record"
        entries = payload.get("entries")
        if not isinstance(entries, list):
            return None, "corrupt_migration_record"
        seen_old: set[int] = set()
        seen_new: set[int] = set()
        for row in entries:
            if not isinstance(row, list) or len(row) != 6:
                return None, "corrupt_migration_record"
            ou, nu, sid, occ, span_sha, loc_sha = row
            if (
                type(ou) is not int or ou < 0
                or type(nu) is not int or nu < 0
                or not isinstance(sid, str) or not sid
                or type(occ) is not int or occ < 0
                or not isinstance(span_sha, str) or len(span_sha) != 64
                or not isinstance(loc_sha, str) or len(loc_sha) != 64
            ):
                return None, "corrupt_migration_record"
            if ou in seen_old or nu in seen_new:
                return None, "corrupt_migration_record"
            seen_old.add(ou)
            seen_new.add(nu)
        sidecars = payload.get("sidecars")
        if not isinstance(sidecars, dict):
            return None, "corrupt_migration_record"
        if not isinstance(payload.get("trace_policy_digest", ""), str):
            return None, "corrupt_migration_record"
        trace_report = payload.get("trace_report")
        if trace_report is not None:
            if (
                not isinstance(trace_report, dict)
                or trace_report.get("reset") not in (None, "lineage", "policy", "history")
                or not isinstance(trace_report.get("affected_notes"), list)
                or not all(isinstance(x, str) for x in trace_report["affected_notes"])
                or not isinstance(trace_report.get("affected_conflicts"), list)
                or not all(isinstance(x, str) for x in trace_report["affected_conflicts"])
                or not isinstance(trace_report.get("affected_sources"), dict)
                or not all(
                    isinstance(k, str) and isinstance(v, list) and all(isinstance(s, str) for s in v)
                    for k, v in trace_report["affected_sources"].items()
                )
            ):
                return None, "corrupt_migration_record"
        return payload, "ok"
    except (ValueError, TypeError, LookupError, RecursionError):
        return None, "corrupt_migration_record"


def _try_os_lock(fd: int) -> bool:
    """Non-blocking exclusive OS lock on byte 0 (released by the OS if the process dies)."""
    try:
        if os.name == "nt":
            import msvcrt

            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:
        return False


def _os_unlock(fd: int) -> None:
    if os.name == "nt":
        import msvcrt

        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        fcntl.flock(fd, fcntl.LOCK_UN)


@contextlib.contextmanager
def _save_lock(directory: str | Path, *, timeout_s: float = 120.0) -> Iterator[None]:
    """Serialize savers of one atlas directory across threads AND processes.

    The lock file is never deleted (deleting a lock file races with waiters); a crashed
    holder's OS lock is released by the kernel, so there is no stale-lock state.
    Raises TimeoutError if the lock is not acquired within `timeout_s`.
    """
    root = Path(directory)
    key = os.path.normcase(str(root.resolve()))
    with _PROCESS_SAVE_LOCKS_GUARD:
        tlock = _PROCESS_SAVE_LOCKS.setdefault(key, threading.Lock())
    deadline = time.monotonic() + max(float(timeout_s), 0.0)
    if not tlock.acquire(timeout=max(float(timeout_s), 0.0)):
        raise TimeoutError(f"atlas save lock busy (in-process): {root}")
    try:
        fd = os.open(str(root / _SAVE_LOCK_NAME), os.O_RDWR | os.O_CREAT, 0o644)
        try:
            while not _try_os_lock(fd):
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"atlas save lock busy (another process): {root}")
                time.sleep(0.02)
            try:
                yield
            finally:
                _os_unlock(fd)
        finally:
            os.close(fd)
    finally:
        tlock.release()


_ARRAYS_GRACE_S = 120.0  # superseded column sets outlive their supersession by this long


class SnapshotConflict(RuntimeError):
    """save() refused: the directory was republished after this snapshot was loaded/saved."""


# CAS base meaning "this writer observed NO manifest": a first publication must still find it absent
# (real tokens are always non-empty `sha256:<hex>`), so a concurrently created index is never clobbered.
_ABSENT_MANIFEST_TOKEN = ""


def _disk_key(directory: str | Path) -> str:
    return os.path.normcase(str(Path(directory).resolve()))


def _dir_identity(directory: str | Path) -> tuple[int, int]:
    """(st_dev, st_ino) of the directory itself (links followed): changes when it is swapped under the same path."""
    st = os.stat(directory)
    return int(st.st_dev), int(st.st_ino)


def _owns_serving_digest(snap: Any, directory: str | Path) -> bool:
    """True when saving `snap` into `directory` may re-stamp its serving manifest digest: the
    snapshot has never been loaded from or saved to a disk directory, or `directory` matches
    that owning directory."""
    owner = getattr(snap, "_serving_digest_dir", None) or getattr(snap, "_loaded_dir", None)
    return owner is None or _disk_key(owner) == _disk_key(directory)


def _read_published_arrays(final: Path) -> tuple[str | None, dict[str, float], bool]:
    """(arrays_dir, retained {dir: superseded_ts}, readable) of the published manifest.

    A missing manifest is readable with no column set; a v1 manifest has no arrays_dir.
    """
    try:
        raw = final.read_bytes()
    except FileNotFoundError:
        raw = None
    except OSError:
        return None, {}, False
    arrays_dir, retained, _sup, readable = _parse_published_arrays(raw)
    return arrays_dir, retained, readable


def _parse_published_arrays(raw: bytes | None) -> tuple[str | None, dict[str, float], str | None, bool]:
    """`_read_published_arrays` over manifest bytes already read (None = absent manifest).

    Returns `(arrays_dir, retained, superseded_dir, readable)`. A manifest failing
    `validate_manifest_format_and_tokenizer`, a v2 manifest missing a valid non-empty string
    `arrays_dir`, or a v3 manifest whose `arrays_dir` is not exactly a writer-minted name is
    treated as unreadable (fail closed). Keyless and explicit v1 manifests stay readable.
    """
    if raw is None:
        return None, {}, None, True
    try:
        meta = json.loads(raw.decode("utf-8"))
        fmt, _tv = validate_manifest_format_and_tokenizer(meta)
    except ValueError:
        return None, {}, None, False
    if fmt == FORMAT_V1:
        # FORMAT_V1 (keyless or explicit) has no column-set directory: its `arrays_dir` is ignored
        # whole BEFORE any type check, whatever its value (None, int, list, dict, `../escape`), so
        # save() never touches an untrusted path and a stray key never makes the manifest unreadable.
        prev = None
    else:
        prev = meta.get("arrays_dir")
        if fmt in _MINTED_ARRAYS_FORMATS:
            if not isinstance(prev, str) or _V3_ARRAYS_DIR_RE.fullmatch(prev) is None:
                return None, {}, None, False
        elif not isinstance(prev, str) or not prev.strip():  # FORMAT_V2
            return None, {}, None, False

    sup_dir = _norm_arrays_name(meta.get("superseded_dir"))
    raw_ret = meta.get("retained_arrays")
    retained: dict[str, float] = {}
    if isinstance(raw_ret, dict):
        for d, ts in raw_ret.items():
            dk = _norm_arrays_name(d)
            if dk is None or _V3_ARRAYS_DIR_RE.fullmatch(dk) is None or type(ts) not in (int, float):
                continue
            tsf = float(ts)
            if math.isfinite(tsf):
                retained[dk] = max(retained.get(dk, tsf), tsf)
    return prev, retained, sup_dir, True


def _norm_arrays_name(val: Any) -> str | None:
    """The literal single `arrays_*` basename `val` spells (relative `./` and separators folded
    textually, never resolved through a link), else None. Rooted, drive-qualified, and `..`
    spellings are rejected."""
    if not isinstance(val, str) or not val.strip():
        return None
    # A rooted, drive-qualified, or UNC spelling never names a local entry, even when its last
    # component is a minted basename: reject it BEFORE relative `./` prefixes are folded.
    if (val.startswith(("/", "\\")) or PureWindowsPath(val).drive
            or PureWindowsPath(val).is_absolute() or PurePosixPath(val).is_absolute()):
        return None
    parts = [p for p in val.replace("\\", "/").split("/") if p not in ("", ".")]
    if len(parts) == 1 and parts[0].startswith("arrays_") and parts[0] not in (".", ".."):
        return parts[0]
    return None


def _replace_with_retry(src: Path, dst: Path, *, attempts: int = 100) -> None:
    """os.replace that tolerates Windows sharing violations from concurrent manifest readers."""
    for i in range(attempts):
        with contextlib.suppress(OSError):
            os.utime(src)  # stamp swap attempt time onto the manifest itself before rename
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if i == attempts - 1:
                raise
            time.sleep(0.02)


def _hex64_rows(digests: np.ndarray) -> list[bool]:
    """For each row of a bytes column, whether it is exactly 64 lower-case hexadecimal digits."""
    if digests.dtype != np.dtype("S64"):
        return [_HEX64_RE.fullmatch(bytes(d).decode("ascii", "replace")) is not None for d in digests.tolist()]
    chars = digests.reshape(-1, 1).view(np.uint8)
    return (((chars >= 48) & (chars <= 57)) | ((chars >= 97) & (chars <= 102))).all(axis=1).tolist()


def write_sidecar_atomic(path: Path, data: bytes) -> None:
    """Durably replace a small index sidecar: readers see the old file or the new one, never a partial one.
    On POSIX only the current account can read it."""
    tmp, created = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp"), False
    try:
        with open(tmp, "xb", opener=lambda name, flags: os.open(name, flags, 0o600)) as fh:
            created = True
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        _replace_with_retry(tmp, path)
    finally:
        if created:
            tmp.unlink(missing_ok=True)


# ----------------------------------------------------------------------
# Source provenance: LF line fingerprints, bounded Myers delta, manifest token
# ----------------------------------------------------------------------

_LINE_DIGEST_BYTES = 16
# Line fingerprints hash v3-REDACTED bytes (same length, LF offsets preserved 1-to-1), never raw
# bytes; manifests without `line_hash_version` carry legacy raw digests (version 1), which are never
# compared against redacted ones nor re-saved. Withheld paths (`is_withheld_path`) keep no digests.
_LINE_HASH_VERSION_REDACTED = 2
# Redacted (v2) digests are written ONLY under these names, never under the legacy `line_hash_sources`
# key / `line_hash_off.npy` + `line_hashes.npy` sidecar: a pre-3c writer reads only the legacy names, so
# it sees no sidecar (delta_status="unknown") and can never overwrite redacted digests with raw ones.
# Commit 3c snapshots (legacy names + `line_hash_version == 2`) stay readable.
_LINE_HASH_KEY_REDACTED = "redacted_line_hash_sources"
_LINE_HASH_KEY_LEGACY = "line_hash_sources"
_LINE_HASH_FILES_REDACTED = ("redacted_line_hash_off.npy", "redacted_line_hashes.npy")
_LINE_HASH_FILES_LEGACY = ("line_hash_off.npy", "line_hashes.npy")
_NUL_RUN_RE = re.compile(rb"\x00*")
# Transaction-wide delta budget: past either bound, further edited sources in the same
# maintain() degrade to delta_status="unknown" (never a stalled maintenance call).
_MYERS_TXN_MAX_SOURCES = 500
_MYERS_TXN_MAX_S = 2.0


def _line_hashes_lf(raw: bytes) -> tuple[bytes, ...]:
    """Per-line digests in chunk.py's 1-based LF coordinates (a trailing LF ends its line).

    Lines keep their exact bytes (including CR and the LF) before hashing, so only
    byte-identical lines compare equal; a bare CR never splits. Empty input -> ().
    """
    if not raw:
        return ()
    parts = raw.split(b"\n")
    lines = [part + b"\n" for part in parts[:-1]]
    if parts[-1]:
        lines.append(parts[-1])
    return tuple(hashlib.blake2b(line, digest_size=_LINE_DIGEST_BYTES).digest() for line in lines)


def is_withheld_path(source_id: str) -> bool:
    """THE path-custody rule for every lineage: v2 credential shape on any path segment OR v3 redaction.

    Serving (`engine._is_public_secret_path`) and persistence (line digests, census edit provenance)
    share this one predicate, so no path withheld from egress keeps a fingerprint or edit history."""
    return is_secret_path_v3(source_id) or any(
        has_secret_prefix_v2(seg) for seg in re.split(r"[/\\]+", source_id.lower())
    )


def _scrub_secret_census(entry: Mapping[str, Any]) -> dict[str, Any]:
    """Reset edit-provenance fields for withheld secret-path entries; internal custody fields stay intact."""
    first_v = entry.get("first_observed_v")
    return {
        **entry,
        "last_content_change_v": first_v,
        "revision_count": 0,
        "delta_status": "unknown" if first_v is None else "initial",
        "changed_line_intervals": (),
    }


def _parse_line_hash_version(raw: Any) -> int:
    """Validate `line_hash_version`: accepts integer 1 (legacy raw) or 2 (redacted); rejects all else."""
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 1 or raw > _LINE_HASH_VERSION_REDACTED:
        raise ValueError(f"Unsupported line_hash_version={raw!r} (expected 1..{_LINE_HASH_VERSION_REDACTED})")
    return raw


_FP_DRIFT_MSG = ("encoder fingerprint changed during encoding (ambient precision drift); "
                 "aborting snapshot transaction (fail-closed)")





def _redacted_line_hashes_from_redacted(redacted: bytes, intervals: Sequence[tuple[int, int]]) -> tuple[bytes, ...]:
    """Hash an already computed `redact_source_bytes_v3(raw)` result (same length) by line.

    Each dropped interval collapses to a fixed length-independent sentinel (`\\n` is never dropped),
    so rotating a secret to a different byte length never changes a line digest (version 2). The
    redactor fills dropped chars with NUL before diffing, so a raw NUL inside or at the edge of a
    credential can split one redaction into several intervals. Every touching NUL run is absorbed
    and touching intervals coalesce, keeping line coordinates and digests independent of NUL bytes."""
    if not redacted:
        return ()
    if not intervals:
        return _line_hashes_lf(redacted.replace(b"\x00", b"\x00\x00"))
    merged: list[list[int]] = []
    for a, b in intervals:
        lo = merged[-1][1] if merged else 0
        gap = redacted[lo:a]
        a -= len(gap) - len(gap.rstrip(b"\x00"))  # the gaps are disjoint: O(len(raw)) in total
        b = _NUL_RUN_RE.match(redacted, b).end()
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    parts: list[bytes] = []
    pos = 0
    for a, b in merged:
        parts.append(redacted[pos:a].replace(b"\x00", b"\x00\x00"))
        parts.append(b"\x00R")
        pos = b
    parts.append(redacted[pos:].replace(b"\x00", b"\x00\x00"))
    return _line_hashes_lf(b"".join(parts))


def _bounded_myers_changed_intervals(
    old_hashes: Sequence[bytes],
    new_hashes: Sequence[bytes],
    *,
    max_d: int = 256,
    max_lines: int = 8192,
    max_intervals: int = 16,
) -> tuple[str, tuple[tuple[int, int], ...]]:
    """1-based inclusive new-version line intervals outside one Myers shortest edit script.

    The common prefix and suffix are stripped first (an LCS always contains both), so one
    contiguous insertion or deletion of any size is O(N) exact without spending the `max_d`
    budget; `max_lines` bounds only the residual Myers window. O((N+M)D) greedy Myers with
    deterministic ties (deletion preferred over insertion at equal reach), so the unchanged
    lines are a true LCS. Returns ("exact", intervals), with ("exact", ()) for a pure
    deletion, or ("unknown", ()) past any budget.
    """
    a, b = tuple(old_hashes), tuple(new_hashes)
    prefix = 0  # the common prefix is exactly Myers' d=0 snake
    while prefix < len(a) and prefix < len(b) and a[prefix] == b[prefix]:
        prefix += 1
    suffix = 0
    while (suffix < len(a) - prefix and suffix < len(b) - prefix
           and a[len(a) - 1 - suffix] == b[len(b) - 1 - suffix]):
        suffix += 1
    a, b = a[prefix : len(a) - suffix], b[prefix : len(b) - suffix]
    n, m = len(a), len(b)
    if m == 0:
        return "exact", ()  # pure deletion (or identical): no new-version line changed
    if n == 0:
        return "exact", ((prefix + 1, prefix + m),)  # one contiguous insertion
    if n > max_lines or m > max_lines:
        return "unknown", ()
    limit = min(n + m, max(int(max_d), 0))
    off = limit + 1
    v = [0] * (2 * limit + 3)
    trace: list[list[int]] = []
    found = -1
    for d in range(limit + 1):
        trace.append(v[:])
        for k in range(-d, d + 1, 2):
            if k == -d or (k != d and v[off + k - 1] < v[off + k + 1]):
                x = v[off + k + 1]  # insertion (y + 1)
            else:
                x = v[off + k - 1] + 1  # deletion (x + 1) wins ties
            y = x - k
            while x < n and y < m and a[x] == b[y]:
                x += 1
                y += 1
            v[off + k] = x
            if x >= n and y >= m:
                found = d
                break
        if found >= 0:
            break
    if found < 0:
        return "unknown", ()
    matched = bytearray(m)
    x, y = n, m
    for d in range(found, 0, -1):
        vd = trace[d]
        k = x - y
        prev_k = k + 1 if (k == -d or (k != d and vd[off + k - 1] < vd[off + k + 1])) else k - 1
        prev_x = vd[off + prev_k]
        prev_y = prev_x - prev_k
        while x > prev_x and y > prev_y:
            x -= 1
            y -= 1
            matched[y] = 1
        x, y = prev_x, prev_y
    while x > 0 and y > 0:  # d = 0 snake from the origin
        x -= 1
        y -= 1
        matched[y] = 1
    intervals: list[list[int]] = []
    for i in range(m):
        if matched[i]:
            continue
        line = prefix + i + 1
        if intervals and intervals[-1][1] == line - 1:
            intervals[-1][1] = line
        else:
            intervals.append([line, line])
            if len(intervals) > max_intervals:
                return "unknown", ()
    return "exact", tuple((int(l0), int(l1)) for l0, l1 in intervals)


def _manifest_token_from_bytes(raw: bytes) -> str:
    """Unified CAS token `sha256:<hex of the exact manifest bytes>` (format-v1 and format-v2).

    Never parses JSON (cheap enough to check on every query) and changes on ANY manifest
    edit, including a metadata-only rewrite that keeps the same `arrays_dir`."""
    return f"sha256:{hashlib.sha256(raw).hexdigest()}"


def _read_manifest_bytes(path: Path, *, attempts: int = 50) -> bytes | None:
    """Exact bytes of a manifest (None when absent); retries Windows sharing violations."""
    for i in range(attempts):
        try:
            return path.read_bytes()
        except FileNotFoundError:
            return None
        except PermissionError:
            if i == attempts - 1:
                raise
            time.sleep(0.02)
    raise AssertionError("unreachable")


def _disk_manifest_token(directory: str | Path, *, attempts: int = 50) -> str | None:
    """Token of `directory/manifest.json` (None when absent); retries Windows sharing violations."""
    raw = _read_manifest_bytes(Path(directory) / "manifest.json", attempts=attempts)
    return None if raw is None else _manifest_token_from_bytes(raw)


def _superseded_at(out: Path, d: str, ts: float, *, swap_mtime: float | None = None) -> float:
    """Effective supersession time of column set `d`: the latest of the manifest stamp,
    the directory mtime touched after swap, and (for the predecessor superseded by the
    current manifest) the current manifest's swap-time mtime."""
    eff = float(ts)
    if swap_mtime is not None:
        eff = max(eff, float(swap_mtime))
    try:
        return max(eff, (out / d).stat().st_mtime)
    except OSError:
        return eff


def _validate_retention_policy(
    max_retained_generations: int | None,
    retention_grace_s: float | None,
    pinned_generations: Iterable[str],
) -> tuple[int | None, float, frozenset[str]]:
    """Validate bounded-retention controls for save() and expired-generation collection."""
    if max_retained_generations is not None:
        if (isinstance(max_retained_generations, bool)
                or not isinstance(max_retained_generations, int)
                or max_retained_generations < 0):
            raise ValueError(
                f"max_retained_generations must be a non-negative int or None (got {max_retained_generations!r})"
            )
    if retention_grace_s is not None:
        if (isinstance(retention_grace_s, bool)
                or not isinstance(retention_grace_s, (int, float))
                or not math.isfinite(retention_grace_s)
                or retention_grace_s < 0):
            raise ValueError(
                f"retention_grace_s must be a finite non-negative number or None (got {retention_grace_s!r})"
            )
        grace_s = float(retention_grace_s)
    else:
        grace_s = _ARRAYS_GRACE_S
    pinned = frozenset(p for p in pinned_generations if isinstance(p, str) and p)
    return max_retained_generations, grace_s, pinned


def _collect_expired_array_generations(
    directory: str | Path, *, expected_manifest_token: str,
    max_retained_generations: int | None = None,
    retention_grace_s: float | None = None,
    pinned_generations: Iterable[str] = (),
) -> dict[str, int]:
    """Collect only expired, manifest-recorded array generations without rewriting the manifest.

    A normal save preauthorizes one exact trash basename/token per retained generation before its
    manifest swap. This sweep consumes those tickets only after the existing reader grace period
    (or beyond the newest `max_retained_generations` unpinned superseded generations when set).
    Older manifests without a ticket remain untouched; this method never guesses ownership from a
    directory-name prefix. The caller's exact manifest token is checked under the writer lock.
    """
    max_retained_generations, grace_s, pinned_set = _validate_retention_policy(
        max_retained_generations, retention_grace_s, pinned_generations,
    )
    out = Path(directory)
    if not out.is_dir() or _is_link_or_junction(out):
        raise SnapshotConflict(f"cannot collect arrays from a missing or linked Atlas directory: {out}")
    if not isinstance(expected_manifest_token, str) or not expected_manifest_token:
        raise SnapshotConflict("expired-array collection requires an exact loaded manifest token")

    stats = {
        "expired_generations": 0,
        "expired_without_ticket": 0,
        "source_identity_mismatches": 0,
        "moved_generations": 0,
        "removed_generations": 0,
        "removed_retry_trash": 0,
        "skipped_unowned_trash": 0,
        "skipped_pinned": 0,
        "failed_moves_or_deletes": 0,
    }
    final = out / "manifest.json"
    with _save_lock(out):
        raw = _read_manifest_bytes(final)
        if raw is None:
            raise SnapshotConflict(f"cannot collect arrays without a published manifest: {out}")
        token = _manifest_token_from_bytes(raw)
        if token != expected_manifest_token:
            raise SnapshotConflict(
                f"{out} was republished (on disk {token!r}, expected {expected_manifest_token!r})"
            )
        try:
            meta = json.loads(raw.decode("utf-8"))
            fmt, _tv = validate_manifest_format_and_tokenizer(meta)
        except (ValueError, TypeError):
            raise SnapshotConflict(f"cannot collect arrays from an unreadable manifest: {out}") from None
        current, retained, superseded_dir, readable = _parse_published_arrays(raw)
        generation_owners = _parse_generation_owner_tokens(raw)
        if (not readable or fmt not in _MINTED_ARRAYS_FORMATS or current is None
                or _V3_ARRAYS_DIR_RE.fullmatch(current) is None):
            raise SnapshotConflict(f"expired-array collection requires a readable V3 manifest: {out}")
        current_path = out / current
        if _is_link_or_junction(current_path) or not current_path.is_dir():
            raise SnapshotConflict(f"published arrays are not a regular directory: {current}")
        try:
            manifest_mtime = final.stat().st_mtime
        except OSError as exc:
            raise SnapshotConflict(f"cannot stat published manifest for retention check: {out}") from exc

        now = time.time()
        current_key = os.path.normcase(current)
        expired: dict[str, float] = {}
        active_window: list[tuple[float, str]] = []
        for name, stamp in retained.items():
            if os.path.normcase(name) == current_key or _V3_ARRAYS_DIR_RE.fullmatch(name) is None:
                continue
            source = out / name
            if _is_link_or_junction(source) or not source.is_dir():
                continue
            if name in pinned_set:
                stats["skipped_pinned"] += 1
                continue
            try:
                source_mtime = source.stat().st_mtime
            except OSError:
                continue  # an unverified timestamp never grants deletion authority
            effective = max(
                stamp,
                source_mtime,
                manifest_mtime if name == superseded_dir else float("-inf"),
            )
            if not math.isfinite(effective):
                continue
            if now - effective >= grace_s:
                expired[name] = effective
            else:
                active_window.append((effective, name))
        if max_retained_generations is not None:
            active_window.sort(reverse=True)
            for effective, name in active_window[max_retained_generations:]:
                expired[name] = effective
        stats["expired_generations"] = len(expired)

        tickets_by_source: dict[str, list[tuple[str, str]]] = {}
        for trash_name, owner_token in _parse_retained_trash(raw).items():
            source_name = _trash_source_arrays_name(trash_name)
            if source_name is not None:
                tickets_by_source.setdefault(source_name, []).append((trash_name, owner_token))
        for entries in tickets_by_source.values():
            entries.sort()

        # An owned trash directory proves a prior, already-grace-eligible move. Retry it even when
        # its source name has since disappeared from retained_arrays. A ticket for a still-retained
        # source is consumed only when that source is expired in this exact manifest.
        for source_name, entries in tickets_by_source.items():
            if os.path.normcase(source_name) == current_key:
                continue
            source_path = out / source_name
            source_is_expired = source_name in expired
            if source_path.exists() and not source_is_expired:
                continue
            for trash_name, owner_token in entries:
                trash = out / trash_name
                if not os.path.lexists(trash):
                    continue
                if not _trash_has_owner_token(trash, owner_token):
                    stats["skipped_unowned_trash"] += 1
                    continue
                if _remove_owned_trash(
                    trash, owner_token, source_name=source_name,
                    expected_generation_token=generation_owners.get(source_name),
                ):
                    stats["removed_retry_trash"] += 1
                else:
                    stats["failed_moves_or_deletes"] += 1

        for source_name in sorted(expired):
            source = out / source_name
            if _is_link_or_junction(source) or not source.is_dir():
                continue
            entries = tickets_by_source.get(source_name, ())
            if not entries:
                stats["expired_without_ticket"] += 1
                continue
            expected_generation_token = generation_owners.get(source_name)
            if not _arrays_has_owner_token(source, expected_generation_token):
                stats["source_identity_mismatches"] += 1
                continue
            for trash_name, owner_token in entries:
                trash = out / trash_name
                if os.path.lexists(trash):
                    # The previous pass may have removed an owned retry directory. Any remaining
                    # entry, owned or not, is never replaced; another reserved ticket may be used.
                    continue
                try:
                    os.mkdir(trash, 0o700)  # atomic no-replace reservation
                except OSError:
                    continue
                if not _write_trash_owner(trash, owner_token):
                    with contextlib.suppress(OSError):
                        os.rmdir(trash)
                    continue
                try:
                    os.rename(source, trash / source_name)
                except OSError:
                    with contextlib.suppress(OSError):
                        os.unlink(trash / _TRASH_OWNER_MARKER)
                    with contextlib.suppress(OSError):
                        os.rmdir(trash)
                    stats["failed_moves_or_deletes"] += 1
                    continue
                moved_source = trash / source_name
                if not _arrays_has_owner_token(moved_source, expected_generation_token):
                    # The path changed after the pre-move identity check. Preserve the moved data:
                    # restore it when the original name is still free, and always withdraw our
                    # outer trash marker so a later retry cannot delete an unverified generation.
                    if not os.path.lexists(source):
                        with contextlib.suppress(OSError):
                            os.rename(moved_source, source)
                    with contextlib.suppress(OSError):
                        os.unlink(trash / _TRASH_OWNER_MARKER)
                    with contextlib.suppress(OSError):
                        os.rmdir(trash)
                    stats["source_identity_mismatches"] += 1
                    stats["failed_moves_or_deletes"] += 1
                    continue
                stats["moved_generations"] += 1
                if _remove_owned_trash(
                    trash, owner_token, source_name=source_name,
                    expected_generation_token=expected_generation_token,
                ):
                    stats["removed_generations"] += 1
                else:
                    stats["failed_moves_or_deletes"] += 1
                break
    return stats


def _census_entry(
    occurrence_id: int, first_v: int | None, last_v: int | None, sha: str, byte_len: int,
    units: int, revisions: int, status: str, intervals: Sequence[Sequence[int]] = (),
) -> dict[str, Any]:
    return {
        "occurrence_id": int(occurrence_id),
        "first_observed_v": None if first_v is None else int(first_v),
        "last_content_change_v": None if last_v is None else int(last_v),
        "content_sha256": str(sha),
        "byte_len": int(byte_len),
        "indexed_unit_count": int(units),
        "revision_count": int(revisions),
        "delta_status": str(status),
        "changed_line_intervals": tuple((int(a), int(b)) for a, b in intervals),
    }


def census_delta(before: Mapping[str, Mapping[str, Any]], after: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Sorted `added` / `modified` / `removed` sources between two source censuses of one lineage.

    A modified source carries `delta_status` and `changed_line_intervals` (new-version lines; for a container,
    lines of its extracted text), but only when it went through exactly one recorded revision whose delta is
    exact. Anything else, such as several revisions, a changed extractor or a digest-only change, says
    "unknown" for both. Withheld paths are left out, so they are never named."""
    old, new = ({s: e for s, e in census.items() if not is_withheld_path(s)} for census in (before, after))
    identity = ("content_sha256", "kind", "extractor_spec_sha256", "occurrence_id")
    modified = []
    for sid in sorted(old.keys() & new.keys()):
        a, b = old[sid], new[sid]
        if a is b or all(a.get(k) == b.get(k) for k in identity):
            continue
        exact = b["delta_status"] == "exact" and b["revision_count"] == a["revision_count"] + 1
        modified.append({"source_id": sid, "delta_status": "exact" if exact else "unknown",
                         "changed_line_intervals": [list(i) for i in b["changed_line_intervals"]] if exact else "unknown"})
    return {"added": sorted(new.keys() - old.keys()), "modified": modified, "removed": sorted(old.keys() - new.keys())}


def _census_from_json(raw: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for sid, e in raw.items():
        entry = _census_entry(
            e["occurrence_id"], e.get("first_observed_v"), e.get("last_content_change_v"),
            e.get("content_sha256", ""), e.get("byte_len", 0), e.get("indexed_unit_count", 0),
            e.get("revision_count", 0), e.get("delta_status", "unknown"), e.get("changed_line_intervals", ()),
        )
        if any(k in e for k in _CONTAINER_CENSUS_KEYS):
            entry.update(_check_container_census(str(sid), e))
        out[str(sid)] = entry
    return out


def _check_container_census(sid: str, e: Mapping[str, Any]) -> dict[str, Any]:
    """The validated container fields of one persisted census entry (ValueError: fail closed)."""
    workbook = container_kind(sid) == "xlsx"
    fields = {"ocr_candidates": 0, **({"sheet_count": None} if workbook else {}), **_container_fields(e)}
    if set(fields) != set(_CONTAINER_CENSUS_KEYS) - ({"sheet_count"} if not workbook else set()) or fields["kind"] != "derived":
        raise ValueError(f"census entry {sid!r} has incomplete container metadata")
    if fields["container"] != container_kind(sid):
        raise ValueError(f"census entry {sid!r} container {fields['container']!r} does not match its path")
    spec, status, unc = fields["extractor_spec_sha256"], fields["container_status"], fields["uncovered_pages"]
    if not isinstance(status, str) or not (
        status in ("ok", "empty_container", "extractor_unavailable") or status.startswith("excluded:")
    ):
        raise ValueError(f"census entry {sid!r} has an invalid container_status {status!r}")
    if not isinstance(spec, str) or not (_HEX64_RE.fullmatch(spec) or (spec == "" and status == "extractor_unavailable")):
        raise ValueError(f"census entry {sid!r} has an invalid extractor_spec_sha256")
    if not (unc is None or (type(unc) is int and unc >= 0)):
        raise ValueError(f"census entry {sid!r} has an invalid uncovered_pages")
    if type(fields["ocr_candidates"]) is not int or fields["ocr_candidates"] < 0:
        raise ValueError(f"census entry {sid!r} has an invalid ocr_candidates")
    if workbook and not (fields["sheet_count"] is None or type(fields["sheet_count"]) is int and fields["sheet_count"] > 0):
        raise ValueError(f"census entry {sid!r} has an invalid sheet_count")
    if not _HEX64_RE.fullmatch(str(e.get("content_sha256", ""))):
        raise ValueError(f"census entry {sid!r} container lacks its full file_sha256")
    return fields


def _source_id_set(name: str, values: Iterable[str]) -> list[str]:
    out = [str(v) for v in values]
    if len(set(out)) != len(out):
        raise ValueError(f"duplicate source_id in {name}")
    return out


@dataclass(frozen=True)
class MaintenanceReport:
    epoch_id: int
    data_version: int
    added_units: int
    retired_units: int
    active_units: int
    mean_drift_l2: float
    deletion_ratio: float
    recommend_rotate: bool


def quantize_multivec(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize [m, d] fp32 codes to int8 + fp16 per-row scales."""
    arr = np.asarray(mat, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    scales = np.maximum(np.max(np.abs(arr), axis=1), 1e-8) / 127.0
    q = np.clip(np.round(arr / scales[:, None]), -127, 127).astype(np.int8)
    return q, scales.astype(np.float16)


def dequantize_multivec(q: np.ndarray, scales: np.ndarray) -> np.ndarray:
    return q.astype(np.float32) * scales.astype(np.float32)[:, None]


EdgeScorerFn = Callable[
    [int, int, np.ndarray, np.ndarray, float, float, bool], float
]


def default_edge_scorer(
    src: int,
    dst: int,
    z_src: np.ndarray,
    z_dst: np.ndarray,
    dense_sim: float,
    lex_sim: float,
    same_source_adj: bool,
) -> float:
    """M1 fixed co-inspection utility scorer (centered dense + rare-IDF + adjacency)."""
    score = 0.50 * max(dense_sim, 0.0) + 0.50 * max(lex_sim, 0.0)
    if same_source_adj:
        score += 0.25
    return float(score)


# ----------------------------------------------------------------------
# Columnar storage helpers and backward-compatible read views
# ----------------------------------------------------------------------


def effective_df_cap(n_active: int, base_cap: int) -> int:
    """Corpus-relative common-term cap: base_cap on small corpora, 15% of units at scale."""
    return max(int(base_cap), int(0.15 * max(int(n_active), 0)))


def _grow(arr: np.ndarray, need: int, fill: Any = 0) -> np.ndarray:
    """Return arr (or an amortized-doubled copy) with leading capacity >= need."""
    cap = arr.shape[0]
    if need <= cap:
        return arr if arr.flags.writeable else np.array(arr)
    new_cap = max(int(need), 2 * cap, 16)
    out = np.full((new_cap,) + arr.shape[1:], fill, dtype=arr.dtype)
    out[:cap] = arr
    return out


def _intern(names: list[str], lookup: dict[str, int], value: str) -> int:
    idx = lookup.get(value)
    if idx is None:
        idx = len(names)
        names.append(value)
        lookup[value] = idx
    return idx


class _RaggedView:
    """Row view over a CSR (data, offsets) pair: view[i] -> data[off[i]:off[i+1]]."""

    __slots__ = ("_data", "_off", "_n")

    def __init__(self, data: np.ndarray, off: np.ndarray, n: int) -> None:
        self._data, self._off, self._n = data, off, n

    def __len__(self) -> int:
        return self._n

    def __getitem__(self, i: int) -> np.ndarray:
        i = int(i)
        if not 0 <= i < self._n:
            raise IndexError(i)
        return self._data[int(self._off[i]) : int(self._off[i + 1])]

    def __iter__(self) -> Iterator[np.ndarray]:
        for i in range(self._n):
            yield self[i]


class _SigRow(_MappingABC):
    """Read-only mapping term -> weight for one unit's sparse signature."""

    __slots__ = ("_snap", "_uid", "_dict")

    def __init__(self, snap: "AtlasSnapshot", uid: int) -> None:
        self._snap, self._uid, self._dict = snap, uid, None

    def _materialize(self) -> dict[str, float]:
        if self._dict is None:
            s = self._snap
            a, b = int(s._sig_off[self._uid]), int(s._sig_off[self._uid + 1])
            voc = s._vocab
            self._dict = {
                voc[t]: w
                for t, w in zip(s._sig_tid[a:b].tolist(), s._sig_w[a:b].tolist())
            }
        return self._dict

    def get(self, term: str, default: Any = None) -> Any:
        if self._dict is None:
            # Fast path: posted (unit, term) weights equal signature weights.
            plist = (self._snap.__dict__.get("_postings_store") or {}).get(term)  # never decoded just for this
            if plist is not None:
                w = plist.get(self._uid)
                if w is not None:
                    return w
        return self._materialize().get(term, default)

    def __getitem__(self, term: str) -> float:
        return self._materialize()[term]

    def __contains__(self, term: object) -> bool:
        return term in self._materialize()

    def __iter__(self) -> Iterator[str]:
        return iter(self._materialize())

    def __len__(self) -> int:
        s = self._snap
        return int(s._sig_off[self._uid + 1] - s._sig_off[self._uid])

    def items(self):  # type: ignore[override]
        return self._materialize().items()

    def keys(self):  # type: ignore[override]
        return self._materialize().keys()

    def values(self):  # type: ignore[override]
        return self._materialize().values()


class _IndexedView:
    """Generic length-n view whose items are produced by a per-index getter."""

    __slots__ = ("_n", "_get")

    def __init__(self, n: int, getter: Callable[[int], Any]) -> None:
        self._n, self._get = n, getter

    def __len__(self) -> int:
        return self._n

    def __getitem__(self, i: int) -> Any:
        i = int(i)
        if not 0 <= i < self._n:
            raise IndexError(i)
        return self._get(i)

    def __iter__(self) -> Iterator[Any]:
        for i in range(self._n):
            yield self._get(i)


class _ActiveView(_SetABC):
    """Set-like read view over the boolean active mask."""

    __slots__ = ("_snap",)

    def __init__(self, snap: "AtlasSnapshot") -> None:
        self._snap = snap

    @classmethod
    def _from_iterable(cls, it):  # set algebra results are plain sets
        return set(it)

    def __contains__(self, uid: object) -> bool:
        try:
            i = int(uid)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return False
        s = self._snap
        return 0 <= i < s._n and bool(s._active[i])

    def __iter__(self) -> Iterator[int]:
        s = self._snap
        return iter(np.flatnonzero(s._active[: s._n]).tolist())

    def __len__(self) -> int:
        return self._snap._n_active

    def __repr__(self) -> str:
        return f"ActiveIds({len(self)} active)"


class AtlasSnapshot:
    """Mutable-under-atomic-manifest epoch-versioned Latent Atlas store."""

    frozen: bool = False
    # Destinations in `_disk_bases` whose generation this snapshot does not descend from: `Atlas.refresh()` has
    # adopted another directory's since. Immutable and only ever rebound, so forks and frozen views keep their own.
    _diverged_disk_keys: frozenset[str] = frozenset()

    def __init__(
        self,
        dim: int,
        *,
        encoder_id: str = "unknown",
        max_degree: int = 16,
        sparse_top_l: int = 96,
        posting_source_cap: int = 16,
        posting_df_cap: int = 160,
        dense_candidates: int = 32,
        lex_candidates: int = 32,
        edge_scorer: EdgeScorerFn | None = None,
        include_source_context: bool = True,
        tokenizer_version: int = TOKENIZER_VERSION_CURRENT,
        dense_storage: str = "fp32",
        max_subspans: int = 4,
        min_bytes: int = 300,
        max_bytes: int = 1024,
        overlap_bytes: int = 0,
        include_containers: bool = False,
    ) -> None:
        self.dim = int(dim)
        # Persisted chunking / sub-span defaults every maintain() inherits unless overridden per call.
        self.max_subspans, self.min_bytes, self.max_bytes, self.overlap_bytes = _check_chunk_config(
            max_subspans, min_bytes, max_bytes, overlap_bytes
        )
        if dense_storage not in DENSE_STORAGE_MODES:
            raise ValueError(f"dense_storage must be one of {DENSE_STORAGE_MODES} (got {dense_storage!r})")
        # "int8": unit-norm INT8 code columns + float32 inv-norm columns (FORMAT_V4 on save).
        self.dense_storage: str = str(dense_storage)
        # Optional v6 persistence packs only active FP32 dense rows, preserving their original UIDs.
        # It is a one-way persisted layout: retired vectors are not reconstructed after reload.
        self._active_dense_only_persistence: bool = False
        # Lexical tokenizer pinned for this lineage's whole life (vocab, postings, query terms).
        self._tokenizer_version: int = _check_tokenizer_version(tokenizer_version)
        # Persisted container policy (`.pdf` / `.docx` / `.xlsx` as derived sources); every maintain() inherits it.
        if type(include_containers) is not bool:
            raise ValueError(f"include_containers must be a bool (got {include_containers!r})")
        if include_containers and self._tokenizer_version != TOKENIZER_VERSION_V3:
            raise ValueError("include_containers requires a tokenizer-v3 lineage (fail-closed)")
        self.include_containers: bool = include_containers
        if self.dense_storage == "int8" and self._tokenizer_version not in (TOKENIZER_VERSION_V2, TOKENIZER_VERSION_V3):
            raise ValueError("dense_storage='int8' (FORMAT_V4) requires tokenizer v2 or v3")
        # Encode units as "{source_id}\n{text}" so every chunk carries its source identity
        self.include_source_context = bool(include_source_context)
        self.encoder_id = str(encoder_id)
        self.max_degree = int(max_degree)
        self.sparse_top_l = int(sparse_top_l)
        self.posting_source_cap = int(posting_source_cap)
        self.posting_df_cap = int(posting_df_cap)
        self.dense_candidates = int(dense_candidates)
        self.lex_candidates = int(lex_candidates)
        # The `_graph_config()` under which every stored row was ranked by exact scores, or None. Only a graph
        # construction (`_certify_graph_order`) or a certified manifest sets it; assigning a scorer or clearing the
        # graph resets it.
        self._graph_order_cfg: tuple[int | bool, ...] | None = None
        self.edge_scorer = edge_scorer or default_edge_scorer

        self._lock = threading.RLock()
        # Copy-on-write bookkeeping for containers shared with frozen views
        self._shared: set[str] = set()
        self._plist_shared: bool = False
        self._owned_terms: set[str] = set()
        self.build_timings: dict[str, float] = {}

        # Atomic manifest version counters
        self.epoch_id: int = 0
        self.data_version: int = 0

        # Frozen epoch parameters Theta_e
        self.mu_epoch: np.ndarray = np.zeros(self.dim, dtype=np.float32)
        self.idf_epoch: dict[str, float] = {}
        self.epoch_unit_count: int = 0

        # Live drift diagnostics (additive sum of raw endpoint-local x_i)
        self._live_x_sum = np.zeros(self.dim, dtype=np.float64)
        # INT8 raw rows built/quantized in-process are canonical by construction; a lazy FORMAT_V4
        # load clears this until `_ensure_raw_q8_validated` has scanned every raw row once.
        self._raw_q8_validated: bool = True
        self._retired_in_epoch: int = 0

        # Columnar unit table (append-only unit_ids; retired units masked inactive)
        d, deg = self.dim, self.max_degree
        self._n: int = 0
        self._n_active: int = 0
        self._active = np.zeros(0, dtype=np.bool_)
        if self.dense_storage == "int8":
            # Paired columns: code row i decodes as _X[i] * _X_inv[i] (the canonical X_hat_i).
            self._X = np.zeros((0, d), dtype=np.int8)
            self._X_inv: np.ndarray | None = np.zeros(0, dtype=np.float32)
            self._Zb = np.zeros((0, d), dtype=np.int8)
            self._Zb_inv: np.ndarray | None = np.zeros(0, dtype=np.float32)
        else:
            self._X = np.zeros((0, d), dtype=np.float32)  # uncentered normalized x_i
            self._Zb = np.zeros((0, d), dtype=np.float32)  # epoch-centered z_i^{(e)}
            self._X_inv = None
            self._Zb_inv = None
        # Pointer columns (+ interned source / source_version tables)
        self._p_src = np.zeros(0, dtype=np.int32)
        self._p_ver = np.zeros(0, dtype=np.int32)
        self._p_b0 = np.zeros(0, dtype=np.int64)
        self._p_b1 = np.zeros(0, dtype=np.int64)
        self._p_lstart = np.zeros(0, dtype=np.int32)
        self._p_lend = np.zeros(0, dtype=np.int32)
        self._p_sha = np.zeros(0, dtype="S64")
        self._p_epoch = np.zeros(0, dtype=np.int32)
        self._p_dv = np.zeros(0, dtype=np.int64)
        self._src_names: list[str] = []
        self._src_lookup: dict[str, int] = {}
        self._ver_names: list[str] = []
        self._ver_lookup: dict[str, int] = {}
        # Append-only derived-unit metadata (active AND retired rows): unit_id -> (locator, file_sha256,
        # extractor_spec_sha256). For these units p_b0 / p_b1 / p_sha privately hold utf8_start /
        # utf8_end / derived_span_sha256 (never raw offsets). Copied on fork, shared by frozen views.
        self._derived: dict[int, tuple[str, str, str]] = {}
        # CSR multivector codes: int8 [M, d] + fp16 [M]
        self._mv_off = np.zeros(1, dtype=np.int64)
        self._mvq = np.zeros((0, d), dtype=np.int8)
        self._mvs = np.zeros(0, dtype=np.float16)
        # CSR sparse signatures (term ids in signature order, fp64 weights)
        self._sig_off = np.zeros(1, dtype=np.int64)
        self._sig_tid = np.zeros(0, dtype=np.int32)
        self._sig_w = np.zeros(0, dtype=np.float64)
        # CSR unique generic token ids (for epoch rotation IDF refresh)
        self._tok_off = np.zeros(1, dtype=np.int64)
        self._tok_tid = np.zeros(0, dtype=np.int32)
        self._vocab: list[str] = []
        self._vocab_lookup: dict[str, int] = {}

        self.source_to_units: dict[str, list[int]] = defaultdict(list)
        # Encoder-reuse keys of the active units in unit-id order (immutable; replaced, never mutated).
        # None disables reuse: INT8 dense storage, legacy or precomputed rows, unsupported encoders.
        self._reuse_keys: np.ndarray | None = None
        if self.dense_storage == "fp32":
            self._reuse_keys = np.zeros((0, _REUSE_KEY_BYTES), dtype=np.uint8)
            self._reuse_keys.setflags(write=False)

        # Active-only source provenance (V3b). Withdrawal removes a source's census entry and
        # line fingerprints outright; retirements keep only keyless [occurrence_id, retired_at_v].
        self.provenance_schema: int = 1
        self.next_occurrence_id: int = 1
        self.source_census: dict[str, dict[str, Any]] = {}
        # Line fingerprints: loaded snapshots keep only the sidecar path and materialize on
        # first use by maintain()/save() (read-only serving loads never decode them).
        self._line_hashes_file: Path | None = None
        self._line_hashes_sources: tuple[str, ...] = ()
        self._active_line_hashes = {}
        self.retired_occurrences: list[list[int]] = []
        # Build lineage: minted once per fresh build, preserved across maintain(), freeze(),
        # forks, save() and load() (legacy manifests: ""). Readers only enforce monotonic
        # (epoch_id, data_version) within one lineage; an in-place rebuild starts a new one.
        self.lineage_id: str = uuid.uuid4().hex
        # Identity of this exact in-memory generation: re-minted by every mutation, so divergent forks of
        # one base never share it. Never persisted (a saved generation is identified by its manifest).
        self.generation_instance_id: str = uuid.uuid4().hex
        # Bare sha256 hex of the exact manifest bytes this instance was loaded from ("" = never loaded).
        self._loaded_manifest_sha256: str = ""
        self._serving_digest_dir: str | None = None
        # Monotonic counter incremented when full-row compaction renumbers active numeric unit IDs.
        # Persisted in manifest.json only when > 0 so pre-compaction manifests remain byte-identical.
        self._uid_epoch: int = 0
        self._last_compaction_trace_report: dict[str, Any] | None = None

        # Dense matrix cache (data_version, n, active_ids, Z, id_to_pos), swapped atomically
        # so concurrent readers of a frozen view never observe a half-built cache.
        self._zcache: tuple[int, int, np.ndarray, np.ndarray, np.ndarray] | None = None
        # False only for a BM25-only `load(load_dense=False)` reader: raw_x / z_epoch / sub-span
        # columns were never opened (0-row placeholders); every dense read or write fails closed.
        self.dense_loaded = True

        self.postings = {}
        self._term_source_counts = Counter()
        self._frozen_n: int | None = None  # units covered by the saved columns the lazy tables decode from

        # Decoupled sparse co-inspection operator G_{e,v}:
        # fixed-width base rows + bounded delta overlay (folded into base when full)
        self._adj_dst = np.full((0, deg), -1, dtype=np.int32)
        self._adj_w = np.zeros((0, deg), dtype=np.float64)
        self._adj_len = np.zeros(0, dtype=np.int32)
        self._delta_adj: dict[int, dict[int, float]] = {}

    @property
    def edge_scorer(self) -> EdgeScorerFn:
        return self._edge_scorer

    @edge_scorer.setter
    def edge_scorer(self, scorer: EdgeScorerFn) -> None:
        self._edge_scorer = scorer
        self._graph_order_exact = False  # nothing proves which scorer ranked the rows already stored

    def _graph_config(self) -> tuple[int | bool, ...]:
        """Every parameter that decides which edges the row builder retains."""
        return (self.max_degree, self.dense_candidates, self.lex_candidates, self.posting_df_cap,
                self.posting_source_cap, self.edge_scorer is default_edge_scorer)

    @property
    def _graph_order_exact(self) -> bool:
        """Whether the stored rows are certified for the CURRENT graph parameters: changing any of them directly
        revokes it. A commit that adds or retires units re-ranks every row while this is False."""
        return self._graph_order_cfg is not None and self._graph_order_cfg == self._graph_config()

    @_graph_order_exact.setter
    def _graph_order_exact(self, exact: bool) -> None:
        self._graph_order_cfg = self._graph_config() if exact else None

    def _certify_graph_order(self) -> None:
        """Every stored row was just built, or incrementally repaired from certified ones, under `edge_scorer`."""
        self._graph_order_exact = self.edge_scorer is default_edge_scorer

    # ------------------------------------------------------------------
    # Backward-compatible read views
    # ------------------------------------------------------------------

    @property
    def active_ids(self) -> _ActiveView:
        return _ActiveView(self)

    @property
    def tokenizer_version(self) -> int:
        """Lexical tokenizer version fixed at construction (read-only)."""
        return int(self._tokenizer_version)

    @property
    def _active_line_hashes(self) -> dict[str, tuple[bytes, ...]]:
        store = self.__dict__.get("_line_hash_store")
        if store is None:
            store = self._materialize_line_hashes()
            self.__dict__["_line_hash_store"] = store
        return store

    @_active_line_hashes.setter
    def _active_line_hashes(self, value: dict[str, tuple[bytes, ...]]) -> None:
        self.__dict__["_line_hash_store"] = value
        self.__dict__["_line_hashes_file"] = None

    # A loaded snapshot decodes the three maintenance tables below from its own columns on first use, so a
    # process that only serves never holds them. `None` in a `_*_store` key means "not decoded yet".

    def _decoded(self, key: str, decode: Callable[[], Any]) -> Any:
        store = self.__dict__[key]
        if store is None:
            with self._lock:
                store = self.__dict__[key]
                if store is None:
                    if self._frozen_n != self._n:
                        raise RuntimeError(f"{key}: rows were appended before the saved columns were decoded")
                    store = self.__dict__[key] = decode()
        return store

    @property
    def _live_x_sum(self) -> np.ndarray:
        """Exact FP64 sum of the active raw rows."""
        return self._decoded("_lxs_store", self._sum_live_rows)

    @_live_x_sum.setter
    def _live_x_sum(self, value: np.ndarray) -> None:
        self.__dict__["_lxs_store"] = value

    def _sum_live_rows(self) -> np.ndarray:
        if not self.dense_loaded or self._n_active == 0:
            return np.zeros(self.dim, dtype=np.float64)
        return _sum_rows_f64(self._X, np.flatnonzero(self._active[:self._n]))

    @property
    def _term_source_counts(self) -> Counter[tuple[str, str]]:
        """(term, source) -> its number of posted units, which `posting_source_cap` bounds."""
        return self._decoded("_tsc_store", self._decode_term_source_counts)

    @_term_source_counts.setter
    def _term_source_counts(self, value: Counter[tuple[str, str]]) -> None:
        self.__dict__.update(_tsc_store=value, _tsc_col=None)

    def _decode_term_source_counts(self) -> Counter[tuple[str, str]]:
        if self._tsc_col is None:
            raise TypeError("a frozen view keeps no posting counts")
        return Counter({(self._vocab[t], self._src_names[s]): c for t, s, c in self._tsc_col.tolist()})

    @property
    def postings(self) -> dict[str, dict[int, float]]:
        """Capped inverted postings: term -> {unit id: signature weight}, unit ids ascending."""
        return self._decoded("_postings_store", self._decode_postings)

    @postings.setter
    def postings(self, value: dict[str, dict[int, float]]) -> None:
        self.__dict__.update(_postings_store=value, _sig_posted_col=None)

    def _decode_postings(self) -> dict[str, dict[int, float]]:
        out: dict[str, dict[int, float]] = {}
        voc, off = self._vocab, self._sig_off
        for uid in np.flatnonzero(self._active[:self._n]).tolist():
            a, b = int(off[uid]), int(off[uid + 1])
            for tid, w, posted in zip(self._sig_tid[a:b].tolist(), self._sig_w[a:b].tolist(),
                                      self._sig_posted_col[a:b].tolist()):
                if posted:
                    out.setdefault(voc[tid], {})[uid] = w
        return out

    def _posting_index(self) -> tuple[np.ndarray, np.ndarray]:
        """Undecoded `postings` as `(offsets by term id, positions in _sig_tid / _sig_w)`, a few MB per million
        entries. Within a term the positions, and so the unit ids, ascend."""
        with self._lock:
            index = self.__dict__.get("_posting_index_store")
            if index is None:
                n = self._frozen_n
                live = np.repeat(self._active[:n], np.diff(self._sig_off[:n + 1]))
                at = np.flatnonzero(np.asarray(self._sig_posted_col) & live)
                tids = np.asarray(self._sig_tid)[at]
                off = np.concatenate(([0], np.cumsum(np.bincount(tids, minlength=len(self._vocab)))))
                index = off, at[np.argsort(tids, kind="stable")].astype(np.int32 if live.size < 2**31 else np.int64)
                self.__dict__["_posting_index_store"] = index
        return index

    def _posting_span(self, term: object) -> tuple[int, int]:
        off, tid = self._posting_index()[0], self._vocab_lookup.get(term)
        return (0, 0) if tid is None or tid + 1 >= len(off) else (int(off[tid]), int(off[tid + 1]))

    def _posting_len(self, term: str) -> int:
        """`len(self.postings.get(term, ()))` in O(1), without decoding the table."""
        if (store := self.__dict__["_postings_store"]) is not None:
            return len(store.get(term, ()))
        a, b = self._posting_span(term)
        return b - a

    def _posting(self, term: str) -> Mapping[int, float]:
        """`self.postings.get(term, {})` without decoding the table; read it, never write to it."""
        if (store := self.__dict__["_postings_store"]) is not None:
            return store.get(term, {})
        a, b = self._posting_span(term)
        at = self._posting_index()[1][a:b]
        uids = np.searchsorted(self._sig_off[:self._n + 1], at, side="right") - 1
        return dict(zip(uids.tolist(), self._sig_w[at].tolist()))

    def _decode_for_write(self) -> None:
        """Decode every lazy table while the rows it derives from are unchanged: call before the first mutation."""
        private = self.__dict__["_postings_store"] is None
        self._live_x_sum, self._term_source_counts, self.postings
        self.__dict__.update(_tsc_col=None, _sig_posted_col=None, _posting_index_store=None)  # all decoded: let them go
        if private:  # decoded just now into this snapshot alone: no view can share it
            self._shared.discard("postings")
            self._plist_shared = False

    def _materialize_line_hashes(self) -> dict[str, tuple[bytes, ...]]:
        """Decode the pinned sidecar; a sidecar already pruned (past the grace window) leaves
        no fingerprints, so later edits honestly report delta_status="unknown"."""
        adir = self.__dict__.get("_line_hashes_file")
        if adir is None:
            return {}
        if _parse_line_hash_version(self.__dict__.get("_line_hashes_file_version", 1)) < _LINE_HASH_VERSION_REDACTED:
            return {}  # legacy raw digests: never compared with redacted ones (edits report "unknown")
        off_name, digest_name = self.__dict__.get("_line_hashes_file_names", _LINE_HASH_FILES_LEGACY)
        try:
            off = np.load(adir / off_name, allow_pickle=False)
            digests = np.load(adir / digest_name, allow_pickle=False)
        except FileNotFoundError:
            if not adir.exists():  # whole set pruned past its grace window
                return {}
            raise ValueError(f"incomplete line-hash sidecar in {adir.name} "
                             f"({off_name} and {digest_name} must both exist)") from None
        sources = tuple(self.__dict__.get("_line_hashes_sources", ()))
        if len(set(sources)) != len(sources):
            raise ValueError("line_hash_sources contains duplicate source ids")
        if off.dtype != np.int64 or off.shape != (len(sources) + 1,):
            raise ValueError(f"line_hash_off must be int64 of shape ({len(sources) + 1},) "
                             f"(got {off.dtype} {off.shape})")
        if int(off[0]) != 0 or not np.all(off[1:] >= off[:-1]):
            raise ValueError("line_hash_off must start at 0 and be non-decreasing")
        if digests.dtype != np.uint8 or digests.ndim != 2 or digests.shape[1] != _LINE_DIGEST_BYTES:
            raise ValueError(f"line_hashes must be uint8 of shape (N, {_LINE_DIGEST_BYTES}) "
                             f"(got {digests.dtype} {digests.shape})")
        if int(off[-1]) != int(digests.shape[0]):
            raise ValueError(f"line_hash_off[-1]={int(off[-1])} != {int(digests.shape[0])} digest rows")
        return {
            str(sid): tuple(bytes(r) for r in digests[int(off[i]) : int(off[i + 1])])
            for i, sid in enumerate(sources)
            if not is_withheld_path(str(sid))
        }

    def active_source_ids(self) -> set[str]:
        """Every active source: indexed ones plus observed sources without units (empty files)."""
        return set(self.source_census) | {sid for sid, uids in self.source_to_units.items() if uids}

    @property
    def pointers(self) -> _IndexedView:
        return _IndexedView(self._n, self._pointer_at)

    @property
    def _raw_x(self) -> np.ndarray:
        if self._is_q8:  # FP32 compatibility decode (validated) of the canonical X_hat rows
            return self._decode_x_rows(np.arange(self._n), dtype=np.float32)
        arr = self._X[: self._n]
        buf = np.ascontiguousarray(arr).tobytes()
        return np.frombuffer(buf, dtype=arr.dtype).reshape(arr.shape)

    @property
    def _z_epoch(self) -> np.ndarray:
        if self._is_q8:  # FP32 compatibility decode
            return dequantize_unit_int8(self._Zb[: self._n], self._Zb_inv[: self._n])
        return self._Zb[: self._n]

    # ------------------------------------------------------------------
    # Dense row access (FP32 columns or paired unit-norm INT8 columns)
    # ------------------------------------------------------------------

    @property
    def _is_q8(self) -> bool:
        return self.__dict__.get("dense_storage", "fp32") == "int8"

    def _decode_x_rows(self, idx: Sequence[int] | np.ndarray, *, dtype: Any = np.float64) -> np.ndarray:
        """Canonical raw rows `X_hat[i] = _X[i] * _X_inv[i]` (validated in <= 4096-row chunks).

        float64 is the exact `_X[i].astype(float64) * float(_X_inv[i])` reconstruction every centering
        fit and `_live_x_sum` update uses; FP32 storage returns the stored rows cast to `dtype`."""
        ids = np.asarray(idx, dtype=np.int64).reshape(-1)
        if not self._is_q8:
            return np.asarray(self._X[ids], dtype=dtype)
        out = np.empty((ids.shape[0], self.dim), dtype=dtype)
        for a in range(0, ids.shape[0], _DECODE_CHUNK_ROWS):
            sel = ids[a : a + _DECODE_CHUNK_ROWS]
            q, inv = np.asarray(self._X[sel]), np.asarray(self._X_inv[sel])
            validate_unit_int8_chunk(q, inv)
            out[a : a + sel.shape[0]] = dequantize_unit_int8(q, inv, dtype=dtype)
        return out

    def _x_row64(self, uid: int) -> np.ndarray:
        """One canonical raw row in float64 (the exact `_live_x_sum` add/subtract term)."""
        if not self._is_q8:
            return self._X[uid].astype(np.float64)
        q, inv = self._X[uid], self._X_inv[uid : uid + 1]
        validate_unit_int8_chunk(q, inv)
        return q.astype(np.float64) * float(inv[0])

    def _ensure_raw_q8_validated(self) -> None:
        """Once per lazily loaded FORMAT_V4 instance, before any write path (maintain /
        save): validate EVERY raw INT8 row `0.._n` (tombstones and retired rows included) in bounded
        4096-row chunks, and check the persisted `_live_x_sum` against the canonical float64 sum of
        the active rows. Raises ValueError on corrupt codes or a rigged sum; the flag is set only on
        full success. Read-only serving never calls this (no raw_x_q8 scan)."""
        if not (self._is_q8 and self.dense_loaded) or self.__dict__.get("_raw_q8_validated", True):
            return
        n, active = self._n, self._active
        total = np.zeros(self.dim, dtype=np.float64)
        for a in range(0, n, _DECODE_CHUNK_ROWS):
            b = min(a + _DECODE_CHUNK_ROWS, n)
            q, inv = np.asarray(self._X[a:b]), np.asarray(self._X_inv[a:b])
            validate_unit_int8_chunk(q, inv)
            act = np.asarray(active[a:b], dtype=bool)
            if act.any():
                total += np.sum(dequantize_unit_int8(q[act], inv[act], dtype=np.float64), axis=0, dtype=np.float64)
        tol = max(1e-4, 1e-5 * self._n_active)
        err = float(np.linalg.norm(total - np.asarray(self._live_x_sum, dtype=np.float64))) if self.dim else 0.0
        if not err <= tol:
            raise ValueError(f"{FORMAT_V4} live_x_sum does not match the active raw rows "
                             f"(l2 err={err:.3g} > {tol:.3g}; corrupt or rigged)")
        self.__dict__["_raw_q8_validated"] = True

    @property
    def _mv_q(self) -> _RaggedView:
        return _RaggedView(self._mvq, self._mv_off, self._n)

    @property
    def _mv_s(self) -> _RaggedView:
        return _RaggedView(self._mvs, self._mv_off, self._n)

    @property
    def _sparse_sigs(self) -> _IndexedView:
        return _IndexedView(self._n, lambda i: _SigRow(self, i))

    def _pointer_at(self, i: int) -> AnyPointer:
        meta = self._derived.get(i)
        if meta is not None:
            locator, file_sha, spec = meta
            return DerivedPointer(
                unit_id=i,
                source_id=self._src_names[int(self._p_src[i])],
                source_version=self._ver_names[int(self._p_ver[i])],
                file_sha256=file_sha,
                extractor_spec_sha256=spec,
                locator=locator,
                utf8_start=int(self._p_b0[i]),
                utf8_end=int(self._p_b1[i]),
                derived_span_sha256=self._p_sha[i].decode("ascii"),
                epoch_id=int(self._p_epoch[i]),
                data_version=int(self._p_dv[i]),
            )
        return Pointer(
            unit_id=i,
            source_id=self._src_names[int(self._p_src[i])],
            source_version=self._ver_names[int(self._p_ver[i])],
            byte_start=int(self._p_b0[i]),
            byte_end=int(self._p_b1[i]),
            sha256=self._p_sha[i].decode("ascii"),
            epoch_id=int(self._p_epoch[i]),
            data_version=int(self._p_dv[i]),
            line_start=int(self._p_lstart[i]),
            line_end=int(self._p_lend[i]),
        )

    def _tokens_at(self, i: int) -> tuple[str, ...]:
        a, b = int(self._tok_off[i]), int(self._tok_off[i + 1])
        return tuple(self._vocab[t] for t in self._tok_tid[a:b].tolist())

    def _sig_items(self, uid: int) -> list[tuple[str, float]]:
        a, b = int(self._sig_off[uid]), int(self._sig_off[uid + 1])
        voc = self._vocab
        return [
            (voc[t], w)
            for t, w in zip(self._sig_tid[a:b].tolist(), self._sig_w[a:b].tolist())
        ]

    def _is_active(self, uid: int) -> bool:
        return 0 <= uid < self._n and bool(self._active[uid])

    def _term_id(self, term: str) -> int:
        return _intern(self._vocab, self._vocab_lookup, term)

    def _token_ids(self, tokens: Sequence[str]) -> np.ndarray:
        return np.array(sorted({self._term_id(w) for w in tokens}), dtype=np.int32)

    def _append_unit(
        self,
        unit: RawUnit,
        *,
        x: np.ndarray,
        z: np.ndarray,
        mv_q: np.ndarray,
        mv_s: np.ndarray,
        tok_tids: np.ndarray,
        sig: Mapping[str, float],
        data_version: int,
    ) -> int:
        """Append one unit to every column and return its unit_id."""
        sha = unit.sha256.encode("ascii")
        if len(sha) > 64:
            raise ValueError("sha256 field longer than 64 ascii characters")
        derived_meta = self._check_unit_kind(unit)
        uid = self._n
        need = uid + 1
        dense = self.dense_loaded  # dense-free (v1 BM25-only load): no x / z / sub-span rows at all
        if dense:  # RAM admission first: a rejected append has mutated nothing
            self._reserve_dense_row(need)
        self._active = _grow(self._active, need, False)
        self._p_src = _grow(self._p_src, need)
        self._p_ver = _grow(self._p_ver, need)
        self._p_b0 = _grow(self._p_b0, need)
        self._p_b1 = _grow(self._p_b1, need)
        self._p_lstart = _grow(self._p_lstart, need)
        self._p_lend = _grow(self._p_lend, need)
        self._p_sha = _grow(self._p_sha, need, b"")
        self._p_epoch = _grow(self._p_epoch, need)
        self._p_dv = _grow(self._p_dv, need)
        self._adj_dst = _grow(self._adj_dst, need, -1)
        self._adj_w = _grow(self._adj_w, need)
        self._adj_len = _grow(self._adj_len, need)
        self._mv_off = _grow(self._mv_off, need + 1)
        self._sig_off = _grow(self._sig_off, need + 1)
        self._tok_off = _grow(self._tok_off, need + 1)

        if dense and self._is_q8:
            # `x` / `z` are float rows or pre-quantized (codes, inv_norm) pairs.
            xq, xi = x if isinstance(x, tuple) else quantize_unit_int8(np.asarray(x))
            zq, zi = z if isinstance(z, tuple) else quantize_unit_int8(np.asarray(z))
            self._X[uid], self._X_inv[uid] = xq, xi
            self._Zb[uid], self._Zb_inv[uid] = zq, zi
        elif dense:
            self._X[uid] = x
            self._Zb[uid] = z
        self._p_src[uid] = _intern(self._src_names, self._src_lookup, unit.source_id)
        self._p_ver[uid] = _intern(self._ver_names, self._ver_lookup, unit.source_version)
        self._p_b0[uid] = unit.byte_start
        self._p_b1[uid] = unit.byte_end
        self._p_lstart[uid] = unit.line_start
        self._p_lend[uid] = unit.line_end
        self._p_sha[uid] = sha
        self._p_epoch[uid] = self.epoch_id
        self._p_dv[uid] = data_version
        if derived_meta is not None:
            self._derived[uid] = derived_meta
        self._adj_dst[uid] = -1
        self._adj_w[uid] = 0.0
        self._adj_len[uid] = 0

        a = int(self._mv_off[uid])
        m = int(mv_q.shape[0]) if dense else 0
        if m:
            self._mvq = _grow(self._mvq, a + m)
            self._mvs = _grow(self._mvs, a + m)
            self._mvq[a : a + m] = mv_q
            self._mvs[a : a + m] = mv_s
        self._mv_off[uid + 1] = a + m

        a = int(self._sig_off[uid])
        k = len(sig)
        self._sig_tid = _grow(self._sig_tid, a + k)
        self._sig_w = _grow(self._sig_w, a + k)
        if k:
            self._sig_tid[a : a + k] = [self._term_id(t) for t in sig]
            self._sig_w[a : a + k] = list(sig.values())
        self._sig_off[uid + 1] = a + k

        a = int(self._tok_off[uid])
        k = int(tok_tids.shape[0])
        self._tok_tid = _grow(self._tok_tid, a + k)
        self._tok_tid[a : a + k] = tok_tids
        self._tok_off[uid + 1] = a + k

        self._active[uid] = True
        self._n_active += 1
        self._n = need
        return uid

    def _reserve_dense_row(self, need: int) -> None:
        """Make the dense columns privately writable with leading capacity >= `need`.

        Each column is reallocated at most once (growth already detaches it from any frozen view), and the
        summed bytes of every new array are admitted before the first allocation or `_shared` change."""
        plan: list[str] = []
        nbytes = 0
        for name in ("_X", "_X_inv", "_Zb", "_Zb_inv"):
            arr = getattr(self, name)
            if arr is None:  # FP32 storage has no inv-norm columns
                continue
            cap = arr.shape[0]
            if need > cap:
                rows = max(int(need), 2 * cap, 16)  # `_grow`'s amortized capacity
            elif not arr.flags.writeable or (name in ("_X", "_X_inv") and name in self._shared):
                rows = cap
            else:
                continue
            plan.append(name)
            nbytes += rows * int(np.prod(arr.shape[1:], dtype=np.int64)) * arr.itemsize
        if not plan:
            return
        _admit_dense_host_bytes(nbytes, "dense row append")
        for name in plan:
            arr = getattr(self, name)
            setattr(self, name, _grow(arr, need) if need > arr.shape[0] else np.array(arr))
            self._shared.discard(name)

    def _check_unit_kind(self, unit: RawUnit) -> tuple[str, str, str] | None:
        """None for a raw unit; the validated `(locator, file_sha256, spec)` row of a derived one."""
        if unit.kind == "raw":
            if unit.locator or unit.file_sha256 or unit.extractor_spec_sha256:
                raise ValueError("raw unit carries derived container fields")
            return None
        if unit.kind != "derived":
            raise ValueError(f"unknown unit kind {unit.kind!r}")
        if self.tokenizer_version != TOKENIZER_VERSION_V3:
            raise ValueError("derived container units require a tokenizer-v3 lineage (fail-closed)")
        container, _idx = parse_locator(unit.locator)
        if container != container_kind(unit.source_id):
            raise ValueError(f"derived locator {unit.locator!r} does not match source {unit.source_id!r}")
        for name in ("file_sha256", "extractor_spec_sha256", "sha256"):
            if not _HEX64_RE.fullmatch(getattr(unit, name)):
                raise ValueError(f"derived unit {name} must be a 64-char lowercase hex digest")
        if unit.source_version != unit.file_sha256[:16]:
            raise ValueError("derived unit source_version must be its file_sha256 prefix")
        if not 0 <= int(unit.byte_start) < int(unit.byte_end) or unit.line_start or unit.line_end:
            raise ValueError("derived unit needs a non-empty UTF-8 span and no line span")
        return unit.locator, unit.file_sha256, unit.extractor_spec_sha256

    def _post_unit(self, uid: int, source_id: str, sig: Mapping[str, float]) -> None:
        """Insert uid into capped postings (per-source fan-out cap)."""
        for term, w in sig.items():
            key = (term, source_id)
            if self._term_source_counts[key] < self.posting_source_cap:
                self._plist_for_write(term, create=True)[uid] = w
                self._term_source_counts[key] += 1

    # ------------------------------------------------------------------
    # Copy-on-write frozen read views
    # ------------------------------------------------------------------

    def _own(self, *names: str) -> None:
        """Detach containers shared with a frozen view before mutating them in place."""
        shared = self._shared
        if not shared:
            return
        pairs = {"_X": "_X_inv", "_X_inv": "_X", "_Zb": "_Zb_inv", "_Zb_inv": "_Zb"}
        names = tuple(dict.fromkeys(n2 for n in names for n2 in ((n, pairs[n]) if n in pairs else (n,))))
        for name in names:
            if name not in shared:
                continue
            shared.discard(name)
            obj = getattr(self, name, None)
            if obj is None:  # FP32 storage has no inv-norm columns
                continue
            if name == "source_to_units":
                new: Any = defaultdict(list, obj)
            elif isinstance(obj, dict):
                new = dict(obj)
            elif isinstance(obj, list):
                new = [list(row) for row in obj]
            else:
                new = np.array(obj)
            setattr(self, name, new)

    def _plist_for_write(self, term: str, *, create: bool = False) -> dict[int, float] | None:
        """Return a privately owned posting list for term (copying it if a view shares it)."""
        self._own("postings")
        plist = self.postings.get(term)
        if plist is None:
            if not create:
                return None
            plist = {}
            self.postings[term] = plist
            if self._plist_shared:
                self._owned_terms.add(term)
        elif self._plist_shared and term not in self._owned_terms:
            plist = dict(plist)
            self.postings[term] = plist
            self._owned_terms.add(term)
        return plist

    def _freeze_copy_bytes(self) -> int:
        """Conservative host bytes `freeze()` copies before it returns (0 for a view that already is frozen):
        the FP64 live sum, the save-lineage and build-timing tables, and the view's own containers."""
        if self.frozen:
            return 0
        tables = (self.__dict__, self.build_timings, self.__dict__.get("_disk_bases", {}), _COW_FIELDS)
        return self.dim * 8 + 2 * sum(map(sys.getsizeof, tables)) + _FREEZE_OVERHEAD_BYTES

    def freeze(self) -> "AtlasSnapshot":
        """Return an immutable O(1) read view of the current state (copy-on-write).

        The view shares column storage with this snapshot. Columns are append-only
        above the frozen unit count, and every container maintain() mutates in place
        below it is detached by the live snapshot on first write (``_COW_FIELDS``,
        inner posting lists, drift sums), so the view stays bit-identical while the
        live snapshot keeps changing.
        """
        with self._lock:
            if self.frozen:
                return self
            view = object.__new__(_FrozenSnapshot)
            state = dict(self.__dict__)
            state.update(
                _lock=threading.RLock(),
                # The backing keys, never the properties: a table not decoded yet stays so in the view, which
                # can decode its own from the columns it pins.
                _lxs_store=None if self._lxs_store is None else self._lxs_store.copy(),
                _tsc_store=None,
                _tsc_col=None,
                _frozen_n=self._n,
                _posting_index_store=None,
                _shared=set(),
                _plist_shared=False,
                _owned_terms=set(),
                build_timings=dict(self.build_timings),
                _frozen_vocab_len=len(self._vocab),
                _frozen_src_len=len(self._src_names),
                _frozen_ver_len=len(self._ver_names),
                # Independent save lineage: the view must not inherit the live writer's
                # later CAS tokens (that would let a stale view restore withdrawn units).
                _disk_bases=dict(self.__dict__.get("_disk_bases", {})),
            )
            view.__dict__.update(state)
            self._X.setflags(write=False)
            if self._X_inv is not None:
                self._X_inv.setflags(write=False)
            self._Zb.setflags(write=False)
            if self.__dict__.get("_Zb_inv") is not None:
                self._Zb_inv.setflags(write=False)
            self._shared = set(_COW_FIELDS)
            self._plist_shared = True
            self._owned_terms = set()
            return view

    def _fork_mutable(self) -> "AtlasSnapshot":
        """Create a cheap mutable candidate for transactional maintenance.

        Append-only columns and untouched graph/posting containers stay shared;
        fields that maintenance may rewrite below the current unit count detach
        on first write. Small lookup tables and counters are copied eagerly.
        The caller must hold ``_lock`` until it either adopts or discards the
        candidate.
        """
        if self.frozen:
            raise TypeError("frozen AtlasSnapshot views are read-only")
        state = dict(self.__dict__)
        for name in ("_frozen_vocab_len", "_frozen_src_len", "_frozen_ver_len"):
            state.pop(name, None)
        state.update(
            _lock=self._lock,
            _shared=set(_COW_FIELDS) - {"source_to_units"},
            _plist_shared=True,
            _owned_terms=set(),
            build_timings=dict(self.build_timings),
            # A table the live snapshot has not decoded is decoded by the candidate alone, before it writes.
            _lxs_store=None if self._lxs_store is None else self._lxs_store.copy(),
            _tsc_store=None if self._tsc_store is None else Counter(self._tsc_store),
            _frozen_n=self._n,
            _src_names=list(self._src_names),
            _src_lookup=dict(self._src_lookup),
            _ver_names=list(self._ver_names),
            _ver_lookup=dict(self._ver_lookup),
            _vocab=list(self._vocab),
            _vocab_lookup=dict(self._vocab_lookup),
            _derived=dict(self._derived),
            # Maintenance removes old source entries and appends only to new
            # entries; existing per-source lists are never mutated in place.
            source_to_units=defaultdict(list, self.source_to_units),
            # Own save lineage: a candidate whose commit fails must not advance the live CAS base.
            _disk_bases=dict(self.__dict__.get("_disk_bases", {})),
        )
        candidate = object.__new__(AtlasSnapshot)
        candidate.__dict__.update(state)
        return candidate

    def _adopt_mutable(self, candidate: "AtlasSnapshot") -> None:
        """Commit a successful candidate while preserving this snapshot object."""
        if candidate.frozen or candidate._lock is not self._lock:
            raise ValueError("candidate must be a mutable fork of this snapshot")
        self.__dict__ = candidate.__dict__

    def _name_table_lens(self) -> tuple[int, int, int]:
        return len(self._vocab), len(self._src_names), len(self._ver_names)

    # ------------------------------------------------------------------
    # Epoch-pinned helpers
    # ------------------------------------------------------------------

    def center_vector(self, x: np.ndarray) -> np.ndarray:
        """Apply frozen epoch centering z = (x - mu_e) / ||x - mu_e||."""
        diff = np.asarray(x, dtype=np.float32) - self.mu_epoch
        n = float(np.linalg.norm(diff))
        if n < 1e-8:
            if self._is_q8:  # unit-normalized x (zero vector stays zero), as INT8 rows are unit-norm
                xf = np.asarray(x, dtype=np.float32)
                xn = float(np.linalg.norm(xf.astype(np.float64)))
                return (xf / np.float32(xn)).astype(np.float32) if xn > 0.0 else np.zeros_like(xf)
            return np.asarray(x, dtype=np.float32).copy()
        return (diff / n).astype(np.float32, copy=False)

    def center_matrix(self, X: np.ndarray) -> np.ndarray:
        """Batched, bit-identical `center_vector` over rows of X."""
        X = np.asarray(X, dtype=np.float32)
        D = X - self.mu_epoch
        norms = np.linalg.norm(D.astype(np.float64), axis=1)
        out = np.empty_like(D, dtype=np.float32)
        ok = norms >= 1e-8
        out[ok] = D[ok] / norms[ok].astype(np.float32)[:, None]
        if self._is_q8 and (~ok).any():
            Xb = X[~ok]
            xn = np.linalg.norm(Xb.astype(np.float64), axis=1)
            nz = xn > 0.0
            fb = np.zeros_like(Xb)
            fb[nz] = Xb[nz] / xn[nz].astype(np.float32)[:, None]
            out[~ok] = fb
        else:
            out[~ok] = X[~ok]
        return out

    def _fit_epoch_center(self, X: np.ndarray | _ActiveRawRows) -> None:
        """Freeze mu_e from raw unit vectors X.

        INT8 storage passes the canonical float64 X_hat rows. A degenerate epoch (no rows, a single
        row, identical or sub-LSB-identical rows: max_i ||X_i - mu|| < 1e-6) keeps mu_e = 0,
        so centering never turns quantization noise into the routing direction."""
        if self._is_q8:
            n = int(X.shape[0])
            mu64 = _sum_rows_f64(X, chunk_size=_DECODE_CHUNK_ROWS) / n if n else np.zeros(self.dim, dtype=np.float64)
            max_disp = 0.0
            for a in range(0, n, _DECODE_CHUNK_ROWS):
                blk = np.asarray(X[a : a + _DECODE_CHUNK_ROWS], dtype=np.float64) - mu64
                max_disp = max(max_disp, float(np.max(np.linalg.norm(blk, axis=1))))
                del blk  # never alive beside the next decoded block
            if n == 0 or max_disp < 1e-6:
                self.mu_epoch = np.zeros(self.dim, dtype=np.float32)
                return
            self.mu_epoch = mu64.astype(np.float32)
        else:
            self.mu_epoch = X.mean(axis=0).astype(np.float32)

    def _compute_sparse_sig(
        self, tokens: Sequence[str], *, allow_novel: bool = True
    ) -> dict[str, float]:
        """Compute normalized top-L rare-IDF sparse signature under frozen idf_epoch.

        Common terms (df > effective_df_cap(n, posting_df_cap)) are recorded with idf_epoch[w] == 0.0 so they
        can never masquerade as rare novel terms. During initial epoch build, allow_novel=False
        also skips df==1 singletons so they cannot crowd out cross-document bridge terms.
        """
        if not tokens:
            return {}
        uniq = set(tokens)
        scored: list[tuple[float, str]] = []
        default_idf = math.log(max(self.epoch_unit_count, 2) + 1.0)
        for w in uniq:
            idf = self.idf_epoch.get(w)
            if idf is None:
                if not allow_novel:
                    continue
                idf = default_idf
            if idf > 0.0:
                scored.append((idf * idf, w))
        if not scored:
            return {}
        scored.sort(key=lambda p: (-p[0], p[1]))
        top = scored[: self.sparse_top_l]
        norm = math.sqrt(sum(w * w for w, _ in top))
        if norm <= 1e-12:
            return {}
        return {t: float(w / norm) for w, t in top}

    def _z_views(self) -> tuple[int, int, np.ndarray, np.ndarray, np.ndarray]:
        """Return the cached (data_version, n, active_ids, Z_active, id_to_pos) tuple.

        INT8 storage: Z_active is the active INT8 code matrix; `_z_inv_view()` is its paired
        float32 inv-norm column (same cache entry, same active positions)."""
        return self._z_views_full()[:5]

    def _z_inv_view(self) -> np.ndarray | None:
        """Active-position inv-norm column paired with `_z_views()[3]` (None for FP32 storage)."""
        return self._z_views_full()[5]

    def _z_views_full(self) -> tuple[int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
        c = self._zcache
        if c is not None and c[0] == self.data_version and c[1] == self._n:
            return c if len(c) == 6 else (*c, None)
        n = self._n
        active_count = int(np.count_nonzero(self._active[:n]))
        dense_bytes = 0
        if self.dense_loaded:
            if self._is_q8:
                codes, inv = self._Zb, self._Zb_inv
                if not (active_count == n and not codes.flags.writeable and not inv.flags.writeable):
                    dense_bytes = active_count * (int(self.dim) * np.dtype(np.int8).itemsize
                                                   + np.dtype(np.float32).itemsize)
            elif not (active_count == n and not self._Zb.flags.writeable):
                dense_bytes = active_count * int(self.dim) * np.dtype(np.float32).itemsize
        # `flatnonzero` first creates int64 IDs, then `astype` creates the retained int32 IDs while
        # that temporary is still alive. Admit both at peak, plus the persistent id_to_pos column.
        projected = (active_count * (np.dtype(np.int64).itemsize + np.dtype(np.int32).itemsize)
                     + n * np.dtype(np.int32).itemsize + dense_bytes)
        if projected:
            from atlas.ram_guard import admit_host_ram_allocation
            admit_host_ram_allocation(projected, "active-row serving view gather")
        ids = np.flatnonzero(self._active[:n]).astype(np.int32)
        if self._is_q8:
            codes, inv = self._Zb, self._Zb_inv
            if not self.dense_loaded:
                Zq = np.zeros((0, self.dim), dtype=np.int8)
                Zi = np.zeros(0, dtype=np.float32)
            elif ids.size == n and not codes.flags.writeable and not inv.flags.writeable:
                # Contiguous 0..n-1 over read-only (frozen / mmapped) backings: zero-copy views.
                Zq, Zi = codes[:n], inv[:n]
            elif ids.size:
                Zq = np.ascontiguousarray(codes[ids], dtype=np.int8)
                Zi = np.ascontiguousarray(inv[ids], dtype=np.float32)
            else:
                Zq = np.zeros((0, self.dim), dtype=np.int8)
                Zi = np.zeros(0, dtype=np.float32)
            id_to_pos = np.full(n, -1, dtype=np.int32)
            id_to_pos[ids] = np.arange(ids.size, dtype=np.int32)
            c6 = (self.data_version, n, ids, Zq, id_to_pos, Zi)
            self._zcache = c6
            return c6
        backing = self._Zb
        if not self.dense_loaded:
            Z = np.zeros((0, self.dim), dtype=np.float32)  # dense-free: no rows to expose (z_for fails closed)
        elif ids.size == n and not backing.flags.writeable:
            # flatnonzero proves the active ids are contiguous 0..n-1 here. A frozen,
            # already-read-only backing can be exposed as a view without enabling writes.
            Z = backing[:n]
        elif ids.size:
            Z = np.ascontiguousarray(backing[ids], dtype=np.float32)
        else:
            Z = np.zeros((0, self.dim), dtype=np.float32)
        id_to_pos = np.full(n, -1, dtype=np.int32)
        id_to_pos[ids] = np.arange(ids.size, dtype=np.int32)
        c = (self.data_version, n, ids, Z, id_to_pos)
        self._zcache = c
        return (*c, None)

    def active_frozenset(self) -> frozenset[int]:
        """Compatibility only: materializes a fresh frozenset of active unit ids on every call (no
        cache). The engine pins membership from the active-id columns and never calls this."""
        return frozenset(map(int, self._z_views()[2]))

    # ------------------------------------------------------------------
    # Graph row access (bounded degree <= max_degree, lazy provider)
    # ------------------------------------------------------------------

    def get_row(self, uid: int) -> dict[int, float]:
        """Return bounded outgoing adjacency row for uid (delta overrides base)."""
        uid = int(uid)
        if not self._is_active(uid):
            return {}
        row = self._delta_adj.get(uid)
        if row is not None:
            # Match base-row semantics: no writable alias to a retained snapshot.
            return dict(row)
        k = int(self._adj_len[uid])
        if k == 0:
            return {}
        return dict(zip(self._adj_dst[uid, :k].tolist(), self._adj_w[uid, :k].tolist()))

    def _write_base_row(self, uid: int, row: Mapping[int, float]) -> None:
        self._own("_adj_dst", "_adj_w", "_adj_len")
        k = len(row)
        self._adj_dst[uid] = -1
        self._adj_w[uid] = 0.0
        if k:
            self._adj_dst[uid, :k] = list(row.keys())
            self._adj_w[uid, :k] = list(row.values())
        self._adj_len[uid] = k

    def _delta_limit(self) -> int:
        return max(4096, self._n // 8)

    def _compact_delta(self) -> None:
        """Fold the delta overlay into the fixed-width base (get_row is unchanged)."""
        for uid, row in self._delta_adj.items():
            self._write_base_row(uid, row)
        self._shared.discard("_delta_adj")
        self._delta_adj = {}

    def _set_row(self, uid: int, row: dict[int, float], *, to_base: bool = False) -> None:
        uid = int(uid)
        # Enforce strict degree bound
        if len(row) > self.max_degree:
            top = sorted(row.items(), key=lambda kv: (-kv[1], kv[0]))[: self.max_degree]
            row = dict(top)
        if to_base:
            self._write_base_row(uid, row)
            if uid in self._delta_adj:
                self._own("_delta_adj")
                self._delta_adj.pop(uid, None)
        else:
            self._own("_delta_adj")
            self._delta_adj[uid] = dict(row)
            if len(self._delta_adj) > self._delta_limit():
                self._compact_delta()

    def _widen_graph_rows(self) -> None:
        """Give the base adjacency `max_degree` columns after the bound was raised above its stored width, so every
        rebuilt row fits it. Maintenance candidates only: admitted first, then rebound, never written in place."""
        rows, width = self._adj_dst.shape
        if self.max_degree <= width:
            return
        _admit_dense_host_bytes(
            rows * self.max_degree * (self._adj_dst.itemsize + self._adj_w.itemsize), "graph row widening")
        for name, fill in (("_adj_dst", -1), ("_adj_w", 0)):
            stored = getattr(self, name)
            wide = np.full((rows, self.max_degree), fill, dtype=stored.dtype)
            wide[:, :width] = stored
            setattr(self, name, wide)
            self._shared.discard(name)

    def _graph_storage_is_disabled(self) -> bool:
        """Whether this snapshot has a structurally empty, zero-degree graph.

        Checking stored row widths as well as ``max_degree`` avoids skipping
        cleanup if a populated snapshot's configuration was changed in memory.
        Requiring an empty delta keeps the fast path away from legacy or
        otherwise inconsistent snapshots that still carry row overrides.
        """
        row_capacity = int(self._adj_dst.shape[0]) if self._adj_dst.ndim == 2 else -1
        return (
            self.max_degree == 0
            and row_capacity >= self._n
            and self._adj_dst.shape == (row_capacity, 0)
            and self._adj_w.shape == (row_capacity, 0)
            and self._adj_len.shape == (row_capacity,)
            and not self._delta_adj
        )

    def _clear_row(self, uid: int) -> None:
        self._own("_delta_adj", "_adj_dst", "_adj_w", "_adj_len")
        self._delta_adj.pop(uid, None)
        self._adj_dst[uid] = -1
        self._adj_w[uid] = 0.0
        self._adj_len[uid] = 0

    # Incremental graph invalidation. Each pass sets, in one bool mask over the unit ids, the surviving rows
    # whose bounded candidate set may have changed; `_maintain_in_place` then rebuilds every marked row once,
    # with the ordinary row builder. Marking too many rows only costs work; marking too few leaves a stale row.

    def _repair_workspace(self, n_new: int) -> tuple[np.ndarray, np.ndarray]:
        """`(repair, postings_before)` of one incremental commit appending `n_new` units: the row mask, and per
        term id its posting length before the commit's first write to it (-1: not written). A term first seen in
        this commit needs no entry: only appended units, always rebuilt, can hold it."""
        return np.zeros(self._n + n_new, dtype=np.bool_), np.full(len(self._vocab), -1, dtype=np.int32)

    def _incoming_rows(self, retired: Sequence[int], repair: np.ndarray) -> None:
        """Mark the units whose effective row points into `retired` (blockwise reverse lookup)."""
        if not retired:
            return
        n = self._n
        gone = np.zeros(n, dtype=np.bool_)
        gone[np.asarray(retired, dtype=np.int64)] = True
        delta = self._delta_adj
        for a in range(0, n, _ACTIVE_SCAN_ROWS):
            dst = self._adj_dst[a:min(a + _ACTIVE_SCAN_ROWS, n)]
            for u in (np.flatnonzero((gone[dst] & (dst >= 0)).any(axis=1)) + a).tolist():
                if u not in delta:  # else the base row is overridden
                    repair[u] = True
        for u, row in delta.items():
            if any(gone[d] for d in row):
                repair[u] = True

    def _changed_terms(self, before: np.ndarray, old_cap: int) -> np.ndarray | None:
        """Mask, over the vocabulary known before this commit, of the terms whose eligible posting changed, or None.

        Terms first seen in this commit are left out: only appended units, always rebuilt, can hold them, so the
        mask never outgrows the vocabulary the commit was admitted for.

        `before` holds, per term known before this commit, the length of its posting before the first write (-1:
        never written). A written posting counts when it is eligible (within the document-frequency cap) before or
        after; an unwritten one only when the cap itself, which follows the active count, moved across its length."""
        new_cap = effective_df_cap(self._n_active, self.posting_df_cap)
        mask = np.zeros(before.size, dtype=np.bool_)
        for a in range(0, before.size, _TERM_SCAN_ROWS):
            for tid in (np.flatnonzero(before[a:a + _TERM_SCAN_ROWS] >= 0) + a).tolist():
                if 0 < before[tid] <= old_cap or 0 < len(self.postings.get(self._vocab[tid], ())) <= new_cap:
                    mask[tid] = True
        if new_cap != old_cap:
            low, high = sorted((old_cap, new_cap))
            for term, plist in self.postings.items():
                if low < len(plist) <= high and (tid := self._vocab_lookup[term]) < before.size:
                    mask[tid] = True
        return mask if mask.any() else None

    def _mark_signature_owners(self, terms: np.ndarray, n_prev: int, repair: np.ndarray) -> None:
        """Mark every active unit below `n_prev` whose sparse signature holds one of `terms` (a `_changed_terms` mask,
        which covers every term such a unit can hold). Posting membership is not enough: `posting_source_cap` keeps
        units out of postings their own rows still query."""
        off = self._sig_off
        for a in range(0, n_prev, _EDGE_BATCH_ROWS):
            b = min(a + _EDGE_BATCH_ROWS, n_prev)
            if not self._active[a:b].any():
                continue  # retired history only
            start = int(off[a])
            hits = np.flatnonzero(terms[self._sig_tid[start:int(off[b])]]) + start
            owners = np.searchsorted(off[a:b + 1], hits, side="right") - 1 + a
            repair[owners[self._active[owners]]] = True

    def _mark_reverse_dense(self, moved: Sequence[int], n_prev: int, repair: np.ndarray) -> None:
        """Mark the surviving rows below unit `n_prev` whose dense candidates may include one of `moved`.

        The builder keeps the top `dense_candidates + 1` active units (itself included) by exact FP64 score, then
        unit id. A row is untouched only when that many survivors provably beat its best score over `moved`; they
        are counted in bounded blocks until that is proven. FP32 scores within rounding of the bar never count, so
        every ambiguous row is rebuilt; an untouched one keeps its incumbents, whose exact order cannot change."""
        need = self.dense_candidates + 1
        if need <= 0:
            return  # no dense candidate is ever retrieved
        _, _, ids, Z, _ = self._z_views()
        Zf: Any = self._Zb
        if self._is_q8:
            Z, Zf = Int8UnitRows(Z, self._z_inv_view()), Int8UnitRows(self._Zb, self._Zb_inv)
        max_block = _DECODE_CHUNK_ROWS if self._is_q8 else _EDGE_COL_BLOCK
        moved_ids = np.asarray(moved, dtype=np.int64)
        n_surv = int(np.searchsorted(ids, n_prev))
        tol = 2.0 * _dense_score_tolerance(self.dim)
        for a in range(0, n_surv, _EDGE_BATCH_ROWS):
            rows = ids[a:min(a + _EDGE_BATCH_ROWS, n_surv)]
            rows = rows[~repair[rows]]
            if not rows.size:
                continue
            Q = Zf[rows]
            bar = np.full(rows.size, -np.inf, dtype=np.float32)
            for m in range(0, moved_ids.size, _EDGE_BATCH_ROWS):
                block = _score_block(Q, Zf[moved_ids[m:m + _EDGE_BATCH_ROWS]])
                np.maximum(bar, block.max(axis=1), out=bar)
            bar += tol
            ahead = np.zeros(rows.size, dtype=np.int64)
            lo, width = 0, _SCREEN_FIRST_BLOCK
            while lo < n_surv and rows.size:
                hi = min(lo + min(width, max_block), n_surv)
                ahead += np.count_nonzero(_score_block(Q, Z[lo:hi]) > bar[:, None], axis=1)
                open_ = ahead < need
                if not open_.all():
                    rows, Q, bar, ahead = rows[open_], Q[open_], bar[open_], ahead[open_]
                lo, width = hi, 2 * width
            repair[rows] = True

    def _build_lexical_csr(
        self, active_ids_arr: np.ndarray, id_to_pos: np.ndarray, df_cap: int
    ) -> tuple[Any, np.ndarray]:
        """Return (M_post [|V|, n_act] FP64 CSR, row_nonempty) of eligible rare-term postings.

        Applies exactly the dict-path filters: a posting list is eligible iff
        0 < len(plist) <= df_cap (measured BEFORE dropping inactive units), and an entry
        (v, wv) survives iff act[v] and wv > 0.0. Columns are active positions, so column
        order equals ascending unit-id order.
        """
        from scipy.sparse import csr_matrix

        voc = self._vocab
        postings = self.postings
        act = self._active
        n_voc = len(voc)
        n_act = len(active_ids_arr)
        n_sig = int(self._sig_off[self._n])
        # Only terms that appear in some signature can ever be queried.
        sig_tids = np.unique(np.asarray(self._sig_tid[:n_sig], dtype=np.int64)).tolist()

        # Pass 1: count raw entries of eligible posting lists.
        row_raw = np.zeros(n_voc, dtype=np.int64)
        for tid in sig_tids:
            plist = postings.get(voc[tid])
            if plist and len(plist) <= df_cap:
                row_raw[tid] = len(plist)
        total = int(row_raw.sum())
        keys = np.empty(total, dtype=np.int64)
        vals = np.empty(total, dtype=np.float64)

        # Pass 2: fill typed arrays (row-major, so rows stay contiguous after masking).
        o = 0
        for tid in np.flatnonzero(row_raw).tolist():
            plist = postings[voc[tid]]
            k = int(row_raw[tid])
            keys[o : o + k] = np.fromiter(plist.keys(), dtype=np.int64, count=k)
            vals[o : o + k] = np.fromiter(plist.values(), dtype=np.float64, count=k)
            o += k

        in_range = keys < act.shape[0]
        keep = np.zeros(total, dtype=np.bool_)
        keep[in_range] = act[keys[in_range]]
        keep &= vals > 0.0
        row_of = np.repeat(np.arange(n_voc, dtype=np.int64), row_raw)
        row_len = np.bincount(row_of[keep], minlength=n_voc)
        indptr = np.zeros(n_voc + 1, dtype=np.int32)
        np.cumsum(row_len, out=indptr[1:])
        indices = id_to_pos[keys[keep]].astype(np.int32)
        M_post = csr_matrix(
            (vals[keep], indices, indptr), shape=(n_voc, n_act), dtype=np.float64
        )
        return M_post, row_len > 0

    def _lexical_top_csr(
        self,
        sub: Sequence[int],
        M_post: Any,
        row_nonempty: np.ndarray,
        id_to_pos: np.ndarray,
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """Top lex_candidates (cols, vals) per unit in sub via one FP64 sparse matmul.

        Q rows keep each unit's signature-term order (never sorted), so SciPy accumulates
        sum(wu * wv) per column in the same order as the dict path: bit-identical scores.
        Selection is by (-val, unit_id), with unit_id order == column order.
        """
        from scipy.sparse import csr_matrix

        sig_off = self._sig_off
        tid_parts: list[np.ndarray] = []
        w_parts: list[np.ndarray] = []
        q_ptr = np.zeros(len(sub) + 1, dtype=np.int32)
        for i, u in enumerate(sub):
            a, b = int(sig_off[u]), int(sig_off[u + 1])
            t = np.asarray(self._sig_tid[a:b], dtype=np.int64)
            m = row_nonempty[t]
            tid_parts.append(t[m])
            w_parts.append(np.asarray(self._sig_w[a:b], dtype=np.float64)[m])
            q_ptr[i + 1] = q_ptr[i] + tid_parts[-1].shape[0]
        q_idx = np.concatenate(tid_parts).astype(np.int32) if tid_parts else np.zeros(0, np.int32)
        q_val = np.concatenate(w_parts) if w_parts else np.zeros(0, np.float64)
        Q_sub = csr_matrix(
            (q_val, q_idx, q_ptr), shape=(len(sub), M_post.shape[0]), dtype=np.float64
        )
        L_sub = Q_sub @ M_post
        L_ptr, L_idx, L_val = L_sub.indptr, L_sub.indices, L_sub.data
        k = self.lex_candidates
        out: list[tuple[np.ndarray, np.ndarray]] = []
        for i, u in enumerate(sub):
            s, e = int(L_ptr[i]), int(L_ptr[i + 1])
            cols = L_idx[s:e]
            vals = L_val[s:e]
            m = (vals > 0.0) & (cols != id_to_pos[u])
            cols, vals = cols[m], vals[m]
            if k == 0:
                cols, vals = cols[:0], vals[:0]
            elif k > 0 and cols.shape[0] > k:
                # Keep every entry tied with the k-th value, then exact (-val, col) order.
                thr = -np.partition(-vals, k - 1)[k - 1]
                m = vals >= thr
                cols, vals = cols[m], vals[m]
            order = np.lexsort((cols, -vals))[:k]
            out.append((cols[order], vals[order]))
        return out

    def _build_edges_for_units(
        self,
        target_uids: Sequence[int],
        *,
        to_base: bool = False,
        _force_lexical_csr: bool | None = None,
        _dense_phase_stats: dict[str, Any] | None = None,
    ) -> None:
        """Build bounded-degree co-inspection rows for selected target units.

        Dense candidate retrieval scans every active candidate for each target in bounded
        blocks, so a full base build still performs quadratic pairwise work. Candidates are ordered by exact
        FP64 dot products (`_topk_exact`), so a row depends only on the active vectors, never on the shape of
        the matrices they were scored in. Target batches of >= 64 units score rare-term candidates with an
        FP64 sparse matmul (when all signature weights are positive); smaller batches use the posting dicts.
        Both lexical paths produce identical rows. _force_lexical_csr overrides the choice (tests).
        """
        if len(target_uids) == 0 or self._n_active <= 1 or self.max_degree <= 0:
            for u in target_uids:
                self._set_row(int(u), {}, to_base=to_base)
            return

        valid_targets = [int(u) for u in target_uids if self._is_active(int(u))]
        use_csr = _force_lexical_csr
        if use_csr is None:
            use_csr = len(valid_targets) >= 64 and self.lex_candidates >= 0
            if use_csr:
                # Dict path keeps non-positive lex sums that the CSR path drops; signature
                # weights are positive by construction, but stay exact if that ever breaks.
                n_sig = int(self._sig_off[self._n])
                use_csr = not bool((np.asarray(self._sig_w[:n_sig]) <= 0.0).any())
        for u, row in AtlasSnapshot._iter_exact_rows(
            self, valid_targets, self.max_degree, use_csr=use_csr, _dense_phase_stats=_dense_phase_stats,
        ):
            self._set_row(u, row, to_base=to_base)

    def build_exact_rows_readonly(
        self, target_uids: Sequence[int], *, degree: int = 16, eligible_units: np.ndarray | None = None,
    ) -> dict[int, dict[int, float]]:
        """The rows `_build_edges_for_units` would store for `target_uids` at `max_degree=degree`, returned only.

        `{uid: {neighbour: weight}}`, neighbours best first, by the shared exact row builder, whatever graph this
        snapshot stores (a flat `max_degree=0` generation included). An inactive uid, a corpus of at most one
        active unit and `degree <= 0` give an empty row. `eligible_units` (bool by unit id) limits which units can be
        neighbours, before any list of candidates is cut to length. Nothing is stored, cached or written on the snapshot;
        the scoring workspace is admitted against host RAM first. Dense-free snapshots raise ValueError."""
        if isinstance(degree, bool) or not isinstance(degree, (int, np.integer)):
            raise ValueError(f"degree must be an integer (got {degree!r})")
        with self._lock:
            if not self.dense_loaded:
                raise ValueError("build_exact_rows_readonly: snapshot was loaded with load_dense=False (fail-closed)")
            rows: dict[int, dict[int, float]] = {int(u): {} for u in target_uids}
            targets = [u for u in rows if self._is_active(u)]
            if not targets or self._n_active <= 1 or degree <= 0:
                return rows
            _admit_dense_host_bytes(
                _graph_dense_peak_bytes(self._n_active, self.dim, n_total=self._n, topk=self.dense_candidates + 1,
                                        q8=self._is_q8 or eligible_units is not None, targets=len(targets)),
                "read-only graph rows",
            )
            zcache = self._zcache
            try:
                rows.update(self._iter_exact_rows(targets, int(degree), eligible_units=eligible_units))
            finally:
                self._zcache = zcache  # a cold snapshot stays cold
            return rows

    def _iter_exact_rows(
        self,
        valid_targets: Sequence[int],
        degree: int,
        *,
        use_csr: bool = False,
        eligible_units: np.ndarray | None = None,
        _dense_phase_stats: dict[str, Any] | None = None,
    ) -> Iterator[tuple[int, dict[int, float]]]:
        """`(uid, row)` of every active target, in order: the ONE exact row builder. It reads the snapshot (and may
        fill its `_z_views` cache) and never writes a graph, posting or unit column. `eligible_units` is for the
        posting path only (`use_csr=False`)."""
        if use_csr and eligible_units is not None:
            raise ValueError("eligible_units requires use_csr=False")
        _, _, active_ids_arr, Z, id_to_pos = self._z_views()
        n_act = len(active_ids_arr)
        act = self._active
        Zf = self._Zb
        col_block = _EDGE_COL_BLOCK
        if getattr(self, "dense_storage", "fp32") == "int8":
            # Never multiply raw INT8 codes: decode rows on access (<= 4096-row candidate blocks).
            Z = Int8UnitRows(Z, self._z_inv_view())
            Zf = Int8UnitRows(self._Zb, self._Zb_inv)
            col_block = _DECODE_CHUNK_ROWS
        voc = self._vocab
        pos_cache: dict[str, dict[int, int]] = {}

        # Process dense candidate retrieval in bounded batches to cap RAM
        batch = _EDGE_BATCH_ROWS
        lex_batch = 64
        df_cap = 0
        M_post: Any = None
        row_nonempty = np.zeros(0, dtype=np.bool_)
        if use_csr and valid_targets:
            df_cap = effective_df_cap(self._n_active, self.posting_df_cap)
            M_post, row_nonempty = self._build_lexical_csr(active_ids_arr, id_to_pos, df_cap)
        for b0 in range(0, len(valid_targets), batch):
            chunk = valid_targets[b0 : b0 + batch]
            if _dense_phase_stats is None:
                Q = Zf[chunk]  # [B, d]
            else:
                query_decode_started = time.perf_counter()
                Q = Zf[chunk]  # [B, d]; INT8 storage decodes these query rows here.
                _dense_phase_stats["query_block_access_decode_seconds"] = float(
                    _dense_phase_stats.get("query_block_access_decode_seconds", 0.0)
                ) + time.perf_counter() - query_decode_started
            if eligible_units is None:
                k_d = min(self.dense_candidates + 1, n_act)
                dense_top = _topk_exact(Q, Z, k_d, col_block, _phase_stats=_dense_phase_stats)
            else:
                at = np.flatnonzero(eligible_units[active_ids_arr])
                k_d = min(self.dense_candidates + 1, at.size)
                dense_top = [(at[cols], sims) for cols, sims in _topk_exact(
                    Q, _RowSubset(Z, at), k_d, min(col_block, _DECODE_CHUNK_ROWS))]

            lex_top: list[tuple[np.ndarray, np.ndarray]] = []
            if use_csr:
                for s0 in range(0, len(chunk), lex_batch):
                    lex_top.extend(
                        self._lexical_top_csr(
                            chunk[s0 : s0 + lex_batch], M_post, row_nonempty, id_to_pos
                        )
                    )

            for bi, u in enumerate(chunk):
                cands: dict[int, tuple[float, float, bool]] = {}
                unscored: dict[int, int] = {}  # candidates outside the dense top: unit id -> active position
                # (a) Dense centered candidates
                cols, dense_scores = dense_top[bi]
                for v, dsim in zip(active_ids_arr[cols].tolist(), dense_scores.tolist()):
                    if v == u:
                        continue
                    cands[v] = (dsim, 0.0, False)

                # (b) Rare-term sparse posting candidates (zero domain parsers)
                a, b = int(self._sig_off[u]), int(self._sig_off[u + 1])
                if use_csr:
                    l_cols, l_vals = lex_top[bi]
                    for col, lsim in zip(l_cols.tolist(), l_vals.tolist()):
                        v = int(active_ids_arr[col])
                        if v in cands:
                            dsim, _, adj = cands[v]
                            cands[v] = (dsim, float(lsim), adj)
                        else:
                            cands[v] = (0.0, float(lsim), False)
                            unscored[v] = col
                elif b > a:
                    df_cap = effective_df_cap(self._n_active, self.posting_df_cap)
                    lex_acc: dict[int, float] = defaultdict(float)
                    for tid, wu in zip(self._sig_tid[a:b].tolist(), self._sig_w[a:b].tolist()):
                        if not 0 < self._posting_len(voc[tid]) <= df_cap:
                            continue
                        plist = self._posting(voc[tid])
                        for v, wv in plist.items():
                            if v == u or not act[v] or (eligible_units is not None and not eligible_units[v]):
                                continue
                            if wv > 0.0:
                                lex_acc[v] += wu * wv
                    if lex_acc:
                        top_lex = sorted(
                            lex_acc.items(), key=lambda kv: (-kv[1], kv[0])
                        )[: self.lex_candidates]
                        for v, lsim in top_lex:
                            if v in cands:
                                dsim, _, adj = cands[v]
                                cands[v] = (dsim, float(lsim), adj)
                            else:
                                cands[v] = (0.0, float(lsim), False)
                                unscored[v] = int(id_to_pos[v])

                # (c) Same-source adjacent units
                src = self._src_names[int(self._p_src[u])]
                src_units = self.source_to_units.get(src, [])
                if len(src_units) > 1:
                    pm = pos_cache.get(src)
                    if pm is None:
                        pm = {x: i for i, x in enumerate(src_units)}
                        pos_cache[src] = pm
                    s_idx = pm.get(u, -1)
                    if s_idx != -1:
                        for off in (-1, 1):
                            ni = s_idx + off
                            if 0 <= ni < len(src_units):
                                v = src_units[ni]
                                if act[v] and v != u and (eligible_units is None or eligible_units[v]):
                                    if v in cands:
                                        dsim, lsim, _ = cands[v]
                                        cands[v] = (dsim, lsim, True)
                                    else:
                                        cands[v] = (0.0, 0.0, True)
                                        unscored[v] = int(id_to_pos[v])

                if unscored:
                    exact = _exact_dots(Q[bi], Z, list(unscored.values()), min(_EDGE_PAIR_ROWS, col_block))
                    for v, dsim in zip(unscored, exact.tolist()):
                        cands[v] = (dsim, *cands[v][1:])

                # Score candidates via pluggable co-inspection scorer & retain top-k
                scored_edges: list[tuple[float, int]] = []
                zu = Zf[u]
                for v, (dsim, lsim, adj) in cands.items():
                    if self.edge_scorer is default_edge_scorer:
                        sc = self.edge_scorer(u, v, zu, Zf[v], dsim, lsim, adj)
                    else:
                        # A custom scorer may normalize in place or retain its inputs.
                        # Do not expose shared candidate/live/frozen vector columns.
                        sc = self.edge_scorer(u, v, zu.copy(), Zf[v].copy(), dsim, lsim, adj)
                    if sc > 0.0 and math.isfinite(sc):
                        scored_edges.append((sc, v))
                scored_edges.sort(key=lambda p: (-p[0], p[1]))
                yield u, {v: float(sc) for sc, v in scored_edges[:degree]}

    # ------------------------------------------------------------------
    # Initial build (Epoch 1)
    # ------------------------------------------------------------------

    @classmethod
    def build_from_sources(
        cls,
        sources: Iterable[tuple[str, bytes]],
        encoder: Encoder,
        *,
        max_subspans: int = 4,
        min_bytes: int = 300,
        max_bytes: int = 1024,
        overlap_bytes: int = 0,
        empty_sources: Iterable[str] = (),
        **kwargs: Any,
    ) -> "AtlasSnapshot":
        """Build a fresh Epoch-1 AtlasSnapshot from raw (source_id, bytes) pairs.

        `empty_sources` are authorized readable 0-byte files: observed in the source census
        (no units, no vectors). Duplicates or overlap with `sources` fail closed. `sources` may be a lazy
        iterable: each payload is staged and dropped before the next one is requested.
        """
        empties = _source_id_set("empty_sources", empty_sources)
        if "redacted_text_provenance" in kwargs:
            raise TypeError("build_from_sources derives redaction provenance itself")
        tv = _check_tokenizer_version(kwargs.setdefault("tokenizer_version", TOKENIZER_VERSION_CURRENT))
        max_subspans, min_bytes, max_bytes, overlap_bytes = _check_chunk_config(
            max_subspans, min_bytes, max_bytes, overlap_bytes
        )
        include_containers = kwargs.setdefault("include_containers", False)
        if type(include_containers) is not bool:
            raise ValueError(f"include_containers must be a bool (got {include_containers!r})")
        if include_containers and tv != TOKENIZER_VERSION_V3:
            raise ValueError("include_containers requires a tokenizer-v3 lineage (fail-closed)")
        raw_units: list[RawUnit] = []
        line_hashes: dict[str, tuple[bytes, ...]] = {}
        container_info: dict[str, dict[str, Any]] = {}
        observed: dict[str, _SourceIdentity] = {}
        overlap = dict.fromkeys(empties, "empty_sources overlap non-empty sources")
        for source_id, data in _iter_frozen_sources(sources, overlap):
            observed[source_id] = _SourceIdentity(hashlib.sha256(data).hexdigest(), len(data))
            # ONE whole-source (or whole logical-document) v3 redaction per source feeds both unit
            # sanitization and line digests.
            units, lines, info = _stage_source(
                source_id, data, tokenizer_version=tv, include_containers=include_containers,
                min_bytes=min_bytes, max_bytes=max_bytes, overlap_bytes=overlap_bytes, previously_indexed=False,
            )
            del data  # only its digest and length are needed from here on
            raw_units.extend(units)
            if lines is not None:
                line_hashes[source_id] = lines
            if info is not None:
                container_info[source_id] = info
        use_ctx = bool(kwargs.get("include_source_context", True))
        texts = _encoder_texts(raw_units, use_ctx, tv)
        # Bound BEFORE encoding: the weights that load next must be exactly the fingerprinted checkpoint.
        # The runtime generation makes the bracket ABA-proof (an ONNX `1 -> 16 -> 1` batch-size flip mid-encode)
        # and is checked unconditionally: INT8 builds never mix batch sizes either.
        if kwargs.get("dense_storage", "fp32") == "int8":
            fp, tx_gen = None, None
            gen_before = _encoder_batch_gen(encoder)
        else:
            fp, tx_gen = _encoder_tx_state(encoder, _encoder_fingerprint)  # raises on an unstable capture
            gen_before = tx_gen
        kwargs = {**kwargs, "include_source_context": use_ctx, "max_subspans": max_subspans, "min_bytes": min_bytes,
                  "max_bytes": max_bytes, "overlap_bytes": overlap_bytes}
        # The whole build (encoding, centering, graph) is admitted before the first encoder call.
        # No units: no encoder call and no build phase, but the minimum staging and the census are still admitted.
        n, dim = len(raw_units), int(encoder.dim)
        probe = cls(dim=dim, encoder_id=encoder.model_id, **kwargs)  # validated, normalized build settings
        q8 = probe._is_q8
        need = _staging_encode_peak_bytes(
            n, n, dim, max_subspans=max_subspans, q8=q8, commit=probe._fresh_build_peak_bytes(n) if n else 0,
            provenance=probe._provenance_peak_bytes(len(observed) + len(empties)))
        del probe  # sizing only: its epoch vectors never coexist with the real snapshot's
        _admit_dense_host_bytes(need, "unit staging")
        rows = max(n, _MIN_COLUMN_ROWS)
        staged_x = np.zeros((rows, dim), dtype=np.int8 if q8 else np.float32)
        staged_inv = np.zeros(rows, dtype=np.float32) if q8 else None
        staged_mv = _StagedMultivecs(n, dim, n * max_subspans)
        _encode_units_chunked(encoder, texts, max_subspans=max_subspans, dim=dim, X=staged_x, X_inv=staged_inv,
                              mv_out=staged_mv)
        if gen_before is not None and _encoder_batch_gen(encoder) != gen_before:
            raise ValueError(_FP_DRIFT_MSG)  # the batch size moved during some chunk's routing or sub-span pass
        if fp is not None and _encoder_tx_state(encoder, _encoder_fingerprint) != (fp, tx_gen):
            # The recipe changed while encoding: the vectors may mix precisions, so build nothing.
            raise ValueError(_FP_DRIFT_MSG)
        staged_mv.trim()
        snap = cls._build_precomputed_snapshot(
            raw_units, staged_x if staged_inv is None else (staged_x, staged_inv), (), encoder_id=encoder.model_id,
            redacted_text_provenance=tv >= TOKENIZER_VERSION_V3, pre_normalized=True,
            pre_quantized_multivecs=staged_mv, **kwargs,
        )
        if fp is not None and not snap._is_q8:  # every unit is active, in unit-id order
            snap._reuse_keys = _unit_reuse_keys(raw_units, texts, fp, tv, use_ctx, max_subspans, line_hashes)
        # Raw bytes are known here: replace the untracked backfill with tracked entries.
        units_per_source = Counter(u.source_id for u in raw_units)
        snap.source_census, snap._active_line_hashes, snap.next_occurrence_id = {}, {}, 1
        v = snap.data_version
        for sid in sorted((*observed, *empties)):
            seen = observed.get(sid, _EMPTY_SOURCE)
            snap.source_census[sid] = _census_entry(
                snap.next_occurrence_id, v, v, seen.sha256, seen.byte_len,
                units_per_source.get(sid, 0), 0, "initial",
            )
            if sid in container_info:  # the container's real size and full file_sha256 (above), + spec
                snap.source_census[sid].update(container_info[sid])
            if not is_withheld_path(sid):  # a withheld path keeps no line digests at all
                snap._active_line_hashes[sid] = line_hashes.get(sid, ())  # observed empty files: ()
            snap.next_occurrence_id += 1
        return snap

    @classmethod
    def build_from_precomputed(
        cls,
        units: Sequence[RawUnit],
        routing_vecs: np.ndarray,
        multivecs: Sequence[np.ndarray],
        *,
        encoder_id: str = "precomputed",
        redacted_text_provenance: bool = False,
        **kwargs: Any,
    ) -> "AtlasSnapshot":
        """Build Epoch-1 AtlasSnapshot directly from precomputed unit vectors.

        The lineage tokenizer defaults to v2 here (caller-encoded vectors carry no redaction
        provenance). Tokenizer v3 fails closed unless `redacted_text_provenance` attests that every
        unit `text` AND every vector came from whole-source `redact_source_bytes_v3` bytes.

        Raw units only: a derived (container) unit is admitted solely through a full `extract_pdf` /
        `extract_docx` (`build_from_sources` / `maintain`), never from caller-supplied rows."""
        if any(getattr(u, "kind", "raw") != "raw" for u in units):
            raise ValueError("build_from_precomputed does not accept unverified derived units")
        snap = cls._build_precomputed_snapshot(
            units, routing_vecs, multivecs, encoder_id=encoder_id,
            redacted_text_provenance=redacted_text_provenance, pre_normalized=False,
            pre_quantized_multivecs=None, **kwargs,
        )
        snap._backfill_untracked_census()
        return snap

    @classmethod
    def _build_precomputed_snapshot(
        cls,
        units: Sequence[RawUnit],
        routing_vecs: np.ndarray | tuple[np.ndarray, np.ndarray],
        multivecs: Sequence[np.ndarray],
        *,
        encoder_id: str,
        redacted_text_provenance: bool,
        pre_normalized: bool,
        pre_quantized_multivecs: _StagedMultivecs | None,
        **kwargs: Any,
    ) -> "AtlasSnapshot":
        """Shared epoch-1 build over already-encoded units WITHOUT a census. `build_from_precomputed`
        (raw only, untracked backfill) and `build_from_sources` (which admitted every derived unit via
        full extraction and writes the tracked census itself) are its only callers.

        `pre_normalized` rows are the caller's staged storage: private, already normalized `[>= N, d]` FP32 rows or
        an INT8 `(codes, inv_norm)` pair, adopted as the raw columns without a copy. They come with
        `pre_quantized_multivecs`, adopted as the multivector columns the same way, in place of `multivecs`."""
        kwargs.setdefault("tokenizer_version", TOKENIZER_VERSION_V2)
        tv = _check_tokenizer_version(kwargs["tokenizer_version"])
        if tv >= TOKENIZER_VERSION_V3 and redacted_text_provenance is not True:
            raise ValueError(
                "tokenizer v3 precomputed builds require redacted_text_provenance=True "
                "(units and vectors derived from whole-source v3 redaction)"
            )
        if pre_normalized != (pre_quantized_multivecs is not None):
            raise ValueError("pre-normalized rows and pre-quantized multivectors must be staged together")
        if pre_normalized:
            n, d = len(units), int((routing_vecs[0] if isinstance(routing_vecs, tuple) else routing_vecs).shape[1])
            if len(pre_quantized_multivecs) != n:
                raise ValueError("units and pre-quantized multivectors must have equal length")
        else:
            routing_vecs = np.asarray(routing_vecs, dtype=np.float32)
            if routing_vecs.ndim != 2:
                raise ValueError("routing_vecs must be 2D [N, d]")
            n, d = routing_vecs.shape
            if len(units) != n or len(multivecs) != n:
                raise ValueError("units, routing_vecs, and multivecs must have equal length")

        # Precomputed vectors have caller-defined encoding policy; default False unless explicitly opted in.
        kwargs.setdefault("include_source_context", False)
        snap = cls(dim=d, encoder_id=encoder_id, **kwargs)
        snap._reuse_keys = None  # caller-encoded vectors carry no verified encoder inputs
        snap.epoch_id = 1
        snap.data_version = 1
        snap.epoch_unit_count = n

        if n == 0:
            return snap
        snap._build_precomputed_units(units, routing_vecs, multivecs, pre_quantized_multivecs)
        return snap

    def _revalidate_container_extractors(self) -> None:
        """Commit-time custody re-check of a container-policy generation about to be published.

        EVERY surviving container record (skipped-unchanged, unchanged-after-read and freshly staged
        alike; ok / empty / excluded) must still match the ACTIVE extractor: it must be importable
        and its pinned spec must equal the record's `extractor_spec_sha256`. A record that was only
        ever `extractor_unavailable` pins nothing and is exempt. Raises ExtractorUnavailableError
        (the transaction then aborts before any external-reader revocation or manifest swap)."""
        if not self.include_containers:
            return
        active: dict[str, str] = {}
        for sid, e in sorted(self.source_census.items()):
            if e.get("kind") != "derived" or e.get("container_status") == "extractor_unavailable":
                continue
            container = str(e.get("container"))
            if container not in active:
                try:
                    active[container] = _active_extractor_spec(container)
                except ExtractorUnavailableError as exc:
                    raise ExtractorUnavailableError(
                        f"the {container} extractor became unavailable before commit ({sid!r} is indexed)"
                    ) from exc
            if e.get("extractor_spec_sha256") != active[container]:
                raise ExtractorUnavailableError(
                    f"the active {container} extractor spec drifted from the one {sid!r} was admitted "
                    "under before commit (rerun the sync to re-extract it under the active spec)"
                )

    def _previously_indexed(self, source_id: str) -> bool:
        """True when `source_id` has live units or a census record of a container this policy ever
        extracted (ok / empty / excluded): a vanished extractor must then abort the sync rather than
        overwrite that record. A record that was only ever `extractor_unavailable` holds nothing to
        protect, so it may be re-recorded (keeps a fitz-less host's repeated syncs live)."""
        if self.source_to_units.get(source_id):
            return True
        entry = self.source_census.get(source_id) or {}
        return entry.get("kind") == "derived" and entry.get("container_status") != "extractor_unavailable"

    def _backfill_untracked_census(self) -> None:
        """Census entries for indexed sources without provenance (legacy / precomputed builds).

        Their history is unknown, so both observation versions stay None (never backfilled
        from mutable pointer data_version) and the delta is "unknown"."""
        missing = sorted(sid for sid, uids in self.source_to_units.items() if uids and sid not in self.source_census)
        if not missing:
            return
        self._own("source_census")
        for sid in missing:
            uids = self.source_to_units[sid]
            if any(u in self._derived for u in uids):
                # Never synthesized: a container record (`container_status`, size, spec) exists only
                # from a full `extract_*` admission, so an untracked derived source fails closed.
                raise ValueError(f"derived source {sid!r} has no admitted container census record (fail-closed)")
            byte_len = int(max(int(self._p_b1[u]) for u in uids))
            self.source_census[sid] = _census_entry(
                self.next_occurrence_id, None, None, "", byte_len, len(uids), 0, "unknown",
            )
            self.next_occurrence_id += 1

    def _build_precomputed_units(
        self, units: Sequence[RawUnit], routing_vecs: Any, multivecs: Sequence[np.ndarray],
        pre_quantized: _StagedMultivecs | None = None,
    ) -> "AtlasSnapshot":
        snap, n = self, len(units)

        timings = snap.build_timings
        t = time.perf_counter()
        X: Any = None
        if pre_quantized is None:
            # Normalize raw endpoint-local vectors
            norms = np.maximum(np.linalg.norm(routing_vecs, axis=1, keepdims=True), 1e-12)
            X = (routing_vecs / norms).astype(np.float32)

        # Freeze epoch center mu_e and center all units
        x_rows: Any = X
        z_rows: Any = None
        Z_all: Any = None
        if pre_quantized is not None:
            snap._center_staged_rows(routing_vecs, n)
            x_rows, z_rows = (snap._X, snap._X_inv), (snap._Zb, snap._Zb_inv)
            if not snap._is_q8:
                X, Z_all, z_rows = snap._X, snap._Zb[:n], None
        elif snap._is_q8:
            # The stored codes are the single source of truth: center, sum and fit on X_hat.
            Xq, Xi = quantize_unit_int8(X)
            X_hat = dequantize_unit_int8(Xq, Xi, dtype=np.float64)
            snap._fit_epoch_center(X_hat)
            snap._live_x_sum = _sum_rows_f64(X_hat)
            Zq, Zi = quantize_unit_int8(snap.center_matrix(X_hat))
            x_rows, z_rows = (Xq, Xi), (Zq, Zi)
            del X_hat
        else:
            snap._fit_epoch_center(X)
            snap._live_x_sum = _sum_rows_f64(X)
            Z_all = snap.center_matrix(X)
        timings["center_s"] = time.perf_counter() - t

        # Tokenize & freeze epoch IDF table (record common terms as 0.0 so they never act as novel)
        t = time.perf_counter()
        tok_lists = [tuple(tokenize_generic(u.text, version=snap.tokenizer_version)) for u in units]
        df: Counter[str] = Counter()
        for ts in tok_lists:
            for w in set(ts):
                df[w] += 1
        df_cap = effective_df_cap(n, snap.posting_df_cap)
        for w, c in df.items():
            if c > df_cap:
                snap.idf_epoch[w] = 0.0
            elif c >= 2:
                snap.idf_epoch[w] = math.log((n + 1.0) / (c + 1.0)) + 1.0

        if pre_quantized is not None:  # `_append_unit` then finds each unit's rows already in place
            snap._mvq, snap._mvs, snap._mv_off = pre_quantized.q, pre_quantized.s, pre_quantized.off
        # Pre-size unit-level columns (amortized growth handles CSR payloads)
        for name, fill in _UNIT_COLUMN_FILLS:
            if getattr(snap, name) is not None:  # FP32 storage has no inv-norm columns
                setattr(snap, name, _grow(getattr(snap, name), n, fill))
        for name in _UNIT_OFFSET_COLUMNS:
            setattr(snap, name, _grow(getattr(snap, name), n + 1))
        timings["tokenize_idf_s"] = time.perf_counter() - t

        # Populate unit tables
        t = time.perf_counter()
        for uid, u in enumerate(units):
            q_mv, s_mv = quantize_multivec(multivecs[uid]) if pre_quantized is None else pre_quantized[uid]
            sig = snap._compute_sparse_sig(tok_lists[uid], allow_novel=False)
            new_uid = snap._append_unit(
                u,
                x=X[uid] if z_rows is None else (x_rows[0][uid], x_rows[1][uid]),
                z=Z_all[uid] if z_rows is None else (z_rows[0][uid], z_rows[1][uid]),
                mv_q=q_mv,
                mv_s=s_mv,
                tok_tids=snap._token_ids(tok_lists[uid]),
                sig=sig,
                data_version=snap.data_version,
            )
            snap.source_to_units[u.source_id].append(new_uid)
            # Populate capped postings (per-source fan-out cap prevents boilerplate hijacking)
            snap._post_unit(new_uid, u.source_id, sig)
        timings["append_post_s"] = time.perf_counter() - t

        # Build decoupled sparse co-inspection base graph
        t = time.perf_counter()
        if not snap._graph_storage_is_disabled():
            snap._build_edges_for_units(list(range(n)), to_base=True)
            snap._certify_graph_order()
        timings["edges_s"] = time.perf_counter() - t
        return snap

    def _center_staged_rows(self, staged: Any, n: int) -> None:
        """Adopt `n` staged raw rows as this fresh snapshot's raw columns, freeze the epoch center on them and
        write their centered rows, streaming `_DECODE_CHUNK_ROWS` blocks (never one decoded or centered copy)."""
        self._X, self._X_inv = staged if self._is_q8 else (staged, None)
        self._Zb = np.zeros_like(self._X)
        rows: Any = self._X[:n]
        if self._is_q8:
            self._Zb_inv = np.zeros_like(self._X_inv)
            rows = _ActiveRawRows(self, np.arange(n))
        self._fit_epoch_center(rows)
        self._live_x_sum = _sum_rows_f64_streamed(rows) if self._is_q8 else _sum_rows_f64(rows)
        self._center_rows_into(rows, self._Zb, self._Zb_inv)

    def _center_rows_into(self, rows: Any, Z: np.ndarray, Z_inv: np.ndarray | None) -> None:
        """Center row-sliceable raw `rows` under the frozen epoch into `Z` (INT8 codes when paired with `Z_inv`)."""
        n = int(rows.shape[0])
        for a in range(0, n, _DECODE_CHUNK_ROWS):
            b = min(a + _DECODE_CHUNK_ROWS, n)
            z = self.center_matrix(rows[a:b])
            if Z_inv is None:
                Z[a:b] = z
            else:
                zq, zi = quantize_unit_int8(z)
                Z[a:b], Z_inv[a:b] = zq, zi
                del zq, zi  # never alive beside the next chunk's centering
            del z

    def _fresh_build_peak_bytes(self, n: int) -> int:
        """Peak dense host bytes of building this EMPTY snapshot over `n` staged units, beyond their staged raw
        rows and multivector columns: every other new column plus the epoch-fit and graph phases."""
        rows = max(n, _MIN_COLUMN_ROWS)
        columns = [(name, rows) for name, _ in _UNIT_COLUMN_FILLS if name not in ("_X", "_X_inv")]
        columns += [(name, max(n + 1, _MIN_COLUMN_ROWS)) for name in _UNIT_OFFSET_COLUMNS]
        return _rotation_dense_peak_bytes(
            n, self.dim, detach=sum(k * self._column_row_bytes(name) for name, k in columns),
            graph_topk=self.dense_candidates + 1 if self.max_degree > 0 else 0, q8=self._is_q8,
        )

    def _column_row_bytes(self, name: str) -> int:
        arr = getattr(self, name)  # None: FP32 storage has no inv-norm columns
        return 0 if arr is None else int(np.prod(arr.shape[1:], dtype=np.int64)) * arr.itemsize

    def _provenance_peak_bytes(self, n_touched: int) -> int:
        """Peak host bytes of recording `n_touched` observed or withdrawn sources: their census entries, plus the
        copy-on-write census, line-digest and retirement tables. Line digests themselves scale with the text."""
        return (n_touched * _CENSUS_ENTRY_BYTES + (len(self.source_census) + n_touched) * _CENSUS_SLOT_BYTES
                + len(self.retired_occurrences) * _RETIRED_ROW_BYTES)

    def _ingest_peak_bytes(
        self, n_new: int, mv_new: int, n_retired: int, *, rebuild_graph: bool = False,
    ) -> int:
        """Peak dense host bytes of committing `n_new` staged units (at most `mv_new` sub-spans) and retiring
        `n_retired`, beyond the staged arrays: columns that grow by doubling or detach from a shared / read-only
        backing, and the graph invalidation scans and repair. Without new units nothing is appended: a retirement rewrites only the active mask and
        the graph rows, `rebuild_graph` (a full rebuild of every active row) only the graph rows, and a census-only
        commit no column at all. An epoch rotation in the same call is admitted separately."""
        need = self._n + n_new
        if n_new:
            wants = {name: need for name, _ in _UNIT_COLUMN_FILLS} | {name: need + 1 for name in _UNIT_OFFSET_COLUMNS}
            wants |= {name: int(self._mv_off[self._n]) + mv_new for name in ("_mvq", "_mvs")}
        else:
            wants = dict.fromkeys(("_adj_dst", "_adj_w", "_adj_len") if n_retired or rebuild_graph else (), need)
            if n_retired:
                wants["_active"] = need
        columns = largest = 0
        for name, want in wants.items():
            arr = getattr(self, name)
            if arr is None:
                continue
            rows = cap = arr.shape[0]
            if want > cap:
                if name in ("_mvq", "_mvs"):  # appended a unit at a time: at most twice the final need
                    rows = max(2 * want, _MIN_COLUMN_ROWS)
                while rows < want:
                    rows = max(2 * rows, _MIN_COLUMN_ROWS)
            elif arr.flags.writeable and (name not in self._shared or name in ("_Zb", "_Zb_inv", "_p_epoch", "_p_dv")):
                rows = 0  # written in place past the frozen rows; only a rotation rewrites below them
            nbytes = rows * self._column_row_bytes(name)
            columns, largest = columns + nbytes, max(largest, nbytes)
        phases = [largest]  # the predecessor of the column being replaced
        n_active = self._n_active + n_new
        if self.max_degree > 0 and (n_new or n_retired or rebuild_graph):
            if n_new or n_retired:  # a full rebuild adds no overlay row, it only drops them
                overlay = min(need, max(4096, need // 8) + 1)  # `_delta_limit` rows, then folded into the base
                columns += overlay * self.max_degree * _DELTA_EDGE_BYTES
            moved = n_new + n_retired
            if moved:
                # Held across the scans: the row mask, the retired mask and the recorded posting lengths.
                columns += need + self._n + len(self._vocab) * _CHANGED_TERM_BYTES
                phases.append(min(len(self._vocab), _TERM_SCAN_ROWS) * _TERM_SCAN_BYTES)
                phases.append(min(need, _EDGE_BATCH_ROWS) * self.sparse_top_l * _OWNER_CELL_BYTES)
            if n_retired:
                phases.append(min(self._n, _ACTIVE_SCAN_ROWS)
                              * (self.max_degree * _INCOMING_CELL_BYTES + _INCOMING_ROW_BYTES))
            if n_active > 1:
                # The reverse dense screen runs over the same view, query batch and score block, one phase earlier.
                screen = min(moved, _EDGE_BATCH_ROWS) * self.dim * (_EDGE_DECODE_CELL_BYTES if self._is_q8 else 4)
                screen += min(need, _ACTIVE_SCAN_ROWS) * _REPAIR_SCAN_BYTES  # held while its batches are built
                phases.append(_graph_dense_peak_bytes(n_active, self.dim, n_total=need, topk=self.dense_candidates + 1,
                                                      q8=self._is_q8) + largest + screen)
        return (columns + need * _INGEST_TABLE_ROW_BYTES + n_new * _ROTATE_ROW_BYTES
                + self.dim * _EPOCH_VECTOR_CELL_BYTES + max(phases))

    def _commit_peak_bytes(self, n_touched: int, n_retired: int, *, rebuild_graph: bool) -> int:
        """Peak host bytes of a maintenance commit without new units: retiring `n_retired` units,
        recording `n_touched` sources and, with `rebuild_graph`, rebuilding every active
        graph row. Nothing is encoded or staged."""
        return (self._ingest_peak_bytes(0, 0, n_retired, rebuild_graph=rebuild_graph)
                + self._provenance_peak_bytes(n_touched) + _DENSE_RELOAD_OVERHEAD_BYTES)

    # ------------------------------------------------------------------
    # Continuous Maintenance: maintain() — grow, edit, withdraw, enrich
    # ------------------------------------------------------------------

    def maintain(
        self,
        *,
        add_or_edit_sources: Iterable[tuple[str, bytes]] = (),
        withdraw_sources: Sequence[str] = (),
        empty_sources: Iterable[str] = (),
        encoder: Encoder | None = None,
        max_subspans: int | None = None,
        min_bytes: int | None = None,
        max_bytes: int | None = None,
        overlap_bytes: int | None = None,
        enrich: bool = False,
        rotate_epoch: bool = False,
        new_edge_scorer: EdgeScorerFn | None = None,
        include_containers: bool | None = None,
    ) -> MaintenanceReport:
        """Atomically update, grow, withdraw, enrich, or rotate the Atlas snapshot.

        A call that changes anything bumps data_version exactly once (rotation adds
        epoch_id + 1 on top of the same bump), so every published head is a strict
        successor (epoch in {e, e+1}, version == v + 1). `empty_sources` are observed
        0-byte files (census only); duplicate or conflicting source ids raise ValueError.
        `add_or_edit_sources` may be a lazy iterable: each payload is staged and dropped before the next
        one is requested.
        Omitted (None) chunking / sub-span settings inherit the snapshot's persisted ones; explicit
        values apply to this call only (chunking, reuse keys, encoding) and never change them.
        `include_containers` (None = the persisted policy) selects whether `.pdf` / `.docx` sources are
        extracted as derived containers; an explicit value that differs is persisted (a change).
        """
        if self.frozen:
            raise TypeError("frozen AtlasSnapshot views are read-only")
        with self._lock:
            self._ensure_raw_q8_validated()  # persist the clean-scan flag even if maintenance is a no-op
            candidate = self._fork_mutable()
            report = candidate._maintain_in_place(
                add_or_edit_sources=add_or_edit_sources,
                withdraw_sources=withdraw_sources,
                empty_sources=empty_sources,
                encoder=encoder,
                max_subspans=max_subspans,
                min_bytes=min_bytes,
                max_bytes=max_bytes,
                overlap_bytes=overlap_bytes,
                enrich=enrich,
                rotate_epoch=rotate_epoch,
                new_edge_scorer=new_edge_scorer,
                include_containers=include_containers,
            )
            if (
                candidate.epoch_id != self.epoch_id
                or candidate.data_version != self.data_version
            ):
                self._adopt_mutable(candidate)
            return report

    def _maintain_in_place(
        self,
        *,
        add_or_edit_sources: Iterable[tuple[str, bytes]] = (),
        withdraw_sources: Sequence[str] = (),
        empty_sources: Iterable[str] = (),
        encoder: Encoder | None = None,
        max_subspans: int | None = None,
        min_bytes: int | None = None,
        max_bytes: int | None = None,
        overlap_bytes: int | None = None,
        enrich: bool = False,
        rotate_epoch: bool = False,
        new_edge_scorer: EdgeScorerFn | None = None,
        include_containers: bool | None = None,
    ) -> MaintenanceReport:
        """Apply maintenance to a private candidate; callers own rollback."""
        if self.frozen:
            raise TypeError("frozen AtlasSnapshot views are read-only")
        if include_containers is not None and type(include_containers) is not bool:
            raise ValueError(f"include_containers must be a bool or None (got {include_containers!r})")
        policy = self.include_containers if include_containers is None else include_containers
        if policy and self.tokenizer_version != TOKENIZER_VERSION_V3:
            raise ValueError("include_containers requires a tokenizer-v3 lineage (fail-closed)")
        policy_changed = policy != self.include_containers
        # Resolved once (None -> persisted default); call-local, the persisted attributes never change here.
        max_subspans, min_bytes, max_bytes, overlap_bytes = _check_chunk_config(
            self.max_subspans if max_subspans is None else max_subspans,
            self.min_bytes if min_bytes is None else min_bytes,
            self.max_bytes if max_bytes is None else max_bytes,
            self.overlap_bytes if overlap_bytes is None else overlap_bytes,
        )
        self._ensure_raw_q8_validated()  # never extend a lazily loaded, unscanned INT8 raw column
        # The in-memory state no longer IS the loaded manifest; save() re-stamps the committed digest.
        self._loaded_manifest_sha256 = ""
        self.generation_instance_id = uuid.uuid4().hex
        empty_ids = _source_id_set("empty_sources", empty_sources)
        withdraw_ids = set(_source_id_set("withdraw_sources", withdraw_sources))
        withdrawn_msg = "a source_id cannot be both added/edited/empty and withdrawn"
        if set(empty_ids) & withdraw_ids:
            raise ValueError(withdrawn_msg)
        taken = {**dict.fromkeys(withdraw_ids, withdrawn_msg),
                 **dict.fromkeys(empty_ids, "a source_id cannot be both added/edited and empty")}
        if not self.dense_loaded:
            raise ValueError("maintain: snapshot was loaded with load_dense=False (BM25-only); reload with dense columns (fail-closed)")
        if encoder is not None:
            validate_encoder_for_snapshot(self.encoder_id, self.dim, encoder, for_write=True)
        with self._lock:
            # Avoid eagerly copying every read-only mmap column. Rewritten rows
            # detach through _own(); append-only columns detach in _grow only
            # when the current mapping is read-only or lacks the needed capacity.
            self._widen_graph_rows()  # first: every admission below reads the stored row width
            v_start = self.data_version

            # Pre-stage and validate ALL replacement chunks + embeddings BEFORE mutating
            # any live snapshot state so an encoder/chunking error leaves the snapshot intact.
            staged_new_units: list[RawUnit] = []
            staged_X_new: np.ndarray | None = None
            staged_Z_new: np.ndarray | None = None
            staged_mv_quant: list[tuple[np.ndarray, np.ndarray]] = []
            staged_toks: list[tuple[str, ...]] = []
            staged_q8: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
            # Reuse keys of the previously active rows, one each in unit-id order; no id array is built here.
            prev_keys = self.__dict__.get("_reuse_keys")
            n_prev, n_prev_active = self._n, self._n_active
            keys_valid = (
                prev_keys is not None and not self._is_q8
                and prev_keys.shape == (n_prev_active, _REUSE_KEY_BYTES) and prev_keys.flags.c_contiguous
            )
            staged_keys: np.ndarray | None = None
            staged_lines: dict[str, tuple[bytes, ...]] = {}
            staged_containers: dict[str, dict[str, Any]] = {}
            tv = self.tokenizer_version
            # Each payload is taken from the caller exactly once: chunking, redaction and the census digest
            # all see the same bytes, which are then dropped.
            observed: dict[str, _SourceIdentity] = {}
            for src_id, raw in _iter_frozen_sources(add_or_edit_sources, taken):
                if encoder is None:
                    raise ValueError("encoder is required when adding or editing sources")
                observed[src_id] = _SourceIdentity(hashlib.sha256(raw).hexdigest(), len(raw))
                # v3: redaction is recomputed over the FULL edited source (or the whole logical
                # document of a container), never chunk-local, and ONE pass per source feeds both
                # the unit texts and the provenance line digests. Every extraction runs here, BEFORE
                # any live state changes: a vanished extractor aborts the whole transaction.
                units, lines, info = _stage_source(
                    src_id, raw, tokenizer_version=tv, include_containers=policy,
                    min_bytes=min_bytes, max_bytes=max_bytes, overlap_bytes=overlap_bytes,
                    previously_indexed=self._previously_indexed(src_id),
                )
                del raw
                staged_new_units.extend(units)
                if lines is not None:
                    staged_lines[src_id] = lines
                if info is not None:
                    staged_containers[src_id] = info
            touched = {*observed, *empty_ids, *withdraw_ids}
            retiring = [uid for sid in touched for uid in self.source_to_units.get(sid, ())]
            if observed:
                assert encoder is not None
                if staged_new_units:
                    texts = _encoder_texts(staged_new_units, self.include_source_context, tv)
                    # The batch-size generation brackets EVERY encode (INT8 and keyless included); the
                    # fingerprint only when the reuse keys are valid. An unstable capture raises (fail-closed).
                    if keys_valid:
                        fp, tx_gen = _encoder_tx_state(encoder, _encoder_fingerprint)
                        gen_before = tx_gen
                    else:
                        fp, tx_gen = None, None
                        gen_before = _encoder_batch_gen(encoder)
                    hits: dict[int, int] = {}  # staged index -> previously active unit id
                    if fp is not None:
                        lookup = _REUSE_LOOKUP and n_prev_active > 0
                        if lookup:
                            _admit_dense_host_bytes(
                                _reuse_lookup_peak_bytes(n_prev, len(staged_new_units)), "reuse lookup")
                        staged_keys = _unit_reuse_keys(
                            staged_new_units, texts, fp, tv, self.include_source_context, max_subspans,
                            staged_lines,
                        )
                        if lookup:
                            assert prev_keys is not None
                            hits = _reuse_hits(self._active[:n_prev], prev_keys, staged_keys)
                    misses = [i for i in range(len(staged_new_units)) if i not in hits]
                    n_new, q8 = len(staged_new_units), self._is_q8
                    hit_widths = [int(self._mv_off[uid + 1]) - int(self._mv_off[uid]) for uid in hits.values()]
                    hit_subspans = sum(hit_widths)
                    # Staging and commit are admitted before the first encoder call and the first staged row,
                    # all-hit batches included. The lookup scratch is already released; the keys and hits it leaves
                    # behind are in the fresh telemetry this gate reads, so they are not charged again.
                    _admit_dense_host_bytes(_staging_encode_peak_bytes(
                        n_new, len(misses), self.dim, max_subspans=max_subspans, q8=q8, hit_subspans=hit_subspans,
                        commit=_dense_row_bytes(n_new, self.dim, q8) + self._ingest_peak_bytes(
                            n_new, len(misses) * max_subspans + hit_subspans, len(retiring)),
                        provenance=self._provenance_peak_bytes(len(touched)),
                    ), "unit staging")
                    staged_X_new = np.empty((n_new, self.dim), dtype=np.int8 if q8 else np.float32)
                    staged_X_inv = np.empty(n_new, dtype=np.float32) if q8 else None
                    staged_mv_quant = [None] * n_new  # type: ignore[list-item]
                    if misses:
                        _encode_units_chunked(
                            encoder, [texts[i] for i in misses], max_subspans=max_subspans, dim=self.dim,
                            X=staged_X_new, X_inv=staged_X_inv, mv_out=staged_mv_quant,
                            rows=np.asarray(misses, dtype=np.int64),
                        )
                    if gen_before is not None and _encoder_batch_gen(encoder) != gen_before:
                        raise ValueError(_FP_DRIFT_MSG)  # batch size moved mid-encode (ABA included)
                    if fp is not None and _encoder_tx_state(encoder, _encoder_fingerprint) != (fp, tx_gen):
                        # The recipe or runtime generation changed while encoding (incl. an ABA batch-size flip):
                        # the new vectors may mix precisions (and with cached rows). Raise before any live state
                        # is touched; maintain() discards the candidate.
                        raise ValueError(_FP_DRIFT_MSG)
                    for i, uid in hits.items():  # stored normalized rows and quantized codes, verbatim (FP32 only)
                        a, b = int(self._mv_off[uid]), int(self._mv_off[uid + 1])
                        staged_X_new[i] = self._X[uid]
                        staged_mv_quant[i] = (np.array(self._mvq[a:b]), np.array(self._mvs[a:b]))
                    staged_Z_new = np.empty_like(staged_X_new)
                    if staged_X_inv is not None:
                        # Stage the canonical codes: centering, the live sum and storage all use X_hat.
                        staged_Z_inv = np.empty_like(staged_X_inv)
                        self._center_rows_into(_StagedQ8Rows(staged_X_new, staged_X_inv), staged_Z_new, staged_Z_inv)
                        staged_q8 = (staged_X_new, staged_X_inv, staged_Z_new, staged_Z_inv)
                    else:
                        self._center_rows_into(staged_X_new, staged_Z_new, None)
                    staged_toks = [
                        tuple(tokenize_generic(u.text, version=self.tokenizer_version)) for u in staged_new_units
                    ]

            # The full rebuild of step 4; a rotation rebuilds (and admits) the graph itself.
            rebuild_graph = ((enrich or new_edge_scorer is not None) and not rotate_epoch
                             and not self._graph_storage_is_disabled())
            if (touched or rebuild_graph) and not staged_new_units:
                # Nothing to encode, so no staging admission; retiring units, recording sources (withdrawn, emptied
                # or 0-byte ones) and rebuilding the graph, with or without touched sources, still are admitted
                # before the first census entry or copied table.
                _admit_dense_host_bytes(
                    self._commit_peak_bytes(len(touched), len(retiring), rebuild_graph=rebuild_graph),
                    "maintenance commit")

            if self._active_dense_only_persistence and staged_containers:
                raise ValueError(
                    "active-only dense persistence does not support derived container units; "
                    "rebuild in a full-row format before adding containers"
                )

            provenance = self._plan_provenance(
                observed, empty_ids, withdraw_ids,
                Counter(u.source_id for u in staged_new_units), v_start + 1, line_hashes=staged_lines,
                containers=staged_containers,
            )

            if new_edge_scorer is not None:
                self.edge_scorer = new_edge_scorer

            to_withdraw = withdraw_ids | set(empty_ids)
            for src_id in observed:
                if src_id in self.source_to_units:
                    to_withdraw.add(src_id)
            to_withdraw &= self.source_to_units.keys()

            retired_uids: list[int] = []
            # Rows the commit invalidates, collected only when step 4 repairs incrementally.
            incremental = not (rotate_epoch or rebuild_graph or self._graph_storage_is_disabled())
            incremental = incremental and bool(retiring or staged_new_units)  # no moved unit, no graph work
            repair, postings_before = self._repair_workspace(len(staged_new_units)) if incremental else _NO_REPAIR
            old_df_cap = effective_df_cap(self._n_active, self.posting_df_cap)

            def record_posting(term: str) -> None:
                tid = self._vocab_lookup.get(term, len(postings_before))
                if tid < len(postings_before) and postings_before[tid] < 0:
                    postings_before[tid] = len(self.postings.get(term, ()))

            if to_withdraw or staged_new_units:
                self._decode_for_write()

            # 1. Withdraw retired sources (exact subtraction from the live sum & postings)
            prev_active = self._active  # the mask `prev_keys` is ordered by
            if to_withdraw:
                if "_active" not in self._shared:  # already private: withdrawals would clear it in place
                    prev_active = self._active[:n_prev].copy()
                self._own("_active", "source_to_units")
            for src_id in sorted(to_withdraw):
                old_uids = self.source_to_units.pop(src_id, [])
                for uid in old_uids:
                    if not self._is_active(uid):
                        continue
                    self._active[uid] = False
                    self._n_active -= 1
                    retired_uids.append(uid)
                    self._retired_in_epoch += 1
                    self._live_x_sum -= self._x_row64(uid)

                    # Remove from inverted postings
                    for term, _ in self._sig_items(uid):
                        plist = self.postings.get(term)
                        if plist is not None and uid in plist:
                            record_posting(term)
                            plist = self._plist_for_write(term)
                            plist.pop(uid, None)
                            if not plist:
                                del self.postings[term]
                        key = (term, src_id)
                        if self._term_source_counts[key] > 0:
                            self._term_source_counts[key] -= 1

            if retired_uids and self._n_active == 0:
                self._live_x_sum.fill(0.0)  # no live rows: drop accumulated rounding residue exactly

            if retired_uids and not self._graph_storage_is_disabled():
                if incremental:
                    self._incoming_rows(retired_uids, repair)
                for uid in retired_uids:
                    self._clear_row(uid)

            # 2. Ingest pre-encoded added / edited sources
            added_uids: list[int] = []
            if staged_new_units:
                assert staged_X_new is not None and staged_Z_new is not None
                next_ver = self.data_version + 1
                self._own("source_to_units")
                for idx, u in enumerate(staged_new_units):
                    if staged_q8 is not None:
                        x_i = (staged_q8[0][idx], staged_q8[1][idx])
                        z_i = (staged_q8[2][idx], staged_q8[3][idx])
                    else:
                        x_i = staged_X_new[idx]
                        z_i = staged_Z_new[idx]
                    q_mv, s_mv = staged_mv_quant[idx]
                    toks = staged_toks[idx]
                    sig = self._compute_sparse_sig(toks)
                    uid = self._append_unit(
                        u,
                        x=x_i,
                        z=z_i,
                        mv_q=q_mv,
                        mv_s=s_mv,
                        tok_tids=self._token_ids(toks),
                        sig=sig,
                        data_version=next_ver,
                    )
                    self.source_to_units[u.source_id].append(uid)
                    self._live_x_sum += self._x_row64(uid)

                    for term, w in sig.items():
                        key = (term, u.source_id)
                        if self._term_source_counts[key] < self.posting_source_cap:
                            record_posting(term)
                            plist = self._plist_for_write(term, create=True)
                            plist[uid] = w
                            self._term_source_counts[key] += 1

                    added_uids.append(uid)

            # 3. Publish new data_version (once per call) before rebuilding affected rows
            census_changed = self._apply_provenance(*provenance)
            self.include_containers = policy  # persisted with this generation (a change on its own)
            if (retired_uids or added_uids or census_changed or policy_changed or enrich
                    or new_edge_scorer is not None):
                self.data_version += 1

            # 4. Adjacency repair of exactly the rows this commit can change (or full enrich / scorer refresh);
            #    skipped under rotation, which rebuilds every active row anyway.
            if rebuild_graph:
                self._build_edges_for_units(sorted(self.active_ids), to_base=True)
                self._certify_graph_order()
            elif incremental:
                repair[n_prev:] = True  # the appended units
                if not self._graph_order_exact:
                    # The stored rows are not certified (they predate exact ordering, were cleared, or belong to another
                    # scorer), so no screen below can vouch for one of them: rebuild them all through the same
                    # admitted batches.
                    repair[:] = True
                elif self.max_degree > 0 and self._n_active > 1:
                    if self.lex_candidates != 0:
                        terms = self._changed_terms(postings_before, old_df_cap)
                        if terms is not None:
                            self._mark_signature_owners(terms, n_prev, repair)
                    # A retired candidate its row never retained is replaced by a weaker one, which the default
                    # (monotone) scorer cannot retain either: only the added units need the reverse screen.
                    if added_uids:
                        self._mark_reverse_dense(added_uids, n_prev, repair)
                tail = np.zeros(0, dtype=np.int64)  # the unfinished batch carried between scan blocks
                for a in range(0, self._n, _ACTIVE_SCAN_ROWS):
                    b = min(a + _ACTIVE_SCAN_ROWS, self._n)
                    rows = np.concatenate((tail, np.flatnonzero(repair[a:b] & self._active[a:b]) + a))
                    cursor = 0
                    while rows.size - cursor >= _EDGE_BATCH_ROWS or (cursor < rows.size and b == self._n):
                        self._build_edges_for_units(rows[cursor:cursor + _EDGE_BATCH_ROWS].tolist(), to_base=False)
                        cursor += _EDGE_BATCH_ROWS
                    tail = rows[cursor:].copy()
                self._certify_graph_order()

            # 5. Optional epoch rotation (re-centers mu_e, refreshes IDF, compacts base graph)
            if rotate_epoch:
                self._rotate_epoch_in_place(bump_version=self.data_version == v_start)

            # 6. Replace the reuse-key table: surviving rows (unit-id order) + fresh rows of appended units.
            if not keys_valid or (staged_new_units and staged_keys is None):
                self._reuse_keys = None
            elif retired_uids or added_uids:
                assert prev_keys is not None
                table = prev_keys
                if retired_uids:
                    table = _surviving_reuse_keys(prev_active[:n_prev], self._active[:n_prev], prev_keys)
                if staged_keys is not None:
                    table = np.concatenate([table, staged_keys], axis=0)
                table.setflags(write=False)
                self._reuse_keys = table

            return self.drift_report(
                added_units=len(added_uids), retired_units=len(retired_uids)
            )

    def _plan_provenance(
        self,
        observed: Mapping[str, _SourceIdentity],
        empty_ids: Sequence[str],
        withdraw_ids: set[str],
        units_per_source: Mapping[str, int],
        next_v: int,
        *,
        line_hashes: Mapping[str, tuple[bytes, ...]],
        containers: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> tuple[dict[str, dict[str, Any]], dict[str, tuple[bytes, ...]], list[str], list[list[int]], int]:
        """Stage census updates without mutating anything (source membership != unit membership).

        Returns (entry updates, line-fingerprint updates, removed source ids, keyless
        retirements, next occurrence id). Re-adding after withdrawal is a NEW occurrence.
        `observed` holds the digest and length of the exact bytes each unit was staged from, and `line_hashes`
        the line digests of that same staging pass: neither is recomputed here. A non-withheld,
        non-empty source without a pre-staged entry raises RuntimeError (fail-closed).

        `containers` (source_id -> container census fields of `_stage_source`) marks derived sources:
        `content_sha256` / `byte_len` stay the container FILE's full digest and real size, the line
        digests are those of the extracted logical document (never raw PDF / ZIP bytes), a change of
        kind or extractor spec is a content change, and the secret-only-rotation shortcut never fires
        for a container (two image-only revisions both have zero lines). A raw entry never keeps any
        container field.
        """
        containers = containers or {}
        census, s2u = self.source_census, self.source_to_units
        lines_store: dict[str, tuple[bytes, ...]] | None = None

        def fingerprints() -> dict[str, tuple[bytes, ...]]:
            nonlocal lines_store
            if lines_store is None:
                lines_store = self._active_line_hashes  # materialized only when needed
            return lines_store

        myers_calls, myers_t0 = 0, time.perf_counter()
        updates: dict[str, dict[str, Any]] = {}
        line_updates: dict[str, tuple[bytes, ...]] = {}
        removed: list[str] = []
        retired: list[list[int]] = []
        occ = int(self.next_occurrence_id)
        for sid in sorted(withdraw_ids):
            prev = census.get(sid)
            if prev is not None:
                removed.append(sid)
                retired.append([int(prev["occurrence_id"]), int(next_v)])
            elif sid in fingerprints():
                removed.append(sid)
        for sid, seen in (*observed.items(), *((sid, _EMPTY_SOURCE) for sid in empty_ids)):
            sha, size = seen.sha256, seen.byte_len
            fields = dict(containers.get(sid) or {})
            # Secret paths keep no digests and no edit-provenance side channels (raw sha stays
            # internal custody only); every other source fingerprints its v3-redacted bytes.
            secret = is_withheld_path(sid)
            if secret or not size:
                lines: tuple[bytes, ...] = ()
            elif sid in line_hashes:
                lines = line_hashes[sid]
            else:
                raise RuntimeError(f"missing pre-staged line hashes for source {sid!r} (fail-closed)")
            n_units = int(units_per_source.get(sid, 0))
            prev = census.get(sid)
            indexed = bool(s2u.get(sid))
            if prev is None and not indexed:  # fresh appearance (or re-add after withdrawal)
                updates[sid] = {**_census_entry(occ, next_v, next_v, sha, size, n_units, 0, "initial"),
                                **fields}
                if not secret:
                    line_updates[sid] = lines
                occ += 1
                continue
            if prev is None:  # indexed but untracked: should not survive backfill, stay honest anyway
                prev = _census_entry(occ, None, None, "", 0, len(s2u[sid]), 0, "unknown")
                occ += 1
            prev_fields = _container_fields(prev)
            # Container identity (kind + pinned extractor spec) is part of the content: a policy flip
            # or extractor drift over the same file bytes re-extracts and counts as a change.
            identity_same = (prev_fields.get("kind"), prev_fields.get("extractor_spec_sha256")) == (
                fields.get("kind"), fields.get("extractor_spec_sha256"))
            if prev["content_sha256"]:
                same = prev["content_sha256"] == sha and identity_same
            else:  # legacy entry: only the 16-hex source_version and byte length are known
                same = size > 0 and indexed and not fields and int(prev["byte_len"]) == size and (
                    self._ver_names[int(self._p_ver[s2u[sid][0]])] == sha[:16]
                )
            base = {k: v for k, v in prev.items() if k not in _CONTAINER_CENSUS_KEYS}
            # A secret path's edit, or a benign RAW source whose redacted lines are unchanged (secret-only
            # rotation), records the new raw sha but never bumps revision / last change / intervals.
            if not same and identity_same and (secret or (
                    not fields and prev["content_sha256"] and sid in fingerprints() and fingerprints()[sid] == lines)):
                base_entry = _scrub_secret_census(base) if secret else base
                updates[sid] = {**base_entry, "content_sha256": sha, "byte_len": size,
                                "indexed_unit_count": n_units, **fields}
                continue
            if same:
                base_entry = _scrub_secret_census(base) if secret else base
                entry = {**base_entry, "content_sha256": sha, "byte_len": size, "indexed_unit_count": n_units,
                         **fields}
                if entry != census.get(sid):
                    updates[sid] = entry
                if not secret and fingerprints().get(sid) != lines:
                    line_updates[sid] = lines
                continue
            if not size:
                status, intervals = "exact", ()
            elif prev["content_sha256"] and int(prev["byte_len"]) == 0:
                status, intervals = "exact", ((1, len(lines)),)  # every line is new; no Myers budget
            elif sid in fingerprints():
                over_budget = (myers_calls >= _MYERS_TXN_MAX_SOURCES
                               or time.perf_counter() - myers_t0 > _MYERS_TXN_MAX_S)
                if over_budget:
                    status, intervals = "unknown", ()
                else:
                    myers_calls += 1
                    status, intervals = _bounded_myers_changed_intervals(fingerprints()[sid], lines)
            else:
                status, intervals = "unknown", ()
            # An untracked legacy occurrence starts being observed at its first tracked change
            # (never backfilled from pointer data_version); its delta stays "unknown".
            first_v = next_v if prev["first_observed_v"] is None else prev["first_observed_v"]
            updates[sid] = {**_census_entry(
                prev["occurrence_id"], first_v, next_v, sha, size, n_units,
                int(prev["revision_count"]) + 1, status, intervals,
            ), **fields}
            line_updates[sid] = lines
        return updates, line_updates, removed, retired, occ

    def _apply_provenance(
        self,
        updates: dict[str, dict[str, Any]],
        line_updates: dict[str, tuple[bytes, ...]],
        removed: list[str],
        retired: list[list[int]],
        next_occurrence_id: int,
    ) -> bool:
        """Commit a staged provenance plan; True iff the census itself changed."""
        if not (updates or line_updates or removed or retired):
            return False
        self._own("source_census", "_active_line_hashes", "retired_occurrences")
        for sid in removed:  # withdrawal purges identity and fingerprints immediately
            self.source_census.pop(sid, None)
            self._active_line_hashes.pop(sid, None)
        self.source_census.update(updates)
        self._active_line_hashes.update(line_updates)
        self.retired_occurrences.extend(retired)
        self.next_occurrence_id = int(next_occurrence_id)
        census_changed = bool(updates or removed or retired)
        if census_changed:
            self.provenance_schema = 1
        return census_changed

    def _rotation_peak_bytes(self, n_active: int, *, rebuild_graph: bool) -> int:
        """`_rotation_dense_peak_bytes` (active row ids included) of rotating this snapshot over `n_active` rows."""
        detach = sum(getattr(self, name).nbytes for name in ("_Zb", "_Zb_inv", "_p_epoch", "_p_dv")
                     if name in self._shared and getattr(self, name) is not None)
        detach += self._adj_dst.nbytes + self._adj_w.nbytes + self._adj_len.nbytes  # always rebuilt
        graph = rebuild_graph and self.max_degree > 0
        return _rotation_dense_peak_bytes(
            n_active, self.dim, detach=detach, n_total=self._n,
            graph_topk=self.dense_candidates + 1 if graph else 0, q8=self._is_q8,
        )

    def _rotate_epoch_in_place(
        self, *, bump_version: bool = True, rebuild_graph: bool = True
    ) -> None:
        """Rebuild frozen epoch parameters Theta_{e+1} cleanly from surviving active units.

        Shared containers are rebound (never cleared in place) so frozen views of the
        previous epoch stay intact. The dense peak of every phase is admitted before anything is mutated,
        and raw rows are streamed in `_DECODE_CHUNK_ROWS` blocks (never one full decoded matrix). A later
        failure leaves `self` half rotated: only call this on a candidate the caller discards on error.
        """
        n_active = int(np.count_nonzero(self._active[: self._n]))
        self._widen_graph_rows()
        _admit_dense_host_bytes(self._rotation_peak_bytes(n_active, rebuild_graph=rebuild_graph),
                                "epoch rotation")
        active_arr = np.flatnonzero(self._active[: self._n])
        # A rotated epoch is no longer any manifest on disk: never stamp the pre-rotation digest onto the new pin; save() re-stamps a committed one.
        self._loaded_manifest_sha256 = ""
        self.generation_instance_id = uuid.uuid4().hex
        self.epoch_id += 1
        if bump_version:
            self.data_version += 1
        self._zcache = None  # Z changes under the same (data_version, n) key
        n_all = self._n
        active = active_arr.tolist()
        n = len(active)
        self.epoch_unit_count = n
        self._retired_in_epoch = 0

        self._shared.discard("postings")
        self._shared.discard("_delta_adj")
        self.postings = {}
        self._plist_shared = False
        self._owned_terms = set()
        self._term_source_counts = Counter()
        self._delta_adj = {}
        self._graph_order_exact = False  # no row survives: certified only once actually rebuilt
        self._shared -= {"_adj_dst", "_adj_w", "_adj_len"}
        self._adj_dst = np.full_like(self._adj_dst, -1)
        self._adj_w = np.zeros_like(self._adj_w)
        self._adj_len = np.zeros_like(self._adj_len)
        self._own("_Zb", "_p_epoch", "_p_dv")

        if n == 0:
            self.mu_epoch = np.zeros(self.dim, dtype=np.float32)
            self.idf_epoch = {}
            if self._is_q8:
                self._live_x_sum = np.zeros(self.dim, dtype=np.float64)
            return

        x_rows = _ActiveRawRows(self, active_arr)
        self._fit_epoch_center(x_rows)

        # Recompute epoch IDF on surviving units only (vectorized df over token CSR)
        idf: dict[str, float] = {}
        tok_counts = np.diff(self._tok_off[: n_all + 1])
        owner_active = np.repeat(self._active[:n_all], tok_counts)
        tids = self._tok_tid[: int(self._tok_off[n_all])][owner_active]
        df = np.bincount(tids, minlength=len(self._vocab)) if tids.size else np.zeros(0, np.int64)
        df_cap = effective_df_cap(self._n_active, self.posting_df_cap)
        for tid in np.flatnonzero(df).tolist():
            c = int(df[tid])
            w = self._vocab[tid]
            if c > df_cap:
                idf[w] = 0.0
            elif c >= 2:
                idf[w] = math.log((n + 1.0) / (c + 1.0)) + 1.0
        self.idf_epoch = idf

        # Re-center and re-sign active units; retired units keep their frozen rows
        active_mask = self._active[:n_all]
        new_off = np.zeros(n_all + 1, dtype=np.int64)
        tid_parts: list[np.ndarray] = []
        w_parts: list[np.ndarray] = []
        new_sigs: dict[int, dict[str, float]] = {}
        live_sum: np.ndarray | None = None
        for a in range(0, n, _DECODE_CHUNK_ROWS):
            sel = active_arr[a : a + _DECODE_CHUNK_ROWS]
            x_blk = x_rows[a : a + _DECODE_CHUNK_ROWS]
            z_blk = self.center_matrix(x_blk)
            live_sum = _fold_rows(x_blk.astype(np.float64, copy=False), live_sum)
            del x_blk
            if self._is_q8:
                zq, zi = quantize_unit_int8(z_blk)
                self._Zb[sel], self._Zb_inv[sel] = zq, zi
                del zq, zi  # never alive beside the next block's centering
            else:
                self._Zb[sel] = z_blk
            del z_blk
        self._live_x_sum = live_sum
        for u in range(n_all):
            if active_mask[u]:
                sig = self._compute_sparse_sig(self._tokens_at(u), allow_novel=False)
                new_sigs[u] = sig
                tid_parts.append(np.array([self._term_id(t) for t in sig], dtype=np.int32))
                w_parts.append(np.array(list(sig.values()), dtype=np.float64))
            else:
                a, b = int(self._sig_off[u]), int(self._sig_off[u + 1])
                tid_parts.append(np.array(self._sig_tid[a:b]))
                w_parts.append(np.array(self._sig_w[a:b]))
            new_off[u + 1] = new_off[u] + tid_parts[-1].shape[0]
        self._sig_off = new_off
        self._sig_tid = np.concatenate(tid_parts) if tid_parts else np.zeros(0, np.int32)
        self._sig_w = np.concatenate(w_parts) if w_parts else np.zeros(0, np.float64)
        self._p_epoch[active_arr] = self.epoch_id
        self._p_dv[active_arr] = self.data_version
        for u in active:
            self._post_unit(u, self._src_names[int(self._p_src[u])], new_sigs[u])

        if rebuild_graph and not self._graph_storage_is_disabled():
            self._build_edges_for_units(active, to_base=True)
            self._certify_graph_order()

    def drift_report(
        self, *, added_units: int = 0, retired_units: int = 0
    ) -> MaintenanceReport:
        n_act = self._n_active
        if n_act > 0:
            mu_live = (self._live_x_sum / n_act).astype(np.float32)
            drift = float(np.linalg.norm(mu_live - self.mu_epoch))
        else:
            drift = 0.0
        del_ratio = float(self._retired_in_epoch / max(self.epoch_unit_count, 1))
        recommend = drift > 0.08 or del_ratio > 0.25
        return MaintenanceReport(
            epoch_id=self.epoch_id,
            data_version=self.data_version,
            added_units=added_units,
            retired_units=retired_units,
            active_units=n_act,
            mean_drift_l2=drift,
            deletion_ratio=del_ratio,
            recommend_rotate=recommend,
        )

    # ------------------------------------------------------------------
    # Atomic Disk Persistence (save / load)
    # ------------------------------------------------------------------

    def _is_derived_generation(self) -> bool:
        """True when this generation must persist in a derived format: any derived row exists in the
        append-only columns (retired included) or any census entry is a container. Never downgrades a
        generation whose columns hold derived spans to a raw format. An ON policy over a corpus with no
        container yet stays in its raw format (legacy-readable) and persists `include_containers: true`."""
        return bool(self._derived or any("kind" in e for e in self.source_census.values()))

    def _derived_sidecar_bytes(self, n: int) -> bytes:
        rows = [[int(u), loc, fsha, spec] for u, (loc, fsha, spec) in sorted(self._derived.items()) if u < n]
        return json.dumps({"schema": _DERIVED_SIDECAR_SCHEMA, "n_units": int(n), "rows": rows},
                          sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")

    def _unit_kind_column(self, n: int) -> np.ndarray:
        """uint8[n] variant discriminator of every append-only row (retired included)."""
        kind = np.full(n, _UNIT_KIND_RAW, dtype=np.uint8)
        uids = [u for u in self._derived if u < n]
        if uids:
            kind[np.asarray(uids, dtype=np.int64)] = _UNIT_KIND_DERIVED
        return kind

    def _check_unit_kind_column(self, adir: Path, derived_uids: Iterable[int]) -> None:
        """Fail closed unless `unit_kind.npy` is uint8[n_units] in {0, 1} whose 1-rows equal the
        sidecar's uid set EXACTLY (a sidecar missing even one retired derived row is refused)."""
        try:
            kind = np.load(adir / f"{_UNIT_KIND_COLUMN}.npy", allow_pickle=False)
        except (OSError, ValueError) as exc:
            raise ValueError(f"unit_kind column is missing or unreadable: {exc} (fail-closed)") from exc
        if not isinstance(kind, np.ndarray) or kind.dtype != np.uint8 or tuple(kind.shape) != (self._n,):
            raise ValueError(f"unit_kind column must be uint8 of shape ({self._n},) (fail-closed)")
        if bool(np.any(kind > _UNIT_KIND_DERIVED)):
            raise ValueError("unit_kind column holds a value outside {0, 1} (fail-closed)")
        marked = {int(u) for u in np.flatnonzero(kind == _UNIT_KIND_DERIVED)}
        if marked != set(derived_uids):
            raise ValueError("derived_units sidecar rows disagree with the unit_kind column (fail-closed)")

    def _load_derived(self, adir: Path | None, meta: Mapping[str, Any], fmt: str) -> None:
        """Restore and validate the derived sidecar (fail closed on ANY mismatch). Runs on every load
        (mmap, BM25-only and full alike) after the columns and the census are restored."""
        self._derived = {}
        if fmt not in _DERIVED_FORMATS:
            for sid, e in self.source_census.items():
                if "kind" in e:
                    raise ValueError(f"raw-format manifest carries container census entry {sid!r} (fail-closed)")
            self.include_containers = meta.get("include_containers") is True  # validated: v3 lineage only
            return
        self.include_containers = bool(meta["include_containers"])
        spec = meta["derived_units"]
        if (set(spec) != {"schema", "rows", "sha256"} or spec.get("schema") != _DERIVED_SIDECAR_SCHEMA
                or type(spec.get("rows")) is not int or not isinstance(spec.get("sha256"), str)):
            raise ValueError("derived_units sidecar spec is malformed (fail-closed)")
        assert adir is not None
        path = adir / "derived_units.npy"
        try:
            arr = np.load(path, allow_pickle=False)
        except (OSError, ValueError) as exc:
            raise ValueError(f"derived_units sidecar is missing or unreadable: {exc} (fail-closed)") from exc
        if not isinstance(arr, np.ndarray) or arr.dtype != np.uint8 or arr.ndim != 1:
            raise ValueError("derived_units sidecar must be a 1-D uint8 array (fail-closed)")
        payload = arr.tobytes()
        if hashlib.sha256(payload).hexdigest() != spec["sha256"]:
            raise ValueError("derived_units sidecar digest mismatch (fail-closed)")
        try:
            doc = json.loads(payload.decode("ascii"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise ValueError("derived_units sidecar is not canonical JSON (fail-closed)") from exc
        n = self._n
        if (not isinstance(doc, dict) or set(doc) != {"schema", "n_units", "rows"} or doc["schema"] != _DERIVED_SIDECAR_SCHEMA
                or doc["n_units"] != n or not isinstance(doc["rows"], list) or len(doc["rows"]) != spec["rows"]):
            raise ValueError("derived_units sidecar cardinality / schema mismatch (fail-closed)")
        prev = -1
        derived: dict[int, tuple[str, str, str]] = {}
        # The pointer columns of all rows at once, up to the first row that is refused below before they are looked at.
        wanted = list(itertools.takewhile(lambda u: type(u) is int and 0 <= u < n, (
            row[0] if isinstance(row, list) and row else None for row in doc["rows"])))
        at = np.asarray(wanted, dtype=np.int64)
        srcs, vers, starts, ends, first, last, live = (np.asarray(c[at]).tolist() for c in (
            self._p_src, self._p_ver, self._p_b0, self._p_b1, self._p_lstart, self._p_lend, self._active))
        shas, kinds, digests = _hex64_rows(np.asarray(self._p_sha[at])), {}, set()
        for i, row in enumerate(doc["rows"]):
            if not (isinstance(row, list) and len(row) == 4 and type(row[0]) is int):
                raise ValueError("derived_units sidecar row is malformed (fail-closed)")
            uid, loc, fsha, sp = row
            if not prev < uid < n:
                raise ValueError("derived_units sidecar unit ids are not strictly increasing in range (fail-closed)")
            prev = uid
            for digest in (fsha, sp):  # the same few for all units of a file
                if not (isinstance(digest, str) and (digest in digests or _HEX64_RE.fullmatch(digest))):
                    raise ValueError(f"derived unit {uid} has a malformed file / spec digest (fail-closed)")
                digests.add(digest)
            try:
                container, _idx = parse_locator(loc)
            except ValueError as exc:
                raise ValueError(f"derived unit {uid}: {exc} (fail-closed)") from None
            sid = self._src_names[srcs[i]]
            if sid not in kinds:
                kinds[sid] = container_kind(sid)
            if (container != kinds[sid] or self._ver_names[vers[i]] != fsha[:16]
                    or not 0 <= starts[i] < ends[i] or first[i] or last[i] or not shas[i]):
                raise ValueError(f"derived unit {uid} is inconsistent with its pointer columns (fail-closed)")
            if live[i]:
                e = self.source_census.get(sid)
                if (e is None or e.get("kind") != "derived" or e.get("content_sha256") != fsha
                        or e.get("extractor_spec_sha256") != sp):
                    raise ValueError(f"active derived unit {uid} disagrees with the source census (fail-closed)")
            derived[uid] = (loc, fsha, sp)
        self._check_unit_kind_column(adir, derived)  # retired-row completeness, independent of the sidecar
        for sid, e in self.source_census.items():  # a container source never serves a raw unit
            if e.get("kind") == "derived" and any(u not in derived for u in self.source_to_units.get(sid, ())):
                raise ValueError(f"container source {sid!r} has active units without derived metadata (fail-closed)")
        self._derived = derived  # that an active row's source is a container census entry was checked with the row

    def _params(self) -> dict[str, Any]:
        return {
            "dim": self.dim,
            "encoder_id": self.encoder_id,
            "max_degree": self.max_degree,
            "sparse_top_l": self.sparse_top_l,
            "posting_source_cap": self.posting_source_cap,
            "posting_df_cap": self.posting_df_cap,
            "dense_candidates": self.dense_candidates,
            "lex_candidates": self.lex_candidates,
            "include_source_context": self.include_source_context,
            "max_subspans": self.max_subspans,
            "min_bytes": self.min_bytes,
            "max_bytes": self.max_bytes,
            "overlap_bytes": self.overlap_bytes,
        }

    def compact_retired_dense_rows(self, directory: str | Path) -> Path:
        """Publish active-only FP32 dense rows while keeping all unit IDs stable.

        This is an opt-in, one-way persistence transition for raw FP32 generations. The v6 layout
        stores ``raw_x`` and ``z_epoch`` in ascending active-UID order plus an explicit UID map and
        payload digests. Other columns, including pointers and sparse history, retain their existing
        append-only shape. Retired dense vectors remain available in this in-memory snapshot until
        it is released; a later v6 load restores zero placeholders for retired dense row slots.
        Derived/container and INT8 generations are rejected rather than silently changing layouts.
        """
        if self.frozen:
            raise TypeError("compact_retired_dense_rows: frozen AtlasSnapshot views are read-only")
        if not self.dense_loaded:
            raise ValueError("compact_retired_dense_rows: reload with dense columns (fail-closed)")
        out = Path(directory)
        key = _disk_key(out)
        if key not in self.__dict__.get("_disk_bases", {}):
            raise ValueError("compact_retired_dense_rows requires a loaded or last-saved index directory")
        if not _owns_serving_digest(self, out):
            raise ValueError("compact_retired_dense_rows is in-place only for the owning index directory")
        with self._lock:
            if self._is_q8:
                raise ValueError("compact_retired_dense_rows requires FP32 dense storage")
            if self._is_derived_generation():
                raise ValueError("compact_retired_dense_rows does not support derived generations")
            return self.save(directory, compact_retired_dense=True)

    def _compaction_peak_bytes(self, directory: str | Path | None = None) -> int:
        """Conservative incremental host-RAM peak estimate for `compact_retired_rows()`.

        Accounts for every allocation created while the predecessor snapshot remains alive:
          - active UID extraction (`old_uids`) and `old_to_new` remap tables
          - candidate dense arrays (FP32, or INT8 codes + FP32 inverse norms; no duplicate copy)
          - candidate pointer/provenance columns and interned source/version tables
          - CSR offsets/data arrays (bounded by predecessor CSR lengths) and vocab remap temporaries
          - postings, `source_to_units`, `_term_source_counts`, derived metadata, `reuse_keys`,
            provenance dicts, and line-hash storage (either already-materialized `_line_hash_store`
            or lazy sidecar materialization estimated from file sizes without reading the files)
          - candidate graph adjacency arrays and `old_uids.tolist()` iteration temporary
          - `save()` staging copies (`adj_*` merge, `sig_posted`, `term_src_counts`, overhead)
          - migration & recovery buffers: `_census_digest()` JSON str+bytes, `TraceStore` /
            sidecar load+encode buffers, and `compaction_migration.v1.json` envelope buffers

        Does not allocate any large temporary arrays or materialize lazy line hashes; reads only
        shapes, counts, dtypes, dict lengths, and optional sidecar file sizes.
        """
        n = int(self._n)
        n_act = int(self._n_active)
        dim = int(self.dim)
        deg = max(0, int(self.max_degree))

        # 1. Active UID extraction and old_to_new remapping (int64)
        id_maps = (n + 3 * n_act) * 8  # flatnonzero/old_uids + arange + old_to_new

        # 2. Candidate dense arrays (single allocation per matrix after removing redundant copy)
        if self._is_q8:
            dense = 2 * n_act * (dim + 4)  # _X/_Zb (int8) + _X_inv/_Zb_inv (float32)
        else:
            dense = 2 * n_act * dim * 4  # _X/_Zb (float32)
        dense += dim * 12 + n_act  # mu_epoch (f32) + _live_x_sum (f64) + _active (bool)

        # 3. Pointer columns (b0/b1/dv i64, lstart/lend/epoch/src/ver i32, sha S64) + intern tables
        pointers = n_act * (8 * 3 + 4 * 5 + 64) + n_act * 8  # + new_src_of_uid list refs
        intern_tables = (len(self._src_names) + len(self._ver_names)) * 160

        # 4. CSR offsets/payloads (upper-bounded by predecessor lengths) + vocab remap temporaries
        mv_len = int(self._mv_off[n]) if len(self._mv_off) > n else 0
        sig_len = int(self._sig_off[n]) if len(self._sig_off) > n else 0
        tok_len = int(self._tok_off[n]) if len(self._tok_off) > n else 0
        csr = (
            (n_act + 1) * 8 * 3  # mv_off, sig_off, tok_off
            + mv_len * (dim + 2)  # mvq (i8) + mvs (f16)
            + sig_len * (4 + 8)  # sig_tid (i32) + sig_w (f64)
            + tok_len * 4  # tok_tid (i32)
            + n_act * 128  # _pack_csr parts list + ndarray slice view headers
        )
        vocab_remap = 2 * (sig_len + tok_len) * 8 + len(self._vocab) * 192

        # 5. Python mappings, derived metadata, reuse keys, provenance dicts, line hashes
        postings_bytes = (
            len(self.source_to_units) * 128 + n_act * 32
            + len(self.postings) * 96 + sig_len * (72 + 128)  # postings + _term_source_counts
        )
        derived_bytes = len(self._derived) * 256
        reuse_keys = self.__dict__.get("_reuse_keys")
        reuse_bytes = (
            n_act * _REUSE_KEY_BYTES
            if (reuse_keys is not None and not self._is_q8)
            else 0
        )
        provenance_bytes = (
            len(self.source_census) * _CENSUS_ENTRY_BYTES
            + len(self.retired_occurrences) * _RETIRED_ROW_BYTES
            + len(self.idf_epoch) * 128
        )
        # `_active_line_hashes` is a lazy property backed by `_line_hash_store`. Inspect the
        # backing dict directly so peak estimation never triggers lazy materialization.
        line_hashes_bytes = 0
        lh_store = self.__dict__.get("_line_hash_store")
        if lh_store is not None:
            # Per-source dict entry (~256 B) + per-line tuple slot (8 B) + Python bytes obj (~48 B
            # header + _LINE_DIGEST_BYTES payload = 64 B when _LINE_DIGEST_BYTES == 16).
            per_line_bytes = 8 + 48 + _LINE_DIGEST_BYTES
            line_hashes_bytes = sum(256 + len(rows) * per_line_bytes for rows in lh_store.values())
            lh_serial_bytes = sum(len(rows) * _LINE_DIGEST_BYTES for rows in lh_store.values())
        else:
            lh_serial_bytes = 0
            lh_dir = self.__dict__.get("_line_hashes_file")
            if lh_dir is not None:
                lh_names = self.__dict__.get("_line_hashes_file_names", _LINE_HASH_FILES_LEGACY)
                off_sz, dig_sz = 0, 0
                with contextlib.suppress(OSError):
                    off_sz = (Path(lh_dir) / lh_names[0]).stat().st_size
                with contextlib.suppress(OSError):
                    dig_sz = (Path(lh_dir) / lh_names[1]).stat().st_size
                # Materializing uint8[R, 16] into Python bytes objects expands each 16 B row to
                # ~64 B (48 B header + 16 B payload), plus 8 B tuple slot ~= (56 + 16) / 16 = 4.5x.
                lh_serial_bytes = dig_sz
                line_hashes_bytes = (
                    off_sz + dig_sz
                    + int(dig_sz * ((56 + _LINE_DIGEST_BYTES) / _LINE_DIGEST_BYTES))
                    + len(self.__dict__.get("_line_hashes_sources", ())) * 256
                )

        # 6. Candidate graph adjacency arrays + old_uids.tolist() iteration temporary
        graph = n_act * (deg * 12 + 4) + n_act * 36

        # 7. save() staging, manifest JSON serialization, and lexical cache overhead
        meta_and_json = (
            len(self.source_census) * _CENSUS_ENTRY_BYTES
            + len(self._vocab) * 96
            + (len(self._src_names) + len(self._ver_names)) * 64
        )
        lex_cache_bytes = tok_len * 32 + n_act * 64 + len(self._vocab) * 64
        save_staging = (
            n_act * (deg * 12 + 4)  # merged adj_dst, adj_w, adj_len copies
            + n_act  # active copy
            + sig_len  # sig_posted bool array
            + sig_len * 24  # term_src_counts (int64[k, 3])
            + lh_serial_bytes  # b"".join(...) serialization buffer in save()
            + meta_and_json
            + lex_cache_bytes
            + _DENSE_RELOAD_OVERHEAD_BYTES
        )

        # 8. Durable migration record, census digest, and sidecar recovery buffers:
        #    - `_census_digest()` serializes source_census -> JSON str + ASCII bytes (2x census JSON).
        #    - Each sidecar file (up to MAX_SIDECAR_BYTES) holds raw bytes + parsed dict + live
        #      store + re-encoded bytes simultaneously (~4x file size); sidecars migrate serially.
        #    - `compaction_migration.v1.json` (up to _MAX_MIGRATION_RECORD_BYTES) holds Python
        #      entries + JSON str + ASCII envelope bytes (~3x serialized record size).
        census_digest_bytes = 2 * len(self.source_census) * _CENSUS_ENTRY_BYTES
        sidecar_work_bytes = self._sidecar_migration_peak_bytes(directory)
        migration_bytes = census_digest_bytes + sidecar_work_bytes

        return (
            id_maps + dense + pointers + intern_tables + csr + vocab_remap
            + postings_bytes + derived_bytes + reuse_bytes + provenance_bytes
            + line_hashes_bytes + graph + save_staging + migration_bytes
        )

    @staticmethod
    def _sidecar_migration_peak_bytes(directory: str | Path | None) -> int:
        """Conservative byte bound for reading/writing sidecars and `compaction_migration.v1.json`.

        Uses actual file sizes capped at protocol limits (`MAX_SIDECAR_BYTES`,
        `_MAX_MIGRATION_RECORD_BYTES`) without reading any file contents.
        """
        if directory is None:
            return 0
        from .media_obs import MediaCensus, MediaObservationStore
        from .tensions import TensionStore
        from .traces import MAX_SIDECAR_BYTES, ChangeJournal, TraceStore

        root = Path(directory)
        sizes: dict[str, int] = {}
        for fname in (
            MediaCensus.FILENAME,
            MediaObservationStore.FILENAME,
            TraceStore.FILENAME,
            ChangeJournal.FILENAME,
            TensionStore.FILENAME,
        ):
            sz = 0
            with contextlib.suppress(OSError):
                sz = min(int((root / fname).stat().st_size), MAX_SIDECAR_BYTES)
            sizes[fname] = sz

        mig_sz = 0
        with contextlib.suppress(OSError):
            mig_sz = min(int((root / COMPACTION_MIGRATION_FILENAME).stat().st_size), _MAX_MIGRATION_RECORD_BYTES)

        # Sidecars migrate serially: budget the largest sidecar's raw + parsed + store + encoded
        # footprint (4x file size); media pair can hold census + obs alive together.
        trace_sz = sizes[TraceStore.FILENAME]
        media_pair_sz = sizes[MediaCensus.FILENAME] + sizes[MediaObservationStore.FILENAME]
        max_sidecar_work = 4 * max(
            trace_sz,
            media_pair_sz,
            sizes[ChangeJournal.FILENAME],
            sizes[TensionStore.FILENAME],
        )
        # Migration record holds Python entries + canonical JSON str + ASCII bytes (3x).
        # Derive expected serialized record size from existing file or from TraceStore size
        # (each entry is ~220 B JSON; 2x trace JSON covers worst-case entry expansion, capped).
        mig_json_bound = max(mig_sz, min(_MAX_MIGRATION_RECORD_BYTES, max(4096, trace_sz * 2))) if (mig_sz or trace_sz) else 4096
        return max_sidecar_work + 3 * mig_json_bound

    def compact_retired_rows(
        self,
        directory: str | Path,
        *,
        max_retained_generations: int | None = None,
        retention_grace_s: float | None = None,
        pinned_generations: Iterable[str] = (),
        before_replace: Callable[[str], None] | None = None,
    ) -> "AtlasSnapshot":
        """Atomically publish a compacted successor generation containing active units only.

        Unlike `compact_retired_dense_rows` (which packs FP32 dense rows in v6 while keeping dead
        rows in every other column), this method rewrites all columnar arrays, postings, adjacency
        lists, and interned source/version name tables with contiguous unit IDs `0..n_active-1`.
        Preserves lineage_id, epoch_id, frozen mu_epoch/idf_epoch, source_census,
        retired_occurrences, _active_line_hashes, _live_x_sum, _reuse_keys, derived metadata,
        and exact remapped graph edges. Admits the whole candidate-construction peak before the
        first large allocation (failing closed with MemoryError). Idempotent when no retired rows
        and no delta exist.
        """
        if self.frozen:
            raise TypeError("compact_retired_rows: frozen AtlasSnapshot views are read-only")
        if not self.dense_loaded:
            raise ValueError("compact_retired_rows: reload with dense columns (fail-closed)")
        max_retained_generations, grace_s, pinned_set = _validate_retention_policy(
            max_retained_generations, retention_grace_s, pinned_generations,
        )
        out = Path(directory)
        key = _disk_key(out)
        if key not in self.__dict__.get("_disk_bases", {}):
            raise ValueError("compact_retired_rows requires a loaded or last-saved index directory")
        if not _owns_serving_digest(self, out):
            raise ValueError("compact_retired_rows is in-place only for the owning index directory")

        def _pack_csr(off: np.ndarray, data: np.ndarray, uids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            starts = off[uids]
            ends = off[uids + 1]
            lens = ends - starts
            new_off = np.zeros(len(uids) + 1, dtype=np.int64)
            np.cumsum(lens, out=new_off[1:])
            total = int(new_off[-1])
            if total == 0:
                return new_off, np.zeros((0, *data.shape[1:]), dtype=data.dtype)
            parts = [data[int(s):int(e)] for s, e in zip(starts.tolist(), ends.tolist()) if e > s]
            return new_off, np.concatenate(parts, axis=0)

        with self._lock:
            self._ensure_raw_q8_validated()
            with _exclusive_maintenance_lock(out, action="compact_retired_rows"):
                # Finish or reject any interrupted compaction migration BEFORE the no-op early return.
                # Admit the bounded sidecar recovery buffer before reading/parsing migration JSON.
                prior_migration: dict[str, Any] | None = None
                if (out / COMPACTION_MIGRATION_FILENAME).is_file():
                    rec_bytes = self._sidecar_migration_peak_bytes(out) + 2 * len(self.source_census) * _CENSUS_ENTRY_BYTES
                    _admit_dense_host_bytes(rec_bytes, f"compaction migration recovery ({out.name})")
                    prior_migration = self._recover_compaction_migration_locked(out, snapshot=self)
                    if prior_migration["status"] == "failed_closed":
                        raise SnapshotConflict(
                            f"compact_retired_rows refused: interrupted compaction migration in {out} "
                            f"failed closed ({prior_migration.get('reason', 'unknown')})"
                        )
                n = self._n
                if n == self._n_active and not self._delta_adj:
                    if prior_migration is not None:
                        self._last_compaction_trace_report = prior_migration.get("trace_report")
                    if max_retained_generations is not None or retention_grace_s is not None:
                        self.collect_expired_generations(
                            out,
                            max_retained_generations=max_retained_generations,
                            retention_grace_s=grace_s,
                            pinned_generations=pinned_set,
                        )
                    return self

                # Admit the whole candidate + staging + migration peak BEFORE allocating old_uids,
                # old_to_new, the candidate snapshot, dense/CSR/graph arrays, or migration records.
                peak_bytes = self._compaction_peak_bytes(out)
                _admit_dense_host_bytes(
                    peak_bytes,
                    f"full-row snapshot compaction ({self._n_active}/{n} active units, "
                    f"dim={self.dim}, storage={self.dense_storage}, max_degree={self.max_degree})",
                )

                old_uids = np.asarray(np.flatnonzero(self._active[:n]), dtype=np.int64)
                n_act = int(old_uids.shape[0])
                old_to_new = np.full(n, -1, dtype=np.int64)
                old_to_new[old_uids] = np.arange(n_act, dtype=np.int64)

                cand = AtlasSnapshot(
                    dim=self.dim,
                    encoder_id=self.encoder_id,
                    max_degree=self.max_degree,
                    sparse_top_l=self.sparse_top_l,
                    posting_source_cap=self.posting_source_cap,
                    posting_df_cap=self.posting_df_cap,
                    dense_candidates=self.dense_candidates,
                    lex_candidates=self.lex_candidates,
                    edge_scorer=self.edge_scorer,
                    include_source_context=self.include_source_context,
                    tokenizer_version=self.tokenizer_version,
                    dense_storage=self.dense_storage,
                    include_containers=self.include_containers,
                    max_subspans=self.max_subspans,
                    min_bytes=self.min_bytes,
                    max_bytes=self.max_bytes,
                    overlap_bytes=self.overlap_bytes,
                )
                cand._graph_order_cfg = self._graph_order_cfg
                cand._active_dense_only_persistence = self._active_dense_only_persistence
                cand.epoch_id = self.epoch_id
                cand.data_version = self.data_version + 1
                cand.epoch_unit_count = self.epoch_unit_count
                cand.mu_epoch = np.array(self.mu_epoch, dtype=np.float32, copy=True)
                cand.idf_epoch = dict(self.idf_epoch)
                cand._live_x_sum = np.array(self._live_x_sum, dtype=np.float64, copy=True)
                cand._raw_q8_validated = True
                cand._retired_in_epoch = self._retired_in_epoch
                cand.lineage_id = self.lineage_id
                cand.generation_instance_id = uuid.uuid4().hex
                cand.provenance_schema = self.provenance_schema
                cand.next_occurrence_id = self.next_occurrence_id
                cand.source_census = {sid: dict(e) for sid, e in self.source_census.items()}
                cand.retired_occurrences = [list(item) for item in self.retired_occurrences]
                # `_active_line_hashes` is a lazy property after `load()`: copy `_line_hash_store`
                # if already materialized, else read straight from `_materialize_line_hashes()` so a
                # failed compaction never mutates `self` and persisted sidecar hashes are preserved.
                existing_lh = self.__dict__.get("_line_hash_store")
                if existing_lh is not None:
                    cand._active_line_hashes = dict(existing_lh)
                else:
                    cand._active_line_hashes = dict(self._materialize_line_hashes())
                cand._disk_bases = dict(self.__dict__.get("_disk_bases", {}))
                cand._loaded_dir = getattr(self, "_loaded_dir", None)
                cand._serving_digest_dir = getattr(self, "_serving_digest_dir", None)
                cand._diverged_disk_keys = set(getattr(self, "_diverged_disk_keys", ()))
                cand._loaded_manifest_sha256 = ""
                cand._uid_epoch = int(self._uid_epoch) + 1
                cand._last_compaction_trace_report = None

                cand._n = n_act
                cand._n_active = n_act
                cand._active = np.ones(n_act, dtype=np.bool_)

                # Integer-array advanced indexing already returns fresh, independent arrays;
                # np.asarray avoids a redundant second full-size copy while ensuring exact dtype.
                if self._is_q8:
                    cand._X = np.asarray(self._X[old_uids], dtype=np.int8)
                    cand._X_inv = np.asarray(self._X_inv[old_uids], dtype=np.float32)
                    cand._Zb = np.asarray(self._Zb[old_uids], dtype=np.int8)
                    cand._Zb_inv = np.asarray(self._Zb_inv[old_uids], dtype=np.float32)
                else:
                    cand._X = np.asarray(self._X[old_uids], dtype=np.float32)
                    cand._Zb = np.asarray(self._Zb[old_uids], dtype=np.float32)
                    cand._X_inv = None
                    cand._Zb_inv = None

                cand._p_b0 = np.asarray(self._p_b0[old_uids], dtype=np.int64)
                cand._p_b1 = np.asarray(self._p_b1[old_uids], dtype=np.int64)
                cand._p_lstart = np.asarray(self._p_lstart[old_uids], dtype=np.int32)
                cand._p_lend = np.asarray(self._p_lend[old_uids], dtype=np.int32)
                cand._p_sha = np.asarray(self._p_sha[old_uids], dtype="S64")
                cand._p_epoch = np.asarray(self._p_epoch[old_uids], dtype=np.int32)
                cand._p_dv = np.asarray(self._p_dv[old_uids], dtype=np.int64)

                new_p_src = np.empty(n_act, dtype=np.int32)
                new_p_ver = np.empty(n_act, dtype=np.int32)
                new_src_of_uid: list[str] = []
                for nu, ou in enumerate(old_uids.tolist()):
                    sname = self._src_names[int(self._p_src[ou])]
                    vname = self._ver_names[int(self._p_ver[ou])]
                    new_p_src[nu] = _intern(cand._src_names, cand._src_lookup, sname)
                    new_p_ver[nu] = _intern(cand._ver_names, cand._ver_lookup, vname)
                    new_src_of_uid.append(sname)
                cand._p_src = new_p_src
                cand._p_ver = new_p_ver

                cand._mv_off, cand._mvq = _pack_csr(self._mv_off, self._mvq, old_uids)
                _, cand._mvs = _pack_csr(self._mv_off, self._mvs, old_uids)
                cand._sig_off, old_sig_tid = _pack_csr(self._sig_off, self._sig_tid, old_uids)
                _, cand._sig_w = _pack_csr(self._sig_off, self._sig_w, old_uids)
                cand._tok_off, old_tok_tid = _pack_csr(self._tok_off, self._tok_tid, old_uids)

                used_tids = np.unique(
                    np.concatenate([
                        old_sig_tid.astype(np.int64, copy=False),
                        old_tok_tid.astype(np.int64, copy=False),
                    ])
                )
                tid_remap: dict[int, int] = {}
                for ot in used_tids.tolist():
                    tid_remap[ot] = _intern(cand._vocab, cand._vocab_lookup, self._vocab[ot])
                cand._sig_tid = (
                    np.fromiter((tid_remap[int(t)] for t in old_sig_tid), dtype=np.int32, count=old_sig_tid.size)
                    if old_sig_tid.size else np.zeros(0, dtype=np.int32)
                )
                cand._tok_tid = (
                    np.fromiter((tid_remap[int(t)] for t in old_tok_tid), dtype=np.int32, count=old_tok_tid.size)
                    if old_tok_tid.size else np.zeros(0, dtype=np.int32)
                )

                for sname, uids in self.source_to_units.items():
                    mapped = [int(old_to_new[u]) for u in uids if 0 <= u < n and old_to_new[u] >= 0]
                    if mapped:
                        cand.source_to_units[sname] = mapped
                for term, plist in self.postings.items():
                    remapped: dict[int, float] = {}
                    for ou, w in plist.items():
                        if 0 <= ou < n:
                            nu = int(old_to_new[ou])
                            if nu >= 0:
                                remapped[nu] = float(w)
                                cand._term_source_counts[(term, new_src_of_uid[nu])] += 1
                    if remapped:
                        cand.postings[term] = remapped
                if self._derived:
                    cand._derived = {
                        int(old_to_new[ou]): meta
                        for ou, meta in self._derived.items()
                        if 0 <= ou < n and old_to_new[ou] >= 0
                    }
                reuse_keys = self.__dict__.get("_reuse_keys")
                if (reuse_keys is not None and not self._is_q8
                        and reuse_keys.shape == (n_act, _REUSE_KEY_BYTES)):
                    rk = np.array(reuse_keys, dtype=np.uint8, copy=True)
                    rk.setflags(write=False)
                    cand._reuse_keys = rk
                else:
                    cand._reuse_keys = None

                deg = self.max_degree
                adj_dst = np.full((n_act, deg), -1, dtype=np.int32)
                adj_w = np.zeros((n_act, deg), dtype=np.float64)
                adj_len = np.zeros(n_act, dtype=np.int32)
                if deg > 0:
                    delta = self._delta_adj
                    for nu, ou in enumerate(old_uids.tolist()):
                        if ou in delta:
                            items = delta[ou].items()
                        else:
                            k = int(self._adj_len[ou])
                            items = zip(self._adj_dst[ou, :k].tolist(), self._adj_w[ou, :k].tolist())
                        out_pos = 0
                        for dst, wt in items:
                            if 0 <= dst < n:
                                nd = int(old_to_new[dst])
                                if nd >= 0 and nd != nu and out_pos < deg:
                                    adj_dst[nu, out_pos] = nd
                                    adj_w[nu, out_pos] = float(wt)
                                    out_pos += 1
                        adj_len[nu] = out_pos
                cand._adj_dst = adj_dst
                cand._adj_w = adj_w
                cand._adj_len = adj_len
                cand._delta_adj = {}

                # Persist the durable migration intent record BEFORE replacing manifest.json so
                # any crash after commit can recover sidecars from disk without the old snapshot.
                old_gen = self._committed_generation()
                intent = self._prepare_compaction_migration_record(
                    out, cand, old_to_new, old_gen=old_gen,
                )
                if intent is not None:
                    _write_compaction_migration(out, intent)

                try:
                    cand.save(
                        out,
                        before_replace=before_replace,
                        max_retained_generations=max_retained_generations,
                        retention_grace_s=grace_s,
                        pinned_generations=pinned_set,
                    )
                except BaseException:
                    # If manifest did NOT replace, clean up the aborted intent record immediately.
                    if intent is not None:
                        with contextlib.suppress(OSError):
                            raw_cur = _read_manifest_bytes(out / "manifest.json")
                            if (
                                raw_cur is not None
                                and old_gen is not None
                                and hashlib.sha256(raw_cur).hexdigest() == old_gen.manifest_sha256
                            ):
                                (out / COMPACTION_MIGRATION_FILENAME).unlink(missing_ok=True)
                    raise

                if intent is not None:
                    new_gen = cand._committed_generation()
                    if new_gen is not None:
                        intent["to_generation"] = list(new_gen)
                        _write_compaction_migration(out, intent)
                    rec = self._recover_compaction_migration_locked(out, snapshot=cand)
                    cand._last_compaction_trace_report = rec.get("trace_report")
                    if rec["status"] == "failed_closed":
                        raise SnapshotConflict(
                            f"compaction committed, but sidecar migration failed closed "
                            f"({rec.get('reason', 'unknown')}); reload will refuse stale sidecars"
                        )
                return cand

    @property
    def uid_epoch(self) -> int:
        """Monotonic counter incremented each time `compact_retired_rows()` renumbers active unit IDs."""
        return int(self._uid_epoch)

    def _committed_generation(self) -> Any | None:
        from .traces import Generation, TraceError

        try:
            return Generation.of(self)
        except (TraceError, ValueError, TypeError):
            return None

    def _prepare_compaction_migration_record(
        self,
        out: Path,
        cand: "AtlasSnapshot",
        old_to_new: np.ndarray,
        *,
        old_gen: Any | None,
    ) -> dict[str, Any] | None:
        """Build the durable write-ahead migration record persisted BEFORE manifest replacement."""
        if old_gen is None:
            return None
        from .media_obs import MediaCensus, MediaObservationStore
        from .tensions import TensionStore
        from .traces import ChangeJournal, TraceStore

        has_media = (
            (out / MediaCensus.FILENAME).is_file()
            and (out / MediaObservationStore.FILENAME).is_file()
        )
        has_traces = (out / TraceStore.FILENAME).is_file()
        has_journal = (out / ChangeJournal.FILENAME).is_file()
        has_tensions = (out / TensionStore.FILENAME).is_file()

        entries: list[list[Any]] = []
        trace_pd = ""
        if has_traces:
            pd = TraceStore.peek_policy_digest(out, old_gen)
            if pd is not None:
                trace_pd = pd
                traces = TraceStore.load(out, old_gen, policy_digest=pd)
                if traces.load_status == "ok":
                    ref_by_uid: dict[int, tuple[str, int, str]] = {}
                    ambiguous: set[int] = set()
                    for k in (*traces.units.keys(), *(tuple(u) for r in (*traces.agent_notes, *traces.conflict_trails) for u in r["units"])):
                        if len(k) != 4:
                            continue
                        sid, ou, occ, span_sha = str(k[0]), int(k[1]), int(k[2]), str(k[3])
                        prev = ref_by_uid.get(ou)
                        cur = (sid, occ, span_sha)
                        if prev is None:
                            ref_by_uid[ou] = cur
                        elif prev != cur:
                            ambiguous.add(ou)
                    n_map = int(old_to_new.shape[0])
                    for ou in sorted(ref_by_uid):
                        if ou in ambiguous or not (0 <= ou < n_map and ou < self._n and bool(self._active[ou])):
                            continue
                        nu = int(old_to_new[ou])
                        if not (0 <= nu < cand._n):
                            continue
                        sid, occ, span_sha = ref_by_uid[ou]
                        c_entry = self.source_census.get(sid)
                        fsha = c_entry.get("content_sha256") if isinstance(c_entry, Mapping) else None
                        if not (isinstance(fsha, str) and len(fsha) == 64 and c_entry.get("occurrence_id") == occ):
                            continue
                        try:
                            old_ptr = self.pointers[ou]
                            new_ptr = cand.pointers[nu]
                            if new_ptr.source_id != sid or pointer_content_sha256(new_ptr) != span_sha:
                                continue
                            old_loc = pointer_location_identity(old_ptr, file_sha256=fsha)
                            new_loc = pointer_location_identity(new_ptr, file_sha256=fsha)
                            if old_loc != new_loc:
                                continue
                        except (ValueError, TypeError, LookupError):
                            continue
                        loc_sha = hashlib.sha256(old_loc).hexdigest()
                        entries.append([ou, nu, sid, occ, span_sha, loc_sha])

        return {
            "schema": COMPACTION_MIGRATION_SCHEMA,
            "state": "pending",
            "from_generation": list(old_gen),
            "to_epoch_id": int(cand.epoch_id),
            "to_data_version": int(cand.data_version),
            "to_uid_epoch": int(cand.uid_epoch),
            "expected_to_n_units": int(cand._n),
            "from_census_sha256": _census_digest(self.source_census),
            "to_generation": None,
            "entries": entries,
            "trace_policy_digest": trace_pd,
            "trace_report": None,
            "sidecars": {
                "media": "pending" if has_media else "absent",
                "traces": "pending" if has_traces else "absent",
                "journal": "pending" if has_journal else "absent",
                "tensions": "pending" if has_tensions else "absent",
            },
        }

    @classmethod
    def recover_compaction_migration(
        cls,
        directory: str | Path,
        *,
        snapshot: "AtlasSnapshot | None" = None,
    ) -> dict[str, Any]:
        """Recover an interrupted full-row compaction sidecar migration under exclusive `daemon.lock`.

        Idempotent and disk-driven: does not require the old snapshot in memory, verifies every
        migrated endpoint against the durable `location_identity_sha256`, never overwrites a
        sidecar already bound to the committed generation, and fails closed on missing/corrupt
        migration metadata or generation mismatch.
        """
        out = Path(directory)
        with _exclusive_maintenance_lock(out, action="recover_compaction_migration"):
            if (out / COMPACTION_MIGRATION_FILENAME).is_file():
                rec_bytes = cls._sidecar_migration_peak_bytes(out)
                if snapshot is not None:
                    rec_bytes += 2 * len(snapshot.source_census) * _CENSUS_ENTRY_BYTES
                _admit_dense_host_bytes(rec_bytes, f"compaction migration recovery ({out.name})")
            return cls._recover_compaction_migration_locked(out, snapshot=snapshot)

    @classmethod
    def _recover_compaction_migration_locked(
        cls,
        out: Path,
        *,
        snapshot: "AtlasSnapshot | None" = None,
    ) -> dict[str, Any]:
        from .media_obs import MediaCensus, MediaObservationStore, media_alive
        from .tensions import TensionStore
        from .traces import ChangeJournal, Generation, TraceStore

        rec, status = _read_compaction_migration(out)
        if status == "none":
            return {"status": "none", "sidecars": {}, "trace_report": None}
        if status != "ok" or rec is None:
            return {"status": "failed_closed", "reason": status, "sidecars": {}, "trace_report": None}

        cur_snap = snapshot
        if cur_snap is None or cur_snap._committed_generation() is None:
            cur_snap = cls.load(out)
        cur_gen = cur_snap._committed_generation()
        if cur_gen is None:
            return {"status": "failed_closed", "reason": "uncommitted_snapshot", "sidecars": {}, "trace_report": None}

        from_gen = Generation(*rec["from_generation"])
        mig_path = out / COMPACTION_MIGRATION_FILENAME

        # Case 1: crash BEFORE manifest replacement — abort intent cleanly, old sidecars stay intact.
        if cur_gen == from_gen:
            with contextlib.suppress(OSError):
                mig_path.unlink(missing_ok=True)
            return {"status": "aborted_pre_commit", "sidecars": dict(rec["sidecars"]), "trace_report": None}

        # Case 2: verify disk manifest matches the exact expected post-compaction target.
        to_gen_raw = rec.get("to_generation")
        if to_gen_raw is not None and list(cur_gen) != to_gen_raw:
            return {"status": "failed_closed", "reason": "generation_mismatch", "sidecars": dict(rec["sidecars"]), "trace_report": None}
        if (
            cur_gen.lineage != from_gen.lineage
            or cur_gen.epoch_id != rec["to_epoch_id"]
            or cur_gen.data_version != rec["to_data_version"]
            or cur_snap.uid_epoch != rec["to_uid_epoch"]
            or cur_snap._n != rec["expected_to_n_units"]
        ):
            return {"status": "failed_closed", "reason": "generation_mismatch", "sidecars": dict(rec["sidecars"]), "trace_report": None}
        if _census_digest(cur_snap.source_census) != rec["from_census_sha256"]:
            return {"status": "failed_closed", "reason": "census_mismatch", "sidecars": dict(rec["sidecars"]), "trace_report": None}

        if to_gen_raw is None:
            rec["to_generation"] = list(cur_gen)
            _write_compaction_migration(out, rec)

        sidecar_status: dict[str, str] = {}
        trace_report: dict[str, Any] | None = None
        any_failed = False

        # 1. Media sidecars first, recovered independently so a crash between
        #    `media_census.save()` and `media_obs.save()` resumes cleanly without overwriting.
        m_alive: Callable[[Sequence[Any]], bool] = lambda _k: False
        media_path = out / MediaCensus.FILENAME
        obs_path = out / MediaObservationStore.FILENAME
        if media_path.is_file() or obs_path.is_file():
            media_census: MediaCensus | None = None
            mc_state = "absent"
            if media_path.is_file():
                m_cur = MediaCensus.load(out, cur_gen)
                if m_cur.load_status == "ok":
                    media_census, mc_state = m_cur, "already_current"
                else:
                    m_old = MediaCensus.load(out, from_gen)
                    if m_old.load_status == "ok":
                        m_old.rebind(cur_gen)
                        m_old.save(out)
                        media_census, mc_state = m_old, "migrated"
                    else:
                        mc_state = "failed_closed"
                        any_failed = True

            media_obs_store: MediaObservationStore | None = None
            mo_state = "absent"
            if obs_path.is_file():
                o_cur = MediaObservationStore.load(out, cur_gen)
                if o_cur.load_status == "ok":
                    media_obs_store, mo_state = o_cur, "already_current"
                elif media_census is not None:
                    o_old = MediaObservationStore.load(out, from_gen)
                    if o_old.load_status == "ok":
                        o_old.on_corpus_delta(cur_gen, media_census)
                        o_old.save(out)
                        media_obs_store, mo_state = o_old, "migrated"
                    else:
                        mo_state = "failed_closed"
                        any_failed = True
                else:
                    mo_state = "failed_closed"
                    any_failed = True

            sidecar_status["media_census"] = mc_state
            sidecar_status["media_obs"] = mo_state
            rec["sidecars"]["media_census"] = mc_state
            rec["sidecars"]["media_obs"] = mo_state
            if mc_state == "failed_closed" or mo_state == "failed_closed":
                sidecar_status["media"] = "failed_closed"
            elif "migrated" in (mc_state, mo_state):
                sidecar_status["media"] = "migrated"
                if media_census is not None and media_obs_store is not None:
                    m_alive = media_alive(media_census, media_obs_store)
            else:
                sidecar_status["media"] = "already_current"
                if media_census is not None and media_obs_store is not None:
                    m_alive = media_alive(media_census, media_obs_store)
        else:
            sidecar_status["media"] = "absent"
        rec["sidecars"]["media"] = sidecar_status["media"]
        _write_compaction_migration(out, rec)

        # 2. TraceStore (notes, conflicts, unit signals, coaccess, churn).
        traces_path = out / TraceStore.FILENAME
        trace_pd = rec.get("trace_policy_digest", "")
        if traces_path.is_file():
            cur_pd = TraceStore.peek_policy_digest(out, cur_gen)
            if cur_pd is not None and TraceStore.load(out, cur_gen, policy_digest=cur_pd).load_status == "ok":
                sidecar_status["traces"] = "already_current"
                # Reuse the persisted trace_report so ChangeJournal still records dropped ids on retry.
                trace_report = rec.get("trace_report")
            else:
                old_pd = trace_pd or TraceStore.peek_policy_digest(out, from_gen)
                if old_pd is None:
                    sidecar_status["traces"] = "failed_closed"
                    any_failed = True
                else:
                    t_old = TraceStore.load(out, from_gen, policy_digest=old_pd)
                    if t_old.load_status != "ok":
                        sidecar_status["traces"] = "failed_closed"
                        any_failed = True
                    else:
                        remap: dict[int, int] = {}
                        entry_by_old: dict[int, tuple[int, str, int, str, str]] = {}
                        for ou, nu, sid, occ, span_sha, loc_sha in rec["entries"]:
                            remap[int(ou)] = int(nu)
                            entry_by_old[int(ou)] = (int(nu), str(sid), int(occ), str(span_sha), str(loc_sha))

                        def _verify_unit(old_key: Sequence[Any], new_uid: int) -> bool:
                            sid, old_uid, occ, span_sha = old_key
                            meta = entry_by_old.get(int(old_uid))
                            if meta is None:
                                return False
                            exp_nu, exp_sid, exp_occ, exp_span, exp_loc = meta
                            if (new_uid, str(sid), int(occ), str(span_sha)) != (exp_nu, exp_sid, exp_occ, exp_span):
                                return False
                            if not (0 <= new_uid < cur_snap._n):
                                return False
                            c_entry = cur_snap.source_census.get(sid)
                            fsha = c_entry.get("content_sha256") if isinstance(c_entry, Mapping) else None
                            if not (isinstance(fsha, str) and len(fsha) == 64 and c_entry.get("occurrence_id") == occ):
                                return False
                            try:
                                new_ptr = cur_snap.pointers[new_uid]
                                if new_ptr.source_id != sid or pointer_content_sha256(new_ptr) != span_sha:
                                    return False
                                cur_loc = hashlib.sha256(
                                    pointer_location_identity(new_ptr, file_sha256=fsha)
                                ).hexdigest()
                                return cur_loc == exp_loc
                            except (ValueError, TypeError, LookupError):
                                return False

                        trace_report = t_old.on_corpus_delta(
                            cur_gen,
                            cur_snap.source_census,
                            active_unit_ids=range(cur_snap._n),
                            uid_remap=remap,
                            verify_unit=_verify_unit,
                            uid_renumbered=True,
                            media_alive=m_alive,
                        )
                        t_old.save(out)
                        rec["trace_report"] = trace_report
                        sidecar_status["traces"] = "migrated"
        else:
            sidecar_status["traces"] = "absent"
        rec["sidecars"]["traces"] = sidecar_status["traces"]
        _write_compaction_migration(out, rec)

        # 3. ChangeJournal.
        journal_path = out / ChangeJournal.FILENAME
        if journal_path.is_file():
            j_cur = ChangeJournal.load(out, cur_gen)
            if j_cur.load_status == "ok":
                sidecar_status["journal"] = "already_current"
            else:
                j_old = ChangeJournal.load(out, from_gen)
                if j_old.load_status == "ok":
                    j_old.record_transition(cur_gen, cur_snap.source_census, cur_snap.source_census, trace_report)
                    j_old.save(out)
                    sidecar_status["journal"] = "migrated"
                else:
                    sidecar_status["journal"] = "failed_closed"
                    any_failed = True
        else:
            sidecar_status["journal"] = "absent"
        rec["sidecars"]["journal"] = sidecar_status["journal"]
        _write_compaction_migration(out, rec)

        # 4. TensionStore.
        tensions_path = out / TensionStore.FILENAME
        if tensions_path.is_file():
            tn_cur = TensionStore.load(out, cur_gen)
            if tn_cur.load_status == "ok":
                sidecar_status["tensions"] = "already_current"
            else:
                tn_old = TensionStore.load(out, from_gen)
                if tn_old.load_status == "ok":
                    tn_old.rebind(cur_gen)
                    tn_old.save(out)
                    sidecar_status["tensions"] = "migrated"
                else:
                    sidecar_status["tensions"] = "failed_closed"
                    any_failed = True
        else:
            sidecar_status["tensions"] = "absent"
        rec["sidecars"]["tensions"] = sidecar_status["tensions"]

        if any_failed:
            rec["state"] = "failed_closed"
            _write_compaction_migration(out, rec)
            return {
                "status": "failed_closed",
                "reason": "sidecar_migration_failed",
                "sidecars": sidecar_status,
                "trace_report": trace_report,
            }

        with contextlib.suppress(OSError):
            mig_path.unlink(missing_ok=True)
        overall = (
            "migrated"
            if any(v == "migrated" for v in sidecar_status.values())
            else "already_complete"
        )
        return {"status": overall, "sidecars": sidecar_status, "trace_report": trace_report}

    def save(
        self, directory: str | Path, *, before_replace: Callable[[str], None] | None = None,
        compact_retired_dense: bool | None = None, expected_manifest_token: str | None = None,
        expected_disk_key: str | None = None, expected_dir_identity: tuple[int, int] | None = None,
        rebind_serving_dir: bool = False, lexical_cache: bool = True,
        max_retained_generations: int | None = None,
        retention_grace_s: float | None = None,
        pinned_generations: Iterable[str] = (),
    ) -> Path:
        """Persist the snapshot as versioned column .npy files; the manifest swap is the commit.

        `lexical_cache`: once committed, also leave the word index of this generation beside it for the next
        process that serves it (`engine.save_lexical_cache`). It is only ever a copy of what can be built again,
        so nothing about it can fail a save. A caller that will serve the index itself builds it later anyway,
        when this snapshot's memory is free again, and passes False.

        `rebind_serving_dir=True` (only `Atlas.maintain(persist_dir=...)`, whose committed candidate
        becomes the live serving state): the committed manifest becomes this snapshot's serving
        manifest even when it was loaded from another directory; its digest is stamped from the exact
        committed bytes and `_serving_digest_dir` (plus `_loaded_dir`, when the snapshot was loaded from
        disk) is rebound to `directory`. A plain save to another directory (backup/export) never rebinds
        or re-stamps.

        Never mutates the snapshot (name tables are sliced, not interned), so a frozen
        view can be saved lock-free while the live snapshot keeps maintaining.

        Under the writer lock: CAS against the unified manifest token this instance loaded
        or last saved, write and fsync every column (plus the active-only line-fingerprint
        sidecar) and the temp manifest, call `before_replace(new_token)`, then swap. Any
        failure before the swap leaves the disk untouched; the staged generation is removed only
        when the manifest positively proves it unpublished.

        Pinned publication (`atlas.maintain(persist_dir=...)`): `expected_manifest_token` is the CAS
        base passed explicitly (`_ABSENT_MANIFEST_TOKEN` = the manifest must still be absent) instead
        of being looked up under a re-resolved directory key, and `expected_disk_key` is the
        destination's `_disk_key` pinned by the caller. A resolved-identity change (or a directory
        swapped under the same path) at entry, under the writer lock, or after staging raises
        SnapshotConflict before columns are staged, respectively before `before_replace` and the swap.
        `expected_dir_identity` additionally pins the physical directory (`_dir_identity`) at every one of
        those stages; it must already exist and is never re-created here.
        The identity pin and the manifest CAS are re-verified AFTER `before_replace` returns, right
        before the swap, so a shift or foreign manifest landing during the callback is never overwritten.
        No caller code runs after that.

        A destination whose recorded generation this snapshot does not descend from (`Atlas.refresh()` adopted
        another directory's) raises SnapshotConflict, whatever base is passed.
        """
        with self._lock:  # what is cached is what was committed
            final = self._save_impl(
                directory, before_replace=before_replace, compact_retired_dense=compact_retired_dense,
                expected_manifest_token=expected_manifest_token, expected_disk_key=expected_disk_key,
                expected_dir_identity=expected_dir_identity, rebind_serving_dir=rebind_serving_dir,
                max_retained_generations=max_retained_generations,
                retention_grace_s=retention_grace_s,
                pinned_generations=pinned_generations,
            )
            if lexical_cache:
                from .engine import cache_committed_lexicon

                cache_committed_lexicon(self, final.parent)
        return final

    def _refuse_diverged_destination(self, disk_key: str) -> None:
        """Refuse to publish over a generation this snapshot does not descend from: its CAS base may still match
        the disk, yet overwriting it could restore a source that was withdrawn there."""
        if disk_key in self._diverged_disk_keys:
            raise SnapshotConflict(
                f"{disk_key} holds a generation this snapshot does not descend from (another directory's was adopted "
                "since); refresh() from it, or open it with a fresh load, and replay the changes there")

    def _save_impl(
        self, directory: str | Path, *, before_replace: Callable[[str], None] | None = None,
        compact_retired_dense: bool | None = None, expected_manifest_token: str | None = None,
        expected_disk_key: str | None = None, expected_dir_identity: tuple[int, int] | None = None,
        rebind_serving_dir: bool = False, _swap_intent: tuple[Publication, int] | None = None,
        max_retained_generations: int | None = None,
        retention_grace_s: float | None = None,
        pinned_generations: Iterable[str] = (),
    ) -> Path:
        """`save()`, plus the durable commit's own `_swap_intent` (its publication and sequence id, passed only by
        `Atlas._commit_to_disk`): the new token is recorded there as the very last step before the swap, so a commit
        that never reaches it provably never landed, and one that does may have, whatever is raised afterwards."""
        max_retained_generations, grace_s, pinned_set = _validate_retention_policy(
            max_retained_generations, retention_grace_s, pinned_generations,
        )
        # Compared again after the final manifest read: exact built-in types run no caller-defined code there.
        if (any(v is not None and type(v) is not str for v in (expected_manifest_token, expected_disk_key))
                or not is_plain_identity(expected_dir_identity)):
            raise TypeError("save: the expected manifest token, disk key and directory identity must be plain "
                            "str, str and (int, int) values")
        if _swap_intent is not None:
            if type(_swap_intent) is not tuple or [type(v) for v in _swap_intent] != [Publication, int]:
                raise TypeError("_swap_intent must be an exact (Publication, sequence id) pair")
            if expected_disk_key is None:
                raise ValueError("_swap_intent requires the caller-pinned expected_disk_key")
        if not self.dense_loaded:
            raise ValueError("save: snapshot was loaded with load_dense=False (BM25-only); reload with dense columns (fail-closed)")
        out = Path(directory)
        # Rebind only to the caller-pinned destination. Resolving the path independently here and then
        # checking expected_disk_key leaves a junction-swap window between those two resolutions.
        if rebind_serving_dir:
            if expected_disk_key is None:
                raise ValueError("rebind_serving_dir requires the caller-pinned expected_disk_key")
            if _disk_key(out) != expected_disk_key:
                raise SnapshotConflict(
                    f"{out} no longer resolves to the pinned destination {expected_disk_key!r} (at save entry); "
                    "nothing was published"
                )
            pinned_serving_dir = expected_disk_key

        def check_pinned_key(stage: str) -> None:
            if expected_disk_key is not None and _disk_key(out) != expected_disk_key:
                raise SnapshotConflict(
                    f"{out} no longer resolves to the pinned destination {expected_disk_key!r} ({stage}); "
                    "nothing was published"
                )
            if expected_dir_identity is not None:
                try:
                    identity = _dir_identity(out)
                except FileNotFoundError:
                    identity = None
                if identity != expected_dir_identity:
                    raise SnapshotConflict(f"{out} was replaced by another directory ({stage}); nothing was published")

        check_pinned_key("at entry")
        self._refuse_diverged_destination(expected_disk_key if expected_disk_key is not None else _disk_key(out))
        if expected_dir_identity is None:
            out.mkdir(parents=True, exist_ok=True)
        with self._lock:
            if compact_retired_dense is not None and type(compact_retired_dense) is not bool:
                raise ValueError("compact_retired_dense must be a bool or None")
            active_dense_only = (
                self._active_dense_only_persistence
                if compact_retired_dense is None else compact_retired_dense
            )
            if compact_retired_dense is True:
                key = _disk_key(out)
                if key not in self.__dict__.get("_disk_bases", {}) or not _owns_serving_digest(self, out):
                    raise ValueError("compacting dense rows requires the bound owning index directory")
            if self._active_dense_only_persistence and not active_dense_only:
                raise ValueError("active-only dense persistence cannot be expanded after retired rows were dropped")
            if active_dense_only and self._is_q8:
                raise ValueError("active-only dense persistence requires FP32 dense storage")
            if active_dense_only and self._is_derived_generation():
                raise ValueError("active-only dense persistence does not support derived generations")
            self._ensure_raw_q8_validated()  # never re-publish unscanned INT8 raw rows / live sum
            n = self._n
            n_vocab, n_src, n_ver = self._name_table_lens()
            vocab = self._vocab[:n_vocab]  # private copy; extended locally if needed
            lookup = self._vocab_lookup

            def save_tid(term: str) -> int:
                i = lookup.get(term)
                if i is None or i >= n_vocab:
                    i = len(vocab)
                    vocab.append(term)
                return i
            act = np.array(self._active[:n])
            # Merged adjacency (base + delta) for active units only
            adj_dst = np.array(self._adj_dst[:n])
            adj_w = np.array(self._adj_w[:n])
            adj_len = np.array(self._adj_len[:n])
            for uid, row in self._delta_adj.items():
                k = len(row)
                adj_dst[uid] = -1
                adj_w[uid] = 0.0
                adj_dst[uid, :k] = list(row.keys())
                adj_w[uid, :k] = list(row.values())
                adj_len[uid] = k
            adj_dst[~act] = -1
            adj_w[~act] = 0.0
            adj_len[~act] = 0

            # Exact posting membership flag per signature entry (survives cap history)
            n_sig = int(self._sig_off[n])
            sig_posted = np.zeros(n_sig, dtype=np.bool_)
            voc = vocab
            postings = self.postings
            for uid in np.flatnonzero(act).tolist():
                a, b = int(self._sig_off[uid]), int(self._sig_off[uid + 1])
                for j, tid in enumerate(self._sig_tid[a:b].tolist()):
                    plist = postings.get(voc[tid])
                    if plist is not None and uid in plist:
                        sig_posted[a + j] = True

            # Per-(term, source) posting counts written directly into one pre-sized array,
            # holding at most one term's distinct sources in temporary memory at a time.
            p_src = self._p_src[:n]
            total_tc = 0
            for term in voc:
                plist = postings.get(term)
                if not plist:
                    continue
                total_tc += len({int(p_src[uid]) for uid in plist if 0 <= uid < n and act[uid]})
            tc_arr = np.empty((total_tc, 3), dtype=np.int64)
            pos = 0
            for tid, term in enumerate(voc):
                plist = postings.get(term)
                if not plist:
                    continue
                src_counts: Counter[int] = Counter()
                for uid in plist:
                    if 0 <= uid < n and act[uid]:
                        src_counts[int(p_src[uid])] += 1
                if src_counts:
                    sids = sorted(src_counts)
                    end = pos + len(sids)
                    tc_arr[pos:end, 0] = tid
                    tc_arr[pos:end, 1] = sids
                    tc_arr[pos:end, 2] = [src_counts[sid] for sid in sids]
                    pos = end
            idf_items = [(save_tid(t), v) for t, v in self.idf_epoch.items()]

            active_dense_spec: dict[str, Any] | None = None
            if active_dense_only:
                dense_uids = np.flatnonzero(act).astype(np.int64, copy=False)
                if (self._X.dtype != np.float32 or self._X.ndim != 2
                        or self._X.shape[0] < n or self._X.shape[1] != self.dim):
                    raise ValueError(
                        "active-only dense packing requires raw_x float32 with at least n_units rows "
                        "and the configured dimension"
                    )
                if (self._Zb.dtype != np.float32 or self._Zb.ndim != 2
                        or self._Zb.shape[0] < n or self._Zb.shape[1] != self.dim):
                    raise ValueError(
                        "active-only dense packing requires z_epoch float32 with at least n_units rows "
                        "and the configured dimension"
                    )
                if dense_uids.shape != (self._n_active,):
                    raise ValueError("active mask count does not match the dense row pack count")
                # Two bounded passes (digest now, write in the column loop): one block of each matrix
                # is ever resident, never a full packed FP32 copy.
                _admit_dense_host_bytes(2 * min(len(dense_uids), _DENSE_BLOCK_ROWS) * self.dim * 4,
                                        "active-only dense packing")
                raw_active = _PackedDenseRows(self._X, dense_uids)
                z_active = _PackedDenseRows(self._Zb, dense_uids)
                raw_sha, z_sha = raw_active.digest(), z_active.digest()
                active_dense_spec = {
                    "schema": _ACTIVE_DENSE_SCHEMA,
                    "rows": int(dense_uids.shape[0]),
                    "dim": int(self.dim),
                    "dtype": "float32",
                    "unit_ids_sha256": _array_sha256(dense_uids),
                    "raw_x_sha256": raw_sha,
                    "z_epoch_sha256": z_sha,
                }
                dense_cols: dict[str, Any] = {
                    "raw_x": raw_active,
                    "z_epoch": z_active,
                    "dense_uid": dense_uids,
                }
            elif self._is_q8:
                dense_cols: dict[str, np.ndarray] = {
                    "raw_x_q8": self._X[:n],
                    "raw_x_inv": self._X_inv[:n],
                    "z_epoch_q8": self._Zb[:n],
                    "z_epoch_inv": self._Zb_inv[:n],
                    # Persisted so a read-only V4 load never decodes (scans) raw_x_q8.
                    # Exact zeros for an empty active set (withdraw-all leaves float64 residue).
                    "live_x_sum": (np.asarray(self._live_x_sum, dtype=np.float64).reshape(self.dim)
                                   if self._n_active else np.zeros(self.dim, dtype=np.float64)),
                }
            else:
                dense_cols = {"raw_x": self._X[:n], "z_epoch": self._Zb[:n]}
            arrays: dict[str, np.ndarray] = {
                "mu_epoch": np.asarray(self.mu_epoch, dtype=np.float32),
                **dense_cols,
                "active": act,
                "p_src": self._p_src[:n],
                "p_ver": self._p_ver[:n],
                "p_b0": self._p_b0[:n],
                "p_b1": self._p_b1[:n],
                "p_lstart": self._p_lstart[:n],
                "p_lend": self._p_lend[:n],
                "p_sha": self._p_sha[:n],
                "p_epoch": self._p_epoch[:n],
                "p_dv": self._p_dv[:n],
                "mv_off": self._mv_off[: n + 1],
                "mv_q": self._mvq[: int(self._mv_off[n])],
                "mv_s": self._mvs[: int(self._mv_off[n])],
                "sig_off": self._sig_off[: n + 1],
                "sig_tid": self._sig_tid[:n_sig],
                "sig_w": self._sig_w[:n_sig],
                "sig_posted": sig_posted,
                "tok_off": self._tok_off[: n + 1],
                "tok_tid": self._tok_tid[: int(self._tok_off[n])],
                "adj_dst": adj_dst,
                "adj_w": adj_w,
                "adj_len": adj_len,
                "term_src_counts": tc_arr,
                "idf_tid": np.array([t for t, _ in idf_items], dtype=np.int32),
                "idf_val": np.array([v for _, v in idf_items], dtype=np.float64),
            }
            # Active-only redacted line fingerprints (never predecessor text, withdrawn sources, or
            # secret paths -- even ones carried in from an older sidecar).
            line_sources = sorted(sid for sid in self._active_line_hashes if not is_withheld_path(sid))
            line_rows = [self._active_line_hashes[sid] for sid in line_sources]
            line_off = np.zeros(len(line_sources) + 1, dtype=np.int64)
            np.cumsum([len(r) for r in line_rows], out=line_off[1:])
            arrays[_LINE_HASH_FILES_REDACTED[0].removesuffix(".npy")] = line_off
            arrays[_LINE_HASH_FILES_REDACTED[1].removesuffix(".npy")] = np.frombuffer(
                b"".join(h for r in line_rows for h in r), dtype=np.uint8,
            ).reshape(-1, _LINE_DIGEST_BYTES)
            reuse_keys = self.__dict__.get("_reuse_keys")
            reuse_meta: dict[str, Any] | None = None
            if (reuse_keys is not None and not self._is_q8
                    and reuse_keys.shape == (self._n_active, _REUSE_KEY_BYTES)):
                arrays["reuse_keys"] = reuse_keys
                reuse_meta = {
                    "schema": _REUSE_SCHEMA_VERSION,
                    "rows": int(self._n_active),
                    "sha256": hashlib.sha256(np.ascontiguousarray(reuse_keys).tobytes()).hexdigest(),
                }

            # Derived (container) generations persist a checksum-bound sidecar covering EVERY derived row
            # (active AND retired) under a format every pre-derived reader refuses.
            derived_format = self._is_derived_generation()
            derived_spec: dict[str, Any] | None = None
            if derived_format:
                payload = self._derived_sidecar_bytes(n)
                arrays["derived_units"] = np.frombuffer(payload, dtype=np.uint8)
                arrays[_UNIT_KIND_COLUMN] = self._unit_kind_column(n)
                derived_spec = {
                    "schema": _DERIVED_SIDECAR_SCHEMA,
                    "rows": sum(1 for u in self._derived if u < n),
                    "sha256": hashlib.sha256(payload).hexdigest(),
                }
            arrays_dir = f"arrays_e{self.epoch_id}_v{self.data_version}_{secrets.token_hex(4)}"
            generation_owner_token = uuid.uuid4().hex
            # A v1-tokenizer lineage keeps writing bit-compatible v2 manifests (no tokenizer key); a
            # v2 or v3 lineage writes v3 with its exact tokenizer, which every pre-v3 reader refuses.
            fmt_fields = _manifest_format_fields(
                self.tokenizer_version, self.dense_storage,
                derived=derived_format, active_dense=active_dense_only,
            )
            meta = {
                **fmt_fields,
                "arrays_dir": arrays_dir,
                **self._params(),
                "epoch_id": self.epoch_id,
                "data_version": self.data_version,
                "epoch_unit_count": self.epoch_unit_count,
                "retired_in_epoch": self._retired_in_epoch,
                "n_units": n,
                "n_active": self._n_active,
                "vocab": vocab,
                "src_names": self._src_names[:n_src],
                "ver_names": self._ver_names[:n_ver],
                "lineage_id": str(self.lineage_id),
                "provenance_schema": int(self.provenance_schema),
                "next_occurrence_id": int(self.next_occurrence_id),
                "source_census": {
                    sid: {
                        **(_scrub_secret_census(e) if is_withheld_path(sid) else e),
                        "changed_line_intervals": [] if is_withheld_path(sid) else [list(iv) for iv in e["changed_line_intervals"]],
                    }
                    for sid, e in sorted(self.source_census.items())
                },
                "retired_occurrences": [[int(o), int(v)] for o, v in self.retired_occurrences],
                _LINE_HASH_KEY_REDACTED: line_sources,  # never the legacy key (see _LINE_HASH_KEY_REDACTED)
                "line_hash_version": _LINE_HASH_VERSION_REDACTED,
            }
            if self._uid_epoch > 0:
                meta["uid_epoch"] = int(self._uid_epoch)
            if self._graph_order_exact:
                meta[_GRAPH_ORDER_KEY] = _GRAPH_ORDER_EXACT
                meta[_GRAPH_ORDER_CFG_KEY] = list(self._graph_config())
            if active_dense_spec is not None:
                meta["active_dense_rows"] = active_dense_spec
            if reuse_meta is not None:
                meta["reuse_keys"] = reuse_meta
            if derived_spec is not None:
                meta["include_containers"] = bool(self.include_containers)
                meta["derived_units"] = derived_spec
            elif self.include_containers:
                meta["include_containers"] = True  # raw generation: the persisted ON policy only
            final = out / "manifest.json"
            # One writer per directory across threads and processes: column write, manifest
            # swap, and pruning all happen under the lock, so no saver can prune another
            # saver's not-yet-published column set.
            with _save_lock(out):
                check_pinned_key("under the writer lock")
                key = expected_disk_key if expected_disk_key is not None else _disk_key(out)
                self._refuse_diverged_destination(key)  # the path may have been redirected since the entry check
                pinned_dir = _dir_identity(out) if expected_disk_key is not None else None
                bases = self.__dict__.setdefault("_disk_bases", {})
                # ONE authoritative manifest read drives both the CAS and predecessor retention,
                # so a transient failure of a separate read can never drop the predecessor.
                read_failed = False
                try:
                    prev_raw = _read_manifest_bytes(final)
                    prev_mtime = final.stat().st_mtime if prev_raw is not None else None
                except OSError:
                    read_failed = True
                    on_disk, prev_mtime, (prev_dir, retained, prev_sup_dir, readable) = None, None, (None, {}, None, False)
                    prev_trash: dict[str, str] = {}
                    prev_generation_owners: dict[str, str] = {}
                else:
                    on_disk = None if prev_raw is None else _manifest_token_from_bytes(prev_raw)
                    prev_dir, retained, prev_sup_dir, readable = _parse_published_arrays(prev_raw)
                    prev_trash = _parse_retained_trash(prev_raw) if readable else {}
                    prev_generation_owners = _parse_generation_owner_tokens(prev_raw) if readable else {}
                # CAS against the manifest token this instance loaded or last saved: a stale
                # instance must never roll back another writer's publication (e.g. restore
                # a withdrawn source). A fresh build (no lineage here) is an explicit rebuild.
                # A caller-pinned base is authoritative: it never depends on re-resolving `out`.
                base = expected_manifest_token if expected_manifest_token is not None else bases.get(key)
                if base is not None:
                    if base == _ABSENT_MANIFEST_TOKEN:
                        if on_disk is not None or read_failed:  # unreadable: absence is unproven
                            raise SnapshotConflict(
                                f"{out} was created concurrently by another writer (on disk {on_disk!r}, "
                                "expected absent manifest); reload before saving"
                            )
                    elif on_disk != base:
                        raise SnapshotConflict(
                            f"{out} was republished by another writer (on disk {on_disk!r}, this "
                            f"snapshot is based on {base!r}); reload before saving"
                        )
                # Superseded column sets stay for `_ARRAYS_GRACE_S` after being superseded, so
                # any reader that pinned them finishes loading (a time-bounded read lease).
                adir = out / arrays_dir
                tmp = out / f"manifest.{os.getpid()}.{uuid.uuid4().hex}.tmp"
                adir.mkdir()
                staged_stat = adir.stat()
                staged_identity = (staged_stat.st_dev, staged_stat.st_ino)
                if not _write_owner_marker(adir, _ARRAYS_OWNER_MARKER, generation_owner_token):
                    with contextlib.suppress(OSError):
                        current_stat = adir.stat()
                        if (not _is_link_or_junction(adir) and staged_stat.st_ino
                                and (current_stat.st_dev, current_stat.st_ino) == staged_identity):
                            adir.rmdir()  # empty-only cleanup of the exact directory this save created
                    raise OSError(f"cannot write generation owner marker in {adir}")
                replaced = False
                try:
                    for name, arr in arrays.items():
                        with open(adir / f"{name}.npy", "wb") as fh:
                            if isinstance(arr, _PackedDenseRows):
                                arr.write_npy(fh)
                            else:
                                np.save(fh, np.ascontiguousarray(arr), allow_pickle=False)
                            fh.flush()
                            os.fsync(fh.fileno())
                    # Timestamped right before the swap, so a slow column write cannot eat the
                    # predecessor's grace window; the directory mtime touched after the swap
                    # (see below) extends it past the hook and replace retries.
                    now = time.time()
                    # Writer ownership = literal generation names a predecessor manifest recorded
                    # (never resolved: a linked entry never hands ownership to its target); a set
                    # matching the minted pattern but never recorded is never pruned. Expired owned
                    # sets stay recorded while still on disk, so a failed rename (a set still mapped
                    # on Windows) is retried by the next save instead of orphaned.
                    new_retained: dict[str, float] = {}
                    expired: dict[str, float] = {}
                    for d, ts in retained.items():
                        cand_d = out / d
                        if (_V3_ARRAYS_DIR_RE.fullmatch(d) is None or not math.isfinite(ts)
                                or _is_link_or_junction(cand_d) or not cand_d.is_dir()):
                            continue
                        eff_ts = _superseded_at(
                            out, d, ts,
                            swap_mtime=(prev_mtime if d == prev_sup_dir else None),
                        )
                        if d in pinned_set or now - eff_ts < grace_s:
                            new_retained[d] = max(new_retained.get(d, eff_ts), eff_ts)
                        else:
                            expired[d] = max(expired.get(d, eff_ts), eff_ts)
                    retained = new_retained
                    prev_key = _norm_arrays_name(prev_dir)
                    if prev_key is not None:
                        retained[prev_key] = now
                        meta["superseded_dir"] = prev_key
                    if max_retained_generations is not None:
                        unpinned = [(ts, d) for d, ts in retained.items() if d not in pinned_set]
                        unpinned.sort(reverse=True)
                        for ts, d in unpinned[max_retained_generations:]:
                            retained.pop(d, None)
                            expired[d] = max(expired.get(d, ts), ts)
                    for d in (arrays_dir, *retained):
                        expired.pop(d, None)
                    meta["retained_arrays"] = {**expired, **retained}
                    generation_owners: dict[str, str] = {arrays_dir: generation_owner_token}
                    prior_trash_sources = {
                        source for trash_name in prev_trash
                        if (source := _trash_source_arrays_name(trash_name)) is not None
                    }
                    for d in sorted(set(retained) | set(expired) | prior_trash_sources):
                        owner_token = prev_generation_owners.get(d)
                        if owner_token is not None:
                            # Keep the bound token even after its source is moved to trash; a later
                            # save needs it to retry a partial delete without trusting the outer marker.
                            generation_owners[d] = owner_token
                    meta["generation_owner_tokens"] = dict(sorted(generation_owners.items()))
                    # Trash names (plus per-move owner tokens) are minted BEFORE the swap and
                    # recorded in the new manifest. Retained generations receive a deferred ticket
                    # while they are still inside the reader grace period; a later collector can then
                    # reclaim them without rewriting the manifest or changing a live reader pin.
                    # Only expired sets enter `pending_trash` and are moved in the immediate post-swap
                    # loop below. A recorded name for already-moved trash is carried forward only while
                    # it still holds this writer's owner marker; unowned occupied names are never touched.
                    live_trash = {
                        t: tok for t, tok in prev_trash.items()
                        if os.path.lexists(out / t) and _trash_has_owner_token(out / t, tok)
                    }
                    trash_tickets: dict[str, tuple[str, str]] = {}
                    if readable:
                        used_trash = set(live_trash)
                        for d in sorted(set(retained) | set(expired)):
                            generation_token = generation_owners.get(d)
                            if not _arrays_has_owner_token(out / d, generation_token):
                                continue  # old or replaced generations have no bound cleanup authority
                            for _attempt in range(16):
                                cand = f".trash_{d}_{uuid.uuid4().hex[:8]}"
                                if cand not in used_trash and not os.path.lexists(out / cand):
                                    used_trash.add(cand)
                                    trash_tickets[d] = (cand, uuid.uuid4().hex)
                                    break
                            # If all names collide, leave `d` recorded and fail closed at collection.
                    pending_trash = {d: ticket for d, ticket in trash_tickets.items() if d in expired}
                    recorded_trash = {**live_trash, **dict(trash_tickets.values())}
                    if recorded_trash:
                        meta["retained_trash"] = dict(sorted(recorded_trash.items()))
                    else:
                        meta.pop("retained_trash", None)
                    raw_meta = json.dumps(meta, separators=(",", ":")).encode("utf-8")
                    with open(tmp, "wb") as fh:
                        fh.write(raw_meta)
                        fh.flush()
                        os.fsync(fh.fileno())
                    new_token = _manifest_token_from_bytes(raw_meta)
                    # Shared commit gate (in-place `build` publishes here without `maintain`): a
                    # container extractor that vanished or drifted after staging aborts BEFORE any
                    # external-reader revocation callback or manifest swap; the staged set is then discarded.
                    self._revalidate_container_extractors()
                    def check_publication(stage: str) -> None:
                        # Destination identity and the manifest CAS hold across the WHOLE commit interval:
                        # checked before `before_replace` fires and again right before the swap.
                        check_pinned_key(stage)
                        if pinned_dir is not None and _dir_identity(out) != pinned_dir:
                            raise SnapshotConflict(f"{out} was replaced by another directory ({stage}); "
                                                   "nothing was published")
                        if base is not None:
                            now_raw = _read_manifest_bytes(final)
                            now = None if now_raw is None else _manifest_token_from_bytes(now_raw)
                            if now != (None if base == _ABSENT_MANIFEST_TOKEN else base):
                                raise SnapshotConflict(f"{out} manifest changed under the writer lock ({stage}; on "
                                                       f"disk {now!r}, expected {base!r}); nothing was published")

                    check_publication("after staging")
                    if before_replace is not None:
                        before_replace(new_token)
                    check_publication("before manifest replace")
                    if _swap_intent is not None:
                        publication, seq = _swap_intent
                        if not publication.bind_destination(seq, (key, pinned_dir), token=new_token):
                            raise SnapshotConflict(f"{out} is not the destination of the unresolved commit; "
                                                   "nothing was published")
                    _replace_with_retry(tmp, final)
                    replaced = True  # the manifest swap IS the commit: adir is now live
                    if active_dense_only:
                        self._active_dense_only_persistence = True
                except BaseException:
                    with contextlib.suppress(OSError):
                        tmp.unlink()
                    # An interrupt may land after os.replace but before `replaced` is set: delete
                    # the staged set ONLY when the manifest POSITIVELY proves it unpublished
                    # (absent, or parsed and pointing elsewhere); an unreadable manifest keeps it.
                    unpublished = False
                    if not replaced:
                        with contextlib.suppress(Exception):
                            published, _, readable_now = _read_published_arrays(final)
                            if readable_now:
                                unpublished = (
                                    published is None
                                    or (out / published).resolve() != adir.resolve()
                                )
                    if unpublished and _arrays_has_owner_token(adir, generation_owner_token):
                        shutil.rmtree(adir, ignore_errors=True)
                    raise
                bases[key] = new_token
                # This snapshot now IS the generation just committed: its exact manifest bytes. A
                # snapshot loaded from directory A keeps A's serving digest when it is saved to a
                # different directory B (a backup/export); only a save to its own loaded directory
                # (or of a never-loaded snapshot) re-stamps it, unless `rebind_serving_dir` makes B
                # the serving directory (a maintain(persist_dir=B) candidate about to go live).
                if rebind_serving_dir:
                    self._loaded_manifest_sha256 = hashlib.sha256(raw_meta).hexdigest()
                    self._serving_digest_dir = pinned_serving_dir
                    if getattr(self, "_loaded_dir", None) is not None:  # a never-loaded atlas stays in-memory
                        self._loaded_dir = self._serving_digest_dir
                elif _owns_serving_digest(self, out):
                    self._loaded_manifest_sha256 = hashlib.sha256(raw_meta).hexdigest()
                    if getattr(self, "_serving_digest_dir", None) is None and getattr(self, "_loaded_dir", None) is None:
                        self._serving_digest_dir = str(out.resolve())
                if prev_key is not None and not _is_link_or_junction(out / prev_key):
                    # Record the predecessor's supersession time AFTER the swap succeeded.
                    with contextlib.suppress(OSError):
                        os.utime(out / prev_key)
                # Superseded column sets (line-fingerprint sidecar included) stay whole for
                # their grace window and are pruned together below, so a reader that pinned
                # them can still finish; withdrawn sources' fingerprints leave with the set.

                # Prune only when the predecessor manifest was readable (otherwise its
                # column set is unknown). Keep ours, the predecessor, and every set within
                # its grace window. A set is renamed aside before deletion, so a set that is
                # still mapped (Windows) is skipped whole instead of half-deleted.
                if readable:
                    for name, (trash_name, token) in pending_trash.items():
                        old, trash = out / name, out / trash_name
                        generation_token = generation_owners.get(name)
                        if (_is_link_or_junction(old) or not old.is_dir()
                                or not _arrays_has_owner_token(old, generation_token)
                                or os.path.lexists(trash)):
                            continue  # an occupied destination is never renamed onto or deleted
                        # mkdir is an atomic no-replace claim on POSIX and Windows alike: any entry
                        # appearing at `trash` after the lexists check fails it, and the set is then
                        # moved INTO the claimed directory, so nothing is ever renamed over another.
                        try:
                            os.mkdir(trash, 0o700)
                        except OSError:
                            continue
                        if not _write_trash_owner(trash, token):
                            with contextlib.suppress(OSError):
                                os.rmdir(trash)
                            continue
                        try:
                            os.rename(old, trash / name)
                        except OSError:
                            with contextlib.suppress(OSError):
                                os.unlink(trash / _TRASH_OWNER_MARKER)
                            with contextlib.suppress(OSError):
                                os.rmdir(trash)
                            continue
                        if not _arrays_has_owner_token(trash / name, generation_token):
                            # The source changed after the pre-move check. Restore it when possible;
                            # either way, withdraw our outer marker so a future retry cannot delete it.
                            if not os.path.lexists(old):
                                with contextlib.suppress(OSError):
                                    os.rename(trash / name, old)
                            with contextlib.suppress(OSError):
                                os.unlink(trash / _TRASH_OWNER_MARKER)
                            with contextlib.suppress(OSError):
                                os.rmdir(trash)
                            continue
                        _remove_owned_trash(
                            trash, token, source_name=name, expected_generation_token=generation_token,
                        )
                    for trash_name, token in live_trash.items():  # retries of moves an earlier writer proved
                        source_name = _trash_source_arrays_name(trash_name)
                        _remove_owned_trash(
                            out / trash_name, token, source_name=source_name,
                            expected_generation_token=(None if source_name is None
                                                       else generation_owners.get(source_name)),
                        )
                # Every saver holds the lock, so any other tmp manifest is a crashed leftover.
                for stale in (*out.glob("manifest.*.tmp"), out / "manifest.json.tmp"):
                    with contextlib.suppress(OSError):
                        stale.unlink()
                legacy = out / "arrays.npz"
                if legacy.exists():
                    try:
                        legacy.unlink()
                    except OSError:
                        pass
            return final

    def collect_expired_generations(
        self, directory: str | Path, *,
        max_retained_generations: int | None = None,
        retention_grace_s: float | None = None,
        pinned_generations: Iterable[str] = (),
    ) -> dict[str, int]:
        """Physically collect manifest-ticketed generations older than the reader grace period
        (or beyond `max_retained_generations` unpinned superseded generations when set).

        This sweep never edits `manifest.json`, so its exact serving/CAS pin remains unchanged.
        It succeeds only when this snapshot's loaded token still names the directory's published
        manifest. Retained generations produced by older writers without deferred trash tickets are
        reported as unreserved and left alone.
        """
        out = Path(directory)
        token = self.__dict__.get("_disk_bases", {}).get(_disk_key(out))
        if token is None:
            raise SnapshotConflict(
                f"this snapshot has no loaded manifest token for {out}; reload before collecting"
            )
        return _collect_expired_array_generations(
            out,
            expected_manifest_token=token,
            max_retained_generations=max_retained_generations,
            retention_grace_s=retention_grace_s,
            pinned_generations=pinned_generations,
        )

    @classmethod
    def load(
        cls,
        directory: str | Path,
        *,
        edge_scorer: EdgeScorerFn | None = None,
        mmap: bool = False,
        load_dense: bool = True,
    ) -> "AtlasSnapshot":
        """Reload a persisted AtlasSnapshot (v2 columns, optionally memory-mapped; v1 fallback).

        With mmap=True the large v2 columns are opened as read-only memory maps and are
        copied into memory on the first maintain(). On Windows a mapped directory cannot
        be deleted while the snapshot is alive.

        With load_dense=False (BM25-only readers) no dense column is ever read: v2/v3 `mu_epoch`,
        `raw_x`, `z_epoch` and sub-span `mv_off`/`mv_q`/`mv_s`, and the v1 `arrays.npz` dense
        members (only `active_mask` and the adjacency CSR are read). `dense_loaded` is False and
        maintain()/save() and dense reads fail closed.

        Older manifests may carry moment settings and a `moment_anchors.npy`: both are ignored. An index
        whose stored vectors were whitened cannot be searched densely any more and is refused.

        A concurrent save() may publish a new manifest and prune the column set this load
        pinned; the resulting FileNotFoundError (or a Windows sharing violation on the
        manifest swap) triggers exactly one clean retry from a fresh manifest read.
        """
        for attempt in (0, 1):
            try:
                return cls._load_once(directory, edge_scorer=edge_scorer, mmap=mmap, load_dense=load_dense)
            except (FileNotFoundError, PermissionError):
                if attempt:
                    raise
                time.sleep(0.05)
        raise AssertionError("unreachable")

    @classmethod
    def _load_once(
        cls,
        directory: str | Path,
        *,
        edge_scorer: EdgeScorerFn | None,
        mmap: bool,
        load_dense: bool = True,
    ) -> "AtlasSnapshot":
        root = Path(directory)
        with ram_guard.timing_stage("manifest_read"):
            raw_meta = (root / "manifest.json").read_bytes()
            meta = json.loads(raw_meta.decode("utf-8"))
        # Fail closed on the format/tokenizer pair BEFORE any column (or arrays.npz) is opened.
        fmt, tv = validate_manifest_format_and_tokenizer(meta)
        if fmt in _MINTED_ARRAYS_FORMATS and (
            not isinstance(meta.get("arrays_dir"), str) or _V3_ARRAYS_DIR_RE.fullmatch(meta["arrays_dir"]) is None
        ):
            raise ValueError(f"{fmt} manifest arrays_dir is not a writer-minted column set")
        # Any explicit line_hash_version is validated here, independent of sidecar presence.
        lh_version = _parse_line_hash_version(meta.get("line_hash_version", 1))
        for lh_key in (_LINE_HASH_KEY_REDACTED, _LINE_HASH_KEY_LEGACY):
            lh_sources = meta.get(lh_key)
            if lh_key in meta and not (isinstance(lh_sources, list) and all(isinstance(s, str) for s in lh_sources)):
                raise ValueError(f"{lh_key} must be a list of source-id strings")
        if _LINE_HASH_KEY_REDACTED in meta:
            if _LINE_HASH_KEY_LEGACY in meta:
                raise ValueError(f"manifest carries both {_LINE_HASH_KEY_REDACTED} and {_LINE_HASH_KEY_LEGACY} "
                                 "(ambiguous line-hash sidecar)")
            if "line_hash_version" in meta and lh_version != _LINE_HASH_VERSION_REDACTED:
                raise ValueError(f"{_LINE_HASH_KEY_REDACTED} requires line_hash_version={_LINE_HASH_VERSION_REDACTED} "
                                 f"(got {lh_version})")
        elif lh_version >= _LINE_HASH_VERSION_REDACTED and _LINE_HASH_KEY_LEGACY not in meta:
            raise ValueError(f"line_hash_version={lh_version} manifest is missing {_LINE_HASH_KEY_REDACTED} "
                             f"(or legacy {_LINE_HASH_KEY_LEGACY})")
        snap = cls(
            dim=meta["dim"],
            encoder_id=meta["encoder_id"],
            max_degree=meta["max_degree"],
            sparse_top_l=meta["sparse_top_l"],
            posting_source_cap=meta["posting_source_cap"],
            posting_df_cap=meta["posting_df_cap"],
            dense_candidates=meta["dense_candidates"],
            lex_candidates=meta["lex_candidates"],
            edge_scorer=edge_scorer,
            # Older manifests predate source-context encoding; keep them bit-compatible.
            include_source_context=bool(meta.get("include_source_context", False)),
            tokenizer_version=tv,
            dense_storage="int8" if fmt in _INT8_FORMATS else "fp32",
            # Legacy manifests omit these: historical defaults (any custom legacy setting is unrecoverable).
            # Present values are validated fail-closed by the constructor.
            **{k: meta.get(k, v) for k, v in _CHUNK_CONFIG_DEFAULTS.items()},
        )
        snap.epoch_id = int(meta["epoch_id"])
        snap.data_version = int(meta["data_version"])
        snap.epoch_unit_count = int(meta["epoch_unit_count"])
        snap._retired_in_epoch = int(meta["retired_in_epoch"])
        # The dense-free flag is passed only when set, so the dense loader keeps its plain signature.
        dense_kw: dict[str, Any] = {} if load_dense else {"load_dense": False}
        with ram_guard.timing_stage("snapshot_columns", sources=len(meta.get("src_names", ())),
                                    units=int(meta.get("n_units", 0))):
            if fmt in (FORMAT_V2, *_MINTED_ARRAYS_FORMATS):
                snap._load_v2(root, meta, mmap=mmap, **dense_kw)
            else:
                snap._load_v1(root, meta, **dense_kw)
        snap._graph_order_exact = (meta.get(_GRAPH_ORDER_KEY) == _GRAPH_ORDER_EXACT
                                   and meta.get(_GRAPH_ORDER_CFG_KEY) == list(snap._graph_config())
                                   and snap.edge_scorer is default_edge_scorer)
        snap._load_provenance(meta)
        with ram_guard.timing_stage("snapshot_derived_validation"):
            snap._load_derived(root / meta["arrays_dir"] if fmt in _DERIVED_FORMATS else None, meta, fmt)
        snap.lineage_id = str(meta.get("lineage_id", ""))
        snap._uid_epoch = int(meta.get("uid_epoch", 0))
        # save()/refresh()/external-reader sync CAS against the exact manifest bytes this load pinned.
        snap.__dict__.setdefault("_disk_bases", {})[_disk_key(root)] = _manifest_token_from_bytes(raw_meta)
        # Bare sha256 hex of the exact manifest bytes this load parsed (generation pinning).
        snap._loaded_manifest_sha256 = hashlib.sha256(raw_meta).hexdigest()
        snap._loaded_dir = str(root.resolve())
        snap._serving_digest_dir = snap._loaded_dir
        return snap

    def _load_provenance(self, meta: Mapping[str, Any]) -> None:
        """Restore the census; pre-V3b manifests migrate to untracked (unknown) entries."""
        if "source_census" in meta:
            self.provenance_schema = int(meta.get("provenance_schema", 1))
            self.source_census = _census_from_json(meta["source_census"])
            self.next_occurrence_id = int(meta.get("next_occurrence_id", 1))
            self.retired_occurrences = [[int(o), int(v)] for o, v in meta.get("retired_occurrences", ())]
        else:
            self.provenance_schema = 0
        self._backfill_untracked_census()

    def _load_v2(
        self, root: Path, meta: dict[str, Any], *, mmap: bool, load_dense: bool = True
    ) -> None:
        adir = root / meta["arrays_dir"]
        fmt = meta.get("format", FORMAT_V1)

        def col(name: str, *, force_mmap: bool = False) -> np.ndarray:
            path = adir / f"{name}.npy"
            if mmap and (force_mmap or path.stat().st_size >= _MMAP_MIN_BYTES):
                return np.load(path, mmap_mode="r", allow_pickle=False)
            return np.load(path, allow_pickle=False)

        n = int(meta["n_units"])
        self._n = n
        self._active_dense_only_persistence = fmt == FORMAT_V6_ACTIVE_DENSE
        if not load_dense:  # dense-free: no centering mean is ever read
            self.mu_epoch = np.zeros(self.dim, dtype=np.float32)
        else:
            self.mu_epoch = np.array(col("mu_epoch"), dtype=np.float32)
            # Every centered row and query depends on mu_e: a wrong-shape or non-finite mean fails closed.
            if self.mu_epoch.shape != (self.dim,) or not np.all(np.isfinite(self.mu_epoch)):
                raise ValueError(f"mu_epoch.npy must be finite of shape ({self.dim},) "
                                 f"(got {self.mu_epoch.shape}; fail-closed)")
        if load_dense and ((adir / "whiten_w0.npy").exists()
                           or meta.get("whiten_alpha") is not None or meta.get("whiten_lambda") is not None):
            raise ValueError("this index stores whitened vectors, which are no longer supported: rebuild the index")
        active = col("active")
        if active.dtype != np.bool_ or tuple(active.shape) != (n,):
            raise ValueError(f"active.npy must be bool of shape ({n},) (got {active.dtype} {tuple(active.shape)})")
        self._active = np.array(active, dtype=np.bool_)
        self._n_active = int(self._active.sum())
        if "n_active" in meta and int(meta["n_active"]) != self._n_active:
            raise ValueError(f"active.npy holds {self._n_active} active units != manifest n_active={meta['n_active']}")
        expected_dense_uids: np.ndarray | None = None
        if fmt == FORMAT_V6_ACTIVE_DENSE:
            expected_dense_uids = np.flatnonzero(self._active).astype(np.int64, copy=False)
            if _array_sha256(expected_dense_uids) != meta["active_dense_rows"]["unit_ids_sha256"]:
                raise ValueError("active.npy IDs do not match the active-only dense manifest digest")
        if load_dense and fmt == FORMAT_V6_ACTIVE_DENSE:
            # Validate the UID header before reading any payload. The full private scatter map is already
            # derived from active.npy, so stream the redundant sidecar in admitted bounded chunks and compare
            # it directly. Never let an untrusted NPY shape control an allocation or the live scatter indices.
            dense_uid_path = adir / "dense_uid.npy"
            spec = meta["active_dense_rows"]
            assert expected_dense_uids is not None
            # Packed rows stream through plain file handles (whatever `mmap` is) in bounded blocks, so the
            # only full-size FP32 matrices are the two admitted [n, dim] destinations.
            with open(dense_uid_path, "rb") as uid_fh, open(adir / "raw_x.npy", "rb") as raw_fh, \
                    open(adir / "z_epoch.npy", "rb") as z_fh:
                _open_npy_int64_vector(uid_fh, "dense_uid.npy", self._n_active)
                _open_npy_rows(raw_fh, "raw_x.npy", self._n_active, self.dim)
                _open_npy_rows(z_fh, "z_epoch.npy", self._n_active, self.dim)
                block = min(self._n_active, _DENSE_BLOCK_ROWS)
                _admit_dense_host_bytes(_active_dense_reload_peak_bytes(n, block, self.dim),
                                        "active-only dense reload")
                uid_buf = np.empty(block, dtype=np.int64)
                uid_blk = uid_buf
                uid_digest = hashlib.sha256()
                for s in range(0, self._n_active, _DENSE_BLOCK_ROWS):
                    e = min(s + _DENSE_BLOCK_ROWS, self._n_active)
                    uid_blk = _read_npy_int64_into(uid_fh, "dense_uid.npy", uid_buf[:e - s])
                    uid_digest.update(memoryview(uid_blk).cast("B"))
                    if not np.array_equal(uid_blk, expected_dense_uids[s:e]):
                        raise ValueError("dense_uid.npy must exactly match active IDs in ascending order")
                _reject_npy_trailing_bytes(uid_fh, "dense_uid.npy")
                if uid_digest.hexdigest() != spec["unit_ids_sha256"]:
                    raise ValueError("active-only dense rows do not match their manifest digests")
                del uid_blk, uid_buf
                X = np.zeros((n, self.dim), dtype=np.float32)
                Zb = np.zeros((n, self.dim), dtype=np.float32)
                raw_buf = np.empty((block, self.dim), dtype=np.float32)  # reused: never a third live block
                z_buf = np.empty((block, self.dim), dtype=np.float32)
                h_raw, h_z = hashlib.sha256(), hashlib.sha256()
                # FP64 live-row sum accumulated in-loop over the same ascending-uid 4096-row chunks that
                # _sum_rows_f64(X, active) would gather: bitwise equal, with no post-load block re-gather.
                live_x_sum_v6 = np.zeros(self.dim, dtype=np.float64)
                raw_blk = z_blk = None
                for s in range(0, self._n_active, _DENSE_BLOCK_ROWS):
                    e = min(s + _DENSE_BLOCK_ROWS, self._n_active)
                    raw_blk = _read_npy_rows_into(raw_fh, "raw_x.npy", raw_buf[:e - s])
                    z_blk = _read_npy_rows_into(z_fh, "z_epoch.npy", z_buf[:e - s])
                    if not np.all(np.isfinite(raw_blk)) or not np.all(np.isfinite(z_blk)):
                        raise ValueError("active-only dense FP32 rows must be finite")
                    h_raw.update(memoryview(raw_blk).cast("B"))
                    h_z.update(memoryview(z_blk).cast("B"))
                    live_x_sum_v6 += np.sum(raw_blk, axis=0, dtype=np.float64)
                    # Scatter only through the private IDs derived from this snapshot's validated active mask.
                    # dense_uid.npy was equality-checked above, but it may be mmap-backed and mutable on disk.
                    # Never let a post-check file mutation redirect writes in the live snapshot arrays.
                    X[expected_dense_uids[s:e]] = raw_blk
                    Zb[expected_dense_uids[s:e]] = z_blk
                del raw_blk, z_blk, raw_buf, z_buf  # release the block buffers before any post-load work
                _reject_npy_trailing_bytes(raw_fh, "raw_x.npy")
                _reject_npy_trailing_bytes(z_fh, "z_epoch.npy")
            if (h_raw.hexdigest() != spec["raw_x_sha256"]
                    or h_z.hexdigest() != spec["z_epoch_sha256"]):
                raise ValueError("active-only dense rows do not match their manifest digests")
            self._X, self._Zb = X, Zb
        elif load_dense and self._is_q8:
            self._load_v4_dense(col, n)
        elif load_dense:
            self._X = col("raw_x")
            self._Zb = col("z_epoch")
        else:
            self.dense_loaded = False
            code_dt = np.int8 if self._is_q8 else np.float32
            for name in ("_X", "_Zb"):
                placeholder = np.zeros((0, self.dim), dtype=code_dt)
                placeholder.setflags(write=False)
                setattr(self, name, placeholder)
            if self._is_q8:  # none of the five V4 dense files is opened
                for name in ("_X_inv", "_Zb_inv"):
                    placeholder = np.zeros(0, dtype=np.float32)
                    placeholder.setflags(write=False)
                    setattr(self, name, placeholder)
        self._p_src = col("p_src")
        self._p_ver = col("p_ver")
        self._p_b0 = col("p_b0")
        self._p_b1 = col("p_b1")
        # Older snapshots predate line spans: default to 0 ("unknown").
        for name in ("p_lstart", "p_lend"):
            setattr(self, f"_{name}", col(name) if (adir / f"{name}.npy").exists()
                    else np.zeros(n, dtype=np.int32))
        self._p_sha = col("p_sha")
        self._p_epoch = col("p_epoch")
        self._p_dv = col("p_dv")
        if load_dense:
            self._mv_off = col("mv_off")
            self._mvq = col("mv_q")
            self._mvs = col("mv_s")
        else:  # empty sub-span store: every unit's multivector slice is [0:0]
            self._mv_off = np.zeros(n + 1, dtype=np.int64)
        self._sig_off = col("sig_off")
        self._sig_tid = col("sig_tid")
        self._sig_w = col("sig_w")
        self._tok_off = col("tok_off")
        self._tok_tid = col("tok_tid")
        self._adj_dst = col("adj_dst")
        self._adj_w = col("adj_w")
        self._adj_len = col("adj_len")
        self._vocab = list(meta["vocab"])
        self._vocab_lookup = {t: i for i, t in enumerate(self._vocab)}
        self._src_names = list(meta["src_names"])
        self._src_lookup = {s: i for i, s in enumerate(self._src_names)}
        self._ver_names = list(meta["ver_names"])
        self._ver_lookup = {s: i for i, s in enumerate(self._ver_names)}
        self.idf_epoch = {
            self._vocab[t]: v
            for t, v in zip(col("idf_tid").tolist(), col("idf_val").tolist())
        }
        # Only the headers are checked here: the payloads are decoded by the lazy properties, if ever.
        counts, posted, n_sig = col("term_src_counts"), col("sig_posted"), int(self._sig_off[n])
        if counts.dtype != np.int64 or counts.ndim != 2 or counts.shape[1] != 3:
            raise ValueError(f"term_src_counts.npy must be int64 of shape (rows, 3) (got {counts.dtype} {counts.shape})")
        if posted.dtype != np.bool_ or posted.shape != (n_sig,):
            raise ValueError(f"sig_posted.npy must be bool of shape ({n_sig},) (got {posted.dtype} {posted.shape})")
        self.__dict__.update(_tsc_store=None, _tsc_col=counts, _postings_store=None, _sig_posted_col=posted, _frozen_n=n)
        if not self._is_q8:  # INT8 indexes store the sum itself
            self.__dict__["_lxs_store"] = live_x_sum_v6 if load_dense and fmt == FORMAT_V6_ACTIVE_DENSE else None

        # Each source's active units ascending, sources in the order of their first unit.
        with ram_guard.timing_stage("source_grouping", sources=len(self._src_names), units=int(self._n_active)):
            uids = np.flatnonzero(self._active)
            by_source = np.argsort(np.asarray(self._p_src)[uids], kind="stable")
            starts = np.flatnonzero(np.diff(np.asarray(self._p_src)[uids[by_source]])) + 1
            for group in sorted((g.tolist() for g in np.split(uids[by_source], starts) if g.size), key=lambda g: g[0]):
                self.source_to_units[self._src_names[int(self._p_src[group[0]])]] = group

        if _LINE_HASH_KEY_REDACTED in meta:  # current layout: always redacted (v2) digests
            lh_key, lh_files, lh_version = _LINE_HASH_KEY_REDACTED, _LINE_HASH_FILES_REDACTED, _LINE_HASH_VERSION_REDACTED
        elif _LINE_HASH_KEY_LEGACY in meta:  # pre-isolation layout: raw (v1) or Commit 3c redacted (v2)
            lh_key, lh_files = _LINE_HASH_KEY_LEGACY, _LINE_HASH_FILES_LEGACY
            lh_version = _parse_line_hash_version(meta.get("line_hash_version", 1))
        else:
            lh_key = None
        if lh_key is not None:
            # Lazy: record the immutable sidecar only; maintain()/save() materialize it.
            self.__dict__["_line_hash_store"] = None
            self._line_hashes_file = adir
            self._line_hashes_sources = tuple(str(sid) for sid in meta[lh_key])
            self.__dict__["_line_hashes_file_version"] = lh_version
            self.__dict__["_line_hashes_file_names"] = lh_files

        self._reuse_keys = self._load_reuse_keys(adir, meta) if load_dense and not self._is_q8 else None

    def _load_reuse_keys(self, adir: Path, meta: Mapping[str, Any]) -> np.ndarray | None:
        """The checksum-bound reuse-key table, or None (reuse disabled) when it is absent or does not
        match the manifest exactly. Never raises: the table only ever saves encoder work."""
        spec = meta.get("reuse_keys")
        if not (isinstance(spec, dict) and spec.get("schema") == _REUSE_SCHEMA_VERSION
                and spec.get("rows") == self._n_active and isinstance(spec.get("sha256"), str)):
            return None
        try:  # optional table: any malformed file (empty, truncated, an archive, a pickle) only disables reuse
            keys = np.load(adir / "reuse_keys.npy", allow_pickle=False)
            if (not isinstance(keys, np.ndarray) or keys.dtype != np.uint8
                    or keys.shape != (self._n_active, _REUSE_KEY_BYTES)):
                return None
            keys = np.array(keys, dtype=np.uint8, order="C")  # `_reuse_hits` scans C-contiguous blocks
            if _array_sha256(keys) != spec["sha256"]:
                return None
        except Exception:
            return None
        keys.setflags(write=False)
        return keys

    def _load_v4_dense(self, col: Callable[..., np.ndarray], n: int) -> None:
        """Open and validate the FORMAT_V4 dense columns (fail closed with ValueError).

        Headers (dtype / shape / C order) of all five files are checked; `raw_x_q8` payload is never
        paged here (its rows are validated lazily on every decode). `raw_x_q8` / `raw_x_inv` and the
        centered `z_epoch_q8` / `z_epoch_inv` pair (the serving matrix) are mmapped whenever `mmap=True`,
        regardless of size; the z pair is validated in 4096-row chunks; `live_x_sum` replaces any
        raw-row scan."""
        d = self.dim

        def check(arr: np.ndarray, name: str, dtype: Any, shape: tuple[int, ...]) -> np.ndarray:
            if arr.dtype != np.dtype(dtype) or tuple(arr.shape) != shape or not arr.flags.c_contiguous:
                raise ValueError(
                    f"{FORMAT_V4} column {name}.npy has dtype={arr.dtype} shape={tuple(arr.shape)} "
                    f"(expected {np.dtype(dtype)} {shape}, C order)"
                )
            return arr

        raw_q = check(col("raw_x_q8", force_mmap=True), "raw_x_q8", np.int8, (n, d))
        raw_inv = check(col("raw_x_inv", force_mmap=True), "raw_x_inv", np.float32, (n,))
        z_q = check(col("z_epoch_q8", force_mmap=True), "z_epoch_q8", np.int8, (n, d))
        z_inv = check(col("z_epoch_inv", force_mmap=True), "z_epoch_inv", np.float32, (n,))
        live = check(col("live_x_sum"), "live_x_sum", np.float64, (d,))
        for a in range(0, n, _DECODE_CHUNK_ROWS):
            iv = np.asarray(raw_inv[a : a + _DECODE_CHUNK_ROWS])
            if not np.all(np.isfinite(iv)) or np.any(iv < 0.0):
                raise ValueError(f"{FORMAT_V4} raw_x_inv must be finite and >= 0")
            validate_unit_int8_chunk(z_q[a : a + _DECODE_CHUNK_ROWS], z_inv[a : a + _DECODE_CHUNK_ROWS])
        if not np.all(np.isfinite(live)):
            raise ValueError(f"{FORMAT_V4} live_x_sum must be finite")
        # Cheap O(d) bounds (every canonical raw row has norm <= 1); the exact row-sum check is
        # deferred to `_ensure_raw_q8_validated` on the first write path.
        if self._n_active == 0 and not np.all(live == 0.0):
            raise ValueError(f"{FORMAT_V4} live_x_sum must be exactly zero with no active units")
        if self._n_active > 0 and not float(np.linalg.norm(live)) <= self._n_active * (1.0 + 1e-4):
            raise ValueError(f"{FORMAT_V4} live_x_sum norm exceeds n_active={self._n_active} (corrupt)")
        self._X, self._X_inv, self._Zb, self._Zb_inv = raw_q, raw_inv, z_q, z_inv
        self._live_x_sum = np.array(live, dtype=np.float64)
        self._raw_q8_validated = False  # raw_x_q8 payload not yet scanned

    def _load_v1(
        self, root: Path, meta: dict[str, Any], *, load_dense: bool = True
    ) -> None:
        """Legacy latent-atlas-v1 (arrays.npz + JSON pointers/signatures) reader. With
        `load_dense=False` only `active_mask` and the adjacency CSR are read from the (lazy) npz."""
        arrs = np.load(root / "arrays.npz")
        self.idf_epoch = {k: float(v) for k, v in meta["idf_epoch"].items()}
        if load_dense:
            self.mu_epoch = arrs["mu_epoch"].astype(np.float32)
            if self.mu_epoch.shape != (self.dim,) or not np.all(np.isfinite(self.mu_epoch)):
                raise ValueError(f"v1 mu_epoch must be finite of shape ({self.dim},) "
                                 f"(got {self.mu_epoch.shape}; fail-closed)")
            raw_x = arrs["raw_x"].astype(np.float32)
            z_ep = arrs["z_epoch"].astype(np.float32)
            mv_offsets = arrs["mv_offsets"]
            mv_q = arrs["mv_q"]
            mv_s = arrs["mv_s"]
        else:
            self.dense_loaded = False
            self.mu_epoch = np.zeros(self.dim, dtype=np.float32)
            for name in ("_X", "_Zb"):
                placeholder = np.zeros((0, self.dim), dtype=np.float32)
                placeholder.setflags(write=False)
                setattr(self, name, placeholder)
            no_x = np.zeros(0, dtype=np.float32)
            no_q, no_s = self._mvq[:0], self._mvs[:0]
        active_mask = arrs["active_mask"]
        adj_offsets = arrs["adj_offsets"]
        adj_dst = arrs["adj_dst"]
        adj_w = arrs["adj_w"].astype(np.float32)

        sigs = meta["sparse_sigs"]
        for i, pd in enumerate(meta["pointers"]):
            sig = {k: float(v) for k, v in sigs[i].items()}
            unit = RawUnit(
                source_id=pd["source_id"],
                source_version=pd["source_version"],
                byte_start=int(pd["byte_start"]),
                byte_end=int(pd["byte_end"]),
                sha256=pd["sha256"],
                text="",
                line_start=int(pd.get("line_start", 0)),
                line_end=int(pd.get("line_end", 0)),
            )
            if load_dense:
                a, b = int(mv_offsets[i]), int(mv_offsets[i + 1])
                x_i, z_i, q_i, s_i = raw_x[i], z_ep[i], mv_q[a:b], mv_s[a:b]
            else:
                x_i, z_i, q_i, s_i = no_x, no_x, no_q, no_s
            uid = self._append_unit(
                unit,
                x=x_i,
                z=z_i,
                mv_q=q_i,
                mv_s=s_i,
                tok_tids=self._token_ids(tuple(sig.keys())),
                sig=sig,
                data_version=int(pd["data_version"]),
            )
            self._p_epoch[uid] = int(pd["epoch_id"])
            if bool(active_mask[i]):
                self.source_to_units[pd["source_id"]].append(uid)
                if load_dense:
                    self._live_x_sum += raw_x[i].astype(np.float64)
                self._post_unit(uid, pd["source_id"], sig)
            else:
                self._active[uid] = False
                self._n_active -= 1

        for i in range(self._n):
            if not bool(active_mask[i]):
                continue
            a, b = int(adj_offsets[i]), int(adj_offsets[i + 1])
            row = {int(adj_dst[k]): float(adj_w[k]) for k in range(a, b)}
            self._set_row(i, row, to_base=True)
        self._reuse_keys = None  # legacy rows carry no reuse keys


class _FrozenSnapshot(AtlasSnapshot):
    """Immutable copy-on-write read view produced by ``AtlasSnapshot.freeze()``.

    Shares append-only columns with the live snapshot; reads are bounded by the
    frozen unit count and name-table lengths. ``maintain()`` raises.
    """

    frozen = True

    def _name_table_lens(self) -> tuple[int, int, int]:
        return self._frozen_vocab_len, self._frozen_src_len, self._frozen_ver_len
