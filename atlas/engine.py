"""Public Latent Atlas engine — ONLY two jobs: orient() and maintain().

Zero raw file reads inside orient(). Zero cloud calls at serve time.
Calling agent harnesses open returned verified pointers directly with their own tools.

Optional Tier 1 (`kv_store` + `kv_reader`): `orient(deep=True)` composes the hop-1 units'
persisted KV checkpoints, emits a one-line latent clue, and runs a second whole-corpus Tier-0
lookup, all inside one pinned Tier-0 read. Tier-1 units are bound to Tier-0 pointers by
`Pointer.binding_sha256`; `maintain()` durably revokes retired bindings before publishing.

`orient(sig_2hop=True)` is the zero-LLM Tier-0 two-hop: the hop-1 units' rare-IDF sparse
signature terms (query terms excluded) form the clue for the same pinned hop-2 lookup.
`refresh(atlas_dir)` lets a reader process adopt a newer on-disk generation.
"""
from __future__ import annotations

from collections import Counter, OrderedDict, defaultdict
from collections.abc import Mapping
import contextlib
import dataclasses
from dataclasses import asdict, dataclass, field, replace
import datetime
import hashlib
import heapq
import json
import math
import re
from pathlib import Path
import sys
from threading import Event, Lock
import time
from types import MappingProxyType
from typing import AbstractSet, Any, Callable, Iterable, Iterator, Sequence
import weakref

import numpy as np

from .transport import Transport, diffuse, select_candidates

from .chunk import (
    TOKENIZER_VERSION_CURRENT,
    TOKENIZER_VERSION_V1,
    TOKENIZER_VERSION_V2,
    TOKENIZER_VERSION_V3,
    _ASSIGN_KEY_V3,
    _STOPWORDS_V2,
    has_secret_prefix_v2,
    is_secret_like,
    is_secret_path_v3,
    redact_text_v3,
    scan_directory_sources,
    scrub_secret_spans,
    tokenize_generic,
    tokenize_path,
)
from .core_read_session import (
    DERIVED_ONLY_KEYS,
    DERIVED_RECEIPT_KEYS,
    DERIVED_RECEIPT_OPTIONAL,
    RAW_RECEIPT_KEYS,
    RAW_RECEIPT_ONLY_KEYS,
    is_hex64,
    receipt_generation,
)
from .custody import Destination, Pin, Publication, same_destination
from .quant import Int8UnitRows, dequantize_unit_int8, int8_cosine_scores, validate_unit_int8_chunk
from .embed import Encoder, HashingEncoder, validate_encoder_for_snapshot
from .kv_reader import (
    BankConflict,
    BankIntegrityError,
    BankRevokedError,
    KvBankStore,
    ModelFingerprintMismatch,
    NativeKvReader,
)
from .extract import parse_locator
from .snapshot import (
    AnyPointer,
    AtlasSnapshot,
    DerivedPointer,
    EdgeScorerFn,
    MaintenanceReport,
    Pointer,
    SnapshotConflict,
    pointer_content_sha256,
    _ABSENT_MANIFEST_TOKEN,
    _dir_identity,
    _disk_key,
    _disk_manifest_token,
    _manifest_token_from_bytes,
    _owns_serving_digest,
    _save_lock,
    dequantize_multivec,
    effective_df_cap,
    is_withheld_path,
    validate_manifest_format_and_tokenizer,
)
from .wave1c import (
    build_delta_impact_query,
    validate_arm4_isolated_record,
    validate_delta_binding,
    validate_source_delta_record,
)

_DEEP_FIELDS = ("latent_clue", "hop2_added", "deep_meta")
_HEX64 = frozenset("0123456789abcdef")
_OPENED_REQUIRED_KEYS = RAW_RECEIPT_KEYS
_GENERATION_BINDING_KEYS = ("snapshot_lineage_id", "loaded_manifest_sha256", "generation_instance_id")


@dataclass(frozen=True, slots=True)
class _OpenedReceipt:
    """RAW harness receipt with optional ordered snapshot chunk hashes for `orient(..., opened=...)`."""

    source_id: str
    byte_start: int
    byte_end: int
    sha256: str
    epoch_id: int
    data_version: int
    chunk_sha256s: tuple[str, ...] | None = None
    snapshot_lineage_id: str | None = None
    loaded_manifest_sha256: str | None = None
    generation_instance_id: str | None = None

    @property
    def kind(self) -> str:
        return "raw"


# A DERIVED receipt (one verified PDF / DOCX unit): the exact derived identity, never raw offsets.
_DERIVED_RECEIPT_KEYS = DERIVED_RECEIPT_KEYS
_DERIVED_RECEIPT_OPTIONAL = DERIVED_RECEIPT_OPTIONAL
_RAW_RECEIPT_ONLY_KEYS = RAW_RECEIPT_ONLY_KEYS
_DERIVED_ONLY_KEYS = DERIVED_ONLY_KEYS


@dataclass(frozen=True, slots=True)
class _DerivedReceipt:
    """DERIVED harness receipt: exactly one verified derived unit (suppresses only that unit).

    `digest_ambiguous` (set by verification, never by the caller) marks a span digest shared by
    several active units of the same source (identical text on two pages): string digest / source
    selectors are then refused; an exact identity or the receipt index still selects it."""

    source_id: str
    file_sha256: str
    extractor_spec_sha256: str
    locator: str
    utf8_start: int
    utf8_end: int
    derived_span_sha256: str
    epoch_id: int
    data_version: int
    unit_id: int | None = None
    digest_ambiguous: bool = False
    snapshot_lineage_id: str | None = None
    loaded_manifest_sha256: str | None = None
    generation_instance_id: str | None = None

    @property
    def kind(self) -> str:
        return "derived"

    def identity(self) -> tuple[Any, ...]:
        return (self.source_id, self.file_sha256, self.extractor_spec_sha256, self.locator,
                self.utf8_start, self.utf8_end, self.derived_span_sha256, self.epoch_id, self.data_version)


_AnyReceipt = _OpenedReceipt | _DerivedReceipt


_is_hex64 = is_hex64


def _parse_derived_fields(fields: Mapping[str, Any], what: str) -> _DerivedReceipt:
    """Strictly validated derived identity (exact key set + optional unit_id / kind="derived")."""
    keys = set(fields.keys())
    if keys & _RAW_RECEIPT_ONLY_KEYS:
        raise ValueError(f"{what} mixes raw and derived pointer fields (fail-closed)")
    missing = sorted(_DERIVED_RECEIPT_KEYS - keys)
    unknown = sorted(keys - _DERIVED_RECEIPT_KEYS - _DERIVED_RECEIPT_OPTIONAL)
    if missing or unknown:
        raise ValueError(f"{what} derived receipt needs exactly {sorted(_DERIVED_RECEIPT_KEYS)} "
                         f"(missing {missing}, unexpected {unknown})")
    if "kind" in keys and fields["kind"] != "derived":
        raise ValueError(f"{what} derived receipt kind must be 'derived'")
    src = fields["source_id"]
    if not isinstance(src, str) or not src.strip():
        raise ValueError(f"{what}.source_id must be a non-empty string")
    for k in ("file_sha256", "extractor_spec_sha256", "derived_span_sha256"):
        if not _is_hex64(fields[k]):
            raise ValueError(f"{what}.{k} must be a 64-char lowercase hex digest")
    try:
        parse_locator(fields["locator"])
    except ValueError as exc:
        raise ValueError(f"{what}.locator: {exc}") from None
    a, b, ep, dv = (fields[k] for k in ("utf8_start", "utf8_end", "epoch_id", "data_version"))
    if not all(_is_strict_int(v) for v in (a, b, ep, dv)) or a < 0 or b <= a or ep < 0 or dv < 0:
        raise ValueError(f"{what} utf8 span / epoch_id / data_version must be strict non-negative ints, start < end")
    uid = fields.get("unit_id")
    if uid is not None and (not _is_strict_int(uid) or uid < 0):
        raise ValueError(f"{what}.unit_id must be a non-negative strict integer")
    has_lineage = "snapshot_lineage_id" in fields
    has_manifest = "loaded_manifest_sha256" in fields
    lineage, manifest_sha = fields.get("snapshot_lineage_id"), fields.get("loaded_manifest_sha256")
    generation = receipt_generation(fields)
    if has_lineage != has_manifest:
        raise ValueError(f"{what} snapshot binding must include both lineage and loaded manifest identity")
    if has_lineage and (not isinstance(lineage, str) or
                        (manifest_sha != "" and not _is_hex64(manifest_sha)) or
                        (not lineage and not manifest_sha and generation is None)):
        raise ValueError(f"{what} has invalid snapshot lineage/manifest identity")
    return _DerivedReceipt(
        source_id=src, file_sha256=fields["file_sha256"], extractor_spec_sha256=fields["extractor_spec_sha256"],
        locator=fields["locator"], utf8_start=int(a), utf8_end=int(b), derived_span_sha256=fields["derived_span_sha256"],
        epoch_id=int(ep), data_version=int(dv), unit_id=None if uid is None else int(uid),
        snapshot_lineage_id=lineage, loaded_manifest_sha256=manifest_sha, generation_instance_id=generation,
    )


def _derived_fields_of(ptr: DerivedPointer) -> dict[str, Any]:
    return {k: getattr(ptr, k) for k in (*_DERIVED_RECEIPT_KEYS, "unit_id")}


def _parse_chunk_hashes(value: Any) -> tuple[str, ...]:
    if (not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray))
            or not value or any(not isinstance(h, str) or not re.fullmatch(r"[0-9a-f]{64}", h) for h in value)):
        raise ValueError("chunk_sha256s requires a non-empty sequence of lowercase SHA-256 digests")
    return tuple(value)


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _parse_opened_receipts(opened: Any) -> tuple[_AnyReceipt, ...]:
    """Fail-closed parser for `opened`: a strict tagged union. RAW receipts need the six raw pointer
    fields (optional `chunk_sha256s` manifest); DERIVED receipts need the exact derived identity
    (`_DERIVED_RECEIPT_KEYS`, optional `unit_id` / `kind="derived"`). A receipt mixing raw and
    derived fields is rejected."""
    if opened is None:
        return ()
    if isinstance(opened, (str, bytes, bytearray, Mapping)):
        raise ValueError("opened must be a sequence of 6-field pointer receipts, not a bare string or mapping")
    try:
        items = list(opened)
    except TypeError as exc:
        raise ValueError("opened must be a sequence of 6-field pointer receipts") from exc
    out: list[_AnyReceipt] = []
    for i, item in enumerate(items):
        if isinstance(item, (str, bytes, bytearray)):
            raise ValueError(
                f"opened[{i}] must be a complete 6-field pointer receipt, not a bare source_id string"
            )
        manifest = None
        snapshot_lineage_id = loaded_manifest_sha256 = generation_instance_id = None
        has_lineage = has_manifest = False
        if isinstance(item, DerivedPointer):
            out.append(_parse_derived_fields(_derived_fields_of(item), f"opened[{i}]"))
            continue
        if isinstance(item, _DerivedReceipt):  # re-validated; verification owns digest_ambiguous
            fields = {k: getattr(item, k) for k in _DERIVED_RECEIPT_KEYS}
            if item.snapshot_lineage_id is not None:
                fields.update(snapshot_lineage_id=item.snapshot_lineage_id,
                              loaded_manifest_sha256=item.loaded_manifest_sha256)
            if item.generation_instance_id is not None:
                fields["generation_instance_id"] = item.generation_instance_id
            out.append(_parse_derived_fields({**fields, "unit_id": item.unit_id}, f"opened[{i}]"))
            continue
        if isinstance(item, Mapping) and (
                set(item.keys()) & _DERIVED_ONLY_KEYS or item.get("kind") == "derived"):
            out.append(_parse_derived_fields(item, f"opened[{i}]"))
            continue
        if isinstance(item, Mapping):
            if "kind" in item and item["kind"] != "raw":
                raise ValueError(f"opened[{i}].kind must be 'raw' or 'derived'")
            if "chunk_sha256s" in item:
                manifest = _parse_chunk_hashes(item["chunk_sha256s"])
            missing = sorted(_OPENED_REQUIRED_KEYS - set(item.keys()))
            if missing:
                raise ValueError(f"opened[{i}] missing required receipt field(s): {missing}")
            source_id = item["source_id"]
            byte_start = item["byte_start"]
            byte_end = item["byte_end"]
            sha256 = item["sha256"]
            epoch_id = item["epoch_id"]
            data_version = item["data_version"]
            snapshot_lineage_id = item.get("snapshot_lineage_id")
            loaded_manifest_sha256 = item.get("loaded_manifest_sha256")
            generation_instance_id = receipt_generation(item)
            has_lineage = "snapshot_lineage_id" in item
            has_manifest = "loaded_manifest_sha256" in item
        elif isinstance(item, tuple):
            if len(item) != 6:
                raise ValueError(
                    f"opened[{i}] tuple must have exactly 6 fields "
                    f"(source_id, byte_start, byte_end, sha256, epoch_id, data_version), got {len(item)}"
                )
            source_id, byte_start, byte_end, sha256, epoch_id, data_version = item
        elif all(hasattr(item, k) for k in _OPENED_REQUIRED_KEYS):
            if getattr(item, "chunk_sha256s", None) is not None:
                manifest = _parse_chunk_hashes(item.chunk_sha256s)
            source_id = getattr(item, "source_id")
            byte_start = getattr(item, "byte_start")
            byte_end = getattr(item, "byte_end")
            sha256 = getattr(item, "sha256")
            epoch_id = getattr(item, "epoch_id")
            data_version = getattr(item, "data_version")
            snapshot_lineage_id = getattr(item, "snapshot_lineage_id", None)
            loaded_manifest_sha256 = getattr(item, "loaded_manifest_sha256", None)
            if getattr(item, "generation_instance_id", None) is not None:
                generation_instance_id = receipt_generation({
                    k: getattr(item, k) for k in _GENERATION_BINDING_KEYS if hasattr(item, k)})
            has_lineage = hasattr(item, "snapshot_lineage_id")
            has_manifest = hasattr(item, "loaded_manifest_sha256")
        else:
            raise ValueError(
                f"opened[{i}] must be a 6-field dict, 6-tuple, or Pointer receipt (got {type(item).__name__})"
            )
        if not isinstance(source_id, str) or not source_id.strip():
            raise ValueError(f"opened[{i}].source_id must be a non-empty string")
        if not (_is_strict_int(byte_start) and _is_strict_int(byte_end)):
            raise ValueError(f"opened[{i}] byte_start/byte_end must be strict integers")
        if byte_start < 0 or byte_end <= byte_start:
            raise ValueError(f"opened[{i}] invalid byte span [{byte_start}, {byte_end})")
        if not isinstance(sha256, str) or len(sha256) != 64 or any(c not in _HEX64 for c in sha256):
            raise ValueError(f"opened[{i}].sha256 must be a 64-char lowercase hex digest")
        if not (_is_strict_int(epoch_id) and _is_strict_int(data_version)) or epoch_id < 0 or data_version < 0:
            raise ValueError(f"opened[{i}] epoch_id/data_version must be non-negative integers")
        if has_lineage != has_manifest:
            raise ValueError(f"opened[{i}] snapshot binding must include both lineage and loaded manifest identity")
        if has_lineage and (
                not isinstance(snapshot_lineage_id, str)
                or (loaded_manifest_sha256 != "" and not _is_hex64(loaded_manifest_sha256))
                or (not snapshot_lineage_id and not loaded_manifest_sha256 and generation_instance_id is None)):
            raise ValueError(f"opened[{i}] has invalid snapshot lineage/manifest identity")
        out.append(_OpenedReceipt(
            source_id=source_id,
            byte_start=int(byte_start),
            byte_end=int(byte_end),
            sha256=sha256,
            epoch_id=int(epoch_id),
            data_version=int(data_version), chunk_sha256s=manifest,
            snapshot_lineage_id=snapshot_lineage_id, loaded_manifest_sha256=loaded_manifest_sha256,
            generation_instance_id=generation_instance_id,
        ))
    return tuple(out)


_FOLLOW_MAPPING_ALLOWED_KEYS = frozenset({
    "source_id", "byte_start", "byte_end", "sha256", "epoch_id", "data_version",
    "unit_id", "source_version", "line_start", "line_end", "chunk_sha256s",
    "snapshot_lineage_id", "loaded_manifest_sha256", "generation_instance_id",
})


def _safe_error_source_label(source_id: str, tokenizer_version: int) -> str:
    """Never interpolate custody-unsafe source paths into exception messages."""
    if is_secret_path_v3(source_id) or _is_public_secret_path(source_id, tokenizer_version):
        return "<redacted-unsafe-source>"
    return repr(source_id)


def _match_derived_follow(follow_id: Any, receipt: _DerivedReceipt, uid: int) -> bool:
    """Selector semantics for a DERIVED receipt. A digest / source string selects it only when its
    span digest is unique within its source (`digest_ambiguous` raises: identical text on several
    pages); an exact derived identity (mapping or DerivedPointer) always does. Raw-only selectors
    (byte tuples, raw mappings, raw Pointers) never select a derived receipt."""
    if isinstance(follow_id, str):
        if not follow_id.strip():
            raise ValueError("follow_id string must be non-empty")
        if follow_id not in (receipt.derived_span_sha256, receipt.source_id):
            return False
        if receipt.digest_ambiguous:
            raise ValueError(
                "ambiguous follow_id: identical derived text appears on several pages/paragraphs of this "
                "source; follow by exact derived identity or receipt index"
            )
        return True
    if isinstance(follow_id, DerivedPointer):
        other = _parse_derived_fields(_derived_fields_of(follow_id), "follow_id")
    elif isinstance(follow_id, Mapping) and (set(follow_id.keys()) & _DERIVED_ONLY_KEYS or follow_id.get("kind") == "derived"):
        other = _parse_derived_fields(follow_id, "follow_id")
    else:
        return False
    binding_matches = other.snapshot_lineage_id is None or (
        other.snapshot_lineage_id == receipt.snapshot_lineage_id
        and other.loaded_manifest_sha256 == receipt.loaded_manifest_sha256
        and other.generation_instance_id == receipt.generation_instance_id
    )
    return (other.identity() == receipt.identity()
            and (other.unit_id is None or other.unit_id == uid)
            and binding_matches)


def _match_follow_id(
    follow_id: Any,
    receipt: _AnyReceipt,
    matched_ptrs: tuple[AnyPointer, ...],
    is_whole_source: bool,
) -> bool:
    if isinstance(receipt, _DerivedReceipt):
        return _match_derived_follow(follow_id, receipt, matched_ptrs[0].unit_id)
    if isinstance(follow_id, DerivedPointer) or (
            isinstance(follow_id, Mapping) and (set(follow_id.keys()) & _DERIVED_ONLY_KEYS or follow_id.get("kind") == "derived")):
        _parse_derived_fields(_derived_fields_of(follow_id) if isinstance(follow_id, DerivedPointer) else follow_id,
                              "follow_id")
        return False  # a derived selector never selects a raw receipt

    def _check_extra_ptr_fields(
        *,
        has_uid: bool, uid_val: Any = None,
        has_sv: bool, sv_val: Any = None,
        has_ls: bool, ls_val: Any = None,
        has_le: bool, le_val: Any = None,
    ) -> bool:
        ok = True
        if has_uid:
            if uid_val is None:
                if not is_whole_source:
                    ok = False
            else:
                if not _is_strict_int(uid_val) or uid_val < 0:
                    raise ValueError("follow_id unit_id must be a non-negative strict integer")
                if is_whole_source or len(matched_ptrs) != 1 or matched_ptrs[0].unit_id != int(uid_val):
                    ok = False
        if has_sv:
            if sv_val is None:
                if not is_whole_source:
                    ok = False
            else:
                if not isinstance(sv_val, str) or not sv_val.strip():
                    raise ValueError("follow_id source_version must be a non-empty string")
                if not matched_ptrs or matched_ptrs[0].source_version != sv_val:
                    ok = False
        if has_ls:
            if ls_val is None:
                if not is_whole_source:
                    ok = False
            else:
                if not _is_strict_int(ls_val) or ls_val < 0:
                    raise ValueError("follow_id line_start must be a non-negative strict integer")
                if is_whole_source or len(matched_ptrs) != 1 or int(matched_ptrs[0].line_start) != int(ls_val):
                    ok = False
        if has_le:
            if le_val is None:
                if not is_whole_source:
                    ok = False
            else:
                if not _is_strict_int(le_val) or le_val < 0:
                    raise ValueError("follow_id line_end must be a non-negative strict integer")
                if is_whole_source or len(matched_ptrs) != 1 or int(matched_ptrs[0].line_end) != int(le_val):
                    ok = False
        return ok

    if isinstance(follow_id, str):
        if not follow_id.strip():
            raise ValueError("follow_id string must be non-empty")
        return follow_id in (receipt.sha256, receipt.source_id)
    if isinstance(follow_id, tuple):
        if len(follow_id) == 3:
            src, bs, be = follow_id
            if (
                not isinstance(src, str) or not src.strip()
                or not (_is_strict_int(bs) and _is_strict_int(be))
                or bs < 0 or be <= bs
            ):
                raise ValueError("follow_id 3-tuple must be (source_id: str, byte_start: int, byte_end: int)")
            return (receipt.source_id, receipt.byte_start, receipt.byte_end) == (src, int(bs), int(be))
        if len(follow_id) == 6:
            src, bs, be, sha, ep, dv = follow_id
            if (
                not isinstance(src, str) or not src.strip()
                or not (_is_strict_int(bs) and _is_strict_int(be)) or bs < 0 or be <= bs
                or not isinstance(sha, str) or len(sha) != 64 or any(c not in _HEX64 for c in sha)
                or not (_is_strict_int(ep) and _is_strict_int(dv)) or ep < 0 or dv < 0
            ):
                raise ValueError(
                    "follow_id 6-tuple must be (source_id, byte_start, byte_end, sha256, epoch_id, data_version)"
                )
            return (
                receipt.source_id, receipt.byte_start, receipt.byte_end,
                receipt.sha256, receipt.epoch_id, receipt.data_version,
            ) == (src, int(bs), int(be), sha, int(ep), int(dv))
        raise ValueError(f"follow_id tuple must have length 3 or 6 (got {len(follow_id)})")
    if isinstance(follow_id, Mapping):
        keys = set(follow_id.keys())
        unknown = sorted(keys - _FOLLOW_MAPPING_ALLOWED_KEYS)
        if unknown:
            raise ValueError(f"follow_id mapping contains unexpected key(s): {unknown}")
        has_span = {"source_id", "byte_start", "byte_end"} <= keys
        has_sha = "sha256" in keys
        if not (has_span or has_sha):
            raise ValueError("follow_id mapping must contain sha256 or (source_id, byte_start, byte_end)")
        if any(k in keys for k in ("source_id", "byte_start", "byte_end")) and not has_span:
            raise ValueError("follow_id mapping must supply all of (source_id, byte_start, byte_end) together")
        has_lineage = "snapshot_lineage_id" in keys
        has_manifest = "loaded_manifest_sha256" in keys
        if has_lineage != has_manifest:
            raise ValueError("follow_id snapshot binding must include both lineage and loaded manifest identity")
        generation = receipt_generation(follow_id)
        if has_lineage:
            lineage, manifest_sha = follow_id["snapshot_lineage_id"], follow_id["loaded_manifest_sha256"]
            if (not isinstance(lineage, str)
                    or (manifest_sha != "" and not _is_hex64(manifest_sha))
                    or (not lineage and not manifest_sha and generation is None)):
                raise ValueError("follow_id has invalid snapshot lineage/manifest identity")
            if (receipt.snapshot_lineage_id != lineage
                    or receipt.loaded_manifest_sha256 != manifest_sha
                    or receipt.generation_instance_id != generation):
                return False
        matched = (
            "chunk_sha256s" not in keys
            or _parse_chunk_hashes(follow_id["chunk_sha256s"]) == receipt.chunk_sha256s
        )
        if has_span:
            src, bs, be = follow_id["source_id"], follow_id["byte_start"], follow_id["byte_end"]
            if (
                not isinstance(src, str) or not src.strip()
                or not (_is_strict_int(bs) and _is_strict_int(be)) or bs < 0 or be <= bs
            ):
                raise ValueError("follow_id mapping requires valid source_id, byte_start, byte_end")
            if (receipt.source_id, receipt.byte_start, receipt.byte_end) != (src, int(bs), int(be)):
                matched = False
        if has_sha:
            sha = follow_id["sha256"]
            if not isinstance(sha, str) or len(sha) != 64 or any(c not in _HEX64 for c in sha):
                raise ValueError("follow_id mapping sha256 must be a 64-char lowercase hex digest")
            if receipt.sha256 != sha:
                matched = False
        if "epoch_id" in keys:
            ep = follow_id["epoch_id"]
            if not _is_strict_int(ep) or ep < 0:
                raise ValueError("follow_id mapping epoch_id must be a non-negative integer")
            if receipt.epoch_id != int(ep):
                matched = False
        if "data_version" in keys:
            dv = follow_id["data_version"]
            if not _is_strict_int(dv) or dv < 0:
                raise ValueError("follow_id mapping data_version must be a non-negative integer")
            if receipt.data_version != int(dv):
                matched = False
        if not _check_extra_ptr_fields(
            has_uid="unit_id" in keys, uid_val=follow_id.get("unit_id"),
            has_sv="source_version" in keys, sv_val=follow_id.get("source_version"),
            has_ls="line_start" in keys, ls_val=follow_id.get("line_start"),
            has_le="line_end" in keys, le_val=follow_id.get("line_end"),
        ):
            matched = False
        return matched
    if isinstance(follow_id, Pointer):
        src = getattr(follow_id, "source_id")
        bs = getattr(follow_id, "byte_start")
        be = getattr(follow_id, "byte_end")
        sha = getattr(follow_id, "sha256")
        if (
            not isinstance(src, str) or not src.strip()
            or not (_is_strict_int(bs) and _is_strict_int(be)) or bs < 0 or be <= bs
            or not isinstance(sha, str) or len(sha) != 64 or any(c not in _HEX64 for c in sha)
        ):
            raise ValueError("follow_id object has invalid pointer receipt fields")
        matched = (
            receipt.source_id == src
            and receipt.byte_start == int(bs)
            and receipt.byte_end == int(be)
            and receipt.sha256 == sha
        )
        if hasattr(follow_id, "epoch_id"):
            ep = getattr(follow_id, "epoch_id")
            if not _is_strict_int(ep) or ep < 0:
                raise ValueError("follow_id object epoch_id must be a non-negative integer")
            if receipt.epoch_id != int(ep):
                matched = False
        if hasattr(follow_id, "data_version"):
            dv = getattr(follow_id, "data_version")
            if not _is_strict_int(dv) or dv < 0:
                raise ValueError("follow_id object data_version must be a non-negative integer")
            if receipt.data_version != int(dv):
                matched = False
        if not _check_extra_ptr_fields(
            has_uid=hasattr(follow_id, "unit_id"), uid_val=getattr(follow_id, "unit_id", None),
            has_sv=hasattr(follow_id, "source_version"), sv_val=getattr(follow_id, "source_version", None),
            has_ls=hasattr(follow_id, "line_start"), ls_val=getattr(follow_id, "line_start", None),
            has_le=hasattr(follow_id, "line_end"), le_val=getattr(follow_id, "line_end", None),
        ):
            matched = False
        return matched
    raise ValueError(f"unsupported follow_id type: {type(follow_id).__name__}")


def _verify_manifest(state: _EnginePinState, r: _OpenedReceipt, positions: np.ndarray) -> list[Pointer]:
    """Check a trusted snapshot partition for consistency. Only the host can attest raw reads."""
    hashes = _parse_chunk_hashes(r.chunk_sha256s)
    if len(hashes) == 1 and r.sha256 != hashes[0]:
        raise ValueError("opened manifest exact-span digest mismatch")
    if len(hashes) == 1:
        # A receipt for one exact pointer remains valid when neighboring source
        # chunks overlap its byte range. Multi-pointer batches still require a
        # contiguous, non-overlapping partition below.
        exact = []
        for pos in positions:
            ptr = state.pointers[int(state.active_ids[pos])]
            if (bool(state._pos_safe_mask[pos]) and ptr.source_id == r.source_id
                    and ptr.byte_start == r.byte_start and ptr.byte_end == r.byte_end
                    and ptr.sha256 == hashes[0]):
                exact.append(ptr)
        if exact:
            return exact
    chunks = []
    for pos in positions:
        ptr = state.pointers[int(state.active_ids[pos])]
        if ptr.byte_start < r.byte_end and ptr.byte_end > r.byte_start:
            if ptr.source_id != r.source_id or not state._pos_safe_mask[pos]:
                raise ValueError("opened manifest intersects an invalid or withheld chunk")
            chunks.append(ptr)
    chunks.sort(key=lambda c: (c.byte_start, c.byte_end, c.unit_id))
    if len(chunks) != len(hashes):
        raise ValueError("opened manifest chunk count mismatch")
    cursor = r.byte_start
    for chunk, digest in zip(chunks, hashes):
        if (chunk.byte_start != cursor or chunk.byte_end <= cursor or chunk.byte_end > r.byte_end
                or chunk.source_version != chunks[0].source_version or chunk.sha256 != digest):
            raise ValueError("opened manifest partition mismatch")
        cursor = chunk.byte_end
    expected = hashes[0] if len(hashes) == 1 else hashlib.sha256(
        b"\0".join(h.encode("ascii") for h in hashes)
    ).hexdigest()
    if cursor != r.byte_end or r.sha256 != expected:
        raise ValueError("opened manifest extent or digest mismatch")
    return chunks


def _top_k_deterministic(pos_arr: np.ndarray, scores_arr: np.ndarray, active_ids: np.ndarray,
                         k: int) -> np.ndarray:
    """Select by descending score, resolving even partition-boundary ties by unit ID."""
    if k <= 0 or not pos_arr.size:
        return pos_arr[:0]
    if k < len(pos_arr):
        scores = scores_arr[pos_arr]
        cutoff = scores[np.argpartition(scores, -k)[-k]]
        above = pos_arr[scores > cutoff]
        tied = pos_arr[scores == cutoff]
        need = k - len(above)
        ties = tied[np.argpartition(active_ids[tied], need - 1)[:need]]
        pos_arr = np.concatenate((above, ties))
    return pos_arr[np.lexsort((active_ids[pos_arr], -scores_arr[pos_arr]))]


def _seed_relevance(bm25: _BinaryBM25, lex: np.ndarray, dense: np.ndarray | None,
                    i: int = 0, count: int = 1) -> np.ndarray:
    weight = 1.0 if count == 1 else (0.5 if i == 0 else 0.5 / (count - 1))
    scores = 2.0 * np.asarray(lex, dtype=np.float64) / max(math.log(float(bm25.n) + 1.0), 1.0)
    if dense is not None:
        scores += np.maximum(0.0, np.asarray(dense, dtype=np.float64))
    return weight * scores


def _safe_follow_units(state: _EnginePinState, uids: Sequence[int]) -> set[int]:
    return {int(u) for u in uids if u in state.active_set and state._pos_safe_mask[state.id_to_pos[int(u)]]}


_VerifiedReceipt = tuple[_AnyReceipt, tuple[int, ...], tuple[AnyPointer, ...], bool]


def _verify_opened_and_follow(
    state: _EnginePinState,
    receipts: tuple[_OpenedReceipt, ...],
    follow_id: Any,
) -> tuple[np.ndarray, set[int], tuple[int, ...]]:
    """Verify every `opened` receipt against the pinned snapshot (fail-closed), build the
    span-level suppression mask, and uniquely resolve `follow_id` when supplied."""
    suppressed_mask, suppressed_uids, verified = _verify_opened(state, receipts)
    index = _resolve_follow_index(verified, follow_id)
    return suppressed_mask, suppressed_uids, (() if index is None else verified[index][1])


def follow_receipt_index(state: _EnginePinState, opened: Any, follow_id: Any) -> int | None:
    """Index of the ONE verified receipt in `opened` that `follow_id` selects (None for None).

    Same verification, selector semantics and ambiguity rejection as `orient(opened=...,
    follow_id=...)`, so a caller holding a long receipt history can resolve a selector against ALL
    of it before forwarding a bounded window (with the matched receipt's index rebased)."""
    receipts = _parse_opened_receipts(opened)
    return _resolve_follow_index(_verify_opened(state, receipts)[2], follow_id)


def _resolve_follow_index(verified: Sequence[_VerifiedReceipt], follow_id: Any) -> int | None:
    if not verified:
        if follow_id is not None:
            raise ValueError("follow_id requires at least one verified receipt in opened")
        return None
    if isinstance(follow_id, bool):
        raise ValueError("follow_id cannot be boolean")
    if isinstance(follow_id, int):
        if not 0 <= follow_id < len(verified):
            raise ValueError("follow_id index outside opened")
        return follow_id
    if follow_id is None:
        return None
    matches = [i for i, (r, uids, ptrs, whole) in enumerate(verified) if _match_follow_id(follow_id, r, ptrs, whole)]
    if len(matches) == 0:
        raise ValueError("follow_id does not match any verified receipt in opened")
    if len(matches) > 1:
        raise ValueError("ambiguous follow_id: matches multiple verified receipts in opened")
    return matches[0]


def _verify_derived_receipt(
    state: _EnginePinState, i: int, r: _DerivedReceipt, pos_slice: np.ndarray, tv: int,
) -> _VerifiedReceipt:
    """Exactly one active, custody-safe derived unit with this exact identity (no whole-source
    fallback, no manifest): the receipt suppresses ONLY that unit, never a page interval."""
    obs = state.source_obs.get(r.source_id) or {}
    label = _safe_error_source_label(r.source_id, tv)
    if (obs.get("kind") != "derived" or obs.get("content_sha256") != r.file_sha256
            or obs.get("extractor_spec_sha256") != r.extractor_spec_sha256):
        raise ValueError(f"opened[{i}] derived receipt does not match the pinned container identity of {label}")
    match: list[tuple[int, DerivedPointer]] = []
    same_digest = 0
    for p_val in pos_slice:
        p_idx = int(p_val)
        uid = int(state.active_ids[p_idx])
        ptr = state.pointers[uid]
        if not isinstance(ptr, DerivedPointer):
            raise ValueError(f"opened[{i}] container source {label} has a non-derived unit (fail-closed)")
        if ptr.derived_span_sha256 == r.derived_span_sha256:
            same_digest += 1
        if (bool(state._pos_safe_mask[p_idx]) and ptr.locator == r.locator and ptr.utf8_start == r.utf8_start
                and ptr.utf8_end == r.utf8_end and ptr.derived_span_sha256 == r.derived_span_sha256
                and ptr.file_sha256 == r.file_sha256 and ptr.extractor_spec_sha256 == r.extractor_spec_sha256):
            match.append((p_idx, ptr))
    if len(match) != 1 or (r.unit_id is not None and r.unit_id != match[0][1].unit_id):
        raise ValueError(f"opened[{i}] derived identity does not match exactly one active pinned unit of {label} "
                         f"[{r.locator} {r.utf8_start}:{r.utf8_end}]")
    verified_r = dataclasses.replace(r, digest_ambiguous=same_digest > 1)
    return verified_r, (match[0][1].unit_id,), (match[0][1],), False


def _verify_opened(
    state: _EnginePinState, receipts: tuple[_AnyReceipt, ...],
) -> tuple[np.ndarray, set[int], list[_VerifiedReceipt]]:
    """Verify every `opened` receipt against the pinned snapshot (fail-closed) and build the
    span-level suppression mask."""
    _ensure_cartography(state)
    suppressed_mask = np.zeros(state.n_active, dtype=bool)
    suppressed_uids: set[int] = set()
    if not receipts:
        return suppressed_mask, suppressed_uids, []

    tv = int(state.tokenizer_version)
    src_to_idx = {name: i for i, name in enumerate(state._src_names)}
    verified: list[_VerifiedReceipt] = []
    for i, r in enumerate(receipts):
        if r.epoch_id != int(state.epoch_id) or r.data_version != int(state.data_version):
            raise ValueError(
                f"opened[{i}] stale snapshot binding: receipt has (epoch={r.epoch_id}, "
                f"data_version={r.data_version}), pinned snapshot has "
                f"(epoch={state.epoch_id}, data_version={state.data_version})"
            )
        if r.snapshot_lineage_id is not None and (
                r.snapshot_lineage_id != state.snapshot_lineage_id
                or r.loaded_manifest_sha256 != state.loaded_manifest_sha256
                or (r.generation_instance_id or "") != state.receipt_generation_id):
            raise ValueError(f"opened[{i}] snapshot lineage/manifest identity does not match the pinned snapshot")
        si = src_to_idx.get(r.source_id)
        if si is None:
            label = _safe_error_source_label(r.source_id, tv)
            raise ValueError(f"opened[{i}] references missing or withdrawn source: {label}")
        if not bool(state._src_safe_mask[si]):
            raise ValueError(f"opened[{i}] references a custody-unsafe source (fail-closed)")
        pos_slice = state._src_pos_idx[int(state._src_pos_off[si]): int(state._src_pos_off[si + 1])]
        if isinstance(r, _DerivedReceipt):
            v = _verify_derived_receipt(state, i, r, pos_slice, tv)
            p_idx = int(state.id_to_pos[v[1][0]])
            suppressed_mask[p_idx] = True  # the exact verified unit ONLY (never a cross-page interval)
            suppressed_uids.add(v[1][0])
            verified.append(v)
            continue
        if (state.source_obs.get(r.source_id) or {}).get("kind") == "derived":
            label = _safe_error_source_label(r.source_id, tv)
            raise ValueError(
                f"opened[{i}] is a raw byte receipt for container source {label}: containers are addressed "
                "only by derived receipts (fail-closed)"
            )
        if r.chunk_sha256s is not None:
            chunks = _verify_manifest(state, r, pos_slice)
            uids = tuple(c.unit_id for c in chunks)
            suppressed_mask[state.id_to_pos[list(uids)]] = True
            suppressed_uids.update(uids)
            verified.append((r, uids, tuple(chunks), False))
            continue
        matched_uids: list[int] = []
        matched_ptrs: list[Pointer] = []
        is_whole_source = False
        for p_val in pos_slice:
            p_idx = int(p_val)
            if not bool(state._pos_safe_mask[p_idx]):
                continue
            uid = int(state.active_ids[p_idx])
            ptr = state.pointers[uid]
            if ptr.byte_start == r.byte_start and ptr.byte_end == r.byte_end and ptr.sha256 == r.sha256:
                matched_uids.append(uid)
                matched_ptrs.append(ptr)
        if not matched_uids:
            obs = state.source_obs.get(r.source_id)
            if (
                obs is not None
                and r.byte_start == 0
                and int(obs.get("byte_len", 0)) == r.byte_end
                and r.byte_end > 0
                and obs.get("content_sha256") == r.sha256
            ):
                is_whole_source = True
                for p_val in pos_slice:
                    p_idx = int(p_val)
                    if bool(state._pos_safe_mask[p_idx]):
                        uid = int(state.active_ids[p_idx])
                        matched_uids.append(uid)
                        matched_ptrs.append(state.pointers[uid])
        if not matched_uids:
            label = _safe_error_source_label(r.source_id, tv)
            raise ValueError(
                f"opened[{i}] byte_range/sha256 does not match any active pinned span of {label} "
                f"[{r.byte_start}:{r.byte_end}]"
            )
        for p_val in pos_slice:
            p_idx = int(p_val)
            uid = int(state.active_ids[p_idx])
            ptr = state.pointers[uid]
            if r.byte_start <= ptr.byte_start and ptr.byte_end <= r.byte_end:
                suppressed_mask[p_idx] = True
                suppressed_uids.add(uid)
        verified.append((r, tuple(matched_uids), tuple(matched_ptrs), is_whole_source))
    return suppressed_mask, suppressed_uids, verified
_MAX_CLUE_CHARS = 256

# Coverage honesty: every orient() result ends with this clause (also empty / aborted results).
ABSENCE_CLAUSE = (
    "NOT exhaustive: absence from this list never implies absence from the corpus; "
    "check unlisted sibling/newer files or verify absence with Grep/Glob."
)
_LOW_CONFIDENCE_BELOW = 0.25
_WARNING_TEXT = {
    "UNCOVERED_FACET": "UNCOVERED_FACET: the best match of at least one requested facet was not returned; "
                       "search that facet directly.",
    "LOW_CONFIDENCE": "LOW_CONFIDENCE: weak corpus match; broaden search or rephrase query.",
    "PARTIAL_FRONTIER": "PARTIAL_FRONTIER: budget/pruning cap hit (dropped_mass={dropped:.2f}).",
}
_CENSUS_POOL = 50  # top-ranked candidates (pre-truncation) counted per path prefix
_CENSUS_DEPTH = 3  # directory segments per path prefix
_MAX_UNLISTED = 6
_MAX_SIBLINGS = 3
_NEAR_DUP_COS = 0.93


@dataclass(frozen=True)
class FunnelTelemetry:
    n_active_units: int
    n_seeds: int
    frontier_size: int
    edges_examined: int
    dropped_mass_total: float
    selected_total: int
    selected_direct_seeds: int
    selected_diffused_bridges: int
    route_ms: float
    # Set only by orient(deep=True); omitted from to_dict() otherwise.
    latent_clue: str | None = None
    hop2_added: int | None = None
    deep_meta: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        for key in _DEEP_FIELDS:
            if out[key] is None:
                del out[key]
        return out


@dataclass(frozen=True)
class OrientationResult:
    """Output of atlas.orient() — planner-facing orientation + dumb verified pointers."""

    query: str
    orientation_text: str
    pointers: tuple[Pointer, ...]
    pointer_roles: tuple[str, ...]  # "direct" | "bridge"
    pointer_scores: tuple[float, ...]
    sufficiency_score: float
    partial: bool
    epoch_id: int
    data_version: int
    funnel: FunnelTelemetry
    # Set only by the opt-in evidence-set selector; omitted from to_dict() when empty.
    pointer_terms: tuple[tuple[str, ...], ...] = ()
    pointer_dup_counts: tuple[int, ...] = ()
    # Coverage-honest structural cartography (pinned snapshot only); omitted from to_dict() when empty.
    path_census: tuple[tuple[str, int], ...] = ()  # (path prefix, distinct sources in the top-50 pool)
    sibling_sources: tuple[tuple[str, ...], ...] = ()  # per pointer: exact-sha / near-dup sibling sources
    unlisted_siblings: tuple[str, ...] = ()  # active sources under matched prefixes, not in pointers
    warnings: tuple[str, ...] = ()  # UNCOVERED_FACET | LOW_CONFIDENCE | PARTIAL_FRONTIER
    candidate_tail: tuple[str, ...] = ()  # opt-in ranked sources beyond the final pointer budget
    uncovered_terms: tuple[dict[str, Any], ...] = ()  # high-IDF query terms absent from returned pointers
    zero_hit_terms: tuple[str, ...] = ()  # non-secret query terms with 0 hits across the entire snapshot
    pointer_matched_terms: tuple[tuple[str, ...], ...] = ()  # per pointer: query terms matched in body or path
    pointer_other_spans: tuple[tuple[tuple[int, int], ...], ...] = ()  # per pointer: extra high-scoring line spans in same source
    active_source_count: int | None = None  # pin-consistent distinct active source count
    active_folder_counts: tuple[tuple[str, int], ...] = ()
    query_term_coverage: tuple[tuple[str, int, int], ...] = ()
    unshown_term_sources: tuple[tuple[str, tuple[str, ...]], ...] = ()
    unjoined_terms: tuple[str, ...] = ()
    score_tail: tuple[float | None, float | None, float | None, int] | None = None
    pointer_hot_bands: tuple[tuple[tuple[int, int], ...], ...] = ()
    pointer_indexed_lines: tuple[int, ...] = ()
    encode_ms: float = 0.0  # initial query encoding plus any hop-2 query encoding
    # Per-pointer attribution + active-source provenance, joined on the accepted pin only.
    pointer_lanes: tuple[str, ...] = ()  # "lex" | "dense" | "hybrid" | "hop2"
    pointer_q_overlap: tuple[int, ...] = ()  # matched indexed body/path query terms
    pointer_obs: tuple[tuple[int, int] | None, ...] = ()  # (first_observed_v, last_content_change_v)
    pointer_edited_lines: tuple[tuple[tuple[int, int], ...], ...] = ()  # (span ∪ hot bands) ∩ exact changed lines
    pointer_delta_status: tuple[str, ...] = ()  # source census delta: "initial" | "exact" | "unknown" | ""
    n_observed_sources: int | None = None  # safe active sources incl. observed empty files
    n_indexed_sources: int | None = None  # safe active sources with indexed units
    # tail_lift evidence routes: safe non-query terms of the returned pointers that reach other safe
    # sources (term, safe-source df, safe sources not among the pointers), and per-pointer marginal
    # (query + bridge) terms not already covered by earlier pointers in display order.
    bridge_terms: tuple[tuple[str, int, int], ...] = ()
    pointer_adds: tuple[tuple[str, ...], ...] = ()
    # Bare sha256 of the manifest the ACCEPTED pin was loaded from ("" = never loaded); receipt
    # provenance only, deliberately absent from to_dict() / the planner payload.
    loaded_manifest_sha256: str = ""
    # The accepted pin's `receipt_generation_id` ("" = manifest-bound); same receipt-only provenance.
    generation_instance_id: str = field(default="", compare=False, repr=False)
    # Set only by orient(lazy_anchors=True); omitted from to_dict() when empty. Per pointer: its unit was in BOTH
    # the lexical candidate lane and the dense seed lane (set membership, never a score threshold).
    pointer_agreement: tuple[bool, ...] = ()
    # Relational discovery leads, never in `pointers`; per lead the unit ids of the anchors whose exact row
    # proposed it, strongest first. `bridge_anchors` holds the pointers of every anchor so named.
    bridge_pointers: tuple[Pointer, ...] = ()
    bridge_via: tuple[tuple[int, ...], ...] = ()
    bridge_anchors: tuple[Pointer, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        out = self._base_dict()
        if self.pointer_terms:
            out["pointer_terms"] = [list(t) for t in self.pointer_terms]
        if self.pointer_dup_counts:
            out["pointer_dup_counts"] = [int(c) for c in self.pointer_dup_counts]
        if self.path_census:
            out["path_census"] = [[p, int(c)] for p, c in self.path_census]
        if any(self.sibling_sources):
            out["sibling_sources"] = [list(s) for s in self.sibling_sources]
        if self.unlisted_siblings:
            out["unlisted_siblings"] = list(self.unlisted_siblings)
        if self.warnings:
            out["warnings"] = list(self.warnings)
        if self.candidate_tail:
            out["candidate_tail"] = list(self.candidate_tail)
        if self.uncovered_terms:
            out["uncovered_terms"] = [dict(x) for x in self.uncovered_terms]
        if self.zero_hit_terms:
            out["zero_hit_terms"] = list(self.zero_hit_terms)
        if any(self.pointer_matched_terms):
            out["pointer_matched_terms"] = [list(t) for t in self.pointer_matched_terms]
        if any(self.pointer_other_spans):
            out["pointer_other_spans"] = [[[int(a), int(b)] for a, b in s] for s in self.pointer_other_spans]
        if self.active_folder_counts:
            out["active_folder_counts"] = [[str(s), int(c)] for s, c in self.active_folder_counts]
        if self.query_term_coverage:
            out["query_term_coverage"] = [[str(t), int(c), int(k)] for t, c, k in self.query_term_coverage]
        if self.unshown_term_sources:
            out["unshown_term_sources"] = [[str(t), list(s)] for t, s in self.unshown_term_sources]
        if self.unjoined_terms:
            out["unjoined_terms"] = list(self.unjoined_terms)
        if self.score_tail is not None:
            out["score_tail"] = list(self.score_tail)
        if any(self.pointer_hot_bands):
            out["pointer_hot_bands"] = [
                [[int(a), int(b)] for a, b in bands] for bands in self.pointer_hot_bands
            ]
        if self.pointer_indexed_lines:
            out["pointer_indexed_lines"] = [int(n) for n in self.pointer_indexed_lines]
        if self.pointer_lanes:
            out["pointer_lanes"] = list(self.pointer_lanes)
            out["pointer_q_overlap"] = [int(q) for q in self.pointer_q_overlap]
        if any(o is not None for o in self.pointer_obs):
            out["pointer_obs"] = [None if o is None else [int(o[0]), int(o[1])] for o in self.pointer_obs]
        if any(self.pointer_edited_lines):
            out["pointer_edited_lines"] = [[[int(a), int(b)] for a, b in e] for e in self.pointer_edited_lines]
        if any(st == "unknown" for st in self.pointer_delta_status):
            out["pointer_delta_status"] = list(self.pointer_delta_status)
        if self.n_observed_sources is not None:
            out["n_observed_sources"] = int(self.n_observed_sources)
            out["n_indexed_sources"] = int(self.n_indexed_sources or 0)
        if self.bridge_terms:
            out["bridge_terms"] = [[str(t), int(d), int(n)] for t, d, n in self.bridge_terms]
        if any(self.pointer_adds):
            out["pointer_adds"] = [list(a) for a in self.pointer_adds]
        if self.pointer_agreement:
            out["pointer_agreement"] = list(self.pointer_agreement)
        if self.bridge_pointers:
            out["bridge_pointers"] = self._bound_pointers(self.bridge_pointers)
            out["bridge_via"] = [list(v) for v in self.bridge_via]
            out["bridge_anchors"] = self._bound_pointers(self.bridge_anchors)
        return out

    def _bound_pointers(self, pointers: Sequence[Pointer]) -> list[dict[str, Any]]:
        # Receipt binding = this result's generation (CoreReadSession / MCP parity): an unchanged
        # unit keeps its first-observed data_version, which `opened` would reject as stale.
        return [p.to_dict() | {"epoch_id": self.epoch_id, "data_version": self.data_version} for p in pointers]

    def _base_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "orientation_text": self.orientation_text,
            "pointers": self._bound_pointers(self.pointers),
            "pointer_roles": list(self.pointer_roles),
            "pointer_scores": [round(float(s), 6) for s in self.pointer_scores],
            "sufficiency_score": round(float(self.sufficiency_score), 4),
            "partial": self.partial,
            "epoch_id": self.epoch_id,
            "data_version": self.data_version,
            "funnel": self.funnel.to_dict(),
        }


def _is_unit_id(uid: object) -> bool:
    """Genuine integer unit id: Python int (bool counts as 0/1) or NumPy integer, never `np.bool_`
    (not an np.integer) nor the NumPy temporal scalar `np.timedelta64` (an np.signedinteger)."""
    return isinstance(uid, (int, np.integer)) and not isinstance(uid, np.timedelta64)


@dataclass(frozen=True, slots=True, eq=False)
class _PinnedActive:
    """Active-unit membership of one pinned generation, read from its own read-only columns (no
    corpus-sized Python set). Floats, strings, `np.bool_` and other non-ids are never members."""

    ids: np.ndarray  # read-only ascending active unit ids
    id_to_pos: np.ndarray  # read-only unit id -> active position (-1 = inactive)

    def __contains__(self, uid: object) -> bool:
        if not _is_unit_id(uid):
            return False
        i = int(uid)  # type: ignore[arg-type]
        return 0 <= i < len(self.id_to_pos) and int(self.id_to_pos[i]) >= 0

    def __iter__(self):
        return map(int, self.ids)

    def __len__(self) -> int:
        return int(len(self.ids))


@dataclass(frozen=True, slots=True)
class _EligibleUnits:
    """Membership-only `active - excluded`: O(|excluded|) storage, never a materialized complement."""

    active: _PinnedActive | AbstractSet[int]
    excluded: frozenset[int]

    def __contains__(self, uid: object) -> bool:
        return uid in self.active and int(uid) not in self.excluded  # type: ignore[call-overload]


def _normalize_exclusions(exclude_units: Iterable[object] | None, n_ids: int) -> frozenset[int]:
    """Validate caller exclusions once, before any NumPy indexing: genuine integer ids in
    `[0, n_ids)` only (withdrawn ids are harmless no-ops); anything else fails deterministically."""
    out: set[int] = set()
    for uid in () if exclude_units is None else exclude_units:  # an ndarray has no truth value
        if not _is_unit_id(uid):
            raise TypeError(f"exclude_units entries must be integer unit ids, got {type(uid).__name__}")
        i = int(uid)  # type: ignore[arg-type]
        if not 0 <= i < n_ids:
            raise ValueError(f"exclude_units id {i} is outside [0, {n_ids})")
        out.add(i)
    return frozenset(out)


class _LazyRow(Mapping[int, float]):
    """One pinned base row: its stored degree is free, its entries are decoded once, on first use."""

    __slots__ = ("_dst", "_weights", "_cached")

    def __init__(self, dst: np.ndarray, weights: np.ndarray) -> None:
        self._dst, self._weights = dst, weights
        self._cached: dict[int, float] | None = None

    def _content(self) -> dict[int, float]:
        if self._cached is None:
            self._cached = dict(zip(self._dst.tolist(), self._weights.tolist()))
        return self._cached

    def __len__(self) -> int:
        return len(self._dst)

    def __getitem__(self, dst: int) -> float:
        return self._content()[dst]

    def __iter__(self):
        return iter(self._content())

    def __contains__(self, dst: object) -> bool:
        return dst in self._content()

    def items(self):
        return self._content().items()

    def values(self):
        return self._content().values()


def _seed_transport(seeds: Mapping[int, float], active: AbstractSet[int]) -> Transport:
    """The partial transport `diffuse` returns when its first row is refused (the normalized active seeds),
    without looking any row up."""
    live = {uid: w for uid, w in seeds.items() if uid in active and w > 0.0}
    total = math.fsum(live.values())
    frontier = sorted(((uid, w / total) for uid, w in live.items()), key=lambda item: (-item[1], item[0]))
    return Transport(tuple(frontier), (), 0, frozenset(live), 0, True)


def _resolve_steps(steps: int | None, dense_transport: bool = False) -> int:
    """Diffusion hops of one lookup: an explicit value, else one hop for dense transport and three otherwise."""
    return (1 if dense_transport else 3) if steps is None else steps


class _EdgeLedger:
    """One orientation call's edge allowance, shared by every graph consumer (None = unrestricted).

    A row is charged whole, by its stored degree, before any entry is decoded; a row that does not fit is
    denied, never truncated. Call-local: it is never attached to a pin, and it spans publication retries.
    `superseded()` (optional) tells that the attempt being served can no longer be accepted, because its
    publication head was replaced: nothing more is affordable then, and what was already read stays charged."""

    __slots__ = ("limit", "spent", "denials", "superseded")

    def __init__(self, limit: int | None) -> None:
        self.limit, self.spent, self.denials = limit, 0, 0
        self.superseded: Callable[[], bool] | None = None

    @property
    def lost(self) -> bool:
        """The attempt being served was already superseded: no graph work may start for it."""
        return self.superseded is not None and self.superseded()

    @property
    def remaining(self) -> int | None:
        if self.lost:
            return 0
        return None if self.limit is None else self.limit - self.spent

    def charge_transport(self, tr: Transport) -> None:
        """Account for one `diffuse(edge_budget=self.remaining)` run."""
        self.spent += int(tr.edges_examined)
        self.denials += bool(tr.partial)

    def row(self, rows: Mapping[int, Mapping[int, float]], uid: int) -> Mapping[int, float] | None:
        """`rows[uid]` once charged (empty for an unknown unit), or None when it does not fit. A superseded
        attempt is denied before the row is even looked up."""
        if self.lost:
            self.denials += 1
            return None
        try:
            row = rows[uid]
        except KeyError:
            row = {}
        degree, remaining = len(row), self.remaining
        if remaining is not None and degree > remaining:
            self.denials += 1
            return None
        self.spent += degree
        return row

    def affordable_rows(self, count: int, degree: int) -> int:
        """How many of `count` rows of at most `degree` entries fit, asked BEFORE any of them is built; a shortfall
        is one denial, like the first refused `row`. The caller adds what it then receives to `spent`."""
        remaining = self.remaining
        fit = count if remaining is None or degree <= 0 else min(count, max(remaining, 0) // degree)
        self.denials += fit < count
        return fit


@dataclass(frozen=True, slots=True)
class _LazyQueryPass:
    """What one `_orient_once` pass already computed, for the lazy anchor bridges of the same attempt."""

    seeds: tuple[int, ...]  # chosen seeds, best first
    dense_lane: frozenset[int]  # chosen seeds the dense window itself retrieved
    lexical_lane: frozenset[int]  # rare-term hits; replaced by the BM25 lane when that is fused
    direct_score: Callable[[int], float]


@dataclass(frozen=True, slots=True)
class _PinnedRows(Mapping[int, Mapping[int, float]]):
    """Read-only bounded graph rows detached from the mutable snapshot."""

    _active_ids: _PinnedActive | AbstractSet[int]
    _dst: np.ndarray
    _weights: np.ndarray
    _lengths: np.ndarray
    _delta: Mapping[int, Mapping[int, float]]

    def __getitem__(self, uid: int) -> Mapping[int, float]:
        uid = int(uid)
        if uid not in self._active_ids:
            raise KeyError(uid)
        row = self._delta.get(uid)
        if row is not None:
            return row
        n = int(self._lengths[uid])
        return MappingProxyType(_LazyRow(self._dst[uid, :n], self._weights[uid, :n]))

    def __contains__(self, key: object) -> bool:
        # Pinned membership, never `Mapping`'s `self[int(key)]` probe (which admits 2.0, "2", timedelta64).
        return key in self._active_ids

    def __iter__(self):
        raise RuntimeError("full-graph iteration is forbidden on pinned lazy rows")

    def __len__(self) -> int:
        return len(self._active_ids)


class _AttemptSuperseded(Exception):
    """The attempt being served lost its publication head while it was diffusing."""


@dataclass(slots=True, eq=False)
class _AttemptRows(Mapping[int, Mapping[int, float]]):
    """`rows` as one attempt may still read them: every lookup first checks that its head is still published, and
    the stored degree of each row handed out is counted."""

    rows: Mapping[int, Mapping[int, float]]
    ledger: _EdgeLedger
    examined: int = 0

    def __getitem__(self, uid: int) -> Mapping[int, float]:
        if self.ledger.lost:
            raise _AttemptSuperseded
        row = self.rows[uid]
        self.examined += len(row)
        return row

    def __contains__(self, key: object) -> bool:
        return key in self.rows

    def __iter__(self):
        return iter(self.rows)

    def __len__(self) -> int:
        return len(self.rows)


def _diffuse_charged(
    seeds: Mapping[int, float], rows: Mapping[int, Mapping[int, float]], active: AbstractSet[int],
    ledger: _EdgeLedger, **kw: Any,
) -> Transport:
    """`diffuse` within what `ledger` has left, charged to it. A superseded attempt falls back to its seeds: it is
    not dispatched at all, or stops at its next row lookup with the rows it already received charged."""
    view = _AttemptRows(rows, ledger)
    try:
        if ledger.lost:
            raise _AttemptSuperseded
        tr = diffuse(seeds, view, active, edge_budget=ledger.remaining, **kw)
    except _AttemptSuperseded:  # every row received so far fitted, or `diffuse` would have returned
        tr = replace(_seed_transport(seeds, active), edges_examined=view.examined)
    ledger.charge_transport(tr)
    return tr


def _is_readonly_f32_memmap(array: np.ndarray) -> bool:
    """True for a read-only float32 memory map of an immutable generation column file."""
    return _is_readonly_memmap(array, np.float32)


def _is_readonly_memmap(array: Any, dtype: Any) -> bool:
    """True for a read-only `dtype` memory map (or a view of one) of an immutable generation file."""
    if not isinstance(array, np.ndarray) or array.dtype != np.dtype(dtype) or array.flags.writeable:
        return False
    base: Any = array
    while base is not None:
        if isinstance(base, np.memmap):
            return True
        base = getattr(base, "base", None)
        if base is not None and not isinstance(base, np.ndarray):
            return False
    return False


def _pin_column(view: np.ndarray, dtype: Any, cached: Any) -> np.ndarray:
    """Read-only pin copy policy for one dense column: zero-copy for an immutable mmap, adopt a private
    owned array, otherwise copy (never alias a live snapshot cache)."""
    if _is_readonly_memmap(view, dtype):
        return view
    if view.flags.owndata and view.dtype == np.dtype(dtype) and cached is not view:
        view.setflags(write=False)
        return view
    out = np.array(view, dtype=dtype, copy=True)
    out.setflags(write=False)
    return out


def _pin_column_copy_bytes(view: np.ndarray, dtype: Any, cached: Any) -> int:
    """Bytes `_pin_column` will allocate under its current alias/ownership policy."""
    if _is_readonly_memmap(view, dtype):
        return 0
    if view.flags.owndata and view.dtype == np.dtype(dtype) and cached is not view:
        return 0
    return int(view.size) * np.dtype(dtype).itemsize


@dataclass(frozen=True, slots=True)
class _DeferredRawRows:
    """Lazy raw-row access to one immutable CoW snapshot generation."""

    frozen: AtlasSnapshot
    n: int
    _lock: Lock = field(default_factory=Lock, init=False, repr=False, compare=False)
    _cached: np.ndarray | None = field(default=None, init=False, repr=False, compare=False)

    def row(self, uid: int) -> np.ndarray:
        idx = int(uid)
        if idx < 0 or idx >= self.n:
            raise IndexError(idx)
        if getattr(self.frozen, "dense_storage", "fp32") == "int8":
            q, inv = self.frozen._X[idx], self.frozen._X_inv[idx : idx + 1]
            validate_unit_int8_chunk(q, inv)  # lazily, on every decode (fail closed)
            return dequantize_unit_int8(q, inv[0])
        return np.array(self.frozen._X[idx], dtype=np.float32, copy=True)

    def materialize(self) -> np.ndarray:
        cached = self._cached
        if cached is not None:
            return cached
        with self._lock:
            cached = self._cached
            if cached is None:
                backing = self.frozen._X
                if getattr(self.frozen, "dense_storage", "fp32") == "int8":
                    # FP32 compatibility decode (validated); never used by INT8 serving paths.
                    cached = self.frozen._decode_x_rows(np.arange(self.n), dtype=np.float32)
                elif _is_readonly_f32_memmap(backing):
                    cached = backing[: self.n]  # immutable generation file: zero-copy view
                else:
                    cached = np.array(backing[: self.n], dtype=np.float32, copy=True)
                cached.setflags(write=False)
                object.__setattr__(self, "_cached", cached)
            return cached


_REPLACE_CODES = frozenset(
    fn.__code__
    for fn in (getattr(dataclasses, "_replace", None), dataclasses.replace)
    if fn is not None and hasattr(fn, "__code__")
)


class _LazyRawX:
    """Materialize raw rows only for direct reads, not dataclasses.replace()."""

    def __get__(
        self, obj: _EnginePinState | None, objtype: type[_EnginePinState] | None = None
    ) -> np.ndarray | _DeferredRawRows | None:
        if obj is None:
            return None
        val = obj.__dict__.get("_raw_x_val")
        if isinstance(val, _DeferredRawRows):
            frame = sys._getframe(1)
            if frame is not None and frame.f_code in _REPLACE_CODES:
                return val
            val = val.materialize()
            obj.__dict__["_raw_x_val"] = val
        return val

    def __set__(
        self, obj: _EnginePinState, value: np.ndarray | _DeferredRawRows | None
    ) -> None:
        obj.__dict__["_raw_x_val"] = value


@dataclass(frozen=True)
class _EnginePinState:
    """Immutable, version-bound inputs consumed by one orient callback."""

    epoch_id: int
    data_version: int
    active_ids: np.ndarray
    active_set: _PinnedActive | AbstractSet[int]  # membership of exactly `active_ids`
    id_to_pos: np.ndarray
    z_matrix: np.ndarray
    center: np.ndarray
    idf_epoch: Mapping[str, float]
    epoch_unit_count: int
    sparse_top_l: int
    posting_df_cap: int
    sparse_signatures: Mapping[int, Mapping[str, float]]
    postings: Mapping[str, tuple[tuple[int, float], ...]]
    rows: _PinnedRows
    max_degree: int
    mv_off: np.ndarray
    mv_q: np.ndarray
    mv_s: np.ndarray
    pointers: Mapping[int, Pointer]
    whiten_w0: np.ndarray | None = None
    tok_off: np.ndarray | None = None
    tok_tid: np.ndarray | None = None
    vocab: Sequence[str] = ()
    vocab_len: int = 0
    p_sha: np.ndarray | None = None  # per-unit-id sha256 column (S64), read-only
    p_src: np.ndarray | None = None  # per-unit-id interned source index, read-only
    src_names: Sequence[str] = ()  # interned source names (indexed by p_src)
    raw_x: np.ndarray | _DeferredRawRows | None = _LazyRawX()
    n_active_sources: int = 0  # pin-consistent distinct active source count, computed once at publish
    # Read-only view of the frozen active-only source census (entries are never mutated in place).
    source_obs: Mapping[str, Mapping[str, Any]] = MappingProxyType({})
    tokenizer_version: int = TOKENIZER_VERSION_V1  # the lineage's lexical tokenizer (vocab / postings / queries)
    loaded_manifest_sha256: str = ""  # bare sha256 of the manifest this pin's snapshot was loaded from
    snapshot_lineage_id: str = ""  # persisted lineage / fresh in-memory snapshot identity
    generation_instance_id: str = ""  # this exact in-memory generation (see `receipt_generation_id`)
    dense_loaded: bool = True  # False: BM25-only (`load_dense=False`) pin with no dense rows at all
    # INT8 (FORMAT_V4) pins: active-position unit-norm codes + float32 inv norms (read-only; zero-copy
    # over an all-active mmapped generation). `z_matrix` is then an `Int8UnitRows` decoding view that is
    # never materialized on serving paths: every full-matrix product goes through `score_dense`.
    dense_storage: str = "fp32"
    z_q8: np.ndarray | None = None
    z_inv: np.ndarray | None = None
    # The frozen snapshot generation this pin reads (keeps zero-copy mmap views' owner alive).
    _generation: Any = field(default=None, repr=False, compare=False)
    _pos_src_idx: np.ndarray | None = None
    _pos_line_start: np.ndarray | None = None
    _pos_line_end: np.ndarray | None = None
    _src_names: tuple[str, ...] = ()
    _src_safe_mask: np.ndarray | None = None
    _pos_safe_mask: np.ndarray | None = None
    # (source_obs it was derived from, interned content identity per cartography source); keyed by
    # object identity so a `replace(state, source_obs=...)` copy never reads a stale census.
    _src_content_cache: tuple[Any, np.ndarray] | None = None
    _src_family_id: np.ndarray | None = None
    _family_safe_sizes: np.ndarray | None = None
    _src_max_line: np.ndarray | None = None
    _src_pos_off: np.ndarray | None = None  # CSR: active positions grouped by cartography source
    _src_pos_idx: np.ndarray | None = None
    _src_lex_rank: np.ndarray | None = None  # lexicographic rank of each cartography source name
    _src_v3_safe: np.ndarray | None = None  # `_src_v3_safe_mask` cache (v1/v2 pins only)
    _n_observed_safe: int = 0
    _top_safe_folders: tuple[tuple[str, int], ...] = ()
    _carto_lock: Lock = field(default_factory=Lock, init=False, repr=False, compare=False)
    # Lazy `wave1c.pin_state_digest` cache; `init=False`, so a `dataclasses.replace()` copy never
    # inherits a stale digest.
    _pin_digest_cache: str | None = field(default=None, init=False, repr=False, compare=False)

    @property
    def receipt_generation_id(self) -> str:
        """The in-memory generation receipts must name; "" once the pin is identified by a saved manifest."""
        return "" if self.loaded_manifest_sha256 else self.generation_instance_id

    @property
    def n_active(self) -> int:
        """Internal active-position count (every per-position array length), withheld rows included."""
        return len(self.active_ids)

    @property
    def public_n_units(self) -> int:
        """Public corpus unit count: active units of sources that pass path custody (never withheld)."""
        _ensure_cartography(self)
        return int(np.count_nonzero(self._pos_safe_mask))

    def center_vector(self, x: np.ndarray) -> np.ndarray:
        return self.center_rows(np.asarray(x, dtype=np.float32)[None, :])[0]

    def center_rows(self, X: np.ndarray) -> np.ndarray:
        """Row-wise `center_vector`: the same pinned mean subtraction, optional whitening (`W.T`), unit
        normalization, and raw-row fallback for near-zero (< 1e-8) centered rows."""
        X = np.asarray(X, dtype=np.float32)
        diff = X - self.center
        if self.whiten_w0 is not None:
            wt = self.whiten_w0.T
            if diff.shape[0] <= 1:
                diff = diff @ wt
            else:
                diff = np.vstack([diff[i : i + 1] @ wt for i in range(diff.shape[0])])
        norms = np.linalg.norm(diff, axis=1)
        # center_vector promotes its float32 norm to Python float BEFORE comparing to 1e-8.
        # Compare in float64 here too: float32(1e-8) is just below the exact Python-float cutoff.
        ok = norms.astype(np.float64) >= 1e-8
        out = X.copy()
        out[ok] = diff[ok] / norms[ok][:, None]
        if self.dense_storage == "int8" and (~ok).any():
            # INT8 snapshots' fallback: unit-normalized x (a zero row stays zero), like AtlasSnapshot.
            xb = X[~ok]
            xn = np.linalg.norm(xb.astype(np.float64), axis=1)
            fb = np.zeros_like(xb)
            nz = xn > 0.0
            fb[nz] = xb[nz] / xn[nz].astype(np.float32)[:, None]
            out[~ok] = fb
        return out

    def score_dense(self, q: np.ndarray, *, pos_ids: np.ndarray | None = None) -> np.ndarray:
        """Dense scores of the (already centered) query against every active position, or `pos_ids`
        in caller order: the INT8 cosine kernel for INT8 pins, exactly `z_matrix @ q` for FP32 pins."""
        if self.z_q8 is not None:
            # The pin's inv column was validated when stored/loaded and is read-only: skip the O(N) rescan.
            return int8_cosine_scores(self.z_q8, self.z_inv, np.asarray(q), row_ids=pos_ids,
                                      _skip_inv_check=not self.z_inv.flags.writeable)
        Z = self.z_matrix
        return Z @ q if pos_ids is None else Z[pos_ids] @ q

    def z_at_pos(self, pos: int) -> np.ndarray:
        """Read-only centered row at one active position (INT8 pins: a fresh decode)."""
        if self.z_q8 is not None:
            z = dequantize_unit_int8(self.z_q8[int(pos)], self.z_inv[int(pos)])
        else:
            z = self.z_matrix[int(pos)]
        z.setflags(write=False)
        return z

    def compute_sparse_sig(self, tokens: Sequence[str]) -> dict[str, float]:
        if not tokens:
            return {}
        default_idf = math.log(max(self.epoch_unit_count, 2) + 1.0)
        scored = []
        df_cap = effective_df_cap(len(self.active_ids), self.posting_df_cap)
        for token in set(tokens):
            df = _posting_len(self.postings, token)  # O(1): never materializes the posting
            if df == 0 or df > df_cap:
                continue
            idf = self.idf_epoch.get(token, default_idf)
            if idf > 0.0:
                scored.append((idf, token))
        scored.sort(key=lambda item: (-item[0], item[1]))
        top = scored[: self.sparse_top_l]
        norm = math.sqrt(sum(weight * weight for weight, _ in top))
        if norm <= 1e-12:
            return {}
        return {term: float(weight / norm) for weight, term in top}

    def build_exact_rows_readonly(self, target_uids: Sequence[int], *, degree: int = 16) -> dict[int, dict[int, float]]:
        """`AtlasSnapshot.build_exact_rows_readonly` over exactly the frozen generation this pin serves."""
        if self._generation is None:
            raise ValueError("build_exact_rows_readonly: pin has no frozen snapshot generation (fail-closed)")
        return self._generation.build_exact_rows_readonly(target_uids, degree=degree)

    def multivec(self, uid: int) -> np.ndarray:
        start, end = int(self.mv_off[uid]), int(self.mv_off[uid + 1])
        return dequantize_multivec(self.mv_q[start:end], self.mv_s[start:end])

    def z_for(self, uid: int) -> np.ndarray:
        if not self.dense_loaded:
            raise ValueError("z_for: pin was loaded with load_dense=False (BM25-only); no dense rows (fail-closed)")
        uid = int(uid)
        if uid < 0 or uid >= len(self.id_to_pos):
            raise IndexError(uid)
        pos = int(self.id_to_pos[uid])
        n_rows = len(self.z_q8) if self.z_q8 is not None else len(self.z_matrix)
        if pos < 0 or pos >= n_rows:
            raise KeyError(uid)
        return self.z_at_pos(pos)

    @property
    def has_raw(self) -> bool:
        return self.__dict__.get("_raw_x_val") is not None

    def raw_for(self, uid: int) -> np.ndarray:
        z = self.z_for(uid)
        raw_source = self.__dict__.get("_raw_x_val")
        if raw_source is None:
            return z
        if isinstance(raw_source, _DeferredRawRows):
            raw = raw_source.row(int(uid))
        else:
            raw = np.array(raw_source[int(uid)], dtype=np.float32, copy=True)
        norm = float(np.linalg.norm(raw))
        if norm < 1e-8:
            return z
        raw /= norm
        raw.setflags(write=False)
        return raw

    def token_ids_for(self, uid: int) -> np.ndarray | None:
        """Sorted unique token ids for an active unit, or None outside the active pin / without token CSR."""
        uid = int(uid)
        if (self.tok_off is None or self.tok_tid is None
                or not 0 <= uid < len(self.id_to_pos) or self.id_to_pos[uid] < 0):
            return None
        a, b = int(self.tok_off[uid]), int(self.tok_off[uid + 1])
        return _ro_view(self.tok_tid[a:b])


@dataclass(frozen=True, slots=True)
class _FrozenPointers(Mapping[int, Pointer]):
    """Lazy O(1) read-only pointer table backed by an immutable CoW frozen snapshot."""

    _frozen: AtlasSnapshot
    _active_set: _PinnedActive | AbstractSet[int]

    def __getitem__(self, uid: int) -> Pointer:
        uid = int(uid)
        if uid not in self._active_set:
            raise KeyError(uid)
        return self._frozen._pointer_at(uid)

    def __iter__(self):
        return iter(self._active_set)

    def __len__(self) -> int:
        return len(self._active_set)

    def __contains__(self, uid: object) -> bool:
        return _is_unit_id(uid) and int(uid) in self._active_set  # type: ignore[arg-type]


@dataclass(frozen=True, slots=True)
class _FrozenSparseSigs(Mapping[int, Mapping[str, float]]):
    """Lazy O(1) read-only sparse-signature table backed by an immutable CoW frozen snapshot."""

    _frozen: AtlasSnapshot
    _active_set: _PinnedActive | AbstractSet[int]

    def __getitem__(self, uid: int) -> Mapping[str, float]:
        uid = int(uid)
        if uid not in self._active_set:
            raise KeyError(uid)
        return MappingProxyType(self._frozen._sparse_sigs[uid])

    def __iter__(self):
        return iter(self._active_set)

    def __len__(self) -> int:
        return len(self._active_set)

    def __contains__(self, uid: object) -> bool:
        return _is_unit_id(uid) and int(uid) in self._active_set  # type: ignore[arg-type]


@dataclass(frozen=True, slots=True)
class _FrozenPostings(Mapping[str, tuple[tuple[int, float], ...]]):
    """Lazy O(1) read-only postings view backed by an immutable CoW frozen snapshot."""

    _frozen: AtlasSnapshot
    _active_set: _PinnedActive | AbstractSet[int]

    def __getitem__(self, term: str) -> tuple[tuple[int, float], ...]:
        entries = self._frozen.postings[term]
        active = self._active_set
        return tuple((int(uid), float(w)) for uid, w in entries.items() if int(uid) in active)

    def __iter__(self):
        return iter(self._frozen.postings)

    def __len__(self) -> int:
        return len(self._frozen.postings)

    def __contains__(self, term: object) -> bool:
        return term in self._frozen.postings

    def posting_len(self, term: str) -> int:
        """O(1) posting length without materializing it (withdrawals delete their postings, so
        the stored list holds active units only)."""
        return len(self._frozen.postings.get(term, ()))


def _posting_len(postings: Mapping[str, Sequence[tuple[int, float]]], term: str) -> int:
    """O(1) posting length for `_FrozenPostings`; `len(get(term))` for any other mapping."""
    fn = getattr(postings, "posting_len", None)
    if fn is not None:
        return int(fn(term))
    plist = postings.get(term)
    return len(plist) if plist else 0


def _ro_view(array: np.ndarray) -> np.ndarray:
    """Zero-copy read-only view (leaves the underlying array's write flag untouched)."""
    view = array.view()
    view.setflags(write=False)
    return view


_RRF_K = 60.0
# Cad21_g25_f05: single-facet interleaved set-cover fill (pooled, pooled, decayed cadence) with term
# weights max(floor, gamma ** coverage) and a mild max-cosine dense damping.
_CAD21_GAMMA, _CAD21_FLOOR, _CAD21_ALPHA_COS = 0.25, 0.05, 0.35


def _sorted_contains(arr: np.ndarray, value: int) -> bool:
    """Membership probe on an ascending position array."""
    i = int(np.searchsorted(arr, value))
    return i < arr.size and int(arr[i]) == int(value)


# Conservative peak host bytes while `_BinaryBM25` builds, summed over three independent size terms (tracemalloc,
# whole constructor). Token: int64 repeat/gather/key columns + `np.unique` working set (96-104).
_BM25_BUILD_BYTES_PER_TOKEN = 128
# Active row: S64 digest gather + `np.unique` sort/inverse, group order/offsets, `dl` and offsets (329 with no tokens).
_BM25_BUILD_BYTES_PER_ROW = 384
# Vocabulary entry: `lookup` dict + boxed ids at a dict resize (104), then `df`/`off` (`np.bincount`/`cumsum`).
_BM25_BUILD_BYTES_PER_VOCAB = 128
# Smaller builds skip admission: no telemetry call, and lexical fallback survives on a host near its ceiling.
_BM25_ADMIT_MIN_BYTES = 64 * 2**20
# Lazy path index, per distinct path term (four dict entries, boxed counts and one array view) and per source
# (its cached token tuple and dict entry), besides the token strings and the exact int64 postings.
_PATH_INDEX_BYTES_PER_TERM = 640
_PATH_INDEX_BYTES_PER_SOURCE = 256
_PATH_INDEX_BYTES_PER_ROW = 56  # path length column plus the boxed source position iterated while filling
# Source cartography, per active row (its retained columns beside the gather, sort and count workspace) and per
# distinct source (name, remap, family, folder and membership slots), besides the derived parent / folder strings.
_CARTOGRAPHY_BYTES_PER_ROW = 80
_CARTOGRAPHY_BYTES_PER_SOURCE = 768


def _admit_lazy_build(nbytes: int, label: str) -> None:
    """Host-RAM admission of one phase of a lazily built pin index (small builds never sample RAM)."""
    if nbytes >= _BM25_ADMIT_MIN_BYTES:
        from atlas.gpu_guard import admit_host_ram_allocation
        admit_host_ram_allocation(nbytes, label)


def _cartography_peak_bytes(state: _EnginePinState) -> int:
    """Conservative host bytes `_ensure_cartography` allocates for a cold pin (nothing is allocated here)."""
    n_sources = state.n_active_sources or state.n_active
    derived = 2 * sum(map(sys.getsizeof, state.src_names))  # parent and folder strings are never longer than a name
    return state.n_active * _CARTOGRAPHY_BYTES_PER_ROW + n_sources * _CARTOGRAPHY_BYTES_PER_SOURCE + derived


class _BinaryBM25:
    """Compact binary (tf=1) BM25 over one pin's persisted unit token ids (zero raw reads)."""

    def __init__(self, state: _EnginePinState) -> None:
        self.n = state.n_active
        self.tokenizer_version = int(state.tokenizer_version)  # every lexical consumer of this pin uses it
        v = max(int(state.vocab_len), 1)
        act = np.asarray(state.active_ids, dtype=np.int64)  # ACTIVE ids only: tombstones never enter
        total = 0
        if state.tok_off is not None and state.tok_tid is not None and act.size:
            starts = np.asarray(state.tok_off[act], dtype=np.int64)
            lens = np.asarray(state.tok_off[act + 1], dtype=np.int64) - starts
            total = int(lens.sum())
        # Admit before the first vocabulary- or token-sized allocation; token-free rows still pay for grouping.
        build_bytes = (total * _BM25_BUILD_BYTES_PER_TOKEN + int(act.size) * _BM25_BUILD_BYTES_PER_ROW
                       + v * _BM25_BUILD_BYTES_PER_VOCAB)
        if build_bytes >= _BM25_ADMIT_MIN_BYTES:
            from atlas.gpu_guard import admit_host_ram_allocation
            admit_host_ram_allocation(build_bytes, "lexical postings build")
        self.lookup = {t: i for i, t in enumerate(state.vocab[: state.vocab_len])}
        owner = tid = np.zeros(0, dtype=np.int64)
        if total > 0:
            pos = np.repeat(np.arange(act.size, dtype=np.int64), lens)
            gather = np.arange(total, dtype=np.int64) + np.repeat(starts - (np.cumsum(lens) - lens), lens)
            key = np.unique(pos * v + np.asarray(state.tok_tid[gather], dtype=np.int64))
            owner, tid = key // v, key % v
        self.dl = np.bincount(owner, minlength=self.n).astype(np.float64)
        self.avgdl = float(self.dl.mean()) if self.n else 1.0
        self.df = np.bincount(tid, minlength=v)
        order = np.argsort(tid, kind="stable")
        self.post_pos = owner[order]
        self.off = np.concatenate(([0], np.cumsum(self.df)))
        self.active_ids = state.active_ids
        self.vocab = state.vocab
        # Lazy field-aware path index (0.0 ms overhead for default RRF; built once per pin for BM25F/uncovered).
        # Weakref prevents reference cycles that would pin obsolete _EnginePinState generations in RAM.
        self._state_ref: weakref.ref[_EnginePinState] = weakref.ref(state)
        self._path_lock = Lock()
        self._path_ready = False
        self.path_postings: dict[str, np.ndarray] = {}
        self.path_src_df: dict[str, int] = {}
        self.n_distinct_sources: int = max(int(state.n_active_sources), 1)
        self.path_dl: np.ndarray = np.zeros(0, dtype=np.float64)
        self.path_avgdl: float = 1.0
        # Exact-sha256 groups over ACTIVE positions: group id per position + full group sizes. RANKING /
        # CONTENT-GROUPING ONLY: p_sha holds the raw span digest or a derived unit's derived_span_sha256
        # (identical text on two PDF pages groups together); never receipt equivalence or custody.
        if state.p_sha is not None and act.size:
            _, self.sha_group, self.sha_size = np.unique(
                np.asarray(state.p_sha)[act], return_inverse=True, return_counts=True)
        else:
            self.sha_group, self.sha_size = np.arange(act.size), np.ones(act.size, dtype=np.int64)
        self._sha_order = np.argsort(self.sha_group, kind="stable")
        self._sha_off = np.concatenate(([0], np.cumsum(self.sha_size)))
        # Singleton groups already map to themselves. Resolve only real duplicate groups once per pin.
        self.sha_canonical_pos = np.arange(act.size, dtype=np.int64)
        use_interned_sources = state.p_src is not None and bool(state.src_names)
        for g in np.flatnonzero(self.sha_size > 1).tolist():
            members = self.sha_members(g)

            def source_at(pos: int) -> str:
                uid = int(act[int(pos)])
                if use_interned_sources:
                    return str(state.src_names[int(state.p_src[uid])])
                return state.pointers[uid].source_id

            rep = max(
                (int(p) for p in members),
                key=lambda p: (not _is_public_secret_path(source_at(p), self.tokenizer_version), source_at(p), -int(act[p])),
            )
            self.sha_canonical_pos[members] = rep
        self.sha_canonical_pos.setflags(write=False)

    def _ensure_path_index(self, state: _EnginePinState | None = None) -> None:
        if self._path_ready:
            return
        with self._path_lock:
            if self._path_ready:
                return
            st = state if state is not None else self._state_ref()
            if st is None:
                self._path_ready = True
                return
            _ensure_cartography(st)  # admits its own cold build
            # Pass 1 counts per source, never per posting: it sizes the exact arrays below and keeps no
            # token tuple. Its only growing workspace is the distinct-term table: before a source's terms would
            # outgrow the admitted horizon, twice their projection is admitted and becomes the next horizon.
            names, offsets = st._src_names, st._src_pos_off
            counts: dict[str, int] = {}
            n_postings = cache_bytes = term_bytes = start = 0
            horizon = _BM25_ADMIT_MIN_BYTES - 1  # smaller tables need no admission
            for i, sid in enumerate(names):
                stop = int(offsets[i + 1])
                units, start = stop - start, stop
                ptoks = dict.fromkeys(tokenize_path(sid, version=self.tokenizer_version))
                term_bytes += sum(_PATH_INDEX_BYTES_PER_TERM + sys.getsizeof(pt) for pt in ptoks if pt not in counts)
                if term_bytes > horizon:
                    horizon = 2 * term_bytes
                    _admit_lazy_build(horizon, "lexical path term count")
                n_postings += units * len(ptoks)
                cache_bytes += _PATH_INDEX_BYTES_PER_SOURCE + sum(8 + sys.getsizeof(t) for t in ptoks)
                for pt in ptoks:
                    counts[pt] = counts.get(pt, 0) + units
            _admit_lazy_build(term_bytes + cache_bytes + 8 * n_postings + _PATH_INDEX_BYTES_PER_ROW * self.n,
                              "lexical path index build")
            # Pass 2 fills one exact int64 buffer in active-position order (each term owns one slice).
            flat = np.empty(n_postings, dtype=np.int64)
            path_dl = np.zeros(self.n, dtype=np.float64)
            cursor: dict[str, int] = {}
            end = 0
            for term, count in counts.items():
                cursor[term] = end
                end += count
            path_postings = {t: flat[a:a + counts[t]] for t, a in cursor.items()}
            tok_cache: dict[str, tuple[str, ...]] = {}
            src_df = dict.fromkeys(counts, 0)
            write = memoryview(flat)
            for pos_i, src_i in enumerate(st._pos_src_idx.tolist()):
                sid = names[src_i]
                ptoks = tok_cache.get(sid)
                if ptoks is None:
                    ptoks = tuple(dict.fromkeys(tokenize_path(sid, version=self.tokenizer_version)))
                    tok_cache[sid] = ptoks
                    for pt in ptoks:
                        src_df[pt] += 1
                path_dl[pos_i] = float(len(ptoks))
                for pt in ptoks:
                    at = cursor[pt]
                    write[at] = pos_i
                    cursor[pt] = at + 1
            write.release()
            self.path_postings = path_postings
            self.path_src_df = src_df
            self.n_distinct_sources = max(len(tok_cache), 1)
            self.path_dl = path_dl
            self.path_avgdl = float(path_dl.mean()) if self.n else 1.0
            self._path_ready = True

    def sha_members(self, g: int) -> np.ndarray:
        """ALL active positions of exact-sha256 group `g` (never truncated)."""
        return self._sha_order[int(self._sha_off[g]): int(self._sha_off[g + 1])]

    def idf(self, tid: int) -> float:
        df = int(self.df[tid])
        return math.log(1.0 + (self.n - df + 0.5) / (df + 0.5))

    def distinct_sha(self, order: np.ndarray, m: int) -> np.ndarray:
        return _distinct_first(order, self.sha_group, m)

    def query_tids(self, query: str) -> set[int]:
        return {self.lookup[t] for t in tokenize_generic(query, version=self.tokenizer_version) if t in self.lookup}

    def overlaps(self, pos: int, tids: Iterable[int]) -> bool:
        """True iff active position `pos` holds any of `tids` in the FULL postings (never a truncated top list)."""
        for t in tids:
            seg = self.post_pos[int(self.off[t]): int(self.off[t + 1])]  # ascending positions per term
            i = int(np.searchsorted(seg, pos))
            if i < seg.size and int(seg[i]) == pos:
                return True
        return False

    def scores(self, query: str, k1: float = 1.2, b: float = 0.75) -> np.ndarray:
        """Raw binary-BM25 scores by active position (used to preserve lexical tie strength)."""
        scores = np.zeros(self.n, dtype=np.float64)
        qt = self.query_tids(query)
        if not qt or self.n == 0:
            return scores
        norm = k1 * (1.0 - b + b * self.dl / max(self.avgdl, 1e-9))
        for t in qt:
            df = int(self.df[t])
            if df == 0:
                continue
            idx = self.post_pos[self.off[t]: self.off[t + 1]]
            scores[idx] += math.log(1.0 + (self.n - df + 0.5) / (df + 0.5)) * (k1 + 1.0) / (1.0 + norm[idx])
        return scores

    def top_with_scores(
        self,
        query: str,
        m: int,
        k1: float = 1.2,
        b: float = 0.75,
        *,
        distinct: bool = False,
        safe_mask: np.ndarray | None = None,
    ) -> tuple[list[int], np.ndarray]:
        """Return `(top_unit_ids, raw_scores)` in one scoring pass."""
        scores = self.scores(query, k1=k1, b=b)
        eligible = scores > 0.0
        if safe_mask is not None:
            eligible &= safe_mask
        hit = np.flatnonzero(eligible)
        order = hit[np.lexsort((self.active_ids[hit], -scores[hit]))]
        order = self.distinct_sha(order, m) if distinct else order[:m]
        return [int(self.active_ids[p]) for p in order], scores

    def top(
        self,
        query: str,
        m: int,
        k1: float = 1.2,
        b: float = 0.75,
        *,
        distinct: bool = False,
        safe_mask: np.ndarray | None = None,
    ) -> list[int]:
        """Top-`m` unit ids; `distinct` collapses exact-sha256 copies BEFORE truncating to `m`."""
        ranked, _ = self.top_with_scores(
            query, m, k1=k1, b=b, distinct=distinct, safe_mask=safe_mask,
        )
        return ranked

    def _bm25f_query_terms(self, query: str) -> list[str]:
        """Canonical BM25F query terms: secret-scrubbed, tokenized with this pin's tokenizer, first
        occurrence order, kept by `_keep_query_term` (a no-op on v1, whose tokens are >= 3 chars)."""
        v = self.tokenizer_version
        return [
            t for t in dict.fromkeys(tokenize_generic(_scrub_secret_spans(query, version=v), version=v))
            if _keep_query_term(t, v)
        ]

    def _bm25f_field_norms(
        self, b: float, pos: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Per-position (body, path) BM25 length norms (needs the path index); `pos` restricts them to
        those active positions (the same element-wise expression, so values are bit-identical)."""
        dl = self.dl if pos is None else self.dl[pos]
        path_dl = self.path_dl if pos is None else self.path_dl[pos]
        body_norm = 1.0 - b + b * dl / max(self.avgdl, 1e-9)
        path_norm = 1.0 - b + b * path_dl / max(self.path_avgdl, 1e-9)
        return body_norm, path_norm

    def _bm25f_term_weights(
        self, term: str, *, convex_idf: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, float, float]:
        """`(body positions, path positions, body IDF, source-level path IDF)` of one term;
        both position arrays are the FULL ascending postings (needs the path index).
        `convex_idf=True` keeps tail_lift's convex IDF; `convex_idf=False` uses ordinary RSJ IDF."""
        rsj_scale = max(math.log(float(self.n) + 1.0), 1.0)
        src_scale = max(math.log(float(self.n_distinct_sources) + 1.0), 1.0)
        tid = self.lookup.get(term)
        b_idx = self.post_pos[self.off[tid]: self.off[tid + 1]] if tid is not None else np.zeros(0, dtype=np.int64)
        p_idx = self.path_postings.get(term, np.zeros(0, dtype=np.int64))
        df_b = int(b_idx.size)
        idf_body = math.log(1.0 + (self.n - df_b + 0.5) / (df_b + 0.5)) if df_b else 0.0
        w_idf_body = (idf_body * (1.0 + idf_body / rsj_scale) if convex_idf else idf_body) if df_b else 0.0
        sdf = self.path_src_df.get(term, 0)
        if sdf > 0 and p_idx.size:
            idf_path = math.log(1.0 + (self.n_distinct_sources - sdf + 0.5) / (sdf + 0.5)) * (rsj_scale / src_scale)
            w_idf_path = idf_path * (1.0 + idf_path / rsj_scale) if convex_idf else idf_path
        else:
            w_idf_path = 0.0
        return b_idx, p_idx, w_idf_body, w_idf_path

    @staticmethod
    def _bm25f_field_contrib(
        w_idf: float, norm: np.ndarray, tf_scale: float, k1: float, delta: float,
    ) -> np.ndarray:
        """Saturated one-field contribution `w_idf * ((k1 + 1) tf / (k1 + tf) + delta)`, tf = scale / norm."""
        tf = tf_scale / np.maximum(norm, 1e-6)
        return w_idf * (((k1 + 1.0) * tf) / (k1 + tf) + delta)

    def scores_bm25f(
        self,
        query: str,
        *,
        k1: float = 1.2,
        b: float = 0.75,
        delta: float = 0.0,
        path_weight: float = 2.0,
        coord_weight: float = 0.15,
        convex_idf: bool = True,
    ) -> np.ndarray:
        """Field-aware BM25F over active body + source_id path postings with optional convex IDF & coordination."""
        out = np.zeros(self.n, dtype=np.float64)
        q_terms = self._bm25f_query_terms(query)
        if not q_terms or self.n == 0:
            return out
        self._ensure_path_index()
        body_norm, path_norm = self._bm25f_field_norms(b)
        term_hits = np.zeros(self.n, dtype=np.int32)
        for term in q_terms:
            b_idx, p_idx, w_idf_body, w_idf_path = (
                self._bm25f_term_weights(term)
                if convex_idf
                else self._bm25f_term_weights(term, convex_idf=False)
            )
            if b_idx.size == 0 and p_idx.size == 0:
                continue
            if b_idx.size and p_idx.size:
                union_idx = np.union1d(b_idx, p_idx)
            else:
                union_idx = b_idx if b_idx.size else p_idx
            if b_idx.size:
                out[b_idx] += self._bm25f_field_contrib(w_idf_body, body_norm[b_idx], 1.0, k1, delta)
            if p_idx.size:
                out[p_idx] += self._bm25f_field_contrib(w_idf_path, path_norm[p_idx], path_weight, k1, delta)
            term_hits[union_idx] += 1
        if coord_weight > 0.0:
            extra = np.maximum(term_hits - 1, 0)
            out *= np.where(term_hits >= 2, 1.0 + coord_weight * np.log1p(extra), 1.0)
        return out

    def cand_term_matrix(
        self,
        query: str,
        cand_pos: Sequence[int] | np.ndarray,
        *,
        k1: float = 1.2,
        b: float = 0.75,
        delta: float = 0.0,
        path_weight: float = 2.0,
    ) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
        """Per-candidate, per-query-term BM25F field contributions for active positions `cand_pos`.

        Returns `(q_terms, C_body, C_path, H, term_postings)`: `C_body[m, t]` / `C_path[m, t]` are
        exactly the body / path increments `scores_bm25f` adds for term `t` at `cand_pos[m]`, `H` the
        body-or-path hit mask, and `term_postings[t]` the term's full `(body, path)` postings. Each
        sorted posting is probed with `np.searchsorted`. `_bm25f_weighted(C_body, C_path, hits, ones)`
        reproduces `scores_bm25f(query)[cand_pos]` to 0 ULP (same terms, same body-then-path
        accumulation order, same coordination factor)."""
        cand = np.asarray(cand_pos, dtype=np.int64).reshape(-1)
        q_terms = self._bm25f_query_terms(query)
        m_rows, n_terms = int(cand.size), len(q_terms)
        c_body = np.zeros((m_rows, n_terms), dtype=np.float64)
        c_path = np.zeros((m_rows, n_terms), dtype=np.float64)
        hit_mask = np.zeros((m_rows, n_terms), dtype=bool)
        term_postings: list[tuple[np.ndarray, np.ndarray]] = []
        if not n_terms or self.n == 0:
            empty = np.zeros(0, dtype=np.int64)
            return q_terms, c_body, c_path, hit_mask, [(empty, empty) for _ in q_terms]
        self._ensure_path_index()
        body_norm, path_norm = self._bm25f_field_norms(b, cand)  # M candidate rows, never all N
        for ti, term in enumerate(q_terms):
            b_idx, p_idx, w_idf_body, w_idf_path = self._bm25f_term_weights(term)
            term_postings.append((b_idx, p_idx))
            for post, out_mat, w_idf, norm, scale in (
                (b_idx, c_body, w_idf_body, body_norm, 1.0),
                (p_idx, c_path, w_idf_path, path_norm, path_weight),
            ):
                if not post.size or not m_rows:
                    continue
                at = np.searchsorted(post, cand)
                hit = (at < post.size) & (post[np.minimum(at, post.size - 1)] == cand)
                rows = np.flatnonzero(hit)
                if rows.size:
                    out_mat[rows, ti] = self._bm25f_field_contrib(w_idf, norm[rows], scale, k1, delta)
                    hit_mask[rows, ti] = True
        return q_terms, c_body, c_path, hit_mask, term_postings

    def query_match_facts(
        self,
        query: str,
        positions: Sequence[int],
        *,
        max_zero_terms: int = 6,
        max_matched_per_pos: int | None = 8,
        safe_only: bool = False,
    ) -> tuple[tuple[str, ...], list[tuple[str, ...]]]:
        """Zero-disk factual index check: returns (zero_hit_query_terms, per_pos_matched_query_terms)."""
        self._ensure_path_index()
        pos_list = [int(p) for p in positions]
        pos_set = set(pos_list)
        matched_map: dict[int, list[str]] = {p: [] for p in pos_set}
        zero_hits: list[str] = []
        v = self.tokenizer_version
        safe_q = _scrub_secret_spans(query, version=v)
        for term in dict.fromkeys(tokenize_generic(safe_q, version=v)):
            if not _keep_query_term(term, v) or _secret_like(term, version=v):
                continue
            tid = self.lookup.get(term)
            b_idx = self.post_pos[self.off[tid]: self.off[tid + 1]] if tid is not None else np.zeros(0, dtype=np.int64)
            p_idx = self.path_postings.get(term, np.zeros(0, dtype=np.int64))
            if b_idx.size == 0 and p_idx.size == 0:
                if len(zero_hits) < max_zero_terms:
                    zero_hits.append(term)
                continue
            st = self._state_ref()
            if st is not None and safe_only:
                _ensure_cartography(st)
                if b_idx.size:
                    b_idx = b_idx[st._pos_safe_mask[b_idx]]
                if p_idx.size:
                    p_idx = p_idx[st._pos_safe_mask[p_idx]]
                if b_idx.size == 0 and p_idx.size == 0:
                    if len(zero_hits) < max_zero_terms:
                        zero_hits.append(term)
                    continue
            for p in pos_set:
                in_b = bool(b_idx.size and (idx_b := int(np.searchsorted(b_idx, p))) < b_idx.size and int(b_idx[idx_b]) == p)
                in_p = bool(p_idx.size and (idx_p := int(np.searchsorted(p_idx, p))) < p_idx.size and int(p_idx[idx_p]) == p)
                if in_b or in_p:
                    matched_map[p].append(term)
        if max_matched_per_pos is None:
            return tuple(zero_hits), [tuple(matched_map[p]) for p in pos_list]
        return tuple(zero_hits), [tuple(matched_map[p][:max_matched_per_pos]) for p in pos_list]

    def query_term_coverage(
        self,
        query: str,
        final_pos: Sequence[int],
        state: _EnginePinState,
        score_arr: np.ndarray | None = None,
        *,
        body_only: bool = False,
    ) -> tuple[
        dict[str, tuple[int, int]],
        dict[str, tuple[str, ...]],
        tuple[str, ...],
        tuple[dict[str, Any], ...],
    ]:
        """Project body/path postings onto safe sources without a document-frequency cutoff.

        `body_only` (tail_lift): a returned span covers a term only through its BODY postings (a
        filename hit never suppresses `uncovered`), and unshown `top_sources` are body holders outside
        the returned sources (a term held only by returned files lists no unshown source; a
        filename-only term points past the returned sources, and counts as covered when only returned
        sources hold it); the corpus count and `unjoined` (filename-only period hits) stay on body + path."""
        self._ensure_path_index(state)
        _ensure_cartography(state)
        final = np.asarray([int(p) for p in final_pos], dtype=np.int64)
        final_src = np.unique(state._pos_src_idx[final]) if final.size else np.zeros(0, dtype=np.int64)
        v = self.tokenizer_version
        terms = [
            t for t in dict.fromkeys(tokenize_generic(_scrub_secret_spans(query, version=v), version=v))
            if _keep_query_term(t, v) and not _secret_like(t, version=v)
        ]
        stats: dict[str, tuple[int, int, np.ndarray, set[int]]] = {}
        for term in terms:
            tid = self.lookup.get(term)
            b_idx = self.post_pos[self.off[tid]: self.off[tid + 1]] if tid is not None else np.zeros(0, dtype=np.int64)
            p_idx = self.path_postings.get(term, np.zeros(0, dtype=np.int64))
            if b_idx.size and p_idx.size:
                union = np.union1d(b_idx, p_idx)
            else:
                union = b_idx if b_idx.size else p_idx
            safe_union = union[state._pos_safe_mask[union]] if union.size else union
            corpus = int(np.unique(state._pos_src_idx[safe_union]).size) if safe_union.size else 0

            def in_final(arr: np.ndarray) -> np.ndarray:
                if not (final.size and arr.size):
                    return np.zeros(0, dtype=np.int64)
                indices = np.searchsorted(arr, final)
                valid = indices < arr.size
                valid &= arr[np.minimum(indices, arr.size - 1)] == final
                return final[valid]

            top = in_final(safe_union)  # body or path: `unjoined` keeps filename-only period hits
            shown = safe_union
            top_cover = top
            if body_only:
                body = b_idx[state._pos_safe_mask[b_idx]] if b_idx.size else np.zeros(0, dtype=np.int64)
                top_cover = in_final(body)
                # Unshown top_sources are body holders outside every returned source: a returned file
                # is never listed as its own unshown source, even when another of its spans holds the term.
                shown = body[~np.isin(state._pos_src_idx[body], final_src)]
                if not body.size:  # filename-only everywhere: point past the returned sources only
                    shown = safe_union[~np.isin(state._pos_src_idx[safe_union], final_src)]
                    if not shown.size:
                        top_cover = top  # only returned files hold it (in their names): nothing unshown
            in_top = int(np.unique(state._pos_src_idx[top_cover]).size) if top_cover.size else 0
            stats[term] = (corpus, in_top, shown, set(top.tolist()))
        ordered = sorted(
            terms,
            key=lambda t: (
                0 if stats[t][0] > 0 and stats[t][1] == 0 else 1,
                stats[t][0], t,
            ),
        )
        selected = ordered[:16]
        coverage = {t: (stats[t][0], stats[t][1]) for t in selected}

        def top_sources(term: str) -> tuple[str, ...]:
            positions = stats[term][2]
            if positions.size > 64:
                source_idx = state._pos_src_idx[positions]
                present = np.unique(source_idx)
                if score_arr is None:
                    ranked_sources = sorted(present.tolist(), key=lambda s: state._src_names[s])
                else:
                    maxima = np.full(len(state._src_names), -np.inf, dtype=np.float64)
                    np.maximum.at(maxima, source_idx, np.asarray(score_arr)[positions])
                    if present.size > 2:
                        top_idx = np.argpartition(-maxima[present], 1)[:2]
                        present = present[top_idx]
                    ranked_sources = sorted(
                        present.tolist(), key=lambda s: (-float(maxima[s]), state._src_names[s]),
                    )
                return tuple(state._src_names[int(s)] for s in ranked_sources[:2])
            if score_arr is not None and positions.size:
                ordered_pos = sorted(
                    positions.tolist(),
                    key=lambda p: (
                        -float(score_arr[p]), state._src_names[int(state._pos_src_idx[p])],
                        int(state.active_ids[p]),
                    ),
                )
            else:
                ordered_pos = sorted(
                    positions.tolist(),
                    key=lambda p: (state._src_names[int(state._pos_src_idx[p])], int(state.active_ids[p])),
                )
            out: list[str] = []
            for p in ordered_pos:
                sid = state._src_names[int(state._pos_src_idx[p])]
                if sid not in out:
                    out.append(sid)
                    if len(out) >= 2:
                        break
            return tuple(out)

        unshown = {
            t: srcs for t in selected
            if stats[t][0] > 0 and stats[t][1] == 0 and (srcs := top_sources(t))
        }
        unshown = dict(list(unshown.items())[:4])
        non_digit = {t for t in terms if not any(c.isdigit() for c in t)}
        unjoined: list[str] = []
        for term in terms:
            if not any(c.isdigit() for c in term) or not stats[term][3]:
                continue
            top_positions = stats[term][3]
            if top_positions and all(
                not any(p in stats[other][3] for other in non_digit)
                for p in top_positions
            ):
                unjoined.append(term)
        uncovered = tuple(
            {"term": t, "df": stats[t][0], "top_sources": top_sources(t)}
            for t in selected
            if stats[t][0] > 0 and stats[t][1] == 0
        )[:3]
        return coverage, unshown, tuple(unjoined), uncovered

    def uncovered_high_idf(
        self, query: str, covered_positions: set[int], *, max_terms: int = 3
    ) -> tuple[dict[str, Any], ...]:
        """Backward-compatible view of the uncapped safe-source query coverage projection."""
        state = self._state_ref()
        if self.n == 0 or max_terms <= 0 or state is None:
            return ()
        *_, uncovered = self.query_term_coverage(query, sorted(covered_positions), state)
        return uncovered[:max_terms]


_PROSE_CTRL_RE = re.compile(r"[\x00-\x1f\x7f\u2028\u2029\x85]")


def _esc_prose(text: str) -> str:
    """Escape control and line-separator characters before embedding source IDs in prose summaries."""
    return _PROSE_CTRL_RE.sub(lambda m: f"\\u{ord(m.group(0)):04x}", text)


_TERM_SHAPE = re.compile(r"[a-z][a-z_]{1,22}[a-z]")
# Credential custody lives in `atlas.chunk` (one implementation for build, maintain and query time);
# these names stay importable from the engine. Both default to the legacy v1 rules.
_secret_like = is_secret_like
_scrub_secret_spans = scrub_secret_spans


def _keep_query_term(term: str, version: int) -> bool:
    """A scoreable query term: 2+ chars, or (v2+) a bare 1-digit numeral."""
    return len(term) >= 2 or (version >= 2 and term.isdigit())


def _safe_clue_term(term: str, *, version: int = TOKENIZER_VERSION_CURRENT, min_len: int = 3) -> bool:
    """Hop-2 clue custody: >= `min_len` chars, at least one ASCII letter, never secret-like."""
    return len(term) >= min_len and any("a" <= c <= "z" for c in term) and not is_secret_like(term, version=version)


def _rare_reserve_terms(
    query: str, subqueries: Sequence[str] = (), version: int = TOKENIZER_VERSION_V1,
) -> list[str]:
    """Candidate terms for the tail_lift rare-term reserve: the whole query plus every requested
    subquery, secret-scrubbed, first-occurrence order, 2+ chars (never a bare 1-digit numeral)."""
    terms = (
        t for text in (query, *subqueries)
        for t in tokenize_generic(_scrub_secret_spans(text, version=version), version=version)
    )
    return [t for t in dict.fromkeys(terms) if len(t) >= 2 and not _secret_like(t, version=version)]


def _query_text_terms(texts: Iterable[str], version: int) -> set[str]:
    """Every scrubbed token of `texts` under `version` (Hop-2 clue / zero-overlap exclusion set)."""
    return {
        t for text in texts
        for t in tokenize_generic(_scrub_secret_spans(text, version=version), version=version)
    }


def _bm25f_weighted(
    c_body: np.ndarray, c_path: np.ndarray, hits: np.ndarray, w: np.ndarray, coord_weight: float = 0.15,
) -> np.ndarray:
    """Term-weighted BM25F rows from `_BinaryBM25.cand_term_matrix` columns: body then path per term,
    in query-term order, then the raw-hit coordination factor (`scores_bm25f` at w = ones)."""
    acc = np.zeros(c_body.shape[0], dtype=np.float64)
    for t in range(c_body.shape[1]):
        acc += c_body[:, t] * w[t]
        acc += c_path[:, t] * w[t]
    if coord_weight > 0.0:
        extra = np.maximum(hits - 1, 0)
        acc *= np.where(hits >= 2, 1.0 + coord_weight * np.log1p(extra), 1.0)
    return acc


def _secret_like_path(source_id: str, *, version: int = TOKENIZER_VERSION_V2) -> bool:
    """True only when a path segment carries an explicit credential shape (the shared v2 matcher, so
    code paths such as `src/auth/api_key_loader.py` or `sk_learn/metrics.py` stay visible). On a v3
    pin it is exactly `is_secret_path_v3`: withheld iff v3 ingest redacted any of the path
    (`keys/ab3d4ef6ghij.md`), so the raw `source_id` stays internal for custody and no pointer
    egresses what the encoder never saw, while dates, accession / ticket ids, SHAs and UUIDs stay visible."""
    if version >= TOKENIZER_VERSION_V3:
        return is_secret_path_v3(source_id)
    return any(has_secret_prefix_v2(seg) for seg in re.split(r"[/\\]+", source_id.lower()))


def _is_public_secret_path(source_id: str, version: int) -> bool:
    """Public-egress path custody for every lineage: the pin's own version rule OR the v3 rule.

    `_secret_like_path` stays version-specific; every public eligibility path (cartography masks,
    observed-only sources, census, siblings, SHA representatives, fusion) reads this union, so a
    v1/v2 pin never surfaces a path v3 ingest would withhold. Lexical tokenization is untouched.
    The union is version-independent and IS `snapshot.is_withheld_path`, the rule persistence uses
    to drop line digests and edit provenance, so serving and storage can never disagree."""
    return is_withheld_path(source_id)


def _safe_dense_stats(scores: np.ndarray, safe: np.ndarray) -> tuple[float, float] | None:
    """(mean, max(std, 1e-6)) of dense `scores` over custody-safe rows only; None if no row is safe.

    All-safe pins keep the exact full-array reductions (bit-identical to the unmasked statistics);
    withheld rows never shift the standardization of the rows that can egress."""
    if scores.size == 0 or not safe.any():
        return None
    vals = scores if safe.all() else scores[safe]
    return float(vals.mean()), max(float(vals.std()), 1e-6)


def _distinct_first(order: np.ndarray, groups: np.ndarray, m: int) -> np.ndarray:
    """First (best-ranked) position of each of the first `m` distinct groups in `order`."""
    order = np.asarray(order, dtype=np.int64)
    if not order.size:
        return order
    _, first = np.unique(groups[order], return_index=True)
    return order[np.sort(first)[:m]]


def _dense_sha_seed_positions(
    dense: np.ndarray, sha_group: np.ndarray, top_d: int
) -> tuple[np.ndarray, np.ndarray]:
    """Exact stable-argsort SHA representatives, with only the seed prefix fully sorted.

    A group's representative maximizes `(score, -active_position)`; NaN ranks below every
    numeric score, including -inf. The remaining representatives stay available for the
    source-capped window, which can select beyond the initial seed cutoff.
    """
    dense = np.asarray(dense)
    groups = np.asarray(sha_group, dtype=np.int64)
    n = dense.size
    empty = np.zeros(0, dtype=np.int64)
    if not n:
        return empty, empty
    positions = np.arange(n, dtype=np.int64)
    numeric = ~np.isnan(dense)
    rank_scores = np.where(numeric, dense, -np.inf)
    group_best = np.full(int(groups.max()) + 1, -np.inf, dtype=dense.dtype)
    np.maximum.at(group_best, groups, rank_scores)

    no_pos = np.iinfo(np.int64).max
    winners = np.full(group_best.size, no_pos, dtype=np.int64)
    tied = numeric & (dense == group_best[groups])
    np.minimum.at(winners, groups[tied], positions[tied])
    nan_fallback = ~numeric & (winners[groups] == no_pos)
    np.minimum.at(winners, groups[nan_fallback], positions[nan_fallback])
    reps = winners[winners != no_pos]

    rep_scores = np.where(np.isnan(dense[reps]), -np.inf, dense[reps])
    limit = min(max(int(top_d), 0), reps.size)

    def rank_order(candidates: np.ndarray) -> np.ndarray:
        scores = np.where(np.isnan(dense[candidates]), -np.inf, dense[candidates])
        nan_rank = np.isnan(dense[candidates]).astype(np.int8)
        return candidates[np.lexsort((candidates, nan_rank, -scores))]

    if limit == reps.size:
        ordered = rank_order(reps)
        return ordered, ordered
    if limit == 0:
        return empty, reps

    cutoff = np.partition(rep_scores, reps.size - limit)[reps.size - limit]
    strict = reps[rep_scores > cutoff]
    tied_reps = reps[rep_scores == cutoff]
    need = limit - strict.size
    regular = tied_reps[~np.isnan(dense[tied_reps])]
    nan_reps = tied_reps[np.isnan(dense[tied_reps])]
    regular_take = min(need, regular.size)
    chosen_regular = (
        np.partition(regular, regular_take - 1)[:regular_take]
        if 0 < regular_take < regular.size else regular[:regular_take]
    )
    nan_take = need - regular_take
    chosen_nan = (
        np.partition(nan_reps, nan_take - 1)[:nan_take]
        if 0 < nan_take < nan_reps.size else nan_reps[:nan_take]
    )
    top = rank_order(np.concatenate((strict, chosen_regular, chosen_nan)))
    selected = np.zeros(n, dtype=bool)
    selected[top] = True
    return top, np.concatenate((top, reps[~selected[reps]]))


def _dense_reserve_order(scores: np.ndarray, active_ids: np.ndarray) -> np.ndarray:
    """Exact legacy `(-score, unit_id)` order over `~(score < 2.2)`.

    The negated comparison deliberately retains NaN, which remains last under lexsort. Such a row
    cannot supply an eligible occurrence; any numeric eligible alias of its SHA group sorts first.
    """
    scores = np.asarray(scores)
    candidates = np.flatnonzero(~(scores < 2.2))
    return candidates[np.lexsort((np.asarray(active_ids)[candidates], -scores[candidates]))]


class _SlotLedger:
    """Per-attempt evidence admission state; ranking maps and policy stay in their lanes.

    `lexical_only` here means dense-blind (`zc is None`): no cosine state is ever built or read. A
    dense-blind tail_lift ledger marks tail redundancy by tokens instead of cosine: a candidate is
    redundant once an admitted unit shares its source with token Jaccard >= 0.50, or has the
    identical non-empty token set."""

    def __init__(
        self,
        state: _EnginePinState,
        cand: list[int],
        idx: dict[int, int],
        zc: np.ndarray | None,
        rc: np.ndarray | None,
        srcs: dict[int, str],
        grp: Callable[[int], int],
        token_overlap: Callable[[int, int], float],
        *,
        lexical_only: bool,
        tail_lift: bool,
        use_raw: bool,
        max_per_source: int | None,
    ) -> None:
        self.state = state
        self.cand = cand
        self.idx = idx
        self.zc = zc
        self.rc = rc
        self.srcs = srcs
        self.grp = grp
        self.token_overlap = token_overlap
        self.lexical_only = lexical_only
        self.tail_lift = tail_lift
        self.use_raw = use_raw
        self.max_per_source = max_per_source
        self.selected: list[int] = []
        self.chosen: set[int] = set()
        self.chosen_groups: set[int] = set()
        self.src_counts: Counter[str] = Counter()
        self.max_cos = np.full(len(cand), -1.0)
        self.tl_redundant: np.ndarray | None = None
        self.tl_norm: np.ndarray | None = None
        self.tl_tol = 0.0
        if tail_lift:
            self.tl_redundant = np.zeros(len(cand), dtype=bool)
            if not lexical_only:
                assert zc is not None
                self.tl_norm = np.linalg.norm(np.asarray(zc, dtype=np.float64), axis=1)
                self.tl_tol = 2.0 * (zc.shape[1] + 1) * float(np.finfo(zc.dtype).eps)
        self.cad21_active = False
        self.cad21_row: dict[int, int] = {}
        self.cad21_posts: list[tuple[np.ndarray, np.ndarray]] = []
        self.cad21_cov = np.zeros(0, dtype=np.int32)
        self.cad21_h = np.zeros((0, 0), dtype=np.int32)

    def configure_cad21(
        self,
        *,
        active: bool,
        row: dict[int, int],
        posts: list[tuple[np.ndarray, np.ndarray]],
        cov: np.ndarray,
        hits: np.ndarray,
    ) -> None:
        """Bind frozen Cad21 matrices; only their coverage state changes on admission."""
        self.cad21_active = active
        self.cad21_row = row
        self.cad21_posts = posts
        self.cad21_cov = cov
        self.cad21_h = hits

    def under_cap(self, u: int) -> bool:
        self.srcs.setdefault(u, self.state.pointers[u].source_id)
        return self.max_per_source is None or self.src_counts[self.srcs[u]] < self.max_per_source

    def _mark_tail_redundant(self, j: int, sims: np.ndarray) -> None:
        assert self.zc is not None and self.tl_redundant is not None and self.tl_norm is not None
        v = self.cand[j]
        band = _NEAR_DUP_COS - self.tl_tol * self.tl_norm * self.tl_norm[j]
        for i in np.flatnonzero(~self.tl_redundant & (sims >= band)).tolist():
            u = self.cand[i]
            if u in self.chosen or float(self.zc[i] @ self.zc[j]) < _NEAR_DUP_COS:
                continue
            if self.srcs[u] == self.srcs[v] or self.token_overlap(u, v) >= 1.0:
                self.tl_redundant[i] = True

    def _mark_lexical_redundant(self, u: int) -> None:
        assert self.tl_redundant is not None
        t_u = self.state.token_ids_for(u)
        if t_u is None or not t_u.size:
            return
        src_u = self.srcs[u]
        for i, v in enumerate(self.cand):
            if self.tl_redundant[i] or v in self.chosen:
                continue
            if self.srcs.setdefault(v, self.state.pointers[v].source_id) == src_u:
                if self.token_overlap(u, v) >= 0.50:
                    self.tl_redundant[i] = True
                continue
            t_v = self.state.token_ids_for(v)
            if t_v is not None and t_v.size == t_u.size and np.array_equal(t_v, t_u):
                self.tl_redundant[i] = True

    def _cad21_cover(self, u: int) -> None:
        """Per-query-term coverage after admitting `u`: its matrix row, else full postings."""
        r = self.cad21_row.get(u)
        if r is not None:
            self.cad21_cov[:] += self.cad21_h[r]
            return
        p = int(self.state.id_to_pos[u])
        for ti, (b_post, p_post) in enumerate(self.cad21_posts):
            if _sorted_contains(b_post, p) or _sorted_contains(p_post, p):
                self.cad21_cov[ti] += 1

    def take(self, u: int) -> None:
        """Admit an existing candidate and update every admission-only data structure."""
        self.selected.append(u)
        self.chosen.add(u)
        self.chosen_groups.add(self.grp(u))
        self.src_counts[self.srcs[u]] += 1
        if not self.lexical_only:
            assert self.zc is not None
            sims = self.zc @ self.zc[self.idx[u]]
            self.max_cos = np.maximum(self.max_cos, sims)
            if self.tl_redundant is not None:
                self._mark_tail_redundant(self.idx[u], sims)
        elif self.tl_redundant is not None:
            self._mark_lexical_redundant(u)
        if self.cad21_active:
            self._cad21_cover(u)

    def admit(self, u: int) -> None:
        """Admit an off-pool reserve/hop-2 unit, extending cosine arrays exactly once (dense-blind
        ledgers extend only the candidate list and the redundancy flags)."""
        self.srcs.setdefault(u, self.state.pointers[u].source_id)
        if self.lexical_only:
            if u not in self.idx:
                self.idx[u] = len(self.cand)
                self.cand.append(u)
                self.max_cos = np.append(self.max_cos, -1.0)
                if self.tl_redundant is not None:
                    self.tl_redundant = np.append(self.tl_redundant, False)
            self.take(u)
            return
        assert self.zc is not None
        if u not in self.idx:
            self.idx[u] = len(self.cand)
            self.cand.append(u)
            z = self.state.z_for(u)
            self.max_cos = np.append(
                self.max_cos,
                max((float(self.zc[self.idx[s]] @ z) for s in self.chosen), default=-1.0),
            )
            self.zc = np.vstack([self.zc, z[None, :]])
            self.rc = np.vstack([self.rc, self.state.raw_for(u)[None, :]]) if self.use_raw else self.zc
            if self.tl_redundant is not None:  # admitted at once, so never penalized itself
                assert self.tl_norm is not None
                self.tl_redundant = np.append(self.tl_redundant, False)
                self.tl_norm = np.append(
                    self.tl_norm, float(np.linalg.norm(np.asarray(z, dtype=np.float64)))
                )
        self.take(u)


_TIE_BAND = 0.98  # near-tie: within 2% of the best score
_BRIDGE_SLOTS, _BRIDGE_REL, _BRIDGE_DIFFUSED_REL = 2, 0.75, 0.50
_CLAUSE_SPLIT = re.compile(r"[;\n]")
_CLAUSE_WORD = re.compile(r"[^\W_]{2,}")


def _split_auto_facets(query: str) -> list[str]:
    """Guarded multi-clause auto-faceting: 2..6 `;`/newline clauses, active only when >= 2 clauses carry
    >= 2 alphanumeric words of length >= 2 (shorter fragments are dropped). [] = no split."""
    parts = [p.strip() for p in _CLAUSE_SPLIT.split(query)]
    parts = [p for p in parts if p]
    if not 2 <= len(parts) <= 6:
        return []
    valid = list(dict.fromkeys(p for p in parts if len(_CLAUSE_WORD.findall(p)) >= 2))
    return valid if len(valid) >= 2 else []


_CLAUSE_STOPS = {
    "the", "and", "for", "that", "with", "this", "from", "are", "was", "were", "will", "have",
    "has", "had", "not", "but", "can", "all", "any", "into", "over", "its", "their", "when",
    "where", "which", "what", "how", "why", "who", "than", "then", "does", "did", "about",
    "after", "before", "between", "under", "above", "while", "whether",
}
_NATURAL_COMPARISON = re.compile(r"(?:\s+(?i:versus|vs\.)\s+|\s+vs\s+)")
_NATURAL_SENTENCE_BREAK = re.compile(r"[.?]+(?=\s+)")
_NATURAL_PROTECTED = tuple(re.compile(pattern) for pattern in (
    r'(?:\b[rR]|(?<!\w))"[^"\n]*"|(?:\b[rR]|(?<!\w))\'(?:[^\'\n]|(?<=\w)\'(?=\w))*\'(?!\w)',
    r"https?://\S+?(?=[.,?!;:]+(?:\s|$)|\s|$)",
    r"(?:[A-Za-z]:\\|\.{0,2}/)[^\s.,?!;:]+(?:[./\\][^\s.,?!;:]+)*",
    r"\b[vV]?\d+(?:\.\d+)+\b",
    r"(?:\b[A-Za-z]{1,2}\.){2,}",
))


def _valid_clause(text: str) -> bool:
    return sum(word.lower() not in _CLAUSE_STOPS for word in _CLAUSE_WORD.findall(text)) >= 3


def _split_natural_subqueries(query: str) -> list[str]:
    """Split only explicit comparisons or protected multi-sentence boundaries, at most two clauses."""
    masked = query
    for pattern in _NATURAL_PROTECTED:
        masked = pattern.sub(lambda match: "x" * (match.end() - match.start()), masked)
    if len(query.split()) >= 6:
        match = _NATURAL_COMPARISON.search(masked)
        parts = [query[:match.start()].strip(), query[match.end():].strip()] if match is not None else []
        if (len(parts) == 2 and all(_valid_clause(part) for part in parts)
                and parts[0] != parts[1] and all(part != query for part in parts)):
            return parts
    if len(query.split()) < 12:
        return []
    clauses: list[str] = []
    start = 0
    for match in _NATURAL_SENTENCE_BREAK.finditer(masked):
        clause = query[start:match.end()].strip()
        if clause and clause not in clauses and _valid_clause(clause):
            clauses.append(clause)
        start = match.end()
    clause = query[start:].strip()
    if clause and clause not in clauses and _valid_clause(clause):
        clauses.append(clause)
    if len(clauses) < 2:
        return []
    result = clauses if len(clauses) == 2 else [clauses[0], " ".join(clauses[1:])]
    if result[0] == result[1] or any(part == query for part in result):
        return []
    return result


def _tie_pick(scores: Mapping[int, float], srcs: Mapping[int, str],
              mags: Mapping[int, float] | None = None, *, strict_mags: bool = False) -> int | None:
    """Highest score wins; among candidates within 2% of it (and, when `mags` is given, whose dense cosine
    satisfies |cos - top_cos| <= 2% * |top_cos|, since adjacent RRF ranks are always within 2%), the
    reverse-lexicographic source_id wins, then higher score, then lower unit id inside one source.
    Lexical-only selection sets `strict_mags`: raw BM25 score outranks RRF/path tie-breaking, and path
    order is consulted only after equal BM25 and RRF scores."""
    if not scores:
        return None
    if strict_mags and mags is not None:
        return max(scores, key=lambda u: (mags[u], scores[u], srcs[u], -u))
    top = max(scores, key=lambda u: (scores[u], -u))
    s0 = scores[top]
    m0 = mags[top] if mags is not None else 0.0
    band = [u for u, s in scores.items() if s >= _TIE_BAND * s0
            and (mags is None or abs(mags[u] - m0) <= (1.0 - _TIE_BAND) * abs(m0))]
    return max(band, key=lambda u: (srcs[u], scores[u], -u))


def _folder_of(source_id: str) -> str:
    return source_id.split("/", 1)[0] if "/" in source_id else "."


def _parent_dir(source_id: str) -> str:
    return source_id.rsplit("/", 1)[0] if "/" in source_id else ""


_REVISION_YEAR = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")
_REVISION_COMPARISON = re.compile(
    r"(?i)(?:\bvs\.?(?=\W|$)"
    r"|\b(?:compare|comparison|versus|year[ -]over[ -]year|yoy|prior|previous|"
    r"differ(?:s|ed|ent|ence|ences)?|trend|historical|evolve[ds]?|evolution)\b"
    r"|\bchang(?:e|es|ed)\s+(?:from|between)\b"
    r"|\bbetween\s+(?:editions|versions|years)\b"
    r"|\bover\s+time\b|\bacross\s+years\b)"
)
_REVISION_DATE = re.compile(r"(?<!\d)((?:19|20)\d{2})[-_](\d{2})[-_](\d{2})(?!\d)")
_REVISION_YEAR_IN_NAME = re.compile(r"(?<!\d)((?:19|20)\d{2})(?![-_]\d{2}[-_]\d{2})(?!\d)")
_PRELIMINARY = re.compile(r"(?i)(?:^|[/_.-])pre(?:liminary)?(?:[/_.-]|$)")


def _revision_veto(query: str, subqueries: Sequence[str]) -> bool:
    return any(
        _REVISION_YEAR.search(text) or _REVISION_COMPARISON.search(text)
        for text in [query, *subqueries]
    )


_MEMBER_PREVIOUS = re.compile(r"(?i)(?<=\.)previous\b")
_DOTTED_VERSION = re.compile(r"(?i)\bv?\d+(?:\.\d+){1,3}\b")


def _occurrence_sensitive(query: str, subqueries: Sequence[str]) -> bool:
    """Cross-turn exact-content twin suppression opt-out, from the REQUESTED query and explicit
    subqueries only (never inferred facets): the revision veto after stripping member-access
    `.previous` (`loop.previous` is an identifier, not comparison intent), or >= 2 distinct dotted
    version identifiers (leading `v` normalized away)."""
    texts = [query, *subqueries]
    stripped = [_MEMBER_PREVIOUS.sub("", t) for t in texts]
    if _revision_veto(stripped[0], stripped[1:]):
        return True
    versions = {m.group(0).lower().lstrip("v") for t in texts for m in _DOTTED_VERSION.finditer(t)}
    return len(versions) >= 2


def _revision_date(source_id: str) -> tuple[int, int, int]:
    """Valid full ISO dates win over bare years; malformed ISO dates never become periods."""
    base = source_id.rsplit("/", 1)[-1]
    for text in (base, source_id):
        for match in _REVISION_DATE.finditer(text):
            year, month, day = (int(match.group(i)) for i in (1, 2, 3))
            try:
                datetime.date(year, month, day)
            except ValueError:
                continue
            return year, month, day
    year_in_name = _REVISION_YEAR_IN_NAME.search(base) or _REVISION_YEAR_IN_NAME.search(source_id)
    return (int(year_in_name.group(1)), 0, 0) if year_in_name else (0, 0, 0)


def _revision_key(source_id: str) -> tuple[int, int, int, int, str]:
    year, month, day = _revision_date(source_id)
    return year, month, day, 0 if _PRELIMINARY.search(source_id) else 1, source_id


def _path_prefix(source_id: str) -> str:
    """Up to `_CENSUS_DEPTH` leading directory segments of a source_id ("." for root files)."""
    dirs = source_id.split("/")[:-1]
    return "/".join(dirs[:_CENSUS_DEPTH]) if dirs else "."


def _sibling_key(source_id: str) -> tuple[str, str]:
    return source_id.rsplit("/", 1)[-1], source_id


class _PathIndex:
    """Active source_ids of one pin grouped by path prefix, reverse-lexicographic by basename."""

    def __init__(self, state: _EnginePinState) -> None:
        act = np.asarray(state.active_ids, dtype=np.int64)
        if state.p_src is not None and act.size:
            names = [state.src_names[int(i)] for i in np.unique(np.asarray(state.p_src)[act])]
        else:
            names = sorted({state.pointers[int(u)].source_id for u in act})
        groups: dict[str, list[str]] = defaultdict(list)
        for sid in names:
            groups[_path_prefix(sid)].append(sid)
        self.by_prefix = {p: tuple(sorted(v, key=_sibling_key, reverse=True)) for p, v in groups.items()}


def _path_census(state: _EnginePinState, pool: Sequence[int]) -> tuple[tuple[str, int], ...]:
    """(prefix, distinct active sources) over the top-`_CENSUS_POOL` candidates, by (-count, prefix)."""
    seen: dict[str, set[str]] = defaultdict(set)
    for uid in list(pool)[:_CENSUS_POOL]:
        sid = state.pointers[int(uid)].source_id
        if not _is_public_secret_path(sid, int(state.tokenizer_version)):
            seen[_path_prefix(sid)].add(sid)
    return tuple(sorted(((p, len(s)) for p, s in seen.items()), key=lambda kv: (-kv[1], kv[0])))


def _coverage_honest(result: OrientationResult) -> OrientationResult:
    """Recompute LOW_CONFIDENCE / PARTIAL_FRONTIER from the FINAL result and append warnings plus
    the absence clause to the planner text (append-only, idempotent)."""
    warns = [w for w in dict.fromkeys(result.warnings) if w not in ("LOW_CONFIDENCE", "PARTIAL_FRONTIER")]
    dropped = float(result.funnel.dropped_mass_total)
    if result.sufficiency_score < _LOW_CONFIDENCE_BELOW or not result.pointers:
        warns.append("LOW_CONFIDENCE")
    if result.partial or dropped > 0.0:
        warns.append("PARTIAL_FRONTIER")
    text = result.orientation_text
    for w in warns:
        line = _WARNING_TEXT[w].format(dropped=dropped) if w in _WARNING_TEXT else w
        if line not in text:
            text = f"{text} {line}"
    if ABSENCE_CLAUSE not in text:
        text = f"{text} {ABSENCE_CLAUSE}"
    return replace(result, orientation_text=text, warnings=tuple(warns))


# Conservative host bytes of the non-array pin copies (dict slot at its lowest load, boxed key, read-only
# proxy; source gather plus the `np.unique` working set).
_PIN_BYTES_PER_IDF_TERM = 104
_PIN_BYTES_PER_DELTA_ROW = 256
_PIN_BYTES_PER_ACTIVE_ROW = 32


def _capture_engine_pin(snapshot: AtlasSnapshot) -> _EnginePinState:
    """Capture the exact latent providers used by orient as a CoW immutable pin.

    Backed by `snapshot.freeze()`, which marks every mutable column/posting container
    copy-on-write on the live snapshot. Raw rows are detached on access, and the private
    cold-cache z matrix is detached from every live-snapshot cache.
    """
    from atlas.gpu_guard import admit_host_ram_allocation

    with snapshot._lock:
        if freeze_bytes := snapshot._freeze_copy_bytes():
            # freeze() copies first; the refusal names the phase it would have opened (a warm pin or a cold gather).
            warm = snapshot._zcache is not None and snapshot._zcache[:2] == (snapshot.data_version, snapshot._n)
            phase = "immutable serving pin copy" if warm else "active-row serving view gather"
            admit_host_ram_allocation(freeze_bytes, f"{phase} (frozen view)")
        frozen = snapshot.freeze()
        n = int(frozen._n)
        _, _, active_view, z_view, id_to_pos_view = frozen._z_views()
        cache = snapshot._zcache
        # A warm live cache must be copied so the pin does not share cache ownership. Check before
        # the first copy; the host-used sample already includes the old pin during Reader.refresh().
        pin_copy_bytes = _pin_column_copy_bytes(active_view, np.int32, None if cache is None else cache[2])
        pin_copy_bytes += _pin_column_copy_bytes(id_to_pos_view, np.int32, None if cache is None else cache[4])
        q8 = getattr(frozen, "dense_storage", "fp32") == "int8"
        if q8:
            pin_copy_bytes += _pin_column_copy_bytes(z_view, np.int8, None if cache is None else cache[3])
            inv_view = frozen._z_inv_view()
            inv_cache = None if cache is None or len(cache) < 6 else cache[5]
            pin_copy_bytes += _pin_column_copy_bytes(inv_view, np.float32, inv_cache)
        elif not _is_readonly_f32_memmap(z_view) and not (
            z_view.flags.owndata
            and z_view.dtype == np.float32
            and (snapshot._zcache is None or snapshot._zcache[3] is not z_view)
        ):
            pin_copy_bytes += int(z_view.nbytes)
        # Copied by every pin, warm or cold: token CSR, centre, whitening, IDF; then the pin's own scratch
        # (one read-only proxy per delta row, the gathered + sorted source column of the active rows).
        pin_copy_bytes += (
            8 * (n + 1) + 4 * int(frozen._tok_off[n]) + 4 * int(frozen.mu_epoch.size)
            + (0 if frozen.whiten_w0 is None else 4 * int(frozen.whiten_w0.size))
            + max(sys.getsizeof(frozen.idf_epoch), 256 + _PIN_BYTES_PER_IDF_TERM * len(frozen.idf_epoch))
            + _PIN_BYTES_PER_DELTA_ROW * len(frozen._delta_adj) + _PIN_BYTES_PER_ACTIVE_ROW * int(active_view.size)
        )
        admit_host_ram_allocation(pin_copy_bytes, "immutable serving pin copy")
        # Membership columns follow the z policy: a warm pin copies the live cache's arrays, a cold pin
        # adopts the frozen view's private ones, so nothing reachable from the live snapshot aliases them.
        active_ids = _pin_column(active_view, np.int32, None if cache is None else cache[2])
        id_to_pos = _pin_column(id_to_pos_view, np.int32, None if cache is None else cache[4])
        active_set = _PinnedActive(active_ids, id_to_pos)
        z_q8 = z_inv = None
        if q8:
            z_q8 = _pin_column(z_view, np.int8, None if cache is None else cache[3])
            z_inv = _pin_column(
                frozen._z_inv_view(), np.float32, None if cache is None or len(cache) < 6 else cache[5],
            )
            z_matrix = Int8UnitRows(z_q8, z_inv)  # decoding view: never a full FP32 materialization
        elif _is_readonly_f32_memmap(z_view):
            # All rows active over an immutable read-only generation map: zero-copy (the view owns a
            # reference to the mapping; `_generation` pins the frozen snapshot for the pin's lifetime).
            # Tombstoned generations never reach here: `_z_views` gathers active positions instead.
            z_matrix = z_view
        elif (
            z_view.flags.owndata
            and z_view.dtype == np.float32
            and (snapshot._zcache is None or snapshot._zcache[3] is not z_view)
        ):
            z_matrix = z_view
            z_matrix.setflags(write=False)
        else:
            z_matrix = np.array(z_view, dtype=np.float32, copy=True)
            z_matrix.setflags(write=False)
        p_src = _ro_view(frozen._p_src[:n])

        sparse_signatures = _FrozenSparseSigs(frozen, active_set)
        postings = _FrozenPostings(frozen, active_set)
        delta = MappingProxyType({
            int(uid): MappingProxyType(row)
            for uid, row in frozen._delta_adj.items()
            if int(uid) in active_set
        })
        rows = _PinnedRows(
            active_set,
            _ro_view(frozen._adj_dst[:n]),
            _ro_view(frozen._adj_w[:n]),
            _ro_view(frozen._adj_len[:n]),
            delta,
        )

        mv_off = _ro_view(frozen._mv_off[: n + 1])
        used_mv = int(mv_off[-1]) if mv_off.size else 0
        mv_q = _ro_view(frozen._mvq[:used_mv])
        mv_s = _ro_view(frozen._mvs[:used_mv])
        pointers = _FrozenPointers(frozen, active_set)
        center = np.array(frozen.mu_epoch, dtype=np.float32, copy=True)
        center.setflags(write=False)
        whiten_w0 = None
        if frozen.whiten_w0 is not None:
            whiten_w0 = np.array(frozen.whiten_w0, dtype=np.float32, copy=True)
            whiten_w0.setflags(write=False)
        raw_x = _DeferredRawRows(frozen, n)
        tok_off = np.array(frozen._tok_off[: n + 1], dtype=np.int64, copy=True)
        tok_off.setflags(write=False)
        tok_tid = np.array(frozen._tok_tid[: int(frozen._tok_off[n])], dtype=np.int32, copy=True)
        tok_tid.setflags(write=False)

        return _EnginePinState(
            epoch_id=int(frozen.epoch_id),
            data_version=int(frozen.data_version),
            active_ids=active_ids,
            active_set=active_set,
            id_to_pos=id_to_pos,
            z_matrix=z_matrix,
            center=center,
            idf_epoch=MappingProxyType(dict(frozen.idf_epoch)),
            epoch_unit_count=int(frozen.epoch_unit_count),
            sparse_top_l=int(frozen.sparse_top_l),
            posting_df_cap=int(frozen.posting_df_cap),
            sparse_signatures=sparse_signatures,
            postings=postings,
            rows=rows,
            max_degree=int(frozen.max_degree),
            mv_off=mv_off,
            mv_q=mv_q,
            mv_s=mv_s,
            pointers=pointers,
            whiten_w0=whiten_w0,
            tok_off=tok_off,
            tok_tid=tok_tid,
            vocab=frozen._vocab,
            vocab_len=int(frozen._frozen_vocab_len),
            p_sha=_ro_view(frozen._p_sha[:n]),  # content digests: ranking / content-grouping ONLY
            p_src=p_src,
            src_names=frozen._src_names,
            raw_x=raw_x,
            n_active_sources=int(np.unique(p_src[active_ids]).size) if active_ids.size else 0,
            source_obs=MappingProxyType(frozen.source_census),
            tokenizer_version=int(frozen.tokenizer_version),
            loaded_manifest_sha256=str(getattr(snapshot, "_loaded_manifest_sha256", "")),
            snapshot_lineage_id=str(getattr(snapshot, "lineage_id", "")),
            generation_instance_id=str(getattr(snapshot, "generation_instance_id", "")),
            dense_loaded=bool(getattr(frozen, "dense_loaded", True)),
            dense_storage="int8" if q8 else "fp32",
            z_q8=z_q8,
            z_inv=z_inv,
            _generation=frozen,
        )


# ----------------------------------------------------------------------
# Tier 1: latent hop clue, two-hop merge, binding custody
# ----------------------------------------------------------------------


def clean_clue(text: str) -> str:
    """Single-line, whitespace-collapsed clue capped at `_MAX_CLUE_CHARS` characters."""
    return " ".join(str(text).split())[:_MAX_CLUE_CHARS]


def egress_clue(clue: str) -> str:
    """The clue as it may leave the engine (prose, `latent_clue`, `deep_meta["clue"]`): every lineage
    first applies the whole-text v3 redaction (multi-token shapes: spaced cards, `api_key = v`,
    `password: v`, PEM headers), then drops the terms the strictest (v3) rules call secret-like. The
    hop-2 lookup itself keeps the pin's own clue.

    Two passes: the first keeps line structure (PEM / YAML blocks); the second runs on the FULL,
    untruncated text after Unicode whitespace (`\\u00a0`, `\\u2009`, ...) is collapsed to ASCII
    spaces, so a shape separated by exotic whitespace is scrubbed before any later char cap."""
    norm = " ".join(redact_text_v3(clue).split())
    return " ".join(
        t for t in redact_text_v3(norm).split() if not is_secret_like(t, version=TOKENIZER_VERSION_V3)
    )


def _vocab_clue_egress(state: _EnginePinState, bm25: "_BinaryBM25", clue: str) -> str:
    """`egress_clue` for a clue built from pin vocabulary (signature / tail_lift Hop-2): v3+ pins only.

    v1/v2 pins never ran whole-source v3 assignment redaction, so a partial v2 scrub
    (`api_key: blue <word>`) can leave a trailing value word in the vocabulary that no term-level
    check recognises; their clue still drives the internal hop-2 lookup but never egresses."""
    if int(state.tokenizer_version) < TOKENIZER_VERSION_V3 or int(bm25.tokenizer_version) < TOKENIZER_VERSION_V3:
        return ""
    return egress_clue(clue)


def hop2_query(query: str, clue: str) -> str:
    """Whole-corpus hop-2 lookup text: the question plus the (latent or control) clue."""
    return f"{query}\n{clue.strip()}"


def signature_clue(
    state: _EnginePinState, pointers: Sequence[Pointer], query: str, *, n_terms: int = 12,
    subqueries: Sequence[str] = (), bm25: _BinaryBM25 | None = None,
) -> str:
    """Zero-LLM latent clue: the top `n_terms` rare-IDF sparse-signature terms aggregated over
    `pointers` (scrubbed `query` + `subqueries` tokens excluded), tie-broken by `(-weight, term)`.
    Seed pointers and independent witnesses both count only sources passing `_src_v3_safe_mask`.

    Provenance-gated: a legacy tokenizer-v1 pin returns "" (no clue, so no hop-2 encode). On v2+ every
    term must pass `_safe_clue_term` under the strictest (v3) secret rules, whatever the pin's lineage,
    before any weighting, sorting or truncation.

    On corpora of >= 20 active units, corpus-frequent boilerplate terms (live posting count above
    `max(12, 15% of active units)`) are skipped; while the live corpus is still >= 80% of the epoch,
    terms whose frozen epoch IDF implies DF above `max(12, 15% of epoch units)` are skipped too
    (catches capped postings without stale-IDF false drops after large withdrawals). If every
    candidate is skipped, the unfiltered terms are used instead."""
    tv = int(state.tokenizer_version)
    if tv < 2:
        return ""
    q_toks = _query_text_terms((query, *subqueries), tv)
    bm25 = bm25 if bm25 is not None else _BinaryBM25(state)
    src_v3_safe = _src_v3_safe_mask(state, bm25)  # also ensures cartography
    agg: Counter[str] = Counter()
    for p in pointers:
        uid = int(p.unit_id)
        pos = int(state.id_to_pos[uid]) if 0 <= uid < len(state.id_to_pos) else -1
        if pos < 0 or not src_v3_safe[int(state._pos_src_idx[pos])]:
            continue  # a v3-masked seed source never proposes clue terms
        for term, w in state.sparse_signatures[p.unit_id].items():
            if term not in q_toks and _safe_clue_term(term, version=TOKENIZER_VERSION_V3, min_len=3):
                agg[term] += float(w)
    if not agg:
        return ""
    independent: Counter[str] = Counter()
    for term, weight in agg.items():
        tid = bm25.lookup.get(term)
        if tid is None:
            continue
        postings = bm25.post_pos[int(bm25.off[tid]):int(bm25.off[tid + 1])]
        postings = postings[src_v3_safe[state._pos_src_idx[postings]]] if postings.size else postings
        if _independent_witnesses(state, bm25, postings) is not None:
            independent[term] = weight
    agg = independent
    if not agg:
        return ""
    n_act = state.n_active
    if n_act >= 20:
        df_cap = max(12, int(0.15 * n_act))
        n_ep = int(state.epoch_unit_count)
        # Uncapped epoch IDF catches high-DF boilerplate whose postings were capped per source, but
        # only while the epoch still describes the live corpus (same denominator on both sides).
        idf_floor = None
        if n_act >= 0.8 * n_ep:
            df_cap_epoch = max(12, int(0.15 * n_ep))
            idf_floor = math.log((n_ep + 1.0) / (df_cap_epoch + 1.0)) + 1.0
        kept = Counter({
            t: w for t, w in agg.items()
            if _posting_len(state.postings, t) <= df_cap
            and (idf_floor is None or state.idf_epoch.get(t, idf_floor + 1.0) >= idf_floor)
        })
        if kept:
            agg = kept
    top = sorted(agg.items(), key=lambda kv: (-kv[1], kv[0]))[: max(int(n_terms), 0)]
    return " ".join(t for t, _ in top)


def _encode_hop2_query(encoder: Encoder, text2: str) -> np.ndarray:
    """The ONE evidence-set Hop-2 query encode (tail_lift and signature routes share it)."""
    return encoder.encode_queries([text2])[0]


def _select_tail_lift_hop2_anchors(
    state: _EnginePinState, bm25: "_BinaryBM25", tl_seeds: Sequence[int], q_tok_set: set[str], sig_terms: int,
    *, max_df: int | None = None,
) -> list[tuple[float, int, str]]:
    """Rare bridge-anchor terms of the tail_lift Hop-2 seeds, ranked `(-bits, df, term)`.

    A term must come from a seed whose source passes `_src_v3_safe_mask` (masked seeds propose
    nothing), pass `_safe_clue_term` under v3 rules (whatever the pin's lineage) and be absent from
    `q_tok_set` BEFORE any ranking; it must have >= 2 distinct safe exact-SHA witnesses in >= 2 sources
    passing `_src_v3_safe_mask` (v3 path + legacy credential-source custody), and carry
    >= 2 bits of family-relative (or corpus) surprise. `max_df` (bridge_terms only) skips terms with
    more raw body postings before the witness check (a boilerplate cap)."""
    src_v3_safe = _src_v3_safe_mask(state, bm25)
    anchor_terms: list[tuple[float, int, str]] = []
    seen_anc: set[str] = set()
    n_safe_sources = max(int(np.count_nonzero(state._src_safe_mask)), 1)
    for su in tl_seeds:
        t_arr = state.token_ids_for(su)
        if t_arr is None:
            continue
        seed_pos = int(state.id_to_pos[su])
        seed_src = int(state._pos_src_idx[seed_pos])
        if not src_v3_safe[seed_src]:
            continue  # a v3-masked seed source never proposes anchor terms
        family_id = int(state._src_family_id[seed_src])
        family_size = int(state._family_safe_sizes[family_id])
        seed_anc: list[tuple[float, int, str]] = []
        for tid_i in t_arr.tolist():
            term_s = str(bm25.vocab[tid_i])
            if (term_s in seen_anc or term_s in q_tok_set
                    or not _safe_clue_term(term_s, version=TOKENIZER_VERSION_V3, min_len=3)):
                continue
            a, b = int(bm25.off[tid_i]), int(bm25.off[tid_i + 1])
            if max_df is not None and b - a > max_df:
                continue
            postings = bm25.post_pos[a:b]
            postings = postings[src_v3_safe[state._pos_src_idx[postings]]] if postings.size else postings
            safe_postings = _independent_witnesses(state, bm25, postings)
            if safe_postings is None:
                continue
            source_ids = np.unique(state._pos_src_idx[safe_postings])
            df_corpus = int(source_ids.size)
            df_family = int(np.count_nonzero(state._src_family_id[source_ids] == family_id))
            p_corpus = df_corpus / n_safe_sources
            if family_size >= 4:
                if df_family / family_size >= 0.40:
                    continue
                bits_br = -math.log2((df_family + 3.0 * p_corpus) / (family_size + 3.0))
            else:
                bits_br = -math.log2(max(p_corpus, 1e-9))
            if bits_br < 2.0:
                continue
            seed_anc.append((bits_br, df_corpus, term_s))
        seed_anc.sort(key=lambda x: (-x[0], x[1], x[2]))
        for bits_br, df_corpus, term_s in seed_anc[: max(2, int(sig_terms) // max(len(tl_seeds), 1))]:
            if term_s not in seen_anc:
                seen_anc.add(term_s)
                anchor_terms.append((bits_br, df_corpus, term_s))
    anchor_terms.sort(key=lambda x: (-x[0], x[1], x[2]))
    return anchor_terms


def _hop2_tail_lift_gate(
    state: _EnginePinState, bm25: "_BinaryBM25", tl_seeds: Sequence[int], q_tok_set: set[str],
    q2: int, sig_terms: int,
) -> str:
    """The tail_lift Hop-2 clue, or "" (then no Hop-2 encode runs): provenance-gated to tokenizer-v2
    pins, needs spare Hop-2 slots, seeds and clue terms."""
    if int(state.tokenizer_version) < 2 or int(q2) <= 0 or int(sig_terms) <= 0 or not tl_seeds:
        return ""
    anchors = _select_tail_lift_hop2_anchors(state, bm25, tl_seeds, q_tok_set, sig_terms)
    # Whole terms only, bounded by the clue cap (a long term is skipped, never cut mid-token).
    kept: list[str] = []
    used = 0
    for _, _, t in anchors[: max(int(sig_terms), 0)]:
        need = len(t) + (1 if kept else 0)
        if used + need <= _MAX_CLUE_CHARS:
            kept.append(t)
            used += need
    return clean_clue(" ".join(kept))


def _validate_bounded_rrf_options(
    *, lexical_only: bool, hybrid_bm25: bool, dense_weight: float | None, sig_2hop: bool,
    dedup_revisions: bool, tail_sources: int,
) -> None:
    """Fail closed on options `fusion_mode="bounded_rrf"` does not support (shared by `orient` and
    `_evidence_once`; entry-point-specific checks stay at their boundaries)."""
    if lexical_only:
        raise ValueError("fusion_mode='bounded_rrf' is incompatible with lexical_only=True")
    if not hybrid_bm25:
        raise ValueError("fusion_mode='bounded_rrf' requires hybrid_bm25=True")
    if dense_weight is not None:
        raise ValueError("dense_weight is not supported with fusion_mode='bounded_rrf'")
    if sig_2hop:
        raise ValueError("fusion_mode='bounded_rrf' is incompatible with sig_2hop=True")
    if dedup_revisions:
        raise ValueError("fusion_mode='bounded_rrf' is incompatible with dedup_revisions=True")
    if tail_sources > 0:
        raise ValueError("fusion_mode='bounded_rrf' is incompatible with tail_sources > 0")


_TAIL_LIFT_NEEDS_BM25F = "fusion_mode='tail_lift' with a dense lane requires hybrid_bm25=True (or lexical_only=True)"


def _normalize_orient_options(
    *, encoder: str | None, fusion_mode: str | list[str] | None, bounded_rrf: bool = False,
    tail_lift: bool = False, evidence_set: bool = False, hybrid_bm25: bool = False,
    folder_diversity: bool = False, lexical_only: bool = False, sig_2hop: bool = False,
    dedup_revisions: bool = False, tail_sources: int = 0, csr_tail: bool = False,
) -> tuple[str | None, str, bool, bool, bool]:
    """`(encoder, fusion_mode, evidence_set, hybrid_bm25, folder_diversity)` of one startup-parser
    declaration (CLI / dogfood CLI / MCP), or ValueError; each entry point maps the error itself."""
    if encoder is not None and type(encoder) is not str:
        raise ValueError(f"Unsupported encoder={encoder!r}; expected str or None")
    if isinstance(fusion_mode, list):
        if len(fusion_mode) > 1:
            raise ValueError(f"repeated/conflicting --fusion-mode declarations are forbidden: {fusion_mode!r}")
        if fusion_mode:
            fusion_mode = fusion_mode[0]
            if type(fusion_mode) is not str:
                raise ValueError(f"Unsupported fusion_mode={fusion_mode!r}; expected 'rrf', 'tail_lift', or 'bounded_rrf'")
        else:
            fusion_mode = None
    elif fusion_mode is not None and type(fusion_mode) is not str:
        raise ValueError(f"Unsupported fusion_mode={fusion_mode!r}; expected 'rrf', 'tail_lift', or 'bounded_rrf'")
    if fusion_mode not in (None, "rrf", "tail_lift", "bounded_rrf"):
        raise ValueError(f"Unsupported fusion_mode={fusion_mode!r}; expected 'rrf', 'tail_lift', or 'bounded_rrf'")
    if bounded_rrf and tail_lift:
        raise ValueError("--bounded-rrf conflicts with --tail-lift")
    for on, mode in ((bounded_rrf, "bounded_rrf"), (tail_lift, "tail_lift")):
        if on:  # shorthand = --evidence-set --hybrid-bm25 --folder-diversity --fusion-mode <mode>
            if fusion_mode not in (None, mode):
                raise ValueError(f"--{mode.replace('_', '-')} conflicts with --fusion-mode {fusion_mode}")
            fusion_mode, evidence_set, hybrid_bm25, folder_diversity = mode, True, True, True
    fusion_mode = fusion_mode or "rrf"
    if tail_sources < 0:
        raise ValueError("tail_sources (--tail-sources) must be >= 0")
    if fusion_mode == "bounded_rrf":
        if not evidence_set:
            raise ValueError("fusion_mode='bounded_rrf' requires evidence_set=True")
        _validate_bounded_rrf_options(
            lexical_only=lexical_only, hybrid_bm25=hybrid_bm25, dense_weight=None, sig_2hop=sig_2hop,
            dedup_revisions=dedup_revisions, tail_sources=tail_sources,
        )
        if csr_tail:
            raise ValueError("fusion_mode='bounded_rrf' is incompatible with csr_tail=True")
    if fusion_mode == "tail_lift" and not evidence_set:
        raise ValueError("fusion_mode='tail_lift' requires evidence_set=True")
    if fusion_mode == "tail_lift" and not lexical_only and not hybrid_bm25:
        raise ValueError(_TAIL_LIFT_NEEDS_BM25F)
    if lexical_only and not evidence_set:
        raise ValueError("lexical_only=True (--bm25-only) requires evidence_set=True")
    if lexical_only and sig_2hop and fusion_mode != "tail_lift":
        raise ValueError("lexical_only=True (--bm25-only) cannot combine with sig_2hop outside fusion_mode='tail_lift'")
    if dedup_revisions and not evidence_set:
        raise ValueError("dedup_revisions=True requires evidence_set=True")
    return ("hash" if encoder == "hashing" else encoder), fusion_mode, evidence_set, hybrid_bm25, folder_diversity


def _manifest_identity(atlas_dir: str | Path) -> tuple[int, int, str, str, str, int]:
    """(epoch_id, data_version, encoder_id, manifest token, lineage_id, tokenizer_version) from ONE
    manifest read; the format/tokenizer pair is validated fail-closed (ValueError)."""
    raw = (Path(atlas_dir) / "manifest.json").read_bytes()
    meta = json.loads(raw.decode("utf-8"))
    _fmt, tokenizer_version = validate_manifest_format_and_tokenizer(meta)
    return (
        int(meta["epoch_id"]),
        int(meta["data_version"]),
        str(meta.get("encoder_id", "")),
        _manifest_token_from_bytes(raw),
        str(meta.get("lineage_id", "")),
        int(tokenizer_version),
    )


def _same_generation(disk_token: str | None, base: str | None) -> bool:
    """Same committed generation iff the exact manifest-bytes tokens match (format-v1 and
    format-v2 alike): any manifest edit, metadata-only included, is a new generation."""
    return bool(disk_token) and bool(base) and disk_token == base


def _tier0_disk_matches(
    tier0_dir: str | Path, tier0: tuple[int, int], expected_base: str | None, expected_tokenizer_version: int,
) -> bool:
    """True iff `tier0_dir/manifest.json` matches `(epoch_id, data_version)`, the exact unified
    manifest token captured at sync start (catches in-place rebuilds & refreshes), AND the
    snapshot's lexical tokenizer version."""
    try:
        ep, dv, _enc, token, _lineage, disk_tv = _manifest_identity(tier0_dir)
    except (OSError, ValueError, KeyError, TypeError):
        return False
    return (
        (ep, dv) == tier0 and expected_base is not None and token == expected_base
        and disk_tv == int(expected_tokenizer_version)
    )


def _cap_per_source(sources: Iterable[str], limit: int, max_per_source: int) -> list[int]:
    """Two-pass source cap over a priority-ordered (lazy) source stream: indices (ascending) of
    the first `limit` items whose source has < max_per_source picks, backfilled from over-cap
    items only if still short. Stops consuming `sources` once `limit` picks are made."""
    counts: Counter[str] = Counter()
    picked: list[int] = []
    skipped: list[int] = []
    if limit <= 0:
        return picked
    for i, src in enumerate(sources):
        if counts[src] < max_per_source:
            counts[src] += 1
            picked.append(i)
            if len(picked) >= limit:
                break
        else:
            skipped.append(i)
    picked += skipped[: limit - len(picked)]
    return sorted(picked)


def _source_capped_dense_positions(
    dense: np.ndarray, src_pos: np.ndarray, n_src: int, top_m: int, per_source_cap: int
) -> np.ndarray:
    """Exact source-capped dense positions without sorting the full active corpus.

    Within a source, ties choose the lowest active position; the final cutoff orders by (-score, position).
    The top_m-th per-source maximum T is a safe positive-score prefilter. Linear partitions retain at most
    min(cap, top_m) winners per source, and the final lexsort sees at most top_m rows."""
    dense = np.asarray(dense)
    top_m, cap = int(top_m), int(per_source_cap)
    if top_m <= 0 or cap <= 0 or not dense.size:
        return np.zeros(0, dtype=np.int64)

    def top_by_score_position(candidates: np.ndarray, values: np.ndarray, limit: int) -> np.ndarray:
        if candidates.size <= limit:
            return candidates
        idx = candidates.size - limit
        cutoff = np.partition(values, idx)[idx]
        strict = candidates[values > cutoff]
        tied = candidates[values == cutoff]
        need = limit - strict.size
        smallest_ties = np.partition(tied, need - 1)[:need]
        return np.concatenate((strict, smallest_ties))

    pos = np.flatnonzero(dense > 0)
    if not pos.size:
        return pos.astype(np.int64)
    src = np.asarray(src_pos)[pos].astype(np.int64, copy=False)  # gather sparse positives before widening
    scores = dense[pos].astype(np.float64)
    best = np.full(max(int(n_src), int(src.max()) + 1), -np.inf, dtype=np.float64)
    np.maximum.at(best, src, scores)
    present = best[np.isfinite(best)]
    if present.size > top_m:
        thresh = np.partition(present, present.size - top_m)[present.size - top_m]
        keep = scores >= thresh
        pos, src, scores = pos[keep], src[keep], scores[keep]

    eff_cap = min(cap, top_m)
    no_pos = np.iinfo(np.int64).max
    if eff_cap == 1:
        # One exact O(n) reduction: source max, then lowest position attaining that max (and >= T).
        tied = scores == best[src]
        winners = np.full(best.size, no_pos, dtype=np.int64)
        np.minimum.at(winners, src[tied], pos[tied])
        cand = winners[np.isfinite(best) & (winners != no_pos)]
    else:
        # Group once, then partition each source directly to its best eff_cap by (-score, position).
        groups: dict[int, list[int]] = {}
        for p, s in zip(pos, src):
            groups.setdefault(int(s), []).append(int(p))
        chunks = []
        for members in groups.values():
            group = np.asarray(members, dtype=np.int64)
            group_scores = dense[group].astype(np.float64)
            chunks.append(top_by_score_position(group, group_scores, eff_cap))
        cand = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.int64)
    cand = top_by_score_position(cand, dense[cand].astype(np.float64), top_m)
    return cand[np.lexsort((cand, -dense[cand]))].astype(np.int64)


def _ensure_cartography(state: _EnginePinState) -> None:
    """Precompute lightweight, read-only source/family/line arrays for one immutable pin.

    The one place a cold pin's cartography is built, so its host-RAM admission covers every caller; a refusal
    raises before anything is allocated and leaves the pin cold (the next call asks again)."""
    if state._pos_src_idx is not None:
        return
    with state._carto_lock:
        if state._pos_src_idx is not None:
            return
        _admit_lazy_build(_cartography_peak_bytes(state), "source cartography build")
        if state.p_src is not None:
            old_pos = np.asarray(state.p_src[state.active_ids], dtype=np.int64)
            source_names = state.src_names
        else:
            lookup: dict[str, int] = {}
            old_pos = np.fromiter(
                (lookup.setdefault(state.pointers[int(u)].source_id, len(lookup)) for u in state.active_ids),
                dtype=np.int64, count=state.n_active,
            )
            source_names = tuple(lookup)
        active_old = np.unique(old_pos)
        names = tuple(str(source_names[int(i)]) for i in active_old)
        remap = {int(old): new for new, old in enumerate(active_old.tolist())}
        pos_src = np.fromiter((remap[int(i)] for i in old_pos), dtype=np.int32, count=state.n_active)
        tv = int(state.tokenizer_version)
        src_safe = np.asarray([not _is_public_secret_path(sid, tv) for sid in names], dtype=bool)
        pos_safe = src_safe[pos_src] if pos_src.size else np.zeros(0, dtype=bool)
        family_ids: dict[str, int] = {}
        src_family = np.fromiter(
            (family_ids.setdefault(_parent_dir(sid), len(family_ids)) for sid in names),
            dtype=np.int32, count=len(names),
        )
        family_safe = np.bincount(
            src_family[src_safe], minlength=len(family_ids),
        ).astype(np.int32, copy=False)
        src_max_line = np.zeros(len(names), dtype=np.int32)
        pos_line_start = np.zeros(state.n_active, dtype=np.int32)
        pos_line_end = np.zeros(state.n_active, dtype=np.int32)
        for pos, uid_value in enumerate(state.active_ids):
            ptr = state.pointers[int(uid_value)]
            if isinstance(ptr, DerivedPointer):  # derived units have no raw line coordinates
                continue
            ls = int(ptr.line_start) if ptr.line_start is not None else 0
            le = int(ptr.line_end) if ptr.line_end is not None else 0
            if ls > 0 and le > 0 and le >= ls:
                pos_line_start[pos] = ls
                pos_line_end[pos] = le
            if ptr.line_end is not None:
                src_idx = int(pos_src[pos])
                src_max_line[src_idx] = max(int(src_max_line[src_idx]), int(ptr.line_end))
        folder_counts: Counter[str] = Counter()
        for sid, safe in zip(names, src_safe):
            if safe:
                folder_counts[_folder_of(sid)] += 1
        top_folders = tuple(sorted(folder_counts.items(), key=lambda item: (-item[1], item[0])))
        # O(N) source -> active-position CSR (stable sort keeps positions ascending per source).
        src_pos_idx = np.argsort(pos_src, kind="stable").astype(np.int64, copy=False)
        src_pos_off = np.zeros(len(names) + 1, dtype=np.int64)
        if pos_src.size:
            np.cumsum(np.bincount(pos_src, minlength=len(names)), out=src_pos_off[1:])
        indexed_names = set(names)
        n_observed = int(src_safe.sum()) + sum(
            1 for sid in state.source_obs if sid not in indexed_names and not _is_public_secret_path(sid, tv)
        )
        for array in (pos_src, src_safe, pos_safe, src_family, family_safe, src_max_line,
                      pos_line_start, pos_line_end, src_pos_idx, src_pos_off):
            array.setflags(write=False)
        object.__setattr__(state, "_src_names", names)
        object.__setattr__(state, "_src_safe_mask", src_safe)
        object.__setattr__(state, "_pos_safe_mask", pos_safe)
        object.__setattr__(state, "_src_family_id", src_family)
        object.__setattr__(state, "_family_safe_sizes", family_safe)
        object.__setattr__(state, "_src_max_line", src_max_line)
        object.__setattr__(state, "_pos_line_start", pos_line_start)
        object.__setattr__(state, "_pos_line_end", pos_line_end)
        object.__setattr__(state, "_top_safe_folders", top_folders)
        object.__setattr__(state, "_src_pos_off", src_pos_off)
        object.__setattr__(state, "_src_pos_idx", src_pos_idx)
        object.__setattr__(state, "_n_observed_safe", n_observed)
        # Publish the initialization-complete sentinel only after every dependent field is ready.
        object.__setattr__(state, "_pos_src_idx", pos_src)


def _src_content_ids(state: _EnginePinState) -> np.ndarray:
    """Interned content identity per cartography source: census SHA-256 of the whole file, else the
    source path (missing digest). Built once per (pin, census object); read-only."""
    cached = state._src_content_cache
    obs = state.source_obs
    if cached is not None and cached[0] is obs:
        return cached[1]
    ids: dict[str, int] = {}
    out = np.zeros(len(state._src_names), dtype=np.int64)
    for i, sid in enumerate(state._src_names):
        entry = obs.get(sid)
        content_sha = str(entry.get("content_sha256", "") or "") if entry is not None else ""
        out[i] = ids.setdefault(f"content:{content_sha}" if content_sha else f"source:{sid}", len(ids))
    out.setflags(write=False)
    object.__setattr__(state, "_src_content_cache", (obs, out))
    return out


def _joint_pair_exists(content: np.ndarray, groups: np.ndarray) -> bool:
    """True iff some pair `i, j` differs on BOTH axes (`content[i] != content[j]` and
    `groups[i] != groups[j]`). Exact and vectorized: against row 0, a row differing on both is a
    pair; otherwise every row shares row 0's content or group, and one row of each kind (other
    content with group 0, other group with content 0) is a pair. So the joint criterion equals
    ">= 2 contents AND >= 2 groups"."""
    if content.size < 2:
        return False
    dc, dg = content != content[0], groups != groups[0]
    return bool(np.any(dc & dg) or (np.any(dc) and np.any(dg)))


def _independent_witnesses(
    state: _EnginePinState, bm25: _BinaryBM25, postings: Sequence[int] | np.ndarray,
) -> np.ndarray | None:
    """Safe active body postings with independent content and span provenance, else None.

    Independent = two postings that differ JOINTLY on content identity (census SHA-256 of the whole
    file, else the source path when the digest is unknown; interned per source once per pin) AND
    exact-SHA span group (`_joint_pair_exists`). Two source paths are insufficient when census
    SHA-256 proves they are whole-file mirrors. O(postings) numpy, no Python loop. Path postings
    never enter this predicate; callers supply only `_BinaryBM25.post_pos` slices.
    """
    _ensure_cartography(state)
    pos = np.asarray(postings, dtype=np.int64)
    if pos.size:
        pos = pos[(pos >= 0) & (pos < state.n_active)]
        pos = pos[state._pos_safe_mask[pos]]
    if pos.size < 2:
        return None
    content = _src_content_ids(state)[state._pos_src_idx[pos]]
    return pos if _joint_pair_exists(content, bm25.sha_group[pos]) else None


def _src_lex_rank(state: _EnginePinState) -> np.ndarray:
    """Lexicographic rank of every cartography source name (cached read-only on the pin): integer
    comparisons of it order exactly like the source_id strings."""
    _ensure_cartography(state)
    cached = state._src_lex_rank
    if cached is None:
        order = sorted(range(len(state._src_names)), key=state._src_names.__getitem__)
        cached = np.empty(len(order), dtype=np.int64)
        cached[np.asarray(order, dtype=np.int64)] = np.arange(len(order), dtype=np.int64)
        cached.setflags(write=False)
        object.__setattr__(state, "_src_lex_rank", cached)
    return cached


def _alias_lane_positions(
    scores: np.ndarray,
    sha_group: np.ndarray,
    active_ids: np.ndarray,
    pos_src: np.ndarray,
    src_rank: np.ndarray,
    safe_mask: np.ndarray,
    pool: int,
    max_per_source: int | None,
) -> np.ndarray:
    """One tail_lift facet lane: the emitted safe alias position of each kept exact-SHA group, in rank
    order, without sorting the corpus.

    Over safe positive positions each group keeps two keys: its rank key `(-max score, lowest uid
    attaining it)` and its emitted alias, the member maximizing `(score, source_id, -uid)`. With
    `max_per_source = C`, each alias source keeps only its best C groups; then the global best
    `pool` groups are kept (linear partitions; ties at a cutoff go to the smaller rank uid) and only
    those are sorted. When fewer than `pool` groups survive the cap, the best over-cap groups refill
    the lane AFTER every capped group, so one long source never displaces another source's hit.
    `C = None` reproduces the uncapped lane (first `pool` distinct groups in `(-score, uid)` order)."""
    empty = np.zeros(0, dtype=np.int64)
    scores = np.asarray(scores)
    hit = np.flatnonzero(np.asarray(safe_mask, dtype=bool) & (scores > 0.0))
    if not hit.size or pool <= 0:
        return empty
    g_hit = np.asarray(sha_group, dtype=np.int64)[hit]
    n_groups = int(g_hit.max()) + 1
    sc = scores[hit].astype(np.float64)
    big = np.iinfo(np.int64).max
    gmax = np.full(n_groups, -np.inf, dtype=np.float64)
    np.maximum.at(gmax, g_hit, sc)
    tied = sc == gmax[g_hit]
    t_pos, t_g = hit[tied], g_hit[tied]
    t_uid = np.asarray(active_ids, dtype=np.int64)[t_pos]
    rank_uid = np.full(n_groups, big, dtype=np.int64)
    np.minimum.at(rank_uid, t_g, t_uid)
    t_sr = np.asarray(src_rank, dtype=np.int64)[np.asarray(pos_src, dtype=np.int64)[t_pos]]
    best_sr = np.full(n_groups, -1, dtype=np.int64)
    np.maximum.at(best_sr, t_g, t_sr)
    top_src = t_sr == best_sr[t_g]
    alias_uid = np.full(n_groups, big, dtype=np.int64)
    np.minimum.at(alias_uid, t_g[top_src], t_uid[top_src])
    is_alias = top_src & (t_uid == alias_uid[t_g])
    alias_pos = np.full(n_groups, -1, dtype=np.int64)
    alias_pos[t_g[is_alias]] = t_pos[is_alias]
    groups = np.flatnonzero(rank_uid != big)
    gm, ru = gmax[groups], rank_uid[groups]
    asrc = np.asarray(pos_src, dtype=np.int64)[alias_pos[groups]]

    def best(idx: np.ndarray, limit: int) -> np.ndarray:
        """The `limit` best of `idx` by `(-gm, ru)`, unordered (strict winners + smallest-uid ties)."""
        if idx.size <= limit:
            return idx
        vals = gm[idx]
        cut = np.partition(vals, idx.size - limit)[idx.size - limit]
        strict = idx[vals > cut]
        ties = idx[vals == cut]
        need = limit - strict.size
        if need < ties.size:
            ties = ties[np.argpartition(ru[ties], need - 1)[:need]]
        return np.concatenate((strict, ties))

    def ranked(idx: np.ndarray) -> np.ndarray:
        return idx[np.lexsort((ru[idx], -gm[idx]))]

    every = np.arange(groups.size, dtype=np.int64)
    if max_per_source is None:
        keep = ranked(best(every, pool))
    else:
        cap = max(int(max_per_source), 1)
        cand = every
        src_best = np.full(int(asrc.max()) + 1, -np.inf, dtype=np.float64)
        np.maximum.at(src_best, asrc, gm)
        present = src_best[np.isfinite(src_best)]
        if present.size > pool:
            # >= pool sources each hold a group scoring >= T: no group below T can be kept.
            thresh = np.partition(present, present.size - pool)[present.size - pool]
            cand = every[gm >= thresh]
        if cap == 1:
            c_src = asrc[cand]
            s_max = np.full(src_best.size, -np.inf, dtype=np.float64)
            np.maximum.at(s_max, c_src, gm[cand])
            at_max = gm[cand] == s_max[c_src]
            s_uid = np.full(src_best.size, big, dtype=np.int64)
            np.minimum.at(s_uid, c_src[at_max], ru[cand][at_max])
            capped = cand[at_max & (ru[cand] == s_uid[c_src])]
        else:
            by_src: dict[int, list[int]] = {}
            for i, src_i in zip(cand.tolist(), asrc[cand].tolist()):
                by_src.setdefault(src_i, []).append(i)
            chunks = [best(np.asarray(m, dtype=np.int64), cap) for m in by_src.values()]
            capped = np.concatenate(chunks) if chunks else empty
        keep = ranked(best(capped, pool))
        if keep.size < pool and keep.size < groups.size:
            taken = np.zeros(groups.size, dtype=bool)
            taken[keep] = True
            keep = np.concatenate((keep, ranked(best(every[~taken], pool - keep.size))))
    return alias_pos[groups[keep]]


def _hop2_has_candidate(positions: np.ndarray, vetoed: Callable[[int], bool]) -> bool:
    """True iff some position survives the Hop-2 seed-overlap veto (stops at the first survivor)."""
    return any(not vetoed(int(p)) for p in positions)


def _tail_lift_revision_veto(query: str, subqueries: Sequence[str]) -> bool:
    """tail_lift's blanket revision-collapse veto: an explicit comparison, or >= 2 distinct years.
    A single requested period is handled per pair by the matched-query-term disagreement veto."""
    texts = [query, *subqueries]
    if any(_REVISION_COMPARISON.search(text) for text in texts):
        return True
    return len({m.group(0) for text in texts for m in _REVISION_YEAR.finditer(text)}) >= 2


_SOURCE_PIECE_SPLIT = re.compile(r"[_\-./\s]+")
_BRIDGE_TERMS_MAX = 8
_ADDS_MAX = 6


def _egress_safe_term(term: str) -> bool:
    """A term that may leave the engine on any lineage: strictest (v3) secret rules + egress redaction."""
    return not is_secret_like(term, version=TOKENIZER_VERSION_V3) and egress_clue(term) == term


_CRED_KEY_RE_V3 = re.compile(_ASSIGN_KEY_V3, re.IGNORECASE)  # the v3 assignment scrubber's own key rule


def _src_v3_safe_mask(state: _EnginePinState, bm25: "_BinaryBM25") -> np.ndarray:
    """Per cartography source: may witness a Hop-2 / bridge term under v3 custody.

    v3+ pins reuse `_src_safe_mask` (v3 path custody; ingest already redacted credential values).
    v1/v2 pins never ran whole-source v3 assignment redaction, and their sorted-unique token sets
    cannot locate a value next to its key, so a source is safe only if its path passes
    `_secret_like_path(..., version=3)` AND no body posting of it holds a credential-key token (a
    vocabulary term `t` for which the v3 scrubber's key rule `_ASSIGN_KEY_V3` matches `t + ":"`:
    `password`, `client_secret`, `api_key`, ...), and it does not hold both hyphen-split pieces of an
    `api-key...` key (`api` / `<x>_api` AND a `key...` token). Cost: a v1/v2 source that merely
    mentions `password` (or both `api` and `key`) never witnesses. Known OPEN gap (v2 pins): wherever
    the v2 scrubber deletes the key itself -- a glued key (`apikeyprod:`, `api-keysecret:`) or an
    `api_key` assignment it removes with only the FIRST value token (`api_key: blue <word>`,
    `api_key = "blue <word>"`) -- no key token is left to screen on, so a trailing value word can
    survive. Hence every vocabulary egress (neighborhood prose terms, `pointer_terms`, bridge terms,
    adds) is v3+ only; on v1/v2 pins this mask only screens internal Hop-2 seeding. Cached read-only
    on the pin, like `_src_lex_rank`."""
    _ensure_cartography(state)
    if int(state.tokenizer_version) >= TOKENIZER_VERSION_V3:
        return state._src_safe_mask
    mask = state._src_v3_safe
    if mask is None:
        mask = np.fromiter(
            (not _secret_like_path(sid, version=TOKENIZER_VERSION_V3) for sid in state._src_names),
            dtype=bool, count=len(state._src_names),
        )
        # Legacy tokenizers cut `api-key...` at the hyphen into `api` (or `<x>_api`) + `key...`, so a
        # source holding BOTH pieces is masked as if it held the joined key.
        has_left = np.zeros(len(mask), dtype=bool)
        has_right = np.zeros(len(mask), dtype=bool)
        for term, tid in bm25.lookup.items():
            whole = _CRED_KEY_RE_V3.search(f"{term}:") is not None
            left = term == "api" or term.endswith("_api")
            right = term.startswith("key")
            if not (whole or left or right):
                continue
            post = np.asarray(bm25.post_pos[int(bm25.off[tid]):int(bm25.off[tid + 1])], dtype=np.int64)
            srcs = state._pos_src_idx[post[(post >= 0) & (post < state.n_active)]]
            if whole:
                mask[srcs] = False
            if left:
                has_left[srcs] = True
            if right:
                has_right[srcs] = True
        mask &= ~(has_left & has_right)
        mask &= state._src_safe_mask  # never wider than the pin's public path custody
        mask.setflags(write=False)
        object.__setattr__(state, "_src_v3_safe", mask)
    return mask


def _bridge_facts(
    state: _EnginePinState, bm25: "_BinaryBM25", result: OrientationResult, *, query_text: str,
) -> OrientationResult:
    """`bridge_terms` + `pointer_adds` for the final pointer order of one accepted pin (zero raw reads).

    Every count and witness here runs under v3 path custody (`_secret_like_path(..., version=3)`),
    whatever the pin's own lineage: a credential-bearing path never enters `df_src`, `n_new_src`, or
    the independent-witness check.

    v3+ pins only: v1/v2 pins never ran whole-source v3 assignment redaction at ingest, so their
    vocabulary may hold unredacted `password: ...` values; they emit neither bridge terms nor adds.

    Bridge terms: up to 8
    non-query, non-stopword terms of the returned pointers that pass the Hop-2 anchor custody
    (`_select_tail_lift_hop2_anchors`: v3 `_safe_clue_term`, >= 2 independent v3-safe witnesses,
    >= 2 bits of surprise, raw-DF boilerplate cap) plus the v3 clue + egress checks, kept in the
    anchors' surprise order `(-bits, df, term)` when held by >= 1 safe source no returned pointer
    comes from (`n_new_src >= 1`) and, on corpora with >= 12 v3-safe sources, by at most
    `clamp(ceil(sqrt(n_safe_sources)), 6, 64)` safe sources (widespread boilerplate never leads).

    Adds: per pointer in display order, the emitted non-query bridge terms it holds (body or path)
    that no earlier pointer EMITTED (a term cut by the `_ADDS_MAX` truncation stays eligible later).
    Bridge terms are independently witnessed (`df_src >= 2`), so `adds` never emits a single-source
    literal, and never repeats a query term (those stay in `pointer_matched_terms`)."""
    ptrs = result.pointers
    v = int(bm25.tokenizer_version)
    if v < TOKENIZER_VERSION_V3 or int(state.tokenizer_version) < TOKENIZER_VERSION_V3:
        return replace(result, bridge_terms=(), pointer_adds=())
    if not ptrs:
        return result
    src_v3_safe = _src_v3_safe_mask(state, bm25)  # also ensures cartography
    bm25._ensure_path_index(state)
    units = [int(p.unit_id) for p in ptrs]
    positions = [int(state.id_to_pos[u]) for u in units]

    def v3_witnesses(term: str) -> np.ndarray | None:
        """Independent witnesses of `term` over v3-safe body postings only, else None."""
        tid = bm25.lookup.get(term)
        if tid is None:
            return None
        post = bm25.post_pos[int(bm25.off[tid]):int(bm25.off[tid + 1])]
        post = post[src_v3_safe[state._pos_src_idx[post]]] if post.size else post
        return _independent_witnesses(state, bm25, post)

    def egress_ok(term: str) -> bool:
        return _safe_clue_term(term, version=TOKENIZER_VERSION_V3, min_len=3) and _egress_safe_term(term)

    bridge: list[tuple[str, int, int]] = []
    q_tok = _query_text_terms((query_text,), v)
    n_safe_sources = int(np.count_nonzero(src_v3_safe))
    max_src_df = min(max(6, math.ceil(math.sqrt(n_safe_sources))), 64) if n_safe_sources >= 12 else None
    returned_src = np.unique(state._pos_src_idx[np.asarray(positions, dtype=np.int64)])
    anchors = _select_tail_lift_hop2_anchors(
        state, bm25, units, q_tok, _BRIDGE_TERMS_MAX * len(units),
        max_df=max(12, int(0.15 * state.n_active)),
    )
    for _bits, _df, term in anchors:
        if term in _STOPWORDS_V2 or not egress_ok(term):
            continue
        witnesses = v3_witnesses(term)
        if witnesses is None:
            continue
        sources = np.unique(state._pos_src_idx[witnesses])
        if max_src_df is not None and int(sources.size) > max_src_df:
            continue  # corpus-relative boilerplate cap on safe-source DF
        n_new = int(np.count_nonzero(~np.isin(sources, returned_src)))
        if n_new >= 1:
            bridge.append((term, int(sources.size), n_new))
            if len(bridge) >= _BRIDGE_TERMS_MAX:
                break
    # Adds: non-query bridge terms only, so `adds` never repeats a `matched` query term.
    safe_q = _scrub_secret_spans(_scrub_secret_spans(query_text, version=v), version=TOKENIZER_VERSION_V3)
    query_terms = set(q_tok) | set(tokenize_generic(safe_q, version=v))
    query_terms.update(t for m in result.pointer_matched_terms for t in m)
    terms = [t for t, _, _ in bridge if t not in query_terms]
    postings: list[tuple[np.ndarray, np.ndarray]] = []
    for term in terms:
        tid = bm25.lookup.get(term)
        b_idx = bm25.post_pos[bm25.off[tid]: bm25.off[tid + 1]] if tid is not None else np.zeros(0, dtype=np.int64)
        postings.append((b_idx, bm25.path_postings.get(term, np.zeros(0, dtype=np.int64))))
    covered: set[str] = set()
    adds: list[tuple[str, ...]] = []
    for pos in positions:
        held = [t for t, (b_idx, p_idx) in zip(terms, postings)
                if _sorted_contains(b_idx, pos) or _sorted_contains(p_idx, pos)]
        emitted = tuple(t for t in held if t not in covered)[:_ADDS_MAX]
        adds.append(emitted)
        covered.update(emitted)  # a truncated term stays eligible for a later pointer
    return replace(result, bridge_terms=tuple(bridge), pointer_adds=tuple(adds))


def _source_score_tail(
    state: _EnginePinState,
    scores: np.ndarray,
    positions: np.ndarray | None,
    k: int,
) -> tuple[float | None, float | None, float | None, int] | None:
    """Frozen safe-source max-score order statistics before reserve/hop-2 bonuses."""
    _ensure_cartography(state)
    pos = np.arange(state.n_active, dtype=np.int64) if positions is None else np.asarray(positions, dtype=np.int64)
    if not pos.size:
        return None
    pos = pos[state._pos_safe_mask[pos]]
    if not pos.size:
        return None
    pos = pos[np.asarray(scores)[pos] > 0.0]
    if not pos.size:
        return None
    maxima = np.zeros(len(state._src_names), dtype=np.float64)
    np.maximum.at(maxima, state._pos_src_idx[pos], np.asarray(scores, dtype=np.float64)[pos])
    ranked = np.sort(maxima[maxima > 0.0])[::-1]
    if not ranked.size:
        return None
    peak = float(ranked[0])
    rank = max(int(k), 1)
    return (
        round(peak, 6),
        round(float(ranked[rank - 1]), 6) if ranked.size >= rank else None,
        round(float(ranked[rank]), 6) if ranked.size > rank else None,
        int(np.count_nonzero(ranked >= 0.50 * peak)),
    )


_HOT_BAND_GAP = 25
_HOT_BAND_MAX_LINES = 120


def _merge_hot_intervals(
    intervals: Iterable[tuple[int, int, float, bool]],
) -> list[list[int | float | bool]]:
    """Merge (line_start, line_end, score, is_primary) spans within 25 lines into bands.

    A neighbour joins a band only if the band stays <= 120 lines (absorbing a contained span
    is always allowed). Only a band holding the primary span may exceed 120 lines (the primary
    span itself is never truncated); a standalone non-primary band is capped to its first 120.
    """
    merged: list[list[int | float | bool]] = []
    for ls, le, score, is_primary in sorted(intervals, key=lambda item: (item[0], item[1])):
        if merged and ls - int(merged[-1][1]) - 1 <= _HOT_BAND_GAP:
            band = merged[-1]
            end = max(int(band[1]), int(le))
            if end == int(band[1]) or end - int(band[0]) + 1 <= _HOT_BAND_MAX_LINES:
                band[1] = end
                band[2] = max(float(band[2]), float(score))
                band[3] = bool(band[3]) or bool(is_primary)
                continue
        merged.append([int(ls), int(le), float(score), bool(is_primary)])
    for band in merged:
        if not band[3] and int(band[1]) - int(band[0]) + 1 > _HOT_BAND_MAX_LINES:
            band[1] = int(band[0]) + _HOT_BAND_MAX_LINES - 1
    return merged


def _merge_supplemental_bands(
    intervals: Iterable[tuple[int, int, float, int]],
    *,
    primary_range: tuple[int, int],
) -> tuple[list[list[int | float]], list[list[tuple[int, int, int]]]]:
    """Merge term-carrying spans without crossing primary_range, retaining clip-credit inputs."""
    pb0, pb1 = (int(primary_range[0]), int(primary_range[1]))
    merged: list[list[int | float]] = []
    contributions: list[list[tuple[int, int, int]]] = []
    for ls, le, peak, term_mask in sorted(intervals, key=lambda item: (item[0], item[1])):
        if merged and ls - int(merged[-1][1]) - 1 <= _HOT_BAND_GAP:
            band = merged[-1]
            end = max(int(band[1]), int(le))
            crosses_primary = int(band[1]) < pb0 and ls > pb1
            if not crosses_primary and (end == int(band[1]) or end - int(band[0]) + 1 <= _HOT_BAND_MAX_LINES):
                band[1] = end
                band[2] = max(float(band[2]), float(peak))
                band[3] = int(band[3]) | int(term_mask)
                contributions[-1].append((int(ls), int(le), int(term_mask)))
                continue
        merged.append([int(ls), int(le), float(peak), int(term_mask)])
        contributions.append([(int(ls), int(le), int(term_mask))])
    for band, members in zip(merged, contributions):
        if int(band[1]) - int(band[0]) + 1 > _HOT_BAND_MAX_LINES:
            band[1] = int(band[0]) + _HOT_BAND_MAX_LINES - 1
            band[3] = 0
            for ls, le, term_mask in members:
                if ls >= int(band[0]) and le <= int(band[1]):
                    band[3] = int(band[3]) | term_mask
    return merged, contributions


def _clip_supplemental_band(
    band: list[int | float], members: Sequence[tuple[int, int, int]], line_end: int,
) -> list[int | float] | None:
    """Clip a supplemental band and credit only contributors wholly inside the emitted range."""
    end = min(int(band[1]), int(line_end))
    if end < int(band[0]):
        return None
    mask = 0
    for ls, le, term_mask in members:
        if ls >= int(band[0]) and le <= end:
            mask |= int(term_mask)
    return [int(band[0]), end, float(band[2]), mask]


def _trim_primary_band(
    band: list[int | float | bool],
    intervals: Sequence[tuple[int, int, float, bool]],
    primary_span: tuple[int, int],
    max_line: int,
) -> tuple[list[int | float | bool], int]:
    """Charge a merged primary band's lines outside the exact primary span to the half-file budget.

    Returns `(band, added_budget_left)`. The exact primary span is never clipped; merged neighbours
    are added highest score first; the first one that does not fit whole is clipped toward the
    primary to exactly the remaining `max_line // 2` budget (a clipped neighbour earns no credit).
    """
    p0, p1 = int(primary_span[0]), int(primary_span[1])
    b0, b1 = min(int(band[0]), p0), max(int(band[1]), p1)
    budget = max(0, int(max_line) // 2 - (p1 - p0 + 1))
    extension = (p0 - b0) + (b1 - p1)
    if extension <= budget:
        return [b0, b1, float(band[2]), True], budget - extension
    lo, hi = p0, p1
    for ls, le, _score, _is_primary in sorted(
        (iv for iv in intervals if not iv[3] and int(iv[0]) >= b0 and int(iv[1]) <= b1),
        key=lambda iv: (-float(iv[2]), int(iv[0]), int(iv[1])),
    ):
        n0, n1 = min(lo, int(ls)), max(hi, int(le))
        if (p0 - n0) + (n1 - p1) <= budget:
            lo, hi = n0, n1
            continue
        left = budget - ((p0 - lo) + (hi - p1))
        reach_lo = n0 < lo and lo - left <= int(le)  # the clip must reach the neighbour, not only its gap
        reach_hi = n1 > hi and hi + left >= int(ls)
        if not (reach_lo or reach_hi):
            continue
        if reach_lo:
            step = min(left, lo - n0)
            lo, left = lo - step, left - step
        if reach_hi:
            hi += min(left, n1 - hi)
        break
    return [lo, hi, float(band[2]), True], budget - ((p0 - lo) + (hi - p1))


def _trim_fallback_bands(
    primary_band: list[int | float], extras: Sequence[list[int | float]], added_budget: int,
) -> list[list[int | float]]:
    """Bound the union of non-primary fallback lines without ever clipping the primary span."""
    used = [(int(primary_band[0]), int(primary_band[1]))]
    out: list[list[int | float]] = []
    left = max(int(added_budget), 0)
    for band in extras:
        if left <= 0:
            break
        segments = [(int(band[0]), int(band[1]))]
        for used_start, used_end in used:
            next_segments: list[tuple[int, int]] = []
            for start, end in segments:
                if end < used_start or start > used_end:
                    next_segments.append((start, end))
                    continue
                if start < used_start:
                    next_segments.append((start, used_start - 1))
                if end > used_end:
                    next_segments.append((used_end + 1, end))
            segments = next_segments
        if not segments:
            continue
        start, end = segments[0]
        end = min(end, start + left - 1)
        out.append([start, end, float(band[2]), False])
        used.append((start, end))
        left -= end - start + 1
    return out


def _role_lane(role: str, *, lexical_only: bool) -> str:
    """Lane for a pointer whose route carries no per-pointer admission origin (plain dense /
    graph orient, sig-2hop, deep): hop-2 and graph-diffused bridges were reached by a hop."""
    if role in ("hop2", "bridge"):
        return "hop2"
    return "lex" if lexical_only else "dense"


def _origin_lane(lex: bool, dense: bool, graph: bool = False) -> str:
    """Admission origin -> lane: both retrieval lanes = "hybrid"; graph-hop only = "hop2"."""
    if lex and (dense or graph):
        return "hybrid"
    if lex:
        return "lex"
    if dense:
        return "dense"
    return "hop2" if graph else "dense"


def _clip_intervals(
    intervals: Iterable[Sequence[int]], spans: Iterable[tuple[int, int]],
) -> tuple[tuple[int, int], ...]:
    """Sorted, merged intersection of changed-line intervals with the given line spans."""
    cut = sorted(
        (max(int(a), s0), min(int(b), s1))
        for a, b in intervals for s0, s1 in spans if int(a) <= s1 and int(b) >= s0
    )
    out: list[list[int]] = []
    for a, b in cut:
        if out and a <= out[-1][1] + 1:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return tuple((a, b) for a, b in out)


def _pointer_provenance(
    state: _EnginePinState, result: OrientationResult, bm25: "_BinaryBM25", *,
    query_text: str, lexical_only: bool,
) -> OrientationResult:
    """Join lane attribution, query overlap, and active-source provenance onto an accepted-pin
    result. Lanes come from the route's own admission origins (`result.pointer_lanes`) when it
    recorded them; `q_overlap` counts the matched indexed body/path terms of `query_text`
    (the query plus every applied subquery)."""
    _ensure_cartography(state)
    ptrs = result.pointers
    if len(result.pointer_lanes) == len(ptrs):
        lanes = list(result.pointer_lanes)
    else:
        lanes = [
            _role_lane(result.pointer_roles[i] if i < len(result.pointer_roles) else "", lexical_only=lexical_only)
            for i in range(len(ptrs))
        ]
    positions = [int(state.id_to_pos[p.unit_id]) for p in ptrs]
    _, matched = bm25.query_match_facts(query_text, positions, safe_only=True, max_matched_per_pos=None)
    obs: list[tuple[int, int] | None] = []
    edited: list[tuple[tuple[int, int], ...]] = []
    deltas: list[str] = []
    for i, ptr in enumerate(ptrs):
        entry = state.source_obs.get(ptr.source_id)
        o: tuple[int, int] | None = None
        e: tuple[tuple[int, int], ...] = ()
        status = ""
        if entry is not None:
            status = str(entry["delta_status"])
            first, last = entry["first_observed_v"], entry["last_content_change_v"]
            if isinstance(first, int) and isinstance(last, int):
                o = (first, last)
            ls, le = int(ptr.line_start or 0), int(ptr.line_end or 0)
            if status == "exact" and 0 < ls <= le:
                bands = result.pointer_hot_bands[i] if i < len(result.pointer_hot_bands) else ()
                spans = [(ls, le), *((int(a), int(b)) for a, b in bands)]
                e = _clip_intervals(entry["changed_line_intervals"], spans)
        obs.append(o)
        edited.append(e)
        deltas.append(status)
    return replace(
        result,
        pointer_lanes=tuple(lanes),
        pointer_q_overlap=tuple(len(m) for m in matched),
        pointer_obs=tuple(obs),
        pointer_edited_lines=tuple(edited),
        pointer_delta_status=tuple(deltas),
        n_observed_sources=int(state._n_observed_safe),
        n_indexed_sources=int(state._src_safe_mask.sum()),
    )


def _pointer_line_facts(
    state: _EnginePinState,
    pointers: Sequence[Pointer],
    final_pos: Sequence[int],
    lane_scores: np.ndarray,
    sha_group: np.ndarray,
    *,
    hop2_ids: set[int] | None = None,
    hop2_scores: np.ndarray | None = None,
    collapsed_groups: set[int] | None = None,
    query: str | None = None,
    bm25: _BinaryBM25 | None = None,
    dense_z: np.ndarray | None = None,
) -> tuple[tuple[tuple[tuple[int, int], ...], ...], tuple[int, ...]]:
    """Return primary and complementary hot bands in line order, with exact V3b fallback.

    `dense_z` (tail_lift with dense_weight > 0 only; None never reads dense) adds at most ONE dense
    band per returned source: its highest non-returned span with raw dense z >= `_HOT_BAND_DENSE_Z`
    that overlaps no chosen band, clipped to what is left of the half-file line budget."""
    _ensure_cartography(state)
    hop2_ids = hop2_ids or set()
    collapsed_groups = collapsed_groups or set()
    all_bands: list[tuple[tuple[int, int], ...]] = []
    indexed: list[int] = []
    pos_src = state._pos_src_idx
    q_terms: list[tuple[int, float]] = []
    if bm25 is not None and query is not None:
        v = bm25.tokenizer_version
        terms = dict.fromkeys(tokenize_generic(_scrub_secret_spans(query, version=v), version=v))
        eligible_terms: list[tuple[str, int, float]] = []
        for term in terms:
            if not _keep_query_term(term, v) or _secret_like(term, version=v) or term not in bm25.lookup:
                continue
            tid = int(bm25.lookup[term])
            eligible_terms.append((term, tid, float(bm25.idf(tid))))
        eligible_terms.sort(key=lambda item: (-item[2], item[0]))
        q_terms = [(tid, idf) for _, tid, idf in eligible_terms[:32]]
    w_list = [weight for _, weight in q_terms]
    src_cache: dict[
        int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]
    ] = {}
    collapsed_arr = np.asarray(sorted(collapsed_groups), dtype=np.int64)

    def source_term_facts(
        src_idx: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
        if src_idx in src_cache:
            return src_cache[src_idx]
        positions = np.asarray(
            state._src_pos_idx[int(state._src_pos_off[src_idx]) : int(state._src_pos_off[src_idx + 1])],
            dtype=np.int64,
        )
        if collapsed_arr.size:
            positions = positions[~np.isin(sha_group[positions], collapsed_arr)]
        ls_arr = state._pos_line_start[positions]
        le_arr = state._pos_line_end[positions]
        valid_arr = (ls_arr > 0) & (le_arr >= ls_arr)
        pos_masks = np.zeros(len(positions), dtype=np.uint32)
        src_term_hits = [0] * len(q_terms)
        m = int(positions.size)
        for i, (tid, _) in enumerate(q_terms):
            assert bm25 is not None
            post_i = bm25.post_pos[int(bm25.off[tid]):int(bm25.off[tid + 1])]
            p_len = int(post_i.size)
            if not m or not p_len:
                continue
            if m <= p_len:
                idx = np.searchsorted(post_i, positions)
                hit = (idx < p_len) & (post_i[np.minimum(idx, p_len - 1)] == positions)
                rel_idx = np.flatnonzero(hit)
                matched = positions[rel_idx]
            else:
                idx = np.searchsorted(positions, post_i)
                hit = (idx < m) & (positions[np.minimum(idx, m - 1)] == post_i)
                rel_idx = idx[hit]
                matched = post_i[hit]
            src_term_hits[i] = int(matched.size)
            np.bitwise_or.at(pos_masks, rel_idx, np.uint32(1 << i))
        disc_bitmask = 0
        for i, (tid, _) in enumerate(q_terms):
            assert bm25 is not None
            corpus_ok = int(bm25.df[tid]) <= max(1, int(0.50 * bm25.n))
            within_ok = m < 4 or src_term_hits[i] <= max(1, m // 2)
            if corpus_ok and within_ok:
                disc_bitmask |= 1 << i
        facts = (positions, ls_arr, le_arr, valid_arr, pos_masks, disc_bitmask)
        src_cache[src_idx] = facts
        return facts

    def mask_bits(mask: int):
        while mask:
            bit = mask & -mask
            yield bit.bit_length() - 1
            mask ^= bit

    for ptr, primary_pos in zip(pointers, final_pos):
        primary_pos = int(primary_pos)
        src_idx = int(pos_src[primary_pos])
        indexed.append(int(state._src_max_line[src_idx]))
        if (isinstance(ptr, DerivedPointer) or ptr.line_start is None or ptr.line_end is None
                or int(ptr.line_start) <= 0 or int(ptr.line_end) < int(ptr.line_start)):
            all_bands.append(())  # derived units have no raw line coordinates
            continue
        score_lane = hop2_scores if ptr.unit_id in hop2_ids and hop2_scores is not None else lane_scores
        primary_score = float(score_lane[primary_pos])
        positions, ls_arr, le_arr, valid_arr, pos_masks, disc_bitmask = source_term_facts(src_idx)
        sc_arr = np.asarray(score_lane)[positions]
        threshold = 0.50 * primary_score
        primary_span = (int(ptr.line_start), int(ptr.line_end))
        v3b_sel = valid_arr & (
            (positions == primary_pos)
            | ((primary_score > 0.0) & (sc_arr > 0.0) & (sc_arr >= threshold))
        )
        intervals = [
            (int(ls_arr[j]), int(le_arr[j]), float(sc_arr[j]), bool(positions[j] == primary_pos))
            for j in np.flatnonzero(v3b_sel)
        ]
        if not np.any(v3b_sel & (positions == primary_pos)):
            intervals.append((*primary_span, primary_score, True))
        v3b_merged = _merge_hot_intervals(intervals)
        merged_primary = next((band for band in v3b_merged if band[3]), None)
        if merged_primary is None:
            all_bands.append(())
            continue
        # Every line outside the exact primary span (merged neighbours included) is charged to the
        # half-file budget; term credit below is recomputed on the trimmed band.
        primary_band, added_budget = _trim_primary_band(
            merged_primary, intervals, primary_span, int(state._src_max_line[src_idx]),
        )

        def v3b_fallback() -> tuple[tuple[int, int], ...]:
            extras = sorted(
                (band for band in v3b_merged if band is not merged_primary),
                key=lambda band: (-float(band[2]), int(band[0]), int(band[1])),
            )[:2]
            extras = _trim_fallback_bands(primary_band, extras, added_budget)
            chosen = [primary_band, *extras]
            chosen.sort(key=lambda band: (int(band[0]), int(band[1])))
            return tuple((int(band[0]), int(band[1])) for band in chosen)

        if bm25 is None or not q_terms:
            all_bands.append(v3b_fallback())
            continue
        pb0, pb1 = int(primary_band[0]), int(primary_band[1])
        overlap_pb = valid_arr & (ls_arr <= pb1) & (le_arr >= pb0)
        contained_pb = valid_arr & (ls_arr >= pb0) & (le_arr <= pb1)
        cand_masks = np.where(
            (le_arr - ls_arr + 1) > _HOT_BAND_MAX_LINES, np.uint32(0), pos_masks,
        )
        disc_vec = (cand_masks & np.uint32(disc_bitmask)) != 0
        cand_sel = valid_arr & (~overlap_pb) & (positions != primary_pos) & (
            disc_vec | ((primary_score > 0.0) & (sc_arr >= threshold))
        )
        if not np.any(disc_vec[cand_sel]):
            all_bands.append(v3b_fallback())
            continue
        candidates = [
            (int(ls_arr[j]), int(le_arr[j]), float(sc_arr[j]), int(cand_masks[j]))
            for j in np.flatnonzero(cand_sel)
        ]
        primary_mask = int(np.bitwise_or.reduce(pos_masks[contained_pb])) if np.any(contained_pb) else 0
        term_counts = [1 if primary_mask & (1 << i) else 0 for i in range(len(q_terms))]
        remaining, contributors = _merge_supplemental_bands(candidates, primary_range=(pb0, pb1))
        if not any(int(band[3]) & disc_bitmask for band in remaining):
            all_bands.append(v3b_fallback())
            continue
        extras: list[list[int | float]] = []
        min_w = min(w_list)
        added_lines = 0
        while remaining and len(extras) < 2 and added_lines < added_budget:
            ranked: list[tuple[float, float, int, int, int, list[int | float]]] = []
            for band_i, (band, members) in enumerate(zip(remaining, contributors)):
                clipped = _clip_supplemental_band(
                    band, members, int(band[0]) + (added_budget - added_lines) - 1,
                )
                if clipped is None or not int(clipped[3]) & disc_bitmask:
                    continue
                band_peak = float(clipped[2])
                norm_sc = (
                    band_peak / (band_peak + primary_score)
                    if primary_score > 0.0 and band_peak > 0.0
                    else (0.5 if band_peak > 0.0 else 0.0)
                )
                # Geometric diminishing-returns for repeated coverage of the same term.
                gain = sum(
                    w_list[i] * (0.25 ** term_counts[i]) for i in mask_bits(int(clipped[3]))
                ) + 0.10 * min_w * norm_sc
                ranked.append((gain, band_peak, -int(clipped[0]), -int(clipped[1]), band_i, clipped))
            if not ranked:
                break
            picked_i = max(ranked, key=lambda item: item[:4])[4]
            picked = remaining[picked_i]
            clipped = _clip_supplemental_band(
                picked, contributors[picked_i], int(picked[0]) + (added_budget - added_lines) - 1,
            )
            assert clipped is not None
            extras.append(clipped)
            added_lines += int(clipped[1]) - int(clipped[0]) + 1
            remaining.pop(picked_i)
            contributors.pop(picked_i)
            for i in mask_bits(int(clipped[3])):
                term_counts[i] += 1
        chosen = [primary_band, *extras]
        chosen.sort(key=lambda band: (int(band[0]), int(band[1])))
        all_bands.append(tuple((int(band[0]), int(band[1])) for band in chosen))
    if dense_z is not None:
        all_bands = _add_dense_hot_bands(
            state, final_pos, all_bands, dense_z, source_term_facts, pos_src,
        )
    return tuple(all_bands), tuple(indexed)


_HOT_BAND_DENSE_Z = 2.0


def _add_dense_hot_bands(
    state: _EnginePinState,
    final_pos: Sequence[int],
    all_bands: list[tuple[tuple[int, int], ...]],
    dense_z: np.ndarray,
    source_term_facts: Callable[[int], tuple[np.ndarray, ...]],
    pos_src: np.ndarray,
) -> list[tuple[tuple[int, int], ...]]:
    """One extra dense-only band per returned source (first pointer of that source in display order).

    The half-file budget and the no-overlap rule hold FILE-WIDE: both use the merged union of the
    bands of every returned pointer from that source, not just the pointer receiving the band."""
    returned = {int(p) for p in final_pos}
    done_src: set[int] = set()
    out = list(all_bands)
    for i, primary_pos in enumerate(final_pos):
        bands = out[i]
        src_idx = int(pos_src[int(primary_pos)])
        if not bands or src_idx in done_src:
            continue
        done_src.add(src_idx)
        file_bands: list[tuple[int, int]] = []
        for a, b in sorted(
            (int(a), int(b)) for j, p in enumerate(final_pos)
            if int(pos_src[int(p)]) == src_idx for a, b in out[j]
        ):
            if file_bands and a <= file_bands[-1][1] + 1:
                file_bands[-1] = (file_bands[-1][0], max(file_bands[-1][1], b))
            else:
                file_bands.append((a, b))
        left = int(state._src_max_line[src_idx]) // 2 - sum(b - a + 1 for a, b in file_bands)
        if left <= 0:
            continue
        positions, ls_arr, le_arr, valid_arr = source_term_facts(src_idx)[:4]
        best: tuple[float, int, int] | None = None
        for j in np.flatnonzero(valid_arr & state._pos_safe_mask[positions]):
            pos_j, ls, le = int(positions[j]), int(ls_arr[j]), int(le_arr[j])
            z = float(dense_z[pos_j])
            if pos_j in returned or z < _HOT_BAND_DENSE_Z or any(ls <= b and le >= a for a, b in file_bands):
                continue
            if best is None or (-z, ls, le) < (-best[0], best[1], best[2]):
                best = (z, ls, le)
        if best is None:
            continue
        _z, ls, le = best
        le = min(le, ls + min(left, _HOT_BAND_MAX_LINES) - 1)
        out[i] = tuple(sorted((*bands, (ls, le))))
    return out


def merge_two_hop(
    hop1: OrientationResult,
    hop2: OrientationResult | None,
    *,
    k: int,
    hop2_quota: int,
    max_per_source: int | None = None,
) -> tuple[tuple[Pointer, ...], tuple[str, ...], tuple[float, ...], int]:
    """K-slot allocation shared by every two-hop arm: the first `k - q2` hop-1 pointers, then up
    to `q2` NEW hop-2 pointers (absent from every hop-1 pointer), then the hop-1 tail as backfill.
    `max_per_source` is a soft source-diversity cap: under-cap candidates are preferred, and
    over-cap candidates fill remaining slots only when fewer than `k` under-cap candidates exist.

    Returns (pointers, roles, scores, hop2_added); hop-2 pointers carry role "hop2".
    """
    k = max(int(k), 0)
    q2 = min(max(int(hop2_quota), 0), k)
    n1 = k - q2
    h1 = list(zip(hop1.pointers, hop1.pointer_roles, hop1.pointer_scores))
    out = h1[:n1]
    hop1_ids = {p.unit_id for p in hop1.pointers}
    added = 0
    if hop2 is not None:
        for p, score in zip(hop2.pointers, hop2.pointer_scores):
            if added >= q2:
                break
            if p.unit_id in hop1_ids or any(p.unit_id == o[0].unit_id for o in out):
                continue
            out.append((p, "hop2", float(score)))
            added += 1
    for item in h1[n1:]:
        if len(out) >= k:
            break
        out.append(item)
    if max_per_source is not None:
        # Refill from unused hop-1 pointers only, so hop-2 never exceeds its q2 quota
        used = {o[0].unit_id for o in out}
        priority = out + [it for it in h1 if it[0].unit_id not in used]
        out = [priority[i] for i in _cap_per_source(
            [p.source_id for p, _, _ in priority], k, max_per_source
        )]
        added = sum(r == "hop2" for _, r, _ in out)
    return (
        tuple(p for p, _, _ in out),
        tuple(r for _, r, _ in out),
        tuple(float(s) for _, _, s in out),
        added,
    )


def latent_hop_clue(
    kv_store: KvBankStore,
    kv_reader: NativeKvReader,
    pointers: Sequence[Pointer],
    query: str,
    *,
    max_new_tokens: int = 32,
    max_composed_tokens: int = 2048,
    checkpoint_fn: Any | None = None,
) -> dict[str, Any]:
    """One pinned Tier-1 read: binding-verify -> all-or-nothing load -> `emit_hop_clue`.

    Every unit is admitted only if its manifest entry's source_sha256 equals the Tier-0
    pointer's `binding_sha256` and the binding is not revoked; the store re-checks revocation
    around the load. Custody failures never raise: they return `status` != "ok" and no clue
    (fail closed). Empty `pointers` is the query-only baseline on the same path.
    """
    seeds = list(pointers)
    meta: dict[str, Any] = {
        "status": "ok", "tier1_generation": None, "seed_units": len(seeds), "units_loaded": 0,
        "missing_units": [], "binding_mismatch_units": [], "revoked_units": [],
        "budget_omitted_units": [], "budget_omitted_count": 0, "clue": "",
    }
    if kv_reader.fingerprint != kv_store.fingerprint:
        meta["status"] = "fingerprint_mismatch"
        return meta

    def _fence(keys: Sequence[str], units_map: Mapping[str, Any]) -> None:
        """Revocation fence: no admitted binding may be revoked at this point."""
        revoked_now = kv_store.revoked()
        bad = [key for key in keys if units_map[key].source_sha256 in revoked_now]
        if bad:
            raise BankRevokedError(f"binding(s) revoked during the latent hop: units {bad[:8]}")

    def _pinned(bp: Any) -> tuple[Any, ...]:
        units_map = bp.manifest.units
        revoked = kv_store.revoked()
        keys: list[str] = []
        missing: list[str] = []
        mismatch: list[str] = []
        rev: list[str] = []
        for p in seeds:
            key = str(p.unit_id)
            entry = units_map.get(key)
            if entry is None:
                missing.append(key)
            elif entry.source_sha256 != p.binding_sha256:
                mismatch.append(key)
            elif entry.source_sha256 in revoked:
                rev.append(key)
            else:
                keys.append(key)
        if seeds and not keys:
            return bp.generation, keys, missing, mismatch, rev, [], None
        slot_budget = max(0, int(max_composed_tokens) - int(kv_reader.sink_len))
        units = (
            bp.load(keys, device=kv_reader.device, geometry=kv_reader.geometry, max_total_slots=slot_budget)
            if keys
            else []
        )
        admitted_keys = keys[: len(units)]
        budget_omitted = keys[len(units) :]
        if seeds and not admitted_keys:
            units.clear()
            return bp.generation, admitted_keys, missing, mismatch, rev, budget_omitted, None
        try:
            if [u.unit_key for u in units] != admitted_keys:
                raise BankIntegrityError("loaded Tier-1 unit keys differ from the verified bindings")
            _fence(admitted_keys, units_map)  # admission: nothing revoked after load reaches composition
            info = kv_reader.emit_hop_clue(
                units, query, max_new_tokens=max_new_tokens,
                max_composed_tokens=max_composed_tokens, checkpoint_fn=checkpoint_fn,
            )
            _fence(admitted_keys, units_map)  # release: a clue from since-revoked memory is discarded
        finally:
            units.clear()
        return bp.generation, admitted_keys, missing, mismatch, rev, budget_omitted, info

    try:
        read = kv_store.read(_pinned)
    except BankRevokedError as exc:
        meta.update(status="revoked", error=str(exc)[:200])
        return meta
    except (BankIntegrityError, ModelFingerprintMismatch, OSError) as exc:
        meta.update(status="integrity_error", error=f"{type(exc).__name__}: {exc}"[:200])
        return meta
    if read.partial or read.value is None:
        meta["status"] = "tier1_churn"
        return meta
    gen, keys, missing, mismatch, rev, budget_omitted, info = read.value
    meta.update(
        tier1_generation=gen, units_loaded=len(keys), missing_units=missing,
        binding_mismatch_units=mismatch, revoked_units=rev,
        budget_omitted_units=budget_omitted,
        budget_omitted_count=len(budget_omitted),
    )
    if info is None:
        meta["status"] = "no_memory"
        return meta
    meta.update(info)
    if budget_omitted:
        meta["units_dropped"] = int(meta.get("units_dropped", 0) or 0) + len(budget_omitted)
    if missing or mismatch or rev or budget_omitted or int(meta.get("units_dropped", 0) or 0) > 0:
        meta["status"] = "partial_memory"
    return meta


def revoke_tier1(kv_store: KvBankStore, pointers: Sequence[Pointer], *, reason: str) -> dict[str, Any]:
    """Durably revoke the pointers' bindings, then publish removal of every revoked Tier-1 unit.

    Revocation is fsynced before the removal is published (and before the caller publishes
    Tier 0), so a crash anywhere in between leaves those units unloadable (fail closed). The
    removal set covers the whole ledger, healing any earlier crash between the two steps.
    """
    bindings = {p.binding_sha256 for p in pointers}
    if not bindings:
        return {"revoked_bindings": 0, "removed_units": 0, "tier1_generation": kv_store.head().generation}
    kv_store.revoke(bindings, reason=reason)
    for attempt in (0, 1):
        head = kv_store.refresh()  # another writer process may have advanced HEAD
        revoked = kv_store.revoked()
        removals = sorted(key for key, e in head.manifest.units.items() if e.source_sha256 in revoked)
        if not removals:
            return {"revoked_bindings": len(bindings), "removed_units": 0, "tier1_generation": head.generation}
        try:
            gen = kv_store.publish(head, removals=removals).generation
        except BankConflict:
            if attempt:
                raise  # revocation is already durable: loads stay fail-closed regardless
            continue
        return {"revoked_bindings": len(bindings), "removed_units": len(removals), "tier1_generation": gen}
    raise AssertionError("unreachable")


def snapshot_has_derived(snapshot: AtlasSnapshot) -> bool:
    """True when the snapshot serves at least one active PDF / DOCX derived container unit."""
    return any(snapshot._is_active(u) for u in snapshot._derived)


def reject_derived_tier1(snapshot: AtlasSnapshot, *, what: str = "Tier-1 sync") -> None:
    """Pre-mutation preflight: Tier-1 KV ingestion of derived container units does not exist yet, so
    a snapshot serving derived units (mixed or container-only) is refused (fail-closed) BEFORE any write."""
    if snapshot_has_derived(snapshot):
        raise ValueError(f"{what} does not support PDF/DOCX derived container units yet (fail-closed); "
                         "rebuild without containers (--no-containers) to use Tier 1")


def sync_tier1(
    snapshot: AtlasSnapshot,
    kv_store: KvBankStore,
    kv_reader: NativeKvReader | None,
    *,
    sources_text: Mapping[str, str | bytes] | None = None,
    checkpoint_l0: int | None = 2,
    max_length: int = 320,
    pace_fn: Callable[[str], None] | None = None,
    max_units: int | None = None,
    only_unit_ids: Sequence[int] | None = None,
    tier0_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Reconcile the Tier-1 KV bank with the snapshot's active units (one published generation).

    Unit key `str(unit_id)`, bound by `Pointer.binding_sha256` as `source_sha256`. Units already
    bound correctly are skipped; stale or foreign entries are revoked and removed. Missing
    units are encoded (`checkpoint_l0=None` -> full depth) from `sources_text[source_id]`;
    span bytes must hash to the pointer's sha256 or the unit is skipped. `max_units` caps the
    encodes per call (thermal bursts); `remaining` reports the rest. With `kv_reader=None` only
    reconciliation runs. Truncation at `max_length` tokens is counted exactly.

    `tier0_dir` makes the on-disk Tier-0 manifest authoritative at the commit fence: if its
    `(epoch_id, data_version)` differs from this snapshot's view (or it is unreadable), nothing
    is revoked or published, so a stale in-memory snapshot never overwrites a newer generation.
    """
    t0 = time.perf_counter()
    if max_length < 2:
        raise ValueError("max_length must be >= 2")
    if kv_reader is not None and kv_reader.fingerprint != kv_store.fingerprint:
        raise ModelFingerprintMismatch("kv_reader fingerprint does not match the Tier-1 store")
    reject_derived_tier1(snapshot)  # before any bank policy bind, revocation or publication
    with snapshot._lock:
        start_state_ref = snapshot.__dict__
        active = np.flatnonzero(snapshot._active[: snapshot._n]).tolist()
        ptrs = {str(uid): snapshot._pointer_at(uid) for uid in active}
        tier0 = (int(snapshot.epoch_id), int(snapshot.data_version))
        tier0_tv = int(snapshot.tokenizer_version)
        start_base = (
            start_state_ref.get("_disk_bases", {}).get(_disk_key(Path(tier0_dir)))
            if tier0_dir is not None
            else None
        )
        early_stale = tier0_dir is not None and not _tier0_disk_matches(tier0_dir, tier0, start_base, tier0_tv)
    if early_stale:
        head = kv_store.refresh()
        return {
            "tier0_epoch_id": tier0[0],
            "tier0_data_version": tier0[1],
            "n_active": len(ptrs),
            "already_synced": 0,
            "encoded": 0,
            "remaining": len(ptrs) if only_unit_ids is None else sum(1 for u in only_unit_ids if str(int(u)) in ptrs),
            "removed_stale": 0,
            "revoked_active": 0,
            "missing_text": 0,
            "sha_mismatch": 0,
            "truncated_units": 0,
            "truncation_rate": 0.0,
            "tokens_dropped": 0,
            "total_slots": 0,
            "max_length": int(max_length),
            "checkpoint_l0": None if checkpoint_l0 is None else int(checkpoint_l0),
            "tier1_generation": head.generation,
            "published": False,
            "tier0_changed": True,
            "seconds": round(time.perf_counter() - t0, 3),
        }
    if kv_reader is not None:
        # Every unit in one bank shares one encoding policy (a reused bank must match the run).
        kv_store.bind_policy({
            "checkpoint_l0": None if checkpoint_l0 is None else int(checkpoint_l0),
            "max_length": int(max_length),
            "sink_prefix": kv_reader.sink_prefix,
        })
    live_bindings = {p.binding_sha256 for p in ptrs.values()}
    head = kv_store.refresh()
    units_map = head.manifest.units
    revoked = kv_store.revoked()
    stale = sorted(
        key for key, e in units_map.items()
        if key not in ptrs or e.source_sha256 != ptrs[key].binding_sha256 or e.source_sha256 in revoked
    )
    stale_set = set(stale)
    allowed_keys = None if only_unit_ids is None else {str(int(u)) for u in only_unit_ids}
    todo: list[str] = []
    revoked_active = 0
    for key, p in ptrs.items():
        if allowed_keys is not None and key not in allowed_keys:
            continue
        if key in units_map and key not in stale_set:
            continue
        if p.binding_sha256 in revoked:
            revoked_active += 1  # retired binding still active in Tier 0: never re-admitted
            continue
        todo.append(key)
    scope_n = len(ptrs) if allowed_keys is None else sum(1 for k in ptrs if k in allowed_keys)
    already = scope_n - len(todo) - revoked_active
    batch = todo if max_units is None else todo[: max(int(max_units), 0)]
    if kv_reader is None:
        batch = []

    upserts: dict[str, Any] = {}
    counts = Counter()
    slots = 0
    tokens_dropped = 0
    for i, key in enumerate(batch):
        p = ptrs[key]
        src = None if sources_text is None else sources_text.get(p.source_id)
        if src is None:
            counts["missing_text"] += 1
            continue
        raw = src.encode("utf-8") if isinstance(src, str) else bytes(src)
        span = raw[p.byte_start : p.byte_end]
        if hashlib.sha256(span).hexdigest() != p.sha256:
            counts["sha_mismatch"] += 1
            continue
        text = span.decode("utf-8", errors="replace")
        n_tok = int(kv_reader.tokenizer(
            f"{kv_reader.sink_prefix}- {text}\n", add_special_tokens=True, return_tensors="pt"
        )["input_ids"].shape[1])
        if n_tok > max_length:
            counts["truncated_units"] += 1
            tokens_dropped += n_tok - max_length
        if pace_fn is not None:
            pace_fn(f"tier1_encode_{key}")
        unit = kv_reader.encode_unit(
            text, unit_key=key, keep_bf16=False, max_length=max_length, checkpoint_l0=checkpoint_l0
        )
        slots += int(unit.n_slots)
        upserts[key] = kv_store.put(unit, source_id=p.source_id, source_sha256=p.binding_sha256)
        del unit
        counts["encoded"] += 1

    # Check-to-commit under snapshot lock -> shared Tier-0 save lock -> bank locks (same order as
    # AtlasSnapshot.save + Atlas.maintain), so no concurrent saver or in-place rebuild can slip in
    # between the manifest identity check and Tier-1 revocation/publication.
    lock_ctx = (
        _save_lock(tier0_dir)
        if tier0_dir is not None and Path(tier0_dir).is_dir()
        else contextlib.nullcontext()
    )
    with snapshot._lock, lock_ctx:
        tier0_changed = (
            snapshot.__dict__ is not start_state_ref
            or (int(snapshot.epoch_id), int(snapshot.data_version)) != tier0
        )
        if tier0_dir is not None and not tier0_changed:
            tier0_changed = not _tier0_disk_matches(tier0_dir, tier0, start_base, tier0_tv)
        fresh_revocations = {units_map[key].source_sha256 for key in stale} - revoked - live_bindings
        if fresh_revocations and not tier0_changed:
            kv_store.revoke(fresh_revocations, reason="sync_tier1: stale or foreign binding")
        generation = head.generation
        published = bool(upserts or stale) and not tier0_changed
        if published:
            epoch = head.epoch_id + 1 if head.epoch_id < tier0[0] else head.epoch_id
            generation = kv_store.publish(
                head, upserts=upserts, removals=stale, epoch_id=epoch,
                data_version=max(tier0[1], head.data_version),
            ).generation
    encoded = counts["encoded"]
    return {
        "tier0_epoch_id": tier0[0],
        "tier0_data_version": tier0[1],
        "n_active": len(ptrs),
        "already_synced": already,
        "encoded": encoded,
        "remaining": len(todo) - (0 if tier0_changed else len(batch)),
        "removed_stale": len(stale),
        "revoked_active": revoked_active,
        "missing_text": counts["missing_text"],
        "sha_mismatch": counts["sha_mismatch"],
        "truncated_units": counts["truncated_units"],
        "truncation_rate": round(counts["truncated_units"] / encoded, 4) if encoded else 0.0,
        "tokens_dropped": tokens_dropped,
        "total_slots": slots,
        "max_length": int(max_length),
        "checkpoint_l0": None if checkpoint_l0 is None else int(checkpoint_l0),
        "tier1_generation": generation,
        "published": published,
        "tier0_changed": tier0_changed,
        "seconds": round(time.perf_counter() - t0, 3),
    }


def _is_encoderless(encoder: Any) -> bool:
    return encoder is None or bool(getattr(encoder, "is_no_encoder", False))


def _check_encoderless_dense_free(snapshot: AtlasSnapshot, encoder: Any) -> None:
    """An encoderless (BM25-only) reader only ever attaches to a dense-free snapshot."""
    if _is_encoderless(encoder) and bool(getattr(snapshot, "dense_loaded", True)):
        raise ValueError(
            "encoderless / _NoEncoder reader cannot attach to a dense-loaded snapshot; "
            "load with load_dense=False (fail-closed)"
        )


def _publication_destination(directory: str | Path) -> Destination:
    """`(resolved path key, physical directory identity)`; the identity is None only while the directory is
    absent. An existing directory whose identity cannot be read raises its OSError (never taken for absent)."""
    try:
        identity = _dir_identity(directory)
    except FileNotFoundError:
        identity = None
    return _disk_key(directory), identity


_ABORT_LOCK_TIMEOUT_S = 5.0  # a failed commit whose writer lock stays busy this long keeps its fence


@contextlib.contextmanager
def _authoritative_generation(
    directory: str | Path, destination: Destination, token: str | None, *, timeout_s: float = 120.0,
) -> Iterator[None]:
    """Hold the Tier-0 writer lock of `directory` while it provably is `destination` and its live manifest is
    exactly `token`, so no compliant writer can advance it before the publication decision made inside.

    Raises SnapshotConflict otherwise; an absent directory or a missing / empty token never matches."""
    def verify(stage: str) -> None:
        if destination[1] is None or _publication_destination(directory) != destination:
            raise SnapshotConflict(f"{directory} was redirected or replaced ({stage}); reads stay fenced")
        live = _disk_manifest_token(directory)
        if not _same_generation(live, token):
            raise SnapshotConflict(f"{directory} manifest is {live!r}, not the reconciled generation {token!r} "
                                   f"({stage}); reads stay fenced")
        if _publication_destination(directory) != destination:  # the token has no single owner
            raise SnapshotConflict(f"{directory} was redirected or replaced ({stage}); reads stay fenced")

    verify("before the writer lock")
    with _save_lock(directory, timeout_s=timeout_s):
        verify("under the writer lock")
        yield


class Atlas:
    """Free-flowing Latent Atlas: orient(query) + maintain() only."""

    def __init__(
        self,
        snapshot: AtlasSnapshot | None = None,
        encoder: Encoder | None = None,
        *,
        reader_fn: Callable[[str, OrientationResult], str] | None = None,
        kv_store: KvBankStore | None = None,
        kv_reader: NativeKvReader | None = None,
        kv_dir: str | Path | None = None,
        mmap: bool = False,
    ) -> None:
        if snapshot is None:
            # Fresh empty atlas; grow it with maintain(add_or_edit_sources=...).
            encoder = encoder or HashingEncoder(dim=256)
            snapshot = AtlasSnapshot(dim=encoder.dim, encoder_id=encoder.model_id)
        elif encoder is None:
            raise TypeError("Atlas(snapshot, encoder): an existing snapshot needs its encoder")
        # Read-side custody: never attach an encoder that did not build this snapshot (maintain()
        # re-checks write-side, refresh() re-checks every adopted generation).
        validate_encoder_for_snapshot(snapshot.encoder_id, snapshot.dim, encoder)
        _check_encoderless_dense_free(snapshot, encoder)
        self.snapshot = snapshot
        self.encoder = encoder
        # Optional co-evolved local latent reader hook (Milestone 2)
        self.reader_fn = reader_fn
        # Optional Tier 1 (persistent KV checkpoints). Absent -> orient/maintain are Tier-0 only.
        # `kv_dir` lets maintain() reopen an existing bank (no model weights) to revoke units.
        if kv_store is not None and kv_reader is not None and kv_store.fingerprint != kv_reader.fingerprint:
            raise ModelFingerprintMismatch("kv_reader fingerprint does not match the attached Tier-1 store")
        self.kv_store = kv_store
        self.kv_reader = kv_reader
        self.kv_dir = Path(kv_dir) if kv_dir is not None else None
        # Load mode for this reader's snapshots; refresh() reloads newer generations the same way.
        self._mmap = bool(mmap)
        self.last_tier1_revocation: dict[str, Any] | None = None
        # Ephemeral session scratchpad keyed by session_id -> (pin_version, epoch_id, data_version, seen_uids)
        self._sessions: dict[str, tuple[int, int, int, set[int]]] = {}
        self._session_lock = Lock()
        self._maintenance_lock = Lock()
        initial_state = _capture_engine_pin(snapshot)
        self._publication = Publication(Pin(initial_state.epoch_id, 0, initial_state))
        self._bm25_lock = Lock()
        self._bm25_cache: tuple[_EnginePinState, _BinaryBM25] | None = None
        self._bm25_lru: dict[int, tuple[weakref.ref[_EnginePinState], Any]] = {}
        self._bm25_inflight: dict[int, tuple[Event, list[Any]]] = {}
        self._paths_cache: tuple[_EnginePinState, _PathIndex] | None = None
        self._paths_lru: dict[int, tuple[weakref.ref[_EnginePinState], Any]] = {}
        self._paths_inflight: dict[int, tuple[Event, list[Any]]] = {}

    def head(self) -> Pin[_EnginePinState]:
        """Return the currently published immutable orientation pin."""
        return self._publication.head()

    def head_state(self) -> tuple[Pin[_EnginePinState], bool]:
        """Atomic `(published pin, disk-commit fenced)`: a fenced head must not release reads."""
        return self._publication.head_state()

    def _require_writable(self, op: str) -> None:
        """Fail closed before any mutation, whitening or persist by a read-only reader: an
        encoderless (BM25-only) reader or a dense-free (`load_dense=False`) snapshot."""
        if _is_encoderless(self.encoder):
            raise ValueError(
                f"{op}: encoderless (BM25-only) reader cannot mutate, whiten or persist a snapshot (fail-closed)"
            )
        if not bool(getattr(self.snapshot, "dense_loaded", True)):
            raise ValueError(
                f"{op}: snapshot was loaded with load_dense=False (BM25-only); it cannot be mutated, "
                "whitened or persisted (fail-closed)"
            )

    @classmethod
    def build_directory(
        cls,
        root_dir: str | Path,
        encoder: Encoder | None = None,
        exclude_paths: Iterable[str] = (),
        expected_root: str | Path | None = None,
        tokenizer_version: int = TOKENIZER_VERSION_CURRENT,
        scan_stats: dict[str, Any] | None = None,
        **snapshot_kwargs: Any,
    ) -> "Atlas":
        """Fresh atlas over `root_dir`; `tokenizer_version` pins the lineage's lexical tokenizer (v1 and
        v2 controls share this exact build path: same scan, chunking, epoch rotation and centering).
        `scan_stats` (optional) receives the scan's exclusion diagnostics."""
        enc = encoder or HashingEncoder(dim=256)
        scan = scan_directory_sources(
            str(root_dir), exclude_paths=exclude_paths, expected_root=expected_root,
            include_containers=bool(snapshot_kwargs.get("include_containers", False)), scan_stats=scan_stats,
        )
        if scan.errors:
            details = "; ".join(f"{sid}: {msg}" for sid, msg in scan.errors)
            raise OSError(f"directory scan failed: {details}")
        snap = AtlasSnapshot.build_from_sources(
            scan.sources, enc, empty_sources=scan.empty, tokenizer_version=tokenizer_version, **snapshot_kwargs,
        )
        return cls(snap, enc)

    @classmethod
    def from_directory(
        cls,
        root: str | Path,
        *,
        encoder: Encoder | None = None,
        atlas_dir: str | Path | None = None,
        extensions: Sequence[str] | None = None,
    ) -> "Atlas":
        """Fresh atlas over every readable file under `root` via maintain(); optionally saved.

        `extensions` (e.g. `[".py", ".md"]`, case-insensitive) restricts which files are ingested.
        Fails closed if `atlas_dir` already holds a snapshot (use `Atlas.load` + `maintain` to
        update an existing index with custody/KV revocation intact) or contains `root`. A snapshot
        another writer publishes there meanwhile, or one `atlas_dir` is redirected to, is never
        overwritten (`SnapshotConflict`).
        """
        root_p = Path(root).resolve()
        if not root_p.is_dir():
            raise ValueError(f"root {root_p} is not a directory")
        exclude_prefix: str | None = None
        if atlas_dir is not None:
            adir_p = Path(atlas_dir).resolve()
            dest_key = _disk_key(adir_p)  # destination identity, pinned before the absence check and the scan
            if adir_p == root_p or root_p.is_relative_to(adir_p):
                raise ValueError(f"atlas_dir {adir_p} must not equal or contain corpus root {root_p}")
            if (adir_p / "manifest.json").exists():
                raise FileExistsError(
                    f"atlas_dir {adir_p} already contains a snapshot; load and call maintain() to update it"
                )
            if adir_p.is_relative_to(root_p):
                exclude_prefix = adir_p.relative_to(root_p).as_posix() + "/"
        scan = scan_directory_sources(str(root_p))
        sources, empties = scan.sources, list(scan.empty)
        if exclude_prefix is not None:
            sources = [(sid, data) for sid, data in sources if not sid.startswith(exclude_prefix)]
            empties = [sid for sid in empties if not sid.startswith(exclude_prefix)]
        if extensions is not None:
            exts = tuple(e.lower() if e.startswith(".") else f".{e.lower()}" for e in extensions)
            sources = [(sid, data) for sid, data in sources if sid.lower().endswith(exts)]
            empties = [sid for sid in empties if sid.lower().endswith(exts)]
        atlas = cls(encoder=encoder)
        if sources or empties:
            # Observed empty files are recorded exactly as build_directory records them.
            # rotate_epoch freezes IDF, centering, and moments over the first ingest
            # (an empty snapshot has none to inherit).
            atlas.maintain(add_or_edit_sources=sources, empty_sources=empties, rotate_epoch=bool(sources))
        if atlas_dir is not None:
            # First publication CAS: save() refuses if a peer created the manifest after the absence
            # observed above, or if the path no longer resolves to the pinned destination.
            atlas.save(adir_p, expected_manifest_token=_ABSENT_MANIFEST_TOKEN, expected_disk_key=dest_key)
        return atlas

    @classmethod
    def load(
        cls,
        atlas_dir: str | Path,
        encoder: Encoder,
        *,
        edge_scorer: EdgeScorerFn | None = None,
        kv_store: KvBankStore | None = None,
        kv_reader: NativeKvReader | None = None,
        kv_dir: str | Path | None = None,
        mmap: bool = False,
        load_dense: bool = True,
    ) -> "Atlas":
        """`load_dense=False` opens no dense column (BM25-only readers; refresh() keeps the mode)."""
        snap = AtlasSnapshot.load(atlas_dir, edge_scorer=edge_scorer, mmap=mmap, load_dense=load_dense)
        return cls.from_loaded_snapshot(snap, encoder, kv_store=kv_store, kv_reader=kv_reader, kv_dir=kv_dir, mmap=mmap)

    @classmethod
    def from_loaded_snapshot(
        cls,
        snap: AtlasSnapshot,
        encoder: Encoder,
        *,
        kv_store: KvBankStore | None = None,
        kv_reader: NativeKvReader | None = None,
        kv_dir: str | Path | None = None,
        mmap: bool = False,
    ) -> "Atlas":
        """Wrap an already loaded (e.g. generation-pinned) snapshot; `__init__` applies the
        centralized `validate_encoder_for_snapshot` check (exactly `load()`'s)."""
        return cls(snap, encoder, kv_store=kv_store, kv_reader=kv_reader, kv_dir=kv_dir, mmap=mmap)

    def save(
        self, atlas_dir: str | Path, *, before_replace: Callable[[str], None] | None = None,
        expected_manifest_token: str | None = None, expected_disk_key: str | None = None,
    ) -> Path:
        """Persist the live snapshot; `before_replace(new_token)` runs under the Tier-0 writer
        lock after the CAS passes and before the manifest swap (e.g. Tier-1 revocation).
        `expected_manifest_token` / `expected_disk_key` pin the CAS base and the destination identity
        (see `AtlasSnapshot.save`). Refused (SnapshotConflict) to every destination while a durable commit
        is unresolved: the live snapshot may still hold what that commit withdrew."""
        with self._maintenance_lock:
            self._require_writable("save")
            self._require_fence_destination("save")
            owns_digest = _owns_serving_digest(self.snapshot, atlas_dir)
            out = self.snapshot.save(
                atlas_dir, before_replace=before_replace, expected_manifest_token=expected_manifest_token,
                expected_disk_key=expected_disk_key,
                # An owning save to a pinned destination binds the serving digest to that exact pin
                # instead of re-resolving the path after the swap; an export never rebinds.
                rebind_serving_dir=owns_digest and expected_disk_key is not None,
            )
            # The serving pin now mirrors the manifest bytes just committed: stamp their digest on the
            # head (same epoch/data_version only; the pinned content is unchanged, so no successor pin,
            # cache or session churn). Results copy the digest at construction, so each answer carries
            # exactly one consistent value. A save to a directory OTHER than the one this atlas was
            # loaded from (a backup/export) leaves the serving digest bound to the loaded directory.
            if not owns_digest:
                return out
            head = self._publication.head().payload
            digest = str(self.snapshot._loaded_manifest_sha256)
            if (
                digest and head.loaded_manifest_sha256 != digest
                and (int(head.epoch_id), int(head.data_version))
                == (int(self.snapshot.epoch_id), int(self.snapshot.data_version))
            ):
                object.__setattr__(head, "loaded_manifest_sha256", digest)
            return out

    def compact_retired_dense_rows(self, atlas_dir: str | Path) -> Path:
        """Compact the owning on-disk FP32 dense rows without changing logical Atlas state.

        The new manifest has the same epoch/data version, so keep the published serving pin's
        manifest digest synchronized. Callers must use the owning, already-loaded index directory.
        Refused (SnapshotConflict) while a durable commit is unresolved, exactly like `save`.
        """
        with self._maintenance_lock:
            self._require_writable("compact_retired_dense_rows")
            self._require_fence_destination("compact_retired_dense_rows")
            owns_digest = _owns_serving_digest(self.snapshot, atlas_dir)
            out = self.snapshot.compact_retired_dense_rows(atlas_dir)
            if not owns_digest:
                return out
            head = self._publication.head().payload
            digest = str(self.snapshot._loaded_manifest_sha256)
            if (
                digest and head.loaded_manifest_sha256 != digest
                and (int(head.epoch_id), int(head.data_version))
                == (int(self.snapshot.epoch_id), int(self.snapshot.data_version))
            ):
                object.__setattr__(head, "loaded_manifest_sha256", digest)
            return out

    def _tier1_store(self) -> KvBankStore | None:
        """Attached Tier-1 store, or an existing bank reopened from `kv_dir` (no model needed)."""
        if self.kv_store is None and self.kv_dir is not None and (self.kv_dir / "HEAD").exists():
            self.kv_store = KvBankStore.open_existing(self.kv_dir)
        return self.kv_store

    # ------------------------------------------------------------------
    # Job 1: maintain() — grow, update, enrich, withdraw, rotate
    # ------------------------------------------------------------------

    def _require_fence_destination(self, operation: str, destination: Destination | None = None) -> None:
        """Refuse any mutation or recovery that does not address the unresolved durable commit's own
        destination (`_maintenance_lock` held, so the fence cannot change until the caller finishes)."""
        pending = self._publication.pending_destination
        if pending is not None and not same_destination(pending, destination):
            raise SnapshotConflict(
                f"{operation}: a durable commit to {pending[0]} is unresolved; refresh() from that exact "
                "directory (or retry the commit there) first"
            )

    def _live_head_token(self, disk_key: str) -> str | None:
        """Manifest token of the generation the PUBLISHED head provably mirrors at `disk_key`, or None.

        `_disk_bases` alone is only CAS ancestry: it survives an in-memory mutation, whose published head carries
        no committed manifest digest. Only a head stamped with that very manifest mirrors the destination."""
        digest = self._publication.head().payload.loaded_manifest_sha256
        base = self.snapshot.__dict__.get("_disk_bases", {}).get(disk_key)
        return base if digest and base == f"sha256:{digest}" else None

    def _refuse_competing_generation(self, disk_key: str, disk_token: str) -> None:
        """Fenced `refresh()` only: refuse every generation of `disk_key` except one the unresolved commit itself
        tried to swap in, and the one the published head already mirrors (which replaces nothing).

        Any other was published by another writer, and may lack a withdrawal this Atlas or its unresolved commit
        made. Neither its counters, its lineage nor an earlier save of the head proves otherwise."""
        live = self._live_head_token(disk_key)
        if disk_token in self._publication.pending_tokens or (live is not None and disk_token == live):
            return
        raise SnapshotConflict(
            f"refresh: {disk_key} holds {disk_token!r}, which neither the unresolved commit nor the published head "
            "wrote; reads stay fenced. Retry the commit there, or, when another writer has advanced it, open it with a "
            "fresh Atlas.load() and replay the outstanding changes")

    def apply_whitening(
        self, shrinkage: str | float = "median_ridge", *, rebuild_graph: bool = True
    ) -> None:
        """Whiten the snapshot and atomically publish a fresh orientation pin."""
        with self._maintenance_lock:
            self._require_writable("apply_whitening")
            self._require_fence_destination("apply_whitening")
            expected = self._publication.head()
            with self.snapshot._lock:
                previous_state = self.snapshot.__dict__
                replacement: Pin[_EnginePinState] | None = None
                try:
                    self.snapshot.apply_whitening(shrinkage, rebuild_graph=rebuild_graph)
                    state = _capture_engine_pin(self.snapshot)
                    replacement = Pin(state.epoch_id, expected.version + 1, state)
                    if not self._publication.publish(expected, replacement):
                        raise RuntimeError("Atlas publication head changed during serialized maintenance")
                except BaseException:
                    if replacement is None or self._publication.head() is not replacement:
                        self.snapshot.__dict__ = previous_state
                    raise
            self._prune_sessions(self._publication.head().version)

    def maintain(
        self,
        *,
        add_or_edit_sources: Sequence[tuple[str, bytes]] = (),
        withdraw_sources: Sequence[str] = (),
        empty_sources: Iterable[str] = (),
        enrich: bool = False,
        rotate_epoch: bool = False,
        new_edge_scorer: EdgeScorerFn | None = None,
        max_subspans: int | None = None,
        min_bytes: int | None = None,
        max_bytes: int | None = None,
        overlap_bytes: int | None = None,
        persist_dir: str | Path | None = None,
        before_commit: Callable[[], None] | None = None,
        include_containers: bool | None = None,
    ) -> MaintenanceReport:
        """Continuously grow, edit, withdraw, enrich, or rotate the Atlas.

        With Tier 1 attached (or an existing bank at `kv_dir`), every retired unit's
        `binding_sha256` is durably revoked in Tier 1 after the candidate is fully built and
        BEFORE the new Tier-0 head is published, so a crash in between fails closed.

        `persist_dir` makes the change one transaction: reads are fenced, the candidate is
        saved (Tier-1 revocation runs under the writer lock after the CAS, before the manifest
        swap), then the new pin is adopted. A failure before the swap leaves disk and the live
        head unchanged; an unknown disk outcome keeps reads fenced until `refresh()` or a retry of that
        same `persist_dir`: every other destination (and any in-memory change) raises `SnapshotConflict`.
        A failure while the live head holds changes never saved there also keeps reads fenced, and only
        that retry resolves it (`refresh()` refuses a disk generation that lacks them). A retry that changes
        nothing commits nothing, so it raises `SnapshotConflict` too. A `persist_dir` another writer has
        republished meanwhile is always refused, fenced or not: nothing is merged. Open it with a fresh
        `Atlas.load()` and replay the outstanding changes there. So is one this Atlas left by adopting another
        directory's generation (`refresh()`): the live head no longer descends from what it holds.

        `before_commit()` (optional) runs only when the head changes, before any Tier-1
        revocation and before the head is published; with `persist_dir` it runs under the
        Tier-0 writer lock after the CAS and before the manifest swap. Raising from it aborts
        the transaction with zero revocation and zero swap.

        A `persist_dir` this Atlas has no recorded generation for (it never loaded from or saved to it) is
        a first publication: it is rejected before staging when a manifest already exists there (a foreign
        index is never overwritten and stays untouched), and otherwise publishes only while the manifest is
        still absent (CAS), so a concurrently created index is never clobbered either. The destination's
        resolved identity and its CAS base are pinned ONCE at entry and passed explicitly to `save()`: a
        destination that resolves elsewhere later, or a manifest appearing at a first-time destination,
        fails closed before any column is staged. After a commit `persist_dir` is the serving directory: the
        live pin carries its committed manifest digest, even when the Atlas was loaded from another directory.

        Omitted (None) `max_subspans` / `min_bytes` / `max_bytes` / `overlap_bytes` inherit the snapshot's
        persisted settings; explicit values are call-local and never change the persisted ones.
        """
        with self._maintenance_lock:
            # Write-side custody BEFORE any encode: an encoderless reader, a read-only legacy
            # compatibility attach, or a mismatched encoder never writes into this lineage.
            validate_encoder_for_snapshot(self.snapshot.encoder_id, self.snapshot.dim, self.encoder, for_write=True)
            self._require_writable("maintain")
            self.last_tier1_revocation = None
            store = self._tier1_store()
            store_root = getattr(store, "root", None)
            # Destination identity is resolved ONCE here and pinned through save(): never re-resolved.
            destination = None if persist_dir is None else _publication_destination(persist_dir)
            dest_key = None if destination is None else destination[0]
            self._require_fence_destination("maintain", destination)
            if dest_key is not None:  # before anything is staged or fenced
                self.snapshot._refuse_diverged_destination(dest_key)
            if dest_key is not None and store_root is not None and _disk_key(store_root) == dest_key:
                # Tier-1 revocation runs under the Tier-0 writer lock: one dir would self-deadlock.
                raise ValueError("persist_dir must differ from the Tier-1 KV bank directory")
            # Owner check BEFORE staging: without a recorded generation for `persist_dir`, an existing
            # manifest there belongs to an unrelated index.
            first_publication = (
                dest_key is not None and dest_key not in self.snapshot.__dict__.get("_disk_bases", {})
            )
            if first_publication and _disk_manifest_token(persist_dir) is not None:
                if self._publication.is_fenced:  # that commit landed after all, or another writer got there first
                    raise SnapshotConflict(
                        f"maintain: {persist_dir} was published while its first commit is unresolved; refresh() from "
                        "it, or, when another writer did, open it with a fresh Atlas.load() and replay the changes")
                raise ValueError(
                    f"persist_dir {persist_dir} already holds an index this Atlas was never bound to; "
                    "refusing to overwrite it (load that index, or choose an empty directory)"
                )
            expected = self._publication.head()
            with self.snapshot._lock:
                self.snapshot._ensure_raw_q8_validated()  # retain validated bit across no-op maintenance
                candidate = self.snapshot._fork_mutable()
                # The explicit CAS base save() enforces at the pinned destination: absent for a first
                # publication (a peer creating the manifest meanwhile is refused), else the generation
                # this candidate descends from there (loaded or last saved).
                cas_base = None
                if dest_key is not None:
                    cas_base = (_ABSENT_MANIFEST_TOKEN if first_publication
                                else candidate.__dict__.get("_disk_bases", {}).get(dest_key))
                    if cas_base is None:
                        raise SnapshotConflict(f"{persist_dir}: the recorded generation vanished; reload before saving")
                report = candidate._maintain_in_place(
                    add_or_edit_sources=add_or_edit_sources,
                    withdraw_sources=withdraw_sources,
                    empty_sources=empty_sources,
                    encoder=self.encoder if add_or_edit_sources else None,
                    max_subspans=max_subspans,
                    min_bytes=min_bytes,
                    max_bytes=max_bytes,
                    overlap_bytes=overlap_bytes,
                    enrich=enrich,
                    rotate_epoch=rotate_epoch,
                    new_edge_scorer=new_edge_scorer,
                    include_containers=include_containers,
                )
                changed = (
                    report.epoch_id != expected.payload.epoch_id
                    or report.data_version != expected.payload.data_version
                )
                if changed:
                    # Pin capture can allocate and validate many providers. Keep
                    # the live snapshot untouched until that entire step succeeds.
                    replacement_state = _capture_engine_pin(candidate)
                    replacement = Pin(
                        replacement_state.epoch_id,
                        expected.version + 1,
                        replacement_state,
                    )

                    def revoke_retired() -> None:
                        if before_commit is not None:
                            before_commit()
                        # Skip maps / unchanged verdicts were decided earlier: a container extractor
                        # that vanished or drifted since aborts here, before revocation or swap.
                        candidate._revalidate_container_extractors()
                        if store is None:
                            return
                        old_ids, new_ids = expected.payload.active_ids, replacement_state.active_ids
                        gone = [expected.payload.pointers[int(uid)] for uid in old_ids[~np.isin(old_ids, new_ids)]]
                        if gone:
                            self.last_tier1_revocation = revoke_tier1(
                                store,
                                gone,
                                reason=(
                                    f"atlas.maintain retired units -> tier0 "
                                    f"e{report.epoch_id}.v{report.data_version}"
                                ),
                            )

                    if persist_dir is None:
                        revoke_retired()
                        self._adopt_and_publish(candidate, expected, replacement)
                    else:
                        assert destination is not None and cas_base is not None
                        self._commit_to_disk(candidate, expected, replacement, Path(persist_dir), revoke_retired,
                                             destination=destination, cas_base=cas_base)
                elif self._publication.is_fenced:
                    raise SnapshotConflict(
                        "maintain: nothing changed, so nothing was committed and the unresolved durable commit still "
                        "fences reads; refresh() from its directory, or retry it there with its changes")
            self._prune_sessions(self._publication.head().version)
        return report

    def _commit_to_disk(
        self,
        candidate: AtlasSnapshot,
        expected: Pin[_EnginePinState],
        replacement: Pin[_EnginePinState],
        persist_dir: Path,
        before_replace: Callable[[], None],
        *,
        destination: Destination,
        cas_base: str,
    ) -> None:
        """Fence reads, durably save `candidate`, then adopt it (caller holds both locks).

        On failure the fence lifts ONLY when the disk holds, under the writer lock, exactly the
        generation the PUBLISHED head mirrors (its own committed manifest digest, never the CAS base:
        a head mutated in memory since its last save mirrors no disk generation, so its fence stays).
        Neither `disk_now != attempted` nor the exception raised proves the swap did not land: a rival may
        have published meanwhile. The attempted manifest token therefore joins the fence's pending ones as
        the last step before the swap, and `refresh()` later adopts one of exactly those. Success is adopted
        under that same lock, and only while the disk still holds the generation just committed.

        `destination` / `cas_base` are the destination identity and manifest CAS base pinned at
        maintain() entry; save() enforces the path and the base and never re-derives them from
        `persist_dir`. A first publication creates its directory here, BEFORE the fence exists, so an
        unresolved fence always names one physical directory and every later step must address it."""
        publication = self._publication
        dest_key = destination[0]
        live_token = self._live_head_token(dest_key)
        if destination[1] is None:
            persist_dir.mkdir(parents=True, exist_ok=True)
        established = _publication_destination(persist_dir)
        if (established[1] is None or established[0] != dest_key or destination[1] not in (None, established[1])
                or not persist_dir.is_dir()):
            raise SnapshotConflict(f"{persist_dir} was redirected or replaced before its commit; nothing was published")
        destination = established
        seq = publication.begin_commit(destination=destination)
        try:
            # rebind_serving_dir: the committed candidate goes live, so `persist_dir` becomes its serving
            # directory even when the Atlas was loaded from another one (else the pin would carry an empty
            # digest that a disk-backed MCP server rejects).
            candidate._save_impl(persist_dir, before_replace=lambda _token: before_replace(),
                                 _swap_intent=(publication, seq), expected_manifest_token=cas_base,
                                 expected_disk_key=dest_key, expected_dir_identity=destination[1],
                                 rebind_serving_dir=True)
            digest = str(candidate._loaded_manifest_sha256)
            committed = candidate.__dict__.get("_disk_bases", {}).get(dest_key)
            if not digest or committed != f"sha256:{digest}":  # the unified manifest CAS token format
                raise RuntimeError(
                    f"{persist_dir}: committed manifest digest {digest!r} does not match the recorded "
                    f"generation {committed!r} (fail-closed; reads stay fenced until refresh())"
                )
        except BaseException:
            # Changed, unreadable, still locked by a rival, or never mirrored by the live head: the fence stays.
            with contextlib.suppress(SnapshotConflict, OSError), _authoritative_generation(
                    persist_dir, destination, live_token, timeout_s=_ABORT_LOCK_TIMEOUT_S):
                publication.abort_commit(seq, disk_unchanged=True, destination=destination)
            raise
        # The pin was captured before save(): stamp the digest of the manifest bytes save() just
        # committed (never the pre-mutation digest). `replacement` is not yet published, so this
        # one-time write on the frozen payload is invisible to every reader.
        object.__setattr__(
            replacement.payload, "loaded_manifest_sha256", str(candidate._loaded_manifest_sha256),
        )
        with _authoritative_generation(persist_dir, destination, committed):
            previous_state = self.snapshot.__dict__
            self.snapshot._adopt_mutable(candidate)
            try:
                adopted = publication.finish_commit(expected, replacement, seq, destination=destination)
            except BaseException:
                if publication.head() is not replacement:
                    self.snapshot.__dict__ = previous_state
                raise
            if not adopted:
                self.snapshot.__dict__ = previous_state
                raise RuntimeError(
                    "Atlas publication head changed during a disk commit; reads stay fenced until refresh()"
                )
        with self._bm25_lock:
            self._bm25_cache = None
            self._paths_cache = None

    def _adopt_and_publish(
        self,
        candidate: AtlasSnapshot,
        expected: Pin[_EnginePinState],
        replacement: Pin[_EnginePinState],
        *,
        allow_epoch_jump: bool = False,
        allow_lineage_reset: bool = False,
        clear_fence: bool = False,
        destination: Destination | None = None,
    ) -> None:
        """Adopt `candidate` into the live snapshot and CAS-publish `replacement`; roll the
        snapshot back on any failure. Caller holds `_maintenance_lock` and the snapshot lock."""
        previous_state = self.snapshot.__dict__
        self.snapshot._adopt_mutable(candidate)
        try:
            published = self._publication.publish(
                expected, replacement, allow_epoch_jump=allow_epoch_jump,
                allow_lineage_reset=allow_lineage_reset, clear_fence=clear_fence, destination=destination,
            )
        except BaseException:
            # Only roll back if the CAS did NOT already commit `replacement` as head
            # (prevents post-commit KeyboardInterrupt from desyncing live buffers from head).
            if self._publication.head() is not replacement:
                self.snapshot.__dict__ = previous_state
            raise
        if not published:
            if self._publication.head() is not replacement:
                self.snapshot.__dict__ = previous_state
            raise RuntimeError("Atlas publication head changed during serialized maintenance")
        with self._bm25_lock:
            self._bm25_cache = None
            self._paths_cache = None

    def _prune_sessions(self, pin_version: int) -> None:
        with self._session_lock:
            stale = [
                sid
                for sid, (pv, _ep, _dv, _) in self._sessions.items()
                if pv != pin_version
            ]
            for sid in stale:
                self._sessions.pop(sid, None)

    def refresh(
        self,
        atlas_dir: str | Path,
        *,
        edge_scorer: EdgeScorerFn | None = None,
        allow_epoch_jump: bool = False,
        allow_lineage_reset: bool = False,
    ) -> bool:
        """Reader freshness: adopt a newer Tier-0 generation another process saved to `atlas_dir`.

        Returns False (no array reload) when the on-disk `(epoch_id, data_version)` and committed
        generation (`_same_generation`) equal the published pin's, True after adopting another
        generation (a same-version in-place rebuild, or another directory's manifest, included).
        Fails closed (`ValueError`) on an encoder mismatch, any version regression, or a lexical
        tokenizer change that is not a sanctioned lineage reset (a tokenizer is fixed per lineage).
        A jump of more than one epoch is refused (non-successor pin) unless `allow_epoch_jump`; either way failure leaves the reader
        untouched. Monotonic `(epoch_id, data_version)` is enforced within one build lineage;
        with `allow_lineage_reset`, a different on-disk `lineage_id` (a fresh in-place rebuild,
        whose versions restart) is adopted instead of refused. A successful adoption lifts any
        commit fence (memory now mirrors disk), and so does finding the disk still holding the
        exact generation the live head mirrors. Any other generation, whatever its version, lineage and the
        flags given, was not written by the unresolved commit and raises `SnapshotConflict`: retry that commit, or
        open the directory with a fresh `Atlas.load()` and replay the outstanding changes. A fence left by a
        durable commit is reconciled only against that commit's own directory: any other `atlas_dir`, and one
        redirected, replaced or republished during this call, raises `SnapshotConflict` and leaves the head and
        the fence untouched. The fence is cleared under the Tier-0 writer lock, against the exact live manifest.
        A path redirected or replaced while its generation loads raises `SnapshotConflict`, fenced or not.
        The CAS bases recorded for other directories survive an adoption, but another writer's generation does not
        descend from them: every later save or durable commit there raises `SnapshotConflict` (it could restore
        what that directory withdrew) until a `refresh()` from that directory. Recovering this Atlas's own
        unresolved commit changes no other directory's standing.
        """
        with self._maintenance_lock:
            destination = _publication_destination(atlas_dir)
            self._require_fence_destination("refresh", destination)

            fenced = self._publication.is_fenced  # stable: only this lock's holders set or clear it

            def lift_unchanged() -> None:
                """The disk holds exactly the generation the live head mirrors: a fenced writer whose commit
                never landed must not stay fenced forever."""
                if fenced:
                    with _authoritative_generation(atlas_dir, destination, cur_base):
                        if not self._publication.lift_fence(expected, destination=destination):
                            raise SnapshotConflict("refresh: the publication head changed; reads stay fenced")
                with self.snapshot._lock:  # the head IS that generation (e.g. a byte-identical replica)
                    self.snapshot._diverged_disk_keys = self.snapshot._diverged_disk_keys - {dkey}

            expected = self._publication.head()
            current = (expected.payload.epoch_id, expected.payload.data_version)
            cur_tv = int(expected.payload.tokenizer_version)
            cur_lineage = str(self.snapshot.__dict__.get("lineage_id", ""))
            dkey = destination[0]  # pinned at entry: never re-resolved
            # Only the published head's own manifest digest proves it mirrors the disk, fenced or not: a CAS base
            # retained for this directory outlives the head's move to another one.
            cur_base = self._live_head_token(dkey)

            def _check(
                epoch_id: int, data_version: int, disk_encoder: str, disk_token: str, disk_lineage: str,
                disk_tv: int,
            ) -> tuple[bool, bool]:
                """`(adopt, is_reset)` for ONE observed generation; every call decides both from its
                own inputs only (the pre-load and post-load observations never share state)."""
                if fenced:  # first: a competing generation is a conflict, whatever else is wrong with it
                    self._refuse_competing_generation(dkey, disk_token)
                try:  # the centralized rule (id only: the arrays are not loaded yet)
                    validate_encoder_for_snapshot(disk_encoder, None, self.encoder)
                except ValueError as exc:
                    raise ValueError(f"refresh: {atlas_dir} {exc}") from exc
                reset = allow_lineage_reset and disk_lineage != cur_lineage
                if reset:
                    return True, True  # a fresh rebuild: its versions (and tokenizer) restart, adopt it whole
                if int(disk_tv) != cur_tv:
                    raise ValueError(
                        f"refresh: {atlas_dir} tokenizer_version {disk_tv} != the published lineage's "
                        f"{cur_tv} (a lexical tokenizer is fixed per lineage)"
                    )
                if epoch_id < current[0] or data_version < current[1]:
                    raise ValueError(
                        f"refresh: on-disk Tier 0 e{epoch_id}.v{data_version} is older than "
                        f"the published e{current[0]}.v{current[1]}"
                    )
                if (epoch_id, data_version) != current:
                    return True, False
                # Same (epoch, data_version): only skip reload if it is the same committed generation.
                return not _same_generation(disk_token, cur_base), False

            if not _check(*_manifest_identity(atlas_dir))[0]:
                lift_unchanged()
                return False
            fresh = AtlasSnapshot.load(
                atlas_dir, edge_scorer=edge_scorer, mmap=self._mmap,
                load_dense=bool(getattr(self.snapshot, "dense_loaded", True)),  # BM25-only stays dense-free
            )
            fresh_base = str(fresh.__dict__.get("_disk_bases", {}).get(dkey, ""))
            # Fenced or not: what a redirected path loaded says nothing about the destination pinned at entry.
            if not fresh_base or not same_destination(destination, _publication_destination(atlas_dir)):
                raise SnapshotConflict(f"refresh: {atlas_dir} was redirected or replaced during the load; nothing "
                                       "was adopted")
            # A save may land between the manifest read and the load: re-check what was loaded, and
            # take the reset decision from the LOADED generation only (never from the pre-load read).
            fresh_adopt, fresh_is_reset = _check(
                int(fresh.epoch_id), int(fresh.data_version), str(fresh.encoder_id), fresh_base,
                str(fresh.__dict__.get("lineage_id", "")), int(fresh.tokenizer_version),
            )
            try:
                validate_encoder_for_snapshot(fresh.encoder_id, fresh.dim, self.encoder)
                _check_encoderless_dense_free(fresh, self.encoder)
            except ValueError as exc:
                raise ValueError(f"refresh: {atlas_dir} {exc}") from exc
            if not fresh_adopt:
                lift_unchanged()
                return False
            replacement_state = _capture_engine_pin(fresh)
            replacement = Pin(replacement_state.epoch_id, expected.version + 1, replacement_state)
            # Same lock order as save(): snapshot lock, then writer lock. An unfenced reader takes no disk lock.
            with self.snapshot._lock, (_authoritative_generation(atlas_dir, destination, fresh_base) if fenced
                                       else contextlib.nullcontext()):
                fresh._lock = self.snapshot._lock  # adopt as a mutable fork of the live snapshot
                # `fresh` knows only `atlas_dir`: keep every other directory's CAS obligation. This Atlas's own
                # unresolved commit descends from whatever the live head does; any other generation from none of them.
                bases = self.snapshot.__dict__.get("_disk_bases", {})
                own = fenced and fresh_base in self._publication.pending_tokens
                fresh._diverged_disk_keys = frozenset(
                    {*self.snapshot._diverged_disk_keys, *(() if own else bases)} - {dkey})
                fresh._disk_bases = {**bases, **fresh._disk_bases}
                self._adopt_and_publish(
                    fresh, expected, replacement, allow_epoch_jump=allow_epoch_jump,
                    allow_lineage_reset=fresh_is_reset, clear_fence=fenced, destination=destination,
                )
            self._prune_sessions(replacement.version)
            return True

    # ------------------------------------------------------------------
    # Job 2: orient(query) — 100% local, latent-only orientation + pointers
    # ------------------------------------------------------------------

    def _orient_once(
        self,
        query: str,
        q_raw: np.ndarray,
        state: _EnginePinState,
        *,
        k: int,
        n_seeds: int,
        steps: int | None,
        alpha: float,
        frontier_cap: int,
        edge_budget: int | None,
        transport_quota: int,
        empty_seed_floor: float,
        drop_warn_threshold: float,
        max_per_source: int | None = None,
        sha_index: _BinaryBM25 | None = None,
        center_multivec: bool = False,
        exclude_units: set[int] | None = None,
        rank_score_sink: dict[int, np.ndarray] | None = None,
        precomputed_dense: np.ndarray | None = None,
        eligible_mask: np.ndarray | None = None,
        dense_transport: bool = False,
        edge_ledger: _EdgeLedger | None = None,
        lazy_sink: dict[int, _LazyQueryPass] | None = None,
    ) -> OrientationResult:
        """`eligible_mask` (optional) is the caller's shared `_ranking_eligibility` mask; it must already
        exclude `exclude_units` and replaces the per-unit dense masking.

        `precomputed_dense` (evidence-set only) is the caller's exact `state.z_matrix @
        state.center_vector(q_raw)` column for THIS pin; it is copied before any seed masking.

        `sha_index` (THIS pin's `_BinaryBM25`, evidence-set only) collapses exact-sha256 copies BEFORE the
        dense seed window is truncated and keeps one seed per group, so copies cannot fill the seeds.

        With `max_per_source`, the dense window is unioned with the source-capped window
        (`_source_capped_dense_positions`: best `max_per_source` positive positions per active source,
        over exact-sha group representatives charged to `sha_index.sha_canonical_pos` when grouped), so
        one flooding source cannot crowd every other source out of the seeds. Uncapped calls skip it.

        `center_multivec` applies the pinned epoch transform (`center_rows` / `center_vector`) to both
        sides of the frontier multivector MaxSim instead of scoring raw multivectors against the raw query.

        `dense_transport` empties the sparse query signature, so neither seed selection nor frontier direct
        scores receive a lexical bonus; every dense, graph, diversity and eligibility step is unchanged.

        `edge_ledger` is the caller's shared edge allowance (default: a fresh one of `edge_budget`); the
        result reports the edges THIS lookup charged and is partial when any of its rows was denied.

        `lazy_sink` receives this pass's `_LazyQueryPass` under `id(state)`; the result does not depend on it."""
        if sha_index is not None and (
            not isinstance(sha_index, _BinaryBM25) or sha_index._state_ref() is not state
        ):
            raise ValueError("Invalid SHA index or index from another pin")
        sha_group = None if sha_index is None else sha_index.sha_group
        sha_canonical_pos = (
            sha_index.sha_canonical_pos if sha_index is not None and max_per_source is not None else None
        )
        steps = _resolve_steps(steps, dense_transport)  # a direct caller may forward the public default
        ledger = _EdgeLedger(edge_budget) if edge_ledger is None else edge_ledger
        spent0, denials0 = ledger.spent, ledger.denials
        t0 = time.perf_counter()
        _ensure_cartography(state)
        pinned_epoch = state.epoch_id
        pinned_ver = state.data_version
        active_ids_arr = state.active_ids
        # Graph eligibility = pinned membership minus explicit exclusions (never the dense
        # `eligible_mask`, whose extra policy would change transport); membership-only, O(|excluded|).
        excluded = _normalize_exclusions(exclude_units, len(state.id_to_pos))
        active_set = state.active_set if not excluded else _EligibleUnits(state.active_set, excluded)
        id_to_pos = state.id_to_pos

        n_act = state.n_active
        n_pub = state.public_n_units  # reported corpus size; `n_act` stays the array length
        if n_act == 0 or n_pub == 0:
            dt = (time.perf_counter() - t0) * 1000.0
            res = OrientationResult(
                query=query,
                orientation_text="Atlas is empty (0 active units). Ingest sources via maintain() first.",
                pointers=(),
                pointer_roles=(),
                pointer_scores=(),
                sufficiency_score=0.0,
                partial=False,
                epoch_id=pinned_epoch,
                data_version=pinned_ver,
                funnel=FunnelTelemetry(0, 0, 0, 0, 0.0, 0, 0, 0, dt),
                active_source_count=int(state._src_safe_mask.sum()),
            )
            return res

        # 1. Compute hybrid seed scores: epoch-centered dense + capped rare-IDF sparse
        q_cent = state.center_vector(q_raw)
        # [n_act]; a caller-cached column is copied so the -inf masking never touches the cache.
        dense_scores = (
            state.score_dense(q_cent) if precomputed_dense is None else np.array(precomputed_dense, copy=True)
        )
        dense_scores[~(state._pos_safe_mask if eligible_mask is None else eligible_mask)] = -np.inf
        for uid in excluded if eligible_mask is None else ():
            pos = int(id_to_pos[uid])
            if pos >= 0:
                dense_scores[pos] = -np.inf

        # Sparse posting match (bounded, zero raw source reads)
        q_sig = (
            {}
            if dense_transport
            else state.compute_sparse_sig(
                tokenize_generic(query, version=int(state.tokenizer_version))
            )
        )
        lex_hits: dict[int, float] = defaultdict(float)
        df_cap = effective_df_cap(len(state.active_ids), state.posting_df_cap)
        for term, wq in q_sig.items():
            # Cap check in O(1) BEFORE materializing; each accepted posting is materialized once.
            df = _posting_len(state.postings, term)
            if df == 0 or df > df_cap:
                continue
            plist = state.postings.get(term)
            if not plist:
                continue
            for uid, posted_weight in plist:
                if uid in active_set and state._pos_safe_mask[int(id_to_pos[uid])]:
                    wu = float(posted_weight)
                    if wu > 0.0:
                        lex_hits[uid] += wq * wu

        # Build hybrid seed pool: dense centered baseline + scale-calibrated sparse match.
        # Unit sparse signatures are L2-normalized over up to `sparse_top_l` terms, so a crisp
        # rare-term hit has raw dot product ~1/sqrt(L); scale by sqrt(L)/2 (capped at 1.0)
        # to restore [0, 1] scale parity with centered dense cosine across prose, code, and logs.
        top_d = min(max(n_seeds * 4, 32), n_act)
        sha_reps: np.ndarray | None = None
        if sha_group is not None:
            # The initial prefix is rank-ordered; every representative remains available to source caps.
            d_idx, sha_reps = _dense_sha_seed_positions(dense_scores, sha_group, top_d)
        elif top_d < n_act:
            d_idx = np.argpartition(-dense_scores, top_d - 1)[:top_d]
        else:
            d_idx = np.arange(n_act)
        if max_per_source is not None:
            src_pos, n_src = state._pos_src_idx, len(state._src_names)
            capped_scores = dense_scores
            capped_src_pos = src_pos
            if sha_group is not None:  # only each exact-sha group's representative may be a diversity pick
                capped_src_pos = src_pos[sha_canonical_pos]
                capped_scores = np.zeros_like(dense_scores)
                capped_scores[sha_reps] = dense_scores[sha_reps]
            d_idx = np.concatenate([d_idx, _source_capped_dense_positions(
                capped_scores, capped_src_pos, n_src, top_d, max_per_source)])

        lex_scale = 0.5 * math.sqrt(max(int(state.sparse_top_l), 1))
        lex_cal: dict[int, float] = {
            uid: min(float(lsc) * lex_scale, 1.0) for uid, lsc in lex_hits.items()
        }
        seed_cand: dict[int, float] = {}
        for pos in d_idx:
            uid = int(active_ids_arr[pos])
            if uid in excluded or not state._pos_safe_mask[pos]:
                continue
            seed_cand[uid] = max(float(dense_scores[pos]), 0.0)
        for uid, l_cal in lex_cal.items():
            pos = int(id_to_pos[uid])
            d_val = max(float(dense_scores[pos]), 0.0) if pos >= 0 else 0.0
            boosted = d_val + 0.85 * l_cal
            if boosted > seed_cand.get(uid, 0.0):
                seed_cand[uid] = boosted

        ranked_seeds = sorted(seed_cand.items(), key=lambda kv: (-kv[1], kv[0]))
        if sha_group is not None:  # one seed per exact-sha256 group (lexical hits can re-add copies)
            seen_g: set[int] = set()
            ranked_seeds = [(u, sc) for u, sc in ranked_seeds
                            if (g := int(sha_group[int(id_to_pos[u])])) not in seen_g and not seen_g.add(g)]
        max_seed_score = ranked_seeds[0][1] if ranked_seeds else 0.0

        # Empty-seed floor short-circuit (explicit abstain, never noisy pointers)
        if not ranked_seeds or max_seed_score < empty_seed_floor:
            dt = (time.perf_counter() - t0) * 1000.0
            res = OrientationResult(
                query=query,
                orientation_text=(
                    f"INSUFFICIENT_SIGNAL: No active Atlas units cleared the seed threshold "
                    f"(max_seed={max_seed_score:.3f} < {empty_seed_floor:.3f}) across {n_pub} units. "
                    f"Try rephrasing with broader concepts or verify corpus coverage."
                ),
                pointers=(),
                pointer_roles=(),
                pointer_scores=(),
                sufficiency_score=0.0,
                partial=False,
                epoch_id=pinned_epoch,
                data_version=pinned_ver,
                funnel=FunnelTelemetry(n_pub, 0, 0, 0, 0.0, 0, 0, 0, dt),
                active_source_count=int(state._src_safe_mask.sum()),
            )
            return res

        if max_per_source is None:
            chosen_seeds = ranked_seeds[: min(n_seeds, frontier_cap)]
        else:
            # Charge seeds to the source that final exact-SHA canonicalization will actually return.
            def seed_source(uid: int) -> str:
                if sha_canonical_pos is not None:
                    pos = int(sha_canonical_pos[int(id_to_pos[uid])])
                    uid = int(active_ids_arr[pos])
                return state.pointers[uid].source_id

            chosen_seeds = [ranked_seeds[i] for i in _cap_per_source(
                (seed_source(uid) for uid, _ in ranked_seeds),
                min(n_seeds, frontier_cap), max_per_source,
            )]
        # Sharp softmax temperature on seed weights to preserve top anchors cleanly
        s_max = chosen_seeds[0][1]
        seed_weights = {
            uid: math.exp(8.0 * (sc - s_max)) for uid, sc in chosen_seeds
        }
        seed_id_set = frozenset(seed_weights.keys())

        # 2. Bounded, latent-only truncated sparse diffusion via peers' atlas_transport.diffuse
        tr = _diffuse_charged(
            seed_weights,
            state.rows,
            active_set,
            ledger,
            alpha=alpha,
            steps=steps,
            cap=frontier_cap,
            max_degree=state.max_degree,
        )

        # 3. Calibrated frontier ranking with anchor-bridge pairing & near-duplicate suppression:
        #    (a) Compute direct evidence score + log-compressed multi-hop diffusion mass.
        #    (b) Compute explicit 1-hop bridge affinity from the top-3 strongest anchor seeds
        #        so crisp bridges from the primary anchor are not diluted across noisy tail seeds.
        #    (c) Apply mild latent MMR (near-duplicate suppression when z_i . z_j > 0.92) so
        #        small open budgets (k=6..12) don't waste slots on redundant copies of hop-1.
        frontier = {
            uid: mass for uid, mass in tr.frontier
            if uid not in excluded and state._pos_safe_mask[int(id_to_pos[uid])]
        }
        frontier_ids = list(frontier.keys())
        tr = replace(tr, frontier=tuple(frontier.items()))
        log_masses = {
            uid: math.log1p(float(frontier[uid]) * 200.0)
            for uid in frontier_ids
        }
        max_lmass = max(log_masses.values()) if log_masses else 1.0

        # Anchor-bridge bonus from top-3 strongest seeds' outgoing co-inspection edges
        # (Strictly disabled when steps <= 0 so seed-only ablations are 100% graph-free.)
        anchor_bridge: dict[int, float] = {}
        if steps > 0:
            top3_seeds = [uid for uid, _ in chosen_seeds[:3]]
            for rank_s, s_uid in enumerate(top3_seeds):
                s_decay = 1.0 / (1.0 + 0.35 * rank_s)
                row_s = ledger.row(state.rows, s_uid)
                if row_s is None:
                    break  # the shared allowance is exhausted: keep the anchors read so far
                if not row_s:
                    continue
                r_max = max(row_s.values())
                for dst, w_edge in row_s.items():
                    if dst not in active_set or dst == s_uid:
                        continue
                    val = s_decay * (float(w_edge) / max(float(r_max), 1e-9))
                    if val > anchor_bridge.get(dst, 0.0):
                        anchor_bridge[dst] = val

        direct_scores: dict[int, float] = {}
        rank_scores: dict[int, float] = {}
        q_mv = q_cent if center_multivec else q_raw

        def direct_score(uid: int) -> float:
            pos = int(id_to_pos[uid])
            d_cent = float(dense_scores[pos]) if pos >= 0 else 0.0
            mv = state.multivec(uid)
            if center_multivec and mv.shape[0] > 0:
                mv = state.center_rows(mv)
            mv_max = d_cent if mv.shape[0] == 0 else float(np.max(mv @ q_mv))
            return (
                0.45 * max(d_cent, 0.0)
                + 0.20 * max(mv_max, 0.0)
                + 0.35 * lex_cal.get(uid, 0.0)
            )

        if lazy_sink is not None:
            window = {int(active_ids_arr[pos]) for pos in d_idx if dense_scores[pos] > 0.0}
            lazy_sink[id(state)] = _LazyQueryPass(
                seeds=tuple(uid for uid, _ in chosen_seeds), dense_lane=frozenset(window & seed_id_set),
                lexical_lane=frozenset(lex_cal), direct_score=direct_score,
            )

        for uid in frontier_ids:
            norm_lmass = log_masses[uid] / max(max_lmass, 1e-12)
            ab_val = anchor_bridge.get(uid, 0.0)
            direct_scores[uid] = direct_score(uid)
            if steps <= 0:
                rank_scores[uid] = direct_scores[uid]
            else:
                rank_scores[uid] = (
                    0.45 * norm_lmass
                    + 0.35 * direct_scores[uid]
                    + 0.20 * ab_val
                )

        if sha_group is not None:  # one frontier rep per exact-sha256 group (seed first) before the budget cut
            rep_of: dict[int, int] = {}
            for uid in frontier_ids:
                g = int(sha_group[int(id_to_pos[uid])])
                cur = rep_of.get(g)
                if cur is None or (uid not in seed_id_set, -rank_scores[uid], uid) < (
                        cur not in seed_id_set, -rank_scores[cur], cur):
                    rep_of[g] = uid
            keep = set(rep_of.values())
            frontier = {uid: mass for uid, mass in frontier.items() if uid in keep}
            frontier_ids = list(frontier.keys())
            tr = replace(tr, frontier=tuple(frontier.items()))

        if rank_score_sink is not None:
            full_rank_scores = np.zeros(n_act, dtype=np.float64)
            for uid, score in rank_scores.items():
                full_rank_scores[int(id_to_pos[uid])] = float(score)
            rank_score_sink[id(state)] = full_rank_scores

        # Greedy latent diversity selection over frontier (suppresses near-duplicate copies)
        eff_quota = min(max(transport_quota, 0), k)
        base_pool = select_candidates(
            tr,
            rank_scores,
            seed_id_set,
            budget=min(len(frontier_ids), max(k * 2, k + 8)),
            transport_quota=min(eff_quota * 2, min(len(frontier_ids), max(k * 2, k + 8))),
            allow_partial=True,
        )
        # Ensure we pick top direct anchors AND top non-seed bridges without near-duplicate collapse
        ordered_pool = sorted(base_pool, key=lambda uid: (-rank_scores[uid], uid))
        selected_sorted: list[int] = []
        selected_vecs: list[np.ndarray] = []

        def _is_near_dup(uid: int, thresh: float = 0.92) -> bool:
            zv = state.z_for(uid)
            for sv in selected_vecs:
                if float(np.dot(zv, sv)) > thresh:
                    return True
            return False

        # First guarantee up to eff_quota strong non-seed bridges (from top-3 anchors / frontier)
        non_seed_pool = [
            uid for uid in ordered_pool if uid not in seed_id_set
        ]
        seed_pool = [uid for uid in ordered_pool if uid in seed_id_set]

        # Interleave: guarantee strong top direct anchors first, then strong non-seed bridges
        n_direct_first = min(len(seed_pool), max(1, k - eff_quota))
        for uid in seed_pool:
            if len(selected_sorted) >= n_direct_first:
                break
            if not _is_near_dup(uid):
                selected_sorted.append(uid)
                selected_vecs.append(state.z_for(uid))
        # Rank non-seed bridges by combined anchor-bridge + transport + direct score
        non_seed_ranked = sorted(
            non_seed_pool,
            key=lambda uid: (
                -(0.45 * anchor_bridge.get(uid, 0.0) + 0.35 * (log_masses[uid] / max(max_lmass, 1e-12)) + 0.20 * direct_scores[uid]),
                uid,
            ),
        )
        bridges_added = 0
        for uid in non_seed_ranked:
            if len(selected_sorted) >= k or bridges_added >= eff_quota:
                break
            if uid not in selected_sorted and not _is_near_dup(uid):
                selected_sorted.append(uid)
                selected_vecs.append(state.z_for(uid))
                bridges_added += 1
        for uid in ordered_pool:
            if len(selected_sorted) >= k:
                break
            if uid not in selected_sorted and not _is_near_dup(uid):
                selected_sorted.append(uid)
                selected_vecs.append(state.z_for(uid))
        # Backfill if near-dup filter left < k slots
        for uid in ordered_pool:
            if len(selected_sorted) >= k:
                break
            if uid not in selected_sorted:
                selected_sorted.append(uid)
        if max_per_source is not None:
            # Keep in-cap picks in priority order; replace over-cap picks from the ranked frontier
            picked = set(selected_sorted)
            priority = selected_sorted + [
                uid for uid in sorted(frontier_ids, key=lambda u: (-rank_scores[u], u))
                if uid not in picked
            ]
            selected_sorted = [priority[i] for i in _cap_per_source(
                (state.pointers[uid].source_id for uid in priority), k, max_per_source
            )]

        selected_sorted = sorted(selected_sorted, key=lambda uid: (-rank_scores[uid], uid))

        # Resolve verified pointers directly from snapshot table (never text-generated)
        ptrs = tuple(state.pointers[uid] for uid in selected_sorted)
        roles = tuple(
            "direct" if uid in seed_id_set else "bridge" for uid in selected_sorted
        )
        scores = tuple(float(rank_scores[uid]) for uid in selected_sorted)

        # Calibrated sufficiency signal (combines top seed strength + diffusion focus)
        top_mass = sum(frontier.get(uid, 0.0) for uid in selected_sorted[:4])
        suff = float(
            max(0.0, min(1.0, 0.65 * min(max_seed_score / 0.65, 1.0) + 0.35 * top_mass))
        )
        dropped_total = float(sum(tr.dropped_mass))
        is_partial = bool(ledger.denials > denials0 or dropped_total > drop_warn_threshold)
        census = _path_census(state, sorted(frontier_ids, key=lambda u: (-rank_scores[u], u)))

        # Build concise, free-form planner orientation (ZERO raw file text read!)
        direct_srcs = Counter(
            p.source_id for p, r in zip(ptrs, roles) if r == "direct"
        )
        bridge_srcs = Counter(
            p.source_id for p, r in zip(ptrs, roles) if r == "bridge"
        )
        direct_summary = ", ".join(
            f"{_esc_prose(src)} ({cnt})" for src, cnt in direct_srcs.most_common(4)
        )
        bridge_summary = ", ".join(
            f"{_esc_prose(src)} ({cnt})" for src, cnt in bridge_srcs.most_common(4)
        )
        # Surface top shared rare corpus signals from selected latent signatures (latent-only!)
        bm25 = self._bm25_for(state)
        # Prose custody: v3+ pins only (like `_bridge_facts`). v1/v2 pins never ran whole-source v3
        # assignment redaction, so a partial v2 scrub (`api_key: blue <word>`) can leave a trailing
        # value word in the vocabulary; they emit no neighborhood terms. On v3+ pins proposing units
        # and independent witnesses both count only sources passing `_src_v3_safe_mask` BEFORE any
        # ranking, and every term passes the v3 clue + egress checks.
        clue_ok = (int(state.tokenizer_version) >= TOKENIZER_VERSION_V3
                   and int(bm25.tokenizer_version) >= TOKENIZER_VERSION_V3)
        src_v3_safe = _src_v3_safe_mask(state, bm25) if clue_ok else None
        sig_agg: Counter[str] = Counter()
        for uid in (selected_sorted[:8] if src_v3_safe is not None else ()):
            if not src_v3_safe[int(state._pos_src_idx[int(id_to_pos[uid])])]:
                continue  # a v3-masked source never proposes prose terms
            for term, w in state.sparse_signatures[uid].items():
                sig_agg[term] += w
        clue_terms: list[str] = []
        for term, _weight in sig_agg.most_common():
            if not (_safe_clue_term(term, version=TOKENIZER_VERSION_V3) and _egress_safe_term(term)):
                continue
            tid = bm25.lookup.get(term)
            if tid is None:
                continue
            postings = bm25.post_pos[int(bm25.off[tid]):int(bm25.off[tid + 1])]
            postings = postings[src_v3_safe[state._pos_src_idx[postings]]] if postings.size else postings
            if _independent_witnesses(state, bm25, postings) is not None:
                clue_terms.append(term)
                if len(clue_terms) >= 6:
                    break

        parts: list[str] = [
            f"Atlas e{pinned_epoch}.v{pinned_ver} ({n_pub} active units): "
            f"surfaced {len(ptrs)} candidate spans "
            f"({sum(r == 'direct' for r in roles)} direct, "
            f"{sum(r == 'bridge' for r in roles)} cross-doc bridges; hash-pinned)."
        ]
        if direct_summary:
            parts.append(f"Primary regions: {direct_summary}.")
        if bridge_summary:
            parts.append(
                f"Connected bridge targets (inspect alongside primary): {bridge_summary}."
            )
        if clue_terms:
            parts.append(f"Latent corpus terms in neighborhood: {', '.join(clue_terms)}.")
        # LOW_CONFIDENCE / PARTIAL_FRONTIER are recomputed once from the FINAL result (_coverage_honest).

        dt = (time.perf_counter() - t0) * 1000.0
        funnel = FunnelTelemetry(
            n_active_units=n_pub,
            n_seeds=len(seed_weights),
            frontier_size=len(tr.frontier),
            edges_examined=ledger.spent - spent0,
            dropped_mass_total=dropped_total,
            selected_total=len(ptrs),
            selected_direct_seeds=sum(r == "direct" for r in roles),
            selected_diffused_bridges=sum(r == "bridge" for r in roles),
            route_ms=dt,
        )
        result = OrientationResult(
            query=query,
            orientation_text=" ".join(parts),
            pointers=ptrs,
            pointer_roles=roles,
            pointer_scores=scores,
            sufficiency_score=suff,
            partial=is_partial,
            epoch_id=pinned_epoch,
            data_version=pinned_ver,
            funnel=funnel,
            path_census=census,
            active_source_count=int(state._src_safe_mask.sum()),
        )
        return result

    @staticmethod
    def _two_hop_lookups(
        *, k: int, n_seeds: int, hop2_quota: int, **common: Any
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Graph-free (`steps=0`) hop-1 / hop-2 lookup kwargs shared by every two-hop path.
        Hop 2 ranks k + q2 candidates so q2 NEW pointers exist even if all k hop-1 units recur."""
        lookup = dict(common, k=k, n_seeds=max(int(n_seeds), int(k)), steps=0, transport_quota=0)
        lookup2 = dict(lookup, k=k + hop2_quota, n_seeds=max(int(n_seeds), int(k) + int(hop2_quota)))
        return lookup, lookup2

    def _orient_sig_2hop_once(
        self,
        query: str,
        q_raw: np.ndarray,
        state: _EnginePinState,
        *,
        k: int,
        n_seeds: int,
        alpha: float,
        frontier_cap: int,
        edge_budget: int | None,
        empty_seed_floor: float,
        drop_warn_threshold: float,
        hop1_seeds: int,
        hop2_quota: int,
        sig_terms: int,
        max_per_source: int | None = None,
        center_multivec: bool = False,
        exclude_units: set[int] | None = None,
        edge_ledger: _EdgeLedger | None = None,
    ) -> OrientationResult:
        """Zero-LLM Tier-0 two-hop over one pin: hop-1 -> sparse-signature clue -> hop-2."""
        t0 = time.perf_counter()
        lookup, lookup2 = self._two_hop_lookups(
            k=k, n_seeds=n_seeds, hop2_quota=hop2_quota, alpha=alpha, frontier_cap=frontier_cap,
            edge_budget=edge_budget, edge_ledger=edge_ledger, empty_seed_floor=empty_seed_floor,
            drop_warn_threshold=drop_warn_threshold, max_per_source=max_per_source,
            center_multivec=center_multivec,
        )
        hop1 = self._orient_once(query, q_raw, state, exclude_units=exclude_units, **lookup)
        seeds = hop1.pointers[: int(hop1_seeds)]
        bm25 = self._bm25_for(state)
        clue = clean_clue(signature_clue(state, seeds, query, n_terms=sig_terms, bm25=bm25))
        out_clue = _vocab_clue_egress(state, bm25, clue)
        hop2: OrientationResult | None = None
        hop2_encode_ms = 0.0
        if clue:
            q2 = hop2_query(query, clue)
            encode_t0 = time.perf_counter()
            q2_raw = self.encoder.encode_queries([q2])[0]
            hop2_encode_ms = (time.perf_counter() - encode_t0) * 1000.0
            hop2 = self._orient_once(q2, q2_raw, state, exclude_units=exclude_units, **lookup2)
        ptrs, roles, scores, added = merge_two_hop(
            hop1, hop2, k=k, hop2_quota=hop2_quota, max_per_source=max_per_source
        )
        direct_n = sum(r == "direct" for r in roles)
        hop2_n = sum(r == "hop2" for r in roles)
        direct_srcs = Counter(p.source_id for p, r in zip(ptrs, roles) if r == "direct")
        direct_summary = ", ".join(f"{_esc_prose(src)} ({cnt})" for src, cnt in direct_srcs.most_common(4))
        parts = [
            f"Atlas e{state.epoch_id}.v{state.data_version} ({state.public_n_units} active units): "
            f"surfaced {len(ptrs)} candidate spans "
            f"({direct_n} direct, {hop2_n} hop-2; hash-pinned)."
        ]
        if direct_summary:
            parts.append(f"Primary regions: {direct_summary}.")
        if clue:
            hop2_srcs = Counter(p.source_id for p, r in zip(ptrs, roles) if r == "hop2")
            summary = ", ".join(f"{_esc_prose(src)} ({cnt})" for src, cnt in hop2_srcs.most_common(4))
            shown = f'clue "{out_clue}"' if out_clue else "clue withheld (pre-v3 tokenizer pin)"
            parts.append(
                f"Signature 2-hop ({len(seeds)} hop-1 units): {shown}; added {added} new "
                f"hop-2 span(s)" + (f": {summary}." if summary else ".")
            )
        else:
            parts.append("SIG_2HOP_NO_CLUE: no hop-2 lookup ran; pointers are hop-1 only.")
        funnel = replace(
            hop1.funnel,
            selected_total=len(ptrs),
            selected_direct_seeds=direct_n,
            selected_diffused_bridges=sum(r == "bridge" for r in roles),
            route_ms=max(0.0, (time.perf_counter() - t0) * 1000.0 - hop2_encode_ms),
            latent_clue=out_clue,
            hop2_added=added,
        )
        return replace(
            hop1,
            encode_ms=hop2_encode_ms,
            orientation_text=" ".join(parts),
            pointers=ptrs,
            pointer_roles=roles,
            pointer_scores=scores,
            funnel=funnel,
        )

    def _orient_deep_once(
        self,
        query: str,
        q_raw: np.ndarray,
        state: _EnginePinState,
        *,
        k: int,
        n_seeds: int,
        alpha: float,
        frontier_cap: int,
        edge_budget: int | None,
        empty_seed_floor: float,
        drop_warn_threshold: float,
        hop1_seeds: int,
        hop2_quota: int,
        max_new_tokens: int,
        max_composed_tokens: int,
        checkpoint_fn: Callable[[str], None] | None,
        max_per_source: int | None = None,
        center_multivec: bool = False,
        exclude_units: set[int] | None = None,
        edge_ledger: _EdgeLedger | None = None,
    ) -> OrientationResult:
        """Pure pinned latent two-hop over one Tier-0 pin (hop-1 -> Tier-1 clue -> hop-2)."""
        t0 = time.perf_counter()
        lookup, lookup2 = self._two_hop_lookups(
            k=k, n_seeds=n_seeds, hop2_quota=hop2_quota, alpha=alpha, frontier_cap=frontier_cap,
            edge_budget=edge_budget, edge_ledger=edge_ledger, empty_seed_floor=empty_seed_floor,
            drop_warn_threshold=drop_warn_threshold, max_per_source=max_per_source,
            center_multivec=center_multivec,
        )
        hop1 = self._orient_once(query, q_raw, state, exclude_units=exclude_units, **lookup)
        seeds = hop1.pointers[: int(hop1_seeds)]
        if hop1_seeds > 0 and not seeds:
            meta: dict[str, Any] = {"status": "hop1_empty", "seed_units": 0, "units_loaded": 0, "clue": ""}
        else:
            meta = dict(latent_hop_clue(  # own copy: the Tier-1 reader's dict is never mutated
                self.kv_store, self.kv_reader, seeds, query, max_new_tokens=max_new_tokens,
                max_composed_tokens=max_composed_tokens, checkpoint_fn=checkpoint_fn,
            ))
        status = meta["status"]
        clue = out_clue = ""
        if status in ("ok", "partial_memory"):
            raw_clue = meta.get("clue", "")
            clue = clean_clue(raw_clue)
            # Egress view: redact the FULL raw clue before the char cap (a secret straddling the cap
            # never leaves a partial prefix), then once more after it (the cap cannot form a new shape).
            out_clue = egress_clue(clean_clue(egress_clue(str(raw_clue))))
        hop2: OrientationResult | None = None
        hop2_encode_ms = 0.0
        if clue:
            q2 = hop2_query(query, clue)
            encode_t0 = time.perf_counter()
            q2_raw = self.encoder.encode_queries([q2])[0]
            hop2_encode_ms = (time.perf_counter() - encode_t0) * 1000.0
            hop2 = self._orient_once(q2, q2_raw, state, exclude_units=exclude_units, **lookup2)
        if clue:
            # Final fence: a clue whose memory was revoked while hop 2 ran is not released.
            used = set(meta.get("unit_keys_used", ()))
            used_bindings = {p.binding_sha256 for p in seeds if str(p.unit_id) in used}
            try:
                fenced = "revoked" if used_bindings & self.kv_store.revoked() else None
            except (BankIntegrityError, OSError) as exc:
                fenced, meta["error"] = "integrity_error", f"{type(exc).__name__}: {exc}"[:200]
            if fenced is not None:
                status = fenced
                meta["status"] = status
                meta["clue"] = ""
                meta.setdefault("error", "binding revoked before release")
                clue, out_clue, hop2 = "", "", None
        ptrs, roles, scores, added = merge_two_hop(
            hop1, hop2, k=k, hop2_quota=hop2_quota, max_per_source=max_per_source
        )
        meta["hop2_selected"] = sum(r == "hop2" for r in roles)
        meta["hop1_kept"] = len(ptrs) - meta["hop2_selected"]
        meta["clue"] = out_clue  # never the unfiltered Tier-1 clue

        parts = [hop1.orientation_text]
        if clue:
            hop2_srcs = Counter(p.source_id for p, r in zip(ptrs, roles) if r == "hop2")
            summary = ", ".join(f"{_esc_prose(src)} ({cnt})" for src, cnt in hop2_srcs.most_common(4))
            parts.append(
                f"Latent 2-hop (Tier-1 g{meta.get('tier1_generation')}, {meta.get('units_used', 0)} memory "
                f"units, {meta.get('composed_tokens', 0)} tokens): clue \"{out_clue}\"; added {added} new "
                f"hop-2 span(s)" + (f": {summary}." if summary else ".")
            )
        else:
            tag = "NO_CLUE" if status == "ok" else status.upper()
            if status == "no_memory" and meta.get("budget_omitted_count", 0):
                parts.append(
                    "LATENT_HOP_NO_MEMORY: the slot budget admitted none of the eligible "
                    f"Tier-1 units (budget_omitted={meta['budget_omitted_count']}); "
                    "no hop-2 lookup ran; pointers are hop-1 only."
                )
            else:
                parts.append(f"LATENT_HOP_{tag}: no hop-2 lookup ran; pointers are hop-1 only.")
        if status == "partial_memory":
            budget_omitted = int(meta.get("budget_omitted_count", 0) or 0)
            reader_dropped = max(0, int(meta.get("units_dropped", 0) or 0) - budget_omitted)
            parts.append(
                "LATENT_MEMORY_PARTIAL: only part of the selected Tier-1 memory was usable "
                f"(missing={len(meta['missing_units'])}, binding_mismatch={len(meta['binding_mismatch_units'])}, "
                f"revoked={len(meta['revoked_units'])}, budget_omitted={budget_omitted}, "
                f"reader_dropped={reader_dropped})."
            )
        funnel = replace(
            hop1.funnel,
            selected_total=len(ptrs),
            selected_direct_seeds=sum(r == "direct" for r in roles),
            selected_diffused_bridges=sum(r == "bridge" for r in roles),
            route_ms=max(0.0, (time.perf_counter() - t0) * 1000.0 - hop2_encode_ms),
            latent_clue=out_clue,
            hop2_added=added,
            deep_meta=meta,
        )
        return replace(
            hop1,
            orientation_text=" ".join(parts),
            pointers=ptrs,
            pointer_roles=roles,
            pointer_scores=scores,
            partial=bool(hop1.partial or status not in ("ok", "hop1_empty")),
            funnel=funnel,
            encode_ms=hop2_encode_ms,
        )

    def _get_or_build_pin_index(
        self,
        cache: dict[int, tuple[weakref.ref[_EnginePinState], Any]],
        inflight: dict[int, tuple[Event, list[Any]]],
        latest_attr: str,
        state: _EnginePinState,
        builder: Callable[[_EnginePinState], Any],
    ) -> Any:
        """Per-pin single-flight weak-referenced cache; retains ONLY the current head pin strongly
        while active in-flight reader pins share their cached index without leaking obsolete generations."""
        key = id(state)
        while True:
            with self._bm25_lock:
                latest = getattr(self, latest_attr)
                if latest is not None and latest[0] is state:
                    return latest[1]
                hit = cache.get(key)
                if hit is not None and hit[0]() is state:
                    if self._publication.head().payload is state:
                        setattr(self, latest_attr, (state, hit[1]))
                    return hit[1]
                wait = inflight.get(key)
                if wait is None:
                    evt = Event()
                    box: list[Any] = [None, None]  # [value, exc]
                    inflight[key] = (evt, box)
                    is_builder = True
                else:
                    evt, box = wait
                    is_builder = False
            if not is_builder:
                evt.wait()
                if box[1] is not None:
                    raise RuntimeError("pin index build failed") from box[1]
                if box[0] is not None:
                    return box[0]
                continue
            try:
                built = builder(state)

                def _evict(_ref: Any, k: int = key) -> None:
                    cache.pop(k, None)

                wref = weakref.ref(state, _evict)
                with self._bm25_lock:
                    cache[key] = (wref, built)
                    if self._publication.head().payload is state:
                        setattr(self, latest_attr, (state, built))
                box[0] = built
            except BaseException as exc:
                box[1] = exc
                raise
            finally:
                with self._bm25_lock:
                    inflight.pop(key, None)
                evt.set()
            return built

    def _bm25_for(self, state: _EnginePinState) -> _BinaryBM25:
        """Binary BM25 index cached strictly by immutable publication pin object identity."""
        return self._get_or_build_pin_index(
            self._bm25_lru, self._bm25_inflight, "_bm25_cache", state, _BinaryBM25
        )

    def _ranking_eligibility(
        self,
        state: _EnginePinState,
        receipts: tuple[_AnyReceipt, ...],
        follow_id: Any,
        *,
        query: str,
        subqueries: Sequence[str] = (),
        expand_exact_raw: bool = True,
    ) -> tuple[np.ndarray, set[int], tuple[int, ...], np.ndarray]:
        """The ONE owner of verified-open ranking eligibility: `(suppressed_mask, suppressed_uids,
        follow_uids, eligible_mask)`.

        Receipts are verified fail-closed and `follow_id` resolved by `_verify_opened_and_follow`
        (unchanged). Unless the request is occurrence-sensitive (`_occurrence_sensitive`) or
        `expand_exact_raw` is False, every exact-sha256 group of a verified RAW suppressed position
        also suppresses its other safe, active RAW occurrences: content already read is never
        re-ranked under another path. RANKING ONLY: `follow_uids` stays the verified occurrence and
        no receipt, witness or follow seed is created for an unread twin. Derived units neither seed
        nor receive expansion (identical pages and raw/derived digest collisions stay independent).
        `eligible_mask` is `state._pos_safe_mask` itself (never mutated) when nothing is suppressed."""
        suppressed_mask, suppressed_uids, follow_uids = _verify_opened_and_follow(state, receipts, follow_id)
        if not suppressed_uids:
            return suppressed_mask, suppressed_uids, follow_uids, state._pos_safe_mask
        safe = state._pos_safe_mask
        if expand_exact_raw and not _occurrence_sensitive(query, subqueries):
            bm25 = self._bm25_for(state)
            active_ids, pointers = state.active_ids, state.pointers

            def raw(pos: int) -> bool:
                return not isinstance(pointers[int(active_ids[pos])], DerivedPointer)

            seeds = np.flatnonzero(suppressed_mask & safe)
            seeds = seeds[bm25.sha_size[bm25.sha_group[seeds]] > 1]  # singleton groups have no twin
            groups = sorted({int(bm25.sha_group[p]) for p in seeds.tolist() if raw(p)})
            twins = [
                m for g in groups for m in bm25.sha_members(g).tolist()
                if safe[m] and not suppressed_mask[m] and raw(m)
            ]
            if twins:
                twin_pos = np.asarray(twins, dtype=np.int64)
                suppressed_mask[twin_pos] = True  # a fresh per-call array, never pin-owned
                suppressed_uids.update(int(u) for u in active_ids[twin_pos])
        return suppressed_mask, suppressed_uids, follow_uids, safe & ~suppressed_mask

    def _non_evidence_route(
        self,
        state: _EnginePinState,
        base_fn: Callable[[_EnginePinState, set[int] | None, np.ndarray], OrientationResult],
        *,
        query: str,
        q_raw: np.ndarray | None,
        opened_receipts: tuple[_AnyReceipt, ...],
        follow_id: Any,
        fuse: bool,
        k: int,
        hybrid_bm25: bool,
        folder_diversity: bool,
        max_per_source: int | None,
        rank_score_sink: dict[int, np.ndarray],
        dense_blind: bool,
        intent_query: str | None = None,
        intent_subqueries: Sequence[str] = (),
        graph_enabled: bool,
        edge_ledger: _EdgeLedger,
        lazy_sink: dict[int, _LazyQueryPass] | None = None,
        lazy_degree: int = 16,
        max_bridges: int = 0,
    ) -> OrientationResult:
        """Shared preparation + fusion/follow epilogue of the Deep, signature and ordinary non-evidence
        routes: ONE `_ranking_eligibility` per pin feeds the route's base ranking (`base_fn(state,
        exclude_units, eligible_mask)`), the hybrid fusion and the follow expansion. The follow expansion
        reads graph rows only on a `graph_enabled` route, from what the base ranking left in `edge_ledger`.
        With `lazy_sink`, the anchor bridges are added last, against the final direct pointers."""
        if opened_receipts or follow_id is not None:
            suppressed_mask, suppressed_uids, follow_uids, eligible_mask = self._ranking_eligibility(
                state, opened_receipts, follow_id,
                query=query if intent_query is None else intent_query,
                subqueries=intent_subqueries,
            )
        else:
            suppressed_mask, suppressed_uids, follow_uids, eligible_mask = None, set(), (), state._pos_safe_mask
        result = base_fn(state, suppressed_uids or None, eligible_mask)
        if fuse:
            result = self._fuse_hybrid(
                query, state, result, k=k, hybrid_bm25=hybrid_bm25, folder_diversity=folder_diversity,
                max_per_source=max_per_source, rank_score_sink=rank_score_sink, eligible_mask=eligible_mask,
                lazy_sink=lazy_sink,
            )
        if follow_uids and suppressed_mask is not None:
            denials0 = edge_ledger.denials
            result = self._merge_follow_expansion(
                result, state, self._bm25_for(state), follow_uids, suppressed_mask, k=k,
                max_per_source=max_per_source, query=query, q_raw=None if dense_blind else q_raw,
                allow_dense=not dense_blind, allow_graph=graph_enabled and not dense_blind,
                edge_ledger=edge_ledger,
            )
            if edge_ledger.denials > denials0:
                result = replace(result, partial=True)
        if lazy_sink is not None:
            result = self._add_lazy_bridges(
                state, result, lazy_sink.get(id(state)), eligible_mask, edge_ledger,
                degree=lazy_degree, max_bridges=max_bridges, follow_uids=follow_uids,
            )
        return result

    @staticmethod
    def _add_lazy_bridges(
        state: _EnginePinState,
        result: OrientationResult,
        query_pass: _LazyQueryPass | None,
        eligible_mask: np.ndarray | None,
        ledger: _EdgeLedger,
        *,
        degree: int,
        max_bridges: int,
        follow_uids: Sequence[int] = (),
    ) -> OrientationResult:
        """Lexical/dense agreement of the final direct pointers, plus the separate relational leads of three anchors:
        exact `degree` rows, built for this call over the pin and dropped with it. `pointers` is untouched.

        The anchors are the top seeds, preceded by the units of a followed receipt (its first three): those are opened,
        so they only propose leads and are never one.
        Each row's worst case is reserved in `ledger` before the builder runs; an anchor that does not fit ends the
        list (weaker anchors are not tried) and makes the result partial. Leads rank by `direct + 0.20 * bridge`;
        those already direct, ineligible (withheld or `opened`), or an exact or near copy of a listed span go."""
        if query_pass is None:  # nothing was seeded: no lane agreed and no lead can be scored
            return replace(result, pointer_agreement=(False,) * len(result.pointers))
        t0 = time.perf_counter()
        agreed = query_pass.dense_lane & query_pass.lexical_lane
        result = replace(result, pointer_agreement=tuple(p.unit_id in agreed for p in result.pointers))
        followed = [
            u for u in map(int, follow_uids[:3])
            if u in state.active_set and state._pos_safe_mask[int(state.id_to_pos[u])]
        ]
        anchors = tuple(dict.fromkeys((*followed, *query_pass.seeds)))[:3]
        row_bound = min(degree, state.n_active - 1)
        if max_bridges <= 0 or row_bound <= 0:
            return result
        fit = ledger.affordable_rows(len(anchors), row_bound)
        if fit < len(anchors):
            result = replace(result, partial=True)
        rows = state.build_exact_rows_readonly(anchors[:fit], degree=degree) if fit else {}
        ledger.spent += sum(map(len, rows.values()))

        proposals: dict[int, list[tuple[float, int, int]]] = defaultdict(list)  # (-bridge value, anchor rank, anchor)
        for rank_s, s_uid in enumerate(anchors[:fit]):
            s_decay = 1.0 / (1.0 + 0.35 * rank_s)
            r_max = max(rows[s_uid].values(), default=0.0)
            for dst, w_edge in rows[s_uid].items():
                proposals[dst].append((-(s_decay * (w_edge / max(r_max, 1e-9))), rank_s, s_uid))
        listed = {p.unit_id for p in result.pointers}
        if eligible_mask is None:  # the route read a pin whose cartography the base ranking then built
            eligible_mask = state._pos_safe_mask
        scores = {
            uid: query_pass.direct_score(uid) + 0.20 * -min(proposed)[0]
            for uid, proposed in proposals.items()
            if uid not in listed and eligible_mask[int(state.id_to_pos[uid])]
        }
        # Ranking / content-grouping ONLY (span-content digest, raw or derived): never receipt custody.
        hashes = {pointer_content_sha256(p) for p in result.pointers}
        vecs = [state.z_for(p.unit_id) for p in result.pointers]
        chosen: list[int] = []
        for uid in sorted(scores, key=lambda u: (-scores[u], u)):
            if len(chosen) >= max_bridges:
                break
            digest, z = pointer_content_sha256(state.pointers[uid]), state.z_for(uid)
            if digest in hashes or any(float(np.dot(z, v)) > 0.92 for v in vecs):
                continue
            chosen.append(uid)
            hashes.add(digest)
            vecs.append(z)
        via = tuple(tuple(s_uid for _, _, s_uid in sorted(proposals[uid])) for uid in chosen)
        named = {s_uid for v in via for s_uid in v}
        return replace(
            result,
            bridge_pointers=tuple(state.pointers[uid] for uid in chosen),
            bridge_via=via,
            bridge_anchors=tuple(state.pointers[uid] for uid in anchors if uid in named),
            funnel=replace(result.funnel, route_ms=result.funnel.route_ms + (time.perf_counter() - t0) * 1000.0),
        )

    def _paths_for(self, state: _EnginePinState) -> _PathIndex:
        """Path-prefix index cached strictly by immutable publication pin object identity."""
        return self._get_or_build_pin_index(
            self._paths_lru, self._paths_inflight, "_paths_cache", state, _PathIndex
        )

    def _with_unlisted(self, state: _EnginePinState, result: OrientationResult) -> OrientationResult:
        """Inside the pin: up to `_MAX_UNLISTED` active sources under the census prefixes that are NOT
        returned pointers, round-robin across prefixes (census order), reverse-lexicographic by
        basename within each prefix (so newer dated siblings surface next to older listed ones)."""
        if not result.path_census:
            return result
        by_prefix = self._paths_for(state).by_prefix
        listed = {p.source_id for p in result.pointers}
        tv = int(state.tokenizer_version)
        queues = [
            (s for s in by_prefix.get(prefix, ()) if s not in listed and not _is_public_secret_path(s, tv))
            for prefix, _ in result.path_census
        ]
        out: list[str] = []
        while queues and len(out) < _MAX_UNLISTED:
            alive = []
            for q in queues:
                sid = next(q, None)
                if sid is None:
                    continue
                alive.append(q)
                out.append(sid)  # prefixes partition sources: always distinct
                if len(out) >= _MAX_UNLISTED:
                    break
            queues = alive
        return replace(result, unlisted_siblings=tuple(out))

    def _fuse_hybrid(
        self,
        query: str,
        state: _EnginePinState,
        base: OrientationResult,
        *,
        k: int,
        hybrid_bm25: bool,
        folder_diversity: bool,
        max_per_source: int | None,
        rank_score_sink: dict[int, np.ndarray] | None = None,
        eligible_mask: np.ndarray | None = None,
        lazy_sink: dict[int, _LazyQueryPass] | None = None,
    ) -> OrientationResult:
        """RRF-fuse the dense/orient list with snapshot BM25, then reserve bounded folder slots.

        `eligible_mask` is the shared `_ranking_eligibility` mask (default: every safe position); both
        lists honor it BEFORE the BM25 pool is truncated."""
        _ensure_cartography(state)
        t0 = time.perf_counter()
        pool = max(k * 4, 40)
        tv = int(state.tokenizer_version)
        fuse_safe = state._pos_safe_mask if eligible_mask is None else eligible_mask
        lists: list[list[int]] = [
            [p.unit_id for p in base.pointers
             if fuse_safe[int(state.id_to_pos[p.unit_id])] and not _is_public_secret_path(p.source_id, tv)]
        ]
        if hybrid_bm25:
            lists.append([
                u for u in self._bm25_for(state).top(query, pool, safe_mask=fuse_safe)
                if not _is_public_secret_path(state.pointers[u].source_id, tv)
            ])
            if lazy_sink and (query_pass := lazy_sink.get(id(state))) is not None:
                lazy_sink[id(state)] = replace(query_pass, lexical_lane=frozenset(lists[1]))
        fused: dict[int, float] = {}
        for ranked in lists:
            for rank, uid in enumerate(ranked, start=1):
                fused[uid] = fused.get(uid, 0.0) + 1.0 / (_RRF_K + rank)
        order = sorted(fused, key=lambda u: (-fused[u], u))
        if rank_score_sink is not None:
            post_fusion = np.zeros(state.n_active, dtype=np.float64)
            for uid, score in fused.items():
                post_fusion[int(state.id_to_pos[uid])] = float(score)
            rank_score_sink[id(state)] = post_fusion
        if not order:
            return base
        priority: list[int] = []
        if folder_diversity:
            qualified = {_folder_of(state.pointers[u].source_id) for ranked in lists for u in ranked[:k]}
            max_reserved = min(k, max(2, k // 2))
            seen: set[str] = set()
            for uid in order:
                folder = _folder_of(state.pointers[uid].source_id)
                if folder in qualified and folder not in seen and len(priority) < max_reserved:
                    seen.add(folder)
                    priority.append(uid)
        chosen_set = set(priority)
        priority += [u for u in order if u not in chosen_set]
        if max_per_source is not None:
            priority = [priority[i] for i in _cap_per_source(
                (state.pointers[u].source_id for u in priority), k, max_per_source
            )]
        else:
            priority = priority[:k]
        final = [
            u for u in sorted(priority, key=lambda u: (-fused[u], u))
            if not _is_public_secret_path(state.pointers[u].source_id, tv)
        ]
        base_roles = {p.unit_id: r for p, r in zip(base.pointers, base.pointer_roles)}
        roles = tuple(base_roles.get(u, "direct") for u in final)
        dense_ids = set(lists[0])
        lex_ids = set(lists[1]) if len(lists) > 1 else set()
        fused_lanes = tuple(
            "hop2" if base_roles.get(u) == "hop2" else _origin_lane(
                u in lex_ids,
                u in dense_ids and base_roles.get(u) != "bridge",
                u in dense_ids and base_roles.get(u) == "bridge",
            )
            for u in final
        )
        final_ptrs = tuple(state.pointers[u] for u in final)
        src_counts = Counter(p.source_id for p in final_ptrs)
        src_summary = ", ".join(f"{_esc_prose(src)} ({cnt})" for src, cnt in src_counts.most_common(6))
        orient_text = (
            f"Surfaced {len(final_ptrs)} hash-pinned candidate span(s) across {len(src_counts)} source(s) "
            f"(hybrid_bm25={hybrid_bm25}, folder_diversity={folder_diversity}): {src_summary}."
        )
        fuse_ms = (time.perf_counter() - t0) * 1000.0
        return replace(
            base,
            orientation_text=orient_text,
            pointers=final_ptrs,
            pointer_roles=roles,
            pointer_lanes=fused_lanes,
            pointer_scores=tuple(fused[u] for u in final),
            path_census=_path_census(state, order),
            funnel=replace(
                base.funnel,
                selected_total=len(final),
                selected_direct_seeds=sum(r == "direct" for r in roles),
                selected_diffused_bridges=sum(r == "bridge" for r in roles),
                route_ms=float(base.funnel.route_ms) + fuse_ms,
            ),
        )

    def _signature_terms(self, state: _EnginePinState, bm25: _BinaryBM25, uid: int, top: int = 6,
                         *, witness_cache: dict[int, bool] | None = None) -> tuple[str, ...]:
        """Up to `top` highest-IDF terms of the unit's PERSISTED sparse signature (snapshot-only).

        Never emits raw rare tokens: a term must be in the signature, occur in >= 2 active units
        (even on 1-unit snapshots a df==1 literal can be a secret), and be identifier/word shaped
        (3..24 chars, letters with optional internal `_`, no digits, not credential/high-entropy).
        Egress custody matches the prose clue: v3+ pins only (v1/v2 pins return `()`, fail-closed like
        `_bridge_facts`); the unit's source and every independent witness must pass `_src_v3_safe_mask`,
        and each term must pass `_egress_safe_term` (strictest v3 rules)."""
        if (int(state.tokenizer_version) < TOKENIZER_VERSION_V3
                or int(bm25.tokenizer_version) < TOKENIZER_VERSION_V3):
            return ()
        src_v3_safe = _src_v3_safe_mask(state, bm25)
        pos = int(state.id_to_pos[uid]) if 0 <= int(uid) < len(state.id_to_pos) else -1
        if pos < 0 or not src_v3_safe[int(state._pos_src_idx[pos])]:
            return ()  # a v3-masked source never proposes pointer terms
        scored = []
        for term in state.sparse_signatures[uid]:
            tid = bm25.lookup.get(term)
            if (tid is None or int(bm25.df[tid]) < 2 or not _TERM_SHAPE.fullmatch(term)
                    or _secret_like(term, version=bm25.tokenizer_version) or not _egress_safe_term(term)):
                continue
            witnessed = witness_cache.get(tid) if witness_cache is not None else None
            if witnessed is None:
                postings = bm25.post_pos[int(bm25.off[tid]):int(bm25.off[tid + 1])]
                postings = postings[src_v3_safe[state._pos_src_idx[postings]]]
                witnessed = _independent_witnesses(state, bm25, postings) is not None
                if witness_cache is not None:
                    witness_cache[tid] = witnessed
            if witnessed:
                scored.append((-bm25.idf(tid), term))
        return tuple(t for _, t in sorted(scored)[:top])

    def _follow_neighbor_scores(
        self,
        state: _EnginePinState,
        bm25: _BinaryBM25,
        follow_uids: Sequence[int],
        suppressed_mask: np.ndarray,
        k: int,
        *,
        allow_dense: bool = True,
        allow_graph: bool = True,
        seed_query_scores: np.ndarray | None = None,
        exclude_follow_sources: bool = True,
        edge_ledger: _EdgeLedger | None = None,
    ) -> np.ndarray:
        """Bounded snapshot-derived neighbor scores for an explicitly followed verified receipt.

        Deterministically bounds seed work (<= 4 sorted active seed units; at most ONE aggregate
        mean-vector dense scan independent of source size) and strictly honors dense-blind and
        lexical-only channel policies. Zero raw disk reads, zero persistent state. The graph channel
        charges each seed row to `edge_ledger` (default: unrestricted) and stops at the first denial.
        """
        ledger = _EdgeLedger(None) if edge_ledger is None else edge_ledger
        out = np.zeros(state.n_active, dtype=np.float64)
        if not follow_uids or state.n_active == 0:
            return out
        _ensure_cartography(state)
        seeds = _safe_follow_units(state, follow_uids)
        eligible = state._pos_safe_mask & ~suppressed_mask
        if exclude_follow_sources:
            sources = {state._pos_src_idx[state.id_to_pos[int(u)]] for u in follow_uids if u in state.active_set}
            for src in sources:
                eligible[state._src_pos_idx[state._src_pos_off[src]:state._src_pos_off[src + 1]]] = False
        if not seeds or not np.any(eligible):
            return out

        # Witnesses depend on the pin and term, never on the proposing seed.
        witness_cache: dict[int, bool] = {}
        signatures: dict[int, tuple[str, ...]] = {}

        def priority(u: int) -> tuple[float, float, int]:
            rel = float(seed_query_scores[state.id_to_pos[u]]) if seed_query_scores is not None else 0.0
            terms = signatures[u] = self._signature_terms(state, bm25, u, top=12, witness_cache=witness_cache)
            mean = sum(bm25.idf(bm25.lookup[t]) for t in terms) / len(terms) if terms else 0.0
            return (rel if math.isfinite(rel) else 0.0, mean, -u)

        capped_seeds = heapq.nlargest(4, seeds, key=priority)
        bound = max(int(k) * 4, 32)
        channels: list[np.ndarray] = []

        if allow_graph:
            graph_raw = np.zeros(state.n_active, dtype=np.float64)
            for u in capped_seeds:
                row = ledger.row(state.rows, u)
                if row is None:
                    break
                for dst, w in row.items():
                    d_uid = int(dst)
                    if 0 <= d_uid < len(state.id_to_pos):
                        p = int(state.id_to_pos[d_uid])
                        if p >= 0 and eligible[p] and float(w) > 0.0 and float(w) > graph_raw[p]:
                            graph_raw[p] = float(w)
            channels.append(graph_raw)

        if allow_dense and state.dense_loaded:
            seed_vecs = [np.asarray(state.z_for(u), dtype=np.float32) for u in capped_seeds]
            agg = seed_vecs[0] if len(seed_vecs) == 1 else np.mean(np.stack(seed_vecs, axis=0), axis=0)
            norm = float(np.linalg.norm(agg.astype(np.float64)))
            if norm > 1e-8:
                agg = (agg / np.float32(norm)).astype(np.float32)
                dense_raw = np.asarray(state.score_dense(agg), dtype=np.float64)
                dense_raw[~eligible] = -np.inf
                channels.append(dense_raw)

        sig_terms: list[str] = []
        seen_sig: set[str] = set()
        for u in capped_seeds:
            for term in signatures[u]:
                if term not in seen_sig:
                    seen_sig.add(term)
                    sig_terms.append(term)
                if len(sig_terms) >= 24:
                    break
            if len(sig_terms) >= 24:
                break
        if sig_terms:
            bm25._ensure_path_index(state)
            lex_raw = bm25.scores_bm25f(" ".join(sig_terms), coord_weight=0.0, convex_idf=False)
            lex_raw[~eligible] = 0.0
        else:
            lex_raw = np.zeros(state.n_active, dtype=np.float64)
        channels.append(lex_raw)

        weight = 1.0 / float(len(channels))
        for chan in channels:
            pos = np.flatnonzero(eligible & np.isfinite(chan) & (chan > 0.0))
            if not pos.size:
                continue
            order = pos[np.lexsort((state.active_ids[pos], -chan[pos]))][:bound]
            out[order] += weight * (9.0 / (9.0 + np.arange(order.size, dtype=np.float64)))
        return out

    def _merge_follow_expansion(
        self,
        result: OrientationResult,
        state: _EnginePinState,
        bm25: _BinaryBM25,
        follow_uids: Sequence[int],
        suppressed_mask: np.ndarray,
        *,
        k: int,
        max_per_source: int | None,
        allow_dense: bool = True,
        allow_graph: bool = True,
        query: str = "",
        q_raw: np.ndarray | None = None,
        seed_query_scores: np.ndarray | None = None,
        edge_ledger: _EdgeLedger | None = None,
    ) -> OrientationResult:
        """Promote bounded snapshot-derived neighbors into non-evidence results within budget `k`,
        rebuilding prose and pointer-aligned fields from the final ordered selection."""
        if not follow_uids or k <= 0:
            return result
        if seed_query_scores is None and query:
            _ensure_cartography(state)
            bm25._ensure_path_index(state)
            lex = bm25.scores_bm25f(query, coord_weight=0.0, convex_idf=False)
            seed_query_scores = _seed_relevance(bm25, lex, None)
            if allow_dense and state.dense_loaded and q_raw is not None:
                centered = state.center_vector(q_raw)
                for u in _safe_follow_units(state, follow_uids):
                    seed_query_scores[state.id_to_pos[u]] += max(0.0, float(np.dot(state.z_for(u), centered)))
        follow_scores = self._follow_neighbor_scores(
            state, bm25, follow_uids, suppressed_mask, k, seed_query_scores=seed_query_scores,
            allow_dense=allow_dense, allow_graph=allow_graph, edge_ledger=edge_ledger,
        )
        pos = np.flatnonzero(follow_scores > 0.0)
        if not pos.size:
            return result
        order = pos[np.lexsort((state.active_ids[pos], -follow_scores[pos]))]
        existing_uids = {p.unit_id for p in result.pointers}
        # Ranking / content-grouping ONLY (span-content digest, raw or derived): never receipt custody.
        existing_hashes = {pointer_content_sha256(p) for p in result.pointers}
        src_counts = Counter(p.source_id for p in result.pointers)
        max_promote = min(max(1, k // 2), k)
        candidates: list[tuple[Pointer, float]] = []
        for p_idx in order.tolist():
            uid = int(state.active_ids[p_idx])
            if uid in existing_uids:
                continue
            ptr = state.pointers[uid]
            if pointer_content_sha256(ptr) in existing_hashes:
                continue
            if max_per_source is not None and src_counts[ptr.source_id] >= max_per_source:
                continue
            candidates.append((ptr, float(follow_scores[p_idx])))
            existing_uids.add(uid)
            existing_hashes.add(pointer_content_sha256(ptr))
            src_counts[ptr.source_id] += 1
            if len(candidates) >= max_promote:
                break
        if not candidates:
            return result
        keep_n = max(0, k - len(candidates))
        base_ptrs = list(result.pointers[:keep_n])
        base_roles = list(result.pointer_roles[:keep_n])
        base_scores = list(result.pointer_scores[:keep_n])
        base_lanes = list(result.pointer_lanes[:keep_n]) if len(result.pointer_lanes) == len(result.pointers) else []
        follow_lane = "hop2" if allow_dense else "lex"
        for ptr, sc in candidates:
            base_ptrs.append(ptr)
            base_roles.append("follow")
            base_scores.append(sc)
            if base_lanes:
                base_lanes.append(follow_lane)
        final_ptrs = tuple(base_ptrs[:k])
        final_roles = tuple(base_roles[:k])
        final_scores = tuple(base_scores[:k])
        src_summary = ", ".join(
            f"{_esc_prose(src)} ({cnt})" for src, cnt in Counter(p.source_id for p in final_ptrs).most_common(4)
        )
        follow_n = sum(r == "follow" for r in final_roles)
        hop2_n = sum(r == "hop2" for r in final_roles)
        rebuilt_text = (
            f"Atlas e{state.epoch_id}.v{state.data_version} ({state.public_n_units} active units): "
            f"surfaced {len(final_ptrs)} candidate spans ({len(final_ptrs) - follow_n - hop2_n} base, "
            f"{hop2_n} hop-2, {follow_n} follow; hash-pinned). Primary regions: {src_summary}."
        )
        funnel_kw: dict[str, Any] = dict(
            selected_total=len(final_ptrs),
            selected_direct_seeds=sum(r == "direct" for r in final_roles),
            selected_diffused_bridges=sum(r == "bridge" for r in final_roles),
        )
        if result.funnel.hop2_added is not None:
            funnel_kw["hop2_added"] = hop2_n
        if isinstance(result.funnel.deep_meta, Mapping):
            dm = dict(result.funnel.deep_meta)
            dm["hop2_selected"] = hop2_n
            dm["hop1_kept"] = max(0, len(final_ptrs) - hop2_n - follow_n)
            funnel_kw["deep_meta"] = dm
        return replace(
            result,
            orientation_text=rebuilt_text,
            pointers=final_ptrs,
            pointer_roles=final_roles,
            pointer_scores=final_scores,
            pointer_lanes=tuple(base_lanes[:k]) if base_lanes else (),
            funnel=replace(result.funnel, **funnel_kw),
        )

    def _bounded_rrf_once(
        self,
        query: str,
        subqueries: Sequence[str],
        vecs: np.ndarray,
        state: _EnginePinState,
        *,
        k: int,
        folder_diversity: bool,
        max_per_source: int | None,
        facets: Sequence[str] | None = None,
        inferred_facets: Sequence[str] = (),
        eligibility: tuple[np.ndarray, set[int], tuple[int, ...], np.ndarray],
        t0: float | None = None,
        allow_graph: bool = True,
        edge_ledger: _EdgeLedger | None = None,
    ) -> OrientationResult:
        """Pure bounded RRF (`A5_plain`, `c=8`, `coord_weight=0.0`, ordinary RSJ body/path IDF).

        Explicitly disables Cad21, rare/dense slot reserves, and all slot withholding (`main_cap = k`).
        `eligibility` is `_evidence_once`'s shared `_ranking_eligibility` tuple, applied before SHA
        representatives and rank truncation. Only the follow expansion reads graph rows: with
        `allow_graph`, charged to `edge_ledger`.
        """
        t0 = time.perf_counter() if t0 is None else t0
        ledger = _EdgeLedger(None) if edge_ledger is None else edge_ledger
        spent0, denials0 = ledger.spent, ledger.denials
        bm25 = self._bm25_for(state)
        _ensure_cartography(state)
        bm25._ensure_path_index(state)
        suppressed_mask, _suppressed_uids, follow_uids, eligible_safe_mask = eligibility
        safe = np.flatnonzero(eligible_safe_mask)
        groups = bm25.sha_group[safe]
        texts = (
            list(facets)
            if facets
            else [query, *dict.fromkeys(t for t in (*subqueries, *inferred_facets) if t != query)]
        )
        if not texts:
            raise ValueError("bounded_rrf requires at least one facet")
        vecs_arr = np.asarray(vecs, dtype=np.float32)
        if vecs_arr.ndim == 1:
            vecs_arr = vecs_arr[None, :]
        if vecs_arr.shape[0] != len(texts):
            raise ValueError(f"bounded_rrf expected {len(texts)} query vectors, got {vecs_arr.shape[0]}")

        n_groups = max(state.n_active, int(bm25.sha_size.size))
        representative = np.full(n_groups, -1, dtype=np.int64)
        lex_group_hit = np.zeros(n_groups, dtype=bool)

        def bounded_facet(lex: np.ndarray, dense: np.ndarray, first: bool) -> np.ndarray:
            out = np.zeros(state.n_active, dtype=np.float64)
            if safe.size == 0:
                return out

            def order(scores_arr: np.ndarray) -> np.ndarray:
                s_safe = scores_arr[safe]
                if not np.isfinite(s_safe).all():
                    raise ValueError("nonfinite ranking score in bounded_rrf")
                return safe[_dense_sha_seed_positions(s_safe, groups, int(safe.size))[0]]

            reps = order(dense)
            winners = order(lex)
            winners = winners[lex[winners] > 0.0]
            lexical = np.zeros(n_groups, dtype=np.float64)
            if winners.size:
                w_groups = bm25.sha_group[winners]
                lexical[w_groups] = 4.5 / (9 + np.arange(len(winners)))
                lex_group_hit[w_groups] = True
            rep_groups = bm25.sha_group[reps]
            if first:
                representative[rep_groups] = reps
            out[representative[rep_groups]] = (
                4.5 / (9 + np.arange(len(reps))) + lexical[rep_groups]
            )
            return out

        facet_arrays: list[np.ndarray] = []
        seed_query_scores = np.zeros(state.n_active, dtype=np.float64) if follow_uids else None
        n_texts = len(texts)
        for i, text_i in enumerate(texts):
            lex = bm25.scores_bm25f(text_i, coord_weight=0.0, convex_idf=False)
            dense = state.score_dense(state.center_vector(vecs_arr[i]))
            weight = 1.0 if n_texts == 1 else (0.5 if i == 0 else 0.5 / (n_texts - 1))
            if seed_query_scores is not None:
                seed_query_scores += _seed_relevance(bm25, lex, dense, i, n_texts)
            facet_arrays.append(weight * bounded_facet(lex, dense, i == 0))

        # Same left-to-right float64 order as `sum()`, without its intermediates; facet arrays stay unmutated.
        total = facet_arrays[0] if n_texts == 1 else facet_arrays[0].copy()
        for facet_i in facet_arrays[1:]:
            total += facet_i
        base_total = total
        follow_arr: np.ndarray | None = None
        if follow_uids and safe.size:
            follow_arr = np.zeros(state.n_active, dtype=np.float64)
            follow_raw = self._follow_neighbor_scores(
                state, bm25, follow_uids, suppressed_mask, k, seed_query_scores=seed_query_scores,
                allow_graph=allow_graph, edge_ledger=ledger,
            )
            follow_sources = {state.pointers[u].source_id for u in follow_uids}
            f_best = np.zeros(n_groups, dtype=np.float64)
            np.maximum.at(f_best, groups, follow_raw[safe])
            for g in np.flatnonzero((f_best > 0.0) & (representative >= 0)):
                pos = representative[g]
                if state.pointers[int(state.active_ids[pos])].source_id not in follow_sources:
                    follow_arr[pos] = 0.5 * f_best[g]
            total = base_total + follow_arr  # never in place: `total` may alias `facet_arrays[0]`

        pos_indices = np.flatnonzero(eligible_safe_mask & (total > 0.0))
        order = pos_indices[np.lexsort((state.active_ids[pos_indices], -total[pos_indices]))]
        order_ids = state.active_ids[order].tolist()
        folders = {u: _folder_of(state.pointers[u].source_id) for u in order_ids}
        qualified = set()
        requested = {query, *subqueries}
        best_groups: dict[str, int] = {}
        lanes: list[tuple[str | None, np.ndarray]] = list(zip(texts, facet_arrays, strict=True))
        if follow_arr is not None:  # an all-zero follow lane never qualifies a folder
            lanes.append((None, follow_arr))
        for name, scores in lanes:
            positive = pos_indices[scores[pos_indices] > 0.0]
            top = _top_k_deterministic(positive, scores, state.active_ids, k)
            qualified.update(folders[int(state.active_ids[p])] for p in top)
            if name is not None and name in requested and top.size:
                best_groups[name] = int(bm25.sha_group[top[0]])
        target = min(len(qualified), k, max(2, k // 2)) if k > 0 else 0
        selected: list[Pointer] = []
        seen_folders: set[str] = set()
        seen_hashes: set[str] = set()
        src_counts: Counter[str] = Counter()
        while len(selected) < k:
            reserve = folder_diversity and (k - len(selected) <= max(0, target - len(seen_folders)))
            pick: int | None = None
            for u in order_ids:
                ptr = state.pointers[u]
                # Ranking / content-grouping ONLY (`pointer_content_sha256`), never receipt custody.
                if (pointer_content_sha256(ptr) in seen_hashes
                        or (max_per_source is not None and src_counts[ptr.source_id] >= max_per_source)):
                    continue
                if pick is None:
                    pick = u
                if not reserve or (folders[u] in qualified and folders[u] not in seen_folders):
                    pick = u
                    break
            if pick is None:
                break
            ptr = state.pointers[pick]
            selected.append(ptr)
            seen_folders.add(folders[pick])
            seen_hashes.add(pointer_content_sha256(ptr))
            src_counts[ptr.source_id] += 1

        if len(selected) < k:
            for u in order_ids:
                ptr = state.pointers[u]
                if pointer_content_sha256(ptr) not in seen_hashes:
                    selected.append(ptr)
                    seen_hashes.add(pointer_content_sha256(ptr))
                    if len(selected) == k:
                        break

        ptrs = tuple(selected)
        final_pos = [int(state.id_to_pos[p.unit_id]) for p in selected]
        chosen_groups = {int(bm25.sha_group[p]) for p in final_pos}
        uncovered = any(best_groups.get(t) not in chosen_groups for t in requested)
        roles = (
            ("rrf",) * len(final_pos) if follow_arr is None else
            tuple("follow" if follow_arr[p] > 0 and follow_arr[p] >= base_total[p] else "rrf" for p in final_pos)
        )
        ptr_scores = tuple(float(total[p]) for p in final_pos)
        ptr_lanes = tuple("hybrid" if lex_group_hit[bm25.sha_group[p]] else "dense" for p in final_pos)
        dup_counts: list[int] = []
        sibling_out: list[tuple[str, ...]] = []
        for p_obj, pos_u in zip(selected, final_pos):
            g = int(bm25.sha_group[pos_u])
            members = bm25.sha_members(g)
            safe_members = members[state._pos_safe_mask[members]]
            dup_counts.append(max(0, int(safe_members.size) - 1))
            sibs = sorted(
                {
                    state.pointers[int(state.active_ids[int(m)])].source_id
                    for m in safe_members.tolist()
                    if state.pointers[int(state.active_ids[int(m)])].source_id != p_obj.source_id
                },
                reverse=True,
            )[:_MAX_SIBLINGS]
            sibling_out.append(tuple(sibs))

        src_summary = ", ".join(
            f"{_esc_prose(src)} ({cnt})" for src, cnt in Counter(p.source_id for p in selected).most_common(4)
        )
        text = (
            f"Surfaced {len(ptrs)} hash-pinned candidate span(s) across {len({p.source_id for p in ptrs})} "
            f"source(s) (bounded_rrf facets={len(texts)}, folder_diversity={folder_diversity}): {src_summary}."
            if ptrs else
            f"INSUFFICIENT_SIGNAL: No eligible Atlas units matched (bounded_rrf across {state.public_n_units} units)."
        )
        query_text = " ".join(texts)
        coverage, unshown, unjoined, uncov_terms = bm25.query_term_coverage(
            query, final_pos, state, score_arr=total, body_only=False,
        )
        zero_hit_terms, matched_terms_list = bm25.query_match_facts(
            query_text, final_pos, safe_only=True, max_matched_per_pos=None,
        )
        ptr_hot_bands, ptr_indexed_lines = _pointer_line_facts(
            state, ptrs, final_pos, total, bm25.sha_group, query=query_text, bm25=bm25,
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return OrientationResult(
            query=query,
            orientation_text=text,
            pointers=ptrs,
            pointer_roles=roles,
            pointer_lanes=ptr_lanes,
            pointer_scores=ptr_scores,
            sufficiency_score=max((float(base_total[p]) for p in final_pos), default=0.0),
            partial=ledger.denials > denials0,
            epoch_id=state.epoch_id,
            data_version=state.data_version,
            path_census=_path_census(state, order_ids[:_CENSUS_POOL]),
            sibling_sources=tuple(sibling_out),
            warnings=("UNCOVERED_FACET",) if uncovered else (),
            funnel=FunnelTelemetry(
                n_active_units=state.public_n_units,
                n_seeds=len(ptrs),
                frontier_size=len(order_ids),
                edges_examined=ledger.spent - spent0,
                dropped_mass_total=0.0,
                selected_total=len(ptrs),
                selected_direct_seeds=len(ptrs),
                selected_diffused_bridges=0,
                route_ms=dt_ms,
            ),
            pointer_terms=tuple(self._signature_terms(state, bm25, p.unit_id) for p in selected),
            pointer_dup_counts=tuple(dup_counts),
            uncovered_terms=uncov_terms,
            zero_hit_terms=zero_hit_terms,
            pointer_matched_terms=tuple(matched_terms_list),
            active_source_count=int(state._src_safe_mask.sum()),
            active_folder_counts=state._top_safe_folders,
            query_term_coverage=tuple((t, int(c), int(n)) for t, (c, n) in coverage.items()),
            unshown_term_sources=tuple(unshown.items()),
            unjoined_terms=unjoined,
            score_tail=_source_score_tail(state, total, None, k),
            pointer_hot_bands=ptr_hot_bands,
            pointer_indexed_lines=ptr_indexed_lines,
        )

    def _evidence_once(
        self,
        query: str,
        subqueries: Sequence[str],
        vecs: np.ndarray,
        state: _EnginePinState,
        *,
        k: int,
        hybrid_bm25: bool,
        folder_diversity: bool,
        max_per_source: int | None,
        residual: bool,
        orient_kw: dict[str, Any],
        facets: Sequence[str] | None = None,
        inferred_facets: Sequence[str] = (),
        q_anchor: np.ndarray | None = None,
        sig_2hop: bool = False,
        hop1_seeds: int = 2,
        hop2_quota: int = 3,
        sig_terms: int = 8,
        tail_sources: int = 0,
        dedup_revisions: bool = False,
        csr_tail: bool = False,
        lexical_only: bool = False,
        fusion_mode: str = "rrf",
        diversify_cad21: bool = True,
        dense_weight: float | None = None,
        opened_receipts: tuple[_OpenedReceipt, ...] = (),
        follow_id: Any = None,
        intent_query: str | None = None,
        intent_subqueries: Sequence[str] | None = None,
        edge_ledger: _EdgeLedger | None = None,
    ) -> OrientationResult:
        """Multi-facet evidence set over ONE pin: per-facet ranking, exact-sha collapse, facet-reserved
        selection, at most one spare orthogonal-residual slot, optional zero-overlap bridge slots,
        optional bounded signature two-hop slots, then fill with a soft near-duplicate penalty.

        `facets` (auto-split clauses) replaces `[query, *subqueries]` as the requested facets; `vecs`
        rows always align with the facet texts. The residual is anchored on `q_anchor` (the whole-query
        vector; defaults to `vecs[0]`) and never takes a requested facet's slot. Near-ties (`_tie_pick`)
        prefer reverse-lexicographic source_id. Facet winners and the residual spare never take the
        x0.72 near-duplicate penalty (distinct-sha revisions stay eligible); only bridge / folder / fill
        slots do.

        `sig_2hop` adds up to `min(hop2_quota, k - selected)` NEW canonical pointers (role "hop2") from ONE
        graph-free lookup on `query + signature_clue(top hop1_seeds selected units)`, inside the same pin;
        it never changes the requested facets' RRF scores, and runs no encode/lookup without spare slots
        or clue terms.

        `diversify_cad21` (Cad21_g25_f05) applies only to a single-facet hybrid tail_lift request with
        k >= 4: after the facet winner and the incumbent residual, the pooled Top-2 reference is
        frozen and admitted, then every general-fill pick on one shared counter with `% 3 == 1` uses
        the decayed set-cover score over the frozen post-collapse eligible rows (per-term BM25F weights
        max(0.05, 0.25 ** coverage), coverage updated on every admission; dense z-score damped by
        max cosine), falling back to the pooled pick. Emitted order: the admitted Top-2 by total,
        then the rest by total, then hop-2.

        tail_lift is ONE path for every dense weight `lam = dense_weight` (`lexical_only` forces 0):
        fused = z_lex + lam * z_dense. At lam == 0 nothing dense runs (no base orient, residual, dense
        reserve, graph bridge, Hop-2 encode, z_matrix read or cosine); the lexical lane is always on,
        near-duplicate and revision checks use tokens, and Hop-2 scores clue postings lexically.
        `lexical_only` with fusion_mode="rrf" keeps the legacy rank-RRF binary-BM25 control.
        `fusion_mode="bounded_rrf"` dispatches directly to `_bounded_rrf_once` (never falling through).

        Every facet's diffusion and anchors, the bridge checks and the follow expansion draw on ONE
        `edge_ledger` (default: a fresh one of `orient_kw["edge_budget"]`), in that order."""
        if fusion_mode not in ("rrf", "tail_lift", "bounded_rrf"):
            raise ValueError(
                f"Unsupported fusion_mode={fusion_mode!r}; expected 'rrf', 'tail_lift', or 'bounded_rrf'"
            )
        if dense_weight is not None and (
            isinstance(dense_weight, bool) or not math.isfinite(float(dense_weight)) or float(dense_weight) < 0.0
        ):
            raise ValueError("dense_weight must be a finite number >= 0")
        if fusion_mode == "bounded_rrf":
            _validate_bounded_rrf_options(
                lexical_only=lexical_only, hybrid_bm25=hybrid_bm25, dense_weight=dense_weight,
                sig_2hop=sig_2hop, dedup_revisions=dedup_revisions, tail_sources=tail_sources,
            )
            if csr_tail:
                raise ValueError("fusion_mode='bounded_rrf' is incompatible with csr_tail=True")
        if "steps" in orient_kw:  # a direct caller may forward the public default
            orient_kw = {**orient_kw, "steps": _resolve_steps(orient_kw["steps"])}
        edges = _EdgeLedger(orient_kw.get("edge_budget")) if edge_ledger is None else edge_ledger
        spent0, denials0 = edges.spent, edges.denials
        graph_enabled = int(orient_kw.get("steps", 0)) > 0
        tail_lift = fusion_mode == "tail_lift"
        lam = 0.0 if lexical_only else (1.0 if dense_weight is None else float(dense_weight))
        if not tail_lift and lam != 1.0 and not lexical_only:
            raise ValueError("dense_weight applies to fusion_mode='tail_lift' only")
        legacy_lex = lexical_only and not tail_lift  # rank-RRF binary-BM25 control
        dense_on = lam > 0.0 if tail_lift else not lexical_only
        if tail_lift and dense_on and not hybrid_bm25:
            raise ValueError("fusion_mode='tail_lift' with dense_weight > 0 requires hybrid_bm25=True")
        lex_on = hybrid_bm25 or (tail_lift and not dense_on)
        if not dense_on and csr_tail:
            raise ValueError("csr_tail is not supported in lexical_only mode")
        t0 = time.perf_counter()
        # ONE shared verified-open eligibility for every evidence route (original caller query & explicit subqueries).
        eligibility = self._ranking_eligibility(
            state, opened_receipts, follow_id,
            query=query if intent_query is None else intent_query,
            subqueries=subqueries if intent_subqueries is None else intent_subqueries,
        )
        if fusion_mode == "bounded_rrf":
            return self._bounded_rrf_once(
                query, subqueries, vecs, state, k=k, folder_diversity=folder_diversity,
                max_per_source=max_per_source, facets=facets, inferred_facets=inferred_facets,
                eligibility=eligibility, t0=t0, allow_graph=graph_enabled, edge_ledger=edges,
            )
        suppressed_mask, suppressed_uids, follow_uids, eligible_mask = eligibility
        pool = max(k * 4, 40)
        bm25 = self._bm25_for(state)
        _ensure_cartography(state)
        texts = list(facets) if facets else [query, *subqueries, *inferred_facets]
        requested_count = len(texts) - len(inferred_facets)
        occ_fused_total = np.zeros(state.n_active, dtype=np.float64)
        if tail_lift:
            bm25._ensure_path_index(state)

        def best_safe_occ(
            g: int,
            score_arr: np.ndarray,
            elig_mask: np.ndarray | None = None,
            *,
            check_cap: bool = False,
        ) -> int | None:
            """Best safe eligible active occurrence of one exact-SHA group, never a secret-only or opened alias."""
            members = bm25.sha_members(int(g))
            if state._pos_safe_mask is None:
                return None
            eligible = members[eligible_mask[members]]
            if elig_mask is not None:
                eligible = eligible[elig_mask[eligible]]
            best_pos: int | None = None
            best_key: tuple[float, str, int] | None = None
            for p_value in eligible:
                p = int(p_value)
                uid = int(state.active_ids[p])
                sid = state._src_names[int(state._pos_src_idx[p])]
                if check_cap:
                    srcs.setdefault(uid, sid)
                    if not under_cap(uid):
                        continue
                key = (float(score_arr[p]), sid, -uid)
                if best_key is None or key > best_key:
                    best_key, best_pos = key, p
            return best_pos

        def facet_alias_lane(fused_all: np.ndarray) -> dict[int, float]:
            """One tail_lift facet's source-capped top `pool` distinct safe SHA groups, each as its best
            safe eligible alias (`_alias_lane_positions`); insertion order is the rank."""
            alias = _alias_lane_positions(
                fused_all, bm25.sha_group, state.active_ids, state._pos_src_idx, _src_lex_rank(state),
                eligible_mask, pool, max_per_source,
            )
            return {int(state.active_ids[p]): float(fused_all[p]) for p in alias.tolist()}

        def grp(u: int) -> int:
            return int(bm25.sha_group[int(state.id_to_pos[u])])

        def group_rep(u: int) -> int:
            pos_u = int(state.id_to_pos[u])
            if tail_lift:
                safe = best_safe_occ(grp(u), occ_fused_total)
                if safe is not None:
                    return int(state.active_ids[safe])
            pos = int(bm25.sha_canonical_pos[pos_u])
            if not eligible_mask[pos]:
                safe = best_safe_occ(grp(u), occ_fused_total)
                if safe is not None:
                    pos = safe
            return int(state.active_ids[pos])

        # Call-local (hence per pin attempt; a pin retry re-enters with an empty cache) exact FP32
        # `Z @ center_vector(v)` columns keyed by the centered vector's bytes. Every consumer below
        # gets the identical GEMV result it computed before (0 ULP), read-only so none can mutate it.
        dense_cache: dict[bytes, np.ndarray] = {}

        def dense_scores(vec: np.ndarray) -> np.ndarray:
            q_cent = state.center_vector(vec)
            key = q_cent.tobytes()
            col = dense_cache.get(key)
            if col is None:
                col = state.score_dense(q_cent)
                col.setflags(write=False)
                dense_cache[key] = col
            return col

        bases: list[OrientationResult] = []
        lanes: list[tuple[int | None, dict[int, float]]] = []  # (facet text index | None=residual, scores)
        # Per-pointer admission origins (pointer_lanes): which retrieval lane actually admitted a unit.
        origin_lex: set[int] = set()
        origin_dense: set[int] = set()
        origin_graph: set[int] = set()  # graph-diffused bridge of a dense+graph lane (RRF)
        admit_origin: dict[int, str] = {}  # reserve slots that name their own lane
        tl_lex_mask = np.zeros(state.n_active, dtype=bool)
        tl_dense_mask = np.zeros(state.n_active, dtype=bool)
        seed_query_scores = np.zeros(state.n_active, dtype=np.float64) if follow_uids else None
        lexical_scores: list[np.ndarray] = []
        floor = float(orient_kw.get("empty_seed_floor", 0.0))
        cad21_zd_all: np.ndarray | None = None
        tl_dense_z: np.ndarray | None = None  # tail_lift lam > 0 only: max raw per-facet dense z (hot_bands)
        rsj_unit = max(math.log(float(state.n_active) + 1.0), 1.0)

        def lexical_base(text: str, ranked: Sequence[int], raw_scores: np.ndarray) -> OrientationResult:
            """A dense-blind facet's ordinary OrientationResult, so downstream budgets/cards/custody stay
            on the unified path."""
            ptrs = tuple(state.pointers[u] for u in ranked)
            scores = tuple(float(raw_scores[int(state.id_to_pos[u])]) for u in ranked)
            return OrientationResult(
                query=text,
                orientation_text=(
                    f"Binary-BM25 matched {len(ranked)} distinct active unit(s)."
                    if ranked else (
                        f"INSUFFICIENT_SIGNAL: No active Atlas units cleared the seed threshold "
                        f"(max_seed=0.000 < {floor:.3f}) across {state.public_n_units} units. "
                        f"Try rephrasing with broader concepts or verify corpus coverage."
                    )
                ),
                pointers=ptrs,
                pointer_roles=("direct",) * len(ptrs),
                pointer_scores=scores,
                sufficiency_score=float(bool(ranked)),
                partial=False,
                epoch_id=state.epoch_id,
                data_version=state.data_version,
                funnel=FunnelTelemetry(
                    state.public_n_units, len(ranked), len(ranked), 0, 0.0,
                    len(ranked), len(ranked), 0, 0.0,
                ),
                active_source_count=int(state._src_safe_mask.sum()),
            )

        if legacy_lex:
            # Prompt-matched rank-RRF control: no dense base, residual, graph, or hop-2 work.
            for i, text in enumerate(texts):
                ranked, raw_scores = bm25.top_with_scores(
                    text, pool, distinct=True, safe_mask=eligible_mask,
                )
                if seed_query_scores is not None:
                    seed_query_scores += _seed_relevance(bm25, raw_scores, None, i, len(texts))
                lexical_scores.append(raw_scores)
                origin_lex.update(int(u) for u in ranked)
                bases.append(lexical_base(text, ranked, raw_scores))
                lanes.append((len(bases) - 1, {
                    uid: 1.0 / (_RRF_K + rank) for rank, uid in enumerate(ranked, start=1)
                }))
        elif tail_lift:
            # Scale-free RSJ surprise unit (`rsj_unit`): log(N + 1) nats = 1 full unique-document
            # bit-cliff, invariant to how many docs match common query words.
            if dense_on:
                bases = [
                    self._orient_once(t, vecs[i], state, k=pool, max_per_source=max_per_source, sha_index=bm25,
                                      exclude_units=suppressed_uids or None, eligible_mask=eligible_mask,
                                      precomputed_dense=dense_scores(vecs[i]), edge_ledger=edges, **orient_kw)
                    for i, t in enumerate(texts[:requested_count])
                ]
            else:
                cad21_zd_all = np.zeros(state.n_active, dtype=np.float64)
            fused_facets: list[np.ndarray] = []
            for i, text in enumerate(texts):
                if lex_on:
                    lex_all = bm25.scores_bm25f(text)
                    z_lex = np.where(lex_all > 0.0, 2.0 * (lex_all / rsj_unit), 0.0)
                else:
                    z_lex = np.zeros(state.n_active, dtype=np.float64)
                fused_all = z_lex
                if dense_on:
                    dense_all = dense_scores(vecs[i])
                    # Standardize over custody-safe rows only; withheld rows contribute z = 0.
                    stats = _safe_dense_stats(dense_all, state._pos_safe_mask)
                    if stats is None:
                        z_dense = np.zeros(dense_all.shape, dtype=np.float64)
                    else:
                        d_mean, d_std = stats
                        z_dense = np.maximum(0.0, (dense_all - d_mean) / d_std)
                        if not state._pos_safe_mask.all():
                            z_dense = np.where(state._pos_safe_mask, z_dense, 0.0).astype(z_dense.dtype, copy=False)
                    tl_dense_z = z_dense if tl_dense_z is None else np.maximum(tl_dense_z, z_dense)
                    if lam != 1.0:
                        z_dense = lam * z_dense
                    if i == 0:
                        cad21_zd_all = z_dense  # Cad21 dense lane (single-facet requests only)
                    fused_all = z_lex + z_dense
                    tl_dense_mask |= z_dense > 0.0
                if seed_query_scores is not None:
                    seed_query_scores += _seed_relevance(
                        bm25, lex_all if lex_on else z_lex, dense_all if dense_on else None, i, len(texts),
                    )
                tl_lex_mask |= z_lex > 0.0
                fused_facets.append(fused_all)
                occ_fused_total += fused_all

            # Each facet's best safe alias is preserved all the way through final pointer emission.
            for i, fused_all in enumerate(fused_facets):
                lane = facet_alias_lane(fused_all)
                lanes.append((i, lane))
                if not dense_on and i < requested_count:
                    origin_lex.update(lane)
                    bases.append(lexical_base(texts[i], list(lane), fused_all))
        else:
            bases = [
                self._orient_once(t, vecs[i], state, k=pool, max_per_source=max_per_source, sha_index=bm25,
                                  exclude_units=suppressed_uids or None, eligible_mask=eligible_mask,
                                  precomputed_dense=dense_scores(vecs[i]), edge_ledger=edges, **orient_kw)
                for i, t in enumerate(texts)
            ]
            for i, (text, base) in enumerate(zip(texts, bases)):
                dense_pos = np.asarray([int(state.id_to_pos[p.unit_id]) for p in base.pointers], dtype=np.int64)
                dense_pos = dense_pos[eligible_mask[dense_pos]]
                lists = [[int(state.active_ids[i]) for i in bm25.distinct_sha(dense_pos, pool)]]
                if hybrid_bm25:
                    ranked, raw_scores = bm25.top_with_scores(text, pool, distinct=True, safe_mask=eligible_mask)
                    lists.append(ranked)
                    origin_lex.update(ranked)
                if seed_query_scores is not None:
                    lex = raw_scores if hybrid_bm25 else bm25.scores(text)
                    seed_query_scores += _seed_relevance(bm25, lex, dense_scores(vecs[i]), i, len(texts))
                base_role = dict(zip((p.unit_id for p in base.pointers), base.pointer_roles))
                for u in lists[0]:
                    (origin_graph if base_role.get(u) == "bridge" else origin_dense).add(u)
                sc: dict[int, float] = {}
                for ranked in lists:
                    for rank, uid in enumerate(ranked, start=1):
                        sc[uid] = sc.get(uid, 0.0) + 1.0 / (_RRF_K + rank)
                lanes.append((i, sc))
        if (residual and dense_on and state.n_active and bases[0].pointers  # never after a primary abstention
                and eligible_mask.any()):  # the residual axis is only ever a safe eligible row
            anchor_vec = vecs[0] if q_anchor is None else q_anchor  # whole query, never a clause
            q_cent = state.center_vector(anchor_vec)
            dense = dense_scores(anchor_vec)
            safe_dense = dense if eligible_mask.all() else np.where(eligible_mask, dense, -np.inf)
            v_top = state.z_at_pos(int(np.argmax(safe_dense)))
            if state.z_q8 is not None:  # decoded INT8 row: renormalize before the projection
                vt_norm = float(np.linalg.norm(v_top.astype(np.float64)))
                v_top = (v_top / np.float32(vt_norm)).astype(np.float32) if vt_norm > 0.0 else v_top
            r = q_cent - float(q_cent @ v_top) * v_top
            r_norm = float(np.linalg.norm(r))
            if r_norm >= 0.20:
                r = r / r_norm
                r_scores = state.score_dense(r)
                lex = {
                    u for u in (
                        bm25.top(query, pool, distinct=True, safe_mask=eligible_mask)
                        if hybrid_bm25 else ()
                    )
                    if eligible_mask[int(state.id_to_pos[u])]
                }
                lane: list[int] = []
                if tail_lift:
                    residual_elig = (
                        eligible_mask & (r_scores > 0.0) & (r_scores >= floor)
                        & ((dense > 0.0) | np.isin(state.active_ids, list(lex)))
                    )
                    residual_hit = np.flatnonzero(residual_elig)
                    order = residual_hit[np.lexsort((state.active_ids[residual_hit], -r_scores[residual_hit]))]
                    seen_residual: set[int] = set()
                    for pos_value in order:
                        pos = int(pos_value)
                        g = int(bm25.sha_group[pos])
                        if g in seen_residual:
                            continue
                        seen_residual.add(g)
                        safe = best_safe_occ(g, r_scores, residual_elig)
                        if safe is None:
                            continue
                        # Emit the occurrence selected by the residual lane, not an aggregate alias.
                        uid = int(state.active_ids[safe])
                        lane.append(uid)
                        if len(lane) >= k:
                            break
                else:
                    residual_elig = (
                        eligible_mask & (r_scores > 0.0) & (r_scores >= floor)
                        & ((dense > 0.0) | np.isin(state.active_ids, list(lex)))
                    )
                    residual_hit = np.flatnonzero(residual_elig)
                    order = residual_hit[np.lexsort((state.active_ids[residual_hit], -r_scores[residual_hit]))]
                    order = bm25.distinct_sha(order, pool)
                    for pos in order.tolist():
                        lane.append(int(state.active_ids[pos]))
                        if len(lane) >= k:
                            break
                if lane:
                    origin_dense.update(lane)  # the orthogonal residual is a dense projection
                    lanes.append((None, {u: 1.0 / (_RRF_K + i) for i, u in enumerate(lane, start=1)}))
        explicit = [f for _, f in lanes[: len(texts)]]
        requested_explicit = explicit[:requested_count]
        if inferred_facets and not explicit[0]:
            lanes = []
        lanes = [(i, f) for i, f in lanes if f]
        if not lanes:
            max_drop = max((float(b.funnel.dropped_mass_total) for b in bases), default=0.0)
            zh_empty = (
                bm25.query_match_facts(" ".join((query, *subqueries)), (), safe_only=True)[0]
                if tail_lift or lexical_only else ()
            )
            if tail_lift:
                # Base orient lanes are unrestricted diagnostics; no safe fused lane means a true abstention.
                bases[0] = replace(
                    bases[0], orientation_text="No safe matching spans found in pinned snapshot.",
                    pointers=(), pointer_roles=(), pointer_scores=(), pointer_terms=(),
                    pointer_dup_counts=(), path_census=(), sibling_sources=(), unlisted_siblings=(),
                    candidate_tail=(), pointer_matched_terms=(), pointer_other_spans=(),
                    pointer_hot_bands=(), pointer_indexed_lines=(), sufficiency_score=0.0,
                    funnel=replace(
                        bases[0].funnel, selected_total=0,
                        selected_direct_seeds=0, selected_diffused_bridges=0,
                    ),
                )
            return replace(
                bases[0],
                query=query,
                sufficiency_score=min(b.sufficiency_score for b in bases),
                partial=any(b.partial for b in bases),
                warnings=("UNCOVERED_FACET",),
                funnel=replace(
                    bases[0].funnel, n_active_units=state.public_n_units, dropped_mass_total=max_drop,
                    edges_examined=edges.spent - spent0,
                    route_ms=max(0.0, (time.perf_counter() - t0) * 1000.0),
                ),
                zero_hit_terms=zh_empty,
                active_source_count=int(state._src_safe_mask.sum()),
                active_folder_counts=state._top_safe_folders,
            )

        # Exact-SHA256 collapse: one canonical pointer per content hash, chosen deterministically from the
        # FULL active group by greatest source_id (then lowest unit id); identical bytes, so retrieval scores
        # never pick the representative.
        raw_total: dict[int, float] = defaultdict(float)
        for _, f in lanes:
            for u, sc_ in f.items():
                raw_total[u] += sc_
        canon: dict[int, int] = {}  # scored unit -> its group's canonical unit
        # exact: SAFE (non-withheld) active sha256 copies - 1, not lane survivors; a copy held on a withheld
        # path is never counted, in either fusion mode (its existence must not leak through the count).
        dup_counts: dict[int, int] = {}

        def canon_of(u: int) -> int:  # records a scored/returned unit's canonical copy and exact-dup count
            if u not in canon:
                c = canon[u] = u if tail_lift else group_rep(u)
                members = bm25.sha_members(grp(u))
                safe_copies = int(np.count_nonzero(state._pos_safe_mask[members]))
                if safe_copies > 1:
                    dup_counts[c] = safe_copies - 1
                    if tail_lift:
                        # Cap-aware reserve/hop-2 lanes may emit a different safe alias than group_rep(u).
                        dup_counts[u] = safe_copies - 1
            return canon[u]

        for u in raw_total:
            canon_of(u)
        merged: list[tuple[int | None, dict[int, float]]] = []
        for fi, f in lanes:
            m: dict[int, float] = {}
            for u, sc_ in f.items():
                c = canon[u]
                if sc_ > m.get(c, 0.0):
                    m[c] = sc_
            merged.append((fi, m))
        total: dict[int, float] = defaultdict(float)
        for _, m in merged:
            for u, sc_ in m.items():
                total[u] += sc_
        lexical_all: dict[int, float] = {}
        if legacy_lex:
            for u in total:
                lexical_all[u] = max(
                    float(raw[int(state.id_to_pos[u])]) for raw in lexical_scores
                )
            cand = sorted(total, key=lambda u: (-lexical_all[u], -total[u], u))
        else:
            cand = sorted(total, key=lambda u: (-total[u], u))
        idx = {u: i for i, u in enumerate(cand)}
        zc = None
        rc = None
        if legacy_lex:
            # Raw BM25 is authoritative: adjacent RRF ranks and reverse-path order cannot overturn it.
            mag_f = [
                {u: float(lexical_scores[i][int(state.id_to_pos[u])]) for u in cand}
                for i in range(len(texts))
            ]
            mag_all = lexical_all
        else:
            zc = np.stack([state.z_for(u) for u in cand]) if dense_on else None
            if tail_lift:
                # Score-lift magnitudes keyed strictly by facet index (safe even when a facet lane is empty).
                mag_f = [{} for _ in range(len(texts))]
                for fi, m in merged:
                    if fi is not None:
                        mag_f[fi] = {u: float(m.get(u, 0.0)) for u in cand}
                mag_all = {u: float(total[u]) for u in cand}
            else:
                # Magnitude for near-ties: centered dense cosine per facet text (RRF ranks alone always tie).
                dmag = zc @ np.stack([state.center_vector(vecs[i]) for i in range(len(texts))]).T
                mag_f = [{u: float(dmag[idx[u], i]) for u in cand} for i in range(len(texts))]
                mag_all = {u: float(dmag[idx[u]].max()) for u in cand}
        srcs = {u: state.pointers[u].source_id for u in cand}
        collapsed_members: set[int] = set()
        collapsed_groups: set[int] = set()
        winning_groups: set[int] = set()
        revision_siblings: dict[int, tuple[str, ...]] = {}
        use_raw = dedup_revisions and state.has_raw and dense_on
        if use_raw:
            rc = np.asarray([state.raw_for(u) for u in cand], dtype=np.float32)
        elif dense_on:
            rc = zc

        def token_overlap(u1: int, u2: int) -> float:
            """Jaccard token overlap; absent/empty token evidence is 0.0, never a dense fallback."""
            t1, t2 = state.token_ids_for(u1), state.token_ids_for(u2)
            if t1 is None or t2 is None or not t1.size or not t2.size:
                return 0.0
            intersection = int(np.intersect1d(t1, t2, assume_unique=True).size)
            union = int(t1.size + t2.size - intersection)
            return intersection / union if union else 0.0

        def token_gate(u1: int, u2: int) -> bool:
            """Encoder-invariant near-duplicate check; vector-only hand-built pins fall back to cosine."""
            if state.tok_tid is None or state.tok_off is None:
                return True
            return token_overlap(u1, u2) >= 0.50

        revision_vetoed = False
        _cand_q_set: dict[int, frozenset[str]] = {}
        if dedup_revisions:
            # tail_lift vetoes collapse only for comparisons / multi-period requests; any other query word
            # (FY2022, v2, eu-west-2, mtls) splits a pair whose members disagree on it (below).
            revision_vetoed = (
                _tail_lift_revision_veto(query, subqueries) if tail_lift else _revision_veto(query, subqueries)
            )
            if tail_lift and not revision_vetoed:
                # Revision equivalence compares the matched terms of EVERY requested facet text.
                _, _cand_q_matches = bm25.query_match_facts(
                    " ".join(texts) if len(texts) >= 2 else query,
                    [int(state.id_to_pos[u]) for u in cand], max_matched_per_pos=None,
                )
                # A requested period word (a query word with a digit: FY2022, q3, 2024, v2) in a source_id
                # piece also counts: v1/v2 path tokens keep `FY2022_results` / `FY2025_Q3_results` whole, so a
                # period named only in the filename would otherwise look shared and collapse away. Digit-free
                # words keep the pin's own path matching (no v2 behavior change for `final`, `draft`, ...).
                q_match_text = _scrub_secret_spans(
                    " ".join(texts) if len(texts) >= 2 else query, version=bm25.tokenizer_version,
                )
                q_words = {
                    t for t in tokenize_generic(q_match_text, version=bm25.tokenizer_version)
                    if any(ch.isdigit() for ch in t) and _keep_query_term(t, bm25.tokenizer_version)
                    and not _secret_like(t, version=bm25.tokenizer_version)
                }
                _cand_q_set = {
                    u: frozenset(m).union(q_words.intersection(_SOURCE_PIECE_SPLIT.split(srcs[u].lower())))
                    for u, m in zip(cand, _cand_q_matches)
                }
        if dedup_revisions and not revision_vetoed:
            buckets: dict[str, list[int]] = {}
            for u in cand:
                buckets.setdefault(_parent_dir(srcs[u]), []).append(u)
            clusters: list[list[int]] = []
            for bucket in buckets.values():
                if rc is None:
                    sim = None
                else:
                    sub_rc = rc[np.asarray([idx[u] for u in bucket], dtype=np.int64)]
                    sim = sub_rc @ sub_rc.T
                assigned: set[int] = set()
                for anchor_i in range(len(bucket)):
                    if anchor_i in assigned:
                        continue
                    cluster_i = [anchor_i]
                    candidates = np.asarray([
                        j for j in range(anchor_i + 1, len(bucket)) if j not in assigned
                    ], dtype=np.int64)
                    while candidates.size:
                        last = cluster_i[-1]
                        if legacy_lex:
                            close = np.asarray([
                                token_overlap(bucket[int(j)], bucket[last]) >= 0.50 for j in candidates
                            ], dtype=bool)
                        else:
                            close = (
                                sim[candidates, last] >= 0.78 if sim is not None
                                else np.ones(candidates.size, dtype=bool)
                            )
                            u_last = bucket[last]
                            dk_last = _revision_date(srcs[u_last])
                            for candidate_i in np.flatnonzero(close).tolist():
                                u = bucket[int(candidates[candidate_i])]
                                # Dense-blind: token Jaccard alone, never a cosine fallback.
                                if not (token_gate(u, u_last) if sim is not None else token_overlap(u, u_last) >= 0.50):
                                    close[candidate_i] = False
                                elif tail_lift:
                                    if _cand_q_set.get(u, frozenset()) != _cand_q_set.get(u_last, frozenset()):
                                        # Parser-free disagreement veto: a query word one member matches
                                        # (body or path) and the other does not keeps both.
                                        close[candidate_i] = False
                                        continue
                                    jacc = token_overlap(u, u_last)
                                    if jacc < 1.0:
                                        # In tail_lift, undated revisions (1-line policy flips) NEVER collapse unless
                                        # token-identical. Periodic dated boilerplate filings (different year/quarter/date,
                                        # identical matched query-term set, cos >= 0.85 when dense, jaccard >= 0.60)
                                        # collapse to newest.
                                        dk_u = _revision_date(srcs[u])
                                        is_periodic_boilerplate = (
                                            dk_u[0] > 0 and dk_last[0] > 0
                                            and (sim is None or float(sim[int(candidates[candidate_i]), last]) >= 0.85)
                                            and jacc >= 0.60
                                        )
                                        if not is_periodic_boilerplate:
                                            close[candidate_i] = False
                        passing = np.flatnonzero(close)
                        if not passing.size:
                            break
                        picked = int(passing[0])
                        cluster_i.append(int(candidates[picked]))
                        # Candidates that failed any member can never join this complete-linkage cluster.
                        candidates = candidates[picked + 1:][close[picked + 1:]]
                    assigned.update(cluster_i)
                    clusters.append([bucket[i] for i in cluster_i])
            for cluster in clusters:
                if len(cluster) < 2 or len({srcs[u] for u in cluster}) < 2:
                    continue
                if tail_lift:
                    # Distinct-SHA revisions collapse only inside a gated 3+ calendar-period cluster.
                    # Preliminary + final copies of one date are one period, never two witnesses.
                    calendar_periods = {
                        _revision_date(srcs[u]) for u in cluster if _revision_date(srcs[u])[0] > 0
                    }
                    if len(calendar_periods) < 3:
                        continue
                dated = any(_revision_key(srcs[u])[0] > 0 for u in cluster)
                # The kept representative matches the most query words, then is the newest revision.
                rep = max(
                    cluster, key=lambda u: (len(_cand_q_set.get(u, ())), _revision_key(srcs[u])),
                ) if dated else cluster[0]
                older = [u for u in cluster if u != rep]
                collapsed_members.update(older)
                rep_g = grp(rep)
                winning_groups.add(rep_g)
                collapsed_groups.update(grp(u) for u in older if grp(u) != rep_g)
                revision_siblings[rep] = tuple(sorted((srcs[u] for u in older), reverse=True)[:_MAX_SIBLINGS])
                for fi, m in merged:
                    present = [u for u in cluster if u in m]
                    if present:
                        m[rep] = max(m[u] for u in present)
                        for u in older:
                            m.pop(u, None)
                    if fi is not None:
                        present_mags = [u for u in cluster if u in mag_f[fi]]
                        if present_mags:
                            mag_f[fi][rep] = max(mag_f[fi][u] for u in present_mags)
                present_mags = [u for u in cluster if u in mag_all]
                if present_mags:
                    mag_all[rep] = max(mag_all[u] for u in present_mags)
                total[rep] = max(total[u] for u in cluster)
                for u in older:
                    total.pop(u, None)
                canon_of(rep)
        collapsed_members = {u for u in collapsed_members if grp(u) not in winning_groups}
        collapsed_groups -= winning_groups
        ledger = _SlotLedger(
            state, cand, idx, zc, rc, srcs, grp, token_overlap,
            lexical_only=zc is None, tail_lift=tail_lift, use_raw=use_raw,
            max_per_source=max_per_source,
        )
        # Aliases of ledger state keep the ranking code readable; admissions go through take()/admit().
        selected = ledger.selected
        chosen = ledger.chosen
        chosen_groups = ledger.chosen_groups
        # Cad21 policy stays below; its per-admission coverage update belongs to the ledger.
        cad21_active = False
        general_fill_picks = 0  # ONE counter shared by every general-fill phase
        admitted_top2: list[int] = []
        q2_reserve = (
            min(int(hop2_quota), 2, max(0, k - 1))
            if tail_lift and sig_2hop and hop1_seeds > 0 and sig_terms > 0 else 0
        )

        def take(u: int) -> None:
            ledger.take(u)

        def admit(u: int) -> None:
            """take() for a unit no lane scored (rare/dense reserve or hop-2)."""
            ledger.admit(u)

        def under_cap(u: int) -> bool:
            return ledger.under_cap(u)

        def best(scores: Mapping[int, float], *, capped: bool, penalize: bool = True,
                 mags: Mapping[int, float] = mag_all) -> int | None:
            def penalty(u: int) -> float:
                if not penalize:
                    return 1.0
                if legacy_lex:
                    return 0.72 if any(token_overlap(u, v) >= 0.50 for v in selected) else 1.0
                if tail_lift:
                    # Preserve distinct-file revision deltas (1-line flips / localized edits with distinct SHA & tokens);
                    # only damp redundant same-source chunks or near-identical same-vocab copies (kept
                    # incrementally in `tl_redundant` by take()).
                    return 0.72 if ledger.tl_redundant[idx[u]] else 1.0
                if not use_raw:
                    return 0.72 if ledger.max_cos[idx[u]] >= _NEAR_DUP_COS else 1.0
                for v in selected:
                    similarity = float(ledger.rc[idx[u]] @ ledger.rc[idx[v]])
                    if similarity >= 0.90 or (
                            similarity >= 0.80 and _parent_dir(srcs[u]) == _parent_dir(srcs[v])):
                        return 0.72
                return 1.0

            penalties = {
                u: penalty(u)
                for u in scores
                if (u not in chosen and grp(u) not in chosen_groups and grp(u) not in collapsed_groups
                        and u not in collapsed_members and u not in suppressed_uids
                        and state._pos_safe_mask[int(state.id_to_pos[u])]
                        and not (capped and not under_cap(u)))
            }
            elig = {u: scores[u] * penalties[u] for u in penalties}
            tie_mags = (
                {u: mags[u] * penalties[u] for u in penalties}
                if legacy_lex and penalize else mags
            )
            return _tie_pick(elig, srcs, tie_mags, strict_mags=legacy_lex)

        explicit_merged = [(fi, m) for fi, m in merged if fi is not None]
        requested_merged = [(fi, m) for fi, m in explicit_merged if fi < requested_count]
        # General-fill total excludes residual-only units so residual gets at most ONE spare slot total.
        explicit_total: dict[int, float] = defaultdict(float)
        for _, m in explicit_merged:
            for u, sc_ in m.items():
                explicit_total[u] += sc_
        prebonus_pos: np.ndarray | None = None
        prebonus_explicit: np.ndarray | None = None
        lexical_score_arr = (
            np.maximum.reduce(lexical_scores) if legacy_lex and lexical_scores else None
        )
        if lexical_score_arr is not None:
            prebonus_explicit = lexical_score_arr
        elif not tail_lift:
            prebonus_pos = np.asarray([int(state.id_to_pos[u]) for u in cand], dtype=np.int64)
            prebonus_explicit = np.zeros(state.n_active, dtype=np.float64)
            for u, score in explicit_total.items():
                prebonus_explicit[int(state.id_to_pos[u])] = float(score)
        frozen_score_tail = _source_score_tail(
            state,
            occ_fused_total if tail_lift else prebonus_explicit,
            prebonus_pos,
            k,
        )
        cad21_eligible = bool(
            diversify_cad21 and tail_lift and lex_on and k >= 4
            and len(texts) == 1 and len(explicit_merged) == 1
        )
        if cad21_eligible:  # the term matrix is built strictly behind the structural gate
            # Frozen post-collapse, statically eligible fused rows ONLY (never residual-only units).
            cad21_units = sorted(
                u for u in explicit_total
                if u in idx and grp(u) not in collapsed_groups and u not in collapsed_members
                and state._pos_safe_mask[int(state.id_to_pos[u])]
            )
            cad21_pos = np.asarray([int(state.id_to_pos[u]) for u in cad21_units], dtype=np.int64)
            cad21_terms, cad21_cb, cad21_cp, cad21_h, cad21_posts = bm25.cand_term_matrix(query, cad21_pos)
            cad21_active = bool(len(cad21_units) > 0 and len(cad21_terms) > 0 and np.any(cad21_h))
            if cad21_active:
                cad21_hits = cad21_h.sum(axis=1).astype(np.int32)
                cad21_row = {u: i for i, u in enumerate(cad21_units)}
                cad21_cand_rows = np.asarray([idx[u] for u in cad21_units], dtype=np.int64)
                cad21_zd = np.asarray(cad21_zd_all)[cad21_pos].astype(np.float64)  # gather M rows, then cast
                cad21_cov = np.zeros(len(cad21_terms), dtype=np.int32)
                ledger.configure_cad21(
                    active=True, row=cad21_row, posts=cad21_posts, cov=cad21_cov, hits=cad21_h,
                )

        def cad21_dec_scores() -> dict[int, float]:
            """Decayed set-cover score of every frozen Cad21 row under the current coverage."""
            w = np.maximum(_CAD21_FLOOR, np.power(_CAD21_GAMMA, ledger.cad21_cov))
            dec_lex = _bm25f_weighted(cad21_cb, cad21_cp, cad21_hits, w)
            dec_z_lex = np.where(dec_lex > 0.0, 2.0 * (dec_lex / rsj_unit), 0.0)
            if not dense_on:
                return {u: float(dec_z_lex[i]) for i, u in enumerate(cad21_units)}
            mc = ledger.max_cos[cad21_cand_rows]
            dec_z_dense = cad21_zd * np.maximum(0.0, 1.0 - _CAD21_ALPHA_COS * np.maximum(0.0, mc))
            dec_scores = dec_z_lex + dec_z_dense
            return {u: float(dec_scores[i]) for i, u in enumerate(cad21_units)}

        def general_fill(*, capped: bool) -> int | None:
            """One general-fill pick: the pooled fused pick, except that with Cad21 active a pick whose
            shared counter is `% 3 == 1` takes the decayed set-cover pick (pooled fallback)."""
            nonlocal general_fill_picks
            if not cad21_active:
                return best(explicit_total, capped=capped)
            u = best(cad21_dec_scores(), capped=capped) if general_fill_picks % 3 == 1 else None
            if u is None:
                u = best(explicit_total, capped=capped)
            if u is not None:
                general_fill_picks += 1
            return u

        facet_winners: list[int] = []
        for fi, m in explicit_merged[: min(k, len(explicit_merged))]:  # one reserved slot per requested facet
            if fi >= requested_count and len(selected) >= k - q2_reserve:
                continue  # inferred facets never take the Hop-2 reserve; requested facets always may
            u = best(m, capped=True, penalize=False, mags=mag_f[fi])
            if u is None:
                u = best(m, capped=False, penalize=False, mags=mag_f[fi])
            if u is not None:
                take(u)
                facet_winners.append(u)
        if cad21_active:
            admitted_top2 = list(facet_winners[:1])
        for fi, m in merged:  # the orthogonal residual: at most ONE spare slot, never a requested facet's
            if fi is None and len(selected) < k - q2_reserve and (u := best(m, capped=True, penalize=False)) is not None:
                take(u)
        # Bounded high-precision fused fill BEFORE tail reserves (tail_lift):
        # ensures multi-term fused winners occupy the top slots while leaving dedicated tail slots
        # for uncovered genuinely-rare entities (df <= 20), zero-overlap dense hits, and 2-hop bridges.
        rare_admitted: list[int] = []
        rare_covered: list[int] = []
        if tail_lift and lex_on and len(selected) < k:
            bm25._ensure_path_index(state)
            tv = bm25.tokenizer_version
            # Rarity is counted in distinct safe SOURCES (the Hop-2 anchor DF), corpus-relative.
            n_safe_sources = max(int(np.count_nonzero(state._src_safe_mask)), 1)
            df_rare_cap = min(64, max(6, math.ceil(math.sqrt(n_safe_sources))))
            max_rare_slots = min(2, max(1, k // 4))
            dense_reserve = 1 if k >= 4 and dense_on else 0
            main_cap = max(len(selected), k - max_rare_slots - q2_reserve - dense_reserve)
            if cad21_active:
                # Freeze the post-residual pooled Top-2 reference and admit it before any decayed pick.
                ref_top2 = best(explicit_total, capped=True)
                if ref_top2 is None:
                    ref_top2 = best(explicit_total, capped=False)
                if ref_top2 is not None and len(selected) < k - q2_reserve:
                    take(ref_top2)
                    admitted_top2.append(ref_top2)
                    general_fill_picks = 1
            while len(selected) < main_cap and (u := general_fill(capped=True)) is not None:
                take(u)
            rsj_u = max(math.log(float(bm25.n) + 1.0), 1.0)
            rare_q_posts: list[tuple[int, str, np.ndarray]] = []
            for qt in _rare_reserve_terms(query, subqueries or (), tv):
                tid = bm25.lookup.get(qt)
                b_idx = bm25.post_pos[bm25.off[tid]: bm25.off[tid + 1]] if tid is not None else np.zeros(0, dtype=np.int64)
                p_idx = bm25.path_postings.get(qt, np.zeros(0, dtype=np.int64))
                if b_idx.size == 0 and p_idx.size == 0:
                    continue
                u_idx = np.union1d(b_idx, p_idx) if (b_idx.size and p_idx.size) else (b_idx if b_idx.size else p_idx)
                safe_idx = u_idx[state._pos_safe_mask[u_idx]]
                df_src_qt = int(np.unique(state._pos_src_idx[safe_idx]).size) if safe_idx.size else 0
                if 1 <= df_src_qt <= df_rare_cap:
                    rare_q_posts.append((df_src_qt, qt, u_idx, int(u_idx.size)))
            rare_q_posts.sort(key=lambda x: (x[0], x[1]))
            covered_pos = {int(state.id_to_pos[u]) for u in selected}
            rare_added = 0
            for _df_src_qt, _qt, u_idx, df_qt in rare_q_posts:
                u_pos_set = set(u_idx.tolist())
                already = [u for u in selected if int(state.id_to_pos[u]) in u_pos_set]
                if already:
                    # Keep at most one early-selected anchor per rare term as secondary fallback
                    # behind reserve-admitted anchors so early matches cannot crowd out a reserve bridge.
                    if already[0] not in rare_covered:
                        rare_covered.append(already[0])
                    continue
                if rare_added >= max_rare_slots or len(selected) >= k - q2_reserve:
                    continue
                # Pick directly from the actual posting positions (preserving path-only term matches!)
                # while deduplicating by SHA group and enforcing under_cap on the returned source.
                best_u: int | None = None
                best_sc = -1.0
                best_key: tuple[float, str, int] | None = None
                posting_elig = np.zeros(state.n_active, dtype=bool)
                posting_elig[u_idx] = True
                posting_elig &= eligible_mask
                seen_rare_groups: set[int] = set()
                for p in u_idx.tolist():
                    g_cand = int(bm25.sha_group[p])
                    if g_cand in seen_rare_groups:
                        continue
                    seen_rare_groups.add(g_cand)
                    if g_cand in chosen_groups or g_cand in collapsed_groups:
                        continue
                    safe = best_safe_occ(g_cand, occ_fused_total, posting_elig, check_cap=True)
                    if safe is None:
                        continue
                    u_cand = int(state.active_ids[safe])
                    if u_cand in chosen or u_cand in collapsed_members:
                        continue
                    sid = state._src_names[int(state._pos_src_idx[safe])]
                    sc_c = float(occ_fused_total[safe]) + math.log(1.0 + (bm25.n - df_qt + 0.5) / (df_qt + 0.5)) / rsj_u
                    key = (sc_c, sid, -u_cand)
                    if best_key is None or key > best_key:
                        best_key, best_sc, best_u = key, sc_c, u_cand
                if best_u is not None:
                    srcs.setdefault(best_u, state.pointers[best_u].source_id)
                    canon_of(best_u)
                    if best_u not in explicit_total:
                        explicit_total[best_u] = best_sc
                        total[best_u] = best_sc
                    admit(best_u)
                    admit_origin[best_u] = "lex"  # rare body/path posting reserve
                    rare_admitted.append(best_u)
                    covered_pos.add(int(state.id_to_pos[best_u]))
                    chosen_groups.add(grp(best_u))
                    rare_added += 1
            # Zero-overlap semantic reserve (works even when steps == 0 -> protects terminology_drift / GOAL.md:21):
            if dense_reserve > 0 and len(selected) < k - q2_reserve and state.n_active:
                # Zero overlap = no scrubbed canonical term of the query OR any subquery, in body or path.
                dense_excl_terms = [
                    t for t in dict.fromkeys(
                        t_ for text in (query, *(subqueries or ()))
                        for t_ in tokenize_generic(_scrub_secret_spans(text, version=tv), version=tv)
                    )
                    if _keep_query_term(t, tv) and not _secret_like(t, version=tv)
                ]
                path_hit_pos = np.zeros(state.n_active, dtype=bool)
                for qt_p in dense_excl_terms:
                    p_arr = bm25.path_postings.get(qt_p)
                    if p_arr is not None and p_arr.size:
                        path_hit_pos[p_arr] = True
                anchor_vec = vecs[0] if q_anchor is None else q_anchor  # the whole query, never a clause
                d_all_q0 = dense_scores(anchor_vec)
                # Safe-row statistics; withheld rows sort out of the reserve entirely (z = -inf).
                stats0 = _safe_dense_stats(d_all_q0, state._pos_safe_mask)
                if stats0 is None:
                    zd0 = np.full(d_all_q0.shape, -np.inf, dtype=np.float64)
                else:
                    dm0, ds0 = stats0
                    zd0 = (d_all_q0 - dm0) / ds0
                    if not state._pos_safe_mask.all():
                        zd0 = np.where(state._pos_safe_mask, zd0, -np.inf).astype(zd0.dtype, copy=False)
                d_ord0 = _dense_reserve_order(zd0, state.active_ids)
                dense_elig = eligible_mask & (zd0 >= 2.2)
                dense_elig[path_hit_pos] = False
                for qt_b in dense_excl_terms:
                    tid = bm25.lookup.get(qt_b)
                    if tid is not None:
                        dense_elig[bm25.post_pos[bm25.off[tid]:bm25.off[tid + 1]]] = False
                seen_dense_groups: set[int] = set()
                for pos_d in d_ord0.tolist():
                    g_d = int(bm25.sha_group[pos_d])
                    if g_d in seen_dense_groups:
                        continue
                    seen_dense_groups.add(g_d)
                    if g_d in chosen_groups or g_d in collapsed_groups:
                        continue
                    safe = best_safe_occ(g_d, zd0, dense_elig, check_cap=True)
                    if safe is None:
                        continue
                    u_d = int(state.active_ids[safe])
                    if u_d in chosen or u_d in collapsed_members:
                        continue
                    srcs.setdefault(u_d, state.pointers[u_d].source_id)
                    canon_of(u_d)
                    sc_d = float(zd0[safe])
                    if u_d not in explicit_total:
                        explicit_total[u_d] = sc_d
                        total[u_d] = sc_d
                    admit(u_d)
                    admit_origin[u_d] = "dense"  # zero-overlap semantic reserve
                    break

        if dense_on and hybrid_bm25 and k >= 2 and graph_enabled:
            # Zero-overlap bridge slots: candidates of a facet's dense+graph lane with NO facet term in the full
            # BM25 postings (keyword fusion buries them). dense_or_graph_score = max(centered dense cosine / the
            # facet's top dense cosine, orient rank score / the facet's top rank score). Every unit's dense
            # cosine must clear the seed floor (and be positive). A direct (non-bridge) unit additionally needs
            # dense >= 0.75 * top dense cosine regardless of graph rank, plus a positive pinned edge (either
            # direction) to another unit of the facet's lane; a diffused non-seed bridge (role "bridge")
            # instead needs orient rank score >= 0.50 * the facet's top rank score.
            quota = min(_BRIDGE_SLOTS, max(0, k - q2_reserve - len(selected)))
            bridge: dict[int, float] = {}
            positive_edges: dict[int, frozenset[int]] = {}  # each lane row is charged once, across facets

            def linked_units(lane: Sequence[int]) -> set[int]:
                """Lane units joined to another lane unit by a positive pinned edge in either direction,
                over the rows (lane order) the shared allowance admits."""
                members, linked = set(lane), set()
                for x in lane:
                    if x not in positive_edges:
                        row = edges.row(state.rows, x)
                        if row is None:
                            break
                        positive_edges[x] = frozenset(dst for dst, w in row.items() if w > 0.0)
                    if hits := (positive_edges[x] & members) - {x}:
                        linked.add(x)
                        linked |= hits
                return linked

            for i, (text, base) in enumerate(zip(texts, bases)):
                if not quota or not base.pointers:
                    continue
                dense_i = dense_scores(vecs[i])
                top_d, top_s = float(dense_i.max()), max(base.pointer_scores)
                if top_d <= 0.0 or top_s <= 0.0:
                    continue
                tids = bm25.query_tids(text)
                linked: set[int] | None = None  # resolved only for a direct unit that passes every other gate
                for p, role, s_ in zip(base.pointers, base.pointer_roles, base.pointer_scores):
                    u = p.unit_id
                    c, pos = canon.get(u), int(state.id_to_pos[u])
                    d = float(dense_i[pos])
                    if c is None or c in chosen or d < floor or (role != "bridge" and d <= 0.0):
                        continue
                    if role == "bridge" and s_ / top_s < _BRIDGE_DIFFUSED_REL:
                        continue
                    if role != "bridge" and d < _BRIDGE_REL * top_d:
                        continue
                    rel = max(d / top_d, s_ / top_s)
                    if bm25.overlaps(pos, tids):
                        continue
                    if role != "bridge":
                        if linked is None:
                            linked = linked_units([q.unit_id for q in base.pointers])
                        if u not in linked:
                            continue
                    bridge[c] = max(bridge.get(c, 0.0), rel)
            while quota > 0 and (u := best(bridge, capped=True)) is not None:
                take(u)  # no qualifying candidate: the quota stays unused (never admits noise)
                quota -= 1
        if folder_diversity:
            qualified = {
                _folder_of(srcs[u]) for _, m in explicit_merged for u in sorted(m, key=lambda x: (-m[x], x))[:k]
            }
            seen = {_folder_of(srcs[u]) for u in selected}
            max_reserved = min(k, max(2, k // 2))
            while len(selected) < k - q2_reserve and len(seen) < max_reserved:
                # re-scored each round with the same soft near-duplicate penalty (max_cos moves on take)
                open_folders = qualified - seen
                u = best({c: explicit_total[c] for c in cand if c in explicit_total and _folder_of(srcs[c]) in open_folders}, capped=True)
                if u is None:
                    break
                seen.add(_folder_of(srcs[u]))
                take(u)
        n_cand = len(cand)  # hop-2 admissions below extend `cand` but never the census
        clue, seeds, hop2_ids, h2_score, ranked2 = None, [], [], {}, []
        ranked2_over: list[int] = []  # tail_lift bridges with NO under-cap occurrence: post-fill fallback only
        h2_raw_scores: dict[int, float] = {}
        h2_fused: np.ndarray | None = None
        hop2_encode_ms = 0.0
        # hop2_quota_eff: never more than k - 1 (hop-1 keeps a slot) nor more than the spare slots left
        q2 = (min(int(hop2_quota), max(0, k - 1), max(0, k - len(selected)))
              if sig_2hop and not legacy_lex else 0)
        if q2 > 0 and hop1_seeds > 0 and sig_terms > 0:
            # Bounded signature two-hop inside the SAME pin: hop-1 = the selected units in priority order (then
            # the primary facet's base ranking); zero raw reads, requested-facet RRF scores never change.
            seeds = list(selected[: int(hop1_seeds)])
            for p in bases[0].pointers:
                if len(seeds) >= int(hop1_seeds):
                    break
                c = group_rep(p.unit_id)
                if c not in seeds and c not in collapsed_members:
                    seeds.append(c)
            if tail_lift:
                # If unique/rare query entities were admitted via the rare-term reserve, seed Hop-2
                # strictly from those entity anchors (+ slot 1 only when rare_admitted is empty)
                # so common-word decoys' df=2 tokens cannot outvote the query entity's bridge token.
                # Seed Hop-2 from reserve-admitted rare anchors first, then early-selected rare anchors,
                # falling back to selected[:2] only when no rare query term matched at all.
                tl_rare = rare_admitted + [u for u in rare_covered if u not in rare_admitted]
                tl_seeds = (
                    list(tl_rare[: min(int(hop1_seeds), 2)])
                    if tl_rare
                    else list(selected[: min(int(hop1_seeds), 2)])
                )
                # Scrubbed query + subquery tokens never become clue terms (v1 pins: no clue at all).
                q_tok_set = _query_text_terms((query, *subqueries), bm25.tokenizer_version)
                clue = _hop2_tail_lift_gate(state, bm25, tl_seeds, q_tok_set, q2, sig_terms)
                if clue:
                    rsj_u_h2 = max(math.log(float(bm25.n) + 1.0), 1.0)
                    # The clue's body + path posting union is exactly the support of its BM25F scores.
                    h2_lex = bm25.scores_bm25f(clue)
                    z_h2_lex = np.where(h2_lex > 0.0, 2.0 * (h2_lex / rsj_u_h2), 0.0)
                    seed_groups = {grp(su) for su in tl_seeds}
                    excluded_h2_groups = chosen_groups | collapsed_groups | seed_groups
                    excluded_arr = np.fromiter(
                        excluded_h2_groups, dtype=bm25.sha_group.dtype, count=len(excluded_h2_groups),
                    )
                    h2_elig_mask = eligible_mask & (h2_lex > 0.0)
                    if excluded_arr.size:
                        h2_elig_mask &= ~np.isin(bm25.sha_group, excluded_arr)

                    def seed_overlap(pos_i: int) -> bool:
                        uid_i = int(state.active_ids[pos_i])
                        return any(token_overlap(uid_i, su) >= 0.65 for su in tl_seeds)

                    h2_fused = z_h2_lex
                    if not _hop2_has_candidate(np.flatnonzero(h2_elig_mask), seed_overlap):
                        # No eligible clue posting: no Hop-2 encode and no z_matrix GEMV.
                        h2_elig_mask = np.zeros(state.n_active, dtype=bool)
                    elif dense_on:
                        text2 = hop2_query(query, clue)
                        encode_t0 = time.perf_counter()
                        text2_vec = _encode_hop2_query(self.encoder, text2)
                        hop2_encode_ms = (time.perf_counter() - encode_t0) * 1000.0
                        h2_den = state.score_dense(state.center_vector(text2_vec))
                        h2_stats = _safe_dense_stats(h2_den, state._pos_safe_mask)
                        if h2_stats is None:
                            z_h2_den = np.zeros(h2_den.shape, dtype=np.float64)
                        else:
                            hd_m, hd_s = h2_stats
                            z_h2_den = np.maximum(0.0, (h2_den - hd_m) / hd_s)
                            if not state._pos_safe_mask.all():
                                z_h2_den = np.where(state._pos_safe_mask, z_h2_den, 0.0).astype(
                                    z_h2_den.dtype, copy=False)
                        h2_fused = z_h2_lex + (0.5 * lam) * z_h2_den
                    # ONE admission floor for every dense weight: lam only moves h2_fused, never the gate.
                    h2_elig_mask &= h2_fused >= 2.0
                    # Apply every eligibility gate BEFORE distinct-SHA truncation so dense-only decoys
                    # cannot hide a lower-ranked lexical bridge.
                    for pos_i in np.flatnonzero(h2_elig_mask).tolist():
                        if seed_overlap(pos_i):
                            h2_elig_mask[pos_i] = False
                    h2_hit = np.flatnonzero(h2_elig_mask)
                    h2_order = h2_hit[np.lexsort((state.active_ids[h2_hit], -h2_fused[h2_hit]))]
                    seen_h2_groups: set[int] = set()
                    ranked2_hits: list[tuple[int, int]] = []
                    over_hits: list[tuple[int, int]] = []
                    for pos_i in h2_order.tolist():
                        g = int(bm25.sha_group[pos_i])
                        if g in seen_h2_groups:
                            continue
                        seen_h2_groups.add(g)
                        cap_pos = best_safe_occ(g, h2_fused, h2_elig_mask, check_cap=True)
                        if cap_pos is not None:
                            ranked2_hits.append((int(state.active_ids[cap_pos]), cap_pos))
                            continue
                        # No under-cap occurrence: never dropped, only deferred to the over-cap
                        # fallback (after capped fill, before ordinary over-cap fill).
                        over_pos = best_safe_occ(g, h2_fused, h2_elig_mask)
                        if over_pos is not None:
                            over_hits.append((int(state.active_ids[over_pos]), over_pos))

                    def h2_rank_key(item: tuple[int, int]) -> tuple[float, str, int]:
                        return (
                            -float(h2_fused[item[1]]),
                            state._src_names[int(state._pos_src_idx[item[1]])],
                            -item[0],
                        )

                    ranked2_hits.sort(key=h2_rank_key)
                    over_hits.sort(key=h2_rank_key)
                    for c, cap_pos in ranked2_hits[: max(pool, q2 * 4)]:
                        ranked2.append(c)
                        h2_raw_scores[c] = float(h2_fused[cap_pos])
                    for c, over_pos in over_hits[: max(pool, q2 * 4)]:
                        ranked2_over.append(c)
                        h2_raw_scores[c] = float(h2_fused[over_pos])

                    def gated_h2_unit(c: int, *, capped: bool = True) -> int | None:
                        """Best safe eligible occurrence of `c`'s exact-SHA group (an under-cap one
                        first); `capped=False` (post-fill fallback) admits an over-cap occurrence."""
                        g = grp(c)
                        if g in chosen_groups or g in collapsed_groups:
                            return None
                        safe = best_safe_occ(g, h2_fused, h2_elig_mask)
                        if safe is None:
                            return None
                        u = int(state.active_ids[safe])
                        srcs.setdefault(u, state.pointers[u].source_id)
                        if not under_cap(u):
                            in_cap = best_safe_occ(g, h2_fused, h2_elig_mask, check_cap=True)
                            if in_cap is not None:
                                u = int(state.active_ids[in_cap])
                                srcs.setdefault(u, state.pointers[u].source_id)
                            elif capped:
                                return None
                        if u in chosen:
                            return None
                        return u if (not capped or under_cap(u)) else None

                    def pick_h2(remaining: list[int], *, capped: bool) -> int | None:
                        """Pop the remaining group whose CURRENT gated alias ranks best by `h2_rank_key`.

                        Aliases are recomputed at every admission (a filled source cap can substitute a
                        lower-scoring alias), so a stale pre-admission rank never jumps a better group.
                        Ineligibility is monotone (chosen groups and source counts only grow), so groups
                        with no gated alias are dropped for good."""
                        best: tuple[tuple[float, str, int], int, int] | None = None
                        live: list[int] = []
                        for c in remaining:
                            u = gated_h2_unit(c, capped=capped)
                            if u is None:
                                continue
                            key = h2_rank_key((u, int(state.id_to_pos[u])))
                            if best is None or key < best[0]:
                                best = (key, u, len(live))
                            live.append(c)
                        if best is not None:
                            del live[best[2]]
                        remaining[:] = live
                        return None if best is None else best[1]

                    h2_remaining = list(ranked2)
                    while len(hop2_ids) < q2 and (c := pick_h2(h2_remaining, capped=True)) is not None:
                        canon_of(c)
                        admit(c)
                        hop2_ids.append(c)
                        h2_score[c] = float(h2_fused[int(state.id_to_pos[c])])
            else:
                clue = clean_clue(signature_clue(
                    state, [state.pointers[u] for u in seeds], query, n_terms=sig_terms,
                    subqueries=subqueries, bm25=bm25,
                ))
                if clue:  # ONE encode + ONE graph-free dense lookup on z_matrix; no encode without clue terms
                    text2 = hop2_query(query, clue)
                    _, lookup2 = self._two_hop_lookups(
                        k=k, n_seeds=int(orient_kw["n_seeds"]), hop2_quota=q2,
                        **{key: v for key, v in orient_kw.items() if key not in ("n_seeds", "steps", "transport_quota")},
                    )
                    encode_t0 = time.perf_counter()
                    text2_vec = _encode_hop2_query(self.encoder, text2)
                    hop2_encode_ms = (time.perf_counter() - encode_t0) * 1000.0
                    if collapsed_members:
                        # Every active member of the collapsed sha groups, gathered per group (no corpus scan).
                        collapsed_all_units: set[int] = {
                            int(state.active_ids[pos])
                            for g in {grp(u) for u in collapsed_members}
                            for pos in bm25.sha_members(g)
                        }
                    else:
                        collapsed_all_units = set()
                    hop2_excl = collapsed_all_units | suppressed_uids
                    hop2 = self._orient_once(text2, text2_vec, state,
                                             max_per_source=max_per_source, sha_index=bm25,
                                             exclude_units=hop2_excl, **lookup2)
                    for p in hop2.pointers:
                        c = group_rep(p.unit_id)
                        if c not in collapsed_members and c not in suppressed_uids and c not in ranked2:
                            ranked2.append(c)
                    seed_set = set(seeds)
                    ranked2 = [
                        c for c in ranked2
                        if (c not in chosen and grp(c) not in chosen_groups and c not in seed_set
                            and c not in collapsed_members and c not in suppressed_uids
                            and eligible_mask[int(state.id_to_pos[c])])
                    ]
                    # Under-cap hop-2 candidates first; over-cap hop-2 waits until AFTER ordinary in-cap fill.
                    for rank, c in enumerate(ranked2, start=1):
                        if len(hop2_ids) >= q2:
                            break
                        srcs.setdefault(c, state.pointers[c].source_id)
                        if c in chosen or grp(c) in chosen_groups or not under_cap(c):
                            continue
                        canon_of(c)
                        admit(c)
                        hop2_ids.append(c)
                        h2_score[c] = 1.0 / (_RRF_K + rank)
        q2_reserve = 0  # Release unused reservations after Hop-2 eligibility and admissions resolve.
        if dedup_revisions and len(requested_merged) >= 2:
            facet_lanes: dict[int, list[int]] = {}
            for fi, m in requested_merged:
                facet_lanes[fi] = [
                    u for u in sorted(
                        m,
                        key=lambda unit: (
                            (-mag_f[fi][unit], -m[unit], -explicit_total.get(unit, 0.0), unit)
                            if legacy_lex else (-m[unit], -explicit_total.get(unit, 0.0), unit)
                        ),
                    )
                    if u not in chosen and u not in collapsed_members and u not in suppressed_uids and grp(u) not in collapsed_groups
                ]
            lane_pos = {fi: 0 for fi, _ in requested_merged}
            while len(selected) < k:
                progressed = False
                for fi, _ in requested_merged:
                    lane = facet_lanes[fi]
                    while lane_pos[fi] < len(lane):
                        u = lane[lane_pos[fi]]
                        lane_pos[fi] += 1
                        if (u in chosen or grp(u) in chosen_groups or grp(u) in collapsed_groups
                                or u in collapsed_members or not under_cap(u)):
                            continue
                        take(u)
                        progressed = True
                        break
                    if len(selected) >= k:
                        break
                if not progressed:
                    break
        while len(selected) < k and (u := general_fill(capped=True)) is not None:
            take(u)
        if (ranked2 or ranked2_over) and len(hop2_ids) < q2 and len(selected) < k:
            # Over-cap hop-2 fallback: qualifying bridges (now over cap, or never under it) outrank
            # ordinary over-cap fill picks below.
            if tail_lift:
                # Same dynamic pick as the capped pass over ONE pool (ranked2 + never-under-cap groups):
                # the best current gated alias wins whichever list it came from.
                over_pool = list(dict.fromkeys([*ranked2, *ranked2_over]))
                while (len(hop2_ids) < q2 and len(selected) < k
                       and (c := pick_h2(over_pool, capped=False)) is not None):
                    canon_of(c)
                    admit(c)
                    hop2_ids.append(c)
                    h2_score[c] = float(h2_fused[int(state.id_to_pos[c])])
            else:
                for rank, c in enumerate(ranked2 + ranked2_over, start=1):
                    if len(hop2_ids) >= q2 or len(selected) >= k:
                        break
                    srcs.setdefault(c, state.pointers[c].source_id)
                    if c in chosen or grp(c) in chosen_groups or c in collapsed_members:
                        continue
                    canon_of(c)
                    admit(c)
                    hop2_ids.append(c)
                    h2_score[c] = 1.0 / (_RRF_K + rank)
        while len(selected) < k and (u := general_fill(capped=False)) is not None:
            take(u)  # soft cap: over-cap candidates only fill leftover slots

        h2_set = set(hop2_ids)
        if dedup_revisions and len(requested_merged) >= 2:
            final = list(selected)
        elif legacy_lex:
            final = sorted(selected, key=lambda u: (-mag_all[u], -total[u], u))
        elif len(explicit_merged) >= 2 and facet_winners:
            fw_set = set(facet_winners)
            rest = sorted((u for u in selected if u not in h2_set and u not in fw_set), key=lambda u: (-total[u], u))
            final = list(facet_winners) + rest + hop2_ids
        elif cad21_active:
            top2 = sorted(admitted_top2, key=lambda u: (-total[u], u))
            top2_set = set(top2)
            # Preserve interleaved admission order for slots after Top-2 so decayed picks stay early (@3/@6).
            rest = [u for u in selected if u not in h2_set and u not in top2_set]
            final = top2 + rest + hop2_ids
        else:
            final = sorted((u for u in selected if u not in h2_set), key=lambda u: (-total[u], u)) + hop2_ids
        follow_score_map: dict[int, float] = {}
        if follow_uids and k > 0:
            follow_scores = self._follow_neighbor_scores(
                state, bm25, follow_uids, suppressed_mask, k,
                seed_query_scores=seed_query_scores,
                allow_dense=dense_on, allow_graph=(dense_on and not legacy_lex and graph_enabled),
                edge_ledger=edges,
            )
            f_pos = np.flatnonzero(follow_scores > 0.0)
            if f_pos.size:
                f_order = f_pos[np.lexsort((state.active_ids[f_pos], -follow_scores[f_pos]))]
                existing_uids = set(final)
                # Ranking / content-grouping ONLY (`pointer_content_sha256`), never receipt custody.
                existing_hashes = {pointer_content_sha256(state.pointers[u]) for u in final}
                f_src_counts = Counter(state.pointers[u].source_id for u in final)
                max_promote = min(max(1, k // 2), k)
                promoted: list[tuple[int, float]] = []
                for p_idx in f_order.tolist():
                    uid = int(state.active_ids[p_idx])
                    if uid in existing_uids or uid in suppressed_uids or uid in collapsed_members:
                        continue
                    ptr = state.pointers[uid]
                    if pointer_content_sha256(ptr) in existing_hashes:
                        continue
                    if max_per_source is not None and f_src_counts[ptr.source_id] >= max_per_source:
                        continue
                    promoted.append((uid, float(follow_scores[p_idx])))
                    existing_uids.add(uid)
                    existing_hashes.add(pointer_content_sha256(ptr))
                    f_src_counts[ptr.source_id] += 1
                    if len(promoted) >= max_promote:
                        break
                if promoted:
                    keep_n = max(0, k - len(promoted))
                    final = list(final[:keep_n])
                    for uid, sc in promoted:
                        srcs.setdefault(uid, state.pointers[uid].source_id)
                        canon_of(uid)
                        admit(uid)
                        follow_score_map[uid] = sc
                        admit_origin[uid] = "hop2" if dense_on else "lex"
                        final.append(uid)
                    final = final[:k]
                    final_set = set(final)
                    hop2_ids = [u for u in hop2_ids if u in final_set]
                    h2_set = set(hop2_ids)
                    chosen.clear()
                    chosen.update(final_set)
                    chosen_groups.clear()
                    chosen_groups.update(grp(u) for u in final)
                    selected[:] = final
        base_roles: dict[int, str] = {}
        for base in reversed(bases):
            # keyed by canonical id: a canonical exact copy no lane scored keeps its scored copy's role
            base_roles.update({canon.get(p.unit_id, p.unit_id): r for p, r in zip(base.pointers, base.pointer_roles)})
        base_roles.update((u, "hop2") for u in hop2_ids)
        base_roles.update((u, "follow") for u in follow_score_map)
        roles = tuple(base_roles.get(u, "direct") for u in final)
        ptrs = tuple(state.pointers[u] for u in final)
        origins: dict[int, set[str]] = defaultdict(set)
        for tag, members in (("lex", origin_lex), ("dense", origin_dense), ("graph", origin_graph)):
            for u in members:
                origins[canon.get(u, u)].add(tag)
                origins[u].add(tag)

        def lane_of(u: int) -> str:
            if u in h2_set:
                return "hop2"
            if u in admit_origin:
                return admit_origin[u]
            if legacy_lex:
                return "lex"
            o = origins.get(u, set())
            if tail_lift:  # the fused score's own components at this occurrence
                pos_u = int(state.id_to_pos[u])
                return _origin_lane(bool(tl_lex_mask[pos_u]), bool(tl_dense_mask[pos_u]) or "dense" in o)
            return _origin_lane("lex" in o, "dense" in o, "graph" in o)

        ptr_lanes = tuple(lane_of(u) for u in final)
        candidate_tail: tuple[str, ...] = ()
        if tail_sources > 0 and ptrs:
            excluded_sources = {p.source_id for p in ptrs}
            excluded_groups = {grp(p.unit_id) for p in ptrs}
            tail: list[str] = []
            tail_groups: list[int] = []
            seen_tail_sources: set[str] = set()
            seen_tail_groups: set[int] = set()

            def append_tail(
                units: Iterable[int], limit: int, *, out: list[str] | None = None,
                seen: set[str] | None = None, out_groups: list[int] | None = None,
                score_arr: np.ndarray | None = None,
            ) -> None:
                target = tail if out is None else out
                target_groups = tail_groups if out_groups is None and out is None else out_groups
                source_seen = seen_tail_sources if seen is None else seen
                for unit in units:
                    if len(target) >= limit:
                        break
                    u_int = int(unit)
                    if u_int in suppressed_uids or not eligible_mask[int(state.id_to_pos[u_int])]:
                        continue
                    canonical = group_rep(u_int)
                    g = grp(canonical)
                    if (canonical in collapsed_members or canonical in suppressed_uids
                            or not eligible_mask[int(state.id_to_pos[canonical])]
                            or g in excluded_groups or g in collapsed_groups
                            or g in seen_tail_groups):
                        continue
                    if tail_lift:
                        blocked_sources = excluded_sources | source_seen
                        scores = occ_fused_total if score_arr is None else score_arr
                        safe: int | None = None
                        best_key: tuple[float, str, int] | None = None
                        for p_value in bm25.sha_members(g):
                            p = int(p_value)
                            if not eligible_mask[p]:
                                continue
                            uid = int(state.active_ids[p])
                            sid = state._src_names[int(state._pos_src_idx[p])]
                            if sid in blocked_sources:
                                continue
                            key = (float(scores[p]), sid, -uid)
                            if best_key is None or key > best_key:
                                best_key, safe = key, p
                        if safe is None:
                            continue
                        canonical = int(state.active_ids[safe])
                    source_id = state.pointers[canonical].source_id
                    if (_is_public_secret_path(source_id, int(state.tokenizer_version)) or source_id in excluded_sources
                            or source_id in source_seen):
                        continue
                    target.append(source_id)
                    if target_groups is not None:
                        target_groups.append(g)
                    source_seen.add(source_id)
                    seen_tail_groups.add(g)

            dense_scores_tail: np.ndarray | None = None
            dense_tail: np.ndarray | None = None

            def dense_masked() -> np.ndarray:
                nonlocal dense_scores_tail
                if dense_scores_tail is None:
                    anchor = vecs[0] if q_anchor is None else q_anchor
                    dense_scores_tail = np.array(dense_scores(anchor), copy=True)
                    if not eligible_mask.all():
                        dense_scores_tail[~eligible_mask] = -np.inf
                    if collapsed_groups:
                        collapsed_group_arr = np.fromiter(collapsed_groups, dtype=bm25.sha_group.dtype)
                        dense_scores_tail[np.isin(bm25.sha_group, collapsed_group_arr)] = -np.inf
                return dense_scores_tail

            def src_max_64() -> np.ndarray:
                nonlocal dense_tail
                if dense_tail is None:
                    src_pos, n_src = state._pos_src_idx, len(state._src_names)
                    positions = _source_capped_dense_positions(dense_masked(), src_pos, n_src, 64, 1)
                    dense_tail = state.active_ids[positions]
                return dense_tail

            if not dense_on:
                # The ordinary tail is the same lexical candidate order; never invoke dense_masked/src_max_64.
                append_tail(cand, tail_sources)
            else:
                if state.max_degree == 0:
                    # Keep a bounded dense-only lane even when graph-free candidates fill the tail.
                    reserved = min(8, max(1, tail_sources // 3))
                    append_tail(cand, max(0, tail_sources - reserved))
                    append_tail(src_max_64(), tail_sources, score_arr=dense_masked())
                    append_tail(cand, tail_sources)
                else:
                    append_tail(cand, tail_sources)
                if len(tail) < tail_sources:
                    append_tail(src_max_64(), tail_sources, score_arr=dense_masked())
            inc_tail = tail
            candidate_tail = tuple(inc_tail)
            inc_quota = (tail_sources + 1) // 2

            if (dense_on and csr_tail
                    and (inc_quota < tail_sources or len(inc_tail) < tail_sources)
                    and state.tok_tid is not None and state.tok_off is not None
                    and bm25.sha_size.size > 0):
                src_pos, n_src = state._pos_src_idx, len(state._src_names)
                masked_groups = excluded_groups | collapsed_groups
                csr_elig = ~np.isin(
                    bm25.sha_group,
                    np.fromiter(masked_groups, dtype=bm25.sha_group.dtype, count=len(masked_groups)),
                )
                csr_elig &= eligible_mask
                excluded_src_pos = np.fromiter(
                    (i for i, name in enumerate(state._src_names) if name in excluded_sources),
                    dtype=np.int64,
                )
                if excluded_src_pos.size:
                    csr_elig &= ~np.isin(src_pos, excluded_src_pos)

                max_sha_size = int(bm25.sha_size.max())
                seed_postings: dict[int, tuple[int, int] | None] = {}

                def qualifying_postings(tid: int) -> tuple[int, int] | None:
                    if tid not in seed_postings:
                        a, b = int(bm25.off[tid]), int(bm25.off[tid + 1])
                        df = int(bm25.df[tid])
                        if 2 <= df <= 20 * max_sha_size:
                            post = bm25.post_pos[a:b]
                            post = post[eligible_mask[post]]
                            sha_df = np.unique(bm25.sha_group[post]).size
                            if 2 <= sha_df <= 20:
                                seed_postings[tid] = (a, b)
                            else:
                                seed_postings[tid] = None
                        else:
                            seed_postings[tid] = None
                    return seed_postings[tid]

                anchor_sets: dict[int, set[int]] = {}
                for s_idx, seed_uid in enumerate(final[:6]):
                    tids = state.token_ids_for(seed_uid)
                    if tids is None:
                        continue
                    for tid_value in tids:
                        postings = qualifying_postings(int(tid_value))
                        if postings is None:
                            continue
                        a, b = postings
                        for p_value in bm25.post_pos[a:b]:
                            p = int(p_value)
                            if csr_elig[p]:
                                anchor_sets.setdefault(int(src_pos[p]), set()).add(s_idx)

                csr_entries: list[tuple[str, int]] = []
                if anchor_sets:
                    csr_dense = np.where(csr_elig, dense_masked(), -np.inf)
                    frontier_sources = np.fromiter(anchor_sets, dtype=np.int64, count=len(anchor_sets))
                    frontier_pos = np.flatnonzero(
                        csr_elig & np.isin(src_pos, frontier_sources) & np.isfinite(csr_dense)
                    )
                    best_by_source: dict[int, int] = {}
                    if frontier_pos.size:
                        best_scores = np.full(n_src, -np.inf, dtype=np.float64)
                        np.maximum.at(best_scores, src_pos[frontier_pos], csr_dense[frontier_pos])
                        best_pos = frontier_pos[
                            csr_dense[frontier_pos] == best_scores[src_pos[frontier_pos]]
                        ]
                        best_pos = best_pos[np.lexsort((best_pos, src_pos[best_pos]))]
                        _, first = np.unique(src_pos[best_pos], return_index=True)
                        best_by_source = {
                            int(src_pos[best_pos[i]]): int(best_pos[i]) for i in first
                        }
                    ranked_sources = []
                    for src_idx, anchors in anchor_sets.items():
                        best_p = best_by_source.get(src_idx)
                        if best_p is None:
                            continue
                        score = float(csr_dense[best_p]) + 0.06 * len(anchors)
                        ranked_sources.append((score, str(state._src_names[src_idx]), best_p))
                    ranked_sources.sort(key=lambda item: (-item[0], item[1]))
                    csr_seen_sources: set[str] = set()
                    csr_seen_groups: set[int] = set()
                    for _, source_id, best_p in ranked_sources:
                        if len(csr_entries) >= tail_sources:
                            break
                        g = int(bm25.sha_group[best_p])
                        if (source_id in excluded_sources or source_id in csr_seen_sources
                                or g in masked_groups or g in csr_seen_groups):
                            continue
                        if tail_lift:
                            occ_elig = csr_elig.copy()
                            blocked_sources = excluded_sources | csr_seen_sources
                            blocked_src = np.asarray(
                                [sid in blocked_sources for sid in state._src_names], dtype=bool,
                            )
                            occ_elig &= ~blocked_src[state._pos_src_idx]
                            safe = best_safe_occ(g, csr_dense, occ_elig)
                            if safe is None:
                                continue
                            best_p = safe
                            source_id = state._src_names[int(state._pos_src_idx[safe])]
                        csr_entries.append((source_id, g))
                        csr_seen_sources.add(source_id)
                        csr_seen_groups.add(g)

                if csr_entries:
                    inc_entries = list(zip(inc_tail, tail_groups))
                    mixed: list[str] = []
                    mixed_seen: set[str] = set()
                    mixed_groups: set[int] = set()
                    for lane in (inc_entries[:inc_quota], csr_entries, inc_entries[inc_quota:]):
                        for source_id, g in lane:
                            if len(mixed) >= tail_sources:
                                break
                            if source_id in mixed_seen or g in mixed_groups:
                                continue
                            mixed.append(source_id)
                            mixed_seen.add(source_id)
                            mixed_groups.add(g)
                    candidate_tail = tuple(mixed)
        src_summary = ", ".join(f"{_esc_prose(s_)} ({c})" for s_, c in Counter(p.source_id for p in ptrs).most_common(6))
        collapsed = (
            sum({grp(u): int(n) for u, n in dup_counts.items()}.values())
            if tail_lift else sum(dup_counts.values())
        )
        merged_by_facet = dict(explicit_merged)

        # A requested facet is uncovered unless its best promoted canonical match is actually returned;
        # unrelated high-cosine near-duplicates must NEVER suppress UNCOVERED_FACET.
        # An exact-SHA alias of the facet's best match counts as returned (same bytes).
        uncovered = any(
            (b := _tie_pick(
                merged_by_facet.get(i, {}), srcs, mag_f[i], strict_mags=legacy_lex,
            )) is None or (b not in chosen and grp(b) not in chosen_groups)
            for i in range(len(requested_explicit))
        )

        src_content = _src_content_ids(state)
        cand_content: dict[str, int] = {}

        def content_of(u: int) -> int:
            return int(src_content[int(state._pos_src_idx[int(state.id_to_pos[u])])])

        def siblings(u: int) -> tuple[str, ...]:
            """Up to 3 other sources: collapsed revisions + near-dups demoted against u (distinct-content
            variants, listed first under tail_lift) and mirrors -- the FULL active exact-sha group (already
            counted by `dup_copies`) plus every whole-file exact mirror of u's source (census SHA-256) --
            each reverse-lexicographic. A mirror is never a variant, even through a different near-dup chunk."""
            own, g_u = srcs[u], grp(u)
            if not cand_content:
                cand_content.update((srcs[c], content_of(c)) for c in cand)
            c_u = content_of(u)
            mirrors = {state.pointers[int(state.active_ids[p])].source_id for p in bm25.sha_members(g_u)}
            variants = set(revision_siblings.get(u, ()))
            if ledger.zc is None:
                near = [c for c in cand if c not in chosen and token_overlap(u, c) >= 0.50]
            else:
                cos = ledger.zc @ ledger.zc[idx[u]]
                near = [c for c in cand if c not in chosen and cos[idx[c]] >= _NEAR_DUP_COS]
            for c in near:
                (mirrors if grp(c) == g_u or content_of(c) == c_u else variants).add(srcs[c])
            mirrors.update(s for s in variants if cand_content.get(s) == c_u)
            variants -= mirrors
            tv = int(state.tokenizer_version)
            # tail_lift lists variants before mirrors; rrf keeps one reverse-lexicographic list.
            groups = (variants, mirrors) if tail_lift else (variants | mirrors,)
            ordered = [
                s for group in groups for s in sorted(group, reverse=True)
                if s != own and not _is_public_secret_path(s, tv)
            ]
            return tuple(ordered[:_MAX_SIBLINGS])

        text = (
            f"Surfaced {len(ptrs)} hash-pinned candidate span(s) across {len({p.source_id for p in ptrs})} "
            f"source(s) (evidence_set facets={requested_count}, identical_copies_collapsed={collapsed}, "
            f"folder_diversity={folder_diversity}): {src_summary}."
        )
        sig_kw: dict[str, Any] = {}
        if clue is not None:  # the bounded two-hop pass ran (a clue may still be empty)
            sig_kw = {"latent_clue": _vocab_clue_egress(state, bm25, clue), "hop2_added": len(hop2_ids)}
            text += (f" Signature 2-hop ({len(seeds)} hop-1 units): added {len(hop2_ids)} new hop-2 span(s)."
                     if clue else " SIG_2HOP_NO_CLUE: no hop-2 lookup ran.")
        final_pos = [int(state.id_to_pos[u]) for u in final]
        lane_score_arr = (
            lexical_score_arr if lexical_score_arr is not None
            else occ_fused_total if tail_lift else np.zeros(state.n_active, dtype=np.float64)
        )
        if not tail_lift and not legacy_lex:
            for u, score in explicit_total.items():
                lane_score_arr[int(state.id_to_pos[u])] = float(score)
            for fi, residual_lane in merged:
                if fi is None:
                    for u, score in residual_lane.items():
                        lane_score_arr[int(state.id_to_pos[u])] = float(score)
            for u, score in h2_score.items():
                lane_score_arr[int(state.id_to_pos[u])] = float(score)
            for u in final:
                pos_u = int(state.id_to_pos[u])
                if lane_score_arr[pos_u] <= 0.0:
                    lane_score_arr[pos_u] = float(follow_score_map.get(u, total.get(u, 0.0)))
        for u, sc_f in follow_score_map.items():
            pos_u = int(state.id_to_pos[u])
            if lane_score_arr[pos_u] <= 0.0:
                lane_score_arr[pos_u] = float(sc_f)
        coverage, unshown, unjoined, uncov_terms = bm25.query_term_coverage(
            query, final_pos, state, score_arr=occ_fused_total if tail_lift else lane_score_arr,
            body_only=tail_lift,
        )
        query_text = " ".join((query, *subqueries))
        zero_hit_terms, matched_terms_list = bm25.query_match_facts(
            query_text, final_pos, safe_only=True, max_matched_per_pos=None,
        )
        ptr_matched = tuple(matched_terms_list)
        h2_score_arr: np.ndarray | None = None
        if not tail_lift:
            h2_score_arr = np.zeros(state.n_active, dtype=np.float64)
            for u, score in h2_score.items():
                h2_score_arr[int(state.id_to_pos[u])] = float(score)
        ptr_hot_bands, ptr_indexed_lines = _pointer_line_facts(
            state, ptrs, final_pos, lane_score_arr, bm25.sha_group,
            hop2_ids=h2_set if tail_lift else set(),
            hop2_scores=h2_fused if tail_lift else h2_score_arr,
            collapsed_groups=collapsed_groups,
            query=query_text, bm25=bm25,
            dense_z=tl_dense_z if tail_lift and dense_on else None,
        )
        # Legacy extra-span view remains available; compact MCP emits the merged hot bands below.
        by_src_cand: dict[str, list[int]] = defaultdict(list)
        for cu in cand:
            if cu not in chosen and cu not in collapsed_members:
                by_src_cand[srcs[cu]].append(cu)
        other_spans_out: list[tuple[tuple[int, int], ...]] = []
        for p_u in ptrs:
            extras: list[tuple[int, int]] = []
            if not isinstance(p_u, DerivedPointer) and p_u.line_start is not None and p_u.line_end is not None:
                seen_ranges = [(int(p_u.line_start), int(p_u.line_end))]
                for cu in by_src_cand.get(p_u.source_id, ()):
                    cp = state.pointers[cu]
                    if isinstance(cp, DerivedPointer) or cp.line_start is None or cp.line_end is None:
                        continue
                    ls, le = int(cp.line_start), int(cp.line_end)
                    if all(abs(ls - a) >= 40 and abs(le - b) >= 40 for a, b in seen_ranges):
                        extras.append((ls, le))
                        seen_ranges.append((ls, le))
                        if len(extras) >= 2:
                            break
            other_spans_out.append(tuple(extras))
        ptr_other_spans = tuple(other_spans_out)
        ev_res = replace(
            bases[0],
            query=query,
            orientation_text=text,
            pointers=ptrs,
            pointer_roles=roles,
            pointer_lanes=ptr_lanes,
            pointer_scores=tuple(
                follow_score_map[u] if u in follow_score_map else (h2_score[u] if u in h2_set else total[u])
                for u in final
            ),
            # weakest requested facet (abstentions included): never the optimistic max
            sufficiency_score=min(b.sufficiency_score for b in bases),
            partial=any(b.partial for b in bases) or edges.denials > denials0,
            path_census=_path_census(state, cand[:n_cand]),
            sibling_sources=tuple(siblings(u) for u in final),
            warnings=("UNCOVERED_FACET",) if uncovered else (),
            funnel=replace(
                bases[0].funnel,
                edges_examined=edges.spent - spent0,
                dropped_mass_total=max((float(b.funnel.dropped_mass_total) for b in bases), default=0.0),
                selected_total=len(final),
                selected_direct_seeds=sum(r == "direct" for r in roles),
                selected_diffused_bridges=sum(r == "bridge" for r in roles),
                route_ms=max(0.0, (time.perf_counter() - t0) * 1000.0 - hop2_encode_ms),
                **sig_kw,
            ),
            encode_ms=hop2_encode_ms,
            pointer_terms=tuple(self._signature_terms(state, bm25, u) for u in final),
            pointer_dup_counts=tuple(dup_counts.get(u, 0) for u in final),
            candidate_tail=candidate_tail,
            uncovered_terms=uncov_terms,
            zero_hit_terms=zero_hit_terms,
            pointer_matched_terms=ptr_matched,
            pointer_other_spans=ptr_other_spans,
            active_source_count=int(state._src_safe_mask.sum()),
            active_folder_counts=state._top_safe_folders,
            query_term_coverage=tuple((t, int(c), int(n)) for t, (c, n) in coverage.items()),
            unshown_term_sources=tuple(unshown.items()),
            unjoined_terms=unjoined,
            score_tail=frozen_score_tail,
            pointer_hot_bands=ptr_hot_bands,
            pointer_indexed_lines=ptr_indexed_lines,
        )
        return ev_res

    def _with_pin_facts(
        self,
        query: str,
        result: OrientationResult,
        state: _EnginePinState,
        k: int,
        pretrunc_scores: np.ndarray | None = None,
    ) -> OrientationResult:
        """Project factual MCP diagnostics from the accepted pin on non-evidence routes."""
        _ensure_cartography(state)
        bm25 = self._bm25_for(state)
        final_pos = [int(state.id_to_pos[p.unit_id]) for p in result.pointers]
        lane_scores = (
            np.asarray(pretrunc_scores, dtype=np.float64)
            if pretrunc_scores is not None else np.zeros(state.n_active, dtype=np.float64)
        )
        if pretrunc_scores is None:
            for ptr, score in zip(result.pointers, result.pointer_scores):
                pos = int(state.id_to_pos[ptr.unit_id])
                lane_scores[pos] = max(float(lane_scores[pos]), float(score))
        coverage, unshown, unjoined, uncov_terms = bm25.query_term_coverage(
            query, final_pos, state, score_arr=lane_scores,
        )
        # Uncapped, like `_pointer_provenance`'s q_overlap: one match fact feeds both fields (the
        # compact MCP wire applies its own display cap).
        zero_hit_terms, matched_terms = bm25.query_match_facts(
            query, final_pos, safe_only=True, max_matched_per_pos=None,
        )
        ptr_hot_bands, ptr_indexed_lines = _pointer_line_facts(
            state, result.pointers, final_pos, lane_scores, bm25.sha_group,
            query=query, bm25=bm25,
        )
        return replace(
            result,
            active_source_count=int(state._src_safe_mask.sum()),
            active_folder_counts=state._top_safe_folders,
            query_term_coverage=tuple((t, int(c), int(n)) for t, (c, n) in coverage.items()),
            unshown_term_sources=tuple(unshown.items()),
            unjoined_terms=unjoined,
            uncovered_terms=uncov_terms,
            zero_hit_terms=zero_hit_terms,
            pointer_matched_terms=tuple(matched_terms),
            score_tail=_source_score_tail(state, lane_scores, None, k),
            pointer_hot_bands=ptr_hot_bands,
            pointer_indexed_lines=ptr_indexed_lines,
        )

    def orient(
        self,
        query: str,
        *,
        session_id: str | None = None,
        k: int = 16,
        n_seeds: int = 8,
        steps: int | None = None,
        alpha: float = 0.45,
        frontier_cap: int = 512,
        edge_budget: int | None = 16384,
        transport_quota: int = 6,
        empty_seed_floor: float = 0.05,
        drop_warn_threshold: float = 0.35,
        deep: bool = False,
        hop1_seeds: int = 6,
        hop2_quota: int = 3,
        max_new_tokens: int = 32,
        max_composed_tokens: int = 2048,
        checkpoint_fn: Callable[[str], None] | None = None,
        sig_2hop: bool = False,
        sig_terms: int = 12,
        max_per_source: int | None = None,
        hybrid_bm25: bool = False,
        folder_diversity: bool = False,
        evidence_set: bool = False,
        subqueries: Sequence[str] | None = None,
        center_multivec: bool = False,
        tail_sources: int = 0,
        dedup_revisions: bool = False,
        csr_tail: bool = False,
        lexical_only: bool = False,
        fusion_mode: str = "rrf",
        diversify_cad21: bool = True,
        dense_weight: float | None = None,
        opened: Sequence[Any] = (),
        follow_id: Any = None,
        delta_record: Mapping[str, Any] | None = None,
        delta_binding: Mapping[str, Any] | None = None,
        arm4_isolated: bool = False,
        dense_transport: bool = False,
        lazy_anchors: bool = False,
        lazy_anchor_degree: int = 16,
        max_bridges: int | None = None,
    ) -> OrientationResult:
        """Orient any agent harness strictly over the latent snapshot (zero raw reads).

        Opt-in `evidence_set` / `subqueries` (up to 6 extra facet strings, batch-encoded with the
        query in one call) select a multi-facet evidence set inside one pin: per-facet ranking
        (dense + BM25 when `hybrid_bm25`), exact-sha256 duplicate collapse (`pointer_dup_counts`),
        one reserved slot per supported facet (never near-dup penalized), a soft x0.72 penalty for
        cos >= 0.93 near-duplicates on the remaining slots, near-ties (2%) broken toward the
        reverse-lexicographic source_id, and snapshot-only high-IDF `pointer_terms`. With `evidence_set`
        and no subqueries, a query of 2..6 `;`/newline clauses (>= 2 of them with >= 2 words) is
        auto-split and the clauses become the facets (no extra unsplit facet). An orthogonal-residual lane
        anchored on the whole query (||residual|| >= 0.20) always runs alongside the requested facets
        but only ever takes ONE spare slot after them; `facets=` and UNCOVERED_FACET count requested
        facets only. With `hybrid_bm25` (and `steps > 0`) up to 2 further slots go to zero-lexical-overlap
        graph candidates: direct units need dense >= 0.75 * the facet's top dense cosine; diffused bridges
        need dense >= the seed floor and rank score >= 0.50 * the facet's top (unused when none qualify).
        `evidence_set` + `sig_2hop` adds a bounded signature two-hop inside the same pin: up to
        min(hop2_quota, spare slots) NEW pointers (role "hop2") from one lookup on query + the
        `signature_clue` of the top `hop1_seeds` selected units, without changing facet scores.

        Opt-in `hybrid_bm25` RRF-fuses the orient candidates (up to max(4k, 40)) with snapshot
        binary-BM25; `folder_diversity` reserves at most one slot per qualified top-level
        folder and fills the rest by fused score. Both run inside the same publication pin.

        Coverage honesty (inside the accepted pin, zero raw reads): `path_census` counts distinct
        active sources per path prefix (<= 3 directory segments) over the top-50 pre-truncation
        candidates; `unlisted_siblings` lists up to 6 other active sources under those prefixes
        (reverse-lexicographic basenames); evidence-set pointers carry `sibling_sources` (exact-sha
        group + cos >= 0.93 near-duplicates). `warnings` (UNCOVERED_FACET, LOW_CONFIDENCE when
        sufficiency < 0.25 or no pointers, PARTIAL_FRONTIER when partial or any dropped mass) are
        recomputed from the final result, and the text always ends with ABSENCE_CLAUSE.

        Every latent provider is bound to one immutable publication pin. Any
        head change retries the complete orientation once; a second change
        returns an empty-pointer churn abstention.

        `deep=True` (needs `kv_store` + `kv_reader`) runs a latent two-hop inside that one
        pin: a graph-free (`steps=0`) hop-1 lookup with `max(n_seeds, k)` seeds; the top
        `hop1_seeds` hop-1 units' Tier-1 KV checkpoints are binding-verified, composed, and
        decoded into a one-line clue; a second whole-corpus `steps=0` lookup on
        `query + clue` (ranking `k + hop2_quota` candidates) contributes up to `hop2_quota` NEW
        pointers (`merge_two_hop`).
        `steps`, `transport_quota` are ignored in deep mode. `hop1_seeds=0` is the query-only
        baseline. Zero raw file opens; custody failures return hop-1 pointers with
        `partial=True` and the reason in `funnel.deep_meta["status"]`.

        `sig_2hop=True` (mutually exclusive with `deep`; without `evidence_set`) runs the same pinned two-hop with a
        zero-LLM clue: the top `sig_terms` sparse-signature terms of the top `hop1_seeds` hop-1
        units (`signature_clue`). Tier-0 only; `funnel.deep_meta` stays None.

        `max_per_source` (>= 1; None / 0 = uncapped) is a soft source-diversity cap for seeds and
        returned pointers. Under-cap candidates are preferred; if fewer than `k` exist, over-cap
        candidates can fill the remaining slots, so the result may exceed the cap. Capped calls also
        widen the dense seed window with each active source's best `max_per_source` positive units.

        `center_multivec` (opt-in, default off) scores frontier multivector MaxSim in the pinned epoch-
        centered (and, when fitted, whitened) space on both sides instead of raw multivector . raw query.

        `dense_transport` (opt-in, default off; plain route only) removes the sparse query match from seed
        selection and frontier scoring, so transport is seeded and ranked by dense and graph evidence alone.
        `hybrid_bm25` still fuses snapshot BM25 AFTER transport. Combining it with `evidence_set`,
        `subqueries`, `deep`, `sig_2hop` or `fusion_mode="bounded_rrf"` raises ValueError.

        `lazy_anchors` (opt-in, default off; plain route only, `hybrid_bm25` / `folder_diversity` allowed) serves two
        separate lanes from one query pass. `pointers` are the direct leads of the same call at `steps=0,
        transport_quota=0` (forced; an explicit `steps > 0` raises), with `pointer_agreement` marking lexical/dense
        membership. `bridge_pointers` (at most `max_bridges`, default `k`) are relational discovery leads, never
        factual claims, from exact `lazy_anchor_degree` rows of three anchors rebuilt for this call: the stored
        graph is neither needed nor read, and nothing is cached. The anchors are the top seeds, after the units
        `follow_id` selects when it is given. `bridge_via` names each lead's proposing anchors.
        `max_per_source` caps direct leads only. The rows are charged to `edge_budget` before they are built.

        `steps` omitted (None) means one diffusion hop with `dense_transport`, three otherwise; an
        explicit value always wins.

        `diversify_cad21` (default on) enables the Cad21 single-facet set-cover fill of a hybrid
        tail_lift evidence set (see `_evidence_once`); False restores the pooled fill exactly.

        `dense_weight` (tail_lift evidence sets only; default 1.0, `lexical_only` = 0.0) scales the
        dense lane of the ONE tail_lift path; any weight > 0 requires `hybrid_bm25` (fail-closed, never a
        silent BM25F drop). At 0.0 the call is dense-blind: no query encode, no
        z_matrix read, and `sig_2hop` runs a purely lexical Hop-2. tail_lift evidence results also carry
        `bridge_terms` and `pointer_adds` (see `_bridge_facts`).
        `edge_budget` (None = unrestricted) is ONE allowance for every graph row this call reads: diffusion,
        anchors, evidence bridges and follow expansion, over all facets and both publication attempts. A row
        that does not fit is never read and makes the result `partial`. An attempt whose snapshot was already
        superseded reads no further row. `funnel.edges_examined` counts every entry the call read, discarded
        attempts included, whether it was answered or ORIENTATION_ABORTED.
        `result.loaded_manifest_sha256` carries the accepted pin's manifest identity (not in to_dict()).
        """
        started = time.perf_counter()
        if not isinstance(dense_transport, bool):
            raise ValueError(f"dense_transport must be a bool (got {dense_transport!r})")
        if not isinstance(lazy_anchors, bool):
            raise ValueError(f"lazy_anchors must be a bool (got {lazy_anchors!r})")
        if lazy_anchors:
            if steps is not None and steps > 0:
                raise ValueError(f"lazy_anchors=True serves graph-free direct leads: steps must be 0 (got {steps})")
            for name, value, low in (("lazy_anchor_degree", lazy_anchor_degree, 1), ("max_bridges", max_bridges, 0)):
                if (name, value) != ("max_bridges", None) and (type(value) is not int or value < low):
                    raise ValueError(f"{name} must be an integer >= {low} (got {value!r})")
            steps, transport_quota = 0, 0
        steps = _resolve_steps(steps, dense_transport)
        for option, on in (("dense_transport", dense_transport), ("lazy_anchors", lazy_anchors)):
            unsupported = [name for name, used in (
                ("evidence_set", bool(evidence_set)),
                ("subqueries", subqueries is not None and len(subqueries) > 0),
                ("deep", bool(deep)),
                ("sig_2hop", bool(sig_2hop)),
                ("fusion_mode='bounded_rrf'", fusion_mode == "bounded_rrf"),
            ) if on and used]
            if unsupported:
                raise ValueError(f"{option}=True cannot combine with {', '.join(unsupported)}")
        if fusion_mode not in ("rrf", "tail_lift", "bounded_rrf"):
            raise ValueError(
                f"Unsupported fusion_mode={fusion_mode!r}; expected 'rrf', 'tail_lift', or 'bounded_rrf'"
            )
        if tail_sources < 0:
            raise ValueError(f"need tail_sources >= 0 (got {tail_sources})")
        if csr_tail and (not evidence_set or tail_sources <= 0):
            raise ValueError("csr_tail requires evidence_set=True and tail_sources > 0")
        if max_per_source is not None and max_per_source < 1:
            max_per_source = None  # 0 / negative = uncapped
        opened_receipts = _parse_opened_receipts(opened)
        if follow_id is not None and not opened_receipts:
            raise ValueError("follow_id requires at least one verified receipt in opened")
        if arm4_isolated and (opened_receipts or follow_id is not None):
            raise ValueError("arm4_isolated=True forbids opened/follow_id to prevent trigger-derived leakage")
        verified_binding: dict[str, Any] | None = None
        if delta_record is not None:
            if delta_binding is None:
                raise ValueError(
                    "orient(delta_record=...) requires an independently trusted delta_binding "
                    "(use make_delta_binding() to bind snapshot, commits, and serving pin) (fail-closed)"
                )
            verified_binding = validate_delta_binding(delta_binding, self.head().payload)
            bind_kw = dict(
                expected_snapshot_id=verified_binding["corpus_snapshot_id"],
                expected_commit_before=verified_binding["source_commit_before"],
                expected_commit_after=verified_binding["source_commit_after"],
            )
            if arm4_isolated:
                validate_arm4_isolated_record(delta_record, **bind_kw)
            else:
                validate_source_delta_record(delta_record, **bind_kw)
            effective_query = build_delta_impact_query(
                delta_record, query, arm4_isolated=arm4_isolated, **bind_kw,
            ) or query
        else:
            if delta_binding is not None:
                raise ValueError("delta_binding requires delta_record")
            if arm4_isolated:
                raise ValueError("arm4_isolated=True requires delta_record")
            effective_query = query
        intent_subs = tuple(dict.fromkeys(sq for raw in (subqueries or ()) if (sq := str(raw).strip())))[:6]
        explicit_subs = bool(intent_subs)  # before normalization vs `effective_query`
        subs: list[str] = []
        for sq in subqueries or ():
            sq = str(sq).strip()
            if sq and sq != effective_query and sq not in subs:
                subs.append(sq)
        subs = subs[:6]
        bounded_rrf = fusion_mode == "bounded_rrf"
        if bounded_rrf:
            if not evidence_set:
                raise ValueError("fusion_mode='bounded_rrf' requires evidence_set=True")
            _validate_bounded_rrf_options(
                lexical_only=lexical_only, hybrid_bm25=hybrid_bm25, dense_weight=dense_weight,
                sig_2hop=sig_2hop, dedup_revisions=dedup_revisions, tail_sources=tail_sources,
            )
            if deep:
                raise ValueError("orient: evidence_set/subqueries cannot combine with deep")
            if csr_tail:
                raise ValueError("fusion_mode='bounded_rrf' is incompatible with csr_tail=True")
        evidence = bool(evidence_set or subs)
        tail_lift = evidence and fusion_mode == "tail_lift"
        if lexical_only and not evidence:
            raise ValueError("lexical_only=True requires evidence_set=True or subqueries")
        if lexical_only and (deep or csr_tail or (sig_2hop and not tail_lift)):
            raise ValueError(
                "lexical_only=True cannot combine with deep or csr_tail, nor with sig_2hop outside fusion_mode='tail_lift'"
            )
        if dense_weight is not None and (
            isinstance(dense_weight, bool) or not math.isfinite(float(dense_weight)) or float(dense_weight) < 0.0
        ):
            raise ValueError("dense_weight must be a finite number >= 0")
        if dense_weight is not None:
            if not tail_lift:
                raise ValueError("dense_weight requires evidence_set=True and fusion_mode='tail_lift'")
            if not 0.0 <= float(dense_weight) <= 1.0:
                raise ValueError(f"need 0 <= dense_weight <= 1 (got {dense_weight})")
            if lexical_only and float(dense_weight) != 0.0:
                raise ValueError("lexical_only=True fixes dense_weight=0.0")
        lam = 0.0 if lexical_only else (1.0 if dense_weight is None else float(dense_weight))
        dense_blind = lexical_only or (tail_lift and lam == 0.0)
        if not dense_blind and not self.head().payload.dense_loaded:
            raise ValueError(
                "orient: this Atlas was loaded with load_dense=False (BM25-only); dense retrieval needs "
                "lexical_only=True or dense_weight=0.0 (fail-closed)"
            )
        if tail_lift and not dense_blind and not hybrid_bm25:
            # Fail closed: a dense tail_lift lane never silently drops BM25F (lam == 0 keeps it on).
            raise ValueError("fusion_mode='tail_lift' with dense_weight > 0 requires hybrid_bm25=True")
        if dense_blind and csr_tail:
            raise ValueError("csr_tail needs the dense lane (dense_weight > 0)")
        if deep and sig_2hop:
            raise ValueError("orient: deep=True and sig_2hop=True are mutually exclusive")
        if evidence and deep:
            raise ValueError("orient: evidence_set/subqueries cannot combine with deep")
        if evidence and sig_2hop:  # bounded supplemental pass: the quota is clamped to the spare slots
            if hop1_seeds < 0 or hop2_quota < 0:
                raise ValueError(f"need hop1_seeds >= 0 and hop2_quota >= 0 (got {hop1_seeds}, {hop2_quota})")
        elif (deep or sig_2hop) and (hop1_seeds < 0 or not 0 <= hop2_quota <= k):
            raise ValueError(f"need hop1_seeds >= 0 and 0 <= hop2_quota <= k (got {hop1_seeds}, {hop2_quota}, k={k})")
        if sig_2hop and sig_terms < 0:
            raise ValueError(f"need sig_terms >= 0 (got {sig_terms})")
        fuse = (hybrid_bm25 or folder_diversity) and not evidence
        k_eff = max(k * 4, 40) if fuse else k
        if bounded_rrf:
            bounded_clauses = subs if explicit_subs else (
                _split_auto_facets(effective_query) or _split_natural_subqueries(effective_query)
            )
            bounded_texts = [effective_query, *dict.fromkeys(t for t in bounded_clauses if t != effective_query)]
            auto = []
            inferred_facets = [] if explicit_subs else bounded_texts[1:]
        else:
            bounded_texts = []
            auto = _split_auto_facets(effective_query) if evidence and not explicit_subs else []  # explicit subqueries win
            inferred_facets = (
                _split_natural_subqueries(effective_query)
                if tail_lift and not explicit_subs and not auto
                else []
            )
        encode_t0 = time.perf_counter()
        if dense_blind:
            # This branch MUST stay before every encoder call, including a single-facet request.
            q_raw = None
            vecs = None
        elif bounded_rrf:
            all_vecs = np.asarray(self.encoder.encode_queries(bounded_texts), dtype=np.float32)
            q_raw = all_vecs[0]
            vecs = all_vecs
        elif evidence:
            # ONE encode; row 0 is always the WHOLE query (the residual anchor), never only an auto-split clause
            all_vecs = np.asarray(
                self.encoder.encode_queries(
                    [effective_query, *auto] if auto else [effective_query, *subs, *inferred_facets]
                ),
                dtype=np.float32,
            )
            q_raw = all_vecs[0]
            vecs = all_vecs[1:] if auto else all_vecs
        else:
            q_raw = self.encoder.encode_queries([effective_query])[0]
        initial_encode_ms = 0.0 if dense_blind else (time.perf_counter() - encode_t0) * 1000.0
        rank_score_sinks: dict[int, np.ndarray] = {}
        lazy_sink: dict[int, _LazyQueryPass] | None = {} if lazy_anchors else None
        ledger = _EdgeLedger(edge_budget)  # this call's ONE allowance, across both publication attempts
        if evidence:
            orient_kw = dict(
                n_seeds=n_seeds, steps=steps, alpha=alpha, frontier_cap=frontier_cap, edge_budget=edge_budget,
                transport_quota=transport_quota, empty_seed_floor=empty_seed_floor,
                drop_warn_threshold=drop_warn_threshold, center_multivec=center_multivec,
            )
            callback = lambda pin: self._evidence_once(  # noqa: E731
                effective_query, subs, vecs, pin.payload, k=k, hybrid_bm25=hybrid_bm25,
                folder_diversity=folder_diversity, max_per_source=max_per_source,
                residual=not dense_blind, orient_kw=orient_kw, edge_ledger=ledger,
                facets=bounded_texts if bounded_rrf else (auto or None),
                inferred_facets=inferred_facets, q_anchor=q_raw,
                sig_2hop=sig_2hop, hop1_seeds=hop1_seeds,
                hop2_quota=0 if lexical_only and not tail_lift else hop2_quota, sig_terms=sig_terms,
                tail_sources=tail_sources, dedup_revisions=dedup_revisions, csr_tail=csr_tail,
                lexical_only=lexical_only, fusion_mode=fusion_mode,
                diversify_cad21=False if bounded_rrf else diversify_cad21,
                dense_weight=dense_weight,
                opened_receipts=opened_receipts,
                follow_id=follow_id,
                intent_query=query,
                intent_subqueries=intent_subs,
            )
        elif deep:
            store = self._tier1_store()
            if store is None or self.kv_reader is None:
                raise ValueError("orient(deep=True) requires an attached kv_store (or kv_dir bank) and kv_reader")
            if store.fingerprint != self.kv_reader.fingerprint:
                raise ModelFingerprintMismatch("kv_reader fingerprint does not match the attached Tier-1 store")

            def _deep_base(st: _EnginePinState, excl: set[int] | None, _elig: np.ndarray) -> OrientationResult:
                return self._orient_deep_once(
                    effective_query,
                    q_raw,
                    st,
                    k=k_eff,
                    n_seeds=n_seeds,
                    alpha=alpha,
                    frontier_cap=frontier_cap,
                    edge_budget=edge_budget,
                    empty_seed_floor=empty_seed_floor,
                    drop_warn_threshold=drop_warn_threshold,
                    hop1_seeds=hop1_seeds,
                    hop2_quota=hop2_quota,
                    max_new_tokens=max_new_tokens,
                    max_composed_tokens=max_composed_tokens,
                    checkpoint_fn=checkpoint_fn,
                    max_per_source=max_per_source,
                    center_multivec=center_multivec,
                    exclude_units=excl,
                    edge_ledger=ledger,
                )

            base_fn = _deep_base
        elif sig_2hop:
            def _sig_2hop_base(st: _EnginePinState, excl: set[int] | None, _elig: np.ndarray) -> OrientationResult:
                return self._orient_sig_2hop_once(
                    effective_query,
                    q_raw,
                    st,
                    k=k_eff,
                    n_seeds=n_seeds,
                    alpha=alpha,
                    frontier_cap=frontier_cap,
                    edge_budget=edge_budget,
                    empty_seed_floor=empty_seed_floor,
                    drop_warn_threshold=drop_warn_threshold,
                    hop1_seeds=hop1_seeds,
                    hop2_quota=hop2_quota,
                    sig_terms=sig_terms,
                    max_per_source=max_per_source,
                    center_multivec=center_multivec,
                    exclude_units=excl,
                    edge_ledger=ledger,
                )

            base_fn = _sig_2hop_base
        else:
            def _plain_base(st: _EnginePinState, excl: set[int] | None, elig: np.ndarray) -> OrientationResult:
                return self._orient_once(
                    effective_query,
                    q_raw,
                    st,
                    k=k_eff,
                    n_seeds=n_seeds,
                    steps=steps,
                    alpha=alpha,
                    frontier_cap=frontier_cap,
                    edge_budget=edge_budget,
                    transport_quota=transport_quota,
                    empty_seed_floor=empty_seed_floor,
                    drop_warn_threshold=drop_warn_threshold,
                    max_per_source=max_per_source,
                    center_multivec=center_multivec,
                    exclude_units=excl,
                    rank_score_sink=rank_score_sinks,
                    eligible_mask=elig,
                    dense_transport=dense_transport,
                    edge_ledger=ledger,
                    lazy_sink=lazy_sink,
                )

            base_fn = _plain_base
        if not evidence:
            callback = lambda pin: self._non_evidence_route(  # noqa: E731
                pin.payload, base_fn, query=effective_query, q_raw=q_raw, opened_receipts=opened_receipts,
                follow_id=follow_id, fuse=fuse, k=k, hybrid_bm25=hybrid_bm25, folder_diversity=folder_diversity,
                max_per_source=max_per_source, rank_score_sink=rank_score_sinks, dense_blind=dense_blind,
                intent_query=query, intent_subqueries=intent_subs,
                graph_enabled=steps > 0 and not deep and not sig_2hop, edge_ledger=ledger,
                lazy_sink=lazy_sink, lazy_degree=lazy_anchor_degree, max_bridges=k if max_bridges is None else max_bridges,
            )
        if verified_binding is not None:
            inner_bound = callback

            def _pin_bound(pin: Pin[_EnginePinState]) -> OrientationResult:
                validate_delta_binding(verified_binding, pin.payload)
                return inner_bound(pin)

            callback = _pin_bound
        attempt = callback
        extra_encode_ms = 0.0
        total_route_ms = 0.0
        route_recorded = False

        def routed(pin: Pin[_EnginePinState]) -> OrientationResult:
            nonlocal extra_encode_ms, total_route_ms, route_recorded
            # Heads are never republished, so an attempt whose pin is no longer the head is already lost.
            ledger.superseded = lambda: self._publication.head() is not pin
            result = attempt(pin)
            extra_encode_ms += result.encode_ms
            total_route_ms += result.funnel.route_ms
            route_recorded = True
            return result

        callback = lambda pin: self._with_unlisted(pin.payload, routed(pin))  # noqa: E731
        read = self._publication.read(callback)
        if read.partial or read.value is None:
            encode_ms = initial_encode_ms + extra_encode_ms
            return _coverage_honest(OrientationResult(
                query=query,
                orientation_text=(
                    "ORIENTATION_FENCED: a durable disk commit is in progress (or its outcome is "
                    "not yet reconciled); retry after it completes or after refresh()."
                    if getattr(read, "fenced", False) else
                    "ORIENTATION_ABORTED: Atlas changed during both pinned attempts; "
                    "retry the query against the current snapshot."
                ),
                pointers=(),
                pointer_roles=(),
                pointer_scores=(),
                sufficiency_score=0.0,
                partial=True,
                epoch_id=0,
                data_version=0,
                funnel=FunnelTelemetry(
                    0, 0, 0, ledger.spent, 0.0, 0, 0, 0,
                    total_route_ms if route_recorded else max(0.0, (time.perf_counter() - started) * 1000.0 - encode_ms),
                ),
                encode_ms=encode_ms,
                active_source_count=0,
                loaded_manifest_sha256="",
            ))  # churn: no cartography (nothing from an unaccepted pin is released)
        result = replace(
            read.value,
            encode_ms=initial_encode_ms + extra_encode_ms,
            funnel=replace(read.value.funnel, route_ms=total_route_ms, edges_examined=ledger.spent),
            loaded_manifest_sha256=str(read.pin.payload.loaded_manifest_sha256),
            generation_instance_id=read.pin.payload.receipt_generation_id,
        )
        if not evidence:
            result = self._with_pin_facts(
                effective_query, result, read.pin.payload, k,
                pretrunc_scores=rank_score_sinks.get(id(read.pin.payload)),
            )
        if not result.active_folder_counts:
            _ensure_cartography(read.pin.payload)
            result = replace(result, active_folder_counts=read.pin.payload._top_safe_folders)
        result = _pointer_provenance(
            read.pin.payload, result, self._bm25_for(read.pin.payload),
            query_text=" ".join([effective_query, *subs]), lexical_only=dense_blind,
        )
        if tail_lift:
            result = _bridge_facts(
                read.pin.payload, self._bm25_for(read.pin.payload), result,
                query_text=" ".join([effective_query, *subs]),
            )
        return _coverage_honest(
            self._finalize_result(result, session_id=session_id, pin_version=read.pin.version)
        )

    def _finalize_result(
        self, result: OrientationResult, *, session_id: str | None, pin_version: int | None = None
    ) -> OrientationResult:
        """Apply per-session and reader effects only after publication accepts the pin."""
        if session_id is not None and result.pointers:
            selected = {p.unit_id for p in result.pointers}
            with self._session_lock:
                head = self._publication.head()
                is_current = (
                    head.payload.epoch_id == result.epoch_id
                    and head.payload.data_version == result.data_version
                    and (pin_version is None or head.version == pin_version)
                )
                eff_pv = head.version if pin_version is None else pin_version
                previous = self._sessions.get(session_id)
                if not is_current:
                    new_count = len(selected)
                elif (previous is not None and previous[0] == eff_pv
                        and previous[1] == result.epoch_id
                        and previous[2] == result.data_version):
                    seen = previous[3]
                    new_count = sum(uid not in seen for uid in selected)
                    seen.update(selected)
                else:
                    new_count = len(selected)
                    self._sessions[session_id] = (
                        eff_pv, result.epoch_id, result.data_version, set(selected)
                    )
                    if len(self._sessions) > 256:
                        oldest = next(iter(self._sessions))
                        if oldest != session_id:
                            del self._sessions[oldest]
            result = replace(
                result,
                orientation_text=(
                    result.orientation_text
                    + f" Session '{session_id}': {new_count}/{len(result.pointers)} new spans."
                ),
            )
        if self.reader_fn is not None and result.pointers:
            result = replace(
                result, orientation_text=self.reader_fn(result.query, result)
            )
        return result
