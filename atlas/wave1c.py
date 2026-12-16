"""Wave-1C cross-repo contract adapter (`sutra_lsr.source_delta_record.v1`) and offline judge.

Zero cross-repo Python imports: strictly validates UTF-8 (no-BOM, no-duplicate-key) JSON payloads
against `sutra_lsr.source_delta_record.v1`, enforces v3 custody redaction, fail-closed UTF-8
`text_sha256` & coordinate/op bindings, trusted pin/commit admission bindings, strict Arm-4
isolation (`strip_arm4_triggers` + fail-closed isolated adapter), and a metadata-independent
standalone offline partition judge for `sutra_lsr.source_delta_gold.v1` (NEVER called from
inference paths).
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
import copy
import hashlib
import json
import re
from pathlib import Path
import threading
from typing import Any

from .chunk import is_secret_path_v3, redact_text_v3

SOURCE_DELTA_RECORD_SCHEMA = "sutra_lsr.source_delta_record.v1"
SOURCE_DELTA_GOLD_SCHEMA = "sutra_lsr.source_delta_gold.v1"

_VALID_DELTA_OPS = frozenset({"replace", "insert", "delete"})
_VALID_MUTATION_KINDS = frozenset({
    "value_edit",
    "delete",
    "rule_activation",
    "negation",
    "cardinality_crossing",
    "assumption_relaxation",
})
_VALID_TRIGGER_KINDS = frozenset({
    "ast_def_use",
    "config_key",
    "contract_clause",
    "entity_phrase_span",
})
_VALID_PROVENANCE_LEVELS = frozenset({"exercised", "edited", "discriminated"})
_VALID_SOURCE_ORIGINS = frozenset({
    "published_pre_edit",
    "post_edit_source",
    "independently_derived",
})
_VALID_STRUCTURAL_CATEGORIES = frozenset({
    "edited_source",
    "exact_observed",
    "exact_unobserved",
    "non_exact_semantic",
    "non_exact_implicit",
    "protected_unrelated_or_history",
})

_RECORD_REQUIRED_KEYS = frozenset({
    "schema",
    "record_id",
    "corpus_snapshot_id",
    "source_commit_before",
    "source_commit_after",
    "delta_ops",
    "observed_provenance",
    "artifacts",
})
_RECORD_ALLOWED_KEYS = _RECORD_REQUIRED_KEYS | frozenset({"exact_triggers"})
_GOLD_LEAK_KEYS = frozenset({
    "spans",
    "must_refresh",
    "collateral_protected",
    "structural_category",
    "ground_truth",
    "gold",
})
_DELTA_OP_REQUIRED_KEYS = frozenset({
    "op",
    "doc_id",
    "span_id",
    "char_range",
    "byte_range",
    "old_text",
    "new_text",
})
_DELTA_OP_ALLOWED_KEYS = _DELTA_OP_REQUIRED_KEYS | frozenset({"mutation_kind"})
_TRIGGER_REQUIRED_KEYS = frozenset({
    "trigger_id",
    "extractor_version",
    "trigger_kind",
    "symbol_or_key",
    "candidate_doc_ids",
    "query_terms",
})
_TRIGGER_ALLOWED_KEYS = _TRIGGER_REQUIRED_KEYS | frozenset({"candidate_span_refs"})
_SPAN_REF_KEYS = frozenset({"doc_id", "span_id", "order_idx"})
_PROVENANCE_KEYS = frozenset({"from_doc_id", "to_doc_id", "evidence_level"})
_ARTIFACT_REQUIRED_KEYS = frozenset({"doc_id", "span_id", "text", "text_sha256"})
_ARTIFACT_ALLOWED_KEYS = _ARTIFACT_REQUIRED_KEYS | frozenset({"source_origin"})
_GOLD_REQUIRED_KEYS = frozenset({"schema", "record_id", "spans"})
_GOLD_SPAN_REQUIRED_KEYS = frozenset({"doc_id", "span_id", "must_refresh", "collateral_protected"})
_GOLD_SPAN_ALLOWED_KEYS = _GOLD_SPAN_REQUIRED_KEYS | frozenset({"structural_category", "rationale"})
_DELTA_BINDING_REQUIRED_KEYS = frozenset({
    "corpus_snapshot_id",
    "source_commit_before",
    "source_commit_after",
    "epoch_id",
    "data_version",
    "pin_digest",
})
_DELTA_BINDING_ALLOWED_KEYS = _DELTA_BINDING_REQUIRED_KEYS | frozenset({"manifest_sha256"})
_HEX64 = frozenset("0123456789abcdef")


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _require_nonempty_str(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value


def _require_v3_redacted(text: str, field: str) -> None:
    if redact_text_v3(text) != text:
        raise ValueError(f"{field} contains unredacted v3 secret material (fail-closed)")


def _require_safe_doc_id(value: Any, field: str) -> str:
    doc_id = _require_nonempty_str(value, field)
    _require_v3_redacted(doc_id, field)
    if is_secret_path_v3(doc_id):
        raise ValueError(f"{field} references a custody-unsafe secret path (fail-closed)")
    return doc_id


def _require_hex64(value: Any, field: str) -> str:
    if not isinstance(value, str) or len(value) != 64 or any(c not in _HEX64 for c in value):
        raise ValueError(f"{field} must be a 64-character lowercase hex SHA-256")
    return value


def _require_range(value: Any, field: str) -> tuple[int, int]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{field} must be a 2-element [start, end] integer range")
    a, b = value[0], value[1]
    if not (_is_strict_int(a) and _is_strict_int(b)):
        raise ValueError(f"{field} bounds must be strict integers")
    if a < 0 or b < a:
        raise ValueError(f"{field} must satisfy 0 <= start <= end (got [{a}, {b}])")
    return int(a), int(b)


def _reject_gold_leaks(obj: Mapping[str, Any], where: str) -> None:
    leaked = _GOLD_LEAK_KEYS & set(obj.keys())
    if leaked:
        raise ValueError(f"{where} contains forbidden judge-only key(s): {sorted(leaked)} (fail-closed)")


def _no_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate JSON object key {key!r} (fail-closed)")
        out[key] = value
    return out


def _read_strict_utf8_json(path: str | Path) -> dict[str, Any]:
    raw = Path(path).read_bytes()
    if raw.startswith(b"\xef\xbb\xbf"):
        raise ValueError(f"{path}: UTF-8 BOM is forbidden by Wave-1C contract (fail-closed)")
    try:
        parsed = json.loads(raw.decode("utf-8"), object_pairs_hook=_no_duplicate_json_keys)
    except (UnicodeDecodeError, ValueError) as exc:
        raise ValueError(f"{path}: invalid UTF-8 JSON ({exc})") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"{path}: top-level JSON value must be an object")
    return parsed


_PIN_DIGEST_LOCK = threading.Lock()


def pin_state_digest(state: Any) -> str:
    """Deterministic SHA-256 identity of a pinned serving state's active pointers & generation.

    A frozen engine `_EnginePinState` caches its digest once (`_pin_digest_cache`, an `init=False`
    field, so a `dataclasses.replace()` copy starts uncached); any other object is hashed afresh."""
    from .engine import _EnginePinState  # lazy: engine imports this module

    if type(state) is _EnginePinState:
        cached = state._pin_digest_cache
        if isinstance(cached, str):
            return cached
        with _PIN_DIGEST_LOCK:  # double-checked: concurrent cold-cache callers compute it ONCE
            cached = state._pin_digest_cache
            if not isinstance(cached, str):
                cached = _compute_pin_digest(state)
                object.__setattr__(state, "_pin_digest_cache", cached)
        return cached
    return _compute_pin_digest(state)


def _compute_pin_digest(state: Any) -> str:
    """Raw-only pins keep the exact legacy `wave1c-pin-v1` digest; a pin serving derived (PDF / DOCX)
    units hashes `wave1c-pin-v2-canonical` + uid + canonical R5 identity of EVERY pointer (the same
    rule as `mcp_orient.snapshot_content_digest`)."""
    items = [(uid, state.pointers[uid]) for uid in sorted(int(u) for u in state.active_ids)]
    h = hashlib.sha256()
    if any(getattr(p, "kind", "raw") == "derived" for _uid, p in items):
        from .snapshot import CANONICAL_PIN_DIGEST_TAG, update_canonical_pointer_digest

        h.update(f"wave1c-pin-{CANONICAL_PIN_DIGEST_TAG}:{int(state.epoch_id)}:{int(state.data_version)}\n"
                 .encode("utf-8"))
        update_canonical_pointer_digest(h, items, state.source_obs)
        return h.hexdigest()
    h.update(f"wave1c-pin-v1:{int(state.epoch_id)}:{int(state.data_version)}\n".encode("utf-8"))
    for uid, p in items:
        h.update(f"{uid}:{p.source_id}:{p.byte_start}:{p.byte_end}:{p.sha256}\n".encode("utf-8"))
    return h.hexdigest()


def make_delta_binding(
    atlas_or_state: Any,
    *,
    corpus_snapshot_id: str,
    source_commit_before: str,
    source_commit_after: str,
) -> dict[str, Any]:
    """Construct an independently trusted Wave-1C admission binding pinned to `atlas_or_state`."""
    state = atlas_or_state.head().payload if hasattr(atlas_or_state, "head") else atlas_or_state
    snap_id = _require_nonempty_str(corpus_snapshot_id, "corpus_snapshot_id")
    cb = _require_nonempty_str(source_commit_before, "source_commit_before")
    ca = _require_nonempty_str(source_commit_after, "source_commit_after")
    for field, val in (("corpus_snapshot_id", snap_id), ("source_commit_before", cb), ("source_commit_after", ca)):
        _require_v3_redacted(val, field)
    binding: dict[str, Any] = {
        "corpus_snapshot_id": snap_id,
        "source_commit_before": cb,
        "source_commit_after": ca,
        "epoch_id": int(state.epoch_id),
        "data_version": int(state.data_version),
        "pin_digest": pin_state_digest(state),
    }
    manifest_sha = str(getattr(state, "loaded_manifest_sha256", "") or "")
    if manifest_sha:
        binding["manifest_sha256"] = manifest_sha
    return binding


def validate_delta_binding(binding: Mapping[str, Any], state: Any) -> dict[str, Any]:
    """Fail-closed verification of a trusted Wave-1C binding against the live serving pin."""
    if not isinstance(binding, Mapping):
        raise ValueError(
            "delta_record requires an independently trusted delta_binding mapping "
            "(corpus_snapshot_id, source_commit_before, source_commit_after, epoch_id, data_version, pin_digest)"
        )
    keys = set(binding.keys())
    missing = sorted(_DELTA_BINDING_REQUIRED_KEYS - keys)
    if missing:
        raise ValueError(f"delta_binding missing required key(s): {missing} (fail-closed)")
    unknown = sorted(keys - _DELTA_BINDING_ALLOWED_KEYS)
    if unknown:
        raise ValueError(f"delta_binding contains unexpected key(s): {unknown} (fail-closed)")
    snap_id = _require_nonempty_str(binding["corpus_snapshot_id"], "delta_binding.corpus_snapshot_id")
    cb = _require_nonempty_str(binding["source_commit_before"], "delta_binding.source_commit_before")
    ca = _require_nonempty_str(binding["source_commit_after"], "delta_binding.source_commit_after")
    for field, val in (
        ("delta_binding.corpus_snapshot_id", snap_id),
        ("delta_binding.source_commit_before", cb),
        ("delta_binding.source_commit_after", ca),
    ):
        _require_v3_redacted(val, field)
    epoch_id = binding["epoch_id"]
    data_version = binding["data_version"]
    if not (_is_strict_int(epoch_id) and _is_strict_int(data_version)) or epoch_id < 0 or data_version < 0:
        raise ValueError("delta_binding epoch_id/data_version must be non-negative integers")
    pin_digest = _require_hex64(binding["pin_digest"], "delta_binding.pin_digest")
    if int(epoch_id) != int(state.epoch_id) or int(data_version) != int(state.data_version):
        raise ValueError(
            f"delta_binding pin generation mismatch: binding has (epoch={epoch_id}, data_version={data_version}), "
            f"serving pin has (epoch={state.epoch_id}, data_version={state.data_version})"
        )
    actual_digest = pin_state_digest(state)
    if pin_digest != actual_digest:
        raise ValueError("delta_binding pin_digest does not match the serving Atlas pin (fail-closed)")
    pin_manifest = str(getattr(state, "loaded_manifest_sha256", "") or "")
    out: dict[str, Any] = {
        "corpus_snapshot_id": snap_id,
        "source_commit_before": cb,
        "source_commit_after": ca,
        "epoch_id": int(epoch_id),
        "data_version": int(data_version),
        "pin_digest": pin_digest,
    }
    if pin_manifest:
        if "manifest_sha256" not in binding:
            raise ValueError("delta_binding must supply manifest_sha256 for a persisted Atlas pin (fail-closed)")
        m_sha = _require_hex64(binding["manifest_sha256"], "delta_binding.manifest_sha256")
        if m_sha != pin_manifest:
            raise ValueError("delta_binding manifest_sha256 does not match the serving Atlas manifest (fail-closed)")
        out["manifest_sha256"] = m_sha
    elif "manifest_sha256" in binding:
        m_sha = _require_hex64(binding["manifest_sha256"], "delta_binding.manifest_sha256")
        raise ValueError(
            f"delta_binding supplied manifest_sha256={m_sha[:12]}... for an in-memory unpersisted pin (fail-closed)"
        )
    return out


def _validate_delta_op_against_artifact(
    op: Mapping[str, Any],
    artifact: Mapping[str, Any],
    ctx: str,
    *,
    pre_edit_text: str | None = None,
) -> None:
    """Strictly verify char_range, byte_range, UTF-8 prefix offset, and op text semantics against artifact.

    For `delete` operations:
      - When `source_origin` is absent or `"published_pre_edit"`, deletion MUST match `old_text`
        verbatim at exact UTF-8 char/byte offsets inside the artifact text (never accepting
        unverified length-only fallbacks).
      - When `source_origin == "post_edit_source"`, deletion requires trusted `pre_edit_text`
        evidence verifying `pre_edit_text[c0:c1] == old_text`, exact UTF-8 offsets, and exact
        post-edit reconstruction `pre_edit_text[:c0] + pre_edit_text[c1:] == artifact['text']`.
    """
    op_kind = op["op"]
    c0, c1 = op["char_range"]
    b0, b1 = op["byte_range"]
    old_text = op["old_text"]
    new_text = op["new_text"]
    text = artifact["text"]
    origin = artifact.get("source_origin")

    if op_kind == "insert":
        if old_text != "" or new_text == "":
            raise ValueError(f"{ctx}: insert op requires empty old_text and non-empty new_text")
    elif op_kind == "delete":
        if old_text == "" or new_text != "":
            raise ValueError(f"{ctx}: delete op requires non-empty old_text and empty new_text")
    elif op_kind == "replace":
        if old_text == "" or new_text == "":
            raise ValueError(f"{ctx}: replace op requires non-empty old_text and non-empty new_text")

    old_c_len = len(old_text)
    old_b_len = len(old_text.encode("utf-8"))
    new_c_len = len(new_text)
    new_b_len = len(new_text.encode("utf-8"))
    c_len = c1 - c0
    b_len = b1 - b0

    def matches_pre_edit(src_text: str) -> bool:
        if c0 > len(src_text) or c1 > len(src_text):
            return False
        if len(src_text[:c0].encode("utf-8")) != b0:
            return False
        if len(src_text[c0:c1].encode("utf-8")) != b_len:
            return False
        if op_kind == "insert":
            return c_len == 0 and b_len == 0
        return src_text[c0:c1] == old_text and c_len == old_c_len and b_len == old_b_len

    def matches_post_edit() -> bool:
        if c0 > len(text):
            return False
        if len(text[:c0].encode("utf-8")) != b0:
            return False
        if op_kind == "delete":
            if pre_edit_text is None:
                return False
            return matches_pre_edit(pre_edit_text) and (pre_edit_text[:c0] + pre_edit_text[c1:] == text)
        if c0 + new_c_len > len(text) or text[c0 : c0 + new_c_len] != new_text:
            return False
        if op_kind == "insert":
            return (c_len == 0 and b_len == 0) or (c_len == new_c_len and b_len == new_b_len)
        return (c_len == new_c_len and b_len == new_b_len) or (c_len == old_c_len and b_len == old_b_len)

    if origin == "published_pre_edit":
        ok = matches_pre_edit(text)
    elif origin == "post_edit_source":
        if op_kind == "delete" and pre_edit_text is None:
            raise ValueError(
                f"{ctx}: delete op against post_edit_source artifact requires trusted pre_edit_texts evidence (fail-closed)"
            )
        ok = matches_post_edit()
    elif origin == "independently_derived":
        ok = matches_pre_edit(text)
    else:
        # Origin-free backward-compatible mode: delete MUST unconditionally verify directly
        # against the artifact text (post-edit deletion requires explicit source_origin='post_edit_source').
        ok = matches_pre_edit(text) if op_kind == "delete" else (
            matches_pre_edit(text) or matches_post_edit()
        )
    if not ok:
        raise ValueError(
            f"{ctx}: char_range [{c0}, {c1}] / byte_range [{b0}, {b1}] does not match "
            f"{op_kind!r} edit against matched artifact text"
        )


def validate_source_delta_record(
    record: Mapping[str, Any],
    *,
    expected_snapshot_id: str | None = None,
    expected_commit_before: str | None = None,
    expected_commit_after: str | None = None,
    pre_edit_texts: Mapping[tuple[str, str], str] | None = None,
) -> dict[str, Any]:
    """Fail-closed validator for `sutra_lsr.source_delta_record.v1`.

    Validates schema, snapshot/commit bindings, strict char/byte ranges against matched artifact
    text, UTF-8 `text_sha256`, v3 secret redaction, required `extractor_version` on every trigger,
    `observed_provenance` enums, and optional Batch 62 extensions (`candidate_span_refs`,
    `source_origin`, distinguishing absent from present invalid/null values).
    """
    if not isinstance(record, Mapping):
        raise ValueError("source_delta_record must be a JSON object mapping")
    _reject_gold_leaks(record, "source_delta_record")
    keys = set(record.keys())
    missing = sorted(_RECORD_REQUIRED_KEYS - keys)
    if missing:
        raise ValueError(f"source_delta_record missing required key(s): {missing}")
    unknown = sorted(keys - _RECORD_ALLOWED_KEYS)
    if unknown:
        raise ValueError(f"source_delta_record contains unexpected key(s): {unknown}")

    schema = _require_nonempty_str(record["schema"], "schema")
    if schema != SOURCE_DELTA_RECORD_SCHEMA:
        raise ValueError(f"unsupported schema {schema!r}; expected {SOURCE_DELTA_RECORD_SCHEMA!r}")

    record_id = _require_nonempty_str(record["record_id"], "record_id")
    snapshot_id = _require_nonempty_str(record["corpus_snapshot_id"], "corpus_snapshot_id")
    commit_before = _require_nonempty_str(record["source_commit_before"], "source_commit_before")
    commit_after = _require_nonempty_str(record["source_commit_after"], "source_commit_after")
    for name, val in (
        ("record_id", record_id),
        ("corpus_snapshot_id", snapshot_id),
        ("source_commit_before", commit_before),
        ("source_commit_after", commit_after),
    ):
        _require_v3_redacted(val, name)

    if expected_snapshot_id is not None and snapshot_id != expected_snapshot_id:
        raise ValueError(
            f"corpus_snapshot_id mismatch: got {snapshot_id!r}, expected {expected_snapshot_id!r}"
        )
    if expected_commit_before is not None and commit_before != expected_commit_before:
        raise ValueError(
            f"source_commit_before mismatch: got {commit_before!r}, expected {expected_commit_before!r}"
        )
    if expected_commit_after is not None and commit_after != expected_commit_after:
        raise ValueError(
            f"source_commit_after mismatch: got {commit_after!r}, expected {expected_commit_after!r}"
        )

    # artifacts (validated first so delta_ops can be verified against exact artifact text)
    raw_arts = record["artifacts"]
    if not isinstance(raw_arts, list):
        raise ValueError("artifacts must be a list")
    norm_arts: list[dict[str, Any]] = []
    art_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for i, art in enumerate(raw_arts):
        ctx = f"artifacts[{i}]"
        if not isinstance(art, Mapping):
            raise ValueError(f"{ctx} must be an object")
        _reject_gold_leaks(art, ctx)
        a_keys = set(art.keys())
        a_missing = sorted(_ARTIFACT_REQUIRED_KEYS - a_keys)
        if a_missing:
            raise ValueError(f"{ctx} missing required key(s): {a_missing}")
        a_unknown = sorted(a_keys - _ARTIFACT_ALLOWED_KEYS)
        if a_unknown:
            raise ValueError(f"{ctx} contains unexpected key(s): {a_unknown}")
        doc_id = _require_safe_doc_id(art["doc_id"], f"{ctx}.doc_id")
        span_id = _require_nonempty_str(art["span_id"], f"{ctx}.span_id")
        _require_v3_redacted(span_id, f"{ctx}.span_id")
        text = art["text"]
        if not isinstance(text, str):
            raise ValueError(f"{ctx}.text must be a string")
        _require_v3_redacted(text, f"{ctx}.text")
        declared_sha = _require_hex64(art["text_sha256"], f"{ctx}.text_sha256")
        actual_sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if actual_sha != declared_sha:
            raise ValueError(
                f"{ctx}.text_sha256 mismatch: declared {declared_sha}, actual UTF-8 SHA-256 {actual_sha}"
            )
        norm_art: dict[str, Any] = {
            "doc_id": doc_id,
            "span_id": span_id,
            "text": text,
            "text_sha256": declared_sha,
        }
        if "source_origin" in art:
            origin = art["source_origin"]
            if not isinstance(origin, str) or origin not in _VALID_SOURCE_ORIGINS:
                raise ValueError(f"{ctx}.source_origin invalid: {origin!r}")
            norm_art["source_origin"] = origin
        if (doc_id, span_id) in art_by_key:
            raise ValueError(f"duplicate artifact ({doc_id!r}, {span_id!r})")
        art_by_key[(doc_id, span_id)] = norm_art
        norm_arts.append(norm_art)

    # delta_ops
    raw_ops = record["delta_ops"]
    if not isinstance(raw_ops, list):
        raise ValueError("delta_ops must be a list")
    norm_ops: list[dict[str, Any]] = []
    for i, op_item in enumerate(raw_ops):
        ctx = f"delta_ops[{i}]"
        if not isinstance(op_item, Mapping):
            raise ValueError(f"{ctx} must be an object")
        _reject_gold_leaks(op_item, ctx)
        op_keys = set(op_item.keys())
        op_missing = sorted(_DELTA_OP_REQUIRED_KEYS - op_keys)
        if op_missing:
            raise ValueError(f"{ctx} missing required key(s): {op_missing}")
        op_unknown = sorted(op_keys - _DELTA_OP_ALLOWED_KEYS)
        if op_unknown:
            raise ValueError(f"{ctx} contains unexpected key(s): {op_unknown}")
        op_kind = _require_nonempty_str(op_item["op"], f"{ctx}.op")
        if op_kind not in _VALID_DELTA_OPS:
            raise ValueError(f"{ctx}.op invalid: {op_kind!r}")
        mut_kind = None
        if "mutation_kind" in op_item:
            mut_kind = op_item["mutation_kind"]
            if not isinstance(mut_kind, str) or mut_kind not in _VALID_MUTATION_KINDS:
                raise ValueError(f"{ctx}.mutation_kind invalid: {mut_kind!r}")
        doc_id = _require_safe_doc_id(op_item["doc_id"], f"{ctx}.doc_id")
        span_id = _require_nonempty_str(op_item["span_id"], f"{ctx}.span_id")
        _require_v3_redacted(span_id, f"{ctx}.span_id")
        c0, c1 = _require_range(op_item["char_range"], f"{ctx}.char_range")
        b0, b1 = _require_range(op_item["byte_range"], f"{ctx}.byte_range")
        old_text = op_item["old_text"]
        new_text = op_item["new_text"]
        if not isinstance(old_text, str) or not isinstance(new_text, str):
            raise ValueError(f"{ctx}.old_text and new_text must be strings")
        _require_v3_redacted(old_text, f"{ctx}.old_text")
        _require_v3_redacted(new_text, f"{ctx}.new_text")
        entry: dict[str, Any] = {
            "op": op_kind,
            "doc_id": doc_id,
            "span_id": span_id,
            "char_range": [c0, c1],
            "byte_range": [b0, b1],
            "old_text": old_text,
            "new_text": new_text,
        }
        if mut_kind is not None:
            entry["mutation_kind"] = mut_kind
        matched_art = art_by_key.get((doc_id, span_id))
        if matched_art is None:
            raise ValueError(f"{ctx} references ({doc_id!r}, {span_id!r}) not present in artifacts (fail-closed)")
        pre_text = pre_edit_texts.get((doc_id, span_id)) if pre_edit_texts is not None else None
        if pre_text is not None:
            if not isinstance(pre_text, str):
                raise ValueError(f"pre_edit_texts[({doc_id!r}, {span_id!r})] must be a string")
            _require_v3_redacted(pre_text, f"pre_edit_texts[{doc_id}:{span_id}]")
        _validate_delta_op_against_artifact(entry, matched_art, ctx, pre_edit_text=pre_text)
        norm_ops.append(entry)

    # exact_triggers (optional under Arm 4; absent -> [], explicit null -> fail closed)
    if "exact_triggers" in record:
        raw_triggers = record["exact_triggers"]
        if not isinstance(raw_triggers, list):
            raise ValueError("exact_triggers must be a list")
    else:
        raw_triggers = []
    norm_triggers: list[dict[str, Any]] = []
    for i, trig in enumerate(raw_triggers):
        ctx = f"exact_triggers[{i}]"
        if not isinstance(trig, Mapping):
            raise ValueError(f"{ctx} must be an object")
        _reject_gold_leaks(trig, ctx)
        t_keys = set(trig.keys())
        t_missing = sorted(_TRIGGER_REQUIRED_KEYS - t_keys)
        if t_missing:
            raise ValueError(f"{ctx} missing required key(s): {t_missing}")
        t_unknown = sorted(t_keys - _TRIGGER_ALLOWED_KEYS)
        if t_unknown:
            raise ValueError(f"{ctx} contains unexpected key(s): {t_unknown}")
        trigger_id = _require_nonempty_str(trig["trigger_id"], f"{ctx}.trigger_id")
        extractor_version = _require_nonempty_str(trig["extractor_version"], f"{ctx}.extractor_version")
        _require_v3_redacted(trigger_id, f"{ctx}.trigger_id")
        _require_v3_redacted(extractor_version, f"{ctx}.extractor_version")
        trigger_kind = _require_nonempty_str(trig["trigger_kind"], f"{ctx}.trigger_kind")
        if trigger_kind not in _VALID_TRIGGER_KINDS:
            raise ValueError(f"{ctx}.trigger_kind invalid: {trigger_kind!r}")
        symbol_or_key = _require_nonempty_str(trig["symbol_or_key"], f"{ctx}.symbol_or_key")
        _require_v3_redacted(symbol_or_key, f"{ctx}.symbol_or_key")
        cand_docs = trig["candidate_doc_ids"]
        if not isinstance(cand_docs, list):
            raise ValueError(f"{ctx}.candidate_doc_ids must be a list")
        norm_cand_docs = [_require_safe_doc_id(d, f"{ctx}.candidate_doc_ids[{j}]") for j, d in enumerate(cand_docs)]
        q_terms = trig["query_terms"]
        if not isinstance(q_terms, list):
            raise ValueError(f"{ctx}.query_terms must be a list")
        norm_q_terms: list[str] = []
        for j, term in enumerate(q_terms):
            t_val = _require_nonempty_str(term, f"{ctx}.query_terms[{j}]")
            _require_v3_redacted(t_val, f"{ctx}.query_terms[{j}]")
            norm_q_terms.append(t_val)
        norm_trig: dict[str, Any] = {
            "trigger_id": trigger_id,
            "extractor_version": extractor_version,
            "trigger_kind": trigger_kind,
            "symbol_or_key": symbol_or_key,
            "candidate_doc_ids": norm_cand_docs,
            "query_terms": norm_q_terms,
        }
        if "candidate_span_refs" in trig:
            raw_refs = trig["candidate_span_refs"]
            if not isinstance(raw_refs, list):
                raise ValueError(f"{ctx}.candidate_span_refs must be a list")
            norm_refs: list[dict[str, Any]] = []
            for j, ref in enumerate(raw_refs):
                r_ctx = f"{ctx}.candidate_span_refs[{j}]"
                if not isinstance(ref, Mapping):
                    raise ValueError(f"{r_ctx} must be an object")
                if set(ref.keys()) != _SPAN_REF_KEYS:
                    raise ValueError(f"{r_ctx} must have exact keys {sorted(_SPAN_REF_KEYS)}")
                r_doc = _require_safe_doc_id(ref["doc_id"], f"{r_ctx}.doc_id")
                r_span = _require_nonempty_str(ref["span_id"], f"{r_ctx}.span_id")
                _require_v3_redacted(r_span, f"{r_ctx}.span_id")
                order_idx = ref["order_idx"]
                if not _is_strict_int(order_idx) or order_idx < 0:
                    raise ValueError(f"{r_ctx}.order_idx must be a non-negative integer")
                norm_refs.append({"doc_id": r_doc, "span_id": r_span, "order_idx": int(order_idx)})
            norm_trig["candidate_span_refs"] = norm_refs
        norm_triggers.append(norm_trig)

    # observed_provenance
    raw_prov = record["observed_provenance"]
    if not isinstance(raw_prov, list):
        raise ValueError("observed_provenance must be a list")
    norm_prov: list[dict[str, Any]] = []
    for i, pv in enumerate(raw_prov):
        ctx = f"observed_provenance[{i}]"
        if not isinstance(pv, Mapping):
            raise ValueError(f"{ctx} must be an object")
        _reject_gold_leaks(pv, ctx)
        if set(pv.keys()) != _PROVENANCE_KEYS:
            raise ValueError(f"{ctx} must have exact keys {sorted(_PROVENANCE_KEYS)}")
        from_doc = _require_safe_doc_id(pv["from_doc_id"], f"{ctx}.from_doc_id")
        to_doc = _require_safe_doc_id(pv["to_doc_id"], f"{ctx}.to_doc_id")
        level = _require_nonempty_str(pv["evidence_level"], f"{ctx}.evidence_level")
        if level not in _VALID_PROVENANCE_LEVELS:
            raise ValueError(f"{ctx}.evidence_level invalid: {level!r}")
        norm_prov.append({"from_doc_id": from_doc, "to_doc_id": to_doc, "evidence_level": level})

    return {
        "schema": SOURCE_DELTA_RECORD_SCHEMA,
        "record_id": record_id,
        "corpus_snapshot_id": snapshot_id,
        "source_commit_before": commit_before,
        "source_commit_after": commit_after,
        "delta_ops": norm_ops,
        "exact_triggers": norm_triggers,
        "observed_provenance": norm_prov,
        "artifacts": norm_arts,
    }


def load_source_delta_record(
    path: str | Path,
    *,
    expected_snapshot_id: str | None = None,
    expected_commit_before: str | None = None,
    expected_commit_after: str | None = None,
) -> dict[str, Any]:
    """Load and fail-closed validate a UTF-8 (no-BOM, no-duplicate-keys) `source_delta_record.v1.json`."""
    return validate_source_delta_record(
        _read_strict_utf8_json(path),
        expected_snapshot_id=expected_snapshot_id,
        expected_commit_before=expected_commit_before,
        expected_commit_after=expected_commit_after,
    )


def strip_arm4_triggers(
    record: Mapping[str, Any],
    *,
    expected_snapshot_id: str | None = None,
    expected_commit_before: str | None = None,
    expected_commit_after: str | None = None,
) -> dict[str, Any]:
    """Strip `exact_triggers` BEFORE constructing any queries, caches, candidates, or features.

    Because `exact_triggers` is stripped prior to normalization and never read, arbitrary
    mutation of `exact_triggers` produces a bit-identical stripped record.
    """
    if not isinstance(record, Mapping):
        raise ValueError("source_delta_record must be a JSON object mapping")
    stripped = {k: copy.deepcopy(v) for k, v in record.items() if k != "exact_triggers"}
    stripped["exact_triggers"] = []
    return validate_source_delta_record(
        stripped,
        expected_snapshot_id=expected_snapshot_id,
        expected_commit_before=expected_commit_before,
        expected_commit_after=expected_commit_after,
    )


def validate_arm4_isolated_record(
    record: Mapping[str, Any],
    *,
    expected_snapshot_id: str | None = None,
    expected_commit_before: str | None = None,
    expected_commit_after: str | None = None,
) -> dict[str, Any]:
    """Fail-closed Arm-4 isolated adapter: rejects non-empty `exact_triggers` and strips
    `observed_provenance` from the returned inference view so neither triggers nor reverse
    provenance can ever seed Arm-4 queries, caches, candidates, or features."""
    validated = validate_source_delta_record(
        record,
        expected_snapshot_id=expected_snapshot_id,
        expected_commit_before=expected_commit_before,
        expected_commit_after=expected_commit_after,
    )
    if validated["exact_triggers"]:
        raise ValueError(
            "Arm-4 isolated adapter rejects non-empty exact_triggers; call strip_arm4_triggers() first (fail-closed)"
        )
    return {
        "schema": validated["schema"],
        "record_id": validated["record_id"],
        "corpus_snapshot_id": validated["corpus_snapshot_id"],
        "source_commit_before": validated["source_commit_before"],
        "source_commit_after": validated["source_commit_after"],
        "delta_ops": validated["delta_ops"],
        "exact_triggers": [],
        "observed_provenance": [],
        "artifacts": validated["artifacts"],
    }


# Numeric secrets `redact_text_v3` keeps: SSN shapes, card shapes, contiguous >= 9-digit runs, and
# >= 9 digits split by `-`/`_`/space/`.`. Digit lookarounds (not `\b`) so `x_123456789` is caught.
# Separator runs are canonicalized first (`123 - 45 - 6789` -> `123-45-6789`, `123  45` -> `123 45`).
# A SHORT ordinary decimal (`0.05`: <= 6 digits, not joined by `-`/`_`/`.` to further digits) is one
# value, never a fragment of a separated run, so benign multi-number edits such as `0.05 0.10 30 60`
# survive; a longer or joined dotted token (`123456.789`, `1234.56-789`) still counts toward the run.
_SSN_SHAPE = re.compile(r"(?<!\d)\d{3}[-_ .]\d{2}[-_ .]\d{4}(?!\d)")
_CARD_SHAPE = re.compile(r"(?<!\d)(?:\d{4}(?:[- ]\d{4}){3}|\d{4}[- ]\d{6}[- ]\d{5})(?!\d)")
_LONG_DIGITS = re.compile(r"(?<!\d)\d{9,}(?!\d)")
_SEPARATED_DIGITS = re.compile(r"(?<!\d)\d+(?:[-_ .]\d+)+(?!\d)")
_ORDINARY_DECIMAL = re.compile(r"(?<!\d)(?<!\d[-_.])\d{1,6}\.\d{1,6}(?!\d)(?![-_.]\d)")
_SEPARATOR_RUN = re.compile(r"[ \t]*([-_.])[-_. \t]*|[ \t]+")  # -> its first `-_.`, else one space
_SHORT_DECIMAL_DIGITS = 6
_NUMERIC_VALUE = re.compile(r"\d+(?:\.\d+)*")
_VALUE_EDIT_TOKEN = re.compile(r"\d+(?:\.\d+)+(?!\w)|\w+")  # decimals (`0.05`) stay whole


def _has_numeric_secret(text: str) -> bool:
    """Numeric-secret guard: SSN / card shapes, any contiguous >= 9-digit run, and any separated or
    dotted run of >= 9 digits once short ordinary decimals are set aside as whole values."""
    text = _SEPARATOR_RUN.sub(lambda m: m.group(1) or " ", text)
    if _SSN_SHAPE.search(text) or _CARD_SHAPE.search(text) or _LONG_DIGITS.search(text):
        return True
    masked = _ORDINARY_DECIMAL.sub(  # `#`: a non-digit, non-separator placeholder that never fuses
        lambda m: "#" if sum(c.isdigit() for c in m.group()) <= _SHORT_DECIMAL_DIGITS else m.group(), text)
    return any(sum(c.isdigit() for c in m.group()) >= 9 for m in _SEPARATED_DIGITS.finditer(masked))


def _query_custody_safe(text: str) -> bool:
    return redact_text_v3(text) == text and not _has_numeric_secret(text)


def _sanitized_field(text: str) -> tuple[str, bool]:
    """(v3-redacted text, custody-safe) of one contributing query field, checked WHOLE before any
    tokenization so a secret split across words (`123 45 6789`) is seen as one."""
    text = str(text or "")
    return redact_text_v3(text), _query_custody_safe(text)


def _safe_query_words(text: str) -> list[str]:
    """`\\w+` words of one field; a failing field contributes no digit-bearing word at all."""
    redacted, safe = _sanitized_field(text)
    words = re.findall(r"\w+", redacted)
    return words if safe else [w for w in words if not any(c.isdigit() for c in w)]


def _safe_base_query(text: str) -> str:
    """The base query, line structure kept; when it fails custody it is v3-redacted and every
    digit-bearing word is dropped (its alphabetic context survives)."""
    redacted, safe = _sanitized_field(text)
    if safe:
        return redacted
    return "\n".join(" ".join(w for w in line.split() if not any(c.isdigit() for c in w))
                     for line in redacted.splitlines())


def _edit_words(text: str, *, numeric: bool = False) -> list[str]:
    """Edit-text words: alphabetic words, plus (only with `numeric`, i.e. a value edit) whole
    numeric values such as `30` or `0.05`."""
    words = _VALUE_EDIT_TOKEN.findall(text) if numeric else re.findall(r"\w+", text)
    return [word for word in words if word.casefold() not in {"vs", "versus"}
            and (any(c.isalpha() for c in word) or (numeric and _NUMERIC_VALUE.fullmatch(word) is not None))]


def _field_words(op: Mapping[str, Any], field: str) -> tuple[list[str], list[str]]:
    """(words, admitted numeric values) of one edit field. The WHOLE field is checked against v3
    redaction and the numeric-secret guard before any word is split out: numerics are admitted only
    for a passing `value_edit` field, words come from the redacted text, and a failing field (any
    mutation kind) contributes no digit-bearing word at all (e.g. `x_123456789`)."""
    redacted, safe = _sanitized_field(op[field])
    numeric = safe and op.get("mutation_kind") == "value_edit"
    words = _edit_words(redacted, numeric=numeric)
    if not safe:
        words = [w for w in words if not any(c.isdigit() for c in w)]
    return words, [w for w in words if numeric and _NUMERIC_VALUE.fullmatch(w)]


def _custody_safe_query(base: str, tokens: list[tuple[str, bool]]) -> str:
    """Compose the query and return it only once it provably passes BOTH v3 redaction and the
    numeric-secret guard, on every path: (1) everything; (2) admitted value-edit numerics withdrawn
    as a whole (adjacent values may form a secret shape no single field held); (3) every
    digit-bearing word dropped, v3-redacted to a fixed point; (4) the empty query. Every candidate,
    the empty fallback included, goes through the same `_query_custody_safe` check."""
    def compose(keep) -> str:
        return " ".join(dict.fromkeys(filter(None, [base, *(t for t, v in tokens if keep(t, v))])))

    def candidates():
        yield compose(lambda t, v: True)
        yield compose(lambda t, v: not v)
        query = " ".join(w for w in compose(lambda t, v: True).split() if not any(c.isdigit() for c in w))
        for _ in range(4):  # redaction never adds digits; collapsing its blanks can shift context
            yield query
            query = " ".join(redact_text_v3(query).split())
        yield ""

    for query in candidates():
        if _query_custody_safe(query):
            return query
    raise RuntimeError("custody invariant broken: even the empty query failed the custody check")


def _code_identifier(word: str) -> bool:
    return "_" in word or bool(re.search(r"[a-z][A-Z]", word)) or (len(word) >= 3 and word.isupper())


def build_delta_impact_query(
    record: Mapping[str, Any],
    base_query: str = "",
    *,
    arm4_isolated: bool = False,
    expected_snapshot_id: str | None = None,
    expected_commit_before: str | None = None,
    expected_commit_after: str | None = None,
) -> str:
    """Build a deterministic impact query from a validated `source_delta_record.v1`.

    Under `arm4_isolated=True`, fails closed on non-empty `exact_triggers` and derives query
    text exclusively from `base_query` and `delta_ops` (zero trigger or provenance leakage).
    """
    view = (
        validate_arm4_isolated_record(
            record,
            expected_snapshot_id=expected_snapshot_id,
            expected_commit_before=expected_commit_before,
            expected_commit_after=expected_commit_after,
        )
        if arm4_isolated
        else validate_source_delta_record(
            record,
            expected_snapshot_id=expected_snapshot_id,
            expected_commit_before=expected_commit_before,
            expected_commit_after=expected_commit_after,
        )
    )
    # Every contributing field (base, doc_id, edit texts) is custody-checked WHOLE before tokenizing.
    base = "\n".join(" ".join(line.split()) for line in _safe_base_query(base_query).splitlines()).strip()
    edit_tokens: list[tuple[str, bool]] = []  # (token, admitted value-edit numeric)
    for op in view["delta_ops"]:
        old, old_values = _field_words(op, "old_text")
        new, new_values = _field_words(op, "new_text")
        # Old identifiers locate the edited site; of the numerics only the NEW values are admitted.
        idents = [w for w in old if _code_identifier(w)]
        terms = [(w, False) for w in idents]
        terms.extend((w, w in new_values) for w in new if len(w) >= 3 or _code_identifier(w) or w in new_values)
        if old_values and not new_values and not idents and not any(_code_identifier(w) for w in new):
            terms.extend((w, True) for w in old_values)  # nothing else identifies this value edit
        if not op["new_text"] and not terms:
            terms = [(w, False) for w in old if len(w) >= 4][:3]
        # Numeric path segments identify sources, even when the edit is purely numeric.
        edit_tokens.extend((w, False) for w in _safe_query_words(op["doc_id"])
                           if w.casefold() not in {"vs", "versus"})
        edit_tokens.extend(terms)
    if base and edit_tokens:
        # A terminal separator becomes an interior split once context follows it.
        base = base.rstrip(";?!.: \n")
        while match := re.search(r"(?:^|\s)(?:vs|versus)$", base, re.IGNORECASE):
            base = base[:match.start()].rstrip(";?!.: \n")
    return _custody_safe_query(base, edit_tokens)


def extract_R_from_record(record: Mapping[str, Any]) -> list[str]:
    """Return frozen observed-provenance document IDs in record order."""
    validated = validate_source_delta_record(record)
    return [pv["to_doc_id"] for pv in validated["observed_provenance"]]


def orient_wave1c_with_provenance(
    atlas: Any, query: str, delta_record: Mapping[str, Any], *,
    delta_binding: Mapping[str, Any], **orient_kw: Any,
) -> tuple[Any, list[str]]:
    """Return Arm-2/5 orientation and observed provenance separately for deterministic union."""
    if orient_kw.get("arm4_isolated"):
        raise ValueError("Arm-4 cannot consume provenance")
    observed = extract_R_from_record(delta_record)
    result = atlas.orient(query, delta_record=delta_record, delta_binding=delta_binding, **orient_kw)
    return result, observed


def orient_arm4_isolated(
    atlas: Any,
    query: str,
    delta_record: Mapping[str, Any],
    *,
    delta_binding: Mapping[str, Any],
    **orient_kw: Any,
) -> Any:
    """Run strictly isolated Wave-1C Arm-4 orientation over `atlas`.

    Requires an independently trusted `delta_binding` pinned to `atlas`, strips `exact_triggers`
    BEFORE constructing any queries, caches, candidates, or features, forbids `opened`/`follow_id`
    and `observed_provenance` seeding, and delegates to
    `atlas.orient(..., delta_record=stripped, delta_binding=delta_binding, arm4_isolated=True)`.
    """
    if "opened" in orient_kw and orient_kw["opened"]:
        raise ValueError("orient_arm4_isolated forbids opened receipts to prevent trigger-derived leakage")
    if "follow_id" in orient_kw and orient_kw["follow_id"] is not None:
        raise ValueError("orient_arm4_isolated forbids follow_id to prevent trigger-derived leakage")
    binding = validate_delta_binding(delta_binding, atlas.head().payload)
    if not isinstance(delta_record, Mapping) or "observed_provenance" not in delta_record:
        raise ValueError("Arm-4 requires a source delta record with an observed_provenance field")
    stripped = strip_arm4_triggers(
        {**delta_record, "observed_provenance": []},
        expected_snapshot_id=binding["corpus_snapshot_id"],
        expected_commit_before=binding["source_commit_before"],
        expected_commit_after=binding["source_commit_after"],
    )
    kw = {
        k: v
        for k, v in orient_kw.items()
        if k not in ("opened", "follow_id", "delta_record", "delta_binding", "arm4_isolated")
    }
    return atlas.orient(
        query, delta_record=stripped, delta_binding=binding, arm4_isolated=True, **kw,
    )


# ----------------------------------------------------------------------
# Standalone Offline Judge Helpers (NEVER imported/called by inference)
# ----------------------------------------------------------------------

def validate_source_delta_gold(
    gold: Mapping[str, Any],
    *,
    expected_record_id: str | None = None,
) -> dict[str, Any]:
    """Fail-closed offline validator for `sutra_lsr.source_delta_gold.v1` with v3 path & text custody."""
    if not isinstance(gold, Mapping):
        raise ValueError("source_delta_gold must be a JSON object mapping")
    keys = set(gold.keys())
    if keys != _GOLD_REQUIRED_KEYS:
        raise ValueError(f"source_delta_gold must have exact keys {sorted(_GOLD_REQUIRED_KEYS)}")
    schema = _require_nonempty_str(gold["schema"], "schema")
    if schema != SOURCE_DELTA_GOLD_SCHEMA:
        raise ValueError(f"unsupported gold schema {schema!r}; expected {SOURCE_DELTA_GOLD_SCHEMA!r}")
    record_id = _require_nonempty_str(gold["record_id"], "record_id")
    _require_v3_redacted(record_id, "record_id")
    if expected_record_id is not None and record_id != expected_record_id:
        raise ValueError(f"gold record_id mismatch: got {record_id!r}, expected {expected_record_id!r}")
    raw_spans = gold["spans"]
    if not isinstance(raw_spans, list):
        raise ValueError("gold.spans must be a list")
    seen: set[tuple[str, str]] = set()
    norm_spans: list[dict[str, Any]] = []
    for i, sp in enumerate(raw_spans):
        ctx = f"spans[{i}]"
        if not isinstance(sp, Mapping):
            raise ValueError(f"{ctx} must be an object")
        s_keys = set(sp.keys())
        missing = sorted(_GOLD_SPAN_REQUIRED_KEYS - s_keys)
        if missing:
            raise ValueError(f"{ctx} missing required key(s): {missing}")
        unknown = sorted(s_keys - _GOLD_SPAN_ALLOWED_KEYS)
        if unknown:
            raise ValueError(f"{ctx} contains unexpected key(s): {unknown}")
        doc_id = _require_safe_doc_id(sp["doc_id"], f"{ctx}.doc_id")
        span_id = _require_nonempty_str(sp["span_id"], f"{ctx}.span_id")
        _require_v3_redacted(span_id, f"{ctx}.span_id")
        if (doc_id, span_id) in seen:
            raise ValueError(f"duplicate gold span ({doc_id!r}, {span_id!r})")
        seen.add((doc_id, span_id))
        must_refresh = sp["must_refresh"]
        collateral_protected = sp["collateral_protected"]
        if not isinstance(must_refresh, bool) or not isinstance(collateral_protected, bool):
            raise ValueError(f"{ctx}.must_refresh and collateral_protected must be booleans")
        if must_refresh and collateral_protected:
            raise ValueError(f"{ctx} cannot set both must_refresh=True and collateral_protected=True")
        entry: dict[str, Any] = {
            "doc_id": doc_id,
            "span_id": span_id,
            "must_refresh": must_refresh,
            "collateral_protected": collateral_protected,
        }
        if "structural_category" in sp:
            cat = sp["structural_category"]
            if not isinstance(cat, str) or cat not in _VALID_STRUCTURAL_CATEGORIES:
                raise ValueError(f"{ctx}.structural_category invalid: {cat!r}")
            entry["structural_category"] = cat
        if "rationale" in sp:
            rat = sp["rationale"]
            if not isinstance(rat, str):
                raise ValueError(f"{ctx}.rationale must be a string")
            _require_v3_redacted(rat, f"{ctx}.rationale")
            entry["rationale"] = rat
        norm_spans.append(entry)
    return {
        "schema": SOURCE_DELTA_GOLD_SCHEMA,
        "record_id": record_id,
        "spans": norm_spans,
    }


def load_source_delta_gold(
    path: str | Path,
    *,
    expected_record_id: str | None = None,
) -> dict[str, Any]:
    """Load and fail-closed validate a UTF-8 (no-BOM, no-duplicate-keys) `source_delta_gold.v1.json`."""
    return validate_source_delta_gold(_read_strict_utf8_json(path), expected_record_id=expected_record_id)


def _resolve_span_set(items: Iterable[Any], all_spans: set[tuple[str, str]]) -> set[tuple[str, str]]:
    """Map doc-level IDs or `(doc_id, span_id)` span refs onto the gold span universe."""
    if isinstance(items, (str, bytes, Mapping)):
        raise ValueError("partition input set must be an iterable of doc_id strings or (doc_id, span_id) pairs")
    by_doc: dict[str, set[tuple[str, str]]] = {}
    for doc_id, span_id in all_spans:
        by_doc.setdefault(doc_id, set()).add((doc_id, span_id))
    resolved: set[tuple[str, str]] = set()
    for item in items:
        if isinstance(item, str):
            resolved.update(by_doc.get(item, ()))
        elif isinstance(item, tuple) and len(item) == 2 and all(isinstance(x, str) for x in item):
            if item in all_spans:
                resolved.add(item)
        elif isinstance(item, Mapping) and "doc_id" in item and "span_id" in item:
            pair = (str(item["doc_id"]), str(item["span_id"]))
            if pair in all_spans:
                resolved.add(pair)
        else:
            raise ValueError(f"unsupported span/doc reference in partition set: {item!r}")
    return resolved


def extract_D_from_record(record: Mapping[str, Any]) -> list[str | tuple[str, str]]:
    """Offline evaluator helper: extract frozen exact-trigger candidate set `D(f, Delta)`."""
    validated = validate_source_delta_record(record)
    out: list[str | tuple[str, str]] = []
    for trig in validated["exact_triggers"]:
        span_refs = trig.get("candidate_span_refs")
        if span_refs:
            for ref in span_refs:
                out.append((ref["doc_id"], ref["span_id"]))
        else:
            out.extend(trig["candidate_doc_ids"])
    return out


def extract_edited_from_record(record: Mapping[str, Any]) -> list[tuple[str, str]]:
    """Offline evaluator helper: extract frozen edited `(doc_id, span_id)` spans from `delta_ops`."""
    validated = validate_source_delta_record(record)
    return sorted({(op["doc_id"], op["span_id"]) for op in validated["delta_ops"]})


def evaluate_wave1c_partitions(
    gold: Mapping[str, Any],
    *,
    expected_record_id: str,
    D: Iterable[Any],
    R: Iterable[Any],
    P: Iterable[Any],
    edited_spans: Iterable[Any] | None = None,
    exclude_edited_source: bool = True,
) -> dict[str, Any]:
    """Standalone metadata-independent offline Wave-1C judge over frozen `D`, `R`, `P`, `edited_spans`.

    Computes policy-independent dynamic partitions purely from `must_refresh`, `collateral_protected`,
    and the frozen sets (NEVER consulting optional `structural_category` for scoring):
      - G1 = G & D & R                 (Exact + Observed)
      - G2 = (G & D) - R               (Exact + Unobserved)
      - G3 = (G - D) & P               (Approximate-Only / STIA recovery beyond exact triggers)
      - G4 = G - (D | P)               (Missed by Both)
    Plus exact downstream incremental recall `|(P \\ D) & G| / |G \\ D|` (`"N/A"` when `|G \\ D| == 0`)
    and `collateral_protected` false-invalidation rate (`|P & C_prot| / |C_prot|`, `"N/A"` if 0).
    """
    rec_id = _require_nonempty_str(expected_record_id, "expected_record_id")
    validated = validate_source_delta_gold(gold, expected_record_id=rec_id)
    spans = validated["spans"]
    all_spans = {(sp["doc_id"], sp["span_id"]) for sp in spans}
    if exclude_edited_source:
        if edited_spans is None:
            raise ValueError(
                "evaluate_wave1c_partitions requires frozen edited_spans derived from validated delta_ops "
                "when exclude_edited_source=True (optional structural_category is never used for scoring)"
            )
        edited_set = _resolve_span_set(edited_spans, all_spans)
    else:
        edited_set = set()

    g_set = {
        (sp["doc_id"], sp["span_id"])
        for sp in spans
        if sp["must_refresh"] and (not exclude_edited_source or (sp["doc_id"], sp["span_id"]) not in edited_set)
    }
    c_prot = {(sp["doc_id"], sp["span_id"]) for sp in spans if sp["collateral_protected"]}
    d_set = _resolve_span_set(D, all_spans)
    r_set = _resolve_span_set(R, all_spans)
    p_set = _resolve_span_set(P, all_spans)

    g1 = g_set & d_set & r_set
    g2 = (g_set & d_set) - r_set
    g3 = (g_set - d_set) & p_set
    g4 = g_set - (d_set | p_set)

    beyond_d_num = len((p_set - d_set) & g_set)
    beyond_d_den = len(g_set - d_set)
    delta_recall_beyond_d: float | str = (
        float(beyond_d_num) / float(beyond_d_den) if beyond_d_den > 0 else "N/A"
    )

    collateral_hits = p_set & c_prot
    collateral_num = len(collateral_hits)
    collateral_den = len(c_prot)
    collateral_rate: float | str = (
        float(collateral_num) / float(collateral_den) if collateral_den > 0 else "N/A"
    )

    return {
        "schema": SOURCE_DELTA_GOLD_SCHEMA,
        "record_id": validated["record_id"],
        "G": sorted(g_set),
        "G1": sorted(g1),
        "G2": sorted(g2),
        "G3": sorted(g3),
        "G4": sorted(g4),
        "counts": {
            "G": len(g_set),
            "G1": len(g1),
            "G2": len(g2),
            "G3": len(g3),
            "G4": len(g4),
        },
        "delta_recall_beyond_D": delta_recall_beyond_d,
        "delta_recall_numerator": beyond_d_num,
        "delta_recall_denominator": beyond_d_den,
        "collateral_protected": sorted(c_prot),
        "collateral_false_invalidations": sorted(collateral_hits),
        "collateral_false_invalidation_numerator": collateral_num,
        "collateral_false_invalidation_denominator": collateral_den,
        "collateral_false_invalidation_rate": collateral_rate,
    }
