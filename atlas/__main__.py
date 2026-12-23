"""CLI entrypoint for the Latent Atlas — usable directly by Antigravity, Claude Code, Codex, or any harness.

Commands:
  python -m atlas build    <corpus_dir> --out <atlas_dir> [--encoder hash|nomic|bge|qwen|harrier|auto] [--deep --kv-model <snap>]
      [--[no-]containers] [--exclude <pattern>...] [--no-gitignore] [--include-secrets]
  python -m atlas orient   <atlas_dir>  "<question>"      [--k 12] [--json] [--deep --kv-model <snap> | --sig-2hop]
      [--evidence-set [--fusion-mode tail_lift] [--hybrid-bm25 | --bm25-only] [--dedup-revisions] [--max-per-source N]]
  python -m atlas maintain <atlas_dir>  [--add <path>...] [--sync <dir>] [--withdraw <source_id>...] [--enrich] [--rotate]
      [--[no-]containers] [--exclude <pattern>...] [--no-gitignore] [--include-secrets]
  python -m atlas info     <atlas_dir>  [--deep]

Tier 1 (optional persistent KV checkpoints) lives in `--kv-dir` (default: the bank recorded in
`<atlas_dir>/tier1.json` at build time, else sibling `<atlas_dir>.kv`). `--kv-model` is a local
Qwen3 snapshot directory. `maintain` (and an in-place `build`) always reopens the attached bank
from its HEAD (no model weights) and revokes retired units before the new Tier-0 head is
published; with `--kv-model` it also encodes the new units. Tier-1 receipts appear in the JSON
output only when a Tier-1 flag is passed.

`.pdf` / `.docx` files are indexed as derived container sources (extracted text, pointers carry
`locator` + `utf8_start/utf8_end` + `derived_span_sha256`) when the container policy is on: a fresh
`build` defaults to on (off with Tier-1, which has no derived ingestion); an in-place `build` and
`maintain` inherit the index's persisted policy; `--containers` / `--no-containers` override it.

Scans skip generated directories, credential files and whatever the corpus's `.gitignore` files
exclude. The scan flags are not stored in the index: pass the same ones on every `maintain --sync`,
which retires any indexed source the current flags exclude.
"""
from __future__ import annotations

import argparse
import contextlib
from collections.abc import Iterable, Mapping
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import sys
from typing import Any

from .chunk import (
    _canonical_compare_str, _is_link_or_junction, _norm_compare_path, _within, compile_exclude_globs, container_kind,
    reject_protected_eval_path, scan_directory_sources, standalone_file_excluded, target_excluded, unique_sources,
)
from .embed import (
    Encoder,
    HashingEncoder,
    LocalTransformerEncoder,
    discover_default_bge_snapshot,
    discover_default_harrier_snapshot,
    discover_default_nomic_snapshot,
    discover_default_qwen_embedding_snapshot,
    make_bge_onnx_encoder,
    make_harrier_encoder,
    validate_bge_dim,
    validate_encoder_for_snapshot,
)
from .engine import Atlas, _normalize_orient_options, reject_derived_tier1, revoke_tier1, sync_tier1
from .extract import MAX_CONTAINER_BYTES, ExtractorUnavailableError
from .kv_reader import CHAT_SINK_PREFIX, KvBankStore, NativeKvReader, model_fingerprint
from .snapshot import (
    _ABSENT_MANIFEST_TOKEN, _INT8_FORMATS, DENSE_STORAGE_MODES, AtlasSnapshot, SnapshotConflict,
    _active_extractor_spec, _disk_key, _manifest_token_from_bytes, _read_manifest_bytes, _save_lock,
    is_withheld_path, source_unchanged,
)

# Versioned Qwen3-Embedding factory profile: any change to these constants requires a new version.
QWEN_PROFILE_VERSION = "v1"
QWEN_QUERY_PREFIX = "Instruct: Given a query, retrieve relevant passages that answer the query\nQuery: "
QWEN_DOC_PREFIX = ""
QWEN_MAX_LENGTH = 512
QWEN_MODEL_SLUG = "qwen3-embedding-0.6b"
QWEN_MAX_DIM = 1024  # native hidden size; Matryoshka truncation only
_QWEN_ID_RE = re.compile(
    re.escape(QWEN_MODEL_SLUG) + r":(v[0-9A-Za-z.]+):([A-Za-z0-9._-]+):d(\d+):last_token"
)


class _QwenProfileEncoder(LocalTransformerEncoder):
    """LocalTransformerEncoder under the versioned Qwen profile; model_id pins profile/revision/dim/pooling."""

    @property
    def model_id(self) -> str:
        return f"{QWEN_MODEL_SLUG}:{QWEN_PROFILE_VERSION}:{self._path.name}:d{self.dim}:last_token"


def _validate_qwen_dim(dim: int) -> int:
    if isinstance(dim, bool) or not isinstance(dim, int) or not 1 <= dim <= QWEN_MAX_DIM:
        raise SystemExit(f"Qwen embedding dim must be an integer in [1, {QWEN_MAX_DIM}], got {dim!r}.")
    return dim


def _qwen_snapshot(revision: str | None = None) -> Path:
    """Default cached Qwen snapshot, or the exact cached `revision` beside it. Never loads weights."""
    default = discover_default_qwen_embedding_snapshot()
    if default is None:
        raise SystemExit("Local Qwen3-Embedding-0.6B snapshot not found in HF cache.")
    if revision is None:
        return default
    snap = default.parent / revision
    if revision in (".", "..") or not snap.is_dir():
        raise SystemExit(
            f"Qwen snapshot revision {revision!r} required by the atlas manifest is not in the local HF cache "
            "(fail-closed; refusing to substitute another revision)."
        )
    return snap


def _make_qwen_encoder(snap: Path, dim: int, device: str | None) -> Encoder:
    return _QwenProfileEncoder(
        snap,
        dim=_validate_qwen_dim(dim),
        device=device or "cpu",
        max_length=QWEN_MAX_LENGTH,
        doc_prefix=QWEN_DOC_PREFIX,
        query_prefix=QWEN_QUERY_PREFIX,
        trust_remote_code=False,
        matryoshka=True,
        pooling="last_token",
    )


def _qwen_from_manifest(enc_id: str, dim: int, device: str | None) -> Encoder:
    m = _QWEN_ID_RE.fullmatch(enc_id)
    if m is None:
        raise SystemExit(f"Manifest encoder_id {enc_id!r} is not a versioned Qwen profile id (fail-closed).")
    version, revision, id_dim = m.group(1), m.group(2), int(m.group(3))
    if version != QWEN_PROFILE_VERSION:
        raise SystemExit(f"Unknown Qwen profile version {version!r} in manifest (supported: {QWEN_PROFILE_VERSION!r}).")
    if m.group(3) != str(id_dim) or f"d{m.group(3)}" != f"d{dim}":
        raise SystemExit(f"Non-canonical or mismatched dim tag d{m.group(3)} for manifest dim={dim} (fail-closed).")
    return _make_qwen_encoder(_qwen_snapshot(revision), dim, device)


def verify_snapshot_encoder(snap: Any, encoder: Encoder) -> None:
    """Fail closed unless the loaded snapshot is servable by this encoder (the centralized
    read-side rule) and every persisted dense column has the encoder's width."""
    validate_encoder_for_snapshot(snap.encoder_id, snap.dim, encoder)
    for name in ("_X", "_Zb", "_unit_vecs"):
        arr = getattr(snap, name, None)
        shape = getattr(arr, "shape", None)
        if shape is not None and len(shape) == 2 and int(shape[1]) != int(encoder.dim):
            raise ValueError(f"Persisted {name} width {shape[1]} != encoder dim {encoder.dim}")


def _auto_encoder_name() -> str:
    if discover_default_bge_snapshot() is not None:
        return "bge"
    if discover_default_nomic_snapshot() is not None:
        return "nomic"
    return "hash"


def _make_encoder(name: str, dim: int = 256, *, device: str | None = None) -> Encoder:
    dev = {} if device is None else {"device": device}
    if name == "qwen":
        return _make_qwen_encoder(_qwen_snapshot(), dim, device)
    if name == "harrier":
        snap = discover_default_harrier_snapshot()
        if snap is None:
            raise SystemExit("Local microsoft/harrier-oss-v1-0.6b snapshot not found in HF cache.")
        try:
            # Pin CPU when device is omitted so CLI never auto-launches unguarded CUDA at batch_size=32.
            return make_harrier_encoder(snap, dim=dim, device="cpu" if device is None else device)
        except ValueError as exc:
            raise SystemExit(f"Harrier encoder: {exc} (pass --dim 1024)") from exc
    if name == "hash":
        return HashingEncoder(dim=dim)
    if name == "nomic":
        snap = discover_default_nomic_snapshot()
        if snap is None:
            raise SystemExit("Local nomic-embed-text-v1.5 snapshot not found in HF cache.")
        return LocalTransformerEncoder(snap, dim=dim, matryoshka=True, **dev)
    if name == "bge":
        try:
            dim = validate_bge_dim(dim)
        except ValueError as exc:
            raise SystemExit(f"bge encoder: {exc}") from exc
        snap = discover_default_bge_snapshot()
        if snap is None:
            raise SystemExit("Local bge-small-en-v1.5 snapshot not found in HF cache.")
        return LocalTransformerEncoder(
            snap,
            dim=dim,
            doc_prefix="",
            query_prefix="Represent this sentence for searching relevant passages: ",
            trust_remote_code=False,
            matryoshka=False,
            **dev,
        )
    raise SystemExit(f"Unknown encoder '{name}' (use: hash, nomic, bge, qwen, harrier)")


def _checked(enc: Encoder, enc_id: str, dim: int) -> Encoder:
    try:  # read-side rule; maintain() re-validates write-side before any encode
        validate_encoder_for_snapshot(enc_id, dim, enc)
    except ValueError as exc:
        raise SystemExit(f"Encoder mismatch: manifest requires {enc_id!r} (dim={dim}): {exc}") from exc
    return enc


def _onnx_encoder(onnx_model: Path, dim: int, enc_id: str | None) -> Encoder:
    """BGE ONNX CPU encoder. New index (`enc_id is None`): its artifact-bound `onnx:` id. Existing
    index: only the exact artifact-bound id it was built with; any other id (`hf:` PyTorch, another
    ONNX export) fails closed: never served through an unverified alias."""
    if enc_id is not None and not enc_id.startswith("onnx:"):
        raise SystemExit(
            f"--onnx-model cannot serve manifest encoder_id {enc_id!r} (fail-closed): rebuild the index "
            "with --onnx-model, or query it with the encoder that built it."
        )
    try:
        enc: Encoder = make_bge_onnx_encoder(onnx_model, dim=dim)
    except ValueError as exc:
        if "BGE dim" not in str(exc):
            raise
        raise SystemExit(f"--onnx-model: {exc}") from exc
    return enc if enc_id is None else _checked(enc, enc_id, dim)


def default_build_dim(encoder_name: str) -> int:
    """`--dim` default for a NEW index, resolved after the encoder is chosen: BGE (PyTorch or ONNX)
    builds at its native 384; every other encoder keeps the historical 256."""
    return 384 if encoder_name in ("bge", "onnx") else 256


def manifest_dense_storage(meta: Mapping[str, Any] | None) -> str:
    """Dense storage a parsed manifest pins ("int8" for the INT8 formats, raw or derived; else "fp32")."""
    return "int8" if isinstance(meta, Mapping) and meta.get("format") in _INT8_FORMATS else "fp32"


def _infer_encoder_from_manifest(
    atlas_dir: Path, override: str | None, *, device: str | None = None, meta: Mapping[str, Any] | None = None,
    onnx_model: Path | None = None,
) -> Encoder:
    """Restore the manifest's encoder; `meta` (already parsed, e.g. a generation-pinned manifest)
    replaces the read of `atlas_dir/manifest.json`, so both `auto` and explicit overrides resolve
    dimension, seed and revision from exactly that generation. An ONNX-built manifest requires
    `onnx_model` (never silently falls back to a torch encoder)."""
    if meta is None:
        meta = json.loads((atlas_dir / "manifest.json").read_text(encoding="utf-8"))
    dim = meta["dim"]
    if isinstance(dim, bool) or not isinstance(dim, int):
        raise SystemExit(f"Manifest dim must be an integer, got {dim!r} (fail-closed).")
    enc_id = str(meta.get("encoder_id", ""))
    if override == "auto":
        override = None
    if onnx_model is not None:
        if override not in (None, "bge"):
            raise SystemExit(f"--onnx-model serves BGE only; cannot combine with --encoder {override}.")
        return _onnx_encoder(onnx_model, dim, enc_id)
    if enc_id.startswith("onnx:"):
        raise SystemExit(f"Manifest encoder_id {enc_id!r} is an ONNX encoder: pass --onnx-model (fail-closed).")
    if override == "harrier" or (override is None and "harrier" in enc_id.lower()):
        m_rev = re.search(r"@([0-9a-f]{7,40}):", enc_id)
        rev = m_rev.group(1) if m_rev else None
        snap = discover_default_harrier_snapshot(revision_prefix=rev)
        if snap is None and rev is not None:
            snap = discover_default_harrier_snapshot()
        if snap is None:
            raise SystemExit("Local microsoft/harrier-oss-v1-0.6b snapshot not found in HF cache.")
        try:
            enc = make_harrier_encoder(snap, dim=dim, device="cpu" if device is None else device)
        except ValueError as exc:
            raise SystemExit(f"Harrier encoder: {exc} (pass --dim 1024)") from exc
        return _checked(enc, enc_id, dim)
    if override == "qwen" or (override is None and "qwen" in enc_id.lower()):
        return _qwen_from_manifest(enc_id, dim, device)
    if override == "hash":  # restore the manifest's seed (never the default) and check id + dim
        m_hash = re.fullmatch(r"hash-v1:d=(\d+):s=(-?\d+)", enc_id)
        if m_hash:
            return _checked(HashingEncoder(dim=int(m_hash.group(1)), seed=int(m_hash.group(2))), enc_id, dim)
        return _checked(HashingEncoder(dim=dim), enc_id, dim)
    if override:
        return _checked(_make_encoder(override, dim=dim, device=device), enc_id, dim)
    m_hash = re.fullmatch(r"hash-v1:d=(\d+):s=(-?\d+)", enc_id)
    if m_hash:
        return HashingEncoder(dim=int(m_hash.group(1)), seed=int(m_hash.group(2)))
    if enc_id == "hash-v1":
        return HashingEncoder(dim=dim)
    if "nomic" in enc_id.lower():
        return _checked(_make_encoder("nomic", dim=dim, device=device), enc_id, dim)
    if "bge" in enc_id.lower():
        return _checked(_make_encoder("bge", dim=dim, device=device), enc_id, dim)
    raise SystemExit(
        f"Cannot restore encoder for manifest encoder_id={enc_id!r} (fail-closed; refusing silent HashingEncoder fallback)."
    )


_PIN_ATTEMPTS = 3  # maintain: scan + load generation-pin attempts before failing closed
_SHA256_HEX_RE = re.compile(r"[0-9a-f]{64}")


def _manifest_bytes_token(atlas_dir: Path) -> str | None:
    """Bare sha256 hex of the exact manifest bytes (same form as `_loaded_manifest_sha256`)."""
    raw = _read_manifest_bytes(Path(atlas_dir) / "manifest.json")
    return None if raw is None else hashlib.sha256(raw).hexdigest()


def _census_skip_sha256(meta: Mapping[str, Any], include_containers: bool = False) -> dict[str, str]:
    """source_id -> full-file sha256 for census entries (active-only) that record a 64-hex
    `content_sha256` and a non-empty `byte_len`; legacy manifests yield {} (no skipping).

    Only entries whose variant this sync would stage IDENTICALLY may skip: a raw entry stays raw
    (never a `.pdf` / `.docx` under `include_containers`), and a derived entry needs the policy on
    and the ACTIVE extractor spec it was extracted under (spec drift, an unavailable extractor or an
    `extractor_unavailable` record re-reads the file, so drift reaches the full identity check)."""
    census = meta.get("source_census")
    if not isinstance(census, Mapping):
        return {}
    specs: dict[str, str | None] = {}

    def active_spec(container: str) -> str | None:
        if container not in specs:
            try:
                specs[container] = _active_extractor_spec(container)
            except ExtractorUnavailableError:
                specs[container] = None
        return specs[container]

    out: dict[str, str] = {}
    for sid, entry in census.items():
        if not isinstance(entry, Mapping):
            continue
        container = container_kind(str(sid)) if include_containers else None
        if entry.get("kind") == "derived":
            if (container is None or entry.get("container") != container
                    or entry.get("container_status") == "extractor_unavailable"
                    or entry.get("extractor_spec_sha256") != active_spec(container)):
                continue
        elif container is not None:
            continue
        sha, n = entry.get("content_sha256"), entry.get("byte_len", -1)
        if (isinstance(sha, str) and _SHA256_HEX_RE.fullmatch(sha)
                and isinstance(n, int) and not isinstance(n, bool) and n > 0):
            out[str(sid)] = sha
    return out


# ---------------------------------------------------------------------- scan flags


def add_scan_flags(p: argparse.ArgumentParser) -> None:
    """The corpus-scan exclusion flags shared by every command that reads a corpus."""
    p.add_argument("--exclude", metavar="PATTERN", action="append", default=[],
                   help="skip matching files/directories (repeatable; '/'-separated, exact case; no '/': any "
                        "depth, with '/': relative to the corpus root; '**' spans directories; trailing '/': "
                        "directories only). Not stored in the index: pass it on every run")
    p.add_argument("--gitignore", action=argparse.BooleanOptionalAction, default=True,
                   help="apply the .gitignore files at and below the corpus root (default: on)")
    p.add_argument("--include-secrets", action="store_true", default=False,
                   help="also index credential files (.env, *.pem, *.key, SSH keys, ...), skipped by default")


def scan_options(args: argparse.Namespace) -> dict[str, Any]:
    """Validated `scan_directory_sources` keywords of the scan flags; SystemExit on a bad pattern,
    before anything is scanned or written."""
    globs = tuple(getattr(args, "exclude", None) or ())
    try:
        compile_exclude_globs(globs)
    except ValueError as exc:
        raise SystemExit(f"--exclude: {exc} (fail-closed)") from exc
    if os.name == "nt" and (bad := [g for g in globs if "\\" in g]):
        # A backslash is a literal character, which no Windows file name holds: the pattern would
        # silently exclude nothing.
        raise SystemExit(f"--exclude: use '/' as the separator in {bad[0]!r} (fail-closed)")
    return {"exclude_globs": globs, "respect_gitignore": bool(getattr(args, "gitignore", True)),
            "ignore_secrets": not getattr(args, "include_secrets", False)}


# ---------------------------------------------------------------------- container policy + coverage


def resolve_container_policy(
    explicit: bool | None, meta: Mapping[str, Any] | None, *, fresh_default: bool,
) -> tuple[bool, str]:
    """`(include_containers, origin)` for both CLI surfaces: an explicit `--[no-]containers` wins
    (`"explicit"`); an existing index inherits its persisted policy, legacy manifests without one
    meaning text-only (`"inherited"`); a fresh index takes `fresh_default` (`"default"`: on, except
    with Tier-1 / `--salient`, which have no derived ingestion). Never flips a persisted policy."""
    if explicit is not None:
        return bool(explicit), "explicit"
    if meta is not None:
        return bool(meta.get("include_containers", False)), "inherited"
    return bool(fresh_default), "default"


_EXCLUDED_RECORDS = "_excluded_records"  # accumulator-only dedup map (absolute paths): never serialized


def merge_scan_stats(
    into: dict[str, Any], part: Mapping[str, Any], excluded_records: Mapping[str, tuple[str, str]] | None = None,
) -> None:
    """Merge one scan's diagnostics (`scan_directory_sources(scan_stats=...)` plus that scan's
    `DirectoryScan.excluded_records`) into the accumulator `into`.

    Record mode (`excluded_records is not None`, or `into` / `part` already carries the
    `_excluded_records` map): `oversized`, `binary` and `excluded_by_ext` are rebuilt from the union
    of per-path records keyed by canonical path, so overlapping scans (`--sync DIR --add DIR`,
    nested `--add`) count each excluded file once. Counters are never summed in this mode: once
    records are active, record-derived counts replace any counter-only totals in `into` (those
    cannot be told apart from a scan's own counters, so keeping them would double count).

    Legacy counter-only mode (no records anywhere): the part's counters are added to `into`."""
    if excluded_records is not None or _EXCLUDED_RECORDS in into or _EXCLUDED_RECORDS in part:
        records = dict(into.get(_EXCLUDED_RECORDS) or {})
        for key, rec in (*(part.get(_EXCLUDED_RECORDS) or {}).items(), *(excluded_records or {}).items()):
            records.setdefault(key, rec)
        counts = {"oversized": 0, "binary": 0}
        by_ext: dict[str, int] = {}
        for kind, ext in records.values():
            counts[kind] += 1
            by_ext[ext] = by_ext.get(ext, 0) + 1
        if records:
            into[_EXCLUDED_RECORDS] = dict(sorted(records.items()))
        else:
            into.pop(_EXCLUDED_RECORDS, None)
    else:
        counts = {k: int(into.get(k) or 0) + int(part.get(k) or 0) for k in ("oversized", "binary")}
        by_ext = {ext: int(n or 0) for ext, n in (into.get("excluded_by_ext") or {}).items()}
        for ext, n in (part.get("excluded_by_ext") or {}).items():
            by_ext[ext] = by_ext.get(ext, 0) + int(n or 0)
    into.update(counts, excluded_by_ext=dict(sorted(by_ext.items())))
    # Keyed by canonical path: overlapping scans (`--sync DIR --add DIR`) count each file once. A
    # nested scan (`--sync corpus --add corpus/<secret dir>`) sees one file under two source_ids;
    # a withheld spelling always wins, independent of merge order, so it is never counted.
    containers = dict(into.get("excluded_containers") or {})
    for key, sid in (part.get("excluded_containers") or {}).items():
        prev = containers.get(key)
        if prev is None or not is_withheld_path(prev):
            containers[key] = sid
    if containers:
        into["excluded_containers"] = dict(sorted(containers.items()))


def coverage_summary(
    snap: Any, scan_stats: Mapping[str, Any] | None, *, include_containers: bool, policy_origin: str,
    allow_containers_hint: bool = True,
) -> dict[str, Any]:
    """Diagnostic coverage report over the published snapshot (never changes what is indexed):
    `top_contributors` (the 3 sources holding the most active units) and `coverage_warnings` when
    the container policy skipped `.pdf` / `.docx` files the scan saw, or when at most 2 of >= 5
    indexed sources hold over half of the active units. Withheld (credential-shaped) paths count
    toward the unit total only: they are never named. `allow_containers_hint=False` (Tier-1 /
    `--salient` / pre-v3 index) never recommends an incompatible `--containers`."""
    counts = {sid: len(uids) for sid, uids in snap.source_to_units.items() if uids}
    total = sum(counts.values())
    public = [(sid, n) for sid, n in counts.items() if not is_withheld_path(sid)]
    top = sorted(public, key=lambda kv: (-kv[1], kv[0]))[:3]
    top_contributors = [
        {"source_id": sid, "units": n, "share_pct": round(100.0 * n / total, 1)} for sid, n in top
    ]
    warnings: list[str] = []
    if not include_containers:
        # Not extracted = excluded by the scan (binary / oversized, deduped by canonical path) + indexed
        # as raw bytes (a PDF whose bytes happen to classify as UTF-8 text); "indexed" counts derived
        # census entries only. Withheld paths are never counted.
        found = {"pdf": 0, "docx": 0}
        for sid in ((scan_stats or {}).get("excluded_containers") or {}).values():
            if (kind := container_kind(sid)) in found and not is_withheld_path(sid):
                found[kind] += 1
        n_derived = 0
        for sid in snap.active_source_ids():
            if is_withheld_path(sid):
                continue
            if (snap.source_census.get(sid) or {}).get("kind") == "derived":
                n_derived += 1
            elif (kind := container_kind(sid)) in found:
                found[kind] += 1
        if found["pdf"] or found["docx"]:
            why = {"explicit": "--no-containers", "inherited": "inherited policy"}.get(policy_origin, "default policy")
            fix = ("Re-run with --containers to include them." if allow_containers_hint else
                   "Container indexing is unavailable in the current mode (Tier-1 / --salient / pre-v3 index).")
            warnings.append(
                f"Container indexing disabled by {why}: {found['pdf']} .pdf and {found['docx']} .docx files "
                f"found but not extracted ({n_derived} container sources indexed). {fix}"
            )
    dominant = top_contributors[:2]
    share = sum(c["units"] for c in dominant)
    if len(counts) >= 5 and 2 * share > total:
        shown = ", ".join(f"{c['source_id']} ({c['units']} units, {c['share_pct']}%)" for c in dominant)
        warnings.append(f"Top index contributors: {shown} hold {100.0 * share / total:.1f}% of {total} active units.")
    return {"coverage_warnings": warnings, "top_contributors": top_contributors}


def emit_coverage_warnings(report: Mapping[str, Any]) -> None:
    """Conspicuous stderr copy of `coverage_warnings` (stdout stays pure JSON)."""
    for w in report.get("coverage_warnings") or ():
        print(f"atlas: WARNING: {w}", file=sys.stderr)


# ---------------------------------------------------------------------- Tier 1 helpers


TIER1_LINK = "tier1.json"  # in the atlas dir: the Tier-1 bank this atlas is attached to


def _default_kv_dir(atlas_dir: Path) -> Path:
    atlas_dir = Path(atlas_dir)
    return atlas_dir.parent / f"{atlas_dir.name}.kv"


def _linked_kv_dir(atlas_dir: Path) -> Path | None:
    try:
        body = json.loads((Path(atlas_dir) / TIER1_LINK).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        raise SystemExit(f"Unreadable {TIER1_LINK} in {atlas_dir}: {exc} (fail-closed).")
    if not isinstance(body, dict) or not isinstance(body.get("kv_dir"), str):
        raise SystemExit(f"Malformed {TIER1_LINK} in {atlas_dir} (fail-closed).")
    return Path(body["kv_dir"])


def _resolve_kv_dir(atlas_dir: Path, explicit: Path | None) -> Path:
    """Explicit --kv-dir, else the bank recorded at build time, else `<atlas_dir>.kv`.

    An explicit dir that differs from the recorded attachment is refused: retirements must
    reach the bank that actually holds this atlas's units.
    """
    linked = _linked_kv_dir(atlas_dir)
    if explicit is not None:
        if linked is not None and (
            _canonical_compare_str(linked.resolve()) != _canonical_compare_str(explicit.resolve())
        ):
            raise SystemExit(
                f"{atlas_dir} is attached to Tier-1 bank {linked}; refusing --kv-dir {explicit}."
            )
        return explicit
    return linked if linked is not None else _default_kv_dir(atlas_dir)


def _write_kv_link_locked(atlas_dir: Path, kv_pinned: Path) -> None:
    """Atomically (tmp -> replace) record `kv_pinned` as the attached bank. The caller already
    holds `_save_lock(atlas_dir)`: every link write is serialized with Tier-0 commits."""
    path = Path(atlas_dir) / TIER1_LINK
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({"kv_dir": str(kv_pinned)}), encoding="utf-8")
    tmp.replace(path)


def _link_kv_dir(atlas_dir: Path, kv_dir: Path) -> None:
    with _save_lock(atlas_dir):
        _write_kv_link_locked(atlas_dir, Path(kv_dir).resolve())


def _sid_key(path: str) -> str:
    """Exact-case POSIX-component key of a scanner path. A backslash is a separator only on Windows
    (a legal filename character on POSIX); case is never folded, so distinct files in a
    case-sensitive directory never alias."""
    return path.replace("\\", "/") if os.name == "nt" else path


def _shield_key(path: str) -> str:
    """Error-shield key: also case-folded on Windows. Folding here can only shield MORE active
    sources from retirement (never retire one), so case-insensitive volumes stay protected."""
    return os.path.normcase(_sid_key(path)).replace("\\", "/") if os.name == "nt" else path


def _under_prefix(key: str, prefixes: list[str]) -> bool:
    return any(key == pre or key.startswith(pre + "/") for pre in prefixes)


def _error_protected(active: set[str], error_paths: list[str]) -> set[str]:
    """Active sources a scan error may hide: the error path itself or anything under it (an
    error at the root, or one reported outside it, protects every active source). Deliberately
    asymmetric with `_protected_ids`: shielding over-matches (Windows case folding), while the
    retire-first match is exact; POSIX never treats a backslash as a separator in either."""
    errs = [_shield_key(e).rstrip("/") for e in error_paths]
    if any(
        e in ("", ".") or e.startswith("/") or e.startswith("..") or (os.name == "nt" and ":" in e)
        for e in errs
    ):
        return set(active)
    return {sid for sid in active if _under_prefix(_shield_key(sid), errs)}


def _within_any(path: Path, roots: tuple[Path, ...]) -> bool:
    return any(_within(path, r) for r in roots)


def _unique_paths(paths: Iterable[Path]) -> tuple[Path, ...]:
    """`paths` without repeats, first occurrence kept. Keyed by exact-case spelling: Windows `Path`
    equality folds case, which would drop one of two directories differing only in case."""
    unique: dict[str, Path] = {}
    for p in paths:
        unique.setdefault(_canonical_compare_str(p), p)
    return tuple(unique.values())


def _is_link(p: Path) -> bool:
    return _is_link_or_junction(p)


def _validated_target(p: Path, protected: tuple[Path, ...], what: str) -> Path:
    """A --sync/--add target: never a symlink/junction, resolved outside the Atlas and KV dirs."""
    if _is_link(p):
        raise SystemExit(f"maintain {what}: refusing symlink/junction {p}")
    rp = p.resolve()
    if _within_any(rp, protected):
        raise SystemExit(f"maintain {what}: {rp} is inside the Atlas or Tier-1 KV directory")
    try:
        reject_protected_eval_path(rp, what)
    except ValueError as exc:
        raise SystemExit(f"maintain {exc}") from exc
    return rp


def _read_direct_add(rp: Path, protected: tuple[Path, ...], *, container: bool = False) -> bytes:
    """Handle-bound direct-file --add: open `rp` ONCE and read from that handle only after its
    kernel canonical path is outside every protected dir, exactly equal (case-preserving) to the
    validated `rp`, and the same file (st_dev, st_ino) that was validated. A `container` read is
    bounded by the pinned `MAX_CONTAINER_BYTES` (an oversized container is refused, never truncated)."""
    from .chunk import _open_handle_bound

    try:
        rp_st = os.lstat(rp)
        stream, fh_st, actual = _open_handle_bound(rp)
    except OSError as exc:
        raise SystemExit(f"maintain --add: cannot verify {rp}: {exc}") from exc
    with stream:
        if (
            _within_any(actual, protected) or _canonical_compare_str(actual) != _canonical_compare_str(rp)
            or (fh_st.st_dev, fh_st.st_ino) != (rp_st.st_dev, rp_st.st_ino)
        ):
            raise SystemExit(f"maintain --add: {rp} changed between validation and open; refusing to read it")
        if not container:
            return stream.read()
        raw = stream.read(MAX_CONTAINER_BYTES + 1)
        if len(raw) > MAX_CONTAINER_BYTES:
            raise SystemExit(f"maintain --add: container {rp} exceeds {MAX_CONTAINER_BYTES} bytes")
        return raw


class _RepeatedAddSource(SystemExit, ValueError):
    """Two --add targets map to one source_id: a clean command-line exit that is still a ValueError."""


def _rooted_add_target(p: Path, base: Path | None, protected: tuple[Path, ...]) -> tuple[Path, str, bool]:
    """(resolved path, source id, is_dir) of one --add target, classified once and before anything is read.

    With an explicit `base` the target must be at or inside it (exact case; an extended-length spelling
    on either side is equivalent), since an outside target has no root-relative id. A target that is
    missing, unreadable, or neither a directory nor a regular file is refused, never skipped."""
    rp = _validated_target(p, protected, "--add")
    if base is None:
        sid = rp.name
    elif _within(rp, base):
        sid = _norm_compare_path(rp).relative_to(_norm_compare_path(base)).as_posix()
    else:
        raise SystemExit(f"maintain --add: {rp} is outside --root {base} (fail-closed)")
    try:
        mode = os.stat(rp).st_mode
    except (OSError, ValueError) as exc:
        raise SystemExit(f"maintain --add: cannot read {rp}: {exc} (fail-closed)") from exc
    if not (stat.S_ISDIR(mode) or stat.S_ISREG(mode)):
        raise SystemExit(f"maintain --add: {rp} is neither a directory nor a regular file (fail-closed)")
    return rp, sid, stat.S_ISDIR(mode)


def _classify_add_targets(
    paths: list[Path], base: Path | None, protected: tuple[Path, ...],
) -> list[tuple[Path, Path, str, bool]]:
    """(given path, resolved path, source id, is_dir) of every --add target, in order; reads no source."""
    return [(p, *_rooted_add_target(p, base, protected)) for p in paths]


def _read_add_targets(
    targets: list[tuple[Path, Path, str, bool]], base: Path | None, protected: tuple[Path, ...], excl: tuple[str, ...],
    *, include_containers: bool = False, scan_stats: dict[str, Any] | None = None,
    sync_root: Path | None = None, scan_opts: Mapping[str, Any] | None = None,
) -> tuple[list[tuple[str, bytes]], list[str]]:
    """Read every --add target classified by `_classify_add_targets` under this attempt's `base` and
    `protected`: (sources, empty ids).
    Two --add paths mapping to one source_id (even byte-identical or empty) are ambiguous.
    `include_containers` (the resolved policy) admits `.pdf` / `.docx` as container sources;
    `scan_stats` (optional) accumulates every directory target's scan diagnostics.

    With `base` (`--root`), source ids are relative to it, for files and for everything a directory scan
    returns, so `sub/a.md` never replaces an unrelated `a.md`. Targets are never reclassified here: the
    caller validates them all before its first read. A directory scan that reports any read error is
    refused whole: a partial addition is never published.

    `scan_opts` (`scan_options`) applies to every target. A target at or inside `sync_root` is judged
    as part of that corpus (its `.gitignore` files, directory defaults and root-relative patterns), so
    an --add never brings back what --sync excludes; any other directory is its own root, and any
    other file is judged on its source id alone. A directory containing `sync_root` is scanned without
    it: that corpus is read once, by --sync, under its own root-relative rules. An excluded target is
    skipped unopened, with a note on stderr."""
    opts = dict(scan_opts or {})
    added: list[tuple[str, bytes]] = []
    added_empty: list[str] = []
    for p, rp, sid, is_dir in targets:
        policy_root = sync_root if sync_root is not None and _within(rp, sync_root) else None
        try:
            if policy_root is not None:
                skipped = target_excluded(rp, policy_root, is_dir=is_dir, exclude_paths=excl, **opts)
            else:
                skipped = not is_dir and standalone_file_excluded(
                    sid, exclude_globs=opts.get("exclude_globs", ()), ignore_secrets=opts.get("ignore_secrets", True))
        except (OSError, ValueError) as exc:
            raise SystemExit(f"maintain --add: {exc}") from exc
        if skipped:
            print(f"atlas: NOTE: --add {p} skipped: excluded by the scan policy (.gitignore, --exclude, "
                  "generated-directory or credential-file defaults)", file=sys.stderr)
            continue
        if is_dir:
            dstats: dict[str, Any] = {}
            contains_sync = policy_root is None and sync_root is not None and _within(sync_root, rp)
            try:
                dscan = scan_directory_sources(
                    str(rp), exclude_paths=(*excl, str(sync_root)) if contains_sync else excl, expected_root=rp,
                    include_containers=include_containers, scan_stats=dstats, policy_root=policy_root, **opts,
                )
            except (OSError, ValueError) as exc:
                raise SystemExit(f"maintain --add: {exc}") from exc
            prefix = f"{sid}/" if base is not None and sid != "." else ""  # the scan's ids are relative to `rp`
            if dscan.errors:
                details = "; ".join(f"{prefix}{esid}: {msg}" for esid, msg in dscan.errors)
                raise SystemExit(f"maintain --add: directory scan failed: {details} (fail-closed)")
            if prefix and dstats.get("excluded_containers"):
                dstats["excluded_containers"] = {
                    key: prefix + csid for key, csid in dstats["excluded_containers"].items()}
            if scan_stats is not None:
                merge_scan_stats(scan_stats, dstats, dscan.excluded_records)
            added.extend((prefix + ssid, raw) for ssid, raw in dscan.sources)
            added_empty.extend(prefix + ssid for ssid in dscan.empty)
        else:
            # `container` is passed only when set, so text reads keep the 2-argument form.
            is_container = include_containers and container_kind(sid) is not None
            raw = _read_direct_add(rp, protected, container=True) if is_container else _read_direct_add(rp, protected)
            if len(raw) == 0:
                added_empty.append(sid)
            else:
                added.append((sid, raw))
    seen: set[str] = set()
    repeated = sorted({sid for sid in [s for s, _ in added] + added_empty if sid in seen or seen.add(sid)})
    if repeated:
        raise _RepeatedAddSource(f"maintain --add: repeated source_id(s) {repeated[:3]}")
    return added, added_empty


_EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()


def _effective_changes(
    snap: AtlasSnapshot, adds: list[tuple[str, bytes]], withdraws: list[str], empties: list[str],
    *, include_containers: bool | None = None,
) -> bool:
    """Lower bound of `AtlasSnapshot._maintain_in_place` changing (epoch_id, data_version) for these
    inputs (enrich/rotate excluded). Errs toward "no change": a false no-op only costs one extra
    late head check, while a missed no-op would skip it and silently ignore a newer head.
    A container-policy change (`include_containers` != the persisted one) is a change on its own, as
    is a container add whose variant / extractor spec differs from its census record."""
    census, s2u = snap.source_census, snap.source_to_units
    policy = snap.include_containers if include_containers is None else include_containers
    if policy != snap.include_containers:
        return True
    active = snap.active_source_ids()
    if any(sid in active for sid in withdraws):  # census entry or live units -> removed/retired
        return True
    for sid, data in [*adds, *((sid, b"") for sid in empties)]:
        prev = census.get(sid)
        sha = hashlib.sha256(data).hexdigest()
        if s2u.get(sid) or prev is None or prev.get("content_sha256") != sha:
            return True  # live units retire, a fresh census entry, or a new revision
        if data and not source_unchanged(snap, sid, sha, include_containers=policy) and (
                prev.get("kind") == "derived" or (policy and container_kind(sid) is not None)):
            return True  # a container's variant / active extractor spec drifted
        if not data and (prev.get("byte_len") != 0 or prev.get("indexed_unit_count") != 0):
            return True
    return False


class _Tier1AttachmentChanged(RuntimeError):
    """The Tier-1 bank this maintain resolved is no longer the attached one (fail closed)."""


def _tier1_attachment_changed(atlas_dir: Path, explicit: Path | None, kv_pinned: Path, attached: bool) -> bool:
    """True when the bank pinned for this attempt is stale: the attachment now resolves to a
    different directory (a relink, or a retargeted default `.kv` junction; exact case, never
    folded), the link became unreadable/refused, or a bank appeared while none was attached.
    `kv_pinned` is the canonical path resolved ONCE per attempt and is never re-resolved."""
    try:
        now = _resolve_kv_dir(atlas_dir, explicit)
    except SystemExit:
        return True
    return (_canonical_compare_str(now.resolve()) != _canonical_compare_str(kv_pinned)
            or (not attached and (kv_pinned / "HEAD").exists()))


class _Tier1BankUnavailable(_Tier1AttachmentChanged):
    """A Tier-1 bank this command must keep in step is missing or corrupt (fail closed)."""


def _path_present(path: Path) -> bool:
    """Whether anything (even a dangling link) is at `path`; an unverifiable path raises."""
    try:
        os.lstat(path)
    except (FileNotFoundError, NotADirectoryError):
        return False
    except OSError as exc:
        raise _Tier1BankUnavailable(f"cannot verify Tier-1 KV bank path {path}: {exc} (fail-closed)") from exc
    return True


def _tier1_bank_expected(atlas_dir: Path, *candidates: Path) -> bool:
    """A usable bank must exist: one is linked (even if its directory is gone), or something is
    already at a candidate path. Only an unlinked, absent path means "no Tier-1"."""
    return _linked_kv_dir(atlas_dir) is not None or any(_path_present(Path(c)) for c in candidates)


def _bypassed_default_bank(atlas_dir: Path, explicit: Path | None, kv_pinned: Path) -> Path | None:
    """The default bank directory an explicit --kv-dir would silently leave behind: something exists
    there, no link names the attached bank, and it is not the selected directory itself."""
    if explicit is None or _linked_kv_dir(atlas_dir) is not None:
        return None
    default = _default_kv_dir(atlas_dir)
    if not _path_present(default) or _canonical_compare_str(default.resolve()) == _canonical_compare_str(kv_pinned):
        return None
    return default


def _open_verified_bank(kv_dir: Path) -> KvBankStore:
    try:
        return KvBankStore.open_existing(kv_dir)
    except Exception as exc:
        raise _Tier1BankUnavailable(f"Tier-1 KV bank at {kv_dir} is unavailable: {exc} (fail-closed)") from exc


def _bank_identity(store: KvBankStore) -> tuple[str, str, str, str]:
    """Which bank instance `store` has open: canonical path, model fingerprint, and the SHA-256 of
    the exact on-disk bytes of HEAD and of the generation manifest it names. The fingerprint alone
    names the model, so a different bank built for the same model shares it. Raises when the files
    are unreadable or no longer the generation `store` opened."""
    opened = store.head().manifest.manifest_sha256
    try:
        head = store.head_path.read_bytes()
        named = json.loads(head)["manifest"]
        manifest = (store.manifests_dir / f"{opened}.json").read_bytes()
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise _Tier1BankUnavailable(f"Tier-1 KV bank at {store.root} is unavailable: {exc} (fail-closed)") from exc
    if named != opened:
        raise _Tier1AttachmentChanged("Tier-1 bank attachment changed concurrently; retry")
    return (_canonical_compare_str(store.root.resolve()), store.fingerprint,
            hashlib.sha256(head).hexdigest(), hashlib.sha256(manifest).hexdigest())


def open_expected_bank(atlas_dir: Path, explicit: Path | None, kv_pinned: Path, *, create: bool) -> KvBankStore | None:
    """Attachment state before a scan: the opened bank when one is expected, or None when there is
    none (`create`, i.e. --kv-model, may then make it under the writer lock). An expected bank with a
    missing or corrupt HEAD is refused, never recreated or treated as "no Tier-1"; so is an explicit
    path that does not exist without `create`, and any explicit path while an unlinked default bank
    exists elsewhere (one command revokes in one bank, so the default would keep retired units)."""
    try:
        if (default := _bypassed_default_bank(atlas_dir, explicit, kv_pinned)) is not None:
            _open_verified_bank(default)
            raise SystemExit(f"{atlas_dir} has an unlinked default Tier-1 bank at {default}; refusing --kv-dir "
                             f"{explicit}: its retired units would not be revoked there (omit --kv-dir to use it, "
                             "or remove it first; fail-closed)")
        if _tier1_bank_expected(atlas_dir, _resolve_kv_dir(atlas_dir, explicit), kv_pinned):
            return _open_verified_bank(kv_pinned)
    except _Tier1BankUnavailable as exc:
        raise SystemExit(str(exc)) from exc
    if explicit is not None and not create:
        raise SystemExit(f"no Tier-1 KV bank at --kv-dir {explicit}; creating one needs --kv-model (fail-closed)")
    return None


def check_tier1_fence(
    atlas_dir: Path, explicit: Path | None, kv_pinned: Path, store: KvBankStore | None, *,
    expected_identity: tuple[str, str, str, str] | None = None,
) -> None:
    """Re-check the pinned attachment (call under the Tier-0 writer lock, before any revocation or
    publication): the same bank must still be attached and readable, and none may have appeared
    where there was none (nor at the default path beside an explicit one). `expected_identity` (a
    pinned `_bank_identity`) also refuses a bank replaced or advanced under the same model
    fingerprint. Raises `_Tier1AttachmentChanged`."""
    if (_tier1_attachment_changed(atlas_dir, explicit, kv_pinned, store is not None)
            or _bypassed_default_bank(atlas_dir, explicit, kv_pinned) is not None):
        raise _Tier1AttachmentChanged("Tier-1 bank attachment changed concurrently; retry")
    if store is not None:
        fresh = _open_verified_bank(kv_pinned)
        if (fresh.fingerprint != store.fingerprint
                or (expected_identity is not None and _bank_identity(fresh) != expected_identity)):
            raise _Tier1AttachmentChanged("Tier-1 bank attachment changed concurrently; retry")
    elif _tier1_bank_expected(atlas_dir, _resolve_kv_dir(atlas_dir, explicit), kv_pinned):
        raise _Tier1AttachmentChanged("Tier-1 bank attachment changed concurrently; retry")


def _protected_ids(active: set[str], scan_root: Path, protected: tuple[Path, ...]) -> set[str]:
    """Active source_ids that lie under a protected dir nested inside the scan root (e.g. an
    Atlas or KV dir previously self-ingested under a non-ignored name). Exact case: these are
    retired FIRST, so a distinct file in a case-sensitive directory must never alias in."""
    root = _norm_compare_path(scan_root)  # a `\\?\` spelling on either side never breaks containment
    prefixes = [
        npp.relative_to(root).as_posix().rstrip("/")
        for npp in (_norm_compare_path(pp) for pp in protected) if str(npp) != str(root) and _within(npp, root)
    ]
    return {sid for sid in active if _under_prefix(_sid_key(sid), prefixes)}


def _revoke_replaced(
    atlas_dir: Path, new_snapshot: AtlasSnapshot, kv_dir: Path, *, explicit: Path | None = None,
    expected_bank: tuple[str, str, str, str] | None = None,
) -> dict[str, Any] | None:
    """In-place rebuild: revoke every old active binding absent from the new snapshot in the
    attached bank BEFORE the new Tier-0 manifest is swapped in (fail closed on a crash). Run as
    `save(before_replace=...)`, i.e. under the Tier-0 writer lock, so the old snapshot read here
    is exactly the one being replaced.

    `expected_bank` is the `_bank_identity` pinned at `kv_dir` before the scan (None: there was no
    bank), never re-derived here: a pinned bank that is gone, unreadable, replaced or advanced
    raises, and so does one that appeared where none was pinned, or at the unlinked default path
    beside an `explicit` --kv-dir. Loading the old snapshot takes time, so all of it is checked again
    right before the revocation."""
    def verified_bank() -> KvBankStore | None:
        if _bypassed_default_bank(atlas_dir, explicit, kv_dir) is not None:
            raise _Tier1AttachmentChanged("Tier-1 bank attachment changed concurrently; retry")
        if expected_bank is None:
            if _tier1_bank_expected(atlas_dir, kv_dir):
                raise _Tier1AttachmentChanged("Tier-1 bank attachment changed concurrently; retry")
            return None
        store = _open_verified_bank(kv_dir)  # reopened each time: never judged by an earlier handle
        if _bank_identity(store) != expected_bank:
            raise _Tier1AttachmentChanged("Tier-1 bank attachment changed concurrently; retry")
        return store

    if verified_bank() is None:
        return None
    if not (Path(atlas_dir) / "manifest.json").exists():
        return None  # nothing is being replaced
    old = AtlasSnapshot.load(atlas_dir)
    new_bindings = {new_snapshot._pointer_at(int(u)).binding_sha256 for u in new_snapshot.active_ids}
    gone = [p for p in (old._pointer_at(int(u)) for u in old.active_ids) if p.binding_sha256 not in new_bindings]
    store = verified_bank()
    assert store is not None  # `expected_bank` is set here
    return revoke_tier1(store, gone, reason="atlas build: in-place rebuild")


def _make_kv_reader(model_dir: Path) -> NativeKvReader:
    """Load the local Qwen3 KV reader in the validated chat-sink format, pinned to CPU.

    The CLI never auto-selects CUDA: its reader outlives any single guarded burst, so it cannot sit
    under the GPU lease / thermal guard. Guarded CUDA lives only in `prerope_backend` (`_burst`)."""
    return NativeKvReader(model_dir, device="cpu", sink_prefix=CHAT_SINK_PREFIX)


def _close_kv_reader(reader: NativeKvReader | None) -> None:
    if reader is None:
        return
    reader.close()
    import gc

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def _kv_model_fingerprint(model_dir: Path) -> str:
    """Reader fingerprint from tokenizer + files only (no weights loaded)."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    sink_ids = tok(CHAT_SINK_PREFIX, add_special_tokens=True)["input_ids"]
    return model_fingerprint(model_dir, sink_ids)


def _open_or_create_store(
    atlas_dir: Path, explicit: Path | None, kv_pinned: Path, reader: NativeKvReader, store: KvBankStore | None,
    *, expected_identity: tuple[str, str, str, str] | None = None,
) -> KvBankStore:
    """The bank this command writes, linked to `atlas_dir`: the `store` attached before the scan, or
    a first creation when there was none. Creation and the link write share the Tier-0 writer lock
    with a re-check of the pinned attachment, so a bank a peer attached meanwhile is never
    overwritten and one that vanished is never recreated."""
    with _save_lock(atlas_dir):
        check_tier1_fence(atlas_dir, explicit, kv_pinned, store, expected_identity=expected_identity)
        if store is None:
            store = KvBankStore(kv_pinned, fingerprint=reader.fingerprint)
        elif store.fingerprint != reader.fingerprint:
            raise SystemExit(f"Tier-1 bank at {kv_pinned} was built under a different model fingerprint.")
        _write_kv_link_locked(atlas_dir, kv_pinned)
    return store


def _tier1_info(kv_dir: Path, *, model_dir: Path | None = None) -> dict[str, Any]:
    if not (kv_dir / "HEAD").exists():
        return {"kv_dir": str(kv_dir), "present": False}
    store = KvBankStore.open_existing(kv_dir)
    head = store.head()
    info = {
        "kv_dir": str(kv_dir),
        "present": True,
        "fingerprint": store.fingerprint[:16],
        "generation": head.generation,
        "epoch_id": head.epoch_id,
        "data_version": head.data_version,
        "units": len(head.unit_ids),
        "revoked_bindings": len(store.revoked()),
    }
    if model_dir is not None:
        info["fingerprint_match"] = _kv_model_fingerprint(model_dir) == store.fingerprint
    return info


def _add_tier1_flags(p: argparse.ArgumentParser, *, deep_help: str) -> None:
    p.add_argument("--deep", action="store_true", help=deep_help)
    p.add_argument("--kv-dir", type=Path, default=None, help="Tier-1 KV bank dir (default: <atlas_dir>.kv)")
    p.add_argument("--kv-model", type=Path, default=None, help="Local Qwen3 snapshot dir for the Tier-1 KV reader")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m atlas", description="Free-flowing Latent Atlas CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_build = sub.add_parser("build", help="Build a fresh Latent Atlas from any directory")
    p_build.add_argument("corpus_dir", type=Path)
    p_build.add_argument("--out", type=Path, required=True)
    p_build.add_argument("--encoder", choices=("hash", "nomic", "bge", "qwen", "harrier", "auto"), default=None,
                         help="default: hash (bge when --onnx-model is given)")
    p_build.add_argument("--dim", type=int, default=None,
                         help="routing width (default: the existing index's; new: 384 for bge/--onnx-model, else 256)")
    p_build.add_argument("--dense-storage", choices=DENSE_STORAGE_MODES, default=None,
                         help="dense columns (default: the existing index's; new builds: fp32)")
    p_build.add_argument("--onnx-model", type=Path, default=None, help="torch-free BGE ONNX CPU encoder")
    p_build.add_argument("--no-moments", action="store_true")
    _add_tier1_flags(p_build, deep_help="Also build the Tier-1 KV checkpoint bank (needs --kv-model)")
    p_build.add_argument("--containers", action=argparse.BooleanOptionalAction, default=None,
                         help="index .pdf/.docx as derived container sources (default: the existing index's "
                              "policy; fresh: on, off with Tier-1)")
    add_scan_flags(p_build)

    p_orient = sub.add_parser("orient", help="Orient over an existing Latent Atlas (zero raw file reads)")
    p_orient.add_argument("atlas_dir", type=Path)
    p_orient.add_argument("query", type=str)
    p_orient.add_argument("--k", type=int, default=12)
    # None = the mode's default (plain orient: 3 / 4; --evidence-set: the engine's, as MCP uses).
    p_orient.add_argument("--steps", type=int, default=None, help="graph diffusion steps (0 = graph off)")
    p_orient.add_argument("--quota", type=int, default=None, help="graph transport quota")
    p_orient.add_argument("--encoder", choices=("hash", "nomic", "bge", "qwen", "harrier", "auto"), default=None)
    p_orient.add_argument("--onnx-model", type=Path, default=None, help="torch-free BGE ONNX CPU encoder")
    p_orient.add_argument("--json", action="store_true", dest="as_json")
    _add_tier1_flags(p_orient, deep_help="Latent two-hop orient over the Tier-1 bank (needs --kv-model)")
    p_orient.add_argument("--sig-2hop", action="store_true", dest="sig_2hop",
                          help="Zero-LLM Tier-0 two-hop via sparse-signature clue (exclusive with --deep)")
    # Same Tier-0 evidence-set knobs as `python -m atlas.mcp_orient`.
    p_orient.add_argument("--evidence-set", action="store_true", help="multi-facet evidence-set selector")
    p_orient.add_argument("--fusion-mode", default="rrf", choices=("rrf", "tail_lift"),
                          help="evidence-set fusion mode")
    p_orient.add_argument("--hybrid-bm25", action="store_true", help="fuse snapshot BM25 with the dense lane")
    p_orient.add_argument("--bm25-only", action="store_true",
                          help="dense-blind evidence set (no encoder load); needs --evidence-set")
    p_orient.add_argument("--dedup-revisions", action="store_true", help="collapse revision clusters (evidence set)")
    p_orient.add_argument("--max-per-source", type=int, default=None,
                          help="soft per-source pointer cap (evidence set; default 1 as in MCP, 0 = uncapped)")

    p_maint = sub.add_parser("maintain", help="Incrementally add, edit, withdraw, sync, enrich, or rotate an Atlas")
    p_maint.add_argument("atlas_dir", type=Path)
    p_maint.add_argument("--add", type=Path, action="append", default=[])
    p_maint.add_argument("--root", type=Path, default=None,
                         help="Base dir for relative source_ids; every --add target must be inside it")
    p_maint.add_argument("--sync", type=Path, default=None, help="Sync Atlas incrementally against a live directory")
    p_maint.add_argument("--withdraw", type=str, action="append", default=[])
    p_maint.add_argument("--enrich", action="store_true")
    p_maint.add_argument("--rotate", action="store_true")
    p_maint.add_argument("--encoder", choices=("hash", "nomic", "bge", "qwen", "harrier", "auto"), default=None)
    p_maint.add_argument("--onnx-model", type=Path, default=None, help="torch-free BGE ONNX CPU encoder")
    _add_tier1_flags(p_maint, deep_help="Also encode new units into the Tier-1 bank (needs --kv-model)")
    p_maint.add_argument("--containers", action=argparse.BooleanOptionalAction, default=None,
                         help="index .pdf/.docx as derived container sources (default: the persisted policy)")
    add_scan_flags(p_maint)

    p_info = sub.add_parser("info", help="Show manifest metadata and active counts")
    p_info.add_argument("atlas_dir", type=Path)
    _add_tier1_flags(p_info, deep_help="Also report the Tier-1 KV bank")

    args = parser.parse_args(argv)
    if args.cmd in ("build", "orient") and args.deep and args.kv_model is None:
        parser.error("--deep requires --kv-model")
    if args.cmd == "orient" and args.deep and args.sig_2hop:
        parser.error("--sig-2hop and --deep are mutually exclusive")
    if args.cmd == "orient":
        if args.deep and args.evidence_set:
            parser.error("--evidence-set cannot combine with --deep")
        if args.bm25_only and args.onnx_model is not None:
            parser.error("--bm25-only cannot be combined with --onnx-model (dense lane is disabled)")
        try:  # no shorthands in this grammar: the normalized values equal the parsed ones
            _normalize_orient_options(
                encoder=args.encoder, fusion_mode=args.fusion_mode, evidence_set=args.evidence_set,
                hybrid_bm25=args.hybrid_bm25, lexical_only=args.bm25_only, sig_2hop=args.sig_2hop,
                dedup_revisions=args.dedup_revisions,
            )
        except ValueError as exc:
            parser.error(str(exc))
        if args.max_per_source is not None and not args.evidence_set:
            parser.error("--max-per-source requires --evidence-set")
        if args.max_per_source is not None and args.max_per_source < 0:
            parser.error("--max-per-source must be >= 0 (0 = uncapped)")
    scan_opts = scan_options(args) if args.cmd in ("build", "maintain") else {}
    tier1_flags = args.deep or args.kv_dir is not None or args.kv_model is not None
    kv_dir = _resolve_kv_dir(args.out if args.cmd == "build" else args.atlas_dir, args.kv_dir)

    if args.cmd == "build":
        if _disk_key(kv_dir) == _disk_key(args.out):
            # Same guard as Atlas.maintain: Tier-1 revocation/sync run under the Tier-0 writer
            # lock, so a co-located bank would self-deadlock on the shared directory lock.
            raise ValueError("--out must differ from the Tier-1 KV bank directory (--kv-dir)")
        # In-place rebuild over an existing index: ONE pinned manifest read supplies the inherited
        # dim / dense storage, and its exact-bytes CAS token is carried through publication.
        pinned_raw = _read_manifest_bytes(args.out / "manifest.json")
        pinned_meta: dict[str, Any] | None = None
        if pinned_raw is not None:
            with contextlib.suppress(ValueError):
                parsed = json.loads(pinned_raw.decode("utf-8"))
                pinned_meta = parsed if isinstance(parsed, dict) else None
        inherited_dim = pinned_meta.get("dim") if pinned_meta is not None else None
        if isinstance(inherited_dim, bool) or not isinstance(inherited_dim, int):
            inherited_dim = None
        if pinned_meta is not None:
            # An in-place rebuild never silently changes the pinned generation's settings: conflicting
            # explicit flags fail closed here, before any scan, encode, or write.
            pinned_storage = manifest_dense_storage(pinned_meta)
            if args.dense_storage is not None and args.dense_storage != pinned_storage:
                raise SystemExit(
                    f"build: --dense-storage {args.dense_storage} conflicts with the existing index at "
                    f"{args.out} ({pinned_storage}); build into a new --out to change storage."
                )
            if args.dim is not None and inherited_dim is not None and int(args.dim) != inherited_dim:
                raise SystemExit(
                    f"build: --dim {args.dim} conflicts with the existing index at {args.out} (dim "
                    f"{inherited_dim}); build into a new --out to change the dimension."
                )

        def build_dim(encoder_name: str) -> int:
            if args.dim is not None:
                return int(args.dim)
            return inherited_dim if inherited_dim is not None else default_build_dim(encoder_name)

        dense_storage = args.dense_storage or (
            manifest_dense_storage(pinned_meta) if pinned_meta is not None else "fp32"
        )
        # CPU pin (orient/MCP parity): the CLI never auto-launches an unguarded CUDA encode.
        if args.onnx_model is not None:
            if args.encoder not in (None, "auto", "bge"):
                raise SystemExit(f"--onnx-model serves BGE only; cannot combine with --encoder {args.encoder}.")
            enc = _onnx_encoder(args.onnx_model, build_dim("onnx"), None)
        elif args.encoder == "auto" or (args.encoder is None and pinned_meta is not None):
            # Omitted `--encoder` on an existing index restores ITS encoder + seed (never the default
            # hash seed), resolved from exactly the pinned manifest bytes.
            if pinned_meta is not None:
                enc = _infer_encoder_from_manifest(args.out, None, device="cpu", meta=pinned_meta)
            elif pinned_raw is not None:  # present but not a JSON object: nothing to infer from
                raise SystemExit(f"build: {args.out}/manifest.json is unparseable; cannot infer --encoder auto.")
            else:
                name = _auto_encoder_name()
                enc = _make_encoder(name, dim=build_dim(name), device="cpu")
        else:
            name = args.encoder or "hash"
            enc = _make_encoder(name, dim=build_dim(name), device="cpu")
        tier1 = args.deep or args.kv_model is not None
        # Fresh builds index containers by default; Tier-1 has no derived ingestion yet, so a Tier-1
        # build defaults to text-only and refuses an explicit --containers before any scan or write.
        if args.containers and tier1:
            raise SystemExit("build: --containers cannot combine with Tier-1 (--deep / --kv-model): Tier-1 has "
                             "no derived (.pdf/.docx) ingestion; use --no-containers (fail-closed)")
        # An in-place rebuild inherits the pinned policy (legacy manifests: text-only) unless explicit.
        policy, policy_origin = resolve_container_policy(args.containers, pinned_meta, fresh_default=not tier1)
        if policy and tier1:  # inherited: never silently flip the pinned container policy
            raise SystemExit(f"build: the existing index at {args.out} indexes .pdf/.docx containers, which "
                             "Tier-1 (--deep / --kv-model) cannot cover; pass --no-containers to rebuild "
                             "text-only, or build into a new --out (fail-closed)")
        build_stats: dict[str, Any] = {}
        if not args.corpus_dir.is_dir():
            raise SystemExit(f"corpus_dir {args.corpus_dir} is not a directory")
        # The Atlas and KV dirs (selected and default) are never corpus: pruned from the scan, and
        # never the scan root. The bank path is pinned once; every later use takes the pin.
        kv_pinned = kv_dir.resolve()
        protected = _unique_paths((args.out.resolve(), kv_pinned, _default_kv_dir(args.out).resolve()))
        excl = tuple(str(pp) for pp in protected)
        corpus_p = args.corpus_dir.resolve()
        if _within_any(corpus_p, protected):
            raise SystemExit(f"build: corpus_dir {corpus_p} is inside --out or the Tier-1 KV directory")
        attached = open_expected_bank(args.out, args.kv_dir, kv_pinned, create=tier1)
        try:  # pinned before the scan; `_revoke_replaced` accepts only this exact bank
            pinned_bank = None if attached is None else _bank_identity(attached)
        except _Tier1AttachmentChanged as exc:
            raise SystemExit(f"build: {exc}") from exc
        custom_scan = bool(scan_opts["exclude_globs"]) or not (
            scan_opts["respect_gitignore"] and scan_opts["ignore_secrets"])
        try:  # root-handle mismatch / unavailable verifier: fail closed before any write
            if tier1 or custom_scan:
                scan = scan_directory_sources(str(corpus_p), exclude_paths=excl, expected_root=corpus_p,
                                              scan_stats=build_stats, include_containers=policy, **scan_opts)
                if scan.errors:
                    details = "; ".join(f"{sid}: {msg}" for sid, msg in scan.errors)
                    raise OSError(f"directory scan failed: {details}")
                sources = scan.sources
                atlas = Atlas(
                    AtlasSnapshot.build_from_sources(
                        sources, enc, empty_sources=scan.empty, enable_moments=not args.no_moments,
                        dense_storage=dense_storage, include_containers=policy,
                    ),
                    enc,
                )
                if tier1:
                    reject_derived_tier1(atlas.snapshot, what="build --deep")  # before save / revocation
            else:
                atlas = Atlas.build_directory(
                    corpus_p, encoder=enc, exclude_paths=excl, expected_root=corpus_p,
                    enable_moments=not args.no_moments, dense_storage=dense_storage, include_containers=policy,
                    scan_stats=build_stats,
                )
        except (OSError, ValueError) as exc:
            raise SystemExit(f"build: {exc}") from exc
        # Publish only over the exact generation the inherited settings came from; a first build
        # publishes only while the manifest is still absent (a concurrent creator wins, we retry).
        atlas.snapshot.__dict__.setdefault("_disk_bases", {})[_disk_key(args.out)] = (
            _ABSENT_MANIFEST_TOKEN if pinned_raw is None else _manifest_token_from_bytes(pinned_raw)
        )
        revoked: list[dict[str, Any] | None] = [None]

        def revoke_before_swap(_token: str) -> None:
            check_tier1_fence(args.out, args.kv_dir, kv_pinned, attached)
            pins = {key: v for key, v in (("explicit", args.kv_dir), ("expected_bank", pinned_bank)) if v is not None}
            revoked[0] = _revoke_replaced(args.out, atlas.snapshot, kv_pinned, **pins)

        try:
            manifest = atlas.save(args.out, before_replace=revoke_before_swap)
        except SnapshotConflict as exc:
            raise SystemExit(f"build: {args.out} changed during the rebuild; retry ({exc})") from exc
        except _Tier1AttachmentChanged as exc:
            raise SystemExit(f"build: {exc}") from exc
        replaced = revoked[0]
        rep = atlas.snapshot.drift_report()
        out: dict[str, Any] = {
            "manifest": str(manifest),
            "encoder_id": atlas.snapshot.encoder_id,
            "epoch_id": rep.epoch_id,
            "data_version": rep.data_version,
            "active_units": rep.active_units,
            "sources": len(atlas.snapshot.source_to_units),
        }
        out.update(coverage_summary(atlas.snapshot, build_stats, include_containers=policy,
                                    policy_origin=policy_origin, allow_containers_hint=not tier1))
        if tier1:
            reader = _make_kv_reader(args.kv_model)
            try:
                try:
                    store = _open_or_create_store(args.out, args.kv_dir, kv_pinned, reader, attached)
                except _Tier1AttachmentChanged as exc:
                    raise SystemExit(f"build: {exc}") from exc
                out["tier1"] = sync_tier1(
                    atlas.snapshot, store, reader, sources_text=dict(sources), tier0_dir=args.out
                )
                out["tier1"]["kv_dir"] = str(kv_dir)
            finally:
                _close_kv_reader(reader)
        if replaced is not None and tier1_flags:
            out.setdefault("tier1", {"kv_dir": str(kv_dir)})["replaced"] = replaced
        emit_coverage_warnings(out)
        print(json.dumps(out, indent=2))
        return 0

    if args.cmd == "orient":
        # Tier-0 orient is a CPU query encode: never touch CUDA outside the audited GPU gate (MCP parity).
        enc = None if args.bm25_only else _infer_encoder_from_manifest(
            args.atlas_dir, args.encoder, device="cpu", onnx_model=args.onnx_model,
        )
        reader = None
        try:
            if args.deep:
                if not (kv_dir / "HEAD").exists():
                    raise SystemExit(f"--deep: no Tier-1 bank at {kv_dir} (build with --deep first).")
                store = KvBankStore.open_existing(kv_dir)
                reader = _make_kv_reader(args.kv_model)
                if store.fingerprint != reader.fingerprint:
                    raise SystemExit(f"Tier-1 bank at {kv_dir} was built under a different model fingerprint.")
                atlas = Atlas.load(args.atlas_dir, encoder=enc, kv_store=store, kv_reader=reader, mmap=True)
                verify_snapshot_encoder(atlas.snapshot, enc)
                res = atlas.orient(args.query, k=args.k, deep=True, hop2_quota=min(3, args.k))
            elif args.evidence_set:
                if args.bm25_only:
                    from .mcp_orient import _NoEncoder

                    # Dense-free: raw_x / z_epoch / sub-span columns are never opened.
                    atlas = Atlas.load(args.atlas_dir, _NoEncoder(), mmap=True, load_dense=False)
                else:
                    atlas = Atlas.load(args.atlas_dir, encoder=enc, mmap=True)
                    verify_snapshot_encoder(atlas.snapshot, enc)
                # MCP semantics: cap 1 by default, 0 = uncapped; graph knobs forwarded only when given.
                cap = 1 if args.max_per_source is None else (args.max_per_source or None)
                graph_kw = {key: v for key, v in (("steps", args.steps), ("transport_quota", args.quota))
                            if v is not None}
                res = atlas.orient(
                    args.query, k=args.k, n_seeds=max(8, int(args.k)), evidence_set=True,
                    fusion_mode=args.fusion_mode, hybrid_bm25=args.hybrid_bm25, lexical_only=args.bm25_only,
                    dedup_revisions=args.dedup_revisions, sig_2hop=args.sig_2hop, hop2_quota=min(3, args.k),
                    max_per_source=cap, **graph_kw,
                )
            elif args.sig_2hop:
                atlas = Atlas.load(args.atlas_dir, encoder=enc, mmap=True)
                verify_snapshot_encoder(atlas.snapshot, enc)
                res = atlas.orient(args.query, k=args.k, sig_2hop=True, hop2_quota=min(3, args.k))
            else:
                atlas = Atlas.load(args.atlas_dir, encoder=enc, mmap=True)
                verify_snapshot_encoder(atlas.snapshot, enc)
                res = atlas.orient(
                    args.query, k=args.k, steps=3 if args.steps is None else args.steps,
                    transport_quota=4 if args.quota is None else args.quota,
                )
        finally:
            _close_kv_reader(reader)
        if args.as_json:
            print(json.dumps(res.to_dict(), indent=2))
        else:
            print(res.orientation_text)
            print("\nVerified Pointers (open directly with your own file tool):")
            for p, role, sc in zip(res.pointers, res.pointer_roles, res.pointer_scores):
                where = (f"[{p.locator}] utf8[{p.utf8_start}:{p.utf8_end}] sha256={p.derived_span_sha256[:12]}"
                         if p.kind == "derived" else f"bytes[{p.byte_start}:{p.byte_end}] sha256={p.sha256[:12]}")
                print(f"  [{role:6s} {sc:.3f}] {p.source_id} {where} (e{res.epoch_id}.v{res.data_version})")
        return 0

    if args.cmd == "maintain":
        # Every corpus read happens inside the pinned attempt, before any KV bank is created,
        # written, or relinked: a protected-path rejection or handle retarget exits with zero
        # KV/manifest side effects. An attached bank is opened first, so a missing or corrupt one
        # refuses before the scan.
        base = args.root.resolve() if args.root else None
        # Generation pin: the Tier-1 attachment, the unchanged-skip census, the --sync scan, the
        # --add bytes, the loaded snapshot, the delta and the encoder all come from ONE manifest
        # generation (exact-bytes token), else the attempt is discarded and retried. Tier-1
        # backfill (a reader) may need unchanged files' bytes, so skipping is off whenever a reader
        # will run. Nothing here creates, relinks, or writes a KV bank; a model reader is only
        # loaded after the pin holds.
        churn = f"maintain{' --sync' if args.sync is not None else ''}: concurrent snapshot update during scan; retry"
        enc: Encoder | None = None
        enc_key: tuple[Any, Any] | None = None
        bank_seen: Path | None = None  # an attached bank of an earlier attempt: it may never just vanish
        for attempt in range(1, _PIN_ATTEMPTS + 1):
            raw_pre = _read_manifest_bytes(args.atlas_dir / "manifest.json")
            if raw_pre is None:
                raise FileNotFoundError(f"no manifest.json in {args.atlas_dir}")
            pre_token = hashlib.sha256(raw_pre).hexdigest()
            pre_meta = json.loads(raw_pre.decode("utf-8"))
            # Container policy of THIS generation: an explicit flag wins, else the persisted one
            # (legacy manifests without it: text-only).
            policy, policy_origin = resolve_container_policy(args.containers, pre_meta, fresh_default=False)
            scan_stats: dict[str, Any] = {}  # this attempt's scan diagnostics only
            if policy and pre_meta.get("tokenizer_version") != 3:
                raise SystemExit("maintain: --containers requires a tokenizer-v3 index (fail-closed)")
            # Re-resolved every attempt: a bank a peer linked since the last attempt is never
            # scanned as corpus and always receives this attempt's revocations. The canonical
            # bank path is pinned ONCE, before scanning; every later use (store, link, fence,
            # receipt) uses the pin, so a retargeted `.kv` junction can never be re-resolved.
            kv_pinned = _resolve_kv_dir(args.atlas_dir, args.kv_dir).resolve()
            if _disk_key(kv_pinned) == _disk_key(args.atlas_dir):
                # Same guard as `build` and `Atlas.maintain`: Tier-1 bank init/revocation share
                # the Tier-0 writer lock, so a co-located bank would self-deadlock on `_save_lock`.
                raise ValueError("atlas_dir must differ from the Tier-1 KV bank directory (--kv-dir)")
            protected = _unique_paths(
                (args.atlas_dir.resolve(), kv_pinned, _default_kv_dir(args.atlas_dir).resolve()))
            excl = tuple(str(pp) for pp in protected)
            sync_p = _validated_target(args.sync, protected, "--sync") if args.sync is not None else None
            store = open_expected_bank(args.atlas_dir, args.kv_dir, kv_pinned, create=args.kv_model is not None)
            if store is not None:
                bank_seen = kv_pinned
            elif bank_seen is not None:
                raise SystemExit(f"maintain: Tier-1 KV bank at {bank_seen} is unavailable: it disappeared during "
                                 "this run (fail-closed)")
            try:  # the exact bank this attempt may revoke in, pinned before the scan
                pinned_bank = None if store is None else _bank_identity(store)
            except _Tier1AttachmentChanged as exc:
                raise SystemExit(f"maintain: {exc}") from exc
            # Every --add target is validated before the --sync scan, which may read the same files.
            add_targets = _classify_add_targets(args.add, base, protected)
            if sync_p is not None:
                skip_sha = (None if (args.deep or args.kv_model is not None)
                            else _census_skip_sha256(pre_meta, include_containers=policy))
                sync_stats: dict[str, Any] = {}
                try:  # a missing / mistyped / redirected --sync root or custody violation retires nothing
                    scan = scan_directory_sources(
                        str(sync_p), exclude_paths=excl, expected_root=sync_p, skip_unchanged_sha256=skip_sha,
                        include_containers=policy, scan_stats=sync_stats, **scan_opts,
                    )
                except (OSError, ValueError) as exc:
                    raise SystemExit(f"maintain --sync: {exc}") from exc
                merge_scan_stats(scan_stats, sync_stats, scan.excluded_records)  # one dedup path with --add
            # Read inside the attempt (after the scan, before the pin check): a retry never
            # submits bytes read under a superseded generation.
            added, added_empty = _read_add_targets(add_targets, base, protected, excl, include_containers=policy,
                                                   scan_stats=scan_stats, sync_root=sync_p, scan_opts=scan_opts)
            snap = AtlasSnapshot.load(args.atlas_dir)  # no encoder yet: a newer generation never validates
            if snap._loaded_manifest_sha256 != pre_token:
                if attempt == _PIN_ATTEMPTS:
                    raise SystemExit(churn)
                continue
            withdraws: list[str] = list(args.withdraw)
            adds: list[tuple[str, bytes]] = []
            empties: list[str] = []
            read_errors: list[str] = []
            live_sources: dict[str, bytes] = {}
            if sync_p is not None:
                from .chunk import sha256_bytes

                live_sources = dict(scan.sources)
                read_errors = sorted(sid for sid, _ in scan.errors)
                # Full identity (variant + whole-file sha256 + active extractor spec), never a
                # truncated source_version comparison.
                for sid, raw in live_sources.items():
                    if not source_unchanged(snap, sid, sha256_bytes(raw), include_containers=policy):
                        adds.append((sid, raw))
                empties = [
                    sid for sid in scan.empty
                    if snap.source_to_units.get(sid) or (snap.source_census.get(sid) or {}).get("byte_len") != 0
                ]
                # A transient read error is never a physical deletion: keep every source at or
                # under an error path as-is (a root-level error protects them all). A streamed
                # unchanged file is present: never gone.
                gone = snap.active_source_ids() - set(live_sources) - set(scan.empty) - set(scan.unchanged)
                # Previously self-ingested Atlas/KV artifacts are retired FIRST: a transient scan
                # error above them can never keep them alive. Only regular sources stay shielded.
                protected_gone = _protected_ids(gone, sync_p, protected)
                regular_gone = gone - protected_gone
                gone = protected_gone | (regular_gone - _error_protected(regular_gone, read_errors))
                withdraws.extend(sorted(gone - set(withdraws)))
                # An --add may only repeat a synced source with identical content. Checked against the
                # WHOLE synced namespace (read, streamed-unchanged, empty, unreadable), not just the delta:
                # an unchanged synced file is absent from `adds`, so a same-id --add (e.g. an external
                # file sharing its basename) would otherwise silently replace it.
                unchanged_ids, empty_ids = set(scan.unchanged), set(scan.empty)

                def _collides(sid: str, raw: bytes) -> bool:
                    if sid in live_sources:
                        return live_sources[sid] != raw
                    if sid in unchanged_ids:  # streamed: its sha256 equals the census record
                        return not source_unchanged(snap, sid, sha256_bytes(raw), include_containers=policy)
                    if sid in empty_ids:
                        return bool(raw)
                    # At or under an unreadable path (a directory error such as `sub` or `.` hides every
                    # file beneath it): identity cannot be confirmed.
                    return bool(_error_protected({sid}, read_errors))

                collisions = sorted({sid for sid, raw in added if _collides(sid, raw)}
                                    | {sid for sid in added_empty if _collides(sid, b"")})
                if collisions:
                    raise SystemExit(f"maintain: --add source_id(s) conflict with a different --sync source: "
                                     f"{collisions[:3]} (fail-closed)")
            adds.extend(added)
            empties = list(dict.fromkeys([*empties, *added_empty]))
            try:  # --add may repeat a --sync edit (identical bytes collapse; conflicts fail closed)
                adds = unique_sources(adds, what="--sync/--add")
            except ValueError as exc:
                raise SystemExit(f"maintain: {exc}") from exc
            withdraws = list(dict.fromkeys(withdraws))
            clash = sorted({sid for sid, _ in adds} & set(withdraws))
            if clash:
                raise SystemExit(f"maintain: source_id(s) both added and withdrawn: {clash[:3]}")
            # The encoder is derived from THIS generation (reused while its id and dim hold); the bank
            # opened above is always attached so retirements revoke automatically.
            key = (pre_meta.get("encoder_id"), pre_meta.get("dim"))
            if enc is None or key != enc_key:
                enc = _infer_encoder_from_manifest(
                    args.atlas_dir, args.encoder, device="cpu", meta=pre_meta, onnx_model=args.onnx_model,
                )
                try:  # write-side custody up front (e.g. a read-only legacy hash-v1 attach)
                    validate_encoder_for_snapshot(pre_meta.get("encoder_id"), pre_meta.get("dim"), enc, for_write=True)
                except ValueError as exc:
                    raise SystemExit(f"maintain: {exc}") from exc
                enc_key = key
            atlas = Atlas.from_loaded_snapshot(snap, enc, kv_store=store)
            # Effective, not requested, changes: an absent withdrawal or an already-recorded empty
            # source changes nothing, so the engine never saves (no CAS). A head committed (or a
            # bank attached) since the pinned read must not be silently ignored.
            no_op = sync_p is not None and not (
                args.enrich or args.rotate
                or _effective_changes(snap, adds, withdraws, empties, include_containers=policy)
            )
            if no_op:
                stale = _manifest_bytes_token(args.atlas_dir) != pre_token
                try:
                    check_tier1_fence(args.atlas_dir, args.kv_dir, kv_pinned, store, expected_identity=pinned_bank)
                except _Tier1BankUnavailable as exc:
                    raise SystemExit(f"maintain: {exc}") from exc
                except _Tier1AttachmentChanged:
                    stale = True
                if stale:
                    if attempt == _PIN_ATTEMPTS:
                        raise SystemExit(churn)
                    continue
            break

        def before_commit() -> None:  # under the Tier-0 writer lock, before any revocation or swap
            check_tier1_fence(args.atlas_dir, args.kv_dir, kv_pinned, atlas.kv_store, expected_identity=pinned_bank)

        if args.deep or args.kv_model is not None:
            # Tier-1 has no derived ingestion: refuse BEFORE any bank creation, relink, maintenance
            # mutation, revocation or publication (the prior manifest and bindings stay untouched).
            # Judged on the POST-sync state: live derived sources this sync neither withdraws nor
            # re-stages as raw, plus every container it admits.
            raw_adds = {sid for sid, _ in adds if not (policy and container_kind(sid))}
            live_derived = {snap._pointer_at(int(u)).source_id for u in snap.active_ids
                            if int(u) in snap._derived}
            if (live_derived - set(withdraws) - raw_adds
                    or (policy and any(container_kind(sid) for sid, _ in adds))):
                raise SystemExit("maintain: Tier-1 (--deep / --kv-model) cannot cover .pdf/.docx container "
                                 "sources; rerun with --no-containers or without Tier-1 (fail-closed)")
        reader = None
        try:
            if args.deep or args.kv_model is not None:
                if args.kv_model is None:
                    parser.error("--deep requires --kv-model")
                reader = _make_kv_reader(args.kv_model)  # slow: loaded outside the writer lock
                # A relink after this call's writer lock releases is caught by `before_commit`.
                try:
                    store = _open_or_create_store(args.atlas_dir, args.kv_dir, kv_pinned, reader, store,
                                                  expected_identity=pinned_bank)
                    if pinned_bank is None:  # just created by this command
                        pinned_bank = _bank_identity(store)
                except _Tier1AttachmentChanged as exc:
                    raise SystemExit(f"maintain: {exc}") from exc
                atlas.kv_store, atlas.kv_reader = store, reader
            # Each maintain is one durable transaction (fenced save, then adoption).
            try:
                rep = atlas.maintain(
                    add_or_edit_sources=adds,
                    withdraw_sources=withdraws,
                    empty_sources=empties,
                    enrich=args.enrich,
                    rotate_epoch=args.rotate,
                    persist_dir=args.atlas_dir,
                    before_commit=before_commit,
                    include_containers=policy,
                )
                revocation = atlas.last_tier1_revocation
                if args.sync is not None and not args.rotate and rep.recommend_rotate:
                    if revocation is not None and store is not None:
                        # That revocation may have advanced the bank. `store` holds the generation it
                        # published, and `_bank_identity` raises unless the disk still names it.
                        pinned_bank = _bank_identity(store)
                    rep = atlas.maintain(rotate_epoch=True, persist_dir=args.atlas_dir, before_commit=before_commit)
            except _Tier1AttachmentChanged as exc:
                raise SystemExit(f"maintain: {exc}") from exc
            except ExtractorUnavailableError as exc:
                raise SystemExit(f"maintain: {exc}; an indexed container cannot be re-verified, so nothing "
                                 "was changed (install the extractor or rerun with --no-containers)") from exc
            out: dict[str, Any] = dict(rep.__dict__)
            if read_errors:
                out["read_errors"] = read_errors
            # Revocation is automatic whenever a bank is attached; the receipt is opt-in so
            # plain `maintain` keeps its JSON shape.
            if store is not None and tier1_flags:
                tier1: dict[str, Any] = {"kv_dir": str(kv_pinned), "revocation": revocation}
                if reader is not None:
                    tier1["sync"] = sync_tier1(
                        atlas.snapshot, store, reader, sources_text={**live_sources, **dict(adds)},
                        tier0_dir=args.atlas_dir,
                    )
                out["tier1"] = tier1
        finally:
            _close_kv_reader(reader)
        # Tier-1 and pre-v3 indexes cannot take --containers: never recommend it there.
        hint = not (args.deep or args.kv_model is not None) and pre_meta.get("tokenizer_version") == 3
        out.update(coverage_summary(atlas.snapshot, scan_stats, include_containers=policy,
                                    policy_origin=policy_origin, allow_containers_hint=hint))
        emit_coverage_warnings(out)
        print(json.dumps(out, indent=2))
        return 0

    if args.cmd == "info":
        meta = json.loads((args.atlas_dir / "manifest.json").read_text(encoding="utf-8"))
        out = {
            "format": meta.get("format"),
            "dense_storage": manifest_dense_storage(meta),
            "encoder_id": meta.get("encoder_id"),
            "dim": meta.get("dim"),
            "epoch_id": meta.get("epoch_id"),
            "data_version": meta.get("data_version"),
            "total_unit_records": meta.get("n_units", len(meta.get("pointers", []))),
            "epoch_unit_count": meta.get("epoch_unit_count"),
            "retired_in_epoch": meta.get("retired_in_epoch"),
        }
        if tier1_flags:
            out["tier1"] = _tier1_info(kv_dir, model_dir=args.kv_model)
        print(json.dumps(out, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
