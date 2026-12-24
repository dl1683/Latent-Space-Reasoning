"""Lean dogfood CLI for the Latent Atlas: exactly two jobs.

  python -m atlas.cli maintain <corpus_dir> --index <atlas_dir> [--encoder auto|bge|nomic|qwen|harrier|hashing] [--salient] [--[no-]containers]
                               [--onnx-model <bge.onnx> [--fast-cpu] [--batch-size N]] [--max-subspans N] [--max-bytes N] [--[no-]moments]
                               [--exclude PATTERN]... [--no-gitignore] [--include-secrets]
  python -m atlas.cli orient   "<query>"    --index <atlas_dir> [--k 10] [--max-per-source 2 (soft cap)] [--sig-2hop | --salient] [--json]
                               [--tail-lift | --bounded-rrf | --evidence-set --hybrid-bm25 --folder-diversity --fusion-mode rrf|tail_lift|bounded_rrf]

`maintain` builds `<atlas_dir>` on first run, then re-ingests only edited/new files and retires
deleted ones. `orient` reads only the persisted snapshot (zero raw file reads, zero cloud
calls) and prints orientation text plus verified pointers the caller opens with its own tools.
`--salient` keeps a custody-bound token-state bank with compiled world state G (`salient.npz`)
in sync on every later maintain, and lets orient add one-pass G hop-2 pointers.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
from typing import Any

from .__main__ import (
    _Tier1AttachmentChanged, _auto_encoder_name, _bank_identity, _census_skip_sha256, _default_kv_dir,
    _infer_encoder_from_manifest, _make_encoder, _onnx_encoder, _resolve_kv_dir, _unique_paths, add_scan_flags,
    check_tier1_fence, coverage_summary, default_build_dim, emit_coverage_warnings, manifest_dense_storage,
    open_expected_bank, resolve_container_policy, scan_options, verify_snapshot_encoder,
)
from .__main__ import _linked_kv_dir  # noqa: F401  (used by `atlas.shell` through this module)
from .chunk import _IGNORE_DIRS, IgnorePolicyError, container_kind, scan_directory_sources, sha256_bytes, unique_sources
from .embed import (
    HARRIER_NATIVE_DIM, ONNX_MAX_BATCH, Encoder, OnnxCpuEncoder, discover_default_bge_snapshot,
    discover_default_nomic_snapshot, validate_encoder_for_snapshot,
)
from .extract import ExtractorUnavailableError
from .core_read_session import is_derived_receipt_mapping, normalize_json_opened_receipts
from .engine import Atlas, _normalize_orient_options
from .salient import (
    BGE_QUERY_PREFIX, LocalTokenStateEncoder, SalientBank, StaleSalientBankError, expected_provenance_map,
    merge_salient_hop2, public_pointers,
)
from .snapshot import (
    _ABSENT_MANIFEST_TOKEN, _CHUNK_CONFIG_DEFAULTS, DENSE_STORAGE_MODES, AtlasSnapshot, SnapshotConflict,
    _check_chunk_config, _disk_key, _os_unlock, _read_manifest_bytes, _try_os_lock, source_unchanged,
)
import contextlib
import hashlib
import threading
import time

_ENCODERS = {"bge": "bge", "nomic": "nomic", "qwen": "qwen", "harrier": "harrier", "hashing": "hash"}
SALIENT_FILE = "salient.npz"
_BANK_ERRORS = (OSError, ValueError, KeyError, TypeError)
_SKIP_DIRS = frozenset(_IGNORE_DIRS)  # the canonical scanner's skip set (incl. .blackboard / .benchmarks)
_MAX_FILE_BYTES = 2 * 1024 * 1024
_CLI_LOCKS: dict[str, threading.Lock] = {}
_CLI_LOCKS_GUARD = threading.Lock()
# `maintain --fast-cpu` preset for an ONNX index: one routing pass per unit (no sub-spans), 1 KiB chunks,
# no moment forest, FP32 dense storage (the reuse-capable storage) and runtime batch size 1: the only ONNX
# batch size whose vectors are batch-composition-free by construction (no padding, no cross-row
# interaction), hence the only one that keeps exact vector reuse (`reuse_mode = singleton_bs1`).
_FAST_CPU = {"max_subspans": 1, "max_bytes": 1024, "enable_moments": False, "dense_storage": "fp32", "batch_size": 1}
_FAST_CPU_STRUCTURE = ("max_subspans", "max_bytes", "enable_moments")
_UNPINNED: Any = object()  # `_encoder(meta=...)` default: read the manifest from disk (not generation-pinned)


def _positive_int(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, int) and value >= 1


def _maintain_settings(args: argparse.Namespace, meta: dict[str, Any] | None) -> dict[str, Any]:
    """Resolved `maintain` settings `{max_subspans, max_bytes, enable_moments, batch_size, fast_cpu}` against
    the pinned, validated manifest `meta` (None = new index); SystemExit on any invalid or conflicting
    combination, so every rejection happens before a scan or mutation. An existing index keeps its
    persisted structure (explicit values must match it); `batch_size` is the runtime value (None = the
    encoder's default; always 1 under `--fast-cpu`, which rejects any other explicit value here, i.e.
    before the index directory or lockfile exists)."""
    ms, mb, bs = (getattr(args, k, None) for k in ("max_subspans", "max_bytes", "batch_size"))
    fast = bool(getattr(args, "fast_cpu", False))
    # Tri-state moments (None = unset): `--moments` / `--no-moments`; a legacy `no_moments=True` namespace
    # (direct callers predating the paired flags) still means False.
    moments_opt = getattr(args, "moments", None)
    if moments_opt is None and bool(getattr(args, "no_moments", False)):
        moments_opt = False
    onnx = getattr(args, "onnx_model", None) is not None
    min_bytes = _CHUNK_CONFIG_DEFAULTS["min_bytes"]
    if ms is not None and not _positive_int(ms):
        raise SystemExit(f"--max-subspans must be an integer >= 1 (got {ms!r})")
    if mb is not None and not (_positive_int(mb) and mb >= min_bytes):
        raise SystemExit(f"--max-bytes must be an integer >= {min_bytes} (got {mb!r})")
    if bs is not None and not (_positive_int(bs) and bs <= ONNX_MAX_BATCH):
        raise SystemExit(f"--batch-size must be an integer in 1..{ONNX_MAX_BATCH} (got {bs!r})")
    for flag, on in (("--batch-size", bs is not None), ("--fast-cpu", fast)):
        if on and not onnx:
            raise SystemExit(f"{flag} requires --onnx-model (fail-closed)")
    if onnx and getattr(args, "salient", False):
        raise SystemExit("--salient uses the torch token-state encoder; cannot combine with --onnx-model (fail-closed)")
    if fast and moments_opt is True:
        raise SystemExit("--fast-cpu conflicts with --moments (the fast preset has no moment forest) (fail-closed)")
    if fast:
        explicit = {"max_subspans": ms, "max_bytes": mb, "dense_storage": getattr(args, "dense_storage", None),
                    "batch_size": bs}
        bad = {k: v for k, v in explicit.items() if v is not None and v != _FAST_CPU[k]}
        if bad:
            raise SystemExit(f"--fast-cpu conflicts with explicit {bad} (preset {_FAST_CPU}; exact ONNX reuse "
                             "holds only at batch size 1) (fail-closed)")
        bs = _FAST_CPU["batch_size"]
    if meta is None:
        if fast:
            return {**{k: _FAST_CPU[k] for k in _FAST_CPU_STRUCTURE}, "batch_size": bs, "fast_cpu": True}
        # A fresh CLI index defaults to one routing pass per unit and no moment forest (no sub-span encodes;
        # bounded_rrf pointers are unchanged); explicit --max-subspans N / --moments opt back in.
        # `_CHUNK_CONFIG_DEFAULTS` (what an existing index without explicit keys inherits) is unchanged.
        return {"max_subspans": 1 if ms is None else ms,
                "max_bytes": _CHUNK_CONFIG_DEFAULTS["max_bytes"] if mb is None else mb,
                "enable_moments": False if moments_opt is None else moments_opt,
                "batch_size": bs, "fast_cpu": False}
    if str(meta.get("encoder_id", "")).startswith("onnx:") and not onnx:
        raise SystemExit("Existing index was built with the ONNX encoder: pass --onnx-model (fail-closed)")
    have = {k: meta.get(k, _CHUNK_CONFIG_DEFAULTS[k]) for k in ("max_subspans", "max_bytes")}
    have["enable_moments"] = meta.get("enable_moments", True)
    for flag, want, key in (("--max-subspans", ms, "max_subspans"), ("--max-bytes", mb, "max_bytes")):
        if want is not None and want != have[key]:
            raise SystemExit(f"{flag} {want} conflicts with the existing index ({key}={have[key]!r}); "
                             "rebuild the index to change it (fail-closed)")
    if moments_opt is not None and moments_opt != have["enable_moments"]:
        flag = "--moments" if moments_opt else "--no-moments"
        raise SystemExit(f"{flag} conflicts with the existing index (enable_moments={have['enable_moments']!r}); "
                         "rebuild the index to change it (fail-closed)")
    if fast and ({k: have[k] for k in _FAST_CPU_STRUCTURE} != {k: _FAST_CPU[k] for k in _FAST_CPU_STRUCTURE}
                 or manifest_dense_storage(meta) != _FAST_CPU["dense_storage"]):
        have_preset = {**have, "dense_storage": manifest_dense_storage(meta)}
        want_preset = {k: _FAST_CPU[k] for k in (*_FAST_CPU_STRUCTURE, "dense_storage")}
        raise SystemExit(
            f"--fast-cpu: the existing index ({have_preset}) does not match the fast preset ({want_preset}); "
            "rebuild it with --fast-cpu or omit --fast-cpu to keep its existing segmentation (fail-closed)"
        )
    return {**have, "batch_size": bs, "fast_cpu": fast}


def _runtime_batch_size(enc: Encoder, settings: dict[str, Any]) -> int | None:
    """Apply the runtime ONNX batch size (None = untouched encoder default); SystemExit before any scan.

    `--fast-cpu` (batch size 1) additionally loads the model and requires it to pass the singleton
    determinism check, so a corrupt / unloadable artifact or a non-deterministic one (which could never
    reuse) fails closed before the corpus is scanned. Without `--fast-cpu` any valid size is applied;
    reuse is then gated by the fingerprint itself (off above 1)."""
    bs, fast = settings["batch_size"], settings["fast_cpu"]
    if bs is None and not fast:
        return None
    if type(enc) is not OnnxCpuEncoder:
        raise SystemExit("--batch-size / --fast-cpu require the ONNX CPU encoder (fail-closed)")
    enc.set_batch_size(bs)
    if fast:
        try:
            deterministic = enc.supports_singleton_reuse()
        except (OSError, ValueError, RuntimeError) as exc:
            raise SystemExit(f"--fast-cpu: failed to load the ONNX model: {exc} (fail-closed)") from exc
        if not deterministic:
            raise SystemExit("--fast-cpu: the ONNX model failed the batch-size-1 determinism check, so its "
                             "vectors can never be reused (fail-closed)")
    return bs


@contextlib.contextmanager
def _cli_maintain_lock(index: Path, timeout_s: float = 120.0):
    """Serialize CLI maintain cycles (load -> revoke -> save) without colliding with `.atlas-save.lock`."""
    key = os.path.normcase(str(index.resolve()))
    with _CLI_LOCKS_GUARD:
        tlock = _CLI_LOCKS.setdefault(key, threading.Lock())
    deadline = time.monotonic() + max(float(timeout_s), 0.0)
    if not tlock.acquire(timeout=max(float(timeout_s), 0.0)):
        raise SystemExit(f"Another CLI maintain is already running for {index}")
    try:
        fd = os.open(str(index / ".atlas-cli-maintain.lock"), os.O_RDWR | os.O_CREAT, 0o644)
        try:
            while not _try_os_lock(fd):
                if time.monotonic() >= deadline:
                    raise SystemExit(f"Timed out waiting for CLI maintain lock on {index}")
                time.sleep(0.02)
            try:
                yield
            finally:
                _os_unlock(fd)
        finally:
            os.close(fd)
    finally:
        tlock.release()


def _encoder(
    index: Path, name: str, onnx_model: Path | None = None, dim: int | None = None, *, meta: Any = _UNPINNED,
) -> Encoder:
    """Existing index: restore and strictly verify its exact encoder_id (the centralized read-side
    rule). New index: bge, nomic, qwen, harrier or hashing, at `dim` or the encoder's default (native
    384 for BGE incl. ONNX, harrier native, else 256). `onnx_model` selects the torch-free BGE ONNX CPU
    encoder (BGE only, fail-closed); everything else is pinned to `device="cpu"`. `meta` is the caller's
    generation-pinned parsed manifest (None = pinned as a new index): no second manifest read."""
    if onnx_model is not None and name not in ("auto", "bge"):
        raise SystemExit(f"--onnx-model serves BGE only; cannot combine with --encoder {name}.")
    manifest = index / "manifest.json"
    if meta is _UNPINNED:
        try:
            meta = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else None
        except (OSError, ValueError) as exc:
            raise SystemExit(f"Malformed atlas manifest at {manifest}: {exc}") from exc
    if meta is not None:
        try:
            if not isinstance(meta, dict) or "dim" not in meta:
                raise ValueError("manifest missing required 'dim'")
            onnx_kw = {} if onnx_model is None else {"onnx_model": Path(onnx_model)}
            enc = _infer_encoder_from_manifest(
                index, None if name == "auto" else _ENCODERS.get(name, name), device="cpu", meta=meta, **onnx_kw,
            )
            want_id = str(meta.get("encoder_id", ""))
            if want_id:
                try:
                    validate_encoder_for_snapshot(want_id, None, enc)
                except ValueError as exc:
                    raise SystemExit(
                        f"Encoder revision mismatch: manifest requires {want_id!r}, local cache resolved "
                        f"{enc.model_id!r} ({exc})."
                    ) from exc
            return enc
        except SystemExit:
            raise
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise SystemExit(f"Malformed atlas manifest at {manifest}: {exc}") from exc
    if onnx_model is not None:
        try:
            return _onnx_encoder(Path(onnx_model), default_build_dim("onnx") if dim is None else int(dim), None)
        except OSError as exc:
            raise SystemExit(f"--onnx-model: {exc} (fail-closed)") from exc
    resolved = _auto_encoder_name() if name == "auto" else _ENCODERS.get(name, name)
    if resolved == "harrier" and dim is None:  # pinned to its native width; never the 256-d default
        return _make_encoder(resolved, dim=HARRIER_NATIVE_DIM, device="cpu")
    return _make_encoder(resolved, dim=default_build_dim(resolved) if dim is None else int(dim), device="cpu")


def _pin_index_settings(
    index: Path, args: argparse.Namespace,
) -> tuple[bytes | None, dict[str, Any] | None, dict[str, Any]]:
    """`(pinned manifest bytes, parsed manifest, resolved maintain settings)` of an existing index
    (`(None, None, settings)` for a new one), parsed exactly once. A malformed manifest, an invalid
    persisted chunk / moments setting, an explicit `--dense-storage` / `--dim` that conflicts with the
    index, and every invalid `maintain` setting combination (`_maintain_settings`) fail closed HERE:
    before any lockfile, scan or encoder load."""
    if getattr(args, "onnx_model", None) is not None and (index / SALIENT_FILE).exists():
        raise SystemExit(f"--onnx-model cannot maintain the existing {SALIENT_FILE} bank (fail-closed)")
    raw = _read_manifest_bytes(index / "manifest.json")
    if raw is None:
        return None, None, _maintain_settings(args, None)
    try:
        meta = json.loads(raw.decode("utf-8"))
        if not isinstance(meta, dict) or "dim" not in meta:
            raise ValueError("manifest missing required 'dim'")
        # The persisted structure every later maintain inherits: the same validator load() applies
        # (legacy manifests omitting a key get the historical default), so `max_subspans: true` or an
        # out-of-range overlap never reaches the explicit-flag comparisons or a scan.
        _check_chunk_config(*(meta.get(k, v) for k, v in _CHUNK_CONFIG_DEFAULTS.items()))
        if "enable_moments" in meta and not isinstance(meta["enable_moments"], bool):
            raise ValueError(f"enable_moments must be a bool (got {meta['enable_moments']!r})")
    except (ValueError, TypeError) as exc:
        raise SystemExit(f"Malformed atlas manifest at {index / 'manifest.json'}: {exc} (fail-closed)") from exc
    want = getattr(args, "dense_storage", None)
    have = manifest_dense_storage(meta)
    if want is not None and want != have:
        raise SystemExit(
            f"--dense-storage {want} conflicts with the existing index ({have}); rebuild the index to change it "
            "(fail-closed)"
        )
    dim = getattr(args, "dim", None)
    if dim is not None and dim != meta["dim"]:
        raise SystemExit(f"--dim {dim} conflicts with the existing index (dim={meta['dim']!r}) (fail-closed)")
    return raw, meta, _maintain_settings(args, meta)


def _is_qwen(enc: Encoder) -> bool:
    return enc.model_id.lower().startswith("qwen3-embedding")


def _check_salient_encoder_supported(enc: Encoder) -> None:
    """Reject transformer encoders unsupported by --salient before mutating or saving the Atlas."""
    mid = enc.model_id.lower()
    if _is_qwen(enc):
        raise SystemExit("--salient does not support the qwen encoder (fail-closed)")
    if isinstance(enc, OnnxCpuEncoder) or mid.startswith("onnx:"):
        raise SystemExit("--salient does not support the ONNX encoder (fail-closed)")
    if "harrier" in mid:
        raise SystemExit("--salient does not support the harrier encoder (fail-closed)")


def _token_encoder_for(enc: Encoder) -> LocalTokenStateEncoder:
    """Offline token-state encoder from the same local model family as the Tier-0 encoder."""
    mid = enc.model_id.lower()
    common = {"max_length": 512, "batch_size": 16, "device": "cpu", "l0_alpha": 0.25}
    if _is_qwen(enc):
        raise SystemExit("--salient does not support the qwen encoder (fail-closed)")
    if "bge" in mid:
        snap, kw = discover_default_bge_snapshot(), {"pooling": "cls", "doc_prefix": "",
                                                     "query_prefix": BGE_QUERY_PREFIX}
    elif "nomic" in mid:
        snap, kw = discover_default_nomic_snapshot(), {"pooling": "mean", "doc_prefix": "search_document: ",
                                                       "query_prefix": "search_query: ", "trust_remote_code": True}
    else:
        raise SystemExit("--salient requires a transformer encoder (bge or nomic), not hashing")
    if snap is None:
        raise SystemExit(f"--salient: local snapshot for {enc.model_id!r} not found in HF cache")
    return LocalTokenStateEncoder(snap, **kw, **common)


def _close(tok_enc: Any) -> None:
    close = getattr(tok_enc, "close", None)
    if callable(close):
        close()


def _load_bank(path: Path, *, allow_stale: bool = False) -> SalientBank | None:
    """The bank at `path`; a pre-custody bank is None when `allow_stale` (maintain rebuilds it), else fails closed."""
    try:
        return SalientBank.load(path)
    except StaleSalientBankError as exc:
        if allow_stale:
            return None
        raise SystemExit(f"Failed to load salient bank at {path}: {exc}; rerun `maintain --salient` "
                         "(fail-closed)") from exc
    except _BANK_ERRORS as exc:
        raise SystemExit(f"Failed to load salient bank at {path}: {exc} (fail-closed)") from exc


def _scan_corpus(
    corpus: Path, exclude_dirs: tuple[Path, ...], *, scan_stats: dict[str, Any] | None = None,
    include_containers: bool = False, skip_unchanged_sha256: dict[str, str] | None = None,
    unchanged_out: list[str] | None = None, scan_opts: dict[str, Any] | None = None,
) -> tuple[list[tuple[str, bytes]], list[str], set[str], list[str]]:
    """`scan_directory_sources` with `exclude_dirs` pruned BEFORE any file bytes are read.
    Returns `(sources, empty_ids, excluded_ids, read_errors)`: bytes are actually read, so a
    0-byte file is observed (never inferred from `st_size`). Callers abort on any read error,
    so every active source absent from the read, empty, and unchanged lists (deleted, oversized,
    binary, symlinked, excluded) is retired. `unchanged_out` receives sources whose manifest SHA
    matched during a streaming scan; their bytes are not retained. `scan_stats` is forwarded to the scanner
    (diagnostic counts only); `include_containers` admits `.pdf` / `.docx` as container sources;
    `scan_opts` holds the scan-flag keywords (`scan_options`)."""
    scan = scan_directory_sources(
        str(corpus), max_file_bytes=_MAX_FILE_BYTES, ignore_dirs=_SKIP_DIRS,
        exclude_paths=tuple(str(p) for p in exclude_dirs), scan_stats=scan_stats,
        include_containers=include_containers, skip_unchanged_sha256=skip_unchanged_sha256, **(scan_opts or {}),
    )
    if unchanged_out is not None:
        unchanged_out.extend(scan.unchanged)
    return scan.sources, scan.empty, set(scan.excluded), [f"{sid}: {msg}" for sid, msg in scan.errors]


def _maintain(args: argparse.Namespace) -> dict[str, Any]:
    corpus, index = Path(args.corpus_dir).resolve(), Path(args.index).resolve()
    if not corpus.is_dir():
        raise SystemExit(f"corpus_dir {corpus} is not a directory")
    if index == corpus or corpus.is_relative_to(index):
        raise SystemExit(f"--index ({index}) must not equal or contain corpus_dir ({corpus})")
    scan_opts = scan_options(args)
    _pin_index_settings(index, args)  # fast fail: before the lockfile is created or anything is scanned
    index.mkdir(parents=True, exist_ok=True)
    with _cli_maintain_lock(index):
        # Authoritative pin under the lock: a maintain that waited sees the holder's publication and
        # re-checks its explicit settings against THAT generation (never a stale pre-lock read).
        pinned_raw, pinned_meta, settings = _pin_index_settings(index, args)
        enc = _encoder(index, args.encoder, getattr(args, "onnx_model", None), getattr(args, "dim", None),
                       meta=pinned_meta)
        if pinned_meta is not None:
            try:  # write-side custody before any scan/encode (e.g. a read-only legacy ONNX attach)
                validate_encoder_for_snapshot(pinned_meta.get("encoder_id"), pinned_meta.get("dim"), enc,
                                              for_write=True)
            except ValueError as exc:
                raise SystemExit(f"maintain: {exc}") from exc
        # Runtime-only, fresh and restored ONNX encoders alike; --fast-cpu verifies the artifact pre-scan.
        _runtime_batch_size(enc, settings)
        salient_path = index / SALIENT_FILE
        if _is_qwen(enc) and (args.salient or salient_path.exists()):
            raise SystemExit("Qwen atlases do not support --salient or an existing salient bank (fail-closed).")
        existing_bank = _load_bank(salient_path, allow_stale=True) if salient_path.exists() else None
        # A pre-custody bank on disk is never reused: it is rebuilt (redacted, withheld-filtered) below.
        keep_salient = bool(args.salient or salient_path.exists())
        manifest_exists = pinned_meta is not None  # the generation pinned under the lock (no re-read)
        default_kv = _default_kv_dir(index)
        # The attachment is pinned ONCE, before scanning: every later use takes the pinned canonical path
        # and `before_commit` re-checks it under the writer lock, so a bank attached, relinked or lost
        # meanwhile aborts the commit instead of silently missing this maintain's revocations.
        kv_pinned = _resolve_kv_dir(index, None).resolve()
        kv_store = open_expected_bank(index, None, kv_pinned, create=False)
        try:
            pinned_bank = None if kv_store is None else _bank_identity(kv_store)
        except _Tier1AttachmentChanged as exc:
            raise SystemExit(f"maintain: {exc}") from exc
        excludes = _unique_paths((index, kv_pinned, default_kv.resolve()))
        # A fresh index defaults on, except with --salient (its token-state bank has no derived support).
        policy, policy_origin = resolve_container_policy(
            getattr(args, "containers", None), pinned_meta, fresh_default=not getattr(args, "salient", False),
        )
        if policy and pinned_meta is not None and pinned_meta.get("tokenizer_version") != 3:
            raise SystemExit("maintain: --containers requires a tokenizer-v3 index (fail-closed)")
        scan_stats: dict[str, Any] = {}
        unchanged_ids: list[str] = []
        prior_container_policy = bool((pinned_meta or {}).get("include_containers", False))
        policy_changed_before_scan = pinned_meta is not None and policy != prior_container_policy
        # The pinned manifest is enough to stream-hash known unchanged files before loading dense
        # snapshot columns. Keep full bytes when a salient bank may need them or when the source
        # representation is changing; only byte-identical entries with the same extraction variant
        # may be omitted from memory by the scanner.
        skip_sha = (
            None if (pinned_meta is None or policy_changed_before_scan or keep_salient)
            else _census_skip_sha256(pinned_meta, include_containers=policy)
        )
        try:
            sources, empty_ids, excluded_ids, read_errors = _scan_corpus(
                corpus, excludes, scan_stats=scan_stats, include_containers=policy,
                skip_unchanged_sha256=skip_sha, unchanged_out=unchanged_ids, scan_opts=scan_opts,
            )
        except IgnorePolicyError as exc:
            raise SystemExit(f"Refusing maintain: {exc}") from exc
        try:
            sources = unique_sources(sources, what="corpus scan")
        except ValueError as exc:
            raise SystemExit(f"Refusing maintain: {exc}") from exc
        if read_errors:
            raise SystemExit(
                f"Refusing maintain: {len(read_errors)} file(s) failed to read (e.g. {read_errors[0]}); "
                "not treating unreadable files as deletions."
            )
        if manifest_exists:
            try:
                atlas = Atlas.load(index, enc, kv_store=kv_store)
                verify_snapshot_encoder(atlas.snapshot, enc)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                raise SystemExit(f"Failed to load atlas at {index}: {exc}") from exc
            # The loaded generation (whose CAS token save() publishes against) must be the pinned one
            # the dim / dense-storage settings were checked on.
            if pinned_raw is None or atlas.snapshot._loaded_manifest_sha256 != hashlib.sha256(pinned_raw).hexdigest():
                raise SystemExit(f"maintain: {index} changed concurrently; retry")
        else:
            # The resolved structure is persisted on the snapshot; every later maintain inherits it.
            fresh = AtlasSnapshot(
                dim=enc.dim, encoder_id=enc.model_id, dense_storage=getattr(args, "dense_storage", None) or "fp32",
                max_subspans=settings["max_subspans"], max_bytes=settings["max_bytes"],
                enable_moments=settings["enable_moments"], include_containers=policy,
            )
            # First publication CAS: save() refuses if a peer (e.g. `build`, which does not take the
            # CLI maintenance lock) creates the manifest after the absence observed above.
            fresh.__dict__.setdefault("_disk_bases", {})[_disk_key(index)] = _ABSENT_MANIFEST_TOKEN
            atlas = Atlas(fresh, enc)
        snap = atlas.snapshot
        if keep_salient:
            # Fail closed before mutating or saving the Atlas if the encoder does not support --salient.
            _check_salient_encoder_supported(enc)
            # The token-state bank re-tokenizes raw source bytes: no derived (container) support yet.
            # Judged on the POST-sync corpus: every container the scan admits under the policy (a
            # policy-off scan never returns one, so live derived sources are then withdrawn).
            if policy and any(container_kind(sid) for sid, _ in sources):
                raise SystemExit("--salient / an existing salient bank cannot cover .pdf/.docx container "
                                 "sources; rerun with --no-containers (fail-closed, nothing changed)")
        seen_ids = {sid for sid, _ in sources} | set(empty_ids) | set(unchanged_ids)
        # Full identity (variant + whole-file digest + active extractor spec), never a truncated version.
        changed = [
            (sid, data) for sid, data in sources
            if not source_unchanged(snap, sid, sha256_bytes(data), include_containers=policy)
        ]
        # Observed empty files: new, or previously non-empty (revokes units, keeps identity).
        empties = [
            sid for sid in empty_ids
            if snap.source_to_units.get(sid) or (snap.source_census.get(sid) or {}).get("byte_len") != 0
        ]
        # Diff against every active source (incl. empty ones); read_errors already aborted.
        gone = sorted(snap.active_source_ids() - seen_ids)
        report = None
        saved = False
        policy_changed = policy != snap.include_containers

        def before_commit(_token: str = "") -> None:  # under the Tier-0 writer lock, before any revocation or swap
            check_tier1_fence(index, None, kv_pinned, kv_store, expected_identity=pinned_bank)

        if changed or gone or empties or policy_changed:
            # Only a never-fitted epoch (fresh bootstrap / empty build) rotates on first ingest; an epoch
            # whose live rows were all withdrawn keeps its frozen center and restored moment anchors.
            first = snap._n_active == 0 and snap.epoch_unit_count == 0
            before = (snap.epoch_id, snap.data_version)

            try:
                report = atlas.maintain(
                    add_or_edit_sources=changed, withdraw_sources=gone, empty_sources=empties,
                    rotate_epoch=first and bool(changed), persist_dir=index, include_containers=policy,
                    before_commit=before_commit,
                )
            except _Tier1AttachmentChanged as exc:
                raise SystemExit(f"maintain: {exc}") from exc
            except SnapshotConflict as exc:
                raise SystemExit(f"maintain: {index} changed concurrently; retry ({exc})") from exc
            except ExtractorUnavailableError as exc:
                raise SystemExit(f"maintain: {exc}; an indexed container cannot be re-verified, so nothing "
                                 "was changed (install the extractor or rerun with --no-containers)") from exc
            saved = (report.epoch_id, report.data_version) != before
        if not saved and not manifest_exists:
            try:
                atlas.save(index, before_replace=before_commit)
            except _Tier1AttachmentChanged as exc:
                raise SystemExit(f"maintain: {exc}") from exc
            except SnapshotConflict as exc:
                raise SystemExit(f"maintain: {index} was created concurrently; retry ({exc})") from exc
            saved = True
        salient_info = None
        if keep_salient:
            salient_info = _sync_salient(atlas, dict(sources), enc, existing_bank, salient_path,
                                         force=bool(changed or gone or empties))
        out = {
            "index": str(index),
            "corpus": str(corpus),
            "encoder_id": enc.model_id,
            "sources_seen": len(sources) + len(unchanged_ids),
            "sources_unchanged": len(unchanged_ids),
            "sources_empty": len(empty_ids),
            "sources_added_or_edited": len(changed),
            "sources_withdrawn": len(gone),
            "include_containers": policy,
            "sources_skipped_oversized": int(scan_stats.get("oversized", 0)),
            "sources_skipped_binary": int(scan_stats.get("binary", 0)),
            "sources_excluded_total": len(excluded_ids),
            "sources_excluded_by_ext": dict(scan_stats.get("excluded_by_ext", {})),
            "saved": saved,
            "report": asdict(report) if report is not None else None,
            "tier1_revocation": atlas.last_tier1_revocation,
        }
        if salient_info is not None:
            out["salient"] = salient_info
        # --salient / a salient bank and pre-v3 indexes cannot take --containers: never recommend it there.
        hint = not keep_salient and (
            pinned_meta is None or pinned_meta.get("tokenizer_version") == 3)
        out.update(coverage_summary(atlas.snapshot, scan_stats, include_containers=policy,
                                    policy_origin=policy_origin, allow_containers_hint=hint))
        return out


def _sync_salient(atlas: Atlas, sources: dict[str, bytes], enc: Encoder, existing: SalientBank | None,
                  path: Path, *, force: bool) -> dict[str, Any]:
    """Incrementally sync U to the live snapshot and recompile G whenever anything may be stale.
    A no-op sync never loads the token-state transformer."""
    snap = atlas.snapshot
    # Withheld paths never enter the bank, so the no-op check compares against public units only.
    live_binds = {u: p.binding_sha256 for u, p in public_pointers(
        {int(u): snap._pointer_at(int(u)) for u in snap.active_ids}).items()}
    needs = (existing is None or force or existing.epoch_id != snap.epoch_id
             or (len(live_binds) > 0 and existing.r_slots == 0)
             or dict(zip(existing.unit_ids.tolist(), existing.bindings.tolist())) != live_binds
             or not existing.provenance_current(snap))  # unverified / stale redaction provenance never skips sync
    if not needs:
        assert existing is not None
        mid, bid = enc.model_id.lower(), existing.model_id.lower()
        if any(f in mid and f not in bid for f in ("bge", "nomic")):
            raise SystemExit(f"Salient bank model {existing.model_id!r} is not from the {enc.model_id!r} family "
                             "(fail-closed)")
        return {"path": str(path), "saved": False, "r_slots": existing.r_slots, "sync": None}
    tok_enc = _token_encoder_for(enc)
    try:
        if existing is not None and existing.model_id != tok_enc.model_id:
            raise SystemExit(f"Salient bank model {existing.model_id!r} != token encoder {tok_enc.model_id!r} "
                             "(fail-closed)")
        bank, rep = SalientBank.sync_from_snapshot(snap, sources, tok_enc, existing=existing,
                                                   k_slots=16, df_max_frac=0.15)
        if len(bank) > 0:
            bank = bank.compile_world_state(r_slots=8, local_window=24)
        bank.save(path)
        return {"path": str(path), "saved": True, "r_slots": bank.r_slots, "sync": rep}
    finally:
        _close(tok_enc)


def _impact_options(path: str | None, follow: str | None, salient: bool) -> dict[str, Any]:
    if path is None and follow is None:
        return {}
    if salient:
        raise SystemExit("--salient rerank does not apply receipt suppression. Omit --opened-json and --follow-id.")
    if path is None:
        raise SystemExit("--follow-id requires --opened-json")

    def unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("duplicate receipt key")
        return obj

    try:
        opened = normalize_json_opened_receipts(
            json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=unique_keys),
            coerce_whole_floats=False,
            allow_null_unit_id=True,
        )
    except (OSError, ValueError, RecursionError):
        raise SystemExit("Invalid --opened-json. Expected a UTF-8 JSON array of complete receipts.") from None
    extra = {"opened": opened}
    if follow is None:
        return extra
    prefix, sep, value = follow.partition(":")
    if sep and prefix == "index":
        if not value.isascii() or not value.isdecimal():
            raise SystemExit("Invalid --follow-id index")
        try:
            index = int(value)
        except ValueError:
            raise SystemExit("Invalid --follow-id index") from None
        if index >= len(opened):
            raise SystemExit("--follow-id index outside opened")
        extra["follow_id"] = index
    elif sep and prefix in ("source", "sha"):
        def field(r: dict[str, Any]) -> Any:
            if prefix == "source":
                return r["source_id"]
            return r["derived_span_sha256"] if is_derived_receipt_mapping(r) else r["sha256"]
        matches = [i for i, r in enumerate(opened) if field(r) == value]
        if len(matches) != 1:
            raise SystemExit("--follow-id must match exactly one opened receipt")
        # A derived receipt is selected by the engine's string semantics, which refuse a digest repeated
        # on several pages / paragraphs of the source (never silently resolved to one receipt index).
        extra["follow_id"] = value if is_derived_receipt_mapping(opened[matches[0]]) else matches[0]
    else:
        extra["follow_id"] = follow
    return extra


def _receipt_binding(res: Any, pointers: Any, *states: Any) -> dict[str, str]:
    """Accepted-generation identity every emitted pointer must be merged with to become a bound receipt.

    `states` are the publication payloads captured around the read. Pointers that match none of them fail
    closed; an answer without pointers (empty or fenced) carries no usable binding."""
    from atlas.mcp_orient import _accepted_identity, _is_unbound

    identity = _accepted_identity(res, *states)
    if _is_unbound(res, identity, *states) or (pointers and not identity):
        raise SystemExit("Atlas changed during orientation and its receipts cannot be bound to one accepted "
                         "snapshot; retry (fail-closed).")
    return identity if pointers else {}


def _orient(args: argparse.Namespace) -> dict[str, Any] | str:
    impact = _impact_options(getattr(args, "opened_json", None), getattr(args, "follow_id", None), args.salient)
    if int(args.k) < 1:
        raise SystemExit("--k must be >= 1")
    if int(args.max_per_source) < 0:
        raise SystemExit("--max-per-source must be >= 0 (0 = uncapped)")
    cap = int(args.max_per_source) or None
    if args.sig_2hop and args.salient:
        raise SystemExit("Cannot combine --sig-2hop and --salient")
    flags = {k: bool(getattr(args, k, False))
             for k in ("evidence_set", "hybrid_bm25", "folder_diversity", "tail_lift", "bounded_rrf")}
    raw_fusion = getattr(args, "fusion_mode", None)
    if args.salient and (any(flags.values()) or raw_fusion):
        raise SystemExit("--evidence-set / --hybrid-bm25 / --folder-diversity / --fusion-mode / --tail-lift / "
                         "--bounded-rrf cannot combine with --salient (fail-closed)")
    try:
        enc_name, fusion, evidence, hybrid, folder = _normalize_orient_options(
            encoder=args.encoder, fusion_mode=raw_fusion, sig_2hop=bool(args.sig_2hop), **flags,
        )
    except ValueError as exc:
        raise SystemExit(f"{exc} (fail-closed)") from None
    index = Path(args.index)
    if not (index / "manifest.json").exists():
        raise SystemExit(f"No atlas at {index}; run `maintain <corpus_dir> --index {index}` first")
    salient_path = index / SALIENT_FILE
    enc = _encoder(index, enc_name, getattr(args, "onnx_model", None))
    if args.salient and _is_qwen(enc):
        raise SystemExit("Qwen atlases do not support --salient (fail-closed).")
    if args.salient and not salient_path.exists():
        raise SystemExit(f"No {SALIENT_FILE} at {index}; run `maintain <corpus_dir> --index {index} --salient` first")
    bank = _load_bank(salient_path) if args.salient else None
    try:
        atlas = Atlas.load(index, enc)
        verify_snapshot_encoder(atlas.snapshot, enc)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise SystemExit(f"Failed to load atlas at {index}: {exc}") from exc
    if bank is None:
        # New modifiers are passed only when set: the unmodified CLI path keeps its legacy call exactly.
        extra: dict[str, Any] = {}
        if hybrid:
            extra["hybrid_bm25"] = True
        if folder:
            extra["folder_diversity"] = True
        if evidence:  # mcp_orient parity: seeds never fewer than the pointer budget
            extra.update(evidence_set=True, n_seeds=max(8, int(args.k)))
        if fusion != "rrf":
            extra["fusion_mode"] = fusion
        before = atlas.head().payload
        try:
            res = atlas.orient(
                args.query, k=args.k, sig_2hop=args.sig_2hop, hop2_quota=min(3, max(args.k, 0)),
                max_per_source=cap, **extra, **impact,
            )
        except ValueError:
            if impact:
                raise SystemExit("Invalid --opened-json receipt binding or --follow-id") from None
            raise
        if args.json:
            return res.to_dict() | {"receipt_binding": _receipt_binding(
                res, res.pointers, before, atlas.head().payload)}
        text, rows = res.orientation_text, zip(res.pointers, res.pointer_roles, res.pointer_scores)
    else:
        tok_enc = _token_encoder_for(enc)
        try:
            if tok_enc.model_id != bank.model_id:
                raise SystemExit(f"Salient bank model {bank.model_id!r} != token encoder {tok_enc.model_id!r} "
                                 "(fail-closed)")
            state = atlas.head().payload
            # Withheld paths are never scored or returned (the bank holds none: G stays unfenced).
            ptr_map = public_pointers({int(u): state.pointers[int(u)] for u in state.active_ids})
            active = {u: p.binding_sha256 for u, p in ptr_map.items()}
            # Serving enforces the same redaction provenance invariant as maintenance: every bank row of a live
            # unit must carry the live span digest and the snapshot's census whole-file digest, else fail closed.
            census = getattr(atlas.snapshot, "source_census", None) or {}
            if bank.has_unverified_rows(ptr_map, census):
                raise SystemExit("Salient bank provenance is unverified or stale; re-run `maintain --salient` "
                                 "(fail-closed).")
            h1 = atlas.orient(args.query, k=args.k, n_seeds=args.k, steps=0, transport_quota=0,
                              empty_seed_floor=0.0, max_per_source=cap)
            sal = bank.score_one_pass(args.query, tok_enc, active, use_world_state=True, g_weight=0.35,
                                      expected_epoch_id=int(state.epoch_id),
                                      expected_provenance=expected_provenance_map(ptr_map, census))
        finally:
            _close(tok_enc)
        ptrs, roles, scores, added = merge_salient_hop2(
            h1, sal, ptr_map, k=args.k, hop2_quota=min(3, max(args.k, 0)), max_per_source=cap
        )
        text = h1.orientation_text + (f" [+{added} salient G hop-2]" if added > 0 else "")
        if args.json:
            d = h1.to_dict()
            # Merged pointers come from `state`, so only that captured pin may bind them.
            d["receipt_binding"] = _receipt_binding(h1, ptrs, state)
            d["orientation_text"] = text
            d["pointers"] = [p.to_dict() | {"epoch_id": d["epoch_id"], "data_version": d["data_version"]} for p in ptrs]
            d["pointer_roles"] = list(roles)
            d["pointer_scores"] = [round(float(s), 6) for s in scores]
            if tuple(ptrs) != h1.pointers:
                # Salient merging changes ordinal positions; never attribute another pointer's diagnostics.
                for name in (
                    "pointer_terms", "pointer_dup_counts", "sibling_sources", "pointer_matched_terms",
                    "pointer_other_spans", "pointer_hot_bands", "pointer_indexed_lines", "pointer_lanes",
                    "pointer_q_overlap", "pointer_obs", "pointer_edited_lines", "pointer_delta_status", "pointer_adds",
                ):
                    d.pop(name, None)
            d["salient"] = {"r_slots": bank.r_slots, "g_fenced": bool(sal["g_fenced"]), "hop2_added": int(added),
                            "n_admitted": int(sal["n_admitted"]), "n_excluded": int(sal["n_excluded"]),
                            "elapsed_ms": sal["elapsed_ms"]}
            return d
        rows = zip(ptrs, roles, scores)
    lines = [text]
    for p, role, score in rows:
        if p.kind == "derived":
            lines.append(
                f"[{role}] {score:.3f} {p.source_id} [{p.locator}] "
                f"utf8=[{p.utf8_start}:{p.utf8_end}] sha={p.derived_span_sha256[:12]}"
            )
        else:
            lines.append(
                f"[{role}] {score:.3f} {p.source_id}:L{p.line_start}-L{p.line_end} "
                f"bytes=[{p.byte_start}:{p.byte_end}] sha={p.sha256[:12]}"
            )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m atlas.cli", description="Latent Atlas: maintain + orient")
    sub = parser.add_subparsers(dest="cmd", required=True)
    enc_kw = {"choices": ("auto", *_ENCODERS), "default": "auto"}
    sal_help = f"Keep/use the persistent salient world-state bank ({SALIENT_FILE})"
    onnx_help = "torch-free BGE ONNX CPU encoder (.onnx export; BGE manifests only)"

    p_m = sub.add_parser("maintain", help="Build or incrementally update the persistent snapshot")
    p_m.add_argument("corpus_dir")
    p_m.add_argument("--index", required=True, help="Atlas snapshot directory")
    p_m.add_argument("--encoder", **enc_kw)
    p_m.add_argument("--onnx-model", type=Path, default=None, help=onnx_help)
    p_m.add_argument("--salient", action="store_true", default=False, help=sal_help)
    p_m.add_argument("--containers", action=argparse.BooleanOptionalAction, default=None,
                     help="index .pdf/.docx as derived container sources (default: the index's persisted "
                          "policy; a fresh index: on, unless --salient)")
    add_scan_flags(p_m)
    p_m.add_argument("--dim", type=int, default=None,
                     help="routing width for a NEW index (default: 384 for bge/--onnx-model, else 256)")
    p_m.add_argument("--dense-storage", choices=DENSE_STORAGE_MODES, default=None,
                     help="dense columns for a NEW index (default fp32); an existing index keeps its own")
    p_m.add_argument("--max-subspans", type=int, default=None,
                     help="sub-span vectors per unit for a NEW index (>= 1, default 1); an existing index keeps its own")
    p_m.add_argument("--max-bytes", type=int, default=None,
                     help="max chunk bytes for a NEW index (>= 300, default 1024); an existing index keeps its own")
    moments = p_m.add_mutually_exclusive_group()
    moments.add_argument("--moments", dest="moments", action="store_const", const=True, default=None,
                         help="build a NEW index with the moment forest (default off); an existing index keeps its own")
    moments.add_argument("--no-moments", dest="moments", action="store_const", const=False,
                         help="build a NEW index without the moment forest (the fresh default); an existing index "
                              "keeps its own")
    p_m.add_argument("--batch-size", type=int, default=None,
                     help=f"ONNX mini-batch size (1..{ONNX_MAX_BATCH}; requires --onnx-model; runtime-only)")
    p_m.add_argument("--fast-cpu", action="store_true", default=False,
                     help="consumer-CPU ONNX preset for a NEW index (requires --onnx-model): --max-subspans 1 "
                          "--max-bytes 1024 --no-moments --dense-storage fp32 --batch-size 1 (the only ONNX "
                          "batch size with exact vector reuse)")

    p_o = sub.add_parser("orient", help="Orient a question over the snapshot (no raw reads)")
    p_o.add_argument("query")
    p_o.add_argument("--index", required=True, help="Atlas snapshot directory")
    p_o.add_argument("--k", type=int, default=10)
    p_o.add_argument(
        "--max-per-source",
        type=int,
        default=2,
        help="Soft per-source cap; may exceed to fill k when fewer distinct sources exist (0 = uncapped)",
    )
    p_o.add_argument("--sig-2hop", action=argparse.BooleanOptionalAction, default=False)
    p_o.add_argument("--encoder", **enc_kw)
    p_o.add_argument("--onnx-model", type=Path, default=None, help=onnx_help)
    p_o.add_argument("--json", action="store_true")
    p_o.add_argument("--opened-json", metavar="PATH", help="UTF-8 JSON array of verified opened receipts")
    p_o.add_argument("--follow-id", help="index:N (zero-based), source:ID, sha:HEX, or exact source ID/SHA")
    p_o.add_argument("--salient", action="store_true", default=False, help=sal_help)
    p_o.add_argument("--evidence-set", action="store_true", default=False, help="multi-facet evidence-set selection")
    p_o.add_argument("--hybrid-bm25", action="store_true", default=False, help="fuse candidates with snapshot BM25")
    p_o.add_argument("--folder-diversity", action="store_true", default=False,
                     help="reserve at most one slot per qualified top-level folder")
    p_o.add_argument("--fusion-mode", choices=("rrf", "tail_lift", "bounded_rrf"), action="append", default=None,
                     help="evidence-set fusion (default rrf; tail_lift/bounded_rrf need --evidence-set --hybrid-bm25)")
    p_o.add_argument("--tail-lift", action="store_true", default=False,
                     help="= --evidence-set --hybrid-bm25 --folder-diversity --fusion-mode tail_lift")
    p_o.add_argument("--bounded-rrf", action="store_true", default=False,
                     help="= --evidence-set --hybrid-bm25 --folder-diversity --fusion-mode bounded_rrf")

    args = parser.parse_args(argv)
    if args.onnx_model is not None and args.salient:
        parser.error("--salient uses the torch token-state encoder; cannot combine with --onnx-model")
    out = _maintain(args) if args.cmd == "maintain" else _orient(args)
    if args.cmd == "maintain":
        emit_coverage_warnings(out)
    print(out if isinstance(out, str) else json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
