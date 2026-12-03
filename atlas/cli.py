"""Lean dogfood CLI for the Latent Atlas: exactly two jobs.

  python -m atlas.cli maintain <corpus_dir> --index <atlas_dir> [--encoder auto|bge|hashing]
  python -m atlas.cli orient   "<query>"    --index <atlas_dir> [--k 10] [--sig-2hop] [--json]

`maintain` builds `<atlas_dir>` on first run, then re-ingests only edited/new files and retires
deleted ones. `orient` reads only the persisted snapshot (zero raw file reads, zero cloud
calls) and prints orientation text plus verified pointers the caller opens with its own tools.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
from typing import Any

from .__main__ import _default_kv_dir, _infer_encoder_from_manifest, _linked_kv_dir, _make_encoder
from .chunk import sha256_bytes
from .embed import Encoder, discover_default_bge_snapshot
from .engine import Atlas
from .kv_reader import KvBankStore
from .snapshot import _os_unlock, _try_os_lock
import contextlib
import threading
import time

_ENCODERS = {"bge": "bge", "hashing": "hash"}
_SKIP_DIRS = frozenset({".git", "__pycache__", "node_modules", ".venv", "venv", "data_local"})
_MAX_FILE_BYTES = 2 * 1024 * 1024
_CLI_LOCKS: dict[str, threading.Lock] = {}
_CLI_LOCKS_GUARD = threading.Lock()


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


def _encoder(index: Path, name: str) -> Encoder:
    """Existing index: restore and strictly verify its exact encoder_id. New index: bge or hashing."""
    manifest = index / "manifest.json"
    if manifest.exists():
        try:
            meta = json.loads(manifest.read_text(encoding="utf-8"))
            if not isinstance(meta, dict) or "dim" not in meta:
                raise ValueError("manifest missing required 'dim'")
            enc = _infer_encoder_from_manifest(index, None if name == "auto" else _ENCODERS[name])
            want_id = str(meta.get("encoder_id", ""))
            if want_id and enc.model_id != want_id:
                raise SystemExit(
                    f"Encoder revision mismatch: manifest requires {want_id!r}, local cache resolved {enc.model_id!r}."
                )
            return enc
        except SystemExit:
            raise
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise SystemExit(f"Malformed atlas manifest at {manifest}: {exc}") from exc
    if name == "auto":
        name = "bge" if discover_default_bge_snapshot() is not None else "hashing"
    return _make_encoder(_ENCODERS[name])


def _scan_corpus(
    corpus: Path, exclude_dirs: tuple[Path, ...]
) -> tuple[list[tuple[str, bytes]], set[str], set[str], list[str]]:
    """Scan `corpus` while pruning `exclude_dirs` BEFORE reading any file bytes.
    Returns `(sources, empty_ids, oversized_ids, read_errors)` so transient errors never trigger
    deletions, while files truncated to 0 bytes or grown past `_MAX_FILE_BYTES` are cleanly retired."""
    sources: list[tuple[str, bytes]] = []
    empty_ids: set[str] = set()
    oversized_ids: set[str] = set()
    errors: list[str] = []
    for dirpath, dirnames, filenames in os.walk(corpus, onerror=lambda exc: errors.append(str(exc))):
        cur = Path(dirpath).resolve()
        pruned = []
        for d in sorted(dirnames):
            if d in _SKIP_DIRS:
                continue
            cand = (cur / d).resolve()
            if any(cand == ex or cand.is_relative_to(ex) for ex in exclude_dirs):
                continue
            pruned.append(d)
        dirnames[:] = pruned
        for fn in sorted(filenames):
            fp = cur / fn
            if fp.is_symlink():
                continue
            rel = fp.relative_to(corpus).as_posix()
            try:
                sz = fp.stat().st_size
                if sz == 0:
                    empty_ids.add(rel)
                    continue
                if sz > _MAX_FILE_BYTES:
                    oversized_ids.add(rel)
                    continue
                sources.append((rel, fp.read_bytes()))
            except OSError as exc:
                errors.append(f"{rel}: {exc}")
    return sources, empty_ids, oversized_ids, errors


def _maintain(args: argparse.Namespace) -> dict[str, Any]:
    corpus, index = Path(args.corpus_dir).resolve(), Path(args.index).resolve()
    if not corpus.is_dir():
        raise SystemExit(f"corpus_dir {corpus} is not a directory")
    if index == corpus or corpus.is_relative_to(index):
        raise SystemExit(f"--index ({index}) must not equal or contain corpus_dir ({corpus})")
    index.mkdir(parents=True, exist_ok=True)
    with _cli_maintain_lock(index):
        enc = _encoder(index, args.encoder)
        manifest_exists = (index / "manifest.json").exists()
        linked_kv = _linked_kv_dir(index)
        default_kv = _default_kv_dir(index)
        kv_dir = linked_kv if linked_kv is not None else (default_kv if default_kv.exists() else None)
        kv_store: KvBankStore | None = None
        if kv_dir is not None:
            # Fail closed if a linked or default Tier-1 KV bank exists but is unavailable/corrupted
            try:
                kv_store = KvBankStore.open_existing(kv_dir)
            except Exception as exc:
                raise SystemExit(f"Linked Tier-1 KV bank at {kv_dir} is unavailable: {exc} (fail-closed)") from exc
        excludes = tuple(p.resolve() for p in (index, kv_dir, default_kv) if p is not None)
        sources, empty_ids, oversized_ids, read_errors = _scan_corpus(corpus, excludes)
        if read_errors:
            raise SystemExit(
                f"Refusing maintain: {len(read_errors)} file(s) failed to read (e.g. {read_errors[0]}); "
                "not treating unreadable files as deletions."
            )
        if manifest_exists:
            try:
                atlas = Atlas.load(index, enc, kv_store=kv_store)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                raise SystemExit(f"Failed to load atlas at {index}: {exc}") from exc
            snap = atlas.snapshot
            indexed = {
                sid: snap._pointer_at(uids[0]).source_version
                for sid, uids in snap.source_to_units.items() if uids
            }
        else:
            atlas, indexed = Atlas(encoder=enc), {}
        seen_ids = {sid for sid, _ in sources}
        changed = [(sid, data) for sid, data in sources if indexed.get(sid) != sha256_bytes(data)[:16]]
        gone = sorted(
            sid for sid in (set(indexed) - seen_ids)
            if sid in empty_ids or sid in oversized_ids or not (corpus / sid).exists()
        )
        report = None
        saved = False
        if changed or gone:
            first = atlas.snapshot._n_active == 0
            report = atlas.maintain(
                add_or_edit_sources=changed, withdraw_sources=gone, rotate_epoch=first and bool(changed)
            )
            atlas.save(index)
            saved = True
        elif not manifest_exists:
            atlas.save(index)
            saved = True
        return {
            "index": str(index),
            "corpus": str(corpus),
            "encoder_id": enc.model_id,
            "sources_seen": len(sources),
            "sources_added_or_edited": len(changed),
            "sources_withdrawn": len(gone),
            "sources_skipped_oversized": len(oversized_ids),
            "saved": saved,
            "report": asdict(report) if report is not None else None,
            "tier1_revocation": atlas.last_tier1_revocation,
        }


def _orient(args: argparse.Namespace) -> dict[str, Any] | str:
    if int(args.k) < 1:
        raise SystemExit("--k must be >= 1")
    index = Path(args.index)
    if not (index / "manifest.json").exists():
        raise SystemExit(f"No atlas at {index}; run `maintain <corpus_dir> --index {index}` first")
    try:
        atlas = Atlas.load(index, _encoder(index, args.encoder))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise SystemExit(f"Failed to load atlas at {index}: {exc}") from exc
    res = atlas.orient(
        args.query, k=args.k, sig_2hop=args.sig_2hop, hop2_quota=min(3, max(args.k, 0))
    )
    if args.json:
        return res.to_dict()
    lines = [res.orientation_text]
    for p, role, score in zip(res.pointers, res.pointer_roles, res.pointer_scores):
        lines.append(
            f"[{role}] {score:.3f} {p.source_id}:L{p.line_start}-L{p.line_end} "
            f"bytes=[{p.byte_start}:{p.byte_end}] sha={p.sha256[:12]}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m atlas.cli", description="Latent Atlas: maintain + orient")
    sub = parser.add_subparsers(dest="cmd", required=True)
    enc_kw = {"choices": ("auto", "bge", "hashing"), "default": "auto"}

    p_m = sub.add_parser("maintain", help="Build or incrementally update the persistent snapshot")
    p_m.add_argument("corpus_dir")
    p_m.add_argument("--index", required=True, help="Atlas snapshot directory")
    p_m.add_argument("--encoder", **enc_kw)

    p_o = sub.add_parser("orient", help="Orient a question over the snapshot (no raw reads)")
    p_o.add_argument("query")
    p_o.add_argument("--index", required=True, help="Atlas snapshot directory")
    p_o.add_argument("--k", type=int, default=10)
    p_o.add_argument("--sig-2hop", action=argparse.BooleanOptionalAction, default=False)
    p_o.add_argument("--encoder", **enc_kw)
    p_o.add_argument("--json", action="store_true")

    args = parser.parse_args(argv)
    out = _maintain(args) if args.cmd == "maintain" else _orient(args)
    print(out if isinstance(out, str) else json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
