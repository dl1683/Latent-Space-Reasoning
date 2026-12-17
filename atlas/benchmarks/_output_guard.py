"""Fail-closed receipt-path guard shared by the benchmark runners (stdlib only, no import-time side effects).

A receipt path must be fresh (nothing at the leaf, not even a dangling symlink) and must never land in
the tracked `atlas/benchmarks/results/` directory through any alias: `..`, case, Windows `\\\\?\\`
extended-length prefixes, trailing spaces/dots, symlinks or junctions.
"""
from __future__ import annotations

import os
import stat
from pathlib import Path

TRACKED_RESULTS_DIR = (Path(__file__).resolve().parent / "results").resolve()


def _key(path: str | Path) -> str:
    """Lexical identity key: Windows alias prefixes and trailing spaces/dots stripped, case-folded."""
    s = os.fspath(path)
    if os.name == "nt":
        s = s.replace("/", "\\")
        if s[:8].upper() == "\\\\?\\UNC\\":
            s = "\\\\" + s[8:]
        elif s[:4] in ("\\\\?\\", "\\\\.\\"):
            s = s[4:]
        s = os.path.normpath("\\".join(p if p in (".", "..") else p.rstrip(" .") for p in s.split("\\")))
    return os.path.normcase(s).casefold()


def _within(path: str | Path, tracked_key: str) -> bool:
    k = _key(path)
    return k == tracked_key or k.startswith(tracked_key.rstrip(os.sep) + os.sep)


def _is_link_or_junction(path: Path) -> bool:
    if os.path.islink(path):
        return True
    isjunction = getattr(os.path, "isjunction", None)
    if isjunction is not None and isjunction(path):
        return True
    if os.name == "nt":
        try:
            st = os.lstat(path)
        except FileNotFoundError:
            return False
        except OSError as exc:
            raise ValueError(f"cannot inspect ancestor {path} (fail-closed): {exc}") from exc
        reparse_attr = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
        mount_tag = getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", 0xA0000003)
        return bool(getattr(st, "st_file_attributes", 0) & reparse_attr) or getattr(st, "st_reparse_tag", 0) == mount_tag
    return False


def fresh_untracked_output_path(raw_path: str | Path, *, tracked_dir: Path = TRACKED_RESULTS_DIR) -> Path:
    """Return the resolved output path, or raise ValueError if it exists or could alias `tracked_dir`."""
    raw_s = os.fspath(raw_path)
    if not raw_s.strip():
        raise ValueError("refusing empty output path (fail-closed)")
    raw = Path(os.path.expanduser(raw_s))
    if ".." in raw.parts:
        raise ValueError(f"refusing output path {raw}: parent traversal '..' is forbidden (fail-closed)")
    for anc in (raw, *raw.parents):
        if _is_link_or_junction(anc):
            raise ValueError(f"refusing output path {raw}: symlink/junction {anc} is forbidden (fail-closed)")
    if os.path.lexists(raw):
        raise ValueError(f"refusing output path {raw}: it already exists (fail-closed)")
    try:
        resolved = raw.resolve()
        tracked = Path(tracked_dir).resolve()
    except (OSError, ValueError, RuntimeError) as exc:
        raise ValueError(f"refusing output path {raw}: cannot resolve it (fail-closed): {exc}") from exc
    if os.path.lexists(resolved):
        raise ValueError(f"refusing output path {raw}: it resolves to existing {resolved} (fail-closed)")
    tracked_key, tracked_exists = _key(tracked), os.path.isdir(tracked)
    forbidden = f"refusing output path {raw}: tracked results directory {tracked} is forbidden (fail-closed)"
    for candidate in (raw, resolved):
        if _within(candidate, tracked_key):
            raise ValueError(forbidden)
        for anc in candidate.parents:  # leaf parent -> root
            if not os.path.lexists(anc):
                continue
            if not anc.is_dir() or os.path.isfile(anc):
                raise ValueError(f"refusing output path {raw}: ancestor {anc} is not a directory (fail-closed)")
            try:
                same = tracked_exists and os.path.samefile(anc, tracked)
            except OSError as exc:
                raise ValueError(f"refusing output path {raw}: cannot stat ancestor {anc} (fail-closed)") from exc
            if same or _within(anc, tracked_key):
                raise ValueError(forbidden)
    return resolved


def write_text_exclusive(raw_path: str | Path, text: str, *, tracked_dir: Path = TRACKED_RESULTS_DIR,
                         encoding: str = "utf-8") -> Path:
    """Exclusively create a fresh receipt, revalidating ancestry right before mkdir and before creation."""
    out = fresh_untracked_output_path(raw_path, tracked_dir=tracked_dir)
    out.parent.mkdir(parents=True, exist_ok=True)
    out = fresh_untracked_output_path(raw_path, tracked_dir=tracked_dir)
    with open(out, "x", encoding=encoding) as fh:  # exclusive create: never overwrite a receipt
        fh.write(text)
    return out
