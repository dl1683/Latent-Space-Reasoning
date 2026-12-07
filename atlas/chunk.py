"""Parser-free content-defined / anchored chunking for arbitrary byte/text inputs.

Zero domain regexes, zero ASTs, zero schema parsers. Operates identically across
prose, source code, personal logs, configs, and regulatory filings.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import re
from typing import Iterable

# Minimal domain-agnostic function-word stoplist for rare-term sparse signatures.
_STOPWORDS = frozenset(
    """
    a an the is are was were be been being of in to for on at by with from as or
    and that this these those it its he she they them his her their what which
    who whom whose when where why how do does did can could would should may
    might will shall into over under after before between during about against
    through not no nor but if then than so such also very just only more most
    have has had all any some each other more there here out up down off
    """.split()
)

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


@dataclass(frozen=True)
class RawUnit:
    """One parser-free byte span from a source document."""

    source_id: str
    source_version: str
    byte_start: int
    byte_end: int
    sha256: str
    text: str
    line_start: int = 0  # 1-indexed inclusive line span (0 = unknown)
    line_end: int = 0


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def tokenize_generic(text: str) -> list[str]:
    """Domain-agnostic lowercase alphanumeric/underscore tokenization."""
    return [w for w in _TOKEN_RE.findall(text.lower()) if len(w) > 2 and w not in _STOPWORDS]


def _find_split_point(data: bytes, start: int, target_end: int, min_end: int) -> int:
    """Find a stable content-defined boundary near target_end without domain parsers.

    Priority:
      1. Blank line (\\n\\n) in [min_end, target_end] (closest to target_end)
      2. Single newline (\\n) in [min_end, target_end]
      3. ASCII whitespace in [min_end, target_end]
      4. Rolling content hash anchor (Fowler-Noll-Vo mod 256 == 0) for unspaced blobs
      5. Hard UTF-8 character boundary at target_end
    """
    window = data[min_end:target_end]
    for sep in (b"\n\n", b"\r\n\r\n"):
        pos = window.rfind(sep)
        if pos != -1:
            return min_end + pos + len(sep)
    pos = window.rfind(b"\n")
    if pos != -1:
        return min_end + pos + 1
    for i in range(len(window) - 1, -1, -1):
        if window[i] in (32, 9):  # space or tab
            return min_end + i + 1
    # Content-defined rolling hash fallback for dense/unspaced text
    h = 2166136261
    best = -1
    for i, b in enumerate(window):
        h = ((h ^ b) * 16777619) & 0xFFFFFFFF
        if (h & 0xFF) == 0:
            best = min_end + i + 1
    if best != -1:
        return best
    # Ensure we do not split inside a multi-byte UTF-8 sequence
    end = target_end
    while end > min_end and (data[end] & 0xC0) == 0x80:
        end -= 1
    return end


def _line_end(line_start: int, span: bytes) -> int:
    """Inclusive 1-indexed last line of span; a trailing newline ends its own line."""
    nl = span.count(b"\n")
    return line_start + nl - (1 if nl > 0 and span.endswith(b"\n") else 0)


def chunk_bytes(
    source_id: str,
    data: bytes,
    *,
    source_version: str | None = None,
    min_bytes: int = 300,
    max_bytes: int = 1024,
    overlap_bytes: int = 0,
) -> list[RawUnit]:
    """Segment arbitrary raw bytes into anchored, verifiable byte-span units."""
    if min_bytes <= 0 or max_bytes < min_bytes:
        raise ValueError("require 0 < min_bytes <= max_bytes")
    if overlap_bytes < 0 or overlap_bytes >= min_bytes:
        raise ValueError("require 0 <= overlap_bytes < min_bytes")

    ver = source_version or sha256_bytes(data)[:16]
    n = len(data)
    if n == 0:
        return []
    if n <= max_bytes:
        return [
            RawUnit(
                source_id=source_id,
                source_version=ver,
                byte_start=0,
                byte_end=n,
                sha256=sha256_bytes(data),
                text=data.decode("utf-8", errors="replace"),
                line_start=1,
                line_end=_line_end(1, data),
            )
        ]

    units: list[RawUnit] = []
    start = 0
    line_base, line_pos = 1, 0  # running newline count avoids O(n^2) rescans
    while start < n:
        if n - start <= max_bytes:
            end = n
        else:
            min_end = min(start + min_bytes, n)
            target_end = min(start + max_bytes, n)
            end = _find_split_point(data, start, target_end, min_end)
            if end <= start:
                end = target_end
        span = data[start:end]
        line_base += data.count(b"\n", line_pos, start)
        line_pos = start
        units.append(
            RawUnit(
                source_id=source_id,
                source_version=ver,
                byte_start=start,
                byte_end=end,
                sha256=sha256_bytes(span),
                text=span.decode("utf-8", errors="replace"),
                line_start=line_base,
                line_end=_line_end(line_base, span),
            )
        )
        if end >= n:
            break
        nxt = max(start + 1, end - overlap_bytes) if overlap_bytes > 0 else end
        # Snap nxt forward to a clean UTF-8 boundary
        while nxt < n and (data[nxt] & 0xC0) == 0x80:
            nxt += 1
        start = nxt
    return units


def subspan_texts(text: str, max_subspans: int = 4) -> list[str]:
    """Split one unit into up to max_subspans generic sub-segments for multivector codes."""
    t = text.strip()
    if not t:
        return [""]
    if len(t) < 160 or max_subspans <= 1:
        return [t]
    # Split evenly by character count snapping to nearest space
    k = min(max_subspans, max(2, len(t) // 120))
    step = len(t) / k
    out: list[str] = []
    prev = 0
    for idx in range(1, k):
        cut = int(round(idx * step))
        sp = t.find(" ", cut)
        if sp != -1 and sp - cut < 40:
            cut = sp
        piece = t[prev:cut].strip()
        if piece:
            out.append(piece)
        prev = cut
    tail = t[prev:].strip()
    if tail:
        out.append(tail)
    return out or [t]


_IGNORE_DIRS = (
    ".git",
    ".blackboard",
    ".benchmarks",
    "__pycache__",
    "node_modules",
    ".venv",
    "venv",
    "data_local",
)


@dataclass(frozen=True)
class DirectoryScan:
    """One directory scan, separated so callers never mistake a read error for a deletion.

    sources: authorized readable non-empty files; empty: authorized readable 0-byte files
    (bytes actually read); excluded: policy-excluded files (oversized / binary) that must be
    retired if previously active; errors: transient (source_id, message) read failures.
    """

    sources: list[tuple[str, bytes]]
    empty: list[str]
    excluded: list[str]
    errors: list[tuple[str, str]]


def scan_directory_sources(
    root: str,
    *,
    max_file_bytes: int = 2_000_000,
    ignore_dirs: Iterable[str] = _IGNORE_DIRS,
    exclude_paths: Iterable[str] = (),
) -> DirectoryScan:
    """The ONE canonical corpus scanner (text/code files, no domain filters).

    Fails closed on a missing root (`FileNotFoundError`) or a non-directory root
    (`NotADirectoryError`), so a typo can never be mistaken for "every file was deleted".
    Never follows symlinks or Windows junctions (files or directories) nor anything resolving
    outside the root, prunes `ignore_dirs` names and the
    absolute `exclude_paths` subtrees BEFORE reading any byte, and classifies every other
    regular file as a source, an observed empty file, a policy exclusion (oversized /
    binary: NUL in the first 4 KB), or a transient read error.
    """
    import os
    from pathlib import Path

    root_p = Path(root).resolve()
    if not root_p.exists():
        raise FileNotFoundError(f"corpus root {root_p} does not exist")
    if not root_p.is_dir():
        raise NotADirectoryError(f"corpus root {root_p} is not a directory")
    skip = set(ignore_dirs)
    excludes = tuple(Path(e).resolve() for e in exclude_paths)
    sources: list[tuple[str, bytes]] = []
    empty: list[str] = []
    excluded: list[str] = []
    errors: list[tuple[str, str]] = []

    def outside_or_link(cand: Path) -> bool:
        """Symlink, Windows junction, or anything resolving outside the root (fail closed).

        Transient OS errors during `resolve()` are recorded in `errors` so `--sync` protects
        any active sources under `cand` instead of silently dropping the subtree as deleted.
        """
        if os.path.islink(cand) or (hasattr(os.path, "isjunction") and os.path.isjunction(cand)):
            return True
        try:
            return not cand.resolve().is_relative_to(root_p)
        except OSError as exc:
            try:
                rel = cand.relative_to(root_p).as_posix()
            except ValueError:
                rel = str(cand)
            errors.append((rel, str(exc)))
            return True
        except (RuntimeError, ValueError):
            return True

    def on_error(exc: OSError) -> None:
        name = getattr(exc, "filename", None)
        try:
            rel = Path(name).resolve().relative_to(root_p).as_posix() if name else "."
        except ValueError:
            rel = str(name)
        errors.append((rel, str(exc)))

    for dirpath, dirnames, filenames in os.walk(root_p, onerror=on_error, followlinks=False):
        cur = Path(dirpath)
        kept = []
        for d in sorted(dirnames):
            cand = cur / d
            if d in skip or outside_or_link(cand):
                continue
            if excludes and any(cand == ex or cand.is_relative_to(ex) for ex in excludes):
                continue
            kept.append(d)
        dirnames[:] = kept
        for fn in sorted(filenames):
            fp = cur / fn
            if outside_or_link(fp) or not fp.is_file():
                continue
            rel = fp.relative_to(root_p).as_posix()
            try:
                if fp.stat().st_size > max_file_bytes:
                    excluded.append(rel)
                    continue
                raw = fp.read_bytes()
            except OSError as exc:
                errors.append((rel, str(exc)))
                continue
            if not raw:
                empty.append(rel)
            elif len(raw) > max_file_bytes or b"\x00" in raw[:4096]:  # grew past the cap / obvious binary
                excluded.append(rel)
            else:
                sources.append((rel, raw))
    # Same deterministic order as a sorted recursive glob (platform path ordering).
    sources.sort(key=lambda item: Path(item[0]))
    return DirectoryScan(sources, sorted(empty, key=Path), sorted(excluded, key=Path), errors)


def unique_sources(pairs: Iterable[tuple[str, bytes]], *, what: str = "sources") -> list[tuple[str, bytes]]:
    """Collapse byte-identical repeats of a source_id; a conflicting repeat raises ValueError."""
    out: dict[str, bytes] = {}
    for sid, data in pairs:
        prev = out.get(sid)
        if prev is not None and prev != data:
            raise ValueError(f"conflicting duplicate source_id {sid!r} in {what}")
        out.setdefault(sid, data)
    return list(out.items())


def iter_directory_sources(
    root: str,
    *,
    max_file_bytes: int = 2_000_000,
    ignore_dirs: Iterable[str] = _IGNORE_DIRS,
) -> list[tuple[str, bytes]]:
    """Readable non-empty text/code files under a directory (see `scan_directory_sources`)."""
    return scan_directory_sources(root, max_file_bytes=max_file_bytes, ignore_dirs=ignore_dirs).sources
