"""Persistent, custody-bound, change-sensitive working state over a file corpus.

A `WorkingState` holds certified claims. Each claim is bound to exact evidence spans
(`evidence_deps`) and to watched regions of the corpus (`scope_guards`). `maintain_working_state`
diffs the live corpus against the stored manifest and retires every claim whose evidence or scope
changed. A retired claim becomes a tombstone that names what changed and where to look, but never
carries the stale assertion, and its `claim_id` can never be reused.

Custody rules:
- Offsets are always resolved here from line numbers, quotes, or locators; a caller never supplies them.
- Anything that cannot be verified fails closed: commits raise `WorkingStateError`, maintenance
  invalidates. Any edit to a cited file retires the claim, even when the cited span is intact.
- Quotes match across LF and CRLF, but offsets and hashes always name the exact stored bytes.
- `term_watch` reads added files, and modified files the claim does not cite. Old text is not kept, so
  a modified file that already contained the term also retires the claim. A changed container that
  yields no text, or a raw file that is binary, not valid UTF-8, or over `MAX_RAW_READ_BYTES`, retires
  its watchers; image-only pages inside an otherwise readable PDF are not seen (no OCR).
- No file over `MAX_RAW_READ_BYTES` is read whole. Citing one is rejected at commit, and a cited file that
  grows past the cap retires its claims as `source_oversized`.
- A quarantined claim keeps its record through maintenance. Only `recertify_quarantined_claim`, after a raw
  re-read and a fresh check of every span and guard, makes it `VALID` again.
- A container whose extractor spec changed counts as modified, even when its bytes did not.
- `closed_world=True` auto-guards are recursive `**` `content` watches. A claim persisted with an earlier,
  narrow `/*` `membership` auto-guard keeps only that coverage: re-certify it, never carry it forward as
  recursive content coverage.
"""
from __future__ import annotations

import codecs
import copy
import hashlib
import json
import os
import re
import sys
import time
import uuid
from bisect import bisect_right
from collections import OrderedDict
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from functools import lru_cache
from glob import escape as glob_escape
from itertools import accumulate
from pathlib import Path, PureWindowsPath
from typing import Any, Callable, Iterable, Mapping, Sequence

from .chunk import (
    DEFAULT_EXCLUDE_DIRS,
    _is_secret_file_name,
    _luhn_ok,
    container_kind,
    is_secret_path_v3,
    iter_admitted_files,
    open_verified,
    redact_source_bytes_v3,
    reject_protected_eval_path,
)
from .extract import (
    MAX_CONTAINER_BYTES,
    ContainerExtractionError,
    active_spec_sha256,
    canonical_json,
    container_reader,
    parse_locator,
    pdf_extractor_spec,  # `container_reader` is given this module's names, so what stands here is what is used
)

SCHEMA_VERSION = "atlas.working_state.v1"
STATE_FILENAME = "working_state.v1.json"  # never scanned as corpus content
MAX_RAW_READ_BYTES = MAX_CONTAINER_BYTES  # largest file read whole
MAX_DELTA_CACHE_BYTES = 64 * 1024 * 1024  # regions and normalized text kept by one maintenance call, together
_BINARY_MAGIC = (b"PK\x03\x04", b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff", b"%PDF-", b"\x1f\x8b", b"OggS")
MAX_LISTED_SOURCES = 20  # per rendered list; the remainder is counted, never silently dropped

_HEX64 = re.compile(r"[0-9a-f]{64}")
_UUID4 = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}")
_CLAIM_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}")
_DELTA_LISTS = ("added", "modified", "removed")


class WorkingStateError(ValueError):
    """Fail-closed rejection; `reason` is a stable machine-readable code."""

    def __init__(self, reason: str, detail: str = ""):
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason


@dataclass
class WorkingState:
    state_id: str
    epoch_id: int
    corpus_root_fingerprint: str
    corpus_manifest: dict[str, dict[str, Any]]
    last_delta: dict[str, Any]
    claims: list[dict[str, Any]]
    tombstones: list[dict[str, Any]]
    schema: str = SCHEMA_VERSION
    quarantines: list[dict[str, Any]] = field(default_factory=list)


def _require(ok: Any, reason: str, detail: str = "") -> None:
    if not ok:
        raise WorkingStateError(reason, detail)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _one_line(text: str) -> str:
    return " ".join(text.split())


def _norm(text: str) -> str:
    """Case- and line-wrap-insensitive view used for term matching."""
    return _one_line(text).casefold()


def _term_pattern(term: str) -> re.Pattern[str]:
    """Whole-token pattern for normalized text, so "SSI" never matches inside "accessible"."""
    needle = _norm(term)
    left = r"(?<![0-9a-z_])" if needle and (needle[0].isalnum() or needle[0] == "_") else ""
    right = r"(?![0-9a-z_])" if needle and (needle[-1].isalnum() or needle[-1] == "_") else ""
    return re.compile(f"{left}{re.escape(needle)}{right}")


# --- corpus scan ---

def _is_secret_source(source_id: str) -> bool:
    """Credential-shaped path components, or credential file names such as `.env` and `*.pem`."""
    return is_secret_path_v3(source_id) or any(_is_secret_file_name(p) for p in source_id.split("/"))


def _check_source_id(source_id: Any, what: str = "source_id") -> str:
    """Require a canonical, relative, traversal-free, non-secret POSIX path (or path pattern)."""
    _require(isinstance(source_id, str) and source_id, "invalid_source_id", f"{what} must be a non-empty string")
    _require("\\" not in source_id and source_id.isprintable() and not PureWindowsPath(source_id).anchor
             and not PureWindowsPath(source_id).drive
             and all(p not in ("", ".", "..") for p in source_id.split("/")),
             "invalid_source_id", f"{what} is not a canonical relative POSIX path")
    _require(not _is_secret_source(source_id), "secret_source", f"{what} names a credential path")
    return source_id


def _is_transient_name(name: str) -> bool:
    low = name.lower()
    return (low.endswith(".pyc") or low.startswith(("~$", ".~", ".#")) or low == STATE_FILENAME
            or (low.startswith(".") and low.endswith((".tmp", ".swp", ".swo", ".lock"))))


def _corpus_root(corpus_root: str | Path) -> Path:
    reject_protected_eval_path(corpus_root, "corpus root")
    root = Path(corpus_root)
    _require(root.is_dir(), "invalid_corpus_root", "corpus root is not a directory")
    return root


def scan_corpus(corpus_root: str | Path, *, exclude_dirs: Iterable[str] = DEFAULT_EXCLUDE_DIRS
                ) -> dict[str, dict[str, Any]]:
    """Deterministic manifest of every admissible file: raw-byte hashes only, no text extraction.

    Shares the index scanner's traversal: its default directories, `.gitignore` rules, link and evaluator
    exclusions, and handle verification. Unlike the index it also lists binary and oversized files, so a term
    watch can tell that one changed. `exclude_dirs` replaces the default directory names; `.atlas` and the
    evaluator directories are always excluded. An unreadable entry or ignore file raises OSError: it must
    never look like a withdrawal."""
    root = _corpus_root(corpus_root).resolve()
    specs: dict[str, str] = {}  # each extractor spec is computed at most once, and only if needed
    manifest: dict[str, dict[str, Any]] = {}
    for source_id, path in iter_admitted_files(root, ignore_dirs=exclude_dirs):
        if _is_transient_name(path.name) or _is_secret_source(source_id):
            continue
        _check_source_id(source_id)
        with open_verified(path, root) as (fh, _stat):
            digest = hashlib.file_digest(fh, "sha256").hexdigest()
            size = fh.tell()
        container = container_kind(source_id)
        entry = {"kind": "derived" if container else "raw", "file_sha256": digest, "byte_len": size}
        if container:
            if container not in specs:
                specs[container] = active_spec_sha256(container, globals())
            entry["extractor_spec_sha256"] = specs[container]
        manifest[source_id] = entry
    return dict(sorted(manifest.items()))


def corpus_fingerprint(manifest: Mapping[str, Mapping[str, Any]]) -> str:
    return _sha256(canonical_json([[s, manifest[s]["file_sha256"]] for s in sorted(manifest)]))


def create_working_state(corpus_root: str | Path) -> WorkingState:
    """Empty epoch-0 state bound to the live corpus."""
    manifest = scan_corpus(corpus_root)
    delta = {"from_epoch": 0, "to_epoch": 0, "added": [], "modified": [], "removed": []}
    return WorkingState(str(uuid.uuid4()), 0, corpus_fingerprint(manifest), manifest, delta, [], [])


def _load_regions(root: Path, source_id: str, entry: Mapping[str, Any]) -> dict[str | None, bytes]:
    """`{None: raw bytes}` for a raw file, `{locator: text bytes}` for a container. In the text of a workbook every
    protected cell is blank, of its own length, so no evidence, watched term or quote is ever taken from one.

    The bytes must be exactly those named by the manifest entry. At most `MAX_RAW_READ_BYTES + 1` bytes are
    read, even when the file grows after its size was checked."""
    path, oversized = root / source_id, f"{source_id} is over {MAX_RAW_READ_BYTES} bytes"
    _require(entry["byte_len"] <= MAX_RAW_READ_BYTES, "source_oversized", oversized)
    try:
        _require(path.stat().st_size <= MAX_RAW_READ_BYTES, "source_oversized", oversized)
        with open(path, "rb") as fh:
            raw = fh.read(MAX_RAW_READ_BYTES + 1)
    except OSError as exc:
        raise WorkingStateError("stale_manifest", f"{source_id} is not readable; run maintenance") from exc
    _require(len(raw) <= MAX_RAW_READ_BYTES, "source_oversized", oversized)
    _require(_sha256(raw) == entry["file_sha256"], "stale_manifest", f"{source_id} changed; run maintenance")
    container = container_kind(source_id)
    if container is None:
        return {None: raw}
    try:
        extracted = container_reader(container, globals())[1](raw)
    except ContainerExtractionError as exc:
        raise WorkingStateError("extraction_failed", f"{source_id}: {exc.reason}") from exc
    _require(extracted.extractor_spec_sha256 == entry["extractor_spec_sha256"], "stale_manifest",
             f"extractor for {source_id} changed; run maintenance")
    if container != "xlsx":
        return {s.locator: s.utf8_bytes for s in extracted.segments}
    from ._open_guard import guard_document, masked

    document = guard_document(raw, source_id=source_id, segments=extracted.segments)
    _require(not document.failed, "extraction_failed", f"{source_id} could not be searched for credentials")
    text = masked(document.joined, document.secrets)
    return {s.locator: text[at:at + len(s.utf8_bytes)] for s in extracted.segments for at in [document.begins[s.locator]]}


# --- credential detection ---
# Precise by design: a false match blocks a legitimate claim. Every loop below is bounded, possessive,
# or cannot restart inside the text it scanned, so the checks stay linear on hostile input.

_CREDENTIAL = re.compile(
    r"(?<![A-Za-z0-9])(?:[spr]k_live_[A-Za-z0-9]{10,}+|[spr]k_test_[A-Za-z0-9]{10}|sk-[A-Za-z0-9_-]{10}"
    r"|gh[opsur]_[A-Za-z0-9]{10}|github_pat_[A-Za-z0-9_]{10}|A[KS]IA[0-9A-Z]{16}|xox[abprs]-[A-Za-z0-9-]{6}"
    r"|AIza[0-9A-Za-z_-]{20}|(?i:bearer)[ \t]++[A-Za-z0-9._~+/=-]{16})"
    r"|[A-Za-z0-9_-]{8}\.eyJ[A-Za-z0-9_-]{8,}+\.[A-Za-z0-9_-]{8}"  # JWT, anchored on its second segment
    r"|-----BEGIN[A-Z0-9 ]{0,64}PRIVATE KEY")
_URL_PASSWORD = re.compile(r"://[^\s/?#:@\"']*+:([^\s/?#@\"']++)@")

# `key = value`, `key: value`, `key := value`, `"key": value`, `cfg["key"] = value`; never `==`.
# A key may carry a suffix (`api_key_primary`), but only after `_` or `-`, so `secretary` is not a key.
_ASSIGNMENT = re.compile(
    r"(?<![A-Za-z0-9])(?:api[_-]?key|client[_-]?secret|secret(?:[_-]?(?:access[_-]?)?key)?|passw(?:or)?d"
    r"|(?:access|auth)[_-]?token)(?:[_-][A-Za-z0-9_-]{1,48}+)?[\"'`]?\]?[ \t]*+(?P<delim>:=?|=>?)(?!=)", re.IGNORECASE)
_ANNOTATED_DEFAULT = re.compile(r"[^=:,;()!<>\n\"'`]{1,64}=(?!=)")  # ` str | None =` after `password:`
_ASSIGNED = re.compile(
    r"(?:\s*+(?=[\"'])|[ \t]*+)`?(?:[rbufRBUF]{0,2}(?:\"(?:\"\")?(?P<dq>[^\"\n]*)|'(?:'')?(?P<sq>[^'\n]*))"
    r"|(?P<bare>[^\s,;\"'`&|=]{0,64}))")  # capped: a value may itself contain `password:`
_PLACEHOLDER = re.compile(r"\$?\{[^{}]*\}|<[^<>]*>|\$[A-Z_][A-Z0-9_]*|%(?:\(\w*\))?s")
_PLACEHOLDER_WORDS = frozenset((
    "str", "string", "bytes", "bytearray", "int", "any", "optional", "union", "secretstr", "secretbytes", "none", "null",
    "nil", "true", "false", "required", "redacted", "secure"))
_CODE_PATH = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*")
_CODE_NAME_PART = re.compile(r"[A-Za-z]*[0-9]{0,4}")
_NUMERIC_OR_SCHEME = re.compile(  # dates, ranges, dashed IDs; sized types and hash names
    r"[0-9]+(?:[-./:][0-9]+)+|(?:u?int|float|bytes|sha|base|oauth)-?[0-9]{1,3}|argon2(?:id|i|d)?|pbkdf2", re.IGNORECASE)
_SECRET_CHARS = re.compile(r"[0-9]|[A-Za-z][@#$!^][A-Za-z]")

_DIGIT_RUN = re.compile(r"(?<![A-Za-z0-9])(?<![0-9]\.)[0-9]++(?:[ \t\r\n-]{1,3}[0-9]++)*+")
_CARD_NUMBER = re.compile(  # issuer prefixes with their issued lengths
    r"4(?:[0-9]{12}|[0-9]{15}|[0-9]{18})|5[0-9]{15}|2[2-7][0-9]{14}|3[47][0-9]{13}|3[0689][0-9]{12}|35[0-9]{14}"
    r"|6[0-9]{15,18}")
_CARD_GROUPS = ((4, 4, 4, 4), (4, 6, 5), (4, 6, 4), (4, 4, 4, 4, 3))


def _is_placeholder(value: str) -> bool:
    """Blank, a template slot, or only type and placeholder words; punctuation alone is a real value."""
    if not value.strip() or _PLACEHOLDER.fullmatch(value):
        return True
    words = [w for w in re.split(r"\W+", value.lower()) if w]
    return bool(words) and _PLACEHOLDER_WORDS.issuperset(words)


def _is_secret_value(text: str, pos: int, *, plain_scalar: bool = False) -> bool:
    """Whether the value assigned at `pos` is a literal secret, not a type, placeholder, or reference.

    Any quoted literal counts. Unquoted values need a credential marker, unless a simple six-to-64-character
    YAML-style scalar follows a sensitive colon, where an all-letter password such as `swordfish` is still literal."""
    m = _ASSIGNED.match(text, pos)
    value = next(v for v in m.group("dq", "sq", "bare") if v is not None)
    if _is_placeholder(value):
        return False
    if m["bare"] is None:
        return True
    value = value.lstrip("([{*<>~").rstrip(")]}*>~.:?!")
    path = _CODE_PATH.match(value)
    if path:
        name, rest = path[0], value[path.end():]
        if rest.startswith(("(", "[")):
            return False  # a call or an index
        if not rest and ("_" in name or "." in name) and all(map(_CODE_NAME_PART.fullmatch, re.split("[._]", name))):
            return False  # a compound name such as `user_pw2` or `self.password`
    if plain_scalar and re.fullmatch(r"[A-Za-z][A-Za-z0-9-]{5,63}", value) and not _NUMERIC_OR_SCHEME.fullmatch(value):
        return True  # a YAML-style bare scalar under a sensitive key is a literal, not a code reference
    return len(value) >= 6 and not _NUMERIC_OR_SCHEME.fullmatch(value) and bool(_SECRET_CHARS.search(value))


def _has_card_number(run: str) -> bool:
    groups = re.split(r"[ \t\r\n-]+", run)
    sizes = tuple(map(len, groups))
    for i, group in enumerate(groups):
        for number in (group, *("".join(groups[i:i + len(g)]) for g in _CARD_GROUPS if sizes[i:i + len(g)] == g)):
            if _CARD_NUMBER.fullmatch(number) and _luhn_ok(number):
                return True
    return False


def _contains_credential_secret(text: str) -> bool:
    """Known credential shapes, URL passwords, literal secret assignments, and payment card numbers."""
    if _CREDENTIAL.search(text) or any(not _is_placeholder(m[1]) for m in _URL_PASSWORD.finditer(text)):
        return True
    text = text.replace('\\"', '"')  # JSON-escaped quotes
    for m in _ASSIGNMENT.finditer(text):
        default = _ANNOTATED_DEFAULT.match(text, m.end()) if m["delim"] == ":" else None
        if (_is_secret_value(text, m.end(), plain_scalar=m["delim"] == ":")
                or (default and _is_secret_value(text, default.end()))):
            return True
    return any(_has_card_number(m[0]) for m in _DIGIT_RUN.finditer(text))


# --- claim commit ---

def _clean_text(text: Any, what: str) -> str:
    _require(isinstance(text, str) and text.strip(), "empty_text", f"{what} must be a non-empty string")
    text = text.strip()
    _require(not any(0xD800 <= ord(c) <= 0xDFFF for c in text), "invalid_text", f"{what} is not valid Unicode")
    _require(not _contains_credential_secret(text), "secret_text", f"{what} contains credential-like text")
    return text


def clean_annotation(text: Any, what: str, max_chars: int) -> str:
    """`text` as one line of at most `max_chars`: rejected when it looks like a credential as written or on one
    line, else redacted exactly like indexed source text. May be empty."""
    _require(isinstance(text, str), "invalid_text", f"{what} must be a string")
    line = _one_line(text)
    _require(len(line) <= max_chars, "text_too_long", f"{what} is over {max_chars} characters")
    if not line:
        return ""
    _clean_text(text, what)
    return _one_line(redact_source_bytes_v3(_clean_text(line, what).encode("utf-8"))[0].decode("utf-8"))


def _unescape_glob(pattern: str) -> str:
    """`pattern` with every one-character class replaced by its character, as `glob.escape` writes them."""
    return re.sub(r"\[(.)\]", r"\1", pattern, flags=re.DOTALL)


def _check_pattern(pattern: str) -> str:
    """A pattern outlives its claim in tombstones, so neither spelling may look like a credential."""
    for text in (pattern, _unescape_glob(pattern)):
        _clean_text(text, "pattern")
        _require(not _is_secret_source(text), "secret_source", "pattern names a credential path")
    return pattern


def _check_claim_leak(assertion: str, texts: Iterable[str], what: str) -> None:
    """No text that outlives a claim contains its assertion."""
    needle = _norm(assertion)
    _require(all(needle not in _norm(text) for text in texts), "assertion_leak", what)


def _guard_texts(guards: Iterable[Mapping[str, Any]]) -> list[str]:
    """Caller text of `guards` that a tombstone publishes: terms, and patterns in both spellings."""
    return [text for g in guards for text in (
        g["terms"] if g["kind"] == "term_watch" else (g["pattern"], _unescape_glob(g["pattern"])))]


def _find_unique(region: bytes, quote: bytes, where: str) -> tuple[int, int]:
    """Exact `region` offsets of the only match, treating CRLF and LF as equal on both sides."""
    lines, quote = region.split(b"\r\n"), quote.replace(b"\r\n", b"\n")
    text = b"\n".join(lines)
    start = text.find(quote)
    _require(start >= 0, "quote_not_found", where)
    _require(text.find(quote, start + 1) < 0, "quote_ambiguous", where)
    # Offsets in `text` just past each former CRLF; every one at or before an offset restores one byte.
    breaks = list(accumulate(len(line) + 1 for line in lines[:-1]))
    end = start + len(quote)
    return start + bisect_right(breaks, start), end + bisect_right(breaks, end)


def _line_span(raw: bytes, first: Any, last: Any) -> tuple[int, int]:
    """Byte span of 1-indexed inclusive lines, without the final line terminator."""
    lines = raw.split(b"\n")
    if not lines[-1]:
        lines.pop()
    _require(type(first) is int and type(last) is int and 1 <= first <= last <= len(lines),
             "invalid_line_range", f"file has {len(lines)} lines")
    start = sum(len(line) + 1 for line in lines[:first - 1])
    end = start + sum(len(line) + 1 for line in lines[first - 1:last]) - 1
    return start, end - 1 if end > start and raw[end - 1:end] == b"\r" else end


def _line_numbers(raw: bytes, start: int, end: int) -> tuple[int, int]:
    """1-indexed first and last line touched by a non-empty byte span."""
    return raw.count(b"\n", 0, start) + 1, raw.count(b"\n", 0, end - 1) + 1


def _resolve_evidence(state: WorkingState, root: Path, spec: Any) -> dict[str, Any]:
    """Resolve one caller spec to an exact, hashed span of the live file named by the manifest."""
    _require(isinstance(spec, Mapping), "invalid_evidence", "evidence spec must be a mapping")
    source_id = _check_source_id(spec.get("source_id"))
    entry = state.corpus_manifest.get(source_id)
    _require(entry is not None, "unknown_source", f"{source_id} is not in the manifest; run maintenance")
    keys, quote = set(spec) - {"source_id"}, spec.get("exact_quote")
    if "exact_quote" in keys:
        _require(isinstance(quote, str) and quote.strip(), "invalid_evidence", "exact_quote must be non-empty")
        quote = quote.encode("utf-8", "surrogatepass")
    common = {"kind": entry["kind"], "source_id": source_id, "file_sha256": entry["file_sha256"]}

    if entry["kind"] == "derived":
        _require(keys == {"locator", "exact_quote"}, "invalid_evidence", "containers need locator and exact_quote")
        locator = spec["locator"]
        _require(_is_locator(locator), "invalid_locator", "expected pdf:page=N, docx:para=N or xlsx:sheet=S;rows=A-B")
        region = _load_regions(root, source_id, entry).get(locator)
        _require(region is not None, "invalid_locator", f"{source_id} has no text at {locator}")
        start, end = _find_unique(region, quote, f"{source_id} {locator}")
        return {**common, "extractor_spec_sha256": entry["extractor_spec_sha256"], "locator": locator,
                "utf8_start": start, "utf8_end": end, "derived_span_sha256": _sha256(region[start:end])}

    _require(keys in ({"line_start", "line_end"}, {"exact_quote"}, {"line_start", "line_end", "exact_quote"}),
             "invalid_evidence", "raw files need line_start and line_end, exact_quote, or both")
    raw = _load_regions(root, source_id, entry)[None]
    start, end = _line_span(raw, spec["line_start"], spec["line_end"]) if "line_start" in keys else (0, len(raw))
    if quote is not None:  # the quote is the tighter span; any line range only bounds the search
        first, last = _find_unique(raw[start:end], quote, source_id)
        start, end = start + first, start + last
    _require(raw[start:end].strip(), "empty_span", source_id)
    first, last = _line_numbers(raw, start, end)
    return {**common, "line_start": first, "line_end": last, "byte_start": start, "byte_end": end,
            "span_sha256": _sha256(raw[start:end])}


def _glob_match(pattern: Sequence[str], parts: Sequence[str]) -> bool:
    """Case-sensitive on every platform; `*` stays inside one path segment, `**` spans any number."""
    if not pattern:
        return not parts
    if pattern[0] == "**":
        return any(_glob_match(pattern[1:], parts[i:]) for i in range(len(parts) + 1))
    return bool(parts) and fnmatchcase(parts[0], pattern[0]) and _glob_match(pattern[1:], parts[1:])


@lru_cache(maxsize=1 << 16)
def _in_glob(pattern: str, source_id: str) -> bool:
    return _glob_match(pattern.split("/"), source_id.split("/"))


def _glob_members(guard: Mapping[str, Any], manifest: Mapping[str, Mapping[str, Any]]) -> dict[str, str | None]:
    """Watched `{source_id: fingerprint}`: the file hash, plus the extractor spec hash for a container.

    The fingerprint is None in membership mode, where edits are ignored."""
    def fingerprint(entry: Mapping[str, Any]) -> str:
        spec = entry.get("extractor_spec_sha256")
        return f"{entry['file_sha256']}:{spec}" if spec else entry["file_sha256"]

    pattern, content = guard["pattern"], guard["watch_mode"] == "content"
    return {s: fingerprint(manifest[s]) if content else None for s in sorted(manifest) if _in_glob(pattern, s)}


def _members_sha256(members: Mapping[str, str | None]) -> str:
    return _sha256(canonical_json([[s, h] if h else [s] for s, h in sorted(members.items())]))


def _legacy_content_members_sha256(guard: Mapping[str, Any], manifest: Mapping[str, Mapping[str, Any]]) -> str:
    """`members_sha256` as first written for `content` guards: file hashes only, no extractor specs."""
    return _members_sha256({s: manifest[s]["file_sha256"] for s in manifest if _in_glob(guard["pattern"], s)})


def _path_guard(pattern: str, watch_mode: str, manifest: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    guard = {"kind": "path_glob", "pattern": _check_pattern(pattern), "watch_mode": watch_mode}
    members = _glob_members(guard, manifest)
    return {**guard, "members_sha256": _members_sha256(members), "member_count": len(members)}


def _resolve_guard(spec: Any, manifest: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    _require(isinstance(spec, Mapping), "invalid_guard", "scope guard must be a mapping")
    if spec.get("kind") == "path_glob" and set(spec) <= {"kind", "pattern", "watch_mode"}:
        mode = spec.get("watch_mode", "membership")
        _require(mode in ("membership", "content"), "invalid_guard", "unknown watch_mode")
        return _path_guard(_check_source_id(spec.get("pattern"), "pattern"), mode, manifest)
    _require(spec.get("kind") == "term_watch" and set(spec) == {"kind", "terms"}, "invalid_guard",
             "expected path_glob or term_watch")
    terms = spec["terms"]
    _require(isinstance(terms, (list, tuple)) and terms, "invalid_guard", "terms must be a non-empty list")
    return {"kind": "term_watch", "terms": list(dict.fromkeys(_clean_text(t, "term") for t in terms))}


def commit_claim(state: WorkingState, corpus_root: str | Path, *, topic: str, assertion: str,
                 evidence_specs: Sequence[Mapping[str, Any]], scope_guards: Sequence[Mapping[str, Any]] = (),
                 closed_world: bool = False, claim_id: str | None = None) -> dict[str, Any]:
    """Verify and append one claim; `state` is untouched when anything is rejected.

    `closed_world` without an explicit `path_glob` watches every file at or below each evidence
    directory, edits included. `topic`, `claim_id`, watched terms, and watched patterns outlive the
    claim in its tombstone, so none of them may contain the assertion."""
    root = _corpus_root(corpus_root)
    topic, assertion = _clean_text(topic, "topic"), _clean_text(assertion, "assertion")
    if claim_id is not None:
        _require(isinstance(claim_id, str) and _CLAIM_ID.fullmatch(claim_id), "invalid_claim_id")
        _clean_text(claim_id, "claim_id")
        _require(all(c["claim_id"] != claim_id for c in (*state.claims, *state.tombstones)),
                 "claim_id_reused", claim_id)
    _require(isinstance(evidence_specs, (list, tuple)) and evidence_specs, "invalid_evidence",
             "at least one evidence spec is required")
    deps = [_resolve_evidence(state, root, spec) for spec in evidence_specs]
    guards = [_resolve_guard(spec, state.corpus_manifest) for spec in scope_guards]
    if closed_world and all(g["kind"] != "path_glob" for g in guards):
        parents = dict.fromkeys(d["source_id"].rpartition("/")[0] for d in deps)
        guards += [_path_guard(f"{glob_escape(p)}/**" if p else "**", "content", state.corpus_manifest)
                   for p in parents]
    _check_claim_leak(assertion, [topic, claim_id or "", *_guard_texts(guards),
                                  *(q[name] for q in state.quarantines for name in _PUBLISHED)],
                      "topic, claim_id, guards, and existing quarantine records must not contain the assertion")
    claim = {"claim_id": claim_id or f"claim-{uuid.uuid4()}", "topic": topic, "assertion": assertion,
             "status": "VALID", "certified_epoch": state.epoch_id, "verified_epoch": state.epoch_id,
             "closed_world": bool(closed_world), "evidence_deps": deps, "scope_guards": guards}
    state.claims.append(claim)
    return claim


# --- quarantine ---

_PUBLISHED = ("guard_kind", "trigger_source_id")  # caller text that a quarantine record puts in briefings and deltas


def _check_published(quarantines: Iterable[Mapping[str, Any]], claims: Iterable[Mapping[str, Any]]) -> None:
    """No published text looks like a credential, as stored or on one line, or contains any claim's assertion."""
    texts = [(name, q[name]) for q in quarantines for name in _PUBLISHED]
    for name, text in texts:
        _clean_text(text, name)
        _clean_text(_one_line(text), name)
    published = [(name, _norm(text)) for name, text in texts]
    for assertion in [_norm(c["assertion"]) for c in claims] if published else ():
        for name, text in published:
            _require(assertion not in text, "assertion_leak", name)


def quarantine_claims(state: WorkingState, records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Withhold live claims until they are re-certified; all-or-nothing, returns copies of the stamped records.

    `quarantined_at_epoch` is always the current epoch, so a record that supplies another one is rejected."""
    _validate(vars(state))
    live, held = {c["claim_id"] for c in state.claims}, {q["claim_id"] for q in state.quarantines}
    retired, stamped = {t["claim_id"] for t in state.tombstones}, {}
    for record in records:
        _require(isinstance(record, Mapping), "invalid_state", "a quarantine record must be a mapping")
        record = {"quarantined_at_epoch": state.epoch_id, **record}
        _check(record, "quarantine", _QUARANTINE)
        claim_id = record["claim_id"]
        _require(record["quarantined_at_epoch"] == state.epoch_id, "invalid_state", "quarantine epoch is not current")
        _require(claim_id not in retired, "claim_retired", claim_id)
        _require(claim_id in live, "unknown_claim", claim_id)
        _require(claim_id not in held, "already_quarantined", claim_id)
        _require(claim_id not in stamped, "duplicate_quarantine", claim_id)
        stamped[claim_id] = {**record, "trigger_bbox": list(record["trigger_bbox"])}
    claims = [{**c, "status": "QUARANTINED"} if c["claim_id"] in stamped else c for c in state.claims]
    quarantines = [*state.quarantines, *stamped.values()]
    _check_quarantines(claims, quarantines, state.epoch_id)
    state.claims, state.quarantines = claims, quarantines
    return copy.deepcopy(list(stamped.values()))


def recertify_quarantined_claim(state: WorkingState, corpus_root: str | Path, claim_id: str, *,
                                raw_verified: bool = False) -> dict[str, Any]:
    """Restore one quarantined claim to `VALID`; `state` is untouched when anything is rejected.

    `raw_verified=True` is the caller's statement that the assertion was re-read against the raw sources. The
    live corpus must still be the manifest's, and every cited span is reloaded and rehashed here."""
    _require(raw_verified is True, "raw_verification_required", "re-read the raw sources first")
    _validate(vars(state))
    claim = next((c for c in state.claims if c["claim_id"] == claim_id and c["status"] == "QUARANTINED"), None)
    _require(claim is not None, "not_quarantined", str(claim_id))
    root = _corpus_root(corpus_root)
    manifest = scan_corpus(root)
    _require(manifest == state.corpus_manifest, "stale_manifest", "the corpus changed; run maintenance")
    for source_id in dict.fromkeys(d["source_id"] for d in claim["evidence_deps"]):
        regions = _load_regions(root, source_id, manifest[source_id])
        for dep in claim["evidence_deps"]:
            if dep["source_id"] != source_id:
                continue
            _require(_span_intact(dep, regions), "evidence_mismatch", source_id)
            _require(dep["kind"] != "raw" or (dep["line_start"], dep["line_end"]) == _line_numbers(
                regions[None], dep["byte_start"], dep["byte_end"]), "evidence_mismatch", f"{source_id} line numbers")
    for guard in claim["scope_guards"]:  # an identical manifest leaves a term watch no changed file to search
        _check_guard(guard, manifest)
    restored = {**claim, "status": "VALID"}
    state.claims = [restored if c is claim else c for c in state.claims]
    state.quarantines = [q for q in state.quarantines if q["claim_id"] != claim_id]
    return restored


# --- maintenance ---

def _span_intact(dep: Mapping[str, Any], regions: Mapping[str | None, bytes]) -> bool:
    """Whether the cited span lies inside its region and still has its recorded hash."""
    start, end, digest = (dep[k] for k in (("byte_start", "byte_end", "span_sha256") if dep["kind"] == "raw"
                                           else ("utf8_start", "utf8_end", "derived_span_sha256")))
    region = regions.get(dep.get("locator"), b"")
    return start < end <= len(region) and _sha256(region[start:end]) == digest


class _Delta:
    """Old-to-new manifest diff over changed files.

    Regions and texts share one `MAX_DELTA_CACHE_BYTES` budget, least recently used out first. A file that was
    evicted, or is too large to keep, is read and checked against the manifest again."""

    def __init__(self, root: Path, old: dict[str, dict[str, Any]], new: dict[str, dict[str, Any]]):
        self.root, self.old, self.new = root, old, new
        self.added = sorted(new.keys() - old.keys())
        self.removed = sorted(old.keys() - new.keys())
        self.modified = sorted(
            s for s in old.keys() & new.keys() if old[s]["file_sha256"] != new[s]["file_sha256"]
            or old[s].get("extractor_spec_sha256") != new[s].get("extractor_spec_sha256"))
        self._regions: dict[str, dict[str | None, bytes]] = {}
        self._texts: dict[str, str | None] = {}
        self._sizes: OrderedDict[tuple[str, str], int] = OrderedDict()  # (cache name, source_id), oldest first
        self.cached_bytes = 0

    def _keep(self, name: str, source_id: str, value: Any, size: int) -> Any:
        """Cache `value` under the shared budget when it fits, and return it either way."""
        if size <= MAX_DELTA_CACHE_BYTES:
            while self.cached_bytes + size > MAX_DELTA_CACHE_BYTES:
                (oldest, key), freed = self._sizes.popitem(last=False)
                del getattr(self, oldest)[key]
                self.cached_bytes -= freed
            getattr(self, name)[source_id] = value
            self._sizes[name, source_id] = size
            self.cached_bytes += size
        return value

    def regions(self, source_id: str) -> dict[str | None, bytes]:
        """Current regions of a changed file; empty when its container cannot be extracted.

        Raises `source_oversized` for a file over the read cap."""
        if source_id in self._regions:
            self._sizes.move_to_end(("_regions", source_id))
            return self._regions[source_id]
        try:
            regions = _load_regions(self.root, source_id, self.new[source_id])
        except WorkingStateError as exc:
            if exc.reason != "extraction_failed":
                raise  # oversized, or changed again after the scan: the latter aborts, state untouched
            regions = {}
        return self._keep("_regions", source_id, regions, sum(map(len, regions.values())))

    def text(self, source_id: str) -> str | None:
        """Normalized text of a changed file; None when it cannot be verified: a file that is
        oversized, a raw file that is binary or not valid UTF-8, or a container without text."""
        if source_id in self._texts:
            self._sizes.move_to_end(("_texts", source_id))
            return self._texts[source_id]
        text = None
        try:
            data = b"\n".join(self.regions(source_id).values())
            if self.new[source_id]["kind"] == "derived":
                text = _norm(data.decode("utf-8", "replace")) or None
            elif b"\x00" not in data and not data.startswith(_BINARY_MAGIC):
                text = _norm(data.decode("utf-8"))
        except UnicodeDecodeError:
            pass  # another encoding or damage: a watched term could be hidden
        except WorkingStateError as exc:
            if exc.reason != "source_oversized":
                raise
        return self._keep("_texts", source_id, text, sys.getsizeof(text))

    def evidence_reason(self, dep: Mapping[str, Any]) -> dict[str, Any] | None:
        source_id = dep["source_id"]
        if source_id not in self.new:
            code = "source_withdrawn"
        elif dep.get("extractor_spec_sha256") != self.new[source_id].get("extractor_spec_sha256"):
            code = "extractor_spec_changed"
        elif dep["file_sha256"] == self.new[source_id]["file_sha256"]:
            return None  # unchanged bytes and extractor: nothing is read
        else:
            try:
                code = "sibling_file_edit" if _span_intact(dep, self.regions(source_id)) else "span_modified"
            except WorkingStateError as exc:
                if exc.reason != "source_oversized":
                    raise
                code = exc.reason
        return {"code": code, "source_id": source_id}

    def guard_reasons(self, guard: Mapping[str, Any], cited: set[str]) -> list[dict[str, Any]]:
        """`cited` sources are skipped by `term_watch`: any edit to them already retires the claim."""
        if guard["kind"] == "path_glob":
            old, new = _glob_members(guard, self.old), _glob_members(guard, self.new)
            changes = {"scope_addition": sorted(new.keys() - old.keys()),
                       "scope_removal": sorted(old.keys() - new.keys()),
                       "scope_content_modified": sorted(s for s in old.keys() & new.keys() if old[s] != new[s])}
            return [{"code": code, "pattern": guard["pattern"], "affected_sources": sources}
                    for code, sources in changes.items() if sources]
        watched = {"term_watch_addition": self.added,
                   "term_watch_modification": [s for s in self.modified if s not in cited]}
        patterns = {term: _term_pattern(term) for term in guard["terms"]}
        hits: dict[tuple[str, str], list[str]] = {(term, code): [] for term in patterns for code in watched}
        unreadable = []
        for code, sources in watched.items():
            for source_id in sources:  # one text at a time, for all terms: an evicted file is not re-read per term
                text = self.text(source_id)
                if text is None:
                    unreadable.append(source_id)
                    continue
                for term, pattern in patterns.items():
                    if pattern.search(text):
                        hits[term, code].append(source_id)
        reasons = [{"code": code, "term": term, "affected_sources": found}
                   for (term, code), found in hits.items() if found]
        if unreadable:
            reasons.append({"code": "term_watch_unverifiable", "affected_sources": sorted(unreadable)})
        return reasons


def maintain_working_state(state: WorkingState, corpus_root: str | Path) -> list[dict[str, Any]]:
    """Re-verify every claim against the live corpus, in place; returns the new tombstones.

    A surviving quarantined claim stays quarantined, record unchanged; a retired one loses its record.
    All-or-nothing: an error leaves `state` untouched. An unchanged corpus is a no-op, so the epoch
    and `last_delta` keep describing the last real transition."""
    _validate(vars(state))
    root = _corpus_root(corpus_root)
    manifest = scan_corpus(root)
    if manifest == state.corpus_manifest:
        return []
    delta, epoch = _Delta(root, state.corpus_manifest, manifest), state.epoch_id + 1
    claims, retired = [], []
    for claim in state.claims:
        reasons = [r for r in map(delta.evidence_reason, claim["evidence_deps"]) if r]
        cited = {d["source_id"] for d in claim["evidence_deps"]}
        for guard in claim["scope_guards"]:
            reasons += delta.guard_reasons(guard, cited)
        if not reasons:
            claims.append({**claim, "verified_epoch": epoch})
            continue
        retired.append({  # built field by field so the assertion cannot be carried over
            "claim_id": claim["claim_id"], "topic": claim["topic"], "status": "INVALIDATED",
            "retired_at_epoch": epoch,
            "invalidation_reasons": [r for i, r in enumerate(reasons) if r not in reasons[:i]],
            "prior_evidence_sources": sorted(cited)})
    state.last_delta = {"from_epoch": state.epoch_id, "to_epoch": epoch,
                        **{name: getattr(delta, name) for name in _DELTA_LISTS}}
    state.epoch_id, state.corpus_manifest = epoch, manifest
    state.corpus_root_fingerprint = corpus_fingerprint(manifest)
    state.claims, state.tombstones = claims, state.tombstones + retired
    live = {c["claim_id"] for c in claims}
    state.quarantines = [q for q in state.quarantines if q["claim_id"] in live]
    return retired


# --- persistence ---

def _is_int(v: Any) -> bool:
    return type(v) is int and v >= 0


def _is_number(v: Any) -> bool:
    return type(v) in (int, float) and abs(v) <= sys.float_info.max  # never a bool, NaN, or infinity


def _is_str(v: Any) -> bool:
    return isinstance(v, str) and bool(v)


def _matches(pattern: re.Pattern[str]) -> Callable[[Any], bool]:
    return lambda v: isinstance(v, str) and pattern.fullmatch(v) is not None


def _is_source(v: Any) -> bool:
    return bool(_check_source_id(v))


def _is_locator(v: Any) -> bool:
    try:
        return bool(parse_locator(v))
    except ValueError:
        return False


def _list_of(check: Callable[[Any], bool], minimum: int = 0) -> Callable[[Any], bool]:
    return lambda v: isinstance(v, list) and len(v) >= minimum and all(map(check, v))


def _one_of(*allowed: Any) -> Callable[[Any], bool]:
    return lambda v: any(v is a or (isinstance(v, str) and v == a) for a in allowed)


def _is_dict(v: Any) -> bool:
    return isinstance(v, dict)


# Exact field sets: a missing or extra key (such as an assertion on a tombstone) is a rejection.
_STATE = {"schema": _one_of(SCHEMA_VERSION), "state_id": _matches(_UUID4), "epoch_id": _is_int,
          "corpus_root_fingerprint": _matches(_HEX64), "corpus_manifest": _is_dict, "last_delta": _is_dict,
          "claims": _list_of(_is_dict), "tombstones": _list_of(_is_dict), "quarantines": _list_of(_is_dict)}
_DELTA = {"from_epoch": _is_int, "to_epoch": _is_int, **dict.fromkeys(_DELTA_LISTS, _list_of(_is_source))}
_RAW_ENTRY = {"kind": _one_of("raw"), "file_sha256": _matches(_HEX64), "byte_len": _is_int}
_DERIVED_ENTRY = {**_RAW_ENTRY, "kind": _one_of("derived"), "extractor_spec_sha256": _matches(_HEX64)}
_RAW_DEP = {"kind": _one_of("raw"), "source_id": _is_source, "file_sha256": _matches(_HEX64), "line_start": _is_int,
            "line_end": _is_int, "byte_start": _is_int, "byte_end": _is_int, "span_sha256": _matches(_HEX64)}
_DERIVED_DEP = {"kind": _one_of("derived"), "source_id": _is_source, "file_sha256": _matches(_HEX64),
                "extractor_spec_sha256": _matches(_HEX64), "locator": _is_locator, "utf8_start": _is_int,
                "utf8_end": _is_int, "derived_span_sha256": _matches(_HEX64)}
_TERM_GUARD = {"kind": _one_of("term_watch"), "terms": _list_of(_is_str, 1)}
_PATH_GUARD = {"kind": _one_of("path_glob"), "pattern": _is_source, "watch_mode": _one_of("membership", "content"),
               "members_sha256": _matches(_HEX64), "member_count": _is_int}
_CLAIM = {"claim_id": _is_str, "topic": _is_str, "assertion": _is_str, "status": _one_of("VALID", "QUARANTINED"),
          "certified_epoch": _is_int, "verified_epoch": _is_int, "closed_world": _one_of(True, False),
          "evidence_deps": _list_of(_is_dict, 1), "scope_guards": _list_of(_is_dict)}
_TOMBSTONE = {"claim_id": _is_str, "topic": _is_str, "status": _one_of("INVALIDATED"), "retired_at_epoch": _is_int,
              "invalidation_reasons": _list_of(_is_dict, 1), "prior_evidence_sources": _list_of(_is_source, 1)}
_QUARANTINE = {"claim_id": _is_str, "guard_kind": _is_str, "trigger_source_id": _is_source,
               "trigger_bbox": lambda v: _list_of(_is_int)(v) and len(v) == 4, "score": _is_number,
               "threshold": _is_number, "action": _one_of("QUARANTINE_EXIT_TO_RAW"), "quarantined_at_epoch": _is_int}
_REASON = {"code": _is_str, "source_id": _is_source, "pattern": _is_str, "term": _is_str,
           "affected_sources": _list_of(_is_source, 1)}


def _check(obj: Any, what: str, fields: Mapping[str, Callable[[Any], bool]]) -> None:
    _require(isinstance(obj, dict) and obj.keys() == fields.keys(), "invalid_state", f"{what} has unexpected fields")
    for name, valid in fields.items():
        _require(valid(obj[name]), "invalid_state", f"bad {what} field {name}")


def _check_guard(guard: Any, manifest: Mapping[str, Mapping[str, Any]]) -> None:
    """Exact fields, and for a `path_glob` the membership recomputed from `manifest`."""
    term = guard.get("kind") == "term_watch"
    _check(guard, "scope guard", _TERM_GUARD if term else _PATH_GUARD)
    if term:
        return
    current = _path_guard(guard["pattern"], guard["watch_mode"], manifest)
    _require(guard == current or (guard["watch_mode"] == "content" and guard == {
        **current, "members_sha256": _legacy_content_members_sha256(guard, manifest)}),
             "invalid_state", "path_glob membership does not match the manifest")


def _check_quarantines(claims: Sequence[Mapping[str, Any]], quarantines: Sequence[Any], epoch: int) -> None:
    """Exactly one well-formed, publishable record per quarantined claim, and none for any other claim."""
    for quarantine in quarantines:
        _check(quarantine, "quarantine", _QUARANTINE)
        _require(quarantine["quarantined_at_epoch"] <= epoch, "invalid_state", "quarantine epoch")
    held = [q["claim_id"] for q in quarantines]
    _require(len(held) == len(set(held)) and set(held) == {
        c["claim_id"] for c in claims if c["status"] == "QUARANTINED"}, "invalid_state",
             "quarantines do not match the quarantined claims")
    _check_published(quarantines, claims)


def _validate(doc: Any) -> None:
    """Full structural check plus every cross-reference that maintenance relies on."""
    _check(doc, "state", _STATE)
    epoch, manifest, delta = doc["epoch_id"], doc["corpus_manifest"], doc["last_delta"]
    for source_id, entry in manifest.items():
        _check(entry, "manifest entry", _DERIVED_ENTRY if container_kind(_check_source_id(source_id)) else _RAW_ENTRY)
    _require(doc["corpus_root_fingerprint"] == corpus_fingerprint(manifest), "fingerprint_mismatch")
    _check(delta, "last_delta", _DELTA)
    _require((delta["from_epoch"], delta["to_epoch"]) == (max(epoch - 1, 0), epoch), "invalid_state", "delta epochs")
    for claim in doc["claims"]:
        _check(claim, "claim", _CLAIM)
        _require(claim["certified_epoch"] <= claim["verified_epoch"] == epoch, "invalid_state", "claim epochs")
        for dep in claim["evidence_deps"]:
            raw = dep.get("kind") == "raw"
            _check(dep, "evidence", _RAW_DEP if raw else _DERIVED_DEP)
            entry = manifest.get(dep["source_id"], {})
            _require(all(dep.get(k) == entry.get(k) for k in ("kind", "file_sha256", "extractor_spec_sha256")),
                     "invalid_state", "evidence is not bound to the manifest")
            _require(dep["byte_start"] < dep["byte_end"] if raw else dep["utf8_start"] < dep["utf8_end"],
                     "invalid_state", "empty evidence span")
            _require(not raw or (dep["byte_end"] <= entry["byte_len"] and 1 <= dep["line_start"] <= dep["line_end"]),
                     "invalid_state", "evidence span is out of bounds")
        for guard in claim["scope_guards"]:
            _check_guard(guard, manifest)
        _check_claim_leak(claim["assertion"], (text for g in claim["scope_guards"] if g["kind"] == "path_glob"
                                               for text in _guard_texts([g])), "path_glob pattern")
    for tomb in doc["tombstones"]:
        _check(tomb, "tombstone", _TOMBSTONE)
        _require(1 <= tomb["retired_at_epoch"] <= epoch, "invalid_state", "tombstone epoch")
        for reason in tomb["invalidation_reasons"]:
            _check(reason, "reason", {k: v for k, v in _REASON.items() if k == "code" or k in reason})
            _require(("source_id" in reason) != ("affected_sources" in reason), "invalid_state", "reason sources")
            if "pattern" in reason:
                _check_pattern(reason["pattern"])
    ids = [c["claim_id"] for c in (*doc["claims"], *doc["tombstones"])]
    _require(len(ids) == len(set(ids)), "claim_id_reused", "duplicate claim_id")
    _check_quarantines(doc["claims"], doc["quarantines"], epoch)


def save_working_state(state: WorkingState, path: str | Path) -> None:
    """Validate, then atomically publish canonical UTF-8 JSON (LF, no BOM)."""
    _validate(vars(state))
    data, path = canonical_json(vars(state)) + b"\n", Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o600)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        for attempt in range(20):
            try:
                os.replace(tmp, path)
                break
            except PermissionError:  # transient sharing violation: a concurrent reader holds `path`
                if attempt == 19:
                    raise
                time.sleep(0.02)
    finally:
        tmp.unlink(missing_ok=True)


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    _require(len(dict(pairs)) == len(pairs), "duplicate_key")
    return dict(pairs)


def load_working_state(path: str | Path) -> WorkingState:
    """Structurally validate one persisted snapshot; upgrade legacy `content` guard fingerprints.

    Evidence references bind to the saved manifest. This loader does not scan the live corpus or
    re-extract unchanged PDF/DOCX containers, so loading is not proof of current corpus freshness or
    of derived-span integrity in an untrusted state file. Call ``maintain_working_state`` before using
    the snapshot against the live corpus, and treat the saved state file as trusted local history.
    """
    raw = Path(path).read_bytes()
    _require(not raw.startswith(codecs.BOM_UTF8) and b"\r" not in raw, "invalid_encoding", "expected LF, no BOM")
    try:
        doc = json.loads(raw.decode("utf-8"), object_pairs_hook=_no_duplicate_keys)
    except WorkingStateError:
        raise
    except (ValueError, RecursionError) as exc:
        raise WorkingStateError("invalid_json", type(exc).__name__) from exc
    if isinstance(doc, dict):
        doc.setdefault("quarantines", [])  # snapshots written before quarantines were persisted
    _validate(doc)
    for claim in doc["claims"]:
        for guard in claim["scope_guards"]:
            if guard["kind"] == "path_glob":  # already verified; only a legacy fingerprint changes here
                guard["members_sha256"] = _members_sha256(_glob_members(guard, doc["corpus_manifest"]))
    return WorkingState(**doc)


# --- briefing ---

def _listed(sources: Sequence[str]) -> str:
    more = len(sources) - MAX_LISTED_SOURCES
    return ", ".join(sources[:MAX_LISTED_SOURCES]) + (f" (+{more} more)" if more > 0 else "") or "none"


def _citations(claim: Mapping[str, Any]) -> list[str]:
    lines = []
    for dep in claim["evidence_deps"]:
        where = f"L{dep['line_start']}-L{dep['line_end']}" if dep["kind"] == "raw" else dep["locator"]
        lines.append(f"  - source: {dep['source_id']} {where} (file sha256 {dep['file_sha256'][:12]})")
    return lines


def render_working_state_briefing(state: WorkingState) -> str:
    """Deterministic Markdown for a fresh reader: valid claims with citations, then what is quarantined and
    what was retired, both without their assertions."""
    delta, valid = state.last_delta, [c for c in state.claims if c["status"] == "VALID"]
    out = [f"# Working state (epoch {state.epoch_id}, {len(state.corpus_manifest)} files)", "",
           f"## Last change (epoch {delta['from_epoch']} -> {delta['to_epoch']})",
           *(f"- {name}: {_listed(delta[name])}" for name in _DELTA_LISTS), "",
           f"## VALID claims ({len(valid)}), evidence unchanged as of epoch {state.epoch_id}"]
    for claim in valid:
        out.append(f"- [{claim['claim_id']}] {_one_line(claim['topic'])}: {_one_line(claim['assertion'])}")
        out += _citations(claim)
    out += ["", f"## QUARANTINED claims ({len(state.quarantines)}), re-verify from raw sources before use"]
    claims = {c["claim_id"]: c for c in state.claims}
    for held in state.quarantines:
        claim = claims[held["claim_id"]]
        out.append(f"- [{claim['claim_id']}] {_one_line(claim['topic'])} (quarantined at epoch "
                   f"{held['quarantined_at_epoch']}; guard_kind: {_one_line(held['guard_kind'])}; "
                   f"trigger_source_id: {held['trigger_source_id']})")
        out += _citations(claim)
    out += ["", f"## INVALIDATED claims ({len(state.tombstones)}), re-derive from the live sources before use"]
    for tomb in state.tombstones:
        out.append(f"- [{tomb['claim_id']}] {_one_line(tomb['topic'])} (retired at epoch {tomb['retired_at_epoch']})")
        for reason in tomb["invalidation_reasons"]:
            label = "".join(f" {k}: {_one_line(reason[k])};" for k in ("pattern", "term") if k in reason)
            affected = reason.get("affected_sources") or [reason["source_id"]]
            out.append(f"  - {reason['code']};{label} affected_sources: {_listed(affected)}")
        out.append(f"  - prior_evidence_sources: {_listed(tomb['prior_evidence_sources'])}")
    return "\n".join(out) + "\n"
