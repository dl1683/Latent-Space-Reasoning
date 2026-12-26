"""High-precision whole-document secret detection for content delivery.

Indexing custody is intentionally separate: these intervals guard text and byte
spans immediately before they are returned or used to build a delivery excerpt.
"""
from __future__ import annotations

import re
from typing import Sequence

from . import chunk

GUARD_VERSION = "open-guard-v1"

_PLACEHOLDERS = frozenset(
    {"", "example", "changeme", "placeholder", "dummy", "redacted", "none", "null", "true", "false", "undefined"}
)
_SECRET_FILENAMES = frozenset({"id_rsa", "id_ed25519", "credentials.json", ".netrc", ".npmrc", ".pypirc"})

_PROVIDER_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:"
    r"sk-[A-Za-z0-9_-]{10,}"
    r"|(?:sk_(?:live|test)_|pk_live_|rk_live_)[A-Za-z0-9_-]+"
    r"|(?:gh[pousr]_|github_pat_|glpat-)[A-Za-z0-9_-]+"
    r"|AKIA[0-9A-Z]{16}|ASIA[0-9A-Z]{16}"
    r"|AIza[0-9A-Za-z_-]{20,}"
    r"|xox[abprs]-[0-9A-Za-z-]{6,}"
    r"|Bearer [A-Za-z0-9._~+/-]{20,}=*"
    r"|eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}(?:\.[A-Za-z0-9_-]{8,})?"
    r")"
)
_PEM_BEGIN_RE = re.compile(r"-----BEGIN [A-Z ]{0,64}PRIVATE KEY-----")
_PEM_END_RE = re.compile(r"-----END [A-Z ]{0,64}PRIVATE KEY-----")
_ASSIGN_RE = re.compile(
    r"(?<![A-Za-z0-9_])[\"']?(?:"
    r"api[_-]?key|secret[_-]?key?|client[_-]?secret|access[_-]?token|auth[_-]?token|"
    r"private[_-]?key|passwd|password|secret|token"
    r")[\"']?[ \t]*(?P<delimiter>[:=])[ \t]*",
    re.IGNORECASE,
)
_ENV_LOOKUP_RE = re.compile(
    r"(?:os\.environ\[[^\]\r\n]{1,512}\]|os\.getenv\([^)\r\n]{0,512}\)|"
    r"process\.env(?:\.[A-Za-z_$][A-Za-z0-9_$]*|\[[^\]\r\n]{1,512}\])|"
    r"\$\{[^}\r\n]{0,512}\}|<[^>\r\n]{0,512}>)",
    re.IGNORECASE,
)
_SIMPLE_TYPES = frozenset({"str", "string", "bytes", "int", "bool", "any", "unknown"})
_PAN_RE = re.compile(r"(?<![A-Za-z0-9_])[0-9]+(?:[ -][0-9]+)*(?![A-Za-z0-9_])")
_DIGIT_GROUP_RE = re.compile(r"[0-9]+")
_ALNUM_RE = re.compile(r"[A-Za-z0-9]+")


def is_secret_path(source_id: str) -> bool:
    """Whether a source name alone requires whole-file delivery refusal."""
    name = source_id.replace("\\", "/").rsplit("/", 1)[-1].lower()
    if (
        name in _SECRET_FILENAMES
        or name == ".env"
        or name.startswith(".env.")
        or name.endswith((".pem", ".key"))
    ):
        return True
    return chunk.is_secret_path_v3(source_id)


def _coalesce(intervals: list[tuple[int, int]]) -> tuple[tuple[int, int], ...]:
    out: list[list[int]] = []
    for start, end in sorted((a, b) for a, b in intervals if b > a):
        if out and start <= out[-1][1]:
            out[-1][1] = max(out[-1][1], end)
        else:
            out.append([start, end])
    return tuple((a, b) for a, b in out)


def _lookup_or_placeholder(value: str) -> bool:
    stripped = value.strip()
    quoted = len(stripped) >= 2 and stripped[0] == stripped[-1] and stripped[0] in "\"'"
    inner = stripped[1:-1] if quoted else stripped
    return inner.lower() in _PLACEHOLDERS or _ENV_LOOKUP_RE.fullmatch(inner) is not None


def _type_atom(value: str, pos: int) -> tuple[str, int, bool] | None:
    """Read one identifier and its optional balanced bracket suffix."""
    n = len(value)
    if pos >= n or not (value[pos].isascii() and (value[pos].isalpha() or value[pos] == "_")):
        return None
    start = pos
    pos += 1
    while pos < n and value[pos].isascii() and (value[pos].isalnum() or value[pos] in "_."):
        pos += 1
    name = value[start:pos]
    if pos >= n or value[pos] != "[":
        return name, pos, False
    depth, quote = 0, ""
    while pos < n:
        char = value[pos]
        pos += 1
        if quote:
            if char == "\\":
                pos += 1
            elif char == quote:
                quote = ""
        elif char in "\"'":
            quote = char
        elif char == "[":
            depth += 1
        elif char == "]":
            depth -= 1
            if depth == 0:
                return name, pos, True
    return None


def _type_parts(value: str) -> tuple[list[tuple[str, bool]], bool] | None:
    parts: list[tuple[str, bool]] = []
    pos, union, n = 0, False, len(value)
    while True:
        while pos < n and value[pos] in " \t":
            pos += 1
        atom = _type_atom(value, pos)
        if atom is None:
            return None
        name, pos, bracketed = atom
        parts.append((name.lower(), bracketed))
        while pos < n and value[pos] in " \t":
            pos += 1
        if pos == n:
            return parts, union
        if value[pos] != "|":
            return None
        union = True
        pos += 1


def _type_annotation(value: str) -> bool:
    parsed = _type_parts(value.strip())
    if parsed is None:
        return False
    parts, union = parsed
    if union:
        return any(name == "none" and not bracketed for name, bracketed in parts)
    name, bracketed = parts[0]
    return not bracketed and name in _SIMPLE_TYPES or bracketed and name in {"optional", "union"}


def _annotated_assignment(value: str) -> tuple[str, str] | None:
    depth, quote = 0, ""
    for pos, char in enumerate(value):
        if quote:
            if char == quote and (pos == 0 or value[pos - 1] != "\\"):
                quote = ""
        elif char in "\"'":
            quote = char
        elif char in "[({":
            depth += 1
        elif char in "])}" and depth:
            depth -= 1
        elif char == "=" and depth == 0:
            return value[:pos], value[pos + 1:]
    return None


def _allowed_assignment(value: str, delimiter: str) -> bool:
    if _lookup_or_placeholder(value):
        return True
    if delimiter != ":":
        return False
    stripped = value.strip()
    if _type_annotation(stripped):
        return True
    annotated = _annotated_assignment(stripped)
    return bool(
        annotated
        and _type_annotation(annotated[0])
        and _lookup_or_placeholder(annotated[1])
    )


def _assignment_intervals(line: str, offset: int) -> list[tuple[int, int]]:
    intervals: list[tuple[int, int]] = []
    scan = 0
    while scan < len(line) and (match := _ASSIGN_RE.search(line, scan)) is not None:
        start = match.end()
        if start >= len(line):
            break  # an absent value is the empty placeholder
        if line[start] in "\"'":
            quote = line[start]
            pos = start + 1
            closed = False
            while pos < len(line):
                if line[pos] == "\\":
                    pos += 2
                    continue
                if line[pos] == quote:
                    pos += 1
                    closed = True
                    break
                pos += 1
            end = min(pos, len(line))
            value = line[start:end]
            if closed and _lookup_or_placeholder(value):
                scan = end
                continue
        else:
            end = start
            depth = 0
            quote = ""
            while end < len(line):
                char = line[end]
                if quote:
                    if char == "\\":
                        end += 2
                        continue
                    if char == quote:
                        quote = ""
                elif char in "\"'":
                    quote = char
                elif char in "[({":
                    depth += 1
                elif char in "])}" and depth:
                    depth -= 1
                elif depth == 0 and char in ",;":
                    break
                elif depth == 0 and char == "#" and end > start and line[end - 1] in " \t":
                    break
                end += 1
            while end > start and line[end - 1] in " \t\r":
                end -= 1
            if _allowed_assignment(line[start:end], match.group("delimiter")):
                scan = max(end, match.end())
                continue
        intervals.append((offset + match.start(), offset + end))
        scan = max(end, match.end())
    return intervals


def _pem_intervals(text: str) -> list[tuple[int, int]]:
    intervals: list[tuple[int, int]] = []
    pos = 0
    while (begin := _PEM_BEGIN_RE.search(text, pos)) is not None:
        end = _PEM_END_RE.search(text, begin.end())
        stop = len(text) if end is None else end.end()
        intervals.append((begin.start(), stop))
        pos = stop
    return intervals


def _pan_intervals(text: str) -> list[tuple[int, int]]:
    intervals: list[tuple[int, int]] = []

    def check(start: int, end: int, groups: Sequence[re.Match[str]] | None = None) -> None:
        digits = "".join(part.group(0) for part in groups) if groups is not None else re.sub(r"[ -]", "", text[start:end])
        if 13 <= len(digits) <= 19 and chunk._PATH_IIN_RE.match(digits) and chunk._luhn_ok(digits):
            intervals.append((start, end))

    for match in _PAN_RE.finditer(text):
        start, end = match.span()
        groups = list(_DIGIT_GROUP_RE.finditer(match.group(0)))
        # A decimal excludes its own integer or fraction group, not a separate numeric run beside it.
        if start >= 2 and text[start - 1] == "." and text[start - 2].isdigit():
            groups = groups[1:]
        if end + 1 < len(text) and text[end] == "." and text[end + 1].isdigit():
            groups = groups[:-1]
        # At most 19 digits are accumulated from each starting group: linear in the run length.
        for first in range(len(groups)):
            count = 0
            for last in range(first, len(groups)):
                count += len(groups[last].group(0))
                if count > 19:
                    break
                if count >= 13:
                    a = start + groups[first].start()
                    b = start + groups[last].end()
                    check(a, b, groups[first:last + 1])
    return intervals


def _scan_secret_char_intervals(text: str, source_id: str) -> tuple[tuple[int, int], ...]:
    if not text:
        return ()
    if is_secret_path(source_id):
        return ((0, len(text)),)
    intervals = [match.span() for match in _PROVIDER_RE.finditer(text)]
    intervals.extend(_pem_intervals(text))
    offset = 0
    for line in text.splitlines(keepends=True):
        body = line.rstrip("\r\n")
        intervals.extend(_assignment_intervals(body, offset))
        offset += len(line)
    if offset < len(text):  # splitlines also handles several Unicode line separators
        intervals.extend(_assignment_intervals(text[offset:], offset))
    intervals.extend(_pan_intervals(text))
    intervals.extend(match.span() for match in _ALNUM_RE.finditer(text) if chunk._random_token_v3(match.group(0)))
    return _coalesce(intervals)


def scan_secret_char_intervals(text: str, *, source_id: str = "") -> tuple[tuple[int, int], ...]:
    """Return sorted, coalesced character intervals for every locked secret class.

    Any incomplete or failed scan refuses the whole non-empty document rather than
    returning a partial set of intervals.
    """
    try:
        return _scan_secret_char_intervals(text, source_id)
    except Exception:
        return ((0, len(text)),) if text else ()


def scan_secret_byte_intervals(raw: bytes, *, source_id: str = "") -> tuple[tuple[int, int], ...]:
    """Return exact UTF-8 byte intervals, including one byte per surrogate-escaped invalid byte."""
    if not raw:
        return ()
    try:
        text = raw.decode("utf-8", "surrogateescape")
        char_intervals = scan_secret_char_intervals(text, source_id=source_id)
        if char_intervals == ((0, len(text)),):
            return ((0, len(raw)),)
        intervals: list[tuple[int, int]] = []
        char_pos = byte_pos = 0
        for start, end in char_intervals:
            byte_pos += len(text[char_pos:start].encode("utf-8", "surrogateescape"))
            byte_start = byte_pos
            byte_pos += len(text[start:end].encode("utf-8", "surrogateescape"))
            intervals.append((byte_start, byte_pos))
            char_pos = end
        return _coalesce(intervals)
    except Exception:
        return ((0, len(raw)),)


def redact_text_for_delivery(text: str, *, source_id: str = "") -> str:
    """Replace each detected interval with a compact marker for safe excerpts."""
    intervals = scan_secret_char_intervals(text, source_id=source_id)
    if not intervals:
        return text
    out: list[str] = []
    pos = 0
    for start, end in intervals:
        out.append(text[pos:start])
        out.append("[REDACTED]")
        pos = end
    out.append(text[pos:])
    return "".join(out)
