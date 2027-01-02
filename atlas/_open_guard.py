"""High-precision whole-document secret detection for content delivery.

Indexing custody is intentionally separate: these intervals guard text and byte
spans immediately before they are returned or used to build a delivery excerpt.
`guard_document` judges one whole document, once; `project_intervals` places what it
found in any part of it, and `guard_previews` makes the excerpts of its passages.
"""
from __future__ import annotations

import bisect
import collections
import dataclasses
import decimal
import functools
import hashlib
import re
import threading
from typing import Any, Callable, Collection, Iterable, Iterator, Mapping, NamedTuple, Sequence
from xml.etree import ElementTree

from . import _xlsx, chunk, extract

GUARD_VERSION = "open-guard-v4"
EVERY_PART = "*"  # in `GuardedDocument.withheld`: also the parts that have no text of their own

Intervals = tuple[tuple[int, int], ...]


class GuardedDocument(NamedTuple):
    """One document as it was searched for credentials."""
    joined: bytes  # a raw file as it is, or the parts of a PDF, Word file or workbook as one text
    begins: Mapping[str, int]  # locator of a part -> where it begins in `joined`; of a raw file "" -> 0
    secrets: Intervals  # in `joined`
    withheld: frozenset[str]  # locators of the parts of which nothing is given
    failed: bool = False  # the search did not end: all is protected for now, and this is no judgment to be kept


class GuardedPreviews(NamedTuple):
    title: str
    shown: tuple[str, ...]  # one excerpt per unit
    clean: str  # for each unit "1" if from end to end nothing in it is protected, else "0"
    failed: bool = False  # a guard did not end: nothing is shown for now, and this is not to be kept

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
# White space, and what is as invisible as that: it may stand anywhere between a name, its delimiter and its value.
_GAP = r"\s\x00-\x1f\x7f-\x9f\u200b-\u200f\u2028-\u202e\u2060-\u2069\ufeff"
# A credential is named by whole words: `db_password_prod`, never `secretary`, `passwords` or `tokenizer`.
_ASSIGN_RE = re.compile(
    r"(?<![A-Za-z0-9])[\"']?(?P<name>api[_-]?key(?:[0-9_-][A-Za-z0-9_-]{0,64}+)?+|secret[_-]?key?(?![A-Za-z0-9_-])|"
    r"(?:(?:access|auth)[_-]?token|client[_-]?secret|private[_-]?key|passw(?:or)?d|secret|token)(?:[_-][A-Za-z0-9_-]{0,64}+)?+"
    rf")(?P<closed>[\"']?)(?P<before>[{_GAP}]*+)(?P<delimiter>={{3,}}|:=|=>|==?|:)(?P<after>[{_GAP}]*+)",
    re.IGNORECASE,
)
_EOL_RE = re.compile(r"[\n\r\x0b\x0c\x1c-\x1e\x85\u2028\u2029]")
_OPENING_QUOTE_RE = re.compile(r"(?:[rbfuRBFU]{1,2})?(\"\"\"|\'\'\'|[\"'])")
_TO_CLOSING_QUOTE = {q: re.compile(rf"(?:\\.|(?!{q})[^\\])*+{q}", re.DOTALL) for q in ('"', "'", '"""', "'''")}
# What may follow `name:` on a later line without being its value: another entry (`USER=bob`, `name: x`), or a sentence,
# which begins with an ordinary word and goes on. A single word, or a first word with a digit in it, is a value.
_ENTRY_RE = re.compile(
    r"[\"']?(?:[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)*=[ \t]*$|[^\W\d][^\W\d.-]*(?:[ .-][^\W\d]+){0,3}[\"']?[ \t]*(?::(?=\s|$)|=(?=[ \t]*[^\s=])))")
_SENTENCE_RE = re.compile(r"(?:[-*+>#]+[ \t]+)?[(\[*_`]*[^\W\d]+(?:['\u2019./&-][^\W\d]+)*[^\w\s]*[ \t]+\S")
_STATEMENT_RE = re.compile(r"[ \t]*(?:if|elif|while|for|with|def|class|except|match|case|async)\b")
# `token_count = 5` and `secret_spans = find()` are ordinary names: such a one needs a value that looks like a credential.
_LOOSE_NAME_RE = re.compile(r"(?:token|secret)[_-](?!key|access|token|value)", re.IGNORECASE)
_MIXED_WORD_RE = re.compile(r"(?=[^\s.,;()\[\]{}]{0,256}[0-9])(?=[^\s.,;()\[\]{}]{0,256}[A-Za-z])")
_MAX_LOOK_BACK, _MAX_ALLOWED_VALUE = 256, 1024
_ENV_LOOKUP_RE = re.compile(
    r"(?:os\.environ\[[^\]\r\n]{1,512}\]|os\.getenv\([^)\r\n]{0,512}\)|"
    r"process\.env(?:\.[A-Za-z_$][A-Za-z0-9_$]*|\[[^\]\r\n]{1,512}\])|"
    r"\$\{[^}\r\n]{0,512}\}|<[^>\r\n]{0,512}>)",
    re.IGNORECASE,
)
_SIMPLE_TYPES = frozenset({"str", "string", "bytes", "int", "bool", "any", "unknown"})
# A card grouped 4-4-4-4 or 4-6-5 by spaces or hyphens, with a line break beside one of them or in its place.
_WRAPPED_PAN_RE = re.compile(
    r"(?<![0-9])(?=([2-6][0-9]{3}(?:(?:S[0-9]{4}){3}|S[0-9]{6}S[0-9]{5})(?![0-9])))".replace("S", r"(?:[ -]++(?:\r?\n[ \t]*+)?|\r?\n[ \t]*+)"))
# 16 digits of which each line has one group. In prose that is a card; in a list or a log every line begins with a number.
_HALVED_PAN_RE = re.compile(r"(?<![\w.-])([2-6][0-9]{2,14})[ \t]*\r?\n[ \t]*([0-9]{1,13})(?![\w-]|\.[0-9])")
_FOURS_ROW_RE = re.compile(r"\s*[0-9]{4}(?:[ \t]+[0-9]{4}){2,}\s*")
_DIGIT_GROUP_RE = re.compile(r"[0-9]+")
_LONG_ALNUM_RE = re.compile(r"[A-Za-z0-9]{12,}")  # in a shorter one no rule finds a random token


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
    if len(value) > _MAX_ALLOWED_VALUE:  # what is allowed is searched again, for a credential of its own inside it
        return False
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


def _line_before(text: str, pos: int) -> str:
    """What stands before `pos` on its line, as far back as is worth looking."""
    return _EOL_RE.split(text[max(0, pos - _MAX_LOOK_BACK):pos])[-1]


def _quoted_end(text: str, opening: re.Match[str]) -> int:
    """Where the quotation ends, however far that is; the end of the text when it is never closed."""
    closing = _TO_CLOSING_QUOTE[opening[1]].match(text, opening.end())
    return len(text) if closing is None else closing.end()


def _line_value_end(text: str, start: int, stop: int) -> int:
    """End of an unquoted value: a separator or a comment outside brackets and quotes, else the end of its line."""
    end, depth, quote = start, 0, ""
    while end < stop:
        char = text[end]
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
        elif depth == 0 and char == "#" and end > start and text[end - 1] in " \t":
            break
        end += 1
    end = min(end, stop)
    while end > start and text[end - 1] in " \t\r":
        end -= 1
    return end


def _no_value(text: str, match: re.Match[str], stop: int) -> bool:
    """Whether what follows on a later line than `name:` or `name =` is something else than its value."""
    before, after, delimiter = match["before"], match["after"], match["delimiter"]
    breaks_after = _EOL_RE.search(after) is not None
    if not breaks_after and _EOL_RE.search(before) is None:
        return False
    line = text[match.end():min(stop, match.end() + _MAX_LOOK_BACK)]
    if breaks_after and _ENTRY_RE.match(line):
        return True
    if delimiter[0] == "=" and len(delimiter) < 3:  # a longer row of them underlines a heading
        return False
    if delimiter == ":" and breaks_after:  # `if token:` opens a block that is indented further
        lead = _line_before(text, match.start())
        indent = len(_EOL_RE.split(after)[-1])
        if _STATEMENT_RE.match(lead) and indent > len(lead) - len(lead.lstrip(" \t")):
            return True
    return _SENTENCE_RE.match(line) is not None


def _assignment_end(text: str, match: re.Match[str], stop: int) -> int | None:
    """End of the value that `match` names and whose line ends at `stop`, or None when what follows is allowed or no value."""
    start, delimiter = match.end(), match["delimiter"]
    if _no_value(text, match, stop):
        return None
    opening = _OPENING_QUOTE_RE.match(text, start)
    if opening is not None:
        end = _quoted_end(text, opening)
        return None if _allowed_assignment(text[start:end], "=") else end
    if _LOOSE_NAME_RE.match(match["name"]) and _MIXED_WORD_RE.match(text, start, stop) is None:
        return None
    end = _line_value_end(text, start, stop)
    value = text[start:end]
    if _allowed_assignment(value, delimiter):
        return None
    if delimiter == ":" and (annotated := _annotated_assignment(value)) and _type_parts(annotated[0].strip()):
        at = end - len(annotated[1].lstrip())  # `name: type = "value"`
        if (opening := _OPENING_QUOTE_RE.match(text, at)) is not None:
            return max(end, _quoted_end(text, opening))
    return end


def _assignment_intervals(text: str) -> list[tuple[int, int]]:
    """One forward pass. After an allowed value the search goes on inside it, so that it hides no other credential."""
    intervals: list[tuple[int, int]] = []
    scan = 0
    stop = -1  # the end of the line that was looked at last: a line of many assignments is measured once
    while (match := _ASSIGN_RE.search(text, scan)) is not None and match.end() < len(text):
        scan = match.end()
        if scan > stop:
            line_end = _EOL_RE.search(text, scan)
            stop = len(text) if line_end is None else line_end.start()
        if (end := _assignment_end(text, match, stop)) is not None:
            intervals.append((match.start(), end))
            scan = max(end, scan)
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


def _wrapped_pan_intervals(text: str) -> list[tuple[int, int]]:
    """Valid cards that run over one line break. Two rows of a table of as many numbers of four digits, three or more, hold none."""
    intervals: list[tuple[int, int]] = []
    for match in _WRAPPED_PAN_RE.finditer(text):
        (start, end), card = match.span(1), match[1]
        digits = "".join(_DIGIT_GROUP_RE.findall(card))
        if card.count("\n") != 1 or not chunk._PATH_IIN_RE.match(digits) or not chunk._luhn_ok(digits):
            continue
        stop = text.find("\n", end)
        rows = text[text.rfind("\n", 0, start) + 1:stop if stop >= 0 else len(text)].split("\n")
        if not all(map(_FOURS_ROW_RE.fullmatch, rows)) or len(rows[0].split()) != len(rows[1].split()):
            intervals.append((start, end))
    for match in _HALVED_PAN_RE.finditer(text):
        digits, first = match[1] + match[2], text.rfind("\n", 0, match.start()) + 1
        if len(digits) != 16 or not chunk._PATH_IIN_RE.match(digits) or not chunk._luhn_ok(digits):
            continue
        stop = text.find("\n", match.end())
        before, row = text[first:match.end(1)], text[match.start(2):stop if stop >= 0 else len(text)].removesuffix("\r")
        led = _DIGIT_GROUP_RE.match(before)
        if (re.search(r"[^\W\d_]", before) and not (led and len(led[0]) == len(match[2])) and not _are_rows(before, row)):
            intervals.append(match.span())
    return intervals


def _pan_intervals(text: str) -> list[tuple[int, int]]:
    if chunk._CARD_DIGITS_RE_V3.search(text) is None:
        return []
    # Grouped as cards are, by any connector, or over a line break; below, by spaces or hyphens in any way.
    return [*chunk._card_spans_v3(text), *_wrapped_pan_intervals(text), *chunk._spaced_card_spans_v3(text)]


def _scan_secret_char_intervals(text: str, source_id: str) -> tuple[tuple[int, int], ...]:
    if not text:
        return ()
    if is_secret_path(source_id):
        return ((0, len(text)),)
    intervals = [match.span() for match in _PROVIDER_RE.finditer(text)]
    intervals.extend(_pem_intervals(text))
    intervals.extend(_assignment_intervals(text))
    intervals.extend(_pan_intervals(text))
    intervals.extend(match.span() for match in _LONG_ALNUM_RE.finditer(text)
                     if chunk._random_body_token_v3(match.group(0)) and not chunk._is_bare_stamp_v3(text, *match.span()))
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


def _byte_intervals(text: str, char_intervals: Intervals) -> Intervals:
    """The same intervals in the UTF-8 bytes of `text`, where a surrogate-escaped byte is one byte."""
    if text.isascii():
        return char_intervals
    intervals: list[tuple[int, int]] = []
    char_pos = byte_pos = 0
    for start, end in char_intervals:
        byte_pos += len(text[char_pos:start].encode("utf-8", "surrogateescape"))
        byte_start = byte_pos
        byte_pos += len(text[start:end].encode("utf-8", "surrogateescape"))
        intervals.append((byte_start, byte_pos))
        char_pos = end
    return _coalesce(intervals)


def scan_secret_byte_intervals(raw: bytes, *, source_id: str = "") -> Intervals:
    """Return exact UTF-8 byte intervals, including one byte per surrogate-escaped invalid byte."""
    try:
        return _searched(raw, source_id)[2]
    except Exception:
        return ((0, len(raw)),) if raw else ()


def _searched(raw: bytes, source_id: str = "") -> tuple[str, Intervals, Intervals]:
    """`raw` as text, and what is found in it: in characters, and in bytes. Raises when the search fails."""
    text = raw.decode("utf-8", "surrogateescape")
    found = _scan_secret_char_intervals(text, source_id)
    return text, found, _byte_intervals(text, found)


def redact_text_for_delivery(text: str, *, source_id: str = "") -> str:
    """Replace each detected interval with a compact marker for safe excerpts."""
    intervals = scan_secret_char_intervals(text, source_id=source_id)
    if not intervals:
        return text
    out: list[str] = []
    pos = 0
    for start, end in intervals:
        out.append(text[pos:start])
        out.append(_MARKER)
        pos = end
    out.append(text[pos:])
    return "".join(out)


# ---------------------------------------------------------------------- workbooks
# A cell is protected whole or not at all. The text of its block is searched as any document is; besides, every value is searched
# as it reads in the sheet, before JSON escapes anything in it, and so is what neighbouring cells only say together. Numbers of
# different cells are put together in one way only: groups that have the exact shape of a printed card number.
_PROVIDER_STARTS = ("sk-", "sk_", "pk_", "rk_", "pk-", "rk-", "xoxb_", "xoxp_", "ghp_", "gho_", "ghu_", "ghs_", "ghr_", "github_pat_", "glpat-", "AKIA", "ASIA", "AIza",
                    "xoxa-", "xoxb-", "xoxp-", "xoxr-", "xoxs-", "Bearer", "eyJ")
_MAY_GO_ON_RE = re.compile("(?<![A-Za-z0-9])(?:" + "|".join(map(re.escape, _PROVIDER_STARTS)) + "|(?:" + "|".join(
    sorted({re.escape(start[:n]) for start in _PROVIDER_STARTS for n in range(1, len(start))}, key=len, reverse=True)) + ")$)")
# What either guard takes for the token of a provider.
_PROVIDER_OF_BOTH_RE = re.compile(_PROVIDER_RE.pattern + r"|(?<![A-Za-z0-9])(?:[pr]k_test_[A-Za-z0-9]|[pr]k-[A-Za-z0-9_-]{4}|xox[bp]_)[A-Za-z0-9_-]*")
_TOKEN_CHARS_RE = re.compile(r"[A-Za-z0-9_\-./+=~&%$#@!^*]+")
_PEM_OPENS_RE = re.compile(r"-----(?:B(?:E(?:G(?:I(?:N[A-Z ]{0,64})?)?)?)?)?-{0,4}\s*$|(?<!-)-{1,4}\s*$")
_LABEL_RE = re.compile(r"key|secret|passw(?:or)?d|token", re.IGNORECASE)
_LABEL_WORDS_RE = re.compile(r"\b(api|access|auth|client|private|secret)[ \t]+(key|token|secret)\b", re.IGNORECASE)
_DELIMITER_RE = re.compile(r"\s*(?::=|=>|={1,2}|:)\s*")
_ENDS_WITH_DELIMITER_RE = re.compile(r"[\s*]*(?::=|=>|={1,2}|:)\s*$")
_DIGITS_AT_END_RE = re.compile(r"(?<![\w.,/-])(?<![0-9][ -])[0-9]{1,15}(?:[ -][0-9]{1,15}){0,4}(?=[ -]?$)")
_DIGITS_AT_START_RE = re.compile(r"[0-9]{1,15}(?:[ -][0-9]{1,15}){0,4}(?![\w-]|[.,/ ][0-9])")
_CARD_BEGINS_RE = re.compile(r"[3-6]|2(?:[2-7]|\Z)")
_CARD_LABEL_RE = re.compile(r"\b(?:card|pan|visa|master ?card|amex|maestro|rupay|credit|debit|cc)\b", re.IGNORECASE)
_NAME_GOES_ON_RE = re.compile(r"\s*[A-Za-z_-]{0,40}[\"']?\s*(?::=|=>|=|:)")  # the rest of a name, if any, and its delimiter
_RUN_AT_END_RE, _RUN_AT_START_RE = re.compile(r"[A-Za-z0-9]+$"), re.compile(r"[A-Za-z0-9]+")
_REGULAR_CODE_RE = re.compile(r"[A-Z0-9]+|[a-z0-9]+|[A-Z][a-z]{2,}[0-9]{1,4}[A-Z]?")
_CAMEL_WORD_RE = re.compile(r"[a-z]{0,2}(?:Mc|[A-Z][a-z]*[aeiouy][a-z]*){0,2}[A-Z][a-z]*[aeiouy][a-z]+|PhD|[BM]Sc|[kMG]Hz|[kMGT]Wh?")  # `MacBook`, `iPad`, `McDonald`
# The name of a product or a place: words and short capitals, then perhaps a number and what may follow it: `iPad`, `PS5`, `ZBook15`,
# `LatitudeE7450`, `iPhone15Pro`, `RTX4070Ti`, `WH1000XM5`, `LabA`; `Pixel9a`, `iPhone5S`; `S24`, `M3Pro`; or a model's number alone, `14700K`.
_WORD = r"(?:(?=[A-Z][a-z]{2})(?:[AEIOUY]|[A-Z][a-z]*[aeiouy])[a-z]*|[A-Z][aeiouy])(?![a-z])"
_NAME_RE = re.compile(
    rf"(?=[A-Za-z]*(?:[A-Z][a-z]{{2}}|[A-Z]{{2}}))(?:[a-z]|[A-Z](?=[A-Z][a-z]))?(?:{_WORD}(?:[A-Z](?![A-Za-z]))?|[A-Z]{{2,4}}(?![a-z]|[A-Z](?![a-z]))){{1,4}}"
    rf"(?:[0-9]{{1,5}}(?:{_WORD}){{0,2}}|[0-9]{{2,5}}[A-Z]{{1,2}}|[0-9]{{4}}[A-Z]{{2}}[0-9])?"
    rf"|(?=[a-z]?(?:[A-Z][a-z]+)*[A-Z][a-z]{{3}})[a-z]?(?:{_WORD}){{1,3}}[0-9]{{1,3}}(?:[a-z]|[A-Z]{{1,2}})|[A-Za-z][0-9]{{1,3}}|[A-Z][0-9]{{1,4}}{_WORD}|[0-9][A-Z]|[0-9]{{2,5}}(?:[A-Z]{{1,2}}|Ti|Pro)|[0-9]{{4}}[A-Z]{{2}}[0-9]")
# What else is a name among names: more numbers and capitals between words, or a maker's code: `AppleTV4K`, `WD40EFRX`, `STM32F103`.
_NAME_AMONG_NAMES_RE = re.compile(rf"(?=[A-Za-z0-9]*?[A-Z][a-z]{{2}})[a-z]?(?:{_WORD}|[A-Z]{{1,4}}(?![a-z])|[0-9]{{1,5}}){{1,6}}[a-z]?|[A-Z]{{1,4}}[0-9]{{1,5}}[A-Z]{{0,4}}[0-9]{{0,4}}")
_NAME_WORD_RE = re.compile(_WORD)
_CONSONANTS_RE = re.compile(r"[b-df-hj-np-tv-xz]{5}")
_NO_WORD_RE = re.compile(r"[^aeiouy]{5}|\A[a-f]+\Z", re.IGNORECASE)
_PLAIN_START_RE = re.compile(r"(?:[A-Z]?[a-z]+|[A-Z]+|[0-9]+)(?![A-Za-z0-9])")
_SHAPE = str.maketrans(dict.fromkeys("0123456789", "9") | dict.fromkeys("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ", "A"))
_HEX_RE = re.compile(r"[0-9a-f]+|[0-9A-F]+")
_VOWEL_RE = re.compile(r"[aeiouy]", re.IGNORECASE)
_NUMBERED_COLUMN_RE, _WORD_IN_CAPITALS_RE = re.compile(r"[A-Z]+[0-9]"), re.compile(r"[A-Z]+")
_PERIOD_RE = re.compile(r"(?:[1-4]Q|Q[1-4]|[12]H|H[12]|[0-9]{1,2}M|FY|CY)(?:FY|CY)?(?:(?:19|20)?[0-9]{2}[AEFBP]?)?", re.IGNORECASE)
_CARD_SHAPES = {(4, 4, 4, 4), (4, 6, 5)}
_TEXTS, _NUMBERS = ("text", "cached:text"), ("number", "cached:number")
_MAX_LABEL_CHARS, _MAX_PIECES, _MAX_JOINED_CHARS, _ROWS_LOOKED_AT, _MAX_RUN, _MAX_NAME = 80, 4, 512, 25, 64, 24


def _is_card(digits: str) -> bool:
    return (len(digits) == 16 or len(digits) == 15 and digits[:2] in ("34", "37")) and bool(
        chunk._PATH_IIN_RE.match(digits)) and chunk._luhn_ok(digits)


def _is_card_as_decimal(value: str) -> bool:
    """Whether a number that is not written as an integer (`4.111111111111111E+15`, `4111111111111111.0`) is a card number."""
    if value.isdigit() or sum(map(str.isdigit, value)) < 13:
        return False
    number = decimal.Decimal(value)
    if not number.is_finite() or not 12 <= number.adjusted() <= 18:  # so many digits, and no more: `1E999999` is never written out
        return False
    if number != number.to_integral_value():
        return False
    digits = str(int(number)).lstrip("-")
    return len(digits.rstrip("0")) >= 8 and chunk._PATH_IIN_RE.match(digits) is not None and chunk._luhn_ok(digits)


def _is_secret_value(value: str) -> bool:
    """Whether either guard finds anything in one text by itself."""
    raw = value.encode("utf-8")
    if found := _findings_of_both(raw):
        return True
    return _FOLDED_RE.search(value) is not None and bool(_folded_findings(raw, found) or _folded_cards(raw))


# Only what has one of these names and, after it, a delimiter can assign a credential.
_ASSIGNS_RE = re.compile(r"api[_-]?key|private[_-]?key|secret|passw(?:or)?d|token", re.IGNORECASE)
_ESCAPED_RE = re.compile(r'["\\\x00-\x1f]')  # what JSON writes in another way than it reads
_WIDE_STAMP_RE = re.compile(r"[0-9A-Z]{14}")
_VALUES_APART = '"\n"'  # as in the text of a block no rule reads a number, a name or a token across a quotation mark


def _values_to_judge(values: Iterable[str]) -> set[str]:
    """Those of these texts in which a guard may find something when it reads them by themselves that it does not find where they
    stand in the text of their block. There a value stands between quotation marks as it is, so what is a credential by its own
    characters is found there. Left are: a value that may assign one or begin a private key, whose end counts; one that JSON
    writes with escapes; and one that reads otherwise on one line. The latter two are searched together, not one by one."""
    judge: set[str] = set()
    alone: list[tuple[str, str]] = []  # (what is to be searched, the value it is of)
    for value in values:
        delimiter = max(value.rfind("="), value.rfind(":"))
        if "-----" in value or delimiter > 0 and (name := _ASSIGNS_RE.search(value)) and delimiter > name.start():
            judge.add(value)
            continue
        if _ESCAPED_RE.search(value):
            alone.append((value, value))
        if _FOLDED_RE.search(value) and ("Bearer" in value or _WIDE_STAMP_RE.search(value) or sum(map(value.count, "0123456789")) > 11):
            alone.append((_folded(value.encode("utf-8"))[0], value))
    if alone:
        begins, at = [], 1
        for text, _ in alone:
            begins.append(at)
            at += len(text.encode("utf-8")) + len(_VALUES_APART)
        for a, b in _findings_of_both(f'"{_VALUES_APART.join(text for text, _ in alone)}"'.encode("utf-8")):
            judge.update(value for _, value in alone[max(bisect.bisect_right(begins, a) - 1, 0):bisect.bisect_left(begins, b)])
    return judge


class _SheetCells:
    """The populated cells of one sheet in reading order, and how they lie to each other."""

    def __init__(self, cells: Sequence[_xlsx.Cell]):
        self.cells = cells
        self.row_of: list[int] = []  # of each cell, which populated row it is in
        self.starts: list[int] = []  # the first cell of each populated row
        self.below: dict[int, int] = {}  # the next cell of the same column, if no more than one row is left out
        self.above: dict[int, int] = {}
        last: dict[str, int] = {}
        for i, cell in enumerate(cells):
            if i == 0 or cells[i - 1].row != cell.row:
                self.starts.append(i)
            self.row_of.append(len(self.starts) - 1)
            if (j := last.get(cell.column)) is not None and cell.row - cells[j].row <= 2:
                self.below[j], self.above[i] = i, j
            last[cell.column] = i
        self.starts_set = frozenset(self.starts)

    def row(self, n: int) -> range:
        return range(self.starts[n], self.starts[n + 1] if n + 1 < len(self.starts) else len(self.cells))

    def right(self, i: int) -> int | None:
        return i + 1 if i + 1 < len(self.cells) and self.cells[i + 1].row == self.cells[i].row else None

    def chains(self, i: int) -> Iterable[list[int]]:
        """What may go on after a cell: the next ones as they are read, also in the next row, and those below it."""
        yield self.along(i)
        if len(down := self.down(i)) > 1:
            yield down

    def along(self, i: int) -> list[int]:
        return list(range(i, min(i + _MAX_PIECES, len(self.cells))))

    def down(self, i: int) -> list[int]:
        chain = [i]
        while len(chain) < _MAX_PIECES and (j := self.below.get(chain[-1])) is not None:
            chain.append(j)
        return chain


def _is_cased_as_a_word(piece: str) -> bool:
    return piece.islower() or piece.isupper() or piece.istitle() or _CAMEL_WORD_RE.fullmatch(piece) is not None


@functools.lru_cache(1 << 14)
def _looks_cut(piece: str) -> bool:
    """Whether letters and digits look like a part of a key rather than like a word or a number: they are mixed, or change
    between capitals and small letters as no word does, or are too few to tell, or have too few vowels, or are all hex digits."""
    if len(piece) <= 2 or not piece.isalpha():
        return len(piece) <= 2 or not piece.isdigit()
    return not _is_cased_as_a_word(piece) or _NO_WORD_RE.search(piece) is not None or (
        5 * len(_VOWEL_RE.findall(piece)) < len(piece))


@functools.lru_cache(1 << 14)
def _is_name(piece: str) -> bool:
    return len(piece) <= _MAX_NAME and _NAME_RE.fullmatch(piece) is not None and _CONSONANTS_RE.search(piece) is None and not (len(piece) > 5 and _HEX_RE.fullmatch(piece))


@functools.lru_cache(1 << 14)
def _may_be_name(piece: str) -> bool:
    return len(piece) <= _MAX_NAME and _NAME_AMONG_NAMES_RE.fullmatch(piece) is not None


def _said_by_names(piece: str) -> int:
    """How many characters of a piece are a name, or words of four letters and more in what is perhaps one: `Apple` of `AppleTV4K`."""
    return len(piece) if _is_name(piece) else sum(len(word) for word in _NAME_WORD_RE.findall(piece) if len(word) > 3)


def _is_plain(piece: str) -> bool:
    """Whether a piece says nothing for a key: digits, a name, or a word, unless it is a long one of hex digits."""
    return piece.isdigit() or _is_name(piece) or piece.isalpha() and _is_cased_as_a_word(piece) and not (len(piece) > 5 and _HEX_RE.fullmatch(piece))


def _goes_on(cell: _xlsx.Cell) -> bool:
    """Whether a cell beside or below a credential that reaches the edge of its cell looks like more of it."""
    value = cell.value.strip()
    if cell.kind in _NUMBERS:
        return value.isdigit() and len(value) <= 2
    if cell.kind not in _TEXTS or _TOKEN_CHARS_RE.fullmatch(value) is None:
        return False
    piece = "".join(_RUN_AT_START_RE.findall(value))
    return bool(piece) and (value.isdigit() or _looks_cut(piece))


def _more_of(sheet: _SheetCells, i: int, step: Callable[[int], int | None]) -> list[int]:
    """The cells after `i`, one `step` at a time, that look like more of the credential that ends it."""
    more: list[int] = []
    while len(more) < _MAX_PIECES - 1 and (j := step(more[-1] if more else i)) is not None and _goes_on(sheet.cells[j]):
        more.append(j)
    return more


def _split_tokens(sheet: _SheetCells, i: int) -> Iterable[int]:
    """The cells that make a provider's token together with the end of cell `i`, in which `_MAY_GO_ON_RE` is found."""
    for chain in sheet.chains(i):
        if len(chain) < 2:  # the last cell of the sheet: nothing goes on
            continue
        as_they_are = [sheet.cells[j].value for j in chain]
        first, *rest = ways = [value.strip() for value in as_they_are]
        for first, *rest in (ways, [f"{first} ", *rest]) if first.endswith("Bearer") else (ways, as_they_are) if ways != as_they_are else (ways,):
            begins, text = [0], first[-_MAX_JOINED_CHARS:]
            for value in rest:
                begins.append(len(text))
                text += value[:_MAX_JOINED_CHARS]
            for match in _PROVIDER_OF_BOTH_RE.finditer(text):
                a, b = match.span()
                if not a < begins[1] < b:
                    continue
                told = match[0]
                if told.startswith(("AKIA", "ASIA")) and (b not in begins and text[b:b + 1].isalnum() or told[4:].isalpha() or told[4:].isdigit()):
                    continue  # names of regions and periods in a row, not a key
                if told.startswith("Bearer") and not any(map(str.isdigit, told)):
                    continue
                for n in range(1, len(chain)):  # each that is needed, then those that look like more of it
                    needed = _PROVIDER_OF_BOTH_RE.match(text[:begins[n]], a) is None
                    if begins[n] >= b or not needed and not _goes_on(sheet.cells[chain[n]]):
                        break
                    yield from (i, chain[n])


def _split_key_block(sheet: _SheetCells, i: int) -> Iterable[int]:
    """All cells of a private key whose first line is divided between cells; to the end of the sheet if it has no last line."""
    if _PEM_OPENS_RE.search(sheet.cells[i].value) is None:
        return
    for chain in sheet.chains(i):
        for gap in ("", " "):
            if (match := _PEM_BEGIN_RE.search(gap.join(sheet.cells[j].value for j in chain))) and match.start() < len(sheet.cells[i].value):
                end = next((j for j in range(i, len(sheet.cells)) if "-----END" in sheet.cells[j].value), len(sheet.cells) - 1)
                yield from range(i, end + 1)
                return


def _has_cut_edge(value: str) -> bool:
    """Whether what begins or ends this text looks cut, but not only for being short: no key is looked for without such a piece."""
    if (word := _PLAIN_START_RE.match(value)) and _HEX_RE.fullmatch(word[0]) is None:  # as most of them begin
        if word.end() == len(value) or value[-1] in ".,;:!?)%":
            return False
        last = value[value.rfind(" ") + 1:]
        if last.isalpha() and (last.islower() or last.isupper()) and _HEX_RE.fullmatch(last) is None:
            return False
    value = value.strip(" \t\r\n\"'")
    first, last = _RUN_AT_START_RE.match(value[:_MAX_RUN]), value[-1:].isalnum() and _RUN_AT_END_RE.search(value[-_MAX_RUN:])
    return any(m and not _is_plain(m[0]) for m in (first, last))


class _SplitKeys:
    """Keys without a prefix that are divided between neighbouring cells. Letters and digits that end a cell are read on with
    those that begin the next one, if anything of them looks cut out of a key, and the rules of both guards for a random token judge
    what that makes. So numbers, words and names of products are never joined with each other. What a table is made of is no part
    of a key: a word, number or code among others of its kind in its column, one of a series (`1Q24`, `2Q24`), or a word of a sentence."""

    def __init__(self, sheet: _SheetCells, established: Collection[int] = ()):
        self.sheet, self.cells = sheet, sheet.cells
        self.established = established  # where the cells begin in which another rule found something
        self.runs: dict[tuple[int, bool], str] = {}
        self.ordinary: dict[tuple[int, bool, bool], bool] = {}
        self.columns: dict[str, list[int]] = {}
        self.place: list[int] = []  # of each cell, in its column
        self.of_names: dict[int, bool] = {}
        self.alike: dict[tuple[str, bool], dict[Any, list[int]]] = {}  # of a column, by what its cells are like: where they are

    def run(self, i: int, at_end: bool) -> str:
        """The letters and digits at an edge of a cell."""
        if (found := self.runs.get((i, at_end))) is None:
            cell, found = self.cells[i], ""
            value = cell.value.strip(" \t\r\n\"'")
            if cell.kind in _TEXTS:
                match = _RUN_AT_END_RE.search(value[-_MAX_RUN:]) if at_end else _RUN_AT_START_RE.match(value[:_MAX_RUN])
                found = match[0] if match else ""
            elif cell.kind in _NUMBERS and value.isdigit() and len(value) <= _MAX_RUN:
                found = value
            self.runs[i, at_end] = found
        return found

    def column(self, i: int) -> tuple[list[int], int]:
        """The cells of the column of a cell, and where it is among them."""
        if not self.columns:
            for j, cell in enumerate(self.cells):
                self.place.append(len(column := self.columns.setdefault(cell.column, [])))
                column.append(j)
        return self.columns[self.cells[i].column], self.place[i]

    def is_whole(self, i: int, run: str) -> bool:
        return len(run) == len(self.cells[i].value.strip(" \t\r\n\"'"))

    @staticmethod
    def kind(run: str) -> str:
        if run.isdigit():
            return "number"
        if run.isalpha():
            return "word" if _is_cased_as_a_word(run) else ""
        return "code" if _REGULAR_CODE_RE.fullmatch(run) else ""

    def is_ordinary(self, i: int, at_end: bool, down: bool) -> bool:
        if (known := self.ordinary.get((i, at_end, down))) is None:
            known = self.ordinary[i, at_end, down] = self._is_ordinary(i, at_end, down)
        return known

    def _is_ordinary(self, i: int, at_end: bool, down: bool) -> bool:
        run = self.run(i, at_end)
        if not (kind := self.kind(run)):
            return False
        if _PERIOD_RE.fullmatch(run) and kind == "code" or kind != "code" and not self.is_whole(i, run):
            return True
        beside = (j for j in (i - 1, i + 1) if 0 <= j < len(self.cells) and self.cells[j].row == self.cells[i].row)
        near = (self.run(j, at_end) for j in (*beside, self.sheet.above.get(i), self.sheet.below.get(i)) if j is not None)
        if kind == "word" and _HEX_RE.fullmatch(run) and any(not other.isdigit() and _HEX_RE.fullmatch(other) for other in near):
            return False  # `dead` beside `beefcafe12`
        name, (_, n) = self.cells[i].column, self.column(i)
        if (places := self.alike.get((name, at_end))) is None:
            places = self.alike[name, at_end] = {}
            for at, j in enumerate(self.columns[name]):
                other = self.run(j, at_end)
                like = self.kind(other)
                for what in (like, (like, len(other), other.isupper()) if like == "word" else other.translate(_SHAPE) if like == "code" else None):
                    places.setdefault(what, []).append(at)
        if kind == "word" and _looks_cut(run):  # `GBP` among `USD` and `EUR`, but not `dea` or `A` among words of any length
            same = [(kind, len(run) + more, run.isupper()) for more in (-1, 0, 1)]
        else:
            same = [run.translate(_SHAPE) if kind == "code" and not down and len(run) > 5 else kind]
        apart = _MAX_PIECES if down else 1  # what may be a part of the same key says nothing
        windows = (max(n - _ROWS_LOOKED_AT, 0), max(n - apart + 1, 0)), (n + apart, max(min(n + _ROWS_LOOKED_AT + 1, len(self.columns[name])), n + apart))
        alike = sum(bisect.bisect_left(at, stop) - bisect.bisect_left(at, start) for what in same if (at := places.get(what)) for start, stop in windows)
        if alike >= 2 and 2 * alike > sum(stop - start for start, stop in windows):
            return True
        return kind == "code" and any(len(other) == len(run) and self.kind(other) == kind  # one of a series
                                      and 1 <= sum(map(str.__ne__, other, run)) <= len(run) // 2 for other in near)

    def is_among_names(self, i: int) -> bool:
        """Whether most cells near this one in its column are names, those not counted that may be a part of the same key."""
        if (known := self.of_names.get(i)) is None:
            column, n = self.column(i)
            near = (*column[max(n - _ROWS_LOOKED_AT, 0):max(n - _MAX_PIECES + 1, 0)], *column[n + _MAX_PIECES:n + _ROWS_LOOKED_AT + 1])
            names = sum(_is_name(run) and not run.istitle() for run in (self.run(j, True) for j in near))
            known = self.of_names[i] = names >= 2 and 2 * names > len(near)
        return known

    def is_key(self, pieces: Sequence[str], held: Sequence[int]) -> bool:
        """The rule for a random token judges any of them; the others of the index, which take many a code or pair of words for a
        key, only what is made of text cells and is for the greater part cut out of something."""
        text = "".join(pieces)
        if len(text) < 8 or chunk._STAMP_RE_V3.fullmatch(text):
            return False
        doubtful = [(piece, j) for piece, j in zip(pieces, held) if not _is_plain(piece)]
        if all(_may_be_name(piece) for piece, _ in doubtful) and (
                2 * sum(map(_said_by_names, pieces)) >= len(text) or all(self.is_among_names(j) for _, j in doubtful)):
            return False  # names, words and numbers: what may be a name is one if the rest of it, or of its column, are names
        return chunk._random_body_token_v3(text) or (
            2 * sum(len(piece) for piece in pieces if _looks_cut(piece)) > len(text) and all(self.cells[j].kind in _TEXTS for j in held)
            and chunk.is_secret_like(text, version=3))

    def is_column_code(self, pieces: Sequence[str], held: Sequence[int], down: bool) -> bool:
        """Whether only a want of vowels makes a key of what is the code of a column and the word beside it or the value below it:
        `COLLSRC1` and `APPRCPT`, or `COLLSRC1` over `FF`, `FF`. Whatever else speaks for a credential goes before this, also if
        it takes the cell before these or the one after them to see it, or if another rule found something as near as a key may go on."""
        text, is_text = "".join(pieces), lambda j, run: self.cells[j].kind in _TEXTS and self.is_whole(j, run)
        if not (len(text) < 16 and len(set(pieces[1:])) == 1 and _WORD_IN_CAPITALS_RE.fullmatch(pieces[1])
                and _NUMBERED_COLUMN_RE.fullmatch(pieces[0]) and _HEX_RE.fullmatch(pieces[0][:-1]) is None
                and all(map(is_text, held, pieces))
                and not any(self.cells[j].start in self.established for j in (self.sheet.down if down else self.sheet.along)(held[0]))):
            return False
        i, last = held[0], held[-1]
        before = self.sheet.above.get(i) if down else i - 1 if i not in self.sheet.starts_set else None
        after = self.sheet.below.get(last) if down else self.sheet.right(last)
        first, end = (run if j is not None and is_text(j, run := self.run(j, True)) else "" for j in (before, after))
        return not any(chunk._random_body_token_v3(read) or chunk.has_secret_prefix_v2(read.lower()) or chunk._shannon_bits(read.lower()) >= 3.85
                       for read in (a + text + b for a in {"", first} for b in {"", end}))

    def beginning_at(self, first: int, chain: Iterable[int], down: bool) -> list[int]:
        """The cells of a key that begins at the end of `first` and goes on along `chain`."""
        if not (piece := self.run(first, True)) or self.is_ordinary(first, True, down):
            return []
        pieces, held = [piece], [first]
        done = alone = self.is_key(pieces, held)
        chain, scrambled = list(chain), lambda j, at_end: bool(run := self.run(j, at_end)) and not self.kind(run)
        for n, j in enumerate(chain):
            between = n + 1 < len(chain) and scrambled(held[-1], True) and scrambled(chain[n + 1], False) and not (  # then it is no word of its own
                _is_name(pieces[-1]) or _may_be_name(pieces[-1]) and self.is_among_names(held[-1]))
            if len(held) > 1 and not self.is_whole(held[-1], pieces[-1]) or not (piece := self.run(j, False)):
                break
            if done and not (_looks_cut(piece) or piece.isdigit() and self.cells[j].kind in _TEXTS) or not between and self.is_ordinary(j, False, down):
                break
            if not down and self.cells[j].row != self.cells[held[-1]].row and not (_looks_cut(piece) and _looks_cut(pieces[-1])):
                break  # the end of one row and the beginning of the next
            pieces.append(piece)
            held.append(j)
            # Four short codes in a row make a random token too easily, so a fourth piece counts only if capitals and small letters mix.
            done = done or (len(pieces) < _MAX_PIECES or not ("".join(pieces).isupper() or "".join(pieces).islower())) and self.is_key(pieces, held)
        if not done or len(held) < 2:
            return []
        if not alone and not _looks_cut(pieces[0]) and self.is_key(pieces[1:], held[1:]):
            pieces, held = pieces[1:], held[1:]  # a word before a key that is whole without it
        return [] if self.is_column_code(pieces, held, down) else held

    def cells_of_keys(self) -> Iterable[int]:
        tried: set[tuple[int, bool]] = set()
        for i, cell in enumerate(self.cells):
            if cell.kind not in _TEXTS or not _has_cut_edge(cell.value):
                continue
            along, up = list(range(max(i - _MAX_PIECES + 1, 0), i + 1)), [i]
            while len(up) < _MAX_PIECES and (j := self.sheet.above.get(up[-1])) is not None:
                up.append(j)
            for first, down in (*((j, False) for j in along), *((j, True) for j in up)):
                if (first, down) not in tried:
                    tried.add((first, down))
                    yield from self.beginning_at(first, (self.sheet.down if down else self.sheet.along)(first)[1:], down)


def _credential_name(text: str) -> str:
    """The name of a credential that a label ends with (`Database password:`, `API key`), else ""."""
    if len(text) > _MAX_LABEL_CHARS or _LABEL_RE.search(text) is None:
        return ""
    label = _LABEL_WORDS_RE.sub(r"\1_\2", _ENDS_WITH_DELIMITER_RE.sub("", text).rstrip(" \t*")) + ": "
    return next((m["name"] for m in _ASSIGN_RE.finditer(label) if m.end() == len(label)), "")


def _is_named_secret(name: str, cell: _xlsx.Cell, *, delimited: bool, plain: bool) -> bool:
    """Whether the value beside the label `name` is what it names. After `Password:` that is anything the guards take for a
    value. A label without a colon may just as well be the title of a column, so there the value has to look like a credential;
    under a password in a list of settings (`plain`) one word is enough."""
    if not delimited:
        word = cell.value.split(maxsplit=1)[0] if cell.value.strip() else ""
        mixed = len(word) >= 7 and any(map(str.isdigit, word)) and any(map(str.isalpha, word)) and cell.kind in _TEXTS
        one = plain and name.lower().startswith("passw") and word == cell.value.strip() and len(word) >= 6
        if not (mixed or one):
            return False
    text = f"{name}: {cell.value}"
    return bool(_scan_secret_char_intervals(text, "") or chunk.redact_source_bytes_v3(text.encode("utf-8"))[1])


def _named_secrets(sheet: _SheetCells) -> Iterable[int]:
    columns: dict[str, str] = {}  # column -> the credential its cells are, by the last label in it

    def value_at(name: str, i: int, step: Callable[[int], int | None], **how: bool) -> list[int]:
        """The cells from `i` on that are the value of `name`, which may be divided between them."""
        cell, more = sheet.cells[i], _more_of(sheet, i, step)
        if _is_named_secret(name, cell, **how):
            return [i, *more]
        whole = cell._replace(value=cell.value.strip() + "".join(sheet.cells[j].value.strip() for j in more))
        series = any(_PERIOD_RE.fullmatch(sheet.cells[j].value.strip()) for j in (i, *more))
        return [i, *more] if more and not series and _goes_on(cell) and _is_named_secret(name, whole, **how) else []

    for i, cell in enumerate(sheet.cells):
        name = _credential_name(cell.value) if cell.kind in _TEXTS else ""
        if not name:
            if (over := columns.get(cell.column)) and cell.kind in _TEXTS and _is_named_secret(over, cell, delimited=False, plain=False):
                yield i
            continue
        columns[cell.column] = name
        delimited, beside, below = _ENDS_WITH_DELIMITER_RE.search(cell.value) is not None, sheet.right(i), sheet.below.get
        if beside is not None and _DELIMITER_RE.fullmatch(sheet.cells[beside].value):
            delimited, beside = True, sheet.right(beside)
        if beside is None:  # nothing beside it: what is below it is its value
            under = below(i)
            if under is not None and _DELIMITER_RE.fullmatch(sheet.cells[under].value):
                delimited, under = True, below(under)
            if under is not None:
                yield from value_at(name, under, below, delimited=delimited, plain=delimited)
        elif not _credential_name(sheet.cells[beside].value):
            yield from (found := value_at(name, beside, sheet.right, delimited=delimited, plain=sheet.row_of[i] > 0))
            if found and sheet.right(found[-1]) is None:  # it may go on below, in rows that have nothing before it
                yield from _more_of(sheet, found[-1], lambda j: k if (k := below(j)) in sheet.starts_set else None)


def _split_names(sheet: _SheetCells, i: int) -> Iterable[int]:
    """The cells of an assignment whose name is divided before cell `i`, which has the rest of it and its delimiter (`pass`,
    `word: ...`), or nothing but the delimiter and the value."""
    for back, step in ((lambda j: j - 1 if j else None, sheet.right), (sheet.above.get, sheet.below.get)):
        chain = [i]
        while len(chain) < _MAX_PIECES and (j := back(chain[0])) is not None and sheet.cells[j].kind in _TEXTS:
            chain.insert(0, j)
            first, *rest = (sheet.cells[k].value.strip() for k in chain)
            first = first[-_MAX_LABEL_CHARS:]
            for gap in ("", " "):
                text = _LABEL_WORDS_RE.sub(r"\1_\2", gap.join((first, *rest)))  # which keeps the length
                for match in _ASSIGN_RE.finditer(text):
                    if not match.start() < len(first) or match.end("delimiter") <= len(text) - len(rest[-1]):
                        continue
                    if match.end() < len(text):  # the value begins here
                        if (end := _assignment_end(text, match, len(text))) is not None:
                            yield from chain
                            if end == len(text):
                                yield from _more_of(sheet, i, step)
                    elif (value := step(i)) is not None and _is_named_secret(match["name"], sheet.cells[value], delimited=True, plain=True):
                        yield from (*chain, value, *_more_of(sheet, value, step))


def _split_values(sheet: _SheetCells, i: int) -> Iterable[int]:
    """What goes on in the next cells of a credential that cell `i` assigns and that reaches the end of it."""
    value = sheet.cells[i].value.rstrip()
    if not (found := _assignment_intervals(value)) or found[-1][1] < len(value):
        return
    named = max(_ASSIGN_RE.finditer(value), key=re.Match.start)
    quote = _OPENING_QUOTE_RE.match(value, named.end())
    for step in (sheet.right, sheet.below.get):
        if quote and _TO_CLOSING_QUOTE[quote[1]].match(value, quote.end()) is None:  # to where the quotation ends, if it does soon
            chain, j = [], step(i)
            while j is not None and len(chain) < _MAX_PIECES - 1:
                chain.append(j)
                if quote[1] in sheet.cells[j].value:
                    yield from chain
                    break
                j = step(j)
        yield from _more_of(sheet, i, step)


class _Digits(NamedTuple):
    """Digits at an edge of a cell that may be a part of a card number."""
    groups: tuple[str, ...]
    whole: bool  # are they all of the cell
    text: bool  # and stored as text


def _edge_digits(cell: _xlsx.Cell, at_end: bool) -> _Digits | None:
    value = cell.value
    if cell.kind in _NUMBERS:
        return _Digits((value,), True, False) if value.isdigit() and len(value) <= 15 else None
    if value[-1 if at_end else 0:][:1].isalpha():
        return None
    if cell.kind not in _TEXTS or not (value := value.strip(" \t\r\n-")):
        return _Digits((), True, True) if "-" in cell.value and cell.kind in _TEXTS else None  # a hyphen between two groups
    if not value[-1 if at_end else 0].isdigit():
        return None
    match = (_DIGITS_AT_END_RE.search if at_end else _DIGITS_AT_START_RE.match)(value)
    return match and _Digits(tuple(_DIGIT_GROUP_RE.findall(match[0])), match[0] == value, True)


def _is_split_card(pieces: Sequence[_Digits], labelled: bool = False) -> bool:
    """Whether the digits of neighbouring cells are a valid card number, and are divided as one is: into its printed groups, also
    when a group is cut in two, or stored as nothing but digits in text cells. Beside or below a label that names a card (`labelled`)
    it is one however it is divided and stored."""
    groups = [group for piece in pieces for group in piece.groups]
    if not 15 <= sum(map(len, groups)) <= 16 or not _is_card("".join(groups)):
        return False
    if labelled or tuple(map(len, groups)) in _CARD_SHAPES or all(p.whole and p.text for p in pieces):
        return True
    if not all(p.text for p in pieces):
        return False
    joined = list(pieces[0].groups)
    for head, *tail in (piece.groups for piece in pieces[1:] if piece.groups):  # as if a group that is not full were cut
        joined[-1:] = [joined[-1] + head] if len(joined[-1]) < 4 else [joined[-1], head]
        joined += tail
    return tuple(map(len, joined)) in _CARD_SHAPES


def _split_cards(sheet: _SheetCells) -> Iterable[int]:
    cells = sheet.cells
    ends, at_start = [_edge_digits(cell, True) for cell in cells], functools.cache(lambda j: _edge_digits(cells[j], False))

    def pieces(chain: Sequence[int]) -> list[_Digits] | None:
        found = [ends[chain[0]], *(at_start(j) for j in chain[1:])]
        return None if None in found or not all(p.whole for p in found[1:-1]) else found

    @functools.cache
    def names_a_card(i: int) -> bool:
        """Whether the cell itself, the one before it in its row or the nearest text above it says that this is a card."""
        beside = (i - 1) if i and cells[i - 1].row == cells[i].row else None
        over = sheet.above.get(i)
        for _ in range(_MAX_PIECES):
            if over is None or ends[over] is None or not ends[over].whole:
                break
            over = sheet.above.get(over)
        return any(j is not None and cells[j].kind in _TEXTS and _CARD_LABEL_RE.search(cells[j].value[:_MAX_LABEL_CHARS]) for j in (i, beside, over))

    def is_one_of_many(chain: Sequence[int]) -> bool:
        """Whether the cells above and below are numbers too, of which most are no card: then this is a table, and chance."""
        columns, n = [cells[j].column for j in chain], sheet.row_of[chain[0]]
        cards = others = 0
        for step in (-1, 1):
            for m in range(n + step, n + step * (_ROWS_LOOKED_AT + 1), step):
                if not 0 <= m < len(sheet.starts):
                    break
                place = {cells[j].column: j for j in sheet.row(m)}
                beside = [place.get(column) for column in columns]
                if None in beside or not all(cells[j].value.strip().replace(" ", "").isdigit() for j in beside):
                    break
                found = pieces(beside)
                cards, others = (cards + 1, others) if found and _is_split_card(found) else (cards, others + 1)
        return others > cards

    size = lambda j: sum(map(len, piece.groups)) if (piece := at_start(j)) is not None else 99
    for i in range(len(cells)):
        if ends[i] is None or not ends[i].groups or not _CARD_BEGINS_RE.match("".join(ends[i].groups)):
            continue
        row, held = [i], sum(map(len, ends[i].groups))
        while len(row) < _MAX_PIECES and (j := sheet.right(row[-1])) is not None and (held := held + size(j)) <= 16:
            row.append(j)
            if held > 14 and (found := pieces(row)) and (_is_split_card(found) and not is_one_of_many(row)
                                                         or _is_split_card(found, True) and names_a_card(i)):
                yield from row
        down, held = [i], sum(map(len, ends[i].groups))
        while len(down) < _MAX_PIECES and (j := sheet.below.get(down[-1])) is not None and (held := held + size(j)) <= 16:
            down.append(j)
            if held < 15 or not (found := pieces(down)):
                continue
            if _is_split_card(found, True) and names_a_card(i):
                yield from down
            elif all(p.text for p in found) and _is_split_card(found):  # a column of numbers is no card number, whatever they are
                # A part of a longer column of digits is none either, unless it is written in groups as only a card is.
                over, under = sheet.above.get(i), sheet.below.get(j)
                longer = any(k is not None and (piece := ends[k]) and piece.text and piece.whole for k in (over, under))
                if not longer or any(len(p.groups) > 1 for p in found):
                    yield from down
        if ends[i].text and sheet.right(i) is None and i + 1 < len(cells) and cells[i + 1].column != cells[i].column and at_start(i + 1) is not None and at_start(i + 1).text:
            here, there = ([cells[j].column for j in sheet.row(n)] for n in (sheet.row_of[i], sheet.row_of[i + 1]))
            if not (len(here) >= 3 and here == there) and (found := pieces([i, i + 1])) and _is_split_card(found):
                yield from (i, i + 1)


_KEPT_JUDGMENTS = 8
_judgments: collections.OrderedDict[tuple[str, ...], Intervals] = collections.OrderedDict()  # of the workbooks judged last
_judgments_lock = threading.Lock()
_being_judged: dict[tuple[str, ...], threading.Lock] = {}


def workbook_findings(segments: Sequence[Any], *, source_id: str = "", file_sha256: str, extractor_spec_sha256: str) -> Intervals:
    """`_judge_workbook` of these segments. The index, its previews, the search for relationships and a delivery all ask for the
    same judgment of the same bytes, so those that came to their end are kept: by the file and the extractor the segments are of,
    the revisions of the guard, and the digest of all that was judged. When any of these is another, it is judged anew."""
    digest = hashlib.sha256()
    for part in segments:
        digest.update(f"{part.locator} {len(part.utf8_bytes)}\n".encode())
        digest.update(part.utf8_bytes)
    key = source_id, file_sha256, extractor_spec_sha256, GUARD_VERSION, _xlsx.GUARD_REVISION, digest.hexdigest()
    with _judgments_lock:
        if (known := _judgments.get(key)) is not None:
            _judgments.move_to_end(key)
            return known
        mine = _being_judged.setdefault(key, threading.Lock())
    with mine:  # who asks for the same meanwhile waits for it, and judges only if this fails
        try:
            with _judgments_lock:
                if (known := _judgments.get(key)) is not None:
                    return known
            found = _judge_workbook(segments, source_id)
            with _judgments_lock:
                _judgments[key] = found
                while len(_judgments) > _KEPT_JUDGMENTS:
                    _judgments.popitem(last=False)
            return found
        finally:
            with _judgments_lock:
                if _being_judged.get(key) is mine:
                    del _being_judged[key]


def _judge_workbook(segments: Sequence[Any], source_id: str) -> Intervals:
    """What is protected in the joined text of the blocks of a workbook, by the guard of deliveries and that of the index together:
    the whole of every cell and sheet name that holds a credential or a part of one, or stands for one beside its label. Both the
    index and every delivery use exactly this. Raises when a search does not end: then nothing was judged."""
    joined, offsets = chunk.derived_logical_document(segments)
    if not joined:
        return ()
    found = _coalesce([*_searched(joined, source_id)[2], *chunk.redact_source_bytes_v3(joined)[1]])
    protected: list[tuple[int, int]] = list(found)
    places: list[tuple[int, int]] = []  # every cell and sheet line, in order
    sheets: dict[int, list[_xlsx.Cell]] = {}
    names: dict[str, bool] = {}

    for part, at in zip(segments, offsets, strict=True):
        block = _xlsx.read_block(part.utf8_bytes, at)
        places.append((at, block.header_end))
        if block.name not in names:
            names[block.name] = _is_secret_value(block.name)
        if names[block.name]:
            protected.append(places[-1])
        places += [(cell.start, cell.end) for cell in block.cells]
        sheets.setdefault(block.index, []).extend(block.cells)
    ends = [end for _, end in places]
    for a, b in found:  # what was found in the text of the blocks takes in all of each cell that it touches
        for n in range(bisect.bisect_right(ends, a), len(places)):
            if places[n][0] >= b:
                break
            protected.append(places[n])
    established: set[int] = set()  # where what is protected begins
    counted = 0  # how much of it was looked at for that
    texts = {cell.value for cells in sheets.values() for cell in cells if cell.kind in _TEXTS}
    secret = {value for value in _values_to_judge(texts) if _is_secret_value(value)}
    labelled = _LABEL_RE.search("\0".join(texts)) is not None  # else no cell names a credential
    names_on = {value for value in texts if (":" in value or "=" in value) and _NAME_GOES_ON_RE.match(value)}
    for cells in sheets.values():
        sheet = _SheetCells(cells)
        protected += [(cell.start, cell.end) for cell in cells if (
            cell.value in secret if cell.kind in _TEXTS else cell.kind in _NUMBERS and len(cell.value) > 12 and _is_card_as_decimal(cell.value))]
        block_end = -1  # of the private key found last: nothing before that is looked through again
        for i, cell in enumerate(cells):
            if cell.kind in _TEXTS:
                if _MAY_GO_ON_RE.search(cell.value):
                    protected += [(cells[j].start, cells[j].end) for j in _split_tokens(sheet, i)]
                if i > block_end and ("-----" in cell.value or cell.value.rstrip().endswith("-")):
                    for block_end in _split_key_block(sheet, i):
                        protected.append((cells[block_end].start, cells[block_end].end))
                if cell.value in secret:
                    protected += [(cells[j].start, cells[j].end) for j in _split_values(sheet, i)]
                if cell.value in names_on:
                    protected += [(cells[j].start, cells[j].end) for j in _split_names(sheet, i)]
        protected += [(cells[j].start, cells[j].end) for j in (*(_named_secrets(sheet) if labelled else ()), *_split_cards(sheet))]
        established.update(start for start, _ in protected[counted:])
        counted = len(protected)
        protected += [(cells[j].start, cells[j].end) for j in _SplitKeys(sheet, established).cells_of_keys()]
    return _coalesce(protected)


def masked(joined: bytes, intervals: Iterable[tuple[int, int]]) -> bytes:
    """`joined` with blanks in place of `intervals`: of the same length, with the same lines."""
    out = bytearray(joined)
    for a, b in intervals:
        out[a:b] = b"\n".join(b" " * len(line) for line in joined[a:b].split(b"\n"))
    return bytes(out)


def shown_sheet_names(document: GuardedDocument, sheets: Sequence[_xlsx.Sheet]) -> tuple[str | None, ...]:
    """The name of each tab as it may be told, None for one that is protected, or all if not everything was judged."""
    if not sheets:  # of a PDF or Word file
        return ()
    if document.failed:
        return (None,) * len(sheets)
    lines: dict[int, list[tuple[int, int]]] = {}
    for locator, at in document.begins.items():
        lines.setdefault(_xlsx.parse_locator(locator)[0], []).append((at, document.joined.index(b"\n", at)))
    try:
        return tuple(None if _is_secret_value(sheet.name) or any(project_intervals(document.secrets, lines.get(sheet.index, ())))
                     else sheet.name for sheet in sheets)
    except Exception:
        return (None,) * len(sheets)


# ---------------------------------------------------------------------- one judgment per document
_REVISION = re.compile(r"<(?:[^\s<>/:]+:)?(?:ins|del|moveFrom|moveTo)[\s/>]")  # a tag that may record a change


class _Run(NamedTuple):
    """A stretch of the text of a Word file."""
    paragraph: int  # it is in
    begun: int  # the paragraph begun last, by which a change is placed: another one if a text box came between
    change: int  # the number of the change it belongs to, else 0
    inserted: bool
    deleted: bool
    extracted: bool  # does `extract_docx` give it
    text: str


class _RunReader:
    """An XML parser target: all text of a Word file, also what was deleted, and never a tree."""

    def __init__(self) -> None:
        self.runs: list[_Run] = []
        self.path: list[str] = []
        self.paragraphs: list[int] = []  # those that are open
        self.changes: list[tuple[str, int]] = []  # those that are open: (what, number)
        self.begun, self.changed, self.text = -1, 0, ""
        self.branch = extract.ShownBranch()

    @staticmethod
    def _name(tag: str) -> str:
        from .tensions import _W_SPACES

        return next((tag[len(space):] for space in _W_SPACES if tag.startswith(space)), "")

    def start_ns(self, prefix: str | None, uri: str) -> None:
        self.branch.start_ns(prefix, uri)

    def end_ns(self, _prefix: str | None) -> None:
        self.branch.end_ns()

    def start(self, tag: str, attrs: Mapping[str, str]) -> None:
        self.path.append(tag)
        self.branch.start(tag, attrs)
        self.text, name = "", self._name(tag)
        if name == "p":
            self.begun += 1
            self.paragraphs.append(self.begun)
        elif name in extract.DOCX_REMOVED + extract.DOCX_ADDED:
            self.changed += 1
            self.changes.append((name, self.changed))

    def data(self, data: str) -> None:
        self.text += data

    def end(self, tag: str) -> None:
        self.path.pop()
        self.branch.end(tag)
        name = self._name(tag)
        if name in ("t", "delText"):
            self.branch.text(self.text)
        if name == "p":
            self.paragraphs.pop()
        elif name in extract.DOCX_REMOVED + extract.DOCX_ADDED:
            self.changes.pop()
        elif not self.branch.hidden and (text := {"t": self.text, "delText": self.text, **extract.DOCX_MARKS}.get(name, "")):
            kinds, last = {kind for kind, _ in self.changes}, max(self.begun, 0)
            inserted, deleted = (not kinds.isdisjoint(names) for names in (extract.DOCX_ADDED, extract.DOCX_REMOVED))
            extracted = bool(name != "delText" and not deleted and self.paragraphs and self.path[-1] == extract._W + "r")
            if extracted or name in ("t", "delText") or self._name(self.path[-1]) == "r":  # a tab stop of a paragraph's layout is no text
                self.runs.append(_Run(self.paragraphs[-1] if self.paragraphs else last, last, self.changes[-1][1] if self.changes else 0,
                                      inserted, deleted, extracted, text))
        self.text = ""


def _tracked_findings(document: str, segments: Sequence[Any], begins: Mapping[str, int], source_id: str,
                      judged: Mapping[str, Intervals]) -> tuple[list[tuple[int, int]], set[str]]:
    """What only the tracked changes of a Word file show, in the bytes of its joined text, and the paragraphs it is in.
    Every change is told by itself, so a credential must not be told in parts either: one that is whole only before the
    changes, or only when what was deleted is read together with what is there. `judged` has what was found in texts that
    were searched already, in characters: readings that are the same text are searched once."""
    parser = ElementTree.XMLParser(target=(reader := _RunReader()))
    parser.feed(document)
    parser.close()
    runs = sorted(reader.runs, key=lambda run: run.paragraph)  # one paragraph after the other, as they are extracted
    size, places = collections.Counter(), {}  # size: of the extracted text of a paragraph so far
    for n, run in enumerate(runs):
        if run.extracted and (at := begins.get(f"docx:para={run.paragraph}")) is not None:
            places[n] = at + size[run.paragraph]
            size[run.paragraph] += len(run.text.encode())
    if any(size[int(part.locator.rpartition("=")[2])] != len(part.utf8_bytes) for part in segments):
        raise ValueError("the changes cannot be placed in the extracted text")
    found: list[tuple[int, int]] = []
    withheld: set[str] = set()
    judged = {"": (), **judged}
    for reads, apart in ((lambda run: True, False), (lambda run: not run.inserted, False), (lambda run: run.change, True)):
        chosen, starts, pieces, length = [n for n, run in enumerate(runs) if reads(run)], [], [], 0
        for before, n in zip([None, *chosen], chosen):  # `apart`: every change by itself, as it is told
            if before is not None:
                pieces.append("\n\n" if runs[n].paragraph != runs[before].paragraph else
                              "\n" if apart and runs[n].change != runs[before].change else "")
                length += len(pieces[-1])
            starts.append(length)
            pieces.append(runs[n].text)
            length += len(pieces[-1])
        if (text := "".join(pieces)) not in judged:
            judged[text] = _scan_secret_char_intervals(text, source_id)
        at, chars, size = -1, 0, 0  # findings are in order, so no run is measured twice: this far, in both units, in run `at`
        for a, b in judged[text]:
            for i in range(max(bisect.bisect_right(starts, a) - 1, 0), bisect.bisect_left(starts, b)):
                n, run = chosen[i], runs[chosen[i]]
                first, last = max(a - starts[i], 0), min(b - starts[i], len(run.text))
                if first < last:  # else it only touches what separates two of them
                    withheld |= {f"docx:para={run.paragraph}", f"docx:para={run.begun}"}
                    if n in places:
                        if i != at:
                            at, chars, size = i, 0, 0
                        start = size + len(run.text[chars:first].encode())
                        chars, size = last, start + len(run.text[first:last].encode())
                        found.append((places[n] + start, places[n] + size))
    return found, withheld


def guard_document(raw: bytes, *, source_id: str, segments: Sequence[Any] | None = None) -> GuardedDocument:
    """Search one document for credentials, once and whole: a raw file, or the extracted `segments` of the container `raw`
    joined to one text, so that no boundary of a page or paragraph hides one. Every paragraph of a Word file that holds a
    part of a credential, now or before its tracked changes, is withheld; of a workbook, whole cells are protected
    (`workbook_findings`). A search that fails protects everything."""
    if segments is None:
        joined, offsets, begins = raw, (), {"": 0}
    else:
        joined, offsets = chunk.derived_logical_document(segments)
        begins = {part.locator: at for part, at in zip(segments, offsets)}
    whole = ((0, len(joined)),) if joined else ()
    try:
        if segments is not None and chunk.container_kind(source_id) == "xlsx":
            found = workbook_findings(segments, source_id=source_id, file_sha256=hashlib.sha256(raw).hexdigest(),
                                      extractor_spec_sha256=extract.active_spec_sha256("xlsx"))
            return GuardedDocument(joined, begins, found, frozenset())
        whole_text, found, secrets = _searched(joined, source_id)
        withheld: set[str] = set()
        if segments is not None and chunk.container_kind(source_id) == "docx":
            text = extract._decode_docx_xml(extract._read_docx_part(raw)[0])
            if _REVISION.search(text):
                more, withheld = _tracked_findings(text, segments, begins, source_id, {whole_text: found})
                secrets = _coalesce([*secrets, *more])
            spans = [(at, at + len(part.utf8_bytes)) for part, at in zip(segments, offsets)]
            withheld |= {part.locator for part, cuts in zip(segments, project_intervals(secrets, spans)) if cuts}
            if whole and secrets == whole:
                withheld.add(EVERY_PART)
    except Exception:
        return GuardedDocument(joined, begins, whole, frozenset({*begins, EVERY_PART} if segments is not None else ()), True)
    return GuardedDocument(joined, begins, secrets, frozenset(withheld))


def project_intervals(intervals: Intervals, spans: Sequence[tuple[int, int]]) -> tuple[Intervals, ...]:
    """For each span, which may overlap others, the parts of `intervals` that are in it, counted from its beginning."""
    intervals = _coalesce(list(intervals))
    ends = [end for _, end in intervals]
    out: list[Intervals] = []
    for start, stop in spans:
        if not 0 <= start <= stop:
            raise ValueError("a span that names no place in the document")
        cuts: list[tuple[int, int]] = []
        for i in range(bisect.bisect_right(ends, start), len(intervals) if start < stop else 0):
            a, b = intervals[i]
            if a >= stop:
                break
            cuts.append((max(a, start) - start, min(b, stop) - start))
        out.append(tuple(cuts))
    return tuple(out)


# ---------------------------------------------------------------------- excerpts
_MARKER = "[REDACTED]"
_SPACE_RE = re.compile(rf"[{_GAP}]+")
_FOLDED_RE = re.compile(rf"[{_GAP}]{{2,}}|(?! )[{_GAP}]")  # the white space that looks different on one line
_MAX_EXCERPT_PASSES, _EDGE_CHARS, _NEAR_BYTES = 8, 128, 4096
_ROWS_APART = "; "  # where two rows of a table meet on one line: no rule reads a number across it
# What a field of a table of numbers is: a number, a date or time, or one short word.
_FIELD_KINDS = tuple((kind, re.compile(rule)) for kind, rule in (
    ("number", r"[-+]?[$\u20ac\u00a3\u00a5]?(?:[0-9]+(?:[.,][0-9]+)*\.?|\.[0-9]+)(?:[eE][-+]?[0-9]{1,3})?%?"),
    ("date", r"(?:[0-9]{4}[-/][0-9]{1,2}[-/][0-9]{1,2}|[0-9]{1,2}[-/][0-9]{1,2}[-/][0-9]{2,4})(?:[T ][0-9]{1,2}:[0-9:.]+(?:Z|[-+][0-9:]+)?)?"
             r"|[0-9]{1,2}:[0-9]{2}(?::[0-9.]+)?"),
    ("word", r"[^\W\d][\w.&%+/-]{0,15}"), ("", r"")))


def _are_rows(before: str, row: str) -> bool:
    """Whether two lines are rows of one table of numbers, not prose with as many commas: three fields or more, each short, of
    the same kind as the one above it, and most of them numbers or dates. Numbers that begin both are about as long."""
    for mark in "\t|;,":
        above, below = ([field.strip(" \"'") for field in line.split(mark)] for line in (before, row))
        if len(above) != len(below) or len(above) < 3:
            continue
        kinds = [[next((kind for kind, rule in _FIELD_KINDS if rule.fullmatch(field)), None) for field in line] for line in (above, below)]
        if (all(a is not None and b is not None and (a == b or not a or not b) for a, b in zip(*kinds))
                and all(2 * sum(kind in ("number", "date") for kind in line) > len(line) for line in kinds)
                and kinds[0][0] == kinds[1][0] and (kinds[0][0] != "number" or abs(len(above[0]) - len(below[0])) <= 1)):
            return True
    return False


def _row_breaks(text: str) -> set[int]:
    """Where the line breaks are that part two rows of a table: the number that ends one and the number or date that begins
    the next are two fields, not one card."""
    breaks: set[int] = set()
    if re.search(r"[0-9]\r?\n[0-9]", text) is None:
        return breaks
    at, before = 0, ""
    for line in text.split("\n"):
        row = line.removesuffix("\r")
        if before[-1:].isdigit() and row[:1].isdigit() and _are_rows(before, row):
            breaks.add(end)
        end, at, before = at + len(row), at + len(line) + 1, row
    return breaks


def _on_one_line(text: str) -> str:
    breaks = _row_breaks(text)
    return _SPACE_RE.sub(lambda gap: _ROWS_APART if gap.start() in breaks else " ", text).strip()


def _cut_out(raw: bytes, cuts: Iterable[tuple[int, int]], marker: bytes = _MARKER.encode()) -> bytes:
    out, at = [], 0
    for a, b in cuts:
        out += [raw[at:a], marker]
        at = b
    return b"".join((*out, raw[at:]))


def _findings_of_both(raw: bytes) -> Intervals:
    """What the guard of deliveries and that of the index find in `raw`. Raises when one of them fails."""
    return _coalesce([*_searched(raw)[2], *chunk.redact_source_bytes_v3(raw)[1]])


def _folded(raw: bytes) -> tuple[str, Callable[[int], int]] | None:
    """`raw` on one line, as excerpts are, and what tells the place in `raw` of a byte of that; None if it is on one already."""
    text = raw.decode("utf-8", "surrogateescape")
    size = len if text.isascii() else lambda part: len(part.encode("utf-8", "surrogateescape"))
    pieces, folded, original = [], [0], [0]  # the stretches left as they were begin at `folded` there, at `original` here
    pos, breaks = 0, _row_breaks(text)
    for gap in _FOLDED_RE.finditer(text):
        kept, space = text[pos:gap.start()], _ROWS_APART if gap.start() in breaks else " "
        pieces += [kept, space]
        length = size(kept)
        folded.append(folded[-1] + length + len(space))
        original.append(original[-1] + length + size(gap[0]))
        pos = gap.end()
    if not pieces:
        return None
    pieces.append(text[pos:])

    def place(at: int) -> int:
        i = bisect.bisect_right(folded, at) - 1
        return original[i] + at - folded[i]

    return "".join(pieces), place


def _folded_findings(joined: bytes, found: Intervals) -> Intervals:
    """What either guard finds only once the document is on one line, in the bytes of `joined`. What was `found` already is
    replaced by a mark that no rule reads as text, so that it neither counts again nor grows."""
    masked, at = [], 0
    for a, b in found:
        masked += [joined[at:a], b"^" * (b - a)]
        at = b
    if (line := _folded(b"".join((*masked, joined[at:])))) is None:
        return ()
    text, place = line
    return tuple((place(a), place(b)) for a, b in _findings_of_both(text.encode("utf-8", "surrogateescape")))


def _folded_cards(joined: bytes) -> Intervals:
    """The whole of every card that is one only on one line, also where a guard found a part of it (`411111111111\\n1111`)."""
    if (line := _folded(joined)) is None:
        return ()
    text, place = line
    return tuple((place(a), place(b)) for a, b in _byte_intervals(text, _coalesce(_pan_intervals(text))))


def is_clean_passage(data: bytes, start: int, end: int) -> bool:
    """Whether neither guard finds anything in these bytes, read by themselves, as they are or on one line, or together with
    what is near them in `data`, so that no cut hides a number. Of what is near only cards are looked for on one line: no
    other rule stops at a line break, and a value would run on into the passage. A search that fails finds something."""
    try:
        part, first = data[start:end], max(start - _NEAR_BYTES, 0)
        near = data[first:end + _NEAR_BYTES]
        return not (_findings_of_both(part) or _folded_findings(part, ())
                    or any(project_intervals([*_findings_of_both(near), *_folded_cards(near)], [(start - first, end - first)])))
    except Exception:
        return False


def _excerpt(text: str, cap: int, *, whole: bool) -> tuple[str, bool]:
    """`text`, which is on one line and has no known secret, as at most `cap` characters, and whether nothing was taken out
    of them. A cut can make a credential of what was none, so all but a `whole` text is searched again until nothing is found."""
    line, cut, untouched = text, False, True
    for _ in range(_MAX_EXCERPT_PASSES):
        if len(line) > cap - cut:
            line, cut = line[:cap - 1].rstrip(), True
        if whole and not cut:
            return line, untouched
        raw = line.encode("utf-8")
        if not (found := _findings_of_both(raw)):
            return line + "\u2026" * cut, untouched
        line, untouched = _cut_out(raw, found).decode("utf-8"), False
    return _MARKER, False


def _guard_previews(document: GuardedDocument, units: Sequence[Any], title_rule: re.Pattern[str] | None,
                    preview_chars: int, scope_chars: int) -> tuple[GuardedPreviews, bool]:
    joined, begins, secrets, withheld, _ = document
    spans = [(begins[u.locator] + u.byte_start, begins[u.locator] + u.byte_end) for u in units]
    workbook = next(iter(begins), "").startswith("xlsx:")  # then `secrets` has what the guard of the index finds already
    found = secrets if workbook else _coalesce([*secrets, *chunk.redact_source_bytes_v3(joined)[1]])
    protected: list[tuple[int, int]] = []
    for a, b in _coalesce([*found, *_folded_findings(joined, found), *_folded_cards(joined)]):
        if protected and joined[protected[-1][1]:a].isspace():  # the index takes out the lines of a value, not the breaks
            a = protected.pop()[0]
        protected.append((a, b))
    projected = project_intervals(tuple(protected), spans)
    blank = lambda at: not joined[at:at + 1].strip()  # also at the end of the document
    shown, clean, title = [], "", ""
    for n, (unit, (start, end), cuts) in enumerate(zip(units, spans, projected, strict=True)):
        raw = joined[start:end]
        try:
            raw.decode("utf-8")
            passed = not cuts and unit.locator not in withheld
        except UnicodeDecodeError:
            passed = False
        line = _on_one_line(_cut_out(raw, cuts).decode("utf-8", "replace"))
        torn = [start > 0 and not (blank(start - 1) or blank(start)), not (blank(end - 1) or blank(end))]  # inside a word
        excerpt, untouched = _excerpt(line, preview_chars, whole=not (cuts or any(torn)))
        if passed and torn[1] and len(line) > preview_chars:  # what the excerpt does not reach
            untouched = untouched and not _findings_of_both(line[-_EDGE_CHARS:].partition(" ")[2].encode("utf-8"))
        shown.append(excerpt)
        clean += "01"[passed and untouched]
        if n == 0 and title_rule is not None and unit.locator not in withheld:
            text = _cut_out(raw, cuts, b"  ").decode("utf-8", "replace")
            if (named := title_rule.search(text)) is not None:
                title, whole = _excerpt(_on_one_line(named[1].rstrip("# \t\r\"'")), scope_chars, whole=False)
                title = title if whole else ""
    return GuardedPreviews(title, tuple(shown), clean), not (protected or withheld)


def _judged_previews(document: GuardedDocument, units: Sequence[Any], *, source_id: str, title_rule: re.Pattern[str] | None,
                     preview_chars: int, scope_chars: int) -> tuple[GuardedPreviews, bool]:
    """`guard_previews`, and whether all of `document` was judged and nothing anywhere in it is protected."""
    failed = document.failed
    if not units:
        return GuardedPreviews("", (), "", failed), False
    try:
        if not failed and not is_secret_path(source_id):
            return _guard_previews(document, units, title_rule, preview_chars, scope_chars)
    except Exception:  # what was not judged to its end is not shown
        failed = True
    return GuardedPreviews("", (_MARKER,) * len(units), "0" * len(units), failed), False


def guard_previews(document: GuardedDocument, units: Sequence[Any], *, source_id: str,
                   title_rule: re.Pattern[str] | None, preview_chars: int, scope_chars: int) -> GuardedPreviews:
    """An excerpt on one line of each unit of `document`, its title, and which units are clean from end to end: their bytes
    are UTF-8, and neither guard finds anything in them, as they are or on one line. Both guards read the whole document,
    so what is split between units is found in each. When one fails nothing is shown and nothing is clean."""
    return _judged_previews(document, units, source_id=source_id, title_rule=title_rule, preview_chars=preview_chars,
                            scope_chars=scope_chars)[0]


# ---------------------------------------------------------------------- excerpts of a large raw file
# A large file can be judged by what is near a passage if nothing in it reaches further. Only a private key and the value of an
# assignment have no end that is known beforehand, so a file with a beginning of either is read whole. All else ends at a line
# that begins, indented or not, with a mark or a word that no rule reads as part of a number, a token or a row of a table. What
# is found on both sides of white space is joined over it, so a word that a guard may itself protect is not such a word.
_WHOLE_SCAN_BYTES, _CUT_BYTES = 64 * 1024, 4096
_CUT_RE = re.compile(
    rb"\n(?=[ \t]*(?:[#();<>|{}*]|"
    rb"(?!(?i:bearer |akia|apikey[a-z]{3}|[a-f]{8,} ))"
    rb"(?:(?=[A-Za-z]{1,9} )|(?=(?:[A-Za-z]*[AEIOUYaeiouy]){3}))"
    rb"[A-Za-z]{1,11} ))"
)
# More than both guards take for a name and its delimiter, also once a finding beside it is masked.
_PREFLIGHT_ASSIGN_RE = re.compile(
    r"(?:api[_-]?key[0-9_-]?+[A-Za-z0-9_-]{0,64}+|"
    r"secret[_-]?key?|"
    r"(?:private[_-]?key|passw(?:or)?d|secret|token)"
    r"(?:[_-][A-Za-z0-9_-]{0,64}+)?+)"
    rf"""["']?[{_GAP}]*+[:=]""",
    re.IGNORECASE,
)


def _cuts(raw: bytes, low: int, high: int) -> Iterator[int]:
    """The places to cut after `low` and up to `high`, in order. What follows a place is read as far as it takes, also past `high`."""
    while (low := raw.find(b"\n", low, high) + 1) > 0:
        if _CUT_RE.match(raw, low - 1):
            yield low


def _neighborhoods(raw: bytes, units: Sequence[Any], source_id: str) -> Intervals | None:
    """Stretches of a raw file that hold `units`, in which both guards find what they find there in the whole of it. None if
    that is not certain."""
    size = len(raw)
    if size <= _WHOLE_SCAN_BYTES or chunk.container_kind(source_id) is not None or not all(
            isinstance(u, chunk.RawUnit) and u.kind == "raw" and not u.locator and 0 <= u.byte_start < u.byte_end <= size for u in units):
        return None
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return None
    if "-----BEGIN" in text or _PREFLIGHT_ASSIGN_RE.search(text):
        return None
    around: list[tuple[int, int]] = []
    for u in units:  # as far as is allowed on both sides, and never up to the edge of the passage itself
        start, end = 0, size
        if u.byte_start > _CUT_BYTES:
            start = next(_cuts(raw, u.byte_start - _CUT_BYTES - 1, u.byte_start - 1), 0)
            if not start:
                return None
        if size - u.byte_end > _CUT_BYTES:
            end = max(_cuts(raw, u.byte_end, u.byte_end + _CUT_BYTES), default=0)
            if not end:
                return None
        around.append((start, end))
    windows = _coalesce(around)
    for start, end in windows:
        # On one line a stretch reads as in the whole file if it has a line break too, and digits are only those of ASCII.
        near = raw[start:end].decode("utf-8")
        if end - start == size or _CUT_RE.search(raw, start, end) is None or (
                not near.isascii() and any(c.isdigit() and not c.isascii() for c in near)):
            return None
    return windows


def _raw_previews(raw: bytes, units: Sequence[Any], *, source_id: str, preview_chars: int, scope_chars: int) -> tuple[GuardedPreviews, bool]:
    """What `guard_previews` makes of these units of a raw file, without a title, and whether all of the file was judged and has
    nothing that is protected. Of a large file only what is near the units is read, where that comes to the same."""
    caps = {"source_id": source_id, "title_rule": None, "preview_chars": preview_chars, "scope_chars": scope_chars}
    if (windows := _neighborhoods(raw, units, source_id)) is None:
        return _judged_previews(guard_document(raw, source_id=source_id), units, **caps)
    made: dict[int, tuple[str, str]] = {}
    for start, end in windows:
        inside = [n for n, u in enumerate(units) if start <= u.byte_start < end]
        judged = guard_previews(guard_document(raw[start:end], source_id=source_id), [
            dataclasses.replace(units[n], byte_start=units[n].byte_start - start, byte_end=units[n].byte_end - start) for n in inside], **caps)
        if judged.failed:
            return GuardedPreviews("", (_MARKER,) * len(units), "0" * len(units), True), False
        made.update(zip(inside, zip(judged.shown, judged.clean, strict=True), strict=True))
    return GuardedPreviews("", tuple(made[n][0] for n in range(len(units))), "".join(made[n][1] for n in range(len(units)))), False
