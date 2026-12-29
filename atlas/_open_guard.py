"""High-precision whole-document secret detection for content delivery.

Indexing custody is intentionally separate: these intervals guard text and byte
spans immediately before they are returned or used to build a delivery excerpt.
`guard_document` judges one whole document, once; `project_intervals` places what it
found in any part of it, and `guard_previews` makes the excerpts of its passages.
"""
from __future__ import annotations

import bisect
import collections
import re
from typing import Any, Callable, Iterable, Mapping, NamedTuple, Sequence
from xml.etree import ElementTree

from . import chunk, extract

GUARD_VERSION = "open-guard-v3"
EVERY_PART = "*"  # in `GuardedDocument.withheld`: also the parts that have no text of their own

Intervals = tuple[tuple[int, int], ...]


class GuardedDocument(NamedTuple):
    """One document as it was searched for credentials."""
    joined: bytes  # a raw file as it is, or the parts of a PDF or Word file as one text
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
    intervals.extend(match.span() for match in _ALNUM_RE.finditer(text)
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


# ---------------------------------------------------------------------- one judgment per document
_REVISION = re.compile(r"<(?:[^\s<>/:]+:)?(?:ins|del)[\s/>]")  # a tag that may record a change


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

    @staticmethod
    def _name(tag: str) -> str:
        from .tensions import _W_SPACES

        return next((tag[len(space):] for space in _W_SPACES if tag.startswith(space)), "")

    def start(self, tag: str, _attrs: Mapping[str, str]) -> None:
        self.path.append(tag)
        self.text, name = "", self._name(tag)
        if name == "p":
            self.begun += 1
            self.paragraphs.append(self.begun)
        elif name in ("ins", "del"):
            self.changed += 1
            self.changes.append((name, self.changed))

    def data(self, data: str) -> None:
        self.text += data

    def end(self, tag: str) -> None:
        self.path.pop()
        name = self._name(tag)
        if name == "p":
            self.paragraphs.pop()
        elif name in ("ins", "del"):
            self.changes.pop()
        elif text := {"t": self.text, "delText": self.text, "tab": "\t", "br": "\n"}.get(name, ""):
            kinds, last = {kind for kind, _ in self.changes}, max(self.begun, 0)
            extracted = bool(name != "delText" and "del" not in kinds and self.paragraphs and self.path[-1] == extract._W + "r")
            if extracted or name in ("t", "delText"):  # a tab stop of a paragraph's layout is no text
                self.runs.append(_Run(self.paragraphs[-1] if self.paragraphs else last, last, self.changes[-1][1] if self.changes else 0,
                                      "ins" in kinds, "del" in kinds, extracted, text))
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
    part of a credential, now or before its tracked changes, is withheld. A search that fails protects everything."""
    if segments is None:
        joined, offsets, begins = raw, (), {"": 0}
    else:
        joined, offsets = chunk.derived_logical_document(segments)
        begins = {part.locator: at for part, at in zip(segments, offsets)}
    whole = ((0, len(joined)),) if joined else ()
    try:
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
                    preview_chars: int, scope_chars: int) -> GuardedPreviews:
    joined, begins, secrets, withheld, _ = document
    spans = [(begins[u.locator] + u.byte_start, begins[u.locator] + u.byte_end) for u in units]
    found = _coalesce([*secrets, *chunk.redact_source_bytes_v3(joined)[1]])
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
    return GuardedPreviews(title, tuple(shown), clean)


def guard_previews(document: GuardedDocument, units: Sequence[Any], *, source_id: str,
                   title_rule: re.Pattern[str] | None, preview_chars: int, scope_chars: int) -> GuardedPreviews:
    """An excerpt on one line of each unit of `document`, its title, and which units are clean from end to end: their bytes
    are UTF-8, and neither guard finds anything in them, as they are or on one line. Both guards read the whole document,
    so what is split between units is found in each. When one fails nothing is shown and nothing is clean."""
    failed = document.failed
    if not units:
        return GuardedPreviews("", (), "", failed)
    try:
        if not failed and not is_secret_path(source_id):
            return _guard_previews(document, units, title_rule, preview_chars, scope_chars)
    except Exception:  # what was not judged to its end is not shown
        failed = True
    return GuardedPreviews("", (_MARKER,) * len(units), "0" * len(units), failed)
