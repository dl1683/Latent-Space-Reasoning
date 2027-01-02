"""Witnessed relationships between sources, kept in a sidecar bound to one exact snapshot generation.

`VERIFIED` edges are read off the bytes: a path or declared identifier that one source spells out, an explicit and
un-negated "this supersedes that", a Word tracked change, or a Python call of a symbol its own definition marks as
deprecated. Everything uncertain is a `CANDIDATE`: a lead to check, never a fact, and nothing here promotes one.

An edge is one flat record and is never changed in place:
    {id, channel, kind, src, dst, detail}, each end {source_id, sha256, span, digest, quote}
`span` is a byte range of the raw file and `digest` its SHA-256; a null `span` means the whole file. `quote` is a short
redacted excerpt. The direction is citing -> cited, superseding -> superseded, caller -> definition; a tracked change
has the same source at both ends. `id` depends only on that content, so a rebuild gives the same ids.

A PDF or Word file is searched for references only when the caller supplies its extracted text. A passage of it cannot
be a range of raw bytes, so such an end has a null `span` and says where the passage is in `derived`:
    {locator, utf8_start, utf8_end, derived_span_sha256}
the fields `extract.verify_derived_span` takes. Without that text either kind of file can still be the target of an edge.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
import math
import posixpath
import re
import sys
import time
import warnings
from bisect import bisect_left, bisect_right
from collections import Counter
from typing import Any, Callable, Iterable, Iterator, Mapping, NamedTuple
from urllib.parse import unquote
from xml.etree import ElementTree as ET

from .chunk import _STOPWORDS_V2
from ._open_guard import GUARD_VERSION
from .extract import DOCX_ADDED, DOCX_MARKS, DOCX_REMOVED, ShownBranch
from .traces import Generation, TraceError, _hex, _require, _Sidecar

POLICY_VERSION = f"tensions-policy-7:{GUARD_VERSION}"  # raise it whenever an extractor changes what it would find
MAX_TENSIONS, MAX_PER_SOURCE, MAX_INLINE_DOCS, MAX_REVISIONS = 4096, 256, 32, 128
MAX_TEXT_BYTES, MAX_PYTHON_BYTES, MAX_XML_ELEMENTS = 2 * 1024 * 1024, 512 * 1024, 1_000_000
MAX_INLINE_PYTHON_BYTES = 64 * 1024
HEAD_CHARS, MAX_WITNESS, MAX_SENTENCE, MAX_QUOTE, MAX_CLAIM_QUOTE = 4096, 400, 2000, 120, 240
MAX_HELD_TEXT = 8 * 1024 * 1024  # extracted text kept between the two passes, so that few containers are read twice
MAX_INLINE_S = 0.25  # how long one `update_incremental` may search before it leaves the rest to `reconcile_full`
SECRETS_S, PARSE_S, SEARCH_S = 3.5e-6, 2e-6, 2e-7  # seconds per byte, measured: steps too long to interrupt are not begun without room
VERIFIED_RANK = {"explicit_reference": 0, "ooxml_track_changes": 1, "ast_deprecation_witness": 2, "explicit_supersession": 3}
NLI_KINDS = ("nli_contradiction", "nli_entailment")
CANDIDATE_KINDS = {*NLI_KINDS, "explicit_supersession", "ast_deprecation_witness", "ast_signature_mismatch"}
_RETRY = ("changed_since_indexed", "not_supplied", "extracted_from_other_bytes")  # reasons that may be gone next time
_UNREADABLE = (ValueError, SyntaxError, LookupError, OSError, RecursionError, MemoryError)
_QUERY_WORD_RE = re.compile(r"\w+")
_QUERY_CAMEL_RE = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|[0-9]+")


def _query_tokens(text: str) -> set[str]:
    tokens: set[str] = set()
    for match in _QUERY_WORD_RE.finditer(text):
        word = match.group(0)
        pieces = [word] if word.isalnum() else []
        for snake in filter(None, word.split("_")):
            if snake.isalnum():
                pieces.append(snake)
            pieces.extend(_QUERY_CAMEL_RE.findall(snake))
        for piece in pieces:
            low = piece.lower()
            if (len(low) >= 2 or not low.isascii()) and low not in _STOPWORDS_V2:
                tokens.add(low)
    return tokens


# --- one source and its witnesses ---

def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _clean(text: str, cap: int = MAX_QUOTE) -> str:
    """`text` on one line, redacted like every stored annotation, then shortened; empty when it looks like a credential."""
    from ._open_guard import redact_text_for_delivery
    from .working_state import clean_annotation

    try:
        while text != (text := clean_annotation(text, "quote", 4 * MAX_SENTENCE)):
            pass
    except ValueError:
        return ""
    text = redact_text_for_delivery(text)
    return text if len(text) <= cap else text[:cap - 1] + "…"


def _why(exc: BaseException) -> str:
    """The reason to skip a source; an owner that is stopping is never mistaken for an unreadable file."""
    if isinstance(exc, InterruptedError):
        raise exc
    return str(getattr(exc, "reason", type(exc).__name__))


def _whole(source_id: str, sha256: str) -> dict[str, Any]:
    return {"source_id": source_id, "sha256": sha256, "span": None, "digest": sha256, "quote": ""}


class _OutOfTime(Exception):
    pass


class _Budget:
    """The wall time one call may spend; None is without limit."""

    def __init__(self, seconds: float | None = None):
        self.end = math.inf if seconds is None else time.monotonic() + seconds

    def check(self, ahead_s: float = 0.0) -> None:
        """Stop here when the time is up, or when the next step, about `ahead_s` long, would pass it."""
        if self.end < math.inf and time.monotonic() + ahead_s >= self.end:
            raise _OutOfTime


class SourceFacts(NamedTuple):
    """What an edge that points at a source needs to know about it."""
    sha256: str
    title: Mapping[str, Any] | None = None  # its first line with a word in it
    declared: tuple[str, Mapping[str, Any]] | None = None  # the identifier it gives itself, and where
    deprecated: Mapping[str, tuple[str, bool, Mapping[str, Any]]] = {}  # symbol -> (marker, exact, witness)
    identifiers: tuple[str, ...] = ()  # everything its head declares as an identifier


class _Source:
    """The searched bytes of one active source: a text file's own, or the text extracted from a container. Character
    positions index `text`, and witnesses are in bytes of `data`. Of a workbook `text` has blanks for all that is protected,
    of the same length, so that no name, title or reference is ever read from it."""

    def __init__(self, source_id: str, raw: bytes | None, container: str | None, extracted: Any = None,
                 budget: _Budget | None = None):
        self.source_id, self.raw, self.container, self.budget = source_id, raw or b"", container, budget or _Budget()
        self.sha256 = _digest(raw) if raw is not None else str(getattr(extracted, "file_sha256", ""))
        self._secrets: dict[int, tuple] = {}
        self._cells: tuple[tuple[int, int], ...] | None = None  # of a workbook, what is protected in `data`
        self.data, self.segments = b"", []  # of a container: (start, end, locator) of each part of the text
        self.cut = False  # is it a document too long to search to its end
        if container is None:
            self.data = self.raw
        elif extracted is not None:
            self._extracted(raw, extracted)
        _require(len(self.data) <= MAX_TEXT_BYTES, "too_large")
        self.base = 3 if self.data.startswith(b"\xef\xbb\xbf") else 0
        shown = self.data
        if self._cells:
            from ._open_guard import masked

            shown = masked(shown, self._cells)
        self.text = shown[self.base:].decode("utf-8")
        self.ascii, self._marks = self.text.isascii(), [self.base]

    def _extracted(self, raw: bytes | None, extracted: Any) -> None:
        """Take a `ContainerExtract`, which names the file it was made from, or plain text, which only the raw bytes
        beside it can bind to one."""
        from .chunk import DERIVED_SEGMENT_JOINER, derived_logical_document

        if self.container == "xlsx":  # plain text does not say where its cells are, so nothing could judge them
            _require(hasattr(extracted, "segments"), "unjudged_text")
        if isinstance(extracted, (str, bytes)):
            _require(raw is not None, "unbound_text")
            self.data = extracted.encode("utf-8") if isinstance(extracted, str) else extracted
            if len(self.data) > MAX_TEXT_BYTES:
                self.data, self.cut = self.data[:self.data.rfind(b"\n", 0, MAX_TEXT_BYTES) + 1], True
            self.segments = [(0, len(self.data), f"{self.container}:text")]
            return
        _require(extracted.file_sha256 == self.sha256, "extracted_from_other_bytes")
        parts, size = [], 0
        for part in extracted.segments:  # whole pages or paragraphs, as many as fit
            size += len(part.utf8_bytes) + len(DERIVED_SEGMENT_JOINER)
            if size > MAX_TEXT_BYTES:
                self.cut = True
                break
            parts.append(part)
        self.data, offsets = derived_logical_document(parts)
        self.segments = [(at, at + len(part.utf8_bytes), part.locator) for at, part in zip(offsets, parts)]
        if self.container == "xlsx":
            from ._open_guard import workbook_findings

            self.budget.check(sum(len(part.utf8_bytes) for part in extracted.segments) * SECRETS_S)
            try:
                found = workbook_findings(extracted.segments, source_id=self.source_id, file_sha256=extracted.file_sha256,
                                          extractor_spec_sha256=extracted.extractor_spec_sha256)
            except MemoryError:
                raise
            except Exception as exc:
                raise TraceError("unjudged_text") from exc
            self._cells = tuple((a, min(b, len(self.data))) for a, b in found if a < len(self.data))

    def byte(self, char: int) -> int:
        if self.ascii:
            return self.base + char
        block, rest = divmod(char, 4096)
        while len(self._marks) <= block:  # where every 4096th character begins
            n = len(self._marks)
            self._marks.append(self._marks[-1] + len(self.text[4096 * (n - 1):4096 * n].encode()))
        return self._marks[block] + len(self.text[char - rest:char].encode())

    def witness(self, start: int, end: int, limit: int | None = None,
                focus: Iterable[tuple[int, int]] = ()) -> dict[str, Any] | None:
        """Bytes [start, end) as one end of an edge; None when they touch a secret, which leaves no fingerprint. The quote
        is their beginning, or when that would leave out a part in `focus`, those parts."""
        from .chunk import redact_source_bytes_v3

        size = limit or len(self.data)
        if self._cells is not None:
            self._secrets[size] = self._cells
        if size not in self._secrets:
            from ._open_guard import scan_secret_char_intervals

            self.budget.check(size * SECRETS_S)
            legacy = redact_source_bytes_v3(self.data[:size])[1]
            visible = self.data[self.base:size].decode("utf-8")
            delivery = tuple((self.byte(a), self.byte(b)) for a, b in scan_secret_char_intervals(
                visible, source_id=self.source_id))
            self._secrets[size] = (*legacy, *delivery)
        if any(a < end and start < b for a, b in self._secrets[size]):
            return None
        data = self.data[start:end]
        shown = lambda a, b, cap=MAX_QUOTE: _clean(self.data[a:b][:4 * MAX_WITNESS].decode("utf-8", "ignore"), cap)
        quote, focus = shown(start, end), sorted(focus)
        if focus and not all(shown(*part, MAX_SENTENCE) in quote for part in focus):
            a, b = focus[0][0], max(b for _, b in focus)
            quote = shown(a, b, MAX_SENTENCE)
            if len(quote) > MAX_CLAIM_QUOTE:
                quote = " … ".join(shown(*part, MAX_CLAIM_QUOTE // len(focus) - 3) for part in focus)
        found = {"source_id": self.source_id, "sha256": self.sha256, "span": [start, end], "digest": _digest(data), "quote": quote}
        if self.container is None:
            return found
        part = next(((a, at) for a, b, at in self.segments if a <= start and end <= b), None)
        return part and {**_whole(self.source_id, self.sha256), "quote": quote, "derived": {
            "locator": part[1], "utf8_start": start - part[0], "utf8_end": end - part[0], "derived_span_sha256": found["digest"]}}


# --- references and supersession in text ---

_LINK = re.compile(r'\]\(\s*(?:<([^<>\n]{1,400})>|([^()\s]{1,400}))|"([^"\n]{1,400})"|`([^`\n]{1,400})`')
_BARE = re.compile(r"""[^\s"'`<>()\[\]{}|,;*=“”‘’«»—–…]{3,400}""")
_LINES = re.compile(r":\d+(?:[-:]\d+)*$")
_IDENT = r"[A-Za-z][A-Za-z0-9]*(?:[-_/.][A-Za-z0-9]+)+"
_MENTION = re.compile(rf"(?<![\w./\\-]){_IDENT}(?![\w/\\+@=$-]|\.\w)")
_ID_LABEL = r"(?:id|identifier|number|no\.?)"
# `Document ID: X-1`. After `Code:`, or without a colon, only when the identifier ends the line: `Document code   X-1`.
_DECLARED = re.compile(rf"^\W{{0,40}}(?:(?:document|doc)?[ _-]{{0,8}}(?:{_ID_LABEL}|code(?=\W{{0,8}}:\W{{0,8}}{_IDENT}[ \t\r]*$))\W{{0,8}}:\W{{0,8}}"
                       rf"|(?:document|doc)[ _-]{{1,8}}(?:{_ID_LABEL}|code)[ \t]{{1,80}}(?={_IDENT}[ \t\r]*$))({_IDENT})(?![\w/\\+@-]|\.\w)",
                       re.I | re.M)
_TITLE = re.compile(r"^.*[^\W_].*$", re.M)

# A hard boundary ends a sentence. A soft one starts a list item, table row, `Supersedes:` field or "This ..." line: it
# limits whom a statement is about, but a "not" on an earlier line of the same sentence still counts.
_HARD = re.compile(r"""(?<!e\.g)(?<!i\.e)[.!?]["')\]*_]*\s+(?![a-z0-9\s])|\n[ \t\r]*\n|^[ \t]*\#{1,6}[ \t][^\n]*\n(?=[ \t]*[^\s\#])""", re.M)
_SOFT = re.compile(r"\n(?=[ \t>#/*]{0,40}(?:(?:[-*+•|]|\d+[.)])\s|(?:This|These)\s"
                   r"|(?:[^\w\n]|_){0,40}(?:status|supersed|replac|repeal|obsolet)[\w -]{0,80}\W{0,8}:))", re.I)
_CUE = re.compile(r"(?<![\w.])(?:supersed(?:es|ed|e|ing)|replac(?:es|ed|e|ing)|repeal(?:s|ed|ing)?|obsolet(?:es|ed|ing))"
                  r"(?![a-z(])(?P<by>[\s_-]+by(?![a-z]))?", re.I)
_NEGATED = re.compile(r"\b(?:not|never|neither|nor|without|cannot|none|nothing|non|rather\s+than|instead\s+of|fails?\s+to"
                      r"|den(?:y|ies|ied)|refus\w+|no(?!\s*[.:]?\s*\d))\b|n['’]t\b", re.I)
_HEDGED = re.compile(r"\b(?:if|unless|might|would|could|should|will|can|propos\w*|draft|consider\w*|intend\w*|until|once|when"
                     r"|whether|expected|planned|plans|partial\w*|partly|in\s+part|except\w*|previously|used\s+to"
                     r"|false|untrue|incorrect\w*|mistaken\w*|erroneous\w*|(?-i:may))\b", re.I)
# What stands above a field or list and speaks for all of it: "Not true:", also across blank lines; or a heading "Not true".
_ITEM = re.compile(r"[ \t>]*(?:(?:[-*+•|]|\d+[.)])(?:\s|$)|[\W_]{0,8}\w[\w -]{0,40}\W{0,8}:)")
_FALSE = re.compile(r"\b(?:not\s+(?:true|so|correct|valid|the\s+case|in\s+force|in\s+effect)|false|untrue|incorrect|myths?|wrong)\b", re.I)
_RETRACTED = re.compile(r"[\W_]*(?:(?:this|that|it|which)(?:\s+(?:is|was|statement|claim)){0,2}(?:['’]s)?\s+)?" + _FALSE.pattern, re.I)
_QUESTION = re.compile(r"[?？؟](?=[^\w\s]*(?:\s|\Z))")
_BLANK = re.compile(r"\s*")
_WORDS = re.compile(r"[^\W_]+(?:[-'’][^\W_]+)*")
_NOUN = ("document|doc|file|policy|policies|procedure|standard|guide|guideline|manual|handbook|specification|spec|version|"
         "revision|edition|release|agreement|contract|order|regulation|notice|memo|memorandum|report|page|note|record|module|"
         "script|circular|directive|decision|rfc|adr")
_AUX = "hereby|formally|fully|entirely|completely|also|now|shall|has|have|is|are|was|were|been|and"
_SELF = re.compile(rf"(?:this|these|the present)(?: (?!(?:of|in|for|to|from|on|at|by|with|lets|makes)\b)[\w'’-]+){{0,3}}? (?:{_NOUN})s?"
                   rf"(?: v?\d\w*)*(?: (?:{_AUX}))*")
_ONLY_AUX = re.compile(rf"(?:(?:{_AUX})(?: |$))*")
_FILLER = {*_NOUN.split("|"), *(f"{n}s" for n in _NOUN.split("|")), "the", "and", "or", "all", "both", "previous", "prior",
           "earlier", "former", "old", "older", "existing", "hereby", "supersedes", "supersede", "replaces", "replace", "repeals"}
_PART_OF = re.compile(r"\W*(?:['’]s\b|(?:sections?|clauses?|paragraphs?|articles?|chapters?|lines?)\b)|\s*§", re.I)


class _Ref(NamedTuple):
    start: int  # the path or identifier itself
    end: int
    outer: tuple[int, int]  # with its link text and brackets
    target: str
    partial: bool = False  # it names a section or line, not the whole source
    declared: str = ""  # the identifier it names the source by, instead of a path
    links: tuple[str, ...] = ()  # the targets, of no source yet, of the links and quotes that identifier stands in


def _words(text: str) -> str:
    return " ".join(_WORDS.findall(text)).lower()


def _resolve(token: str, linked: bool, citing: str, active: Mapping[str, str]) -> tuple[str, int, bool] | None:
    """`(source_id, length of the path in token, partial)` when `token` names exactly one active source. A lone
    `__init__.py` in a sentence means the convention, not a file."""
    path = re.split(r"[#?]", token, maxsplit=1)[0].rstrip(".:!?~")
    bare = _LINES.sub("", path)
    if not bare or "://" in token or not linked and re.fullmatch(r"__\w+__\.py", bare) or not (linked or "." in bare or "/" in bare or "\\" in bare):
        return None
    name = (unquote(bare) if linked else bare).replace("\\", "/")
    near = posixpath.normpath(posixpath.join(posixpath.dirname(citing), name))
    if name.startswith("/"):
        hits = {posixpath.normpath(name.lstrip("/"))}
    elif linked and near in active:  # a link is relative to its own file
        hits = {near}
    else:
        hits = {near, posixpath.normpath(name)} if "/" in name else {near}
    hits &= active.keys()
    return (*hits, len(bare), len(token.rstrip(".:!?~")) > len(bare)) if len(hits) == 1 else None


def _find_refs(source: _Source, active: Mapping[str, str], declared: Mapping[str, str]) -> list[_Ref]:
    """Every path or declared identifier in the text that names one source, itself included, in text order."""
    text, refs, loose = source.text, [], []

    def matches(rule: re.Pattern) -> Iterator[re.Match]:
        for n, m in enumerate(rule.finditer(text)):
            if n % 256 == 0:
                source.budget.check()
            yield m

    for m in matches(_LINK):
        group = m.lastindex
        start, outer = m.start(group), m.span()
        if group <= 2 and (opened := text.rfind("[", max(0, m.start() - MAX_WITNESS), m.start())) >= 0:
            outer = opened, m.end() + 1
        if hit := _resolve(m[group], group <= 2, source.source_id, active):
            refs.append(_Ref(start, start + hit[1], outer, hit[0], hit[2]))
        elif declared:
            loose.append((*outer, m[group]))
    held = sorted(r.outer for r in refs)

    def free(at: int) -> bool:
        i = bisect_right(held, (at, len(text) + 1)) - 1
        return i < 0 or at >= held[i][1]

    for m in matches(_BARE):
        if ("." in m[0] or "/" in m[0] or "\\" in m[0]) and free(m.start()) and (
                hit := _resolve(m[0], False, source.source_id, active)):
            refs.append(_Ref(m.start(), m.start() + hit[1], (m.start(), m.start() + hit[1]), hit[0], hit[2]))
    def around(at: int) -> tuple[str, ...]:
        near = loose[bisect_left(loose, (at - 3 * MAX_WITNESS,)):bisect_right(loose, (at, len(text) + 1))]
        return tuple(dict.fromkeys(target for _, end, target in near if at < end))

    if declared:
        held = sorted(r.outer for r in refs)
        loose.sort()
        refs += [_Ref(*m.span(), m.span(), declared[key], False, m[0], around(m.start())) for m in matches(_MENTION)
                 if (key := _id_key(m[0])) in declared and free(m.start())]
    return sorted(refs)


def _about_itself(prefix: str, refs: list[_Ref], start: int, source_id: str, title: str) -> bool | None:
    """Is `prefix`, the words before a cue, a mention of the citing source? None when it names another source."""
    said = _words(prefix)
    named = [r for r in refs if start <= r.start and r.outer[1] <= start + len(prefix)]
    if named:
        rest = "".join(c for i, c in enumerate(prefix, start) if not any(r.outer[0] <= i < r.outer[1] for r in named))
        return bool(_ONLY_AUX.fullmatch(_words(rest))) if {r.target for r in named} == {source_id} else None
    subject = re.sub(rf"(?:(?:^| )(?:{_AUX}))+$", "", said).removeprefix("the ")
    return bool(_SELF.fullmatch(said)) or len(subject) >= 4 and f" {subject} " in f" {title} "


def _denied_above(text: str, at: int) -> bool:
    """Is the line at `at` governed by an introduction that denies it? Looks up through the fields, list items and blank
    lines above it for lines that end with a colon, and at the heading over them."""
    pos, floor = at, max(0, at - MAX_SENTENCE)
    while pos > floor:
        start = text.rfind("\n", floor, pos - 1) + 1 or floor
        raw = text[start:pos].strip()
        heading = re.match(r"^[ \t>]*#{1,6}[ \t]+", raw) is not None
        line = re.sub(r"^(?:(?:[ \t]*>[ \t]?)|(?:[ \t]*#{1,6}[ \t]+)"
                      r"|(?:[ \t]*(?:[-*+•|]|\d+[.)])(?:[ \t]+|$)))+", "", raw)
        if heading:
            colon = line.rstrip("*_# ").endswith(":")
            return any(rule.search(line) for rule in ((_NEGATED, _FALSE) if colon else (_FALSE,)))
        if line.rstrip("*_ ").endswith(":"):
            since = max((m.end() for m in _HARD.finditer(text, floor, start)), default=floor)
            if _NEGATED.search(text[since:pos]) or _FALSE.search(text[since:pos]):
                return True
        elif line and not _ITEM.match(line):
            return False
        pos = start
    return False


class _Claim(NamedTuple):
    newer: bool  # the citing source is the one that supersedes
    channel: str
    cue: tuple[int, int]


class _Sentence:
    """The sentence [since, end), of which the statement about a reference begins at `begin`, and only its own references."""

    def __init__(self, text: str, refs: list[_Ref], since: int, begin: int, end: int):
        self.text, self.refs, self.since, self.begin, self.end = text, refs, since, begin, end
        self.cues, self.masked, self._about = [], "", {}
        if end - since <= MAX_SENTENCE and _CUE.search(text, begin, end):
            chars = list(text[since:end])
            for r in refs:
                a, b = max(r.outer[0], since) - since, min(r.outer[1], end) - since
                chars[a:b] = "\0" * (b - a)
            self.masked = "".join(chars)  # a cue inside a reference is part of a name
            self.cues = [c for c in _CUE.finditer(text, begin, end) if "\0" not in self.masked[c.start() - since:c.end() - since]]

    def about_itself(self, start: int, source_id: str, title: str) -> bool | None:
        if start not in self._about:
            self._about[start] = _about_itself(self.text[self.begin:start], self.refs, self.begin, source_id, title)
        return self._about[start]

    def claim(self, ref: _Ref, source_id: str, title: str) -> _Claim | None:
        """What the sentence says about superseding `ref`, or None when it is only a reference."""
        text, soft, end = self.text, self.begin, self.end
        before = [c for c in self.cues if c.end() <= ref.outer[0]]
        if not before:  # "a.md is superseded by this policy", "b.md replaces this document"
            cue = next((c for c in self.cues if c.start() >= ref.outer[1]), None)
            if cue is None or not _ONLY_AUX.fullmatch(_words(text[soft:ref.outer[0]] + " " + text[ref.outer[1]:cue.start()])):
                return None
            newer, sure, field = bool(cue["by"]), not ref.partial, False
            if not _SELF.fullmatch(_words(text[cue.end():end])):
                return None
        else:
            cue = before[-1]
            between = self.masked[cue.end() - self.since:ref.outer[0] - self.since].replace("\0", " ")
            first = cue
            for c in reversed(before[:-1]):  # "supersedes and replaces"
                if not _FILLER.issuperset(_words(text[c.end():first.start()]).split()):
                    break
                first = c
            prefix, newer = text[soft:first.start()], not cue["by"]
            verb = first[0].lower()
            field = _words(prefix) in ("", "status")
            if field:  # "Supersedes: a.md", "Status: superseded by b.md"
                sure = bool(cue["by"]) or verb.endswith("s")
            else:
                about = self.about_itself(first.start(), source_id, title)
                if about is None:
                    return None
                plain = verb in ("supersede", "replace", "repeal") and not re.match(r"\W*these\b|.*\b(?:shall|hereby)\b", prefix, re.I | re.S)
                sure = about and not plain
            line_before = text[self.since:soft].rstrip().rpartition("\n")[2]  # a field stands alone, unless a sentence runs into it
            named = text[cue.end():cue.end() + 8].lstrip(" *_\t").startswith(":")
            if not named and prefix.strip(" \t>*_|#-") == "" and first[0][0].islower() and re.search(r"[^\W_][*_)\]\"']*\s*\Z", text[max(0, soft - 80):soft]):
                sure = False  # "... which in no way", then a page or paragraph break: the start of the sentence is elsewhere
            field = field and named and bool(re.search("[:|]", line_before))
            sure = sure and _FILLER.issuperset(_words(between).split())
            swapped = verb.startswith("replac") and newer and re.search(r"\bwith\b", text[ref.outer[1]:end], re.I)
            sure = sure and not (ref.partial or swapped or _PART_OF.match(text, ref.outer[1], end))
        start = soft if field else self.since
        after = text[end:end + 80]
        if _NEGATED.search(text, start, end) or _denied_above(text, start) or _RETRACTED.match(after):
            return None
        closing = re.match(r"[^\w\s]*", after)[0]  # the mark that ends the sentence is not part of it
        sure = sure and not (_HEDGED.search(text, start, end) or _QUESTION.search(text[start:end] + closing) or "~~" in text[start:end])
        return _Claim(newer, "VERIFIED" if sure else "CANDIDATE", cue.span())


def _claim_witness(source: _Source, ref: _Ref, cue: tuple[int, int], begin: int, end: int) -> dict[str, Any] | None:
    """The sentence of a supersession, or at least all from the cue to the reference, with both legible in the quote. None
    when they are too far apart or anything between them is withheld: then the statement cannot be shown."""
    a, b = begin, end
    if b - a > MAX_WITNESS:
        a, b = min(cue[0], ref.outer[0]), max(cue[1], ref.outer[1])
    if b - a > MAX_WITNESS:
        return None
    parts = [cue, (ref.start, ref.end)]
    found = source.witness(source.byte(a), source.byte(b), focus=[(source.byte(x), source.byte(y)) for x, y in parts])
    return found if found and all(" ".join(source.text[x:y].split()) in found["quote"] for x, y in parts) else None


def _text_edges(source: _Source, active: Mapping[str, str], declared: Mapping[str, str],
                cited: Callable[[str, str], Mapping[str, Any] | None], title: str) -> Iterator[dict[str, Any]]:
    """At most one reference and one supersession per cited source: the first verified one, else the first."""
    source.budget.check(len(source.data) * SEARCH_S)
    refs = _find_refs(source, active, declared)
    if all(r.target == source.source_id for r in refs):
        return
    text, title = source.text, _words(title)
    found: dict[tuple[str, str], tuple] = {}
    hard, soft = ([(0, 0), *(m.span() for m in rule.finditer(text))] for rule in (_HARD, _SOFT))
    hard_ends, all_ends = [b for _, b in hard], sorted({b for _, b in hard + soft})
    starts, places = sorted({a for a, _ in hard[1:] + soft[1:]}), [r.start for r in refs]
    sentence, written = None, len(text.rstrip())
    for n, ref in enumerate(refs):
        if n % 64 == 0:
            source.budget.check()
        said = found.get((ref.target, "explicit_supersession"))
        if ref.target == source.source_id or said and said[0] == "VERIFIED":
            continue  # nothing stronger can be found
        since = hard_ends[bisect_right(hard_ends, ref.outer[0]) - 1]
        begin = all_ends[bisect_right(all_ends, ref.outer[0]) - 1]
        i = bisect_left(starts, ref.outer[1])
        end = max(starts[i] if i < len(starts) else written, ref.outer[1])
        if sentence is None or (since, begin, end) != (sentence.since, sentence.begin, sentence.end):
            sentence = _Sentence(text, refs[bisect_left(places, since):bisect_left(places, end)], since, begin, end)
        at = min(_BLANK.match(text, begin).end(), ref.start)
        plain = (at, end) if end - at <= MAX_WITNESS else (ref.start, ref.end)
        if sentence.cues and (claim := sentence.claim(ref, source.source_id, title)):
            shown = _claim_witness(source, ref, claim.cue, at, end) if claim.channel == "VERIFIED" else None
            if shown or not said:
                found[ref.target, "explicit_supersession"] = (
                    "VERIFIED" if shown else "CANDIDATE", claim.newer, {"cue": _words(text[slice(*claim.cue)]), "cited_by": source.source_id},
                    ref, plain, shown)
        found.setdefault((ref.target, "explicit_reference"), ("VERIFIED", True, {}, ref, plain, None))
    for (target, kind), (channel, newer, detail, ref, span, here) in found.items():
        if kind == "explicit_reference" and found.get((target, "explicit_supersession"), ("",))[0] == "VERIFIED":
            continue  # the stronger statement already says so
        here = here or source.witness(*map(source.byte, span))
        there = here and cited(target, text[ref.start:ref.end])
        if there:
            yield _edge(channel, kind, *((here, there) if newer else (there, here)), {
                **detail, "ref": _clean(text[ref.start:ref.end], MAX_WITNESS), **({"declared": ref.declared} if ref.declared else {}),
                **({"links": links} if (links := [(s if len(s) <= MAX_WITNESS else s[:MAX_WITNESS - 1] + "…")
                                                  for t in ref.links if t != ref.declared for s in (t.strip(),)]) else {})})


# --- Word tracked changes ---

_W_SPACES = ("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}",
             "{http://purl.oclc.org/ooxml/wordprocessingml/main}")
_DATE = re.compile(r"[0-9T:.Z+-]{1,40}")


class _TooMuch(Exception):
    pass


# Where the text of each change stands. Word writes `t` for text moved away, and other programs may write `delText`.
REVISION_TEXT = {"del": ("delText",), "moveFrom": ("t", "delText"), "ins": ("t",), "moveTo": ("t",)}


class _RevisionReader:
    """An XML parser target: it keeps the open revisions and their text, never a tree."""

    def __init__(self, max_depth: int):
        self.found: list[dict[str, Any]] = []
        self.open, self.path, self.max_depth = [], [], max_depth
        self.branch = ShownBranch()
        self.elements = self.revisions = 0
        self.paragraph = -1

    def start_ns(self, prefix: str | None, uri: str) -> None:
        self.branch.start_ns(prefix, uri)

    def end_ns(self, _prefix: str | None) -> None:
        self.branch.end_ns()

    def start(self, tag: str, attrs: Mapping[str, str]) -> None:
        space = next((w for w in _W_SPACES if tag.startswith(w)), None)
        name = tag[len(space):] if space else ""
        self.elements += 1
        mark = DOCX_MARKS.get(name, "") if self.path and self.path[-1] == "r" else ""  # a tab stop is no text
        self.path.append(name)
        self.branch.start(tag, attrs)
        if self.elements > MAX_XML_ELEMENTS or len(self.path) > self.max_depth:
            raise _TooMuch
        self.paragraph += name == "p"
        if self.branch.hidden:
            return
        if mark and self.open:
            self.open[-1]["text"].append(mark)
        if name in DOCX_REMOVED + DOCX_ADDED:
            self.open.append({"op": name, "author": attrs.get(f"{space}author", ""), "date": attrs.get(f"{space}date", ""),
                              "part_idx": self.revisions, "para": max(self.paragraph, 0), "text": []})
            self.revisions += 1

    def data(self, data: str) -> None:
        if self.path[-1] in ("t", "delText"):
            self.branch.text(data)
        if self.open and not self.branch.hidden and self.path[-1] in REVISION_TEXT[self.open[-1]["op"]]:
            self.open[-1]["text"].append(data)

    def end(self, tag: str) -> None:
        name = self.path.pop()
        self.branch.end(tag)
        if name in DOCX_REMOVED + DOCX_ADDED and not self.branch.hidden and (done := self.open.pop())["text"]:  # an empty one marks formatting
            if len(self.found) >= MAX_REVISIONS:
                raise _TooMuch
            self.found.append({**done, "text": "".join(done["text"])})


def _revision_edges(source: _Source, truncated: list[str]) -> Iterator[dict[str, Any]]:
    """One edge per recorded revision, never joined with another: neighbours can be years apart."""
    from . import extract

    text = extract._decode_docx_xml(extract._read_docx_part(source.raw)[0])  # size, checksum and DTD checks
    reader = _RevisionReader(extract.MAX_XML_DEPTH)
    parser = ET.XMLParser(target=reader)
    try:
        for at in range(0, len(text), extract.READ_CHUNK_BYTES):
            source.budget.check()
            parser.feed(text[at:at + extract.READ_CHUNK_BYTES])
        parser.close()
    except _TooMuch:
        truncated.append(source.source_id)
    end = _whole(source.source_id, source.sha256)
    for r in sorted(reader.found, key=lambda r: r["part_idx"]):
        shown = _clean(r["text"], MAX_QUOTE)
        intact = shown and _clean(r["text"], len(r["text"])) == " ".join(r["text"].split())  # nothing had to be redacted
        yield _edge("VERIFIED", "ooxml_track_changes", end, end, {
            "op": r["op"], "author": _clean(r["author"], 64), "date": r["date"] if _DATE.fullmatch(r["date"]) else "",
            "part_idx": r["part_idx"], "para_idx": r["para"], "locator": f"docx:para={r['para']}", "text": shown,
            "text_sha256": _digest(r["text"].encode()) if intact else ""})


# --- Python definitions and calls ---

_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
_WARNINGS = {"DeprecationWarning", "PendingDeprecationWarning"}
_MARKER_MODULES = {"warnings", "typing_extensions", "typing", "deprecated", "deprecation"}  # `module.deprecated` marks for sure
_DEFINED = re.compile(rb"(?:async[\s\\]+)?(?:def|class)[\s\\]+[\w\x80-\xff]+")


class _Import(NamedTuple):
    level: int  # 0 is absolute
    parts: tuple[str, ...]


class _Signature(NamedTuple):
    names: tuple[str, ...]  # positional parameters, in order
    positional_only: int
    defaults: int
    keywords: frozenset[str]  # keyword-only parameters
    required: frozenset[str]
    any_args: bool
    any_keywords: bool


class _Call(NamedTuple):
    module: str  # source id of the module the symbol is looked up in
    symbol: str
    exact: bool  # the name can only mean that import
    span: tuple[int, int]
    args: int
    keywords: tuple[str, ...]
    starred: bool


class _Modules:
    """Which source an import names. A name that fits no source, or several, is not resolved."""

    def __init__(self, active: Iterable[str]):
        self.files = {s for s in active if s.endswith(".py")}
        self.names: dict[str, set[str]] = {}
        for sid in self.files:
            parts = sid[:-3].split("/")
            root = len(parts) - 1
            while root and "/".join((*parts[:root], "__init__.py")) in self.files:
                root -= 1
            parts = parts[:-1] if parts[-1] == "__init__" else parts
            for name in {".".join(parts), ".".join(parts[root:])} if len(parts[root:]) > 1 else {".".join(parts)}:
                self.names.setdefault(name, set()).add(sid)

    def _at(self, folder: str, parts: tuple[str, ...]) -> set[str]:
        path = "/".join((*filter(None, [folder]), *parts))
        return {p for p in (f"{path}.py" if parts else "", f"{path}/__init__.py".lstrip("/")) if p in self.files}

    def find(self, caller: str, level: int, parts: tuple[str, ...]) -> str | None:
        folder = posixpath.dirname(caller)
        if level:
            up = folder.split("/") if folder else []
            if level - 1 > len(up):
                return None
            hits = self._at("/".join(up[:len(up) - level + 1]), parts)
        elif not parts or parts[0] in sys.stdlib_module_names:
            return None
        else:
            hits = set(self.names.get(".".join(parts), ()))
            if not hits and "/".join(filter(None, (folder, "__init__.py"))) not in self.files:
                hits = self._at(folder, parts)  # a script imports its neighbours
        return next(iter(hits)) if len(hits) == 1 else None


def _bindings(scope: ast.AST) -> dict[str, dict[Any, None]]:
    """Everything `scope` binds each name to, without entering nested functions and classes. A lambda or comprehension
    counts as part of the scope around it, which can only make a name look more ambiguous."""
    out: dict[str, dict[Any, None]] = {}
    add = lambda name, target="local": out.setdefault(name, {}).setdefault(target)
    todo = [scope.args, *scope.body] if isinstance(scope, _FUNCTIONS) else list(scope.body)
    while todo:
        node = todo.pop()
        if isinstance(node, ast.Import):
            for a in node.names:
                parts = tuple(a.name.split("."))
                add(a.asname or parts[0], _Import(0, parts if a.asname else parts[:1]))
        elif isinstance(node, ast.ImportFrom):
            for a in node.names:
                add(a.asname or a.name, _Import(node.level, (*(node.module.split(".") if node.module else ()), a.name)))
        elif isinstance(node, (*_FUNCTIONS, ast.ClassDef)):
            add(node.name, node)
            continue
        elif isinstance(node, ast.arg):
            add(node.arg)
        elif isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load):
            add(node.id)
        elif isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)) and node.name:
            add(node.name)
        elif isinstance(node, ast.MatchMapping) and node.rest:
            add(node.rest)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            for name in node.names:
                add(name)
        todo.extend(ast.iter_child_nodes(node))
    return out


def _tail(node: ast.AST) -> str:
    return node.attr if isinstance(node, ast.Attribute) else node.id if isinstance(node, ast.Name) else ""


def _root(node: ast.AST) -> str | None:
    while isinstance(node, ast.Attribute):
        node = node.value
    return node.id if isinstance(node, ast.Name) else None


def _meanings(name: str, tables: Iterable[Mapping[str, Mapping[Any, None]]]) -> list[Any] | None:
    """What the innermost scope that binds `name` binds it to; none when no scope does, None when a `*` import may."""
    for table in tables:
        if name in table:
            return list(table[name])
        if "*" in table:
            return None
    return []


def _is_import(meanings: list[Any] | None, wanted: Callable[[tuple[str, ...]], bool]) -> bool:
    return bool(meanings) and all(isinstance(m, _Import) and m.level == 0 and wanted(m.parts) for m in meanings)


def _marks_deprecated(d: ast.AST, tables: list[Any]) -> bool:
    """Whether the decorator `d`, called `deprecated`, is surely the marker: a plain `@deprecated` that is not rebound to
    something else, or that of a module known for it. `@router.deprecated` could be anything."""
    if isinstance(d, ast.Name):
        meant = _meanings(d.id, tables)
        return meant is None or len(meant) < 2 and all(isinstance(m, (*_FUNCTIONS, ast.ClassDef)) for m in meant) or all(
            isinstance(m, _Import) and m.parts[-1] == "deprecated" for m in meant)
    return isinstance(d.value, ast.Name) and _is_import(_meanings(d.value.id, tables), lambda p: len(p) == 1 and p[0] in _MARKER_MODULES)


def _warning(call: Any, tables: list[Any], patched: set[str]) -> tuple[str, bool]:
    """`(category, sure)` when `call` looks like a deprecation warning. It is one for sure only when it is `warnings.warn`
    itself, given the built-in category: `logger.warn(DeprecationWarning)` only logs a message."""
    if not isinstance(call, ast.Call) or _tail(call.func) != "warn":
        return "", False
    given = {k.arg: k.value for k in call.keywords}
    message, category = [*call.args[:1], given.get("message")][0], [*call.args[1:2], given.get("category")][0]
    category = category or (message.func if isinstance(message, ast.Call) else None)  # warn(DeprecationWarning("..."))
    named = {_tail(a) for a in (*call.args, *given.values(), category)}
    if not (name := min(named & _WARNINGS, default="")):
        return "", False
    func = call.func
    real = _is_import(_meanings(func.id, tables), lambda p: p == ("warnings", "warn")) if isinstance(func, ast.Name) else (
        isinstance(func.value, ast.Name) and _is_import(_meanings(func.value.id, tables), lambda p: p == ("warnings",)))
    sure = (real and not patched & {"warn", "*"} and isinstance(category, ast.Name) and category.id in _WARNINGS
            and _meanings(category.id, tables) == [] and not any(isinstance(a, ast.Starred) for a in call.args))
    return (category.id if sure else name), sure


def _deprecation(node: Any, top: Mapping[str, Any], patched: set[str]) -> tuple[str, bool, ast.AST] | None:
    """`(marker, sure, last node of the evidence)` when a function or class is marked as deprecated, whichever way it is
    called: a warning behind a condition, or after a possible return, may be about only one way of calling it."""
    maybe = None
    for d in node.decorator_list:
        if _tail(marker := d.func if isinstance(d, ast.Call) else d) == "deprecated":
            if _marks_deprecated(marker, [top]):
                return "decorator", True, d
            maybe = maybe or ("decorator", False, d)
    bodies = [node] if isinstance(node, _FUNCTIONS) else [
        n for n in node.body if isinstance(n, _FUNCTIONS) and n.name in ("__init__", "__new__")]
    for body in bodies:
        tables, always = [_bindings(body), top], True
        for stmt in body.body:
            name, sure = _warning(stmt.value, tables, patched) if isinstance(stmt, ast.Expr) else ("", False)
            if name and sure and always:
                return name, True, stmt
            always = always and (isinstance(stmt, (*_FUNCTIONS, ast.ClassDef)) or not any(isinstance(n, ast.Return) for n in ast.walk(stmt)))
        for inner in ast.walk(body):
            if not maybe and (name := _warning(inner, tables, patched)[0]):
                maybe = name, False, inner
    return maybe


def _patched_names(nodes: list[ast.AST], budget: _Budget | None = None) -> set[str]:
    """Names this file may give another meaning from outside: `api.f = ...`, `del api.f`, `setattr(api, "f", ...)`,
    `patch("api.f")`, `globals()["f"] = ...`. "*" stands for a name that is worked out while the program runs."""
    imported = {a.asname or a.name.split(".")[0] for n in nodes if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
    follows: dict[str, set[str]] = {}
    for n in nodes:
        if isinstance(n, (ast.Assign, ast.AnnAssign)) and isinstance(n.value, ast.Name):
            for target in (n.targets if isinstance(n, ast.Assign) else [n.target]):
                if isinstance(target, ast.Name):
                    follows.setdefault(n.value.id, set()).add(target.id)
    aliases, todo = set(imported), list(imported)
    while todo:
        if budget is not None:
            budget.check()
        for target in follows.get(todo.pop(), ()):
            if target not in aliases:
                aliases.add(target)
                todo.append(target)
    out: set[str] = set()
    for n in nodes:
        if isinstance(n, ast.Attribute) and not isinstance(n.ctx, ast.Load) and _root(n) in aliases:
            out.add(n.attr)
        elif isinstance(n, ast.Call) and _tail(n.func) in ("setattr", "delattr", "patch", "object"):
            first, second = [*n.args, None, None][:2]
            text = lambda a: a.value if isinstance(a, ast.Constant) and isinstance(a.value, str) else ""
            if "." in text(first):
                out.add(text(first).rpartition(".")[2])
            elif first is not None and _root(first) in aliases:
                out.add(text(second) or "*")
        elif isinstance(n, ast.Subscript) and not isinstance(n.ctx, ast.Load) and (
                _tail(n.value) == "__dict__" or isinstance(n.value, ast.Call) and _tail(n.value.func) in ("globals", "vars")):
            out.add(n.slice.value if isinstance(n.slice, ast.Constant) and isinstance(n.slice.value, str) else "*")
    return out


def _signature(node: Any) -> _Signature:
    a = node.args
    return _Signature(tuple(p.arg for p in (*a.posonlyargs, *a.args)), len(a.posonlyargs), len(a.defaults),
                      frozenset(p.arg for p in a.kwonlyargs),
                      frozenset(p.arg for p, d in zip(a.kwonlyargs, a.kw_defaults) if d is None),
                      a.vararg is not None, a.kwarg is not None)


def _mismatch(call: _Call, sig: _Signature) -> str:
    """Why the call does not fit the definition as written; empty when it does, or when a `*` hides the answer."""
    if call.args > len(sig.names) and not sig.any_args:
        return "too_many_positional"
    keywords = set(call.keywords)
    positional = set(sig.names[:min(call.args, len(sig.names))][sig.positional_only:])
    if len(keywords) != len(call.keywords) or keywords & positional:
        return "multiple_values"
    allowed = {*sig.names[sig.positional_only:], *sig.keywords}
    if not sig.any_keywords and not allowed.issuperset(keywords):
        return "unknown_keyword"
    required = sig.names[:len(sig.names) - sig.defaults]
    needed = {name for i, name in enumerate(required) if i >= call.args and (i < sig.positional_only or name not in keywords)}
    needed |= sig.required - keywords
    return "missing_argument" if not call.starred and needed else ""


class _Python(NamedTuple):
    deprecated: dict[str, tuple[str, bool, tuple[int, int], tuple[tuple[int, int], ...]]]  # and where its name and marker are
    signatures: dict[str, _Signature]
    calls: list[_Call]


def _read_python(source: _Source, modules: _Modules, inline: bool = False) -> _Python:
    _require(len(source.raw) <= MAX_PYTHON_BYTES, "too_large_to_parse")
    if inline and len(source.raw) > MAX_INLINE_PYTHON_BYTES:
        raise _OutOfTime
    source.budget.check(len(source.raw) * PARSE_S)
    source.budget.check()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # an odd escape in someone's file is not our news
        tree = ast.parse(source.text)
    source.budget.check()
    lines = [source.base, *(source.base + m.end() for m in re.finditer(rb"\r\n|\r|\n", source.raw[source.base:]))]
    begin = lambda n: lines[n.lineno - 1] + n.col_offset
    finish = lambda n: lines[n.end_lineno - 1] + n.end_col_offset
    top, every = _bindings(tree), [*ast.walk(tree)]
    source.budget.check()
    patched = _patched_names(every, source.budget)
    result = _Python({}, {}, [])
    for index, (name, targets) in enumerate(top.items()):
        if index % 32 == 0:
            source.budget.check()
        nodes = [t for t in targets if isinstance(t, (*_FUNCTIONS, ast.ClassDef))]
        for node in nodes:
            only = len(targets) == 1 and any(node is n for n in tree.body) and not patched & {name, "*"}
            if name not in result.deprecated and (mark := _deprecation(node, top, patched)):
                named = _DEFINED.match(source.raw, begin(node))  # "async def f", however it is spaced
                spans = (begin(node), named.end() if named else begin(node)), (begin(mark[2]) - (mark[0] == "decorator"), finish(mark[2]))
                start = min(begin(node), *(begin(d) - 1 for d in node.decorator_list)) if node.decorator_list else begin(node)
                result.deprecated[name] = mark[0], mark[1] and only and named is not None, (start, max(b for _, b in spans)), spans
            if len(targets) == 1 and isinstance(node, _FUNCTIONS):
                result.signatures[name] = _signature(node)
    rebound = {name for n in every if isinstance(n, ast.Global) for name in n.names}
    local = set()  # names some import binds to a part of this corpus: only calls that start with one matter
    for index, n in enumerate(every):
        if index % 256 == 0:
            source.budget.check()
        if isinstance(n, ast.Import):
            local |= {a.asname or a.name.split(".")[0] for a in n.names if modules.find(source.source_id, 0, tuple(a.name.split(".")))}
        elif isinstance(n, ast.ImportFrom):
            base = tuple(n.module.split(".")) if n.module else ()
            local |= {a.asname or a.name for a in n.names if modules.find(source.source_id, n.level, base)
                      or modules.find(source.source_id, n.level, (*base, a.name))}
    calls = {id(n) for n in every if isinstance(n, ast.Call) and _root(n.func) in local}
    if not calls:
        return result
    bound: dict[int, dict] = {}  # the bindings of each scope, worked out when a call first needs them

    def names_of(scope: ast.AST) -> dict[str, dict[Any, None]]:
        if id(scope) not in bound:
            bound[id(scope)] = top if scope is tree else _bindings(scope)
        return bound[id(scope)]

    todo: list[tuple[ast.AST, tuple]] = [(n, (tree,)) for n in reversed(tree.body)]
    visited = 0
    while todo:
        visited += 1
        if visited % 256 == 0:
            source.budget.check()
        node, scopes = todo.pop()
        if isinstance(node, (*_FUNCTIONS, ast.ClassDef)):
            outside = [*node.decorator_list, *([node.args] if isinstance(node, _FUNCTIONS) else [*node.bases, *node.keywords])]
            inside = (*(s for s in scopes if not isinstance(s, ast.ClassDef)), node)  # a method does not see its class's names
            todo += [(n, inside) for n in reversed(node.body)] + [(n, scopes) for n in reversed(outside)]
            continue
        todo += [(n, scopes) for n in reversed([*ast.iter_child_nodes(node)])]
        if id(node) not in calls:
            continue
        attrs, func = [], node.func
        while isinstance(func, ast.Attribute):
            attrs.append(func.attr)
            func = func.value
        tables = [names_of(s) for s in reversed(scopes)]
        found = [t[func.id] for t in tables if func.id in t]
        imported = [t for table in found for t in table if isinstance(t, _Import)]
        if not imported:
            continue
        exact = (len(found[0]) == 1 and next(iter(found[0])) == imported[0] and func.id not in rebound
                 and not any("*" in t for t in tables))
        path = (*imported[0].parts, *reversed(attrs))
        exact = exact and not patched & {"*", path[-1], *attrs}
        module = modules.find(source.source_id, imported[0].level, path[:-1])
        if module is not None and module != source.source_id:
            result.calls.append(_Call(module, path[-1], exact, (begin(node), finish(node)),
                                      sum(not isinstance(a, ast.Starred) for a in node.args),
                                      tuple(k.arg for k in node.keywords if k.arg),
                                      any(isinstance(a, ast.Starred) for a in node.args) or any(k.arg is None for k in node.keywords)))
    return result


def _python_edges(source: _Source, calls: list[_Call], facts: Mapping[str, SourceFacts],
                  active: Mapping[str, str], signatures: Mapping[str, Mapping[str, _Signature]]) -> Iterator[dict[str, Any]]:
    """One edge per called symbol and kind: its first unambiguous call, else its first."""
    found: dict[tuple, tuple] = {}
    for call in calls:
        name = f"{call.module[:-3].replace('/', '.').removesuffix('.__init__')}.{call.symbol}"
        if mark := (facts[call.module].deprecated if call.module in facts else {}).get(call.symbol):
            key = call.module, call.symbol, "ast_deprecation_witness"
            fits = not call.starred and (call.symbol not in (known := signatures.get(call.module, {})) or not _mismatch(call, known[call.symbol]))
            channel = "VERIFIED" if call.exact and mark[1] and fits else "CANDIDATE"
            if key not in found or found[key][0] < channel:
                found[key] = channel, call, mark[2], {"symbol": name, "marker": mark[0]}
        if (sig := signatures.get(call.module, {}).get(call.symbol)) and (reason := _mismatch(call, sig)):
            found.setdefault((call.module, call.symbol, "ast_signature_mismatch"), (
                "CANDIDATE", call, _whole(call.module, active[call.module]), {"symbol": name, "reason": reason}))
    for (*_, kind), (channel, call, there, detail) in found.items():
        if here := source.witness(*call.span):
            yield _edge(channel, kind, here, there, detail)


# --- the store ---

def _edge(channel: str, kind: str, src: Mapping[str, Any], dst: Mapping[str, Any], detail: dict[str, Any]) -> dict[str, Any]:
    ends = [[e["source_id"], e["sha256"], e["span"], e["digest"], *([e["derived"]] if "derived" in e else [])] for e in (src, dst)]
    # Scoring a pair again replaces its old scores, so they are not part of what it is.
    identity = json.dumps(["nli"] if kind in NLI_KINDS else [channel, kind, detail], sort_keys=True) + json.dumps(ends, sort_keys=True)
    return {"id": f"t_{_digest(identity.encode())[:24]}", "channel": channel, "kind": kind, "src": dict(src), "dst": dict(dst),
            "detail": detail}


def _ends(edge: Mapping[str, Any]) -> set[str]:
    return {edge["src"]["source_id"], edge["dst"]["source_id"]}


def _is_active(edge: Mapping[str, Any], active: Mapping[str, str]) -> bool:
    return all(active.get(edge[side]["source_id"]) == edge[side]["sha256"] for side in ("src", "dst"))


def _check_end(raw: Any) -> dict[str, Any]:
    """One end given by a caller, normalised; `raw_sha256` is accepted for `sha256`."""
    from .snapshot import is_withheld_path

    _require(isinstance(raw, Mapping), "invalid_endpoint")
    sid, sha, span = raw.get("source_id"), raw.get("sha256", raw.get("raw_sha256")), raw.get("span")
    digest = raw.get("digest", sha if span is None else None)
    _require(isinstance(sid, str) and sid and not is_withheld_path(sid) and _hex(sha) and _hex(digest)
             and (digest == sha if span is None else isinstance(span, (list, tuple)) and len(span) == 2
                  and all(type(v) is int for v in span) and 0 <= span[0] < span[1])
             and isinstance(raw.get("quote", ""), str), "invalid_endpoint")
    end = {"source_id": sid, "sha256": sha, "span": None if span is None else list(span), "digest": digest,
           "quote": raw.get("quote", "")}
    if (part := raw.get("derived")) is not None:  # a passage of extracted text
        _require(span is None and isinstance(part, Mapping) and part.keys() == {
            "locator", "utf8_start", "utf8_end", "derived_span_sha256"} and isinstance(part["locator"], str)
                 and 0 < len(part["locator"]) <= 64 and type(part["utf8_start"]) is type(part["utf8_end"]) is int
                 and 0 <= part["utf8_start"] < part["utf8_end"] and _hex(part["derived_span_sha256"]), "invalid_endpoint")
        end["derived"] = dict(part)
    return end


def _is_end(raw: Any) -> bool:
    try:
        return _check_end(raw) == raw
    except TraceError:
        return False


def _id_key(name: str) -> str:
    """What two spellings of one identifier share: `abc/sop/7` in a header is `ABC-SOP-7` in a file name."""
    return name.upper().replace("/", "-")


def _identifiers(text: str) -> tuple[str, ...]:
    """What the head of a source declares as its identifier."""
    cut = text.rfind("\n", 0, HEAD_CHARS + 1) if len(text) > HEAD_CHARS else 0  # a line cut short may look like another
    head = text[:cut] if cut > 0 else text[:HEAD_CHARS]
    return tuple(dict.fromkeys(m[1] for m in _DECLARED.finditer(head) if any(map(str.isdigit, m[1])) and 4 <= len(m[1]) <= 64))


def _paths_named(ref: str, citing: str) -> set[str]:
    """Every source a path reference in `citing` could name, whether or not it exists."""
    bare = _LINES.sub("", re.split(r"[#?]", ref, maxsplit=1)[0].rstrip(".:!?~"))
    names = {n.replace("\\", "/") for n in (bare, unquote(bare))}
    return {posixpath.normpath(p) for n in names for p in (n.lstrip("/"), posixpath.join(posixpath.dirname(citing), n))}


def _module_name(source_id: str) -> str:
    """The last part of the name a Python file is imported by."""
    folder, _, name = source_id.removesuffix(".py").rpartition("/")
    return posixpath.basename(folder) if name == "__init__" else name


class TensionStore(_Sidecar):
    """The edges of one generation. Like the other sidecars it does not lock: the owner serializes calls.

    Every `active_sources_sha` argument maps each active source to the full SHA-256 of its raw file. A changed file first
    evicts all edges that touch it (`on_corpus_delta`); `update_incremental` then adds those its own text gives, and
    `reconcile_full` rebuilds the rest, including edges between files that did not change.

    `extracted_text` maps PDF and Word sources to their text: a `ContainerExtract`, which says which file it is of, or a
    string, which needs that file's raw bytes beside it. It may be a mapping that extracts a file when asked for it."""

    FILENAME, SCHEMA, _SAVED = "tensions.v1.json", "atlas.tensions.v1", ("policy_version", "needs_reconcile")

    def __init__(self, generation: Generation, *, policy_version: str = POLICY_VERSION):
        super().__init__(generation)
        self.policy_version = self.policy_digest = policy_version
        self._clear()

    def _clear(self) -> None:
        self.edges: dict[str, dict[str, Any]] = {}  # oldest first
        self.source_index: dict[str, set[str]] = {}
        self.facts: dict[str, SourceFacts] = {}  # in memory only
        self.id_defs: dict[str, set[str]] = {}  # `_id_key` of an identifier -> the sources in `facts` that declare it
        self.unreadable: set[str] = set()  # sources that no attempt can read as they are; in memory only
        self.failed_sources: set[str] = set()  # transient failures also block incoming edges until a clean read
        self.python_signatures: dict[str, dict[str, _Signature]] = {}  # known definitions for caller-only edits
        self.needs_reconcile = True

    def __deepcopy__(self, memo: dict) -> "TensionStore":
        new = copy.copy(self)  # an edge is never changed in place, so copies can share it
        new.edges, new.facts, new.unreadable = dict(self.edges), dict(self.facts), set(self.unreadable)
        new.failed_sources = set(self.failed_sources)
        new.python_signatures = {s: dict(known) for s, known in self.python_signatures.items()}
        new.source_index = {s: set(ids) for s, ids in self.source_index.items()}
        new.id_defs = {name: set(owners) for name, owners in self.id_defs.items()}
        return new

    def _add(self, edge: dict[str, Any]) -> None:
        self.edges[edge["id"]] = edge
        for sid in _ends(edge):
            self.source_index.setdefault(sid, set()).add(edge["id"])

    def _drop(self, ids: Iterable[str]) -> list[str]:
        gone = sorted(ids)
        for edge_id in gone:
            for sid in _ends(self.edges.pop(edge_id)):
                self.source_index[sid].discard(edge_id)
                if not self.source_index[sid]:
                    del self.source_index[sid]
        return gone

    def _evict(self, cap: int) -> None:
        """Drop the least useful edges until `cap` remain: candidates first, by score and then age, verified ones last."""
        def worth(item: tuple[int, dict[str, Any]]) -> tuple:
            age, e = item
            if e["channel"] == "VERIFIED":
                return 1, VERIFIED_RANK[e["kind"]], age
            return 0, max(e["detail"].get("nli_contra", 0.5), e["detail"].get("nli_entail", 0.5)), age
        if len(self.edges) > cap:
            order = sorted(enumerate(self.edges.values()), key=worth)
            self._drop([e["id"] for _, e in order[:len(order) - cap]])

    def _shed(self) -> None:
        self._evict(len(self.edges) * 7 // 8)

    # --- invalidation ---

    def rebind(self, generation: Generation) -> None:
        """Bind to the generation the next calls describe. A new lineage or an older generation clears the store."""
        generation.cursor  # raises before anything changes
        if generation.lineage != self.generation.lineage or generation[1:3] < self.generation[1:3]:
            self._clear()
        self.generation = generation

    def validate_endpoints(self, active_sources_sha: Mapping[str, str]) -> list[str]:
        """Evict every edge with an end that is not active with exactly the bytes it was read from; returns their ids."""
        return self._drop([i for i, e in self.edges.items() if not _is_active(e, active_sources_sha)])

    def _keep_facts(self, facts: Mapping[str, SourceFacts]) -> None:
        self.facts, self.id_defs = dict(facts), {}
        for sid, known in self.facts.items():
            for name in known.identifiers:
                self.id_defs.setdefault(_id_key(name), set()).add(sid)

    def on_corpus_delta(self, changed_sources: Iterable[str], removed_sources: Iterable[str],
                        active_sources_sha: Mapping[str, str], *, generation: Generation | None = None,
                        docs: Mapping[str, bytes] | None = None, extracted_text: Mapping[str, Any] | None = None) -> list[str]:
        """Evict every edge that touches a changed or removed source, or one whose SHA differs; returns their ids.

        Also evicts an edge between unchanged sources when a changed one makes what it names ambiguous: a second source
        that declares the identifier, or a new file its path or module name could mean. The identifiers are read from
        `docs` and `extracted_text`. A changed source that is in neither might declare any, so then no edge that rests on
        an identifier stays. The next full reconciliation brings back those that still hold."""
        if generation is not None:
            self.rebind(generation)
        changed, removed = set(changed_sources), set(removed_sources)
        touched = changed | removed
        new = changed - self.facts.keys()
        gone = self._drop({i for s in touched for i in self.source_index.get(s, ())})
        gone += self.validate_endpoints(active_sources_sha)
        gone += self._drop(self._doubtful(new, removed)) if new or removed else []
        if changed and any("declared" in e["detail"] for e in self.edges.values()):
            named = self._declared_by(changed, active_sources_sha, docs or {}, extracted_text or {})
            gone += self._drop([i for i, e in self.edges.items() if "declared" in e["detail"] and (
                named is None or _id_key(e["detail"]["declared"]) in named)])
        self._keep_facts({s: f for s, f in self.facts.items() if s not in touched})
        self.unreadable -= touched
        for sid in touched:
            self.python_signatures.pop(sid, None)
        self.needs_reconcile |= bool(touched or gone)
        return sorted(gone)

    def _doubtful(self, new: set[str], removed: set[str]) -> list[str]:
        """The edges between other files whose references may mean something else now that these came or went."""
        modules = {_module_name(s) for s in new if s.endswith(".py")}
        packages = {posixpath.dirname(s) for s in new | removed if posixpath.basename(s) == "__init__.py"}

        def doubtful(e: Mapping[str, Any]) -> bool:
            detail, caller, target = e["detail"], e["src"]["source_id"], e["dst"]["source_id"]
            if e["kind"].startswith("ast_"):
                return _module_name(target) in modules or bool(packages) and not packages.isdisjoint(
                    {"", *(end[:i] for end in (caller, target) for i, c in enumerate(end) if c == "/")})
            if "ref" not in detail:
                return False
            # A path wins over a declared identifier, also once it is the only one of two that is left, and so does a link around it.
            moved, citing = new | removed if "declared" in detail else new, detail.get("cited_by", caller)
            return any(r.endswith("…") or not moved.isdisjoint(_paths_named(r, citing)) for r in (detail["ref"], *detail.get("links", ())))

        return [i for i, e in self.edges.items() if doubtful(e)]

    @staticmethod
    def _declared_by(sources: set[str], active: Mapping[str, str], docs: Mapping[str, bytes],
                     extracted: Mapping[str, Any]) -> set[str] | None:
        """Every identifier the heads of `sources` declare; None when one cannot be read, or they are too many to."""
        from .chunk import container_kind

        named, in_docs, in_texts = set(), set(docs), set(extracted)
        if len(sources) > MAX_INLINE_DOCS:
            return None
        for sid in sources:
            try:
                kind = container_kind(sid)
                if kind is not None and sid not in in_texts:
                    return None
                source = _Source(sid, docs[sid] if sid in in_docs or kind is None else None, kind, extracted[sid] if kind else None)
                if source.sha256 != active.get(sid):
                    return None
                named.update(map(_id_key, _identifiers(source.text)))
            except (*_UNREADABLE, RuntimeError) as exc:
                _why(exc)
                return None
        return named

    # --- extraction ---

    def _derive(self, docs: Mapping[str, bytes], active: Mapping[str, str], full: bool, texts: Mapping[str, Any],
                budget: _Budget) -> tuple[list[dict], dict[str, Any]]:
        """The edges the text of `docs` gives. One source is read at a time, and most of them twice."""
        from .chunk import container_kind
        from .snapshot import is_withheld_path

        skipped: dict[str, str] = {}
        truncated: list[str] = []
        failed: set[str] = set()  # not read as indexed, so nothing may point at them either
        transient: set[str] = set()  # of those, the ones that another attempt may read
        late: set[str] = set()  # there was no time for them
        in_docs, in_texts = set(docs), set(texts)  # asking a lazy mapping whether it has a file would read the file
        open_ids = [s for s in sorted(in_docs | in_texts) if s in active and not is_withheld_path(s)]
        modules = _Modules(active) if any(s.endswith(".py") for s in open_ids) else None
        python: dict[str, _Python] = {}
        cited_names = {s: h for s, h in active.items() if not is_withheld_path(s)}
        held: dict[str, _Source] = {}
        room, edges = MAX_HELD_TEXT, []
        own: dict[str, list[dict[str, Any]]] = {}

        def give_up(sid: str, exc: BaseException) -> None:
            skipped[sid] = _why(exc)
            failed.add(sid)
            self.failed_sources.add(sid)
            if isinstance(exc, (OSError, MemoryError)) or skipped[sid] in _RETRY:
                transient.add(sid)

        def read(sid: str) -> _Source | None:
            """None for a document that has no text to give and nothing else to read: it can still be pointed at."""
            if sid in held:
                return held[sid]
            kind, extracted = container_kind(sid), None
            try:
                raw = docs[sid] if sid in in_docs else None
            except (KeyError, IndexError) as exc:  # listed, but its reader no longer has it
                raise TraceError("not_supplied") from exc
            if kind and sid in in_texts:
                try:
                    extracted = texts[sid]
                except (ValueError, RuntimeError) as exc:  # encrypted, damaged, or no extractor is installed
                    skipped[sid] = _why(exc)
                    if raw is None:
                        return None
            _require(raw is not None or extracted is not None, "not_supplied")
            source = _Source(sid, raw, kind, extracted, budget)
            _require(source.sha256 == active[sid], "changed_since_indexed")
            return source

        for sid in open_ids:
            facts, revisions = SourceFacts(active[sid]), []
            try:
                budget.check()
                if (source := read(sid)) is None:
                    self.facts[sid] = facts
                    self.failed_sources.discard(sid)
                    continue
                truncated += [sid] * source.cut
                if source.container == "docx" and source.raw:
                    budget.check(len(source.raw) * PARSE_S)
                    revisions = list(_revision_edges(source, truncated))
                source.witness(0, 0)  # judge the whole document before any head-only witness is cut
                names, limit = _identifiers(source.text), len(source.data)
                near = lambda a, b: source.witness(source.byte(a), source.byte(b), limit)
                head, facts = source.text[:HEAD_CHARS], facts._replace(identifiers=names)
                if m := _TITLE.search(head):
                    facts = facts._replace(title=near(m.start(), min(m.end(), m.start() + MAX_WITNESS)))
                if names and (m := next(m for m in _DECLARED.finditer(head) if m[1] == names[0])) and (
                        w := near(_BLANK.match(head, m.start()).end(), m.end())):
                    facts = facts._replace(declared=(m[1], w))
                if sid.endswith(".py"):
                    try:
                        python[sid] = _read_python(source, modules, inline=not full)
                        marks = {name: (mark, sure, source.witness(*span, focus=parts))
                                 for name, (mark, sure, span, parts) in python[sid].deprecated.items()}
                        facts = facts._replace(deprecated={n: m for n, m in marks.items() if m[2]})
                    except _UNREADABLE as exc:  # its comments and strings can still be read
                        skipped[sid] = _why(exc)
                if source.container and len(source.data) <= room:
                    room, source.raw, held[sid] = room - len(source.data), b"", source
            except _OutOfTime:  # there may still be time for a smaller one
                late.add(sid)
                continue
            except _UNREADABLE as exc:
                give_up(sid, exc)
                continue
            own[sid], self.facts[sid] = revisions, facts

        if full:
            for sid in cited_names.keys() - set(open_ids):
                if container_kind(sid) == "pdf":  # without its text it declares nothing
                    self.facts[sid] = SourceFacts(active[sid])
                else:
                    give_up(sid, TraceError("not_supplied"))
        self._keep_facts(self.facts)
        # A declared identifier counts only while it is known to be the only one: every source was read.
        declared = {} if transient or not cited_names.keys() <= self.facts.keys() | failed | self.unreadable else {
            name: next(iter(owners)) for name, owners in self.id_defs.items() if len(owners) == 1 and (
                known := self.facts[next(iter(owners))].declared) and _id_key(known[0]) == name}
        self.python_signatures.update({s: p.signatures for s, p in python.items()})
        signatures = self.python_signatures

        def cited(target: str, ref: str) -> Mapping[str, Any] | None:
            facts = self.facts.get(target)
            if target in self.failed_sources or target in self.unreadable or facts is None and container_kind(target) != "pdf":
                return None  # not read since this store was opened: left to the next full reconciliation
            if facts and facts.declared and _id_key(facts.declared[0]) == _id_key(ref):
                return facts.declared[1]
            return (facts and facts.title) or _whole(target, active[target])

        for sid in own:
            try:
                budget.check()
                source, found = read(sid), own[sid]
                title = self.facts[sid].title
                found += _text_edges(source, cited_names, declared, cited, title["quote"] if title else "")
                if sid in python:
                    found += _python_edges(source, python[sid].calls, self.facts, active, signatures)
            except _OutOfTime:
                late.add(sid)
                continue
            except _UNREADABLE as exc:
                give_up(sid, exc)
                continue
            if len(found) > MAX_PER_SOURCE:
                found = sorted(found, key=lambda e: (e["channel"] != "VERIFIED", -VERIFIED_RANK.get(e["kind"], 0)))[:MAX_PER_SOURCE]
                truncated.append(sid)
            edges += found
            self.failed_sources.discard(sid)
        self._keep_facts({s: f for s, f in self.facts.items() if s not in failed})
        self.unreadable |= failed - transient
        # One that failed on its second reading may already have been pointed at.
        return [e for e in edges if not self.failed_sources & _ends(e)], {
            "skipped": skipped, "truncated": sorted(set(truncated)), "retry": sorted(transient), "deferred": sorted(late)}

    def _report(self, **more: Any) -> dict[str, Any]:
        return {"edges": len(self.edges), "verified": sum(e["channel"] == "VERIFIED" for e in self.edges.values()),
                "needs_reconcile": self.needs_reconcile, **more}

    def update_incremental(self, changed_docs: Mapping[str, bytes], removed_sources: Iterable[str],
                           active_sources_sha: Mapping[str, str], all_docs_meta: Mapping[str, Any] | None = None, *,
                           generation: Generation | None = None, extracted_text: Mapping[str, Any] | None = None,
                           changed_sources: Iterable[str] = (), max_inline_s: float | None = MAX_INLINE_S) -> dict[str, Any]:
        """Invalidate, then add the edges given by the changed files alone (raw bytes of added and edited sources).

        An edge to a file this store has not read since it was opened waits for `reconcile_full`, as do edges from files
        that did not change; `needs_reconcile` says so. `all_docs_meta` may supply `SourceFacts` of unchanged files (such
        as another store's `facts`); anything else in it, or facts of other bytes, is ignored. `changed_sources` names
        changed files whose content is not given: they are only invalidated. So are all of them when there are more than
        `MAX_INLINE_DOCS`, and those for which `max_inline_s` is not enough; `deferred` lists them."""
        from . import chunk, extract, snapshot, working_state  # noqa: F401 - loading them is not part of the time allowed

        budget, texts = _Budget(max_inline_s), extracted_text or {}
        changed = dict(changed_docs)
        given = changed.keys() | texts.keys()
        evicted = self.on_corpus_delta({*given, *changed_sources}, removed_sources, active_sources_sha,
                                       generation=generation, docs=changed, extracted_text=texts)
        if len(given) > MAX_INLINE_DOCS:
            return self._report(evicted=evicted, deferred=sorted(given), skipped={}, truncated=[], retry=[])
        known = {**self.facts, **{s: f for s, f in (all_docs_meta or {}).items() if isinstance(f, SourceFacts)}}
        self._keep_facts({s: f for s, f in known.items() if active_sources_sha.get(s) == f.sha256})
        edges, report = self._derive(changed, active_sources_sha, False, texts, budget)
        evicted += self._drop([i for i, e in self.edges.items() if e["kind"] in NLI_KINDS and self.failed_sources & _ends(e)])
        for edge in edges:
            self._add(edge)
        self._evict(MAX_TENSIONS)
        return self._report(evicted=evicted, **report)

    def reconcile_full(self, all_docs: Mapping[str, bytes] | Iterable[tuple[str, bytes]], active_sources_sha: Mapping[str, str],
                       *, generation: Generation | None = None, extracted_text: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Rebuild every extracted edge from the active sources, exactly as a new store would, and keep the inferred
        ones whose two ends are still active. `all_docs` may be a mapping that reads each file when asked for it. A file
        that is missing from it, or whose bytes are not the active ones, gives no edges, is the target of none, and is
        named in `skipped`. If another attempt may succeed it is also in `retry`, and `needs_reconcile` stays set."""
        if generation is not None:
            self.rebind(generation)
        docs = all_docs if isinstance(all_docs, Mapping) else dict(all_docs)
        self.validate_endpoints(active_sources_sha)
        inferred = [e for e in self.edges.values() if e["kind"] in NLI_KINDS]
        self._clear()
        edges, report = self._derive(docs, active_sources_sha, True, extracted_text or {}, _Budget())
        for edge in edges + [e for e in inferred if not self.failed_sources & _ends(e)]:
            self._add(edge)
        self._evict(MAX_TENSIONS)
        self.needs_reconcile = bool(report["retry"])
        return self._report(**report)

    def merge_nli_results(self, results: Iterable[Mapping[str, Any]], expected_gen: Any, active_sources_sha: Mapping[str, str],
                          policy_version: str, model_spec: str | Mapping[str, Any]) -> dict[str, Any]:
        """Add scored pairs as CANDIDATE edges, whatever a row claims to be; a stale batch is discarded, never raised.

        `expected_gen` is the full `Generation` (or its JSON list) the pairs were taken from. A row holds `nli_contra`
        and `nli_entail` and either both ends, `src` and `dst`, or the `edge_id` of an edge that is still here.
        `model_spec` names the model: a string, or what `compute_nli_model_spec` returned, kept as its fingerprint."""
        if isinstance(model_spec, Mapping):
            model_spec = model_spec.get("fingerprint", "")
        stale = ("stale_generation" if not isinstance(expected_gen, (list, tuple)) or tuple(expected_gen) != tuple(self.generation)
                 else "stale_policy" if policy_version != self.policy_version
                 else "invalid_model_spec" if not isinstance(model_spec, str) or not 0 < len(model_spec) <= 200 else "")
        report = {"status": stale or "ok", "merged": 0, "discarded": {}}
        lost: Counter = Counter()
        for row in () if stale else results:
            try:
                _require(isinstance(row, Mapping), "invalid_row")
                scores = {k: row.get(k) for k in ("nli_contra", "nli_entail")}
                _require(all(type(v) in (int, float) and math.isfinite(v) and 0 <= v <= 1 for v in scores.values()), "invalid_score")
                known = self.edges.get(row["edge_id"]) if isinstance(row.get("edge_id"), str) else None
                _require("src" in row and "dst" in row or known, "unknown_edge")
                ends = [_check_end((row if "src" in row and "dst" in row else known)[side]) for side in ("src", "dst")]
                _require(ends[0]["source_id"] != ends[1]["source_id"], "same_source")
                kind = NLI_KINDS[scores["nli_contra"] < scores["nli_entail"]]
                edge = _edge("CANDIDATE", kind, *({**e, "quote": _clean(e["quote"])} for e in ends),
                             {**{k: float(v) for k, v in scores.items()}, "model_id": model_spec})
                _require(not self.failed_sources & _ends(edge), "failed_endpoint")
                _require(_is_active(edge, active_sources_sha), "stale_endpoint")
            except TraceError as exc:
                lost[exc.reason] += 1
                continue
            self._drop([edge["id"]] if edge["id"] in self.edges else [])  # scored again: the newest counts as new
            self._add(edge)
            report["merged"] += 1
        self._evict(MAX_TENSIONS)
        return {**report, "discarded": dict(sorted(lost.items()))}

    # --- answers ---

    def query_edges(self, source_ids: Iterable[str] | None = None, query: str | None = None,
                    active_sources_sha: Mapping[str, str] | None = None, channel: str | None = None) -> list[dict[str, Any]]:
        """Complete matching edges, both ends each, verified first. A non-empty query keeps only edges whose
        endpoint source ids or witness quotes share a non-stopword token, then puts rarer matches first.
        Given `active_sources_sha`, an edge with an end that is not active as it was read is never returned."""
        _require(channel in (None, "VERIFIED", "CANDIDATE"), "invalid_channel")
        wanted = [source_ids] if isinstance(source_ids, str) else source_ids
        ids = None if wanted is None else {i for s in wanted for i in self.source_index.get(s, ())}
        edges = [e for i, e in self.edges.items() if (ids is None or i in ids) and channel in (None, e["channel"])
                 and (active_sources_sha is None or _is_active(e, active_sources_sha))]
        edges.sort(key=lambda e: (e["channel"] != "VERIFIED", -max(e["detail"].get("nli_contra", 0), e["detail"].get("nli_entail", 0))))
        filtering = bool(query and query.strip())
        terms = _query_tokens(query or "") if filtering else set()
        if filtering and not terms:
            return []
        if terms:
            non_year_terms = {term for term in terms if re.fullmatch(r"(?:19|20)\d{2}", term) is None}
            edge_text = [" ".join(
                e[side][k] for side in ("src", "dst") for k in ("source_id", "quote")
            ) for e in edges]
            shared = [terms & _query_tokens(text) for text in edge_text]
            keep = [bool(words) and (not non_year_terms or bool(words & non_year_terms)) for words in shared]
            edges = [e for e, wanted_edge in zip(edges, keep) if wanted_edge]
            edge_text = [text for text, wanted_edge in zip(edge_text, keep) if wanted_edge]
            def stems(text: str) -> set[str]:
                return {word[:6] for word in re.findall(r"[^\W_]+", text.lower())}

            rank_terms = stems(query or "")
            shared = [rank_terms & stems(text) for text in edge_text]
            common = Counter(t for words in shared for t in words)
            scores = [sum(math.log(1 + len(edges) / common[t]) for t in sorted(words)) for words in shared]
            edges = [edges[i] for i in sorted(range(len(edges)), key=lambda i: -scores[i])]
        return copy.deepcopy(edges)

    # --- persistence ---

    def _doc(self) -> dict[str, Any]:
        return {**super()._doc(), "edges": [*self.edges.values()], "failed_sources": sorted(self.failed_sources)}

    def _restore(self, doc: Mapping[str, Any]) -> None:
        failed = doc["failed_sources"]
        _require(type(failed) is list and all(type(s) is str and s for s in failed) and failed == sorted(set(failed)), "damaged")
        _require(doc["policy_version"] == self.policy_version and type(doc["needs_reconcile"]) is bool
                 and len(doc["edges"]) <= MAX_TENSIONS, "damaged")
        for e in doc["edges"]:
            kinds = VERIFIED_RANK if e["channel"] == "VERIFIED" else CANDIDATE_KINDS if e["channel"] == "CANDIDATE" else ()
            _require(e["kind"] in kinds and all(map(_is_end, (e["src"], e["dst"])))
                     and e == _edge(e["channel"], e["kind"], e["src"], e["dst"], e["detail"]), "damaged")
        super()._restore(doc)
        self.failed_sources = set(failed)
        for e in doc["edges"]:
            self._add(e)
