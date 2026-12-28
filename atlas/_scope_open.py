"""Which whole piece of a document an indexed passage belongs to, and how much of it fits into one answer.

`resolve_scope` finds the smallest function or class around a passage of a Python file, the heading section or paragraph
around a passage of prose, or the one page or paragraph of a container that holds it. `clip` then cuts that piece to a
number of characters without ever losing the passage itself. Where no piece is known, `surround` gives what is around the
passage instead. All work on half-open byte ranges of the exact bytes they
are given, so what they return is always a verbatim slice. Standard library only; nothing is parsed recursively, nothing
is kept, and work that would take too long ends in the passage alone, saying why.

The time limit is cooperative: it is looked at between lines and between tokens, not inside one.
"""
from __future__ import annotations

import bisect
import re
import time
import tokenize
from typing import Iterator, NamedTuple, Sequence

MAX_PY_BYTES = MAX_TEXT_SCOPE_BYTES = 262_144
MAX_LINE_BYTES, MAX_TOKENS = 16_384, 50_000
MAX_SCOPE_WORK_S = 0.05
_LINES_PER_CHECK = 256

_HEADING = re.compile(rb" {0,3}(#{1,6})(?:[ \t]|\r?\n|$)")
_FENCE = re.compile(rb" {0,3}(`{3,}|~{3,})([^\n]*)")
_BLANK = b" \t\r\n\f\v"
_CLOSES = {")": "(", "]": "[", "}": "{"}
_INTERPOLATED = {getattr(tokenize, f"{kind}STRING_{end}", -1): step for kind in "FT" for end, step in (("START", 1), ("END", -1))}


class Scope(NamedTuple):
    """`[start, end)` of the piece, and whether it is a whole one. `fallback_reason` says why it is only the passage."""
    kind: str
    start: int
    end: int
    complete: bool
    fallback_reason: str | None = None


class Window(NamedTuple):
    """The part `[start, end)` of a scope that is returned; `total_chars` is the length of the whole scope."""
    start: int
    end: int
    text: str
    truncated: bool
    total_chars: int


class _Limit(Exception):
    pass


class _Deadline:
    def __init__(self) -> None:
        self._end = time.perf_counter() + MAX_SCOPE_WORK_S

    def check(self) -> None:
        if time.perf_counter() > self._end:
            raise _Limit("timeout")


def _line_starts(data: bytes) -> list[int]:
    """The offset of every physical line, then the length of `data`."""
    starts, at = [0], 0
    while (at := data.find(b"\n", at) + 1) and at < len(data):
        starts.append(at)
    return [*starts, len(data)]


def line_range(data: bytes, start: int, end: int) -> tuple[int, int]:
    """First and last line of `[start, end)`, counted from 1."""
    first = data.count(b"\n", 0, start) + 1
    return first, first + data.count(b"\n", start, max(start, end - 1))


def _trimmed(data: bytes, start: int, end: int) -> tuple[int, int]:
    """`[start, end)` without the white space at either end; as it is when there is nothing else."""
    part = data[start:end]
    if not (core := part.strip(_BLANK)):
        return start, end
    first = start + len(part) - len(part.lstrip(_BLANK))
    return first, first + len(core)


# --- Python ------------------------------------------------------------------------------------

class _Block:
    """A definition whose end has not been seen yet."""
    __slots__ = ("kind", "first", "last", "level", "column", "body_column")

    def __init__(self, kind: str, first: int, line: int, level: int, column: int):
        self.kind, self.first, self.last, self.level, self.column = kind, first, line, level, column
        self.body_column: int | None = None  # where its indented body begins; None while it has none


def _definitions(lines: Sequence[str], deadline: _Deadline) -> Iterator[tuple[str, int, int]]:
    """`(kind, first line, last line)` of every function and class, each as soon as its end is known, so the innermost
    around any line comes first. Decorators and the comments indented like the body belong to it. SyntaxError at a
    character that starts no token and at a bracket that closes nothing: a tokenizer reports neither the same way in every
    version of Python, and some let both pass."""
    given = iter(lines)
    blocks: list[_Block] = []
    level = tokens = 0
    decorated = 0  # line of the first of the decorators just read, else 0
    begins, after_async, header, inline = True, None, None, None
    brackets: list[str] = []
    quoted = 0  # f-strings that are open: only there is "!" a token of its own

    for kind, text, (row, column), _, _ in tokenize.generate_tokens(lambda: next(given, "")):
        tokens += 1
        if tokens > MAX_TOKENS:
            raise _Limit("size_limit")
        deadline.check()
        quoted += _INTERPOLATED.get(kind, 0)
        if kind == tokenize.ERRORTOKEN or kind == tokenize.OP and (text not in tokenize.EXACT_TOKEN_TYPES or text == "!" and not quoted):
            raise SyntaxError("a character that starts no token")
        if kind == tokenize.OP and text in ("(", "[", "{"):
            brackets.append(text)
        elif kind == tokenize.OP and text in _CLOSES and (not brackets or brackets.pop() != _CLOSES[text]):
            raise SyntaxError("a bracket that closes nothing")
        if kind == tokenize.COMMENT:
            if begins:  # a line of its own
                for block in blocks:
                    if block.body_column is not None and column >= block.body_column:
                        block.last = row
            continue
        if kind == tokenize.NL:
            continue
        if kind == tokenize.INDENT:
            level += 1
            if inline is not None:
                inline.body_column, inline = len(text), None
            continue
        if inline is not None:  # its body was on the line of its header
            blocks.remove(inline)
            yield inline.kind, inline.first, inline.last
            inline = None
        if kind == tokenize.DEDENT:
            level -= 1
            while blocks and blocks[-1].level >= level:
                done = blocks.pop()
                yield done.kind, done.first, done.last
            continue
        if kind == tokenize.NEWLINE:
            for block in blocks:
                block.last = row
            begins, inline, header, after_async = True, header, None, None
            continue
        if kind == tokenize.ENDMARKER:
            break
        if begins or after_async:
            line = after_async or row
            if text == "@" and begins:
                decorated = decorated or row
            elif text == "async" and begins:
                after_async, begins = row, False
                continue
            elif text in ("def", "class") and kind == tokenize.NAME:
                header = _Block("class" if text == "class" else "function", decorated or line, row, level, column)
                blocks.append(header)
                decorated = 0
            else:
                decorated = 0
            begins, after_async = False, None
    while blocks:
        done = blocks.pop()
        yield done.kind, done.first, done.last


def _python(data: bytes, start: int, end: int, deadline: _Deadline) -> Scope | str:
    """The smallest definition around the passage, or why there is none to give. The file is read to its end first: nothing is
    called whole in a file that does not tokenize to its end, or is too long to know. Errors of grammar are not looked for.
    A class is not the scope of a passage that runs from one of its members into another, unless the passage is all of it."""
    starts = _line_starts(data)
    if max((b - a for a, b in zip(starts, starts[1:])), default=0) > MAX_LINE_BYTES:
        return "size_limit"
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return "parse_error"
    if "\r" in text.replace("\r\n", "") or "\0" in text:  # its lines would be counted otherwise
        return "parse_error"
    lines = text.removeprefix("\ufeff").replace("\r\n", "\n").split("\n")
    lines = [line + "\n" for line in lines[:-1]] + ([lines[-1] + "\n"] if lines[-1] else [])
    a, b = _trimmed(data, start, end)
    first, last = bisect.bisect_right(starts, a, 0, len(starts) - 1), bisect.bisect_right(starts, max(a, b - 1), 0, len(starts) - 1)
    found: Scope | None = None
    touched: list[tuple[int, int]] = []  # the outermost definitions so far that hold a part of the passage, not all of it
    try:
        for kind, top, bottom in _definitions(lines, deadline):
            if found or bottom < first or last < top:
                continue
            if first < top or bottom < last:
                touched = [*((a, b) for a, b in touched if a < top or bottom < b), (top, bottom)]
            elif kind == "class" and len(touched) > 1 and (first, last) != (top, bottom):
                return "no_enclosing_scope"
            else:
                found = Scope(kind, min(start, starts[top - 1]), max(end, starts[min(bottom, len(starts) - 1)]), True)
    except _Limit as limit:
        return str(limit)
    except (tokenize.TokenError, SyntaxError, ValueError, RecursionError, MemoryError):
        return "parse_error"
    return found or "no_enclosing_scope"


# --- prose -------------------------------------------------------------------------------------

def _prose(data: bytes, start: int, end: int, deadline: _Deadline) -> Scope | str:
    """The smallest heading section around the passage, else the paragraph it is in. What a fence holds is neither a
    heading nor a blank line."""
    starts = _line_starts(data)
    count = len(starts) - 1
    a, b = _trimmed(data, start, end)
    first, last = bisect.bisect_right(starts, a, 0, count) - 1, bisect.bisect_right(starts, max(a, b - 1), 0, count) - 1
    open_sections: list[tuple[int, int]] = []  # (level, line) of the headings that are around the passage's first line
    closed: dict[int, int] = {}  # line of such a heading -> the line that ends its section
    fence, before, after = b"", -1, count  # the blank lines nearest to the passage
    split = False  # a blank line or a heading inside the passage
    for i in range(count):
        if i % _LINES_PER_CHECK == 0:
            deadline.check()
        line = data[starts[i]:starts[i + 1]]
        if mark := _FENCE.match(line):
            if not fence and not (mark[1][:1] == b"`" and b"`" in mark[2]):
                fence = mark[1]
                continue
            if fence and mark[1][:1] == fence[:1] and len(mark[1]) >= len(fence) and not mark[2].strip():
                fence = b""
                continue
        if fence:
            continue
        if not line.strip(_BLANK):
            if i < first:
                before = i
            elif i <= last:
                split = True
            elif after == count:
                after = i
        elif heading := _HEADING.match(line):
            level = len(heading[1])
            if i <= first:
                while open_sections and open_sections[-1][0] >= level:
                    open_sections.pop()
                open_sections.append((level, i))
            else:
                if i <= last:
                    split = True
                elif after == count:
                    after = i
                for depth, at in open_sections:
                    if depth >= level:
                        closed.setdefault(at, i)
                if i > last and all(at in closed for _, at in open_sections):
                    break  # nothing further on can matter
    for _, at in reversed(open_sections):
        if (stop := closed.get(at, count)) > last:
            return Scope("section", min(start, starts[at]), max(end, starts[stop]), True)
    if split:
        return "no_enclosing_scope"
    return Scope("paragraph", min(start, starts[before + 1]), max(end, starts[after]), True)


# --- what callers use --------------------------------------------------------------------------

def resolve_scope(data: bytes, start: int, end: int, how: str) -> Scope:
    """The piece of `data` around its passage `[start, end)`. `how` is "python", "prose", or the kind of a part that is a
    whole by itself ("page", "paragraph"), in which case `data` is that part alone. For any other `how` the structure is not
    known here. When no piece can be given, the passage is, with `complete=False` and the reason."""
    if not 0 <= start <= end <= len(data):
        raise ValueError("the passage is not inside the document")
    passage = lambda reason: Scope("unit", start, end, False, reason)
    if how == "unit":
        return passage("no_enclosing_scope")
    if len(data) > (MAX_PY_BYTES if how == "python" else MAX_TEXT_SCOPE_BYTES):
        return passage("size_limit")
    if how not in ("python", "prose"):
        return Scope(how, 0, len(data), True)
    try:
        found = (_python if how == "python" else _prose)(data, start, end, _Deadline())
    except _Limit as limit:
        found = str(limit)
    return passage(found) if isinstance(found, str) else found


def surround(data: bytes, start: int, end: int, max_chars: int) -> tuple[int, int]:
    """The bytes around the passage `[start, end)` that hold it and up to `max_chars` characters in all: half of the spare
    room before it and half after, and what one side cannot use goes to the other. A line cut at either end is left out if
    that costs at most half of that side, so very long lines are still shown in part. Only the bytes near the passage are
    decoded; the caller has to check that what is returned is UTF-8."""
    text = lambda a, b: data[max(a, 0):b].decode("utf-8", "surrogateescape")  # gives back exactly these bytes
    spare = max_chars - len(text(start, end))
    if spare <= 0:
        return start, end
    near = 4 * spare + 4  # bytes that hold `spare` characters and any that is cut
    before, after = text(start - near, start), text(end, end + near)
    lead = before[len(before) - min(len(before), max(spare // 2, spare - len(after))):]
    if len(lead) < len(before) and before[-len(lead) - 1:][:1] != "\n":
        line = lead.find("\n") + 1  # also between the two characters of a line ending
        lead = lead[line if line <= max(1, len(lead) // 2) else 0:]
    tail = after[:spare - len(lead)]
    if len(tail) < len(after) and not tail.endswith("\n"):
        line = tail.rfind("\n") + 1
        tail = tail[:line] if line >= max(1, len(tail) / 2) else tail.removesuffix("\r") if after[len(tail)] == "\n" else tail
    size = lambda part: len(part.encode("utf-8", "surrogateescape"))
    return start - size(lead), end + size(tail)


def clip(data: bytes, scope: Scope, start: int, end: int, max_chars: int) -> Window:
    """At most `max_chars` characters of `scope` that hold the passage `[start, end)` whole: from the beginning of the scope
    if the passage is near it, else from a line shortly before the passage. Of a passage that is itself longer, its
    beginning. UnicodeDecodeError when the scope is not UTF-8."""
    text = data[scope.start:scope.end].decode("utf-8")
    if len(text) <= max_chars:
        return Window(scope.start, scope.end, text, False, len(text))
    lead = len(data[scope.start:start].decode("utf-8"))  # characters of the scope before the passage
    size = len(data[start:end].decode("utf-8"))
    if size >= max_chars:
        shown = text[lead:lead + max_chars]
        return Window(start, start + len(shown.encode("utf-8")), shown, True, len(text))
    first = 0
    if lead + size > max_chars:
        first = lead - (max_chars - size) // 4  # some of what leads up to it, more of what follows
        if first > 0 and text[first - 1] != "\n":
            line = text.find("\n", first, lead) + 1
            first = line or lead
    stop = first + max_chars
    if stop < len(text) and text[stop - 1:stop + 1] == "\r\n" and stop - 1 >= lead + size:
        stop -= 1  # never half a line ending
    shown = text[first:stop]
    at = scope.start + len(text[:first].encode("utf-8"))
    return Window(at, at + len(shown.encode("utf-8")), shown, True, len(text))


def focus_window(data: bytes, scope: Scope, start: int, end: int, max_chars: int) -> tuple[Window, Window | None]:
    """A contiguous body around the indexed passage and, when separate, up to three exact declaration-header lines."""
    whole = clip(data, scope, start, end, max_chars)
    if not whole.truncated:
        return whole, None
    total = whole.total_chars
    size = len(data[start:end].decode("utf-8"))
    if size >= max_chars:
        return whole, None
    starts = _line_starts(data)
    header, stop = None, scope.start
    for _ in range(3):
        nl = data.find(b"\n", stop, min(start, scope.end))
        if nl < 0:
            break
        stop = nl + 1
        text = data[scope.start:stop].decode("utf-8")
        if len(text) > min(max_chars // 2, max_chars - size):
            break
        header = Window(scope.start, stop, text, True, total)
        if text.rstrip().endswith((":", "{", ";")) or "=>" in text:
            break
    budget = max_chars - (len(header.text) if header else 0)
    if size >= budget:  # a header never displaces the indexed passage
        header, budget = None, max_chars
    lo = bisect.bisect_right(starts, start, 0, len(starts) - 1) - 1
    hi = bisect.bisect_right(starts, max(start, end - 1), 0, len(starts) - 1) - 1
    a, b = max(scope.start, starts[lo]), min(scope.end, starts[hi + 1])
    def chars(x, y):
        return len(data[x:y].decode("utf-8"))
    if chars(a, b) <= budget:
        before = after = 0
        while True:
            sides = ([(lo - 1, starts[lo - 1], b)] if lo > 0 and starts[lo - 1] >= scope.start else []) + (
                [(hi + 1, a, starts[hi + 2])] if hi + 2 < len(starts) and starts[hi + 2] <= scope.end else [])
            if not sides:
                break
            _, x, y = sides[0] if len(sides) == 1 or before <= after and sides[0][0] == lo - 1 else sides[-1]
            if chars(x, y) > budget:
                if len(sides) == 1:
                    break
                sides.remove((_, x, y))
                if not sides or chars(sides[0][1], sides[0][2]) > budget:
                    break
                _, x, y = sides[0]
            if x < a:
                lo -= 1
                before += 1
            else:
                hi += 1
                after += 1
            a, b = x, y
        body = Window(a, b, data[a:b].decode("utf-8"), True, total)
    else:  # a long physical line keeps the established UTF-8-safe clipping behavior
        body = clip(data, scope, start, end, budget)
    if header and body.start <= header.end:  # adjacent or overlapping intervals are one continuous returned span
        body = Window(header.start, body.end, data[header.start:body.end].decode("utf-8"), True, total)
        header = None
    return body, header
