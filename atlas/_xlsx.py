"""Bounded reader of `.xlsx` workbooks: stored cell values as canonical text, standard library only.

A workbook becomes blocks of whole rows. Each block is one JSON array per line, the sheet first, then its populated rows:

    ["sheet",0,"Revisions","visible"]
    [12,["A","text","Amendment"],["C","number","12500.00"]]
    [19,["B","uncalculated",null]]

Values are what the file stores: a number keeps its exact digits, a date serial stays a number, and the result of a formula is
marked `cached:` because it may be stale. A formula itself is never told. Nothing is evaluated, fetched, or written to disk.

Reading is all or nothing. A limit that is exceeded, a part that cannot be resolved without doubt, or a value that cannot be read
raises `WorkbookError`; no part of such a workbook is returned. The limits are inclusive and part of the pinned extractor spec.
"""
from __future__ import annotations

import codecs
import datetime
import functools
import io
import itertools
import json
import re
import struct
import zipfile
import zlib
from typing import Any, Iterable, Iterator, Mapping, NamedTuple, Sequence
from xml.etree import ElementTree as ET

KIB, MIB = 1024, 1024 * 1024
MAX_ZIP_ENTRIES, MAX_DIRECTORY_BYTES, MAX_DECLARED_BYTES = 1024, 512 * KIB, 128 * MIB
MAX_XML_BYTES, MAX_SHEET_BYTES, MAX_STRINGS_BYTES, MAX_PACKAGE_BYTES = 32 * MIB, 16 * MIB, 8 * MIB, MIB
MAX_RATIO, READ_BYTES, MAX_XML_DEPTH, MAX_XML_ELEMENTS = 200, 64 * KIB, 64, 2_000_000
MAX_SHEETS, MAX_ROWS, MAX_CELLS, MAX_STRINGS, MAX_STRINGS_TEXT = 64, 100_000, 500_000, 100_000, 4 * MIB
MAX_CELL_BYTES, MAX_ROW_BYTES, MAX_DOCUMENT_BYTES, MAX_SEGMENTS = 16 * KIB, 64 * KIB, 8 * MIB, 16_384
BLOCK_ROWS, BLOCK_BYTES = 50, 3840
# What a hostile file could make the XML parser itself hold, before any of its elements is seen here.
MAX_TAG_CHARS, MAX_XML_NAMES = MIB, 4096  # from one "<" to the next; different element and attribute names
MAX_TABS, MAX_NAME_CHARS = 256, 255  # sheets of any kind, also those without cells; characters of a sheet's name
LAST_ROW, LAST_COLUMN = 1_048_576, 16_384  # XFD1048576
JOINER_BYTES = 2  # between two blocks of the joined document, see `chunk.DERIVED_SEGMENT_JOINER`
GUARD_REVISION = "xlsx-guard-2"  # raise it with every change of what `_open_guard` protects in a workbook: files are read again

S = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_TYPES = "{http://schemas.openxmlformats.org/package/2006/content-types}"
_RELS = "{http://schemas.openxmlformats.org/package/2006/relationships}"
_REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_STRICT = "http://purl.oclc.org/ooxml/"
_CONTENT = "application/vnd.openxmlformats-officedocument.spreadsheetml."
_VISIBILITY = {"visible": "visible", "hidden": "hidden", "veryHidden": "veryHidden"}
# What a worksheet is made of. Anything else in its namespace, or one of these names in another, is not passed over in silence.
_IN_WORKSHEET = frozenset("""sheetPr dimension sheetViews sheetFormatPr cols sheetData sheetCalcPr sheetProtection protectedRanges scenarios
    autoFilter sortState dataConsolidate customSheetViews mergeCells phoneticPr conditionalFormatting dataValidations hyperlinks printOptions
    pageMargins pageSetup headerFooter rowBreaks colBreaks customProperties cellWatches ignoredErrors smartTags drawing legacyDrawing
    legacyDrawingHF drawingHF picture oleObjects controls webPublishItems tableParts extLst""".split())
_NO_CELLS = {f"{_REL}/chartsheet": "chartsheet", f"{_REL}/dialogsheet": "dialogsheet"}  # sheets of a kind that holds no cells
_DECLARED = re.compile(r"<\?xml[^>]*?\bencoding\s*=\s*[\"']([^\"']*)[\"']")
_CELL_REF = re.compile(r"([A-Z]{1,3})([1-9][0-9]{0,6})", re.ASCII)
_ROW_REF = re.compile(r"[1-9][0-9]{0,6}", re.ASCII)
_LOCATOR = re.compile(r"xlsx:sheet=(0|[1-9][0-9]{0,2});rows=([1-9][0-9]{0,6})-([1-9][0-9]{0,6})", re.ASCII)
_ESCAPED = re.compile(r"_x([Dd][89ABab][0-9A-Fa-f]{2})__x([Dd][C-Fc-f][0-9A-Fa-f]{2})_|_x([0-9A-Fa-f]{4})_")
_SPACE = " \t\r\n"
_NUMBER = re.compile(r"[-+]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][-+]?[0-9]+)?", re.ASCII)
ERRORS = frozenset({"#NULL!", "#DIV/0!", "#VALUE!", "#REF!", "#NAME?", "#NUM!", "#N/A", "#GETTING_DATA", "#SPILL!", "#CALC!", "#FIELD!",
                    "#CONNECT!", "#BLOCKED!", "#UNKNOWN!"})
_DATE = re.compile(r"(?:([0-9]{4})-([0-9]{2})-([0-9]{2}))?(?:(?:^|(?<=[0-9])T)([0-9]{2}):([0-9]{2})(?::([0-9]{2})(?:\.[0-9]{1,9})?)?"
                   r"(?:Z|[-+](?:0[0-9]|1[0-4]):[0-5][0-9])?)?", re.ASCII)


class WorkbookError(ValueError):
    """A workbook that is not read; `reason` is a stable code and `detail` never quotes the file."""

    def __init__(self, reason: str, detail: str):
        super().__init__(f"{reason}: {detail}")
        self.reason, self.detail = reason, detail


_corrupt = functools.partial(WorkbookError, "corrupt_xlsx")
_unsupported = functools.partial(WorkbookError, "unsupported_xlsx")
_unsafe = functools.partial(WorkbookError, "unsafe_xml_xlsx")


def _limit(value: int, most: int, what: str) -> None:
    if value > most:
        raise WorkbookError("resource_limit_xlsx", what)


class Sheet(NamedTuple):
    """A tab of the workbook. `rows` are its first and last populated row, None if it has none."""
    index: int  # its place among all tabs, from 0
    name: str
    visibility: str
    kind: str = "worksheet"
    rows: tuple[int, int] | None = None


class Workbook(NamedTuple):
    sheets: tuple[Sheet, ...]
    blocks: tuple[tuple[str, bytes], ...]  # (locator, canonical text)


# ---------------------------------------------------------------------- places
def make_locator(sheet: int, first: int, last: int) -> str:
    return f"xlsx:sheet={sheet};rows={first}-{last}"


def parse_locator(locator: Any) -> tuple[int, int, int]:
    """`(sheet index, first row, last row)` of a canonical locator, else ValueError. A sheet's name is never part of one."""
    match = _LOCATOR.fullmatch(locator) if isinstance(locator, str) else None
    sheet, first, last = map(int, match.groups()) if match else (0, 1, 0)
    if not (sheet < MAX_TABS and first <= last <= LAST_ROW):
        raise ValueError(f"non-canonical derived locator {locator!r}")
    return sheet, first, last


def pack_place(sheet: int, first: int, last: int) -> int:
    """One number for a place, in the order of the workbook."""
    return sheet << 42 | first << 21 | last


def unpack_place(place: int) -> tuple[int, int, int]:
    return place >> 42, place >> 21 & 0x1FFFFF, place & 0x1FFFFF


@functools.lru_cache(20_000)
def _column_number(letters: str) -> int:
    n = 0
    for letter in letters:
        n = 26 * n + ord(letter) - 64
    return n


@functools.lru_cache(LAST_COLUMN)
def _column_letters(n: int) -> str:
    out = ""
    while n:
        n, rest = divmod(n - 1, 26)
        out = chr(65 + rest) + out
    return out


# ---------------------------------------------------------------------- the ZIP container
def _inventory(raw: bytes) -> tuple[dict[str, zipfile.ZipInfo], int]:
    """The members by case-folded name, and where the central directory begins. The directory is measured before
    `ZipFile` makes an object of each entry."""
    if raw[:8] == b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1":  # what a workbook with a password is, and what an old `.xls` is
        if "EncryptedPackage".encode("utf-16-le") in raw:
            raise WorkbookError("encrypted_xlsx", "the workbook is protected by a password")
        raise _unsupported("not an Office Open XML package")
    end = raw.rfind(b"PK\x05\x06", max(0, len(raw) - 22 - 0xFFFF))
    if end < 0 or len(raw) - end < 22:
        raise _corrupt("no end of the ZIP directory")
    disk, first_disk, here, total, size, start, comment = struct.unpack_from("<4H2LH", raw, end + 4)
    if raw[max(end - 20, 0):end][:4] == b"PK\x06\x07" or 0xFFFF in (disk, first_disk, here, total) or 0xFFFFFFFF in (size, start):
        raise _unsupported("ZIP64")
    if disk or first_disk or here != total:
        raise _unsupported("a ZIP archive of several disks")
    _limit(total, MAX_ZIP_ENTRIES, "ZIP entries")
    _limit(size, MAX_DIRECTORY_BYTES, "ZIP directory")
    if end + 22 + comment != len(raw) or start + size != end:
        raise _corrupt("the ZIP directory is not where it says")
    at = start
    for _ in range(total):
        if raw[at:at + 4] != b"PK\x01\x02" or at + 46 > end:
            raise _corrupt("the ZIP directory is damaged")
        if 0xFFFFFFFF in (*struct.unpack_from("<2L", raw, at + 20), *struct.unpack_from("<L", raw, at + 42)):
            raise _unsupported("ZIP64")
        if struct.unpack_from("<H", raw, at + 34) != (0,):
            raise _unsupported("a ZIP archive of several disks")
        at += 46 + sum(struct.unpack_from("<3H", raw, at + 28))
    if at != end:
        raise _corrupt("the ZIP directory has other entries than it says")
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            infos = archive.infolist()
    except Exception as exc:  # whatever the archive reader raises on hostile bytes
        raise _corrupt(type(exc).__name__) from exc
    if len(infos) != total:
        raise _corrupt("the ZIP directory has other entries than it says")
    members: dict[str, zipfile.ZipInfo] = {}
    declared = 0
    for info in infos:
        name = info.orig_filename  # as it is stored: on Windows `filename` has "/" for "\\"
        if info.flag_bits & 0x2041:
            raise WorkbookError("encrypted_xlsx", "an encrypted ZIP entry")
        if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
            raise _unsupported("compression method")
        path = name.removesuffix("/")
        if any(part in ("", ".", "..") for part in path.split("/")) or re.search(r"[\\\x00-\x1f\x7f]|^[A-Za-z]:", name):
            raise _corrupt("an invalid ZIP entry name")
        if (key := path.casefold()) in members:
            raise _corrupt("two ZIP entries of the same name")
        members[key] = info
        declared += info.file_size
        if key.endswith((".xml", ".rels")):
            _limit(info.file_size, MAX_RATIO * info.compress_size, "compression ratio")
    _limit(declared, MAX_DECLARED_BYTES, "declared size of the archive")
    return members, start


def _inflated(raw: bytes, info: zipfile.ZipInfo, directory: int) -> Iterator[bytes]:
    """The bytes of one member in pieces of at most `READ_BYTES`. After the last one its end, size and checksum are found right,
    or this raises: what a member has beyond its declared size is never just left out."""
    head = raw[info.header_offset:info.header_offset + 30]
    if len(head) < 30 or head[:4] != b"PK\x03\x04":
        raise _corrupt("a ZIP entry is not where the directory says")
    flags, method = struct.unpack_from("<2H", head, 6)
    name_len, extra_len = struct.unpack_from("<2H", head, 26)
    start = info.header_offset + 30 + name_len + extra_len
    name = raw[info.header_offset + 30:info.header_offset + 30 + name_len]
    stop = start + info.compress_size
    if flags & 0x2041:
        raise WorkbookError("encrypted_xlsx", "an encrypted ZIP entry")
    if (name != info.orig_filename.encode("utf-8" if info.flag_bits & 0x800 else "cp437") or method != info.compress_type
            or stop > directory):
        raise _corrupt("a ZIP entry differs from the directory")
    size = crc = 0
    if method == zipfile.ZIP_STORED:
        pieces: Iterable[bytes] = (raw[at:min(at + READ_BYTES, stop)] for at in range(start, stop, READ_BYTES))
    else:
        pieces = _inflate(raw, start, stop)
    for piece in pieces:
        size, crc = size + len(piece), zlib.crc32(piece, crc)
        if size > info.file_size:
            raise _corrupt("a ZIP entry is larger than declared")
        yield piece
    if size != info.file_size or crc != info.CRC:
        raise _corrupt("a ZIP entry does not have its declared size or checksum")


def _inflate(raw: bytes, at: int, stop: int) -> Iterator[bytes]:
    engine, waiting = zlib.decompressobj(-zlib.MAX_WBITS), b""
    while not engine.eof:
        if not waiting:
            waiting = raw[at:min(at + READ_BYTES, stop)]
            at += len(waiting)
        fed = len(waiting)
        try:
            piece = engine.decompress(waiting, READ_BYTES)
        except zlib.error as exc:
            raise _corrupt("a damaged ZIP entry") from exc
        waiting = engine.unconsumed_tail
        if piece:
            yield piece
        elif not fed and not engine.eof:
            raise _corrupt("a ZIP entry that breaks off")
    if engine.unused_data or waiting or at < stop:
        raise _corrupt("a ZIP entry with something after its end")


# ---------------------------------------------------------------------- XML
def _checked_text(pieces: Iterator[bytes]) -> Iterator[str]:
    """The text of an XML part. Nothing is passed on before it was searched for what must not reach the parser, also where that
    runs over the end of a piece. As `str` it pins the parser to UTF-8, so its own guess at an encoding never counts."""
    decoder, held, started, open_for = codecs.getincrementaldecoder("utf-8")("strict"), "", False, 0
    for piece in itertools.chain(pieces, (None,)):
        final = piece is None
        if piece and b"\x00" in piece:
            raise _unsupported("XML with NUL bytes")
        try:
            text = held + decoder.decode(piece or b"", final)
        except UnicodeDecodeError as exc:
            raise _unsupported("XML that is not UTF-8") from exc
        held = ""
        if not started:
            if len(text) < 1024 and not final:
                held = text
                continue
            started, text = True, text.removeprefix("\ufeff")
            if text.startswith("\ufeff"):
                raise _unsupported("XML with more than one byte order mark")
            if text.startswith("<?xml") and "?>" not in text[:1024]:
                raise _corrupt("an XML declaration without an end")
            if (declared := _DECLARED.match(text)) and declared[1].lower() != "utf-8":
                raise _unsupported("XML in another encoding")
        lowered = text.lower()
        if "<!doctype" in lowered or "<!entity" in lowered:
            raise _unsafe("DOCTYPE and ENTITY declarations are not allowed")
        if not final and (cut := text.rfind("<", max(0, len(text) - 8))) >= 0:  # it may be the beginning of one
            text, held = text[:cut], text[cut:]
        if (first := text.find("<")) >= 0:
            _limit(open_for + first, MAX_TAG_CHARS, "one XML tag")
            open_for = len(text) - text.rfind("<")
        else:
            open_for += len(text)
            _limit(open_for, MAX_TAG_CHARS, "one XML tag")
        if text:
            yield text


class _Feed:
    """What `iterparse` reads from: it asks for bytes and is given the next piece of text."""

    def __init__(self, texts: Iterator[str]):
        self._texts = texts

    def read(self, _size: int = -1) -> str:
        return next(self._texts, "")


class _Package:
    """The parts of one workbook file, and how much of it was read so far."""

    def __init__(self, raw: bytes):
        self.raw = raw
        self.members, self.directory = _inventory(raw)
        self.read = self.elements = 0

    def walk(self, part: str, cap: int, root: str) -> Iterator[tuple[bool, ET.Element, list[str]]]:
        """`(does it begin, the element, the tags it is in with its own)` for every element of a part, in order. An element is
        forgotten once it ended, so the tree never grows: what is needed of one is taken when it is given."""
        info = self.members[part.casefold()]
        if info.orig_filename.endswith("/"):
            raise _corrupt("a folder in place of a part")
        _limit(info.file_size, cap, "size of an XML part")
        self.read += info.file_size  # more than that is refused while it is read
        _limit(self.read, MAX_XML_BYTES, "XML read in all")
        tags: list[str] = []
        elements: list[ET.Element] = []
        names: set[str] = set()
        try:
            for event, element in ET.iterparse(_Feed(_checked_text(_inflated(self.raw, info, self.directory))), ("start", "end")):
                if event == "start":
                    tag = element.tag
                    self.elements += 1
                    if self.elements > MAX_XML_ELEMENTS:
                        raise WorkbookError("resource_limit_xlsx", "XML elements")
                    tags.append(tag)
                    elements.append(element)
                    if tag not in names or not names.issuperset(element.keys()):
                        names.add(tag)
                        names.update(element.keys())
                        _limit(len(names), MAX_XML_NAMES, "different XML names")
                    if len(tags) > MAX_XML_DEPTH:
                        raise WorkbookError("resource_limit_xlsx", "XML depth")
                    if len(tags) == 1 and tag != root:
                        raise (_unsupported if _STRICT in tag else _corrupt)("another kind of XML part than expected")
                    yield True, element, tags
                else:
                    yield False, element, tags
                    tags.pop()
                    elements.pop()
                    element.clear()
                    if elements:
                        del elements[-1][:]
        except ET.ParseError as exc:
            raise _corrupt("malformed XML") from exc


# ---------------------------------------------------------------------- the parts that say what the sheets are
def _content_types(package: _Package) -> Mapping[str, str]:
    """Part name, case-folded and without the first "/" -> content type."""
    if "[content_types].xml" not in package.members:
        raise _corrupt("no list of content types")
    by_extension: dict[str, str] = {}
    by_name: dict[str, str] = {}
    for begins, element, tags in package.walk("[Content_Types].xml", MAX_PACKAGE_BYTES, _TYPES + "Types"):
        if not begins or len(tags) != 2:
            continue
        if element.tag == _TYPES + "Default":
            table, key = by_extension, element.get("Extension", "").casefold()
        elif element.tag == _TYPES + "Override":
            table, key = by_name, element.get("PartName", "").casefold()
            if not key.startswith("/"):
                raise _corrupt("a content type of no part")
            key = key[1:]
        else:
            continue
        if not key or key in table:
            raise _corrupt("two content types for the same parts")
        table[key] = element.get("ContentType", "").strip().lower()
    return {key: by_name.get(key, by_extension.get(key.rpartition(".")[2], "")) for key in package.members}


def _target(package: _Package, target: str) -> str:
    """The member that a relationship of the workbook names."""
    path = target[1:] if target.startswith("/") else f"xl/{target}"
    if re.search(r"[\\%:?#\x00-\x1f]", path) or any(part in ("", ".", "..") for part in path.split("/")):
        raise _unsafe("a relationship that leads out of the package, or is written in more than one way")
    if (key := path.casefold()) not in package.members:
        raise _corrupt("a relationship to a part that is missing")
    return key


def _relationships(package: _Package) -> dict[str, tuple[str, str]]:
    """Relationship id -> (type, target as it is written)."""
    if "xl/_rels/workbook.xml.rels" not in package.members:
        raise _corrupt("no list of relationships")
    found: dict[str, tuple[str, str]] = {}
    for begins, element, tags in package.walk("xl/_rels/workbook.xml.rels", MAX_PACKAGE_BYTES, _RELS + "Relationships"):
        if not begins or len(tags) != 2 or element.tag != _RELS + "Relationship":
            continue
        name, mode = element.get("Id", ""), element.get("TargetMode", "Internal")
        if mode != "Internal":
            raise _unsafe("a relationship of the workbook to something outside of it")
        if not name or name in found:
            raise _corrupt("two relationships with the same id")
        found[name] = element.get("Type", ""), element.get("Target", "")
    return found


def _tabs(package: _Package) -> list[tuple[str, str, str]]:
    """`(name, visibility, relationship id)` of every tab, in the order of the workbook."""
    tabs: list[tuple[str, str, str]] = []
    listed = 0
    for begins, element, tags in package.walk("xl/workbook.xml", MAX_PACKAGE_BYTES, S + "workbook"):
        if begins and _local(element.tag) == "sheets" and tags != [S + "workbook", S + "sheets"]:
            raise _unsupported("a list of sheets of another kind or place than expected")
        if not begins or len(tags) < 2 or tags[1] != S + "sheets":
            continue
        if len(tags) == 2:
            listed += 1
            if listed > 1:
                raise _corrupt("two lists of sheets")
        elif len(tags) == 3:
            if element.tag != S + "sheet":
                raise _unsupported("something else than sheets in the list of them")
            name, state = _plain(element.get("name", "")), element.get("state", "visible")
            if not name or len(name) > MAX_NAME_CHARS or state not in _VISIBILITY or not element.get(f"{{{_REL}}}id"):
                raise _corrupt("a sheet without a valid name, state or relationship")
            _limit(len(tabs) + 1, MAX_TABS, "sheets of any kind")
            tabs.append((name, _VISIBILITY[state], element.get(f"{{{_REL}}}id", "")))
    if not tabs:  # no workbook is without a sheet, so this is damage and not an empty one
        raise _corrupt("no list of sheets")
    if len({name.casefold() for name, *_ in tabs}) != len(tabs):
        raise _corrupt("two sheets of the same name")
    return tabs


def _local(tag: str) -> str:
    """The name of an element without its namespace."""
    return tag.rpartition("}")[2]


def _plain(text: str) -> str:
    """Text without the escapes of SpreadsheetML: `_x000D_` is a character, `_x005F_x000D_` is the text `_x000D_`. Half of a
    surrogate pair stands for no character, so it stays as it is written."""
    def character(match: re.Match[str]) -> str:
        if match[3] is None:
            return chr(0x10000 + ((int(match[1], 16) - 0xD800) << 10) + int(match[2], 16) - 0xDC00)
        return match[0] if 0xD800 <= (code := int(match[3], 16)) < 0xE000 else chr(code)

    return _ESCAPED.sub(character, text) if "_x" in text else text


def _shared_strings(package: _Package, part: str) -> list[str]:
    """Every shared string with its runs of rich text joined and without phonetic guides."""
    strings: list[str] = []
    text: list[str] = []
    size = 0
    for begins, element, tags in package.walk(part, MAX_STRINGS_BYTES, S + "sst"):
        depth = len(tags)
        if begins and depth == 2 and element.tag not in (S + "si", _EXT):
            raise _unsupported("something else than texts in the list of shared strings")
        if depth < 2 or tags[1] != S + "si":
            continue
        if begins:
            if depth == 2:
                text = []
                _limit(len(strings) + 1, MAX_STRINGS, "shared strings")
            else:
                _check_rich_text(tags, 2)
        elif depth == 2:
            strings.append(_plain("".join(text)))
            size += len(strings[-1].encode("utf-8"))
            _limit(size, MAX_STRINGS_TEXT, "text of the shared strings")
        elif _is_run_text(tags, 2):
            text.append(element.text or "")
    return strings


_T, _R, _RPR = S + "t", S + "r", S + "rPr"
_IN_RICH_TEXT, _IN_RUN = {_T, _R, S + "rPh", S + "phoneticPr"}, {_T, _RPR}


def _check_rich_text(tags: Sequence[str], at: int) -> None:
    """Refuse text that is put together in another way than from the runs known here: it must not be lost without a word."""
    inside = tags[at:]
    if inside[0] not in _IN_RICH_TEXT or len(inside) == 2 and inside[0] == _R and inside[1] not in _IN_RUN or (
            _T in inside[:-1]):
        raise _unsupported("an unknown element in a text")


def _is_run_text(tags: Sequence[str], at: int) -> bool:
    return tags[at:] == [_T] or tags[at:] == [_R, _T]


# ---------------------------------------------------------------------- cells
def _is_date(value: str) -> bool:
    if not value or (match := _DATE.fullmatch(value)) is None:
        return False
    year, month, day, hour, minute, second = (None if part is None else int(part) for part in match.groups())
    try:
        if year is not None:
            datetime.date(year, month, day)
        return (hour is None or hour < 24) and (minute is None or minute < 60) and (second is None or second < 60)
    except ValueError:
        return False


def _value(kind: str, stored: str, strings: Sequence[str]) -> tuple[str, str]:
    """`(type, value)` of what a cell stores in `<v>`, by its `t`."""
    if kind == "str":
        return "text", _plain(stored)
    token = stored.strip(_SPACE)
    if kind == "s":
        if not (token.isascii() and token.isdigit() and len(token) <= 10 and int(token) < len(strings)):
            raise _corrupt("a cell names a shared string that does not exist")
        return "text", strings[int(token)]
    if kind == "n" and _NUMBER.fullmatch(token):
        return "number", token
    if kind == "b" and token in ("0", "1"):
        return "boolean", "TRUE" if token == "1" else "FALSE"
    if kind == "e" and token in ERRORS:
        return "error", token
    if kind == "d" and _is_date(token):
        return "date", token
    raise _corrupt("a cell with a value that is not of its type")


TYPES_OF_CELLS = frozenset({"n", "s", "str", "inlineStr", "b", "e", "d"})
_V, _F, _IS, _C, _ROW, _DATA, _EXT = (S + name for name in ("v", "f", "is", "c", "row", "sheetData", "extLst"))


class _Cell:
    """A cell while it is being read."""
    __slots__ = ("column", "kind", "stored", "formula", "inline", "seen")

    def __init__(self, column: int, kind: str):
        self.column, self.kind, self.formula = column, kind, False
        self.stored: str | None = None
        self.inline: list[str] | None = None
        self.seen = 0  # which of its parts it had

    def content(self, strings: Sequence[str]) -> tuple[str, str | None] | None:
        """`(type, value)`, or None if it holds nothing."""
        if (self.inline is not None) != (self.kind == "inlineStr") and (self.inline is not None or self.stored is not None):
            raise _corrupt("a cell whose text is not where its type says")
        if self.inline is not None:
            found = "text", _plain("".join(self.inline))
            if self.stored and _plain(self.stored) != found[1]:
                raise _corrupt("a cell with two values")
            if self.formula and not self.stored:  # only `<v>` holds a result; what stands beside a formula is none
                return "uncalculated", None
        elif self.stored is None or not self.stored and self.kind != "str":
            return ("uncalculated", None) if self.formula else None
        else:
            found = _value(self.kind, self.stored, strings)
        _limit(len(found[1].encode("utf-8")), MAX_CELL_BYTES, "text of one cell")
        if self.formula:
            return f"cached:{found[0]}", found[1]
        return found if found[1] else None


def _json(value: str | None) -> str:
    """As `json.dumps(value, ensure_ascii=False)`, without making an encoder for every cell."""
    return "null" if value is None else json.encoder.encode_basestring(value)


def cell_text(column: str, kind: str, value: str | None) -> str:
    return f'["{column}","{kind}",{_json(value)}]'


def header_text(index: int, name: str, visibility: str) -> str:
    return f'["sheet",{index},{_json(name)},"{visibility}"]'


class _Blocks:
    """Rows packed into blocks as they come: at most `BLOCK_ROWS` of one sheet or `BLOCK_BYTES` with its line, never a part of one."""

    def __init__(self) -> None:
        self.done: list[tuple[str, bytes]] = []
        self.size = 0
        self.sheet, self.header = 0, b""
        self.rows: list[bytes] = []
        self.first = self.last = self.held = 0

    def begin(self, sheet: int, header: bytes) -> None:
        self.sheet, self.header = sheet, header

    def add(self, row: int, line: bytes) -> None:
        if self.rows and (len(self.rows) == BLOCK_ROWS or self.held + 1 + len(line) > BLOCK_BYTES):
            self.end()
        if not self.rows:
            self.first, self.held = row, len(self.header)
        self.rows.append(line)
        self.last, self.held = row, self.held + 1 + len(line)

    def end(self) -> None:
        if not self.rows:
            return
        self.size += self.held + (JOINER_BYTES if self.done else 0)
        _limit(self.size, MAX_DOCUMENT_BYTES, "canonical text of the workbook")
        _limit(len(self.done) + 1, MAX_SEGMENTS, "blocks of rows")
        self.done.append((make_locator(self.sheet, self.first, self.last), b"\n".join((self.header, *self.rows))))
        self.rows = []


class _Counts:
    rows = cells = 0  # of all sheets, whatever is in them


def _read_sheet(package: _Package, part: str, strings: Sequence[str], counts: _Counts, blocks: _Blocks) -> tuple[int, int] | None:
    """Put the populated rows of a worksheet into `blocks`; returns the first and last of them."""
    row = column = 0
    filled: list[str] = []
    bounds: tuple[int, int] | None = None
    cell: _Cell | None = None
    has_data = False
    for begins, element, tags in package.walk(part, MAX_SHEET_BYTES, S + "worksheet"):
        depth = len(tags)
        if depth < 2:
            continue
        if tags[1] != _DATA:
            if begins:
                _check_beside_data(element.tag, depth)
            continue
        tag = tags[-1]
        if not begins:
            if cell is not None and depth >= 5:
                if depth == 5 and tag == _V:
                    cell.stored = element.text or ""
                elif depth >= 6 and tags[4] == _IS and _is_run_text(tags, 5):
                    cell.inline.append(element.text or "")
            elif depth == 4 and cell is not None:
                if (content := cell.content(strings)) is not None:
                    filled.append(cell_text(_column_letters(cell.column), *content))
                cell = None
            elif depth == 3 and filled:
                line = f"[{row},{','.join(filled)}]".encode("utf-8")
                _limit(len(line), MAX_ROW_BYTES, "text of one row")
                blocks.add(row, line)
                bounds = bounds[0] if bounds else row, row
                filled = []
        elif depth == 2:
            if has_data:
                raise _corrupt("two tables of cells in one sheet")
            has_data = True
        elif depth == 3:
            if tag != _ROW:
                raise _unsupported("something else than rows in a table of cells")
            counts.rows += 1
            _limit(counts.rows, MAX_ROWS, "rows")
            row, column = _next_row(element.get("r"), row), 0
        elif depth == 4 and tag == _C:
            counts.cells += 1
            _limit(counts.cells, MAX_CELLS, "cells")
            column = _next_column(element.get("r"), row, column)
            if (kind := element.get("t", "n")) not in TYPES_OF_CELLS:
                raise _unsupported("a cell of an unknown type")
            cell = _Cell(column, kind)
        elif depth == 4 and tag != _EXT:
            raise _unsupported("something else than cells in a row")
        elif depth == 5 and cell is not None:
            part_of = {_V: 1, _F: 2, _IS: 4, _EXT: 8}.get(tag)
            if part_of is None:
                raise _unsupported("an unknown element in a cell")
            if cell.seen & part_of:
                raise _corrupt("a cell with two values")
            cell.seen |= part_of
            cell.formula = cell.formula or tag == _F
            if tag == _IS:
                cell.inline = []
        elif depth >= 6 and cell is not None:
            if tags[4] == _IS:
                _check_rich_text(tags, 5)
            elif tags[4] != _EXT:
                raise _corrupt("an element inside a value")
    if not has_data:
        raise _corrupt("a worksheet without a table of cells")
    blocks.end()
    return bounds


def _check_beside_data(tag: str, depth: int) -> None:
    """Refuse an element of a worksheet outside of its table that may stand for the table or a part of it: a worksheet whose
    cells are of a namespace that is not read here must never pass for an empty one."""
    name, ours = _local(tag), tag.startswith(S)
    if name == "sheetData" or depth == 2 and (name not in _IN_WORKSHEET if ours else name in _IN_WORKSHEET or name in ("row", "c")):
        raise _unsupported("a part of a worksheet of another kind or place than expected")


def _next_row(reference: str | None, before: int) -> int:
    row = before + 1 if reference is None else int(reference) if _ROW_REF.fullmatch(reference) else 0
    if not before < row <= LAST_ROW:
        raise _corrupt("a row out of place")
    return row


def _next_column(reference: str | None, row: int, before: int) -> int:
    if reference is None:
        column = before + 1
    else:
        match = _CELL_REF.fullmatch(reference)
        column = _column_number(match[1]) if match and int(match[2]) == row else 0
    if not before < column <= LAST_COLUMN:
        raise _corrupt("a cell out of place")
    return column


# ---------------------------------------------------------------------- a whole workbook
def read_workbook(raw: bytes) -> Workbook:
    """Every stored cell value of the workbook, or `WorkbookError`."""
    package = _Package(raw)
    types = _content_types(package)
    if "xl/workbook.xml" not in package.members:
        raise _corrupt("no workbook part")
    kind = types["xl/workbook.xml"]
    if any("macro" in t or "vbaproject" in t for t in types.values()) or any(
            key.rpartition("/")[2] == "vbaproject.bin" for key in package.members):
        raise _unsupported("a workbook with macros")
    if kind != _CONTENT + "sheet.main+xml":
        raise _unsupported("another kind of workbook")
    tabs, links = _tabs(package), _relationships(package)
    shared = [target for kind_, target in links.values() if kind_ == f"{_REL}/sharedStrings"]
    if len(shared) > 1:
        raise _corrupt("two lists of shared strings")
    strings_part = _target(package, shared[0]) if shared else "xl/sharedstrings.xml"
    plan: list[tuple[Sheet, str]] = []
    used: set[str] = set()
    for index, (name, visibility, link) in enumerate(tabs):
        if link not in links:
            raise _corrupt("a sheet without its relationship")
        kind_, target = links[link]
        if kind_ in _NO_CELLS:
            plan.append((Sheet(index, name, visibility, _NO_CELLS[kind_]), ""))
            continue
        if kind_ != f"{_REL}/worksheet":
            raise _unsupported("a sheet of an unknown kind")
        part = _target(package, target)
        if part in used:
            raise _corrupt("two sheets of the same part")
        if types[part] != _CONTENT + "worksheet+xml":
            raise _corrupt("a worksheet whose content type is of something else")
        used.add(part)
        _limit(len(used), MAX_SHEETS, "worksheets")
        plan.append((Sheet(index, name, visibility), part))
    strings = _shared_strings(package, strings_part) if strings_part in package.members else []
    counts, blocks, sheets = _Counts(), _Blocks(), []
    for sheet, part in plan:
        if part:
            blocks.begin(sheet.index, header_text(sheet.index, sheet.name, sheet.visibility).encode("utf-8"))
            sheet = sheet._replace(rows=_read_sheet(package, part, strings, counts, blocks))
        sheets.append(sheet)
    return Workbook(tuple(sheets), tuple(blocks.done))


# ---------------------------------------------------------------------- blocks, read back
class Cell(NamedTuple):
    """A value and the bytes of its block that are all of its `[column, type, value]`."""
    row: int
    column: str
    kind: str
    value: str
    start: int
    end: int


class Block(NamedTuple):
    index: int
    name: str
    visibility: str
    header_end: int  # where the first line ends
    cells: tuple[Cell, ...]


def read_block(data: bytes, begins: int = 0) -> Block:
    """The sheet and the cells of a canonical block, each with its place in a text in which the block `begins` there. ValueError
    unless `data` is exactly the canonical text of what is read from it, so a place is never that of something else."""
    header, *lines = data.decode("utf-8").split("\n")
    mark, index, name, visibility = json.loads(header)
    if mark != "sheet" or type(index) is not int or not isinstance(name, str) or header_text(index, name, visibility) != header:
        raise ValueError("not a canonical block")
    at = header_end = len(header.encode("utf-8"))
    cells: list[Cell] = []
    for line in lines:
        row, *values = json.loads(line)
        prefix = f"[{row}"
        at += 1 + len(prefix)
        rebuilt = [prefix]
        for column, kind, value in values:
            text = cell_text(column, kind, value)
            size = len(text) if text.isascii() else len(text.encode("utf-8"))
            cells.append(Cell(row, column, kind, value or "", begins + at + 1, begins + at + 1 + size))
            at += 1 + size
            rebuilt.append(text)
        if type(row) is not int or ",".join(rebuilt) + "]" != line:
            raise ValueError("not a canonical block")
        at += 1
    if at != len(data):
        raise ValueError("not a canonical block")
    return Block(index, name, visibility, begins + header_end, tuple(cells))


_SHOWN_HEADER = re.compile(r'\["sheet",([0-9]{1,3}),("(?:[^"\\]|\\.)*"),"(visible|hidden|veryHidden)"\]')


def shown_header(text: str) -> tuple[int, str, str] | None:
    """`(index, name, visibility)` of the sheet line that `text` begins with, if all of that line is there."""
    if (match := _SHOWN_HEADER.match(text)) is None:
        return None
    try:
        return int(match[1]), json.loads(match[2]), match[3]
    except ValueError:
        return None
