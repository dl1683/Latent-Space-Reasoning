"""Deterministic, bounded PDF/DOCX/XLSX text extraction with derived-span custody.

A container file (PDF, DOCX, XLSX) is never pointed into by raw byte offsets. Instead a
*derived* pointer names the whole-file SHA-256, the SHA-256 of a pinned extractor
spec, a stable locator (`pdf:page=N`, `docx:para=N`, `xlsx:sheet=S;rows=A-B`), a UTF-8 byte span inside that
locator's extracted text, and the span's SHA-256. `verify_derived_span` re-derives
the span from the raw container bytes and checks every link of that chain.

Extraction is fail-closed: any encryption, corruption, unsupported encoding, unsafe
XML, or limit breach raises `ContainerExtractionError` and returns no partial output.
The limits below are output/structural limits; they are not guaranteed peak-memory
bounds for the MuPDF C parser. No OCR is performed and no page is rendered: pages without text are
counted in `uncovered_pages`, and near-textless pages that show an image or drawing are counted,
independently, in `ocr_candidates`. Neither is ever silently filled.
"""
from __future__ import annotations

import functools
import hashlib
import io
import json
import re
import threading
import zipfile
import zlib
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable, Mapping
from xml.etree import ElementTree as ET

from . import _xlsx

MAX_CONTAINER_BYTES = 64 * 1024 * 1024
# PDF output/structural limits.
MAX_PAGES = 1000
MAX_PAGE_BYTES = 512 * 1024
MAX_EXTRACTED_BYTES = 8 * 1024 * 1024
# A page with fewer stripped characters than this that shows an image or drawing is an OCR candidate.
OCR_MIN_TEXT_CHARS = 60
MAX_OCR_PAGE_INDICES = 64  # page numbers kept for diagnostics; the count itself is never capped
# DOCX archive/XML limits.
MAX_ZIP_ENTRIES = 1024
MAX_XML_BYTES = 16 * 1024 * 1024
MAX_XML_DEPTH = 64
READ_CHUNK_BYTES = 64 * 1024

DOCX_PART = "word/document.xml"
EXCLUDED_PART_CATEGORIES = ("headers", "footers", "comments", "footnotes", "endnotes", "media")
_EXCLUDED_PART_PATTERNS = (
    ("headers", re.compile(r"word/header[^/]*\.xml")),
    ("footers", re.compile(r"word/footer[^/]*\.xml")),
    ("comments", re.compile(r"word/comments[^/]*\.xml")),
    ("footnotes", re.compile(r"word/footnotes\.xml")),
    ("endnotes", re.compile(r"word/endnotes\.xml")),
    ("media", re.compile(r"word/media/.*[^/]")),  # any file (even 1 char), never the directory entry
)
_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_XML_DECL_ENCODING = re.compile(rb"\A<\?xml[^>]*?\bencoding\s*=\s*[\"']([^\"']*)[\"']")
_HEX64 = re.compile(r"[0-9a-f]{64}")
# Canonical locators: one non-negative decimal index, no sign, no leading zero, no whitespace.
_LOCATOR_RE = re.compile(r"(pdf):page=(0|[1-9][0-9]*)|(docx):para=(0|[1-9][0-9]*)", re.ASCII)
EXTRACTOR_POLICY_VERSION = 2
# Tracked changes of a Word file: what is no longer there, and what is new. A move is recorded as both, at its two places.
DOCX_REMOVED, DOCX_ADDED = ("del", "moveFrom"), ("ins", "moveTo")
# Characters that a run of a Word file stores as elements of their own.
DOCX_MARKS = {"tab": "\t", "ptab": "\t", "br": "\n", "cr": "\n", "noBreakHyphen": "-"}
_MC = "{http://schemas.openxmlformats.org/markup-compatibility/2006}"


# The formats that a `Choice` may require and be shown: those that Microsoft 365 Word declares in every file it saves, and DrawingML.
_MS, _OOXML = "http://schemas.microsoft.com/office/", "http://schemas.openxmlformats.org/"
WORD_UNDERSTANDS = frozenset(
    [_MS + "word/" + name for name in (
        "2006/wordml", "2010/wordml", "2010/wordprocessingCanvas", "2010/wordprocessingDrawing", "2010/wordprocessingGroup",
        "2010/wordprocessingInk", "2010/wordprocessingShape", "2012/wordml", "2015/wordml/symex", "2016/wordml/cid", "2018/wordml",
        "2018/wordml/cex", "2020/wordml/sdtdatahash", "2023/wordml/word16du", "2024/wordml/sdtformatlock")]
    + [_MS + "drawing/" + name for name in (
        "2010/main", "2014/chartex", "2015/9/8/chartex", "2015/10/21/chartex", "2016/5/9/chartex", "2016/5/10/chartex",
        "2016/5/11/chartex", "2016/5/12/chartex", "2016/5/13/chartex", "2016/5/14/chartex", "2016/ink", "2017/model3d")]
    + [_OOXML + name for name in (
        "drawingml/2006/main", "drawingml/2006/picture", "drawingml/2006/wordprocessingDrawing", "officeDocument/2006/math",
        "officeDocument/2006/relationships", "wordprocessingml/2006/main")]
    + [_MS + "2019/extlst", "urn:schemas-microsoft-com:office:office", "urn:schemas-microsoft-com:office:word", "urn:schemas-microsoft-com:vml"])


class ShownBranch:
    """Word may store one thing several times, as a `Choice` for each format and a `Fallback` for programs that know none of
    them. It shows the first `Choice` of which it understands all that is required, else the `Fallback`. Every reader of a Word
    file passes its namespaces, tags and texts here, and leaves out what comes while `hidden` is not 0. The `Fallback` of a
    `Choice` without text, such as a picture, is kept: its words are found nowhere else."""

    def __init__(self) -> None:
        self.hidden = 0
        self._spaces: list[tuple[str, str]] = []  # the namespaces in scope
        self._open: list[dict[str, bool]] = []  # each open AlternateContent
        self._branches: list[bool] = []  # each open branch: whether it is hidden

    def start_ns(self, prefix: str | None, uri: str) -> None:
        self._spaces.append((prefix or "", uri))

    def end_ns(self) -> None:
        self._spaces.pop()

    def start(self, tag: str, attrs: Mapping[str, str]) -> None:
        if tag == _MC + "AlternateContent":
            self._open.append({"chosen": False, "text": False})
        elif tag in (_MC + "Choice", _MC + "Fallback") and self._open:
            block = self._open[-1]
            if tag == _MC + "Fallback":
                hide = block["text"]
            else:
                required, spaces = attrs.get("Requires", "").split(), dict(self._spaces)
                hide = block["chosen"] or not required or any(spaces.get(prefix) not in WORD_UNDERSTANDS for prefix in required)
                block["chosen"] |= not hide
            self._branches.append(hide)
            self.hidden += hide

    def text(self, text: str) -> None:
        if self._open and not self.hidden and text.strip():
            for block in self._open:
                block["text"] = True

    def end(self, tag: str) -> None:
        if tag == _MC + "AlternateContent":
            self._open.pop()
        elif tag in (_MC + "Choice", _MC + "Fallback") and self._open:
            self.hidden -= self._branches.pop()


class ContainerExtractionError(ValueError):
    """Fail-closed extraction failure; `reason` is a stable machine-readable code."""

    def __init__(self, reason: str, detail: str = ""):
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason


class ExtractorUnavailableError(RuntimeError):
    """The pinned extractor backend (PyMuPDF) is not importable."""

    reason = "extractor_unavailable"


class SpanVerificationError(ValueError):
    """A derived span failed custody verification; `reason` names the failed step."""

    def __init__(self, reason: str, detail: str = ""):
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason


@dataclass(frozen=True, slots=True)
class DerivedSegment:
    locator: str
    utf8_bytes: bytes


@dataclass(frozen=True, slots=True)
class ContainerExtract:
    container: str  # "pdf" | "docx" | "xlsx"
    status: str  # "ok" | "empty_container"
    file_sha256: str
    extractor_spec_sha256: str
    segments: tuple[DerivedSegment, ...]
    total_pages: int | None = None
    extracted_pages: int | None = None
    uncovered_pages: int | None = None  # pages whose extracted text is empty
    ocr_candidates: int | None = None  # pages with little text and an image or drawing
    ocr_candidate_pages: tuple[int, ...] = ()  # the first `MAX_OCR_PAGE_INDICES` of them
    total_paragraphs: int | None = None
    extracted_paragraphs: int | None = None
    excluded_parts: tuple[tuple[str, int], ...] | None = None
    kind: str = "derived"
    sheets: tuple[_xlsx.Sheet, ...] = ()  # every tab of a workbook, also those without populated cells


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_json(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("ascii")


def spec_sha256(spec: Mapping[str, Any]) -> str:
    return _sha256(canonical_json(dict(spec)))


LARGE_BOOK_BYTES = 256 * 1024  # of the file; the text of such a workbook may be thirty times as much


class PdfWorker:
    """One dedicated thread for PyMuPDF, which must not be used from several threads, not even in turns; Word files are opened
    there too. A large workbook takes seconds, so workbooks have two threads of their own, and nothing else waits for them: one for
    the large ones and one for all others. Two large ones at once would not end sooner, as Python runs one thread at a time, and
    would need twice the memory."""

    def __init__(self) -> None:
        self._pool, self._ident = ThreadPoolExecutor(max_workers=1, thread_name_prefix="atlas-pdf"), 0
        self._books = tuple(ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"atlas-xlsx-{size}") for size in ("small", "large"))

    def submit(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Future:
        def job() -> Any:
            self._ident = threading.get_ident()
            return fn(*args, **kwargs)
        return self._pool.submit(job)

    def submit_book(self, fn: Callable[..., Any], raw: bytes, *args: Any, **kwargs: Any) -> tuple[Future, threading.Event]:
        """`fn(raw, ...)`, which reads the workbook `raw` and never a PDF. The event is set when a thread takes it up."""
        begun = threading.Event()

        def job() -> Any:
            begun.set()
            return fn(raw, *args, **kwargs)
        return self._books[len(raw) >= LARGE_BOOK_BYTES].submit(job), begun

    def run(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        if threading.get_ident() == self._ident:  # already there: queueing behind ourselves would never end
            return fn(*args, **kwargs)
        return self.submit(fn, *args, **kwargs).result()

    def close(self) -> None:
        """Finish what was submitted, then end the threads."""
        self._pool.shutdown(wait=True)
        for pool in self._books:
            pool.shutdown(wait=True)


pdf_worker: PdfWorker | None = None  # set by a process that extracts from several threads; else calls run in place


def _on_pdf_worker(fn: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(fn)
    def run(*args: Any, **kwargs: Any) -> Any:
        return fn(*args, **kwargs) if pdf_worker is None else pdf_worker.run(fn, *args, **kwargs)
    return run


def _load_fitz():
    try:
        import fitz  # PyMuPDF
    except ImportError as exc:
        raise ExtractorUnavailableError("PyMuPDF (fitz) is required for PDF extraction") from exc
    return fitz


def _pdf_flags(fitz) -> int:
    return int(fitz.TEXT_DEHYPHENATE | fitz.TEXT_PRESERVE_WHITESPACE)


def parse_locator(locator: Any) -> tuple[str, int]:
    """`(container, index)` of a canonical `pdf:page=N` / `docx:para=N` locator, else ValueError. The index of
    `xlsx:sheet=S;rows=A-B` is that of its sheet; `parse_xlsx_locator` gives the rows too."""
    if isinstance(locator, str) and locator.startswith("xlsx:"):
        return "xlsx", parse_xlsx_locator(locator)[0]
    m = _LOCATOR_RE.fullmatch(locator) if isinstance(locator, str) else None
    if m is None:
        raise ValueError(f"non-canonical derived locator {locator!r}")
    return ("pdf", int(m.group(2))) if m.group(1) else ("docx", int(m.group(4)))


parse_xlsx_locator = _xlsx.parse_locator  # (sheet index, first row, last row)


def locator_place(locator: str) -> tuple[str, int]:
    """A canonical locator as `(what it counts, one number)`. The numbers of one file have the order of its parts."""
    container, index = parse_locator(locator)
    if container == "xlsx":
        return "xlsx:sheet", _xlsx.pack_place(*parse_xlsx_locator(locator))
    return locator.partition("=")[0], index


def locator_at(kind: str, place: int) -> str:
    """The locator that `locator_place` made this of."""
    return _xlsx.make_locator(*_xlsx.unpack_place(place)) if kind == "xlsx:sheet" else f"{kind}={place}"


@_on_pdf_worker
def pdf_extractor_spec() -> dict[str, Any]:
    fitz = _load_fitz()
    return {
        "name": "pymupdf_text_v1",
        "policy_version": EXTRACTOR_POLICY_VERSION,
        "max_container_bytes": MAX_CONTAINER_BYTES,
        "max_pages": MAX_PAGES,
        "max_page_bytes": MAX_PAGE_BYTES,
        "max_extracted_bytes": MAX_EXTRACTED_BYTES,
        "fitz_version": list(fitz.version),
        "flags": _pdf_flags(fitz),
        "sort": True,
        "page_order": "0..N-1",
        "line_ending": "lf",
        "encoding": "utf-8",
    }


def docx_extractor_spec() -> dict[str, Any]:
    return {
        "name": "docx_xml_v1",
        "policy_version": EXTRACTOR_POLICY_VERSION,
        "max_container_bytes": MAX_CONTAINER_BYTES,
        "max_zip_entries": MAX_ZIP_ENTRIES,
        "max_xml_bytes": MAX_XML_BYTES,
        "max_xml_depth": MAX_XML_DEPTH,
        "max_extracted_bytes": MAX_EXTRACTED_BYTES,
        "part": DOCX_PART,
        "accepted_xml_encoding": "utf-8",
        "paragraph_numbering": "xml_order_all_w_p_including_tables",
        "marks": dict(DOCX_MARKS),
        "alternate_content": {"choice": "first_understood", "fallback": "without_choice_text", "understood": sorted(WORD_UNDERSTANDS)},
        "include_ins": True,
        "exclude_del": True,
        "exclude_move_from": True,
        "excluded_parts": list(EXCLUDED_PART_CATEGORIES),
        "encoding": "utf-8",
    }


def xlsx_extractor_spec() -> dict[str, Any]:
    x = _xlsx
    return {
        "name": "xlsx_xml_v1",
        "policy_version": EXTRACTOR_POLICY_VERSION,
        "max_container_bytes": MAX_CONTAINER_BYTES,
        "max_zip_entries": x.MAX_ZIP_ENTRIES,
        "max_zip_directory_bytes": x.MAX_DIRECTORY_BYTES,
        "max_declared_archive_bytes": x.MAX_DECLARED_BYTES,
        "max_xml_bytes": x.MAX_XML_BYTES,
        "max_sheet_xml_bytes": x.MAX_SHEET_BYTES,
        "max_shared_strings_xml_bytes": x.MAX_STRINGS_BYTES,
        "max_package_xml_bytes": x.MAX_PACKAGE_BYTES,
        "max_compression_ratio": x.MAX_RATIO,
        "read_chunk_bytes": x.READ_BYTES,
        "max_xml_depth": x.MAX_XML_DEPTH,
        "max_xml_elements": x.MAX_XML_ELEMENTS,
        "max_xml_names": x.MAX_XML_NAMES,
        "max_xml_tag_chars": x.MAX_TAG_CHARS,
        "max_worksheets": x.MAX_SHEETS,
        "max_tabs": x.MAX_TABS,
        "max_sheet_name_chars": x.MAX_NAME_CHARS,
        "max_rows": x.MAX_ROWS,
        "max_cells": x.MAX_CELLS,
        "max_shared_strings": x.MAX_STRINGS,
        "max_shared_strings_text_bytes": x.MAX_STRINGS_TEXT,
        "max_cell_bytes": x.MAX_CELL_BYTES,
        "max_row_bytes": x.MAX_ROW_BYTES,
        "max_extracted_bytes": x.MAX_DOCUMENT_BYTES,
        "max_segments": x.MAX_SEGMENTS,
        "last_row": x.LAST_ROW,
        "last_column": x.LAST_COLUMN,
        "joiner_bytes": x.JOINER_BYTES,
        "error_values": sorted(x.ERRORS),
        "cell_types": sorted(x.TYPES_OF_CELLS),
        "syntax": {"number": x._NUMBER.pattern, "date": x._DATE.pattern, "escape": x._ESCAPED.pattern},
        "limits": "inclusive_whole_workbook",
        "namespaces": "transitional_only",
        "missing_or_foreign_tables": "whole_workbook_refused",
        "accepted_xml_encoding": "utf-8",
        "relationships": "internal_only_no_traversal",
        "sheet_index": "workbook_order_of_all_tabs_from_0",
        "sheets_without_cells": "listed_not_read",
        "locator": "xlsx:sheet=S;rows=A-B",
        "serialization": "json_arrays_sheet_line_then_rows_lf",
        "cells": "stored_values_exact_lexical_no_formulas",
        "formula_results": "cached:<type>_or_uncalculated",
        "blank_cells": "omitted",
        "packing": {"max_rows": x.BLOCK_ROWS, "max_bytes": x.BLOCK_BYTES, "splits_rows": False, "crosses_sheets": False},
        "guard_revision": x.GUARD_REVISION,
        "encoding": "utf-8",
    }


def _require_bytes(raw: Any, reason: str) -> bytes:
    if isinstance(raw, (bytearray, memoryview)):
        raw = bytes(raw)
    if not isinstance(raw, bytes):
        raise TypeError("container bytes must be bytes-like")
    if len(raw) > MAX_CONTAINER_BYTES:
        raise ContainerExtractionError(reason, "container exceeds max_container_bytes")
    return raw


def _open_pdf(fitz, raw: bytes):
    """Open `raw` and reject encryption / repair; the caller closes the returned document."""
    try:
        doc = fitz.open(stream=raw, filetype="pdf")
    except Exception as exc:
        raise ContainerExtractionError("corrupt_pdf", type(exc).__name__) from exc
    try:
        if bool(doc.is_encrypted) or bool(doc.needs_pass) or bool((doc.metadata or {}).get("encryption")):
            raise ContainerExtractionError("encrypted_pdf")
        if doc.is_repaired:
            raise ContainerExtractionError("corrupt_pdf", "document required repair")
        if int(doc.page_count) > MAX_PAGES:
            raise ContainerExtractionError("resource_limit_pdf", "page count exceeds max_pages")
    except BaseException:
        doc.close()
        raise
    return doc


def _pdf_page_bytes(page, p: int, flags: int) -> bytes:
    """LF-normalized UTF-8 text of loaded page `p` (bounded by `MAX_PAGE_BYTES`)."""
    try:
        text = page.get_text("text", flags=flags, sort=True)
        data = text.replace("\r\n", "\n").replace("\r", "\n").encode("utf-8")
    except Exception as exc:
        raise ContainerExtractionError("corrupt_pdf", f"page {p}: {type(exc).__name__}") from exc
    if len(data) > MAX_PAGE_BYTES:
        raise ContainerExtractionError("resource_limit_pdf", f"page {p} exceeds max_page_bytes")
    return data


def _load_pdf_page(doc, p: int):
    try:
        return doc.load_page(p)
    except Exception as exc:
        raise ContainerExtractionError("corrupt_pdf", f"page {p}: {type(exc).__name__}") from exc


def _is_ocr_candidate(page, p: int, data: bytes) -> bool:
    """Little text plus an image or drawing: the page likely shows content its text layer lacks."""
    if len(data.decode("utf-8").strip()) >= OCR_MIN_TEXT_CHARS:
        return False
    try:
        return bool(page.get_image_info()) or bool(page.get_drawings())  # images shown, not merely referenced
    except Exception as exc:
        raise ContainerExtractionError("corrupt_pdf", f"page {p}: {type(exc).__name__}") from exc


@_on_pdf_worker
def extract_pdf(raw: bytes) -> ContainerExtract:
    """Extract per-page LF-normalized UTF-8 text; reject every encrypted/repaired/oversized PDF."""
    fitz = _load_fitz()
    raw = _require_bytes(raw, "resource_limit_pdf")
    spec_hash = spec_sha256(pdf_extractor_spec())
    flags = _pdf_flags(fitz)
    doc = _open_pdf(fitz, raw)
    try:
        total = int(doc.page_count)
        segments: list[DerivedSegment] = []
        ocr_pages: list[int] = []
        extracted_bytes = 0
        for p in range(total):
            page = _load_pdf_page(doc, p)
            data = _pdf_page_bytes(page, p, flags)
            extracted_bytes += len(data)
            if extracted_bytes > MAX_EXTRACTED_BYTES:
                raise ContainerExtractionError("resource_limit_pdf", "output exceeds max_extracted_bytes")
            if data.strip():
                segments.append(DerivedSegment(f"pdf:page={p}", data))
            if _is_ocr_candidate(page, p, data):
                ocr_pages.append(p)
        if doc.is_repaired:  # MuPDF may repair lazily while loading pages.
            raise ContainerExtractionError("corrupt_pdf", "document required repair")
    finally:
        doc.close()
    return ContainerExtract(
        container="pdf",
        status="ok" if segments else "empty_container",
        file_sha256=_sha256(raw),
        extractor_spec_sha256=spec_hash,
        segments=tuple(segments),
        total_pages=total,
        extracted_pages=len(segments),
        uncovered_pages=total - len(segments),
        ocr_candidates=len(ocr_pages),
        ocr_candidate_pages=tuple(ocr_pages[:MAX_OCR_PAGE_INDICES]),
    )


def _read_docx_part(raw: bytes) -> tuple[bytes, tuple[tuple[str, int], ...]]:
    try:
        zf = zipfile.ZipFile(io.BytesIO(raw))
    except Exception as exc:  # any archive-parser failure on hostile input fails closed
        raise ContainerExtractionError("corrupt_docx", type(exc).__name__) from exc
    with zf:
        infos = zf.infolist()
        if len(infos) > MAX_ZIP_ENTRIES:
            raise ContainerExtractionError("resource_limit_docx", "archive exceeds max_zip_entries")
        counts = dict.fromkeys(EXCLUDED_PART_CATEGORIES, 0)
        parts = []
        for info in infos:
            if info.flag_bits & 0x1:
                raise ContainerExtractionError("encrypted_docx")
            if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
                raise ContainerExtractionError("unsupported_docx", "compression method")
            name = info.filename.lower()
            if name == DOCX_PART:  # case-folded so `Word/Document.xml` counts as a duplicate
                parts.append(info)
            for category, pattern in _EXCLUDED_PART_PATTERNS:
                if pattern.fullmatch(name):
                    counts[category] += 1
        if len(parts) != 1 or parts[0].filename != DOCX_PART:
            raise ContainerExtractionError("corrupt_docx", f"need exactly one exact {DOCX_PART} entry")
        info = parts[0]
        if info.file_size > MAX_XML_BYTES:
            raise ContainerExtractionError("resource_limit_docx", "declared XML size exceeds max_xml_bytes")
        buf = bytearray()
        try:
            with zf.open(info) as fh:
                while len(buf) <= MAX_XML_BYTES:
                    chunk = fh.read(min(READ_CHUNK_BYTES, MAX_XML_BYTES + 1 - len(buf)))
                    if not chunk:
                        break
                    buf += chunk
        except Exception as exc:  # zipfile raises BadZipFile (CRC), EOFError, zlib.error, struct.error, ...
            raise ContainerExtractionError("corrupt_docx", type(exc).__name__) from exc
    xml_bytes = bytes(buf)
    if len(xml_bytes) > MAX_XML_BYTES:
        raise ContainerExtractionError("resource_limit_docx", "streamed XML exceeds max_xml_bytes")
    if len(xml_bytes) != info.file_size:
        raise ContainerExtractionError("corrupt_docx", "XML size does not match ZIP header")
    if zlib.crc32(xml_bytes) & 0xFFFFFFFF != info.CRC:
        raise ContainerExtractionError("corrupt_docx", "XML CRC32 does not match ZIP header")
    return xml_bytes, tuple(counts.items())


def _decode_docx_xml(xml_bytes: bytes) -> str:
    """Return the BOM-free XML text after strict UTF-8, NUL, and DTD/entity checks.

    The returned `str` is the ONLY thing fed to the XML parser: a `str` feed pins expat to
    UTF-8, so its own encoding autodetection can never diverge from this validation. NUL is
    rejected outright because BOM-less ASCII UTF-16LE/BE (and UTF-32) is byte-valid UTF-8.
    """
    if xml_bytes.startswith(b"\xef\xbb\xbf"):
        xml_bytes = xml_bytes[3:]
    if xml_bytes.startswith(b"\xef\xbb\xbf"):  # a second BOM would hide the declaration from the check below
        raise ContainerExtractionError("unsupported_encoding_docx", "XML has more than one BOM")
    if b"\x00" in xml_bytes:
        raise ContainerExtractionError("unsupported_encoding_docx", "XML contains NUL bytes (UTF-16/32?)")
    try:
        text = xml_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ContainerExtractionError("unsupported_encoding_docx", "XML is not valid UTF-8") from exc
    declared = _XML_DECL_ENCODING.match(xml_bytes)
    if declared is not None and declared.group(1).lower() != b"utf-8":
        raise ContainerExtractionError("unsupported_encoding_docx", "XML declares a non-UTF-8 encoding")
    lowered = text.lower()
    if "<!doctype" in lowered or "<!entity" in lowered:
        raise ContainerExtractionError("unsafe_xml_docx", "DOCTYPE/ENTITY declarations are not allowed")
    return text


def extract_docx(raw: bytes) -> ContainerExtract:
    """Extract `word/document.xml` paragraphs in start-tag document order (tables included)."""
    raw = _require_bytes(raw, "resource_limit_docx")
    xml_bytes, excluded = _read_docx_part(raw)
    xml_text = _decode_docx_xml(xml_bytes)
    parser = ET.XMLPullParser(events=("start", "end", "start-ns", "end-ns"))
    tags: list[str] = []  # open-element path; len(tags) is the current depth
    removed = {_W + name for name in DOCX_REMOVED}
    marks = {_W + name: text for name, text in DOCX_MARKS.items()}
    branch = ShownBranch()
    del_depth = 0
    next_ordinal = 0
    extracted_bytes = 0
    stack: list[tuple[int, list[str]]] = []  # open paragraphs: (ordinal, text parts)
    emitted: list[tuple[int, bytes]] = []

    def append(piece: str) -> None:
        nonlocal extracted_bytes
        # Only run content counts: a <w:tab/> tab-stop in <w:pPr><w:tabs> is layout, not text.
        if not stack or not tags or tags[-1] != _W + "r" or del_depth > 0 or branch.hidden or not piece:
            return
        extracted_bytes += len(piece.encode("utf-8"))
        if extracted_bytes > MAX_EXTRACTED_BYTES:
            raise ContainerExtractionError("resource_limit_docx", "output exceeds max_extracted_bytes")
        stack[-1][1].append(piece)

    def drain() -> None:
        nonlocal del_depth, next_ordinal
        for event, elem in parser.read_events():
            if event == "start-ns":
                branch.start_ns(*elem)
                continue
            if event == "end-ns":
                branch.end_ns()
                continue
            tag = elem.tag
            if event == "start":
                tags.append(tag)
                branch.start(tag, elem.attrib)
                if len(tags) > MAX_XML_DEPTH:
                    raise ContainerExtractionError("resource_limit_docx", "XML depth exceeds max_xml_depth")
                if tag == _W + "p":
                    stack.append((next_ordinal, []))
                    next_ordinal += 1
                elif tag in removed:
                    del_depth += 1
                continue
            tags.pop()
            branch.end(tag)
            if tag in (_W + "t", _W + "delText"):
                branch.text(elem.text or "")
            if tag == _W + "t":
                append(elem.text or "")
            elif tag in marks:
                append(marks[tag])
            elif tag in removed:
                del_depth -= 1
            elif tag == _W + "p":
                ordinal, parts = stack.pop()
                text = "".join(parts)
                if text.strip():
                    emitted.append((ordinal, text.encode("utf-8")))
            elem.clear()

    try:
        for start in range(0, len(xml_text), READ_CHUNK_BYTES):
            parser.feed(xml_text[start:start + READ_CHUNK_BYTES])
            drain()
        parser.close()
        drain()
    except ET.ParseError as exc:
        raise ContainerExtractionError("corrupt_docx", "malformed XML") from exc
    emitted.sort()
    segments = tuple(DerivedSegment(f"docx:para={o}", data) for o, data in emitted)
    return ContainerExtract(
        container="docx",
        status="ok" if segments else "empty_container",
        file_sha256=_sha256(raw),
        extractor_spec_sha256=spec_sha256(docx_extractor_spec()),
        segments=segments,
        total_paragraphs=next_ordinal,
        extracted_paragraphs=len(segments),
        excluded_parts=excluded,
    )


def extract_xlsx(raw: bytes) -> ContainerExtract:
    """Extract the stored cell values of a workbook as blocks of whole rows (`_xlsx`)."""
    raw = _require_bytes(raw, "resource_limit_xlsx")
    try:
        book = _xlsx.read_workbook(raw)
    except _xlsx.WorkbookError as exc:
        raise ContainerExtractionError(exc.reason, exc.detail) from exc
    kinds = [sheet.kind for sheet in book.sheets]
    return ContainerExtract(
        container="xlsx",
        status="ok" if book.blocks else "empty_container",
        file_sha256=_sha256(raw),
        extractor_spec_sha256=spec_sha256(xlsx_extractor_spec()),
        segments=tuple(DerivedSegment(locator, data) for locator, data in book.blocks),
        excluded_parts=tuple((f"{kind}s", kinds.count(kind)) for kind in ("chartsheet", "dialogsheet")),
        sheets=book.sheets,
    )


_READERS = {kind: (f"{kind}_extractor_spec", f"extract_{kind}") for kind in ("pdf", "docx", "xlsx")}


def container_reader(container: Any, names: Mapping[str, Any] | None = None,
                     ) -> tuple[Callable[[], dict[str, Any]], Callable[[bytes], ContainerExtract]]:
    """`(spec, extractor)` of one kind of container: the only place where one is chosen. A kind that is not known has none: it
    is never read as another one. A module that has functions of these names itself passes its `names`, and those are used."""
    if not isinstance(container, str) or container not in _READERS:
        raise ValueError(f"unknown container kind {container!r}")
    spec, extract = ((names or {}).get(name) or globals()[name] for name in _READERS[container])
    return spec, extract


def active_spec_sha256(container: Any, names: Mapping[str, Any] | None = None) -> str:
    """Digest of the spec under which a container of this kind is read now."""
    return spec_sha256(container_reader(container, names)[0]())


# Salon R5 section 5 canonical pointer identities (exact key sets).
_POINTER_FIELDS = {
    "raw": ("kind", "source_id", "file_sha256", "epoch_id", "data_version", "byte_start", "byte_end",
            "span_sha256"),
    "derived": ("kind", "source_id", "epoch_id", "data_version", "file_sha256", "extractor_spec_sha256",
                "locator", "utf8_start", "utf8_end", "derived_span_sha256"),
}
_HASH_FIELDS = frozenset({"file_sha256", "span_sha256", "extractor_spec_sha256", "derived_span_sha256"})
_INT_FIELDS = frozenset({"epoch_id", "data_version", "byte_start", "byte_end", "utf8_start", "utf8_end"})


def canonical_pointer_identity(pointer: Mapping[str, Any]) -> bytes:
    """Strict sorted-key compact JSON identity of a raw or derived pointer (exact key set)."""
    if not isinstance(pointer, Mapping):
        raise ValueError("pointer must be a mapping")
    kind = pointer.get("kind")
    if kind not in _POINTER_FIELDS:
        raise ValueError("pointer kind must be 'raw' or 'derived'")
    fields = _POINTER_FIELDS[kind]
    if set(pointer.keys()) != set(fields):
        raise ValueError(f"{kind} pointer must have exactly the fields {sorted(fields)}")
    for key in fields:
        value = pointer[key]
        if key in _INT_FIELDS:
            if type(value) is not int or value < 0:
                raise ValueError(f"{key} must be a non-negative int")
        elif key in _HASH_FIELDS:
            if not isinstance(value, str) or not _HEX64.fullmatch(value):
                raise ValueError(f"{key} must be a 64-char lowercase hex digest")
        elif not isinstance(value, str) or not value:
            raise ValueError(f"{key} must be a non-empty string")
    start, end = (("byte_start", "byte_end") if kind == "raw" else ("utf8_start", "utf8_end"))
    if pointer[end] <= pointer[start]:
        raise ValueError(f"{start} must be < {end}")
    return canonical_json({key: pointer[key] for key in fields})


def _check_span(seg: bytes, utf8_start: Any, utf8_end: Any, derived_span_sha256: Any) -> bytes:
    """Steps (5)-(6) of span custody: strict int offsets on UTF-8 boundaries, then the span hash."""
    if type(utf8_start) is not int or type(utf8_end) is not int:
        raise SpanVerificationError("offset_type")
    if not 0 <= utf8_start < utf8_end <= len(seg):
        raise SpanVerificationError("offset_range")
    if (seg[utf8_start] & 0xC0) == 0x80 or (utf8_end < len(seg) and (seg[utf8_end] & 0xC0) == 0x80):
        raise SpanVerificationError("utf8_boundary")
    span = seg[utf8_start:utf8_end]
    if not isinstance(derived_span_sha256, str) or _sha256(span) != derived_span_sha256:
        raise SpanVerificationError("derived_span_sha256_mismatch")
    return span


def _check_identity(raw: Any, file_sha256: Any, locator: Any) -> tuple[bytes, str, int]:
    """Steps (1)-(2a): bytes-like input, whole-file identity, canonical locator."""
    raw = bytes(raw) if isinstance(raw, (bytearray, memoryview)) else raw
    if not isinstance(raw, bytes):
        raise TypeError("raw_container_bytes must be bytes-like")
    if not isinstance(file_sha256, str) or _sha256(raw) != file_sha256:
        raise SpanVerificationError("file_sha256_mismatch")
    try:
        container, index = parse_locator(locator)
    except ValueError:
        raise SpanVerificationError("unknown_locator") from None
    return raw, container, index


def verify_derived_span(
    raw_container_bytes: bytes,
    *,
    file_sha256: str,
    extractor_spec_sha256: str,
    locator: str,
    utf8_start: int,
    utf8_end: int,
    derived_span_sha256: str,
) -> bytes:
    """Re-derive and return the exact span bytes, or raise `SpanVerificationError`.

    Always a FULL re-extraction (cumulative output limits, every sibling page / paragraph / row, lazy
    repair anywhere in the document): safe for arbitrary untrusted pointers."""
    # (1) whole-file identity; (2) the canonical locator selects the extractor and the pointer must
    # name its exact active spec. Only `pdf:` locators need PyMuPDF.
    raw, container, _index = _check_identity(raw_container_bytes, file_sha256, locator)
    expected_spec, extractor = container_reader(container)
    if not isinstance(extractor_spec_sha256, str) or extractor_spec_sha256 != spec_sha256(expected_spec()):
        raise SpanVerificationError("extractor_spec_mismatch")
    # (3) deterministic re-extraction from the same bytes.
    try:
        extracted = extractor(raw)
    except ContainerExtractionError as exc:
        raise SpanVerificationError("extraction_failed", exc.reason) from exc
    if extracted.file_sha256 != file_sha256 or extracted.extractor_spec_sha256 != extractor_spec_sha256:
        raise SpanVerificationError("extraction_failed", "re-extraction identity drifted")
    # (4) exactly one matching locator.
    matches = [s for s in extracted.segments if s.locator == locator]
    if not matches:
        raise SpanVerificationError("locator_missing")
    if len(matches) > 1:
        raise SpanVerificationError("locator_duplicate")
    # (5)-(6) strict offsets on UTF-8 boundaries and the exact span hash.
    return _check_span(matches[0].utf8_bytes, utf8_start, utf8_end, derived_span_sha256)
