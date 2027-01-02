"""Workbooks as evidence: what is read of a file, what refuses the whole of it, and what of it is never told."""
import datetime
import hashlib
import io
import json
import os
import random
import struct
import subprocess
import sys
import threading
import time
import warnings
import zipfile
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from html import escape
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest

from atlas import _open_guard, _xlsx, chunk, extract, snapshot, working_state

ROOT = Path(__file__).resolve().parents[2]

MAIN = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
DOC_REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PKG_REL = "http://schemas.openxmlformats.org/package/2006/relationships"
TYPES = "http://schemas.openxmlformats.org/package/2006/content-types"
SML = "application/vnd.openxmlformats-officedocument.spreadsheetml."
HEAD = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'


def zipped(parts, method=zipfile.ZIP_DEFLATED):
    held = io.BytesIO()
    with zipfile.ZipFile(held, "w", method) as z:
        for name, data in (parts.items() if isinstance(parts, dict) else parts):
            z.writestr(zipfile.ZipInfo(name), data, compress_type=method)  # a fixed time: equal parts are equal files
    return held.getvalue()


def t(value):
    return f'<t xml:space="preserve">{escape(value)}</t>'


def cell(at, value, kind=None, formula=None):
    """One `<c>`: text inline unless `kind` says otherwise, a number for an int, float or exact number string of kind "n"."""
    ref = f' r="{at}"' if at else ""
    f = f"<f>{escape(formula)}</f>" if formula is not None else ""
    if kind is None:
        kind = "inlineStr" if isinstance(value, str) else "n"
    if kind == "inlineStr":
        return f'<c{ref} t="inlineStr">{f}<is>{t(value)}</is></c>'
    v = "" if value is None else f"<v>{escape(str(value))}</v>"
    return f'<c{ref}{"" if kind == "n" else f""" t="{kind}" """}>{f}{v}</c>'


def letters(n):
    return _xlsx._column_letters(n)


def rows(table, first=1):
    """`<row>` elements of a list of rows, each a list of values (None: no cell) or ready `<c>` strings."""
    out = []
    for r, values in enumerate(table, first):
        cells = "".join(v if isinstance(v, str) and v.startswith("<c") else cell(f"{letters(c)}{r}", v)
                        for c, v in enumerate(values, 1) if v is not None)
        out.append(f'<row r="{r}">{cells}</row>')
    return "".join(out)


def sheet_xml(data, before="", after=""):
    return f'{HEAD}<worksheet xmlns="{MAIN}" xmlns:r="{DOC_REL}">{before}<sheetData>{data}</sheetData>{after}</worksheet>'


def parts_of(sheets, strings=None, states=None):
    """The parts of a workbook by name. `sheets` maps a name to the rows of its table, or to the text of its `<sheetData>`."""
    names = list(sheets)
    tabs = "".join(f'<sheet name="{escape(name)}" sheetId="{n}"{state} r:id="rId{n}"/>' for n, name in enumerate(names, 1)
                   for state in [f' state="{states[name]}"' if states and name in states else ""])
    links = "".join(f'<Relationship Id="rId{n}" Type="{DOC_REL}/worksheet" Target="worksheets/sheet{n}.xml"/>' for n in range(1, len(names) + 1))
    parts = {
        "[Content_Types].xml": f'{HEAD}<Types xmlns="{TYPES}"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.'
        f'relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/xl/workbook.xml" '
        f'ContentType="{SML}sheet.main+xml"/>' + "".join(f'<Override PartName="/xl/worksheets/sheet{n}.xml" ContentType="{SML}worksheet+xml"/>'
                                                         for n in range(1, len(names) + 1)) + "</Types>",
        "xl/workbook.xml": f'{HEAD}<workbook xmlns="{MAIN}" xmlns:r="{DOC_REL}"><sheets>{tabs}</sheets></workbook>',
        "xl/_rels/workbook.xml.rels": f'{HEAD}<Relationships xmlns="{PKG_REL}">{links}' + (
            f'<Relationship Id="rIdS" Type="{DOC_REL}/sharedStrings" Target="sharedStrings.xml"/>' if strings is not None else "") + "</Relationships>",
        **{f"xl/worksheets/sheet{n}.xml": sheet_xml(data if isinstance(data, str) else rows(data)) for n, data in enumerate(sheets.values(), 1)}}
    if strings is not None:
        parts["xl/sharedStrings.xml"] = f'{HEAD}<sst xmlns="{MAIN}">' + "".join(
            s if s.startswith("<si>") else f"<si>{t(s)}</si>" for s in strings) + "</sst>"
    return parts


def book(sheets, strings=None, states=None, **changed):
    """A workbook; `changed` replaces parts by a short name, or leaves one out (None)."""
    names = {"types": "[Content_Types].xml", "workbook": "xl/workbook.xml", "links": "xl/_rels/workbook.xml.rels",
             "sheet1": "xl/worksheets/sheet1.xml", "strings_xml": "xl/sharedStrings.xml"}
    parts = parts_of(sheets, strings, states) | {names[k]: v for k, v in changed.items()}
    return zipped({k: v for k, v in parts.items() if v is not None})


def read(raw):
    return extract.extract_xlsx(raw)


def refused(raw):
    """Why the whole workbook is refused; None if it is not."""
    try:
        read(raw)
    except extract.ContainerExtractionError as exc:
        return exc.reason
    return None


def lines(raw):
    """All canonical lines after the sheet line of each block, as lists."""
    return [json.loads(line) for part in read(raw).segments for line in part.utf8_bytes.decode().split("\n")[1:]]


def values(raw):
    return [value for _, *cells in lines(raw) for value in cells]


sha = lambda data: hashlib.sha256(data).hexdigest()
joined = lambda found: chunk.derived_logical_document(found.segments)[0]


# ---------------------------------------------------------------------- what is read
STRINGS = ["Amendment", "<si><r><t>Pier </t></r><r><rPr><b/></rPr><t xml:space=\"preserve\">seven </t></r><rPh sb=\"0\" eb=\"1\"><t>kana</t></rPh></si>",
           "a_x000D_b _x005F_x000D_ _xD83D__xDE80_ _xD83D_", "  two  spaces\nand a line "]


@pytest.mark.parametrize("xml, expected", [
    (cell("A1", 0, "s"), ["text", "Amendment"]),
    (cell("A1", 1, "s"), ["text", "Pier seven "]),
    (cell("A1", 2, "s"), ["text", "a\rb _x000D_ \U0001f680 _xD83D_"]),
    (cell("A1", 3, "s"), ["text", "  two  spaces\nand a line "]),
    (cell("A1", "Größe 請求 \U0001f680"), ["text", "Größe 請求 \U0001f680"]),
    ('<c r="A1" t="inlineStr"><is><r><t>one</t></r><r><t> two</t></r><phoneticPr fontId="1"/></is></c>', ["text", "one two"]),
    (cell("A1", "=SUM(A2:A9)"), ["text", "=SUM(A2:A9)"]),
    (cell("A1", '","number","9"],["B'), ["text", '","number","9"],["B']),
    (cell("A1", "12500.00", "n"), ["number", "12500.00"]),
    (cell("A1", "-1.50E-07", "n"), ["number", "-1.50E-07"]),
    (cell("A1", "45292", "n"), ["number", "45292"]),
    (cell("A1", "0.10000000000000001", "n"), ["number", "0.10000000000000001"]),
    ('<c r="A1"><v> 7 </v></c>', ["number", "7"]),
    (cell("A1", 1, "b"), ["boolean", "TRUE"]),
    (cell("A1", 0, "b"), ["boolean", "FALSE"]),
    (cell("A1", "#DIV/0!", "e"), ["error", "#DIV/0!"]),
    (cell("A1", "#N/A", "e"), ["error", "#N/A"]),
    (cell("A1", "2024-02-29", "d"), ["date", "2024-02-29"]),
    (cell("A1", "2024-02-29T23:59:59.5Z", "d"), ["date", "2024-02-29T23:59:59.5Z"]),
    (cell("A1", "13000", "n", "SUM(B1:B9)"), ["cached:number", "13000"]),
    (cell("A1", "due", "str", "HIDDEN_NAME&amp;1"), ["cached:text", "due"]),
    (cell("A1", "", "str", "HIDDEN_NAME"), ["cached:text", ""]),
    (cell("A1", 1, "b", "HIDDEN_NAME"), ["cached:boolean", "TRUE"]),
    (cell("A1", "#REF!", "e", "[1]Other!HIDDEN_NAME"), ["cached:error", "#REF!"]),
    (cell("A1", None, "n", "HIDDEN_NAME"), ["uncalculated", None]),
])
def test_every_kind_of_cell_has_one_canonical_form(xml, expected):
    raw = book({"S": f'<row r="1">{xml}</row>'}, STRINGS)
    assert values(raw) == [["A", *expected]] and b"HIDDEN_NAME" not in joined(read(raw)) and b"SUM(B" not in joined(read(raw))


def test_blank_cells_are_left_out_and_the_text_is_exact():
    raw = book({"Größe": f'<row r="1"><c r="A1" s="4"/>{cell("B1", None)}{cell("C1", "")}</row><row r="2"/>'
                f'<row r="12">{cell("A12", "Amendment")}{cell("C12", "12500.00", "n")}</row>'
                f'<row r="1048576" hidden="1">{cell("XFD1048576", "last")}</row>'})
    found = read(raw)
    assert [(p.locator, p.utf8_bytes.decode()) for p in found.segments] == [("xlsx:sheet=0;rows=12-1048576", "\n".join((
        '["sheet",0,"Größe","visible"]', '[12,["A","text","Amendment"],["C","number","12500.00"]]',
        '[1048576,["XFD","text","last"]]')))]
    assert found.sheets[0].rows == (12, 1048576) and found.status == "ok"


def test_references_may_be_left_out():
    raw = book({"S": f'<row>{cell(None, "a")}{cell(None, "b")}</row><row r="5">{cell("C5", "c")}{cell(None, "d")}</row><row>{cell(None, "e")}</row>'})
    assert lines(raw) == [[1, ["A", "text", "a"], ["B", "text", "b"]], [5, ["C", "text", "c"], ["D", "text", "d"]], [6, ["A", "text", "e"]]]


@pytest.mark.parametrize("data", [
    f'<row r="2">{cell("A2", 1)}</row><row r="2"/>', '<row r="3"/><row r="2"/>', '<row r="0"/>', '<row r="01"/>', '<row r="1048577"/>', '<row r="x"/>',
    f'<row r="1">{cell("B1", 1)}{cell("B1", 1)}</row>', f'<row r="1">{cell("B1", 1)}{cell("A1", 1)}</row>', f'<row r="1">{cell("A2", 1)}</row>',
    f'<row r="1">{cell("XFE1", 1)}</row>', f'<row r="1">{cell("a1", 1)}</row>', f'<row r="1048576"/><row>{cell(None, 1)}</row>',
    f'<row r="1">{cell("XFD1", 1)}{cell(None, 1)}</row>', f'<row r="1">{cell("$A$1", 1)}</row>',
])
def test_a_cell_out_of_place_refuses_the_workbook(data):
    assert refused(book({"Good": [["kept?"]], "S": data})) == "corrupt_xlsx"


@pytest.mark.parametrize("xml, reason", [
    (cell("A1", 4, "s"), "corrupt_xlsx"), (cell("A1", -1, "s"), "corrupt_xlsx"), (cell("A1", "1,5", "n"), "corrupt_xlsx"), (cell("A1", "NaN", "n"), "corrupt_xlsx"),
    (cell("A1", "0x10", "n"), "corrupt_xlsx"), (cell("A1", "٣", "n"), "corrupt_xlsx"), (cell("A1", 2, "b"), "corrupt_xlsx"), (cell("A1", "oops", "e"), "corrupt_xlsx"),
    (cell("A1", "2023-02-29", "d"), "corrupt_xlsx"), (cell("A1", "2023-01-01T25:00", "d"), "corrupt_xlsx"), (cell("A1", 1, "zz"), "unsupported_xlsx"),
    ('<c r="A1"><v>1</v><v>2</v></c>', "corrupt_xlsx"), ('<c r="A1" t="inlineStr"><v>1</v></c>', "corrupt_xlsx"), (f'<c r="A1"><is>{t("a")}</is></c>', "corrupt_xlsx"),
    ('<c r="A1"><v><b>1</b></v></c>', "corrupt_xlsx"), ('<c r="A1"><w>1</w></c>', "unsupported_xlsx"),
    ('<c r="A1" t="inlineStr"><is><t>a</t><zz>lost</zz></is></c>', "unsupported_xlsx"),
    (cell("A1", "#NOTANERROR!", "e"), "corrupt_xlsx"), (cell("A1", "#n/a", "e"), "corrupt_xlsx"), (cell("A1", "#REF", "e", "B1"), "corrupt_xlsx"),
    (f'<c r="A1" t="inlineStr"><f>B1</f><v>one</v><is>{t("another")}</is></c>', "corrupt_xlsx"),
])
def test_a_value_that_cannot_be_read_refuses_the_workbook(xml, reason):
    assert refused(book({"Good": [["kept?"]], "S": f'<row r="1">{xml}</row>'}, STRINGS)) == reason


def test_only_a_stored_value_is_the_result_of_a_formula():
    """A text that stands inline beside a formula is no result, and is not told as one."""
    beside = lambda v: f'<row><c t="inlineStr"><f>B1&amp;"x"</f>{v}<is>{t("draft")}</is></c></row>'
    for v in ("", "<v/>", "<v></v>"):
        raw = book({"S": beside(v)})
        assert values(raw) == [["A", "uncalculated", None]] and b"draft" not in joined(read(raw)) and b"B1" not in joined(read(raw))
    assert values(book({"S": beside("<v>draft</v>")})) == [["A", "cached:text", "draft"]]
    assert values(book({"S": f'<row>{cell(None, "plain")}</row>'})) == [["A", "text", "plain"]]


def test_the_errors_of_excel_and_no_others():
    known = ["#NULL!", "#DIV/0!", "#VALUE!", "#REF!", "#NAME?", "#NUM!", "#N/A", "#GETTING_DATA", "#SPILL!", "#CALC!", "#FIELD!", "#CONNECT!", "#BLOCKED!", "#UNKNOWN!"]
    assert _xlsx.ERRORS == set(known)
    raw = book({"S": "<row>" + "".join(cell(None, e, "e") + cell(None, e, "e", "A1") for e in known) + "</row>"})
    assert [v[1:] for v in values(raw)] == [[kind, e] for e in known for kind in ("error", "cached:error")]


OTHER = "http://example.com/other"
SECOND = "xl/worksheets/sheet2.xml"
STRICT = "http://purl.oclc.org/ooxml/spreadsheetml/main"
MC = "http://schemas.openxmlformats.org/markup-compatibility/2006"


@pytest.mark.parametrize("part, xml, reason", [
    *((SECOND, sheet_xml(rows([["lost"]])).replace("<sheetData>", f'<sheetData xmlns="{space}">'), "unsupported_xlsx") for space in (OTHER, STRICT, "")),
    (SECOND, sheet_xml("", after=f'<o:sheetData xmlns:o="{OTHER}">{rows([["lost"]])}</o:sheetData>'), "unsupported_xlsx"),
    (SECOND, sheet_xml("", after=f'<mc:AlternateContent xmlns:mc="{MC}"><mc:Choice Requires="x"><sheetData>{rows([["lost"]])}</sheetData></mc:Choice></mc:AlternateContent>'), "unsupported_xlsx"),
    (SECOND, sheet_xml("", after=rows([["lost"]])), "unsupported_xlsx"), (SECOND, sheet_xml("", after="<cellData>lost</cellData>"), "unsupported_xlsx"),
    (SECOND, sheet_xml("", before=f'<dimension xmlns="{STRICT}" ref="A1"/>'), "unsupported_xlsx"),
    (SECOND, f'{HEAD}<worksheet xmlns="{MAIN}"/>', "corrupt_xlsx"), (SECOND, f'{HEAD}<worksheet xmlns="{MAIN}"><dimension ref="A1"/></worksheet>', "corrupt_xlsx"),
    ("xl/workbook.xml", f'{HEAD}<workbook xmlns="{MAIN}"/>', "corrupt_xlsx"), ("xl/workbook.xml", f'{HEAD}<workbook xmlns="{MAIN}"><sheets/></workbook>', "corrupt_xlsx"),
    ("xl/workbook.xml", f'{HEAD}<workbook xmlns="{MAIN}"><o:sheets xmlns:o="{OTHER}"><o:sheet name="Kept"/></o:sheets></workbook>', "unsupported_xlsx"),
    ("xl/sharedStrings.xml", f'{HEAD}<sst xmlns="{MAIN}"><o:si xmlns:o="{OTHER}"/><si><t>a</t></si></sst>', "unsupported_xlsx"),
])
def test_a_table_that_is_not_read_never_passes_for_an_empty_one(part, xml, reason):
    """Neither a sheet nor the list of them is left out without a word: all of the workbook is refused, and none of it staged."""
    raw = zipped(parts_of({"Kept": [["kept?"]], "Lost": [["lost"]]}, ["a"]) | {part: xml})
    assert refused(raw) == reason
    units, lines_, info = staged(raw)
    assert not units and not lines_ and info["container_status"] == f"excluded:{reason}" and info["sheet_count"] is None


def staged(raw, sid="b.xlsx"):
    return snapshot._stage_source(sid, raw, tokenizer_version=3, include_containers=True, min_bytes=200, max_bytes=1200, overlap_bytes=0, previously_indexed=False)


def test_what_other_programs_add_beside_a_table_is_no_reason_to_refuse_it():
    more = (f'<extLst><ext uri="x"><x14:conditionalFormattings xmlns:x14="{OTHER}"><x14:f>A1</x14:f></x14:conditionalFormattings></ext></extLst>'
            f'<mc:AlternateContent xmlns:mc="{MC}"><mc:Choice Requires="x14"><controls/></mc:Choice></mc:AlternateContent><o:note xmlns:o="{OTHER}"/>')
    raw = zipped(parts_of({"S": []}) | {SHEET1: sheet_xml(rows([["kept"]]), "<sheetPr/><cols/>", "<pageMargins/>" + more)})
    assert values(raw) == [["A", "text", "kept"]] and staged(raw)[2] | {"extractor_spec_sha256": ""} == {
        "kind": "derived", "container": "xlsx", "extractor_spec_sha256": "", "container_status": "ok", "uncovered_pages": None, "ocr_candidates": 0, "sheet_count": 1}


def test_the_order_of_sheets_is_that_of_the_workbook():
    parts = parts_of({"Zeta": [["z"]], "Alpha": [["a"]], "Empty": [], "Secretariat": [["h"]], "Deep": [["d"]]},
                     states={"Secretariat": "hidden", "Deep": "veryHidden"})
    parts["xl/workbook.xml"] = parts["xl/workbook.xml"].replace('sheetId="1"', 'sheetId="77"')
    ordered, reversed_ = zipped(parts), zipped(list(parts.items())[::-1])
    assert ordered != reversed_ and read(ordered).segments == read(reversed_).segments
    found = read(ordered)
    assert [(s.index, s.name, s.visibility, s.rows) for s in found.sheets] == [
        (0, "Zeta", "visible", (1, 1)), (1, "Alpha", "visible", (1, 1)), (2, "Empty", "visible", None),
        (3, "Secretariat", "hidden", (1, 1)), (4, "Deep", "veryHidden", (1, 1))]
    assert [p.locator for p in found.segments] == [f"xlsx:sheet={n};rows=1-1" for n in (0, 1, 3, 4)]
    assert found.segments[2].utf8_bytes == b'["sheet",3,"Secretariat","hidden"]\n[1,["A","text","h"]]'


def test_what_is_no_cell_is_no_evidence():
    parts = parts_of({"S": [["merged", None, "x"], [None, None, "y"]], "Chart": []})
    parts["xl/worksheets/sheet1.xml"] = sheet_xml(rows([["merged", None, "x"], [None, None, "y"]]), '<dimension ref="A1:XFD1048576"/>',
                                                  '<mergeCells count="1"><mergeCell ref="A1:B2"/></mergeCells><legacyDrawing r:id="rId9"/>')
    parts["xl/_rels/workbook.xml.rels"] = parts["xl/_rels/workbook.xml.rels"].replace(
        f'{DOC_REL}/worksheet" Target="worksheets/sheet2.xml', f'{DOC_REL}/chartsheet" Target="chartsheets/sheet1.xml')
    parts |= {"xl/comments1.xml": "<c>unseen comment</c>", "xl/worksheets/_rels/sheet1.xml.rels": "<x>http://unseen.example</x>", "docProps/core.xml": "<u>unseen author</u>"}
    found = read(zipped(parts))
    assert lines(zipped(parts)) == [[1, ["A", "text", "merged"], ["C", "text", "x"]], [2, ["C", "text", "y"]]]
    assert b"unseen" not in joined(found) and dict(found.excluded_parts)["chartsheets"] == 1 and found.sheets[1].kind == "chartsheet"


def test_a_workbook_without_values_is_empty():
    found = read(book({"A": [], "B": '<row r="1"><c r="A1" s="1"/></row>'}))
    assert found.status == "empty_container" and found.segments == () and [s.rows for s in found.sheets] == [None, None]


def test_blocks_hold_whole_rows_of_one_sheet():
    raw = book({"Fifty": [[n, "x"] for n in range(50)], "More": [[n, "x"] for n in range(51)], "Wide": [["w" * 1000] for _ in range(9)],
                "Long": [["a"], ["b" * 9000], ["c"]]})
    found = read(raw)
    assert [p.locator for p in found.segments] == [
        "xlsx:sheet=0;rows=1-50", "xlsx:sheet=1;rows=1-50", "xlsx:sheet=1;rows=51-51", *(f"xlsx:sheet=2;rows={a}-{a + 2}" for a in (1, 4, 7)),
        *(f"xlsx:sheet=3;rows={n}-{n}" for n in (1, 2, 3))]
    for part in found.segments:
        block, (sheet, first, last) = _xlsx.read_block(part.utf8_bytes), _xlsx.parse_locator(part.locator)
        assert (block.index, block.name) == (sheet, found.sheets[sheet].name) and {c.row for c in block.cells} >= {first, last}
        assert len(part.utf8_bytes) <= _xlsx.BLOCK_BYTES or first == last
        for c in block.cells:
            assert json.loads(part.utf8_bytes[c.start:c.end]) == [c.column, c.kind, c.value]


@pytest.mark.parametrize("over", [0, 1])
def test_a_block_is_full_at_its_last_byte(over):
    head = len(_xlsx.header_text(0, "S", "visible")) + 1
    row = len('[1,["A","text",""]]')
    first = "a" * 1000
    second = "b" * (_xlsx.BLOCK_BYTES - head - row - len(first) - 1 - row + over)
    assert [len(p.utf8_bytes) for p in read(book({"S": [[first], [second]]})).segments][0] == (_xlsx.BLOCK_BYTES if not over else head + row + 1000)


# ---------------------------------------------------------------------- limits
SMALL = {"S": [["Pier", 1], ["Quay", 2], ["Mole", 3]], "T": [["x", 4]]}
SMALL_PARTS = parts_of(SMALL, ["Pier", "Quay"])
CONSUMED = [ET.fromstring(xml.encode()) for xml in SMALL_PARTS.values()]
size = lambda name: len(SMALL_PARTS[name].encode())


def test_every_limit_holds_at_its_last_value_and_not_beyond(monkeypatch):
    raw = zipped(SMALL_PARTS)
    infos = zipfile.ZipFile(io.BytesIO(raw)).infolist()
    names = lambda root: {n for e in root.iter() for n in (e.tag, *e.keys())}
    found = read(raw)
    used = {
        "MAX_ZIP_ENTRIES": len(SMALL_PARTS), "MAX_DIRECTORY_BYTES": struct.unpack_from("<L", raw, len(raw) - 10)[0],
        "MAX_DECLARED_BYTES": sum(i.file_size for i in infos), "MAX_XML_BYTES": sum(map(size, SMALL_PARTS)),
        "MAX_SHEET_BYTES": size("xl/worksheets/sheet1.xml"), "MAX_STRINGS_BYTES": size("xl/sharedStrings.xml"),
        "MAX_PACKAGE_BYTES": size("[Content_Types].xml"), "MAX_RATIO": max(Fraction(i.file_size, i.compress_size) for i in infos),
        "MAX_XML_ELEMENTS": sum(len(list(root.iter())) for root in CONSUMED), "MAX_XML_NAMES": max(len(names(root)) for root in CONSUMED),
        "MAX_XML_DEPTH": 6, "MAX_SHEETS": 2, "MAX_TABS": 2, "MAX_ROWS": 4, "MAX_CELLS": 8, "MAX_STRINGS": 2, "MAX_STRINGS_TEXT": 8, "MAX_CELL_BYTES": 4,
        "MAX_ROW_BYTES": len('[1,["A","text","Pier"],["B","number","1"]]'), "MAX_DOCUMENT_BYTES": len(joined(found)), "MAX_SEGMENTS": 2,
    }
    assert used["MAX_PACKAGE_BYTES"] == max(map(size, ("[Content_Types].xml", "xl/workbook.xml", "xl/_rels/workbook.xml.rels")))
    spec = extract.spec_sha256(extract.xlsx_extractor_spec())
    for name, most in used.items():
        with monkeypatch.context() as patch:
            patch.setattr(_xlsx, name, most)
            assert _xlsx.read_workbook(raw).blocks == tuple((p.locator, p.utf8_bytes) for p in found.segments), name
            patch.setattr(_xlsx, name, most - (Fraction(1, 10**6) if name == "MAX_RATIO" else 1))
            with pytest.raises(_xlsx.WorkbookError) as told:
                _xlsx.read_workbook(raw)
            assert told.value.reason == "resource_limit_xlsx", name
            patch.setattr(_xlsx, name, 1)
            assert extract.spec_sha256(extract.xlsx_extractor_spec()) != spec, name  # each limit is pinned
    with monkeypatch.context() as patch:
        patch.setattr(extract, "MAX_CONTAINER_BYTES", len(raw))
        assert refused(raw) is None
        patch.setattr(extract, "MAX_CONTAINER_BYTES", len(raw) - 1)
        assert refused(raw) == "resource_limit_xlsx"


@pytest.mark.parametrize("name, other", [("LAST_ROW", 1000), ("LAST_COLUMN", 1000), ("JOINER_BYTES", 3), ("ERRORS", frozenset({"#N/A"})), ("BLOCK_ROWS", 49),
                                         ("BLOCK_BYTES", 3839), ("GUARD_REVISION", "x"), ("READ_BYTES", 1024), ("MAX_TAG_CHARS", 9), ("MAX_NAME_CHARS", 9)])
def test_what_shapes_the_text_is_pinned(monkeypatch, name, other):
    before = extract.active_spec_sha256("xlsx")
    monkeypatch.setattr(_xlsx, name, other)
    assert extract.active_spec_sha256("xlsx") != before
    assert chunk.DERIVED_SEGMENT_JOINER == b"\n\n" and (name == "JOINER_BYTES" or _xlsx.JOINER_BYTES == len(chunk.DERIVED_SEGMENT_JOINER))


def test_one_place_chooses_the_extractor(monkeypatch):
    for kind in ("pdf", "docx", "xlsx"):
        assert extract.container_reader(kind) == (getattr(extract, f"{kind}_extractor_spec"), getattr(extract, f"extract_{kind}"))
    seen, choose = [], extract.container_reader
    for module in (extract, snapshot, working_state):
        monkeypatch.setattr(module, "container_reader", lambda kind, *more: seen.append(kind) or choose(kind, *more))
    raw = book({"S": [["pier"]]})
    assert snapshot._active_extractor_spec("xlsx") == extract.active_spec_sha256("xlsx") and staged(raw)[0] and len(seen) == 3
    for module in (snapshot, working_state):
        assert not {"extract_pdf", "extract_docx", "extract_xlsx", "docx_extractor_spec", "xlsx_extractor_spec"} & vars(module).keys()
    for unknown in ("ods", "", None, ["pdf"]):
        with pytest.raises(ValueError):
            choose(unknown)


def test_the_limits_are_those_agreed():
    x = _xlsx
    assert (x.MAX_ZIP_ENTRIES, x.MAX_DIRECTORY_BYTES, x.MAX_DECLARED_BYTES, x.MAX_XML_BYTES) == (1024, 512 << 10, 128 << 20, 32 << 20)
    assert (x.MAX_SHEET_BYTES, x.MAX_STRINGS_BYTES, x.MAX_PACKAGE_BYTES, x.MAX_RATIO, x.READ_BYTES) == (16 << 20, 8 << 20, 1 << 20, 200, 64 << 10)
    assert (x.MAX_XML_DEPTH, x.MAX_XML_ELEMENTS, x.MAX_SHEETS, x.MAX_ROWS, x.MAX_CELLS) == (64, 2_000_000, 64, 100_000, 500_000)
    assert (x.MAX_STRINGS, x.MAX_STRINGS_TEXT, x.MAX_CELL_BYTES, x.MAX_ROW_BYTES) == (100_000, 4 << 20, 16 << 10, 64 << 10)
    assert (x.MAX_DOCUMENT_BYTES, x.MAX_SEGMENTS, x.BLOCK_ROWS, x.BLOCK_BYTES) == (8 << 20, 16_384, 50, 3840)


@pytest.mark.parametrize("over", [0, 1])
def test_the_real_limits_at_their_edge(over):
    reason = "resource_limit_xlsx" if over else None
    parts = parts_of({"S": [["x"]]})
    entries = {**parts, **{f"extra/{n}.bin": "" for n in range(1024 - len(parts) + over)}}
    assert refused(zipped(entries)) == reason
    assert refused(book({f"S{n}": [] for n in range(64 + over)})) == reason
    assert refused(book({"S": [["é" * 8192 + "x" * over]]})) == reason
    assert refused(zipped(parts_of({"S": "<row/>" * (100_000 + over)}), zipfile.ZIP_STORED)) == reason
    nested = 62 + over  # and the worksheet and the list around them
    assert refused(book({"S": []}, sheet1=sheet_xml("", after="<extLst>" + "<x>" * nested + "</x>" * nested + "</extLst>"))) == reason
    line = 65_536 - len('[1,' + ",".join(f'["{c}","text",""]' for c in "ABCDE") + "]") + over
    assert refused(book({"S": [["y" * 16_000] * 4 + ["y" * (line - 64_000)]]})) == reason
    text = "<a>" + "x" * (_xlsx.MAX_TAG_CHARS - 3 + over) + "</a>"
    pieces = (text[at:at + _xlsx.READ_BYTES].encode() for at in range(0, len(text), _xlsx.READ_BYTES))
    if over:
        with pytest.raises(_xlsx.WorkbookError, match="one XML tag"):
            list(_xlsx._checked_text(pieces))
    else:
        assert "".join(_xlsx._checked_text(pieces)) == text
    ratio = refused(book({"S": []}, sheet1=sheet_xml("", after=" " * (2_000_000 * over + 10))))
    assert ratio == reason


# ---------------------------------------------------------------------- hostile files
def patched(raw, *changes):
    out = bytearray(raw)
    for at, new in changes:
        at = at if at >= 0 else len(out) + at
        out[at:at + len(new)] = new
    return bytes(out)


PLAIN = book(SMALL)
DIRECTORY = struct.unpack_from("<L", PLAIN, len(PLAIN) - 6)[0]
SHEET_ENTRY = PLAIN.index(b"xl/worksheets/sheet1.xml", DIRECTORY) - 46
SHEET_AT = PLAIN.index(b"xl/worksheets/sheet1.xml") - 30


def with_part(name, old, new, **more):
    parts = parts_of(SMALL, ["Pier"]) | more
    assert old in parts[name], (name, old)
    parts[name] = parts[name].replace(old, new)
    return zipped(parts)


def with_entries(*more):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # that is the point: two entries of one name
        return zipped([*parts_of(SMALL).items(), *more])


def other_method():
    held = io.BytesIO()
    with zipfile.ZipFile(held, "w", zipfile.ZIP_BZIP2) as z:
        for name, data in parts_of(SMALL).items():
            z.writestr(name, data)
    return held.getvalue()


RELS, BOOK, KINDS = "xl/_rels/workbook.xml.rels", "xl/workbook.xml", "[Content_Types].xml"
SHEET1 = "xl/worksheets/sheet1.xml"
HOSTILE = {
    "empty": (b"", "corrupt_xlsx"), "no archive": (b"PK\x03\x04 not really", "corrupt_xlsx"), "cut": (PLAIN[:-30], "corrupt_xlsx"),
    "something after it": (PLAIN + b"tail", "corrupt_xlsx"), "something before it": (b"head" + PLAIN, "corrupt_xlsx"),
    "a password": (b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + bytes(600) + "EncryptedPackage".encode("utf-16-le"), "encrypted_xlsx"),
    "an old xls": (b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + bytes(600), "unsupported_xlsx"),
    "encrypted entry": (patched(PLAIN, (SHEET_ENTRY + 8, b"\x01\x00"), (SHEET_AT + 6, b"\x01\x00")), "encrypted_xlsx"),
    "encrypted only at the entry": (patched(PLAIN, (SHEET_AT + 6, b"\x01\x00")), "encrypted_xlsx"),
    "several disks": (patched(PLAIN, (-18, b"\x01\x00")), "unsupported_xlsx"), "zip64 count": (patched(PLAIN, (-12, b"\xff\xff"), (-14, b"\xff\xff")), "unsupported_xlsx"),
    "zip64 size": (patched(PLAIN, (SHEET_ENTRY + 24, b"\xff" * 4)), "unsupported_xlsx"),
    "fewer entries than there are": (patched(PLAIN, (-12, b"\x01\x00"), (-14, b"\x01\x00")), "corrupt_xlsx"),
    "wrong checksum": (patched(PLAIN, (SHEET_ENTRY + 16, b"\x00" * 4)), "corrupt_xlsx"),
    "larger than it says": (patched(PLAIN, (SHEET_ENTRY + 24, b"\x10\x00\x00\x00")), "corrupt_xlsx"),
    "another method": (other_method(), "unsupported_xlsx"),
    "same name": (with_entries((SHEET1, "<x/>")), "corrupt_xlsx"), "same name in capitals": (with_entries((SHEET1.upper(), "<x/>")), "corrupt_xlsx"),
    "traversal": (with_entries(("../evil.xml", "<x/>")), "corrupt_xlsx"), "inner traversal": (with_entries(("xl/../../evil.xml", "<x/>")), "corrupt_xlsx"),
    "absolute": (with_entries(("/etc/x.xml", "<x/>")), "corrupt_xlsx"), "drive": (with_entries(("C:/x.xml", "<x/>")), "corrupt_xlsx"),
    "macro kind": (with_part(KINDS, f"{SML}sheet.main+xml", "application/vnd.ms-excel.sheet.macroEnabled.main+xml"), "unsupported_xlsx"),
    "macro part": (with_entries(("xl/vbaProject.bin", "x")), "unsupported_xlsx"),
    "template": (with_part(KINDS, f"{SML}sheet.main+xml", f"{SML}template.main+xml"), "unsupported_xlsx"),
    "a word file": (zipped({KINDS: parts_of(SMALL)[KINDS], "word/document.xml": "<x/>"}), "corrupt_xlsx"),
    "no kinds": (book(SMALL, types=None), "corrupt_xlsx"), "no workbook": (book(SMALL, workbook=None), "corrupt_xlsx"), "no links": (book(SMALL, links=None), "corrupt_xlsx"),
    "no sheet part": (book(SMALL, sheet1=None), "corrupt_xlsx"), "no strings": (book({"S": f'<row>{cell(None, 0, "s")}</row>'}), "corrupt_xlsx"),
    "strict": (with_part(BOOK, MAIN, "http://purl.oclc.org/ooxml/spreadsheetml/main"), "unsupported_xlsx"),
    "strict sheet": (with_part(SHEET1, MAIN, "http://purl.oclc.org/ooxml/spreadsheetml/main"), "unsupported_xlsx"),
    "same link twice": (with_part(RELS, 'Id="rId2"', 'Id="rId1"'), "corrupt_xlsx"), "same part twice": (with_part(RELS, "sheet2.xml", "sheet1.xml"), "corrupt_xlsx"),
    "same sheet name": (with_part(BOOK, 'name="T"', 'name="s"'), "corrupt_xlsx"), "missing link": (with_part(BOOK, 'r:id="rId2"', 'r:id="rId9"'), "corrupt_xlsx"),
    "outside link": (with_part(RELS, 'Target="worksheets/sheet2.xml"', 'Target="http://x.example/s.xml" TargetMode="External"'), "unsafe_xml_xlsx"),
    "outside target": (with_part(RELS, "worksheets/sheet2.xml", "../../evil.xml"), "unsafe_xml_xlsx"),
    "escaped target": (with_part(RELS, "worksheets/sheet2.xml", "worksheets/%2e%2e/sheet2.xml"), "unsafe_xml_xlsx"),
    "unknown sheet": (with_part(RELS, f'{DOC_REL}/worksheet" Target="worksheets/sheet2', f'{DOC_REL}/zz" Target="worksheets/sheet2'), "unsupported_xlsx"),
    "doctype": (with_part(SHEET1, "<worksheet", '<!DOCTYPE worksheet [<!ENTITY a "b">]><worksheet'), "unsafe_xml_xlsx"),
    "doctype of strings": (with_part("xl/sharedStrings.xml", "<sst", "<!doctype sst><sst"), "unsafe_xml_xlsx"),
    "doctype of the workbook": (with_part(BOOK, "<workbook", '<!DOCTYPE x SYSTEM "file:///c:/x"><workbook'), "unsafe_xml_xlsx"),
    "nul": (with_part(SHEET1, "Pier", "Pi\x00er"), "unsupported_xlsx"), "utf-16": (book(SMALL, sheet1=sheet_xml("").encode("utf-16")), "unsupported_xlsx"),
    "latin-1": (book(SMALL, sheet1=sheet_xml(rows([["é"]])).encode("latin-1")), "unsupported_xlsx"),
    "another encoding": (with_part(SHEET1, 'encoding="UTF-8"', 'encoding="UTF-7"'), "unsupported_xlsx"),
    "two marks": (book(SMALL, sheet1="\ufeff\ufeff" + sheet_xml("")), "unsupported_xlsx"), "bad xml": (with_part(SHEET1, "</sheetData>", ""), "corrupt_xlsx"),
    "two tables": (with_part(SHEET1, "</sheetData>", "</sheetData><sheetData/>"), "corrupt_xlsx"),
}


@pytest.mark.parametrize("name", HOSTILE)
def test_a_hostile_file_is_refused_whole(name):
    raw, reason = HOSTILE[name]
    assert refused(raw) == reason


def test_one_byte_order_mark_is_allowed():
    assert refused(book(SMALL, sheet1="\ufeff" + sheet_xml(rows([["x"]])))) is None


@pytest.mark.parametrize("word", ["<!DOCTYPE x>", '<!ENTITY a "b">'])
def test_a_declaration_across_two_pieces_is_found(word):
    for before in range(1, len(word)):
        start = f"{HEAD}<!--"
        pad = "p" * (_xlsx.READ_BYTES - len(start) - 3 - before)
        xml = f"{start}{pad}-->{word}" + sheet_xml("").removeprefix(HEAD)
        assert refused(zipped(parts_of({"S": []}) | {SHEET1: xml}, zipfile.ZIP_STORED)) == "unsafe_xml_xlsx", before


def test_damage_never_changes_what_is_read():
    """Whatever byte is changed or missing, the workbook is refused or gives exactly what it gave before."""
    good, rng = read(PLAIN).segments, random.Random(7)
    for n in [*range(0, len(PLAIN), 37), len(PLAIN) - 1]:
        assert refused(PLAIN[:n]), n
    changed = 0
    for _ in range(600):
        at = rng.randrange(len(PLAIN))
        try:
            assert read(patched(PLAIN, (at, bytes([PLAIN[at] ^ 1 << rng.randrange(8)])))).segments == good, at
        except extract.ContainerExtractionError as exc:
            assert exc.reason.endswith("_xlsx")
            changed += 1
    assert changed > 300


# ---------------------------------------------------------------------- identity
def test_the_extractors_of_other_files_did_not_change():
    digest = lambda spec: extract.spec_sha256(spec)
    assert digest(extract.docx_extractor_spec()) == "fa982e8451a586b7e3a1477b676103e2525a45e7de3b273c6b866724f87e3d05"
    spec = extract.pdf_extractor_spec()
    if spec["fitz_version"][0] == "1.24.10" or digest(spec).startswith("1aeb18be"):
        assert digest(spec) == "1aeb18be87f49f039ebc628f3cd26919736a33748a1508d3b348ccef7413e24b"
    assert extract.EXTRACTOR_POLICY_VERSION == 2 and _open_guard.GUARD_VERSION == "open-guard-v4"
    assert extract.xlsx_extractor_spec()["name"] == "xlsx_xml_v1"
    with pytest.raises(ValueError):
        extract.container_reader("ods")


def test_three_fresh_processes_read_the_same(tmp_path):
    (tmp_path / "b.xlsx").write_bytes(book({"S": [[n, f"row {n}"] for n in range(300)], "Größe": [["x"]]}, STRINGS))
    code = ("import sys, hashlib; from atlas import extract as e, chunk as c; f = e.extract_xlsx(open(sys.argv[1], 'rb').read());"
            "print(f.extractor_spec_sha256, [(s.locator, hashlib.sha256(s.utf8_bytes).hexdigest()) for s in f.segments],"
            "[(u.locator, u.byte_start, u.byte_end, u.sha256) for u in c.chunk_derived('b.xlsx', f)])")
    runs = [subprocess.Popen([sys.executable, "-c", code, str(tmp_path / "b.xlsx")], stdout=subprocess.PIPE, cwd=ROOT, env={
        **os.environ, "PYTHONHASHSEED": str(seed)}) for seed in (1, 2, 3)]
    told = [run.communicate()[0] for run in runs]
    assert told[0] == told[1] == told[2] and told[0].count(b"xlsx:sheet") > 8 and all(run.returncode == 0 for run in runs)


def test_a_span_is_verified_against_the_whole_file():
    raw, other = book(SMALL), book({"S": [["Pier", 9]]})
    found = read(raw)
    part = found.segments[0]
    good = dict(file_sha256=sha(raw), extractor_spec_sha256=found.extractor_spec_sha256, locator=part.locator, utf8_start=0,
                utf8_end=len(part.utf8_bytes), derived_span_sha256=sha(part.utf8_bytes))
    assert extract.verify_derived_span(raw, **good) == part.utf8_bytes
    for wrong, reason in (
            ({"file_sha256": "0" * 64}, "file_sha256_mismatch"), ({"extractor_spec_sha256": "f" * 64}, "extractor_spec_mismatch"),
            ({"locator": "xlsx:sheet=0;rows=1-2"}, "locator_missing"), ({"locator": "xlsx:sheet=1;rows=1-3"}, "locator_missing"),
            ({"locator": "xlsx:sheet=00;rows=1-3"}, "unknown_locator"), ({"locator": "xlsx:sheet=S;rows=1-3"}, "unknown_locator"),
            ({"locator": "docx:para=0"}, "extractor_spec_mismatch"), ({"derived_span_sha256": "0" * 64}, "derived_span_sha256_mismatch")):
        with pytest.raises(extract.SpanVerificationError) as told:
            extract.verify_derived_span(raw, **good | wrong)
        assert told.value.reason == reason, wrong
    for wrong in ({"utf8_start": 1}, {"utf8_end": good["utf8_end"] - 1}, {"utf8_end": good["utf8_end"] + 1}, {"utf8_start": -1}):
        with pytest.raises(extract.SpanVerificationError):
            extract.verify_derived_span(raw, **good | wrong)
    with pytest.raises(extract.SpanVerificationError, match="file_sha256_mismatch"):
        extract.verify_derived_span(other, **good)


@pytest.mark.parametrize("locator, place", [("xlsx:sheet=0;rows=12-19", (0, 12, 19)), ("xlsx:sheet=255;rows=1-1048576", (255, 1, 1048576))])
def test_locators(locator, place):
    assert extract.parse_xlsx_locator(locator) == place and extract.parse_locator(locator) == ("xlsx", place[0])
    assert _xlsx.make_locator(*place) == locator == extract.locator_at(*extract.locator_place(locator))


def test_what_is_no_locator():
    for bad in ("xlsx:sheet=0;rows=2-1", "xlsx:sheet=0;rows=0-1", "xlsx:sheet=01;rows=1-1", "xlsx:sheet=0;rows=1-01", "xlsx:sheet=256;rows=1-1",
                "xlsx:sheet=0;rows=1-1048577", "xlsx:sheet=0;rows=1", "xlsx:sheet=0", "xlsx:sheet=٣;rows=1-1", "xlsx:sheet=0;rows=1-1\n", " xlsx:sheet=0;rows=1-1",
                "xlsx:sheet=-1;rows=1-1", "XLSX:sheet=0;rows=1-1", None, 7):
        with pytest.raises(ValueError):
            extract.parse_locator(bad)
    places = ["xlsx:sheet=2;rows=1-9", "xlsx:sheet=2;rows=10-11", "xlsx:sheet=2;rows=100-101", "xlsx:sheet=10;rows=1-2"]
    assert sorted(places[::-1], key=lambda at: extract.locator_place(at)[1]) == places


def test_which_files_are_workbooks():
    for name, kind in (("a/B.XLSX", "xlsx"), ("a.xls", None), ("a.xlsb", None), ("a.xlsm", None), ("a.xltm", None), ("a.csv", None), ("a/~$b.xlsx", None), ("a.docx", "docx")):
        assert chunk.container_kind(name) == kind, name


# ---------------------------------------------------------------------- what is protected
CARD = "4111111111111111"
KEY = "sk-proj-Ab3dEf6hIj9kLmN0pQr5tUv8xYz1"
BEGIN, END = "-----BEGIN RSA PRIVATE KEY-----", "-----END RSA PRIVATE KEY-----"
BODY = "MIIEpAIBAAKCAQEA7bq8Zk3vXhT0"


def judge(raw, sid="b.xlsx", **more):
    found = read(raw)
    return _open_guard.workbook_findings(found.segments, source_id=sid, **{"file_sha256": found.file_sha256, "extractor_spec_sha256": found.extractor_spec_sha256, **more})


def shown(raw):
    """The text of a workbook with everything protected taken out, as the index and all readers of it get it."""
    found = read(raw)
    return _open_guard.masked(joined(found), judge(raw)).decode()


@pytest.mark.parametrize("sheets, hidden, kept", [
    ({"S": [["safe", CARD]]}, [CARD], ["safe"]),
    ({"S": [["safe", int(CARD)]]}, [CARD], ["safe"]),
    ({"S": f'<row>{cell(None, "4.111111111111111E+15", "n")}{cell(None, "safe")}</row>'}, ["4.1111"], ["safe"]),
    ({"S": f'<row>{cell(None, CARD, "n", "A9")}{cell(None, "safe")}</row>'}, [CARD], ["safe"]),
    ({"S": [["4111", "1111", "1111", "1111"], ["safe"]]}, ["4111", "1111"], ["safe"]),
    ({"S": [[4111, 1111, 1111, 1111], ["safe"]]}, ["4111", "1111"], ["safe"]),
    ({"S": [["4111 1111", "1111 1111"], ["safe"]]}, ["4111", "1111"], ["safe"]),
    ({"S": [["card 4111 1111", "1111 1111 exp"], ["safe"]]}, ["4111", "1111"], ["safe"]),
    ({"S": [["4111"], ["1111"], ["1111"], ["1111"], ["safe"]]}, ["4111", "1111"], ["safe"]),
    ({"S": [["x", "41111111"], ["11111111", "safe"]]}, ["41111111", "11111111"], ["safe"]),
    ({"S": [["safe", KEY]]}, [KEY], ["safe"]),
    ({"S": [["sk-proj-Ab3dEf6h", "Ij9kLmN0pQr5tUv8xYz1", "safe"]]}, ["Ab3dEf6h", "Ij9kLmN0"], ["safe"]),
    ({"S": [["safe"], ["sk-proj-Ab3dEf6h"], ["Ij9kLmN0pQr5tUv8xYz1"]]}, ["Ab3dEf6h", "Ij9kLmN0"], ["safe"]),
    ({"S": [["Password:", "Correct-Horse-9"], ["Port", 8080]]}, ["Correct-Horse"], ["8080", "Port"]),
    ({"S": [["Setting", "Value"], ["db password", "tr0ub4dor&3x"], ["Port", 8080]]}, ["tr0ub4dor"], ["8080", "Port"]),
    ({"S": [["user", "password"], ["ann", "tr0ub4dor&3x"], ["bob", "n0t-s0-s3cret"]]}, ["tr0ub4dor", "n0t-s0"], ["ann", "bob"]),
    ({"S": [["safe"], [BEGIN], [BODY], [END], ["after"]]}, [BODY], ["safe"]),
    ({"S": [["safe"], [f"{BEGIN}\n{BODY}\n{END}"], ["after"]]}, [BODY], ["safe", "after"]),
    ({f"password={KEY}": [["safe"]]}, [KEY], ["safe"]),
    ({"Rates": [["safe"]], f"{CARD}": [["also safe"]]}, [CARD], ["safe", "also safe"]),
])
def test_a_secret_never_leaves_its_cells(sheets, hidden, kept):
    text = shown(book(sheets))
    assert not [part for part in hidden if part in text] and all(part in text for part in kept), text


def test_a_secret_in_runs_of_rich_text_or_with_escapes():
    rich = f"<si><r><t>{KEY[:12]}</t></r><r><rPr><b/></rPr><t>{KEY[12:]}</t></r></si>"
    quoted = 'password = "Correct\\Horse\n9 battery"'
    text = shown(book({"S": f'<row>{cell(None, 0, "s")}{cell(None, 1, "s")}{cell(None, 2, "s")}</row>'}, [rich, quoted, "safe"]))
    assert KEY[:12] not in text and KEY[12:] not in text and "Horse" not in text and "battery" not in text and "safe" in text


def test_a_secret_across_two_blocks():
    table = [[f"pier {n}"] for n in range(49)] + [["sk-proj-Ab3dEf6h"], ["Ij9kLmN0pQr5tUv8xYz1"], ["safe"]]
    raw = book({"S": table})
    assert len(read(raw).segments) == 2
    text = shown(raw)
    assert "Ab3dEf6h" not in text and "Ij9kLmN0" not in text and "safe" in text and "pier 48" in text


ENTROPY, LIVE = "Ab3dEf6hIj9kLmN0", "sk_" + "live_"
SPLITS = {  # the cells that a credential is divided between, of which none may be shown
    "key": ["Ab3dEf6h", "Ij9kLmN0"], "key in three": ["Ab3dE", "f6hIj9", "kLmN0"], "key, short end": ["Ab3dEf6hIj9kLm", "N0"], "key with a space": ["Ab3dEf6h ", " Ij9kLmN0"],
    "hex": ["deadbee", "fcafe12"], "prefix": [LIVE, ENTROPY], "cut prefix": ["sk_li", "ve_" + ENTROPY], "prefix in three": [LIVE + "Ab3d", "Ef6hIj9k", "LmN0"],
    "capitals": ["BCDFGHJ1", "KLMNPQR"], "hex in capitals": ["DEADBEE1", "FCAFEB"], "base64": ["Ab3dEf6h", "Ij9kLmN0", "pQr5tA=="],
    "prefix cut twice": ["sk_li", "ve_Ab3d", "Ef6hIj9kLmN0"], "key after codes": ["COLLSRC1", "APPRCPT", ENTROPY], "named codes": ["api_key:", "COLLSRC1", "APPRCPT"],
    "cloud key": ["AKIAIOSF", "ODNN7EXAMPLE"], "bearer": ["Bearer", "abcdefghijklmnopqrstu1"],
    "private key": [BEGIN, BODY, END], "cut first line": ["-----BEGIN RSA", "PRIVATE KEY-----", BODY, END], "cut in a word": ["-----BEGIN RSA PRI", "VATE KEY-----", BODY, END],
    "card": ["Card", "4111-1111", "1111-1111"], "cut card": ["Card", "4111-11", "11-1111-1111"], "card in three": ["Card", "411111", "111111", "1111"], "card of numbers": ["Card", 41111111, 11111111],
    "name and value": ["api_key:", "tr0ub4", "dor3x9"], "value goes on": ["api_key: tr0ub4", "dor3x9"], "cut name": ["pass", "word: tr0ub4dor3x"],
}
BEFORE, AFTER = [["harbour crane", "pier 7"], ["quay wall", "at low tide"]], ["safe mooring", "in the north"]


def divided(pieces, place):
    """A table with these cells side by side, one below the other, or below each other with a new block of rows among them."""
    if place == "row":
        return [*BEFORE, pieces, AFTER]
    first = [[f"pier {n} is green"] for n in range(49 if len(pieces) < 3 else 48)] if place == "block" else BEFORE
    return [*first, *([piece] for piece in pieces), AFTER]


PLACES = ("row", "column", "block")


def left_of(pieces, text):
    """The pieces that are still to be read; a label may be."""
    return [p for p in pieces if p != "Card" and f',"{p}"]' in text]


@pytest.mark.parametrize("place", PLACES)
@pytest.mark.parametrize("name", SPLITS)
def test_a_secret_divided_between_cells_is_withheld_in_all_of_them(name, place):
    pieces = SPLITS[name]
    raw = book({"S": divided(pieces, place)})
    text = shown(raw)
    assert len(read(raw).segments) == (2 if place == "block" else 1)
    assert left_of(pieces, joined(read(raw)).decode()) == [p for p in pieces if p != "Card"]  # it is there to be found
    assert not left_of(pieces, text) and '"in the north"' in text and "pier 7" in text
    document = _open_guard.guard_document(raw, source_id="b.xlsx", segments=read(raw).segments)
    assert not document.failed and not left_of(pieces, _open_guard.masked(document.joined, document.secrets).decode())
    pointers, passages, *_ = staged(raw)
    kept = " ".join(map(str, passages)) + repr(pointers)
    assert not [p for p in pieces if p != "Card" and len(str(p)) > 3 and str(p).strip() in kept]


@pytest.mark.parametrize("place", PLACES)
def test_a_key_is_found_wherever_it_is_cut(place):
    for secret in (ENTROPY, LIVE + ENTROPY, "4111-1111-1111-1111", BEGIN):
        rest, label = ([BODY, END] if secret == BEGIN else []), (["Card"] if secret[0] == "4" else [])
        for at in range(1, len(secret)):
            pieces = [secret[:at], secret[at:]]
            text = shown(book({"S": divided([*label, *pieces, *rest], place)}))
            assert not left_of([*pieces, *rest], text) and '"in the north"' in text, pieces


def test_what_tables_are_made_of_is_no_divided_key():
    """Names, codes, periods and numbers side by side and below each other. Nothing of them is withheld."""
    months = ("Jan", "Feb", "Mar", "Apr", "May", "Jun")
    controls = {
        "Tickers": [["AAPL", "MSFT", "NVDA", "JPM", "XOM"], ["CVX", "PFE", "KO", "MRK", "HD"]],
        "Quotes": [["Ticker", "Market", "Currency", "Price"], *([name, ("XNAS", "XNYS")[n % 2], "USD", 17.5 + n] for n, name in enumerate(("AAPL", "MSFT", "NVDA", "JPM", "XOM", "CVX")))],
        "Results": [["INR crore", "1Q24", "2Q24", "3Q24", "4Q24", "FY24", "FY25E"], *([name, *(4111 + 7 * n for n in range(6))] for name in ("Revenue", "EBITDA", "PAT", "Net debt"))],
        "Months": [["Item", *(v for m in months for v in (m, 2024))], ["Fee", *range(12)]],
        "Parts": [["Part", "Bin", "Count"], *([f"CRN{n:02d}B{n % 7}", f"B{n:02d}C", 1111 + n] for n in range(30))],
        "Tickets": [["Ticket", "State", "Change", "Owner"], *([f"INC{100234 + n}", ("open", "closed")[n % 2], f"CHG{4400 + n}", ("ann", "bob")[n % 2]] for n in range(30))],
        "Accounts": [["Account", "Reference"], *([str(41111111 + 7919 * n), str(11111111 + 104729 * n)] for n in range(30))],
        "Settings": [["Setting", "Value", "Note"], ["Host", "db01", "primary"], ["Port", 5432, "default"], ["Token count", 1200, "at most"]],
        "Text": [["The crane was", "moved to pier 7"], ["Terms apply.", "See page 12"]],
    }
    for name, table in controls.items():
        assert judge(book({name: table})) == (), name


# The codes of columns, with few vowels and a digit, beside a word like them or over a value of two letters. The first is of a public budget.
BUDGET = [["ACCTLT", "BEACAT", "LINENO", "LINESN", "COLLSRC1", "APPRCPT", "AMT1", "AMT2"],
          *([name, "DISC", "403041", "01", "FF", "A", amount, 0] for name, amount in (("General Expenses", -5), ("Salaries", -1), ("Operations", -9)))]
COLUMN_CODES = {
    "budget": BUDGET, "two codes": [["COLLSRC1", "APPRCPT"]], "code over values": [["COLLSRC1"], ["FF"], ["FF"], ["FF"]],
    "two other codes": [["MTRCSRC2", "PRDCLSS"]], "other code over values": [["MTRCSRC2"], ["ZZ"], ["ZZ"], ["ZZ"]],
}


@pytest.mark.parametrize("name", COLUMN_CODES)
def test_codes_of_columns_are_no_divided_key(name):
    assert judge(book({"S": COLUMN_CODES[name]})) == ()


@pytest.mark.parametrize("table, hidden", [
    ([["PTCNYIZ4", "SQWN", "OGVE"]], ["PTCNYIZ4", "SQWN"]),  # with the word after them they are a key
    ([["YUWR", "GXLSJ4", "GSKDAZHV"]], ["GXLSJ4", "GSKDAZHV"]),  # and with the word before them
    ([["password", "user"], ["BCDFGH1", "ann"], ["KLMNP", "bob"]], ["BCDFGH1", "KLMNP"]),  # a named one goes on below
    ([["VFWHJ6", "ZXYG", "QAQ", "QUEZ40ZTWQQCW8MT97YGS2WDYTX"]], ["VFWHJ6", "ZXYG", "QUEZ40ZTWQQCW8MT97YGS2WDYTX"]),  # the rest of it is found by itself
    ([["XBCDFGHJK1", "LM"]], ["XBCDFGHJK1", "LM"]),  # the first is one by itself
    ([["COLLSRC1", "APPRCPT"], [ENTROPY, "safe"]], [ENTROPY]),
])
def test_what_else_speaks_for_a_key_goes_before_the_code_of_a_column(table, hidden):
    text = shown(book({"S": table}))
    assert not [part for part in hidden if f'"{part}"' in text], text


DEVICES = ("PS5", "iPhone15", "MacBook", "iPad", "ThinkPad", "Pixel9", "AirPods", "SurfacePro", "GalaxyS24", "RTX5090")
PRODUCTS = (*DEVICES, "MacBookPro", "iPhone15Pro", "DellXPS", "XPS13", "EliteBook840", "LaserJet", "OptiPlex7010", "RTX4070Ti", "SSD980Pro", "WH-1000XM5", "i7-14700K", "USB-C", "DDR5", "NVMe", "ZBook15",
            "LatitudeE7450", "Pixel9a", "iPhone5S", "GalaxyS24Ultra", "AppleTV4K", "LegionPro7i", "MXMaster3S", "ArcA770", "SynologyDS923", "BRIO4K", "WD40EFRX", "STM32F103", "U2723QE", "Kindle", "PowerEdge")


def product_tables():
    """What shops and offices list: names of products of every shape beside and below each other, with codes, makers and places."""
    pick = random.Random(41).choice
    code = lambda form: "".join(pick("ABCDEFGHJKLMNPQRSTUVWXYZ") if c == "A" else pick("0123456789") if c == "9" else c for c in form)
    makers, places = ("Apple", "Dell", "HP", "Lenovo", "Sony", "ASUS", "LG", "GoPro", "TP-Link", "QNAP"), ("HQ-2F", "Leeds", "York", "B12", "Rack4", "LabA", "Store", "Bay7", "NYC01")
    return {
        "Three products": [["Model", "Qty"], ["MacBook", 15], ["PS5", 10], ["iPad", 21]],
        "Devices": [["Device", "Qty"], *([name, 3 + 7 * n] for n, name in enumerate(DEVICES))],
        "Equipment": [["Asset", "Model", "Manufacturer", "SKU", "Location"], *([f"AST-{1000 + n}", pick(PRODUCTS), pick(makers), code("AAA-9999"), pick(places)] for n in range(100))],
        "Inventory": [["SKU", "Product", "Slug", "Qty", "Price"], *([f"SKU-{1042 + n}", pick(PRODUCTS), f"{pick(makers)}-{pick(PRODUCTS)}", 7 * n % 90, 19.5 + n] for n in range(100))],
    }


@pytest.mark.parametrize("name", product_tables())
def test_names_of_products_are_no_divided_key(name):
    assert judge(book({name: product_tables()[name]})) == ()


def test_names_of_products_in_any_order_are_no_divided_key():
    for seed in range(20):
        names = random.Random(seed).sample(DEVICES, len(DEVICES))
        for table in ([[name] for name in names], [names[:5], names[5:]], [[name, 7] for name in names[:3]]):
            assert judge(book({"S": table})) == (), table


@pytest.mark.parametrize("place", ("row", "column"))
def test_a_divided_key_among_names_of_products_is_withheld(place):
    for secret in (ENTROPY, LIVE + ENTROPY, KEY):
        for at in range(1, len(secret)):
            pieces = [secret[:at], secret[at:]]
            key = [["PS5", *pieces]] if place == "row" else [[piece, "HP"] for piece in pieces]
            text = shown(book({"S": [*([name, "Sony"] for name in PRODUCTS[:12]), *key, *([name, "Dell"] for name in PRODUCTS[12:24])]}))
            assert not left_of(pieces, text) and all(f'"{name}"' in text for name in ("ThinkPad", "USB-C", "NVMe")), pieces


def test_the_search_for_divided_keys_grows_with_the_table_and_not_faster(monkeypatch):
    """Even where every cell looks cut out of a key: so many joins are judged for each cell, however many cells there are."""
    asked, is_key = [], _open_guard._SplitKeys.is_key
    monkeypatch.setattr(_open_guard._SplitKeys, "is_key", lambda *a: asked.append(1) or is_key(*a))
    letters_, rng, counts = "ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnpqrstuvwxyz23456789", random.Random(3), []
    for count in (100, 800):
        table = [["".join(rng.choices(letters_, k=6)) for _ in range(6)] for _ in range(count)]
        judge(book({"S": table}))
        counts.append(len(asked) / (count * 6))
        asked.clear()
    assert 0 < counts[1] < 20 and counts[1] < 1.3 * counts[0], counts
    unended = book({"S": [[BEGIN[:16], BEGIN[16:]] for _ in range(4000)]})  # each begins a private key, and none ends one
    assert BEGIN[:16] not in shown(unended)


def test_who_opens_a_workbook_at_once_waits_for_one_judgment(monkeypatch):
    made, judged, gate = _open_guard._judge_workbook, [], threading.Event()

    def slow(*args):
        judged.append(1)
        gate.wait(10)
        return made(*args)
    monkeypatch.setattr(_open_guard, "_judge_workbook", slow)
    raw = book({"S": [["one judgment", CARD]]})
    with ThreadPoolExecutor(6) as pool:
        jobs = [pool.submit(judge, raw) for _ in range(6)]
        time.sleep(.2)
        gate.set()
        assert len({job.result(30) for job in jobs}) == 1 and jobs[0].result() and len(judged) == 1
    assert not _open_guard._being_judged


def ohlcv(count):
    """Days of prices, with volumes and dates chosen to look like parts of other numbers."""
    rng, day = random.Random(23), datetime.date(1990, 1, 2)
    volumes = (4111, 1111, 41111111, 11111111, 41111111111, 5500000000, 3782822463, 0)
    for n in range(count):
        price = [f"{rng.uniform(1, 5000):.2f}" for _ in range(4)]
        yield [(day + datetime.timedelta(n)).isoformat(), *price, volumes[n // 25 % len(volumes)] if n % 25 == 0 else rng.randrange(10**5, 10**9)]


def test_prices_are_no_credentials():
    number = lambda value: value if isinstance(value, int) else cell(None, value, "n")
    controls = {
        "Line": [["1990-01-02,17.24,17.24,17.24,17.24"]],
        "Cells": [["1990-01-02", *[number("17.24")] * 4]] + [["1990-01-03", *[number("17.24")] * 4]],
        "Quarters": [["Region", "Q1", "Q2", "Q3", "Q4"], *([name, 4100 + n, 1200 + n, 1300 + n, 1400 + n] for n, name in enumerate(("APAC", "EMEA", "ASIA", "AMER")))],
        "Notes": [["Key", "Token count", "Secret santa"], ["K-7", 1200, "Ann"], ["Password policy", "applies to all staff", ""]],
    }
    for name, table in controls.items():
        assert judge(book({name: table})) == (), name


def test_ten_thousand_days_of_prices_are_no_credentials():
    table = [["Date", "Open", "High", "Low", "Close", "Volume"], *([day, *(cell(None, p, "n") for p in prices), volume] for day, *prices, volume in ohlcv(10_000))]
    data = "".join(f'<row r="{r}">' + "".join(v if isinstance(v, str) and v.startswith("<c") else cell(None, v) for v in row) + "</row>"
                   for r, row in enumerate(table, 1))
    raw = book({"Prices": data})
    assert sum(p.utf8_bytes.count(b"\n") for p in read(raw).segments) == 10_001
    assert judge(raw, "prices.xlsx") == ()


@pytest.mark.parametrize("number", ["41111111111", "411111111111", "123456789012", "1990010217", CARD, "4111111111111112", "0.411111111111"])
def test_a_number_is_judged_as_in_a_text_file(number):
    line = f"1990-01-02,17.24,{number},5".encode()
    in_text = _open_guard._findings_of_both(line) != ()
    assert (number not in shown(book({"S": f'<row>{cell(None, "1990-01-02", "d")}{cell(None, "17.24", "n")}{cell(None, number, "n")}</row>'}))) == in_text


def test_a_search_that_fails_protects_everything_and_is_not_kept(monkeypatch):
    raw = book({"S": [["A pier that nothing judged"]]})
    found = read(raw)

    def fail(*_a, **_k):
        raise RuntimeError("no")
    with monkeypatch.context() as patch:
        patch.setattr(_open_guard, "_judge_workbook", fail)
        judged = _open_guard.guard_document(raw, source_id="b.xlsx", segments=found.segments)
        assert judged.failed and judged.secrets == ((0, len(judged.joined)),)
        assert _open_guard.shown_sheet_names(judged, found.sheets) == (None,)
    judged = _open_guard.guard_document(raw, source_id="b.xlsx", segments=found.segments)
    assert not judged.failed and judged.secrets == () and _open_guard.shown_sheet_names(judged, found.sheets) == ("S",)


def test_a_judgment_is_of_exactly_one_text():
    of = lambda sheets: judge(book(sheets))
    assert of({"S": [["pier", "quay"]]}) == () != of({"S": [["pier", CARD]]}) and of({"S": [["pier", "quay"]]}) == ()
    for n in range(2 * _open_guard._KEPT_JUDGMENTS):
        of({"S": [[f"pier {n}"]]})
    assert len(_open_guard._judgments) == _open_guard._KEPT_JUDGMENTS


def test_a_judgment_is_of_one_file_and_one_extractor(monkeypatch):
    """The same text out of other bytes, or read by another extractor, is judged anew; only the very same is not."""
    made, judged = _open_guard._judge_workbook, []
    monkeypatch.setattr(_open_guard, "_judge_workbook", lambda *a: judged.append(1) or made(*a))
    monkeypatch.setattr(_open_guard, "_judgments", type(_open_guard._judgments)())
    parts = parts_of({"S": [["pier", "quay"]]})
    one, other = zipped(parts), zipped(parts, zipfile.ZIP_STORED)
    a, b = read(one), read(other)
    assert one != other and a.segments == b.segments and a.file_sha256 != b.file_sha256
    guard = lambda raw, found: _open_guard.guard_document(raw, source_id="b.xlsx", segments=found.segments)
    for raw, found, times in ((one, a, 1), (one, a, 1), (other, b, 2), (other, b, 2), (one, a, 2)):
        assert not guard(raw, found).failed and len(judged) == times
    monkeypatch.setattr(_xlsx, "LAST_ROW", _xlsx.LAST_ROW - 1)  # another spec, the same text
    again = read(one)
    assert again.segments == a.segments and again.extractor_spec_sha256 != a.extractor_spec_sha256
    guard(one, again)
    assert len(judged) == 3
    judge(one)  # the index asks for the same judgment as a delivery
    assert len(judged) == 3
    judge(one, extractor_spec_sha256="0" * 64), judge(one, file_sha256="0" * 64), judge(one, "c.xlsx")
    assert len(judged) == 6
    with pytest.raises(TypeError):  # nobody can leave out what it is a judgment of
        _open_guard.workbook_findings(a.segments, source_id="b.xlsx")


FOUND_ALONE = [CARD, "4111 1111 1111 1111", "4111\n1111 1111 1111", "4111\t1111\t1111\t1111", f"see {KEY} there", KEY, f'"{KEY}"', "a\\b " + KEY, "Bearer\nabcdefghijklmnopqrstu1", "password: tr0ub4dor",
               'password = "two\nlines"', "token\n=\nab3dEf6hIj9k", "api_key:\n  v4lue-9", "AKIAIOSFODNN7EXAMPLE", "Ab3dEf6hIj9kLmN0", "x\nAb3dEf6hIj9kLmN0", f"{BEGIN}\n{BODY}\n{END}", "deadbeefcafe12"]
CLEAN_ALONE = ["harbour crane", "Token ring", "secretary", "two\nlines of 12 and 2024-01-05", 'a "quoted" word', "C:\\pier\\7", "risk-weighted  assets", "a: b = c", "Größe\u00a0請求", "17.239999771118164", "pass"]


@pytest.mark.parametrize("at", range(len(FOUND_ALONE)))
def test_whatever_a_value_is_by_itself_it_is_in_its_cell(at):
    """Values are searched together. What is found in one read by itself is found in every place, whatever stands around it."""
    value = FOUND_ALONE[at]
    assert _open_guard._is_secret_value(value) and not any(map(_open_guard._is_secret_value, CLEAN_ALONE))
    for table in ([[value]], [[*CLEAN_ALONE, value, *CLEAN_ALONE]], [[c] for c in (*CLEAN_ALONE[:4], value, *CLEAN_ALONE[4:])]):
        raw = book({"S": table})
        found = [c for part in read(raw).segments for c in _xlsx.read_block(part.utf8_bytes).cells]
        text, hidden = shown(raw), judge(raw)
        assert json.dumps(value, ensure_ascii=False)[1:-1] not in text and hidden
        assert all(json.dumps(c, ensure_ascii=False) in text for c in CLEAN_ALONE if len(table[0]) > 1), text
        assert len(found) == sum(map(len, table))


def test_a_workbook_as_large_as_allowed_is_judged_long_before_an_opening_gives_up():
    """8 MiB of text in a process of its own: an opening waits 30 s for its text to be read and judged."""
    code = """if True:
        import random, sys, time
        from atlas import _open_guard, _xlsx
        from atlas.tests.test_xlsx import read, book, cell
        words, r = [f"{a}{b}" for a in ("har", "quay", "cra", "pi", "mo", "ledg", "ten") for b in ("bour", "side", "ne", "er", "oring", "ant", "ure")], random.Random(3)
        row = lambda n: "<row>" + "".join(cell(None, v) for v in (f"REC-{n:06d}", " ".join(r.choices(words, k=22)), f"2024-01-{n % 28 + 1:02d}", 'a "b"\\n')) + "</row>"
        raw = book({"S": "".join(map(row, range(int(sys.argv[1]))))})
        began = time.perf_counter()
        found = read(raw)
        document = _open_guard.guard_document(raw, source_id="b.xlsx", segments=found.segments)
        print(time.perf_counter() - began, len(document.joined), len(document.secrets), document.failed)
    """
    told = subprocess.run([sys.executable, "-c", code, "31500"], capture_output=True, text=True, cwd=ROOT, env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1"})
    assert told.returncode == 0, told.stderr[-2000:]
    took, size, secrets, failed = told.stdout.split()
    assert int(size) > 7 << 20 and (secrets, failed) == ("0", "False") and float(took) < 20, told.stdout


# ---------------------------------------------------------------------- memory
def test_a_large_workbook_needs_little_memory(tmp_path):
    psutil = pytest.importorskip("psutil")
    if not hasattr(psutil.Process().memory_info(), "peak_wset"):
        pytest.skip("the peak of a process is read on Windows")
    strings = [f"shared string number {n:06d}" for n in range(100_000)]
    data = "".join(f'<row>{cell(None, n, "s")}{cell(None, n)}{cell(None, n * 7)}</row>' for n in range(75_000))
    raw = zipped(parts_of({"S": data}, strings))
    (tmp_path / "b.xlsx").write_bytes(raw)
    code = ("import sys, psutil; from atlas import extract as e; raw = open(sys.argv[1], 'rb').read(); m = lambda: psutil.Process().memory_info();"
            "before = m().rss; f = e.extract_xlsx(raw); print(m().peak_wset - before, sum(len(s.utf8_bytes) for s in f.segments))")
    told = subprocess.run([sys.executable, "-c", code, str(tmp_path / "b.xlsx")], capture_output=True, text=True, cwd=ROOT, check=True).stdout
    grown, text = map(int, told.split())
    assert text > 5 << 20 and grown <= 256 << 20, (grown, text)
