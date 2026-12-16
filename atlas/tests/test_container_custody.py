"""CPU custody tests for `atlas.extract` (PDF/DOCX extractors and derived-span verification) and the
scanner's conservative stray-NUL `.txt` admission (`atlas.chunk._TextAdmissionClassifier`)."""
from dataclasses import replace as dc_replace
import hashlib
import io
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
import warnings
import zipfile
from unittest import mock

from atlas import chunk as chunk_mod
from atlas import extract
from atlas import snapshot as snap_mod
from atlas.extract import (
    ContainerExtractionError,
    DerivedSegment,
    ExtractorUnavailableError,
    SpanVerificationError,
    canonical_pointer_identity,
    docx_extractor_spec,
    extract_docx,
    extract_pdf,
    spec_sha256,
    verify_derived_span,
)

try:
    import fitz
except ImportError:  # pragma: no cover - environment dependent
    fitz = None

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def document_xml(body: str, *, decl: str = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>') -> bytes:
    return f'{decl}<w:document xmlns:w="{W_NS}"><w:body>{body}</w:body></w:document>'.encode("utf-8")


def para(*runs: str) -> str:
    return "<w:p>" + "".join(runs) + "</w:p>"


def run(text: str) -> str:
    return f'<w:r><w:t xml:space="preserve">{text}</w:t></w:r>'


def make_docx(xml: bytes, *, extra=(), compression=zipfile.ZIP_DEFLATED, doc_name=extract.DOCX_PART) -> bytes:
    buf = io.BytesIO()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # duplicate-name fixtures
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("[Content_Types].xml", b"<Types/>")
            zf.writestr(zipfile.ZipInfo(doc_name), xml, compress_type=compression)
            for name, data in extra:
                zf.writestr(name, data)
    return buf.getvalue()


def patch_central(data: bytes, name: str, offset: int, fmt: str, value: int) -> bytes:
    """Overwrite one field of the central-directory record for `name`."""
    out = bytearray(data)
    pos = out.find(b"PK\x01\x02")
    while pos != -1:
        name_len = struct.unpack_from("<H", out, pos + 28)[0]
        if out[pos + 46:pos + 46 + name_len] == name.encode():
            struct.pack_into(fmt, out, pos + offset, value)
            return bytes(out)
        pos = out.find(b"PK\x01\x02", pos + 4)
    raise AssertionError(f"central entry {name} not found")


RICH_BODY = "".join([
    para(run("Alpha café"), "<w:r><w:tab/><w:t>tabbed</w:t><w:br/><w:t>broken</w:t></w:r>"),  # 0
    # Tab stops in paragraph properties are layout, not text.
    '<w:p><w:pPr><w:tabs><w:tab w:val="left" w:pos="720"/></w:tabs></w:pPr>' + run("Beta") + "</w:p>",  # 1
    para(),  # 2 empty
    para("<w:del>" + run("gone") + "</w:del>"),  # 3 deleted-only
    para(run("keep "), "<w:ins>" + run("inserted") + "</w:ins>", "<w:del>" + run("removed") + "</w:del>"),  # 4
    "<w:tbl><w:tr><w:tc>" + para(run("cell A")) +  # 5
    "<w:tbl><w:tr><w:tc>" + para(run("nested cell")) + "</w:tc></w:tr></w:tbl>" +  # 6
    "</w:tc><w:tc>" + para(run("cell B")) + "</w:tc></w:tr></w:tbl>",  # 7
    para(run("Tail 日本")),  # 8
])
EXCLUDED_EXTRAS = (
    ("word/header1.xml", b"<hdr>HEADER</hdr>"),
    ("word/header2.xml", b"<hdr>HEADER2</hdr>"),
    ("word/footer1.xml", b"<ftr>FOOTER</ftr>"),
    ("word/comments.xml", b"<c>COMMENT</c>"),
    ("word/commentsExtended.xml", b"<c/>"),
    ("word/footnotes.xml", b"<f>FOOTNOTE</f>"),
    ("word/endnotes.xml", b"<e>ENDNOTE</e>"),
    ("word/media/image1.png", b"\x89PNG\r\n\x1a\nnot really"),
    ("word/_rels/document.xml.rels", b"<Relationships/>"),
)


def rich_docx() -> bytes:
    return make_docx(document_xml(RICH_BODY), extra=EXCLUDED_EXTRAS)


def assert_reason(test, exc_type, reason, fn, *args, **kwargs):
    with test.assertRaises(exc_type) as ctx:
        fn(*args, **kwargs)
    test.assertEqual(ctx.exception.reason, reason)


class DocxExtractTests(unittest.TestCase):
    def test_paragraph_tables_ins_del_and_excluded_parts(self):
        raw = rich_docx()
        ext = extract_docx(raw)
        self.assertEqual(ext.kind, "derived")
        self.assertEqual(ext.container, "docx")
        self.assertEqual(ext.status, "ok")
        self.assertEqual(ext.file_sha256, sha(raw))
        self.assertEqual(ext.extractor_spec_sha256, spec_sha256(docx_extractor_spec()))
        got = [(s.locator, s.utf8_bytes.decode("utf-8")) for s in ext.segments]
        self.assertEqual(got, [
            ("docx:para=0", "Alpha café\ttabbed\nbroken"),
            ("docx:para=1", "Beta"),
            ("docx:para=4", "keep inserted"),
            ("docx:para=5", "cell A"),
            ("docx:para=6", "nested cell"),
            ("docx:para=7", "cell B"),
            ("docx:para=8", "Tail 日本"),
        ])
        self.assertEqual(ext.total_paragraphs, 9)
        self.assertEqual(ext.extracted_paragraphs, 7)
        self.assertEqual(dict(ext.excluded_parts), {
            "headers": 2, "footers": 1, "comments": 2, "footnotes": 1, "endnotes": 1, "media": 1,
        })
        self.assertEqual([c for c, _ in ext.excluded_parts], list(extract.EXCLUDED_PART_CATEGORIES))
        joined = b"".join(s.utf8_bytes for s in ext.segments)
        for leaked in (b"gone", b"removed", b"HEADER", b"FOOTER", b"COMMENT", b"FOOTNOTE", b"ENDNOTE"):
            self.assertNotIn(leaked, joined)

    def test_deterministic_and_bom_accepted(self):
        raw = rich_docx()
        self.assertEqual(extract_docx(raw), extract_docx(raw))
        bom = make_docx(b"\xef\xbb\xbf" + document_xml(para(run("x"))))
        self.assertEqual([s.utf8_bytes for s in extract_docx(bom).segments], [b"x"])
        no_decl = make_docx(document_xml(para(run("y")), decl=""))
        self.assertEqual([s.utf8_bytes for s in extract_docx(no_decl).segments], [b"y"])

    def test_excluded_parts_all_zero_and_empty_container(self):
        ext = extract_docx(make_docx(document_xml(para() + para("<w:del>" + run("d") + "</w:del>"))))
        self.assertEqual(ext.status, "empty_container")
        self.assertEqual(ext.segments, ())
        self.assertEqual(ext.total_paragraphs, 2)
        self.assertEqual(dict(ext.excluded_parts), dict.fromkeys(extract.EXCLUDED_PART_CATEGORIES, 0))

    def test_spec_is_pinned(self):
        spec = docx_extractor_spec()
        self.assertEqual(spec, {
            "name": "docx_xml_v1",
            "part": "word/document.xml",
            "accepted_xml_encoding": "utf-8",
            "paragraph_numbering": "xml_order_all_w_p_including_tables",
            "tab": "\t",
            "br": "\n",
            "include_ins": True,
            "exclude_del": True,
            "excluded_parts": ["headers", "footers", "comments", "footnotes", "endnotes", "media"],
            "encoding": "utf-8",
        })
        self.assertEqual(spec_sha256(spec), sha(json.dumps(spec, sort_keys=True, separators=(",", ":")).encode()))

    def test_single_character_media_name_counted(self):
        extras = (("word/media/a", b"x"), ("word/media/", b""), ("word/media/sub/b", b"y"))
        ext = extract_docx(make_docx(document_xml(para(run("x"))), extra=extras))
        self.assertEqual(dict(ext.excluded_parts)["media"], 2)
        ext = extract_docx(make_docx(document_xml(para(run("x"))), extra=(("word/media/a", b"x"),)))
        self.assertEqual(dict(ext.excluded_parts)["media"], 1)

    def test_archive_rejections(self):
        xml = document_xml(para(run("x")))
        assert_reason(self, ContainerExtractionError, "corrupt_docx", extract_docx, b"not a zip")
        assert_reason(self, ContainerExtractionError, "corrupt_docx", extract_docx,
                      make_docx(xml, doc_name="word/other.xml"))
        dup = make_docx(xml, extra=((extract.DOCX_PART, xml),))
        assert_reason(self, ContainerExtractionError, "corrupt_docx", extract_docx, dup)
        dup_case = make_docx(xml, extra=(("Word/Document.xml", xml),))
        assert_reason(self, ContainerExtractionError, "corrupt_docx", extract_docx, dup_case)
        encrypted = patch_central(make_docx(xml), extract.DOCX_PART, 8, "<H", 0x1)
        assert_reason(self, ContainerExtractionError, "encrypted_docx", extract_docx, encrypted)
        bz = make_docx(xml, compression=zipfile.ZIP_BZIP2)
        assert_reason(self, ContainerExtractionError, "unsupported_docx", extract_docx, bz)
        many = make_docx(xml, extra=tuple((f"x/{i}", b"") for i in range(extract.MAX_ZIP_ENTRIES)))
        assert_reason(self, ContainerExtractionError, "resource_limit_docx", extract_docx, many)
        with mock.patch.object(extract, "MAX_CONTAINER_BYTES", 64):
            assert_reason(self, ContainerExtractionError, "resource_limit_docx", extract_docx, make_docx(xml))

    def test_crc_and_size_mismatch_rejected(self):
        raw = make_docx(document_xml(para(run("integrity"))))
        info = zipfile.ZipFile(io.BytesIO(raw)).getinfo(extract.DOCX_PART)
        bad_crc = patch_central(raw, extract.DOCX_PART, 16, "<I", info.CRC ^ 0xFFFFFFFF)
        assert_reason(self, ContainerExtractionError, "corrupt_docx", extract_docx, bad_crc)
        for size in (info.file_size + 7, info.file_size - 7):
            forged = patch_central(raw, extract.DOCX_PART, 24, "<I", size)
            assert_reason(self, ContainerExtractionError, "corrupt_docx", extract_docx, forged)

    def test_decompression_bomb_rejected(self):
        filler = b"<w:p/>" * ((extract.MAX_XML_BYTES // 6) + 16)
        bomb_xml = document_xml("").replace(b"<w:body></w:body>", b"<w:body>" + filler + b"</w:body>")
        bomb = make_docx(bomb_xml)
        self.assertLess(len(bomb), extract.MAX_CONTAINER_BYTES // 100)
        assert_reason(self, ContainerExtractionError, "resource_limit_docx", extract_docx, bomb)
        # Forged small declared size: the stream stops at the declared size and fails the CRC.
        forged = patch_central(bomb, extract.DOCX_PART, 24, "<I", 4096)
        assert_reason(self, ContainerExtractionError, "corrupt_docx", extract_docx, forged)

    def test_explicit_post_read_checks_independent_of_zipfile(self):
        """The stream cap, size equality, and CRC32 checks hold even if the ZIP reader lies."""
        xml = document_xml(para(run("independent")))
        raw = make_docx(xml)
        real_open = zipfile.ZipFile.open

        def check(payload, detail, max_xml_bytes=extract.MAX_XML_BYTES):
            def fake_open(zf, name, *a, **k):
                target = name.filename if isinstance(name, zipfile.ZipInfo) else name
                return io.BytesIO(payload) if target == extract.DOCX_PART else real_open(zf, name, *a, **k)

            with mock.patch.object(extract.zipfile.ZipFile, "open", fake_open), \
                    mock.patch.object(extract, "MAX_XML_BYTES", max_xml_bytes):
                with self.assertRaises(ContainerExtractionError) as ctx:
                    extract_docx(raw)
            self.assertIn(detail, str(ctx.exception))
            return ctx.exception.reason

        cap = len(xml) + 10
        self.assertEqual(check(b"x" * (cap + 500), "streamed XML exceeds", cap), "resource_limit_docx")
        self.assertEqual(check(xml[:-1], "size does not match"), "corrupt_docx")
        tampered = xml.replace(b"independent", b"INDEPENDENT")
        self.assertEqual(len(tampered), len(xml))
        self.assertEqual(check(tampered, "CRC32 does not match"), "corrupt_docx")

    def test_layout_tab_in_nested_textbox_paragraph_is_not_text(self):
        body = ('<w:p><w:r><w:txbxContent><w:p><w:pPr><w:tabs><w:tab w:val="left"/></w:tabs></w:pPr>'
                + run("x") + "</w:p></w:txbxContent>" + "<w:t>outer</w:t></w:r></w:p>")
        got = [(s.locator, s.utf8_bytes) for s in extract_docx(make_docx(document_xml(body))).segments]
        self.assertEqual(got, [("docx:para=0", b"outer"), ("docx:para=1", b"x")])

    def test_part_name_must_match_exactly(self):
        raw = make_docx(document_xml(para(run("x"))), doc_name="Word/Document.xml")
        assert_reason(self, ContainerExtractionError, "corrupt_docx", extract_docx, raw)

    def test_encoding_rejections(self):
        utf16 = document_xml(para(run("x")), decl='<?xml version="1.0" encoding="UTF-16"?>').decode().encode("utf-16")
        assert_reason(self, ContainerExtractionError, "unsupported_encoding_docx", extract_docx, make_docx(utf16))
        latin = document_xml(para(run("café")), decl='<?xml version="1.0" encoding="ISO-8859-1"?>')
        latin = latin.decode().encode("latin-1")
        assert_reason(self, ContainerExtractionError, "unsupported_encoding_docx", extract_docx, make_docx(latin))
        declared_only = document_xml(para(run("ascii")), decl='<?xml version="1.0" encoding="windows-1252"?>')
        assert_reason(self, ContainerExtractionError, "unsupported_encoding_docx", extract_docx,
                      make_docx(declared_only))
        invalid = document_xml(para(run("x"))).replace(b">x<", b">\xff\xfe<")
        assert_reason(self, ContainerExtractionError, "unsupported_encoding_docx", extract_docx, make_docx(invalid))
        nul = document_xml(para(run("x"))).replace(b">x<", b">x\x00<")
        assert_reason(self, ContainerExtractionError, "unsupported_encoding_docx", extract_docx, make_docx(nul))
        double_bom = b"\xef\xbb\xbf" * 2 + document_xml(para(run("x")), decl='<?xml version="1.0" encoding="latin-1"?>')
        assert_reason(self, ContainerExtractionError, "unsupported_encoding_docx", extract_docx, make_docx(double_bom))

    def test_bomless_utf16_rejected_even_with_dtd(self):
        """ASCII-only BOM-less UTF-16 is valid UTF-8 byte-wise; it must never reach expat's autodetection."""
        dtd = '<!DOCTYPE w:document [<!ENTITY e "boom">]>'
        for codec in ("utf-16-le", "utf-16-be"):
            for decl in ('<?xml version="1.0" encoding="UTF-16"?>', ""):
                for prolog, body in (("", para(run("x"))), (dtd, para(run("&e;")))):
                    xml = document_xml(body, decl=decl + prolog).decode("ascii").encode(codec)
                    self.assertFalse(xml.startswith((b"\xff\xfe", b"\xfe\xff")))
                    xml.decode("utf-8")  # the hole: these bytes are valid UTF-8
                    with self.subTest(codec=codec, decl=bool(decl), dtd=bool(prolog)):
                        assert_reason(self, ContainerExtractionError, "unsupported_encoding_docx",
                                      extract_docx, make_docx(xml))

    def test_parser_only_sees_validated_text(self):
        fed = []
        real = extract.ET.XMLPullParser

        class Recording(real):
            def feed(self, data):
                fed.append(data)
                return super().feed(data)

        raw = make_docx(b"\xef\xbb\xbf" + document_xml(para(run("café"))))
        with mock.patch.object(extract.ET, "XMLPullParser", Recording):
            ext = extract_docx(raw)
        self.assertEqual([s.utf8_bytes for s in ext.segments], ["café".encode()])
        self.assertTrue(fed and all(isinstance(chunk, str) for chunk in fed))
        self.assertFalse("".join(fed).startswith("﻿"))

    def test_unsafe_xml_rejected(self):
        for injected in ('<!DOCTYPE w:document [<!ENTITY e "boom">]>', "<!doctype html>",
                         '<!ENTITY lol "lol">'):
            xml = document_xml(para(run("x")), decl='<?xml version="1.0" encoding="UTF-8"?>' + injected)
            assert_reason(self, ContainerExtractionError, "unsafe_xml_docx", extract_docx, make_docx(xml))

    def test_depth_limit(self):
        # w:document(1) > w:body(2) > w:p(3) > w:r(4) > w:t(5); pad with nested w:sdt to reach the limit.
        def nested(levels):
            return "<w:sdt>" * levels + para(run("deep")) + "</w:sdt>" * levels

        ok = make_docx(document_xml(nested(extract.MAX_XML_DEPTH - 5)))
        self.assertEqual([s.utf8_bytes for s in extract_docx(ok).segments], [b"deep"])
        too_deep = make_docx(document_xml(nested(extract.MAX_XML_DEPTH - 4)))
        assert_reason(self, ContainerExtractionError, "resource_limit_docx", extract_docx, too_deep)

    def test_malformed_and_unclosed_rejected(self):
        unclosed = document_xml(para(run("x"))).replace(b"</w:body></w:document>", b"")
        assert_reason(self, ContainerExtractionError, "corrupt_docx", extract_docx, make_docx(unclosed))
        mismatched = document_xml("<w:p><w:r><w:t>x</w:r></w:t></w:p>")
        assert_reason(self, ContainerExtractionError, "corrupt_docx", extract_docx, make_docx(mismatched))
        undefined_entity = document_xml(para(run("&undefined;")))
        assert_reason(self, ContainerExtractionError, "corrupt_docx", extract_docx, make_docx(undefined_entity))

    def test_extracted_bytes_limit(self):
        raw = make_docx(document_xml(para(run("a" * 64)) + para(run("b" * 64))))
        with mock.patch.object(extract, "MAX_EXTRACTED_BYTES", 100):
            assert_reason(self, ContainerExtractionError, "resource_limit_docx", extract_docx, raw)
        with mock.patch.object(extract, "MAX_EXTRACTED_BYTES", 128):
            self.assertEqual(len(extract_docx(raw).segments), 2)


@unittest.skipIf(fitz is None, "PyMuPDF not installed")
class PdfExtractTests(unittest.TestCase):
    @staticmethod
    def pdf(pages, **save):
        doc = fitz.open()
        for content in pages:
            page = doc.new_page()
            if content == "IMAGE":
                pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 8, 8), False)
                pix.clear_with(200)
                page.insert_image(fitz.Rect(50, 50, 150, 150), pixmap=pix)
            elif content:
                page.insert_text((72, 72), content)
        data = doc.tobytes(**save)
        doc.close()
        return data

    def test_spec_pins_structured_version(self):
        spec = extract.pdf_extractor_spec()
        self.assertEqual(spec["name"], "pymupdf_text_v1")
        self.assertEqual(spec["fitz_version"], list(fitz.version))
        self.assertEqual(spec["flags"], 18)
        self.assertEqual(spec["sort"], True)
        self.assertEqual((spec["page_order"], spec["line_ending"], spec["encoding"]), ("0..N-1", "lf", "utf-8"))

    def test_multipage_roundtrip_and_uncovered(self):
        raw = self.pdf(["First page café", "", "Third\npage"])
        ext = extract_pdf(raw)
        self.assertEqual(ext, extract_pdf(raw))
        self.assertEqual((ext.kind, ext.container, ext.status), ("derived", "pdf", "ok"))
        self.assertEqual(ext.file_sha256, sha(raw))
        self.assertEqual(ext.extractor_spec_sha256, spec_sha256(extract.pdf_extractor_spec()))
        self.assertEqual([s.locator for s in ext.segments], ["pdf:page=0", "pdf:page=2"])
        self.assertIn("First page café", ext.segments[0].utf8_bytes.decode("utf-8"))
        self.assertEqual((ext.total_pages, ext.extracted_pages, ext.uncovered_pages), (3, 2, 1))
        for seg in ext.segments:
            self.assertNotIn(b"\r", seg.utf8_bytes)
        seg = ext.segments[0].utf8_bytes
        start = seg.index("café".encode())
        end = start + len("café".encode())
        span = verify_derived_span(raw, file_sha256=sha(raw), extractor_spec_sha256=ext.extractor_spec_sha256,
                                   locator="pdf:page=0", utf8_start=start, utf8_end=end,
                                   derived_span_sha256=sha(seg[start:end]))
        self.assertEqual(span, "café".encode())

    def test_image_only_pdf_is_uncovered_without_ocr(self):
        ext = extract_pdf(self.pdf(["IMAGE", "IMAGE"]))
        self.assertEqual(ext.status, "empty_container")
        self.assertEqual(ext.segments, ())
        self.assertEqual((ext.total_pages, ext.extracted_pages, ext.uncovered_pages), (2, 0, 2))

    def test_owner_and_user_password_aes256_rejected(self):
        base = ["secret text"]
        owner_only = self.pdf(base, encryption=fitz.PDF_ENCRYPT_AES_256, owner_pw="owner", permissions=0)
        user_pw = self.pdf(base, encryption=fitz.PDF_ENCRYPT_AES_256, owner_pw="owner", user_pw="user")
        assert_reason(self, ContainerExtractionError, "encrypted_pdf", extract_pdf, owner_only)
        assert_reason(self, ContainerExtractionError, "encrypted_pdf", extract_pdf, user_pw)

    def test_corrupt_and_truncated_rejected(self):
        raw = self.pdf(["Some text", "More text"])
        assert_reason(self, ContainerExtractionError, "corrupt_pdf", extract_pdf, raw[: len(raw) // 2])
        assert_reason(self, ContainerExtractionError, "corrupt_pdf", extract_pdf, raw.replace(b"xref", b"xxxx"))
        assert_reason(self, ContainerExtractionError, "corrupt_pdf", extract_pdf, b"definitely not a pdf")

    def test_page_and_output_limits(self):
        assert_reason(self, ContainerExtractionError, "resource_limit_pdf", extract_pdf,
                      self.pdf([""] * (extract.MAX_PAGES + 1)))
        raw = self.pdf(["a" * 40, "b" * 40])
        with mock.patch.object(extract, "MAX_PAGE_BYTES", 16):
            assert_reason(self, ContainerExtractionError, "resource_limit_pdf", extract_pdf, raw)
        with mock.patch.object(extract, "MAX_EXTRACTED_BYTES", 60):
            assert_reason(self, ContainerExtractionError, "resource_limit_pdf", extract_pdf, raw)
        with mock.patch.object(extract, "MAX_CONTAINER_BYTES", 64):
            assert_reason(self, ContainerExtractionError, "resource_limit_pdf", extract_pdf, raw)


class MissingBackendTests(unittest.TestCase):
    def test_missing_fitz_is_unavailable(self):
        with mock.patch.dict(sys.modules, {"fitz": None}):
            with self.assertRaises(ExtractorUnavailableError):
                extract_pdf(b"%PDF-1.7")
            with self.assertRaises(ExtractorUnavailableError):
                extract.pdf_extractor_spec()
            # DOCX verification never depends on the PDF backend.
            raw = make_docx(document_xml(para(run("ok"))))
            ext = extract_docx(raw)
            self.assertEqual(verify_derived_span(
                raw, file_sha256=sha(raw), extractor_spec_sha256=ext.extractor_spec_sha256,
                locator="docx:para=0", utf8_start=0, utf8_end=2, derived_span_sha256=sha(b"ok")), b"ok")

    def test_docx_spec_drift_detected_without_fitz(self):
        raw = make_docx(document_xml(para(run("ok"))))
        drifted = spec_sha256({**docx_extractor_spec(), "br": "\r\n"})
        args = dict(file_sha256=sha(raw), extractor_spec_sha256=drifted, locator="docx:para=0",
                    utf8_start=0, utf8_end=2, derived_span_sha256=sha(b"ok"))
        with mock.patch.dict(sys.modules, {"fitz": None}):
            assert_reason(self, SpanVerificationError, "extractor_spec_mismatch", verify_derived_span, raw, **args)
            assert_reason(self, SpanVerificationError, "unknown_locator", verify_derived_span, raw,
                          **{**args, "locator": "xlsx:sheet=0"})
            # Only `pdf:` locators need the PDF backend.
            with self.assertRaises(ExtractorUnavailableError):
                verify_derived_span(raw, **{**args, "locator": "pdf:page=0"})


class _FakePage:
    def __init__(self, doc):
        self.doc = doc

    def get_text(self, *args, **kwargs):
        self.doc.get_text_calls += 1
        if self.doc.repair_on_get_text:
            self.doc.is_repaired = True  # MuPDF repairs lazily while loading page content
        return "late text"


class _FakeDoc:
    is_encrypted = False
    needs_pass = False
    metadata: dict = {}
    page_count = 1

    def __init__(self, repair_on_get_text):
        self.repair_on_get_text = repair_on_get_text
        self.is_repaired = False
        self.get_text_calls = 0
        self.closed = False

    def load_page(self, p):
        return _FakePage(self)

    def close(self):
        self.closed = True


class LateRepairPdfTests(unittest.TestCase):
    def run_fake(self, repair_on_get_text):
        doc = _FakeDoc(repair_on_get_text)
        fake_fitz = mock.Mock(TEXT_DEHYPHENATE=16, TEXT_PRESERVE_WHITESPACE=2, version=("0", "0", None))
        fake_fitz.open.return_value = doc
        with mock.patch.dict(sys.modules, {"fitz": fake_fitz}):
            try:
                return doc, extract_pdf(b"%PDF-fake"), None
            except ContainerExtractionError as exc:
                return doc, None, exc

    def test_repair_after_get_text_rejected(self):
        control_doc, ext, err = self.run_fake(False)
        self.assertIsNone(err)
        self.assertEqual([s.utf8_bytes for s in ext.segments], [b"late text"])
        self.assertTrue(control_doc.closed)
        doc, ext, err = self.run_fake(True)
        self.assertIsNone(ext)
        self.assertEqual(err.reason, "corrupt_pdf")
        self.assertIn("required repair", str(err))
        self.assertEqual(doc.get_text_calls, 1)
        self.assertTrue(doc.closed)


class VerifyDerivedSpanTests(unittest.TestCase):
    def setUp(self):
        self.raw = make_docx(document_xml(para(run("naïve 日本 text")) + para(run("second"))))
        self.ext = extract_docx(self.raw)
        self.seg = self.ext.segments[0].utf8_bytes
        self.start = self.seg.index("日本".encode())
        self.end = self.start + len("日本".encode())
        self.good = dict(
            file_sha256=sha(self.raw), extractor_spec_sha256=self.ext.extractor_spec_sha256,
            locator="docx:para=0", utf8_start=self.start, utf8_end=self.end,
            derived_span_sha256=sha(self.seg[self.start:self.end]),
        )

    def verify(self, raw=None, **overrides):
        return verify_derived_span(self.raw if raw is None else raw, **{**self.good, **overrides})

    def rejects(self, reason, raw=None, **overrides):
        assert_reason(self, SpanVerificationError, reason, self.verify, raw, **overrides)

    def test_valid_span(self):
        self.assertEqual(self.verify(), "日本".encode())
        self.assertEqual(self.verify(bytearray(self.raw)), "日本".encode())
        whole = self.ext.segments[1].utf8_bytes
        self.assertEqual(self.verify(locator="docx:para=1", utf8_start=0, utf8_end=len(whole),
                                     derived_span_sha256=sha(whole)), b"second")

    def test_file_sha256_mismatch(self):
        self.rejects("file_sha256_mismatch", file_sha256="0" * 64)
        self.rejects("file_sha256_mismatch", raw=self.raw + b"\0")
        self.rejects("file_sha256_mismatch", file_sha256=None)

    def test_extractor_spec_drift(self):
        drifted = {**docx_extractor_spec(), "tab": "    "}
        self.rejects("extractor_spec_mismatch", extractor_spec_sha256=spec_sha256(drifted))
        self.rejects("extractor_spec_mismatch", extractor_spec_sha256="f" * 64)
        self.rejects("extractor_spec_mismatch", extractor_spec_sha256=None)

    def test_extraction_failure(self):
        bad = b"PK\x03\x04 truncated"
        self.rejects("extraction_failed", raw=bad, file_sha256=sha(bad))
        unsafe = make_docx(document_xml(para(run("x")), decl="<!DOCTYPE x>"))
        self.rejects("extraction_failed", raw=unsafe, file_sha256=sha(unsafe))

    def test_locator_missing_and_duplicate(self):
        self.rejects("locator_missing", locator="docx:para=9")
        self.rejects("locator_missing", locator="docx:page=0")
        for bad in (0, None, "", "DOCX:para=0", "xlsx:sheet=0", "para=0"):
            self.rejects("unknown_locator", locator=bad)
        # A `pdf:` locator is checked against the PDF spec, never the DOCX one.
        fake_pdf_spec = {"name": "pymupdf_text_v1", "fitz_version": ["test"]}
        with mock.patch.object(extract, "pdf_extractor_spec", return_value=fake_pdf_spec):
            self.rejects("extractor_spec_mismatch", locator="pdf:page=0")
        dup = self.ext.__class__(**{
            **{f: getattr(self.ext, f) for f in self.ext.__dataclass_fields__},
            "segments": (DerivedSegment("docx:para=0", self.seg), DerivedSegment("docx:para=0", self.seg)),
        })
        with mock.patch.object(extract, "extract_docx", return_value=dup):
            self.rejects("locator_duplicate")

    def test_offset_types_on_both_endpoints(self):
        for bad in (True, False, float(self.start), str(self.start), None):
            self.rejects("offset_type", utf8_start=bad)
        for bad in (True, float(self.end), str(self.end), None):
            self.rejects("offset_type", utf8_end=bad)

    def test_offset_ranges_on_both_endpoints(self):
        n = len(self.seg)
        for start, end in ((-1, self.end), (self.start, self.start), (self.end, self.start),
                           (0, n + 1), (n, n + 1), (n + 5, n + 6), (0, 0)):
            self.rejects("offset_range", utf8_start=start, utf8_end=end)

    def test_split_multibyte_boundary(self):
        self.rejects("utf8_boundary", utf8_start=self.start + 1)
        self.rejects("utf8_boundary", utf8_end=self.end - 1)
        i = self.seg.index("ï".encode())
        self.rejects("utf8_boundary", utf8_start=0, utf8_end=i + 1)

    def test_derived_span_sha256_mismatch(self):
        self.rejects("derived_span_sha256_mismatch", derived_span_sha256=sha(b"other"))
        self.rejects("derived_span_sha256_mismatch", derived_span_sha256=sha(self.seg[self.start:self.end]).upper())


class CanonicalPointerIdentityTests(unittest.TestCase):
    RAW = {"kind": "raw", "source_id": "docs/a.txt", "file_sha256": "e" * 64, "epoch_id": 1, "data_version": 3,
           "byte_start": 0, "byte_end": 10, "span_sha256": "a" * 64}
    DERIVED = {"kind": "derived", "source_id": "docs/b.pdf", "epoch_id": 1, "data_version": 3,
               "file_sha256": "b" * 64, "extractor_spec_sha256": "c" * 64, "locator": "pdf:page=2",
               "utf8_start": 4, "utf8_end": 9, "derived_span_sha256": "d" * 64}

    def test_sorted_compact_and_order_independent(self):
        for pointer in (self.RAW, self.DERIVED):
            ident = canonical_pointer_identity(pointer)
            self.assertEqual(ident, json.dumps(pointer, sort_keys=True, separators=(",", ":")).encode())
            self.assertEqual(ident, canonical_pointer_identity(dict(reversed(list(pointer.items())))))
        self.assertNotEqual(canonical_pointer_identity(self.RAW), canonical_pointer_identity(self.DERIVED))

    def test_exact_salon_r5_field_sets(self):
        raw_keys = json.loads(canonical_pointer_identity(self.RAW)).keys()
        self.assertEqual(set(raw_keys), {"kind", "source_id", "file_sha256", "epoch_id", "data_version",
                                         "byte_start", "byte_end", "span_sha256"})
        derived_keys = json.loads(canonical_pointer_identity(self.DERIVED)).keys()
        self.assertEqual(set(derived_keys), {"kind", "source_id", "epoch_id", "data_version", "file_sha256",
                                             "extractor_spec_sha256", "locator", "utf8_start", "utf8_end",
                                             "derived_span_sha256"})

    def test_strict_rejections(self):
        legacy_raw = {"kind": "raw", "source_id": "docs/a.txt", "epoch_id": 1, "data_version": 3,
                      "byte_start": 0, "byte_end": 10, "sha256": "a" * 64}
        bad = [
            legacy_raw,
            {**self.RAW, "kind": "other"},
            {k: v for k, v in self.RAW.items() if k != "span_sha256"},
            {k: v for k, v in self.RAW.items() if k != "file_sha256"},
            {**{k: v for k, v in self.RAW.items() if k != "span_sha256"}, "sha256": "a" * 64},
            {**self.RAW, "extra": 1},
            {**self.RAW, "locator": "pdf:page=0"},
            {**self.RAW, "byte_start": True},
            {**self.RAW, "epoch_id": 1.0},
            {**self.RAW, "byte_end": 0},
            {**self.RAW, "span_sha256": "A" * 64},
            {**self.RAW, "file_sha256": "e" * 63},
            {**self.RAW, "source_id": ""},
            {**self.DERIVED, "utf8_end": False},
            {**self.DERIVED, "utf8_start": 9},
            {**self.DERIVED, "locator": ""},
            {**self.DERIVED, "file_sha256": "b" * 63},
            {k: v for k, v in self.DERIVED.items() if k != "derived_span_sha256"},
        ]
        for pointer in bad:
            with self.assertRaises(ValueError, msg=pointer):
                canonical_pointer_identity(pointer)
        with self.assertRaises(ValueError):
            canonical_pointer_identity([("kind", "raw")])


def _prose(n: int) -> bytes:
    return (b"stray nul ledger reconciliation walrus line\n" * (n // 44 + 1))[:n]


def _with_nuls(n: int, positions) -> bytes:
    buf = bytearray(_prose(n))
    for p in positions:
        buf[p] = 0
    return bytes(buf)


_TEXT, _BINARY, _OVERSIZED = chunk_mod._TEXT, chunk_mod._BINARY, chunk_mod._OVERSIZED
_CHUNK_SIZES = (1, 2, 7, 16, 4096, 65536)
_BIG_CAP = 1 << 20


def _fed(data: bytes, is_txt: bool, cap: int, step: int) -> object:
    cls = chunk_mod._TextAdmissionClassifier(is_txt, cap)
    for i in range(0, len(data), step):
        verdict = cls.feed(data[i:i + step])
        if verdict is not _TEXT:
            return verdict
    return cls.eof()


def _streamed(data: bytes, is_txt: bool, cap: int, step: int) -> object:
    with mock.patch.object(chunk_mod, "_STREAM_CHUNK", step):
        out = chunk_mod._stream_digest(io.BytesIO(data), cap, is_txt=is_txt)
    return _TEXT if isinstance(out, tuple) else out


# (name, bytes, is_txt, expected verdict at a large cap)
_CASES = (
    ("one_stray_nul", _with_nuls(400, [100]), True, _TEXT),
    ("two_isolated_nuls", _with_nuls(1000, [100, 700]), True, _TEXT),
    ("multibyte_around_nul", ("café\x00über " + "x" * 400).encode(), True, _TEXT),
    ("nul_beyond_4k", _with_nuls(6000, [5000]), True, _TEXT),
    ("nuls_64_at_cap", _with_nuls(12800, range(100, 12800, 200)), True, _TEXT),
    ("nuls_65_over_cap", _with_nuls(13000, range(100, 13000, 200)), True, _BINARY),
    ("density_at_0p5pct", _with_nuls(400, [10, 300]), True, _TEXT),
    ("density_over_0p5pct", _with_nuls(399, [10, 300]), True, _BINARY),
    ("three_in_window_then_far", _with_nuls(800, [100, 102, 104, 116]), True, _TEXT),
    ("four_in_16b_window", _with_nuls(800, [100, 102, 104, 115]), True, _BINARY),
    ("nul_pair", _with_nuls(1000, [500, 501]), True, _BINARY),
    ("ctrl_density", _with_nuls(400, [10]).replace(b"walrus", b"walr\x01\x02\x03", 1), True, _BINARY),
    ("invalid_utf8_before_nul", b"ok \xff " + _with_nuls(1000, [300]), True, _BINARY),
    ("incomplete_utf8_at_eof", _with_nuls(1000, [300]) + b"\xc3", True, _BINARY),
    ("utf16le_bom", b"\xff\xfe" + ("plain ascii text " * 30).encode("utf-16-le"), True, _BINARY),
    ("utf16be_bom", b"\xfe\xff" + ("plain ascii text " * 30).encode("utf-16-be"), True, _BINARY),
    ("utf16le_bomless", ("plain ascii text " * 30).encode("utf-16-le"), True, _BINARY),
    ("utf16be_bomless", ("plain ascii text " * 30).encode("utf-16-be"), True, _BINARY),
    ("utf16le_two_chars", "ab".encode("utf-16-le"), True, _BINARY),
    ("utf32_bom", b"\xff\xfe\x00\x00" + "plain ascii".encode("utf-32-le"), True, _BINARY),
    ("pdf_magic_one_nul", b"%PDF-1.7\n" + _with_nuls(1000, [500]), True, _BINARY),
    ("dense_nuls", b"\x00" * 512, True, _BINARY),
    ("binary_blob", bytes(range(256)) * 4, True, _BINARY),
    ("zero_nul_invalid_utf8_legacy", b"\xff\xfe legacy latin-1 caf\xe9\n", True, _TEXT),
    ("zero_nul_pdf_head_legacy", b"%PDF- not really a pdf\n", True, _TEXT),
    ("md_one_nul_head", _with_nuls(400, [100]), False, _BINARY),
    ("md_nul_beyond_4k_legacy", _with_nuls(6000, [5000]), False, _TEXT),
)


class StrayNulTxtAdmissionTests(unittest.TestCase):
    def test_verdicts_and_streaming_full_read_parity_across_chunk_sizes(self):
        for name, data, is_txt, want in _CASES:
            for step in _CHUNK_SIZES:
                with self.subTest(case=name, step=step):
                    self.assertIs(_fed(data, is_txt, _BIG_CAP, step), want)
                    self.assertIs(_streamed(data, is_txt, _BIG_CAP, step), want)
            with self.subTest(case=name, path="full_read"):
                self.assertIs(chunk_mod._classify_bytes(data, is_txt=is_txt, max_file_bytes=_BIG_CAP), want)

    def test_scanner_paths_agree(self):
        """Full read, streamed-unchanged and streamed-changed scans all reach the same verdict."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            names = {}
            for name, data, is_txt, _ in _CASES:
                names[name] = f"{name}.{'TXT' if name.endswith('_legacy') and is_txt else 'txt' if is_txt else 'md'}"
                (root / names[name]).write_bytes(data)
            full = chunk_mod.scan_directory_sources(str(root))
            same = chunk_mod.scan_directory_sources(
                str(root), skip_unchanged_sha256={names[n]: sha(d) for n, d, _, _ in _CASES})
            changed = chunk_mod.scan_directory_sources(
                str(root), skip_unchanged_sha256={names[n]: "0" * 64 for n, *_ in _CASES})
            for name, data, _, want in _CASES:
                sid = names[name]
                with self.subTest(case=name):
                    if want is _TEXT:
                        self.assertEqual(dict(full.sources)[sid], data)  # raw bytes, never mutated
                        self.assertIn(sid, same.unchanged)
                        self.assertEqual(dict(changed.sources)[sid], data)
                    else:
                        for scan in (full, same, changed):
                            self.assertIn(sid, scan.excluded)

    def test_binary_before_oversized_precedence_across_block_sizes(self):
        cap = 256
        cases = (
            ("pair_inside_cap", _with_nuls(300, [10, 11]), _BINARY),
            ("pair_ending_at_cap_edge", _with_nuls(300, [254, 255]), _BINARY),
            ("pair_straddling_cap", _with_nuls(300, [255, 256]), _OVERSIZED),
            ("pair_beyond_cap", _with_nuls(300, [280, 281]), _OVERSIZED),
            ("utf16_inside_cap", ("plain ascii text " * 20).encode("utf-16-le"), _BINARY),
            ("stray_nul_oversized", _with_nuls(300, [100]), _OVERSIZED),
            ("clean_oversized", _prose(300), _OVERSIZED),
        )
        for name, data, want in cases:
            for step in _CHUNK_SIZES:
                with self.subTest(case=name, step=step):
                    self.assertIs(_fed(data, True, cap, step), want)
                    self.assertIs(_streamed(data, True, cap, step), want)
            with self.subTest(case=name, path="full_read_cap_plus_one"):  # what the scanner reads
                self.assertIs(chunk_mod._classify_bytes(data[:cap + 1], is_txt=True, max_file_bytes=cap), want)
        self.assertIs(_streamed(b"ab\x00" + b"a" * 300, False, cap, 65536), _BINARY)  # legacy non-.txt

    def test_raw_span_custody_and_clean_index_text(self):
        data = _with_nuls(3000, [1500, 2200])
        units = chunk_mod.chunk_bytes("notes.txt", data)
        self.assertGreater(len(units), 1)
        hit = [u for u in units if b"\x00" in data[u.byte_start:u.byte_end]]
        self.assertTrue(hit)  # non-vacuous: a unit spans a raw NUL
        for u in units:
            span = data[u.byte_start:u.byte_end]
            self.assertEqual(u.sha256, sha(span))  # pointer bound to the exact raw bytes (NUL included)
            self.assertNotIn("\x00", u.text)
            self.assertEqual(u.text, span.decode("utf-8").replace("\x00", " "))  # 1-for-1, no offset shift
        self.assertEqual(dc_replace(hit[0], text="a\x00b").text, "a b")
        self.assertEqual(chunk_mod.tokenize_generic("alpha\x00beta"), chunk_mod.tokenize_generic("alpha beta"))

    def test_redacted_units_clean_and_provenance_on_raw_bytes(self):
        secret = b'api_key = "ab3d4ef6ghij7k8l9m0n"\n'
        for name, data in (("clean", _with_nuls(1200, [600])),
                           ("secret", _with_nuls(600, [100]) + secret + _with_nuls(600, [300]))):
            with self.subTest(text=name):
                units = chunk_mod.chunk_bytes("notes.txt", data)
                _, intervals = chunk_mod.redact_source_bytes_v3(data)
                self.assertEqual(bool(intervals), name == "secret")  # non-vacuous redaction premise
                clean = snap_mod._sanitized_units(units, data, chunk_mod.TOKENIZER_VERSION_V3)
                for raw_u, u in zip(units, clean):
                    self.assertNotIn("\x00", u.text)
                    self.assertEqual((u.byte_start, u.byte_end, u.sha256), (raw_u.byte_start, raw_u.byte_end,
                                                                            sha(data[u.byte_start:u.byte_end])))
                if name == "secret":
                    self.assertFalse([u for u in clean if "ab3d4ef6ghij7k8l9m0n" in u.text])
                if name == "secret":
                    def index_view(raw: bytes) -> tuple[str, list[str]]:
                        us = snap_mod._sanitized_units(chunk_mod.chunk_bytes("notes.txt", raw), raw,
                                                       chunk_mod.TOKENIZER_VERSION_V3)
                        text = "".join(u.text for u in us)
                        return text, chunk_mod.tokenize_generic(text, version=chunk_mod.TOKENIZER_VERSION_V3)

                    for lit in (b'token = ab3d4ef6\x00hij7k8l9m0n\n', b'api_key = "zz9y8x7w6\x00v5u4t3s2r1"\n',
                                b'token = zz9y8x7w6\x00v5u4t3s2r1\n'):
                        nul_secret = _with_nuls(600, [100]) + b"\n" + lit + _prose(600)
                        # A NUL splitting a credential is redacted and indexed exactly like a space there.
                        self.assertEqual(index_view(nul_secret), index_view(nul_secret.replace(b"\x00", b" ")), lit)
                    text, toks = index_view(_with_nuls(600, [100]) + b'\ntoken = ab3d4ef6\x00hij7k8l9m0n\n')
                    for frag in ("ab3d4ef6", "hij7k8l9m0n"):  # a recognised assignment drops both halves
                        self.assertNotIn(frag, text)
                        self.assertFalse([t for t in toks if frag in t.lower()])
                # Line provenance hashes the RAW bytes: the stray NUL is still a real edit there.
                self.assertNotEqual(snap_mod._redacted_line_hashes(data),
                                    snap_mod._redacted_line_hashes(data.replace(b"\x00", b" ")))


if __name__ == "__main__":
    unittest.main()
