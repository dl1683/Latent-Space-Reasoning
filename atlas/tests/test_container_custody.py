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
            "policy_version": 2,
            "max_container_bytes": extract.MAX_CONTAINER_BYTES,
            "max_zip_entries": extract.MAX_ZIP_ENTRIES,
            "max_xml_bytes": extract.MAX_XML_BYTES,
            "max_xml_depth": extract.MAX_XML_DEPTH,
            "max_extracted_bytes": extract.MAX_EXTRACTED_BYTES,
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
        self.assertEqual(
            (spec["policy_version"], spec["max_container_bytes"], spec["max_pages"], spec["max_page_bytes"],
             spec["max_extracted_bytes"]),
            (2, extract.MAX_CONTAINER_BYTES, extract.MAX_PAGES, extract.MAX_PAGE_BYTES, extract.MAX_EXTRACTED_BYTES),
        )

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
        # Only canonical locators reach extraction (no alternate key, sign, leading zero or whitespace).
        for bad in (0, None, "", "DOCX:para=0", "xlsx:sheet=0", "para=0", "docx:page=0", "docx:para=01",
                    "docx:para=-1", " docx:para=0", "docx:para=0\n", "pdf:page=+1", "pdf:page=\uff11"):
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


# ------------------------------------------------------------------ Track 2B: derived-pointer integration
# Plan section 5 regression tests (CPU only, HashingEncoder, fitz-generated PDFs, zipfile DOCX).

import contextlib  # noqa: E402
import os  # noqa: E402
import shutil  # noqa: E402

import numpy as np  # noqa: E402

from atlas import __main__ as atlas_main  # noqa: E402
from atlas import cli, mcp_orient, shell, wave1c  # noqa: E402
from atlas.core_read_session import CoreReadSession  # noqa: E402
from atlas.embed import HashingEncoder  # noqa: E402
from atlas.engine import Atlas  # noqa: E402
from atlas.kv_reader import KvBankStore  # noqa: E402
from atlas.snapshot import AtlasSnapshot, DerivedPointer, pointer_to_wire_dict  # noqa: E402

needs_fitz = unittest.skipIf(fitz is None, "PyMuPDF (fitz) not installed")
_NO_FITZ = {"fitz": None}
# Every AtlasSnapshot.load mode a reader uses (the MCP / `orient --bm25-only` reader is mmap + dense-free).
_LOAD_MODES = ({}, {"mmap": True}, {"load_dense": False}, {"mmap": True, "load_dense": False})
_DERIVED_IDENTITY = ("file_sha256", "extractor_spec_sha256", "locator", "utf8_start", "utf8_end",
                     "derived_span_sha256")


def _docx(*paras: str) -> bytes:
    return make_docx(document_xml("".join(para(run(t)) for t in paras)))


def _pdf(*pages: str) -> bytes:
    return PdfExtractTests.pdf(list(pages))


def _derived_ptrs(snap) -> list:
    ptrs = [snap._pointer_at(int(u)) for u in sorted(int(u) for u in snap.active_ids)]
    return [p for p in ptrs if p.kind == "derived"]


def _file_tree(d: Path) -> dict[str, bytes]:
    """Every file under `d` (relative path -> exact bytes); {} when `d` is absent."""
    return {str(p.relative_to(d)): p.read_bytes() for p in sorted(d.rglob("*")) if p.is_file()} if d.exists() else {}


def _attach_genesis_bank(index: Path) -> Path:
    """A real (model-free) Tier-1 bank linked to `index`: maintain attaches it and revokes into it."""
    kv = atlas_main._default_kv_dir(index)
    KvBankStore(kv, fingerprint="a" * 64)
    atlas_main._link_kv_dir(index, kv)
    return kv


def _drifted_docx_spec(orig=extract.docx_extractor_spec):
    return lambda: {**orig(), "policy_version": 99}


class _CorpusCase(unittest.TestCase):
    """A real corpus directory + index directory driven through both CLI maintenance paths."""

    def setUp(self):
        base = Path(tempfile.mkdtemp(prefix="t2b-"))
        self.addCleanup(shutil.rmtree, base, True)
        self.root, self.index = base / "corpus", base / "index"
        self.root.mkdir()

    def write(self, name: str, data: bytes) -> None:
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    def _run(self, fn, argv):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = fn(argv)
        self.assertEqual(rc, 0)
        return json.loads(buf.getvalue())

    def cli_maintain(self, *flags):
        return self._run(cli.main, ["maintain", str(self.root), "--index", str(self.index), "--encoder", "hashing",
                                    *flags])

    def main_sync(self, *flags):
        return self._run(atlas_main.main, ["maintain", str(self.index), "--sync", str(self.root), *flags])

    def manifest_bytes(self) -> bytes:
        return (self.index / "manifest.json").read_bytes()

    def meta(self) -> dict:
        return json.loads(self.manifest_bytes())

    def version(self) -> tuple[int, int]:
        m = self.meta()
        return int(m["epoch_id"]), int(m["data_version"])

    def atlas(self) -> Atlas:
        return Atlas.load(self.index, encoder=cli._encoder(self.index, "hashing"))

    def content(self):
        """Served content identity (active units + per-source custody), independent of the epoch /
        data_version a `--sync` auto-rotation may advance on a tiny, drifting hashing corpus."""
        snap = AtlasSnapshot.load(self.index)
        keys = ("content_sha256", "kind", "extractor_spec_sha256", "container_status")
        census = {sid: tuple(e.get(k) for k in keys) for sid, e in snap.source_census.items()
                  if sid in snap.active_source_ids()}
        return frozenset(int(u) for u in snap.active_ids), census, snap.include_containers


class Track2BDuplicatePagesAndReceiptsTests(unittest.TestCase):
    """Section 5 items 1 + 2: duplicate pages / paragraphs, follow semantics, forged + mixed receipts."""

    QUERY = "Same repeated paragraph text"

    def _atlas(self, name: str, data: bytes) -> Atlas:
        enc = HashingEncoder(dim=64)
        snap = AtlasSnapshot.build_from_sources(
            [("notes.txt", b"unrelated notes about llamas and alpacas\n" * 3), (name, data)], enc,
            include_containers=True,
        )
        return Atlas(snap, enc)

    def _cases(self):
        yield "memo.docx", _docx("Alpha unique introduction", self.QUERY, self.QUERY)
        if fitz is not None:
            yield "doc.pdf", _pdf("Alpha unique introduction", self.QUERY, self.QUERY)

    def _dups(self, atlas):
        by_digest: dict[str, list] = {}
        for p in _derived_ptrs(atlas.snapshot):
            by_digest.setdefault(p.derived_span_sha256, []).append(p)
        dups = [ps for ps in by_digest.values() if len(ps) == 2]
        self.assertEqual(len(dups), 1)
        p1, p2 = sorted(dups[0], key=lambda p: p.unit_id)
        self.assertNotEqual(p1.locator, p2.locator)
        return p1, p2

    def test_duplicate_pages_suppression_and_follow(self):
        for name, data in self._cases():
            with self.subTest(container=name):
                atlas = self._atlas(name, data)
                p1, p2 = self._dups(atlas)
                with self.assertRaises(AttributeError):
                    p1.byte_start  # the guarded variant never exposes raw fields
                w = pointer_to_wire_dict(p1)
                self.assertNotIn("byte_start", w)
                before = {p.unit_id for p in atlas.orient(self.QUERY, k=8, max_per_source=None).pointers}
                self.assertTrue({p1.unit_id, p2.unit_id} <= before)  # non-vacuous premise
                res = atlas.orient(self.QUERY, k=8, max_per_source=None, opened=[w])
                ids = {p.unit_id for p in res.pointers}
                self.assertNotIn(p1.unit_id, ids)  # exactly the opened unit is suppressed ...
                self.assertIn(p2.unit_id, ids)  # ... never its byte-identical sibling page
                # A digest / source string cannot tell the duplicate pages apart: refused, never guessed.
                for selector in (p1.derived_span_sha256, name):
                    with self.assertRaisesRegex(ValueError, "ambiguous"):
                        atlas.orient(self.QUERY, k=8, opened=[w], follow_id=selector)
                # Receipt index and exact derived identity select it unambiguously.
                for selector in (0, dict(w), p1):
                    atlas.orient(self.QUERY, k=8, opened=[w], follow_id=selector)
                # A derived identity of the OTHER page selects nothing.
                with self.assertRaises(ValueError):
                    atlas.orient(self.QUERY, k=8, opened=[w], follow_id=pointer_to_wire_dict(p2))

    def test_forged_raw_whole_container_and_mixed_receipts_rejected(self):
        for name, data in self._cases():
            with self.subTest(container=name):
                atlas = self._atlas(name, data)
                p1, _p2 = self._dups(atlas)
                census = atlas.snapshot.source_census[name]
                self.assertEqual(census["content_sha256"], sha(data))
                state = atlas.head().payload
                forged = {"source_id": name, "byte_start": 0, "byte_end": len(data), "sha256": sha(data),
                          "epoch_id": int(state.epoch_id), "data_version": int(state.data_version)}
                w = pointer_to_wire_dict(p1)
                bad = (
                    [forged],  # raw whole-container receipt for a container source
                    [{**w, "byte_start": 0}],  # mixed raw + derived fields
                    [{**w, "sha256": p1.derived_span_sha256}],
                    [{**w, "kind": "raw"}],
                    [{**w, "derived_span_sha256": "0" * 64}],  # verified against the live unit
                    [{**w, "locator": w["locator"].replace("=", "=0")}],  # non-canonical locator
                )
                for opened in bad:
                    with self.assertRaises(ValueError, msg=opened):
                        atlas.orient(self.QUERY, k=4, opened=opened)
                server = mcp_orient.OrientServer(atlas)
                for opened in bad:  # malformed or unverifiable: refused, never served
                    with self.assertRaises(mcp_orient.RpcError, msg=opened):
                        server.call_orient({"query": self.QUERY, "k": 4, "opened": opened})
                ok = server.call_orient({"query": self.QUERY, "k": 4, "opened": [w]})
                self.assertFalse(ok.get("isError"))


class Track2BSpecDriftTests(_CorpusCase):
    """Section 5 item 3: extractor-spec drift through the full scan AND the streamed fast path."""

    def test_spec_drift_full_scan_and_streamed_fast_path(self):
        self.write("notes.txt", b"plain text notes about orchards\n" * 4)
        self.write("memo.docx", _docx("Quarterly memo about llamas", "Second paragraph about alpacas"))
        self.cli_maintain()
        meta = self.meta()
        self.assertEqual((meta["format"], meta["include_containers"]), (snap_mod.FORMAT_V4_DERIVED, True))
        old = pointer_to_wire_dict(_derived_ptrs(AtlasSnapshot.load(self.index))[0])
        base = self.content()

        # Unchanged + same spec: both paths are no-ops, and the streamed path may skip the container.
        v = self.version()
        self.cli_maintain()
        self.assertEqual(self.version(), v)
        self.main_sync()
        self.assertEqual(self.content(), base)
        self.assertIn("memo.docx", atlas_main._census_skip_sha256(self.meta(), include_containers=True))
        self.assertNotIn("memo.docx", atlas_main._census_skip_sha256(self.meta(), include_containers=False))

        drift = _drifted_docx_spec()
        with mock.patch.object(extract, "docx_extractor_spec", drift), \
                mock.patch.object(snap_mod, "docx_extractor_spec", drift):
            # The streamed fast path must not skip a container whose pinned spec drifted.
            self.assertNotIn("memo.docx", atlas_main._census_skip_sha256(self.meta(), include_containers=True))
            self.main_sync()
            c1 = self.content()
            self.assertNotEqual(c1, base)
            self.assertNotIn(old["unit_id"], c1[0])  # re-extracted: the old unit is retired
            snap = AtlasSnapshot.load(self.index)
            self.assertTrue(all(p.extractor_spec_sha256 == spec_sha256(drift()) for p in _derived_ptrs(snap)))
            self.assertEqual(snap.source_census["memo.docx"]["extractor_spec_sha256"], spec_sha256(drift()))
            self.main_sync()
            self.assertEqual(self.content(), c1)  # converged: no repeated re-extraction
            with self.assertRaises(ValueError):  # the old receipt is invalidated
                self.atlas().orient("llamas memo", k=4, opened=[old])
        # The spec drifts back: the FULL scan (cli maintain) re-extracts too.
        self.cli_maintain()
        c2 = self.content()
        self.assertNotEqual(c2, c1)
        self.assertEqual(AtlasSnapshot.load(self.index).source_census["memo.docx"]["extractor_spec_sha256"],
                         spec_sha256(extract.docx_extractor_spec()))
        v2 = self.version()
        self.cli_maintain()
        self.assertEqual(self.version(), v2)
        self.main_sync()
        self.assertEqual(self.content(), c2)


@needs_fitz
class Track2BExtractorUnavailableTests(_CorpusCase):
    """Section 5 item 4: PyMuPDF vanishing mid-sync aborts the whole transaction atomically."""

    def test_fitz_unavailable_aborts_both_paths_before_any_mutation(self):
        self.write("notes.txt", b"plain text notes about orchards\n" * 4)
        self.write("doc.pdf", _pdf("Quarterly revenue grew strongly", "Second page text"))
        self.cli_maintain()
        before = self.manifest_bytes()
        self.write("notes.txt", b"edited notes about orchards and pears\n" * 4)  # a pending raw edit too
        for edit_pdf in (False, True):
            if edit_pdf:
                self.write("doc.pdf", _pdf("Quarterly revenue grew strongly", "Edited second page"))
            with self.subTest(edit_pdf=edit_pdf), mock.patch.dict(sys.modules, _NO_FITZ):
                for runner in (self.cli_maintain, self.main_sync):
                    with self.assertRaisesRegex(SystemExit, "nothing was changed"):
                        runner()
                    self.assertEqual(self.manifest_bytes(), before)  # no revocation, no publication
        self.cli_maintain()  # the extractor is back: the pending edits land
        self.assertNotEqual(self.manifest_bytes(), before)
        snap = AtlasSnapshot.load(self.index)
        self.assertEqual({p.locator for p in _derived_ptrs(snap)}, {"pdf:page=0", "pdf:page=1"})

    def test_fitz_vanishing_after_the_unchanged_verdict_aborts_before_revocation(self):
        """Genuine mid-sync loss: the PDF is ALREADY judged unchanged by each path's skip map and only
        then does PyMuPDF vanish, while another file's edit makes the transaction real. The commit-time
        re-check must abort with the prior manifest, live pin, and Tier-1 revocation ledger byte-identical."""
        self.write("notes.txt", b"plain text notes about orchards\n" * 4)
        self.write("doc.pdf", _pdf("Quarterly revenue grew strongly", "Second page text"))
        self.cli_maintain()
        kv = _attach_genesis_bank(self.index)
        live = self.atlas()
        before, bank_before = self.manifest_bytes(), _file_tree(kv)
        head_before = live.head()
        pin_before = wave1c._compute_pin_digest(head_before.payload)
        edited = b"edited notes about orchards and pears\n" * 4
        self.write("notes.txt", edited)
        real_main_scan = atlas_main.scan_directory_sources
        real_cli_scan = cli.scan_directory_sources

        def scan_then_vanish(real_scan, *a, **k):
            scan = real_scan(*a, **k)
            self.assertIn("doc.pdf", scan.unchanged)  # skipped via the skip map: never re-read or re-judged
            sys.modules["fitz"] = None
            return scan

        def main_scan_then_vanish(*a, **k):
            return scan_then_vanish(real_main_scan, *a, **k)

        def cli_scan_then_vanish(*a, **k):
            return scan_then_vanish(real_cli_scan, *a, **k)

        for label, runner, hook in (
                ("main --sync (skip map)", self.main_sync, mock.patch.object(atlas_main, "scan_directory_sources",
                                                                           side_effect=main_scan_then_vanish)),
                ("cli maintain (skip map)", self.cli_maintain, mock.patch.object(cli, "scan_directory_sources",
                                                                               side_effect=cli_scan_then_vanish))):
            with self.subTest(label):
                with mock.patch.dict(sys.modules), hook, \
                        self.assertRaisesRegex(SystemExit, "became unavailable before commit.*nothing was changed"):
                    runner()
                self.assertEqual(self.manifest_bytes(), before)
                self.assertEqual(_file_tree(kv), bank_before)  # zero revocation
                self.assertEqual(wave1c._compute_pin_digest(self.atlas().head().payload), pin_before)
        # In-process: the live engine pin is not advanced either (same version, same digest).
        with mock.patch.dict(sys.modules, _NO_FITZ), \
                self.assertRaisesRegex(extract.ExtractorUnavailableError, "before commit"):
            live.maintain(add_or_edit_sources=[("notes.txt", edited)], persist_dir=self.index, include_containers=True)
        self.assertEqual(live.head().version, head_before.version)
        self.assertEqual(wave1c._compute_pin_digest(live.head().payload), pin_before)
        self.assertEqual((self.manifest_bytes(), _file_tree(kv)), (before, bank_before))
        # The extractor is back: the pending edit lands AND revokes into the bank (non-vacuous).
        self.main_sync()
        self.assertNotEqual(self.manifest_bytes(), before)
        self.assertNotEqual(_file_tree(kv), bank_before)
        self.assertEqual({p.locator for p in _derived_ptrs(AtlasSnapshot.load(self.index))}, {"pdf:page=0", "pdf:page=1"})

    def test_extractor_spec_drift_after_the_skip_map_aborts(self):
        self.write("notes.txt", b"plain text notes about orchards\n" * 4)
        self.write("memo.docx", _docx("Quarterly memo about llamas"))
        self.cli_maintain()
        before = self.manifest_bytes()
        self.write("notes.txt", b"edited notes about orchards and pears\n" * 4)
        real_scan, drift = atlas_main.scan_directory_sources, _drifted_docx_spec()
        patches = []

        def scan_then_drift(*a, **k):
            scan = real_scan(*a, **k)
            self.assertIn("memo.docx", scan.unchanged)
            for target in (extract, snap_mod):
                patches.append(mock.patch.object(target, "docx_extractor_spec", drift))
                patches[-1].start()
            return scan

        try:
            with mock.patch.object(atlas_main, "scan_directory_sources", scan_then_drift), \
                    self.assertRaisesRegex(SystemExit, "spec drifted.*before commit"):
                self.main_sync()
        finally:
            for p in patches:
                p.stop()
        self.assertEqual(self.manifest_bytes(), before)

    def test_never_indexed_pdf_without_fitz_is_recorded_not_fatal(self):
        self.write("notes.txt", b"plain text notes about orchards\n" * 4)
        self.write("doc.pdf", _pdf("Quarterly revenue grew strongly"))
        with mock.patch.dict(sys.modules, _NO_FITZ):
            self.cli_maintain()
            v, c = self.version(), self.content()
            census = AtlasSnapshot.load(self.index).source_census["doc.pdf"]
            self.assertEqual(census["container_status"], "extractor_unavailable")
            self.cli_maintain()
            self.assertEqual(self.version(), v)  # repeated fitz-less syncs stay no-ops
            self.main_sync()
            self.assertEqual(self.content(), c)
        self.cli_maintain()  # fitz is back: now extracted
        snap = AtlasSnapshot.load(self.index)
        self.assertEqual(snap.source_census["doc.pdf"]["container_status"], "ok")
        self.assertTrue(_derived_ptrs(snap))


class Track2BRebuildPublicationGateTests(_CorpusCase):
    """In-place `build` publishes through AtlasSnapshot.save without `maintain`: an extractor that
    vanishes or drifts after staging must abort before Tier-1 revocation and the manifest swap."""

    def build(self):
        return self._run(atlas_main.main, ["build", str(self.root), "--out", str(self.index)])

    def _rebuild_aborts(self, name: str, data: bytes, perturb, pattern: str) -> None:
        self.write("notes.txt", b"plain text notes about orchards\n" * 4)
        self.write(name, data)
        self.build()
        self.assertTrue(self.meta()["include_containers"])
        kv = _attach_genesis_bank(self.index)
        self.write("notes.txt", b"edited notes about orchards and pears\n" * 4)  # old bindings must go
        index_before, bank_before = _file_tree(self.index), _file_tree(kv)
        link_before = (self.index / atlas_main.TIER1_LINK).read_bytes()
        pin_before = wave1c._compute_pin_digest(self.atlas().head().payload)
        real_save, fired = Atlas.save, []

        with contextlib.ExitStack() as stack:
            def save_then_perturb(atlas_self, *a, **k):  # staged in memory; perturb before publication
                fired.append(True)
                perturb(stack)
                return real_save(atlas_self, *a, **k)

            with mock.patch.object(Atlas, "save", save_then_perturb), \
                    mock.patch.object(atlas_main, "_revoke_replaced", wraps=atlas_main._revoke_replaced) as revoke, \
                    self.assertRaisesRegex(extract.ExtractorUnavailableError, pattern):
                self.build()
        self.assertEqual(fired, [True])
        revoke.assert_not_called()  # the gate fires before the revocation callback
        self.assertEqual(_file_tree(self.index), index_before)  # manifest + link, no staged leftovers
        self.assertEqual((self.index / atlas_main.TIER1_LINK).read_bytes(), link_before)
        self.assertEqual(_file_tree(kv), bank_before)  # zero revocation
        self.assertEqual(wave1c._compute_pin_digest(self.atlas().head().payload), pin_before)
        # Extractor restored: the same rebuild publishes AND revokes into the bank (non-vacuous).
        self.build()
        self.assertNotEqual(self.manifest_bytes(), index_before["manifest.json"])
        self.assertNotEqual(_file_tree(kv), bank_before)

    def test_rebuild_spec_drift_after_staging_aborts(self):
        drift = _drifted_docx_spec()

        def perturb(stack):
            for target in (extract, snap_mod):
                stack.enter_context(mock.patch.object(target, "docx_extractor_spec", drift))

        self._rebuild_aborts("memo.docx", _docx("Quarterly memo about llamas"), perturb, "spec drifted.*before commit")

    @needs_fitz
    def test_rebuild_fitz_vanishing_after_staging_aborts(self):
        self._rebuild_aborts("doc.pdf", _pdf("Quarterly revenue grew strongly", "Second page text"),
                             lambda stack: stack.enter_context(mock.patch.dict(sys.modules, _NO_FITZ)),
                             "became unavailable before commit")


class Track2BLifecycleTests(_CorpusCase):
    """Section 5 item 5: text bootstrap -> container -> withdraw -> reload -> new container."""

    def _container(self, stem: str, text: str) -> tuple[str, bytes]:
        if fitz is not None:
            return f"{stem}.pdf", _pdf(text)
        return f"{stem}.docx", _docx(text)

    def test_lifecycle(self):
        self.write("a.txt", b"text only bootstrap about orchards\n" * 4)
        self.cli_maintain()
        meta = self.meta()
        # A text-only corpus stays in its legacy-readable raw format; the ON policy still persists.
        self.assertEqual((meta["format"], meta["include_containers"]), (snap_mod.FORMAT_V3, True))
        self.assertNotIn("derived_units", meta)
        self.assertTrue(AtlasSnapshot.load(self.index).include_containers)

        name, data = self._container("first", "Quarterly revenue grew strongly in llama farming")
        self.write(name, data)
        self.cli_maintain()
        first = _derived_ptrs(AtlasSnapshot.load(self.index))
        self.assertTrue(first)
        self.assertTrue(all(p.source_id == name and p.file_sha256 == sha(data) for p in first))
        self.assertEqual(self.meta()["format"], snap_mod.FORMAT_V4_DERIVED)

        (self.root / name).unlink()
        self.cli_maintain()
        snap = AtlasSnapshot.load(self.index, mmap=True)  # reload ("restart")
        self.assertEqual(_derived_ptrs(snap), [])
        self.assertTrue(snap.include_containers)
        self.assertNotIn(name, snap.active_source_ids())
        meta = self.meta()
        self.assertEqual(meta["format"], snap_mod.FORMAT_V4_DERIVED)  # retired derived rows keep the format
        self.assertEqual(meta["derived_units"]["rows"], len(first))  # ... and stay covered by the sidecar

        name2, data2 = self._container("second", "Alpaca shearing season notes")
        self.write(name2, data2)
        self.main_sync()  # the other maintenance path inherits the persisted policy
        second = _derived_ptrs(AtlasSnapshot.load(self.index))
        self.assertEqual({p.source_id for p in second}, {name2})
        res = self.atlas().orient("alpaca shearing season", k=4)
        self.assertIn(name2, {p.source_id for p in res.pointers})


class Track2BSidecarTests(_CorpusCase):
    """Section 5 item 6: the derived sidecar is validated on every load; legacy readers fail closed."""

    # The pre-derived reader's exact `_FORMAT_TOKENIZERS` table (commit 891c723f, before Track 2B).
    LEGACY_FORMAT_TOKENIZERS = {
        snap_mod.FORMAT_V1: (chunk_mod.TOKENIZER_VERSION_V1,),
        snap_mod.FORMAT_V2: (chunk_mod.TOKENIZER_VERSION_V1,),
        snap_mod.FORMAT_V3: (chunk_mod.TOKENIZER_VERSION_V2, chunk_mod.TOKENIZER_VERSION_V3),
        snap_mod.FORMAT_V4: (chunk_mod.TOKENIZER_VERSION_V2, chunk_mod.TOKENIZER_VERSION_V3),
    }

    def setUp(self):
        super().setUp()
        self.write("a.txt", b"plain text notes about orchards\n" * 4)
        self.write("memo.docx", _docx("Quarterly memo about llamas", "Second paragraph about alpacas"))
        self.write("old.docx", _docx("Retired memo paragraph"))
        self.cli_maintain()
        (self.root / "old.docx").unlink()
        self.cli_maintain()  # leaves retired derived rows
        self.sidecar = self.index / self.meta()["arrays_dir"] / "derived_units.npy"
        self.good_sidecar = self.sidecar.read_bytes()
        self.good_manifest = self.manifest_bytes()
        self.doc = json.loads(np.load(self.sidecar).tobytes().decode("ascii"))
        self.active = {int(u) for u in AtlasSnapshot.load(self.index).active_ids}
        self.retired_uid = next(r[0] for r in self.doc["rows"] if r[0] not in self.active)  # non-vacuous

    def _loads_fail(self):
        for kw in _LOAD_MODES:
            with self.assertRaises(ValueError, msg=kw):
                AtlasSnapshot.load(self.index, **kw)

    def _write_doc(self, doc, *, fix_manifest: bool):
        payload = json.dumps(doc, sort_keys=True, separators=(",", ":")).encode("ascii")
        np.save(self.sidecar, np.frombuffer(payload, dtype=np.uint8))
        if fix_manifest:  # a CONSISTENT digest + row count: only the semantic checks can catch it
            meta = json.loads(self.good_manifest)
            meta["derived_units"] = {"schema": meta["derived_units"]["schema"], "rows": len(doc["rows"]),
                                     "sha256": hashlib.sha256(payload).hexdigest()}
            (self.index / "manifest.json").write_text(json.dumps(meta), encoding="utf-8")

    def restore(self):
        self.sidecar.write_bytes(self.good_sidecar)
        (self.index / "manifest.json").write_bytes(self.good_manifest)
        for kw in _LOAD_MODES:
            AtlasSnapshot.load(self.index, **kw)

    def test_missing_truncated_swapped_and_inconsistent_sidecar(self):
        self.restore()
        self.sidecar.unlink()
        self._loads_fail()
        self.restore()
        self.sidecar.write_bytes(self.good_sidecar[:-7])  # truncated
        self._loads_fail()
        self.restore()
        rows = self.doc["rows"]
        self.assertGreaterEqual(len(rows), 3)
        swapped = [list(r) for r in rows]
        swapped[0][1], swapped[1][1] = rows[1][1], rows[0][1]
        self._write_doc({**self.doc, "rows": swapped}, fix_manifest=False)  # digest mismatch
        self._loads_fail()
        self.restore()
        ret, last_active = self.retired_uid, max(r[0] for r in rows if r[0] in self.active)
        variants = {
            "retired row with a foreign container kind": [
                [r[0], "pdf:page=0" if r[0] == ret else r[1], r[2], r[3]] for r in rows],
            "retired row with a malformed file digest": [
                [r[0], r[1], "F" * 64 if r[0] == ret else r[2], r[3]] for r in rows],
            "retired row dropped below a later row's id": [r for r in rows if r[0] != ret] + [rows[0]],
            # Pure deletion: still strictly increasing, zero duplicate uids, digest + row count rewritten.
            # Only the persisted per-unit `unit_kind` discriminator can tell the row is missing.
            "retired row purely deleted": [r for r in rows if r[0] != ret],
            "active row dropped": [r for r in rows if r[0] != last_active],
            "active row file digest swapped": [
                [r[0], r[1], ("f" * 64) if r[0] == last_active else r[2], r[3]] for r in rows],
            "active row spec drift": [[r[0], r[1], r[2], "e" * 64] for r in rows],
            "uids out of order": list(reversed(rows)),
            "non-canonical locator": [[r[0], r[1].replace("=", "=0"), r[2], r[3]] for r in rows],
            "uid out of range": [*rows, [self.doc["n_units"], rows[0][1], rows[0][2], rows[0][3]]],
        }
        for label, new_rows in variants.items():
            with self.subTest(label):
                self._write_doc({**self.doc, "rows": new_rows}, fix_manifest=True)
                self._loads_fail()
                self.restore()
        with self.subTest("wrong n_units"):
            self._write_doc({**self.doc, "n_units": self.doc["n_units"] + 1}, fix_manifest=True)
            self._loads_fail()
            self.restore()

    def test_unit_kind_column_is_validated(self):
        col = self.sidecar.parent / "unit_kind.npy"
        good = col.read_bytes()
        kind = np.load(col)
        self.assertEqual((kind.dtype, kind.shape), (np.uint8, (self.doc["n_units"],)))
        self.assertEqual({int(u) for u in np.flatnonzero(kind == 1)}, {r[0] for r in self.doc["rows"]})
        self.assertEqual(kind[self.retired_uid], 1)  # retired derived rows stay marked
        raw_uid = next(u for u in range(len(kind)) if kind[u] == 0)
        bad = {
            "missing": None,
            "wrong length": kind[:-1],
            "wrong dtype": kind.astype(np.int64),
            "value outside {0, 1}": np.where(np.arange(len(kind)) == raw_uid, 2, kind).astype(np.uint8),
            "retired row flipped to raw": np.where(np.arange(len(kind)) == self.retired_uid, 0, kind).astype(np.uint8),
            "raw row flipped to derived": np.where(np.arange(len(kind)) == raw_uid, 1, kind).astype(np.uint8),
        }
        for label, arr in bad.items():
            with self.subTest(label):
                if arr is None:
                    col.unlink()
                else:
                    np.save(col, arr)
                self._loads_fail()
                col.write_bytes(good)
        for kw in _LOAD_MODES:
            AtlasSnapshot.load(self.index, **kw)

    def test_legacy_validator_rejects_derived_formats(self):
        # Runs the REAL manifest validator (`validate_manifest_format_and_tokenizer`, the first gate of
        # every `AtlasSnapshot.load`) with its `_FORMAT_TOKENIZERS` table restricted to the exact legacy
        # one, against real `atlas-v4-derived` and `atlas-v5-int8-derived` manifests on disk.
        meta = self.meta()
        self.assertEqual(meta["format"], snap_mod.FORMAT_V4_DERIVED)
        int8_dir = self.index.parent / "int8-legacy"
        AtlasSnapshot.build_from_sources([("memo.docx", _docx("Quarterly memo about llamas"))], HashingEncoder(dim=64),
                                         include_containers=True, dense_storage="int8").save(int8_dir)
        raw_on = self.index.parent / "raw-on"  # an ON-policy generation with no container yet stays raw
        AtlasSnapshot.build_from_sources([("a.txt", b"plain text notes\n" * 9)], HashingEncoder(dim=64),
                                         include_containers=True).save(raw_on)
        manifests = {d: json.loads((d / "manifest.json").read_text(encoding="utf-8"))
                     for d in (self.index, int8_dir, raw_on)}
        self.assertEqual([m["format"] for m in manifests.values()],
                         [snap_mod.FORMAT_V4_DERIVED, snap_mod.FORMAT_V5_INT8_DERIVED, snap_mod.FORMAT_V3])
        for d in (self.index, int8_dir, raw_on):  # the current reader accepts all three
            AtlasSnapshot.load(d)
        with mock.patch.dict(snap_mod._FORMAT_TOKENIZERS, self.LEGACY_FORMAT_TOKENIZERS, clear=True):
            for d in (self.index, int8_dir):
                with self.subTest(fmt=manifests[d]["format"]):
                    with self.assertRaisesRegex(ValueError, "unsupported manifest format"):
                        snap_mod.validate_manifest_format_and_tokenizer(manifests[d])
                    for kw in _LOAD_MODES:
                        with self.assertRaisesRegex(ValueError, "unsupported manifest format"):
                            AtlasSnapshot.load(d, **kw)
            # Positive control: the legacy table still reads the text-only ON-policy raw manifest.
            self.assertEqual(snap_mod.validate_manifest_format_and_tokenizer(manifests[raw_on]),
                             (snap_mod.FORMAT_V3, chunk_mod.TOKENIZER_VERSION_V3))
        self.assertEqual(set(snap_mod._FORMAT_TOKENIZERS) - set(self.LEGACY_FORMAT_TOKENIZERS),
                         {snap_mod.FORMAT_V4_DERIVED, snap_mod.FORMAT_V5_INT8_DERIVED,
                          snap_mod.FORMAT_V6_ACTIVE_DENSE})
        # The current validator: a raw format may not carry derived keys; a derived one needs them.
        for fmt, drop in ((snap_mod.FORMAT_V3, None), (meta["format"], "derived_units"),
                          (meta["format"], "include_containers")):
            bad = {k: v for k, v in meta.items() if k != drop}
            bad["format"] = fmt
            (self.index / "manifest.json").write_text(json.dumps(bad), encoding="utf-8")
            with self.subTest(fmt=fmt, drop=drop), self.assertRaises(ValueError):
                AtlasSnapshot.load(self.index)
        self.restore()

    def test_int8_derived_format(self):
        enc = HashingEncoder(dim=64)
        snap = AtlasSnapshot.build_from_sources(
            [("memo.docx", _docx("Quarterly memo about llamas"))], enc, include_containers=True,
            dense_storage="int8")
        out = self.index.parent / "int8"
        snap.save(out)
        meta = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["format"], snap_mod.FORMAT_V5_INT8_DERIVED)
        self.assertEqual(atlas_main.manifest_dense_storage(meta), "int8")
        self.assertEqual(len(_derived_ptrs(AtlasSnapshot.load(out, mmap=True))), 1)


class Track2BUtf8AndRedactionTests(unittest.TestCase):
    """Section 5 item 7: multibyte UTF-8 splits and a multiline secret across DOCX paragraphs."""

    def test_multibyte_boundaries_strict(self):
        text = ("naïve café 日本語テキスト 🦙🦙 " * 40).encode("utf-8")
        for max_b in (8, 16, 33, 64):
            min_b = max_b // 2
            spans = chunk_mod.utf8_chunk_spans(text, min_bytes=min_b, max_bytes=max_b, overlap_bytes=min_b // 2)
            self.assertGreater(len(spans), 3)
            prev = -1
            for a, b in spans:
                self.assertGreater(a, prev)  # strictly forward progress
                prev = a
                text[a:b].decode("utf-8", errors="strict")  # never splits a code point
            self.assertEqual((spans[0][0], spans[-1][1]), (0, len(text)))
        raw = _docx("naïve café 日本語テキスト 🦙 " * 30)
        ext = extract_docx(raw)
        units = chunk_mod.chunk_derived("m.docx", ext, min_bytes=20, max_bytes=40, overlap_bytes=10)
        self.assertGreater(len(units), 3)
        seg = ext.segments[0].utf8_bytes
        for u in units:
            self.assertEqual(u.text, seg[u.byte_start:u.byte_end].decode("utf-8", errors="strict"))
            self.assertEqual(u.sha256, sha(seg[u.byte_start:u.byte_end]))

    def test_multiline_pem_across_docx_paragraphs_is_redacted(self):
        payload, payload2 = "MIIBOgIBAAJBAKj34GkxFhD9", "Zm9vYmFyYmF6"
        raw = _docx("Deployment notes for the llama cluster.", "-----BEGIN RSA PRIVATE KEY-----", payload,
                    payload2, "-----END RSA PRIVATE KEY-----", "Rotate the key monthly.")
        # Premise: redacting each paragraph on its own would leak the payload paragraphs.
        for line in (payload, payload2):
            self.assertEqual(chunk_mod.redact_source_bytes_v3(line.encode())[1], ())
        staged, _lines, info = snap_mod._stage_source(
            "keys.docx", raw, tokenizer_version=chunk_mod.TOKENIZER_VERSION_V3, include_containers=True,
            min_bytes=300, max_bytes=1024, overlap_bytes=0, previously_indexed=False)
        self.assertEqual(info["container_status"], "ok")
        joined = "\n".join(u.text for u in staged)
        for frag in (payload, payload2, payload[8:20]):
            self.assertNotIn(frag, joined)
        self.assertIn("Rotate the key monthly", joined)
        self.assertIn("Deployment notes", joined)
        snap = AtlasSnapshot.build_from_sources([("keys.docx", raw)], HashingEncoder(dim=64),
                                                include_containers=True)
        # Caller-supplied derived units never bypass full admission (no synthetic `ok` census backfill).
        routing, mvs = HashingEncoder(dim=64).encode_units([u.text for u in staged], max_subspans=4)
        with self.assertRaisesRegex(ValueError, "does not accept unverified derived units"):
            AtlasSnapshot.build_from_precomputed(staged, routing, mvs, tokenizer_version=chunk_mod.TOKENIZER_VERSION_V3,
                                                 redacted_text_provenance=True, include_containers=True)
        segs = {s.locator: s.utf8_bytes for s in extract_docx(raw).segments}
        ptrs = _derived_ptrs(snap)
        self.assertTrue(ptrs)
        for p in ptrs:
            # The custody digest stays bound to the ORIGINAL extracted bytes and verifies end to end.
            orig = segs[p.locator][p.utf8_start:p.utf8_end]
            self.assertEqual(p.derived_span_sha256, sha(orig))
            self.assertEqual(verify_derived_span(raw, **{k: getattr(p, k) for k in _DERIVED_IDENTITY}), orig)


class Track2BServingSurfaceTests(_CorpusCase):
    """Section 5 item 8: both maintenance paths, real CoreReadSession + shell reads and /chat, both
    MCP renderers, both pin digests."""

    def setUp(self):
        super().setUp()
        self.write("notes.txt", b"plain text notes about orchards and pears\n" * 4)
        self.write("memo.docx", _docx("Quarterly memo about llama shearing", "Second paragraph about alpacas"))
        if fitz is not None:
            self.write("doc.pdf", _pdf("Revenue grew strongly in llama farming", "Appendix alpaca census"))

    def test_both_maintenance_paths_admit_containers(self):
        out = self.cli_maintain()
        self.assertTrue(out["include_containers"])
        cli_ptrs = {(p.source_id, p.locator) for p in _derived_ptrs(AtlasSnapshot.load(self.index))}
        self.assertIn(("memo.docx", "docx:para=0"), cli_ptrs)
        shutil.rmtree(self.index)
        self._run(atlas_main.main, ["build", str(self.root), "--out", str(self.index)])
        self.assertTrue(self.meta()["include_containers"])
        self.assertEqual({(p.source_id, p.locator) for p in _derived_ptrs(AtlasSnapshot.load(self.index))},
                         cli_ptrs)
        before = {p.unit_id for p in _derived_ptrs(AtlasSnapshot.load(self.index)) if p.source_id == "memo.docx"}
        self.write("memo.docx", _docx("Quarterly memo about llama shearing", "Edited alpaca paragraph"))
        self.main_sync()
        after = [p for p in _derived_ptrs(AtlasSnapshot.load(self.index)) if p.source_id == "memo.docx"]
        self.assertTrue(after and before.isdisjoint({p.unit_id for p in after}))
        # Human orient displays of both CLIs never touch raw fields of a derived pointer.
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            atlas_main.main(["orient", str(self.index), "llama shearing memo", "--k", "8"])
            cli.main(["orient", "llama shearing memo", "--index", str(self.index), "--k", "8",
                      "--max-per-source", "0"])
        self.assertIn("[docx:para=", buf.getvalue())

    def test_cli_derived_follow_selectors(self):
        self.write("dup.docx", _docx("Repeated quarterly paragraph text", "Repeated quarterly paragraph text"))
        self.cli_maintain()
        snap = AtlasSnapshot.load(self.index)
        p1, p2 = sorted((p for p in _derived_ptrs(snap) if p.source_id == "dup.docx"), key=lambda p: p.unit_id)
        self.assertEqual(p1.derived_span_sha256, p2.derived_span_sha256)
        opened = self.index.parent / "opened.json"

        def orient(receipts, follow):
            opened.write_text(json.dumps(receipts), encoding="utf-8")
            return self._run(cli.main, ["orient", "repeated quarterly paragraph", "--index", str(self.index),
                                        "--json", "--opened-json", str(opened), "--follow-id", follow])

        w = pointer_to_wire_dict(p1)
        out = orient([w], "index:0")
        self.assertNotIn(p1.unit_id, {p.get("unit_id") for p in out["pointers"]})
        # Positive control: a sha: / source: follow of a derived receipt whose text is unique works ...
        unique = next(p for p in _derived_ptrs(snap) if p.source_id == "memo.docx" and p.locator == "docx:para=0")
        for follow in (f"sha:{unique.derived_span_sha256}",):
            orient([pointer_to_wire_dict(unique)], follow)
        # ... while the duplicate paragraphs make the same selectors ambiguous: refused, never guessed.
        for follow in (f"sha:{p1.derived_span_sha256}", "source:dup.docx"):
            with self.subTest(follow=follow), self.assertRaisesRegex(SystemExit, "--follow-id"):
                orient([w], follow)
        for bad in ([{**w, "byte_start": 0}], [{**w, "chunk_sha256s": [p1.derived_span_sha256]}]):
            with self.subTest(bad=bad), self.assertRaisesRegex(SystemExit, "Invalid --opened-json"):
                orient(bad, "index:0")

    def test_core_read_session_and_shell_reads_and_chat(self):
        self.cli_maintain()
        atlas = self.atlas()
        res = atlas.orient("llama shearing memo alpacas", k=8, max_per_source=None)
        derived = [p for p in res.pointers if p.kind == "derived" and p.source_id == "memo.docx"]
        self.assertTrue(derived)
        p = derived[0]
        state = atlas.head().payload
        root, excludes = self.root.resolve(), (self.index.resolve(),)
        segs = {s.locator: s.utf8_bytes for s in extract_docx((self.root / "memo.docx").read_bytes()).segments}
        expected = segs[p.locator][p.utf8_start:p.utf8_end]

        reader = CoreReadSession(atlas, res, verified_reader=lambda q: shell._verified_bytes(state, root, excludes, q),
                                 calls=8, max_bytes=1 << 20)
        opened = reader.read(p)
        self.assertEqual(opened[1], expected)
        row = reader.core_opened[-1]
        self.assertEqual({k: row[k] for k in _DERIVED_IDENTITY}, {k: getattr(p, k) for k in _DERIVED_IDENTITY})
        self.assertFalse({"byte_start", "byte_end", "sha256", "chunk_sha256s"} & set(row))
        forwarded, follow_index = reader.forwarded_receipts(row)
        self.assertEqual(follow_index, 0)
        self.assertEqual(forwarded[0], row)
        with self.assertRaisesRegex(ValueError, "follow_id does not match"):
            reader.orient("llama shearing memo alpacas", follow_id=dict(row, snapshot_lineage_id="other"),
                          k=8, max_per_source=None)
        partial_binding = dict(row)
        partial_binding.pop("loaded_manifest_sha256")
        with self.assertRaisesRegex(ValueError, "both lineage and loaded manifest identity"):
            reader.orient("llama shearing memo alpacas", follow_id=partial_binding,
                          k=8, max_per_source=None)
        nxt = reader.orient("llama shearing memo alpacas", k=8, max_per_source=None)  # receipts round-trip
        self.assertNotIn(p.unit_id, {q.unit_id for q in nxt.pointers})
        # A raw fetch_range session can never open a derived pointer.
        raw_reader = CoreReadSession(atlas, res, fetch_range=lambda *a: b"x", calls=8, max_bytes=1 << 20)
        with self.assertRaisesRegex(ValueError, "verified_reader"):
            raw_reader.read(p)
        # A pointer forged onto the right file but a different span is refused by the shell verifier.
        fields = {f: getattr(p, f) for f in DerivedPointer.__dataclass_fields__}
        for forged in ({**fields, "utf8_end": p.utf8_end - 1},
                       {**fields, "locator": "docx:para=9"},
                       {**fields, "file_sha256": "0" * 64}):
            with self.assertRaises(ValueError, msg=forged):
                shell._verified_bytes(state, root, excludes, DerivedPointer(**forged))

        # The trusted fast path needs a FULLY admitted census record: a synthetic / non-ok / size-less
        # entry (the old precomputed backfill shape) is refused before any span is re-derived.
        targets = [p]
        if fitz is not None:  # the single-page PDF fast path (`_verify_admitted_pdf_span`)
            pdf_p = next(q for q in _derived_ptrs(atlas.snapshot) if q.source_id == "doc.pdf")
            self.assertEqual(shell._verified_bytes(state, root, excludes, pdf_p)[:7], b"Revenue")
            targets.append(pdf_p)
        never = AssertionError("span verified")
        for q in targets:
            obs = dict(state.source_obs[q.source_id])
            self.assertEqual((obs["container_status"], obs["byte_len"]),
                             ("ok", (self.root / q.source_id).stat().st_size))
            for label, patch in (("status", {"container_status": "excluded:corrupt"}), ("byte_len 0", {"byte_len": 0}),
                                 ("byte_len off", {"byte_len": obs["byte_len"] + 1})):
                forged_state = dc_replace(state, source_obs={**state.source_obs, q.source_id: {**obs, **patch}})
                with self.subTest(q.source_id, label=label), \
                        mock.patch.object(extract, "verify_derived_span", side_effect=never), \
                        mock.patch.object(extract, "_verify_admitted_pdf_span", side_effect=never), \
                        self.assertRaisesRegex(ValueError, "not a fully admitted container"):
                    shell._verified_bytes(forged_state, root, excludes, q)

        # The real interactive shell: /open on a derived pointer and /chat evidence.
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()), \
                mock.patch.dict(os.environ, ATLAS_INDEX=str(self.index), ATLAS_CORPUS=str(self.root)):
            with mock.patch.object(shell.Session, "orient", autospec=True) as run:
                self.assertEqual(shell.main(["test"]), 0)
                session = run.call_args.args[0]
            session.args.max_per_source = 0
            session.execute("llama shearing memo")
            self.assertIn("[docx:para=", out.getvalue())
            n = next(i for i, q in enumerate(session.last_pointers, 1)
                     if q.kind == "derived" and q.source_id == "memo.docx")
            session.execute(f"/open {n}")
            self.assertIn(session.last_pointers[n - 1].locator, {r.get("locator") for r in session.session_receipts})
            with mock.patch.object(shell.Session, "chat", autospec=True) as chat:
                session.execute("/chat llama shearing memo")
            evidence = chat.call_args.args[2]
            self.assertIn("[docx:para=", evidence)
            self.assertIn("llama shearing", evidence)

    def test_mcp_renderers_and_pin_digests(self):
        self.cli_maintain()
        atlas = self.atlas()
        q = {"query": "llama shearing memo alpacas", "k": 6}
        for kw in ({}, {"compact": True}, {"lean_mcp": True}, {"lean_mcp": True, "output_style": "free_form"}):
            with self.subTest(**kw):
                out = mcp_orient.OrientServer(atlas, max_per_source=0, **kw).call_orient(q)
                self.assertFalse(out.get("isError"))
                text = out["content"][0]["text"]
                self.assertIn("docx:para=", text)
                sc = out.get("structuredContent") or json.loads(text)
                ptrs = [p for p in sc["pointers"] if "locator" in p]
                self.assertTrue(ptrs)
                for p in ptrs:
                    self.assertFalse({"byte_start", "byte_end", "sha256"} & set(p))
        d_mcp, d_pin = mcp_orient.snapshot_content_digest(atlas.snapshot), wave1c._compute_pin_digest(atlas.head().payload)
        # Raw-only pins keep the exact legacy wave1c digest formula.
        enc = HashingEncoder(dim=64)
        rs = Atlas(AtlasSnapshot.build_from_sources([("notes.txt", b"plain notes\n" * 9)], enc), enc).head().payload
        h = hashlib.sha256(f"wave1c-pin-v1:{int(rs.epoch_id)}:{int(rs.data_version)}\n".encode())
        for uid in sorted(int(u) for u in rs.active_ids):
            p = rs.pointers[uid]
            h.update(f"{uid}:{p.source_id}:{p.byte_start}:{p.byte_end}:{p.sha256}\n".encode())
        self.assertEqual(wave1c._compute_pin_digest(rs), h.hexdigest())
        # Census independence: a derived pointer's file_sha256 must agree with its census record (both
        # digests share `update_canonical_pointer_digest`); a missing / short / foreign record fails closed.
        state = atlas.head().payload
        obs = dict(state.source_obs["memo.docx"])
        for label, rec in (("disagreeing digest", {**obs, "content_sha256": "0" * 64}),
                           ("16-hex digest", {**obs, "content_sha256": obs["content_sha256"][:16]}),
                           ("raw-kind record", {k: v for k, v in obs.items() if k != "kind"}),
                           ("missing record", None)):
            census = {k: v for k, v in state.source_obs.items() if k != "memo.docx"}
            if rec is not None:
                census["memo.docx"] = rec
            with self.subTest(label), self.assertRaisesRegex(ValueError, "fail-closed"):
                wave1c._compute_pin_digest(dc_replace(state, source_obs=census))
        # P2-1: only a full 64-hex census digest proves "unchanged" (no 16-hex source_version fallback).
        legacy = AtlasSnapshot.load(self.index)
        sha_txt = sha((self.root / "notes.txt").read_bytes())
        self.assertTrue(snap_mod.source_unchanged(legacy, "notes.txt", sha_txt, include_containers=True))
        for bad in ("", sha_txt[:16]):
            legacy.source_census["notes.txt"] = {**legacy.source_census["notes.txt"], "content_sha256": bad}
            self.assertFalse(snap_mod.source_unchanged(legacy, "notes.txt", sha_txt, include_containers=True))
        # A derived identity change moves both digests.
        self.write("memo.docx", _docx("Quarterly memo about llama shearing", "Second paragraph about alpacas",
                                      "Third paragraph"))
        self.cli_maintain()
        atlas2 = self.atlas()
        self.assertNotEqual(mcp_orient.snapshot_content_digest(atlas2.snapshot), d_mcp)
        self.assertNotEqual(wave1c._compute_pin_digest(atlas2.head().payload), d_pin)


class Track2BRawCensusConvergenceTests(_CorpusCase):
    """P2-1: with no 16-hex `source_version` fallback, an untracked raw census entry (precomputed /
    pre-census build: `content_sha256 == ""`) is re-staged ONCE, gains its full 64-hex digest, and every
    later sync over identical bytes is a no-op (never resubmitted forever)."""

    def test_untracked_raw_census_converges_to_full_digests(self):
        files = {"a.txt": b"alpha notes about orchards\n" * 20, "b.txt": b"beta notes about pears\n" * 20}
        for sid, data in files.items():
            self.write(sid, data)
        enc = HashingEncoder(dim=64)
        units = [u for sid, d in files.items()
                 for u in chunk_mod.chunk_bytes(sid, d, min_bytes=300, max_bytes=1024, overlap_bytes=0)]
        routing, mvs = enc.encode_units([u.text for u in units], max_subspans=4)
        AtlasSnapshot.build_from_precomputed(units, routing, mvs, encoder_id=enc.model_id).save(self.index)
        self.assertEqual({e["content_sha256"] for e in self.meta()["source_census"].values()}, {""})
        self.main_sync()
        census = self.meta()["source_census"]
        self.assertEqual({sid: e["content_sha256"] for sid, e in census.items()},
                         {sid: sha(d) for sid, d in files.items()})
        v = self.version()
        for _ in range(2):
            self.main_sync()
            self.assertEqual(self.version(), v)


class Track2BPolicyAndReplacementTests(_CorpusCase):
    """Section 5 item 9: same-byte policy / spec changes, image-only PDFs, .txt <-> container
    replacement, and the admitted-PDF fast path vs full verification."""

    def test_same_byte_policy_flip_and_policy_only_change(self):
        self.write("notes.txt", b"plain text notes about orchards\n" * 4)
        self.write("memo.docx", _docx("Quarterly memo about llamas"))
        self.cli_maintain()
        v0 = self.version()
        self.cli_maintain("--no-containers")
        v1 = self.version()
        self.assertGreater(v1, v0)
        self.assertFalse(self.meta()["include_containers"])
        self.assertEqual(_derived_ptrs(AtlasSnapshot.load(self.index)), [])
        c1 = self.content()
        self.cli_maintain()  # inherits the persisted (now off) policy: no-op on both paths
        self.assertEqual(self.version(), v1)
        self.main_sync()
        self.assertEqual(self.content(), c1)
        self.main_sync("--containers")
        self.assertTrue(self.meta()["include_containers"])
        self.assertTrue(_derived_ptrs(AtlasSnapshot.load(self.index)))
        # A policy-only change (no container in the corpus) still advances and persists.
        (self.root / "memo.docx").unlink()
        self.cli_maintain()
        v2 = self.version()
        self.cli_maintain("--no-containers")
        self.assertGreater(self.version(), v2)
        self.assertFalse(self.meta()["include_containers"])
        # Text-only fresh index: a policy flip alone on a raw-format generation.
        shutil.rmtree(self.index)
        self.cli_maintain("--no-containers")
        self.assertNotIn("include_containers", self.meta())
        v3 = self.version()
        self.cli_maintain("--containers")
        self.assertGreater(self.version(), v3)
        self.assertEqual((self.meta()["format"], self.meta()["include_containers"]), (snap_mod.FORMAT_V3, True))

    @needs_fitz
    def test_image_only_pdf_zero_units_is_stable(self):
        self.write("notes.txt", b"plain text notes about orchards\n" * 4)
        self.write("scan.pdf", PdfExtractTests.pdf(["IMAGE", "IMAGE"]))
        self.cli_maintain()
        v = self.version()
        snap = AtlasSnapshot.load(self.index)
        census = snap.source_census["scan.pdf"]
        self.assertEqual((census["kind"], census["container_status"], census["uncovered_pages"]),
                         ("derived", "empty_container", 2))
        self.assertEqual(census["content_sha256"], sha((self.root / "scan.pdf").read_bytes()))
        self.assertEqual(_derived_ptrs(snap), [])
        self.assertEqual(self.meta()["format"], snap_mod.FORMAT_V4_DERIVED)
        c = self.content()
        self.cli_maintain()
        self.assertEqual(self.version(), v)
        self.main_sync()
        self.assertEqual(self.content(), c)

    def test_txt_container_replacement(self):
        container = ("report.pdf", _pdf("Quarterly report on llamas")) if fitz is not None else \
            ("report.docx", _docx("Quarterly report on llamas"))
        self.write("report.txt", b"Quarterly report on llamas, text edition\n" * 3)
        self.cli_maintain()
        (self.root / "report.txt").unlink()
        self.write(*container)
        self.main_sync()
        snap = AtlasSnapshot.load(self.index)
        self.assertNotIn("report.txt", snap.active_source_ids())
        ptrs = _derived_ptrs(snap)
        self.assertEqual({p.source_id for p in ptrs}, {container[0]})
        self.assertTrue(all((p.line_start, p.line_end) == (0, 0) for p in ptrs))
        (self.root / container[0]).unlink()
        self.write("report.txt", b"Back to text\n" * 3)
        self.cli_maintain()
        snap = AtlasSnapshot.load(self.index)
        self.assertEqual(_derived_ptrs(snap), [])
        raw = [snap._pointer_at(int(u)) for u in snap.active_ids]
        self.assertTrue(raw and all(p.kind == "raw" and p.source_id == "report.txt" and p.line_start >= 1
                                    for p in raw))

    @needs_fitz
    def test_pdf_fast_path_vs_full_verify_cumulative_overflow(self):
        raw = _pdf("a" * 40, "b" * 40)
        with mock.patch.object(extract, "MAX_EXTRACTED_BYTES", 60):
            # Admission (full extraction) refuses the container: it never yields an admitted pointer.
            assert_reason(self, ContainerExtractionError, "resource_limit_pdf", extract_pdf, raw)
            spec = spec_sha256(extract.pdf_extractor_spec())
            doc = extract._open_pdf(fitz, raw)
            try:
                page0 = extract._pdf_page_bytes(doc, 0, extract._pdf_flags(fitz))
            finally:
                doc.close()
            args = dict(file_sha256=sha(raw), extractor_spec_sha256=spec, locator="pdf:page=0",
                        utf8_start=0, utf8_end=len(page0), derived_span_sha256=sha(page0))
            assert_reason(self, SpanVerificationError, "extraction_failed", verify_derived_span, raw, **args)
            # The private fast path checks one page only: sound ONLY behind full admission.
            self.assertEqual(extract._verify_admitted_pdf_span(raw, **args), page0)

    def test_pdf_fast_path_vs_full_verify_lazy_corruption_on_another_page(self):
        class Page:
            def __init__(self, doc, p):
                self.doc, self.p = doc, p

            def get_text(self, *a, **k):
                if self.p == 1:
                    self.doc.is_repaired = True  # MuPDF repairs lazily while loading page 1
                return f"page {self.p} text"

        class Doc(_FakeDoc):
            page_count = 2

            def load_page(self, p):
                return Page(self, p)

        fake = mock.Mock(TEXT_DEHYPHENATE=16, TEXT_PRESERVE_WHITESPACE=2, version=("0", "0", None))
        fake.open.side_effect = lambda *a, **k: Doc(False)
        raw = b"%PDF-fake-two-pages"
        with mock.patch.dict(sys.modules, {"fitz": fake}):
            assert_reason(self, ContainerExtractionError, "corrupt_pdf", extract_pdf, raw)
            spec = spec_sha256(extract.pdf_extractor_spec())
            base = dict(file_sha256=sha(raw), extractor_spec_sha256=spec, utf8_start=0)
            p0 = dict(base, locator="pdf:page=0", utf8_end=len(b"page 0 text"),
                      derived_span_sha256=sha(b"page 0 text"))
            p1 = dict(base, locator="pdf:page=1", utf8_end=len(b"page 1 text"),
                      derived_span_sha256=sha(b"page 1 text"))
            assert_reason(self, SpanVerificationError, "extraction_failed", verify_derived_span, raw, **p0)
            self.assertEqual(extract._verify_admitted_pdf_span(raw, **p0), b"page 0 text")
            assert_reason(self, SpanVerificationError, "extraction_failed", extract._verify_admitted_pdf_span,
                          raw, **p1)


class Track2BPreflightTests(_CorpusCase):
    """Section 5 item 10: Tier-1 and salient preflight refuse BEFORE any mutation."""

    REFUSAL = r"cannot cover \.pdf/\.docx container"  # emitted only by the two container preflights

    def setUp(self):
        super().setUp()
        self.write("notes.txt", b"plain text notes about orchards\n" * 4)
        self.write("memo.docx", _docx("Quarterly memo about llamas"))
        self.cli_maintain()
        self.before = self.manifest_bytes()
        self.write("notes.txt", b"edited notes about orchards\n" * 4)  # a pending edit

    def _untouched(self):
        self.assertEqual(self.manifest_bytes(), self.before)
        self.assertFalse((self.index / atlas_main.TIER1_LINK).exists())
        self.assertFalse(atlas_main._default_kv_dir(self.index).exists())
        self.assertFalse((self.index / cli.SALIENT_FILE).exists())

    def test_tier1_preflight(self):
        model = self.index.parent / "no-model"
        with mock.patch.object(atlas_main, "_make_kv_reader", side_effect=AssertionError("reader loaded")):
            for flags in (["--kv-model", str(model)], ["--deep", "--kv-model", str(model)]):
                with self.subTest(flags=flags), self.assertRaisesRegex(SystemExit, self.REFUSAL):
                    self.main_sync(*flags)
                self._untouched()
            out = self.index.parent / "tier1-build"
            with self.assertRaisesRegex(SystemExit, "Tier-1"):
                self._run(atlas_main.main, ["build", str(self.root), "--out", str(out), "--containers",
                                            "--deep", "--kv-model", str(model)])
            self.assertFalse((out / "manifest.json").exists())
            # Opting out (text-only) passes the preflight and only then needs a real reader.
            with self.assertRaisesRegex(AssertionError, "reader loaded"):
                self.main_sync("--no-containers", "--kv-model", str(model))
        self.assertEqual(self.manifest_bytes(), self.before)

    def test_salient_preflight(self):
        with mock.patch.object(cli, "_token_encoder_for", side_effect=AssertionError("token encoder loaded")):
            with self.assertRaisesRegex(SystemExit, self.REFUSAL):
                self.cli_maintain("--salient")
            self._untouched()
            # A fresh --salient index defaults to text-only; an explicit --containers is refused.
            fresh = self.index.parent / "fresh-salient"
            with self.assertRaisesRegex(SystemExit, self.REFUSAL):
                self._run(cli.main, ["maintain", str(self.root), "--index", str(fresh), "--encoder", "hashing",
                                     "--salient", "--containers"])
            self.assertFalse((fresh / "manifest.json").exists())

    def test_preflight_rejections_leave_existing_tier1_bindings_and_pin_identical(self):
        """Mixed corpus (raw + container) with an EXISTING attached Tier-1 bank: every Tier-1 / salient
        preflight refusal leaves the bank, its binding link, the manifest and both pin digests
        byte-identical (the bank is attached, so a commit WOULD have revoked into it)."""
        kv = _attach_genesis_bank(self.index)
        link = (self.index / atlas_main.TIER1_LINK).read_bytes()
        bank = _file_tree(kv)
        self.assertTrue(bank)
        pin = wave1c._compute_pin_digest(self.atlas().head().payload)
        content = mcp_orient.snapshot_content_digest(AtlasSnapshot.load(self.index))

        def identical():
            self.assertEqual(self.manifest_bytes(), self.before)
            self.assertEqual((self.index / atlas_main.TIER1_LINK).read_bytes(), link)
            self.assertEqual(_file_tree(kv), bank)
            self.assertEqual(wave1c._compute_pin_digest(self.atlas().head().payload), pin)
            self.assertEqual(mcp_orient.snapshot_content_digest(AtlasSnapshot.load(self.index)), content)
            self.assertFalse((self.index / cli.SALIENT_FILE).exists())

        model = self.index.parent / "no-model"
        with mock.patch.object(atlas_main, "_make_kv_reader", side_effect=AssertionError("reader loaded")):
            for flags in (["--kv-model", str(model)], ["--deep", "--kv-model", str(model)]):
                with self.subTest(flags=flags), self.assertRaisesRegex(SystemExit, self.REFUSAL):
                    self.main_sync(*flags)
                identical()
        with mock.patch.object(cli, "_token_encoder_for", side_effect=AssertionError("token encoder loaded")):
            with self.assertRaisesRegex(SystemExit, self.REFUSAL):
                self.cli_maintain("--salient")
            identical()
        # Non-vacuous: without Tier-1 / salient flags the pending edit commits AND revokes into the bank.
        self.main_sync()
        self.assertNotEqual(self.manifest_bytes(), self.before)
        self.assertNotEqual(_file_tree(kv), bank)
        self.assertEqual((self.index / atlas_main.TIER1_LINK).read_bytes(), link)

    def _text_only_index_then_new_container(self):
        """A policy-ON index with NO live derived source yet: only the "this sync admits a container"
        clause can refuse (the live-derived clause has nothing to see)."""
        shutil.rmtree(self.index)
        (self.root / "memo.docx").unlink()
        self.cli_maintain()
        meta = self.meta()
        self.assertEqual((meta["format"], meta["include_containers"]), (snap_mod.FORMAT_V3, True))
        self.before = self.manifest_bytes()
        self.write("new.docx", _docx("A brand new memo about alpacas"))

    def test_tier1_preflight_refuses_a_newly_admitted_container(self):
        self._text_only_index_then_new_container()
        model = self.index.parent / "no-model"
        with mock.patch.object(atlas_main, "_make_kv_reader", side_effect=AssertionError("reader loaded")):
            with self.assertRaisesRegex(SystemExit, self.REFUSAL):
                self.main_sync("--kv-model", str(model))
        self._untouched()

    def test_salient_preflight_refuses_a_newly_admitted_container(self):
        self._text_only_index_then_new_container()
        with mock.patch.object(cli, "_token_encoder_for", side_effect=AssertionError("token encoder loaded")):
            with self.assertRaisesRegex(SystemExit, self.REFUSAL):
                self.cli_maintain("--salient")
        self._untouched()


class CrossIndexMaintainTests(unittest.TestCase):
    """`maintain(..., persist_dir=...)` never overwrites an index it is not bound to: a foreign existing index is
    rejected before staging and left byte-for-byte untouched; a brand-new directory publishes only while absent."""

    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        root = Path(td.name)
        self.a, self.b, self.c = root / "A", root / "B", root / "C"
        self.enc = HashingEncoder(dim=32)
        for d, tag in ((self.a, "alpha"), (self.b, "bravo")):
            docs = [(f"{tag}{i}.txt", f"{tag} body {i} about topic {i * 3}\n".encode()) for i in range(4)]
            AtlasSnapshot.build_from_sources(docs, self.enc, enable_moments=False).save(d)
        self.edit = [("alpha9.txt", b"alpha brand new unit body nine\n")]

    def test_loaded_atlas_never_maintains_into_a_foreign_index(self):
        a_before, b_before = _file_tree(self.a), _file_tree(self.b)
        live = Atlas.load(self.a, encoder=self.enc)
        head = live.head()
        with self.assertRaisesRegex(ValueError, "never bound"):
            live.maintain(add_or_edit_sources=self.edit, persist_dir=self.b)  # an unrelated existing index
        self.assertEqual(_file_tree(self.b), b_before)
        self.assertEqual(_file_tree(self.a), a_before)
        self.assertIs(live.head(), head)  # nothing staged, nothing fenced: A still serves
        self.assertTrue(live.orient("alpha body", k=2).pointers)
        live.maintain(add_or_edit_sources=self.edit, persist_dir=self.a)  # its own index still maintains
        self.assertIn("alpha9.txt", AtlasSnapshot.load(self.a).active_source_ids())
        a_after = _file_tree(self.a)
        # A brand-new directory is a first publication (absent manifest): it publishes; A and B stay untouched.
        live.maintain(add_or_edit_sources=[("alpha8.txt", b"alpha eighth new body\n")], persist_dir=self.c)
        self.assertIn("alpha8.txt", AtlasSnapshot.load(self.c).active_source_ids())
        self.assertEqual((_file_tree(self.a), _file_tree(self.b)), (a_after, b_before))

    def test_first_publication_requires_an_absent_manifest(self):
        b_before = _file_tree(self.b)
        fresh = Atlas(AtlasSnapshot(dim=self.enc.dim, encoder_id=self.enc.model_id), self.enc)
        with self.assertRaisesRegex(ValueError, "never bound"):
            fresh.maintain(add_or_edit_sources=self.edit, rotate_epoch=True, persist_dir=self.b)
        self.assertEqual(_file_tree(self.b), b_before)
        # The pre-check races a peer that creates the index: the seeded absent-manifest CAS still refuses.
        racing = Atlas(AtlasSnapshot(dim=self.enc.dim, encoder_id=self.enc.model_id), self.enc)
        with mock.patch("atlas.engine._disk_manifest_token", return_value=None), \
                self.assertRaises(snap_mod.SnapshotConflict):
            racing.maintain(add_or_edit_sources=self.edit, rotate_epoch=True, persist_dir=self.b)
        self.assertEqual(_file_tree(self.b), b_before)
        fresh.maintain(add_or_edit_sources=self.edit, rotate_epoch=True, persist_dir=self.c)  # truly new: publishes
        self.assertEqual(AtlasSnapshot.load(self.c).active_source_ids(), {"alpha9.txt"})

    def test_pinned_destination_identity_shift_never_reaches_column_staging(self):
        """P0: maintain() pins the destination identity and its CAS base at entry and passes both to save(). A
        foreign index appearing at a first-time destination while `_disk_key` re-resolves it elsewhere (the
        mocked directory-identity race that used to skip the CAS) fails closed before any column is staged; a
        shift that lands during staging fails before the commit hook and the manifest swap."""
        real_key, real_marker, real_maintain = snap_mod._disk_key, snap_mod._write_owner_marker, \
            AtlasSnapshot._maintain_in_place
        staged: list[Path] = []

        def staging_spy(directory, *a, **k):
            staged.append(Path(directory))
            return real_marker(directory, *a, **k)

        def foreign_appears(snap, *a, **k):  # a peer publishes an unrelated index at C mid-maintain
            out = real_maintain(snap, *a, **k)
            AtlasSnapshot.build_from_sources([("bravo0.txt", b"foreign bravo body\n")], self.enc,
                                             enable_moments=False).save(self.c)
            staged.clear()  # the peer's own staging is not ours
            return out

        for shift in (True, False):
            with self.subTest(identity_shift=shift):
                shutil.rmtree(self.c, ignore_errors=True)
                staged.clear()
                live = Atlas.load(self.a, encoder=self.enc)
                head = live.head()
                shifted = (lambda d: real_key(d) + "#shifted") if shift else real_key
                with mock.patch.object(AtlasSnapshot, "_maintain_in_place", foreign_appears), \
                        mock.patch.object(snap_mod, "_disk_key", shifted), \
                        mock.patch.object(snap_mod, "_write_owner_marker", staging_spy), \
                        self.assertRaises(snap_mod.SnapshotConflict):
                    live.maintain(add_or_edit_sources=self.edit, persist_dir=self.c)
                self.assertEqual(staged, [])  # column staging was never reached
                c_tree = _file_tree(self.c)
                self.assertEqual(AtlasSnapshot.load(self.c).active_source_ids(), {"bravo0.txt"})  # foreign intact
                self.assertEqual(_file_tree(self.c), c_tree)
                self.assertIs(live.head(), head)
        # The explicit CAS base alone (no pinned key) still refuses a foreign manifest under a shifted key.
        shutil.rmtree(self.c, ignore_errors=True)
        AtlasSnapshot.build_from_sources([("bravo0.txt", b"foreign bravo body\n")], self.enc,
                                         enable_moments=False).save(self.c)
        c_tree, staged[:] = _file_tree(self.c), []
        own = AtlasSnapshot.build_from_sources(self.edit, self.enc, enable_moments=False)
        with mock.patch.object(snap_mod, "_disk_key", lambda d: real_key(d) + "#shifted"), \
                mock.patch.object(snap_mod, "_write_owner_marker", staging_spy), \
                self.assertRaisesRegex(snap_mod.SnapshotConflict, "created concurrently"):
            own.save(self.c, expected_manifest_token=snap_mod._ABSENT_MANIFEST_TOKEN)
        self.assertEqual((staged, _file_tree(self.c)), ([], c_tree))
        # A shift landing DURING staging: refused after the columns are staged, before the hook and the swap.
        shutil.rmtree(self.c, ignore_errors=True)
        staged.clear()
        hooked: list[int] = []
        live = Atlas.load(self.a, encoder=self.enc)
        late = lambda d: real_key(d) + ("#shifted" if staged else "")  # noqa: E731
        with mock.patch.object(snap_mod, "_disk_key", late), \
                mock.patch.object(snap_mod, "_write_owner_marker", staging_spy), \
                self.assertRaisesRegex(snap_mod.SnapshotConflict, "after staging"):
            live.maintain(add_or_edit_sources=self.edit, persist_dir=self.c, before_commit=lambda: hooked.append(1))
        self.assertEqual((len(staged), hooked), (1, []))
        self.assertFalse((self.c / "manifest.json").exists())  # nothing published
        self.assertFalse(any(p.name.startswith("arrays") for p in self.c.iterdir()))  # staged set removed


    def test_publication_identity_and_manifest_cas_hold_through_the_commit_hook(self):
        """P0: a foreign manifest (existing index or first publication), a directory swap, or a destination
        re-resolution landing DURING the commit hook (`before_replace`) is refused right before the swap: nothing
        is published, the foreign manifest is never overwritten, and the live head keeps serving."""
        real_ident, real_key = snap_mod._dir_identity, snap_mod._disk_key
        foreign = (self.b / "manifest.json").read_bytes()
        cases = (
            ("foreign manifest over an existing index", self.a, None, None),
            ("foreign manifest at a first publication", self.c, None, None),
            ("directory swapped", self.a,
             lambda hooked: (lambda d: (real_ident(d)[0], real_ident(d)[1] + (1 if hooked else 0))), None),
            ("destination re-resolved", self.a, None,
             lambda hooked: (lambda d: real_key(d) + ("#shifted" if hooked else ""))),
        )
        for name, dest, ident, key in cases:
            with self.subTest(name):
                shutil.rmtree(self.c, ignore_errors=True)
                before = (dest / "manifest.json").read_bytes() if (dest / "manifest.json").exists() else None
                live = Atlas.load(self.a, encoder=self.enc)
                head = live.head()
                hooked: list[int] = []

                def hook() -> None:
                    hooked.append(1)
                    if ident is None and key is None:  # a writer bypassing the lock publishes mid-hook
                        (dest / "manifest.json").write_bytes(foreign)

                ident_now = (lambda d: ident(bool(hooked))(d)) if ident else real_ident  # noqa: B023
                key_now = (lambda d: key(bool(hooked))(d)) if key else real_key  # noqa: B023
                with mock.patch.object(snap_mod, "_dir_identity", ident_now), \
                        mock.patch.object(snap_mod, "_disk_key", key_now), \
                        self.assertRaisesRegex(snap_mod.SnapshotConflict, "before manifest replace"):
                    live.maintain(add_or_edit_sources=self.edit, persist_dir=dest, before_commit=hook)
                self.assertEqual(hooked, [1])  # the hook really ran: the post-hook re-check refused the swap
                want = foreign if ident is None and key is None else before
                self.assertEqual((dest / "manifest.json").read_bytes(), want)  # never overwritten
                self.assertIs(live.head(), head)
                self.assertFalse(any(p.name.endswith(".tmp") for p in dest.iterdir()))  # temp manifest removed
                if before is not None:
                    (dest / "manifest.json").write_bytes(before)  # undo the simulated foreign publication
        self.assertEqual(AtlasSnapshot.load(self.a).active_source_ids(), {f"alpha{i}.txt" for i in range(4)})

if __name__ == "__main__":
    unittest.main()
