"""PDF and DOCX custody: real containers, exact derived spans, and hostile archives that fail closed."""
import hashlib
import io
import struct
import warnings
import zipfile

import fitz
import pytest

from atlas import _open_guard, extract
from atlas.__main__ import main as atlas_main
from atlas.chunk import chunk_bytes
from atlas.embed import HashingEncoder
from atlas.engine import Atlas
from atlas.extract import ContainerExtractionError, SpanVerificationError, extract_docx, extract_pdf, verify_derived_span
from atlas.snapshot import AtlasSnapshot

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def run(text):
    return f'<w:r><w:t xml:space="preserve">{text}</w:t></w:r>'


def docx(*paragraphs, extra=(), decl='<?xml version="1.0" encoding="UTF-8"?>', name=extract.DOCX_PART,
         compression=zipfile.ZIP_DEFLATED):
    body = "".join(f"<w:p>{p}</w:p>" for p in paragraphs)
    xml = f'{decl}<w:document xmlns:w="{W_NS}"><w:body>{body}</w:body></w:document>'.encode()
    buf = io.BytesIO()
    with warnings.catch_warnings(), zipfile.ZipFile(buf, "w") as zf:
        warnings.simplefilter("ignore")  # duplicate part names are a fixture
        for part, data in ((name, xml), *extra):
            zf.writestr(part, data, compress_type=compression)
    return buf.getvalue()


def pdf(*pages, **save):
    doc = fitz.open()
    for text in pages:
        doc.new_page().insert_text((72, 72), text)
    data = doc.tobytes(**save)
    doc.close()
    return data


def patch_central(data, offset, fmt, value):
    """Forge one field of the first central-directory record."""
    out = bytearray(data)
    struct.pack_into(fmt, out, out.index(b"PK\x01\x02") + offset, value)
    return bytes(out)


def test_docx_text_excludes_deletions_and_side_parts():
    raw = docx(run("Alpha café"), "", "<w:del>" + run("gone") + "</w:del>",
               run("keep ") + "<w:ins>" + run("inserted") + "</w:ins><w:del>" + run("removed") + "</w:del>",
               run("Tail 日本"), extra=(("word/header1.xml", b"HEADER"), ("word/comments.xml", b"COMMENT")))
    ext = extract_docx(raw)
    assert [(s.locator, s.utf8_bytes.decode()) for s in ext.segments] == [
        ("docx:para=0", "Alpha café"), ("docx:para=3", "keep inserted"), ("docx:para=4", "Tail 日本")]
    assert (ext.file_sha256, ext.total_paragraphs, ext.extracted_paragraphs) == (sha(raw), 5, 3)
    assert (dict(ext.excluded_parts)["headers"], dict(ext.excluded_parts)["comments"]) == (1, 1)


def test_docx_text_keeps_non_breaking_hyphens_and_moved_text_once():
    move = lambda op, text: f"<w:{op}>{run(text)}</w:{op}>"
    marks = lambda op: f"<w:{op}RangeStart w:id='1' w:name='m'/>", lambda op: f"<w:{op}RangeEnd w:id='1'/>"
    raw = docx('<w:r><w:t>Pay within 10</w:t><w:noBreakHyphen/><w:t>20 days.</w:t></w:r>',  # as LibreOffice and Word save it
               marks[0]("moveFrom") + move("moveFrom", "Keep it secret.") + marks[1]("moveFrom"), run("Part B."),
               marks[0]("moveTo") + move("moveTo", "Keep it secret.") + marks[1]("moveTo"),
               run("The fee is ") + move("moveFrom", "never ") + run("due."),
               "<w:moveTo>" + run("kept") + "<w:del>" + run(" cut") + "</w:del></w:moveTo>")
    assert [(s.locator, s.utf8_bytes.decode()) for s in extract_docx(raw).segments] == [
        ("docx:para=0", "Pay within 10-20 days."), ("docx:para=2", "Part B."), ("docx:para=3", "Keep it secret."),
        ("docx:para=4", "The fee is due."), ("docx:para=5", "kept")]


def alternatives(*choices, fallback=""):
    """One thing stored for several programs: `choices` are (the formats it requires, its XML)."""
    office = "http://schemas.microsoft.com/office/word"
    spaces = (f'xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006" xmlns:wps="{office}/2010/wordprocessingShape" '
              f'xmlns:w16se="{office}/2015/wordml/symex" xmlns:later="urn:a-later-word"')
    held = "".join(f'<mc:Choice Requires="{requires}">{xml}</mc:Choice>' for requires, xml in choices)
    return f"<mc:AlternateContent {spaces}>{held}<mc:Fallback>{fallback}</mc:Fallback></mc:AlternateContent>"


def test_docx_text_gives_a_text_box_once():
    box = lambda new, old: f"<w:r>{alternatives(('wps', new), fallback=old)}</w:r>"
    held = lambda text: f"<w:txbxContent><w:p>{text}</w:p></w:txbxContent>"
    fee, inner = held(run("Fee: 500")), box(held(run("Inner")), held(run("Inner")))
    raw = docx(run("Terms.") + box(fee, fee) + run(" End."),
               box("<w:drawing/>", held(run("Only for older programs"))) + run("After the picture."),  # Word shows the picture
               box(held(run("Outer") + inner), held(run("Outer") + inner)),
               run("A") + "<w:r><w:ptab/><w:t>B</w:t><w:cr/><w:t>C</w:t></w:r>")
    texts = [s.utf8_bytes.decode() for s in extract_docx(raw).segments]
    assert texts.count("Fee: 500") == texts.count("After the picture.") == 1 and not any("older" in t for t in texts)
    assert "".join(texts).count("Outer") == "".join(texts).count("Inner") == 1 and "Terms. End." in texts and texts[-1] == "A\tB\nC"


@pytest.mark.parametrize("choices, shown", [
    ([("wps", "first"), ("w16se", "second")], "first"),
    ([("later", "first"), ("wps", "second")], "second"),
    ([("wps later", "first"), ("wps w16se", "second"), ("wps", "third")], "second"),
    ([("wps", ""), ("w16se", "second")], ""),
    ([("later", "first"), ("undeclared", "second"), ("", "third")], "fallback"),
], ids=["both-understood", "first-not-understood", "all-required-must-be-understood", "understood-without-text", "none-understood"])
def test_only_the_choice_that_word_shows_is_read_and_searched(choices, shown):
    key = "AKIA" + "QX7ZJ2MNPR5TVWK3"
    shared = alternatives(*((requires, run(f"The {text} version. ") if text else "<w:r><w:drawing/></w:r>") for requires, text in choices), fallback=run("The fallback version. "))
    raw = docx(shared + run("Use " + key[:8]) + f"<w:ins>{run(' or ')}</w:ins>" + run(key[8:] + " today."))
    segments, shown = extract_docx(raw).segments, f"The {shown} version. " if shown else ""
    assert [s.utf8_bytes.decode() for s in segments] == [f"{shown}Use {key[:8]} or {key[8:]} today."]
    # the guard puts a key together from before a change, and marks its pieces where the extracted text has them
    found = _open_guard.guard_document(raw, source_id="a.docx", segments=segments)
    left = _open_guard.masked(found.joined, found.secrets).decode()
    assert f"{shown}Use " in left and " today." in left and key[:8] not in left and key[8:] not in left


def test_hostile_or_damaged_containers_are_rejected():
    good, filler = docx(run("integrity")), "<w:p/>" * (extract.MAX_XML_BYTES // 6 + 16)
    crc = zipfile.ZipFile(io.BytesIO(good)).getinfo(extract.DOCX_PART).CRC
    secret = dict(encryption=fitz.PDF_ENCRYPT_AES_256, owner_pw="owner")
    for reason, reader, raw in (
            ("corrupt_docx", extract_docx, b"not a zip"),
            ("corrupt_docx", extract_docx, docx(run("x"), name="word/other.xml")),
            ("corrupt_docx", extract_docx, docx(run("x"), extra=((extract.DOCX_PART, b"<x/>"),))),
            ("corrupt_docx", extract_docx, patch_central(good, 16, "<I", crc ^ 0xFFFFFFFF)),
            ("encrypted_docx", extract_docx, patch_central(good, 8, "<H", 1)),
            ("unsupported_docx", extract_docx, docx(run("x"), compression=zipfile.ZIP_BZIP2)),
            ("resource_limit_docx", extract_docx, docx(filler)),  # decompression bomb
            ("corrupt_pdf", extract_pdf, b"definitely not a pdf"),
            ("corrupt_pdf", extract_pdf, pdf("Some text", "More text")[:400]),
            ("encrypted_pdf", extract_pdf, pdf("secret", permissions=0, **secret)),
            ("encrypted_pdf", extract_pdf, pdf("secret", user_pw="user", **secret))):
        with pytest.raises(ContainerExtractionError) as err:
            reader(raw)
        assert err.value.reason == reason
    with pytest.raises(ContainerExtractionError):
        extract_docx(docx(run("x"), decl="<!DOCTYPE x>"))


@pytest.mark.parametrize("raw,reader,locator", [
    (docx(run("naïve 日本 text")), extract_docx, "docx:para=0"),
    (pdf("Cover", "naïve café text"), extract_pdf, "pdf:page=1")], ids=["docx", "pdf"])
def test_derived_spans_verify_exactly_or_not_at_all(raw, reader, locator):
    ext = reader(raw)
    text = {s.locator: s.utf8_bytes for s in ext.segments}[locator]
    start, end = text.index("ï".encode()), text.index(b" text")
    good = dict(file_sha256=sha(raw), extractor_spec_sha256=ext.extractor_spec_sha256, locator=locator,
                utf8_start=start, utf8_end=end, derived_span_sha256=sha(text[start:end]))
    assert verify_derived_span(raw, **good) == text[start:end]
    for reason, change in (
            ("file_sha256_mismatch", {"file_sha256": "0" * 64}),
            ("extractor_spec_mismatch", {"extractor_spec_sha256": "f" * 64}),
            ("locator_missing", {"locator": locator[:-1] + "9"}), ("unknown_locator", {"locator": locator + " "}),
            ("offset_type", {"utf8_start": True}), ("offset_range", {"utf8_end": len(text) + 1}),
            ("utf8_boundary", {"utf8_start": start + 1}), ("derived_span_sha256_mismatch", {"derived_span_sha256": sha(b"")})):
        with pytest.raises(SpanVerificationError) as err:
            verify_derived_span(raw, **{**good, **change})
        assert err.value.reason == reason


def test_stray_nul_keeps_raw_span_custody():
    data = bytearray(b"stray nul ledger reconciliation line\n" * 80)
    data[1500] = 0
    for u in chunk_bytes("notes.txt", bytes(data)):
        span = bytes(data[u.byte_start:u.byte_end])
        assert (u.sha256, u.text) == (sha(span), span.decode().replace("\x00", " "))


def test_index_serves_added_containers_and_forgets_removed_ones(tmp_path, capsys):
    corpus, idx = tmp_path / "corpus", tmp_path / "idx"
    corpus.mkdir()
    (corpus / "a.txt").write_bytes(b"text only bootstrap about orchards\n" * 4)
    (corpus / "wool.pdf").write_bytes(pdf("Alpaca shearing season notes"))
    (corpus / "farm.docx").write_bytes(docx(run("Quarterly llama revenue grew")))
    atlas_main(["build", str(corpus), "--out", str(idx), "--encoder", "hash", "--dim", "64"])
    ask = lambda q: Atlas.load(idx, HashingEncoder(dim=64, version=2)).orient(q, k=4, empty_seed_floor=0.0).pointers
    hit = next(p for p in ask("alpaca shearing season") if p.source_id == "wool.pdf")
    raw = (corpus / "wool.pdf").read_bytes()
    assert b"Alpaca" in verify_derived_span(raw, **{f: getattr(hit, f) for f in (
        "file_sha256", "extractor_spec_sha256", "locator", "utf8_start", "utf8_end", "derived_span_sha256")})
    (corpus / "wool.pdf").unlink()
    atlas_main(["maintain", str(idx), "--sync", str(corpus)])
    assert AtlasSnapshot.load(idx).active_source_ids() == {"a.txt", "farm.docx"}
    assert "wool.pdf" not in {p.source_id for p in ask("alpaca shearing season")}
