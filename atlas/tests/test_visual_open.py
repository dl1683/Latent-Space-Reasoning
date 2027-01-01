"""Bounds, secret checks and live note/link verification of rendered images and PDF pages, on real files."""
import hashlib
import io
import os
import random
import re
import struct
import time

import fitz
import pytest
from PIL import Image

from atlas import media_obs, visual_open as vo
from atlas.chunk import _luhn_ok

CITATION = "24/13.03.00/2024-2025"
LINES = f"Reserve requirements\nCircular {CITATION} applies.\nSee No.{CITATION}, on 5000x3000pt sheets."
sha = lambda raw: hashlib.sha256(raw).hexdigest()


def picture(size=(64, 48), fmt="PNG", noise=False, **save):
    im = Image.frombytes("RGB", size, random.Random(7).randbytes(3 * size[0] * size[1])) if noise else Image.new("RGB", size, "teal")
    out = io.BytesIO()
    im.save(out, fmt, **save)
    return out.getvalue()


def pdf(*pages, size=(595, 842), image_on=()):
    doc = fitz.open()
    for n, text in enumerate(pages):
        page = doc.new_page(width=size[0], height=size[1])
        if text:
            page.insert_text((40, 60), text, fontsize=9)
        if n in image_on:
            page.insert_image(fitz.Rect(100, 200, 200, 300), stream=picture())
    return doc.tobytes()


def pdf_with_text_form():
    with fitz.open() as form:
        form_page = form.new_page(width=200, height=200)
        form_page.insert_text((20, 40), "Text inside a Form XObject")
        form_raw = form.tobytes()
    with fitz.open(stream=form_raw, filetype="pdf") as form, fitz.open() as doc:
        page = doc.new_page(width=300, height=300)
        page.insert_text((20, 30), "Ordinary extracted page text")
        page.show_pdf_page(fitz.Rect(20, 50, 220, 250), form, 0)
        return doc.tobytes()


def show(raw, **kw):
    return vo.render_image("a.png", io.BytesIO(raw), len(raw), raw_sha256=sha(raw), **{"allow_uninspected_visual": True, **kw})


def page_of(raw, page=0, **kw):
    return vo.render_pdf_page("a.pdf", raw, page, raw_sha256=sha(raw), **kw)


def refused(reason, fn, *args, **kw):
    with pytest.raises(vo.VisualOpenError) as caught:
        fn(*args, **kw)
    assert caught.value.reason == reason, caught.value


def vp8x(width, height):
    return b"RIFF" + struct.pack("<I", 22) + b"WEBPVP8X" + struct.pack("<II", 10, 0) + (width - 1).to_bytes(3, "little") + (
        height - 1).to_bytes(3, "little")


def png_header(width, height):
    return b"\x89PNG\r\n\x1a\n\0\0\0\x0dIHDR" + struct.pack(">II", width, height) + b"\x08\x02\0\0\0"


@pytest.mark.parametrize("fmt, save", [("PNG", {}), ("JPEG", {}), ("JPEG", {"progressive": True, "icc_profile": b"i" * 150_000}),
                                       ("WEBP", {}), ("WEBP", {"lossless": True}), ("WEBP", {"exif": b"Exif\0\0" + b"e" * 90})])
def test_header_size_agrees_with_the_decoder(fmt, save):
    raw = picture((301, 77), fmt, **save)
    assert vo.image_header_size(io.BytesIO(raw), len(raw)) == (fmt, 301, 77)
    found = show(raw)
    assert (found.width, found.height, found.pixels) == (301, 77, "uninspected") and found.png_sha256 == sha(found.png)


def test_oversized_images_are_refused_before_any_decoder_exists(tmp_path, monkeypatch):
    psutil = pytest.importorskip("psutil")
    big = tmp_path / "big.webp"
    with open(big, "wb") as fh:
        fh.write(vp8x(10, 10))
        fh.truncate(vo.MAX_INPUT_BYTES + 1)

    def attempt():
        with open(big, "rb") as fh:
            refused("visual_input_too_large", vo.render_image, "big.webp", fh, os.fstat(fh.fileno()).st_size,
                    raw_sha256="0" * 64, allow_uninspected_visual=True)
            assert fh.tell() == 0  # not one byte was read
        for raw in (png_header(5000, 4000), vp8x(5000, 4000), png_header(0, 9), png_header(9, 0)):
            refused("visual_input_too_large", show, raw)

    monkeypatch.setattr(Image, "open", lambda *a, **k: pytest.fail("a decoder was constructed"))
    attempt()  # loads what the refusal path imports
    before = psutil.Process().memory_info().rss
    for _ in range(20):
        attempt()
    assert psutil.Process().memory_info().rss - before < 2 * 1024 * 1024


def test_malformed_images_are_refused():
    good = picture()
    for raw in (b"", good[:20], b"\xff\xd8\xff\xda\x00\x04", vp8x(9, 9), good[:60]):
        refused("visual_input_malformed", show, raw)
    refused("visual_unsupported_type", show, b"GIF89a" + b"\0" * 40)
    refused("stale_source", vo.render_image, "a.png", io.BytesIO(good), len(good), raw_sha256="0" * 64, allow_uninspected_visual=True)


def test_large_image_is_scaled_upright_and_stripped():
    im = Image.new("RGBA", (4000, 3000), (255, 0, 0, 0))
    out = io.BytesIO()
    exif = Image.Exif()
    exif[0x0112] = 6
    im.save(out, "PNG", exif=exif, icc_profile=b"private")
    found = show(out.getvalue())
    assert found.height > found.width and found.height <= vo.MAX_EDGE and found.width * found.height <= vo.MAX_PIXELS
    with Image.open(io.BytesIO(found.png)) as shown:
        assert shown.getpixel((5, 5)) == (255, 255, 255) and not shown.info and not shown.getexif()  # no hidden red


def test_payload_is_reduced_once_then_refused():
    found = show(picture((700, 700), noise=True))
    assert found.quantized and len(found.png) <= vo.MAX_PNG_BYTES
    assert found.png == show(picture((700, 700), noise=True)).png
    refused("visual_payload_too_large", show, picture((1700, 1700), noise=True))


def test_page_render_stays_inside_the_exact_integer_box():
    raw = pdf("Plan", size=(2000, 2000))
    for dpi in (120, 150):
        found = page_of(raw, dpi=dpi)
        assert found.width == found.height <= 1724 and found.width * found.height <= 3_000_000
        assert found.effective_dpi < dpi
    assert page_of(pdf("Plan"), dpi=150).effective_dpi == 150.0
    rng = random.Random(3)
    for _ in range(300):
        rect = fitz.Rect(0, 0, rng.uniform(1, 14400), rng.uniform(1, 14400))
        scale, width, height = vo.fit_page_scale(rect, 150)
        assert max(width, height) <= 2048 and width * height <= 3_000_000 and scale > 0


def test_page_arguments_are_refused():
    raw = pdf("Plan")
    for dpi in (300, 151, 0, 120.0, True):
        refused("visual_dpi_refused", page_of, raw, dpi=dpi)
    for page in ([0, 1], "0", True, None):
        refused("visual_single_page_only", page_of, raw, page)
    for page in (1, -1):
        refused("visual_page_out_of_range", page_of, raw, page)
    refused("visual_input_too_large", vo.render_pdf_page, "a.pdf", bytes(vo.MAX_INPUT_BYTES + 1), 0, raw_sha256="0" * 64)
    refused("visual_input_malformed", page_of, b"%PDF-1.4 nothing")
    refused("stale_source", vo.render_pdf_page, "a.pdf", raw, 0, raw_sha256="0" * 64)
    refused("stale_source", page_of, raw, scan=vo.scan_pdf_text(pdf("Other")))
    for w, h in ((float("nan"), 9), (float("inf"), 9), (0, 9), (9, -1)):
        box = type("Box", (tuple,), {"width": w, "height": h})((0, 0, w, h))
        refused("visual_input_malformed", vo.fit_page_scale, box, 120)


def test_benign_citations_render_and_near_secrets_do_not():
    found = page_of(pdf(LINES))
    assert found.pixels == "text_scanned" and Image.open(io.BytesIO(found.png)).size == (found.width, found.height)
    card = next(f"4111/11.11.11/1111-111{d}" for d in range(10) if _luhn_ok(f"41111111111111111{d}"))
    tail = next(f"1111 111{d}" for d in range(10) if _luhn_ok(f"202420251111111{d}"))
    for text in ("password=5000x3000pt", f"secret: {CITATION}", f"token={CITATION}", f"token: No.{CITATION}", "key=5000x3000pt", f"key={CITATION}",
                 f"api_key:\n  {CITATION}", f"token:\nNo.{CITATION}", f"Password\n{CITATION}", f"Authorization: Bearer {CITATION}",
                 f"accessKey: {CITATION}", "secret:\n\n  s3cr3tvalue99", "password:\r\n  'hunter2hunter2'", "DB_PASSWORD=hunter2hunter2",
                 "ghp_abcdefghijklmnopqrstuvwxyz0123456789", "-----BEGIN PRIVATE KEY-----\nMIIBVQ\n5000x3000pt\n-----END PRIVATE KEY-----",
                 card, "4111 1111 1111 1111", "4111 1111/1111 1111", "4111-1111\n1111 1111", "3782 822463\n10005"):
        safe, hits = vo.redact_visual_text(f"Se\u00e7\u00e3o\n{text}")
        assert hits and vo.secret_spans(text.encode()) and not re.search("[0-9]|MII|ghp", safe) and safe.startswith("Se\u00e7\u00e3o\n"), text
        refused("secret_refused", page_of, pdf(text), allow_uninspected_visual=True)
    for text, secret in ((f"{CITATION}\n{tail}", f"2024-2025\n{tail}"),  # a card number that starts in a citation
                         ("10.1016/j.cell.2024.01.001 token=abcd1234efgh5678", "token=abcd1234efgh5678")):
        assert vo.secret_spans(text.encode()) == ((text.index(secret), len(text)),)
        refused("secret_refused", page_of, pdf(text), allow_uninspected_visual=True)


def test_ordinary_text_is_no_secret():
    for text in (LINES, f"({CITATION}).", f"{CITATION}/99", f"a{CITATION}", f"x-{CITATION}", f"{CITATION}\u20131",
                 "Modeltheagents,incentives,bottlenecks,andfeedbackloopsbeforemodelingthemarket",  # words read without spaces
                 "Abenchmarkisonlyuseful\nuntil the budget runs out", "Contract 47QTCA24D004L, SIN 511210STLOC",
                 "Key: growth\nKey: 2024-2025", "The secret:\nnonlinearity of the benchmark", "Every token:\na budget of 4096",
                 "Token\n2024-2025", "Password\nrequired", "max_tokens: 128000000", "primary_key: customer_id_2024", "key = [expand(k0), expand(k1)]", "api_key:\n  <YOUR_KEY_2024>",
                 "2021 2022\n2023 2024", "1000\n2000\n3000\n4000", "4111\n\n1111\n\n1111\n\n1111", "4111 1111 1111 1112", "4.111111111111111", "10.0.0.1/255.255.255.0"):
        assert vo.secret_spans(text.encode()) == () and vo.redact_visual_text(text) == (text, 0), text


def test_a_search_for_secrets_that_fails_shows_nothing(monkeypatch):
    monkeypatch.setattr("atlas.chunk._path_compact_pan_v3", lambda text: 1 / 0)
    assert vo.secret_spans(b"No. 1/2/3") == ((0, 9),) and vo.redact_visual_text("No. 1/2/3") == (" " * 9, 1) and vo.secret_spans(b"") == ()


def test_searching_hostile_text_for_secrets_takes_linear_time():
    for part in ("key=", "password=", "password\n", "api_key-", "1111\n", "1.1/", "1-"):
        start = time.perf_counter()
        vo.secret_spans((part * 200_000)[:400_000].encode())
        assert time.perf_counter() - start < 20, part  # quadratic would take minutes


def test_a_page_with_a_secret_is_refused_even_on_request():
    mixed = pdf(LINES + "\npassword=hunter2hunter2", LINES)
    refused("secret_refused", page_of, mixed, allow_uninspected_visual=True)
    for text in ("password=5000x3000pt", f"secret: {CITATION}", f"token={CITATION}", f"key={CITATION}"):
        refused("secret_refused", page_of, pdf(text), allow_uninspected_visual=True)
    assert page_of(mixed, 1).pixels == "text_scanned"
    across = pdf("Intro\nsecret:", "  s3cr3tvalue99", "End")  # the credential runs over a page break
    scan = vo.scan_pdf_text(across)
    assert scan.secret_pages == {0, 1}
    for page in (0, 1):
        refused("secret_refused", page_of, across, page, scan=scan)
    assert page_of(across, 2, scan=scan)
    for first, second in (("4111 1111", "1111 1111"), ("3782 822463", "10005")):  # so does a card number
        assert vo.scan_pdf_text(pdf(first, second, "End")).secret_pages == {0, 1}
    for name in (".env", "conf/.env", "id_rsa", "password=x.png"):
        refused("secret_refused", vo.render_image, name, io.BytesIO(picture()), 9, raw_sha256="0" * 64,
                allow_uninspected_visual=True, inspection="clean", full_page_inspected=True)


def test_pixels_nobody_inspected_need_consent():
    mixed, scanned = pdf(LINES, image_on=(0,)), pdf("", image_on=(0,))
    for call in (lambda **kw: page_of(mixed, **kw), lambda **kw: page_of(scanned, **kw),
                 lambda **kw: show(picture(), **{"allow_uninspected_visual": False, **kw})):
        refused("visual_uninspected_pixels", call)
        for whole in (False, True):
            refused("secret_refused", call, inspection="secret", full_page_inspected=whole, allow_uninspected_visual=True)
        assert call(inspection="clean", full_page_inspected=True).pixels == "inspected"
        for partial in ({"inspection": "clean"}, {"inspection": "clean", "full_page_inspected": 1}, {"full_page_inspected": True}):
            refused("visual_uninspected_pixels", call, **partial)  # a part of the picture vouches for nothing
            assert call(**partial, allow_uninspected_visual=True).pixels == "uninspected"
        assert call(allow_uninspected_visual=True).pixels == "uninspected"


def test_text_plus_form_without_raster_requires_pixel_inspection():
    raw = pdf_with_text_form()
    with fitz.open(stream=raw, filetype="pdf") as doc:
        page = doc[0]
        assert page.get_text().strip() and page.get_xobjects()
        assert not page.get_images() and not page.get_image_info()
    for partial in ({}, {"inspection": "clean"}, {"full_page_inspected": True},
                    {"inspection": "clean", "full_page_inspected": 1}):
        refused("visual_uninspected_pixels", page_of, raw, **partial)
    assert page_of(raw, inspection="clean", full_page_inspected=True).pixels == "inspected"
    assert page_of(raw, allow_uninspected_visual=True).pixels == "uninspected"


def test_text_plus_form_secret_overrides_uninspected_consent():
    raw = pdf_with_text_form()
    refused("secret_refused", page_of, raw, inspection="secret", full_page_inspected=True,
            allow_uninspected_visual=True)


def test_clean_text_only_page_remains_text_scanned():
    raw = pdf(LINES)
    with fitz.open(stream=raw, filetype="pdf") as doc:
        page = doc[0]
        assert not page.get_images() and not page.get_image_info()
        assert not page.get_xobjects() and not page.get_drawings()
    assert page_of(raw).pixels == "text_scanned"


def test_unknown_page_signature_never_uses_the_text_scan_as_pixel_inspection():
    raw = pdf(LINES)
    assert page_of(raw).pixels == "text_scanned"
    refused("visual_uninspected_pixels", page_of, raw, page_signature="unknown")
    refused("visual_uninspected_pixels", page_of, raw, page_signature="unknown", full_page_inspected=True)
    assert page_of(raw, page_signature="unknown", inspection="clean", full_page_inspected=True).pixels == "inspected"
    assert page_of(raw, page_signature="unknown", allow_uninspected_visual=True).pixels == "uninspected"
    refused("secret_refused", page_of, raw, page_signature="unknown", inspection="secret", allow_uninspected_visual=True)


def test_at_most_two_renders_at_once(monkeypatch):
    monkeypatch.setattr(vo, "SLOT_WAIT_S", 0.01)
    with vo.visual_slot(), vo.visual_slot():
        refused("visual_busy", show, picture())
    refused("visual_unsupported_type", show, b"not a picture")
    assert show(picture()) and show(picture())  # a refusal gives its slot back


def test_frame_budget_is_exact():
    frame = lambda n: {"jsonrpc": "2.0", "id": 7, "result": {"content": [{"type": "image", "mimeType": "image/png", "data": "A" * n}]}}
    room = 1_048_576 - vo.verify_visual_frame_budget(frame(0))
    assert vo.verify_visual_frame_budget(frame(room)) == 1_048_576
    refused("visual_payload_too_large", vo.verify_visual_frame_budget, frame(room + 1))
    assert vo.verify_visual_frame_budget({"id": "\u20ac"}) == len('{"id":"\\u20ac"}') + 1  # ASCII on the wire
    refused("visual_frame_malformed", vo.verify_visual_frame_budget, {"id": float("nan")})


def noted(note="Check the totals", target=1, uri="https://example.test/a", highlight=False):
    doc = fitz.open(stream=pdf("One", "Two", "Three"), filetype="pdf")
    page = doc[0]
    page.add_text_annot((300, 300), note)
    if highlight:
        page.add_highlight_annot(fitz.Rect(40, 50, 90, 65))
    page.insert_link({"kind": fitz.LINK_GOTO, "from": fitz.Rect(10, 10, 50, 20), "page": target, "to": fitz.Point(5, 9)})
    page.insert_link({"kind": fitz.LINK_URI, "from": fitz.Rect(10, 30, 50, 40), "uri": uri})
    return doc.tobytes()


def objects(raw):
    with fitz.open(stream=raw, filetype="pdf") as doc:
        return {o["kind"]: o for o in vo.pdf_semantic_objects(doc[0])}


def test_notes_and_links_are_verified_against_the_live_page():
    raw, old = noted(), objects(noted())
    assert old["annot"]["content"] == "Check the totals" and old["goto"]["page"] == 1
    for kind in ("annot", "goto", "uri"):
        digest = old[kind]["value_digest"]
        assert vo.verify_pdf_semantic_objects(raw, 0, digest)["objects"] == [old[kind]]
        refused("semantic_object_mismatch", vo.verify_pdf_semantic_objects, raw, 1, digest)
    for kind, edit in (("annot", {"note": "Check them"}), ("goto", {"target": 2}), ("uri", {"uri": "https://example.test/b"})):
        changed = noted(**edit)
        refused("semantic_object_mismatch", vo.verify_pdf_semantic_objects, changed, 0, old[kind]["value_digest"])
        assert {k for k, o in objects(changed).items() if o != old[k]} == {kind}
    refused("visual_single_page_only", vo.verify_pdf_semantic_objects, raw, [0], old["uri"]["value_digest"])


def test_secrets_in_notes_are_blanked_before_they_are_digested():
    note, other = (objects(noted(note=f"password={v}"))["annot"] for v in ("hunter2hunter2", "tr0ub4dor&3xxx"))
    assert not note["content"].strip() and note["value_digest"] == other["value_digest"]
    long = objects(noted(note="word " * 2000))["annot"]
    assert long["truncated"] and len(long["content"]) == vo.MAX_FIELD_CHARS


def test_limits_match_the_stored_policy():
    p = media_obs.POLICY
    assert (p["max_dpi"], p["max_edge"], p["max_pixels"], p["max_input_pixels"], p["max_png_bytes"]) == (
        vo.MAX_DPI, vo.MAX_EDGE, vo.MAX_PIXELS, vo.MAX_INPUT_PIXELS, vo.MAX_PNG_BYTES)


def frames(count, first=0, step=500, noise=False):
    make = lambda n: Image.frombytes("RGB", (640, 200), random.Random(n).randbytes(640 * 200 * 3)) if noise else Image.new("RGB", (640, 200), (20 * n, 90, 200))
    return [(first + n * step, make(n)) for n in range(count)]


def test_a_contact_sheet_shows_frames_in_order_with_their_time_and_stays_within_every_limit(monkeypatch):
    asked = []
    clean = lambda tiles, shown: asked.append(tiles) or ["clean"] * len(tiles)
    for count, layout in ((1, (1, 1)), (3, (2, 2)), (5, (2, 3)), (9, (3, 3))):
        tw, th = vo.tile_sizes_for(layout[1])[0]
        fh = th - vo.FOOTER_H
        sheet = vo.render_video_contact_sheet("a.mp4", frames(count, 4000), 4000, 9000, clean)
        assert sheet.layout == layout and sheet.frame_ms == tuple(range(4000, 4000 + 500 * count, 500)) and sheet.picture.pixels == "inspected"
        im = Image.open(io.BytesIO(sheet.picture.png))
        assert im.size == (sheet.picture.width, sheet.picture.height) == (layout[1] * tw, layout[0] * th)
        assert sheet.tile_sha256 == tuple(asked.pop()) and len(set(sheet.tile_sha256)) == count
        for n, (_, frame) in enumerate(frames(count)):  # each at its place, letterboxed, with a label strictly inside its footer strip
            left, top = n % layout[1] * tw, n // layout[1] * th
            tile = im.convert("RGB").crop((left, top, left + tw, top + th))
            near = lambda a, b: all(abs(x - y) <= 6 for x, y in zip(a, b))
            assert near(tile.getpixel((tw // 2, fh // 2)), frame.getpixel((0, 0))) and tile.getpixel((tw - 20, 4)) == (0, 0, 0)
            assert all(p == (0, 0, 0) for p in tile.crop((0, fh - 8, tw, fh)).get_flattened_data())
            assert any(sum(p) > 600 for p in tile.crop((0, fh, min(tw, 100), th)).get_flattened_data())
    heavy = vo.render_video_contact_sheet("a.mp4", frames(9, noise=True), 0, 15_000, clean)
    again = vo.render_video_contact_sheet("a.mp4", frames(9, noise=True), 0, 15_000, clean)
    assert len(heavy.picture.png) <= vo.MAX_PNG_BYTES and heavy.picture.png_sha256 == again.picture.png_sha256 == sha(heavy.picture.png)
    vo.verify_visual_frame_budget({"png": "x" * (4 * len(heavy.picture.png) // 3)})
    monkeypatch.setattr(vo, "MAX_PNG_BYTES", 60_000)  # it becomes smaller before it is given up
    small = vo.render_video_contact_sheet("a.mp4", frames(9, noise=True), 0, 15_000, clean).picture
    assert len(small.png) <= 60_000 and small.width < heavy.picture.width


def test_what_is_inspected_is_every_tile_as_it_is_served_and_smaller_tiles_come_before_fewer_colours(monkeypatch):
    seen = []
    inspect = lambda tiles, shown: seen.append((tiles, shown)) or ["clean"] * len(tiles)
    full = vo.render_video_contact_sheet("a.mp4", frames(9, noise=True), 0, 15_000, inspect).picture
    sizes = [len(vo._png(vo._draw_sheet(frames(9, noise=True), size, 3), False) or b"x" * vo.MAX_PNG_BYTES) for size in vo.TILE_SIZES]
    assert sizes[-1] < sizes[0]
    monkeypatch.setattr(vo, "MAX_PNG_BYTES", sizes[-1])  # the smallest just fits as it is
    small = vo.render_video_contact_sheet("a.mp4", frames(9, noise=True), 0, 15_000, inspect).picture
    assert small.width == 3 * vo.TILE_SIZES[-1][0] and not small.quantized
    monkeypatch.setattr(vo, "MAX_PNG_BYTES", 60_000)
    poor = vo.render_video_contact_sheet("a.mp4", frames(9, noise=True), 0, 15_000, inspect).picture
    assert poor.quantized
    for picture, (tiles, shown) in zip((full, small, poor), seen, strict=True):
        served = Image.open(io.BytesIO(picture.png)).convert("RGB")
        width, height = served.width // 3, served.height // 3
        frame_h = height - vo.FOOTER_H
        assert width <= 320 and height <= 180
        for n, (digest, tile) in enumerate(zip(tiles, shown, strict=True)):
            left, top = n % 3 * width, n // 3 * height
            assert tile.size == (width, frame_h) and tile.tobytes() == served.crop((left, top, left + width, top + frame_h)).tobytes()
            assert digest == sha(b"%dx%d:" % (width, frame_h) + tile.tobytes())
    assert [vo.video_clock(ms) for ms in (0, 42_041, 3_599_999, 1001)] == ["0:00.000", "0:42.041", "59:59.999", "0:01.001"]


def test_a_sheet_that_was_blacked_out_is_inspected_again_exactly_as_it_is_served_also_with_fewer_colours(monkeypatch):
    for most in (vo.MAX_PNG_BYTES, 60_000):
        monkeypatch.setattr(vo, "MAX_PNG_BYTES", most)
        seen = []

        def inspect(tiles, shown):
            seen.append(tiles)
            return [vo.Unread(((10, 44, 29, 53),)) if n == 1 and len(seen) == 1 else "clean" for n in range(len(tiles))]
        sheet = vo.render_video_contact_sheet("a.mp4", frames(9, noise=True), 0, 15_000, inspect)
        served, (width, height) = Image.open(io.BytesIO(sheet.picture.png)).convert("RGB"), (sheet.picture.width // 3, sheet.picture.height // 3)
        frame_h = height - vo.FOOTER_H
        assert sheet.picture.quantized is (most == 60_000) and sheet.redacted == (500,) and sheet.picture.pixels == "inspected" and len(seen) == 2
        tiles = [served.crop((n % 3 * width, n // 3 * height, n % 3 * width + width, n // 3 * height + frame_h)) for n in range(9)]
        assert seen[1] == list(sheet.tile_sha256) == [sha(b"%dx%d:" % (width, frame_h) + tile.tobytes()) for tile in tiles] and seen[0][1] != seen[1][1]
        assert all(a == b for a, b in tiles[1].crop((7, 41, 33, min(frame_h, 57))).getextrema())
    monkeypatch.undo()
    edge_seen = []
    edge = vo.render_video_contact_sheet("a.mp4", frames(1), 0, 5000,
                                         lambda tiles, shown: edge_seen.append(1) or ([vo.Unread(((940, 510, 960, 524),))] if len(edge_seen) == 1 else ["clean"]))
    assert edge.picture.pixels == "inspected" and edge.redacted == (0,)
    for bad in ((970, 10, 990, 19), (10, 520, 50, 525), (-1, 10, 20, 19), (30, 10, 20, 19), (960, 10, 960, 19)):
        refused("invalid_inspection", vo.render_video_contact_sheet, "a.mp4", frames(1), 0, 5000, lambda tiles, shown, b=bad: [vo.Unread((b,))],
                allow_uninspected_visual=True)


def test_tile_sizes_for_honors_monkeypatch_and_footer_renders_ascii_range_without_tofu(monkeypatch):
    assert vo.tile_sizes_for(1) == ((960, 540), (768, 432), (576, 324), (384, 216))
    assert vo.tile_sizes_for(2) == ((480, 270), (384, 216), (288, 162), (192, 108))
    assert vo.tile_sizes_for(3) == vo.TILE_SIZES
    monkeypatch.setattr(vo, "TILE_SIZES", ((120, 90),))
    assert vo.tile_sizes_for(1) == ((360, 270),) and vo.tile_sizes_for(2) == ((180, 135),)
    patched = vo.render_video_contact_sheet("a.mp4", frames(1), 0, 5000, lambda tiles, shown: ["clean"])
    assert (patched.picture.width, patched.picture.height) == (360, 270)
    monkeypatch.undo()

    plain_frame = Image.new("RGB", (128, 56), (240, 240, 240))
    ranged_frame = Image.new("RGB", (128, 56), (240, 240, 240))
    ranged_frame.info["end_ms"] = 21_599_999
    bad_end = Image.new("RGB", (128, 56), (240, 240, 240))
    bad_end.info["end_ms"] = True
    single = vo._draw_sheet([(21_595_000, plain_frame)], (128, 72), 1)
    ranged = vo._draw_sheet([(21_595_000, ranged_frame)], (128, 72), 1)
    ignored = vo._draw_sheet([(21_595_000, bad_end)], (128, 72), 1)
    assert single.tobytes() == ignored.tobytes()
    # Frame area [0, 56) is pure (240, 240, 240) with zero footer bleed, and both tiles inspect to the exact same frame digest.
    assert single.crop((0, 0, 128, 56)).tobytes() == ranged.crop((0, 0, 128, 56)).tobytes()
    assert all(p == (240, 240, 240) for p in ranged.crop((0, 0, 128, 56)).get_flattened_data())
    footer_single = [max(ranged.getpixel((x, y))[0] for y in range(56, 72)) > 60 for x in range(128)]
    single_cols = [max(single.getpixel((x, y))[0] for y in range(56, 72)) > 60 for x in range(128)]
    end_single = max(x for x, lit in enumerate(single_cols) if lit)
    end_ranged = max(x for x, lit in enumerate(footer_single) if lit)
    assert end_single < 70 < end_ranged < 126  # fits inside the smallest 128px fallback width without clipping
    # Between the first timestamp and the second sits an ASCII '-' (1-2 lit rows tall, never a >=5-row .notdef tofu box).
    dash_heights = [sum(ranged.getpixel((x, y))[0] > 60 for y in range(56, 72)) for x in range(end_single + 1, end_single + 8)]
    assert any(1 <= h <= 2 for h in dash_heights) and max(dash_heights[:4]) <= 3


def test_clean_box_padding_clamp_masks_full_unread_box_without_clipping_adjacent_lines_on_light_and_dark_tables():
    import numpy as np
    from PIL import ImageDraw

    for bg, ink, rule in (((250, 250, 252), (20, 22, 26), (90, 95, 105)), ((22, 24, 29), (235, 238, 245), (105, 110, 120))):
        im = Image.new("RGB", (320, 164), bg)
        draw = ImageDraw.Draw(im)
        draw.line((10, 48, 310, 48), fill=rule, width=1)  # 1px horizontal table rule inside 2px perimeter ring
        draw.rectangle((52, 33, 92, 46), fill=ink)  # readable line above (whose unclipped DBNet box reaches y=52)
        draw.rectangle((94, 50, 222, 56), fill=ink)  # wide unread subtitle line (bw=129 > 2*bh=14)
        draw.rectangle((90, 58, 230, 66), fill=ink)  # readable line 2px below
        draw.rectangle((40, 50, 80, 56), fill=ink)  # readable cell to the left
        calls = []

        def inspect(tiles, shown):
            calls.append(shown[0].copy())
            if len(calls) == 1:
                return [vo.Unread(places=((94, 50, 222, 56),), keep=((52, 33, 92, 52), (90, 58, 230, 66), (40, 50, 80, 56)))]
            return ["clean"]

        sheet = vo.render_video_contact_sheet("a.mp4", [(0, im)], 0, 1000, inspect)
        assert sheet.picture.pixels == "inspected" and len(calls) == 2
        # For 1x1, frame (320, 164) is scaled up to (960, 492); test _mask_out directly at 1:1 tile coords as well.
        direct = im.copy()
        vo._mask_out(direct, (0, 0), (320, 164), vo.Unread(places=((94, 50, 222, 56),),
                                                           keep=((52, 33, 92, 52), (90, 58, 230, 66), (40, 50, 80, 56))))
        arr = np.asarray(direct)
        # 100% of unread box [50..56, 94..222] is masked with local background median (ignoring the 1px table rule).
        assert np.abs(arr[50:57, 94:223].astype(int) - np.array(bg)).max() <= 3
        # Clean lines above, below, and to the left retain 100% of their ink pixels untouched.
        assert (arr[33:47, 52:93] == ink).all()
        assert (arr[58:67, 90:231] == ink).all()
        assert (arr[50:57, 40:81] == ink).all()
        # Uncluttered right side expanded horizontally by aspect-aware px = min(24, max(4, 3*7)) = 21 -> x1 = 243.
        assert (arr[50:57, 223:244] == arr[50, 100]).all()


def test_one_tile_with_a_secret_refuses_the_sheet_and_one_that_was_not_read_needs_consent():
    render = lambda verdicts, count=3, start=0, end=5000, **kw: vo.render_video_contact_sheet(
        "a.mp4", frames(count), start, end, lambda tiles, shown: verdicts, **kw)
    for consent in (False, True):
        for verdicts in (["clean", "clean", "secret"], [None, "secret", None]):
            refused("secret_refused", render, verdicts, allow_uninspected_visual=consent)
    refused("visual_uninspected_pixels", render, ["clean", None, "clean"])
    assert render(["clean", None, "clean"], allow_uninspected_visual=True).picture.pixels == "uninspected"
    refused("invalid_inspection", render, ["clean", "clean"], allow_uninspected_visual=True)
    refused("visual_interval_too_long", render, ["clean"] * 3, end=15_001)
    refused("visual_no_frames", render, [], count=0)
    for wrong in ({"start": 1}, {"end": 1000}, {"start": 5000}, {"count": 10, "end": 15_000}):  # a frame of another part, or too many
        refused("invalid_interval", render, ["clean"] * wrong.get("count", 3), **wrong)
