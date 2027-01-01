"""The media worker as its supervisor runs it: real files in, one bounded answer out, in a process that is then gone."""
import base64
import contextlib
import gc
import hashlib
import io
import json
import os
import re
import struct
import sys
import time
import types
import wave
import zlib
from fractions import Fraction
from pathlib import Path

import fitz
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from atlas import _moonshine, daemon as daemon_module, media_obs, media_worker, ram_guard, temporal, visual_open
from atlas.media_obs import MediaCensus, MediaObservationStore
from atlas.traces import Generation
from atlas.worker_sup import WorkerSupervisor

CUSTODY = {"generation": ["g" * 8, 3, 7], "media_rev": 4, "policy_digest": "d" * 64}
SECRET = "hunter2" + "zebra"
CITATION = "24/13.03.00/2024-2025"
RATE = 16_000


def task(path, **extra):
    return {"source_id": path.name, "occurrence_id": 11, "path": str(path),
            "raw_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), **extra}


def run(**tasks):
    result = WorkerSupervisor().run_job("atlas.media_worker", {"custody": CUSTODY, **tasks})
    assert result.status == "ok", result
    assert result.payload["custody"] == CUSTODY and result.payload["extractor_spec"] == media_worker.extractor_spec()
    return result.payload["results"]


def seen(result, modality):
    return [o for o in result["observations"] if o["modality"] == modality]


@pytest.fixture
def no_extras(tmp_path, monkeypatch):
    """A computer without the optional packages; also spares tests that are not about text recognition its cost."""
    folder = tmp_path / "absent"
    folder.mkdir()
    for name in ("rapidocr", "rapidocr_onnxruntime", "av"):
        (folder / f"{name}.py").write_text("raise ImportError('not installed')", "utf-8")
    monkeypatch.setenv("PYTHONPATH", str(folder))


# ---------------------------------------------------------------------- PDF
def png(color):
    out = io.BytesIO()
    Image.new("RGB", (60, 40), color).save(out, "PNG")
    return out.getvalue()


def edited(base, change):
    with fitz.open(stream=base) as doc:
        change(doc)
        return doc.tobytes()


def base_pdf():
    doc = fitz.open()
    for number in range(3):
        doc.new_page().insert_text((72, 72), f"Page {number} of the quarterly report, circular {CITATION}")
    page = doc[0]
    page.draw_line((72, 200), (300, 200))
    page.insert_image(fitz.Rect(72, 300, 132, 340), stream=png("red"))
    page.add_text_annot((400, 72), "Reviewer: check the margin")
    page.insert_link({"kind": fitz.LINK_GOTO, "from": fitz.Rect(72, 60, 200, 80), "page": 1, "to": fitz.Point(0, 100)})
    page.insert_link({"kind": fitz.LINK_URI, "from": fitz.Rect(72, 90, 200, 110), "uri": "https://example.com/a"})
    return doc.tobytes()


def move_line(doc):
    [xref] = [x for x in doc[0].get_contents() if b"300 " in doc.xref_stream(x) and b" l\n" in doc.xref_stream(x)]
    stream = doc.xref_stream(xref)
    assert stream.count(b"300 ") == 1
    doc.update_stream(xref, stream.replace(b"300 ", b"300.02 "))


def edit_note(doc):
    page = doc[0]  # an annotation is only usable while its page is
    [note] = page.annots()
    note.set_info(content="Reviewer: check the total")
    note.update()


def retarget(**where):
    def change(doc):
        link = next(x for x in doc[0].get_links() if x["kind"] == fitz.LINK_GOTO)
        doc[0].update_link({**link, **where})
    return change


def test_page_signature_sees_every_visible_or_hidden_edit_but_not_metadata(tmp_path, no_extras):
    base = base_pdf()
    variants = {
        "base": base, "title": edited(base, lambda d: d.set_metadata({"title": "Another title"})),
        "vector": edited(base, move_line), "note": edited(base, edit_note),
        "raster": edited(base, lambda d: d[0].replace_image(d[0].get_images()[0][0], stream=png("blue"))),
        "goto_page": edited(base, retarget(page=2)), "goto_point": edited(base, retarget(to=fitz.Point(0, 140)))}
    tasks = []
    for name, raw in variants.items():
        (tmp_path / f"{name}.pdf").write_bytes(raw)
        tasks.append(task(tmp_path / f"{name}.pdf", pages=[0, 1], signatures=True))
    results = dict(zip(variants, run(pdf_pages=tasks)))
    first = {name: r["pages"][0]["v2_page_dep_sig"] for name, r in results.items()}
    assert "unknown" not in first.values() and first["title"] == first["base"]
    assert len(set(first.values())) == len(variants) - 1  # every other edit has a signature of its own
    assert len({r["pages"][1]["v2_page_dep_sig"] for r in results.values()}) == 1  # and leaves the next page alone
    assert results["base"]["page_count"] == len(results["base"]["page_sigs"]) == 3
    assert results["base"]["page_sigs"][0] == first["base"][:16]


def form_pdf(*bodies, link=None, text="Selectable text that says what the chart below shows", twice=False, unused=0):
    """One page of text with a Form XObject that holds the next one, and so on: `bodies` from the outermost inwards.
    `link` names the form that the innermost one holds again; `twice` lists the outermost under two names. `unused` objects come first and shift all numbers."""
    doc = fitz.open()
    page = doc.new_page()
    for _ in range(unused):
        doc.update_object(doc.get_new_xref(), "<<>>")
    xrefs = [doc.get_new_xref() for _ in bodies]
    listed = lambda x: f"<</XObject<</X {x} 0 R{f'/Y {x} 0 R' if twice else ''}>>>>"
    for i, (xref, body) in enumerate(zip(xrefs, bodies)):
        inner = xrefs[i + 1] if i + 1 < len(xrefs) else None if link is None else xrefs[link]
        doc.update_object(xref, f"<</Type/XObject/Subtype/Form/BBox[0 0 400 400]/Resources{listed(inner) if inner else '<<>>'}>>")
        doc.update_stream(xref, body + (b"\n/X Do" if inner else b""), new=True)
    if xrefs:
        doc.xref_set_key(page.xref, "Resources", listed(xrefs[0]))
        page.insert_text((72, 72), text)
        contents = doc.get_new_xref()
        doc.update_object(contents, "<<>>")
        doc.update_stream(contents, b"q /X Do Q", new=True)
        doc.xref_set_key(page.xref, "Contents", f"[{' '.join(f'{x} 0 R' for x in (*page.get_contents(), contents))}]")
    else:
        page.insert_text((72, 72), text)
    return doc.tobytes()


def forms_of(raw, **kw):
    with fitz.open(stream=raw) as doc:
        return media_worker.page_forms(doc[0], **kw)


BOX = b"0 0 1 rg 50 50 60 60 re f"


def test_an_edit_inside_a_nested_form_changes_the_signature_and_the_page_is_looked_at(tmp_path, no_extras):
    base = form_pdf(b"q", b"q", BOX)
    with fitz.open(stream=base) as doc:
        [innermost] = [x for x in range(1, doc.xref_length()) if BOX in (doc.xref_stream(x) or b"")]
    variants = {"base": base, "again": edited(base, lambda d: d.set_metadata({"title": "Another title"})),
                "stream": edited(base, lambda d: d.update_stream(innermost, BOX.replace(b"60 60 re", b"60 60.02 re"))),
                "dictionary": edited(base, lambda d: d.xref_set_key(innermost, "BBox", "[0 0 400 300]")),
                "plain": form_pdf()}
    for name, raw in variants.items():
        (tmp_path / f"{name}.pdf").write_bytes(raw)
    results = dict(zip(variants, run(pdf_pages=[task(tmp_path / f"{n}.pdf", pages=[0], signatures=True) for n in variants])))
    sigs = {name: r["pages"][0]["v2_page_dep_sig"] for name, r in results.items()}
    assert "unknown" not in sigs.values() and sigs["again"] == sigs["base"] and len(set(sigs.values())) == 4
    assert all(r["page_sigs"] == [sigs[name][:16]] for name, r in results.items())
    assert {name: len(seen(r, "pdf_page_ocr")) for name, r in results.items()} == dict.fromkeys(variants, 1) | {"plain": 0}
    assert forms_of(form_pdf(b"q", b"q", BOX, unused=5)) == forms_of(base) != []  # object numbers do not count


def test_a_form_that_contains_itself_ends_as_unknown_and_is_looked_at(tmp_path, no_extras):
    cyclic = {"self.pdf": form_pdf(BOX, link=0), "loop.pdf": form_pdf(b"q", b"q", BOX, link=0), "inner.pdf": form_pdf(b"q", b"q", BOX, link=1)}
    for name, raw in cyclic.items():
        (tmp_path / name).write_bytes(raw)
    for result in run(pdf_pages=[task(tmp_path / name, pages=[0], signatures=True) for name in cyclic]):
        assert result["status"] == result["pages"][0]["status"] == "ok"
        assert result["pages"][0]["v2_page_dep_sig"] == "unknown" and result["page_sigs"] == ["unknown"]
        [pixels] = seen(result, "pdf_page_ocr")
        assert pixels["metadata"]["ocr_status"] == "unavailable" and pixels["metadata"]["full_page_inspected"] is False


def test_forms_past_a_limit_or_malformed_are_unknown(monkeypatch):
    assert (media_worker.MAX_XOBJ_DEPTH, media_worker.MAX_XOBJ_COUNT, media_worker.MAX_XOBJ_STREAM_BYTES) == (16, 256, 8 * 1024 * 1024)
    assert forms_of(form_pdf()) == []
    assert forms_of(form_pdf(*[b"q"] * 16)) and forms_of(form_pdf(*[b"q"] * 17)) is None  # depth
    shared = forms_of(form_pdf(*[b"q"] * 12, twice=True))  # 4095 ways through 12 forms, each read once
    assert shared[0][1] == shared[1][1] and [name for name, _ in shared] == ["X", "Y"]

    def many(count):
        doc = fitz.open()
        page, xrefs = doc.new_page(), []
        for _ in range(count):
            xrefs.append(doc.get_new_xref())
            doc.update_object(xrefs[-1], "<</Type/XObject/Subtype/Form/BBox[0 0 9 9]>>")
            doc.update_stream(xrefs[-1], b"q", new=True)
        doc.xref_set_key(page.xref, "Resources", f"<</XObject<<{''.join(f'/F{i} {x} 0 R' for i, x in enumerate(xrefs))}>>>>")
        return doc.tobytes()

    assert len(forms_of(many(256))) == 256 and forms_of(many(257)) is None
    noise = np.random.default_rng(1).bytes
    half = 4 * 1024 * 1024
    assert forms_of(form_pdf(noise(half - 9000), noise(half - 9000)))  # read as they are stored, never decoded
    assert forms_of(form_pdf(noise(half), noise(half))) is None
    assert forms_of(form_pdf(BOX), deadline=0) is None
    for listed in ("(text)", "<</F (text)>>", "<</F 99 0 R>>", "<</F 1 0 R>>"):
        doc = fitz.open()
        doc.xref_set_key(doc.new_page().xref, "Resources", f"<</XObject {listed}>>")
        with doc:
            page = doc[0]
            assert media_worker.page_forms(page) is None and media_worker.v2_page_dep_sig(page, 0, None) == "unknown", listed


def test_the_whole_page_is_inspected_and_nothing_less_is_clean():
    """The recognizer here reads black ink wherever it is on the raster, and reports it as a password."""
    def engine(pixels):
        lines = [[[[0, 0], [9, 0], [9, 9], [0, 9]], "Net revenue", "0.95"]]
        ink = np.argwhere(pixels.max(axis=2) < 60)
        return lines + ([[[[0, 0]] * 4, f"password: {SECRET}", "0.9"]] if len(ink) else []), [0.1]

    def verdict(page_pdf, engine):
        recognizer = media_worker.Recognizer(media_worker.time.monotonic() + media_worker.WORK_S)
        recognizer.engine, result = engine, {"observations": []}
        media_worker.read_pdf(page_pdf, {"pages": [0]}, result, recognizer)
        recognizer.run()
        media_worker._finish_text(result["observations"])
        source = hashlib.sha256(page_pdf).hexdigest()
        census = MediaCensus(Generation("e" * 32, 0, 0, "a" * 64))
        census.update(census.generation, {"a.pdf": (source, len(page_pdf))})
        store = MediaObservationStore(census.generation)
        for observation in result["observations"]:
            store.add(census, census.sources["a.pdf"], **observation)
        [pixels] = seen(result, "pdf_page_ocr")
        assert SECRET not in str(result)
        return store.pixel_inspection(census, "a.pdf", "pdf:page=0"), pixels["metadata"]

    def page_pdf(ink, image=True):
        doc = fitz.open()
        page = doc.new_page()
        if image:
            page.insert_image(fitz.Rect(72, 300, 132, 340), stream=png("red"))
        if ink:  # drawn, not text, and far away from the image
            page.draw_rect(fitz.Rect(400, 700, 440, 720), color=(0, 0, 0), fill=(0, 0, 0))
        return doc.tobytes()

    clean, about = verdict(page_pdf(False), engine)
    assert clean == "clean" and about["pixels_inspected"] is about["full_page_inspected"] is True
    assert verdict(page_pdf(True), engine)[0] == "secret"
    assert verdict(page_pdf(False, image=False), engine)[0] == "clean"  # an empty page is looked at too

    def broken(pixels):
        raise RuntimeError
    unsure = lambda pixels: ([[[[0, 0]] * 4, "Net revenue", "0.95"], [[[0, 0]] * 4, "eee", "0.15"]], [0.1])
    blank = lambda pixels: ([[[[0, 0]] * 4, "", "1e-50"]], [0.1])
    strange = lambda pixels: types.SimpleNamespace(boxes=[1], scores=[1])  # lines were found but not recognized
    for reader, status in ((broken, "failed"), (unsure, "partial"), (blank, "partial"), (strange, "failed")):
        found, about = verdict(page_pdf(False), reader)
        assert found is None and about["ocr_status"] == status
        assert about["pixels_inspected"] is about["full_page_inspected"] is False


def test_vector_drawings_with_long_selectable_text_still_get_full_page_ocr():
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Selectable report text with enough words to fill the text layer.\n" * 4, fontsize=9)
    page.draw_rect(fitz.Rect(72, 300, 180, 340), color=(0, 0, 0), fill=(0, 0, 0))
    raw = doc.tobytes()
    with fitz.open(stream=raw) as check:
        assert len(check[0].get_text().strip()) >= 100 and check[0].get_drawings()

    recognizer = media_worker.Recognizer(media_worker.time.monotonic() + media_worker.WORK_S)
    recognizer.engine = lambda pixels: (None, [0.0])
    result = {"observations": []}
    media_worker.read_pdf(raw, {"pages": [0]}, result, recognizer)
    recognizer.run()
    media_worker._finish_text(result["observations"])
    [pixels] = seen(result, "pdf_page_ocr")
    assert pixels["metadata"]["ocr_status"] == "ok"
    assert pixels["metadata"]["pixels_inspected"] is pixels["metadata"]["full_page_inspected"] is True


def test_notes_and_links_come_back_without_text_recognition_and_verify_on_the_live_page(tmp_path, no_extras):
    path = tmp_path / "report.pdf"
    path.write_bytes(base_pdf())
    source = task(path, pages=[0, 1, 9])
    [result] = run(pdf_pages=[source])
    [links] = seen(result, "pdf_annot_link")
    objects = {o["kind"]: o for o in links["semantic_objects"]}
    assert objects["annot"]["content"] == "Reviewer: check the margin" and objects["uri"]["uri"] == "https://example.com/a"
    assert objects["goto"]["page"] == 1 and links["metadata"]["trust_tier"] == "derived_untrusted"
    for item in objects.values():
        assert visual_open.verify_pdf_semantic_objects(path.read_bytes(), 0, item["value_digest"])["verified"]
    [pixels] = seen(result, "pdf_page_ocr")  # page 1 shows no image, so there is nothing to recognize on it
    assert pixels["locator"] == "pdf:page=0" and pixels["metadata"]["ocr_status"] == "unavailable"
    assert pixels["metadata"]["pixels_inspected"] is False and pixels["text_excerpt"] == ""
    assert [p["status"] for p in result["pages"]] == ["ok", "ok", "no_such_page"]

    # Every observation is accepted by the store as it is.
    census = MediaCensus(Generation("e" * 32, 0, 0, "a" * 64))
    census.update(census.generation, {"report.pdf": (source["raw_sha256"], path.stat().st_size)})
    store = MediaObservationStore(census.generation)
    for observation in result["observations"]:
        store.add(census, census.sources["report.pdf"], **observation)
    assert store.pixel_inspection(census, "report.pdf", "pdf:page=0") is None


def test_secrets_are_blanked_in_notes_links_and_tables(tmp_path, no_extras):
    doc = fitz.open()
    page = doc.new_page()
    for y in (100, 130, 160):
        page.draw_line((72, y), (400, y))
    for x in (72, 200, 400):
        page.draw_line((x, 100), (x, 160))
    for at, text in (((80, 120), "password:"), ((210, 120), SECRET), ((80, 150), "circular"), ((210, 150), CITATION)):
        page.insert_text(at, text)
    page.add_text_annot((420, 72), f"password: {SECRET}")
    page.add_text_annot((420, 172), f"See {CITATION} for the rule")
    page.insert_link({"kind": fitz.LINK_URI, "from": fitz.Rect(0, 0, 9, 9), "uri": f"https://example.com/?api_key={SECRET}"})
    (tmp_path / "s.pdf").write_bytes(doc.tobytes())
    [result] = run(pdf_pages=[task(tmp_path / "s.pdf", pages=[0])])
    assert SECRET not in str(result)
    [links], [table] = seen(result, "pdf_annot_link"), seen(result, "pdf_table")
    assert links["metadata"]["secret_hits"] == 2 and table["metadata"]["secret_hits"] == 1
    assert any(CITATION in o.get("content", "") for o in links["semantic_objects"]) and CITATION in table["text_excerpt"]


def test_benign_shapes_are_let_through_unless_they_are_labelled():
    for text in (f"Circular {CITATION}, dated", "page 5000x3000pt wide", CITATION, f"x{CITATION}"):
        assert media_worker.redact_together([text]) == [(text, 0)]
    for text in (f"password={CITATION}", f"secret: {CITATION}", f"token={CITATION}", f"Bearer {CITATION}", "key=5000x3000pt",
                 "4111 1111 1111 1111"):
        [(safe, hits)] = media_worker.redact_together([text])
        assert hits and CITATION not in safe and "5000x3000pt" not in safe and "4111" not in safe
    joined = media_worker.redact_together(["password:", SECRET, "and\u202ethen"])  # split over two pages or lines
    assert SECRET not in joined[1][0] and joined[1][1] and joined[2] == ("and\\u202ethen", 0)


# ---------------------------------------------------------------------- images
def picture(*lines):
    image = Image.new("RGB", (900, 70 * len(lines) + 40), "white")
    for i, line in enumerate(lines):
        ImageDraw.Draw(image).text((30, 30 + 70 * i), line, fill="black", font=ImageFont.load_default(size=36))
    return image


needs_ocr = pytest.mark.skipif(media_obs.ocr_backend() is None, reason="no text recognition is installed")


@needs_ocr
def test_a_secret_drawn_outside_every_image_is_found(tmp_path):
    doc, lines = fitz.open(), io.BytesIO()
    picture("INVOICE 7731").save(lines, "PNG")
    for text in ("Total 4210", f"password: {SECRET}"):
        page = doc.new_page()
        page.insert_image(fitz.Rect(72, 72, 522, 127), stream=lines.getvalue())
        path = fitz.TextWriter(page.rect)
        path.append((72, 600), text, fontsize=24)
        path.write_text(page, render_mode=0)
    # As outlines, so that no text layer names it: the page is redrawn from its own vector picture.
    outlined = fitz.open()
    for page in doc:
        svg = fitz.open(stream=page.get_svg_image(text_as_path=True).encode(), filetype="svg")
        outlined.new_page().show_pdf_page(page.rect, fitz.open(stream=svg.convert_to_pdf()), 0)
    assert not any(page.get_text().strip() for page in outlined) and outlined[1].get_image_info()
    (tmp_path / "o.pdf").write_bytes(outlined.tobytes())
    [result] = run(pdf_pages=[task(tmp_path / "o.pdf", pages=[0, 1])])
    clean, secret = seen(result, "pdf_page_ocr")
    assert "4210" in clean["text_excerpt"] and clean["metadata"]["full_page_inspected"] is True and clean["metadata"]["secret_hits"] == 0
    assert secret["metadata"]["secret_hits"] == 1 and SECRET not in str(result)


def test_both_recognizer_packages_are_loaded_bounded_and_answer_alike(monkeypatch):
    box = [[1, 2], [30, 2], [30, 9], [1, 9]]
    expected = [([[float(x), float(y)] for x, y in box], "Net revenue", 0.75)]
    new = lambda **kw: types.SimpleNamespace(**{"boxes": None, "txts": None, "scores": None, **kw})
    found = new(boxes=np.array([box], np.float32), txts=("Net revenue",), scores=(0.75,))
    answers = {"rapidocr-onnxruntime": (([[box, "Net revenue", "0.75"]], [0.1, 0.0, 0.2]), (None, None)), "rapidocr": (found, new())}

    class Options:
        intra_op_num_threads = inter_op_num_threads = 0
        enable_cpu_mem_arena = enable_mem_pattern = True

        def add_session_config_entry(self, *entry):
            pass

    installed = {}

    def version(name):
        if name not in installed:
            raise media_obs.metadata.PackageNotFoundError(name)
        return installed[name]

    monkeypatch.setattr(media_obs.metadata, "version", version)
    monkeypatch.setitem(sys.modules, "cv2", types.SimpleNamespace(setNumThreads=lambda n: None))
    specs = {media_worker.extractor_spec()}
    for name, (lines, nothing) in answers.items():
        runtime, made, broken = types.SimpleNamespace(SessionOptions=Options), [], []

        class RapidOCR:
            def __init__(self, params=None):
                self.text_score = (params or {}).get("Global.text_score", 0.5)
                own = sys.modules[name.replace("-", "_")]
                own.SessionOptions = getattr(own, "SessionOptions", runtime.SessionOptions)  # the real ones take it by name, and once
                made.append((self, own.SessionOptions()))
                self.reads = own.SessionOptions()  # after the session that finds the lines, that which reads them
                if broken:
                    raise ValueError("a damaged model file")

            def __call__(self, pixels):
                return lines if pixels.any() else nothing

        installed.clear()
        installed[name] = "9.9"
        for module in ("rapidocr", "rapidocr_onnxruntime"):  # None: importing it fails
            monkeypatch.setitem(sys.modules, module, types.SimpleNamespace(RapidOCR=RapidOCR)
                                if module == name.replace("-", "_") else None)
        monkeypatch.setitem(sys.modules, "onnxruntime", runtime)
        recognizer = media_worker.Recognizer(media_worker.time.monotonic() + media_worker.WORK_S)
        assert recognizer.ready()
        [(engine, options)] = made
        assert engine.text_score == 0.0  # it hands over what it is unsure of
        assert options.enable_cpu_mem_arena is options.enable_mem_pattern is False
        assert options.intra_op_num_threads == options.inter_op_num_threads == 1
        own, more = sys.modules[name.replace("-", "_")], lambda sheet: media_worker.Recognizer(float("inf"), sheet=sheet)
        for sheet in (True, False):  # what one is given is not left behind for the next
            assert more(sheet).ready() and made[-1][1].enable_cpu_mem_arena is made[-1][1].enable_mem_pattern is False
            assert made[-1][0].reads.enable_mem_pattern is sheet and made[-1][0].reads.enable_cpu_mem_arena is False
            assert made[-1][1].intra_op_num_threads == made[-1][1].inter_op_num_threads == 1 and runtime.SessionOptions is own.SessionOptions is Options
        broken.append(True)
        failed = more(True)
        assert not failed.ready() and failed.missing == "failed" and runtime.SessionOptions is own.SessionOptions is Options
        with monkeypatch.context() as patch:
            patch.setitem(sys.modules, name.replace("-", "_"), None)
            absent = more(True)
            assert not absent.ready() and absent.missing == "unavailable" and runtime.SessionOptions is Options
        assert media_worker.ocr_records(lines) == expected and media_worker.ocr_records(nothing) == []
        observation = media_worker._observation("image_ocr", "image")
        recognizer.add(observation, Image.new("RGB", (50, 40), "white"))
        recognizer.run()
        media_worker._finish_text([observation])
        assert observation["text_excerpt"] == "Net revenue" and observation["metadata"]["full_page_inspected"] is True
        specs.add(media_worker.extractor_spec())
    assert len(specs) == 3
    for odd in (([],), "text", new(txts=("a",)), new(boxes=[box], txts=("a", "b"), scores=(1, 1)), types.SimpleNamespace(boxes=[box])):
        with pytest.raises((TypeError, ValueError, AttributeError)):
            media_worker.ocr_records(odd)

    installed.clear()  # neither package
    recognizer = media_worker.Recognizer(media_worker.time.monotonic() + media_worker.WORK_S)
    out, image = {"observations": []}, io.BytesIO()
    Image.new("RGB", (50, 40), "white").save(image, "PNG")
    media_worker.read_image(image.getvalue(), {"raw_sha256": ""}, out, recognizer)
    media_worker._finish_text(out["observations"])
    about = out["observations"][0]["metadata"]
    assert media_obs.ocr_backend() is None and about["ocr_status"] == "unavailable"
    assert about["pixels_inspected"] is about["full_page_inspected"] is False and "secret_hits" not in about


@pytest.mark.parametrize("when", ["before", "during"])
def test_a_module_that_cannot_be_imported_leaves_no_settings_behind(monkeypatch, when):
    class Options:
        def add_session_config_entry(self, *entry):
            pass

    names = "onnxruntime", "rapidocr", "rapidocr.lazy", "rapidocr.infer"
    runtime, package, lazy, sibling = modules = [types.ModuleType(name) for name in names]
    made, broken = [], [True]

    def missing(name):
        raise ImportError(f"no {name}")

    def appear(*which):
        for module in which:
            monkeypatch.setitem(sys.modules, module.__name__, module)

    def engine(params):
        appear(lazy, sibling)
        vars(sibling).setdefault("SessionOptions", runtime.SessionOptions)  # taken by name, and once
        made.append(sibling.SessionOptions())
        if broken:
            missing("engine")

    lazy.__getattr__, runtime.SessionOptions, package.RapidOCR = missing, Options, engine
    monkeypatch.setattr(media_worker, "ocr_backend", lambda: ("rapidocr", "9.9"))
    monkeypatch.setitem(sys.modules, "cv2", types.SimpleNamespace(setNumThreads=lambda n: None))
    for name in [at for at in sys.modules if at.partition(".")[0] == "rapidocr"]:
        monkeypatch.delitem(sys.modules, name)
    if when == "before":
        sibling.SessionOptions = Options
    appear(*modules if when == "before" else modules[:2])
    failed = media_worker.Recognizer(float("inf"), sheet=True)
    assert not failed.ready() and failed.missing == "unavailable"
    assert runtime.SessionOptions is sibling.SessionOptions is Options
    assert made[-1].enable_cpu_mem_arena is made[-1].enable_mem_pattern is False  # it did get as far as the engine
    broken.clear()
    default = media_worker.Recognizer(float("inf"))
    default._load()
    assert made[-1].enable_cpu_mem_arena is made[-1].enable_mem_pattern is False
    assert runtime.SessionOptions is sibling.SessionOptions is Options


@needs_ocr
def test_recognized_text_is_read_once_and_loses_its_secrets(tmp_path):
    picture(f"Circular {CITATION}", "Net revenue 4210").save(tmp_path / "clean.png")
    picture("Server login", f"password: {SECRET}").save(tmp_path / "secret.webp", lossless=True)
    scan, doc = io.BytesIO(), fitz.open()
    picture("INVOICE 7731").save(scan, "PNG")
    for _ in range(2):
        doc.new_page().insert_image(fitz.Rect(72, 72, 522, 127), stream=scan.getvalue())
    doc[1].set_rotation(90)
    (tmp_path / "scan.pdf").write_bytes(doc.tobytes())
    results = run(pdf_pages=[task(tmp_path / "scan.pdf", pages=[0, 1])],
                  images=[task(tmp_path / "clean.png"), task(tmp_path / "secret.webp")])
    pages, [clean], [secret] = (seen(r, m) for r, m in zip(results, ("pdf_page_ocr", "image_ocr", "image_ocr")))
    assert "7731" in pages[0]["text_excerpt"] and "INVOICE" in pages[1]["text_excerpt"]  # one upright, one turned
    assert "4210" in clean["text_excerpt"] and CITATION in clean["text_excerpt"]
    assert clean["metadata"]["pixels_inspected"] is True and clean["metadata"]["secret_hits"] == 0
    assert "Server" in secret["text_excerpt"] and SECRET not in str(results) and secret["metadata"]["secret_hits"] == 1


def test_rasters_that_look_the_same_are_recognized_once_and_late_ones_are_deferred():
    calls = []

    def engine(pixels):
        calls.append(pixels.shape)
        return [[[[0, 0], [9, 0], [9, 9], [0, 9]], "logo", "0.9"]], [0.1]

    recognizer = media_worker.Recognizer(media_worker.time.monotonic() + media_worker.WORK_S)
    recognizer.engine = engine
    observations = [media_worker._observation("pdf_page_ocr", f"pdf:page={i}") for i in range(3)]
    for observation, color in zip(observations, ("red", "red", "blue")):
        recognizer.add(observation, Image.new("RGB", (50, 40), color))
    recognizer.run()
    assert len(calls) == 2 and [o["text_excerpt"] for o in observations] == ["logo"] * 3
    recognizer.deadline = 0
    late = media_worker._observation("pdf_page_ocr", "pdf:page=3")
    recognizer.add(late, Image.new("RGB", (50, 40), "green"))
    recognizer.run()
    assert len(calls) == 2 and late["metadata"]["ocr_status"] == "deferred"


def test_oversized_and_malformed_images_are_refused_from_their_header(tmp_path):
    ihdr = b"IHDR" + struct.pack(">IIBBBBB", 5000, 4000, 8, 2, 0, 0, 0)
    big_png = b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + ihdr + struct.pack(">I", zlib.crc32(ihdr))
    vp8x = b"VP8X" + struct.pack("<I", 10) + bytes(4) + (4999).to_bytes(3, "little") + (3999).to_bytes(3, "little")
    files = {"big.png": big_png, "big.webp": b"RIFF" + struct.pack("<I", 4 + len(vp8x)) + b"WEBP" + vp8x,
             "text.png": b"not a picture"}
    for name, raw in files.items():  # headers only: a decoder would report a truncated file instead
        (tmp_path / name).write_bytes(raw)
    results = run(images=[task(tmp_path / name) for name in files])
    assert [r["status"] for r in results] == ["visual_input_too_large", "visual_input_too_large", "visual_unsupported_type"]
    assert not any(r["observations"] for r in results)


def test_a_page_is_never_rendered_over_the_pixel_limits():
    doc = fitz.open()
    for size in ((2000, 2000), (5000, 3000), (14_000, 20)):
        image = media_worker.render(doc.new_page(width=size[0], height=size[1]))
        assert image.width * image.height <= 3_000_000 and max(image.size) <= 2048


# ---------------------------------------------------------------------- audio
def wav(signal, width=3, rate=RATE):
    out = io.BytesIO()
    pcm = np.round(np.clip(signal, -1, 1) * (2 ** (8 * width - 1) - 1)).astype("<i4")
    with wave.open(out, "wb") as f:
        f.setnchannels(1), f.setsampwidth(width), f.setframerate(rate)
        f.writeframes(pcm.view(np.uint8).reshape(-1, 4)[:, :width].tobytes())
    return out.getvalue()


def glide(start, stop, seconds=0.6):
    """A voiced sound of moving pitch with two overtones."""
    t = np.arange(int(RATE * seconds)) / RATE
    phase = 2 * np.pi * (start * t + (stop - start) * t * t / (2 * seconds))
    return 0.3 * np.hanning(t.size) ** 0.3 * sum(np.sin(k * phase) / k for k in (1, 2, 3))


def quiet(seconds):
    return np.zeros(int(RATE * seconds))


RISE, FALL, TONE = glide(300, 700), glide(900, 500), 0.3 * np.sin(2 * np.pi * 500 * np.arange(RATE * 3) / RATE)
ONCE = np.concatenate([quiet(0.5), RISE, quiet(0.9)])
TWICE = np.concatenate([quiet(0.5), RISE, quiet(1.0)[128:], RISE, quiet(0.7)])  # the second is half a hop off the grid


def test_activity_is_located_at_any_loudness_and_never_claims_words_or_a_unique_place(tmp_path):
    noise = np.random.default_rng(5).normal(0, 0.1, RATE * 3)
    clips = {"loud": ONCE, "faint": ONCE * 1e-4, "twice": TWICE, "silence": quiet(3), "noise": noise, "tone": TONE}
    for name, signal in clips.items():
        (tmp_path / f"{name}.wav").write_bytes(wav(signal))
    results = dict(zip(clips, run(audio_wavs=[task(tmp_path / f"{name}.wav") for name in clips])))
    heard = {name: seen(r, "audio_activity")[0] for name, r in results.items()}
    for observation in heard.values():
        about = observation["metadata"]
        assert about["transcript_text"] is None and about["abstention"] == "acoustic_activity_only"
        assert about["ambiguous_occurrences"] is (len(observation["acoustic_occurrences"]) > 1)
    [loud], [faint] = heard["loud"]["acoustic_occurrences"], heard["faint"]["acoustic_occurrences"]
    assert abs(loud["start_s"] - 0.5) < 0.04 and abs(loud["end_s"] - 1.1) < 0.04
    assert (faint["start_s"], faint["end_s"]) == (loud["start_s"], loud["end_s"])
    assert len(heard["twice"]["acoustic_occurrences"]) == 2 and heard["twice"]["metadata"]["ambiguous_occurrences"] is True
    assert not any(heard[name]["acoustic_occurrences"] for name in ("silence", "noise", "tone"))


def test_white_noise_of_any_length_and_steady_tones_are_never_activity():
    for rate in (8_000, 48_000):
        for seed, seconds in ((0, 0.2), (1, 2), (2, 20), (3, 60)):
            noise = np.random.default_rng(seed).normal(0, 0.1, int(rate * seconds))
            assert not media_worker.audio_activity(media_worker.parse_wav(wav(noise, 2, rate)))["acoustic_occurrences"]
    for gain in (1, 1e-4):
        heard = media_worker.audio_activity(media_worker.parse_wav(wav(TONE * gain)))
        assert heard["activity_status"] == "stationary" and not heard["acoustic_occurrences"]


def test_a_query_clip_is_found_at_every_place_it_occurs_and_nowhere_else():
    match = media_worker.match_audio_query_clip
    both = match(wav(RISE * 1e-2), wav(TWICE))
    assert [round(o["start_s"], 1) for o in both["acoustic_occurrences"]] == [0.5, 2.1] and both["ambiguous_occurrences"]
    mixed = wav(np.concatenate([quiet(0.5), RISE, quiet(1.0), FALL, quiet(0.7)]))
    [only] = match(wav(FALL), mixed)["acoustic_occurrences"]
    assert abs(only["start_s"] - 2.1) < 0.04
    [edge] = match(wav(RISE), wav(np.concatenate([RISE, quiet(1)])))["acoustic_occurrences"]  # at the very first frame
    assert edge["start_s"] == 0
    noise = np.random.default_rng(6).normal(0, 0.1, RATE)
    for query, target in ((FALL, ONCE), (noise, ONCE), (RISE, np.tile(noise, 5)), (quiet(1), ONCE), (TONE[:RATE], TONE)):
        assert match(wav(query), wav(target))["acoustic_occurrences"] == []


def test_bad_wav_files_are_refused_before_their_audio_is_touched(tmp_path):
    good = wav(ONCE, 2)
    field = lambda at, form, value: good[:at] + struct.pack(form, value) + good[at + struct.calcsize(form):]
    files = {"cut.wav": good[:-100], "lies.wav": field(40, "<I", 2**31), "slow.wav": field(24, "<I", 4000),
             "many.wav": field(22, "<H", 9), "float.wav": field(20, "<H", 3), "odd.wav": field(32, "<H", 3),
             "head.wav": good[:20], "long.wav": wav(np.zeros(8_000 * 3_601), 1, 8_000)}
    for name, raw in files.items():
        (tmp_path / name).write_bytes(raw)
    with open(tmp_path / "huge.wav", "wb") as f:
        f.write(good)
        f.truncate(64 * 1024 * 1024 + 1)
    tasks = [task(tmp_path / name) for name in files]
    tasks.append({**tasks[0], "source_id": "huge.wav", "path": str(tmp_path / "huge.wav")})  # refused before it is hashed
    status = {r["source_id"]: r["status"] for r in run(audio_wavs=tasks)}
    assert {n for n, s in status.items() if s == "malformed_wav"} == {"cut.wav", "lies.wav", "odd.wav", "head.wav"}
    assert {n for n, s in status.items() if s == "unsupported_wav"} == {"slow.wav", "many.wav", "float.wav"}
    assert {n for n, s in status.items() if s == "input_too_large"} == {"long.wav", "huge.wav"}


# ---------------------------------------------------------------------- video and the request itself
def test_video_keyframes(tmp_path):
    av = pytest.importorskip("av")
    path = tmp_path / "clip.mp4"
    with av.open(str(path), "w") as out:
        stream = out.add_stream("mpeg4", rate=10)
        stream.width, stream.height, stream.pix_fmt, stream.gop_size = 1280, 64, "yuv420p", 2
        for i in range(60):
            out.mux(stream.encode(av.VideoFrame.from_ndarray(np.full((64, 1280, 3), 4 * i, np.uint8), format="rgb24")))
        out.mux(stream.encode())
    (tmp_path / "fake.mp4").write_bytes(b"#EXTM3U\n#EXTINF:1,\nfile:///etc/hosts\n")
    real, fake = run(videos=[task(path), task(tmp_path / "fake.mp4")])
    frames = seen(real, "video_keyframe")
    assert real["status"] == "ok" and 2 <= len(frames) <= 12 and frames[0]["metadata"]["time_s"] == 0
    assert frames[-1]["metadata"]["time_s"] > 5
    assert fake["status"] != "ok" and not fake["observations"]


TEXTURE = np.kron(np.random.default_rng(1).integers(40, 216, (24, 60, 3), np.uint8), np.ones((8, 8, 1), np.uint8))


def movie(path, pictures, rate=20, sound=None, sound_at=0.0, begin=0.0, times=None, last_ms=None):
    """A video with a single keyframe, and mono sound at `RATE` that begins `sound_at` seconds after its pictures. These follow one
    another at a constant `rate`, or are shown at `times` in milliseconds, and the last one
    for `last_ms`."""
    av = pytest.importorskip("av")
    with av.open(str(path), "w") as out:
        rate = rate if times is None else 1000
        shown = out.add_stream("mpeg4", rate=rate)
        shown.height, shown.width = pictures[0].shape[:2]
        shown.pix_fmt, shown.gop_size, shown.bit_rate = "yuv420p", 600, 4_000_000
        heard = None if sound is None else out.add_stream("aac", rate=RATE, layout="mono")
        for i, picture_ in enumerate(pictures):
            frame = av.VideoFrame.from_ndarray(picture_, format="rgb24")
            frame.pts, frame.time_base = (i if times is None else times[i]) + round(begin * rate), Fraction(1, rate)
            for packet in shown.encode(frame):
                if last_ms is not None and i == len(pictures) - 1:
                    packet.duration = round(last_ms / 1000 / packet.time_base)
                out.mux(packet)
        out.mux(shown.encode())
        for at in range(0, 0 if sound is None else sound.size - 1023, 1024):
            frame = av.AudioFrame.from_ndarray(sound[None, at:at + 1024].astype(np.float32), format="fltp", layout="mono")
            frame.sample_rate, frame.time_base, frame.pts = RATE, Fraction(1, RATE), at + round((sound_at + begin) * RATE)
            out.mux(heard.encode(frame))
        if heard is not None:
            out.mux(heard.encode())
    return path


def lead(place, target):
    """Make `place` a folder that is really `target`."""
    if sys.platform == "win32":
        import _winapi
        _winapi.CreateJunction(str(target), str(place))  # a symbolic link takes a privilege there
    else:
        os.symlink(target, place, target_is_directory=True)


def read(monkeypatch, path, transcriber=None, deadline=float("inf"), **request):
    """The answer about one video, read in this process, with a stand-in for the speech model."""
    if transcriber:
        monkeypatch.setattr(_moonshine, "find_model", lambda: ("ready", Path(".")))
        monkeypatch.setattr(_moonshine, "load", lambda folder: types.SimpleNamespace(transcribe=transcriber))
    result = {"observations": []}
    media_worker.read_video(task(path, **request), result, media_worker.Recognizer(deadline))
    return result


def rows_of(result):
    """The rows an answer without a `shard_dir` holds, checked as they would be from a file."""
    data = base64.b64decode(result["shard_b64"])
    assert hashlib.sha256(data).hexdigest() == result["shard"]["sha256"] and len(data) - 264 * result["shard"]["rows"] < 1024
    rows = np.load(io.BytesIO(data), allow_pickle=False)
    assert rows.dtype == temporal.TEMPORAL_ROW_V1 and len(rows) == result["shard"]["rows"]
    return rows


visual = lambda rows, name: rows["visual_features"][:, temporal.V[name]]
acoustic = lambda rows, name: rows["acoustic_features"][:, temporal.A[name]]
hottest = lambda row: tuple(int(i) for i in np.unravel_index(row["motion_grid"].argmax(), temporal.GRID))


def burst(seconds=5, at=(2.2, 2.7), rate=20):
    """A still picture in which a small bright thing moves for a moment, in row 3 of the grid and column 12 or 13."""
    out = [TEXTURE[:, :256].copy() for _ in range(seconds * rate)]
    for i in range(round(at[0] * rate), round(at[1] * rate)):
        out[i][48:64, 192 + 4 * (i % 4):208 + 4 * (i % 4)] = 250
    return out


@pytest.mark.parametrize("name,begin", [("clip.mp4", 0.0), ("clip.mkv", 3.0)])
def test_a_burst_between_keyframes_is_seen_and_sound_keeps_its_place_in_time(tmp_path, no_extras, monkeypatch, name, begin):
    pytest.importorskip("av")
    monkeypatch.delenv("PYTHONPATH")
    path = movie(tmp_path / name, burst(), sound=np.concatenate([quiet(0.5), glide(200, 260, 1.0), quiet(1.4)]), sound_at=1.0, begin=begin)
    looked, measured = run(videos=[task(path), task(path, task_start_ms=0)])
    assert [o["metadata"]["time_s"] for o in seen(looked, "video_keyframe")] == [0]  # no keyframe is near the burst
    assert "shard" not in looked and not measured["observations"]  # each request does one thing
    assert (measured["complete"], measured["complete_until_ms"], measured["duration_ms"], measured["gaps"]) == (True, 5000, 5000, [])
    assert measured["origin_us"] == begin * 1e6 and (measured["video_stream"], measured["audio_stream"]) == (0, 1)
    rows = rows_of(measured)
    assert rows["start_ms"].tolist() == [0, 1000, 2000, 3000, 4000] and set(rows["duration_ms"]) == {1000}
    assert visual(rows, "raw_motion_peak").argmax() == 2 and hottest(rows[2])[0] == 3 and hottest(rows[2])[1] in (12, 13)
    assert visual(rows, "raw_motion_peak")[2] > 10 * np.delete(visual(rows, "raw_motion_peak"), 2).max()
    heard = rows["flags"] & temporal.FLAG_ACOUSTIC_VALID != 0
    assert heard.tolist() == [False, True, True, True, False]  # before it begins and after it ends it is not called silent
    assert np.isnan(rows["acoustic_features"][~heard]).all() and not (rows["flags"] & temporal.FLAG_GAP).any()
    assert np.allclose(acoustic(rows, "activity_frac")[1:3], 0.5, atol=0.08)  # it sounds from 1.5 s to 2.5 s
    assert (rows["sample_counts"][:, 0] == 2).all() and (rows["sample_counts"][1:, 1] == 4).all()


def test_camera_movement_is_taken_out_of_the_grid_but_never_out_of_the_raw_numbers():
    def measure(pictures):
        track, rows = temporal.VisualTrack(0), temporal.empty_rows(0, 3000)
        for i, whole in enumerate(pictures):
            squeezed = np.asarray(Image.fromarray(whole).resize(temporal.TINY[::-1], Image.BOX))
            track.add(i * 250, squeezed, whole if i % 2 == 0 else None)
        track.fill(rows)
        return rows

    pan = [np.ascontiguousarray(TEXTURE[:, 10 * i:10 * i + 256]) for i in range(12)]
    both = [p.copy() for p in pan]
    for i, p in enumerate(both):
        p[100:120, 60 + 24 * (i % 2):80 + 24 * (i % 2)] = 255
    still = [TEXTURE[:, :256].copy() for _ in range(12)]
    for i, p in enumerate(still):
        p[100:120, 60 + 24 * (i % 2):80 + 24 * (i % 2)] = 255
    moved, mixed, local = map(measure, (pan, both, still))
    for rows in (moved, mixed, local):
        assert (rows["flags"] & temporal.FLAG_COMP_VALID).all() and (rows["sample_counts"][:, 1] == rows["sample_counts"][:, 3]).all()
        assert not (rows["flags"] & temporal.FLAG_SHOT_BOUNDARY).any()
    assert (visual(moved, "raw_motion_peak") > 0.2).all() and (visual(moved, "comp_motion_peak") < 0.1 * visual(moved, "raw_motion_peak")).all()
    assert (visual(mixed, "comp_motion_peak") > 5 * visual(moved, "comp_motion_peak")).all()
    assert (visual(mixed, "raw_motion_mean") > 5 * visual(mixed, "comp_motion_mean")).all()  # both numbers are kept
    assert np.allclose(visual(local, "raw_motion_peak"), visual(local, "comp_motion_peak"), atol=0.01)  # a still camera takes nothing
    for rows in (mixed, local):
        assert all(hottest(row)[0] in (6, 7) and hottest(row)[1] in (3, 4, 5, 6) for row in rows)
    # Where nothing has any texture nobody can tell whether the camera moved: what differs is kept, and marked.
    plain = measure([np.where(np.arange(256)[:, None] // 16 == i, 250, 60).astype(np.uint8)[None].repeat(192, 0).repeat(3, 2) for i in range(12)])
    assert (plain["flags"] & temporal.FLAG_COMP_UNCERTAIN).all() and not (plain["flags"] & temporal.FLAG_COMP_VALID).any()
    assert (visual(plain, "comp_motion_peak") > 0.2).all()
    # A cut is neither: the pair is left out, and the rows after it are never compared with those before.
    cut = measure(still[:6] + [255 - p // 3 for p in still[6:]])
    assert [bool(f & temporal.FLAG_SHOT_BOUNDARY) for f in cut["flags"]] == [False, True, False]


BOTH = temporal.FLAG_MOTION_VALID | temporal.FLAG_COMP_VALID | temporal.FLAG_ACOUSTIC_VALID


@pytest.mark.parametrize("lost", ["other seconds", "a gap", "not finite"])
def test_movement_and_sound_are_compared_only_over_seconds_in_which_both_were_measured(lost):
    noise = np.random.default_rng(0).normal(0, 1, (2, 31))
    rows = temporal.empty_rows(0, 31_000)
    rows["flags"], other = BOTH, slice(0, 21)
    rows["visual_features"][:, temporal.V["comp_motion_peak"]], rows["acoustic_features"][:, temporal.A["log_rms"]] = 0.1 + 0.002 * noise[0], -40 + noise[1]
    whole = rows.copy()
    temporal.fill_cross_modal(whole, rows[:0])
    assert whole["flags"][20] & temporal.FLAG_CROSS_MODAL_VALID
    if lost == "other seconds":  # ten of each before the last one, but only one of both
        rows["flags"][0:10] = BOTH & ~temporal.FLAG_MOTION_VALID
        rows["flags"][10:19] = BOTH & ~temporal.FLAG_ACOUSTIC_VALID
    elif lost == "a gap":
        rows["flags"][5:19] |= temporal.FLAG_GAP
    else:
        rows["visual_features"][5:12, temporal.V["comp_motion_peak"]] = np.inf
        rows["acoustic_features"][12:19, temporal.A["log_rms"]] = -np.inf
    temporal.fill_cross_modal(rows, rows[:0])
    assert not (rows["flags"][other] & temporal.FLAG_CROSS_MODAL_VALID).any() and np.isnan(rows["cross_modal_features"][other]).all()
    assert rows["flags"][30] & temporal.FLAG_CROSS_MODAL_VALID and np.isfinite(rows["cross_modal_features"][30]).all()  # eleven of both


def test_half_of_a_new_scene_is_not_taken_for_a_camera_that_stands_still():
    a = np.asarray(Image.fromarray(TEXTURE[:, :256]).resize(temporal.TINY[::-1], Image.BOX))
    dim = np.asarray(Image.fromarray(255 - TEXTURE[:, 200:456] // 4).resize(temporal.TINY[::-1], Image.BOX))
    split = a.copy()
    split[:, 64:] = dim[:, 64:]
    track, rows = temporal.VisualTrack(0), temporal.empty_rows(0, 1000)
    for at, shown in ((0, a), (250, split)):
        track.add(at, shown, None)
    track.fill(rows)
    assert rows["flags"][0] & temporal.FLAG_SHOT_BOUNDARY and not rows["flags"][0] & temporal.FLAG_COMP_VALID


def test_a_new_slide_in_the_same_colors_is_a_cut_and_what_only_moves_or_brightens_is_none():
    def cut(a, b):
        track, rows = temporal.VisualTrack(0), temporal.empty_rows(0, 1000)
        for at, shown in ((0, a), (250, b)):
            track.add(at, shown, None)
        track.fill(rows)
        assert visual(rows, "shot_change")[0] < temporal.CUT_MIN  # the colors alone do not tell
        return bool(rows["flags"][0] & temporal.FLAG_SHOT_BOUNDARY)

    whole = np.kron(np.random.default_rng(1).integers(40, 216, (24, 60, 3), np.uint8), np.ones((4, 4, 1), np.uint8))
    a = whole[:, :128]
    assert cut(a, a[::-1, ::-1])
    slide = np.full((*temporal.TINY, 3), 16, np.uint8)  # dark, with something in 30% of it
    text = np.kron(np.random.default_rng(2).integers(0, 2, (12, 20), np.uint8), np.ones((4, 4), np.uint8))[..., None] * 200 + 20
    slide[24:72, 24:104] = text
    turned, nudged, lit = slide.copy(), slide.copy(), np.full_like(slide, 80)
    turned[24:72, 24:104] = text[::-1, ::-1]
    nudged[24:40, 24:48] = text[8:24, 8:32]  # a small part of it changes
    assert cut(slide, turned)

    pan, both = whole[:, 5:133], whole[:, 5:133].copy()
    both[50:60, 30:40] = 215
    assert not any(cut(before, after) for before, after in ((a, pan), (a, both), (slide, nudged), (lit, lit + 40)))


def test_changes_are_measured_within_a_shot_only_and_nothing_missing_is_called_still():
    rows = temporal.empty_rows(0, 40_000)
    assert not rows["flags"].any() and np.isnan(rows["visual_features"]).all()
    rows["flags"] = BOTH
    noise = np.random.default_rng(0).normal(0, 1, (2, 40))
    rows["visual_features"][:, temporal.V["comp_motion_peak"]] = 0.1 + 0.002 * noise[0]
    rows["acoustic_features"][:, temporal.A["log_rms"]] = -40 + 0.3 * noise[1]
    rows["visual_features"][20, temporal.V["comp_motion_peak"]], rows["acoustic_features"][20, temporal.A["log_rms"]] = 0.5, -20
    rows["flags"][25] |= temporal.FLAG_SHOT_BOUNDARY
    whole = rows.copy()
    temporal.fill_cross_modal(whole, rows[:0])
    known = whole["flags"] & temporal.FLAG_CROSS_MODAL_VALID != 0
    assert known.tolist() == [10 <= i < 25 or i >= 36 for i in range(40)]  # ten seconds of the same shot come first
    z = whole["cross_modal_features"]
    assert z[20, :3].tolist() == [8, 8, 8] and abs(z[21:25, :2]).max() < 3 and z[20, 3] == 0
    assert np.isfinite(z[known]).all() and np.isnan(z[~known]).all()
    parts = [rows[:18].copy(), rows[18:].copy()]
    temporal.fill_cross_modal(parts[0], rows[:0]), temporal.fill_cross_modal(parts[1], parts[0])
    assert np.concatenate(parts).tobytes() == whole.tobytes()  # where a video is cut into tasks changes nothing


def together(seconds, of=lambda x, noise: noise, seed=0):
    """Rows of which the loudness is `of` the movement and a noise that has nothing to do with it."""
    x, noise = np.random.default_rng(seed).normal(0, 1, (2, seconds + 3))
    rows = temporal.empty_rows(0, seconds * 1000)
    rows["flags"] = BOTH
    rows["visual_features"][:, temporal.V["comp_motion_peak"]] = 0.5 + 0.02 * x[3:]
    rows["acoustic_features"][:, temporal.A["log_rms"]] = -40 + 3 * of(x, noise)[3:]
    temporal.fill_cross_modal(rows, rows[:0])
    return rows["cross_modal_features"][:, 3]


def test_a_lag_is_told_only_if_enough_seconds_speak_for_every_lag_and_agree_well(monkeypatch):
    late = lambda x, noise: np.roll(x, 2)  # the sound follows by two seconds
    told = together(30, late)
    assert np.isnan(told[:10]).all()  # what is usual takes ten seconds to know, as before
    assert (told[10:17] == temporal.LAG_UNDEFINED).all() and (told[17:] == 2).all()  # with three seconds of lag, 18 rows give 15 pairs
    monkeypatch.setattr(temporal, "BASE_MAX", 16)  # never more than 17 rows
    assert (together(30, late)[10:] == temporal.LAG_UNDEFINED).all()
    monkeypatch.undo()

    weak = lambda x, noise: 0.5 * np.roll(x, 2) + 0.87 * noise  # they agree by a half
    known = [together(21, weak, seed)[20] for seed in range(40)]
    assert sum(lag == temporal.LAG_UNDEFINED for lag in known) >= 30
    unrelated = [together(21, seed=seed)[20] for seed in range(100)]
    assert sum(lag != temporal.LAG_UNDEFINED for lag in unrelated) <= 5
    specs = {temporal.temporal_spec()}
    for name, other in (("LAG_MIN_PAIRS", 14), ("LAG_MIN_R", 0.6), ("STRUCTURAL_CUT_MIN", 35.0), ("STRUCTURAL_CUT_WIDE", 0.5)):
        with monkeypatch.context() as patch:
            patch.setattr(temporal, name, other)
            specs.add(temporal.temporal_spec())
    assert len(specs) == 5  # what was measured by other limits is measured again


@pytest.mark.parametrize("feature,usual,here,told", [("cadence", 1.0, 0.25, "time between onsets of sound became shorter"),
                                                     ("cadence", 0.3, 1.2, "time between onsets of sound became longer"),
                                                     ("active_run_mean", 0.4, 1.6, "stretches of sound became longer")])
def test_a_question_about_cadence_is_answered_by_the_cadence_that_was_measured(feature, usual, here, told):
    rows = temporal.empty_rows(0, 60_000)
    rows["flags"], rows["acoustic_features"] = temporal.FLAG_ACOUSTIC_VALID, 0.5
    rows["acoustic_features"][:, temporal.A["log_rms"]] = -30
    rows["acoustic_features"][:, temporal.A[feature]] = usual
    query = temporal.parse_temporal_query("does the cadence of the speaker change")
    assert "cadence" in query.concepts and "pauses" not in query.concepts
    best = lambda: temporal.rank_windows(rows, query, 1)[0]
    before = best()
    rows["acoustic_features"][30:40, temporal.A[feature]] = here  # nothing else changes
    after = best()
    assert after.score > before.score + 0.05 and 30_000 <= after.start_ms and after.end_ms <= 40_000 and told in after.signals
    assert not any("became" in signal for signal in before.signals)


def test_a_share_of_pauses_is_never_told_as_their_length():
    rows = temporal.empty_rows(0, 40_000)
    rows["flags"], rows["acoustic_features"] = temporal.FLAG_ACOUSTIC_VALID, 0.5
    pauses = rows["acoustic_features"][:, temporal.A["pause_density"]]
    for here, usual, told in ((0.6, 0.1, "elevated pause fraction"), (0.1, 0.6, "reduced pause fraction"), (0.5, 0.5, "high acoustic pause fraction, about 50%")):
        pauses[:], pauses[20:30] = usual, here
        signals, _ = temporal.describe(rows, 20, 30, temporal.parse_temporal_query("long pauses"))
        assert signals[0] == told and not any(re.search("pauses? became|speech", s) for s in signals)


def shades(*of, size=(180, 320)):
    """Pictures of one grey each, by which a stand-in for text recognition knows them."""
    return [np.full((*size, 3), shade, np.uint8) for shade in of]


def reads(monkeypatch, says):
    """Have text recognition read `says(shade of the picture)`, and note the shape of whatever it is given."""
    given = []

    def engine(pixels):
        given.append(pixels.shape)
        text = says(int(pixels[pixels.shape[0] // 2, pixels.shape[1] // 2, 0]))
        return ([([[0, 0]] * 4, text, 1.0)] if text else []), None
    monkeypatch.setattr(media_worker.Recognizer, "_load", staticmethod(lambda: engine))
    return given


def test_text_is_looked_for_in_exactly_the_tiles_that_are_shown(tmp_path, monkeypatch):
    path = movie(tmp_path / "clip.mp4", shades(20, 80, 140, 200, size=(720, 1280)), rate=1)
    given = reads(monkeypatch, lambda shade: "Agenda" if shade < 110 else "")
    result = read(monkeypatch, path, sheet=[0, 4000])
    assert given == [(254, 480, 3)] * 4 and result["sheet"]["frame_ms"] == (0, 1000, 2000, 3000)
    assert [verdict for *_, verdict in result["tiles"]] == ["clean"] * 4 and result["sheet"]["pixels"] == "inspected"
    served = Image.open(io.BytesIO(base64.b64decode(result["sheet"]["png_b64"]))).convert("RGB")
    for n, (_, digest, _) in enumerate(result["tiles"]):
        left, top = n % 2 * 480, n // 2 * 270
        assert digest == hashlib.sha256(b"480x254:" + served.crop((left, top, left + 480, top + 254)).tobytes()).hexdigest()

    again = read(monkeypatch, path, sheet=[0, 4000], known_tiles=result["tile_texts"])
    assert len(given) == 4 and again["tiles"] == result["tiles"] and again["sheet"]["png_sha256"] == result["sheet"]["png_sha256"]  # none is read twice


def test_only_the_small_tiles_of_a_sheet_are_read_the_fast_way(tmp_path, monkeypatch):
    path = movie(tmp_path / "clip.mp4", shades(20, 80, size=(720, 1280)), rate=1)
    given = reads(monkeypatch, lambda shade: "Agenda")
    engine, used = media_worker.Recognizer(float("inf"))._load(), []
    monkeypatch.setattr(media_worker.Recognizer, "_load", lambda self: used.append(self.sheet) or engine)
    read(monkeypatch, path)
    assert used == [False] and max(given) > (254, 480, 3)
    read(monkeypatch, path, sheet=[0, 2000])
    assert used == [False, True]
    given.clear()
    for size, count in (((481, 254), 2), ((480, 255), 2), ((480, 254), 1), ((320, 164), media_worker.MAX_TILES + 1)):
        monkeypatch.setattr(media_worker, "render_video_contact_sheet",
                            lambda sid, frames, start, end, inspect, **_: inspect(["0" * 64] * count, [Image.new("RGB", size)] * count))
        with pytest.raises(media_worker.Refused, match="visual_input_malformed"):
            read(monkeypatch, path, sheet=[0, 2000])
    assert not given


@pytest.mark.parametrize("how", ["named", "absent", "anything", "TypeError", "ValueError"])
def test_a_video_is_opened_by_versions_of_the_library_that_take_the_option_and_by_those_that_do_not(tmp_path, monkeypatch, how):
    av = pytest.importorskip("av")
    path, real, asked, looked = movie(tmp_path / "clip.mp4", [TEXTURE[:48, :64]] * 2, rate=1), av.open, [], []

    def named(file, mode=None, format=None, *, metadata_errors="strict"):
        asked.append((format, metadata_errors))
        return real(file, format=format)

    def absent(file, mode=None, format=None):
        asked.append((format, None))
        return real(file, format=format)

    def anything(file, format=None, **more):
        asked.append((format, more.get("metadata_errors")))
        return real(file, format=format)

    def look(opener, read=media_worker.signature):
        looked.append(opener)
        if how.endswith("Error"):
            raise {"TypeError": TypeError, "ValueError": ValueError}[how]("it does not say what it takes")
        return read(opener)

    def fails(file, format=None):
        asked.append(format)
        raise TypeError("a real failure")

    monkeypatch.setattr(media_worker, "signature", look)
    monkeypatch.setattr(av, "open", {"absent": absent, "anything": anything}.get(how, named))
    with open(path, "rb") as stream:
        video = media_worker.Video(stream, path.name)
        video.rewind()
        video.rewind()
        video.close()
        assert asked == [("mp4", {"named": "ignore", "absent": None, "anything": None}.get(how, "strict"))] * 3 and len(looked) == 1
        asked.clear()
        monkeypatch.setattr(av, "open", fails)
        with pytest.raises(TypeError, match="a real failure"):
            media_worker.Video(stream, path.name)
        assert asked == ["mp4"]  # it is not tried again


def test_a_secret_is_found_over_tiles_of_which_some_were_read_before(tmp_path, monkeypatch):
    path = movie(tmp_path / "clip.mp4", shades(20, 90, 200), rate=1)
    words = {20: "Agenda", 90: "password:", 200: SECRET}
    given = reads(monkeypatch, lambda shade: words[min(words, key=lambda k: abs(k - shade))])
    first = read(monkeypatch, path, sheet=[0, 2000])
    assert first["tile_texts"] and [verdict for *_, verdict in first["tiles"]] == ["clean", "clean"] and len(given) == 2  # a label alone is none
    for consent in (False, True):
        given.clear()
        result = {"observations": []}
        with pytest.raises((media_worker.Refused, visual_open.VisualOpenError), match="secret_refused"):
            media_worker.read_video(task(path, sheet=[0, 3000], known_tiles=first["tile_texts"], allow_uninspected_visual=consent), result,
                                    media_worker.Recognizer(float("inf")))
        assert len(given) == 1 and "secret" in [verdict for *_, verdict in result["tiles"]] and "sheet" not in result
        assert SECRET not in json.dumps(result)


def inked_shades(*of):
    """Pictures of `(508, 960)` (`2x` a `480x254` `2x2` tile frame) with dark glyph strokes inside the mock text boxes."""
    out = []
    for shade in of:
        frame = np.full((508, 960, 3), shade, np.uint8)
        for x0, y0, x1, y1 in ((30, 26, 80, 34), (30, 66, 80, 74), (110, 66, 130, 74), (160, 66, 180, 74), (205, 66, 215, 74), (260, 66, 280, 74)):
            frame[2 * y0:2 * y1, 2 * x0:2 * x1] = shade // 4
        out.append(frame)
    return out


def unsure(monkeypatch, says):
    """Have text recognition find `says(shade of the tile)`, a list of `(box, text, score)`, but nothing where a box was masked flat. Counts its readings."""
    given = []

    def engine(pixels):
        given.append(1)

        def lit(box):
            if not all(np.isfinite(np.ravel(box))):
                return True
            patch = pixels[int(box[0][1]) + 1:int(box[-1][1]), int(box[0][0]) + 1:int(box[1][0])]
            return bool(patch.any() and (int(np.ptp(pixels[:, 20:460])) <= 4 or int(np.ptp(patch)) > 8))

        return [line for line in says(int(pixels[5, 310, 0])) if lit(line[0])], None
    monkeypatch.setattr(media_worker.Recognizer, "_load", lambda self: engine)
    return given


def at(left, top, right, bottom):
    return [[left, top], [right, top], [right, bottom], [left, bottom]]


def sheet_of(path, **more):
    """`(refusal or None, the answer)` for a sheet of all of a video of one picture a second."""
    result = {"observations": []}
    try:
        media_worker.read_video(task(path, sheet=[0, 3000], **more), result, media_worker.Recognizer(float("inf")))
    except (media_worker.Refused, visual_open.VisualOpenError) as exc:
        return exc.reason, result
    return None, result


def served_tiles(result):
    served = Image.open(io.BytesIO(base64.b64decode(result["sheet"]["png_b64"]))).convert("RGB")
    return [np.asarray(served.crop((x, y, x + 480, y + 254))) for x, y in ((0, 0), (480, 0), (0, 270))]


def test_what_could_not_be_read_in_a_tile_is_blacked_out_and_the_tile_read_again_as_it_is_served(tmp_path, monkeypatch):
    path, sure = movie(tmp_path / "clip.mp4", inked_shades(40, 120, 200), rate=1), (at(20, 20, 90, 40), "Agenda", 0.9)
    given = unsure(monkeypatch, lambda shade: [sure, *([(at(100, 60, 140, 80), "A9enba", 0.3), (at(200, 60.5, 219.2, 80), "", 0.8)] if 80 < shade < 160 else [])])
    refusal, result = sheet_of(path)
    assert refusal is None and result["sheet"]["pixels"] == "inspected" and result["sheet"]["redacted_tiles"] == (1000,) and len(given) == 4
    assert "A9enba" not in json.dumps(result) and [verdict for *_, verdict in result["tiles"]] == ["clean"] * 3
    tiles = served_tiles(result)
    for tile, (_, digest, _) in zip(tiles, result["tiles"]):
        assert digest == hashlib.sha256(b"480x254:" + tile.tobytes()).hexdigest() and digest in result["tile_texts"]
    assert len(result["tile_texts"]) == 3  # the tile as it was before is not remembered as a clean one
    masked = np.zeros((254, 480), bool)
    masked[55:86, 95:146] = masked[55:86, 195:226] = True
    assert int(np.ptp(tiles[1][55:86, 95:146])) == 0 and int(np.ptp(tiles[1][55:86, 195:226])) == 0
    assert (tiles[1][masked] > 105).all() and tiles[1][26:34, 30:80].min() < 50 and tiles[0][26:34, 30:80].min() < 20

    deeper = lambda count: lambda shade: [(at(100 + 50 * n, 60, 140 + 50 * n, 80), "", 0.1) for n in range(count) if n < rounds[0]]
    for count, refused in ((2, None), (3, "visual_uninspected_pixels")):  # each time one more is found
        rounds = [0]
        engine = deeper(count)
        unsure(monkeypatch, lambda shade: rounds.__setitem__(0, rounds[0] + 1) or engine(shade) if 80 < shade < 160 else [])
        refusal, result = sheet_of(path)
        assert refusal == refused and (refused is None or "sheet" not in result and len(result["tile_texts"]) == 2)
    rounds = [0]
    refusal, result = sheet_of(path, allow_uninspected_visual=True)
    shown_t1 = served_tiles(result)[1]
    assert refusal is None and result["sheet"]["pixels"] == "uninspected"
    assert int(np.ptp(shown_t1[55:86, 95:146])) == 0 and int(np.ptp(shown_t1[55:86, 145:196])) == 0 and shown_t1[66:74, 205:215].min() < 50


LABEL, VALUE, FAINT = "password:", SECRET + "7", 0.2


@pytest.mark.parametrize("first,then,known", [
    ([(at(20, 20, 90, 40), f"{LABEL} {VALUE}", FAINT)], [], False),  # beneath the mask that would be made
    ([(at(20, 20, 90, 40), f"{LABEL} {VALUE}", 0.9), (at(20, 60, 90, 80), "", FAINT)], [], False),
    ([(at(20, 20, 90, 40), LABEL, 0.9)], [(at(20, 20, 90, 40), VALUE, FAINT)], False),
    ([(at(20, 20, 90, 40), LABEL, FAINT)], [(at(20, 20, 90, 40), VALUE, 0.9)], False),
    ([(at(20, 20, 90, 40), LABEL, 0.9)], [(at(20, 20, 90, 40), VALUE, FAINT)], True),  # the first was read earlier
    ([(at(20, 20, 90, 40), LABEL, 0.9)], [(at(20, 20, 90, 40), "~", FAINT), (at(20, 60, 90, 80), VALUE, 0.9)], False),  # with something unsure between
    ([(at(20, 20, 90, 40), f"{LABEL} {VALUE}", FAINT), ([[float("nan")] * 2] * 4, "", FAINT)], [], False)])  # beside a place that cannot be told
def test_a_credential_refuses_the_sheet_however_unsure_it_was_read(tmp_path, monkeypatch, first, then, known):
    path = movie(tmp_path / "clip.mp4", shades(40, 120, 200, size=(720, 1280)), rate=1)
    more = {}
    if known:
        unsure(monkeypatch, lambda shade: first if shade < 80 else [])
        more = {"known_tiles": sheet_of(path)[1]["tile_texts"]}
        more["known_tiles"] = {digest: text for digest, text in more["known_tiles"].items() if text}
        assert len(more["known_tiles"]) == 1
    unsure(monkeypatch, lambda shade: [])
    plain = {when: digest for when, digest, _ in sheet_of(path)[1]["tiles"]}
    given = unsure(monkeypatch, lambda shade: first if shade < 80 else then if shade < 160 else [])
    for consent in (False, True):
        given.clear()
        refusal, result = sheet_of(path, allow_uninspected_visual=consent, **more)
        secrets = {when: digest for when, digest, verdict in result["tiles"] if verdict == "secret"}
        assert refusal == "secret_refused" and "sheet" not in result and secrets and len(given) == 3 - known
        assert SECRET not in json.dumps(result) and all(plain[when] == digest for when, digest in secrets.items())


def test_a_credential_that_only_a_later_reading_finds_is_told_of_the_tile_as_it_was_before(tmp_path, monkeypatch):
    path, noise = movie(tmp_path / "clip.mp4", inked_shades(40, 120, 200), rate=1), (at(20, 20, 90, 40), "~", FAINT)
    unsure(monkeypatch, lambda shade: [])
    plain = [digest for _, digest, _ in sheet_of(path)[1]["tiles"]]
    for consent in (False, True):
        looks = []
        unsure(monkeypatch, lambda shade: ([(at(20, 60, 90, 80), VALUE, FAINT)] if looks.count(1) > 1 else [noise]) if 80 < shade < 160 and not looks.append(1)
               else [(at(20, 20, 90, 40), LABEL, 0.9)] if shade < 80 else [])
        refusal, result = sheet_of(path, allow_uninspected_visual=consent)  # the label is in a tile that did not change
        assert refusal == "secret_refused" and "sheet" not in result and [t for t in result["tiles"] if t[2] == "secret"][-1][:2] == [1000, plain[1]]


@pytest.mark.parametrize("box", [[[float("nan")] * 2] * 4, at(-5, 20, 90, 40), at(20, 20, 500, 40), at(20, 20, 90, 260),
                                 at(90, 20, 90, 40), at(20, 20, 90, 40)[:3], "failed"])
def test_a_place_that_cannot_be_told_is_never_taken_for_blacked_out(tmp_path, monkeypatch, box):
    path = movie(tmp_path / "clip.mp4", shades(40, 120, 200, size=(720, 1280)), rate=1)

    def engine(pixels):
        if box == "failed":
            raise RuntimeError("out of order")
        return [(box, "A9enba", FAINT)], None
    monkeypatch.setattr(media_worker.Recognizer, "_load", lambda self: engine)
    refusal, result = sheet_of(path)
    assert refusal == "visual_uninspected_pixels" and not result["tile_texts"] and "sheet" not in result
    refusal, result = sheet_of(path, allow_uninspected_visual=True)
    assert refusal is None and result["sheet"]["pixels"] == "uninspected" and "redacted_tiles" not in result["sheet"]


BROKEN = [None, "box", [[1, 2, 3]] * 4, [["x", "y"]] * 4, [], at(20, 20, 90, 40)[:3], [[float("nan")] * 2] * 4, [[20, 20], [90, 20], [90, float("inf")], [20, 40]]]


@pytest.mark.parametrize("box", BROKEN)
def test_a_malformed_box_hides_no_credential_and_vouches_for_nothing(tmp_path, monkeypatch, box):
    path, good = movie(tmp_path / "clip.mp4", shades(40, 120, 200, size=(720, 1280)), rate=1), at(20, 20, 90, 40)
    says = lambda lines: monkeypatch.setattr(media_worker.Recognizer, "_load", lambda self: lambda pixels: (lines(int(pixels[5, 310, 0])), None))
    says(lambda shade: [])
    plain = {when: digest for when, digest, _ in sheet_of(path)[1]["tiles"]}
    odd = (box, "Agenda", 0.9)
    for first, then in (([odd, (good, f"{LABEL} {VALUE}", 0.9)], []), ([(good, f"{LABEL} {VALUE}", FAINT), odd], []), ([(box, f"{LABEL} {VALUE}", 0.9)], []),
                        ([(good, LABEL, 0.9)], [(box, VALUE, 0.9)]), ([(good, f"{LABEL} {VALUE}", None), odd], [])):
        says(lambda shade: first if shade < 80 else then if shade < 160 else [])
        for consent in (False, True):
            refusal, result = sheet_of(path, allow_uninspected_visual=consent)
            secrets = {when: digest for when, digest, verdict in result["tiles"] if verdict == "secret"}
            assert refusal == "secret_refused" and "sheet" not in result and secrets and all(plain[when] == digest for when, digest in secrets.items())
            assert SECRET not in json.dumps(result)

    says(lambda shade: [odd, (good, "Budget", 0.9)] if shade < 80 else [])  # no secret, but nobody can say what else is there
    refusal, result = sheet_of(path)
    assert refusal == "visual_uninspected_pixels" and "sheet" not in result and len(result["tile_texts"]) == 2
    refusal, result = sheet_of(path, allow_uninspected_visual=True)
    assert refusal is None and result["sheet"]["pixels"] == "uninspected" and [verdict for *_, verdict in result["tiles"]] == [None, "clean", "clean"]
    assert "Agenda" not in json.dumps(result) and "Budget" not in json.dumps(result)


@pytest.mark.parametrize("box", BROKEN)
def test_a_credential_beside_a_malformed_box_is_noted_of_a_picture_that_is_indexed(monkeypatch, box):
    good = at(20, 20, 90, 40)

    def indexed(*pictures):
        """What is kept of pictures of a source, in each of which these lines are found."""
        waiting = [*pictures]
        monkeypatch.setattr(media_worker.Recognizer, "_load", lambda self: lambda pixels: (waiting.pop(0), None))
        ocr, made = media_worker.Recognizer(float("inf")), [media_worker._observation("image_ocr", f"image:{n}") for n in range(len(pictures))]
        assert ocr.ready()
        for n, observation in enumerate(made):
            ocr.add(observation, Image.new("RGB", (50, 40), (n, n, n)))
        ocr.run()
        media_worker._finish_text(made)
        assert SECRET not in json.dumps(made)
        return [(o["metadata"]["ocr_status"], o["metadata"]["pixels_inspected"], bool(o["metadata"].get("secret_hits")), o["text_excerpt"].strip()) for o in made]
    assert indexed([(box, "Agenda", 0.9), (good, f"{LABEL} {VALUE}", 0.9)]) == [("failed", False, True, "")]
    assert indexed([(box, "Agenda", 0.9)], [(good, "Budget", 0.9)]) == [("failed", False, False, ""), ("ok", True, False, "Budget")]
    label, value = indexed([(good, LABEL, 0.9)], [(box, VALUE, 0.9)])  # it runs from one into the other
    assert value == ("failed", False, True, "") and label[0] == "ok"
    first, between, last = indexed([(good, LABEL, 0.9)], [(box, "Agenda", 0.9)], [(good, VALUE, 0.9)])  # and is found as if that between were not there
    assert last[2] and not between[3] and VALUE not in last[3]


@pytest.mark.parametrize("shape", ["tuple", "object"])
@pytest.mark.parametrize("box, score", [([], 0.95), (at(20, 20, 90, 40)[:3], 0.95), ([[float("nan")] * 2] * 4, 0.95),
                                        (at(20, 20, 90, 40), float("nan")), (at(20, 20, 90, 40), float("inf"))])
def test_a_line_without_a_place_or_a_score_is_never_vouched_for_however_sure_it_is(tmp_path, monkeypatch, box, score, shape):
    path = movie(tmp_path / "clip.mp4", shades(40, 120, 200, size=(720, 1280)), rate=1)

    def says(text):
        answer = ([(box, text, score)], None) if shape == "tuple" else types.SimpleNamespace(boxes=[box], txts=(text,), scores=(score,))
        monkeypatch.setattr(media_worker.Recognizer, "_load", lambda self: lambda pixels: answer)
        with pytest.raises(ValueError):
            media_worker.ocr_records(answer)

    def indexed():
        ocr, observation = media_worker.Recognizer(float("inf")), media_worker._observation("image_ocr", "image")
        assert ocr.ready()
        ocr.add(observation, Image.new("RGB", (50, 40), "white"))
        ocr.run()
        media_worker._finish_text([observation])
        about = observation["metadata"]
        return about["ocr_status"], about["pixels_inspected"], about["full_page_inspected"], bool(about.get("secret_hits")), observation["text_excerpt"]

    says("Agenda")
    assert indexed() == ("failed", False, False, False, "")
    refusal, result = sheet_of(path)
    assert refusal == "visual_uninspected_pixels" and "sheet" not in result and result["tile_texts"] == {}
    refusal, result = sheet_of(path, allow_uninspected_visual=True)
    assert refusal is None and result["sheet"]["pixels"] == "uninspected" and result["tile_texts"] == {} and "Agenda" not in json.dumps(result)

    says(f"{LABEL} {VALUE}")
    assert indexed() == ("failed", False, False, True, "")
    for consent in (False, True):
        refusal, result = sheet_of(path, allow_uninspected_visual=consent)
        assert refusal == "secret_refused" and "sheet" not in result and result["tile_texts"] == {} and SECRET not in json.dumps(result)
        assert {verdict for *_, verdict in result["tiles"]} == {"secret"}


def test_every_text_of_an_answer_that_is_not_understood_is_made_out():
    class Lost:
        def __getitem__(self, _):
            raise RuntimeError("lost")

    row, new = ([[0, 0]] * 4, "a", 0.9), types.SimpleNamespace
    assert media_worker.ocr_texts(([row, None, Lost(), (None, "b", None), ("box", "c"), ["d", 0.5], 7], None)) == ["a", "b", "c", "d"]
    assert media_worker.ocr_texts(new(boxes=[row[0]], txts=("a", "b"), scores=(1, 1))) == ["a", "b"]
    for nothing in (None, "text", (), ([],), (None, None), (7, None), new(boxes=None)):
        assert media_worker.ocr_texts(nothing) == []


@pytest.mark.parametrize("end", ["\r", "\x0b", "\x00"])
def test_a_text_that_can_only_be_shown_with_escapes_never_stands_for_its_tile(tmp_path, monkeypatch, end):
    path = movie(tmp_path / "clip.mp4", shades(40, 120, 200, size=(720, 1280)), rate=1)
    lines = lambda shade, value: [(at(20, 20, 90, 40), "Agenda" if shade < 80 else LABEL + end if shade < 160 else value, 0.9)] if shade < 160 or value else []
    unsure(monkeypatch, lambda shade: lines(shade, ""))
    refusal, first = sheet_of(path)
    assert refusal is None and sorted(first["tile_texts"].values()) == ["", "Agenda"] and first["tiles"][1][1] not in first["tile_texts"]
    fresh = {}
    for known in ({}, first["tile_texts"]):  # with what is remembered of the others as without it
        remembered = {digest: text for digest, text in known.items() if text}
        given = unsure(monkeypatch, lambda shade: lines(shade, VALUE))
        for consent in (False, True):
            given.clear()
            refusal, result = sheet_of(path, known_tiles=remembered, allow_uninspected_visual=consent)
            assert len(given) == 3 - len(remembered) and SECRET not in json.dumps(result)
            assert (refusal, result["tiles"], "sheet" in result) == fresh.setdefault(consent, (refusal, result["tiles"], "sheet" in result))
            if end != "\x00":  # which no search takes for the end of a line
                assert refusal == "secret_refused" and "sheet" not in result


@pytest.mark.parametrize("late", ["a credential", "nothing", "something unsure"])
def test_a_sheet_of_which_the_last_reading_ends_too_late_is_not_vouched_for_but_its_secrets_count(tmp_path, monkeypatch, late):
    path, box = movie(tmp_path / "clip.mp4", shades(40, 120, 200, size=(720, 1280)), rate=1), at(20, 20, 90, 40)
    last = {"a credential": (box, f"{LABEL} {VALUE}", 0.9), "nothing": (box, "Agenda", 0.9), "something unsure": (box, "A9enba", FAINT)}[late]
    skew, real = [0.0], time.monotonic
    monkeypatch.setattr(media_worker, "time", types.SimpleNamespace(monotonic=lambda: real() + skew[0]))

    def says(shade):
        if shade > 160:
            skew[0] += media_worker.SHEET_S + 1
            return [last]
        return [(box, "Budget", 0.9)]
    for consent in (False, True):
        skew[0] = 0.0
        unsure(monkeypatch, says)
        refusal, result = sheet_of(path, allow_uninspected_visual=consent)
        assert skew[0] > media_worker.SHEET_S
        verdicts = [verdict for *_, verdict in result["tiles"]]
        if late == "a credential":
            assert refusal == "secret_refused" and verdicts[-1] == "secret" and "sheet" not in result and SECRET not in json.dumps(result)
        elif not consent:
            assert refusal == "visual_uninspected_pixels" and verdicts == [None] * 3 and "sheet" not in result
        else:
            assert refusal is None and result["sheet"]["pixels"] == "uninspected" and verdicts == [None] * 3
        assert "Budget" in result["tile_texts"].values()  # so that another try need not read it again
    if late == "nothing":
        given = unsure(monkeypatch, lambda shade: pytest.fail("all of it was read before"))
        refusal, again = sheet_of(path, known_tiles=result["tile_texts"])
        assert refusal is None and again["sheet"]["pixels"] == "inspected" and not given


def test_an_indexed_keyframe_is_made_again_to_the_last_byte_or_not_at_all(tmp_path, monkeypatch):
    path = movie(tmp_path / "clip.mp4", [TEXTURE[:90, :160].repeat(8, axis=0).repeat(8, axis=1)] * 3, rate=1)
    reads(monkeypatch, lambda shade: "Agenda")
    [seen_] = read(monkeypatch, path)["observations"]
    digest = seen_["render_png_sha256"]
    assert seen_["locator"] == "video:t=0.000"
    told = read(monkeypatch, path, keyframe=[0, digest])["keyframe"]
    png_ = base64.b64decode(told["png_b64"])
    assert hashlib.sha256(png_).hexdigest() == digest == told["png_sha256"] and Image.open(io.BytesIO(png_)).size == (1024, 576) == (told["width"], told["height"])
    [again] = run(videos=[task(path, keyframe=[0, digest])])
    assert again["status"] == "ok" and again["keyframe"] == told and not again["observations"]
    [other] = run(videos=[task(path, keyframe=[0, "0" * 64])])
    assert other["status"] == "visual_keyframe_mismatch" and "keyframe" not in other
    with media_worker.open_video(task(path)) as video:
        video.work = media_worker.Work(float("inf"))
        later = [hashlib.sha256(media_worker._png(media_worker._small(frame))).hexdigest() for _, frame in media_worker._shown_in(video, 1000, 1001)]
    for wrong in ([1, digest], [1000, *later], [1000, digest], [9000, digest]):  # no picture begins then, it is no keyframe, or there is none
        with pytest.raises(media_worker.Refused, match="visual_keyframe_mismatch"):
            read(monkeypatch, path, keyframe=wrong)
    monkeypatch.setattr(media_worker, "MAX_PNG_BYTES", len(png_) - 1)
    with pytest.raises(media_worker.Refused, match="visual_payload_too_large"):
        read(monkeypatch, path, keyframe=[0, digest])
    for request in ({"keyframe": [0, digest], "sheet": [0, 1000]}, {"keyframe": [-1, digest]}, {"keyframe": [0, "x"]}, {"keyframe": [0.0, digest]}, {"keyframe": 0}):
        assert not media_worker.answer(json.dumps({"custody": CUSTODY, "videos": [task(path, **request)]}).encode())["ok"], request


def test_a_picture_has_one_time_wherever_it_is_told(tmp_path, monkeypatch):
    """The 601st picture, a keyframe, is shown at 26086.96 ms: before 26087, however it is looked at."""
    path = movie(tmp_path / "clip.mp4", [TEXTURE[:48, :64]] * 610, rate=23)
    reads(monkeypatch, lambda shade: "Agenda")
    looked = read(monkeypatch, path)
    assert "video:t=26.086" in [o["locator"] for o in looked["observations"]]
    shown = lambda a, b: list(read(monkeypatch, path, sheet=[a, b])["sheet"]["frame_ms"])
    assert shown(26_086, 26_087) == [26_086] and shown(26_080, 26_087) == [26_086]
    with pytest.raises((media_worker.Refused, visual_open.VisualOpenError), match="visual_no_frames"):
        shown(26_087, 26_100)
    assert set(shown(0, 1000)) <= {n * 1000 // 23 for n in range(23)}
    assert media_obs.secret_touches(26_086, (26_086, 26_087)) and media_obs.secret_touches(26_087, (26_080, 26_087))  # as it was once rounded


def test_only_so_much_is_decoded_for_somebody_who_waits(tmp_path, monkeypatch):
    path = movie(tmp_path / "long.mp4", [TEXTURE[:96, :128]] * 600, rate=20)  # thirty seconds with one keyframe
    reads(monkeypatch, lambda shade: "")
    sheet = lambda a, b: read(monkeypatch, path, sheet=[a, b])
    refine = lambda *parts, **more: [(r["start_ms"], r["end_ms"], r["frames"]) for r in read(monkeypatch, path, refine=[*map(list, parts)], **more)["refined"]]
    assert sheet(25_000, 26_000)["sheet"] and refine((25_000, 26_000)) == [(25_000, 26_000, 20)]
    for name, most in (("MAX_PREROLL_MS", 10_000), ("MAX_DECODED_FRAMES", 300)):
        with monkeypatch.context() as patch:
            patch.setattr(media_worker, name, most)
            assert sheet(5000, 6000)["sheet"]
            with pytest.raises(media_worker.Refused) as caught:
                sheet(25_000, 26_000)
            assert caught.value.reason == "visual_decode_limit"
            assert refine((25_000, 26_000)) == [] and refine((1000, 2000), (25_000, 26_000)) == [(1000, 2000, 20)]  # what was over by then is told

    passes, frames = [], media_worker.Video.frames
    monkeypatch.setattr(media_worker.Video, "frames", lambda self, sound, at: passes.append(at) or frames(self, sound, at))
    for parts, begins in ((((12_000, 13_000), (1000, 2000), (5000, 6000)), [1000]), (((0, 10_000), (10_000, 20_000), (20_000, 30_000)), [0]),
                          (((1000, 2000), (20_000, 21_000)), [1000, 20_000])):
        passes.clear()
        assert sorted(r[:2] for r in refine(*parts)) == sorted(parts) and passes == begins, parts

    with pytest.raises(media_worker.Refused, match="visual_decode_limit"):  # it adds up over all that is read for one request
        work = media_worker.Work(float("inf"))
        for _ in range(4):
            work.take(preroll_ms=100_000)
    begun = time.monotonic()
    assert refine((25_000, 26_000), refine_until_ms=int(time.time() * 1000) - 1) == [] and time.monotonic() - begun < 5
    clock = iter(range(0, 10_000))
    monkeypatch.setattr(media_worker.time, "time", lambda: 1000.0)
    monkeypatch.setattr(media_worker.time, "monotonic", lambda: next(clock) / 100)
    assert refine((0, 1000), (20_000, 21_000), refine_until_ms=1_001_000) in ([], [(0, 1000, 20)])  # the second of time ends within it


def test_a_closer_look_at_a_region_sees_nothing_of_what_moves_outside(tmp_path, monkeypatch):
    pictures = [TEXTURE[:, :256].copy() for _ in range(100)]
    for i in range(20, 80):
        pictures[i][:96, 192:] = np.roll(pictures[i][:96, 192:], 4 * (i % 2), axis=1)  # the upper right corner shakes
    path = movie(tmp_path / "clip.mp4", pictures, rate=20)
    grid, left = temporal.GRID, [0, 12, 0, 8]
    assert grid == (12, 16)
    look = lambda region=None, part=(1000, 4000): read(monkeypatch, path, refine=[[*part]], **({"region": region} if region else {}))["refined"][0]
    for region in (None, [0, 12, 8, 16], [0, 6, 8, 16]):
        found = look(region)
        assert found["displacement_px"] >= 0.25 and found["reversals_per_s"] >= 2 and temporal.dense_signal(found).startswith("rapid back-and-forth"), region
        assert temporal.is_enough(found)
    for region in (left, [6, 12, 0, 16]):
        found = look(region)
        assert found["displacement_px"] == found["reversals_per_s"] == 0 and temporal.dense_signal(found) is None and temporal.is_enough(found), region
    beyond = look(part=(8000, 9000))  # the video ends at five seconds
    assert beyond["frames"] == 0 and not temporal.is_enough(beyond)
    edge = look(part=(4800, 9000))  # four pictures say nothing of four seconds
    assert edge["frames"] >= 2 and not temporal.is_enough(edge)


def test_what_a_file_that_changed_gave_is_not_answered(tmp_path, monkeypatch):
    path = movie(tmp_path / "clip.mp4", burst(), rate=20)
    reads(monkeypatch, lambda shade: "Agenda")
    real = media_worker.open_source

    @contextlib.contextmanager
    def replaced(request):
        with real(request) as handle:
            yield handle
        raise media_worker.Refused("stale_source")
    monkeypatch.setattr(media_worker, "open_source", replaced)
    for request, name in (({"refine": [[0, 1000]]}, "refined"), ({"sheet": [0, 1000]}, "sheet")):
        [result] = media_worker.answer(json.dumps({"custody": CUSTODY, "videos": [task(path, **request)]}).encode())["results"]
        assert result["status"] == "stale_source" and not {name, "tiles", "tile_texts"} & result.keys(), result


def test_the_sound_of_a_video_is_measured_without_a_model_and_transcribed_in_the_same_windows_as_a_recording(tmp_path, monkeypatch):
    talk = np.tile(np.concatenate([RISE, quiet(0.4), FALL, quiet(0.4)]), 30)  # a minute, with two pauses in every two seconds
    path = movie(tmp_path / "talk.mp4", [TEXTURE[:, :256]] * 60, rate=1, sound=talk)
    monkeypatch.setenv(_moonshine.SWITCH_ENV, "off")
    measured, heard = run(videos=[task(path, task_start_ms=0), task(path, start_sample=0, samples=60 * RATE)])
    rows = rows_of(measured)
    assert (rows["flags"][:-1] & temporal.FLAG_ACOUSTIC_VALID).all() and abs(measured["stt_samples"] - 60 * RATE) <= 2048
    assert 0.3 < np.median(acoustic(rows, "pause_density")) < 0.5 and np.allclose(acoustic(rows, "onset_rate")[5:-1], 1, atol=0.1)
    assert np.allclose(acoustic(rows, "cadence")[6:-1], 1, atol=0.05) and acoustic(rows, "pitch_median")[:-1].min() > 250
    assert "speech_rate" not in temporal.ACOUSTIC_FEATURES and np.isfinite(rows["acoustic_features"][:-1]).all()  # no word was recognized
    assert (heard["stt_status"], heard["next_sample"], heard["observations"]) == ("disabled", 0, [])

    said, given = {0: "the new password:", 1: f"{SECRET} and nothing else", 2: "the last words"}, []

    class Speaker:
        def transcribe(self, sound, deadline):
            given.append(sound)
            return said[len(given) - 1]

    monkeypatch.setattr(_moonshine, "find_model", lambda: ("ready", Path(".")))
    monkeypatch.setattr(_moonshine, "load", lambda folder: Speaker())
    transcribed = {"observations": []}
    media_worker.read_video(task(path, start_sample=0, samples=60 * RATE), transcribed, media_worker.Recognizer(float("inf")))
    found, sound = transcribed["observations"], media_worker.parse_wav(wav(np.pad(talk, (0, 60 * RATE - talk.size))))
    ends = [0]
    while ends[-1] < 60 * RATE:
        ends.append(media_worker.speech_window(sound, ends[-1])[0])
    assert len(ends) == 4 and transcribed["complete"] and transcribed["gaps"] == []
    for o, x, (a, b) in zip(found, given, zip(ends, ends[1:]), strict=True):
        about = o["metadata"]
        assert o["modality"] == "video_transcript" and o["locator"] == f"video:t={about['start_ms']}..{about['end_ms']}"
        assert o["extractor_spec"] == media_worker.video_stt_spec(1, measured["origin_us"]) and about["stt_status"] == "ok" and about["audio_stream"] == 1
        assert about["trust_tier"] == "derived_untrusted" and about["transcript_verified"] is False
        assert abs(about["start_ms"] - a // 16) <= 32 and abs(about["end_ms"] - b // 16) <= 32
        n = min(x.size, b - a)
        assert np.corrcoef(x[:n], sound.mono_slice(a, a + n))[0, 1] > 0.95  # the same sound, at the same place
    assert SECRET not in str(transcribed) and found[1]["metadata"]["secret_hits"]  # one window says half of it, the next the rest


def test_a_transcript_is_bound_to_the_stream_and_to_where_its_times_begin():
    spec = media_worker.video_stt_spec
    assert len({spec(1, 0), spec(2, 0), spec(1, -64_000), spec(1, 0, "moonshine.v1:other"), media_worker.stt_spec()}) == 5
    assert spec(1, 0) == spec(1, 0, media_worker.stt_spec()) and len(spec(1, 0)) <= 200


@pytest.mark.parametrize("name,begin,origin", [("vfr.mkv", 0.0, -64_000), ("vfr.mp4", 3.0, 2_936_000)])
def test_uneven_pictures_and_any_origin_give_the_same_rows_however_time_cuts_them(tmp_path, monkeypatch, name, begin, origin):
    """The first file begins before zero, for the codec of its sound needs a run-up of 64 ms; the other one long after it."""
    times = np.cumsum([0, *np.random.default_rng(3).choice([17, 40, 90, 140, 310], 60)])
    times = times[times < 8000].tolist()
    pictures = [np.roll(TEXTURE[:, :256], 3 * i, 1) for i in range(len(times))]
    path = movie(tmp_path / name, pictures, sound=np.tile(ONCE, 5)[:8 * RATE], begin=begin, times=times)
    whole = read(monkeypatch, path, task_start_ms=0)
    rows, late = rows_of(whole), round(begin * 1000) - origin // 1000
    assert abs(whole["origin_us"] - origin) <= 1000 and whole["complete"] and whole["gaps"] == []
    [first] = read(monkeypatch, path)["observations"]
    assert abs(first["metadata"]["time_s"] * 1000 - late) <= 1  # the one timeline of every answer
    assert rows["sample_counts"][:, 0].tolist() == [len({(t + late) // 500 for t in times if (t + late) // 1000 == i}) for i in range(len(rows))]

    folder, parts, at, clock = tmp_path / temporal.FOLDER, [], 0, types.SimpleNamespace(now=0.0)
    monkeypatch.setattr(media_worker, "time", types.SimpleNamespace(monotonic=lambda: clock.now))
    frames = media_worker.Video.frames

    def slow(self, sound, from_ms):  # time for the pictures runs out in the middle of a second, 2.5 s after where it began
        for seconds, frame in frames(self, sound, from_ms):
            if not sound and seconds * 1000 >= at + 2500:
                clock.now = 0.85
            yield seconds, frame

    monkeypatch.setattr(media_worker.Video, "frames", slow)
    while not parts or not parts[-1]["complete"]:
        clock.now = 0.0
        parts.append(read(monkeypatch, path, deadline=1.0, task_start_ms=at, shard_dir=str(folder), context=[p["shard"] for p in parts]))
        assert parts[-1]["complete_until_ms"] > at and parts[-1]["origin_us"] == whole["origin_us"]
        at = parts[-1]["complete_until_ms"]
    assert [p["complete_until_ms"] for p in parts[:-1]] == [2000, 4000, 6000][:len(parts) - 1] and len(parts) >= 3
    source = task(path)
    identity = [source[k] for k in ("source_id", "occurrence_id", "raw_sha256")]
    joined = np.concatenate([temporal.load_reference(folder, identity, temporal.temporal_spec(), p["shard"]) for p in parts])
    assert joined.tobytes() == rows.tobytes()


def test_sound_decoded_only_to_get_to_a_place_is_not_kept(tmp_path, monkeypatch):
    path = movie(tmp_path / "long.mp4", [TEXTURE[:96, :128]] * 3, rate=1, sound=np.tile(ONCE, 75)[:120 * RATE])

    class Watched(media_worker.deque):
        most = 0

        def append(self, block):
            super().append(block)
            self.most = max(self.most, sum(x.size for _, x in self))

    def heard(places):
        with open(path, "rb") as stream:
            video = media_worker.Video(stream, path.name)
            pcm, begun = media_worker.VideoPcm(video), []
            pcm.kept, frames = Watched(), video.frames
            video.frames = lambda sound, from_ms: (begun.append(f[0]) or f for f in frames(sound, from_ms))
            out = [pcm.read(a * RATE, b * RATE) for a, b in places]
            video.close()
        return out, pcm.kept.most / RATE, float(begun[0])

    [(sound, covered)], kept, begun = heard([(110, 112)])
    assert covered.all() and begun > 100
    monkeypatch.setattr(media_worker, "SEEK_BACK_MS", ())  # as if there were no place from which decoding could begin
    [(again, covered)], kept, begun = heard([(110, 112)])
    assert covered.all() and begun == 0 and np.abs(again - sound).max() < 1e-3
    assert kept < 5  # seconds, of which two were asked for, and not the 110 before them
    many, kept, _ = heard([(a, a + 10) for a in range(0, 120, 10)])
    assert kept < media_worker.PCM_KEEP_S + 10 + 3 and np.abs(many[11][0][:2 * RATE] - sound).max() < 1e-3


@pytest.mark.parametrize("how", ["one packet", "no numbers", "all of a window"])
def test_what_is_said_next_to_sound_that_could_not_be_read_is_withheld(tmp_path, monkeypatch, how):
    """One window ends in `the new password:`. If the next one is unread it may begin with it, however quiet it seems."""
    talk = np.tile(np.concatenate([RISE, quiet(0.4), FALL, quiet(0.4)]), 50)  # 100 s, so four windows or five
    path = movie(tmp_path / "talk.mp4", [TEXTURE[:96, :128]] * 100, rate=1, sound=talk)
    whole, av = media_worker.Video.frames, pytest.importorskip("av")
    span = 35, 35.06

    def torn(self, sound, from_ms):
        for seconds, frame in whole(self, sound, from_ms):
            if sound and span[0] <= seconds < span[1]:
                if how != "no numbers":
                    continue
                broken = frame.to_ndarray().copy()
                broken[0, 10:12] = np.nan, np.inf
                broken = av.AudioFrame.from_ndarray(broken, format="fltp", layout="mono")
                broken.sample_rate, broken.time_base, broken.pts = frame.sample_rate, frame.time_base, frame.pts
                frame = broken
            yield seconds, frame

    say = lambda sound, deadline: "the new password:"
    sound = read(monkeypatch, path, say, start_sample=0, samples=100 * RATE)
    assert len(sound["observations"]) == 3 and sound["gaps"] == []
    second = sound["observations"][1]["metadata"]
    if how == "all of a window":
        span = media_worker.STT_WINDOW_S, 55  # from where the first one must have ended
    monkeypatch.setattr(media_worker.Video, "frames", torn)
    result = read(monkeypatch, path, say, start_sample=0, samples=100 * RATE)
    assert "audio_gap" not in media_worker.SCANNED and "no_speech" not in str(result["gaps"])
    reasons = [reason for _, _, reason in result["gaps"]]
    assert result["observations"] == [] and reasons[:2] == ["context_unscanned", "audio_gap"] and result["gaps"][1][0] == second["start_ms"]
    if how != "all of a window":
        assert reasons[2:] == ["context_unscanned"] and result["gaps"][1][1] == second["end_ms"]
    row = rows_of(read(monkeypatch, path, task_start_ms=30_000))[5]
    assert row["flags"] & temporal.FLAG_GAP


def test_a_video_may_not_take_more_memory_than_it_is_given(tmp_path, monkeypatch):
    path = movie(tmp_path / "clip.mp4", [np.tile(TEXTURE, (4, 4, 1))] * 6, rate=2, sound=np.tile(ONCE, 2)[:3 * RATE])
    monkeypatch.setattr(media_worker.Recognizer, "ready", lambda self: True)
    kept = []
    monkeypatch.setattr(media_worker.Recognizer, "add", lambda self, observation, image: kept.append((image.mode, image.size)))
    ways = {"keyframes": {}, "rows": {"task_start_ms": 0}, "speech": {"start_sample": 0, "samples": 3 * RATE}}
    for way in ways.values():
        read(monkeypatch, path, lambda sound, deadline: "words", **way)
    assert kept == [("RGB", (1024, 410))]  # of 1920 by 768

    for way, request in ways.items():
        for told in (lambda n: n * 70 * 2**20, lambda n: None):  # it grows by 70 MiB each time it is looked at; it cannot be told
            seen = iter(range(1, 10**6))
            with monkeypatch.context() as patch:
                patch.setattr(ram_guard, "process_rss_bytes", lambda pid=None: told(next(seen)))
                patch.setattr(media_worker, "time", types.SimpleNamespace(monotonic=lambda n=iter(range(10**6)): next(n)))
                with pytest.raises(media_worker.Refused) as caught:
                    read(patch, path, lambda sound, deadline: "words", **request)
                assert caught.value.reason == "memory_budget_exceeded", way
        with monkeypatch.context() as patch:  # nor is one begun whose decoder would not fit
            patch.setattr(media_worker, "MAX_DECODER_BYTES", 1920 * 768 * 10)
            with pytest.raises(media_worker.Refused, match="decoder_memory_limit"):
                read(patch, path, lambda sound, deadline: "words", **request)


def test_the_limits_of_memory_are_decimal_and_wide_numbers_and_models_count(tmp_path, monkeypatch):
    av = pytest.importorskip("av")
    assert media_worker.MAX_CLIP_BYTES == daemon_module.VIDEO_ROOM == 200_000_000
    video = media_worker.Video.__new__(media_worker.Video)
    for name, fits in (("yuv420p", True), ("nv12", True), ("yuv420p10le", False), ("p010le", False), ("yuv420p12le", False), ("yuv420p16le", False)):
        video.admitted = None
        with contextlib.nullcontext() if fits else pytest.raises(media_worker.Refused, match="decoder_memory_limit"):
            video.admit(3840, 2160, av.VideoFormat(name))
    video.admit(1920, 1080, av.VideoFormat("yuv420p10le"))

    path = movie(tmp_path / "clip.mp4", [TEXTURE[:96, :128]] * 3, rate=1, sound=np.tile(ONCE, 2)[:3 * RATE])
    held = types.SimpleNamespace(now=0)
    monkeypatch.setattr(ram_guard, "process_rss_bytes", lambda pid=None: held.now)

    def grow(size, answer):
        held.now += size
        return answer

    def reading(load, run, **request):
        held.now = 0
        engine = lambda pixels: grow(run, ([([[0, 0]] * 4, "words", 1.0)], None))
        monkeypatch.setattr(media_worker.Recognizer, "_load", staticmethod(lambda: grow(load, engine)))
        monkeypatch.setattr(_moonshine, "find_model", lambda: ("ready", Path(".")))
        monkeypatch.setattr(_moonshine, "load", lambda folder: grow(load, types.SimpleNamespace(transcribe=lambda *a: grow(run, "words"))))
        result = {"observations": []}
        media_worker.read_video(task(path, **request), result, media_worker.Recognizer(float("inf")))
        return result["observations"]

    for request in ({}, {"start_sample": 0, "samples": 3 * RATE}):
        [found] = reading(150_000_000, 50_000_000, **request)
        assert found["text_excerpt"] == "words"
        for load, run in ((200_000_001, 0), (150_000_000, 50_000_001)):  # the model alone; what it needs to read
            with pytest.raises(media_worker.Refused, match="memory_budget_exceeded"):
                reading(load, run, **request)


def test_a_video_over_its_memory_budget_leaves_nothing_for_ocr(tmp_path, monkeypatch):
    path = movie(tmp_path / "clip.mp4", [TEXTURE[:96, :128]] * 3, rate=1)
    held, added, calls = types.SimpleNamespace(now=0), [], []
    add = media_worker.Recognizer.add

    def growing(self, observation, image):
        add(self, observation, image)
        added.append(len(self.waiting))
        held.now = 200_000_001

    monkeypatch.setattr(ram_guard, "process_rss_bytes", lambda pid=None: held.now)
    monkeypatch.setattr(media_worker.Recognizer, "_load", staticmethod(lambda: lambda pixels: calls.append(pixels.shape)))
    monkeypatch.setattr(media_worker.Recognizer, "add", growing)
    reply = media_worker.answer(json.dumps({"custody": CUSTODY, "videos": [task(path)]}).encode())
    [result] = reply["results"]
    assert (result["status"], result["observations"]) == ("memory_budget_exceeded", [])
    assert added == [1] and len(calls) == 0


@pytest.mark.parametrize("how", ["its packets are damaged", "nothing comes of it"])
@pytest.mark.parametrize("lost", [(0, 4), (2, 4)])
def test_sound_of_unknown_length_that_cannot_be_decoded_is_never_silence(tmp_path, monkeypatch, how, lost):
    """A Matroska file does not say how long its sound is. That none could be decoded does not mean that it had ended."""
    path = movie(tmp_path / "talk.mkv", [TEXTURE[:96, :128]] * 6, rate=1, sound=np.tile(ONCE, 2)[:4 * RATE])
    whole = media_worker.Video.frames

    def torn(self, sound, from_ms):
        return ((s, f) for s, f in whole(self, sound, from_ms) if not (sound and lost[0] - 0.1 <= s < lost[1]))

    def pcm_of(read_it):
        with open(path, "rb") as stream:
            video = media_worker.Video(stream, path.name)
            pcm = media_worker.VideoPcm(video, samples=6 * RATE)
            assert pcm.ends is None
            try:
                return read_it(pcm)
            finally:
                video.close()

    assert not pcm_of(lambda pcm: pcm.torn(0, 4 * RATE)) and not pcm_of(lambda pcm: pcm.torn(4 * RATE + 1024, 6 * RATE))  # it really ended
    if how == "nothing comes of it":
        monkeypatch.setattr(media_worker.Video, "frames", torn)
    else:
        import av
        data = bytearray(path.read_bytes())
        with av.open(str(path)) as container:
            packets = [(float(p.pts * p.time_base), bytes(p)) for p in container.demux(audio=0) if p.pts is not None]
        for at, packet in packets:
            if lost[0] - 0.1 <= at < lost[1] and len(packet) > 8:
                assert data.count(packet) == 1
                where = data.find(packet)
                data[where:where + len(packet)] = b"\xff" * len(packet)
        path.write_bytes(data)
    assert pcm_of(lambda pcm: pcm.torn(lost[0] * RATE, lost[1] * RATE)) and pcm_of(lambda pcm: pcm.torn(RATE * 5 // 2, RATE * 7 // 2))
    spoken = read(monkeypatch, path, lambda sound, deadline: "words", start_sample=0, samples=4 * RATE)
    assert spoken["complete"] and spoken["observations"] == [] and [g[2] for g in spoken["gaps"]] == ["audio_gap"]
    assert spoken["context_sample"] is None


def test_sound_that_cannot_be_decoded_is_a_gap_and_not_silence(tmp_path, monkeypatch):
    path = movie(tmp_path / "talk.mp4", [TEXTURE[:, :256]] * 20, rate=1, sound=np.tile(ONCE, 10))
    whole = media_worker.Video.frames

    def torn(self, sound, from_ms):
        return ((s, f) for s, f in whole(self, sound, from_ms) if not (4 <= s < 9 if sound else s == 7))

    monkeypatch.setattr(media_worker.Video, "frames", torn)
    monkeypatch.setattr(_moonshine, "find_model", lambda: ("ready", Path(".")))
    monkeypatch.setattr(_moonshine, "load", lambda folder: types.SimpleNamespace(transcribe=lambda sound, deadline: "words"))
    result, spoken = {"observations": []}, {"observations": []}
    media_worker.read_video(task(path, task_start_ms=0), result, media_worker.Recognizer(float("inf")))
    rows = rows_of(result)
    assert (rows["flags"] & temporal.FLAG_GAP != 0).tolist() == [4 <= i < 10 for i in range(20)]  # the last packet that is lost ends at 9.024 s
    assert not (rows["flags"][4:9] & temporal.FLAG_ACOUSTIC_VALID).any() and not rows["flags"][7] & temporal.FLAG_APPEARANCE_VALID
    assert result["gaps"] == [[4000, 10_000, "no_audio"], [7000, 8000, "no_video"]] and result["complete"]
    media_worker.read_video(task(path, start_sample=0, samples=result["stt_samples"]), spoken, media_worker.Recognizer(float("inf")))
    [[a, b, reason]] = spoken["gaps"]
    assert (a, reason, spoken["observations"], spoken["complete"]) == (0, "audio_gap", [], True) and b >= 19_900


HELD = [TEXTURE[:96, :128], TEXTURE[:96, 128:256]]


@pytest.mark.parametrize("hold", [2000, 4000, 8000])
def test_a_picture_that_is_still_shown_is_no_gap_however_time_cuts_it(tmp_path, monkeypatch, hold):
    """One is held in the middle and one at the end, which is not at a whole second."""
    times = [0, 300, 600, 600 + hold, 900 + hold]
    path, end = movie(tmp_path / "held.mp4", [HELD[i % 2] for i in range(5)], times=times, last_ms=hold + 550), 1450 + 2 * hold
    whole = read(monkeypatch, path, task_start_ms=0)
    rows = rows_of(whole)
    assert (whole["complete"], whole["duration_ms"], whole["complete_until_ms"], whole["gaps"]) == (True, end, end, [])
    still = np.array([not any(at <= t < at + 1000 for t in times) for at in rows["start_ms"]])
    assert still.sum() >= 2 * (hold // 1000) - 1 and rows["duration_ms"][-1] == end % 1000 and still[-1]
    assert not rows["flags"][still].any() and not rows["sample_counts"][still].any() and np.isnan(rows["visual_features"][still]).all()
    for size in (1000, 3000):
        parts = [read(monkeypatch, path, task_start_ms=0, slice_ms=size)]
        while not parts[-1]["complete"]:
            assert parts[-1]["complete_until_ms"] == size * len(parts)  # also where nothing more can be decoded
            parts.append(read(monkeypatch, path, task_start_ms=size * len(parts), slice_ms=size))
        assert np.concatenate([rows_of(p) for p in parts]).tobytes() == rows.tobytes()
        assert sum((p["gaps"] for p in parts), []) == [] and parts[-1]["duration_ms"] == end


@pytest.mark.parametrize("told,gaps", [({1000: None}, [[2000, 5000, "no_video"]]), ({1000: 0}, [[2000, 5000, "no_video"]]),
                                       ({1000: -4000}, [[2000, 5000, "no_video"]]), ({1000: 2500}, [[3000, 5000, "no_video"]]),
                                       ({500: 10**9, 1000: None}, [[2000, 5000, "no_video"]]), ({1000: 4000}, [])])
def test_only_what_a_picture_says_itself_and_only_until_the_next_one_counts_as_shown(tmp_path, monkeypatch, told, gaps):
    path = movie(tmp_path / "held.mp4", [HELD[i % 2] for i in range(4)], times=[0, 500, 1000, 5000], last_ms=1000, sound=np.tile(ONCE, 3)[:6 * RATE])
    whole, torn = media_worker.Video.frames, False

    def frames(self, sound, from_ms):
        for seconds, frame in whole(self, sound, from_ms):
            if not sound and (at := round(seconds * 1000)) in told:
                self.lasting = told[at] and round(told[at] / 1000 / self.picture.time_base)
            if not (sound and torn and 2.2 <= seconds < 2.8):
                yield seconds, frame

    monkeypatch.setattr(media_worker.Video, "frames", frames)
    result = read(monkeypatch, path, task_start_ms=0)
    assert result["complete"] and result["gaps"] == gaps
    assert [bool(f & temporal.FLAG_GAP) for f in rows_of(result)["flags"]][:6] == [any(a <= at < b for a, b, _ in gaps) for at in range(0, 6000, 1000)]
    torn = True  # sound that is lost is lost, whatever is shown
    result = read(monkeypatch, path, task_start_ms=0)
    assert result["gaps"] == sorted([*gaps, [2000, 3000, "no_audio"]]) and rows_of(result)["flags"][2] & temporal.FLAG_GAP


@pytest.mark.parametrize("packets,gaps", [
    ([(0, 1000, 0), (5000, 1000, 2)], [[1000, 5000, "no_video"]]), ([(0, 5000, 0), (5000, 1000, 2)], []),
    ([(0, 1000, 0), (0, 5000, None), (5000, 1000, 2)], [[1000, 5000, "no_video"]]),  # damaged, and claims the time of one that waits
    ([(0, 5000, 0), (0, 5000, None), (5000, 1000, 2)], [[1000, 5000, "no_video"]]),
    ([(0, 5000, None), (0, 1000, 0), (5000, 1000, 2)], [[1000, 5000, "no_video"]]),
    ([(0, 5000, None), (5000, 1000, 2)], [[1000, 5000, "no_video"]]),
    ([(0, 1000, 0), (0, 5000, 0), (5000, 1000, 2)], [[1000, 5000, "no_video"]]),  # not damaged, but nobody knows whose picture it is
    ([(0, 1000, 0), (0, 5000, 0), (0, 5000, 0), (5000, 1000, 2)], [[1000, 5000, "no_video"]]),
    ([(0, 5000, 0), *((at, 1, 0) for at in range(6000, 6400)), (5000, 1000, 2)], [[1000, 5000, "no_video"]])])  # too many wait
def test_how_long_a_picture_is_shown_is_told_only_by_the_one_packet_it_came_from(tmp_path, monkeypatch, packets, gaps):
    """Packets are `(ms, how long, how many of the two pictures come out)`, and None if it cannot be decoded."""
    av = pytest.importorskip("av")
    path = movie(tmp_path / "held.mp4", HELD, times=[0, 5000], last_ms=1000)

    def frames(video):
        base = video.picture.time_base
        ticks = lambda ms: round(Fraction(ms, 1000) / base)
        for at, lasts, comes in packets:
            def decode():
                if comes is None:
                    raise av.error.InvalidDataError(1, "damaged")
                out = [av.VideoFrame.from_ndarray(look, format="rgb24") for look in HELD[:comes]]
                for frame, ms in zip(out, (0, 5000)):
                    frame.pts, frame.time_base = ticks(ms), base
                    if hasattr(frame, "duration"):  # what the decoder would know, if this version tells it
                        frame.duration = 0 if gaps else ticks(5000 - 4 * ms // 5)
                return out
            yield types.SimpleNamespace(pts=ticks(at), duration=ticks(lasts), time_base=base, decode=decode)

    whole = media_worker.Video.frames

    def fed(self, sound, from_ms):
        real = self.container
        self.container = types.SimpleNamespace(streams=real.streams, demux=lambda stream: frames(self), close=real.close)
        self.rewind = lambda: None
        return whole(self, sound, from_ms)

    monkeypatch.setattr(media_worker.Video, "frames", fed)
    assert read(monkeypatch, path, task_start_ms=0)["gaps"] == gaps


def test_a_sheet_keeps_its_first_middle_and_last_picture_unless_something_flashes_there(tmp_path, monkeypatch):
    reads(monkeypatch, lambda shade: "")
    look = TEXTURE[:96, :256]

    def sheet(name, pictures):
        """When each tile is, and which of them are white. The pictures are 50 ms apart, and a ninth of them is in each ninth."""
        shown = read(monkeypatch, movie(tmp_path / name, pictures), sheet=[0, 50 * len(pictures)])["sheet"]
        image = np.asarray(Image.open(io.BytesIO(base64.b64decode(shown["png_b64"]))).convert("L"))
        (down, across), n = shown["layout"], len(shown["frame_ms"])
        high, wide = image.shape[0] // down, image.shape[1] // across
        fh = high - visual_open.FOOTER_H
        middles = [image[i // across * high + fh // 2, i % across * wide + wide // 2 - 8:][:16].mean() for i in range(n)]
        return list(shown["frame_ms"]), [at for at, light in zip(shown["frame_ms"], middles) if light > 240]

    assert sheet("still.mp4", [look] * 90) == ([0], [])
    times, _ = sheet("moving.mp4", [np.roll(look, 2 * i, 1) for i in range(90)])
    assert [times[i] for i in (0, 4, 8)] == [0, 2000, 4450] and times == sorted(times)
    for first, size in ((0, 1), (0, 3), (1, 1), (5, 3), (9, 1), (9, 3), (39, 1), (39, 3), (40, 1), (45, 3), (49, 1), (79, 1), (80, 1), (85, 3), (89, 1)):
        times, white = sheet(f"{first}-{size}.mp4", [np.full_like(look, 255) if first <= i < first + size else look for i in range(90)])
        assert 50 * first in white and set(white) <= {50 * i for i in range(first, first + size)}, (first, size, times)
        assert 1 <= len(times) <= 9 and times == sorted(times)

    dark, white = np.full_like(look, 20), np.full_like(look, 255)
    for count, first, size in ((45, 1, 3), (45, 2, 3), (90, 3, 6)):  # a flash that takes up most of the first ninth
        times, shows = sheet(f"most-{count}-{first}.mp4", [white if first <= i < first + size else dark for i in range(count)])
        assert times[0] == 50 * first and shows == [50 * first], (count, first, size, times, shows)
    for then in (20, 90, 128, 200):  # a flash after which it is as before, or another scene begins
        for size in (1, 2):
            pictures = [dark] * 4 + [white] * size + [np.full_like(look, then)] * (86 - size)
            times, _ = sheet(f"dark-{then}-{size}.mp4", pictures)
            assert times[0] == 200, (then, size, times)
    for later in (2, 4, 9, 15, 42, 60, 88):  # it begins with a flash, and there is another in the same ninth or in a later one
        for size in (1, 2):
            pictures = [white] * size + [dark] * (90 - size)
            pictures[max(later, size + 1)] = white
            times, _ = sheet(f"twice-{later}-{size}.mp4", pictures)
            assert times[0] == 0, (later, size, times)
    for then in (20, 40):  # it begins with a flash, and what follows ends with a scene much like it, or does not
        for size in (1, 3):
            times, _ = sheet(f"cut-{then}-{size}.mp4", [white] * size + [dark] * (36 - size) + [np.full_like(look, then)] * 54)
            assert times[0] == 0, (then, size, times)


def test_a_video_is_read_only_from_the_exact_local_file_and_in_whole_seconds(tmp_path):
    path = movie(tmp_path / "clip.mp4", burst(2, (0.5, 0.8)))
    (tmp_path / "clip.avi").write_bytes(path.read_bytes())
    good = task(path, task_start_ms=0)
    with open(tmp_path / "huge.mp4", "wb") as f:
        f.truncate(512 * 1024 * 1024 + 1)
    bad = [{**good, "raw_sha256": "0" * 64}, {**good, "path": r"\\server\share\clip.mp4" if sys.platform == "win32" else "//server/share/clip.mp4"},
           task(tmp_path / "clip.avi", task_start_ms=0), {**good, "path": str(tmp_path / "huge.mp4")}]
    assert [r["status"] for r in run(videos=bad)] == ["stale_source", "network_path", "unsupported_video", "input_too_large"]
    folder = str(tmp_path / temporal.FOLDER)
    given = {"corpus_root": str(tmp_path), "index_dir": str(tmp_path / ".atlas")}
    media_worker.parse_request(media_obs.canonical_json({"custody": CUSTODY, "videos": [
        {**good, **given, "shard_dir": str(tmp_path / ".atlas" / temporal.FOLDER)}]}))
    for more in ({**given, "corpus_root": "."}, {**given, "corpus_root": str(tmp_path / "other")}, {**given, "shard_dir": folder}, {"task_start_ms": 1500}, {"slice_ms": 500}, {"shard_dir": str(tmp_path)}, {"shard_dir": temporal.FOLDER},
                 {"start_sample": 0}, {"context": [{"path": "x"}], "shard_dir": folder}):
        with pytest.raises(ValueError):
            media_worker.parse_request(media_obs.canonical_json({"custody": CUSTODY, "videos": [{**good, **more}]}))


def test_what_is_read_comes_from_exactly_the_file_that_was_listed(tmp_path, monkeypatch):
    root = tmp_path / "films"
    (root / "real").mkdir(parents=True), (root / ".atlas").mkdir()
    path = movie(root / "real" / "clip.mp4", burst(2, (0.5, 0.8)))
    lead(root / "linked", root / "real")
    listed = lambda sid: {**task(path), "source_id": sid, "path": str(root / sid), "corpus_root": str(root), "index_dir": str(root / ".atlas")}

    def reason(request, meanwhile=lambda source: None):
        with pytest.raises(media_worker.Refused) as caught:
            with media_worker.open_source(request) as source:
                meanwhile(source)
        return caught.value.reason

    good, data = listed("real/clip.mp4"), path.read_bytes()
    with media_worker.open_source(good) as source:
        assert source.read() == data
    assert reason(listed("linked/clip.mp4")) == "stale_source"  # the very same bytes, but not by that name
    assert reason({**good, "corpus_root": str(root / ".atlas")}) == reason({**good, "index_dir": str(root / "real")}) == "stale_source"

    def written(source):
        path.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
        raise ValueError("it cannot be decoded")  # which is not the fault of what was listed

    assert reason(good, written) == "stale_source"
    path.write_bytes(data)

    def grown(source):  # its size was looked at when it was opened
        with open(path, "ab") as f:
            f.write(bytes(100))
        source.seek(0)
        while source.read(10):
            pass

    assert reason(good, grown) == "stale_source"
    path.write_bytes(data)
    monkeypatch.setattr(media_worker, "MAX_VIDEO_BYTES", len(data) + 10)  # also if it is then larger than any may be
    assert reason(good, grown) == "stale_source"
    assert reason(task(path) | {k: good[k] for k in ("source_id", "corpus_root", "index_dir")}) == "input_too_large"


MIB = 1024 * 1024


def padded(path, size):
    """The same MP4 file with nothing but a box of padding after it, so that it has `size` bytes."""
    with open(path, "r+b") as f:
        f.write(struct.pack(">I4s", size - f.seek(0, os.SEEK_END), b"free"))
        f.truncate(size)
    return path


def about(path, **extra):
    """As `task`, for a file that is too large to be held whole here."""
    with open(path, "rb") as f:
        return {"source_id": path.name, "occurrence_id": 11, "path": str(path),
                "raw_sha256": visual_open.stream_digest(f, path.stat().st_size, path), **extra}


def answered(**tasks):
    """The answer about one file, made in this process."""
    [result] = media_worker.answer(json.dumps({"custody": CUSTODY, **tasks}).encode())["results"]
    return result


class Watched:
    """An open file, and `(where, how much was asked for, how much was given)` of everything that is read of it."""

    def __init__(self, stream):
        self.stream, self.reads, self.seeks = stream, [], []
        self.fileno, self.tell = stream.fileno, stream.tell

    def read(self, size=-1):
        at, data = self.stream.tell(), self.stream.read(size)
        self.reads.append((at, size, len(data)))
        return data

    def seek(self, offset, whence=0):
        self.seeks.append((offset, whence))
        return self.stream.seek(offset, whence)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.stream.close()

    def passes(self, size):
        """How often all `size` bytes were read from the first to the last without a break."""
        count, reached = 0, None
        for at, _, given in self.reads:
            reached = at + given if at in (0, reached) else None
            count, reached = (count + 1, None) if reached == size else (count, reached)
        return count


@pytest.fixture
def watched(monkeypatch):
    """Every video that is opened, each as a `Watched`."""
    opened, real = [], media_worker.chunk._open_handle_bound

    def bound(path):
        stream, status, actual = real(path)
        opened.append(Watched(stream))
        return opened[-1], status, actual
    monkeypatch.setattr(media_worker.chunk, "_open_handle_bound", bound)
    return opened


def test_only_a_video_may_have_up_to_512_mib_and_is_never_held_whole(tmp_path, monkeypatch, watched):
    assert (visual_open.MAX_INPUT_BYTES, visual_open.MAX_VIDEO_BYTES, daemon_module.MAX_MEDIA_BYTES) == (64 * MIB, 512 * MIB, 64 * MIB)
    reads(monkeypatch, lambda shade: "Agenda")
    whole = media_worker.read_source
    monkeypatch.setattr(media_worker, "read_source", lambda task: pytest.fail("a video was held whole"))
    for size in (64 * MIB + 1, 512 * MIB):
        path = padded(movie(tmp_path / "clip.mp4", shades(20, 80, 140), rate=1), size)
        result = answered(videos=[about(path, sheet=[0, 3000])])
        assert result["status"] == "ok" and result["sheet"]["frame_ms"] == (0, 1000, 2000), (size, result)
        assert watched[-1].passes(size) == 2  # before it is decoded and after
        assert all(at + asked <= size and 0 < asked <= MIB for at, asked, _ in watched[-1].reads)
    with open(path, "ab") as f:
        f.write(b"\0")
    count = len(watched)
    with monkeypatch.context() as patch:
        patch.setattr(media_worker, "Video", lambda *a: pytest.fail("it was begun"))
        assert answered(videos=[{**about(path), "sheet": [0, 3000]}])["status"] == "input_too_large"
    assert len(watched) == count + 1 and not watched[-1].reads  # not a byte of it
    path.unlink()  # pytest would keep it

    monkeypatch.setattr(media_worker, "read_source", whole)
    for kind, name, more in (("images", "a.png", {}), ("pdf_pages", "a.pdf", {"pages": [0]}), ("audio_wavs", "a.wav", {})):
        with open(tmp_path / name, "wb") as f:
            f.truncate(64 * MIB + 1)
        assert answered(**{kind: [about(tmp_path / name, **more)]})["status"] == "input_too_large", kind


def test_a_video_is_read_in_small_parts_and_only_as_far_as_it_was_admitted(tmp_path, watched):
    path, size = tmp_path / "clip.mp4", 3 * MIB + 17
    path.write_bytes(data := np.random.default_rng(1).bytes(size))
    with media_worker.open_source(about(path)) as source:
        assert len(watched[0].reads) == 4 and watched[0].passes(size) == 1 and source.tell() == 0
        watched[0].reads.clear(), watched[0].seeks.clear()
        assert source.read(10) == data[:10] and source.read(0) == b"" and source.tell() == 10
        for much in (-1, None, -7, 10**12):
            assert source.seek(5) == 5 and source.read(much) == data[5:5 + MIB]
        assert source.seek(-20, os.SEEK_END) == size - 20 and source.read(10**6) == data[-20:]
        assert source.read() == source.read(1) == b"" and source.tell() == size  # that is the end
        assert source.seek(-4, os.SEEK_CUR) == size - 4 and source.read(3) == data[-4:-1]
        assert source.seek(10**12) == size and source.read(5) == b""
        assert source.seek(MIB) == MIB and source.read(4) == data[MIB:MIB + 4]
        assert all(0 < asked <= MIB and at + asked <= size for at, asked, _ in watched[0].reads)
        assert all(whence == 0 and 0 <= at <= size for at, whence in watched[0].seeks)
        watched[0].reads.clear()
    assert watched[0].passes(size) == 1  # and all of it again at the end


MUTATIONS = {
    "it grows": lambda path, data: path.write_bytes(data + b"\0" * 100),
    "it grows beyond what any may have": lambda path, data: path.write_bytes(data + b"\0" * 5000),
    "it is cut short": lambda path, data: path.write_bytes(data[:-100]),
    "it is emptied": lambda path, data: path.write_bytes(b""),
    "its last byte differs": lambda path, data: path.write_bytes(data[:-1] + bytes([data[-1] ^ 1])),
    "its first byte differs": lambda path, data: path.write_bytes(bytes([data[0] ^ 1]) + data[1:]),
}
FAILURES = {
    None: None, "it cannot be decoded": lambda: ValueError("no such codec"), "it takes too much work": lambda: media_worker.Refused("visual_decode_limit"),
    "it takes too much memory": lambda: media_worker.Refused("memory_budget_exceeded"), "its pictures are too large": lambda: media_worker.Refused("decoder_memory_limit")}


@pytest.mark.parametrize("change", MUTATIONS)
def test_nothing_is_told_of_a_video_that_changes_while_it_is_read_whatever_else_goes_wrong(tmp_path, monkeypatch, change):
    path = movie(tmp_path / "clip.mp4", shades(20, 80, 140), rate=1)
    data, admit = path.read_bytes(), media_worker.Video.admit
    reads(monkeypatch, lambda shade: f"password: {SECRET}")  # what was found in it is not told either, for it may be of another
    monkeypatch.setattr(media_worker, "MAX_VIDEO_BYTES", len(data) + 1000)
    good, looks = task(path), []

    def changed(self, width, height, form):
        looks.append(1)
        if len(looks) == 2:  # the first is at what the file says of itself, the second at its first picture
            MUTATIONS[change](path, data)
            if failure:
                raise failure()
        admit(self, width, height, form)

    monkeypatch.setattr(media_worker.Video, "admit", changed)
    for failure in FAILURES.values():
        for request in ({}, {"sheet": [0, 3000]}, {"refine": [[0, 3000]]}, {"task_start_ms": 0}, {"keyframe": [0, "0" * 64]}):
            path.write_bytes(data)
            looks.clear()
            result = answered(videos=[{**good, **request}])
            assert result == {**{k: good[k] for k in ("source_id", "occurrence_id", "raw_sha256")}, "task": "videos", "status": "stale_source",
                              "error": "Refused", "observations": []}, (request, result)
            assert len(looks) >= 2
    MUTATIONS[change](path, data)  # before it is opened
    looks.clear()
    assert answered(videos=[{**good, "sheet": [0, 3000]}])["status"] == ("input_too_large" if "beyond" in change else "stale_source") and not looks


@pytest.mark.parametrize("status", ["ok", "visual_decode_limit"])
def test_nothing_is_told_of_a_video_whose_place_another_takes_while_it_is_digested(tmp_path, monkeypatch, status):
    path = movie(tmp_path / "clip.mp4", shades(20, 80, 140), rate=1)
    data, good = path.read_bytes(), task(path, sheet=[0, 3000])
    reads(monkeypatch, lambda shade: "Agenda")
    verify, admit, render = media_worker.chunk._verify_scanned_handle, media_worker.Video.admit, media_worker.render_video_contact_sheet
    begun, armed, done = [], [], []

    class Replaced(Watched):  # before the last part of it is read
        def read(self, size=-1):
            if armed and not done:
                done.append(path.rename(tmp_path / "aside.bin"))
                path.write_bytes(bytes(len(data)))
            return super().read(size)

    def bound(path):
        stream = Replaced(daemon_module._open_without_blocking(path))  # on Windows, any other way of opening it would keep its place
        return stream, os.fstat(stream.fileno()), path

    def verified(*args):
        verify(*args)
        if when == "first" or when == "final" and begun:
            armed.append(1)

    def rendered(*args, **more):
        sheet = render(*args, **more)
        if status != "ok":
            raise media_worker.Refused(status)  # what was found in the tiles is known by now
        return sheet

    monkeypatch.setattr(media_worker.chunk, "_open_handle_bound", bound)
    monkeypatch.setattr(media_worker.chunk, "_verify_scanned_handle", verified)
    monkeypatch.setattr(media_worker.Video, "admit", lambda *args: begun.append(1) or admit(*args))
    monkeypatch.setattr(media_worker, "render_video_contact_sheet", rendered)
    for when in ("never", "first", "final"):
        path.write_bytes(data)
        begun.clear(), armed.clear(), done.clear()
        result = answered(videos=[good])
        assert bool(done) == (when != "never") and bool(begun) == (when != "first")
        if when == "never":
            assert result["status"] == status and [verdict for *_, verdict in result["tiles"]] == ["clean"] * 3
        else:
            assert result == {**{k: good[k] for k in ("source_id", "occurrence_id", "raw_sha256")}, "task": "videos", "status": "stale_source",
                              "error": "Refused", "observations": []}, (when, result)
            (tmp_path / "aside.bin").unlink()


def test_every_limit_of_a_video_is_refused_by_a_reason_of_its_own(tmp_path, monkeypatch):
    path = movie(tmp_path / "clip.mp4", shades(20, 80, 140), rate=1)
    reads(monkeypatch, lambda shade: "Agenda")
    asked = {"videos": [task(path, sheet=[0, 3000])]}
    assert answered(**asked)["status"] == "ok"
    size = path.stat().st_size
    for name, value, status in (("MAX_VIDEO_BYTES", size - 1, "input_too_large"), ("MAX_CLIP_BYTES", -10**12, "memory_budget_exceeded"),
                                ("MAX_DECODER_BYTES", 1, "decoder_memory_limit"), ("MAX_INPUT_PIXELS", 100, "visual_input_too_large"),
                                ("MAX_DECODED_FRAMES", 1, "visual_decode_limit"), ("TILE_SIZES", ((8, 8),), "visual_input_malformed")):
        with monkeypatch.context() as patch:
            patch.setattr(media_worker, name, value)
            result = answered(**asked)
            assert result["status"] == status and not {"sheet", "keyframe", "refined"} & result.keys(), (name, result)


class Jumps:
    """The container of a video, in which a jump by the index of the sound lands at the very beginning, as in a Matroska file that has an
    index of its pictures alone, and one by the index of the container `off` seconds from where it was to, or fails."""

    def __init__(self, video, off):
        self.real, self.sound, self.off, self.made = video.container, video.sound, off, []
        self.streams, self.demux, self.close = self.real.streams, self.real.demux, self.real.close

    def seek(self, offset, stream=None):
        import av
        self.made.append("container" if stream is None else "sound")
        if stream is not None:
            return self.real.seek(0, stream=self.sound)
        if self.off is None:
            self.real.seek(int(20 / self.sound.time_base), stream=self.sound)  # it has moved all the same
            raise av.FFmpegError(1, "no such place")
        self.real.seek(int((Fraction(offset, av.time_base) + self.off) / self.sound.time_base), stream=self.sound)


@pytest.mark.parametrize("off, made, near", [(-5, ["sound", "container"], True), (5, ["sound", "container", "sound"], False),
                                             (None, ["sound", "container", "sound"], False)])
def test_a_jump_by_the_sound_that_lands_at_the_beginning_is_tried_again_by_the_container(tmp_path, off, made, near):
    path = movie(tmp_path / "talk.mkv", shades(*[90] * 90), rate=1, sound=np.random.default_rng(3).uniform(-0.5, 0.5, 90 * RATE))
    with media_worker.open_video(task(path)) as video:
        whole = [(at, frame.to_ndarray()) for at, frame in video.frames(True, 0)]
    with media_worker.open_video(task(path)) as video:
        jumps = video.container = Jumps(video, off)
        got = [(at, frame.to_ndarray()) for at, frame in video.frames(True, 70_000)]
    assert jumps.made == made and (64 < got[0][0] <= 65.1 if near else got[0][0] < 1)  # else all of it, from the one place that is before
    after = lambda frames: [(at, x) for at, x in frames if at >= 70]
    assert len(after(got)) > 300 and [at for at, _ in after(got)] == [at for at, _ in after(whole)]
    assert all(np.array_equal(x, y) for (_, x), (_, y) in zip(after(got), after(whole)))
    with media_worker.open_video(task(path)) as video:  # one that lands where it was to is not made twice
        jumps = video.container = Jumps(video, 0)
        jumps.seek = lambda offset, stream=None: jumps.made.append(stream) or jumps.real.seek(offset, stream=stream)
        first, _ = next(video.frames(True, 70_000))
        assert 69 < first <= 70 and len(jumps.made) == 1 and jumps.made[0] is not None


def test_without_optional_packages_everything_else_still_works(tmp_path, no_extras):
    picture("hello").save(tmp_path / "a.png")
    (tmp_path / "a.wav").write_bytes(wav(ONCE))
    (tmp_path / "a.mp4").write_bytes(b"any")
    image, sound, video = run(images=[task(tmp_path / "a.png")], audio_wavs=[task(tmp_path / "a.wav")],
                              videos=[task(tmp_path / "a.mp4")])
    assert seen(image, "image_ocr")[0]["metadata"]["ocr_status"] == "unavailable"
    assert seen(sound, "audio_activity")[0]["acoustic_occurrences"] and video["status"] == "unavailable"


def test_stale_and_missing_files_and_bad_requests_are_reported(tmp_path, no_extras):
    path = tmp_path / "a.wav"
    path.write_bytes(wav(ONCE))
    old = task(path)
    path.write_bytes(wav(TWICE))
    stale, gone = run(audio_wavs=[old, {**old, "path": str(tmp_path / "gone.wav")}])
    assert (stale["status"], gone["status"]) == ("stale_source", "unreadable")
    for bad in ({"custody": {"media_rev": 1}}, {"custody": CUSTODY, "images": [{**old, "path": "a.png"}]},
                {"custody": CUSTODY, "pdf_pages": [{**old, "pages": list(range(33))}]}):
        result = WorkerSupervisor().run_job("atlas.media_worker", bad)
        assert result.status == "worker_error" and result.payload["status"] == "invalid_request"


def test_four_worker_cycles_leave_the_parent_no_larger(tmp_path, no_extras):
    psutil = pytest.importorskip("psutil")
    (tmp_path / "a.pdf").write_bytes(base_pdf())
    (tmp_path / "a.wav").write_bytes(wav(ONCE))
    tasks = {"pdf_pages": [task(tmp_path / "a.pdf", pages=[0, 1, 2])], "audio_wavs": [task(tmp_path / "a.wav")]}
    supervisor, process = WorkerSupervisor(), psutil.Process()

    def cycle():
        assert supervisor.run_job("atlas.media_worker", {"custody": CUSTODY, **tasks}).ok
        gc.collect()
        return process.memory_info().rss

    before = cycle()  # one cycle first: it loads what the parent needs only once
    after = [cycle() for _ in range(4)][-1]
    assert after - before <= 2 * 1024 * 1024


def test_contiguous_plateaus_preserve_recurrence_and_local_edits_and_deduplicate_ocr_calls(tmp_path, monkeypatch):
    a, b = np.full((192, 256, 3), 40, np.uint8), np.full((192, 256, 3), 210, np.uint8)
    given = reads(monkeypatch, lambda shade: "Slide A" if shade < 120 else "Slide B")
    recurring = movie(tmp_path / "abab.mp4", [a] * 20 + [b] * 20 + [a] * 20 + [b] * 30, rate=20)
    found = read(monkeypatch, recurring, sheet=[0, 4500])
    assert found["sheet"]["frame_ms"] == (0, 1000, 2000, 3000) and all(type(t) is int for t in found["sheet"]["frame_ms"])
    assert found["sheet"]["layout"] == (2, 2) and found["sheet"]["pixels"] == "inspected"
    assert len(given) == 2  # A and B are each recognized once because footer timestamps sit outside the served frame crops
    assert found["tiles"][0][1] == found["tiles"][2][1] and found["tiles"][1][1] == found["tiles"][3][1]

    # A subtle 16x16 localized edit (global mean < 0.75 on 64x48, max 4x4 cell > 6.0) breaks the static plateau.
    base = np.full((192, 256, 3), 40, np.uint8)
    edited_slide = base.copy()
    edited_slide[160:176, 200:216] = 220
    given.clear()
    local = movie(tmp_path / "local.mp4", [base] * 40 + [edited_slide] * 50, rate=20)
    local_res = read(monkeypatch, local, sheet=[0, 4500])
    assert local_res["sheet"]["frame_ms"] == (0, 2000) and local_res["sheet"]["layout"] == (1, 2)

    # Periodic stroboscopic motion (89-frame period-3 and 2-frame-hold A,A,B,B,...) never collapses at restored middle/final anchors.
    c = np.full((192, 256, 3), 125, np.uint8)
    period3 = [([a, b, c][i % 3]) for i in range(89)]
    hold2_a = [(a if (i // 2) % 2 == 0 else b) for i in range(90)]
    hold2_b = [(a if ((i + 1) // 2) % 2 == 0 else b) for i in range(90)]
    for idx, seq in enumerate((period3, hold2_a, hold2_b)):
        end_ms = 50 * len(seq)
        clip = movie(tmp_path / f"periodic_{idx}.mp4", seq, rate=20)
        periodic = read(monkeypatch, clip, sheet=[0, end_ms])["sheet"]
        assert len(periodic["frame_ms"]) == 9 and periodic["layout"] == (3, 3), (idx, periodic["frame_ms"])
        rendered = Image.open(io.BytesIO(base64.b64decode(periodic["png_b64"]))).convert("RGB")
        # Single-timestamp badges fit well left of x=70 on a 320px tile; range badges ("mm:ss.mmm-mm:ss.mmm") reach past x=80.
        for n in range(9):
            left, top = n % 3 * 320, n // 3 * 180
            footer_right = np.asarray(rendered.crop((left + 72, top + 180 - visual_open.FOOTER_H, left + 160, top + 180)))
            assert int(footer_right.max()) == 0, (idx, n)

    # Sheet Recognizer sets rec_batch_num = 1 and updates slowest downward after its first measured tile.
    if media_obs.ocr_backend() is not None:
        monkeypatch.undo()
        sheet_rec = media_worker.Recognizer(float("inf"), sheet=True)
        plain_rec = media_worker.Recognizer(float("inf"), sheet=False)
        assert sheet_rec.ready() and plain_rec.ready()
        sub = getattr(sheet_rec.engine, "text_recognizer", None) or getattr(sheet_rec.engine, "text_rec", None)
        if hasattr(sub, "rec_batch_num"):
            plain_sub = getattr(plain_rec.engine, "text_recognizer", None) or getattr(plain_rec.engine, "text_rec", None)
            assert sub.rec_batch_num == 1 and plain_sub.rec_batch_num >= 1
    fast = media_worker.Recognizer(time.monotonic() + 7.0, sheet=True)
    fast.slowest = media_worker.TILE_S
    fast.engine = lambda pixels: ([], None)
    obs = [media_worker._observation("video_tile", f"video:t={i}") for i in range(3)]
    for i, item in enumerate(obs):
        fast.add(item, Image.new("RGB", (32, 24), (10 * i, 20, 30)))
    fast.run()
    assert fast.measured is True and fast.slowest < 1.0 and all(o["metadata"]["ocr_status"] == "ok" for o in obs)


@needs_ocr
def test_dense_ruled_light_and_dark_tables_mask_unread_rows_without_clipping_neighbors(tmp_path):
    def table_frame(dark, shift):
        bg = (22, 24, 29) if dark else (250, 250, 252)
        fg = (232, 236, 242) if dark else (20, 24, 30)
        rule = (95, 100, 112) if dark else (150, 155, 165)
        micro = (130, 136, 148) if dark else fg
        im = Image.new("RGB", (1280, 720), bg)
        draw = ImageDraw.Draw(im)
        font = ImageFont.load_default(42)
        draw.rectangle((1100, 40 + 40 * shift, 1220, 110 + 40 * shift), fill=rule)
        for y, text in ((90, "QUARTERLY REPORT"), (205, "NET MARGIN 3105"), (300, "OPERATING 4820")):
            draw.text((80, y), text, fill=fg, font=font)
            draw.line((60, y + 54, 1050, y + 54), fill=rule, width=4)
        arr = np.asarray(im).copy()
        rng = np.random.default_rng(7)
        for x in range(85, 480, 9):
            h = int(rng.integers(10, 18))
            arr[162:162 + h, x:x + 3] = micro
            arr[166:170, x:x + 7] = micro
        return arr

    for dark in (False, True):
        path = movie(tmp_path / f"table_{dark}.mp4", [table_frame(dark, i) for i in range(5)], rate=1)
        result = {"observations": []}
        media_worker.read_video(task(path, sheet=[0, 5000]), result, media_worker.Recognizer(float("inf")))
        assert result["sheet"]["pixels"] == "inspected" and result["sheet"]["layout"] == (2, 3)
        joined = "\n".join(result["tile_texts"].values())
        assert "3105" in joined and "4820" in joined


@needs_ocr
@pytest.mark.parametrize("kind", ["10pt_footnote", "bottom_left_edge", "faint_secret", "dark_mode_10pt", "split_across_tiles"])
def test_a_credential_in_a_slide_footnote_corner_or_split_across_tiles_refuses_the_sheet(tmp_path, kind):
    val = SECRET + "9"
    if kind == "10pt_footnote":
        im = Image.new("RGB", (1920, 1080), "white")
        ImageDraw.Draw(im).text((80, 80), "SYSTEM ARCHITECTURE OVERVIEW", fill="black", font=ImageFont.load_default(48))
        ImageDraw.Draw(im).text((80, 1030), f"password: {val}", fill="black", font=ImageFont.load_default(14))
        pictures = [np.asarray(im)] * 4
    elif kind == "bottom_left_edge":
        im = Image.new("RGB", (1920, 1080), "white")
        ImageDraw.Draw(im).text((12, 1042), f"password: {val}", fill="black", font=ImageFont.load_default(24))
        pictures = [np.asarray(im)] * 4
    elif kind == "faint_secret":
        im = Image.new("RGB", (1920, 1080), (245, 245, 245))
        ImageDraw.Draw(im).text((80, 400), f"password: {val}", fill=(190, 190, 190), font=ImageFont.load_default(26))
        pictures = [np.asarray(im)] * 4
    elif kind == "dark_mode_10pt":
        im = Image.new("RGB", (1920, 1080), (20, 22, 28))
        ImageDraw.Draw(im).text((80, 80), "DEPLOY CONSOLE", fill=(235, 238, 245), font=ImageFont.load_default(44))
        ImageDraw.Draw(im).text((80, 980), f"api_key: {val}", fill=(235, 238, 245), font=ImageFont.load_default(15))
        pictures = [np.asarray(im)] * 4
    else:
        first, second = Image.new("RGB", (1280, 720), "white"), Image.new("RGB", (1280, 720), (235, 240, 250))
        ImageDraw.Draw(first).text((80, 300), "password:", fill="black", font=ImageFont.load_default(40))
        ImageDraw.Draw(second).text((80, 300), val, fill="black", font=ImageFont.load_default(40))
        pictures = [np.asarray(first)] * 2 + [np.asarray(second)] * 2

    path = movie(tmp_path / f"{kind}.mp4", pictures, rate=1)
    for consent in (False, True):
        result = {"observations": []}
        with pytest.raises((media_worker.Refused, visual_open.VisualOpenError)) as caught:
            media_worker.read_video(task(path, sheet=[0, 4000], allow_uninspected_visual=consent), result, media_worker.Recognizer(float("inf")))
        assert caught.value.reason == "secret_refused" and "sheet" not in result and SECRET not in json.dumps(result)
