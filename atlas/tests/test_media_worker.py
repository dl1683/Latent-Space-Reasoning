"""The media worker as its supervisor runs it: real files in, one bounded answer out, in a process that is then gone."""
import gc
import hashlib
import io
import struct
import sys
import types
import wave
import zlib

import fitz
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from atlas import media_obs, media_worker, visual_open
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


def test_benign_shapes_are_let_through_only_when_they_stand_alone():
    for text in (f"Circular {CITATION}, dated", "page 5000x3000pt wide", CITATION):
        assert media_worker.redact_together([text]) == [(text, 0)]
    for text in (f"password={CITATION}", f"secret: {CITATION}", f"token={CITATION}", f"Bearer {CITATION}", "key=5000x3000pt",
                 f"x{CITATION}", "4111 1111 1111 1111"):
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
        runtime, made = types.SimpleNamespace(SessionOptions=Options), []

        class RapidOCR:
            def __init__(self, params=None):
                self.text_score = (params or {}).get("Global.text_score", 0.5)
                made.append((self, runtime.SessionOptions()))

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
