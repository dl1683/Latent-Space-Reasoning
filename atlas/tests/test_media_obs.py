"""The media census and the observations bound to it, over real media bytes and a real index generation."""
import copy
import hashlib
import io
import json
import wave

import fitz
import pytest
from PIL import Image

from atlas import media_obs as mo, traces, visual_open as vo
from atlas.embed import HashingEncoder
from atlas.engine import Atlas
from atlas.media_obs import MediaCensus, MediaObservationStore
from atlas.traces import Generation, TraceError

GEN = Generation("ab" * 8, 1, 1, "c" * 64)
DONE = {"pixels_inspected": True, "full_page_inspected": True, "secret_hits": 0}  # all of a page was read
later = lambda n, gen=GEN: gen._replace(data_version=gen.data_version + n)


def png(color="teal"):
    out = io.BytesIO()
    Image.new("RGB", (40, 30), color).save(out, "PNG")
    return out.getvalue()


def wav(value=0):
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setparams((1, 2, 8000, 0, "NONE", ""))
        w.writeframes(bytes([value, 0]) * 800)
    return out.getvalue()


def scanned_pdf(shift=0.0, color="teal", note="", target=0, title=""):
    doc = fitz.open()
    for _ in range(3):
        page = doc.new_page()
        page.insert_image(fitz.Rect(50, 50, 200, 200), stream=png(color))
    doc[0].draw_line((10 + shift, 10), (90, 90))
    if note:
        doc[0].add_text_annot((30, 30), note)
    doc[0].insert_link({"kind": fitz.LINK_GOTO, "from": fitz.Rect(1, 1, 9, 9), "page": target, "to": fitz.Point(0, 0)})
    doc.set_metadata({"title": title})
    return doc.tobytes(no_new_id=True)


def seen(files):
    return {sid: (hashlib.sha256(raw).hexdigest(), len(raw)) for sid, raw in files.items()}


@pytest.fixture
def world():
    files = {"img/chart.PNG": png(), "talk.wav": wav(), "scan.pdf": scanned_pdf()}
    census = MediaCensus(GEN)
    census.update(GEN, seen(files))
    return files, census, MediaObservationStore(GEN)


def observe(store, census, sid="scan.pdf", page=0, text="Quarterly revenue chart", modality="pdf_page_ocr", **kw):
    return store.add(census, census.sources[sid], modality=modality, locator=f"pdf:page={page}", extractor_spec="t.v1",
                     text_excerpt=text, **kw)


def refused(reason, fn, *args, **kw):
    with pytest.raises(TraceError) as caught:
        fn(*args, **kw)
    assert caught.value.reason == reason


def test_media_only_corpus_edit_withdrawal_return_and_restart(world, tmp_path):
    files, census, _ = world
    first = dict(census.sources)
    assert {s.modality for s in first.values()} == {"image", "audio", "pdf"} and census.media_rev == 1
    assert all(census.resolve(s.pointer) == s for s in first.values())
    assert census.update(GEN, seen(files)) == {"added": [], "modified": [], "removed": []} and census.media_rev == 1

    files["talk.wav"] = wav(1)  # the index generation does not move for media-only changes
    assert census.update(GEN, seen(files))["modified"] == ["talk.wav"] and census.media_rev == 2
    refused("stale_media_pointer", census.resolve, first["talk.wav"].pointer)

    chart = files.pop("img/chart.PNG")
    assert census.update(GEN, seen(files), unread=["img/chart.PNG"])["removed"] == []  # locked is not deleted
    assert census.update(GEN, seen(files))["removed"] == ["img/chart.PNG"]
    refused("stale_media_pointer", census.resolve, first["img/chart.PNG"].pointer)
    files["img/chart.PNG"] = chart  # the same bytes come back
    census.update(later(1), seen(files))
    again = census.sources["img/chart.PNG"]
    assert again.raw_sha256 == first["img/chart.PNG"].raw_sha256 and again.occurrence_id != first["img/chart.PNG"].occurrence_id
    refused("stale_media_pointer", census.resolve, first["img/chart.PNG"].pointer)
    assert census.media_rev == 4 and census.resolve(first["scan.pdf"].pointer) == first["scan.pdf"]

    census.save(tmp_path)
    loaded = MediaCensus.load(tmp_path, later(1))
    assert loaded.load_status == "ok" and loaded.sources == census.sources and loaded.media_rev == 4
    assert loaded.resolve(again.pointer) == again
    other = MediaCensus.load(tmp_path, later(2))
    assert other.load_status == "generation_mismatch" and not other.sources
    other.update(later(2), seen(files))
    refused("stale_media_pointer", other.resolve, again.pointer)  # a lost file never brings an old pointer back


def test_census_admits_only_listed_media_and_stays_under_the_cap(world, tmp_path):
    files, census, _ = world
    for sid, value in (("a.gif", ("0" * 64, 1)), ("a.png", ("xyz", 1)), ("a.png", ("0" * 64, -1))):
        refused("invalid_media_source", census.update, GEN, {sid: value})
    refused("invalid_pointer", census.resolve, "p_123")
    census.update(GEN, {**seen(files), "password=hunter2.png": ("0" * 64, 1)})
    assert "password=hunter2.png" not in census.sources
    kept = dict(census.sources)
    many = {**seen(files), **{f"{'photo' * 30}/{i:06}.jpg": (f"{i:064x}", i) for i in range(25_000)}}
    census.update(GEN, many)
    assert census.omitted > 0 and kept.items() <= census.sources.items()
    rev, listed = census.media_rev, dict(census.sources)
    census.update(GEN, many)
    assert census.media_rev == rev and census.sources == listed  # what does not fit causes no endless change
    census.save(tmp_path)
    assert (tmp_path / census.FILENAME).stat().st_size <= traces.MAX_SIDECAR_BYTES
    assert MediaCensus.load(tmp_path, GEN).sources == listed


def test_a_real_generation_with_media_holds_no_derived_source(tmp_path):
    root = tmp_path / "corpus"
    root.mkdir()
    (root / "notes.md").write_text("Revenue notes for the quarter.\n" * 5)
    (root / "chart.png").write_bytes(png())
    snap = Atlas.from_directory(root, encoder=HashingEncoder(dim=64), atlas_dir=tmp_path / "index").snapshot
    gen = Generation.of(snap)
    census, store = MediaCensus(gen), MediaObservationStore(gen)
    census.update(gen, seen({"chart.png": png()}))
    store.add(census, census.sources["chart.png"], modality="image_ocr", locator="image", extractor_spec="t.v1", text_excerpt="Zebra")
    assert set(snap.source_census) == {"notes.md"} and store.search("zebra", census)[0]["source_id"] == "chart.png"


@pytest.mark.parametrize("edit", [{"shift": 0.02}, {"color": "tan"}, {"note": "Check"}, {"target": 2}, {"title": "Renamed"}])
def test_nothing_survives_any_change_of_the_raw_bytes(world, edit):
    files, census, store = world
    pages = [observe(store, census, page=p) for p in range(3)]
    other = store.add(census, census.sources["talk.wav"], modality="audio_activity", locator="audio", extractor_spec="t.v1")
    files["scan.pdf"] = scanned_pdf(**edit)
    assert census.update(GEN, seen(files))["modified"] == ["scan.pdf"]
    # Stale at once, before the store has heard of the change.
    assert store.search("revenue", census) == [] and store.pixel_inspection(census, "scan.pdf") is None
    refused("stale_observation", store.get, pages[1], census)
    assert store.on_corpus_delta(GEN, census) == sorted(pages)
    assert set(store.observations) == {other} and set(store.source_index) == {"talk.wav"}


def test_returned_file_and_foreign_generation_never_match(world):
    files, census, store = world
    source, obs_id = census.sources["scan.pdf"], observe(store, census)
    raw = files.pop("scan.pdf")
    census.update(GEN, seen(files))
    census.update(GEN, seen({**files, "scan.pdf": raw}))
    refused("stale_media_source", store.add, census, source, modality="pdf_page_ocr", locator="pdf:page=0", extractor_spec="t.v1")
    assert store.search("revenue", census) == [] and store.on_corpus_delta(GEN, census) == [obs_id]
    observe(store, census)
    moved = copy.deepcopy(census)
    moved.update(later(1), seen({**files, "scan.pdf": raw}))
    refused("generation_mismatch", store.search, "revenue", moved)
    assert store.on_corpus_delta(later(1), moved) == [] and len(store.search("revenue", moved)) == 1


def test_records_are_canonical_untrusted_and_redacted(world, tmp_path):
    _, census, store = world
    backend = json.dumps(mo.ocr_backend(), separators=(",", ":"))
    spec = ('{"audio_params":{"flux_min":0.02,"hop":256,"n_fft":512,"ncc_min":0.26,"peak_ratio":0.85,"wiener_max":0.74},'
            '"max_dpi":150,"max_edge":2048,"max_input_pixels":16000000,"max_pixels":3000000,"max_png_bytes":737280,'
            f'"max_wav_bytes":67108864,"min_line_score":0.5,"ocr_backend":{backend},"pixel_coverage":"full_page",'
            '"schema_ver":"media_obs.v2","secret_policy_ver":"v2b.2"}')
    assert store.policy_digest == hashlib.sha256(spec.encode()).hexdigest()
    note = {"kind": "annot", "content": "password=hunter2hunter2", "value_digest": "ab" * 32}
    obs_id = observe(store, census, text="Total 24/13.03.00/2024-2025 " + "x " * 2000 + "secret: s3cr3tvalue99", semantic_objects=[note])
    r = store.get(obs_id, census)
    canonical = lambda v: hashlib.sha256(json.dumps(v, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert r["derived_digest"] == canonical({k: r[k] for k in (
        "modality", "locator", "text_excerpt", "semantic_objects", "acoustic_occurrences", "render_png_sha256")})
    assert obs_id == canonical([r[k] for k in (
        "source_id", "occurrence_id", "raw_sha256", "modality", "locator", "extractor_spec", "derived_digest")])[:24]
    assert r["trust_tier"] == "derived_untrusted" and r["semantic_objects"][0]["value_digest"] == "ab" * 32
    assert r["metadata"] == {"secret_hits": 2, "excerpt_truncated": True} and "24/13.03.00/2024-2025" in r["text_excerpt"]
    store.save(tmp_path)
    data = (tmp_path / store.FILENAME).read_bytes()
    assert b"hunter2" not in data and b"s3cr3t" not in data
    loaded = MediaObservationStore.load(tmp_path, GEN)
    assert loaded.load_status == "ok" and loaded.observations == store.observations and loaded.source_index == store.source_index
    assert MediaObservationStore.load(tmp_path, later(1)).load_status == "generation_mismatch"
    assert MediaObservationStore.load(tmp_path, GEN, policy_digest="0" * 64).load_status == "policy_mismatch"
    store.observations[obs_id]["text_excerpt"] = "forged"
    store.save(tmp_path)  # a valid file whose record does not match its own digest
    assert MediaObservationStore.load(tmp_path, GEN).load_status == "damaged"


def test_a_new_reading_replaces_the_old_one_and_search_ranks(world):
    _, census, store = world
    observe(store, census, text="old draft")
    observe(store, census, text="Revenue revenue by region")
    observe(store, census, page=1, text="revenue")
    observe(store, census, page=2, modality="pdf_annot_link", text="", semantic_objects=[{"kind": "annot", "content": "Region is wrong"}])
    assert len(store.observations) == 3 and store.search("draft", census) == []
    hits = store.search("revenue region", census)
    assert [h["locator"] for h in hits] == ["pdf:page=0", "pdf:page=1", "pdf:page=2"] and hits[0]["media_ptr"] == census.sources["scan.pdf"].pointer
    assert len(store.search("revenue region", census, k=2)) == 2
    hits[0]["metadata"]["x"] = 1
    assert "x" not in store.get(hits[0]["obs_id"], census)["metadata"]  # answers are copies


def test_sound_is_never_a_transcript_and_repeats_are_ambiguous(world):
    _, census, store = world
    spans = [{"start_s": 0.0, "end_s": 0.5, "score": 0.9}, {"start_s": 2.0, "end_s": 2.5, "score": 0.8}]
    for n in (1, 2):
        meta = store.get(store.add(census, census.sources["talk.wav"], modality="audio_activity", locator="audio", extractor_spec="t.v1",
                                   acoustic_occurrences=spans[:n], metadata={"transcript_text": "made up"}), census)["metadata"]
        assert meta == {"transcript_text": None, "abstention": "acoustic_activity_only", "ambiguous_occurrences": n == 2}


def test_pixels_are_vouched_for_only_by_a_complete_clean_reading(world):
    _, census, store = world
    verdict = lambda page: store.pixel_inspection(census, "scan.pdf", f"pdf:page={page}")
    done = DONE
    observe(store, census, page=0, metadata=done)
    observe(store, census, page=1, metadata=done, text="password=hunter2hunter2")
    observe(store, census, page=2, metadata={"pixels_inspected": True})  # does not say what it blanked
    assert [verdict(p) for p in range(4)] == ["clean", "secret", None, None]
    assert MediaObservationStore(GEN).pixel_inspection(census, "scan.pdf") is None
    chart = census.sources["img/chart.PNG"]
    store.add(census, chart, modality="image_ocr", locator="image", extractor_spec="t.v1", metadata=done)
    assert store.pixel_inspection(census, "img/chart.PNG") == "clean"
    observe(store, census, page=0, metadata={**done, "secret_hits": 1})
    observe(store, census, page=0, metadata=done)
    assert verdict(0) == "secret"  # the same bytes do not become safe


@pytest.mark.parametrize("partial", [{"pixels_inspected": True}, {"full_page_inspected": True}, {"pixels_inspected": True,
    "full_page_inspected": False}, {"pixels_inspected": True, "full_page_inspected": 1}, {"ocr_status": "unavailable"}])
def test_a_partial_reading_is_never_clean_but_its_secret_counts(world, partial):
    files, census, store = world
    observe(store, census, metadata={**partial, "secret_hits": 0})
    verdict = store.pixel_inspection(census, "scan.pdf", "pdf:page=0")
    assert verdict is None
    raw = files["scan.pdf"]  # the listed bytes: not every PyMuPDF makes the same file twice
    with pytest.raises(vo.VisualOpenError, match="visual_uninspected_pixels"):
        vo.render_pdf_page("scan.pdf", raw, 0, raw_sha256=census.sources["scan.pdf"].raw_sha256, inspection=verdict)
    observe(store, census, metadata={**partial, "secret_hits": 1})
    assert store.pixel_inspection(census, "scan.pdf", "pdf:page=0") == "secret"


def test_a_new_policy_keeps_only_the_secrets_of_unchanged_files(world, tmp_path):
    files, census, _ = world
    before = {**mo.POLICY, "secret_policy_ver": "v2b.1"}  # as the previous release saved it
    old = MediaObservationStore(GEN, policy_digest=hashlib.sha256(mo.canonical_json(before)).hexdigest())
    chart, scan = census.sources["img/chart.PNG"], census.sources["scan.pdf"]
    observe(old, census, page=0, metadata=DONE)
    observe(old, census, page=1, metadata={**DONE, "secret_hits": 1})
    old.add(census, chart, modality="image_ocr", locator="image", extractor_spec="t.v1", metadata={"secret_hits": 2})
    for page in range(3):
        old.mark_page_extracted(census, scan, page, "a" * 16)
    assert old.pixel_inspection(census, "scan.pdf", "pdf:page=0") == "clean"
    old.save(tmp_path)

    store = MediaObservationStore.load(tmp_path, GEN)
    assert store.load_status == "policy_mismatch" and store.policy_digest == mo.POLICY_DIGEST
    assert not (store.observations or store.source_index or store.page_progress or store.page_sig_hints)
    assert store.pixel_verdicts == {"scan.pdf": [None, scan.raw_sha256, {"pdf:page=1": "secret"}],
                                    "img/chart.PNG": [None, chart.raw_sha256, {"image": "secret"}]}
    assert store.pages_to_extract(census, scan, ["a" * 16] * 3) == [0, 1, 2]
    assert store.pixel_inspection(census, "scan.pdf", "pdf:page=0") is None

    def show(page):
        return vo.render_pdf_page("scan.pdf", files["scan.pdf"], page, raw_sha256=scan.raw_sha256, allow_uninspected_visual=True,
                                  inspection=store.pixel_inspection(census, "scan.pdf", f"pdf:page={page}"))
    assert show(0).pixels == "uninspected"
    with pytest.raises(vo.VisualOpenError, match="secret_refused"):  # consent does not reach a secret found earlier
        show(1)

    fresh = MediaObservationStore(GEN)  # one that starts now holds nothing against the page
    observe(fresh, census, page=1, metadata=DONE, text="Abenchmarkisonlyuseful")
    assert fresh.pixel_inspection(census, "scan.pdf", "pdf:page=1") == "clean"
    observe(store, census, page=1, metadata=DONE)  # nor does a new reading that misses it, or a second restart
    store.save(tmp_path)
    store = MediaObservationStore.load(tmp_path, GEN)
    assert store.load_status == "ok" and store.pixel_inspection(census, "scan.pdf", "pdf:page=1") == "secret"

    chart_raw = files.pop("img/chart.PNG")
    files["scan.pdf"] = scanned_pdf(shift=0.02)
    census.update(GEN, seen(files))
    census.update(GEN, seen({**files, "img/chart.PNG": chart_raw}))
    assert store.pixel_inspection(census, "scan.pdf") is None
    assert store.pixel_inspection(census, "img/chart.PNG") == "secret"  # a migrated secret follows unchanged bytes
    store.on_corpus_delta(GEN, census)
    assert set(store.pixel_verdicts) == {"img/chart.PNG"}


def test_cold_generation_rebuild_preserves_secrets_by_source_and_raw_hash(world, tmp_path):
    files, old_census, old = world
    source = old_census.sources["scan.pdf"]
    observe(old, old_census, page=0, metadata=DONE)
    observe(old, old_census, page=1, metadata={**DONE, "secret_hits": 1})
    old.mark_page_extracted(old_census, source, 0, "a" * 16)
    old.save(tmp_path)

    generation = later(1)
    census = MediaCensus(generation)
    census.next_occurrence_id = source.occurrence_id + 1000
    census.update(generation, seen(files))
    rebuilt = census.sources["scan.pdf"]
    assert rebuilt.raw_sha256 == source.raw_sha256 and rebuilt.occurrence_id != source.occurrence_id
    store = MediaObservationStore.load(tmp_path, generation)
    assert store.load_status == "generation_mismatch" and not store.observations and not store.page_progress
    assert store.pixel_inspection(census, "scan.pdf", "pdf:page=1") == "secret"
    assert store.pixel_inspection(census, "scan.pdf", "pdf:page=0") is None

    store.on_corpus_delta(generation, census)
    assert store.pixel_verdicts["scan.pdf"][:2] == [*rebuilt[1:3]]
    store.save(tmp_path)
    restarted = MediaObservationStore.load(tmp_path, generation)
    assert restarted.load_status == "ok"
    assert restarted.pixel_inspection(census, "scan.pdf", "pdf:page=1") == "secret"


def test_damage_gives_nothing_but_a_foreign_generation_preserves_secrets(world, tmp_path):
    _, census, _ = world
    old = MediaObservationStore(GEN, policy_digest="0" * 64)
    observe(old, census, metadata={"secret_hits": 1})
    old.save(tmp_path)
    path = tmp_path / old.FILENAME
    good = path.read_bytes()
    path.write_bytes(good.replace(b'"secret"', b'"secreT"'))  # no longer matches its digest
    assert not MediaObservationStore.load(tmp_path, GEN).pixel_verdicts
    path.write_bytes(good)
    other = MediaObservationStore.load(tmp_path, later(1))
    assert other.load_status == "generation_mismatch"
    assert other.pixel_verdicts == {"scan.pdf": [None, census.sources["scan.pdf"].raw_sha256, {"pdf:page=0": "secret"}]}
    old.pixel_verdicts["scan.pdf"][2]["pdf:page=0"] = "fine"
    old.save(tmp_path)
    assert MediaObservationStore.load(tmp_path, GEN, policy_digest="0" * 64).load_status == "damaged"


def test_the_policy_names_the_recognizer_that_is_used(monkeypatch):
    installed = {}

    def version(name):
        if name not in installed:
            raise mo.metadata.PackageNotFoundError(name)
        return installed[name]

    monkeypatch.setattr(mo.metadata, "version", version)
    seen_policies = [mo.inspection_policy(mo.ocr_backend())]
    for change in ({"rapidocr-onnxruntime": "1.2.3"}, {"rapidocr-onnxruntime": "1.4.4"}, {"rapidocr": "3.10.1"}):
        installed.update(change)
        seen_policies.append(mo.inspection_policy(mo.ocr_backend()))
    assert [p["ocr_backend"] for p in seen_policies] == [
        None, ["rapidocr-onnxruntime", "1.2.3"], ["rapidocr-onnxruntime", "1.4.4"], ["rapidocr", "3.10.1"]]
    assert len({mo._digest(p) for p in seen_policies}) == 4


def test_one_clean_page_does_not_vouch_for_the_file_and_shedding_forgets_no_secret(world, tmp_path, monkeypatch):
    files, census, store = world
    done = DONE
    observe(store, census, page=0, metadata=done)
    assert store.pixel_inspection(census, "scan.pdf") is None
    observe(store, census, page=1, metadata={**done, "secret_hits": 1})
    for page in range(2, 40):
        observe(store, census, page=page, text="revenue " * 200, metadata=done)
        store.mark_page_extracted(census, census.sources["scan.pdf"], page, "a" * 16)
    for cap, clean in ((8_000, "clean"), (1_000, None)):
        monkeypatch.setattr(traces, "MAX_SIDECAR_BYTES", cap)
        store.save(tmp_path)
        store = MediaObservationStore.load(tmp_path, GEN)
        assert store.load_status == "ok" and all(r["locator"] != "pdf:page=1" for r in store.observations.values())
        assert store.pixel_inspection(census, "scan.pdf", "pdf:page=1") == store.pixel_inspection(census, "scan.pdf") == "secret"
        assert store.pixel_inspection(census, "scan.pdf", "pdf:page=0") == clean
    assert not store.page_progress  # what lost its verdict is read again
    store.page_sig_hints = {f"{n}.pdf": {"0": "a"} for n in range(9)}
    for left in (7, 6, 5, 4, 3, 2, 1, 0):  # an eighth at a time, rounded up
        store._shed()
        assert len(store.page_sig_hints) == left
    files["scan.pdf"] = scanned_pdf(shift=0.02)
    census.update(GEN, seen(files))
    assert store.pixel_inspection(census, "scan.pdf") is None
    store.on_corpus_delta(GEN, census)
    assert not store.pixel_verdicts


def test_shedding_semantic_observations_invalidates_page_progress(world):
    _, census, store = world
    source = census.sources["scan.pdf"]
    observe(store, census, modality="pdf_annot_link", semantic_objects=[{"kind": "annot", "content": "Check"}])
    store.mark_page_extracted(census, source, 0, "a" * 16)
    identity = ("scan.pdf", source.occurrence_id, source.raw_sha256, "pdf:page=0")
    assert store.has_complete_semantic_observations(*identity)
    assert not store.has_complete_semantic_observations(*identity[:3], "pdf:page=1")

    store._shed()  # page hints are shed before observations
    store._shed()
    assert not store.observations and "scan.pdf" not in store.page_progress
    assert not store.has_complete_semantic_observations(*identity)
    assert store.pages_to_extract(census, source, ["a" * 16]) == [0]


def test_page_hints_only_order_the_complete_new_reading(world, tmp_path):
    files, census, store = world
    old = [c * 64 for c in "abc"]
    for page, sig in enumerate(old):
        store.mark_page_extracted(census, census.sources["scan.pdf"], page, sig)
    assert store.pages_to_extract(census, census.sources["scan.pdf"], old) == []
    files["scan.pdf"] = scanned_pdf(shift=0.02)
    census.update(GEN, seen(files))
    store.on_corpus_delta(GEN, census)
    source, live = census.sources["scan.pdf"], [old[0], "unknown", "d" * 64]
    assert store.pages_to_extract(census, source, live) == [1, 2, 0]  # doubtful pages first, but every page
    store.save(tmp_path)
    store = MediaObservationStore.load(tmp_path, GEN)
    while todo := store.pages_to_extract(census, source, live):
        store.mark_page_extracted(census, source, todo[0], live[todo[0]])
    assert store.page_progress["scan.pdf"][2] == [0, 1, 2]


def test_shedding_is_deterministic_and_keeps_notes_and_sound(world, tmp_path, monkeypatch):
    _, census, store = world
    keep = {observe(store, census, modality="pdf_annot_link"),
            store.add(census, census.sources["talk.wav"], modality="audio_activity", locator="audio", extractor_spec="t.v1")}
    ids = [observe(store, census, page=p, text=f"page {p} " + "revenue " * 200) for p in range(40)]
    monkeypatch.setattr(traces, "MAX_SIDECAR_BYTES", 40_000)
    twin = copy.deepcopy(store)
    store.save(tmp_path)
    raw = (tmp_path / store.FILENAME).read_bytes()
    twin.save(tmp_path)
    assert (tmp_path / store.FILENAME).read_bytes() == raw and len(raw) <= 40_000
    left = [i for i in ids if i in store.observations]
    assert keep <= set(store.observations) and left == ids[-len(left):] and store.shed_records == 40 - len(left) > 0
    assert MediaObservationStore.load(tmp_path, GEN).load_status == "ok"


def test_link_destinations_are_canonical():
    rect, at = fitz.Rect(1, 2, 3, 4), {"from": fitz.Rect(1, 2, 3, 4), "xref": 9, "id": "x"}
    box = [1.0, 2.0, 3.0, 4.0]
    where = {"page": 3, "to": [0.0, 0.0], "zoom": 1.5}
    given = {"page": 3, "to": fitz.Point(0, 0), "zoom": 1.5}
    cases = [({"kind": fitz.LINK_URI, "uri": "https://a.test"}, {"kind": "uri", "uri": "https://a.test"}),
             ({"kind": fitz.LINK_GOTO, **given}, {"kind": "goto", **where}),
             ({"kind": fitz.LINK_GOTOR, "file": "o.pdf", **given}, {"kind": "gotor", "file": "o.pdf", "named": None, **where}),
             ({"kind": fitz.LINK_GOTOR, "file": "o.pdf", "page": -1, "to": "ch1"},
              {"kind": "gotor", "file": "o.pdf", "named": "ch1", "page": -1, "to": None, "zoom": None}),
             ({"kind": fitz.LINK_LAUNCH, "file": "o.exe"},
              {"kind": "launch", "file": "o.exe", "named": None, "page": None, "to": None, "zoom": None}),
             ({"kind": fitz.LINK_NAMED, "nameddest": "ch1"}, {"kind": "named", "name": "ch1"}),
             ({"kind": fitz.LINK_NONE}, {"kind": "unsupported", "raw_kind": 0})]
    for link, expected in cases:
        assert mo.canonicalize_pdf_link({**at, **link}) == {"rect": box, **expected}
    json.dumps(mo.canonicalize_pdf_link({"kind": 1, "from": rect, "to": fitz.Point(float("inf"), 1)}), allow_nan=False)
