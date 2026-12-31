"""The media census and the observations bound to it, over real media bytes and a real index generation."""
import collections
import copy
import hashlib
import io
import json
import threading
import types
import wave

import fitz
import numpy as np
import pytest
from PIL import Image

from atlas import _moonshine, daemon as daemon_module, embed, mcp_living, media_obs as mo, media_worker, nli_worker, temporal, traces, visual_open as vo
from atlas.embed import HashingEncoder
from atlas.engine import Atlas
from atlas.media_obs import MediaCensus, MediaObservationStore
from atlas.traces import Generation, TraceError
from atlas.worker_sup import WorkerSupervisor
from test_media_worker import BOTH, RATE, TEXTURE, burst, glide, lead, movie, quiet
from test_v2b_e2e import ask, put, read_all, running, until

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
            '"schema_ver":"media_obs.v4","secret_policy_ver":"v2b.2"}')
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


# ---------------------------------------------------------------------- videos
SPEC, STT = "temporal.v1:x", "moonshine.v1:x"


def measured(store, census, at, until, *, sid="tour.mp4", spec=SPEC, complete=False, gaps=(), **more):
    store.advance_video_temporal(census, census.sources[sid], temporal_spec=spec, task_start_ms=at, complete_until_ms=until, **{
        "duration_ms": 5000, "origin_us": -23, "video_stream": 0, "audio_stream": 1, "complete": complete, "stt_spec": STT,
        "shard": {"start_ms": at, "end_ms": until, "rows": -(-(until - at) // 1000), "sha256": f"{at:064x}"}, "gaps": gaps,
        "stt_rate": RATE, "stt_samples": 80_000, **more})


@pytest.fixture
def tour():
    census = MediaCensus(GEN)
    census.update(GEN, {"tour.mp4": ("1" * 64, 10), "b.mp4": ("2" * 64, 10)})
    return census, MediaObservationStore(GEN)


def test_a_video_is_finished_only_by_its_own_progress_and_goes_on_where_it_was_left(tour, tmp_path):
    census, store = tour
    source, place = census.sources["tour.mp4"], lambda s: s.video_temporal_state(source, SPEC)
    store.save(tmp_path)
    assert b"video_temporal_progress" not in (tmp_path / store.FILENAME).read_bytes()  # so files of earlier versions still check out
    store.mark_page_extracted(census, source, 0, "unknown")  # its keyframes were read, which says nothing of the rest
    assert place(store) is None
    measured(store, census, 0, 2000, gaps=[[1000, 2000, "no_video"]])
    for wrong in ({"at": 0, "until": 2000}, {"at": 3000, "until": 4000}, {"at": 2000, "until": 2000}, {"at": 2000, "until": 4000, "origin_us": 0},
                  {"at": 2000, "until": 4000, "shard": {"start_ms": 2000, "end_ms": 9000, "rows": 7, "sha256": "0" * 64}},
                  {"at": 2000, "until": 4000, "shard": None}, {"at": 2000, "until": 4000, "complete": True},  # it is said to go on to 5000
                  {"at": 2000, "until": 4000, "shard": None, "gaps": [[2000, 3000, "failed"]]},
                  {"at": 2000, "until": 4000, "gaps": [[3000, 6000, "failed"]]}, {"at": 2000, "until": 4000, "gaps": [[0, 2000, "failed"]]},
                  {"at": 2000, "until": 5000, "shard": {"start_ms": 2000, "end_ms": 3000, "rows": 1, "sha256": "0" * 64}, "gaps": [[4000, 5000, "x"]]},
                  {"at": 2000, "until": 4000, "shard": {"start_ms": 2000, "end_ms": 4000, "rows": 2, "sha256": "../../x"}}):
        refused("invalid_progress", measured, store, census, wrong.pop("at"), wrong.pop("until"), **wrong)
    measured(store, census, 2000, 4000)
    store.save(tmp_path)
    store = MediaObservationStore.load(tmp_path, GEN)
    assert store.load_status == "ok" and not place(store)["complete"] and place(store)["complete_until_ms"] == 4000
    measured(store, census, 4000, 5000, complete=True)
    assert place(store)["complete"] and [s["start_ms"] for s in place(store)["shards"]] == [0, 2000, 4000]
    refused("invalid_progress", measured, store, census, 5000, 6000)
    assert store.video_temporal_state(source, "temporal.v1:y") is None and store.video_temporal_state(census.sources["b.mp4"], SPEC) is None

    before = copy.deepcopy(place(store))
    for _ in range(12):  # how far it was read is never given up while the file is there
        store._shed()
    assert place(store) == before and not store.page_progress
    assert {k: v for k, v in before.items() if k in ("schema", "gaps")} == {"schema": "atlas.video.v1", "gaps": [[1000, 2000, "no_video"]]}


def test_transcripts_and_measurements_of_a_video_are_retired_apart_and_both_with_its_bytes(tour, tmp_path):
    census, store = tour
    source = census.sources["tour.mp4"]
    measured(store, census, 0, 5000, complete=True)
    assert store.transcript_state(source) is None and store.video_stt_state(source)["samples"] == 80_000
    said = store.add(census, source, modality="video_transcript", locator="video:t=0..2500", extractor_spec=STT, text_excerpt="the revenue rose",
                     metadata={"start_ms": 0, "end_ms": 2500, "secret_hits": 1})
    assert not store.pixel_verdicts and store.search("revenue", census) == []  # nothing that is installed now says so
    for bad in ("video:t=5..5", "video:t=0-9", "video"):
        refused("invalid_observation", store.add, census, source, modality="video_transcript", locator=bad, extractor_spec=STT)
    store.advance_video_stt(census, source, STT, next_sample=40_000, context_sample=0, gaps=[[1000, 2000, "no_audio"]])
    refused("invalid_progress", store.advance_video_stt, census, source, STT, next_sample=40_000, context_sample=None)
    store.save(tmp_path)
    store = MediaObservationStore.load(tmp_path, GEN)
    kept, shards = store.video_stt_state(source), store.video_temporal_state(source, SPEC)["shards"]
    assert store.load_status == "ok" and (kept["next_sample"], kept["context_sample"], kept["gaps"]) == (40_000, 0, [[1000, 2000, "no_audio"]])

    store.retire_transcripts(STT)
    assert said in store.observations and store.video_stt_state(source) == kept
    other = copy.deepcopy(store)
    store.retire_transcripts("moonshine.v1:y")
    assert not store.observations and store.video_stt_state(source) == {
        "stt_spec": "moonshine.v1:y", "rate": RATE, "samples": 80_000, "next_sample": 0, "context_sample": None, "gaps": []}
    assert store.video_temporal_state(source, SPEC)["complete"] and store.video_temporal_state(source, SPEC)["shards"] == shards
    other.retire_video_temporal("temporal.v1:y")  # the other way round
    assert other.video_temporal_state(source, SPEC) is None and list(other.video_shards()) == [] and said in other.observations
    begun = other.video_temporal_state(source, "temporal.v1:y")
    assert (begun["complete_until_ms"], begun["origin_us"], begun["video_stream"], begun["audio_stream"]) == (0, None, None, None)
    assert other.video_stt_state(source) is None  # until it is known again which sound that was
    other.retire_transcripts("moonshine.v1:z", lambda stream, origin: "video_stt.v1:z")
    other.save(tmp_path)
    other = MediaObservationStore.load(tmp_path, GEN)
    assert other.load_status == "ok"
    moved = copy.deepcopy(other)
    measured(other, census, 0, 2000, spec="temporal.v1:y")
    assert other.video_stt_state(source) == kept and said in other.observations  # it was the same: nothing is transcribed twice
    measured(moved, census, 0, 2000, spec="temporal.v1:y", origin_us=0, audio_stream=2, stt_spec="moonshine.v1:0,2")
    assert moved.video_entry(source)["origin_us"] == 0 and moved.video_stt_state(source) == {
        "stt_spec": "moonshine.v1:0,2", "rate": RATE, "samples": 80_000, "next_sample": 0, "context_sample": None, "gaps": []} and not moved.observations
    moved.retire_transcripts("moonshine.v1", lambda stream, origin: f"moonshine.v1:{origin},{stream}")
    assert moved.video_stt_state(source)["stt_spec"] == "moonshine.v1:0,2"

    other._shed()
    assert not other.observations and other.video_stt_state(source)["gaps"] == [[0, 2500, "not_kept"], [1000, 2000, "no_audio"]]
    census.update(later(1), {"tour.mp4": ("3" * 64, 10), "b.mp4": ("2" * 64, 10)})  # an edit
    store.on_corpus_delta(later(1), census)
    assert store.video_temporal_progress == {} and list(store.video_shards()) == []


def test_a_summary_of_measurements_is_bound_to_how_and_to_the_files_they_are_in(tour):
    census, store = tour
    say = lambda **about: store.observations[store.add(census, census.sources["tour.mp4"], modality="video_temporal", locator="video",
                                                       extractor_spec="t.v1", text_excerpt="more movement", metadata=about)]["obs_id"]
    first = say(temporal_spec=SPEC, shard_sha256=["a" * 64])
    assert len({first, say(temporal_spec=SPEC, shard_sha256=["b" * 64]), say(temporal_spec="temporal.v1:y", shard_sha256=["a" * 64])}) == 3
    assert say(temporal_spec=SPEC, shard_sha256=["a" * 64]) == first
    for about in ({}, {"temporal_spec": SPEC}, {"temporal_spec": SPEC, "shard_sha256": ["x"]}):
        refused("invalid_observation", say, **about)


def test_the_place_of_a_secret_is_known_to_the_millisecond_and_one_that_was_rounded_counts_at_the_edge(tour):
    census, store = tour
    source = census.sources["tour.mp4"]
    for ms in range(0, 70_000, 7):  # 1.001 * 1000 is 1000.9999999999999
        assert traces.video_moment(traces.video_at(ms)) == ms and mo._touches(traces.video_at(ms), (ms, ms + 1))
        assert not mo._touches(traces.video_at(ms), (ms + 1, ms + 9)) and not mo._touches(traces.video_at(ms), (0, ms))
    store.note_secret_pixels(census, source, ["video:t=1.001"])
    verdict = lambda a, b: store.pixel_inspection(census, "tour.mp4", f"video:t={a}..{b}")
    assert verdict(1001, 1100) == verdict(0, 5000) == verdict(1002, 1100) == verdict(900, 1001) == "secret"
    assert verdict(1003, 1100) is verdict(900, 1000) is None


def test_a_part_of_which_nothing_could_be_seen_or_heard_is_no_place(tour):
    census, store = tour
    source, spec = census.sources["tour.mp4"], temporal.temporal_spec()
    part = lambda a, b: f"{source.pointer}#video:t={a}..{b}"
    measured(store, census, 0, 5000, spec=spec, complete=True, gaps=[[0, 3000, "no_video"], [1000, 4000, "no_audio"]])
    assert store.span_shards(source, (1000, 3000), spec) is store.span_shards(source, (1500, 2000), spec) is None
    with pytest.raises(TraceError, match="invalid_pointer"):
        mo.resolve_endpoint(census, store, part(1000, 3000))
    for span in ((0, 3000), (1000, 3001), (0, 5000)):  # some of it was heard, or seen
        assert store.span_shards(source, span, spec) and mo.resolve_endpoint(census, store, part(*span))[1]
    silent = MediaObservationStore(GEN)
    measured(silent, census, 0, 5000, spec=spec, complete=True, gaps=[[0, 3000, "no_video"]], audio_stream=None, stt_samples=0)
    assert silent.span_shards(source, (0, 3000), spec) is None and silent.span_shards(source, (2000, 4000), spec)


def test_a_part_that_shows_all_that_was_asked_comes_before_one_that_shows_a_little_of_it(monkeypatch):
    assert temporal.temporal_spec() != "temporal.v1:8c09c78b92e2a4a4" and temporal.TEMPORAL_ROW_V1.itemsize == 264  # measured again, in the same layout
    rows = temporal.empty_rows(0, 40_000)
    rows["flags"] = temporal.FLAG_APPEARANCE_VALID
    rows["visual_features"][:, temporal.V["saturation"]] = 0.6
    rows["flags"][20:] |= temporal.FLAG_ACOUSTIC_VALID
    rows["visual_features"][20:, temporal.V["saturation"]], rows["acoustic_features"][20:, temporal.A["log_rms"]] = 0.3, -30
    rows = np.delete(rows, slice(15, 25))  # two parts of 15 s
    both = temporal.TemporalQuery({"saturation": 0.3, "loud": 2.7}, ("both",))
    joint, partial = temporal.rank_windows(rows, both, 2)
    assert (joint.start_ms, joint.coverage, partial.start_ms, partial.coverage) == (25_000, 1.0, 0, 0.1) and joint.score > partial.score + 0.2
    assert [w.coverage for w in temporal.rank_windows(rows[:15], both, 1)] == [0.1]  # without any sound it is still an answer
    assert temporal.rank_windows(rows, temporal.TemporalQuery({"loud": 0.0}), 2) == []

    rows["visual_features"][:, temporal.V["contrast"]] = 0.125  # a level of a half
    monkeypatch.setattr(temporal, "round", lambda x, digits: x, raising=False)
    [alone] = temporal.rank_windows(rows[15:], temporal.TemporalQuery({"contrast": 2.0}, ("one",)), 1)
    assert abs(alone.score - (2 * 0.7 * 0.5 / (1e-6 + 2) + 0.01 * 2 + 0.02)) <= 1e-12 and abs(alone.coverage - 1) <= 1e-12  # as it was


@pytest.mark.parametrize("seconds,gaps,told,answered", [(10, (), 1.0, 0.1), (5, (2,), 0.8, 0.06)])  # how much moves is not known of the first second
def test_coverage_is_the_share_of_seconds_without_a_gap_wherever_it_is_told(tour, seconds, gaps, told, answered):
    census, store = tour
    source, rows = census.sources["tour.mp4"], temporal.empty_rows(0, seconds * 1000)
    measured(store, census, 0, seconds * 1000, spec=temporal.temporal_spec(), duration_ms=seconds * 1000, complete=True)
    rows["flags"] = temporal.FLAG_APPEARANCE_VALID | temporal.FLAG_MOTION_VALID  # pictures only, of which a shift is mostly not known
    rows["visual_features"], rows["motion_grid"][7:] = 0.1, 200
    rows["flags"][[*gaps]] |= temporal.FLAG_GAP
    daemon = types.SimpleNamespace(video_rows=lambda *_: rows, is_secret=lambda *_: False, look_closer=lambda *_: ({}, "unavailable"))
    bundle = types.SimpleNamespace(media_census=census, media_obs=store)
    [part], *_ = mcp_living._moments(daemon, bundle, {"modality": "video", "query": "does he get defensive", "k": 1}, 0.0)
    assert (part["coverage"], part["query_coverage"]) == (told, answered)
    opened = mcp_living._measured(daemon, store, source, (part["start_ms"], part["end_ms"]))
    assert opened["coverage"] == told and "query_coverage" not in opened


def test_what_is_known_of_a_part_of_a_video_ends_with_what_is_said_in_it_and_all_agree_on_which_words_count(tour):
    census, store = tour
    source, spec, base = census.sources["tour.mp4"], temporal.temporal_spec(), media_worker.stt_spec()
    made = media_worker.video_stt_spec(1, -23)
    measured(store, census, 0, 5000, spec=spec, complete=True, stt_spec=made)
    pointer = f"{source.pointer}#video:t=1000..2000"
    before, _ = mo.resolve_endpoint(census, store, pointer)
    add = lambda text, at="0..2500", by=made: store.add(census, source, modality="video_transcript", locator=f"video:t={at}", extractor_spec=by, text_excerpt=text,
                                                        metadata={"start_ms": 0, "end_ms": 2500})
    add("nothing to do with it", "3000..5000")
    assert mo.resolve_endpoint(census, store, pointer)[0] == before
    said = add("the revenue rose")
    heard, _ = mo.resolve_endpoint(census, store, pointer)
    assert heard != before and mo.media_alive(census, store)(heard) and not mo.media_alive(census, store)(before)
    found = lambda: [r["obs_id"] for r in store.search("revenue", census, stt_spec=base)]
    assert found() == [said]

    store.restart_video_temporal("tour.mp4", spec)  # until it is known again which sound that was, nobody tells of it
    assert found() == [] == store.search("revenue", census) and not mo.media_alive(census, store)(heard)
    assert store.spoken_spec(source, base) is store.spoken_spec(source) is None and said in store.observations
    measured(store, census, 0, 5000, spec=spec, complete=True, stt_spec=made)
    assert found() == [said] and mo.resolve_endpoint(census, store, pointer)[0] == heard
    foreign = add("the revenue fell", by="moonshine.v1:old")  # as made by another model
    assert foreign not in found() and mo.resolve_endpoint(census, store, pointer)[0] == heard
    store._drop([said])
    assert not mo.media_alive(census, store)(heard) and mo.resolve_endpoint(census, store, pointer)[0] == before


def test_what_was_said_is_found_with_pointers_only_to_parts_that_can_be_opened(tour):
    census, store = tour
    source, spec, made = census.sources["tour.mp4"], temporal.temporal_spec(), media_worker.video_stt_spec(1, -23)
    lost = [[a, b, why] for a, b in ((0, 15_000), (45_000, 60_000)) for why in ("no_audio", "no_video")]
    measured(store, census, 0, 60_000, spec=spec, duration_ms=60_000, complete=True, stt_spec=made, gaps=lost)
    part = lambda a, b: f"{source.pointer}#video:t={a}..{b}"

    def found(locator, text="revenue rose"):
        store.add(census, source, modality="video_transcript", locator=locator, extractor_spec=made, text_excerpt=text)
        [hit] = store.search("revenue", census)
        store._drop([hit["obs_id"]])
        assert all(p == source.pointer or mo.resolve_endpoint(census, store, p)[1] for p in [hit["ptr_id"], *hit.get("subwindow_ptr_ids", ())])
        return hit["ptr_id"], hit.get("subwindow_ptr_ids")
    assert found("video:t=0..15000") == found("video:t=2000..9000") == (source.pointer, None)  # nothing could be seen or heard there
    assert found("video:t=0..30000") == (part(15_000, 30_000), None)
    middle = [part(15_000, 30_000), part(30_000, 45_000)]
    assert found("video:t=0..60000") == (middle[0], middle) and found("video:t=0..60000", "so it was said: revenue") == (middle[1], middle)
    assert found("video:t=5000..20000") == (part(5000, 20_000), None)  # some of it was seen


def test_a_search_leaves_out_what_was_said_by_another_way_to_transcribe_unasked(tour, monkeypatch):
    census, store = tour
    source, made = census.sources["tour.mp4"], media_worker.video_stt_spec(1, -23)
    measured(store, census, 0, 5000, spec=temporal.temporal_spec(), complete=True, stt_spec=made)
    said = store.add(census, source, modality="video_transcript", locator="video:t=0..2500", extractor_spec=made, text_excerpt="the revenue rose")
    assert [r["obs_id"] for r in store.search("revenue", census)] == [said] and store.spoken_spec(source) == made
    before = media_worker.stt_spec()
    monkeypatch.setattr(media_worker, "stt_spec", lambda: "moonshine.v9:other")
    assert store.search("revenue", census) == [] and store.spoken_spec(source) != made == store.video_entry(source)["stt_spec"]
    assert [r["obs_id"] for r in store.search("revenue", census, stt_spec=before)] == [said]


def test_only_so_many_videos_are_followed_as_fit(tmp_path):
    census, store = MediaCensus(GEN), MediaObservationStore(GEN)
    census.update(GEN, {f"{'a' * 200}/{n:05}.mp4": (f"{n:064x}", 10) for n in range(1500)})
    first = next(iter(census.sources))
    measured(store, census, 0, 5000, sid=first, complete=True)
    [entry] = store.video_temporal_progress.values()
    for sid, source in census.sources.items():
        if store.video_overflow(source):
            break
        store.video_temporal_progress[sid] = [*source[1:3], entry[2]]
    assert 300 < len(store.video_temporal_progress) < 1500
    refused("too_many_videos", measured, store, census, 0, 5000, sid=sid)
    assert not store.video_overflow(census.sources[first])
    assert len(json.dumps(store.video_temporal_progress)) < mo.MAX_VIDEO_PROGRESS_BYTES < mo.MAX_SIDECAR_BYTES - mo.MAX_STT_PROGRESS_BYTES


def test_a_shard_is_read_only_if_every_byte_is_the_expected_one(tmp_path):
    folder, identity = tmp_path / temporal.FOLDER, ("../../tour.mp4", 7, "1" * 64)
    rows = temporal.empty_rows(4000, 6500)
    assert temporal.TEMPORAL_ROW_V1.itemsize == 264 and rows["duration_ms"].tolist() == [1000, 1000, 500]
    shard = temporal.save_temporal_shard(folder, identity, SPEC, rows, 4000, 6500)
    path = temporal.shard_path(folder, identity, SPEC, 4000, 6500)
    assert path.parent == folder and [p.name for p in folder.iterdir()] == [path.name] and shard["rows"] == 3
    back = temporal.load_reference(folder, identity, SPEC, shard)
    assert back.tobytes() == rows.tobytes() and not back.flags.writeable
    del back
    good = path.read_bytes()

    def reason(data, sha=None, count=3):
        path.write_bytes(data)
        with pytest.raises(temporal.TemporalError) as caught:
            temporal.load_temporal_shard(path, expected_sha256=sha or hashlib.sha256(data).hexdigest(), expected_rows=count)
        return caught.value.reason

    def saved(array):
        out = io.BytesIO()
        np.save(out, array, allow_pickle=True)
        return out.getvalue()

    backwards = rows[::-1].copy()
    assert reason(good[:-1] + bytes([good[-1] ^ 1]), shard["sha256"]) == "shard_digest_mismatch"
    assert reason(good, count=2) == reason(good[:-264]) == reason(good + b"x") == reason(b"\x93NUMPY" + good[6:].replace(b"start_ms", b"start_mz")) == "shard_malformed"
    assert reason(saved(backwards)) == reason(saved(rows.reshape(1, 3))) == reason(saved(np.array([{}] * 100, object))) == "shard_malformed"
    path.unlink()
    with pytest.raises(temporal.TemporalError, match="shard_missing"):
        temporal.load_reference(folder, identity, SPEC, shard)
    for wrong in ((tmp_path, identity), (folder, (*identity[:2], "../x"))):
        with pytest.raises(temporal.TemporalError):
            temporal.shard_path(*wrong, SPEC, 0, 1000)

    rows["flags"], rows["visual_features"], rows["acoustic_features"], rows["cross_modal_features"] = 0, np.nan, np.nan, np.nan
    groups = {temporal.FLAG_APPEARANCE_VALID: ("visual_features", range(6)), temporal.FLAG_MOTION_VALID: ("visual_features", range(6, 9)),
              temporal.FLAG_COMP_VALID: ("visual_features", range(9, 12)), temporal.FLAG_ACOUSTIC_VALID: ("acoustic_features", range(12)),
              temporal.FLAG_CROSS_MODAL_VALID: ("cross_modal_features", range(4))}
    for flag, (name, fields) in groups.items():
        for field in fields:
            for value, flags in ((np.nan, flag), (np.inf, flag), (-np.inf, 0)):  # infinite is never right, measured or not
                bad = rows.copy()
                bad["flags"][1] = flags
                bad[name][1, list(fields)] = 0.5
                bad[name][1, field] = value
                assert reason(saved(bad)) == "shard_not_finite"
                with pytest.raises(temporal.TemporalError, match="shard_not_finite"):
                    temporal.save_temporal_shard(folder, identity, SPEC, bad, 4000, 6500)
    late = temporal.empty_rows(4000, 6000)
    late["duration_ms"][0] = 500  # half a second of which nothing is said
    with pytest.raises(temporal.TemporalError, match="shard_malformed"):
        temporal.load_reference(folder, identity, SPEC, temporal.save_temporal_shard(folder, identity, SPEC, late, 4000, 6000))

    pieces = [temporal.save_temporal_shard(folder, identity, SPEC, temporal.empty_rows(a, a + 30_000), a, a + 30_000) for a in range(0, 900_000, 30_000)]
    assert temporal.join_shards(folder, identity, SPEC, pieces[:5], finished=False) == pieces[:5]
    joined = temporal.join_shards(folder, identity, SPEC, pieces, finished=False)
    assert [(s["start_ms"], s["end_ms"], s["rows"]) for s in joined] == [(0, 600_000, 600), (600_000, 900_000, 300)]
    assert np.concatenate([temporal.load_reference(folder, identity, SPEC, s) for s in joined])["start_ms"].tolist() == list(range(0, 900_000, 1000))


@pytest.mark.parametrize("which", ["the folder", "the index"])
def test_files_of_measurements_are_only_touched_in_the_index_itself_and_only_those_that_are_ours(tmp_path, which):
    index, away, identity = tmp_path / ".atlas", tmp_path / "away", ("tour.mp4", 7, "1" * 64)
    folder, rows = index / temporal.FOLDER, temporal.empty_rows(0, 2000)
    kept = away if which == "the folder" else away / temporal.FOLDER
    kept.mkdir(parents=True)
    ours, half = "a" * 32 + ".npy", "b" * 32 + ".npy.tmp." + "c" * 32
    others = {"a" * 64 + ".npy", "weights.npy", "x.tmp", "D" * 32 + ".npy", "a" * 32 + ".npy.bak", ".npy",
              "b" * 32 + ".npy.tmp.c", "b" * 32 + ".npy.tmp." + "c" * 33}  # we end them in exactly 32 digits
    for name in {ours, half, *others}:
        (kept / name).write_bytes(b"x")
    if which == "the folder":
        index.mkdir()
        lead(folder, away)
    else:
        lead(index, away)
    before = {p.name for p in kept.iterdir()}
    daemon = daemon_module.Daemon.__new__(daemon_module.Daemon)
    daemon.index, daemon.shards_due, daemon.media_job, daemon._bg_unreaped, daemon.read_only = index, True, None, False, False
    daemon.shards_bad, daemon._shards_lock = set(), threading.Lock()
    daemon.bundle = types.SimpleNamespace(media_obs=MediaObservationStore(GEN), media_census=None)
    for act in (lambda: temporal.save_temporal_shard(folder, identity, SPEC, rows, 0, 2000), lambda: temporal.shard_files(folder),
                lambda: temporal.load_reference(folder, identity, SPEC, {"start_ms": 0, "end_ms": 2000, "rows": 2, "sha256": "0" * 64}),
                lambda: temporal.delete_shards(folder, [ours]), lambda: temporal.own_folder(folder, create=True)):
        with pytest.raises(temporal.TemporalError, match="shard_redirected"):
            act()
    daemon._sweep_shards()
    assert {p.name for p in kept.iterdir()} == before and daemon.shards_due  # it is still due
    source, daemon.media_waits = mo.MediaSource("tour.mp4", 7, "1" * 64, 10, "video"), {}
    daemon._media_task = lambda seen: (source, daemon_module.Slice(0))
    assert daemon._start_media() is False and daemon.media_waits[source][2] == "shard_redirected"  # no process is even begun

    daemon.index = kept.parent if which == "the index" else tmp_path / "plain"
    real = daemon.shard_folder
    if not real.exists():
        real.mkdir(parents=True)
        for name in before:
            (real / name).write_bytes(b"x")
    deleted, unlink = [], type(real).unlink
    with pytest.MonkeyPatch.context() as patch:  # somebody still reads one of them
        patch.setattr(type(real), "unlink", lambda self, **more: (_ for _ in ()).throw(PermissionError(self)))
        daemon._sweep_shards()
    assert daemon.shards_due and {p.name for p in real.iterdir()} == before
    daemon._sweep_shards()
    assert {p.name for p in real.iterdir()} == others and not daemon.shards_due
    lead(real / ours, tmp_path)  # a name of ours that is really something else
    assert temporal.shard_files(real) == {}
    with pytest.raises(temporal.TemporalError):
        temporal.delete_shards(real, ["weights.npy"])
    for digits in (1, 31, 33):
        with pytest.raises(temporal.TemporalError):
            temporal.delete_shards(real, ["b" * 32 + ".npy.tmp." + "c" * digits])


@pytest.fixture
def merging(tour):
    """A daemon that is given answers about a video of which two seconds of five are measured, without any process."""
    census, store = tour
    source, spec = census.sources["tour.mp4"], temporal.temporal_spec()
    daemon = daemon_module.Daemon.__new__(daemon_module.Daemon)
    daemon.media_tries, daemon.media_waits, daemon.suspect = collections.Counter(), {}, lambda sid: None
    daemon._release_worker, daemon.index = lambda result: True, None
    custody = {"generation": [*GEN], "media_rev": census.media_rev, "policy_digest": store.policy_digest, "extractor_spec": media_worker.extractor_spec(),
               "stt_spec": media_worker.stt_spec(), "temporal_spec": spec, "task_start_ms": 2000}

    def publish(seen, census, store):
        daemon.bundle = types.SimpleNamespace(**{**vars(seen), "media_obs": store})
        return True

    daemon._publish_media = publish

    def merge(duration=5000, ok=True, answer=(), replies=({},) * (daemon_module.MEDIA_TRIES + 2), **found):
        """The state after these replies, each of which is `answer` and `found` but for what it says itself."""
        fresh = copy.deepcopy(store)
        measured(fresh, census, 0, 2000, spec=spec, duration_ms=duration, stt_spec=media_worker.video_stt_spec(1, -23))
        daemon.bundle = types.SimpleNamespace(generation=GEN, media_census=census, media_obs=fresh)
        daemon.media_tries.clear(), daemon.media_waits.clear()
        for reply in replies:
            result = types.SimpleNamespace(ok=ok, status="ok" if ok else "failed", error=None, payload={
                "custody": custody, "extractor_spec": custody["extractor_spec"], **dict(answer),
                "results": [{**dict(zip(("source_id", "occurrence_id", "raw_sha256"), source)), "observations": [], **found, **reply}]})
            daemon.media_job = types.SimpleNamespace(done=lambda: True, result=lambda result=result: result), custody, source, daemon_module.Slice(2000)
            daemon._merge_media()
        return daemon.bundle.media_obs.video_temporal_state(source, spec)

    merge.tries = lambda: daemon.media_tries[source, daemon_module.Slice(2000)]
    merge.waits = lambda: daemon._waits(source)
    return merge, custody


def test_only_an_answer_about_exactly_this_part_of_this_file_ever_moves_it_on(merging, monkeypatch):
    merge, custody = merging
    fine = {"status": "ok", "temporal_spec": custody["temporal_spec"], "task_start_ms": 2000, "complete_until_ms": 5000, "complete": True, "duration_ms": 5000,
            "origin_us": -23, "video_stream": 0, "audio_stream": 1, "gaps": [], "stt_rate": RATE, "stt_samples": 80_000,
            "shard": {"start_ms": 2000, "end_ms": 5000, "rows": 3, "sha256": "0" * 64}}
    monkeypatch.setattr(temporal, "load_reference", lambda *a: None), monkeypatch.setattr(temporal, "join_shards", lambda folder, identity, spec, shards, **k: shards)
    monkeypatch.setattr(daemon_module.Daemon, "shard_folder", None)
    done = merge(**fine)
    assert done["complete"] and done["complete_until_ms"] == 5000 and done["gaps"] == []

    where = lambda state: (state["complete_until_ms"], state["complete"], state["gaps"])
    failed, still = {"status": "failed"}, (2000, False, [])
    for other in ({"generation": ["other", 1, 1, "c"]}, {"media_rev": 99}, {"task_start_ms": 0}, {"temporal_spec": "temporal.v1:other"}):
        for found in (failed, fine):
            assert where(merge(answer={"custody": {**custody, **other}}, **found)) == still, other
    for other in ({"source_id": "b.mp4"}, {"occurrence_id": 1}, {"raw_sha256": "9" * 64}):
        assert where(merge(**{**failed, **other})) == where(merge(**{**fine, **other})) == still
    assert where(merge(ok=False, **failed)) == where(merge(answer={"extractor_spec": "media.v0:x"}, **failed)) == still  # it crashed; it is another program
    for status in ("stale_source", "unreadable", "deferred", "network_path", "input_too_large", "shard_redirected", "unavailable"):
        assert where(merge(status=status)) == still, status
    # An answer that is about this part, but leaves some of it out without a word.
    for wrong in ({"task_start_ms": 0}, {"shard": None}, {"shard": {**fine["shard"], "end_ms": 4000, "rows": 2}}, {"gaps": [[0, 5000, "x"]]},
                  {"shard": {**fine["shard"], "start_ms": 3000, "rows": 2}}):
        assert where(merge(**{**fine, **wrong})) == still, wrong

    # Only what was said about this very part counts, and that there was no time says nothing about it.
    foreign, late = {"raw_sha256": "9" * 64}, {"status": "deferred"}
    for replies, tries in (([foreign, {}], 1), ([{}, foreign], 1), ([foreign] * 2, 0), ([late] * 2, 0), ([late, {}, late], 1)):
        assert where(merge(replies=replies, **failed)) == still and merge.tries() == tries, replies
    for reply in (foreign, late):  # nor is it asked for over and over without a pause
        merge(replies=[reply] * 2, **failed)
        assert merge.waits() and merge.tries() == 0
    assert where(merge(replies=[foreign, late, {}, {}], **failed)) == (5000, True, [[2000, 5000, "failed"]])

    assert where(merge(**failed)) == (5000, True, [[2000, 5000, "failed"]])  # what is in the file cannot be read, and it says where it ends
    for status in (*daemon_module.UNMEASURABLE, "decoder_memory_limit"):  # pictures too large for the decoder are too large, as ever
        assert where(merge(status=status)) == (5000, True, [[2000, 5000, "failed"]]) and where(merge(status=status, replies=[{}])) == still, status
    assert daemon_module.UNMEASURABLE == ("failed", "memory_budget_exceeded", "visual_input_too_large")
    assert where(merge(duration=90_000, **failed)) == (32_000, False, [[2000, 32_000, "failed"]])
    assert where(merge(duration=0, **failed)) == still  # how long it is is not known: nobody said that this is the end
    assert where(merge(duration=0, **{**fine, "complete_until_ms": 2000, "duration_ms": 2000, "shard": None})) == (2000, True, [])  # now somebody did


@pytest.fixture
def cinema(tmp_path, monkeypatch):
    """A folder with one video of five seconds, which is measured two seconds at a time, and every request that was made for it."""
    pytest.importorskip("av")
    workers, root, asked, start = tmp_path / "workers", tmp_path / "films", [], WorkerSupervisor.try_start
    put(workers, {"speaking_video.py": """
import types
from atlas import _moonshine, media_worker
_moonshine.find_model = lambda: ("ready", ".")
_moonshine.load = lambda folder: types.SimpleNamespace(transcribe=lambda sound, deadline: "welcome to the harbour")
raise SystemExit(media_worker.main())
"""})
    monkeypatch.setenv("PYTHONPATH", str(workers))
    monkeypatch.setenv(embed.BGE_ONNX_ENV, str(workers / "none"))
    monkeypatch.setenv(nli_worker.MODEL_DIR_ENV, str(workers / "none"))
    monkeypatch.setattr(media_worker, "VIDEO_SLICE_MS", 2000)
    monkeypatch.setattr(WorkerSupervisor, "try_start", lambda self, module, request: asked.extend(request.get("videos", ())) or start(self, module, request))
    put(root, {"readme.md": "# Films\n"})
    movie(root / "tour.mp4", burst(), sound=np.concatenate([quiet(0.5), glide(200, 400, 1.5), quiet(2.0)]), sound_at=0.5)
    return root, asked


def test_a_video_is_measured_part_by_part_over_restarts_and_nothing_of_it_outlives_its_bytes(cinema, monkeypatch):
    root, asked = cinema
    monkeypatch.setenv(_moonshine.SWITCH_ENV, "off")
    folder, starts = root / ".atlas" / temporal.FOLDER, lambda: [t["task_start_ms"] for t in asked if "task_start_ms" in t]
    files = lambda: {p.name for p in folder.iterdir()}
    state = lambda daemon, sid="tour.mp4": (daemon.bundle and daemon.bundle.media_obs.video_temporal_state(
        daemon.bundle.media_census.sources[sid], temporal.temporal_spec()))
    monkeypatch.setattr(daemon_module.Daemon, "_slice_task", lambda self, seen, real=daemon_module.Daemon._slice_task: (
        None if starts() else real(self, seen)))  # one part, then no more
    with running(root) as daemon:
        until(lambda: daemon.bundle and "tour.mp4" in daemon.bundle.media_census.sources and state(daemon), "the first part is measured")
        assert state(daemon)["complete_until_ms"] == 2000 and not state(daemon)["complete"]
        assert daemon.bundle.media_obs.page_progress["tour.mp4"][2] == [0]  # what was once taken for all of it
    monkeypatch.undo()
    monkeypatch.setenv(_moonshine.SWITCH_ENV, "off")
    monkeypatch.setattr(media_worker, "VIDEO_SLICE_MS", 2000)
    start = WorkerSupervisor.try_start
    monkeypatch.setattr(WorkerSupervisor, "try_start", lambda self, module, request: asked.extend(request.get("videos", ())) or start(self, module, request))
    with running(root) as daemon:
        served = read_all(daemon)
        done = state(daemon)
        assert starts() == [0, 2000, 4000] and sum("task_start_ms" not in t for t in asked) == 1  # its keyframes were read once
        assert (done["complete"], done["complete_until_ms"], done["duration_ms"], done["gaps"], done["audio_stream"]) == (True, 5000, 5000, [], 1)
        [shard] = done["shards"]  # joined, and the parts are gone
        source = served.media_census.sources["tour.mp4"]
        until(lambda: files() == {temporal.shard_path(folder, source[:3], temporal.temporal_spec(), 0, 5000).name}, "the files are swept")
        rows = temporal.load_reference(folder, source[:3], temporal.temporal_spec(), shard)
        whole = {"observations": []}
        media_worker.read_video({**asked[-1], "task_start_ms": 0, "slice_ms": 30_000, "shard_dir": None, "context": []}, whole, media_worker.Recognizer(float("inf")))
        assert whole["shard"]["sha256"] == shard["sha256"]  # the same rows as if it had been measured at once
        assert rows["visual_features"][:, temporal.V["raw_motion_peak"]].argmax() == 2 and (rows["flags"][1:4] & temporal.FLAG_ACOUSTIC_VALID).all()
        del rows
        assert served.media_obs.video_stt_state(source)["next_sample"] == 0  # without a model only the transcript is missing

        put(root, {"notes.md": "# Another generation"})
        until(lambda: daemon.bundle.generation != served.generation, "the edit is served")
        read_all(daemon)
        assert starts() == [0, 2000, 4000] and state(daemon) == done
    [name] = files()
    (folder / name).write_bytes(b"cut short")  # found at the next start, and measured again
    (folder / f"{name}.tmp.{'0123abcd' * 4}").write_bytes(b"left by a process that was ended")
    (folder / "mine.npy").write_bytes(b"not ours")
    with running(root) as daemon:
        until(lambda: len(starts()) == 6 and state(daemon)["complete"], "it is measured again")
        read_all(daemon)
        assert starts()[3:] == [0, 2000, 4000] and state(daemon)["shards"] == done["shards"]
        until(lambda: files() == {name, "mine.npy"}, "the leftovers are swept")
        (root / "tour.mp4").unlink()
        put(root, {"notes.md": "# And one more, together with it"})  # so that it goes with the publication of a whole generation
        until(lambda: "tour.mp4" not in daemon.bundle.media_census.sources and files() == {"mine.npy"}, "the withdrawal is served")
        assert not daemon.bundle.media_obs.video_temporal_progress


@pytest.mark.parametrize("noticed", ["when it is compared with", "when it is joined"])
def test_a_shard_that_changed_is_never_built_upon_and_speech_in_a_video_is_transcribed(cinema, monkeypatch, noticed):
    root, asked = cinema
    if noticed == "when it is joined":  # as if the changed rows were too old to be compared with
        request = daemon_module.Daemon._slice_request
        monkeypatch.setattr(daemon_module.Daemon, "_slice_request", lambda self, *a: {**request(self, *a), "context": []})
    monkeypatch.setattr(_moonshine, "find_model", lambda: ("ready", None))
    monkeypatch.setattr(daemon_module, "MEDIA_MODULE", "speaking_video")
    spoiled, merge = [], daemon_module.Daemon._merge_slice

    def spoil(self, seen, result, custody, source, task, found):
        """The file of the first part is changed before it is accepted, and that of the second part right after."""
        path = lambda s: temporal.shard_path(self.shard_folder, source[:3], custody["temporal_spec"], s["start_ms"], s["end_ms"])
        change = lambda p: p.write_bytes(p.read_bytes()[:-1] + b"?")
        if len(spoiled) == 0:
            change(path(found["shard"]))
        merge(self, seen, result, custody, source, task, found)
        state = self.bundle.media_obs.video_temporal_state(source, custody["temporal_spec"])
        spoiled.append((task.task_start_ms, found.get("status"), state["complete_until_ms"] if state else None))
        if len(spoiled) == 3:
            change(path(found["shard"]))

    monkeypatch.setattr(daemon_module.Daemon, "_merge_slice", spoil)
    with running(root) as daemon:
        until(lambda: len(spoiled) == 7, "it is measured in spite of both")
        served = read_all(daemon)
        source, spec = served.media_census.sources["tour.mp4"], temporal.temporal_spec()
        assert spoiled == [(0, "ok", None), (0, "ok", 2000), (2000, "ok", 4000), (4000, "ok" if "joined" in noticed else "shard_invalid", 0), (0, "ok", 2000), (2000, "ok", 4000), (4000, "ok", 5000)]
        store = served.media_obs
        assert store.video_temporal_state(source, spec)["complete"] and store.video_temporal_state(source, spec)["stt_complete"]
        [said] = [r for r in store.observations.values() if r["modality"] == "video_transcript"]
        assert said["text_excerpt"] == "welcome to the harbour" and said["locator"].startswith("video:t=0..") and said["metadata"]["audio_stream"] == 1
        assert said["extractor_spec"] == media_worker.video_stt_spec(1, store.video_entry(source)["origin_us"]) and sum("start_sample" in t for t in asked) == 1
        [found] = ask(daemon, "atlas_map", query="harbour")["media"]["found"]
        assert found["kind"] == "video_transcript" and "harbour" in found["text"] and ask(daemon, "atlas_open", ptr_id=found["ptr_id"])["verified"]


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
