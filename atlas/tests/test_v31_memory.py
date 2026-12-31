"""V3.1: findings that cite text and media alike, kept exactly as long as all they cite. Real daemons and real request lines; what a
worker would have read of media is put in by the writer's own publication, so that nothing depends on models."""
import contextlib
import copy
import dataclasses
import hashlib
import io
import json
import math
import threading
from types import SimpleNamespace

import fitz
import pytest

from atlas import daemon as daemon_module, embed, mcp_living, media_obs, media_worker, nli_worker, temporal, traces, visual_open
from atlas.daemon import Daemon, _own_copy
from atlas.mcp_living import LONGEST_ID, MAP_BUDGET, LivingSession
from atlas.mcp_orient import _reply_text
from atlas.media_obs import MediaObservationStore, media_alive, media_pointer, resolve_endpoint
from atlas.tests.test_media_obs import png, wav
from atlas.tests.test_v2d import pdf, pointers_of, put, running, until
from atlas.traces import Generation, MediaRef, TraceError, TraceStore, UnitRef, endpoint_key

SHOP = {
    "policy.md": "# Refund policy\n\nCustomers receive a full refund within thirty days of purchase.\n",
    "notes.md": "# Shipping\n\nParcels leave the harbour on Mondays.\n",
    "terms.pdf": pdf("Refunds take thirty days.", "Gift cards are final.", "Shops may differ."),
    "chart.png": png(), "talk.wav": wav(), "tour.mp4": b"\0" * 900,
}
STILL = ("--encoder", "hash", "--poll-s", "60")  # nothing but a request makes the daemon look at the folder again
PLACES = {"terms.pdf": ("pdf_page_ocr", "pdf:page=1"), "chart.png": ("image_ocr", "image"), "tour.mp4": ("video_keyframe", "video:t=1.000"),
          "talk.wav": ("audio_transcript", "audio:t=0-24500")}


@pytest.fixture
def shop(tmp_path, monkeypatch):
    for name in (embed.BGE_ONNX_ENV, nli_worker.MODEL_DIR_ENV):
        monkeypatch.setenv(name, str(tmp_path / "none"))
    monkeypatch.delenv(daemon_module.NLI_ENV, raising=False)
    monkeypatch.setattr(Daemon, "_start_media", lambda self: False)
    put(tmp_path / "shop", SHOP)
    return tmp_path / "shop"


@contextlib.contextmanager
def serving(shop):
    with running(shop, *STILL) as daemon:
        until(lambda: daemon.state == "watching" and daemon.bundle, "it is indexed")
        media = {s for s in daemon.stats if media_obs.media_modality(s)}
        until(lambda: daemon.bundle.media_census.sources.keys() >= media and not daemon.media_due, "the media are listed")
        yield daemon


def call(daemon, tool, session="one", rid=1, **arguments):
    line = json.dumps({"jsonrpc": "2.0", "id": rid, "method": "tools/call", "params": {"name": tool, "arguments": arguments}})
    text = _reply_text(LivingSession(daemon, session), line.encode())
    call.size = len(text.encode()) + 1
    return json.loads(json.loads(text)["result"]["content"][0]["text"])


trace = lambda daemon, pointers, kind="note", summary="Thirty days", session="one": call(
    daemon, "atlas_trace", session, kind=kind, pointers=pointers, summary=summary)
opened = lambda daemon, ptr_id, session="one", **more: call(daemon, "atlas_open", session, ptr_id=ptr_id, **more)
notes = lambda daemon, **more: call(daemon, "atlas_map", view="notes", **more)["notes"]
kept = lambda shop: (shop / ".atlas" / "traces.v1.json").read_bytes()
stored = lambda shop: json.loads(kept(shop))["payload"]


def writer(daemon, act):
    """`act` on the thread that alone may publish."""
    return daemon._ask(act).result(40)


def replace_media(daemon, change):
    """Publish a copy of what was read of media, changed by `change(census, store, bundle)`, as a finished job does."""
    def act():
        b = daemon.bundle
        store = _own_copy(b.media_obs)
        change(b.media_census, store, b)
        return daemon._publish_media(b, b.media_census, store)
    assert writer(daemon, act)


def observe(daemon, *sids, text="Quarterly revenue", spec=None, **more):
    """As the worker reads it: made by what is installed now, and with the status of the recognition."""
    def add(census, store, _):
        for sid in sids:
            modality, locator = PLACES[sid]
            spoken = modality == "audio_transcript"
            store.add(census, census.sources[sid], modality=modality, locator=locator, text_excerpt=text,
                      extractor_spec=spec or (media_worker.stt_spec if spoken else media_worker.extractor_spec)(),
                      metadata={**({"start_ms": 0, "end_ms": 24500, "stt_status": "ok"} if spoken else {"ocr_status": "ok", "time_s": 1.0}), **more})
    replace_media(daemon, add)


def forget(daemon, sid):
    replace_media(daemon, lambda census, store, _: store._drop([*store.source_index.get(sid, ())]))


def mptr(daemon, sid, scoped=False):
    locator = PLACES[sid][1]
    return daemon.bundle.media_census.sources[sid].pointer + (f"#{locator}" if scoped and ":" in locator else "")


def state(daemon, shop):
    """Everything a refusal must leave alone."""
    t = daemon.bundle.traces
    return copy.deepcopy((t.logical_tick, t.next_id, [*t._events], t.units, t.sources, t.coaccess_edges, t.agent_notes, t.conflict_trails,
                          t._opened, t._verified, daemon.opens, kept(shop)))


def verdicts(shop):
    """What the file says was found in the pixels of each picture."""
    return {sid: places for sid, (_, _, places) in json.loads((shop / ".atlas" / "media_obs.v1.json").read_bytes())["payload"]["pixel_verdicts"].items()}


def failing(*_args, **_more):
    raise OSError("full")


def edit(daemon, shop, files, *gone):
    before = daemon.bundle
    put(shop, files)
    [(shop / sid).unlink() for sid in gone]
    assert daemon.refresh_now(40)
    return until(lambda: daemon.bundle if daemon.bundle is not before and not daemon.media_due else None, "the change is served")


# --- admission -------------------------------------------------------------------------------------

def test_c01_one_finding_cites_text_and_media_and_shows_both(shop):
    with serving(shop) as daemon:
        observe(daemon, "chart.png")
        text, media = pointers_of(daemon, "policy.md")[0], mptr(daemon, "chart.png")
        assert trace(daemon, [text, media])["status"] == "recorded"
        assert trace(daemon, [text, media], "conflict", "They disagree")["status"] == "recorded"
        [note], [conflict] = notes(daemon), call(daemon, "atlas_map", view="conflicts")["conflicts"]
        for record in (note, conflict):
            assert {p["ptr_id"] for p in record["pointers"]} == {text, media}
            assert {p["locator"].partition(":")[0].partition("#")[0] for p in record["pointers"]} == {"policy.md", "chart.png"}
            assert record["origin_gen_cursor"] == daemon.bundle.cursor
        [saved] = stored(shop)["agent_notes"]
        assert sorted(map(len, saved["units"])) == [4, 5] and stored(shop)["sources"].keys() == {"policy.md"}
        assert notes(daemon, modality="image") == notes(daemon, modality="text") == [note] and not notes(daemon, modality="audio")


def test_c02_text_and_a_page_of_the_same_pdf_are_two_endpoints(shop, monkeypatch):
    with serving(shop) as daemon:
        observe(daemon, "terms.pdf")
        text, page, whole = pointers_of(daemon, "terms.pdf")[1], mptr(daemon, "terms.pdf", True), mptr(daemon, "terms.pdf")
        read, reads, digested = mcp_living.atlas.chunk._read_scanned_file, [], []
        monkeypatch.setattr(mcp_living.atlas.chunk, "_read_scanned_file", lambda *a, **k: reads.append(1) or read(*a, **k))
        monkeypatch.setattr(Daemon, "_digested", lambda self, sid: digested.append(sid))
        assert trace(daemon, [text, page, text], "conflict", "Final or not")["status"] == "recorded"
        assert len(reads) == 1 and not digested  # one file, read once
        assert trace(daemon, [text, page], "dead_end")["status"] == "recorded"
        t = daemon.bundle.traces
        assert sorted(map(len, t.units)) == [4, 5] and [len(u) for u in t.conflict_trails[0]["units"]].count(5) == 1
        assert [*t.sources] == ["terms.pdf"] and t.sources["terms.pdf"][0] == hashlib.sha256(SHOP["terms.pdf"]).hexdigest()
        assert trace(daemon, [page, page], "conflict", "Only one")["error"] == "invalid_unit_count"
        before = state(daemon, shop)  # a PDF without a page can be neither opened nor recorded, whatever was read or opened of it
        assert opened(daemon, page, render=True, allow_uninspected_visual=True)["verified"]
        daemon.opens.clear()
        for refused in (opened(daemon, whole), trace(daemon, [whole]), trace(daemon, [text, whole], "confirmed")):
            assert refused["error"] == "invalid_pointer" and "name one page of a PDF: mptr:...#pdf:page=0" in refused["hint"]
        assert state(daemon, shop) == before


def test_c03_places_in_a_pdf_a_recording_and_a_video_survive_a_restart(shop):
    with serving(shop) as daemon:
        observe(daemon, *PLACES)
        wanted = {sid: mptr(daemon, sid, True) for sid in PLACES}
        assert all(trace(daemon, [ptr_id], summary=f"About {sid}")["status"] == "recorded" for sid, ptr_id in wanted.items())
        assert trace(daemon, [*wanted.values()], "dead_end")["status"] == "recorded"
        before = notes(daemon)
        assert {n["summary"]: n["pointers"][0]["ptr_id"] for n in before} == {f"About {sid}": ptr_id for sid, ptr_id in wanted.items()}
        assert "terms.pdf#pdf:page=1" in {n["pointers"][0]["locator"] for n in before}
    with serving(shop) as daemon:
        assert daemon.sidecars["traces"] == "ok" and notes(daemon) == before
        assert len(daemon.bundle.traces.media_endpoints()) == 8 and not daemon.bundle.traces.sources
        assert {opened(daemon, n["pointers"][0]["ptr_id"])["verified"] for n in before} == {True}


def test_c04_one_bad_endpoint_refuses_the_whole_event_and_changes_no_byte(shop, monkeypatch):
    leaky = {"leaky.md": "# Access\n\npassword = 'hunter2-Correct-Horse-9'\n"}
    put(shop, leaky)
    with serving(shop) as daemon:
        observe(daemon, "chart.png", "terms.pdf")
        text, media, leak = pointers_of(daemon, "policy.md")[0], mptr(daemon, "chart.png"), pointers_of(daemon, "leaky.md")[0]
        assert trace(daemon, [text, media], summary="Before")["status"] == "recorded"
        before, wrote, suspected, real = state(daemon, shop), [], [], Daemon.record_trace
        monkeypatch.setattr(Daemon, "record_trace", lambda self, *a, **k: wrote.append(a) or real(self, *a, **k))
        monkeypatch.setattr(Daemon, "suspect", lambda self, sid: suspected.append(sid))
        sound = daemon.bundle.media_census.sources["talk.wav"].pointer
        for bad, error in (
                ("mptr:" + "0" * 32, "stale_media_pointer"), (media[:-1], "invalid_pointer"), (media + "#image", "invalid_pointer"),
                (media + "#pdf:page=0", "invalid_pointer"), (sound + "#audio:t=9000-10", "invalid_pointer"), (sound + "#audio:t=5-5", "invalid_pointer"),
                (mptr(daemon, "terms.pdf") + "#pdf:page=2", "invalid_pointer"), (sound, "invalid_pointer"), ("policy.md:L1-L3", "invalid_pointer"),
                ("p_000000000000_0", "stale_generation"), (leak, "secret_refused")):
            for pointers in ([text, media, bad], [bad, media, text]):
                got = trace(daemon, pointers)
                assert got["error"] == error and got["hint"], (bad, got)
        assert trace(daemon, [text, media], summary="long " * 100)["error"] == "text_too_long"
        assert trace(daemon, [text, media], summary="key AKIAIOSFODNN7EXAMPLE")["error"] == "secret_refused"
        assert trace(daemon, [], summary="Nothing")["error"] == trace(daemon, [text], "conflict")["error"] == "invalid_unit_count"
        assert len(wrote) == 2 and state(daemon, shop) == before and not suspected


def test_c05_files_that_changed_on_disk_are_refused_before_anything_is_recorded(shop, monkeypatch):
    with serving(shop) as daemon:
        observe(daemon, "chart.png")
        text, media, before = pointers_of(daemon, "policy.md")[0], mptr(daemon, "chart.png"), state(daemon, shop)
        for sid, data, error in (("chart.png", png("tan"), "stale_source"), ("policy.md", "Rewritten.\n", "stale_source"), (
                "chart.png", None, "stale_source"), (".gitignore", "chart.png\n", "stale_source")):
            put(shop, {sid: data}) if data else (shop / sid).unlink()
            got = trace(daemon, [text, media])
            assert got["error"] == error and got["source_id"] in ("chart.png", "policy.md"), got
            put(shop, {sid: SHOP[sid]}) if sid in SHOP else (shop / sid).unlink()
        monkeypatch.setattr(Daemon, "_digested", lambda self, sid: (_ for _ in ()).throw(PermissionError()))
        assert trace(daemon, [text, media])["error"] == "source_unavailable"
        assert state(daemon, shop) == before


def test_c06_media_nobody_read_needs_an_open_of_all_of_it(shop, monkeypatch):
    with serving(shop) as daemon:
        media, page, wrote, real = mptr(daemon, "chart.png"), mptr(daemon, "terms.pdf", True), [], Daemon.record_trace
        monkeypatch.setattr(Daemon, "record_trace", lambda self, *a, **k: wrote.append(a) or real(self, *a, **k))
        text, before = pointers_of(daemon, "policy.md")[0], kept(shop)
        for pointers in ([media], [text, media]):
            refused = trace(daemon, pointers)
            assert refused["error"] == "invalid_pointer" and "Open the media with atlas_open first" in refused["hint"]
        assert opened(daemon, media, "other")["verified"] and trace(daemon, [media])["error"] == "invalid_pointer"
        assert not wrote and kept(shop) == before and not notes(daemon)
        assert opened(daemon, media)["verified"] and trace(daemon, [media])["status"] == "recorded"  # what the hint says to do is enough
        assert [n["pointers"][0]["ptr_id"] for n in notes(daemon)] == [media] == [media_pointer(n["units"][0]) for n in stored(shop)["agent_notes"]]
        before = kept(shop)
        for _ in range(2):  # nothing says what is on the page, opened or not
            place = trace(daemon, [page])
            assert place["error"] == "invalid_pointer" and "opening it does not change that. Retry later" in place["hint"]
            assert opened(daemon, page, render=True, allow_uninspected_visual=True)["verified"]
        assert kept(shop) == before and len(wrote) == 1
        observe(daemon, "terms.pdf")
        assert trace(daemon, [page])["status"] == "recorded"
        assert "chart.png" in {n["pointers"][0]["locator"] for n in notes(daemon)}  # still what it was


def test_a_folder_of_nothing_but_media_keeps_notes_and_an_open_that_earns_nothing_costs_nobody_a_place(shop, monkeypatch):
    for sid in ("policy.md", "notes.md", "terms.pdf"):
        (shop / sid).unlink()
    put(shop, {"scan.pdf": pdf("", "")})
    with serving(shop) as daemon:
        chart, blank = mptr(daemon, "chart.png"), daemon.bundle.media_census.sources["scan.pdf"].pointer + "#pdf:page=0"
        assert opened(daemon, chart)["verified"] and trace(daemon, [chart], summary="Revenue by region")["status"] == "recorded"
        assert [n["summary"] for n in notes(daemon, query="revenue")] == ["Revenue by region"] and notes(daemon, query="nothing", modality="image")
        monkeypatch.setattr(daemon_module, "MAX_BUFFERED_SESSIONS", 1)
        before = copy.deepcopy(daemon.opens)
        assert opened(daemon, blank, "two")["verified"] and opened(daemon, blank)["verified"] and daemon.opens == before
        assert [*before] == ["one"] and trace(daemon, [chart], "confirmed")["status"] == "recorded"


# --- exact confirmation ----------------------------------------------------------------------------

def test_c07_a_confirmation_needs_the_very_pointer_and_not_only_its_file(shop):
    long = "# Ledger\n\n" + "".join(f"Paragraph {n} tells of parcel {n} and of its long way.\n\n" for n in range(400))
    put(shop, {"ledger.md": long})
    with serving(shop) as daemon:
        first, second, *_ = pointers_of(daemon, "ledger.md")
        policy, before = pointers_of(daemon, "policy.md")[0], state(daemon, shop)
        assert opened(daemon, first, scope="unit")["verified"]
        refused = trace(daemon, [second, first, policy], "confirmed")
        assert (refused["error"], refused["unopened"]) == ("unverified", ["ledger.md", "policy.md"])  # sorted, each once
        assert "atlas_open in this session" in refused["hint"]
        assert trace(daemon, [second], "confirmed")["unopened"] == ["ledger.md"] and kept(shop) == before[-1]
        assert opened(daemon, second)["verified"] and opened(daemon, policy)["verified"]
        assert trace(daemon, [second, first, policy], "confirmed")["status"] == "recorded"
        assert [*daemon.bundle.traces.coaccess_edges] == ["ledger.md\0policy.md"]


def test_c08_only_what_was_returned_counts_as_opened(shop, monkeypatch):
    with serving(shop) as daemon:
        pages = pointers_of(daemon, "terms.pdf")
        keys = lambda: {k[1] for k in daemon.opened("one")}
        uid = lambda ptr_id: int(ptr_id.rpartition("_")[2])
        call(daemon, "atlas_map", query="refund"), notes(daemon, query="refund")
        assert opened(daemon, "p_000000000000_0")["error"] and not keys()
        assert opened(daemon, pages[0])["page_nav"]["next_page_ptr_id"] == pages[1] and keys() == {uid(pages[0])}  # named, not returned
        room = len("Refunds take thirty days.\n") + len("Gift cards are final.\n")
        assert len(opened(daemon, pages[0], max_pages=3, max_chars=room)["following_pages"]) == 1
        assert keys() == {uid(p) for p in pages[:2]} and trace(daemon, pages, "confirmed")["unopened"] == ["terms.pdf"]
        assert trace(daemon, pages[:2], "confirmed")["status"] == "recorded"
        used = lambda: copy.deepcopy((daemon.opens, daemon.bundle.traces._opened, daemon.bundle.traces._verified))
        before, note = used(), Daemon.buffer_coaccess
        assert [*map(len, before[0].values())] == [2] and before[1:] == ({"one": {"terms.pdf": None}},) * 2
        for ptr_id in (pages[2], pointers_of(daemon, "policy.md")[0]):
            with monkeypatch.context() as patch:  # the index changes at the last moment, after the writer had its turn
                patch.setattr(daemon, "buffer_coaccess", lambda *a: (note(daemon, *a), patch.setattr(daemon, "current_bundle", lambda wait: None)))
                assert opened(daemon, ptr_id)["error"] == "stale_cursor"
            assert used() == before


def test_c09_opening_media_counts_for_exactly_the_pointer_that_was_opened(shop):
    with serving(shop) as daemon:
        observe(daemon, "terms.pdf", "talk.wav", "chart.png")
        page, talk, part = mptr(daemon, "terms.pdf", True), mptr(daemon, "talk.wav"), mptr(daemon, "talk.wav", True)
        text, chart = pointers_of(daemon, "terms.pdf")[1], mptr(daemon, "chart.png")
        assert opened(daemon, text)["verified"]
        assert trace(daemon, [page, text], "confirmed")["unopened"] == ["terms.pdf"]
        assert opened(daemon, page)["verified"] and trace(daemon, [page, text], "confirmed")["status"] == "recorded"
        assert opened(daemon, talk)["verified"] and trace(daemon, [part], "confirmed")["unopened"] == ["talk.wav"]
        assert trace(daemon, [talk], "confirmed")["status"] == "recorded"
        assert opened(daemon, part)["verified"] and trace(daemon, [part, talk, page], "confirmed")["status"] == "recorded"
        assert trace(daemon, [chart], "confirmed")["unopened"] == ["chart.png"]  # an observation is no opening
        assert not daemon.bundle.traces.coaccess_edges and daemon.bundle.traces.sources.keys() == {"terms.pdf"}


def test_only_openings_of_text_link_files_that_are_used_together(shop):
    with serving(shop) as daemon:
        page, picture = pointers_of(daemon, "terms.pdf")[0], mptr(daemon, "terms.pdf", True)
        look = {"render": True, "allow_uninspected_visual": True}
        assert opened(daemon, page, **look)["verified"] and opened(daemon, picture, **look)["verified"] and opened(daemon, mptr(daemon, "chart.png"))["verified"]
        t = daemon.bundle.traces
        assert not t._opened and not t._verified and [k[0] for k in daemon.opened("one")] == ["chart.png"]  # nor is a picture of a page its text
        assert opened(daemon, pointers_of(daemon, "policy.md")[0])["verified"] and [*t._opened["one"]] == ["policy.md"]
        edit(daemon, shop, {"extra.md": "Gift cards.\n"})
        assert not daemon.bundle.traces.coaccess_edges
        for sid in ("terms.pdf", "policy.md"):  # the text of a PDF is text
            assert opened(daemon, pointers_of(daemon, sid)[0])["verified"]
    assert [*stored(shop)["coaccess_edges"]] == ["policy.md\0terms.pdf"]


@pytest.mark.parametrize("look", [{"render": True, "allow_uninspected_visual": True}, {"verify_semantic": True}], ids=["render", "semantic"])
def test_a_look_at_a_page_through_its_text_pointer_confirms_no_text(shop, look):
    doc = fitz.open(stream=SHOP["terms.pdf"])
    doc[0].insert_link({"kind": fitz.LINK_URI, "from": fitz.Rect(72, 60, 200, 80), "uri": "https://example.org/terms"})
    put(shop, {"terms.pdf": doc.tobytes()})
    with serving(shop) as daemon:
        links = visual_open.pdf_semantic_objects(fitz.open(shop / "terms.pdf")[0])
        replace_media(daemon, lambda census, store, _: store.add(census, census.sources["terms.pdf"], modality="pdf_annot_link", locator="pdf:page=0",
                                                                 extractor_spec=media_worker.extractor_spec(), semantic_objects=links))
        page, policy = pointers_of(daemon, "terms.pdf")[0], pointers_of(daemon, "policy.md")[0]
        assert opened(daemon, policy)["verified"] and opened(daemon, page, **look)["verified"]
        before = state(daemon, shop)
        assert {k[0] for k in daemon.opened("one")} == {"policy.md"}
        refused = trace(daemon, [page, policy], "confirmed")
        assert (refused["error"], refused["unopened"]) == ("unverified", ["terms.pdf"]) and "without render" in refused["hint"]
        assert state(daemon, shop) == before and not daemon.bundle.traces.coaccess_edges
        assert "Refunds" in opened(daemon, page)["text"] and trace(daemon, [page, policy], "confirmed")["status"] == "recorded"
        assert [*daemon.bundle.traces.coaccess_edges] == ["policy.md\0terms.pdf"]


def test_c10_openings_are_kept_within_bounds_by_session_and_generation(shop, monkeypatch):
    with serving(shop) as daemon:
        monkeypatch.setattr(daemon_module, "MAX_VERIFIED_OPENS", 2)
        monkeypatch.setattr(daemon_module, "MAX_BUFFERED_SESSIONS", 2)
        a, b, c = (pointers_of(daemon, sid)[0] for sid in ("policy.md", "notes.md", "terms.pdf"))
        for ptr_id in (a, b, a, c):
            assert opened(daemon, ptr_id)["verified"]
        assert [k[0] for k in daemon.opens["one"]] == ["policy.md", "terms.pdf"]
        for session in ("two", "one", "three"):
            assert opened(daemon, a, session)["verified"]
        assert [*daemon.opens] == ["one", "three"] and trace(daemon, [a], "confirmed", session="two")["error"] == "unverified"
        gen = daemon.bundle.generation
        daemon.credit_open(gen._replace(data_version=gen.data_version + 1), [("x.md", 1, 1, "0" * 64)], "four")
        assert "four" not in daemon.opens and not daemon.opened("four")
        edit(daemon, shop, {"extra.md": "Gift cards.\n"})
        assert daemon.opens == {} and trace(daemon, [pointers_of(daemon, "policy.md")[0]], "confirmed")["unopened"] == ["policy.md"]
    assert (daemon_module.MAX_VERIFIED_OPENS, traces.MAX_VERIFIED_OPENS, traces.MAX_BUFFERED_SESSIONS) == (2, 512, 64)


def test_c11_a_note_is_a_repetition_only_of_one_that_is_still_kept(shop):
    with serving(shop) as daemon:
        observe(daemon, "chart.png", "terms.pdf")
        text, page, chart = pointers_of(daemon, "policy.md")[0], mptr(daemon, "terms.pdf", True), mptr(daemon, "chart.png")
        assert trace(daemon, [text, page])["record_id"] == "n1" and trace(daemon, [text, page], "conflict")["record_id"] == "c2"
        assert opened(daemon, text)["verified"] and trace(daemon, [text], "confirmed")["status"] == trace(daemon, [text], "dead_end")["status"] == "recorded"
        before = state(daemon, shop)
        for pointers, more, record_id in (([page, text, page], {}, "n1"), ([text, page], {"session": "two"}, "n1"), (
                [text, page], {"summary": "  Thirty \n days "}, "n1"), ([page, text], {"kind": "conflict"}, "c2")):
            again = trace(daemon, pointers, **more)
            assert (again["status"], again["record_id"], again["logical_tick"]) == ("duplicate", record_id, before[0])
        assert state(daemon, shop) == before
        assert trace(daemon, [page])["status"] == trace(daemon, [text, chart])["status"] == trace(daemon, [text], summary="Text")["status"] == "recorded"
        assert [n["id"] for n in notes(daemon)] == ["n5", "n4", "n3", "n1"]
        observe(daemon, "terms.pdf", text="Something else")
        assert [n["id"] for n in notes(daemon)] == ["n5", "n4"]
        before = state(daemon, shop)  # what was dropped with the page is no licence to count anything else twice
        assert trace(daemon, [text], summary="Text")["record_id"] == "n5" and trace(daemon, [text, chart])["record_id"] == "n4"
        assert trace(daemon, [text], "confirmed")["status"] == trace(daemon, [text], "dead_end")["status"] == "duplicate" and state(daemon, shop) == before
        observe(daemon, "terms.pdf")  # as it was: what was dropped can be said again
        assert trace(daemon, [page])["record_id"] == "n6" and trace(daemon, [page])["record_id"] == "n6"


def test_a_note_sent_again_after_unrelated_edits_is_kept_once(shop):
    with serving(shop) as daemon:
        policy, first = lambda: pointers_of(daemon, "policy.md")[:1], daemon.bundle.cursor
        assert trace(daemon, pointers_of(daemon, "terms.pdf")[:1], summary="Another finding")["record_id"] == "n1"
        assert trace(daemon, policy())["record_id"] == "n2"
        told = {*policy()}
        for n in range(20):
            edit(daemon, shop, {"log.md": f"# Log\n\nEntry {n}.\n"})
            again = trace(daemon, policy())
            assert (again["status"], again["record_id"]) == ("duplicate", "n2")
            told |= {*policy()}
        assert len(told) == 21 and [(n["id"], n["origin_gen_cursor"]) for n in notes(daemon)] == [("n2", first), ("n1", first)]
        assert [n["id"] for n in stored(shop)["agent_notes"]] == ["n1", "n2"]


def test_a_note_that_made_way_for_others_can_be_recorded_again(shop):
    with serving(shop) as daemon:
        text = pointers_of(daemon, "policy.md")[:1]
        for n in range(traces.MAX_NOTES + 1):
            assert trace(daemon, text, summary=f"Remark {n}")["record_id"] == f"n{n + 1}"
        assert [n["id"] for n in stored(shop)["agent_notes"]] == [f"n{n}" for n in range(2, traces.MAX_NOTES + 2)]
        again = trace(daemon, text, summary="Remark 0")
        assert (again["status"], again["record_id"]) == ("recorded", f"n{traces.MAX_NOTES + 2}")
        assert trace(daemon, text, summary="Remark 0") == {**again, "status": "duplicate"} and notes(daemon)[0]["summary"] == "Remark 0"


@pytest.mark.parametrize("change", [{"ocr_status": "unavailable"}, {"ocr_status": "deferred"}, {"ocr_status": "failed"},
                                    {"ocr_status": "partial", "text": ""}, {"spec": "media.v0:old"}])
def test_what_was_not_read_or_by_something_else_vouches_for_nothing(shop, change):
    spoken = "spec" in change  # a transcript is only kept once there is one
    read = [sid for sid in PLACES if spoken or sid != "talk.wav"]
    with serving(shop) as daemon:
        observe(daemon, *read)
        for sid in read:
            assert trace(daemon, [mptr(daemon, sid, True)], summary=sid)["status"] == "recorded"
        scoped = {sid for sid in read if sid != "chart.png"}  # the picture has no other place than the whole file, which is what it was
        for sid in read:  # what is read by something else does not replace what was, it is kept beside it
            forget(daemon, sid)
        observe(daemon, *read, **change)
        assert {n["summary"] for n in notes(daemon)} == {*read} - scoped == {n["summary"] for n in stored(shop)["agent_notes"]}
        before = state(daemon, shop)
        for sid in read:
            for scope in (True, False):
                assert trace(daemon, [mptr(daemon, sid, scope)], summary="Again")["error"] == "invalid_pointer", (sid, scope)
        assert state(daemon, shop) == before
        observe(daemon, *read, **({**change, "secret_hits": 1}))  # but a secret counts, whoever found it
        assert {trace(daemon, [mptr(daemon, sid, True)])["error"] for sid in read} == {"secret_refused"} and not notes(daemon)
        assert opened(daemon, mptr(daemon, "tour.mp4"))["verified"] and trace(daemon, [mptr(daemon, "tour.mp4")])["error"] == "secret_refused"


def test_records_end_when_something_else_reads_media_from_now_on(shop, monkeypatch):
    with serving(shop) as daemon:
        observe(daemon, *PLACES)
        for sid in PLACES:
            assert trace(daemon, [mptr(daemon, sid, True)], summary=sid)["status"] == "recorded"
        assert trace(daemon, pointers_of(daemon, "policy.md")[:1], summary="Text")["status"] == "recorded"
    monkeypatch.setattr(media_worker, "extractor_spec", lambda: "media.v9:other")
    with serving(shop) as daemon:  # nothing else changed: another version of a library was installed
        assert {n["summary"] for n in notes(daemon)} == {"chart.png", "talk.wav", "Text"}
        monkeypatch.setattr(media_worker, "stt_spec", lambda: "moonshine.v9:other")
        replace_media(daemon, lambda *_: None)
        assert {n["summary"] for n in notes(daemon)} == {"chart.png", "Text"} == {n["summary"] for n in stored(shop)["agent_notes"]}


def test_c12_openings_end_with_the_process_and_records_do_not(shop):
    with serving(shop) as daemon:
        text, chart = pointers_of(daemon, "policy.md")[0], mptr(daemon, "chart.png")  # nothing was read of the picture
        assert opened(daemon, text)["verified"] and opened(daemon, chart)["verified"]
        assert trace(daemon, [text, chart], "confirmed")["status"] == trace(daemon, [chart])["status"] == "recorded"
        cursor, before = daemon.bundle.cursor, notes(daemon)
        assert not {"opens", "opened", "verified"} & stored(shop).keys()
    saved = kept(shop)
    with serving(shop) as daemon:
        assert daemon.bundle.cursor == cursor and mptr(daemon, "chart.png") == chart
        assert notes(daemon) == before and len(daemon.bundle.traces.media_endpoints()) == 2 and daemon.opens == {}
        assert trace(daemon, [text, chart], "confirmed")["unopened"] == ["chart.png", "policy.md"]
        assert trace(daemon, [chart], summary="Another")["error"] == "invalid_pointer"
    assert json.loads(saved)["payload"]["agent_notes"] == stored(shop)["agent_notes"]


# --- invalidation ----------------------------------------------------------------------------------

def test_c13_an_edit_a_withdrawal_and_a_return_each_end_what_cites_the_file(shop):
    with serving(shop) as daemon:
        observe(daemon, "chart.png")
        text, chart, first = pointers_of(daemon, "policy.md")[0], mptr(daemon, "chart.png"), daemon.bundle
        assert opened(daemon, chart)["verified"] and opened(daemon, text)["verified"]
        assert trace(daemon, [text, chart], summary="Both")["status"] == trace(daemon, [text], summary="Text")["status"] == "recorded"
        now = edit(daemon, shop, {"chart.png": png("tan")})
        assert now.generation == first.generation and [n["summary"] for n in notes(daemon)] == ["Text"]  # never cut down to its text
        assert [n["summary"] for n in stored(shop)["agent_notes"]] == ["Text"]
        assert {k[0] for k in daemon.opened("one")} == {"policy.md"} and trace(daemon, [text, chart])["error"] == "stale_media_pointer"
        edit(daemon, shop, {"chart.png": SHOP["chart.png"]})  # the same bytes, in the same life of the file
        assert mptr(daemon, "chart.png") == chart and {k[0] for k in daemon.opened("one")} == {"policy.md"}
        assert trace(daemon, [text, chart], summary="Both")["error"] == "invalid_pointer"  # the opening before the edit is no opening of it
        assert opened(daemon, chart)["verified"] and trace(daemon, [text, chart], summary="Both")["status"] == "recorded"
        edit(daemon, shop, {}, "chart.png")
        assert [n["summary"] for n in notes(daemon)] == ["Text"]
        edit(daemon, shop, {"chart.png": SHOP["chart.png"]})
        assert mptr(daemon, "chart.png") != chart and trace(daemon, [chart])["error"] == "stale_media_pointer"
        assert opened(daemon, mptr(daemon, "chart.png"))["verified"] and trace(daemon, [mptr(daemon, "chart.png")])["status"] == "recorded"
        edit(daemon, shop, {"policy.md": "# Refund policy\n\nRewritten.\n"})  # a new generation: media lives on, the text does not
        assert [n["pointers"][0]["locator"] for n in notes(daemon)] == ["chart.png"]


def test_c14_replacing_what_was_read_ends_what_cites_that_place_only(shop):
    with serving(shop) as daemon:
        observe(daemon, "terms.pdf", "chart.png")
        page, chart = mptr(daemon, "terms.pdf", True), mptr(daemon, "chart.png")
        assert opened(daemon, page)["verified"]
        for ptr_id, name in ((page, "page"), (chart, "chart")):
            assert trace(daemon, [ptr_id], summary=name)["status"] == "recorded"
        assert trace(daemon, [chart, page], "conflict", "Page against picture")["status"] == trace(daemon, [page], "dead_end")["status"] == "recorded"
        served = daemon.bundle
        observe(daemon, "terms.pdf")  # read again with the same result
        assert daemon.bundle.traces is served.traces and len(daemon.opened("one")) == 1
        observe(daemon, "terms.pdf", text="Other words")
        now = daemon.bundle
        assert (now.generation, now.media_census.media_rev) == (served.generation, served.media_census.media_rev)
        assert {n["summary"] for n in notes(daemon)} == {"chart"} and not now.traces.conflict_trails and not now.traces.units
        assert not daemon.opened("one") and len(served.traces.agent_notes) == 2  # whoever still reads the old bundle is not disturbed
        assert {n["summary"] for n in stored(shop)["agent_notes"]} == {"chart"}


def test_c15_shedding_secrets_and_other_rules_end_records_without_a_new_list_of_media(shop, monkeypatch):
    with serving(shop) as daemon:
        observe(daemon, "terms.pdf", "chart.png", "talk.wav")
        page, chart, part = mptr(daemon, "terms.pdf", True), mptr(daemon, "chart.png"), mptr(daemon, "talk.wav", True)
        for ptr_id, name in ((page, "page"), (chart, "chart"), (part, "part")):
            assert trace(daemon, [ptr_id], summary=name)["status"] == "recorded"
        rev, real = daemon.bundle.media_census.media_rev, MediaObservationStore.save

        def shedding(self, index):  # as when it is over its cap: it changes while it is saved
            self._shed()
            real(self, index)

        with monkeypatch.context() as patch:
            patch.setattr(MediaObservationStore, "save", shedding)
            replace_media(daemon, lambda *_: None)
        lost = {PLACES[r["source_id"]] for r in daemon.bundle.media_obs.observations.values()} ^ {PLACES[s] for s in ("terms.pdf", "chart.png", "talk.wav")}
        assert lost == {PLACES["terms.pdf"]} and daemon.bundle.media_census.media_rev == rev
        assert {n["summary"] for n in notes(daemon)} == {"chart", "part"} == {n["summary"] for n in stored(shop)["agent_notes"]}
        replace_media(daemon, lambda census, store, _: store.pixel_verdicts.update({"chart.png": [
            *census.sources["chart.png"][1:3], {"image": "secret"}]}))
        assert {n["summary"] for n in notes(daemon)} == {"part"} and trace(daemon, [chart])["error"] == "secret_refused"
        observe(daemon, "talk.wav", secret_hits=1)  # something was blanked in what was said
        assert not notes(daemon) and trace(daemon, [part])["error"] == trace(daemon, [mptr(daemon, "talk.wav")])["error"] == "secret_refused"
    b = daemon.bundle
    source, census = b.media_census.sources["tour.mp4"], b.media_census
    ref, seen = resolve_endpoint(census, b.media_obs, source.pointer)
    ruled = MediaObservationStore(b.generation, policy_digest="0" * 64)
    assert not seen and media_alive(census, b.media_obs)([*ref]) and not media_alive(census, ruled)([*ref])
    assert ref.observation_digest == media_obs._digest([b.media_obs.policy_digest, *source[:3]]) and media_pointer([*ref]) == source.pointer


def test_c16_what_changes_before_the_writer_accepts_refuses_the_event_whole(shop, monkeypatch):
    with serving(shop) as daemon:
        observe(daemon, "terms.pdf", "chart.png")
        text, page, chart = pointers_of(daemon, "policy.md")[0], mptr(daemon, "terms.pdf", True), mptr(daemon, "chart.png")
        assert trace(daemon, [text, page], summary="Kept until then")["status"] == "recorded"
        assert opened(daemon, text)["verified"] and opened(daemon, chart)["verified"]
        real, after = Daemon.record_trace, []

        def raced(change):
            def recording(self, *args, **more):
                change()
                after.append(state(self, shop))
                return real(self, *args, **more)
            return recording

        def other_manifest():  # the cursor shows only a part of what a generation is known by
            b = daemon.bundle
            daemon.bundle = b._replace(generation=b.generation._replace(manifest_sha256=b.generation.manifest_sha256[:16] + "f" * 48))
            assert daemon.bundle.generation.cursor == b.cursor

        for pointers, kind, change, error, hint in (
                ([text, page], "note", lambda: observe(daemon, "terms.pdf", text="Read anew"), "stale_media_pointer", ""),
                ([text, page], "note", lambda: forget(daemon, "terms.pdf"), "invalid_pointer", "Retry later"),
                ([chart, text], "confirmed", lambda: daemon.opens.clear(), "unverified", "atlas_open"),
                ([chart], "note", lambda: (daemon.opens.clear(), forget(daemon, "chart.png")), "invalid_pointer", "Open the media with atlas_open first"),
                ([text], "note", lambda: daemon.ready.clear(), "stale_generation", "atlas_map again"),
                ([text], "note", lambda: writer(daemon, other_manifest), "stale_generation", "atlas_map again"),
                ([text], "note", lambda: edit(daemon, shop, {"extra.md": "Gift cards.\n"}), "stale_generation", "atlas_map again")):
            served = daemon.bundle
            with monkeypatch.context() as patch:
                patch.setattr(Daemon, "record_trace", raced(change))
                got = trace(daemon, pointers, kind, f"Raced: {error}")
            assert got["error"] == error and got["hint"] and hint in got["hint"] and "detail" not in got and state(daemon, shop) == after.pop(), got
            assert not after
            daemon.ready.set()
            if daemon.bundle.generation != served.generation and daemon.bundle.cursor == served.cursor:
                writer(daemon, lambda: setattr(daemon, "bundle", served))


def test_c17_records_and_media_are_published_together_after_both_are_saved(shop, monkeypatch):
    order, real = [], traces._Sidecar.save

    def saving(self, index):
        real(self, index)
        order.append((type(self).__name__, daemon.bundle))

    with serving(shop) as daemon:
        observe(daemon, "terms.pdf")
        page = mptr(daemon, "terms.pdf", True)
        assert trace(daemon, [page])["status"] == "recorded"
        monkeypatch.setattr(traces._Sidecar, "save", saving)
        served = daemon.bundle
        observe(daemon, "terms.pdf", text="Read anew")
        assert order == [("MediaObservationStore", served), ("TraceStore", served)] and daemon.bundle is not served
        order.clear()
        edit(daemon, shop, {"extra.md": "Gift cards.\n"})
        names = [name for name, _ in order]
        assert names.index("MediaCensus") < names.index("MediaObservationStore") < names.index("TraceStore")
        monkeypatch.setattr(traces._Sidecar, "save", real)

        assert trace(daemon, [page])["status"] == "recorded"
        search, told = mcp_living._recorded, []  # what is told of records is not released once media were replaced under it
        for view in ({"view": "notes"}, {"view": "notes", "query": "gift"}, {"view": "conflicts"}, {}):
            def replaced(*args, **more):
                found = search(*args, **more)
                if not told:
                    told.append(observe(daemon, "chart.png", text=json.dumps(view)))
                return found
            told.clear()
            with monkeypatch.context() as patch:
                patch.setattr(mcp_living, "_recorded", replaced)
                assert call(daemon, "atlas_map", **view)["error"] == "media_changed", view
                assert "error" not in call(daemon, "atlas_map", **view)
        forget(daemon, "terms.pdf")
        assert not daemon.bundle.traces.media_endpoints()
        told.clear()
        with monkeypatch.context() as patch:  # without a record of media there is nothing to take back
            patch.setattr(mcp_living, "_recorded", replaced)
            assert "error" not in call(daemon, "atlas_map", view="notes")


def test_c17_a_secret_that_was_saved_is_never_turned_into_clean_again(shop, monkeypatch):
    def secret(census, store, _):
        store.add(census, census.sources["chart.png"], modality="image_ocr", locator="image", extractor_spec=media_worker.extractor_spec(),
                  text_excerpt="Quarterly revenue", metadata={"ocr_status": "ok", "secret_hits": 1})

    with serving(shop) as daemon:
        observe(daemon, "chart.png", pixels_inspected=True, full_page_inspected=True, secret_hits=0)
        text, chart = pointers_of(daemon, "policy.md")[0], mptr(daemon, "chart.png")
        assert opened(daemon, chart)["verified"] and verdicts(shop) == {"chart.png": {"image": "clean"}}
        assert trace(daemon, [chart], summary="Picture")["status"] == trace(daemon, [text], summary="Text")["status"] == "recorded"
        index, served = {p.name: p.read_bytes() for p in (shop / ".atlas").glob("*.v1.json")}, daemon.bundle
        for owner, name, error in ((TraceStore, "on_corpus_delta", OSError), (MediaObservationStore, "save", AssertionError)):
            with monkeypatch.context() as patch:  # the records cannot be told apart, or media not be saved: nothing is written or served
                patch.setattr(owner, name, failing)
                with pytest.raises(error):
                    replace_media(daemon, secret)
            assert daemon.bundle is served and {p.name: p.read_bytes() for p in (shop / ".atlas").glob("*.v1.json")} == index
        for error in (OSError, RuntimeError):
            with monkeypatch.context() as patch:
                patch.setattr(TraceStore, "save", lambda self, index: (_ for _ in ()).throw(error("full")))
                replace_media(daemon, secret)  # it is saved, so it is served, also without the records on disk
                assert verdicts(shop) == {"chart.png": {"image": "secret"}} and kept(shop) == index["traces.v1.json"]
                assert [n["summary"] for n in notes(daemon)] == ["Text"] and not daemon.opened("one")
                assert trace(daemon, [chart], summary="Again")["error"] == "secret_refused"
        broken = kept(shop)
        assert trace(daemon, [text], summary="Unrelated")["status"] == "recorded"
        observe(daemon, "terms.pdf")
        observe(daemon, "chart.png", pixels_inspected=True, full_page_inspected=True, secret_hits=0)  # nor does a later look that misses it
        assert verdicts(shop)["chart.png"] == {"image": "secret"} and trace(daemon, [text, chart])["error"] == "secret_refused"
        assert [n["summary"] for n in stored(shop)["agent_notes"]] == ["Text", "Unrelated"]
    (shop / ".atlas" / "traces.v1.json").write_bytes(broken)  # as if it had ended right after the failure
    with serving(shop) as daemon:
        assert daemon.sidecars["traces"] == "ok" and [n["summary"] for n in notes(daemon)] == ["Text"]
        assert verdicts(shop)["chart.png"] == {"image": "secret"} and [n["summary"] for n in stored(shop)["agent_notes"]] == ["Text"]


@pytest.mark.parametrize("sid, tool", [("terms.pdf", "atlas_open"), ("talk.wav", "atlas_open"), ("chart.png", "atlas_open"), ("chart.png", "atlas_map")])
def test_what_was_read_is_not_told_once_it_was_replaced(shop, monkeypatch, sid, tool):
    with serving(shop) as daemon:
        observe(daemon, sid, text="zebra crossing one")
        ask = lambda: call(daemon, tool, **({"query": "zebra crossing"} if tool == "atlas_map" else {"ptr_id": mptr(daemon, sid, True)}))
        name = "_media" if tool == "atlas_map" else "_recognized"
        real, rev, left = getattr(mcp_living, name), daemon.bundle.media_census.media_rev, []

        def replaced(*args, **more):
            told = real(*args, **more)
            if left:
                left.pop()()
            return told

        monkeypatch.setattr(mcp_living, name, replaced)
        assert "crossing one" in json.dumps(ask())
        left.append(lambda: observe(daemon, sid, text="zebra crossing two"))
        got = ask()
        assert "crossing one" not in json.dumps(got) and (got.get("error") == "media_changed" if tool == "atlas_open" else "crossing two" in json.dumps(got))
        assert "crossing two" in json.dumps(ask()) and daemon.bundle.media_census.media_rev == rev
        if tool == "atlas_open":  # what is read of another file, more of the same, or read again with the same result, takes nothing back
            more = lambda census, store, _: store.add(census, census.sources[sid], modality=PLACES[sid][0], text_excerpt="zebra crossing three",
                                                      locator=PLACES[sid][1], extractor_spec="another")
            for again in (lambda: observe(daemon, "tour.mp4"), lambda: replace_media(daemon, more), lambda: observe(daemon, sid, text="zebra crossing two")):
                left.append(again)
                assert "crossing two" in json.dumps(ask()) and not left
        else:  # it never comes to rest
            left.extend([lambda: observe(daemon, "tour.mp4")] * mcp_living.MEDIA_LOOKS)
            assert ask()["error"] == "media_changed" and not left


@pytest.mark.parametrize("data", [png() + b"longer", png() + b"2", None], ids=["longer", "as-long", "unchanged"])
def test_records_of_media_are_not_told_before_the_file_is_known_to_be_the_same(shop, monkeypatch, data):
    put(shop, {"chart.png": png() + b"1"})
    with serving(shop) as daemon:
        observe(daemon, "chart.png", "terms.pdf")
        text, chart, page = pointers_of(daemon, "policy.md")[0], mptr(daemon, "chart.png"), mptr(daemon, "terms.pdf", True)
        assert trace(daemon, [text, chart], "conflict", "Picture against text")["status"] == "recorded"
        for ptr_id, name in ((chart, "Picture"), (page, "Page"), (text, "Text")):
            assert trace(daemon, [ptr_id], summary=name)["status"] == "recorded"
    put(shop, {} if data is None else {"chart.png": data})
    real, digest = Daemon._list_media, threading.Event()
    monkeypatch.setattr(Daemon, "_list_media", lambda self, room=0: real(self, room) if digest.is_set() else None)
    told = lambda daemon: (sorted(n["summary"] for n in notes(daemon)), [c["summary"] for c in call(daemon, "atlas_map", view="conflicts")["conflicts"]])
    saved = lambda: sorted(n["summary"] for n in stored(shop)["agent_notes"])
    everything, rest = (["Page", "Picture", "Text"], ["Picture against text"]), (["Page", "Text"], [])
    with running(shop, *STILL) as daemon:
        until(lambda: daemon.state == "watching" and daemon.ready.is_set(), "it is served")
        assert daemon.sidecars["traces"] == daemon.sidecars["media_obs"] == "ok" and "chart.png" not in daemon.media_seen
        overview = call(daemon, "atlas_map")
        assert told(daemon) == rest and (overview["active_notes"], overview["active_conflicts"]) == (2, 0)
        assert saved() == (rest if data == png() + b"longer" else everything)[0]  # of another size: another file. Else nobody knows yet
        digest.set()
        assert daemon.refresh_now(40) and until(lambda: "chart.png" in daemon.media_seen, "it is digested")
        until(lambda: not daemon.media_due, "the list is published")
        assert told(daemon) == (everything if data is None else rest) and saved() == told(daemon)[0]
        if data is None:  # it changes while it is served, and is not digested yet
            digest.clear()
            put(shop, {"chart.png": png() + b"3"})
            assert daemon.refresh_now(40) and told(daemon) == rest and daemon.bundle.media_census.sources["chart.png"].pointer == chart


def test_records_of_media_end_at_a_start_that_finds_what_was_read_lost(shop):
    with serving(shop) as daemon:
        observe(daemon, "terms.pdf", "chart.png")
        cursor, text = daemon.bundle.cursor, pointers_of(daemon, "policy.md")[0]
        for pointers, name in (([mptr(daemon, "terms.pdf", True), text], "Page"), ([mptr(daemon, "chart.png")], "File"), ([text], "Text")):
            assert trace(daemon, pointers, summary=name)["status"] == "recorded"
    (shop / ".atlas" / "media_obs.v1.json").write_bytes(b"damaged")
    with serving(shop) as daemon:  # the index itself has not changed, so there is no step to a new generation
        assert daemon.bundle.cursor == cursor and daemon.sidecars["traces"] == "ok" and daemon.sidecars["media_obs"] == "damaged"
        assert [n["summary"] for n in notes(daemon)] == ["Text", "File"] == [n["summary"] for n in stored(shop)["agent_notes"]][::-1]


def test_sessions_whose_openings_all_ended_take_no_place_from_one_in_use(shop):
    with serving(shop) as daemon:
        text, chart = pointers_of(daemon, "policy.md")[0], mptr(daemon, "chart.png")
        assert opened(daemon, text, "live")["verified"] and opened(daemon, chart, "live")["verified"]
        assert all(opened(daemon, chart, f"media {n}")["verified"] for n in range(traces.MAX_BUFFERED_SESSIONS - 1))
        assert len(daemon.opens) == traces.MAX_BUFFERED_SESSIONS and next(iter(daemon.opens)) == "live"
        replace_media(daemon, lambda census, store, _: store.pixel_verdicts.update({"chart.png": [
            *census.sources["chart.png"][1:3], {"image": "secret"}]}))
        assert [*daemon.opens] == ["live"] and [len(key) for key in daemon.opens["live"]] == [4]
        assert opened(daemon, text, "new")["verified"] and [*daemon.opens] == ["live", "new"]
        assert trace(daemon, [text], "confirmed", session="live")["status"] == "recorded"


def test_records_that_ended_are_not_served_while_a_failure_to_save_them_is_logged(shop, monkeypatch):
    with serving(shop) as daemon:
        chart, looks, real = mptr(daemon, "chart.png"), [], daemon_module.traceback.print_exc
        observe(daemon, "chart.png")
        assert trace(daemon, [chart], summary="Picture")["status"] == "recorded"

        def logging(*args, **more):
            looks.append((verdicts(shop)["chart.png"], notes(daemon), call(daemon, "atlas_map")["active_notes"], daemon._traces_dirty))
            real(*args, **more)

        with monkeypatch.context() as patch:
            patch.setattr(TraceStore, "save", failing)
            patch.setattr(daemon_module.traceback, "print_exc", logging)
            replace_media(daemon, lambda census, store, _: store.pixel_verdicts.update({"chart.png": [
                *census.sources["chart.png"][1:3], {"image": "secret"}]}))
        assert looks == [({"image": "secret"}, [], 0, True)]
        assert [n["summary"] for n in stored(shop)["agent_notes"]] == ["Picture"]  # not saved yet
        observe(daemon, "tour.mp4")  # says nothing of the records, but writes what is owed
        assert not stored(shop)["agent_notes"] and not daemon._traces_dirty


@pytest.mark.parametrize("saves_again", ["media", "generation", "stop"])
def test_a_record_that_ended_unsaved_does_not_return_with_the_old_bytes(shop, monkeypatch, saves_again):
    with serving(shop) as daemon:
        chart = mptr(daemon, "chart.png")
        assert opened(daemon, chart)["verified"] and trace(daemon, [chart], summary="must retire")["status"] == "recorded"
        before = kept(shop)
        with monkeypatch.context() as patch:
            patch.setattr(TraceStore, "save", failing)
            edit(daemon, shop, {"chart.png": png() + b"B"})
            assert not notes(daemon) and kept(shop) == before and daemon._traces_dirty
            if saves_again == "stop":
                edit(daemon, shop, {"chart.png": SHOP["chart.png"]})
                assert not notes(daemon) and kept(shop) == before and daemon._traces_dirty
        if saves_again != "stop":
            edit(daemon, shop, {"chart.png": SHOP["chart.png"]} if saves_again == "media" else {"extra.md": "Gift cards.\n"})
            assert not daemon._traces_dirty and not stored(shop)["agent_notes"]
            put(shop, {"chart.png": SHOP["chart.png"]})
    assert not stored(shop)["agent_notes"] and not daemon.final_flush_error
    with serving(shop) as daemon:
        assert daemon.sidecars["traces"] == "ok" and not notes(daemon) and not stored(shop)["agent_notes"]


@pytest.mark.parametrize("tool, name, asked", [
    ("atlas_map", "_recorded", {"view": "notes"}), ("atlas_map", "_recorded", {"view": "notes", "query": "picture"}),
    ("atlas_map", "_recorded", {"view": "conflicts"}), ("atlas_map", "_recorded", {}),
    ("atlas_map", "_media", {"query": "quarterly revenue"}), ("atlas_open", "_recognized", {})],
    ids=["notes", "notes-query", "conflicts", "overview", "search", "open"])
def test_nothing_is_told_of_media_seen_to_change_meanwhile_though_the_bundle_stays(shop, monkeypatch, tool, name, asked):
    with serving(shop) as daemon:
        observe(daemon, "chart.png")
        text, chart, real, served, left = pointers_of(daemon, "policy.md")[0], mptr(daemon, "chart.png"), getattr(mcp_living, name), [], []
        for kind in ("note", "conflict"):
            assert trace(daemon, [text, chart], kind, "Picture against text")["status"] == "recorded"
        ask = lambda: call(daemon, tool, **asked, **({"ptr_id": chart} if tool == "atlas_open" else {}))

        def meanwhile(*args, **more):
            told = real(*args, **more)
            if left:
                put(shop, left.pop())
                assert daemon.refresh_now(40)
                served.append(daemon.bundle)
            return told

        monkeypatch.setattr(mcp_living, name, meanwhile)
        monkeypatch.setattr(Daemon, "_list_media", lambda self, room=0: None)  # it is not digested yet
        old = daemon.bundle
        left.append({"talk.wav": wav() + b"longer"})  # no such answer cites it
        got = ask()
        assert served.pop() is old and (got.get("error") == "stale_cursor" if name == "_recorded" and not asked else "error" not in got), got
        left.append({"chart.png": png() + b"longer"})
        got = ask()
        assert served == [old] and got["error"] == "stale_cursor" and got["hint"] and "Picture" not in json.dumps(got), got
        if name == "_recorded":
            assert "Picture against text" not in json.dumps(got := ask()) and "error" not in got


@pytest.mark.parametrize("sid, published, cited, error", [
    ("chart.png", "talk.wav", [["chart.png"]], "stale_cursor"), ("tour.mp4", "tour.mp4", [["chart.png"], ["chart.png", "tour.mp4"]], "stale_cursor"),
    ("tour.mp4", "talk.wav", [["chart.png"], ["chart.png", "talk.wav"]], None)], ids=["cited", "cited-at-last", "not-cited"])
def test_a_repeated_search_still_compares_files_with_what_they_were_when_it_began(shop, monkeypatch, sid, published, cited, error):
    with serving(shop) as daemon:
        observe(daemon, "chart.png")
        served, real, looks = daemon.bundle, mcp_living._media, []

        def meanwhile(*args, **more):
            told = real(*args, **more)
            looks.append(sorted(m["source_id"] for m in told["found"]))
            if len(looks) == 1:  # a file is seen to differ, but not digested, and something that was read is published: the search is repeated
                put(shop, {sid: SHOP[sid] + b"longer"})
                assert daemon.refresh_now(40) and daemon.stats[sid][1] == len(SHOP[sid]) + 6
                observe(daemon, published)
            return told

        monkeypatch.setattr(Daemon, "_list_media", lambda self, room=0: None)
        monkeypatch.setattr(mcp_living, "_media", meanwhile)
        got = call(daemon, "atlas_map", query="quarterly revenue")
        assert got.get("error") == error and ("Quarterly" in json.dumps(got)) == (error is None), got
        assert looks == cited and daemon.bundle.media_obs is not served.media_obs and daemon.bundle.media_census is served.media_census


def test_a_read_only_index_tells_no_record_of_a_page_that_it_cannot_vouch_for(shop, monkeypatch):
    before, after = (pdf("Refunds take thirty days.", f"Gift cards are {word}.").ljust(2000, b"\n") for word in ("final", "fluid"))
    assert len(before) == len(after) == 2000 and "fluid" in fitz.open(stream=after)[1].get_text()
    put(shop, {"terms.pdf": before})
    with serving(shop) as daemon:
        observe(daemon, "terms.pdf")
        text, page = pointers_of(daemon, "policy.md")[0], mptr(daemon, "terms.pdf", True)
        assert trace(daemon, [page], summary="Gift cards are final")["status"] == trace(daemon, [text], summary="Text")["status"] == "recorded"
        assert trace(daemon, [text, page], "conflict", "Final or not")["status"] == "recorded"
    put(shop, {"terms.pdf": after})
    saved, real = kept(shop), embed.resolve_living_encoder_spec
    monkeypatch.setattr(embed, "resolve_living_encoder_spec", lambda *a, **k: dataclasses.replace(real(*a, **k), encoder_mode="lexical"))
    with running(shop, *STILL) as daemon:
        until(lambda: daemon.state == "read_only" and daemon.ready.is_set(), "it is served read-only")
        assert daemon.sidecars["traces"] == "ok" and len(daemon.bundle.traces.agent_notes) == 2  # kept, but not told
        overview = call(daemon, "atlas_map")
        assert [n["summary"] for n in notes(daemon)] == ["Text"] == [n["summary"] for n in notes(daemon, query="gift cards final")]
        assert not call(daemon, "atlas_map", view="conflicts")["conflicts"] and (overview["active_notes"], overview["active_conflicts"]) == (1, 0)
        assert opened(daemon, page)["error"] == "stale_source"
    assert json.loads(saved)["payload"]["agent_notes"] == stored(shop)["agent_notes"]


# --- where a record comes from ----------------------------------------------------------------------

def test_c18_a_file_saved_before_origins_were_kept_loads_and_saves_byte_for_byte(shop):
    with serving(shop) as daemon:
        text = pointers_of(daemon, "policy.md")
        assert trace(daemon, text[:1])["status"] == "recorded"
        assert trace(daemon, [text[0], pointers_of(daemon, "notes.md")[0]], "conflict", "Old quarrel")["status"] == "recorded"
        store, index = copy.deepcopy(daemon.bundle.traces), shop / ".atlas"
        origin = daemon.bundle.cursor
    for record in (*store.agent_notes, *store.conflict_trails):
        assert record.pop("origin_gen_cursor") == origin
    legacy = store._encode()
    assert b"origin_gen_cursor" not in legacy
    (index / "traces.v1.json").write_bytes(legacy)
    loaded = TraceStore.load(index, store.generation, policy_digest=store.policy_digest)
    assert loaded.load_status == "ok" and loaded._encode() == legacy
    with serving(shop) as daemon:
        assert daemon.sidecars["traces"] == "ok" and kept(shop) == legacy
        [note], [conflict] = notes(daemon), call(daemon, "atlas_map", view="conflicts")["conflicts"]
        assert note["origin_gen_cursor"] is conflict["origin_gen_cursor"] is None and "origin_gen_cursor" in note
        assert trace(daemon, pointers_of(daemon, "notes.md")[:1], summary="New")["status"] == "recorded"
        assert [n["origin_gen_cursor"] for n in notes(daemon)] == [daemon.bundle.cursor, None]
        assert ["origin_gen_cursor" in n for n in stored(shop)["agent_notes"]] == [False, True]


def test_c19_an_origin_never_moves(shop):
    with serving(shop) as daemon:
        observe(daemon, "chart.png")
        chart, origin = mptr(daemon, "chart.png"), daemon.bundle.cursor
        assert trace(daemon, [pointers_of(daemon, "policy.md")[0], chart])["status"] == "recorded"
        assert trace(daemon, [chart], summary="Picture")["status"] == "recorded"
        origins = lambda: [n["origin_gen_cursor"] for n in notes(daemon)]
        observe(daemon, "talk.wav")
        edit(daemon, shop, {"policy-2026.md": "# New refund policy\n\nA refund takes fourteen days.\n"})
        assert daemon.bundle.cursor != origin and origins() == [origin] * 2
        assert trace(daemon, [chart], summary="Picture")["status"] == "duplicate" and origins() == [origin] * 2
        assert trace(daemon, [chart], summary="Later")["status"] == "recorded" and origins() == [daemon.bundle.cursor, origin, origin]
        later = daemon.bundle.cursor
    with serving(shop) as daemon:
        assert origins() == [later, origin, origin]
        edit(daemon, shop, {"chart.png": png("tan")})  # the picture itself changes: what cites it ends, and its origin with it
        assert not origins() and daemon.bundle.cursor == later
        edit(daemon, shop, {"chart.png": SHOP["chart.png"]})
        assert not origins() and mptr(daemon, "chart.png") == chart
        observe(daemon, "chart.png")
        assert trace(daemon, [chart], summary="Picture")["status"] == "recorded" and origins() == [later]  # a new record, of now


def test_c20_from_its_origin_a_note_leads_to_the_file_that_overrides_it(shop):
    with serving(shop) as daemon:
        assert trace(daemon, pointers_of(daemon, "policy.md")[:1], summary="A refund takes thirty days")["status"] == "recorded"
        edit(daemon, shop, {"policy-2026.md": "# New refund policy\n\nA refund takes fourteen days.\n"})
        edit(daemon, shop, {"notes.md": "# Shipping\n\nParcels leave on Tuesdays.\n"})
        [note] = notes(daemon, query="refund")  # nothing it cites has changed, so it is still told
        assert note["origin_gen_cursor"] != daemon.bundle.cursor
        found = call(daemon, "atlas_changes", since=note["origin_gen_cursor"])
        assert found["history_status"] == "ok" and found["summary"]["added"] == ["policy-2026.md"]
        assert [m["source_id"] for m in found["summary"]["modified"]] == ["notes.md"] and not found["affected_notes"]
        hits = {hit["source_id"]: hit["spans"][0]["ptr_id"] for hit in call(daemon, "atlas_map", query="refund policy")["hits"]}
        [newer] = [hits[sid] for sid in found["summary"]["added"]]
        evidence = opened(daemon, newer)
        assert evidence["verified"] and "fourteen days" in evidence["text"] and evidence["source_id"] == "policy-2026.md"
        assert trace(daemon, [newer, note["pointers"][0]["ptr_id"]], "conflict", "Fourteen days, not thirty")["status"] == "recorded"


# --- finding a note again ----------------------------------------------------------------------------

@pytest.mark.parametrize("test_id, others", [("c21", 20), ("c22", 32), ("c23", 40)])
def test_c21_c22_c23_a_note_in_other_words_comes_first_after_many_unrelated_ones(shop, monkeypatch, test_id, others):
    put(shop, {f"log/{n:02}.md": f"# Entry {n}\n\nThe crane number {n} was oiled.\n" for n in range(others)})
    query = "how long does a customer have to get money back after a purchase"
    with serving(shop) as daemon:
        assert trace(daemon, pointers_of(daemon, "policy.md")[:1], summary="Window is one month")["status"] == "recorded"
        for n in range(others):
            assert trace(daemon, pointers_of(daemon, f"log/{n:02}.md")[:1], summary=f"Crane {n} oiled")["status"] == "recorded"
        assert not mcp_living._words(query, asked=True) & mcp_living._words("Window is one month policy.md")
        served = daemon.bundle
        for k in (1, 8, 20):
            got = call(daemon, "atlas_map", view="notes", query=query, k=k)
            assert got["notes"][0]["summary"] == "Window is one month" and len(got["notes"]) == k and got["totals"] == {"notes": others + 1}
            assert not {"hits", "media", "bridges"} & got.keys() and "text_matched" not in got
        assert daemon.bundle is served
        assert [n["summary"] for n in notes(daemon, k=2)] == [f"Crane {n} oiled" for n in (others - 1, others - 2)]  # without one: the newest
        with monkeypatch.context() as patch:
            patch.setattr(mcp_living, "_search", lambda *a: {"hits": []})
            assert notes(daemon, query=query, k=1)[0]["summary"] != "Window is one month"  # it was the search that found it


@pytest.mark.parametrize("sid", [*PLACES])
def test_a_note_in_other_words_is_found_by_what_was_read_of_the_media_it_cites(shop, monkeypatch, sid):
    put(shop, {f"log/{n:02}.md": f"# Entry {n}\n\nThe crane number {n} was oiled for the customer.\n" for n in range(20)})
    query = "how much turnover did the customer bring in"
    with serving(shop) as daemon:
        observe(daemon, sid, text="turnover per quarter")
        assert trace(daemon, [mptr(daemon, sid, True)], summary="Growth has stalled")["status"] == "recorded"
        for n in range(20):
            assert trace(daemon, pointers_of(daemon, f"log/{n:02}.md")[:1], summary=f"Crane {n} oiled")["status"] == "recorded"
        assert not mcp_living._words(query, asked=True) & mcp_living._words(f"Growth has stalled {sid}")
        searched, real = [], mcp_living._search
        monkeypatch.setattr(mcp_living, "_search", lambda *a: searched.append(1) or real(*a))
        monkeypatch.setattr(Daemon, "_digested", failing)  # no file is read for it
        for k in (1, 20):
            got = call(daemon, "atlas_map", view="notes", query=query, k=k)
            assert got["notes"][0]["summary"] == "Growth has stalled" and got["totals"] == {"notes": 21} and "media" not in got
        assert len(searched) == 2
        kind = mcp_living.modality_of(sid)
        assert [n["summary"] for n in notes(daemon, query=query, modality=kind)] == ["Growth has stalled"]
        forget(daemon, sid)
        assert "Growth has stalled" not in [n["summary"] for n in notes(daemon, query=query, k=1)]


def test_a_found_source_is_worth_two_shared_words_and_ties_have_one_order():
    note = lambda n, summary, *sids: {"id": f"n{n}", "label": "agent_note", "summary": summary, "tick": n, "wall_utc": "", "units": [
        [sid, 1, "0" * 64, "", "0" * 64] for sid in sids]}
    given = [note(1, "x", "a.png"), note(2, "refund", "b.png"), note(3, "refund window days", "b.png"), note(4, "x", "c.png", "a.png"),
             note(5, "refund", "c.png"), note(6, "refund window", "b.png"), note(7, "x", "b.png"), note(8, "refund", "b.png")]
    bundle = SimpleNamespace(traces=SimpleNamespace(agent_notes=given))
    asked = {"view": "notes", "modality": "all", "query": "refund window days"}
    order = [n["id"] for n in mcp_living._recorded(bundle, asked, {"a.png": 1, "c.png": 20})]
    assert order == ["n5", "n3", "n4", "n1", "n6", "n8", "n2", "n7"]  # by L + 2H, then rank, then words, then the newest
    assert [n["id"] for n in mcp_living._recorded(bundle, {**asked, "query": ""})] == [f"n{n}" for n in range(8, 0, -1)]


# --- size and shape -----------------------------------------------------------------------------------

def test_c24_replies_and_the_prompt_stay_within_their_limits(shop):

    put(shop, {f"{'folder-with-a-long-name/' * 4}{n:02}.png": png() + bytes([n]) for n in range(19)})
    with serving(shop) as daemon:
        pointers = [s.pointer for sid, s in daemon.bundle.media_census.sources.items() if sid.startswith("folder")] + [
            pointers_of(daemon, "policy.md")[0]]
        assert all(opened(daemon, p)["verified"] for p in pointers)
        for n in range(8):
            assert trace(daemon, pointers, "conflict" if n % 2 else "note", f"Remark {n} " + "\u00e9" * 280)["status"] == "recorded"
        for more in ({}, {"query": "remark"}, {"k": 20}):
            got = call(daemon, "atlas_map", rid=LONGEST_ID, view="notes", **more)
            assert call.size <= MAP_BUDGET and got["truncated"] and got["totals"] == {"notes": 4} and got["notes"]
            assert all(len(n["pointers"]) + n.get("pointers_omitted", 0) == 20 and n["origin_gen_cursor"] for n in got["notes"])
            assert "error" not in call(daemon, "atlas_map", rid=LONGEST_ID, view="conflicts", **more) and call.size <= MAP_BUDGET
        assert trace(daemon, [*pointers, pointers_of(daemon, "notes.md")[0]])["error"] == "invalid_unit_count"


def test_c25_only_whole_and_valid_endpoints_are_kept_or_loaded(tmp_path, monkeypatch):
    gen, digest = Generation("ab" * 8, 1, 1, "c" * 64), "d" * 64
    census = {"a.md": {"content_sha256": digest, "occurrence_id": 7}, "b.md": {"content_sha256": digest, "occurrence_id": 8}}
    text, media = UnitRef("a.md", 3, 7, digest, digest), MediaRef("a.md", 3, digest, "pdf:page=1", digest)
    assert endpoint_key(text) == text[:4] and endpoint_key(media) == media and MediaRef._fields == (
        "source_id", "occurrence_id", "raw_sha256", "locator", "observation_digest")
    store = TraceStore(gen)
    record = lambda kind, *refs, **more: store.record(kind, refs, gen_cursor=gen.cursor, **{"event_id": repr((kind, refs)), "summary": "s", **more})
    empty = store._encode()
    for bad in (media._replace(locator="pdf:page=x"), media._replace(locator=None), media._replace(observation_digest="0"), media._replace(
            raw_sha256=digest[:16]), media._replace(occurrence_id=-1), media._replace(source_id="a\0b"), media._replace(source_id="")):
        with pytest.raises(TraceError, match="invalid_unit"):
            record("note", text, bad)
    with pytest.raises(TraceError, match="secret_refused"):
        record("note", media._replace(source_id="keys/sk_live_abcdef1234567890.png"))
    with pytest.raises(TraceError, match="invalid_unit_count"):
        record("conflict", media, media)
    assert record("confirmed", text, media._replace(source_id="z.png"), verified_opens=["a.md"])["unopened"] == ["z.png"]
    assert store._encode() == empty
    whole = media._replace(locator="")
    for kind, *refs in (("note", media), ("conflict", text, media, whole), ("access", media, text, whole), ("dead_end", whole)):
        assert record(kind, *refs)["status"] == "recorded"
    assert record("confirmed", text, media, UnitRef("b.md", 1, 8, digest, digest), verified_opens=["a.md", "b.md"])["status"] == "recorded"
    assert [*store.coaccess_edges] == ["a.md\0b.md"] and store.sources.keys() == {"a.md", "b.md"} and all(map(_shape, store.units))
    assert [len(row) - 4 for row in store._doc()["units"]] == [4, 4, 5, 5]  # text first, then media
    store.save(tmp_path)
    good = json.loads((tmp_path / store.FILENAME).read_bytes())["payload"]
    assert TraceStore.load(tmp_path, gen)._encode() == store._encode()

    def reloaded(change):
        doc = copy.deepcopy(good)
        change(doc)
        text = json.dumps(doc, sort_keys=True, separators=(",", ":"))
        (tmp_path / store.FILENAME).write_text(f'{{"payload":{text},"sha256":"{hashlib.sha256(text.encode()).hexdigest()}"}}\n', newline="")
        return TraceStore.load(tmp_path, gen).load_status

    assert reloaded(lambda d: None) == "ok"
    for change in (lambda d: d["agent_notes"][0]["units"][0].append(1), lambda d: d["agent_notes"][0]["units"][0].pop(),
                   lambda d: d["agent_notes"][0]["units"][0].__setitem__(3, "page 1"), lambda d: d["units"][-1].pop(0),
                   lambda d: d["conflict_trails"][0].update(origin_gen_cursor=None), lambda d: d["agent_notes"][0].update(origin_gen_cursor="x")):
        assert reloaded(change) in ("damaged", "invalid_cursor")

    monkeypatch.setattr(traces, "MAX_UNITS", 2)
    twin = copy.deepcopy(store)
    twin._evict(twin.units, 2)  # keys of both kinds have an order
    assert len(twin.units) == 2
    vouched = copy.deepcopy(store)
    assert vouched.on_corpus_delta(gen, census, media_alive=lambda key: key[3] != "")["affected_sources"] == {"c2": ["a.md"]}
    assert len(vouched.agent_notes) == 1 and len(vouched.media_endpoints()) == 2
    report = store.on_corpus_delta(gen, census)  # nobody vouches for media
    assert report["affected_notes"] == ["n1"] and report["affected_conflicts"] == ["c2"] and not store.media_endpoints()
    assert {k[0] for k in store.units} == {"a.md", "b.md"} == store.sources.keys()


def _shape(key):
    return type(key) in (tuple, MediaRef) and len(key) in (4, 5)


def measure(daemon, *shards, duration=40_000, seal="a", lost=(), **more):
    """As if the seconds of these parts of `tour.mp4` had been measured, and nothing could be seen or heard in those that are `lost`."""
    def change(census, store, _):
        spec, source = temporal.temporal_spec(), census.sources["tour.mp4"]
        for start, end in shards:
            rows = temporal.empty_rows(start, end)
            rows["flags"], rows["visual_features"][:, :6] = temporal.FLAG_APPEARANCE_VALID, ord(seal) / 256
            for a, b in lost:
                rows["flags"][(rows["start_ms"] >= a) & (rows["start_ms"] < b)] = temporal.FLAG_GAP
            shard = temporal.save_temporal_shard(daemon.shard_folder, source[:3], spec, rows, start, end)
            store.advance_video_temporal(census, source, **{
                "temporal_spec": spec, "task_start_ms": start, "complete_until_ms": end, "duration_ms": duration, "origin_us": 0, "video_stream": 0,
                "audio_stream": None, "complete": False, "gaps": [[a, b, why] for a, b in lost for why in ("no_audio", "no_video")],
                "stt_spec": "speech.v1:x", "stt_rate": 16_000, "stt_samples": 0, "shard": shard, **more})
    replace_media(daemon, change)


def say(daemon, **said):
    """As if this had been said in `tour.mp4`, whose sound is measured, and all of it was transcribed: `t5000_9000="these words"`."""
    def change(census, store, _):
        source = census.sources["tour.mp4"]
        for at, text in said.items():
            start, end = map(int, at[1:].split("_"))
            store.add(census, source, modality="video_transcript", locator=f"video:t={start}..{end}", extractor_spec=store.spoken_spec(source),
                      text_excerpt=text, metadata={"start_ms": start, "end_ms": end, "stt_status": "ok"})
        store.advance_video_stt(census, source, store.spoken_spec(source), next_sample=640_000, context_sample=None)
    replace_media(daemon, change)


SOUND = {"audio_stream": 1, "stt_samples": 640_000}


def test_a_confirmed_interval_of_a_video_ends_when_what_was_said_in_it_is_withdrawn(shop, monkeypatch):
    monkeypatch.setattr(Daemon, "_sweep_shards", lambda self: None)
    with serving(shop) as daemon:
        measure(daemon, (0, 40_000), stt_spec=media_worker.video_stt_spec(1, 0), **SOUND)
        say(daemon, t5000_9000="welcome to the harbour")
        whole = daemon.bundle.media_census.sources["tour.mp4"].pointer
        spoken, silent = f"{whole}#video:t=4000..10000", f"{whole}#video:t=20000..30000"
        assert [o["text"] for o in opened(daemon, spoken)["observations"]] == ["welcome to the harbour"] and opened(daemon, silent)["verified"]
        assert trace(daemon, [spoken], "confirmed")["status"] == trace(daemon, [silent], "confirmed")["status"] == "recorded"
        places = lambda: {k[3] for k in daemon.bundle.traces.media_endpoints()}
        in_file = lambda: {u[3] for u in stored(shop)["units"] if u[0] == "tour.mp4"}
        assert places() == in_file() == {"video:t=4000..10000", "video:t=20000..30000"}
        replace_media(daemon, lambda census, store, _: store._drop([
            i for i in store.source_index["tour.mp4"] if store.observations[i]["modality"] == "video_transcript"]))
        assert places() == in_file() == {"video:t=20000..30000"}  # the measurements are the same, and so is what stands on them alone
        assert trace(daemon, [spoken], "confirmed")["error"] == "unverified"  # it must be opened anew
        assert opened(daemon, spoken)["observations"] == [] and trace(daemon, [spoken], "confirmed")["status"] == "recorded"


def test_no_pointer_is_given_to_an_interval_in_which_nothing_could_be_seen_or_heard(shop, monkeypatch):
    monkeypatch.setattr(Daemon, "_sweep_shards", lambda self: None)
    with serving(shop) as daemon:
        measure(daemon, (0, 40_000), lost=((0, 15_000), (30_000, 40_000)), stt_spec=media_worker.video_stt_spec(1, 0), **SOUND)
        say(daemon, t0_30000="welcome to the harbour", t32000_40000="farewell sailor")
        whole = daemon.bundle.media_census.sources["tour.mp4"].pointer
        part = lambda a, b: f"{whole}#video:t={a}..{b}"
        assert opened(daemon, part(0, 15_000))["error"] == opened(daemon, part(32_000, 40_000))["error"] == "invalid_pointer"

        def found(query):
            [hit] = [m for m in call(daemon, "atlas_map", query=query, modality="video")["media"]["found"] if m.get("kind") == "video_transcript"]
            return hit
        assert found("harbour")["ptr_id"] == part(15_000, 30_000) and "subwindow_ptr_ids" not in found("harbour")
        assert found("sailor")["ptr_id"] == whole
        about, refused = opened(daemon, part(0, 40_000)), opened(daemon, part(0, 40_000), render=True)
        assert about["subwindow_ptr_ids"] == [part(13_333, 26_666), part(26_666, 40_000)] and refused["subwindow_ptr_ids"] == []
        assert refused["error"] == "visual_interval_too_long" and all(opened(daemon, p)["verified"] for p in about["subwindow_ptr_ids"])
        cut = opened(daemon, part(0, 40_000), max_chars=5)
        assert cut["truncated"] and len(cut["observations"]) == 1 and "next_ptr_id" not in cut  # only what cannot be opened is left


def test_what_another_way_to_transcribe_heard_in_a_video_is_not_told_and_does_not_count_as_complete(shop, monkeypatch):
    monkeypatch.setattr(Daemon, "_sweep_shards", lambda self: None)
    with serving(shop) as daemon:
        measure(daemon, (0, 40_000), stt_spec=media_worker.video_stt_spec(1, 0), **SOUND)
        say(daemon, t5000_9000="welcome to the harbour")
        census, store = daemon.bundle.media_census, daemon.bundle.media_obs
        source = census.sources["tour.mp4"]
        places = source.pointer, f"{source.pointer}#video:t=4000..10000"
        for ptr_id in places:
            about = opened(daemon, ptr_id)
            assert about["transcript_complete"] is True and [o["kind"] for o in about["observations"]] == ["video_transcript"]
        assert len(store.search("harbour", census)) == 1
        monkeypatch.setattr(media_worker, "stt_spec", lambda: "moonshine.v9:other")
        assert daemon.bundle.media_obs is store and store.video_entry(source)["stt_complete"]  # nothing was retired yet
        assert store.search("harbour", census) == []
        for ptr_id in places:
            about = opened(daemon, ptr_id)
            assert about["transcript_complete"] is False and about["observations"] == []


def test_a_pointer_to_a_part_of_a_video_names_only_what_was_measured_and_a_note_on_it_ends_with_that(shop, monkeypatch):
    monkeypatch.setattr(Daemon, "_sweep_shards", lambda self: None)  # the files stay as `measure` left them
    with serving(shop) as daemon:
        whole = daemon.bundle.media_census.sources["tour.mp4"].pointer
        part = lambda a, b: f"{whole}#video:t={a}..{b}"
        b = lambda: daemon.bundle
        found = lambda ptr_id: resolve_endpoint(b().media_census, b().media_obs, ptr_id)
        with pytest.raises(TraceError, match="invalid_pointer"):
            found(part(0, 5000))  # nothing was measured
        measure(daemon, (0, 10_000), (10_000, 20_000))
        ref, scoped = found(part(8000, 12_000))  # over two files
        assert ref.locator == "video:t=8000..12000" and scoped and media_alive(b().media_census, b().media_obs)(ref)
        assert ref.observation_digest != found(part(0, 5000))[0].observation_digest
        for bad in (part(5000, 5000), part(9000, 8000), part(15_000, 20_001), part(0, 40_001), part("00", 1), part("-1", 5), f"{whole}#video:t=1000-2000"):
            with pytest.raises(TraceError, match="invalid_pointer"):
                found(bad)
            assert trace(daemon, [bad])["error"] == "invalid_pointer"
        assert daemon.video_rows(b().media_obs, b().media_census.sources["tour.mp4"], 8000, 12_000).size == 4
        file = next(p for p in daemon.shard_folder.iterdir() if hashlib.sha256(p.read_bytes()).hexdigest()
                    == b().media_obs.span_shards(b().media_census.sources["tour.mp4"], (0, 1000), temporal.temporal_spec())[0])
        good = file.read_bytes()
        file.write_bytes(good[:-1] + bytes([good[-1] ^ 1]))  # it is still named, but is not what was measured
        refused = trace(daemon, [part(8000, 12_000)], summary="Somebody waves")
        assert refused["error"] == "stale_media_pointer" and notes(daemon) == [] and daemon.shards_due
        assert trace(daemon, [part(11_000, 12_000)], "confirmed")["error"] == "unverified"  # this one stands on the other file alone
        file.unlink()
        assert trace(daemon, [part(8000, 12_000)], summary="Somebody waves")["error"] == "stale_media_pointer"
        file.write_bytes(good)
        observe(daemon, "tour.mp4")
        assert found(f"{whole}#video:t=1.000")[0].locator == "video:t=1.000"  # a keyframe is what it was
        assert trace(daemon, [part(8000, 12_000)], "confirmed")["error"] == "unverified"  # it was not opened
        note = trace(daemon, [part(8000, 12_000)], summary="Somebody waves")
        assert note["status"] == "recorded" and [n["summary"] for n in notes(daemon)] == ["Somebody waves"]
        measure(daemon, (20_000, 30_000))  # more of the video changes nothing about this part
        assert found(part(8000, 12_000))[0] == ref and notes(daemon)

        def measured_anew(census, store, _):
            store.video_temporal_progress.pop("tour.mp4")
        replace_media(daemon, measured_anew)
        measure(daemon, (0, 10_000), (10_000, 20_000), seal="b")
        assert found(part(8000, 12_000))[0].observation_digest != ref.observation_digest and not media_alive(b().media_census, b().media_obs)(ref)
        assert notes(daemon) == []

        replace_media(daemon, lambda census, store, _: store.note_secret_pixels(census, census.sources["tour.mp4"], ["video:t=9.000"]))
        with pytest.raises(TraceError, match="secret_refused"):
            found(part(8000, 12_000))
        assert found(part(0, 5000))[1]  # the secret is not in this one
        assert trace(daemon, [part(0, 5000)], summary="Nothing moves")["status"] == "recorded"
        edit(daemon, shop, {"tour.mp4": b"\1" * 900})
        until(lambda: daemon.bundle.media_census.sources["tour.mp4"].pointer != whole, "the edit is seen")
        assert notes(daemon) == [] and trace(daemon, [part(0, 5000)])["error"] in ("stale_media_pointer", "invalid_pointer")


# --- videos that are large, and videos that are asked for by their name -----------------------------
MIB = 1024 * 1024


def sized(path, size):
    with open(path, "ab") as f:
        f.truncate(size)


class Parts(io.FileIO):
    """A file as it is below any buffer, that notes `(where, how much)` of everything asked of it, and does `meanwhile` once at the first."""

    def __init__(self, stream, asked, meanwhile=None):
        super().__init__(stream.fileno(), closefd=False)
        self.asked, self.meanwhile = asked, meanwhile

    def _note(self, size):
        self.asked.append((self.tell(), size))
        if meanwhile := self.meanwhile:
            self.meanwhile = None
            meanwhile()

    def read(self, size=-1):
        self._note(size)
        return super().read(size)

    def readinto(self, buffer):
        self._note(len(buffer))
        return super().readinto(buffer)

    def readall(self):
        self._note(math.inf)
        return super().readall()


def test_a_large_video_is_listed_in_quiet_time_and_opened_without_ever_being_held_whole(shop, monkeypatch):
    listed, now = [], threading.local()
    digested, listing, media_file = Daemon._digested, Daemon._list_media, Daemon.media_file

    def list_media(self, room=0):
        now.room = room
        return listing(self, room)
    monkeypatch.setattr(Daemon, "_list_media", list_media)
    monkeypatch.setattr(Daemon, "_digested", lambda self, sid: listed.append((sid, now.room)) or digested(self, sid))
    for name in ("a.png", "a.wav"):
        sized(shop / name, 64 * MIB + 1)
    sized(shop / "a-large.mp4", 64 * MIB + 1), sized(shop / "b-largest.mp4", 512 * MIB), sized(shop / "c-larger.mp4", 512 * MIB + 1)
    with running(shop, *STILL) as daemon:
        until(lambda: daemon.state == "watching" and daemon.bundle, "it is indexed")  # a check that finds no change is followed by quiet time
        until(lambda: daemon.wake.set() or {"a-large.mp4", "b-largest.mp4"} <= daemon.bundle.media_census.sources.keys(), "they are listed")
        census = daemon.bundle.media_census
        assert census.sources.keys() == {"terms.pdf", "chart.png", "talk.wav", "tour.mp4", "a-large.mp4", "b-largest.mp4"}
        assert [census.sources[s].byte_len for s in ("a-large.mp4", "b-largest.mp4")] == [64 * MIB + 1, 512 * MIB]
        inline = [sid for sid, room in listed if room]
        assert {"chart.png", "talk.wav", "tour.mp4"} <= {*inline} and not {"a-large.mp4", "b-largest.mp4"} & {*inline}  # the small ones did not wait
        assert {sid for sid, room in listed if not room} >= {"a-large.mp4", "b-largest.mp4"} and not {"a.png", "a.wav", "c-larger.mp4"} & {s for s, _ in listed}

        asked = []

        @contextlib.contextmanager
        def noted(self, sid):
            with media_file(self, sid) as (stream, size):
                yield io.BufferedReader(Parts(stream, asked)), size
        pointers = {sid: source.pointer for sid, source in census.sources.items()}
        with monkeypatch.context() as patch:
            patch.setattr(Daemon, "media_file", noted)
            patch.setattr(visual_open, "visual_slot", lambda: pytest.fail("it was read whole"))  # as everything is that is held whole
            for sid in ("tour.mp4", "a-large.mp4", "b-largest.mp4"):
                asked.clear()
                assert opened(daemon, pointers[sid])["verified"] is True
                assert max(much for _, much in asked) <= MIB and sum(much for _, much in asked) == census.sources[sid].byte_len
        credited = []
        monkeypatch.setattr(Daemon, "credit_open", lambda self, *args: credited.append(args))
        monkeypatch.setattr(Daemon, "suspect", lambda self, sid: None)
        for sid, change, error in (("a-large.mp4", lambda f: f.write(b"\1"), "stale_source"), ("a-large.mp4", lambda f: f.truncate(64 * MIB + 2), "stale_source"),
                                   ("a-large.mp4", lambda f: f.truncate(64 * MIB), "stale_source"), ("b-largest.mp4", lambda f: f.truncate(512 * MIB + 1), "visual_video_too_large")):
            with open(shop / sid, "r+b") as f:
                change(f)
            refused = opened(daemon, pointers[sid])
            assert refused["error"] == error and not {"verified", "observations"} & refused.keys() and not credited, refused
        assert "512 MiB" in refused["hint"] and "cannot help" in refused["hint"] and "detail" not in refused
    [path.unlink() for path in shop.iterdir() if path.is_file() and path.stat().st_size > 60 * MIB]  # pytest would keep them


@pytest.mark.parametrize("change", [lambda f: f.write(b"\0"), lambda f: f.truncate(400)])
def test_a_video_that_changes_while_it_is_checked_is_never_verified(shop, monkeypatch, change):
    with serving(shop) as daemon:
        media_file, pointer = Daemon.media_file, mptr(daemon, "tour.mp4")

        @contextlib.contextmanager
        def changing(self, sid):
            with media_file(self, sid) as (stream, size):
                with open(shop / sid, "ab") as f:
                    change(f)
                yield stream, size
        monkeypatch.setattr(Daemon, "media_file", changing)
        assert opened(daemon, pointer)["error"] == "stale_source"


def replaced(path, data):
    """Another file of the same size in its place, though it is open."""
    path.rename(path.with_name("aside.bin"))
    path.write_bytes(data)


@pytest.mark.parametrize("change, error", [(None, None), (lambda path, data: sized(path, len(data) + MIB), "stale_source"),
                                           (lambda path, data: sized(path, len(data) - 1), "stale_source"), (replaced, "stale_source")])
def test_nothing_beyond_what_was_admitted_is_read_below_the_buffer_of_a_file(tmp_path, change, error):
    path, data = tmp_path / "clip.mp4", bytes(range(251)) * ((MIB + 12_345) // 251 + 1)
    path.write_bytes(data := data[:MIB + 12_345])
    asked, meanwhile = [], change and (lambda: change(path, data))
    with daemon_module._open_without_blocking(path) as stream:
        opened_as = io.BufferedReader(Parts(stream, asked, meanwhile))
        if error:
            with pytest.raises(visual_open.VisualOpenError, match=error):
                visual_open.stream_digest(opened_as, len(data), path)
        else:
            assert visual_open.stream_digest(opened_as, len(data), path) == hashlib.sha256(data).hexdigest()
    assert asked[:2] == [(0, MIB), (MIB, 12_345)] and all(at + much <= len(data) for at, much in asked)


@pytest.mark.parametrize("listing", [False, True])
def test_a_video_that_is_replaced_by_the_same_bytes_while_it_is_checked_is_never_verified_nor_listed(shop, monkeypatch, listing):
    with serving(shop) as daemon:
        media_file, pointer, data = Daemon.media_file, mptr(daemon, "tour.mp4"), (shop / "tour.mp4").read_bytes()

        @contextlib.contextmanager
        def swapped(self, sid):
            with media_file(self, sid) as (stream, size):
                yield io.BufferedReader(Parts(stream, [], lambda: replaced(shop / sid, data))), size
        monkeypatch.setattr(Daemon, "suspect", lambda self, sid: None)
        monkeypatch.setattr(Daemon, "media_file", swapped)
        if listing:
            with pytest.raises(visual_open.VisualOpenError, match="stale_source"):
                daemon._digested("tour.mp4")
        else:
            assert opened(daemon, pointer)["error"] == "stale_source"


def measured_as(daemon, sids, *, moving=True, seconds=40):
    """As if `seconds` of each of these videos had been measured, in which something moves, or of which only the look is known."""
    def change(census, store, _):
        spec = temporal.temporal_spec()
        for sid in sids:
            source, rows = census.sources[sid], temporal.empty_rows(0, seconds * 1000)
            rows["flags"], rows["visual_features"][:, :6] = temporal.FLAG_APPEARANCE_VALID, 0.5
            if moving:
                rows["flags"] |= temporal.FLAG_MOTION_VALID
                rows["visual_features"][:, 6:9] = 0.1
            store.advance_video_temporal(census, source, temporal_spec=spec, task_start_ms=0, complete_until_ms=seconds * 1000, duration_ms=seconds * 1000,
                                         origin_us=0, video_stream=0, audio_stream=None, complete=True, gaps=[], stt_spec="speech.v1:x", stt_rate=16_000,
                                         stt_samples=0, shard=temporal.save_temporal_shard(daemon.shard_folder, source[:3], spec, rows, 0, seconds * 1000))
    replace_media(daemon, change)


def recognized_in(daemon, sids, text, count=12):
    def add(census, store, _):
        for sid in sids:
            for n in range(count):
                store.add(census, census.sources[sid], modality="video_keyframe", locator=f"video:t={n}.500", text_excerpt=f"{text} {n}",
                          extractor_spec=media_worker.extractor_spec(), metadata={"ocr_status": "ok", "time_s": n + 0.5})
    replace_media(daemon, add)


found_by = lambda daemon, query, modality="video", **more: call(daemon, "atlas_map", query=query, modality=modality, **more)["media"]["found"]
timed = lambda item: traces.video_span(item["ptr_id"].partition("#")[2])


@pytest.fixture
def reel(shop, monkeypatch):
    """Nine videos called almost alike, all measured, and all of them showing the names of all of them again and again."""
    monkeypatch.setattr(Daemon, "_sweep_shards", lambda self: None)
    names = [f"takes/clip-{n}.mp4" for n in range(9)]
    put(shop, {name: name.encode() * 50 for name in names})
    with serving(shop) as daemon:
        measured_as(daemon, names)
        recognized_in(daemon, names, " ".join(name.rpartition("/")[2] for name in names))
        yield daemon, names


def test_a_video_that_is_asked_for_by_its_name_always_leads_to_a_part_of_it_that_can_be_opened(reel, monkeypatch):
    daemon, names = reel
    monkeypatch.setattr(mcp_living, "MAX_SEARCHED_ROWS", 40)  # seconds: one of them is all that fits into a search
    ways = {"by its file name": lambda sid: sid.rpartition("/")[2], "by its id": lambda sid: f"  {sid} "}

    def leads(sid, query, k):
        first = found_by(daemon, query, k=k)[0]
        return first["source_id"] == sid and timed(first) is not None and first.get("open_hint") == "render=true"
    for asked in ways.values():
        kept = 0
        for sid in names:  # the first of them all, the second, ..., the last
            for k in (1, 2, 4, 8):
                answer = call(daemon, "atlas_map", query=asked(sid), modality="video", k=k)
                found = answer["media"]["found"]
                assert leads(sid, asked(sid), k) and {m["source_id"] for m in found} == {sid} and len(found) == k and answer["media"]["files"] == {"video": 10}
                assert len({m["ptr_id"] for m in found}) == k and "Not all" not in answer["media"].get("note", "")
                about = opened(daemon, found[0]["ptr_id"])
                kept += about["verified"] is True and about["source_id"] == sid and (about["start_ms"], about["end_ms"]) == timed(found[0])
        assert kept == 36
    monkeypatch.setattr(mcp_living, "_named_video", lambda *a: None)  # it is the name that does it
    assert sum(leads(sid, ways["by its file name"](sid), k) for sid in names for k in (1, 2, 4, 8)) < 36


def test_only_the_exact_name_of_one_video_narrows_a_search(reel, shop, monkeypatch):
    daemon, names = reel
    edit(daemon, shop, {"other/clip-3.mp4": b"another" * 9, "clip-4.mp4": b"at the top" * 9})
    named = lambda query, modality="video": mcp_living._named_video(daemon.bundle.media_census, {"query": query, "modality": modality})
    assert named("clip-5.mp4") == named(" takes/clip-5.mp4\n") == "takes/clip-5.mp4"
    assert named("clip-4.mp4") == "clip-4.mp4" and named("takes/clip-4.mp4") == "takes/clip-4.mp4"  # an id goes before a file name
    others = [("clip-3.mp4", "video"), ("Clip-5.mp4", "video"), ("elsewhere/clip-5.mp4", "video"), ("lip-5.mp4", "video"), ("clip-5", "video"), ("akes/clip-5.mp4", "video"),
              ("what happens in clip-5.mp4", "video"), (r"takes\clip-5.mp4", "video"), ("./takes/clip-5.mp4", "video"), ("", "video"), ("clip-5.mp4", "all"),
              ("chart.png", "video"), ("chart.png", "image"), ("talk.wav", "audio")]
    answers = lambda: [call(daemon, "atlas_map", query=query, modality=modality, k=4) for query, modality in others]
    assert not any(named(*other) for other in others)
    before = answers()
    with monkeypatch.context() as patch:
        patch.setattr(mcp_living, "_named_video", lambda *a: None)
        assert answers() == before


def test_words_in_the_name_of_a_video_ask_for_nothing_to_be_measured(shop, monkeypatch):
    put(shop, {"rapid-motion left.mp4": b"rapid" * 50})
    with serving(shop) as daemon:
        measured_as(daemon, ["rapid-motion left.mp4"])
        looked = []
        monkeypatch.setattr(Daemon, "look_closer", lambda self, *args: looked.append(args) or ({}, "unavailable"))
        found = found_by(daemon, "rapid-motion left.mp4")
        assert timed(found[0]) and {m["refinement"] for m in found if "refinement" in m} == {"coarse"} and not looked
        assert found_by(daemon, "rapid motion on the left")[0]["refinement"] == "unavailable" and looked


@pytest.mark.parametrize("k", [1, 2, 8])
def test_a_named_video_of_which_nothing_was_measured_is_told_as_a_whole_and_no_time_is_made_up(shop, monkeypatch, k):
    monkeypatch.setattr(Daemon, "_sweep_shards", lambda self: None)
    with serving(shop) as daemon:
        whole = mptr(daemon, "tour.mp4")
        assert [m["ptr_id"] for m in found_by(daemon, "tour.mp4", k=k)] == [whole]
        recognized_in(daemon, ["tour.mp4"], "tour.mp4")
        found = found_by(daemon, "tour.mp4", k=k)
        assert found[0]["ptr_id"] == whole and len(found) == k and not any(map(timed, found)) and opened(daemon, whole)["verified"]
        measured_as(daemon, ["tour.mp4"], moving=False)  # nothing is known but how it looks: that is no reason to name no part of it
        first = found_by(daemon, "tour.mp4", k=k)[0]
        assert timed(first) and opened(daemon, first["ptr_id"])["verified"] is True
        monkeypatch.setattr(temporal, "temporal_spec", lambda: "temporal.v1:other")  # these are other measurements
        found = found_by(daemon, "tour.mp4", k=k)
        assert found[0]["ptr_id"] == whole and not any(map(timed, found)) and opened(daemon, first["ptr_id"])["error"] == "invalid_pointer"


def test_a_named_video_never_leads_to_measurements_or_bytes_that_are_not_current(shop, monkeypatch):
    monkeypatch.setattr(Daemon, "_sweep_shards", lambda self: None)
    with serving(shop) as daemon:
        measured_as(daemon, ["tour.mp4"])
        old = found_by(daemon, "tour.mp4", k=1)[0]["ptr_id"]
        [file] = daemon.shard_folder.iterdir()
        good = file.read_bytes()
        file.write_bytes(good[:-1] + bytes([good[-1] ^ 1]))
        assert found_by(daemon, "tour.mp4", k=1)[0]["ptr_id"] == mptr(daemon, "tour.mp4")  # as a whole, for its measurements are damaged
        file.write_bytes(good)
        assert found_by(daemon, "tour.mp4", k=1)[0]["ptr_id"] == old
        raw = (shop / "tour.mp4").read_bytes()
        edit(daemon, shop, {}, "tour.mp4")
        assert not call(daemon, "atlas_map", query="tour.mp4", modality="video").get("media", {}).get("found")
        edit(daemon, shop, {"tour.mp4": raw})  # the same bytes in another life
        until(lambda: "tour.mp4" in daemon.bundle.media_census.sources, "it is back")
        assert found_by(daemon, "tour.mp4", k=1)[0]["ptr_id"] == mptr(daemon, "tour.mp4") != old.partition("#")[0]
        for render in (False, True):
            refused = opened(daemon, old, render=render)
            assert refused["error"] == "stale_media_pointer" and "mptr:" not in json.dumps(refused)


def test_the_first_part_of_a_named_video_is_one_that_may_be_shown_if_there_is_any(shop, monkeypatch):
    monkeypatch.setattr(Daemon, "_sweep_shards", lambda self: None)
    monkeypatch.setattr(Daemon, "_keep_secrets", lambda self: None)  # what is remembered here is known in memory alone
    monkeypatch.setattr(Daemon, "_read_video", lambda *a, **k: pytest.fail("nothing is read for it"))
    put(shop, {".env.mp4": b"secret by name" * 9})
    with serving(shop) as daemon:
        assert mcp_living._named_video(daemon.bundle.media_census, {"query": ".env.mp4", "modality": "video"}) is None
        assert ".env" not in json.dumps(call(daemon, "atlas_map", query=".env.mp4", modality="video").get("media", {}))
        measured_as(daemon, ["tour.mp4"])
        source = daemon.bundle.media_census.sources["tour.mp4"]
        best = timed(found_by(daemon, "tour.mp4", k=1)[0])
        note = lambda *moments: replace_media(daemon, lambda census, store, _: store.note_secret_pixels(
            census, census.sources["tour.mp4"], [traces.video_at(ms) for ms in moments]))
        for remember in (lambda ms: daemon.remember_secrets(source, [ms]), note):  # known in memory alone; written down
            remember(best[0] + 1)
            for k in (1, 8):
                found = found_by(daemon, "tour.mp4", k=k)
                assert found[0]["open_hint"] == "render=true" and not timed(found[0])[0] <= best[0] + 1 < timed(found[0])[1]
                assert all("open_hint" not in m and m["pixels"] == "withheld" for m in found if timed(m) and timed(m)[0] <= best[0] + 1 < timed(m)[1])
            refused = opened(daemon, f"{source.pointer}#video:t={best[0]}..{best[1]}", render=True, allow_uninspected_visual=True)
            assert refused["error"] == "secret_refused" and "mptr:" not in json.dumps(refused)
            daemon.secret_moments.clear()

        media = mcp_living._media

        def meanwhile(*args, **more):  # one is seen in it after it was chosen, and before the answer is let go
            told = media(*args, **more)
            assert told["found"][0]["open_hint"] == "render=true"
            daemon.remember_secrets(source, [timed(told["found"][0])[0]])
            return told
        with monkeypatch.context() as patch:
            patch.setattr(mcp_living, "_media", meanwhile)
            [item] = found_by(daemon, "tour.mp4", k=1)
            assert "open_hint" not in item and item["pixels"] == "withheld"
        note(*range(500, 40_000, 1000))  # there is none
        found = found_by(daemon, "tour.mp4", k=8)
        assert timed(found[0]) and not any("open_hint" in m for m in found)
        for ptr_id in (source.pointer, f"{source.pointer}#video:t=0..40000", f"{source.pointer}#video:t=0..5000", f"{source.pointer}#video:t=0.500"):
            refused = opened(daemon, ptr_id, render=True, allow_uninspected_visual=True)
            assert refused["error"] in ("visual_unsupported_type", "visual_interval_too_long", "secret_refused") and "mptr:" not in json.dumps(refused)
            assert refused.get("subwindow_ptr_ids", []) == []


def test_what_was_said_where_a_secret_is_written_down_leads_to_no_picture(shop, monkeypatch):
    monkeypatch.setattr(Daemon, "_sweep_shards", lambda self: None)
    with serving(shop) as daemon:
        measured_as(daemon, ["tour.mp4"])
        source = daemon.bundle.media_census.sources["tour.mp4"]
        replace_media(daemon, lambda census, store, _: store.add(
            census, source, modality="video_transcript", locator="video:t=0..25000", text_excerpt="the harbour", extractor_spec=store.spoken_spec(source),
            metadata={"start_ms": 0, "end_ms": 25_000}))
        said = lambda: next(m for m in found_by(daemon, "harbour") if m.get("kind") == "video_transcript")
        before = said()
        assert before["open_hint"] == "render=true" and before["pixels"] == "uninspected"
        replace_media(daemon, lambda census, store, _: store.note_secret_pixels(census, source, [traces.video_at(timed(before)[0] + 500)]))
        after = said()
        assert not daemon.secret_moments  # it is known in no memory, only from what is written down
        assert after["ptr_id"] == before["ptr_id"] and after["pixels"] == "withheld" and "open_hint" not in after


@pytest.mark.parametrize("written_down", [False, True])
def test_a_secret_at_one_moment_of_a_short_video_does_not_withhold_the_rest_of_it(shop, monkeypatch, written_down):
    monkeypatch.setattr(Daemon, "_sweep_shards", lambda self: None)
    monkeypatch.setattr(Daemon, "_keep_secrets", lambda self: None)
    with serving(shop) as daemon:
        measured_as(daemon, ["tour.mp4"], moving=False, seconds=15)
        source = daemon.bundle.media_census.sources["tour.mp4"]

        def remember(*moments):
            if written_down:
                replace_media(daemon, lambda census, store, _: store.note_secret_pixels(census, source, map(traces.video_at, moments)))
            else:
                daemon.remember_secrets(source, moments)

        def first():
            [item] = found_by(daemon, "tour.mp4", k=1)
            if clean := item.get("open_hint") == "render=true":
                assert opened(daemon, item["ptr_id"])["verified"] is True and item.get("pixels") != "withheld"
            return timed(item), clean
        assert first() == ((0, 15_000), True)
        remember(1000)
        assert first() == ((5000, 15_000), True)
        remember(8000)
        assert first() == ((10_000, 15_000), True)
        remember(14_500)
        assert first() == ((2000, 7000), True)  # not where the others would begin
        remember(4500)
        assert first() == ((9000, 14_000), True)
        remember(11_500)
        assert first() == ((2000, 3000), True)  # one second is still better than none
        with monkeypatch.context() as patch:
            patch.setattr(mcp_living, "MAX_BARRED_ROWS", 2)
            assert first() == ((0, 15_000), False)
        remember(*range(500, 15_000, 1000))
        assert first() == ((0, 15_000), False)


@pytest.mark.parametrize("budget", [3600, 15])
def test_a_clean_part_of_a_video_is_found_however_late_the_first_measured_second_is(shop, monkeypatch, budget):
    monkeypatch.setattr(Daemon, "_sweep_shards", lambda self: None)
    monkeypatch.setattr(Daemon, "_keep_secrets", lambda self: None)
    monkeypatch.setattr(mcp_living, "MAX_BARRED_ROWS", budget)  # not one second of it is spent where nothing was measured
    with serving(shop) as daemon:
        def measured(census, store, _):
            source, spec, rows = census.sources["tour.mp4"], temporal.temporal_spec(), temporal.empty_rows(0, 3_615_000)
            rows["flags"][:3600] = temporal.FLAG_GAP
            rows["flags"][3600:], rows["visual_features"][3600:, :6] = temporal.FLAG_APPEARANCE_VALID, 0.5
            store.advance_video_temporal(census, source, temporal_spec=spec, task_start_ms=0, complete_until_ms=3_615_000, duration_ms=3_615_000, origin_us=0,
                                         video_stream=0, audio_stream=None, complete=True, gaps=[[0, 3_600_000, "no_video"]], stt_spec="speech.v1:x",
                                         stt_rate=16_000, stt_samples=0, shard=temporal.save_temporal_shard(daemon.shard_folder, source[:3], spec, rows, 0, 3_615_000))
            store.note_secret_pixels(census, source, [traces.video_at(3_601_000)])
        replace_media(daemon, measured)
        [item] = found_by(daemon, "tour.mp4", k=1)
        assert timed(item) == (3_605_000, 3_615_000) and item["open_hint"] == "render=true" and "pixels" not in item
        assert opened(daemon, item["ptr_id"])["verified"] is True
