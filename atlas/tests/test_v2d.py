"""V2d: what is around a passage, several pages at once, pages without text, a search model that is loaded ahead, PDFs with a text
copy, media that did not fit, changes that can be acted on, printed guides, and embedding models that are never looked for on another computer."""
import builtins
import contextlib
import copy
import hashlib
import io
import json
import os
import random
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import fitz
import pytest

from atlas import _moonshine, _scope_open, connect, daemon as daemon_module, embed, entrypoint, mcp_living, nli_worker, ram_guard
from atlas.daemon import Daemon
from atlas.embed import HashingEncoder
from atlas.engine import Atlas
from atlas.mcp_living import CHANGES_BUDGET, LONGEST_ID, MAP_BUDGET, LivingSession, parse_place
from atlas.mcp_orient import _reply_text
from atlas.media_obs import MediaCensus, MediaObservationStore
from atlas.snapshot import AtlasSnapshot
from atlas.traces import make_ptr_id

PATIENCE_S = 40.0  # a loaded machine is slow, not wrong
SECRET = "hunter2-Correct-Horse-9"
REAL_MAKE_BGE_ONNX = embed.make_bge_onnx_encoder
sha = lambda raw: hashlib.sha256(raw).hexdigest()


def pdf(*pages):
    doc = fitz.open()
    for text in pages:
        doc.new_page().insert_text((72, 72), text)
    return doc.tobytes()


def put(root, files):
    for rel, data in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(data if isinstance(data, bytes) else data.encode())


def until(check, what):
    deadline = time.monotonic() + PATIENCE_S
    while not (found := check()):
        assert time.monotonic() < deadline, f"timed out waiting until {what}"
        time.sleep(0.02)
    return found


@contextlib.contextmanager
def running(root, *options):
    place, args = parse_place("daemon", [str(root), "--poll-s", "0.2", *options], options=True)
    daemon = Daemon(place, vars(args))
    thread = threading.Thread(target=daemon.run)
    thread.start()
    try:
        yield daemon
    finally:
        daemon.stop()
        thread.join(PATIENCE_S)
        assert not thread.is_alive()


def call(daemon, tool, rid=1, **arguments):
    """The answer to one request line, and the number of bytes of the reply line that carries it."""
    line = json.dumps({"jsonrpc": "2.0", "id": rid, "method": "tools/call", "params": {"name": tool, "arguments": arguments}})
    text = _reply_text(LivingSession(daemon, "one"), line.encode())
    return json.loads(json.loads(text)["result"]["content"][0]["text"]), len(text.encode()) + 1


def pointers_of(daemon, sid):
    b = daemon.bundle
    return [make_ptr_id(b.cursor, u) for u in sorted(map(int, b.pin._generation.source_to_units[sid]))]


LINES = [f"export const rate_{n} = compute({n}, 'région {n}');" for n in range(400)]
FILES = {
    "page.html": "<main>" + "".join(f"<p class=c{n}>Größe {n} \u8acb\u6c42 \U0001f680</p>" for n in range(900)) + "</main>",
    "rates.js": "\r\n".join(LINES) + "\r\n",
    "leaky.js": "\n".join([*LINES[:40], f"const password = '{SECRET}';", *LINES[40:80]]) + "\n",
    "data.json": '{"a": 1}\n',
    "huge.md": "# Huge\n\n" + "".join(f"Paragraph {n} tells of parcel {n} and of its long way.\n\n" for n in range(6000)),
    "book.pdf": pdf(*(f"Chapter {n} is about harbour number {n}." for n in range(8))),
    "gap.pdf": pdf("One.", "Two.", "", "Four."),
    "withheld.pdf": pdf("Before it.", f"password = '{SECRET}'", "After it."),
}


@pytest.fixture(scope="module")
def shelf(tmp_path_factory):
    with pytest.MonkeyPatch.context() as patch:
        for name in (embed.BGE_ONNX_ENV, nli_worker.MODEL_DIR_ENV):
            patch.setenv(name, str(tmp_path_factory.mktemp("no-model") / "none"))
        patch.setattr(Daemon, "_start_media", lambda self: False)
        root = tmp_path_factory.mktemp("shelf")
        put(root, FILES)
        with running(root, "--encoder", "hash") as daemon:
            until(lambda: daemon.state == "watching" and not daemon.bundle.tensions.needs_reconcile, "it is indexed and has read all files")
            yield daemon


# --- 1. what is around a passage ---------------------------------------------------------------

@pytest.mark.parametrize("sid", ["page.html", "rates.js", "huge.md"])
def test_what_is_around_a_passage_without_a_scope_is_returned_exactly(shelf, sid):
    raw, pointers = (shelf.root / sid).read_bytes(), pointers_of(shelf, sid)
    for at in (0, len(pointers) // 2, -1):
        unit, _ = call(shelf, "atlas_open", ptr_id=pointers[at], scope="unit")
        assert unit["scope"] == {"mode": "unit", "kind": "unit", "line_start": unit["scope"]["line_start"],
                                 "line_end": unit["scope"]["line_end"], "complete": True, "fallback_reason": None}
        for more in ({}, {"max_chars": len(unit["text"]) + 301}, {"max_chars": 16000}):
            got, room = call(shelf, "atlas_open", ptr_id=pointers[at], **more)[0], more.get("max_chars", 4000)
            a, b = got["returned_span"]["byte_start"], got["returned_span"]["byte_end"]
            assert raw[a:b].decode() == got["text"] and sha(raw[a:b]) == got["returned_span_sha256"]
            assert unit["text"] in got["text"] and got["unit_span_sha256"] == unit["returned_span_sha256"]
            assert room // 2 < len(got["text"]) <= room  # the end of a file leaves its share to the other side
            assert (got["scope"]["kind"], got["scope"]["complete"], got["scope"]["fallback_reason"]) == (
                "context", False, "size_limit" if sid == "huge.md" else "no_enclosing_scope")
            assert b"\r\n" not in (raw[max(a - 1, 0):a + 1], raw[b - 1:b + 1])
            goes_on = got["continuation"]
            assert (goes_on["previous_ptr_id"] is None) == (a == 0) and (goes_on["next_ptr_id"] is None) == (b == len(raw))
            assert goes_on["next_byte_start"] == (b if b < len(raw) else None)
            if sid == "page.html":
                assert len(got["text"]) == room  # one long line is shown in part
            else:
                assert (a == 0 or raw[a - 1:a] == b"\n") and raw[b - 1:b] == b"\n"  # whole lines


def test_around_a_passage_both_sides_share_the_room_and_no_character_is_cut():
    data = ("x" * 5000 + "PASSAGE" + "y" * 5000).encode()
    assert _scope_open.surround(data, 5000, 5007, 1007) == (4500, 5507)
    assert _scope_open.surround(data[4900:], 100, 107, 1007) == (0, 1007) and _scope_open.surround(data[:5107], 5000, 5007, 1007) == (4100, 5107)
    assert _scope_open.surround(data, 5000, 5007, 7) == _scope_open.surround(data, 5000, 5007, 3) == (5000, 5007)
    pick = random.Random(7)
    for _ in range(400):
        text = "".join(pick.choice(["a", "b", "é", "\u8acb", "\U0001f680", "\r\n", "\n"]) for _ in range(pick.randrange(1, 90)))
        i, j = sorted(pick.randrange(len(text) + 1) for _ in range(2))
        start, end, room = len(text[:i].encode()), len(text[:j].encode()), pick.randrange(1, 100)
        raw = text.encode()
        a, b = _scope_open.surround(raw, start, end, room)
        assert a <= start <= end <= b and len(raw[a:b].decode()) <= max(room, j - i)
        assert a == start or raw[a - 1:a + 1] != b"\r\n" or a == 0
        assert b == end or raw[b - 1:b + 1] != b"\r\n"


def test_a_secret_or_other_bytes_near_a_passage_leave_the_passage_alone(shelf, monkeypatch):
    pointers, kinds = pointers_of(shelf, "leaky.js"), []
    for ptr_id in pointers:
        got, _ = call(shelf, "atlas_open", ptr_id=ptr_id)
        assert SECRET not in json.dumps(got)
        kinds.append(got["error"] if "error" in got else got["scope"]["kind"])
        if kinds[-1] == "unit":  # exactly what is given when only the passage is asked for
            alone, _ = call(shelf, "atlas_open", ptr_id=ptr_id, scope="unit")
            assert (got["text"], got["returned_span"], got["scope"]["complete"]) == (alone["text"], alone["returned_span"], False)
            assert got["scope"]["fallback_reason"] == "no_enclosing_scope" and got["continuation"]
    assert set(kinds) == {"unit", "secret_refused"}
    [small] = pointers_of(shelf, "data.json")  # nothing is around it
    assert call(shelf, "atlas_open", ptr_id=small)[0]["scope"]["kind"] == "unit"
    ptr_id = pointers_of(shelf, "rates.js")[1]
    monkeypatch.setattr(mcp_living, "_is_utf8", lambda data: False)
    assert call(shelf, "atlas_open", ptr_id=ptr_id)[0]["scope"]["kind"] == "unit"


# --- several pages at once ---

def test_the_next_pages_come_whole_and_each_with_its_own_custody(shelf, monkeypatch):
    pages, reads, noted = pointers_of(shelf, "book.pdf"), [], []
    plain, _ = call(shelf, "atlas_open", ptr_id=pages[1])
    assert "following_pages" not in plain and call(shelf, "atlas_open", ptr_id=pages[1], max_pages=1)[0] == plain
    read, note = mcp_living.atlas.chunk._read_scanned_file, Daemon.buffer_coaccess
    monkeypatch.setattr(mcp_living.atlas.chunk, "_read_scanned_file", lambda *a, **k: reads.append(1) or read(*a, **k))
    monkeypatch.setattr(Daemon, "buffer_coaccess", lambda self, *a: noted.append(a) or note(self, *a))
    monkeypatch.setattr(mcp_living.atlas.extract, "extract_pdf", lambda raw: pytest.fail("it was extracted again"))
    for most in range(2, 6):
        reads.clear(), noted.clear()
        got, _ = call(shelf, "atlas_open", ptr_id=pages[1], max_pages=most)
        more = got.pop("following_pages")
        assert got == plain and len(more) == most - 1 and len(noted) == 1 and len(reads) <= 1 + (shelf.state != "watching")
        for n, page in enumerate(more, 2):
            alone, _ = call(shelf, "atlas_open", ptr_id=page["ptr_id"])
            assert page["ptr_id"] == pages[n] and page["locator"] == alone["locator"] == f"book.pdf#pdf:page={n}"
            assert (page["text"], page["page_nav"]) == (alone["text"], alone["page_nav"]) and f"harbour number {n}" in page["text"]
            assert {k: page[k] for k in ("utf8_start", "utf8_end", "extractor_spec_sha256")} == {
                k: alone["returned_span"][k] for k in ("utf8_start", "utf8_end", "extractor_spec_sha256")}
            assert page["derived_span_sha256"] == sha(page["text"].encode()) == alone["returned_span_sha256"]
    size = len(plain["text"])
    for room, shown in ((size * 3, 2), (size * 3 - 1, 1), (size, 0), (size - 1, 0)):  # one limit for all of them
        got, _ = call(shelf, "atlas_open", ptr_id=pages[1], max_pages=5, max_chars=room)
        assert len(got.get("following_pages", [])) == shown
        assert ("following_pages" in got) == bool(shown)
    assert "following_pages" not in call(shelf, "atlas_open", ptr_id=pages[-1], max_pages=5)[0]


def test_no_page_is_told_behind_one_that_is_left_out(shelf):
    told = lambda sid, at=0: [p["locator"].rpartition("=")[2] for p in call(
        shelf, "atlas_open", ptr_id=pointers_of(shelf, sid)[at], max_pages=5)[0].get("following_pages", ())]
    assert told("gap.pdf") == ["1"] and told("gap.pdf", 1) == []  # the third is blank
    first, second, fourth = pointers_of(shelf, "gap.pdf")
    blank = mcp_living._media_ptr(shelf.bundle.media_census.sources["gap.pdf"], "pdf:page=2")
    got = call(shelf, "atlas_open", ptr_id=first, max_pages=5)[0]  # it is not told, but named
    assert (got["page_nav"]["previous_page_ptr_id"], got["page_nav"]["next_page_ptr_id"]) == (None, second)
    [page] = got["following_pages"]
    assert (page["page_nav"]["previous_page_ptr_id"], page["page_nav"]["next_page_ptr_id"]) == (first, blank)
    last = call(shelf, "atlas_open", ptr_id=fourth)[0]["page_nav"]
    assert (last["previous_page_ptr_id"], last["next_page_ptr_id"]) == (blank, None)
    assert told("withheld.pdf") == []
    assert told("book.pdf") == ["1", "2", "3", "4"]
    [key] = [k for k in shelf.extracts._kept if k[0] == "book.pdf"]
    kept = shelf.extracts._kept[key]
    try:  # a page that is not what was indexed
        shelf.extracts._kept[key] = kept._replace(joined=kept.joined.replace(b"harbour number 2", b"harbour number X"))
        assert told("book.pdf") == ["1"]
    finally:
        shelf.extracts._kept[key] = kept


def test_a_page_without_text_is_named_only_while_its_custody_is_certain(shelf, monkeypatch):
    first, second, fourth = pointers_of(shelf, "gap.pdf")
    before = shelf.bundle
    census, store, source = before.media_census, before.media_obs, before.media_census.sources["gap.pdf"]
    around = lambda: [call(shelf, "atlas_open", ptr_id=p)[0]["page_nav"][f"{side}_page_ptr_id"] for p, side in ((second, "next"), (fourth, "previous"))]

    def listed(**changes):
        other = copy.copy(census)
        other.sources = {**census.sources, "gap.pdf": source._replace(**changes)}
        other._by_pointer = {s.pointer: s for s in other.sources.values()}
        return other

    def found(locator, verdict, sha256=source.raw_sha256):
        other = copy.copy(store)
        other.pixel_verdicts = {"gap.pdf": [source.occurrence_id, sha256, {locator: verdict}]}
        return other

    gone, moved, retired = copy.copy(census), copy.copy(census), copy.copy(census)
    gone.sources, moved.generation = {}, census.generation._replace(data_version=10**6)
    retired._by_pointer = {}
    blank, again = f"{source.pointer}#pdf:page=2", listed(occurrence_id=source.occurrence_id + 1)
    try:
        assert around() == [blank, blank]
        for changes, named in (
                ({"media_census": None}, None), ({"media_obs": None}, None), ({"media_census": gone}, None), ({"media_census": moved}, None),
                ({"media_census": retired}, None), ({"media_census": listed(raw_sha256="0" * 64)}, None), ({"media_census": listed(modality="image")}, None),
                ({"media_obs": found("pdf:page=2", "secret")}, None), ({"media_obs": found("pdf:page=2", "clean")}, blank),
                ({"media_obs": found("pdf:page=1", "secret")}, blank), ({"media_obs": found("pdf:page=2", "secret", "0" * 64)}, blank),
                ({"media_census": again}, f"{again.sources['gap.pdf'].pointer}#pdf:page=2")):  # the same bytes in another life of the file
            shelf.bundle = before._replace(**changes)
            assert around() == [named, named], changes
            assert call(shelf, "atlas_open", ptr_id=first)[0]["page_nav"]["next_page_ptr_id"] == second
        with monkeypatch.context() as patch:
            patch.setattr(mcp_living, "_is_secret_path", lambda sid: True)
            assert mcp_living._page_picture(before, "gap.pdf", 2) is None

        # What changes while the use of the file is noted: an answer that names a picture is not given, any other is.
        note, newer = Daemon.buffer_coaccess, listed()
        newer.media_rev += 1  # another picture was listed, which is no reason to refuse this text
        for changes, refused in (({"media_census": newer}, False), ({"media_census": gone}, True), ({"media_obs": found("pdf:page=2", "secret")}, True), ({"media_census": again}, True),
                                 ({"media_obs": found("pdf:page=2", "clean")}, False)):
            def noted(self, *args, changes=changes):
                note(self, *args)
                self.bundle = before._replace(**changes)

            for ptr_id, more, names in ((second, {}, True), (fourth, {}, True), (first, {"max_pages": 2}, True), (first, {}, False)):
                shelf.bundle = before
                with monkeypatch.context() as patch:
                    patch.setattr(Daemon, "buffer_coaccess", noted)
                    got = call(shelf, "atlas_open", ptr_id=ptr_id, **more)[0]
                assert got.get("error") == ("media_changed" if refused and names else None), (changes, more)
                assert not refused or not names or "text" not in got
    finally:
        shelf.bundle = before


def test_an_answer_refused_for_its_picture_never_counts_as_use(shelf, monkeypatch):
    first, second, fourth = pointers_of(shelf, "gap.pdf")
    before, current, note, noted = shelf.bundle, mcp_living._require_current, Daemon.buffer_coaccess, []
    gone, newer, secret = copy.copy(before.media_census), copy.copy(before.media_census), copy.copy(before.media_obs)
    gone.sources = {}
    newer.media_rev += 1  # another picture was listed
    source = before.media_census.sources["gap.pdf"]
    secret.pixel_verdicts = {"gap.pdf": [source.occurrence_id, source.raw_sha256, {"pdf:page=2": "secret"}]}
    monkeypatch.setattr(Daemon, "buffer_coaccess", lambda self, *args: noted.append(args) or note(self, *args))
    try:
        for changes, refused in (({"media_census": gone}, True), ({"media_obs": secret}, True), ({"media_census": newer}, False)):
            def meanwhile(daemon, bundle, changes=changes, **more):  # the list of media is replaced just before the last checks
                daemon.bundle = before._replace(**changes)
                return current(daemon, bundle, **more)

            for ptr_id, more, names in ((second, {}, True), (fourth, {}, True), (first, {"max_pages": 2}, True), (first, {}, False)):
                shelf.bundle = before
                noted.clear()
                with monkeypatch.context() as patch:
                    patch.setattr(mcp_living, "_require_current", meanwhile)
                    got = call(shelf, "atlas_open", ptr_id=ptr_id, **more)[0]
                if refused and names:
                    assert got["error"] == "media_changed" and "text" not in got and not noted, (changes, more)
                else:
                    assert got["verified"] and [args[1] for args in noted] == ["gap.pdf"], (changes, more)
    finally:
        shelf.bundle = before


@pytest.mark.parametrize("kind", ["protected", "budget"])
def test_verification_stops_at_the_first_page_that_cannot_be_returned(shelf, monkeypatch, kind):
    sid = "withheld.pdf" if kind == "protected" else "book.pdf"
    ptr_id = pointers_of(shelf, sid)[0]
    max_chars = 16000 if kind == "protected" else 2 * len(call(shelf, "atlas_open", ptr_id=ptr_id)[0]["text"])
    checked, real = [], mcp_living.atlas.extract._check_span

    def spy(text, *args):
        checked.append(text)
        return real(text, *args)

    monkeypatch.setattr(mcp_living.atlas.extract, "_check_span", spy)
    got = call(shelf, "atlas_open", ptr_id=ptr_id, max_pages=5, max_chars=max_chars)[0]
    if kind == "protected":
        assert "following_pages" not in got
        assert any(b"password" in text for text in checked)  # the protected page itself is checked
        assert not any(b"After it" in text for text in checked)
        checked.clear()
        got = call(shelf, "atlas_open", ptr_id=pointers_of(shelf, sid)[1], max_pages=3)[0]
        assert got["error"] == "secret_refused" and not any(b"After it" in text for text in checked)
    else:
        assert len(got["following_pages"]) == 1
        assert not any(any(f"harbour number {n}".encode() in text for n in (2, 3, 4)) for text in checked)


def test_a_page_replaced_while_it_is_noted_is_not_released(shelf, monkeypatch):
    ptr_id, before = pointers_of(shelf, "book.pdf")[0], shelf.bundle
    second = before.pin.pointers[int(pointers_of(shelf, "book.pdf")[1].rpartition("_")[2])]

    def noted(self, *args):  # the anchor stays active, the page after it does not
        pin = copy.copy(before.pin)
        object.__setattr__(pin, "active_set", set(map(int, before.pin.active_ids)) - {second.unit_id})
        self.bundle = before._replace(pin=pin)

    monkeypatch.setattr(Daemon, "buffer_coaccess", noted)
    try:
        assert call(shelf, "atlas_open", ptr_id=ptr_id, max_pages=2)[0]["error"] == "stale_cursor"
        shelf.bundle = before
        assert call(shelf, "atlas_open", ptr_id=ptr_id)[0]["verified"]
    finally:
        shelf.bundle = before


def test_more_pages_are_refused_where_they_mean_nothing(shelf):
    page, text = pointers_of(shelf, "book.pdf")[0], pointers_of(shelf, "rates.js")[0]
    for wrong in ({"max_pages": 0}, {"max_pages": 6}, {"max_pages": -1}, {"max_pages": "2"}, {"max_pages": True}, {"max_pages": 2.5},
                  {"max_pages": 2, "render": True}, {"max_pages": 2, "verify_semantic": True}, {"max_pages": 2, "scope": "unit"},
                  {"max_pages": 2, "ptr_id": text}, {"max_pages": 2, "ptr_id": "mptr:" + "0" * 32 + "#pdf:page=0"}, {"max_pages": 6, "ptr_id": text}):
        got, _ = call(shelf, "atlas_open", **{"ptr_id": page, **wrong})
        assert (got["error"], got["argument"]) == ("invalid_arguments", "max_pages"), wrong


# --- 2. a search model that is loaded ahead ------------------------------------------------------

class StandIn(HashingEncoder):
    """In place of the ONNX encoder. Its first question waits for `go`, as if the model were loaded."""
    model_id = "onnx:stand-in:d=64"

    def __init__(self, asked, go, fails=False):
        super().__init__(dim=64)
        self.model_id, self.asked, self.go, self.fails = StandIn.model_id, asked, go, fails

    def encode_queries(self, queries):
        self.asked.append((list(queries), threading.current_thread().name))
        assert self.go.wait(PATIENCE_S)
        if self.fails:
            raise ValueError("a broken model")
        return super().encode_queries(queries)


warming = lambda: [t for t in threading.enumerate() if t.name == "atlas-warm"]


@pytest.fixture
def reopened(tmp_path, monkeypatch):
    """A folder whose ONNX index was built earlier; what the encoder is asked, and what lets it answer."""
    monkeypatch.setenv(nli_worker.MODEL_DIR_ENV, str(tmp_path / "none"))
    model, asked, go = tmp_path / "local/model.onnx", [], threading.Event()
    root, files = tmp_path / "shop", {"policy.md": "# Refund policy\n\nWithin thirty days.\n", "notes.md": "# Notes\n\nNothing.\n"}
    put(root, files)
    put(model.parent, {"model.onnx": "model"})
    encoder = StandIn(asked, go)
    monkeypatch.setattr(embed, "local_bge_onnx", lambda: model)
    monkeypatch.setattr(embed, "make_bge_onnx_encoder", lambda *a, **k: encoder)
    Atlas(AtlasSnapshot.build_from_sources([(s, d.encode()) for s, d in files.items()], encoder), encoder).save(root / ".atlas")
    asked.clear()
    yield root, encoder, asked, go
    go.set()


def test_the_model_of_a_reopened_index_is_loaded_once_and_holds_up_nobody(reopened, monkeypatch):
    root, _, asked, go = reopened
    started, kinds, media_task = [], {"_start_scoring", "_start_media"}, Daemon._media_task
    for name in kinds:  # of this daemon: the one of the other tests is still running
        monkeypatch.setattr(Daemon, name, lambda self, _name=name: self.root == root and started.append((_name, len(warming()))) or False)
    # Both have work all the time, so that only the model that is being loaded can hold them back.
    monkeypatch.setattr(Daemon, "_media_task", lambda self, seen: object() if self.root == root else media_task(self, seen))
    monkeypatch.setattr(nli_worker, "find_model", lambda: root)
    with running(root, "--nli") as daemon:
        until(lambda: asked, "the model is being loaded")
        assert daemon.ready.is_set() and daemon.bundle.encoder_mode == "onnx" and len(warming()) == 1
        began = time.monotonic()
        assert daemon.status()["watch_state"]["state"] == "watching" and call(daemon, "atlas_map")[0]["files"] == 2
        assert time.monotonic() - began < 1.5
        looks = daemon.last_tick
        until(lambda: daemon.last_quiet and daemon.last_tick > looks + 0.5, "quiet time has come and gone")
        assert daemon._media_task(daemon.bundle) and not daemon.bundle.tensions.needs_reconcile  # there is work of both kinds
        assert not started  # no job of another process beside it
        go.set()
        until(lambda: {name for name, _ in started} == kinds, "other work goes on")
        assert not any(loading for _, loading in started) and asked == [(["ready"], "atlas-warm")]
        put(root, {"more.md": "# More\n"})
        until(lambda: "more.md" in daemon.bundle.scopes, "an edit is served")
        assert call(daemon, "atlas_map", query="refund")[0]["hits"]
        assert [name for _, name in asked].count("atlas-warm") == 1
    assert not warming()


def test_stopping_waits_for_the_model_and_leaves_no_thread(reopened):
    root, _, asked, go = reopened
    place, args = parse_place("daemon", [str(root), "--poll-s", "0.2"], options=True)
    daemon = Daemon(place, vars(args))
    thread = threading.Thread(target=daemon.run)
    thread.start()
    until(lambda: asked, "the model is being loaded")
    daemon.stop()
    thread.join(0.5)
    assert thread.is_alive() and warming()
    go.set()
    thread.join(PATIENCE_S)
    assert not thread.is_alive() and not warming() and daemon.final_flush_done and not daemon.final_flush_error


@pytest.mark.parametrize("why", ["no memory", "broken", "already loaded", "words only"])
def test_a_model_that_is_not_loaded_ahead_costs_nothing(reopened, tmp_path, monkeypatch, why):
    root, encoder, asked, go = reopened
    go.set()
    if why == "no memory":
        monkeypatch.setattr(ram_guard, "_host_ram_bytes", lambda: (16 * 2**30, 2 * 2**30 + daemon_module.WARM_ROOM - 1))
    elif why == "broken":
        encoder.fails = True
    elif why == "already loaded":
        encoder._sess = object()
    else:
        root = tmp_path / "words"
        put(root, {"policy.md": "# Refund policy\n"})
    with running(root, *(["--encoder", "hash"] if why == "words only" else [])) as daemon:
        until(lambda: daemon.current_bundle(0.1) and daemon.last_quiet, "it is served")
        until(lambda: not warming(), "nothing is loaded")
        assert daemon.state == "watching" and [q for q, _ in asked] == ([["ready"]] if why == "broken" else [])
        encoder.fails = False
        assert call(daemon, "atlas_map", query="refund")[0]["hits"]  # loaded when it is needed, as before
    assert not warming()


# --- a PDF and its text copy ---

def test_a_pdf_and_a_text_file_of_the_same_name_are_two_results(tmp_path, monkeypatch):
    for name in (embed.BGE_ONNX_ENV, nli_worker.MODEL_DIR_ENV):
        monkeypatch.setenv(name, str(tmp_path / "none"))
    monkeypatch.setattr(Daemon, "_start_media", lambda self: False)
    root, page, copied = tmp_path / "shop", "Harbour tariff for heavy cranes.", "Harbour tariff for heavy cranes, with the remarks of the clerk."
    put(root, {"a/tariff.pdf": pdf(page), "a/tariff.txt": copied, "b/other.md": "# Other\n\nThe harbour closes in winter.\n"})
    with running(root, "--encoder", "hash") as daemon:
        until(lambda: daemon.state == "watching" and daemon.bundle, "it is indexed")
        with monkeypatch.context() as patch:
            patch.setattr(mcp_living.atlas.chunk, "_read_scanned_file", lambda *a, **k: pytest.fail("a map read a file"))
            hits = call(daemon, "atlas_map", query="harbour tariff heavy cranes", k=2)[0]["hits"]
        assert {h["source_id"] for h in hits} == {"a/tariff.pdf", "a/tariff.txt"} and not any("same_stem_txt" in h for h in hits)
        for hit in hits:
            opened = call(daemon, "atlas_open", ptr_id=hit["spans"][0]["ptr_id"])[0]
            assert opened["source_id"] == hit["source_id"] and opened["text"].strip() == (page if hit["source_id"].endswith(".pdf") else copied)


# --- 3. media that did not fit, and changes ---------------------------------------------------------

@pytest.mark.parametrize("rid", [1, LONGEST_ID, "\u00e9" * 16], ids=["short", "longest", "escaped"])
@pytest.mark.parametrize("word", ["invoice", "\u8acb\u6c42\u66f8"], ids=["ascii", "cjk"])
def test_media_that_do_not_fit_are_counted_within_the_limit(monkeypatch, word, rid):
    item = lambda n: {"ptr_id": f"mptr:{n:032x}", "source_id": f"{word}-{n}.png", "modality": ("audio", "image", "pdf")[n], "text": word * (3 + 9 * n)}
    payload = lambda filler: {"gen_cursor": "g", "hits": [
        {"source_id": f"{n}.md", "spans": [{"ptr_id": f"p_{n}", "preview": word * 9}]} for n in range(5)], "pad": "x" * filler, "hint": "Read."}
    room = -mcp_living._excess(payload(0), MAP_BUDGET, rid)
    seen = set()
    for found in (3, 1, 0):
        told = lambda *a, **k: {"media_rev": 1, "files": {"image": 1}, "found": [item(n) for n in range(found)]}
        monkeypatch.setattr(mcp_living, "_media", told)
        for left in [*range(0, 60, 7), *range(60, 2600, 37)]:
            before = payload(room - left)
            answer = copy.deepcopy(before)
            mcp_living._add_media(answer, None, None, {"modality": "all"}, rid, True)
            assert mcp_living._excess(answer, MAP_BUDGET, rid) <= 0
            shown = len(answer.get("media", {"found": ()})["found"])
            assert answer.get("media_omitted", 0) == found - shown and ("media_omitted" in answer) == (shown < found) == ("truncated" in answer)
            assert [s["ptr_id"] for h in answer["hits"] for s in h["spans"]] == [f"p_{n}" for n in range(5)]
            if found and not shown:
                assert 'modality="audio"' in answer["hint"] and ('modality="pdf"' in answer["hint"]) == (found == 3)
            else:
                assert answer["hits"] == before["hits"] and answer["hint"] == before["hint"]
            seen.add((found, shown))
    assert {(3, 0), (3, 3), (1, 0), (1, 1), (0, 0)} <= seen and seen & {(3, 1), (3, 2)}


def test_media_that_exactly_fits_is_complete(monkeypatch):
    item = {"ptr_id": f"mptr:{1:032x}", "source_id": "one.png", "modality": "image", "text": "one"}
    told = {"media_rev": 1, "files": {"image": 1}, "found": [item]}
    monkeypatch.setattr(mcp_living, "_media", lambda *args, **kwargs: copy.deepcopy(told))
    payload = lambda filler: {"gen_cursor": "g", "hits": [{"source_id": "one.md", "spans": []}],
                              "pad": "x" * filler, "hint": "Read."}
    room = -mcp_living._excess({**payload(0), "media": told | {"found": []}}, MAP_BUDGET, LONGEST_ID)
    answer = payload(room - mcp_living._wire_bytes(item))
    mcp_living._add_media(answer, None, None, {"modality": "all"}, LONGEST_ID, True)
    assert mcp_living._excess(answer, MAP_BUDGET, LONGEST_ID) == 0
    assert answer["media"]["found"] == [item] and "media_omitted" not in answer and "truncated" not in answer


def test_a_full_search_says_that_media_were_found(tmp_path, monkeypatch):
    for name in (embed.BGE_ONNX_ENV, nli_worker.MODEL_DIR_ENV):
        monkeypatch.setenv(name, str(tmp_path / "none"))
    monkeypatch.setattr(Daemon, "_list_media", lambda self, room=0: None)  # it would take away files that are not really there
    root, word = tmp_path / "shop", "\u8acb\u6c42\u66f8"
    put(root, {f"{word}/{word * 5}-{i:02}.md": f"# {word} {i}\n\ninvoice {word * 30} number {i}\n" for i in range(30)})
    with running(root, "--encoder", "hash") as daemon:
        b = until(lambda: daemon.state == "watching" and daemon.bundle, "it is indexed")
        census, store = MediaCensus(b.generation), MediaObservationStore(b.generation)
        census.update(b.generation, {f"invoice {n}.png": (sha(b"%d" % n), 9) for n in range(3)})
        for source in census.sources.values():
            store.add(census, source, modality="image_ocr", locator="image", extractor_spec="t.v1", text_excerpt=f"invoice number {word * 40}")
        daemon.bundle = b._replace(media_census=census, media_obs=store)
        for rid in (1, LONGEST_ID):
            for k in (1, 6, 12, 20):
                got, size = call(daemon, "atlas_map", rid=rid, query="invoice number", k=k)
                shown = len(got.get("media", {"found": ()})["found"])
                assert size <= MAP_BUDGET and got["hits"] and shown + got.get("media_omitted", 0) == 3
                assert got.get("truncated") or shown == 3
                if k == 1:
                    assert shown == 3 and "media_omitted" not in got
            assert not shown and got["truncated"] and 'modality="image"' in got["hint"]
            alone, size = call(daemon, "atlas_map", rid=rid, query="invoice number", modality="image", k=20)
            assert len(alone["media"]["found"]) == 3 and "media_omitted" not in alone and size <= MAP_BUDGET


def test_changes_name_pointers_that_open_and_how_long_files_are(tmp_path, monkeypatch):
    for name in (embed.BGE_ONNX_ENV, nli_worker.MODEL_DIR_ENV):
        monkeypatch.setenv(name, str(tmp_path / "none"))
    monkeypatch.setattr(Daemon, "_start_media", lambda self: False)
    root = tmp_path / "shop"
    put(root, {"policy.md": "# Policy\n\nThirty days.\n", "old.md": "# Old\n", "scan.pdf": pdf("Vendors.")})
    with running(root, "--encoder", "hash") as daemon:
        first = until(lambda: daemon.state == "watching" and daemon.bundle, "it is indexed")
        ask = lambda: call(daemon, "atlas_changes", since=first.cursor)
        items = lambda got: [i for step in got["transitions"] if step["current_ptr_ids"] != "unknown" for i in step["current_ptr_ids"]]
        edit = lambda files: (put(root, files), until(lambda b=daemon.bundle: daemon.bundle.generation != b.generation, "it is served"))
        edit({"policy.md": "# Policy\n\nSixty days.\n\nNo cash.\n"})
        got, _ = ask()
        assert [(i["source_id"], i["lines"], i["current"]) for i in items(got)] == [("policy.md", 5, True)]
        assert got["hint"] == ("Next time pass to_cursor as `since`. Open only entries marked current=true with atlas_open(ptr_id=...), or Read "
                               "those text files by source_id. Other pointers may be retired.")
        assert "Sixty days" in call(daemon, "atlas_open", ptr_id=items(got)[0]["ptr_ids"][0])[0]["text"]
        assert "Sixty" not in json.dumps(got)
        edit({"new.md": "# New\n", "scan.pdf": pdf("Regions."), "policy.md": "# Policy\n"})
        until(lambda: {i["source_id"]: i.get("lines") for i in items(ask()[0])[1:]} == {"new.md": 1, "policy.md": 1, "scan.pdf": None}
              or len(ask()[0]["transitions"]) > 2, "all three are listed")
        assert {(i["source_id"], i.get("current")) for i in items(ask()[0])} == {
            ("policy.md", None), ("policy.md", True), ("new.md", True), ("scan.pdf", True)}
        for item in items(ask()[0]):  # an older step names pointers that are retired by now, and tells no length of the file as it is
            opens = all("error" not in call(daemon, "atlas_open", ptr_id=i)[0] for i in item["ptr_ids"])
            assert ("lines" in item) == (opens and item["source_id"] != "scan.pdf") and item.get("current") is (True if opens else None)

        full, now = ask()[0], daemon.bundle
        settled = lambda got: ({**got[0], "watch_state": {**got[0]["watch_state"], "last_sync_utc": ""}}, got[1])  # it tells the time
        with monkeypatch.context() as patch:
            patch.setattr(mcp_living, "_is_current", lambda *a: False)
            plain, size = ask()
        assert "atlas_map" in plain["hint"] and not any({"lines", "current"} & i.keys() for i in items(plain)) and full != plain
        monkeypatch.setattr(mcp_living, "CHANGES_BUDGET", size)  # just enough for the history
        assert settled(ask()) == settled((plain, size)) and daemon.bundle is now
        monkeypatch.setattr(mcp_living, "CHANGES_BUDGET", CHANGES_BUDGET)
        daemon.bundle = now._replace(line_counts={("policy.md", "0" * 64): 7})  # counted in other bytes
        assert not any("lines" in i for i in items(ask()[0])) and any(i.get("current") for i in items(ask()[0]))


def test_changes_never_recommend_opening_a_secret_file(tmp_path, monkeypatch):
    for name in (embed.BGE_ONNX_ENV, nli_worker.MODEL_DIR_ENV):
        monkeypatch.setenv(name, str(tmp_path / "none"))
    monkeypatch.setattr(Daemon, "_start_media", lambda self: False)
    root = tmp_path / "shop"
    put(root, {"credentials.json": '{"token": "before"}\n'})
    with running(root, "--encoder", "hash") as daemon:
        first = until(lambda: daemon.state == "watching" and daemon.bundle, "it is indexed")
        put(root, {"credentials.json": '{"token": "after"}\n'})
        until(lambda: daemon.bundle.generation != first.generation, "the edit is served")
        raw = daemon.bundle.journal.query_since(first.cursor)
        raw_items = [i for step in raw["transitions"] if step["current_ptr_ids"] != "unknown"
                     for i in step["current_ptr_ids"] if i["source_id"] == "credentials.json"]
        assert raw_items and any(isinstance(i["ptr_ids"], list) for i in raw_items)
        got = call(daemon, "atlas_changes", since=first.cursor)[0]
        items = [i for step in got["transitions"] if step["current_ptr_ids"] != "unknown"
                 for i in step["current_ptr_ids"] if i["source_id"] == "credentials.json"]
        assert items and all(i["ptr_ids"] == "unknown" and not {"lines", "current"} & i.keys() for i in items)
        assert "atlas_open" not in got["hint"] and "Read" not in got["hint"]


# --- 4. guides ----------------------------------------------------------------------------------------

@pytest.mark.parametrize("kind", ["script", "opencode", "generic"])
def test_a_guide_is_printed_and_nothing_is_written(tmp_path, monkeypatch, capsys, kind):
    put(tmp_path, {".mcp.json": "{}", "opencode.json": "{}"})
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ATLAS_LOCK_DIR", str(tmp_path / "locks"))
    for name in ("connect", "server_command", "can_start", "index_not_ignored", "_write_atomic"):
        monkeypatch.setattr(connect, name, lambda *a, **k: pytest.fail("more than printing was done"))
    listed = lambda: {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in tmp_path.iterdir()}
    before = listed()
    assert entrypoint.main(["connect", "--print-guide", kind]) == 0
    out, err = capsys.readouterr()
    assert listed() == before and before.keys() == {".mcp.json", "opencode.json"} and not err
    assert out.isascii() and len(out) < 1600 and all(f"atlas_{t}" in out for t in ("map", "open", "changes"))
    assert "exact symbol" in out and "Verify" in out
    preload = ('await tools.ToolSearch({ query: "select:tools.mcp.atlas.atlas_map,tools.mcp.atlas.atlas_open,'
               'tools.mcp.atlas.atlas_changes" })')
    assert (preload in out) == (kind == "script") and ("tools.atlas.atlas_map(" in out) == (kind == "opencode")


def test_an_unknown_guide_is_refused():
    with pytest.raises(SystemExit) as refused:
        connect.cmd_connect(["--print-guide", "other"])
    assert refused.value.code == 2


# --- 5. models on another computer --------------------------------------------------------------------

UNC = [r"\\server\share\m", "//server/share/m", r"\/server/share/m", r"\\?\UNC\server\share\m", r"\??\UNC\server\share\m"]


@pytest.fixture
def home(tmp_path, monkeypatch):
    """A home folder without any model, on a computer that has the runtime."""
    for name in (embed.BGE_ONNX_ENV, "HF_HOME", "HF_HUB_CACHE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    monkeypatch.setattr(embed, "_onnx_runtime_installed", lambda: True)
    monkeypatch.setattr(embed, "_why_unusable", lambda model: "")
    (tmp_path / "home").mkdir()
    return tmp_path / "home"


@pytest.fixture
def looked(monkeypatch):
    """`looked(place)` makes every look at a path that holds `place` an error, and returns the list of such looks."""
    def watch(place):
        seen = []

        def guard(where, name):
            real = getattr(where, name)

            def spied(at=".", *args, **kwargs):
                if isinstance(at, (str, Path)) and place in str(at):
                    seen.append((name, str(at)))
                    raise AssertionError(f"{name} was asked about {at}")
                return real(at, *args, **kwargs)
            monkeypatch.setattr(where, name, spied)

        for where, names in ((os, "stat lstat scandir listdir"), (os.path, "realpath abspath"), (builtins, "open"), (io, "open"),
                             (Path, "glob iterdir stat exists is_file is_dir resolve open read_text read_bytes")):
            for name in names.split():
                guard(where, name)
        return seen
    return watch


def link(monkeypatch, at, target):
    """Make `at` look like a link to `target`: making a real one needs a privilege on Windows."""
    islink, readlink = os.path.islink, os.readlink
    monkeypatch.setattr(os.path, "islink", lambda p: Path(p) == Path(at) or islink(p))
    monkeypatch.setattr(os, "readlink", lambda p: target if Path(p) == Path(at) else readlink(p))


def install(folder, name="model.onnx"):
    put(folder, {name: b"\x08\x08 model", "tokenizer.json": b'{"model": {}}'})
    return folder / name


def refused_everywhere(path):
    """Every way to name a model by `path` ends without one, and the explicit ones say why."""
    for ask in (lambda: embed.make_bge_onnx_encoder(path), lambda: embed.OnnxCpuEncoder(path, path),
                lambda: embed.resolve_living_encoder_spec(None, {"onnx_model": path})):
        with pytest.raises(PermissionError, match="another computer"):
            ask()
    persisted = embed.resolve_living_encoder_spec({"encoder_id": "onnx:x:0", "dim": 384}, {"encoder": "onnx", "onnx_model": path})
    assert persisted.read_only and "another computer" in persisted.reason


@pytest.mark.parametrize("path", UNC)
def test_an_embedding_model_on_another_computer_is_never_looked_at(home, looked, monkeypatch, capsys, path):
    seen = looked("server")
    for name in (embed.BGE_ONNX_ENV, "HF_HOME", "HF_HUB_CACHE"):
        with monkeypatch.context() as only:
            only.setenv(name, path)
            assert embed.local_bge_onnx() is None and not embed.has_local_bge_onnx()
            assert embed.resolve_living_encoder_spec(None, None).encoder_mode == "hash"
            assert mcp_living.absolute_model_paths()[name] == path  # handed on as it is, to be refused there too
            if name == embed.BGE_ONNX_ENV:
                with pytest.raises(FileNotFoundError, match="another computer"):
                    embed.resolve_living_encoder_spec(None, {"encoder": "onnx"})
    refused_everywhere(path)
    with pytest.raises(SystemExit):
        parse_place("start", [str(home), "--onnx-model", path], options=True)
    assert "another computer" in capsys.readouterr().err
    with monkeypatch.context() as only:
        only.setattr(Path, "home", lambda: Path(path))
        assert embed.local_bge_onnx() is None and embed.discover_default_bge_snapshot() is None
    assert seen == []


def test_a_windows_remote_drive_is_refused_before_and_after_link_substitution(tmp_path, looked, monkeypatch):
    monkeypatch.setattr(_moonshine.os, "name", "nt")
    monkeypatch.setattr(_moonshine, "_is_remote_drive", lambda path: path.startswith("Z:"))
    seen = looked("Z:")
    assert embed._local(r"Z:\models\model.onnx") is None
    linked = tmp_path / "junction"
    link(monkeypatch, linked, r"Z:\models\model.onnx")
    assert embed._local(linked / "model.onnx") is None
    assert seen == []


def test_a_model_named_through_a_network_link_is_refused_before_dotdot_hides_it(home, tmp_path, looked, monkeypatch, capsys):
    install(tmp_path / "safe")  # where the path seems to lead once `link_to_unc/..` is dropped
    raw = str(tmp_path / "link_to_unc" / ".." / "safe" / "model.onnx")
    link(monkeypatch, tmp_path / "link_to_unc", r"\\server\share\m")
    seen = [looked("server"), looked("link_to_unc"), looked("safe")]
    monkeypatch.setenv(embed.BGE_ONNX_ENV, raw)
    assert embed.local_bge_onnx() is None and "another computer" in embed.usable_local_bge_onnx()[1]
    assert mcp_living.absolute_model_paths()[embed.BGE_ONNX_ENV] == raw
    refused_everywhere(raw)
    monkeypatch.chdir(tmp_path)
    for spelled in (raw, os.path.join("link_to_unc", "..", "safe", "model.onnx")):
        monkeypatch.setenv(embed.BGE_ONNX_ENV, spelled)
        assert mcp_living.absolute_model_paths()[embed.BGE_ONNX_ENV] == raw
        with pytest.raises(SystemExit):
            parse_place("mcp", [str(home), "--onnx-model", spelled], options=True)
        assert "another computer" in capsys.readouterr().err
    assert seen == [[], [], []]


def test_automatic_discovery_passes_over_links_to_another_computer(home, looked, monkeypatch):
    snapshots = home / ".cache/huggingface/hub" / embed.BGE_ONNX_REPO / "snapshots"
    for name in ("aaa", "bbb"):
        put(snapshots / name, {"onnx/model_quantized.onnx": b"\x08\x08 model", "tokenizer.json": b'{"model": {}}'})
    first, second = (snapshots / name / "onnx/model_quantized.onnx" for name in ("aaa", "bbb"))
    assert embed.local_bge_onnx() == first
    for at in (snapshots / "aaa", first.parent, first, snapshots / "aaa/tokenizer.json"):
        with monkeypatch.context() as only:
            link(only, at, r"\\?\UNC\server\share\m")
            seen = []
            real = Path.open
            only.setattr(Path, "open", lambda self, *a, **k: seen.append(self) or real(self, *a, **k))
            assert embed.local_bge_onnx() == second, at
            assert not any(p == at or at in p.parents for p in seen)
    with monkeypatch.context() as only:  # the folder of all snapshots: it is not even listed
        link(only, snapshots, r"\\server\share\m")
        only.setattr(Path, "glob", lambda self, *a: pytest.fail("it was listed"))
        assert embed.local_bge_onnx() is None
    alone = install(home / "alone")
    link(monkeypatch, home / "alone/tokenizer.json", r"\\server\share\m")
    with pytest.raises(PermissionError, match="tokenizer.json is on another computer"):  # no other tokenizer is left
        embed.make_bge_onnx_encoder(alone)


def test_a_missing_explicit_model_path_does_not_reach_coverage_notices(reopened, monkeypatch):
    root, _, _, go = reopened
    go.set()
    monkeypatch.setattr(embed, "make_bge_onnx_encoder", REAL_MAKE_BGE_ONNX)
    monkeypatch.setattr(embed, "_onnx_runtime_installed", lambda: True)
    monkeypatch.setattr(Daemon, "_start_media", lambda self: False)
    with running(root, "--onnx-model", r"C:\V2D_SAMPLE_MISSING\model.onnx") as daemon:
        until(lambda: daemon.bundle, "the read-only index is served")
        notices = call(daemon, "atlas_map")[0]["coverage_gaps"]["notices"]
        assert "V2D_SAMPLE_MISSING" not in json.dumps(notices)
        assert "this index needs its ONNX model, which could not be loaded" in notices[0]


def test_a_rejected_model_path_never_reaches_errors_or_coverage_notices(reopened, monkeypatch, capsys):
    root, _, _, go = reopened
    go.set()
    monkeypatch.setattr(Daemon, "_start_media", lambda self: False)
    path = r"\\user:secret@host\share\model.onnx"
    with pytest.raises(PermissionError) as caught:
        embed.OnnxCpuEncoder(path, path)
    assert path not in str(caught.value) and "user:secret@host" not in str(caught.value)

    place, args = parse_place("daemon", [str(root), "--poll-s", "0.2"], options=True)
    options = vars(args) | {"encoder": "onnx", "onnx_model": path}
    daemon = Daemon(place, options)
    thread = threading.Thread(target=daemon.run)
    thread.start()
    try:
        until(lambda: daemon.bundle, "the read-only index is served")
        got = call(daemon, "atlas_map")[0]
        assert path not in json.dumps(got) and "user:secret@host" not in json.dumps(got)
        assert "another computer" in got["coverage_gaps"]["notices"][0]
    finally:
        daemon.stop()
        thread.join(PATIENCE_S)
        assert not thread.is_alive()

    with pytest.raises(SystemExit):
        parse_place("mcp", [str(root), "--onnx-model", path], options=True)
    error = capsys.readouterr().err
    assert "another computer" in error and path not in error and "user:secret@host" not in error


@pytest.mark.parametrize("path, private, why", [
    (r"C:\V2D_PROV_MISSING\model.onnx", "V2D_PROV_MISSING", "model could not be loaded"),
    (r"\\user:secret@host\share\model.onnx", "user:secret@host", "model is on another computer"),
])
def test_a_provisional_index_never_names_its_model_path_in_coverage_notices(tmp_path, monkeypatch, path, private, why):
    monkeypatch.setenv(nli_worker.MODEL_DIR_ENV, str(tmp_path / "none"))
    monkeypatch.setattr(Daemon, "_start_media", lambda self: False)
    root, text, words = tmp_path / "shop", "# Refund policy\n\nWithin thirty days.\n", HashingEncoder(dim=256, version=2)
    put(root, {"policy.md": text})
    built = AtlasSnapshot.build_from_sources([("policy.md", text.encode())], words)
    Atlas(built, words).save(root / ".atlas")
    intent = {"lineage_id": json.loads((root / ".atlas/manifest.json").read_bytes())["lineage_id"]}
    (root / ".atlas/living.v1.json").write_text(json.dumps({"provisional_onnx_target": intent}))

    place, args = parse_place("daemon", [str(root), "--poll-s", "0.2"], options=True)
    daemon = Daemon(place, vars(args) | {"onnx_model": path})
    thread = threading.Thread(target=daemon.run)
    thread.start()
    try:
        until(lambda: daemon.bundle, "the word index is served")
        notices = call(daemon, "atlas_map")[0]["coverage_gaps"]["notices"]
        assert len(notices) == 1 and "ONNX index was not finished" in notices[0] and why in notices[0]
        assert private not in notices[0] and "model.onnx" not in notices[0]
    finally:
        daemon.stop()
        thread.join(PATIENCE_S)
        assert not thread.is_alive()


def test_links_on_this_computer_keep_working(home, tmp_path, monkeypatch):
    snapshot = home / ".cache/huggingface/hub" / embed.BGE_ONNX_REPO / "snapshots/abc"
    model = install(snapshot, "onnx/model_quantized.onnx")
    link(monkeypatch, model, os.path.join("..", "..", "..", "blobs", "0123"))  # as the Hugging Face cache links to its blobs
    assert embed.local_bge_onnx() == model
    encoder = embed.make_bge_onnx_encoder(model)
    assert (encoder._onnx_path, encoder._tok_path) == (model, snapshot / "tokenizer.json") and encoder.model_id
    real = install(tmp_path / "models" / "real").parent
    link(monkeypatch, tmp_path / "short", str(real / "deep"))
    named = tmp_path / "short" / ".." / "model.onnx"  # beside what the link names, not beside the link
    assert embed.make_bge_onnx_encoder(named)._onnx_path == real / "model.onnx"
