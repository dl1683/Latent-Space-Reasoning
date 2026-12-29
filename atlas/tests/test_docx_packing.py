"""Paragraphs of a Word file that are given together: what follows the opened paragraph, each verified by itself, within fixed limits,
up to the first that must not be told, and nothing else changed."""
import contextlib
import copy
import dataclasses
import hashlib
import json
import os
import threading
import time
from html import escape
from types import SimpleNamespace

import pytest

from atlas import _open_guard, chunk, embed, extract, mcp_living, nli_worker
from atlas.daemon import MAX_ONE_EXTRACT, Daemon, PreviewTable, _Extract
from atlas.mcp_living import LONGEST_ID, MAX_OPEN_PARAGRAPHS, PARAGRAPHS_BUDGET, PDF_WAIT_S, LivingSession
from atlas.mcp_orient import _reply_text
from atlas.tests.test_mcp_living_v2a import docx, runs
from atlas.tests.test_v2d import SECRET, pdf, put, running, until
from atlas.traces import TraceStore, endpoint_key, make_ptr_id

NEW = {"following_paragraphs", "para_nav"}
# Of the tools and the instructions as they were before paragraphs were given together.
WIRE_CHARS, WIRE_SHA256 = (2703, 279), "e717ef7bebb9c0f0ad50b6ba980f081dd697b21b719d54f1414cc93092512123"
sha = lambda data: hashlib.sha256(data if isinstance(data, bytes) else data.encode()).hexdigest()
para = lambda text: text if text.startswith("<w:") else f'<w:p><w:r><w:t xml:space="preserve">{escape(text)}</w:t></w:r></w:p>'
said = lambda *texts: docx("".join(map(para, texts)))
clause = lambda n: f"Clause {n} is about pier {n} of the harbour."
long = lambda size, word="barge": " ".join(f"{word} {n}" for n in range(size))[:size - 1] + "."
CARD_HALVES = "Berth 4111 1111", "1111 1111 is free."
DIGEST = "Serial 9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08."  # only the guard of the index finds it
TOKEN = "Label glpat-abc12 is printed."  # only the guard of deliveries finds it
FILES = {
    "one.docx": said(clause(0)), "two.docx": said(clause(0), clause(1)),
    **{f"n{n}.docx": said(*map(clause, range(n))) for n in (11, 12, 13, 30)},
    "same.docx": said(*["The same clause."] * 5),
    "units.docx": said("Lead.", long(3000), "Between.", long(2500, "wharf"), "After."),
    "gaps.docx": docx(para("First.") + "<w:p/>" + para("   ") + "<w:tbl>" + "".join(
        "<w:tr>" + "".join(f"<w:tc>{para(cell) if cell else '<w:p/>'}</w:tc>" for cell in row) + "</w:tr>"
        for row in (("Pier", "Fee"), ("North", ""), ("South", "20"))) + "</w:tbl>" + "<w:p/>" + para("Last.")),
    "signs.docx": docx(para("Gr\u00f6\u00dfe \u8acb\u6c42 \U0001f680 ") + "<w:p><w:r><w:t>One</w:t><w:tab/><w:t>two</w:t><w:br/><w:t>three</w:t></w:r></w:p>"
                       + para("  \u0645\u0631\u062d\u0628\u0627 \U0001f469\u200d\U0001f680  ") + para('"Quoted" \\ back')),
    "huge.docx": said("Before.", long(5000), "Between.", long(20_000, "wharf"), "After."),
    "giant.docx": said("Before.", long(270_000), "After."),
    "quotes.docx": said("Lead.", *['"' * 300 + "\U0001f680" * 450] * 11), "rockets.docx": said("\U0001f680" * 6000, "After."),
    "index.docx": said("Before.", DIGEST, "After."), "delivery.docx": said("Before.", TOKEN, "After."),
    "split.docx": said("Before.", "token", "= " + SECRET, "After."), "card.docx": said("Before.", *CARD_HALVES, "After."),
    "tail.docx": said("Before.", long(6000) + f" password = {SECRET}", "After."),
    "tracked.docx": docx(para("Before.") + runs("The code is ", ("del", "password = hunter2"), "-Correct-Horse-9 now.") + para("After.")),
    "changes.docx": docx(runs("Payment is due in ", ("del", "thirty"), ("ins", "sixty"), " days.") + para("After.")),
    "book.pdf": pdf("Page one.", "Page two.", "Page three."), "notes.md": "# Notes\n\nCranes.\n",
}
HIDDEN = (SECRET, "Correct-Horse", "hunter2", "9f86d081", "glpat", "1111")


@pytest.fixture(autouse=True)
def words_only(monkeypatch, tmp_path):
    monkeypatch.setattr(Daemon, "_start_media", lambda self: False)
    for name in (embed.BGE_ONNX_ENV, nli_worker.MODEL_DIR_ENV):
        monkeypatch.setenv(name, str(tmp_path / "none"))


def certified(daemon):
    def done():
        b = daemon.bundle
        return daemon.state == "watching" and b and not b.tensions.needs_reconcile and b.previews.keys() >= set(map(int, b.pin.active_ids)) and b
    return until(done, "every file is read and judged")


@contextlib.contextmanager
def serving(root, *options):
    with running(root, "--encoder", "hash", *options) as daemon:
        certified(daemon)
        yield daemon


@pytest.fixture(scope="module")
def shared(tmp_path_factory):
    with pytest.MonkeyPatch.context() as patch:
        for name in (embed.BGE_ONNX_ENV, nli_worker.MODEL_DIR_ENV):
            patch.setenv(name, str(tmp_path_factory.mktemp("no-model") / "none"))
        patch.setattr(Daemon, "_start_media", lambda self: False)
        root = tmp_path_factory.mktemp("harbour")
        put(root, FILES)
        with serving(root) as daemon:
            yield daemon


@pytest.fixture
def daemon(shared):
    """The shared daemon with nothing opened yet; what a test changes in it is taken back."""
    shared.extracts.clear()
    shared.opens.clear()
    yield shared
    shared.__dict__.pop("current_bundle", None)
    shared.extracts.clear()


def serve(daemon, bundle):
    """Answer from `bundle` from now on. The writer would soon replace one that it did not publish itself."""
    daemon.current_bundle = lambda wait_s: bundle


def call(daemon, tool, rid=1, session="one", **arguments):
    line = json.dumps({"jsonrpc": "2.0", "id": rid, "method": "tools/call", "params": {"name": tool, "arguments": arguments}})
    text = _reply_text(LivingSession(daemon, session), line.encode())
    return json.loads(json.loads(text)["result"]["content"][0]["text"]), len(text.encode()) + 1


def units_of(b, sid, n=None):
    """The passages of a file, or of its paragraph with that number, in order."""
    found = [b.pin.pointers[u] for u in map(int, b.pin._generation.source_to_units[sid])]
    return found if n is None else [p for p in found if p.locator == f"docx:para={n}"]


def ptr(daemon, sid, n=0, unit=0):
    return make_ptr_id(daemon.bundle.cursor, units_of(daemon.bundle, sid, n)[unit].unit_id)


def opened(daemon, sid, n=0, unit=0, **more):
    return call(daemon, "atlas_open", ptr_id=ptr(daemon, sid, n, unit), **more)[0]


def texts(daemon, sid):
    """The number and text of every paragraph, straight from the file."""
    return {int(s.locator.rpartition("=")[2]): s.utf8_bytes.decode() for s in extract.extract_docx((daemon.root / sid).read_bytes()).segments}


def told(answer):
    """The numbers of the paragraphs in an answer, and why there are no more."""
    return [int(r["locator"].rpartition("=")[2]) for r in (
        {"locator": answer["unit_locator"]}, *answer.get("following_paragraphs", ()))], answer["para_nav"]["stop_reason"]


def check(daemon, sid, answer):
    """Everything an answer says of its paragraphs, against the file itself."""
    raw, b, all_of = (daemon.root / sid).read_bytes(), daemon.bundle, texts(daemon, sid)
    order, nav, (shown, why) = list(all_of), answer["para_nav"], told(answer)
    first = order.index(shown[0])
    assert shown == order[first:first + len(shown)] and len(shown) <= 12  # none is left out between them
    assert answer["text"] == all_of[shown[0]] and answer["file_sha256"] == sha(raw)
    for n, record in zip(shown[1:], answer.get("following_paragraphs", ()), strict=True):
        assert record == {"ptr_id": ptr(daemon, sid, n), "locator": f"{sid}#docx:para={n}", "utf8_start": 0, "utf8_end": len(all_of[n].encode()),
                          "extractor_spec_sha256": extract.spec_sha256(extract.docx_extractor_spec()),
                          "derived_span_sha256": sha(all_of[n]), "text": all_of[n]}
        span = extract.verify_derived_span(raw, file_sha256=answer["file_sha256"], locator=f"docx:para={n}", **{
            k: record[k] for k in ("extractor_spec_sha256", "utf8_start", "utf8_end", "derived_span_sha256")})
        assert span.decode() == record["text"]
    assert nav.keys() == {"paragraph_index", "last_paragraph_index", "next_ptr_id", "stop_reason"}
    assert (nav["paragraph_index"], nav["last_paragraph_index"]) == (shown[0], shown[-1])
    rest = order[first + len(shown):]
    assert (why == "end") == (not rest) and (nav["next_ptr_id"] is None) == (why in ("end", "withheld_neighbor"))
    if nav["next_ptr_id"]:
        assert nav["next_ptr_id"] == ptr(daemon, sid, rest[0]) and answer["gen_cursor"] == b.cursor
    return shown, why


class Doctored:
    """The passages of a generation, some of them changed (`None`: retired) or left out of their file."""

    def __init__(self, pin, changed=(), gone=()):
        self._pin, self._changed = pin, dict(changed)
        self.active_set = frozenset(map(int, pin.active_ids)) - {u for u, p in self._changed.items() if p is None}
        units = {sid: [int(u) for u in found if int(u) not in gone] for sid, found in pin._generation.source_to_units.items()}
        self._generation = SimpleNamespace(source_to_units=units)
        self.pointers = self

    def __getitem__(self, u):
        return self._changed.get(u) or self._pin.pointers[u]

    def __getattr__(self, name):
        return getattr(self._pin, name)


# --- 1. what every session pays for is unchanged ----------------------------------------------------

def test_the_tools_their_arguments_and_the_instructions_are_what_they_were(daemon):
    tools = json.dumps(mcp_living.TOOLS, separators=(",", ":"), ensure_ascii=False)
    assert (len(tools), len(mcp_living.INSTRUCTIONS)) == WIRE_CHARS and sum(WIRE_CHARS) == 2982
    assert sha(tools + mcp_living.INSTRUCTIONS) == WIRE_SHA256
    assert [t["name"] for t in mcp_living.TOOLS] == ["atlas_map", "atlas_open", "atlas_changes", "atlas_trace"]
    at = ptr(daemon, "n30.docx")
    for more in ({"max_pages": 2}, {"max_paragraphs": 2}, {"paragraph": 0}, {"scope": "paragraphs"}, {"max_chars": "9"}, {"max_pages": 0}):
        refused = call(daemon, "atlas_open", ptr_id=at, **more)[0]
        assert refused["error"] == "invalid_arguments" and not NEW & refused.keys()
    assert call(daemon, "atlas_open", pointer=at)[0] == call(daemon, "atlas_open", ptr_id=at)[0]


# --- 2. the opened paragraph is told as before -------------------------------------------------------

def test_without_the_two_new_fields_the_answer_is_what_it_was(daemon):
    for sid, n, unit in (("n30.docx", 3, 0), ("units.docx", 1, 1), ("signs.docx", 2, 0), ("one.docx", 0, 0), ("changes.docx", 0, 0)):
        answer, p, text = opened(daemon, sid, n, unit), units_of(daemon.bundle, sid, n)[unit], texts(daemon, sid)[n]
        assert list(answer)[-1] == "para_nav" and check(daemon, sid, answer)
        who, spec = {"author": "Kim", "date": "2026-01-02T00:00:00Z"}, extract.spec_sha256(extract.docx_extractor_spec())
        assert {k: v for k, v in answer.items() if k not in NEW} == {
            "gen_cursor": daemon.bundle.cursor, "ptr_id": ptr(daemon, sid, n, unit), "source_id": sid, "locator": f"{sid}#docx:para={n}",
            "unit_locator": f"{sid}#docx:para={n}", "file_sha256": sha((daemon.root / sid).read_bytes()),
            "span_sha256": sha(text.encode()[p.utf8_start:p.utf8_end]), "unit_span_sha256": p.derived_span_sha256,
            "returned_span_sha256": sha(text), "verified": True, "text": text,
            "scope": {"mode": "auto", "kind": "paragraph", "line_start": 0, "line_end": 0, "complete": True, "fallback_reason": None},
            "returned_span": {"locator": f"docx:para={n}", "utf8_start": 0, "utf8_end": len(text.encode()), "extractor_spec_sha256": spec},
            "truncated": False, "total_chars": len(text), "continuation": None,
            **({"track_changes": [{**who, "part_idx": 0, "deleted": "thirty"}, {**who, "part_idx": 1, "inserted": "sixty"}]}
               if sid == "changes.docx" else {})}


def test_the_passage_alone_and_other_files_have_no_new_fields(daemon, monkeypatch):
    alone = opened(daemon, "n30.docx", 3, scope="unit")
    assert not NEW & alone.keys() and alone["scope"]["kind"] == "unit" and alone["text"] == clause(3)
    monkeypatch.setattr(Daemon, "_findings_near", lambda *a: pytest.fail("this is for Word files only"))
    monkeypatch.setattr(Daemon, "_paragraphs_after", lambda *a: pytest.fail("this is for Word files only"))
    b = daemon.bundle
    pages = [make_ptr_id(b.cursor, p.unit_id) for p in units_of(b, "book.pdf")]
    several = call(daemon, "atlas_open", ptr_id=pages[0], max_pages=3)[0]
    assert [r["text"].strip() for r in (several, *several["following_pages"])] == ["Page one.", "Page two.", "Page three."]
    assert not NEW & several.keys() and [r["page_nav"]["next_page_ptr_id"] for r in several["following_pages"]] == [pages[2], None]
    assert not NEW & call(daemon, "atlas_open", ptr_id=make_ptr_id(b.cursor, units_of(b, "notes.md")[0].unit_id))[0].keys()


# --- 3. which paragraphs are given ------------------------------------------------------------------

@pytest.mark.parametrize("sid, first, shown, why", [
    ("one.docx", 0, 1, "end"), ("two.docx", 0, 2, "end"), ("two.docx", 1, 1, "end"), ("n11.docx", 0, 11, "end"), ("n12.docx", 0, 12, "end"),
    ("n13.docx", 0, 12, "paragraph_limit"), ("n13.docx", 1, 12, "end"), ("n30.docx", 0, 12, "paragraph_limit"),
    ("n30.docx", 17, 12, "paragraph_limit"), ("n30.docx", 18, 12, "end"), ("n30.docx", 29, 1, "end"), ("same.docx", 1, 4, "end")])
def test_as_many_paragraphs_as_there_are_up_to_twelve(daemon, sid, first, shown, why):
    answer = opened(daemon, sid, first)
    assert check(daemon, sid, answer) == (list(range(first, first + shown)), why)
    assert ("following_paragraphs" in answer) == (shown > 1)


def test_a_long_file_is_read_to_its_end_by_following_the_pointers(daemon):
    at, seen, calls = ptr(daemon, "n30.docx"), [], 0
    while at:
        answer, calls = call(daemon, "atlas_open", ptr_id=at)[0], calls + 1
        seen, at = seen + check(daemon, "n30.docx", answer)[0], answer["para_nav"]["next_ptr_id"]
    assert seen == list(range(30)) and calls == 3


def test_a_pointer_into_the_middle_of_a_paragraph_leads_on_from_its_end(daemon):
    assert len(units_of(daemon.bundle, "units.docx", 1)) > 2 and len(units_of(daemon.bundle, "units.docx", 3)) > 1
    answers = [opened(daemon, "units.docx", 1, unit, max_chars=16000) for unit in (0, 1, -1)]
    for answer in answers:
        assert check(daemon, "units.docx", answer) == ([1, 2, 3, 4], "end")  # the one of several passages is told once, and whole
    assert len({json.dumps([a[k] for k in NEW]) for a in answers}) == 1


def test_paragraphs_without_text_are_passed_over_and_cells_keep_their_order(daemon):
    answer = opened(daemon, "gaps.docx")
    assert check(daemon, "gaps.docx", answer) == ([0, 3, 4, 5, 7, 8, 10], "end")
    assert [r["text"] for r in answer["following_paragraphs"]] == ["Pier", "Fee", "North", "South", "20", "Last."]


def test_passages_that_overlap_make_a_paragraph_and_those_with_a_hole_do_not(daemon):
    b, text = daemon.bundle, texts(daemon, "units.docx")[3].encode()
    whole = units_of(b, "units.docx", 3)
    cut = lambda q, start, end: dataclasses.replace(q, utf8_start=start, utf8_end=end, derived_span_sha256=sha(text[start:end]))
    [one, two, *_], [a, c] = whole, (whole[0].utf8_end, whole[1].utf8_end)
    for spans, reached in ((((0, a), (a - 200, c)), True), (((0, a - 1), (a, c)), False), (((1, a), (a, c)), False), (((0, a), (0, a)), False)):
        serve(daemon, b._replace(pin=Doctored(b.pin, {q.unit_id: cut(q, *span) for q, span in zip((one, two), spans)})))
        shown, why = check(daemon, "units.docx", opened(daemon, "units.docx", 1, max_chars=16000)) if reached else told(
            opened(daemon, "units.docx", 1, max_chars=16000))
        assert (shown, why) == (([1, 2, 3, 4], "end") if reached else ([1, 2], "withheld_neighbor")), spans


# --- 4. limits --------------------------------------------------------------------------------------

def test_characters_are_counted_and_not_bytes(daemon):
    for sid in ("signs.docx", "n30.docx", "units.docx"):
        all_of = texts(daemon, sid)
        first, second, *_ = all_of
        size = len(all_of[first]) + len(all_of[second])
        assert check(daemon, sid, opened(daemon, sid, first, max_chars=size)) == ([first, second], "char_limit")
        assert check(daemon, sid, opened(daemon, sid, first, max_chars=size - 1)) == ([first], "char_limit")
        exact = opened(daemon, sid, first, max_chars=len(all_of[first]))
        assert check(daemon, sid, exact) == ([first], "char_limit") and not exact["truncated"]  # and it says where to go on
        cut = opened(daemon, sid, first, max_chars=len(all_of[first]) - 1)
        assert cut["truncated"] and not NEW & cut.keys() and cut["continuation"]
    assert check(daemon, "signs.docx", opened(daemon, "signs.docx"))[1] == "end"


def test_paragraphs_that_are_too_long_are_named_or_cut_but_never_given_in_part(daemon):
    assert check(daemon, "huge.docx", opened(daemon, "huge.docx")) == ([0], "char_limit")
    assert check(daemon, "huge.docx", opened(daemon, "huge.docx", max_chars=16000)) == ([0, 1, 2], "char_limit")
    assert check(daemon, "huge.docx", opened(daemon, "huge.docx", max_chars=10 ** 9)) == ([0, 1, 2], "char_limit")
    for sid, n, why in (("huge.docx", 1, None), ("giant.docx", 1, "size_limit")):
        cut = opened(daemon, sid, n)
        assert not NEW & cut.keys() and cut["continuation"]["next_ptr_id"] and cut["scope"]["fallback_reason"] == why and not cut["scope"]["complete"]
    assert check(daemon, "giant.docx", opened(daemon, "giant.docx", max_chars=16000)) == ([0], "char_limit")


@pytest.mark.parametrize("sid", ["quotes.docx", "signs.docx", "n30.docx"])
def test_the_reply_line_is_measured_as_it_is_sent(daemon, monkeypatch, sid):
    usual, size = call(daemon, "atlas_open", rid=LONGEST_ID, ptr_id=ptr(daemon, sid), max_chars=16000)
    assert size <= PARAGRAPHS_BUDGET == 65_536 and check(daemon, sid, usual)
    assert usual["para_nav"]["stop_reason"] == {"quotes.docx": "byte_limit", "signs.docx": "end", "n30.docx": "paragraph_limit"}[sid]
    shown = len(told(usual)[0])
    monkeypatch.setattr(mcp_living, "PARAGRAPHS_BUDGET", size)
    assert call(daemon, "atlas_open", rid=LONGEST_ID, ptr_id=ptr(daemon, sid), max_chars=16000)[0] == usual  # it fits exactly
    while size:
        monkeypatch.setattr(mcp_living, "PARAGRAPHS_BUDGET", size - 1)  # one byte too long
        for rid in (LONGEST_ID, 1):  # what is told does not depend on the id of the request
            less, now = call(daemon, "atlas_open", rid=rid, ptr_id=ptr(daemon, sid), max_chars=16000)
            assert now <= size - 1 or not NEW & less.keys()
        if NEW & less.keys():
            assert check(daemon, sid, less) == (list(texts(daemon, sid))[:shown - 1], "byte_limit")
            shown -= 1
            size = call(daemon, "atlas_open", rid=LONGEST_ID, ptr_id=ptr(daemon, sid), max_chars=16000)[1]
        else:
            assert shown == 1 and less == {k: v for k, v in usual.items() if k not in NEW}
            size = 0


def test_an_opened_paragraph_that_fills_the_reply_is_told_as_before(daemon):
    answer, size = call(daemon, "atlas_open", ptr_id=ptr(daemon, "rockets.docx"), max_chars=16000)
    assert size > PARAGRAPHS_BUDGET and answer["scope"]["complete"] and not NEW & answer.keys() and answer["text"] == "\U0001f680" * 6000


# --- 5. every paragraph is verified by itself --------------------------------------------------------

@pytest.mark.parametrize("change", [
    {"derived_span_sha256": "0" * 64}, {"derived_span_sha256": None}, {"locator": "docx:para=4"}, {"locator": "docx:para=2"}, {"locator": "pdf:page=3"},
    {"utf8_start": 1}, {"utf8_start": None}, {"utf8_end": 5}, {"utf8_end": 10 ** 6}, {"source_id": "n13.docx"}, {"file_sha256": "0" * 64},
    {"extractor_spec_sha256": "0" * 64}, {"unit_id": 10 ** 6}, None, "missing"], ids=str)
@pytest.mark.parametrize("sid, n, unit", [("n30.docx", 3, 0), ("units.docx", 3, 1)], ids=["whole", "second-passage"])
def test_a_wrong_or_missing_passage_ends_the_row_before_it(daemon, sid, n, unit, change):
    b, q = daemon.bundle, units_of(daemon.bundle, sid, n)[unit]
    alone = opened(daemon, sid, 1, max_chars=16000)
    assert n in told(alone)[0]
    pin = Doctored(b.pin, gone={q.unit_id}) if change == "missing" else Doctored(b.pin, {q.unit_id: change and dataclasses.replace(q, **change)})
    serve(daemon, b._replace(pin=pin))
    shown = [1] if change == {"locator": "docx:para=2"} and unit == 0 else [1, 2]  # said to go on with a passage that is not its own
    for warm in (True, False):
        answer = opened(daemon, sid, 1, max_chars=16000)
        assert told(answer) == (shown, "withheld_neighbor") and answer["para_nav"]["next_ptr_id"] is None
        assert {k: v for k, v in answer.items() if k not in NEW} == {k: v for k, v in alone.items() if k not in NEW}
        daemon.extracts.clear()


def test_text_that_was_changed_where_it_is_kept_is_never_given(daemon):
    opened(daemon, "n30.docx")
    [(key, kept)] = daemon.extracts._kept.items()
    daemon.extracts._kept[key] = kept._replace(joined=kept.joined.replace(b"pier 4 ", b"PIER 4 "))
    answer = opened(daemon, "n30.docx", 2)
    assert told(answer) == ([2, 3], "withheld_neighbor") and "PIER" not in json.dumps(answer)


class Broken:
    """A record of a passage that says nothing of it."""


@pytest.mark.parametrize("what", ["missing", "empty", "number", "list", "none", "other-grammar"])
def test_a_damaged_record_ends_the_row_before_it(daemon, what):
    b = daemon.bundle
    q = units_of(b, "n30.docx", 4)[0]
    at = {"number": 7, "list": ["docx:para=4"], "none": None, "other-grammar": "docx:para=four"}

    class Pin(Doctored):
        def __getitem__(self, u):
            if u == q.unit_id and what == "missing":
                raise KeyError(u)
            return Broken() if u == q.unit_id and what == "empty" else super().__getitem__(u)

    pin = Pin(b.pin, {q.unit_id: SimpleNamespace(**{**{f.name: getattr(q, f.name) for f in dataclasses.fields(q)}, "locator": at[what]})}
              if what in at else ())
    serve(daemon, b._replace(pin=pin))
    answer = opened(daemon, "n30.docx", 1)
    assert told(answer) == ([1, 2, 3], "withheld_neighbor") and answer["para_nav"]["next_ptr_id"] is None and answer["text"] == clause(1)
    assert len(daemon.opened("one")) == 3 and told(opened(daemon, "n30.docx", 3)) == ([3], "withheld_neighbor")


# --- 6. either guard is enough ----------------------------------------------------------------------

@pytest.mark.parametrize("sid, sealed", [("index.docx", {1}), ("delivery.docx", {1}), ("split.docx", {1, 2}), ("card.docx", {1, 2}),
                                         ("tail.docx", {1}), ("tracked.docx", {1})])
@pytest.mark.parametrize("forged", [False, True], ids=["as-saved", "forged"])
def test_a_protected_paragraph_ends_the_row_and_is_not_named(daemon, sid, sealed, forged):
    b, everything = daemon.bundle, texts(daemon, sid)
    if forged:  # what was saved says that all of it is clean
        serve(daemon, b._replace(clean_units=frozenset(map(int, b.pin.active_ids)), withheld={s: frozenset() for s in b.withheld}))
    said_of = []
    for n in everything:
        for more in ({}, {"max_chars": 1}, {"max_chars": len(everything[n])}, {"max_chars": 16000}):
            answer = opened(daemon, sid, n, **more)
            said_of.append(answer)
            if n in sealed:
                assert answer["error"] == "secret_refused" and answer.keys() == {"error", "hint", "source_id", "reason"}
            elif more != {"max_chars": 1}:
                assert told(answer) == ([n], "withheld_neighbor" if n + 1 in sealed else "end") and answer["para_nav"]["next_ptr_id"] is None
    assert not any(word in json.dumps(said_of) for word in HIDDEN)
    assert {key[0] for key in daemon.opened("one")} == {sid} and {key[1] for key in daemon.opened("one")} == {
        units_of(b, sid, n)[0].unit_id for n in everything if n not in sealed}


def test_what_either_guard_finds_is_refused_by_every_way_to_it(daemon):
    found = lambda text: (bool(_open_guard.scan_secret_byte_intervals(text.encode())), bool(chunk.redact_source_bytes_v3(text.encode())[1]))
    assert found(DIGEST) == (False, True) and found(TOKEN) == (True, False)
    assert found("\n\n".join(CARD_HALVES)) == (False, False) and not _open_guard.is_clean_passage("\n\n".join(CARD_HALVES).encode(), 0, 9)
    for sid, sealed in {"card.docx": {1, 2}, "index.docx": {1}, "delivery.docx": {1}, "split.docx": {1, 2}}.items():
        for n in texts(daemon, sid):
            told_of = [opened(daemon, sid, n), opened(daemon, sid, n, scope="unit"),
                       call(daemon, "atlas_trace", kind="confirmed", pointers=[ptr(daemon, sid, n)])[0]]
            assert [r.get("error") for r in told_of] == ["secret_refused" if n in sealed else None] * 3, (sid, n)
            assert not any(word in json.dumps(told_of) for word in HIDDEN)
        assert {key[1] for key in daemon.opened("one")} == {units_of(daemon.bundle, sid, n)[0].unit_id for n in texts(daemon, sid) if n not in sealed}
        daemon.opens.clear()


KEY = "-----BEGIN X509 PRIVATE KEY-----", *["MIIEpAIBAAKCAQEA" * 40] * 30, "-----END X509 PRIVATE KEY-----"  # over 19 KB, and not known to the other guard


def near(texts, n):
    """The bytes of a document of these paragraphs, where the one with that number is, and what is found when it is opened."""
    at = [0]
    for text in texts:
        at.append(at[-1] + len(text.encode()) + 2)
    joined, span = "\n\n".join(texts).encode(), (at[n], at[n + 1] - 2)
    return any(_open_guard.project_intervals(Daemon._findings_near(joined, (), *span), [span]))


def test_a_part_of_a_long_document_is_judged_as_the_whole_would_be():
    prose = [f"Clause {n}. Gr\u00f6\u00dfe \u8acb\u6c42 of berth {n}." for n in range(900)]
    for secret in ((DIGEST,), CARD_HALVES, ("password:", SECRET), ("Fee 4111 1111", "1111 1111.")):
        for at in (0, 450, 900 - len(secret)):
            texts = [*prose[:at], *secret, *prose[at + len(secret):]]
            joined, starts = chunk.derived_logical_document([SimpleNamespace(utf8_bytes=t.encode()) for t in texts])
            whole = _open_guard._coalesce(list(chunk.redact_source_bytes_v3(joined)[1]))
            whole = _open_guard._coalesce([*whole, *_open_guard._folded_findings(joined, whole), *_open_guard._folded_cards(joined)])
            for n in {0, *range(max(at - 2, 0), min(at + 4, 900)), 899}:
                span = starts[n], starts[n] + len(texts[n].encode())
                assert near(texts, n) == any(_open_guard.project_intervals(whole, [span])), (secret, at, n)
            assert all(near(texts, n) for n in range(at, at + len(secret)))


def test_a_cut_in_the_text_before_does_not_seal_what_follows():
    lead, tail = "x" * 50 + " mytoken: ", "berth " * 1400
    for cut in range(len(lead) - 12, len(lead)):  # what is near the harbour begins here, once just before `token:`
        texts = [lead + tail[:8192 - 2 - len(lead) + cut], "The harbour."]
        assert not near(texts, 1), cut
        begins = len("\n\n".join(texts)) - len(texts[1]) - 8192
        assert begins == cut and _open_guard._folded_findings("\n\n".join(texts)[len(lead) - 7:].encode(), ())  # and it would be found


def test_a_private_key_longer_than_what_is_read_near_a_paragraph_is_withheld_whole(tmp_path):
    assert not _open_guard.scan_secret_byte_intervals("\n\n".join(KEY).encode()) and sum(map(len, KEY)) > 2 * 8192 + 1000
    put(tmp_path / "keys", {"key.docx": said("Before.", *KEY, "After.")})
    with serving(tmp_path / "keys") as other:
        for n in range(len(KEY) + 2):
            for scope in ("auto", "unit"):
                assert opened(other, "key.docx", n, scope=scope).get("error") == (None if n in (0, len(KEY) + 1) else "secret_refused"), n


def fail(*_a, **_k):
    raise RuntimeError(f"password = {SECRET}")


@pytest.mark.parametrize("module, name", [(_open_guard, "_scan_secret_char_intervals"), (chunk, "redact_source_bytes_v3"),
                                          (_open_guard, "_folded_findings"), (_open_guard, "_folded_cards")])
def test_a_search_that_fails_refuses_the_file_and_is_not_kept(daemon, monkeypatch, module, name):
    for scope in ("auto", "unit"):
        with monkeypatch.context() as patch:
            patch.setattr(module, name, fail)
            refused = opened(daemon, "n30.docx", scope=scope)
            assert refused["error"] == "secret_refused" and refused.keys() == {"error", "hint", "source_id", "reason"}
        assert len(daemon.extracts) == 0 and not daemon.opened("one")
    assert told(opened(daemon, "n30.docx"))[0] == list(range(12)) and len(daemon.extracts) == 1


def test_a_look_at_one_paragraph_that_fails_or_finds_something_ends_the_row(daemon, monkeypatch):
    clean, looked = _open_guard.is_clean_passage, []
    monkeypatch.setattr(_open_guard, "is_clean_passage", lambda data, a, b: looked.append(data[a:b].decode()) or data[a:b] != clause(4).encode())
    for _ in ("cold", "warm"):
        assert told(opened(daemon, "n30.docx", 1)) == ([1, 2, 3], "withheld_neighbor")
        assert looked == [clause(2), clause(3), clause(4)]  # nothing after it is looked at
        looked.clear()
    monkeypatch.setattr(_open_guard, "is_clean_passage", lambda data, a, b: looked.append((a, b, data)) or clean(data, a, b))
    opened(daemon, "n30.docx", 1)
    assert {data for *_, data in looked} == {b"\n\n".join(t.encode() for t in texts(daemon, "n30.docx").values())} and len(looked) == 12
    monkeypatch.setattr(_open_guard, "is_clean_passage", fail)
    assert told(opened(daemon, "n30.docx", 1)) == ([1], "withheld_neighbor")


def test_a_protected_paragraph_beyond_a_limit_is_not_named(daemon, tmp_path):
    put(tmp_path / "limits", {"twelve.docx": said(*map(clause, range(12)), TOKEN, "After."), "chars.docx": said("Before.", TOKEN * 3, "After.")})
    with serving(tmp_path / "limits") as other:
        for sid, shown, more in (("twelve.docx", list(range(12)), {}), ("chars.docx", [0], {"max_chars": 8})):
            answer = opened(other, sid, **more)
            assert told(answer) == (shown, "withheld_neighbor") and answer["para_nav"]["next_ptr_id"] is None


# --- 7. what was saved or kept is only ever a further reason to stop ----------------------------------

def test_saved_verdicts_can_withhold_but_never_give(daemon):
    b, sid = daemon.bundle, "n30.docx"
    second = units_of(b, "units.docx", 3)[1].unit_id
    ends = lambda **more: (serve(daemon, b._replace(**more)), opened(daemon, sid, max_chars=16000))[1]
    assert told(ends(clean_units=b.clean_units - {units_of(b, sid, 5)[0].unit_id})) == (list(range(5)), "withheld_neighbor")
    assert told(ends(withheld={**b.withheld, sid: frozenset({"docx:para=7"})})) == (list(range(7)), "withheld_neighbor")
    assert told(ends(withheld={**b.withheld, sid: frozenset({_open_guard.EVERY_PART})})) == ([0], "withheld_neighbor")
    serve(daemon, b._replace(clean_units=b.clean_units - {second}))  # any passage of the paragraph counts
    assert told(opened(daemon, "units.docx", 1, max_chars=16000)) == ([1, 2], "withheld_neighbor")


def test_without_verdicts_only_the_opened_paragraph_is_given(daemon):
    b = daemon.bundle
    usual = opened(daemon, "n30.docx", 2)
    for saved in (None, {}, {s: at for s, at in b.withheld.items() if s != "n30.docx"}):
        serve(daemon, b._replace(withheld=saved, clean_units=frozenset(), previews={}))
        assert opened(daemon, "n30.docx", 2) == {k: v for k, v in usual.items() if k not in NEW}
        assert opened(daemon, "index.docx", 1)["error"] == "secret_refused"  # which does not depend on them
    serve(daemon, b)
    assert opened(daemon, "n30.docx", 2) == usual


def test_a_file_is_judged_once_and_again_by_other_rules(daemon, monkeypatch):
    judged, guard = [], _open_guard.guard_document
    monkeypatch.setattr(_open_guard, "guard_document", lambda raw, **more: judged.append(more["source_id"]) or guard(raw, **more))
    first = opened(daemon, "n30.docx", 4)
    assert judged == ["n30.docx"] and opened(daemon, "n30.docx", 4) == first and opened(daemon, "n30.docx", 9, scope="unit")["verified"]
    assert judged == ["n30.docx"]
    monkeypatch.setattr(_open_guard, "GUARD_VERSION", "other rules")
    assert opened(daemon, "n30.docx", 4) == first and judged == ["n30.docx"] * 2


def test_what_is_found_near_a_paragraph_is_found_again_each_time_and_not_kept(daemon, monkeypatch):
    for _ in ("cold", "warm"):
        assert opened(daemon, "card.docx", 1)["error"] == "secret_refused"
    [kept] = daemon.extracts._kept.values()
    assert not kept.withheld and not kept.secrets and daemon.extracts.size == kept.size and _Extract(b"x", (), ()).size == 1


# --- 8. nothing is told of what was replaced meanwhile ------------------------------------------------

@pytest.mark.parametrize("what", ["edit", "removal"])
def test_a_file_that_changes_while_it_is_opened_is_stale(tmp_path, monkeypatch, what):
    root = tmp_path / "race"
    put(root, {"a.docx": FILES["n30.docx"], "notes.md": "Cranes.\n"})
    with serving(root) as daemon:
        first, at = daemon.bundle, ptr(daemon, "a.docx")

        def meanwhile(self, *_args):
            put(root, {"a.docx": said("Another text.")}) if what == "edit" else (root / "a.docx").unlink()
            until(lambda: daemon.bundle.generation != first.generation, "the change is served")

        monkeypatch.setattr(Daemon, "buffer_coaccess", meanwhile)
        stale = call(daemon, "atlas_open", ptr_id=at)[0]
        assert stale["error"] == "stale_cursor" and "Clause" not in json.dumps(stale) and not NEW & stale.keys()
        assert not daemon.opened("one") and stale["current_cursor"] == daemon.bundle.cursor


@pytest.mark.parametrize("n, unit", [(3, 1), (1, 2), (4, 0)], ids=["second-passage", "beside-the-opened-one", "only-named"])
@pytest.mark.parametrize("change", [{"derived_span_sha256": "0" * 64}, {"utf8_start": 1}, {"locator": "docx:para=9"}, None], ids=str)
def test_every_passage_an_answer_rests_on_is_looked_at_again(daemon, monkeypatch, n, unit, change):
    b, q = daemon.bundle, units_of(daemon.bundle, "units.docx", n)[unit]
    room = sum(len(t) for i, t in texts(daemon, "units.docx").items() if i in (1, 2, 3))
    usual = opened(daemon, "units.docx", 1, max_chars=room)
    assert told(usual) == ([1, 2, 3], "char_limit") and usual["para_nav"]["next_ptr_id"] == ptr(daemon, "units.docx", 4)
    daemon.opens.clear()

    def meanwhile(self, *_args):
        serve(self, b._replace(pin=Doctored(b.pin, {q.unit_id: change and dataclasses.replace(q, **change)})))

    monkeypatch.setattr(Daemon, "buffer_coaccess", meanwhile)
    stale = opened(daemon, "units.docx", 1, max_chars=room)
    assert stale["error"] == "stale_cursor" and "barge" not in json.dumps(stale) and not daemon.opened("one")


@pytest.mark.parametrize("why", ["byte-budget", "no-verdicts", "cut"])
def test_the_other_passages_of_the_opened_paragraph_count_also_when_nothing_follows_it(daemon, monkeypatch, why):
    b = daemon.bundle
    limits = {"max_chars": 2000 if why == "cut" else 16000}
    if why == "byte-budget":
        monkeypatch.setattr(mcp_living, "PARAGRAPHS_BUDGET", 10)
    elif why == "no-verdicts":
        b = b._replace(withheld={}, clean_units=frozenset())
    serve(daemon, b)
    usual = opened(daemon, "units.docx", 1, **limits)
    assert "barge" in usual["text"] and not NEW & usual.keys() and usual["truncated"] == (why == "cut")
    for q in units_of(b, "units.docx", 1)[1:]:
        for change in (None, {"unit_id": q.unit_id + 1}, {"derived_span_sha256": "0" * 64}):
            serve(daemon, b)
            daemon.opens.clear()
            with monkeypatch.context() as patch:
                patch.setattr(Daemon, "buffer_coaccess", lambda self, *_: serve(self, b._replace(
                    pin=Doctored(b.pin, {q.unit_id: change and dataclasses.replace(q, **change)}))))
                stale = opened(daemon, "units.docx", 1, **limits)
            assert stale["error"] == "stale_cursor" and "barge" not in json.dumps(stale) and not daemon.opened("one"), change


WRONG = {"retired": None, "misnumbered": {"unit_id": 10 ** 6}, "of-other-text": {"derived_span_sha256": "0" * 64}}


@pytest.mark.parametrize("change", WRONG)
def test_every_passage_of_the_paragraph_that_is_only_named_is_looked_at_again(daemon, monkeypatch, change):
    b, named = daemon.bundle, units_of(daemon.bundle, "units.docx", 3)
    usual = opened(daemon, "units.docx", 1, max_chars=3008)
    assert told(usual) == ([1, 2], "char_limit") and usual["para_nav"]["next_ptr_id"] == ptr(daemon, "units.docx", 3) and len(named) > 2
    assert {key[1] for key in daemon.opened("one")} == {units_of(b, "units.docx", n)[0].unit_id for n in (1, 2)}  # none of those named
    for q in named:
        wrong = WRONG[change] and dataclasses.replace(q, **WRONG[change])
        serve(daemon, b)
        daemon.opens.clear()
        with monkeypatch.context() as patch:
            patch.setattr(Daemon, "buffer_coaccess", lambda self, *_: serve(self, b._replace(pin=Doctored(b.pin, {q.unit_id: wrong}))))
            stale = opened(daemon, "units.docx", 1, max_chars=3008)
        assert stale["error"] == "stale_cursor" and not NEW & stale.keys() and "barge" not in json.dumps(stale) and not daemon.opened("one")


@pytest.mark.parametrize("why", ["usual", "byte-budget", "no-verdicts", "cut"])
@pytest.mark.parametrize("change", [*WRONG, "of-another-paragraph", "with-a-hole", "missing"])
def test_a_paragraph_with_a_wrong_passage_from_the_start_is_refused_whatever_else_is_told(daemon, monkeypatch, why, change):
    b, limits = daemon.bundle, {"max_chars": 2000 if why == "cut" else 16000}
    if why == "byte-budget":
        monkeypatch.setattr(mcp_living, "PARAGRAPHS_BUDGET", 10)
    elif why == "no-verdicts":
        b = b._replace(withheld={}, clean_units=frozenset(), previews={})
    serve(daemon, b)
    whole = units_of(b, "units.docx", 1)
    assert "barge" in opened(daemon, "units.docx", 1, **limits)["text"] and len(whole) > 2
    for i, q in enumerate(whole):
        fields = {**WRONG, "of-another-paragraph": {"locator": "docx:para=9"}, "with-a-hole": {"utf8_start": q.utf8_start + 1}}.get(change)
        pin = Doctored(b.pin, gone={q.unit_id}) if change == "missing" else Doctored(b.pin, {
            q.unit_id: fields and dataclasses.replace(q, **fields)})
        serve(daemon, b._replace(pin=pin))
        for unit in {0, 1, len(whole) - 1} - {i}:  # opened by the number of one that is as it was
            daemon.opens.clear()
            at = make_ptr_id(b.cursor, whole[unit].unit_id)
            refused = call(daemon, "atlas_open", ptr_id=at, **limits)[0]
            assert refused["error"] == "stale_cursor" and "barge" not in json.dumps(refused) and not daemon.opened("one"), (i, unit)
            assert call(daemon, "atlas_open", ptr_id=at, scope="unit")[0]["verified"]  # which tells of no other passage


def test_a_retired_passage_counts_also_where_others_overlap_it(daemon):
    b, text = daemon.bundle, texts(daemon, "units.docx")[1].encode()
    first, second, *_ = whole = units_of(b, "units.docx", 1)
    longer = dataclasses.replace(first, utf8_end=second.utf8_end, derived_span_sha256=sha(text[:second.utf8_end]))
    at = make_ptr_id(b.cursor, whole[-1].unit_id)
    serve(daemon, b._replace(pin=Doctored(b.pin, {first.unit_id: longer})))
    assert call(daemon, "atlas_open", ptr_id=at, max_chars=16000)[0]["text"] == text.decode()
    daemon.opens.clear()
    serve(daemon, b._replace(pin=Doctored(b.pin, {first.unit_id: longer, second.unit_id: None})))
    assert call(daemon, "atlas_open", ptr_id=at, max_chars=16000)[0]["error"] == "stale_cursor" and not daemon.opened("one")


@pytest.mark.parametrize("n", [1, 3, 4], ids=["opened", "following", "only-named"])
@pytest.mark.parametrize("when", ["meanwhile", "from-the-start"])
def test_a_passage_under_the_number_of_another_is_refused(daemon, monkeypatch, n, when):
    b, q = daemon.bundle, units_of(daemon.bundle, "units.docx", n)[0]
    room = sum(len(t) for i, t in texts(daemon, "units.docx").items() if i in (1, 2, 3))
    wrong = b._replace(pin=Doctored(b.pin, {q.unit_id: dataclasses.replace(q, unit_id=units_of(b, "n30.docx", 7)[0].unit_id)}))
    if when == "meanwhile":
        monkeypatch.setattr(Daemon, "buffer_coaccess", lambda self, *_: serve(self, wrong))
    at = ptr(daemon, "units.docx", 1)
    if when == "from-the-start":
        serve(daemon, wrong)
    answer = call(daemon, "atlas_open", ptr_id=at, max_chars=room)[0]
    if when == "meanwhile" or n == 1:
        assert answer["error"] == "stale_cursor" and "barge" not in json.dumps(answer) and not daemon.opened("one")
    else:
        assert told(answer) == (list(range(1, n)), "withheld_neighbor") and answer["para_nav"]["next_ptr_id"] is None


# --- 9. what counts as opened -----------------------------------------------------------------------

def test_exactly_the_paragraphs_that_were_given_can_be_confirmed(daemon, monkeypatch):
    b, noted, buffer = daemon.bundle, [], TraceStore.buffer_coaccess
    monkeypatch.setattr(TraceStore, "buffer_coaccess", lambda self, gen, sid, **more: noted.append((gen, sid, more["session"])) or buffer(
        self, gen, sid, **more))
    room = sum(len(t) for i, t in texts(daemon, "units.docx").items() if i in (1, 2, 3))
    answer = opened(daemon, "units.docx", 1, 1, max_chars=room, session="reader")
    given = [answer["ptr_id"], *(r["ptr_id"] for r in answer["following_paragraphs"])]
    assert noted == [(b.generation, "units.docx", "reader")]  # once, however many there are
    assert daemon.opened("reader") == {endpoint_key(mcp_living._unit_ref(b, units_of(b, "units.docx", n)[unit])) for n, unit in ((1, 1), (2, 0), (3, 0))}
    confirm = lambda *pointers, session="reader": call(daemon, "atlas_trace", kind="confirmed", pointers=list(pointers), session=session)[0]
    refused = [answer["para_nav"]["next_ptr_id"], ptr(daemon, "units.docx", 1, 0), ptr(daemon, "units.docx", 3, 1), ptr(daemon, "units.docx", 0)]
    for at in refused:
        assert confirm(at)["error"] == confirm(*given, at)["error"] == "unverified"
    assert confirm(*given, session="another")["error"] == "unverified"
    assert confirm(*given)["status"] == "recorded"


def test_a_refused_or_shortened_answer_earns_nothing_more(daemon):
    assert opened(daemon, "split.docx", 1)["error"] == "secret_refused" and not daemon.opened("one")
    opened(daemon, "n30.docx", 1, max_chars=len(clause(1)))
    assert {key[1] for key in daemon.opened("one")} == {units_of(daemon.bundle, "n30.docx", 1)[0].unit_id}


# --- 10. older indexes, restarts and cost ------------------------------------------------------------

def evidence(daemon, sid):
    """All answers about a file, without what names the generation."""
    out = []
    for n in texts(daemon, sid):
        answer = copy.deepcopy(opened(daemon, sid, n))
        for record in (answer, answer.get("para_nav", {}), *answer.get("following_paragraphs", ())):
            for name in ("ptr_id", "next_ptr_id"):
                if record.get(name):
                    u = daemon.bundle.pin.pointers[int(record[name].rpartition("_")[2])]
                    record[name] = u.locator, u.utf8_start
        out.append({k: v for k, v in answer.items() if k != "gen_cursor"})
    return out


def test_an_index_that_exists_already_gives_the_same_and_is_not_changed(tmp_path, monkeypatch):
    names = ("n13.docx", "units.docx", "gaps.docx", "split.docx", "index.docx")
    for name in ("old", "new"):
        put(tmp_path / name, {sid: FILES[sid] for sid in names})
    with serving(tmp_path / "old") as daemon:
        first, cursor = [evidence(daemon, sid) for sid in names], daemon.bundle.cursor
        assert [evidence(daemon, sid) for sid in names] == first  # and again, from what is kept
    index = tmp_path / "old" / ".atlas"
    saved = json.loads((index / PreviewTable.FILENAME).read_bytes())["payload"]
    assert saved["schema"] == PreviewTable.SCHEMA == "atlas.previews.v4" and saved["preview_guard_version"] == "open-guard-v3"
    assert "docx_xml_v1" in json.dumps(extract.docx_extractor_spec())
    files = lambda: {str(f.relative_to(index)): sha(f.read_bytes()) for f in index.rglob("*") if f.is_file() and f.suffix in (".npy", ".npz", ".bin")
                     or f.name in ("manifest.json", PreviewTable.FILENAME)}
    before = files()
    with serving(tmp_path / "old") as daemon:  # after a restart
        assert daemon.bundle.cursor == cursor and [evidence(daemon, sid) for sid in names] == first
    assert files() == before and "manifest.json" in before
    (index / PreviewTable.FILENAME).unlink()  # an index without verdicts: they are made while the folder is quiet
    with serving(tmp_path / "old") as daemon:
        assert daemon.bundle.cursor == cursor and [evidence(daemon, sid) for sid in names] == first
    with serving(tmp_path / "new") as daemon:
        assert [evidence(daemon, sid) for sid in names] == first


def test_one_reading_one_extraction_and_little_work_for_every_further_opening(tmp_path, monkeypatch):
    psutil = pytest.importorskip("psutil")
    lines = [f"Clause {n}. The tenant of berth {n} keeps the quay clean and tells the harbour master of any damage to it." for n in range(3000)]
    put(tmp_path / "large", {"large.docx": said(*lines)})
    with serving(tmp_path / "large") as daemon:
        made, read, sought, reader = [], [], [], threading.get_ident()
        for module, name, seen in ((extract, "extract_docx", made), (chunk, "_read_scanned_file", read), (chunk, "redact_source_bytes_v3", sought)):
            monkeypatch.setattr(module, name, lambda data, *a, _real=getattr(module, name), _seen=seen, **k: (
                _seen is not read or threading.get_ident() == reader) and _seen.append(data) or _real(data, *a, **k))  # the writer reads too
        at = [ptr(daemon, "large.docx", n) for n in (0, 1500, 2990)]

        def timed(ptr_id):
            read.clear()
            sought.clear()
            began = time.perf_counter()
            answer = call(daemon, "atlas_open", ptr_id=ptr_id)[0]
            assert len(read) == 1 and len(made) == 1 and answer["para_nav"]
            return time.perf_counter() - began, answer

        cold, first = timed(at[0])
        assert max(map(len, sought)) < 40_000  # the guard of the index does not even then read the whole document
        warm = []
        for ptr_id in at * 3:
            took, answer = timed(ptr_id)
            warm.append(took)
            assert max(map(len, sought)) < 40_000
        assert timed(at[0])[1] == first and len(daemon.extracts) == 1
        mine = psutil.Process()
        used = sum(p.memory_info().rss for p in (mine, *mine.children(recursive=True)))
        print(f"\ncold {cold:.3f} s, warm {sorted(warm)[len(warm) // 2]:.3f} s, {used / 2 ** 20:.0f} MiB, kept {daemon.extracts.size} bytes")
        assert cold < 20 and sorted(warm)[len(warm) // 2] < 2 and used < 2 * 2 ** 30
        assert os.environ.get("CUDA_VISIBLE_DEVICES", "-1") == "-1"


def serve_large(daemon, monkeypatch, sid, size):
    """Serve a Word file of so many bytes, a short paragraph a line. Returns its paragraphs and their pointers."""
    line = "Clause {0}. The tenant of berth {0} keeps the quay clean and tells the harbour master of any damage to it."
    lines = [line.format(n) for n in range(size // len(line.format(10_000)))]
    return lines, serve_lines(daemon, monkeypatch, sid, lines)


def serve_lines(daemon, monkeypatch, sid, lines):
    """Serve a Word file of these paragraphs as if it had been indexed, which takes a minute for a large one. Everything that is
    done to open it is done. Returns their pointers."""
    b, like, first = daemon.bundle, units_of(daemon.bundle, "n30.docx")[0], 10 ** 6
    raw = said(*lines)
    file_sha256 = sha(raw)
    passages = {first + n: dataclasses.replace(like, unit_id=first + n, source_id=sid, locator=f"docx:para={n}", utf8_start=0, utf8_end=len(t.encode()),
                                               file_sha256=file_sha256, derived_span_sha256=sha(t)) for n, t in enumerate(lines)}
    pin = Doctored(b.pin, passages)
    pin.active_set |= passages.keys()
    pin.source_obs = {**b.pin.source_obs, sid: {**b.pin.source_obs["n30.docx"], "content_sha256": file_sha256}}
    pin._generation.source_to_units[sid] = list(passages)
    read = chunk._read_scanned_file
    monkeypatch.setattr(chunk, "_read_scanned_file", lambda path, *a, **k: raw if path.name == sid else read(path, *a, **k))
    serve(daemon, b._replace(pin=pin, clean_units=b.clean_units | passages.keys(), withheld={**b.withheld, sid: frozenset()}))
    return [make_ptr_id(b.cursor, u) for u in passages]


def test_a_document_of_six_megabytes_opens_long_before_the_wait_ends(daemon, monkeypatch):
    lines, at = serve_large(daemon, monkeypatch, "big.docx", 6_500_000)
    assert sum(len(t) + 2 for t in lines) > 6_478_198
    took = []
    for n in (30_000, 0, len(lines) - 3):
        began = time.perf_counter()
        answer = call(daemon, "atlas_open", ptr_id=at[n])[0]
        took.append(time.perf_counter() - began)
        shown, why = told(answer)
        assert (shown, why) == (([*range(n, n + 12)], "paragraph_limit") if n <= 30_000 else ([n, n + 1, n + 2], "end"))
        assert [answer["text"], *(r["text"] for r in answer["following_paragraphs"])] == [lines[i] for i in shown]
    print(f"\n{len(lines)} paragraphs: {', '.join(f'{t:.2f}' for t in took)} s")
    assert max(took) < 10 < PDF_WAIT_S


def test_two_passages_of_a_large_document_are_checked_with_one_extraction(daemon, monkeypatch):
    lines, at = serve_large(daemon, monkeypatch, "mid.docx", 835_000)
    made, extracted = [], extract.extract_docx
    monkeypatch.setattr(extract, "extract_docx", lambda data: made.append(len(data)) or extracted(data))
    began = time.perf_counter()
    refs, unread = mcp_living._endpoints(daemon, daemon.current_bundle(0), [at[6000], at[3]])  # all that a trace reads of files
    took, [kept] = time.perf_counter() - began, daemon.extracts._kept.values()
    print(f"\n{len(kept.joined)} bytes, {len(kept.parts)} paragraphs, kept as {kept.size}: {took:.2f} s")
    assert len(made) == 1 and [r.span_digest for r in refs] == [sha(lines[6000]), sha(lines[3])] and not unread
    assert len(kept.joined) > 822_778 and len(kept.parts) > 7400 and kept.size <= MAX_ONE_EXTRACT and took < 10
    assert told(call(daemon, "atlas_open", ptr_id=at[6000])[0]) == ([*range(6000, 6012)], "paragraph_limit") and len(made) == 1


def test_no_paragraph_is_verified_that_is_not_needed(daemon, monkeypatch):
    """What fits, and the first that does not: it is only named."""
    looked, clean = [], _open_guard.is_clean_passage
    monkeypatch.setattr(_open_guard, "is_clean_passage", lambda data, a, b: looked.append(a) or clean(data, a, b))

    def verified(sid, n=0, **more):
        looked.clear()
        return told(opened(daemon, sid, n, **more)), len(looked)

    assert MAX_OPEN_PARAGRAPHS == 12 and verified("n30.docx") == ((list(range(12)), "paragraph_limit"), 12)
    assert verified("n30.docx", max_chars=len(clause(0) + clause(1) + clause(2))) == (([0, 1, 2], "char_limit"), 3)
    assert verified("n30.docx", max_chars=len(clause(0))) == (([0], "char_limit"), 1)
    assert verified("quotes.docx", max_chars=16000)[0][1] == "byte_limit"
    everything = call(daemon, "atlas_open", rid=LONGEST_ID, ptr_id=ptr(daemon, "quotes.docx"), max_chars=5)[1]
    monkeypatch.setattr(mcp_living, "PARAGRAPHS_BUDGET", everything)  # so that the first of them cannot fit, by its bytes alone
    assert verified("quotes.docx", max_chars=16000) == (([0], "byte_limit"), 1)
    monkeypatch.setattr(mcp_living, "PARAGRAPHS_BUDGET", everything + 20_000)
    (shown, why), n = verified("quotes.docx", max_chars=16000)
    assert why == "byte_limit" and n == len(shown) > 1
    looked.clear()
    assert opened(daemon, "huge.docx", 1)["truncated"] and not looked  # where one is cut, nothing follows


def test_at_one_byte_too_many_the_paragraph_after_the_one_that_does_not_fit_is_not_verified(daemon, monkeypatch):
    looked, clean = [], _open_guard.is_clean_passage
    monkeypatch.setattr(_open_guard, "is_clean_passage", lambda data, a, b: looked.append(a) or clean(data, a, b))

    def reply(second, *rest):
        with monkeypatch.context() as patch:
            at = serve_lines(daemon, patch, "exact.docx", ["\U0001f680" * 1000, second, *rest])
            looked.clear()
            answer, size = call(daemon, "atlas_open", rid=LONGEST_ID, ptr_id=at[0], max_chars=16000)
        return told(answer), size, len(looked), answer["para_nav"]["next_ptr_id"] and at.index(answer["para_nav"]["next_ptr_id"])

    third, second = long(16_000, "wharf"), "\U0001f680" * 4000 + " "  # with that one there are more characters than fit
    left = PARAGRAPHS_BUDGET - reply(second + ".", third)[1] + 1
    assert left > 100 and PARAGRAPHS_BUDGET == 65_536
    exact, longer = second + long(left), second + long(left + 1)  # each of these characters is one byte of the reply
    assert reply(exact, third) == (([0, 1], "char_limit"), 65_536, 2, 2)
    (shown, why), size, verified_count, named = reply(longer, third)
    assert (shown, why, verified_count, named) == ([0], "byte_limit", 1, 1) and size < 65_536
    # With nothing after it there is nothing to name, so the same paragraph fits, and none but it is verified.
    (shown, why), size, verified_count, named = reply(longer)
    assert (shown, why, verified_count, named) == ([0, 1], "end", 1, None) and size < 65_536
