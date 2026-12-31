"""V2f: scoring only when asked for, terms worked out only for what is shown, changes that are current when they are told, a short
prompt, configuration apart from code, notes that say how many pointers were left out, and saved previews that stay in use."""
import copy
import dataclasses
import hashlib
import json
import os
import re
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from atlas import _open_guard, chunk, connect, daemon as daemon_module, embed, mcp_living, nli_worker
from atlas.daemon import Daemon, PreviewTable
from atlas.engine import Atlas
from atlas.mcp_living import LONGEST_ID, MAP_BUDGET, _excess, _shed, daemon_options, modality_of, parse_place
from atlas.mcp_orient import AtlasBackend
from atlas.tests.test_mcp_living_v2a import end, with_candidates
from atlas.tests.test_v2d import call, pdf, pointers_of, put, running, until
from atlas.tests.test_v2e import FLOODED, TOPICS, ask, names, world
from atlas.traces import make_ptr_id
from atlas.worker_sup import WorkerSupervisor

REPO = Path(__file__).resolve().parents[2]
SHOP = {
    "policy.md": "# Refund policy\n\nCustomers receive a full refund within thirty days of purchase.\n",
    "handbook.md": "# Refund handbook\n\nCustomers never receive a full refund within thirty days of purchase.\n",
    "notes.md": "# Notes\n\nThis document supersedes policy.md.\n",
}
SAME_CURSOR = "Retry atlas_changes with the same `since` cursor. The folder check has not completed."
STILL = ("--encoder", "hash", "--poll-s", "60")  # nothing but a request makes the daemon look at the folder again


@pytest.fixture
def shop(tmp_path, monkeypatch):
    for name in (embed.BGE_ONNX_ENV, nli_worker.MODEL_DIR_ENV):
        monkeypatch.setenv(name, str(tmp_path / "none"))
    monkeypatch.delenv(daemon_module.NLI_ENV, raising=False)
    monkeypatch.setattr(Daemon, "_start_media", lambda self: False)
    put(tmp_path / "shop", SHOP)
    return tmp_path / "shop"


def ready(daemon):
    return until(lambda: daemon.state == "watching" and daemon.bundle, "it is indexed")


def all_read(daemon):
    """The bundle once quiet time has nothing left to read, and no check is under way or asked for any more."""
    ready(daemon)
    done = lambda: not (b := daemon.bundle).tensions.needs_reconcile and b.previews.keys() >= set(map(int, b.pin.active_ids)) and daemon.last_quiet
    until(lambda: done() or daemon.wake.set(), "quiet time has read every file")
    assert daemon.refresh_now(40)
    until(lambda: (last := daemon.last_tick) and not time.sleep(0.1) and last == daemon.last_tick and not daemon.wake.is_set(), "it rests")
    return daemon.bundle


# --- 1. scoring only when asked for -----------------------------------------------------------------

@pytest.mark.parametrize("flags, env, on", [
    ([], None, False), ([], "1", True), (["--nli"], None, True), (["--nli"], "0", True), (["--no-nli"], "1", False),
    *(([], other, False) for other in ("", "0", "true", "yes", "01", " 1"))])
def test_scoring_is_switched_on_only_by_an_explicit_choice(shop, monkeypatch, flags, env, on):
    monkeypatch.setenv(nli_worker.MODEL_DIR_ENV, str(shop))  # naming a model is not asking for scores
    if env is not None:
        monkeypatch.setenv(daemon_module.NLI_ENV, env)
    for command in ("start", "mcp", "daemon"):
        place, args = parse_place(command, [str(shop), *flags], options=True)
        assert daemon_options(args)[2:] == flags  # as the background process gets it
        assert Daemon(place, vars(args)).nli_enabled is on


def test_without_that_choice_no_model_is_looked_for_and_nothing_is_paired(shop, monkeypatch):
    touched, start = [], WorkerSupervisor.try_start
    for module, name in ((nli_worker, "find_model"), (nli_worker, "compute_nli_model_spec"), (daemon_module, "_similar_pairs")):
        monkeypatch.setattr(module, name, lambda *a, _name=name, **k: touched.append(_name))
    monkeypatch.setattr(WorkerSupervisor, "try_start", lambda self, module, request: touched.append(module) or start(self, module, request))
    media = []
    monkeypatch.setattr(Daemon, "_media_task", lambda self, seen: object())  # there is always something to read
    monkeypatch.setattr(Daemon, "_start_media", lambda self: media.append(1) and False)
    with running(shop, "--encoder", "hash") as daemon:
        b = all_read(daemon)
        until(lambda: len(media) > 1, "media still have their turn")
        assert daemon._start_scoring() is False and daemon._nli_spec() is None and not touched
        assert [e["kind"] for e in b.tensions.edges.values()] == ["explicit_supersession"]
    assert "nli" not in (shop / ".atlas" / "living.v1.json").read_text()
    with running(shop, "--encoder", "hash", "--nli"):
        until(lambda: "find_model" in touched, "it is looked for when it was asked for")


def test_scores_saved_before_are_kept_but_not_told(shop):
    with running(shop, "--encoder", "hash", "--nli") as daemon:
        b = all_read(daemon)
        with daemon.fence:
            daemon.bundle = with_candidates(b, [(end(b, "policy.md"), end(b, "handbook.md"))])
            daemon.bundle.tensions.save(shop / ".atlas")
    for flags, told in ((["--no-nli"], 0), ([], 0), (["--nli"], 1)):
        with running(shop, "--encoder", "hash", *flags) as daemon:
            b = all_read(daemon)
            assert "nli_contradiction" in {e["kind"] for e in b.tensions.edges.values()}
            conflicts, overview = (call(daemon, "atlas_map", **more)[0] for more in ({"view": "conflicts"}, {}))
            assert conflicts["totals"] == {"verified": 1, "conflicts": 0, "candidates": told}
            assert (overview["active_conflicts"], overview["candidate_conflicts"]) == (1, told)
            kinds = [r["kind"] for h in call(daemon, "atlas_map", query="refund")[0]["hits"] for r in h.get("relations", ())]
            assert "superseded_by" in kinds and kinds.count("possible_contradiction") == 2 * told


# --- 2. terms only for what is shown ----------------------------------------------------------------

@pytest.fixture(scope="module")
def flooded():
    return world(FLOODED)


@pytest.fixture
def terms(monkeypatch):
    """The passages whose terms were worked out, and the caches that were used."""
    real, asked = Atlas._signature_terms, []

    def noted(self, pin, bm25, uid, top=6, *, witness_cache=None):
        asked.append((int(uid), top, witness_cache))
        return real(self, pin, bm25, uid, top, witness_cache=witness_cache)

    monkeypatch.setattr(Atlas, "_signature_terms", noted)
    return asked


def test_the_engine_leaves_out_terms_only_when_told_to(flooded, terms):
    query, caches = TOPICS["crane"][0], []
    for _ in range(2):
        usual = flooded.backend.orient(query, k=16, hop2_quota=0, max_per_source=2)[0]
        [cache] = {id(c): c for *_, c in terms}.values()  # one for the whole call
        caches.append(cache)
        assert [u for u, *_ in terms] == [p.unit_id for p in usual.pointers] and {top for _, top, _ in terms} == {6}
        terms.clear()
    assert caches[0] is not caches[1] and caches[0]
    reader, bm25 = flooded.backend.atlas, flooded.backend.atlas._bm25_for(flooded.pin)
    assert usual.pointer_terms == tuple(reader._signature_terms(flooded.pin, bm25, p.unit_id) for p in usual.pointers) and any(usual.pointer_terms)
    terms.clear()
    lean = flooded.backend.orient(query, k=16, hop2_quota=0, max_per_source=2, include_pointer_terms=False)[0]
    assert lean.pointer_terms == () and not terms
    same = lambda found: dataclasses.replace(found, pointer_terms=(), funnel=dataclasses.replace(found.funnel, route_ms=0.0)).to_dict()
    assert same(lean) == same(usual)
    with pytest.raises(ValueError, match="evidence_set"):
        flooded.bridge_backend.orient(query, k=8, hop2_quota=0, max_per_source=1, include_pointer_terms=False)


def test_a_search_works_out_terms_only_for_passages_without_a_preview(flooded, terms, monkeypatch):
    query, orient, lean = TOPICS["crane"][0], AtlasBackend.orient, []
    monkeypatch.setattr(AtlasBackend, "orient", lambda self, *a, **more: lean.append(more.get("include_pointer_terms", True)) or orient(self, *a, **more))
    found = ask(flooded, query)
    shown = [int(s["ptr_id"].rpartition("_")[2]) for h in found["hits"] for s in h["spans"]]
    assert [u for u, *_ in terms] == shown and {top for _, top, _ in terms} == {6} and len({id(c) for *_, c in terms}) == 1
    monkeypatch.setattr(AtlasBackend, "orient", lambda self, *a, include_pointer_terms=True, **more: orient(self, *a, **more))
    assert ask(flooded, query) == found and any("about: " in s["cue"] for h in found["hits"] for s in h["spans"])  # as before
    monkeypatch.undo()

    previews = {shown[0]: "", **{u: "A preview." for u in shown[1:-1]}}
    seen, real = [], Atlas._signature_terms
    monkeypatch.setattr(Atlas, "_signature_terms", lambda self, pin, bm25, uid, *a, **k: seen.append(uid) or real(self, pin, bm25, uid, *a, **k))
    spans = [s for h in ask(world(FLOODED, previews=previews), query)["hits"] for s in h["spans"]]
    assert seen == shown[-1:]  # an empty preview is withheld, not missing
    assert "preview" not in spans[0] and "about: " not in spans[0].get("cue", "")


def test_a_search_by_words_alone_works_out_no_terms_before_they_are_needed(terms, monkeypatch):
    query, orient = TOPICS["crane"][0], AtlasBackend.orient
    bundle = world(FLOODED, words_only=True)
    usual = bundle.backend.orient(query, k=16, hop2_quota=0, max_per_source=2)[0]
    assert [u for u, *_ in terms] == [p.unit_id for p in usual.pointers] and any(usual.pointer_terms)
    assert len({id(c) for *_, c in terms}) == 1 and terms[0][2]  # one cache for the whole call
    terms.clear()
    lean = bundle.backend.orient(query, k=16, hop2_quota=0, max_per_source=2, include_pointer_terms=False)[0]
    assert lean.pointer_terms == () and not terms and lean.pointers == usual.pointers and lean.pointer_scores == usual.pointer_scores

    found = ask(bundle, query)
    assert [u for u, *_ in terms] == [int(s["ptr_id"].rpartition("_")[2]) for h in found["hits"] for s in h["spans"]]
    terms.clear()
    everything = dict.fromkeys(bundle.clean_units, "A preview.")
    assert ask(world(FLOODED, words_only=True, previews=everything), query)["hits"] and not terms
    monkeypatch.setattr(AtlasBackend, "orient", lambda self, *a, include_pointer_terms=True, **more: orient(self, *a, **more))
    assert ask(bundle, query) == found and any("about: " in s["cue"] for h in found["hits"] for s in h["spans"])  # as before


# --- 3. changes that are current when they are told ---------------------------------------------------

@pytest.fixture
def patient(monkeypatch):
    """`atlas_changes` waits as long as a busy machine needs: what it tells is tested here, and its limit further down."""
    refresh = Daemon.refresh_now
    monkeypatch.setattr(Daemon, "refresh_now", lambda self, timeout_s=40.0: refresh(self, timeout_s))


def test_changes_are_told_right_after_they_are_made(shop, patient):
    with running(shop, *STILL) as daemon:
        first = all_read(daemon)
        changes = lambda since: call(daemon, "atlas_changes", since=since)[0]
        same = changes(first.cursor)
        assert same["transitions"] == [] and same["to_cursor"] == first.cursor and daemon.bundle is first
        put(shop, {"policy.md": SHOP["policy.md"] + "\nNo cash.\n"})
        edited = changes(first.cursor)
        assert [m["source_id"] for m in edited["summary"]["modified"]] == ["policy.md"]
        put(shop, {"new.md": "# New\n"})
        added = changes(edited["to_cursor"])
        assert added["summary"] == {"added": ["new.md"], "modified": [], "removed": []}
        (shop / "handbook.md").unlink()
        assert changes(added["to_cursor"])["summary"]["removed"] == ["handbook.md"]
        put(shop, {"unseen.md": "# Unseen\n"})
        assert "unseen.md" not in json.dumps(call(daemon, "atlas_changes")[0])  # the kept history is told as it is
        assert changes("0" * 32 + ":1:1:" + "0" * 16)["history_status"] == "history_unavailable"


@pytest.fixture
def held(monkeypatch):
    """Checks of the folder wait for `go` while it is not set; `begun` counts them."""
    class Held:
        go, begun = threading.Event(), []

    real = Daemon._tick
    Held.go.set()

    def tick(self, full):
        Held.begun.append(full)
        assert Held.go.wait(40)
        return real(self, full)

    monkeypatch.setattr(Daemon, "_tick", tick)
    yield Held
    Held.go.set()


def asking(daemon, n=1, timeout_s=40.0):
    """`n` threads that wait for a check, and what each of them got: the bundle, the reason and how long it took."""
    got = []

    def one():
        began = time.monotonic()
        bundle = daemon.refresh_now(timeout_s)
        got.append((bundle, daemon.refusal.reason, time.monotonic() - began))

    threads = [threading.Thread(target=one) for _ in range(n)]
    for thread in threads:
        thread.start()
    return threads, got


def test_whoever_asks_during_a_check_gets_the_next_one_and_all_share_it(shop, held):
    with running(shop, *STILL) as daemon:
        first = all_read(daemon)
        held.go.clear()
        early, one = asking(daemon)
        until(lambda: daemon.captured, "a check begins")
        checks = len(held.begun)
        late, others = asking(daemon, 8)
        until(lambda: len(daemon.pending) == 8, "all have asked")
        assert not any(lock.locked() for lock in (daemon.refreshing, daemon.desk)) and not one
        put(shop, {"new.md": "# New\n"})
        held.go.set()
        for thread in (*early, *late):
            thread.join(40)
        assert len(one) == 1 and len(others) == 8 and all(b.generation != first.generation and not why for b, why, _ in others)
        assert len({id(b) for b, *_ in others}) == 1 and len(held.begun) == checks + 1 and not any(held.begun[1:])


def test_a_check_that_is_not_over_in_time_is_never_no_change(shop, held, monkeypatch):
    refresh = Daemon.refresh_now
    with running(shop, *STILL) as daemon:
        first = all_read(daemon)
        monkeypatch.setattr(Daemon, "refresh_now", lambda self: refresh(self, 0.1))
        held.go.clear()
        put(shop, {"new.md": "# New\n"})
        got, size = call(daemon, "atlas_changes", rid=LONGEST_ID, since=first.cursor)
        assert (got["error"], got["reason"]) == ("refresh_incomplete", "timeout") and got["hint"] == SAME_CURSOR
        assert first.cursor not in json.dumps(got) and got.keys() == {"error", "reason", "hint"} and size <= MAP_BUDGET
        assert not daemon.pending
        held.go.set()  # it goes on all the same
        until(lambda: daemon.bundle.generation != first.generation, "the change is served")


def test_changes_wait_for_one_check_while_the_index_is_not_ready_and_keep_the_cursor(shop, held, monkeypatch):
    """Another process replaced the index, or it could not be opened again: there is a bundle, but it must not be answered from."""
    waits, checks, refresh, current = [], [], Daemon.refresh_now, Daemon.current_bundle
    with running(shop, *STILL) as daemon:
        first = all_read(daemon)
        monkeypatch.setattr(Daemon, "current_bundle", lambda self, wait_s: waits.append(wait_s) or current(self, wait_s))
        monkeypatch.setattr(Daemon, "refresh_now", lambda self, *a: checks.append(a) or refresh(self, *a))
        held.go.clear()
        put(shop, {"policy.md": "# Refund policy\n\nA refund within sixty days.\n", "travel.md": "# Travel policy\n"})
        (shop / "handbook.md").unlink()
        daemon.ready.clear()
        daemon.state = "syncing"
        for _ in range(2):  # as often as it is asked
            began = time.monotonic()
            got = call(daemon, "atlas_changes", since=first.cursor)[0]
            assert got == {"error": "refresh_incomplete", "reason": "timeout", "hint": SAME_CURSOR}
            assert 1.9 < time.monotonic() - began < 3.0  # the check's two seconds, without another wait before them
        assert checks == [(), ()] and waits == [] and daemon.bundle is first
        pointer = pointers_of(daemon, "policy.md")[0]
        media = "mptr:" + "0" * 32
        for wrong, what in ((pointer, "a ptr_id"), (media, "a ptr_id"), (media + "#pdf:page=0", "a ptr_id"), ("nonsense", "not a gen_cursor"),
                            (first.cursor[:-1], "not a gen_cursor"), ("0" * 32 + f":{'9' * 5000}:1:" + "0" * 16, "not a gen_cursor")):
            got = call(daemon, "atlas_changes", since=wrong)[0]
            assert (got["error"], got["argument"]) == ("invalid_arguments", "since")
            assert f"that is {what}; pass the `gen_cursor`" in got["hint"] and len(checks) == 2  # refused before any check
        other = call(daemon, "atlas_map", query="refund")[0]  # the other tools wait as before, and name the state as it is
        assert (other["error"], other["status"]) == ("index_not_ready", "syncing") and "retry atlas_map" in other["hint"]
        assert waits == [mcp_living.FIRST_INDEX_WAIT_S] and len(checks) == 2
        with monkeypatch.context() as patch:
            patch.setattr(daemon, "read_only", True)
            got = call(daemon, "atlas_changes", since=first.cursor)[0]
            assert (got["error"], got["reason"]) == ("refresh_incomplete", "read_only") and "read-only" in got["hint"]
        monkeypatch.setattr(Daemon, "refresh_now", lambda self: checks.append(()) or refresh(self, 40.0))
        held.go.set()
        told = call(daemon, "atlas_changes", since=first.cursor)[0]
        assert told["history_status"] == "ok" and told["to_cursor"] == daemon.bundle.cursor != first.cursor
        assert (told["summary"]["added"], [m["source_id"] for m in told["summary"]["modified"]], told["summary"]["removed"]) == (
            ["travel.md"], ["policy.md"], ["handbook.md"])
        daemon.ready.clear()  # and when the check is over in time, the call that asked for it is answered
        again = call(daemon, "atlas_changes", since=told["to_cursor"])[0]
        assert again["transitions"] == [] and again["to_cursor"] == told["to_cursor"] and daemon.ready.is_set()
        asked = len(checks)  # a cursor that could be one is looked up after a check, and is then found to be unknown
        assert call(daemon, "atlas_changes", since="0" * 32 + ":1:1:" + "0" * 16)[0]["history_status"] == "history_unavailable"
        assert len(checks) == asked + 1


def test_a_check_that_fails_or_leaves_a_file_out_says_so(shop, patient, monkeypatch):
    with running(shop, *STILL) as daemon:
        first = all_read(daemon)
        reason = lambda: (got := call(daemon, "atlas_changes", since=first.cursor)[0]).get("hint") == SAME_CURSOR and got["reason"]
        put(shop, {"policy.md": "# Refund policy\n\nWithin sixty days.\n"})
        with monkeypatch.context() as patch:
            patch.setattr(Daemon, "_sync", lambda *a: (_ for _ in ()).throw(RuntimeError("disk full")))
            assert reason() == "maintenance_failed" and daemon.state == "blocked"
        with monkeypatch.context() as patch:
            read = chunk._read_scanned_file

            def locked(path, *a, **k):
                if path.name == "policy.md":
                    raise PermissionError("locked")
                return read(path, *a, **k)

            patch.setattr(chunk, "_read_scanned_file", locked)
            assert reason() == "incomplete_scan" and daemon.bundle.coverage["unreadable_files"] == 1
        with monkeypatch.context() as patch:
            patch.setattr(daemon, "read_only", True)
            got = call(daemon, "atlas_changes", since=first.cursor)[0]
            assert (got["error"], got["reason"]) == ("refresh_incomplete", "read_only") and "retry" not in got["hint"]
        assert [m["source_id"] for m in call(daemon, "atlas_changes", since=first.cursor)[0]["summary"]["modified"]] == ["policy.md"]


def test_nobody_waits_for_a_daemon_that_stops_or_for_themselves(shop, held):
    with running(shop, *STILL) as daemon:
        all_read(daemon)
        began = time.monotonic()
        assert daemon._ask(lambda: daemon.refresh_now(30)).result(20) is None and time.monotonic() - began < 10
        idle = Daemon(daemon_module.Place(daemon.root, daemon.index), daemon.options)
        idle.stats, idle.pending = idle._look()[0], [daemon_module._Waiter()]
        with pytest.raises(InterruptedError):  # what is done in quiet time makes way for somebody who waits
            idle._give_way()
        held.go.clear()
        during, one = asking(daemon)
        until(lambda: daemon.captured, "a check begins")
        after, two = asking(daemon)
        until(lambda: daemon.pending, "another one asks")
        daemon.stop()
        for thread in (*during, *after):
            thread.join(5)
        assert [(b, why) for b, why, _ in one + two] == [(None, "stopping")] * 2 and not held.go.is_set()
        assert daemon.refresh_now() is None
        held.go.set()


@pytest.fixture
def by_hand(shop, monkeypatch):
    """A daemon that does not run, on a clock moved by hand. `during` is what happens while somebody waits."""
    place, args = parse_place("daemon", [str(shop), *STILL], options=True)
    daemon, now, waiter = Daemon(place, vars(args)), [100.0], daemon_module._Waiter
    daemon.accepting, daemon.bundle = True, object()
    monkeypatch.setattr(daemon_module, "time", SimpleNamespace(**{**vars(time), "monotonic": lambda: now[0]}))

    def made(deadline):
        made = waiter(deadline)

        def wait(timeout):
            assert timeout == 2.0
            daemon.captured, daemon.pending = daemon.pending, []  # as the writer does when a check begins
            for step in hand.during:
                step()
            return made.over.is_set()

        monkeypatch.setattr(made.over, "wait", wait)
        return made

    monkeypatch.setattr(daemon_module, "_Waiter", made)
    hand = SimpleNamespace(daemon=daemon, during=[], sleep=lambda s: lambda: now.__setitem__(0, now[0] + s))
    return hand


@pytest.mark.parametrize("why", ["", "maintenance_failed", "incomplete_scan"])
def test_an_answer_after_the_deadline_is_never_a_success(by_hand, why):
    daemon, settle = by_hand.daemon, lambda: by_hand.daemon._settle(why)
    daemon.wake.set()  # what was missing is looked at again at once, but not for somebody who is late
    for late in (2.0, 2.5):
        by_hand.during = [by_hand.sleep(late), settle]  # the check is over before the thread that waited goes on
        assert daemon.refresh_now() is None and daemon.refusal.reason == (why or "timeout")
        assert not daemon.pending and not daemon.captured
    if not why:
        by_hand.during = [by_hand.sleep(1.9), settle, by_hand.sleep(5)]  # answered in time, and only noticed late
        assert daemon.refresh_now() is daemon.bundle
        by_hand.during = [by_hand.sleep(2.0)]
        assert daemon.refresh_now() is None and daemon.refusal.reason == "timeout"


def test_a_check_that_ends_while_the_daemon_stops_gives_nobody_a_bundle(by_hand):
    daemon = by_hand.daemon
    waiters = [SimpleNamespace(over=threading.Event(), bundle=None, why="timeout", deadline=float("inf")) for _ in range(4)]
    daemon.captured, daemon.pending = waiters[:2], waiters[2:]
    with daemon.refreshing:  # the check is over, and `stop` has begun, but did not get to those who wait, when its result is given
        settling = threading.Thread(target=daemon._settle)
        settling.start()
        daemon.stopping.set()
    settling.join(40)
    assert [(w.bundle, w.why, w.over.is_set()) for w in waiters] == [(None, "stopping", True)] * 4
    assert not daemon.pending and not daemon.captured


def test_whoever_was_answered_just_before_the_daemon_stops_gets_no_bundle(by_hand):
    by_hand.during = [by_hand.daemon._settle, by_hand.daemon.stopping.set]
    assert by_hand.daemon.refresh_now() is None and by_hand.daemon.refusal.reason == "stopping"


def test_those_who_keep_asking_do_not_keep_every_file_from_being_read(shop, monkeypatch):
    begun, blocked, go, real, most = [], threading.Event(), threading.Event(), Daemon._tick, 16

    def tick(self, full):
        begun.append(full)
        if len(begun) < most:  # somebody asks during every check
            with self.refreshing:
                self.pending.append(daemon_module._Waiter())
            self.wake.set()
        if full and len(begun) > 1:
            blocked.set()
            assert go.wait(40)
        return real(self, full)

    monkeypatch.setattr(Daemon, "_tick", tick)
    path = shop / "policy.md"
    with running(shop, *STILL, "--reconcile-every", "3") as daemon:
        try:
            until(blocked.is_set, "every file is read again")
            [waiter], first, was = daemon.captured, daemon.bundle, path.stat()
            path.write_bytes(path.read_bytes().replace(b"thirty", b"ninety"))
            os.utime(path, ns=(was.st_atime_ns, was.st_mtime_ns))  # only reading it tells
            waiter.deadline = time.monotonic()
        finally:
            go.set()
        assert waiter.over.wait(40) and (waiter.bundle, waiter.why) == (None, "timeout")
        until(lambda: daemon.bundle.generation != first.generation, "it was read to the end all the same")
        until(lambda: len(begun) >= most, "all have asked")
        put_off = [False] * (2 + daemon_module.MAX_DEFERRED)
        assert begun[:most] == [True, *put_off, True, *put_off, True, *put_off, True] and daemon_module.MAX_DEFERRED == 2


# --- 4. a short prompt, pointers and saved previews ---------------------------------------------------

def test_what_every_session_pays_for_is_short_and_asks_for_no_routine_calls():
    told = json.dumps(mcp_living.TOOLS, separators=(",", ":"), ensure_ascii=False) + mcp_living.INSTRUCTIONS

    for text in (told, connect.AGENT_HINT, *connect.GUIDES.values()):
        assert "fter edit" not in text and "lines <= 300" not in text and "ptional" in text
    assert connect.AGENT_HINT.count("\n") == 3 and all(f"atlas_{t}" in connect.AGENT_HINT for t in ("map", "open", "changes", "trace"))


def test_the_map_is_offered_for_when_it_is_unclear_where_to_look_and_never_as_a_duty():
    docs = (REPO / "docs" / "MCP_SETUP.md").read_text(encoding="utf-8")
    tools = {t["name"]: t["description"] for t in mcp_living.TOOLS}
    for text in (" ".join(t.split()) for t in (tools["atlas_map"], connect.AGENT_HINT, *connect.GUIDES.values())):
        assert "unsure where evidence lives" in text and "unfamiliar, multimodal" in text and "conflicts" in text
        assert "efore a broad" not in text and "efore broad" not in text and "directly" in text
    assert "text only" in tools["atlas_trace"] and "Copy exact p_" in tools["atlas_trace"] and "cannot be traced yet" in docs


LOCKS = ("Cargo.lock", "web/package-lock.json", "web/pnpm-lock.yaml", "yarn.lock", "poetry.lock", "uv.lock", "Gemfile.lock",
         "composer.lock", "app/gradle.lockfile", "flake.lock")


def test_lockfiles_come_after_everything_else_unless_they_are_asked_for(monkeypatch):
    line = "retry backoff policy scheduler "
    b = world({**{s: line * 3 + f"checksum {n}\n" for n, s in enumerate(LOCKS)}, "src/Retry.kt": f"// {line}\nclass Retry(val delay: Long)\n",
               "web/Retry.tsx": f"// {line}for a button\nexport const Retry = () => null\n", "src/block.py": f"# {line}\nblock = 1\n",
               "src/retry.ts": f"// {line}of the queue\nexport const delay = 5\n", "deps.md": "Only prose about harbours.\n"})
    is_lock, found = lambda s: s in LOCKS, {k: ask(b, line, k) for k in (1, 2, 3, 8, 20)}
    asked_for = {q: ask(b, line + q, 20) for q in ("yarn.lock", "lockfile", "package-lock.json", "pnpm-lock.yaml")}
    with monkeypatch.context() as patch:
        patch.setattr(mcp_living, "_LOCKFILE", re.compile("(?!)"))
        before = ask(b, line, 20)
        assert asked_for == {q: ask(b, line + q, 20) for q in asked_for}
    assert is_lock(names(before)[0])  # they did match best
    for k, now in found.items():
        behind = [is_lock(s) for s in names(now) if s != "deps.md"]  # which does not match
        assert behind == sorted(behind) and not behind[0], k
    source = lambda answer: [s for s in names(answer) if not is_lock(s)]
    assert source(found[20]) == source(before) and {*names(found[20])} == {*names(before)}
    only = ask(world({s: f"left-pad {n}\n" for n, s in enumerate(LOCKS)}), "left-pad", 3)
    assert len(names(only)) == 3 and all(map(is_lock, names(only)))


@pytest.mark.parametrize("bridges", [False, True])
@pytest.mark.parametrize("k", [1, 2, 3, 8])
def test_the_only_file_that_matches_leads_though_it_is_a_lockfile(k, bridges):
    b = world({"package-lock.json": '{"left-pad": "1.3.0"}\n', **{f"src/m{n}.py": f"def handler_{n}():\n    return {n}\n" for n in range(8)}})
    found = ask(b, "left-pad", k, include_bridges=bridges)
    assert names(found)[0] == "package-lock.json" and found["text_matched"] is True and len(names(found)) == k
    # Common words alone put the others first, but the only file that tells of the package is not lost.
    b = world({"package-lock.json": '{"left-pad": "1.3.0"}\n', **{f"src/m{n:02}.py": f"# what is the version of this\nn = {n}\n" for n in range(40)}})
    found = names(ask(b, "what is the version of left-pad", k, include_bridges=bridges))
    assert len(found) == k and found[0].endswith(".py") and (k == 1 or found[-1] == "package-lock.json")


@pytest.mark.parametrize("bridges", [False, True])
@pytest.mark.parametrize("noise", ["", "word0 word1 word2 word3 word4"])  # with it both lockfiles rank before the source, yarn.lock first
def test_a_lockfile_that_alone_has_a_word_is_kept_behind_one_that_has_not(noise, bridges):
    line = "retry backoff scheduler "
    b = world({**{f"m{n}.py": f"# {line}{noise}\nm = {n}\n" for n in range(6)}, "yarn.lock": line + "\n",
               "package-lock.json": "left-pad " + " ".join(f"dep{n}" for n in range(40)) + "\n"})
    ranked = [p.source_id for p in b.bridge_backend.orient(line + "left-pad", k=8, hop2_quota=0, max_per_source=1)[0].pointers]
    assert ranked[0] == "yarn.lock" if noise else not {*ranked[:2]} & {"yarn.lock", "package-lock.json"}
    assert names(ask(b, line + "left-pad", 2, include_bridges=bridges)) == ["m0.py", "package-lock.json"]
    assert names(ask(b, line, 2, include_bridges=bridges)) == ["m0.py", "m1.py"]  # else the source keeps its places


def test_a_lockfile_takes_no_place_for_a_word_that_is_shown_or_not_known():
    order = lambda k, *rows: [*mcp_living._spread(mcp_living._sources_first(
        [SimpleNamespace(source_id=s, unit_id=n) for n, (s, _) in enumerate(rows)], lambda p: p.source_id.endswith(".lock"),
        {n: words for n, (_, words) in enumerate(rows)}, k)[0], k)]
    twice = ("a.py", ("retry",)), ("a.py", ("retry",))  # two passages of a file take one place
    assert order(2, *twice, ("b.py", ("pad",)), ("x.lock", ("retry",)), ("y.lock", ("pad",))) == ["a.py", "b.py"]
    assert order(2, *twice, ("b.py", ("retry",)), ("x.lock", ("retry",)), ("y.lock", ("pad",))) == ["a.py", "y.lock"]
    assert order(2, ("a.py", ("retry",)), ("x.lock", ("retry",)), ("y.lock", (" ",))) == ["a.py", "x.lock"]


@pytest.mark.parametrize("bridges", [False, True])
@pytest.mark.parametrize("copies", [24, 90])  # 90 fill all the places of the candidates that are compared
def test_many_lockfiles_never_crowd_out_the_source_that_matches(monkeypatch, copies, bridges):
    line = "retry backoff scheduler "
    b = world({**{f"p{n:02}/yarn.lock": "\n\n".join(f"{line * 9}{n} {part}" for part in range(2)) for n in range(copies)},
               "src/queue.py": "# " + " ".join(f"word{n}" for n in range(150)) + " scheduler\n", "notes.md": "Only prose about harbours.\n"})
    for k in (1, 2, 3, 8):
        found = ask(b, line, k, include_bridges=bridges)
        assert names(found)[0] == "src/queue.py" and len(names(found)) == k and found["text_matched"] is True
        shown = {s["ptr_id"] for h in found["hits"] for s in h["spans"]}
        assert not shown & {p["ptr_id"] for p in found.get("bridges", ())}
        assert names(ask(b, line + "yarn.lock", k, include_bridges=bridges))[0].endswith("yarn.lock")
    with monkeypatch.context() as patch:
        patch.setattr(mcp_living, "_LOCKFILE", re.compile("(?!)"))
        assert "src/queue.py" not in names(ask(b, line, 1, include_bridges=bridges))  # it does rank behind them


def test_only_a_query_that_names_a_lockfile_asks_for_one():
    asks = lambda query: mcp_living._ASKS_FOR_LOCKFILE.search(query) is not None
    for query in ("yarn.lock", "package-lock.json", "Cargo.lock", ".lock", "lockfile", "pnpm-lock.yaml", "poetry.lock", "uv.lock", "Gemfile.lock",
                  "composer.lock", "gradle.lockfile", "flake.lock", "Lockfiles", "what is in web/yarn.lock?", "left-pad in `Cargo.lock`.",
                  "the package-lock", "every *.lock file", "app/package-lock.json version", "'uv.lock', then"):
        assert asks(query), query
    for query in ("mutex.lock()", "mutex.lock ()", "block file access", "unlock file", "x.locked", "self.mutex.lock", "lock file for writing",
                  "a.lock.acquire", "deadlock", "blockfile", "unlockfile", "lockfile()", "guard->lock", "file locking", "locks[0].lock()", ""):
        assert not asks(query), query


def test_the_script_guide_loads_the_tools_in_a_turn_of_its_own():
    guide = connect.GUIDES["script"]
    first, second = guide.index("Turn 1"), guide.index("Turn 2")
    assert first < guide.index("tools.ToolSearch(") < second < guide.index("tools.mcp.atlas.atlas_map({")
    assert "finish the Script" in guide[first:second] and "new Script" in guide[second:] and "abort" in guide[second:]
    assert guide.isascii() and len(guide) < 1600


def test_both_kinds_of_wrong_pointer_say_how_to_get_a_right_one(shop):
    with running(shop, *STILL) as daemon:
        b = ready(daemon)
        for ptr_id in ("policy.md:L1-L3", make_ptr_id(b.cursor, 10**6)):
            got = call(daemon, "atlas_open", ptr_id=ptr_id)[0]
            assert (got["error"], got["hint"]) == ("invalid_pointer", (
                "Call atlas_map again. Copy the complete ptr_id from hits[].spans[] or media.found[]. Do not construct it from "
                "a file path, locator, line range or shortened ID."))
        assert call(daemon, "atlas_open", ptr_id="p_000000000000_0")[0]["error"] == "stale_generation"


def test_a_refused_trace_says_why_and_records_nothing(shop, monkeypatch):
    put(shop, {"chart.png": b"\x89PNG\r\n\x1a\n" + b"\0" * 64, "terms.pdf": pdf("Refunds take thirty days.")})
    with running(shop, *STILL) as daemon:
        b = all_read(daemon)
        text, page, wrote = pointers_of(daemon, "policy.md")[0], pointers_of(daemon, "terms.pdf")[0], []
        trace = lambda pointers, kind="note": call(daemon, "atlas_trace", kind=kind, pointers=pointers, summary="Thirty days")[0]
        media = until(lambda: daemon.bundle.media_census.sources.get("chart.png"), "the picture is listed").pointer
        record, saved = Daemon.record_trace, (shop / ".atlas" / "traces.v1.json").read_bytes()
        monkeypatch.setattr(Daemon, "record_trace", lambda self, *a, **k: wrote.append(a) or record(self, *a, **k))
        for pointers, error, word in (
                ([media], "invalid_pointer", "only text"), ([text, media], "invalid_pointer", "only text"),
                ([media + "#video:t=1.000", text], "invalid_pointer", "only text"), (["policy.md"], "invalid_pointer", "copy the complete p_"),
                (["policy.md:L1-L3"], "invalid_pointer", "copy the complete p_"), ([text[:9]], "invalid_pointer", "copy the complete p_"),
                ([{"source_id": "policy.md", "line": 1}], "invalid_arguments", "array of exact p_"),
                ({"ptr_id": text}, "invalid_arguments", "array of exact p_"), (["p_000000000000_0"], "stale_generation", "atlas_map again")):
            got = trace(pointers)
            assert got["error"] == error and word in got["hint"], pointers
        assert not wrote
        refused = trace([text, page], "confirmed")
        assert (refused["error"], refused["unopened"]) == ("unverified", ["policy.md", "terms.pdf"])
        assert "atlas_open in this session" in refused["hint"] and (shop / ".atlas" / "traces.v1.json").read_bytes() == saved
        assert all(call(daemon, "atlas_open", ptr_id=p)[0]["verified"] for p in (text, page))
        assert trace([text, page], "confirmed")["status"] == trace([page])["status"] == "recorded"  # text of a PDF is text
        put(shop, {"extra.md": "Gift cards.\n"})
        assert daemon.refresh_now(40).generation != b.generation
        assert trace([text])["error"] == "stale_generation"


def test_a_skipped_ignore_rule_is_told_until_it_is_mended_and_worse_damage_changes_nothing(shop, capsys):
    put(shop, {".gitignore": "out/\n*.log\nfoo\0bar\nhandbook.md\n", "out/o.md": "o\n", "debug.log": "d\n"})
    with running(shop, *STILL) as daemon:
        b = ready(daemon)
        assert {*b.pin.source_obs} == {"policy.md", "notes.md"}
        daemon_module._show(parse_place("status", [str(shop)])[0], daemon.status())
        assert ".gitignore line 3" in capsys.readouterr().out
        assert any(".gitignore line 3" in n for n in call(daemon, "atlas_map")[0]["coverage_gaps"]["notices"])
        put(shop, {".gitignore": "a\0\nb\0\n", "new.md": "New.\n"})
        assert daemon.refresh_now(40) is None and daemon.bundle.generation == b.generation and daemon.state == "blocked"
        put(shop, {".gitignore": "out/\n*.log\nhandbook.md\n"})
        assert "new.md" in daemon.refresh_now(40).pin.source_obs and "notices" not in daemon.bundle.coverage


@pytest.mark.parametrize("step", ["_stat", "_sync", "_publish"])  # while it looks, while it indexes, and before it serves
def test_a_skipped_ignore_rule_is_told_before_there_is_an_index(shop, monkeypatch, capsys, step):
    put(shop, {".gitignore": "*.log\nfoo\0bar\n", "debug.log": "d\n"})
    reached, go, real = threading.Event(), threading.Event(), getattr(Daemon, step)

    def held(self, *args):
        if step != "_stat" or args[0] == "policy.md":
            reached.set()
            assert go.wait(40)
        return real(self, *args)

    monkeypatch.setattr(Daemon, step, held)
    with running(shop, *STILL) as daemon:
        try:
            assert reached.wait(40) and daemon.bundle is None
            status = daemon.status()
            assert "gen_cursor" not in status and [".gitignore line 2" in n for n in status["coverage_gaps"]["notices"]] == [True]
            daemon_module._show(parse_place("status", [str(shop)])[0], status)
            assert "(0 files" in (out := capsys.readouterr().out) and ".gitignore line 2" in out
        finally:
            go.set()
        assert [".gitignore line 2" in n for n in ready(daemon).coverage["notices"]] == [True]


def test_previews_saved_by_the_last_release_are_used_as_they_are(shop, monkeypatch):
    put(shop, {"long.md": "Every parcel that leaves the harbour is weighed, listed and signed for by two people. " * 6})
    path, read, real = shop / ".atlas" / "previews.v1.json", [], Daemon._preview
    with running(shop, *STILL) as daemon:
        b = all_read(daemon)
        generation, made = b.generation, copy.deepcopy(daemon.table.sources)
    marked = {sid: [*entry[:4], [f"{n} saved before ".ljust(108, ".") for n, _ in enumerate(entry[4])], *entry[5:]] for sid, entry in made.items()}

    def write(guard):  # byte for byte as 7be8df33 saves it, and not by what is tested
        payload = json.dumps({"schema": "atlas.previews.v4", "generation": [*generation], "policy_digest": "", "sources": marked,
                              "preview_guard_version": guard}, sort_keys=True, separators=(",", ":"))
        path.write_bytes(f'{{"payload":{payload},"sha256":"{hashlib.sha256(payload.encode()).hexdigest()}"}}\n'.encode("ascii"))
        return PreviewTable.load(path.parent, generation)

    monkeypatch.setattr(Daemon, "_preview", lambda self, sid, raw: read.append(sid) or real(self, sid, raw))
    table = write(_open_guard.GUARD_VERSION)
    assert table.load_status == "ok" and table.sources == marked and marked.keys() == {*SHOP, "long.md"}
    with running(shop, *STILL) as daemon:
        b = all_read(daemon)
        assert daemon.sidecars["previews"] == "ok" and b.generation == generation and not read
        assert b.previews and all(len(text) == 108 and "saved before" in text for text in b.previews.values())

    table = write("other rules")
    assert table.load_status == "guard_mismatch" and table.sources == {}
    with running(shop, *STILL) as daemon:
        b = all_read(daemon)
        assert daemon.sidecars["previews"] == "guard_mismatch" and {*read} == marked.keys()
        assert daemon.table.sources == made and "saved before" not in repr(b.previews)


def test_a_search_says_to_read_around_the_lines(shop):
    with running(shop, *STILL) as daemon:
        ready(daemon)
        assert "Read source_id around :Lstart-Lend" in call(daemon, "atlas_map", query="refund")[0]["hint"]


# --- 5. configuration apart from code -----------------------------------------------------------------

def test_configuration_is_a_kind_of_its_own_everywhere(shop):
    names = [f"conf/app.{s}" for s in "yaml yml json jsonc toml ini cfg xml".split()]
    put(shop, {**{n: f"retry_backoff: harbour {n}\n" for n in names}, "src/net.py": "def retry_backoff(harbour):\n    return harbour\n"})
    assert {modality_of(n) for n in names} == {"config"} and {modality_of(n) for n in ("a.py", "a.gradle", "Dockerfile", "a.sql")} == {"code"}
    with running(shop, *STILL) as daemon:
        ready(daemon)
        found = lambda **more: {h["source_id"] for h in call(daemon, "atlas_map", query="retry_backoff harbour", k=20, **more)[0]["hits"]}
        assert found(modality="config") == {*names} and found(modality="code") == {"src/net.py"} and found() >= {*names, "src/net.py"}
        assert call(daemon, "atlas_map")[0]["modality_counts"] == {"text": 3, "config": 8, "code": 1}
        assert (alone := call(daemon, "atlas_map", modality="config")[0])["files"] == 8 and "media" not in alone
        for sid in ("conf/app.json", "src/net.py"):
            call(daemon, "atlas_trace", kind="note", pointers=pointers_of(daemon, sid)[:1], summary=f"About {sid}")
        for kind, sid in (("config", "conf/app.json"), ("code", "src/net.py")):
            assert [n["summary"] for n in call(daemon, "atlas_map", view="notes", modality=kind)[0]["notes"]] == [f"About {sid}"]


@pytest.mark.parametrize("words_only", [False, True])
def test_only_a_search_of_code_spreads_over_folders(monkeypatch, words_only):
    bundle, orient, used = world({**{f"d{n % 3}/{n}.py": f"def crane_{n}(): return {n}\n" for n in range(9)},
                                  **{f"n{n}.md": f"The crane number {n}." for n in range(9)}}, words_only=words_only), AtlasBackend.orient, []
    monkeypatch.setattr(AtlasBackend, "orient", lambda self, *a, **more: used.append(
        (self is bundle.backend or self is bundle.bridge_backend, self.folder_diversity)) or orient(self, *a, **more))
    before = dict(vars(bundle.backend))
    for kind, spread in (("all", False), ("text", False), ("config", False), ("code", True)):
        used.clear()
        ask(bundle, "crane", modality=kind)
        assert set(used) == {(False, spread)}, kind
    for few in ({"k": 1}, {"k": 2}, {"k": 8, "clean": frozenset()}):  # too few to compare: only code differs from before
        some = copy.copy(bundle)
        some.clean_units, k = few.get("clean", bundle.clean_units), few["k"]
        for kind in ("all", "text", "config", "code"):
            used.clear()
            ask(some, "crane", k, modality=kind)
            assert set(used) == {(False, True) if kind == "code" else (True, not words_only)}, (kind, few)
    assert vars(bundle.backend) == before
    if bundle.bridge_backend:
        # More matches than are ranked for the answer: without the spread, the callers in one folder hide the definition.
        bundle = world({**{f"calls/{n}.py": f"def lift_{n}(load): return crane(load, {n})\n" for n in range(20)},
                        "lib/0.py": "def crane_50(): return 50\n", **{f"n{n}.md": f"The crane number {n}." for n in range(20)}})
        before = dict(vars(bundle.bridge_backend))
        used.clear()
        got = ask(bundle, "crane", 2, modality="code", include_bridges=True)
        assert set(used) == {(False, True)}
        assert len({h["source_id"].split("/")[0] for h in got["hits"]}) == 2
        assert vars(bundle.bridge_backend) == before


# --- 6. pointers left out of notes ----------------------------------------------------------------------

def test_a_note_says_how_many_of_its_pointers_were_left_out(monkeypatch):
    notes = [{"id": f"n{i}", "label": "agent_note", "summary": "Seen", "pointers": [
        {"ptr_id": f"p_{i:012x}_{j}", "locator": f"file-{j}.md:L1-L9"} for j in range(n)]} for i, n in enumerate((20, 1, 12, 20))]
    whole, sizes, payload = copy.deepcopy(notes), [], {"totals": {"notes": 4}, "notes": notes, "truncated": True}
    sizes.append(_excess(payload, 0, LONGEST_ID))
    for _ in _shed(payload):
        sizes.append(_excess(payload, 0, LONGEST_ID))
        assert payload["totals"] == {"notes": 4} and payload["truncated"]
        for note, full in zip(payload["notes"], whole):  # the order stays, and what is left is the beginning
            left, omitted = len(note["pointers"]), note.get("pointers_omitted", 0)
            assert left >= 1 and note["pointers"] == full["pointers"][:left] and left + omitted == len(full["pointers"])
            assert ("pointers_omitted" in note) == (omitted > 0) and {**note, "pointers": 0, "pointers_omitted": 0} == {
                **full, "pointers": 0, "pointers_omitted": 0}
    assert payload["notes"] == [] and all(a > b for a, b in zip(sizes, sizes[1:]))


def test_notes_under_a_tight_limit_count_what_they_leave_out(shop):
    put(shop, {f"{'folder-with-a-long-name/' * 4}{n:02}.md": f"# File {n}\n" for n in range(20)})
    with running(shop, *STILL) as daemon:
        b = ready(daemon)
        pointers = [make_ptr_id(b.cursor, int(u)) for u in b.pin.active_ids][:20]
        for n in range(6):
            call(daemon, "atlas_trace", kind="note", pointers=pointers, summary=f"Note {n}")
        got, size = call(daemon, "atlas_map", rid=LONGEST_ID, view="notes")
        assert size <= MAP_BUDGET and got["truncated"] and got["totals"] == {"notes": 6} and got["notes"]
        assert all(n["pointers"] and len(n["pointers"]) + n.get("pointers_omitted", 0) == 20 for n in got["notes"])
        assert any("pointers_omitted" in n for n in got["notes"])
