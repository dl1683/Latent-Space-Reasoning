"""Quiet-time enrichment, previews and encoder choice of a running daemon. Scores come from a stand-in worker process."""
import contextlib
import copy
import dataclasses
import gc
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import zipfile
from concurrent.futures import Future
from types import SimpleNamespace

import fitz
import pytest

from atlas import chunk, daemon as daemon_module, embed, extract, mcp_living, nli_worker, ram_guard, snapshot, traces
from atlas.daemon import PREVIEW_CHARS, SCOPE_CHARS, Daemon
from atlas.embed import HashingEncoder
from atlas.engine import Atlas
from atlas.mcp_living import parse_place
from atlas.snapshot import AtlasSnapshot
from atlas.tensions import TensionStore
from atlas.traces import TraceStore, UnitRef, make_ptr_id
from atlas.worker_sup import WorkerResult

REPO = Path(__file__).resolve().parents[2]
PATIENCE_S = 40.0  # a loaded machine is slow, not wrong
REAL_MODEL = os.environ.get(nli_worker.MODEL_DIR_ENV) and os.path.abspath(os.environ[nli_worker.MODEL_DIR_ENV])
SECRET = "AKIAIOSFODNN7EXAMPLE"
SHOP = {
    "policy.md": "# Refund policy\n\nCustomers receive a full refund within thirty days of purchase.\n",
    "handbook.md": "# Refund handbook\n\nCustomers never receive a full refund within thirty days of purchase.\n",
    "notes.md": "# Notes\n\nThis document supersedes policy.md.\n",
}
WORKER = """
import json, os, sys, time
here = os.path.dirname(__file__)
with open(os.path.join(here, "worker.pid"), "w") as f:
    f.write(str(os.getpid()))
request = json.load(sys.stdin)
ballast = bytearray(64 << 20)
while os.path.exists(os.path.join(here, "hold")):
    time.sleep(0.02)
told = lambda name: os.path.exists(os.path.join(here, name))
print(json.dumps({"ok": True, "status": "ok", "custody": request["custody"],
    "model_spec": "wrong-spec" if told("lie") else request["custody"]["model_spec"],
    "unscored": [p["edge_id"] for p in request["pairs"]] if told("mute") else [],
    "results": [] if told("mute") else [{"edge_id": p["edge_id"], "nli_contra": 0.9, "nli_entail": 0.05, "nli_neutral": 0.05,
        "premise_span": [0, len(p["premise"])], "hypothesis_span": [0, len(p["hypothesis"])]} for p in request["pairs"]]}))
"""


def put(root, files):
    for rel, data in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data if isinstance(data, bytes) else data.encode())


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


def indexed(daemon):
    return until(lambda: daemon.state in ("watching", "read_only") and daemon.current_bundle(0.1), "it is indexed")


def scores(bundle):
    return [e for e in bundle.tensions.edges.values() if e["kind"].startswith("nli_")]


def lock_is_free(root):
    fd = os.open(root / ".atlas" / "daemon.lock", os.O_RDWR)
    try:
        return snapshot._try_os_lock(fd)
    finally:
        os.close(fd)


@pytest.fixture
def shop(tmp_path, monkeypatch):
    """A small folder on a computer without any model."""
    for name in (embed.BGE_ONNX_ENV, nli_worker.MODEL_DIR_ENV):
        monkeypatch.setenv(name, str(tmp_path / "no-model"))
    root = tmp_path / "shop"
    put(root, SHOP)
    return root


@pytest.fixture
def worker(tmp_path, monkeypatch):
    """Puts the stand-in in place of the scoring model; it waits for as long as `hold` exists."""
    return install_worker(tmp_path / "worker", monkeypatch.setattr, monkeypatch.setenv)


def install_worker(folder, setattr_, setenv):
    put(folder, {"stand_in_nli.py": WORKER, "model.onnx": "model", "tokenizer.json": "tokenizer"})
    setenv("PYTHONPATH", str(folder))
    setattr_(daemon_module, "NLI_MODULE", "stand_in_nli")
    model = nli_worker.Model(folder / "model.onnx", folder / "tokenizer.json", tuple(nli_worker.FIELDS.values()))
    setattr_(nli_worker, "find_model", lambda: model)
    return SimpleNamespace(hold=folder / "hold", pid=folder / "worker.pid", folder=folder)


def ref_of(bundle, sid):
    uid, entry = int(bundle.pin._generation.source_to_units[sid][0]), bundle.pin.source_obs[sid]
    return UnitRef(sid, uid, entry["occurrence_id"], snapshot.pointer_content_sha256(bundle.pin.pointers[uid]),
                   entry["content_sha256"], entry.get("extractor_spec_sha256", ""))


# --- enrichment ------------------------------------------------------------------------------

def test_quiet_time_enriches_the_generation_being_served(shop, worker, monkeypatch):
    go, reconcile, locked = threading.Event(), TensionStore.reconcile_full, []

    def watched(self, *args, **more):
        locked.append(daemon.fence._is_owned())
        return reconcile(self, *args, **more)

    monkeypatch.setattr(TensionStore, "reconcile_full", watched)
    quiet = Daemon._quiet
    monkeypatch.setattr(Daemon, "_quiet", lambda self: go.is_set() and quiet(self))
    with running(shop) as daemon:
        first = indexed(daemon)
        [edge] = first.tensions.edges.values()  # found while indexing
        assert (edge["kind"], edge["src"]["source_id"], edge["dst"]["source_id"]) == (
            "explicit_supersession", "notes.md", "policy.md")
        assert first.tensions.needs_reconcile and first.tensions.generation == first.generation
        daemon.record_trace(first.cursor, "note", [ref_of(first, "policy.md")], "event", "Kept through enrichment")
        go.set()
        now = until(lambda: scores(daemon.bundle) and daemon.bundle, "similar passages are scored")
        assert now.pin is first.pin and now.generation == first.generation and locked == [False]
        assert edge["id"] in now.tensions.edges and not now.tensions.needs_reconcile
        assert [n["summary"] for n in now.traces.agent_notes] == ["Kept through enrichment"]
        assert list(first.tensions.edges) == [edge["id"]]  # a bundle never changes under its readers
        found = [e for e in scores(now) if {e["src"]["source_id"], e["dst"]["source_id"]} == {"policy.md", "handbook.md"}]
        assert [e["channel"] for e in found] == ["CANDIDATE"]
        for side in ("src", "dst"):
            end = found[0][side]
            assert hashlib.sha256((shop / end["source_id"]).read_bytes()[slice(*end["span"])]).hexdigest() == end["digest"]
        until(lambda: daemon.job is None and daemon.pairs == (now.generation, []), "nothing is left to score")
    assert set(TensionStore.load(shop / ".atlas", now.generation).edges) == set(daemon.bundle.tensions.edges)


def watch_asked(monkeypatch):
    asked, start = [], daemon_module.WorkerSupervisor.try_start
    monkeypatch.setattr(daemon_module.WorkerSupervisor, "try_start",
                        lambda self, module, request: asked.append(request) or start(self, module, request))
    return asked


def watch_collected(monkeypatch):
    """The futures of the jobs that `_merge_scores` is completely done with."""
    collected, merge = [], Daemon._merge_scores

    def merging(self):
        job = self.job
        merge(self)
        if job and self.job is None:
            collected.append(job[0])

    monkeypatch.setattr(Daemon, "_merge_scores", merging)
    return collected


def test_an_edit_ends_the_scoring_of_what_it_replaced_and_does_not_wait_for_it(shop, worker, monkeypatch):
    merged, merge = [], TensionStore.merge_nli_results
    monkeypatch.setattr(TensionStore, "merge_nli_results", lambda self, rows, gen, *a: merged.append(gen) or merge(self, rows, gen, *a))
    ended, end = [], daemon_module.WorkerSupervisor.cancel_and_reap
    monkeypatch.setattr(daemon_module.WorkerSupervisor, "cancel_and_reap", lambda self, **how: ended.append(how) or end(self, **how))
    put(worker.folder, {"hold": ""})
    with running(shop) as daemon:
        old = until(lambda: daemon.job and daemon.bundle, "a job is running")
        job = daemon.job[0]
        put(shop, {"handbook.md": SHOP["handbook.md"].replace("never", "always")})
        assert job.result(PATIENCE_S).status == "cancelled" and worker.hold.exists()  # it would never have ended by itself
        new = until(lambda: daemon.bundle.generation != old.generation and daemon.bundle, "the edit is served")
        assert ended and all(how == {"close": False, "wait_s": 0.0} for how in ended) and not scores(new)
        worker.hold.unlink()
        now = until(lambda: scores(daemon.bundle) and daemon.bundle, "the new generation is scored")
        assert merged and old.generation not in merged and now.generation == new.generation
        assert copy.deepcopy(now.tensions).validate_endpoints(daemon_module._active(now.pin.source_obs)) == []


def test_scoring_that_was_ended_for_a_file_that_was_only_touched_is_done_again(shop, worker):
    put(worker.folder, {"hold": ""})
    with running(shop) as daemon:
        old = until(lambda: daemon.job and daemon.bundle, "a job is running")
        job, was = daemon.job[0], (shop / "handbook.md").stat()
        os.utime(shop / "handbook.md", ns=(was.st_atime_ns, was.st_mtime_ns + 10**9))
        assert job.result(PATIENCE_S).status == "cancelled"
        worker.hold.unlink()
        assert until(lambda: scores(daemon.bundle) and daemon.bundle, "it is scored after all").generation == old.generation


@pytest.mark.parametrize("what, kept", [(None, True), ("lie", False), ("model.onnx", False), ("tokenizer.json", False)])
def test_only_scores_of_the_exact_model_that_was_asked_are_kept(shop, worker, monkeypatch, what, kept):
    collected = watch_collected(monkeypatch)
    put(worker.folder, {"hold": "", **({"lie": ""} if what == "lie" else {})})
    with running(shop) as daemon:
        first = until(lambda: daemon.job and daemon.bundle, "a job is running")
        job, custody = daemon.job[0], daemon.job[1]
        assert custody["model_spec"]["onnx_sha256"] == hashlib.sha256(b"model").hexdigest()
        if not kept and what != "lie":  # other bytes that neither size nor time shows
            path = worker.folder / what
            was = path.stat()
            path.write_bytes(path.read_bytes()[::-1])
            os.utime(path, ns=(was.st_atime_ns, was.st_mtime_ns))
        worker.hold.unlink()
        until(lambda: job in collected, "it was collected")
        assert job.result().ok and daemon.bundle.generation == first.generation and bool(scores(daemon.bundle)) == kept
        if kept:
            assert {e["detail"]["model_id"] for e in scores(daemon.bundle)} == {custody["model_spec"]["fingerprint"]}


def test_a_worker_that_may_not_run_and_pairs_without_statements_are_tried_once(shop, worker, monkeypatch):
    monkeypatch.setattr(daemon_module, "BATCH_PAIRS", 1)
    put(worker.folder, {"mute": ""})
    put(shop, {f"part{i}.md": f"Customers receive a full refund within thirty days of purchase, says part {i}.\n" for i in range(4)})
    asked, collected = watch_asked(monkeypatch), watch_collected(monkeypatch)
    with running(shop) as daemon:
        until(lambda: daemon.pairs[1] == [] and len(collected) == len(asked) > 1 and daemon.job is None, "all were tried")
        assert len(asked) == len(daemon.scored) and not scores(daemon.bundle)
        assert all(r["clauses"] and any("\n" in p["premise"] + p["hypothesis"] for p in r["pairs"]) for r in asked)  # as written
        refused = []

        def uncontained(self, module, request):
            refused.append(request)
            future = Future()
            future.set_result(WorkerResult(False, "containment_error", error="no job object"))
            return future

        monkeypatch.setattr(daemon_module.WorkerSupervisor, "try_start", uncontained)
        before = daemon.bundle.generation
        put(shop, {"part0.md": "Customers receive a full refund within forty days of purchase.\n"})
        until(lambda: refused and daemon.job is None and daemon.pairs[1] == [], "it was refused")
        assert len(refused) == 1 and daemon.bundle.generation != before and daemon.state == "watching"


def test_an_edit_is_scored_before_what_is_left_and_nothing_twice(shop, worker, monkeypatch):
    monkeypatch.setattr(daemon_module, "MAX_SCORED", 1)
    claim = "Customers receive a full refund within {} days of purchase, says part {}.\n"
    put(shop, {f"part{i}.md": claim.format("thirty", i) for i in range(6)})
    asked = watch_asked(monkeypatch)
    with running(shop) as daemon:
        for edit in range(3):
            if edit:
                before = daemon.bundle.generation
                put(shop, {"part5.md": claim.format(f"forty {edit}", 5)})
                until(lambda: daemon.bundle.generation != before, "the edit is served")
            until(lambda: len(asked) > edit and daemon.job is None, "one more pair is scored")
            assert not edit or "part5.md" in asked[edit]["custody"]["endpoint_shas"]
        assert len(asked) == 3


def test_quiet_work_gives_way_to_a_file_that_is_waiting_to_be_read(shop):
    with running(shop) as daemon:
        indexed(daemon)
        until(lambda: not daemon.bundle.tensions.needs_reconcile, "quiet work is done")
    idle = Daemon(daemon_module.Place(daemon.root, daemon.index), daemon.options)
    idle.stats = idle._look()[0]
    idle._give_way()
    idle.suspect("policy.md")
    with pytest.raises(InterruptedError):
        idle._give_way()
    idle.asked, idle.looked = 1, 0.0
    put(shop, {"new.md": "Gift cards.\n"})
    with pytest.raises(InterruptedError, match="folder changed"):
        idle._give_way()


def test_quiet_reading_never_stops_anyone_from_deleting_or_renaming_a_file(shop, monkeypatch):
    with running(shop) as daemon:
        indexed(daemon)
    idle = Daemon(daemon_module.Place(daemon.root, daemon.index), daemon.options)
    idle.stats = idle._look()[0]
    files, check = daemon_module._Files(idle, ["policy.md"]), chunk._verify_scanned_handle
    raw = (shop / "policy.md").read_bytes()
    assert files["policy.md"] == raw

    todo, refused = [], []

    def while_open(*arguments):
        check(*arguments)
        if todo:
            try:
                todo.pop()()
            except OSError as exc:
                refused.append(exc)

    monkeypatch.setattr(chunk, "_verify_scanned_handle", while_open)
    for change in (lambda: os.rename(shop / "policy.md", shop / "old.md"), lambda: os.unlink(shop / "policy.md")):
        (shop / "policy.md").write_bytes(raw)
        todo.append(change)
        with contextlib.suppress(OSError):  # it may notice that the file is gone, or return what it had opened
            assert files["policy.md"] == raw
        assert not todo and not refused
    assert not (shop / "policy.md").exists()


def test_enrichment_that_fails_never_holds_back_an_edit(shop, worker, monkeypatch):
    def broken(*_args, **_more):
        raise RuntimeError("no such luck")

    for name in ("update_incremental", "reconcile_full"):
        monkeypatch.setattr(TensionStore, name, broken)
    monkeypatch.setattr(Daemon, "_step_details", broken)
    monkeypatch.setattr(Daemon, "_preview", broken)
    with running(shop) as daemon:
        before = indexed(daemon)
        put(shop, {"new.md": "# New\n\nGift cards.\n"})
        now = until(lambda: daemon.bundle.generation != before.generation and daemon.bundle, "the edit is served")
        assert "new.md" in now.pin.source_obs and now.tensions.needs_reconcile and not now.tensions.edges
        assert now.journal.query_since(before.cursor)["transitions"][0]["retired_ptr_ids"] == "unknown"
        until(lambda: daemon.state == "watching", "it goes on")


def test_the_worker_is_gone_before_the_lock_is_released(shop, worker, monkeypatch):
    put(worker.folder, {"hold": ""})
    calls = []
    with running(shop) as daemon:
        reap = daemon._worker_sup.cancel_and_reap

        def watched(**more):
            done = reap(**more)
            calls.append((more.get("close"), done, lock_is_free(shop)))
            return done

        monkeypatch.setattr(daemon._worker_sup, "cancel_and_reap", watched)
        until(lambda: daemon.job and worker.pid.exists() and worker.pid.read_text(), "a job is running")
        job = daemon.job[0]
    assert calls == [(True, True, False)] and lock_is_free(shop)
    assert job.result(0).status == "cancelled"
    assert daemon._worker_sup.try_start("stand_in_nli", {}).result(0).status == "closed"


@pytest.mark.parametrize("real", [False, pytest.param(True, marks=pytest.mark.skipif(
    not REAL_MODEL, reason=f"{nli_worker.MODEL_DIR_ENV} names no local model"))], ids=["stand-in", "real-model"])
def test_four_scoring_rounds_leave_no_memory_behind(shop, tmp_path, real, record_property):
    pytest.importorskip("psutil")
    env = {**os.environ, "PYTHONPATH": str(REPO), **({nli_worker.MODEL_DIR_ENV: REAL_MODEL} if real else {})}
    shown = subprocess.run([sys.executable, "-B", __file__, str(shop), "" if real else str(tmp_path / "worker")], cwd=REPO,
                           text=True, env=env, capture_output=True, timeout=240)
    assert shown.returncode == 0, shown.stderr
    found = json.loads(shown.stdout.splitlines()[-1])
    record_property("residual_bytes", found["after"] - found["before"])
    print(found, "residual KiB:", (found["after"] - found["before"]) / 1024)
    assert found["rounds"] == 4 and found["scored"] >= 4
    if real:
        folder = Path(REAL_MODEL)
        assert found["models"] == [nli_worker.compute_nli_model_spec(
            next(folder.rglob("*int8*.onnx")), folder / "tokenizer.json")["fingerprint"]]
    assert found["after"] - found["before"] <= 2 * 2**20, found


def measure_scoring_rounds(shop, folder):
    """In a process of its own: resident bytes before and after four rounds that a model answered, once others have warmed
    it up. Without `folder` the local model is used."""
    import psutil

    if folder:
        install_worker(Path(folder), setattr, os.environ.__setitem__)
    rounds, merge = [], Daemon._merge_scores

    def counted(self):
        job = self.job
        merge(self)
        if job and self.job is None and (result := job[0].result()).ok and result.payload["results"]:
            rounds.append((len(result.payload["results"]), result.payload["model_spec"]["fingerprint"]))

    Daemon._merge_scores = counted
    with running(shop) as daemon:
        until(lambda: scores(daemon.bundle) if daemon.bundle else None, "the first round is over")

        def resident(more):
            for _ in range(more):
                seen = len(rounds)
                daemon.scored, daemon.pairs = set(), (None, [])
                until(lambda: daemon.wake.set() or len(rounds) > seen, "a round is over")
            gc.collect()
            return psutil.Process().memory_info().rss

        before, warm = resident(3), len(rounds)
        after, counted_rounds = resident(4), rounds[warm:]
        print(json.dumps({"before": before, "after": after, "rounds": len(counted_rounds),
                          "scored": sum(n for n, _ in counted_rounds), "models": sorted({m for _, m in counted_rounds})}))


# --- one writer ------------------------------------------------------------------------------

def test_one_thread_writes_everything_and_answers_when_it_is_on_disk(shop, monkeypatch):
    saves, swaps, save = [], [], traces._Sidecar.save

    def saving(self, index):
        saves.append((type(self).__name__, threading.get_ident(), lock_is_free(shop)))
        return save(self, index)

    def setting(self, name, value):
        if name == "bundle" and value is not None:
            swaps.append(threading.get_ident())
        object.__setattr__(self, name, value)

    monkeypatch.setattr(traces._Sidecar, "save", saving)
    monkeypatch.setattr(Daemon, "__setattr__", setting)
    stored = lambda: json.loads((shop / ".atlas/traces.v1.json").read_bytes())["payload"]
    with running(shop) as daemon:
        b, seen = indexed(daemon), []

        def remark(n):
            daemon.record_trace(b.cursor, "note", [ref_of(b, "policy.md")], f"event {n}", f"Remark {n}")
            seen.append(f"Remark {n}" in [note["summary"] for note in stored()["agent_notes"]])

        asking = [threading.Thread(target=remark, args=(n,)) for n in range(8)]
        [t.start() for t in asking], [t.join(PATIENCE_S) for t in asking]
        assert seen == [True] * 8 and len(daemon.bundle.traces.agent_notes) == 8  # none was lost to another
        with pytest.raises(traces.TraceError, match="stale_generation"):
            daemon.record_trace("0" * 32 + ":1:1:" + "0" * 16, "note", [ref_of(b, "policy.md")], "late", "Too late")
        for sid in ("policy.md", "notes.md"):
            assert daemon.buffer_coaccess(b.generation, sid, "one")
        assert not stored()["coaccess_edges"]
    assert list(stored()["coaccess_edges"]) == ["notes.md\0policy.md"] and saves[-1][0] == "TraceStore"  # while stopping
    assert {who for _, who, _ in saves} | set(swaps) == {daemon.writer} != {threading.get_ident()}
    assert not any(free for *_, free in saves)  # the folder was still ours
    with pytest.raises(ConnectionAbortedError):
        daemon.record_trace(b.cursor, "note", [], "never", "The writer has ended")
    assert daemon.buffer_coaccess(b.generation, "policy.md", "one") is False


def test_a_busy_writer_never_records_what_it_reported_as_not_recorded(shop, monkeypatch):
    sync, reached, go = Daemon._sync, threading.Event(), threading.Event()

    def held(*args):
        reached.set()
        assert go.wait(PATIENCE_S)
        return sync(*args)

    with running(shop) as daemon:
        b = indexed(daemon)
        monkeypatch.setattr(Daemon, "_sync", held)
        monkeypatch.setattr(daemon_module, "TRACE_WAIT_S", 0.1)
        try:
            put(shop, {"more.md": "# More\n"})
            assert reached.wait(PATIENCE_S)
            assert daemon.buffer_coaccess(b.generation, "policy.md", "one") is None  # it is noted when its turn comes
            with pytest.raises(TimeoutError):
                daemon.record_trace(b.cursor, "note", [ref_of(b, "policy.md")], "event", "Not recorded")
            answer = mcp_living.LivingSession(daemon, "one").reply("tools/call", {"name": "atlas_trace", "arguments": {
                "kind": "dead_end", "pointers": [make_ptr_id(b.cursor, ref_of(b, "policy.md").unit_id)]}})
            assert answer["isError"] and json.loads(answer["content"][0]["text"])["error"] == "busy"
        finally:
            go.set()
        now = until(lambda: daemon.bundle.generation != b.generation and daemon.bundle, "the edit is served")
        until(lambda: daemon.requests.empty(), "every request had its turn")
        assert not now.traces.agent_notes and not daemon.bundle.traces.agent_notes and not daemon.bundle.traces.units


def test_a_trace_that_had_begun_is_waited_for_and_recorded_once(shop, monkeypatch):
    save, saves = TraceStore.save, []

    def slow_save(self, *args, **kwargs):
        saves.append(threading.current_thread())
        time.sleep(0.5)
        return save(self, *args, **kwargs)

    monkeypatch.setattr(Daemon, "_quiet", lambda self: None)  # nothing else keeps the writer busy
    with running(shop) as daemon:
        b = indexed(daemon)
        ref = ref_of(b, "policy.md")
        assert daemon.buffer_coaccess(b.generation, "policy.md", "one") is not None
        monkeypatch.setattr(TraceStore, "save", slow_save)
        monkeypatch.setattr(daemon_module, "TRACE_WAIT_S", 0.1)  # it runs out while the store is being saved
        assert daemon.record_trace(b.cursor, "note", [ref], "event", "Begun", session="one")["status"] == "recorded"
        assert len(saves) == 1 and saves[0] is not threading.current_thread()
        monkeypatch.setattr(daemon_module, "TRACE_WAIT_S", PATIENCE_S)
        assert daemon.record_trace(b.cursor, "note", [ref], "event", "Begun", session="one")["status"] == "duplicate"
        assert len(saves) == 1 and len(daemon.bundle.traces.agent_notes) == 1


def test_a_long_reading_of_files_does_not_hold_up_a_trace(shop, monkeypatch):
    read, slow = chunk._read_scanned_file, threading.Event()
    monkeypatch.setattr(chunk, "_read_scanned_file", lambda *a, **k: slow.is_set() and time.sleep(0.05) or read(*a, **k))
    with running(shop) as daemon:
        b = indexed(daemon)
        slow.set()
        put(shop, {f"more{i}.md": f"# More {i}\n" for i in range(100)})  # five seconds of reading
        until(lambda: daemon.state == "syncing", "it reads")
        assert daemon.record_trace(b.cursor, "note", [ref_of(b, "policy.md")], "event", "In between")["status"] == "recorded"
        assert daemon.state == "syncing" and daemon.bundle.cursor == b.cursor
        slow.clear()


def test_a_failed_final_trace_flush_is_acknowledged_as_a_failed_run(shop, monkeypatch, capsys):
    monkeypatch.setattr(Daemon, "_quiet", lambda self: None)
    place, args = parse_place("daemon", [str(shop), "--poll-s", "0.05"], options=True)
    daemon, codes = Daemon(place, vars(args)), []
    thread = threading.Thread(target=lambda: codes.append(daemon.run()))
    thread.start()
    try:
        bundle = indexed(daemon)
        assert daemon.buffer_coaccess(bundle.generation, "policy.md", "one") is not None
        assert daemon.buffer_coaccess(bundle.generation, "notes.md", "one") is not None

        def fail_save(*_args, **_more):
            raise OSError("disk full")

        monkeypatch.setattr(TraceStore, "save", fail_save)
    finally:
        daemon.stop()
        thread.join(PATIENCE_S)
    assert not thread.is_alive() and codes == [1]
    assert daemon.final_flush_done and daemon.final_flush_error == "OSError: disk full"
    err = capsys.readouterr().err
    assert "final trace flush failed: OSError: disk full" in err and "Traceback" not in err
    assert lock_is_free(shop)


# --- what is left behind when something fails ------------------------------------------------

def watch_lock_file(monkeypatch):
    opened, open_ = [], os.open

    def opening(path, *args, **more):
        fd = open_(path, *args, **more)
        if str(path).endswith("daemon.lock"):
            opened.append(fd)
        return fd

    monkeypatch.setattr(os, "open", opening)
    return opened


def closed(fd):
    try:
        os.fstat(fd)
        return False
    except OSError:
        return True


@pytest.mark.parametrize("failing", ["PdfWorker", "LoopbackServer", "_write_private"])
def test_a_daemon_that_cannot_start_leaves_nothing_behind(shop, monkeypatch, failing):
    def broken(*_args, **_more):
        raise OSError("no such luck")

    opened, before = watch_lock_file(monkeypatch), set(threading.enumerate())
    monkeypatch.setattr(extract if failing == "PdfWorker" else daemon_module, failing, broken)
    place, args = parse_place("daemon", [str(shop)], options=True)
    with pytest.raises(OSError, match="no such luck"):
        Daemon(place, vars(args)).run()
    [fd] = opened
    assert closed(fd) and extract.pdf_worker is None and set(threading.enumerate()) <= before
    monkeypatch.undo()
    assert lock_is_free(shop)


@pytest.mark.parametrize("fails_at", [0, 1])
def test_a_thread_that_cannot_start_still_closes_the_lock(shop, monkeypatch, fails_at):
    opened, start, calls = watch_lock_file(monkeypatch), threading.Thread.start, []

    def starting(thread, *args, **more):
        calls.append(thread)
        if len(calls) == fails_at + 1:
            raise RuntimeError("no thread available")
        return start(thread, *args, **more)

    monkeypatch.setattr(threading.Thread, "start", starting)
    place, args = parse_place("daemon", [str(shop)], options=True)
    with pytest.raises(RuntimeError, match="no thread available") as failure:
        Daemon(place, vars(args)).run()
    assert "cannot join thread before it is started" not in str(failure.value)
    assert len(opened) == 1 and closed(opened[0]) and extract.pdf_worker is None
    monkeypatch.undo()
    assert lock_is_free(shop)


def test_a_second_daemon_closes_the_lock_it_did_not_get(shop, monkeypatch):
    with running(shop) as daemon:
        indexed(daemon)
        worker_of_the_first, opened = extract.pdf_worker, watch_lock_file(monkeypatch)
        assert Daemon(daemon_module.Place(daemon.root, daemon.index), daemon.options).run() == mcp_living.LOCK_HELD_EXIT
        assert [closed(fd) for fd in opened] == [True] and extract.pdf_worker is worker_of_the_first
        assert not lock_is_free(shop)


@pytest.mark.skipif(os.name != "nt", reason="only Windows opens files by native handles")
@pytest.mark.parametrize("module, name", [("msvcrt", "open_osfhandle"), ("os", "fdopen")])
def test_a_file_that_cannot_be_opened_leaks_no_handle(shop, monkeypatch, module, name):
    psutil = pytest.importorskip("psutil")

    def broken(*_args):
        raise OSError("no such luck")

    process, path = psutil.Process(), shop / "policy.md"
    daemon_module._open_without_blocking(path).close()
    monkeypatch.setattr(sys.modules[module], name, broken)
    before = process.num_handles()
    for _ in range(50):
        with pytest.raises(OSError, match="no such luck"):
            daemon_module._open_without_blocking(path)
    assert process.num_handles() - before < 25


# --- what a bundle carries -------------------------------------------------------------------

def pdf(*pages):
    doc = fitz.open()
    for text in pages:
        doc.new_page().insert_text((72, 72), text)
    return doc.tobytes()


def test_previews_and_scopes_come_with_the_bundle_and_read_no_file_again(shop, monkeypatch):
    long = "Storage keeps every record until the retention policy removes it. " * 40
    deep = "a-rather-long-folder-name/with-another-one-inside/plain.txt"
    put(shop, {deep: long, "keys.md": f"# Key {SECRET}\n\naws_access_key_id = {SECRET}\nregion = eu\n", ".env": SECRET,
               "review.pdf": pdf("Quarterly review\nRetention covers seven regions and nineteen vendors this year.")})
    read, publish, stage, reads, staged = chunk._read_scanned_file, Daemon._publish, snapshot._stage_source, [], []
    publishing = threading.local()

    def reading(path, *args, **more):
        reads.append((path.name, getattr(publishing, "now", False)))
        return read(path, *args, **more)

    def watched(self, stats):
        publishing.now = True
        try:
            publish(self, stats)
        finally:
            publishing.now = False

    quiet = daemon_module._open_without_blocking
    monkeypatch.setattr(chunk, "_read_scanned_file", reading)
    monkeypatch.setattr(daemon_module, "_open_without_blocking",
                        lambda path: reads.append((path.name, getattr(publishing, "now", False))) or quiet(path))
    monkeypatch.setattr(Daemon, "_publish", watched)
    monkeypatch.setattr(snapshot, "_stage_source", lambda sid, *a, **k: staged.append(sid) or stage(sid, *a, **k))
    with running(shop) as daemon:
        first = indexed(daemon)
        assert reads and not any(during for _, during in reads)
        assert set(first.previews) == set(map(int, first.pin.active_ids)) and set(first.scopes) == set(first.pin.source_obs)
        shown = {}
        for uid, text in first.previews.items():
            shown.setdefault(first.pin.pointers[uid].source_id, []).append(text)
        assert all(len(t) <= PREVIEW_CHARS and "\n" not in t for texts in shown.values() for t in texts)
        assert shown["policy.md"] == [" ".join(SHOP["policy.md"].split())]
        assert all(t.endswith("\u2026") and t[:-1] in long for t in shown[deep])
        assert shown["review.pdf"][0].startswith("Quarterly review Retention covers")
        assert SECRET not in repr((first.previews, first.scopes)) and "region = eu" in shown["keys.md"][0]
        assert all(len(s) <= SCOPE_CHARS for s in first.scopes.values()) and ".env" not in first.scopes
        assert (first.scopes["policy.md"], first.scopes["review.pdf"]) == ("Refund policy", "Quarterly review")
        assert first.scopes[deep].startswith("\u2026") and deep.endswith(first.scopes[deep][1:])

        put(shop, {"notes.md": "# Changed notes\n\nNothing here.\n"})
        now = until(lambda: daemon.bundle.generation != first.generation and daemon.bundle, "the edit is served")
        assert now.scopes["notes.md"] == "Changed notes" and set(now.previews) == set(map(int, now.pin.active_ids))
        assert first.scopes["notes.md"] == "Notes"
    staged.clear()
    with running(shop) as daemon:  # a restart serves the saved ones
        again = indexed(daemon)
        assert again.generation == now.generation and (again.previews, again.scopes) == (now.previews, now.scopes)
    assert staged == []
    kept = b"".join(p.read_bytes() for p in (shop / ".atlas").glob("*.v1.json"))
    assert SECRET.encode() not in kept


def test_an_index_built_elsewhere_gets_its_previews_in_quiet_time(shop):
    encoder = HashingEncoder(dim=64)
    Atlas(AtlasSnapshot.build_from_sources([(s, d.encode()) for s, d in SHOP.items()], encoder), encoder).save(shop / ".atlas")
    with running(shop) as daemon:
        first = indexed(daemon)
        now = until(lambda: len(daemon.bundle.previews) == len(SHOP) and daemon.bundle, "its files were read")
        assert now.generation == first.generation and now.scopes["policy.md"] == "Refund policy"


def test_the_history_names_pages_and_pointers_and_openings_link_their_sources(shop):
    put(shop, {"review.pdf": pdf("The first page covers vendors and regions.", "The second page covers invoices.")})
    with running(shop) as daemon:
        old = indexed(daemon)
        for sid in ("policy.md", "notes.md"):
            assert daemon.buffer_coaccess(old.generation, sid, "one")
        assert daemon.buffer_coaccess(old.generation, "handbook.md", "another")
        put(shop, {"review.pdf": pdf("The first page covers vendors and regions.", "The second page is about deliveries.")})
        now = until(lambda: daemon.bundle.generation != old.generation and daemon.bundle, "the edit is served")
        assert list(now.traces.coaccess_edges) == ["notes.md\0policy.md"]  # of one session, and kept across the edit
        assert not daemon.buffer_coaccess(old.generation, "policy.md")
        step = now.journal.query_since(old.cursor)["transitions"][0]  # a rotation may follow as a step of its own
        assert step["changed_locators"] == [{"source_id": "review.pdf", "locators": ["pdf:page=1"]}]
        for name, bundle, cursor in (("retired_ptr_ids", old, old.cursor), ("current_ptr_ids", now, now.cursor)):
            ids = [make_ptr_id(cursor, u) for u in bundle.pin._generation.source_to_units["review.pdf"]]
            assert step[name] == [{"source_id": "review.pdf", "ptr_ids": ids}] and len(ids) == 2
        for sid in ("policy.md", "handbook.md"):
            assert daemon.buffer_coaccess(now.generation, sid, "one")
    traces = json.loads((shop / ".atlas/traces.v1.json").read_bytes())["payload"]
    assert "handbook.md\0policy.md" in traces["coaccess_edges"]  # saved when the daemon stopped


def test_the_pointers_an_edit_made_current_open_even_after_the_rotation_it_triggered(shop, monkeypatch):
    maintain = Atlas.maintain
    monkeypatch.setattr(Atlas, "maintain", lambda self, **kw: dataclasses.replace(
        maintain(self, **kw), recommend_rotate=not kw.get("rotate_epoch")))
    ask = lambda tool, **more: mcp_living.HANDLERS[tool](daemon, daemon.bundle, mcp_living._args(more, tool), "one")
    with running(shop) as daemon:
        old = indexed(daemon)
        put(shop, {"policy.md": "# Refund policy\n\nRefunds now take ten days.\n"})
        now = until(lambda: daemon.bundle.generation != old.generation and daemon.bundle, "the edit is served")
        edit, rotation = ask("atlas_changes", since=old.cursor)["transitions"]
        assert edit["to_cursor"] != rotation["to_cursor"] == now.cursor
        opened = {ask("atlas_open", ptr_id=i)["source_id"] for item in edit["current_ptr_ids"] for i in item["ptr_ids"]}
        assert opened == {"policy.md"}


FILLER = "".join(f"\nClause {i} covers the ordinary handling of parcel number {i} at the desk." for i in range(24))


def docx(*paragraphs):
    space = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    body, held = "".join(f"<w:p><w:r><w:t>{p}</w:t></w:r></w:p>" for p in paragraphs), io.BytesIO()
    with zipfile.ZipFile(held, "w") as z:
        z.writestr("word/document.xml", f'<w:document xmlns:w="{space}"><w:body>{body}</w:body></w:document>')
    return held.getvalue()


def opens_at(daemon, bundle, end):
    """The text an agent gets for one end of an edge."""
    shown = mcp_living._end(bundle, end)
    return mcp_living.HANDLERS["atlas_open"](daemon, bundle, mcp_living._args({"ptr_id": shown["ptr_id"]}, "atlas_open"), "one")["text"]


def test_what_a_pdf_or_word_file_says_is_superseded_is_found_at_once_and_again_in_quiet_time(shop, monkeypatch):
    quiet, go, update = Daemon._quiet, threading.Event(), TensionStore.update_incremental
    monkeypatch.setattr(Daemon, "_quiet", lambda self: go.is_set() and quiet(self))
    monkeypatch.setattr(TensionStore, "update_incremental", lambda self, *a, **k: update(self, *a, **{**k, "max_inline_s": None}))
    put(shop, {"notes.md": "# Notes\n", "old.pdf": pdf("Parcel rules of 2019"),
               "rules.docx": docx("Desk rules.", "This policy supersedes old.pdf."),
               "new.pdf": pdf("Parcel rules of 2026", "Parcel rules, continued." + FILLER + "\nThis document supersedes policy.md.")})
    claims = lambda b: {(e["src"]["source_id"], e["dst"]["source_id"], e["channel"]): e for e in b.tensions.edges.values()
                        if e["kind"] == "explicit_supersession"}
    expected = {("new.pdf", "policy.md", "VERIFIED"), ("rules.docx", "old.pdf", "VERIFIED")}
    with running(shop) as daemon:
        first = indexed(daemon)
        found = claims(first)
        assert found.keys() == expected and first.tensions.needs_reconcile  # found while indexing
        end = found["new.pdf", "policy.md", "VERIFIED"]["src"]
        assert end["derived"]["locator"] == "pdf:page=1" and b"supersedes policy.md" in extract.verify_derived_span(
            (shop / "new.pdf").read_bytes(), file_sha256=end["sha256"], extractor_spec_sha256=extract.spec_sha256(
                extract.pdf_extractor_spec()), **end["derived"])
        units = [p for u in first.pin._generation.source_to_units["new.pdf"] if (p := first.pin.pointers[int(u)]).locator == "pdf:page=1"]
        assert len(units) > 1 and "supersedes policy.md" in opens_at(daemon, first, end)  # not the first unit of its page
        assert "supersedes old.pdf" in opens_at(daemon, first, found["rules.docx", "old.pdf", "VERIFIED"]["src"])
        go.set()
        now = until(lambda: not daemon.bundle.tensions.needs_reconcile and daemon.bundle, "all files were read again")
        assert now.generation == first.generation and claims(now) == found
        put(shop, {"new.pdf": pdf("Parcel rules of 2026")})
        later = until(lambda: daemon.bundle.generation != now.generation and daemon.bundle, "the edit is served")
        assert claims(later).keys() == {("rules.docx", "old.pdf", "VERIFIED")}


def test_passages_of_documents_are_scored_and_the_statement_can_be_opened(shop, worker):
    put(shop, {"handbook.md": "# Desk\n",
               "refund.pdf": pdf("Refund handbook. Customers never receive a full refund within thirty days of purchase."),
               "refund.docx": docx("Refund contract. Customers receive a full refund within sixty days of purchase.")})
    with running(shop) as daemon:
        now = until(lambda: daemon.bundle and scores(daemon.bundle) and daemon.job is None and daemon.bundle, "they are scored")
        ends = {e[side]["source_id"]: e[side] for e in scores(now) for side in ("src", "dst")}
        assert {"refund.pdf", "refund.docx"} <= ends.keys()
        for sid in ("refund.pdf", "refund.docx"):
            assert ends[sid]["span"] is None and ends[sid]["derived"]["derived_span_sha256"] == hashlib.sha256(
                opens_at(daemon, now, ends[sid]).encode()).hexdigest()


def test_a_statement_is_placed_by_the_bytes_of_its_passage():
    text = "Caf\u00e9 rules.\n\nNo refunds \u2013 ever."
    start = text.index("No")
    raw, part = text[start:].encode(), {"locator": "pdf:page=0", "utf8_start": 100, "utf8_end": 200, "derived_span_sha256": ""}
    placed = daemon_module._statement({"source_id": "a", "span": [10, 60], "quote": "", "digest": ""}, text, (start, len(text)))
    assert placed["span"] == [10 + len(text[:start].encode()), 10 + len(text.encode())]
    assert (placed["digest"], placed["quote"]) == (hashlib.sha256(raw).hexdigest(), text[start:])
    derived = daemon_module._statement({"source_id": "a", "span": None, "derived": part}, text, (start, len(text)))["derived"]
    assert (derived["utf8_start"], derived["utf8_end"]) == (100 + len(text[:start].encode()), 100 + len(text.encode()))
    assert derived["derived_span_sha256"] == hashlib.sha256(raw).hexdigest()


# --- memory admission ------------------------------------------------------------------------

@pytest.mark.parametrize("total, free, cap, refusal", [
    (8, 1.6, "", None), (8, 1.05, "", "1.00 GiB reserve"), (4, 0.9, "", None), (4, 0.8, "", "0.75 GiB reserve"),
    (16, 2.2, "", None), (16, 2.05, "", "2.00 GiB reserve"), (96, 40, "", None), (128, 60, "", None), (128, 2, "", "2.00 GiB reserve"),
    (128, 60, "64", "64.00 GiB before"), (128, 60, "100", None), (8, 1.05, "100", "1.00 GiB reserve"),
    (64, 32, "lots", "finite positive"), (64, 32, "nan", "finite positive"), (64, 32, "0", "finite positive"),
])
def test_memory_is_admitted_by_the_size_of_the_host_and_an_optional_cap(monkeypatch, total, free, cap, refusal):
    monkeypatch.setattr(ram_guard, "_host_ram_bytes", lambda: (int(total * 2**30), int(free * 2**30)))
    monkeypatch.setenv(ram_guard.MAX_HOST_RAM_ENV, cap)
    with pytest.raises((RuntimeError, ValueError), match=refusal) if refusal else contextlib.nullcontext():
        ram_guard.admit_host_ram_allocation(100 * 2**20, "a test")


# --- encoder ---------------------------------------------------------------------------------

def built_with(root, encoder_id):
    class Encoder(HashingEncoder):
        model_id = encoder_id or HashingEncoder.model_id

    encoder = Encoder(dim=64) if encoder_id else HashingEncoder(dim=64)
    Atlas(AtlasSnapshot.build_from_sources([(s, d.encode()) for s, d in SHOP.items()], encoder), encoder).save(root / ".atlas")
    return (root / ".atlas/manifest.json").read_bytes()


def test_an_index_keeps_its_encoder_or_is_served_by_words_only(shop, tmp_path, monkeypatch):
    model = tmp_path / "local/model.onnx"
    put(model.parent, {"model.onnx": b"\x08\x08 model", "tokenizer.json": b'{"model": {}}'})
    monkeypatch.setenv(embed.BGE_ONNX_ENV, str(model))  # a local model never changes an existing index
    built_with(shop, None)
    with running(shop) as daemon:
        bundle = indexed(daemon)
        assert (bundle.encoder_mode, daemon.encoder.dim, daemon.state) == ("hash", 64, "watching")

    other = tmp_path / "other"
    put(other, SHOP)
    manifest = built_with(other, "onnx:bge-small-en-v1.5:d=64:pool=cls:0123456789ab")
    with running(other) as daemon:
        bundle = indexed(daemon)
        ready = daemon.readiness_status()
        assert (bundle.encoder_mode, daemon.state, ready["ready"], ready["encoder_mode"]) == ("lexical", "read_only", True, "lexical")
        assert "different ONNX model" in bundle.encoder_reason == ready["encoder_reason"]
        put(other, {"policy.md": "Changed.\n"})
        hits = mcp_living.HANDLERS["atlas_map"](daemon, bundle, mcp_living._args({"query": "refund"}, "atlas_map"), "s")["hits"]
        assert hits and set(bundle.scopes) == set(SHOP)
    assert (other / ".atlas/manifest.json").read_bytes() == manifest


def test_readiness_is_known_at_once_and_a_missing_named_model_is_never_replaced(shop, tmp_path):
    with running(shop, "--onnx-model", str(tmp_path / "missing.onnx")) as daemon:
        until(lambda: daemon.state == "failed", "the model was not found")
        shown = daemon.readiness_status()
        assert daemon.bundle is None and not shown["ready"] and "missing.onnx" in shown["progress"]
        assert shown.keys() == {"ready", "status", "indexing", "progress", "encoder_mode", "encoder_reason"}
        assert not (shop / ".atlas/manifest.json").exists()
    with running(shop, "--encoder", "hash") as daemon:
        bundle = indexed(daemon)
        assert (bundle.encoder_mode, bundle.encoder_reason) == ("hash", "chosen explicitly")
        assert daemon.readiness_status()["ready"] and daemon.status()["encoder"]["mode"] == "hash"


if __name__ == "__main__":
    measure_scoring_rounds(Path(sys.argv[1]), sys.argv[2])
