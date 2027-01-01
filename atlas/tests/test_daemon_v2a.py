"""Quiet-time enrichment, previews and encoder choice of a running daemon. Scores come from a stand-in worker process."""
import contextlib
import copy
import dataclasses
import errno
import gc
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
import zipfile
from concurrent.futures import Future
from types import SimpleNamespace

import fitz
import numpy as np
import pytest

from atlas import _open_guard, chunk, daemon as daemon_module, embed, engine, extract, mcp_living, nli_worker, ram_guard, snapshot, traces, worker_sup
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
REAL_ENCODER = (found := embed.local_bge_onnx()) and os.path.abspath(found)  # not where the tests look: see `shop`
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
    setenv(daemon_module.NLI_ENV, "1")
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
        refused, remaining = [], []

        def uncontained(self, module, request):
            refused.append(request)
            remaining.append(list(daemon.pairs[1]))
            future = Future()
            future.set_result(WorkerResult(False, "containment_error", error="no job object"))
            return future

        start_scoring = Daemon._start_scoring

        def only_one_launch(self):
            return False if refused else start_scoring(self)

        monkeypatch.setattr(Daemon, "_start_scoring", only_one_launch)
        monkeypatch.setattr(daemon_module.WorkerSupervisor, "try_start", uncontained)
        before, merged = daemon.bundle.generation, len(collected)
        put(shop, {f"part{i}.md": f"Customers receive a full refund within forty days of purchase, says part {i}.\n"
                   for i in range(4)})
        until(lambda: len(collected) > merged, "the containment failure was merged")
        assert daemon.job is None and len(remaining[0]) > 1 and daemon.pairs[1] == remaining[0]
        assert daemon.bundle.generation != before and daemon.state == "watching"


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


def test_pairs_stay_in_the_queue_until_a_job_has_them(shop, worker, monkeypatch):
    offered, start = [], daemon_module.WorkerSupervisor.try_start

    def full(self, module, request):
        if module == daemon_module.NLI_MODULE and len(offered) < 2:
            offered.append((list(daemon.pairs[1]), request))
            future = Future()
            future.set_result(WorkerResult(False, "busy", error="another worker is running"))
            daemon.wake.set()
            return future
        return start(self, module, request)

    monkeypatch.setattr(daemon_module.WorkerSupervisor, "try_start", full)
    with running(shop) as daemon:
        until(lambda: daemon.bundle and scores(daemon.bundle), "they are scored after all")
        assert offered[0] == offered[1] and offered[0][0]  # the very same pairs were offered again


@pytest.mark.parametrize("how", ["no thread", "raises", "no process"])
def test_pairs_whose_job_could_not_be_started_are_scored_later(shop, worker, monkeypatch, how):
    offered, wanted, start, find = [], [], daemon_module.WorkerSupervisor.try_start, daemon_module._similar_pairs
    broken = lambda: len(offered) <= daemon_module.SCORE_TRIES - 1

    def starting(self, module, request):
        offered.append((list(daemon.pairs[1]), request))
        if broken() and how == "raises":
            raise MemoryError("no such luck")
        if broken() and how == "no thread":
            (future := Future()).set_result(WorkerResult(False, "start_failed", error="can't start new thread"))
            return future
        return start(self, module, request)

    class Tree(worker_sup._Tree):
        def __init__(self, *args):
            if broken() and how == "no process":
                raise OSError("the paging file is too small")
            super().__init__(*args)

    monkeypatch.setattr(worker_sup, "_Tree", Tree)
    monkeypatch.setattr(daemon_module.WorkerSupervisor, "try_start", starting)
    monkeypatch.setattr(daemon_module, "_similar_pairs", lambda *args: wanted.append(find(*args)) or list(wanted[-1]))
    with running(shop) as daemon:
        until(lambda: daemon.bundle and scores(daemon.bundle), "they are scored after all")
        assert len(wanted) == 1 and offered[0][0] == wanted[0][0] and all(o == offered[0] for o in offered[:daemon_module.SCORE_TRIES])


def test_async_process_creation_failures_do_not_use_the_payload_retry_cap(shop, worker, monkeypatch):
    broken = threading.Event()
    broken.set()

    class Tree(worker_sup._Tree):
        def __init__(self, module, run=None):
            if module == daemon_module.NLI_MODULE and broken.is_set():
                until(lambda: daemon.job, "the job has its pairs")  # so that it fails later, not while it is being started
                raise BlockingIOError("resource temporarily unavailable")
            super().__init__(module, run)

    monkeypatch.setattr(worker_sup, "_Tree", Tree)
    asked, collected = watch_asked(monkeypatch), watch_collected(monkeypatch)
    with running(shop) as daemon:
        until(lambda: len(collected) > daemon_module.SCORE_TRIES or collected and daemon.job is None and not daemon.pairs[1],
              "failed starts either stop or continue beyond the payload retry cap")
        failed = [job.result(0) for job in list(collected)]
        assert len(failed) > daemon_module.SCORE_TRIES
        assert all(r.status == "start_failed" and "resource temporarily unavailable" in r.error for r in failed)
        broken.clear()
        until(lambda: daemon.bundle and scores(daemon.bundle), "the same batch is scored after process creation recovers")
        assert all(request["pairs"] == asked[0]["pairs"] for request in asked)


def test_payload_crash_with_oserror_text_consumes_retry_cap(shop, worker, monkeypatch):
    put(worker.folder, {"stand_in_nli.py": "raise OSError('bad input')\n"})
    asked, collected = watch_asked(monkeypatch), watch_collected(monkeypatch)
    with running(shop) as daemon:
        until(lambda: len(collected) >= daemon_module.SCORE_TRIES and daemon.job is None, "it has crashed as often as it may")
        time.sleep(0.6)  # some more checks of the folder
        assert len(asked) == len(collected) == daemon_module.SCORE_TRIES and daemon.pairs == (daemon.bundle.generation, [])
        assert all((r := job.result(0)).status == "failed" and "OSError: bad input" in r.error for job in collected)
        assert not scores(daemon.bundle) and daemon.state == "watching"


def test_already_done_failed_future_consumes_retry_cap(shop, worker, monkeypatch):
    asked, collected = [], watch_collected(monkeypatch)

    def crashed(self, module, request):
        asked.append(request)
        (future := Future()).set_result(WorkerResult(False, "failed", error="exit code 1: fast crash"))
        return future

    monkeypatch.setattr(daemon_module.WorkerSupervisor, "try_start", crashed)
    with running(shop) as daemon:
        until(lambda: len(asked) > daemon_module.SCORE_TRIES or len(collected) == daemon_module.SCORE_TRIES, "it is given up")
        time.sleep(0.6)  # some more checks of the folder
        assert len(asked) == len(collected) == daemon_module.SCORE_TRIES and daemon.pairs == (daemon.bundle.generation, [])
        assert daemon.score_fails == 0 and not scores(daemon.bundle) and daemon.state == "watching"


def test_alternating_launch_failures_do_not_reset_payload_retry_cap(shop, worker, monkeypatch):
    asked, collected, order = [], watch_collected(monkeypatch), ("failed", "start_failed", "failed", "containment_error")
    most = 2 * daemon_module.SCORE_TRIES - 1  # every second one is a crash of the payload, the first and the last too

    def ending(self, module, request):
        future, result = Future(), WorkerResult(False, order[len(asked) % len(order)], error="it ended")
        asked.append(request)

        def end():
            until(lambda: daemon.job and daemon.job[0] is future, "the job has its pairs")  # so that `_merge_scores` sees it
            future.set_result(result)

        threading.Thread(target=end, daemon=True).start()
        return future

    monkeypatch.setattr(daemon_module.WorkerSupervisor, "try_start", ending)
    with running(shop) as daemon:
        until(lambda: len(asked) > most or len(collected) == most, "the batch is given up")
        time.sleep(0.6)  # some more checks of the folder
        assert len(asked) == len(collected) == most and all(r["pairs"] == asked[0]["pairs"] for r in asked)
        assert [job.result(0).status for job in collected].count("failed") == daemon_module.SCORE_TRIES
        assert daemon.pairs == (daemon.bundle.generation, []) and daemon.score_fails == 0
        assert not scores(daemon.bundle) and daemon.state == "watching"


def test_pairs_on_which_the_process_always_fails_are_given_up(shop, worker, monkeypatch):
    monkeypatch.setattr(daemon_module, "NLI_MODULE", "no_such_module")
    asked, collected = watch_asked(monkeypatch), watch_collected(monkeypatch)
    with running(shop) as daemon:
        until(lambda: len(collected) == daemon_module.SCORE_TRIES and daemon.pairs == (daemon.bundle.generation, []), "they are given up")
        time.sleep(0.6)  # some more checks of the folder
        assert len(asked) == daemon_module.SCORE_TRIES and not scores(daemon.bundle) and daemon.state == "watching"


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
    env = {**os.environ, "PYTHONPATH": str(REPO), daemon_module.NLI_ENV: "1", **({nli_worker.MODEL_DIR_ENV: REAL_MODEL} if real else {})}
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


# --- whose turn it is to be scored -----------------------------------------------------------

def by_hand(monkeypatch, *, once=False):
    """Scoring starts only while `go` is set, with `once` a single time for each generation. `begun` has the generation of
    every job and its pairs."""
    go, begun, start = threading.Event(), [], Daemon._start_scoring

    def starting(self):
        if not go.is_set() or once and begun and begun[-1][0] == self.bundle.generation:
            return False
        if out := start(self):
            begun.append((self.bundle.generation, [pair for pair, _ in self.job[2].values()]))
        return out

    monkeypatch.setattr(Daemon, "_start_scoring", starting)
    return go, begun


def units_of(daemon, *sids):
    return {int(u) for sid in sids for u in daemon.bundle.pin._generation.source_to_units[sid]}


def all_kept(daemon, begun):
    return {pair for _, pairs in begun for pair in pairs} <= daemon.scored  # which is the last thing that happens to them


def edited(daemon, root, files, unseen=contextlib.nullcontext()):
    before = daemon.bundle.generation
    with unseen:
        put(root, files)
    return until(lambda: daemon.bundle.generation != before and daemon.bundle, "the edit is served")


CLAIM = "Customers receive a full refund within {} days of purchase, says part {}.\n"


def test_an_amendment_is_scored_at_once_among_many_that_already_were(shop, worker, monkeypatch):
    go, begun = by_hand(monkeypatch)
    put(shop, {f"part{i:03}.md": CLAIM.format("thirty", i) for i in range(daemon_module.MAX_SEEDS)})
    with running(shop, "--encoder", "hash") as daemon:
        old = sorted(map(int, indexed(daemon).pin.active_ids))
        assert len(old) > daemon_module.MAX_SEEDS
        scored = {(a, b) for n, a in enumerate(old) for b in old[n + 1:]}
        daemon.scored = set(scored)
        go.set()
        for days in ("forty", "ninety"):  # the second goes with passages that have had a pair of their own by then
            jobs, now = len(begun), edited(daemon, shop, {"amendment.md": CLAIM.format(days, "of the amendment")})
            until(lambda: len(begun) > jobs and daemon.pairs == (now.generation, []) and all_kept(daemon, begun[jobs:]), "all are scored")
            [unit] = units_of(daemon, "amendment.md")
            assert begun[jobs][0] == now.generation and unit in begun[jobs][1][0]
            assert any("amendment.md" in (e["src"]["source_id"], e["dst"]["source_id"]) for e in scores(daemon.bundle))
        given = [pair for _, pairs in begun for pair in pairs]
        assert len(given) == len(set(given)) and not scored & set(given)


def test_edits_without_end_do_not_keep_an_older_pair_waiting(shop, worker, monkeypatch):
    monkeypatch.setattr(daemon_module, "BATCH_PAIRS", 2)
    go, begun = by_hand(monkeypatch, once=True)
    writing, look = threading.Lock(), Daemon._look

    def looking(self):  # never at some of the files that belong together
        with writing:
            return look(self)

    monkeypatch.setattr(Daemon, "_look", looking)
    for sid in SHOP:
        (shop / sid).unlink()
    put(shop, {"a.md": "Berths are let by the harbour master for one season at a time.\n",
               "b.md": "Berths are let by the harbour office for one season at most.\n",
               **{f"part{i}.md": CLAIM.format(days, i) for i, days in enumerate(("thirty", "forty", "fifty", "sixty"))}})
    with running(shop, "--encoder", "hash") as daemon:
        waiting = len(indexed(daemon).pin.active_ids)
        weak = tuple(sorted(units_of(daemon, "a.md", "b.md")))
        assert waiting == 6
        for n in range(waiting):  # one job, then the next files are there
            now = edited(daemon, shop, {f"new{n}-{i}.md": f"Visitors park their cars behind the northern gate on day {n}{i}.\n"
                                        for i in range(3)}, writing)
            go.set()
            until(lambda: daemon.wake.set() or len(begun) == n + 1 and all_kept(daemon, begun[-1:]), "one job is done")
            go.clear()
            generation, (first, second) = begun[-1]
            fresh = units_of(daemon, *(f"new{n}-{i}.md" for i in range(3)))
            assert generation == now.generation and set(first) <= fresh and not set(second) & fresh
            assert second == weak or n == waiting - 1 or weak in daemon.pairs[1]  # it is left behind for as long as others go first
            assert daemon.latest == {f"new{n}-{i}.md" for i in range(3)}
        served = [pair for _, pairs in begun for pair in pairs]
        assert weak in served and len(set(served)) == len(served) == 2 * waiting
        assert {"a.md", "b.md"} in [{e["src"]["source_id"], e["dst"]["source_id"]} for e in scores(daemon.bundle)]


def seen_as(vectors):
    """What `_similar_pairs` reads of an index with one passage in each file, and the seeds that it looks at."""

    rows, seeds = np.asarray(vectors) / np.linalg.norm(vectors, axis=1, keepdims=True), []
    return SimpleNamespace(
        _src_names=[f"{n}.md" for n in range(len(rows))], _pos_src_idx=np.arange(len(rows)), _pos_safe_mask=np.ones(len(rows), bool),
        active_ids=np.arange(len(rows)), p_sha=np.array([b"%064d" % n for n in range(len(rows))]), z_matrix=rows,
        _generation=SimpleNamespace(_X=rows), score_dense=lambda q, pos_ids: seeds.append(1) or rows[pos_ids] @ q), seeds


def test_an_older_pair_keeps_its_place_when_new_files_would_fill_both_limits():

    older, new, axis, pick = 40, 300, np.eye(64), np.random.default_rng(7)
    first = [axis[n // 2] if n % 2 == 0 else 0.6 * axis[n // 2] + 0.8 * axis[20 + n // 2] for n in range(older)]  # weak pairs: 0.6
    copies = [row + 0.1 * axis[62] for row in first]  # new, and nearer to each of the older ones than its own partner
    crowd = [axis[60] + 0.05 * pick.standard_normal(64) for _ in range(new - older)]
    pin, seeds = seen_as([*first, *copies, *crowd])
    names, scored, below, served = pin._src_names, set(), None, []
    most, touches = daemon_module.MAX_SCORED, lambda pair: max(pair) >= older
    for turn in range(older // 2):
        seeds.clear()
        queue, (pair, below) = daemon_module._similar_pairs(pin, names[older:], scored, below)
        assert len(seeds) == daemon_module.MAX_SEEDS and len(queue) == len(set(queue)) == most and not scored & set(queue)
        assert touches(queue[0]) and queue[1] == pair and not touches(pair) and all(map(touches, queue[2:]))
        served.append(pair)
        scored |= {*queue[:2]} if turn else {*queue}  # those that were scored take no place from the others
    assert served == [(n, n + 1) for n in range(older - 2, -1, -2)] and below == 1
    seeds.clear()
    _, (pair, below) = daemon_module._similar_pairs(pin, names[older:], scored, below)
    assert pair is None and below == 1 and len(seeds) == daemon_module.MAX_SEEDS  # once around, and nothing is left

    for latest, looked in ((names[:10], daemon_module.MAX_SEEDS), (names, daemon_module.MAX_SEEDS), ((), daemon_module.MAX_SEEDS)):
        seeds.clear()  # what one kind of passage does not need goes to the other
        queue, (pair, _) = daemon_module._similar_pairs(pin, latest, set(), None)
        assert len(seeds) == looked and len(queue) == most and (pair is None) == (latest is names)


def test_a_new_passage_waits_behind_the_older_ones_that_already_do():

    rows = [row for n in range(6) for row in (np.eye(32)[n], np.eye(32)[n] + 0.5 * np.eye(32)[16 + n])]
    scored, below, served = set(), None, []
    for _ in range(3):
        pin, _ = seen_as(rows)
        _, (pair, below) = daemon_module._similar_pairs(pin, (), scored, below)
        scored.add(pair)
        served.append(pair)
        n = len(rows) // 2  # two more passages that belong together, with the highest ids so far
        rows += [np.eye(32)[n], np.eye(32)[n] + 0.5 * np.eye(32)[16 + n]]
    assert served == [(10, 11), (8, 9), (6, 7)]
    for _ in range(3):
        _, (pair, below) = daemon_module._similar_pairs(seen_as(rows)[0], (), scored, below)
        scored.add(pair)
        served.append(pair)
    assert served[3:] == [(4, 5), (2, 3), (0, 1)]
    assert daemon_module._similar_pairs(seen_as(rows)[0], (), scored, below)[1][0] == (16, 17)  # and from the top again


def test_a_turn_ends_only_with_scores_that_count(shop, worker, monkeypatch):
    go, begun = by_hand(monkeypatch)
    put(shop, {f"part{i}.md": CLAIM.format(days, i) for i, days in enumerate(("thirty", "forty", "fifty"))} | {"zone.md": CLAIM.format("ninety", "of the zone")})
    offered, late, start = [], Future(), daemon_module.WorkerSupervisor.try_start

    def starting(self, module, request):
        offered.append((list(daemon.pairs[1]), daemon.turn, daemon.below, request))
        if len(offered) > 3:
            return start(self, module, request)
        if len(offered) < 3:
            (future := Future()).set_result(WorkerResult(False, "busy" if len(offered) == 1 else "start_failed"))
            daemon.wake.set()
            return future
        return late

    monkeypatch.setattr(daemon_module.WorkerSupervisor, "try_start", starting)
    with running(shop, "--encoder", "hash") as daemon:
        old = indexed(daemon)
        gone = units_of(daemon, "handbook.md")
        go.set()
        until(lambda: daemon.job, "a job has the pairs")
        go.clear()
        assert offered[0] == offered[1] == offered[2]  # turned away twice, and nothing was lost or moved on
        queue, (pair, last), below, request = offered[0]
        assert pair == queue[0] and last in pair and below is None and daemon.below is None and any(gone & set(p) for p in queue)
        (shop / "handbook.md").unlink()
        now = until(lambda: daemon.bundle.generation != old.generation and daemon.bundle, "the removal is served")
        rows = [{"edge_id": p["edge_id"], "nli_contra": 0.9, "nli_entail": 0.05, "nli_neutral": 0.05, "premise_span": [0, len(p["premise"])],
                 "hypothesis_span": [0, len(p["hypothesis"])]} for p in request["pairs"]]
        late.set_result(WorkerResult(True, "ok", {"status": "ok", "custody": request["custody"], "results": rows, "unscored": [],
                                                  "model_spec": request["custody"]["model_spec"]}))
        until(lambda: daemon.job is None, "the late scores were looked at")
        assert not scores(daemon.bundle) and not daemon.scored and daemon.below is None  # its pair still has its turn
        go.set()
        until(lambda: scores(daemon.bundle) and daemon.pairs == (now.generation, []) and all_kept(daemon, begun[1:]), "the others are scored")
        assert offered[3][1][1] == last == daemon.below and offered[3][0] and not any(gone & set(p) for p in offered[3][0])
        assert all("handbook.md" not in r["custody"]["endpoint_shas"] for *_, r in offered[3:])
        assert daemon.scored and all(u in now.pin.active_set for p in daemon.scored for u in p)
        assert copy.deepcopy(daemon.bundle.tensions).validate_endpoints(daemon_module._active(now.pin.source_obs)) == []

        go.clear()  # another history: the same ids are other passages
        was, jobs = set(daemon.scored), len(begun)
        daemon.below, daemon.pairs = 1, (now.generation._replace(lineage="another"), [])
        go.set()
        until(lambda: len(begun) > jobs and daemon.pairs == (now.generation, []) and all_kept(daemon, begun[jobs:]), "they are scored again")
        assert offered[-1][2] is None and {p for _, pairs in begun[jobs:] for p in pairs} == was == daemon.scored


@pytest.mark.parametrize("how", ["crashed", "no answer", "other custody", "other model"])
def test_a_batch_that_failed_or_was_rejected_leaves_the_turn_to_the_older_pair(shop, worker, monkeypatch, how):
    go, begun = by_hand(monkeypatch)
    put(shop, {f"part{i}.md": CLAIM.format(days, i) for i, days in enumerate(("thirty", "forty", "fifty", "sixty"))})
    tries = daemon_module.SCORE_TRIES if how == "crashed" else 1
    offered, after, start, merge = [], [], daemon_module.WorkerSupervisor.try_start, Daemon._merge_scores

    def starting(self, module, request):
        offered.append((daemon.turn, daemon.below))
        if len(offered) > tries:
            return start(self, module, request)
        custody = request["custody"]
        rows = [{"edge_id": p["edge_id"], "nli_contra": 0.9, "nli_entail": 0.05, "nli_neutral": 0.05, "premise_span": [0, len(p["premise"])],
                 "hypothesis_span": [0, len(p["hypothesis"])]} for p in request["pairs"]]
        answer = {"status": "ok", "custody": custody, "results": rows, "unscored": [], "model_spec": custody["model_spec"]}
        answer |= {"no answer": {"status": "error"}, "other custody": {"custody": {**custody, "policy_version": "another"}},
                   "other model": {"model_spec": {**custody["model_spec"], "fingerprint": "another"}}}.get(how, {})
        (future := Future()).set_result(WorkerResult(False, "failed", error="exit code 1") if how == "crashed" else WorkerResult(True, "ok", answer))
        return future

    def merging(self):
        had = self.job
        merge(self)
        if had and self.job is None:
            after.append((self.turn, self.below))

    monkeypatch.setattr(daemon_module.WorkerSupervisor, "try_start", starting)
    monkeypatch.setattr(Daemon, "_merge_scores", merging)
    with running(shop, "--encoder", "hash") as daemon:
        indexed(daemon)
        go.set()
        until(lambda: len(after) == tries and daemon.pairs == (daemon.bundle.generation, []), "the batch is given up")
        go.clear()
        (pair, last), below = offered[0]
        assert pair and last in pair and below is None and all(pair in pairs for _, pairs in begun)
        assert offered == after == [((pair, last), None)] * tries  # neither a retry nor the end of the retries moved it on
        assert not daemon.scored and not scores(daemon.bundle)
        jobs, now = len(begun), edited(daemon, shop, {"new.md": "Visitors park their cars behind the northern gate.\n"})
        go.set()
        until(lambda: len(begun) > jobs and daemon.pairs == (now.generation, []) and all_kept(daemon, begun[jobs:]), "they are scored")
        assert offered[tries] == ((pair, last), None) and pair in begun[jobs][1]  # the same pair has its turn again
        assert daemon.below == last and daemon.turn == (None, last) and pair in daemon.scored  # and only now it is over


def test_every_commit_of_one_publication_counts_as_new(shop, monkeypatch):
    maintain, publish, noted = Atlas.maintain, Daemon._publish, []
    monkeypatch.setattr(Atlas, "maintain", lambda self, **kw: dataclasses.replace(
        maintain(self, **kw), recommend_rotate=not kw.get("rotate_epoch")))
    monkeypatch.setattr(Daemon, "_publish", lambda self, stats: noted.append(len(self.steps)) or publish(self, stats))
    with running(shop, "--encoder", "hash") as daemon:
        indexed(daemon)
        assert not daemon.latest and daemon.bundle.changed == frozenset()
        now = edited(daemon, shop, {"policy.md": "# Refund policy\n\nNo refunds.\n"})
        until(lambda: daemon.latest == {"policy.md"}, "it is new")
        assert 3 in noted and now.journal.transitions  # the edit and the rotation after it, published together
        edited(daemon, shop, {"new.md": "# New\n"})
        until(lambda: daemon.latest == {"new.md"}, "only the last publication is")
        assert daemon.bundle.changed == {"policy.md", "new.md"}  # what a search marks as changed is all of it


def test_cross_restart_retired_pointers_and_derived_locators_match_live_edits(tmp_path, monkeypatch):
    for name in (embed.BGE_ONNX_ENV, nli_worker.MODEL_DIR_ENV):
        monkeypatch.setenv(name, str(tmp_path / "no-model"))
    initial = {
        "policy.md": "# Refund policy\n\nRefunds within thirty days.\n",
        "gone.md": "# Old memo\n\nRetire this file.\n",
        "report.pdf": pdf("Page zero stays identical.", "Page one before edit.", "Page two stays identical."),
    }
    updates = {
        "policy.md": "# Refund policy\n\nRefunds within fourteen days.\n",
        "report.pdf": pdf("Page zero stays identical.", "Page one after offline edit.", "Page two stays identical."),
    }
    live_root, restart_root = tmp_path / "live", tmp_path / "restart"
    put(live_root, initial), put(restart_root, initial)

    def ptrs(bundle):
        return {sid: [make_ptr_id(bundle.cursor, int(u)) for u in bundle.pin._generation.source_to_units[sid]]
                for sid in ("gone.md", "policy.md", "report.pdf")}

    def ask_changes(daemon, since):
        reply = mcp_living.LivingSession(daemon, "one").reply("tools/call", {"name": "atlas_changes", "arguments": {"since": since}})
        return json.loads(reply["content"][0]["text"])

    with running(restart_root, "--encoder", "hash") as restart_daemon:
        b_restart_0 = indexed(restart_daemon)
        assert len(restart_daemon.steps) == 1
        assert restart_daemon.steps[-1].units is None and restart_daemon.steps[-1].derived_parts is None
        restart_cursor_0, restart_ptrs_0 = b_restart_0.cursor, ptrs(b_restart_0)

    put(restart_root, updates)
    (restart_root / "gone.md").unlink()

    writing, look = threading.Lock(), Daemon._look

    def locked_look(self):
        with writing:
            return look(self)

    monkeypatch.setattr(Daemon, "_look", locked_look)

    with running(live_root, "--encoder", "hash") as live_daemon:
        b_live_0 = indexed(live_daemon)
        assert len(live_daemon.steps) == 1
        assert live_daemon.steps[-1].units is None and live_daemon.steps[-1].derived_parts is None
        live_cursor_0, live_ptrs_0 = b_live_0.cursor, ptrs(b_live_0)
        with writing:
            (live_root / "gone.md").unlink()
            put(live_root, updates)
        until(lambda: live_daemon.bundle.generation != b_live_0.generation and live_daemon.state == "watching", "the edit is served")
        assert len(live_daemon.steps) == 1
        assert live_daemon.steps[-1].units is None and live_daemon.steps[-1].derived_parts is None
        live_changes = ask_changes(live_daemon, live_cursor_0)

    with running(restart_root, "--encoder", "hash") as restart_daemon:
        b_restart_1 = indexed(restart_daemon)
        assert b_restart_1.cursor != restart_cursor_0 and len(restart_daemon.steps) == 1
        assert restart_daemon.steps[-1].units is None and restart_daemon.steps[-1].derived_parts is None
        restart_changes = ask_changes(restart_daemon, restart_cursor_0)

    assert live_changes["history_status"] == restart_changes["history_status"] == "ok"
    assert len(live_changes["transitions"]) == len(restart_changes["transitions"]) >= 1
    live_step, *live_more = live_changes["transitions"]
    restart_step, *restart_more = restart_changes["transitions"]
    assert all(not s["modified"] and s["retired_ptr_ids"] == [] for s in (*live_more, *restart_more))
    assert {i["source_id"]: i["ptr_ids"] for i in live_step["retired_ptr_ids"]} == live_ptrs_0
    assert {i["source_id"]: i["ptr_ids"] for i in restart_step["retired_ptr_ids"]} == restart_ptrs_0
    live_locs = {i["source_id"]: i["locators"] for i in live_step["changed_locators"]}
    restart_locs = {i["source_id"]: i["locators"] for i in restart_step["changed_locators"]}
    assert restart_locs == live_locs and restart_locs["report.pdf"] == ["pdf:page=1"]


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

def test_process_tree_rss_includes_a_live_child_and_admission_fails_closed(tmp_path, monkeypatch):
    if os.name == "nt":
        assert ram_guard.process_rss_bytes(os.getpid() + 2**32) is None
    child = subprocess.Popen([
        sys.executable, "-B", "-c",
        "import time; ballast = bytearray(32 << 20); print('ready', flush=True); time.sleep(60)",
    ], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        assert child.stdout.readline().strip() == "ready"
        measured = until(lambda: (found := ram_guard.process_tree_rss_bytes(extra_pids=(child.pid, child.pid)))
                         and found["process_count"] >= 2 and found["children_rss_bytes"] >= 16 << 20 and found,
                         "the child is counted")
        assert measured["self_rss_bytes"] > 0 and measured["process_count"] >= 2
        assert measured["tree_rss_bytes"] == measured["self_rss_bytes"] + measured["children_rss_bytes"]
        assert ram_guard.process_rss_bytes(child.pid) > 0
        assert ram_guard.admit_process_tree_rss(
            0, "a test", max_tree_bytes=measured["tree_rss_bytes"] + (128 << 20), extra_pids=(child.pid,)) is not None
        with pytest.raises(RuntimeError, match="projected process-tree RSS"):
            ram_guard.admit_process_tree_rss(1, "a test", max_tree_bytes=1, extra_pids=(child.pid,))
        monkeypatch.setenv(ram_guard.MAX_TREE_RSS_ENV, "0.000001")
        with pytest.raises(RuntimeError, match="projected process-tree RSS"):
            ram_guard.admit_process_tree_rss(0, "a test", extra_pids=(child.pid,))
        monkeypatch.setattr(ram_guard, "process_tree_rss_bytes", lambda *args, **kwargs: None)
        with pytest.raises(RuntimeError, match="unreadable.*fail-closed"):
            ram_guard.admit_process_tree_rss(0, "a test", max_tree_bytes=1)
    finally:
        child.kill()
        child.wait(timeout=10)


def test_partial_process_tree_rss_is_fail_closed_and_pids_are_validated(monkeypatch):
    root, child, extra, unrelated = 101, 202, 303, 404
    rows = [(root, 0, 100), (unrelated, 1, None)]
    monkeypatch.setattr(ram_guard, "_process_rows", lambda: (rows, True))
    monkeypatch.setattr(ram_guard, "process_rss_bytes", lambda pid=None: {root: 100, child: None, extra: None}.get(pid))
    assert ram_guard.process_tree_rss_bytes(root, strict=True)["tree_rss_bytes"] == 100  # unrelated VmRSS is not required
    rows.append((child, root, 0))
    assert ram_guard.process_tree_rss_bytes(root)["tree_rss_bytes"] == 100  # non-strict telemetry remains available
    assert ram_guard.process_tree_rss_bytes(root, strict=True) is None  # the discovered descendant is unreadable
    assert ram_guard.process_tree_rss_bytes(root, extra_pids=(extra,), strict=True) is None
    monkeypatch.setattr(ram_guard, "_process_rows", lambda: (rows, False))
    assert ram_guard.process_tree_rss_bytes(root, strict=True) is None
    with pytest.raises(RuntimeError, match="unreadable.*fail-closed"):
        ram_guard.admit_process_tree_rss(0, "a test", max_tree_bytes=101, extra_pids=(extra,))
    invalid = [0, -1, True, 1.5, "1"] + ([2**32] if os.name == "nt" else [])
    for pid in invalid:
        with pytest.raises(ValueError, match="process id"):
            ram_guard.process_tree_rss_bytes(root, extra_pids=(pid,))
        with pytest.raises(ValueError, match="process id"):
            ram_guard.process_tree_rss_bytes(pid)
    monkeypatch.delenv(ram_guard.MAX_TREE_RSS_ENV, raising=False)
    monkeypatch.setattr(ram_guard, "process_tree_rss_bytes", lambda *args, **kwargs: (_ for _ in ()).throw(
        AssertionError("no ceiling must not sample telemetry")))
    assert ram_guard.admit_process_tree_rss(0, "a test") is None


def test_tree_rss_admission_refuses_an_unreadable_proc_status(monkeypatch):
    root, child = 101, 202
    status = {root: "PPid:\t1\nVmRSS:\t100 kB\n", child: OSError(errno.EACCES, "denied")}

    def opened(path, **_):
        found = status[int(path.split("/")[2])]
        if isinstance(found, OSError):
            raise found
        return io.StringIO(found)

    monkeypatch.setattr(ram_guard, "_IS_DARWIN", False)
    monkeypatch.setattr(ram_guard, "open", opened, raising=False)
    monkeypatch.setattr(ram_guard, "os", SimpleNamespace(
        name="posix", environ={}, getpid=lambda: root, scandir=lambda _: contextlib.nullcontext(
            [SimpleNamespace(name=str(pid), path=f"/proc/{pid}") for pid in status])))
    admit = lambda: ram_guard.admit_process_tree_rss(0, "a test", max_tree_bytes=150 * 1024)
    with pytest.raises(RuntimeError, match="unreadable.*fail-closed"):
        admit()
    status[child] = OSError(errno.ENOENT, "exited")  # without the child, the same ceiling admits the work
    assert admit()["tree_rss_bytes"] == 100 * 1024


def test_own_rss_is_read_portably_and_may_be_unreadable(monkeypatch):
    assert daemon_module._own_rss() > 0  # on this system
    shown, asked = SimpleNamespace(returncode=0, stdout="  2048\n"), []
    monkeypatch.setattr(ram_guard, "_IS_DARWIN", True)
    monkeypatch.setattr(ram_guard, "os", SimpleNamespace(name="posix", getpid=lambda: 101))
    monkeypatch.setattr(ram_guard, "subprocess", SimpleNamespace(
        SubprocessError=subprocess.SubprocessError, run=lambda command, **_: asked.append(command) or shown))
    rss = daemon_module._own_rss()
    assert type(rss) is int and rss == 2048 * 1024 and asked == [["ps", "-o", "rss=", "-p", "101"]]
    shown.returncode = 1
    assert daemon_module._own_rss() is None


def test_timing_rss_nulls_and_process_lifetime_peak(tmp_path, monkeypatch):
    path = tmp_path / "timing.jsonl"
    samples = iter([{"self_rss_bytes": 80, "children_rss_bytes": 20, "tree_rss_bytes": 100, "process_count": 2},
                    None,
                    {"self_rss_bytes": 70, "children_rss_bytes": 20, "tree_rss_bytes": 90, "process_count": 2}])
    monkeypatch.setattr(ram_guard, "_PEAK_TREE_RSS_BYTES", None)
    monkeypatch.setattr(ram_guard, "process_tree_rss_bytes", lambda: next(samples))
    for stage in ("one", "missing", "later"):
        ram_guard._write_timing(str(path), stage, 0.0, 0.0, {})
    one, missing, later = [json.loads(line) for line in path.read_text().splitlines()]
    assert (one["tree_rss_bytes"], one["peak_tree_rss_bytes"]) == (100, 100)
    assert all(missing[name] is None for name in ("self_rss_bytes", "children_rss_bytes", "tree_rss_bytes"))
    assert missing["peak_tree_rss_bytes"] == 100
    assert (later["tree_rss_bytes"], later["peak_tree_rss_bytes"]) == (90, 100)

def test_active_worker_pid_is_visible_only_until_reaped(tmp_path, monkeypatch):
    put(tmp_path, {"slow_worker.py": """
import json, os, sys, time
json.load(sys.stdin)
print(json.dumps({"ok": True, "pid": os.getpid()}), flush=True)
time.sleep(30)
"""})
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    supervisor = worker_sup.WorkerSupervisor()
    assert supervisor.active_worker_pid() is None
    job = supervisor.try_start("slow_worker", {})
    try:
        pid = until(supervisor.active_worker_pid, "the worker starts")
        assert pid > 0 and ram_guard.process_rss_bytes(pid) > 0
    finally:
        assert supervisor.cancel_and_reap()
    assert job.done() and supervisor.active_worker_pid() is None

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


def test_disabled_timing_writes_no_files(tmp_path, monkeypatch):
    log = tmp_path / "disabled.jsonl"
    opened, real_open = [], os.open
    monkeypatch.delenv(ram_guard.TIMING_ENV, raising=False)
    monkeypatch.setattr(ram_guard.os, "open", lambda *args, **kwargs: opened.append(args) or real_open(*args, **kwargs))
    with ram_guard.timing_stage("disabled"):
        pass
    ram_guard.timing_event("disabled")
    assert not opened and not log.exists()


def test_timing_log_is_opt_in_and_covers_startup_search_and_verified_open(shop, tmp_path, monkeypatch):
    log = shop / "atlas-timing.jsonl"  # instrumentation inside the corpus must never become a source
    monkeypatch.delenv(ram_guard.TIMING_ENV, raising=False)
    with running(shop, "--encoder", "hash") as daemon:
        indexed(daemon)
    assert not log.exists()

    monkeypatch.setenv(ram_guard.TIMING_ENV, str(log))
    with running(shop, "--encoder", "hash") as daemon:
        indexed(daemon)
        session = mcp_living.LivingSession(daemon, "timing")

        def call(tool, **arguments):
            reply = session.reply("tools/call", {"name": tool, "arguments": arguments})
            assert not reply.get("isError")
            return json.loads(reply["content"][0]["text"])

        for arguments in ({}, {"query": " \t\n "}, {"query": "refund", "view": "notes"},
                          {"query": "refund", "view": "conflicts"}):
            call("atlas_map", **arguments)
        assert "first_search" not in log.read_text(encoding="utf-8")
        found = call("atlas_map", query="refund")
        pointer = found["hits"][0]["spans"][0]["ptr_id"]
        assert call("atlas_open", ptr_id=pointer)["verified"]
        call("atlas_map", query="refund")
        call("atlas_open", ptr_id=pointer)
        assert "atlas-timing.jsonl" not in daemon.stats

    rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    stages = {row["stage"] for row in rows}
    assert {"manifest_read", "snapshot_columns", "snapshot_derived_validation", "source_grouping", "folder_walk",
            "source_hash_scan", "bm25_build_or_restore", "path_index", "cartography", "sidecar_load",
            "sidecar_reconcile", "sidecar_save", "publication", "ready", "first_search",
            "first_verified_open"} <= stages
    assert [row["stage"] for row in rows].count("first_search") == 1
    assert [row["stage"] for row in rows].count("first_verified_open") == 1
    for row in rows:
        assert {"stage", "elapsed_ms", "cpu_ms", "since_start_ms", "pid", "self_rss_bytes",
                "children_rss_bytes", "tree_rss_bytes"} <= row.keys()
        assert row["pid"] > 0 and row["tree_rss_bytes"] >= 0 and row["elapsed_ms"] >= 0

def test_timing_log_corpus_directory_does_not_hide_sources(shop, monkeypatch):
    with running(shop, "--encoder", "hash") as daemon:
        indexed(daemon)
        monkeypatch.setenv(ram_guard.TIMING_ENV, str(shop))
        stats, failed = daemon._look()
    assert not failed and set(SHOP) <= stats.keys()


# --- starting again on an index that is there ----------------------------------------------------

LEXICON = ("dl", "df", "post_pos", "off", "sha_group", "sha_size", "_sha_order", "_sha_off", "sha_canonical_pos")


def lexical_index(root, index):
    put(root, {**SHOP, "copy/policy.md": SHOP["policy.md"], "credentials/policy.md": SHOP["policy.md"], "zz.md": SHOP["policy.md"],
               **{f"part{n}.md": f"# Part {n}\n\nRefund rule {n} covers berth {n % 7} and vendor {n % 3}.\n" for n in range(40)}})
    Atlas.from_directory(root, encoder=HashingEncoder(dim=64)).save(index)
    return next((index / "lexical_cache.v1").iterdir())


def opened_lexicon(index):
    """The word index as it is served, and the same one built afresh."""
    reader = Atlas.load(index, HashingEncoder(dim=64), mmap=True)
    pin = reader.head().payload
    return reader._bm25_for(pin), engine._BinaryBM25(pin), pin


def link_folder(link, target):
    if sys.platform == "win32":  # a junction needs no special rights
        subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], check=True, capture_output=True)
    else:
        link.symlink_to(target, target_is_directory=True)


def test_the_lexical_cache_is_the_very_index_that_would_be_built(tmp_path):
    index = tmp_path / "index"
    file = lexical_index(tmp_path / "docs", index)
    assert file.name == hashlib.sha256((index / "manifest.json").read_bytes()).hexdigest() + ".bin"
    served, built, pin = opened_lexicon(index)
    assert served.restored and not built.restored and (built.sha_size > 1).any()
    for name in LEXICON:
        ours, theirs = getattr(served, name), getattr(built, name)
        assert ours.dtype == theirs.dtype and np.array_equal(ours, theirs) and not ours.flags.writeable and not ours.flags.owndata
    assert served.avgdl == built.avgdl and served.lookup == built.lookup
    for query in ("refund within thirty days", "vendor 2 berth", "part7", "nothing of the kind"):
        (ids, scores_), (their_ids, their_scores) = served.top_with_scores(query, 9), built.top_with_scores(query, 9)
        assert ids == their_ids and np.array_equal(scores_, their_scores)
        assert np.array_equal(served.scores_bm25f(query), built.scores_bm25f(query))
    before = pin.loaded_manifest_sha256
    del served, built, pin, ours, theirs
    gc.collect()  # nobody reads the file of the generation that ends now
    put(tmp_path / "docs", {"new.md": "# Late fees\n"})
    Atlas.from_directory(tmp_path / "docs", encoder=HashingEncoder(dim=64)).save(index)
    [left] = (index / "lexical_cache.v1").iterdir()
    assert left.stem != before and opened_lexicon(index)[0].restored


def test_a_lexical_cache_that_is_not_exactly_right_is_never_used(tmp_path, monkeypatch):
    index, folder = tmp_path / "index", tmp_path / "index/lexical_cache.v1"
    file = lexical_index(tmp_path / "docs", index)
    good, manifest = file.read_bytes(), (index / "manifest.json").read_bytes()
    start = 16 + int.from_bytes(good[8:16], "little")

    def forged(change):
        """A file whose digests are right, of columns or claims that are not."""
        header = json.loads(good[16:start])
        columns = {n: np.frombuffer(good, t, c, start + at).copy() for n, (t, c, at) in header["columns"].items()}
        change(header, columns)
        header["sha256"] = {n: hashlib.sha256(c).hexdigest() for n, c in columns.items()}
        text = json.dumps(header).encode()
        text += b" " * (-(16 + len(text)) % 64)
        return good[:8] + len(text).to_bytes(8, "little") + text + b"".join(
            c.tobytes() + bytes(-c.nbytes % 64) for c in columns.values())

    def claims(name, value):
        return lambda header, _columns: header.update({name: value})

    def moved(name, at, by):
        def change(_header, columns):
            columns[name][at] += by
        return change

    def exchanged(_header, columns):
        """Two words of one passage each change places: every count stays what it was."""
        post, off, once = columns["post_pos"], columns["off"], np.flatnonzero(columns["df"] == 1)
        a = off[once[0]]
        b = next(off[t] for t in once if post[off[t]] != post[a])
        post[[a, b]] = post[[b, a]]

    def merged(header, columns):
        """Two different texts become copies of each other, in columns that agree with one another."""
        size, group = columns["sha_size"], columns["sha_group"]
        g = next(g for g in range(size.size - 1) if size[g] == size[g + 1] == 1)
        group[group > g] -= 1
        columns["sha_size"] = np.bincount(group)
        columns["_sha_order"], columns["_sha_off"] = np.argsort(group, kind="stable"), np.concatenate(([0], np.cumsum(columns["sha_size"])))
        columns["sha_canonical_pos"][group == g] = np.flatnonzero(group == g)[0]
        header.update(groups=(n := columns["sha_size"].size), columns=engine._lexical_layout(
            header["n_active"], header["vocab_size"], header["postings"], n)[0])

    def overflowing(_header, columns):
        """Offsets that rise and fall by so much that every difference between neighbours comes out as positive."""
        off = columns["off"]
        off[1], off[2] = 2**62, -2**62 - 5
        columns["df"][:] = off[1:] - off[:-1]
        assert (columns["df"] >= 0).all()

    def another_copy(_header, columns):
        """A group is stood for by one of its own copies, but not by the right one."""
        group = columns["sha_group"]
        members = np.flatnonzero(group == np.argmax(columns["sha_size"]))
        columns["sha_canonical_pos"][members] = next(m for m in members if m != columns["sha_canonical_pos"][m])

    assert forged(lambda header, columns: None) == good
    bad = [b"", good[:40], good[:-64], good + bytes(64), b"X" + good[1:], good[:8] + b"\xff" * 8 + good[16:],
           good[:20] + b"\0" + good[21:], good[:start + 8] + b"\x01" + good[start + 9:],
           *(forged(claims(name, value)) for name, value in (
               ("schema", "another"), ("recipe_version", 0), ("tokenizer_version", 1), ("vocab_size", 3), ("n_active", 3),
               ("postings", -1), *((name, "0" * 64) for name in (
                   "generation_manifest_sha256", "active_ids_digest", "p_sha_digest", "withheld_digest")))),
           *(forged(moved(*wrong)) for wrong in (
               ("dl", 0, 1), ("off", 1, 1), ("post_pos", 0, 1), ("post_pos", 0, -1), ("post_pos", -1, 1000), ("sha_group", 0, 1),
               ("sha_size", 0, 1), ("_sha_order", 0, 1), ("_sha_off", 1, 1), ("sha_canonical_pos", 0, 1))),
           *map(forged, (exchanged, merged, overflowing, another_copy))]
    file.unlink()
    assert not opened_lexicon(index)[0].restored  # there is none
    for n, data in enumerate(bad):
        file.write_bytes(data)
        served, built, _pin = opened_lexicon(index)
        assert not served.restored and all(np.array_equal(getattr(served, c), getattr(built, c)) for c in LEXICON), n
    file.write_bytes(good)
    assert opened_lexicon(index)[0].restored
    gc.collect()

    (index / "manifest.json").write_bytes(manifest + b" ")  # another generation, whatever else it says
    os.replace(file, renamed := folder / f"{hashlib.sha256(manifest + b' ').hexdigest()}.bin")
    assert not opened_lexicon(index)[0].restored
    (index / "manifest.json").write_bytes(manifest)
    os.replace(renamed, file)
    elsewhere = tmp_path / "elsewhere"
    os.rename(folder, elsewhere)
    link_folder(folder, elsewhere)
    kept = {p.name: p.read_bytes() for p in elsewhere.iterdir()}
    reader = Atlas.load(index, HashingEncoder(dim=64), mmap=True)
    pin = reader.head().payload
    assert not reader._bm25_for(pin).restored  # not through a link, and nothing is written through one either
    with pytest.raises(OSError):
        engine.save_lexical_cache(pin, reader._bm25_for(pin))
    reader.save(index)
    assert {p.name: p.read_bytes() for p in elsewhere.iterdir()} == kept
    monkeypatch.setattr(engine, "_write_lexical_cache", lambda *_: (_ for _ in ()).throw(OSError("disk full")))
    assert reader.save(index).exists() and not opened_lexicon(index)[0].restored  # an index is saved without it


def test_the_scandir_walk_admits_what_resolving_every_file_did(tmp_path, monkeypatch):
    root, outside = (tmp_path / "docs").resolve(), tmp_path / "outside"
    put(outside, {"secret.md": "Not of this folder.\n"})
    put(root, {"a.md": "A\n", "b/c.md": "C\n", "b/deep/d.md": "D\n", "b/deep/kept.log": "x\n", "b/x.log/y.md": "Y\n", "skipped/e.md": "E\n",
               ".gitignore": "*.log\nignored/\n", "b/.gitignore": "!kept.log\n", "ignored/f.md": "F\n", "own/index.md": "I\n",
               ".env": "K=1\n", "node_modules/g.js": "G\n", "empty.txt": ""})
    link_folder(root / "b/linked", outside)
    link_folder(root / "inside", root / "b/deep")
    os.link(outside / "secret.md", root / "hard.md")
    with contextlib.suppress(OSError):  # needs a right that not everybody has on Windows
        (root / "soft.md").symlink_to(outside / "secret.md")
        (root / "near.md").symlink_to(root / "a.md")
    policy = lambda: chunk._ScanPolicy(root, ignore_dirs=chunk.DEFAULT_EXCLUDE_DIRS, exclude_globs=("skipped/",),
                                       exclude_paths=(root / "own",))
    failed = []
    with open(outside / "secret.md", "a") as other, open(root / "a.md", "a") as held:
        other.write("More.\n")  # by its other name, which the entry in this folder does not show
        held.write("still open")
        other.flush(), held.flush()
        found = list(chunk._walk_policy_stats(policy(), root, lambda exc, path: failed.append(path)))
        assert all(path == root / sid and seen == ((st := os.stat(path)).st_mtime_ns, st.st_size) for sid, path, seen in found)
    assert not failed and [sid for sid, _, _ in found] == [
        ".gitignore", "a.md", "empty.txt", "hard.md", "b/.gitignore", "b/c.md", "b/deep/d.md", "b/deep/kept.log"]

    listed = chunk._list_folder

    def locked(handle, folder):
        if folder.endswith("deep"):
            raise PermissionError(13, "in use", folder)
        return listed(handle, folder)

    with monkeypatch.context() as patch:
        patch.setattr(chunk, "_list_folder", locked)
        assert "b/c.md" in dict(chunk._walk_policy_files(policy(), root, lambda exc, path: failed.append(path)))
        assert failed == [root / "b/deep"]
    if sys.platform == "win32":  # a file that is a reparse point but no link, such as one kept in a cloud, is resolved itself
        asked, resolves, lstat = [], chunk._resolves_outside, type(root).lstat

        def kept_in_a_cloud(path):
            st = lstat(path)
            return SimpleNamespace(st_mode=st.st_mode, st_file_attributes=st.st_file_attributes | chunk._FILE_ATTRIBUTE_REPARSE_POINT)

        monkeypatch.setattr(type(root), "lstat", kept_in_a_cloud)
        monkeypatch.setattr(chunk, "_resolves_outside", lambda path, *a: asked.append(path.name) or path.name == "a.md" or resolves(path, *a))
        left = dict(chunk._walk_policy_files(policy(), root, lambda exc, path: failed.append(path)))
        assert "a.md" not in left and "b/c.md" in left and {"a.md", "c.md", "hard.md"} <= set(asked)


def replace_folder(folder, by):
    """`folder` is moved away, and a link to `by` takes its place."""
    os.rename(folder, folder.with_name(folder.name + "-moved"))
    link_folder(folder, by)


@pytest.mark.parametrize("when, replaced", [("before", "b"), ("before", "b/deep"), ("parent", "b"), ("listed", "b/deep")])
def test_the_scandir_walk_yields_nothing_of_a_folder_replaced_after_it_was_queued(tmp_path, monkeypatch, when, replaced):
    root, outside = (tmp_path / "docs").resolve(), tmp_path / "outside"
    put(root, {"a.md": "A\n", "b/deep/d.md": "D\n", "z/z.md": "Z\n"})
    put(outside, {"deep/d.md": "Not of this folder.\n", "d.md": "Nor this.\n"})
    opens, lists, failed, done = chunk._open_folder, chunk._list_folder, [], []
    last = root / ("b/deep" if when == "parent" else replaced)  # a plain folder may be reached through a link above it

    def replace(path):
        if Path(path) == last and not done:
            done.append(replace_folder(root / replaced, outside))

    def opening(path, **more):
        if when != "listed":
            replace(path)
        return opens(path, **more)

    def listing(handle, folder):
        names = lists(handle, folder)
        if when == "listed":
            replace(folder)
        return names

    monkeypatch.setattr(chunk, "_open_folder", opening)
    monkeypatch.setattr(chunk, "_list_folder", listing)
    policy = chunk._ScanPolicy(root, ignore_dirs=chunk.DEFAULT_EXCLUDE_DIRS)
    found = [sid for sid, _, _ in chunk._walk_policy_stats(policy, root, lambda exc, path: failed.append(path))]
    assert done and found == ["a.md", "z/z.md"] and failed == [last]


@pytest.mark.parametrize("step", [1, 2, 3])
def test_a_lexical_cache_folder_that_is_redirected_meanwhile_is_left_alone(tmp_path, monkeypatch, step):
    index, folder, decoy = tmp_path / "index", tmp_path / "index/lexical_cache.v1", tmp_path / "decoy"
    file = lexical_index(tmp_path / "docs", index)
    pin = Atlas.load(index, HashingEncoder(dim=64), mmap=True).head().payload
    columns, stale = engine._lexical_columns(pin), folder / ("0" * 64 + ".bin")
    file.unlink()
    put(decoy, {stale.name: "of somebody else"})
    stale.write_bytes(b"old")
    checks, check, sync = [], chunk.plain_child_dir, os.fsync

    def checking(path):  # before the file is made, before it takes its name, before old ones go
        checks.append(path)
        if len(checks) == step:
            raise OSError("leads elsewhere")
        return check(path)

    with monkeypatch.context() as patch:
        patch.setattr(engine, "plain_child_dir", checking)
        with pytest.raises(OSError, match="leads elsewhere"):
            engine._write_lexical_cache(index, pin, pin.loaded_manifest_sha256, columns)
    assert stale.exists() and {p.name for p in folder.iterdir()} == {stale.name, *([file.name] if step == 3 else [])}

    def replaced_while_it_is_written(fd):
        sync(fd)
        with contextlib.suppress(PermissionError):  # Windows does not let anybody
            replace_folder(folder, decoy)

    with monkeypatch.context() as patch:
        patch.setattr(os, "fsync", replaced_while_it_is_written)
        with contextlib.suppress(OSError):
            engine._write_lexical_cache(index, pin, pin.loaded_manifest_sha256, columns)
    assert [p.name for p in decoy.iterdir()] == [stale.name] and (decoy / stale.name).read_bytes() == b"of somebody else"


@pytest.mark.parametrize("step", [1, 2, 3])
def test_a_plain_folder_in_place_of_the_opened_lexical_cache_folder_is_not_taken_for_it(tmp_path, monkeypatch, step):
    index, folder, moved = tmp_path / "index", tmp_path / "index/lexical_cache.v1", tmp_path / "moved"
    file = lexical_index(tmp_path / "docs", index)
    pin = Atlas.load(index, HashingEncoder(dim=64), mmap=True).head().payload
    columns, stale = engine._lexical_columns(pin), folder / ("0" * 64 + ".bin")
    file.unlink()
    stale.write_bytes(b"old")
    checks, check, opens = [], chunk.plain_child_dir, chunk._open_folder

    def checking(path):  # before the file is made, before it takes its name, before old ones go
        checks.append(path)
        if len(checks) == step:
            os.rename(folder, moved)
            put(folder, {stale.name: "of somebody else"})
        return check(path)  # which finds nothing wrong: it is a plain folder in the index

    monkeypatch.setattr(engine, "plain_child_dir", checking)
    monkeypatch.setattr(engine, "_open_folder", lambda path, pin: opens(path))  # or Windows would not let it be moved
    with pytest.raises(OSError, match="leads elsewhere"):
        engine._write_lexical_cache(index, pin, pin.loaded_manifest_sha256, columns)
    assert len(checks) == step
    assert [(p.name, p.read_bytes()) for p in folder.iterdir()] == [(stale.name, b"of somebody else")]
    left = {p.name for p in moved.iterdir() if os.name != "nt" or p.suffix != ".tmp"}  # Windows names it by its old path
    assert left == {stale.name, *([file.name] if step == 3 else [])}


def test_restoring_a_lexical_cache_or_the_path_index_asks_for_memory_first(tmp_path, monkeypatch):
    index = tmp_path / "index"
    lexical_index(tmp_path / "docs", index)
    pin = Atlas.load(index, HashingEncoder(dim=64), mmap=True).head().payload
    words = 1_000_000  # that few passages use hardly any of
    vast = SimpleNamespace(**{name: getattr(pin, name) for name in (
        "active_ids", "n_active", "tok_off", "tok_tid", "p_sha", "p_src", "src_names", "tokenizer_version", "loaded_manifest_sha256",
        "_generation")}, vocab_len=words)
    engine._write_lexical_cache(index, vast, pin.loaded_manifest_sha256, engine._lexical_columns(vast))
    size = next((index / "lexical_cache.v1").glob("*.bin")).stat().st_size
    asked, refused, check = [], [], engine._check_lexical_columns

    def admit(nbytes, label, **_):
        asked.append((label, nbytes))
        if label in refused:
            raise RuntimeError("no room")

    monkeypatch.setattr(ram_guard, "admit_host_ram_allocation", admit)
    monkeypatch.setattr(engine, "_check_lexical_columns", lambda *a: asked.append(("checked", 0)) or check(*a))
    assert engine._read_lexical_cache(vast) is not None
    [(label, nbytes), checked] = asked
    assert label == "lexical cache" and checked[0] == "checked"
    assert size < 2 * engine._BM25_ADMIT_MIN_BYTES < nbytes and nbytes >= size + words * engine._BM25_BUILD_BYTES_PER_VOCAB
    refused.append("lexical cache")
    asked.clear()
    assert engine._read_lexical_cache(vast) is None and [label for label, _ in asked] == ["lexical cache"]

    monkeypatch.setattr(engine, "_BM25_ADMIT_MIN_BYTES", 1)
    words_of, bm25 = engine.tokenize_path, engine._BinaryBM25(pin)
    refused.append("lexical path index")
    monkeypatch.setattr(engine, "tokenize_path", lambda *a, **k: pytest.fail("it was begun without room for it"))
    with pytest.raises(RuntimeError, match="no room"):
        bm25._ensure_path_index(pin)
    refused.clear()
    asked.clear()
    monkeypatch.setattr(engine, "tokenize_path", words_of)
    bm25._ensure_path_index(pin)
    assert asked[0][0] == "lexical path index" and asked[-1][0] == "lexical path index build" and asked[-1][1] > asked[0][1] > 0


def test_no_byte_is_read_at_startup_through_a_handle_that_leads_elsewhere(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    put(root, {"a.md": "Alpha\n"})
    read, canonical = [], chunk._canonical_handle_path

    class Counted(io.FileIO):
        def readinto(self, buffer):
            read.append(n := super().readinto(buffer))
            return n

        def readall(self):
            read.append(len(data := super().readall()))
            return data

    monkeypatch.setattr(os, "fdopen", lambda fd, _mode: io.BufferedReader(Counted(fd)))
    ways = [((), {}), (("0" * 64,), {}), ((hashlib.sha256(b"Alpha\n").hexdigest(),), {}), (("0" * 64,), {"container": True})]
    for given, more in ways:
        looks = []

        def leads(at):  # the look with this number finds the file moved
            def look(fd):
                looks.append(fd)
                return root.parent / "a.md" if len(looks) == at else canonical(fd)
            return look

        monkeypatch.setattr(chunk, "_canonical_handle_path", leads(1))
        with pytest.raises(chunk.CustodyViolationError):
            chunk._read_scanned_file(root / "a.md", root, (), 1000, *given, **more)
        assert not read
        looks.clear()
        monkeypatch.setattr(chunk, "_canonical_handle_path", leads(2))
        with pytest.raises(chunk.CustodyViolationError):  # nor is anything believed that was read before it moved
            chunk._read_scanned_file(root / "a.md", root, (), 1000, *given, **more)
        assert sum(read) == 6
        read.clear()


def test_a_manifest_of_the_same_size_and_time_is_not_taken_for_the_one_that_was_loaded(shop, monkeypatch):
    manifest = shop / ".atlas/manifest.json"

    def replaced():
        """Another manifest that says the same: only its bytes tell."""
        raw, was = manifest.read_bytes(), manifest.stat()
        other = re.sub(rb'^\{("[a-z_]+":[^,\[{]+),("[a-z_]+":[^,\[{]+),', rb"{\2,\1,", raw)
        assert other != raw and json.loads(other) == json.loads(raw)
        manifest.write_bytes(other)
        os.utime(manifest, ns=(was.st_atime_ns, was.st_mtime_ns))
        assert (manifest.stat().st_mtime_ns, manifest.stat().st_size) == (was.st_mtime_ns, was.st_size)
        return hashlib.sha256(other).hexdigest()

    with running(shop, "--encoder", "hash") as daemon:
        indexed(daemon)
        until(lambda: daemon.last_quiet, "quiet work was done")
    opening, published, wanted, publish = Daemon._open_index, [], [], Daemon._publish

    def opened(self):
        opening(self)
        if self.atlas is not None and not wanted:
            wanted.append(replaced())

    monkeypatch.setattr(Daemon, "_open_index", opened)
    monkeypatch.setattr(Daemon, "_publish", lambda self, stats: publish(self, stats) or published.append(self.bundle.generation.manifest_sha256))
    with running(shop, "--encoder", "hash", "--reconcile-every", "2") as daemon:
        indexed(daemon)
        assert wanted and published[0] == wanted[0]  # the one that was loaded was never served
        later = replaced()
        daemon.wake.set()
        until(lambda: daemon.bundle.generation.manifest_sha256 == later, "a full check finds the next one")


def test_foreground_bursts_never_make_a_round_of_quiet_work_stand_aside_beyond_the_limit(monkeypatch):
    d, _ = scheduler_daemon(monkeypatch)
    now, burst, steps, began = [1000.0], [], [], 1000.0
    monkeypatch.setattr(daemon_module, "time", SimpleNamespace(monotonic=lambda: now[0]))
    d._fg_held_back, d._stood_aside_s, d.last_quiet, d.pending, d.retry, d.asked = False, 0.0, now[0], [], set(), 0

    def serve(wait_s=0.0):
        """Time passes. Whenever nearly the whole limit is over, the last call ends and the next one begins at once."""
        now[0] += wait_s
        if now[0] - burst[-1][1] > 0.99 * d.FG_HOLD_S:
            burst.pop()[0].__exit__(None, None, None)
            call()
        return False

    def call():
        burst.append((request := d.foreground_request(), now[0]))
        request.__enter__()

    names = ("_keep_lexicon", "_merge_scores", "_merge_media", "_judge_again", "_backfill", "_refill_code", "_reconcile", "_list_media",
             "_keep_secrets", "_sweep_shards", "_start_worker")
    for name in names:
        setattr(d, name, lambda name=name: steps.append((name, now[0])) or [d._stand_aside() for _ in range(20)])  # as for every file
    d._serve = serve
    call()
    for turn in (1, 2):
        began = now[0]
        d._quiet()
        assert [name for name, _ in steps] == [*names] * turn
        assert 0.99 * d.FG_HOLD_S < now[0] - began <= d.FG_HOLD_S + 1e-6
    burst.pop()[0].__exit__(None, None, None)
    began = now[0]
    d._quiet()
    assert now[0] == began  # nobody is there to stand aside for


def test_startup_on_an_unchanged_index_repeats_nothing_and_still_reads_every_byte(shop, monkeypatch):
    with running(shop, "--encoder", "hash") as daemon:
        indexed(daemon)
        until(lambda: daemon.last_quiet and not daemon.unread and not daemon.bundle.tensions.needs_reconcile, "quiet work is done")
        until(lambda: [*(shop / ".atlas/lexical_cache.v1").glob("*.bin")], "the word index is kept")
    refreshed, saved, read = [], [], []
    refresh, save, reading = Atlas.refresh, traces._Sidecar.save, chunk._read_scanned_file
    monkeypatch.setattr(Atlas, "refresh", lambda self, *a, **k: refreshed.append(1) or refresh(self, *a, **k))
    monkeypatch.setattr(traces._Sidecar, "save", lambda self, at: saved.append(type(self).__name__) or save(self, at))
    monkeypatch.setattr(chunk, "_read_scanned_file", lambda path, *a, **k: read.append(path.name) or reading(path, *a, **k))
    monkeypatch.setattr(Daemon, "_quiet", lambda self: None)
    with running(shop, "--encoder", "hash", "--reconcile-every", "100000") as daemon:
        first = indexed(daemon)
        assert not refreshed and not saved and sorted(read) == sorted(SHOP)
        assert first.backend.atlas._bm25_for(first.pin).restored and set(daemon.sidecars.values()) == {"ok"}
        put(shop, {"new.md": "# Delivery\n"})
        until(lambda: "new.md" in daemon.bundle.scopes, "an edit is served")
        assert {"TraceStore", "ChangeJournal", "PreviewTable"} <= set(saved)
    policy = shop / "policy.md"
    was = policy.stat()
    policy.write_bytes(policy.read_bytes().replace(b"thirty", b"eighty"))
    os.utime(policy, ns=(was.st_atime_ns, was.st_mtime_ns))
    assert (policy.stat().st_mtime_ns, policy.stat().st_size) == (was.st_mtime_ns, was.st_size)
    with running(shop, "--encoder", "hash") as daemon:  # same size and time: only its bytes tell
        assert indexed(daemon).pin.source_obs["policy.md"]["content_sha256"] == hashlib.sha256(policy.read_bytes()).hexdigest()


def test_startup_leaves_the_processor_to_the_first_foreground_search(shop, onnx, monkeypatch):
    monkeypatch.setattr(Daemon, "ENCODE_START_DELAY_S", 1000.0)
    with running(shop) as daemon:
        indexed(daemon)
        assert ask(daemon, "atlas_map", query="refund")["hits"]
        ticks = daemon.last_tick
        until(lambda: daemon.last_tick > ticks + 0.5, "the folder is looked at some more")
        assert daemon.target is not None and daemon.encoding is None and not onnx.began.is_set()
        daemon.encode_after = 0.0
        assert onnx.began.wait(PATIENCE_S)
        onnx.go.set()
        by_meaning(daemon)


def test_quiet_work_stands_aside_for_a_foreground_call_but_not_for_good(shop, monkeypatch):
    monkeypatch.setattr(Daemon, "FG_HOLD_S", 1000.0)
    with running(shop) as daemon:
        with daemon.foreground_request():  # the first search comes the moment the index is served
            indexed(daemon)
            assert daemon._ask(lambda: "done").result(PATIENCE_S) == "done"  # a call may itself wait for the writer
            time.sleep(0.5)
            assert daemon.last_quiet is None
        until(lambda: daemon.last_quiet, "it was answered, and quiet work goes on")
        with daemon.foreground_request():  # a call that waits for a check of the folder is not what holds that check up
            assert daemon.refresh_now(PATIENCE_S)
            monkeypatch.setattr(Daemon, "FG_HOLD_S", 0.0)  # calls that never leave a gap hold it up only so long
            daemon.last_quiet = None
            daemon.wake.set()
            until(lambda: daemon.last_quiet, "quiet work goes on beside them")


# --- words first, then meaning -----------------------------------------------------------------

class StandIn(HashingEncoder):
    """In place of the ONNX encoder. While an index is built it waits before each text for as long as `go` is not set."""
    model_id = "onnx:stand-in:d=64"

    def __init__(self, go=None, began=None):
        super().__init__(dim=64)
        self.model_id, self.go, self.began = StandIn.model_id, go, began

    def encode_texts(self, texts, *, on_batch):
        for done in range(len(texts)):
            on_batch(done, len(texts))
            self.began.set()
            assert self.go.wait(PATIENCE_S)
        return self.encode_units(texts, max_subspans=1)[0]


@pytest.fixture
def onnx(shop, tmp_path, monkeypatch):
    """A computer with a model; `go` lets the building of the ONNX index run, `began` says that it reached its first batch."""
    model = tmp_path / "local/model.onnx"
    put(model.parent, {"model.onnx": "model"})
    here = SimpleNamespace(go=threading.Event(), began=threading.Event(), saved=[], model=model)
    monkeypatch.setattr(embed, "usable_local_bge_onnx", lambda: (model, "") if model.exists() else (None, "no model here"))
    monkeypatch.setattr(embed, "local_bge_onnx", lambda: model if model.exists() else None)
    monkeypatch.setattr(embed, "make_bge_onnx_encoder", lambda *a, **k: StandIn(here.go, here.began))
    save = Atlas.save

    def saving(self, *args, **more):
        done = save(self, *args, **more)
        here.saved.append(self.snapshot.encoder_id.split(":")[0])
        return done

    monkeypatch.setattr(Atlas, "save", saving)
    monkeypatch.setattr(Daemon, "ENCODE_START_DELAY_S", 0.0)
    yield here
    here.go.set()


def ask(daemon, tool, bundle=None, **arguments):
    return mcp_living.HANDLERS[tool](daemon, bundle or daemon.bundle, mcp_living._args(arguments, tool), "one")


def recorded_intent(root):
    return json.loads((root / ".atlas/living.v1.json").read_bytes()).get("provisional_onnx_target")


def by_meaning(daemon):
    return until(lambda: (b := daemon.bundle) and b.encoder_mode == "onnx" and daemon.encoding is None and b, "the ONNX index is served")


def test_words_answer_at_once_and_the_onnx_index_replaces_them_whole(shop, onnx):
    with running(shop) as daemon:
        first = until(lambda: daemon.current_bundle(0.1), "it answers")
        assert onnx.began.wait(PATIENCE_S)
        assert first.encoder_mode == "hash" and first.pin._generation.encoder_id.startswith("hash-v2:")
        assert daemon.watch_state()["state"] == "enriching"
        assert daemon.watch_state()["detail"] == f"ready (lexical); encoding ONNX 0/{len(first.pin.active_ids)} units"
        found = ask(daemon, "atlas_map", query="refund within thirty days")
        assert found["hits"] and found["encoder_mode"] == "hash" and found["watch_state"]["state"] == "enriching"
        pointer = found["hits"][0]["spans"][0]["ptr_id"]
        assert ask(daemon, "atlas_open", ptr_id=pointer)["verified"]
        assert recorded_intent(shop)["lineage_id"] == first.generation.lineage
        daemon.record_trace(first.cursor, "note", [ref_of(first, "policy.md")], "n1", "Thirty days", session="one")
        served, reader = daemon.bundle, daemon.bundle.backend

        onnx.go.set()
        now = by_meaning(daemon)
        assert onnx.saved == ["hash-v2", "onnx"] and now is not served and now.backend is not reader
        assert served.encoder_mode == "hash" and served.backend is reader and served.pin.pointers  # whoever holds it is not disturbed
        assert reader.orient("refund", k=2, hop2_quota=0, max_per_source=1)[0].pointers
        assert now.pin._generation.encoder_id == daemon.encoder.model_id == StandIn.model_id
        assert now.generation.lineage != first.generation.lineage and recorded_intent(shop) is None
        assert now.previews.keys() == set(map(int, now.pin.active_ids)) and now.scopes == first.scopes
        assert daemon.watch_state()["state"] == "watching" and "detail" not in daemon.watch_state()
        with pytest.raises(mcp_living.ToolError):  # a pointer of the index that is gone never opens something else
            ask(daemon, "atlas_open", ptr_id=pointer)
        assert ask(daemon, "atlas_changes", since=first.cursor)["history_status"] == "history_unavailable"
        assert ask(daemon, "atlas_changes")["history_status"] == "ok"  # nothing has changed since the folder was first read
        assert not now.traces.agent_notes and any("1 notes" in n for n in daemon.notices)  # said, not passed over in silence
        put(shop, {"notes.md": "# Notes\n\nRewritten.\n"})
        later = until(lambda: daemon.bundle.generation != now.generation and daemon.bundle, "an edit is followed")
        assert later.encoder_mode == "onnx" and later.generation.lineage == now.generation.lineage
    onnx.began.clear()
    with running(shop) as daemon:  # finished is finished
        assert indexed(daemon).encoder_mode == "onnx" and not onnx.began.is_set()


@pytest.mark.parametrize("change", [{"policy.md": "# Refund policy\n\nWithin sixty days.\n"}, {"notes.md": None}, {"new.md": "# New\n"}],
                         ids=["edited", "deleted", "added"])
def test_a_change_while_the_onnx_index_is_built_is_served_first_and_built_in(shop, onnx, change):
    with running(shop) as daemon:
        first = until(lambda: daemon.current_bundle(0.1), "it answers")
        assert onnx.began.wait(PATIENCE_S)
        job = daemon.encoding
        for name, text in change.items():
            put(shop, {name: text}) if text else (shop / name).unlink()
        now = until(lambda: daemon.bundle.generation != first.generation and daemon.bundle, "the change is served meanwhile")
        assert now.encoder_mode == "hash" and now.generation.lineage == first.generation.lineage
        until(job.cancelled.is_set, "what was begun is given up")
        assert ask(daemon, "atlas_changes", since=first.cursor)["history_status"] == "ok"
        onnx.go.set()
        last = by_meaning(daemon)
        assert job.result is None and onnx.saved.count("onnx") == 1
        assert ask(daemon, "atlas_changes")["history_status"] == "history_unavailable"  # what changed before is not known to it
        digests = {s: e["content_sha256"] for s, e in last.pin.source_obs.items() if last.pin._generation.source_to_units.get(s)}
        assert digests == {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in shop.glob("*.md")}


def test_an_edit_in_the_last_moment_keeps_the_onnx_index_from_being_saved(shop, onnx, monkeypatch):
    save, edits = Atlas.save, [{"policy.md": "# Refund policy\n\nWithin ninety days.\n"}]

    def edited_during_the_save(self, path, *, before_replace=None, **more):
        def late(token):
            if self.snapshot.encoder_id.startswith("onnx") and edits:
                put(shop, edits.pop())
            if before_replace is not None:
                before_replace(token)
        return save(self, path, before_replace=late, **more)

    monkeypatch.setattr(Atlas, "save", edited_during_the_save)
    onnx.go.set()
    with running(shop) as daemon:
        last = by_meaning(daemon)
        assert not edits and onnx.saved.count("onnx") == 1  # the first one was never published
        assert last.pin.source_obs["policy.md"]["content_sha256"] == hashlib.sha256((shop / "policy.md").read_bytes()).hexdigest()


def in_the_last_moment(monkeypatch, act):
    """Calls `act` when an ONNX index is about to be published, and returns the files of each one that is."""
    save, published = Atlas.save, []

    def saving(self, path, *, before_replace=None, **more):
        meant = self.snapshot.encoder_id.startswith("onnx")

        def late(token):
            if meant:
                act()
            if before_replace is not None:
                before_replace(token)

        done = save(self, path, before_replace=late, **more)
        if meant:
            published.append({s: e["content_sha256"] for s, e in self.snapshot.source_census.items()})
        return done

    monkeypatch.setattr(Atlas, "save", saving)
    return published


def on_disk(root):
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob("*.*")
            if ".atlas" not in p.parts and p.suffix != ".bin"}


@pytest.mark.parametrize("change", ["added", "added empty", "added in a folder", "same size and time", "removed", "now ignored"])
def test_an_index_of_other_files_than_those_that_are_there_is_never_published(shop, onnx, monkeypatch, change):
    put(shop, {"blob.bin": b"\0" * 64, "empty.txt": b""})  # what is not indexed, or has no text, is no reason to begin again
    policy, times = shop / "policy.md", []

    def act():
        times.append(change)
        if len(times) > 1:
            return
        if change == "same size and time":
            was = policy.stat()
            policy.write_bytes(policy.read_bytes().replace(b"thirty", b"eighty"))
            os.utime(policy, ns=(was.st_atime_ns, was.st_mtime_ns))
            assert (policy.stat().st_mtime_ns, policy.stat().st_size) == (was.st_mtime_ns, was.st_size)
        elif change == "removed":
            (shop / "notes.md").unlink()
        else:
            put(shop, {"added": {"new.md": "# Delivery\n\nParcels leave on Mondays.\n"}, "added empty": {"new.md": ""},
                       "added in a folder": {"sub/new.md": "# Delivery\n"}, "now ignored": {".gitignore": "notes.md\n"}}[change])

    published = in_the_last_moment(monkeypatch, act)
    onnx.go.set()
    with running(shop, "--reconcile-every", "100000") as daemon:  # only the comparison can see what size and time do not show
        last = by_meaning(daemon)
        assert len(times) == 2 and len(published) == 1  # the first one was thrown away, and the change was indexed before the next
        expected = on_disk(shop)
        if change == "now ignored":
            del expected["notes.md"]
        assert published[0] == expected == {s: e["content_sha256"] for s, e in last.pin.source_obs.items()}


@pytest.mark.parametrize("what", ["reading", "examining"])
@pytest.mark.parametrize("name", ["policy.md", "never-indexed.md"])
def test_nothing_is_published_while_a_file_cannot_be_read(shop, onnx, monkeypatch, what, name):
    locked, read, look, lstat = threading.Event(), chunk._read_scanned_file, Daemon._stat, type(shop).lstat

    def reading(path, *args, **more):
        if locked.is_set() and what == "reading" and path.name == name:
            raise PermissionError(13, "in use", str(path))
        return read(path, *args, **more)

    def lock():
        if not published and not locked.is_set() and not onnx.unlocked:
            if name != "policy.md":
                put(shop, {name: "# Another\n"})
            locked.set()

    def examining(path):
        if locked.is_set() and what == "examining" and path.name == name:
            raise PermissionError(13, "in use", str(path))
        return lstat(path)

    onnx.unlocked = False
    monkeypatch.setattr(chunk, "_read_scanned_file", reading)
    monkeypatch.setattr(type(shop), "lstat", examining)
    monkeypatch.setattr(Daemon, "_stat", lambda self, path: None if (
        locked.is_set() and what == "examining" and str(path) == name) else look(self, path))
    published = in_the_last_moment(monkeypatch, lock)
    onnx.go.set()
    with running(shop) as daemon:
        until(locked.is_set, "the first one is about to be published")
        until(lambda: "cannot be read" in daemon.watch_state().get("detail", ""), "it says what it waits for")
        time.sleep(1.0)  # some more checks of the folder
        assert not published and daemon.bundle.encoder_mode == "hash" and ask(daemon, "atlas_map", query="refund")["hits"]
        onnx.unlocked = True
        locked.clear()
        by_meaning(daemon)
        assert published == [on_disk(shop)]


def test_an_index_of_another_model_than_the_one_that_is_there_is_never_published(shop, onnx, monkeypatch):
    was = StandIn.model_id
    in_the_last_moment(monkeypatch, lambda: monkeypatch.setattr(StandIn, "model_id", "onnx:another:d=64"))
    onnx.go.set()
    with running(shop) as daemon:
        assert by_meaning(daemon).pin._generation.encoder_id == "onnx:another:d=64" != was and onnx.saved.count("onnx") == 1


def test_every_run_of_the_model_is_preceded_by_a_look_at_whether_to_go_on():
    class Counted(StandIn):
        reuse_fingerprint = "f" * 64

        def encode_texts(self, texts, *, on_batch):
            for n in range(0, len(texts), 5):  # an encoder may split what it is given
                on_batch(n, len(texts))
                log.append("run")
            return self.encode_units(texts, max_subspans=1)[0]

    log, texts = [], [f"passage {n} " * (n % 7 + 1) for n in range(40)]
    wrapped = daemon_module._Interruptible(Counted(), lambda: log.append("look"), lambda n: log.append(n))
    rows, _ = wrapped.encode_units(texts, max_subspans=1)
    assert (rows == Counted().encode_units(texts, max_subspans=1)[0]).all()
    assert all(log[i - 1] == "look" for i, what in enumerate(log) if what == "run") and log.count("run") == 10
    assert sum(n for n in log if isinstance(n, int)) == 40
    assert (wrapped.dim, wrapped.model_id, wrapped.reuse_fingerprint) == (64, StandIn.model_id, "f" * 64)
    assert daemon_module._Interruptible(HashingEncoder(dim=64), None, None).reuse_fingerprint is None

    def refuse():
        if log.count("run") == 2:
            raise InterruptedError("cancelled")

    log.clear()
    with pytest.raises(InterruptedError):
        daemon_module._Interruptible(Counted(), refuse, log.append).encode_units(texts, max_subspans=1)
    assert log == ["run", "run"]  # not one more, within the texts that were handed over together


@pytest.mark.skipif(REAL_ENCODER is None, reason=f"no local bge_small_int8 model (set {embed.BGE_ONNX_ENV})")
def test_an_edit_of_the_promoted_index_encodes_only_the_passage_that_changed(shop, monkeypatch):
    words = "Storage keeps every record until the retention policy removes it. " * 12
    manual = lambda edit: "\n\n".join(f"## Section {n}\n\nRevision {edit if n == 3 else 0} of part {n}. {words}" for n in range(8))
    put(shop, {"manual.md": manual(0)})
    monkeypatch.setenv(embed.BGE_ONNX_ENV, REAL_ENCODER)
    runs, looks, run, go_on = [], [], embed.OnnxCpuEncoder._run_batch_raw, Daemon._go_on
    monkeypatch.setattr(embed.OnnxCpuEncoder, "_run_batch_raw", lambda self, *a, **k: runs.append(len(a[5])) or run(self, *a, **k))
    monkeypatch.setattr(Daemon, "_go_on", lambda self, job: looks.append(job.done) or go_on(self, job))
    with running(shop) as daemon:
        first = by_meaning(daemon)
        units = len(first.pin.active_ids)
        assert units > 8 and len(looks) > units  # one before each passage, and more
        assert daemon.atlas.snapshot._reuse_keys is not None and daemon.atlas.snapshot._reuse_keys.any(axis=1).all()
        assert daemon.encoder.reuse_fingerprint
        until(lambda: daemon.state == "watching", "it is quiet")
        runs.clear()
        put(shop, {"manual.md": manual(1)})
        until(lambda: daemon.bundle.generation != first.generation and daemon.state == "watching", "the edit is indexed")
        assert runs == [1]


def test_stopping_ends_the_building_first_and_the_next_start_finishes_it(shop, onnx, monkeypatch):
    order, flush, unlock = [], Daemon._keep_coaccess, Daemon._end_encoding
    encoding = lambda: any(t.name == "atlas-encode" for t in threading.enumerate())
    monkeypatch.setattr(Daemon, "_keep_coaccess", lambda self: order.append(("flush", encoding())) or flush(self))
    monkeypatch.setattr(Daemon, "_end_encoding", lambda self: order.append(("end", encoding())) or unlock(self))
    with running(shop) as daemon:
        first = until(lambda: daemon.current_bundle(0.1), "it answers")
        assert onnx.began.wait(PATIENCE_S)
        daemon.stop()
        until(lambda: order, "the writer is ending")
        assert not lock_is_free(shop)  # while a batch is still under way
        onnx.go.set()
    assert order == [("end", True), ("flush", False)] and lock_is_free(shop) and onnx.saved == ["hash-v2"]
    assert recorded_intent(shop)["lineage_id"] == first.generation.lineage
    with running(shop) as daemon:
        assert by_meaning(daemon) and recorded_intent(shop) is None


def test_only_an_index_that_was_meant_to_be_replaced_is(shop, onnx, monkeypatch):
    built_with(shop, None)
    (shop / ".atlas/living.v1.json").write_text(json.dumps({"provisional_onnx_target": {"lineage_id": "of another index"}}))
    onnx.go.set()
    aims, opened = [], Daemon._open_index
    monkeypatch.setattr(Daemon, "_open_index", lambda self: opened(self) or aims.append(self.target))
    with running(shop) as daemon:
        bundle = indexed(daemon)
        assert aims == [None]  # refused when the index is opened, before anything could be begun
        time.sleep(0.5)  # some more checks of the folder
        assert daemon.bundle.generation == bundle.generation and daemon.bundle.encoder_mode == "hash"
        assert not onnx.began.is_set() and recorded_intent(shop) is None


def test_cancellation_is_checked_immediately_before_readiness(shop, onnx, monkeypatch):
    onnx.go.set()
    events, go_on, identities = [], Daemon._go_on, daemon_module._identities

    def checked(self, job):
        events.append("check")
        return go_on(self, job)

    def identified(census):
        events.append("identities")
        return identities(census)

    def ready(self, texts):
        events.append("ready")
        return HashingEncoder.encode_queries(self, texts)

    monkeypatch.setattr(Daemon, "_go_on", checked)
    monkeypatch.setattr(daemon_module, "_identities", identified)
    monkeypatch.setattr(StandIn, "encode_queries", ready)
    with running(shop) as daemon:
        assert by_meaning(daemon)
    at = events.index("ready")
    assert events[at - 2:at + 1] == ["identities", "check", "ready"]


def test_media_gets_a_fair_turn_without_restarting_encoding(shop, onnx, monkeypatch):
    put(shop, {f"extra-{n}.md": f"# Passage {n}\n\nA distinct passage for cooperative scheduling.\n" for n in range(24)})
    active, overlaps, lock = set(), [], threading.Lock()

    @contextlib.contextmanager
    def computing(kind):
        with lock:
            if active:
                overlaps.append((kind, tuple(active)))
            active.add(kind)
        try:
            yield
        finally:
            with lock:
                active.remove(kind)

    def encode_texts(self, texts, *, on_batch):
        for done in range(len(texts)):
            on_batch(done, len(texts))
            onnx.began.set()
            assert onnx.go.wait(PATIENCE_S)
            with computing("encoding"):
                time.sleep(0.005)
        with computing("encoding"):
            return self.encode_units(texts, max_subspans=1)[0]

    monkeypatch.setattr(StandIn, "encode_texts", encode_texts)
    starts, real_encode = [], Daemon._encode
    monkeypatch.setattr(Daemon, "_encode", lambda self, job: starts.append(job) or real_encode(self, job))
    pending, published, worker_started, release = object(), [], threading.Event(), threading.Event()

    monkeypatch.setattr(Daemon, "_media_task", lambda self, seen: None if published else pending)

    def start_media(self):
        future = Future()
        self.media_job = (future,)

        def work():
            with computing("worker"):
                worker_started.set()
                assert release.wait(PATIENCE_S)
            future.set_result(WorkerResult(True, "ok", {}))

        threading.Thread(target=work, daemon=True).start()
        future.add_done_callback(self._wake_when_done)
        return True

    def merge_media(self):
        if self.media_job is None or not self.media_job[0].done():
            return
        self.media_job = None
        self._release_worker()
        seen = self.bundle
        published.append(self._publish_media(seen, seen.media_census, seen.media_obs))

    monkeypatch.setattr(Daemon, "_start_media", start_media)
    monkeypatch.setattr(Daemon, "_merge_media", merge_media)
    with running(shop) as daemon:
        assert onnx.began.wait(PATIENCE_S)
        job = daemon.encoding
        until(lambda: daemon._bg_worker_wanted, "a media turn is requested")
        onnx.go.set()
        assert worker_started.wait(PATIENCE_S)
        assert daemon.encoding is job and daemon._encode_paused and not job.cancelled.is_set()
        assert not overlaps
        release.set()
        assert until(lambda: published and published[0], "media is published")
        by_meaning(daemon)
    assert starts == [job] and not job.cancelled.is_set() and onnx.saved.count("onnx") == 1
    assert not overlaps


def test_foreground_pauses_encoding_and_stop_wakes_a_paused_job(shop, onnx, monkeypatch):
    put(shop, {f"extra-{n}.md": f"# Passage {n}\n\nForeground scheduling passage.\n" for n in range(12)})
    monkeypatch.setattr(Daemon, "FG_GRACE_S", 0.0)
    release, resumed, calls = threading.Event(), threading.Event(), []

    def encode_texts(self, texts, *, on_batch):
        for done in range(len(texts)):
            on_batch(done, len(texts))
            calls.append(done)
            onnx.began.set()
            resumed.set()
            assert release.wait(PATIENCE_S)
        return self.encode_units(texts, max_subspans=1)[0]

    monkeypatch.setattr(StandIn, "encode_texts", encode_texts)
    with running(shop) as daemon:
        indexed(daemon)
        assert onnx.began.wait(PATIENCE_S)
        job = daemon.encoding
        with daemon.foreground_request():
            release.set()
            until(lambda: daemon._encode_paused, "encoding pauses for foreground work")
            before = len(calls)
            time.sleep(0.05)
            assert len(calls) == before and not job.over.is_set()
            release.clear()
            resumed.clear()
        until(resumed.is_set, "encoding resumes after foreground work")
        assert not daemon._encode_paused and not job.over.is_set()
        with daemon.foreground_request():
            release.set()
            until(lambda: daemon._encode_paused, "encoding pauses again")
            began = time.monotonic()
            daemon.stop()
            until(job.over.is_set, "a paused job stops")
            assert time.monotonic() - began < 4
        release.set()

class CountedWake(threading.Event):
    def __init__(self):
        super().__init__()
        self.count = 0

    def set(self):
        self.count += 1
        super().set()


def scheduler_daemon(monkeypatch):
    """The real scheduler methods around one controllable media launch and encoding checkpoint."""
    d = Daemon.__new__(Daemon)
    d._scheduler = threading.Condition()
    d._fg_active, d._last_fg_done, d.FG_GRACE_S = 0, float("-inf"), 0.0
    d._encode_paused = d._bg_worker_wanted = d._bg_worker_reserved = d._bg_worker_woke = d._bg_unreaped = False
    d._encode_turn_seq, d._last_worker_encode_seq = 0, -1
    d.wake, d.stopping = CountedWake(), threading.Event()
    d.job = d.media_job = d.warming = None
    d.read_only, d.nli_enabled, d.media_turn = False, False, False
    d.pairs, d.policy, d.index, d.manifest_stat = (None, []), False, Path("unused"), None
    generation = "generation"
    d.bundle = SimpleNamespace(generation=generation)
    d.encoding = SimpleNamespace(generation=generation, policy=False, manifest_stat=None, cancelled=threading.Event(),
                                 over=threading.Event(), thread=None)
    active = []
    d._worker_sup = SimpleNamespace(is_slot_occupied=lambda: bool(active), active_worker_pid=lambda: active[0] if active else None)
    d._media_task = lambda seen: object()
    d._start_scoring = lambda: False
    d._stat = lambda path: None
    monkeypatch.setattr(ram_guard, "admit_host_ram_allocation", lambda *args, **kwargs: None)
    monkeypatch.setattr(ram_guard, "admit_process_tree_rss", lambda *args, **kwargs: None)
    return d, active


def test_a_foreground_call_wakes_the_writer_only_for_work_it_held_back(monkeypatch):
    d, _ = scheduler_daemon(monkeypatch)
    d._fg_held_back = False
    with d.foreground_request():
        pass
    assert d.wake.count == 0  # or every answer would be followed by a check of the whole folder, beside the next call
    with d.foreground_request():
        with d.foreground_request():
            assert d._holds_back()
        assert d.wake.count == 0
    assert d.wake.count == 1 and not d._holds_back()


def encoding_checkpoint(d, *, wait=True):
    errors = []

    def run():
        d.encoding.thread = threading.current_thread()
        try:
            d._go_on(d.encoding)
        except InterruptedError as exc:
            errors.append(exc)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    if wait:
        thread.join(PATIENCE_S)
        assert not thread.is_alive() and not errors
    return thread


def stop_checkpoint(d, thread):
    d.encoding.cancelled.set()
    with d._scheduler:
        d._scheduler.notify_all()
    thread.join(PATIENCE_S)
    assert not thread.is_alive()


def test_worker_reservation_is_atomic_when_foreground_ends(monkeypatch):
    d, _ = scheduler_daemon(monkeypatch)
    d._encode_paused = d._bg_worker_wanted = True
    d._encode_turn_seq, d._last_worker_encode_seq = 1, 0
    entered, allow = threading.Event(), threading.Event()

    def launch():
        assert d._bg_worker_reserved and d._encode_paused  # set before the condition lock was released
        entered.set()
        assert allow.wait(PATIENCE_S)
        d.media_job = (Future(),)
        return True

    d._start_media = launch
    writer = threading.Thread(target=d._start_worker, daemon=True)
    writer.start()  # foreground is already idle, as at the end of its grace period
    assert entered.wait(PATIENCE_S)
    checkpoint = encoding_checkpoint(d, wait=False)
    checkpoint.join(0.1)
    assert checkpoint.is_alive() and d._encode_turn_seq == 1  # it cannot resume during worker preparation
    allow.set()
    writer.join(PATIENCE_S)
    assert not writer.is_alive()
    d.media_job = None
    d._release_worker()
    checkpoint.join(PATIENCE_S)
    assert not checkpoint.is_alive() and d._encode_turn_seq == 2 and not d._encode_paused


def test_continuous_workers_each_wait_for_an_acknowledged_encoding_turn(monkeypatch):
    d, _ = scheduler_daemon(monkeypatch)
    launches = []

    def launch():
        launches.append(d._encode_turn_seq)
        d.media_job = (Future(),)
        return True

    d._start_media = launch
    d._start_worker()  # request the first turn; encoding still owes a checkpoint
    encoding_checkpoint(d)
    paused = encoding_checkpoint(d, wait=False)
    until(lambda: d._encode_paused and d._bg_worker_woke, "encoding acknowledges the first worker")
    for expected in range(1, 6):
        d._start_worker()
        assert launches == list(range(1, expected + 1))
        d.media_job = None
        d._release_worker()
        paused.join(PATIENCE_S)
        assert not paused.is_alive() and d._encode_turn_seq == expected + 1
        for _ in range(20):  # continuous work cannot relaunch until that turn has run
            d._start_worker()
        assert len(launches) == expected
        if expected < 5:
            paused = encoding_checkpoint(d, wait=False)
            until(lambda: d._encode_paused and d._bg_worker_woke, "encoding acknowledges the next worker")
    assert launches == [1, 2, 3, 4, 5]


def test_failed_worker_admission_rolls_back_and_unreaped_keeps_exclusion(monkeypatch):
    d, active = scheduler_daemon(monkeypatch)
    for refusal in (None, False, RuntimeError("launch failed")):
        d._encode_paused = d._bg_worker_wanted = d._bg_worker_woke = True
        d._last_worker_encode_seq = d._encode_turn_seq - 1
        if isinstance(refusal, Exception):
            def fail():
                raise refusal
            d._start_media = fail
            with pytest.raises(RuntimeError, match="launch failed"):
                d._start_worker()
        else:
            d._start_media = lambda: refusal
            d._start_worker()
        assert not d._bg_worker_reserved and not d._bg_worker_wanted and not d._bg_worker_woke
        before = d._encode_turn_seq
        encoding_checkpoint(d)
        assert d._encode_turn_seq == before + 1 and not d._encode_paused

    d._encode_paused = d._bg_worker_wanted = d._bg_worker_reserved = True
    d._last_worker_encode_seq = d._encode_turn_seq
    active.append(4242)
    future = Future()
    future.set_result(WorkerResult(False, "unreaped"))
    d.media_job = (future, {}, None, None)
    d._merge_media()
    assert d.media_job is None and d._bg_unreaped and d._bg_worker_reserved
    paused = encoding_checkpoint(d, wait=False)
    paused.join(0.1)
    assert paused.is_alive()
    active.clear()
    d._start_worker()  # a later tick observes that the process is gone
    paused.join(PATIENCE_S)
    assert not paused.is_alive() and not d._bg_unreaped and not d._bg_worker_reserved


def test_cancelled_unfinished_encoding_blocks_worker_launch_and_wake(monkeypatch):
    d, _ = scheduler_daemon(monkeypatch)
    launches = []

    def launch():
        launches.append(d._encode_turn_seq)
        d.media_job = (Future(),)
        return True

    d._start_media = launch
    d.encoding.cancelled.set()
    d._start_worker()
    assert not launches and not d._bg_worker_reserved
    d.encoding.over.set()
    d._start_worker()
    assert launches == [0] and d._bg_worker_reserved
    d.media_job = None
    d._release_worker()
    assert not d._bg_worker_reserved and not d._bg_worker_wanted


def test_discovery_and_post_launch_exceptions_rollback_or_keep_unreaped(monkeypatch):
    d, active = scheduler_daemon(monkeypatch)
    d._encode_paused = d._bg_worker_wanted = True
    d._media_task = lambda seen: (_ for _ in ()).throw(RuntimeError("discovery failed"))
    with pytest.raises(RuntimeError, match="discovery failed"):
        d._start_worker()
    assert not d._bg_worker_reserved and not d._bg_worker_wanted and not d._bg_unreaped
    before = d._encode_turn_seq
    encoding_checkpoint(d)
    assert d._encode_turn_seq == before + 1 and not d._encode_paused

    d._media_task = lambda seen: object()
    d._encode_paused = d._bg_worker_wanted = True
    d._last_worker_encode_seq = d._encode_turn_seq - 1

    def fail_after_launch():
        active.append(4242)
        raise MemoryError("post-launch bookkeeping")

    d._start_media = fail_after_launch
    with pytest.raises(MemoryError, match="post-launch bookkeeping"):
        d._start_worker()
    assert d._bg_unreaped and d._bg_worker_reserved
    paused = encoding_checkpoint(d, wait=False)
    paused.join(0.1)
    assert paused.is_alive()
    active.clear()
    d._media_task = lambda seen: None
    d._start_worker()
    paused.join(PATIENCE_S)
    assert not paused.is_alive() and not d._bg_unreaped and not d._bg_worker_reserved


def test_slot_occupied_before_pid_preserves_rollback_exclusion(monkeypatch):
    d, _ = scheduler_daemon(monkeypatch)
    supervisor = worker_sup.WorkerSupervisor()
    entered, finish = threading.Event(), threading.Event()

    def before_pid(run, module, data, deadline):
        entered.set()
        assert finish.wait(PATIENCE_S)
        return WorkerResult(False, "start_failed")

    monkeypatch.setattr(supervisor, "_execute", before_pid)
    d._worker_sup = supervisor
    d._encode_paused = d._bg_worker_wanted = True
    d._last_worker_encode_seq = d._encode_turn_seq - 1
    submitted = []

    def fail_after_submission():
        submitted.append(supervisor.try_start("not_started", {}))
        assert supervisor.is_slot_occupied() and supervisor.active_worker_pid() is None
        raise MemoryError("post-submission bookkeeping")

    d._start_media = fail_after_submission
    with pytest.raises(MemoryError, match="post-submission bookkeeping"):
        d._start_worker()
    assert entered.wait(PATIENCE_S)
    assert d._bg_unreaped and d._bg_worker_reserved
    paused = encoding_checkpoint(d, wait=False)
    paused.join(0.1)
    assert paused.is_alive()
    finish.set()
    until(lambda: not supervisor.is_slot_occupied(), "the supervisor releases its slot")
    assert submitted[0].done()
    d._media_task = lambda seen: None
    d._start_worker()
    paused.join(PATIENCE_S)
    assert not paused.is_alive() and not d._bg_unreaped and not d._bg_worker_reserved


def test_unreaped_process_blocks_warm_advance_and_encode(monkeypatch):
    d, active = scheduler_daemon(monkeypatch)
    active.append(4242)
    d._bg_unreaped = True
    d.encoding = None
    d.warm_due = True
    d.encoder = SimpleNamespace(_sess=None)
    d._warm_up()
    assert d.warm_due and d.warming is None
    d.target, d.encode_after = object(), 0.0
    d._advance_encoding()
    assert d.encoding is None

    job = SimpleNamespace(target=object(), over=threading.Event())
    d.encoding = job
    checks, constructions = [], []

    def checkpoint(received):
        checks.append((received, d._bg_unreaped))
        raise InterruptedError("contained")

    monkeypatch.setattr(d, "_go_on", checkpoint)
    monkeypatch.setattr(embed, "make_living_onnx_encoder",
                        lambda *args, **kwargs: constructions.append(args) or HashingEncoder(dim=64))
    d._encode(job)
    assert checks == [(job, True)] and not constructions and job.over.is_set()


def test_paused_encoding_wakes_the_writer_once_per_worker_reservation(monkeypatch):
    d, _ = scheduler_daemon(monkeypatch)
    d._bg_worker_wanted = d._bg_worker_reserved = True
    d._encode_turn_seq = d._last_worker_encode_seq = 1
    d.media_job = (Future(),)
    paused = encoding_checkpoint(d, wait=False)
    until(lambda: d.wake.count == 1, "the paused encoder acknowledges the reservation")
    time.sleep(0.35)  # longer than the old 100 ms polling loop
    assert d.wake.count == 1 and paused.is_alive() and d._encode_turn_seq == 1
    d.media_job = None
    d._release_worker()
    paused.join(PATIENCE_S)
    assert not paused.is_alive() and d.wake.count == 1 and d._encode_turn_seq == 2


def test_scoring_worker_memory_refusal_defers_without_a_launch(shop, worker, monkeypatch):
    called, launches = [], []
    monkeypatch.setattr(ram_guard, "admit_process_tree_rss", lambda size, label, **kwargs: (
        called.append(label), (_ for _ in ()).throw(RuntimeError("tree ceiling")))[1])
    monkeypatch.setattr(daemon_module.WorkerSupervisor, "try_start",
                        lambda *args, **kwargs: launches.append(args))
    with running(shop) as d:
        indexed(d)
        until(lambda: "scoring worker" in called, "scoring admission is checked")
        assert not launches and d.job is None and not d._bg_worker_reserved and not d._bg_worker_wanted


def test_media_worker_memory_refusal_defers_without_a_launch(tmp_path, monkeypatch):
    d = Daemon.__new__(Daemon)
    source = daemon_module.MediaSource("image.png", 1, "a" * 64, 1, "image")
    seen = SimpleNamespace(generation="g", media_census=SimpleNamespace(media_rev=1),
                           media_obs=SimpleNamespace(policy_digest="p"))
    d.bundle, d.root, d.media_job, d.read_only = seen, tmp_path, None, False
    d._media_task, launches = lambda bundle: (source, None), []
    d._worker_sup = SimpleNamespace(active_worker_pid=lambda: None, try_start=lambda *args: launches.append(args))
    monkeypatch.setattr(ram_guard, "admit_process_tree_rss", lambda *args, **kwargs: (_ for _ in ()).throw(
        RuntimeError("tree ceiling")))
    assert d._start_media() is False and not launches and d.media_job is None

def test_without_enough_memory_words_go_on_answering(shop, onnx, monkeypatch):
    admit = ram_guard.admit_host_ram_allocation

    def refuse(size, what, *args, **more):
        if what == "encoding passages":
            raise RuntimeError("not enough free memory")
        return admit(size, what, *args, **more)

    monkeypatch.setattr(ram_guard, "admit_host_ram_allocation", refuse)
    onnx.go.set()
    with running(shop) as daemon:
        until(lambda: "not enough free memory" in daemon.watch_state().get("detail", ""), "it says why it waits")
        assert daemon.bundle.encoder_mode == "hash" and ask(daemon, "atlas_map", query="refund")["hits"] and onnx.saved == ["hash-v2"]
        put(shop, {"policy.md": "# Refund policy\n\nWithin sixty days.\n"})
        until(lambda: "sixty" in repr(daemon.bundle.previews), "edits are followed")


class Clock:
    """In place of the module `time` of the daemon: `skew` is added to the real monotonic clock."""

    def __init__(self):
        self.skew = 0.0

    def monotonic(self):
        return time.monotonic() + self.skew

    def __getattr__(self, name):
        return getattr(time, name)


WAITS = (5.0, 15.0, 60.0, 300.0, 300.0)


def rested(monkeypatch, clock):
    """How long each rest for want of memory is, as they begin: `(which, seconds)`."""
    seen, failed = [], daemon_module._MemoryRest.failed

    def failing(rest):
        began = clock.monotonic()
        failed(rest)
        seen.append((rest, round(rest.until - began, 1)))

    monkeypatch.setattr(daemon_module._MemoryRest, "failed", failing)
    return seen


def diagnosis(root):
    raw = (root / ".atlas" / "daemon_diag.json").read_bytes()
    assert len(raw) <= 16_384
    return json.loads(raw)


def test_a_writer_without_memory_rests_ever_longer_and_still_answers(shop, monkeypatch):
    monkeypatch.setattr(daemon_module, "time", clock := Clock())
    seen, tick, broken, ticks = rested(monkeypatch, clock), Daemon._tick, threading.Event(), []

    def ticking(self, full):
        ticks.append(clock.monotonic())
        if broken.is_set():
            raise MemoryError("Unable to allocate 3.2 GiB \U0001f680" + "\U0001f680" * 5000)
        return tick(self, full)

    monkeypatch.setattr(Daemon, "_tick", ticking)
    with running(shop, "--encoder", "hash") as daemon:
        served = indexed(daemon)
        broken.set()
        for n, wait in enumerate(WAITS, 1):
            until(lambda: len(seen) == n and daemon.writer_memory.until > clock.monotonic() and daemon.wake.set() is None, "it failed")
            assert seen[-1] == (daemon.writer_memory, wait)
            until((shop / ".atlas/daemon_diag.json").exists, "it is noted")
            count = len(ticks)
            for _ in range(200):
                daemon.wake.set()
            daemon.suspect("policy.md")
            assert ask(daemon, "atlas_map", query="refund")["hits"] and daemon.bundle is served  # what is there is still served
            time.sleep(0.05)
            clock.skew += wait - 2.0
            daemon.wake.set()
            time.sleep(0.05)
            assert len(ticks) == count, "a rest was cut short"
            if n == len(WAITS):
                broken.clear()
            clock.skew += 2.0
            daemon.wake.set()  # only so that the changed clock is looked at
            until(lambda: len(ticks) > count, "it tries again")
            assert daemon.state != "blocked" or daemon.detail == "Unable to allocate 3.2 GiB"
        until(lambda: daemon.state == "watching" and daemon.writer_memory.failures == 0, "it has recovered")
        kept = diagnosis(shop)
        assert kept["exception"] == "MemoryError" and kept["message"] == "Unable to allocate 3.2 GiB" and kept["rss_bytes"] > 0
        assert kept["available_physical_bytes"] > 0 and time.strptime(kept["utc"], daemon_module.UTC) and "Traceback" not in json.dumps(kept)
        broken.set()
        until(lambda: daemon.wake.set() or len(seen) == len(WAITS) + 1, "it fails anew")
        assert seen[-1][1] == WAITS[0]


def test_stopping_does_not_wait_for_a_rest_and_nothing_measured_or_written_is_needed(shop, monkeypatch):
    tick, broken = Daemon._tick, threading.Event()

    def ticking(self, full):
        if broken.is_set():
            raise MemoryError
        return tick(self, full)

    monkeypatch.setattr(Daemon, "_tick", ticking)
    with running(shop, "--encoder", "hash") as daemon:
        indexed(daemon)
        monkeypatch.setattr(daemon_module, "_own_rss", lambda: 1 / 0)
        monkeypatch.setattr(ram_guard, "_host_ram_bytes", lambda: 1 / 0)
        broken.set()
        until(lambda: (shop / ".atlas/daemon_diag.json").exists(), "it is noted")
        assert daemon.detail == "MemoryError" and daemon.writer_memory.until - time.monotonic() > 1
        kept = diagnosis(shop)
        assert {k: v for k, v in kept.items() if k not in (
            "utc", "schema", "tree_rss_bytes", "children_rss_bytes", "process_count")} == {
            "phase": "writer", "exception": "MemoryError", "message": "", "rss_bytes": None, "available_physical_bytes": None}
        assert kept["tree_rss_bytes"] >= kept["children_rss_bytes"] >= 0 and kept["process_count"] >= 1
        began = time.monotonic()
    assert time.monotonic() - began < 4
    monkeypatch.setattr(daemon_module, "_write_private", lambda path, doc: 1 / 0)
    rest, daemon = daemon_module._MemoryRest(), SimpleNamespace(index=shop / ".atlas")
    before = (shop / ".atlas/daemon_diag.json").read_bytes()
    Daemon._no_memory(daemon, rest, "writer", MemoryError("again"))
    assert rest.failures == 1 and (shop / ".atlas/daemon_diag.json").read_bytes() == before


@pytest.mark.parametrize("fails", ["sanitizer", "message", "traceback", "settling", "note"])
def test_a_writer_that_has_no_memory_even_for_telling_rests_and_lives_on(shop, monkeypatch, fails):
    class Mute(MemoryError):
        def __str__(self):
            raise MemoryError("no room for a message")

    def broken_too(*_args, **_kwargs):
        raise MemoryError("no room either")

    monkeypatch.setattr(daemon_module, "time", clock := Clock())
    seen, tick, settle, broken, ticks = rested(monkeypatch, clock), Daemon._tick, Daemon._settle, threading.Event(), []

    def ticking(self, full):
        ticks.append(full)
        if broken.is_set():
            raise Mute if fails == "message" else MemoryError("Unable to allocate 3.2 GiB")
        return tick(self, full)

    def settling(self, why=""):
        if fails == "settling" and why == "maintenance_failed":
            broken_too()
        settle(self, why)

    monkeypatch.setattr(Daemon, "_tick", ticking)
    monkeypatch.setattr(Daemon, "_settle", settling)
    with running(shop, "--encoder", "hash") as daemon:
        served = indexed(daemon)
        with monkeypatch.context() as short:
            if fails == "sanitizer":
                short.setattr(daemon_module, "_MEMORY_MESSAGE", SimpleNamespace(search=broken_too))
            elif fails == "traceback":
                short.setattr(daemon_module.traceback, "print_exception", broken_too)
            elif fails == "note":
                for name in ("_write_private", "_own_rss"):
                    short.setattr(daemon_module, name, broken_too)
            broken.set()
            for n, wait in enumerate(WAITS[:3], 1):
                until(lambda: daemon.wake.set() or len(seen) == n, "it failed, and rests")
                assert seen[-1] == (daemon.writer_memory, wait) and daemon.writer_memory.failures == n
                assert daemon.detail == ("memory error" if fails in ("sanitizer", "message") else "Unable to allocate 3.2 GiB")
                assert ask(daemon, "atlas_map", query="refund")["hits"] and daemon.bundle is served
                if n == 3:
                    if fails != "note":
                        until(lambda: diagnosis(shop)["phase"] == "writer", "it is noted")
                        assert diagnosis(shop)["message"] == daemon.detail
                    broken.clear()
                clock.skew += wait
        until(lambda: daemon.wake.set() or (daemon.state == "watching" and daemon.writer_memory.failures == 0), "the writer lives and has recovered")
        put(shop, {"notes.md": "# Notes\n\nRewritten.\n"})
        until(lambda: daemon.wake.set() or "Rewritten" in repr(daemon.bundle.previews), "an edit is followed")


def test_what_is_told_of_a_failure_never_fails():
    class Mute(MemoryError):
        def __str__(self):
            raise MemoryError

    class MuteToo(Mute, OSError):
        pass

    assert daemon_module._told(Mute()) == daemon_module._memory_message(Mute()) == daemon_module._told(MuteToo()) == "memory error"


def test_the_message_of_the_real_guard_is_kept_also_when_less_than_nothing_would_be_free(monkeypatch):
    monkeypatch.setattr(ram_guard, "_host_ram_bytes", lambda: (16 * 2**30, 2 * 2**30))
    for size, free in ((3, "-1.00"), (1, "1.00")):
        with pytest.raises(RuntimeError) as refused:
            ram_guard.admit_host_ram_allocation(size * 2**30, "indexing CORPUS-SENTINEL")
        told = daemon_module._told(MemoryError(str(refused.value)))
        assert told.startswith(f"projected free host RAM {free} GiB < ") and told.endswith(" GiB reserve")


def test_encoding_without_memory_rests_by_itself_and_starts_over_after_success(shop, onnx, monkeypatch):
    monkeypatch.setattr(daemon_module, "time", clock := Clock())
    seen, begun, short, build = rested(monkeypatch, clock), [], threading.Event(), Daemon._encode
    short.set()

    def encoding(self, job):
        begun.append(clock.monotonic())
        if short.is_set():
            job.error = MemoryError("Unable to allocate 1.50 GiB for an array with shape (4096, 384) and data type float32")
            job.over.set()
            self.wake.set()
        else:
            build(self, job)

    monkeypatch.setattr(Daemon, "_encode", encoding)
    onnx.go.set()
    with running(shop) as daemon:
        for n, wait in enumerate(WAITS, 1):
            until(lambda: len(seen) == n and daemon.encoding is None and daemon.encode_after == daemon.encoding_memory.until, "it failed")
            assert seen[-1] == (daemon.encoding_memory, wait) and daemon.writer_memory.failures == 0
            until(lambda: "has to wait: Unable to allocate 1.50 GiB" in daemon.watch_state().get("detail", ""), "it is told between two checks")
            assert diagnosis(shop)["phase"] == "encoding"
            assert daemon.encode_wait == daemon_module.RETRY_ENCODING_S[0]  # the ordinary schedule is left as it is
            clock.skew += wait - 2.0
            for _ in range(20):
                daemon.wake.set()
                time.sleep(0.005)
            assert len(begun) == n and daemon.bundle.encoder_mode == "hash", "a rest was cut short"
            if n == 1:  # an edit is followed meanwhile
                put(shop, {"notes.md": "# Notes\n\nRewritten.\n"})
                until(lambda: "Rewritten" in repr(daemon.bundle.previews), "an edit is followed")
            if n == len(WAITS):
                short.clear()
            clock.skew += 2.0
            until(lambda: daemon.wake.set() or len(begun) > n, "it is begun again")
        by_meaning(daemon)
        assert daemon.encoding_memory.failures == 0 and diagnosis(shop)["message"].endswith("(4096, 384) and data type float32")


def test_encoding_that_finds_no_memory_for_its_thread_leaves_nothing_behind(shop, onnx, monkeypatch):
    monkeypatch.setattr(daemon_module, "time", clock := Clock())
    seen, short, tried, start = rested(monkeypatch, clock), threading.Event(), [], threading.Thread.start
    short.set()

    def starting(thread):
        if thread.name == "atlas-encode":
            tried.append(thread)
            if short.is_set():
                raise MemoryError("can't allocate lock")
        start(thread)

    monkeypatch.setattr(threading.Thread, "start", starting)
    onnx.go.set()
    with running(shop) as daemon:
        for n, wait in enumerate(WAITS[:3], 1):
            until(lambda: len(seen) == n and "has to wait" in daemon.encode_note and daemon.encode_after == daemon.encoding_memory.until, "it failed")
            assert daemon.encoding is None and len(tried) == n and seen[-1] == (daemon.encoding_memory, wait) and daemon.writer_memory.failures == 0
            until(lambda: daemon.watch_state().get("detail") == "ready (lexical); the ONNX index has to wait: can't allocate lock", "it is told")
            assert (kept := diagnosis(shop))["phase"] == "encoding" and kept["message"] == "can't allocate lock"
            assert ask(daemon, "atlas_map", query="refund")["hits"] and daemon.bundle.encoder_mode == "hash"
            if n == 3:
                short.clear()
            clock.skew += wait
            daemon.wake.set()
        by_meaning(daemon)  # the next try succeeds
        assert len(tried) == 4 and daemon.encoding_memory.failures == 0


def test_stopping_after_encoding_found_no_memory_for_its_thread_does_not_wait_for_it(shop, onnx, monkeypatch):
    start = threading.Thread.start

    def starting(thread):
        if thread.name == "atlas-encode":
            raise MemoryError
        start(thread)

    monkeypatch.setattr(threading.Thread, "start", starting)
    with running(shop) as daemon:
        until(lambda: daemon.encoding_memory.failures and (shop / ".atlas/daemon_diag.json").exists(), "it failed")
        assert daemon.encoding is None
        began = time.monotonic()
    assert time.monotonic() - began < 4


@pytest.mark.parametrize("message, kept", [
    ("CORPUS-SENTINEL the harbour master earns 90 000", ""), ("cannot read 'CORPUS-SENTINEL' in C:\\Users\\kim\\CORPUS-SENTINEL.md", ""),
    ("Traceback (most recent call last):\n  File \"/home/CORPUS-SENTINEL.py\", line 1\nMemoryError: Unable to allocate 1.0 GiB", ""),
    ("Unable to allocate 2.50 GiB\nTraceback (most recent call last):\n  CORPUS-SENTINEL", "Unable to allocate 2.50 GiB"),
    ("CORPUS-SENTINEL: Unable to allocate 2.50 GiB for an array with shape (3, 4) and data type CORPUS-SENTINEL", "Unable to allocate 2.50 GiB"),
    ("Unable to allocate 2.50 GiB for an array with shape (4111111111111111, 3) and data type float32", None),
    ("projected free host RAM 0.41 GiB < 1.00 GiB reserve before indexing CORPUS-SENTINEL; refusing (fail-closed)", "projected free host RAM 0.41 GiB < 1.00 GiB reserve"),
    ("projected free host RAM -3.27 GiB < 2.00 GiB reserve before CORPUS-SENTINEL", "projected free host RAM -3.27 GiB < 2.00 GiB reserve"),
    ("bad allocation", "bad allocation"), ("password=CORPUS-SENTINEL", ""), ("", ""),
])
def test_what_is_noted_of_a_failure_has_no_text_of_the_folder_and_no_traceback(shop, message, kept):
    (shop / ".atlas").mkdir(exist_ok=True)
    Daemon._no_memory(SimpleNamespace(index=shop / ".atlas"), daemon_module._MemoryRest(), "writer", MemoryError(message))
    noted, told = diagnosis(shop), daemon_module._told(MemoryError(message))
    for text in (json.dumps(noted), told):
        assert not re.search(r"SENTINEL|Traceback|Users|home|harbour|1111", text)
    assert len(noted["message"]) <= 200 and "\n" not in noted["message"] and noted["exception"] == "MemoryError"
    if kept is not None:
        assert noted["message"] == kept and told == (kept or "MemoryError")


# --- what is kept of files, and what is said of those left out -----------------------------------

def test_a_document_is_extracted_once_for_many_openings_and_again_when_it_changed(shop, onnx, monkeypatch):
    onnx.model.unlink()  # by words only
    put(shop, {"review.pdf": pdf("The first page covers vendors.", "The second page covers invoices.")})
    with running(shop) as daemon:
        first = indexed(daemon)
        extracted, made = extract.extract_pdf, []
        monkeypatch.setattr(extract, "extract_pdf", lambda raw: made.append(1) or extracted(raw))
        pages = lambda b: [make_ptr_id(b.cursor, int(u)) for u in b.pin._generation.source_to_units["review.pdf"]]
        one, two = pages(first)
        assert "vendors" in ask(daemon, "atlas_open", ptr_id=one)["text"] and "invoices" in ask(daemon, "atlas_open", ptr_id=two)["text"]
        assert len(made) == 1 and len(daemon.extracts) == 1
        [(key, kept)] = daemon.extracts._kept.items()  # what is kept is checked as if it had just been read
        daemon.extracts._kept[key] = kept._replace(joined=kept.joined.replace(b"vendors", b"VENDORS"))
        with pytest.raises(mcp_living.ToolError) as refused:
            ask(daemon, "atlas_open", ptr_id=one)
        assert refused.value.payload["error"] == "verification_failed" and "VENDORS" not in repr(refused.value.payload)
        p = first.pin.pointers[int(first.pin._generation.source_to_units["review.pdf"][0])]
        with pytest.raises(extract.SpanVerificationError):  # refused where it is kept, not only by the tool that asked
            daemon.pdf.submit(daemon.derived_part, (shop / "review.pdf").read_bytes(), p, first.generation).result(PATIENCE_S)
        daemon.extracts._kept[key] = kept
        put(shop, {"review.pdf": pdf("The first page covers regions.")})
        with pytest.raises(mcp_living.ToolError):  # also before the edit is indexed
            ask(daemon, "atlas_open", bundle=first, ptr_id=one)
        now = until(lambda: daemon.bundle.generation != first.generation and daemon.bundle, "the edit is served")
        made.clear()
        assert "regions" in ask(daemon, "atlas_open", ptr_id=pages(now)[0])["text"] and len(made) == 1
        daemon.extracts.clear()
        with pytest.raises(extract.SpanVerificationError):  # the old file's bytes, read just before it changed
            put(shop, {})
            daemon.pdf.submit(daemon.derived_part, (shop / "review.pdf").read_bytes(), p, first.generation).result(PATIENCE_S)
        assert len(daemon.extracts) == 0
    assert len(daemon.extracts) == 0 and daemon.extracts.size == 0


def test_the_documents_kept_have_limits():
    kept, text = daemon_module._Extracts(), lambda size: daemon_module._Extract(b"x" * size, (), ())
    kept.put(("huge", "", ""), text(daemon_module.MAX_ONE_EXTRACT + 1))
    assert len(kept) == 0
    for n in range(40):
        kept.put((f"{n}", "", ""), text(10))
    assert len(kept) == daemon_module.MAX_EXTRACTS == 32 and kept.size == 320
    assert kept.get(("7", "", "")) is None and kept.get(("8", "", "")) is not None  # now the one used last
    kept.put(("40", "", ""), text(10))
    assert kept.get(("9", "", "")) is None and kept.get(("8", "", "")) is not None
    for n in range(5):
        kept.put((f"large {n}", "", ""), text(daemon_module.MAX_ONE_EXTRACT))
        assert kept.size <= daemon_module.MAX_EXTRACT_BYTES == 8 * 1024 * 1024
    assert kept.size == sum(e.size for e in kept._kept.values())


def test_files_left_out_are_counted_and_only_harmless_names_are_told(shop):
    put(shop, {".gitignore": "drafts/\n*.log\n", "drafts/a.txt": "a", "drafts/b.txt": "b", "x.log": "x", "y.log": "y",
               "big.csv": b"1,2\n" * 600_000, "credentials.json": b" " * 2_100_000})
    with running(shop, "--encoder", "hash") as daemon:
        told = indexed(daemon).coverage
        assert told["gitignored_files_skipped"] == 3 and told["gitignored_skipped_incomplete"] is True  # a folder counts once
        assert told["oversized_files_skipped"] == 2 and told["oversized_samples"] == ["big.csv"]
        assert "credentials.json" not in json.dumps(told)
        put(shop, {".gitignore": "*.log\n"})
        until(lambda: daemon.bundle.coverage.get("gitignored_files_skipped") == 2, "the new rules are followed")
        assert not daemon.bundle.coverage.get("gitignored_skipped_incomplete")


def test_previews_made_by_older_rules_are_made_again(shop, monkeypatch):
    with monkeypatch.context() as older:
        older.setattr(_open_guard, "GUARD_VERSION", "older")
        older.setattr(_open_guard, "guard_previews", lambda document, units, **_: _open_guard.GuardedPreviews(
            "", ("OUTDATED",) * len(units), "0" * len(units)))
        with running(shop, "--encoder", "hash") as daemon:
            assert set(indexed(daemon).previews.values()) == {"OUTDATED"}
    saved = shop / ".atlas" / daemon_module.PreviewTable.FILENAME
    version = lambda: json.loads(saved.read_bytes())["payload"]["preview_guard_version"]
    assert version() == "older" and b"OUTDATED" in saved.read_bytes()
    with running(shop, "--encoder", "hash") as daemon:
        assert "OUTDATED" not in repr((indexed(daemon).previews, daemon.bundle.scopes)) and daemon.sidecars["previews"] == "guard_mismatch"
        until(lambda: len(daemon.bundle.previews) == len(SHOP), "they are made again")
        assert " ".join(SHOP["policy.md"].split()) in daemon.bundle.previews.values()
    assert version() == _open_guard.GUARD_VERSION and b"OUTDATED" not in saved.read_bytes()


def test_a_large_first_index_answers_before_its_previews_are_made(shop, monkeypatch):
    monkeypatch.setattr(daemon_module, "FIRST_PREVIEW_BYTES", len(SHOP["handbook.md"]))
    quiet, go = Daemon._quiet, threading.Event()
    monkeypatch.setattr(Daemon, "_quiet", lambda self: go.is_set() and quiet(self))
    with running(shop, "--encoder", "hash") as daemon:
        first = indexed(daemon)
        assert len(first.previews) == 1 and "policy.md" in first.scopes
        lengths = {s: first.line_count(s, first.pin.source_obs[s]["content_sha256"]) for s in SHOP}
        assert lengths == {s: t.count("\n") for s, t in SHOP.items()}
        assert len(ask(daemon, "atlas_map", query="refund policy")["hits"]) == 3
        go.set()
        now = until(lambda: len(daemon.bundle.previews) == 3 and daemon.bundle, "quiet time makes the others")
        assert now.generation == first.generation and now.scopes["policy.md"] == "Refund policy"


def test_first_search_previews_deferred_ranked_text_before_quiet(shop, monkeypatch):
    put(shop, {"a-large.txt": "unrelated\n" * 20_000,
               "split.txt": "ordinary preamble before credential\napi_key:\ntr0ub4dor&3x\nordinary ending stays visible\n",
               "z-one.pdf.txt": "recoverable quixotic evidence in a PDF text extraction\n",
               "z-two.html": "<p>recoverable quixotic evidence in markup</p>\n",
               "z-three.md": "recoverable quixotic evidence in a third source\n"})
    monkeypatch.setattr(daemon_module, "FIRST_PREVIEW_BYTES", 0)
    quiet, go = Daemon._quiet, threading.Event()
    monkeypatch.setattr(Daemon, "_quiet", lambda self: go.is_set() and quiet(self))
    with running(shop, "--encoder", "hash") as daemon:
        first = indexed(daemon)
        assert not first.previews and not first.clean_units
        assert {"a-large.txt", "split.txt", "z-one.pdf.txt", "z-two.html", "z-three.md"} <= first.deferred_previews
        args = mcp_living._args({"query": "recoverable quixotic"}, "atlas_map")
        baseline = mcp_living._search(first, args, first.pin._pos_safe_mask)
        sidecars = {str(p.relative_to(shop)): p.read_bytes() for p in (shop / ".atlas").rglob("*")
                    if p.is_file() and p.name != "daemon.lock"}
        with monkeypatch.context() as unreadable:  # without its own RSS the daemon enriches nothing
            unreadable.setattr(ram_guard, "process_rss_bytes", lambda pid=None: None)
            assert daemon_module._own_rss() is None
            plain = ask(daemon, "atlas_map", query="recoverable quixotic")
            assert plain["hits"] and all("preview" not in s for h in plain["hits"] for s in h["spans"])
            assert daemon._map_preview_thread is None
        answer = ask(daemon, "atlas_map", query="recoverable quixotic")
        wanted = {"z-one.pdf.txt", "z-two.html", "z-three.md"}
        chosen = [h for h in answer["hits"] if h["source_id"] in wanted]
        assert {h["source_id"] for h in chosen} == wanted
        assert [(h["source_id"], [s["ptr_id"] for s in h["spans"]]) for h in answer["hits"]] == [
            (h["source_id"], [s["ptr_id"] for s in h["spans"]]) for h in baseline["hits"]]
        for hit in chosen:
            pointer = mcp_living._resolve(first, hit["spans"][0]["ptr_id"])
            raw = chunk._read_scanned_file(shop / pointer.source_id, shop, (daemon.index,), mcp_living.MAX_TEXT_BYTES)
            unit = chunk.RawUnit(pointer.source_id, pointer.source_version, pointer.byte_start, pointer.byte_end,
                                 pointer.sha256, raw[pointer.byte_start:pointer.byte_end].decode("utf-8"),
                                 pointer.line_start, pointer.line_end)
            expected = _open_guard.guard_previews(_open_guard.guard_document(raw, source_id=pointer.source_id), (unit,),
                source_id=pointer.source_id, title_rule=None, preview_chars=daemon_module.PREVIEW_CHARS,
                scope_chars=daemon_module.SCOPE_CHARS).shown[0]
            assert hit["spans"][0]["preview"] == expected and "recoverable quixotic evidence" in expected
        assert mcp_living._excess(answer, mcp_living.MAP_BUDGET, mcp_living.LONGEST_ID) <= 0
        assert daemon.bundle is first and not first.previews and not first.clean_units
        assert sidecars == {str(p.relative_to(shop)): p.read_bytes() for p in (shop / ".atlas").rglob("*")
                            if p.is_file() and p.name != "daemon.lock"}

        pointer = mcp_living._resolve(first, chosen[0]["spans"][0]["ptr_id"])
        second_ptr = mcp_living._resolve(first, chosen[1]["spans"][0]["ptr_id"])
        third_ptr = mcp_living._resolve(first, chosen[2]["spans"][0]["ptr_id"])
        real_read, asking = chunk._read_scanned_file, threading.current_thread()

        class MissingRoot:
            def __truediv__(self, sid):
                return SimpleNamespace(stat=lambda: (_ for _ in ()).throw(FileNotFoundError()))

        suspected, missing_daemon = [], copy.copy(daemon)
        missing_daemon.root, missing_daemon.suspect = MissingRoot(), suspected.append
        assert mcp_living._guarded_raw_previews(missing_daemon, first, [pointer], 100_000) == {}
        assert suspected == [pointer.source_id]

        with monkeypatch.context() as failed:
            failed.setattr(chunk, "_read_scanned_file", lambda *a, **k: (_ for _ in ()).throw(FileNotFoundError()))
            assert mcp_living._guarded_raw_previews(daemon, first, [pointer], 100_000) == {}
        with monkeypatch.context() as changed:
            changed.setattr(chunk, "_read_scanned_file", lambda *a, **k: b"changed")
            assert mcp_living._guarded_raw_previews(daemon, first, [pointer], 100_000) == {}
        with monkeypatch.context() as budget:
            s1_size = (shop / pointer.source_id).stat().st_size
            s2_size = (shop / second_ptr.source_id).stat().st_size
            seen_reads = []
            def fail_first(path, *a, **k):
                if threading.current_thread() is not asking:  # the daemon, told to read that file again
                    return real_read(path, *a, **k)
                seen_reads.append(path.name)
                if path.name == pointer.source_id:
                    return b"x" * s1_size
                return real_read(path, *a, **k)
            budget.setattr(chunk, "_read_scanned_file", fail_first)
            cap = max(s1_size, s2_size)
            assert s1_size + s2_size > cap
            assert mcp_living._guarded_raw_previews(daemon, first, [pointer, second_ptr], cap) == {}
            assert seen_reads == [pointer.source_id]
        for exc in (OSError("post-read revalidation"), ValueError("post-read revalidation")):
            with monkeypatch.context() as indeterminate:
                seen_reads = []
                def fail_after_read(path, *a, **k):
                    if threading.current_thread() is not asking:
                        return real_read(path, *a, **k)
                    seen_reads.append(path.name)
                    if path.name == pointer.source_id:
                        raise exc
                    return real_read(path, *a, **k)
                indeterminate.setattr(chunk, "_read_scanned_file", fail_after_read)
                assert mcp_living._guarded_raw_previews(daemon, first, [pointer, second_ptr], cap) == {}
                assert seen_reads == [pointer.source_id]
        monkeypatch.setattr(chunk, "_read_scanned_file", real_read)

        split_args = mcp_living._args({"query": "ordinary preamble"}, "atlas_map")
        split_hit = mcp_living._search(first, split_args, first.pin._pos_safe_mask)["hits"][0]
        split_ptr = mcp_living._resolve(first, split_hit["spans"][0]["ptr_id"])
        masked = mcp_living._guarded_raw_previews(daemon, first, [split_ptr], 100_000)
        assert masked and "tr0ub4dor" not in masked[split_ptr.unit_id] and "[REDACTED]" in masked[split_ptr.unit_id]
        assert split_ptr.unit_id not in first.clean_units

        selected = [pointer, second_ptr, third_ptr]
        partial = {"hits": [{"source_id": p.source_id, "spans": [{"ptr_id": make_ptr_id(first.cursor, p.unit_id)}]}
                            for p in selected]}
        delayed_reads = []
        with monkeypatch.context() as delayed:
            def delay_second(path, *a, **k):
                if threading.current_thread().name == "atlas-map-previews":
                    delayed_reads.append(path.name)
                    if path.name == second_ptr.source_id:
                        time.sleep(0.25)
                return real_read(path, *a, **k)
            delayed.setattr(chunk, "_read_scanned_file", delay_second)
            delayed.setattr(daemon_module, "MAP_PREVIEW_WAIT_S", 0.1)
            mcp_living._fill_deferred_previews(daemon, first, partial, mcp_living.LONGEST_ID)
            assert "recoverable quixotic evidence" in partial["hits"][0]["spans"][0]["preview"]
            assert all("preview" not in hit["spans"][0] for hit in partial["hits"][1:])
            worker = daemon._map_preview_thread
            assert worker is not None and worker.is_alive()
            until(lambda: not worker.is_alive(), "the delayed source finishes")
            assert delayed_reads == [pointer.source_id, second_ptr.source_id]

        calls = 0
        gate, entered, finishing, finish = (threading.Event() for _ in range(4))
        def slow(*a, **k):
            nonlocal calls
            calls += 1
            entered.set()
            try:
                gate.wait(5)
                return {}
            finally:
                finishing.set()
                finish.wait(5)
        monkeypatch.setattr(mcp_living, "_guarded_raw_previews", slow)
        monkeypatch.setattr(daemon_module, "MAP_PREVIEW_WAIT_S", 0)
        timed = ask(daemon, "atlas_map", query="recoverable quixotic")
        worker = daemon._map_preview_thread
        assert entered.is_set() and worker is not None and worker.is_alive() and calls == 1
        assert all("preview" not in s for h in timed["hits"] for s in h["spans"])
        assert all("preview" not in s for h in ask(daemon, "atlas_map", query="recoverable quixotic")["hits"] for s in h["spans"])
        assert calls == 1
        gate.set()
        until(finishing.is_set, "the worker enters its finally block")
        assert worker.is_alive()
        assert all("preview" not in s for h in ask(daemon, "atlas_map", query="recoverable quixotic")["hits"] for s in h["spans"])
        assert calls == 1
        finish.set()
        until(lambda: not worker.is_alive(), "the timed-out worker actually terminates")
        ask(daemon, "atlas_map", query="recoverable quixotic")
        until(lambda: calls == 2, "a replacement starts after termination")
        replacement = daemon._map_preview_thread
        assert replacement is not worker
        until(lambda: not replacement.is_alive(), "the replacement worker terminates")


def test_excerpts_are_kept_within_bounds_and_the_oldest_go():
    kept, key = daemon_module._Excerpts(), lambda n, sid="a.md": ("c", sid, "d" * 64, n, 0, 9, "e" * 64, "rules", 108)
    for n in range(600):
        kept.put(key(n), "x" * 20)
        assert kept.get(key(0)) == "x" * 20  # asked for again and again, so it stays
    assert len(kept) == 512 and kept.get(key(88)) is None and kept.get(key(89)) and kept.size <= 256 * 1024
    for n in range(100):
        kept.put(key(n, "\u8acb" * 40 + ".md"), "\u20ac" * 5000)
        assert kept.size == sum(len(repr(k).encode()) + len(t.encode()) for k, (t, _) in kept._kept.items()) <= 256 * 1024
    held, size = len(kept), kept.size
    kept.put(key(-1), "x" * 256 * 1024)
    assert (len(kept), kept.size) == (held, size) and 0 < held < 18
    kept.put(key(1, "b.md"), "b")
    kept.forget("\u8acb" * 40 + ".md")
    assert len(kept) == 1 and kept.get(key(1, "b.md")) == "b"
    kept.clear()
    assert (len(kept), kept.size) == (0, 0)


def test_searches_keep_only_excerpts_of_files_without_any_secret(shop, monkeypatch):
    long = "the harbour crane was looked at by two of them in spring,\nand (as told) it was open.\n" * 900
    put(shop, {"clean.md": "quixotic evidence stands here\n", "leaky.md": "quixotic evidence stands here\n" + "calm words\n" * 200 + SECRET + "\n",
               "large.md": "quixotic evidence stands here\n" + long})
    monkeypatch.setattr(daemon_module, "FIRST_PREVIEW_BYTES", 0)
    monkeypatch.setattr(Daemon, "_quiet", lambda self: None)
    with running(shop, "--encoder", "hash") as daemon:
        first, scans, whole = indexed(daemon), [], _open_guard._raw_previews
        monkeypatch.setattr(_open_guard, "_raw_previews", lambda raw, *a, **k: scans.append(k["source_id"]) or whole(raw, *a, **k))
        at = lambda bundle, sid: bundle.pin.pointers[min(map(int, bundle.pin._generation.source_to_units[sid]))]
        look = lambda *sids, bundle=first: mcp_living._guarded_raw_previews(daemon, bundle, [at(bundle, s) for s in sids], 2_000_000)
        names = ("clean.md", "leaky.md", "large.md")
        once = look(*names)
        assert len(once) == 3 and all("quixotic evidence" in t for t in once.values()) and scans == [*names]
        assert [key[1] for key in daemon.excerpts._kept] == ["clean.md"]  # the others have a secret, or were not judged whole
        assert look(*names) == once and scans[3:] == ["leaky.md", "large.md"]
        assert not first.previews and not first.clean_units

        clean, scans[:] = at(first, "clean.md"), []
        monkeypatch.setattr(_open_guard, "GUARD_VERSION", "other rules")  # none of these was made by them
        assert look("clean.md") and scans == ["clean.md"] and len(daemon.excerpts) == 2
        monkeypatch.setattr(_open_guard, "GUARD_VERSION", "open-guard-v3")
        wrong = first._replace(pin=SimpleNamespace(source_obs=first.pin.source_obs))
        assert mcp_living._guarded_raw_previews(daemon, wrong, [dataclasses.replace(clean, sha256="0" * 64)], 2_000_000) == {}

        for made, free in ((_open_guard.GuardedPreviews("", ("x",), "0", True), True), (_open_guard.GuardedPreviews("", ("word",), "0"), True),
                           (_open_guard.GuardedPreviews("", ("[REDACTED]",), "1"), True), (_open_guard.GuardedPreviews("", ("word",), "1"), False)):
            daemon.excerpts.clear()  # it failed; it is not clean; nothing is left of it; not all of the file was judged
            with monkeypatch.context() as judged:
                judged.setattr(_open_guard, "_raw_previews", lambda *a, **k: (made, free))
                assert bool(look("clean.md")) == (made.shown == ("word",)) and len(daemon.excerpts) == 0

        key = ("c", "clean.md")
        daemon.keep_excerpts("an older cursor", {key: "late"})
        assert len(daemon.excerpts) == 0  # a search that ends after the next generation is served
        busy, go = threading.Event(), threading.Event()
        other = threading.Thread(target=lambda: daemon.fence.acquire() and (busy.set(), go.wait(PATIENCE_S), daemon.fence.release()))
        other.start()
        busy.wait(PATIENCE_S)
        assert look("clean.md") and len(daemon.excerpts) == 0  # one is being published: it is given, not kept, and nobody waits
        go.set()
        other.join()

        assert look("clean.md") and len(daemon.excerpts) == 1
        read, told = chunk._read_scanned_file, []
        with monkeypatch.context() as changed:  # the same size, and told apart only by what is in it
            changed.setattr(chunk, "_read_scanned_file", lambda path, *a, **k: read(path, *a, **k).replace(b"stands", b"sleeps"))
            changed.setattr(daemon, "suspect", told.append)
            assert look("clean.md") == {} and told == ["clean.md"] and len(daemon.excerpts) == 0
        assert look("clean.md") and len(daemon.excerpts) == 1
        with monkeypatch.context() as excluded:
            excluded.setattr(chunk, "is_excluded_relpath", lambda *a: True)
            excluded.setattr(daemon, "suspect", told.append)
            assert look("clean.md") == {} and len(daemon.excerpts) == 0

        assert look("clean.md") and len(daemon.excerpts) == 1
        (shop / "clean.md").write_text("quixotic evidence sleeps here\n", "utf-8", newline="\n")
        second = until(lambda: daemon.bundle.cursor != first.cursor and daemon.bundle, "the change is served")
        assert len(daemon.excerpts) == 0
        assert look("clean.md") == {} and len(daemon.excerpts) == 0  # by the older generation
        assert "full refund" in "".join(look("policy.md", bundle=second).values()) and [key[0] for key in daemon.excerpts._kept] == [second.cursor]


@pytest.mark.parametrize("case", ["pdf", "ledger", "budget", "credentials", "cards"])
def test_guarded_numeric_and_code_passages_recover_without_credit(shop, monkeypatch, case):
    def call(daemon, tool, **arguments):
        result = mcp_living.LivingSession(daemon, "one").reply("tools/call", {"name": tool, "arguments": arguments})
        return json.loads(result["content"][0]["text"])

    def first_ptr(bundle, sid):
        uid = min(bundle.pin._generation.source_to_units[sid])
        return make_ptr_id(bundle.cursor, uid)

    from atlas.tests.test_xlsx import book as workbook
    book = lambda rows: workbook({"Sheet": rows})
    key = ("VFWHJ6X", "ZXYG4", "QT7")  # divided between a cell, the one beside it and those below it
    protected = {"pdf": ("4111/11.11.111/1111-13", "4111 1111/1111 1111"),
                 "ledger": ("4111", "1111"),
                 "budget": key}
    if case == "pdf":
        sid = "mixed.pdf"
        raw = pdf("4111/11.11.111/1111-13\n4111 1111/1111 1111\nGeneral Expenses 1,200.00\nFee 2,999.96",
                  "harmless later page")
        useful = ("General Expenses", "2,999.96")
    elif case in {"ledger", "budget"}:
        sid = f"{case}.xlsx"
        if case == "ledger":
            rows = [["Date", "Description", "Currency", "Debit", "Amount"], ["2026-01-03", "Ledger narration 108", "USD", 4111, ""],
                    ["2026-01-04", "General expenses", "USD", "", "108.50"], ["2026-01-05", "Ledger narration 110", "USD", 1111, ""],
                    ["2026-01-06", "Public balance", "USD", "", "250.00"], ["2026-01-07", "Ledger narration 112", "USD", 1111, ""],
                    ["2026-01-08", "Ledger narration 114", "USD", 1111, ""]]
            useful = ("Ledger narration 108", "108.50", "Public balance")
        else:
            rows = [["Rank", "Branch", "Year", "Code", "Application", "Collection", "Receipt", "Status"],
                    [0, "Public branch", 2026, "PUBLIC", key[0], key[1], "ordinary receipt", "open"],
                    *[[i, "Public branch", 2026, "PUBLIC", key[2], "ordinary application", "ordinary receipt", "open"] for i in range(1, 4)]]
            useful = ("Public branch", "ordinary application")
        raw = book(rows)
    elif case == "credentials":
        values = [("password", "hunter2hunter2"), ("token", "sk-proj-Ab3dEf6hIj9kLmN0pQr5tUv8xYz1"),
                  ("key", "-----BEGIN PRIVATE KEY-----\nAb3dEf6hIj9kLmN0pQr5tUv8xYz1"), ("mixed", "Ab3dEf6hIj9kLmN0pQr5tUv8xYz1")]
        files = {f"secret{i}.xlsx": book([["One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight"],
                                          [1, 2, 3, 4, left, right, 7, 8]]) for i, (left, right) in enumerate(values)}
        put(shop, files)
        with running(shop, "--encoder", "hash") as daemon:
            bundle = indexed(daemon)
            for name in files:
                answer = call(daemon, "atlas_open", ptr_id=first_ptr(bundle, name))
                assert answer["error"] == "secret_refused" and "text_excerpt" not in answer and "text" not in answer
        return
    else:
        divided = [[f"ordinary {n}", "public", "row"] for n in range(48)] + [
            ["Card"], ["4111-1111"], ["1111-1111"], ["Public", "ordinary", "row"]]
        assert len(divided) > 50
        blocks_raw = book(divided)
        block_parts = extract.extract_xlsx(blocks_raw).segments
        assert len(block_parts) == 2 and block_parts[0].locator != block_parts[1].locator
        assert b'"Card"' in block_parts[0].utf8_bytes and b"4111-1111" in block_parts[0].utf8_bytes
        assert b"1111-1111" in block_parts[1].utf8_bytes and b"4111-1111" not in block_parts[1].utf8_bytes
        files = {"rows.pdf": pdf("Card 4111 1111\n1111 1111 1111\nharmless words"),
                 "blocks.xlsx": blocks_raw,
                 "numeric row.xlsx": book([["Card", 41111111, 11111111], ["Public", "ordinary", "row"]]),
                 "code row.xlsx": book([["Card", "411111", "111111", "1111"], ["Public", "ordinary", "row"]])}
        put(shop, files)
        with running(shop, "--encoder", "hash") as daemon:
            bundle = indexed(daemon)
            for name in files:
                if name == "blocks.xlsx":
                    all_units = sorted(bundle.pin._generation.source_to_units[name])
                    by_loc = {}
                    for u in all_units:
                        by_loc.setdefault(mcp_living._resolve(bundle, make_ptr_id(bundle.cursor, u)).locator, []).append(u)
                    assert set(by_loc) == {bp.locator for bp in block_parts}
                    units = [max(by_loc[block_parts[0].locator]), min(by_loc[block_parts[1].locator])]
                else:
                    units = [min(bundle.pin._generation.source_to_units[name])]
                for uid in units:
                    answer = call(daemon, "atlas_open", ptr_id=make_ptr_id(bundle.cursor, uid))
                    assert answer.get("error") == "secret_refused" and "text_excerpt" not in answer and "text" not in answer, answer
        return

    put(shop, {sid: raw})
    with running(shop, "--encoder", "hash") as daemon:
        bundle = indexed(daemon)
        ptr = first_ptr(bundle, sid)
        segments = extract.extract_xlsx(raw) if sid.endswith("xlsx") else extract.extract_pdf(raw)
        before = _open_guard.guard_document(raw, source_id=sid, segments=segments.segments).secrets
        assert len(before) == {"pdf": 2, "ledger": 4, "budget": 5}[case]
        assert before == _open_guard._coalesce(before) and all(start < end for start, end in before)
        coaccess = []
        monkeypatch.setattr(daemon, "buffer_coaccess", lambda *a: coaccess.append(a))
        answer = call(daemon, "atlas_open", ptr_id=ptr)
        assert answer.get("status") == "redacted_preview" and answer["verified"] is False and answer["partial"] is True, answer
        assert set(answer) == {"status", "verified", "partial", "ptr_id", "source_id", "gen_cursor", "locator",
                               "redacted_preview", "hint"}
        assert "[REDACTED]" in answer["redacted_preview"] and all(word in answer["redacted_preview"] for word in useful)
        assert not coaccess and daemon.opened("one") == frozenset()
        after = _open_guard.guard_document(raw, source_id=sid, segments=segments.segments).secrets
        assert before == after
        for fragment in protected[case]:
            assert fragment not in answer["redacted_preview"]
        assert call(daemon, "atlas_open", ptr_id=ptr, scope="unit")["error"] == "secret_refused"
        confirmed = call(daemon, "atlas_trace", kind="confirmed", pointers=[ptr])
        assert confirmed["error"] == "secret_refused" and daemon.opened("one") == frozenset() and not coaccess
        if case in {"pdf", "ledger", "budget"}:
            for cap in ((6,) if case == "pdf" else (6, 10, 11)):
                clipped = call(daemon, "atlas_open", ptr_id=ptr, max_chars=cap)
                assert clipped["error"] == "secret_refused" and "redacted_preview" not in clipped, (case, cap, clipped)

        if case == "budget":
            assert call(daemon, "atlas_open", ptr_id=ptr, max_chars=1)["error"] == "secret_refused"
            daemon.extracts.clear()
            with monkeypatch.context() as failed:
                failed.setattr(_open_guard, "workbook_findings", lambda *a, **k: (_ for _ in ()).throw(OSError("forced scan failure")))
                assert call(daemon, "atlas_open", ptr_id=ptr)["error"] == "secret_refused"
            original = daemon.current_bundle
            daemon.current_bundle = lambda timeout=0: bundle
            try:
                put(shop, {sid: book([["Rank", "Branch", "Year", "Code", "Application", "Collection", "Receipt", "Status"],
                                      [1, "Edited branch", 2026, "PUBLIC", "ordinary application", *key]])})
                edited = call(daemon, "atlas_open", ptr_id=ptr)
                assert edited["error"] == "stale_source" and "text_excerpt" not in edited
            finally:
                daemon.current_bundle = original


@pytest.mark.parametrize("case", ["docx", "audio_video", "uninspected_pdf", "secret_opt_in", "pointers",
                                  "pdf_text", "pdf_text_negative", "pdf_media_failure", "pdf_media"])
def test_modality_recovery_returns_a_valid_next_action(shop, monkeypatch, case):
    from atlas import media_worker, visual_open

    def call(daemon, tool, **arguments):
        result = mcp_living.LivingSession(daemon, "one").reply("tools/call", {"name": tool, "arguments": arguments})
        return json.loads(result["content"][0]["text"])

    def text_ptr(bundle, sid):
        return make_ptr_id(bundle.cursor, min(bundle.pin._generation.source_to_units[sid]))

    retry = "Call atlas_map again. Copy the complete ptr_id from hits[].spans[] or media.found[]. Do not construct it from a file path, locator, line range or shortened ID."
    if case == "docx":
        put(shop, {"contract.docx": docx("Quarterly agreement.", "The verified payment clause is sixty days.")})
    elif case == "audio_video":
        put(shop, {"clip.mp4": b"invented video bytes", "talk.wav": b"invented audio bytes"})
    elif case == "uninspected_pdf":
        put(shop, {"page.pdf": pdf("Verified page text with harmless evidence")})
    elif case == "secret_opt_in":
        put(shop, {"page.pdf": pdf("password = hunter2hunter2\nordinary page text")})
    elif case in {"pdf_text", "pdf_media_failure"}:
        put(shop, {"Report.PDF.TXT": "quixotic extracted lantern evidence\n"})
    elif case == "pdf_text_negative":
        put(shop, {"ordinary.pdf.txt": "unrelated extracted words\n", ".env.pdf.txt": "hiddenquixotic credential text\n"})
    elif case == "pdf_media":
        put(shop, {"actual.pdf": pdf("")})

    with running(shop, "--encoder", "hash") as daemon:
        bundle = indexed(daemon)
        if case in {"audio_video", "pdf_media"}:
            wanted = {"clip.mp4", "talk.wav"} if case == "audio_video" else {"actual.pdf"}
            bundle = until(lambda: (b := daemon.bundle) and b.media_census and wanted <= b.media_census.sources.keys() and b,
                           "the media census is published")
        if case == "docx":
            ptr = make_ptr_id(bundle.cursor, max(bundle.pin._generation.source_to_units["contract.docx"]))
            answer = call(daemon, "atlas_open", ptr_id=ptr, verify_semantic=True)
            assert answer["verified"] is True and answer["semantic_verified"] is False
            assert "verified payment clause" in answer["text"]
            assert answer["hint"] == "PDF annotation verification does not apply to DOCX. The returned document text was verified."
            assert call(daemon, "atlas_trace", kind="confirmed", pointers=[ptr])["status"] == "recorded"
        elif case == "audio_video":
            for sid, locator, phrase in (("clip.mp4", "video", "Video rendering is unavailable"),
                                         ("talk.wav", "audio", "Audio rendering is unavailable")):
                ptr = mcp_living._media_ptr(bundle.media_census.sources[sid], locator)
                refused = call(daemon, "atlas_open", ptr_id=ptr, render=True)
                assert refused["error"] == "visual_unsupported_type" and phrase in refused["hint"]
                assert "same ptr_id without render" in refused["hint"]
                opened = call(daemon, "atlas_open", ptr_id=ptr)
                assert "error" not in opened and "observations" in opened and "render=true" not in opened["hint"]
        elif case == "uninspected_pdf":
            ptr = text_ptr(bundle, "page.pdf")
            def uninspected(*a, **k):
                raise visual_open.VisualOpenError("visual_uninspected_pixels")
            monkeypatch.setattr(Daemon, "render_page", uninspected)
            refused = call(daemon, "atlas_open", ptr_id=ptr, render=True)
            assert refused["error"] == "visual_uninspected_pixels" and "same ptr_id without render" in refused["hint"]
            assert "allow_uninspected_visual=true" in refused["hint"]
            opened = call(daemon, "atlas_open", ptr_id=ptr)
            assert opened["verified"] is True and "Verified page text" in opened["text"]
        elif case == "secret_opt_in":
            refused = call(daemon, "atlas_open", ptr_id=text_ptr(bundle, "page.pdf"), render=True,
                           allow_uninspected_visual=True)
            assert refused["error"] == "secret_refused" and "allow_uninspected_visual=true" not in refused.get("hint", "")
        elif case == "pointers":
            inactive = make_ptr_id(bundle.cursor, 1_000_000)
            stale = "p_000000000000_0"
            for ptr in ("not-a-pointer", inactive, "mptr:bad"):
                answer = call(daemon, "atlas_open", ptr_id=ptr)
                assert answer["error"] == "invalid_pointer" and answer["hint"] == retry
            for ptr, error in ((stale, "stale_generation"), ("mptr:" + "0" * 32, "stale_media_pointer")):
                answer = call(daemon, "atlas_open", ptr_id=ptr)
                assert answer["error"] == error and "atlas_map" in answer["hint"]
            ptr = text_ptr(bundle, "policy.md")
            original = daemon.current_bundle
            daemon.current_bundle = lambda timeout=0: bundle
            try:
                put(shop, {"policy.md": "changed source bytes"})
                answer = call(daemon, "atlas_open", ptr_id=ptr)
                assert answer["error"] == "stale_source" and answer["source_id"] == "policy.md"
            finally:
                daemon.current_bundle = original
        elif case in {"pdf_text", "pdf_text_negative", "pdf_media_failure"}:
            if case == "pdf_text":
                answer = call(daemon, "atlas_map", query="quixotic extracted lantern", modality="pdf")
                assert not answer["hits"] and not answer["media"]["found"]
                assert answer["hint"] == 'No PDF pages matched. Matching extracted `.pdf.txt` files exist. Repeat this query with modality="text".'
                assert "Report.PDF.TXT" not in json.dumps(answer)
            elif case == "pdf_media_failure":
                query = "quixotic extracted lantern"
                assert mcp_living._pdf_text_match(bundle, query)
                def failed_media(*a, **k):
                    raise OSError("media lookup failed")
                monkeypatch.setattr(mcp_living, "_media", failed_media)
                answer = call(daemon, "atlas_map", query=query, modality="pdf")
                assert not answer["hits"] and "media" not in answer
                assert "Matching extracted" not in answer.get("hint", "")
            else:
                for query in ("absent phrase", "hiddenquixotic"):
                    answer = call(daemon, "atlas_map", query=query, modality="pdf")
                    assert not answer["hits"] and not answer["media"]["found"]
                    assert "Matching extracted" not in answer.get("hint", "") and ".env.pdf.txt" not in json.dumps(answer)
        else:
            def add_observation():
                current = daemon.bundle
                store = daemon_module._own_copy(current.media_obs)
                store.add(current.media_census, current.media_census.sources["actual.pdf"], modality="pdf_annot_link",
                          locator="pdf:page=0", extractor_spec=media_worker.extractor_spec(),
                          semantic_objects=[{"kind": "annot", "content": "semantic needle annotation"}])
                return daemon._publish_media(current, current.media_census, store)
            daemon._ask(add_observation).result(10)
            answer = call(daemon, "atlas_map", query="semantic needle", modality="pdf")
            assert not answer["hits"] and answer["media"]["found"]
            assert answer["media"]["found"][0]["source_id"] == "actual.pdf"
            assert "Matching extracted" not in answer.get("hint", "")


if __name__ == "__main__":
    measure_scoring_rounds(Path(sys.argv[1]), sys.argv[2])
