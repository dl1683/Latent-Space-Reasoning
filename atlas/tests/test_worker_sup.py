"""The worker supervisor against real child processes: one at a time, bounded, and gone when it says so."""
import builtins
import ctypes
import io
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from atlas import _moonshine, nli_worker, worker_sup
from atlas.nli_worker import MAX_TOKENS, THREADS, aligned_clause_pairs, compute_nli_model_spec, score_clause_pairs, split_clauses
from atlas.worker_sup import WorkerSupervisor

REPO = Path(__file__).resolve().parents[2]
PATIENCE_S = 30.0  # a loaded machine is slow, not wrong
WORKERS = {
    "w_echo": """
        import json, os, sys
        env = {k: os.environ.get(k) for k in ("CUDA_VISIBLE_DEVICES", "PYTHONDONTWRITEBYTECODE")}
        print(json.dumps({"ok": True, "got": json.load(sys.stdin), "env": env}))""",
    # Never reads stdin, never ends, and starts a child of its own that does the same. Both write to disk while alive.
    "w_hang": """
        import os, subprocess, sys, time
        if len(sys.argv) == 1:
            subprocess.Popen([sys.executable, __file__, "child"])
        while True:
            with open(os.path.join(os.path.dirname(__file__), "beat_" + "_".join(["w", *sys.argv[1:]])), "a") as f:
                f.write(".")
            time.sleep(0.02)""",
    "w_flood": """
        import sys, time
        while True:
            sys.stdout.write("x" * 65536)""",
    "w_crash": "raise SystemExit('no such luck')",
    "w_boom": "raise OSError('payload boom')",
    "w_text": "print('not json')",
    "w_refuse": """print('{"ok": false, "error": "bad pairs"}')""",
}


@pytest.fixture
def lab(tmp_path, monkeypatch):
    for name, code in WORKERS.items():
        lines = code.strip("\n").split("\n")
        indent = len(lines[0]) - len(lines[0].lstrip())
        (tmp_path / f"{name}.py").write_text("\n".join(line[indent:] for line in lines), "utf-8")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")  # the supervisor must override it
    return tmp_path


def wait_until(ready):
    deadline = time.monotonic() + PATIENCE_S
    while not ready():
        assert time.monotonic() < deadline, "gave up waiting"
        time.sleep(0.01)


def beats(lab):
    return {p.name: p.stat().st_size for p in lab.glob("beat_*")}


def assert_all_dead(lab):
    before = beats(lab)
    time.sleep(0.4)  # twenty beats
    assert beats(lab) == before


def test_one_worker_at_a_time(lab):
    sup = WorkerSupervisor()
    hung = sup.try_start("w_hang", {})
    assert sup.try_start("w_echo", {}).result(0).status == "busy"

    results = []
    waiting = [threading.Thread(target=lambda n=n: results.append(sup.run_job("w_echo", {"n": n}))) for n in range(2)]
    for thread in waiting:
        thread.start()
    time.sleep(0.2)
    assert results == [] and not hung.done()  # they wait for the slot; they do not start beside the running worker
    assert sup.cancel_and_reap()
    for thread in waiting:
        thread.join(PATIENCE_S)
    assert sorted(r.payload["got"]["n"] for r in results) == [0, 1]
    assert all(r.ok and r.status == "ok" and r.elapsed_ms > 0 and r.peak_hint > 0 for r in results)
    assert results[0].payload["env"] == {"CUDA_VISIBLE_DEVICES": "-1", "PYTHONDONTWRITEBYTECODE": "1"}


def test_timeout_ends_the_worker_and_its_children(lab):
    sup = WorkerSupervisor()
    # Long enough for both processes to start; the request is far larger than a pipe holds and is never read.
    result = sup.run_job("w_hang", {"text": "x" * 1_000_000}, timeout_s=3.0)
    assert (result.ok, result.status, result.payload) == (False, "timeout", None)
    assert 3000 <= result.elapsed_ms < 15000
    assert set(beats(lab)) == {"beat_w", "beat_w_child"}
    assert_all_dead(lab)
    assert sup.run_job("w_echo", {}).ok  # the slot is free again


def test_cancel_stops_a_running_worker_and_close_refuses_later_ones(lab):
    sup = WorkerSupervisor()
    assert sup.cancel_and_reap()  # nothing runs; the next job is unaffected
    job = sup.try_start("w_hang", {})
    wait_until(lambda: len(beats(lab)) == 2)
    start = time.monotonic()
    assert sup.cancel_and_reap(close=True)
    assert time.monotonic() - start < 5.0
    assert job.result(0).status == "cancelled"
    assert_all_dead(lab)
    assert sup.run_job("w_echo", {}).status == sup.try_start("w_echo", {}).result(0).status == "closed"


def test_oversized_payloads_are_refused(lab):
    sup = WorkerSupervisor(max_bytes=100_000)
    assert sup.run_job("w_hang", {"text": "x" * 100_000}).status == "oversized_input"
    assert beats(lab) == {}  # refused before any process started
    result = sup.run_job("w_flood", {}, timeout_s=PATIENCE_S)
    assert (result.ok, result.status, result.payload) == (False, "oversized_output", None)


@pytest.mark.parametrize("module, request_, status, error", [
    ("w_crash", {}, "failed", "no such luck"),
    ("w_boom", {}, "failed", "OSError: payload boom"),  # it ran: what it says does not make it a failed start
    ("w_no_such_module", {}, "failed", "No module named"),
    ("w_text", {}, "bad_output", "JSONDecodeError"),
    ("w_refuse", {}, "worker_error", "bad pairs"),
    ("w_echo", {"x": object()}, "invalid_request", "TypeError"),
    ("w_echo", {"x": float("nan")}, "invalid_request", "ValueError"),
])
def test_every_failure_is_a_result(lab, module, request_, status, error):
    result = WorkerSupervisor().run_job(module, request_)
    assert (result.ok, result.status) == (False, status) and error in result.error


@pytest.mark.parametrize("owner, name, exc", [
    (subprocess, "Popen", BlockingIOError("resource temporarily unavailable")),
    (threading.Thread, "start", RuntimeError("can't start new thread")),
])
def test_a_worker_that_could_not_be_started_says_so_and_frees_the_slot(lab, monkeypatch, owner, name, exc):
    def refuse(*args, **how):
        raise exc

    sup = WorkerSupervisor()
    with monkeypatch.context() as patch:
        patch.setattr(owner, name, refuse)
        result = sup.try_start("w_echo", {}).result(PATIENCE_S)
    assert (result.ok, result.status, result.payload) == (False, "start_failed", None) and str(exc) in result.error
    assert sup._run is None and sup.run_job("w_echo", {}).ok


on_windows = pytest.mark.skipif(os.name != "nt", reason="job objects are a Windows facility")


@on_windows
@pytest.mark.parametrize("refused", ["CreateJobObjectW", "SetInformationJobObject", "AssignProcessToJobObject", "OpenThread"])
def test_a_worker_that_cannot_be_contained_never_runs(lab, monkeypatch, refused):
    checked, started, popen = worker_sup._WindowsJob._checked, [], subprocess.Popen

    def check(self, name, *args):
        if name == refused:
            raise worker_sup.ContainmentError(f"{name} failed")
        return checked(self, name, *args)

    monkeypatch.setattr(worker_sup._WindowsJob, "_checked", check)
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: started.append(popen(*a, **kw)) or started[-1])
    sup = WorkerSupervisor()
    result = sup.run_job("w_hang", {})
    assert (result.ok, result.status, result.payload) == (False, "containment_error", None) and refused in result.error
    assert len(started) == (refused in ("AssignProcessToJobObject", "OpenThread"))
    assert all(p.poll() is not None and p.stdout.closed for p in started)  # ended, not left suspended
    time.sleep(0.3)
    assert beats(lab) == {}  # not one instruction of it ran
    monkeypatch.undo()
    monkeypatch.setenv("PYTHONPATH", str(lab))
    assert sup.run_job("w_echo", {}).ok  # and the slot is free


@on_windows
def test_a_worker_is_inside_its_job_before_it_first_runs(lab, monkeypatch):
    seen, resume = [], worker_sup._WindowsJob.resume

    def spy(self, proc):
        inside = ctypes.c_int()
        self.k32.IsProcessInJob(ctypes.c_void_p(int(proc._handle)), ctypes.c_void_p(self.handle), ctypes.byref(inside))
        time.sleep(0.5)  # long enough for a process that was not suspended to start writing
        seen.append((inside.value, proc.poll(), beats(lab)))
        resume(self, proc)

    monkeypatch.setattr(worker_sup._WindowsJob, "resume", spy)
    sup = WorkerSupervisor()
    job = sup.try_start("w_hang", {})
    wait_until(lambda: len(beats(lab)) == 2)
    assert seen == [(1, None, {})]
    assert sup.cancel_and_reap() and job.result(0).status == "cancelled"
    assert_all_dead(lab)


@on_windows
def test_the_slot_is_kept_until_the_job_is_known_to_be_empty(lab, monkeypatch):
    query, blind = worker_sup._WindowsJob._query, threading.Event()
    blind.set()
    monkeypatch.setattr(worker_sup._WindowsJob, "_query", lambda self, *a: None if blind.is_set() else query(self, *a))
    sup = WorkerSupervisor()
    job = sup.try_start("w_echo", {})
    assert not sup.cancel_and_reap(wait_s=1.0) and not job.done()  # a count that cannot be read is not zero
    assert sup.try_start("w_echo", {}).result(0).status == "busy"
    blind.clear()
    assert sup.cancel_and_reap() and job.done()


@on_windows
def test_a_wait_error_keeps_the_slot_until_the_job_is_empty(lab, monkeypatch):
    sup = WorkerSupervisor()
    job = sup.try_start("w_hang", {})
    wait_until(lambda: len(beats(lab)) == 2)
    try:
        def fail_wait(*_args, **_more):
            raise OSError("wait failed")

        checked = []
        monkeypatch.setattr(subprocess.Popen, "wait", fail_wait)
        monkeypatch.setattr(worker_sup._WindowsJob, "empty", lambda self: checked.append(self) or False)
        assert not sup.cancel_and_reap(wait_s=1.0)
        assert job.result(0).status == "unreaped" and sup._run is not None
        assert checked and sup.try_start("w_echo", {}).result(0).status == "busy"
    finally:
        monkeypatch.undo()
        monkeypatch.setenv("PYTHONPATH", str(lab))
        assert sup.cancel_and_reap()


def test_the_byte_limit_cannot_be_raised_and_no_read_passes_it(lab, monkeypatch):
    assert WorkerSupervisor(max_bytes=64 * 1024 * 1024).max_bytes == WorkerSupervisor().max_bytes == 4 * 1024 * 1024
    for bad in (0, -1, 1.5, True, None):
        with pytest.raises(ValueError):
            WorkerSupervisor(max_bytes=bad)
    held, popen = [], subprocess.Popen

    class Pipe:
        def __init__(self, raw):
            self.raw, self.close = raw, raw.close

        def read1(self, size):
            held.append((size, len(part := self.raw.read1(size))))
            return part

    def start(*args, **kwargs):
        proc = popen(*args, **kwargs)
        proc.stdout = Pipe(proc.stdout)
        return proc

    monkeypatch.setattr(subprocess, "Popen", start)
    assert WorkerSupervisor(max_bytes=100_000).run_job("w_flood", {}, timeout_s=PATIENCE_S).status == "oversized_output"
    assert sum(got for _, got in held) == 100_001  # exactly one byte more than allowed, however much was waiting
    total = 0
    for asked, got in held:
        assert asked <= 100_001 - total
        total += got


CUSTODY = {"generation": ["ab", 3, 1, "0" * 64], "policy_version": "p1"}
PAIRS = [{"edge_id": "clash", "premise": "The office is open today.", "hypothesis": "The office is closed today."},
         {"edge_id": 7, "premise": "A dog runs in the park.", "hypothesis": "An animal is outside."}]


def test_nli_worker_without_a_model_says_unavailable(tmp_path):
    done = subprocess.run([sys.executable, "-B", "-m", "atlas.nli_worker"], cwd=REPO, capture_output=True, timeout=60,
                          input=json.dumps({"custody": CUSTODY, "pairs": PAIRS, "max_pairs": 64}).encode(),
                          env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1", nli_worker.MODEL_DIR_ENV: str(tmp_path)})
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout) == {
        "ok": True, "status": "unavailable", "model_spec": None, "custody": CUSTODY, "results": [],
        "unscored": []}


def test_nli_worker_round_trip_through_the_supervisor():
    sup = WorkerSupervisor()
    result = sup.run_job("atlas.nli_worker", {"custody": CUSTODY, "pairs": PAIRS})
    assert result.ok, result
    answer = result.payload
    assert answer["custody"] == CUSTODY
    if nli_worker.find_model() is None:
        assert (answer["status"], answer["model_spec"], answer["results"]) == ("unavailable", None, [])
    else:
        model = nli_worker.find_model()
        assert answer["status"] == "ok" and answer["model_spec"] == compute_nli_model_spec(model.onnx, model.tokenizer)
        clash, follows = answer["results"]
        assert (clash["edge_id"], follows["edge_id"]) == ("clash", 7)
        assert clash["nli_contra"] > 0.5 and follows["nli_entail"] > 0.5
        assert all(abs(sum(r[k] for k in nli_worker.FIELDS.values()) - 1) < 1e-4 for r in answer["results"])
        long = "The archive is kept in the basement of the north building. " * 12
        passages = [{"edge_id": "late", "premise": long + "The office is open on Sunday.",
                     "hypothesis": "The office is closed on Sunday. " + long}, {"edge_id": "none", "premise": long, "hypothesis": long}]
        answer = sup.run_job("atlas.nli_worker", {"custody": CUSTODY, "pairs": passages, "clauses": True}).payload
        (row,), unscored = answer["results"], answer["unscored"]
        assert row["edge_id"] == "late" and row["nli_contra"] > 0.5 and unscored == ["none"]
        assert passages[0]["premise"][slice(*row["premise_span"])] == "The office is open on Sunday."
    too_many = sup.run_job("atlas.nli_worker", {"custody": CUSTODY, "pairs": PAIRS, "max_pairs": 1})
    assert too_many.status == "worker_error" and "at most 1" in too_many.error


def test_nli_model_is_found_in_the_hub_cache(tmp_path, monkeypatch):
    monkeypatch.delenv(nli_worker.MODEL_DIR_ENV, raising=False)
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    assert nli_worker.find_model() is None
    folder = tmp_path / "models--cross-encoder--nli-deberta-v3-xsmall" / "snapshots" / "rev"
    (folder / "onnx").mkdir(parents=True)
    (folder / "tokenizer.json").write_text("{}")
    (folder / "onnx" / "model.onnx").touch()  # full precision: not what this worker runs
    labels = {"0": "Entailment", "1": "neutral", "2": "contradiction"}
    (folder / "config.json").write_text(json.dumps({"id2label": labels}))
    assert nli_worker.find_model() is None
    (folder / "onnx" / "model_int8.onnx").touch()
    model = nli_worker.find_model()
    assert model.onnx.name == "model_int8.onnx" and model.fields == ("nli_entail", "nli_neutral", "nli_contra")


# --- which model gave a score ---

def model_files(folder, model=b"model", tokenizer=b"{}", labels=("contradiction", "entailment", "neutral")):
    folder.mkdir(exist_ok=True)
    (folder / "model_int8.onnx").write_bytes(model)
    (folder / "tokenizer.json").write_bytes(tokenizer)
    (folder / "config.json").write_text(json.dumps({"id2label": {str(i): name for i, name in enumerate(labels)}}))
    return folder / "model_int8.onnx", folder / "tokenizer.json"


@pytest.fixture
def looked(monkeypatch):
    """`looked(place)` makes every look at a path that holds `place` an error, and returns the list of such looks."""
    def watch(place):
        seen = []

        def guard(where, name):
            real = getattr(where, name)

            def call(at=".", *args, **kwargs):
                if isinstance(at, (str, Path)) and place in str(at):
                    seen.append((name, str(at)))
                    raise AssertionError(f"{name} was asked about {at}")
                return real(at, *args, **kwargs)
            monkeypatch.setattr(where, name, call)

        for where, names in ((os, "stat lstat scandir listdir readlink"), (os.path, "realpath"), (builtins, "open"), (io, "open"),
                             (Path, "glob stat exists is_file is_dir resolve open read_text read_bytes")):
            for name in names.split():
                guard(where, name)
        return seen
    return watch


@pytest.fixture
def hub(tmp_path, monkeypatch):
    """A Hugging Face cache with a model, which nothing names yet. Returns its snapshot."""
    for name in (nli_worker.MODEL_DIR_ENV, "ATLAS_STT_MODEL_DIR", "ATLAS_BGE_ONNX", "HF_HOME", "HF_HUB_CACHE"):
        monkeypatch.delenv(name, raising=False)
    for name in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(name, str(tmp_path / "home"))
    folder = tmp_path / "hub" / "models--cross-encoder--nli-deberta-v3-xsmall" / "snapshots" / "rev"
    folder.parent.mkdir(parents=True)
    model_files(folder)
    return folder


@pytest.mark.parametrize("path", [r"\\server\share\m", "//server/share/m", r"\/server/share/m", r"\\?\UNC\server\share\m", r"\??\UNC\server\share\m"])
def test_a_model_on_another_computer_is_never_looked_at(lab, hub, looked, monkeypatch, path):
    names = nli_worker.MODEL_DIR_ENV, "HF_HUB_CACHE", "HF_HOME", "ATLAS_STT_MODEL_DIR"
    (lab / "w_env.py").write_text(f"import json, os\nprint(json.dumps({{'ok': True, **{{k: os.environ[k] for k in {names}}}}}))")
    seen = looked("server")
    for name in names[:3]:
        with monkeypatch.context() as only:
            only.setenv(name, path)
            assert nli_worker.find_model() is None
            assert nli_worker.answer(json.dumps({"custody": CUSTODY, "pairs": PAIRS}).encode())["status"] == "unavailable"
    for name in names:
        monkeypatch.setenv(name, path)
    done = WorkerSupervisor().run_job("w_env", {})  # the parent hands them on as they are, for the worker to refuse
    assert done.ok and all(done.payload[name] == path for name in names), done
    assert seen == []


@pytest.mark.parametrize("target", [r"\\server\share\m", r"\\?\UNC\server\share\m"])  # the second is how Windows spells it
@pytest.mark.parametrize("name", ["", "../..", "../../..", "onnx", "config.json", "tokenizer.json", "model_int8.onnx"])
def test_a_link_to_another_computer_is_never_followed(hub, looked, monkeypatch, name, target):
    monkeypatch.setenv("HF_HUB_CACHE", str(hub.parents[2]))
    assert nli_worker.find_model().onnx == hub / "model_int8.onnx"
    linked = os.path.abspath(hub / name)
    monkeypatch.setattr(os.path, "islink", lambda at: str(at) == linked)
    seen = looked(linked)
    monkeypatch.setattr(os, "readlink", lambda at: target)
    assert nli_worker.find_model() is None and seen == []


@pytest.mark.skipif(os.name != "nt", reason="only Windows spells the target of a link like this")
def test_a_link_to_another_place_on_this_computer_is_followed(hub, tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_CACHE", str(hub.parents[2]))
    target = tmp_path / "elsewhere"
    resolved = target / hub.relative_to(hub.parents[2])
    resolved.parent.mkdir(parents=True)
    model_files(resolved)
    monkeypatch.setattr(os.path, "islink", lambda at: Path(at) == hub.parents[2])
    monkeypatch.setattr(os, "readlink", lambda at: "\\\\?\\" + str(target))
    assert nli_worker.find_model().onnx == resolved / "model_int8.onnx"


def test_a_mapped_remote_drive_is_refused_before_any_component_access(monkeypatch):
    calls = []
    kernel = SimpleNamespace(GetDriveTypeW=lambda root: calls.append(root) or 4)
    monkeypatch.setattr(_moonshine.os, "name", "nt")
    monkeypatch.setattr(ctypes, "windll", SimpleNamespace(kernel32=kernel), raising=False)
    monkeypatch.setattr(os, "lstat", lambda *args: pytest.fail("a remote component was inspected"))
    monkeypatch.setattr(os.path, "islink", lambda *args: pytest.fail("a remote component was inspected"))
    assert _moonshine._safe_local_path(r"Z:\models\model.onnx") is None
    assert calls == ["Z:\\"]

    kernel.GetDriveTypeW = lambda root: 0  # DRIVE_UNKNOWN alone is not a remote-drive result
    assert not _moonshine._is_remote_drive(r"C:\models\model.onnx")


@pytest.mark.parametrize("target", [OSError("unreadable reparse point"), r"\\server\share\model"])
def test_a_windows_reparse_point_is_read_fail_closed(tmp_path, monkeypatch, target):
    monkeypatch.setattr(_moonshine.os, "name", "nt")
    monkeypatch.setattr(_moonshine, "_is_remote_drive", lambda path: False)
    linked, real_lstat = tmp_path / "junction", os.lstat

    def lstat(at):
        return SimpleNamespace(st_file_attributes=0x400) if Path(at) == linked else real_lstat(at)

    def readlink(at):
        assert Path(at) == linked
        if isinstance(target, OSError):
            raise target
        return target

    monkeypatch.setattr(os, "lstat", lstat)
    monkeypatch.setattr(os.path, "islink", lambda at: False)
    monkeypatch.setattr(os, "readlink", readlink)
    assert _moonshine._safe_local_path(linked / "model.onnx") is None


def test_a_network_link_is_refused_before_dotdot_collapse_or_file_access(tmp_path, monkeypatch):
    raw = tmp_path / "link_to_unc" / ".." / "safe"
    linked = tmp_path / "link_to_unc"
    monkeypatch.setenv(nli_worker.MODEL_DIR_ENV, str(raw))
    monkeypatch.setattr(os.path, "islink", lambda at: Path(at) == linked)
    monkeypatch.setattr(os, "readlink", lambda at: r"\\server\share\model")

    def refuse(*args, **kwargs):
        raise AssertionError("the path was normalized or inspected before the link was refused")

    for where, names in ((os.path, "abspath normpath realpath"), (os, "stat"), (builtins, "open"), (io, "open"),
                         (Path, "glob stat resolve open read_text read_bytes")):
        for name in names.split():
            monkeypatch.setattr(where, name, refuse)
    assert _moonshine._safe_local_path(raw) is None
    assert nli_worker.find_model() is None


def test_model_spec_refuses_a_network_link_before_open(tmp_path, monkeypatch):
    raw = tmp_path / "link_to_unc" / ".." / "safe"
    linked = tmp_path / "link_to_unc"
    monkeypatch.setattr(os.path, "islink", lambda at: Path(at) == linked)
    monkeypatch.setattr(os, "readlink", lambda at: r"\\server\share\model")

    def refuse(*args, **kwargs):
        raise AssertionError("open() was called before the network link was refused")

    monkeypatch.setattr(builtins, "open", refuse)
    monkeypatch.setattr(io, "open", refuse)
    for labels in (None, tuple(nli_worker.FIELDS.values())):
        with pytest.raises(ValueError, match="^network path not allowed$"):
            compute_nli_model_spec(raw, raw, labels=labels)


def test_dotdot_after_a_local_link_applies_to_its_target(tmp_path, monkeypatch):
    raw = tmp_path / "model" / "link" / ".." / "safe"
    linked = tmp_path / "model" / "link"
    target = tmp_path / "elsewhere" / "inner"
    monkeypatch.setattr(os.path, "islink", lambda at: Path(at) == linked)
    monkeypatch.setattr(os, "readlink", lambda at: str(target))
    assert nli_worker._local(raw) == target.parent / "safe"


def test_the_model_spec_covers_everything_that_decides_a_score(tmp_path):
    files = model_files(tmp_path / "m")
    spec = compute_nli_model_spec(*files)
    assert spec == compute_nli_model_spec(*files) == json.loads(json.dumps(spec))
    assert (spec["max_length"], spec["threads"]) == (MAX_TOKENS, THREADS) == (256, 2)
    assert spec["labels"] == {"contradiction": 0, "entailment": 1, "neutral": 2}
    assert spec["enable_cpu_mem_arena"] is spec["enable_mem_pattern"] is False
    stat = files[0].stat()
    model_files(tmp_path / "m", model=b"MODEL")  # other bytes under the same name, size and date
    os.utime(files[0], ns=(stat.st_atime_ns, stat.st_mtime_ns))
    others = [compute_nli_model_spec(*files)]
    for n, more in enumerate(({"tokenizer": b"[]"}, {"labels": ("entailment", "contradiction", "neutral")})):
        others.append(compute_nli_model_spec(*model_files(tmp_path / str(n), **more)))
    others += [compute_nli_model_spec(*model_files(tmp_path / "m"), **more) for more in ({"max_length": 128}, {"threads": 1})]
    assert len({spec["fingerprint"], *(o["fingerprint"] for o in others)}) == 6
    with pytest.raises(ValueError):
        compute_nli_model_spec(*model_files(tmp_path / "bad", labels=("contradiction", "entailment")))
    files[0].unlink()
    with pytest.raises(OSError):
        compute_nli_model_spec(*files)


def test_computing_a_spec_and_choosing_clauses_import_no_runtime(tmp_path):
    model, tokenizer = model_files(tmp_path / "m")
    code = ("import sys\nfrom atlas import nli_worker as n\nn.compute_nli_model_spec(*sys.argv[1:])\n"
            "n.aligned_clause_pairs('The office is open today.', 'The office is closed today.')\n"
            "print([m for m in ('numpy', 'onnxruntime', 'tokenizers', 'torch') if m in sys.modules])")
    done = subprocess.run([sys.executable, "-B", "-c", code, str(model), str(tokenizer)], cwd=REPO, capture_output=True, text=True, timeout=60)
    assert done.stdout.strip() == "[]", done.stderr


# --- which statements are compared ---

def texts(pairs):
    return [(a.text, b.text) for a, b in pairs]


def test_only_statements_become_clauses_and_each_knows_its_place():
    text = ("# Office hours of the main building\n\nThe office is open\non Sunday. Refunds take 30 days; the desk pays them.\n\n"
            "Contact details of the office\n===\n\nThe following rules apply here:\n- Managers approve travel above 500 EUR.\n"
            "```\nthe office is closed in code\n```\nDocument ID: AB-12\nIt measured -5 degrees outside é today.")
    clauses = split_clauses(text)
    assert [c.text for c in clauses] == [
        "The office is open on Sunday.", "Refunds take 30 days;", "the desk pays them.", "Managers approve travel above 500 EUR.",
        "It measured -5 degrees outside é today."]
    assert all(" ".join(text[c.start:c.end].split()) == c.text for c in clauses)


def test_a_statement_with_an_agreeing_counterpart_is_never_cross_paired():
    same = "The small model needs 4 GB of memory on a laptop."
    a = f"{same} The large model needs 24 GB of memory on a server."
    b = f"The large model needs 24 GB of memory on a server, always. {same}"
    assert aligned_clause_pairs(a, b) == []  # each text says the same two things: 4 GB is not held against 24 GB
    assert texts(aligned_clause_pairs(a, b.replace("24", "32"))) == [
        ("The large model needs 24 GB of memory on a server.", "The large model needs 32 GB of memory on a server, always.")]


@pytest.mark.parametrize("a, b", [
    ("The office is open today.", "The office is closed today."), ("Records are kept for 7 years.", "Records are kept for 5 years."),
    ("Staff may take records home.", "Staff may not take records home."), ("Staff can take records home.", "Staff can't take records home.")])
def test_sharing_most_words_is_not_agreeing(a, b):
    assert texts(aligned_clause_pairs(a, b)) == [(a, b)]


HEADER = "Document code   {0}\nDocument title   Site safety advisory {1}\nEffective date   {2}\nOwner   Works department"


@pytest.mark.parametrize("a, b", [
    ("Acme internal use - staff handbook      Page 1/2", "Acme internal use - staff handbook      Page 2/2"),
    ("Acme internal use, staff handbook | Page 1/2", "Acme internal use, staff handbook | Page 2/2"),
    ("Acme internal use - staff handbook      Page 1", "Acme internal use - staff handbook      Page 2"),
    ("The office opens daily at nine.\n\nPage 1 of 5\n", "The shop opens daily at nine.\n\nPage 2 of 5\n"),
    ("Acme internal use, staff handbook - page 1 of 5", "Acme internal use, staff handbook - page 2 of 5"),
    ("Site safety monitoring advisory 003", "Site safety monitoring advisory 033"),
    ("Transaction monitoring advisory 003", "Transaction monitoring advisory 033"),
    ("Site safety advisory 003\n\n" + HEADER.format("A/3", "003", "4 May 2026"),
     "Site safety advisory 033\n\n" + HEADER.format("A/33", "033", "9 June 2025") + "\n                    and all of its sites"),
    ("  " + HEADER.format("ABC/ADV/ONE", "one", "4 May 2026").replace("\n", "\n  ") + "\n  Action     For immediate compliance",  # as a PDF gives it
     "  " + HEADER.format("ABC/ADV/TWO", "two", "9 June 2025").replace("\n", "\n ") + "\n  Action     For immediate compliance"),
    (HEADER.format("ABC/ADV/2026/003", "003", "4 May 2026"), HEADER.format("ABC/ADV/2025/033", "033", "9 June 2025"))])
def test_page_numbers_and_the_names_of_two_documents_are_not_in_dispute(a, b):
    pairs = texts(aligned_clause_pairs(a, b))
    assert not any("Page" in s or "advisory" in s or "handbook" in s for p in pairs for s in p)


def test_footer_masking_consumes_separators_and_preserves_crlf_offsets():
    assert (split_clauses("Acme internal use, staff handbook | Page 1/2")[0].end, len(aligned_clause_pairs("Acme internal use, staff handbook |  Page 1/2", "Acme internal use, staff handbook |  Page 2/2"))) == (33, 0)
    assert split_clauses("The office opens daily at nine.\r\n\r\nPage 1 of 5\r\n") == [nli_worker.Clause(0, 31, "The office opens daily at nine.")]


@pytest.mark.parametrize("line, field", [
    ("Version   1.0", True), ("Effective date   4 May 2026", True), ("Version", True), ("Owner   Retail Operations & Compliance Group", True),
    ("Review cycle   Annual, or on change in applicable regulation", True),
    ("Subject   Process change: Email Update routed through the centralised service desk", True),
    ("Version   3.8 is required for all deployments", False), ("Version   3.8 for all deployments", False),
    ("Version   3.8 IS REQUIRED", False), ("Version   3.8 ARE REQUIRED", False), ("Version   3.8 MUST APPLY", False),
    ("Version   3.8 SHALL APPLY", False), ("Version   3.8 MAY APPLY", False),
    ("Date   of issue must be shown", False), ("Owner   must approve every change", False), ("Version 1.0", False)])
def test_a_field_is_a_label_and_a_value_without_a_verb(line, field):
    assert nli_worker._is_field(line) is field


@pytest.mark.parametrize("a, b", [
    ("The upload limit is 100", "The upload limit is 50"), ("Session timeout is 30 seconds", "Session timeout is 120 seconds"),
    ("The minimum balance is 10000", "The minimum balance is 25000"),
    ("Managers approve travel above 500 EUR", "Managers approve travel above 300 EUR"),
    ("Retain each document 7 years", "Retain each document 5 years"),
    ("Review each policy 12 months after issue", "Review each policy 24 months after issue"),
    ("Under advisory 003 the limit is 100", "Under advisory 033 the limit is 50"),
    ("Staff must follow circular 12 at work.", "Staff must follow circular 14 at work."),
    ("Policy number 10 allows 500 USD", "Policy number 20 allows 100 USD"),
    ("Document code A/1\nRetention is 7 years", "Document code A/2\nRetention is 2 years"),
    ("Document code   A/1\nRetention period   7 years", "Document code   A/2\nRetention period   2 years"),
    ("Document code   A/1\nEffective date   4 May 2026", "Document code   A/1\nEffective date   9 June 2026"),
    ("Requires runtime version 3.8", "Requires runtime version 3.11"),
    ("This specification mandates revision 11", "This specification mandates revision 21"),
    ("All staff must follow policy 12", "All staff must follow policy 14"),
    ("Site contractors observe circular 12", "Site contractors observe circular 14"),
    ("Vendors honour policy 12", "Vendors honour policy 14"),
    ("Document code A/1\nVersion   3.8 is required for all deployments", "Version 3.11 is required for all deployments"),
    ("Document code A/1\nVersion   3.8 is required for all deployments", "Document code A/2\nVersion   3.11 is required for all deployments"),
    ("Document code A/1\nVersion   3.8 required for all deployments", "Document code A/2\nVersion   3.11 required for all deployments"),
    ("Document code A/1\nOwner   Staff receive 5 days", "Document code A/2\nOwner   Staff receive 2 days"),
    ("Staff receive 5 days under policy number 12", "Staff receive 2 days under policy number 14"),
    ("Staff receive 5 days safety training advisory 12", "Staff receive 2 days safety training advisory 14"),
    ("Site 5 safety advisory 12", "Site 2 safety advisory 14"),
    ("Vendors track advisory 12", "Vendors track advisory 14"),
    ("Vendors track safety advisory 12", "Vendors track safety advisory 14"),
    ("Site fire safety advisory 003", "Site food safety advisory 033"),
    ("Document code A/1\nVersion   3.8 IS REQUIRED", "Version 3.11 IS REQUIRED"),
    ("Sign on Page 1/5", "Sign on Page 2/5"),
    ("Sign on  Page 1/5", "Sign on  Page 2/5"),
    ("Sign on\tPage 1/5", "Sign on\tPage 2/5"),
    ("Sign on\nPage 1/5", "Sign on\nPage 2/5"),
    ("Sign on page 1 of 5", "Sign on page 2 of 5")])
def test_a_real_difference_in_a_number_is_still_compared(a, b):
    assert texts(aligned_clause_pairs(a, b)) == [(" ".join(a.split()), " ".join(b.split()))]


def test_a_header_does_not_keep_a_statement_from_being_compared():
    a, b = "Site safety advisory 003", "Site safety advisory 033"
    rule = "The site safety advisory applies for {} years."
    assert texts(aligned_clause_pairs(f"{a}\n\n{rule.format(7)}", f"{b}\n\n{rule.format(2)}")) == [(rule.format(7), rule.format(2))]
    assert texts(aligned_clause_pairs(a, f"{b}\n\n{rule.format(2)}")) == [(a, rule.format(2))]  # not settled by the other header
    a, b = HEADER.format("A/3", "003", "4 May 2026"), HEADER.format("A/33", "033", "9 June 2025")
    assert texts(aligned_clause_pairs(f"{a}\n\n{rule.format(7)}", f"{b}\n\n{rule.format(2)}")) == [(rule.format(7), rule.format(2))]
    assert not aligned_clause_pairs(a, rule.format(2))  # nothing but a header: it states nothing about the subject


def test_clause_pairs_are_about_one_subject_capped_and_the_worst_one_is_reported():
    names = ("invoice", "contract", "passport", "warranty", "payslip", "licence")
    a = "Every page has a number. " + " ".join(f"The {n} archive opens at {i + 1} daily." for i, n in enumerate(names))
    b = "Cats sleep most afternoons. " + " ".join(f"The {n} archive opens at {i + 20} daily." for i, n in enumerate(names))
    asked = []

    def scorer(pairs):
        asked.extend(pairs)
        return [{"nli_contra": 0.9 if "passport" in p else 0.2, "nli_entail": 0.1, "nli_neutral": 0.0, "truncated": False} for p, _ in pairs]

    row = score_clause_pairs(a, b, scorer)
    assert len(asked) == row["clause_pairs"] == nli_worker.MAX_CLAUSE_PAIRS == 4
    assert all(p.split()[1] == h.split()[1] for p, h in asked) and row["nli_contra"] == 0.9
    assert a[slice(*row["premise_span"])] == "The passport archive opens at 3 daily."
    assert b[slice(*row["hypothesis_span"])] == "The passport archive opens at 22 daily."
    assert score_clause_pairs(a, "Cats sleep most afternoons.", scorer) is None and len(asked) == 4


def test_a_request_asks_for_clauses_with_a_boolean():
    ask = lambda **more: nli_worker.answer(json.dumps({"custody": CUSTODY, "pairs": [], **more}).encode())
    assert ask(clauses="yes")["status"] == "invalid_request" and ask(clauses=True)["ok"] and ask()["ok"]
