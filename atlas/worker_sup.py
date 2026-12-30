"""Runs one heavy job at a time in a short-lived child process, so its native memory goes back to the system.

A job is `python -m <module>` that reads one JSON object from stdin and prints one JSON object to stdout, both bounded.
It has a hard time limit. Every way a job can end, including one that never starts, is a `WorkerResult`; none raises.
A job's slot is freed, and its future resolved, only after its process and everything that process started are gone.
On Windows a worker runs no instruction before it is inside a job object that ends with the supervisor; one that cannot
be put there is ended unrun. Standard library only.
"""
from __future__ import annotations

import contextlib, ctypes, json, math, os, signal, subprocess, sys, threading, time
from concurrent.futures import Future, wait
from pathlib import Path
from typing import Any, Mapping, NamedTuple

from ._moonshine import _local_path, is_network_path

MAX_BYTES, MAX_TIMEOUT_S = 4 * 1024 * 1024, 60.0
POLL_S, TERM_S, REAP_S, STDERR_TAIL = 0.02, 1.0, 10.0, 2000


class WorkerResult(NamedTuple):
    """`status` is `ok`, `worker_error` (the worker answered `"ok": false`), `failed`, `start_failed` (the worker could
    not be started and never ran), `bad_output`, `timeout`, `cancelled`, `containment_error` (the worker was never let
    run), `oversized_input`, `oversized_output`, `invalid_request`, `busy`, `closed` or `unreaped`."""
    ok: bool
    status: str
    payload: dict[str, Any] | None = None
    error: str | None = None
    elapsed_ms: float = 0.0
    # Peak bytes, best effort: committed memory of the process tree on Windows; on POSIX the largest resident size of
    # any child this process has ever waited for, so it can overstate a job.
    peak_hint: int | None = None


class _JobLimits(ctypes.Structure):  # JOBOBJECT_EXTENDED_LIMIT_INFORMATION
    _fields_ = [("PerProcessUserTime", ctypes.c_int64), ("PerJobUserTime", ctypes.c_int64),
                ("LimitFlags", ctypes.c_uint32), ("MinWorkingSet", ctypes.c_size_t), ("MaxWorkingSet", ctypes.c_size_t),
                ("ActiveProcessLimit", ctypes.c_uint32), ("Affinity", ctypes.c_size_t),
                ("PriorityClass", ctypes.c_uint32), ("SchedulingClass", ctypes.c_uint32),
                ("IoCounters", ctypes.c_uint64 * 6), ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemory", ctypes.c_size_t),
                ("PeakJobMemory", ctypes.c_size_t)]


class _JobCounts(ctypes.Structure):  # JOBOBJECT_BASIC_ACCOUNTING_INFORMATION
    _fields_ = [("Times", ctypes.c_int64 * 4), ("PageFaults", ctypes.c_uint32), ("Total", ctypes.c_uint32),
                ("Active", ctypes.c_uint32), ("Terminated", ctypes.c_uint32)]


class _ThreadEntry(ctypes.Structure):  # THREADENTRY32
    _fields_ = [("Size", ctypes.c_uint32), ("Usage", ctypes.c_uint32), ("ThreadID", ctypes.c_uint32),
                ("OwnerProcessID", ctypes.c_uint32), ("BasePri", ctypes.c_int32), ("DeltaPri", ctypes.c_int32),
                ("Flags", ctypes.c_uint32)]


class ContainmentError(OSError):
    """The worker could not be put inside its job object, so it was not run."""


class _WindowsJob:
    """A job object holding the worker and its descendants. Windows ends them all when the handle closes, which also
    covers a supervisor that crashes. Whatever the system refuses is a `ContainmentError`."""
    COUNTS, LIMITS, KILL_ON_CLOSE, SUSPENDED = 1, 9, 0x2000, 0x4  # the last is the creation flag CREATE_SUSPENDED
    SNAP_THREADS, SUSPEND_RESUME, FAILED = 0x4, 0x2, 0xFFFFFFFF

    def __init__(self) -> None:
        self.k32, handle, number = ctypes.WinDLL("kernel32", use_last_error=True), ctypes.c_void_p, ctypes.c_uint32
        for name, result, args in (
                ("CreateJobObjectW", handle, [handle, ctypes.c_wchar_p]), ("CloseHandle", ctypes.c_int, [handle]),
                ("SetInformationJobObject", ctypes.c_int, [handle, ctypes.c_int, handle, number]),
                ("QueryInformationJobObject", ctypes.c_int, [handle, ctypes.c_int, handle, number, handle]),
                ("AssignProcessToJobObject", ctypes.c_int, [handle, handle]),
                ("TerminateJobObject", ctypes.c_int, [handle, number]),
                ("CreateToolhelp32Snapshot", handle, [number, number]), ("Thread32First", ctypes.c_int, [handle, handle]),
                ("Thread32Next", ctypes.c_int, [handle, handle]), ("OpenThread", handle, [number, ctypes.c_int, number]),
                ("ResumeThread", number, [handle])):
            call = getattr(self.k32, name)
            call.restype, call.argtypes = result, args
        self.handle = self._checked("CreateJobObjectW", None, None)
        limits = _JobLimits(LimitFlags=self.KILL_ON_CLOSE)
        try:
            self._checked("SetInformationJobObject", self.handle, self.LIMITS, ctypes.byref(limits), ctypes.sizeof(limits))
        except ContainmentError:
            self.close()
            raise

    def _checked(self, name: str, *args: Any) -> Any:
        if not (result := getattr(self.k32, name)(*args)):
            raise ContainmentError(f"{name} failed with Windows error {ctypes.get_last_error()}")
        return result

    def assign(self, proc: subprocess.Popen) -> None:
        self._checked("AssignProcessToJobObject", self.handle, int(proc._handle))

    def resume(self, proc: subprocess.Popen) -> None:
        """Let a process that was created suspended run. It has one thread, whose handle `Popen` does not keep."""
        snapshot = self.k32.CreateToolhelp32Snapshot(self.SNAP_THREADS, 0)
        if snapshot in (None, ctypes.c_void_p(-1).value):
            raise ContainmentError(f"CreateToolhelp32Snapshot failed with Windows error {ctypes.get_last_error()}")
        found, entry = [], _ThreadEntry(Size=ctypes.sizeof(_ThreadEntry))
        try:
            more = self.k32.Thread32First(snapshot, ctypes.byref(entry))
            while more:
                if entry.OwnerProcessID == proc.pid:
                    found.append(entry.ThreadID)
                more = self.k32.Thread32Next(snapshot, ctypes.byref(entry))
        finally:
            self.k32.CloseHandle(snapshot)
        if len(found) != 1:
            raise ContainmentError(f"the suspended worker has {len(found)} threads instead of one")
        thread = self._checked("OpenThread", self.SUSPEND_RESUME, False, found[0])
        try:
            if (count := self.k32.ResumeThread(thread)) != 1:  # how often it was suspended before the call
                raise ContainmentError("ResumeThread failed" if count == self.FAILED else f"suspend count was {count}")
        finally:
            self.k32.CloseHandle(thread)

    def _query(self, kind: int, into: Any) -> Any:
        done = self.handle and self.k32.QueryInformationJobObject(
            self.handle, kind, ctypes.byref(into), ctypes.sizeof(into), None)
        return into if done else None

    def empty(self) -> bool:
        """Whether every process of the job is known to have ended; a count that cannot be read is not zero."""
        counts = self._query(self.COUNTS, _JobCounts())
        return counts is not None and counts.Active == 0

    def peak(self) -> int | None:
        limits = self._query(self.LIMITS, _JobLimits())
        return limits.PeakJobMemory if limits else None

    def terminate(self) -> None:
        if self.handle:
            self.k32.TerminateJobObject(self.handle, 1)

    def close(self) -> None:
        if self.handle:
            self.k32.CloseHandle(self.handle)
        self.handle = None


class _Tree:
    """The worker process and everything it starts."""

    def __init__(self, module: str, run: "_Run | None" = None):
        self.reaped = True  # no process exists until `Popen` succeeds
        if run is not None:
            run.tree = self
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "PYTHONDONTWRITEBYTECODE": "1"}
        for var in ("ATLAS_NLI_MODEL_DIR", "ATLAS_BGE_ONNX", "ATLAS_STT_MODEL_DIR", "HF_HOME", "HF_HUB_CACHE"):
            if path := env.get(var):
                path = os.path.expanduser(path)  # one on another computer is already whole, and is not even looked at here
                env[var] = path if is_network_path(path) else str(_local_path(path).resolve())
        home = Path(__file__).resolve().parents[1]
        if home.name not in ("site-packages", "dist-packages"):  # a source checkout: `-P` alone would lose it
            env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(home), env.get("PYTHONPATH"))))
        self.job = _WindowsJob() if os.name == "nt" else None  # without one, no process is created at all
        how: dict[str, Any] = {"start_new_session": True} if self.job is None else {
            "creationflags": self.job.SUSPENDED | subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW}
        try:
            # `-P` and a neutral folder: a file in the served corpus can never be imported as a module.
            self.proc = subprocess.Popen([sys.executable, "-B", "-P", "-m", module], stdin=subprocess.PIPE,
                                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, cwd=home.anchor, **how)
            self.reaped = False
        except BaseException:
            if self.job:
                self.job.close()
            raise
        if self.job:
            try:
                self.job.assign(self.proc)
                self.job.resume(self.proc)
            except BaseException:
                self.reap()  # it never ran, so it has no descendants outside the job
                for pipe in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
                    pipe.close()
                raise

    def _signal(self, sig: int) -> None:
        with contextlib.suppress(OSError):  # the group is already gone
            os.killpg(self.proc.pid, sig)

    def reap(self) -> int | None:
        """End whatever still runs and wait until it is gone. Returns the peak memory hint."""
        if os.name != "nt" and self.proc.poll() is None:
            self._signal(signal.SIGTERM)
            with contextlib.suppress(subprocess.TimeoutExpired):
                self.proc.wait(TERM_S)
        while True:  # a process the system has not ended yet keeps the slot, so no second worker can start
            if os.name != "nt":
                self._signal(signal.SIGKILL)
            elif self.job:
                self.job.terminate()
            with contextlib.suppress(OSError):
                self.proc.kill()
            try:
                with contextlib.suppress(subprocess.TimeoutExpired):
                    self.proc.wait(TERM_S)
                    if self.job is None or self.job.empty():
                        break
            except OSError:
                if self.job is None or not self.job.empty():  # POSIX needs a successful wait; Windows has the job count
                    raise
                break
            time.sleep(POLL_S)
        self.reaped = True
        if self.job:
            peak = self.job.peak()
            self.job.close()
            return peak
        import resource
        return resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * (1 if sys.platform == "darwin" else 1024)


class _Run:
    """One job's shared state: whoever ends it early records why, then wakes the thread that owns the process."""

    def __init__(self) -> None:
        self.future: Future[WorkerResult] = Future()
        self.future.set_running_or_notify_cancel()  # `Future.cancel` cannot reach a process; `cancel_and_reap` does
        self.wake, self.reason = threading.Event(), ""
        self.tree: _Tree | None = None
        self.started = False  # whether the worker process was created and let run
        self.gone = False
        self.reap_lock = threading.Lock()

    def end(self, reason: str) -> None:
        self.reason = self.reason or reason
        self.wake.set()


def _no_constant(name: str) -> None:
    raise ValueError(f"{name} is not JSON")


class WorkerSupervisor:
    def __init__(self, *, max_bytes: int = MAX_BYTES):
        if type(max_bytes) is not int or max_bytes < 1:
            raise ValueError("max_bytes must be a positive integer")
        self.max_bytes = min(max_bytes, MAX_BYTES)
        self._slot, self._run, self._closed = threading.Condition(), None, False  # `_run` is the job in the slot

    def is_slot_occupied(self) -> bool:
        with self._slot:
            return self._run is not None

    def active_worker_pid(self) -> int | None:
        """The running child in the slot, if its process has not been reaped."""
        with self._slot:
            run = self._run
            if run is None or run.gone or run.tree is None or run.tree.reaped:
                return None
            proc = run.tree.proc
            return int(proc.pid) if proc.poll() is None else None

    def try_start(self, module: str, request: Mapping[str, Any], *,
                  timeout_s: float = MAX_TIMEOUT_S) -> Future[WorkerResult]:
        """Start a job without waiting. If another job has the slot, the future is already resolved as `busy`."""
        return self._start(module, request, timeout_s, wait_s=0.0)

    def run_job(self, module: str, request: Mapping[str, Any], *, timeout_s: float = MAX_TIMEOUT_S) -> WorkerResult:
        """Wait for the slot, run the job and return its result."""
        future = self._start(module, request, timeout_s, wait_s=MAX_TIMEOUT_S + REAP_S)
        if not wait([future], MAX_TIMEOUT_S + REAP_S).done:
            return WorkerResult(False, "unreaped", error="the system has not ended the worker process yet")
        return future.result()

    def cancel_and_reap(self, *, close: bool = False, wait_s: float = REAP_S) -> bool:
        """End the running job, if any, and wait for its process to be gone. False means it is not gone yet: keep any
        lock that depends on it. `close=True` also refuses every later job, including those waiting for the slot."""
        with self._slot:
            self._closed = self._closed or close
            run = self._run
            self._slot.notify_all()
        if run is None:
            return True
        run.end("cancelled")
        if not wait([run.future], wait_s).done:
            return False
        if run.gone:
            return True
        with run.reap_lock:
            if run.gone:
                return True
            try:
                if run.tree is not None:
                    run.tree.reap()
            except Exception:  # noqa: BLE001 - an unknown process state keeps the slot and its dependent lock
                return False
            run.gone = True
        with self._slot:
            if self._run is run:
                self._run = None
                self._slot.notify_all()
        return True

    def _start(self, module: str, request: Mapping[str, Any], timeout_s: float, wait_s: float) -> Future[WorkerResult]:
        run = _Run()

        def refuse(status: str, error: str) -> Future[WorkerResult]:
            run.future.set_result(WorkerResult(False, status, error=error))
            return run.future

        try:
            limit = min(float(timeout_s), MAX_TIMEOUT_S)
            if not (math.isfinite(limit) and limit > 0):
                return refuse("invalid_request", "timeout_s must be a positive number")
            data = json.dumps(dict(request), allow_nan=False, separators=(",", ":")).encode("ascii")
        except Exception as exc:  # noqa: BLE001 - whatever the caller passed, the publish loop must survive it
            return refuse("invalid_request", f"{type(exc).__name__}: {exc}"[:STDERR_TAIL])
        if len(data) > self.max_bytes:
            return refuse("oversized_input", f"the request is {len(data)} bytes; the limit is {self.max_bytes}")
        with self._slot:
            free = self._slot.wait_for(lambda: self._closed or self._run is None, wait_s)
            if self._closed:
                return refuse("closed", "the supervisor is closed")
            if not free:
                return refuse("busy", "another worker is running")
            self._run = run
            try:
                threading.Thread(target=self._own, args=(run, module, data, limit), daemon=True).start()
            except RuntimeError as exc:  # the system has no thread to give
                self._run = None
                self._slot.notify_all()
                return refuse("start_failed", str(exc))
        return run.future

    def _own(self, run: _Run, module: str, data: bytes, limit: float) -> None:
        start = time.monotonic()
        try:
            result = self._execute(run, module, data, start + limit)
        except ContainmentError as exc:
            result = WorkerResult(False, "containment_error", error=str(exc))
        except Exception as exc:  # noqa: BLE001 - e.g. the process could not be created
            status = "failed" if run.started else "start_failed"
            result = WorkerResult(False, status, error=f"{type(exc).__name__}: {exc}"[:STDERR_TAIL])
        run.gone = run.tree is None or run.tree.reaped
        if not run.gone:
            result = WorkerResult(False, "unreaped", error=result.error or "the worker process was not reaped")
        if run.gone:
            with self._slot:
                self._run = None
                self._slot.notify_all()
        run.future.set_result(result._replace(elapsed_ms=(time.monotonic() - start) * 1000))

    def _execute(self, run: _Run, module: str, data: bytes, deadline: float) -> WorkerResult:
        if run.reason:
            return WorkerResult(False, run.reason)
        tree = _Tree(module, run)
        run.started = True
        proc, out, err = tree.proc, bytearray(), bytearray()

        def feed() -> None:
            with contextlib.suppress(OSError, ValueError):  # the worker ended without reading everything
                with proc.stdin:
                    proc.stdin.write(data)

        def read_out() -> None:
            with contextlib.suppress(OSError, ValueError):
                # One byte past the limit proves that the answer is too large; no more than that is ever held.
                while (room := self.max_bytes + 1 - len(out)) > 0 and (part := proc.stdout.read1(min(65536, room))):
                    out.extend(part)
            if len(out) > self.max_bytes:
                run.end("oversized_output")

        def read_err() -> None:
            with contextlib.suppress(OSError, ValueError):
                while part := proc.stderr.read1(65536):
                    err.extend(part)
                    del err[:-STDERR_TAIL]

        pumps, peak = [], None
        try:
            for target in (feed, read_out, read_err):
                pump = threading.Thread(target=target, daemon=True)
                pump.start()
                pumps.append(pump)
            while proc.poll() is None and not run.wake.wait(POLL_S):
                if time.monotonic() >= deadline:
                    run.end("timeout")
        finally:
            peak = tree.reap()
        for pump in pumps:
            pump.join(TERM_S)
        if any(pump.is_alive() for pump in pumps):  # only a process outside the tree can still hold a pipe
            return WorkerResult(False, run.reason or "failed", error="the worker's pipes did not close", peak_hint=peak)
        proc.stdout.close()
        proc.stderr.close()
        tail = err.decode("utf-8", "replace").strip()
        if run.reason:
            return WorkerResult(False, run.reason, error=tail or None, peak_hint=peak)
        if proc.returncode:
            return WorkerResult(False, "failed", error=f"exit code {proc.returncode}: {tail}", peak_hint=peak)
        try:
            payload = json.loads(out.decode("utf-8"), parse_constant=_no_constant)
        except (ValueError, RecursionError) as exc:
            return WorkerResult(False, "bad_output", error=f"{type(exc).__name__}: {exc}"[:STDERR_TAIL], peak_hint=peak)
        if not isinstance(payload, dict):
            return WorkerResult(False, "bad_output", error="the worker did not print a JSON object", peak_hint=peak)
        if payload.get("ok") is False:
            error = str(payload.get("error") or "")[:STDERR_TAIL]
            return WorkerResult(False, "worker_error", payload, error, peak_hint=peak)
        return WorkerResult(True, "ok", payload, peak_hint=peak)
