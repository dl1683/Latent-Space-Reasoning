"""Attempt custody and queue-supervised wall limits for Reader v4."""
from __future__ import annotations

import base64
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import re
import threading
import time

import smoke
from astra.tools import cpu_lock, gpu_queue
from astra.tools.gpu_guard import file_lock

OUT = smoke.DATA / "reader/round3"
LEDGER = OUT / "r3_study_gpu_ledger_v4.json"
DONE = Path(gpu_queue.DONE)
CAP = 3600
LIMITS = {"encode": 600, "qualify": 600, "train": 900, "evaluate": 900}
JOB_FLAG = re.compile(r'--study-job\s+"?([A-Za-z0-9_.-]+)')
READER_COMMAND = re.compile(r'reader[\\/]+r3_\w+\.py')
V4_COMMAND = re.compile(r'reader[\\/]+r3_v4_\w+\.py')
OUTCOME = "ASTRA_QUEUE_OUTCOME"
DEADLINE = "ASTRA_READER_DEADLINE_MONOTONIC"


class Infeasible(RuntimeError):
    """The remaining study budget does not cover another full attempt."""


def atomic_json(path, payload):
    scratch = path.with_suffix(path.suffix + ".writing")
    with scratch.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=1, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(scratch, path)


def seconds(row):
    value = row.get("active_gpu_s")
    if value is None:
        value = row["s"]
    if not math.isfinite(value) or value < 0:
        raise ValueError("Bad queue cost telemetry")
    return value


def queue_identity(cmd):
    """The training review marker is added by the coordinator after manifest review."""
    spec = gpu_queue.parse_line(cmd)
    train = spec["train"]
    if spec["error"]:
        raise ValueError(spec["error"])
    attempt = None if train is None else [train["run_id"], train["attempt"], train["seconds"]]
    return dict(command=spec["run"], attempt=attempt, ram_gb=spec["ram_gb"], par=spec["par"])


def ledger_state(ledger=None, done=None, cap=CAP):
    ledger, done = (LEDGER if ledger is None else Path(ledger)), (DONE if done is None else Path(done))
    jobs = smoke.read_json(ledger)["jobs"] if ledger.exists() else {}
    settled, historical, unmatched = {}, [], []
    if done.exists():
        for line in done.read_text(encoding="utf-8-sig").splitlines():
            if not READER_COMMAND.search(line):
                continue
            row = json.loads(line)
            cmd = row["cmd"]
            if not READER_COMMAND.search(cmd):
                continue
            row["charge"] = seconds(row)
            if not V4_COMMAND.search(cmd):
                historical.append(row)
                continue
            flag = JOB_FLAG.search(cmd)
            job = flag.group(1) if flag else None
            entry = jobs.get(job)
            if (not entry or entry["status"] == "cancelled" or row.get("worker") != "main"
                    or queue_identity(cmd) != entry["identity"]
                    or (entry["status"] == "reserved" and row.get("rc") in (0, None))):
                # A foreign completion charges its elapsed time without releasing this reservation.
                unmatched.append(row)
            elif job in settled:
                # Queue-wide duplicate commands are prohibited. Refuse an ambiguous receipt.
                raise ValueError(f"Ambiguous settlement for {job}")
            else:
                settled[job] = row
    outstanding = {j: e["seconds"] for j, e in jobs.items()
                   if j not in settled and e["status"] != "cancelled"}
    spent = sum(r["charge"] for r in (*historical, *unmatched, *settled.values())) + sum(outstanding.values())
    return dict(cap=cap, spent=spent, remaining=cap-spent, jobs=jobs, outstanding=outstanding,
                settled=settled, legacy=historical, unmatched=unmatched)


def record_reservation(job, kind, limit, command, receipt, inputs, *, batch_epoch,
                       manifest=None, ledger=None, done=None, cap=CAP):
    ledger = LEDGER if ledger is None else Path(ledger)
    if (kind not in LIMITS or not re.fullmatch(r"[A-Za-z0-9_.-]+", job or "")
            or not 0 < limit <= LIMITS[kind] or not re.fullmatch(r"aof \(\d{4}-\d{2}-\d{2}\)", batch_epoch or "")):
        raise ValueError("Invalid study job, deadline or batch epoch")
    identity = queue_identity(command)
    flag = JOB_FLAG.search(identity["command"])
    if (not flag or flag.group(1) != job or identity["par"] or not identity["ram_gb"]
            or (identity["attempt"] is None) != (kind != "train")
            or (identity["attempt"] and identity["attempt"][2] != limit)):
        raise ValueError("Reservation does not identify the exact main-worker attempt")
    path = Path(receipt).resolve()
    with file_lock(ledger.with_suffix(".lock"), timeout=10):
        state = ledger_state(ledger, done, cap)
        if job in state["jobs"]:
            raise ValueError("Job ID already used. Reserve a new ID to retry.")
        if state["spent"] + limit > cap:
            raise Infeasible(f"Study remaining {state['remaining']:.1f} s; {kind} unevaluated (cap)")
        if path.exists():
            raise FileExistsError(path)
        if manifest is not None:
            target, spec = manifest
            smoke.write_json(target, spec)  # output conflicts and write failures consume no study reservation
        entry = dict(kind=kind, seconds=limit, identity=identity, artifact=str(path), inputs=inputs,
                     batch_epoch=batch_epoch, vram_gb=6, status="reserved")
        state["jobs"][job] = entry
        atomic_json(ledger, dict(cap=cap, jobs=state["jobs"]))
    return entry


def cancel(job, *, ledger=None, done=None):
    """Discharge only an unclaimed attempt whose exact command is outside the active queue."""
    ledger = LEDGER if ledger is None else Path(ledger)
    with gpu_queue.authority_lock(), file_lock(ledger.with_suffix(".lock"), timeout=10):
        state = ledger_state(ledger, done)
        entry = state["jobs"][job]
        _, queued = gpu_queue.queue_snapshot()
        if (entry["status"] != "reserved" or job in state["settled"]
                or any(queue_identity(line) == entry["identity"] for line in queued
                       if JOB_FLAG.search(line) and JOB_FLAG.search(line).group(1) == job)
                or any(r is None or queue_identity(r["cmd"]) == entry["identity"] for r in gpu_queue.claim_rows())):
            raise PermissionError("Only an unclaimed attempt outside the active queue can be cancelled")
        entry["status"] = "cancelled"
        atomic_json(ledger, dict(cap=state["cap"], jobs=state["jobs"]))


def main_claim():
    import psutil

    ancestors = {p.pid: p.create_time() for p in psutil.Process().parents()}
    ancestors[os.getpid()] = psutil.Process().create_time()
    rows = [r for r in gpu_queue.claim_rows() if r and r["worker"] == "main"
            and r.get("child_pid") in ancestors and r.get("child_create_time") is not None
            and abs(ancestors[r["child_pid"]] - r["child_create_time"]) < .01]
    if len(rows) != 1:
        raise PermissionError("Expected one live main-worker process claim")
    return rows[0]


def claim_job(job, kind, claim, inputs, *, ledger=None, done=None):
    ledger = LEDGER if ledger is None else Path(ledger)
    with gpu_queue.authority_lock(), file_lock(ledger.with_suffix(".lock"), timeout=10):
        state = ledger_state(ledger, done)
        entry = state["jobs"].get(job)
        snapshot = Path(gpu_queue.QUEUE).read_text(encoding="utf-8-sig").splitlines()
        tags = gpu_queue.active_tags(Path(gpu_queue.BASE) / "ACTIVE_BATCHES.txt")
        epochs = [ep for _, cmd, ep in gpu_queue.authorized_rows(snapshot, tags, with_epoch=True)
                  if cmd == claim["cmd"]]
        if (claim["worker"] != "main" or not entry or entry["status"] != "reserved" or entry["kind"] != kind
                or queue_identity(claim["cmd"]) != entry["identity"] or entry["inputs"] != inputs
                or epochs != [entry["batch_epoch"]]):
            raise PermissionError("Queue claim differs from the unclaimed study reservation")
        entry["status"] = "claimed"
        atomic_json(ledger, dict(cap=state["cap"], jobs=state["jobs"]))
        return entry


def outcome(path, digest):
    return f"ran {Path(path).resolve()} sha256={digest}"


def announce(path):
    Path(os.environ[OUTCOME]).write_text(outcome(path, smoke.digest(path)), encoding="utf-8")


def settled_job(job, kind, path, digest, inputs, *, success=True, ledger=None, done=None):
    state = ledger_state(ledger, done)
    entry, row = state["jobs"].get(job), state["settled"].get(job)
    if (not entry or entry["status"] != "claimed" or entry["kind"] != kind or entry["inputs"] != inputs
            or entry["artifact"] != str(Path(path).resolve()) or not row
            or row.get("outcome") != outcome(path, digest)
            or (success and (row.get("rc") != 0 or row.get("hard_stopped") or row.get("thermal_guard_lost")))):
        raise ValueError(f"No settled {kind} attempt for these inputs and artifact bytes")
    smoke.check_hash(Path(path), digest)
    return row


def worker_deadline(job, kind, inputs):
    claim = main_claim()
    entry = claim_job(job, kind, claim, inputs)
    end = float(os.environ[DEADLINE])
    if not time.monotonic() < end <= time.monotonic() + entry["seconds"]:
        raise TimeoutError("Study deadline expired during startup")
    return end


def memory_used():
    import psutil

    vm = psutil.virtual_memory()
    return vm.total - vm.available


@contextmanager
def self_ram_guard(on_limit=lambda: None):
    stop = threading.Event()

    def monitor():
        while not stop.wait(.5):
            if memory_used() >= 57.5e9:
                cpu_lock.release_cpu_lock()
                os._exit(87)
    guard = threading.Thread(target=monitor, daemon=True)
    guard.start()
    try:
        yield
    finally:
        stop.set()
        guard.join()


def cpu_guard(action, *, peak_bytes=4e9, timed=False):
    """Admit CPU work, taking the shared benchmark lock for timed comparisons."""
    from threadpoolctl import threadpool_limits

    while True:
        if memory_used() + peak_bytes <= 50e9:
            if not timed:
                break
            try:
                if cpu_lock.try_acquire_cpu_lock("atlas-reader-v4", reap_stale=False, timeout=2):
                    break
            except TimeoutError:
                pass
        print("Waiting for CPU RAM admission" + (" and benchmark lock" if timed else ""), flush=True)
        time.sleep(5)
    release = cpu_lock.release_cpu_lock if timed else lambda: None
    try:
        with self_ram_guard(release), threadpool_limits(limits=4):
            return action()
    finally:
        release()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--study-job", required=True)
    parser.add_argument("kind", choices=("encode", "qualify", "evaluate"))
    parser.add_argument("inputs")
    options = parser.parse_args()
    if DEADLINE not in os.environ:
        raise SystemExit("Start v4 reader jobs through the main queue worker with the v4 deadline adapter")
    with self_ram_guard():
        from r3_v4_run import execute_job

        inputs = json.loads(base64.urlsafe_b64decode(options.inputs))
        raise SystemExit(execute_job(options.study_job, options.kind, inputs))
