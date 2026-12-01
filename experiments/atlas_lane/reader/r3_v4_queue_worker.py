"""Opt-in main gpu_queue entry point for v4 nontraining study deadlines.

The host may suspend every descendant of a queue worker. Deadline enforcement
therefore lives in the main worker, which already supervises training attempts.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
import time

import r3_v4_jobs as jobs
import smoke
from astra.tools import gpu_queue as queue

ENTRY = (Path(__file__).resolve().parent / "r3_v4_jobs.py")


def deadline_for(run):
    if not isinstance(run, str) or str(ENTRY).casefold() not in run.casefold():
        return None
    flag = jobs.JOB_FLAG.search(run)
    if flag is None:
        return None
    entry = jobs.ledger_state()["jobs"].get(flag.group(1))
    if (entry is None or entry["status"] != "reserved" or entry["kind"] == "train"
            or entry["identity"]["command"] != run):
        return None
    limit = entry["seconds"]
    if not math.isfinite(limit) or not 0 < limit <= jobs.LIMITS[entry["kind"]]:
        return None
    return time.monotonic() + limit


def with_deadline_spawn(spawn):
    def wrapped(run, env, register, **kwargs):
        deadline = deadline_for(run)
        if deadline is not None:
            env = {**env, jobs.DEADLINE: str(deadline)}
        child = spawn(run, env, register, **kwargs)
        if deadline is not None:
            child.reader_deadline = deadline
        return child
    return wrapped


def with_deadline_supervise(supervise):
    def wrapped(child, deadline=None, **kwargs):
        study_deadline = getattr(child, "reader_deadline", None)
        if study_deadline is None:
            return supervise(child, deadline, **kwargs)
        kwargs["deadline_clock"] = time.monotonic
        rc, info = supervise(child, study_deadline, **kwargs)
        return (86 if info["hard_stopped"] else rc), info
    return wrapped


def preflight():
    import psutil
    from astra.tools import thermal_guard

    expected = dict(queue.worker_sources(), **{Path(__file__).name: smoke.digest(Path(__file__))})
    log = Path(queue.LOG).read_text(encoding="utf-8-sig", errors="replace").splitlines()
    main_starts = [line for line in log if re.search(r"^\S+ queue start pid=\d+ ", line)]
    family = {}
    for pid in {int(re.search(r"queue start pid=(\d+)", line)[1]) for line in main_starts}:
        try:
            family[pid] = psutil.Process(pid).create_time()
        except psutil.Error:
            continue
    active = queue.verified_worker_start(main_starts, family, queue.VENV_PY, expected)
    observed = dict(adapter_worker_pid=active, thermal_heartbeat_live=queue.heartbeat_ok(queue.BASE),
                    thermal_policy_on_disk=[thermal_guard.PAUSE_C, thermal_guard.RESUME_C, thermal_guard.KILL_C])
    print(json.dumps(observed, indent=2))
    return bool(active and observed["thermal_heartbeat_live"])


def main():
    # The queue installs these two hooks in this process only. Its claim, thermal,
    # active-batch, exposure and completion paths continue to run in gpu_queue.main.
    spawn, supervise, sources = queue.spawn, queue.supervise, queue.worker_sources
    queue.spawn = with_deadline_spawn(spawn)
    queue.supervise = with_deadline_supervise(supervise)
    queue.worker_sources = lambda: dict(sources(), **{Path(__file__).name: smoke.digest(Path(__file__))})
    try:
        queue.main()
    finally:
        queue.spawn, queue.supervise, queue.worker_sources = spawn, supervise, sources


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["--preflight"]:
        raise SystemExit(0 if preflight() else 1)
    main()
