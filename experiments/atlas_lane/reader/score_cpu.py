"""Run the frozen CPU-only S1 arithmetic while the GPU queue has a claim.

This runner takes the normal CPU lock, respecting its owner. S1 compares
rankings, so its wall clock is recorded as shared-load accounting only.
"""
from __future__ import annotations

import os
from pathlib import Path
import sys
import threading
import time

import smoke
from astra.tools import cpu_lock
import psutil


def run(expected):
    freeze = smoke.verify_freeze(smoke.HERE / "S1_CPU_FREEZE.json", expected)
    proc = psutil.Process()
    proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)

    def used():
        memory = psutil.virtual_memory()
        return memory.total - memory.available

    while used() + 8e9 > 50e9 or not cpu_lock.try_acquire_cpu_lock(
            "atlas-reader-s1-cpu", allow_gpu_overlap=True, reap_stale=False, timeout=2):
        print("Waiting for CPU lock and <=50 GB RAM admission", flush=True)
        time.sleep(1)

    stop = threading.Event()

    def monitor():
        while not stop.wait(0.5):
            if used() >= 57.5e9:
                cpu_lock.release_cpu_lock()
                os._exit(87)

    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()
    try:
        if used() + 8e9 > 50e9:
            raise MemoryError("Host RAM changed during admission")
        for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            os.environ[key] = "4"
        import numpy as np
        from threadpoolctl import threadpool_limits

        smoke.np = np
        with threadpool_limits(limits=4):
            smoke.score(freeze["smoke_sha256"])
    finally:
        stop.set()
        thread.join()
        cpu_lock.release_cpu_lock()


if __name__ == "__main__":
    run(sys.argv[1])
