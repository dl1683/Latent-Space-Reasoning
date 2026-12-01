"""CPU diagnostic for the frozen MuSiQue panel while the main GPU worker is busy."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
import gc
import os
import sys
import time

from common import HERE, NAMES, WORK, guard_ram, hard_ram, load, np, put, source, verify_models
from p7 import BATCH, Gliner, Glirel


@contextmanager
def cpu_lock():
    from astra.tools.cpu_lock import try_acquire_cpu_lock, release_cpu_lock

    while not try_acquire_cpu_lock("atlas-p7-cpu-diagnostic", allow_gpu_overlap=True,
                                   reap_stale=False, timeout=2):
        time.sleep(3)
    try:
        hard_ram()
        yield
    finally:
        release_cpu_lock(timeout=10)


def extract_cpu(name, arm, observations, root):
    import torch

    with cpu_lock():
        model = Glirel("cpu") if arm == "glirel" else Gliner(arm, "cpu")
    metadata = {"spans": [[] for _ in observations], "pairs": [[] for _ in observations]}
    arrays = {slot: {} for slot in metadata}
    old = load(root / f"p7_gliner_{name}.json")["spans"] if arm == "glirel" else None
    order = sorted(range(len(observations)), key=lambda i: len(observations[i]))
    start = time.monotonic()
    batch_size = BATCH[arm]
    with torch.inference_mode():
        for step in range(0, len(order), 256):
            with cpu_lock():
                for j in range(step, min(step + 256, len(order)), batch_size):
                    ii = [i for i in order[j:min(j + batch_size, step + 256)] if observations[i].strip()]
                    if not ii:
                        continue
                    texts = [observations[i] for i in ii]
                    if arm == "glirel":
                        features = {"pairs": model(texts, [(old[i], None) for i in ii])}
                    else:
                        spans, pairs = model(texts)
                        features = {"spans": spans, "pairs": pairs}
                    for slot, rows in features.items():
                        for i, (labels, vectors) in zip(ii, rows, strict=True):
                            if len(labels) != len(vectors) or not np.isfinite(vectors).all():
                                raise ValueError("Model produced invalid extraction")
                            metadata[slot][i] = labels
                            if labels:
                                arrays[slot][i] = vectors
            print(arm, name, min(step + 256, len(order)), "/", len(order), flush=True)
    joined = {slot: (np.concatenate([bucket[i] for i in sorted(bucket)])
                     if bucket else np.empty((0, 0), np.float16)) for slot, bucket in arrays.items()}
    cost = dict(device="cpu", units=len(observations), elapsed_s=time.monotonic() - start,
                spans=len(joined["spans"]), pairs=len(joined["pairs"]))
    np.savez(root / f"p7_{arm}_{name}.npz", **joined)
    put(root / f"p7_{arm}_{name}.json", dict(cost=cost, **metadata))
    del model
    gc.collect()


def main():
    from common import hash_file, verify

    parser = argparse.ArgumentParser()
    parser.add_argument("freeze")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    manifest = verify(args.freeze, "FREEZE_P7_CPU.json")
    guard_ram(9)
    os.environ["HF_HUB_OFFLINE"] = "1"
    sys.path.insert(0, str(WORK / "deps"))
    import torch
    torch.set_num_threads(4)
    names = NAMES if args.smoke else ("musique_eval80",)
    root = WORK / ("cpu-source-smoke-v2" if args.smoke else "cpu-mu")
    root.mkdir(exist_ok=True)
    for arm in ("gliner", "glirel", "relex"):
        verify_models(manifest, arm)
        for name in names:
            units = source(name)["units"]
            if args.smoke:
                units = sorted((u for u in units if u["text"].strip()),
                               key=lambda u: sha256(("p7-smoke-v1:" + u["id"]).encode()).digest())[:24]
            if not (root / f"p7_{arm}_{name}.json").exists():
                extract_cpu(name, arm, [u["text"] for u in units], root)


if __name__ == "__main__":
    main()
