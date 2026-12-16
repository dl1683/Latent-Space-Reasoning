"""Replay restricted first proposals with unrestricted, verified symbol follow-up."""
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

from atlas.benchmarks.native_code_banks import REV, TASKS, grade, question, targets, test_names
from atlas.benchmarks.verified_opens import OpenLedger
from atlas.engine import Atlas


def inventory():
    """Include every size-eligible module/test pair, independent of tokenizer fit."""
    root = Path(__file__).resolve().parents[2]
    listing = subprocess.check_output(["git", "ls-tree", "-rl", REV, "atlas"], cwd=root)
    sizes = {}
    for line in listing.decode().splitlines():
        meta, path = line.split("\t", 1)
        if path.endswith(".py"):
            sizes[path] = int(meta.split()[-1])
    data = {}
    for path in sorted(sizes):
        if path.rsplit("/", 1)[0] not in ("atlas", "atlas/benchmarks"):
            continue
        test = "atlas/tests/test_" + Path(path).name
        if test in sizes and sizes[path] + sizes[test] <= 18000:
            for key in (path, test):
                data[key] = subprocess.check_output(["git", "show", REV+":"+key], cwd=root)
    atlas = Atlas()
    atlas.maintain(add_or_edit_sources=list(data.items()))
    snap = atlas.snapshot
    pointers = sorted((snap.pointers[int(i)] for i in snap.active_ids),
                      key=lambda p: (sha256(data[p.source_id]).digest(), p.byte_start))
    return data, pointers


def symbols(raw):
    definitions = set(re.findall(rb"\bdef\s+(\w+)\s*\(", raw))
    calls = set(re.findall(rb"\b(\w+)\s*\(", raw)) - definitions
    return definitions, calls


def follow(first, pointers, index, order, ledger, *, mode):
    if mode not in ("forward", "both", "reverse"):
        raise ValueError("unknown symbol direction")
    trace = []

    def read(i):
        p = pointers[i]
        raw = ledger.open(p.source_id, p.byte_start, p.byte_end, p.sha256)
        if raw is None:
            raise RuntimeError("unverified code span")
        trace.append((p.source_id, p.byte_start, p.byte_end))
        return raw

    defs, calls = symbols(read(first))
    options = [i for i in order if pointers[i].source_id != pointers[first].source_id
               and pointers[i].byte_end-pointers[i].byte_start <= ledger.max_bytes-ledger.bytes_read]
    if options:
        def score(i):
            other_defs, other_calls = index[i]
            forward, backward = len(calls & other_defs), len(defs & other_calls)
            if mode == "both":
                return forward + backward
            return forward if mode == "forward" else backward

        read(max(options, key=score))
    return trace


def banks():
    return [pair for pair in combinations(TASKS, 2) if sum(TASKS[k][0] for k in pair) <= 2900]


def replay(data, pointers, proposals):
    if (len(data), len(pointers), sum(map(len, data.values()))) != (118, 716, 556921):
        raise ValueError("unexpected public inventory")
    texts = [data[p.source_id][p.byte_start:p.byte_end] for p in pointers]
    index = [symbols(raw) for raw in texts]
    results = []
    with TemporaryDirectory() as tmp:
        paths = {k: Path(tmp)/str(i) for i, k in enumerate(data)}
        for k, raw in data.items():
            paths[k].write_bytes(raw)
        expected = [(i, task) for i, pair in enumerate(banks(), 1) for task in pair]
        for row, (bank, task) in zip(proposals, expected, strict=True):
            if (int(row["bank"]), row["task"]) != (bank, task):
                raise ValueError("unexpected bank order")
            order = test_names(texts, question(task))
            traces = {}
            for arm in ("joint", "separate", "swapped_joint", "swapped_separate", "test", "global"):
                first = order[0] if arm == "global" else int(row[arm])
                if not 0 <= first < len(pointers):
                    raise ValueError("invalid first span")
                for mode in ("forward", "both", "reverse"):
                    ledger = OpenLedger(paths, 2, 2048)
                    name = arm + "_" + mode
                    traces[name] = follow(first, pointers, index, order, ledger, mode=mode)
            pairs = targets(data, task)
            if not pairs:
                continue
            result = dict(bank=row["bank"], task=task)
            for name, trace in traces.items():
                if name.endswith("_forward"):
                    caller, definition, _ = grade(trace[:1], pairs)
                    result[name.removesuffix("_forward")+"_endpoint"] = int(caller or definition)
                result[name] = int(grade(trace, pairs)[2])
                result[name+"_bytes"] = sum(b-a for _, a, b in trace)
            results.append(result)
    return results
