"""Run the two-stage portable planner as an isolated JSON-lines subprocess."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from atlas.benchmarks import portable_remaining
from atlas.benchmarks.verified_opens import OpenLedger, follow_prompt


def replay(bank, questions, lookup, caps, *, runtime):
    """caps maps eligible ordinals to original (calls, bytes) for parity checks."""
    bodies, rows, links, queries, targets = bank
    ids = list(map(str, range(len(rows))))
    blob, digest = portable_remaining.export(ids, bodies, rows, links, runtime=runtime)
    index = portable_remaining.Reader(blob, digest=digest, runtime=runtime)
    graph = links.maximum(links.T).tocsr()
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "map.npz"
        path.write_bytes(blob)
        paths = {key: Path(tmp) / key for key in ids}
        for key, body in zip(ids, bodies, strict=True):
            paths[key].write_bytes(body)
        command = [sys.executable, "-I", portable_remaining.__file__, str(path),
                   "--runtime", runtime, "--digest", digest]
        with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              text=True) as proc:
            def plan(request):
                proc.stdin.write(json.dumps(request, allow_nan=False) + "\n")
                proc.stdin.flush()
                return json.loads(proc.stdout.readline())["candidates"]

            def read(receipt, ledger):
                raw = ledger.open(receipt["id"], 0, receipt["bytes"], receipt["sha256"])
                if raw is None:
                    raise RuntimeError("unverified planned read")
                return raw

            for ordinal, (question, q, gold) in enumerate(zip(questions, queries, targets, strict=True)):
                result = dict(ordinal=ordinal)
                for arm in ("text", "multi_title", "matched"):
                    policy = "multi_title" if arm == "matched" else arm
                    calls, budget = caps[ordinal] if arm == "matched" else (8, 4096)
                    ledger = OpenLedger(paths, calls, budget)
                    request = dict(policy=policy, vector=q.tolist(), limit=calls, max_bytes=budget)
                    first, = plan(request)
                    raw = read(first, ledger)
                    vector = lookup(follow_prompt(question, raw))
                    if vector is None:
                        if ordinal in caps or arm != "text":
                            raise ValueError("cache coverage changed")
                        break
                    candidates = plan(dict(request, verified=first, followup=vector.reshape(4096).tolist()))
                    selected = {int(first["id"])}
                    for receipt in candidates:
                        read(receipt, ledger)
                        selected.add(int(receipt["id"]))
                    if len(selected) != ledger.calls:
                        raise ValueError("duplicate source")
                    result[arm] = dict(full=int(gold <= selected), calls=ledger.calls,
                                       spent=ledger.bytes_read,
                                       off_support=sum(len(bodies[i]) for i in selected - gold))
                    if arm == "matched" and not gold <= selected:
                        scores = index.rows @ portable_remaining._unit(q)
                        scores += index.rows @ portable_remaining._unit(vector.reshape(4096))
                        seeds = np.argsort(-scores, kind="stable")[:8]
                        neighbors = set(graph[seeds].indices)
                        result["unlinked"] = len(gold - selected - neighbors)
                        result["unlinked_after_reads"] = len(
                            gold - selected - neighbors - set(graph[sorted(selected)].indices))
                        result["missing"] = len(gold - selected)
                        result["fits"] = int(len(gold | {int(first["id"])}) <= calls and
                                             sum(len(bodies[i]) for i in gold | {int(first["id"])}) <= budget)
                else:
                    yield result
            proc.stdin.close()
            if proc.wait() != 0:
                raise RuntimeError("standalone reader failed")


def audit_rows(panel, results, baseline, routed):
    """Check parity with both earlier CSVs by ordinal before reporting a new arm."""
    seen = set()
    for record in results:
        i = record["ordinal"]
        if i in seen:
            raise ValueError("duplicate ordinal")
        seen.add(i)
        for name, old, prefix in (("text", baseline[i], "text"),
                                  ("matched", routed[i], "multi_title")):
            if any(int(old[prefix + "_" + k]) != v for k, v in record[name].items()):
                raise ValueError(f"{panel} {i} {name} replay mismatch")
        row = dict(panel=panel, ordinal=i, **record["multi_title"])
        for key in ("missing", "fits", "unlinked", "unlinked_after_reads"):
            row["matched_" + key] = record.get(key, "")
        yield row
    if seen != set(baseline) or seen != set(routed):
        raise ValueError("incomplete replay")
