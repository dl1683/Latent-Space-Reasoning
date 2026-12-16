"""Label-blind four-read checkpoint on the fixed 8B directory."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from atlas.benchmarks.portable_directory import _unit
from atlas.benchmarks.portable_directory_replay import _inventory
from atlas.benchmarks.portable_prefix import _score
from atlas.benchmarks.portable_residual import Refinement, export


def checkpoints(directory, query, gather, sizes):
    """Return complete and shortened plans. No labels or source contents are inputs."""
    vectors = {}

    def capture(ids):
        rows = gather(ids)
        vectors.update(zip(ids, rows, strict=True))
        return rows

    order = directory.route(query, capture)
    plan = directory.promote_second(order, sizes)
    prefix = plan[:4]
    opened = set(prefix)
    # Is the strongest drop in the first eight scores already behind us?
    top = order[:8]
    if len(top) >= 2:
        scores = _unit([vectors[i] for i in top]) @ _unit(query)
        cut = int(np.argmax(scores[:-1] - scores[1:])) + 1
        separated = set(top[:cut]) <= opened
    else:
        separated = False
    # Has each of the leading two reads exhausted its outgoing heading links?
    pending = set()
    for i in prefix[:2]:
        pending.update(directory.indices[directory.indptr[i]:directory.indptr[i+1]])
    closed = not pending.difference(opened)
    connected = bool(pending.intersection(prefix[:2]))
    return dict(full=plan, four=prefix, gap=prefix if separated else plan,
                links=prefix if closed else plan, both=prefix if closed and separated else plan,
                pair=prefix if connected else plan,
                strict=prefix if connected and closed and separated else plan)


def replay(banks, code, changed_bodies):
    if any(not isinstance(b, bytes) for b in changed_bodies):
        raise ValueError("expected changed code bytes")
    inventory = {**banks, "cosqa": code}
    directory, rows, positions, pointers, data, _ = _inventory(inventory, "fixed")
    blob, digest = export(directory, rows, bank_digest=directory.bank_digest, residual=False)
    store = Refinement(directory, blob, digest=digest)
    sizes = [p.byte_end for p in pointers]
    results = []
    with TemporaryDirectory() as tmp:
        paths = {i: Path(tmp)/str(i) for i in range(len(rows))}
        for i, p in enumerate(pointers):
            paths[i].write_bytes(data[p.source_id])
        offset = 0
        for panel, (sources, _, _, queries, targets) in inventory.items():
            for ordinal, (query, gold) in enumerate(zip(queries, targets, strict=True)):
                plans = checkpoints(directory, query, store.gather, sizes)
                target = {int(positions[offset+i]) for i in gold}
                altered = panel == "cosqa" and any(sources[i] in changed_bodies for i in gold)
                row = dict(panel=panel, ordinal=ordinal, changed_target=int(altered))
                for name, plan in plans.items():
                    first, _, calls, cost = _score(plan, sizes, pointers, paths, target, altered)
                    row[name+"_hit"] = int(bool(first))
                    row[name+"_calls"] = calls
                    row[name+"_bytes"] = cost
                results.append(row)
            offset += len(sources)
    return results


def expected_losses(results, arm):
    """Randomly reassign the same stop counts within panel and full call count."""
    groups = {}
    for r in results:
        group = groups.setdefault((r["panel"], int(r["full_calls"])), [0, 0, 0])
        group[0] += 1
        group[1] += int(r[arm+"_calls"]) < int(r["full_calls"])
        group[2] += int(r["full_hit"]) - int(r["four_hit"])
    return sum(stops * losses / n for n, stops, losses in groups.values())
