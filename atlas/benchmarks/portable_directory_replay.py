"""Question-only orientation on a single mixed public development inventory."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from atlas.benchmarks.embedding_mentions import compile_mentions
from atlas.benchmarks.portable_directory import Directory, build, _unit
from atlas.benchmarks.verified_opens import OpenLedger
from atlas.snapshot import Pointer


def replay(banks):
    bodies = [body for bank in banks.values() for body in bank[0]]
    ids = [sha256(body).hexdigest() for body in bodies]
    if len(set(ids)) != len(ids):
        raise ValueError("expected disjoint inventories")
    order = np.argsort(ids)
    positions = np.argsort(order)
    data = dict(zip(ids, bodies))
    pointers = [Pointer(j, ids[i], "1", 0, len(bodies[i]), ids[i], 1, 1)
                for j, i in enumerate(order)]
    links = compile_mentions(pointers, data)
    rows = np.concatenate([bank[1] for bank in banks.values()])[order]
    digest = sha256("".join(sorted(ids)).encode())
    digest.update(rows.tobytes())
    start = perf_counter()
    blob, receipt = build(rows, links, bank_digest=digest.hexdigest())
    directory = Directory(blob, digest=receipt, bank_digest=digest.hexdigest())
    stats = dict(sources=len(rows), directory_bytes=len(blob), row_bytes=rows.nbytes,
                 edges=links.nnz, build_seconds=perf_counter()-start)
    with TemporaryDirectory() as tmp:
        paths = {i: Path(tmp)/str(i) for i in range(len(rows))}
        for i, p in enumerate(pointers):
            paths[i].write_bytes(data[p.source_id])
        results = _evaluate(banks, directory, rows, positions, paths, pointers)
    return stats, results


def _evaluate(banks, directory, rows, positions, paths, pointers):
    results = []
    sizes = [p.byte_end for p in pointers]
    offset = 0
    full = _unit(rows)
    for panel, (sources, _, _, queries, targets) in banks.items():
        for ordinal, (query, gold) in enumerate(zip(queries, targets, strict=True)):
            target = {int(positions[offset+i]) for i in gold}
            exact = np.argsort(-(full @ _unit(query)), kind="stable")
            plans = {"exact": exact[:128], "codes": directory.order(query)[:128]}
            for policy in ("plain", "links", "shuffled"):
                calls = []

                def gather(indices):
                    calls.extend(indices)
                    return rows[indices]

                plans[policy] = directory.route(query, gather, policy=policy)
                if len(calls) != len(set(calls)) or len(calls) != min(128, len(rows)):
                    raise RuntimeError("wrong vector budget")
            result = dict(panel=panel, ordinal=ordinal, supports=len(target))
            for name, ranking in plans.items():
                result[name + "_same"] = int(ranking[0] == exact[0])
                result[name + "_lead"] = int(ranking[0] in target)
                result[name + "_eight"] = int(target.issubset(ranking[:8]))
                result[name + "_pool"] = int(target.issubset(ranking))
                ledger = OpenLedger(paths, 8, 4096)
                selected = directory.plan(exact if name == "exact" else ranking, sizes)
                for i in selected:
                    if ledger.open(i, 0, sizes[i], pointers[i].sha256) is None:
                        raise ValueError("unverified source")
                result[name + "_full"] = int(target.issubset(selected))
                result[name + "_calls"] = ledger.calls
                result[name + "_bytes"] = ledger.bytes_read
                result[name + "_off"] = sum(sizes[i] for i in set(selected) - target)
            results.append(result)
        offset += len(sources)
    return results
