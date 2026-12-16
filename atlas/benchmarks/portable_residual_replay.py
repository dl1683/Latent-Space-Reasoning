"""Compare equal 128-candidate pools and 96+32 linked proposals on cached 8B rows."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from atlas.benchmarks.portable_directory_replay import _inventory
from atlas.benchmarks.portable_residual import Refinement, export
from atlas.benchmarks.portable_subspace import Subspace, build
from atlas.benchmarks.verified_opens import OpenLedger


def replay(banks, code, changed_bodies):
    inventory = {**banks, "cosqa": code}
    directory, rows, positions, pointers, data, stats = _inventory(inventory, "fixed")
    pin = directory.bank_digest
    blob, digest = build(rows, bank_digest=pin)
    index = Subspace(blob, digest=digest, bank_digest=pin)
    stats["index_bytes"] = len(blob)
    fetches = {"float": lambda ids: rows[ids]}
    for name in ("block", "residual"):
        parent = directory if name == "block" else index
        blob, digest = export(parent, rows, bank_digest=pin, residual=name == "residual")
        stats[name+"_bytes"] = len(blob)
        fetches[name] = Refinement(parent, blob, digest=digest).gather
    sizes = [p.byte_end for p in pointers]
    results = []
    with TemporaryDirectory() as tmp:
        paths = {i: Path(tmp)/str(i) for i in range(len(rows))}
        for i, p in enumerate(pointers):
            paths[i].write_bytes(data[p.source_id])
        offset = 0
        for panel, (sources, _, _, queries, targets) in inventory.items():
            for ordinal, (q, gold) in enumerate(zip(queries, targets, strict=True)):
                target = {int(positions[offset+i]) for i in gold}
                altered = panel == "cosqa" and any(sources[i] in changed_bodies for i in gold)
                row = dict(panel=panel, ordinal=ordinal, changed_target=int(altered))
                fixed, mixed = directory.order(q), index.order(q)
                for router, initial, policy in (("fixed", fixed, "links"), ("mixed", mixed, "links"),
                                                ("plain", mixed, "plain")):
                    for codec, fetch in fetches.items():
                        if router == "fixed" and codec == "residual":
                            continue
                        calls = []

                        def gather(ids):
                            calls.extend(ids)
                            return fetch(ids)

                        order = directory.rerank(q, gather, initial, policy=policy)
                        if len(calls) != 128 or len(set(calls)) != 128 or set(calls) != set(order):
                            raise RuntimeError("wrong candidate budget")
                        if policy == "plain" and set(order) != set(initial[:128]):
                            raise RuntimeError("changed comparison pool")
                        if codec == "float":
                            reference = order
                        name = router+"_"+codec
                        chosen = directory.plan(order, sizes)
                        ledger = OpenLedger(paths, 8, 4096)
                        for i in chosen:
                            if ledger.open(i, 0, sizes[i], pointers[i].sha256) is None:
                                raise RuntimeError("unverified read")
                        row[name+"_same"] = int(order[0] == reference[0])
                        row[name+"_pool"] = int(not altered and target.issubset(order))
                        row[name+"_full"] = int(not altered and target.issubset(chosen))
                        row[name+"_calls"] = ledger.calls
                        row[name+"_bytes"] = ledger.bytes_read
                results.append(row)
            offset += len(sources)
    return stats, results
