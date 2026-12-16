"""Mixed code/prose transfer on the cached Qwen3-VL-Embedding-8B banks."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from atlas.benchmarks.portable_directory import _unit
from atlas.benchmarks.portable_directory_replay import _inventory
from atlas.benchmarks.portable_subspace import Subspace, build
from atlas.benchmarks.verified_opens import OpenLedger


def replay(banks, code, changed_bodies):
    inventory = {**banks, "cosqa": code}
    directory, rows, positions, pointers, data, stats = _inventory(inventory, "fixed")
    sizes = [p.byte_end for p in pointers]
    readers = {}
    pin = directory.bank_digest
    for name, kwargs in (("random", dict(random=True)), ("prose", dict(fit=positions[:-len(code[0])])),
                         ("mixed", {}), ("uncentered", dict(centered=False))):
        blob, digest = build(rows, bank_digest=pin, **kwargs)
        readers[name] = Subspace(blob, digest=digest, bank_digest=pin)
        stats[name+"_bytes"] = len(blob)
    full = _unit(rows)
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
                result = dict(panel=panel, ordinal=ordinal, changed_target=int(altered))
                exact = np.argsort(-(full @ _unit(q)), kind="stable")
                orders = dict(exact=exact, codes=directory.order(q)[:128])
                for name, reader in readers.items():
                    orders[name] = reader.order(q)[:128]
                tail = readers["mixed"].rerank(q, lambda ids: rows[ids], keep_tail=True)
                orders["rerank32"] = tail[:32]
                orders["resume"] = tail[:128]
                seed = orders["codes"][:32]
                refined = seed[np.argsort(-(_unit(rows[seed]) @ _unit(q)), kind="stable")]
                orders["fixed_resume"] = np.r_[refined, orders["codes"][32:]]
                for name, ranking in orders.items():
                    chosen = directory.plan(ranking, sizes)
                    ledger = OpenLedger(paths, 8, 4096)
                    for i in chosen:
                        if ledger.open(i, 0, sizes[i], pointers[i].sha256) is None:
                            raise RuntimeError("unverified open")
                    result[name+"_same"] = int(ranking[0] == exact[0])
                    result[name+"_lead"] = int(not altered and ranking[0] in target)
                    result[name+"_pool"] = int(not altered and target.issubset(ranking[:128]))
                    result[name+"_full"] = int(not altered and target.issubset(chosen))
                    result[name+"_calls"] = ledger.calls
                    result[name+"_bytes"] = ledger.bytes_read
                results.append(result)
            offset += len(sources)
    return stats, results
