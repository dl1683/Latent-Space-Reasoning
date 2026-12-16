"""Separate candidate selection from read ordering on a single compressed bank."""
from pathlib import Path
from tempfile import TemporaryDirectory

from atlas.benchmarks.portable_directory_replay import _inventory
from atlas.benchmarks.portable_residual import Refinement, export
from atlas.benchmarks.verified_opens import OpenLedger


def _dense(order, sizes):
    remaining = 4096
    plan = []
    for i in order:
        if sizes[i] <= remaining:
            plan.append(int(i))
            remaining -= sizes[i]
            if len(plan) == 8:
                break
    return plan


def _score(plan, sizes, pointers, paths, target, altered):
    """Score only after the complete label-blind plan has been chosen."""
    ledger = OpenLedger(paths, 8, 4096)
    missing = set(target)
    first = first_bytes = 0
    for i in plan:
        if ledger.open(i, 0, sizes[i], pointers[i].sha256) is None:
            raise RuntimeError("unverified read")
        missing.discard(i)
        if not missing and not altered and not first:
            first, first_bytes = ledger.calls, ledger.bytes_read
    return first, first_bytes, ledger.calls, ledger.bytes_read


def replay(banks, code, changed_bodies):
    if any(not isinstance(b, bytes) for b in changed_bodies):
        raise ValueError("supply sanitized source bytes for changed code")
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
            for ordinal, (q, gold) in enumerate(zip(queries, targets, strict=True)):
                initial = directory.order(q)
                target = {int(positions[offset+i]) for i in gold}
                altered = panel == "cosqa" and any(sources[i] in changed_bodies for i in gold)
                row = dict(panel=panel, ordinal=ordinal, changed_target=int(altered), required=len(target))
                for policy in ("plain", "links"):
                    fetched = []

                    def gather(ids):
                        fetched.extend(ids)
                        return store.gather(ids)

                    order = directory.rerank(q, gather, initial, policy=policy)
                    if len(fetched) != 128 or len(set(fetched)) != 128 or set(fetched) != set(order):
                        raise RuntimeError("wrong vector budget")
                    row[policy+"_pool"] = int(not altered and target.issubset(order))
                    dense = _dense(order, sizes)
                    linked = directory.plan(order, sizes)
                    variants = [("dense", dense), ("plan", linked)]
                    if policy == "links":
                        variants.append(("promote", directory.promote_second(order, sizes)))
                    for name, plan in variants:
                        scores = _score(plan, sizes, pointers, paths, target, altered)
                        for field, value in zip(("first", "first_bytes", "calls", "bytes"), scores, strict=True):
                            row[f"{policy}_{name}_{field}"] = value
                results.append(row)
            offset += len(sources)
    return results
