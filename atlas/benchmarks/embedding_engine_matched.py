"""Matched source budgets across engine modes and a portable 8B index."""
from hashlib import sha256

import numpy as np

from atlas.benchmarks.embedding_engine_fusion import _read, expand
from atlas.benchmarks.portable_directory import Directory, build_additive
from atlas.benchmarks.portable_residual import Refinement, export


def routes(directory, store, query, bounded, sizes, calls, cost):
    """Consume the host's 16 proposals in the same pinned position space."""
    caps = dict(limit=calls, max_bytes=cost)
    yield "reorder", bounded, directory.plan(bounded, sizes, **caps)
    for arm, search in (("index", ()), ("hybrid", bounded)):
        fetched = []

        def gather(ids):
            fetched.extend(ids)
            return store.gather(ids)

        order = directory.route(query, gather, search=search)
        if len(fetched) != 128 or len(set(fetched)) != 128 or set(fetched) != set(order):
            raise RuntimeError("wrong refinement pool")
        yield arm, order, directory.plan(order, sizes, **caps)


def comparison(pointers, data, docs, links, *, selection=False):
    keys = [p.source_id for p in pointers]
    sizes = [p.byte_end for p in pointers]
    rows = np.stack([docs[data[k].decode()] for k in keys])
    digest = sha256("".join(keys).encode())
    digest.update(rows.tobytes())
    pin = digest.hexdigest()
    raw, receipt = build_additive(rows, links, row_keys=keys, bank_digest=pin, fixed=True)
    directory = Directory(raw, digest=receipt, bank_digest=pin)
    blob, receipt = export(directory, rows, bank_digest=pin, residual=False)
    store = Refinement(directory, blob, digest=receipt)

    def compare(query, orders, paths, target, altered):
        original, bounded = orders["rrf"], orders["bounded_rrf"]
        base, calls, cost = _read(original, pointers, paths, 8, 4096)
        if not calls:
            raise ValueError("empty control plan")
        row = {}

        def record(arm, pool, opened, spent, total):
            row[arm+"_pool"] = int(not altered and target.issubset(pool))
            row[arm+"_full"] = int(not altered and target.issubset(opened))
            row[arm+"_calls"], row[arm+"_bytes"] = spent, total

        record("base", original, base, calls, cost)
        for arm, order in (("base_links", expand(original, links)), ("bounded", bounded),
                           ("bounded_links", expand(bounded, links))):
            record(arm, order, *_read(order, pointers, paths, calls, cost))
        for arm, pool, plan in routes(directory, store, query, bounded, sizes, calls, cost):
            opened, spent, total = _read(plan, pointers, paths, calls, cost)
            if opened != plan:
                raise RuntimeError("planner and verified ledger disagree")
            record(arm, pool, opened, spent, total)
            if selection and arm == "hybrid":
                from atlas.benchmarks.embedding_engine_selection import controls, select
                primary = directory.plan(pool, sizes, limit=len(pool), max_bytes=sum(sizes[i] for i in pool))
                if set(primary) != set(pool):
                    raise RuntimeError("incomplete primary ranking")
                secondary = expand(bounded, links)
                if selection == "costs":
                    variants = controls(primary, secondary, sizes, plan, calls, cost)
                else:
                    variants = select(primary, secondary, sizes, calls=calls, budget=cost,
                                      compare=True).items()
                for name, selected in variants:
                    reads = _read(selected, pointers, paths, calls, cost)
                    if reads[0] != selected:
                        raise RuntimeError("unverified selection")
                    record(name, pool, *reads)
        return row

    return compare
