"""Query a compact incoming-context view after the same verified 8B prefix."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.sparse import csr_matrix

from atlas.benchmarks.embedding_phrase_route import PhraseRoute
from atlas.benchmarks.portable_corpus_basis import follow_pair
from atlas.benchmarks.portable_directory import Directory, _unit, build_additive
from atlas.benchmarks.portable_directory_replay import _inventory
from atlas.benchmarks.portable_pair_audit import orient
from atlas.benchmarks.portable_pointer_expansion import expand
from atlas.benchmarks.verified_opens import OpenLedger


def context(rows, links, *, shuffle=False):
    """One mean of incoming source embeddings per destination. No self message."""
    if links.shape != (len(rows), len(rows)) or np.any(links.diagonal()):
        raise ValueError("expected aligned graph without self messages")
    x = _unit(rows)
    if shuffle:
        x = x[np.random.default_rng(27).permutation(len(x))]
    edges = links.T.tocsr().astype(np.float32)
    if not np.isfinite(edges.data).all() or (edges.data < 0).any():
        raise ValueError("invalid edge weights")
    incoming = edges @ x
    # Unlinked destinations use their own embedding in both controls.
    empty = np.linalg.norm(incoming, axis=1) == 0
    incoming[empty] = _unit(rows[empty])
    return _unit(incoming)


def propose(plan, sizes, order, *, exclude=(), protect=6):
    """Keep the prefix, offer one affordable alternative and resume within actual plan cost."""
    if len(plan) <= protect:
        return list(plan)
    result = list(plan[:protect])
    blocked = set(result).union(exclude)
    room = sum(sizes[i] for i in plan[protect:])
    for i in order:
        if i not in blocked and sizes[i] <= room:
            result.append(int(i))
            room -= sizes[i]
            break
    for i in plan[protect:]:
        if len(result) < len(plan) and i not in result and sizes[i] <= room:
            result.append(i)
            room -= sizes[i]
    return result


def opportunity(plan, target, sizes, symmetric, count):
    """Hindsight only. Minimum extra whole-source costs after an immutable prefix."""
    prefix = plan[:count]
    missing = target.difference(prefix)
    used = sum(sizes[i] for i in prefix)
    calls = len(prefix) + len(missing)
    spent = used + sum(sizes[i] for i in missing)
    direct = set(symmetric[prefix].indices)
    return dict(left=len(missing), indirect=len(missing-direct),
                call_gap=max(0, calls-len(plan)),
                byte_gap=max(0, spent-sum(sizes[i] for i in plan)),
                possible=int(calls <= 8 and spent <= 4096))


def audit(banks, *, protect=6):
    if protect not in (2, 6):
        raise ValueError("expected the pair or the first six opens")
    directory, rows, positions, pointers, data, _ = _inventory(banks, "fixed")
    sizes = [p.byte_end for p in pointers]
    ids = [p.source_id for p in pointers]
    graph = PhraseRoute([data[k] for k in ids]).links
    symmetric = graph.maximum(graph.T)
    views, costs = {}, {}
    for name in ("incoming", "shuffled"):
        vectors = context(rows, graph, shuffle=name == "shuffled")
        blob, pin = build_additive(vectors, csr_matrix(graph.shape), row_keys=ids,
                                   bank_digest=directory.bank_digest, fixed=True)
        views[name] = Directory(blob, digest=pin, bank_digest=directory.bank_digest)
        costs[name] = len(blob)
        del vectors
    results = []
    with TemporaryDirectory() as tmp:
        paths = {i: Path(tmp)/str(i) for i in range(len(rows))}
        for i, key in enumerate(ids):
            paths[i].write_bytes(data[key])
        offset = 0
        for panel, (sources, _, _, queries, targets) in banks.items():
            for ordinal, (q, gold) in enumerate(zip(queries, targets, strict=True)):
                order, scores = orient(directory, q, lambda idx: rows[idx])
                initial = follow_pair(directory, order, sizes, scores["partner_rank"])
                plan = expand(initial, sizes, graph, policy="delayed", matched=True)
                prefix = plan[:protect]
                direct = set(symmetric[prefix].indices)
                ranks = {name: view.order(q) for name, view in views.items()}
                ranks["independent"] = directory.order(q)
                # Explicit control can use every outgoing edge from all six positions.
                mass = np.asarray(graph[prefix].sum(axis=0)).ravel()
                explicit = np.argsort(-mass, kind="stable")
                plans = dict(base=plan, explicit=propose(plan, sizes, explicit[mass[explicit] > 0],
                                                          protect=protect))
                for name, rank in ranks.items():
                    plans[name] = propose(plan, sizes, rank, protect=protect)
                    plans[name+"_far"] = propose(plan, sizes, rank, exclude=direct, protect=protect)
                target = {int(positions[offset+j]) for j in gold}
                missing = target.difference(prefix)
                room = sum(sizes[i] for i in plan[protect:])
                feasible = (len(missing) <= len(plan)-len(prefix)
                            and sum(sizes[i] for i in missing) <= room)
                row = dict(panel=panel, ordinal=ordinal, missing=len(missing),
                           feasible=int(feasible), indirect=len(missing-direct),
                           outside=len(missing.difference(order)))
                if protect == 6:
                    for n in (0, 1, 2, 3, 4, 5, 6):
                        info = opportunity(plan, target, sizes, symmetric, n)
                        row.update({f"p{n}_{key}": value for key, value in info.items()})
                for name, selected in plans.items():
                    if (selected[:protect] != prefix or len(set(selected)) != len(selected)
                            or len(selected) > len(plan)):
                        raise RuntimeError("changed read budget or prefix")
                    ledger = OpenLedger(paths, len(plan), sum(sizes[i] for i in plan))
                    for i in selected:
                        if ledger.open(i, 0, sizes[i], pointers[i].sha256) is None:
                            raise RuntimeError("invalid source read")
                    row[name+"_full"] = int(target <= set(selected))
                    row[name+"_extra"] = len(missing.intersection(selected))
                    row[name+"_novel"] = len((missing-direct).intersection(selected)-set(plan))
                    row[name+"_calls"] = ledger.calls
                    row[name+"_bytes"] = ledger.bytes_read
                results.append(row)
            offset += len(sources)
    return costs, results
