"""Build equal-size pointer tables from centered or context-enriched source embeddings."""
from types import SimpleNamespace
from itertools import permutations

import numpy as np
from scipy.sparse import csr_matrix

from atlas.benchmarks.portable_directory import _unit
from atlas.benchmarks.portable_pointers import Pointers, _extend, build
from atlas.benchmarks.portable_competition import ceiling


def contextualize(x, links, permutation=None):
    """Mix each centered source with the direction of its weighted neighborhood."""
    if links.shape != (len(x), len(x)) or np.any(links.diagonal()):
        raise ValueError("expected aligned links without self edges")
    if not np.isfinite(links.data).all() or np.any(links.data < 0):
        raise ValueError("invalid weights")
    message = links.astype(np.float32) @ x
    if permutation is not None:
        message = message[permutation]
    message /= np.maximum(np.linalg.norm(message, axis=1, keepdims=True), 1e-12)
    mixed = x + message
    cancel = np.linalg.norm(mixed, axis=1) < 1e-6
    mixed[cancel] = x[cancel]
    return _unit(mixed)


def nearest(x, *, block=128):
    """Exact cosine order with bounded score workspace and stable source ties."""
    n = len(x)
    if n < 2 or block < 1:
        raise ValueError("need two sources and a positive block size")
    k = min(n-1, 32)
    result = np.empty((n, k), dtype=np.int32)
    for start in range(0, n, block):
        score = x[start:start+block] @ x.T
        indices = np.arange(len(score))
        score[indices, start+indices] = -np.inf
        result[start:start+block] = np.argsort(-score, axis=1, kind="stable")[:, :k]
    return result


def interleave(table, dense):
    """Alternate the two orders, keeping first occurrence of each destination."""
    result = np.empty_like(dense)
    for i, row in enumerate(dense):
        phrase = list(table.neighbors(i))
        merged = [j for pair in zip(phrase, row) for j in pair]
        result[i] = list(dict.fromkeys(merged + list(row)))[:len(row)]
    return result


def ordered_links(ids):
    n, k = ids.shape
    return csr_matrix((np.tile(np.arange(k, 0, -1), n), ids.ravel(),
                       np.arange(n+1)*k), shape=(n, n))


def compile_neighbors(graph, rows, directory, pointers):
    def pack(links):
        candidate = SimpleNamespace(links=links, digests=graph.digests)
        blob, pin = build(candidate, bank_digest=directory.bank_digest,
                          source_digests=[p.sha256 for p in pointers])
        return Pointers(blob, digest=pin, bank_digest=directory.bank_digest, count=len(rows))

    if rows.shape != (len(pointers), 4096):
        raise ValueError("expected aligned 8B source rows")
    x = _unit(rows)
    x = _unit(x - x.mean(axis=0))
    tables = dict(raw=pack(graph.links))
    for name in ("dense", "joint", "shuffled"):
        perm = graph.permutation if name == "shuffled" else None
        ids = nearest(x if name == "dense" else contextualize(x, graph.links, perm))
        tables[name] = pack(ordered_links(ids))
        tables["mix_"+name] = pack(ordered_links(interleave(tables["raw"], ids)))
    return tables


def diagnose(results, costs, name):
    """Partition misses using the existing prefix cost audit, after all plans are frozen."""
    for r, c in zip(results, costs, strict=True):
        if (any(r[k] != c[k] for k in ("panel", "ordinal"))
                or any(int(r["base8_"+k]) != int(c["base_"+k]) for k in ("calls", "bytes", "full"))):
            raise ValueError("different questions or read budgets")
        available = int(r[name+"_available"])
        reachable = int(r[name+"_reachable"])
        full = int(r[name+"8_full"])
        fits = not (int(c["p4_call_gap"]) or int(c["p4_byte_gap"]))
        if not full <= reachable <= (fits and available):
            raise ValueError("inconsistent coverage bounds")
        if not fits:
            yield "budget"
        elif not available:
            yield "absent"
        elif not reachable:
            yield "branch_or_tail"
        elif not full:
            yield "selection"
        else:
            yield "complete"


def seed_bounds(plan, sizes, table, base, target):
    """Post-hoc union of deterministic orders and best affordable choices from any two reads."""
    if len(base) <= 4 or target.issubset(plan[:4]):
        hit = int(target.issubset(base))
        return hit, hit
    budget = sum(sizes[i] for i in base)
    pairs = list(permutations(plan[:4], 2))
    for seeds in pairs:
        offered = _extend(plan, sizes, table.neighbors, seeds, 4, budget, len(base))
        if target.issubset(offered):
            return 1, 1
    # Reversing an affordable choice of two distinct destinations has the
    # same cost, remaining tail and coverage. Abstention is allowed here.
    possible = any(ceiling(plan, sizes, table, base, target, seeds=pair)
                   for pair in pairs if pair[0] < pair[1])
    return 0, int(possible)
