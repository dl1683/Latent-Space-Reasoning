"""Compile corpus-wide competition for destinations into ordinary ordered pointers."""
from types import SimpleNamespace

import numpy as np

from atlas.benchmarks.portable_directory import _unit
from atlas.benchmarks.portable_pointers import Pointers, _extend, build


def weights(links, rows=None, *, compete=True):
    """Geometric mean of forward and reverse transition probabilities on existing edges."""
    n = links.shape[0]
    if links.shape != (n, n) or links.format != "csr":
        raise ValueError("expected a square CSR graph")
    # Keep the original within-row order for stable ties when packing pointers.
    w = links.copy()
    w.data = w.data.astype(np.float64)
    if not np.isfinite(w.data).all() or np.any(w.data <= 0):
        raise ValueError("expected positive finite affinities")
    src = np.repeat(np.arange(n), np.diff(w.indptr))
    dst = w.indices
    if rows is not None:
        x = _unit(rows)
        if x.shape != (n, 4096):
            raise ValueError("expected aligned 8B rows")
        x = _unit(x - x.mean(axis=0))
        for start in range(0, w.nnz, 512):
            s = slice(start, start+512)
            cosine = np.einsum("ij,ij->i", x[src[s]], x[dst[s]])
            w.data[s] *= np.maximum(1e-6, 1 + cosine)
    if compete:
        outgoing = np.bincount(src, w.data, minlength=n)
        incoming = np.bincount(dst, w.data, minlength=n)
        w.data /= np.sqrt(outgoing[src] * incoming[dst])
    return w


def compile_controls(graph, rows, directory, pointers):
    def pack(links):
        candidate = SimpleNamespace(links=links, digests=graph.digests)
        blob, pin = build(candidate, bank_digest=directory.bank_digest,
                          source_digests=[p.sha256 for p in pointers])
        return Pointers(blob, digest=pin, bank_digest=directory.bank_digest, count=len(rows))

    links = graph.links
    return dict(raw=pack(links), local=pack(weights(links, rows, compete=False)),
                graph=pack(weights(links)), joint=pack(weights(links, rows)),
                shuffled=pack(weights(links, rows[graph.permutation])))


def propose(plan, sizes, controls):
    base = controls["raw"].extend(plan, sizes)
    budget = sum(sizes[i] for i in base)
    plans = {"base": base}
    for name, table in controls.items():
        plans[name] = _extend(plan, sizes, table.neighbors, plan[:2], 4, budget, len(base))
    return plans


def ceiling(plan, sizes, table, base, target, *, seeds=None):
    """Hindsight upper bound for any reordering, allowing either anchor to abstain."""
    budget = sum(sizes[i] for i in base)
    prefix = plan[:4]
    if target.issubset(prefix):
        return True
    if len(base) <= 4:
        return False
    seeds = plan[:2] if seeds is None else seeds
    if len(set(seeds)) != 2 or len(seeds) != 2 or not set(seeds).issubset(prefix):
        raise ValueError("expected two distinct protected sources")
    branches = [[None, *(i for i in table.neighbors(a) if i not in prefix)] for a in seeds]
    if not target.issubset(set(plan).union(*branches)):
        return False
    for x in branches[0]:
        for y in branches[1]:
            choices = dict(zip(seeds, (x, y)))

            def selected(i):
                return () if choices[i] is None else (choices[i],)

            result = _extend(plan, sizes, selected, seeds, 4, budget, len(base))
            if target.issubset(result):
                return True
    return False
