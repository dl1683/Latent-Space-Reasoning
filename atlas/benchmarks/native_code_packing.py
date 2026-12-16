"""Query-independent file pairing for a bounded cross-file encoder."""
from collections import Counter
from itertools import combinations
from math import log, sqrt
import re

from atlas.benchmarks.native_code_reverse import symbols
from atlas.chunk import tokenize_generic


def affinities(files, method):
    """Yield nonnegative weights using file bytes only, without paths or queries."""
    if method == "combined":
        for left, right in zip(affinities(files, "terms"), affinities(files, "symbols"), strict=True):
            i, j, cosine = left
            yield i, j, cosine + right[2]
        return
    if method == "symbols":
        entries = [symbols(raw) for raw in files]
        freq = Counter(t for defs, _ in entries for t in defs)
        for i, j in combinations(range(len(entries)), 2):
            a, b = entries[i]
            c, d = entries[j]
            yield i, j, sum(1/freq[t] for t in sorted((a & d) | (b & c)))
        return
    if method == "terms":
        terms = [set(tokenize_generic(raw.decode())) for raw in files]
    elif method == "identifiers":
        terms = [set(re.findall(rb"[A-Za-z_]\w*", raw)) for raw in files]
    else:
        raise ValueError("unknown grouping method")
    freq = Counter(t for row in terms for t in row)
    weights = {t: log((len(files)+1)/(n+1))**2 for t, n in freq.items()}

    def mass(row):
        return sum(weights[t] for t in sorted(row))

    norm = [mass(row) for row in terms]
    for i, j in combinations(range(len(files)), 2):
        shared = mass(terms[i] & terms[j])
        yield i, j, shared/sqrt(norm[i]*norm[j]) if shared else 0.


def pack(files, costs, *, pairs, method, cap=2900, singletons=()):
    """Optimize affinity under exact pair count and per-group token cap.

    Input order determines ties. Dense matching is intended for bounded inventories.
    """
    import networkx as nx

    n = len(files)
    if (len(costs) != n or type(pairs) is not int or not 0 <= 2*pairs <= n
            or any(type(c) is not int or not 0 < c <= cap for c in costs)):
        raise ValueError("invalid packing budget")
    graph = nx.Graph()
    graph.add_nodes_from(range(n))
    fixed = set(singletons)
    if not fixed <= set(range(n)):
        raise ValueError("unknown singleton")
    for i, j, score in affinities(files, method):
        if i not in fixed and j not in fixed and costs[i]+costs[j] <= cap:
            graph.add_edge(i, j, weight=round(score * 10**9))
    # Each dummy must absorb one real file. A perfect matching then has
    # exactly the requested number of real pairs, even if some score zero.
    for dummy in range(n, 2*n-2*pairs):
        for i in range(n):
            graph.add_edge(dummy, i, weight=0)
    edges = nx.max_weight_matching(graph, maxcardinality=True)
    if 2*len(edges) != len(graph):
        raise ValueError("infeasible pairing budget")
    return sorted(tuple(sorted(k for k in edge if k < n)) for edge in edges)


def compare(panel):
    """Freeze all layouts before consulting any task or module/test identities."""
    from atlas.benchmarks.native_code_global import tasks

    data, pointers, frames, baseline = panel
    keys = list(data)
    costs = Counter()
    for p, (tokens, _) in zip(pointers, frames, strict=True):
        costs[p.source_id] += len(tokens)
    lengths = [costs[k] for k in keys]
    count = sum(len(g) == 2 for g in baseline)
    layouts = {"greedy": baseline}
    fixed = [g[0] for g in baseline if len(g) == 1]
    for method in ("terms", "identifiers", "symbols", "combined"):
        layouts[method] = pack(list(data.values()), lengths, pairs=count, method=method)
        layouts[method+"_fixed"] = pack(list(data.values()), lengths, pairs=count,
                                        method=method, singletons=fixed)
    rows = []
    for name, layout in layouts.items():
        for group in layout:
            paths = [keys[i] for i in group]
            paired = any("atlas/tests/test_"+k.rsplit("/", 1)[-1] in paths for k in paths)
            hits = [k for k in tasks() if "atlas/benchmarks/"+k+".py" in paths
                    and "atlas/tests/test_"+k+".py" in paths]
            rows.append(dict(method=name, first=group[0], second=group[1] if len(group)==2 else -1,
                             tokens=sum(lengths[i] for i in group), paired=int(paired),
                             task=hits[0] if hits else ""))
    return rows
