# Recursive support must be grounded, not merely self-consistent

30 November 2026. Classification: mathematical foundation for revision, dynamics, provenance and autonomous internal link formation. Base e686240c (root-audit companion 5df69c43). Standalone independent package metadata diagnostic, not Gate 2a/2b, learned planning or a held evaluation.

## Decision and feedback

Issue #6 7282291847 and e686240c accept separate execution trace, AND/OR support, invalidation footprint and cost receipt. Prior note ROUTE_REDUNDANCY_AND_CAUSAL_ATTRIBUTION explicitly excluded recursion. The new question is how repeated worker-generated links behave when a correction removes the only external grounding for a cyclic cluster. A collection of internally consistent support links need not have any finite proof. This matters even when every link is semantically correct in isolation. A worker-created loop must not turn into its own evidence.

Candidate directions, ranked by mission value / uncertainty reduction / novelty vs prior art / feasibility:
1. Grounded recursive support and revision-local repair (high/high/low/high): select; an exact baseline for self-organizing latent workers.
2. Learn compact, revision-aware strongly connected region transfer functions from interventions, not predefined semantic grammar (high/high/uncertain/medium): downstream research hypothesis, not proved here.
3. Train a task-directed planner directly over recurrent support states (high/high/uncertain/blocked): defer until root, schema, reader and authorization gates.
4. Extend nonrecursive path redundancy diagnostics (medium/low/low/high): reject for this run; recursion is the new failure mode.

New feedback 7283616822 requested root storage review during this run, addressed first in 5df69c43 and comment 7283701663; no additional feedback on this independent recursion diagnostic before publication. See companion for branch, PR and feedback coverage.

## Mathematical attack

For a finite directed graph G with seed s and available edge set E, grounded reachability is the **least** fixed point of T(X) = {s} union {v: (u,v) in E, u in X}. Starting from {s} and adding consequences computes that fixed point. Starting from the previous grounded state and removing nodes with zero surviving incoming support instead computes the greatest remaining fixed point inside the old state, which can contain unsupported cycles. Example: s->a, a->b, b->a; remove s->a. Both a and b still have support in each other but neither has a finite grounded derivation from s. AND/OR circuits are safe under their declared acyclic semantics; recursive dependencies require explicit fixed-point semantics and rules about external anchors. Do not generalize this monotone reachability statement to negation or probabilistic latent dynamics.

For deletions D, let O be old reachable set and A = O intersect descendants (including length zero) of all deleted edge targets in the **old** graph. Then:
- Every vertex in O minus A remains reachable: a path to such a vertex cannot have traversed a deleted edge.
- No new vertex can become reachable after deleting edges.
- Recover the new reachable part of A by seeding with s if in A plus targets in A of surviving edges from O minus A, and taking forward closure on surviving edges within A. Any surviving path entering A has such an entry (or starts there); conversely all such seeds are grounded. Union with O minus A is exact.

This is a simple specialized delete/rederive control, not new database theory. Strong incumbents: Gupta, Mumick and Subrahmanian, [Maintaining Views Incrementally (1993)](https://doi.org/10.1145/170036.170066); Hu, Motik and Horrocks, [Optimised Maintenance of Datalog Materialisations (2018)](https://arxiv.org/abs/1711.03987); Motik et al., [Maintenance of Datalog Materialisations Revisited (2019)](https://doi.org/10.1016/j.artint.2018.12.004) (recursive counting, optimized DRed and forward/backward methods). These are stronger controls than naive reference counts; no superiority over them claimed.

## Executed diagnostic

Use installed /var/lib/dpkg/status SHA256 2a1fc6f7beebf055979c7a2f45e5fea6837603c8b80f8bafb673b94dca0972bc, independently authored package declarations, same narrow singleton-name projection as prior note: ignore alternatives, versions, architecture and provider semantics; not a dependency solver. Package-origin withdrawal removes all outgoing graph edges of that package while retaining its node and all references from other packages. This is a grouped metadata withdrawal, not actual uninstallation, source byte deletion or a claim about package installability. All roots and all old-reachable origins with outgoing edges are enumerated, no cherry-picking. Graph: 1,398 nodes, 4,810 edges, four cyclic SCCs of sizes 6,2,2,2.

| Result | Count |
|---|---:|
| Root/origin withdrawal settings | 21,022 |
| Settings changing exact reachability | 7,789 |
| Naive support-pruning settings retaining false reachable nodes | 1,511 |
| Total false node memberships across settings | 6,009 |
| Exact local repair and forward restoration checks | 21,022/21,022 |
| Settings with strictly smaller affected region than old reachable set | 20,974 |
| Sum of old reachable-set sizes | 1,576,400 |
| Sum of affected-region sizes | 172,122 |

Example: adduser, withdrawal of passwd's outgoing declarations: 28 old reachable nodes, 2 grounded after withdrawal, 5 returned by naive pruning (gcc-14-base, libc6, libgcc-s1 are false survivors). Largest false survivor set 26 (ri root and ri origin withdrawn); exact state contains only seed, naive state 27. These are graph-membership errors under a declared exact model. The smaller region count is **not** measured work, latency, bytes or edge-device savings: the implementation precomputes old descendant sets for every origin, and scans boundary edges, retains adjacency and pays bookkeeping. No claim that this beats fresh traversal. In particular, full closure caching can be quadratic and must be charged.

Reproduce (Python 3, NetworkX 3.6.1; path is local, results depend on system metadata):

```python
from collections import Counter
from pathlib import Path
import re, hashlib
import networkx as nx
raw=Path('/var/lib/dpkg/status').read_bytes()
rows=[]
for block in raw.decode().split('\n\n'):
    fields={}
    for line in block.splitlines():
        if line and not line[0].isspace() and ': ' in line:
            k,v=line.split(': ',1); fields[k]=v
    if fields.get('Status')=='install ok installed' and 'Package' in fields:
        rows.append(fields)
names={f['Package'] for f in rows}
g=nx.DiGraph();g.add_nodes_from(sorted(names))
for f in rows:
    for key in ['Depends','Pre-Depends']:
        for part in f.get(key,'').split(','):
            if '|' in part: continue
            m=re.match(r'\s*([a-z0-9][a-z0-9+.-]*)',part)
            if m and m[1] in names: g.add_edge(f['Package'],m[1])
adj={u:set(g[u]) for u in g}
rev={u:set(g.predecessors(u)) for u in g}
def reach(s,withdraw=None):
    seen={s}; todo=[s]
    while todo:
        u=todo.pop()
        for v in (() if u==withdraw else adj[u]):
            if v not in seen: seen.add(v);todo.append(v)
    return seen
def prune(s,old,w):
    counts={v:len((rev[v]&old)-{w}) for v in old}
    live=set(old);todo=[v for v in old if v!=s and counts[v]==0]
    while todo:
        v=todo.pop();live.remove(v)
        if v==w: continue
        for u in adj[v]&live:
            counts[u]-=1
            if u!=s and counts[u]==0:todo.append(u)
    return live
regions={w:set().union(*(reach(v) for v in adj[w])) if adj[w] else set() for w in g}
def local(s,old,w):
    region=regions[w]&old
    outside=old-region
    boundary={v for v in region if (rev[v]&outside)-{w}}
    if s in region:boundary.add(s)
    live=set(boundary);todo=list(boundary)
    while todo:
        u=todo.pop()
        for v in (() if u==w else adj[u]&region):
            if v not in live:live.add(v);todo.append(v)
    return outside|live,len(region)
def restore(current,w):
    live=set(current);todo=[]
    if w in live:
        for v in adj[w]-live: live.add(v);todo.append(v)
    while todo:
        u=todo.pop()
        for v in adj[u]-live: live.add(v);todo.append(v)
    return live
results=Counter()
for s in sorted(g):
    old=reach(s)
    for w in sorted(old):
        if not adj[w]:continue
        exact=reach(s,w); naive=prune(s,old,w)
        corrected,scope=local(s,old,w)
        assert exact<=naive<=old
        assert corrected==exact and restore(corrected,w)==old
        results['cases']+=1
        results['exact_changes']+=exact!=old
        results['false_cases']+=bool(naive-exact)
        results['false_total']+=len(naive-exact)
        results['old_nodes']+=len(old)
        results['region_nodes']+=scope
        results['strictly_smaller']+=scope<len(old)
scc=[x for x in nx.strongly_connected_components(g)
     if len(x)>1 or any(g.has_edge(u,u) for u in x)]
print(hashlib.sha256(raw).hexdigest(),len(g),g.number_of_edges(),sorted(map(len,scc)),results)
```

## Mission connection and next move

A swarm needs two kinds of edge: hypothesis-generating links, which can form arbitrary loops, and grounded derivation support, which must admit finite source/rule witnesses (or explicitly specified recursive least-fixed-point semantics). Keep them distinct; when an external anchor is withdrawn, suspend affected conclusions until grounding is recovered. For the next public development panel, ask an independent author for a cyclic relation with two external anchors and one repeated-origin control; remove one then both anchors, restore one, verify historical pins, and require unknown if coverage is incomplete. Do not run or change the frozen single-removal criterion or any registered evaluation.

Higher-risk hypothesis: a worker can learn revision-sensitive boundary transfer operators for discovered cyclic regions, predicting the grounded closure from boundary interventions. A valid region macro must agree with exact grounded closure across withheld boundary and internal edits, reject unsupported positive feedback, preserve provenance and be cheaper after charging discovery, storage, invalidation and repair. SCC condensation and incremental Datalog are strong exact baselines, not latent achievements; the scientific result would be discovery of useful operators/regions from unstructured evolving inputs and measurable lifecycle gains, neither demonstrated here.
