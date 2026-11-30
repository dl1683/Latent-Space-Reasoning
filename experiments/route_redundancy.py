"""Independent public-metadata diagnostic; no LSR model or held material.
Usage: python route_redundancy.py [path/to/dpkg/status]
"""
import hashlib
import re
import sys
from pathlib import Path
from collections import Counter
import networkx as nx


def digest(x):
    return hashlib.sha256(x.encode()).hexdigest()


def parse(path):
    rows = []
    for para in path.read_text().split('\n\n'):
        fields = {}
        for line in para.splitlines():
            if line.startswith((' ', '\t')):
                continue  # these selected fields are single-line in this snapshot
            if ': ' in line:
                k, v = line.split(': ', 1)
                fields[k] = v
        if fields.get('Status') == 'install ok installed':
            rows.append((fields['Package'], fields['Version'], fields.get('Depends', ''), fields.get('Pre-Depends', '')))
    assert len({r[0] for r in rows}) == len(rows), 'multiarch duplicates require disambiguation'
    g = nx.DiGraph()
    g.add_nodes_from(sorted(r[0] for r in rows))
    ignored = Counter()
    for src, version, depends, pre in sorted(rows):
        for clause in ','.join(filter(None, (depends, pre))).split(','):
            clause = clause.strip()
            if not clause:
                continue
            if '|' in clause:
                ignored['alternative_clause'] += 1
                continue
            m = re.fullmatch(r'([a-z0-9][a-z0-9+.-]*)(?::[a-z0-9-]+)?(?:\s*\([^()]+\))?', clause)
            if not m:
                raise ValueError(clause)
            dest = m[1]
            if dest not in g:
                ignored['absent_name'] += 1
                continue
            if dest != src:
                g.add_edge(src, dest)
    return g, digest(repr(sorted(rows))), ignored


def run(path):
    g, pin, ignored = parse(path)
    nx.set_edge_attributes(g, 1, 'capacity')
    eligible = []
    for src in sorted(g, key=digest):
        ds = nx.single_source_shortest_path_length(g, src)
        targets = [v for v, d in ds.items() if d >= 2]
        if len(targets) >= 10:
            eligible.append((src, sorted(targets, key=digest)[:12]))
    counts = Counter()
    example = None
    for src, targets in eligible[:40]:
        for dst in targets:
            path0 = nx.shortest_path(g, src, dst)
            n = len(path0)-1
            edge = (path0[0], path0[1])
            sub = g.copy()
            sub.remove_edge(*edge)
            after = nx.shortest_path_length(sub, src, dst) if nx.has_path(sub, src, dst) else None
            counts['pairs'] += 1
            if after is None:
                counts['first_edge_necessary'] += 1
            elif after == n:
                counts['first_edge_removal_same_distance'] += 1
            else:
                assert after > n
                counts['first_edge_removal_longer_distance'] += 1
                if example is None:
                    example = (path0, nx.shortest_path(sub, src, dst))
            # Exact minimum edge cut over the full graph, independently check
            # all single-edge removals along one path when cut size >=2.
            # Other edges cannot destroy that path, so these suffice.
            cut, (left, right) = nx.minimum_cut(g, src, dst, capacity='capacity')
            cut_edges = [(a,b) for a in left for b in g[a] if b in right]
            assert len(cut_edges) == cut
            h = g.copy(); h.remove_edges_from(cut_edges)
            assert not nx.has_path(h, src, dst)
            assert all(nx.has_path(nx.subgraph_view(g, filter_edge=lambda a,b,e=e:(a,b)!=e), src, dst) for e in zip(path0,path0[1:])) == (cut >= 2)
            # Every edge of a minimum cut is pivotal given the other cut edges removed.
            # Check restoring exactly each edge, leaving other cut edges absent.
            for e in cut_edges:
                h.add_edge(*e)
                assert nx.has_path(h, src, dst)
                h.remove_edge(*e)
                counts['conditional_restore_checks'] += 1
            counts[f'cut_{cut}'] += 1
    print('pin',pin,'networkx',nx.__version__,'nodes',len(g),'edges',g.number_of_edges(),'ignored',dict(ignored),'eligible_sources',len(eligible))
    print('counts',dict(sorted(counts.items())))
    print('example',example)


if __name__ == '__main__':
    run(Path(sys.argv[1] if len(sys.argv)>1 else '/var/lib/dpkg/status'))
