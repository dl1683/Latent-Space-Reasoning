"""V0: jointly encoded, persistent dependency reasoning. Not an LLM or general text encoder.

Requires numpy and packaging. Scope: named base Requires-Dist dependencies under a
frozen PEP 508 environment, ignoring requested extras and version resolution.
"""
import argparse
import hashlib
import importlib.metadata as metadata
import json
import sys
from collections import deque
from pathlib import Path

import numpy as np
from packaging.markers import default_environment
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

MAX_HOPS = 4


def canonical(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode('utf-8')


def digest(obj):
    return hashlib.sha256(canonical(obj)).hexdigest()


def capture(root='jupyterlab'):
    """Capture every dependency declaration in the installed base dependency closure."""
    env = {**default_environment(), 'extra': ''}
    installed = {canonicalize_name(d.metadata['Name']): d for d in metadata.distributions() if d.metadata.get('Name')}
    root = canonicalize_name(root)
    queue, docs = [root], {}
    while queue:
        name = queue.pop()
        if name in docs:
            continue
        if name not in installed:
            raise ValueError(f'missing installed manifest: {name}; capture cannot establish closed corpus')
        d = installed[name]
        raw = d.read_text('METADATA')
        if raw is None:
            raise ValueError(f'METADATA unavailable: {name}')
        reqs = list(d.requires or [])
        docs[name] = {'name': name, 'version': d.version, 'metadata_text_sha256': hashlib.sha256(raw.encode('utf-8')).hexdigest(), 'requires_dist': reqs}
        for line in reqs:
            r = Requirement(line)
            if r.marker is None or r.marker.evaluate(env):
                queue.append(canonicalize_name(r.name))
    return {'schema': 1, 'root': root, 'environment': env, 'documents': [docs[k] for k in sorted(docs)]}


def encode(corpus):
    """One global relation matrix over the whole selected corpus; no chunk embeddings."""
    if corpus['schema'] != 1:
        raise ValueError('unknown corpus schema')
    names = sorted(canonicalize_name(d['name']) for d in corpus['documents'])
    index = {n: i for i, n in enumerate(names)}
    if len(names) != len(index) or not names:
        raise ValueError('duplicate or empty document names')
    A = np.zeros((len(names), len(names)), dtype=np.float64)
    witnesses = {}
    excluded = {(canonicalize_name(x['source']), x['ordinal']) for x in corpus.get('withdrawn', [])}
    for d in corpus['documents']:
        a = canonicalize_name(d['name'])
        for ordinal, line in enumerate(d['requires_dist']):
            if (a,ordinal) in excluded:
                continue
            r = Requirement(line)
            if r.marker is not None and not r.marker.evaluate(corpus['environment']):
                continue
            b = canonicalize_name(r.name)
            if b not in index:
                raise ValueError(f'active target outside corpus: {a} -> {b}')
            A[index[a], index[b]] = 1
            witnesses.setdefault((a,b), {'source': a, 'version': d['version'], 'requires_dist_ordinal': ordinal, 'requires_dist': line, 'metadata_text_sha256': d['metadata_text_sha256']})
    return names, A, witnesses


def save_npz(path, **fields):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Immutable generation files: refuse overwrite; no claim of crash-safe publication.
    with path.open('xb') as f:
        np.savez_compressed(f, **fields)


def build(corpus, anchor_path):
    names, A, _ = encode(corpus)
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    # Preserve the full spectrum for query-blind refinement. No original source text
    # is necessary after construction. The exact source archive remains separate.
    save_npz(anchor_path, names=np.asarray(names), U=U, s=s, Vt=Vt, corpus_digest=np.asarray(digest(corpus)), A=A)
    return {'documents': len(names), 'active_edges': int(A.sum()), 'numerical_rank': int(np.linalg.matrix_rank(A)), 'corpus_digest': digest(corpus)}


def refine(anchor_path, state_path, rank):
    """Publish a candidate of chosen rank; certify against all encoded relationships, not questions."""
    with np.load(anchor_path, allow_pickle=False) as a:
        names, U, s, Vt, A = (a[k] for k in ('names','U','s','Vt','A'))
        pin = str(a['corpus_digest'])
    if not 1 <= rank <= len(s):
        raise ValueError('rank outside anchor')
    L = U[:, :rank] * np.sqrt(s[:rank])
    R = np.sqrt(s[:rank])[:, None] * Vt[:rank, :]
    T = R @ L
    approx = L @ R
    # Real-arithmetic telescoping bound, both directions, all <= MAX_HOPS.
    # Floating-point accumulation is NOT formally certified. The empirical
    # integer-count parity suite checks this implementation on the public corpus.
    err = max(float(np.linalg.norm(A - approx, ord=k)) for k in (1, np.inf))
    beta = max(1., *(float(np.linalg.norm(x, ord=k)) for x in (A, approx) for k in (1, np.inf)))
    bound = err * sum(k * beta ** (k-1) for k in range(1, MAX_HOPS+1))
    # Leave a generous numerical margin. This is an admission heuristic, not a
    # general floating-point proof. Reject nonfinite or excessive path counts.
    ready = bool(np.isfinite(bound) and bound < .01 and sum(beta**k for k in range(1, MAX_HOPS+1)) < 1e10)
    save_npz(state_path, names=names, L=L, R=R, T=T, corpus_digest=np.asarray(pin), rank=np.asarray(rank), error_bound=np.asarray(bound), ready=np.asarray(ready), max_hops=np.asarray(MAX_HOPS))
    return {'rank':rank, 'residual':err, 'real_arithmetic_bound':bound, 'admitted':ready, 'source_replays':0}


def maintain(anchor_path, directory, initial_rank=8):
    """Query-blind rank refinement: double rank until the global residual gate accepts."""
    directory = Path(directory)
    with np.load(anchor_path, allow_pickle=False) as a:
        n = len(a['s'])
        cap = max(1, int(np.linalg.matrix_rank(a['A'])))
    rank = min(initial_rank, cap)
    if rank < 1:
        raise ValueError('rank must be positive')
    trace = []
    while True:
        path = directory / f'world-r{rank}.npz'
        r = refine(anchor_path, path, rank)
        trace.append({**r, 'state': path.name})
        if r['admitted']:
            return trace
        if rank == n:
            raise ValueError('no candidate passed; leave world unavailable')
        rank = min(n, cap if rank < cap and rank*2 > cap else rank*2)


class World:
    """Resident, reusable numerical world. Input is a structured harness tool call."""
    def __init__(self, state_path):
        with np.load(state_path, allow_pickle=False) as w:
            self.names = w['names'].tolist(); self.L,self.R,self.T = (w[k] for k in ('L','R','T'))
            self.pin, self.rank, self.ready, self.max_hops = str(w['corpus_digest']), int(w['rank']), bool(w['ready']), int(w['max_hops'])
        self.index = {name:i for i,name in enumerate(self.names)}

    def query(self, root, hops=4, direction='dependencies', diagnostic=False, ablate=False):
        """Latent recurrence and one final numerical readout; never open corpus/anchor."""
        if not self.ready and not diagnostic:
            raise ValueError('unadmitted representation; run maintenance first')
        if not isinstance(hops,int) or isinstance(hops,bool) or not 1 <= hops <= self.max_hops:
            raise ValueError('hops outside tested domain')
        L,R,T = self.L,self.R,self.T
        if direction == 'dependents':
            L,R,T = R.T,L.T,T.T
        elif direction != 'dependencies':
            raise ValueError('unknown direction')
        root = canonicalize_name(root)
        if root not in self.index:
            raise ValueError('unknown source name')
        z = L[self.index[root]].copy()
        total = z.copy()
        for _ in range(1,hops):
            z = np.zeros_like(z) if ablate else z @ T
            total += z
        values = total @ R  # one decode, after latent recurrence
        if not np.isfinite(values).all() or np.max(np.abs(values)) > 1e10:
            raise ValueError('invalid numerical readout')
        counts = np.rint(values).astype(np.int64)
        if self.ready and not ablate and (np.min(counts) < 0 or np.max(np.abs(values-counts)) > .01):
            raise ValueError('readout outside numerical guard')
        targets = {name:int(c) for name,c in zip(self.names,counts) if c>0}
        return {'corpus_digest':self.pin, 'root':root, 'direction':direction, 'hops':hops, 'rank':self.rank, 'admitted':self.ready and not ablate, 'latent_updates':hops-1, 'readouts':1, 'targets':targets, 'source_replays':0}


def latent_read(state_path, root, hops=4, direction='dependencies', diagnostic=False, ablate=False):
    return World(state_path).query(root,hops,direction,diagnostic,ablate)


def ordinary_graph(corpus):
    """Compile once for the warm exact comparator."""
    names, _, witnesses = encode(corpus)
    forward = {n:[] for n in names}; reverse = {n:[] for n in names}
    for a,b in witnesses:
        forward[a].append(b);reverse[b].append(a)
    return {'dependencies':forward,'dependents':reverse}


def ordinary(graph, root, hops, direction='dependencies'):
    """Strong exact comparator: warm graph, BFS by depth, not latent matrix powers."""
    adjacency = graph[direction]
    visited = {root:0}; queue=deque([root]); found=set()
    while queue:
        u=queue.popleft(); depth=visited[u]
        if depth>=hops: continue
        for v in adjacency[u]:
            found.add(v)
            if v not in visited:
                visited[v]=depth+1;queue.append(v)
    return found


def witness(corpus, result, target):
    """Optional post-readout path audit. Cannot fill or change a latent answer."""
    if digest(corpus)!=result['corpus_digest']:
        raise ValueError('wrong corpus version for witness')
    target=canonicalize_name(target)
    if target not in result['targets'] or not result['admitted']:
        raise ValueError('target not asserted by admitted latent state')
    names,_,w=encode(corpus); root=result['root']; direction=result['direction']; hops=result['hops']
    q=deque([(root, [])]); seen={(root,0)}
    while q:
        u,path=q.popleft()
        if len(path)==hops: continue
        for a,b in w:
            x,y=(a,b) if direction=='dependencies' else (b,a)
            if x!=u: continue
            p=path+[w[(a,b)]]
            if y==target: return p
            if (y,len(p)) not in seen:
                seen.add((y,len(p)));q.append((y,p))
    raise ValueError('latent assertion not supported; refuse, never replace answer')


def evaluate(corpus, state_path, diagnostic=False, ablate=False):
    graph=ordinary_graph(corpus);names=sorted(graph['dependencies']);world=World(state_path);pin=digest(corpus)
    if world.pin!=pin or world.names!=names: raise ValueError('wrong corpus version')
    answers=pairs=correct=exact=positives=tp=fp=fn=0
    per_hop={}
    for h in range(1,MAX_HOPS+1):
        stats={'exact':0,'queries':0,'tp':0,'fp':0,'fn':0}
        for direction in ('dependencies','dependents'):
            for root in names:
                result=world.query(root,h,direction,diagnostic=diagnostic,ablate=ablate)
                pred=set(result['targets']);gold=ordinary(graph,root,h,direction)
                answers+=1;pairs+=len(names);correct+=len(names)-len(pred^gold);exact+=int(pred==gold)
                positives+=len(gold);tp+=len(pred&gold);fp+=len(pred-gold);fn+=len(gold-pred)
                stats['exact']+=int(pred==gold);stats['queries']+=1;stats['tp']+=len(pred&gold);stats['fp']+=len(pred-gold);stats['fn']+=len(gold-pred)
        per_hop[str(h)]=stats
    return {'queries':answers,'exact_sets':exact,'pair_decisions':pairs,'correct_pairs':correct,'positive_pairs':positives,'tp':tp,'fp':fp,'fn':fn,'per_hop':per_hop}


def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='cmd',required=True)
    a=sub.add_parser('capture');a.add_argument('corpus');a.add_argument('--root',default='jupyterlab')
    a=sub.add_parser('build');a.add_argument('corpus');a.add_argument('anchor')
    a=sub.add_parser('maintain');a.add_argument('anchor');a.add_argument('directory');a.add_argument('--initial-rank',type=int,default=8)
    a=sub.add_parser('serve');a.add_argument('state')
    a=sub.add_parser('query');a.add_argument('state');a.add_argument('root');a.add_argument('--hops',type=int,default=4);a.add_argument('--direction',choices=['dependencies','dependents'],default='dependencies')
    a=sub.add_parser('witness');a.add_argument('corpus');a.add_argument('state');a.add_argument('root');a.add_argument('target');a.add_argument('--hops',type=int,default=4);a.add_argument('--direction',choices=['dependencies','dependents'],default='dependencies')
    a=sub.add_parser('evaluate');a.add_argument('corpus');a.add_argument('state');a.add_argument('--diagnostic',action='store_true');a.add_argument('--ablate',action='store_true')
    a=p.parse_args(); corpus=json.loads(Path(a.corpus).read_text()) if hasattr(a,'corpus') and a.cmd!='capture' else None
    if a.cmd=='capture':
        corpus=capture(a.root);Path(a.corpus).write_bytes(canonical(corpus));out={'documents':len(corpus['documents']),'corpus_digest':digest(corpus)}
    elif a.cmd=='build':out=build(corpus,a.anchor)
    elif a.cmd=='maintain':out=maintain(a.anchor,a.directory,a.initial_rank)
    elif a.cmd=='serve':
        world=World(a.state)
        if not world.ready: raise ValueError('unadmitted representation')
        for line in sys.stdin:
            try:
                req=json.loads(line)
                if not isinstance(req,dict) or set(req)-{'root','hops','direction'}:
                    raise ValueError('invalid query fields')
                out={'ok':True,'result':world.query(**req)}
            except (ValueError,TypeError,KeyError) as e:
                out={'ok':False,'error':str(e)}
            print(json.dumps(out,sort_keys=True),flush=True)
        return
    elif a.cmd=='query':out=latent_read(a.state,a.root,a.hops,a.direction)
    elif a.cmd=='witness':out=witness(corpus,latent_read(a.state,a.root,a.hops,a.direction),a.target)
    else:out=evaluate(corpus,a.state,a.diagnostic,a.ablate)
    print(json.dumps(out,indent=2,sort_keys=True))


if __name__=='__main__':main()
