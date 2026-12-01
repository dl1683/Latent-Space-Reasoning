"""Executed V0 regression and public-corpus parity checks, no model or held data."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter
import numpy as np
import joint_world as j


def main():
    root=Path(__file__).resolve().parent
    corpus=json.loads((root/'corpus.json').read_text()); names,A,w=j.encode(corpus)
    pin=j.digest(corpus)
    assert len(names)==81 and int(A.sum())==138 and pin=='8811c5d565ea30124b89e4faefda1c315f17f74f5c90d2f70bd08b4c1fbccc8e'
    state=root/'states/world-r34.npz'; world=j.World(state); graph=j.ordinary_graph(corpus)
    cases=[(name,h,d) for name in names for h in range(1,5) for d in ('dependencies','dependents')]
    exact_count_checks=0
    # Separate integer adjacency-list DP oracle for walk counts. No floating matrix powers.
    for name,h,d in cases:
        cur={name:1}; total={}
        for _ in range(h):
            nxt={}
            for u,count in cur.items():
                for v in graph[d][u]:nxt[v]=nxt.get(v,0)+count
            for v,count in nxt.items():total[v]=total.get(v,0)+count
            cur=nxt
        r=world.query(name,h,d)
        assert r['targets']==total and set(r['targets'])==j.ordinary(graph,name,h,d)
        assert r['latent_updates']==h-1 and r['readouts']==1 and r['source_replays']==0
        exact_count_checks+=len(names)
    # The public first candidate must not be served.
    try:j.World(root/'states/world-r8.npz').query('jupyterlab');raise AssertionError('unadmitted accepted')
    except ValueError:pass
    # Every positive answer for one real four-hop task has an exact path witness.
    result=world.query('jupyterlab'); audit_count=0
    for t in result['targets']:
        p=j.witness(corpus,result,t); assert 1<=len(p)<=4
        assert p[0]['source']=='jupyterlab'
        audit_count+=1
    # Source-withdrawal scenario, not an actual published package change.
    edge=('argon2-cffi','argon2-cffi-bindings'); rec=w[edge]
    revision={**corpus,'parent_corpus_digest':pin,'withdrawn':[{'source':edge[0],'ordinal':rec['requires_dist_ordinal']}],'scenario':'hypothetical declaration withdrawal'}
    with tempfile.TemporaryDirectory() as tmp:
        td=Path(tmp); j.build(revision,td/'anchor.npz'); trace=j.maintain(td/'anchor.npz',td/'revised')
        revised=td/'revised'/trace[-1]['state']; v=j.World(revised); g=j.ordinary_graph(revision)
        assert v.pin!=pin and v.ready
        changed=0; rev_count=0
        for name,h,d in cases:
            r=v.query(name,h,d); old=world.query(name,h,d)
            assert set(r['targets'])==j.ordinary(g,name,h,d)
            changed+=int(set(r['targets'])!=set(old['targets']));rev_count+=len(names)
        assert changed>0 and 'argon2-cffi-bindings' not in v.query('argon2-cffi')['targets']
        assert 'argon2-cffi-bindings' in world.query('argon2-cffi')['targets']
        try:j.witness(revision,result,next(iter(result['targets'])));raise AssertionError('wrong pin accepted')
        except ValueError:pass
        # Independent process sees only code and persisted state. Two queries and
        # one malformed request; corpus and anchor are not in its working directory.
        import shutil
        iso=td/'isolated';iso.mkdir();shutil.copy2(root/'joint_world.py',iso/'joint_world.py');shutil.copy2(state,iso/'world.npz')
        requests=[{'root':'jupyterlab','hops':4},{'root':'traitlets','direction':'dependents','hops':3},{'root':'jupyterlab','diagnostic':True},{'root':'not-in-corpus'}]
        p=subprocess.run([sys.executable,'joint_world.py','serve','world.npz'],cwd=iso,input=''.join(json.dumps(q)+'\n' for q in requests),text=True,capture_output=True,check=True,timeout=20,env={**os.environ,'OPENBLAS_NUM_THREADS':'1'})
        replies=[json.loads(x) for x in p.stdout.splitlines()];assert len(replies)==4 and not replies[-1]['ok'] and not replies[-2]['ok']
        for q,r in zip(requests[:2],replies[:2]):assert r['ok'] and r['result']==world.query(**q)
        assert sorted(x.name for x in iso.iterdir())==['joint_world.py','world.npz']
    # Exploratory warm timings, same query cases, exclude ingestion and I/O.
    # The latent path includes integer readout and a receipt; comparator returns sets.
    times={'latent':[],'exact_bfs':[]}
    for _ in range(5):
        t=perf_counter()
        for n,h,d in cases:world.query(n,h,d)
        times['latent'].append(perf_counter()-t)
        t=perf_counter()
        for n,h,d in cases:j.ordinary(graph,n,h,d)
        times['exact_bfs'].append(perf_counter()-t)
    report={'corpus_digest':pin,'integer_walk_count_checks':exact_count_checks,'witness_paths':audit_count,'revision_pair_checks':rev_count,'changed_query_sets':changed,'revision_rank':v.rank,'separate_process_requests':2,'invalid_query_refused':True,'warm_median_ms_per_query':{k:float(np.median(x)*1000/len(cases)) for k,x in times.items()},'active_numeric_bytes':world.L.nbytes+world.R.nbytes+world.T.nbytes,'dense_graph_numeric_bytes':A.nbytes,'raw_metadata_dependency_records':sum(len(d['requires_dist']) for d in corpus['documents'])}
    (root/'test_results.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()
