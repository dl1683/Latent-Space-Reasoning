"""Public author-link development diagnostic; not semantic QA or comprehensive evidence gold."""
from scan import capture
from latent_operator import AtlasTransport,unit
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from collections import defaultdict
from importlib.metadata import version
import hashlib, json, pathlib


def evaluate(pkg):
    docs,gold=capture(pkg); ids=sorted(docs); gs=sorted(gold); ix={x:i for i,x in enumerate(ids)}
    pin=hashlib.sha256(json.dumps({k:docs[k] for k in ids},sort_keys=True).encode()).hexdigest()
    # Joint corpus feature basis; replace with pretrained encoder outputs in the main lane.
    vec=TfidfVectorizer(min_df=2,max_df=.8,ngram_range=(1,2),max_features=18000,sublinear_tf=True,stop_words='english')
    X=vec.fit_transform([docs[k] for k in ids]);svd=TruncatedSVD(128,random_state=7); Z=normalize(svd.fit_transform(X))
    world=AtlasTransport.fit(ids,Z,pin)
    Q=normalize(svd.transform(vec.transform([docs[k].split('\n\n')[0][:600] for k in gs])))
    # Count unusable zero-vector queries as failures, not dropped examples.
    qmap={k:q for k,q in zip(gs,Q)}; out={'documents':len(ids),'queries':len(gs),'labels':sum(map(len,gold.values())), 'pin':pin,'version':version(pkg if pkg!='sklearn' else 'scikit-learn'),'zero_queries':int(sum(np.linalg.norm(q)<=1e-12 for q in Q))}
    def picks(needs,budget,seen,prop):
        try:return {x['id'] for x in world.query(needs,budget,pin,seen,propagate=prop)['reads']}
        except ValueError:return set()
    for budget in [5,10,20]:
        result=defaultdict(int)
        for k in gs:
            g=set(gold[k]); a=picks([qmap[k]],budget,[k],False);b=picks([qmap[k]],budget,[k],True)
            result['direct_labels']+=len(a&g);result['transport_labels']+=len(b&g);result['direct_all']+=int(g<=a);result['transport_all']+=int(g<=b)
            result['gained_labels']+=len((b-a)&g);result['lost_labels']+=len((a-b)&g)
        out[f'single_{budget}']=dict(result)
    # Build compound diagnostic independently of scores, from author links. No learned planner claimed.
    ordered=sorted(gs,key=lambda k:hashlib.sha256(('pair-v1:'+k).encode()).hexdigest()); pairs=list(zip(ordered[::2],ordered[1::2])); result=defaultdict(int)
    for a,b in pairs:
        seen=[a,b];g=(set(gold[a])|set(gold[b]))-set(seen)
        if not g:continue
        needs=np.asarray([qmap[a],qmap[b]]); p=picks(needs.mean(0)[None,:],10,seen,False);d=picks(needs,10,seen,False);t=picks(needs,10,seen,True)
        result['tasks']+=1;result['labels']+=len(g)
        for name,got in [('pooled',p),('separate_direct',d),('separate_transport',t)]:
            result[name+'_labels']+=len(g&got);result[name+'_all']+=int(g<=got)
        result['transport_gained_vs_separate']+=len((t-d)&g);result['transport_lost_vs_separate']+=len((d-t)&g)
    out['compound_10']=dict(result)
    return out

if __name__=='__main__':
    out={}
    for pkg in ['networkx','scipy','sklearn','pandas','matplotlib']:
        out[pkg]=evaluate(pkg);print(pkg,json.dumps(out[pkg]),flush=True)
    pathlib.Path('results.json').write_text(json.dumps(out,indent=2)+'\n')
