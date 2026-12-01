"""Diagnostic of residual-norm stopping; author links are incomplete evidence labels."""
from scan import capture
from latent_operator import AtlasTransport
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from collections import defaultdict
import numpy as np,json,pathlib

def run(pkg):
    docs,gold=capture(pkg);ids=sorted(docs);gs=sorted(gold);ix={x:i for i,x in enumerate(ids)}
    vec=TfidfVectorizer(min_df=2,max_df=.8,ngram_range=(1,2),max_features=18000,sublinear_tf=True,stop_words='english')
    X=vec.fit_transform([docs[k] for k in ids]);svd=TruncatedSVD(128,random_state=7);Z=normalize(svd.fit_transform(X));world=AtlasTransport.fit(ids,Z,'dev')
    Q=normalize(svd.transform(vec.transform([docs[k].split('\n\n')[0][:600] for k in gs])))
    # Hold candidate policy fixed; test residual thresholds as diagnostics, not tuned operating points.
    counts={str(t):{'stopped':0,'stopped_missing':0,'labels_missing_at_stop':0,'reads_at_stop':0} for t in [.1,.25,.5]}; n=0; valid=0
    for k,q in zip(gs,Q):
        n+=1
        if np.linalg.norm(q)<=1e-12:continue
        valid+=1; target=set(gold[k]);rank=world.query([q],40,'dev',[k])['reads'];seen=[];span=[];pending=set(counts)
        # Incremental orthogonal Gram-Schmidt, with reorthogonalization.
        residual=q.copy()
        for j,item in enumerate(rank,1):
            x=Z[ix[item['id']]].copy()
            for _ in range(2):
                for u in span:x-=np.dot(x,u)*u
            norm=np.linalg.norm(x)
            if norm>1e-10:
                u=x/norm;span.append(u);residual-=np.dot(residual,u)*u
            seen.append(item['id']);r=np.linalg.norm(residual)
            for t in list(pending):
                if r<=float(t):
                    c=counts[t];missing=len(target-set(seen));c['stopped']+=1;c['stopped_missing']+=int(missing>0);c['labels_missing_at_stop']+=missing;c['reads_at_stop']+=j;pending.remove(t)
            if not pending:break
    return {'queries':n,'nonzero_queries':valid,'max_reads':40,'thresholds':counts}
if __name__=='__main__':
    out={}
    for pkg in ['networkx','scipy','sklearn','pandas','matplotlib']:
        out[pkg]=run(pkg);print(pkg,json.dumps(out[pkg]),flush=True)
    pathlib.Path('coverage_results.json').write_text(json.dumps(out,indent=2)+'\n')
