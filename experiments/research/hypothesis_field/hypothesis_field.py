"""Exploratory follow-up; different third-party package families untouched by first pilot."""
from binding_field import *
import importlib.util

PACKAGES=('networkx','jinja2','requests','yaml','PIL','matplotlib')

def records(paths,root):
    for p in sorted(paths):
        for name,items,lex in extract(p):
            pairs=list(itertools.combinations(range(len(items)),2))
            X=[features(name,items[i][0],items[j][0],lex) for i,j in pairs]
            y=np.array([items[i][1]==items[j][1] for i,j in pairs]); lexical=np.array([x['same_lexical_function'] for x in X],bool)
            yield (X,y,len(items),str(p.relative_to(root)),lexical)

def summary_features(X):
    # Whole-group features are functions of token observations, not oracle labels.
    agg=defaultdict(list)
    for row in X:
        for k,v in row.items():agg[k].append(v)
    out={'n_pairs':len(X)}
    for k,values in agg.items():out['mean:'+k]=sum(values)/len(X);out['max:'+k]=max(values)
    return out

def label(g):
    if np.all(g[1]):return 'all'
    if np.array_equal(g[1],g[4]):return 'lex'
    return 'other'

def masks(y,n):
    m=np.eye(n,dtype=bool)
    for v,(i,j) in zip(y,itertools.combinations(range(n),2)):m[i,j]=m[j,i]=v
    return m

def score(gs,vec,model,hv,hm):
    totals=Counter(); report=defaultdict(Counter)
    for g in gs:
        X,y,n,_,lexical=g; allsame=np.ones(len(y),bool)
        p=model.predict_proba(vec.transform(X))[:,1]; projected=exact_projection(p,n)
        h=hm.predict(hv.transform([summary_features(X)]))[0]
        pred={'all':allsame,'lex':lexical,'pairwise_MAP':projected,'whole_hypothesis':{'all':allsame,'lex':lexical,'other':projected}[h]}
        if h=='other':totals['fallback']+=1
        totals['groups']+=1;totals['edits']+=n;totals['mixed']+=int(not np.all(y));totals['candidate_coverage']+=int(label(g)!='other')
        gold=masks(y,n)
        for k,v in pred.items():
            report[k]['groups']+=int(np.array_equal(y,v));report[k]['masks']+=int((masks(v,n)==gold).all(1).sum());report[k]['mixed_groups']+=int(not np.all(y) and np.array_equal(y,v))
    return dict(totals=totals,methods=report)

def main():
    std=pathlib.Path(sysconfig.get_path('stdlib'))
    paths=[p for p in std.rglob('*.py') if not any(x in {'site-packages','dist-packages','__pycache__','test','tests','idlelib','tkinter','turtledemo'} for x in p.relative_to(std).parts)]
    tr=list(records(paths,std)); X=[x for g in tr for x in g[0]];y=np.concatenate([g[1] for g in tr]);v=DictVectorizer();m=LogisticRegression(C=1,max_iter=600,random_state=0).fit(v.fit_transform(X),y)
    hv=DictVectorizer();hm=LogisticRegression(C=1,max_iter=600,random_state=0,class_weight='balanced').fit(hv.fit_transform([summary_features(g[0]) for g in tr]),[label(g) for g in tr]);print('train',len(tr),Counter(label(g) for g in tr),flush=True)
    results={}; alltest=[]
    for pkg in PACKAGES:
        spec=importlib.util.find_spec(pkg)
        if not spec or not spec.origin: raise RuntimeError(pkg)
        root=pathlib.Path(spec.origin).parent
        paths=[p for p in root.rglob('*.py') if not any(x in {'test','tests','__pycache__'} for x in p.relative_to(root).parts)]
        gs=list(records(paths,root));alltest+=gs;results[pkg]=score(gs,v,m,hv,hm);print(pkg,results[pkg],flush=True)
    results['ALL']=score(alltest,v,m,hv,hm)
    print(json.dumps(results,indent=2));pathlib.Path('hypothesis_field_results.json').write_text(json.dumps(results,indent=2)+'\n')
if __name__=='__main__':main()
