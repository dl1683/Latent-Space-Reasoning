"""Independent public-development pilot: learn edit coupling from lexical observations.
Uses installed CPython standard library, not any frozen LSR material. No pretrained model.
An independently implemented symtable-based oracle labels same-name ast.Name occurrences.
"""
import ast, symtable, tokenize, io, keyword, pathlib, sysconfig, hashlib, itertools, json, time, sys
from collections import defaultdict, Counter
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn import __version__ as sklearn_version

BAD=(ast.ClassDef,ast.Lambda,ast.ListComp,ast.SetComp,ast.DictComp,ast.GeneratorExp)
FDEF=(ast.FunctionDef,ast.AsyncFunctionDef)

def extract(path):
    try:
        with tokenize.open(path) as f: src=f.read()
        tree=ast.parse(src); table=symtable.symtable(src,str(path),'exec')
        toks=list(tokenize.generate_tokens(io.StringIO(src).readline))
    except (SyntaxError, UnicodeError, OSError, tokenize.TokenError): return []
    # Tokenizer-only structural annotations. No AST/symtable features are exposed to learner.
    stack=[-1]; pending_def=False; stack_func=[-1]; current_def=-1; locations={}; lex=[]
    for tok in toks:
        typ, val, pos, _, _=tok
        if typ==tokenize.INDENT:
            stack.append(len(lex)); stack_func.append(current_def if pending_def else stack_func[-1]); pending_def=False
        elif typ==tokenize.DEDENT:
            if len(stack)>1: stack.pop(); stack_func.pop()
        if typ==tokenize.NAME and val=='def': current_def=len(lex); pending_def=True
        if typ==tokenize.NEWLINE and pending_def and not (len(lex)>0 and lex[-1][0]==':'):
            pending_def=False # one-line defs not tracked by this heuristic
        if typ==tokenize.NAME:
            cat=val if keyword.iskeyword(val) else 'NAME'
        elif typ==tokenize.OP: cat=val
        else: cat=tokenize.tok_name[typ]
        locations[pos]=(len(lex),len(stack)-1,stack[-1],stack_func[-1]); lex.append((cat,val,typ))
    groups=[]
    def walk_func(node, st, ancestors):
        # Reject complex lexical scopes entirely at enclosing top-level function, not selectively by label.
        bindings=defaultdict(list)
        def visit(n, scope, chain):
            if isinstance(n,FDEF):
                child=[s for s in scope.get_children() if s.get_name()==n.name and s.get_lineno()==n.lineno and str(s.get_type())=='function']
                if len(child)!=1: raise ValueError('scope mapping')
                for b in n.body: visit(b,child[0],chain+[scope])
                return
            if isinstance(n,ast.Name):
                try: s=scope.lookup(n.id)
                except KeyError: raise ValueError('missing symbol')
                if s.is_global(): owner=('module',)
                elif s.is_local(): owner=(scope.get_lineno(),scope.get_name())
                elif s.is_free() or s.is_nonlocal():
                    owner=None
                    for a in reversed(chain):
                        if n.id in a.get_identifiers() and a.lookup(n.id).is_local(): owner=(a.get_lineno(),a.get_name());break
                    if owner is None: raise ValueError('unresolved free')
                else: raise ValueError('unknown symbol')
                # AST columns are UTF8 bytes, tokenizer uses characters.
                line=lines[n.lineno-1]; col=len(line.encode('utf8')[:n.col_offset].decode('utf8'))
                item=locations.get((n.lineno,col))
                if item is None or lex[item[0]][1]!=n.id: raise ValueError('token mapping')
                bindings[n.id].append((item,owner))
            for c in ast.iter_child_nodes(n): visit(c,scope,chain)
        for b in node.body: visit(b,st,ancestors)
        for name,items in bindings.items():
            if 3<=len(items)<=9 and len({item[0][3] for item in items})>=2:
                items.sort(); groups.append((name,items,lex))
    lines=src.splitlines()
    for n in tree.body:
        if not isinstance(n,FDEF) or not any(isinstance(x,FDEF) and x is not n for x in ast.walk(n)) or any(isinstance(x,BAD) for x in ast.walk(n)):continue
        if any(getattr(x,'type_params',[]) for x in ast.walk(n)):continue
        children=[s for s in table.get_children() if s.get_name()==n.name and s.get_lineno()==n.lineno and str(s.get_type())=='function']
        if len(children)!=1:continue
        before=len(groups)
        try:walk_func(n,children[0],[])
        except ValueError:del groups[before:]
    return groups

def features(name,a,b,lex):
    i,di,bi,fi=a; j,dj,bj,fj=b
    out={'distance_log':float(np.log1p(j-i)),'same_indent':int(di==dj),'indent_difference':abs(di-dj),'same_block':int(bi==bj),'same_lexical_function':int(fi==fj),'depth_a':di,'depth_b':dj}
    for side,k in [('a',i),('b',j)]:
        for d in range(-6,7):
            if k+d<0 or k+d>=len(lex):continue
            cat,val,typ=lex[k+d]; out[f'{side}:{d}:'+('TARGET' if typ==tokenize.NAME and val==name else cat)]=1
    for cat in ('def','global','nonlocal','INDENT','DEDENT','return'):
        out['between:'+cat]=float(np.log1p(sum(x[0]==cat for x in lex[i:j])))
    return out

def partitions(n):
    def rec(a):
        if len(a)==n: yield tuple(a);return
        for j in range(max(a)+2): yield from rec(a+[j])
    yield from rec([0])

def partition_matrix(n):
    pairs=list(itertools.combinations(range(n),2))
    if n not in PART: PART[n]=np.array([[a[i]==a[j] for i,j in pairs] for a in partitions(n)],dtype=np.float32)
    return PART[n]

def exact_projection(p,n):
    # MAP over unlabeled partitions for the learned pairwise factor model.
    pairs=list(itertools.combinations(range(n),2)); logit=np.log(np.clip(p,1e-6,1-1e-6)/np.clip(1-p,1e-6,1-1e-6))
    # Vectorized enumeration; max group size capped before training/evaluation.
    P=partition_matrix(n)
    return P[np.argmax(P@logit)].astype(bool)
PART={}

def main():
    std=pathlib.Path(sysconfig.get_path('stdlib'))
    # Independently authored source files; group by top-level package/file, no same family in both splits.
    paths=sorted(p for p in std.rglob('*.py') if not any(x in {'site-packages','dist-packages','__pycache__','test','tests','idlelib','tkinter','turtledemo'} for x in p.relative_to(std).parts))
    data={'train':[],'test':[]}; files={'train':set(),'test':set()}; families={'train':set(),'test':set()}; hashes=[]
    for p in paths:
        rel=str(p.relative_to(std)); family=rel.split('/')[0]; split='test' if int(hashlib.sha256(family.encode()).hexdigest(),16)%5==0 else 'train'
        groups=extract(p)
        if groups:
            files[split].add(rel); families[split].add(family);hashes.append((rel,hashlib.sha256(p.read_bytes()).hexdigest()))
        for name,items,lex in groups:
            pair=list(itertools.combinations(range(len(items)),2)); X=[features(name,items[i][0],items[j][0],lex) for i,j in pair]; y=np.array([items[i][1]==items[j][1] for i,j in pair]); data[split].append((X,y,len(items),rel))
    print('dataset', {k:dict(groups=len(v),pairs=sum(len(x[1]) for x in v),positive=int(sum(x[1].sum() for x in v)),files=len(files[k]),families=len(families[k])) for k,v in data.items()},flush=True)
    assert not families['train']&families['test']
    X=[f for g in data['train'] for f in g[0]]; y=np.concatenate([g[1] for g in data['train']]); vec=DictVectorizer(); Z=vec.fit_transform(X)
    model=LogisticRegression(max_iter=600,C=1.0,random_state=0).fit(Z,y)
    # Same lexical feature vectors and a scalar bias, trained with the normalized
    # joint likelihood over partitions. No held-out labels used in fitting.
    def augmented(X):
        from scipy.sparse import hstack
        return hstack([vec.transform(X),np.ones((len(X),1))],format='csr')
    train=[(augmented(g[0]),g[1].astype(float),partition_matrix(g[2])) for g in data['train']]
    def nll(w):
        loss=.5*np.dot(w[:-1],w[:-1]); grad=w.copy();grad[-1]=0
        for mat,y,P in train:
            logit=mat@w; scores=P@logit; z=logsumexp(scores); loss+=z-y@logit
            expected=np.exp(scores-z)@P;grad+=mat.T@(expected-y)
        return loss,grad
    opt=minimize(nll,np.r_[model.coef_[0],model.intercept_[0]],jac=True,method='L-BFGS-B',options={'maxiter':250,'ftol':1e-8})
    print('structured optimizer',opt.success,opt.nit,float(opt.fun),str(opt.message),flush=True)
    report={}
    for split,groups in data.items():
        records=defaultdict(list); complete=Counter(); per_edit=Counter(); invalid=Counter(); total_edits=0; multi=Counter(); multi_groups=0; multi_edits=Counter(); multi_total_edits=0; candidate_partitions=0
        for X,y,n,rel in groups:
            pairs=list(itertools.combinations(range(n),2)); p=model.predict_proba(vec.transform(X))[:,1]; pred={'same_name':np.ones(len(y),bool),'lexical_function':np.array([x['same_lexical_function'] for x in X],bool),'learned_local':p>=.5,'learned_partition':exact_projection(p,n)}
            P=partition_matrix(n); candidate_partitions+=len(P); score=P@(augmented(X)@opt.x); pred['structured_partition']=P[np.argmax(score)].astype(bool)
            # Joint MAP posterior, for a diagnostic only (not independently calibrated).
            # Compare no-change/same-surface baseline and known mixed-binding groups.
            is_mixed=not np.all(y); multi_groups+=int(is_mixed); multi_total_edits+=n if is_mixed else 0
            total_edits+=n
            def closure(v):
                m=np.eye(n,dtype=bool)
                for x,(i,j) in zip(v,pairs):m[i,j]=m[j,i]=x
                return m
            gold=closure(y)
            for k,v in pred.items():
                records[k].append((v,y));complete[k]+=int(np.array_equal(v,y)); m=closure(v)
                per_edit[k]+=sum(np.array_equal(m[i],gold[i]) for i in range(n)); invalid[k]+=int(np.any((m.astype(int)@m.astype(int)>0)&~m))
                if is_mixed:multi[k]+=int(np.array_equal(v,y));multi_edits[k]+=sum(np.array_equal(m[i],gold[i]) for i in range(n))
        report[split]={'groups':len(groups),'edits':total_edits,'mixed_groups':multi_groups,'mixed_edits':multi_total_edits,'candidate_partitions_scored_per_projected_method':candidate_partitions,'methods':{}}
        for k,v in records.items():
            a=np.concatenate([i[0] for i in v]); b=np.concatenate([i[1] for i in v]); report[split]['methods'][k]={'pair_accuracy':float((a==b).mean()),'balanced_accuracy':float(balanced_accuracy_score(b,a)),'exact_groups':complete[k],'exact_edit_masks':int(per_edit[k]),'inconsistent_groups':invalid[k],'exact_mixed_groups':multi[k],'exact_mixed_edit_masks':multi_edits[k]}
    print(json.dumps(report,indent=2)); print('test files',sorted(files['test']))
    out={'python':sys.version,'sklearn':sklearn_version,'dataset_digest':hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest(),'splits':{k:sorted(v) for k,v in families.items()},'report':report,'feature_count':len(vec.feature_names_),'structured_optimizer':{'success':bool(opt.success),'iterations':int(opt.nit),'objective':float(opt.fun),'message':str(opt.message)}}
    pathlib.Path('binding_field_results.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
