import re,itertools,random,collections
A='012xbo_.ej+'
def group(*p):return '(?:'+'|'.join(p)+')'
def maybe(*p):return group(*p)+'?'
def numeric(new):
    if not new:
        h,b,o,d=r'0[xX][0-9a-fA-F]+',r'0[bB][01]+',r'0[oO][0-7]+',r'(?:0+|[1-9][0-9]*)'
        e=r'[eE][-+]?[0-9]+'
        p=group(r'[0-9]+\.[0-9]*',r'\.[0-9]+')+maybe(e)
        f=group(p,r'[0-9]+'+e)
        i=group(r'[0-9]+[jJ]',f+r'[jJ]')
    else:
        h,b,o,d=r'0[xX](?:_?[0-9a-fA-F])+',r'0[bB](?:_?[01])+',r'0[oO](?:_?[0-7])+',r'(?:0(?:_?0)*|[1-9](?:_?[0-9])*)'
        e=r'[eE][-+]?[0-9](?:_?[0-9])*'
        p=group(r'[0-9](?:_?[0-9])*\.(?:[0-9](?:_?[0-9])*)?',r'\.[0-9](?:_?[0-9])*')+maybe(e)
        f=group(p,r'[0-9](?:_?[0-9])*'+e)
        i=group(r'[0-9](?:_?[0-9])*[jJ]',f+r'[jJ]')
    return re.compile(group(i,f,group(h,b,o,d)))
def words(n):
    for k in range(n+1):
        yield from map(''.join,itertools.product(A,repeat=k))
def randwords(seed,n):
    rng=random.Random(seed)
    for _ in range(n):
        alphabet=rng.choice([A,'01_','012_.e+','012xbo_','012_.ej+'])
        yield ''.join(rng.choices(alphabet,k=rng.randrange(6,40)))
def learn(rx, S0=('',), E0=('',)):
    S,E=list(S0),list(E0); cache={}; eq_checks=0; rounds=0
    def mq(w):
        if w not in cache:cache[w]=bool(rx.fullmatch(w))
        return cache[w]
    def row(s):return tuple(mq(s+e) for e in E)
    while True:
        rows={s:row(s) for s in S}; known=set(rows.values())
        missing=next((s+a for s in S for a in A if row(s+a) not in known),None)
        if missing is not None:S.append(missing);continue
        extra=None
        for i,s in enumerate(S):
            for t in S[:i]:
                if rows[s]==rows[t]:
                    for a in A:
                        r1,r2=row(s+a),row(t+a)
                        if r1!=r2:
                            extra=a+E[next(j for j,(x,y) in enumerate(zip(r1,r2)) if x!=y)];break
                    if extra is not None:break
            if extra is not None:break
        if extra is not None:E.append(extra);continue
        representatives={}
        for s in S:representatives.setdefault(row(s),s)
        T={r:{a:row(s+a) for a in A} for r,s in representatives.items()}
        start=row(''); accept={r for r,s in representatives.items() if mq(s)}
        def state(w):
            r=start
            for a in w:r=T[r][a]
            return r
        def pred(w):return state(w) in accept
        rounds+=1; ce=None
        for w in itertools.chain(words(5),randwords(1,5000)):
            eq_checks+=1
            if pred(w)!=bool(rx.fullmatch(w)):ce=w;break
        if ce is None:return dict(S=S,E=E,T=T,start=start,accept=accept,state=state,pred=pred,mq=len(cache),eq=eq_checks,rounds=rounds)
        for j in range(len(ce)+1):
            if ce[:j] not in S:S.append(ce[:j])
        assert rounds<100
old=learn(numeric(False)); cold=learn(numeric(True)); warm=learn(numeric(True),old['S'],old['E'])
for name,m,new in [('old',old,False),('cold',cold,True),('warm',warm,True)]:
    rx=numeric(new); n=0; err=0
    for w in itertools.chain(randwords(2,20000),randwords(3,20000)):
        n+=1;err+=m['pred'](w)!=bool(rx.fullmatch(w))
    print(name, {k:m[k] for k in ('mq','eq','rounds')},'states',len(m['T']),'S,E',len(m['S']),len(m['E']),'held',n,err)
    assert not err
# Product of learned old/new automata. Show old-state to new-state function fails.
def product(a,b):
    q=collections.deque([(a['start'],b['start'])]); seen={q[0]:''}
    while q:
        s,t=q.popleft();w=seen[s,t]
        for c in A:
            p=(a['T'][s][c],b['T'][t][c])
            if p not in seen:seen[p]=w+c;q.append(p)
    return seen
pairs=product(old,warm); classes=collections.defaultdict(list)
for (s,t),w in pairs.items():classes[s].append((t,w))
print('product',len(pairs),'ambiguous classes',sum(len(v)>1 for v in classes.values()),'of',len(classes),'max',max(map(len,classes.values())))
for v in classes.values():
    if len(v)>1:
        (t,p),(u,q)=v[:2]
        for z in words(4):
            if warm['pred'](p+z)!=warm['pred'](q+z):
                assert old['state'](p)==old['state'](q)
                assert bool(numeric(True).fullmatch(p+z))!=bool(numeric(True).fullmatch(q+z))
                print('split',repr(p),repr(q),repr(z));break
# cold/warm equivalence exactly on their learned product, not regex oracle.
p=product(cold,warm);assert all((s in cold['accept'])==(t in warm['accept']) for s,t in p)
print('cold/warm product parity',len(p))
