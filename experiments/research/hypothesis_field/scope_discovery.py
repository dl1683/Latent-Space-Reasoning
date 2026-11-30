"""Public-development diagnostic: hidden scope discovery on installed PEP 508 markers.
Not a semantic compiler, source-history experiment, or held LSR test.
"""
import hashlib, importlib.metadata as md, itertools, json, random, re, sys, time
from packaging import __version__ as packaging_version
from packaging.markers import default_environment
from packaging.requirements import Requirement
from packaging._parser import Variable

DEFAULT = default_environment() | {'extra': ''}
# Hypothetical independent field assignments; not necessarily realizable machines.
# Fixed finite domain before outcomes. Source literal values augment extra only.
DOMAIN = {
 'implementation_name': ['cpython','pypy','graalpy','jython'],
 'implementation_version': ['2.7.18','3.7.0','3.9.0','3.11.0','3.13.5','3.14.0'],
 'os_name': ['posix','nt','java'],
 'platform_machine': ['x86_64','AMD64','aarch64','arm64','i686','ppc64le','s390x','armv7l'],
 'platform_release': ['5.15.0','6.1.0','10.0.0'],
 'platform_system': ['Linux','Windows','Darwin','FreeBSD','Emscripten'],
 'platform_version': ['generic','10.0.0','6.1.0'],
 'python_full_version': ['2.7.18']+[f'3.{i}.{j}' for i in range(5,16) for j in (0,1,5)],
 'platform_python_implementation': ['CPython','PyPy','GraalPy','Jython'],
 'python_version': ['2.7']+[f'3.{i}' for i in range(5,16)],
 'sys_platform': ['linux','win32','darwin','cygwin','emscripten','freebsd','aix','wasi'],
 'extra': ['','other-extra'],
}
FIELDS=tuple(DOMAIN)
POLICIES=tuple(sys.argv[1:] or ('uniform','literal','witness'))
assert set(POLICIES)<= {'uniform','literal','witness'}

def syntax(node):
    if isinstance(node,list):
        out=set()
        for n in node:out |= syntax(n)
        return out
    if isinstance(node,tuple): return {str(n) for n in (node[0],node[2]) if isinstance(n,Variable)}
    return set()

def literal_strings(text):
    # Only string literals; no field name, comparator, order, or target scope used.
    return sorted(set(re.findall(r'"([^"\\]*)"|\'([^\'\\]*)\'', text)))

def domains(text):
    lit=sorted({x for pair in literal_strings(text) for x in pair if x})
    dom={k:tuple(dict.fromkeys([DEFAULT[k],*v])) for k,v in DOMAIN.items()}
    # Use every literal as a candidate extra, including irrelevant version/OS literals.
    dom['extra']=tuple(dict.fromkeys([*dom['extra'],*lit]))
    return dom,lit

def get_markers():
    markers={}; origins=[]; bad=0
    for dist in md.distributions():
        for raw in dist.requires or []:
            try: q=Requirement(raw)
            except Exception:bad+=1;continue
            if q.marker:
                text=str(q.marker);markers[text]=q.marker
                origins.append((dist.metadata.get('Name',''),dist.version,raw))
    digest=hashlib.sha256(json.dumps(sorted(origins),ensure_ascii=False).encode()).hexdigest()
    return sorted(markers.items()),digest,len(origins),bad

def oracle(marker,dom):
    cache={}; calls=0; hit=0
    def query(a):
        nonlocal calls,hit
        key=tuple(a[k] for k in FIELDS)
        if key not in cache:
            calls+=1;cache[key]=bool(marker.evaluate(a))
        else:hit+=1
        return cache[key]
    return query,lambda:(calls,hit)

def exact_scope(marker,dom):
    # Evaluator only: AST identifies syntactic superset, then all assignments of
    # that superset establish functional scope within declared finite domain.
    syn=sorted(syntax(marker._markers))
    if not set(syn)<=set(FIELDS):raise ValueError(syn)
    table={}
    for values in itertools.product(*(dom[k] for k in syn)):
        table[values]=bool(marker.evaluate(DEFAULT|dict(zip(syn,values))))
    relevant=set()
    for i,k in enumerate(syn):
        residual={}
        for a,y in table.items():
            key=a[:i]+a[i+1:]; residual.setdefault(key,set()).add(y)
        if any(len(v)>1 for v in residual.values()):relevant.add(k)
    return relevant,len(table),set(table.values()),set(syn)

def scan(query,counts,dom,lit,seed,policy):
    # A policy only sees source literals, fixed field vocabulary and Boolean witnesses.
    # No AST or gold. Exhaustive one-coordinate contrasts at chosen anchors.
    rng=random.Random(seed); found=set(); stages=[]; frontier=[]; visited=set()
    def sample(i):
        if i==0:return DEFAULT.copy()
        if policy=='witness':
            while frontier:
                a=frontier.pop(0)
                if tuple(a[k] for k in FIELDS) not in visited:return a
        if policy=='uniform':return {k:rng.choice(dom[k]) for k in FIELDS}
        # Literal-supported proposals: select values appearing in source for all
        # matching coordinate domains; choose extra literal at least once if present.
        # Alternate biased and unconditioned exploration so inequalities are tested too.
        if i%2==0:return {k:rng.choice(dom[k]) for k in FIELDS}
        a={}
        for k in FIELDS:
            common=[v for v in dom[k] if v in lit]
            a[k]=rng.choice(common or dom[k])
        return a
    for i in range(8):
        a=sample(i); visited.add(tuple(a[k] for k in FIELDS)); y=query(a)
        for k in FIELDS:
            # Once a genuine witness exists, no need to re-identify relevance.
            if k in found:continue
            for v in dom[k]:
                if v==a[k]:continue
                b=a|{k:v}
                if query(b)!=y:
                    found.add(k)
                    if policy=='witness':frontier.append(b)
                    break
        if i in (0,1,3,7):stages.append((frozenset(found),*counts()))
    return stages

def main():
    markers,digest,origins,bad=get_markers(); print('markers',len(markers),'origins',origins,'bad',bad,'digest',digest,flush=True)
    rows=[]; t=time.perf_counter()
    for idx,(text,m) in enumerate(markers):
        dom,lit=domains(text); gold,n,values,syn=exact_scope(m,dom)
        seed=int.from_bytes(hashlib.sha256(text.encode()).digest()[:8],'big')
        # Replicate independently seeded anchors; first anchor same for all.
        policies={p:[scan(*oracle(m,dom),dom,lit,seed^s,p) for s in (11,29)] for p in POLICIES}
        for reps in policies.values():
            for stages in reps:
                for scopes,*_ in stages: assert scopes<=gold,(text,scopes,gold)
        rows.append((text,gold,syn,n,values,policies))
        if idx%100==0:print('done',idx,round(time.perf_counter()-t,2),flush=True)
    def summarize(rows):
        result={}
        for p in POLICIES:
            result[p]={}
            for j,anchors in enumerate((1,2,4,8)):
                reps=[]
                for s in range(2):
                    scopes=[r[-1][p][s][j] for r in rows]
                    reps.append({'exact':sum(a[0]==r[1] for a,r in zip(scopes,rows)),
                        'found_fields':sum(len(a[0]) for a in scopes),'unique_calls':sum(a[1] for a in scopes),'cache_hits':sum(a[2] for a in scopes)})
                result[p][anchors]=reps
        return {'groups':len(rows),'gold_fields':sum(len(r[1]) for r in rows),'syntactic_fields':sum(len(r[2]) for r in rows),
        'exact_syntactic_scope':sum(r[1]==r[2] for r in rows),'evaluator_cells':sum(r[3] for r in rows),'constant':sum(len(r[4])==1 for r in rows),'policies':result}
    out={'python':sys.version,'packaging':packaging_version,'source_digest':digest,'origins':origins,'parse_failures':bad,'fields':list(FIELDS),
         'all':summarize(rows),'multi':summarize([r for r in rows if len(r[1])>=2]),'three':summarize([r for r in rows if len(r[1])>=3]),
         'misses_after_8_seed11':{p:[{'marker':r[0],'gold':sorted(r[1]),'found':sorted(r[-1][p][0][-1][0])} for r in rows if r[1]!=r[-1][p][0][-1][0]] for p in POLICIES},
         'default_environment':DEFAULT, 'domains':DOMAIN,
         'elapsed_seconds':time.perf_counter()-t}
    print(json.dumps(out,indent=2));open('scope_discovery_'+'_'.join(POLICIES)+'.json','w').write(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
