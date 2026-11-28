# Discover the native algebra of interacting latent regions

28 November 2026. Necessary mathematical foundation / public executable-system diagnostic. Parent a9ab4bd6. No model, held inputs, grader, new receiver or gate changes. Follows the owner's native-structure request and the preceding [intervention closure](NATIVE_INTERVENTION_CLOSURE.md) result.

## Decision

An internal region should be represented by what it **does when combined with other regions**, not just what can be read from that region in isolation or after a unilateral edit. A worker can discover distinctions by looking for *two-sided contextual counterexamples*, learn the composition of the resulting states, then search that composition for independent edit factors. This is a concrete way to learn an algebra of manipulation rather than assume Euclidean coordinates, an additive merge, or a predefined semantic schema.

This is established contextual/syntactic congruence mathematics (see [D. D'Souza, Algebraic Approach to Automata Theory](https://www.csa.iisc.ac.in/~deepakd/atc-2021/monoids.pdf)), here exercised on a small real policy interpreter. It is not a new theorem or a learned language result.

## Mathematical boundary

Let M be an associative composition space with identity e and a readout q. Define u ~ v iff q(l u r) = q(l v r) for every l,r in M. This is a two-sided congruence: for every a,b, the readout of l(a u b)r is q((la)u(br)), so a u b ~ a v b. Hence [u][v]=[uv] is well defined. Any self-contained deterministic exact compositional representation with the specified readout must distinguish different equivalence classes: if it merges u and v, their equal codes imply equal codes in all contexts, contradicting a distinguishing context. The quotient itself is sufficient under these assumptions. For a finite quotient of size K, at least ceil(log2 K) fixed-length bits are required. This is about exact scoped behavior, not semantic truth, source provenance or arbitrary future actions. A finite observed probe set alone does not certify the quotient for an unknown universe.

The preceding linear intervention closure concerns repeated actions on one state. Here we need *replacement and composition of independently retained regions*, including contexts that alter both sides. One-sided tests, even exhaustive ones, can miss distinctions revealed only by combining two other regions. A worker needs to generate the joint context, not just challenge one region at a time.

## Executed diagnostic: real Git ignore-rule semantics

Git 2.47.3 is the black-box oracle. Its [documented ignore semantics](https://git-scm.com/docs/gitignore/2.47.0) include ordered rule precedence and the restriction that a nested exception cannot override an excluded parent directory. Synthetic policy blocks exercise that real implementation; they are not a natural corpus. The scope is one root .gitignore, three fixed nested paths a, a/b, a/b/x.txt, six supplied anchored rule tokens (positive and negated versions), and no tracked files or other ignore sources. Each development block chooses one of absent, positive, negative at each target, giving 27 blocks. The learner receives block identifiers, ordered composition access and three binary readouts from git check-ignore; it does not use pattern meanings or the coordinates in learning the composition table or factors. The block generator and exact control know the grammar. The empty block identity and the 27-block development set are supplied.

A naive merge of visible statuses fails: an empty block and a block explicitly unignoring x.txt both have three zero statuses. Prepending a block that ignores x.txt distinguishes them. More subtly, the rule /a/ masks all downstream statuses. Adding a nested exception to that block is invisible until the parent is opened; if the exception and absence both yield inclusion after opening, a preceding exclusion is needed to distinguish them.

Discover a signature by retaining a prefix/suffix probe only when it splits an existing class. Exhaust all one-sided probes, then consider two-sided probes in increasing total rule count. Encode each concatenated pair by the discovered signature to learn a 27x27 multiplication table. Discover factors solely from that table: order elements by x <= y iff xy=yx=y. Find its minimal nonidentity elements (atoms); group conflicting atoms by noncommutation, and try the product of the resulting independent factors. Check the factorization against every table entry. In this particular monoid the six atoms form three disjoint conflicting pairs, and each factor has an identity and two overwrites. Multiplying states becomes component-wise last-nonidentity selection, without retaining the whole pair table at inference. Readout is still a small 27-entry table.

| Check | Result |
| --- | --- |
| Isolated output classes | 4 of 27 |
| All 52 nonempty one-sided contexts | 20 of 27 |
| Add 97 two-sided candidates (4 retained) | 27 of 27 |
| Retained probes including empty context | 11 |
| Pairs of isolated output classes with ambiguous composition | 6 of 16 |
| Pair products matching independent last-nonzero control | 729 / 729 |
| Associativity checks | 19,683 / 19,683 |
| Recovered factor product checks | 729 / 729 |
| Held four-block compositions using noncanonical random words | 256 / 256 |
| Replace one block; remove one block; restore retained original | 256 / 256 each |

The held words use random ordering, repetitions and lengths 1–9 over the same alphabet (seed 20261128); they are not novel symbols or independent semantic tasks. After encoding each block, prediction, replacement, removal and restoration use only its chart codes and readout table. The changed block alone is re-encoded; the original raw policy is used for independent Git validation, not by the predictor. Restoration checks reuse the old codes; this is not the registered causal same-pin ablation.

Probe discovery required 2,685 unique rule-word oracle calls, table construction brought the count to 7,491, and full validation to 17,065 (cache misses, including validation and new block encoding). The 27 exact behavioral states need at least 5 fixed-length bits in this scoped domain; 3 trits are a factorized chart. The ordinary direct exact control just retains the last rule for each target and evaluates ancestor precedence; it is far simpler and almost certainly cheaper to construct. No measured speedup or compression benefit over that control. The experiment exposes the acquisition cost of discovering a structure rather than being given it.

## What this changes in LSR

A proposed latent worker should retain *contextual effect* (including absent evidence versus an explicit override), then challenge two candidate region embeddings in contexts generated from other regions. Learn the local composition law and attempt to factor it by testing independent versus conflicting interventions. In a source-derived role/time study, a later revision can unmask a dormant exception; an earlier independent source may supply the obligation the exception overrides. Neither a single isolated query nor a unilateral edit test reliably establishes that the region is interchangeable. The test should therefore include three-source interactions with a hidden later question, plus ordered revisions that mask/unmask and replace effects. Require prediction of multiple consequences, source and version lineage separately, preservation of unrelated roles, same-pin removal/restoration, and explicit refusal if context coverage is insufficient. Do not turn this diagnostic into a Git policy receiver. Compare against competent text reasoning, symbolic rule composition, warm exact incremental computation, and the same inventor on demand. Charge all probe acquisition, backing bytes, recovery and training; evaluate unbounded growth and learned applicability on unseen contexts separately. The 27-state quotient is finite only because the grammar and paths are fixed. It does not preserve arbitrary history, new selectors, or source identity.

Immediate registered priority remains independent reader qualification, not this development proposal. The 12 GiB free-RAM floor, backend qualification, custodian input-only packet and explicit one-time authorization still apply. Direct checkout DNS unavailable on this host; no change to the frozen protocol.

## Reproduction

Save the following as a Python script and run with Python 3 and Git installed. It uses only temporary synthetic files; it does not access the project corpus or models.

```python
import os, subprocess, tempfile, itertools, random, collections, json
from pathlib import Path
from functools import lru_cache
patterns=('/a/','/a/b/','/a/b/x.txt')
paths=('a','a/b','a/b/x.txt')
states=list(itertools.product(range(3),repeat=3))
blocks=[tuple(('!' if t==2 else '')+p for t,p in zip(s,patterns) if t) for s in states]
with tempfile.TemporaryDirectory() as d:
    env=dict(os.environ, GIT_CONFIG_NOSYSTEM='1', GIT_CONFIG_GLOBAL=os.devnull, HOME=d, XDG_CONFIG_HOME=d)
    for k in tuple(env):
        if k.startswith('GIT_') and k not in ('GIT_CONFIG_NOSYSTEM','GIT_CONFIG_GLOBAL'): del env[k]
    def git(*args, **kwargs): return subprocess.run(['git','-C',d,'-c',f'core.excludesFile={os.devnull}',*args],env=env,**kwargs)
    git('init','-q',check=True)
    Path(d,'a','b').mkdir(parents=True); Path(d,'a','b','x.txt').touch()
    @lru_cache(None)
    def observe(rules):
        Path(d,'.gitignore').write_text(''.join(x+'\n' for x in rules))
        p=git('check-ignore','--no-index','--stdin',input='\n'.join(paths)+'\n',text=True,capture_output=True)
        if p.returncode not in (0,1): raise RuntimeError(p.stderr)
        ignored=set(p.stdout.splitlines())
        assert ignored<=set(paths)
        return tuple(int(x in ignored) for x in paths)
    def signatures(contexts, words=blocks): return [tuple(observe(l+w+r) for l,r in contexts) for w in words]
    candidates=sorted(itertools.product(blocks,repeat=2),key=lambda lr:(len(lr[0])+len(lr[1]),len(lr[0]),lr))
    contexts=[((),())]; sig=signatures(contexts); print('isolated',len(set(sig)),flush=True)
    one=[(l,r) for l,r in candidates if (not l or not r) and (l or r)]
    two=[(l,r) for l,r in candidates if l and r]
    scanned=0; retained=[]
    for phase,cands in [('one',one),('two',two)]:
        for l,r in cands:
            scanned+=1
            new=[s+(observe(l+w+r),) for s,w in zip(sig,blocks)]
            if len(set(new))>len(set(sig)):
                sig=new;contexts.append((l,r));retained.append((phase,l,r,len(set(sig))))
            if len(set(sig))==len(blocks):break
        print(phase,len(set(sig)), 'scanned',scanned, 'calls',observe.cache_info().misses,flush=True)
    print('retained',retained,flush=True)
    assert len(set(sig))==27
    lookup={s:i for i,s in enumerate(sig)}
    def encode(w):return lookup[tuple(observe(l+w+r) for l,r in contexts)]
    comp=[[encode(a+b) for b in blocks] for a in blocks]
    assert len(comp)==27
    assert all(comp[comp[a][b]][c]==comp[a][comp[b][c]] for a,b,c in itertools.product(range(27),repeat=3))
    def exact(a,b): return states.index(tuple(y or x for x,y in zip(states[a],states[b])))
    assert all(comp[a][b]==exact(a,b) for a,b in itertools.product(range(27),repeat=2))
    print('pair checks',729,'assoc',27**3,'calls',observe.cache_info().misses,flush=True)
    def le(a,b):return comp[a][b]==comp[b][a]==b
    atoms=[a for a in range(1,27) if not any(le(b,a) for b in range(1,27) if b!=a)]
    conflicts=[(a,b) for a,b in itertools.combinations(atoms,2) if comp[a][b]!=comp[b][a]]
    assert len(atoms)==6 and len(conflicts)==3 and len(set(sum(conflicts,())))==6
    def fold(ids):
        z=0
        for i in ids:z=comp[z][i]
        return z
    factors=list(itertools.product(*[(0,a,b) for a,b in conflicts]))
    chart={fold(f):f for f in factors};assert len(chart)==27
    def merge(a,b):return tuple(y or x for x,y in zip(a,b))
    assert all(chart[comp[a][b]]==merge(chart[a],chart[b]) for a,b in itertools.product(range(27),repeat=2))
    print('atoms',atoms,'conflicts',conflicts,'factor_checks',729,flush=True)
    readout={f:sig[i][0] for i,f in chart.items()}
    rng=random.Random(20261128)
    test=0;bad=0;wrong_naive=0
    alphabet=tuple(p for x in patterns for p in (x,'!'+x))
    def word():return tuple(rng.choice(alphabet) for _ in range(rng.randrange(1,10)))
    for _ in range(256):
        ws=[word() for _ in range(4)]; codes=[chart[encode(w)] for w in ws]
        def predict(codes):
            z=chart[0]
            for c in codes:z=merge(z,c)
            return readout[z]
        before=predict(codes)
        assert before==observe(sum(ws,()))
        j=rng.randrange(4);new=word();changed=ws[:];changed[j]=new
        newcodes=codes[:];newcodes[j]=chart[encode(new)]
        assert predict(newcodes)==observe(sum(changed,()))
        assert predict(codes[:j]+codes[j+1:])==observe(sum(ws[:j]+ws[j+1:],()))
        assert predict(codes)==before
        test+=1
    groups=collections.defaultdict(set)
    for a,b in itertools.product(range(27),repeat=2):groups[(sig[a][0],sig[b][0])].add(sig[comp[a][b]][0])
    print('held',test,'ambiguous',sum(len(v)>1 for v in groups.values()),'groups',len(groups),'calls',observe.cache_info().misses,flush=True)
    for (sa,sb),out in groups.items():
        if len(out)>1:
            examples={}
            for a,b in itertools.product(range(27),repeat=2):
                if (sig[a][0],sig[b][0])==(sa,sb):examples.setdefault(sig[comp[a][b]][0],(blocks[a],blocks[b]))
            print('witness',sa,sb,examples,flush=True);break
```
