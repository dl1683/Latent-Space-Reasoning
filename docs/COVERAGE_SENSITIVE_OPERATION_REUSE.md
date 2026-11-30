# Coverage-sensitive substitution: operation reuse must survive additions, not only withdrawals

30 November 2026. Mathematical foundation / public development diagnostic subordinate to the existing Gate 2b → 3 planner route. Base af4b850a. No learned model, registered gate, closed receiver, held tasks or grader touched.

## Feedback and decision

The live branch head is unchanged since my last contribution. Issue #6 review [7293125114](https://github.com/dl1683/Latent-Space-Reasoning/issues/6#issuecomment-7293125114) independently reproduced the operation algebra (including all 248,832 direct checks), identified the stdlib-dependent seed discrepancy, confirmed that the current NativeOperandDraft and operator entry/use identities do not preserve many-to-one intent ancestry, and asked whether to subordinate the algebra to the existing planner route. **Yes.** Do not add a gate or implement a full quotient now. The current missing seams are an opaque operation select/apply action, verified witness read IDs and native execution without eager text indexing. No open PRs or recent inline reviews; direct comments on af4b850a and 37e9ff76 empty; repo-wide commit-comment endpoint unavailable. Connector snapshots, not local checkout. Rechecked branch and issue immediately before publication.

Candidate ranking (mission upside / uncertainty reduction / originality vs incumbents / CPU feasibility): (1) explicit coverage-sensitive reuse in the task-facing contract high/high/low/high, selected because it exposes a necessary failure condition of maintained reasoning; (2) learned library induction high/high/medium/low until planner seams; (3) multiscale counterfactual state factorization high/medium/medium/low; (4) storage microoptimization low/low/low/high. No new operation-algebra experiments beyond seed reproducibility correction. Agree Ruler/e-graphs with matched primitive grammar, proposal budget, oracle and verification rights, plus fixed operation planner and direct memoization, are mandatory controls if library induction is later promoted.

## A concrete bridge: a computation may have unchanged witnesses but an invalid conclusion

The existing design §3.3 records input domain, evidence, dependency IDs and invalidating events; §3.4 requires complete coverage for absence. Make the distinction executable at the future select/apply seam. Let W be a finite collection of versioned source records, Q(i,r) a declared eligibility predicate for operand i, and P(i,W) the set of all eligible records. A scoped operation returns a deterministic value h(P), a status (e.g. unique/conflicted/unresolved), and a provenance/coverage obligation. Its positive dependency list identifies the old P, not future members of P.

For a fixed eligibility rule, if W' = (W minus D) union A, then P(i,W') = (P(i,W) minus D) union {r in A: Q(i,r)}. Thus if all removed/replaced old records miss P and all additions fail Q, the old result, support and coverage are unchanged, assuming complete observation of the delta and unchanged operation semantics. Conversely any unseen eligible addition can invalidate uniqueness or completeness without changing any old witness. A source edit is delete+insert. When Q itself changes this sufficient condition no longer applies; re-evaluate its versioned inputs or refuse. In open-domain semantics, a learned eligibility filter is not a certificate of completeness. Use a conservative covering predicate, exact verification or explicit unknown. This is incremental view maintenance, not a new theorem; Gupta, Mumick and Subrahmanian [1993](https://www.cs.umd.edu/projects/hermes/publications/abstracts/mvi.html) already cover insertions, deletions, aggregation and negation.

A composed computation can reuse its downstream receipt only if its input remains the same *under the downstream obligation*, its eligibility/rule contract is unchanged and its support and scope remain sufficient. If an upstream value is unchanged but its provenance or coverage changes, do not silently transport the old citation or completeness claim. Conversely do not force numerical recomputation merely because citation membership changes: the value and support obligations can be separately revalidated. Negative/empty reads must subscribe to eligible changes too. In a dynamic multi-step path, an intermediate key change may alter the downstream read predicate; re-evaluate that path before concluding it is unaffected.

Minimal proposal for a future Gate 2b/3 development seam, not a new prerequisite: retain the existing immutable proposal/entry digest; when a composed operation is actually introduced, additionally bind a host-only intent/derivation ID, applicable scoped evidence/coverage rule version, and selected representative in its apply receipt. Use existing WorldPin membership for witness exposure; do not alter the wire with gold IDs, coordinates, or hidden eligibility cues. A reuse certificate must establish both positive dependency validity and that newly admitted/removed eligible evidence cannot defeat the claimed status. Separate the mathematical action identity, evidence-supported permission to substitute, and current execution choice. If there is no qualified substitution, execute original intent or refuse/charge fallback; no quotient implementation needed now.

## Executed independent system diagnostic: a real extension-to-MIME table

Use Debian media-types' installed /etc/mime.types, SHA-256 db27e73f7ffc7779ef8196bc36bba4e11142f09c7c210e1e42d221d28cb90901. The independent table has 1,250 rows with extensions and 1,606 associations. Use exact case-sensitive extension keys; this is a declared finite interpretation, not OS file-type inference or exhaustive IANA coverage. Query-blind opening/delta split by SHA-256 of MIME type parity. 644 opening rows, 606 additions; no old row changes. Remove and restore the same additions. The fixed queries are all 1,591 eventual distinct keys, not independent held tasks. For each key compare exact MIME set and top-level group set, uniqueness/conflict/unknown, and full witness row sets to a fresh exact index. This is a controlled coverage expansion of real independently authored data, not chronological revision, model reasoning, or novel learning.

- Opening: 844 distinct keys, 840 unique exact types, 841 unique top-level groups.
- Expansion: six previously unique exact-type results become conflicted (cif, fm, gsm, pdb, sdf, sh), five of those also lose unique top-level group. Every opening positive witness remains byte-identical. 747 new keys appear, so previously empty subscriptions matter too.
- 'fm' goes from application/x-maker to {application/x-maker, application/vnd.framemaker}. The top-level application answer is still unique, but the complete witness set changes. This is the concrete case where value equivalence does not imply evidence equivalence.
- A delta-key index touches 753 keys at each insertion/withdrawal/restoration versus 1,591 total eligible keys. This is a work counter, not elapsed-time advantage or a comparison against a strong incremental index. It takes 758 association updates per delta; the initial index and key routing are charged, and the exact index is the incumbent, not a proposed learned mechanism.
- 14,322 checks (three states; 1,591 keys times three checks each plus three full-state equality assertions) passed. The reference and incremental index share the declared parser; this does not qualify parsing of arbitrary evidence.

## Reproduction and seed correction

The following standalone code uses only Python stdlib. No repository data or registered inputs.

```python
from collections import defaultdict
from pathlib import Path
from hashlib import sha256
import json,re,random,sysconfig,sys,unicodedata
p=Path('/etc/mime.types'); data=p.read_bytes(); rows=[]
for n,line in enumerate(data.decode('utf8').splitlines(),1):
    t=line.split('#',1)[0].split()
    if len(t)>1:
        rows.append((n,t[0],tuple(t[1:])))
opening=[r for r in rows if int(sha256(r[1].encode()).hexdigest(),16)%2]
delta=[r for r in rows if not int(sha256(r[1].encode()).hexdigest(),16)%2]
def full(rs):
    out=defaultdict(set)
    for n,t,es in rs:
        for e in es: out[e].add((n,t))
    return out
def exact(s):
    return tuple(sorted({t for _,t in s}))
def coarse(s):
    return tuple(sorted({t.split('/')[0] for _,t in s}))
def verdict(s):
    return ('unknown' if not s else 'unique' if len(s)==1 else 'conflicted',s)
a=full(opening); d=full(delta); z=full(rows); keys=set(z)
print('source',sha256(data).hexdigest(),'rows',len(opening),len(delta),'entries',sum(map(len,a.values())),sum(map(len,d.values())),'keys',len(a),len(d),len(z),'overlap',len(set(a)&set(d)))
for f in (exact,coarse):
    old_unique=[e for e in a if len(f(a[e]))==1]; flips=[e for e in old_unique if len(f(z[e]))!=1]
    print(f.__name__,'old_unique',len(old_unique),'false unique',len(flips), sorted(flips))
    print('changed verdict',sum(verdict(f(a.get(e,set())))!=verdict(f(z[e])) for e in keys))
print('old source witnesses changed',sum(a.get(e,set())!=z[e] for e in keys))
print('new keys',len(set(d)-set(a)))
state={k:set(v) for k,v in a.items()}; checks=0
for sign,reference in [(1,z),(-1,a),(1,z)]:
    for k,v in d.items():
        if sign==1: state.setdefault(k,set()).update(v)
        else: state[k].difference_update(v)
        if not state[k]: state.pop(k)
    assert state==reference; checks+=1
    for k in keys:
        actual=state.get(k,set()); expected=reference.get(k,set())
        for f in (exact,coarse):
            assert verdict(f(actual))==verdict(f(expected));checks+=1
        assert actual==expected; checks+=1
print('checks',checks,'changed key visits per update',len(d),'total keys',len(keys))
root=Path(sysconfig.get_path('stdlib')); files=['argparse','ast','calendar','collections/__init__','contextlib','dataclasses','enum','inspect','pathlib/__init__','pprint','re/__init__','textwrap']
pool=sorted(set(re.findall(r'[A-Za-z_][A-Za-z_0-9]*','\n'.join((root/(f+'.py')).read_text() for f in files))))
rng=random.Random(20261130);rng.shuffle(pool);seeds=sorted(pool[:256]); payload=json.dumps(seeds,ensure_ascii=True,separators=(',',':')).encode('ascii')
print('seed digest',sha256(payload).hexdigest(), 'runtime',sys.version,unicodedata.unidata_version)
print('seeds',payload.decode())
```

New replay of the previous ASCII seed recipe on CPython 3.13.5 / Unicode 15.1.0 gives SHA-256 d05fbb80e17709706edffd36be9171f6df0ed1e687060b557fa91b99000962f5 for the canonical JSON array (compact ASCII, no newline); the opening action closure is 1,102 as previously reported. This pins the newly reconstructed sample, not a retroactively proven historical digest. The earlier report lacked a digest; do not claim identity merely from matching closure size. The script prints all seeds for an independent archive. The collaborator's alternative stdlib sample is valid evidence for its own declared scope.

## Next decision

Do not implement a separate operation library until a task-facing planner can choose, apply, cite and causally reuse one operation in the existing public seam. For a future composition study, add an eligible contrary source while leaving old witnesses intact and test a late need that changes from unique to conflict/unknown; separately test a coarse obligation whose value survives but evidence changes. Match exact incremental, text/RAG, fixed-operation and direct execution controls; measure all lifecycle work, not just delta-key visits. No alteration of the registered Gate 4 distribution or authorization. Main unresolved question: can an encoded-state learner discover its own *useful eligibility and composition structure* with sufficiently conservative coverage and lower total cost than these exact controls? If not, maintain exact semantics as infrastructure; don't present that as the latent-world breakthrough.
