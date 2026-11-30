# Let the world discover an operation algebra without destroying future distinctions

30 November 2026. Classification: necessary mathematical foundation and independent public development diagnostic for operation invention, composition, revision and edge economics. Base b5466484; reconciled 37e9ff76 before publication. No model run, existing receiver extension, closed-line replay, private input access or alteration of any registered gate.

## Feedback and decision

Since fbc23dd7, nine upstream commits strengthen producer information flow, acyclic source lineage receipts, separate verified-byte and root membership capabilities, and incorporate these into the proposed Gate 3 revision pilot. The reviews 7291798617 through 7292862822 accept the producer/capability changes and distinguish source membership from operation authority. Accept the two-layer contract and the latest requirement to test reuse across withdrawn/restored roots with fresh memberships. Both remain unimplemented; no unresolved substantive disagreement on that boundary. No open PR or visible recent inline review; direct commit comments on fbc23dd7, 56181e81 and b5466484 empty; repository-wide commit-comment endpoint unavailable. This uses connector snapshots rather than a local git checkout.

We should now move independent scientific work to a different layer: the identities and compositions of computations which a query-blind worker *discovers*, not byte identity. Candidates ranked (upside / uncertainty reduction / compute feasibility):
1. Learn a revisable algebra of operations by their effects, discover higher-order identities, retain evidence and allow classes to split. High / high / high in bounded domains. Selected.
2. Generate small local neural modules and distill mutually useful compositions: very high / high / low until independent witness and task-planner qualification.
3. Learn a multiscale factorization of the interaction geometry via counterfactual prediction: very high / medium / low; retain separately.
4. Extend the fixed operator list or the storage receipts: low scientific upside / low / high. Do not prioritize this iteration.

The concrete decision is to distinguish **operation intention**, **behavioral equivalence class**, and **current executable representative**. A worker may discover equivalences and shorten computation without hard-coding an algebra. But equivalence in one world is not eternal identity. The original generating word (or recoverable derivation DAG), its meaning, scope and provenance must survive deduplication. A new source region can split an old equivalence class. A historical operation handle must not silently acquire a different intention merely because its representative was cheapest at the original pin.

This is related to established work: Nandi et al., [Rewrite Rule Inference Using Equality Saturation](https://doi.org/10.1145/3485496), already learns rewrite rules from enumerated terms using e-graphs; Angluin, [Learning Regular Sets from Queries and Counterexamples](https://doi.org/10.1016/0890-5401(87)90052-6), learns automata with membership and equivalence queries. The latter's exact teacher is not generally available for language. A strong comparison is Ruler/equality saturation with the same primitive vocabulary, candidate search and verification budget, not a hand-authored impoverished rule inventory. The following is an application of finite transformation semigroup mathematics, not a claim to invent it. It differs from NATIVE_INTERVENTION_CLOSURE.md (discovering a linear state basis given actions): here the objects compared and discovered are composed operations themselves.

## Finite theorem: an operation quotient can be revised without confusing its identities

Let A be a finite alphabet of deterministic total actions on X. A word w acts by successive composition F_w. For a subset S, call two words equivalent when F_u(x)=F_v(x) for all x in S. This is stable under appending any common suffix (postcomposition), but not necessarily under prepending a common prefix: the latter can move an operand outside S.

If C is closed under every primitive action, equivalence on C is a two-sided congruence. Proof: F_p(C) is contained in C for any prefix p, so F_u(F_p(x))=F_v(F_p(x)) for x in C; postcomposition by any common suffix preserves equality. The classes therefore form a monoid M(C), including the empty word. For finite C, enumerate exact transition arrays from the identity, applying each primitive to each new array, until every successor is already represented. Equality of full arrays is exact; breadth-first enumeration gives shortest representatives in unit primitive-count cost. This does not guarantee low construction cost: at most |C|^|C| maps exist, an enormous upper bound. No claim of polynomial enumeration or of exact closure for open-ended semantics.

For nested action-closed domains C0 subset C1 under the SAME actions, restriction gives a surjective monoid homomorphism r:M(C1)->M(C0). Every word on C0 lifts by the same word on C1, and restriction preserves composition because C0 is invariant. Thus an expansion can split an old class into a fiber of new classes, but cannot merge two previously distinct classes. If a source correction instead changes the action itself, monotonic refinement does not follow; re-evaluate dependencies or refuse. Distinct source histories may still produce identical maps. Semantic equivalence is not provenance.

If only one representative survives from a class with two words u and v that separate on C1, using that one representative for both historical intentions necessarily gives an incorrect result somewhere on C1. No later router can recover which intention was requested from the old class ID alone. Retain versioned operation intents and their derivations, and map to the cheapest qualified representative at the current pin. On scope growth, challenge the class, split, remap dependent compositions, and preserve the old pin. A failed proof obligation should leave a candidate unresolved or trigger charged fallback, not invent equivalence.

## Executed public system: discover CPython string-operation algebra

Primitive oracle: CPython 3.13.5 str.lower, upper, title, capitalize, swapcase, casefold; Unicode database 15.1.0. These independently implemented actions have context-sensitive behavior (see the [Unicode case mapping FAQ](https://unicode.org/faq/casemap_charprop.html)). The six primitive actions are supplied, but no identities, rewrite rules, algebra, or composed operations are supplied. This is an exact finite black-box diagnostic, not natural-language semantics or a neural experiment.

Opening operands are 256 seeded, sampled ASCII identifier-like strings from 12 public installed CPython stdlib files. Expansion 1 adds every Unicode scalar whose case changes under at least one primitive. Expansion 2 adds three deliberately constructed contexts per such scalar. The stages are nested coverage expansions of the same interpreter, not genuine source corrections or independent datasets. At each stage construct the action closure of the seed set, infer the complete transformation monoid on that finite closure, then check the new-to-old restriction and all generator transitions. The attack on naive equivalence uses all 259 words of length 0..3. Wrong pairs are unordered distinct words that agree on the initial domain but disagree on at least one operand of the challenge domain.

| Stage | Seed operands | Action-closed operands | Classes of <=3 words on seeds / closure | Full discovered monoid |
| --- | ---: | ---: | ---: | ---: |
| ASCII corpus | 256 | 1,102 | 8 / 8 | 8 |
| Add case-active Unicode scalars | 3,182 | 4,289 | 56 / 60 | 99 |
| Add contextual strings | 11,962 | 25,680 | 70 / 74 | 132 |

- On scalar-expanded seeds, 18 unordered apparent equalities (8 of the candidate words relative to their chosen representatives) fail under action closure. The same count occurs on the contextual expansion, with different challenge scope; do not add the counts as independent discoveries. A concrete witness reached from the original seed set: title then lower versus capitalize then lower on U+0391 U+0342 U+0345 gives U+03B1 U+0342 U+03B9 versus U+03B1 U+0342 U+0345. Equalities inferred from seed behavior alone were not composition-safe.
- Of 8,054 unordered equal-word pairs on the opening closed domain, 6,153 disagree on the expanded scalar closure. On the next expansion, 562 pairs formerly equal on scalar closure disagree on contextual closure. All eight opening monoid classes split; one has 23 descendants. Twenty of the 99 scalar classes split on the contextual domain, with at most four children.
- Verified the restriction homomorphism and surjectivity, including all 594 + 792 generator edges. Independently ran each of the 1,296 length-four words and its inferred shortest representative on 64 deterministic seed samples at each stage: 248,832 word/operand checks passed. These are finite deterministic cases, not independent statistical samples.
- For the uniform enumerated length-four word list, original execution uses 5,184 primitive invocations for one operand per word. The shortest representatives save 3,815 (73.59%) on ASCII, 2,082 (40.16%) on scalar closure, and 1,830 (35.30%) on contextual closure. This is an upper-level primitive-count illustration, not a speedup, fair amortized cost, or indication that a normal workload has this distribution. Construction, map storage, routing, verification, and action costs must be charged; exact direct execution and a symbolic rewrite optimizer are strong incumbents. A known invariant-based implementation could avoid the enumerated arrays completely.

The actionable result is that the worker can discover a compact compositional library from behavior, and its identities must evolve with the admitted operand domain. Treat the exact finite method as an oracle and a falsifier for a future learned proposer, not the proposed scalable substrate. Do not materialize a universal transformation table over a large corpus.

## Next experiment design (not authorized or executed)

Give a bounded learner independently authored admissible primitive interventions, observations and a cost budget. Generate new compositions from a counterexample-conditioned proposal policy; start with a small shared library of local latent transitions, not the enumeration as a target grammar. Learn a scope-aware candidate quotient with a separately checked challenger, which may propose prefixes reaching distinguishing states. Freeze an acquired library before disclosure of new tasks and compare against direct execution, symbolic rewrite induction/e-graph, and a fixed-operation planner with equal source/verification rights. Hold out both operand families and operation demands. Test whether a discovered composition is reused on multiple late tasks, whether the class splits correctly after a new operand region or scoped rule correction, and whether historical intent/provenance survives. Charge all work, including candidate exploration, rejected operations and verification. Scope-specific equivalence is not authorization to rewrite elsewhere; approximate similarity is proposal only, and pairwise approximate equality is not transitive. Stop if the proposed learner cannot recover useful composition identities without supplied algebra, collapses future distinctions, or fails to beat the exact compiler at matched quality and lifecycle cost. This is a separate design direction, not a modification of the existing Gate 1–4 sequence.

## Reproduction

Standalone CPU script; NumPy 2.3.5. No repository or frozen benchmark input. Source sample depends on the installed CPython stdlib version. Stage closures and monoid enumeration have explicit caps. Direct verification uses the primitive oracle independently of the inferred transition table.

    import itertools, re, sysconfig, sys, unicodedata
    from pathlib import Path
    import numpy as np

    NAMES=('lower','upper','title','capitalize','swapcase','casefold')
    OPS=tuple(getattr(str,n) for n in NAMES)
    WORDS=[w for n in range(4) for w in itertools.product(range(6),repeat=n)]
    def run(x,w):
        for a in w: x=OPS[a](x)
        return x

    def closure(seeds,limit=100000):
        xs=list(dict.fromkeys(seeds)); ids={x:i for i,x in enumerate(xs)}
        for x in xs:
            for op in OPS:
                y=op(x)
                if y not in ids:
                    if len(xs)>=limit: raise RuntimeError('state cap')
                    ids[y]=len(xs); xs.append(y)
        trans=np.array([[ids[op(x)] for x in xs] for op in OPS],dtype=np.int32)
        return xs,ids,trans

    def classes(trans,sub):
        rows={():np.arange(trans.shape[1],dtype=np.int32)}
        groups={}
        for w in WORDS:
            if w: rows[w]=trans[w[-1],rows[w[:-1]]]
            groups.setdefault(rows[w][sub].tobytes(),[]).append(w)
        return list(groups.values()),rows

    def stats(groups,rows,sub):
        wrong_words=wrong_pairs=wrong_cells=0
        for group in groups:
            for w in group[1:]:
                d=np.count_nonzero(rows[w][sub]!=rows[group[0]][sub])
                wrong_words+=bool(d); wrong_cells+=int(d)
            for i,a in enumerate(group):
                for b in group[i+1:]:
                    wrong_pairs+=bool(np.any(rows[a][sub]!=rows[b][sub]))
        return wrong_words,wrong_pairs,wrong_cells

    def monoid(trans,cap=3000):
        ident=np.arange(trans.shape[1],dtype=np.int32)
        maps=[ident]; words=[()]; ids={ident.tobytes():0}; table=[]
        for i,x in enumerate(maps):
            links=[]
            for a,t in enumerate(trans):
                y=t[x]; k=y.tobytes()
                if k not in ids:
                    if len(maps)>=cap: raise RuntimeError('monoid cap')
                    ids[k]=len(maps); maps.append(y); words.append(words[i]+(a,))
                links.append(ids[k])
            table.append(links)
        return maps,words,table

    def main():
        root=Path(sysconfig.get_path('stdlib'))
        files=['argparse','ast','calendar','collections/__init__','contextlib',
               'dataclasses','enum','inspect','pathlib/__init__','pprint',
               're/__init__','textwrap']
        pool=sorted(set(re.findall(r'[A-Za-z_][A-Za-z_0-9]*',
                       '\n'.join((root/(f+'.py')).read_text() for f in files))))
        import random
        rng=random.Random(20261130); rng.shuffle(pool)
        ascii_seeds=sorted(pool[:256])
        assert all(s.isascii() for s in ascii_seeds)
        scalars=[chr(i) for i in range(0x110000) if not 0xd800<=i<=0xdfff
                 and any(op(chr(i))!=chr(i) for op in OPS)]
        contexts=[s for c in scalars for s in ('A'+c,c+'A','a'+c+'a')]
        stages=[('ASCII corpus',ascii_seeds),
                ('single Unicode scalars',ascii_seeds+scalars),
                ('contextual strings',ascii_seeds+scalars+contexts)]
        old=None; prev=None
        for name,seeds in stages:
            xs,ids,tr=closure(seeds)
            sub=np.array([ids[x] for x in dict.fromkeys(seeds)])
            allsub=np.arange(len(xs))
            groups,rows=classes(tr,sub); closedgroups,_=classes(tr,allsub)
            print(name,'seeds',len(sub),'closure',len(xs),'sample classes',
                  len(groups),'closed classes',len(closedgroups),
                  'sample false under closure',stats(groups,rows,allsub),
                  'candidate pairs',sum(len(g)*(len(g)-1)//2 for g in groups))
            if old is not None:
                print('prior closed classes on current seeds',stats(old,rows,sub),
                      'on current closure',stats(old,rows,allsub))
            m,w,t=monoid(tr)
            print('monoid',len(m),'max shortest',max(map(len,w)),
                  'links',len(m)*len(OPS))
            if prev is not None:
                px,pi,pm,pw,pt=prev
                loc=np.array([ids[x] for x in px])
                back=np.full(len(xs),-1,dtype=np.int32)
                back[loc]=np.arange(len(px))
                old_keys={a.tobytes():i for i,a in enumerate(pm)}
                parent=[]
                for a in m:
                    restricted=back[a[loc]]; assert np.all(restricted>=0)
                    parent.append(old_keys[restricted.tobytes()])
                assert set(parent)==set(range(len(pm)))
                for j,links in enumerate(t):
                    for a,nxt in enumerate(links):
                        assert parent[nxt]==pt[parent[j]][a]
                from collections import Counter
                counts=Counter(parent)
                print('parent restriction:',len(parent),'to',len(pm),
                      'split parents',sum(n>1 for n in counts.values()),
                      'max children',max(counts.values()),
                      'transition checks',len(m)*len(OPS))
            if name=='single Unicode scalars':
                for group in groups:
                    found=False
                    for v in group[1:]:
                        u=group[0]; d=np.flatnonzero(rows[v]!=rows[u])
                        if len(d):
                            k=int(d[0]); x=xs[k]
                            print('counterexample',tuple(NAMES[a] for a in u),
                                  tuple(NAMES[a] for a in v),ascii(x),
                                  ascii(xs[rows[u][k]]),ascii(xs[rows[v][k]]))
                            found=True;break
                    if found:break
            prev=(xs,ids,m,w,t)
            test=sorted(set(seeds))[::max(1,len(set(seeds))//64)][:64]
            checks=0; total=0; saved=0
            for word in itertools.product(range(6),repeat=4):
                j=0
                for a in word: j=t[j][a]
                for x in test:
                    assert run(x,word)==run(x,w[j])==xs[m[j][ids[x]]]
                    checks+=1
                total+=len(word);saved+=len(word)-len(w[j])
            print('direct checked',checks,'primitive calls across all words',
                  total,'saved if shortest',saved)
            old=closedgroups
        print('version',sys.version,unicodedata.unidata_version,'numpy',np.__version__)

    if __name__=='__main__': main()
