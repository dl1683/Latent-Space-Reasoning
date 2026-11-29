# Align latent worlds by their operations, not just paired observations

28 November 2026. Base `08fcbce6`. Classification: necessary mathematical foundation for compatibility, transport and eventual edge economics. Exact synthetic arithmetic audit, no learned model, source semantics, new receiver, or change to the registered reader/held evaluation.

## Decision

The [semantic repair proposal](SEMANTIC_REPAIR_DISTILLATION.md) calls for donor-to-receiver operator transfer. The existing [compatibility diagnostic](LATENT_COMPATIBILITY.md) fits state correspondence and then tests commutation. A third option is to *use already qualified common operations to generate correspondence*. Two local latent charts may have few paired source observations, yet possess compatible operations that expose many more directions. The alternative to opening many more source pairs is to extend a bridge using internal dynamics, with a closure check that can refuse misleading alignments. This directly addresses the question of how latent workers could reorganize and exchange computations without repeatedly decoding the corpus.

This is standard reachable-subspace/intertwiner mathematics, related to minimal realization and similarity in control theory (see [De Schutter, 2000](https://doi.org/10.1016/S0377-0427(00)00341-1)). It complements rather than supersedes the [predictive closure note](NATIVE_INTERVENTION_CLOSURE.md): that note discovers coordinates from consequences in one world; this note extends an alignment using matching operations in two worlds. It assumes known linear maps, not that those maps are actually learned or semantically valid.

## Exact paired-orbit construction

Let A_i and B_i be corresponding linear maps on finite-dimensional spaces X and Y over the same field. Let (x_j,y_j) be independently witnessed anchor pairs. Define the paired space

    W = span{ (A_w x_j, B_w y_j) : all finite words w, all anchors j }.

Write U=projection_X W and V=projection_Y W. W is the smallest subspace containing the anchors and closed under each block-diagonal (A_i,B_i). It can be constructed by retaining a basis of independent pairs, applying all common actions to each basis pair, and adding independent successors until closed. There are at most dim X + dim Y independent pairs, so the number of paired successor evaluations is at most m(dim X + dim Y) for m shared actions, plus the supplied anchors. This is not a bound on the cost of applying actions, eliminating columns or certifying semantics.

There is a unique linear bijection T:U -> V satisfying all anchor correspondences and intertwining the common actions on U if and only if

    dim W = dim U = dim V.

Proof: if the dimensions agree, both projections restricted to W are bijections. Set T = projection_Y composed with the inverse of projection_X. Invariance of W establishes T A_i = B_i T on U. Every anchor is preserved. Any map satisfying those equations must map every orbit pair correctly and hence agree on its span. Conversely, if such a T exists, every generated pair belongs to its graph; the two projected spans are U and V, so the graph and both projected spaces have equal dimension. A dependent source combination with a nonzero target combination (or vice versa) is a witness of failure. Checking only independent correspondences is insufficient: closing transitions that produce dependent pairs are often the crucial test.

If a newly invented donor operation M is linear and preserves U, the transported operation on V is uniquely T M T^{-1}. M was not part of the alignment construction. If M leaves U, this certificate alone does not supply the missing target direction. An approximate learned case needs independent consequence witnesses, conditioning/noise analysis and held composition tests; do not use exact rank on noisy floating point activations. The argument certifies internal compatibility of the specified maps and anchors, not truth of their semantic content, provenance or task utility.

## Executed exact control

Field GF(2); matrices encoded as binary column vectors, deliberately artificial. No pretrained model or external data; these are verification of a mathematical mechanism, not a semantic experiment.

- Enumerated all 16 donor maps, 16 receiver maps and nine nonzero anchor pairs in dimension two: 2,304 cases. Compared the paired-space decision with an independent exhaustive oracle enumerating all six invertible maps and checking commutation on the complete reachable donor span. All decisions matched; 432 compatible cases, of which 144 had full rank. Partial compatible maps are not advertised as full chart alignment.
- In 64 seeded dimension-12 synthetic trials, the shared action is a cyclic shift. The receiver has a hidden invertible change of basis built from elementary shears. The learner receives one paired anchor and both action maps, but not the hidden change of basis. All 64 closures reach rank 12 with 12 paired successor evaluations each (24 individual action applications). Across trials this yields 704 additional independent orbit pairs from 64 externally supplied anchors. The final dependent closing edge is checked, not skipped. Across all 4,096 receiver states in each chart, the reconstructed map matches the hidden chart and the transported new random donor operation matches oracle conjugation: 262,144 paired state/operation checks, all exact.
- Corruption control: change the final transition of the cycle to zero in the receiver before conjugation. The first 12 orbit pairs are unchanged, so a fit on those pairs alone looks perfect; the next transition disagrees. Closure rejects all 64 cases. Both projected ranks are still 12 but the paired-space rank is 24.
- Scope control: two disjoint six-cycles; one anchor reaches only the first six coordinates. An independent shift of the second block preserves all common action and anchor equations. A new operation mapping the first anchor into the second block can have two different target images (binary vectors encoded by 64 and 128). The other six directions are not identified by the bridge. A second anchor or independent cross-block operation could resolve this, but cannot be assumed.

These are exact finite tests, not independent statistical samples, a latent compression result, or an economic speedup. One anchor versus twelve directly paired basis states is an external-correspondence count under supplied compatible dynamics, not a source-reading benchmark. The costs of constructing and validating the shared actions and transporting the new module may dominate. General nonlinear transitions need not have finite linear closure.

## Research decision for the existing learned intervention study

Do not build another receiver. Within the registered future crossed donor/receiver semantic-repair study, compare (a) direct paired state calibration, (b) operation-generated calibration with the *same* initial independently witnessed anchors and prequalified shared semantic operations, and (c) direct target-side fitting and a competent text-to-rule/solver baseline with equal supervision and access. Test the native dynamics before attempting transfer, hold the new repair operation out of bridge fitting, and vary the number of external anchors, compositions and genuinely independent scope dimensions.

An intended use: local regions share a verified notion of time advance or role succession, but use different latent coordinates. Workers could use those existing motions to build a local bridge, then test a new role-specific correction on receiver facts not seen by the donor. A transition that silently crosses authority scope, changes protected facts, or contradicts a known relation should falsify the bridge. Use a counterexample to request a new independent anchor or restrict the transport scope, not to silently train on the late task. Record anchors, shared-operation version, dependent closure witnesses, source/authority lineage and applicability. A revision to an anchor or any shared action can invalidate the bridge; immutable historical pins remain valid for their original scope.

In a learned system, an induced orbit is not a new independent semantic observation. It must not be counted as additional human-verified examples or evidence that the source corpus supports an unseen fact. Score independent late consequence accuracy, wrong-role transfer, retained historical behavior, same-pin module removal/restoration and the same inventor on demand. Charge bridge construction, repeated transitions, numerical conditioning, independent verification, source reopening and maintenance. If generated alignment needs as much source supervision or compute as direct calibration or the conventional incumbent, do not scale. The current four-case independent ordinary-reader gate, subsequent planner and integration gates remain unchanged. Local checkout DNS failed and the 4 GiB cgroup cap is below the 12 GiB registered floor; backend qualification, independent input-only packet and explicit owner authorization remain outstanding.

## Reproduction

Run as JavaScript in Node or any current V8 engine. The audit uses no external packages. Integer bit operations are exact for these dimensions.

```js
function apply(cols,x){let y=0;for(let i=0;i<cols.length;i++)if(x&(1<<i))y^=cols[i];return y;}
function add(b,x){for(let i=b.length-1;i>=0;i--)if(x&(1<<i)){if(b[i])x^=b[i];else{b[i]=x;return true;}}return false;}
function rank(xs,n){let b=Array(n).fill(0);for(const x of xs)add(b,x);return b.filter(Boolean).length;}
function closure(A,B,seeds,d){
 const b=Array(2*d).fill(0),todo=[];
 function push(x,y){if(add(b,x|(y<<d)))todo.push([x,y]);}
 for(const [x,y] of seeds)push(x,y);
 let calls=0;
 for(let k=0;k<todo.length;k++)for(let j=0;j<A.length;j++){let [x,y]=todo[k];push(apply(A[j],x),apply(B[j],y));calls++;}
 let l=rank(todo.map(p=>p[0]),d),r=rank(todo.map(p=>p[1]),d);
 return {pairs:todo,l,r,ok:l===r&&l===todo.length,calls};
}
function mapFrom(pairs,d){
 const b=Array(d).fill(0),v=Array(d).fill(0);
 for(let [x,y] of pairs){for(let i=d-1;i>=0;i--)if(x&(1<<i)){if(b[i]){x^=b[i];y^=v[i];}else{b[i]=x;v[i]=y;break;}}}
 return x=>{let y=0;for(let i=d-1;i>=0;i--)if(x&(1<<i)){if(!b[i])return null;x^=b[i];y^=v[i];}return y;};
}
let small=0,accepted=0,full=0;
const all2=Array.from({length:16},(_,i)=>[i&3,i>>2]);
const invertible2=all2.filter(c=>rank(c,2)===2);
for(const a of all2)for(const b of all2)for(let x=1;x<4;x++)for(let y=1;y<4;y++){
 const c=closure([a],[b],[[x,y]],2);
 let S=new Set([0,x]);let prior=-1;while(prior!==S.size){prior=S.size;for(const u of [...S]){S.add(apply(a,u));for(const v of [...S])S.add(u^v);}}
 const ok=invertible2.some(t=>apply(t,x)===y&&[...S].every(u=>apply(t,apply(a,u))===apply(b,apply(t,u))));
 if(c.ok!==ok)throw Error("oracle mismatch");small++;if(ok){accepted++;if(c.l===2)full++;}
}
let seed=138641;
function rnd(n){seed=(Math.imul(seed,1664525)+1013904223)>>>0;return (seed>>>8)%n;}
const d=12,N=1<<d,I=Array.from({length:d},(_,i)=>1<<i),A=I.map((_,i)=>I[(i+1)%d]);
const A_bad=A.slice();A_bad[d-1]=0;
let transport=0,corrupt=0,generated=0,maxCalls=0;
for(let s=0;s<64;s++){
 let T=I.slice();for(let j=0;j<80;j++){let u=rnd(d),v=rnd(d-1);if(v>=u)v++;T=T.map(x=>x&(1<<u)?x^(1<<v):x);}
 const inv=mapFrom(T.map((x,i)=>[x,I[i]]),d);
 const B=I.map(x=>apply(T,apply(A,inv(x))));
 const Bbad=I.map(x=>apply(T,apply(A_bad,inv(x))));
 const c=closure([A],[B],[[1,T[0]]],d);
 const bad=closure([A],[Bbad],[[1,T[0]]],d);
 if(!c.ok||c.l!==d||c.calls!==d||bad.ok||bad.l!==d||bad.r!==d||bad.pairs.length!==2*d)throw Error("closure");
 let x=1,y=T[0];for(let j=0;j<d;j++){if(y!==apply(T,x))throw Error("prefix");x=apply(A,x);y=apply(Bbad,y);}if(y===apply(T,x))throw Error("bad prefix");
 corrupt++;generated+=c.pairs.length-1;maxCalls=Math.max(maxCalls,c.calls);
 const learned=mapFrom(c.pairs,d),back=mapFrom(c.pairs.map(([x,y])=>[y,x]),d);
 const M=I.map(()=>rnd(N));
 for(let z=0;z<N;z++){if(learned(z)!==apply(T,z)||learned(apply(M,back(z)))!==apply(T,apply(M,inv(z))))throw Error("transfer");transport++;}
}
const C=I.map((_,i)=>I[Math.floor(i/6)*6+(i+1)%6]);
const c=closure([C],[C],[[1,1]],d);
const H=I.map((x,i)=>i<6?x:C[i]);
if(!c.ok||c.l!==6||I.some(x=>apply(H,apply(C,x))!==apply(C,apply(H,x)))||apply(H,1)!==1||apply(H,I[6])===I[6])throw Error("partial");
console.log({small,accepted,full,transport,corrupt,generated,maxCalls,partialRank:c.l,ambiguousImages:[I[6],apply(H,I[6])]});
```

Expected: small=2304, accepted=432, full=144, transport=262144, corrupt=64, generated=704, maxCalls=12, partialRank=6, ambiguousImages=[64,128].


## Follow-up: certify directions of transport, not just orbit rank (28 November 2026)

Classification: necessary mathematical foundation for compatibility and selective source recovery. This follows the question left open above: can a full-rank generated orbit support *reliable* new operations? No learned run, new receiver, or change to the registered evaluation.

**Decision:** do not use a full-rank bridge or small average commutation residual as a sufficient admission criterion. Ask whether the particular consequence that a transferred operation needs is identifiable within the observed calibration uncertainty. A worker can then spend additional evidence on the relevant weak direction rather than calibrate every latent coordinate again. The scoped result below is ordinary linear inverse-problem mathematics, not a novel theorem or an assertion that neural semantic errors have a known norm bound.

### A full-rank bridge can hide an entirely wrong edit

Use real d-dimensional coordinates with standard basis e_i, d >= 2. The common observed action A=B is a nilpotent shift: A e_i=e_(i+1) for i<d-1, A e_(d-1)=alpha e_d, A e_d=0, with alpha>0. The independently witnessed anchor is e_1 in both worlds. Its complete paired orbit yields X=Y=diag(1,...,1,alpha), full rank. Exact calibration would identify the identity.

Now allow absolute Frobenius tolerance epsilon in the paired-column residual and in the action commutation residual (each checked separately). Two invertible, even orthogonal, candidate bridges are T+=I and T-=diag(1,...,1,-1). Both preserve the exact anchor. T- has ||T- X - Y||_F=2 alpha, and ||B T- - T- A||_F=2 alpha. Hence both bridges pass both approximate checks when 2 alpha <= epsilon. The closing action on e_d also agrees. The minus bridge is NOT an exact intertwiner; this is an approximate-compatibility ambiguity, not a counterexample to the exact theorem above.

Let the held donor edit M send e_1 to e_d and every other basis vector to zero. Its two candidate conjugates produce +e_d and -e_d on the common anchor. The fixed unit readout e_d^T gives +1 versus -1: an order-one error despite arbitrarily small tolerated calibration/commutation disagreement. With a newly witnessed unit e_d pair (same absolute error budget), T- is excluded, whereas repeatedly measuring only e_1 does not distinguish the two candidates. The exact-action case would simply reject T-; the concern is learned/approximate action compatibility, not known noiseless matrices.

### An operation-conditioned certificate

For fixed exact donor columns X, measured receiver columns Y, consider all unconstrained real linear maps T with ||T X - Y||_F <= epsilon. Let X^+ be the Moore-Penrose inverse, T0=Y X^+, P=X^+ X, and R=Y(I-P). The set is empty if ||R||_F>epsilon. Otherwise rho=sqrt(epsilon^2-||R||_F^2).

For a requested donor effect x in col(X), all feasible receiver effects lie in the **exact closed ball**

    center = T0 x
    radius = rho ||X^+ x||_2.

Indeed, (T-T0)X has rows in row(X), orthogonal in Frobenius inner product to R. Its Frobenius norm is at most rho. Put u=X^+x. Then (T-T0)x=((T-T0)X)u, bounded by rho||u||. For any unit receiver vector v and u != 0, set W=rho v u^T/||u|| and T=T0+W X^+. Since u belongs to row(X), WX^+X=W. This realizes the boundary in any direction, with equality in the residual budget. Scaling W realizes the interior; x=0 is trivial. If x is outside col(X), a map vanishing on col(X) can change T x without bound. Extra norm, invertibility, exact anchor or compatibility restrictions may shrink the feasible set, so this ball is still a safe outer enclosure, not necessarily sharp with those restrictions. If epsilon includes an exact anchor it is conservative to ignore the separate anchor equality.

For a fixed receiver readout q, the uncertainty radius is ||q|| times that radius. For a donor operand already independently aligned, use x=M operand (or the result of a held donor composition) and compare the decision margin to the directional radius. This does not certify applying an inverse bridge to a previously unaligned receiver operand, nonlinear intermediate compositions, an uncertain readout, or correctness of M itself. Those need separate evidence and propagation bounds.

In the example with rho=epsilon, e_1's radius is epsilon; e_d's radius is epsilon/alpha. Adding a unit e_d column and its corresponding observation with the same *total* calibration error bound makes the latter epsilon/sqrt(1+alpha^2); adding another e_1 column leaves it unchanged. With an exact e_d correspondence the weak direction is fixed. Repeated generated measurements must not be counted as independent evidence; correlated errors may grow the total budget. The metric/norm must be declared in the native charts (or transformed with a change of coordinates), and learned errors need independently justified bounds; the computation itself cannot supply those bounds.

### Executed audit

Local Python, NumPy, fixed seed; no model or private cases. Enumerated 31 dimensions (2–32) and 24 dyadic weights (2^-1 through 2^-24), epsilon=2^-10. All 744 designs have full rank; 434 permit the opposite unit-consequence bridges at both stated tolerances. This is a constructed parameter grid, not a prevalence estimate. In 128 dense real-valued random designs (64 full row rank, 64 deficient; rank-conditioned singular values from 1 to 1e-4), 2,048 directional extremizer and feasibility checks passed; worst relative attainment discrepancy 6.73e-15 and worst Frobenius budget discrepancy 2.79e-13. A further arbitrary feasible perturbation in each check respected the ball, and all 64 deficient designs had an invisible null-space edit. Numerical checks use 1e-7 tolerance, not formal interval arithmetic. The proof, not the sampling, establishes the scoped bound.

Reproduction:

```python
import numpy as np
from fractions import Fraction

eps = Fraction(1, 1024)
cases = ambiguous = 0
for d in range(2, 33):
    for k in range(1, 25):
        a = Fraction(1, 2**k)
        X = [Fraction(1)]*(d-1) + [a]
        assert all(X)
        residual = 2*a
        assert residual == abs(a-(-a))
        assert abs(1-(-1)) == 2
        if residual <= eps:
            ambiguous += 1
            assert eps/a >= 2 and 2 > eps
        cases += 1
assert (cases, ambiguous) == (744, 434)

rng = np.random.default_rng(20261128)
checks = 0
for trial in range(128):
    n, m, p = 8, 12, 5
    r = 4 if trial%2 else 8
    U = np.linalg.qr(rng.normal(size=(n,r)))[0]
    V = np.linalg.qr(rng.normal(size=(m,r)))[0]
    X = (U*np.geomspace(1.,1e-4,r))@V.T
    P = V@V.T
    trueT = rng.normal(size=(p,n))
    R = rng.normal(size=(p,m))@(np.eye(m)-P)
    R *= 0.3/np.linalg.norm(R)
    Y = trueT@X+R
    Xp = np.linalg.pinv(X,rcond=1e-10)
    fit = Y@Xp
    budget = 0.5
    rho = np.sqrt(budget**2-np.linalg.norm(Y-fit@X)**2)
    for _ in range(16):
        x = U@rng.normal(size=r)
        u = Xp@x
        direction = rng.normal(size=p)
        direction /= np.linalg.norm(direction)
        W = rho*np.outer(direction,u/np.linalg.norm(u))
        candidate = fit+W@Xp
        bound = rho*np.linalg.norm(u)
        value = direction@((candidate-fit)@x)
        assert abs(value-bound)/max(1.,bound) < 1e-7
        assert abs(np.linalg.norm(candidate@X-Y)-budget) < 1e-7
        E = rng.normal(size=(p,m))@P
        E *= rho/np.linalg.norm(E)
        trialT = fit+E@Xp
        assert np.linalg.norm(trialT@X-Y) < budget+1e-7
        assert np.linalg.norm((trialT-fit)@x) <= bound+1e-7*max(1.,bound)
        checks += 1
    if r<n:
        _,_,vh = np.linalg.svd(U.T,full_matrices=True)
        v = vh[-1]
        z = rng.normal(size=p)
        invisible = np.outer(z,v)
        assert np.linalg.norm(invisible@X) < 1e-10
        assert np.linalg.norm(invisible@v-z) < 1e-10
assert checks == 2048
```

### What to do with this result

Within the existing crossed semantic-repair proposal, compare a rank-based generated bridge to consequence-directed calibration using the same initial anchors and equal total cost; deliberately include a weak role/time distinction, a new operation that amplifies it, and irrelevant strong directions. Use independently witnessed effects to estimate error and choose which source observation to reopen. Keep exact anchor provenance and do not silently turn missing/ill-conditioned directions into zeros. Validate both direct consequences and a novel multi-operation chain after revision, with same-pin ablation/restoration. Compare direct destination fitting, a text/symbolic incumbent and the same inventor on demand. If selective calibration cannot reduce independently measured source and compute cost without losing consequence accuracy, drop this arm. This complements the existing scalar-observation bounds for uncertain operators: here the unknown is the cross-world bridge and the requested effect is generated by a different operator. No additional gate or deterministic implementation is proposed. Reader qualification still comes first; the actual host is capped at 4 GiB with about 3.53 GiB immediately uncharged, direct checkout DNS failed, and backend qualification, input-only handoff and explicit owner authorization remain outstanding.
