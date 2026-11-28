# Latent feature migration: what can be revised without reopening the corpus?

28 November 2026. Classification: mathematical foundation for persistent revision,
compatibility and edge economics. Extends the fixed-feature local fitting discussion in
[COUNTEREXAMPLE_DRIVEN_LATENT_LIBRARY.md](COUNTEREXAMPLE_DRIVEN_LATENT_LIBRARY.md).
This is a scoped exact result about additive sufficient statistics, not a new receiver,
a learned result, a new gate, or an assertion that corpus semantics are linear.

## Decision

A self-improving world cannot assume its own feature coordinates will remain fixed forever.
Distinguish (1) changes to observations under a fixed feature map, (2) migrations of the
feature map itself, and (3) inventions of new distinctions not recoverable from the old
representation. An observation-edit journal can solve the first without solving the
other two. Reorganize knowledge in local, versioned charts over stable source-associated
observations, with explicit transport or selective recovery. Do not silently revise
the entire shared encoder and keep serving its old learned operators as if compatible.

## Exact replay-free migration

For fixed witnessed probe rows (x_i,y_i), x_i in R^d and y_i in R^p, retain the
unregularized moments C = sum x_i x_i^T and H = sum x_i y_i^T. The old ridge head
is W = (C + lambda I)^(-1) H, lambda > 0. If a new representation satisfies
x'_i = A x_i for every retained training observation, with the same y_i, then

    C' = A C A^T,    H' = A H.

These are the fresh-fit sufficient statistics for the new features, even if A is
rectangular or rank deficient. An affine map is covered by storing an intercept
coordinate or the count and first moments. This costs matrix operations independent
of the number of old probes; it does not include proving the feature relation or
migrating every individually stored observation, its provenance or the router.

**Fresh fit is not the same as preserved behavior.** If A is square and invertible,
W' = A^(-T) W gives exactly the same predictions on transported operands. To make
this the new optimizer, use the transformed regularizer lambda tr(W'^T A A^T W')
rather than lambda ||W'||_F^2. This follows by substituting W = A^T W' into the
old objective; the new normal matrix is A(C + lambda I)A^T. Unchanged isotropic
ridge suffices for an orthogonal A, not for a general scaling or shear. A rank-
reducing map can preserve an existing linear head on the full operand space
only if each column of W belongs to range(A^T); on a restricted operand domain
the corresponding requirement holds modulo its annihilator. These conditions
do not guarantee semantic validity or preservation of nonlinear transitions.

## Which new features are recoverable from the old moments?

For a finite admissible observation domain D, write the retained additive statistics
as T(n)=F n, where n is a nonnegative integer histogram over D and the rows of F
are rational-valued functions on D. A proposed new moment is g n for a rational
row g. Assume arbitrary finite multisets, and exact arithmetic.

**Criterion:** g n is determined by T(n) for all such multisets if and only if
g is in the row span of F.

Sufficiency: if g=a^T F then g n=a^T T(n). Necessity: if g is outside that span,
there exists a rational h in ker(F) with g h nonzero (row-space/nullspace duality
over Q). Clear denominators to make h integral and split it into its positive
and negative parts, h=h_plus-h_minus. The two nonnegative histograms have equal
T and different g moments. If the count is included in F they also have equal
size. Even an arbitrary nonlinear decoder of T cannot distinguish these worlds.
This argument need not apply to a constrained distribution, restricted count
or additional non-additive retained data; the collision must be admissible.

For any newly proposed feature f on D, apply the criterion to each entry of
f f^T and f y^T, not just to f. A nonlinear feature migration can sometimes be
recovered if the appropriate higher-order statistics already exist. But no
fixed small collection of additive statistics suffices for all possible new
features: for each point d in D, choosing f to be its indicator makes the Gram
entry equal n_d. If the retained statistic must recover all those counts, F
must have rank |D|. This is a rank statement for this summary family, not a
general bit bound for arbitrary corpus encoders or a realistic storage estimate.
It does not rule out approximate or workload-restricted learning.

Concrete collision, even retaining the count and all raw first and second moments:

    world A: (-1,+1), (0,-1), (0,-1), (+1,+1)
    world B: (-1,-1), (0,+1), (0,+1), (+1,-1)

Both have n=4, sum x=sum y=sum xy=0, sum x^2=2, sum y^2=4.
Both fit the same old scalar ridge head W=0. A new feature z=x^2 gives
sum z^2=2 in both worlds but sum zy=+2 versus -2. With lambda=1,
the new optimal heads are +2/3 and -2/3. A new semantic distinction could
similarly expose an interaction invisible to the currently fitted operations.
This algebraic example is synthetic, not evidence of a real semantic failure.

## Executed checks

V8 executed the following exact small-integer audit twice with identical results.
For every histogram on x in {-1,0,1}, y in {-1,+1}, each multiplicity 0,1,2:
713 distinct retained-moment keys among 729 histograms; 16 keys had distinct
new (Gram, target cross-moment) pairs. All 18,225 affine moment checks passed.
All 4,374 nonzero scalar transport/regularizer checks passed; the unchanged
isotropic penalty changed the prediction coefficient in 2,232 of those cases.
These counts are exhaustive within the declared finite domain, not error rates
for a trained system.

```js
const pts=[[-1,-1],[-1,1],[0,-1],[0,1],[1,-1],[1,1]],groups=new Map();
let aff=0,sc=0,ordinaryChanges=0;
for(let k=0;k<729;k++){
  let v=k,c=pts.map(()=>{let n=v%3;v=Math.floor(v/3);return n});
  let s=f=>pts.reduce((t,[x,y],i)=>t+c[i]*f(x,y),0);
  let n=s(()=>1),X=s(x=>x),Y=s((x,y)=>y),G=s(x=>x*x),
      H=s((x,y)=>x*y),J=s((x,y)=>y*y);
  let key=[n,X,Y,G,H,J].join(","),
      target=[s(x=>x**4),s((x,y)=>x*x*y)].join(",");
  if(!groups.has(key))groups.set(key,new Set());
  groups.get(key).add(target);
  for(let a=-2;a<=2;a++)for(let b=-2;b<=2;b++){
    if(s(x=>(a*x+b)**2)!==a*a*G+2*a*b*X+b*b*n ||
       s((x,y)=>(a*x+b)*y)!==a*H+b*Y)throw Error("affine");
    aff++;
  }
  for(let a of [-3,-2,-1,1,2,3]){
    let g=s(x=>(a*x)**2),h=s((x,y)=>a*x*y);
    if(a*a*h*(G+1)!==a*H*(g+a*a))throw Error("metric");
    if(a*h*(G+1)!==H*(g+1))ordinaryChanges++;
    sc++;
  }
}
console.log({worlds:729,groups:groups.size,
  ambiguous:[...groups.values()].filter(x=>x.size>1).length,
  aff,sc,ordinaryChanges});
```

## Architecture implication and later discriminating comparison

Known continual-learning prior art already adapts stored features instead of raw
training images ([Iscen et al., CVPR 2020](https://arxiv.org/abs/2004.00713)), and
learns a forward drift projector for retained prototypes
([Gomez-Villa et al., 2024](https://arxiv.org/abs/2407.08536)).
These are relevant controls, not proof of exact source-level migration.
The equations and span argument above are standard linear algebra, not a priority
claim. Prior LSR transport controls already distinguish geometric alignment from
evidential admission; this extends that distinction to fitted statistics.

A worker's proposed new chart should have a source/feature generation, domain,
declared old-to-new relation (or unresolved residual), and operation-dependency
scope. Transport unchanged operations only on the justified domain, test old
predictions and current witnesses independently, and retain earlier pins.
Train the worker to propose new features that yield independently verified
novel consequences, not merely geometrically compatible maps. Where sufficient
statistics cannot support a new distinction, choose between expanding the
retained observation-level latent basis, selectively re-encoding source
evidence, and preserving an explicit unknown. No free recovery. For local
head subtraction after migration, the old per-probe row or sufficient contribution
still needs to be recoverable; global moment transport alone cannot delete a
particular source contribution. Multiple successive approximate transports may
accumulate error; do not infer lifetime validity from one small residual.

Later, under a separate approved learned acquisition study, compare:
- fixed shared encoder with new local operators;
- learned forward projector/compatible local chart migration with the same
  observations and witnesses;
- selective replay or full fresh encoding (as a costed comparator/oracle,
  respectively), and warm exact/text world revision.

Use a chronological source-only maintenance stream, unseen independently chosen
late tasks and new role/feature distinctions. Include a known invertible
coordinate change, a change that destroys a relevant distinction and an actual
semantic revision; report them separately. Keep the same task reasoner and
source pin for remove/restore, and include memory omitted. Measure unchanged
consequences, newly enabled consequences, false closure, source reopening,
retained backing and migration costs. If fixed features with local modules
match learned migration at lower full cost, do not add global encoder drift.
If selective replay wins, report that rather than claiming encode-once
universality. The exact moment check is a unit diagnostic, not the experiment.

The frozen ordinary reader remains the immediate registered prerequisite.
No held material, grader, model execution, backend pin, authorization, or
registered evaluation sequence changed.
