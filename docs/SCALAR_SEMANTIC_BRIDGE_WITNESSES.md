# Calibrate latent transport with independent semantic consequences, not hidden-state labels

28 November 2026 (local US time). Base `5efb5f1d`. Classification: necessary mathematical foundation for transport, auditability and selective source recovery. Follow-up to [operation-generated alignment](OPERATION_GENERATED_LATENT_ALIGNMENT.md#follow-up-certify-directions-of-transport-not-just-orbit-rank-28-november-2026). No learned model, new receiver, or change to the registered evaluation.

## Decision

The previous directional certificate assumed exact donor coordinates and a justified bound on the receiver latent-column error. In an actual corpus an independent reviewer can often establish only an externally meaningful consequence (e.g. payee changes, notice recipient unchanged), not a correct 896-dimensional activation or a bound on its Euclidean error. **Do not require an independent witness to label an entire latent state.** Instead, under a qualified local linear model, constrain the particular bridge effects that matter using independently adjudicated scalar consequences. This may make cross-region reuse auditable even when full chart calibration is expensive or unidentified.

This is an application of standard linear identifiability and LP duality/optimal recovery, not mathematical novelty. It does not establish that natural-language consequences have the required linear readouts. [Sutter et al., 2025](https://arxiv.org/abs/2507.08802) give a complementary reason to freeze the readout and bound the complexity of the alignment: arbitrarily expressive alignment can make causal abstraction vacuous; they report perfect interchange-intervention scores on an indirect-object task with randomly initialized language models and expressive maps. Do not allow a learned witness/readout to silently perform the reasoning the transferred operation is supposed to provide. [Geiger et al., 2024](https://proceedings.mlr.press/v236/geiger24a.html) provide a related intervention-alignment method; here the target is source-grounded computation reuse, not interpretation accuracy alone.

## Scope and exact boundary

Let T be an unknown real linear donor-to-receiver map, and x_i a declared donor effect (the result of a scoped operation on an independently aligned operand). Let q_i be a frozen, separately qualified receiver readout. A prospective source witness yields a scalar y_i and a justified absolute error allowance delta_i >= 0:

    |q_i^T T x_i + b_(g_i) - y_i| <= delta_i.

The optional b_g is an unrestricted additive offset common to a declared witness family g (for example, a shared measurement/calibration nuisance). Include it only when such a model is justified; it is not a universal model of semantic error. Set theta=(vec_row(T), b), and let the row a_i=(q_i tensor x_i, onehot(g_i)). Then the feasible set is |A theta - y| <= delta. Additional exact constraints may be appended as zero-width rows; check feasibility first. A contradiction requires investigation rather than setting the error budget after seeing the answer.

The desired effect is c^T theta, with c=(q_* tensor x_*,0) for a nuisance-free receiver consequence. No inverse bridge on unknown operands is covered by this result.

**Identifiability:** for noiseless, consistent evidence, the desired effect is unique iff c is in row(A). If c=A^T lambda, it is lambda^T y for every feasible theta. If c is outside row(A), there exists v in ker(A) with c^T v != 0; theta+t v preserves every witness but changes the desired effect without bound. The latter also holds for any nonempty bounded-error witness set when theta is otherwise unconstrained. Prior bounds on T or b, invertibility constraints, and nonlinearity may change that result; do not infer those bounds from the observed fit.

**Bounded errors:** for any lambda with A^T lambda=c,

    |c^T theta - lambda^T y| <= sum_i delta_i |lambda_i|.

This follows directly from the triangle inequality. No independent-noise assumption is needed. The best such uniform radius is

    r(c) = min_{A^T lambda=c} sum_i delta_i |lambda_i|.

This is sharp in the worst case over consistent observations: take y=0. The feasible region is centrally symmetric and the LP for max c^T theta subject to -delta <= A theta <= delta has dual r(c). With a finite optimum, LP strong duality proves equality; symmetry means the best interval at y=0 is [-r,r]. For a particular nonzero y, solve two LPs for the exact feasible extrema; the universal radius may be conservative. Without a feasible theta, neither certificate is valid. For a discrete outcome, publish a supported decision only if all feasible effects lie on its required side of a declared decision threshold, and only within the qualified semantic scope. No general guarantee of correctness outside that scope.

Witness rows can be rank-one in bridge coordinates. Independent coverage of donor directions and receiver readouts separately does NOT imply coverage of their tensor products. For a d-by-d bridge, observing e_i^T T e_i for each i constrains only d entries, not d^2; every off-diagonal effect remains unbounded without more assumptions. But if a requested scalar effect belongs to the observed row span, it can be certified without identifying the entire bridge. This is distinct from the earlier full receiver-column Frobenius certificate.

## A failure with repeated witnesses and a repair

Consider a single unknown signed effect t and shared offset b. Any number of measurements of t+b within a fixed per-measurement tolerance delta leave t unbounded. A new *signed* contrast -t+b, if independently meaningful and available in the same nuisance family, permits t=(y_+-y_-)/2 within delta when both tolerances are delta. With unequal tolerances the radius is their sum divided by two. Repeating t+b cannot remove arbitrary b or shrink the worst-case radius. This is not a statistical statement about averaging truly independent zero-mean observations; it is a deterministic shared-bias counterexample.

In a source corpus the signed contrast might be a difference between the verified consequences of two role swaps with the same reference context; the experiment must establish the readout, sign convention and offset cancellation independently. Merely asking the same model to paraphrase an answer in another form is not such a witness. If a contrast is not available, explicitly bound the nuisance from external evidence, restrict the effect, or refuse.

## Executed numerical audit

Local Python / NumPy / SciPy HiGHS; artificial rank-one witness rows; no semantic observations or model run. In 128 seeded designs (unknown 3-by-2 bridge and two family offsets; ten observations per design), checked 512 finite LP dual/primal pairs and 128 unbounded hidden-column controls. Every finite case passed; maximum numerical duality gap 2.487e-14. In 64 repeated-measurement designs, every same-family repeat left the desired effect unbounded and the added signed contrast reduced the radius to 0.25. Numerical tolerance 1e-7 (1e-9 on the final contrast), not formal interval arithmetic. The proof establishes the scoped guarantee, not these samples. The finite test draws row-space directions (including some nuisance components), and tests the algebraic certificate, not semantic probe discovery.

Reproduction:

```python
import numpy as np
from scipy.optimize import linprog
rng=np.random.default_rng(20261129)
finite=unbounded=0; worst=0.
for trial in range(128):
    A=[]
    for _ in range(10):
        x=rng.integers(-2,3,2); q=rng.integers(-2,3,3)
        g=np.eye(2,dtype=int)[rng.integers(2)]
        A.append(np.r_[np.kron(q,x),g])
    A=np.array(A,dtype=float)
    w=rng.integers(1,5,len(A))/4
    for _ in range(4):
        c=A.T@rng.integers(-2,3,len(A))
        n=A.shape[1]; m=len(A)
        dual=linprog(np.r_[w,w],A_eq=np.c_[A.T,-A.T],b_eq=c,
                     bounds=(0,None),method='highs')
        primal=linprog(-c,A_ub=np.r_[A,-A],b_ub=np.r_[w,w],
                       bounds=[(None,None)]*n,method='highs')
        assert dual.success and primal.success
        err=abs(dual.fun+primal.fun); worst=max(worst,err)
        assert err<1e-7
        assert np.max(abs(A@primal.x)-w)<1e-7
        finite+=1
    B=A.copy(); B[:,[1,3,5]]=0
    c=np.eye(B.shape[1])[1]
    p=linprog(-c,A_ub=np.r_[B,-B],b_ub=np.r_[w,w],
              bounds=[(None,None)]*B.shape[1],method='highs')
    assert p.status==3
    unbounded+=1
for k in range(1,65):
    A=np.tile([1.,1.],(k,1)); c=np.array([1.,0.]); w=np.ones(k)/4
    def width(A,w,c):
        return linprog(-c,A_ub=np.r_[A,-A],b_ub=np.r_[w,w],
                       bounds=[(None,None)]*len(c),method='highs')
    assert width(A,w,c).status==3
    A=np.r_[A,[[-1.,1.]]]; w=np.r_[w,.25]
    p=width(A,w,c)
    assert p.success and abs(-p.fun-.25)<1e-9
print(dict(finite=finite,unbounded=unbounded,repeat_controls=64,
           worst_duality_gap=worst))
```

## One decision-changing test, not another receiver

Add this as an optional diagnostic to the [existing crossed semantic-repair proposal](SEMANTIC_REPAIR_DISTILLATION.md), after the registered reader/planner/held comparison sequence. Do not change the registered protocol or add a required gate.

- Freeze the local bridge family, qualified receiver readout, donor edit scope and prospective consequence labels before observing destination repair outcomes. Separate readout calibration, probe selection and independent semantic adjudication. A categorical label is not automatically a real-valued linear constraint with a known delta; establish such a witness model on independent development data or use the existing discrete falsification route.
- Let a source-only worker propose contrasts over material roles, times or authority levels, including protected unrelated facts. It must identify which witness would exclude competing transfer outcomes. Select by expected reduction of uncertainty per charged source/verification cost, not rank or semantic similarity alone; rank-based or random probes are controls. A generated orbit supplies candidate probe operands, not independent evidence.
- For a transfer query, track whether the effect is identified, bounded but undecidable, contradictory, or outside witness scope. Retain witness coefficients/provenance, source pin, readout and operator versions, error assumptions and nuisance group. On revision, revoke any affected witness or nuisance assumption and recompute the scoped certificate; untouched historical pins keep their original meaning. This is a proposed design, not measured incremental maintenance.
- Compare full paired-state calibration, direct receiver-side learning, strong text/rule and warm exact controls, and the same inventor at task time. A direct witness of the target outcome is a strong control and may be cheaper than bridging. The bridge only earns its cost if earlier independently validated source-only consequences enable later, *different* composed outcomes, without querying the held task during maintenance. Independently check late outcomes, role invariance, uncertainty/refusal, same-pin removal/restoration, and memory omitted. Charge witness production, local linear fits/LPs, storage, verification and invalidation; the bridge can be too expensive or too restrictive.
- If independently adjudicated scalar bounds cannot be obtained for learned effects, or matched text/exact controls dominate, stop this arm. Do not manufacture a numerical error budget from the same backbone's internal agreement.

Reader qualification is still the highest-leverage empirical blocker: direct git checkout failed DNS, host cgroup limit is 4 GiB (about 3.52 GiB immediately uncharged), below the registered 12 GiB floor. Backend qualification, independent input-only handoff, explicit owner authorization and hard deadline remain outstanding. Frozen evaluation untouched. No speculative receiver change.
