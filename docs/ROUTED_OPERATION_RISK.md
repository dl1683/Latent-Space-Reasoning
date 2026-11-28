# Routing can destroy otherwise valid latent-operation guarantees

28 November 2026. Base b76b5aa1. Classification: mathematical foundation for
auditability, composition and lifetime edge economics. A scoped design result,
not a learned experiment, new gate or change to the frozen input/grader.

## Decision

The [library proposal](COUNTEREXAMPLE_DRIVEN_LATENT_LIBRARY.md) trains a
proposer, adversary and independent witness, and the
[admission note](CONTINUAL_WITNESS_ADMISSION.md) controls repeated testing of
individual modules. That is necessary but does not certify the system that
selects and composes those modules. Audit the routing policy and world jointly,
not merely the inventor's operation inventory. A change in routing can revoke
a statistical use guarantee even when every module and source is byte-identical.

This is the familiar selective-risk problem (see
[Geifman and El-Yaniv, 2017](https://arxiv.org/abs/1705.08500) and
[Jones et al., 2021](https://arxiv.org/abs/2010.14134)), here applied to the
query-blind library and late learned planner. The tail optimization below uses
standard positive-part/quantile mathematics related to
[Rockafellar and Uryasev](https://doi.org/10.21314/JOR.2000.038).
No novelty claim.

## One-step failure, without any distribution shift in the task inputs

Let X have a common audit distribution D, and let e_j(x) in [0,1] be the
conditional probability of error if module j is invoked at x. Suppose every
fixed module satisfies E_D[e_j] <= epsilon_j. This assumes a well-defined
counterfactual module error on the entire common operand domain. In practice
modules have different applicability; a common-domain audit must count wrong
applicability or define an appropriate restricted domain, not silently discard
failures.

The router selects at most one module, with probability r_j(x), where
sum_j r_j(x) <= 1. For this calculation assume that selection is independent
of the module's residual error randomness given X and the chosen module
(or include all shared information in X). We bound the event of an erroneous
invocation, not the downstream final-answer error. Abstention is a separate
event and is not necessarily a correct answer.

The actual invocation-error mass is R = sum_j E_D[r_j e_j].
For any lambda_j in [0,1],

    E_D[r_j e_j] <= lambda_j epsilon_j + E_D[(r_j-lambda_j)_+].

Proof: split r_j e_j into lambda_j e_j + (r_j-lambda_j)e_j, use
E[e_j] <= epsilon_j and 0 <= e_j <= 1. Minimize the right-hand side
over lambda_j independently for each j. This is tight over all permitted
error functions: allocate error mass epsilon_j to the highest-propensity
inputs, randomizing at the boundary if needed. In a finite uniform domain
with integer k_j = n epsilon_j, the optimum is the sum of the k_j
largest r_j values divided by n. This follows directly by moving error
mass from a lower-propensity point to a higher one. Different modules'
error functions are unconstrained relative to one another, so their
worst cases can be realized simultaneously. The resulting bound is
always <= 1 because each term is <= E[r_j].

For deterministic routing let c_j = P(route=j). Then the worst-case mass
is sum_j min(c_j, epsilon_j); conditional error given that route can be
min(1,epsilon_j/c_j) for c_j>0. For a concrete example take 100 equally
likely inputs and 100 modules. Module j fails only on input j. Every
module has 99% accuracy on D. The router always chooses module j on
input j; every invocation fails. The uniform random router independent
of the input has 1% error on the same error table. The point is not to
randomize a useful router blindly: it is that accurate marginal modules
do not establish correct specialization. Even one invocation suffices;
no long-chain compounding argument is needed. This is an adversarial
synthetic construction, not an estimated LSR error rate.

A useful development diagnostic is to estimate routing propensities on
independent unlabeled operands and inspect which module audit guarantees
would become vacuous. Plugging empirical propensities into this formula
is only a diagnostic unless sampling uncertainty, router randomness and
the applicable common-domain error bounds are controlled. Do not deploy
a stochastic router just to make this worst-case number smaller; compare
actual grounded outcome, refusal and lifecycle cost.

## Composed reasoning and revisions

With up to T calls, define F_t as a first erroneous invocation at step t,
including incorrect applicability in the event definition. Conditional
on the complete reached history H_t (including no previous invocation
error), if the actual routed step has error probability at most b_t(H_t),
then

    P(any erroneous invocation) = sum_t P(F_t)
      <= sum_t E[1{step t reached and no prior error} b_t(H_t)].

This is the disjoint first-error decomposition. It does not require
independence between steps. Unconditional per-module rates measured on
fresh independent operands do not supply those conditional hazards.
Inputs from earlier approximate modules may differ even if the task
distribution did not change. Furthermore, a wrong intermediate result can
be corrected, and an entirely correct set of module calls can still omit
a critical need or yield an unsupported final inference. Episode grading
is separately required. The formula is not a substitute for it.

Exact scoped proofs may establish a step's validity on all applicable
inputs; they still need a correct applicability witness and grounding.
For approximate modules, preserve distinct admission and use evidence:

* Module/coordinate/source/rule scope and exact proof or marginal audit.
* Router and applicability-policy version, selected operation and operand
  lineage at the actual call, including refusal and fallback.
* Independently graded routed episodes, including missed critical needs,
  false closure, source support, historical pins and unrelated regressions.

The first item can remain unchanged when a newly admitted module
intercepts an old route; the second and third cannot automatically be
transported. The existing [design](LATENT_WORLD_SYSTEM_DESIGN.md#43-query-blind-maintenance)
already requires protected-trajectory replay. That is an exact finite
regression check, not a population guarantee on unseen routes.

## Where to spend the audit budget

Rather than independently certifying every tentative empirical module
against a common audit distribution, use exact proofs where appropriate,
and treat unsupported modules as hypotheses that can guide discovery.
For the population claim, qualify a fixed routed episode policy on
fresh, independently graded episodes under declared task/revision
distribution and loss. Record all refusals and fallback costs; a low
error rate obtained by never resolving tasks is not competence. Keep
historical pins and protected regressions separate from new audit samples.

Illustrative arithmetic only: with a fixed policy, iid binary episode
failures, a 10% null failure rate and no observed failures, 29 independent
episodes suffice for a level-0.05 rejection of that null because
0.9^29 < 0.05. Certifying each of 100 fixed modules at the same marginal
10% threshold with a Bonferroni familywise 0.05 allocation requires
73 clean independent draws per module, or 7,300 module audits. These
are different estimands; 29 episodes do not certify 100 individual
modules, rare task families, future policies, or a whole-corpus guarantee.
Nor are audit episodes necessarily as cheap as module tests. This
comparison shows why the audit unit and claim must be explicit before
cost optimization. Repeated pipeline versions still need the lifetime
error accounting from the prior admission note; correlated pins cannot
be counted as independent worlds.

After the registered qualifications, a separate development comparison
should measure (a) marginal module validation, (b) validation on
operands induced by the frozen router, and (c) independently graded
end-to-end episodes. Compare learned selection against fixed routing,
incremental symbolic/exact execution and competent text reasoning
under equal evidence rights. Freeze the router before observing the
audit labels; if an edit changes selection, test newly routed cohorts,
not just formerly selected modules. Same-pin removal/restoration is
necessary to isolate causal benefit, but the removed arm is a distinct
policy and its risk is not inherited from the full arm. Measure rare
critical needs and refusals, and charge every witness and fallback.
Reject the economic claim if obtaining reliable routed use outweighs
the savings. No extra mandatory gate is introduced.

## Exact finite arithmetic check

Executed the following V8 enumeration. Four equally likely operands,
three modules; each route-probability row takes one of six distributions
with probabilities in {0,1/2,1}. For every routing table and integer
error budget k in [0,4], brute-force all binary error sets of size <= k
independently for each module. Independence of constraints makes the
sum of the maxima the exact joint optimum, without enumerating the
Cartesian product of error sets. Compare against the sorted-propensity
and positive-part expressions in integer units (denominator 8).

```js
const rows=[];
for(let a=0;a<=2;a++)
  for(let b=0;b<=2-a;b++) rows.push([a,b,2-a-b]);
let cases=0, comparisons=0;
for(const r0 of rows) for(const r1 of rows)
for(const r2 of rows) for(const r3 of rows){
  const rs=[r0,r1,r2,r3];
  for(let k=0;k<=4;k++){
    const masks=Array.from({length:16},(_,i)=>i)
      .filter(m=>m.toString(2).replace(/0/g,"").length<=k);
    const maxima=[];
    let predicted=0,dual=0;
    for(let j=0;j<3;j++){
      let v=rs.map(r=>r[j]);
      maxima.push(Math.max(...masks.map(mask=>
        v.reduce((a,w,i)=>a+((mask>>i)&1)*w,0))));
      predicted+=v.slice().sort((a,b)=>b-a).slice(0,k)
        .reduce((a,b)=>a+b,0);
      dual+=Math.min(...[0,1,2].map(l=>
        k*l+v.reduce((a,w)=>a+Math.max(0,w-l),0)));
      comparisons+=masks.length;
    }
    let exact=maxima.reduce((a,b)=>a+b,0);
    if(exact!==predicted||exact!==dual||exact>8) throw Error("failed");
    cases++;
  }
}
console.log({cases,comparisons,
  episode:Math.ceil(Math.log(.05)/Math.log(.9)),
  perModule:Math.ceil(Math.log(.05/100)/Math.log(.9))});
```

Result: 6,480 routing/budget combinations, 186,624 error-set
evaluations, all equalities and bounds passed; episode=29,
perModule=73. No corpus, learned model, held input or grader was used.
The current ordinary-reader qualification and policy/resource hold
remain the immediate research sequence.
