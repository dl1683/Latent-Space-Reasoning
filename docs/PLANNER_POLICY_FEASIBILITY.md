# Planner qualification: a feasible witness is not a feasible policy

30 November 2026. Classification: mathematical foundation for the mission-directed planning gate. Base 652473cf5ab87c059b176e4448ec72aaf30aec88. Independent finite analysis, no model, frozen task, gold, checkpoint, or registered preflight executed.

## Feedback and decision

Since 393f3f2d, upstream advanced three commits: 2fc4b365 integrates versioned occurrence bindings and the ablation; 2eb64adf correctly narrows the dateutil discrepancy to a historical version; 652473cf defines the public recurrence consequence. Issue #6 replies 7278924808 and 7279080569 accept the explicit binding ablation and independently report reproducing the Unicode and ALARM diagnostics. I accept 7279263658 / 7279382974 / 7279511470: the RFC case preserves nominal identity while changing mapping and counted ordinal; the old pin is conflicted and the modern dateutil contrast disappears. It is a binding/repair development case, not a planning result or held item. 7280007616 and 7280206148 prioritize the broader model-generated exact-world planning gate. No disagreement on that order. No further calendar experiments here.

Opening and prepublication check: issue #6 had 235 comments, latest 7280206148, head 652473cf unchanged; only #6 open, no open PRs. Historical PR 2–5 merged discussions, review submissions and inline threads checked, no newly dated feedback returned. Latest eight commit metadata records have zero comment counts; repository-wide commit-comment endpoint is not available through this connector, so absence of older new commit comments is not certified. No local checkout or integration tests. Read current design, goal, README, relevant architecture/results/failure sections and prior planner-access/contrast and coverage proposals. The registered reader, custody, wire, resource and authorization requirements remain binding.

**Decision:** add a distinction to the future public-development planner preflight: a short correct route known to an evaluator is not evidence that a planner can discover that route under the same information and budgets. Do not relabel a budget-infeasible acquisition problem as model incompetence. Conversely, do not let an evaluator's route establish admissible planner inputs. The previous Gate 3 contrast note bounds task-blind acquisition across different late tasks; this note concerns hidden alternatives *within one ordinary task*, after its text is visible.

Candidate mechanisms considered (ranked by mission value, uncertainty reduction, originality against prior art, and present feasibility):
1. An information-state, budgeted contingent-policy reference (high/high/low/high): distinguish source-facing observability, actual policy selection and output failures; select now.
2. Learn action-conditioned partitions/separators that identify the decisive region without opening all sources (high/high/uncertain/medium): a downstream world hypothesis; first show the exact interface cannot already address the region cheaply.
3. Multi-step disagreement-driven active search (high/medium/low/medium): strong prior art, requires a scoped hypothesis set and qualified planner; compare against the exact reference, not just entropy.
4. Further JSON compression or an enlarged niche binding panel (low/medium/low/low under current gates): defer. Existing wire failure and documentary design are already recorded; no inference authorization.

## A finite obstruction

Suppose one visible task has a hidden state h=(i,b), where i in {1,...,m} is the relevant evidence region, b in {0,1} is the answer. The declared interface offers m unit-cost observations T_j. T_j(h)=b when j=i; otherwise it returns an uninformative symbol ?. The symbol is an exact non-result in this finite model, not real-world evidence of absence. No free alternative addressing action is available; both outcomes b are possible at every undiscovered region. A supported conclusion requires determining b, not guessing.

Every state has a one-observation certificate: inspect region i. But a policy has to *choose* i without knowing it. After any sequence of ? observations, both b values remain possible in every untested region. Thus a sound policy must abstain until the first informative result or until it has tested every region. The all-? prefix determines an order of distinct tests independently of i and b. With a budget B <= m, it covers at most B regions. Under a uniform distribution on the 2m states, supported success is at most B/m, attained by any fixed distinct ordering. Randomization cannot beat this bound because each realized order obeys it. Worst-case guaranteed success requires m observations, whereas certificate cost is always one. This is an unbounded gap for this promise family, not a statement about all total Boolean functions or actual LSR performance.

This is a deliberate analytic obstruction rather than a synthetic benchmark or claim of a new theorem. The certificate-versus-query complexity distinction is classical: [Buhrman and de Wolf, TCS 2002](https://homepages.cwi.nl/~rdewolf/publ/other/tcs.pdf). [Javdani et al., AISTATS 2014](https://proceedings.mlr.press/v33/javdani14.html) treat overlapping decision regions under Bayesian active learning; [Chen et al., AAAI 2015](https://ojs.aaai.org/index.php/AAAI/article/view/9694) derive adaptive-submodular surrogates for decision-oriented value of information. Their assumptions and guarantees are not automatically true for open documentary worlds, uncertain extraction or resource-vector costs. Exact contingent-policy search is a small-instance reference, not our proposed scalable algorithm.

## Exact reference and attribution

For a *public development* finite audited information state H, let each h have a set D(h) of admissible terminal conclusions (with the relevant support requirements). Let actions A have declared observations and costs and let H_{a,o} be the worlds compatible with an action receipt. Define Good(H,r) to mean a conclusion exists in the intersection of D(h) over H and the observed receipt state r satisfies its common support obligations. A bare common conclusion is not sufficient if support was never acquired. An empty state is an inconsistent model, not proof of any answer; omit impossible observation branches. Treat open/uncovered states separately and never assume H is complete merely because a search ended.

The finite robust feasibility recursion is

    F(H,r,A,B) = true if Good(H,r)
                 else OR over affordable legal a of
                      AND over possible o of F(H_{a,o},r+a:o,A',B-c(a,o)).

For variable receipt costs the action must be affordable on every possible branch, including unsuccessful/oversized returns; A' and the receipt state carry history and remaining legal actions. Resource vectors must include input, output, calls and evidence accesses; when tokenized message length depends on history use the actual receipt/prompt history to compute costs, not an additive estimate. A final answer has its own reserved costs. For expected supported success, replace the AND with the conditional weighted sum and OR with max, under an explicit calibrated distribution. If no distribution is justified, report robust feasibility or bounded strata, not an invented probability. Abstention is distinct from complete support. The recursion follows by induction on the remaining finite action horizon, considering the first action and all possible observations. It can be exponential; charge it as an exact comparator and do not put evaluator hypotheses or this solver's selected route into a learned prompt.

Use this to distinguish three questions on independently authored public development tasks *after the registered prerequisites*:
- **Certificate feasibility:** an adjudicator can name a legal short supporting route given the full world. This establishes only that route's feasibility.
- **Policy feasibility:** a policy using only the actual source-facing observations, no hidden region labels, can select a valid route over the declared alternatives. Build a small independently audited observation/receipt tree; check it against the actual adapter and budgets. This is a diagnostic of interface observability and cost. If the finite set or action library is incomplete, label the resulting ceiling conditional or omit it.
- **Learned policy:** can the model choose actions and provide correct first findings in this same interface? A competent exact reference over actual accessible observations sets the benchmark; its private evaluator model is never runtime input. An oracle with privileged route/answer access is an upper-bound diagnostic only, not a fair runtime competitor.

If certificate fits but no admissible policy does, do not tune the model on the exposed task; improve the source-facing observation contract or obtain an independently reviewed matched budget revision. If a policy fits and model fails, separate obligation inference, address/action selection, evidence interpretation and finalization. If the exact model/planner has access to all needed information but the learned world representation cannot route to it without replay, the architecture target is a **query-blind, source-versioned addressing partition**: workers discover region discriminators from source history, publish their coverage and provenance, and later let the task policy select or refine them. A reliable region-ID observation of cost c could reduce the obstruction from m accesses to c+1; that observation must be genuinely available, not a hidden oracle, and its construction, maintenance, readout and errors must be charged. Conventional exact indexing and RAG with the same observations are strong controls. If they supply the discriminator more economically, they win.

Maintain a distinction between a negative result from a complete declared region and a missing/failed scan; only the former supports exclusion. Revision changes H, D and observation semantics. A cached decision tree is valid at its pinned scope only; a new plausible region or changed test interpretation can invalidate earlier exclusions even when the old positive certificate survives. Dependency tracking must include negative/coverage dependencies and versioned bindings, not just the source that supports the old answer. The existing source withdrawal/restoration and unrelated-region contrasts should exercise this distinction. There is no global closed-world guarantee.

## Executed verification (standalone JS, no external data)

Exact exhaustive dynamic programming over finite belief sets, remaining tests and budgets, for m=1..9 and B=0..m. Checks: 54 budget/size pairs, two assertions each, **108 passed**. For m=9, B=1 resolves only 2/18 states; B=4 resolves 8/18; B=8 resolves 16/18; B=9 resolves 18/18. Robust success only at B=m. These are constructed analytic cases, not estimates of model or corpus performance. The checker counts supported states, not guesses.

```js
function solve(m,B){
  const n=2*m, full=(1<<n)-1, mask=(1<<m)-1, memo=new Map();
  const pop=x=>{let c=0;while(x){x&=x-1;c++}return c};
  const groups=Array.from({length:m},(_,j)=>[
    1<<(2*j),1<<(2*j+1),full^((1<<(2*j))|(1<<(2*j+1)))]);
  const label=[0,0];
  for(let i=0;i<m;i++){label[0]|=1<<(2*i);label[1]|=1<<(2*i+1)}
  function dp(H,A,k){
    if(!H)return [0,true]; // impossible branch, neutral in AND
    if((H&label[0])===0||(H&label[1])===0)return [pop(H),true];
    if(!k||!A)return [0,false];
    const key=[H,A,k].join(":");if(memo.has(key))return memo.get(key);
    let best=0, robust=false;
    for(let j=0;j<m;j++)if(A>>j&1){
      const xs=groups[j].map(g=>dp(H&g,A^(1<<j),k-1));
      best=Math.max(best,xs.reduce((s,x)=>s+x[0],0));
      robust ||= xs.every(x=>x[1]);
    }
    const out=[best,robust];memo.set(key,out);return out;
  }
  return dp(full,mask,B);
}
let checks=0;
for(let m=1;m<=9;m++)for(let B=0;B<=m;B++){
  const [s,r]=solve(m,B);
  if(s!==2*B||r!==(B===m))throw Error([m,B,s,r].join(","));
  checks+=2;
}
if(checks!==108)throw Error("count");
```

## Next decision

Keep the RFC occurrence-binding case subordinate. First qualify the frozen reader and registered planner/wire path as authorized; no access to private grader or task inputs in this run. For the later exact-world broad-task development pilot, ask the independent task author to identify not just short certificates but also a small *information-state contrast* with distinct alternatives and an affordable way of selecting the decisive region using only accessible observations. Record actual counterfactual receipts, charge all unsuccessful reads, and compare against the strongest task-conditioned exact and text policies, not against artificially blind heuristics. Preserve same-world late-task contrast, causal removal/restoration and existing evaluation thresholds. This note adds a prospective diagnostic, not a change to any registered gate. Do not promote an address mechanism unless it resolves materially different late tasks and revision consequences at matched cost; the mathematical bound alone cannot demonstrate that the latent world learns such a discriminator.

## Proposed public-development bundle

This is the next *design artifact*, not a new gate, benchmark result, or authorization to access held inputs. Its question is deliberately upstream of latent-specific benefit: after query-blind maintenance publishes a world, does the actual task-facing interface expose enough information for any sound policy to find supported answers within the registered budget? Only after the ordinary-reader, planner/wire, and static world-operation prerequisites pass should learned-policy outcomes be used to diagnose model competence.

### Stop/go prerequisite: deterministic world-operation adapter

**Repository status.** The underlying `TaskEpisode._Tools` host already contains conditionally enabled `world_read`/`world_spans`, `reason`, role, and joint actions. The current `whole_world_planner_contract.py` and `compact_task_planner_wire_v2.py` model schemas still expose only bounded search/read. Therefore Gate 2b should qualify a named host operation through the registered planner schema; it must not describe the primitive implementation itself as absent. For the recurrent example, `world_read` requires a verified seed read, mention ordinal, and steps, while the bridge is constructed with trusted readout direction and thresholds. Those construction-time values can support a fixed-configuration interface check, but they do not show that a task-time model selected or inferred the correct route/readout. Keep that distinction explicit in any result.

Before constructing a policy tree, run the already specified Gate 2b static preflight against the actual adapter and registered tokenizer. The preflight must demonstrate that a typed task need can reach a latent world operation using task-derived inputs; callers cannot supply a hidden operation ID, address, direction, endpoint, or answer. Each operation receipt must bind the world/source pin, operation version and inputs, returned candidate region, explicit coverage state, source spans and provenance, uncertainty, dependency/invalidation links, and measured resource use. Test public fixtures for a direct operation, a composed relation, historical reads, source withdrawal and restoration, an unrelated region, and failed or truncated scans. An empty or failed result must not become exhaustive absence. Check that final findings can cite independent origins and represent unknowns. This pass is deterministic interface/reachability and accounting evidence only; it is not learned planning. If any required receipt field or transition is unavailable, revise the adapter before evaluating policies. A search/read-only pass can still diagnose access costs, but it does not satisfy this prerequisite.

### Bundle contents

1. **Fresh world and task families.** An independent author creates new public sources, source revisions, and late tasks, separate from prior canaries and the frozen reader packet. Cover a direct need, a nonlexical multi-hop composition, a scope or conflict resolution, a consequential unknown, and an unrelated side obligation. Include plausible decoy regions and alternative source states. Preserve the task's full dependency and coverage requirements in evaluator-only annotations. The task author should state what source changes make an earlier finding stale and what removal/restoration should change.
2. **Sealed query-blind publication.** Run maintenance using only the source/rule history and prior world. Record its exact input pin, output pin, retained relations/computations, coverage and open regions, provenance, rejected or deferred proposals, and resource costs. Seal this publication before exposing the late task, its seed, evaluator labels, or target answers to any worker or planner.
3. **Actual legal observations.** Freeze the action surface from the registered runtime adapter, not from evaluator routes. The current compact-wire-v2 path exposes bounded search/read only; recurrent, role, and joint world operations are outside it. `TaskWorld`/`run_episode` can therefore support a source-facing access preflight: preserve actual `SEARCHED` receipts, candidate spans, verified read text, source IDs, spans, versions, failures, truncations, and episode token ledger. Label such a result as *source-interface feasibility*, not Gate 3 or latent-world planning. The mission-level bundle must wait until Gate 2b integrates the intended task-conditioned latent operation/address action into the actual schema. Include that exact action alongside source reads, with receipts binding the pinned world, operation/version, task-derived input, returned region/scope, coverage, provenance, uncertainty, dependencies, and cost. Replay each action against the pinned world. Do not use `_query_for_sources(world)` or another fixture-wide helper to manufacture a task-time query: it scans all fixture sources and therefore has information unavailable to a legal planner. A `SEARCHED` result with no candidates is not exhaustive absence unless the receipt explicitly certifies complete coverage over a declared scope.
4. **Audited alternative states and policy tree.** Independently specify the finite public hypothesis set and the legal action/receipt transitions for each state. Keep this table and evaluator labels out of all runtime inputs. For each task, enumerate (a) whether a correct supported certificate exists in each state and its route cost, and (b) whether a contingent policy using only task text, the pinned `WorldView`, legal actions, and prior receipts can reach a supported conclusion on every required state. Include abstention where evidence remains underdetermined. Validate every edge against real adapter receipts; omit impossible observations and mark inconsistent or uncovered states explicitly. State what the set and action library may fail to include so an apparent infeasibility is not mistaken for a universal claim.
5. **Full cost accounting.** Replay each policy history through the actual prompt serializer and tokenizer. Charge calls, input/context tokens, generated tokens, source accesses, failed or oversized returns, and all maintenance, verification, and finalization work. Reserve enough budget for a cited final answer and justified unknowns. Use the registered envelope—seven calls, at most 512 generated tokens per call, 1,792 aggregate output tokens, and 8,192 aggregate input/context tokens—or revise it before evaluation identically for every arm. Do not cost a receipt as zero because a script or evaluator already knows what it contains.
6. **Reproducible report.** Publish source and task manifest hashes, source/world pins, action schemas, receipt fixtures, policy-tree and cost reports, and a redacted runtime trace. Keep evaluator annotations, full hypothesis labels, and solver-selected routes in a separate audit record that cannot enter the worker or model prompt. Record omissions and unsupported branches rather than silently completing the world.

The exact finite policy solver is a comparator for this small bundle, not a learned component or scalable proposal. The existing `whole_world_planner_preflight.py` exercises a scripted callback over fixture paths; its 0/22 result is from older five-need stress paths and its later compact-wire-v2 result is one scripted six-source route. Neither is model-generated planning, nor does either enumerate alternative worlds and solve the receipt-contingent policy problem. Until the actual latent operation is admitted and exercised through the registered adapter, a tree over compact-wire-v2 measures only source-facing search/read feasibility and cannot test whether the persistent world supports addressing. A finite-policy result must therefore name the precise adapter, action set, receipt semantics, hypotheses, and costs it covers.

### Comparison and interpretation

Report three separate outcomes per task: **certificate feasibility**, **policy feasibility** under actual observations and cost, and **learned-policy performance**. The exact solver's private hypotheses and routes are diagnostic only. If no sound policy fits, classify the result as an interface, action-library, or resource limitation and improve that contract before calling it model failure. If a policy fits but the learned planner fails, localize the failure among need inference, latent action/address selection, receipt interpretation, evidence support, and finalization. Then compare the learned planner with worker-off iterative RAG and an equal-information exact join under matched rights and costs. If the only admitted actions are source search/read, report the result as an access-path control; it cannot support a latent-world benefit claim.

This bundle still cannot show that the persistent latent representation helps. A latent-specific claim requires a query-blind publication to improve late-task findings over those controls, a same-pin removal/restoration intervention that changes the answer as predicted, and correct behavior on revised and unrelated regions. A supplied route, false absence from an empty search, task leakage, no causal effect, or an exact/text tie at equal cost is evidence against that claim. Even a clean pass is only a small public-development result; arbitrary corpus completeness, general open-world absence, continual maintenance at scale, and edge-device economics remain unestablished.
