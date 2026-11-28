# Offline recurrence: a learned comparator for persistent-world maintenance

28 November 2026. Classification: mission-directed literature and experimental-design review, **not an LSR experiment or implementation result**. Reviewed at `3f1ab425`. The [registered sequence](LATENT_WORLD_SYSTEM_DESIGN.md#7-research-sequence-and-decision-gates), frozen reader gate and separate held operation panel remain unchanged. No new model run is proposed before qualification and authorization.

## A close external result and its important boundary

Lee et al., [Do Language Models Need Sleep? Offline Recurrence for Improved Online Inference, v3, 5 June 2026](https://arxiv.org/html/2605.26099v3), propose learned recurrent updates to SSM fast weights before evicting attention context, then use single-pass prediction. This is a stronger conceptual competitor than a cache or ordinary recurrent read: extra computation is spent organizing memory before prediction.

The paper contains two materially different evidence regimes:

- Section 6.2 (Depo): the shuffled directed cycle is split across four context windows. Both start node and hop count vary, and queries follow the evicted graph. Four consolidation passes improve held-out loss on deeper traversals relative to one pass. The graph law and query family are specified during training.
- Section 6.3 (GSM-Infinite): the **question precedes the context**. The fine-tuned Jet-Nemotron 2B and Ouro 1.4B can therefore specialize consolidation to that question. For eight-operation problems the reported Jet accuracy is 0.351 versus 0.388 (one versus six passes); Ouro is 0.210 versus 0.272 (one versus four). This is not query-blind natural-language maintenance. These experiments require roughly 1–2 H100 GPU-days per run (Section 6). Neither backbone meets LSR's current 0.6B experiment preference.

The paper supports feasibility of trained offline recurrence under its task distributions; it does not establish versioned semantic revision, evidence custody, arbitrary later queries, edge economics, or useful learned LSR operations. Do not cite the GSM results as evidence that a worker can anticipate unknown evidence needs.

Two additional reference controls separate the benefits:

- Lin et al., [Sleep-time Compute](https://arxiv.org/abs/2504.13171), April 2025: offline textual reasoning before a query. The authors report roughly fivefold less query-time compute at similar accuracy on their stateful math variants and a 2.5-fold amortized cost reduction on their multi-query benchmark. Query predictability correlates with benefit. A query-blind text worker that writes reusable notes into a versioned store is therefore a serious control for the value of offline planning itself.
- Eyuboglu et al., [Cartridges](https://arxiv.org/abs/2506.06266), already cited in [Architecture](ARCHITECTURE.md): self-study trains corpus-specific compact caches. Baek et al., [RestoreKV](https://arxiv.org/abs/2608.01247), August 2026, instead learn a shared restoration mechanism to construct compact, context-specific supplementary KV entries. The latter reports improvements over matched eviction budgets, not persistent operation discovery. These are controls for reusable representations and retained information rather than the full world mission.

These external methods are reference comparisons; no checkpoint, training recipe or result has been locally reproduced or qualified.

## Discriminating the eventual learned maintenance claim

The existing [same-pin intervention](WHOLE_WORLD_EVALUATION.md) can establish that a retained contribution is causally used. It does not by itself establish that spending the compute *before* an unknown query was better than spending it after the query or storing its output in text. Distinguish three claims: learned consolidation improves retention, query-blind consolidation amortizes useful computation, and revision-aware latent operations outperform conventional incremental computation.

After the gates qualify, for a separately registered development study (not additional arms retrofitted to the frozen panel):

1. Publish an initial world and revisions while hiding tasks. Give the same source bytes, allowed access and base reader to a single-pass latent retention arm, a multi-pass latent maintenance arm and a query-blind textual sleep worker. The textual worker may maintain links, derived notes, contradictions and unresolved questions, not merely summaries. Preserve versioned dependencies and compare at matched budgets.
2. Give a query-time extra-compute arm the same initial representation and access rights; it spends its extra budget after the late task arrives. Compare equal total resource budgets over the declared workload as well as matched answer latency. A question-known consolidation arm, if used, is explicitly an upper-bound diagnostic, not a maintenance result.
3. Sample independent tasks after publication from both familiar and novel operation families, with a changed relation or rule, a necessary withdrawal, a restoration, an unaffected finding, and a missing premise. Do not let the task sampler or gold obligations drive maintenance. Include a matched exact warm incremental control and the same reader with memory omitted as already required by the design.
4. Remove and restore the proposed computation at the same source pin. Keep base representation, reasoning configuration and authorized fallback rights fixed. Measure no-reopen accuracy separately from recovered answers. The extra matched-compute controls isolate maintenance value; the intervention isolates the contribution actually used.
5. Charge every offline pass, discarded proposals, text tokens, state bytes, verification, invalidation, fallback and recovery. Report resource dimensions separately on actual hardware; a low wake-time latency alone is not total efficiency.

For one publication interval with M paid maintenance cost above a baseline, and constant positive matched-quality per-query saving d, the incremental total saving after n queries is n*d-M. Strict break-even requires n>M/d; if d is nonpositive there is no break-even under these assumptions. Revisions may terminate the interval before that threshold, so include publications with zero queries and report the observed distribution of reuse, not only high-reuse worlds. This is ordinary amortization accounting, not a new theorem. With different query costs use the actual sum of savings, and count all maintenance paid between revisions.

**Decision:** preserve the reader-first path. For later mechanism selection, a latent advantage over worker-off alone is insufficient; compare against equally resourced query-blind textual reasoning and task-time reasoning. If a latent worker only wins when the question is provided in advance, classify the result as query-conditioned inference, not autonomous world maintenance. If it wins only on predictable operation families, restrict the claim to that family. If the exact warm control matches quality at lower cost, stop the latent-specific economic claim. This tests whether the same retained world can discover useful computation under changing evidence before it knows what will be asked, rather than only whether context can be compacted.


## Follow-up: distinguish invention from eager recomputation (28 November 2026)

Classification: mathematical foundation for maintenance economics and a comparator
correction, based on review pin `d99eb7de`. No new receiver, gate, model run,
or changes to evaluation authority.

The preceding extra-query-compute arm should be stronger than merely allowing
the reader to think longer. Give it the **same operation constructor and
witness interface** as the maintenance arm, with a demand-driven scheduler
that retains validated results across tasks and revisions. In particular,
do not compare proactive maintenance only with a cold computation repeated
from scratch. [Adapton (PLDI 2014)](https://www.cs.umd.edu/~mwh/papers/hammer13adapton.html)
is established prior art for incremental computation that repairs cached
computations only as observers demand them. Its result is not specific to
latent worlds; the following elementary cost argument makes the distinction
explicit in our evaluation.

### Scoped dominance argument

Suppose a fixed finite acyclic dependency graph of deterministic pure
operations takes immutable source versions as inputs. An operation key
contains its identity (including implementation version) and the keys of all
its input dependencies. All operation results are recoverable from those
inputs; there are no online side effects, deadlines, evictions, hidden
mutable state, or time-dependent witnesses. Source history is equally
available to both arms. Each new key costs the same nonnegative work
regardless of when it is computed. Both arms memoize each materialized key
indefinitely; charge the same source ingest and history obligations separately.

At each source pin, the eager arm materializes every operation key before
tasks arrive. The lazy arm materializes just the transitive dependency closure
of each demanded operation, memoizing those keys for future demands. Let E
and L be the sets of distinct keys materialized over the same trace.
Every key in L occurs at a source pin whose entire graph was materialized by
the eager arm, so L is a subset of E. By topological induction, each shared
key gives identical results and dependency versions. Consequently

    eager_work - lazy_work = sum of c(k) for k in E but not in L >= 0.

The argument covers repeated queries, edits to independent branches and
restorations with new source-version identities. It also covers later
demands at historical pins provided those pins were previously published
by the eager arm and the corresponding source history remains available.
It does not imply that a lazy implementation has lower wall latency, total
memory, graph traversal overhead, or energy on real hardware. Costs of
discovering dependencies, invalidation, witness access, history, and cache
lookup are not covered by this simple work model. An implementation must
measure them. It also does not cover an eager algorithm that invents new
operations, discovers cheaper factorizations, or captures non-replayable
observations. The underlying result is standard memoization logic, not
mathematical novelty.

A concrete exact check enumerated all 4^3 source traces for two binary
sources across three pins and all 8^3 demand traces for three possible
outputs. Five pure operations share dependencies; changed source versions
receive fresh IDs even on restoration. Both policies use the same operation
functions and weighted costs. This is a small mathematical illustration,
not a benchmark or an independent semantic experiment.

| Check | Result |
| --- | ---: |
| Trace pairs | 32768 |
| Identical demanded value and dependency-key checks | 147456 |
| Lazy materialized keys found identically in eager cache | 252032 |
| Traces with lower lazy operation work | 24064 |
| Maximum absolute work avoided (arbitrary declared units) | 84 |

For example, source sequence (00,11,00) with only the final composed output
demanded costs 84 eager versus 28 lazy
units. No operation-work counterexample occurred in this finite family.
The ratio is not a measured speedup; the trace enumeration is not a
distribution of real questions. The example uses complete version keys,
not hashes or a claim about provenance of arbitrary learned representations.

Reproduction (same exact V8 check as executed):

```js
function check() {
 const deps=[[0],[1],[2,3],[2],[4,5]], outputs=[3,5,6], costs=[2,3,5,7,11];
 function run(states, masks, eager){
   let cache=new Map(), cost=0, versions=[0,0], prev=null, answers=[];
   for(let t=0;t<states.length;t++){
     const vals=[states[t]&1,(states[t]>>1)&1];
     for(let j=0;j<2;j++)if(prev&&prev[j]!==vals[j])versions[j]++;
     prev=vals;
     const sources=vals.map((v,j)=>({key:`s${j}v${versions[j]}`,val:v}));
     const memo=new Map();
     function force(i){
       if(i<2)return sources[i];
       if(memo.has(i))return memo.get(i);
       const args=deps[i-2].map(force),key=JSON.stringify([i,...args.map(x=>x.key)]);
       if(!cache.has(key)){
         const val=args.reduce((s,a,k)=>s+(k+1)*a.val,i);
         cache.set(key,val);cost+=costs[i-2];
       }
       const o={key,val:cache.get(key)};memo.set(i,o);return o;
     }
     if(eager)for(let i=2;i<7;i++)force(i);
     for(let j=0;j<3;j++)if(masks[t]&(1<<j))answers.push(force(outputs[j]));
   }
   return {cache,cost,answers};
 }
 let traces=0, answerChecks=0, keyChecks=0, strict=0,maxSaving=0;
 for(let a=0;a<64;a++)for(let b=0;b<512;b++){
   const states=[a&3,(a>>2)&3,(a>>4)&3],masks=[b&7,(b>>3)&7,(b>>6)&7];
   const E=run(states,masks,true),L=run(states,masks,false);
   if(E.cost<L.cost||E.answers.length!==L.answers.length)throw Error("cost/shape");
   for(let i=0;i<L.answers.length;i++){if(JSON.stringify(E.answers[i])!==JSON.stringify(L.answers[i]))throw Error("answer/pin");answerChecks++;}
   for(const [k,v] of L.cache){if(E.cache.get(k)!==v)throw Error("cache subset");keyChecks++;}
   if(E.cost>L.cost)strict++;
   maxSaving=Math.max(maxSaving,E.cost-L.cost);traces++;
 }
 return {traces,answerChecks,keyChecks,strict,maxSaving,example:{eager:run([0,3,0],[0,0,4],true).cost,lazy:run([0,3,0],[0,0,4],false).cost}};
}
console.log(check());
```

### Implication for a learned persistent world

Preserve immediate invalidation and publication of uncertainty: a stale
claim must not be exposed as current just because its expensive repair is
deferred. Separate this correctness obligation from eager *regeneration*.
Background workers should prioritize three testable sources of advantage:
new reusable operations not readily obtained within task deadlines,
shared computational structure that reduces later construction work, and
independent acquisition opportunities that expire before a task arrives.
Report latency or proactive alerts as distinct utility if the advantage is
timeliness rather than lower total computation. A non-task safety or
monitoring requirement is itself a demand, not a free benefit for the
proactive arm.

For the later separately authorized learned library comparison, retain
the existing frozen sequence and propose two additional *comparators for
that future study*, not new required gates:

- A delayed **source-only replay shadow** of the same acquisition worker,
  with the same historical observations, seeds, and allowed witness
  responses, where replay is feasible. Keep task contents hidden from
  this shadow even when its execution is deferred. Charge storing and
  replaying the event log, including failed proposals. If exact replay
  is not feasible because actions change what becomes observable, report
  that separately instead of pretending access was equal.
- A demand-triggered inventor using the same learner, initial source
  encoding, persistent revision history, witness interface and warm
  library, now allowed to see the task. Compare both equal aggregate
  budgets and matched task deadlines, including intervals with no demand.
  Do not charge it full corpus replay when it can use the retained
  representation or verified unchanged dependencies just like the
  proactive worker.

The source-only shadow isolates timing on replayable computations;
the task-aware inventor tests whether discovering operations before the
question is actually preferable to targeted discovery after it.
Neither is a claim that a fixed dependency graph captures endogenous
semantic discovery. Grade independently selected late obligations,
including correct revision, missing evidence, unrelated regression, and
same-pin remove/restore, with both pre-fallback and final results.
Retain the query-blind textual worker, memory-off, and warm exact controls.
If an eager worker matches the task-triggered arm only on quality and
latency while costing more in total, no economic advantage has been
shown. If it produces a useful earlier alert or meets a deadline the
other arm misses, report that advantage under a declared workload and
cost frontier. The goal remains the discovery and maintenance of useful
computation in a shared world, not an eager cache of predetermined
operations.

No held material, pretrained execution, registered protocol or launch
authority was touched.
