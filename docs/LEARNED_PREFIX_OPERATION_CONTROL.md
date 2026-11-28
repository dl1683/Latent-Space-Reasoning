# Learned soft-prefix operations: a strong minimal architecture control

28 November 2026. Reviewed at `e3e0f709`. Classification: mission-directed
architecture/literature review with a checked numerical reanalysis, not an LSR
model experiment or a change to any registered gate. The ordinary-reader
qualification remains first; this is a separately scoped later mechanism
selection decision.

## Decision

Before engineering a custom operator generator, test whether a small learned
continuous prefix already provides the required **reusable computation**.
This is a more stringent control than a retrieved embedding or untrained
continuation row: its parameters can be optimized specifically for subsequent
reasoning while the serving model is frozen. Treat a prefix as a candidate
operator payload, not as the world itself or a sufficient representation of
corpus knowledge. It must be versioned, challenged, grounded, and withdrawn
under the same WorldPin as the proposed native transition library.

A relevant primary source is Dorovatas, Kalaj and Aljundi,
[Continual Self-Improvement with Lightweight Experiential Latent Memories
(ELM), v1, 16 June 2026](https://arxiv.org/html/2606.17803v1).
Its Algorithm 1 and Sections 3–4 learn separate 20-vector soft prompts from
earlier solved math questions, then select a stored prefix for a later question.
The base weights stay fixed. Their online method generates both a base and
memory-assisted answer and uses a verifier on disagreements. The source
questions are available to the memory builder; future ones are not. This is
past-task experience transfer, not a demonstration of task-free construction
from a changing corpus. Its discussion explicitly leaves compositionality,
updates and eviction unresolved.

## Reanalysis: compare with the verifier, not just greedy decoding

Using the better of the two ELM retrieval variants per dataset from Table 3
(optimistic post-hoc choice) versus the two-answer verifier comparator in
Appendix Table 8, the reported differences in percentage points are:

| Model / panel | Best online ELM | Two-answer verifier | Difference |
| --- | ---: | ---: | ---: |
| Llama AMC23 | 26.0 | 25.0 | +1.0 |
| Llama AIME24 | 7.8 | 4.2 | +3.6 |
| Qwen AMC23 | 62.5 | 57.0 | +5.5 |
| Qwen AIME24 | 13.0 | 16.0 | -3.0 |

There is no Table 8 MATH500 result. These are reported aggregate comparisons,
not paired statistical tests or a reproduction. In particular, Qwen AMC23's
greedy reference differs between Tables 3 and 8 (50 versus 55), so do not
treat the above as a perfectly matched causal estimate. Selecting the better
retrieval variant after seeing the scores is deliberately favorable to ELM;
a real comparison must freeze the router before evaluation. The point is
that answer-selection compute can explain some of the apparent benefit and
the memory is not uniformly ahead even in this favorable comparison.

Table 1's offline MATH500 oracle/base/memory figures also expose the gross
gain/loss hidden by aggregate accuracy. If B and M denote correctness under
base and memory arms on the same tasks and the oracle is correct exactly
when either is correct, then

    positive flip mass = P(B or M) - P(B)
    negative flip mass = P(B or M) - P(M)
    net gain = positive flip mass - negative flip mass

At reported precision, Llama has 10.4 points of each flip (45/45/55.4);
Qwen has 10.6 positive and 4.2 negative points (67/73.4/77.6). These are
arithmetic implications of the reported aggregates, conditional on the
oracle and paired-denominator assumptions, not raw per-task counts or
independent evidence. The offline memories are selected on the evaluation
set; the figures do not establish held-world generalization. See also the
paper's Table 2 on negative flips. This complements our
[routed-use risk note](ROUTED_OPERATION_RISK.md): protecting the backbone
does not protect the accuracy of a call with memory attached.

Checked the four displayed differences and the two paired partitions in V8
using integer tenths of a percentage point and a denominator of 500
equivalents (not inferred per-seed observations). Reproduction:

```js
for (const [m,b] of [[260,250],[78,42],[625,570],[130,160]])
  console.log((m-b)/10);
for (const [b,m,u] of [[225,225,277],[335,367,388]]) {
  const both=b+m-u, gain=u-b, loss=u-m, neither=500-u;
  if ([both,gain,loss,neither].some(x=>x<0) ||
      both+gain+loss+neither!==500 ||
      both+loss!==b || both+gain!==m) throw Error("bad partition");
  console.log({both,gain,loss,neither});
}
```

## Edge constraint: tiny parameters are not tiny computation

ELM Section 4 uses ten optimization steps and eight rollouts per step on
7B/8B backbones, with a separate 7B reward verifier described in Section 4.2.
That is 80 rollout slots per trained experience, not one forward or one
ordinary query. Appendix D even reports a slower soft-prompt training step
than LoRA on its Llama implementation (despite fewer trainable parameters).
Neither their host nor model sizes are LSR's authorized 0.6B profile.

For a capacity illustration only, 80,000 prefix parameters at two bytes
each consume 160,000 bytes before keys, receipts or allocator overhead:
10,000 such modules consume 1.6 GB decimal. Do not extrapolate this to the
0.6B hidden width, real module count or measured RSS. Charge training
activations, optimizer state, rollout generation, verification, routing,
storage, retention of old versions and source reopens. If every call needs
a second full answer and a verifier, memory must beat the same two-answer
control at equal lifecycle cost, not merely have higher single-call
accuracy than greedy. Favor a one-call mechanism only after it demonstrates
matched correctness and calibration. Report losses to previously correct
answers, not just net gains.

## A discriminating later experiment (not authorized or run)

Use the existing planned independent late-task causal study as the
prerequisite. In a separate public development protocol, compare three
payloads attached to one frozen compatible serving reasoner:

- The present native learned transition candidate, with a fixed interface
  for selecting and applying a source-grounded operation.
- A locally trainable continuous prefix, attached at the input of that
  same reasoner. Derive its acquisition probes from the opening corpus
  and revisions, before task release. Use the existing inventor/adversary/
  witness separation, not the late question as its training input.
- Matched stored untrained continuation/activation and textual rule or
  solution memory controls, with the same source and witness access.
  Retain the warm exact competitor and extra query-time compute arm.

For all learned variants, distinguish a single frozen trained payload
reused on new operands from a new optimization at question time. Freeze
the serving model, permissible probe generator and capacity before the
development evaluation; vary the local payload only during query-blind
maintenance. Use compatible untrained-prefix and sham-swap controls to
separate learning from added context and norm effects. Do not require
that heterogeneous mechanisms have identical parameter counts at the
expense of equal actual cost.

**Train for revision, not merely agreement.** The proposed development
teacher should provide pairs of admissible worlds that differ in a verified
source-linked rule or relation, and pairs with changed nuisance details but
the same rule. Optimize applicability and witnessed consequences across
multiple operands; force the distinction between wrong-scope and useful
transfer. A generic learned reasoning strategy may survive a source edit
while a source-conditioned proposition may not. Separate these claims in
the module manifest and record dependencies, coordinate compatibility,
and invalidation conditions. Do not let repeated samples from one model
vote a source fact into the world; unresolved or conflicting evidence
stays unresolved. This is the existing
[counterexample-driven library proposal](COUNTEREXAMPLE_DRIVEN_LATENT_LIBRARY.md)
with a minimal concrete payload comparator, not a claim that prefix tuning
solves semantic grounding.

At a fixed source pin, hold the task, observations, reader and allowable
fallback fixed; remove and restore only the learned payload. A stronger
separately authorized diagnostic swaps compatible donor payloads across
contrasting development worlds (see
[content causality](CONTINUATION_CONTENT_CAUSALITY.md)), retaining the
same routing where feasible. A generic skill donor should transfer to
fresh facts; a source-specific payload must not silently carry stale donor
facts into the receiver. Test independently selected late tasks, including
composition, source withdrawal/restoration and an unaffected task. Score
pre-fallback and final answer support, incorrect transfers, missed needs,
and the full cost. Mixed-pin payloads are diagnostic only; never publish
them as current evidence.

**Stop/scale rule:** if a simple prefix matches the native mechanism on
causal task gains, correct revision and full lifecycle cost, the specialized
receiver has not earned its added complexity. If neither improves over
untrained and matched textual/compute controls, reject this acquisition
recipe rather than scaling module counts. If a prefix transfers a generic
skill but fails source-grounded revision, retain it only as a generic
skill control, not as a persistent-world result. If source-specific
payloads require global re-training on edits or repeated corpus replay,
they fail the economic hypothesis. These are proposed research decisions
after qualification, not additional mandatory gates on the frozen panel.

No private input/grader access, no checkpoint download, no experiment
authorization, no model execution and no change to the registered comparison.
