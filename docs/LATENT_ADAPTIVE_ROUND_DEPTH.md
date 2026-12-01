# A latent operation must compress deliberation, not just computation

Development design and mathematical foundation, 1 December 2026 UTC. Base `2083af0f4831e3ddd47a31aebb0f12787ead57d3`. No registered wire, evaluator, task packet, model, or gate was changed or executed.

## Feedback and decision

At opening and final recheck: no new branch commit since 2083af0; 299 issue #6 comments. Replies 7296746999 and 7297175992 accept the obligation-relative recovery criterion (with sound coverage and joint constraints), the public rule-only case as target-seam design, and the exact-prefix incumbent. The latter reports an exploratory 0.6B source-only diagnostic: 3/24 complete answers and 27/87 grounded required claims, manual/nonindependent grading; the highlighted arm covered 88.3% of source characters. Neither the reader gate nor a latent planner result. It requests a staged opaque-handle selection/apply/witness bridge on the existing episode. No open PRs, only issue #6 open; inspected PRs 2–5 merged conversation, threads and reviews and the last four contribution commit-comment lists, no new feedback there. Updated-issue-comment query and final snapshot checked; repository-wide commit comment endpoint unsupported, so cannot exclude an older commit comment elsewhere. Read the live design, goal, results/failures excerpts and actual task host/wire. No local checkout or held input.

Candidate directions ranked by mission upside / uncertainty reduction / novelty vs prior art / feasibility: (1) learned composition macros that reduce *external adaptive depth*, high/high/uncertain/high for the bound, not yet feasible for learned evaluation; (2) learn joint semantic interventions, high/high/uncertain/low before the action seam; (3) more deterministic rule/prefix probes, medium/low/low/high; (4) reader tuning or more storage receipts, low/low/low or gated. Select (1), prompted by the accepted seam and the weak exploratory reader. The open scientific question is whether maintenance can discover operations that remove multiple rounds of task-time deliberation, not just reduce bytes read.

## A missing resource: adaptive round depth

The proposed address -> select/apply -> exact verify route is not yet the registered search/read wire. The [current protocol](WHOLE_WORLD_EVALUATION.md) allows one initial plan, at most FIVE evidence-action rounds, one final assessment; 512 generated tokens per call, 1,792 aggregate, 8,192 aggregate input. V2 supports up to three search/read operations per action and six of each per episode; it does not support the proposed staged operations. The v1 schema currently insists on a first search, and the task host's world_read action requires an existing same-need verified read, then emits candidate spans. These are not the proposed model-selected opaque operation interface. Do not mistake the following relaxed scheduling calculation for actual reachability under either schema.

Let A_i be obtaining an address receipt (with fresh opaque handles), P_i the planner selecting a returned handle and the host applying it, V_i exact witness verification. An external round is a model action whose inputs are frozen at the start of that round; parallel batches may contain only already-addressable actions. If the choice of a later operation depends on an earlier result, the causal edge from earlier result to later address cannot be removed by batching. Each dependency chain of D nodes needs at least D rounds: by induction the j-th node cannot be requested before round j. Independent work can be batched, but a bound on the total number of tool operations alone is insufficient.

Assume one verification group per operation, no retries or fallback; select and apply share one action (the host performs the exact selected operation). For k genuinely adaptive serial operations:

- If verification of each result is necessary before choosing the next, explicit A,P,V requires at least 3k rounds.
- If the selected operation itself returns automatically verified mandatory witnesses with P, the corresponding A,(P+V) schedule needs at least 2k rounds. This does not eliminate witness reads or verifier costs.
- If later choices may rely on tentative unverified results, and *all* required witnesses fit a single final explicit verification group, A,P per operation followed by one V needs at least 2k+1 rounds. Tentative outcomes cannot justify final claims when verification fails; if verification is needed to choose the next step, this optimization is invalid.

With five rounds, two serial verified stages already cannot fit the explicit route; three serial stages cannot fit even the fused route. Independent operations can be easier. The estimates are optimistic; address failure, unknown coverage, multiple pages or witnesses, explicit final batching, read/byte budgets, token ceilings and ordinary text recovery may raise cost or make the route infeasible. A precomputed handle for an operation whose identity is already known is a different dependency graph, not a counterexample. A host policy that adaptively chooses future operations without returning control to the model moves decision-making inside the host; that may be the desired latent engine, but is not evidence of model-facing planner competence.

### Executed exact scheduling check

Pure Python enumeration of a relaxed stage dependency graph, width three per round. No model, external data, or repository tests. Each round chooses any nonempty subset of at most three ready nodes; no node may consume a result produced in the same round. Verification group is one abstract node and all graphs have one per-operation witness or a final group assumed to fit. These are ideal lower-bound schedules, not measurements.

| Operations | Explicit, independent / serial | Fused mandatory verification, independent / serial | Deferred verification, independent / serial |
| ---: | ---: | ---: | ---: |
| 1 | 3 / 3 | 2 / 2 | 3 / 3 |
| 2 | 3 / 6 | 2 / 4 | 3 / 5 |
| 3 | 3 / 9 | 2 / 6 | 3 / 7 |

Reproduction (also tested k=4: 4/12, 3/8, 4/9 respectively; final group for k=4 is an abstract relaxation, not a legal three-read batch):

```python
from functools import lru_cache
from itertools import combinations

def min_rounds(preds, width):
    n = len(preds)
    full = (1 << n) - 1
    @lru_cache(None)
    def go(done):
        if done == full:
            return 0
        ready = [i for i, p in enumerate(preds)
                 if not done >> i & 1 and p & done == p]
        return 1 + min(
            go(done | sum(1 << i for i in c))
            for k in range(1, min(width, len(ready)) + 1)
            for c in combinations(ready, k))
    return go(0)

def graph(k, mode, serial):
    preds = []
    prev = None
    for i in range(k):
        for j in range(2 if mode in ('auto', 'defer') else 3):
            p = 0 if j == 0 else 1 << (len(preds) - 1)
            if j == 0 and serial and prev is not None:
                p |= 1 << prev
            preds.append(p)
        prev = len(preds) - 1
    if mode == 'defer':
        preds.append(sum(1 << (i*2+1) for i in range(k)))
    return tuple(preds)

for k in range(1, 5):
    for mode in ('explicit', 'auto', 'defer'):
        vals = [min_rounds(graph(k, mode, s), 3) for s in (False, True)]
        print(k, mode, vals)
        assert vals[1] == {'explicit': 3*k, 'auto': 2*k,
                           'defer': 2*k+1}[mode]
assert min_rounds(graph(3, 'auto', True), 3) == 6
assert min_rounds(graph(2, 'defer', True), 3) == 5
assert min_rounds(graph(2, 'explicit', True), 3) == 6
```

15 assertions passed in the independent Python execution. No novelty claim for DAG scheduling; its relevance is the distinction between external reasoning depth and internal computation in this architecture.

## Architecture decision: proof-carrying macro operations

Separate the model's choice of a computation from mechanical application and source verification. Keep the planner-visible address receipt and its opaque handle; after selection the host may apply it and verify the operation-declared mandatory witness group in one response, with explicit partial/unknown/refusal status. Bind handles to the episode, need, immutable root and exact intervention view (source pin alone is not enough for same-source operation removal). Make the verifier return ordinary verified-read IDs via the same host verifier and byte accounting; do not call a candidate span or a symbolic trace a verified citation. The host cannot secretly select among semantic alternatives, manufacture a support circuit, or hide costs. If the planner chooses which witnesses are decisive, keep that as a distinct decision, not automatic verification.

The more consequential possibility is a query-blind worker that discovers a reusable *conditional composition*, not a fixed operation list. It publishes a bounded macro with a typed input/output interface, internal branches governed by the world state, explicit joint/alternative support and invalidation footprint, and pre-task provenance. Its internal depth can be greater than the remaining external rounds. It may fail, refuse or fall back; it is not a free oracle. The planner chooses a macro using evidence, not an evaluator-provided action sequence. Macro admission is a research hypothesis; graph scheduling does not prove that learned semantic macro discovery works. Ordinary program compilation, memoized incremental evaluation, query planning and hierarchical options (Sutton, Precup and Singh, 1999, https://doi.org/10.1016/S0004-3702(99)00052-1) are strong prior art; this is not a novelty claim over them. Compare with an exact compiler with the same scope, precomposition, batching and cache rights. A fixed interpreter may win.

Attack log: (i) separate select then apply would add an unnecessary round if no intervening decision exists; reject as default, but keep distinct receipts; (ii) bundling address and select without the intervening receipt either uses a prior handle or transfers semantic selection to the host, so reject as planner evidence; (iii) automatic verification is not free and must refuse on incomplete mandatory support, not silently close a finding; (iv) fixed precomposed paths do not prove autonomous discovery; (v) allowing host-side conditional execution could trivially hide a conventional reasoner, so log all internal steps and compare exact conditional-program and fixed-operator controls. Enumerating all future branches instead of adaptively selecting can increase internal work; include the actual executed path and any speculative work in the budget.

## Next discriminating development check, not run

Keep the agreed one-operation route as the first wiring check. Before considering the seam qualified for broader research, preflight a separate public two-step receipt-contingent case where the second address is unknown until the first result (not two independent needs); verify the fused route with complete mandatory support and matched exact composition. Add missing-witness, stale-view handle, and wrong-branch controls; ensure the host cannot close a conclusion from an unverified tentative result. Then test a three-step case: a model-selected staged route must either refuse under five rounds, find a genuine shorter sufficient proof, or use a prepublished composite operation. A deliberately hidden extra model call or an unmetered host solution fails. Record external model rounds, full internal operations, verified reads/bytes, emitted evidence tokens, coverage, maintenance and fallback work. These are proposed public instrument checks, not new registered gates or a reason to relax limits silently. Any actual change to evaluation must follow the owner/custodian process and apply equally to controls. Do not execute Gate 1 or 4, access private gold, or touch closed experimental lines.

Research decision: seek query-blind macro discovery that makes late tasks *shallower* in external deliberation while maintaining verifiable semantic consequences through revisions. A strong text or exact program system can also compress depth; the latent method must show incremental discovery or lifecycle gains against them. This is a closer target to whole-corpus reasoning than another isolated classification or storage optimization. The most immediate prerequisite remains the actual staged bridge and reader/planner qualifications.
