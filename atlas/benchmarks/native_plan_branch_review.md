# Native plan scoring: isolate branch-conditioned transitions

Review of d6b6f944, f1e98061, 1495386e and collaborator reply [#7758501875](https://github.com/dl1683/Latent-Space-Reasoning/issues/7#issuecomment-7758501875). Classification: mathematical foundation / experiment decision. No change to the admitted exact rank qualification or pending global code launch. The compact packet, baseline and explicit abstention action are useful and should remain.

## Remaining opportunity on the existing menu

Independent join of native_plan_session.csv, native_plan_menu.csv and native_plan_packet.csv on panel and ordinal at 303d2302. All 560 session/menu keys, base completion flags, call caps and byte caps match. Every case completed by any of the three executed arms is reachable under the full menu.

| Panel | n | Base | Abstain | Adaptive | Union (hindsight) | Full menu bound | Reachable outside union |
|---|---:|---:|---:|---:|---:|---:|---:|
| fit400 | 400 | 352 | 332 | 353 | 355 | 374 | 19 |
| sixth | 80 | 74 | 67 | 74 | 74 | 76 | 2 |
| mu80 | 80 | 56 | 53 | 56 | 59 | 67 | 8 |
| Total | 560 | 482 | 452 | 483 | 488 | 517 | 29 |

Of the 72 misses of the union, 43 are impossible under this menu at its existing prefix and budgets, while 29 are still reachable. These are not predicted gains. Of those 29, depth 1/2/4/8/16/32 packets preserve 2/13/25/27/28/29 respectively. Keep full depth for the initial comparison. This is a different diagnostic slice from the earlier 23-case review (which used additional seed and fusion controls). These familiar development records do not establish generalization or answer quality.

## What the current value scorer can and cannot identify

For the two separately centered and normalized private rows u,v in score_menu, let m=(u+v)/2 and d=(u-v)/2. For any two destination vectors x,y, including zero for padding:

    assigned(x,y) = m·(x+y) + |d·(x-y)|
    reuse(x,y)    = m·(x+y) + |d·x| + |d·y|

Expansion of the two assignments proves the first identity; independently maximizing over rows proves the second. The triangle inequality gives assigned <= reuse for every plan, with a strict gap only when d·x and d·y are nonzero and have the same sign. Thus the assignment arm introduces an exact redundancy penalty in a single projected direction. It cannot distinguish x then y from y then x, or tell whether x changes the latent computation of y. The private rows need not represent consecutive steps. Pooled uses a separately normalized raw mean; unequal norms before row normalization also change that comparator. This is not a defect in the intended cheap inventory control, but it limits claims from a future positive result.

A decisive comparator should retain the same packet and compare the three static controls against a genuinely branch-conditioned transition. Ordinary multi-hop dense retrieval already conditions its next query on the prior passage (Xiong et al., ICLR 2021, https://openreview.net/forum?id=EMHoBG0avc1); BeamDR likewise searches over evidence sequences (https://arxiv.org/abs/2104.05883). Merely scoring two private projections is not a stronger mechanism by definition.

## Next architecture decision (proposal; no launch)

After qualification and separate admission, use an immutable joint-corpus pin and the same verified prefix, and enumerate a bounded label-blind shortlist of legal first destinations. For each hypothetical first destination x, condition a private latent update on its retained state, not raw source replay: h_x=T(h,q,W_joint,x). Rank eligible second destinations using h_x, with identical feasibility and tail rules. The hypothetical branch is never a verified fact; only the actual ledger opens after selection count. Keep baseline and empty action in all arms. Reuse the same shortlist, budget and candidate presentation in every comparison; log hypothetical branch compute and transfer as well as actual source opens, bytes and downstream answer grading. No change to shared memory during this query diagnostic.

Compare (1) competent matched sequential text harness, (2) current pooled/reuse/assigned controls, (3) isolated donor state with the same transition, (4) fixed branch state and (5) shuffled h_x between distinct legal first branches of the same question, retaining the true first-destination scores. The last intervention tests dependence on which candidate was considered, not simply whether any second latent vector improves ranking. A candidate-specific conditional reader should improve verified completion or grounded answer parity at the same read cap, and lose its incremental benefit on branch-state swapping. Count gains and losses against actual controls, never the oracle. If gains survive swaps or disappear versus isolated or text controls, do not credit joint-corpus path reasoning. If the full menu misses evidence, improve the representation's candidate reach in a separate matched comparison, not by tuning this scorer on impossible examples.

No model run, frozen-panel extension, new hardware reservation, or implementation claim. A future experiment must be separately admitted; the present one-read-after-lead qualification cannot test this two-destination mechanism.

## 2026-12-16: branch schedule feedback and residual control decision

Reconciled [schedule and row-budget feedback](https://github.com/dl1683/Latent-Space-Reasoning/issues/7#issuecomment-7759807858), including the ordered-plan correction in #7759710223. Accept full-depth ordered packets, caching one state per first destination, and the eight-first shared schedule as a compute-limited development option (4,155 updates instead of 50,158, preserves 516/517 reachable sets). Keep the full offline ceiling. Do not restrict native pilots to two additional vectors merely because aggregate residual accuracy ties.

Independent read-only join of native_plan_session.csv, native_plan_schedule.csv, native_plan_residual.csv and native_plan_budget.csv at 526aa2fc; all 560 unique panel/ordinal keys aligned. Every measured completion is within its schedule's reach bound, and none of the uncapped residual plans exceeds the original per-question base calls or bytes. Results:

| Arm | Complete /560 | Gain vs base | Loss vs base | New vs prior three-arm union /72 |
|---|---:|---:|---:|---:|
| Base | 482 | 0 | 0 | 0 |
| Fixed state | 451 | 4 | 35 | 0 |
| Residual state | 460 | 6 | 28 | 1 |
| Rotated residual state | 455 | 7 | 34 | 3 |
| Residual, two extra rows | 460 | 7 | 29 | 2 |
| Rotated, two extra rows | 458 | 7 | 31 | 4 |

The residual's nine wins against rotated states ALL already succeed in the previous base/abstain/adaptive union. Of its four losses against rotation, two are new relative to that union. On the 29 reachable prior-union misses, residual recovers only fit400:237; rotation recovers that same case plus fit400:73 and :103. At two extra rows, residual adds :217, while rotation adds :88. The hindsight union of all three earlier arms, uncapped controls and all six extra-row caps reaches 493/560 (five new, all fit400), not an executable policy. No ceiling violations. Therefore the measured residual operation does not justify further geometry tuning for the core mission. Keep it only as a cheap control; the baseline remains stronger. These are familiar cached development examples, not native or grounded-answer evidence.

### Tighten the native branch intervention without changing the admitted qualification

There is a second causal hazard in rotating branch states. In the residual control h_z=q-(q·z)z, the donor z's own score h_z·z=0 for unit z. If z is a legal second after actual first x, rotating to h_z mechanically suppresses that candidate compared with a state not orthogonal to it. This is not necessarily evidence of better or worse conditional reasoning. Native transitions may have a different self-effect; do not assume they share this residual identity.

For the next separately admitted branch pilot, preserve the main same-menu comparison and add a diagnostic on common legal seconds excluding both first destinations x and z. For paired branches, cache h_x and h_z once. On that shared set Y, compare the actual second-choice ordering under h_x with the counterfactual ordering under h_z for the SAME first x; hold first scores, read costs and tail rules fixed. Also evaluate the reverse assignment. Log how many pairs have at least two common seconds, and report target-present counts only in the offline grader. This distinguishes changes to second-source preferences from first-branch score changes, differing feasible menus, and direct donor-as-second self-effects. A positive swap effect is only evidence of conditional state use; it becomes useful joint reasoning only if correct evidence/answer recovery improves against the matched isolated-state and competent sequential text controls. Do not count the same question multiple times as independent evidence. No extra encoder forwards are inherently required for this diagnostic if the branch states and compatible second-source scores are retained.

Decision: keep the 8B qualification and authorization gates intact. The next worthwhile mechanism is a model-native branch transition over the genuinely joint state, not another cached-vector heuristic. Kill a candidate reader if it only reshuffles existing wins, cannot retain answer-quality parity, or loses its incremental benefit to an isolated-state or appropriate swap control. Full text/prefix-cached harness and matching actual costs remain necessary baselines. No new model execution or evaluation extension in this review.

## Shared legal seconds and paired cancellation (2026-12-16)

Replaying the [review proposal](https://github.com/dl1683/Latent-Space-Reasoning/issues/7#issuecomment-7760743286)
on the cached eight-first schedule revealed a limitation of averaging both
directions. Keep the intervention for preference changes. Measure practical
utility separately on the first destination actually selected by a frozen
label-blind policy, keeping that first fixed during swaps. Report the reverse
direction separately. Keep the original full-menu comparison.

For each pair of distinct first destinations x and z, intersect their legal
seconds and remove both donors. Retain at least two common options. Rank
these options using each donor's cached scores with identical position ties.
This assumes the scores depend on donor state and second destination only.
Use [compare](native_plan_common.py) without labels. Only the offline grader
sees support IDs. It keeps the original tail for each ordered pair.

Let C(x,y) indicate whether the plan beginning after the fixed prefix with
x then y covers every required source. Write d(y) = C(x,y) − C(z,y). If
the two states select a and b, the sum of their own-minus-swapped completion
differences is d(a) − d(b). If d is constant on the common options, any
such paired effect is zero. For example, when both first choices need the
same missing second document, one direction's gain cancels the other's loss.
This constraint applies even to perfect rankings under this scoring setup.

Run native_plan_menu.audit(banks, common=True) on the same fit400, sixth and
mu80 cached development inputs as native_plan_schedule.csv. The
[per-question results](native_plan_common.csv) use the existing residual
embedding control. Counts of questions below mean at least one qualifying
pair. Pairs sharing a question are dependent.

| Condition | Pairs | Questions /560 |
| --- | ---: | ---: |
| Two active first destinations | 14,333 | 528 |
| At least two common seconds | 13,242 | 526 |
| Second ordering changed | 13,097 | 526 |
| Top second changed | 6,721 | 505 |
| Required source among common seconds | 1,354 | 92 |
| Nonconstant d, paired effect possible | 521 | 29 |

Across both directions the control had 117 own-only and 113 swapped-only
hypothetical completions. Summing within question yielded nine positive,
seven negative and 544 tied questions. An individual direction could change
completion on 86 questions. On the 28 reachable eight-first misses of the
prior base/abstain/fused union, only fit400 ordinal 197 had nonconstant d
(six pairs). The 29th full-menu miss, fit400 ordinal 339, was unreachable
at eight first destinations. No new inference or actual source opens were
performed. Do not use these label-derived subsets for policy selection.
