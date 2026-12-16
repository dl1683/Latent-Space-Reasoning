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
