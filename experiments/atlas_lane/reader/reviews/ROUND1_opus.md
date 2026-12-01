# Atlas Reader adversarial training review, round 1: Opus

**Verdict: BLOCKED.** Six issues block training. Two of them block on their own:
- **No SGD training executable exists.** Nothing can be frozen or reviewed.
- **The gate cannot attribute a gain to joint reading.** It only checks the WSP arm against the flat controls. It never checks the arm against its own region-granularity, witness or independent controls.

The zero-SGD WSP stage is close. Its leakage guard is real and its controls are mostly fair. As written, though, a pass would show only "region-expanded flat search plus a fitted head beats flat search by one task". That is not "reading the whole atlas jointly finds evidence that flat scoring misses."

**Scope read.**
- TRAIN_PLAN, READY_FOR_REVIEW, FIX_ROUND1, PROTOCOL (v1 and D2-v4), S0_ORDER_AMENDMENT and ASSERTION_AUDIT.
- The code: reader.py, smoke.py, score_cpu.py, wsp.py, wsp/wsp_arm.py, bench/lexical.py and probes/space/build_panels.py (lines 40–312). I also checked the relevant parts of probes/space/encode.py.
- The 07:12Z Agy and Codex reviews, and READER_DECISION_REVIEW.md.
- The peers' last two days of commits and the tail of issue #6.
- The curated board 42f4aec6: its centroid/custody entries e5–e7 and e47 ("region-wise dense reads compressed into addresses" tried). The bb_synthesis output (94 kB) was read **only by keyword search** for atlas/reader/witness/region, not in full.

Status at review time: no `s0_d2_v4_results.json`, `s1_d2_v4_results.json`, `wsp_d2_v4_results.json` or `S1_D2_V4_CPU_FREEZE.json` exists. The ledger shows 0.0 GPU-h.

---

## BLOCKING

### B1. The SGD arms have no executable, and their precondition receipts are absent
- **Where.**
  - TRAIN_PLAN.md says "Freeze one clean executable" and requires "a passing frozen D2-v4 SMOKE result".
  - No training runner exists anywhere under `reader/`. `wsp_arm.py` is inference only: `torch.inference_mode()` at line 507, and ridge fits at lines 254–265.
  - S0, S1 and WSP have produced no receipts.
- **Why it blocks.**
  - The owner's rule requires an adversarial review of the *code* before any training.
  - The properties that decide whether the SGD comparison is valid exist only in that missing code:
    - gradient paths;
    - backbone freezing;
    - eval mode and dropout;
    - FP32 master weights versus `reader.py:167-168`, which casts the projector and head to BF16;
    - the update ceiling and wall limiter;
    - checkpoint scoring;
    - identical example order across arms.
  - None of these can be reviewed yet.
- **Fix.**
  - Write one runner, for example `reader/train_arm.py`, with the arm as a config knob (`init ∈ {random, wsp}`, `mode ∈ {joint, independent}`).
  - It must:
    - keep `encoder.eval()` with `requires_grad_(False)` on every backbone parameter, and assert an unchanged backbone sha256 at the end;
    - keep FP32 trainables, with BF16 autocast only for the backbone;
    - use one fixed seeded example-order file, shared by all arms and hashed into the freeze;
    - check a monotonic deadline every update, with a hard stop at 1 GPU-h minus the evaluation reserve;
    - save only the final checkpoint at the largest common update count, and score only that one.
  - Submit the runner for round 2. SGD must not launch before S0, S1 and WSP have passing frozen receipts.

### B2. The gate does not isolate joint reading from region granularity or from the flat-scan witness
- **Where.**
  - `wsp_arm.py:468-480` (`score_gate`) compares `wsp_witness` only with `smoke.CONTROL_ROWS`: flat dense, BM25, union and RRF.
  - Three mechanisms supply the arm's inputs and ordering:
    - the witness is the flat-cosine argmax unit per region (`reader.py:212-223`, `wsp_arm.py:546-547`);
    - units inside a region are opened in flat-cosine order (`smoke.py:252-256`);
    - whole regions are opened contiguously.
- **Failure scenario.**
  - Ranking regions by `dense[witnesses]` (each region's best flat cosine) and opening them through the same `region_order` needs no encoder, no fitted head and no joint attention.
  - It can still beat flat dense on *complete localized sets*. Evidence for one task clusters into the same Nomic k-means region (same session, same document), so region expansion "completes" sets that flat top-100 leaves half done.
  - A WSP pass would then be credited to the reader when the mechanism is the clustering.
  - S1 contains only `region_cosine` and `region_white_cosine`, both centroids. A region-max control is absent, and neither region control is in the gate.
  - `wsp_independent` is computed (`wsp_arm.py:39,371-373`) but is not in the gate either. TRAIN_PLAN step 3 says the comparison must happen "before attributing a gain to jointly conditioned regions", but no code enforces it.
- **Fix.**
  1. Add the CPU control row `region_witness_max` to `smoke.score` with `orders["region_witness_max"] = region_order(d[witness_indices(d, assignments, R)], assignments, d)`.
  2. Make `region_witness_max` and `region_cosine` gate controls: extend `score_gate`'s control set to include them.
  3. Split the verdict into two claims, each with its own pass bit:
     - **routing:** PRIMARY beats every flat and region control;
     - **joint:** PRIMARY also beats `wsp_independent` (and the SGD-independent arm from B3) by the margin in B4.
  4. Report "joint" only if both bits pass.

### B3. No matched SGD-trained independent arm exists, so joint versus fitted capacity is unattributed after training
- **Where.** TRAIN_PLAN's arms table and step 3.
  - The only independent control is the closed-form ridge `wsp_independent`.
  - The SGD arms get 352 updates of gradient through the 28-layer encoder.
- **Failure scenario.**
  - An SGD joint arm that beats the ridge-fitted independent arm has more optimization, not demonstrably more joint computation.
  - This is exactly the "matched fitted control to separate useful joint computation from added capacity" that the peer review (READER_DECISION_REVIEW.md, "Attribute joint computation") requires.
  - The random-init versus WSP-init pair answers a different question: does WSP help as an initialization? It does not answer the lane's question.
- **Fix.**
  - Add a fourth arm, **WSP-init SGD, independent mode**.
    - Hold fixed: the three tensors, data, order, objective, update ceiling and seed.
    - Use only the `independent=True` path (`reader.py:135-138`, `wsp_arm.py:371-373`).
    - Report its FLOPs and tokens. Independent mode processes about N × 23 tokens against about 2N + 14 for joint, roughly 10× more per update at N = 321, but it is still small in absolute terms.
  - **Budget.** WSP construction plus SMOKE is far under 1 h. S0 queued 80 s wall in v1, and WSP's dominant cost is 96 × 4 plus 72 × 7 forwards. Three SGD arms at 1 h each plus WSP at ≤ 0.5 h stays ≤ 3.5 GPU-h, inside the 4 GPU-h cap.
  - If the cap pinches, the independent-SGD arm outranks random-init SGD. It answers the lane's question; random-init answers only the WSP-attribution question.

### B4. The kill criteria are not sharp
- **Where.** `wsp_arm.py:479`:
  - "complete" passes on `actual > best`, so +1 task out of 72 pooled is enough;
  - zero-overlap and authority pass on `>=`, so ties pass;
  - there is no per-corpus floor;
  - the paired gains and losses (`smoke.py:300-318`) are emitted but never used.
- **More gaps.**
  - TRAIN_PLAN has no numeric kill for the SGD arms beyond "SMOKE".
  - It has no precommitted rule for what counts as "WSP-init helps".
  - It has no numeric development-stage kill.
- **Failure scenario.**
  - The same one-task margin passes the gate at U=100 whether the fit helped or not.
  - Zero-overlap has 17 groups and authority has 7. A tie at 0 rescues passes both axes and gets reported as "no loss of rare evidence".
- **Fix: freeze numbers before scoring.** The margins below are my proposal; any numeric choice is acceptable if it is frozen first.
  - **Primary, "finds what flat misses".**
    - Definitions at U=100:
      - *rescue* = a localized group the arm hits that **no** control row hits (flat, BM25, union, RRF, region_witness_max, region_cosine);
      - *loss* = a group the best control hits that the arm misses.
    - **Pass:** rescues − losses ≥ +5 pooled, AND paired complete-set gain over the best control ≥ +4/72, AND no corpus is net negative by more than 1 task.
    - Otherwise **KILL** this arm at SMOKE.
  - **Joint claim.** The same margins hold against `wsp_independent` (WSP stage) and against the SGD-independent arm (SGD stage). Below them, the result is reported as "routing only, joint unestablished".
  - **WSP-as-init.** WSP-init SGD must beat random-init SGD at the common update count by ≥ +3 complete sets, or match random-init's final SMOKE score within ≤ 50% of its updates. Otherwise: "WSP init: no measured benefit".
  - **Rare strata.** Report zero-overlap and authority as counts with their denominators (17 and 7). Do not gate on `>=`, and never describe a tie as preserved coverage.
  - **Feasibility kill** (already in the plan, keep it): any non-finite tensor, zero gradient in either bridge or the head, or a backbone hash change → KILL.

### B5. The near-duplicate leakage audit that TRAIN_PLAN requires is not implemented
- **Where.**
  - TRAIN_PLAN says "Audit normalized text, paragraphs, task prompts, origin locators and near-duplicate shingles. A missing or unresolved family audit blocks use".
  - `wsp_arm.py:43-65` (`sig`) and lines 193-199 check only exact NFKC/casefold sha256 equality. `TRAIN_D2_V4_RECEIPT.json` says the same thing ("exact normalized matches").
- **Failure scenario.**
  - MuSiQue train and dev both draw on Wikipedia paragraphs.
  - The same article's paragraph appears with a different title string (for example a disambiguated title, or a trimmed or extended body). It passes the title and body exact-sig checks (lines 149-150).
  - Its answer-bearing sentence can then sit in the training positives while a near-identical sentence is a SMOKE positive.
  - The bridge and head are affine, so the magnitude is probably small, but the plan itself declares the audit blocking.
- **Checked and clean.** The Morgan and Riley registries share no Alex-world entities. A grep for Alex, Valdez, Hema and Iris found only substring false positives such as "schema", so persona leakage is low risk.
- **Fix.**
  - Add a CPU audit in `prepare()`, computing 5-gram word-shingle Jaccard between:
    - every train unit and every SMOKE unit;
    - every train question and every SMOKE question.
  - Use MinHash LSH with 128 permutations, or exact computation inside title or first-token buckets.
  - Drop any train unit or task at Jaccard ≥ 0.8, re-select up to 32 tasks per world, and write the counts to the receipt.
  - This takes minutes on CPU under the CPU lock.

### B6. Training atlases are 2.5–11× smaller than the SMOKE atlases, so the joint mechanism is never trained at the scale it is evaluated at
- **Where.** `TRAIN_D2_V4_RECEIPT.json` lists 3,400, 5,128 and 1,833 units, which `cluster` (`wsp_arm.py:376-385`, 16 units per region) turns into about **213, 321 and 115 regions**. SMOKE has **314, 336 and 1,275** regions.
- **Why it matters.**
  - All regions share the same RoPE positions (`reader.py:121-130`), so each query's attention mass over regions is diluted as N grows.
  - Joint behavior learned at N ≤ 321 is tested at N = 1,275 on ICICI.
  - The ICICI result is therefore confounded by length and set-size generalization. ICICI is precisely the "whole atlas" corpus and the only authority stratum.
  - A null result there would be uninterpretable, and the lane's core question ("reading the whole latent atlas jointly") is only probed at a scale the reader never trained on.
- **Fix.**
  - For every training task, build its atlas from the world's own units plus seeded distractor units drawn from the *other two* train worlds. The receipt already proves the worlds are mutually text-disjoint.
  - Sample the total region count per task uniformly from 300 to 1,400, then re-cluster with the same k-means settings.
  - At 2 slots that is ≤ 2,800 soft positions, well inside 8,064. Backprop through 28 BF16 layers at about 2.8k tokens fits in a 6 GB cap with activation checkpointing; the plan already permits it if applied to every arm alike.
  - Apply the same construction to the WSP head fit (`fit_heads`), so that WSP and SGD see the same distribution.

---

## NON-BLOCKING (fix or record before round 2)

| # | Where | Issue | Fix |
|---|---|---|---|
| N1 | `reader.py:333-342` | The "joint mask" check builds a mask whose atlas tokens are all one option and then asserts it is all True. It is a tautology. The real call passes `{"full_attention": None, "sliding_attention": None}` (`reader.py:147`). In transformers 5.12.1, `modeling_modernbert.py:463` uses a dict mapping as given, and SDPA ignores `sliding_window`, so **all 28 layers, including the 18 local ones, attend globally**. That is intended, but the encoder never saw it in pretraining. | State it in PROTOCOL as a deliberate deviation. Replace the tautology with a test on the real call path: perturb a region at sequence index > 200 and assert the task-token state at layer 2, a local layer, changes. |
| N2 | `reader.py:167-168` | The projector and head are cast to BF16. TRAIN_PLAN says FP32 trainables. | Keep FP32 master copies in the SGD runner (see B1). |
| N3 | `wsp_arm.py:483-583` | The WSP run has no wall limiter for its 1 GPU-h cap. | Add a deadline check per task and per arm. |
| N4 | `wsp_arm.py:553` | `wsp_passthrough` and `wsp_shuffle` reuse the PRIMARY head. They are ablations, not fitted controls. | Label them as ablations in the result and never use them as the "joint" control. |
| N5 | `wsp_arm.py:107-111, 165-167` | Training positives are lexical-overlap or answer-literal proxies, so SGD is rewarded for lexically matched units. That is the opposite of the zero-overlap rescue the lane cares about. | Expect lexical-ish relevance. Report rescues by stratum (B4). At the development stage, add train positives that independent adjudication chose without regard to lexical overlap. |
| N6 | `smoke.py:126-131` | The panel's `notes.overlap` MuSiQue tasks, whose evidence documents overlap the 8 calibration tasks, are not excluded from SMOKE. This is harmless now, since no reader component fits on the panel's `fit` tasks. | Record that in PROTOCOL, so a later arm that uses panel-fit tasks has to exclude them. |
| N7 | TRAIN_PLAN | The "352-update ceiling" is not derived. With 96 tasks it is about 3.7 epochs at batch 1. | Derive it from the feasibility timing receipt, or state that it is a fixed constant. Either way, freeze it. |
| N8 | TRAIN_PLAN | Checkpoint selection on SMOKE is not explicitly forbidden. | Score only the final, common-update checkpoint on SMOKE. Development uses fresh frozen families (already planned). |
| N9 | D2-v4 vs v1 | ICICI anchors 11, 27 and 30 were repaired after the v1 S1 results were seen. The audit was pre-score for v4, but the adaptivity is mild and real. | Note it in REPORT next to the ICICI numbers. |
| N10 | `wsp_arm.py:418` vs `:289` | Fidelity truncates to 128 tokens while target capture truncates to 256. | Use one value. |
| N11 | Value | The peer's explicit key-graph arm moved MuSiQue R@20 from 0.644 to 0.812 and task_all@20 from 36.2% to 70.0% (issue #6). It is a stronger multi-hop competitor than flat search. | Include it as a development-stage control at equal opened units. |
| N12 | Prior evidence | Curated board e5–e7: centroid summaries reversed role and custody bindings at 5.7k–33.7k positions. The `wsp_centroid` arm is expected to lose binding-sensitive tasks. | Keep the witness slot primary. Read a centroid-arm loss as consistent with e5–e7, not as new evidence. |

---

## Checked and found sound

- **Encoder parity, training versus SMOKE vectors.** The current `probes/space/encode.py` sha256 is `7be85f15…` and equals `model_identity.code` in the cached Alex Nomic `meta.json`. The settings also match: `search_document:` prefix, mean pooling, 256 tokens.
- **Train versus SMOKE exact intersections.** Units, questions, documents, titles and origins all intersect at 0, and the three train worlds share no exact units with each other.
- **Fixes from the 07:12Z blockers.**
  - Whitening now receives the raw `means` (`smoke.py:343`).
  - The native graft uses `type_emb[0]` (`wsp_arm.py:561`).
  - Task tokens are global with shared option positions.
  - Permutation canonicalization by byte sort and its inverse are correct (`reader.py:105-118, 189-192`; `wsp_arm.py:360-370`).
  - Independent-mode positions (`reader.py:138`) match the joint frame's positions.
- **Equal-unit fairness.** Every arm opens a unique prefix of the same order type, verified at exactly 20/50/100/250/500 units (`smoke.py:263-278`). The union is alternating and deduplicated, RRF uses k = 60, and the two are kept as separate rows. Costs (source bytes, span bytes, tokens) are measured per budget.
- **Freeze chain.** The WSP run checks that S1 was produced on the same S0 and SMOKE pins (`wsp_arm.py:497-500`).

## Can these runs answer the question?

Not as written. With B2–B4 and B6 fixed, they can:
- **Routing:** does the reader rescue evidence that every flat and region control misses at equal opened units?
- **Joint:** does joint conditioning beat the matched independent arm, both closed-form and SGD?
- **WSP:** does WSP initialization help SGD?

B1 and B5 are hygiene preconditions. The whole fix list costs about 0 GPU-h plus CPU minutes, except B3, which adds about 1 GPU-h inside the 4 GPU-h cap.

VERDICT: BLOCKED
