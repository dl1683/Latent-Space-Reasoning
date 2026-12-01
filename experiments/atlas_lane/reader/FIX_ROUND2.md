# Atlas Reader fix round 2

<!-- RESULTS_START -->
**S0 and S1 passed. WSP failed the frozen quality gate.** At 100 opened units, joint WSP completed **28/72** tasks, matched independent WSP **27/72**, and flat dense **38/72**. At the 2,048 delivered-token cap, joint and independent WSP each completed **17/72**, and flat RRF completed **24/72**. The frozen comparison stopped at WSP. The four matched SGD arms are implemented. The authoritative ledger shows **0 training attempts, 0 optimizer updates and 0 GPU-hours charged**.

- **S0, main GPU worker.** 72/72 tasks processed across 314 / 336 / 1,275 regions. Native versus embedded-input hidden-state error **0**. Mapped permutation error **0**, 28/28 traced SDPA layers in both modes, bound-witness derangement logit delta **2.8672**, joint remote logit delta **0.7676**, unrelated independent delta **0**. Median corpus scores **23.2 / 40.1 / 47.6 ms**, peak reserved Torch memory **1.11 GB**. Queue wall **60.9 s**, queue active clock **60.9 s**, GPU execution plus host setup included.
- **S1, CPU scorer scheduled by the main worker.** 25.8 s scoring wall, 30.4 s queue wall, zero GPU computations. The matched flat-dense complete-set count is **38/72** at 100 opens and the adjudicated positive-unit oracle is **62/72**. That leaves **24 tasks** of measured headroom. Max-witness control improves from **31/72** on whole-region expansion to **36/72** after unit-level ranking. 
- **WSP, main GPU worker.** The closed-form fit used **50/51** independently admitted tasks across **16 / 18 / 16** cases at the three atlas sizes. Joint gained four and lost three complete tasks against matched independent WSP. It rescued **zero** needs outside the deterministic routing-control union and lost **37** needs that union found. It retrieved **5** of 24 localizable zero-overlap needs compared with dense's **6**, and **10** of 30 localizable authority needs. It lost nine distinct authority needs hit by at least one flat control. Fixed-focal partner net effect **−1** across **12** cases, unrelated edit net **0**. BF16/FP32 top-100 overlaps were **93 / 93 / 95** against a **95** threshold.
- **WSP cost and fidelity.** Bridge and head construction took **139.6 s** executor wall. The first scoring attempt failed at an unqualified helper after writing immutable coefficients. The recovered scorer used the same coefficient digest, **`d0649787…`**, and the same thresholds and labels. The two WSP attempts took **461.3 s** queue wall and **331.1 s** thermal-adjusted queue active time combined. Scoring retry peak Torch reservation **2.33 GB**. Median joint scoring **40.4 / 43.4 / 62.3 ms** versus **327.5 / 433.6 / 960.3 ms** independently, excluding the shared full unit scan and verified source openings. Across 96 fidelity cases (48 positive regions), median lexical/L14 cosines were **.8520/.9214**. Median final scored-slot cosine was **.8869**, with **.8896** for the wrong-witness intervention.
- **CPU evidence.** Ten focused engineering tests passed. Three independent reading passes adjudicated 72 SMOKE tasks, 182 evidence needs and 10 unresolved needs. All **261** distinct cited spans reopened against pinned source bytes. Review admitted **51/96** candidate fit tasks and identified **283** verified same-task distractors. The fresh-development bank is a source-screened candidate, awaiting independent semantic adjudication.

| D2-v4 S1 control | Complete at U=100 | Complete within 2,048 delivered tokens |
|---|---:|---:|
| Flat dense | 38 | 21 |
| BM25 with deterministic fill | 33 | 21 |
| Positive-BM25/dense union | 33 | 23 |
| RRF with BM25 abstention | 37 | 24 |
| Whole-region centroid | 24 | 15 |
| Whole-region max witness | 31 | 21 |
| Unit-level centroid lift | 37 | 25 |
| Unit-level max-witness lift | 36 | 25 |
| Adjudicated positive-unit oracle | 62 | 61 |

Each row covers 72 tasks. The token-budget cap includes the source envelope. The oracle probes headroom with the adjudicated evidence key.

| WSP arm | Dolphin @100 | MuSiQue @100 | ICICI @100 | Pooled @100 | Pooled within 2,048 tokens |
|---|---:|---:|---:|---:|---:|
| Joint | 13 | 9 | 6 | 28 | 17 |
| Independent | 13 | 9 | 5 | 27 | 17 |
| Centroid only | 15 | 10 | 6 | 31 | 17 |
| Witness only | 12 | 8 | 7 | 27 | 17 |
| Random bridges with fitted head | 13 | 12 | 5 | 30 | 19 |
| Wrong-witness intervention | 12 | 10 | 5 | 27 | 17 |
| Native typed-choice head, report only | 16 | 11 | 6 | 33 | 19 |

All seven WSP quality checks failed. Joint inference was faster than independent inference at the tested shapes. The matched control and partner intervention give no evidence of a useful joint-reading advantage for this graft.

| Queue stage | Manifest | Freeze prefix | Outcome | Receipt SHA-256 prefix |
|---|---|---|---|---|
| S0 | `S0_D2_V4_R2_FREEZE.json` | `4384d332…` | Passed | `f5ea3330…` |
| S1 | `S1_D2_V4_R2_FREEZE.json` | `6b57d7ad…` | Passed | `a7d031ce…` |
| WSP construction and first scoring | `WSP_D2_V4_R2_FREEZE.json` | `52d8dbb7…` | Fit saved, initial scorer exited 1 | `e1aa05df…` |
| WSP scoring amendment | `WSP_D2_V4_R2_RETRY_FREEZE.json` | `44e4f72a…` | Scorer exited 0, quality gate failed | `fa824213…` |

Raw receipts and logs are in `C:/Users/devan/lsr_atlas_data/reader/round2/`, with names formed from the stage and full freeze hash. The original WSP source remains frozen. `WSP_R2_SCORER_AMENDMENT.md` and `wsp_round2_retry.py` supply the missing ranking helper and authenticate the original vectors and coefficients.
<!-- RESULTS_END -->

## Round 1 blocker disposition

| Reviewer and blocking IDs | Fix and scope | File and line | Verification |
|---|---|---|---|
| Codex B1, Antigravity B8 | Retained old freezes and receipts. Stage-specific exact-byte manifests recursively verify dependencies, installed runtime and prior passing receipts. Results are keyed by the full hash. Superseded runnable Reader rows are preserved as comments. | `r2_contract.py:63`, `s0_round2.py:21`, `score_round2.py:252`, `wsp_round2.py:429`, `wsp_round2_retry.py:28` | `test_round2.py:162`. Verified 43 S0 dependency hashes and seven actual fresh Windows index checkouts. The Atlas tree has EOL conversion disabled. |
| Codex B2, Antigravity B2, Opus B1 | Implemented WSP joint/independent fitting and the four SGD executables through one trainer. Added fixed optimizer, verified coefficient reload, schedule, checkpoint/resume and export/comparison. The queue requires a reviewed reservation. | `r2_model.py:14`, `wsp_round2.py:100`, `train.py:192`, `r2_cohort.py:103` | `test_round2.py:75`, `:139`, `:150`. Real ModernBERT SDPA on CPU, synthetic gradient and reload parity. Full-scale backward, optimizer update and resume equivalence remain unmeasured. |
| Codex B3, Opus B5 | Screened exact and shingle-near text and prompts, title aliases, common component questions, source origins and constituent spans. The ledger carries source and revision hashes, actual paragraph identities, world membership and exclusions. The revised fit uses official MuSiQue TRAIN. The independent dev adjudication remains open. | `round2_data.py:49`, `:124`, `:274`, `r2_cohort.py:30` | `test_round2.py:61`. Generated and reverified TRAIN and fresh-development-candidate receipts. |
| Codex B4 | Replaced literal proxy scoring with OR-of-sufficient-sets over jointly required exact spans. Unresolved needs remain in complete-task denominators. Independently inspected all 72 SMOKE tasks, all 96 TRAIN candidate tasks and the designated distractors. Unknown rows carry zero loss weight. | `score_round2.py:76`, `:137`, `round2_data.py:251`, `r2_model.py:68`, `round2_*_labels.json`, `round2_train_positive_*.json` | `test_round2.py:47`, `:61`. Need-level source audit and source-byte verification at scored opening. |
| Codex B5, Antigravity B5 | Stable hashed unit tie keys. Standalone BM25 fills after abstaining, union consumes only positive lexical scores before dense backfill, and RRF assigns no lexical vote at zero. Authority envelopes and evidence charges are shared across arms. | `score_round2.py:30`, `:41`, `:117` | `test_round2.py:24`. S1 also checks row-permutation replay for every scored task. |
| Antigravity B1, Codex B6 | Bind witness and centroid into their own FP32 option before encoder attention, canonicalize the entire numeric input, trace actual SDPA masks and RoPE positions, and check partner/witness/ordering sensitivity plus independent invariance. | `r2_contract.py:110`, `:170`, `:189`, `wsp_round2.py:300`, `train.py:245` | `test_round2.py:75`, `:110`. Engineering no-update backward through the fitted graph. WSP records real-shape BF16/FP32 top-100 overlap. |
| Antigravity B3 | Fit L14 to text target minus the pre-injection soft state, and add the correction to the scored residual. Keep the carrier direct gradient. | `r2_contract.py:128`, `wsp_round2.py:63` | `test_round2.py:75`. Both modes deliver finite, nonzero gradients to all six trainable tensors in the synthetic test. |
| Antigravity B4, Opus B2, Codex B7 | Lift the same region logit to unit rankings, retain the exhaustive region diagnostic and test positive-unit headroom. Use matched independent WSP and two independent SGD controls at equal fitted capacity and examples, fixed-focal wrong-partner/restoration, flat and granularity controls, and witness/centroid/random ablations. | `score_round2.py:61`, `:199`, `wsp_round2.py:100`, `:195`, `:233`, `train.py:192` | `test_round2.py:39`, `:75`, `:121`. S1 checks alpha-zero replay. The WSP gate separately records routing and joint effects. |
| Antigravity B6 | Fidelity measures the scored option, aligns the 256-token cap, and places the text, background common position and SEP without collisions. Sample 32 full-atlas focal regions per family, including positive regions, with a wrong-witness comparison. | `wsp_round2.py:126`, `:137`, `:334` | `test_round2.py:110`. Task-level evidence score stays separate from lexical, L14 and final hidden-state fidelity. |
| Opus B3, Antigravity B7 | Match both SGD initializations across joint and independent scopes. Fix architecture, six FP32 tensors, optimizer, exposure order and stopping rules. Report actual task and numeric positions so parallelizing the independent scope does not hide cost. | `TRAIN_PLAN.md:5`, `train.py:192`, `r2_cohort.py:154` | `test_round2.py:75`, `:132`. Actual optimizer updates remain unrun. |
| Opus B6 | TRAIN atlases contain exactly 314, 336, and 1,275 active numeric regions, with 942, 1,025, and 3,831 admitted units before QA eligibility filtering. All heads and both initialization comparisons consume the same atlases. | `round2_data.py:25`, `:124`, `r2_model.py:62` | `round2_data.py verify` checks actual region manifests. Training covers these atlas sizes using MuSiQue examples. |
| Codex B8 | Require reserved attempt, matching live main claim, command, study manifest, RAM, VRAM and wall deadline. The queue charges each attempt against the shared 14,400-second ledger. The trainer enforces a tighter 1,800-second cap and writes attempt-bound exposure and numeric positions. | `train.py:43`, `:175`, `TRAIN_PLAN.md:17` | `test_round2.py:150`. Direct unreserved launch refuses before CUDA. Actual reservation adapter and full-scale update require the coordinator’s exact production approvals. |
| Codex B9, Opus B4 | Freeze numeric stop/promote rules, contextual intervention gates, dev-only common checkpoint selector, and one post-selection SMOKE export. Future SGD requires enough audited fit examples and distinct independently reviewed fresh-dev selection/promotion cases. | `ROUND2_PROTOCOL.md`, `WSP_ROUND2_AMENDMENT.md`, `r2_cohort.py:89`, `:154`, `:180` | `test_round2.py:150`. Audited TRAIN currently falls below the future 60-task SGD floor. |

## Evidence adjudication and provenance

- Dolphin Alex has **55 needs, 3 unresolved**. The audit drops the unrelated signature evidence for Alex/057 and revises the answer boundary after a newer ownership decision for Alex/114. It adds spans for candidate reservations, validation, and current status. Live PR inspection and product actions are outside corpus grounding.
- MuSiQue has **48 official hops, 42 localized**. The audit amended 17 needs, removed 15 unsupported singleton alternatives, and added 14 alternatives including seven co-required span sets. Examples include removing the music festival from the album-to-artist edge and the project-name fragment from Park location. The pinned sources do not establish the Nina Sky namesake (two tasks), Lloyd Dane's birthplace, the Moston–Middleton border, Alice Paul's submission, or Fran Drescher's creator role. Two developer/founding interpretations retain the benchmark intent and are qualified in the labels.
- ICICI has **79 needs, 1 unresolved**. Q30 requires all four synthetic Metro escalation levels. Q23/Q24 require the actual withdrawal notices with source identity, with exact effective date per item and Q24 operative substitute unestablished. Q26 links the printed direction number to the dated edition. Q11 is outside the 72-task roster. Its corpus-level procedure evidence includes `int-sop-sr-kyc-ind-res:2153:2337` for no-change declaration, `1890:1974`, `1978:2071`, `2075:2149` for fresh documents, and the eight spans from `4157:4246` to `5077:5161` for intake and routing. `5209:5319` is turnaround only. The RBI basis is paragraph 38 in `rbi-notif-11566`, including risk intervals (`69741:69744`, `69790:69856`, `69990:70259`), extension (`70456:70721`, `70722:70792`), no-change channels (`70932:71284`) and address changes (`71286:71837`). This is a corpus adjudication and includes synthetic procedure documents.
- TRAIN manual pass admitted **16 / 19 / 16** tasks and verified **92 / 104 / 87** negatives. Rejections include a commandant presented as a founder, an album title as birthplace, and a dorm name as evidence of employment. Partially supportive official distractors stay unknown. The three audits scored supplied document support without using retrieval outcomes.
- The current dataset does not establish exhaustive corpus relevance, unknown pretrained overlap, hidden redirects or arbitrary semantic family independence. The unit oracle is an upper bound for these adjudicated needs. Positive TRAIN labels are at official whole-paragraph granularity. The fresh-dev bank excludes previously fitted known sources and the screened SMOKE families. Its proposed labels are not reviewed evaluation outcomes.

## Peer evidence and scope

Read research-review through `e14c7fb4`, including the third sentinel and `1eabba69390e18e501a8dd81bd4cf82b443d0adc`, and issue #6 through 10:11:45Z. Peer cold/warm GLiNER logit parity is a cache feasibility result. The bound-endpoint counterexample and latest mid-layer review show how unit adjacency can invent a path when entity and role are lost. That changed this probe's evidence model and led to the fixed-focal partner check. The source-free bank and ops3 relation runs remain peer-owned. Joint Corpus V0 and Joint Prose V1 motivate exact witness reopening and held-out attribution controls. The Sutra F2 polarity failure and F3 zero-SGD rollout failure inform the separation between hidden-state fidelity and task utility. Queried curated board `42f4aec6`; its exact-evidence and closed-form lessons support treating these as separate gates.

## Decision

Hand off the immutable packet for Round 2 adversarial review. Keep SGD gated. The current 50 usable WSP examples fall short of the 60-task future SGD floor, and the zero-SGD joint mechanism fails to recover more sufficient evidence than the matched controls. Any renewed test needs a new reviewed protocol with a distinct mechanism or new evidence, and an independently adjudicated fresh development split.

## Amendment 1 (2026-12-01): mechanism wording, from sentinel `SENTINEL_20261201T1045Z.md` items 1 and 2

This section is appended. Everything above it, including the `RESULTS_START`/`RESULTS_END` block, is frozen and unchanged. The sentinel recomputed every number from the receipts in `lsr_atlas_data/reader/round2/` and found no numeric error. Only the wording changes below.

**1. The closed-form fit is worse than no fit (corrects line 36).** Line 36 says the controls "give no evidence of a useful joint-reading advantage." That understates the result. At 100 opened units, two arms without the fitted joint graft both beat it:
- the **unfitted native typed-choice head: 33/72**;
- **random bridges with the fitted head: 30/72**;
- the **fitted joint graft: 28/72**.

At 2,048 tokens the same order holds: 19 and 19 against 17. So the closed-form WSP fit *removes* evidence reach relative to leaving the native head alone. That is a stronger negative than "no joint advantage", and it bears on any future fit of this graft. A refit has to beat the native head first, and only then flat dense (38/72).

**2. The witness slot carries no usable identity, and the cause is not yet measured (qualifies line 9).** Line 9 reports a median final scored-slot cosine of .8869 for the true witness and .8896 for the wrong witness. Per region, the wrong witness scores higher than the true one on **58/96** fidelity regions (`wsp-44e4f72a….json`, field `fidelity`):

| Corpus | Wrong beats true | Median true / wrong |
|---|---:|---:|
| Dolphin | 17/32 | .8698 / .8736 |
| MuSiQue | 17/32 | .8682 / .8669 |
| ICICI | 24/32 | .9291 / .9313 |

- **Positive regions.** On the 48 positive regions alone, the wrong witness wins 30, with a one-sided sign test p = 0.026.
- **What follows.** The bound witness does not make the scored slot identify its own text. The median gap is about 0.003, and MuSiQue is at chance.
- **What does not follow.** The phrase "collapsing to a generic background mean" (agy review 10:11Z, line 17) is a **hypothesis, not a measurement**. This packet does not establish it, and no document should cite it as the mechanism.

**3. A CPU test to run before any SGD.** Using the saved `train-vectors-52d8dbb7….npz` and coefficients `d0649787…`, compare two cosines for each fidelity region:
- the projected slot against the atlas-mean slot;
- the projected slot against the true text.

The background-collapse hypothesis holds only if the first cosine is systematically the larger.

**4. Identity bar, stated in advance.** Any trained or refit projector for this slot must have the true witness beat the wrong witness on **at least 80% of fidelity regions, that is at least 77/96**, before its task scores count. The round-3 single-arm plan posted on issue #6 at 11:46Z uses this bar.

**5. Unchanged.** The decision stands: SGD stays gated, with 50 audited fit tasks against the 60-task floor and no adjudicated fresh-dev split. The `NearIndex` first-hit hole (`agy_review…1011Z.md:79`) was not re-audited here.
