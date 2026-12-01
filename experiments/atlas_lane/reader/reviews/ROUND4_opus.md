# Atlas Reader adversarial training review, round 4: Opus

**Verdict: CLEAN.** I found no blocking issue.
- My one round-3 blocker (B1, the Nomic late-chunked control) is closed by code I ran against the real receipts.
- Every Opus non-blocking item from round 3 is closed in code or in the frozen amendment.
- I found no new blocker.
- Under the owner's harness-loop principle, Stage A (the K1 identity test, about 0.43 GPU-h reserved) is worth running. Identity is a precondition for the reader to contribute anything to the loop.
- Stage B should keep its current gate.
- One cheap, predeclared, CPU-only loop-complementarity report is recommended (NB-1).

## What I verified myself (executable, this round)

| Check | Command or method | Result |
|---|---|---|
| CPU tests | `venv_triton python -m pytest test_round3.py test_round2.py` | **50 passed** (40 round-3, 10 round-2) |
| Live freezes | sha256 of the files | protocol v3 `0c71a06e…bc7`, data v3 `7df99e11…ca5`; both match FIX_ROUND4 |
| Controls loaded from real receipts | `r3_run.load_controls()`, then `tally` per control at both budgets | 22 controls load. The P10 pins, the P10↔S1 row-signature equality and the `CONTROLS` set check all pass. |
| Bars recomputed from rows | max over all 22 controls | best at U=100 is **42** (`p10_nomic_late`), so the bar is **45/72**. Best at 2,048 tokens is **25** (`unit_centroid_cosine`), so the bar is **28/72**. Both match the amendment. |
| Union of all 22 flat controls at U=100 each | per-task union of `ev.outcome` | **55/72** complete. This is a loop-relevant ceiling; see (b). |
| Code paths read | `r3_run.py:110-262` (ledger), `:520-860` (manifest, custody, K1, precision, evaluate), `:900-1133` (controls, K2, decide), `:435-470` (head and precision rosters) | see below |
| Prior queue rows | `queue.done` filtered to reader jobs | v2 encode: 562.8 s wall, 295.0 s active. Qualify: 45.6 s. Total 340.6 s, matching the ledger claim. |

**Not verified:**
- The GPU paths have never run end to end: DEV-only encode, K1-first evaluation, precision qualification and the step-0 SMOKE read. FIX_ROUND4 states this itself.
- I did not re-run `r3_data.verify()`. I trust the test `test_live_v3_dev_has_no_prior_family`, which passed.
- The study ledger file `r3_study_gpu_ledger.json` does not exist yet. The 340.6 s figure is derived from legacy queue rows by `ledger_state`, which the test covers.

**Board:**
- I called `bb_list` on the curated board `42f4aec6`. `bb_search "soft token"` returned 0 entries.
- I called `bb_synthesis`. Its output was 94 KB. I keyword-searched it for reader, identity, witness and late-chunk entries; I did not read all of it.
- The relevant prior evidence is unchanged from round 3: e217 (closed-form Binding Reader) and e422 (Write-Once Reader). Both found that fidelity survives a linear map but usefulness does not. K1 → K2 separates exactly these two questions.

---

## (a) Round-3 blockers: is each closed by an executable check?

### Opus round 3

| R3 item | Status | Executable evidence |
|---|---|---|
| **B1:** K2 omits Nomic late | **Closed** | `CONTROLS = S1_CONTROLS + P10_CONTROLS` (`r3_run.py:66-68`). `load_controls` hash-checks the P10 freeze and scores, checks that the P10 pins equal the live SMOKE, label, evaluator and contract files, and checks that P10 Nomic isolated, BM25, union and RRF equal S1 task for task (`:907-936`). `k2_absolute` takes `best` and `best_eq` over all 22 controls (`:1023-1060`). I re-ran `load_controls()` on the real receipts and got 42 and 25, so the bars are 45 and 28. `test_bar_is_45_at_u100_and_28_at_2048_tokens` passes. |
| NB-A: a margin-only miss is read as a ceiling | **Closed** | `decide` writes "Identity repaired, margin bar not met; NOT a representation ceiling" when `failed == ["median_margin"]` (`:1094-1099`). `test_k1_failure_closes_only_the_recipe` passes. The centred `top1_median_margin` is reported (`k1_verdict`). |
| NB-B: the identity objective makes slots context-blind | **Closed** (named in advance) | `R3_AMENDMENT_2.md` §8 |
| NB-C: step-0 comparator | **Closed** | `k1_attribution` needs a paired gain of ≥ +10/96 on both metrics over step 0 (`:987-1007`). `test_sgd_repair_needs_a_paired_gain_over_step0` passes. |
| NB-D: `r3_qualify.py` missing from the closure | **Closed** | it is in `CODE` (`:54-55`), which feeds `freeze_protocol` |
| NB-E: K1 always BF16 | **Closed, by removing the alternative** | BF16 is the only scored path. `verified_eval` and `decide` reject anything else (`:1074-1075`, `:1113-1116`). |
| NB-F: SMOKE is development | **Closed** | amendment §8 |

### Codex and Antigravity round 3 (cross-checked, not re-derived)

- **Each blocker has a named, passing test:**
  - custody: `test_good_attempt_is_admitted`, `test_failed_exposure_is_rejected`, `test_wrong_checkpoint_metadata_is_rejected`, `test_edited_checkpoint_bytes_are_rejected`;
  - the ledger: `test_reservations_are_charged_until_settled_and_cap_is_enforced`, `test_legacy_rows_including_qualify_are_charged`;
  - resume: `test_resume_keeps_the_resumed_step_and_checks_hash_before_load`;
  - labels: `test_alias_sentence_is_never_a_negative`, `test_answer_mention_outside_support_is_unknown`;
  - DEV leakage: `test_live_v3_dev_has_no_prior_family`, `test_prior_family_and_alias_are_screened`;
  - K1 ties: `test_constant_projector_is_not_a_top1_hit`;
  - the decision contradiction: `test_independent_receipt_without_authorisation_is_refused`.
- **The residual is honest:** the K1-first evaluation order, `precision_qualification`, `load_laya_fp32` and the step-0 SMOKE read are GPU paths with no end-to-end test. I read them:
  - `evaluate` raises `Stopped` after K1 fails, before `head_rows` (`:816-826`);
  - precision qualification runs before `smoke_read` and stops on failure (`:827-838`).
- **The logic is right.** Its runtime behaviour is unproven until it runs, and running it is the point of a clean review.

## (b) Is the identity-repair run still worth ≤ 1 GPU-h under the owner's harness-loop principle?

**Yes for Stage A. Yes, conditionally, for Stage B as currently gated.**

1. **K1 is a precondition, not a one-shot proxy.**
   - The reader's only output to the harness is which regions to open.
   - In round 2, 58/96 soft tokens were closer to the *wrong* region's text than to their own.
   - A reader that cannot tell its own region from a neighbour cannot add a useful interpretation or a missed region to any loop, however many times it is called.
   - K1 tests that necessary property directly. Stage A costs 360 + 600 + 600 = 1,560 s reserved, about 0.43 GPU-h, and runs nothing labelled if K1 fails.
2. **K2-absolute is a one-shot gate, but it gates only Stage B; it does not kill the reader.**
   - `decide` sets `reader_closed` only on a K1 failure (`:1088-1099`).
   - A K2 miss just withholds the 1,680 s Stage B attribution run. That is a sensible use of the remaining cap, not the "single-measurement kill bar" the owner rejected.
3. **The loop already has a strong flat ceiling.**
   - The union of the 22 flat controls reaches **55/72** at U=100 each. A harness making 3–4 flat calls can recover much of that.
   - The reader's loop value is therefore *complementarity*: needs it surfaces that the loop's flat calls miss at matched total units.
   - That is not one-shot complete ≥ 45. `rescues_over_union_of_flat_hits` is exported, but it compares against a 22-call union at 22× budget, so it is not a matched comparison. See NB-1.
4. **No loop test exists today.**
   - E2E-0 stopped at grader qualification: 0/32 live episodes, and Haiku–Opus agreement of 19/24 against a required 21/24.
   - So SMOKE is the only instrument available. Running the cheap precondition test now, while the grader is repaired, is the right order.

## (c) New issues

No new blockers. Non-blocking items, in priority order:

### NB-1. Predeclare a matched-budget loop-complementarity report (CPU only, from existing rows)

**Why.** It is the owner-principle metric. Without it, a K1 pass with K2-absolute < 45 has no stated route into E2E-0, and a pass at ≥ 45 could still be redundant with the late bank the loop already has.

**Fix.**
1. Before the Stage A evaluation, write a short hashed note (no code change, no protocol re-freeze) that defines a post-hoc, labelled-exploratory report computed from the per-task `needs[*].rank` rows:
   - **(i)** reader ∪ `p10_nomic_late`, each at U=50, against the best *pair* of flat controls, each at U=50;
   - **(ii)** reader ∪ the E2E-0 atlas route (isolated + late RRF), if that row is reconstructible, against that route at U=100.
2. Predeclare the routing rule: "K1 pass and (i) ≥ +3 complete over the best flat pair ⇒ the reader is offered to E2E-0 as an optional atlas call, whatever K2-absolute says. Neither outcome is a K2 claim."
3. Confirm that `rank` is a unit rank under the same opened-unit convention. If it is a region rank, compute (i) by merging the two unit orders and deduplicating to 100 opened units.

### NB-2. The cap leaves 19.4 s of slack, so any retry silently removes Stage B

- 340.6 + 360 + 600 + 600 + 900 + 780 = 3,580.6 s.
- A watchdog failure or retry in the encode or Stage A consumes its settled seconds plus a new reservation. Then `reserve_job` raises `Infeasible` for Stage B.
- That behaviour is correct, but it should not be a surprise.
- **Fix:** add one line to the decision record: "Stage B unevaluated (cap)" is a legitimate outcome, and a retry earlier in the study is preferred over Stage B, since K1 is the precondition.

### NB-3. Stage A's evaluation reservation (600 s) is smaller than Stage B's (780 s), but Stage A does strictly more work

**The work.**
- Stage A runs K1 with two projectors, head rows ×2, precision qualification, and two SMOKE reads (selected and step 0).
- Stage B skips K1 and the step-0 read.

**The cost of a timeout.**
- The watchdogs are wall-clock, and the v2 encode ran at 1.9× wall to active under thermal pacing.
- If Stage A hits its cooperative deadline after K1 passes, `evaluate` writes a `passed=False` receipt. It keeps `k1_rows`, but `verified_eval` refuses it (`:1068`).
- The K1 evidence is then unusable, and NB-2 means there is no budget to retry.

**Fix, either one:**
- **(a)** Swap the reservations: Stage A evaluation 780 s, Stage B evaluation 600 s. The total is unchanged.
- **(b)** Let `decide` accept a K1-only partial receipt for the K1 verdict alone, with `stage_b_authorised = false`.

**About the encode.** The DEV-only encode at 360 s wall looks adequate. The v2 Nomic DEV pass took about 75 s, and the Laya targets for DEV should take roughly half of v2's remaining approximately 320 s.

### NB-4. Infrastructure ratio (CLAUDE.md §2.7, reported rather than gated)

- The artifact is a single 1536 → 1024 affine trained for 128 steps.
- The custody, ledger and decision apparatus around it is about 1,900 lines (`r3_run.py`, `r3_data.py` and `test_round3.py`), and this is the fourth adversarial round.
- The repair-round cap was explicitly overridden by the owner. Even so, the right response to a clean round is to **run it now** and spend the next effort on the E2E-0 grader, not on a fifth review of this apparatus.

## Run design, budget and kill criteria (unchanged from round 3, re-checked)

- **Leakage:**
  - TRAIN only for the head and the precision roster. `precision_roster` excludes head-roster tasks (`:459-468`).
  - DEV v3 has 0 prior families, and the test passed.
  - The trainer never reads SMOKE.
- **Attribution:**
  - step-0 versus selected, for both K1 and K2 (`k1_attribution`, and `k2_attribution` +3);
  - joint versus independent in Stage B (≥ 2 at U=100, with a both-budget claim needing ≥ 2 at 2,048 tokens).
- **These arms isolate SGD and joint reading from the pipeline.** The WSP-only arm is the step-0 closed-form ridge init, scored in the same receipt.
- **Kill criteria:** sharp. K1's count, per-corpus, margin and strict top-1 bars, K2-absolute with all 22 controls at both budgets plus the bank-matched gates, and K3.
- **Budget:** each run ≤ 900 s, the study ≤ 3,600 s enforced at reservation, well inside the 4 GPU-h cap.

## Value

- **If K1 fails,** the result cleanly closes this recipe: a Layer-0 affine into frozen BF16 Laya.
- **If K1 passes,** the result says whether one-shot joint reading beats every free flat control (K2) and, with NB-1, whether it adds anything the loop's flat calls do not.
- **The most likely outcome is still K1 pass with joint ≈ independent** (the round-3 NB-B prediction). That would steer the reader toward hop-conditioned objectives over the late-chunked bank.

VERDICT: CLEAN
