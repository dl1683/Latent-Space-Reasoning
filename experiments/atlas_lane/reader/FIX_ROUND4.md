# Atlas Reader fix round 4: blocker map

**Result first.**

- **Every round-3 blocker now has an executable fix and a CPU test:** Codex R3-1 to R3-8, Antigravity B1 to B4 and Opus B1. Codex's two non-blocking items N1 and N3 are covered too.
- **The six recurring blocker classes are closed in code, not prose:**
  1. **Complete flat-control gates.** K2 is checked against all 22 zero-SGD rows, including P10 Nomic late, at both budgets. The bars are **45/72** at U = 100 and **28/72** at 2,048 tokens.
  2. **DEV family leakage.** DEV was rebuilt under a prior-family screen. It now contains 0 prior families; v2 had 151/115/259.
  3. **The 3,600 s study cap at execution.** A locked study ledger holds a reservation for every GPU job.
  4. **Precision parity.** BF16 is the single scored path for both arms, qualified before any SMOKE read.
  5. **Promotion only of verified attempts.** Custody checks gate evaluation and the decision.
  6. **Custody and resume.** Protocol v3 has the S1 freeze as its parent, and resume is verified before loading.
- **Tests:** 40/40 round-3 CPU tests pass (previously 14), and 10/10 round-2 tests still pass.
- **Freezes:** protocol v3 and data v3 are frozen. The data freeze re-verified the whole chain on CPU: protocol, then the S1 freeze, then S0, the runtime, Laya, SMOKE and the labels.
- **Spend this round:** 0 GPU seconds, 0 training, 0 optimizer steps. 0 s were charged to the training ledger. Round-3 active GPU stays at **340.6 s**, and the live study ledger reads 340.6 s spent and 3,259.4 s remaining.
- **Not done (owner rule "reader round 4 review only, no training unless clean"):** the DEV-only zero-SGD encode is the first ledgered GPU job. The atlas, init, head audit and study v3 freeze follow it, all on CPU. They run only after this review is clean.

**Limits, stated plainly:**

- The GPU paths have not run under the new code:
  - `encode` (DEV-only),
  - `evaluate` (K1-first, precision qualification, step-0 K2),
  - `r3_qualify --study-job`.
- Their components are unit-tested on CPU (ledger, custody, K1/K2 logic, labels and controls). The end-to-end GPU path is not.
- `precision_qualification` and `load_laya_fp32` have no CPU test, because they need the real Laya weights on a GPU.

## Live freezes

| Freeze | SHA-256 | State |
|---|---|---|
| `R3_PROTOCOL_FREEZE_v3.json` | `0c71a06e6d1e8ea40f40b6f335b2680f0ad5887949a17bcef56aaedf38b17bc7` | live; parent `S1_D2_V4_R2_FREEZE.json` (`6b57d7ad…`) |
| `R3_DATA_FREEZE_v3.json` | `7df99e110944507ebfc598271073bd2fdd979bfbb51ea72ec12c3cbc5018cca5` | live; pins `r3_split_v3.json` (`6cd497b3…`), its audit, and the v2 split TRAIN was taken from |
| `R3_STUDY_FREEZE_v3.json` | none yet | after the DEV encode, atlas, init and head audit |
| v2 freezes (`5414f684…`, `3a071f69…`, `aab746f6…`) | unchanged bytes | superseded; they no longer verify against the edited r3 code, as expected |

The amendment is [R3_AMENDMENT_2.md](R3_AMENDMENT_2.md). `R3_PROTOCOL.md` and `R3_AMENDMENT_1.md` were not edited, and no round-2 file was edited: `reader.py`, `smoke.py`, `r2_contract.py`, `score_round2.py` and `round2_data.py` are byte-identical, so the S0 and S1 chains still verify.

## Blocker map

Tests are in `test_round3.py`. Line numbers refer to the files as written in this round.

### Complete flat controls (Opus B1, Codex R3-1, Antigravity B1)

| Item | Fix | Where | Test |
|---|---|---|---|
| K2 omits P10 Nomic late; no +3 at 2,048 tokens | `CONTROLS` holds 8 S1 rows plus 14 P10 rows. The U = 100 bar is max(45, best + 3). The 2,048-token bar is best + 3. The bank-matched family, authority and zero-overlap gates stay against `flat_dense`. Reach against late, paired results against every control, and rescues over the union of flat hits are reported. | `r3_run.py:66-75`, `:1023-1060` | `test_late_chunked_bank_is_a_control`; `test_bar_is_45_at_u100_and_28_at_2048_tokens` (42 fails; 45 with 27 at 2,048 fails; 45 with 28 passes); `test_old_31_still_fails_and_family_floor_holds` |
| P10 rows must share roster, labels, evaluator and budget convention | `load_controls` checks the P10 scores (`4b8ef3dc…`) and freeze (`8675c302…`). P10's pins of SMOKE, the three label files, `score_round2.py`, `smoke.py`, `reader.py` and `r2_contract.py` must equal the live files. Its Nomic isolated, BM25, union and RRF rows must equal S1 task for task. | `r3_run.py:907-936` | `test_p10_join_is_verified_against_s1` (real receipts: late is 42, best equal-token control is 25) |
| Rows zipped by position | `joined` aligns by task id and refuses roster drift. | `r3_run.py:954-968` | `test_rows_join_by_task_id_not_position` |
| Over-claim wording (Antigravity, citing sentinel 1146Z item 3) | Corrected in the amendment: +7/−3, p = .17, all ICICI, reverses at U = 20 and at 2,048 tokens. | `R3_AMENDMENT_2.md` §1 | — |

### DEV family leakage (Codex R3-2, Antigravity NB1)

| Item | Fix | Where | Test |
|---|---|---|---|
| DEV screened only against prior texts, questions and task ids | `PriorScreen` indexes round-2 TRAIN, the inspected round-2 DEV and the legacy WSP worlds (Dolphin Morgan/Riley and MuSiQue). It covers canonical families, near title aliases, origins, whole text, ≥ 8-word spans, prompts and hop families, and applies to both tasks and filler. | `r3_data.py:85-129`, `:144-160` | `test_prior_family_and_alias_are_screened` (exact match, `(rev 2)` and `[edition 3]` aliases, and a negative case) |
| Rebuilt DEV, TRAIN kept | `prepare_dev_v3` pre-claims every TRAIN paragraph, family, prompt and row, then rebuilds DEV. | `r3_data.py:307-343` | `test_live_v3_dev_has_no_prior_family` (every live v3 DEV paragraph) |
| `verify()` does not rebind tasks | `rebind_task` checks question, family, hop questions and answers, support flags, need paragraphs, memberships, answer units, and that distractors come from non-support paragraphs. Orphan units and distractor-outside-world cases are also checked. | `r3_data.py:350-370`, `:425-500` | All 1,647 v2 tasks and all v3 tasks rebind with 0 failures (CPU audit and the live `verify`). |
| Short exact repeats outside the audit | `short_repeats` reports them: 82 TRAIN↔DEV and 7 DEV↔prior, maximum 7 words, 0 at or above 8. | `r3_data.py:373-387` | the data freeze receipt |

**Measured.** The v3 screen flags **151/115/259** prior families in the v2 DEV worlds, covering 290/222/461 paragraphs. Codex found 149/106/225; the excess is near aliases. The v3 DEV worlds hold 5,011/5,363/20,389 units and 120/139/139 queries. Cross-world conflicts: 0.

### Head labels (Codex R3-3, Antigravity NB4)

| Item | Fix | Where | Test |
|---|---|---|---|
| Alias membership lost at de-duplication; mixed positives; negatives containing support aliases; answer mentions | `head_labels` maps memberships through canonical text, which makes them alias-aware. Policy, frozen in the amendment: positive over distractor. A negative must have every row clear of support and of answer mentions. Everything else is unknown and excluded. | `r3_data.py:390-422` | `test_alias_sentence_is_never_a_negative` (the same sentence in a support and a distractor paragraph); `test_answer_mention_outside_support_is_unknown` |
| Floors rechecked after alias handling and clustering | `head-audit` freezes a roster of the first 64 usable tasks per scale and fails below the floor. `head_rows` recomputes the labels and refuses any drift. | `r3_run.py:435-486`, `:634-652` | CPU preview: 192 tasks (64/64/64), 391 positive and 2,434 negative rows; v2 had 389 and 3,020. |

### K1 (Codex R3-4, Antigravity B3.4, Opus NB-A and NB-C)

| Item | Fix | Where | Test |
|---|---|---|---|
| A tie counts as a top-1 hit (a constant projector scores 96/96) | Strict finite margin, and the focal candidate must lead a unique roster. `k1_verdict` counts only margin > 0. | `r3_model.py:125-139`; `r3_run.py:971-984` | `test_constant_projector_is_not_a_top1_hit`; `test_k1_top1_counts_only_strict_margins` |
| Frozen roster not checked exactly | 96 unique keys, 32 per corpus. | `r3_run.py:623-631` | `test_frozen_k1_roster_is_exact` |
| A pass at step 0 is described as a repair | `k1_attribution` assigns one of `sgd_repair` (needs a paired gain ≥ +10/96 on both metrics), `zero_sgd_bridge`, `pass_without_material_sgd_gain` or `not_applicable_k1_failed`. | `r3_run.py:987-1007` | `test_sgd_repair_needs_a_paired_gain_over_step0` |
| A K1 miss is called a representation ceiling | `decide` records "Recipe closed" with the failed gates and the recipe's scope. A margin-only miss reads "identity repaired, margin bar not met". | `r3_run.py:1094-1099` | `test_k1_failure_closes_only_the_recipe` |

### Custody and decision (Codex R3-5, Antigravity B3.1, B3.3, B4.1, B4.2)

| Item | Fix | Where | Test |
|---|---|---|---|
| K2 is scored before K1 | `evaluate` runs custody first, then K1. On a K1 failure it writes a K1-only receipt and stops: no head fit and no labelled SMOKE read. | `r3_run.py:816-826` | — (GPU path) |
| Unpinned result; unverified step 0, metadata, exposure and settlement | `verified_training` requires: a result hash; a training-ledger row that is settled under the reviewed manifest (rc 0, `exposure_met`, not hard-stopped, tokens equal to target); a settled study job; the step count; K3; history {0, 32, 64, 96, 128}; every checkpoint hash and its metadata (arm, study, live backbone, schedule, step, DEV); a selection that replays the rule; and a recursively verified resume chain. | `r3_run.py:578-620` | `test_good_attempt_is_admitted`, `test_failed_exposure_is_rejected`, `test_wrong_checkpoint_metadata_is_rejected`, `test_edited_checkpoint_bytes_are_rejected` |
| `decide` trusts summaries and arbitrary paths, and can report K1 fail with `k2_passed = true` | Receipts are taken by path and sha256 from settled jobs. Summaries are recomputed from rows. The study chain is verified. Stage B authorisation is pinned to the joint evaluation's hash. An independent receipt without authorisation is refused. The final K2 requires K1, K2-absolute and a margin ≥ 2. Contradictory states raise. | `r3_run.py:1063-1133` | `test_changed_eval_rows_and_fp32_path_are_rejected`; `test_independent_receipt_without_authorisation_is_refused` (the reproduced contradiction) |
| Incomplete closure (SMOKE, labels, Laya, runtime, transitive modules, `r3_qualify`) | Protocol v3 pins all r3 code including `r3_qualify.py`, plus `s0_round2.py`, the bench, space, memory and queue/budget/thermal/guard modules, and the WSP, S1 and P10 files. Its parent is the S1 freeze, which transitively pins S0, SMOKE, labels, panels, banks, atlases, Laya weights and tokenizer, the interpreter and transformers. | `r3_run.py:54-62`, `:218-221` | The data v3 freeze verified this whole chain. |
| `freeze_study` does not check receipt lineage | Encode → data freeze, atlas → encode receipt hash, init and head audit → atlas hash, and the split pin. | `r3_run.py:489-516`, `:360-402` | — (runs at the study freeze) |

### Precision parity (Codex R3-6, Antigravity B3.5 and B3.2)

| Item | Fix | Where | Test |
|---|---|---|---|
| Arms can choose different precisions; FP32 computed over BF16-rounded weights; K1 always BF16; Stage B runs the joint K1 | BF16 is the single scored path, and the FP32 switch is removed. `precision_qualification` uses 12 TRAIN engineering tasks across all three scales. It compares against FP32 loaded directly from the FP16 safetensors, with the scored head and with precision-specific refit heads. Stability needs top-100 overlap ≥ 95 and identical needs at both budgets, otherwise the evaluation stops. `decide` rejects a non-BF16 path or an independent arm that is not matched. Stage B skips K1. | `r3_model.py:267-280`; `r3_run.py:687-721`, `:827-838`, `:1063-1077`, `:1113-1116` | `test_changed_eval_rows_and_fp32_path_are_rejected` (FP32 path); the qualification itself is not tested (GPU) |

### Study cap at execution (Codex R3-7, Antigravity B4.3)

| Item | Fix | Where | Test |
|---|---|---|---|
| Advisory substring count missed `r3_qualify` (295.0 vs 340.6 s); no check at execution | The study ledger charges settled r3 rows (active seconds, or wall when active is unknown) plus the full seconds of every outstanding reservation. Each GPU job (encode, qualify, train, evaluate) must own an open reservation of its kind, which caps its watchdog or deadline. `launch-manifest` reserves atomically and binds `--study-job` in the argv. The trainer requires the reservation to equal the queue seconds. Overflow raises `Infeasible`. | `r3_run.py:112-215`, `:251-262`, `:530-575`, `:788-796`; `r3_train.py:103-109`; `r3_qualify.py:30-32` | `test_legacy_rows_including_qualify_are_charged` (340.6); `test_reservations_are_charged_until_settled_and_cap_is_enforced`; `test_unknown_active_time_is_charged_as_wall` |
| Full conditional schedule over the cap (3,940.6) | Upper bounds: 340.6 + 360 (DEV encode) + 600 + 600 + 900 + 780 = **3,580.6 ≤ 3,600**. | `R3_AMENDMENT_2.md` §7 | the live ledger reads 340.6 spent and 3,259.4 remaining |
| Evaluation receipt not recoverable | Named by study job id; failure stubs are written on exceptions and on the watchdog. | `r3_run.py:791-796`, `:851-856` | — |

### Attribution (Codex R3-8, Opus NB-B and NB-F)

| Item | Fix | Where | Test |
|---|---|---|---|
| Step-0 usefulness never scored; joint margin only at U = 100 | Stage A also scores the step-0 pipeline on SMOKE with the same head recipe. Usefulness is labelled `training_attributable` only if selected − step 0 ≥ +3. A claim at both budgets also needs joint − independent ≥ 2 at 2,048 tokens. Paired gains and losses and rescues over the union of flat hits are exported. | `r3_run.py:842-847`, `:1100-1112`, `:1113-1127` | — (GPU path; the decide logic is covered by `Decision`) |
| SMOKE is development | Stated in the amendment (§8). | `R3_AMENDMENT_2.md` | — |

### Resume and training path (Antigravity B2, NB2, NB3)

| Item | Fix | Where | Test |
|---|---|---|---|
| Resume drops the resumed step and loads before hashing | `resume_state` hashes first, restores the history including the resumed step, re-verifies every prior checkpoint and records provenance. `launch-manifest` checks the resume's arm, study and cadence and adds the file to the closure. | `r3_train.py:248-265`, `:308-313`; `r3_run.py:545-552` | `test_resume_keeps_the_resumed_step_and_checks_hash_before_load` (selects 32, as it should; v2 picked 64; patched `torch.load` proves the hash check runs first) |
| Schedule dominated by the singleton-heavy 1,275 world (95/128 updates) | Scale-balanced 43/43/42, round-robin. | `r3_train.py:162-180` | `test_schedule_is_scale_balanced` |
| Pacing after the last step can strand the receipt | Pacing is skipped after step 128. | `r3_train.py:363` | — |

### Non-blocking items fixed

| Item | Fix | Where | Test |
|---|---|---|---|
| Codex N1, Antigravity B3.6: partner probe divides by sd = 0 | Falls back to flat order and records `degenerate`. | `r3_run.py:862-899` | `test_partner_probe_survives_constant_logits` |
| Antigravity B4.3: non-atomic `.npz` and no failure stubs | `publish_npz`; stubs in encode and evaluate; `thermal_pace(82)` between evaluation phases. | `r3_run.py:97-106` | — |
| Codex N3, Antigravity NB5: reachable-evidence ceiling | Still open. The α = 0.05 oracle-region ceiling has no receipt. | — | — |

## Interpreting outcomes (unchanged bars, new scoping)

- **K1 fails:** the tested recipe is closed and the failed gates are named. This is not a representation ceiling.
- **K1 passes, K2-absolute fails:** identity was repaired, but there is no task value over the best free flat control (late chunking included).
- **K1 and K2-absolute pass:** Stage B runs, pinned to the joint evaluation's hash. If joint − independent < 2, the likely cause is that the identity objective makes slots context-blind, as Opus NB-B predicted.

## Next steps (coordinator)

1. Review this round.
2. If the review is clean, run the DEV-only encode: `reserve --study-job r3v3-encode-1 --kind encode --seconds 360`, then queue `r3_run.py encode --data-sha 7df99e11… --study-job r3v3-encode-1`.
3. Then, all on CPU: `atlas`, `init` (expect the v2 init hash, because the TRAIN arrays are unchanged), `head-audit` and `freeze-study`.
4. Then `launch-manifest --seconds 600` for Stage A.
