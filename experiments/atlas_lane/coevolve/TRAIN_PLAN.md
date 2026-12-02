# Offline Joint Training Review Plan — Round 2 (V2 Redesign)

> **STATUS: PLAN & ZERO-SGD V2 PROTOTYPE ONLY — DO NOT TRAIN.**  
> Zero SGD steps, zero optimizer updates, and `0.0 GPU-h` have been spent (`astra/training/budget.json`: `0.0 / 14,400 s`; `A/training/LEDGER.md`: `0.0 GPU-h`). No GPU training run may launch until: (1) V2 WSP clears its frozen zero-SGD SMOKE, identity, and causal endpoint-intervention gates; (2) the full `dolphin_morgan` + `family_train_v2` audited fit dataset bundle and `family_dev_candidate_v2` independent selection adjudication are SHA-256 frozen; (3) Codex, Antigravity, Opus (and Droid when available) return clean Round 2 reviews with `TRAINING_READY: YES` bound to a sibling `.manifest.json` in `astra/dictator/`; and (4) launch occurs exclusively via `gpu_queue.py` `[train ...]` on the `main` worker with `astra/lm/baseline/EXCLUSIVE`.

---

## 1. Reconciled Data, Partition, Privacy, and Leakage Policy (`SOURCE_GROUP_MANIFEST.json`)

Every corpus family, source version, origin SHA-256, canonical title (edition-stripped), 8-word question/phrasing n-gram, 12-word span n-gram, Jaccard `>= 0.80` shingle, MuSiQue component subquestion family (`task_family`), and bidirectional supersession lineage is assigned to ONE partition in `SOURCE_GROUP_MANIFEST.json` and cryptographically verified via `supervision_v2.py:load_verified_manifest(path, expected_sha256)` **before** any record enters a fit or trainer (closing Codex #3 & Agy B5 TOCTOU and leakage blockers).

### 1.1 Default-Deny Outbound Privacy Boundary
Enforced fail-closed in `supervision_v2.py:assert_external_export_allowed()` before any cloud teacher (`atlas/interpret`) or external grader (`agy --model gemini-4-hydrogen-medium`) call:
- **Tier-1 Export-Eligible Allowlist (`external_judge_ok == True`):** `loong_paper`, `family_train_v2`, `family_dev_candidate_v2`, `dolphin_morgan`, `dolphin_riley`, `dolphin_alex`, `musique_dev_full`, `musique_eval80`, `code_lsr_experiments`, `rfc_http_cache`, and cleared public `irys/{datadog,servicenow}`.
- **Tier-2 Restricted Local-Only (`external_judge_ok == False`, ZERO cloud teacher or Hydrogen export ever):** `icici_full`, `icici_rehearsal`, `code_sutra_tools`, and private `irys/{animations,gemini_cli,latent_space,mapu}`. Restricted panels run 100% locally with deterministic exact-evidence / authorized local rubric scoring.

### 1.2 Concrete Non-SMOKE Partition Inventory (`nomic_isolated`, 768-d)

| Partition | Assigned Families (Disjoint) | Realized / Planned Eligible Inventory | Role |
|---|---|---|---|
| **WSP Fit (Zero-SGD)** | `loong_paper` (source-internal spans only, zero Loong questions) + `family_train_v2` | `12,120` Loong spans + **`51` independently audited MuSiQue TRAIN tasks** (`5,755` clean units after `filter_fit_worlds_against_eval` dropped `43` 12-gram boilerplate units; `0` overlaps on every axis; `283` verified hard distractors; real Nomic `search_query:` vectors). | Closed-form WSP V2 initialization (`run_wsp_v2.py`). |
| **Joint SGD Fit** | `loong_paper` + `family_train_v2` + `dolphin_morgan` (`atlas_v1/dolphin_morgan@21520b296de1`, `3,400` units) | `51` audited MuSiQue TRAIN + `130` reserved Dolphin Morgan tasks = **`181` non-SMOKE Nomic fit tasks** (`>= 60` floor) + `12,120` source-only self-supervised Loong spans. (Note: `dolphin_morgan` exact session-evidence audit pack is finalized & SHA-256 pinned before any SGD launch; legacy `atlas/learn/dataset.py` `pos_unit_ids` are **never imported**.) | Supervised relevance, directed binding, semantic terms, witness-conditioned authority, leakage-free masked recon, optional paired credit & authorized Tier-1 teacher KL. |
| **Model Selection** | `dolphin_riley` (`50` cluster-disjoint tasks, `atlas_v1/dolphin_riley@3504e19f9389`) + `family_dev_candidate_v2` (`96` MuSiQue dev tasks, strictly disjoint from `family_train_v2` & `musique_eval80`) | `146` selection tasks (`family_dev_candidate_v2` requires independent support adjudication before SGD selection). | Checkpoint selection & hyperparameter freeze prior to Fresh-Loop scoring. |
| **SMOKE Screen (Dev)** | `dolphin_alex` (24), `musique_eval80` (24), `icici_rehearsal` (24, local-only) | `72` adjudicated tasks (`182` obligations, `10` unresolved retained in denominator). Repeatedly inspected dev screen — **never** used in fit or selection. | Fast cheap kill screen (Checkpoint 2). |
| **Fresh-Loop Dev Eval** | **Tier-1 Public (`N >= 60`, `>= 3` families):** `musique_dev_full` (disjoint slice, `>= 20`), `code_lsr_experiments:dev` (`>= 15`), `irys/{datadog,servicenow}` (`>= 15`), `rfc_http_cache` (`11` pins/tasks), fresh cluster-disjoint `dolphin_riley` (`>= 15`). **Tier-2 Local-Only:** fresh `icici_full` (`20`) + `code_sutra_tools` (`10`). | `>= 76` Tier-1 public tasks + `30` Tier-2 local-only tasks, frozen before scoring and never inspected during selection. | Decisive end-to-end harness+Atlas loop promotion gate (Checkpoint 3). |

### 1.3 Supervision Integrity (Closing Codex #4 & Agy B3)
- **Exact span custody:** All training positives and negatives join strictly by `(pin, source_sha256, start_byte, end_byte, span_sha256)` via `supervision_v2.py` (`load_audited_musique_train_worlds` and `load_verified_run_receipts`), excluding abstentions and any row with `unsupported_claims` or `citation_issues`. Unseen/uncited rows stay masked (`False`).
- **Paired credit (`map_learning_credit.py`):** Handled exclusively through `supervision_v2.py:validate_paired_credit_pair()`, wrapping `A/derivations/map_learning_credit.py:paired_credit()` and the versioned `planner_only_v2` estimand contract (attesting planner exposure, map-free final writer `writer_region_ids == []`, exact opened-span digest, and candidate membership on the exact same ordered served slate).
- **Offline teacher KL (Tier-1 only):** `load_teacher_rows_v2()` enforces `assert_external_export_allowed`, pinned teacher model (`gemini-4-neon-low` / `gemini-4-hydrogen-medium`) and prompt digest, `>= 2` distinct known pointers per slate (rejecting 1-known no-op rows and JSON booleans), and logs exact `active_kl_examples`. Always compare against an identical `KL = off` ablation.

---

## 2. Differentiable Graph, Objectives, and Paired Controls (`joint_v2.py`, `train_v2.py`)

- **Forward parity & architecture:** `JointReaderV2` mirrors `model_v2.py` bit-for-bit at WSP initialization (verified `atol <= 2e-5` in `test_coevolve_v2.py`): centered identity projection `w_id`, 4 directed asymmetric relation operators `a_out[0..3]` / `a_in[0..3]`, asymmetric `r_query`, residual-need operator `(w_q2, w_sub)`, directed bilinear binding `m_bind[0..3]`, masked clipped relevance features (`clip(-5, 5)`), 1-layer cross-candidate Set-Relation Attention (`w_set_{q,k,v,o}`, pairwise edge + same-doc biases), calibrated bounded logit temperature `tau = exp(log_temp) in [0.02, 0.50]` (initialized at `0.07`), zero-collision semantic term projection `w_term` (identical normalized 3-vector features in fit and serve), and 6-dim witness-conditioned authority head `w_auth` / `b_auth`.
- **Validated loss (`joint_loss_v2`):** Enforces strict `torch.bool` masks, finite non-zero input vectors, disjoint positive/negative sets, exact nonnegative in-range integer `paired_credit` indices, and returns `LossBreakdown.has_signal`. `train_v2.py:run_step_batch()` skips `backward()`, `optimizer.step()`, and AdamW weight decay completely on any empty-signal batch, and aborts fail-closed on nonfinite loss or gradients.
- **Unified query representation:** Fit, SMOKE, and `LocalReaderV2.map()` use the same normalized Nomic `search_query:` representation (with multi-phrasing RRF fusion + mean-query context verified in `local_atlas_v2.py`).
- **Mandatory paired controls (identical fit data, seed, labels, budgets, and renderer):**
  1. `flat_dense` / `bm25` / `dense_bm25_union` / `dense_bm25_rrf` (distinct rows);
  2. `plain_directed_graph` (`R=I`, unlearned uniform edge transport, masked isolated units);
  3. `exact_key_join` (same lexical directed edges, zero latent bridges, unlearned transport);
  4. `pure_latent_transport` (zero lexical bridges, centered latent transport);
  5. `wrong_binding` (non-degenerate cross-doc edge + state derangement);
  6. `wsp_frozen` (zero SGD on exact same fit data — pair-matched WSP control);
  7. `r_only` (`train_v2.py --arm r_only`, updating only `r_query, w_q2, w_sub` with state frozen);
  8. `reader_only` (`train_v2.py --arm reader_only`, updating query/set/rank/term/authority heads with state frozen);
  9. `joint` (`train_v2.py --arm joint`, co-evolving latent state `w_id, a_out, a_in, m_bind` + local reader together);
  10. `equal_total_cost_search` and offline `cloud_atlas` (Tier-1 only) in Checkpoint 3, plus a 2×2 writer-visibility replay diagnostic (`planner-only` default vs `writer-visible`).

---

## 3. Budget, Queue Contract, and Shared `4.00 GPU-h` Cap Reconciliation (`train_v2.py`)

- **Shared `4.00 GPU-h` (`14,400 s`) lane cap reconciliation (closing Agy B11):**
  - `A/coevolve/` study sub-cap: **`<= 2.00 GPU-h` (`7,200 s` wall)** enforced in `train_v2.py:verify_launch_contract()`!
  - `A/atlas/interpret/` study sub-cap: **`<= 1.00 GPU-h` (`3,600 s` wall)** (subordinate to `A/coevolve/` per `A/atlas/interpret/TRAIN_PLAN.md` §1).
  - Unallocated reserve: **`1.00 GPU-h` (`3,600 s`)**.
  - Current settled + unsettled spend in `astra/training/budget.json` and `A/training/LEDGER.md`: **`0.0 / 14,400 s` (`0.00 GPU-h`)**.
- **Authoritative queue & clock contract (closing Codex #8 & Agy B11):**
  - **Wall clock charging:** `astra/tools/training_budget.py` supervises a monotonic **wall** deadline (`deadline_clock = "wall"`) and conservatively charges elapsed wall seconds against `14,400 s` while reporting thermal-adjusted active GPU seconds separately.
  - **Per-run ceiling:** `0 < seconds <= 3,600 s` (`<= 1.00 GPU-h` wall per attempt), enforced fail-closed in `train_v2.py`.
  - **First feasibility attempt:** **`seconds = 900` (`15 min` wall max)**, dynamic stop margin `STOP_MARGIN_S = 120 s` (clean checkpoint save + `ASTRA_TRAIN_RECEIPT` before `ASTRA_TRAIN_DEADLINE_UNIX`). Retries and failed attempts charge in full against both `7,200 s` (`coevolve`) and `14,400 s` (shared).
  - **Declared hardware caps:** Peak CUDA reserved VRAM **`<= 8.0 GiB`** (`gpu_guard`), host RAM admission **`<= 50 GB`** (`DEFAULT_RAM_GB = 16 GB` declared), self-only RAM hard guard **`57.5 GB`**, mandatory `thermal_guard.py` + `thermal_pace(target_c=82)` between batches, `main` worker under dated `aof` batch tag with **`astra/lm/baseline/EXCLUSIVE`** present, reviewed sibling `.manifest.json` in `astra/dictator/` (`closure = {trainer, data, eval, export}`, explicit `venv_triton/Scripts/python.exe` argv, positive integer `target_tokens`), and dual-ledger settlement in `astra/training/budget.json`, `astra/training/LEDGER.md`, and `A/training/LEDGER.md`.
  - **Optimizer settings (fixed, no unbudgeted sweep):** `AdamW(lr=2e-4, weight_decay=1e-2)`, global grad clip `1.0`, batch `8` tasks accumulated, seed `20261201`.

---

## 4. Staged Checkpoints and Tightened Kill Criteria (Closing Codex #7 & Agy B12)

**Universal stop rule:** Stop at the first failed checkpoint. Record negative results and exact denominators plainly.

### Checkpoint 1 — Data, Graph, Identity, and Offline Deployment Preflight (Zero SGD)
PASS requires ALL of:
1. SHA-256 verified `SOURCE_GROUP_MANIFEST.json` with `0` overlap across all leakage axes (`audit_fit_against_eval`);
2. `test_coevolve_v2.py` 100% pass (NumPy/Torch parity, nonzero reader-only gradient to latent state, empty-batch zero-decay check, fail-closed trainer preflight without CUDA, checkpoint resume, offline zero-network `LocalReaderV2` + `local_map_for_harness`, pin reload & withdrawal/restoration);
3. **`FIX_ROUND2.md` identity gate:** `z_out` and `z_in` achieve `self > wrong >= 80%` AND `self > corpus_mean >= 80%` on every corpus (without frozen `units @ query`);
4. **Fixed-focal causal endpoint intervention:** 8/8 checks pass (`left <-> right` nonzero, active RFC 9111 surfaced top-2, wrong swap demotes target, withdrawal forces `unresolved_verify` non-revival, restoration recovers exact, irrelevant edit has zero effect);
5. Deployed footprint `<= 4.00 GB` projected at `4.73M`-unit `icici_full` scale (`~3.35 GB` verified).

### Checkpoint 2 — Zero-SGD & Post-SGD SMOKE Kill Screen (72 Adjudicated Tasks)
SMOKE is an inspected dev kill screen (never standalone promotion proof). PASS requires ALL of:
1. `FIX_ROUND2.md` identity bar (`>= 80%`) holds on every corpus after any update;
2. Strictly more complete sets than BOTH `flat_dense` (`38/72`) and `dense_bm25_rrf` (`37/72`) at `U = 100`, AND `>=` best flat (`24/72` RRF) at `equal_tokens = 2,048` (strictly `>` for SGD promotion);
3. Pooled `hits@100 >= flat_dense` (`115/182`), AND `>=` best flat on `zero_overlap` and `icici_rehearsal` authority at `U = 100`;
4. Strictly beats `wrong_binding` AND beats or matches unprogrammed `plain_directed_graph`;
5. For SGD checkpoints specifically: `joint` strictly beats `wsp_frozen`, `r_only`, and `reader_only` on complete sets (or hits with zero complete-set regression) with zero increase in confident stale-authority errors.

### Checkpoint 3 — Decisive Fresh-Loop End-to-End Harness Gate (Unseen Fresh Families)
Run ONLY after Checkpoint 1 and Checkpoint 2 pass. Uses `local_map_for_harness()` in **planner-only orientation mode** (`writer_map = None`, metered outside the 2,048-token evidence cap, verified non-zero follow-up token headroom fixing Iteration 3's dead-budget prefix, verified `[M01]` arm-blinding strip before grading). Missing/failed/timeout episodes score `0` in exact denominators. Grade Tier-1 public answers blind in randomized order with `agy --model gemini-4-hydrogen-medium` (reference-free grounded rubric). Score Tier-2 restricted panels (`icici_full`, `code_sutra_tools`) strictly locally (zero cloud export).

**PASS requires ALL of (failing ANY clause kills promotion):**
1. **Tier-1 Public (`N >= 60` across `>= 3` unseen families) — Strictly beats `search_only` at BOTH fixed search budget AND equal total cost:**
   - Paired mean grounded delta `local_joint - search_only >= +0.30/10` with 95% task-clustered bootstrap CI lower bound `> 0`, AND no individual family regresses by `> 0.20/10`;
   - Paired mean grounded delta `local_joint - best_frozen_state_local (wsp_frozen / reader_only) > 0` with added decisive verified evidence;
   - Local-vs-cloud replacement margin: `local_joint - cloud_atlas >= -0.25/10` ONLY alongside a measured reduction in total serving cost (`$0.00` map LLM cost and lower wall latency); any local superiority claim requires a positive paired delta `> 0`.
2. **Exact Authority, Non-Revival & Domain Checks:**
   - `100%` pass (`0` new confident stale-authority assertions or withdrawal revivals) on all fresh RFC/lifecycle cases and frozen authority sentinels (`G4/G4a`);
   - Non-regression on DolphinBench official action checker and Code exact-span citation recall.
3. **Tier-2 Restricted Local-Only (`icici_full` + `code_sutra_tools`, `N >= 30`, 0 cloud export):**
   - Strictly more complete verified evidence sets than matched local `search_only` and `wsp_frozen` under equal caps, with `0` new confident stale-authority assertions on local rubric/exact checks.
4. **Full Cost & Attribution Disclosure:** Report per-family W–T–L, 95% CIs, unresolved denominators, acquisition vs delivered visibility vs writer synthesis, cold build/restart/revision costs, query encoding, ranking, rendering, source verification bytes, and total USD/wall-time/tokens.
