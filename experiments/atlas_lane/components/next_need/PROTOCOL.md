# NEXT-NEED Component Evaluation Protocol (D2-v4 SMOKE, v1)

## 1. Claim, Expected Outcomes, and Decision Rules

**Motivation.** Probe P4 (`A/probes/ops/REPORT.md`) showed that once an intermediate need is known, plain dense retrieval finds 96% of missed MuSiQue groups and 57–84% of missed Dolphin groups in its top 20, whereas naive Gram-Schmidt residual ordering (`q - P_span(Z_read) q`) hurt every panel. The owner principle (`A/OWNER_IDEAS.md`) emphasizes multi-call loops (multiple interpretations + evidence-conditioned follow-ups) judged by loop value rather than single-shot recall alone.

**Component under test.** `next_needs(task, read_units) -> ranked follow-up queries` (`A/components/next_need/`), with three required families and their combinations:
- **(a) LLM-proposed follow-ups (`a1_llm_followup`, `a2_llm_followup_rrf`):** reads bounded opened excerpts (`<= 10` units at U=20 and 2,048 tokens; `<= 12` at U=50/100; `<= 450` chars/unit) and proposes ranked follow-up queries targeting bridging entities, missing facets, and authority/status checks.
- **(b) LATENT residual and extrapolation (`b0`–`b4`):** strictly numeric vector algebra over `task_vector` and opened `ReadUnit.vector` (zero text reads, zero LLM calls, zero training). Primary latent arm `b2_latent_bridge` emits separate ranked query vectors `[q, q_res, bridge(u_1), ..., bridge(u_4)]` where `q_res = norm(q - 0.5 <q, c> c)` (top-3 read centroid `c`) and `bridge(u_j) = norm(0.3 q_res + 0.7 z_{u_j})` for up to 4 cosine-deduplicated (`cos <= 0.92`) anchor units (in step 3, half the anchor slots prioritize newly opened step-2 units).
- **(c) Multiple interpretations (`c1_multi_interp_latent`, `c2_multi_interp_llm`):** task-only multi-angle query sets (4 fixed corpus-agnostic perspective steering vectors vs 4 Haiku-generated interpretations).
- **Hybrids (`h1_interp_plus_llm`, `h2_interp_plus_latent`, `h3_llm_plus_latent`):** matched 5-query-slot combinations of (a), (b), and (c).

**Primary pre-registered decision contrasts (development SMOKE D2-v4, 72 tasks, Round-2 audited sufficient-need scoring, primary budget `U = 20` opened unique units):**
1. **Latent adaptation gate (zero-LLM):** `b2_latent_bridge` (2-step `10+10`, isolated Nomic) vs `flat_dense` (1-shot `20`, isolated Nomic) AND vs `b2_shuffled_anchors` (same step-1 prefix, anchors taken from a deranged task on the same panel). Pass requires beating both `flat_dense` and `b2_shuffled_anchors` on pooled complete sets and needs found.
2. **LLM follow-up gate:** `a1_llm_followup` (2-step `10+10`, isolated Nomic) vs `flat_dense` (1-shot `20`) AND vs `c2_multi_interp_llm` (task-only, 1-shot `20`, no witnesses) AND vs `a1_shuffled_witness` (2-step `10+10` with deranged witnesses). Pass requires beating `flat_dense` and `a1_shuffled_witness` on pooled complete sets and needs found; comparing against `c2_multi_interp_llm` isolates witness-conditioned follow-up from task-only reformulation.
3. **Exploratory grid (reported separately, no multiplicity adjustment claimed):** 3-step loops (`7+7+6`, `17+17+16`, `34+33+33`), `U=50`, `U=100`, true token-budgeted `2,048` delivered tokens (`1-shot: 2048`, `2-step: 1024+1024`, `3-step: 683+683+682` with carryover and Round-2 stop-at-cap admission), `b0/b1/b2_anchor_only/b2_bridge_rrf_ablation/b2_step2_replay_3step/b3_orth_bridge/b4_dual_bank`, `c1` vs `c1_random_perspectives`, `a2_llm_followup_rrf`, `h1/h2/h3`, and descriptive `loong_paper` (8 tasks, P10 citation proxies).

## 2. Cheapest Direct Controls and Simplest Invalidating Confounds

- **Mandatory flat controls:** `flat_dense` (Nomic v1.5 isolated, verified to reproduce Round-2 S1 to the integer), `split_flat` (must equal `flat_dense` identically), `bm25`, `dense_bm25_rrf`, `flat_late` (P10), and `static_iso_late_interleave` (matched static dual-bank control for `b4_latent_dual_bank`).
- **Feedback-isolation controls:** `b2_anchor_only` (isolates residual `q_res`), `b2_shuffled_anchors` (isolates task-specific read feedback from extra scans), `b2_step2_replay_3step` (isolates step-3 adaptation from budget splitting), `c1_random_perspectives` (isolates semantic perspective vectors from random exploration), `c2_multi_interp_llm` (task-only no-witness control for `a1`), `a1_shuffled_witness` (deranged-witness control for `a1`).
- **Simplest invalidating confounds guarded in code:**
  1. *Suffix-credit leakage:* `OpenLedger` evaluates ONLY the exact unique opened units (zero padded suffix enters feedback or scoring). Each `(budget, steps)` trajectory runs independently.
  2. *Encoder drift:* Live GPU `nomic-embed-text-v1.5` query encoding is parity-checked against all 72 cached SMOKE task queries (`min_cos >= 0.998` required) before scoring any generated query.
  3. *Hidden text persistence:* All latent modes run with `text=None, source=None`, verified by Stage-0 unit test (`test_zero_text_purity_all_latent_modes`).
  4. *Row-order / tie-break bias:* Deterministic `sha256(unit_id)` tie-ranks verified by permutation-invariance test.

## 3. Data Provenance, Non-SMOKE Pilot Overlap Audit, and Scope Limits

- **Data:** Frozen D2-v4 development panels (`dolphin_alex`, `musique_eval80`, `icici_rehearsal` SMOKE 72 tasks + `loong_paper` 8 tasks). Zero access to any `confirm`, `holdout`, or `sealed` path (`schema.checked` enforced).
- **Non-SMOKE pilot overlap audit (recorded before freeze):** Prior to freezing, latent formulas (`alpha=0.5, eta=0.7`) were explored on the 240 non-SMOKE dev tasks (`64` MuSiQue, `176` Dolphin). Auditing source-object overlap against the 72 SMOKE tasks shows shared gold source documents/units: `dolphin_alex` 13/28 docs (13 units), `musique_eval80` 7/44 docs (7 units), `icici_rehearsal` 4/20 docs (3 units). No per-corpus or per-task parameters were fitted (zero training; two global scalars uniform across all corpora), and paired uncertainty is reported with both task bootstrap and **source-document-clustered bootstrap 95% CIs**.
- **Scope limits:** Development panels only; retrieval of verified sufficient evidence spans (not blind end-to-end answer grading, which E2E-0 owns). Zero SGD (`0` training tokens).
