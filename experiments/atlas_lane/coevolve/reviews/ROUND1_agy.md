# Adversarial Training Review — Round 1 (`agy`)

- **Target:** `experiments/atlas_lane/coevolve/` (`DESIGN.md`, `RESEARCH.md`, `PROTOCOL.md`, `FREEZE.json`, `TRAIN_PLAN.md`, `READY_FOR_REVIEW`, `REPORT.md`, `BOARD_CANDIDATES.json`, `__init__.py`, `model.py`, `run_wsp.py`, `local_atlas.py`, `supervision.py`, `joint.py`, `test_coevolve.py`) and external WSP artifacts (`C:/Users/devan/lsr_atlas_data/coevolve/smoke-0f3d52c7….json`, `wsp-0f3d52c7….npz`).
- **Reviewer:** `agy` (independent adversarial review; read-only source audit plus live forensic verification over the frozen WSP weights, SMOKE receipt, persisted `datasets/v2`, `precompute/MANIFEST.json`, and `training_budget`).
- **Date / Base State:** `2026-12-01` (`origin/research-review` at `2bc7b470`, after peer commits `809409ce` `ITER2_ADMISSION_AND_ATTRIBUTION_REVIEW.md`, `1a1f39e4` HotpotQA fixed-search pilot, `8d12892a`/`e8f378a2` `MAP_LEARNING_CREDIT.md` & `map_learning_credit.py`, `9addd02a` RFC authority diagnostic, `3b451a7` relation binding, `joint_corpus_v0`, `joint_prose_v1`, `joint_corpus_v1`, issue #6 through `2026-12-01T23:18Z`, Sutra `f2_hybrid_memory` & `f3_pretrained_codec`, `A/reader/FIX_ROUND2.md`, `A/atlas/learn/reviews/ROUND1_{codex,agy}.md`, `SENTINEL_20261201T2330Z.md`, and curated blackboard `42f4aec6` queried read-only via `bb_list`/`bb_search`/`bb_synthesis`).
- **Compute Spent on Review:** `0.0 GPU-h`, CPU-only read-only audit (`pytest experiments/atlas_lane/coevolve/test_coevolve.py`: `2 passed` in `3.33 s`, verifying only synthetic fixtures and catching none of the blockers below). Zero `confirm`, `holdout`, or `sealed` paths opened.

---

## Executive Verdict (Result First)

**`VERDICT: BLOCKED` — Do NOT approve or launch any SGD run for `A/coevolve/`. Keep this version stopped at WSP, correct `REPORT.md`'s mechanistic diagnosis of the WSP failure, and redesign the successor around cross-document bound endpoints and an actual local reader before requesting Round 2.**

### Headline Forensic Findings

1. **The WSP SMOKE result (`37/72` vs flat dense `38/72`; `108/182` vs `115/182` hits@100; `20/72` vs RRF `24/72` at 2,048 tokens) reproduces byte-for-byte — AND its failure was caused by an inverted-sign objective bug, not just weak adjacency:**
   - In `fit_wsp()` (`model.py:124-143`), choosing the hard negative as `argmax_{other doc}(units[anchor] @ units.T)` produces negatives that strictly beat the same-document adjacent positives on **`76.2%` (`related @ q`), `81.3%` (`related @ projected`), and `93.8%` (`units @ projected`)** of the `4,096` fit contrasts.
   - Consequently, `fit_within_task_ridge` learned **ALL THREE RANK WEIGHTS STRICTLY NEGATIVE**: `weights.rank = [-0.03054, -0.07304, -0.20291]` — actively **subtracting** relevance from query-matching units and neighbors.
   - Combined with unclipped z-scoring (`model.py:93` omits `wsp.py:479`'s `clip(-5, 5)`) on isolated single-unit documents (`related == 0` → `z = [-8.20, -10.36]`), every isolated unit received a free `+1.007` boost to `extra` (`+0.13–0.14` after `0.15*tanh`), multiplying isolated units in MuSiQue top-100 by **`5.09×` (`148 → 753`)** and directly causing **both** MuSiQue losses (`2hop__175175_347233`: `87 → 113`; `2hop__832795_350510`: `74 → 146`).
   - That inverted sign is also the ONLY reason `wrong_binding` beat `local_wsp` (`38/72`, `113/182` hits vs `37/72`, `108/182` hits). Setting `rank = [+1, 0, 0]` as a diagnostic drops `wrong_binding` to `108` hits while lifting `local_wsp` to `40/72` (`126` hits) — **yet `plain_adjacency` (`39/72`, `124` hits) captures nearly 100% of that lift with zero learning**, exposing the deeper architectural ceiling below.
2. **Even with SGD, this graph CANNOT make the latent state beat frozen dense across corpora or make the reader rival the cloud reader:**
   - `state.related = normalize(0.5*(u_{i-1} + u_{i+1}) @ A)` (`model.py:31-46, 82-83`) is a **1-hop same-document linear neighbor smoother**, NOT a corpus-level latent state. On `dolphin_alex`, **`5,011/5,011` (`100.0%`)** of units are single-unit documents (`related == 0` identically); on `musique_eval80`, 1-hop same-document edges cannot bridge cross-document multi-hop chains (`13/24` flat even with `[1,0,0]`); `weights.state` barely moved from identity (`||A - I||_F / ||I||_F = 3.43%`, `cos(norm(ctx), encode(ctx)) = 0.9975–0.9983`); every unit is scored independently (zero cross-unit interaction); the entire learned residual is hard-capped at `±0.15 * tanh(...)`; and linear float32 storage explodes to **`29.08 GB`** on `icici_full` (`4,732,633` units, `110×` raw corpus size, `7.3×` over the 4 GB deployed cap).
   - `LocalReader.map()` (`local_atlas.py:114-134`) outputs only 6 un-deduplicated unit pointer URIs, up to 8 hashed rare unigrams, and hardcoded `"uncertain, verify"` — completely incompatible with `e2e0/iteration3.py` / `Atlas.map_many()` and incapable of cross-document synthesis, conflict/supersession reasoning, or replacing the cloud interpreter.
3. **The identity-loss lesson from `A/reader/FIX_ROUND2.md` is violated, not solved:**
   - Running `FIX_ROUND2.md` Amendment 1 §3–4's exact CPU identity test on `state.related`: on `icici_rehearsal` (`20,391` units), `med cos(related, corpus_mean) = 0.8610 > med cos(related, self) = 0.6846` (`self > mean` = **`5.4%`**), and **`self > wrong = 66.0%` — FAILING the `>= 80%` identity bar**. `coevolve` merely hides contextual identity collapse behind the frozen `1.0 * (units @ query)` bypass.
4. **All four `joint.py` auxiliary losses are mathematically broken, carryover leakage/label blockers from `atlas/learn/reviews/ROUND1_{codex,agy}.md` remain open, zero eligible Nomic fit data exists (`0` non-SMOKE tasks in `datasets/v2`), zero executable trainer/queue code exists, and kill criteria allow tying `search_only` at unequal cost.**

### Issue Summary Table

| ID | Axis | Severity | One-Line Summary |
|---|---|---|---|
| **B1** | Objective / WSP | **BLOCKING** | `fit_wsp` `argmax` hard negatives invert all 3 `weights.rank` entries (`[-0.031, -0.073, -0.203]`); unclipped z-scores flood MuSiQue top-100 with `5.09×` isolated units (`148→753`). |
| **B2** | Objective / Nomic | **BLOCKING** | Asymmetric Nomic query-vs-doc cone mismatch (`cos(mu_doc, mu_q) = 0.789` on ICICI); `projector`/`rank` fit on `doc→doc` pseudo-queries shift real queries `-2` to `-3` SDs. |
| **B3** | Labels (Carryover) | **BLOCKING** | `supervision.py:38-59` imports poisoned `pos_unit_ids` from `atlas/learn/dataset.py` (`87.7%` non-gold ICICI abstention headers, fail-open citations, zero `map_learning_credit.py` wiring). |
| **B4** | Objective (`joint.py`) | **BLOCKING** | Untempered KL on `±0.15`-capped cosines (hard floor `2.713 nats` on 20-slate), paired-credit scale mismatch, MSE→BCE step-0 explosion (`0.720`) on 256-bucket SHA-256 hash collisions (`27–62` terms/bucket), and 3-scalar blind `authority` head. |
| **B5** | Leakage & Privacy | **BLOCKING** | `supervision.py` omits `family_audit`, 8-word/paraphrase/shingle/supersession checks, pinned `manifest.json` SHA-256 (TOCTOU), and `external_judge_ok=False` ICICI privacy guard; `0` non-SMOKE Nomic fit tasks exist; no frozen `SOURCE_GROUP_MANIFEST.json`. |
| **B6** | Architecture / Latent State | **BLOCKING** | 1-hop same-doc linear smoother is `100%` zero on `dolphin_alex` (`5,011/5,011` isolated), cannot bridge cross-doc hops (MuSiQue/ICICI/RFC), caps learned lift at `±0.15`, has zero cross-unit interaction, and blows up to `29.08 GB` (`icici_full`). |
| **B7** | Architecture / Reader | **BLOCKING** | `LocalReader.map()` has zero synthesis/authority/gap reasoning, zero doc deduplication, zero harness integration with `e2e0/iteration3.py`, and dumps raw corpus tokens into plaintext `snapshot.json` (latent-rule scaffolding tension). |
| **B8** | Identity Loss | **BLOCKING** | `state.related` fails `A/reader/FIX_ROUND2.md`'s `>= 80%` identity bar on ICICI (`self > wrong = 66.0%`, `self > mean = 5.4%`, `med cos(rel, mean) = 0.8610`), hidden only behind frozen `units @ query`. |
| **B9** | Controls | **BLOCKING** | `plain_adjacency` inherits poisoned `weights.rank`/`weights.query` (`run_wsp.py:178`); `wrong_binding` is a zero-matrix no-op on Dolphin and inverted by negative `rank`; missing executable reader-only/joint/pair-matched-WSP/equal-cost/flat-orientation controls; train/SMOKE/serve query-fusion mismatch. |
| **B10** | Code & Missing Trainer | **BLOCKING** | No trainer executable, checkpoint export/load, or queue manifest exists; verified bugs in `model.py`, `joint.py`, `supervision.py`, and `local_atlas.py` (NaN `scale=0` silent `lexsort`, `teacher_rows` crashes, negative `paired_credit` index, zero-grad AdamW decay, bare `doc_id` open hazard, missing `fsync`). |
| **B11** | Budget & Governance | **BLOCKING** | No integration with `astra/tools/training_budget.py`, `astra/training/budget.json` (`0.0/14,400 s` live), `gpu_queue.py` `[train ...]`, `ASTRA_TRAIN_*`, `EXCLUSIVE`, or `A/training/LEDGER.md`; uncoordinated against `atlas/interpret` (`1.0 GPU-h`); wall-vs-active charging conflation; undeclared VRAM/RAM peaks. |
| **B12** | Kill Criteria | **BLOCKING** | SMOKE gate omits `equal_tokens = 2,048`, `FIX_ROUND2.md` identity bar, and `hits@100`; Fresh Loop gate allows tying `search_only` (`>= 0`) and losing to `cloud` (`>= -0.5`) at unequal total cost, with no `N`/CI/per-family floor, no `[M01]` blinding, no authority/non-revival or Dolphin/Code exact gates, and undefined private-corpus bars. |
| **NB1–NB4** | Non-Blocking | **NON-BLOCKING** | Peer portability (`run_wsp.py:30` `cpu_lock`), `REPORT.md`/`BOARD_CANDIDATES.json` diagnosis correction, minimal synthetic `test_coevolve.py`, `TOKEN` regex splitting regulatory IDs (`RBI/2025-26/42`). |

---

## Axis 1 — WSP Forensic Audit, Labels & Objective Correctness

### [BLOCKING] B1 — `fit_wsp` hard-negative selection strictly inverts all 3 `weights.rank` parameters, causing the SMOKE regression and flooding MuSiQue with isolated units (`model.py:93, 121-143`; `run_wsp.py:168`)

- **Empirical Verification (`wsp-0f3d52c7….npz`, `smoke-0f3d52c7….json`, SHA-256 verified against `FREEZE.json` `0f3d52c7…`):**
  - Re-running the exact contrast loop from `model.py:122-140` over `loong_paper` (`12,120` units, `24` papers, `4,096` contrasts = `8,161` positive rows + `4,096` negative rows):
    - Positive feature means (`anchor ± 1`, masked 2-hop peer context): `[0.6672, 0.7145, 0.7050]`.
    - Negative feature means (`argmax_{other doc}(units[anchor] @ units.T)`): `[0.7119, 0.7657, 0.8475]`.
    - Because the negative is specifically maximized for cosine similarity across all 23 other papers while the positive is merely an adjacent chunk whose masked peer is 2 hops away, **the negative strictly exceeds the positive on `76.2%` (`f0 = related @ q`), `81.3%` (`f1 = related @ projected`), and `93.8%` (`f2 = units @ projected`) of contrasts**.
  - `fit_within_task_ridge` (`model.py:143`) therefore learns **strictly negative weights on all three features**:
    - `weights.rank = [-0.03054, -0.07304, -0.20291]`
    - `weights.mean = [0.68217, 0.73166, 0.75264]`
    - `weights.scale = [0.08318, 0.07062, 0.10163]`
  - **Compounding bug (`model.py:93` & `joint.py:29` vs `atlas/learn/wsp.py:479`):** `fit_within_task_ridge` standardizes features via `_standardize_apply`, which clips `Z` to `[-5.0, 5.0]`. Both `model.py:93` and `joint.py:29` **omit clipping**. For any isolated single-unit document (`adjacent == [-1, -1]` → `related == 0`), `features[:, :2] == 0`, producing `z = [-8.20, -10.36]`. Multiplied by negative `weights.rank[:2]`, every isolated unit receives an unearned **`+1.007` boost to `extra`** (`+0.13` to `+0.14` after `0.15 * tanh`, nearly saturating the `+0.15` ceiling!).
  - **Measured impact on SMOKE:**
    - On `musique_eval80` (`222/5,374` = `4.1%` isolated units), isolated units in top-100 across the 24 tasks surged **`5.09×` (`148 → 753`)**.
    - On **both** MuSiQue losses vs `flat_dense`:
      - `2hop__175175_347233`: isolated units in top-100 jumped `1 → 20`, knocking `"Fort Mitchell is in Kenton County"` from rank **`87 → 113`**.
      - `2hop__832795_350510`: isolated units in top-100 jumped `10 → 41`, knocking `"Jackie Jackson was a member of The Jackson 5"` from rank **`74 → 146`**.
    - Pooled obligations hit@100 fell from **`115/182`** (`flat_dense`) to **`108/182`** (`local_wsp`, `-7`; `plain_adjacency` fell `-10` to `105/182`), while `wrong_binding` won **`38/72` (`113/182` hits, `7` zero-overlap)** ONLY because scrambling `related` lowered `related @ q`, which negative `weights.rank` rewarded.
    - Diagnostic sign-flip check on the same frozen SMOKE arrays (diagnostic only — SMOKE is inspected dev): setting `rank = [+1, 0, 0]` immediately flips the ordering to `local_wsp = 40/72 (126 hits, 7 zov, 23 auth)`, `plain_adjacency = 39/72 (124 hits, 7 zov, 22 auth)`, and `wrong_binding = 38/72 (108 hits, 6 zov, 17 auth)`.
- **Exact Fix:** (a) Never sample `argmax` cross-document units as negatives against 1-hop adjacency; mine negatives matched to actual task/query distributions (or same-difficulty non-supporting spans from adjudicated cross-document pairs) and assert non-negative sanity diagnostics on fit contrast margins before accepting a WSP fit; (b) explicitly mask isolated units (`has_context = (adjacent >= 0).any(axis=1)`) so `extra = 0` on zero-context features (never subtracting `weights.mean` from a missing-context `0.0`); (c) align clipping identically across `wsp.py`, `model.py:93`, and `joint.py:29`.

### [BLOCKING] B2 — Asymmetric Nomic query-vs-document cone mismatch (`model.py:118, 138`)

- **Evidence:** `nomic-embed-text-v1.5` uses asymmetric `search_query:` vs `search_document:` prefixes. Yet `fit_wsp()` fits `projector` (`model.py:118`, `units[anchors] → unit_norm(context[anchors])`) and `rank` (`model.py:138`, using `units[anchor]` as pseudo-query) exclusively on **document-to-document** pairs, then applies them to **query** vectors at test time (`model.py:91-92`).
- **Measured cone shift on SMOKE:**
  - `icici_rehearsal`: `cos(mean_doc, mean_query) = 0.7889`, `mean(doc @ doc) = 0.5904` vs `mean(q @ doc) = 0.4638`; real-query feature means `[0.530, 0.595, 0.526]` sit `-1.8` to `-2.2` SDs below fit `mean = [0.682, 0.732, 0.753]`.
  - `musique_eval80`: `cos(mean_doc, mean_query) = 0.8776`, `mean(doc @ doc) = 0.5106` vs `mean(q @ doc) = 0.4410`; real-query feature means `[0.441, 0.489, 0.483]` sit `-2.6` to `-3.4` SDs below fit `mean`.
  - `dolphin_alex`: `mean(q @ doc) = 0.5871`; real-query feature means `[0.000, 0.000, 0.612]` (z-scores `[-8.20, -10.36, -1.38]`).
  - This directly repeats the `98.5%` symmetric passage→passage mismatch that blocked `atlas/learn` Arm 2(b)/(c) (`A/atlas/learn/reviews/ROUND1_agy.md` §7.2).
- **Exact Fix:** Fit query-side projections and feature standardization exclusively on **asymmetric `search_query:` → evidence-unit** pairs (real development tasks or synthetic query-prefixed questions generated from source-only spans, never raw `search_document:` vectors posing as queries), and verify query-vs-doc feature alignment before freezing `mean`/`scale`.

### [BLOCKING] B3 — Carryover blocker: `supervision.py:38-59` imports broken citation-derived labels from `atlas/learn/dataset.py` with zero exact-evidence or `map_learning_credit.py` verification

- **Evidence:**
  - `TRAIN_PLAN.md:11` claims: *"High-grade citations are weak positive proposals and are checked against exact span evidence before use... Causal grade deltas require the exact paired-swap exposure receipt from `map_learning_credit.py`."*
  - Actual code in `supervision.py:38-59`: `loop_examples()` calls `load_dataset(dataset_dir)` (`atlas/learn/dataset.py:1065`) and directly yields `task["pos_unit_ids"]` with **zero** span-evidence adjudication, **zero** arm filtering (mixes blind `search` and Iteration-1 episodes where the writer never saw the map), **zero** non-abstention filtering, and **zero** `map_learning_credit.py` import or adapter anywhere in `A/coevolve/`.
  - Per `A/atlas/learn/reviews/ROUND1_agy.md` §2.1–2.4 & `ROUND1_codex.md` §1: in `atlas/learn/dataset.py`, **`87.7%` (`93/106`)** of ICICI Iteration-1 `pos_doc_ids` and **`86.8%` (`105/121`)** of Iteration-2 high-grade citations are **non-gold** (well-scoped abstentions citing irrelevant headers score `9–10/10`), `_parse_grade()` fails open on missing `citations_check_out` and ignores `unsupported_claims`/`citation_issues`, `resolve_unit_and_region()` falls back to primary-region/midpoint spans, and Dolphin/Code/Irys Iteration-2 panels fail ingestion (`0/62`, `0/232`, `20/20` dropped).
- **Exact Fix:** Do NOT import `dataset.py`'s `pos_unit_ids` for training. Build a dedicated audited supervision loader that (a) requires independently adjudicated exact sufficient span sets (or official checker / exact-span pass) excluding abstentions and `unsupported_claims`/`citation_issues`, (b) verifies exact `(doc_id, version, start_byte, end_byte, span_sha256)` against the active pin, and (c) wraps `A/derivations/map_learning_credit.py:paired_credit()` directly for any grade-delta term (rejecting any unauthenticated or unmatched exposure receipt).

### [BLOCKING] B4 — All four auxiliary objectives in `joint.py` (`joint.py:24-74`) and `model.py` (`model.py:13, 49-61, 102, 144-150`) are mathematically broken

1. **Untempered KL vs `±0.15`-capped cosine logits (`joint.py:30, 63-64`):**
   - `rank = units @ query + 0.15 * torch.tanh(features @ self.rank)` produces cosine-scale scores whose entire trainable half-width is `0.15`.
   - `joint_loss` applies `F.kl_div(F.log_softmax(rank[teacher_known], dim=0), known / known.sum(), reduction="sum")` at **temperature `tau = 1.0`**.
   - Verified empirically on a 20-item ICICI slate with 1 sharp teacher target (`p = 1.0`): step-0 KL is **`2.9454`** (nearly identical to uniform `ln(20) = 2.9957`), and **even at infinite `tanh` saturation** (`+0.15` on target, `-0.15` on all 19 others, equal base cosine), `max p_target = e^0.30 / (e^0.30 + 19) = 6.63%`, giving an **irreducible KL floor of `2.7131 nats`**. The `0.15 * KL` term (`~0.44`) permanently saturates `tanh` (`sech^2 → 0`) and kills gradients to `self.state` and `self.query`.
2. **Paired-credit scale mismatch (`joint.py:73`):**
   - `F.smooth_l1_loss(rank[a] - rank[b], rank.new_tensor(delta))` regresses a cosine difference (whose learned contribution cannot exceed `±0.30`) directly against normalized grade deltas `delta in [-1, 1]` (e.g., `delta = 0.5–1.0`), again saturating `tanh`.
3. **Term head MSE→BCE + 3-vector norm explosion + 256-bucket SHA-256 collision catastrophe (`model.py:13, 49-61, 102, 144-150`; `joint.py:31, 53-55`):**
   - `fit_wsp` fits `weights.term` by MSE to `{0, 1}` on **one** unit vector `x` (`||x|| = 1`), so `x @ term ≈ [0, 1]` (near `0` for negatives). At forward/serve time, both `model.py:102` and `joint.py:31` feed **three summed unit vectors** `(projected + units + related) @ term` (norm up to `3×`), then `joint.py:54` feeds those MSE-scale numbers into `binary_cross_entropy_with_logits`! Measured on ICICI at step 0: logits have `mean = +0.0549` on a `1.78%` positive rate, producing **`BCE = 0.7201`** (`0.25× = 0.1800`), blasting step-0 gradients into `self.state` and `self.query`.
   - Worse, `TERM_DIM = 256` with `sha256(term) % 256` collides **`13,404` unique Dolphin terms (`52.4`/bucket, max `72`), `15,795` unique MuSiQue terms (`61.7`/bucket, max `86`), and `6,976` unique ICICI terms (`27.2`/bucket, max `47`)** into 256 hash slots. Hash-bucket weights fitted on Loong paper rare tokens have **zero semantic transfer** to unseen vocabularies.
   - And `terms_for_spans()` (`model.py:56`) selects the **8 rarest tokens** per span (`key=lambda term: (frequencies[term], term)`), emitting noise such as `'jun'`, `'side'`, `'uses'`, `'carried'`, `'doing'`, `'cause'`, `'insist'` (verified in `smoke-0f3d52c7….json`).
4. **Authority head information impossibility (`joint.py:32, 56-58`; `model.py:152`):**
   - `authority = features @ self.authority` (`shape = (3, 3)`, **no bias term**, initialized to all zeros) attempts to classify `{current, obsolete, unknown}` using **ONLY three query-span cosine similarities** of one unit in isolation. Two identical regulatory clauses — one operative, one superseded by a newer circular — can have identical query cosines. Backpropagating authority cross-entropy through `features` forces `state` and `query` to distort relevance cosines to encode document status.
- **Exact Fix:** (a) Apply a calibrated logit temperature (e.g. learned/fixed `tau ≈ 0.05–0.10`, or temperature-scaled listwise loss) AND remove the `0.15 * tanh` bottleneck (or use a calibrated residual with proper scale matching for both KL and paired credit); (b) delete `TERM_DIM = 256` SHA-256 hashing entirely — score candidate terms via semantic embedding alignment (projected query/state dot product with encoder term embeddings or exact lexical-bridge statistics, zero hash collisions) and filter out low-IDF/stop/artifact tokens properly; (c) delete `features @ self.authority` — any authority head must ingest explicit cross-document version/edition/supersession witness relations and date/status features, never 3 query-cosine scalars.

---

## Axis 2 — Leakage & Privacy Audit (Carryover Blockers from `atlas/learn`)

### [BLOCKING] B5 — `supervision.py` and `TRAIN_PLAN.md` fail to close the leakage, TOCTOU, data-availability, and privacy blockers from `A/atlas/learn/reviews/ROUND1_{codex,agy}.md`

- **Verified WSP SMOKE Audit (`run_wsp.py:55-77`):** `smoke-0f3d52c7….json` records `0` exact version, origin, prompt, snippet (`>= 8` words), and 12-gram overlaps between `loong_paper` and all three SMOKE corpora (`dolphin_alex`, `musique_eval80`, `icici_rehearsal`). However, SMOKE itself is a repeatedly inspected dev panel (`REPORT.md:23`), and `family_audit` misses short `< 8`-word snippets and normalized paraphrases.
- **Blocking SGD Leakage & Data Defects (`supervision.py:26-88`; `TRAIN_PLAN.md:10-15`):**
  1. **Zero eligible Nomic fit data exists:** Inspecting `C:/Users/devan/lsr_atlas_data/atlas_learn/datasets/v1` and `v2` confirms ONLY **4** `nomic_isolated` supervised tasks exist (`dolphin/alex/015`, `dolphin/alex/032`, `musique/2hop__776377_857193`, `musique/2hop__647996_551681`) — **`100%` (4/4) belong to SMOKE families**, leaving **`0` eligible fit tasks** (`TRAIN_PLAN.md:10` acknowledges this as unbuilt).
  2. **Weak leakage checks in `supervision.py:26-60`:** `loop_examples()` checks ONLY exact `question_sig` (`L49`), `corpus_family in fit` (`L46`), and `atlas.pin not in evaluation_pins` (`L36`). It NEVER invokes `family_audit()`, NEVER checks 8-word n-gram overlap (missing `icici/q06` ↔ `icici/q07` and paraphrases), NEVER checks `phrasings`, NEVER checks source/origin SHA-256 or 12-word shingles across corpora (missing `code_lsr_experiments` vs `lsr_exp:dev` prefix-stripped duplicates from `ROUND1_agy.md` §1.1), NEVER checks bidirectional supersession chains across pins (`ROUND1_agy.md` §1.3), and accepts an empty `evaluation_task_signatures` set silently.
  3. **Unpinned dataset manifest (TOCTOU, carryover `ROUND1_codex.md` #3):** `supervision.py:38` calls `load_dataset(dataset_dir)` (`dataset.py:1065-1078`), which verifies `dataset_tasks.json` and `dataset_arrays.npz` against whatever mutable `manifest.json` currently sits in `dataset_dir`, NEVER against a pre-approved freeze SHA-256.
  4. **Missing privacy enforcement (`external_judge_ok = False`, carryover `ROUND1_agy.md` §4.6 & `ROUND1_codex.md` #9):** Neither `supervision.py:62-88` (`teacher_rows`) nor `TRAIN_PLAN.md:12, 27` enforces a default-deny `external_judge_ok` guard blocking cloud teacher generation (`atlas/interpret`) or Hydrogen grading on restricted panels (`icici_*`, private `irys`, private `code`).
  5. **No frozen `SOURCE_GROUP_MANIFEST.json` or teacher-export producer:** `TRAIN_PLAN.md:10-15` describes future fit, selection, and final development splits abstractly with zero concrete corpus names, task counts, or overlap receipts, and no script anywhere in `experiments/atlas_lane/` produces the `scope="offline_fit"` / `pointer_weights` JSONL schema expected by `supervision.py:72-87`.
- **Exact Fix:** Before Round 2 review, build and SHA-256-freeze a unified `SOURCE_GROUP_MANIFEST.json` (matching `A/atlas/interpret/TRAIN_PLAN.md` §3.1–3.2) assigning whole corpus families, canonical document/origin SHA-256s, supersession lineages, 12-word shingles, and 8-word question/phrasing n-grams to strictly disjoint Fit / Selection / Fresh-Loop partitions; pass an approved `expected_manifest_sha256` into `loop_examples()`; enforce default-deny `external_judge_ok` checks on all cloud teacher/grader pipelines; and build + audit the non-SMOKE `nomic_isolated` fit & teacher datasets before requesting GPU admission.

---

## Axis 3 — Can Joint Training Beat Frozen Dense and the Cloud Reader?

### [BLOCKING] B6 — Structural ceiling: this latent state (`state.related`) CANNOT outperform frozen dense across corpora and blows up memory at scale (`DESIGN.md:3, 7, 15`; `model.py:31-46, 82-94`; `joint.py:24-33`; `local_atlas.py:63-86`)

Five independent mathematical and empirical limits block this graph from beating frozen dense even with unlimited SGD:

1. **100% dead channel on single-unit corpora (`dolphin_alex`):** `neighbors()` (`model.py:31-39`) links spans only within the same `document_id`. On `dolphin_alex`, **`5,011 / 5,011` (`100.0%`)** of units have distinct `document_id`s → `adjacent = [-1, -1]` → `contextual_inputs = 0` → **`state.related == 0` identically for every unit**. No amount of SGD on `A` (`self.state`) can ever produce a non-zero latent state on Dolphin or any single-chunk-per-document corpus.
2. **Zero cross-document structure (`musique_eval80`, ICICI, RFC):** Multi-hop QA (MuSiQue) and regulatory supersession (`RFC 7234 → 9111`, ICICI circulars) require **cross-document** links. Because `state.related` sees ONLY 1-hop same-document neighbors `u_{i-1}, u_{i+1}`, even fixing the inverted sign to `[+1, 0, 0]` leaves `musique_eval80` completely flat at **`13/24` (`35` hits)** — identical to `flat_dense`.
3. **Near-identity state projection (`A ≈ I`) & zero cross-unit reader interaction:** In `wsp-0f3d52c7….npz`, `||state - I||_F / ||I||_F = 0.9512 / 27.71 = 3.43%`, giving `cos(norm(ctx), encode(ctx)) = 0.9983` median on MuSiQue and `0.9975` on ICICI. Even after fixing the sign to `[+1, 0, 0]`, zero-learning `plain_adjacency` (`39/72`, `124` hits) reproduces nearly all of `local_wsp` (`40/72`, `126` hits) on ICICI. Meanwhile, `JointReader.forward()` (`joint.py:24-33`) scores every unit **completely independently** — no attention, no comparison across conflicting spans, no global corpus state.
4. **Hard `±0.15 * tanh(...)` clamp around frozen `units @ query` (`model.py:94`, `joint.py:30`):** Neither `units` nor `query` is updated in the dominant `units @ query` term, and the entire co-evolved system (`A`, `R`, `rank`) is clamped to `±0.15` (max relative swing `0.30`, saturating gradients). On `icici_rehearsal`, `6/46` missed@100 obligations already have a `flat_dense` cosine gap `> 0.15` (up to `0.2040`).
5. **Catastrophic storage and RAM blow-up on real corpora (`local_atlas.py:78-86, 94-106`):** Persisting dense float32 `units` + `related` per occurrence requires `2 × 768 × 4 = 6,144` bytes/unit. On `icici_full` (`4,732,633` units, `264.8 MB` raw text per `precompute/MANIFEST.json`), `state.npz` numeric arrays alone consume **`29.08 GB` (`27.08 GiB`)** — **`110×` larger than the raw corpus** and **`7.3×` over the 4 GB deployed cap**, BEFORE `keys` (`~303 MB`), `adjacent` (`76 MB`), and `snapshot.json` (which serializes `4.73M` pointer URIs + up to `37.9M` raw text tokens into one eager `json.loads()` call that will OOM the `50 GB` RAM admission limit on load!).

- **Exact Fix:** Replace 1-hop same-document adjacency with a compact, **cross-document, role-bound directed latent representation** (e.g., bound `(entity/role, relation)` edges or learned cross-document transition operators per peer `RELATION_BINDING_BEFORE_PROPAGATION.md` & `joint_corpus_v0`, plus quantized/compressed unit storage bounded to `<= 4 GB` at full ICICI scale) and give the local reader actual **cross-candidate set interaction** over competing spans and authority witnesses.

### [BLOCKING] B7 — This local reader CANNOT rival the cloud reader and has zero live harness integration (`local_atlas.py:81-86, 114-134`; `e2e0/iteration3.py:92-175`)

- **Evidence:**
  - `LocalReader.map()` (`local_atlas.py:114-134`) returns ONLY `{version_pin, regions: [{pointer, rank_score, neighbors}], corpus_terms, authority: "uncertain, verify", bytes_read_from_text: 0}`:
    - **No document-level deduplication:** `order = np.lexsort(...)[:k]` (`L127`) selects top-`k` individual spans; 6 high-scoring chunks of the same document consume all 6 "regions".
    - **No semantic orientation:** No titles, dates, statuses, issuers, conflict/withdrawal notices, gap warnings, or natural-language synthesis.
    - **Zero harness wiring:** Completely incompatible with `e2e0/iteration3.py:92-175` (`pack_planner_map` expects `MultiOrientationMap` with `consensus_regions`, `region_id`, `label`, `representatives`, `absence_summary`, `authority_witnesses`, and interpreted `summary`). Nothing outside `coevolve/` imports `LocalReader` or `JointReader`.
    - **Mismatch against live loop failure evidence:** Both `A/e2e0/REPORT_ITER3.md` (`10/22` writer misuse vs `1/22` wrong map regions) and the peer HotpotQA pilot `1a1f39e4` (Atlas F1 `0.233` vs search `0.607`; hiding the map from the writer reproduced search-only) show that raw uncurated orientation material hurts the writer and that authority reasoning — not slight top-100 unit reshuffling — is the primary gap.
    - **Latent-rule scaffolding tension (`DESIGN_PROGRAM.md:8`):** `local_atlas.py:81-85` persists `terms: registry` (up to 8 raw corpus text words for EVERY span in the corpus) inside plaintext `snapshot.json`, which is a large non-latent lexical sidecar not audited as scaffolding.
- **Exact Fix:** Define and wire an explicit harness adapter (`LocalReader` → planner orientation packet, verified end-to-end with zero text-byte reads) with document deduplication, structured conflict/supersession/gap readouts, and — if natural-language orientation is needed to compete with the cloud reader — a coordinated local small-model/structured renderer (`<= 4 GB` combined deployed footprint with the latent state), keeping non-latent exact-pointer/lexical tables explicitly minimized and accounted for as scaffolding.

---

## Axis 4 — Identity-Loss Lesson from `A/reader/FIX_ROUND2.md`

### [BLOCKING] B8 — `state.related` fails the `A/reader/FIX_ROUND2.md` Amendment 1 §3–4 identity test on ICICI (`66.0% < 80%`) and collapses to zero on Dolphin

- **Evidence (exact CPU diagnostic from `A/reader/FIX_ROUND2.md:105-111`, run on `wsp-0f3d52c7….npz`):**

| Corpus | Non-Isolated Units | `med cos(rel, self_u)` | `med cos(rel, corpus_mean)` | `med cos(wrong_rel, self_u)` | `self > mean` | `self > wrong` (Bar `>= 80%`) | Adjacent `cos(u_i, u_{i+1}) → cos(rel_i, rel_{i+1})` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `dolphin_alex` | `0 / 5,011` (`0.0%`) | N/A (`0`) | N/A (`0`) | N/A (`0`) | **`0.0%`** | **N/A (all-zero)** | N/A |
| `musique_eval80` | `5,152 / 5,374` (`95.9%`) | `0.7269` | `0.7620` | `0.5397` | **`31.5%`** | `95.3%` | `0.6899 → 0.7893` |
| `icici_rehearsal` | `20,391 / 20,391` (`100%`) | `0.6846` | **`0.8610`** | `0.6526` | **`5.4%`** | **`66.0%` (FAIL)** | `0.6065 → 0.7854` |

- **Mechanistic interpretation:**
  - On `icici_rehearsal`, averaging neighbors + normalizing pushes `state.related` **far closer to the corpus mean (`0.8610`) than to the unit's own identity (`0.6846`) on `94.6%` of units**, and fails the `>= 80%` true-vs-wrong witness identity bar (`66.0%`), while blurring adjacent spans (`0.6065 → 0.7854`).
  - `coevolve` did NOT fix `FIX_ROUND2.md`'s passage-identity bottleneck inside the learned state; it merely masked it by keeping frozen `1.0 * (state.units @ query)` as the dominant term and clamping the learned state to `±0.15`.
  - Worse, `TRAIN_PLAN.md` completely omits the `>= 80%` identity bar (`FIX_ROUND2.md:111`) from its pre-SGD and Checkpoint-2 gates.
- **Exact Fix:** Add an explicit pre-SGD and per-checkpoint **latent-state identity gate** requiring any learned corpus state `z_i` (not the frozen donor skip connection!) to satisfy both `true > wrong >= 80%` on every evaluation family and non-collapse against the corpus mean (`cos(z_i, self)` / role-bound discriminability across same-document & cross-document distractors), tested before task scores count.

---

## Axis 5 — Controls Audit

### [BLOCKING] B9 — Confounded WSP controls, missing SGD/equal-cost controls, and train/SMOKE/serve query mismatch

- **Evidence:**
  1. **`plain_adjacency` is NOT an unprogrammed control (`run_wsp.py:156-157, 178`):** It passes the **poisoned negative `weights.rank` and fitted `weights.query`** into `score(q, plain, weights)`! Thus `plain_adjacency` (`37/72`, `105` hits) suffered the exact same sign inversion and isolated-unit distortion as `local_wsp`.
  2. **`wrong_binding` is degenerate on Dolphin and inverted elsewhere (`run_wsp.py:86-98, 158, 179`):** On `dolphin_alex`, `state.related == 0`, so cross-document permutation is a literal no-op; on MuSiQue/ICICI, negative `weights.rank` turned `wrong_binding` into an improvement over `local_wsp` (`38/72, 113 hits` vs `37/72, 108 hits`).
  3. **Missing required SGD and comparator controls (`TRAIN_PLAN.md:21, 27`):**
     - None of the three named SGD controls (WSP-frozen, reader-only SGD with `A` frozen, joint SGD) exist in code.
     - Missing a **pair-matched zero-SGD WSP control** fit on the exact same newly built fit corpus as SGD (carryover `ROUND1_agy.md` §3.3).
     - Missing a **query-adapter-only (`A = I`, `R` learned) ablation** to isolate whether co-evolving `A` adds anything over adapting `R` on frozen dense vectors (`u^T (q R)` is already feature 3!).
     - Missing an **equal-total-cost search-only / flat-orientation control** in Checkpoint 3 (carryover `ROUND1_codex.md` #9, `codex_review_20261201T2248Z.md`).
     - **Train / SMOKE / Serve query mismatch:** `supervision.py:55` trains on `q_mean` (averaged phrasings), `run_wsp.py:164` scores single task queries, and `local_atlas.py:121-127` scores 1–4 phrasings via per-phrasing RRF.
     - **Harness confounds unaddressed (`TRAIN_PLAN.md:27`):** Does not guard against Iteration 3's dead-budget prefix (`agy_review_20261201T2248Z.md` §2.1: `86.2%` of tasks exhausted `EVIDENCE_CAP=2048` before Atlas follow-ups) or run the peer's crossed `2×2` writer replay (`ITER2_ADMISSION_AND_ATTRIBUTION_REVIEW.md`, `1a1f39e4`) before blaming retrieval.
- **Exact Fix:** (a) Give `plain_adjacency` an unprogrammed scoring law (`R = I`, fixed positive non-negative weight, masked isolated units); (b) assert `related` has non-zero norm before running `wrong_binding` (reporting `N/A` on 100%-isolated corpora); (c) implement matched executable arms for `flat_dense`, `RRF`, `plain_adjacency`, `pair-matched WSP`, `R-only (A frozen)`, `reader-only (A frozen)`, `joint (A+R)`, `wrong_binding`, and `equal-total-cost flat orientation`; (d) use one identical query/phrasing representation across fit, SMOKE, and serving; (e) verify non-zero follow-up token headroom before scoring any live loop arm.

---

## Axis 6 — Concrete Code Bugs (`file:line`) & Missing Training Pipeline

### [BLOCKING] B10 — Missing training/serving executables + verified bugs across all five modules

1. **Zero executable trainer, checkpoint exporter/loader, queue manifest, or S0–S2 evaluator (`TRAIN_PLAN.md:3`, `READY_FOR_REVIEW:8-10`):** There is no training script to review for optimizer/checkpoint/resume/thermal/RAM/deadline/receipt correctness. Under `DESIGN_PROGRAM.md:49` and `AGENTS.md`, training cannot be approved on an unbuilt stub.
2. **Verified `file:line` bugs in existing code (all reproduced directly via read-only Python tests):**
   - `model.py:90-94` & `local_atlas.py:102-112, 124-125`: Neither `score()` nor `LocalReader.__init__()` validates `Weights` shapes, finiteness, or `scale > 0`. Passing `scale[0] = 0` returns all-`NaN` scores that `local_atlas.py:125` (`np.lexsort`) **silently ranks as `[0, 1, 2, 3]` without raising**.
   - `model.py:93` & `joint.py:29` vs `atlas/learn/wsp.py:479`: Missing `clip(-5.0, 5.0)` on z-scored features (verified on `dolphin_alex`: unclipped `extra` mean `1.2761` vs clipped `0.7868`).
   - `joint.py:19-20`: `self.mean` and `self.scale` are registered as **frozen buffers**; as `self.state` and `self.query` drift during SGD, standardization stays permanently pinned to Loong WSP statistics.
   - `joint.py:24-33`: `JointReader.forward()` crashes if passed batched queries (`query.ndim > 1`), and silently accepts zero `masked_context` without masking out contextual features.
   - `joint.py:49-52`: When all masks (`positive`, `negative`, `term_known`, `authority_known`, `teacher_known`, `masked`, `paired_credit`) are empty/inactive, `joint_loss` returns `0.0` with `requires_grad=True` and **`grad == 0.0`** — allowing AdamW weight decay to silently erode weights on no-signal steps (`ROUND1_agy.md` §4.4 carryover).
   - `joint.py:67-68`: Masked reconstruction (`1 - F.cosine_similarity(related[mask], targets[mask])`) on isolated zero-context units computes constant `loss = 0.3300` with **`state.grad.norm() == 0.0`**, silently wasting masked supervision without raising.
   - `joint.py:70-73`: `paired_credit` checks only `a == b` and `-1 <= delta <= 1`; **`paired_credit=(-1, 0, 0.5)` is silently accepted** (Python negative indexing wraps around to the last row!), and out-of-bounds/non-int indices are unchecked.
   - `supervision.py:72`: `for line in payload.splitlines(): json.loads(line)` **crashes with `JSONDecodeError`** on any trailing blank line.
   - `supervision.py:77`: `slate = tuple(slate_by_key[key])` raises raw `KeyError` if `key` is in `fit_keys` but absent from `slate_by_key`.
   - `supervision.py:82-86`: Accepts a teacher row with only **`1` known pointer** (`known.sum() == 1`), which `joint.py:59` (`teacher_known.sum() >= 2`) then **silently ignores**; also accepts JSON booleans (`True` == `1.0`) as numeric weights.
   - `local_atlas.py:58, 70`: Calls private `atlas._format_pointer_uri(...)` and passes bare `envelopes[doc].doc_id` string to `atlas.open(doc_id, pin=atlas.pin)` (`L70`). Because `Atlas._parse_pointer` (`atlas/core.py:1906`) matches `_POINTER_SHORT_RE = ^(.+?)@(\d+)[–-](\d+)$`, any `doc_id` ending in `@<int>-<int>` will be misparsed as a byte-span pointer instead of a full document! Pass `{"doc_id": envelopes[doc].doc_id}`.
   - `local_atlas.py:78-86`: Writes `state.npz` and `snapshot.pending.json` then calls raw `os.replace()` **without `fsync()` or Windows AV retry** (unlike `atlas/safety.py:atomic_write_npz` / `atomic_write_json`), risking torn snapshots on crash or transient `WinError 32`.
   - `local_atlas.py:101-111`: `LocalReader.__init__` never verifies that `manifest["pointers"]` actually match `atlas`'s active row pointers, nor that `self.adjacent` indices lie in `[-1, len(rows))`.

- **Exact Fix:** Fix every `file:line` defect above, implement the full trainer + atomic checkpoint bundle + queue launcher + `LocalReader` harness adapter, and add deterministic unit/regression tests covering every edge case before Round 2.

---

## Axis 7 — Budget & Governance (`<= 1 GPU-h/run` vs `4 GPU-h` Cap)

### [BLOCKING] B11 — Disconnected from authoritative budget/queue enforcement and uncoordinated across the `4.0 GPU-h` lane cap (`TRAIN_PLAN.md:29-31`)

- **Live Ledger Audit:**
  - `python -m astra.tools.training_budget status` returns: **`charged_s = 0`, `remaining_s = 14,400` (`4.00 GPU-h`), `attempts = 0`, `unsettled = []`** (`astra/training/budget.json`).
  - `A/training/LEDGER.md` records **`Used: 0.0 GPU-h`**.
- **Blocking Governance Gaps:**
  1. **No `gpu_queue.py` / `training_budget.py` contract (`TRAIN_PLAN.md:29-31`):**
     - `astra/tools/training_budget.py:102-160` and `gpu_queue.py:728-765` require: (a) `[train run_id=ID attempt=N seconds=S plan=PLAN review=REVIEW sha256=SHA]` on the `main` worker with `astra/lm/baseline/EXCLUSIVE`; (b) a sibling `.manifest.json` in `astra/dictator/` binding exact `argv` (explicit reviewed `.py` file under `venv_triton/Scripts/python.exe`, NOT `python -m`), `closure = {trainer, data, eval, export}`, `deadline_clock = "wall"`, and positive integer `target_tokens` (`training_budget.py:137-138` — vector trainers need explicit contract alignment or schema support); (c) clean review in `astra/reviews/` carrying `TRAINING_READY: YES` + manifest/plan SHA-256s; and (d) child consumption of `ASTRA_TRAIN_DEADLINE_UNIX` / `ASTRA_TRAIN_DEADLINE_MONOTONIC` and emission of `ASTRA_TRAIN_RECEIPT`. None of this is implemented or reconciled in `TRAIN_PLAN.md`.
  2. **Uncoordinated shared `4.0 GPU-h` cap:** `A/atlas/interpret/TRAIN_PLAN.md:19, 127` already budgets `1.00 GPU-h` (`3,600 s`) out of the lane's `4.00 GPU-h` cap, and `A/reader/` shares the same cap. `coevolve/TRAIN_PLAN.md:29` specifies *"15 minutes of registered active GPU time ... Later attempts may use up to one GPU-hour each, inside the four-hour lane cap"* with **no hard study sub-cap** and **no reconciliation with `A/atlas/interpret/`**.
  3. **Wall-time vs active-GPU charging conflation (`TRAIN_PLAN.md:29`):** `training_budget.py:7-10` conservatively charges **elapsed wall time** (not thermal-adjusted active GPU time) against the `14,400 s` cap. Requesting "15 min active GPU time" or "1 GPU-h active" without a wall-time cap and stop margin (`M >= 120–240 s`) can overrun both the 1 GPU-h per-run cap and the queue watchdog under thermal throttling.
  4. **Undeclared hardware footprints and uncalibrated optimizer settings (`TRAIN_PLAN.md:29`):** `"Declare actual peak VRAM and RAM"` is a placeholder, not a declaration; there is no `<= 8.0 GiB` training VRAM cap check (`gpu_guard`), no `50 GB / 57.5 GB` host RAM guard in any trainer, no `thermal_pace(target_c=82)` call cadence, and `AdamW at 2e-4, batch 8` has zero step/epoch count or calibrated throughput measurement (`cal` micro-run).
- **Exact Fix:** Reconcile explicit study sub-caps across `coevolve/` and `atlas/interpret/` within the `4.00 GPU-h` total; wire the future trainer strictly to `gpu_queue.py`'s `[train ...]` + `training_budget.py` + `EXCLUSIVE` + `ASTRA_TRAIN_DEADLINE_UNIX`/`ASTRA_TRAIN_RECEIPT` contract (and mirror rows in `A/training/LEDGER.md`); enforce wall-time reservation `<= 3,600 s` with an explicit stop margin; declare and verify peak VRAM (`<= 8 GiB`) and RAM (`<= 50 GB` admit / `57.5 GB` hard guard); and calibrate step throughput before committing a full run.

---

## Axis 8 — Kill Criteria Judged on Harness Answer Grade

### [BLOCKING] B12 — Both Checkpoint 2 (`SMOKE`) and Checkpoint 3 (`Fresh loop`) fail to enforce valid promotion/kill bars (`TRAIN_PLAN.md:25-27`)

- **Checkpoint 2 (`SMOKE`, `TRAIN_PLAN.md:26`) defects:**
  1. Gates only on `complete` at `U = 100` plus zero-overlap/ICICI-authority counts, **omitting `equal_tokens = 2,048`** (where `local_wsp` scored `20/72` vs RRF `24/72`), **omitting `hits@100`** (where `local_wsp` dropped `115 → 108`), **omitting beating fixed-sign `plain_adjacency` and `wrong_binding`**, and **omitting the `A/reader/FIX_ROUND2.md` `>= 80%` identity bar**.
  2. Uses the repeatedly inspected 72-task SMOKE panel; valid only as a cheap kill screen, never as promotion proof.
- **Checkpoint 3 (`Fresh loop`, `TRAIN_PLAN.md:27`) defects:**
  1. **Allows tying `search_only` (`local - search >= 0`) and losing to `cloud` (`local - cloud >= -0.5`) at unequal total cost:** Paying corpus indexing, GPU training, query encoding, and extra planner tokens merely to tie blind `search_only` (`delta = 0.0`) fails the owner's core bar ("finds nearly everything relevant" / clearly valuable over blind search).
  2. **Unpowered & unspecified statistical contract:** Names no sample size `N`, no confidence interval / paired significance test, no per-family non-regression floor, and no missing/failed-episode scoring rule (`SENTINEL_20261201T2248Z.md` measured up to `0.9/10` Hydrogen judge drift on `n = 8`, and `REPORT_ITER3.md` found `7/22 = 31.8%` judge variance on ICICI).
  3. **No equal-total-cost gate:** Only holds search/writer caps equal and "reports" full cost, without testing whether `local` beats `search_only` / flat orientation at equal total token/latency/dollar cost.
  4. **Missing critical domain & blinding gates:** No `[M01]` arm-blinding strip/verification (`SENTINEL_20261201T2248Z.md` #3, `codex_review_20261201T2248Z.md` #3), no mandatory non-revival / stale-authority exact gate (RFC `G4/G4a`, ICICI `q23/q24`), no DolphinBench official action-checker gate, no Code exact-span citation gate, and **undefined numeric pass/kill thresholds for private (`ICICI`) tasks** (where external Hydrogen grading is forbidden).
- **Exact Fix:**
  - **Checkpoint 2 (SMOKE kill screen):** Require ALL of: `state.related` `true > wrong >= 80%` (`FIX_ROUND2.md` identity bar), strict gain over BOTH `flat_dense` (`38/72`) and `RRF` (`24/72` at `2,048` tokens) AND fixed-sign `plain_adjacency` AND `wrong_binding` on both `U = 100` and `2,048` delivered tokens, non-decreasing `hits@100`, and `>=` best flat on zero-overlap & ICICI authority.
  - **Checkpoint 3 (Fresh-Loop promotion gate, strictly fresh unseen families, `N >= 60` across `>= 3` families):** Require ALL of: (i) strictly positive paired grounded-answer delta over `search_only` (`mean >= +0.30/10` with 95% task-clustered bootstrap CI `> 0`, per-family decline `<= 0.20/10`, missing/failed episodes scored `0` in exact denominator) at **equal total cost** (and vs flat orientation), plus parity (`>= -0.25/10`) vs cloud-read Atlas at strictly lower serving cost; (ii) verified arm-blinding (no `[M01]` arm leak to grader) and verified non-zero follow-up token headroom (fixing Iteration 3's dead-budget prefix); (iii) `100%` pass on authority/non-revival sentinels (zero introduced stale-authority assertions) and non-regression on DolphinBench official action checks & Code exact spans; (iv) explicit separate local-rubric / exact-evidence pass bar for restricted private panels (`external_judge_ok = False`).

---

## Non-Blocking Issues

- **[NON-BLOCKING] NB1 — Peer-machine portability (`run_wsp.py:30`):** Unconditional `from astra.tools.cpu_lock import release_cpu_lock, try_acquire_cpu_lock` prevents peers on machines without the private Sutra repo from collecting/running `run_wsp.py` (flagged in issue #6 `23:18Z` and `SENTINEL_20261201T2330Z.md`). **Fix:** Guard the import or move the lock helper into an optional adapter that fails closed on Astra hosts while allowing read-only test collection elsewhere.
- **[NON-BLOCKING] NB2 — Misdiagnosed failure mechanism in `REPORT.md:15, 22` & `BOARD_CANDIDATES.json:1-2`:** `REPORT.md` omits pooled `hits@100` (`108/182` vs `115/182`) from its headline table and concludes that `wrong_binding` beating WSP proves the adjacency relation failed to bind — missing the empirically verified inverted-sign `weights.rank` (`[-0.031, -0.073, -0.203]`) + `5.09×` isolated-unit boost bug, and missing that `dolphin_alex` had `100.0%` zero `related` vectors (`15.39 MB` of zeros). **Fix:** Append an amendment to `REPORT.md` and update `BOARD_CANDIDATES.json` (before scout ingestion) so the curated blackboard records the true root cause accurately.
- **[NON-BLOCKING] NB3 — Minimal synthetic test suite (`test_coevolve.py`):** Only 2 synthetic tests (`2 passed` in `3.33 s`) cover none of `fit_wsp`, `run_wsp`, `supervision.py`, `joint_loss` edge cases, or `LocalReader` validation/scale/dedup invariants. **Fix:** Add deterministic regression tests for every blocking bug (`B1–B10`) before Round 2.
- **[NON-BLOCKING] NB4 — Tokenizer mangles domain identifiers (`model.py:21, 49-57`):** `TOKEN = r"[a-z0-9][a-z0-9_-]{2,47}"` drops 2-character codes (`id`, `ky`, `rt`) and splits structured regulatory references (`RBI/2025-26/42`, `MCB/BC/2026/026`). **Fix:** Preserve structured ref/code patterns (reusing `atlas/core.py:82-84`'s `_CODE_TOKEN_RE`) and score candidate terms semantically rather than picking the 8 rarest words.

---

## Constructive Direction for the Successor (`READY_FOR_REVIEW:15-16`, `REPORT.md:41`)

`READY_FOR_REVIEW:15-16` and `REPORT.md:41` make the right call to stop this adjacency prototype before SGD and pivot to **exact directed source endpoints + a wrong-endpoint / restoration intervention**. To prevent a repeat block in Round 2, the successor should satisfy five prerequisites BEFORE requesting GPU budget:

1. **Finish the cheap loop attribution prerequisite first (`0 GPU-h`):** Run the peer's crossed `2×2` writer replay (`ITER2_ADMISSION_AND_ATTRIBUTION_REVIEW.md`, `1a1f39e4`) and fix Iteration 3's dead-budget prefix (`agy_review_20261201T2248Z.md` §2.1) so we know how much groundedness headroom is actually retrieval/orientation vs writer conditioning.
2. **Build a genuine cross-document, role-bound latent state (`<= 4 GB` at ICICI scale):** Replace 1-hop same-document adjacency with directed cross-document endpoint bindings (`source_occurrence --(typed_rel)--> target_occurrence`, e.g., supersession, citation, shared entity-role bridge per `RELATION_BINDING_BEFORE_PROPAGATION.md`), verified on a **real-text cross-document panel** (MuSiQue multi-hop + ICICI/RFC supersession) with a fixed-focal **remove-edge / wrong-endpoint / restore-edge** causal test.
3. **Pass the `FIX_ROUND2.md` `>= 80%` identity bar on the learned state itself** (not hidden behind frozen `units @ query`) and pass fixed-sign zero-SGD WSP over `flat_dense`, `RRF`, `plain_adjacency`, and `wrong_binding` on both `U = 100` and `2,048` tokens before proposing SGD.
4. **Upgrade the local reader into an actual set/relation reader wired into the harness:** Cross-candidate interaction over retrieved spans + explicit version/date/status witness channels, document deduplication, semantic (non-hashed) corpus-term selection, calibrated logit temperature, and an end-to-end harness orientation contract.
5. **Freeze complete data, privacy, and queue governance up front:** One SHA-256-frozen `SOURCE_GROUP_MANIFEST.json` with non-SMOKE audited fit/selection/fresh-loop splits, default-deny `external_judge_ok`, a complete executable trainer wired into `gpu_queue.py` `[train ...]` + `training_budget.py` + `EXCLUSIVE`, and an equal-total-cost harness-grade kill bar that strictly beats `search_only`.

---

## Honest Limits of This Review

1. **Read-only CPU audit (`0.0 GPU-h`):** No GPU jobs, training steps, or external LLM calls were launched. All measurements were recomputed directly from the frozen files on disk (`FREEZE.json`, `smoke-0f3d52c7….json`, `wsp-0f3d52c7….npz`, `datasets/v2`, `precompute/MANIFEST.json`, `astra/training/budget.json`).
2. **Diagnostic sign-flip scope:** The `rank = [+1, 0, 0]` check (`40/72`, `126` hits vs `plain_adjacency 39/72`, `124` hits vs `wrong_binding 38/72`, `108` hits) ran on the already-inspected 72-task SMOKE panel strictly to diagnose `fit_wsp`'s sign-inversion bug; it is NOT a promotion claim.
3. **Off-limits & independence discipline:** Zero `confirm`, `holdout`, or `sealed` paths were touched; zero files were modified outside this review; no `ROUND1_codex.md` for `coevolve` existed at review time.

---

VERDICT: BLOCKED
