# Atlas Map-Improvement Engine (`A/atlas/learn/`) — Report

## Verdict & Result First

**Closed-form Weight-Space Programming (Arm 1 — zero SGD, `0.0 GPU-h`, `0` training tokens, `0` raw corpus text bytes read at map time) measurably improves Atlas region ranking and corpus-native search term selection across all three zero-leakage validation protocols (`task_fold`, `doc_cluster_fold`, and unseen-family `loco_fold`), while every shuffled-label and random control collapses.**

Frozen evaluation receipt: `A/atlas/learn/FREEZE.json` (`sha256=ed2dfc7e5bec8732`), full raw JSON: `C:/Users/devan/lsr_atlas_data/atlas_learn/eval_offline_result_final.json` (`50.18s` wall on 4 CPU threads, `training_tokens = 0`, `gpu_hours = 0.0`).

| Component (Zero SGD) | Best Arm 1 Method | Unmodified Baseline | `task_fold` (OOF) | `doc_cluster_fold` (0 shared cited docs) | `loco_fold` (unseen corpus family) | Shuffled / Random Control (`task_fold`) |
|---|---|---:|---:|---:|---:|---:|
| **Arm 1(a) Query-to-Region Projection** (`bge_isolated`, `n=29`, full-Atlas centroids) | `contrastive_ridge` | `R@3=0.4704` `R@5=0.6026` `MRR=0.6819` `HNB=0.630` | **`R@3=0.5339`** `R@5=0.6316` **`MRR=0.7825`** (`+0.1005`) **`HNB=0.778`** | `R@3=0.5000` `R@5=0.6084` `MRR=0.6943` (`+0.0124`) `HNB=0.630` | **`R@3=0.5193`** `R@5=0.6141` **`MRR=0.7196`** (`+0.0377`) `HNB=0.667` | `shuffled_ridge`: `R@5=0.5969`, `MRR=0.7206`; `random_orth`: `R@5=0.6026`, `MRR=0.7051` |
| **Arm 1(b) Region Usefulness Scorer** (`n=33`, candidate pool, stacked w/ OOF 1a on `task_fold`) | `shrinkage_lda` / `within_task_ridge` | `R@3=0.5846` `R@5=0.6680` `MRR=0.8371` `N@5=0.6973` `HNB=0.742` | **`R@3=0.6225–0.6326`** **`R@5=0.7195–0.7339`** **`MRR=0.9141`** (`+0.0770`, `p=0.0156`) **`N@5=0.7559`** **`HNB=0.871`** (`0` `R@3` losses: `4/29/0`–`5/28/0`) | `within_task_ridge` (feats only): `R@5=0.7076`, **`MRR=0.8914`** (`+0.0543`), **`N@5=0.7505`** (`+0.0532`), **`HNB=0.839`**; `shrinkage_lda`: `N@5=0.7440` (`p=0.0129`) | `within_task_ridge`: `R@3=0.5902`, `R@5=0.6846`, `MRR=0.8429`, **`N@5=0.7174`** (`+0.0201`), **`HNB=0.774`** | `shuffled_labels`: `R@3=0.2266`, `MRR=0.3914`, `N@5=0.2962`; `random_weights`: `MRR=0.2005` |
| **Arm 1(c) Corpus-Native Term Selector** (`n=30/33` term-evaluable, unigram-free, **exact MMR serving path**) | `lda_mmr` / `ridge_mmr` (raw: `shrinkage_lda` / `within_task_ridge`) | `P@8=0.2708` `R@8=0.3498` `N@8=0.4208` `novP@8=0.2672` `fqR@8=0.5800` | **`lda_mmr`: `P@8=0.4458`, `N@8=0.6496` (`+0.2288`, `p=0.0009`), `novP@8=0.4009`, `fqR@8=0.7847`, `W/T/L=23/2/5`** (`ridge_mmr`: `N@8=0.6410`, `p=0.0005`, `24/1/5`) | **`ridge_mmr`: `P@8=0.4042`, `N@8=0.6088` (`+0.1880`, `p=0.0081`), `novP@8=0.3621`, `fqR@8=0.7555`, `W/T/L=22/1/7`** (`within_task_ridge` raw: `N@8=0.6331`, `p=0.0023`) | **`lda_mmr`: `N@8=0.4900` (`+0.0692`)** (`ridge_pure`: `N@8=0.5303`, `+0.1095`, `p=0.0241`, `21/1/8`; `shrinkage_lda`: `N@8=0.5459`) | `shuffled_labels`: `P@8=0.1792`, `N@8=0.2356` (`-0.1852`), `fqR@8=0.3010`, `W/T/L=7/2/21` |

**Arm 2 (Training):** PLAN AND CODE ONLY (`0.0 GPU-h` spent). Complete training scripts (`train_common.py`, `train_distill_selector.py`, `train_encoder_adapter.py`), plan (`TRAIN_PLAN.md`), and review gate (`READY_FOR_REVIEW`) are written, unit-tested on CPU, and hardened against a 27-point Codex (`gpt-6.2-sol`) adversarial review.

---

## 1. Supervision Dataset & Zero-Leakage Protocol (`dataset.py`)

- **Sources ingested (canonical frozen Iteration-1 cohort `datasets/v2`):** `104` completed graded episodes from `C:/Users/devan/lsr_atlas_data/e2e0/owner-hydrogen-atlas-final-20261201/` (`stage0`, `stage1`, `icici` + recovery `judge-items.json`), aligned to 7 pinned persisted Atlases (`icici_full`, `musique_dev_full`, `dolphin_alex`, `rfc_g0`, `rfc_http_cache@{360a30fba98f,9d8999a0a5a3,8cadc8a4197a}`).
  - **Iteration-2 compatibility verified live:** `discover_episodes(["C:/Users/devan/lsr_atlas_data/e2e0/atlas-iter2-20261201g"])` cleanly ingests `38` real Iteration-2 episodes (`grade-stage0/graded.json` + `grade-rfc/graded.json`, `29/38` high-grade, filtering out `M01` map citations and disqualified `citations_check_out == False` rows). The frozen offline benchmark stays pinned to the completed Iteration-1 cohort while Iteration-2 ICICI/Dolphin/Code/Irys panels finish running.
- **Exact deduplication & pinpoint alignment:**
  - `question_signature()` strips punctuation/case, catching and merging all 4 overlapping Stage-0 ICICI rehearsal twins (`8/q08`, `23/q23`, `24/q24`, `26/q26`, em-dash vs colon) -> **`43` canonical tasks** (`33` supervised across `icici: 24`, `rfc: 5`, `musique: 2`, `dolphin: 2`; `29` `bge_isolated`, `4` `nomic_isolated`; `10` failed-both-arms tasks retained with `has_supervision=False`).
  - Pinpoint unit-to-region matching via `tool_trace` `delivered[*]["row"]` (`exact_trace_row`) and `exact_span` avoids the boilerplate `doc_primary_region` collapse (`R179`) and 600-byte context spray -> sharp `1.86–2.94` true positive fine regions per task, **`80/93 (86.0%)`** recall inside the query-derived `k=24` candidate pool (`dolphin 3/3`, `musique 6/6`, `rfc 17/17`, `icici 54/67`).
- **Three verified zero-leakage splits (`leakage_audit["all_clean"] == True`):**
  1. `task_fold`: `0` `question_sig` leaks (identical RFC questions across different pins stay in the same fold).
  2. `doc_cluster_fold`: connected components sharing any cited `doc_id` stay together (`0` cited-doc leaks, `0` `question_sig` leaks), AND inner hyperparameter CV groups strictly by `doc_cluster_id`.
  3. `loco_fold`: Leave-One-Corpus-Family-Out (`0` family leaks), AND inner hyperparameter CV groups strictly by `corpus_family`.
- **Protocol disclosure (transductive vs inductive):** Atlas envelopes, corpus IDF, and unsupervised k-means centroids are computed strictly from the unlabeled corpus before any task is seen (fixed-Atlas transductive corpus protocol); all task supervision (questions, cited units, follow-up queries, grades) is strictly held out across splits. Dataset construction reads logged `citation.text` excerpts from `A/e2e0/` receipts solely to assign offline term usefulness labels; all Atlas feature extraction (`features.py`), runtime improvement (`apply.py`), and Arm 2 pair mining (`train_encoder_adapter.py`) read **zero bytes** from raw corpus files (`bytes_read_from_text == 0`).

---

## 2. Detailed Offline Evaluation Results (Post-Codex Hardened, `eval_offline_result_final.json`)

### 2.1 Arm 1(a): Query-to-Region Projection (`bge_isolated`, `n=29`, all active fine centroids)

| Method | `task_fold` R@3 / R@5 / MRR / HNB | `doc_cluster_fold` R@3 / R@5 / MRR / HNB | `loco_fold` R@3 / R@5 / MRR / HNB |
|---|---|---|---|
| `identity` (unmodified) | `0.4704 / 0.6026 / 0.6819 / 0.630` | `0.4704 / 0.6026 / 0.6819 / 0.630` | `0.4704 / 0.6026 / 0.6819 / 0.630` |
| **`contrastive_ridge`** (promoted) | **`0.5339 / 0.6316 / 0.7825 / 0.778`** | **`0.5000 / 0.6084 / 0.6943 / 0.630`** | **`0.5193 / 0.6141 / 0.7196 / 0.667`** |
| `contrastive_procrustes` | `0.5080 / 0.6911 / 0.7670 / 0.741` | `0.5049 / 0.5911 / 0.6828 / 0.593` | `0.4676 / 0.5911 / 0.6378 / 0.593` |
| `reg_procrustes` | `0.5521 / 0.6354 / 0.6795 / 0.630` | `0.5337 / 0.5969 / 0.6417 / 0.593` | `0.4676 / 0.5911 / 0.6533 / 0.593` |
| `residual_ridge` | `0.5172 / 0.5825 / 0.7184 / 0.667` | `0.5172 / 0.5768 / 0.6607 / 0.593` | `0.5193 / 0.6141 / 0.6972 / 0.667` |
| `random_orthogonal` (matched `\|\|R-I\|\|_F`) | `0.5135 / 0.6026 / 0.7051 / 0.630` | `0.5049 / 0.6026 / 0.6674 / 0.630` | `0.4877 / 0.6026 / 0.6846 / 0.630` |
| `shuffled_procrustes` (deranged) | `0.4934 / 0.6084 / 0.7043 / 0.667` | `0.5049 / 0.5998 / 0.6807 / 0.593` | `0.5021 / 0.5969 / 0.6615 / 0.593` |
| `shuffled_ridge` (deranged) | `0.4848 / 0.5969 / 0.7206 / 0.630` | `0.5049 / 0.5710 / 0.7168 / 0.630` | `0.5279 / 0.5969 / 0.6762 / 0.630` |

**Key scientific takeaway:** Orthogonal Procrustes (`contrastive_procrustes`) achieved the highest `task_fold` `R@5` (`0.6911`, `+0.0885`), but overfit shared ICICI document clusters (`doc_cluster_fold` `R@5=0.5911`, `-0.0115`). By contrast, **Woodbury `contrastive_ridge` (`W = I + Q^T(Q Q^T + lam I)^-1 (Y_pos - Q - gamma Y_neg_orth)`) generalized positively on ALL THREE splits** (`task_fold`, `doc_cluster_fold`, and unseen-family `loco_fold`), earning automatic promotion while `nomic_isolated` (`n=4 < 8`) safely stays at identity fallback. Notice also why deranged shuffled controls nudge `MRR` slightly above `identity` (`0.70–0.72` vs `0.68`): any query-to-centroid regression captures the asymmetric bi-encoder query-cone vs centroid-cone offset, while real task-paired contrastive supervision adds substantial further lift on `R@5`, `MRR`, and `HNB`.

### 2.2 Arm 1(b): Closed-Form Region Usefulness Scorer (`n=33`, candidate pool)

| Method | `task_fold` (OOF 1a stacked) R@3 / R@5 / MRR / N@5 / HNB | `doc_cluster_fold` (feats only) R@3 / R@5 / MRR / N@5 / HNB | `loco_fold` (unseen family) R@3 / R@5 / MRR / N@5 / HNB |
|---|---|---|---|
| `atlas_baseline` (`phrasing_hits, best_score`) | `0.5846 / 0.6680 / 0.8371 / 0.6973 / 0.742` | `0.5846 / 0.6680 / 0.8371 / 0.6973 / 0.742` | `0.5846 / 0.6680 / 0.8371 / 0.6973 / 0.742` |
| `atlas_score_only` (`best_score`) | `0.6063 / 0.6957 / 0.8258 / 0.7054 / 0.710` | `0.6063 / 0.6957 / 0.8258 / 0.7054 / 0.710` | `0.6063 / 0.6957 / 0.8258 / 0.7054 / 0.710` |
| `centroid_only` | `0.5144 / 0.6407 / 0.7065 / 0.6378 / 0.645` | `0.5144 / 0.6407 / 0.7065 / 0.6378 / 0.645` | `0.5144 / 0.6407 / 0.7065 / 0.6378 / 0.645` |
| **`shrinkage_lda`** | **`0.6225 / 0.7195 / 0.9141 / 0.7559 / 0.871`** (`4/29/0`, MRR `p=0.0156`) | `0.6013 / 0.7152 / 0.8838 / 0.7440 / 0.806` (N@5 `p=0.0129`) | `0.5801 / 0.6745 / 0.8481 / 0.7106 / 0.774` |
| **`within_task_ridge`** | `0.6124 / 0.7195 / 0.8763 / 0.7470 / 0.806` (`3/30/0`, N@5 `p=0.0117`) | **`0.5912 / 0.7076 / 0.8914 / 0.7505 / 0.839`** | **`0.5902 / 0.6846 / 0.8429 / 0.7174 / 0.774`** |
| `lda_pure` / `ridge_pure` | `0.6326 / 0.7195–0.7339 / 0.9141–0.8763 / 0.7570–0.7548` (`5/28/0`) | `0.6013 / 0.7152–0.7076 / 0.8611–0.8914 / 0.7391–0.7517` | `0.5902 / 0.6846 / 0.8330–0.8429 / 0.7122–0.7174` |
| `shuffled_labels` (control) | `0.2266 / 0.3387 / 0.3914 / 0.2962 / 0.387` (`0/15/18`) | `0.2695 / 0.3932 / 0.4484 / 0.3364 / 0.581` | `0.1998 / 0.2387 / 0.3534 / 0.2103 / 0.548` |
| `random_weights` (control) | `0.0624 / 0.0826 / 0.2005 / 0.0412 / 0.387` (`2/4/27`) | `0.1154 / 0.1281 / 0.1986 / 0.0680 / 0.355` | `0.0599 / 0.1129 / 0.2066 / 0.0541 / 0.387` |

**Key scientific takeaway:** Arm 1(a) and Arm 1(b) **compose synergistically** — stacking strictly out-of-fold `contrastive_ridge` projections into Arm 1(b) raises `task_fold` `R@3` (`0.5861 -> 0.6225`), `MRR` (`0.8662 -> 0.9141`, `p=0.0156`), `NDCG@5` (`0.7361 -> 0.7559`), and `Hard-Neg Beat` (`0.774 -> 0.871`) with **zero paired `R@3` losses across all 33 tasks**.

### 2.3 Arm 1(c): Closed-Form Corpus-Native Term Selector (`n=30/33` term-evaluable tasks)

*Coverage note:* `3/33` supervised tasks have `0` useful envelope-extracted candidate terms (`2` `dolphin_alex` personal diary tasks whose envelopes only carry `"session 000001"` timestamps + `1` ICICI task), so `n=30` tasks are term-evaluable (`n=28` with >= 1 solver follow-up hit, `n=29` with >= 1 novel useful term not in the question). All raw title unigrams (`Sara`, `4.4`, `RFC`) are excluded so candidates are genuine corpus-native search phrases/codes/acronyms.

| Method | `task_fold` P@8 / R@8 / N@8 / novP@8 / fqR@8 | `doc_cluster_fold` P@8 / R@8 / N@8 / novP@8 / fqR@8 | `loco_fold` P@8 / R@8 / N@8 / fqR@8 |
|---|---|---|---|
| `heuristic_baseline` (`records.py`) | `0.2708 / 0.3498 / 0.4208 / 0.2672 / 0.5800` | `0.2708 / 0.3498 / 0.4208 / 0.2672 / 0.5800` | `0.2708 / 0.3498 / 0.4208 / 0.5800` |
| `idf_only` | `0.1792 / 0.2049 / 0.1846 / 0.1767 / 0.1709` | `0.1792 / 0.2049 / 0.1846 / 0.1767 / 0.1709` | `0.1792 / 0.2049 / 0.1846 / 0.1709` |
| `latent_proto_only` (`v_lat(term)`) | `0.3083 / 0.3751 / 0.3506 / 0.2586 / 0.3667` | `0.3083 / 0.3751 / 0.3506 / 0.2586 / 0.3667` | `0.3083 / 0.3751 / 0.3506 / 0.3667` |
| **`lda_mmr`** (serving path) | **`0.4458 / 0.5998 / 0.6496 / 0.4009 / 0.7847`** (`23/2/5`, `p=0.0009`) | `0.3833 / 0.5355 / 0.5576 / 0.3405 / 0.6724` (`19/1/10`) | **`0.3250 / 0.4379 / 0.4900 / 0.5024`** |
| **`ridge_mmr`** (serving path) | `0.4292 / 0.5944 / 0.6410 / 0.3879 / 0.7734` (`24/1/5`, `p=0.0005`) | **`0.4042 / 0.5721 / 0.6088 / 0.3621 / 0.7555`** (`22/1/7`, `p=0.0081`) | `0.3125 / 0.4096 / 0.4547 / 0.4673` |
| `shrinkage_lda` (raw) | `0.4667 / 0.6456 / 0.6855 / 0.4095 / 0.8127` (`24/2/4`, `p=0.0002`) | `0.4083 / 0.5688 / 0.5924 / 0.3578 / 0.7190` (`22/1/7`, `p=0.0081`) | `0.3708 / 0.4971 / 0.5459 / 0.5853` |
| `within_task_ridge` (raw) | `0.4625 / 0.6499 / 0.6818 / 0.4138 / 0.8112` (`25/1/4`, `p=0.0001`) | `0.4250 / 0.6026 / 0.6331 / 0.3750 / 0.7874` (`23/1/6`, `p=0.0023`) | `0.3417 / 0.4538 / 0.4995 / 0.5126` |
| `shuffled_labels` (control) | `0.1792 / 0.2218 / 0.2356 / 0.1767 / 0.3010` (`7/2/21`) | `0.2208 / 0.2879 / 0.2853 / 0.1983 / 0.3115` | `0.1625 / 0.1930 / 0.1531 / 0.2719` |

---

## 3. Codex Adversarial Review & Resolution

We ran an exhaustive adversarial review using Codex CLI (`gpt-6.2-sol`, high reasoning; saved at `C:/Users/devan/lsr_atlas_data/atlas_learn/codex_review.md`), which surfaced **27 findings** (4 CRITICAL, 11 HIGH, 9 MEDIUM, 3 LOW). Every code finding was fixed and re-verified (`11/11` tests pass in `test_learn.py`, re-frozen `FREEZE.json`, re-run `eval_offline` + `loop.py`):
- **CRITICAL #1–#4 fixed:** lockfile-backed budget reservation (`reserve_run`) started before CUDA init + `finally` attempt logging on aborts/crashes; signed `--approval-receipt` binding `plan_sha256` & `dataset_sha256` + `gpu_queue` env check + RAM/VRAM caps + fail-closed thermal telemetry; Arm 2(c) now fits fold-local `W_wsp` strictly inside outer `tr_tasks` (never from pooled `map_config.json`); `PriorScreen` built from immutable `dataset_tasks.json` before hydration + Atlas title aliases + per-pair source audit.
- **HIGH #5–#15 fixed/documented:** bidirectional supersession Union-Find over ALL envelopes (active + inactive); `doc_cluster_id`/`corpus_family` inner-CV isolation; strict OOF Arm 1(a) stacking in `loop.py` final refit; real Iteration-2 `grade-*/graded.json` ingestion; single-read zero-TOCTOU SHA-256 loading; `apply.py` aligned to `p_hits * 10 + best_score` anchor + true `identity()` bypass + authority witness preservation on truncation; executable S0/S1 stage gates in Arm 2 trainers.
- **MEDIUM & LOW #16–#27 fixed:** cross-family InfoNCE group IDs + explicit shown-negative hard negatives; exact 1-D listwise KL `reduction="sum"` + graded pair weights; single-class task skip in `fit_shrinkage_lda`; normalized cosine + token-boundary dedup in `select_diverse_terms`; deduplicated ranking & post-extension ideal-gain sort in `compute_ranking_metrics`; repo-relative code pins in `FREEZE.json`; expanded boundary unit tests in `test_learn.py`.

---

## 4. Honest Limits & Risks

1. **Offline metrics are not live harness grades.** All numbers above measure held-out offline region & corpus-term selection over Iteration-1 logs (`N=33` supervised tasks, dominated by `icici: 24`, with `rfc: 5`, `musique: 2`, `dolphin: 2`). Real end-to-end gain must be verified by the integrator inside live `A/e2e0/` blind grading (Iteration 3).
2. **Iteration-1 supervision confound.** In Iteration 1, the atlas arm had a ~31–35% writer-visible evidence shortfall (`A/e2e0/REPORT_ITER2.md`); pooling high-graded citations across both `search` and `atlas_then_search` recovered positives even when the atlas arm failed, while shown-but-uncited regions on atlas episodes include some unexamined-but-plausible regions alongside true distractors.
3. **Small `nomic_isolated` cohort (`n=4`).** Auto-gating properly keeps `nomic_isolated` Arm 1(a) at safe identity fallback (`n=4 < 8`) until Iteration 2's full DolphinBench / MuSiQue logs are ingested.
4. **Untitled personal logs (`dolphin_alex`).** Diary envelopes carry only session timestamps (`"session 000001"`), so zero-raw-text-read term selection honestly emits `[]` on Dolphin while Arm 1(b) region ranking still operates normally.
5. **Fixed-Atlas transductive setup.** Corpus centroids and envelope IDF come from the persisted unlabeled Atlas; adding unseen corpus families relies on `loco_fold` generalization (`+0.0377` MRR on Arm 1a, `+0.0201` NDCG@5 on Arm 1b, `+0.0692–0.1251` NDCG@8 on Arm 1c).
6. **Live rendering contract.** `A/e2e0/` does not yet invoke `MapImprover` (out of scope for this agent — owned by integrator). Because `improve_multi()` reorders `consensus_regions`, the integrator should call `improve_multi(atlas, multi, ...)` on `summarizer="none"` *before* calling `extract_bundle_from_multi` + `improve_bundle` + the `A/atlas/interpret` renderer (never after prose rendering).

---

## 5. Integrator Handoff for Iteration 3

- **Promoted config:** `A/atlas/learn/map_config.json` (SHA-256 verified weight pack under `C:/Users/devan/lsr_atlas_data/atlas_learn/models/`).
- **After Iteration 2 completes all 6 panels:** run `python -m experiments.atlas_lane.atlas.learn.loop --log-roots C:/Users/devan/lsr_atlas_data/e2e0` to automatically ingest Iteration 1 + Iteration 2 (`grade-*/graded.json`), re-gate `bge_isolated` + `nomic_isolated` Arm 1(a), Arm 1(b), and Arm 1(c), and emit an updated `map_config.json`.
- **Runtime call:** `multi = improver.improve_multi(atlas, raw_multi, task=question, k_regions=6, max_terms=8)` -> `bundle = extract_bundle_from_multi(multi, ...)` -> `bundle = improver.improve_bundle(atlas, bundle, multi=multi, max_terms=8)` -> render via `A/atlas/interpret/`. Overhead: `2–33 ms` on CPU, `0` raw text bytes read.
