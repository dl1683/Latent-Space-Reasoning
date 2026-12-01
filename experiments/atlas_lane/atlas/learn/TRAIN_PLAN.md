# Arm 2 Training Plan — Learned Map Region/Term Selection & Contrastive Latent Adapter

**Status:** PLAN AND CODE ONLY (`0.0 GPU-h` spent; DO NOT launch without review).
**Gate requirements before ANY GPU launch:**
1. Written sign-off on this plan by the Antigravity decision-maker (`astra/dictator/`).
2. Clean full-codebase Codex review of `A/atlas/learn/` with every finding fixed or dispositioned.
3. Submission exclusively through `astra/lm/baseline/queue.txt` (`astra/tools/thermal_guard.py` mandatory: pause 88 C, resume 83 C, kill 95 C; training VRAM <= 8 GiB, host RAM <= 50 GB), logging every active GPU-second in `A/training/LEDGER.md` and `C:/Users/devan/lsr_atlas_data/atlas_learn/arm2_study_ledger.json`.
4. Explicit CLI interlock `--confirm-approved-by-review` (refuses GPU execution otherwise).

---

## 1. Scope & Explicit Coordination with `A/atlas/interpret/`

- **Hard boundary (zero duplication):**
  - `A/atlas/interpret/` (`records.py`, `prompts.py`, `render.py`, `backends.py`, `local_gpu.py`; `A/atlas/interpret/TRAIN_PLAN.md` not yet published as of `2026-12-01`) owns **map text rendering**: converting a `RegionEvidenceBundle` into compact human-readable map prose.
  - `A/atlas/learn/` owns **map selection & latent geometry**: deciding *which* fine regions rank at the top of `consensus_regions` and *which* corpus-native terms populate the `"search with these terms"` line (`RegionEvidenceBundle.corpus_terms`), strictly with **`bytes_read_from_text == 0`**.
- **Runtime composition:** `Atlas.map_many` -> `MapImprover.improve_multi` (Arm 1 WSP or promoted Arm 2 selector/adapter) -> `A/atlas/interpret` `extract_bundle_from_multi` + `MapImprover.improve_bundle` -> `A/atlas/interpret` text renderer. Neither module duplicates the other's work.

---

## 2. Three Planned Runs (Each Strictly <= 1.0 GPU-h)

All runs report results **separately** from Arm 1 zero-SGD WSP baselines, and every run must be judged on **live harness answer grade** (`A/e2e0/` blind grading on held-out tasks/worlds), NOT training loss or offline retrieval proxy alone.

### Run 2(a): Distill Clean Interpreter & Loop Selection into `RegionTermSelectorNet`
- **Script:** `A/atlas/learn/train_distill_selector.py` (`RegionTermSelectorNet`, ~0.41M parameters for `d=384, d_model=128, n_layers=2, n_heads=4`).
- **Inputs (strictly zero raw text reads):** `(q_mean, cand_centroids, X_reg [39 features], anchor_reg_scores)` for region selection and `(q_mean, term_protos, X_terms [25 features], heur_term_scores)` for corpus-term selection.
- **Warm-start invariant:** Output linear heads `reg_head` and `term_head` are **zero-initialized**, so step-0 predictions equal the exact Arm 1 WSP / Atlas baseline anchor scores (`max_abs_diff < 1e-6`, verified in unit tests).
- **Distillation + loop supervision loss:**
  - Hard-negative weighted pairwise margin ranking loss (`margin = 0.35`, shown-but-useless hard negatives weighted `2.0x`), plus
  - Listwise temperature-scaled KL distillation (`T = 1.5`, weight `0.35`) against clean interpreter teacher region/term selections (`--teacher-targets <jsonl>`, exported once Iteration 2+ produces >= 150 graded interpreter maps across multiple worlds).
- **Data prerequisite before launch:** Wait until continuous loop ingestion accumulates **>= 120 supervised tasks across >= 4 corpus families** (currently 33 supervised tasks from Iteration 1; at N=33 a neural net adds variance over Arm 1 closed-form Ridge/LDA).
- **Compute budget:** `<= 0.50 GPU-h` (`1800 s` cap; expected wall time `~6–12 min` on RTX 5090, `< 1.5 GiB` VRAM, `0` raw text tokens).

### Run 2(b): Contrastive Fine-Tune of `ResidualLatentAdapter` (Identity Init) on Corpus-Internal Positives
- **Script:** `A/atlas/learn/train_encoder_adapter.py --init identity` (`ResidualLatentAdapter`, `d=384, bottleneck=64`, ~0.20M params for query-side adaptation).
- **Why query-side adapter first (zero re-indexing):** By adapting `q_proj = norm(q @ W_lin + res_up(GELU(res_down(q))))` while leaving the persisted 4.73M-unit Atlas vectors untouched (`--adapt-targets False` default), deployment cost is one `0.1 ms` matrix multiply per query and ZERO corpus re-encoding. (An optional encoder last-2-layer LoRA path on pinned `BAAI/bge-small-en-v1.5` snapshot `5c38ec7c...` is strictly deferred unless Run 2b/2c show adapter saturation AND re-encoding cost is justified.)
- **Corpus-internal positive pair mining (100% free, zero raw text reads, strictly eval-disjoint via `PriorScreen`):**
  1. **Same-document adjacent unit pairs `(u_i, u_{i+1})`** from `Atlas.hierarchy.unit_doc_idx` (stratified `<= 4` pairs/doc across active non-held-out documents, up to 8,000 pairs per Atlas).
  2. **Supersession & authority-chain document pairs `(doc_old_vec, doc_new_vec)`** directly from `env.superseded_by` (e.g., `icici_full` alone provides **1,015** real regulatory supersession links!). Entire supersession chains touching any held-out eval document are excluded via Union-Find before sampling.
  3. **Training-split harness-cited pairs `(q_task, pos_region_centroid)`** strictly outside the held-out fold, repeated `4x` per epoch alongside corpus-internal pairs.
- **Objective:** In-batch InfoNCE (`tau = 0.07`) with **false-negative masking** (masking any off-diagonal pair sharing the same `doc_idx` or supersession-chain root!) + light L2 anchor regularization (`1e-2`) toward `W_init` to prevent catastrophic representation drift.
- **Compute budget:** `<= 0.75 GPU-h` (`2700 s` cap; hard ceiling `3600 s` = `1.0 GPU-h`; expected `~10–20 min` on RTX 5090, `< 2.0 GiB` VRAM).

### Run 2(c): WSP-Initialised Contrastive Adapter (`--init wsp`)
- **Script:** `A/atlas/learn/train_encoder_adapter.py --init wsp --wsp-method contrastive_ridge`.
- **Zero-leakage fold-local WSP init:** Fits `W_wsp` **STRICTLY inside the outer `tr_tasks` partition** (AFTER `PriorScreen` passes on `raw_val` from immutable `dataset_tasks.json`, grouped by `doc_cluster_id`), NEVER from a pooled all-tasks `map_config.json` pack! This guarantees zero validation labels leak into step 0 of Arm 2(c).
- **Exact parity precondition:** Initializes `W_lin = W_wsp` and `res_up = 0`. Calls mandatory `verify_wsp_parity(..., test_queries=real_q_batch, atol=1e-5)` **BEFORE optimizer step 1**; aborts immediately if non-finite or `max_abs_diff >= 1e-5`.
- **Scientific hypothesis tested:** Starting SGD from the fold-local closed-form WSP solution (`W_wsp`) rather than `I_d` (Run 2b) on identical pair streams and budgets reaches higher held-out region recall and higher live harness grade within `<= 0.75 GPU-h` (or matches Run 2b in `< 0.25x` the steps).
- **Compute budget:** `<= 0.75 GPU-h` (`2700 s` default cap; hard ceiling `3600 s` = `1.0 GPU-h`).

**Fixed-Atlas Transductive Protocol Note:** Persisted Atlas envelopes, corpus IDF, and unsupervised k-means centroids are computed strictly from the unlabeled corpus before any task is seen; all task supervision (questions, cited docs, follow-up queries, grades, and mined corpus-internal pairs touching any held-out document or supersession chain) is strictly excluded from training partitions via `PriorScreen` + bidirectional supersession Union-Find closure.

**Total Arm 2 ceiling across all 3 runs combined:** `<= 2.00 GPU-h` planned (`<= 3.00 GPU-h` hard ledger cap, leaving >= 1.0 GPU-h headroom inside the 4.0 GPU-h project budget).

---

## 3. Data Splits, Leakage Guard (`PriorScreen`), and Controls

1. **Zero-leakage splits:** Primary validation uses `doc_cluster_fold` (connected components sharing any cited `doc_id` stay together) + cross-family `loco_fold`. Never open any path containing `confirm`, `holdout`, or `sealed`.
2. **`PriorScreen` fail-closed checks (`train_common.py`):** Before step 0, every training task AND every mined corpus-internal pair is screened against held-out tasks/documents for:
   - Exact `question_sig` match (punctuation-stripped),
   - Exact `doc_id` overlap (including transitive `superseded_by` chain closure!),
   - Normalized title alias match,
   - Contiguous `>= 8-word` span overlap,
   - Forbidden path tokens (`confirm`, `holdout`, `sealed`).
   Any hit raises `LeakageError` and aborts before step 0.
3. **Mandatory controls & baselines:**
   - Unmodified Atlas baseline (zero WSP, zero SGD),
   - Arm 1 zero-SGD WSP (`map_config.json`),
   - Run 2(b) identity-init vs Run 2(c) WSP-init matched on exact seed, pair stream, and wall/GPU budget.
4. **Atomic checkpoint & SHA-256 verification:** Every checkpoint writes `<name>.pt`, `<name>.pt.sha256`, and `<name>.meta.json` via atomic `os.replace`, and `verified_load_torch_checkpoint` checks SHA-256 before `torch.load(..., weights_only=True)`.

---

## 4. Staged Checkpoints & Sharp Kill Criteria (Judged on Harness Answer Grade)

Every run executes in three gated stages:

| Stage | Cumulative GPU Budget | Gate Condition | Kill Action if Failed |
|---|---:|---|---|
| **S0 (Sanity & Parity)** | `<= 0.05 GPU-h` (`3 min`) | Finite loss decrease on train batch; `PriorScreen` clean; Arm 2(c) step-0 parity `< 1e-5`; `bytes_read_from_text == 0`; VRAM `< 6 GiB`; GPU temp `< 85 C`. | Abort immediately; fix code bug; do NOT spend S1 budget. |
| **S1 (Early Offline Kill Gate)** | `<= 0.25 GPU-h` (`15 min`) | Held-out `doc_cluster_fold` composite must **strictly beat** Arm 1 zero-SGD WSP by **`>= +0.015`** on primary metric (`Recall@5 / MRR` for 2b/2c; `NDCG@5 + term NDCG@8` for 2a) with **zero regression > `0.01`** on unseen `loco_fold` corpus family. | **KILL run early** — keep Arm 1 zero-SGD WSP; do not spend remaining 0.75 GPU-h. |
| **S2 (Full Budget + Live Harness Gate)** | `<= 1.00 GPU-h` (`60 min` hard cap) | Run best S2 checkpoint inside live `A/e2e0/` harness against Arm 1 WSP on the frozen dev panel (`>= 30` multi-family tasks, blind-graded). **Promote ONLY if:** mean harness answer grade beats Arm 1 WSP by **`>= +0.25 / 10`** (paired win-rate > 55%, no single corpus family regresses by `> 0.30 / 10`), AND map latency overhead `< 50 ms`, AND `bytes_read_from_text == 0`. | **DO NOT PROMOTE** — discard checkpoint from `map_config.json`, retain Arm 1 zero-SGD WSP, record negative result in `BOARD_CANDIDATES.json`. |

---

## 5. Exact Launch Commands (DO NOT RUN UNTIL APPROVED)

Every GPU run requires `--confirm-approved-by-review`, a signed `--approval-receipt <json>` binding `approved_by`, `plan_sha256` (`sha256(TRAIN_PLAN.md)`), and `dataset_sha256`, AND execution inside `gpu_queue` (`ASTRA_GPU_QUEUE_ACTIVE=1` / `GPU_QUEUE_JOB_ID`).

```powershell
# Arm 2(a) — Region/Term Selector Distillation (requires >=120 supervised tasks + verified teacher JSONL)
python -m experiments.atlas_lane.atlas.learn.train_distill_selector `
  --run-id arm2a_distill_selector_v1 `
  --dataset-dir C:\Users\devan\lsr_atlas_data\atlas_learn\datasets\v2 `
  --teacher-targets C:\Users\devan\lsr_atlas_data\atlas_learn\teacher_selections.jsonl `
  --teacher-sha256 <TEACHER_JSONL_SHA256> `
  --encoder bge_isolated --max-gpu-seconds 1800 --device cuda `
  --approval-receipt <SIGNED_APPROVAL_RECEIPT_JSON> --confirm-approved-by-review

# Arm 2(b) — Contrastive Latent Adapter (Identity Init)
python -m experiments.atlas_lane.atlas.learn.train_encoder_adapter `
  --run-id arm2b_adapter_identity_v1 --init identity `
  --dataset-dir C:\Users\devan\lsr_atlas_data\atlas_learn\datasets\v2 `
  --atlas-dirs C:\Users\devan\lsr_atlas_data\atlas_v1\icici_full C:\Users\devan\lsr_atlas_data\atlas_v1\rfc_http_cache C:\Users\devan\lsr_atlas_data\atlas_v1\code_lsr_experiments `
  --encoder bge_isolated --max-gpu-seconds 2700 --device cuda `
  --approval-receipt <SIGNED_APPROVAL_RECEIPT_JSON> --confirm-approved-by-review

# Arm 2(c) — Contrastive Latent Adapter (Fold-Local WSP Init strictly on tr_tasks, zero val leakage!)
python -m experiments.atlas_lane.atlas.learn.train_encoder_adapter `
  --run-id arm2c_adapter_wsp_v1 --init wsp --wsp-method contrastive_ridge `
  --dataset-dir C:\Users\devan\lsr_atlas_data\atlas_learn\datasets\v2 `
  --atlas-dirs C:\Users\devan\lsr_atlas_data\atlas_v1\icici_full C:\Users\devan\lsr_atlas_data\atlas_v1\rfc_http_cache C:\Users\devan\lsr_atlas_data\atlas_v1\code_lsr_experiments `
  --encoder bge_isolated --max-gpu-seconds 2700 --device cuda `
  --approval-receipt <SIGNED_APPROVAL_RECEIPT_JSON> --confirm-approved-by-review
```
