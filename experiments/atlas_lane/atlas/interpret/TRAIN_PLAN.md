# Phase B Training Plan: Distilling the Atlas Interpretation Layer (PLAN ONLY — DO NOT TRAIN)

> **STATUS: PLAN ONLY — DO NOT TRAIN.**  
> Per `A/ITERATION_2.md`, `AGENTS.md` ("TRAINING ALLOWED, GATED"), `astra/training/LEDGER.md`, `A/training/LEDGER.md`, and `astra/tools/training_budget.py`, **zero SGD steps (including zero calibration/smoke optimizer steps) have been executed**. No training attempt may launch until this plan, its frozen `SOURCE_GROUP_MANIFEST.json`, and its full `trainer`/`data`/`eval`/`export` code closure pass adversarial review (Antigravity decision-maker approval + sibling `.manifest.json` in `astra/dictator/`, clean full-codebase Codex review in `astra/reviews/` carrying an unambiguous `TRAINING_READY: YES` bound to the `.manifest.json` SHA-256, and peer review by Opus/Droid when available) and launch exclusively via `gpu_queue.py` `[train ...]` with `astra/lm/baseline/EXCLUSIVE`.

---

## 1. Decision, Causal Motivation & Single Ordered Train/No-Train Rule

**Why evaluate distillation for the Interpretation Layer?**  
Phase A (zero SGD; see [REPORT.md](REPORT.md)) compares five arms on the same 20 frozen `RegionEvidenceBundle` inputs (`bytes_read_from_text == 0`):
- **Strong cloud interpreters (`hydrogen` = `gemini-4-hydrogen-medium`, `neon` = `gemini-4-neon-low`):** clean, grounded ~231–236 word orientation maps (`20/20` strict `mech_pass` each, **`0` hallucinated pointers across all 40 cloud maps**), at **20.2–22.2 s median latency** per map and external API token cost.
- **Local small GPU models (`qwen3_1.7b` 4-bit NF4; `qwen3_4b` 4-bit NF4, both with lossless 512-token chunked prefill after Rev1 `qwen3_1.7b` bf16 OOM'd at `4.75/5.03 GiB` under the 6 GB eval guard):** **BOTH FAILED Phase A on both quality AND latency.** `qwen3_4b` scored **`5.40/10`** (`0–5–15` vs `deterministic`, `0–0–20` vs `hydrogen`/`neon`, `75%` judge-flagged factual hallucinations, `3` hallucinated pointers on colon-fixed audit, `108.4 s` median / `154.8 s` p95, `5.37 GB` peak CUDA reserved VRAM); `qwen3_1.7b` scored **`3.80/10`** (`0–1–19` vs `deterministic`, `0–0–20` vs cloud, `90%` judge-flagged hallucinations, `19` hallucinated pointers across `5/20` tasks, `8/20` truncated endings at `420` tokens, `35.4 s` median / `72.9 s` p95, `2.66 GB` peak CUDA reserved VRAM).
- **Zero-LLM `deterministic` control:** `0.1 ms` median, 20/20 strict mechanical pass, `0` hallucinated pointers (`102/102` valid) — but mechanical prose that truncates titles, dumps boilerplate authority witnesses unfiltered by relevance, and cannot synthesize multi-region scope or domain contrasts.

**Phase-A privacy note (reconciled transparently):** Phase A followed the task brief (`full_prompt.md`) to compare cloud and local interpreters on a common 20-task panel across Stage 0, RFC, and ICICI, sending strictly latent-derived, zero-body-read envelope metadata (`bytes_read_from_text == 0`, public RBI/EBA/FIU/synthetic-bank titles/refs) to `agy`. However, `tasks/icici/tasks.py` marks ICICI tasks `external_judge_ok=False`, and `codex_review_20261201T1916Z.md` flagged that even envelope metadata can disclose restricted identifiers. **Phase B therefore enforces a strict default-deny outbound privacy boundary (Section 3.1):** zero ICICI or other `external_judge_ok=False` bundles, maps, or traces are ever exported to cloud teachers, planners, writers, or judges.

**Aligned with `A/OWNER_IDEAS.md` (through 18:10 EST), `A/atlas/learn/SUPERSEDED_TRAINING.md` (18:35 EST), and `SENTINEL_20261201T2330Z.md` (zero duplication, budget-reconciled, prerequisite-gated):**
- **Strategic placement under the 18:10 EST co-evolution directive:** Per `A/OWNER_IDEAS.md` (18:10 EST: *"No large cloud model at serve time... Co-evolve a learned latent corpus state and a small local reader... with the cloud maps used only as an offline distillation teacher"*) and `A/atlas/learn/SUPERSEDED_TRAINING.md` (18:35 EST: standalone `atlas/learn` training arms are superseded by `A/coevolve/`), **this Phase-B plan is explicitly subordinate to `A/coevolve/`**. Specifically: (a) our Phase-A cloud interpreters (`neon` / `hydrogen`) provide the clean offline teacher targets referenced by the owner, and (b) standalone text-interpreter SFT (`<= 1.00 GPU-h` cap) is ONLY triggered if `A/coevolve/` requires a distilled local natural-language verbalizer AFTER the co-evolved latent reader passes its cross-document endpoint qualification gate (`A/coevolve/REPORT.md` §Review decision).
- **Explicit boundary:** `A/atlas/learn/` / `A/coevolve/` owns **latent corpus state & region/term selection** (per `SENTINEL_20261201T2330Z.md`, Arm 1(c) corpus-term selection is robust at `NDCG@8 +0.23, p=0.0009` on `task_fold` / `+0.14 doc_cluster` / `+0.07 loco`, whereas Arm 1(a) region projection is null at `p=0.30` and eval MUST serve strictly out-of-fold weights); `A/atlas/interpret/` owns **map text rendering** (`<= 1.00 GPU-h` hard cap inside the `4.00 GPU-h` lane budget).
- **Mandatory Pre-Training Prerequisites (established by Iter 2, Peer `1a1f39e4`/`e0ac0816`, and Phase-A latency):** Before requesting dictator/Codex sign-off for Run 1a (`cal_v1#1`), THREE cheap zero-SGD gates must clear:
  1. **Crossed 2×2 writer-visibility check (per `SENTINEL_20261201T2330Z.md` items 4–5 & Peer `809409ce`/`e0ac0816`):** Iteration 2 (`15–40–32` W–T–L, `-0.74` grounded delta on `[M01]`-citing answers) and Peer HotpotQA (`1a1f39e4`, `0.233` vs `0.607` F1, with writer distraction confirmed on a selected equal-recall replay) showed exposing map prose as citable `[M01]` to the writer **hurts grounding**. Confirm on the crossed 2×2 replay that **planner-only orientation** (map hidden from writer, used purely to steer queries/opens) shows positive E2E headroom before investing GPU-hours in distilling the interpreter.
  2. **Compiled local serving runtime check (per Phase-A eager-NF4 latency finding):** Eager Python HuggingFace + `bitsandbytes` NF4 runs at `~35–127 s/map` on Windows under `thermal_guard`, violating the `<= 3.0 s/map` Step-A admissibility bar. Benchmark a compiled/CUDA-graph quantized inference engine (`llama.cpp` GGUF Q4_K_M / TensorRT-LLM / `torch.compile`) on the exact exported candidate weights and confirm `median <= 3.0 s/map, p95 <= 4.5 s/map` BEFORE admitting Run 1a/1b.
  3. **Co-evolution priority check (`A/coevolve/`):** Confirm with the Antigravity dictator that spending `<= 1.00 GPU-h` on a standalone local map verbalizer is higher-value than allocating that GPU-hour to the qualified `A/coevolve/` successor reader.
1. **Stage 0 (Zero-SGD Out-of-Fold Term Selection Pre-Step — runs BEFORE proposing SGD):** Apply strictly out-of-fold `A/atlas/learn/` Arm 1(c) corpus-term selection (`0` SGD, `2–33 ms`) to rank corpus-native terms before bundle serialization.
2. **Single Ordered Decision Rule (zero threshold gaps, zero contradictions):**
   Apply one uniform admissibility bar across all stages:
   - **Deployment footprint cap (both disk AND GPU runtime weights):** `<= 4.00 GB` decimal (`<= 3.73 GiB`) AND peak eval VRAM `<= 6.00 GiB` (including KV cache and logits at max sequence length `7,168`).
   - **Latency bar:** median `<= 3.0 s/map`, `p95 <= 4.5 s/map` (after 1 warmup call, wall time from `RegionEvidenceBundle` input to cleaned map text, including tokenization, forward/generate, and post-processing).
   - **Step A — Check admissibility of `{qwen3_4b (NF4), qwen3_1.7b (NF4/INT8 export)}` under unified compaction (Section 4.1):**
     - If **0 candidates** meet the footprint + VRAM + latency bar -> **NO-TRAIN** (tighten compaction or adopt a smaller model; recheck VRAM, latency, grounding, and quality on the exact export before reconsidering).
     - If **1 candidate** is admissible -> select that candidate.
     - If **2 candidates** are admissible -> evaluate zero-SGD + WSP on the C0 evaluation set (`125` unique bundles = `120` Val + `5` public RFC lifecycle sentinels, Section 5.1):
       - If **both** pass the zero-SGD deployment shortcut below -> deploy the one with higher export-eligible blind `overall` (tie-break: lower median latency) and **NO-TRAIN**.
       - If **exactly one** passes the zero-SGD deployment shortcut -> deploy it and **NO-TRAIN**.
       - Otherwise (neither passes zero-SGD shortcut) -> select `qwen3_4b` (NF4) if its zero-SGD blind `overall` exceeds `qwen3_1.7b` by `>= +0.40/10`; else select `qwen3_1.7b`.
   - **Step B — Zero-SGD Shortcut vs SFT Trigger (exact complement, zero gap):**
     - **NO-TRAIN (deploy zero-SGD + WSP)** iff the chosen admissible model ALREADY satisfies ALL clauses of **Checkpoint C0 (Section 5.1 verbatim, including `>= 95%` counterfactual flip accuracy, `100%` real-lifecycle sentinel pass, `<= 1.0%` semantic error, `0` overflows, and median `<= 3.0 s/map`)**, AND achieves export-eligible blind `overall` within **`<= 0.50/10`** of the best strong cloud interpreter.
     - **TRIGGER PHASE B RUN 1 (SFT)** iff the chosen admissible model fails ANY clause of Checkpoint C0 OR trails the best strong cloud interpreter by **`> 0.50/10`**.
3. **Why completion-only token SFT (not continuous-vector L2 regression)?**  
   Sutra `astra/aof2/experiments/f3_pretrained_codec/REPORT.md` (curated blackboard `42f4aec6`) showed direct continuous-vector L2 regression into frozen LM embedding spaces collapses fluency/precision (`35%` exact copy, `0.00` token-NLL win). Completion-only next-token cross-entropy (`labels = -100` on all prompt + chat-header + empty-`<think>` tokens; loss strictly over assistant map tokens through EOS) preserves base fluency while teaching exact pointer copying, authority handling, and calibrated gap hedging.

---

## 2. Candidate Exports & Memory Accounting

Units: `1 GiB = 1,073,741,824 B`; `1 GB = 1,000,000,000 B`. Both disk artifact size AND GPU runtime weight memory must stay **`<= 4.00 GB` (`3.73 GiB`)**:

| Candidate | Snapshot Pin | Deployed Artifact (Disk) | Deployed Runtime Weights (GPU) | Training Parameterisation |
|---|---|---:|---:|---|
| `Qwen/Qwen3-4B` (4-bit NF4 + bf16 LoRA) | `1cfa9a7208912126459214e8b04321603b3df60c` | ~2.60 GB NF4 + ~65 MB LoRA (~2.67 GB) | ~3.20 GiB (~3.44 GB) | QLoRA 4-bit NF4 double-quant + bf16 LoRA (`r=16, alpha=32, dropout=0.05`) |
| `Qwen/Qwen3-1.7B` (bf16 train -> 8-bit/NF4 export) | `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` | ~3.44 GB bf16 merged (~3.20 GiB); ~1.85 GB INT8 / ~1.30 GB NF4 | ~3.78 GiB (~4.06 GB) in bf16 -> **must export INT8 (~2.0 GB) or NF4 (~1.4 GB)** to stay `<= 4.00 GB` runtime weights! | bf16 LoRA (`r=16, alpha=32, dropout=0.05`) on `q/k/v/o/gate/up/down_proj`; if INT8/NF4 export is used, **identical export quantization is pinned for BOTH zero-SGD and distilled arms in C0/C1/C2**! |

- Always format prompts with `tokenizer.apply_chat_template(..., add_generation_prompt=True, enable_thinking=False)` during training, calibration, and serving.
- **Exact selection locked from Phase A:** **`NO-TRAIN` (HOLD) under Section 1 Step A on the current eager Python HF+`bitsandbytes` stack** (`0/2` candidates meet the `median <= 3.0 s/map` bar: `qwen3_1.7b` = `35.4 s`, `qwen3_4b` = `108.4 s`; see Section 6 for exact unlock sequence). Once a compiled quantized runtime (`llama.cpp` GGUF Q4_K_M / TensorRT-LLM) is benchmarked on the exact export and verified `<= 3.0 s/map`, `Qwen/Qwen3-4B` (Q4/NF4) is the first-choice student (because its Phase-A zero-SGD score `5.40/10` beats `qwen3_1.7b` `3.80/10` by `+1.60/10 >= +0.40/10` with `3` vs `19` pointer hallucinations), falling back to `Qwen/Qwen3-1.7B` (Q4/INT8) ONLY if `4B` cannot meet `<= 3.0 s/map` or `<= 6.00 GiB` peak eval VRAM at `max_seq_len = 7,168`.

---

## 3. Privacy Boundary, Unified Source-Group Manifest & Leakage Audit

### 3.1 Default-Deny Outbound Privacy Boundary (ALL Cloud Calls, Including Grading & Traces)
Every outbound `agy` / external API transport (`backends.py`, `grade_maps.py`, retries, bisection, Iteration-2 planner/writer/grader) MUST enforce a default-deny guard `assert_external_export_allowed(payload_provenance)`:
- Checks **every** item in a batch (no mixed restricted + exportable grading batches!) and every derived trace/citation.
- **Tier 1 — Export-Eligible Allowlist (`EXTERNAL_EXPORT_ALLOWED`, public & explicitly cleared):**
  - *Train / Val / C1-Fresh eligible:* `dolphin_morgan` (Apache-2.0), `dolphin_riley` (Apache-2.0), `musique_dev_full` (CC-BY-4.0 Wikipedia), `tasks/code:lsr_exp` (`train` split, public LSR MIT repo), `irys/datadog` & `irys/servicenow` (public SEC EDGAR filings ONLY where filing, query, metadata, and derivation all carry `external_judge_ok == True`), and fresh synthetic lifecycle fixtures built strictly from fictional templates (zero ICICI inputs/templates).
  - *Eval-only export-eligible (NEVER in train/val):* `dolphin_alex` (Apache-2.0), `musique_eval80` (CC-BY-4.0), `tasks/code:lsr_exp:dev` (public MIT repo), `irys/{datadog,servicenow}` held-out eval tasks (`external_judge_ok == True`), and public IETF RFC lifecycle fixtures (`rfc_g0`, `rfc_http_cache`, IETF RFC 7234/9110/9111).
- **Tier 2 — Restricted Local-Only Tier (`external_judge_ok == False` — ZERO Cloud Export Ever):**
  - `icici_full`, `icici_rehearsal`, `irys/animations`, `irys/gemini-cli`, `irys/latent-space`, `irys/mapu`, and `tasks/code/{sutra_tools, sidecar, engine}`.
  - Restricted panels run **100% locally** in C0, C1-Restricted, and C2 using deterministic/rubric or authorized-human grading and strictly local comparators (`deterministic`, `atlas_zero_sgd_student`, `atlas_distilled_student`, `search_only` with local writer). Cloud-teacher parity claims in C1 and C2 apply **strictly to Tier-1 export-eligible panels**.

### 3.2 Unified Source-Group Manifest & Leakage Guard (`SOURCE_GROUP_MANIFEST.json`)
Before generating any teacher map, build and SHA-256 freeze ONE unified `SOURCE_GROUP_MANIFEST.json` covering **Train**, **Val (checkpoint selection)**, **C1-Fresh (untouched map gate)**, **Run-2 Pool (pre-reserved before Run 1!)**, **Phase A (dev history)**, **WSP fit split**, and **all Iteration-2 eval panels**:
- **Sampling unit:** **1 task = 1 multi-phrasing `RegionEvidenceBundle`** (3–4 phrasings fused into one bundle).
- **Authorized metadata-only inventory for protected sources:** Without opening any `confirm`, `holdout`, or `sealed` path (enforced via `atlas/safety.py:checked_path`), `audit_splits.py` requires authorized metadata inventories exporting SHA-256 `doc_id_hash`, `title_hash`, `question_hash`, **`source_family_hash`**, and **`lineage_hash`** keys (covering redirects/entity-families for MuSiQue, event/persona lineages for Dolphin, blob/mirror hashes for Code, and filing accession/amendment chains for Irys). **Fail-closed rule:** if any protected evaluation source lacks required `source_family_hash` or `lineage_hash` keys in its authorized inventory, `audit_splits.py` MUST refuse to admit the corresponding candidate corpus into Train/Val/Run-2 until the inventory is provided!
- **Canonical source-group deduplication across EVERY visible bundle field** (task, phrasings, member titles/doc_ids/pointers, neighbour titles, witnesses, withdrawn IDs):
  - **MuSiQue:** cluster by Wikipedia canonical article ID, redirect aliases, passage text hash, AND shared bridge-entity / near-duplicate question family; exclude every `musique_dev_full` task whose support graph OR retrieved bundle touches any `musique_eval80` article or entity family.
  - **Dolphin:** verify zero shared persona, session ID, or cross-persona event lineage with `dolphin_alex`; partition `morgan`/`riley` tasks by topic/event cluster across Train / Val / C1-Fresh / Run-2 Pool.
  - **Code:** strictly `lsr_exp:train` (`56` tasks) with file-path & blob SHA-256 disjointness verified against `lsr_exp:dev` (`62` tasks) and all other repos (no shared blobs, forks, or mirrors).
  - **Irys (SEC):** verify public EDGAR accession numbers, amendment chains, and query families are disjoint across Train / Val / C1-Fresh / Run-2 Pool / Iteration-2 `irys` eval tasks.
  - **Synthetic Lifecycle Counterfactuals:** partition by **generator family and scenario template lineage** BEFORE phrasing so Val and C1-Fresh test unseen layouts, unseen distractor distributions, and paired counterfactuals (flipping one authority attribute flips the target map).

### 3.3 Exact Reconciled Task Inventory (`1,237` Tier-1 Tasks — Zero Unaccounted Rows)

| Tier-1 Export-Eligible Corpus | Source / Prebuilt Pin | Available | Run-1 Train | Val (Select) | C1-Fresh (Untouched) | Pre-Reserved Run-2 Pool |
|---|---|---:|---:|---:|---:|---:|
| `dolphin_morgan` | `atlas_v1/dolphin_morgan@21520b296de1` | 200 | 130 | 20 | 25 | 25 |
| `dolphin_riley` | `atlas_v1/dolphin_riley@3504e19f9389` | 200 | 130 | 20 | 25 | 25 |
| `musique_dev_full` (disjoint from `eval80`) | `atlas_v1/musique_dev_full@61877346fa91` | 420 | 200 | 30 | 30 | 160 |
| `tasks/code:lsr_exp` (`train` only) | `atlas_v1/code_lsr_experiments@6927100d7aed` | 56 | 56 | 0 | 0 | 0 (`lsr_exp:dev` = eval only) |
| `irys/{datadog,servicenow}` (cleared SEC) | CPU Atlas over cleared public EDGAR (855 docs) | 121 | 70 | 15 | 20 | 16 |
| Synthetic Lifecycle Counterfactuals (split by generator family) | Fictional synthetic fixtures (4 scenarios × 60) | 240 | 140 | 35 | 35 | 30 |
| **TOTAL (1 bundle per task)** | — | **1,237** | **726** | **120** | **135** | **256** |

*Real-lifecycle sentinel roster for C0 (non-empty, frozen, strictly authorized):* `15` real public lifecycle bundles — `5` standalone public IETF RFC lifecycle bundles (`rfc_g0`, `rfc_http_cache` G2/G4/G5, plus 1 newly constructed public RFC 7231/9110 supersession fixture; disjoint from Val) + `10` real multi-amendment public SEC 10-K/A vs 10-K edition bundles already contained inside the `15`-bundle `irys/{datadog,servicenow}` Val slice (disjoint from Train and C1-Fresh). C0 therefore evaluates **`125` unique bundles** (`120` Val + `5` RFC) and reports the `15`-bundle real-lifecycle sentinel stratum (`10` SEC-Val + `5` RFC) and `35`-bundle synthetic counterfactual Val stratum separately with explicit denominators!

### 3.4 Teacher Generation, Semantic Grounding & Spot-Audit Protocol
- **Primary teacher:** **`neon` (`gemini-4-neon-low`) — CONFIRMED by Phase A** (`9.85/10` overall, `9.85` clean, `10.00` accurate, `9.75` useful, `20/20` mechanical pass, `130/130` valid pointers, `0` hallucinations, `2–15–3` virtual tie with `hydrogen` `9.90/10` while using **< 50% of Hydrogen's total tokens** `119.7k in / 51.6k out` vs `297.8k / 87.5k`, AND decoupled from the Hydrogen judge; secondary cross-check with `hydrogen` on 15% of Train if needed).
- **Two-stage filtering (log rejection rates by source & token-length bucket):**
  1. **Mechanical filter (`audit_map`):** `150 <= words <= 275` (`<= 300` hard cap), exact 5 headings with colons, `0` hallucinated pointers, `100%` of `withdrawn_nearby` IDs surfaced, authority witnesses surfaced when present, zero schema jargon / garbled labels / double negatives, valid completion length `<= 560` student tokens WITH explicit EOS token (raised from Phase A's `420` after Phase A showed long ICICI/SHA pointers consume `25–45` BPE tokens each, causing `8/20` premature truncations at `140–184` words under `420`; any target exceeding `560` tokens **OR** missing EOS is regenerated once with a conciseness/termination reminder; if it **still exceeds `560` tokens OR still lacks EOS**, it is **dropped** and logged!). Allow evidence-appropriate abstention when a bundle has no pointers or no gaps (do not force fabricated pointers or canned uncertainty).
  2. **Programmatic semantic-grounding verifier + stratified spot-audit:**
     - Programmatic checks over EVERY teacher map: (a) cited `(doc_id, status)` matches exact envelope status (never labels `withdrawn`/`superseded` as `active`); (b) cited `(doc_id, issuer/date/ref_no)` matches exact envelope fields; (c) every supersession witness role (`supersession_witness_for:<old_id>`) is never inverted; (d) no unretrieved successor is asserted as existing.
     - **Stratified blinded spot-audit (`40` sampled teacher maps = `10` per length quartile, stratified evenly across all 6 source corpora by fixed seed):** all `40` checked for unsupported claims, scope inversion, and omitted decisive witnesses; the **first `5` per length quartile (`20` total, stratified across sources)** receive blinded adjudication by an independent model family or authorized human reviewer under a reference-free rubric (accepting differently worded valid maps per owner 2026-11-30 directive). Report **`unsupported_claim_rate`** and **`omitted_decisive_evidence_rate` separately by source corpus AND length quartile**. **Gate:** if `> 2/40` (`> 5%`) contain unsupported claims or omitted decisive witnesses, repair the prompt/verifier and regenerate before freezing `train.jsonl`! Disagreements are resolved conservatively (any flagged defect rejects the example and updates the verifier).

---

## 4. Unified Compaction, Optimization & Calibrated Budget

### 4.1 Single Frozen Train-and-Serve Sequence Policy (`max_seq_len = 7,168`, Zero Member Dropping!)
Phase A measured a **6,461-token** max prompt (`icici/q16`, median `5,373`), which exceeds `6,144` by `317` tokens, and showed `max_new_tokens=420` truncated long-pointer ICICI/MuSiQue maps at `140–184` words. Rather than selectively dropping surfaced region members (which could remove a non-witness member qualifying a scope or domain claim), we set **`max_seq_len = 7,168`** (`max_prompt_tokens = 6,528` + `<= 560` completion tokens + `<= 80` chat overhead, verified at `max_memory_reserved <= 7.60 GiB` in `cal_v1#1`) paired with **strictly member-preserving compaction** `compact_bundle_for_budget(bundle, tokenizer, max_prompt_tokens=6_528)` applied **BEFORE teacher generation** and identically across all train/Val/C0/C1/C2 arms:
  - **Protected invariants (NEVER dropped; verified by post-compaction assertion):** **ALL surfaced region `members`** (zero member dropping!), `task`, `corpus_terms`, every `withdrawn_nearby` entry, every top-level `authority_witnesses` entry (intact verbatim `doc_id@start-end` span, `status`, `date`, `role`), every non-duplicate `status_contrasts` entry, and every `not_found_in_top_regions` / `outside_top_regions` item.
  - **Lossless/non-member compaction ladder (only triggered if prompt > `6,528` tokens):** (1) condense redundant `authority_notes` (already represented structurally in `authority_witnesses` / `withdrawn_nearby`) to <= 100 chars -> (2) drop `status_contrasts` whose `doc_id` is an exact duplicate of an already-present `member` -> (3) keep 1 `centroid_neighbour` per region -> (4) cap redundant `coarse_organization` status-breakdown tail keys beyond top 3. If `cal_v1#1` measures `max_memory_reserved > 7.60 GiB` at `7,168`, adjust the upstream `extract_bundle_from_atlas(..., max_representatives=2)` uniformly across **every** arm (`deterministic`, `zero_sgd_student`, `distilled_student`, `cloud_teacher`) before generating teacher targets rather than dropping members asymmetrically post-hoc.
  - **Overflow & fallback policy:** NO silent right-truncation. Any bundle still exceeding `max_prompt_tokens` after step (4) is recorded as an explicit **prompt overflow failure** (`overflow_count += 1`) and falls back to `deterministic_interpret(bundle)` ONLY as a logged serving fallback (counted as a **FAIL** in C0/C1 and reported separately as `fallback_rate` by panel in C2!).
  - **Completion & EOS verification:** Unit-test exact rendered token IDs (`prompt_ids + completion_ids + [eos_token_id]`): assert `len <= max_seq_len`, `labels[:len(prompt_ids)] == -100`, `labels[len(prompt_ids):] == completion_ids + [eos_token_id]`, and verify missing-EOS handling (any serving generation hitting `max_new_tokens=560` without EOS is flagged incomplete via `ends_cleanly=False` and counted as a mechanical failure).

### 4.2 Optimization & Exact Token-Normalized Accumulation
- **Loss weighting:** Exact **per-completion-token mean NLL** across each optimizer step (sum completion cross-entropy across all micro-batches in the accumulation window divided by the exact count of non-`-100` completion tokens in that window — so the final partial accumulation bucket at epoch end is weighted identically per token to full buckets!).
- **Fixed Run-1 hyperparameters:**
  - LoRA `r = 16`, `lora_alpha = 32`, `lora_dropout = 0.05` on `q/k/v/o/gate/up/down_proj`, `bias = "none"`.
  - Optimizer: `paged_adamw_8bit` (QLoRA 4B) or `adamw_8bit` (bf16 1.7B), weight decay `0.01`, max grad norm `1.0`.
  - LR: `1.5e-4` (QLoRA 4B) / `1.0e-4` (bf16 1.7B), cosine decay to `1.5e-5`, 8% linear warmup, `micro_batch_size = 1`, `grad_accum_steps = 16`, gradient checkpointing (`use_reentrant=False`), bf16 compute, PyTorch SDPA (`flash_sdp` verified on RTX 5090 sm_120, fallback `mem_efficient_sdp` logged explicitly).
  - **Exact step count:** For `N` retained clean train bundles (e.g. `N = 680`), `steps_per_epoch = ceil(680 / 16) = 43` (`129` steps for 3 epochs; pinned from frozen `len(train.jsonl)` in `.manifest.json`).
  - **Epoch progression rule (pinned prior baseline, non-decreasing grounded pass required):** Before Step 1, evaluate **Epoch-0 (zero-SGD student)** on the `125` unique C0 bundles (`120` Val + `5` RFC) to record baseline `val_grounded_pass_0`. Evaluate after Epoch 1 (`step 43`), Epoch 2 (`step 86`), and Epoch 3 (`step 129`). **Stop immediately after Epoch `e` (`e in {1, 2}`)** unless EITHER: (a) `val_grounded_pass_e >= best_prior_grounded_pass + 2.0 pp`, OR (b) `val_grounded_pass_e >= best_prior_grounded_pass` (strictly non-decreasing!) AND `val_grounded_pass_e >= 96.0%` AND semantic error rate drops by `>= 0.5 pp` with non-increasing Val completion NLL. Freeze the single best Val checkpoint BEFORE touching C1-Fresh!

### 4.3 Two-Stage Measured Calibration & Budget Contract (Zero Unverified Guesses!)
We eliminate unverified throughput guesses by making calibration its own small, explicitly approved reservation (`cal_v1#1`), separate from Run 1b (`sft_v1#1`) and optional Run 2 (`loop_v1#1`):

| Attempt | Scope | Reserved Wall (`seconds=`) | Active GPU-s Budget | Peak CUDA Reserved VRAM | Host RAM |
|---|---|---:|---:|---:|---:|
| **Run 1a (`cal_v1#1`)** | Approved 5-step training calibration across length buckets (`2k`, `4k`, `6.5k+560` tokens) on exact stack + SDPA backend + 10-bundle Val generation timing; logs `torch.cuda.max_memory_reserved()` (which includes allocated + allocator overhead!), exact optimizer/backward tok/s per bucket, and Val gen ms/bundle; stop margin **`60 s`** (no adapter checkpoint save, telemetry receipt only!) | **300 s** (`0.083 h`) | `<= 240 s` (`0.067 GPU-h`) | **`<= 7.60 GiB`** (`gpu_guard <= 8.00 GiB`) | `<= 16 GB` |
| **Run 1b (`sft_v1#1`)** | Admitted ONLY if `cal_v1#1` measures `max_memory_reserved <= 7.60 GiB` AND for chosen epoch count `E in {1, 2, 3}` with exact dynamic stop margin `M_1 = max(240.0, 2.0 * max(step_s, full_val_eval_s) + 120.0)`: `active_proj = E * epoch_train_s + (E + 1) * full_val_eval_s <= 1,760 s` AND `wall_proj = active_proj * 1.25_thermal_factor + M_1 <= 2,100 s`! Cap `E` to the largest `{1, 2, 3}` satisfying BOTH inequalities (refuse launch if even `E=1` fails!). | **<= 2,100 s** (`<= 0.583 h`, exact value pinned from `cal_v1#1`) | `<= 1,760 s` (`<= 0.489 GPU-h`) | `<= 8.00 GiB` | `<= 16 GB` |
| **Run 2 (`loop_v1#1`, optional)** | Admitted ONLY if Run 1b gets `PASS` on BOTH E1 & E2 at C2 AND `cal_v1#1` throughput plugged into Run 2's frozen `len(run2_train)` and `E_2 in {1, 2}` with exact dynamic stop margin `M_2 = max(240.0, 2.0 * max(step_s, val_eval_s_2) + 120.0)` satisfies `active_proj_2 = E_2 * epoch_train_s_2 + (E_2 + 1) * val_eval_s_2 <= 960 s` AND `active_proj_2 * 1.25 + M_2 <= 1,200 s`! | **<= 1,200 s** (`<= 0.333 h`, pinned from `cal_v1#1`) | `<= 960 s` (`<= 0.267 GPU-h`) | `<= 8.00 GiB` | `<= 16 GB` |
| **Combined Hard Cap** | Sum of ALL settled + unsettled attempts (`300 + 2,100 + 1,200 = 3,600 s`) | **<= 3,600 s (`<= 1.00 GPU-h`)** | **<= 1.00 GPU-h** (out of `4.00 GPU-h` cap) | `<= 8.00 GiB` | `<= 16 GB` |

**Deadline-safe stopping inside trainer:** For `cal_v1#1`, stop before starting a bucket step if `remaining < 60.0 s`. For `sft_v1#1` and `loop_v1#1`, before starting any optimizer step OR Val generation pass, compute `remaining = ASTRA_TRAIN_DEADLINE_UNIX - time.time()` against the exact same admission margin `M = max(240.0, 2.0 * max(measured_step_s, measured_val_eval_s) + 120.0)` (buffering 1 in-flight accum step or final Val pass, thermal pauses, atomic adapter save, and `ASTRA_TRAIN_RECEIPT` write). If `remaining < M`, **stop cleanly**, save the latest checkpoint, emit the receipt, and exit `0`.

### 4.4 Mandatory Pre-Training Gate, `EXCLUSIVE` File & Dual-Ledger Reconciliation
Before ANY executable attempt (`cal_v1#1`, `sft_v1#1`, `loop_v1#1`):
1. **Plan + Manifest Closure:** Antigravity decision-maker doc in `astra/dictator/DECISION_*.md` + sibling `.manifest.json` pinning SHA-256 digests of `trainer`, `data`, `eval`, `export`, compaction config, pinned tokenizer, launch argv, and dependency versions. Any edit invalidating any digest requires re-review.
2. **Clean Full-Codebase Codex Review:** `astra/reviews/*.md` carrying an unambiguous `TRAINING_READY: YES` bound to the `.manifest.json` SHA-256 (plus Antigravity / Opus / Droid reviews with 0 open blocking issues).
3. **Prelaunch Contract Self-Test:** Run automated unit test verifying our queue line parses cleanly via `gpu_queue.parse_line()`, satisfies `training_budget.reserve()` dry-run validation, respects `ASTRA_TRAIN_DEADLINE_UNIX`, writes schema-valid `ASTRA_TRAIN_RECEIPT`, and settles cleanly.
4. **Exclusive Queue Launch:** Coordinator-owned dated batch block in `astra/lm/baseline/queue.txt` on `main` worker (never `[par]`), with **`astra/lm/baseline/EXCLUSIVE`** present for whole-GPU training exclusivity per `AGENTS.md`, `thermal_guard.py` live, and `thermal_pace(target_c=82)` every 8 optimizer steps.
5. **Dual-Ledger Reconciliation:** Reserve/settle in `astra/training/budget.json` (authoritative), and mirror identical rows (including `cal_v1#1`, failed attempts, retries, active GPU-s, thermal-paused-s, tokens) into BOTH `astra/training/LEDGER.md` and `A/training/LEDGER.md`. Report trained results strictly separately from zero-SGD results.

---

## 5. Staged Checkpoints & Exhaustive Kill Criteria

**Universal stop rule:** Every checkpoint defines an exact **PASS** conjunction. **Failing ANY clause stops progression immediately** (no tuning or peeking across gates).

### 5.1 Checkpoint C0 — Mechanical, Semantic Grounding & Latency Gate (`125` Unique Bundles = `120` Val + `5` Standalone RFC Sentinels; ZERO Peeking at C1-Fresh!)
Run on the single frozen checkpoint selected from Val (using the exact deployed export quantization; timer measures full wall time from `RegionEvidenceBundle` -> cleaned map text after 1 warmup call; missing/crashed/overflow maps count as `FAIL` in the exact denominator `n = 125`):
- **PASS (ALL required; failing ANY clause STOPS):**
  1. Strict `mechanical_pass >= 95.0%` (`>= 119/125`) AND **overflow/fallback count = `0/125`**;
  2. **Hallucinated pointers = `0`** across all `125` maps (`100.0%` exact verbatim pointer copy);
  3. **Reported separately & BOTH strata must pass:**
     - Synthetic counterfactual pairs in Val (`n = 35`): `100.0%` (`35/35`) withdrawn-ID & authority-witness recall, **`>= 95.0%` (`>= 34/35`) counterfactual flip accuracy** (flipping one authority fact flips the required map recommendation);
     - Real public lifecycle sentinels (`n = 15`: `5` standalone RFC + `10` multi-amendment SEC bundles inside Val): **`100.0%` (`15/15`)** authority-witness & withdrawn-ID recall and zero non-revival errors;
  4. **Programmatic semantic-grounding error rate `<= 1.0%`** (`<= 1/125`) AND `0` fabricated unretrieved successors;
  5. **Median latency `<= 3.0 s/map` (`p95 <= 4.5 s/map`)**, deployed disk & GPU runtime weights `<= 4.00 GB`, peak eval VRAM `<= 6.00 GiB`.

### 5.2 Checkpoint C1 — Blind Reference-Free Map-Quality Gate (Untouched C1-Fresh, Privacy-Tiered!)
Evaluated ONCE on the single frozen C0-passing checkpoint (NEVER used to re-select checkpoints or tune retries; missing/failed maps scored `0` in exact denominators):
- **C1-Exportable (`135` untouched Tier-1 C1-Fresh bundles):** 4 paired arms (`deterministic`, `zero_sgd_student` with identical export quantization + compaction + WSP, `distilled_student`, `cloud_teacher`) in ONE shuffled blind Hydrogen pool (strictly distinct `task_id` per batch, reference-free rubric), PLUS blinded independent-family or authorized-human adjudication on a stratified `40`-bundle subset:
  - **PASS (ALL required):**
    1. `distilled_student - zero_sgd_student` paired mean `overall >= +0.75/10` with 95% task-clustered bootstrap CI lower bound `> 0`;
    2. `distilled_student - deterministic` paired mean `useful` and `overall >= +1.00/10` (95% CI `> 0`);
    3. `distilled_student >= 90%` of `cloud_teacher` mean `overall` AND within `<= 0.75/10` on BOTH real-corpus (`n = 100`) and synthetic-counterfactual (`n = 35`) strata separately;
    4. Blinded independent/human `40`-bundle audit shows `<= 1/40` unsupported claim or omitted decisive witness and zero regression vs `cloud_teacher`.
- **C1-Restricted (frozen local-only roster `n = 20` local ICICI dev bundles, disjoint from C2 restricted fresh set; zero cloud export):** Compare `deterministic`, `zero_sgd_student`, and `distilled_student` strictly locally:
  - **PASS (ALL required):** `mechanical_pass >= 95.0%` (`>= 19/20`), `0` hallucinated pointers, `0` overflows, `100.0%` (`20/20`) authority-witness/withdrawn-ID recall, `0/20` programmatic semantic-grounding errors, median latency `<= 3.0 s`, strictly improves over `zero_sgd_student` by `>= +5 pp` on mechanical/semantic pass (or `0` regression if `zero_sgd_student` already `>= 95%`), AND blinded authorized-human check shows `<= 1/20` unsupported claim or omitted decisive witness.

### 5.3 Checkpoint C2 — Decisive End-to-End Harness+Atlas Loop Gate (Fresh Iteration-2 Panels, Exhaustive 3-State Verdict)
**The decisive arbiter is whether the distilled interpreter improves end-to-end grounded answers in the full harness+Atlas loop** (`A/e2e0/` + `A/atlas/`, **planner-only orientation by default** — map hidden from the final writer and metered outside the 2,048-token evidence cap per `SENTINEL_20261201T2330Z.md` and Peer `1a1f39e4`, preventing `[M01]` writer misuse and judge unblinding).

**Freshness discipline:** Previously inspected Phase-A / Iteration-1 tasks (including `icici/q23`, `q24`, `q33` and RFC G4/G4a) run ONLY as **named regression sentinels** (`authority_sentinel` pass/fail check). The primary promotion score is computed strictly on **fresh, source-disjoint tasks** reserved in `SOURCE_GROUP_MANIFEST.json`!

**4-arm causal design (exact same export precision, decoding params `do_sample=False, repetition_penalty=1.05, enable_thinking=False`, WSP, and compaction across the two student arms):**
1. `search_only` (blind search baseline);
2. `atlas_zero_sgd_student` (**exact causal control isolating SFT distillation**);
3. `atlas_distilled_student` (treatment);
4. `atlas_cloud_teacher` (Tier-1 export-eligible panels ONLY).

**Two estimands — BOTH must pass independently:**
- **Estimand E1 (Fixed search budget):** Identical harness models, prompts, corpus pins, search call cap, read depth, and 2,048-token evidence cap; map latency/tokens/cost metered separately; planners choose opens freely under identical allowances.
- **Estimand E2 (Equal total budget — explicit joint worst-case admission & synthesis reserve):** Freeze a per-episode 3-dimensional resource envelope `(max_wall_s, max_total_tokens, max_api_usd)`, a fixed final-synthesis reserve `(synth_wall_s, synth_tokens, synth_usd)` set aside BEFORE search begins, and a per-call worst-case cost bound `(call_max_wall_s, call_max_tokens, call_max_usd)` under a pinned tokenizer/pricing table. Before admitting ANY search/LLM call (including retries), require `remaining >= call_max + synth_reserve` on **all three dimensions simultaneously**; otherwise halt search and enter final synthesis using the reserved synthesis budget. Retries and timeouts are charged in full against the episode envelope; timeout/crash episodes score `0` and remain in denominator. Report realized wall-s, tokens, and USD per arm.

**Frozen panel weights (equal weight per panel within each privacy tier; missing/overflow episodes scored `0`):**
- **Tier-1 Export-Eligible Promotion Panels (equal 20% weight each):** fresh `dolphin_alex` subset, fresh `musique` subset, `tasks/code:lsr_exp:dev`, fresh `irys/{datadog,servicenow}` subset, and fresh public RFC/standards lifecycle tasks (`atlas/grade.py` blind Hydrogen pool, task-clustered bootstrap CIs).
- **Tier-2 Restricted Local-Only Panels (equal 50% weight each, 100% local evaluation, zero cloud export):** fresh/held-out local `icici` tasks + local `irys/animations` / private-code subset, scored locally via deterministic rubric / authorized human grading comparing `search_only` vs `atlas_zero_sgd_student` vs `atlas_distilled_student`.

**Exhaustive, mutually exclusive 3-state C2 verdict with family-wise Type-I error control (`alpha_1 = 0.025` / 97.5% CI at Look 1 AND `alpha_2 = 0.025` / 97.5% CI at optional Look 2 so overall FWER `<= 0.05` across both looks!):**
1. **`PASS` (promotes distilled interpreter & unlocks Run-2 eligibility) — ALL required on BOTH E1 and E2:**
   - **Causal SFT gain (Tier-1 AND Tier-2):** `atlas_distilled_student - atlas_zero_sgd_student` weighted mean **`>= +0.35/10`**, 97.5% CI lower bound **`> 0`**, and no individual panel regresses by `> 0.30/10`;
   - **Atlas E2E gain (Tier-1 AND Tier-2):** `atlas_distilled_student - search_only` weighted mean **`>= +0.40/10`**, 97.5% CI lower bound **`> 0`**;
   - **Cloud-teacher non-inferiority (Tier-1):** `atlas_distilled_student - atlas_cloud_teacher` point estimate **`>= -0.25/10`**, 97.5% CI lower bound **`>= -0.40/10`**, no single panel `< -0.50/10`, with **`>= 5x` median latency reduction** (`<= 3.0 s` vs `~20 s`) and `$0.00` interpreter API cost;
   - **Authority & non-revival check (fresh AND sentinel):** Zero new stale-authority, non-revival, or false-absence errors on every fresh lifecycle case AND every named regression sentinel (compared against `atlas_cloud_teacher` on Tier-1 fresh & sentinel RFC cases, and against `atlas_zero_sgd_student` + deterministic gold rubric on Tier-2 fresh & sentinel ICICI cases).
2. **`INCONCLUSIVE` (do NOT promote, do NOT launch Run 2) — ONLY when ALL of the following hold:**
   - Zero authority/non-revival/false-absence regressions;
   - All point estimates satisfy the `PASS` point-estimate floors (`>= +0.35` vs zero-SGD, `>= +0.40` vs search-only, `>= -0.25` vs cloud-teacher, no panel breach `> 0.30` vs zero-SGD or `< -0.50` vs cloud);
   - ONLY one or more 97.5% CI lower bounds straddle the threshold due to finite sample width.
   - *Single pre-declared Look-2 follow-up:* Expand ONLY ONCE by `+50%` fresh source-disjoint tasks and re-evaluate at `alpha_2 = 0.025` (97.5% CI) on the combined fresh set; if still not `PASS`, disposition as **`FAIL`**.
3. **`FAIL` (explicit complement — EVERY other outcome: negative or below-floor point estimate, panel-floor breach, non-inferiority failure, OR ANY stale-authority / non-revival / false-absence error):**
   - **KILL the trained adapter immediately.** Do NOT launch Run 2. Log the negative result plainly in `A/training/LEDGER.md` and `astra/training/LEDGER.md` and shift effort to upstream latent retrieval / WSP (`A/atlas/learn/`).

### 5.4 Optional Run 2 Specification (Loop-Log Rejection-Sampled SFT — ONLY After Run 1 `PASS` at C2)
- **Frozen method:** Completion-only rejection-sampled SFT (same trainer closure; NOT DPO).
- **Pre-reserved data (`256` Tier-1 bundles in Section 3.3, strictly disjoint from Run-1 Train/Val/C1-Fresh and from Run-1/Run-2 C2 promotion sets):** Run-1 promotion traces and outcomes are **strictly excluded** from Run-2 example and checkpoint selection.
- **Attributable preference construction:** Pin the **Run-1b frozen checkpoint** as the baseline map producer. For each Run-2 bundle, generate `K=3` candidate maps (Run-1b greedy baseline + `2` temperature-`0.4` draws or `neon` teacher). Run **`R=2` replicated harness episodes** per candidate using distinct replicate seeds `(seed_1, seed_2)` shared across all candidates within each replicate. Retain a candidate map ONLY when **in BOTH replicates independently** it (a) beats the Run-1b baseline by **`>= +2/10`** grounded score AND (b) causes the harness to open a verified decisive witness missed by the baseline (while passing all C0 mechanical/semantic checks).
- **Separate gate & promotion rule:** Separate `.manifest.json`, clean Codex `TRAINING_READY: YES` review, `<= 1,200 s` reservation (`<= 1.00 GPU-h` cumulative across `cal_v1#1 + sft_v1#1 + loop_v1#1`), and must beat Run 1b on a **fresh, previously unseen C2 set** by **`>= +0.30/10`** weighted grounded score (97.5% CI lower bound `> 0`) on BOTH E1 and E2 with zero authority/panel regressions.

---

## 6. Phase-A Evidence Summary & Locked Decisions

**Phase-A Measured Summary (`FREEZE.json` `cbbe60d9e581ac90`, 20 frozen tasks, `bytes_read_from_text == 0`, `training_tokens = 0`):**

| Arm | Model | Clean | Accurate | Useful | Overall | vs `det.` W–T–L | Mech Pass (Frozen / Colon-Fixed) | Halluc Ptrs (Fixed) | Judge Zero-Halluc | Median ms | p95 ms | Peak CUDA Res GB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `hydrogen` | `gemini-4-hydrogen-medium` | 9.75 | 10.00 | 9.75 | **9.90** | 19–1–0 | 20/20 / 20/20 | 0 | 20/20 (100%) | 20,201.5 | 27,762.9 | — |
| `neon` | `gemini-4-neon-low` | 9.85 | 10.00 | 9.75 | **9.85** | 19–1–0 | 20/20 / 20/20 | 0 | 20/20 (100%) | 22,241.4 | 30,676.6 | — |
| `deterministic` | `deterministic_v1` | 7.45 | 8.60 | 7.65 | **7.85** | — | 20/20 / 20/20 | 0 | 13/20 (65%)* | **0.1** | **0.1** | — |
| `qwen3_4b` | `Qwen/Qwen3-4B@1cfa9a72 (nf4)` | 7.20 | 6.05 | 5.75 | **5.40** | 0–5–15 | 1/20 / 2/20 | 3 | 5/20 (25%) | 108,437.3 | 154,841.4 | 5.37 |
| `qwen3_1.7b` | `Qwen/Qwen3-1.7B@70d244cc (nf4)` | 5.30 | 4.20 | 4.50 | **3.80** | 0–1–19 | 6/20 / 6/20 | 19 | 2/20 (10%) | 35,388.1 | 72,912.4 | 2.66 |

*\*All 7 `deterministic` judge-flagged discrepancies trace to ONE pre-Phase-B bug in `render.py`: summing `matched_docs` over `regions[:4]` while printing `across 5 top regions` when `len(bundle.regions) == 5`. Fix alongside the `render.py:15` trailing-colon pointer lookahead bug before Phase B.*

**Concrete Phase-A local-model failure modes that distillation must eliminate (if unlocked):**
1. **Fabricated authority/withdrawal facts & ungrounded claims:** `qwen3_4b` invented authority witnesses (`C10`, `C04`), marked `recorded` diary entries `withdrawn`, invented a non-existent April 6 postmortem (`alex/015`), mislabelled active circulars `withdrawn` (`icici/q07`), denied present FIU-IND VDA guidelines (`icici/q33`), and missed withdrawn RTGS circular `rbi-notif-11998` (`icici/q23`); `qwen3_1.7b` fabricated 19 pointers (including region-ID pointers `R044@0-400` and literal `doc_id@start-end`), invented `"shard-keeper"` / `"RBI directors"`, and contradicted present authority witnesses (`rfc/G4`, `icici/q23`).
2. **Long-pointer corruption & BPE truncation:** Even `qwen3_4b` corrupted casing (`RBI-notif-2452@81471-81533`), spliced offsets across similar KB IDs (`int-kb-sr-nam-ent-spr@367-484` vs `@367-457`), and truncated a 32-char hex doc ID (`rbi-md-396mdd002@0-2025`), while long SHA pointers (`25–45` BPE tokens each) caused `8/20` premature truncations in `qwen3_1.7b` under `max_new_tokens=420` (remediated in §3.4/§4.1 by raising `max_new_tokens = 560` inside `max_seq_len = 7,168`).
3. **Eager Python `bitsandbytes` NF4 latency wall:** `35.4 s` (`1.7B`) and `108.4 s` (`4B`) median wall time (`2,420.7 s` combined active GPU time / `2,998.1 s` queue wall across 40 maps) is >10× over the `<= 3.0 s/map` local serving bar.

**Locked Output of Section 1 Ordered Decision Rule:**
- **Step A Verdict: `NO-TRAIN` (HOLD — DO NOT LAUNCH RUN 1a/1b YET).** Under the current eager Python HF+`bitsandbytes` serving stack, **`0/2` candidates** pass the `<= 3.0 s/map` latency admissibility bar.
- **Primary Offline Teacher Locked:** **`neon` (`gemini-4-neon-low`)** — `9.85/10` blind score, `0` hallucinations across 20/20 maps, `< 50%` of Hydrogen's tokens, decoupled from the Hydrogen judge.
- **Exact Unblock Sequence (all zero-SGD, before requesting dictator/Codex training approval):**
  1. Fix the two tiny bugs in `render.py` (4-vs-5-region summation and `:15` trailing-colon pointer lookahead);
  2. Complete the crossed 2×2 writer-visibility replay (`SENTINEL_20261201T2330Z.md` item 5 / Peer `809409ce`) confirming **planner-only orientation** improves E2E grounded answers;
  3. Benchmark a compiled quantized local runtime (`llama.cpp` GGUF Q4_K_M / TensorRT-LLM) on `Qwen3-4B` (first-choice student: `+1.60/10` zero-SGD lead over `1.7B`) and `Qwen3-1.7B` (fallback) at `max_seq_len = 7,168` to verify `median <= 3.0 s/map`, `p95 <= 4.5 s/map`, `<= 4.00 GB` runtime weights, and `<= 6.00 GiB` peak eval VRAM;
  4. Reconfirm with the Antigravity dictator that allocating `<= 1.00 GPU-h` to a standalone local verbalizer is warranted alongside `A/coevolve/` (`A/OWNER_IDEAS.md` 18:10 EST).
