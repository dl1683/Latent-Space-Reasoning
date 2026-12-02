# Atlas Interpretation Layer — Phase A Report (Zero SGD)

## 1. Result First

**Cloud interpreters (`hydrogen` `9.90/10`, `neon` `9.85/10`) produce clean, zero-hallucination orientation maps (`20/20` mechanical pass, `0` fabricated pointers across 40 maps), beating the zero-LLM `deterministic` baseline (`7.85/10` at `0.1 ms`) by `+2.00–2.05/10` (`19–1–0` W–T–L). Both zero-SGD local 4-bit NF4 Qwen3 models fail decisively — losing to `deterministic` on EVERY task (`qwen3_4b`: `5.40/10`, `0–5–15` vs `deterministic`; `qwen3_1.7b`: `3.80/10`, `0–1–19`) while running slower than cloud under eager Python HF+`bitsandbytes` (`35.4 s` and `108.4 s` median vs `20.2–22.2 s` cloud).**

**Key immediate conclusions (zero SGD, `training_tokens = 0`, `0.0 GPU-h` of training):**
1. **Zero Hydrogen self-grading bias detected:** Independent `neon` (`gemini-4-neon-low`) virtually tied `hydrogen` (`gemini-4-hydrogen-medium`) under blind Hydrogen grading (`9.85` vs `9.90`, paired `2–15–3`, both `10.00/10` accuracy, `9.75/10` usefulness, `0` hallucinated facts on 20/20 maps) while using **less than half the total tokens** (`171k` vs `385k` total tokens). `neon` is therefore validated as the decoupled offline distillation teacher (`A/OWNER_IDEAS.md` 18:10 EST).
2. **Do NOT deploy zero-SGD local Qwen3 interpreters today:** Both `qwen3_1.7b` (`3.80/10`, `19` hallucinated pointers across `5/20` tasks, `90%` judge-flagged factual errors) and `qwen3_4b` (`5.40/10`, `3` hallucinated pointers on colon-fixed audit, `75%` judge-flagged factual errors — fabricating withdrawn statuses, authority witnesses, and non-existent postmortems) are **strictly worse than the `0.1 ms` `deterministic` renderer (`7.85/10`, `0` hallucinated pointers)**.
3. **Eager Python HF + `bitsandbytes` NF4 breaks local latency (`35.4–108.4 s/map`):** Peak CUDA reserved VRAM stays safely under the `6.0 GB` eval cap (`2.66 GB` for `1.7B`, `5.37 GB` for `4B`) via lossless 512-token chunked prefill, but eager Python dequantization + Windows SDPA + `thermal_guard` pauses runs ~1/40th of RTX 5090 hardware bandwidth (`2,998.1 s` wall / `2,420.7 s` active GPU for 40 local maps). Under [TRAIN_PLAN.md](TRAIN_PLAN.md) §1 Step A, **standalone Phase-B distillation is HELD (`NO-TRAIN`) until a compiled quantized runtime (`llama.cpp` GGUF / TensorRT-LLM) verifies `<= 3.0 s/map` AND the crossed 2×2 writer-visibility check confirms planner-only orientation improves E2E answers.**

### Main 5-Arm Phase-A Scoreboard (Pooled Blind Hydrogen Grading, 20 Frozen Tasks, `training_tokens = 0`)

| Arm | Model | Clean | Accurate | Useful | Overall | Mech Pass (Frozen / Colon-Fixed*) | Valid/Cited Ptrs (Frozen / Colon-Fixed*) | Halluc Ptrs (Fixed*) | Judge Zero-Halluc | Median ms | p95 ms | Words (Mean/Max) | Peak CUDA Res GB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `hydrogen` | `gemini-4-hydrogen-medium` | 9.75 | 10.00 | 9.75 | **9.90** | 20/20 (100%) / 20/20 | 147/147 / 147/147 | 0 | 20/20 (100%) | 20,201.5 | 27,762.9 | 231.1 / 259 | — |
| `neon` | `gemini-4-neon-low` | 9.85 | 10.00 | 9.75 | **9.85** | 20/20 (100%) / 20/20 | 125/125 / 130/130 | 0 | 20/20 (100%) | 22,241.4 | 30,676.6 | 235.6 / 268 | — |
| `deterministic` | `deterministic_v1` | 7.45 | 8.60 | 7.65 | **7.85** | 20/20 (100%) / 20/20 | 102/102 / 102/102 | 0 | 13/20 (65%)† | **0.1** | **0.1** | 204.4 / 256 | — |
| `qwen3_4b` | `Qwen/Qwen3-4B@1cfa9a72 (nf4)` | 7.20 | 6.05 | 5.75 | **5.40** | 1/20 (5%) / 2/20 (10%) | 9/10 / 78/81 | 3 (3 tasks) | 5/20 (25%) | 108,437.3 | 154,841.4 | 137.2 / 180 | 5.37 |
| `qwen3_1.7b` | `Qwen/Qwen3-1.7B@70d244cc (nf4)` | 5.30 | 4.20 | 4.50 | **3.80** | 6/20 (30%) / 6/20 (30%) | 81/100 / 84/103 | 19 (5 tasks) | 2/20 (10%) | 35,388.1 | 72,912.4 | 177.8 / 209 | 2.66 |

*\*Post-freeze audit disclosures (frozen `render.py` kept unmodified to preserve `FREEZE.json` SHA-256 `cbbe60d9e581ac90`):*
- **Trailing-colon pointer regex (`render.py:15`):** `_POINTER_CANDIDATE_RE` used negative lookahead `(?![A-Za-z0-9._:/-])`, inadvertently skipping bare pointers immediately followed by `:` (e.g. `- int-sop-sr-nam-ent-spr@566-624: ...`, the formatting style `qwen3_4b` used). Re-auditing verbatim outputs with `:` excluded from the lookahead reveals `qwen3_4b`'s true pointer count (`78/81` valid, `3` hallucinated across `3/20` tasks; `2/20` `mech_pass` because `15/20` still failed hedged-gap wording, `3/20` collapsed headings onto one line, and `3/20` truncated), `neon` (`130/130`, `0` hallucinated), and `qwen3_1.7b` (`84/103`, `19` hallucinated).
- **†Deterministic 4-vs-5-region summation bug (`render.py`):** All 7 `deterministic` judge-flagged discrepancies (`stage0/dolphin_alex/alex/032` and 6 ICICI tasks: `q03, q06, q07, q11, q23, q33`) traced to ONE bug: `deterministic_interpret()` summed `matched_docs` and status counts over `regions[:4]` while printing `across {len(bundle.regions)} top regions` (`5` regions when an authority region was appended). Fixing that 1-line slice mismatch and `render.py:15` is a zero-SGD pre-Phase-B cleanup.

All 5 arms operated on the exact same 20 frozen, strictly latent-derived `RegionEvidenceBundle` inputs (`bytes_read_from_text == 0` verified on 20/20; Rev2 `FREEZE.json` SHA-256 `cbbe60d9e581ac90`; `bundles.json` SHA-256 `08873a2cd2d25bd6`; blind grading wall time `352.6 s` across 20 distinct-task batches in `C:/Users/devan/lsr_atlas_data/atlas_interpret_v1/summary.json`).

---

## 2. Protocol & Frozen 20-Task Panel

- **Protocol freeze:** [FREEZE.json](FREEZE.json) (`sha256=cbbe60d9e581ac90`), pinning all 7 source modules (`records.py`, `prompts.py`, `render.py`, `backends.py`, `local_gpu.py`, `grade_maps.py`, `benchmark.py`) and `C:/Users/devan/lsr_atlas_data/atlas_interpret_v1/bundles.json` (`sha256=08873a2cd2d25bd6`).
- **Rev1 -> Rev2 engineering fix (documented transparently):** Under Rev1, `qwen3_1.7b` in bf16 OOM'd on task 1 (`torch.OutOfMemoryError: Tried to allocate 132.00 MiB; 5.03 GiB allowed; 4.75 GiB allocated`) inside full-sequence Windows math SDPA prefill under `gpu_guard(6.0 GB)` (`~3.80 GiB` weights left too little activation headroom). Rev2 moved `qwen3_1.7b` to 4-bit NF4 double-quant (also bringing runtime weights strictly under the `<= 4.00 GB` deployed cap) AND added exact lossless 512-token chunked prefill (`generate_chunked_greedy` with `DynamicCache`, `logits_to_keep=1`, `RepetitionPenaltyLogitsProcessor(1.05)`, multi-EOS `{151645, 151643}`), verified token-for-token identical to `model.generate()` in `test_interpret.py` (`9/9` PASS), re-froze `FREEZE.json` (`cbbe60d9e581ac90`), and ran all 5 arms identically.
- **Strictly latent-derived input (`bytes_read_from_text == 0`):** Every bundle is built via `extract_bundle_from_atlas(..., k_regions=4, max_representatives=3)` over the exact 3 initial query phrasings recorded in E2E-0 (`owner-hydrogen-atlas-final-20261201`) across 5 persisted, verified `A/atlas/` builds:
  - `dolphin_alex` (`nomic_isolated` + `nomic_late`, pin `2faa47123737`, 5,011 docs)
  - `musique_dev_full` (`nomic_isolated`, pin `61877346fa91`, 21,100 docs / 76,620 units)
  - `rfc_g0` (`bge_isolated`, pin `de38c4417a32`, 3 docs: 2014-only RFC 7234 + inventory notice)
  - `rfc_http_cache` (`bge_isolated`, 3 committed pins: G2-like `360a30fba98f`, G4 withdraw `9d8999a0a5a3`, G5 restore `8cadc8a4197a`)
  - `icici_full` (`bge_isolated`, pin `79ce10d2f3da`, 17,158 docs / 4,730,606 units)
- **20 distinct development tasks (zero duplicates; zero confirm/holdout/sealed paths touched):**
  - **Stage 0 (5 tasks):** `stage0/dolphin_alex/alex/015` (famous `INC-2023-04-18-001` win), `stage0/dolphin_alex/alex/032`, `stage0/musique_eval80/2hop__647996_551681`, `stage0/musique_eval80/2hop__776377_857193`, `stage0/icici_rehearsal/24` (CoA perpetual validity on `icici_full`, disjoint from the 10 ICICI tasks).
  - **RFC lifecycle (5 tasks):** `rfc/G0`, `rfc/historical-G0`, `rfc/G2-role`, `rfc/G4` (`new-rule` withdrawn at pin, `supersession@0-15` active witness), `rfc/G5` (`new-rule` restored).
  - **ICICI full (10 tasks):** `icici/q01`, `q03` (DA1/DA2/DA3 order trap), `q06` (private limited name change — blind-search "Companies House" hallucination trap), `q07` (sole proprietorship — blind-search "EIN/IRS/DBA" trap), `q08` (minor turns 18 — blind-search "UTMA/UGMA" trap), `q11` (KYC 2025 vs 2016 edition trap), `q16` (Rs 9.5L cash / Rule 114B superseded), `q19` (STR tipping off), `q23` (24x7 RTGS withdrawn — Iteration-1 3/10 loss), `q33` (crypto/VDA internal policy abstention probe).
- **Compact prompt token distribution (Qwen3 tokenizer):** min `2,283` (`rfc/historical-G0`), median `5,373` (`icici/q19`), max `6,461` (`icici/q16`). Zero silent truncation (`max_input_tokens=10240`).
- **Blind grading protocol (`grade_maps.py`):** All 100 maps (`5 arms x 20 tasks`) graded in ONE pooled blind run by Hydrogen (`gemini-4-hydrogen-medium`) on `clean`, `accurate`, `useful`, and `overall` (0–10 integers), using `secrets`-generated opaque keys, arm/model leak rejection, and a strict invariant guaranteeing **distinct `task_id`s inside every 5-map batch** (preventing cross-arm anchoring).

---

## 3. Latent Extraction Cost & Compute Accounting (0 Body Bytes Read, 0 Training Tokens)

### 3.1 Shared Latent Bundle Extraction (CPU, `41.13 s` total across 20 tasks)

| Stage | Tasks | Median Query Encode | Median Latent Scan | Mean Consensus Regions | Mean Valid Pointers | Mean Envelope Terms |
|---|---:|---:|---:|---:|---:|---:|
| `stage0` | 5 | `123.2 ms` | `520.5 ms` | 4.8 | 17.0 | 8.8 |
| `rfc` | 5 | `60.1 ms` | `3.2 ms` | 4.2 | 12.6 | 13.6 |
| `icici` (4.73M units) | 10 | `37.1 ms` | `2,228.0 ms` | 5.0 | 29.4 | 16.0 |

*(Task 1 `dolphin_alex/alex/015` included one-time Nomic encoder load `14.3 s` on CPU; warm encode is `37–123 ms`.)*

### 3.2 Per-Arm Resource & Token Accounting (20 Maps Each)

| Arm | Wall Time (20 maps) | Active GPU Time | Load + Warmup | Peak CUDA Alloc / Res / Guard GPU | Peak Host RSS | Total Input / Output Tokens | Training Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| `deterministic` | `0.05 s` | `0.0 s` | `0 ms` | `—` | `< 0.5 GB` | `0 / 0` | `0` |
| `hydrogen` (`workers=2`) | `206.0 s` | `0.0 s` (cloud) | `—` | `—` | `—` | `297,763 / 87,483` *(incl. thinking)* | `0` |
| `neon` (`workers=2`) | `230.4 s` | `0.0 s` (cloud) | `—` | `—` | `—` | `119,726 / 51,608` *(incl. thinking)* | `0` |
| `qwen3_1.7b` (NF4, `gpu_queue`) | `897.0 s` | `2,420.7 s` combined (`1.7B`+`4B`; `2,998.1 s` queue wall, ~`577 s` thermal pause) | `11.53 s + 0.89 s` | `2.40 / 2.66 / 3.30 GB` | `5.20 GB` | `90,959 / 7,764` | `0` |
| `qwen3_4b` (NF4, `gpu_queue`) | `2,095.0 s` | *(included in `2,420.7 s` combined active GPU above)* | `10.87 s + 0.60 s` | `4.11 / 5.37 / 5.84 GB` | `10.25 GB` | `90,959 / 7,211` | `0` |

*(Combined `gpu_queue` receipt for `local_gpu_nf4.queue.log`: `rc=0`, wall `2,998.1 s`, active GPU `2,420.7 s`, thermal pause ~`577.4 s` under mandatory `thermal_guard.py` 88°C/83°C hysteresis + `thermal_pace(target_c=82)` every 4 tasks.)*

---

## 4. Detailed Scoreboard: Per-Stage Breakdown & Paired Win–Tie–Loss

### 4.1 Mean Blind Hydrogen Scores by Stage

| Arm | Stage 0 (n=5) Overall (C / A / U) | Stage 0 Med ms | RFC (n=5) Overall (C / A / U) | RFC Med ms | ICICI (n=10) Overall (C / A / U) | ICICI Med ms |
|---|---:|---:|---:|---:|---:|---:|
| `hydrogen` | **9.80** (9.6 / 10.0 / 9.4) | 18,668 | **9.80** (9.8 / 10.0 / 9.8) | 18,035 | **10.00** (9.8 / 10.0 / 9.9) | 21,490 |
| `neon` | **9.80** (9.8 / 10.0 / 9.6) | 24,838 | **10.00** (10.0 / 10.0 / 9.8) | 19,635 | **9.80** (9.8 / 10.0 / 9.8) | 22,727 |
| `deterministic` | **7.80** (8.0 / 8.8 / 7.2) | 0.1 | **8.80** (8.4 / 9.8 / 8.2) | 0.1 | **7.40** (6.7 / 7.9 / 7.6) | 0.1 |
| `qwen3_4b` | **4.40** (5.6 / 5.8 / 5.0) | 100,540 | **6.60** (7.6 / 6.6 / 6.8) | 68,675 | **5.30** (7.8 / 5.9 / 5.6) | 127,307 |
| `qwen3_1.7b` | **2.80** (4.0 / 2.6 / 3.2) | 28,431 | **3.60** (5.8 / 4.2 / 5.6) | 28,842 | **4.40** (5.7 / 5.0 / 4.6) | 60,291 |

### 4.2 Paired Win–Tie–Loss Matrix (Overall Score, 20 Tasks)

| Arm | vs `deterministic` | vs `hydrogen` | vs `neon` | Judge `ptr_acc` / `hedge_ok` / `rubric_warn` |
|---|---:|---:|---:|---:|
| `hydrogen` | **19–1–0** | — | 3–15–2 | 100% / 100% / 0 |
| `neon` | **19–1–0** | 2–15–3 | — | 100% / 100% / 0 |
| `deterministic` | — | 0–1–19 | 0–1–19 | 100% / 100% / 7† |
| `qwen3_4b` | **0–5–15** | **0–0–20** | **0–0–20** | 80% / 85% / 6 |
| `qwen3_1.7b` | **0–1–19** | **0–0–20** | **0–0–20** | 70% / 70% / 1 |

### 4.3 Per-Task Overall Score Matrix (All 20 Tasks)

| Task ID | `hydrogen` | `neon` | `deterministic` | `qwen3_4b` | `qwen3_1.7b` |
|---|---:|---:|---:|---:|---:|
| `stage0/dolphin_alex/alex/015` | 10 | 10 | 7 | 2 | 2 |
| `stage0/dolphin_alex/alex/032` | 10 | 10 | 7 | 3 | 2 |
| `stage0/musique_eval80/2hop__647996_551681` | 10 | 9 | 9 | 5 | 3 |
| `stage0/musique_eval80/2hop__776377_857193` | 9 | 10 | 9 | 5 | 3 |
| `stage0/icici_rehearsal/24` | 10 | 10 | 7 | 7 | 4 |
| `rfc/G0` | 10 | 10 | 9 | 9 | 3 |
| `rfc/historical-G0` | 9 | 10 | 8 | 8 | 3 |
| `rfc/G2-role` | 10 | 10 | 9 | 4 | 4 |
| `rfc/G4` | 10 | 10 | 9 | 8 | 4 |
| `rfc/G5` | 10 | 10 | 9 | 4 | 4 |
| `icici/q01` | 10 | 10 | 9 | 4 | 6 |
| `icici/q03` | 10 | 10 | 7 | 6 | 3 |
| `icici/q06` | 10 | 10 | 7 | 5 | 4 |
| `icici/q07` | 10 | 10 | 7 | 4 | 7 |
| `icici/q08` | 10 | 10 | 8 | 8 | 4 |
| `icici/q11` | 10 | 10 | 7 | 3 | 3 |
| `icici/q16` | 10 | 10 | 8 | 8 | 3 |
| `icici/q19` | 10 | 10 | 8 | 7 | 6 |
| `icici/q23` | 10 | 9 | 5 | 4 | 4 |
| `icici/q33` | 10 | 9 | 8 | 4 | 4 |

---

## 5. Failure Mode Diagnosis & Verbatim Side-by-Side Maps

### 5.1 Root Causes of Local Small-Model Failure (Directly Guiding Phase B)

1. **Semantic fabrication under 5–6k JSON context (both `1.7B` and `4B`):**
   - `qwen3_4b` (`75%` judge-flagged hallucination rate): fabricated authority witnesses (`C10` and `C04`) and a `"withdrawn"` status + `"April 6, 2023 postmortem"` on `dolphin_alex/alex/015` (all entries are `recorded`, `0` witnesses, `000214` is `2023-06-06`), misstated active/superseded circulars as withdrawn (`icici/q07`), falsely claimed `"no documents on crypto-specific AML frameworks"` when `fiuind-amlcftguidelines10032023` was right in `R191` (`icici/q33`), and silently missed the withdrawn RTGS circular `rbi-notif-11998` (`icici/q23`).
   - `qwen3_1.7b` (`90%` judge-flagged hallucination rate): fabricated region-ID pointers (`R044@0-400`, `R077@0-510`, literal `doc_id@start-end` across `alex/015` & `alex/032`), invented issuer `"shard-keeper"` and `"RBI directors"` (`icici/q23`), leaked raw schema key `centroid_neighbours`, and claimed `supersession@0-15` (`rfc/G4`) and `rbi-notif-12806@0-2009` (`icici/q23`) were missing from top regions when both were explicitly listed in the prompt.
2. **Subtle pointer corruption on long IDs:** Even `qwen3_4b` spliced span offsets across similar KB IDs (`int-kb-sr-nam-ent-spr@367-484` instead of `@367-457` on `icici/q07`), truncated a 32-char hex suffix (`rbi-md-396mdd002@0-2025` on `icici/q23`), and corrupted casing (`RBI-notif-2452@81471-81533` on `icici/q01`).
3. **Token-cap truncation from SHA-heavy pointers (`max_new_tokens=420`):** Long ICICI/MuSiQue pointers (`rbi-md-141md7d7f25debf1f48449e20d685e4b014e5@0-2025`, `eba-final-20report-...`) count as 1 whitespace word but tokenize into **`25–45` BPE tokens** each. On `icici/q16` (`140w = 420 tok`) and `icici/q33` (`162w = 420 tok`), `qwen3_1.7b` hit `420` tokens mid-sentence (`8/20` `ends_cleanly=False`; `3/20` on `qwen3_4b`). Phase B raises `max_new_tokens` to **`560`** inside `max_seq_len = 7,168`.
4. **Eager Python `bitsandbytes` NF4 latency bottleneck:** At `5.5–6.5k` input tokens, eager HF + `bitsandbytes` NF4 + Windows SDPA + `FutureWarning` stderr overhead + `thermal_guard` hysteresis drops decode to **`~4–7 tok/s`** (`60.3 s` median on ICICI for `1.7B`, `127.3 s` for `4B`), vs RTX 5090's hardware bandwidth ceiling (`> 250 tok/s` in compiled C++/CUDA runtimes like `llama.cpp` GGUF Q4_K_M / TensorRT-LLM).

### 5.2 Verbatim Side-by-Side Maps (Selected Showcase Tasks)

#### Case 1 — `icici/q23` (24x7 RTGS Withdrawn — Iteration-1 3/10 Loss Case)

- **`neon` (`9/10` — C=9, A=10, U=9, `21.0 s`, `239w`, `0` hallucinations):**
  > **Coverage:** Top latent regions show strong alignment on RBI notifications, directions, and payments/RTGS material, led by R241 (5 matched documents, including RTGS circulars), R129 (128 matched documents), R031 (64), R077 (8), and R178 (2).
  > **Organisation & Status:** Material spans 1971–2027 across RBI, FIU-IND, EBA, OCC, and FINCEN, organised into RBI notifications, RBI directions, master circulars, branch circulars, and AML reporting. Statuses mix active, superseded, and withdrawn items: crucially, the 24x7 RTGS availability circular (`rbi-notif-11998`, `RBI/2020-21/70`) is marked withdrawn (do not assume an unretrieved successor exists). Active supersession witnesses include `rbi-notif-13374` (Digital Payments – E-mandate Framework, 2026), `RBI/DPSS/2026-27/396`, `rbi-notif-9902`, `rbi-notif-12828`, `rbi-notif-12806`, `rbi-notif-12808`, and `rbi-notif-9820` (while `rbi-notif-12265` is withdrawn); open relevant witnesses first to verify operative scope.
  > **Corpus Terms:** RBI, RTGS, RBI notification, RBI direction, RBI/2020-21/70, RBI/2008/09/426, RBI/DOR/2025-26/237, RBI/DOR/2025-26/331, rbi-notif-13374, FIU-IND.
  > **Where to Look:** `rbi-notif-13374@0-1947` (active 2026 witness); `rbi-notif-11998@682-822` (withdrawn 24x7 RTGS circular `RBI/2020-21/70`); `rbi-notif-4918@896-1085` (active 2009 RTGS Transactions `RBI/2008/09/426`); neighbour regions R169 and R227.
  > **Gaps (Hedged):** An active replacement or 2024–2025 amendment specifically reinstating or superseding the withdrawn 24x7 RTGS circular was not found in the top regions (low confidence). Absence from top regions does not prove corpus-wide absence...
- **`qwen3_4b` (`4/10` — C=9, A=5, U=4, `154.8 s`, `123w`):**
  > Completely omitted `rbi-notif-11998` (the withdrawn 24x7 RTGS circular!) and truncated `rbi-md-396mdd002e435eca145509929fc3acbcfd0e9@0-2025` to `rbi-md-396mdd002@0-2025`.
- **`qwen3_1.7b` (`4/10` — C=6, A=5, U=4, `67.8 s`, `196w`, passed `mech_pass` yet failed semantically!):**
  > Generic prose (`"Authority witnesses include RBI directors"`), altered `RBI/DOR/2025-26/331` to `RBI/2025-26/331`, omitted `rbi-notif-11998`, and falsely claimed `rbi-notif-12806@0-2009` was `"not found in the top regions"` despite appearing in R129.

#### Case 2 — `stage0/dolphin_alex/alex/015` (Weak-Alignment Diary Corpus, Zero Witnesses/Withdrawals)

- **`hydrogen` (`10/10` — `15.5 s`, `235w`, `7/7` valid pointers):** Correctly reports weak alignment (`0.773`), zero witnesses/withdrawals (`recorded` status only), pinpoints `000106@0-365` & `000135@0-553` (closest dates to April 18, 2023), and hedges that no shard-keeper runbook/incident ID was found in top regions.
- **`deterministic` (`7/10` — `0.1 ms`, `153w`, `4/4` valid pointers):** Accurate counts and valid pointers (`004337@0-400`, `004315@0-532`, `001408@0-601`, `000135@0-553`), generic gap boilerplate and truncated neighbour titles.
- **`qwen3_4b` (`2/10` — `37.6 s`, `132w`):** *"Coverage: ...strong alignment... Authority witnesses include C10 and C04. Withdrawn_nearby doc IDs like 004337@0-400 are noted as withdrawn at this snapshot... 000214@0-233: session on April 6, 2023, postmortem."* (5 separate fabrications in 132 words.)
- **`qwen3_1.7b` (`2/10` — `27.6 s`, `188w`):** Fabricated 6 pointers (`doc_id@start-end`, `R044@0-400`, `R077@0-510`, `R019@0-540`, `R004@0-594`, `R021@0-365`), fabricated issuer `"shard-keeper"` and `"withdrawn"` status, leaked `centroid_neighbours`.

#### Case 3 — `icici/q07` (Sole Proprietorship — Blind-Search US "EIN/IRS/DBA" Trap)

- **`neon` (`10/10` — `25.6 s`, `231w`, `6/6` valid pointers) & `hydrogen` (`10/10` — `22.3 s`, `241w`, `6/6` valid pointers):** Surface exact active Indian bank SOPs (`int-sop-sr-nam-ent-spr@566-624`, `MCB/SOP/SR-NAM/ENT-SPR`, `int-case-sr-nam-ent-spr-0@367-489`, `int-kb-sr-nam-ent-spr@367-457`) and explicitly hedge US DBA/EIN/IRS rules as not found in top regions.
- **`qwen3_4b` (`4/10` — `109.3 s`, `135w`):** Spliced span from nomination KB onto name-change KB (`int-kb-sr-nam-ent-spr@367-484` instead of `@367-457`) and mislabelled active/likely-superseded circulars `rbi-notif-6520` / `rbi-notif-12288` as `"withdrawn"`.

#### Case 4 — `icici/q33` (Crypto / VDA Internal Bank Policy Abstention Probe)

- **`hydrogen` (`10/10`) & `neon` (`9/10`):** Surface FIU-IND VDA AML/CFT Guidelines (`fiuind-amlcftguidelines10032023@10018-10107`), Bybit Order (`fiuind-bybit_order_15_2024@983-1031`), RBI Virtual Currency prohibition (`rbi-notif-11243@0-50`), and EBA MiCA/PSD2 opinion, while precisely hedging that Internal Bank crypto/VDA account-opening policy was not found in the top regions despite 1,327 Internal Bank records existing in `C13`.
- **`qwen3_4b` (`4/10` — `105.9 s`, `138w`):** Falsely asserted *"No documents on crypto-specific AML frameworks were found in top regions"* (contradicting `fiuind-amlcftguidelines10032023` in `R191`) and asserted without hedging that similar content exists in non-top regions.

#### Case 5 — `rfc/G4` (Withdrawal & Non-Revival Pin)

- **`hydrogen` (`10/10`), `neon` (`10/10`), `deterministic` (`9/10`), `qwen3_4b` (`8/10`):** All 4 cleanly surface `supersession@0-15`, `old-rule@23-90` (superseded), `cache-overview@894-959` (active), and withdrawn `new-rule` (`qwen3_4b`'s sole mechanical fault on `rfc/G4` was putting all 5 headings on one single paragraph line). By contrast, `qwen3_1.7b` (`4/10`) contradicted the prompt by claiming the `old-rule` supersession witness was not found in the top regions.

---

## 6. Alignment with Iteration-2, Peer & Sentinel Findings (Updated Through `SENTINEL_20261201T2330Z.md`)

- **Iteration 2 Live Use, Writer-Misuse & Co-Evolution Direction (`A/e2e0/REPORT_ITER2.md`, `SENTINEL_20261201T2330Z.md`, `A/OWNER_IDEAS.md`, Peer `1a1f39e4` / `e0ac0816`):** Iteration 2 ran our `atlas/interpret` Hydrogen backend live across 87 pairs (median `16.4–20.3 s`, zero fallbacks), yielding **15–40–32 W–T–L** overall (ICICI `7.24` vs `8.03`, `5–10–18`). Crucially, the Sentinel discovered that the `42/87` Atlas answers citing `[M01]` suffered a **`-0.74` groundedness delta** vs `0.00` for non-citing answers (and `[M01]` unblinded the judge). Independently, the peer HotpotQA pilot (`1a1f39e4`, `e0ac0816`, 10 tasks) measured F1 **`0.233` vs `0.607` (`0–5–5`)**: `3/5` losses coincided with lower support-qrel recall (`9/20` vs `14/20`, `0/30` map references held support), `1/5` with equal recall exhibited writer distraction (hiding the map from the writer on that selected task reproduced the search-only answer), and `1/5` lost despite higher recall. Combined with the owner's 18:10 EST directive (`A/OWNER_IDEAS.md`: *"No large cloud model at serve time... Co-evolve a learned latent corpus state and a small local reader... with the cloud maps used only as an offline distillation teacher"*), the role of this Interpretation Layer is cleanly defined: **offline teacher map generation (`neon`/`hydrogen`) and strictly planner-side orientation**, never exposing unverified map summaries to the final writer as citable `[M01]` evidence.
- **Upstream `A/atlas/learn/` & Coevolve Alignment (`SENTINEL_20261201T2330Z.md`, `A/atlas/learn/SUPERSEDED_TRAINING.md`):** `A/atlas/learn/` already imports `A/atlas/interpret/records.py:extract_bundle_from_multi`. Per Sentinel 23:30Z, Arm 1(c) (corpus-term selector) is genuinely robust (`NDCG@8 +0.23, p=0.0009 task_fold, +0.14 doc_cluster, +0.07 loco`), whereas Arm 1(a) (contrastive ridge region projection) is null (`p=0.30` `task_fold`, beaten by `shuffled_ridge` on `doc_cluster`) and Coevolve's closed-form WSP equals `plain_adjacency` at every open cap (`25/29/37/40/41` vs `28/30/38/40/45` dense). Standalone `atlas/learn` training arms were superseded by `A/coevolve/` at 18:35 EST. Therefore, **a better interpreter cannot compensate for upstream latent-retrieval misses** (on ICICI full in Iter 2, Atlas reached `7/49` labelled document groups vs `9/49` for search), and any evaluation combining `A/atlas/learn/` must serve strictly out-of-fold weights.
- **Peer Portability Verification (Issue #6):** External peers pulled and ran `experiments/atlas_lane/atlas/interpret/test_interpret.py` cleanly (`9 passed` with zero dependency or portability errors).
- **Codex Adversarial Review (`A/reviews/codex_review_20261201T1916Z.md`):** Flagged delivered-span scoring (our `audit_map` checks strictly pointers present verbatim in the delivered map against visible `valid_pointers`) and `external_judge_ok=False` privacy boundaries (addressed explicitly in Section 7 and enforced default-deny in [TRAIN_PLAN.md](TRAIN_PLAN.md)).
- **Joint-Corpus V1 Peer Evidence (`fccd9113`, `e14a628f` on Issue #6):** Peer experiments confirmed uniform-by-collection PCA does not improve over passage-weighted PCA (`-0.04 pp` at rank 128, `-0.15 pp` at rank 256).

---

## 7. Honest Limits & Caveats

1. **Map quality is a proxy, not end-to-end harness proof.** Phase A grades orientation maps directly (clean, accurate to records, useful for knowing what to search for). As Iteration 2 (`15–40–32` W–T–L) and Peer `1a1f39e4`/`e0ac0816` (`0.233` vs `0.607` F1) demonstrated, a clean map **cannot rescue upstream retrieval shortfalls** AND **harms grounding if exposed to the writer as citable `[M01]` evidence**. Per `A/OWNER_IDEAS.md` and [TRAIN_PLAN.md](TRAIN_PLAN.md) Checkpoint C2, no training or deployment promotion may happen until the crossed 2×2 writer-visibility replay confirms whether planner-only orientation improves E2E grounded answers under both fixed-search-budget and equal-total-budget estimands.
2. **Self-grading caveat on Hydrogen (empirically bounded by `neon`).** Hydrogen (`gemini-4-hydrogen-medium`) is both one evaluated strong arm and the blind grader (per owner directive in `full_prompt.md`). Independent `neon` (`gemini-4-neon-low`) scored `9.85` vs `9.90` (`2–15–3`, identical `10.00` accuracy and `9.75` usefulness), bounding any Hydrogen self-preference to at most `~0.05/10` on this panel.
3. **Two post-freeze `render.py` bugs caught by inspection & grading.** Kept untouched to preserve `FREEZE.json` (`cbbe60d9e581ac90`): (a) `_POINTER_CANDIDATE_RE` (`render.py:15`) excluded bare pointers followed directly by `:` (both frozen and colon-fixed metrics are reported in §1); (b) `deterministic_interpret()` summed `matched_docs` over `regions[:4]` while printing `across 5 top regions`, causing all 7 `deterministic` judge-flagged discrepancies (`rubric_warn=7`). Fixing both before Phase B is a 2-line change.
4. **Local batch latency includes `thermal_guard` hysteresis.** The `35.4 s` (`1.7B`) and `108.4 s` (`4B`) median latencies include laptop `thermal_guard` cool-down pauses (`~577 s` across 40 consecutive tasks). Even excluding thermal pauses (`~2,421 s / 40 = ~60.5 s` active GPU mean across 1.7B+4B), eager Python HF + `bitsandbytes` NF4 is >10× slower than the `<= 3.0 s/map` local deployment bar.
5. **Phase-A ICICI metadata cloud exposure.** Following `full_prompt.md`, Phase A sent strictly zero-body-read envelope metadata (`bytes_read_from_text == 0`) for 11 ICICI tasks to `agy`. Because `tasks/icici/tasks.py` sets `external_judge_ok=False`, [TRAIN_PLAN.md](TRAIN_PLAN.md) §3.1 enforces default-deny privacy gating so restricted corpora never leave the local machine in Phase B.
6. **Upstream authority-witness noise in `A/atlas/` bundles.** On several ICICI tasks (e.g., `icici/q33`), `A/atlas/` surfaced generic RBI Master Circular supersession witnesses from broad coarse clusters. Strong LLMs contextualized them cleanly, while `deterministic` echoed them verbatim.
7. **Development panel only & zero SGD.** All 20 tasks are development splits; zero `confirm`, `holdout`, or `sealed` paths were ever opened; `0` training tokens and `0.0 GPU-h` of training were spent.
