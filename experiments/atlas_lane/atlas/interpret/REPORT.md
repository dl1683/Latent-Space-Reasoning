# Atlas Interpretation Layer — Phase A Report (Zero SGD)

## 1. Result First

`[PHASE-A-LOCAL-AND-GRADES-PENDING: insert final 5-arm blind Hydrogen scoreboard, per-stage breakdown, latency/VRAM/token table, paired W-T-L, and final verdict immediately after local_gpu.py + benchmark.py grade complete.]`

**Zero training tokens (`training_tokens = 0`, `0.0 GPU-h` spent).** All 5 arms operate on the exact same 20 frozen, strictly latent-derived `RegionEvidenceBundle` inputs (`bytes_read_from_text == 0` verified on every aggregate and constituent map; `FREEZE.json` SHA-256 `50900445a0e46f73`).

---

## 2. Protocol & Frozen 20-Task Panel

- **Protocol freeze:** [FREEZE.json](FREEZE.json) (`sha256=50900445a0e46f73`), pinning all 7 source modules (`records.py`, `prompts.py`, `render.py`, `backends.py`, `local_gpu.py`, `grade_maps.py`, `benchmark.py`) and `C:/Users/devan/lsr_atlas_data/atlas_interpret_v1/bundles.json` (`sha256=08873a2cd2d25bd6`).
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
- **Five arms compared on identical bundles:**
  1. `deterministic` — zero-LLM structured control rendered directly from `RegionEvidenceBundle`;
  2. `hydrogen` — Antigravity `gemini-4-hydrogen-medium` via `agy --output-format stream-json` (zero tool steps verified);
  3. `neon` — Antigravity `gemini-4-neon-low` via `agy --output-format stream-json` (independent strong model mitigating Hydrogen-grading-Hydrogen self-preference bias);
  4. `qwen3_1.7b` — local `Qwen/Qwen3-1.7B` (`70d244cc`, bf16, `enable_thinking=False`, `gpu_queue` `main` worker, `<= 6.0 GB` eval VRAM);
  5. `qwen3_4b` — local `Qwen/Qwen3-4B` (`1cfa9a72`, 4-bit NF4 double-quant via `bitsandbytes`, `enable_thinking=False`, `gpu_queue` `main` worker, `<= 6.0 GB` eval VRAM).
- **Blind grading protocol (`grade_maps.py`):** All 100 maps (`5 arms x 20 tasks`) are graded in ONE pooled blind run by Hydrogen (`gemini-4-hydrogen-medium`) on `clean`, `accurate`, `useful`, and `overall` (0–10 integers), using `secrets`-generated opaque keys, arm/model leak rejection, and a strict invariant guaranteeing **distinct `task_id`s inside every 5-map batch** (preventing cross-arm anchoring). Mechanical grounding audit (`audit_map`) runs identically on every map.

---

## 3. Latent Extraction Cost (Shared Across All 5 Arms, 0 Body Bytes Read)

All latent bundle extraction ran on CPU in **41.13 s total** across the 20 tasks (`bytes_read_from_text == 0` on 20/20):

| Stage | Tasks | Median Query Encode | Median Latent Scan | Mean Consensus Regions | Mean Valid Pointers | Mean Envelope Terms |
|---|---:|---:|---:|---:|---:|---:|
| `stage0` | 5 | `123.2 ms` | `520.5 ms` | 4.8 | 17.0 | 8.8 |
| `rfc` | 5 | `60.1 ms` | `3.2 ms` | 4.2 | 12.6 | 13.6 |
| `icici` (4.73M units) | 10 | `37.1 ms` | `2,228.0 ms` | 5.0 | 29.4 | 16.0 |

*(Note: Task 1 `dolphin_alex/alex/015` included one-time Nomic encoder load `14.3 s` on CPU; warm encode is `37–123 ms`.)*

---

## 4. Main Phase-A Scoreboard, Latency, VRAM & Mechanical Grounding

`[PHASE-A-LOCAL-AND-GRADES-PENDING: insert complete 5-arm scoreboard, per-stage scores, paired W-T-L matrix, latency/VRAM/token table, and mechanical grounding table here.]`

---

## 5. Verbatim Side-by-Side Maps & Qualitative Failure Analysis

`[PHASE-A-LOCAL-AND-GRADES-PENDING: insert verbatim side-by-side maps and blind Hydrogen grades across all 5 arms on key cases: stage0/dolphin_alex/alex/015, rfc/G4, icici/q07, icici/q23, icici/q33, plus exact local small-model failure diagnosis feeding Phase B TRAIN_PLAN.md.]`

---

## 6. Alignment with Peer & Sentinel Findings

- **Opus Sentinel (`A/sentinel/SENTINEL_20261201T1936Z.md`):** Showed Iteration-1's null result was confounded because raw ~650-token maps were charged against the 2,048 evidence cap while hidden from the final writer, and warned against banning absence cues (which won G4/G4a). Our Interpretation Layer keeps every map cleanly around **200–250 words (`<= 300` hard cap)** so it can be metered separately and handed to BOTH planner and writer as citable `[M]` context, while preserving calibrated `"not found in the top regions"` hedging and explicit authority/withdrawal directives.
- **Codex Adversarial Review (`A/reviews/codex_review_20261201T1916Z.md`):** Flagged delivered-span scoring (our `audit_map` scores strictly pointers present verbatim in the delivered map against visible `valid_pointers`) and `external_judge_ok=False` privacy boundaries (addressed explicitly in Section 7 and enforced default-deny in [TRAIN_PLAN.md](TRAIN_PLAN.md)).
- **Owner 15:40 EST Map-Improvement Engine (`A/atlas/learn/`):** The newly landed `A/atlas/learn/` Arm-1 WSP engine already directly imports `A/atlas/interpret/records.py:extract_bundle_from_multi` and refines `RegionEvidenceBundle` via `MapImprover.improve_bundle()` (`0` SGD, `2.3–32.7 ms`, lifting region ranking `MRR 0.8371 -> 0.9116` and corpus-term `NDCG@8 0.4208 -> 0.6855`), while `A/e2e0/ITER2_PROTOCOL.md` consumes our callable `make_summarizer()` hook under a dedicated 900-token map allowance visible to both planner and final writer.
- **Joint-Corpus V1 Peer Evidence (`fccd9113`, `e14a628f` on Issue #6):** Peer experiments confirmed uniform-by-collection PCA does not improve over passage-weighted PCA (`-0.04 pp` at rank 128, `-0.15 pp` at rank 256), reinforcing that orientation quality gains come from clean envelope synthesis, authority surfacing, and loop-supervised WSP/distillation rather than reweighting global linear projections.

---

## 7. Honest Limits & Caveats

1. **Map quality is a proxy, not end-to-end harness proof.** Phase A grades orientation maps directly (clean, accurate to records, useful for knowing what to search for) — it does **not** yet wire the Interpretation Layer into `A/e2e0/` (owned by the Codex integrator) to measure downstream grounded answer quality. Per `A/OWNER_IDEAS.md` and [TRAIN_PLAN.md](TRAIN_PLAN.md) Checkpoint C2, any deployment or training promotion must be decided by end-to-end Iteration-2 loop outcomes under both fixed-search-budget and equal-total-budget estimands.
2. **Self-grading caveat on Hydrogen.** Hydrogen (`gemini-4-hydrogen-medium`) is both one of the evaluated strong arms and the blind grader (per owner directive in `full_prompt.md`). Including `neon` (`gemini-4-neon-low`) as an independent strong comparator directly tests for Hydrogen self-preference; any small `hydrogen` vs `neon` gap must be read with that caveat.
3. **Phase-A ICICI metadata cloud exposure.** Following `full_prompt.md`'s instruction to compare cloud and local interpreters on a common 20-task panel spanning Stage 0, RFC, and ICICI with Hydrogen grading, Phase A sent strictly zero-body-read envelope metadata (`bytes_read_from_text == 0`) for the 10 ICICI tasks + 1 Stage-0 ICICI task to `agy`. However, `tasks/icici/tasks.py` sets `external_judge_ok=False` for ICICI; Phase B ([TRAIN_PLAN.md](TRAIN_PLAN.md) §3.1) enforces default-deny privacy gating so restricted corpora run 100% locally.
4. **Upstream authority-witness noise in `A/atlas/` bundles.** On several ICICI tasks (e.g., `icici/q33` crypto/VDA), `A/atlas/` surfaced generic RBI Master Circular supersession witnesses from broad coarse regions (such as Loans & Advances or UCB Investments). Strong LLMs (`hydrogen`, `neon`) contextualized them cleanly, while `deterministic` echoed them verbatim — underscoring why upstream WSP witness/region relevance scoring (`A/atlas/learn/`) pairs naturally with this layer.
5. **Development panel only & zero SGD.** All 20 tasks are development splits; no `confirm`, `holdout`, or `sealed` path was ever opened; `0` training tokens and `0.0 GPU-h` of training were used.
