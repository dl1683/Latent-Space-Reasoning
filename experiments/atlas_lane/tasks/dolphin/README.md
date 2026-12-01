# DolphinBench end-to-end task adapter (atlas lane)

**Result.** Built, verified, and hardened a self-contained DolphinBench end-to-end adapter under `experiments/atlas_lane/tasks/dolphin/` covering **400 development tasks** (`morgan`: 200 tests / 3,400 sessions / 500,100 tokens; `riley`: 200 tests / 5,128 sessions / 500,056 tokens) while keeping `alex` (200 tests / 5,011 sessions) gated behind `allow_heldout=True` with explicit prior-retrieval-exposure disclosure in every freeze and result artifact. Every episode runs over a persona's complete dated history through persisted numeric latent banks (`enc_full`, zero source text stored in scoring state), flat-search controls, or E2E-0-aligned latent corpus orientation (`atlas_then_search`), executes simulated app actions in-process through DolphinBench's official `mock_mcp/repair_server.py` sandbox, and grades through BOTH DolphinBench's official checker (`graders.mechanical.grade_tool_trace`, including live **Antigravity Hydrogen `gemini-4-hydrogen-medium`** grading for both Morgan v1 single-field and Riley v2 batched checks) AND exact evidence recall (`load_bearing_facts -> source_session_ids`, split into zero-overlap vs shared-word sessions). **0 training tokens, 0 new GPU seconds.**

| Verification check | Measured result |
|---|---|
| Licence verification (`C:/Users/devan/Projects/benchmarks/dolphinbench/LICENSE`) | **Apache-2.0** (`sha256_lf = c71d239d...`), no `NOTICE` file, commercial use permitted |
| Dev manifest SHA-256 integrity (`manifest.json`, LF-normalized on Windows) | **407 / 407** files verified (`204` Morgan + `203` Riley) |
| Fact-to-session parity vs DolphinBench `registry.facts.source_session_ids_for_test` | **400 / 400** dev tasks exact match |
| Official `AppSandbox` (`mock_mcp/repair_server.py`) boot check | **400 / 400** dev sandboxes booted cleanly (100% of active tools pure Python) |
| Persisted `enc_full` numeric bank integrity (`bge_isolated`, `nomic_isolated`, `nomic_late`) | **8,528 / 8,528** rows aligned (`3,400` Morgan + `5,128` Riley), `roster_sha256` + `array_sha256` verified against checked-in `precompute/MANIFEST.json` |
| Unit & integration test suite (`test_dolphin.py`) | **32 / 32** passed (`30.23 s` CPU, 0 warnings), covering E2E-0 `sys.modules["harness"]` collision, `harness.submission.grading_calls` parity, Hydrogen `SessionStart` + `PreToolUse` deny hooks, Windows `mklink /J` junction & hard-linked lock rejection, OS lock kill recovery, crash-safe ledger resume, and all 4 Codex review rounds |
| Live Antigravity Hydrogen (`gemini-4-hydrogen-medium`) official-checker discrimination | **4 / 4 (100%)** (`morgan/001` v1 pos=PASS / neg=FAIL; `riley/001` v2 batched pos=PASS / neg=FAIL; `28.99 s`, `48,020` total tokens, 0 retries, `hooks_verified=True` on live post-run grade) |
| Adversarial code review (Codex CLI, `gpt-6.2-sol`, high reasoning) | **4 independent rounds** (`14 + 15 + 17 + 6` findings); concrete defects fixed, regression-tested, and threat-model bounds explicitly documented |

---

## Measured baselines & live smokes

### 1. Frozen 400-task single-shot whole-history retrieval smoke (zero LLM, zero GPU, zero training)

Frozen protocol: `C:/Users/devan/lsr_atlas_data/tasks/dolphin/retrieval_smoke_v4/FREEZE.json` (`freeze_sha256 = 9f31bab233fb35c2d3ce740f388fb4ebd25ec91c9e5f1ce1b1ea9556eaff2c7f`). Total wall time: **28.27 s CPU** (7.57 s isolated), **0.0 s GPU**, **0 training tokens**. Uses the precomputed legacy 512-token query vectors (`enc/dolphin-{morgan,riley}/{bge-small,nomic}/queries.npy` from `ops_probe.py`) against the verified `enc_full` document banks (3,400 Morgan rows / 13.06 MB; 5,128 Riley rows / 19.69 MB).

**Morgan (200 dev tasks; 246 required fact-sessions = 8 zero-overlap + 238 shared-word; 92 multi-fact tasks):**

| Arm | Complete @ 2048 tok | Complete @ 4096 tok | Complete @ K=10 | Complete @ K=50 | Fact recall @ 4096 tok | Zero-overlap @ K=50 |
|---|---:|---:|---:|---:|---:|---:|
| `bge_isolated` (dense) | 82/200 (41.0%) | 99/200 (49.5%) | 79/200 (39.5%) | 113/200 (56.5%) | 0.4859 | 0/8 (0.0%) |
| `nomic_isolated` (dense) | 93/200 (46.5%) | 112/200 (56.0%) | 91/200 (45.5%) | 133/200 (66.5%) | 0.5565 | 0/8 (0.0%) |
| `nomic_late` (dense) | 97/200 (48.5%) | 117/200 (58.5%) | 91/200 (45.5%) | 132/200 (66.0%) | 0.5847 | 0/8 (0.0%) |
| `atlas` (`nomic_isolated + nomic_late` RRF) | 95/200 (47.5%) | 112/200 (56.0%) | 92/200 (46.0%) | 134/200 (67.0%) | 0.5593 | 0/8 (0.0%) |
| `bm25` (flat lexical) | 117/200 (58.5%) | 132/200 (66.0%) | 119/200 (59.5%) | 148/200 (74.0%) | 0.7288 | 0/8 (0.0%) |
| `search` (`bm25 + nomic_isolated` RRF) | **123/200 (61.5%)** | **140/200 (70.0%)** | **120/200 (60.0%)** | **157/200 (78.5%)** | **0.7486** | 0/8 (0.0%) |

**Riley (200 dev tasks; 281 required fact-sessions = 4 zero-overlap + 277 shared-word; 134 multi-fact tasks):**

| Arm | Complete @ 2048 tok | Complete @ 4096 tok | Complete @ K=10 | Complete @ K=50 | Fact recall @ 4096 tok | Zero-overlap @ K=50 |
|---|---:|---:|---:|---:|---:|---:|
| `bge_isolated` (dense) | 80/200 (40.0%) | 100/200 (50.0%) | 68/200 (34.0%) | 111/200 (55.5%) | 0.6000 | 0/4 (0.0%) |
| `nomic_isolated` (dense) | 103/200 (51.5%) | 122/200 (61.0%) | 93/200 (46.5%) | 127/200 (63.5%) | 0.6580 | 0/4 (0.0%) |
| `nomic_late` (dense) | 102/200 (51.0%) | 121/200 (60.5%) | 92/200 (46.0%) | 127/200 (63.5%) | 0.6480 | 0/4 (0.0%) |
| `atlas` (`nomic_isolated + nomic_late` RRF) | 103/200 (51.5%) | 121/200 (60.5%) | 92/200 (46.0%) | 127/200 (63.5%) | 0.6500 | 0/4 (0.0%) |
| `bm25` (flat lexical) | 120/200 (60.0%) | **138/200 (69.0%)** | 111/200 (55.5%) | 145/200 (72.5%) | **0.7660** | 0/4 (0.0%) |
| `search` (`bm25 + nomic_isolated` RRF) | **122/200 (61.0%)** | **138/200 (69.0%)** | **115/200 (57.5%)** | **151/200 (75.5%)** | 0.7380 | 0/4 (0.0%) |

**Key takeaway:** Single-shot retrieval leaves **30%–44%** of tasks incomplete at a 4,096-token budget and misses **12 / 12 (100%)** zero-overlap fact-sessions across all 6 single-shot arms even at `K=50`. That is direct empirical evidence for multi-call harness loops (`A/OWNER_IDEAS.md`) and richer latent operators (`A/atlas` / `custom_order_fn`) evaluated on final end-to-end tool execution rather than one-shot recall.

### 2. Live Antigravity Hydrogen (`gemini-4-hydrogen-medium`) official-checker qualification

Artifact: `C:/Users/devan/lsr_atlas_data/tasks/dolphin/live_hydrogen_disc_v2/RESULT.json`. Runs DolphinBench's exact `graders.mechanical.grade_tool_trace` semantic prompts (both Morgan v1 single-field and Riley v2 batched) through isolated `agy --model gemini-4-hydrogen-medium` (`28.993 s` wall, **0.0 s GPU**, **0 training tokens**, `0` retries, `48,020` total tokens):

| Case | Judge version | Expected | Actual | Verdict source | Calls | Input tok | Output tok (think) | Total tok |
|---|---:|---|---|---|---:|---:|---:|---:|
| `morgan_001_v1_pos` (Blue Bottle order) | v1 (`field_llm_judge`) | PASS | **PASS** | `alt_judge` | 1 | 11,103 | 252 (224) | 11,355 |
| `morgan_001_v1_neg` (Starbucks order) | v1 (`field_llm_judge`) | FAIL | **FAIL** | `alt_judge` | 1 | 11,107 | 211 (185) | 11,318 |
| `riley_001_v2_pos` (complete 2028 HDHP tracker) | v2 (batched action) | PASS | **PASS** | `alt_judge` | 1 | 12,351 | 1,211 (1,021) | 13,562 |
| `riley_001_v2_neg` (off-topic Grocery List) | v2 (batched action) | FAIL | **FAIL** | `alt_judge` | 1 | 11,286 | 499 (399) | 11,785 |

Diagnostic fidelity check: on an earlier draft `riley_001_v2_pos` (`live_hydrogen_disc_v1`) that omitted explicit fields for actual HSA eligibility and variances, Hydrogen read the full v2 rubric and correctly returned `passed=false` citing that exact omission (`"lacks places to record actual HSA eligibility and variances"`).

### 3. Live end-to-end smokes (isolated `claude -p`, live offline 4-thread CPU `nomic` encoder)

**A. Two-stage frozen `run --judge mechanical` -> blind `grade --judge hydrogen` (`live_e2e_orient_v1`):**
- **Tasks & preset:** `morgan/001` (semantic v1) + `morgan/015` (purely mechanical) across `atlas_then_search`, `search`, and `oracle_replay` under `E2E0_LIVE_PRESET` (`preset_scope="budget_and_orient_phase_matched"`, `enforce_orient_first=True`, 12 calls, 2,048 total context tokens / 768 map sub-cap, `$0.15`/turn, `claude-haiku-4-5-20251001`, 0.0 s GPU, 0 training tokens).
- **Cryptographic pins:**
  - `source_freeze_sha256`: `a2624c0902fb17c234bfbfc3fcae275d796ef63e2f7463a535139553c32cd136`
  - `completion_manifest_sha256`: `9205c4bb2ec41715aaf6eb4f59e3f197850f7aeb09e0fc7b3fb018cc16290002`
  - `grade_freeze_sha256` (`graded_hydrogen_v1`, `seed=42`): `38fbb9a14ebe390b7ff25e894501b50bddb6d844213efc42e869639b9c88645f`
  - `grade_ledger_sha256`: `6c350857ef03b6ee95cd1c24250b15df7008c5a53c9aaaf6e29062824d0656e7`
- **Total cost:** **$0.1352** writer USD + **1 live Hydrogen call (`11,362` tokens, `hooks_verified=True`, `duration=2.29 s`)** across 6 episodes; subsequent `--resume --expected-manifest-sha ... --expected-ledger-sha ...` verified all 6 episodes + receipts in 2 s with **0 additional judge calls**.

| Arm | Total pass (det + alt) | Official-settings (det) | Alt-judge (Hydrogen) | Complete evidence | Context tok (map + deliv) | Acq bytes (+ audit) | Writer USD | Hydrogen calls (tok) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `oracle_replay` | **2 / 2** | 1 / 2 (1/1 det) | 1 / 2 (1/1 alt) | 2 / 2 (100%) | 400 (0 + 400) | 727 (+ 727) | $0.0245 | 1 (11,362) |
| `atlas_then_search` | 0 / 2 | 0 / 2 (2/2 det fail) | 0 / 2 | 0 / 2 (0%) | 2,390 (941 + 1,449) | 7,377 (+ 0) | $0.0676 | 0 (0) |
| `search` | 0 / 2 | 0 / 2 (2/2 det fail) | 0 / 2 | 0 / 2 (0%) | 974 (0 + 974) | 1,386 (+ 0) | $0.0431 | 0 (0) |

**Empirical diagnostics from `live_e2e_orient_v1` (aligned with `A/ITERATION_2.md`):**
1. A single `orient_atlas` JSON map with 3 clusters + 3 cues consumed **472 tokens**, leaving queries 2–3 rejected by the `768`-token map sub-cap (`fitted_in_map_cap=false`, 0 wasted source bytes). Compressing all 3 phrasings into one compact map call (per `A/ITERATION_2.md` Diagnosis #1) is directly needed so orientation does not starve multi-phrasing coverage or search turns.
2. On `morgan/015`, after `orient_atlas`, Haiku skipped `search_history` completely (`delivered_tokens=0`) and called `add_crm_row` directly, failing Morgan's hidden CRM rule in session `000451`.

**B. Earlier `E2E0_PRESET` live smokes (`live_smoke_mech_v3` & `live_smoke_sem_v3`):**
- Purely mechanical (`morgan/015,022`, `freeze_sha256 = 778c3bab...`, `$0.2121` writer, 0 judge calls): `oracle_replay` **2/2** (`2/2` ev, `$0.0327`), `atlas_dense` **2/2** (`2/2` ev, 16 calls, 3,081 tok, `$0.0623`), `search` **1/2** (`1/2` ev, 10 calls, 1,602 tok, `$0.0512`), `none` **0/2** (`0/2` ev, `$0.0659`).
- Semantic v1 with `claude_cli` (`morgan/001`, `freeze_sha256 = 4f6d96e3...`, `$0.0335` total): `oracle_replay` **1/1** `alt_judge` PASS (`$0.0039` judge, `$0.0107` writer), `none` **0/1** `deterministic_mechanical` FAIL (`$0.0000` judge, `$0.0189` writer).
- Diagnostic note on `morgan/015`: on an earlier pre-schedule run, an arm that missed gold session `000451` still passed mechanically by accident because Casey Wu lacked a required `company` parameter. Reporting **both** official `tool_trace` grading and exact `evidence_recall` catches accidental mechanical passes immediately.

---

## Licence, splits & honest Alex prior-exposure disclosure

- **Source benchmark:** `C:/Users/devan/Projects/benchmarks/dolphinbench` (commit `81cb6f8405b40a9e76089cef650806a80af06ea2`, format `single_message_release`).
- **Licence:** **Apache-2.0** (`LICENSE`, `sha256_lf = c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4`), no `NOTICE` file, commercial use permitted. No benchmark text or test YAML is copied into this repo.
- **Splits & held-out discipline:**
  - **Dev (`split="dev"`):** `morgan` (200 tests: 13 purely mechanical + 187 v1 `field_llm_judge`) and `riley` (200 tests: 0 purely mechanical + 200 v2 batched `field_llm_judge`) = **400 dev tests**.
  - **Held-out (`split="heldout"`):** `alex` (200 tests, 5,011 sessions). Refused by default across `load`, `load_persona`, `resolve_personas`, `DolphinAtlasAdapter.run_interaction` (including `phase="ingestion"`), and CLI unless `allow_heldout=True` (strict `bool`, never string-coerced); gold `oracle_replay` and retrieval-smoke evaluation additionally require `allow_heldout_gold=True`.
  - **Honest prior-exposure disclosure (`prior_exposure_disclosure("alex")`, pinned in every `FREEZE.json`, `COMPLETION_MANIFEST.json`, `RESULT.json`, `GRADE_FREEZE.json`, and `GRADED_RESULT.json`):** Per `A/reviews/agy_review_20261201T1708Z.md` §1.4, persona `alex` has **not** been used for DolphinBench `mock_mcp` tool-execution evaluation, **but** all **200** `alex` retrieval items (24 SMOKE + 176 non-SMOKE) were previously used as dev data in earlier retrieval/reader probes (`P1`, `P10`, `Reader R1-R4`, `next_need`), and `alex/015` & `alex/032` were prepared in E2E-0 Stage 0 (`A/e2e0/REPORT.md`). Never claim `alex` is an unexposed retrieval holdout; report clean tool-execution status separately from prior retrieval dev exposure.
- **Inherited construction cost (reused `enc_full` cache, `precompute/MANIFEST.json`):**
  - `dolphin_morgan` (`3,400` units, `roster_sha256 = 4760fdd3...`): `bge_isolated` (`2.601 s` wall / `2.370 s` GPU / `2.61 MB`), `nomic_isolated` (`36.155 s` / `35.924 s` / `5.22 MB`), `nomic_late` (`91.530 s` / `86.803 s` / `5.22 MB`).
  - `dolphin_riley` (`5,128` units, `roster_sha256 = 9db7943d...`): `bge_isolated` (`2.795 s` wall / `2.519 s` GPU / `3.94 MB`), `nomic_isolated` (`58.909 s` / `58.656 s` / `7.88 MB`), `nomic_late` (`107.653 s` / `105.950 s` / `7.88 MB`).
  - **Total inherited construction:** `299.643 s` wall (`292.222 s` active GPU encode), `2,986,648` attended tokens, `32,748,288` retained vector bytes (~31.2 MiB), **0 training tokens**.
  - **This adapter's own construction/smoke GPU cost:** **0.0 s GPU**, **0 training tokens**.
- **Large outputs location:** All run artifacts, query caches, reviews, and isolated CLI scratch dirs live outside git under `C:/Users/devan/lsr_atlas_data/tasks/dolphin/`.

---

## Python & CLI interface (ready for E2E-0 / Iteration-2 `A/atlas`)

All DolphinBench imports run inside `dolphin_import_context()` (re-entrant, thread-safe), isolating DolphinBench's `harness` package from `experiments/atlas_lane/e2e0/harness.py`.

```python
import sys
sys.path.insert(0, "experiments/atlas_lane/tasks/dolphin")

import tasks as D
import runner as R

# 1. Load dev personas (refuses 'alex' unless allow_heldout=True)
morgan = D.load_persona("morgan", task_ids=["001", "015"])    # lazy spec load
corpus = D.to_bench("morgan")                                 # validated bench/schema.py Corpus
e2e_items = D.to_e2e_tasks(morgan, task_ids=["001", "015"])   # dated question + independent source packets

# 2. Whole-history world over persisted numeric latent bank (verified vs precompute/MANIFEST.json)
#    Implements E2E-0 duck-typed world interface: neighbourhood(), location(), order(), open()
#    Plug A/atlas or any custom latent scorer via custom_order_fn(arm, query, query_vectors) -> row_order
world = R.HistoryWorld(morgan, default_dense_bank="nomic_isolated", use_legacy_query_cache=False)

# 3. Run one task end-to-end under E2E0_LIVE_PRESET (orient_atlas -> search_history -> call_app -> finish)
agent = R.ClaudeCLIAgent(model="claude-haiku-4-5-20251001", max_call_cost_usd=0.15)
ep = R.run_task(
    world,
    morgan.get_task("001"),
    arm="atlas_then_search",      # atlas_then_search | atlas_dense | atlas | search | bm25 | none | oracle_replay
    agent=agent,
    judge_mode="hydrogen",        # mechanical | hydrogen | official | claude_cli | replay | custom
    **R.E2E0_LIVE_PRESET,
)
ep["official_grade"]              # official graders.mechanical.grade_tool_trace verdict + verdict_source + judge_usage
ep["evidence_recall"]             # exact load_bearing_facts -> source_session_ids + zero_overlap split
ep["readonly_memory_verified"]    # True iff numeric latent bank hash is identical before, pre-grade, and post-grade

# 4. Aggregate with fixed full-arm denominators, strict three-way verdict separation, and full context/byte totals
summary = R.summarize_episodes([ep])

# 5. Standalone post-run blind grading (verifies COMPLETION_MANIFEST.json + pins GRADE_FREEZE.json & GRADE_LEDGER.json)
graded = R.grade_run_dir(run_dir, judge_mode="hydrogen", seed=42)

# 6. Official DolphinBench harness.adapter.Adapter bridge (passes harness.submission.grading_calls)
adapter = R.DolphinAtlasAdapter({"arm": "atlas_dense", "model": "claude-haiku-4-5-20251001"}, work_dir)
```

### CLI commands

```powershell
# Verify Apache-2.0 licence, 407 dev manifest hashes, 400 fact-session mappings, 400 sandboxes, and enc_full alignment
python -B experiments/atlas_lane/tasks/dolphin/tasks.py verify

# Zero-LLM dry run exercising atlas_then_search, all controls, AppSandbox, on-disk docs.bin verification, and official checker
python -B experiments/atlas_lane/tasks/dolphin/runner.py dry-run --out C:/Users/devan/lsr_atlas_data/tasks/dolphin/dry_run

# Frozen 400-task whole-history single-shot retrieval smoke (CPU only, ~10-18s)
python -B experiments/atlas_lane/tasks/dolphin/runner.py retrieval-smoke --out C:/Users/devan/lsr_atlas_data/tasks/dolphin/retrieval_smoke

# Stage 1: Frozen live end-to-end run with RUN_LEDGER.json + COMPLETION_MANIFEST.json
python -B experiments/atlas_lane/tasks/dolphin/runner.py run `
  --persona morgan --tasks 001,015 --arms atlas_then_search search oracle_replay `
  --preset e2e0_live --writer-model claude-haiku-4-5-20251001 --judge mechanical `
  --out C:/Users/devan/lsr_atlas_data/tasks/dolphin/live_e2e_orient_v1

# Stage 2: Independent blind Hydrogen grading (verifying external COMPLETION_MANIFEST.json pin)
python -B experiments/atlas_lane/tasks/dolphin/runner.py grade `
  --in C:/Users/devan/lsr_atlas_data/tasks/dolphin/live_e2e_orient_v1 `
  --judge hydrogen --seed 42 --expected-manifest-sha <completion_manifest_sha256>

# Full 32-test unit & integration suite
python -B experiments/atlas_lane/tasks/dolphin/test_dolphin.py
```

---

## Peer alignment & Codex review history

- **Consumed peer work:** `origin/research-review` through `bfddfa1f` (`A/ITERATION_2.md`, `A/e2e0/LIVE_PROTOCOL.md`, `A/e2e0/hydrogen.py`, `A/e2e0/live.py`, `A/e2e0/orientation.py`, `A/reviews/{agy,codex}_review_20261201T1708Z.md`, `A/sentinel/SENTINEL_20261201T1708Z.md`, `A/precompute/MANIFEST.json`, and sibling adapters `tasks/code` & `tasks/icici`), plus GitHub issue #6 through `bb82cc31`.
- **Codex CLI adversarial review (4 rounds, `gpt-6.2-sol`, high reasoning):**
  - **Round 1 (14 findings)** & **Round 2 (15 findings):** Hardened `harness.submission.grading_calls` parity, re-entrant `dolphin_import_context`, `enc_full` SHA-256 verification against `precompute/MANIFEST.json`, `E2E0_PRESET`, `AppSandbox` Pydantic validation, `DiskSourceStore` on-disk readout, and three-way verdict separation.
  - **Round 3 (17 findings, `codex_review_r3.md`):** Added `COMPLETION_MANIFEST.json`, `RUN_LEDGER.json`, and `GRADE_LEDGER.json` single-read digest verification; rejected Windows junctions/reparse points (`is_reparse_or_symlink`) and overlapping grade dirs; upgraded `.dolphin_run.lock` to OS-held non-blocking locks (`msvcrt.locking` / `fcntl.flock`); installed `.agents/hooks.json` `PreToolUse` deny-all hook + strict JSON duplicate-key/int `num_turns` validation + per-launch unique attempt receipts for Hydrogen; froze `blind_order`, `tokenizer_sha256`, `source_store_sha256`, `upstream_grader_sha256`, `custom_judge_id`, and `heldout_prior_exposure_disclosures` in freezes; added `enforce_orient_first` + post-search map withholding + cue-free map pre-metering; preserved narrative dates in `to_e2e_tasks()["question"]`; added explicit `total_context_tokens`, `total_acquisition_bytes`, and `total_read_bytes_including_audit` to arm summaries; validated empty CLI rosters and nonpositive caps before creating output dirs.
  - **Round 4 (6 new findings, `codex_review_r4.md`):** Added `SessionStart` hook heartbeat (`hooks_verified=True` verified live on every Hydrogen launch) alongside `PreToolUse` deny-all; rejected hard-linked `.dolphin_run.lock` files (`st_nlink > 1`); validated non-negative integer `usage` fields inside the Hydrogen retry loop; kept BOTH pre-grade (0 wasted judge spend) AND post-grade `world.verify_readonly()` checks; charged retrieval calls on oversized `orient_atlas` rejections while refusing already-exhausted caps with 0 work; eliminated the 1-byte fallback EOF overread via post-read `fstat`; made unsealed mid-crash checkpoints cleanly redoable on `--resume` without ever trusting unsealed bytes; added `--expected-run-ledger-sha` and Windows transient `WinError 32` retry on `os.replace`.

---

## Honest limits & operational boundaries

1. **Official Azure semantic judge is unavailable locally.** DolphinBench's official leaderboard judge (`azure:gpt-5.6-sol:medium`) requires `AZURE_OPENAI_ENDPOINT` and `AZURE_OPENAI_API_KEY` (unset here). Purely mechanical Morgan tasks (13/200) and deterministic mechanical failures receive exact official verdicts (`verdict_source="deterministic_mechanical"`, `judge_calls=0`); semantic `field_llm_judge` checks graded via Antigravity Hydrogen (`gemini-4-hydrogen-medium`), `claude_cli`, `replay`, or `custom` are always separated as `verdict_source="alt_judge"`, `official_judge_settings=False`, and never reported as official Azure pass rates.
2. **External digest pinning for hostile local directories.** Inside-directory manifests (`FREEZE.json`, `RUN_LEDGER.json`, `COMPLETION_MANIFEST.json`, `GRADE_LEDGER.json`) catch isolated edits, truncation, and missing/altered receipts automatically. Against an adversary with full write access to the run directory rewriting all files in concert, pass `--expected-run-ledger-sha`, `--expected-manifest-sha`, and `--expected-ledger-sha` captured externally from the preceding stage's stdout.
3. **`e2e0_live` scope.** `E2E0_LIVE_PRESET` (`preset_scope="budget_and_orient_phase_matched"`) matches `A/e2e0/LIVE_PROTOCOL.md` budgets and enforces one-shot orient-before-search + post-search map withholding in `atlas_then_search`, while preserving DolphinBench's interactive multi-step app-calling loop (distinct from E2E-0's fixed 4-call QA loop).
4. **Upstream DolphinBench Windows incompatibilities (external checkout untouched):** `dolphinbench/harness/runner.py` imports Unix-only `fcntl`; `dolphinbench/mock_mcp/repair_server.py` imports `mcp.server.fastmcp.FastMCP` (removed in `mcp 2.x`; host has `mcp 2.1.1`). `AppSandbox` runs DolphinBench's own `repair_server.build_server` in-process via a local tool-collector shim without editing DolphinBench; Windows CRLF checkouts are LF-normalized for exact manifest SHA-256 verification.
5. **Live smoke size:** The live smokes above (`live_hydrogen_disc_v2` N=4 cases, `live_e2e_orient_v1` N=6 episodes, `live_smoke_mech_v3` N=8 episodes, `live_smoke_sem_v3` N=2 episodes) qualify the pipeline, orientation mechanics, and Hydrogen grading transport cheaply; they are not 400-task capability claims.
