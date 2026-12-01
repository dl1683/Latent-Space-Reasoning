# DolphinBench end-to-end task adapter (atlas lane)

**Result.** Built and verified a self-contained DolphinBench end-to-end adapter under `experiments/atlas_lane/tasks/dolphin/` covering **400 development tasks** (`morgan`: 200 tests / 3,400 sessions / 500,100 tokens; `riley`: 200 tests / 5,128 sessions / 500,056 tokens) while keeping `alex` (200 tests / 5,011 sessions) strictly held out. Every episode runs over a persona's whole history through persisted numeric latent banks (`enc_full`, zero source text stored in scoring state) or flat-search controls, executes simulated app actions in-process through DolphinBench's official `mock_mcp/repair_server.py` sandbox, and grades through BOTH DolphinBench's official checker (`graders.mechanical.grade_tool_trace`) AND exact evidence recall (`load_bearing_facts -> source_session_ids`, split into zero-overlap vs shared-word sessions). **0 training tokens, 0 new GPU seconds.**

| Verification check | Measured result |
|---|---|
| Licence verification (`C:/Users/devan/Projects/benchmarks/dolphinbench/LICENSE`) | **Apache-2.0** (`sha256_lf = c71d239d...`), no `NOTICE` file, commercial use permitted |
| Dev manifest SHA-256 integrity (`manifest.json`, LF-normalized on Windows) | **407 / 407** files verified (`204` Morgan + `203` Riley) |
| Fact-to-session parity vs DolphinBench `registry.facts.source_session_ids_for_test` | **400 / 400** dev tasks exact match |
| Official `AppSandbox` (`mock_mcp/repair_server.py`) boot check | **400 / 400** dev sandboxes booted cleanly (100% of active tools pure Python) |
| Persisted `enc_full` numeric bank integrity (`bge_isolated`, `nomic_isolated`, `nomic_late`) | **8,528 / 8,528** rows aligned (`3,400` Morgan + `5,128` Riley), `roster_sha256` + `array_sha256` verified against checked-in `precompute/MANIFEST.json` |
| Unit & integration test suite (`test_dolphin.py`) | **24 / 24** passed (`54.17 s` CPU), including E2E-0 `sys.modules["harness"]` collision, `harness.submission.grading_calls` parity, vector/roster tamper rejection, replay provenance, and round-2 review regressions |
| Adversarial code review (Codex CLI, `gpt-6.2-sol`, high reasoning) | **2 independent rounds** (14 + 15 findings); all fixed and regression-tested |

---

## Measured baselines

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

**Key takeaway:** Single-shot retrieval leaves **30%–44%** of tasks incomplete at a 4,096-token budget and misses **12 / 12 (100%)** zero-overlap fact-sessions across all 6 single-shot arms even at `K=50`. That is direct empirical evidence for multi-call harness loops (`A/OWNER_IDEAS.md`) and richer latent operators (`custom_order_fn`) evaluated on final end-to-end tool execution rather than one-shot recall.

### 2. Live end-to-end smoke runs (isolated `claude -p`, live offline CPU `nomic` encoder, official checker)

All live episodes ran under `E2E0_PRESET` (`((3,2),(2,3))` two-round search schedule, 2,048 evidence-token cap, 12 candidate scan limit, `$0.15` per-turn cap, strict citations, `use_legacy_query_cache=False`, 4 CPU threads, `claude-haiku-4-5-20251001`), with `readonly_all_verified = true` across every episode (`0.0 s` GPU, `0` training tokens).

**A. Purely mechanical tasks (`morgan/015,022`, `--judge mechanical` -> 100% deterministic official grading, 0 LLM judge calls):**
Frozen protocol: `C:/Users/devan/lsr_atlas_data/tasks/dolphin/live_smoke_mech_v3/FREEZE.json` (`freeze_sha256 = 778c3bab541b01e0a09549089dad4222df95bb6c6c682d5990ee3186278b784d`). Total cost: **$0.2121** (`$0.0000` judge).

| Arm | Official pass (deterministic) | Complete evidence | History calls | Delivered tokens | Verified bytes | Writer cost (USD) |
|---|---:|---:|---:|---:|---:|---:|
| `oracle_replay` (gold control) | **2 / 2 (100%)** | 2 / 2 (100%) | 0 | 315 | 370 | $0.0327 |
| `atlas_dense` (`nomic_isolated`) | **2 / 2 (100%)** | 2 / 2 (100%) | 16 | 3,081 | 8,815 | $0.0623 |
| `search` (`bm25 + nomic` RRF) | 1 / 2 (50%) | 1 / 2 (50%) | 10 | 1,602 | 1,914 | $0.0512 |
| `none` (no history) | 0 / 2 (0%) | 0 / 2 (0%) | 0 | 0 | 0 | $0.0659 |

**B. Semantic task with live alternative judge (`morgan/001`, `--judge claude_cli --judge-model claude-haiku-4-5-20251001`):**
Frozen protocol: `C:/Users/devan/lsr_atlas_data/tasks/dolphin/live_smoke_sem_v3/FREEZE.json` (`freeze_sha256 = 4f6d96e30dc7b8c8db793187954571f508447d297fedb45c9692aeb6216f6470`). Total cost: **$0.0335** (`$0.0296` writer + `$0.0039` judge).

| Arm | Verdict source | Official-settings pass | Alt-judge pass | Complete evidence | Judge cost (USD) | Writer cost (USD) |
|---|---|---:|---:|---:|---:|---:|
| `oracle_replay` | `alt_judge` (`claude_cli:haiku`) | 0 / 1 (N/A) | **1 / 1 (100%)** | 1 / 1 (100%) | $0.0039 | $0.0107 |
| `none` | `deterministic_mechanical` | 0 / 1 (0%) | 0 / 1 (N/A) | 0 / 1 (0%) | $0.0000 | $0.0189 |

Note on `morgan/015` diagnostic value: on an earlier pre-schedule run, an arm that missed gold session `000451` still passed `morgan/015` mechanically by accident because Casey Wu lacked a required `company` parameter. Reporting **both** official `tool_trace` grading and exact `evidence_recall` catches accidental mechanical passes immediately.

---

## Licence & data provenance

- **Source benchmark:** `C:/Users/devan/Projects/benchmarks/dolphinbench` (git commit `81cb6f8405b40a9e76089cef650806a80af06ea2`, release format `single_message_release`).
- **Licence:** **Apache-2.0** (`LICENSE`, `sha256_lf = c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4`), no `NOTICE` file, commercial use permitted. No benchmark text or test YAML is copied into this repo.
- **Splits & held-out discipline:**
  - **Dev (`split="dev"`):** `morgan` (200 tests, 13 purely mechanical + 187 with `field_llm_judge` v1) and `riley` (200 tests, 0 purely mechanical + 200 with batched `field_llm_judge` v2) = **400 dev tests**.
  - **Held-out (`split="heldout"`):** `alex` (200 tests, 5,011 sessions). Refused by default across `load`, `load_persona`, `resolve_personas`, `DolphinAtlasAdapter.run_interaction` (including `phase="ingestion"`), and CLI unless `allow_heldout=True` (strict `bool`, never string-coerced). Gold `oracle_replay` and retrieval-smoke evaluation on `alex` additionally require `allow_heldout_gold=True`.
  - **Prior Stage-0 exposure note:** E2E-0 Stage 0 (`experiments/atlas_lane/e2e0/REPORT.md`) previously prepared `alex/015` and `alex/032` as development cases. Clean held-out evaluation on `alex` should exclude or report those 2 tasks separately (198/200 unexposed).
- **Inherited construction cost (reused `enc_full` precompute cache, `precompute/MANIFEST.json`):**
  - `dolphin_morgan` (`3,400` units, `roster_sha256 = 4760fdd3...`): `bge_isolated` (`2.601 s` wall / `2.370 s` GPU encode / `387,546` attended tokens / `2.61 MB`), `nomic_isolated` (`36.155 s` / `35.924 s` / `399,373` / `5.22 MB`), `nomic_late` (`91.530 s` / `86.803 s` / `560,911` / `5.22 MB`).
  - `dolphin_riley` (`5,128` units, `roster_sha256 = 9db7943d...`): `bge_isolated` (`2.795 s` wall / `2.519 s` GPU encode / `531,661` attended tokens / `3.94 MB`), `nomic_isolated` (`58.909 s` / `58.656 s` / `551,906` / `7.88 MB`), `nomic_late` (`107.653 s` / `105.950 s` / `555,251` / `7.88 MB`).
  - **Total inherited construction:** `299.643 s` chunk wall (`292.222 s` active GPU encode), `2,986,648` attended tokens, `32,748,288` retained vector bytes (~31.2 MiB), **0 training tokens**.
  - **This adapter's own construction/smoke GPU cost:** **0.0 s GPU**, **0 training tokens**.
- **Large outputs location:** All run artifacts, query caches, and isolated CLI scratch dirs live outside git under `C:/Users/devan/lsr_atlas_data/tasks/dolphin/`.

---

## Python interface (for E2E-0 and other components)

All DolphinBench imports run inside `dolphin_import_context()` (re-entrant, thread-safe), isolating DolphinBench's `harness` package from `experiments/atlas_lane/e2e0/harness.py`.

```python
import sys
sys.path.insert(0, "experiments/atlas_lane/tasks/dolphin")

import tasks as D
import runner as R

# 1. Load dev personas (refuses 'alex' unless allow_heldout=True)
morgan = D.load_persona("morgan", task_ids=["015", "022"])   # lazy spec load
corpus = D.to_bench("morgan")                                # validated bench/schema.py Corpus

# 2. Whole-history world over persisted numeric latent bank (verified vs precompute/MANIFEST.json)
#    Plug any custom latent scorer via custom_order_fn(arm, query, query_vectors) -> row_order
world = R.HistoryWorld(morgan, default_dense_bank="nomic_isolated", use_legacy_query_cache=False)

# 3. Run one task end-to-end under E2E-0 matched caps (3 top-2 + 2 top-3 searches, 2048 tok, $0.15/turn)
agent = R.ClaudeCLIAgent(model="claude-haiku-4-5-20251001", max_call_cost_usd=0.15)
ep = R.run_task(
    world,
    morgan.get_task("015"),
    arm="atlas_dense",            # atlas_dense | atlas | search | bm25 | none | oracle_replay
    agent=agent,
    judge_mode="mechanical",      # mechanical | official | claude_cli | replay | custom
    **R.E2E0_PRESET,
)
ep["official_grade"]              # official graders.mechanical.grade_tool_trace verdict + verdict_source
ep["evidence_recall"]             # exact load_bearing_facts -> source_session_ids + zero_overlap split
ep["readonly_memory_verified"]    # True iff numeric latent bank hash is identical before & after episode

# 4. Aggregate with fixed full-arm denominators & strict three-way verdict-source separation
summary = R.summarize_episodes([ep])

# 5. Official DolphinBench harness.adapter.Adapter bridge (passes harness.submission.grading_calls)
adapter = R.DolphinAtlasAdapter({"arm": "atlas_dense", "model": "claude-haiku-4-5-20251001"}, work_dir)
```

### CLI commands

```powershell
# Verify Apache-2.0 licence, 407 dev manifest hashes, 400 fact-session mappings, 400 sandboxes, and enc_full alignment
python experiments/atlas_lane/tasks/dolphin/tasks.py verify

# Zero-LLM dry run exercising all arms, AppSandbox, on-disk docs.bin verification, and official checker
python experiments/atlas_lane/tasks/dolphin/runner.py dry-run --out C:/Users/devan/lsr_atlas_data/tasks/dolphin/dry_run

# Frozen 400-task whole-history single-shot retrieval smoke (CPU only, ~10-18s)
python experiments/atlas_lane/tasks/dolphin/runner.py retrieval-smoke --out C:/Users/devan/lsr_atlas_data/tasks/dolphin/retrieval_smoke

# Frozen live end-to-end run with atomic per-episode checkpoints and --resume support
python experiments/atlas_lane/tasks/dolphin/runner.py run `
  --persona morgan --tasks 015,022 --arms atlas_dense search none oracle_replay `
  --preset e2e0 --writer-model claude-haiku-4-5-20251001 --judge mechanical `
  --out C:/Users/devan/lsr_atlas_data/tasks/dolphin/live_smoke_mech

# Full 24-test unit & integration suite
python -B experiments/atlas_lane/tasks/dolphin/test_dolphin.py
```

---

## Peer alignment & review history

- **Consumed peer work:** `origin/research-review` through `9ba443d2` (including `16ddeec8` and `aca6c81c` native relation readers, `experiments/atlas_lane/precompute/MANIFEST.json`, `experiments/atlas_lane/e2e0/harness.py` & `REPORT.md`, and sibling adapters `tasks/code` & `tasks/icici`), plus GitHub issue #6 through comment #385 (`2026-12-01T17:18:00Z`).
- **Codex CLI adversarial review (two rounds, `gpt-6.2-sol`, high reasoning):**
  - **Round 1 (14 findings + test gap):** Fixed `harness.submission.grading_calls` conversation tool-call parity; isolated `sys.modules["harness"]` from E2E-0; strict `bool` parsing & lazy `task_ids` loading & held-out gold barrier; fixed full-arm denominators & official-vs-alt judge separation; cryptographic `vectors.npy` + `roster_sha256` verification; `E2E0_PRESET`; nested `call_evaluations` placeholder scrubbing; Pydantic `AppSandbox` validation (no spurious trace rows on invalid args) & nullable `Literal` JSON Schema (`anyOf`); `DolphinAtlasAdapter` `apps_env`/prompt/clock/cost persistence; explicit `replay_settings`; `DiskSourceStore` on-disk `docs.bin` verification & rejected-row byte charging; `--out`-scoped `_cli`/`_query_cache`; atomic per-episode persistence with `--resume`.
  - **Round 2 (15 findings):** Fixed re-entrant `dolphin_import_context` class identity; pinned `dense_bank`/schedule/cost-cap in `FREEZE.json`, duplicate arg rejection, and checkpoint freeze/identity verification on `--resume`; unique temp-file atomic writes + exclusive `.dolphin_run.lock` + symlink-safe child paths; float32 atomic query cache with corrupted-file recovery; ambient replay rejection + recorded provider settings check in `official` mode + upfront `replay_settings` validation; held-out persona gate before `ingestion` dispatch & gold gate before resume; single-read hash-and-parse against checked-in `precompute/MANIFEST.json` + disk re-verification in `verify_checkpoint`; E2E-0 `((3,2),(2,3))` search schedule, `$0.15` call cap, and token-rejected candidate reconsideration; metered YAML fallback archive bytes before read; rejection of non-object `arguments=[]`; strict `apps_env` file-existence & timezone-aware clock validation; exact prompt/date parity in `DolphinAtlasAdapter`; immediate per-step cost persistence (including billed failures) & originating-step usage attribution; assertionless v1 detail handling + exact semantic-only mechanical check (`riley/018`); three-way verdict-source separation (`deterministic_mechanical` vs `official_live` vs `alt_judge`); complete expected-bank assertion & roster tamper test in `test_dolphin.py`.

---

## Honest limits & Windows upstream blockers

1. **Official Azure semantic judge is unavailable on this machine.** DolphinBench's official leaderboard judge (`azure:gpt-5.6-sol:medium`) requires `AZURE_OPENAI_ENDPOINT` and `AZURE_OPENAI_API_KEY`, which are unset here. Consequently:
   - Purely mechanical tasks (13 in Morgan; 0 in Riley) and any deterministic mechanical failure on a semantic task receive exact official verdicts (`verdict_source="deterministic_mechanical"`, `judge_calls=0`).
   - Semantic `field_llm_judge` checks (187 Morgan tasks, 200 Riley tasks) stay `UNGRADED_SEMANTIC` in `judge_mode="mechanical"` or run through `judge_mode="claude_cli"` / `"replay"` / `"custom"`, which are **always** separated from `official_live` verdicts in `summarize_episodes()` and never reported as official Azure pass rates.
2. **Upstream DolphinBench Windows incompatibilities (left unmodified in the external checkout):**
   - `dolphinbench/harness/runner.py` imports Unix-only `fcntl` unconditionally.
   - `dolphinbench/mock_mcp/repair_server.py` imports `mcp.server.fastmcp.FastMCP`, which was removed in `mcp 2.x` (this machine has `mcp 2.1.1`). Our `AppSandbox` calls DolphinBench's own `repair_server.build_server` in-process via a local tool collector shim (all active tools across Morgan, Riley, and Alex are pure Python), avoiding any edit to DolphinBench; launching DolphinBench's external stdio MCP server subprocess requires `mcp<2` and Linux/WSL.
   - Windows git `autocrlf` checks out DolphinBench files with CRLF while `manifest.json` pins LF SHA-256 digests; `tasks.py` verifies exact LF-normalized SHA-256 transparently and reports `crlf_normalized_files`.
3. **Query-encoder path difference between fast retrieval smoke and live runs:** `retrieval-smoke` uses the precomputed legacy 512-token SentenceTransformer query cache (`enc/dolphin-{morgan,riley}/.../queries.npy`) by default for ~10–18 s zero-GPU scoring (pass `--no-legacy-query-cache` to encode live at 256 tokens). All live `run` episodes default to `use_legacy_query_cache=False`, using the local offline 256-token encoder matching `enc_full`.
4. **Live smoke size:** The live end-to-end smoke below exercises 2 mechanical Morgan tasks (8 episodes) + 1 semantic Morgan task (2 episodes) to validate the live harness + app sandbox + official checker loop cheaply; it is a pipeline qualification check, not a full 400-task capability claim.
