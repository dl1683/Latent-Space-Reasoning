# Latent Space Reasoning — Free-Flowing Latent Atlas

**Give your AI agent a map of everything you have, so it doesn't have to start blind.**

Today, fresh coding and research agent sessions start cold: rediscovering folder structure, grepping blindly, and re-reading unchanged files across tasks. Latent Atlas keeps a **persistent, local map of your whole changing corpus**, and every pointer it returns carries a SHA-256 hash of the exact source bytes. It plugs into Claude Code, Codex CLI, Cursor, OpenCode, or any other stdio MCP client. **[Connect your agent →](docs/MCP_SETUP.md)**

- **`maintain()` keeps the map current** as files are added, edited, or withdrawn, reusing work for unchanged content.
- **`orient()` answers "where should I look?"** from the saved map, with zero raw file reads. Your agent then opens and verifies the exact source spans with its own tools.
- **Atlas itself makes zero cloud calls** to index or orient. Your agent's own model provider still sees whatever the agent sends it.

**Where this is going.** The Atlas is the first step toward [the goal](GOAL.md): one multimodal model that reasons directly in a persistent latent space over everything you have, with memory as an optional part of the same call. The question changes from *"did I happen to search for the right words?"* to *"everything is already in: what matters, how does it fit together, and what is missing?"*

**Where it is today.** Persistent navigation, maintenance, evidence custody, and a standalone custody-bound working-state core (`atlas/working_state.py`, `atlas.working_state.v1`) are shipped. In our live pointer-only MCP test on searchable code and text (`Stage-1C Gate-12`), a frontier adaptive coding agent mostly skipped the map and did as well with its own search for less. In `Stage W0-Part B` (`34` sessions), `atlas.working_state.v1` beat frozen-summary and vanilla baselines at `6/6` accuracy (`NO_DECISION`). In our subsequent `68`-session live support-migration showdown (`Stage W2-Live`, `20261225T181446Z-ddec`, `671`-file `pytest` + `64`-PDF corpus, `$4.20`, `0` faults) against a stronger rolling challenger (**`W_rolling_diff`**: previous-epoch recorded answers + notes + file-hash citations + plain changed-file list, with zero automatic invalidation), **both** grounded-citation arms beat vanilla fresh reset (`B`: `7/8`, `$0.2444`/complete, `59.76 s`) and bare answer caching (`W_answer_cache`: `8/8`, `$0.2204`, `52.83 s`), **yet `W_rolling_diff` (`8/8`, `$0.1882`, `45.28 s`) matched `W_t` (`8/8`, `$0.1920`, `45.65 s`, `0` stale) on accuracy and beat `W_t` on lifecycle cost across both corpus families and all `4/4` LOPO folds**, triggering our precommitted **`KILL`** on automatic symbolic-wrapper superiority. Further symbolic-wrapper optimization is retired; the active next gate is **Stage W3** (testing persistent sparse-attention latent state inside a capable `8B+` reader against rolling symbolic memory and lazy per-source latent fusion under alternative evidence and contradiction). The wins, ties, and losses so far are [below](#current-empirical-boundary), and [testing it on your own work](CONTRIBUTING.md) helps settle them.

## Current capability

- **Persistent local index & incremental sync:** Parser-free chunking, centered dense vectors, sparse lexical signatures, and immutable generation manifests (`epoch_id`, `data_version`) with atomic publication and content-addressed unit-vector reuse (`c73aaa13`, ambient precision guard in `atlas/embed.py`).
- **Evidence-conditioned orientation:** Ordinary RRF, `bounded_rrf` (`c=8, coord=0.0`), verified `opened` receipt suppression, `follow_id` lead retention, and `CoreReadSession` exact-range verification bound to one generation.
- **Raw and derived custody:** Tagged raw byte-range pointers and derived PDF/DOCX container pointers (with PyMuPDF extraction and extractor-spec pinning), plus logical source withdrawal excluding retired sources from accepted generations.
- **Serving surfaces:** Standard CLI (`python -m atlas`), dogfood CLI (`python -m atlas.cli`), and lean MCP server (`python -m atlas.mcp_orient`).

## Current empirical boundary

| Area | Verified Result | Source |
|---|---|---|
| Anchored coding (12 tasks, with identifiers) | `bounded_rrf` raised `H_recall@8` `0.264 -> 0.542` and complete sets `0/12 -> 4/12` | [EXPERIMENTS.md](experiments/EXPERIMENTS.md) |
| Identifier-free coding (12 tasks, 33M `bge-small`) | All 15 frozen scoring arms scored **0/12** complete sets (`H_recall@8 <= 0.083`) | [EXPERIMENTS.md](experiments/EXPERIMENTS.md) |
| G4 scripted multi-hop prose (8 opens) | Zero-overlap recall: Atlas `24.5%` vs iterative hybrid `25.2%` (`-0.7 pp`, 95% CI `[-5.9, +4.3]`), `2.11x` hybrid wall time | [EXPERIMENTS.md](experiments/EXPERIMENTS.md) |
| 8B replay selection & compression (720 Qs) | Bounded fusion + heading links, unrestricted complete sets: `359 -> 491 -> 561 / 720`; at matched caps: `359 -> 467 -> 526`, tying matched-cap hybrid at `526/720`; `104/106` matched disagreements already had complete pools; fixed directory + `block4` reached `585/720` in `15.70 MB` + manifest | [embedding_engine_fusion.md](atlas/benchmarks/embedding_engine_fusion.md), [portable_subspace.md](atlas/benchmarks/portable_subspace.md) |
| Incremental maintenance & churn | G4 recall matched rebuild (`171/248` vs `170/248` complete); separate synthetic post-grace collection reclaimed `480.9 MB` but left `2,304` retired rows in the current generation. Synthetic maintain + collection was `4.82x` its fresh-build comparator, not G4-comparable | [EXPERIMENTS.md](experiments/EXPERIMENTS.md) |
| Native reader & isolated KV shortcuts | R16 rank-1 edit failed transfer (`89/192` across all arms); R25 (`80783cde197b`, official verdict **`MIXED_OR_UNRESOLVED`**) measured order contrast `kappa = +9.06` > content `mu = +4.77`, prompting engineering retirement of all tested full-depth isolated and fixed-reference KV shortcuts | [LESSONS.md](LESSONS.md), [DESIGN.md](DESIGN.md) |
| R58 & R59 Stage 1, compact 4-pointer orientation (`Mini Dog` `66` filings & `firm-knowledge/dms` `9,288` files, `147,132` windows) | R58 (`Mini Dog`, `8` families): built in `1.70 s` lexical / `3.62 s` SVD, `0/8` useful in all arms, failed `>20%` spend/wall gates. R59 (`firm-knowledge/dms`, `10` families × `3` arms = `30/30` admitted sessions, `findings=[]`): **`RETIRE_STANDALONE_COMPACT_ORIENTATION`** — blind search led (`6/10` useful, `36/51` subq, `$5.90`), while compact lexical (`5/10`, `29/51`, `+31.49%` USD/useful) and compact SVD (`5/10`, `35/51`, `+26.32%` USD/useful) failed both economic lanes (`0/40` direct-before-search pointer opens; `0/40` zero-overlap pointers) | [LESSONS.md](LESSONS.md), [DESIGN.md](DESIGN.md) |
| R60–R63C offline `$0` CPU persistence, causal graph ablation, Stage-0 lazy-vs-persistent benchmark & preserved-agreement falsification (`firm-knowledge/dms`, `MuSiQue G4` `248` tasks / `21,100` paragraphs, `24` dev code tasks) | R60B (`KILL_STAGE0B`, `541df2bf...`) banked `-58.29%` grouped wire compression (`+48.5%` evidence windows at `depth_30`, `11.385 s` splice) and retired heuristic IDF prose splitting. R61 (`5d2bc2a6...`) retired closed-set ridge (`L2`) and surfaced `dense_transport=True` (`d827fb33`). R62 Track 2 (`331f7f79...`, `593.6 s`, `0` faults/leaks, `INVALID_OR_INCONCLUSIVE` on requiring `9/9`) passed `7/8` gates with `4/9` causal reroutings vs `0/9` for every control. **R63A (`9ffdd74d...`, `SIMPLIFY_1HOP_FULL`):** proved 3-step diffusion actively hurt (`27x` more edges). **R63B `$0` selection check (`01b047cd...`, `HOLD` solely on Code `dev24` recall):** isolated top-3 anchor expansion (`A_i`) as the main MuSiQue driver (`L1_1hop_full_global` `C@20=93/248`, `W@20=12/66`, two-state `MR=4/9`, `1/24` Code; `L1_anchor_expand_global` `C@20=101/248`, `11.7x` fewer edges, `0/24` Code). **R63B Stage-0 (`0f8050e4...`, `0` faults, `5/5` deterministic gates + `24/24` reader verdict `8fe8ba86...`, `SUSPEND_PERSISTENT_GRAPH`):** exact query-time lazy row reconstruction dominated persistent dense-kNN storage across **all `9/9` tariffs** (`L1_anchor_expand_global`: `3,451 s -> 2,473–2,487 s`, `23–58 ms/search`, `0.18 MB` cache, crossover `16,402–47,976` searches; only `0.143%` of generation-rows read), suspending `$90.50` persistent-graph live spend. **R63C Stage-1B (`6aa3505d...`, `164.1 s`, `0` faults, `KILL_PRESERVED_AGREEMENT`):** zero-parameter preserved dual-list agreement (`L ∩ D`) retained `28/28` @12 and `30/30` @20 `B2` Code credits unchanged (`0` lost/substituted) and beat `B2` on Code @20 (`72/288` vs `69/288`) and on MuSiQue (`+11 C@12`, `+16 C@20`, `+4/+4 W`, beating shuffled `86 vs 70`, `7 vs 3`), yet `\|C\|` (`mean 9.47`, `>=12` on `84/248`) crowded out half of 3-anchor MuSiQue gains (`66<71`, `86<93`, `W@20 7<10`, `MR 1<3, 2<4`); offline static-ranker tuning is now frozen | [LESSONS.md](LESSONS.md), [DESIGN.md](DESIGN.md) |
| Stage-1C live MCP test (flat BGE index, opt-in lazy bridges) | **Speed and custody passed:** warm p50 `42.8 ms` (`httpx`), `47.3 ms` (`enterprise_docs`, a `14`-file PDF/TXT subset, `231` units), `73.1 ms` (`pytest`); `16/16` checks on all 3 corpora; replies `<= 2,048 B`. **Usefulness did not (`KILL_ZERO_BRIDGE_ADOPTION`):** over `12/12` valid sessions (`$2.94`, `0` faults), all arms were `4/4` correct, but vanilla search cost `$0.898` / `76.0 s` vs `$1.018` / `92.6 s` (flat hybrid) and `$1.024` / `81.5 s` (lazy bridges), before index builds. The agent ignored the map on `3/4` task families and opened `0` of `2` delivered bridges. One session per cell. Two earlier attempts halted as `INVALID_INSTRUMENT` (`3/12` and `8/12` valid) and are excluded. Pointer-only qualification is retired | [LESSONS.md](LESSONS.md), [DESIGN.md](DESIGN.md) |
| Stage W0-Part B live cross-session working-state gate (`atlas.working_state.v1`, `34/34` valid sessions, `$8.39`, `0` faults, `2026-12-25`) | **Official precommitted verdict: `NO_DECISION`** (`0/4` KILL, `10/13` ADVANCE) across `httpx` (`125` files) and `doc_library_pdfs` (`16` compressed PDFs) under `S1` edit / `S2` withdrawal / `S3` additive override + `6` unrelated distractor mutations per state and symmetric PDF tools. Every arm scored `6/6` useful, `0/6` stale, `24/24` unrelated preserved, `12/12` compositional OK. **`W_t` beat every baseline:** `$0.1651/useful` (`0.589x` / `-41.1%` vs `B` `$0.2804`; **`0.511x` / `-48.9%`** on `httpx`, `0.767x` on `doc_library_pdfs`; **`-15.4%`** vs `W_file_diff` `$0.1951`; `-30.1%` vs `W_no_inval` `$0.2362`; `-51.8%` vs `T` `$0.3427`; `-16.4%` vs modeled `T_prefix90_floor` `$0.1974`), amortized **`0.736x B`** (`$0.2649` vs `$0.3599`, PASS `<=0.75x`), wall `16.82 s` (`0.718x B`), explicit agent read calls `3.00` (`-61.7%` vs `7.83`; PDF search calls `14` vs `22` and `maintain()` hashing also read underlying files), `6/6` exact selective invalidation (`0` over-retirements, `0` old-value leaks; offline `W_span_only` missed `2/2` `S3` overrides). Missed 3 strict ADVANCE bars: overall marginal `0.589x > 0.50x`, `doc_library_pdfs` `0.767x >= 0.70x` (fixed per-session prompt floor on tiny `16`-PDF sessions), and wall `0.718x > 0.60x` | [LESSONS.md](LESSONS.md), [DESIGN.md](DESIGN.md) |
| Stage W2-Live support-migration showdown (`68/68` valid `claude-opus-5-6` sessions on frozen `panel_v1`: `671`-file `pytest` + `64`-PDF `pdf_library`, `$4.20`, `0` faults, `2026-12-25`) | **Official precommitted verdict: `KILL`** (`w_t_lifecycle_not_cheaper_than_equal_challenger`; `0` faults, `0` stale `W_t` assertions, `0` bad surviving support). Grounded previous-epoch citations + plain diff beat vanilla reset (`B`: `7/8`, `$0.2444` lifecycle USD/complete, `59.76 s`, `55` reads, `66` searches) and bare answer cache (`W_answer_cache`: `8/8`, `$0.2204`, `52.83 s`, `66` reads, `63` searches). However, plain rolling answers+notes+file-hash citations+diff (**`W_rolling_diff`**: `8/8`, **`$0.1882`** lifecycle / `$0.1055` marginal, **`45.28 s`**, `37` reads, `31` searches, zero automatic invalidation) matched **`W_t`** (`8/8`, `$0.1920` lifecycle [`1.020x` `W_rolling_diff`, `-21.4%` vs `B`, `-12.9%` vs `W_answer_cache`] / `$0.1093` marginal, `45.65 s`, `39` reads, `34` searches) on accuracy and beat `W_t` in both corpus families and all `4/4` LOPO folds; agent-chosen `term_watch` also caused `2/4` unnecessary `S2` `migrate_B` retirements (`t02`, `t03`), while physical PDF opens (`542`, `179.9 MB`, `43.8–44.7 s`) were identical across all four arms. Further symbolic-wrapper optimization is retired; active next gate is **Stage W3** (`8B+` persistent attention-state survival) | [LESSONS.md](LESSONS.md) |

## Quick start (CPU-only, deterministic hash backend)

Requires Python 3.11+. Core lexical hashing requires NumPy and SciPy; optional features install separately:

```bash
git clone https://github.com/dl1683/Latent-Space-Reasoning.git
cd Latent-Space-Reasoning
git checkout research-review
python -m pip install numpy scipy
# Optional semantic encoder:   python -m pip install torch transformers safetensors
# Optional ONNX CPU encoder:   python -m pip install onnxruntime tokenizers
# Optional PDF extraction:     python -m pip install pymupdf
# Optional local NF4 chat:     python -m pip install bitsandbytes accelerate
```

Build, orient, edit-sync, and withdraw outside the corpus directory:

```bash
python -m atlas build <corpus> --out <index> --encoder hash
python -m atlas orient <index> "Which sources discuss token refresh?" --k 8 --json
python -m atlas maintain <index> --sync <corpus>
python -m atlas maintain <index> --withdraw <relative-source-path>
```

## CLI, ONNX, MCP, and Python harness

| Operation | Command |
|---|---|
| Standard build | `python -m atlas build CORPUS --out INDEX --encoder hash` |
| Standard orientation | `python -m atlas orient INDEX "question" --k 8 --json` |
| Standard sync | `python -m atlas maintain INDEX --sync CORPUS` |
| Explicit withdrawal | `python -m atlas maintain INDEX --withdraw relative/path.txt` |
| Dogfood build/update | `python -m atlas.cli maintain CORPUS --index INDEX --encoder hashing` |
| Bounded RRF + receipts | `python -m atlas.cli orient "question" --index INDEX --bounded-rrf --opened-json RECEIPTS.json --follow-id index:0 --json` |
| ONNX CPU build/update | `python -m atlas.cli maintain CORPUS --index INDEX --onnx-model MODEL.onnx --fast-cpu` |
| Lean MCP server | `python -m atlas.mcp_orient --index INDEX --bounded-rrf --lean-mcp` |

Key grammar notes: (1) `python -m atlas` uses `--encoder hash` and fusion modes `rrf` / `tail_lift`; `python -m atlas.cli` uses `--encoder hashing` and `--bounded-rrf`; MCP accepts both encoder aliases. (2) Fresh dogfood indexes default to 1 subspan and no moments; existing indexes inherit persisted manifest settings. (3) Set `CUDA_VISIBLE_DEVICES=-1` (not empty string) to force CPU on Windows, and pass `--onnx-model` on every `orient`/`maintain` call for ONNX snapshots.

Host-side Python verification with `CoreReadSession`:

```python
from pathlib import Path
from atlas import Atlas, CoreReadSession, HashingEncoder

def fetch_range(source_id: str, source_version: str, start: int, end: int) -> bytes:
    return (Path("<corpus>") / source_id).read_bytes()[start:end]  # raw pointers only; use derived readers for PDF/DOCX

atlas = Atlas.load("<index>", HashingEncoder())
result = atlas.orient("Which sources discuss token refresh?", k=8)
if result.pointers:
    session = CoreReadSession(atlas, result, fetch_range, calls=8, max_bytes=4096)
    if session.read(result.pointers[0]) is not None:
        result = session.orient_after_read("Which sources discuss token refresh?", k=8)
```

`CoreReadSession.core_opened` receipts include both `snapshot_lineage_id` and
`loaded_manifest_sha256` (empty when the pinned snapshot has no loaded manifest,
such as a freshly built in-memory Atlas). Reusing one of these receipts against
a different pinned snapshot is rejected even when `(epoch_id, data_version)` match.
Legacy or manually supplied
receipts without this binding remain accepted for compatibility and therefore do
not carry this cross-snapshot protection.

## Evidence custody

Pointers are a raw-or-derived tagged union tied to one immutable generation `(epoch_id, data_version)`. A pointer's SHA-256 verifies exact bytes when opened by the host; it does not prove the source is still current on disk. Logical withdrawal excludes retired sources from refreshed serving generations without guaranteeing immediate physical erasure of old rows or superseded generations. See [ARCHITECTURE.md](ARCHITECTURE.md) for the normative custody contract.

## Repository map

- [GOAL.md](GOAL.md) — mission and end-goal capability acceptance gates.
- [ARCHITECTURE.md](ARCHITECTURE.md) — exact shipped implementation, CLI/MCP surfaces, and custody contract.
- [docs/MCP_SETUP.md](docs/MCP_SETUP.md) — step-by-step: attach the MCP server to Claude Code, Codex CLI, Cursor, or OpenCode, check that it works, and measure whether it gives you higher intelligence per dollar.
- [CONTRIBUTING.md](CONTRIBUTING.md) — contributor guide: new contributors are expected to load the full project state and run real MCP dogfooding tests.
- [DESIGN.md](DESIGN.md) — active research architecture, economic boundaries, and decision gates.
- [LESSONS.md](LESSONS.md) — durable empirical findings, falsified dead ends, and reopening conditions.
- [experiments/EXPERIMENTS.md](experiments/EXPERIMENTS.md) & [experiments/ledger.jsonl](experiments/ledger.jsonl) — empirical experiment log and machine-readable ledger.
- [atlas/benchmarks/RESULTS.md](atlas/benchmarks/RESULTS.md) — historical benchmark index and tracked receipts.
