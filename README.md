# Latent Space Reasoning — Free-Flowing Latent Atlas

**Stop making your coding and research agents search huge corpora blind from scratch on every turn.**

**Latent Atlas** encodes a changing corpus of code, docs, filings, tickets, and notes *once* into a **persistent local latent snapshot**, then gives any frontier agent harness (**Claude Code**, **Codex**, **Antigravity**, or any MCP client) a single fast, zero-cloud-call orientation tool — **`atlas_orient`** — alongside incremental **`maintain --sync`** updates.

No hardcoded domain parsers. No ASTs or schema templates. No cloud LLM calls inside the index. No `atlas.open()` wrapper replacing your agent's native file tools. Just **fast local perception + verified pointers** (`source_id`, exact line/byte spans, `sha256`, `hot_bands`, `obs`/`edited_lines`, corpus coverage facts), so your agents jump straight to the right files and line ranges while cutting tokens, cost, and search thrashing.

```text
  Changing Corpus (code, docs, filings, notes)
         │
         ▼  build / maintain --sync  (local CPU, incremental Myers line deltas, exact withdrawal)
 ┌────────────────────────────────────────────────────────┐
 │        Persistent Local Latent Atlas Snapshot          │
 │  • Centered dense embeddings + sparse rare-term index  │
 │  • BM25F + dense tail-lift fusion + rare-anchor 2-hop  │
 │  • Immutable source census + keyless retirement ledger │
 └────────────────────────────────────────────────────────┘
         │
         ▼  atlas_orient(query, subqueries?)  (local MCP, zero raw disk reads, zero cloud calls)
 ┌────────────────────────────────────────────────────────┐
 │       Claude Code   │   Codex   │   Antigravity        │
 │  Receives verified pointers + hot bands + index facts  │
 │  Opens exact line ranges with native Read / Grep tools │
 └────────────────────────────────────────────────────────┘
```

---

## Why Latent Atlas?

1. **Huge token, cost, and speed savings with zero cloud overhead:** `atlas_orient` runs 100% locally on consumer CPU (`~358 ms` warm p50 over `108,210` spans), cutting total agent tokens by **`-14%` to `-53.5%`**, billed/estimated cost by **`-6.1%` to `-35.0%`**, and redundant `Glob`/`Grep`/shell thrashing by **`-41%` to `-88%`**.
2. **Two clean primitives (`orient` + `maintain`):**
   - `orient(question)` reads only the pinned local snapshot (zero raw file reads, zero cloud calls) and returns hash-verified pointers `(source_id, line/byte span, sha256, epoch_id, data_version)` plus multi-section `hot_bands`, matched/missing term diagnostics, and edit provenance when files change.
   - `maintain --sync` incrementally ingests edits, additions, empty-file census updates, and logical withdrawals (`1.07s` incremental sync vs `29.13s` full build), streaming unchanged files through SHA-256 without holding them in RAM.
3. **Withdrawal and verified serving custody:** Withdrawing a file tombstones its units, removes its contributions from live additive moments, and records a keyless `[occurrence_id, retired_at_v]` retirement entry (no path or digest in that ledger). Kernel-handle-bound path custody and automatic generation refresh yielded **0 withdrawn pointers** in the measured warm-daemon test. This is logical exclusion, not physical erasure: current arrays can still contain retired rows and names; superseded arrays become eligible for best-effort pruning on a later save after the 120s reader grace period. See [withdrawal boundaries](ARCHITECTURE.md#54-withdrawal-epoch-rotation-and-publication).

---

## Measured 3-Harness Benchmarks (Vanilla vs. + Latent Atlas)

Every benchmark compares **Vanilla `<Harness>`** head-to-head against **`<Harness> + Latent Atlas`** with full native tool access (`Read`/`Grep`/`Glob`/shell) and **blind grading** (`W–T–L` = Atlas Wins – Ties – Vanilla Wins). Claude Code and Antigravity used strictly identical prompts across both arms; Codex (`v0.174+`, which defers local MCP tools behind `tool_search`) received a 2-line factual workspace catalog note naming `mcp__atlas__atlas_orient` in the Atlas arm only.

### 1. Latest V3d (`91034f95`) Dual-Order 3-Harness Benchmark — Corpus A (`~48,000` spans, `Qwen3-Embedding-0.6B d=512`, CPU serving) — [Receipt #7496687972](https://github.com/dl1683/Latent-Space-Reasoning/issues/6#issuecomment-7496687972)

| Harness (`n=4` paired, dual-order blind judge) | Adoption | Wall Time | Total Tokens | Cost (`basis`) | Dual-Order Judge (W–T–L) |
|---|---:|---:|---:|---:|---:|
| **Codex** *(catalog-visible)* | **`4/4`** (`5` calls) | `+0.7%` (`400s → 403s`) | **`-16.6%`** (`2.64M → 2.20M`) | **`-6.1%`** (`$1.22 → $1.15`, est) | **`1W–2T–1L`** (`58.0 → 57.0`) |
| **Antigravity** | **`4/4`** (`20` calls) | **`-10.4%`** (`800s → 717s`) | **`-25.9%`** (`3.39M → 2.51M`) | **`-10.5%`** (`$2.07 → $1.85`, est) | `1W–1T–2L` (`52.5 → 52.0`) |
| **Claude Code** | **`4/4`** (`5` calls) | **`-43.6%`** (`226s → 128s`) | **`-53.5%`** (`526k → 244k`) | **`-35.0%`** (`$0.555 → $0.360`, billed) | `1W–0T–3L` (`52.0 → 46.0`) |

*(Earlier V3a Corpus A panel [Receipt #7483007362](https://github.com/dl1683/Latent-Space-Reasoning/issues/6#issuecomment-7483007362): Codex `-31.1%` tokens / `-19.7%` est / `2W–0T–2L`; Claude Code `-24.5%` tokens / `-15.7%` billed / `Glob -88%`, `Grep -43%` / `2W–0T–2L`; Antigravity `-26.0%` to `-42.9%` tokens / `run_command -83%`.)*

### 2. Unseen Out-of-Distribution Corpus B (`2,726` files / `108,210` spans, `bge-small-en-v1.5`, zero tuning) — [V3a Receipt #7486477203](https://github.com/dl1683/Latent-Space-Reasoning/issues/6#issuecomment-7486477203) & [V3c Dual-Order Receipt #7493807879](https://github.com/dl1683/Latent-Space-Reasoning/issues/6#issuecomment-7493807879)

| Harness (`n=8` paired) | Adoption | Wall Time | Total Tokens | Cost (`basis`) | Native Search Reduction | Blind Judge |
|---|---:|---:|---:|---:|---|---:|
| **Antigravity** *(V3c, dual-order)* | **`8/8`** (`30` calls) | **`-15.1%`** (`8/8` faster) | **`-24.0%`** (`-1.25M`, `8/8` fewer) | **`-12.9%`** (`7/8` cheaper, est) | `run_command` **`-79%`** *(V3a)*, orient calls **`-41.2%`** | **`101.0 → 101.5` pts** (`3W–0T–5L`) |
| **Claude Code** *(V3c, dual-order)* | **`8/8`** (`8` calls) | **`-20.7%`** | **`-14.0%`** (`-94k`) | **`-13.1%`** (`$0.820 → $0.713`, billed) | `Glob` **`-86%`**, `Grep` **`-41%`** *(V3a)* | `2W–0T–6L` (`102.5 → 94.0` pts) |

### 3. Retrieval, Maintenance & Systems Receipts (`research-review`)

- **Offline 6-Stratum Retrieval Gate (`k=8`, `n=180`):** **`0.9389`** (`+0.5000` over naive RRF 2-hop, `+0.2222` over BM25-only) — [Receipt #7487781713](https://github.com/dl1683/Latent-Space-Reasoning/issues/6#issuecomment-7487781713).
- **108k-Span Warm CPU Latency & Exact Dense Cache (V3c–V3e-Systems):**
  - Unsplit query (`108,210` spans, CPU-only): **`358.4 ms` p50 / `377.1 ms` p95** (`-5.4%` p50 / `-12.1%` p95 vs V3d at **`0.0` ULP** bit-identical outputs); 6-facet query: **`1,124.6 ms` p50** (`-3.5%`); long-document `hot_bands` (`13,415`-line file): **`3.90 ms` p95** (`3.1×` faster than V3b) — [V3c Receipt #7491256385](https://github.com/dl1683/Latent-Space-Reasoning/issues/6#issuecomment-7491256385).
  - Disjoint multi-section dev panel: **`+15.0 pp`** on distant-section `hot_bands` (`55.0% → 70.0%`), `0` macro regressions.
- **Incremental `maintain --sync` & Live Custody (V3b–V3e-Systems)** — [Receipt #7489178954](https://github.com/dl1683/Latent-Space-Reasoning/issues/6#issuecomment-7489178954):
  - Incremental sync (`+86 / -88` units, edits + additions + withdrawal + empty markers): **`1.07s` CPU** (vs `29.13s` full build), with generation-pinned retries, streaming unchanged-file SHA-256 checks, and exact-case handle-bound custody.
  - Live warm-daemon withdrawal test: **`0` withdrawn leaks** across automatic generation refresh, verified empty-file census, keyless retirement ledger, and exact Myers `edited_lines`.
- **Single-Channel MCP Wire Efficiency (V3d)** — [Receipt #7490416866](https://github.com/dl1683/Latent-Space-Reasoning/issues/6#issuecomment-7490416866): Live marginal-slope billing tests (`N=10` vs `N=30` pointers) proved dual `text + structuredContent` responses double-billed Codex **`1.94×`** (`+7,387` vs `+3,803` input tokens per +20 pointers), while Claude Code billed **`1.00×`** (`+4,960` vs `+4,960`) and Antigravity read `content[0].text` in both modes (visibility parity; no separate Antigravity billing delta measured). `--lean-mcp` defaults to **`content[0].text`-only** lossless JSON (with `--structured-content` opt-in and zero `outputSchema`), eliminating Codex's `1.94×` duplication while harmonizing visibility across all three harnesses.

---

## Honest Scope & Known Sharp Edges

- **Current capability boundary:** Atlas is a persistent local orientation and source-navigation component, not yet a jointly encoded writable latent world with a model-native recurrent reader. The benchmark measures the downstream harness with native source access, not text-free latent reasoning.
- **Best fit today:** Medium-to-large corpora (**hundreds to thousands of files**, long filings/docs, monorepos, non-Git document collections) where blind `Grep`/`Glob`/shell exploration burns turns and context tokens.
- **Small Git repos (<200 files):** In a 175-file 2-commit Git test with full shell access, frontier agents rationally used `git diff HEAD~1` instead of MCP search (`1/4` Claude, `0/4` Antigravity, `2/4` Codex — though when Codex did call Atlas it still cut tokens `-33.6% / -39.5%`).
- **Active next upgrades:**
  - **V3c targeted repair verification (Corpus B, 8 paired tasks per harness):** [Dual-order receipt #7493807879](https://github.com/dl1683/Latent-Space-Reasoning/issues/6#issuecomment-7493807879): Antigravity `101.0 → 101.5` judge points (`3W–5L`), `−24.0%` tokens, `−12.9%` estimated cost; Claude Code `102.5 → 94.0` points (`2W–6L`), `−14.0%` tokens, `−13.1%` billed cost. These tasks informed V3c through V3a failure analysis ([#7490921349](https://github.com/dl1683/Latent-Space-Reasoning/issues/6#issuecomment-7490921349)); this is targeted regression verification, not an independent V3c generalization test. Claude quality remains unresolved; a disjoint panel is needed, and dual-order judging mitigates order bias without establishing statistical parity.
  - **Dual-lane tokenizer, corpus topology & consumer-hardware encoder upgrades (queued next):** Replacing legacy `tokenize_generic` (which drops short decimals like `$5M`, `98%`, `Q1`, `36%`, `2.375x`, and negation `not`/`down`) with dual-lane normalized + salted-hash literal tokenization, compact in-RAM directory/sibling topology, and head-to-head consumer-hardware encoder + weight-space-programmed representation upgrades.

---

## Quickstart: Set Up & Use in 3 Minutes

### 1. Clone & Install

Requires **Python 3.11+** (needed for the `-P` safe-path flag used in the MCP commands below; runs 100% on CPU, GPU optional).

```bash
git clone https://github.com/dl1683/Latent-Space-Reasoning.git
cd Latent-Space-Reasoning
git checkout research-review

# Standard install (CPU PyTorch + local encoder)
pip install numpy scipy torch transformers safetensors

# One-time local cache of the default BGE encoder (~130 MB; Atlas itself loads strictly offline)
python -c "from transformers import AutoTokenizer, AutoModel; AutoTokenizer.from_pretrained('BAAI/bge-small-en-v1.5'); AutoModel.from_pretrained('BAAI/bge-small-en-v1.5')"
```

*(Lightweight zero-PyTorch fallback: `--encoder hash` runs with just `pip install numpy scipy`, though `--encoder bge` or `--encoder qwen` is strongly recommended for semantic & zero-word-overlap recall.)*

### 2. Build a Latent Atlas Over Any Folder

Keep `--out <atlas_dir>` **outside** your corpus directory (Atlas automatically excludes and guards protected Atlas/KV directories):

```bash
# Build once using the locally cached BAAI/bge-small-en-v1.5 encoder
python -m atlas build /path/to/your/corpus --out /path/to/my_atlas --encoder bge
```

Inspect the built snapshot at any time:

```bash
python -m atlas info /path/to/my_atlas
```

### 3. Keep It Updated as Files Change (`maintain --sync`)

Whenever files are edited, added, or deleted — run one command (a running warm MCP daemon auto-refreshes on the next query so active serving stops returning withdrawn pointers; superseded on-disk snapshot arrays are retained for a 120s reader grace window before cleanup):

```bash
python -m atlas maintain /path/to/my_atlas --sync /path/to/your/corpus
```

You can also explicitly withdraw sensitive/deleted sources:

```bash
python -m atlas maintain /path/to/my_atlas --withdraw path/relative/to/corpus.md
```

### 4. Connect to Your Agent Harness via MCP

Add the local MCP server to your harness config (set `CUDA_VISIBLE_DEVICES=""` in `env` if you want strictly CPU-only serving):

#### Claude Code (`.mcp.json` or `claude mcp add`)
```json
{
  "mcpServers": {
    "atlas": {
      "command": "python",
      "args": [
        "-B", "-P", "-m", "atlas.mcp_orient",
        "--index", "/path/to/my_atlas",
        "--encoder", "auto",
        "--default-k", "12",
        "--max-per-source", "1",
        "--sig-2hop",
        "--hybrid-bm25",
        "--evidence-set",
        "--dedup-revisions",
        "--fusion-mode", "tail_lift",
        "--lean-mcp",
        "--output-style", "compact_facts"
      ],
      "env": {
        "PYTHONPATH": "/path/to/Latent-Space-Reasoning",
        "CUDA_VISIBLE_DEVICES": ""
      }
    }
  }
}
```

#### Antigravity (`.agents/plugins/atlas/mcp_config.json`)
Create `.agents/plugins/atlas/plugin.json` with `{"name": "atlas"}` and `.agents/plugins/atlas/mcp_config.json` with the exact same `mcpServers` block above.

#### Codex (`~/.codex/config.toml` or CLI `-c`)
```toml
[mcp_servers.atlas]
command = "python"
args = [
  "-B", "-P", "-m", "atlas.mcp_orient",
  "--index", "/path/to/my_atlas",
  "--encoder", "auto",
  "--default-k", "12",
  "--max-per-source", "1",
  "--sig-2hop",
  "--hybrid-bm25",
  "--evidence-set",
  "--dedup-revisions",
  "--fusion-mode", "tail_lift",
  "--lean-mcp",
  "--output-style", "compact_facts",
]

[mcp_servers.atlas.env]
PYTHONPATH = "/path/to/Latent-Space-Reasoning"
CUDA_VISIBLE_DEVICES = ""

[mcp_servers.atlas.tools.atlas_orient]
approval_mode = "approve"
```
> **Codex `v0.174+` note:** Codex defers local MCP tools behind `tool_search`. Adding a brief 2-line workspace catalog note in `AGENTS.md` naming `mcp__atlas__atlas_orient` lets Codex discover and call it cleanly.

#### Optional: Warm Daemon Mode (Zero Reload Latency Across Chats)
For large snapshots (50k–100k+ spans), start the warm loopback daemon once and point clients at the tiny stdlib-only proxy (zero `torch`/`numpy` startup per chat):

```bash
# Terminal 1 — start warm resident server (keeps encoder + snapshot in RAM)
export ATLAS_MCP_TOKEN="local-secret-token"
python -B -P -m atlas.mcp_orient \
  --index /path/to/my_atlas --encoder auto --default-k 12 --max-per-source 1 \
  --sig-2hop --hybrid-bm25 --evidence-set --dedup-revisions \
  --fusion-mode tail_lift --lean-mcp --output-style compact_facts \
  --serve-tcp 127.0.0.1:41920

# MCP client command (instant startup, <10ms handshake — MUST pass the same ATLAS_MCP_TOKEN in client env!)
# command: python
# args: ["-B", "-P", "/path/to/Latent-Space-Reasoning/atlas/mcp_orient.py", "--connect-tcp", "127.0.0.1:41920"]
# env:  {"ATLAS_MCP_TOKEN": "local-secret-token"}
```

### 5. Quick CLI Sanity Test (No Agent Needed)

```bash
python -m atlas orient /path/to/my_atlas "How does authentication handle token refresh?" --k 8
```

Run the unit & custody verification suite:

```bash
CUDA_VISIBLE_DEVICES="" python -m pytest atlas/tests/test_mcp_orient.py atlas/tests/test_v3b_provenance.py atlas/tests/test_engine_and_custody.py atlas/tests/test_dogfood_cli.py atlas/tests/test_custody.py atlas/tests/test_prerope_backend.py -q
```

---

## Repository Map & Further Reading

- [`ARCHITECTURE.md`](ARCHITECTURE.md) — First-principles architecture guide: measured costs and token savings, corpus scale, how Latent Atlas differs from chunk-based RAG, exact retrieval/centering/maintenance equations, consumer-hardware encoder showdown, failure analysis, and long-term research path.
- [`atlas/`](atlas/) — Self-contained Latent Atlas implementation (`engine.py`, `snapshot.py`, `chunk.py`, `mcp_orient.py`, `custody.py`, `__main__.py`, and full unit/custody test suite under `atlas/tests/`).
- [`GOAL.md`](GOAL.md) — Long-term mission (one multimodal model reasoning in persistent latent space over a whole changing corpus).
- [`LESSONS.md`](LESSONS.md) — Empirical findings and falsified dead ends from earlier iterations.
- [`DESIGN.md`](DESIGN.md) — Detailed architectural notes and custody invariants.
- [Issue #6](https://github.com/dl1683/Latent-Space-Reasoning/issues/6) — Live engineering log, independent ablations, and multi-device coordination receipts.
- **Pre-reset archive:** Branch [`archive/pre-reset-20261201`](https://github.com/dl1683/Latent-Space-Reasoning/tree/archive/pre-reset-20261201) preserves all earlier experimental history cleanly outside the active `research-review` branch.
