# Latent Space Reasoning — Free-Flowing Latent Atlas

**Stop making your coding and research agents search huge corpora blind from scratch on every turn.**

**Latent Atlas** encodes a changing corpus of code, docs, filings, tickets, and notes *once* into a **persistent local latent snapshot**, then gives any frontier agent harness (**Claude Code**, **Codex**, **Antigravity**, or any MCP client) a single fast, zero-cloud-call perception tool — **`atlas_orient`** — alongside incremental **`maintain --sync`** updates.

No hardcoded domain parsers. No ASTs or schema templates. No cloud LLM calls inside the index. No `atlas.open()` wrapper replacing your agent's native file tools. Just **fast local perception + verified dumb pointers** (`source_id`, exact line/byte spans, `sha256`, `hot_bands`, `obs`/`edited_lines`, corpus coverage facts), letting general-purpose frontier models decide what to read, grep, and synthesize.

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

## Why Latent Atlas? (The Bitter-Lesson Design)

Most retrieval and "memory" plugins try to hardcode agent workflows or shove huge chunks of text into prompts. Latent Atlas follows one strict principle:

> **Specialization = Perception & Measurement. General-Purpose Models = Decision & Action.**

1. **Two primitives only (`orient` + `maintain`):** `orient(question)` reads the local latent snapshot with **zero raw file reads** and **zero cloud calls**, returning verified dumb pointers `(source_id, line/byte span, sha256, epoch_id, data_version)` plus factual measurements (multi-band `hot_bands`, matched terms, zero-hit terms, uncovered rare terms, retrieval lane, and edit provenance when a file changed). `maintain()` incrementally ingests edits, additions, empty-file census updates, and verified withdrawals.
2. **Zero workflow prescriptions:** The MCP tool description strictly states *what the snapshot contains and does not contain* (no raw file text, top-k only, no unsaved disk edits) — never telling the calling model how to think or search. Frontier harnesses organically adopt it on large corpora (`100%` organic adoption on multi-thousand-file benchmarks) and rationally skip it on tiny repos where `git diff` is faster.
3. **Hard custody & exact deletion:** Withdrawing a file tombstones its units, algebraically removes it from additive snapshot moments, records only a keyless `[occurrence_id, retired_at_v]` entry (zero withdrawn paths or digests), and auto-refreshes live warm MCP daemons so active serving returns **0 withdrawn pointers** in our live withdrawal custody tests (superseded on-disk snapshot arrays are retained for a 120s reader grace window before cleanup).

---

## Measured 3-Harness Benchmarks (Vanilla vs. + Latent Atlas)

Every benchmark compares **Vanilla `<Harness>`** head-to-head against **`<Harness> + Latent Atlas`** with **zero workflow instructions**, full native tool access (`Read`/`Grep`/`Glob`/shell), and **blind grading** (`W–T–L` = Atlas Wins – Ties – Vanilla Wins). Claude Code and Antigravity used strictly identical prompts across both arms; Codex (`v0.174+`, which defers local MCP tools behind `tool_search`) received a 2-line factual workspace catalog note naming `mcp__atlas__atlas_orient` in the Atlas arm only.

### 1. Large Multi-Document & Code Corpus A (`~48,000` spans, CPU-only local `bge-small-en-v1.5`) — [Receipt #7483007362](https://github.com/dl1683/Latent-Space-Reasoning/issues/6#issuecomment-7483007362)

| Harness | Organic Adoption | Total Tokens | Cost (`basis`) | Shell / Grep / Glob Shift | Blind Judge (W–T–L / Pts) |
|---|---:|---:|---:|---|---:|
| **Codex** *(catalog-visible)* | `4/4` (`5` calls) | **`-31.1%`** (`3.09M → 2.13M`, `4/4`) | **`-19.7%`** (`$1.40 → $1.12`, est, `4/4`) | `exec` **`-24%`** (`71 → 54`) | **`2W–0T–2L`** (`58 vs 58`) |
| **Claude Code** | `4/4` (`6` calls) | **`-24.5%`** (`444k → 335k`) | **`-15.7%`** (`$0.535 → $0.451`, billed) | `Glob` **`-88%`**, `Grep` **`-43%`**, wall **`-28.4%`** | **`2W–0T–2L`** (`49 vs 47`) |
| **Antigravity** *(V2 / V3a)* | `4/4` (`33–40` calls) | **`-26.0%` to `-42.9%`** | **`-6.4%` to `-27.2%`** (est) | `run_command` **`-83%`** (`47 → 8`), wall **`-8.3%` to `-14.5%`** | `3W–0T–1L` *(V2)* / `1–2W` *(V3a)* |

### 2. Unseen Out-of-Distribution Corpus B (`2,726` files / `108,210` spans, zero tuning) — [Receipt #7486477203](https://github.com/dl1683/Latent-Space-Reasoning/issues/6#issuecomment-7486477203)

| Harness (`n=8` paired) | Organic Adoption | Wall Time | Total Tokens | Cost (`basis`) | Native Search Reduction | Blind Judge |
|---|---:|---:|---:|---:|---|---:|
| **Antigravity** | **`8/8`** (`51` calls) | **`-19.9%`** (`8/8` faster) | **`-26.2%`** (`-1.24M`) | **`-15.6%`** (`8/8` cheaper, est) | `run_command` **`-79%`** (`75 → 16`) | **`4W–0T–4L`** (`105 vs 105` pts; `3W–1L` on Q5–Q8) |
| **Claude Code** *(V3a)* | **`8/8`** (`11` calls) | **`-24.5%`** (`7/8` faster) | **`-17.7%`** (`-129k`) | **`-11.0%`** (`$0.843 → $0.750`, billed) | `Glob` **`-86%`**, `Grep` **`-41%`** | `2W–0T–6L` *(single-order blind judge; see V3c fixes below)* |

### 3. Retrieval, Maintenance & Systems Receipts (`research-review`)

- **Offline 6-Stratum Retrieval Gate (`k=8`, `n=180`):** **`0.9389`** (`+0.5000` over naive RRF 2-hop, `+0.2222` over BM25-only) — [Receipt #7487781713](https://github.com/dl1683/Latent-Space-Reasoning/issues/6#issuecomment-7487781713).
- **V3c 108k-Span Warm CPU Latency & Multi-Section Recall (`f66e2b84`)** — [Receipt #7491256385](https://github.com/dl1683/Latent-Space-Reasoning/issues/6#issuecomment-7491256385):
  - Unsplit query: **`382.1 ms` p95** (`1.00×` vs V3b); long-document `hot_bands` (`13,415`-line file): **`3.90 ms` p95** (`3.1×` faster than V3b).
  - Disjoint multi-section dev panel: **`+15.0 pp`** on distant-section `hot_bands` (`55.0% → 70.0%`), `0` macro regressions.
- **Incremental `maintain --sync` & Live Custody (V3b `f4a8388e`)** — [Receipt #7489178954](https://github.com/dl1683/Latent-Space-Reasoning/issues/6#issuecomment-7489178954):
  - Incremental sync (`+86 / -88` units, edits + additions + withdrawal + empty markers): **`1.07s` CPU** (vs `29.13s` full build).
  - Live warm-daemon withdrawal test: **`0` withdrawn leaks** from active serving across automatic generation refresh, verified empty-file census, keyless retirement ledger, and exact Myers `edited_lines`.
- **MCP Channel Efficiency (V3d)** — [Receipt #7490416866](https://github.com/dl1683/Latent-Space-Reasoning/issues/6#issuecomment-7490416866): Live marginal-slope billing tests (`N=10` vs `N=30` pointers) proved dual `text + structuredContent` responses double-billed Codex **`1.94×`** (`+7,387` vs `+3,803` input tokens per +20 pointers), while Claude Code billed **`1.00×`** (`+4,960` vs `+4,960`) and Antigravity read `content[0].text` in both modes (visibility parity; no separate Antigravity billing delta measured). V3d makes **`content[0].text`-only** the default in `--bitter-lesson` mode (with `--structured-content` opt-in, zero `outputSchema`, full lossless JSON intact), directly eliminating Codex's measured `1.94×` duplication while harmonizing visibility across all three harnesses.

---

## Honest Scope & Known Sharp Edges

- **Current capability boundary:** Atlas is a persistent local orientation and source-navigation component, not yet a jointly encoded writable latent world with a model-native recurrent reader. The benchmark measures the downstream harness with native source access, not text-free latent reasoning.
- **Best fit today:** Medium-to-large corpora (**hundreds to thousands of files**, long filings/docs, monorepos, non-Git document collections) where blind `Grep`/`Glob`/shell exploration burns turns and context tokens.
- **Small Git repos (<200 files):** In a 175-file 2-commit Git test with full shell access, frontier agents rationally used `git diff HEAD~1` instead of MCP search (`1/4` Claude, `0/4` Antigravity, `2/4` Codex — though when Codex did call Atlas it still cut tokens `-33.6% / -39.5%`).
- **Active next upgrades:**
  - **V3c targeted repair verification (Corpus B, 8 paired tasks per harness):** [Dual-order receipt #7493807879](https://github.com/dl1683/Latent-Space-Reasoning/issues/6#issuecomment-7493807879): Antigravity 101.0 → 101.5 judge points (3W–5L), −24.0% tokens, −12.9% estimated cost; Claude Code 102.5 → 94.0 points (2W–6L), −14.0% tokens, −13.1% billed cost. These tasks informed V3c through V3a failure analysis ([#7490921349](https://github.com/dl1683/Latent-Space-Reasoning/issues/6#issuecomment-7490921349)); this is targeted regression verification, not an independent V3c generalization test. Claude quality remains unresolved. A disjoint panel is needed; dual-order judging mitigates order bias but does not establish statistical parity.
  - **Literal/number tokenizer (Gate 2):** Current `tokenize_generic` drops short decimals (`$4.2B`), negation (`not`, `down`), and non-ASCII from BM25 postings (dense embeddings still capture them); dual-lane literal + normalized tokenization is queued next.

---

## Quickstart: Set Up & Use in 3 Minutes

### 1. Clone & Install

Requires **Python 3.11+** (needed for the `-P` safe-path flag used in the MCP commands below; runs 100% on CPU, GPU optional).

```bash
git clone https://github.com/dl1683/Latent-Space-Reasoning.git
cd Latent-Space-Reasoning
git checkout research-review

# Standard install (CPU PyTorch + local BGE encoder)
pip install numpy scipy torch transformers safetensors

# One-time local cache of the default BGE encoder (~130 MB; Atlas itself loads strictly offline)
python -c "from transformers import AutoTokenizer, AutoModel; AutoTokenizer.from_pretrained('BAAI/bge-small-en-v1.5'); AutoModel.from_pretrained('BAAI/bge-small-en-v1.5')"
```

*(Lightweight zero-PyTorch fallback: `--encoder hash` runs with just `pip install numpy scipy`, though `--encoder bge` is strongly recommended for semantic & zero-word-overlap recall.)*

### 2. Build a Latent Atlas Over Any Folder

Keep `--out <atlas_dir>` **outside** your corpus directory (V3d also excludes and guards protected Atlas/KV directories automatically):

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
        "--bitter-lesson",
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
  "--bitter-lesson",
  "--output-style", "compact_facts",
]

[mcp_servers.atlas.env]
PYTHONPATH = "/path/to/Latent-Space-Reasoning"
CUDA_VISIBLE_DEVICES = ""

[mcp_servers.atlas.tools.atlas_orient]
approval_mode = "approve"
```
> **Codex `v0.174+` note:** Codex defers local MCP tools behind `tool_search`. Adding a factual 2-line entry in your workspace `AGENTS.md` stating that `mcp__atlas__atlas_orient` is connected over the local corpus lets Codex discover and call it cleanly without prescribing how to use it.

#### Optional: Warm Daemon Mode (Zero Reload Latency Across Chats)
For large snapshots (50k–100k+ spans), start the warm loopback daemon once and point clients at the tiny stdlib-only proxy (zero `torch`/`numpy` startup per chat):

```bash
# Terminal 1 — start warm resident server (keeps encoder + snapshot in RAM)
export ATLAS_MCP_TOKEN="local-secret-token"
python -B -P -m atlas.mcp_orient \
  --index /path/to/my_atlas --encoder auto --default-k 12 --max-per-source 1 \
  --sig-2hop --hybrid-bm25 --evidence-set --dedup-revisions \
  --fusion-mode tail_lift --bitter-lesson --output-style compact_facts \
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
CUDA_VISIBLE_DEVICES="" python -m pytest atlas/tests/test_mcp_orient.py atlas/tests/test_v3b_provenance.py atlas/tests/test_engine_and_custody.py atlas/tests/test_dogfood_cli.py -q
```

---

## Repository Map & Further Reading

- [`atlas/`](atlas/) — Self-contained Latent Atlas implementation (`engine.py`, `snapshot.py`, `chunk.py`, `mcp_orient.py`, `custody.py`, `__main__.py`, and full unit/custody test suite under `atlas/tests/`).
- [`GOAL.md`](GOAL.md) — Long-term mission (one multimodal model reasoning in persistent latent space over a whole changing corpus).
- [`LESSONS.md`](LESSONS.md) — Empirical findings and falsified dead ends from earlier iterations.
- [`DESIGN.md`](DESIGN.md) — Detailed architectural notes and custody invariants.
- [Issue #6](https://github.com/dl1683/Latent-Space-Reasoning/issues/6) — Live engineering log, independent ablations, and multi-device coordination receipts.
- **Pre-reset archive:** Branch [`archive/pre-reset-20261201`](https://github.com/dl1683/Latent-Space-Reasoning/tree/archive/pre-reset-20261201) preserves all earlier experimental history cleanly outside the active `research-review` branch.
