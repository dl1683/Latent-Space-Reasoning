# Latent-Space Reasoning

**Global views over entire multimodal worlds — on everyday consumer hardware.**

Today's AI agents are trapped in **local views**. Every session starts blind: they grep one file at a time, burn tokens re-reading raw text from scratch, miss audio, video, spreadsheets, and Word redlines, and forget everything the moment a session ends.

**Latent-Space Reasoning** starts from a different premise: if you represent an entire changing knowledge base in compact latent space on a consumer device, you can take a **global view of the whole situation** — seeing structure, tensions, silent shifts, and strategy across thousands of files at once, instead of stumbling from file to file through a keyhole. Right now we are focused on corpora and agents because that is the sharpest immediate need, while the longer-term goal is changing how **models themselves** represent, simulate, and reason over whole latent worlds.

**Latent Atlas** is the first shipping instantiation of this vision: a self-maintaining, multimodal, CPU-native MCP server you can plug into **Claude Code, Codex, Cursor, OpenCode, or any MCP agent** today — while we push deeper toward quiet-time dreaming, unlabeled longitudinal discovery, corpus-scale simulation, and model-level latent reasoning.

[Quick Start](#quick-start) · [Measured Results](#measured-results) · [How It Works](#what-ships-today-latent-atlas) · [Where This Is Going](#where-this-is-going) · [Technical Design](DESIGN.md) · [MCP Setup](docs/MCP_SETUP.md)

---

## Why This Matters

- **Global orientation instead of blind grepping:** Embed and map an entire folder once on your laptop CPU (`$0` indexing API cost, no GPU, no PyTorch). Agents orient across thousands of documents in seconds instead of paying frontier token prices to rediscover the same workspace every run.
- **Native multimodal perception most harnesses simply don't have:** Reads Word **Track Changes / redlines**, multi-sheet **Excel** workbooks and hidden tabs, scanned/visual **PDF** pages, **images**, local CPU **audio transcription**, and **temporal video** timelines (motion, color, scene cuts, speech, and verified frame sheets) out of the box.
- **Self-maintaining and cryptographically grounded:** Continuously watches files in the background, tracks every edit, addition, and deletion, and verifies exact source bytes before returning evidence — so stale conclusions never silently survive an update.
- **Model- and harness-agnostic:** Four lightweight MCP tools (`atlas_map`, `atlas_open`, `atlas_changes`, `atlas_trace`) that plug straight into any MCP client with zero prompt coaching.

---

## Measured Results

Every headline below comes from **strictly unguided paired evaluations** (*Without Atlas* vs. *With Atlas*, identical bare prompts, zero instructions telling the agent to use Atlas) with independent arm-blind grading. Results are model-agnostic with the largest gains on document-heavy, multimodal, and changing corpora (small plain-text folders where a model ignores the map can show neutral or higher cost).

| Benchmark / Real-World Corpus | Scale & Modalities | Accuracy / Grounding (`Without → With Atlas`) | Efficiency & Hardware |
|---|---|---|---|
| **Enron + Multi-Format Suite** (`50` real tasks, Claude Opus) | Enron emails + attachments, PDFs, `.xlsx`, `.docx`, audio/video, code | **Accuracy: `43/50 (86%) → 49/50 (98%)`** (`+12 pp`) | Median cost **`-16%`**, cold-start spend **`-32%`** (`42` tasks), Grep/Glob calls **`-60%`** |
| **Giant Regulatory Archive** (`745` RBI PDFs, `439 MiB`) | Real multi-year central-bank circulars & directions | Claude Sonnet grounded **`0% → 66.7%`**; Claude Opus **`100%`** accuracy | Sonnet **`-30.4%` tokens / `-14.2%` cost**; Opus **`-18.5%` tokens / `-14.8%` cost**; `0.71 GiB` live RAM |
| **Giant SEC & Corporate Filings** (`5,314` files, `562 MiB`) | ServiceNow (`2,726` files), Datadog (`1,843`), RBI (`745`) across 5 models | Grounded **`21.3% → 28.0%`** (`+6.7 pp`; Claude **`+10.0 pp`**) | Indexed on 1 CPU core in `3.4–7.7 min`; `0.58–0.79 GiB` serving RAM; **`0`** crashes or leaks |
| **Changing-Corpus Returning Sessions** (S1 → v2 edit/delete/replace → S2) | Multi-sheet `.xlsx`, redlined `.docx`, deleted notice, replaced `.mp4`, audio | **`0` stale claims** (every graded arm); `100%` organic `atlas_changes` adoption in S2 | Combined S1+S2 wall **`-13.2%`**, cost **`-7.9%`**, warm returning RAM **`~76 MB`** |
| **Real-Video Temporal Understanding** (`7` videos, `6` temporal tasks) | Visual transitions, frame OCR, audio speech, cross-modal checks | Exact ceiling parity (`100%` pass, `0` Atlas errors) | Claude cost **`-18.1%`**, wall **`-13.1%`**; `< 200 MiB` incremental worker RSS |
| **Open-Weight & Diverse Harnesses** (multimodal & changing-corpus suite) | `.pdf`, `.docx`, `.xlsx`, audio, 3-epoch lifecycles across 21 model cells | Frontier grounded **`+27.1 pp`** (`8/8` cells won); PDFs **`+50 pp`**, DOCX **`+35 pp`** | Kimi K3.1 Pro: **`+16.7 pp`** acc, **`-61.4%`** tokens, **`-44.8%`** faster |

*Note on local indexing vs. inference cost:* Local indexing runs once on your CPU at **$0 API cost**; inference cost above measures what your agent harness pays its model provider during live tasks. See [DESIGN.md](DESIGN.md) and [LESSONS.md](LESSONS.md) for full methodology, controls, and failure signals.

---

## Quick Start

Requires Python 3.11+ on Windows, macOS, or Linux (no GPU, no PyTorch).

```bash
git clone https://github.com/dl1683/Latent-Space-Reasoning.git
cd Latent-Space-Reasoning
python -m pip install -e .
```

Verify your install and attach Latent Atlas to any folder:

```bash
atlas selftest
cd /path/to/your/folder
atlas .
atlas connect
atlas status
```

- `atlas .` builds the local map in `.atlas/` and starts the lightweight background watcher.
- `atlas connect` registers the stdio MCP server in your existing agent configs without clobbering other servers.
- `atlas mcp /path/to/your/folder` runs the stdio server directly for custom MCP setups.
- `atlas stop` stops the background watcher cleanly.

See [docs/MCP_SETUP.md](docs/MCP_SETUP.md) for client-specific configuration (Claude Code, Codex, Cursor, OpenCode), optional local ONNX speech/vision extras, and keeping indexes outside the workspace.

---

## What Ships Today: Latent Atlas

Latent Atlas exposes **four flat MCP tools** over a single self-maintaining local index:

| Tool | What It Gives Your Agent |
|---|---|
| `atlas_map` | Global overview, hybrid semantic + lexical search, near-duplicate diversification, witnessed conflicts, and cross-session notes — returning compact verified pointers. |
| `atlas_open` | Opens the exact verified scope behind any pointer (code declaration, prose section, PDF page or rendered image, DOCX paragraph group with Track Changes, XLSX row block, audio transcript, or video contact sheet / keyframe) after checking file hashes and secret guards. |
| `atlas_changes` | Reports additions, edits, and removals since an earlier cursor — automatically flagging retired pointers so returning sessions never rely on stale evidence. |
| `atlas_trace` | Persists grounded findings, confirmations, dead ends, and conflict leads anchored to exact text and media pointers. |

### Built for Real Workspaces, Not Toy Demos
- **Consumer-hardware disciplined:** Pure-CPU serving (`NumPy`, `SciPy`, `ONNX Runtime`, `PyMuPDF`, `Pillow`), adaptive host-RAM admission, isolated short-lived workers for media/OCR/NLI, and zero cloud calls from Atlas itself.
- **Exact evidence custody:** Every pointer is pinned to an immutable generation and content hash; secret/credential guards inspect both text and rendered video/PDF pixels before delivery.
- **Multimodal out of the box:** Code AST scopes (optional Tree-sitter grammars), DOCX redlines, multi-sheet XLSX values & hidden sheets, PDF page navigation + rendering, local `55 MB` ONNX speech-to-text, and second-by-second temporal video descriptors (motion, color, cuts, sound).

---

## Two Complementary Layers

We deliberately split the problem across two focused open-source repositories with **zero overlap**:

| Layer | Repository | Focus |
|---|---|---|
| **Layer 1 — Global Latent Substrate & Corpus Reasoning** | **[Latent-Space Reasoning](https://github.com/dl1683/Latent-Space-Reasoning)** *(this repo)* | All corpus-level perception and latent representation: consumer-CPU multimodal indexing (PDFs, Word redlines, Excel, images, audio, video), continuous file watching, change invalidation, unlabeled cross-document discovery, corpus-scale simulation, and next-generation model-level latent reasoning. |
| **Layer 2 — Multi-Agent Coordination & Deliverable Synthesis** | **[Stateful Swarms (`irys-stateful-swarms`)](https://github.com/dl1683/irys-stateful-swarms)** | Multi-agent execution, target-closing investigation loops, adversarial verification, convergence gating, interactive HTML audit briefings, and high-stakes deliverable synthesis (`#1` Harvey LAB `32.5%`, `#1` DELTA `78.8%`). Designed to run directly on top of Latent-Space Reasoning. |

---

## Where This Is Going

Latent Atlas is **Phase 1** — proving that a compact, self-maintaining local representation already beats blind local grepping on real hardware. The broader **Latent-Space Reasoning** research program builds directly on top of this foundation:

1. **Quiet-Time Dreaming & Unlabeled Longitudinal Discovery (Next):** Surfacing non-obvious, comparative discoveries that nobody labeled — like Experiment #20 or Filing #14 looking normal in isolation while silently diverging numerically or structurally from #1–#19 across years — using minimal, domain-agnostic comparative primitives rather than brittle ontologies.
2. **Global Strategy & Corpus-Scale Simulation:** Moving beyond static retrieval toward compact latent world models that let consumer devices simulate trajectories, dependencies, and counterfactuals over entire corpora — seeing the whole board before choosing where to act.
3. **Model-Level Latent Reasoning (North Star):** Extending the same global latent-space paradigm from agent tooling down into **models themselves** — changing how models represent, simulate, and reason over complex knowledge tasks instead of forcing every step through local token windows.
4. **Powering Stateful Swarms:** Wiring Latent-Space Reasoning directly underneath [Stateful Swarms (`irys-stateful-swarms`)](https://github.com/dl1683/irys-stateful-swarms) so multi-agent synthesis swarms inherit instant global multimodal perception and automatic change invalidation instead of starting blind.

*(Earlier pre-reset latent-trajectory and diffusion-repair experiments remain preserved on branch `archive/pre-reset-20261201`.)*

---

## Documentation Map

- [docs/MCP_SETUP.md](docs/MCP_SETUP.md) — Per-client MCP setup, optional local models (ONNX embeddings, speech, OCR, video), privacy boundaries, and paired evaluation protocol.
- [DESIGN.md](DESIGN.md) — Complete architecture, custody guarantees, wire contracts, and resource guards.
- [GOAL.md](GOAL.md) — Current engineering mission and acceptance gates.
- [LESSONS.md](LESSONS.md) — Honest empirical lessons, what worked, and what we retired.
- [CONTRIBUTING.md](CONTRIBUTING.md) — How to contribute real-world corpora, benchmarks, and patches.
