# Latent Atlas

**A persistent, local map of a changing folder for any MCP-compatible agent.**

Latent Atlas helps Claude Code, OpenCode, Codex, Cursor, and other stdio MCP clients navigate code, text, PDFs, and DOCX files without rediscovering the whole corpus in every session. It maintains the index in the background, returns generation-pinned evidence pointers, verifies passages before serving them, and records changes, witnessed tensions, and agent findings.

**Current release: Living Atlas V2a at `40c68cbb`.** V2a is a CPU-bounded text/code/document release. It is multimodal-ready in its custody and sidecar design, but visual/media MCP integration is not shipped yet. See [Honest status](#honest-status) before treating it as an economic or multimodal win.

[Install and connect](docs/MCP_SETUP.md) · [Architecture](ARCHITECTURE.md) · [Design](DESIGN.md) · [Measured results](atlas/benchmarks/RESULTS.md)

## The one mission

Build a **consumer-hardware, multimodal-ready, self-maintaining Latent Atlas MCP** that:

- runs on an ordinary laptop CPU with modest RAM and **does not require PyTorch**;
- works with any MCP client, including Claude Code, OpenCode, Codex, and Cursor;
- keeps a persistent map current as files are added, edited, or removed;
- preserves exact evidence custody with source, span, SHA-256, and generation identities;
- maintains bounded traces and surfaces witnessed contradictions, supersessions, and changes; and
- earns any claim of better answers or lower cost through paired tests on real agent workflows.

Atlas itself makes no cloud model calls. A hosted agent's provider still receives whatever that agent sends it, including queries and opened evidence.

## What V2a ships today

- **Persistent indexing and incremental maintenance.** Parser-free chunks, lexical signatures, centered dense vectors, immutable generation manifests, and content-addressed reuse for unchanged units.
- **Local CPU encoders.** Deterministic hashing by default when no local semantic model is available, or a locally cached `bge_small_int8` ONNX model. Fresh indexing never downloads a model silently.
- **Text, code, PDF, and DOCX support.** Raw text spans and extractor-pinned container passages use the same custody model.
- **Background watching and quiet-time work.** One daemon per folder publishes new generations and coordinates bounded maintenance.
- **Witnessed tensions.** Explicit references and supersessions, Word Track Changes, and unambiguous Python deprecation/call witnesses are separated from inferred candidates.
- **Optional local NLI enrichment.** A short-lived CPU subprocess scores candidates with a locally cached DeBERTa INT8 model; candidates stay labeled separately, and agents must open the supporting evidence before relying on them.
- **Bounded traces and change history.** Verified opens can leave confirmations, dead ends, notes, and conflict candidates for later sessions.

### The four-tool Living MCP

| Tool | Purpose |
|---|---|
| `atlas_map` | Search the current map, get an overview, or list notes and conflict leads. Returns compact pointers and previews. |
| `atlas_open` | Return the exact passage behind a current pointer after checking its generation, file hash, and span. |
| `atlas_changes` | List additions, edits, and removals since an earlier `gen_cursor`. |
| `atlas_trace` | Record a confirmation, dead end, note, or possible conflict after opening the supporting pointers. |

`atlas_open` verifies the bytes it returns. It does **not** prove that a single chunk is the complete function, clause, section, or argument. Scope-coherent opening is active follow-up work.

## Install and connect

Requires Python 3.11 or newer. From a source checkout:

```bash
git clone --branch research-review https://github.com/dl1683/Latent-Space-Reasoning.git
cd Latent-Space-Reasoning
python -m pip install -e .
```

A virtual environment is recommended. The default installation includes NumPy, SciPy, ONNX Runtime, tokenizers, PyMuPDF, and Pillow, not PyTorch.

Start the living index in the folder you want your agent to use:

```bash
cd /path/to/your/folder
atlas .
atlas connect
atlas status
```

- `atlas .` creates `.atlas/` and starts the background daemon.
- `atlas connect` adds the living server to supported project settings without replacing unrelated servers or settings.
- `atlas mcp /path/to/your/folder` is the actual stdio server command for manual MCP configuration. V2a has no separate `atlas serve` command.
- `atlas stop` stops the background daemon.

`atlas connect` supports `--harness claude`, `opencode`, `codex`, or `cursor`. Concurrent cooperating Atlas writers are serialized with a file lock. Existing conflicting Atlas entries and files that cannot be rewritten safely are left untouched, with manual instructions printed.

See [docs/MCP_SETUP.md](docs/MCP_SETUP.md) for per-client setup, privacy boundaries, troubleshooting, and a paired evaluation protocol.

## Measured V2a CPU receipts

These are measurements recorded for commit `40c68cbb`, not promises for every corpus or machine.

| Check | Recorded result |
|---|---|
| Fresh serving RSS on `httpx` | `48 MiB` with the hash encoder; `173 MiB` with local `bge_small_int8` ONNX |
| ONNX CPU memory retention | Disabling the CPU BFC arena and memory-pattern retention cut RSS by about `85%` in the isolated comparison, with byte-identical embeddings |
| Optional NLI isolation | `0.0234 MiB` daemon-parent residual RSS growth after four scoring cycles with cached DeBERTa INT8 |
| CPU test suite | `469/469` tests passed in the pinned PyTorch-free verification run |
| Behavioral parity | `20/20` ONNX and `20/20` hash parity checks against the preceding living-index implementation |
| Working-state compatibility | `14/14` working-state and delta golden tests passed |

These receipts establish engineering behavior: memory bounds, isolation, parity, and test health. They do not establish answer-quality or cost superiority.

## Honest status

### Working in V2a

The four-tool living server, incremental local index, exact-span verification, change journal, bounded traces, witnessed tensions, optional subprocess NLI, and CPU resource guards are implemented and tested. Project configuration is available for Claude Code, OpenCode, Codex, and Cursor.

### Actively tested and improved next

1. **Paired real-user behavioral traces.** Abhijit's December 22–23 live evaluation covered 235 questions across 20 real codebases plus Enron. It reported a `67%` token reduction on deep-digging work, but not an accuracy win: Claude Opus stayed `179/200 -> 179/200`, Claude Sonnet moved `154/200 -> 145/200`, and Enron moved `30/30 -> 28/30` on phrasing mismatch. This earlier evaluation is a failure signal to learn from, not evidence that V2a is economically superior. Full paired real-user traces are actively running.
2. **Scope-coherent `atlas_open`.** A verified single chunk can omit the rest of a function or a downstream document carve-out. V2b work aims to return or explicitly bound the enclosing scope and continuations without weakening byte custody.
3. **Visual and media MCP integration.** The visual/media observation sidecar and region/time-aware opening are next. V2a does not yet search or open image regions, scanned-page pixels, audio, or video through MCP.
4. **Phrasing mismatch and adoption.** Semantic retrieval, conflict leads, and traces must improve real answers under matched instructions and budgets, not merely reduce tool calls or tokens.

No current claim should read “Atlas beats blind search” without a matched, grounded, full-lifecycle result on the exact workload.

## Evidence custody

Pointers belong to one immutable generation. `atlas_open` accepts only a current pointer, checks that the source is still admitted, and verifies the whole-file identity and exact span before releasing text. Stale generations and changed sources are refused rather than silently rebound. Logical withdrawal removes sources from accepted serving generations; it is not a claim of immediate physical erasure from every retained artifact.

See [ARCHITECTURE.md](ARCHITECTURE.md) for the normative contract and [LESSONS.md](LESSONS.md) for failed mechanisms and their limits.

## Repository map

- [GOAL.md](GOAL.md): mission and acceptance gates.
- [ARCHITECTURE.md](ARCHITECTURE.md): exact shipped implementation and custody rules.
- [DESIGN.md](DESIGN.md): active V2a design and the V2b boundary.
- [docs/MCP_SETUP.md](docs/MCP_SETUP.md): installation and MCP client setup.
- [LESSONS.md](LESSONS.md): empirical lessons and historical decisions.
- [atlas/benchmarks/RESULTS.md](atlas/benchmarks/RESULTS.md): current receipts and clearly labeled historical results.
- [CONTRIBUTING.md](CONTRIBUTING.md): how to contribute useful real-world evidence.
