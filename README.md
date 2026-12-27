# Latent Atlas

**A persistent, local map of a changing folder for any MCP-compatible agent.**

Latent Atlas helps Claude Code, OpenCode, Codex, Cursor, and other stdio MCP clients navigate code, text, PDFs, DOCX files, images, and spoken recordings without rediscovering the whole corpus in every session. It maintains the index in the background, returns generation-pinned evidence pointers, verifies passages before serving them, and records changes, witnessed tensions, and agent findings.

**Current release: Living Atlas V2c.1 at `6a751053`.** V2c.1 adds PyTorch-free speech-to-text for WAV recordings on an ordinary CPU, with timed pointers into each recording. It builds on V2b's scope-coherent `atlas_open`, PDF page navigation, and page and image viewing, and on V2b.2's cleaner conflict leads. Whether it improves answers or cost for real users is still being measured; see [Honest status](#honest-status).

[Install and connect](docs/MCP_SETUP.md) · [Architecture](ARCHITECTURE.md) · [Design](DESIGN.md) · [Measured results](atlas/benchmarks/RESULTS.md)

## The one mission

Build a **consumer-hardware, multimodal, self-maintaining Latent Atlas MCP** that:

- runs on an ordinary laptop CPU with modest RAM and **does not require PyTorch**;
- works with any MCP client, including Claude Code, OpenCode, Codex, and Cursor;
- keeps a persistent map current as files are added, edited, or removed;
- preserves exact evidence custody with source, span, SHA-256, and generation identities;
- maintains bounded traces and surfaces witnessed contradictions, supersessions, and changes; and
- earns any claim of better answers or lower cost through paired tests on real agent workflows.

Atlas itself makes no cloud model calls. A hosted agent's provider still receives whatever that agent sends it, including queries and opened evidence.

## What V2c.1 ships today

- **Persistent indexing and incremental maintenance.** Parser-free chunks, lexical signatures, centered dense vectors, immutable generation manifests, and content-addressed reuse for unchanged units.
- **Local CPU encoders.** Deterministic hashing by default when no local semantic model is available, or a locally cached `bge_small_int8` ONNX model. Fresh indexing never downloads a model silently.
- **Text, code, PDF, and DOCX support.** Raw text spans and extractor-pinned container passages use the same custody model.
- **Scope-coherent opening.** `atlas_open` returns the enclosing Python function or class, prose section, PDF page, or DOCX paragraph, and says when it is incomplete. PDF pages carry `page_nav` pointers to their neighbours.
- **CPU multimodal observations.** An isolated worker reads PDF pages, images, WAV sound activity, and video keyframes. Text recognition and video need optional extras. `atlas_open(render=True)` shows a PDF page or image after a credential check.
- **Spoken audio to text on the CPU.** WAV speech is transcribed by a small local model (`moonshine_tiny_hybrid_onnx`, 55 MB) without PyTorch or an optional extra. [Add the model once](docs/MCP_SETUP.md); Atlas never downloads it, and uses only files whose SHA-256 is the pinned one. Each transcript window has a timed pointer, `mptr:<hex>#audio:t=<start_ms>-<end_ms>`. `atlas_open` returns audio transcripts with `trust_tier="derived_untrusted"` and `transcript_verified=false`, while `atlas_map` carries the enclosing `trust_tier="derived_untrusted"`.
- **Background watching and quiet-time work.** One daemon per folder publishes new generations and coordinates bounded maintenance.
- **Witnessed tensions.** Explicit references and supersessions, Word Track Changes, and unambiguous Python deprecation/call witnesses are separated from inferred candidates. Document codes are recognized with or without a colon (`Document code X-1`).
- **Optional local NLI enrichment.** A short-lived CPU subprocess scores candidates with a locally cached DeBERTa INT8 model; page numbers and document headers are kept from posing as contradictions, candidates stay labeled separately, and agents must open the supporting evidence before relying on them.
- **Bounded traces and change history.** Verified opens can leave confirmations, dead ends, notes, and conflict candidates for later sessions.

### The four-tool Living MCP

| Tool | Purpose |
|---|---|
| `atlas_map` | Search the current map, get an overview, or list notes and conflict leads. Returns compact pointers and previews. |
| `atlas_open` | Return the verified scope or passage behind a current pointer, a picture of a PDF page or image, or what was heard in a recording, after checking its generation and file hash. |
| `atlas_changes` | List additions, edits, and removals since an earlier `gen_cursor`. |
| `atlas_trace` | Record a confirmation, dead end, note, or possible conflict after opening the supporting pointers. |

`atlas_open` verifies the bytes it returns. Its `scope.complete` field says whether the whole enclosing scope was returned, not whether that is all the evidence an answer needs.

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
atlas selftest
cd /path/to/your/folder
atlas .
atlas connect
atlas status
```

- `atlas selftest` checks the installation on a small temporary folder.

- `atlas .` creates `.atlas/` and starts the background daemon.
- `atlas connect` adds the living server to supported project settings without replacing unrelated servers or settings.
- `atlas mcp /path/to/your/folder` is the actual stdio server command for manual MCP configuration.
- `atlas stop` stops the background daemon.

`atlas connect` supports `--harness claude`, `opencode`, `codex`, or `cursor`. For OpenCode, [keep the index outside the folder](docs/MCP_SETUP.md#opencode-keep-the-index-outside-the-folder) with `--index PATH`. Concurrent cooperating Atlas writers are serialized with a file lock. Existing conflicting Atlas entries and files that cannot be rewritten safely are left untouched, with manual instructions printed.

See [docs/MCP_SETUP.md](docs/MCP_SETUP.md) for per-client setup, privacy boundaries, troubleshooting, and a paired evaluation protocol.

## Measured V2a CPU receipts

These were recorded for the V2a commit `40c68cbb` and have not been repeated for V2c.1. They are not promises for every corpus or machine.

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

### Working in V2c.1

The four-tool living server, incremental local index, exact-span verification, scope-coherent opening, PDF page navigation, page and image viewing, WAV speech-to-text, change journal, bounded traces, witnessed tensions, optional subprocess NLI, and CPU resource guards are implemented and tested. Project configuration is available for Claude Code, OpenCode, Codex, and Cursor.

### Actively tested and improved next

1. **Paired real-user behavioral traces.** Abhijit's December 22–23 live evaluation covered 235 questions across 20 real codebases plus Enron. It reported a `67%` token reduction on deep-digging work, but not an accuracy win: Claude Opus stayed `179/200 -> 179/200`, Claude Sonnet moved `154/200 -> 145/200`, and Enron moved `30/30 -> 28/30` on phrasing mismatch. This earlier evaluation is a failure signal to learn from, not evidence that Atlas is economically superior. Paired real-user cost and quality evaluation of V2b is active on OpenCode and Claude Code, with no result to claim yet.
2. **Scope beyond Python and prose.** Other code still opens as the indexed passage, and a carve-out elsewhere in a document can lie outside the returned scope.
3. **Media beyond recognized text.** Charts and pictures without readable text are found by file name only, and image regions cannot be opened separately. Speech is read from WAV files only, by a small model that can mishear names and numbers. Sound that does not pass the acoustic gate is not transcribed, so a missing transcript is not proof of silence.
4. **Phrasing mismatch and adoption.** Semantic retrieval, conflict leads, and traces must improve real answers under matched instructions and budgets, not merely reduce tool calls or tokens.

No current claim should read “Atlas beats blind search” without a matched, grounded, full-lifecycle result on the exact workload.

## Evidence custody

Pointers belong to one immutable generation. `atlas_open` accepts only a current pointer, checks that the source is still admitted, and verifies the whole-file identity and exact span before releasing text. Stale generations and changed sources are refused rather than silently rebound. Logical withdrawal removes sources from accepted serving generations; it is not a claim of immediate physical erasure from every retained artifact.

See [ARCHITECTURE.md](ARCHITECTURE.md) for the normative contract and [LESSONS.md](LESSONS.md) for failed mechanisms and their limits.

## Repository map

- [GOAL.md](GOAL.md): mission and acceptance gates.
- [ARCHITECTURE.md](ARCHITECTURE.md): exact shipped implementation and custody rules.
- [DESIGN.md](DESIGN.md): active V2c.1 design and what it must still prove.
- [docs/MCP_SETUP.md](docs/MCP_SETUP.md): installation and MCP client setup.
- [LESSONS.md](LESSONS.md): empirical lessons and historical decisions.
- [atlas/benchmarks/RESULTS.md](atlas/benchmarks/RESULTS.md): current receipts and clearly labeled historical results.
- [CONTRIBUTING.md](CONTRIBUTING.md): how to contribute useful real-world evidence.
