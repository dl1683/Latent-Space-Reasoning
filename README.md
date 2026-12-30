# Latent Atlas

**A persistent, local map of a changing folder for any MCP-compatible agent.**

Latent Atlas helps stdio MCP clients navigate code, text, PDFs, DOCX and XLSX files, images, spoken recordings, and videos without rediscovering the whole corpus in every session. It maintains the index in the background, returns generation-pinned evidence pointers, verifies passages before serving them, and records changes, witnessed tensions, and agent findings.

**Current release: Living Atlas V3.1 at `537c341d` on `research-review`.** It ships V3.0 (`fa31b567`) recovery and adoption fixes, V3.1 Slice C (`95625ecb`) persistent text/media memory, and V3.1 Slice A optional multi-language code scopes. The consumer-CPU living server has one writer authority per index path, exactly four MCP tools, and a fixed wire surface of `2,982/3,000` characters; serving requires no PyTorch. Earlier V2 search and multimodal capabilities remain part of the system. Measuring, searching, and showing parts of videos came after that commit and is described here as a current capability of `research-review`. Measured wins are workload-specific, and important evaluations are still open; see [Honest status](#honest-status).

[Install and connect](docs/MCP_SETUP.md) · [Design and custody](DESIGN.md) · [Lessons](LESSONS.md)

## The one mission

Build a **consumer-hardware, multimodal, self-maintaining Latent Atlas MCP** that:

- runs on an ordinary laptop CPU with modest RAM and **does not require PyTorch**;
- works with any MCP-compatible client;
- keeps a persistent map current as files are added, edited, or removed;
- preserves exact evidence custody with source, span, SHA-256, and generation identities;
- maintains bounded traces and surfaces witnessed contradictions, supersessions, and changes; and
- earns any claim of better answers or lower cost through paired tests on real agent workflows.

Atlas itself makes no cloud model calls. A hosted agent's provider still receives whatever that agent sends it, including queries and opened evidence.

## What ships on `research-review`

- **V3.0 resilient recovery and calibrated guidance.** A NUL-damaged `.gitignore` no longer crashes indexing, and package lockfiles (`*.lock`, `package-lock.json`, `pnpm-lock.yaml`, `gradle.lockfile`) are demoted in search ranking unless the query asks for a lockfile. The built-in `2,982`-character MCP tool declarations self-calibrate uncertainty-triggered adoption without external prompt instructions, and do not urge unnecessary calls for known exact code terms. `atlas_trace` errors include recovery hints.
- **V3.1 Slice C unified persistent traces.** Text `UnitRef` and media `MediaRef` findings survive across sessions. A serialized exact-open ledger gives text confirmation credit only to non-render exact opens, alongside verified media observation credit. Live-record canonical deduplication survives unrelated generations and evictions. Each record keeps an immutable `origin_gen_cursor`; its delta boundary is the text generation, so media-only additions do not advance it. `atlas_map(view="notes", query=...)` recalls notes through their sources across text and stored media observations.
- **V3.1 Slice A optional code structure.** The `[code]` extra uses only cached local Tree-sitter grammars for `.py`, `.js`, `.jsx`, `.mjs`, `.cjs`, `.ts`, `.tsx`, `.rs`, `.kt`, and `.kts`. Exact-interval `focus_window()` opening keeps the body contiguous, can add a verified `scope.header`, and checks the whole scope including withheld bytes. A disposable RAM-only certified code-byte cache is bounded at `16 MiB`, with zero SQLite and zero disk sidecars. Lazy per-request `atlas_map` enrichment adds `scope: Lx-Ly` cues and up to two witnessed one-hop candidate leads. Warm neighbor resolution measured `0.66 ms` p95 on one 13 KiB JavaScript input.
- **Persistent indexing and incremental maintenance.** Parser-free chunks, lexical signatures, centered dense vectors, immutable generation manifests, and content-addressed reuse for unchanged units.
- **Local CPU encoders.** Deterministic hashing by default when no local semantic model is available, or a locally cached `bge_small_int8` ONNX model. Fresh indexing never downloads a model silently. When an existing ONNX index is opened again and enough memory is free, its model is loaded in the background before the first question.
- **Models from this computer only.** Paths of search, speech, and conflict-scoring models that lead to another computer (network paths, mapped remote drives, and links or junctions to them) are refused before anything there is opened.
- **Text, code, PDF, DOCX, and XLSX support.** Raw text spans and extractor-pinned container passages use the same custody model. XLSX extraction (`xlsx_xml_v1`) reads stored cell values only: numbers keep their exact digits, date serials stay numeric, cached formula results are labeled `cached:`, formulas are never evaluated or exposed, and uncalculated formulas have no value.
- **Scope-coherent opening.** `atlas_open` returns the enclosing supported code declaration, prose section, PDF page, DOCX paragraph group, or XLSX row block, and says when it is incomplete. Python works without the optional grammar extra; the other Slice A languages require their cached grammar. Where no whole scope is known, it returns the text around the passage up to `max_chars`, marked as incomplete; if something nearby is withheld, it returns the passage alone.
- **Whole container neighborhoods.** DOCX opening packs up to 12 verified paragraphs within the `65,536`-byte reply budget and exposes `para_nav`; merely named neighbors earn no confirmation credit. XLSX opening packs up to 50 whole rows or `3,840` bytes per block, except that one oversized row remains whole in its own block, and exposes `sheet_nav` with locators of the form `xlsx:sheet=S;rows=A-B`.
- **Normalized conflict queries.** `atlas_map(view="conflicts")` separates witnessed relationships from candidates. Natural requests such as `find contradictions` become unfiltered, `contradictions in liability cap` retains the subject `liability cap`, and quoted terms, lone conflict nouns, and names such as `conflicts.py` remain literal.
- **PDF pages in order.** `page_nav` names the pages before and after an opened page. From a page opened by a text pointer, a neighbour without text, such as a scan or a drawing, is named by a media pointer (`mptr:<hex>#pdf:page=<n>`) that opens its picture, unless a credential was found on it. `max_pages` (up to 5) adds the next pages that fit whole, and stops at the first one that is blank, withheld, or too long instead of skipping it.
- **Independent ranking.** Each file keeps its own place in a search. A PDF and a text file of the same name are two results, because their contents can differ.
- **Room for what differs.** When many candidates say nearly the same, a search shows a few of them and gives the other places to files that say something else. `similar_omitted` on a result counts the files left out for being like it. Two files that are alike only to each other are never dropped for that, since one word may make them contradict. Once three or more files are near-identical, for example two agreeing copies and an amendment that differs in one word, the third can be left out and counted in `similar_omitted`. A rare identifier in it that the question names usually keeps it, as far as there are places. Only passages in which neither credential check, of the index and of delivery, found anything from end to end are compared.
- **CPU multimodal observations.** An isolated worker reads PDF pages, images, WAV sound activity and speech, a bounded spread of video keyframes, and measures second by second how much moves where in a video, its color, cuts and sound. A search such as "movement on the left" then leads to parts of a video, `video:t=<start_ms>..<end_ms>`. Measuring goes on in quiet time and may be unfinished, and seconds that cannot be decoded are gaps: `coverage` gives the share of a part with nothing missing. These are measurements: they never say what somebody felt or meant. Text recognition and video need optional extras. `atlas_open(render=True)` shows a PDF page, an image, or up to nine frames of at most 15 seconds of a video after a credential check. When recognized media match a search but do not fit into the reply, `media_omitted` counts them.
- **Spoken audio to text on the CPU.** WAV speech is transcribed by a small local model (`moonshine_tiny_hybrid_onnx`, 55 MB) without PyTorch or an optional extra. [Add the model once](docs/MCP_SETUP.md); Atlas never downloads it, and uses only files whose SHA-256 is the pinned one. Each transcript window has a timed pointer, `mptr:<hex>#audio:t=<start_ms>-<end_ms>`. `atlas_open` returns audio transcripts with `trust_tier="derived_untrusted"` and `transcript_verified=false`, while `atlas_map` carries the enclosing `trust_tier="derived_untrusted"`.
- **Background watching and quiet-time work.** One daemon per index path is the sole writer authority, publishes frozen generations, and coordinates bounded maintenance. Adaptive RAM admission checks each heavy allocation against current host availability, a reserve, and any configured ceiling; refused work backs off without replacing the last valid generation.
- **Witnessed tensions.** Explicit references and supersessions, Word Track Changes, and unambiguous Python deprecation/call witnesses are separated from inferred candidates. Document codes are recognized with or without a colon (`Document code ABC-1`).
- **Optional local NLI enrichment, off by default.** Start with `--nli` or set `ATLAS_ENABLE_NLI=1` to use it; a model in the cache alone does not switch it on. A short-lived CPU subprocess scores candidates with a locally cached DeBERTa INT8 model; page numbers and document headers are kept from posing as contradictions, candidates stay labeled separately, and agents must open the supporting evidence before relying on them. Each round is bounded. New and changed passages go first, and part of every round is kept for older ones, so that steady editing does not keep them waiting for good.
- **Search by kind of file.** `modality="code"` spreads its results over folders, and `modality="config"` covers YAML, JSON, JSONC, TOML, INI, CFG, and XML files.
- **Bounded traces and change history.** `atlas_changes` with an earlier `gen_cursor` first brings the index up to date. If that cannot be finished within two seconds it says `refresh_incomplete` instead of returning a list that may be out of date. Verified opens can leave confirmations, dead ends, notes, and conflict candidates for later sessions.

### The four-tool Living MCP

| Tool | Purpose |
|---|---|
| `atlas_map` | Search the current map, get an overview, or list notes and conflict leads. Returns compact pointers and previews. |
| `atlas_open` | Return the verified scope or passage behind a current pointer, a picture of a PDF page or image, or what was heard in a recording, after checking its generation and file hash. |
| `atlas_changes` | List additions, edits, and removals since an earlier `gen_cursor`. Pointers of entries marked `current=true` belong to the current generation; the others may be retired. `atlas_open` still checks the file, credentials, and UTF-8 when one is opened. |
| `atlas_trace` | Record a persistent confirmation, dead end, note, or possible conflict against exact text and media pointers after satisfying the applicable open checks. |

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

`atlas connect` automatically configures supported project settings that are already present. If a client scans hidden and ignored files, [keep the index outside the folder](docs/MCP_SETUP.md#keeping-the-index-outside-the-folder) with `--index PATH`. Concurrent cooperating Atlas writers are serialized with a file lock. Existing conflicting Atlas entries and files that cannot be rewritten safely are left untouched, with manual instructions printed.

See [docs/MCP_SETUP.md](docs/MCP_SETUP.md) for per-client setup, privacy boundaries, troubleshooting, and a paired evaluation protocol.

## Measured V2a CPU receipts

These were recorded for the V2a commit `40c68cbb` and have not been repeated for V3.1. They are not promises for every corpus or machine.

| Check | Recorded result |
|---|---|
| Fresh serving RSS on `httpx` | `48 MiB` with the hash encoder; `173 MiB` with local `bge_small_int8` ONNX |
| ONNX CPU memory retention | Disabling the CPU BFC arena and memory-pattern retention cut RSS by about `85%` in the isolated comparison, with byte-identical embeddings |
| Optional NLI isolation | `0.0234 MiB` daemon-parent residual RSS growth after four scoring cycles with cached DeBERTa INT8 |
| CPU test suite | `469/469` tests passed in the pinned PyTorch-free verification run |
| Behavioral parity | `20/20` ONNX and `20/20` hash parity checks against the preceding living-index implementation |
| Working-state compatibility | `14/14` working-state and delta golden tests passed |

These receipts establish engineering behavior: memory bounds, isolation, parity, and test health. They do not establish answer-quality or cost superiority.

## Measured V2e search receipts

Recorded on one developer PC, on the CPU, with the local `bge_small_int8` model unless noted. They measure which files a search returns, not whether an agent answers better.

| Check | V2d.1 | V2e |
|---|---|---|
| Invented 512-file folder with 62 near-copies of each of six notices, 5 questions: deciding files found at `k=8` | `0.37` ONNX; `0.43` hash | `0.87` ONNX; `0.80` hash |
| The same at `k=20` | `0.43` ONNX; `0.43` hash | `1.00` ONNX; `1.00` hash |
| 12 questions on two real folders: needed files found at `k=8` / `k=20` | `0.90` / `0.94` | `0.94` / `1.00`; no question lost a file |
| Search time on 48,235 passages, `k=8`, p50 / p95 | `84` / `106 ms` | `224` / `288 ms` |

The comparison itself takes under `10 ms` (p95). The rest of the added time comes from looking at 128 candidates instead of 16. That is the price of this release: a search now takes about two to three times as long. An earlier run on the same PC was faster in both columns (p95 `92` and `240 ms`). All of this was recorded before the stricter credential check of compared passages and small corrections to the selection, and was not measured again; [DESIGN.md](DESIGN.md) says what the check adds in time.

## Honest status

### Working on `research-review`

The four-tool living server, single-writer incremental index, exact-span verification, scope-coherent opening, PDF navigation and rendering, WAV speech-to-text, video measurements and frame sheets, change journal, unified text/media traces, witnessed tensions, optional subprocess NLI, optional cached code grammars, and CPU resource guards are implemented and covered by mechanical tests. Those tests establish behavior, not general user value. Automatic project configuration and a generic stdio server command are available for MCP-compatible clients.

### Matched live evidence

| Workload | Observed result | Scope and remaining question |
|---|---|---|
| Multi-document read-only tasks | `13` blind-graded triplets: the shipped compact default reduced modeled inference cost by `15.7%` (95% clustered CI `[-$0.117, -$0.018]`), with blind quality `99.4` versus `99.5`. Agent wall time fell `15.1%`; combined startup and refresh added `3.3 s`. | A compact-default result on this panel, not a universal lifecycle saving. |
| Multimodal lifecycle tasks | `13` blind-graded triplets: quality rose `68.75 -> 100.0`, modeled cost fell `5.6%`, and agent wall time fell `31.1%`. One contaminated Native triplet was excluded from the reported quality comparison. | Strong evidence for this workload only; do not transfer the margin to code or unrelated corpora. |
| Everyday codebases | Earlier `89e4e75` rounds had individual plain-wording wins of about `22%–40%` on large repositories, but median token overhead was `+8.8%`. Agents made `0/9` verified opens on ★-hit tasks because they used native `Read` on narrow lexical chunks. | `fa31b567` stopped unnecessary calls on exact code-term tasks. Slice A live code economics and Slice C matched two-session persistent-memory economics remain under evaluation, not general wins. |

The earlier December 22–23 evaluation remains a failure signal: a `67%` token reduction on deep-digging work coincided with flat or regressed answer scores. Token savings alone are not a product win.

### Actively tested and improved next

1. **Code and persistent-memory economics.** Measure Slice A and Slice C under matched live workflows, including startup, refresh, maintenance, and adoption, before claiming a general code or cross-session win.
2. **Code-scope coverage.** Cached grammars cover only the listed languages and compatible declarations. Unsupported code still returns honest context, and a carve-out elsewhere in a document can lie outside the returned scope.
3. **Media beyond recognized text.** Charts and pictures without readable text are found by file name only, and image regions cannot be opened separately. Of video, only keyframe text, speech, movement, color, cuts and sound are searchable: objects, people and actions are not recognized, so look at the frames. Speech is read from WAV files and videos only, by a small model that can mishear names and numbers. Sound that does not pass the acoustic gate is not transcribed, so a missing transcript is not proof of silence. Whether video measurements lead to better answers than evenly spaced frames has not been shown.
4. **Limits of near-duplicate handling.** The freed places can go to files that hardly match. A deciding file that shares few words with the question can still be missed at `k=8`. Of three or more near-identical files, the one that contradicts the others can be left out and counted. A rare identifier named in the question protects a file only within the bounded reserve.
5. **Phrasing mismatch and adoption.** Retrieval, conflict leads, and traces must improve grounded work under matched instructions and budgets, not merely reduce tool calls or tokens.

No current claim should read “Atlas beats blind search” without a matched, grounded, full-lifecycle result on the exact workload.

## Evidence custody

Pointers belong to one immutable generation. `atlas_open` accepts only a current pointer, checks that the source is still admitted, and verifies the whole-file identity and exact span before releasing text. Stale generations and changed sources are refused rather than silently rebound. Logical withdrawal removes sources from accepted serving generations; it is not a claim of immediate physical erasure from every retained artifact.

See [DESIGN.md](DESIGN.md) for the normative shipped-system and custody contract and [LESSONS.md](LESSONS.md) for failed mechanisms and their limits.

## Repository map

- [GOAL.md](GOAL.md): mission and acceptance gates.
- [DESIGN.md](DESIGN.md): exact shipped implementation, custody rules, design rationale, and open proof obligations.
- [docs/MCP_SETUP.md](docs/MCP_SETUP.md): installation and MCP client setup.
- [LESSONS.md](LESSONS.md): empirical lessons and historical decisions.
- [CONTRIBUTING.md](CONTRIBUTING.md): how to contribute useful real-world evidence.
