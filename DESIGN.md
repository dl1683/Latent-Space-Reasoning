# Latent Atlas Design

> **Active architecture:** Living Atlas V2d.1 on `research-review`, built on V2d at `f84ec02e`.
>
> [GOAL.md](GOAL.md) defines the mission. [ARCHITECTURE.md](ARCHITECTURE.md) is the normative description of exact shipped behavior and custody. This document explains the active design, measured boundaries, and what must still be proved.

## 1. Mission and non-goals

The mission is a **consumer-hardware, multimodal, self-maintaining Latent Atlas MCP** for Claude Code, OpenCode, Codex, Cursor, and other MCP clients. It must lower the lifecycle cost of correct work over a changing corpus, or recover grounded answers that ordinary search misses, without requiring a large local model or a workstation GPU.

The active system favors simple, inspectable state:

1. exact source custody rather than generated provenance;
2. independently maintained per-source representations rather than stale cross-source caches;
3. explicit witnesses separated from inferred leads;
4. bounded background maintenance rather than uncontrolled enrichment; and
5. paired real-user evidence rather than synthetic quality claims.

Standalone large-model and GPU KV-cache research is retired and archived. It is not part of the active path.

## 2. V2d.1 shipped boundary and what is open

| Area | Shipped in V2d.1 | Open |
|---|---|---|
| Corpus modalities | Text, code, PDF, and DOCX passages; observations of PDF pages, images, WAV sound activity and speech, and video keyframes | Charts and pictures without readable text; speech in other formats and in video |
| MCP tools | `atlas_map`, `atlas_open`, `atlas_changes`, `atlas_trace` | Same four-tool surface; no parallel replacement API |
| Evidence opening | Enclosing Python function/class, prose section, page, or paragraph, with explicit completeness and continuations, or else the text around the passage; up to five PDF pages in one call; PDF `page_nav`, also through pages without text; `atlas_open(render=True)`; timed `mptr:<hex>#audio:t=<start_ms>-<end_ms>` pointers | Enclosing scopes in other languages; region-level opening of images |
| Search results | Every file ranked on its own, without grouping by file name; `media_omitted` counts matching media that did not fit | Answer quality on real work |
| Relational state | Witnessed tensions, candidate NLI leads, bounded traces, change journal, versioned media-observation sidecar | Region/time-linked relations |
| Compute | CPU-only hash or local ONNX service; bounded NLI and media subprocesses; background loading of the search model of a reopened index; model paths limited to this computer | Resource receipts for V2d.1 |
| Evaluation | Mechanical and custody tests; `atlas selftest` | Paired real-user cost and quality on OpenCode and Claude Code: active, no result yet |

Recognized media text is an untrusted observation, not source text. `atlas_open` returns audio transcripts with `trust_tier="derived_untrusted"` and `transcript_verified=false`, while `atlas_map` carries the enclosing `trust_tier="derived_untrusted"`.

## 3. Working state

Persistent state has three practical layers:

$$W_t = (D_t, Z_t, R_t).$$

- **Custody $D_t$:** immutable generation identities, source and derived pointers, extractor pins, withdrawal state, and exact span hashes.
- **Per-source latent state $Z_t$:** independently reusable lexical and dense representations for active units. Unchanged content can be reused without reconstructing unrelated sources.
- **Relational and behavioral state $R_t$:** bounded traces, witnessed and candidate tensions, and generation-to-generation change history.

This $R_t$ is not a claim of learned world dynamics. Verified edges and agent notes have different epistemic weight, and inferred candidates never become facts merely because a model scored them.

Temporary query-time ranking and fusion operate on the current published bundle. A source edit does not preserve obsolete cross-source interactions.

## 4. Shipped component map

| Component | Responsibility |
|---|---|
| `atlas/snapshot.py`, `atlas/engine.py`, `atlas/chunk.py` | Persistent snapshots, content-defined units, lexical/dense retrieval, bounded RRF, incremental maintenance, and generation pins |
| `atlas/extract.py` | Bounded PDF/DOCX extraction under an extractor identity that can be checked again at open time |
| `atlas/embed.py` | Hash and local ONNX encoders, the check that keeps their paths on this computer, singleton reuse, CPU thread bounds, and disabled ONNX CPU arena/memory-pattern retention |
| `atlas/ram_guard.py` | Cross-platform admission and memory guards for bounded consumer-CPU work |
| `atlas/_filelock.py` | Small standard-library lock primitive shared by cooperating writers |
| `atlas/tensions.py` | Generation-bound witnessed references, supersessions, document codes with or without a colon, OOXML revisions, Python witnesses, and clearly labeled candidates |
| `atlas/traces.py` | Bounded-decay traces, verified-open semantics, and locator-aware change history |
| `atlas/worker_sup.py` | One bounded heavy subprocess at a time, with timeouts, cancellation, and process-tree reaping |
| `atlas/nli_worker.py` | Optional local CPU NLI scoring with cached model artifacts and isolated native memory; page numbers and document headers are left out of the comparison |
| `atlas/_scope_open.py` | Bounded enclosing scopes and exact verbatim windows for `atlas_open` |
| `atlas/media_obs.py`, `atlas/media_worker.py` | Census of media files, observations bound to their exact bytes, and the isolated CPU process that makes them |
| `atlas/_moonshine.py` | Offline speech-to-text with one SHA-256-pinned model, `moonshine_tiny_hybrid_onnx` (FP32 encoder, UINT8 decoder), and the check that keeps speech model lookups off network paths |
| `atlas/visual_open.py` | Bounded page and image rendering, refused when a credential is found |
| `atlas/daemon.py` | Folder watcher, single writer, quiet-time reconciliation, fair scheduling of conflict scoring, sidecar persistence, and atomic bundle publication |
| `atlas/mcp_living.py` | Standard-library stdio proxy, four tool handlers, bounded replies, and actionable errors |
| `atlas/connect.py`, `atlas/entrypoint.py`, `atlas/selftest.py` | Lightweight CLI dispatch, non-destructive project MCP configuration, and the end-to-end installation check |

The older pointer-only `atlas/mcp_orient.py` remains compatibility code. It is not the active onboarding or architecture path.

## 5. The four-tool Living MCP

### `atlas_map`

Searches the active generation or returns an overview, notes, and conflict leads. Results contain pointers and short previews, not a claim that the ranking is complete. Files are ranked independently: a PDF and a text file of the same name are separate results, since equal names do not mean equal content. Only passages with exactly the same content are merged. `view="conflicts"` keeps witnessed relationships separate from unverified candidates.

### `atlas_open`

Accepts a pointer issued for the current generation, not an arbitrary path or byte range. Before releasing text it checks source admission, generation identity, whole-file SHA-256, and exact span identity. Derived PDF/DOCX text is re-derived under the pinned extractor contract.

By default (`scope="auto"`) it returns the enclosing scope, and `scope.complete` and `continuation` say what is missing; `scope="unit"` returns only the indexed passage. Where no whole scope is known, `scope.kind` is `context`: the text around the passage up to `max_chars`, marked as incomplete, or the passage alone if something nearby is withheld.

PDF pages add `page_nav`. Opened by a text pointer, a page names a neighbour with text by its first passage. One without text is named by a media pointer, but only if the list of media files belongs to the same generation, names exactly the indexed bytes, and no credential is known on that page; this is checked before the open is recorded as use and again just before the reply is released. A page rendered from a media pointer (`mptr:`) names its neighbours by their media pointers without that credential check. Instead, its reply is refused if the list of media files changed at all meanwhile, and a neighbour on which a credential was found is refused when it is opened. `max_pages` adds the following pages that fit whole and stops at the first gap, so that no page is skipped silently. `render=true` returns a picture of a page or image. For a recording it returns the transcript windows with their times, and `transcription` says how much was read and lists the `gaps`. Windows that did not pass the acoustic gate were not transcribed and are not proof of silence. A successful call proves the returned bytes, not that they are all the context an answer needs.

### `atlas_changes`

Returns source additions, modifications, removals, and available locator transitions after a supplied `gen_cursor`. Missing history or uncertain locators are reported explicitly instead of reconstructed by guesswork. A history can span several publications, so entries whose pointers belong to the current generation are marked `current=true`; the pointers of the others may be retired. The mark does not promise that they open: `atlas_open` still checks the file, credentials, and UTF-8 at that time.

### `atlas_trace`

Records `confirmed`, `dead_end`, `note`, or `conflict` findings against opened pointers. Conflict traces are candidates. Notes are agent-authored context, not source evidence, and later readers must open their supporting pointers.

## 6. Maintenance and publication

One daemon owns a folder's writer path:

1. watch file metadata and periodically rehash to catch changes that metadata misses;
2. let a changing file settle before publishing it;
3. maintain changed units while reusing eligible unchanged content;
4. invalidate every tension touching a changed, removed, or hash-mismatched endpoint;
5. persist generation-bound traces and change history;
6. publish one frozen bundle containing the snapshot and sidecars; and
7. reconcile deeper relations during bounded quiet time.

Optional enrichment runs outside the writer fence. Before a worker result is merged, the writer rechecks the generation, policy/model identity, and endpoint hashes against the latest bundle. Failed, timed-out, or stale enrichment is discarded and never holds back a valid source edit.

Conflict scoring is bounded for each generation: at most 256 passages are compared, 64 pairs queued, and 16 pairs sent to one worker. Passages of the latest publication go first. A share of the comparisons and the second place in the queue belong to older passages, which take turns by descending unit id and start again from the top. New passages therefore do not go ahead of older ones already waiting, and once a worker has been asked to score a pair, its turn ends only when the scores are accepted: not when the worker is busy, fails, or is given up, nor when its result is rejected or overtaken by an edit. A pair whose passages cannot be read is passed over. This order is kept in memory only and starts afresh with a new index history.

An operating-system lock permits one daemon per folder. `atlas connect` uses a separate per-target lock to serialize cooperating Atlas configuration writers while preserving existing settings. This lock is not a guarantee against arbitrary editors that do not cooperate with it.

## 7. Consumer-CPU resource design

- **No PyTorch requirement.** The default install uses NumPy, SciPy, ONNX Runtime, tokenizers, PyMuPDF, and Pillow.
- **Offline encoder choice.** Explicit options win. Existing manifests keep their encoder identity. Fresh indexes use a valid local `bge_small_int8` model when present and deterministic hashing otherwise. Missing models do not cause a silent download or dimension change.
- **Offline speech model.** The speech model is used only if it is already on the computer and its bytes match the pinned digests. Without it, Atlas reports only where there is sound. `ATLAS_STT=off` switches transcription off.
- **Models from this computer only.** Paths of search, speech, and NLI models are checked part by part before they are opened. UNC paths, mapped remote drives, and links or junctions that lead to one are refused.
- **Model loading ahead of use.** When an existing ONNX index is opened again, its model is loaded in the background if enough memory is free, and otherwise with the first question that needs it.
- **Bounded ONNX retention.** `enable_cpu_mem_arena=False` and `enable_mem_pattern=False` avoid retaining the largest batch arena. The isolated comparison measured about `85%` lower RSS with byte-identical embeddings.
- **Fresh-process receipts.** Serving `httpx` measured `48 MiB` RSS with hashing and `173 MiB` with `bge_small_int8`.
- **Subprocess isolation.** Four cached DeBERTa INT8 NLI cycles left `0.0234 MiB` residual RSS growth in the daemon parent.
- **Verified V2a baseline (`40c68cbb`).** The pinned verification run passed `469/469` CPU tests, with `20/20` ONNX and `20/20` hash behavioral parity checks.

These figures are scoped receipts, not universal RAM or latency guarantees. Cold builds, large containers, and different models require their own measurements.

## 8. Witnesses, candidates, and traces

**Verified tension channels** require direct evidence: unambiguous references or supersessions with witnesses, native OOXML Track Changes, or exact Python deprecation/call relationships. **Candidate channels** include ambiguous structural leads and optional NLI scores. Candidates remain labeled and require `atlas_open` verification.

Trace reinforcement is tied to verified opens rather than map impressions. Decay and capacity limits prevent unlimited reinforcement and storage. Experimental trace reranking is not enabled by default.

This separation addresses two failure modes: treating similarity as contradiction, and allowing an inferred conflict to outrank an exact supersession or redline.

## 9. Empirical boundaries that still apply

- Static pointer-only and compact four-pointer orientation failed to prove an economic advantage for adaptive agents on searchable text and code.
- Persistent dense graph storage lost to exact lazy reconstruction across the tested lifecycle tariffs.
- Automatic symbolic working-state invalidation did not beat plain rolling citations plus file diff in its final matched live comparison.
- The December 22–23 live evaluation reported `67%` lower token use on deep-digging tasks, but Claude Opus stayed `179/200`, Claude Sonnet regressed `154/200 -> 145/200`, and Enron regressed `30/30 -> 28/30` on phrasing mismatch. Token savings alone are not a product win.
- Follow-up scope analysis found that single-unit opening can omit control flow and downstream carve-outs. Scope-coherent opening, shipped in V2b, is therefore a correctness requirement, not cosmetic context expansion.

The detailed decisions and controls are retained in [LESSONS.md](LESSONS.md) and [atlas/benchmarks/RESULTS.md](atlas/benchmarks/RESULTS.md).

## 10. Promotion gates

V2b shipped the media-observation sidecar and scope-coherent opening, V2c.1 added local speech-to-text, V2d widened what one call can open, and V2d.1 corrected ranking, scoring order, and navigation. What remains before any quality or cost claim is **paired real-user evaluation**, now active on OpenCode and Claude Code. Match instructions, models, task order, and budgets; record tool traces, grounded quality, tokens, dollars, wall time, build/maintenance cost, and failures.

A candidate is promoted only when it preserves custody and unrelated answers, handles edits and withdrawals causally, improves grounded completion or cost against ordinary search under matched conditions, and stays within its measured consumer-CPU budget. A mechanism that fails its control is retired rather than retained as another production path.
