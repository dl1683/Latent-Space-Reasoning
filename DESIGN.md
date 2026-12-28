# Latent Atlas Design

> **Active architecture:** Living Atlas V2f on `research-review`, built on V2e.1 at `7be8df33`.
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

## 2. V2f shipped boundary and what is open

| Area | Shipped in V2f | Open |
|---|---|---|
| Corpus modalities | Text, code, PDF, and DOCX passages; observations of PDF pages, images, WAV sound activity and speech, and video keyframes | Charts and pictures without readable text; speech in other formats and in video |
| MCP tools | `atlas_map`, `atlas_open`, `atlas_changes`, `atlas_trace` | Same four-tool surface; no parallel replacement API |
| Evidence opening | Enclosing Python function/class, prose section, page, or paragraph, with explicit completeness and continuations, or else the text around the passage; up to five PDF pages in one call; PDF `page_nav`, also through pages without text; `atlas_open(render=True)`; timed `mptr:<hex>#audio:t=<start_ms>-<end_ms>` pointers | Enclosing scopes in other languages; region-level opening of images |
| Search results | Every file ranked on its own, without grouping by file name; near-duplicate passages make way for others, counted by `similar_omitted`; `media_omitted` counts matching media that did not fit | Answer quality on real work |
| Relational state | Witnessed tensions, candidate NLI leads if switched on, bounded traces, change journal, versioned media-observation sidecar | Region/time-linked relations |
| Compute | CPU-only hash or local ONNX service; bounded media subprocesses, and NLI ones if switched on; background loading of the search model of a reopened index; model paths limited to this computer | Resource receipts for V2f |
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
| `atlas/_diversify.py` | Which near-duplicate candidates of a search make way for others: a pure function of one published bundle |
| `atlas/mcp_living.py` | Standard-library stdio proxy, four tool handlers, bounded replies, and actionable errors |
| `atlas/connect.py`, `atlas/entrypoint.py`, `atlas/selftest.py` | Lightweight CLI dispatch, non-destructive project MCP configuration, and the end-to-end installation check |

The older pointer-only `atlas/mcp_orient.py` remains compatibility code. It is not the active onboarding or architecture path.

## 5. The four-tool Living MCP

### `atlas_map`

Searches the active generation or returns an overview, notes, and conflict leads. Results contain pointers and short previews, not a claim that the ranking is complete. Files are ranked independently: a PDF and a text file of the same name are separate results, since equal names do not mean equal content. Only passages with exactly the same content are merged. Among near-duplicates, some make way for files that say something else (section 6). `view="conflicts"` keeps witnessed relationships separate from unverified candidates.

Where a note loses pointers because a reply is too long, `pointers_omitted` counts them. `modality="config"` covers YAML, JSON, JSONC, TOML, INI, CFG, and XML. `modality="code"` prefers results from different folders. The texts of all four tools and the server instructions together stay within 3,000 characters, since every session pays for them.

### `atlas_open`

Accepts a pointer issued for the current generation, not an arbitrary path or byte range. Before releasing text it checks source admission, generation identity, whole-file SHA-256, and exact span identity. Derived PDF/DOCX text is re-derived under the pinned extractor contract.

By default (`scope="auto"`) it returns the enclosing scope, and `scope.complete` and `continuation` say what is missing; `scope="unit"` returns only the indexed passage. Where no whole scope is known, `scope.kind` is `context`: the text around the passage up to `max_chars`, marked as incomplete, or the passage alone if something nearby is withheld.

PDF pages add `page_nav`. Opened by a text pointer, a page names a neighbour with text by its first passage. One without text is named by a media pointer, but only if the list of media files belongs to the same generation, names exactly the indexed bytes, and no credential is known on that page; this is checked before the open is recorded as use and again just before the reply is released. A page rendered from a media pointer (`mptr:`) names its neighbours by their media pointers without that credential check. Instead, its reply is refused if the list of media files changed at all meanwhile, and a neighbour on which a credential was found is refused when it is opened. `max_pages` adds the following pages that fit whole and stops at the first gap, so that no page is skipped silently. `render=true` returns a picture of a page or image. For a recording it returns the transcript windows with their times, and `transcription` says how much was read and lists the `gaps`. Windows that did not pass the acoustic gate were not transcribed and are not proof of silence. A successful call proves the returned bytes, not that they are all the context an answer needs.

### `atlas_changes`

With a `gen_cursor` it first asks the writer thread to check the folder and waits for the published result, for at most two seconds; callers that wait together share one check. If the check is not finished, or not complete because a file could not be read, the reply is the error `refresh_incomplete` with a reason, and the cursor does not move: an empty list always means that a completed check found no change. The check compares size and time of change; an edit that alters neither is left to the periodic rehash (section 7). A waiting caller puts that rehash off for at most two checks; whoever then waits for it longer than two seconds is told `refresh_incomplete`, and the rehash goes on.

Returns source additions, modifications, removals, and available locator transitions after a supplied `gen_cursor`. Missing history or uncertain locators are reported explicitly instead of reconstructed by guesswork. A history can span several publications, so entries whose pointers belong to the current generation are marked `current=true`; the pointers of the others may be retired. The mark does not promise that they open: `atlas_open` still checks the file, credentials, and UTF-8 at that time.

### `atlas_trace`

Optional, like `atlas_changes`. Records `confirmed`, `dead_end`, `note`, or `conflict` findings against opened pointers. Conflict traces are candidates. Notes are agent-authored context, not source evidence, and later readers must open their supporting pointers.

## 6. Near-duplicates in a search

A folder with dozens of near-copies of one notice used to fill an answer with them. `atlas_map` now compares up to 128 candidates and chooses `2k` passages, from which the `k` files are formed as before.

- **Alike.** Two passages are near-duplicates if the cosine of their stored vectors is at least `0.95`, or if they share at least `0.75` of their distinct words (Jaccard). Without vectors, words alone decide. Nothing is encoded or read from disk, and there are no word lists or name patterns.
- **What makes way.** A passage makes way for a higher-ranked one like it if both are of the same file, or if at least one of the two is alike with three or more files, itself included. Two files that are alike only to each other therefore both stay, however many passages say it: "permitted" and "prohibited" can differ in one word.
- **Where that ends.** This holds for two files, not for any number. Once three or more are near-identical, for example two agreeing copies and an amendment that differs in one word, the third can make way and is only counted in `similar_omitted`, also if it is the one that contradicts. A rare identifier in it that the query names keeps it as far as there are places, as said next.
- **What stays.** The first two files, and files with an identifier of the query in their text or path if only a few candidates have it. At most four such files are looked out for, and at most the last two places are held for those not shown yet, so not all four are sure of one. Such an identifier moves ahead of nobody. An identifier that a whole series shares protects nothing.
- **Filling up.** What made way fills the places left over, in rank order.
- **Old order.** Nothing makes way for `k` up to 2, with `include_bridges`, when a search has no more than `k` certified candidates, or when an unfiltered search has no more than `2k` of them or of certified passages in all: there, files that match would only make way for files that hardly do.

`similar_omitted` on a result counts the files that made way for one of its passages and are not in the answer. Each file is counted once, and only among the 128 compared, so the count can be too low but not too high. It is the first thing dropped when a reply is too long.

**Custody.** Every published bundle carries `clean_units`: the ids of the passages in which no credential was found from end to end, not only in the preview. Two guards must agree on that, the one of the index and the one of delivery, since each finds forms that the other does not (`db_password_prod = ...`, or a name on one line and its value on the next). Both look at the whole file or document, and again at each passage put on one line and at all passages of it joined to one line, so that a credential split between passages is found however long it is. Every passage that such a find touches is uncertified, and the find is cut out of its preview, and a title that is part of one is not shown, before anything is saved. A value without quotes ends on that one line only at a comma or semicolon, so a passage after a split credential can lose part of its preview too. Text that is not UTF-8, a guard that failed, paragraphs withheld from a Word file, and files whose name marks them as secret are never certified. The verdicts are saved with the previews (`atlas.previews.v4`); previews saved without them, or by a version that asked only one guard, are made again. The search leaves every passage outside `clean_units` in its ranked place and excludes it before any similarity, count of alike files, identifier match, or omission count is computed. A passage that was not read yet, as just after a large first index, is outside too, so for that time less is diversified. Once more than `2k` passages are certified, or one if the search is filtered, a search looks at 128 candidates (`8k`, at most 160, if filtered) and no longer reserves places for other folders.

Passages that are not certified, and files that may not be shown, also take places among the candidates. A search therefore asks for more: at first for twice as many as the certified share of the index suggests, so that one ranking is mostly enough, then for as many as are still missing, in at most three further steps and for at most 256 more in all. If certified candidates may still be out of sight after that, `similar_omitted` is left out of the whole reply instead of giving a count that depends on them. Counts are taken from the answer as it would be without uncertified passages. If a file that made way is in the answer all the same, for an uncertified passage, the result it made way for gets no count, rather than one that is lower. One boundary remains: `orient()` ranks before this filter, so its word statistics and vector centering, and with them close decisions on the order, reflect the whole indexed corpus.

**Measured.** In an invented 512-file folder with 62 near-copies of each of six notices, the deciding files found at `k=8` rose from `0.37` to `0.87` with the ONNX encoder and from `0.43` to `0.80` with hashing, and at `k=20` from `0.43` to `1.00` with both. On 12 questions over two real folders no question lost a file. The comparison takes under `10 ms` (p95), but looking at 128 candidates makes a whole search on 48,235 passages slower: p95 `106 -> 288 ms` at `k=8` and `142 -> 297 ms` at `k=20`. Most of that was spent on details of candidates that are not shown. Since V2f a search works out these identifying terms only for shown passages that have no preview yet; the gain was not measured. These figures are from before both guards had to agree, before a search asked for more on account of uncertified passages, and before places were reserved per file; they were not measured again. What the second of these adds, in one local run at `k=8` on an invented index of 12,205 passages with hashing (p50): `110 ms` if all are certified, `144 ms` if 93% are, about the share in this repository, and `273 ms` if half are, as while a large first index is still being read.

**Limits.** The freed places can go to files that hardly match. A contradicting file that shares few words with the question was still missed at `k=8` in the invented folder. Near-identical files often stay above the thresholds when they differ in one word or one number, with either encoder; the hash encoder keeps numbers of three or more digits but skips shorter ones. Checking each passage on one line, and all of them joined, takes about two and a half times as long as reading a file did before, without encoding: in one local run, from `7.2 s` to `17.7 s` for `3.1 MB` of this repository's code and text.

## 7. Maintenance and publication

One daemon owns a folder's writer path:

1. watch file metadata and periodically rehash to catch changes that metadata misses;
2. let a changing file settle before publishing it;
3. maintain changed units while reusing eligible unchanged content;
4. invalidate every tension touching a changed, removed, or hash-mismatched endpoint;
5. persist generation-bound traces and change history;
6. publish one frozen bundle containing the snapshot and sidecars; and
7. reconcile deeper relations during bounded quiet time.

Optional enrichment runs outside the writer fence. Before a worker result is merged, the writer rechecks the generation, policy/model identity, and endpoint hashes against the latest bundle. Failed, timed-out, or stale enrichment is discarded and never holds back a valid source edit.

Conflict scoring by the NLI model is off unless the daemon is started with `--nli` or `ATLAS_ENABLE_NLI=1`. While it is off, no model is looked for, no pair is formed, and no worker starts; saved NLI leads are kept but not shown. When on, it is bounded for each generation: at most 256 passages are compared, 64 pairs queued, and 16 pairs sent to one worker. Passages of the latest publication go first. A share of the comparisons and the second place in the queue belong to older passages, which take turns by descending unit id and start again from the top. New passages therefore do not go ahead of older ones already waiting, and once a worker has been asked to score a pair, its turn ends only when the scores are accepted: not when the worker is busy, fails, or is given up, nor when its result is rejected or overtaken by an edit. A pair whose passages cannot be read is passed over. This order is kept in memory only and starts afresh with a new index history.

An operating-system lock permits one daemon per folder. `atlas connect` uses a separate per-target lock to serialize cooperating Atlas configuration writers while preserving existing settings. This lock is not a guarantee against arbitrary editors that do not cooperate with it.

## 8. Consumer-CPU resource design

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

## 9. Witnesses, candidates, and traces

**Verified tension channels** require direct evidence: unambiguous references or supersessions with witnesses, native OOXML Track Changes, or exact Python deprecation/call relationships. **Candidate channels** include ambiguous structural leads and NLI scores, which are off by default. Candidates remain labeled and require `atlas_open` verification.

Trace reinforcement is tied to verified opens rather than map impressions. Decay and capacity limits prevent unlimited reinforcement and storage. Experimental trace reranking is not enabled by default.

This separation addresses two failure modes: treating similarity as contradiction, and allowing an inferred conflict to outrank an exact supersession or redline.

## 10. Empirical boundaries that still apply

- Static pointer-only and compact four-pointer orientation failed to prove an economic advantage for adaptive agents on searchable text and code.
- Persistent dense graph storage lost to exact lazy reconstruction across the tested lifecycle tariffs.
- Automatic symbolic working-state invalidation did not beat plain rolling citations plus file diff in its final matched live comparison.
- The December 22–23 live evaluation reported `67%` lower token use on deep-digging tasks, but Claude Opus stayed `179/200`, Claude Sonnet regressed `154/200 -> 145/200`, and Enron regressed `30/30 -> 28/30` on phrasing mismatch. Token savings alone are not a product win.
- Follow-up scope analysis found that single-unit opening can omit control flow and downstream carve-outs. Scope-coherent opening, shipped in V2b, is therefore a correctness requirement, not cosmetic context expansion.

The detailed decisions and controls are retained in [LESSONS.md](LESSONS.md) and [atlas/benchmarks/RESULTS.md](atlas/benchmarks/RESULTS.md).

## 11. Promotion gates

V2b shipped the media-observation sidecar and scope-coherent opening, V2c.1 added local speech-to-text, V2d widened what one call can open, V2d.1 corrected ranking, scoring order, and navigation, V2e keeps near-copies from burying other files, and V2f shortens the fixed texts of each session and keeps change lists fresh. What remains before any quality or cost claim is **paired real-user evaluation**, now active on OpenCode and Claude Code. Match instructions, models, task order, and budgets; record tool traces, grounded quality, tokens, dollars, wall time, build/maintenance cost, and failures.

A candidate is promoted only when it preserves custody and unrelated answers, handles edits and withdrawals causally, improves grounded completion or cost against ordinary search under matched conditions, and stays within its measured consumer-CPU budget. A mechanism that fails its control is retired rather than retained as another production path.
