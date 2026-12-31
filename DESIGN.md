# Latent Atlas Design

> **Active design and shipped-system contract:** Living Atlas V3.1 at `537c341d` on `research-review`, including V3.0 (`fa31b567`), Slice C (`95625ecb`), Slice A (`9a430ec9`), and the current container and conflict-query behavior. Video measurement and frame sheets are newer than that commit and are current on `research-review`.
>
> [GOAL.md](GOAL.md) defines the mission. This document is the normative shipped-system and custody contract and explains active design rationale and the roadmap. [README.md](README.md) preserves current receipts and evaluation status; [LESSONS.md](LESSONS.md) records empirical decisions.

## 1. Mission and non-goals

The mission is a **consumer-hardware, multimodal, self-maintaining Latent Atlas MCP** for any MCP-compatible client. It must lower the lifecycle cost of correct work over a changing corpus, or recover grounded answers that ordinary search misses, without requiring a large local model or a workstation GPU.

The active system favors simple, inspectable state:

1. exact source custody rather than generated provenance;
2. independently maintained per-source representations rather than stale cross-source caches;
3. explicit witnesses separated from inferred leads;
4. bounded background maintenance rather than uncontrolled enrichment; and
5. paired real-user evidence rather than synthetic quality claims.

Standalone large-model and GPU KV-cache research is retired and archived. It is not part of the active path.

## 2. V3.1 shipped boundary and what is open

| Area | Current on `research-review` | Open |
|---|---|---|
| Corpus modalities | Text, code, PDF, DOCX, and XLSX passages; observations of PDF pages, images, WAV sound activity and speech, video keyframes and speech, and movement, color, cuts and sound of the seconds of a video that were measured so far and could be decoded | Charts and pictures without readable text; speech in other audio formats; objects, people and actions in video |
| MCP tools | Exactly `atlas_map`, `atlas_open`, `atlas_changes`, `atlas_trace`; fixed descriptions and server instructions total `2,982/3,000` characters | Same four-tool surface; no parallel replacement API |
| Evidence opening | Enclosing code declaration, prose section, PDF page, DOCX paragraph group, or XLSX row block; exact-interval `focus_window()` with explicit completeness and whole-scope withheld checks; `page_nav`, `para_nav`, `sheet_nav`, rendering, and timed media pointers | More languages and declaration forms; region-level opening of images |
| Search results | Independent file ranking, near-duplicate diversification, normalized `view="conflicts"` subjects, and lazy code cues with up to two witnessed one-hop candidate leads | Answer quality and economics on each real workload |
| Relational state | Witnessed tensions, optional NLI candidates, unified persistent text `UnitRef` and media `MediaRef` traces, exact-open credit, immutable origins, canonical deduplication, and change history | Matched two-session persistent-memory economics |
| Compute | Consumer-CPU hash or local ONNX serving, zero PyTorch at serving time, adaptive host-RAM admission, bounded media/NLI subprocesses, cached-only code grammars, and a disposable certified code-byte cache capped at `16 MiB` in RAM | Fresh V3.1 resource receipts across corpora |
| Evaluation | Mechanical and custody tests; `atlas selftest`; scoped blind-graded multi-document and multimodal results in section 10 | Slice A live code economics and Slice C matched two-session economics |

Recognized media text is an untrusted observation, not source text. Video support recognizes text in a bounded spread of keyframes and measures movement, color, cuts and sound second by second, in quiet time and as far as the file can be decoded; what is missing is kept as gaps and lowers `coverage`. A question is ranked against these measurements over windows of 5, 10 and 15 seconds, and a hit names one as `video:t=<start_ms>..<end_ms>`. Such a pointer is valid only while all of it is covered by measurements of exactly these bytes and at least some of it could be seen or heard. The digests of the measurements, and the words transcribed in it, are part of its recorded identity, so a trace on it ends when either changes. With `render=true` a separate process decodes at most 15 seconds of the file it has verified into up to nine labelled frames. Each frame is checked for credentials exactly as it would be served: one secret refuses the whole sheet whatever is allowed, also if it is found just before the answer leaves or could not be written to disk, and text that recognition is unsure of counts too. What it is unsure of is blacked out for good, and the frame is inspected again as it is then, at most twice (`redacted_tiles`); one that is still not read completely needs explicit consent. A keyframe that was read completely when it was indexed can be opened by itself: it is made again, and served only if it is that very picture to the last byte. How much may be decoded for one request is bounded. Beyond that a sheet is refused with `visual_decode_limit`, and a closer look at movement is told as `unavailable`. `atlas_open` returns audio transcripts with `trust_tier="derived_untrusted"` and `transcript_verified=false`, while `atlas_map` carries the enclosing `trust_tier="derived_untrusted"`.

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
| `atlas/extract.py`, `atlas/_xlsx.py` | Bounded PDF/DOCX/XLSX extraction under pinned extractor identities, including stored-value XLSX canonicalization and whole-row blocks |
| `atlas/embed.py` | Hash and local ONNX encoders, the check that keeps their paths on this computer, singleton reuse, CPU thread bounds, and disabled ONNX CPU arena/memory-pattern retention |
| `atlas/ram_guard.py` | Cross-platform admission and memory guards for bounded consumer-CPU work |
| `atlas/_filelock.py` | Small standard-library lock primitive shared by cooperating writers |
| `atlas/tensions.py` | Generation-bound witnessed references, supersessions, document codes with or without a colon, OOXML revisions, Python witnesses, and clearly labeled candidates |
| `atlas/traces.py` | Unified persistent text/media traces, exact-open semantics, immutable origins, canonical deduplication, and locator-aware change history |
| `atlas/worker_sup.py` | One bounded heavy subprocess at a time, with timeouts, cancellation, and process-tree reaping |
| `atlas/nli_worker.py` | Optional local CPU NLI scoring with cached model artifacts and isolated native memory; page numbers and document headers are left out of the comparison |
| `atlas/_scope_open.py` | Bounded enclosing scopes and exact verbatim windows for `atlas_open` |
| `atlas/struct_code.py` | Cache-only Tree-sitter scopes, exact-interval focus windows, certified RAM-only code bytes, and bounded structural candidate leads |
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

Searches the active generation or returns an overview, notes, and conflict leads. Results contain pointers and short previews, not a claim that the ranking is complete. Files are ranked independently: a PDF and a text file of the same name are separate results, since equal names do not mean equal content. Only passages with exactly the same content are merged. Among near-duplicates, some make way for files that say something else (section 6). `view="conflicts"` keeps witnessed relationships separate from unverified candidates and normalizes natural conflict requests: `find contradictions` becomes unfiltered, `contradictions in liability cap` retains its subject, while quoted terms, lone conflict nouns, and names such as `conflicts.py` remain literal.

Where a note loses pointers because a reply is too long, `pointers_omitted` counts them. `modality="config"` covers YAML, JSON, JSONC, TOML, INI, CFG, and XML. `modality="code"` prefers results from different folders. `view="notes"` with a query recalls notes through matching text sources and stored media observations. For supported code, lazy per-request enrichment adds scope line cues and at most two candidate caller/definition leads with exact witness ranges; the leads are not confirmed call-graph edges. The fixed texts of all four tools and the server instructions total `2,982` characters within their `3,000`-character budget. The built-in `2,982`-character MCP declarations self-calibrate uncertainty-triggered adoption without external prompt instructions: they do not urge an Atlas call when an exact code term already supports direct search.

### `atlas_open`

Accepts a pointer issued for the current generation, not an arbitrary path or byte range. Before releasing text it checks source admission, generation identity, whole-file SHA-256, and exact span identity. Derived PDF/DOCX/XLSX text is re-derived under the pinned extractor contract.

By default (`scope="auto"`) it returns the enclosing scope, and `scope.complete` and `continuation` say what is missing; `scope="unit"` returns only the indexed passage. Python declarations have built-in support. With the `[code]` extra and compatible grammars already in the local cache, Tree-sitter adds scopes for `.py`, `.js`, `.jsx`, `.mjs`, `.cjs`, `.ts`, `.tsx`, `.rs`, `.kt`, and `.kts`; serving never downloads a grammar. `focus_window()` uses exact intervals: the primary body remains contiguous around the indexed passage, while up to three disjoint declaration-header lines can be returned separately as `scope.header` with their own range and digest. Credential checks cover the whole selected scope, including omitted gaps, and withheld bytes make the scope incomplete. Where no whole scope is known, `scope.kind` is `context`: the text around the passage up to `max_chars`, marked as incomplete, or the passage alone if something nearby is withheld.

DOCX opening packs up to 12 verified paragraphs within the `65,536`-byte reply budget and stops at the first blank, protected, unverifiable, or non-fitting paragraph. `para_nav` names neighboring paragraph pointers, but only delivered paragraphs receive exact-open credit. XLSX extraction (`xlsx_xml_v1`) reads stored values only: numbers keep exact digits, date serials stay numeric, cached formula results are labeled `cached:`, formulas are neither evaluated nor exposed, and missing cached results are `uncalculated`. Up to 50 whole rows or `3,840` bytes form a block, except that one oversized row remains whole in its own block. `sheet_nav` names neighboring row blocks with `xlsx:sheet=S;rows=A-B` locators.

PDF pages add `page_nav`. Opened by a text pointer, a page names a neighbour with text by its first passage. One without text is named by a media pointer, but only if the list of media files belongs to the same generation, names exactly the indexed bytes, and no credential is known on that page; this is checked before the open is recorded as use and again just before the reply is released. A page rendered from a media pointer (`mptr:`) names its neighbours by their media pointers without that credential check. Instead, its reply is refused if the list of media files changed at all meanwhile, and a neighbour on which a credential was found is refused when it is opened. `max_pages` adds the following pages that fit whole and stops at the first gap, so that no page is skipped silently. `render=true` returns a picture of a page or image. For a recording it returns the transcript windows with their times, and `transcription` says how much was read and lists the `gaps`. Windows that did not pass the acoustic gate were not transcribed and are not proof of silence. A successful call proves the returned bytes, not that they are all the context an answer needs.

### `atlas_changes`

With a `gen_cursor` it first asks the writer thread to check the folder and waits for the published result, for at most two seconds; callers that wait together share one check. If the check is not finished, or not complete because a file could not be read, the reply is the error `refresh_incomplete` with a reason, and the cursor does not move: an empty list always means that a completed check found no change. The check compares size and time of change; an edit that alters neither is left to the periodic rehash (section 7). A waiting caller puts that rehash off for at most two checks; whoever then waits for it longer than two seconds is told `refresh_incomplete`, and the rehash goes on.

Returns source additions, modifications, removals, and available locator transitions after a supplied `gen_cursor`. Missing history or uncertain locators are reported explicitly instead of reconstructed by guesswork. A history can span several publications, so entries whose pointers belong to the current generation are marked `current=true`; the pointers of the others may be retired. The mark does not promise that they open: `atlas_open` still checks the file, credentials, and UTF-8 at that time.

### `atlas_trace`

Optional, like `atlas_changes`. Records `confirmed`, `dead_end`, `note`, or `conflict` findings against exact text `UnitRef` and media `MediaRef` pointers. The serialized exact-open ledger gives `confirmed` text credit only for non-render opens of every cited text pointer in the same session and generation; media uses its verified observation path. Live-record canonical deduplication survives unrelated generations and evictions. Each record keeps an immutable `origin_gen_cursor`, but `atlas_changes` measures the text-generation delta: media-only additions do not advance it and require a fresh media search. Conflict traces are candidates. Notes are agent-authored context, not source evidence, and later readers must open their supporting pointers. Recovery errors say whether to refresh a pointer, open missing evidence, or retry after media verification.

## 6. Near-duplicates in a search

A folder with dozens of near-copies of one notice used to fill an answer with them. `atlas_map` now compares up to 128 candidates and chooses `2k` passages, from which the `k` files are formed as before.

- **Alike.** Two passages are near-duplicates if the cosine of their stored vectors is at least `0.95`, or if they share at least `0.75` of their distinct words (Jaccard). Without vectors, words alone decide. Nothing is encoded or read from disk, and there are no word lists or name patterns.
- **What makes way.** A passage makes way for a higher-ranked one like it if both are of the same file, or if at least one of the two is alike with three or more files, itself included. Two files that are alike only to each other therefore both stay, however many passages say it: "permitted" and "prohibited" can differ in one word.
- **Where that ends.** This holds for two files, not for any number. Once three or more are near-identical, for example two agreeing copies and an amendment that differs in one word, the third can make way and is only counted in `similar_omitted`, also if it is the one that contradicts. A rare identifier in it that the query names keeps it as far as there are places, as said next.
- **What stays.** The first two files, and files with an identifier of the query in their text or path if only a few candidates have it. At most four such files are looked out for, and at most the last two places are held for those not shown yet, so not all four are sure of one. Such an identifier moves ahead of nobody. An identifier that a whole series shares protects nothing.
- **Filling up.** What made way fills the places left over, in rank order.
- **Old order.** Nothing makes way for `k` up to 2, with `include_bridges`, when a search has no more than `k` certified candidates, or when an unfiltered search has no more than `2k` of them or of certified passages in all: there, files that match would only make way for files that hardly do.

`similar_omitted` on a result counts the files that made way for one of its passages and are not in the answer. Each file is counted once, and only among the 128 compared, so the count can be too low but not too high. A workbook's `sheets` outline is shed before these counts when a reply is too long; the counts are otherwise early shedding candidates.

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

V3.0 makes startup and maintenance recover from NUL-damaged `.gitignore` input without relaxing source custody or permitting a second writer, and demotes package lockfiles (`*.lock`, `package-lock.json`, `pnpm-lock.yaml`, `gradle.lockfile`) in search ranking unless the query asks for one.

Optional enrichment runs outside the writer fence. Before a worker result is merged, the writer rechecks the generation, policy/model identity, and endpoint hashes against the latest bundle. Failed, timed-out, or stale enrichment is discarded and never holds back a valid source edit.

Conflict scoring by the NLI model is off unless the daemon is started with `--nli` or `ATLAS_ENABLE_NLI=1`. While it is off, no model is looked for, no pair is formed, and no worker starts; saved NLI leads are kept but not shown. When on, it is bounded for each generation: at most 256 passages are compared, 64 pairs queued, and 16 pairs sent to one worker. Passages of the latest publication go first. A share of the comparisons and the second place in the queue belong to older passages, which take turns by descending unit id and start again from the top. New passages therefore do not go ahead of older ones already waiting, and once a worker has been asked to score a pair, its turn ends only when the scores are accepted: not when the worker is busy, fails, or is given up, nor when its result is rejected or overtaken by an edit. A pair whose passages cannot be read is passed over. This order is kept in memory only and starts afresh with a new index history.

An operating-system lock permits one daemon per index path. `atlas connect` uses a separate per-target lock to serialize cooperating Atlas configuration writers while preserving existing settings. This lock is not a guarantee against arbitrary editors that do not cooperate with it.

### Per-attempt generation pinning

Each legacy engine routing attempt resolves one immutable `_EnginePinState`: the manifest generation, its column set, and derived indexes. All scoring in that attempt uses the same pin, so concurrent maintenance cannot make an accepted response mix generations. The engine and disk-backed MCP wrapper can reject a changed generation and retry. Routing avoids the snapshot writer lock, although lazy-index construction and MCP request handling take locks. Warm daemons compare the on-disk generation on each query and refresh after maintenance publishes a new one, so refreshed serving stops returning withdrawn pointers without a restart; logical withdrawal removes pointers from active serving and is distinct from physical erasure of retained snapshot artifacts.

### Verified impact orientation

The compatibility MCP and CLI accept `opened` and `follow_id` (`atlas.cli orient --opened-json` and `--follow-id`). Every receipt binds its content identity to `(epoch_id, data_version)`. Raw receipts bind `(source_id, byte_start, byte_end, sha256)`. Derived receipts bind their page, paragraph, or XLSX sheet/row-block (`xlsx:sheet=S;rows=A-B`) locator, derived UTF-8 offsets, file digest, derived span digest, and pinned extractor digest. Receipts emitted by `CoreReadSession` also bind snapshot `lineage_id` and loaded-manifest SHA-256, preventing reuse across lineages even when epoch and data version match. Legacy or manually supplied receipts without that optional pair remain accepted but lack cross-lineage protection. Repeated digests reject ambiguous string selectors fail-closed; exact identities and receipt indexes remain usable. Only the host can attest that it read those bytes.

Matching one indexed chunk or a complete source checks it against the census digest. Supplying `chunk_sha256s` selects manifest verification only: ordered chunks must exactly tile the span at one version, and for multiple chunks `sha256` hashes their NUL-separated ASCII hex digests. A mismatch fails without fallback. A verified `follow_id` lead ranks its seeds against the query before suppressing opened spans; witness checks are memoized, follow contributions are restricted to other files after SHA grouping, and the result is refilled.

### Synchronized maintenance and final CAS

`maintain --sync` reads the published manifest SHA-256 as a generation token. Its three attempts cover scan/load generation pinning and the no-op recheck. A conflict found by those checks can trigger a fresh attempt. A conflict at the final save compare-and-swap instead fails that publish and requires a fresh invocation; the command never overwrites a generation it did not see.

On the eligible sync path, a file whose census digest is known is streamed through SHA-256 in 64 KiB chunks without a resident copy. An unchanged file is skipped as `scan.unchanged`. When content changed, the same verified handle is rewound and reread for chunking, then reverified, so a path swap between hashing and reading cannot substitute another file. Changed files are rechunked, with stored vectors reused by content address for unchanged units on eligible CPU recipes. A transient scan error shields regular sources at or under the error path from inferred withdrawal; previously indexed Atlas artifacts in protected paths remain eligible for retirement.

### Bounded line-diff provenance

For a changed source, a bounded Myers diff over stored active line hashes and the new content's line hashes can return `unknown`. When exact, `changed_line_intervals` covers changed lines in the new version, and pure deletions can therefore produce an empty interval set. Engine results conditionally expose `pointer_obs=(first_observed_v, last_content_change_v)`, `pointer_edited_lines=(span ∪ hot bands) ∩ exact changed lines`, and `pointer_delta_status ∈ {initial, exact, unknown}`. Compact compatibility output emits `obs` for changed sources, nonempty `edited_lines`, `delta_status` when unknown, and the observed source count when it differs from the indexed count.

Exact provenance can therefore answer “what changed in X” with edited line ranges inside relevant regions rather than only a file-level modified flag. Empty files are first-class census members (`byte_len == 0`), so observed and indexed counts can differ.
## 8. Consumer-CPU resource design

- **No PyTorch requirement.** The default install uses NumPy, SciPy, ONNX Runtime, tokenizers, PyMuPDF, and Pillow.
- **Offline encoder choice.** Explicit options win. Existing manifests keep their encoder identity. Fresh indexes use a valid local `bge_small_int8` model when present and deterministic hashing otherwise. Missing models do not cause a silent download or dimension change.
- **Offline speech model.** The speech model is used only if it is already on the computer and its bytes match the pinned digests. Without it, Atlas reports only where there is sound. `ATLAS_STT=off` switches transcription off.
- **Models from this computer only.** Paths of search, speech, and NLI models are checked part by part before they are opened. UNC paths, mapped remote drives, and links or junctions that lead to one are refused.
- **Model loading ahead of use.** When an existing ONNX index is opened again, its model is loaded in the background if enough memory is free, and otherwise with the first question that needs it.
- **Adaptive RAM admission.** Each heavy allocation is checked against current host availability, a reserve, and any configured host ceiling. Refused work backs off without displacing the last valid generation; lexical serving can continue. Admission cannot prevent unrelated processes from consuming memory.
- **Bounded ONNX retention.** `enable_cpu_mem_arena=False` and `enable_mem_pattern=False` avoid retaining the largest batch arena. The isolated comparison measured about `85%` lower RSS with byte-identical embeddings.
- **Disposable code bytes.** Slice A keeps at most `16 MiB` of certified code bytes in RAM, with zero SQLite and zero disk sidecars. A restart can therefore have fewer structural leads until bounded quiet-time refill; it never gains a new persistent raw-code store.
- **Scoped code-structure timing.** Warm neighbor resolution measured `0.66 ms` p95 on one 13 KiB JavaScript input. This is not an end-to-end search or cold-start latency claim.
- **Fresh-process receipts.** Serving `httpx` measured `48 MiB` RSS with hashing and `173 MiB` with `bge_small_int8`.
- **Subprocess isolation.** Four cached DeBERTa INT8 NLI cycles left `0.0234 MiB` residual RSS growth in the daemon parent.
- **Verified V2a baseline (`40c68cbb`).** The pinned verification run passed `469/469` CPU tests, with `20/20` ONNX and `20/20` hash behavioral parity checks.

These figures are scoped receipts, not universal RAM or latency guarantees. Cold builds, large containers, and different models require their own measurements.

## 9. Witnesses, candidates, and traces

**Verified tension channels** require direct evidence: unambiguous references or supersessions with witnesses, native OOXML Track Changes, or exact Python deprecation/call relationships. **Candidate channels** include ambiguous structural leads and NLI scores, which are off by default. Candidates remain labeled and require `atlas_open` verification.

Trace reinforcement is tied to verified opens rather than map impressions. Text confirmation requires exact non-render opens; stored media observations remain derived and subject to their own custody checks. Canonical live-record deduplication does not turn a repeated note into independent evidence. Bounds prevent unlimited storage, and experimental trace reranking is not enabled by default.

This separation addresses two failure modes: treating similarity as contradiction, and allowing an inferred conflict to outrank an exact supersession or redline.

## 10. Empirical boundaries and current evidence

**Current paired evaluations.** Each compares the same agent with and without Atlas on identical bare prompts, without any instruction to use Atlas, and with independent arm-blind grading. [README.md](README.md#measured-results) summarizes the same results.

At commit `537c341d`:

- **Enron and multi-format suite** (`50` real tasks, Claude Opus): accuracy `43/50 (86%) -> 49/50 (98%)` (`+12 pp`), median cost `-16%`, cold-start spend `-32%` (over `42` of the `50` tasks), Grep/Glob calls `-60%`.
- **Regulatory archive** (`745` RBI PDFs, `439 MiB`): Claude Sonnet's grounded rate rose `0% -> 66.7%` with `-30.4%` tokens and `-14.2%` cost. Claude Opus had `100%` accuracy with `-18.5%` tokens and `-14.8%` cost. Serving used `0.71 GiB` RAM.
- **SEC and corporate filings** (`5,314` files, `562 MiB`: ServiceNow `2,726`, Datadog `1,843`, RBI `745`; five models): grounded answers `21.3% -> 28.0%` (`+6.7 pp`; Claude `+10.0 pp`). One CPU core indexed the corpora in `3.4–7.7 min`, and serving used `0.58–0.79 GiB` RAM with `0` crashes or leaks. Most answers were still not grounded in either arm.
- **Open-weight models and diverse harnesses** (`21` model cells, multimodal and changing-corpus suite): frontier models' grounded rate rose `+27.1 pp` (`8/8` cells won), with PDFs `+50 pp` and DOCX `+35 pp`. Kimi K3.1 Pro gained `+16.7 pp` accuracy with `-61.4%` tokens and ran `44.8%` faster.

At commit `17da105f`:

- **Real-video temporal evaluation** (`7` videos, `6` temporal tasks): both arms passed `100%`, with `0` Atlas errors. Claude's cost fell `18.1%` and wall time `13.1%`; the worker added less than `200 MiB` RSS. Both arms were at the ceiling, so this shows lower cost, not better answers.
- **Two-session changing-corpus evaluation** (a first session, then edits, a deletion, and a replacement, then a returning session; multi-sheet `.xlsx`, redlined `.docx`, a deleted notice, a replaced `.mp4`, and audio; Claude, two repetitions, dual blind grading): `16/16` runs were valid, `14` live agent invocations and `2` offline diagnostics; `8` of the live ones used Atlas. There were `0` stale claims in every graded arm, and agents called `atlas_changes` unprompted in all `6` second sessions with Atlas. Both sessions together took `13.2%` less wall time and cost `7.9%` less. The warm returning daemon used `~76 MB` (`~72–73 MiB`) RSS, `78.5%` below the `335–367 MB` (`319–349 MiB`) of a cold fresh one. Since the arms without Atlas made no stale claims either, this shows efficiency and adoption, not fewer stale answers.

**Boundaries.** The gains are not tied to one model. They are largest on document-heavy, multimodal, and changing corpora; in small plain-text folders where a model ignores the map, cost can be neutral or higher. In the `8` Atlas invocations of the two-session panel, agents made unprompted `atlas_trace` deposits in `0/8`, `view="notes"` queries in `0/8`, and XLSX `atlas_open` calls in `0/8`. Its result therefore says nothing about manually recorded traces or the opening of adjacent XLSX blocks, and both remain unpromoted.

**Earlier scoped results.**

- On `13` blind-graded multi-document read-only triplets, the shipped compact default reduced modeled inference cost by `15.7%` (95% clustered CI `[-$0.117, -$0.018]`), with blind quality `99.4` versus `99.5`. Agent wall time fell `15.1%`, while combined startup and refresh added `3.3 s`. This is a scoped modeled-cost result, not a universal lifecycle win.
- On `13` blind-graded multimodal lifecycle triplets, quality rose `68.75 -> 100.0`, modeled cost fell `5.6%`, and agent wall time fell `31.1%`; one contaminated Native triplet was excluded from the reported quality comparison. The margin belongs to this workload.
- Earlier `89e4e75` code rounds produced individual plain-wording savings around `22%–40%` on large repositories alongside `+8.8%` median token overhead. On ★-hit tasks, agents made `0/9` verified opens because they used native `Read` on narrow lexical chunks. V3.0 stopped unnecessary exact-code-term calls; Slice A live code economics remain open.
- Static pointer-only and compact four-pointer orientation failed to prove a general economic advantage on searchable text and code. Persistent dense graph storage lost to exact lazy reconstruction, and automatic symbolic working-state invalidation lost to plain rolling citations plus file diff in their matched comparisons.
- The December 22–23 live evaluation reported `67%` lower token use on deep-digging tasks, but answer quality was flat or worse. Token savings alone are not a product win.
- Single-unit opening can omit control flow and downstream carve-outs. Scope-coherent opening is a correctness requirement; Slice A widens language coverage without relaxing that requirement.

The detailed decisions and controls are retained in [LESSONS.md](LESSONS.md), with the current results summarized in [README.md](README.md#measured-results).

## 11. Promotion gates

V2b through V2f established media observations, scope-coherent opening, local speech, independent ranking, near-duplicate diversification, compact tool texts, and fresh change lists. V3.0 added resilient recovery and calibrated optional guidance; V3.1 Slice C added unified persistent memory, and Slice A added cached multi-language code structure. The paired evaluations of section 10 support document-heavy, multimodal, and changing-corpus use. Every panel supports only its stated scope. Three promotion questions stay open: Slice A live code economics; whether agents record and reuse `atlas_trace` memory unprompted, and whether it then helps; and whether opening adjacent XLSX blocks improves answers. Every new claim must match instructions, models, task order, and budgets, and record grounded quality, modeled and actual cost, agent and lifecycle wall time, maintenance, adoption, and failures.

A candidate is promoted only when it preserves custody and unrelated answers, handles edits and withdrawals causally, improves grounded completion or cost against ordinary search under matched conditions, and stays within its measured consumer-CPU budget. A mechanism that fails its control is retired rather than retained as another production path.
