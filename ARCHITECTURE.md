# Latent Atlas — Architecture

> **Authority:** [`GOAL.md`](GOAL.md) defines the mission. This file is the normative shipped-system and custody contract at `9a430ec9`. [`DESIGN.md`](DESIGN.md) explains active design rationale and the roadmap; [`LESSONS.md`](LESSONS.md) records empirical decisions; [`RESULTS.md`](atlas/benchmarks/RESULTS.md) preserves receipts and current evaluation status. No circular precedence applies.

## Current Living Atlas contract (`9a430ec9`)

Latent Atlas is a consumer-CPU, self-maintaining MCP server for a changing local corpus. The active server is `atlas/mcp_living.py`, backed by one daemon writer authority per folder. It exposes exactly four tools: `atlas_map`, `atlas_open`, `atlas_changes`, and `atlas_trace`. Their fixed descriptions plus the server instructions use `2,982` of the `3,000`-character wire budget. Serving requires no PyTorch.

### V3.0 resilience and adoption (`fa31b567`)

- NUL-damaged `.gitignore` input is recoverable rather than a daemon-fatal parse failure.
- Package lockfiles (`*.lock`, `package-lock.json`, `pnpm-lock.yaml`, `gradle.lockfile`) are demoted in search ranking unless the query explicitly asks for a lockfile.
- Optional project guidance is uncertainty-triggered. It recommends Atlas for unfamiliar or changing evidence, not unnecessary calls when an exact code term already supports direct search.
- `atlas_trace` failures provide actionable recovery hints for stale pointers, missing exact opens, and media verification.

### V3.1 Slice C persistent memory (`95625ecb`)

- Text findings use persistent `UnitRef` identities and media findings use `MediaRef`; one record can cite both.
- A serialized exact-open ledger controls confirmation credit. Text `confirmed` records require non-render exact opens of every cited pointer in the same session and generation. Media credit follows the verified observation path.
- Live-record canonical deduplication survives unrelated generations and evictions. A duplicate returns the retained record identity rather than creating another finding.
- Every note and recorded conflict has an immutable `origin_gen_cursor`. `atlas_changes` measures a text-generation delta: media-only additions do not advance that cursor, so a fresh media search is required to detect new media overrides.
- `atlas_map(view="notes", query=...)` conditions recall on matching sources across text and stored media observations. Notes remain agent-authored claims, not source evidence.

### V3.1 Slice A code structure (`9a430ec9`)

- The optional `[code]` extra supports `.py`, `.js`, `.jsx`, `.mjs`, `.cjs`, `.ts`, `.tsx`, `.rs`, `.kt`, and `.kts` through compatible Tree-sitter grammars already in the local cache. Serving never downloads a grammar; unsupported code retains safe context opening.
- `focus_window()` returns exact verified intervals. Its primary body is contiguous around the indexed passage; an oversized declaration may also return up to three disjoint header lines as `scope.header`, with a separate range and SHA-256. Omitted bytes make `scope.complete` false, and credential checks cover the whole selected scope including withheld gaps.
- Certified code bytes occupy a disposable RAM-only cache capped at `16 MiB`. Slice A adds zero SQLite tables and zero disk sidecars.
- Lazy per-request `atlas_map` enrichment adds `scope: Lx-Ly` cues and at most two candidate caller/definition leads with exact witness ranges. These are witnessed candidates, not confirmed call-graph edges. Warm neighbor resolution measured `0.66 ms` p95 on one 13 KiB JavaScript input, not an end-to-end latency guarantee.

### Current custody invariants

`atlas_open` accepts only a pointer issued for the active generation, never an arbitrary path or byte range. It rechecks source admission, whole-file SHA-256, exact span identity, and the pinned extractor contract for derived PDF/DOCX text before releasing bytes. Changed sources and stale generations are refused rather than silently rebound. Text and media traces retain different verification paths, and neither candidate relations nor agent notes become verified evidence without the required opens.

The daemon alone publishes frozen bundles containing the snapshot and sidecars. Source edits invalidate affected relations; failed or stale enrichment cannot displace a valid source generation. Logical withdrawal still does not promise immediate physical erasure from retained artifacts.

The numbered sections below are a legacy pointer-server and subsystem reference. Their **[Shipped]** tags describe the historical checkpoints named there, not a competing current MCP surface. Current Living Atlas behavior above governs where they differ. Historical measurements retain their original scope; current evaluation status is maintained in [`RESULTS.md`](atlas/benchmarks/RESULTS.md).

## 1. Executive Overview (legacy and subsystem reference)

### 1.1 Measured costs and savings

Earlier small live panels measured downstream token use, native-search activity, wall time and blind answer quality across
three harnesses. They recorded lower token use on several panels, but answer quality was mixed or worse and the samples were
small. Named-client accounting figures are historical and are not reproduced here; the consolidated observations and receipt
pointers are in [`atlas/benchmarks/RESULTS.md`](atlas/benchmarks/RESULTS.md).

Latent Atlas moves corpus orientation onto local hardware:

- **[Shipped] Local indexing and serving.** The CLI (`python -m atlas build/maintain/orient`) and built-in MCP server pin
  the local encoder to CPU. Direct Python `LocalTransformerEncoder(..., device=None)` callers can still select CUDA. The
  index makes no remote model calls at build time or serve time.
- **[Shipped] Explicit encoder defaults.** `python -m atlas build` defaults to `--encoder hash`.
  A fresh `--encoder auto` build selects a cached semantic encoder when available and otherwise falls back to lexical hashing.
  Historical warm `orient()` receipts measured `358.4 ms` p50 and `377.1 ms` p95 over `108,210` spans for one unsplit-query
  FP32 path. Other storage modes require their own end-to-end receipts.
- **[Measured historical builds] Lower downstream consumption.** Historical panels reported token-use reductions from
  `14.0%` to `53.5%` and native-search reductions from `41%` to `88%`. These figures coexist with mixed or worse blind answer
  scores and do not establish a reliable grounded-answer improvement.

The current scripted comparison uses blind lexical and iterative hybrid controls. G4 ruled out its targeted zero-overlap margin
over hybrid on one prose panel. See [`experiments/EXPERIMENTS.md`](experiments/EXPERIMENTS.md) for the current evidence.

### 1.2 Core thesis

> Perception of a large, changing corpus should be persistent, local, and cheap. Decisions about what to read should
> stay with the frontier model, using its own native tools.

The engine and its `atlas/mcp_orient.py` server therefore expose exactly **two primitives** (Section 2.2 describes the
living server, which adds a verified read, change history and traces):

1. **`orient(question)`** reads only the pinned local snapshot: zero raw file reads and zero cloud calls. It returns
   ranked **dumb verified pointers** — tagged either as raw byte-range pointers `(source_id, byte_start, byte_end, sha256, epoch_id, data_version)`
   or derived container pointers (which carry extracted locators + file/extractor/derived digests and explicitly reject raw `.sha256`/`.byte_start`/`.byte_end` access) —
   plus optional index facts, multi-section `hot_bands`, and coverage diagnostics when permitted by the output style.
   The recommended MCP output style is `compact_facts`; `free_form` adds a brief templated summary.
2. **`maintain()`** grows, updates, enriches, and prunes the snapshot as the corpus changes, including withdrawal
   from accepted live serving and exact subtraction from live statistics.

This division is deliberate: Atlas approximates corpus structure; the agent decides what to inspect; raw sources verify
exact claims.

### 1.3 Why this is not chunk-based RAG

```mermaid
flowchart TD
    subgraph RAG["Standard chunk-stuffing RAG"]
        R1["Raw text chunks in a vector store"] --> R2["Top-k chunks retrieved"]
        R2 --> R3["Raw chunk text pasted into the prompt"]
        R3 --> R4["LLM answers from whatever was pasted"]
    end
    subgraph BLIND["Vanilla blind agent search"]
        B1["Agent guesses keywords"] --> B2["Glob / Grep / shell loops"]
        B2 --> B3["Reads many files, mostly irrelevant"]
        B3 --> B1
    end
    subgraph ATLAS["Latent Atlas"]
        A1["Persistent local latent snapshot (no raw spans stored)"] --> A2["orient: local geometry over the whole corpus"]
        A2 --> A3["Verified pointers: source_id, span, sha256, epoch, version"]
        A3 --> A4["Agent opens exact line ranges with native Read / Grep"]
    end
```

| Property | Standard chunk-stuffing RAG | Vanilla blind agent search | Latent Atlas |
|---|---|---|---|
| What is stored | Raw text chunks plus vectors | Nothing; the agent re-searches each time | Centered vectors, token-id postings, rare-term signatures, line hashes, cleartext vocabulary, and relative source/version metadata. No raw text spans. |
| What is returned | Raw chunk text pasted into the prompt | Whatever the shell prints | Pointers plus optional index facts, `hot_bands`, and diagnostics. Zero raw chunks. |
| Who decides what to read | The retriever | The agent, blind | The agent, oriented |
| Token profile | Inflated by chunk text and boilerplate | Inflated by thrashing | Bounded, variable-size wire payload; the agent reads only what it chooses |
| Stale or deleted data | Often survives in the store | Reads files as encountered, subject to concurrent changes | Hash-pinned; accepted serving on a refreshed generation excludes withdrawn sources (Section 5) |
| Failure mode | Tunnel vision on top-k text; dead end at chunk granularity | Misses evidence that shares no words with the query | Can mis-orient; the agent still verifies against source |
| Cloud calls inside retrieval | Often, through embedding APIs or rerankers | None | None |

Three distinctions matter most.

**Atlas never pastes source text into the model.** Chunk-stuffing couples retrieval quality to context cost: every
retrieved chunk is billed, boilerplate accumulates, and stale records can enter the prompt. Atlas returns addresses;
the frontier model reads only the exact line ranges it judges relevant.

**The pointer is the contract.** Each raw pointer carries a span `sha256` and the `epoch_id`/`data_version` under which it was
minted (derived PDF/DOCX pointers carry their extracted locator, derived UTF-8 offsets, file digest, and pinned extractor digest,
rejecting raw `.sha256`/`.byte_start`/`.byte_end` attributes in `atlas/snapshot.py`). When the caller hashes the opened span, the
digest verifies that indexed observation; epoch and version do not guarantee that the live file still exists or is unchanged.

**The representation is whole-corpus and persistent.** It is maintained incrementally rather than rebuilt for each
query. That persistent substrate, not any single ranking heuristic, is the foothold for the long-term research goal in
Section 7.4.

## 2. System Architecture and the Two-Primitive Contract

### 2.1 End-to-end dataflow **[Shipped]**

```mermaid
flowchart TD
    C["Changing corpus: code, docs, filings, notes"] -->|"build"| CH["Content-defined chunking (atlas/chunk.py)"]
    CH --> EN["Local encoder: lexical hash default / cached semantic encoder"]
    EN --> SN["Columnar snapshot latent-atlas-v2/v3/v4 (arrays_dir + atomically published JSON manifest)"]
    C -->|"maintain --sync"| SY["Streaming SHA-256 scan; rechunk changed files, reuse unchanged unit vectors by content address; bounded Myers diff"]
    SY -->|"live-statistic update + tombstones"| SN
    SN -->|"generation pin; warm-daemon mmap"| EG["Engine (atlas/engine.py)"]
    EG --> ST["stdio MCP server (atlas/mcp_orient.py; --lean-mcp configured here)"]
    EG --> WD["Warm TCP loopback daemon (--serve-tcp; --lean-mcp configured here)"]
    WD --- PX["Stdlib-only script-path proxy (--connect-tcp; relays daemon MCP format)"]
    ST -->|"selected style as content[0].text JSON (--lean-mcp)"| H["Generic agent harness"]
    PX -->|"relayed daemon MCP format"| H
    H -->|"native Read / Grep on exact spans"| C
```

The serving paths share the same snapshot and custody model:

- **`python -m atlas build <corpus> --out <atlas_dir>`** indexes eligible files, records verified empty files, encodes
  units, and writes a columnar snapshot. The standard CLI defaults to `--encoder hash` (fusion modes `rrf` and `tail_lift`,
  maximum 4 subspans per unit), whereas `python -m atlas.cli` defaults to `--encoder auto`
  (with `--encoder hashing` as the explicit lexical option, `--bounded-rrf`, and a fresh-index default of 1 subspan; existing indexes inherit persisted manifest settings). `--encoder auto` selects a cached semantic backend when
  available and otherwise uses lexical hashing. Keep output outside the corpus; the scanner prunes protected Atlas subtrees
  and rejects a corpus rooted inside one.
- **`python -m atlas maintain <atlas_dir> --sync <corpus>`** reconciles the snapshot with the corpus incrementally
  (Section 5). `--withdraw <path>` removes a source explicitly.
- **`python -m atlas.mcp_orient`** serves `atlas_orient` over MCP stdio. Each launch loads the snapshot and initializes
  the encoder lazily (pinned to CPU for the built-in MCP encoder); `--bm25-only` uses no encoder.
- **Warm daemon.** `--serve-tcp 127.0.0.1:<port>` prewarms the encoder (unless `--bm25-only`), memory-maps sufficiently
  large snapshot columns, and serves per-connection MCP sessions on loopback, authenticated by `ATLAS_MCP_TOKEN`.
  Clients use the script-path invocation `python atlas/mcp_orient.py --connect-tcp 127.0.0.1:<port>` for the
  stdio-to-TCP proxy, which imports only the Python standard library, not `atlas`, `numpy`, or `torch`, and relays the
  daemon's selected MCP format. A sub-`10 ms` handshake is a reported warm-daemon measurement, not a universal startup
  guarantee.
- **Configured run receipts.** When receipt logging is configured, the server keeps an append-only JSONL receipt log
  under a file lock. Replay on restart reads committed lines only, bounded at `_MAX_RECEIPT_LINE_BYTES = 1_048_576`
  per row. It truncates a newline-free tail and rejects malformed committed rows rather than trusting or repairing them.

### 2.2 Two serving modes and their custody boundaries

**Pointer-only mode (`atlas/mcp_orient.py`) [Shipped].** This mode deliberately has no call that opens sources on the
agent's behalf.

- **Perception stays separate from decision.** Atlas provides a cheap, approximate, whole-corpus view. The frontier
  model decides what is worth reading and verifies it. Wrapping file access in Atlas would make Atlas a gatekeeper of
  evidence, recreating the RAG failure mode the interface is designed to avoid.
- **The harness remains neutral.** Every serious harness already has mature, permissioned, audited `Read`/`Grep` tools.
  Reimplementing them per harness adds attack surface and behavioral drift without adding capability.
- **Custody stays bounded.** This mode never returns source bytes. Its obligation is to exclude withdrawn sources from
  accepted serving on a refreshed generation and to pin every pointer to a hash; it does not enforce read permissions
  on bytes it never serves.

**Living mode (`atlas/mcp_living.py`, `atlas/daemon.py`) [Shipped].** The living server adds `atlas_open`, which
returns a verbatim passage. Native `Read` cannot tell an agent that a file changed after it was indexed, and it cannot
open the extracted text behind a PDF or DOCX pointer. Because this mode serves bytes, it takes on obligations that the
pointer-only mode does not have. The boundary is:

- **Pointers only, from the active generation.** `atlas_open` accepts a pointer ID issued by `atlas_map` for the current
  `(snapshot_lineage_id, epoch_id, data_version, manifest)`. It accepts no paths or line ranges. An ID from an older
  generation returns `stale_generation` and is never rebound to newer bytes.
- **Admitted evidence only.** The source must be active in the snapshot and pass the same root-containment, exclusion,
  `.gitignore`, link and secret checks as the scanner, on the open file handle.
- **Verified before release.** The whole-file SHA-256 and the exact span must both match. For PDF and DOCX, the span is
  re-derived under the pinned extractor spec. If the file on disk differs, the call returns `stale_source` and no text.
- **Secrets are refused.** The document secret policy applies to every tool's output, including notes and change history.

`atlas_open` is optional: agents can keep using their own `Read` and `Grep`, and evidence selection stays with the agent.
`atlas/tests/test_living_daemon_mcp.py` checks these rules through real processes.

**One background process per folder.** `atlas mcp` is a standard-library proxy that finds or starts the folder's daemon.

- **Lifetime.** The daemon holds an operating-system lock on `<index>/daemon.lock` until it exits, so two starts at once
  end with one daemon. The lock file is never deleted. Closing an agent ends only that agent's connection.
- **Identity.** The daemon binds a loopback port, then writes the port, a random token and an instance ID to
  `<index>/daemon.json`, which only the current account can read. If it cannot restrict that file, it does not start. A
  client trusts a daemon that returns the matching instance ID and folder, never a process ID.
- **Publication.** Requests read one frozen bundle: snapshot, traces, history and coverage. The daemon commits a new
  generation and its sidecars before swapping the bundle. Slice C records carry immutable origin cursors and persistent
  text/media identities; current source and observation checks decide whether they remain visible. Missing history is
  reported as `history_unavailable`, not as an empty list. After a start, or after another process saves the index,
  nothing is answered until the index matches the folder. An answer whose generation was replaced while it was being
  written is refused with `stale_generation`.
- **Watching.** It compares file times and sizes every 5 seconds, slowing to every 60 while nothing changes, and
  re-reads every file on each 20th check. A file that changes while it is being read keeps its indexed version until it settles.
- **Older indexes.** An index built with an encoder that is not loaded (for example `hf:`) is served read-only by word
  search, with a notice. It is never re-encoded or converted.

The `atlas` command, `atlas connect` and the proxy import only the standard library at startup, and `import atlas` loads
the engine on first use.

## 3. Building and Storing the Persistent Latent Snapshot (`build`) **[Shipped]**

### 3.1 Parser-free content-defined chunking (`atlas/chunk.py`)

Atlas uses no ASTs, language grammars, filing schemas, or domain templates. `chunk_bytes` splits raw bytes. For each
span, `_find_split_point(data, start, target_end, min_end)` searches backward from a target size and takes the first
boundary that clears a minimum length, using a cascade that checks:

1. LF blank-line separators (`\n\n`) before CRLF blank-line separators (`\r\n\r\n`)
2. LF line boundaries (`\n`)
3. Space or tab whitespace
4. The **last** FNV-1a rolling content-hash anchor in the search window (boundary where `hash mod 256 == 0`), for
   unspaced blobs such as minified code, base64, and long tables
5. Best-effort backup to a UTF-8 boundary (not an absolute guarantee; edge cases near `min_end` can still split a
   multibyte UTF-8 sequence)

The FNV anchor tier makes boundaries **content-defined**, so an edit to a file rechunks that file. On eligible CPU
recipes, `maintain()` reuses stored vectors for unchanged units by content address and re-encodes only
new or modified units (other recipes re-encode changed files in full). Every raw unit carries its span `sha256` (`sha256_bytes(span)`)
and a source version derived from the first 16 hex characters of the file SHA-256 (internal derived staging `RawUnit` records reuse
`.byte_start`/`.byte_end`/`.sha256` during extraction, while public `DerivedPointer` objects store derived UTF-8 offsets, derived
digest, file digest, and extractor digest and explicitly reject `.sha256`/`.byte_start`/`.byte_end`); the full file digest is recorded
in the source census. `subspan_texts` gives the encoder up to four subviews of a long unit.

**Singleton ONNX reuse [Shipped]** (`a707b3c3`, `affdd8db`, `1ff6881d`). Dynamic INT8 scales can depend on batch neighbors.
Alongside fixed CPU FP32 reuse (`c73aaa13`), `singleton_bs1` binds keys to the ONNX artifact and requires a deterministic
batch-one probe. Changing batch settings during maintenance invalidates the transaction. Chunk settings persist across runs.
`python -m atlas.cli maintain` with `--onnx-model` and `--fast-cpu` fixes the maximum at 1024 B, one subspan, FP32 storage
and batch size one. Missing models and incompatible indexes fail before scanning. Omit the preset to preserve
older segmentation or rebuild to adopt it.

**Handle-bound custody.** Files are opened through `_open_handle_bound` (`O_NOFOLLOW`/`O_CLOEXEC`). Windows
reparse-point-aware opening flags are scoped to directory validation. The kernel's final path for the open handle is
resolved and checked with `_verify_scanned_handle`: custody requires an **exact canonical match** to the enumerated
path inside the permitted root, outside every excluded directory, and not a link or junction. Path-string checks alone
are vulnerable to time-of-check/time-of-use swaps. Binding the check to the handle actually read closes that gap. The
handle is checked again during reads because a file can be renamed while open.

### 3.2 Dense latent encoding and additive epoch centering (`atlas/embed.py`, `atlas/snapshot.py`)

Each unit is encoded by a local encoder into an output $a_i \in \mathbb{R}^d$ and normalized **before** centering
into a routing vector $x_i = a_i / \max(\lVert a_i \rVert_2, 10^{-12})$ stored as `raw_x`.

**Live sufficient statistics and frozen serving center.** Over the active unit set $\mathcal{A}$ the snapshot keeps

$$N = |\mathcal{A}|, \qquad S_1 = \sum_{i \in \mathrm{active}} x_i, \qquad
\mu_{\mathrm{live}} = \frac{S_1}{N}\quad (N>0).$$

A build or epoch rotation freezes the serving center $\mu_e$. Defining $r_e(v) = v - \mu_e$, centered unit vectors (`z_epoch`) and the centered query
$q_{\text{cent}}$ both map an input vector $v$ through

$$f_e(v) = \begin{cases} \dfrac{r_e(v)}{\lVert r_e(v) \rVert_2}, & \lVert r_e(v) \rVert_2 \ge 10^{-8}, \\[6pt] v, & \lVert r_e(v) \rVert_2 < 10^{-8}, \end{cases}$$

giving $z_i = f_e(x_i)$ and $q_{\text{cent}} = f_e(q)$. Letting $Z$ denote the matrix of **active** rows $z_i$, dense
scores across all active units are computed as $Z q_{\text{cent}}$ ($d_i = z_i^\top q_{\text{cent}}$).

**Why mean subtraction?** Contextual sentence embeddings are anisotropic: they occupy a narrow cone with a large shared
component, so raw cosine similarities between unrelated texts can be compressed into a narrow band. The
"all-but-the-top" embedding post-processing method motivates mean subtraction, but that method also removes leading
principal directions. Atlas performs **mean subtraction only**, a first-moment correction; it does not claim to
reproduce the full method. Covariance whitening was tested, rejected and removed (Section 7.3); an index built with it
must be rebuilt.

**Incremental live statistics and epoch rotation.** $N$ and $S_1$ are sums, so withdrawing a retired set
$\mathcal{R}$ updates them by subtraction:

$$N' = N - |\mathcal{R}|, \qquad S_1' = S_1 - \sum_{i \in \mathcal{R}} x_i, \qquad
\mu_{\mathrm{live}}' = \frac{S_1'}{N'}\quad (N'>0).$$

Serving `z_epoch` vectors do **not** re-center on
every withdrawal: survivors are re-centered from stored `raw_x` only on epoch rotation, which `maintain --sync` can
trigger. Surviving unchanged documents are not re-encoded during rotation; changed files are rechunked, with unchanged units reused
by content address on eligible CPU recipes and new or modified units encoded. Exact subtraction is scoped to $N$ and $S_1$. It does not imply immediate
re-centering, lexical-lane erasure, or physical erasure of array rows.

### 3.3 On-disk columnar layout (`latent-atlas-v2` / `v3` / `v4`)

The branch supports tokenizer-versioned columnar snapshots (`v2`/`v3`) and optional `FORMAT_V4` (`latent-atlas-v4`)
dual-channel INT8 dense storage (`raw_x_q8`/`z_epoch_q8` plus per-row inverse norms and `live_x_sum.npy`), as well as
optional `reuse_keys.npy` for content-addressed `maintain()` vector reuse. Snapshot format and dense storage depend on the
index lineage; the table below summarizes the core columns. End-to-end retrieval and latency for other storage modes require
their own receipts.

A snapshot is an atomically published JSON `manifest.json` plus one immutable column directory (`arrays_dir`) of
`.npy` arrays. The mmap path maps sufficiently large columns and still materializes derived indexes; it does not keep
the entire snapshot out of the Python heap.

| Column(s) or table | Content |
|---|---|
| `raw_x` | Normalized routing vectors before centering, needed for epoch-rotation re-centering |
| `z_epoch` | Epoch-centered unit vectors $z_i$ |
| `active` | Live/tombstoned mask |
| Pointer columns | `source_id`, line/byte spans, per-unit `sha256`, epoch/version metadata |
| `tok_off`, `tok_tid` | CSR token-id postings per unit for the lexical lane; IDs, not text |
| `sig_off`, `sig_tid`, `sig_w` | CSR rare-term signatures and weights per unit for 2-hop transport |
| `line_hash_off`, `line_hashes` | Active-only redacted line hashes (`_redacted_line_hashes`, `line_hash_version = 2`); withheld secret-path units store no line digests |
| `reuse_keys` (optional) | Content-addressable unit-vector reuse keys for eligible CPU FP32 and singleton ONNX encoders |
| Vocabulary and source/version tables | Cleartext vocabulary and relative source names with source-version metadata |

The manifest records:

- `arrays_dir`. Publication/pruning validation requires this field to be non-empty; the v2 loader directly indexes the
  field. This validation scope is not a claim that every possible v2 manifest is unreadable.
- `source_census`: every observed active source, **including verified empty files**.
- `retired_occurrences`: a **keyless** retirement ledger `[[occurrence_id, retired_at_v], ...]`. The ledger stores only
  occurrence IDs and retirement versions, with zero withdrawn paths or digests. Active-only census and fingerprint views
  likewise have narrow scopes and do not imply whole-snapshot erasure.
- Superseded column directories and their supersession timestamps, used for the reader grace window in Section 5.4.

## 4. Query-Time Latent Geometry and Navigation (`orient`) **[Shipped]**

### 4.1 Per-attempt generation pinning

Each routing attempt resolves one immutable `_EnginePinState` (`atlas/engine.py`): the manifest generation, its column
set, and derived indexes. All scoring in that attempt runs against the same pin, so concurrent `maintain` cannot make
an accepted response mix two generations. The engine and disk-backed MCP wrapper can reject a changed generation and
retry. Routing avoids the snapshot writer lock, but lazy-index construction and MCP request handling do take locks.
Warm daemons compare the on-disk generation on each query and **refresh automatically** after `maintain` publishes a
new one. Accepted serving on the refreshed generation therefore stops returning withdrawn pointers without a restart.

### 4.2 Multi-facet decomposition and the exact FP32 dense cache

- **Facets.** A call may pass explicit `subqueries`. On the evidence-set path without explicit subqueries, guarded
  semicolon/newline structural splitting (`_CLAUSE_SPLIT = [;\n]`, clauses must contain real words) infers facets from
  compound questions. Natural-subquery splitting (`_split_natural_subqueries`) is a fallback on two paths, used only
  when there are no explicit subqueries and the guarded splitter finds no facets: the evidence-set path with
  `tail_lift` (lexical-only runs included), and `fusion_mode="bounded_rrf"`, whose bounded fusion lanes otherwise come
  from the guarded splitter. Facet selection is subject to eligibility and available slots, with requested facets
  considered first; inferred facets are helpers and never displace requested ones.
- **Exact dense cache.** The FP32 GEMV cache is scoped to one evidence-set pin attempt and keyed by centered-vector
  bytes for cached full-active dense scores ($Z q_{\text{cent}}$). Each cached vector is evaluated as its own GEMV
  rather than one batched GEMM, because BLAS GEMM kernels may reorder accumulation and drift by a few ULPs. (The RRF
  path still uses a candidate-only matrix multiply for tie-breaking.) In the reported historical comparison, consumers
  saw **`0.0` ULP** parity against the uncached path, with `-5.4%` p50 / `-12.1%` p95 latency. That FP32 dense-cache
  receipt applies only to its measured path, not every BLAS, device, snapshot format or dense-storage mode.

### 4.3 Hybrid fusion

`rrf` remains the default. The two opt-in evidence-set modes use different signals.

**Bounded reciprocal ranks [Shipped]** (`cec60550`, `833e6a0b`). `bounded_rrf` groups identical SHA-256 spans before
ranking. Dense and positive lexical ranks each vote `4.5/(8+r)` for one-based rank `r`. Body and path use ordinary
RSJ IDF with zero coordination bonus. The original query chooses the dense representative across facets.
Optional folder diversity reserves trailing slots for qualified unseen folders. If `max_per_source` leaves vacancies,
backfill relaxes that cap while retaining SHA uniqueness. Follow votes can change order but cannot establish sufficiency.
A missing best SHA group for a requested facet triggers `UNCOVERED_FACET`.

**Positive dense tail (`tail_lift`).** Relevant candidate pools use `max(4k, 40)`.
Compute the mean $\bar d$ and standard deviation $\sigma_d$ over **all active rows**, before
safe-candidate filtering:

$$z_{\text{dense},i} = \max\!\left(0,\ \frac{d_i - \bar d}{\max(\sigma_d,\ 10^{-6})}\right).$$

Only units whose dense score sits **above the corpus-typical level** receive dense credit. When `--hybrid-bm25` is
enabled, BM25F over unit bodies plus a separate path field contributes lexical evidence, and the positive dense tail
lifts semantically strong units above it. Units with no word overlap can still surface, while the bulk of below-average
dense noise contributes nothing. RRF discards score magnitudes; `tail_lift` preserves "how far into the tail" as
signal. Combination weights and BM25F parameters are implementation details of `atlas/engine.py` and are not restated
here.

**Rare-term reserve.** In `tail_lift` with `--hybrid-bm25`, candidate terms from the whole query and requested
subqueries (secret-scrubbed, first-occurrence order) feed a reserve after legacy tokenization, whose effective minimum
token length is **three characters**. The reserve protects units matching rare query terms from being crowded out by
dense neighbors; legacy tokenization does not promise that exact identifiers or literals survive.

**Collapse and diversity.** Four mechanisms keep the result window informative:

- **Exact-SHA collapse.** Units with identical `sha256`, such as vendored copies and duplicated boilerplate, collapse
  to one group. The best *safe* occurrence represents the group, never a secret-only alias, and `pointer_dup_counts`
  counts other active occurrences with the same SHA-256 (in `tail_lift`, only safe occurrences count).
- **Heuristic revision clusters** (`--dedup-revisions`) collapse likely revisions so obsolete versions of the same
  content do not fill the window. The grouping is heuristic, not a proof of document lineage.
- **Soft per-source diversity** (`--max-per-source 1`, `_cap_per_source`) prefers under-cap candidates, then backfills
  with over-cap candidates if slots remain. Because the cap is soft, one dominant source can still contribute more when
  nothing else qualifies.
- **Near-ties** within 2% of the best score (`_TIE_BAND = 0.98`) resolve deterministically.

### 4.4 Evidence-set selection, orthogonal residual probing, and 2-hop transport

With `--evidence-set`, the `tail_lift` path selects up to `k` pointers in this order inside one pin attempt:

1. **Facet winners.** Select the best eligible canonical unit per facet within available slots, considering requested
   facets first.
2. **One spare orthogonal-residual slot.** Use the **top dense row** $v_{\text{top}}$, not merely the first selected
   row, and compute the unexplained query component:

   $$r = q_{\text{cent}} - \left(q_{\text{cent}}^\top v_{\text{top}}\right) v_{\text{top}}.$$

   Only when $\lVert r\rVert \ge 0.20$, rank by $z_i^\top(r/\lVert r\rVert)$ to find evidence for the *rest* of the
   question. The residual is anchored on the whole-query vector and never takes a requested facet's slot.
3. **Bounded fused fill and rare/semantic reserves.** Admit bounded fused candidates and reserve candidates before
   graph transport. `tail_lift` prefers rare-reserve admissions where applicable.
4. **Eligible graph bridges.** Admit up to `_BRIDGE_SLOTS = 2` candidates. The `0.75` threshold is relative to the
   facet's top **dense** score; the `0.50` threshold for diffused candidates is relative to its top **rank** score.
   These slots protect semantic evidence that lexical fusion can suppress.
5. **Optional folder-diversity pass.** When enabled, admit eligible candidates from qualifying top-level folders not
   yet represented in the selection before 2-hop expansion.
6. **Signature 2-hop slots** (`--sig-2hop`). Public defaults are `hop1_seeds = 6`, `sig_terms = 12`, and
   `hop2_quota = 3`. `tail_lift` uses at most two seeds and prefers rare-reserve admissions, with effective quota
   `min(hop2_quota, k − 1, k − selected)`. In `tail_lift`, the hop-2 clue comes from rare terms in the seeds' token
   postings, with BM25F scoring the clue and dense scoring `query + clue` inside the same pin (on the RRF path, stored
   rare-term signatures supply the clue). Documents sharing no query words can become reachable through a rare anchor
   shared with a first-hop hit.
7. **Remaining fill and backfill.** Fill remaining slots and apply source-diversity backfill. A soft `×0.72`
   near-duplicate penalty applies on bridge, folder, and fill slots only. Facet winners and the residual spare are
   never penalized. Distinct-SHA revisions remain eligible subject to the revision-clustering step.

Engine results include index diagnostics (`pointer_lanes`, `pointer_q_overlap`, matched terms, and corpus-level
`uncovered_terms` / `zero_hit_terms`), whose wire names and presence depend on the configured MCP output style. Match
and coverage fields describe the index and candidate set; they do not certify that the corpus failed to answer any part
of the question.

### 4.5 Within-file multi-band cartography (`hot_bands`)

Long documents defeat single-span pointers. A question about a 13,000-line filing may require three separated sections.
For each selected source, `hot_bands` intersects corpus term postings with source positions in vectorized passes, scores
line regions against the query, and greedily picks several non-overlapping bands with **diminishing returns** (falling
back to score-based bands when complementary term evidence is unavailable): a band's marginal value falls as its content
is covered by chosen bands, so second and third bands tend to land in different sections rather than next to the first.

Historical-build measurements reported for this implementation, not re-measured claims about the pinned commit:

- Latency: `3.90 ms` p95 on a `13,415`-line file, `3.1×` faster than the previous scan.
- Quality: on a disjoint multi-section development panel, distant-section `hot_bands` rose from `55.0%` to `70.0%`
  (`+15.0 pp`) with `0` macro regressions.

### 4.6 Single-channel lean MCP wire format (`--lean-mcp`)

MCP tool results may carry both human-readable `content[].text` and machine-readable `structuredContent`. Earlier
clients differed in visibility and token accounting; their named-client billing figures are historical and are not
reproduced here.

With `--lean-mcp`, the server emits the selected payload as JSON text in `content[0].text`. `--structured-content`
adds a structured copy. The recommended `compact_facts` style returns ranked pointers and optional index facts, while
`free_form` adds a brief templated summary. Legacy non-lean text omits custody fields, so legacy mode always carries
`structuredContent`.

A proposed wire revision would attack repetition rather than information content by hoisting repeated
`epoch_id`/`data_version` to result scope and moving compact per-pointer metadata out of band. This wire compaction is
a **proposal**, not a measured saving or an adopted token budget. Any net token benefit requires end-to-end validation.

### 4.7 Verified impact orientation [Shipped]

After a read or edit, default and lean MCP accept `opened` and `follow_id`. The `atlas.cli orient` equivalents are
`--opened-json` and `--follow-id` (`833e6a0b`). Every receipt binds its content identity to `(epoch_id, data_version)`:
raw receipts bind `(source_id, byte_start, byte_end, sha256)`, while derived container receipts bind `pdf:page=N` or
`docx:para=N` locators (DOCX extracted via ZIP/XML without separate table coordinates), derived UTF-8 offsets, file digest,
derived span digest, and pinned extractor digest. Receipts emitted by `CoreReadSession` additionally bind the snapshot
`lineage_id` and loaded-manifest SHA-256, preventing reuse across distinct lineages even when epoch and data version match.
For compatibility, legacy or manually supplied receipts without that optional pair remain accepted and lack this
cross-lineage protection. Repeated digests reject ambiguous string selectors fail-closed, while exact identities and receipt
indexes remain usable. Only the host can attest that it read those bytes.

- Match one indexed chunk or the complete source against its census digest. Supplying `chunk_sha256s` selects
  **only** manifest verification. Ordered chunks must exactly tile the span at one version. For multiple chunks,
  `sha256` hashes their NUL-separated ASCII hex digests. A mismatch fails without fallback.
- Select one verified lead with `follow_id`. Rank its seeds against the query before suppressing opened spans.
  Memoize witness checks, restrict follow contributions to other files after SHA grouping, then refill the result.

### 4.8 Wave-1C edit impact [Shipped]

[`atlas/wave1c.py`](atlas/wave1c.py) validates `sutra_lsr.source_delta_record.v1` locally with zero imports from the producer.
An independent binding pins the edit to the snapshot. Arm-4 strips exact triggers before query or feature construction
and forbids receipt, follow and provenance seeds. `build_delta_impact_query` keeps identifiers and numeric document IDs,
avoids accidental facet splits and limits old prose to reduce false invalidation of historical references.
`orient_wave1c_with_provenance` returns orientation and observed provenance separately for union in Arms 2 and 5.

## 5. Continuous Maintenance and Hard Custody (`maintain --sync`) **[Shipped]**

### 5.1 Generation-pinned attempts and final-CAS failure

`maintain --sync` reads the published manifest's SHA-256 as a **generation token**. The three attempts cover scan/load
generation pinning and the no-op recheck. A conflict detected by those checks can trigger a fresh attempt. A conflict
at the **final save compare-and-swap** instead fails that publish and requires a fresh invocation; the command does not
overwrite a generation it did not see.

### 5.2 Streaming scan, unchanged skip, and concurrent-edit safety

- **Eligible unchanged skip.** On the eligible sync path, for a file whose census digest is known,
  `_read_scanned_file` first streams it through SHA-256 in **64 KiB (65,536 bytes)** chunks (`_stream_digest`, with no
  resident copy). If the digest matches, the file is skipped (`scan.unchanged`) without being held in memory.
- **Same-handle rewind.** When content has changed, the same verified handle is rewound and reread for chunking, then
  reverified. A path swap between hashing and reading cannot substitute another file. Changed files are rechunked, reusing
  stored vectors for unchanged units by content address on eligible CPU recipes and re-encoding only new
  or modified units.
- **Transient read errors are shielded on inferred `--sync` withdrawals.** A scan error shields regular sources at or
  under the error path from inferred withdrawal during a sync pass; previously indexed Atlas artifacts in protected
  paths remain eligible for retirement.

### 5.3 Bounded line-diff provenance

For a changed source, a **bounded** Myers diff over the stored active line hashes and the new content's line hashes can
return `unknown`. When exact, its `changed_line_intervals` cover changed lines in the **new** version; pure deletions
can therefore yield an empty interval set. Engine results expose `pointer_obs = (first_observed_v,
last_content_change_v)`, `pointer_edited_lines = (span ∪ hot bands) ∩ exact changed lines`, and
`pointer_delta_status ∈ {initial, exact, unknown}` conditionally; compact MCP wire output emits `obs` for changed
sources, nonempty `edited_lines`, `delta_status` when `unknown`, and the observed source count when it differs from the
indexed count.

When exact provenance is available, an agent asking "what changed in X" can receive edited line ranges inside relevant
regions, not just a file-level "modified" flag. Empty files are first-class census members (`byte_len == 0`, verified),
so observed and indexed counts can differ.

### 5.4 Withdrawal, epoch rotation, and publication

```mermaid
flowchart LR
    W["Source deleted or --withdraw"] -->|"has indexed units"| T["Tombstone active = false; update N and S1"]
    T --> L["If census occurrence exists: append keyless [occurrence_id, retired_at_v]"]
    W -->|"empty census-only source"| L
    L --> P1["Initial publish: atomically swap JSON manifest under _save_lock (optional pre-commit hook)"]
    P1 -. "if sync triggers automatic epoch rotation" .-> RC["Re-center survivors from raw_x; unchanged survivors not re-encoded"]
    RC -.-> P2["Separate rotation publish: atomically swap JSON manifest"]
    P1 --> G["Superseded arrays eligible for best-effort pruning on a later save after 120 s"]
    P1 --> D["Warm daemons refresh pin on next query"]
```

The shipped withdrawal contract has four concrete guarantees:

- **Tombstoning:** retired units are marked `active = false` and excluded from accepted live selection on a refreshed
  generation.
- **Scoped exact subtraction:** Section 3.2's update removes retired vectors from $N$ and $S_1$. $\mu_{\mathrm{live}}$ is the surviving mean up to floating-point
  summation order when $N>0$. Survivors re-center only on epoch rotation, not on every withdrawal.
- **Keyless retirement records:** `retired_occurrences` stores only `[occurrence_id, retired_at_v]` integers, never the
  withdrawn path or digest. This is a ledger-level guarantee only.
- **Measured refreshed-generation custody:** accepted serving after automatic generation refresh returned **`0`
  withdrawn pointers** in the measured live warm-daemon withdrawal test. This is not a claim about stale pins or
  physical erasure.

Two mechanisms make publication safe:

- **Writer serialization.** Publishes go through `_save_lock` (120 s timeout) and an **optional** pre-commit hook, then
  atomically swap the JSON manifest, so two writers cannot interleave.
- **Reader grace and deferred pruning.** Superseded arrays become eligible for **best-effort pruning on a later save**
  after `_ARRAYS_GRACE_S = 120.0` seconds. The grace interval allows a reader pinned to the old generation to finish;
  it does not promise immediate deletion at the 120-second mark.

**Physical-compaction boundary.** Logical exclusion does not mean immediate physical erasure. Current generations can
retain retired vector, token, and pointer rows behind `active = false`, **including relative source names and span
digests**. The keyless ledger and active-only census/fingerprint views have narrower guarantees and do not erase those
rows. Physical active-only compaction that rewrites newly published columns without retired rows remains queued as a
**systems-hardening item**, not shipped behavior. The 120-second grace policy applies to superseded directories and is
separate from this queued compaction.

## 6. Corpus Scale, Consumer-Hardware Engineering, and Verified Results

### 6.1 Corpora

The corpus scopes are listed below. Historical pilot outcomes are summarized in [`atlas/benchmarks/RESULTS.md`](atlas/benchmarks/RESULTS.md), and original receipt metadata is recoverable at commit `a1a4e8d3`.

| Corpus / Panel | Scale | Nature | Role |
|---|---|---|---|
| **Corpus A** | `~48,000` spans | Anonymized mixture of multi-year filings, release material, engineering documentation, and code | Historical live development panel |
| **Corpus B** | `2,726` files / `108,210` spans | Anonymized long regulatory/financial filings (up to `13,415` lines per file), source code, and technical docs | Initial out-of-distribution panel, later targeted regression verification and latency/scale receipts |
| **Offline Retrieval Gate** | Six strata, `n=180`, `k=8` | Controlled multi-stratum retrieval benchmark (exact literals, zero-word-overlap drift, revisions, single-line flips, cross-file links, 2-hop bridges) | Retrieval regression gate and encoder showdown benchmark |
| **Public Docstrings** | Public code-documentation panel | Open-source Python library docstrings | Separate code-documentation ablation panel (no uplift claimed here without a release-cleared receipt) |

### 6.2 Historical live small-panel pilots

Earlier live pilots ran vanilla search and Atlas-assisted search with native tool access and blind dual-order grading.
They recorded lower token use on several panels and mixed or worse answer quality. Sample sizes were four to eight
paired tasks, and one corpus informed the failure analysis that shaped its later run. These are targeted historical
observations, not generalization evidence or proof of answer-quality parity. Named-client accounting figures are omitted;
the scope and decisive contrasts are summarized in [`atlas/benchmarks/RESULTS.md`](atlas/benchmarks/RESULTS.md).

The current scripted comparison uses blind lexical and iterative hybrid controls. The proposed live pilot uses
prompt-matched hybrid as the primary search comparator and remains paused at review. A future run needs uncontaminated
controls, balanced execution and judge positions, substantive answer text preserved during redaction, complete citation lines,
and separate reporting of evidence opened and evidence cited.
See [`experiments/EXPERIMENTS.md`](experiments/EXPERIMENTS.md) for the scripted results.

### 6.3 Retrieval and systems receipts **[Measured at labeled builds]**

- **Offline retrieval gate (six strata, `n=180`, `k=8`):** **`0.9389`** recall, `+0.5000` over naive RRF 2-hop and
  `+0.2222` over BM25-only.
- **Warm latency, `108,210` spans, CPU only:** `358.4 ms` p50 / `377.1 ms` p95 unsplit; `1,124.6 ms` p50 for a 6-facet
  query; `0.0` ULP in the reported dense-cache comparison.
- **Maintenance:** `1.07 s` incremental sync (`+86 / -88` units: edits, additions, a withdrawal, and empty-file
  markers) versus `29.13 s` full build.
- **Custody:** accepted serving after automatic generation refresh returned `0` withdrawn pointers in the measured live
  warm-daemon withdrawal test; this does not cover stale pins or physical erasure.
- **Small-repository boundary:** in a 175-file, 2-commit Git repository, agents often preferred `git diff HEAD~1`
  over Atlas; adoption varied from zero to two of four runs across clients. Atlas targets hundreds to thousands of files
  and non-Git collections.

### 6.4 Consumer-hardware encoder comparison

An earlier cached-encoder comparison measured dense and hybrid retrieval, CPU query latency, indexing throughput and
resident memory across six semantic backends. Compact backends were much faster to encode and index, while the hybrid
R@8 results occupied a narrow `0.9444`–`0.9556` band. The table used different native dimensions and an in-flight
lexical lane, so it does not rank the frozen engine's end-to-end quality or latency.

Three caveats remain:

1. **Native dimension and metric boundary.** Query-encoding time and documents per second are not `orient()` latency,
   and native dimensions are not the shipped projection dimension. Each storage mode needs its own receipt.
2. **The lexical lane compresses encoder differences.** The tested lexical-only route reached `0.9222` R@8; hybrid
   scores alone did not support a strong semantic-backend ranking.
3. **Naive fusion can damage zero-overlap evidence.** Dense-to-hybrid drift recall moved from roughly `0.83`–`0.93`
   to `0.67`–`0.73`, motivating explicit zero-overlap dense-slot protection rather than assuming lexical evidence always
   helps.

The CLI default remains `--encoder hash`, a lexical and morphological fallback rather than a semantic encoder.
`--encoder auto` uses a cached semantic backend when available and otherwise falls back to hashing. The historical
`0.9389` offline-gate figure came from a different lexical path and must not be pooled with this comparison.

### 6.5 Portable 8B reader & production read sessions [Benchmark vs. Shipped]

Production harnesses use **`atlas/core_read_session.py` (`CoreReadSession`)**, which enforces exact returned-pointer
range verification bound to one immutable generation and rejects stale generations or partial-range mismatches.
Separately under [`atlas/benchmarks/`](atlas/benchmarks/), `portable_directory.py` extends a fixed directory without refitting,
`portable_residual.py` serves `block4` rows and updates them with `Refinement.revise`, `portable_phrase_revision.py`
refreshes affected links across frequency-cutoff crossings (see [revision replay](atlas/benchmarks/portable_subspace.md)),
and `portable_read_session.py` models benchmark partial-range sessions under host budgets. In
[selection replay](atlas/benchmarks/embedding_engine_fusion.md), `embedding_engine_selection.py` uses `replan` (Strict)
to reorder a fixed pool within each baseline plan's calls and bytes. Live utility remains open.

## 7. Honest Failure Analysis, Active Upgrades, and the Long-Term Path

### 7.1 Why historical live answer quality lagged **[Diagnosis of shipped behavior]**

Failure analysis of the two historical live corpora points to three observed failure patterns in navigation and
reading behavior:

1. **Legacy tokenizer drops (fixed in v2/v3 tokenizer).** The historical v1 `tokenize_generic` dropped short decimals, percentages, symbols and quarter
   labels, the negations `not` and `down`, and several path tokens (turning `2.375x` into `375x`). Dual-lane literal-preserving
   tokenization (v2/v3, now shipped) lifted lexical R@8 from **`0.7167` to `0.9222` (`+20.55 pp`)** on the verified offline-gate
   comparison.
2. **Older-vintage selection and missing-subsystem visibility.** Shipped `orient()` has no pin-cached whole-corpus
   directory tree. When an agent trusts Atlas and skips its own `Glob`, it can pick an older vintage of a recurring
   document and never see sibling subsystems.
3. **Within-file early stopping.** Agents often read only the top slice of a long document even when `hot_bands` point
   farther down. The pointer was right, but the read was too shallow.

**Separate research finding — unedited middle-layer cosine sidecars rejected [Research].** Separately from the
historical navigation regressions (with no causal link established by the supplied evidence), we tested unedited middle-layer
cosine sidecars to sharpen local polarity contrasts. Reported global-stability failures, including unstable paraphrase
behavior and degraded scope/vintage controls, outweigh that local motivation: a local contrast improvement is not
sufficient evidence for a persistent retrieval representation. These sidecars are not part of the current path and appear in
Section 7.3's retired dead ends.

### 7.2 Shipped representation upgrades and open research **[Shipped / Proposed / Research]**

The current branch ships **dual-lane literal-preserving tokenization (v2/v3)**, **redacted line provenance (`line_hash_version = 2`)**,
**folder counts, sibling hints, interleaved set-cover selection**, **opt-in `FORMAT_V4` dual-channel INT8 dense storage with an
embedded ONNX residual CPU kernel**, and **content-addressed `maintain()` unit-vector reuse**. The items below distinguish remaining proposals and open research:

1. **Dual-lane tokenization [Shipped].** Byte-exact secret scrubbing runs *before* chunking. Then two lanes operate
   over the scrubbed content: **Lane N**, Unicode-normalized words, and **Lane L**, an active-only salted-hash literal
   lane that preserves decimals, percentages, `2.375x`, `not`, and path tokens without storing them in clear. The verified
   offline-gate comparison is the `0.7167 → 0.9222` (`+20.55 pp`) lexical R@8 improvement reported in Section 7.1.
2. **INT8 dense storage (`FORMAT_V4`) [Shipped opt-in].** Cuts raw+centered dense vector storage by `75%` (`4×` raw element
   ratio) using an embedded ONNX `MatMulInteger` 2-column residual CPU kernel (`atlas/quant.py`). End-to-end serving receipts
   at `100k+` scale and production default promotion remain subject to validation.
3. **Proposed full corpus topology and wire compaction [Proposed].** A pin-cached in-RAM `corpus_tree`, neutral digit-masked
   `folder_siblings` (so `2023/` and `2024/` appear as one family), non-overlapping within-file coverage receipts, and the
   Section 4.6 wire compaction remain unshipped proposals.
4. **Contextual late-chunked multi-vector MaxSim [Research]:** retain fine, token-level similarity structure instead of
   forcing every passage distinction through one final-layer cosine vector.
5. **Model-native latent reader integration [Retired]:** the packed KV store and native generation path were removed
   from the package; what they taught is in [`LESSONS.md`](LESSONS.md).

Weight-space programming remains useful for analytically solved adapters and grafts, but any candidate must pass both
local minimal-pair tests and global paraphrase, scope, vintage, and held-out retrieval controls. Improvement on one
contrast probe is not sufficient evidence for adoption.

### 7.3 Retired dead ends (tested and rejected)

| Idea | Reported result | Why rejected |
|---|---|---|
| Unshrunk covariance whitening | Dense retrieval degraded | Inverting a poorly estimated covariance amplifies noise directions; mean subtraction is the safer default |
| Indiscriminate relational graph diffusion | Retrieval quality degraded | Diffusion over every edge blurs crisp anchors into hub noise; use bounded, rare-anchor 2-hop transport instead |
| Small-N fitted bilinear heads | Overfit the minimal-pair setting | Too few labels supported the parameter count; these heads did not establish stable global geometry |
| Unedited middle-layer cosine sidecars | Local contrast gains came with reported global paraphrase, scope, and vintage stability failures | A local polarity gain is insufficient when global retrieval geometry is unstable; not a current upgrade or persistent-latent sidecar |
| 60-anchor asymmetric cross-encoder bridges | General dense geometry collapsed | Anchor-set projection damaged the representation needed for general retrieval |

The rule is narrower than "never change weights": **prefer exposing stable structure already present in a
representation, and accept an edit only when both targeted and global held-out controls improve.** A local contrast
gain cannot compensate for unstable retrieval geometry.

### 7.4 Long-term research path **[Research]**

From [`GOAL.md`](GOAL.md): one **multimodal model that reasons in a persistent latent space over a whole changing
corpus**, with memory as an optional parameter of the same call.

```mermaid
flowchart LR
    T["Today: local persistent latent perception + verified pointers; frontier model reads text"] --> N["Next: richer local reader - topology, coverage, and stable latent representations"]
    N --> L["Later: a capable 8B+ local reader co-evolved with selective latent state, answering free-form"]
    L --> G["Goal: one model reasoning natively inside a persistent latent space over a changing corpus; memory optional in the same forward pass"]
```

What carries over from today's system is the substrate, not necessarily the retrieval heuristics: a whole-corpus
representation encoded once and maintained incrementally; additive sufficient statistics with scoped exact withdrawal
from live sums; hash-pinned pointers so a model can leave latent space to verify
verbatim facts or citations; and per-attempt generation pinning so an accepted routing attempt does not mix two corpus
versions.

The current boundary is plain: Atlas is a persistent local orientation and navigation component. It is not yet a jointly
encoded, writable latent world with a model-native reader. Today's benchmarks measure a downstream harness with native
source access, not text-free latent reasoning.

The success criterion remains the one in `GOAL.md`: same harness, same search budget, **Blind Search versus
Atlas-then-Search**, graded blind and reference-free on grounded answer quality and on whether Atlas surfaces evidence
that blind search misses, especially evidence sharing zero words with the question. Token savings are a bonus, not the
target.

## Appendix. Module map

Recommended CLI and MCP serving flags are in [`README.md`](README.md).

| Module | Responsibility |
|---|---|
| `atlas/chunk.py` | Content-defined chunking, hashing, handle-bound custody, streaming scan |
| `atlas/extract.py` | Derived container extraction (PDF via PyMuPDF `pdf:page=N`, DOCX via ZIP/XML `docx:para=N`) and pinned extractor specs |
| `atlas/embed.py` | Lexical hashing, local transformer, and torch-free ONNX CPU backends; query/unit encoding and reuse fingerprinting |
| `atlas/quant.py` | Dual-channel unit-norm INT8 quantization and embedded ONNX `MatMulInteger` 2-col residual CPU scoring kernel |
| `atlas/snapshot.py` | Columnar `latent-atlas-v2`/`v3`/`v4` layout, manifest, `reuse_keys`, census, retirement ledger, writer lock, grace pruning |
| `atlas/engine.py` | Generation pinning, fusion (`rrf`, `tail_lift`, `bounded_rrf`), evidence-set selection, residual and 2-hop probing, `hot_bands`, result schema |
| `atlas/core_read_session.py` | Production generation-pinned exact-pointer range verification and read-budget tracking (`CoreReadSession`) |
| `atlas/transport.py` | Bounded sparse 2-hop transport operator |
| `atlas/custody.py` | Custody invariants shared across build, maintain, and serve |
| `atlas/ram_guard.py` | Host-memory readings and the admission check before large allocations |
| `atlas/mcp_orient.py` | MCP server, warm TCP daemon, stdlib proxy, lean wire format, run receipts |
| `atlas/entrypoint.py` | The `atlas` command: standard-library-only dispatch to the living and standard commands |
| `atlas/daemon.py` | Living background process: folder lock, private descriptor, file watcher, atomic publication; `atlas start`, `status`, `stop` |
| `atlas/mcp_living.py` | Living MCP server: `atlas_map`, `atlas_open`, `atlas_changes`, `atlas_trace`, and the `atlas mcp` proxy |
| `atlas/struct_code.py` | Cache-only Tree-sitter scopes, exact-interval focus windows, RAM-only certified bytes, and structural candidates |
| `atlas/traces.py` | Persistent `UnitRef`/`MediaRef` traces, exact-open credit, immutable origins, deduplication, and change history |
| `atlas/connect.py` | `atlas connect`: project-scoped agent settings that preserve existing content and refuse conflicts |
| `atlas/__main__.py`, `atlas/cli.py` | Standard CLI (`python -m atlas`) and dogfood CLI (`python -m atlas.cli`) |
| `atlas/tests/` | Custody, correctness, quantization and working-state guards |
