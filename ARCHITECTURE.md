# Latent Atlas — Architecture

Latent Atlas gives agent harnesses persistent, local perception of a changing corpus. It maintains a latent snapshot,
returns verified source pointers, and leaves evidence selection and source reading to the calling agent. This document
explains the system from first principles: what is shipped, what has been measured but not shipped, what has failed,
and which research directions remain open.

Status tags distinguish those claims explicitly. **[Shipped]** describes behavior at commit `e4653aa9` on branch
`research-review`. **[In-Flight]** describes unshipped work that is absent from the shipped code path; individual
measurements are labeled explicitly where reported. **[Research]** describes longer-term work from
[`GOAL.md`](GOAL.md), not implemented capability. Benchmark numbers retain their version labels (V3a, V3c, V3d,
V3e-Systems), because panels used different builds and, in one case, a different encoder. Savings, latency, and quality
figures are measurements from those named historical builds, not claims that every number was produced by the pinned
commit.

## 1. Executive Overview

### 1.1 Measured costs and savings

Frontier coding and research agents spend much of a multi-document task navigating rather than reasoning: `Glob`,
`Grep`, and shell loops across thousands of files; repeated reads of boilerplate; and rediscovery of the same structure
on every turn. The verified V3d Corpus A measurements provide concrete examples:

| Harness | Total tokens: Vanilla → Atlas | Cost: Vanilla → Atlas | Blind quality: Vanilla → Atlas |
|---|---:|---:|---:|
| Codex | `2.64M → 2.20M` | `$1.22 → $1.15` estimated | `58.0 → 57.0` (`1W–2T–1L`) |
| Antigravity | `3.39M → 2.51M` | `$2.07 → $1.85` estimated | `52.5 → 52.0` (`1W–1T–2L`) |
| Claude Code | `526k → 244k` | `$0.555 → $0.360` billed | `52.0 → 46.0` (`1W–0T–3L`) |

Corpus A is an anonymized `~48,000`-span mixture of filings, release material, engineering documentation, and code.
The separate out-of-distribution Corpus B contains `2,726` files and `108,210` spans from an anonymized mixture of
long regulatory/financial filings, source code, and technical documents. Panel configurations and receipt links are
catalogued in [`README.md`](README.md).

Latent Atlas moves corpus orientation onto local hardware:

- **[Shipped] Local indexing and serving.** Indexing can run on CPU, and the built-in MCP encoder is pinned to CPU.
  The transformer build path can select CUDA. There are **`$0` cloud model calls** inside the index at build time or
  serve time.
- **[Shipped] Explicit encoder defaults.** `python -m atlas build` defaults to `--encoder hash`.
  `BAAI/bge-small-en-v1.5` is the quickstart recommendation and the first choice for a fresh `--encoder auto` build
  when cached. The encoder showdown measured BGE at `29.4 ms` p50 CPU query encoding, and the historical V3e-Systems
  warm `orient()` receipt measured `358.4 ms` p50 / `377.1 ms` p95 end-to-end over `108,210` spans (unsplit query).
- **[Measured historical builds] Lower downstream consumption.** Across three harnesses (Claude Code, Codex,
  Antigravity), adding Atlas cut total agent tokens by **`-14.0%` to `-53.5%`** and billed or estimated cost by
  **`-6.1%` to `-35.0%`**. V3a panels measured blind native search calls (`Glob`, `Grep`, `run_command`) falling by
  **`-41%` to `-88%`**.

The savings need two qualifications:

- **The encoder varies by panel.** The largest saving (`-53.5%` tokens, `-35.0%` billed, Claude Code, Corpus A, V3d)
  used `Qwen3-Embedding-0.6B` at `d=512`, served on CPU. The out-of-distribution Corpus B panels (V3a, V3c) used
  `bge-small-en-v1.5`.
- **Quality is not uniformly better.** Claude Code answer quality regressed under blind dual-order grading:
  `1W–0T–3L` on Corpus A (V3d) and `102.5 → 94.0` points (`2W–0T–6L`) on Corpus B (V3c). The panels are small (`n=4`
  and `n=8`). The V3c Corpus B tasks also informed the failure analysis that shaped V3c, so that run is targeted
  regression verification, not a generalization test. Section 7.1 examines the failure mechanisms.

### 1.2 Core thesis

> Perception of a large, changing corpus should be persistent, local, and cheap. Decisions about what to read should
> stay with the frontier model, using its own native tools.

Atlas therefore exposes exactly **two primitives**:

1. **`orient(question)`** reads only the pinned local snapshot: zero raw file reads and zero cloud calls. It returns
   ranked **dumb verified pointers** `(source_id, line/byte span, sha256, epoch_id, data_version)` and optional index
   facts, with multi-section `hot_bands` and coverage diagnostics emitted when available and permitted by the output
   style. The recommended MCP output style is `compact_facts`; `free_form` adds a brief templated summary.
2. **`maintain()`** grows, updates, enriches, and prunes the snapshot as the corpus changes, including withdrawal
   from accepted live serving and exact subtraction from live statistics and optional frozen-epoch moments.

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

**The pointer is the contract.** Each pointer carries a `sha256` and the `epoch_id`/`data_version` under which it was
minted. When the caller hashes the opened byte range, the span digest verifies that indexed range. Epoch and version
identify the indexed observation; they do not guarantee that the live file still exists or is unchanged.

**The representation is whole-corpus and persistent.** It is maintained incrementally rather than rebuilt for each
query. That persistent substrate, not any single ranking heuristic, is the foothold for the long-term research goal in
Section 7.4.

## 2. System Architecture and the Two-Primitive Contract

### 2.1 End-to-end dataflow **[Shipped]**

```mermaid
flowchart TD
    C["Changing corpus: code, docs, filings, notes"] -->|"build"| CH["Content-defined chunking (atlas/chunk.py)"]
    CH --> EN["Local encoder: hash default / bge-small quickstart / Qwen3"]
    EN --> SN["Columnar snapshot latent-atlas-v2 (arrays_dir + atomically published JSON manifest)"]
    C -->|"maintain --sync"| SY["Streaming SHA-256 scan; rechunk and re-encode added/changed files; bounded Myers diff"]
    SY -->|"live-statistic update + tombstones"| SN
    SN -->|"generation pin; warm-daemon mmap"| EG["Engine (atlas/engine.py)"]
    EG --> ST["stdio MCP server (atlas/mcp_orient.py; --lean-mcp configured here)"]
    EG --> WD["Warm TCP loopback daemon (--serve-tcp; --lean-mcp configured here)"]
    WD --- PX["Stdlib-only script-path proxy (--connect-tcp; relays daemon MCP format)"]
    ST -->|"selected style as content[0].text JSON (--lean-mcp)"| H["Agent harness: Claude Code / Codex / Antigravity"]
    PX -->|"relayed daemon MCP format"| H
    H -->|"native Read / Grep on exact spans"| C
```

The serving paths share the same snapshot and custody model:

- **`python -m atlas build <corpus> --out <atlas_dir>`** indexes eligible files, records verified empty files, encodes
  units, and writes a columnar snapshot. The CLI default is `--encoder hash`; BGE is the quickstart recommendation and
  the first `--encoder auto` choice for a fresh build when cached. The README recommends keeping output outside the
  corpus. The scanner prunes protected Atlas/KV subtrees and rejects a corpus rooted inside one.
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

### 2.2 Why there is no `atlas.open()`

Atlas deliberately has no call that opens sources on the agent's behalf.

- **Perception stays separate from decision.** Atlas provides a cheap, approximate, whole-corpus view. The frontier
  model decides what is worth reading and verifies it. Wrapping file access in Atlas would make Atlas a gatekeeper of
  evidence, recreating the RAG failure mode the interface is designed to avoid.
- **The harness remains neutral.** Every serious harness already has mature, permissioned, audited `Read`/`Grep` tools.
  Reimplementing them per harness adds attack surface and behavioral drift without adding capability.
- **Custody stays bounded.** Atlas never returns source bytes. Its obligation is to exclude withdrawn sources from
  accepted serving on a refreshed generation and to pin every pointer to a hash; it does not enforce read permissions
  on bytes it never serves.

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

The FNV anchor tier makes boundaries **content-defined**, but does not guarantee that an insertion affects only nearby
chunks. Changed files are rechunked and re-encoded in full. Every unit carries its span `sha256` (`sha256_bytes(span)`)
and a source version derived from the first 16 hex characters of the file SHA-256; the full file digest is recorded in
the source census. `subspan_texts` gives the encoder up to four subviews of a long unit.

**Handle-bound custody.** Files are opened through `_open_handle_bound` (`O_NOFOLLOW`/`O_CLOEXEC`). Windows
reparse-point-aware opening flags are scoped to directory validation. The kernel's final path for the open handle is
resolved and checked with `_verify_scanned_handle`: custody requires an **exact canonical match** to the enumerated
path inside the permitted root, outside every excluded directory, and not a link or junction. Path-string checks alone
are vulnerable to time-of-check/time-of-use swaps. Binding the check to the handle actually read closes that gap. The
handle is checked again during reads because a file can be renamed while open.

### 3.2 Dense latent encoding and additive epoch centering (`atlas/embed.py`, `atlas/snapshot.py`)

Each unit is encoded by a local encoder into an output $a_i \in \mathbb{R}^d$ and normalized **before** centering or
whitening into a routing vector $x_i = a_i / \max(\lVert a_i \rVert_2, 10^{-12})$ stored as `raw_x`.

**Live sufficient statistics and frozen serving center.** Over the active unit set $\mathcal{A}$ the snapshot keeps

$$N = |\mathcal{A}|, \qquad S_1 = \sum_{i \in \mathrm{active}} x_i, \qquad
\mu_{\mathrm{live}} = \frac{S_1}{N}\quad (N>0).$$

A build or epoch rotation freezes the serving center $\mu_e$ and optional whitening operator $W_e$ (with $W_e = I$ when
whitening is disabled). Defining $r_e(v) = W_e(v - \mu_e)$, centered unit vectors (`z_epoch`) and the centered query
$q_{\text{cent}}$ both map an input vector $v$ through

$$f_e(v) = \begin{cases} \dfrac{r_e(v)}{\lVert r_e(v) \rVert_2}, & \lVert r_e(v) \rVert_2 \ge 10^{-8}, \\[6pt] v, & \lVert r_e(v) \rVert_2 < 10^{-8}, \end{cases}$$

giving $z_i = f_e(x_i)$ and $q_{\text{cent}} = f_e(q)$. Letting $Z$ denote the matrix of **active** rows $z_i$, dense
scores across all active units are computed as $Z q_{\text{cent}}$ ($d_i = z_i^\top q_{\text{cent}}$).

**Why mean subtraction?** Contextual sentence embeddings are anisotropic: they occupy a narrow cone with a large shared
component, so raw cosine similarities between unrelated texts can be compressed into a narrow band. The
"all-but-the-top" embedding post-processing method motivates mean subtraction, but that method also removes leading
principal directions. Atlas's default operation is **mean subtraction only**, a first-moment correction; it does not
claim to reproduce the full method. Optional whitening precedes normalization when enabled and was rejected as a
default (Section 7.3).

**Incremental live statistics and epoch rotation.** $N$ and $S_1$ are sums, so withdrawing a retired set
$\mathcal{R}$ updates them by subtraction:

$$N' = N - |\mathcal{R}|, \qquad S_1' = S_1 - \sum_{i \in \mathcal{R}} x_i, \qquad
\mu_{\mathrm{live}}' = \frac{S_1'}{N'}\quad (N'>0).$$

Withdrawal also removes the unit from optional frozen-epoch moments. Serving `z_epoch` vectors do **not** re-center on
every withdrawal: survivors are re-centered from stored `raw_x` only on epoch rotation, which `maintain --sync` can
trigger. Surviving unchanged documents are not re-encoded during rotation; changed files are still rechunked and
re-encoded in full. Exact subtraction is scoped to $N$, $S_1$, and those optional moments. It does not imply immediate
re-centering, lexical-lane erasure, or physical erasure of array rows.

### 3.3 On-disk columnar layout (`latent-atlas-v2`)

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
| `line_hash_off`, `line_hashes` | Active-only hashes of exact bytes on LF-delimited lines, including retained CR/LF bytes (`_line_hashes_lf`) |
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
  compound questions. Natural-subquery splitting runs only on the evidence-set path with `tail_lift`, a non-lexical-only
  run, no explicit subqueries, and no facets from the guarded splitter. Facet selection is subject to eligibility and
  available slots, with requested facets considered first; inferred facets are helpers and never displace requested
  ones.
- **Exact dense cache.** The FP32 GEMV cache is scoped to one evidence-set pin attempt and keyed by centered-vector
  bytes for cached full-active dense scores ($Z q_{\text{cent}}$). Each cached vector is evaluated as its own GEMV
  rather than one batched GEMM, because BLAS GEMM kernels may reorder accumulation and drift by a few ULPs. (The RRF
  path still uses a candidate-only matrix multiply for tie-breaking.) In the reported V3e-Systems comparison, consumers
  saw **`0.0` ULP** parity against the uncached path, with `-5.4%` p50 / `-12.1%` p95 latency. That ULP result is scoped
  to the reported comparison, not a guarantee for every BLAS or device.

### 4.3 `tail_lift` hybrid fusion

Relevant candidate-pool paths use `pool = max(4k, 40)`; this is not a universal pool size for every query path. Two
fusion modes exist: `fusion_mode="rrf"` (the code default, reciprocal-rank fusion) and `fusion_mode="tail_lift"`
(selected in every recommended configuration).

**Positive dense tail.** Compute the mean $\bar d$ and standard deviation $\sigma_d$ over **all active rows**, before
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

MCP tool results may carry both human-readable `content[].text` and machine-readable `structuredContent`. Harnesses
differ in which representation they show the model and which they bill.

A marginal-slope billing test (V3d) compared `N=10` against `N=30` pointers. Fixed prompt overhead cancels in that
comparison, leaving the per-pointer cost:

| Harness | Dual `text + structuredContent` | `text`-only | Ratio |
|---|---:|---:|---:|
| Codex | `+7,387` input tokens per +20 pointers | `+3,803` | **`1.94×` double-billed** |
| Claude Code | `+4,960` | `+4,960` | `1.00×` |
| Antigravity | reads `content[0].text` in both modes | — | observed text visibility; no separate billing delta measured |

`--lean-mcp` serializes the **selected output style** once as JSON text in `content[0].text`; a structured copy is
opt-in through `--structured-content`. The recommended `compact_facts` style returns ranked pointers and optional index
facts, while `free_form` adds a brief templated summary. The visibility and token-accounting statements above describe
the measured clients and panels, not every MCP client. Legacy non-lean text omits custody fields, so legacy mode always
carries `structuredContent`.

A proposed wire revision would attack repetition rather than information content by hoisting repeated
`epoch_id`/`data_version` to result scope and moving compact per-pointer metadata out of band. This wire compaction is
a **proposal**, not a measured saving or an adopted token budget. Any net token benefit requires end-to-end validation.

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
  reverified. A path swap between hashing and reading cannot substitute another file. Changed files are rechunked and
  re-encoded in full.
- **Transient read errors are shielded on inferred `--sync` withdrawals.** A scan error shields regular sources at or
  under the error path from inferred withdrawal during a sync pass; previously indexed Atlas/KV artifacts in protected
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
    W["Source deleted or --withdraw"] -->|"has indexed units"| T["Tombstone active = false; update N, S1, and optional frozen-epoch moments"]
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
- **Scoped exact subtraction:** Section 3.2's update removes retired vectors from $N$ and $S_1$ and removes their
  optional frozen-epoch moment contributions. $\mu_{\mathrm{live}}$ is the surviving mean up to floating-point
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

The two anonymized live-panel corpora and their receipt links are catalogued in [`README.md`](README.md).

| Corpus / Panel | Scale | Nature | Role |
|---|---|---|---|
| **Corpus A** | `~48,000` spans | Anonymized mixture of multi-year filings, release material, engineering documentation, and code | Main 3-harness development panel |
| **Corpus B** | `2,726` files / `108,210` spans | Anonymized long regulatory/financial filings (up to `13,415` lines per file), source code, and technical docs | Initially out-of-distribution panel (V3a); targeted regression verification in V3c; latency/scale receipts |
| **Offline Retrieval Gate** | Six strata, `n=180`, `k=8` | Controlled multi-stratum retrieval benchmark (exact literals, zero-word-overlap drift, revisions, single-line flips, cross-file links, 2-hop bridges) | Retrieval regression gate and encoder showdown benchmark |
| **Public Docstrings** | Public code-documentation panel | Open-source Python library docstrings | Separate code-documentation ablation panel (no uplift claimed here without a release-cleared receipt) |

### 6.2 Three-harness head-to-head **[Measured historical builds]**

Each harness ran with full native tool access (`Read`/`Grep`/`Glob`/shell) in both arms: **Vanilla** versus **+ Latent
Atlas**. Answers were graded blind and reference-free in both presentation orders (dual-order). W–T–L counts Atlas
wins, ties, and vanilla wins. Claude Code and Antigravity used identical prompts in both arms. Codex (`v0.174+`, which
defers local MCP tools behind `tool_search`) received a two-line factual catalog note naming
`mcp__atlas__atlas_orient` in the Atlas arm only.

**V3d, Corpus A** (`~48k` spans, `Qwen3-Embedding-0.6B` `d=512`, CPU serving, `n=4` paired, dual-order):

| Harness | Total tokens | Cost (basis) | Wall time | Blind W–T–L (points) |
|---|---:|---:|---:|---:|
| Codex | **`-16.6%`** (`2.64M → 2.20M`) | **`-6.1%`** (`$1.22 → $1.15`, est) | `+0.7%` | `1W–2T–1L` (`58.0 → 57.0`) |
| Antigravity | **`-25.9%`** (`3.39M → 2.51M`) | **`-10.5%`** (`$2.07 → $1.85`, est) | **`-10.4%`** | `1W–1T–2L` (`52.5 → 52.0`) |
| Claude Code | **`-53.5%`** (`526k → 244k`) | **`-35.0%`** (`$0.555 → $0.360`, billed) | **`-43.6%`** | `1W–0T–3L` (`52.0 → 46.0`) |

**V3c, Corpus B** (`2,726` files / `108,210` spans, `bge-small-en-v1.5`, `n=8` paired, dual-order, targeted regression
verification on a corpus initially introduced as out of distribution in V3a):

| Harness | Total tokens | Cost (basis) | Wall time | Blind points (W–T–L) |
|---|---:|---:|---:|---:|
| Antigravity | **`-24.0%`** (`-1.25M`, `8/8` fewer) | **`-12.9%`** (est, `7/8` cheaper) | **`-15.1%`** (`8/8` faster) | `101.0 → 101.5` (`3W–0T–5L`) |
| Claude Code | **`-14.0%`** (`-94k`) | **`-13.1%`** (`$0.820 → $0.713`, billed) | **`-20.7%`** | `102.5 → 94.0` (`2W–0T–6L`) |

**Native search reduction (V3a panels).** Claude Code `Glob -86%` to `-88%`, `Grep -41%` to `-43%`. Antigravity
`run_command -79%` to `-83%`.

**Reading these results honestly.** Four of the five wall-time rows were faster; Codex V3d was **`+0.7%`**. Codex moved
`58.0 → 57.0` points (`1W–2T–1L`) on Corpus A. Antigravity moved `52.5 → 52.0` (`1W–1T–2L`) on Corpus A and
`101.0 → 101.5` (`3W–0T–5L`) on Corpus B. These are observed point changes and W–T–L records, not evidence of parity.
Claude Code regressed on both corpora. With `n=4`–`8`, dual-order grading mitigates position bias but does not
establish statistical parity. Corpus B remains targeted regression verification, not a generalization test. Each
panel's receipts are linked from [`README.md`](README.md).

The next live validation therefore strengthens the controls instead of enlarging claims from these panels. It adds:

1. a **vanilla-versus-vanilla grading noise-floor calibration**, to measure scoring variance without an intervention;
2. the **already shipped `--bm25-only` local MCP control**, to isolate what persistent geometry adds beyond lexical
   retrieval through the same interface; and
3. a **fresh disjoint panel**, so the next result tests generalization rather than another targeted regression.

### 6.3 Retrieval and systems receipts **[Measured at labeled builds]**

- **Offline retrieval gate (six strata, `n=180`, `k=8`):** **`0.9389`** recall, `+0.5000` over naive RRF 2-hop and
  `+0.2222` over BM25-only.
- **Warm latency, `108,210` spans, CPU only:** `358.4 ms` p50 / `377.1 ms` p95 unsplit; `1,124.6 ms` p50 for a 6-facet
  query; `0.0` ULP in the reported dense-cache comparison.
- **Maintenance:** `1.07 s` incremental sync (`+86 / -88` units: edits, additions, a withdrawal, and empty-file
  markers) versus `29.13 s` full build.
- **Custody:** accepted serving after automatic generation refresh returned `0` withdrawn pointers in the measured live
  warm-daemon withdrawal test; this does not cover stale pins or physical erasure.
- **Small-repository boundary:** in a 175-file, 2-commit Git repository, agents rationally preferred `git diff HEAD~1`
  over Atlas (`1/4` Claude Code, `0/4` Antigravity, `2/4` Codex adoption). Atlas targets hundreds to thousands of files
  and non-Git collections.

### 6.4 Consumer-hardware encoder showdown

**Why `BAAI/bge-small-en-v1.5` is the quickstart recommendation.** The CLI build default remains `--encoder hash`;
`--encoder auto` chooses BGE first for a fresh build when it is cached. Against the two `0.6B` rows below, BGE has
**`14.2–15.0×` lower p50 query-encoding latency**, **`10.1–10.6×` lower p95**, and **`16×` the indexing throughput**.
Its hybrid R@8 is within about half a point of the best `0.6B` encoder, in a `~130 MB` package that needs no GPU.

The table reports overall dense R@8 and dense R@8 on the zero-overlap `terminology_drift` stratum; hybrid R@8/R@20 with
the repaired dual-lane tokenizer (H) **[In-Flight, not the shipped lexical lane]**; resident VRAM; CPU query encoding
latency; CPU indexing throughput; and a quality-throughput product defined as **hybrid R@8 × CPU docs/s**. All entries
come from the same verified showdown table.

| Encoder | Native dim | Resident VRAM | Dense R@8 / drift | + Dual-Lane H R@8 / R@20 (drift) | CPU query p50 / p95 | CPU docs/s | Hybrid R@8 × docs/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`BAAI/bge-small-en-v1.5`** (quickstart) | `384d` | `214 MB` | `0.6389` / `0.9000` | **`0.9500` / `0.9611`** (`0.7000`) | **`29.4 ms` / `47.4 ms`** | **`43.2`** | **`41.1`** |
| `Snowflake/snowflake-arctic-embed-s` | `384d` | `214 MB` | `0.6056` / `0.6333` | `0.9500` / `0.9556` (`0.7000`) | `28.7 ms` / `35.2 ms` | `44.5` | `42.3` |
| `thenlper/gte-small` | `384d` | `214 MB` | `0.6055` / `0.8333` | `0.9444` / `0.9611` (`0.6667`) | `24.0 ms` / `28.6 ms` | `47.6` | `45.0` |
| `nomic-ai/nomic-embed-text-v1.5` | `768d` | `774 MB` | `0.6444` / `0.8667` | `0.9500` / `0.9500` (`0.7000`) | `83.0 ms` / `102.9 ms` | `9.7` | `9.2` |
| `Qwen/Qwen3-Embedding-0.6B` | `1024d` | `1,386 MB` | `0.7611` / `0.9333` | **`0.9556` / `0.9722`** (`0.7333`) | `418.8 ms` / `480.1 ms` | `2.7` | `2.6` |
| `microsoft/harrier-oss-v1-0.6b` | `1024d` | `1,386 MB` | **`0.9278`** / `0.9333` | `0.9444` / `0.9667` (`0.6667`) | `440.3 ms` / `502.0 ms` | `2.7` | `2.5` |

The BGE product **`41.1` is source-reported**. The displayed operands, `0.9500 × 43.2`, give **`41.0`** when rounded to
one decimal place.

Three caveats are essential when interpreting this comparison:

1. **Native dimension and metric boundary.** BGE's `29.4 ms` is native `384d` **query encoding only**, and neither that
   figure nor `43.2 docs/s` is end-to-end `orient()` latency. These numbers must not be conflated with the shipped CLI
   **`--dim 256` projection**.
2. **The lexical lane compresses encoder differences.** Dual-Lane H lexical retrieval alone reaches **`0.9222` R@8** on
   the offline gate. All six hybrid results lie in the narrow **`0.9444`–`0.9556`** band, so this gate does not support
   a strong encoder-quality ranking from hybrid R@8 alone.
3. **Naive fusion can damage zero-overlap evidence.** Drift recall fell for five encoders under naive hybrid fusion and
   rose for Snowflake (`0.6333 → 0.7000`). The dense-to-hybrid drift range was **`0.83`–`0.93` to `0.67`–`0.73`**,
   motivating explicit **zero-overlap dense slot protection** rather than assuming lexical evidence monotonically
   improves retrieval.

`bge-small` reaches `0.9500` hybrid R@8, within `0.56 pp` of the best `0.6B` hybrid (`0.9556`,
`Qwen3-Embedding-0.6B`); `harrier-oss-v1-0.6b` leads pure dense overall R@8 (`0.9278`). Qwen and Harrier use separate
switches: `--encoder qwen` and `--encoder harrier`, with Harrier requiring `--dim 1024`. The transformer build path can
select CUDA. `--encoder hash` is a zero-PyTorch lexical/morphological fallback (`numpy` + `scipy` only), not a semantic
encoder; this description does not assert absolute zero recall on any stratum. In the same showdown, BGE's in-flight
hybrid scored `0.9500` versus `0.9222` for lexical-only Dual-Lane H; the historical `0.9389` gate figure is reported
separately above and comes from the shipped lexical path rather than that showdown.

## 7. Honest Failure Analysis, Active Upgrades, and the Long-Term Path

### 7.1 Why Claude Code quality lags **[Diagnosis of shipped behavior]**

Failure analysis of the Corpus A and Corpus B panels points to three observed failure patterns in navigation and
reading behavior:

1. **Legacy tokenizer drops.** The shipped `tokenize_generic` drops short decimals and symbols (`$5M`, `98%`, `Q1`,
   `13%`, `36%`), the negations `not` and `down`, and several path tokens. It turns `2.375x` into `375x`, losing the
   exact literal. In filings and changelogs these are often *the* answer. Repairing tokenization alone lifted lexical
   R@8 from **`0.7167` to `0.9222` (`+20.55 pp`)** on the verified offline-gate comparison **[In-Flight measurement]**.
2. **Older-vintage selection and missing-subsystem visibility.** Shipped `orient()` has no pin-cached whole-corpus
   directory tree. When an agent trusts Atlas and skips its own `Glob`, it can pick an older vintage of a recurring
   document and never see sibling subsystems.
3. **Within-file early stopping.** Agents often read only the top slice of a long document even when `hot_bands` point
   farther down. The pointer was right, but the read was too shallow.

**Separate research finding — unedited middle-layer cosine sidecars rejected [Research].** Separately from Claude Code's
navigation regressions (with no causal link established by the supplied evidence), we tested unedited middle-layer
cosine sidecars to sharpen local polarity contrasts. Reported global-stability failures, including unstable paraphrase
behavior and degraded scope/vintage controls, outweigh that local motivation: a local contrast improvement is not
sufficient evidence for a persistent retrieval representation. These sidecars are not part of V4b and appear in
Section 7.3's retired dead ends.

### 7.2 In-flight next: V4a and the representation path **[In-Flight / Research]**

The pinned build already includes **folder counts, sibling hints, some facet interleaving, and an opt-in packed INT8
pre-RoPE KV reader**. The following items distinguish additional in-flight and proposed work from those shipped
capabilities:

1. **Dual-lane tokenization [In-Flight].** Byte-exact secret scrubbing runs *before* chunking. Then two lanes operate
   over the scrubbed content: **Lane N**, Unicode-normalized words, and **Lane L**, an active-only salted-hash literal
   lane that preserves `$5M`, `98%`, `2.375x`, `not`, and path tokens without storing them in clear. The verified
   offline-gate comparison is the `0.7167 → 0.9222` (`+20.55 pp`) lexical R@8 improvement reported in Section 7.1.
2. **Proposed new selector.** Slot-0-protected interleaved pooling with geometric diminishing-returns set cover is a
   proposed selector upgrade, distinct from the facet interleaving already in the pinned build. It would keep the best
   hit in slot 0 and choose remaining slots by marginal coverage with geometrically decaying credit. No docstring-panel
   uplift or latency claim is made here without a release-cleared receipt.
3. **Proposed full corpus topology and coverage.** A pin-cached in-RAM `corpus_tree`, neutral digit-masked
   `folder_siblings` (so `2023/` and `2024/` appear as one family), and non-overlapping within-file coverage receipts
   are future work. They go beyond the pinned folder counts and sibling hints. The Section 4.6 wire compaction is also
   a proposal; no unverified token-reclamation figure or fixed topology token budget is claimed.

V4b does **not** include unedited middle-layer cosine sidecars. The persistent-latent path instead emphasizes compact
storage, context-preserving representations, and direct latent reading:

- **INT8 dense storage [In-Flight verification]:** a **`4×` ratio in raw element bytes** relative to FP32, before
  scales, indexes, metadata, alignment, and other overhead. Recall and serving behavior still require verification on
  the `108k`-span snapshot; this is not a shipped end-to-end footprint claim.
- **Contextual late-chunked multi-vector MaxSim [Research]:** retain fine, token-level similarity structure instead of
  forcing every passage distinction through one final-layer cosine vector.
- **Pre-RoPE packed-INT8 KV reading [Shipped opt-in / Research integration]:** the pinned build has an opt-in packed
  INT8 pre-RoPE KV reader. An integrated model-native reader that uses compact context-bearing latent state as a
  complete persistent representation remains proposed research.

Weight-space programming remains useful for analytically solved adapters and grafts, but any candidate must pass both
local minimal-pair tests and global paraphrase, scope, vintage, and held-out retrieval controls. Improvement on one
contrast probe is not sufficient evidence for adoption.

### 7.3 Retired dead ends (tested and rejected)

| Idea | Reported result | Why rejected |
|---|---|---|
| Unshrunk covariance whitening | Dense retrieval degraded | Inverting a poorly estimated covariance amplifies noise directions; mean subtraction is the safer default |
| Indiscriminate relational graph diffusion | Retrieval quality degraded | Diffusion over every edge blurs crisp anchors into hub noise; use bounded, rare-anchor 2-hop transport instead |
| Small-N fitted bilinear heads | Overfit the minimal-pair setting | Too few labels supported the parameter count; these heads did not establish stable global geometry |
| Unedited middle-layer cosine sidecars | Local contrast gains came with reported global paraphrase, scope, and vintage stability failures | A local polarity gain is insufficient when global retrieval geometry is unstable; not a V4b upgrade or persistent-latent sidecar |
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
    N --> L["Later: a small local reader co-evolved with the latent state, answering free-form"]
    L --> G["Goal: one model reasoning natively inside a persistent latent space over a changing corpus; memory optional in the same forward pass"]
```

What carries over from today's system is the substrate, not necessarily the retrieval heuristics: a whole-corpus
representation encoded once and maintained incrementally; additive sufficient statistics with scoped exact withdrawal
from live sums and optional frozen-epoch moments; hash-pinned pointers so a model can leave latent space to verify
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

Recommended serving flags and per-harness MCP configuration are in [`README.md`](README.md).

| Module | Responsibility |
|---|---|
| `atlas/chunk.py` | Content-defined chunking, hashing, handle-bound custody, streaming scan |
| `atlas/embed.py` | Local encoder backends (`bge`, `qwen`, `harrier`, `hash`), query/unit encoding |
| `atlas/snapshot.py` | Columnar `latent-atlas-v2` layout, manifest, additive moments, census, retirement ledger, writer lock, grace pruning |
| `atlas/engine.py` | Generation pinning, fusion, evidence-set selection, residual and 2-hop probing, `hot_bands`, result schema |
| `atlas/custody.py` | Custody invariants shared across build, maintain, and serve |
| `atlas/mcp_orient.py` | MCP server, warm TCP daemon, stdlib proxy, lean wire format, run receipts |
| `atlas/__main__.py` | CLI: `build`, `maintain`, `info`, `orient` |
| `atlas/tests/` | Unit, custody, provenance, and MCP tests |
