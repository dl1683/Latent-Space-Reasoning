# Empirical Lessons & Decision Table (Updated 2026-12-29)

Durable findings from Living Atlas V2a through V3.1 and the retired December 2026 research program. Statuses apply strictly to their stated scope. [GOAL.md](GOAL.md) owns the mission, [DESIGN.md](DESIGN.md) owns the current contract on `research-review`, and [README.md](README.md) owns current receipts and evaluation status.

**Current direction:** the consumer-CPU, single-authority Living Atlas MCP with four tools, resilient V3.0 operation, unified Slice C text/media memory, optional Slice A code structure, native XLSX stored-value extraction, DOCX paragraph packing, normalized conflict queries, and adaptive RAM admission. Multi-document and multimodal panels support scoped claims; code and matched two-session memory economics remain under evaluation.

**Retired scope:** standalone `8B+` local-model and GPU KV-cache work is retired and archived. The compressed table below preserves its mechanism-level decisions, not an active roadmap.

## 1. Living Atlas V2a lessons

1. **Unit tests prove mechanics, not user value.** The December 22–23 live evaluation covered `235` questions across `20` real codebases plus Enron. Atlas reduced deep-digging token use by `67%`, yet one model stayed `179/200 -> 179/200`, another regressed `154/200 -> 145/200`, and Enron regressed `30/30 -> 28/30` on phrasing mismatch. Paired behavioral traces with grounded grading are required; token reduction alone cannot establish a win.
2. **Native allocator retention can dominate an otherwise small CPU server.** Disabling ONNX Runtime's CPU BFC arena and memory-pattern retention cut RSS from roughly `884–911 MiB` to `128.3–142.8 MiB` in the isolated comparison (about `-85%`) with byte-identical embeddings. Fresh `httpx` serving receipts were `48 MiB` with hashing and `173 MiB` with `bge_small_int8`. Measure fresh-process serving, not only encoder microbenchmarks.
3. **Short-lived subprocesses isolate native model memory.** Optional cached DeBERTa INT8 NLI in a bounded worker left `0.0234 MiB` daemon-parent residual RSS growth after four scoring cycles. Worker results still require generation and endpoint revalidation before publication, and NLI remains a candidate signal rather than a verified contradiction.
4. **A verified chunk is not a complete reasoning scope.** Single-unit opening tore `176/358` (`49.16%`) `httpx` functions and `505/731` (`69.08%`) Atlas functions of at least 12 lines. In a separate `500`-section multi-chunk audit, chunk-zero opening omitted every downstream carve-out. Exact span custody must be paired with enclosing-scope bounds, explicit incompleteness, and continuations. Scope-coherent opening shipped in V2b; Slice A extends it to cached Tree-sitter scopes and exact-interval focus windows.
5. **Witnesses and inferences must stay separate.** Explicit citations/supersessions, OOXML Track Changes, and exact Python witnesses can be `VERIFIED`; optional NLI and ambiguous structural leads remain `CANDIDATE`. Similarity is not contradiction, and an agent note is not source evidence.
6. **The V2a engineering baseline is not an economic promotion.** The pinned `40c68cbb` run passed `469/469` CPU tests and `20/20` ONNX plus `20/20` hash parity checks. Those results support memory, custody, and compatibility claims only.

## 2. V3.0–V3.1 evidence and shipped mechanics

1. **Compact orientation can help without promising a universal lifecycle win.** On `13` blind-graded multi-document read-only triplets, the shipped compact default reduced modeled inference cost by `15.7%` (95% clustered CI `[-$0.117, -$0.018]`), with blind quality `99.4` versus `99.5`. Agent wall time fell `15.1%`, but startup and refresh added `3.3 s`. Report modeled cost, quality, and lifecycle boundaries together.
2. **Multimodal lifecycle gains do not transfer automatically to code.** On `13` blind-graded multimodal lifecycle triplets, quality rose `68.75 -> 100.0`, modeled cost fell `5.6%`, and agent wall time fell `31.1%`. One contaminated Native triplet was excluded from the reported quality comparison. This is strong scoped evidence, not a general margin.
3. **Retrieval savings can be lost to adoption and reinvestment.** Earlier `89e4e75` everyday-code rounds showed individual plain-wording savings around `22%–40%` on large repositories, but median token overhead was `+8.8%`. On ★-hit tasks, agents made `0/9` verified opens because they used native file reads on narrow lexical chunks. V3.0 stopped unnecessary exact-code-term calls; that adoption fix is not itself a general code-economic win.
4. **Persistent memory and richer code scopes still need matched live evidence.** Slice C's unified text/media records, exact-open ledger, canonical deduplication, immutable origins, and source-conditioned recall are shipped mechanics. Slice A's cached code scopes, exact focus windows, RAM-only byte cache, and bounded candidate leads are also shipped. Neither establishes Slice C matched two-session economics or Slice A live code economics.
5. **Container neighborhoods require the same custody as single spans.** DOCX opening packs at most 12 verified paragraphs and never credits a merely named `para_nav` neighbor. XLSX (`xlsx_xml_v1`) reads stored values rather than evaluating formulas, packs at most 50 whole rows or `3,840` bytes with an oversized-single-row exception, and exposes verified `sheet_nav` transitions. Split credentials across paragraphs, cells, rich-text runs, or blocks must withhold every affected unit.
6. **Conflict query wording is not evidence.** `view="conflicts"` removes words that merely request conflicts while retaining the actual subject. Quoted terms, lone conflict nouns, and filenames remain literal. This normalization changes lookup only; witnessed relationships, agent records, and inferred candidates stay distinct.
7. **Resource guards must admit work rather than assume a fixed machine.** Heavy allocations are checked against current host availability, a reserve, and any configured ceiling. Refused background work backs off without replacing the last valid generation. Reading video stays within the same guards, also when somebody waits to see a part of one: how much is decoded and for how long is bounded, and background work does not start meanwhile.
8. **What is inspected, named, and served must be the same thing.** A credential check on a larger frame says nothing of the smaller tile that is served. A time kept as a decimal number and multiplied by 1000 can miss its own millisecond. A cache that forgets may hold what is clean, never what is secret. The last check belongs right before the answer leaves, under the same lock as publication.
9. **A measurement supports only the sentence it measures.** The share of time that is silent is not the length of pauses, a finished pass is not a complete transcript, and zero decoded frames are not stillness.

## 3. Decision table

### Established within scope

| Mechanism / finding | Strongest control | Measured result | Scope and reopening condition |
|---|---|---|---|
| `bounded_rrf` (`c=8, coord=0.0`, ordinary RSJ IDF) on anchored code | Legacy convex IDF + coordination | `H_recall@8` `0.264 -> 0.542`, complete sets `0/12 -> 4/12` | 12 anchored coding tasks; verify on fresh unseen repository families |
| Bounded fusion + heading links on 8B replay | Ordinary RRF (`359/720`); matched-cap hybrid (`526/720`) | Unrestricted complete sets `359 -> 491 -> 561 / 720`; matched-cap `359 -> 467 -> 526`; `104/106` matched disagreements already had complete pools | Offline 720-question replay, not live answer generation |
| Fixed directory + `block4` subspace compression | FP32 refinement (`589/720`) | `585/720` in `15.70 MB` payload + manifest; `Directory.extend` `0.089 s` vs `3.67 s` refit | 720-question replay; verify under heavy churn and live opens |
| Incremental maintenance recall and custody | Full rebuild | 248-question churn recall parity (`171/248` vs `170/248`), `0` retired pointers; separate release transition cut wall time `61%` via unit-vector reuse | Ambient precision guard merged; heavy-churn disk/time still open |
| ONNX `singleton_bs1` + `1024 B` `--fast-cpu` | Batch > 1 INT8 drift and `2048 B` truncation | `0.0` drift, `99.1%` reuse, truncation `69.0% -> 0.089%` | Recheck singleton parity on every new ONNX export |
| Verified lead retention (`follow_id`) and `CoreReadSession` | Portable no-follow two-search control | Portable replay gained `+62` directory / `+63` graph complete sets on 560 questions | Production live gain requires real multi-turn adoption |
| Exact-content twin suppression (`d99b46f1`) | Same blind `k=8` policy without twin dedup | Duplicate opens `9/48 -> 0/48`, duplicate bytes `8,801 -> 0`, zero custody failures | Overall completion stayed `2/12`; solves duplicate slots, not rank dominance |
| Flat BGE index over stdio MCP with lazy 3-anchor wire | 16 custody/wire checks per corpus | `16/16` checks on all 3 corpora, replies `<= 2,048 B`; one-file edit reused unchanged units | Systems only; cold build and first-call costs remain substantial |

### Retired mechanisms and inconclusive research

| Mechanism group | Decision and durable lesson |
|---|---|
| Frozen full-depth KV shortcuts and rank-1 direction edits | Mixed or family-limited transfer; do not revive frozen full-depth shortcuts without reconstructed interactions and family-disjoint evidence. |
| Direct compact/8B latent-composition readers, forced no-think, and offline prose pre-reading | Raw-reference qualification or grounded answer quality failed. Qualify the uncached reader first; do not attribute reader failure to memory. |
| Universal tokenwise BF16 residual persistence | Arithmetic reached terabytes at the proposed scale. Compact verified pointers and source-local state replace universal residual retention. |
| Zero-mmap loading, Efficient SDPA, chunked prefill, and matched-batch vision persistence | Useful systems receipts only, with exact parity checks and thermal limits; they produced no consumer-CPU Atlas promotion or scientific reader verdict. |
| Scoring-only tweaks on identifier-free code, monotone rank accumulation, and fixed per-source caps | Complete-set recovery did not improve and often fell. Reopen only with stronger evidence on fresh task families. |
| Heavy-churn persistent retention | Missed time and disk hurdles (`0.57x` cumulative time against a `0.25x` target; `138 MB` vs `11 MB`). Bound retention and reuse exact source-local state. |
| Static runtime memoization, rigid domain parsers, unconditional neighbor promotion, naive pooling/PCA, and direct writer-map exposure | Added latency or lost recall/grounded quality. Keep parser-free custody, lazy query-specific work, and verified opening separate. |
| Persistent conditional-state prediction, consequence-bank acquisition, and fixed scope localizers | Failed their predictive, acquisition, or matched-localizer controls. Do not treat stored relational state as learned world dynamics. |
| Static un-previewed pointers and compact four-pointer orientation | Failed to prove a general economic advantage on searchable text/code. Retrieval orientation must earn adoption and grounded full-lifecycle wins. |
| Dense graph persistence and automatic symbolic working-state invalidation | Exact lazy reconstruction and plain rolling citations plus file diff won their matched comparisons. Persistent memory remains bounded evidence, not a replacement for current source checks. |
| Invalid, thermal-aborted, asymmetric, or inconclusive experiments | Instrument validity gates interpretation. Preserve immutable receipts; never convert incomplete runs into positive evidence. |

## 4. Open — decisive next tests

| Open question | Decisive test |
|---|---|
| Does Slice A improve live code economics rather than only retrieval or wording? | Matched everyday-code sessions counting adoption, verified opens, quality, tokens, modeled and actual cost, agent wall, startup, refresh, and maintenance |
| Does Slice C persistent memory improve matched two-session work? | Paired fresh-versus-returning sessions over text and media, charging every write and refresh while checking recall, deduplication, and answer quality |
| Do exact scopes prevent omitted control flow and downstream carve-outs? | Live and mechanical checks over oversized declarations, unsupported languages, multi-chunk sections, withheld intervals, and continuations |
| Can media observations become richer verified evidence on consumer CPU? | Region/time-linked opening and edit/withdrawal tests over images, scanned PDFs, audio, and video keyframes, without promoting derived observations to source text; whether measured movement, color and sound beat evenly spaced frames on real videos is still to be shown |
| Do XLSX and packed DOCX neighborhoods improve grounded document work? | Matched tasks with split credentials, formulas with stale or missing cached values, oversized rows/paragraphs, navigation, and full lifecycle cost |

## 5. Eight enduring engineering laws

1. **Separate discovery, selection, verified opening, and evidence use.** Never collapse funnel losses into one score.
2. **Preserve source identity and revision provenance.** Derived state must bind to sanitized inputs, model/tokenizer digests, and generation pins; deleting an amendment never resurrects a withdrawn predecessor.
3. **Qualify the raw reference first.** Never attribute memory failures before proving the uncached raw reader passes the task.
4. **Test causal binding with fixed-pointer content swaps.** Keep slot positions, metadata, and queries fixed while swapping only operand content.
5. **Reconstruct interactions whose operands changed.** Persist source-local state; never reuse cross-source KV across modified inputs.
6. **Charge the full lifecycle.** Count writes, storage, transfers, derived working memory, maintenance, verification, and fallback, and compare against exact prefix reuse and blind search.
7. **Gate every weight edit against honest controls.** Require unedited, shuffled, random, family-disjoint, and memory-off parity before promotion.
8. **Separate instrument validity from scientific verdicts.** Never overwrite immutable receipts; block promotion whenever mechanical or adjudication checks fail.
