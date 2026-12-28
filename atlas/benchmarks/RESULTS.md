# Benchmark Results and Current V3.1 Evaluation Status

This file separates current Living Atlas evidence from archived controls and mechanism screens. Historical observations do not establish a current retrieval, answer-quality, or economic advantage. [GOAL.md](../../GOAL.md) owns the mission, [ARCHITECTURE.md](../../ARCHITECTURE.md) owns the shipped contract, [DESIGN.md](../../DESIGN.md) owns design rationale and the roadmap, and [LESSONS.md](../../LESSONS.md) owns the decision record. Earlier confirmatory experiments remain in [`experiments/EXPERIMENTS.md`](../../experiments/EXPERIMENTS.md).

## Current shipped checkpoints (`9a430ec9`)

| Checkpoint | Shipped behavior |
|---|---|
| V3.0 (`fa31b567`) | Resilient NUL-damaged `.gitignore` recovery, package-lockfile search-ranking demotion, optional uncertainty-triggered guidance, and actionable `atlas_trace` recovery hints |
| V3.1 Slice C (`95625ecb`) | Persistent text `UnitRef` and media `MediaRef` traces; serialized exact-open ledger and non-render text confirmation credit; live-record canonical deduplication across unrelated generations and evictions; immutable `origin_gen_cursor` with a text-generation delta boundary; source-conditioned note recall across text and stored media observations |
| V3.1 Slice A (`9a430ec9`) | Optional `[code]` extra with cache-only Tree-sitter scopes for `.py`, `.js`, `.jsx`, `.mjs`, `.cjs`, `.ts`, `.tsx`, `.rs`, `.kt`, and `.kts`; exact-interval `focus_window()` with contiguous body, optional `scope.header`, and whole-scope withheld checks; disposable certified code-byte cache capped at `16 MiB` in RAM with zero SQLite/disk sidecars; lazy map scope cues and up to two witnessed one-hop candidates |

The active consumer-CPU server has one writer authority, exactly four tools (`atlas_map`, `atlas_open`, `atlas_changes`, `atlas_trace`), a `2,982/3,000`-character fixed wire surface, and zero PyTorch requirement at serving time. Warm Slice A neighbor resolution measured `0.66 ms` p95 on one 13 KiB JavaScript input; this is not an end-to-end latency claim.

### Current matched evaluation status

| Workload | Blind-graded evidence | Honest boundary |
|---|---|---|
| Multi-document read-only | `13` triplets. The shipped compact default reduced modeled inference cost by `15.7%` (95% clustered CI `[-$0.117, -$0.018]`). Quality was `99.4` versus `99.5`; agent wall time fell `15.1%`, while combined startup and refresh added `3.3 s`. | Scoped compact-default result. It does not prove a universal lifecycle or code-corpus saving. |
| Multimodal lifecycle | `13` triplets. Quality rose `68.75 -> 100.0`, modeled cost fell `5.6%`, and agent wall time fell `31.1%`. One contaminated Native triplet was excluded from the reported quality comparison. | Strong result for this workload only; no automatic transfer to other modalities, corpora, or code. |
| Everyday code | Earlier `89e4e75` rounds showed individual plain-wording savings around `22%–40%` on large repositories alongside `+8.8%` median token overhead. Agents made `0/9` verified opens on ★-hit tasks because they used native `Read` on narrow lexical chunks. | `fa31b567` stopped unnecessary exact-code-term calls. Slice A live code economics and Slice C matched two-session persistent-memory economics remain under evaluation and are not claimed as general wins. |

The earlier December 22–23 result remains relevant: `67%` lower token use on deep-digging tasks coincided with flat or regressed answer quality. Mechanical correctness and token reduction are not substitutes for matched grounded outcomes.

## Historical V2a (`40c68cbb`) Measured CPU Receipts

The pinned V2a release ships the four-tool Living MCP (`atlas_map`, `atlas_open`, `atlas_changes`, `atlas_trace`), CPU-bounded hash/ONNX serving, witnessed tensions, bounded traces and change history, and optional subprocess NLI. These receipts cover engineering behavior, not a claim of economic superiority.

| V2a check | Recorded result and scope |
|---|---|
| Fresh serving RSS on `httpx` | `48 MiB` with deterministic hashing; `173 MiB` with local `bge_small_int8` ONNX |
| ONNX CPU BFC arena control | Disabling CPU arena and memory-pattern retention reduced RSS by about `85%` in the isolated comparison (`884–911 MiB -> 128.3–142.8 MiB`) with byte-identical embeddings |
| Subprocess NLI parent residual RSS | `0.0234 MiB` growth after four scoring cycles with cached DeBERTa INT8; native worker memory stays outside the daemon parent |
| CPU tests | `469/469` passed in the pinned PyTorch-free run; `14/14` working-state and delta golden tests also passed |
| Behavioral parity | `20/20` ONNX and `20/20` hash parity checks against `10e42ea3` |
| Latency evidence | No new cross-corpus latency or cost claim is attached to `40c68cbb`. Older pointer-server timings below are historical and are not Living V2a MCP measurements |

### Historical V2a live evaluation status

Abhijit's December 22–23 live evaluation covered `235` questions across `20` real codebases plus Enron. It found a `67%` token reduction on deep-digging work, but not a grounded-accuracy win: Claude Opus stayed `179/200 -> 179/200`, Claude Sonnet regressed `154/200 -> 145/200`, and Enron regressed `30/30 -> 28/30` on phrasing mismatch. This earlier result is a failure signal and a reason to inspect paired behavioral traces, not a V2a superiority result.

At this V2a checkpoint, paired real-user evaluation was still active, and scope-coherent `atlas_open` and the visual/media sidecar were not yet wired into V2a MCP. Those capabilities shipped in later releases. The current V3.1 evidence above supersedes the old “no result yet” status without changing these historical V2a receipts.

## [Historical — pre-reset archived] Benchmark archive

The five standalone reports formerly linked here were merged into the entries below. Those reports, historical runner hashes, commands, and outputs retired from the active tree are **recoverable at commit `a1a4e8d3`**. Receipt links below name only evidence retained in the active tree; model-qualified historical receipt names remain available at that recovery pin.

**Do not run the archived command blocks as current commands.** Their scripts were removed during the reset. They are retained only to document how the historical numbers were produced.

## [Historical — pre-reset archived] Additive-moment numerical control

**Scope.** 100,000 deterministic synthetic units, 128-dimensional inputs and values, 48 positive query-blind features, 16 late queries and 1,000 delete/insert updates. This tested fixed-map arithmetic, not semantic retrieval.

Across three runs, initial moment construction took 2.42–2.72 s, incremental updates took 52.1–62.8 ms and full rebuild took 2.443–2.747 s. The rebuild/incremental ratio was 42.9–46.9×. Maximum query-summary error against direct weighted averaging was `1.9e-17` before and `1.5e-17` after the update; maximum incremental-versus-rebuild accumulator error was `2.12e-10`.

The fp64 accumulators used 41.2 MB, or 412 bytes per active unit. That excludes vectors, IDs, hierarchy paths and all other index state. The timing excludes encoding, graph construction, source storage, pointer verification, serialization and search.

Run the numerical control with:

```powershell
python -m atlas.benchmarks.benchmark_moments --units 100000
```

## [Historical — pre-reset archived] joint single-hop router ablation

**Scope.** One shared index of 17,490 documents and 2,024 evaluable queries across three public retrieval datasets, using independently produced cached embeddings. Every arm returned ten verified source records. This was not a jointly trained encoder or a Gate 1 result.

The 128-dimensional positive-moment route scored 0.6190 Recall@10 versus 0.6258 for the matched centroid route, a paired difference of `-0.0068` (95% CI `[-0.0112, -0.0030]`). It also took about 14× as long. Candidate-pool recall differed by `-0.0075` (`[-0.0122, -0.0031]`). Flat joint dense retrieval scored 0.7647, while an oracle partition by dataset scored 0.7729.

**Decisive contrast.** The tested additive-moment route trailed the centroid control in recall and latency. It remains an ablation rather than the default candidate router. [Retained receipt](https://github.com/dl1683/Latent-Space-Reasoning/blob/46d8d678/atlas/benchmarks/results/joint_mteb_router_pilot.json). Original report recoverable at commit `a1a4e8d3`.

For a fresh reproduction with the same pinned local caches, supply a new output destination:

```powershell
python -m atlas.benchmarks.joint_mteb_router --repeats 3 --output <fresh-output>
```

## [Historical — pre-reset archived] joint single-hop diffusion ablation

**Scope.** The same joint index and independently produced embeddings, with bounded sparse diffusion, flat projection, centroid routing, lexical retrieval, reciprocal-rank fusion and a two-pass hybrid control. Every arm returned ten verified pointers.

Diffusion from centroid seeds reached 0.6776 Recall@10 versus 0.6258 for centroid routing, a +5.17-point paired gain (`[+4.15, +6.19]`). It recovered candidates beyond the centroid frontier, but flat projected search was stronger at 0.6984 and much faster. Two-pass hybrid reached 0.7320; diffusion after fusion reached 0.7327, with no clear final-recall advantage. Reserving two final positions for transport candidates reduced recall by 2.00 points (`[-2.97, -1.06]`).

**Decisive contrast.** Diffusion was useful candidate expansion, not a promoted final router. Flat projected retrieval outscored centroid-seeded diffusion and ran faster. The final-recall difference between diffusion after fusion and two-pass hybrid was inconclusive. [Retained receipt](https://github.com/dl1683/Latent-Space-Reasoning/blob/46d8d678/atlas/benchmarks/results/joint_mteb_diffusion_pilot.json). Original report recoverable at commit `a1a4e8d3`.

For a fresh reproduction with the same pinned local caches:

```powershell
python -m atlas.benchmarks.joint_mteb_diffusion --output <fresh-output>
```

## [Historical — pre-reset archived] full-development-corpus graph ablation

**Scope.** 2,417 public multi-hop questions over a shared 21,100-paragraph corpus, ten final pointers per query, iterative hybrid retrieval and eight degree-matched graph shuffles. The study independently encoded documents and queries; it did not train a joint encoder or reader.

True graph transport scored 54.82% macro support recall versus 48.09% for centroid routing and 58.47% for iterative hybrid. True topology beat shuffled topology on macro recall by 6.30 points (`[+5.63, +7.00]`) but had no zero-overlap advantage over shuffles: 7.61% versus 8.09%, with the paired interval crossing zero.

The funnel exposed the main loss. The capped frontier retained 62.52% of declared zero-overlap supports, while final direct top-10 selection retained 7.61%. Thus final selection discarded most low-overlap supports that transport reached. G4 later tested a separate frozen recipe under a scripted search protocol and ruled out its targeted margin over hybrid.

**Decisive contrast.** True topology improved macro recall over shuffles. Iterative hybrid led the true graph on macro recall, while the centroid-only arm had the highest zero-overlap point estimate among the centroid, true-graph, and shuffled arms. [Retained receipt](https://github.com/dl1683/Latent-Space-Reasoning/blob/46d8d678/atlas/benchmarks/results/musique_ans_dev_joint_router_pilot.json). The original report and its historical code-hash table are recoverable at commit `a1a4e8d3`; some recorded helper paths and hashes no longer match the active tree.

Use a fresh output destination for any reproduction rather than overwriting the retained receipt.

## [Historical — pre-reset archived] train-only corpus panel

**Scope.** A frozen train-only corpus of 84,559 deduplicated records and 2,417 late public multi-hop queries. Only 2,061/6,404 support occurrences were present, and only 164/2,417 questions had every support present: a 6.79% complete-set availability ceiling. Every route returned ten final verified pointers.

Dense-plus-lexical fusion led full macro and micro recall at 17.77% and 16.80%. True graph transport scored 15.79% and 14.69%, while centered dense scored 17.35% and 16.22%. Iterative feedback scored 17.55% macro recall but used five additional verified reads per query, so its total open count was not matched. True graph and shuffled controls each found 7/683 declared zero-overlap supports.

**Decisive contrast.** Graph transport improved on centroid seeds and shuffled topology, but dense-plus-lexical fusion led final recall. G4 separately matched native-search and open caps. [Retained receipt](https://github.com/dl1683/Latent-Space-Reasoning/blob/46d8d678/atlas/benchmarks/results/musique_train_corpus_dev_joint_router_panel.json). Original report recoverable at commit `a1a4e8d3`.

Use fresh cache, source-store and output destinations for reproduction. Do not overwrite the retained receipt.

## [Historical — pre-reset archived] Immutable-pin custody microbenchmark

**Scope.** Historical synthetic CPU measurement over 2,900 units derived from 2,000 generated sources. The pin bound active IDs, centered vectors, epoch statistics, sparse signatures and postings, graph rows, quantized multivectors and pointers into one immutable generation view.

Initial pin capture took 8.61 ms; one-source withdrawal plus republish took 11.90 ms; 20 warm orientations had 1.248 ms p50 and 1.547 ms p95. Captured arrays used 2,458,720 bytes, excluding Python mappings and pointer objects. The original run reported 56 passing tests. These figures cover in-process publication and retry behavior, not semantic recall, restart durability, multi-process writers or large-corpus scale.

**Decisive contrast.** A hidden-bridge change invalidated an attempt even when the returned target stayed live; a second head change produced an empty-pointer partial abstention. Current implemented custody behavior is specified in [`ARCHITECTURE.md`](../../ARCHITECTURE.md). [Retained receipt](https://github.com/dl1683/Latent-Space-Reasoning/blob/46d8d678/atlas/benchmarks/results/atlas_custody_pin_microbench.json). Original report recoverable at commit `a1a4e8d3`.

For reproduction, use a fresh output destination:

```powershell
python -m atlas.benchmarks.atlas_custody_pin_microbench `
  --units 2000 --repeats 20 --dim 128 --output <fresh-output>
```

## [Historical — pre-reset archived] Matched-open navigation and code-panel evidence

An early 48-question multi-hop pilot with a nominal six-open budget found 20/48 complete evidence sets for one-shot Atlas versus 18/48 for iterative hybrid. The +4.17-point complete-set difference had a 95% CI of `[-6.25, +16.67]`; zero-overlap evidence was 5/10 versus 6/10, and short-answer F1 was 0.2620 versus 0.2743. This did not pass the registered margin or demonstrate answer-quality non-inferiority. The historical audit found asymmetric hash verification, and the scorer counted selected IDs even when verification failed. Sources: [routing receipt](https://github.com/dl1683/Latent-Space-Reasoning/blob/46d8d678/atlas/benchmarks/results/gate1_gate2_receipt.json) and [paired harness receipt](https://github.com/dl1683/Latent-Space-Reasoning/blob/46d8d678/atlas/benchmarks/results/gate4a_harness_receipt.json).

The earlier untouched 173-task code panel found **110/173 complete sets for graph-free Atlas versus 90/173 for iterative hybrid**. Forced graph quota lost seven complete sets relative to seed-only selection. This measured evidence selection, not grounded answer quality, and the split must not be tuned. Its model-qualified receipt remains recoverable at commit `a1a4e8d3`.

G4 later ruled out the targeted zero-overlap margin on its scripted prose panel: 24.5% Atlas, 25.2% hybrid and 18.0% blind lexical at eight opens. See [G4](../../experiments/EXPERIMENTS.md#2026-12-10--g4-atlas-first-vs-blind-lexical-vs-hybrid-search-on-multi-hop-qa-confirmatory).

## [Historical — pre-reset archived] Native-reader mechanism screens

The [native state graft receipt](https://github.com/dl1683/Latent-Space-Reasoning/blob/46d8d678/atlas/benchmarks/results/wsp1_kv_graft_ladder_receipt.json) reported 6/6 single-unit and 2/2 two-unit strict answer-choice flips with ten simulated-int8 slots, versus 0/6 without memory. The raw-text comparator reached 6/6 and 1/2. Six slots retained 6/6 single-unit but only 1/2 multi-unit flips. This supports a model-compatible mechanism on constructed cases, not free-form correctness or real-document parity.

The learned cross-model layer-0 bridge reached 1/6 after weight-space adaptation in [that reader pilot](https://github.com/dl1683/Latent-Space-Reasoning/blob/46d8d678/atlas/benchmarks/results/gate3_wsp_reader_receipt.json). Native corpus score-only and free-generation receipts also exist for constructed counterfactual pairs. Their model-qualified filenames and full provenance are recoverable at commit `a1a4e8d3`.

The generation scorer accepts ambiguous target mentions, including negated or alternative-containing strings. Its reported rates require strict regrading before any free-form correctness claim. Forced-choice accuracy is not free-generation accuracy. Content and order interventions, withdrawal, memory-off controls and a competent raw oracle remain separate requirements.

Projected packed storage in the ten-slot mechanism was 737,280 bytes per unit before scales, or 6.040 GB for 8,192 units. The quantizer returned dequantized tensors, so this was a payload projection rather than measured memory saving.

## [Historical — pre-reset archived] Earlier small-panel live pilots

Historical live pilots across three harnesses measured adoption, native-search activity, token use, wall time and blind answer quality. They recorded lower token use on several panels, but answer quality was mixed or worse and panels contained only four to eight paired tasks. One later run was targeted regression verification after its tasks informed failure analysis. These results do not establish grounded-answer improvement or statistical parity. Named-client billing figures are intentionally omitted; original reports are recoverable at commit `a1a4e8d3`.

## [Historical — pre-reset archived] verification records

- The additive-moment, transport and diffusion suite reported 14 passing tests in its initial record and 47 in a later combined custody and router run.
- The joint router report recorded 19 passing tests; the joint diffusion report recorded 25.
- The native-generation audit added six CPU tests for negation, ambiguity, invariant predictions, normalization and malformed panels.
- The immutable-pin report recorded 56 passing tests on 2026-12-02.

These counts describe their original runs. They are not a substitute for running the current suite after cleanup.
