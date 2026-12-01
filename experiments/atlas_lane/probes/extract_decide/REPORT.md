# D2 atlas probes P7–P9

## Decision for DESIGN.md

- **P7.** Keep exact-key span routing as a benchmark control and a candidate for the bounded routing comparison. The raw span and pair embedding operators failed the promotion rule. Advance the separately owned, directed endpoint-binding test against an equally informed canonical-key join. Require source-pinned evidence for dated authority and supersession.
- **P8.** Keep text-medoid Laya as a measured comparator. The matched dense sphere ranking is the stronger scheduling reference here. Preserve unresolved obligations after any probabilistic skip.
- **P9.** Carry the joint soft-token reader forward as a gated relevance experiment. Use the verified input interface, same-code cosine and independent-region comparisons, and the three WSP/SGD initialization arms. Require reviewed source-disjoint data, useful complete-evidence recall and end-to-end cost before promoting it. This task used zero training.

## Inputs and evidence boundaries

P7 and P8 reuse the development panels built by [P1](../space/PROTOCOL.md) with the shared [bench adapters](../../bench/loaders.py), and pin unit order, vectors, source and model bytes in the [P7 freeze](FREEZE.json) and [P8 freeze](FREEZE_P8.json). Qwen3-Embedding-0.6B last-token cosine is the direct control. Thresholds and decision rules are in [PROTOCOL.md](PROTOCOL.md). The first freeze, recorded in [FREEZE_V1.json](FREEZE_V1.json), was used for the standalone dense P8 reference. It preceded its scores. The P8 freeze adds per-corpus restart switches, public alias audit serialization and the current P9 governance. Initial P7 launches refused at preflight when the separate ops runner changed. The next P7 queue lines were parked before launch after a shared commit converted line endings and the live P1 builder changed. The current P7 execution uses an isolated byte-pinned copy in the data workspace, with the matching original P1 lexical feature definition embedded in common.py and the same panels and metrics. The historical P8 and V1 manifests refer to the former ops runner and remain execution receipts. The [P8 replay freeze](FREEZE_P8_REPLAY.json) isolates the two P3 numerical helper functions. Replayed P8 memberships, medoids, score tables and ECE from the saved raw probabilities and matched all four original panels.

| Corpus | Source units | P7 tasks | Localized groups | Zero-overlap groups | Document groups |
|---|---:|---:|---:|---:|---:|
| MuSiQue | 5,374 | 80 | 160 | 47 | 160 |
| ICICI rehearsal | 20,391 | 28 | 50 | 13 | 50 |
| Dolphin Alex | 5,011 | 200 | 393 | 3 | 393 |
| Loong paper | 12,120 | 8 | 9 | 2 | 40 |

MuSiQue P7 uses the 80 historical evaluation rows of the public development panel. P8 splits all 88 available development tasks by task-ID hash, using P8's own calibration and evaluation assignments. Loong has 31 unlocalized groups overall. Two of eight Loong tasks have no localizable literal span in any of their five groups. The localized threshold split therefore has one calibration and five evaluation tasks remaining. The five evaluation tasks have 25 all-label obligations, 18 of them unlocalized. A localized group counts once when a labelled alternative is found. The zero-overlap stratum tests the subset of localized alternatives with zero content-token intersection. Its denominator measures hard evidence acquisition, irrespective of lexical hits elsewhere in a document.

ICICI Q23–24 supply four localized groups, an original provision and withdrawal notice for each of two circulars. Both groups for a circular are from the same source document. Q26 supplies a separate current-version anchor. The derived supersession inventory has 1,074 unique old-to-new links from 1,015 rows. Seven source ends and zero complete old-to-new pairs appear in the shared rehearsal subset. These recall numbers therefore test finding withdrawal evidence, with cross-document successor linkage still an open test. No supersession metadata entered the extractors.

## P7 result — extraction works and the tested latent operators miss the gate

**At 20 reads, no latent arm beat both baselines on MuSiQue localized and zero-overlap recall.** Both joint latent arms recovered 105/160 localized obligations and 11/47 zero-overlap obligations, matching direct dense. The strongest exact-string ablation recovered 119/160 and 17/47, gaining 14 localized obligations and losing zero against direct dense. All arms recovered 2/4 exact withdrawal obligations on the ICICI rehearsal panel.

| Arm | MuSiQue localized /160 | MuSiQue complete tasks /80 | MuSiQue zero overlap /47 | ICICI localized /50 | ICICI zero overlap /13 | ICICI withdrawal /4 | Dolphin localized /393 | Loong localized /9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Direct dense | 105 | 30 | 11 | 25 | 1 | 2 | 251 | 4 |
| Dense kNN diffusion | 106 | 31 | 10 | 25 | 1 | 2 | 249 | 5 |
| GLiNER latent spans | 105 | 30 | 11 | 24 | 1 | 2 | 251 | 4 |
| GLiNER exact spans | 119 | 43 | 17 | 27 | 1 | 2 | 253 | 4 |
| GLiREL latent pairs | 105 | 30 | 11 | 25 | 1 | 2 | 251 | 4 |
| GLiREL exact triples | 107 | 32 | 12 | 25 | 1 | 2 | 251 | 4 |
| GLiNER + GLiREL latent | 105 | 30 | 11 | 24 | 1 | 2 | 251 | 4 |
| GLiNER + GLiREL exact | 118 | 42 | 16 | 27 | 1 | 2 | 253 | 4 |
| Relex latent spans | 105 | 30 | 11 | 25 | 1 | 2 | 251 | 4 |
| Relex exact spans | 111 | 35 | 14 | 25 | 1 | 2 | 250 | 4 |
| Relex latent pairs | 106 | 30 | 11 | 25 | 1 | 2 | 251 | 4 |
| Relex exact triples | 110 | 34 | 11 | 25 | 1 | 2 | 251 | 4 |
| Relex joint latent | 105 | 30 | 11 | 25 | 1 | 2 | 251 | 4 |
| Relex joint exact | 113 | 37 | 14 | 25 | 1 | 2 | 252 | 4 |

At five reads in MuSiQue, direct dense, dense kNN, exact GLiNER spans, the GLiREL joint latent arm and Relex joint latent got 85, 84, 91, 83 and 82 localized hits. At 100 reads they got 129, 131, 135, 131 and 129. GLiREL relation-only reached 131/160 and 24/47 at 100, tying dense kNN. On ICICI at 100 reads, dense kNN recovered 5/13 zero-overlap groups, versus 2/13 for direct dense and either joint latent operator. At 20 reads, all arms got 4/4 withdrawal document groups and 0/2 complete withdrawal task sets. Reaching the right circulars did not locate both deciding passages. [MuSiQue](p7_musique_eval80.json) · [ICICI](p7_icici_rehearsal.json) · [Dolphin](p7_dolphin_alex.json) · [Loong](p7_loong_paper.json)

**Alias and paraphrase audit.** On MuSiQue, the latent GLiNER span graph kept 38,734 different-surface witnesses among 41,248 edges. The GLiREL pair graph had 20,505 among 20,805, and Relex had 38,210 among 42,552 span edges and 33,327 among 33,824 pair edges. These are counts of surface differences. Source checks of plausible or ambiguous samples found type similarity and distinct facts, including different years at cosine .9989 and different rail or geographic endpoints with the same predicate. The broad category “created by” can link different works and creators without recovering an alias or a paraphrase of the same fact. Few verified identity labels are available for these edge samples. The exact-string recall advantage and these counterexamples give no basis for promoting raw cosine as a cross-document identity test.

### Extraction cost and provenance

| Extractor | MuSiQue / ICICI / Dolphin / Loong wall units/s | Max Torch allocated / reserved GB | ICICI spans / pairs | Projected full ICICI wall h |
|---|---:|---:|---:|---:|
| GLiNER | 85.7 / 46.5 / 25.0 / 43.9 | 2.11 / 4.86 | 21,939 / 0 | 28.3 |
| GLiREL stage | 19.8 / 44.9 / 13.7 / 34.0 | 3.06 / 4.33 | 0 / 5,624 | 29.2 |
| Bounded Relex | 28.5 / 23.4 / 11.4 / 18.2 | 2.36 / 4.88 | 63,608 / 22,697 | 56.1 |

Three successful main-worker inference jobs each consumed 42,896 source units. Their queue receipts total **4,693.3 s wall** and **3,878.6 s thermally unpaused**. The failed Relex allocator attempt cost an additional 221.2 s wall and produced no scored arm. The projection uses 4,732,633 eligible P1 sentence units at the observed ICICI rehearsal wall rate. The two-stage pipeline is **57.5 hours**. Relex uses its standalone estimate. The projection excludes graph construction, source verification, and any batching or corpus-shape changes. GLiREL's rate includes units that did not have an eligible pair. [Terminal queue receipts](QUEUE_RECEIPTS.json)

The native Relex path exceeded its allocator allowance while scoring all provisional pairs. The retried code applies the same native flat decoder and retains the same eight endpoints before computing up to 56 directed pairs. Short-case parity covered 24 inputs, with identical selected labels and exact FP16 feature agreement. Eight longest-unit CPU checks completed, and the bounded GPU path finished all four panels. GLiNER logged word truncation on a few long Dolphin inputs; attended subword coverage was not audited. Treat the model outputs as a thresholded, capacity-limited proposal bank. GLiNER/GLiREL used the [core freeze](FREEZE_P7_CORE.json) and Relex the [bounded retry freeze](FREEZE.json).

| Role | Hugging Face checkpoint | Revision | Weight license | Python package |
|---|---|---|---|---|
| gliner | [urchade/gliner_medium-v2.1](https://huggingface.co/urchade/gliner_medium-v2.1/tree/40ec419335d09393f298636f471328b722c6da9e) | `40ec419335d09393f298636f471328b722c6da9e` | Apache-2.0 | GLiNER 0.2.26 |
| glirel | [jackboyla/glirel-large-v0](https://huggingface.co/jackboyla/glirel-large-v0/tree/40a523e12a8432d6da364cf2a195a28755ff04d3) | `40a523e12a8432d6da364cf2a195a28755ff04d3` | CC-BY-NC-SA-4.0 | GLiREL 1.2.1 |
| relex | [knowledgator/gliner-relex-base-v1.0](https://huggingface.co/knowledgator/gliner-relex-base-v1.0/tree/e6a880049a19c5cc222a7a479c32e84b0d8cdd9a) | `e6a880049a19c5cc222a7a479c32e84b0d8cdd9a` | Apache-2.0 | GLiNER 0.2.26 |
| laya | [convaiinnovations/laya-typed-decisions](https://huggingface.co/convaiinnovations/laya-typed-decisions/tree/a4c1ed4979ae6b81cff21b926a801b5b8b4597a3) | `a4c1ed4979ae6b81cff21b926a801b5b8b4597a3` | Apache-2.0 | Laya 0.5.10 |

The GLiREL card lists CC BY-NC-SA 4.0 in its licensing text. All four checkpoints were downloaded and their model-file SHA-256 values are recorded in the freezes. PyTorch 2.12.0.dev20260408+cu128, Transformers 5.12.1 and Faiss 1.12.0 were used. Torch, BLAS and Faiss were configured for four threads. Construction and scoring used zero training tokens.

## P7 CPU diagnostic and adapter qualification

A label-blind smoke selected 24 nonempty source units per corpus by seeded unit-ID hash. It found that GLiREL's collator can leave padded `(-1, -1)` endpoints in its pair tensor. The core freeze masks them before relation selection. After the fix, all three models processed 96/96 smoke units and returned 246 GLiNER spans, 125 GLiREL pairs, and 479 Relex spans and 204 Relex pairs. These counters test executable extraction and span alignment.

During the main-worker backlog, the CPU diagnostic extracted GLiNER spans from the full 5,374-unit MuSiQue panel at four CPU threads and scored the same frozen graph. At 20 unit reads, dense got 105/160 localized obligations (30/80 complete), dense kNN diffusion 106/160 (31/80), latent span diffusion 105/160 (30/80), and exact normalized span matching 119/160 (43/80). On the 47 zero-overlap obligations, the four arms got 11, 10, 11 and 17. Exact matching gained 14 and lost zero localized obligations versus dense. The latent graph's 38,733 different-surface edges out of 41,248 mostly linked related types rather than real aliases. Examples include 1983 and 1989 at cosine .9989, and Mexico and Malabo at .9943. An 80-edge public sample and source checks of ambiguous cases found no verified identity alias in these selected edges. This does not rule out aliases anywhere in the graph. The CPU GPU-overlapped extraction took 660.9 reported seconds and produced 17,768 span vectors. It is a diagnostic elapsed time. The CPU diagnostic stopped after the GLiNER checkpoint to free the timing lock for the main worker. [CPU metrics](p7_cpu_musique_eval80.json) · [CPU freeze](FREEZE_P7_CPU.json)

## P8 result — text medoids fail the promotion rule

Zero-SGD Laya was below the matched sphere arm on every panel at roughly a quarter and half of regions skipped. The nominal .99 split-conformal rule had a finite threshold only on Dolphin. It retained all 181 localized groups and all 92 tasks with **6.16%** region skipping, below the frozen 10% skip target. Target 1.0 always kept all regions. ICICI’s empirical calibration-minimum threshold retained 41/41 at 14.14% skipping, but seven calibration tasks give an order-statistic resolution of 12.5%, and the matched sphere retained the same 41/41 while skipping 31.3% at its own descriptive threshold.

| Panel | About 25% skip, Laya / sphere | About 50% skip, Laya / sphere | Complete tasks at about 50%, Laya / sphere | Nominal .99 Laya recall and region skip | ECE / Brier |
|---|---:|---:|---:|---:|---:|
| MuSiQue | 81/90 / 90/90 | 71/90 / 90/90 | 27/45 / 45/45 | 90/90, 0.00% | 0.138 / 0.042 |
| ICICI | 39/41 / 41/41 | 36/41 / 40/41 | 17/21 / 20/21 | 41/41, 0.00% | 0.295 / 0.101 |
| Dolphin Alex | 175/181 / 181/181 | 156/181 / 179/181 | 75/92 / 91/92 | 181/181, 6.16% | 0.366 / 0.162 |
| Loong paper | 4/7 / 7/7 | 3/7 / 7/7 | 2/5 / 5/5 | 7/7, 0.00% | 0.290 / 0.102 |

| Panel | GPU decisions | Wall decisions/s | Timed batch-call decisions/s | Peak allocated / reserved GB | Truncated inputs |
|---|---:|---:|---:|---:|---:|
| MuSiQue | 7,304 | 55.4 | 110.7 | 2.60 / 2.92 | 0 |
| ICICI | 8,904 | 45.5 | 81.5 | 2.64 / 3.04 | 0 |
| Dolphin Alex | 15,600 | 22.8 | 32.3 | 2.67 / 3.10 | 2,871 |
| Loong paper | 1,512 | 41.6 | 73.1 | 2.67 / 3.10 | 8 |

One main-worker job completed **33,320 decisions** (5,232,747 input tokens) in **1,077.8 s queue wall**, **479.8 s thermally unpaused** and 598.0 s paused. Per-panel wall rates include tokenization, the synchronized forward, pacing and thermal pauses. Timed batch-call rates exclude explicitly timed pacing intervals and can still include guard interference. Inference used batch 24 and an encoder cap of 256 to bound cost. Truncation on Dolphin means this is evidence about that operating point. The separate queue-recorded model run had 0 SGD tokens. At the observed ICICI wall rate, scoring 318 medoids costs roughly 7.0 s per task before exact reopening and 73,948 medoids would take about 27 minutes per task. The latter is a linear extrapolation. Matched-budget sphere ranking can use one vector product per region and a radius term. Subtracting the full-scan top score is a common per-task constant, so only the score-threshold comparison uses that extra scan.

A representative contained an actual localized group alternative for 0/90 MuSiQue, 3/41 ICICI, 3/181 Dolphin and 0/7 Loong obligations on the evaluation sides. The head was usually estimating relevance from a proxy. The test cannot isolate the head from medoid information loss. The annotation-positive region-pair rates are 2.20%, 0.61%, 1.41% and 0.63%. ECE measures calibration against those observed labels, and unlabelled relevant regions remain possible. A connected-component audit over gold source identity leaves only 33 MuSiQue, 3 ICICI and 59 Dolphin fit-only components. Task exchangeability is unqualified even where the formal order statistic exists.

Keep P8 as a text control and use scores only for scheduling in a new qualified comparison. The typed head did not meet the promotion rule. Record per-need unresolved evidence and use scoped score bounds and pinned source reopening for their respective coverage claims. [MuSiQue](p8_musique_eval80.json) · [ICICI](p8_icici_rehearsal.json) · [Dolphin](p8_dolphin_alex.json) · [Loong](p8_loong_paper.json)

## P8 dense reference

| Panel | Localized evidence groups on evaluation tasks | Calibration tasks | Sphere, fixed ~25% region skip | Sphere, fixed ~50% region skip | Sphere, nominal .99 threshold | Localized complete / all-label complete |
|---|---:|---:|---:|---:|---:|---:|
| MuSiQue | 90 | 43 | 90/90 | 90/90 | 90/90, 0% skip | 45/45 / 45/45 |
| ICICI | 41 | 7 | 41/41 | 40/41 | 41/41, 0% skip | 21/21 / 21/21 |
| Dolphin Alex | 181 | 108 | 181/181 | 179/181 | 176/181, 45.2% skip | 89/92 / 89/92 |
| Loong paper | 7 | 1 | 7/7 | 7/7 | 7/7, 0% skip | 5/5 / 0/5 |

This applies the P3 spherical bound on the P7/P8 partition and direct Qwen score. Verify the bound against every exact region maximum. The rankings at fixed region counts are budget diagnostics. The conformal order statistic targets retention of a complete *localized* evidence set per task under exchangeability. The calibration split shares gold sources with 10/45 MuSiQue and 34/92 Dolphin evaluation tasks. ICICI shares 5/21. Small samples in MuSiQue, ICICI and Loong force keep-all at .99. The finite dense Dolphin threshold exceeds the nominal miss target empirically: 3/92 tasks (3.3%) lost five localized groups, versus a 1% target and 1/109 calibration resolution. One finite test can fluctuate. Gold-source overlap independently weakens the exchangeability premise. The informative dense bar is the fixed-budget comparison. At about 25% skipping, the sphere ranking kept all localized labels on four panels. Complete all-label tasks remain 0/5 on Loong.

## P9 design verdict

A joint forward over one small latent atlas is feasible by input shape. At the typed checkpoint's 1,024-position operating cap and a 144-position task/framing reserve, one, two or four soft codes per region fit 880, 440 or 220 regions. The full observed ICICI unit inventory would contain ~73,948 64-unit regions. One global soft-token call at leaf granularity is infeasible at that cap. The [P9 proposal](P9_PROPOSAL.md) specifies a scoped flat trial, native-code controls, staged training estimates, and source-opening and review gates. Zero training was run.


The separate Atlas Reader S0 completed during this work. It verifies the direct ModernBERT input-embedding path beyond the published typed wrapper: exact input-ID/embedding parity, finite scores on 72 tasks, and **8,179 atlas positions + 13 task positions** accepted with a **611.9 ms** warmed median forward and **1.96 GB** peak allocation. At 1,024 atlas positions it recorded 52.1 ms. ICICI rehearsal used 1,275 code positions with a 60.9 ms median forward. These measurements use a small untrained routing head and frozen encoder, so they establish mechanical feasibility only. At the measured 8,192-position backbone ceiling and a 144-position reserve, 8,048 one-code regions fit (~11% of the full 64-unit ICICI region estimate); four codes fit 2,012 regions. Evidence recall, hierarchy coverage and total readout cost remain to be measured. This peer receipt changes the next P9 checkpoint from a duplicate shape test to same-code relevance and cost comparison. [Reader S0](../../reader/PROGRESS.md) · [S0 measurements](../../reader/s0_results.json)
## Peer work used

Consumed the atlas branch through `cbf34a49` and issue #6's latest 15 comments at preparation. The peer transport result requires matched-budget gains and losses, and the low-rank/residual result requires separate evidence and closure. The GLiNER peer audit separates post-threshold vectors from a schema-independent pre-threshold warm readout and documents the extra seam needed to avoid text replay. P7 tests the complementary fixed-schema retrieval question. The peer Laya review distinguishes the 512/1,024-token typed engine from the optional longer reader-backed product. P8 uses the pinned typed engine and P9 proposes a tensor input interface. The review also cites independent calibration failure for the 421M checkpoint in its specialist domain. [Transport](https://github.com/dl1683/Latent-Space-Reasoning/tree/b77b77d82b79892b96185bf83c8950c21d6212af/experiments/atlas_transport_kernel) · [Low-rank control](https://github.com/dl1683/Latent-Space-Reasoning/tree/0531144315e454814b59e932bf767923778520f2/experiments/atlas_lane/probes/low_rank_operator_and_stopping) · [Native ingestion audit](https://github.com/dl1683/Latent-Space-Reasoning/blob/1589d37a2a36112bd3f575d7e743548d75305833/experiments/atlas_lane/GLINER_NATIVE_INGESTION_REVIEW.md) · [Issue #6](https://github.com/dl1683/Latent-Space-Reasoning/issues/6) · [Independent Laya calibration](https://arxiv.org/abs/2609.33843)

The curated Sutra board `42f4aec6` returned no direct GLiNER, Laya, atlas or zero-overlap precedent. The relevant evidence is e618–619 and e661 on exact rows and evidence use, plus F2's 0/18 exact particulars in gist-only memory. A geometry-based routing miss stays unresolved until a source-pinned read or a scoped exclusion establishes otherwise.

### Upstream update during execution

Research-review advanced to `54a9c80c` during the frozen runs. The owner now calls for closed-form weight programming, random-initialized SGD and WSP-initialized SGD side by side for the Atlas Reader. Carry these three arms into the design. Start the WSP alignment with paired (code, pooled input embedding) rows from source-disjoint TRAIN passages. Solve a whitened Procrustes fit or ridge fit in closed form and select ridge strength only on a disjoint training-side validation partition. Separately measure hidden-state similarity to the text-token path on the same held passages, then evaluate evidence recall. A good embedding fit earns no retrieval credit by itself. Compare the native head when its option-marker interface fits the experiment and a shared closed-form ridge/LDA region head trained on TRAIN only. Compare all arms on identical code inputs, source-opening rights and budgets. P9 did not fit any of these arms. A peer is taking the low-level GLiNER cold/warm qualification, so this work leaves that component to them. [Reader WSP addendum](https://github.com/dl1683/Latent-Space-Reasoning/blob/54a9c80c0bd4be2b5c060cef45621d56ed217b5e/experiments/atlas_lane/reader/WSP_ADDENDUM.md) · [Peer coordination](https://github.com/dl1683/Latent-Space-Reasoning/issues/6#issuecomment-7303691451)

The separate P3 BGE-small results are available for Dolphin and MuSiQue. At the 64-unit target and the P3 nominal 99% threshold, the sphere bound skipped **0% of units** on Dolphin Alex (78 regions) and MuSiQue dev500 (73 regions), with no score-bound violations and 100% recorded group retention. The rank-32 bound skipped 0.068% and 0.078% of units, respectively. P3 uses whitened BGE, propagated scores, its own units and splits, and counts unit skipping. Use these as a cost/coverage comparison from a different experiment. The P8 Qwen sphere arm shares the same inputs and regions as Laya and is the matched control. [P3 Dolphin Alex](../ops/results/p3_dolphin-alex_bge-small.json) · [P3 MuSiQue dev500](../ops/results/p3_musique-dev500_bge-small.json)


The peer review at `0d8fb067` adds two controls for the design synthesis. For P7, qualify attended token and source-offset coverage before claiming complete ingestion. A parity test can agree on the same truncated prefix. For P9, process each region and its task copy independently in the comparison arm. Merely masking direct region-to-region attention leaves a path through shared mutable task tokens. Use paired corpus edits that change one role or exception while fixing entities and ordering, and budget opened evidence tokens in addition to openings. The published P1 micro totals favor Nomic or BGE+Qwen rank fusion (507/612 each versus 488/612 BM25 at 100 reads), so the next promotion test needs an equal-budget strong lexical/dense arm as well as the current clean two-arm operator screen. [Reader measurement review](https://github.com/dl1683/Latent-Space-Reasoning/blob/0d8fb067beaa25d4984ca212ef63f3c31a9b9a78/experiments/atlas_lane/READER_DECISION_REVIEW.md) · [Latest peer reply](https://github.com/dl1683/Latent-Space-Reasoning/issues/6#issuecomment-7304090243)

At inspected upstream `3e65bb5b`, the peer binding derivation proves a stronger limitation of P7. With mention adjacency W and membership P, a two-hop unit walk inserts PPᵀ between the transitions. That allows two different mentions in one unit to be joined. Its exact counterexample has identical unit-level adjacency and unit two-hop score 1, with mention-level bound-path counts 0 and 1. Treat P7 as retrieval routing. For binding-specific composition, compare lazy directed endpoint compatibility K(first target, second source) with an equally informed canonical-key join, role swaps and restoration. Separately verify endpoint survival, valid bound paths and exact-read outcomes. The assigned peer is covering that test. [Binding derivation](https://github.com/dl1683/Latent-Space-Reasoning/blob/3b451a7ff01a35965d130960dc32a6a8afb63266/experiments/atlas_lane/derivations/RELATION_BINDING_BEFORE_PROPAGATION.md)

The peer GLiNER bi-edge cache passed 4/4 schema arms at a maximum cold/warm logit error of 2.87e-6 with zero warm text-encoder calls. A separate packed-span prototype passed three synthetic numerical reload checks. Those results justify a cheaper observation-bank control in the next binding test. They do not supply P7 alias, supersession or relation recall. P7 uses schema-conditioned, thresholded span and pair features from different checkpoints. [Native cache pilot](https://github.com/dl1683/Latent-Space-Reasoning/blob/d0e193307b48a74064ab1b781f9ab7e8e74e6f41/experiments/atlas_lane/probes/gliner_native_cache/REPORT.md) · [Packed span bank](https://github.com/dl1683/Latent-Space-Reasoning/tree/cf00d56527f56c9e9abda31cd7d92e73ff3f15a4/experiments/atlas_lane/probes/packed_native_span_bank)
