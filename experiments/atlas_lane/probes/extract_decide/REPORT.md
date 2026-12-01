# D2 atlas probes P7–P9

## Inputs and evidence boundaries

P7 and P8 reuse the development panels built by [P1](../space/PROTOCOL.md) with the shared [bench adapters](../../bench/loaders.py), and pin unit order, vectors, source and model bytes in the [P7 freeze](FREEZE.json) and [P8 freeze](FREEZE_P8.json). Qwen3-Embedding-0.6B last-token cosine is the direct control. Thresholds and decision rules are in [PROTOCOL.md](PROTOCOL.md). The first freeze, recorded in [FREEZE_V1.json](FREEZE_V1.json), was used for the standalone dense P8 reference. It preceded its scores. The P8 freeze adds per-corpus restart switches, public alias audit serialization and the current P9 governance. Initial P7 launches refused at preflight when the separate ops runner changed. The P7 retry freeze omits that unused P8-only dependency. The P7 data, runner and metrics are identical. Recomputed P8 memberships, medoids, score tables and ECE from saved probabilities after the ops edit, matching all four original panels.

| Corpus | Source units | P7 tasks | Localized groups | Zero-overlap groups | Document groups |
|---|---:|---:|---:|---:|---:|
| MuSiQue | 5,374 | 80 | 160 | 47 | 160 |
| ICICI rehearsal | 20,391 | 28 | 50 | 13 | 50 |
| Dolphin Alex | 5,011 | 200 | 393 | 3 | 393 |
| Loong paper | 12,120 | 8 | 9 | 2 | 40 |

MuSiQue P7 uses the 80 historical evaluation rows of the public development panel. P8 splits all 88 available development tasks by task-ID hash, using P8's own calibration and evaluation assignments. Loong has 31 unlocalized groups overall. A localized group counts once when a labelled alternative is found. The zero-overlap stratum tests the subset of localized alternatives with zero content-token intersection. Its denominator measures hard evidence acquisition, irrespective of lexical hits elsewhere in a document.

ICICI Q23–24 supply four localized groups, an original provision and withdrawal notice for each of two circulars. Both groups for a circular are from the same source document. Q26 supplies a separate current-version anchor. The derived supersession inventory has 1,074 unique old-to-new links from 1,015 rows. Seven source ends and zero complete old-to-new pairs appear in the shared rehearsal subset. These recall numbers therefore test finding withdrawal evidence, with cross-document successor linkage still an open test. No supersession metadata entered the extractors.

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

| Panel | Localized evidence groups on evaluation tasks | Calibration tasks | Sphere, fixed ~25% region skip | Sphere, fixed ~50% region skip | Sphere, nominal .99 threshold |
|---|---:|---:|---:|---:|---:|
| MuSiQue | 90 | 43 | 90/90 | 90/90 | 90/90, 0% skip |
| ICICI | 41 | 7 | 41/41 | 40/41 | 41/41, 0% skip |
| Dolphin Alex | 181 | 108 | 181/181 | 179/181 | 176/181, 45.2% skip |
| Loong paper | 7 | 1 | 7/7 | 7/7 | 7/7, 0% skip |

This applies the P3 spherical bound on the P7/P8 partition and direct Qwen score. Verify the bound against every exact region maximum. The rankings at fixed region counts are budget diagnostics. The conformal order statistic targets retention of a complete *localized* evidence set per task under exchangeability. The calibration split shares gold sources with 10/45 MuSiQue and 34/92 Dolphin evaluation tasks. ICICI shares 5/21. Small samples in MuSiQue, ICICI and Loong force keep-all at .99. The only finite dense threshold misses 5 labelled Dolphin groups across 3 tasks. A semantic recall guarantee would require independent task clusters and label completeness.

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
