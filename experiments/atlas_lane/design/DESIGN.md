# Atlas lane · D3 system design

Phase D3 of [DESIGN_PROGRAM.md](../DESIGN_PROGRAM.md). Written 2026-12-01 by the Opus delegate from every derivation, probe report, reader receipt, review, sentinel and peer packet listed in §0. **No experiment was run and nothing was committed in writing this.** Every number cites `file:line` relative to `experiments/atlas_lane/` unless another root is given. D4 adversarial review is the next phase; nothing here is build authority until D5.

---

## Result first

1. **Nothing latent has yet beaten a plain control on a task outcome.** Four latent mechanisms were built and measured, and all four failed against their own controls:
   - **The zero-SGD (WSP) Atlas Reader:** 28/72 against flat dense 38/72 (`reader/FIX_ROUND2.md:4`).
   - **Off-the-shelf extractor latents:** 384–386/612 against dense 385/612 (`reviews/agy_review_20261201T1011Z.md:59-69`).
   - **Low-rank operators:** no gain over operator-off in any space (`probes/ops/REPORT.md:63-68`).
   - **Sound region skipping:** never saves flops (`probes/ops/REPORT.md:78-79`).
2. **One relation result is real, and it is exact identity, not latent semantics.** On MuSiQue, an entity-identity bridge takes complete@20 from 29/80 to 56/80 (+27/−0, `probes/ops/REPORT.md:20-21`).
   - The contextual-vector version (55/80) gets there by reproducing that exact join. 60% of its links are same-key strings.
   - The sentinel confirms a fixed-eligibility same-key mask at 59/80, but rebuilding same-key eligibility gives 54/80; the 59 result also reflects eligibility/normalization. The reported 0/5 semantic-alias rescues remains agy-only (`sentinel/SENTINEL_20261201T1045Z.md:57-71`; `reviews/agy_review_20261201T1011Z.md:33-51`).
   - It does nothing on ICICI or Loong and costs −4 on Dolphin (`probes/ops/REPORT.md:57-61`).
3. **The large measured headroom is NOT in vector fidelity.** It is in:
   - **Multi-step need formation.** Once the next need is known, plain dense finds 96% of MuSiQue misses and 84% of Dolphin misses in its top 20 (`probes/ops/REPORT.md:93-94`).
   - **Document context lost at sentence encoding.** The ICICI withdrawal lines sit at ranks 1,575 and 3,713 while their circular titles sit at ranks 1 and 2 (`probes/space/REPORT.md:10`). P10 late chunking partly improves source-context retrieval at U=100, but loses at U=20 and fixed-token completeness (`probes/envelope/REPORT.md:1-27`).
   - **Authority and standing facts** that no query resembles. The ICICI withdrawal obligations stay at 2/4 and the latest-version obligation at 0/1 in all 14 P7 arms (`reviews/agy_review_20261201T1011Z.md:128`).
4. **The design below commits only to mechanisms with measured value.** It is a source-pinned numerical **observation world** made of:
   - dense unit vectors, with isolated encoding as the baseline and late chunking as an unadopted candidate;
   - an exact typed-key channel;
   - an occurrence bank with a **bound** identity join;
   - a query-blind authority register;
   - per-need declared-frontier coverage;
   - WorldPin revision.

   P10 supports carrying Nomic late chunking forward only as a reach candidate. It raises zero-overlap reach from 6/24 to 18/24 and authority reach from 4/16 to 11/16. The U=100 complete-set point estimate moves from 38/72 to 42/72 (+7/-3), but is not significant (one-sided sign-test p=.17); net gains come from ICICI, while Dolphin and MuSiQue are unchanged. It reverses at U=20 (23 vs 28) and at 2,048 delivered tokens (20 vs 21 overall; 4/24 vs 6/24 ICICI). Keep isolated encoding as default. P10 measures retrieval with context from each source, not a joint-corpus index, relation binding or revision (see sentinel/SENTINEL_20261201T1146Z.md).

   Everything else is a ranked direction with a kill test (§4).
5. **Next discriminating test: qualify the joint corpus index.** Build isolated and late-chunked banks on the same pinned corpus, compare the retrieval and endpoint-binding controls in §4 at matched unit and token budgets, and measure per-need outcomes, complete answers, uncertainty and lifecycle cost. P10's component result is not a joint-index result. Use the fixed E2E harness in §3 as the answer and groundedness layer for this comparison, not as a substitute for the matched controls:
   - **arms:** flat search tools, atlas tools, and no corpus, with the dense-only atlas ablation;
   - **grading:** blind and reference-free, with exact-citation reopening;
   - **revision:** one query-blind revision stream applied before the tasks are released.

   None of these has ever run in this lane (`reviews/agy_review_20261201T1011Z.md:18, 85`; GOAL.md:43-50). From that point on, every mechanism is judged by graded answers and full cost, not by ranker recall alone.
6. **There is an owner decision we cannot make for you (§2.0).** The strongest measured relation is an exact identity channel stored as numbers. Under the strict latent test (Opus v2 §1, `derivations/DERIVE_opus_v2.md:35-46`), exact channels count as "[X] exact subspace", not latent. Unless a latent alias channel beats the exact join on an alias-rich panel (§4, D-4), the honest description is: *a latent dense field plus exact numerical identity, with latent generalization still unproven.*

---

## 0. Evidence consumed

| Source | What it settled |
|---|---|
| `DESIGN_PROGRAM.md:7-13` | Non-negotiables: persistent structure latent; finds (nearly) everything relevant; works with a harness; text-only, arbitrary corpora; reference-free grading |
| `OWNER_IDEAS.md:5-45` | GLiNER-family extractors, Laya decider, the Atlas Reader lead idea, WSP-before-SGD, both arms |
| `derivations/COORDINATOR.md` | Seed Latent Corpus Field: Z, M, T, region bounds, residual stopping (most killed below) |
| `derivations/DERIVE_opus_v2.md` | Operational latent definition (§1, :35-46); exhaustive scoring instead of skipping (:12); channel union, not sum (§3.3); relation laws (§3.2) |
| `derivations/DERIVE_agy_v2.md` | LARC: envelopes, span bank, bitemporal authority coordinates, three-layer coverage contract (§3.4, :254-280), WorldPin revision (§3.5) |
| `derivations/DERIVE_codex.md` | Information limit (:80); occurrence-level bindings; declared-search-exhausted vs evidence-delivered vs open (§3.4); orient/advance/read_exact/status API (§3.5) |
| `derivations/RELATION_BINDING_BEFORE_PROPAGATION.md:17-19` | The PPᵀ binding-collapse algebra and its exact counterexample |
| `derivations/MID_LAYER_RELATION_ATTRIBUTION_REVIEW.md:9-15, 23-25` | ctx3 is latent-key-induced *routing*; persisted key strings; Hs/Hd attribution design |
| `probes/space/REPORT.md` | P1 dense choice, P5 sparse channel, D3 lifecycle criteria (:154-156) |
| `probes/ops/REPORT.md` | P2 relation, layer identity diagnostic, P3 skipping, P4 miss anatomy, P6 covariance |
| `probes/low_rank_operator_and_stopping/REPORT.md` | Compressed operators; residual stopping falsified |
| `probes/extract_decide/REPORT.md` | P7 extractors, P8 Laya medoids, P9 reader shape |
| `probes/gliner_native_cache/REPORT.md`, `probes/packed_native_span_bank/README.md` | Cold/warm span-cache parity; source-free packed bank seam |
| `probes/envelope/REPORT.md` | P10: late chunking improves some U=100 retrieval strata, loses at U=20 and fixed-token completeness; provenance prefixes fail the gate |
| `reader/FIX_ROUND2.md`, `reader/PROGRESS.md` | S0/S1/WSP receipts on SMOKE |
| `reviews/codex_review_20261201T1011Z.md`, `reviews/agy_review_20261201T1011Z.md` | The 10:11Z pair: label coupling, Hs/Hd, WSP fidelity, drift |
| `sentinel/SENTINEL_20261201T0946Z.md`, `sentinel/SENTINEL_20261201T1045Z.md` | Independent recomputation of P7 CPU and ops numbers; confirms the ctx3 same-key mask and rebuild distinction |
| `PEERS.md`, issue #6 through 11:46Z, `research-review` through `f6caf48` | Peer slices joint_corpus_v0/v1, joint_prose_v1, transport kernel, revision backbone, RFC diagnostic and P10 results |
| Sutra `astra/aof2/experiments/f2_hybrid_memory/REPORT.md`, `f3_pretrained_codec/REPORT.md` | Gist loses particulars (0/18); pretrained codecs carry meaning at zero SGD |

**Curated board.** I listed board `42f4aec6`. A search found e619 ("selection of the right evidence is largely solved; using it is not"), which is the same lesson as §3. The board's `bb_synthesis` output was 94.6 KB, so I grep-read it for evidence-use, gist and exact-row entries (e618, e619, e661) and did **not** read it in full. No board entry covers atlas relations or binding.

**Peer findings that changed this design:**
- **The binding counterexample** (3b451a7f) rules out every unit-level multi-hop walk.
- **The low-rank and residual probe** (05311443) kills residual stopping.
- **The micro-vs-complete-set correction:** BM25 leads 488 to 486 on micro totals, while BGE leads 225 to 218 of 314 on complete sets (`PEERS.md:46-47`).
- **The GLiNER native-cache pilot** qualifies a capture seam (`probes/gliner_native_cache/REPORT.md:12-16`).
- **joint_corpus_v0's revision machinery** is the model for §2.7: 24 revised queries after a withdrawal (`PEERS.md:13`).
- **A stale-preview bug in joint_corpus_v1 `atlas_cli.py:38-62`** must not be copied (`reviews/codex_review_20261201T1011Z.md:31`).

---

## 1. Post-mortems: what broke, why, and the direct test of the broken property

Owner rule "failure means go deeper": each kill names the assumption that failed and the measurement of *that property* (not of the end metric). Where the property test already ran, the route is closed for its stated scope. Where it did not, the test is the precondition for any retry.

### 1.1 The WSP Atlas Reader (zero-SGD soft-token reader)

- **Result.**
  - **Joint WSP:** 28/72 complete at 100 opened units, against matched-independent 27/72, flat dense 38/72 and a norm-matched *random* bridge 30/72. All 7 frozen gates failed (`reader/FIX_ROUND2.md:4, 26-36`).
  - **Rescues:** zero needs outside the control union, and 37 needs lost that the union found (`reader/FIX_ROUND2.md:8`).
- **Assumption that broke.** That a closed-form ridge map from one pooled atlas vector (½ centroid + ½ witness) into ModernBERT's input space preserves *which passage* a region contains, so that the encoder's joint attention can reason over region identities.
- **The evidence it broke.** Witness identity is not preserved. On 58/96 sampled regions (24/32 on ICICI), the *wrong* witness's final hidden state is closer to the true text than the true witness's is (`reviews/agy_review_20261201T1011Z.md:133-139`). Median final scored-slot cosine is .8869 for the true witness against .8896 for the wrong one (`reader/FIX_ROUND2.md:9`). The soft slots collapse toward a generic background vector.
- **Compounding confounds** (they are not the root cause, but they make any retry uninterpretable until fixed):
  - **Voronoi mismatch.** TRAIN regions were Voronoi cells seeded in insertion order, so 100% of positives were their own 3-unit seeds. SMOKE regions are 16–342-unit k-means clusters (`reviews/agy_review_20261201T1011Z.md:88-90`).
  - **Too few fit tasks.** 50 usable fit tasks fall short of the 60-task SGD floor (`reader/FIX_ROUND2.md:80`).
  - **Region-lift cap.** The region→unit lift with α=0.05 caps a *perfect* region oracle at 54/72, against the unit oracle's 62/72 (`reviews/agy_review_20261201T1011Z.md:122-123, 127`).
  - **A rank-based causal gate** that can credit a zero-effect model (`reviews/agy_review_20261201T1011Z.md:93`).
- **Deeper reason.** This is the Sutra F2 lesson again: a single pooled gist vector drops the particulars that decide relevance (`PLAN.md:18`). The reader was asked to distinguish regions whose inputs it could not tell apart.
- **Direct test of the property (precondition for any reader retry, including SGD).** Run a **witness-identity discrimination test** before any task scoring:
  - **Setup:** for each sampled region, feed its soft code and compare the hidden state at the scored slot against the text-path hidden states of the true witness and k=7 hard distractors (same region, same type).
  - **Pass:** the true witness ranks first in ≥80% of regions (agy's proposed gate, `reviews/agy_review_20261201T1011Z.md:231`), and beats norm-matched random codes by a clear margin.
  - **Arms:** run it on (a) the current pooled code, (b) multi-slot codes (the top-k witness token embeddings or span vectors per region), and (c) the actual ModernBERT token embeddings of a ≤32-token region excerpt. It costs minutes on the GPU and needs zero SGD.
  - **If (b) and (c) also fail**, the single-pass "whole atlas as soft tokens" reader is the wrong interface. Switch to the iterative reader (score units conditioned on already-opened text, §4 D-1).

### 1.2 Low-rank latent operators and residual stopping

- **Result: low-rank operators.**
  - **No gain.** Across 4 panels × 2 encoders, closed-form L at rank 16, 64 and d never beats operator-off beyond noise. On MuSiQue the range is .637–.644 against off .644 (`probes/ops/REPORT.md:65-68`).
  - **Fit error.** Per-hop relative fit error is .61–.97 and grows with hop (`probes/ops/REPORT.md:69`).
  - **Compressed store:** at rank 16 it loses most recall, .30 against .644 (`probes/ops/REPORT.md:70-72`).
  - **Peer lexical world:** PCA, not an operator-aware basis, carried the compressed coordinates. Better score reconstruction did not mean better coverage (`probes/low_rank_operator_and_stopping/REPORT.md:7-10, 27-38`).
- **Assumption that broke.** That corpus relations are smooth enough to live in a small linear map acting on vectors ("query latent → latent of what is linked to it", `derivations/COORDINATOR.md:23-24`).
- **Why it broke.** Useful relations here are *specific needles*: this entity in that sentence. Their adjacency spectrum is not low-rank in the encoder's coordinates. The binding algebra adds a harder limit: even an exact unit-level operator D=PᵀWP cannot represent which mention is joined. No rotation of D recovers it (`derivations/RELATION_BINDING_BEFORE_PROPAGATION.md:17-19`).
- **Direct test of the property.** Already run: per-hop fit error at each rank, against a full-rank and a random-basis control (`probes/ops/REPORT.md:69-73`). **Closed** for document- and unit-level transition operators. Only *bound, occurrence-level* compatibility remains open (§4 D-4).
- **Residual stopping.**
  - **Assumption:** that "the query residual after projecting out read vectors is small" implies "the relevant evidence has been read".
  - **Broke by construction:** two documents sharing direction e₁ but carrying different particulars give a zero residual after reading one (`probes/low_rank_operator_and_stopping/REPORT.md:48`).
  - **Broke empirically:** at rank 64, 3/59 incomplete stops at τ=.1 and 1/59 even at τ=1e-8, with residual 2.18e-16 and a required source unread (`probes/low_rank_operator_and_stopping/REPORT.md:52-58`). The peer transport kernel left missing links in 126/426 stopped cases (`reviews/codex_review_20261201T1011Z.md:38`).
  - **Property test:** done; the counterexample is exact. **Closed.** The residual survives only as a novelty *ordering* signal (§2.6).

### 1.3 Latent region skipping (P3)

- **Result.**
  - **Sound but useless.** Best-first branch and bound is sound everywhere (0 unsound tasks), but the largest sound skip is 28%, and that costs 2.85× the flops of a full scan. The minimum flop fraction in any sound configuration is .97 (`probes/ops/REPORT.md:75-79`).
  - **The heuristic loses recall.** The centroid heuristic skips 12–97% but drops recall to .60–.69 (`probes/ops/REPORT.md:80-82`).
  - **Calibration does not transfer.** The "100%" fit margin keeps only 82.5% of test groups (`probes/ops/REPORT.md:83`).
  - **Sphere skip.** The sphere bound skipped 0% of units on Dolphin and MuSiQue (`probes/extract_decide/REPORT.md:127`).
- **Assumption that broke.** That region bounds (sphere or subspace) are tight enough in 384–1,024 dimensions to exclude most of the corpus (`derivations/COORDINATOR.md:25-27`).
- **Why.** Concentration of measure. Within-region dispersion is comparable to the gap between relevant and irrelevant scores, so the bound slack exceeds the score margin. Bound evaluation then costs more than the dot products it saves.
- **Direct test of the property.** Already run as flop and skip fractions with soundness checks. **Closed for compute saving.** It is not needed anyway: at ≤3M units an exhaustive int8 scan is a few milliseconds of GPU traffic (`derivations/DERIVE_opus_v2.md:12`; `derivations/DERIVE_codex.md` §4 query row, 2.8–8.5 ms floor at 2.2M rows). Regions remain only as an *overview* and as the reader's input unit, never as the skip mechanism.

### 1.4 Off-the-shelf last-layer extractor latents (P7)

- **Result.**
  - **Latent arms tie dense.** Every latent arm (GLiNER spans, GLiREL pairs, Relex spans, pairs and joint) lands at 384–386/612 localized, against dense 385/612. At 20 reads on MuSiQue they sit at 105/160, equal to dense (`reviews/agy_review_20261201T1011Z.md:59-69`; `probes/extract_decide/REPORT.md:28-43`).
  - **False links.** 89.8–98.6% of latent edges link different surfaces, mostly different facts of the same type, such as "1983 ↔ 1989" at cosine .9989 and "Mexico ↔ Malabo" at .9943 (`probes/extract_decide/REPORT.md:47, 74`).
- **Assumption that broke.** That an extractor's output span or pair embedding encodes *which entity* it is, so that cosine is an identity test.
- **Why.** These embeddings are trained to classify *type* (person, date, place). At the last layer, type dominates identity. The ops layer diagnostic measures exactly this on BGE: at layer 12, the median cosine to same-key neighbours (.71) is *below* the 90th-percentile cosine to different-key neighbours (.86). At layer 3 it is .88 against .73 (`probes/ops/REPORT.md:41-53`).
- **Separate code defect.** `pairs_exact` matched whole (h, r, t) triples instead of composing t₁=h₂, and latent search truncated at 24 before same-document filtering (`reviews/agy_review_20261201T1011Z.md:155`). The P7 "pairs" arms therefore never tested relation composition.
- **Direct test of the property.** The label-free **identity separation diagnostic**, run on any span source before any graph is built: per layer, the median same-identity cosine against the 90th-percentile different-identity cosine, plus the share of top-k neighbours that are the same identity. It is cheap, needs no labels, and would have killed P7's latent arms before they spent 1.30 GPU-h (`reviews/agy_review_20261201T1011Z.md:16`). The admission rule for a span source is that its separation margin is >0 at the operating threshold. Run it on GLiNER mid-layer states before re-proposing GLiNER latents.
- **Cost lesson.** Exact GLiNER spans did help on Qwen dense (119 against 105/160), but only *tie* flat Nomic (118/160) and trail the 0.1-second regex key (130/160) (`sentinel/SENTINEL_20261201T0946Z.md:55-64`). They would cost 28.3 h on full ICICI (`probes/extract_decide/REPORT.md:53`). A model extractor must beat the regex proposer per hour spent, and so far it does not.

### 1.5 The ops relation gain (ctx3): same-key matching

- **Claim under test.** The contextual layer-3 span relation keeps 96% of the explicit key graph's gain: 55/80 against 56/80, with all shuffles at 27–30 (`probes/ops/REPORT.md:20-31`). The sentinel recomputed these numbers exactly (`sentinel/SENTINEL_20261201T0946Z.md:66-75`).
- **What broke.**
  - **Same-key links.** 60.0% (42,594/70,942) of ctx3's links connect identical `KEY_RE` strings.
  - **Same-key attribution.** Masking all 28,348 different-key edges with original eligibility gives 59/80; rebuilding eligibility from same-key edges gives 54/80, and different-key edges alone give 35/80. The 10:45Z sentinel recomputed all three. The mask/rebuild gap means 59/80 is not an edge-scoring-only effect (`sentinel/SENTINEL_20261201T1045Z.md:57-71`).
  - **Semantic rescues remain unverified.** Agy reports that 4 of 5 ctx3-only rescues already had the exact-key bridge and the fifth is "bohol province ↔ bohol island", sharing the literal "bohol"; the sentinel did not independently audit that alias classification (`reviews/agy_review_20261201T1011Z.md:28-51`).
  - **The gain is one hop.** The headline arms select decay=0 (`reviews/codex_review_20261201T1011Z.md:25`).
  - **Label coupling.** The labels reward literal hop-answer mentions, which is exactly what a key join links (`reviews/codex_review_20261201T1011Z.md:19`).
  - **"No strings are kept" was false** of the persisted artifact (`derivations/MID_LAYER_RELATION_ATTRIBUTION_REVIEW.md:24`).
  - **Status:** the Hs/Hd and same-key mask/rebuild counts have been independently recomputed. Do not repeat that attribution check; the open question is latent value on an independently identified alias-rich panel.
- **Assumption that broke.** That contextual similarity between entity mentions supplies *alias and semantic* bridges beyond surface identity.
- **What survives.** Cross-document bridging by entity identity is a real, large effect on multi-hop tasks (+27/−0, p=1.5e-8, `probes/ops/REPORT.md:21`). It survives the binding shuffle, which falls to 29/80 (`probes/ops/REPORT.md:22`). What it buys is *identity*, not semantics. On direct-lookup persona tasks it is mildly harmful: −4 on Dolphin Alex (`probes/ops/REPORT.md:59`).
- **Direct test of the property (two parts).**
  1. **An alias-rich panel**, which is the only place a latent identity channel *could* earn its keep. Use pairs where the same entity appears under different surface forms (abbreviations, transliterations, "the Bank" ↔ "RBI", surname-only references). Build the gold identities independently, before scoring. Compare the exact join against the bound latent compatibility (§4 D-4) at equal budget. MuSiQue literal-proxy labels cannot answer this question, because they reward exactly the surface match.

### 1.6 Other closed routes, kept so they are not repeated

| Route | Measured result | Broken assumption | Status |
|---|---|---|---|
| Offline pooled LM head keys (pre-RoPE, +128) | 54 and 35 of 612 localized at 100 reads; BGE+keys RRF falls to 416, against BGE's 486 (`probes/space/REPORT.md:9`) | Retrieval-head geometry survives isolated offline pooling | Closed for isolated encoding. The in-context 10/10 diagnostic differs in input (`probes/space/REPORT.md:9`) |
| Generic LM pooling (Qwen3 last/mean), SONAR as retriever | Qwen3-0.6B last 20.6% localized@100 on MuSiQue; SONAR 52.5% (`probes/space/REPORT.md:23-27`) | Any good LM or codec is a good retrieval space | Closed. SONAR stays a *codec* (Sutra F3), not a retriever |
| Laya on text medoids (P8) | Below the matched sphere ranking on every panel; a medoid contained a gold alternative for 0/90 MuSiQue obligations (`probes/extract_decide/REPORT.md:78-96`) | A medoid represents its region | Closed; the same gist failure as §1.1 |
| Whitening as a default metric M | At a 5% region budget, plain cosine finds 124/137 localized obligations against whitened 108/137 (`reader/PROGRESS.md:47`) | Corpus whitening raises distinctive-content recall | Not adopted. Kept as a read-cost control only |
| Unit-level multi-hop walk (P7, ops decay>0) | Exact counterexample (`derivations/RELATION_BINDING_BEFORE_PROPAGATION.md:19`); decay>0 never selected (`reviews/agy_review_20261201T1011Z.md:52`) | Units are valid intermediate states | Closed; multi-hop only through bound occurrences |

---

## 2. The design: Atlas Observation World (AOW v1)

### 2.0 What "latent" means here, and the honest boundary

The design adopts Opus v2's operational definition (`derivations/DERIVE_opus_v2.md:35-46`). A persistent component is **latent** if and only if:
1. it is numeric state in, or acting on, the query encoder's space;
2. it is used algebraically;
3. it generalizes to inputs not enumerated at build;
4. its ablation costs recall that the other channels do not recover.

Components that are numeric and exact but fail condition 3 are labelled **[X] exact channel**. Bytes, locators and digests are labelled **[S] scaffolding**. Every claim reports which class carried it.

**Status of each class against the evidence.** Only the dense unit field is latent in the strict sense, and its value is measured (P1, S1). The *useful relation* is currently [X]: the exact identity join (§1.5). The owner's non-negotiable 1 is met in form, because all persistent state is numeric and there is no symbolic graph or text table on the query path. It is **not yet met in substance**: no measured latent operator beyond the dense field earns condition 4. This document does not hide that. Direction D-4 (§4) is the test that can change it, and the owner should know the default outcome if it fails.

### 2.1 Ingestion (query-blind)

1. **Pin the source.** Content-address every source byte (WorldPin; `derivations/DERIVE_agy_v2.md` §3.5; `docs/LATENT_WORLD_SYSTEM_DESIGN.md` §3.5). [S]
2. **Segment** into sentence or turn units with half-open byte spans: one turn per unit for chat logs, sentences for prose. This matches the P1/S1 panels (`probes/space/REPORT.md:145-148`). Record every byte range consumed. A parser failure falls back to byte windows with an explicit `unsupported` flag (`derivations/DERIVE_codex.md` §3.2).
3. **Contextual encoding candidate.** Keep isolated unit encoding as the v1 baseline. P10's Nomic late arm is a need-reach signal, not a demonstrated completeness lift: at U=100 it reaches 18/24 zero-overlap needs vs 6/24 and 11/16 authority needs vs 4/16, but complete tasks are 42/72 vs 38/72 (+7/-3; one-sided sign p=.17), all net gain from ICICI, with Dolphin and MuSiQue unchanged; it falls at U=20 (23 vs 28) and 2,048 tokens (20 vs 21 overall; ICICI 4/24 vs 6/24). Keep isolated default. Provenance-prefix arms did not pass their frozen gate. P10 provides within-source retrieval only, not evidence of a better joint atlas, cross-unit relations or answer quality. D-2 treats late pooling as an ablation (sentinel/SENTINEL_20261201T1146Z.md).
4. **Dense channel.** Encode every unit in one pass and store it as int8 with per-row scale.
   - *Default encoder:* BGE-small. It costs 3,513 units/s on the ICICI slice, about 22 min and 3.63 GB FP16 for the full 4.73M-unit ICICI snapshot (`probes/space/REPORT.md:3`).
   - *Development comparator:* Nomic, the stronger flat channel. It reaches 507/612 localized@100 against BGE's 486, but costs 5.97 h on full ICICI (`probes/space/REPORT.md:7, 108`).
   - *Choice:* settled by the end-to-end run (§3), not by recall alone.
5. **Exact typed-key channel [X].** Extract entity, number, ID, date and rare-term keys and hash them into 2¹⁸–2²⁰ binary coordinates.
   - *Measured:* hashing preserved 289/289 gold pairs that had a key, at 0.0147% collision FPR (`probes/space/REPORT.md:126`), about 64.5 MB for full ICICI (`probes/space/REPORT.md:130`).
   - *Proposer:* the regex proposer stays, labelled scaffolding. It currently beats the model extractors per hour (§1.4).
6. **Occurrence bank.** One row per *mention occurrence*, never pooled across occurrences in a unit. This fixes the pooling defect at `derivations/MID_LAYER_RELATION_ATTRIBUTION_REVIEW.md:23`. Each row holds:
   - unit ID;
   - occurrence ID;
   - byte span;
   - the hashed key [X];
   - the layer-3 contextual span state [latent candidate]. Layer 3 is the best identity-separating layer measured (`probes/ops/REPORT.md:47`).
   - *Coverage checks:* store per-occurrence attended-token coverage and refuse rows truncated by the encoder (`reviews/codex_review_20261201T1011Z.md:33`). The debug key-string table lives in a separate evaluation-only artifact (`derivations/MID_LAYER_RELATION_ATTRIBUTION_REVIEW.md:24`).
7. **Authority and standing register (query-blind, small).** For each document, detect status, withdrawal, supersession, effective-date and edition lines, plus corpus-level standing rules such as a persona's standing instructions. Store per document:
   - (doc handle, effective interval, observed time, authority status ∈ {active, superseded, withdrawn, unknown}, a successor handle where stated);
   - source availability at the current pin, separately from the authority status and selection;
   - the dense vectors of the deciding lines.
   - *Purpose:* it attaches to any retrieved document regardless of query similarity.
   - *Status:* untested (§4 D-3). Detection starts as the pattern rules on status lines, labelled scaffolding, and the dense vector of each status line is the latent part.
   - *Motivation:* ICICI withdrawal 2/4, latest 0/1 in all P7 arms; the Dolphin standing-signature fact 0/3 at P1, later dropped from labels (`reviews/agy_review_20261201T1011Z.md:77, 128`).
8. **Overview regions.** Spherical k-means on the dense channel, one tier at SMOKE scale. Each region stores its centroid, size, date span and dispersion. They are for the harness overview and the reader's input unit only, never for skipping (§1.3).

Not ingested in v1: low-rank operators, residual bases, region bounds, model-extracted relation pairs, head keys, or any all-pairs tensor. The all-pairs alternative costs 461 GB at 2,048 words (`derivations/RELATION_BINDING_BEFORE_PROPAGATION.md:25`).

### 2.2 The persistent state

| Object | Class | Size basis | Measured value |
|---|---|---|---|
| Dense unit field Z (int8) | latent | 384 B/unit for BGE; ~1.8 GB for 4.73M units (half the FP16 figure in `probes/space/REPORT.md:3`) | Yes: P1, S1 |
| Exact typed-key coordinates X | [X] | ~64.5 MB full ICICI (`probes/space/REPORT.md:130`) | Yes: P5 recall; key join +27/−0 on MuSiQue |
| Occurrence bank (span state + key + locator) | latent candidate + [X] | MuSiQue v4 dev cache 99.2 MB for 23,827 FP32 rows (`reviews/codex_review_20261201T1011Z.md:42`); int8 would be ~¼ | Exact part yes; latent part **unproven** (§1.5) |
| Authority register | [X] dates and status + latent status-line vectors | Per document, small | Untested (D-3) |
| Overview regions | latent summary | K × d | Overview only |
| WorldPin manifest, archive, locators, digests | [S] | ICICI bytes ~0.26 GB (`derivations/DERIVE_codex.md` §4) | Required for exact readout |

### 2.3 Operators (only measured ones, or ones with a precise next test)

1. **Exhaustive channel scoring.** For each need vector q: s_dense = Z·q, plus an exact key match s_key from X. No skipping. Each channel keeps its own ranked list.
2. **Channel union with attribution, not a weighted sum.** Opus v2 §3.3 argues that a sum dilutes single-channel hits. The measured comparison on SMOKE:
   - **Controls** (`reader/FIX_ROUND2.md:12-21`): within 2,048 tokens RRF reaches 24/72 and flat dense 21/72. At U=100, flat dense reaches 38/72 and the union 33/72.
   - **Rule:** the design carries both arms into §3 and lets graded answers choose. Separate rows are always reported (`PEERS.md:47`).
3. **One-step bound identity routing [X].** From the top-m seed units' *occurrences*, follow exact key identity to other occurrences in other documents, and score their units by seed score × an IDF weight on the key. Composition is per occurrence. It never passes through unit membership, so the PPᵀ path is impossible by construction (`derivations/RELATION_BINDING_BEFORE_PROPAGATION.md:17`).
   - *Measured:* the unit-level version gives +27/−0 on MuSiQue and −4 on Dolphin (`probes/ops/REPORT.md:21, 59`).
   - *Activation:* the harness switches it on per need, as a `bridge` request (§2.8), rather than globally. Its Dolphin harm shows that it should not fire on direct lookups.
   - *Open:* whether the occurrence-bound version keeps the unit version's MuSiQue gain is not yet measured. It is ops3's assigned binding test (`probes/ops/REPORT.md:160-164`), and is the first item of D-4.
4. **Bound latent compatibility K(t₁, h₂) [latent candidate, gated].** It replaces exact identity with a compatibility kernel on layer-3 occurrence states for alias candidates, and keeps the exact join as the control. Its admission requires both of:
   - an identity separation margin >0 at threshold (§1.4);
   - verified alias rescues on the alias-rich panel that the exact join misses (§1.5).

   Until then it is not on the query path.
5. **Authority attachment.** Any unit returned from document d carries d's register entry: status, successor and effective interval. A withdrawn or superseded document *adds* its successor and the withdrawal line to the candidate list, as an obligation, regardless of similarity. Untested (D-3).
6. **Iterative need conditioning (harness-driven).** After the harness reads units, it states the next need, for example "who founded X", once X is known. The atlas scores that need as a new q. The atlas also offers a latent bridge suggestion: the occurrences in read units that have exact-identity links into unread documents. P4's N_any (oracle need text) bounds the attainable value at 96% and 84% of misses (`probes/ops/REPORT.md:93-94`). The realizable fraction is D-1.

Operators explicitly excluded: T^k propagation over units; low-rank T; region-bound pruning; the residual stopping rule; and the soft-token reader in its WSP form (§1.1).

### 2.4 Query computation

For each task the harness calls `orient` with the task text and optional need statements. Each need is encoded **separately** and never averaged (peer transport kernel, `../atlas_transport_kernel/README.md`). Per need:
1. Score every channel exhaustively.
2. Apply authority attachment to every candidate document.
3. If the need is flagged `bridge`, run the bound identity routing from that need's top-m seeds.
4. Merge into one ordered list per need. Each item carries its channel attribution (dense, key, bridge, authority) and an opaque handle.
5. Return handles only. No corpus text appears before `read_exact`.

The pre-read computation must give identical handles and scores with the archive, title and path lookups, and external retrievers disabled (`derivations/DERIVE_codex.md` §3.5). That is the latent-ablation receipt the hard requirement asks for (`PLAN.md:53`).

### 2.5 Coverage (honest, per need)

The design adopts the three-way separation in Codex §3.4 and agy v2 §3.4 (`derivations/DERIVE_agy_v2.md:254-280`). For each need, `status` reports:
- **Frontier accounting:** the count of unread candidates above each channel's declared threshold; unread authority obligations (successors, withdrawal lines); unread bridge targets; and units flagged `unsupported` or truncated. When all are zero: `DECLARED_FRONTIER_EXHAUSTED(pin, thresholds)`. This is never "complete".
- **Calibration status:** `UNCALIBRATED` by default. Conformal thresholds are reported only if the calibration n meets the order-statistic floor *and* the calibration tasks are source-disjoint from use. The P8 split shared gold sources with 10/45 MuSiQue and 34/92 Dolphin evaluation tasks, so its thresholds stay developmental (`probes/extract_decide/REPORT.md:109`).
- **Need status:** `supported` (an exact read of a pinned span closes it), `contradicted`, `stale`, `unresolved`. Only exact reads close a need (`probes/space/REPORT.md:156`). A weak route never certifies absence.
- **Not used for stopping:** the residual norm and region exhaustion (§1.2, §1.3). The residual is allowed as a diversity order within a need.

### 2.6 Revision and withdrawal

This copies joint_corpus_v0's proven pattern: a hypothetical withdrawal revised 24 queries (`PEERS.md:13`), and joint_prose_v1 revised 53 with every revised output correct (`PEERS.md:20`). The operations follow the agy v2 §3.5 WorldPin discipline and the end-to-end backbone (`derivations/FIRST_END_TO_END_REVISION_BACKBONE.md`):
- **Add or edit a source** creates a child pin. For a joint-context observation bank, any source revision invalidates the joint bank S and dependent relation state R: rebuild them together and publish one new generation. Do not append only the edited document when other rows or fitted corpus coordinates can depend on the changed source. An incremental update is admissible only for a separately specified independent encoding whose untouched-row invariance is verified.
- **Publish with an expected-parent check.** Stage and verify candidate S, R, locators and source hashes, then publish only if the head still matches the expected parent. A stale writer is rejected; immutable prior generations remain readable. Do not use an unconditional CURRENT replacement.
- **Remove source availability** by changing the live bit in the new pin; rows touching that source are unavailable in the current view, and the old pin remains reproducible. This does not change authority selection or reinstate an older rule. If the selected current authority's evidence is unavailable, report unresolved/abstain. Recompute authority only from an explicit, source-supported authority update, not from the set of surviving files.
- **Supersede or roll back authority** as a separate explicit policy event, pinned to its evidence. A supersession records the new source and the prior source's authority status; a policy rollback is not implied by source removal. A historical request may use historical bytes only when that exact pinned source remains available.
- **Restore source availability** only through a newly verified publication. Restoration makes bytes available under a new pin; it does not silently select an obsolete edition or undo a policy change.
- **Fixed-source relation maintenance** may update R while S stays immutable, but the candidate relation must be validated against pinned witnesses and published through the same expected-parent check.
- **Metric statistics** use the exact covariance update and downdate (relative error 7.6e-9, `probes/ops/REPORT.md:105`). This only matters if a metric is ever adopted; no metric is adopted in v1.
- **Readout must verify the pin, revision, content digest and offsets** before showing any text. The stale-preview bug in `joint_corpus_v1/atlas_cli.py:38-62` returned replacement text for an old pointer (`reviews/codex_review_20261201T1011Z.md:31`). That is a correctness requirement, not polish.

### 2.7 Harness interface

There are four calls (Codex §3.5) plus one overview. They are exposed through the repository's existing MCP surface (`experiments/latent_mcp.py`), so that any agent can use them.

| Call | Inputs | Returns |
|---|---|---|
| `atlas_overview(pin, depth)` | — | Regions: size, date span, dominant document types (numeric summaries rendered as counts). Never generated text |
| `atlas_orient(task, pin, budget, needs?, bridge?)` | Task text, optional needs and bridge flags | Session; per-need ranked handles with channel attribution; authority alerts; per-need status |
| `atlas_advance(session, read_handles, needs_delta?)` | What was read and the new needs | Next handles; bridge suggestions from read occurrences; updated status |
| `atlas_read_exact(pin, handles, byte_budget)` [S] | Handles | Verified bytes plus envelope plus digest. **The only corpus-text path** |
| `atlas_status(session)` | — | Per-need frontier accounting, calibration status, unresolved needs, work receipt |

Every call charges a work receipt: rows scanned, GPU and CPU ms, handles returned and bytes delivered.

### 2.8 Scaffolding, declared

These parts are **not** part of the latent claim:
- the source archive, locators and digests;
- the WorldPin manifest;
- the regex key proposer and the status-line detector rules;
- the evaluation-only key-string table;
- the MCP wrappers;
- the harness's own reasoning.

Any result that disappears when the [X] channels are removed is reported as an [X] result.

### 2.9 Costs

| Item | Measured or derived | Source |
|---|---|---|
| Dense encode, BGE-small | 3,513 units/s; ~22 min for 4.73M ICICI units; 0.34 GB peak allocated | `probes/space/REPORT.md:3, 106` |
| Dense encode, Nomic (comparator) | ~220 units/s on ICICI; 5.97 h full ICICI | `probes/space/REPORT.md:108` |
| Sparse key pass | ~103 s full ICICI at the slice rate; 64.5 MB | `probes/space/REPORT.md:130` |
| GLiNER extraction (not in v1) | 28.3 h full ICICI; GLiNER + GLiREL 57.5 h | `probes/extract_decide/REPORT.md:53, 57` |
| Query scan | Traffic floor 2.8–8.5 ms per 384-d int8 view at 2.2M rows (derived, not measured) | `derivations/DERIVE_codex.md` §4 |
| Reader forward (if revived) | 8,179 atlas tokens in 611.9 ms; 1,024 tokens in 52.1 ms | `reader/PROGRESS.md:15-21` |
| Lane GPU training spent | 0.0 GPU-h of 4 | `reader/FIX_ROUND2.md:4`; `DESIGN_PROGRAM.md:51` |

At SMOKE scale (5,011 / 5,374 / 20,391 units, `reader/PROGRESS.md:27-29`) the whole world is built in minutes from the cached encodings. Full-ICICI-scale numbers are projections and must be re-measured before any scale claim. That includes the key fan-out recheck asked for at `probes/space/REPORT.md:130`.

---

## 3. The end-to-end loop: the next build step

**Why now.**
- **The proxy has stopped discriminating.** Every probe stops at unit-open recall (`reviews/agy_review_20261201T1011Z.md:85`), and the lane's measurement apparatus has run ahead of the artifact: the reader stack alone is ~2,000 lines around a linear adapter (`reviews/agy_review_20261201T1011Z.md:198`).
- **The goal demands this loop.** GOAL.md:43-50 names it: freeze a changing corpus, keep tasks hidden from maintenance, grade later answers, ablate the contribution, and run memory-omitted and strong text-agent controls.
- **Recall does not equal answers.** The Sutra board's lesson e619 is that selection is not use. A +3 unit-recall gain may change no answer, and an authority attachment that adds zero recall at 20 could change many.

**E2E-0: the smallest run that can fail.** It adds no new mechanism; it is plumbing plus grading.

| Element | Specification |
|---|---|
| Tasks | The 72 SMOKE tasks (24 Dolphin Alex, 24 MuSiQue, 24 ICICI) with Round 2 adjudicated OR-of-sufficient-sets labels and 261 source-verified spans (`reader/FIX_ROUND2.md:10`). **Restore** the Dolphin alex/057 standing-signature need dropped in Round 2 (`reviews/agy_review_20261201T1011Z.md:77`), as an explicit label amendment before freezing |
| Worlds | Built once per corpus from the cached encodings: dense BGE (with Nomic as a second build), key channel, occurrence bank with exact identity, overview regions. No late-chunked candidate bank or authority register in the isolated baseline; D-2/D-3 are deltas measured *on this loop* |
| Harness | One fixed cheap agent, identical across arms: same model, system prompt, ≤12 tool calls, ≤6,000 opened evidence tokens per task, temperature 0. It answers with citations to handles |
| Arm A, text search | Tools: BM25 search, dense search and `read_exact` over the same units and budget (the strong text-agent control, GOAL.md:46-49) |
| Arm B, atlas | Tools: `atlas_overview`, `orient`, `advance`, `read_exact`, `status` (§2.7) |
| Arm C, no corpus | The same agent with no tools (memory-omitted floor, GOAL.md:47) |
| Arm B−X | Arm B with the [X] channels removed: dense only, through the same tools. This is the latent ablation (`PLAN.md:53`) |
| Query-blind revision | Before any task is released, a maintenance pass applies a frozen revision stream. It contains 12 edits: 6 ICICI circular withdrawals or supersessions modelled on Q23/Q24/Q26, 3 Dolphin standing-fact updates and 3 unrelated distractor edits. Maintenance sees only the corpus and edits. Then 12 held tasks whose correct answer depends on an edit are released. They are written and labelled before maintenance runs, kept sealed from the maintainer and drawn from development sources only |
| Causal check | For the 12 revision tasks, re-run arm B at the same pin with the maintenance contribution removed, then restored. The answer must follow the active revision while the old pin stays reproducible (`probes/space/REPORT.md:156`) |
| Grading | (1) **Reference-free, blind, partial credit:** `astra/tools/grade.sh` (moonshot-sutra; OpenCode first, Haiku second opinion) on usefulness, correctness and coherence, with arm identity hidden and 3 passes. (2) **Groundedness:** every citation reopened against pinned bytes; an uncited or mismatched claim is a groundedness failure. (3) **Evidence delivery:** complete adjudicated need sets delivered, as a secondary diagnostic only. (4) Unresolved needs stated correctly count as credit, not failure |
| Costs | Agent input and output tokens, tool calls, wall time, GPU and CPU seconds for build, maintenance and query. **Output tokens reported separately** (the owner's bonus metric, `PLAN.md:13`) |
| Checkpoints | **Feasibility:** all 72 × 4 arm-runs complete, and 100% of citations reopen to their pinned bytes; otherwise stop and fix. **Smoke:** arm B ≥ arm A on mean graded correctness, with no loss on groundedness, or a ≥25% reduction in agent tokens at equal graded correctness. **Revision:** arm B answers ≥10/12 revision tasks correctly, and removal flips them as predicted |
| Kill | If arm B ≤ arm A on graded answers *and* on cost at the smoke checkpoint, the atlas adds nothing a search tool does not. Report this plainly. The next cycle then targets the failure class the loop exposes, not more recall tuning |
| Size | ~300 agent runs plus ~900 grading passes on a cheap model; build is minutes on cached encodings; zero training |
| Distance from claim | 0: the artifact in use |

**What E2E-0 can and cannot show.** It can show whether the atlas tools change graded answers and cost at equal budget, and whether revision propagates causally. It cannot show corpus-scale behaviour, independent-world generalization (SMOKE is a development panel), or latent-specific value beyond arm B−X. Freeze its protocol (FREEZE.json, sha256) before the scored run, under the program's evaluation policy (`DESIGN_PROGRAM.md:52-56`).

---

## 4. Live directions, ranked by expected value, each with a kill test

**How each direction is judged.** Every one is run as a **delta on the E2E-0 loop** (graded answers, groundedness, cost) *and* as its own mechanism-level property test. The mechanism test runs first, because it is cheap and diagnostic. For the current joint-index question, keep BM25, dense, deduplicated union, RRF, exact-key graph, unbound unit walk and bound endpoint composition as separate rows at the same opened-token budgets. Preserve endpoint identity through both transitions; report per-need evidence gains/losses, complete answers, source pins, removal/restoration and full construction, maintenance and query cost. P10's ranking change alone is not an index or relation result.

**D-2 encoder/map pin.** Build isolated and P10 late-pooled banks over the same pinned unit roster using the Nomic Embed Text v1.5 model snapshot, weights and remote-code revision frozen in `probes/envelope/FREEZE.json`. Hold its native `search_document:` and `search_query:` prefixes, normalization, and per-need query embeddings fixed across both banks. Fit a distinct source-only PCA map per bank; exclude queries, labels and task IDs from fitting, and record each map digest and fit roster. For each bank, score raw dense, full-rank centered, rank-128 centered, and rank-128 projected-native. The full-rank centered arm isolates the ranking change caused by centering; projected-native uses the source-centered rank-128 codes with an uncentered query projection, so the rank comparison does not add query centering. At full rank projected-native equals raw dense in exact arithmetic. Keep stable ranks and report fp32 score results separately from deployed-code quantization. Never cross-apply maps or use the Qwen-fitted `joint_corpus_v1` map on Nomic vectors; comparing late Nomic against isolated BGE would confound the pooling effect with encoder choice.

| Rank | Direction | Why this EV | Property test first | Kill test |
|---|---|---|---|---|
| **D-1** | **Multi-step need formation**: open, condition, re-query; harness-stated needs plus atlas bridge suggestions | Largest measured headroom. With an oracle next need, dense top-20 holds 96% of MuSiQue misses and 84% of Dolphin Alex misses (`probes/ops/REPORT.md:93-94`). Costs nothing to build. It also tests GOAL's "infer evidence needs" capability directly | Replace the oracle need text with harness-formed needs (arm B, with `advance` after hop 1) on the P4 miss sets. Measure the share of N_any-recoverable misses recovered at matched reads | Harness-formed needs recover <50% of N_any-recoverable misses, **or** add no graded-answer gain on multi-hop tasks against single-shot arm B at equal tokens |
| **D-2** | **Joint-index late-chunked unit bank** | Corrected P10 says Nomic late improves need reach (zero-overlap 18/24 vs 6/24; ICICI authority 11/16 vs 4/16), but the U=100 complete-set point estimate 42/72 vs 38/72 (+7/-3) is not significant (one-sided sign p=.17), with net gains confined to ICICI and no Dolphin/MuSiQue change. It loses at U=20 (23 vs 28) and 2,048 tokens (20 vs 21 overall; ICICI 4 vs 6). Keep isolated as default. P10 tests within-source retrieval, not a joint atlas or relations; provenance-prefix arms fail the frozen gate | Rebuild the same pinned corpus atlas from the paired Nomic banks specified above. At existing matched U=20/100 and fixed-token budgets, compare need reach, complete verified evidence and graded answers separately for raw dense, full-rank centered, rank-128 centered and rank-128 projected-native, with BM25, deduplicated union and RRF separate; report paired uncertainty, stable ranks and full lifecycle cost. Reuse or coordinate with the assigned ops3 bound-endpoint pilot for the isolated bank, and add only the late-bank delta if it changes the representation. Do not repeat that pilot. The joint comparison must include exact-key graph, unbound unit walk, exact bound join and two bound latent endpoint transitions, using matched observations, opened-token budgets and source pins; grade final answers too | Keep isolated unless the paired joint-index run improves complete verified evidence and graded answers over isolated and matched controls at equal budgets, including fixed tokens, while preserving bound endpoint identity and improving multi-hop outcomes over exact join. Need-reach gain alone is insufficient; any component-only recall gain remains a component result |
| **D-3** | **Standing-fact and authority register** | Targets misses no similarity method can fix: withdrawal 2/4 and latest 0/1 across all P7 arms, and standing-rule facts with zero overlap to routine queries (`reviews/agy_review_20261201T1011Z.md:128`). It is also the natural home of query-blind maintenance and the E2E-0 revision stream | Measure the precision and recall of the query-blind detector on the ICICI status and edition lines in the adjudicated labels. Check that attachment delivers the withdrawal line and successor whenever the base document is read | Detector recall on adjudicated status lines is <80%, **or** the revision tasks in E2E-0 show no graded gain from attachment against arm B without it. *Denominator warning:* ICICI has only 4 withdrawal obligations natively (`probes/extract_decide/REPORT.md:22`); the 12 planted revision tasks are needed for any signal |
| **D-4** | **Binding-aware relation**: occurrence-level exact join first, then latent K(t₁,h₂) for aliases | The one real relation effect (+27/−0) lives here, but its latent part is unproven (§1.5). The bound form also unlocks genuine multi-hop beyond one step (`derivations/RELATION_BINDING_BEFORE_PROPAGATION.md:21`) | (a) Use the sentinel-confirmed Hs/Hd and mask/rebuild results; do not rerun that attribution. (b) Coordinate with the assigned ops3 pilot: on the same pinned panel and budget, compare exact-key graph, unbound unit walk, exact typed endpoint join and two bound latent transitions; keep BM25, dense, deduplicated union and RRF separate. (c) Use same-information teacher observations, role/authority permutation and endpoint-binding counterexamples. (d) Score sufficient evidence and final answers per need with paired uncertainty; include query-blind maintenance, removal/restoration, pins and full lifecycle cost. (e) Verify layer-3 identity separation and independently built aliases. The RFC diagnostic is a public development sanity check, not held evaluation (`derivations/RFC_AUTHORITY_ROLE_REVISION_DIAGNOSTIC.md:28, 77-84`) | Exact: the bound join loses the unit version's MuSiQue gain (<50/80 at 20). Latent: K adds 0 verified alias rescues over the exact join on the alias-rich panel, or fails to beat the matched retrieval controls on multi-hop outcomes; then retain exact identity as the simpler primitive and report latent relation value as unproven |
| **D-5** | **SGD-trained Atlas Reader** (and its WSP-initialized variant) | The owner's lead idea. Headroom exists: an oracle region with the current lift gets 54/72 against flat 38/72 (`reviews/agy_review_20261201T1011Z.md:122`). But the zero-SGD representation failed at its root (§1.1); TRAIN has 50 tasks against a 60 floor (`reader/FIX_ROUND2.md:80`); and the reader's inputs carry no identity | Witness-identity discrimination (§1.1) on pooled, multi-slot and token-excerpt codes, at zero SGD. Then fix the Voronoi and granularity mismatch and the rank-based causal gate (`reviews/agy_review_20261201T1011Z.md:153-154`). Then full adversarial review rounds (`DESIGN_PROGRAM.md:49`) | No code variant reaches ≥80% identity discrimination at zero SGD, so **do not train** and move to the iterative reader under D-1. Or a ≤1 GPU-h trained run fails to beat flat dense 38/72 at U=100 on SMOKE, or fails to beat its random-init twin |
| D-6 | Conflict and contradiction detection | GOAL.md:13-14 requires conflicts. No probe has touched it, and agy v2 shows a sibling-scope false-conflict trap (`derivations/DERIVE_agy_v2.md:18, 92`) | Plant number, date and polarity twins in the E2E-0 revision stream. Measure detection by pairs close in dense space but differing in typed key coordinates (Opus v2 §3.2 item 4) | Precision <50% on planted twins, or no graded change on conflict-bearing tasks |
| D-7 | A dense-channel upgrade (Nomic or BGE+Qwen RRF over BGE) | +21 localized@100 overall (`probes/space/REPORT.md:7`), but 16× encode cost. Decided purely by E2E-0's two world builds | E2E-0 arm B on BGE against Nomic worlds | Graded gain is below run-to-run noise, so keep BGE for cost |

**Explicitly not live:**
- low-rank or unit-level operators;
- region-bound skipping;
- residual stopping;
- last-layer extractor latents;
- offline pooled head keys;
- text-medoid deciders.

Reopening any of them requires naming the new property evidence that changes §1.

---

## 5. What we tell the owner

**What works**
- The lane can ingest a corpus as dense vectors plus exact typed keys, score it exhaustively, and reopen verified source bytes. All 261 cited spans reopened against pinned bytes (`reader/FIX_ROUND2.md:10`).
- One stored corpus relation clearly helps multi-hop questions: linking mentions of the *same entity* across documents completes 56/80 MuSiQue tasks against 29/80 without it, at equal reads.
- The tooling is honest: frozen protocols, matched controls, an independent sentinel and two adversarial reviewers caught every overclaim in this cycle, including our own.

**What does not work**
- **Every attempt so far to make the stored structure *semantic* rather than exact has failed against plain controls:**
  - the zero-SGD reader: 28/72 against 38/72 for plain vectors, because its input cannot tell the right passage from a wrong one;
  - extractor embeddings: they encode type, not identity;
  - low-rank relation maps;
  - geometric skipping.
- The best relation result is exact identity carried through vectors. The sentinel confirmed that a fixed-eligibility same-key mask reaches 59/80, while rebuilding same-key eligibility reaches 54/80; this sensitivity limits the attribution. Latent alias value remains unproven.
- By the strict test you set, the persistent structure that has *proven* value is a latent dense field plus exact identity. The latent-semantic part is not yet shown.
- We have not run the thing you asked for first: an agent answering real tasks with the atlas, graded without references, after the corpus changed. Zero such runs exist.

**What's next**
1. **Qualify the joint index (D-2/D-4):** compare isolated and late-chunked banks and the retrieval and endpoint-binding controls on one pinned panel at matched budgets. No training; P10 alone does not pass this gate.
2. **Run E2E-0 (§3) on those banks:** use the same agent with search tools, atlas tools or no corpus on 72 tasks, plus the query-blind revision tasks. Grade blind with exact-citation reopening and report per-need outcomes, uncertainty and full lifecycle cost.
3. **Only then pursue adjacent deltas**, such as multi-step need formation or a standing-fact register, if the measured failures require them.
4. **Keep reader SGD gated** behind a zero-cost identity test. Training is not authorized by this document.

**The decision we need from you:** accept "latent dense field plus exact numerical identity, with semantic latent relations as an open test" as the honest v1 framing. The alternative is to tell us that exact identity channels may not count toward the latent requirement. In that case D-4 becomes the lane's only critical path.

---

## 6. Open items for D4 reviewers

1. **Label coupling on MuSiQue.** The literal hop-answer proxy can credit irrelevant sentences and miss deciding ones (`reviews/codex_review_20261201T1011Z.md:19`). E2E-0's graded answers partly bypass this, but the evidence-delivery diagnostic still inherits it.
2. **Zero-overlap definitions differ** across P1 (47), ops (36 and 40) and shared lexical (`reviews/codex_review_20261201T1011Z.md:21`). E2E-0 must use one normalizer, and the design does not report a zero-overlap claim until then.
3. **The grader is unqualified on this domain.** `grade.sh` warns: "check a sample against a stronger judge before relying on it". E2E-0 needs a 20-item strong-judge agreement check.
4. **The 12 planted revision tasks** are a small, constructed denominator. They are a diagnostic, not natural generalization.
5. **Audit-only sidecars.** The scope distinction between locators and "all persistent state latent" remains unresolved (`probes/packed_native_span_bank/README.md:27`). §2.0 and §2.8 state our position; the owner decides.

---

## Plain-words summary

- **Verdict.** The design keeps only what was measured to work and makes an end-to-end agent loop the next build. What was measured to work is dense vectors, exact keys, a bound entity-identity join and verified source reopening. The loop is: an agent answers real tasks with atlas tools, graded blind without references, after a query-blind corpus revision. None of that has run yet.
- **Key numbers.** Over SMOKE's 72 tasks at 100 opened units:

  | Arm | Complete |
  |---|---:|
  | Flat dense | 38/72 |
  | Zero-SGD reader | 28/72 |
  | Oracle | 62/72 |

  - **Entity-identity bridge (MuSiQue):** 29 → 56/80. Its "semantic" contextual version is 55/80, and agy reports 59/80 with the semantic links removed (unverified).
  - **Extractor latents:** 385/612 against dense 385/612.
  - **Oracle next-need headroom:** 96% and 84% of misses.
  - **GPU-hours spent:** 0.0 of 4.
- **File written.** `experiments/atlas_lane/design/DESIGN.md` (this file).
- **Suggested next step.** D4 review of this document. In parallel, freeze and build E2E-0 (§3), and have the sentinel recompute the Hs/Hd table.
