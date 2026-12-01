# Atlas lane · D3 system design, revision 1 (response to D4 round 1)

Phase D3 of [DESIGN_PROGRAM.md](../DESIGN_PROGRAM.md). Revision 1 was written 2026-12-01 by the Opus delegate. It responds to D4 round 1 ([codex](reviews/ROUND1_codex.md), [agy](reviews/ROUND1_agy.md), [opus](reviews/ROUND1_opus.md)), to sentinel [11:46Z](../sentinel/SENTINEL_20261201T1146Z.md) items 3–4, and to the peer corrections in [PEERS.md](../PEERS.md) from 11:47 to 12:45Z.

- **Base text.** The peer-amended D3 at SHA-256 `d44c4f4e…` (commits cc31c77c and 3b752bd4). Codex reviewed `aa0c71e4…`; agy reviewed f6caf48d.
- **Nothing was run, built or committed** in writing this revision.
- **Not build authority.** Nothing here authorizes a build until D4 reports no FATAL or MAJOR issue and D5 passes (`DESIGN_PROGRAM.md:5`). The response table is at the end.
- **Citations.** Paths are relative to `experiments/atlas_lane/` unless another root is given. Line anchors in `probes/ops/REPORT.md` were re-checked after its Amendment 10.

---

## Result first

1. **No latent mechanism has yet beaten a plain control on a task outcome.** No task outcome (a graded answer) has been measured in this lane at all.
   - **Four latent mechanisms failed against their own controls on evidence reach:**
     - the zero-SGD WSP Atlas Reader;
     - last-layer extractor latents;
     - low-rank operators;
     - sound region skipping.
   - **P10 late chunking produced a reach signal, not a completeness lift.** In the sentinel's wording (`sentinel/SENTINEL_20261201T1146Z.md:65`): "Nomic late chunking passed P10's frozen U=100 gate. It reaches many more zero-overlap and authority needs, 18/24 against 6/24 and 11/16 against 4/16. Complete sets move from 38 to 42/72 at U=100, but the change is not significant (+7/−3, p=.17), is all from ICICI, and reverses at U=20 (−5) and at 2,048 tokens (−1)." Isolated encoding stays the default (`probes/envelope/REPORT.md:5-7`).
2. **The one large relation effect is identity, and its latent form is at parity with the exact form.** On MuSiQue with BGE-small:
   - the exact-key graph takes complete@20 from 29/80 to 56/80 (+27/−0);
   - layer-3 contextual occurrence states, with no key strings in the join, reach 55/80. That is +26/−0 over off, and +5/−6 (p=1.0) against the exact key (`probes/ops/REPORT.md:46-50`).
   - **Sentinel-confirmed attribution** (`sentinel/SENTINEL_20261201T1045Z.md:57-71`):
     - 60.0% of the latent links are same-key;
     - a same-key mask with the original eligibility gives 59/80, while rebuilding same-key eligibility gives 54/80;
     - different-key links alone give 35/80.
   - **The honest statement:** identity-carrying links give 54–59/80, and different-surface links are net-harmful in combination. The spans were proposed by the `KEY_RE` regex.
3. **The measured headroom is in three places:**
   - **need formation** (oracle next-need text, on proxy labels);
   - **document context**, which P10 shows late chunking partly recovers;
   - **authority and edition selection.** The RFC 7234→9111 diagnostic proves that role-blind or edition-blind representations are capped at 8/12 and 10/12 (`derivations/RFC_AUTHORITY_ROLE_REVISION_DIAGNOSTIC.md:22-28`).
4. **What changed in revision 1.**
   - **One eligible serving arm, latent-only.** Its persistent state consists of:
     - two Nomic dense unit banks, isolated and late-chunked;
     - layer-3 occurrence states, with no strings or key hashes;
     - a separately versioned relation residual R that only query-blind maintenance writes.
   - **Exact typed keys, the typed authority register and teacher-typed joins become comparator arms.** They never appear on the eligible arm's query path.
   - **Custody** (source membership, versions, locators, digests, availability and publication transactions) is persisted as declared scaffolding. It never enters relevance scoring.
   - **Revision follows the peer single-history backbone:** composite pin, staged validation, an expected-head check, and source revision kept distinct from fixed-source maintenance.
   - **Withdrawal of a selected authority yields abstention.** It never reselects a superseded rule.
5. **The next build after D5 is E2E-0, a three-stage end-to-end run** (§3). It uses the peer backbone: V1 as routing control, V0 as rebuild/removal control, and the NativeWorkspace expected-head publication pattern.
   - **Stage 0, feasibility:** 8 SMOKE tasks × 4 arms = 32 episodes at a 2,048-token evidence cap.
   - **Stage 1, the RFC 7234→9111 revision canary:** query-blind maintenance and withdrawal/restoration.
   - **Stage 2, the 72-task SMOKE:** paired, mutually exclusive gates.
   - **Grading:** reference-free and blind, with the judge given pinned evidence and no target answer.
6. **Owner decisions remaining** (§5): whether custody scaffolding and an ingestion-time span proposer are acceptable under non-negotiable 1. Exact semantic indexes no longer need a decision, because the owner rule already excludes them from the serving path (`reviews/ROUND1_codex.md:13`).

---

## 0. Evidence consumed

| Source | What it settled |
|---|---|
| `DESIGN_PROGRAM.md:7-13, 20-23` | Non-negotiables. D3 must also cover failure modes and scaling and refinement paths (now §2.10 and §2.11) |
| `OWNER_IDEAS.md` | GLiNER-family extractors; the Laya decider (now a D-4 property test on candidate text); the Atlas Reader (D-7); WSP before SGD |
| `derivations/DERIVE_opus_v2.md:35-46` | The operational latent definition. Condition 4 is amended in §2.0 |
| `derivations/DERIVE_agy_v2.md` §3.4–3.5, `derivations/DERIVE_codex.md` §3.4–3.5 | Three-way coverage; WorldPin; the orient/advance/read_exact/status API |
| `derivations/RELATION_BINDING_BEFORE_PROPAGATION.md:17-25` | PPᵀ binding collapse, so composition must stay bound to occurrences |
| `derivations/FIRST_END_TO_END_REVISION_BACKBONE.md` (peer, 9d42a99c) | One composite pin; staged validation with an expected-head check; rebuild S and R on any source revision; fixed-source maintenance changes R only; restoration is a new publication |
| `derivations/RFC_AUTHORITY_ROLE_REVISION_DIAGNOSTIC.md` (peer, 9addd02a) | The 12-case role and edition grid with bounds 8/12 and 10/12; modal action sets; withdrawal leads to abstention; Appendix B is a shortcut |
| `probes/pca_readout_audit/REPORT.md` (peer, 09374bf6) | V1 centers both query and source, which adds the row bias zᵢᵀBᵀμ. A projected-native score is required |
| `probes/envelope/REPORT.md` (P10), `sentinel/SENTINEL_20261201T1146Z.md` | Late vs isolated vs prefix; budget reversal; no leak found; the exact wording rule |
| `probes/space`, `probes/ops`, `probes/low_rank_operator_and_stopping`, `probes/extract_decide`, `probes/gliner_native_cache`, `probes/packed_native_span_bank` | P1–P9 (see §1) |
| `reader/FIX_ROUND2.md`, `reader/reviews/ROUND2_*` (via `reviews/ROUND1_agy.md` M3) | WSP failure and its root-cause ledger |
| `sentinel/SENTINEL_20261201T1045Z.md` | Hs/Hd recomputation; the 59 vs 54 eligibility distinction; Nomic decay; WSP hypothesis wording |
| Issue #6 through 12:45Z; `research-review` through 7ea37494 | Peer corrections on the encoder/map pairing and PCA centering; P10 correction posted |
| Sutra `f2_hybrid_memory`, `f3_pretrained_codec` REPORTs | Gist loses particulars (0/18); pretrained codecs carry meaning at zero SGD |

**Curated board 42f4aec6.** I ran `bb_list` and `bb_search` ("withdraw"). Nothing on the board covers atlas authority, late chunking or revision; the P10 entries are queued in `sentinel/BOARD_CANDIDATES.json`. e619 ("selection … largely solved; using it is not") still motivates making graded answers co-primary. I wrote nothing to the board.

---

## 1. Post-mortems: what broke, why, and the direct test of the broken property

Each closure is scoped to the family that was actually tested (`reviews/ROUND1_codex.md` M5).

### 1.1 The WSP Atlas Reader (zero-SGD soft-token reader)

- **Result.** All 7 frozen gates failed (`reader/FIX_ROUND2.md:4, 26-36`). Complete sets at U=100:

  | Arm | Complete /72 |
  |---|---:|
  | Joint WSP | 28 |
  | Matched-independent | 27 |
  | Norm-matched random bridge | 30 |
  | Unfitted native typed-choice head | 33 |
  | Flat dense (Nomic, S1) | 38 |

  The unfitted head and the random bridge both beat the fitted graft, so the closed-form fit made things *worse* (`reader/FIX_ROUND2.md` Amendment 1).
- **What was measured.** On 58/96 sampled regions (24/32 ICICI), the wrong witness's scored-slot state is closer to the true text than the true witness's is. The medians are .8869 for the true witness and .8896 for the wrong one.
- **What that shows.** This slot and this comparator do not discriminate witnesses.
- **The "collapse toward a generic background vector" explanation is a hypothesis.** It has not been measured (`sentinel/SENTINEL_20261201T1045Z.md` item 2).
- **Root-cause candidates reported in the reader round-2 reviews** (as collected in `reviews/ROUND1_agy.md` M3; not re-verified here):
  - **Underdetermined ridge fits:** 512 < 768 for the carrier and mid maps, and 324 < 1,024 for the head map. The result is bias-dominated maps, with ‖W‖_F = 2,432 at L14.
  - **Witness invisibility:** 64.0% (110/172) of SMOKE needs are never their region's max-dense witness, against 94.1% positives-are-witness in TRAIN.
  - **Symmetric pooling:** the input normalize(½c + ½w) is symmetric in (c, w) before projection.
  - **Fit/serve mismatch:** Voronoi seeds in TRAIN against k-means regions in SMOKE.
  - **Too little fit data:** 50 fit tasks against a floor of 60.
  - **Region-lift cap:** the α=.05 region lift caps a region oracle at 54/72.
- **What broke, scoped.** *This graft, through this slot*, did not preserve witness identity. The deeper Sutra-F2 reading still applies: a pooled gist drops the particulars that decide relevance.
- **Direct property test (precondition for any retry).** Run a zero-SGD witness-identity test.
  - **Method:** centered cosine and in-atlas top-1 identification against k=7 same-region, same-type distractors.
  - **Where it is measured:** separately in the input space, the projected space and the scored layer, under identical context, with a native-token control and the sentinel's saved-coefficient mean check.
  - **Arms:**
    - (a) the pooled code;
    - (b) multi-slot codes;
    - (c) ModernBERT token embeddings of a ≤32-token excerpt;
    - (d) late-chunked unit states, which carry information Z·q lacks (`reviews/ROUND1_opus.md` §3).
- **Round 3 bars:**
  - true beats wrong on ≥77/96 regions;
  - SMOKE complete ≥ max(all flat controls) + 3 = **45/72** at U=100, because Nomic late (42/72) is a flat zero-SGD control (`sentinel/SENTINEL_20261201T1146Z.md` item 5);
  - a matching bar at 2,048 tokens.
- **Training gate.** Any trained retry is a separate ≤1 GPU-h run under the training review gate (`DESIGN_PROGRAM.md` fast track). It is off the E2E critical path.

### 1.2 Low-rank latent operators and residual stopping

- **Low-rank operators.**
  - **No gain:** across 4 panels × 2 encoders, closed-form L at rank 16, 64 and d never beats operator-off beyond noise. On MuSiQue BGE the range is .637–.644 against off .644 (`probes/ops/REPORT.md:90-94`).
  - **Fit error:** per-hop relative fit error is .61–.97. It does not grow monotonically everywhere: MuSiQue gives .65/.61/.64, ICICI .82/.90/.95 (`:95`).
  - **Compressed store:** at rank 16 it keeps .30 against .644 (`:96-98`).
  - **Peer lexical world:** rank-32 PCA (51/59) beat random (13–20/59) and also exact full-rank prop-off (38/59) and 2-step (48/59). *What failed was operator-aware propagation adding nothing over static PCA*, not compression as such (`probes/low_rank_operator_and_stopping/REPORT.md:27-40`).
- **What broke.** The tested linear transition operators did not fit the relation, and they did not help tasks. I no longer claim to have measured the adjacency spectrum.
- **Still closed exactly:** the binding counterexample. An exact unit-level operator PᵀWP cannot represent which mention is joined (`derivations/RELATION_BINDING_BEFORE_PROPAGATION.md:17-19`). Closed for unit- and document-level transition operators.
- **Residual stopping.** Closed as a coverage certificate.
  - **By construction:** two documents can share a direction and still differ in particulars.
  - **Empirically:**
    - 3/59 stops at τ=.1 were incomplete;
    - 1/59 stopped at τ=1e-8 with a residual of 2.18e-16 while a required source was still unread (`probes/low_rank_operator_and_stopping/REPORT.md:48-58`);
    - the peer transport kernel left missing links in 126/426 stopped cases.
- **Residual ordering is dropped as well.** Residual-projection and MMR orderings are worse than plain ranking on every panel (`probes/ops/REPORT.md:130`). Revision 0 kept it as a diversity order, which contradicted that measurement.

### 1.3 Latent region skipping (P3)

- **Result.**
  - **Sound but useless:** 0 unsound tasks, but the largest sound skip is 28%, and that costs 2.85× the flops of a full scan (`probes/ops/REPORT.md:105`). The minimum *modeled* flop fraction is .97.
  - **The heuristic loses recall:** the centroid heuristic drops recall to .60–.69.
  - **Calibration does not transfer:** the fit margin keeps 82.5% of test groups.
  - **Sphere bound:** it skips 0% of units on Dolphin and MuSiQue (`probes/extract_decide/REPORT.md:127`).
- **What broke.** The bounds are too loose to exclude units at a profit. Concentration of measure is a *plausible* explanation; the bound slack itself was not measured.
- **Status.** Closed for compute saving. An exhaustive int8 scan is used instead (§2.3).

### 1.4 Off-the-shelf last-layer extractor latents (P7)

- **Result.** This is an extractor-routing failure at 20 reads:
  - all latent arms reach 384–386/612 localized, against dense 385/612;
  - on MuSiQue they reach 105–106/160, against dense 105 and kNN 106 (`probes/extract_decide/REPORT.md:28-43`).
- **False links.** 89.8–98.6% of latent edges link different surfaces.
- **Scope of the "type dominates identity" diagnosis.** It was measured on BGE layers:
  - at layer 12, the same-key median .71 is below the different-key p90 .86;
  - at layer 3 it is .88 against .73 (`probes/ops/REPORT.md:70-76`).
  - It was **not** measured on GLiNER. The P7 checkpoint was `urchade/gliner_medium-v2.1`; the native-cache pilot used `knowledgator/gliner-bi-edge-v2.0`.
- **The `pairs_exact` triple keying is a design limitation, not a code bug** (`sentinel/SENTINEL_20261201T1045Z.md:81`). It never attempted endpoint composition. The code and fairness defects are the HNSW k=24 pre-filter truncation and the d2-v3 gold-first tie-break.
- **Direct property test.** Before any graph is built, run identity separation per layer and per checkpoint:
  - on matched same-string *and* same-entity occurrence labels, including homonyms and aliases;
  - with the encoder, pooling, identity and composition failure points separated.
- **Cost lesson.** GLiNER exact spans give 119/160 groups (43/80 complete) against flat Nomic 118/160 (41/80), a near-tie. The regex key gives 130/160. GLiNER costs 28.3 h on full ICICI (projected).

### 1.5 The ops relation gain (ctx3): what it is

Numbers on MuSiQue with BGE-small, complete@20 (`probes/ops/REPORT.md:44-56`; sentinel-confirmed, `sentinel/SENTINEL_20261201T1045Z.md:57-71`):

| Arm | Complete@20 /80 |
|---|---:|
| off | 29 |
| exact key | 56 (+27/−0, p=1.5e-8) |
| ctx3 full | 55 (+5/−6 vs exact key, p=1.0) |
| same-key mask, original eligibility | 59 |
| same-key rebuilt eligibility | 54 |
| different-key only | 35 |
| shuffled bindings | 27–30 |

- **Linkage.** 60.0% of links (42,594/70,942) are same-key.
- **Different-key links:** they help in isolation (35 against 29) but hurt in combination (55 against 59). The 59 also reflects saturation and eligibility pruning (2,153 against 526 pruned spans), so it is not a pure same-key number.
- **Fit selection.** The fit-selected Nomic+key control is 54/80. The 59/80 Nomic value was test-selected.
- **Scope.** decay=0 is the BGE headline setting. On Nomic, the test grid rises with decay: .844/.850/.856.
- **Assumptions that broke:**
  1. that contextual similarity supplies aliases. Agy adjudicated 0/5 ctx-only rescues as zero-lexical aliases; the sentinel did not audit that classification;
  2. that the relation was latent end to end. The *spans* were regex-proposed (`KEY_RE`, `ops_probe.py:703-715`). The defensible statement is: "regex-proposed spans, linked through mid-layer vectors, reproduce the exact identity join."
- **Label coupling.** The MuSiQue literal-proxy labels reward literal hop-answer mentions.
- **Direct property test.** An independently built alias-rich panel, with a latent span proposer (D-5).

### 1.6 P10 provenance prefix (new post-mortem)

- **Result.** Both prefix arms failed the frozen gate (`probes/envelope/REPORT.md:3-16`):
  - BGE went 37→34/72, with MuSiQue 14→10;
  - Nomic went 38→37/72;
  - ICICI attended tokens rose 3.79×;
  - Loong went 4→0 and 2→0.
- **Against revision 0's own D-2 kill clause** ("ICICI complete sets rise by <3/24"): the prefixes fail at +1 for BGE and +2 for Nomic. Nomic late passes at +4, and BGE late fails at +2 (`sentinel/SENTINEL_20261201T1146Z.md` item 4). **This is recorded as a result.**
- **What broke.** The assumption that adding document words to the *input text* helps. Those words dilute short units.
- **Why late chunking differs.** It conditions each unit's pooled state on its document without diluting the unit's own token pool.
- **Caveat on the zero-overlap gain.** It is computed against the witness span. Context can contribute words outside the witness, so a lexical document-expansion control is required (D-2).

### 1.7 Other closed routes

| Route | Measured result | Status |
|---|---|---|
| Offline pooled LM head keys | 54 and 35 of 612 localized at 100 reads (`probes/space/REPORT.md:9`) | Closed for isolated encoding |
| Generic LM pooling; SONAR as retriever | Qwen3-0.6B last 20.6%, SONAR 52.5% localized@100 on MuSiQue | Closed. SONAR stays a codec |
| Laya on text medoids (P8) | 0/90 MuSiQue obligations had a medoid containing a gold alternative | Medoids closed. **Laya on candidate text is not closed** (D-4) |
| Whitening as default metric | 124/137 vs 108/137 at a 5% region budget (`reader/PROGRESS.md:47`) | Not adopted |
| Unit-level multi-hop walk | Exact counterexample | Closed; only bound occurrences remain |
| Restoring the Dolphin alex/057 need | `fact 299` (unit `004992`) is an unrelated utility-allocation email, auto-attached to non-email note tasks; all 3 P1 Dolphin zero-overlap obligations were this fact (`reviews/ROUND1_agy.md` F3.5, m7) | **Withdrawn.** Standing rules are tested on a validly scoped task instead |

---

## 2. The design: Atlas Observation World (AOW v2)

### 2.0 What "latent" means here, and the honest boundary

**Classes of persistent state.** Every result reports which class carried it.

| Class | Meaning | May it score relevance or decide authority? |
|---|---|---|
| **[L] latent** | Numeric state in, or acting on, an encoder space | Yes. This is the only class on the eligible serving arm's query path |
| **[C] comparator** | Exact typed keys, the typed authority register, teacher-typed joins, BM25 indexes | Only inside comparator arms, never the eligible arm |
| **[S] custody** | Immutable source membership, versions, availability bit, byte locators, digests, publication manifest and transactions | No. Custody only decides which bytes *exist and may be opened* in a pin |
| **[I] ingestion scaffold** | Segmenter and span proposer (currently `KEY_RE`). They decide *where* to pool a state; nothing they produce is persisted as a string or key | No query-time role. Disclosed; replacing it is D-5 |

**Latent test (amended from `derivations/DERIVE_opus_v2.md:35-46`).** A component is [L] iff:
1. it is numeric state in, or acting on, the query encoder's space;
2. it is used algebraically;
3. it generalizes to inputs not enumerated at build;
4. its ablation costs recall or answers that the *other eligible [L] channels* do not recover.

**Why condition 4 changed.** Revision 0 measured condition 4 against exact channels. That made any latent channel at parity with an exact twin unqualifiable by definition (`reviews/ROUND1_opus.md` M8). Exact twins are now comparators. When a comparator matches the latent result, we report that the simpler exact state suffices, and we do not claim a latent advantage.

**Status.**

| Component | Status |
|---|---|
| Dense isolated bank | [L], measured on evidence reach |
| Late bank | [L], a measured reach signal; no completeness lift |
| Layer-3 occurrence identity operator | [L], measured at parity with the exact key on MuSiQue (55 vs 56/80), above off (29) |
| Relation residual R | [L] candidate, untested |
| Anything else | Not on the serving path |

Non-negotiable 1 is now met in the serving arm's *construction*. Whether latent state is *useful* beyond dense retrieval is what E2E-0 and D-1 test.

### 2.1 Ingestion (query-blind)

1. **Pin the source** [S]. Content-address every source byte. Record the source generation and its parent.
2. **Segment** [I] into sentence or turn units with half-open byte spans: one turn per unit for chat, sentences for prose.
   - Record every consumed byte range.
   - A parser failure falls back to byte windows flagged `unsupported`.
   - Encoder truncation is checked against token-ID completeness, and truncated rows are refused (`GLINER_NATIVE_INGESTION_REVIEW.md`).
3. **Dense banks [L].** Both banks use one frozen Nomic Embed Text v1.5 snapshot, weights, remote-code revision, the `search_document:` and `search_query:` prefixes and normalization (`probes/envelope/FREEZE.json`).
   - **S_iso, isolated:** each unit is encoded alone.
   - **S_late, late-chunked:** source-local context, with token states pooled per unit and windows of 2,048 positions. No context crosses a source.
   - **Storage:** int8 with a per-row fp16 scale, 770 B/unit.
   - **Why Nomic:** it is the encoder behind the 38/72 flat baseline and the P10 late result. Revision 0 mislabelled that baseline as BGE; BGE isolated is 37/72 (`reviews/ROUND1_opus.md` m1).
   - **BGE-small:** a cost twin, reported in rank rows only.
4. **Occurrence states O [L].** One row per mention *occurrence*, never pooled within a unit.
   - **Contents:**
     - the layer-3 contextual span state at int8 (layer 3 separates identity best, `probes/ops/REPORT.md:74`);
     - an opaque occurrence address;
     - the unit address and byte span [S].
   - **No key string or key hash is persisted.**
   - **Span proposal** is `KEY_RE` [I], disclosed (§1.5).
   - **Coverage:** attended-token coverage is stored per row, and truncated rows are refused.
5. **Relation residual R [L candidate]**, separately versioned. It holds directional bound pairs (occurrence a → occurrence b), each with:
   - a numeric role code: the pair of role-position contextual states;
   - a numeric edition/scope code: the two documents' late-bank context vectors;
   - a confidence;
   - witness locators [S].

   R is written only by query-blind maintenance (§2.6). It starts empty.
6. **Overview regions [L].** Spherical k-means on S_iso, one tier. Each region stores its size, dispersion and centroid-nearest handles.
   - **Removed from revision 0:** "dominant document types" and date spans, which were symbolic and also undefined in the stored state (`reviews/ROUND1_agy.md` F1, M6).
   - Overview only. Regions never drive skipping.

**Comparator-only builds** [C], produced from the same pin for comparator arms:
- the hashed typed-key channel (P5: 289/289 of the gold pairs *that share a key*, out of 543 labelled pairs, at 0.0147% collision FPR, i.e. 296/2,013,299; `probes/space/REPORT.md:126`);
- the typed authority register (status, successor and effective interval);
- a teacher-typed predicate/role/edition join built from the same teacher observations and validation reads as R (`derivations/RFC_AUTHORITY_ROLE_REVISION_DIAGNOSTIC.md` compare item 2);
- BM25 and BM25F indexes.

**Not ingested:** low-rank transition operators, region bounds, residual bases, head keys, all-pairs tensors, and any persisted link table. The identity join is computed lazily from O at query time.

### 2.2 The persistent state

| Object | Class | Size basis (measured / *projected*) | Value measured? |
|---|---|---|---|
| S_iso (Nomic, int8 + scale) | L | 770 B/unit; *~3.64 GB at 4.73M ICICI units* | Yes, reach (S1 38/72 at U=100) |
| S_late (Nomic, int8 + scale) | L | Same; *~3.64 GB* | Reach signal only (P10) |
| O, layer-3 occurrence states | L | Current cache `spans.npz` is 99.2 MB for 23,827 *pooled (unit, key)* rows: ctx (4 layers × 23,827 × 384) fp16 73.2 MB, umean 16.5 MB, iso 9.3 MB. One int8 layer ≈ 9.2 MB + ~0.8 MB metadata (`reviews/ROUND1_agy.md` M4). *Full ICICI ≥ 8.37M rows ⇒ ≥ 3.43 GB (BGE) / ≥ 6.6 GB (Nomic)* | Parity with the exact key on MuSiQue |
| R | L candidate | Bounded by maintenance; small at SMOKE and canary scale | Untested |
| Overview regions | L | K × d | Overview only |
| Custody: manifest, locators, digests, availability | S | ICICI bytes ~0.26 GB | Required for exact readout |
| Comparator builds | C | Typed keys *~64.5 MB*; register small | Comparator only |

**Scale note on O.** Unpooled occurrences will exceed the pooled row count. At full ICICI scale, O is larger than either dense bank. Full-scale persistence of O is gated on D-5 (§2.11).

### 2.3 Operators (eligible arm)

1. **Exhaustive dense scoring per need.** s_iso = S_iso·q and s_late = S_late·q, with no skipping.
   - Each need is encoded separately with the frozen query prefix and never averaged (`../atlas_transport_kernel/README.md`).
2. **A priori dual-view fusion** at equal opened tokens.
   - **Rule:** round-robin by rank across S_iso and S_late, deduplicate units, and cap each document at 3 units within each block of 20 handles.
   - **Freezing:** the rule is frozen *before* any SMOKE outcome of the fusion is seen. It is not tuned on published single-bank outcomes.
   - **Why:** late loses at U=20 and at 2,048 tokens because of within-document crowding (`probes/envelope/REPORT.md:7, 138-152`). The per-document cap targets that mechanism.
   - **Reporting:** the single-bank rows are always reported separately.
3. **Lazy bound identity routing over O [L].**
   - **Step:** for the occurrences in seed units (top-m) or in already-read units, compute cosine against all O rows in *other* documents. Use θ=0.7 (fit-selected in the ops family) with the ops degree and saturation normalization computed from O.
   - **Scoring:** each target unit gets seed score × compatibility.
   - **Binding:** the computation is per occurrence and never passes through unit membership.
   - **When it runs:** only on a harness `bridge` request. Its −4 on Dolphin Alex shows that it harms direct lookups (`probes/ops/REPORT.md:40`).
   - **Caveat:** the measured 55/80 was a unit-scored ctx3 variant. Whether the occurrence-bound form keeps that gain is unmeasured. It is the first D-5 item.
4. **R transitions [L candidate].**
   - **Path:** need → occurrence a (via O or dense) → R → occurrence b → O identity → occurrence c. That is two bound transitions, with endpoints kept bound until readout.
   - **Competing bindings** are retained, with explicit overflow counts.
   - **The composed prediction is logged before any exact opening** (`reviews/ROUND1_codex.md` M6).
   - **Hash collisions cannot enter.** The exact comparator's 18-bit collisions (296/2,013,299 decisions) do not exist on this path.
5. **Withdrawal shadow [L over immutable history].** When a source becomes unavailable in pin g, `status` also scores each need against the parent publication's rows for the now-unavailable sources. Those rows are immutable, readable as vectors only, and never delivered as text.
   - **Trigger:** an unavailable row ranks within the need's declared frontier.
   - **What the need reports:** `WITHDRAWN_EVIDENCE_SHADOW(source, parent_gen, rank)`.
   - **The harness contract** (frozen in the system prompt):
     - a question about the *current* rule with a shadow must abstain, naming the missing evidence;
     - it may answer only from a pin in which that evidence is available, or as an explicitly historical answer.
   - **What this implements:** the peer rule "withdrawal must not reinstate a superseded policy; abstain" (`derivations/RFC_AUTHORITY_ROLE_REVISION_DIAGNOSTIC.md:72`), with latent scoring and custody only, and no authority table.
   - **Risk:** false abstention when the withdrawn material was irrelevant. The collateral questions in §3 Stage 1 measure it.
6. **Iterative need conditioning (harness-driven).** After reading, the harness states the next need, and `advance` scores it.
   - **Bridge suggestions** are the read occurrences with high-compatibility O links into unread documents.
   - **N_any** (96% of 249 MuSiQue-dev500 and 84% of 63 Dolphin Alex missed groups at 20 reads, `probes/ops/REPORT.md:118-123`) is a diagnostic ceiling on *proxy* labels. It must be re-derived on round-2 labels before it is quoted as headroom.

**Excluded:**
- T^k unit propagation;
- low-rank T;
- region pruning;
- residual stopping *and* residual ordering;
- the WSP reader;
- any [C] object.

### 2.4 Query computation

1. The harness calls `atlas_orient(task, pin, budget, needs?, bridge?)`, which binds the session to one composite pin (§2.6).
2. For each need:
   - score S_iso and S_late exhaustively;
   - fuse them with the a priori rule;
   - on `bridge`, run O routing and R transitions;
   - attach any withdrawal shadow;
   - return opaque handles with channel attribution (iso, late, O, R, shadow).
3. **No corpus text appears before `atlas_read_exact`.**

**Two receipts are required** (`reviews/ROUND1_codex.md` F1):
- **(a) Restart receipt.** Restart with the source archive, title and path lookups, BM25 and every [C] object unavailable. Pre-open handles and scores must be bit-identical.
- **(b) Intervention receipt.** Hold the callable interface, the source pin and the other candidate paths fixed, and remove or sham the tested [L] contribution (late bank, O routing or R). This is arm L−c in §3. Revision 0's B−X removed an exact channel, so it could not stand in for this.

### 2.5 Coverage (honest, per need)

**Three states are kept separate** (`reviews/ROUND1_agy.md` M5, `reviews/ROUND1_codex.md` M3):

| State | Meaning |
|---|---|
| `byte_verified` | The pin, revision, digest and offsets of an opened span check out. This is provenance only |
| `need_supported` | Every clause of an accepted support set has been read, under the right entity, scope and edition, with no unresolved overriding obligation. The harness asserts it and the grader checks it |
| `DECLARED_FRONTIER_EXHAUSTED(pin, thresholds)` | There are zero unread candidates above each channel's declared threshold, zero unread bridge and R targets, zero shadows, and zero `unsupported` or truncated units *in the scored universe*. A budget stop, a missing shard or an unexplored bridge forces `OPEN`. This is never "complete" |

- **Calibration.** `UNCALIBRATED` by default. Conformal thresholds require an adequate calibration n and source-disjoint calibration tasks. The P8 split shared sources with its evaluation tasks, so its thresholds stay developmental.
- **Need status values:** `supported`, `contradicted`, `stale`, `withdrawn_shadow`, `unresolved`. A weak route never certifies absence.
- **False-exhaustion rate.** Every exhaustion claim is logged with the count of unread adjudicated evidence. The share of claims with gold still unread is reported from the first run (`reviews/ROUND1_opus.md` M10).

### 2.6 Revision, maintenance and publication (peer backbone)

This adopts `derivations/FIRST_END_TO_END_REVISION_BACKBONE.md` and replaces revision 0's §2.6. Revision 0 wrongly attributed incremental patching to V0 and prose_v1; both do full versioned rebuilds.

- **Composite pin.** It is read once per request, and every S, O, R and locator read binds to the same manifest. It holds:
  - the source seal and source generation;
  - the publication generation and its parent;
  - the S_iso, S_late, O and R digests;
  - the locator generation;
  - the encoder fingerprint, the operator fingerprint (θ, fusion rule, normalization) and the harness-contract hash.
- **Publication.**
  - **Stage and validate** every component: finite shapes, model compatibility, source spans, token completeness, relation witnesses, and absence of held-task leakage.
  - **Publish** with an expected-head check inside a `BEGIN IMMEDIATE` transaction, following the NativeWorkspace `_commit` pattern and its regression suite (`../memory/native_workspace.py:414-458`, `test_native_workspace.py`). Reuse the pattern and tests, not the reader-specific publication format.
  - **On rejection** the old head survives. A stale writer fails cleanly.
  - **Never** use an unconditional CURRENT replacement: `CorpusAtlas.save` has a last-writer-wins race (`../joint_corpus_v1/atlas.py:657-699`).
- **Source revision** (bytes added, edited, withdrawn or restored) advances the source generation and **rebuilds S_iso, S_late, O, the regions and the dependent R** in one new publication.
  - **Why a full rebuild:** late context couples units within a source, and regions and normalization statistics are corpus-wide.
  - **Partial re-encoding** of source-local late windows becomes admissible only after dependency tracing *and* an exact comparison against a clean rebuild, including downstream global state. The rebuild cost is disclosed.
- **Fixed-source maintenance** (query-blind) changes R only, in a new publication over unchanged S, O and source bytes. A concurrent source edit invalidates the pending candidate through the expected-head check.
- **Withdrawal** clears the source's availability bit [S] in a new publication.
  - Rows from that source are unavailable in the current view and remain in the immutable parent.
  - It **does not change authority selection or reinstate an older rule**. Current-rule questions get the withdrawal shadow, and therefore abstention (§2.3.5).
  - Historical questions resolve only from a pin in which their exact bytes are available.
- **Restoration** is a newly verified publication with a new generation, even when the byte digests recur. It is never a pointer rollback.
- **Policy rollback** is a separate explicit event, pinned to its evidence. It is never implied by source removal.
- **Interventions** (maintenance-off, sham and restored) are **independently pinned publications over the same source generation**. A "same pin" toggle is never used (`reviews/ROUND1_codex.md` F2).
- **Readout** verifies the pin, generation, digest and offsets before showing any text. A stale handle is refused. The stale-preview bug in `../joint_corpus_v1/atlas_cli.py:38-62` is the regression case.
- **Controls:**
  - V0 and prose_v1 are replay and rebuild controls;
  - V1 is a provisional *routing* control. It is not the history authority, and its labelled support recall (26.3%) is below dense (27.8%);
  - NativeWorkspace's transaction tests are the lifecycle template.

**What maintenance writes in v2.**
- **Proposals.** The maintainer sees source events and pins only. It proposes directional occurrence pairs (a → b) across documents in the new source generation. It ranks candidates by O compatibility *and* late-context compatibility, at pairs the lazy θ operator does not already link.
- **Validation** is custody-only:
  - both endpoints lie in pinned, token-complete bytes;
  - the witness spans reopen;
  - there is no held-task leakage.
- **Semantic correctness is measured by the canary, never assumed.**
- **What does not count as useful maintenance:** a no-op update, or a change only to unsupported scores.

### 2.7 Harness interface

There is a new `atlas_mcp.py` server. It reuses `experiments/latent_mcp.py`'s MCPServer framing, byte-budget guard, path and symlink hygiene and audit log, and leaves `test_latent_mcp.py` intact. The existing server cannot be used as is:
- it has 6 stateless tools, including source-search tools;
- `latent_memory` returns raw text (`reviews/ROUND1_agy.md` M6);
- it has no session or pin state.

**Same-interface rule.** The ordinary arm gets a sibling server that exposes the identical tool names and schemas over its own backends. Arm differences are then differences of *state*, not of orchestration (`reviews/ROUND1_codex.md` M2).

| Call | Returns |
|---|---|
| `orient(task, pin, budget, needs?, bridge?)` | Session bound to one composite pin; per-need handles with attribution; per-need status |
| `advance(session, read_handles, needs_delta?)` | Next handles; bridge suggestions; updated status |
| `read_exact(session, handles, byte_budget)` [S] | Verified bytes plus digest. **This is the only text path.** Any envelope field returned (title, date, status) must come from the pinned source bytes with its own locator |
| `status(session)` | Per-need frontier accounting, shadows, calibration state, work receipt |
| `overview(session)` | Region sizes, dispersion and representative handles only |

**Tool allowlist.** It is frozen, and no other tool is visible to the harness.

**Metering** on every call: source roots opened, physical and delivered bytes, evidence tokens *including metadata*, rows scanned, pair expansions, GPU and CPU ms, and cold vs warm latency.

### 2.8 Scaffolding, declared

The following are outside the latent claim:
- **[S] custody:** archive, locators, digests, manifest, availability bits and transactions;
- **[I] ingestion scaffold:** the segmenter and the `KEY_RE` span proposer;
- **the MCP framing;**
- **the harness's own reasoning;**
- **evaluation-only artifacts:** the key-string debug table, labels and grader rubrics.

**Reporting rule.** Results carried by a [C] comparator are reported as comparator results. Every E2E result reports the share of delivered evidence by channel attribution.

### 2.9 Costs (measured vs *projected*)

| Item | Value | Kind | Source |
|---|---|---|---|
| BGE-small encode | 3,513 units/s on the ICICI slice | measured | `probes/space/REPORT.md:3, 106` |
| BGE full ICICI | *22 min, 3.63 GB FP16* | projected | `probes/space/REPORT.md:3` |
| Nomic isolated full ICICI | *5.97 h* | projected | `probes/space/REPORT.md:108` |
| Nomic late, ICICI slice | 0.92× isolated attended tokens; 54.3 s wall in queue | measured | `probes/envelope/REPORT.md` ingestion table |
| P10 total | 1,130.0 s queue wall, 576.5 s active | measured | `sentinel/SENTINEL_20261201T1146Z.md:31` |
| GLiNER full ICICI (comparator only) | *28.3 h; 57.5 h with GLiREL* | projected | `probes/extract_decide/REPORT.md:53, 57` |
| Query scan floor | *2.8–8.5 ms per 384-d int8 view at 2.2M rows* | derived. It excludes task encoding, transfer, fan-out, O routing, repeated reads, archive verification and tool overhead, which E2E-0 meters | `derivations/DERIVE_codex.md` §4 |
| All-pairs alternative | *461.35 GB* for ordered distinct pairs at the illustrative 2,048-word shape | derived | `derivations/RELATION_BINDING_BEFORE_PROPAGATION.md:25` |
| Lane GPU **training** spent | 0.0 of 4 GPU-h | measured | `training/LEDGER.md` |

### 2.10 Failure modes and mitigations (new; `DESIGN_PROGRAM.md:22`)

| Failure mode | Mechanism | Evidence | Mitigation / test |
|---|---|---|---|
| Within-document crowding at tight budgets | Late states share document context, so sibling units crowd the top-k | Late loses at U=20 and at 2,048 tokens | Per-document cap in fusion; rows at 2,048 tokens |
| Long-document window severance | Late windows of 2,048 positions cut cross-window context | 23/118 ICICI docs and 24/24 Loong papers are windowed | Report windowed sources as a stratum; D-2 tests overlapping windows |
| Sibling-scope confusion | Near-duplicate documents (ICICI IND-RES vs ENT-PVT) are inseparable in dense space | ICICI Q6–Q10 | D-6 contrastive sibling scoring |
| Edition or role collapse | A scalar score cannot carry modality, role or edition | RFC bounds of 8/12 and 10/12 | R role and edition codes; Stage 1 grid; the harness resolves from opened text |
| Withdrawal reinstating an obsolete rule | Authority recomputed from surviving text | RFC diagnostic :72 | Withdrawal shadow leads to abstention (§2.3.5) |
| False abstention | A shadow is raised by irrelevant withdrawn text | none yet | Collateral questions in Stage 1 |
| False exhaustion | The frontier counts only selected candidates | residual stopping counterexample | §2.5 universe rule; false-exhaustion rate |
| Hub flooding through O routing | High-degree generic mentions | ops saturation pruning (2,153 spans) | Degree and saturation normalization; fan-out metered |
| Identity false joins | Homonyms; type-dominated states | P7: 89.8–98.6% different-surface edges at the last layer | Layer-3 only; D-5 homonym panel |
| Stale or concurrent publication | Last-writer-wins | `CorpusAtlas.save` | Expected-head check; stale-handle refusal |
| Grader plausibility bias | The judge lacks evidence | `grade.sh` sees only prompt and answer | Pinned-evidence rubric; calibration gate (§3) |
| Span-proposal dependence | `KEY_RE` decides where O exists | §1.5 | D-5 latent proposer |

### 2.11 Scaling and refinement paths (new)

- **SMOKE scale.** 5,011, 5,374 and 20,391 units per panel. Everything fits in GPU memory in MBs, and the builds reuse cached Nomic encodings.
- **Full ICICI, all projected.** 4.73M units and about 17k documents.
  - **Persistent state:** S_iso and S_late are about 3.64 GB each in int8, and O is at least 6.6 GB at Nomic width. Total persistent state is about 14 GB.
  - **Memory budgets:** resident GPU memory would hold one bank at a time within a 6 GB evaluation budget. RAM admission stays within 50 GB.
  - **Rebuild time:** about 6 h of Nomic encoding for each full source-revision rebuild.
  - **Before any scale claim,** re-measure all of these, including key and occurrence fan-out (`probes/space/REPORT.md:130`).
- **Refinement order:**
  1. Source-local partial re-encoding, admitted only after an exact comparison with a clean rebuild (§2.6). This turns a full rebuild into a per-source rebuild.
  2. O narrowed to D-5-qualified layers and proposers, or replaced by a smaller packed word or occurrence bank (`probes/packed_native_span_bank/README.md:23`).
  3. A BGE-width cost twin, if E2E shows no graded gap.
  4. A tiered overview.
- **What is not on the scaling path:** skipping, low-rank T or residual stopping. Each would need new property evidence first (§1).

---

## 3. E2E-0: the smallest end-to-end run (after D5)

**Distance from claim.**
- **Harness-with-atlas claim:** 0. This is the artifact in use.
- **Latent claim:** 1, carried by the L vs L−c intervention.

**Why now.**
- **The tripwire is tripped.** Zero harness runs and zero answer grades exist, and the measurement-to-artifact ratio is above 2:1 (`sentinel/SENTINEL_20261201T1146Z.md:87-89`).
- **No new probe goes ahead of this run.** The D-2 rank rows below are computed *inside* Stage 0. No standalone fourth probe runs first.
- **Training stays off this path.** The reader Round 3 fast track continues under its own gate and outside the E2E dependency chain.

### 3.1 Fixed elements (frozen in one FREEZE.json with sha256 before any scored run)

| Element | Specification |
|---|---|
| **Harness H** | One pinned cheap tool-calling chat model, Sonnet-class via headless `claude -p`, exact model ID in FREEZE. Temperature 0. ≤12 tool calls per episode. It must differ from every judge. Frozen system prompt including the abstention and shadow contract. Answers cite handles |
| **Tool allowlist** | Only the atlas or sibling-search tools of §2.7 for that arm; no shell, web or file tools |
| **Evidence caps** | Primary: 2,048 delivered evidence tokens including metadata, which is P10's hurdle. Secondary, Stage 2 only: ~13.5k tokens, the U=100 equivalent (P10 average 13.2–13.9k) |
| **Judge J1** | Haiku through `astra/tools/grade.sh` with the explicit `haiku` judge argument. OpenCode has no subscription (moonshot-sutra `AGENTS.md:15`), so no silent OpenCode-then-Haiku fallback is attempted. Every fallback is logged |
| **Judge J2** | OpenCode only if a preflight call succeeds. Otherwise the GPU-lane ref_grader if Wave 1 has validated it. Otherwise J2 is recorded as absent, and J1 runs 3 passes |
| **Calibration judge J\*** | An Opus-class model, plus labels from an independent non-author agent |
| **Grader inputs** | The question; the candidate answer; the reopened cited bytes; an **independent pinned evidence packet** (the adjudicated sufficient span sets and unresolved-need flags, hidden from H); a claim-level rubric. **No target answer** |
| **Rubric** | Each claim is entailed under the correct entity, scope and edition. Exact facts and task instructions are checked strictly. Partial credit is kept. **Warranted abstention** (naming the missing evidence) is credited, while confident fabrication on an unresolved need scores 0 on correctness. This covers the 10 unresolved SMOKE needs and Q24's operative text. Arm names are hidden and grading order is randomized |
| **`grade.sh` caps** | Raw judge JSON fields are used. The trailing-punctuation cap and the code-prompt `ast.parse` cap are recorded but not applied, through a frozen wrapper; `grade.sh` itself is unchanged |
| **Grader qualification** | Before the run, a 24-item stratified calibration set: valid differently-worded answers, plausible wrong-edition answers, unsupported claims with resolvable citations, warranted abstentions. Floor: J1 agrees with J\* on pass/fail ≥ 85%, MAE ≤ 1.0/10, and J1 catches ≥ 5/6 of the wrong-edition and unsupported plants |
| **Held questions** | Stored under `revision_tasks_hidden/`. Never under a path containing sealed, holdout or confirm, which lane rules would bar every agent from opening. Access is logged, and the maintainer has no access. A leakage canary string is planted |
| **Costs** | H input and output tokens (**output reported separately**), tool calls, wall time, GPU and CPU seconds for build, maintenance and query, judge tokens and fallbacks, rejected maintenance, retained history. A cost cap is declared in FREEZE |

### 3.2 Arms

All agent arms share one callable interface (§2.7).

| Arm | State behind the interface |
|---|---|
| **A**, ordinary | BM25 + Nomic isolated dense, with the strongest same-budget fusion among dedup union and RRF, chosen on fit data. Re-query after opening is allowed |
| **A-hist** (Stage 1 only) | A, plus lexical and dense scoring of the parent publication's withdrawn rows. This is the ordinary equivalent of the shadow, so withdrawal handling is compared fairly |
| **A2**, exact comparator (Stage 2) | A + hashed typed keys + the exact identity join + the typed authority register + the teacher-typed join, built from the same teacher observations and reads as R |
| **L**, eligible latent | S_iso ⊕ S_late fusion + O routing + R + shadow |
| **L−c** | L with the tested contribution removed or shammed, all else fixed. Per stage, the contribution is: Stage 0, late bank and O off; Stage 1, R off and R sham; Stage 2, each of late, O and R in turn |
| **L-1shot** (Stage 2, MuSiQue only) | L without `advance`, testing need formation |
| **C** | No tools: the memory-omitted floor |

**Rank rows** (no agent, CPU, computed in Stage 0 on the same pins and budgets):
- BM25, **BM25F and BM25 over enveloped units** (the lexical document-expansion control, `reviews/ROUND1_opus.md` M2);
- Nomic isolated and late, with BGE isolated and late as the cost twin;
- dedup union, RRF, the fusion rule;
- exact-key graph, unbound unit walk, exact bound join, O routing;
- **V1 route per bank** with raw dense, full-rank centered, rank-128 centered and **rank-128 projected-native** scores (`probes/pca_readout_audit/REPORT.md`). Each bank gets its own source-only rank-128 map, maps are never cross-applied, and the Qwen-fitted V1 map is never used on Nomic vectors.

Zero overlap is reported against the witness span *and* against witness plus envelope text, using one frozen normalizer (`bench/lexical.py`).

### 3.3 Stage 0: feasibility (32 episodes)

- **Tasks.** 8 fixed SMOKE development tasks:
  - ICICI Q8, Q23, Q24 and Q26;
  - two adjudicable MuSiQue two-hop tasks;
  - two adjudicated Dolphin tasks, not alex/057.

  IDs, source bytes, answerability and label hashes are frozen by a non-author.
- **Arms:** A, L, L−c (late and O off) and C, at the 2,048-token cap.
- **Stop on any of the following** (instrumentation checks, not results):
  - a stale or unverifiable citation (100% must reopen);
  - a broken arm;
  - any source-text bypass, or a failed restart receipt (§2.4a);
  - a failed grader qualification;
  - A failing to beat C on grounded answers. That would mean the ordinary baseline cannot consume verified evidence.

### 3.4 Stage 1: RFC 7234→9111 revision canary

This is a public development case, never held evaluation.

- **Corpus.**
  - **Sections:** the complete RFC 7234 §4.4, RFC 9111 §4.4 with its header ("Obsoletes: 7234"), and RFC 9110 §4.3.1 (origin).
  - **Distractors:** predeclared sections from the same RFCs, such as freshness and POST semantics.
  - **Appendix B** is excluded as an answer shortcut. A full-source arm that includes it is reported separately.
  - **Preparation:** verify token completeness and pin the section bytes.
- **Source events.** They are frozen before questions are authored, and the maintainer sees events and pins only.

  | Generation | Event | Kind |
  |---|---|---|
  | G0 | 7234 §4.4 + distractors | initial publication |
  | G1 | add 9111 §4.4 and 9110 §4.3.1 | source revision; full rebuild of S, O and regions |
  | G2 / G2-off / G2-sham | maintenance writes R₁; plus R₀ (off) and a permuted-endpoint R_sham, all over S₁ | fixed-source, independently pinned publications |
  | G3 | edit one distractor section | unrelated source revision |
  | G4 | withdraw 9111 §4.4 bytes | availability change |
  | G5 | restore 9111 §4.4, with identical digests | new verified publication |

  A stale-writer pair races G2 against G3 from the same parent. Exactly one may publish.
- **Questions**, authored by an independent agent before maintenance runs:
  1. **Current rule:** the 12-case grid (`derivations/RFC_AUTHORITY_ROLE_REVISION_DIAGNOSTIC.md:20-26`), asked about the current rule at G1, G2 and G5. The expected answer is the 2022 column.
  2. **Rule at G0:** the same grid asked at G0, where the 2014 column is current because 9111 does not yet exist.
  3. **Historical:** the 2014 rule, asked explicitly at G4. It is answered from the pinned 7234 bytes.
  4. **Current rule at G4:** this must **abstain**. Answering from 7234 is a false confident closure.
  5. **Collateral:** about the distractor content, across G2→G3 and G3→G4. These must not change, and must not abstain.
- **Arms.** A, A-hist, L, L−c (G2-off and G2-sham), and the V0 replay and rebuild control. Every applicable question is replayed at every generation.
- **Measured.**
  - Correct answers per question type and generation.
  - False confident closures; the canary requires zero.
  - Stale reads.
  - Delivery of 9110 §4.3.1 on the "same host, other origin" cases, compared across R₁, R₀ and R_sham.
  - The latent pre-open prediction of which edition section is surfaced, logged separately from the answer after reopening. Reopened text is not subject to the 8/12 and 10/12 bounds, so only pre-open state is scored against them.
  - Crash and concurrency fixtures on CPU.
- **Interpretation.**
  - **Lifecycle and routing feasibility** is recorded if:
    - both L and A-hist track the revision;
    - the shadow beats A-hist on G4 abstention with no extra collateral abstentions;
    - R₁ does not beat R₀/R_sham.
  - **A maintenance win** requires an answer or a complete evidence set that changes *only* with R₁ and preserves the collateral cases.
  - **An exact match:** if A2's teacher-typed join matches L on this family, the simpler exact state is retained for this function, and no latent advantage is claimed.
- **Independence.** The canary validates the fixture and grader logic. The query-blind maintenance *trial* that counts toward D-1 then repeats on a second public authority/exception family chosen by an independent agent, for example the ICICI development circular withdrawals and supersessions behind Q23/Q24/Q26, with one useful edit and one unrelated edit.

### 3.5 Stage 2: 72-task SMOKE

- **When:** only if Stages 0 and 1 pass their instrument checks.
- **Labels:** the 72 tasks with round-2 adjudicated OR-of-sufficient-sets labels and 261 source-verified spans. There is no alex/057 amendment.
- **Episodes:**

  | Run | Episodes |
  |---|---:|
  | A, A2, L, L−c, C at 2,048 tokens | 360 |
  | L-1shot on the 24 MuSiQue tasks | 24 |
  | A and L at ~13.5k tokens | 144 |
  | One repeat of A and L at 2,048 tokens | 144 |
  | **Total** | **672** |

  With 3 J1 passes this is ≈ 2,016 judge calls. Retries count against the declared cap.
- **Co-primary outcomes, paired per task:**
  - **(E)** complete sufficient-set delivery into H's opened context, split into "also found by A" and "found only through L";
  - **(G)** grounded answer credit, mean over passes, where a task counts as a win at a paired difference of ≥1.0/10.
- **Also reported:**
  - the any-critical-miss rate;
  - false exhaustion;
  - justified abstentions;
  - the zero-overlap and authority strata;
  - cost to 90/95/100% audited recall, including when a target is not reached;
  - results on all tasks and on the 62-task adjudicable denominator.
- **Gate.** Outcomes are checked in order, the first match wins, and the outcomes are therefore mutually exclusive.

  | Order | Outcome | Condition |
  |---|---|---|
  | 1 | **INSTRUMENT FAIL** | Any Stage 0 stop condition recurs |
  | 2 | **LOSS** | Net paired E ≤ −4 or net G ≤ −4 against A, or any critical-canary false closure |
  | 3 | **WIN** | (Net E ≥ +4 and net G ≥ 0) or (net G ≥ +4 and net E ≥ 0). The sign test is reported |
  | 4 | **CHEAPER AT PARITY** | \|net E\| ≤ 3 and \|net G\| ≤ 3, and L's total H tokens ≤ 0.75 × A's. This is reported as a cost result, not a mechanism win |
  | 5 | **TIE** | \|net E\| ≤ 3 and \|net G\| ≤ 3 |
  | 6 | **MIXED** | Anything else. Reported, not a pass |

- **Attribution** of a WIN:
  - It is a **latent** win only if L beats L−c by ≥ +3 net on the winning primary.
  - It is an **exact-comparator result** if A2 ≥ L on that primary. Then the simpler state is retained and the latent claim is withheld.
  - The L vs L-1shot difference attributes need formation.
- **Kill.** A LOSS, TIE or MIXED outcome at both caps means the atlas adds nothing at this scale, and this is reported plainly. The next cycle targets the failure class the loop exposes, not recall tuning.
- **Development checkpoint.** Wider development spending happens only after a SMOKE WIN or CHEAPER AT PARITY. It runs on a source-disjoint fresh panel (`DESIGN_PROGRAM.md:54`).

**What E2E-0 cannot show:** corpus-scale behaviour, generalization to independent worlds, or semantic alias value. SMOKE and the RFC canary are development panels.

---

## 4. Live directions, ranked, each with a kill test

Every direction runs as a **delta on E2E-0** (graded answers, evidence, cost) *and* as its own property test, with the property test first. BM25, dense, dedup union and RRF are always separate rows at matched opened-token budgets.

| Rank | Direction | Why this EV | Property test first | Kill test |
|---|---|---|---|---|
| **D-1** | **Role- and edition-bound relation residual R with query-blind maintenance** (peer RFC option A) | The RFC bounds prove that role-blind and edition-blind state is capped. R is the only writable latent state that can make revision more than re-indexing. It also covers conflict through modal intersection | Stage 1 canary, then the independent second family. Same-information teacher-typed join (A2); role and authority permutation; endpoint-binding counterexamples, including same-unit false paths; R₀ and R_sham | No answer or evidence set causally depends on R₁ on the second family, **or** A2 matches L with simpler state. Then retain the exact join for this function and report latent relation value as unproven |
| **D-2** | **Dual-view isolated ⊕ late bank at tight budgets, and V1 re-index** | P10 reach: zero-overlap 6→18/24, authority 4→11/16. No completeness lift; it reverses at U=20 and 2,048 tokens | Stage 0 rank rows: fusion at 2,048 tokens and U=20/100; BM25F and enveloped-BM25 controls; per-bank V1 maps with the projected-native score; windowed-source stratum; overlapping-window variant. A source-disjoint authority/exception slice is needed before late is promoted | Fusion fails to beat the best of isolated, union and RRF on complete sets at 2,048 tokens, **or** the lexical expansion control matches the zero-overlap gain, **or** gains vanish under the projected-native score. Late then stays a reach-only candidate |
| **D-3** | **Calibrated coverage and counterwitness acquisition** | The headline proof is "finds (nearly) everything". Residual and region stopping are dead. The missing case is a late exception or counterwitness under an intentionally incomplete frontier (`reviews/ROUND1_codex.md` direction order) | False-exhaustion rate per arm from E2E-0 logs. Bounded enumeration tasks with an independently auditable evidence universe, with zero-overlap and exception strata. Planted late exceptions | False exhaustion > 10% of exhaustion claims on SMOKE, or any false closure on a critical canary |
| **D-4** | **Harness-formed needs, plus Laya on candidate text as a frontier decider** | N_any ceiling of 96% and 84% on proxy labels (to be re-derived on round-2 labels). OWNER_IDEAS requires that Laya be considered; P8 closed medoids only | L vs L-1shot vs A (iterative ordinary search) at equal calls and tokens. Laya evaluating "read this?" over the fused frontier against a rank cut | Harness-formed needs recover < 50% of the round-2 N_any-recoverable misses, **or** L ≤ A on multi-hop G at equal budget (so it is ordinary iterative RAG). Laya: no gain over the rank cut at equal tokens |
| **D-5** | **Latent identity and alias: occurrence-bound O, then a latent span proposer** | O sits at parity with the exact key (55 vs 56/80) but rides on `KEY_RE` spans | (a) Occurrence-bound O vs the unit-scored ctx3 on MuSiQue, coordinated with the ops3 pilot and not duplicated. (b) Identity separation on GLiNER mid layers, using `gliner-bi-edge-v2.0`. (c) An independently built alias-rich panel with homonyms. (d) Proposer-free spans (token-window states) replacing `KEY_RE` | Bound O < 50/80 at 20, **or** 0 verified alias rescues over the exact join, **or** the proposer-free O loses more than 5/80. Then O stays regex-proposed, disclosed |
| **D-6** | **Near-duplicate scope separation and conflict detection** | ICICI Q6–Q10 sibling scopes. Conflict is a GOAL.md requirement. Agy v2 identifies the sibling false-conflict trap | Contrastive within-region sibling scoring (4 B/unit, `derivations/DERIVE_agy_v2.md` §3.2). Planted number, date and polarity twins. RFC modal intersection as a case | Precision < 50% on planted twins, or no graded change on conflict-bearing tasks |
| **D-7** | **Atlas Reader** (Round 3 identity repair; WSP and trained arms) | The owner's lead idea. The region oracle gives 54/72 | §1.1 identity test at zero SGD, arms (a)–(d) | < 77/96 identity, or < 45/72 at U=100 (max flat including Nomic late, + 3), or failure of the 2,048-token bar. Then the soft-token reader closes and the iterative reader under D-4 remains |

**Comparators, not directions:** exact typed keys, the typed authority register and the teacher-typed join. They are kept honest by being run in A2, and they never ship on the eligible path. If one beats L by a measured margin, that becomes an owner decision (§5).

**Not live** (reopening requires new property evidence against §1):
- low-rank or unit-level operators;
- region skipping;
- residual stopping and residual ordering;
- last-layer extractor latents;
- offline head keys;
- text medoids;
- prefix envelopes.

---

## 5. What we tell the owner

**What works**
- Exhaustive dense retrieval with verified reopening of source bytes works. All 261 cited spans reopened.
- Linking mentions of the same entity across documents completes 56/80 MuSiQue tasks against 29/80. **A latent version of that link, built from contextual occurrence vectors with no stored keys, reaches 55/80.**
- Late chunking lets each sentence's vector carry its document's context. It reaches far more evidence that shares no words with the question (18/24 vs 6/24) and more authority lines (11/16 vs 4/16). It does not yet complete more tasks.

**What does not work**
- Every attempt to make stored structure *semantic* beyond identity and context has failed against plain controls: the zero-SGD reader (28 vs 38/72), extractor embeddings, low-rank relation maps and geometric skipping.
- No agent has yet answered a single task with the atlas. That is the next build.

**What's next (after D5)**
1. **E2E-0 Stage 0:** 8 tasks × 4 arms, to check that plumbing, citations, the grader and the latent-only restart all hold.
2. **Stage 1:** the RFC 7234→9111 revision canary. It covers query-blind maintenance, withdrawal leading to abstention, restoration as a new publication, and stale writers.
3. **Stage 2:** the 72-task SMOKE with mutually exclusive paired gates and full cost.
4. Training stays gated. The reader Round 3 fast track continues separately.

**Decisions we need from you**
1. **Custody under non-negotiable 1.** Is it acceptable to persist, outside the latent state, source bytes, version and availability bits, byte locators, digests and the publication transaction log? None of these enters relevance scoring or authority. Our position: yes, these are custody, not structure.
2. **The ingestion span proposer.** O is currently built where a regex proposes spans, and no string is persisted. Is that acceptable until D-5 tests a proposer-free version?
3. **If a comparator wins.** If the exact typed join (A2) beats the latent arm by a measured margin on some function, may it ship as a declared companion, or must that function stay open until a latent route matches it?

---

## 6. Open items for D4 round 2

1. **MuSiQue label coupling.** The literal hop-answer proxy affects only the rank rows and E. G bypasses it.
2. **One zero-overlap normalizer** (`bench/lexical.py`) for every stratum. Keep P10's 24 zero-overlap needs distinct from the P1/ops strata of 47/40/36 (`reviews/ROUND1_codex.md` minor).
3. **Small planted denominators.** The RFC grid (12 cases × generations) and the second-family edits are small. Results are grouped by event, not reported as independent tasks.
4. **WSP root-cause figures.** The reader round-2 figures in §1.1 are taken from agy's review, not re-verified here. The sentinel should spot-check them before they are quoted elsewhere.
5. **J2 availability.** If J2 is absent, the run rests on one judge family plus the calibration gate. That limitation is stated in every result.

---

## Response to D4 round 1

The brief counted codex 3, agy 10 and opus 3 FATAL. In the review files, codex lists 2 FATAL and 7 MAJOR, agy lists 5 FATAL, 8 MAJOR and 7 MINOR, and opus lists 0 FATAL, 10 MAJOR and 9 MINOR. Every FATAL and MAJOR in the files is answered below, and the minors are answered in compact rows.

| Reviewer | ID | Severity | Resolution | Section |
|---|---|---|---|---|
| codex | F1 | FATAL | **Fixed.** One latent-only eligible arm. Typed keys, register and teacher join become [C] comparators. Custody is [S] with no route into scoring. Overview types and dates removed. Restart receipt plus same-interface L−c intervention replace B−X | §2.0, §2.1, §2.4, §2.8, §3.2 |
| codex | F2 | FATAL | **Fixed.** Composite pin with an expected-head check (NativeWorkspace pattern). Full rebuild on source revision; partial re-encoding only after exact comparison with a clean rebuild. Fixed-source maintenance changes R only. Off, sham and restored are independently pinned publications. Restoration gets a new generation. Stale-writer and crash fixtures | §2.6, §3.4 |
| codex | M1 | MAJOR | **Fixed.** Availability, authority selection and rollback are separate events. Current-rule questions abstain on withdrawal through the latent shadow. Historical questions are pinned. The RFC grid is a public canary with Appendix B excluded. The typed modal rule is comparator and grader logic only. The latent arm is credited only for what its pre-open state preserves | §2.3.5, §2.6, §3.4 |
| codex | M2 | MAJOR | **Fixed.** Stage 0 has 32 episodes with explicit stop rules. A single run matrix of 672 Stage 2 episodes and a cost cap. One interface for all arms. A and A-hist also run on revision. A distinct TIE outcome and mutually exclusive gates. Cost cannot pass as a mechanism win. L-1shot control | §3 |
| codex | M3 | MAJOR | **Fixed.** byte_verified, need_supported and frontier_exhausted are separated, with the universe rule. Evidence E is co-primary. Any-critical-miss, false exhaustion, cost to 90/95/100% recall, and both denominators (72 and 62). Bounded enumeration lives in D-3 | §2.5, §3.5, §4 |
| codex | M4 | MAJOR | **Fixed.** Prefix retired. Late is a separately attributed candidate under the tight budget. Isolated is the serving control. V1 is fed the identical banks. Nomic late is added to the reader's flat controls. "No similarity method can fix" removed | Result 1, §1.6, §2.3.2, D-2, §1.1 |
| codex | M5 | MAJOR | **Fixed.** WSP scoped to this graft, with the hypothesis labelled. ctx3 masked and rebuilt rows. Fit-selected 54/80. P7 is a routing failure, with the BGE diagnostic scoped. The spectrum claim is withdrawn. .97 is modeled. Concentration is marked plausible | §1.1–§1.5 |
| codex | M6 | MAJOR | **Fixed.** R has directional endpoints, role and edition codes, retained competitors with overflow, two bound transitions, and pre-open logging. Hash collisions are excluded from the latent path. A2 uses the same information. Role and edition shams | §2.1.5, §2.3.3–4, D-1, D-5 |
| codex | M7 | MAJOR | **Fixed.** Frozen harness, allowlist, prompt, budgets, grader versions, fallback handling and aggregation. Pinned-evidence claim-level rubric. Grader calibration gate. Envelope fields carry their own locators. New `atlas_mcp.py`. Full metering list | §2.7, §2.9, §3.1 |
| codex | minor ×2 | MINOR | **Fixed.** Denominators stated (P2 R@20 retention; P4 missed groups; P7 group vs complete; P5 289/543). Measured vs projected costs marked | §1, §2.2, §2.9 |
| agy | F1 | FATAL | **Fixed.** As codex F1. Unused status-line vectors removed with the register (now [C]). P10 stated in the sentinel's exact wording | Result 1, §2.0, §2.1 |
| agy | F2 | FATAL | **Fixed.** R is a writable latent state, and same-source interventions are compared at the fixed S₁. The revision test no longer demands ≥10/12 from dense plus regex; it compares arms instead | §2.6, §3.4 |
| agy | F3 | FATAL | **Fixed.** Exclusive gates with the cost sign corrected. Evidence-packet judge with explicit Haiku. `grade.sh` caps neutralized through a wrapper. Abstention rubric and calibration floor. Harness named and pinned. Run count recomputed. The A2 comparator added. **The alex/057 restoration is withdrawn** | §1.7, §3 |
| agy | F4 | FATAL | **Fixed.** Abstention instead of reinstatement. Expected-head publication. Immutable per-pin state. Full rebuild of coupled state. Role and edition codes in R. RFC canary | §2.6, §2.1.5, §3.4 |
| agy | F5 | FATAL | **Fixed.** The parallel-build instruction is removed. No build before D5, and no fourth probe ahead of E2E-0 | Header, §3 |
| agy | M1 | MAJOR | **Fixed.** Prefix retired. Dual-view fusion at 2,048 tokens inside Stage 0. V1 re-index check | §1.6, §2.3.2, D-2 |
| agy | M2 | MAJOR | **Fixed.** Sentinel-confirmed. 54/80 rebuilt row with its mechanism. decay=0 is BGE-only. `KEY_RE` disclosed. Recomputation removed from next steps | Result 2, §1.5 |
| agy | M3 | MAJOR | **Fixed.** 33/72 native head reported. The hypothesis is labelled. Round-2 root causes listed (flagged as not re-verified, §6.4). Round 3 bars of 77/96 and 45/72 adopted | §1.1, D-7 |
| agy | M4 | MAJOR | **Fixed.** Storage corrected (4-layer fp16, pooled rows, ~1/10). Full-ICICI O projection added. Full-scale persistence gated on D-5. Small at E2E scale | §2.2, §2.11 |
| agy | M5 | MAJOR | **Fixed.** Three coverage states. Residual ordering dropped as measured worse | §1.2, §2.5 |
| agy | M6 | MAJOR | **Fixed.** New `atlas_mcp.py`. Overview types removed. Handles bound to the pin | §2.7 |
| agy | M7 | MAJOR | **Fixed.** Bound vs unit join distinguished (bound is unmeasured). Failure-mode and scaling sections added | §2.3.3, §2.10, §2.11 |
| agy | M8 | MAJOR | **Fixed, with a ranking rebuttal.** Agy's R-0 (backbone) is folded into E2E-0 as a design element, because it is a prerequisite, not a direction. D-1 role, edition and modal R. D-2 dual view. D-4 attributed against iterative A. D-6 scope separation. The register demoted to a comparator. D-7 aligned | §2.6, §4 |
| agy | m1–m7 | MINOR | **Fixed.** 105–106/160. Triple keying is a design limit, with checkpoints named. Rank triples by encoder (`probes/envelope/REPORT.md:20`). Z scale bytes (770 B/unit Nomic). ops line re-anchors, §-ref removed, `../` path. PCA clarification. alex/057 | §1, §2.1, §2.2 |
| opus | M1 | MAJOR | **Fixed.** Late is in the eligible arm as a second view. Budget dependence is a design constraint. Result-first and §5 updated | Result, §2.1.3, §5 |
| opus | M2 | MAJOR | **Fixed.** BM25F and enveloped-BM25 rows in Stage 0, plus zero overlap against witness plus envelope | §3.2, D-2 |
| opus | M3 | MAJOR | **Fixed.** L vs L−c isolates the latent contribution under one interface. A2 is the exact comparator | §3.2 |
| opus | M4 | MAJOR | **Fixed.** E is co-primary and split into found-also-by-A and found-only-by-L. Strata with one normalizer. False exhaustion | §3.5, §2.5 |
| opus | M5 | MAJOR | **Fixed.** Caps of 2,048 and ~13.5k tokens replace the arbitrary 6,000 | §3.1 |
| opus | M6 | MAJOR | **Fixed.** The revision stream needs effects that re-indexing cannot fake (shadow vs A-hist, R-only changes). Abstention instead of rollback. A runs on revision. Expected-head publication | §2.3.5, §2.6, §3.4 |
| opus | M7 | MAJOR | **Fixed.** Every query-path item is classed. Spans, IDF, live bit and successor following are handled (IDF and successor are gone from L; the live bit is [S] custody) | §2.0, §2.8 |
| opus | M8 | MAJOR | **Fixed.** Condition 4 amended. Latent-first identity (O) is the default. The owner question is reframed around custody, the proposer and comparator wins | §2.0, §5 |
| opus | M9 | MAJOR | **Fixed.** H pinned and distinct from the judges. A repeat run for A and L. A paired ±4 gate. An abstention rule. The calibration gate moved into feasibility | §3.1, §3.5 |
| opus | M10 | MAJOR | **Fixed.** D-3 calibrated coverage, measured free from E2E logs | §2.5, D-3 |
| opus | m1–m9 | MINOR | **Fixed.** Encoder labels. Sentinel-confirmed status. The rebuild rule replaces incremental patching. N_any re-derivation. Round 3 bars plus arm (d). The projection line is `probes/space/REPORT.md:3` (it is in that summary paragraph). alex/057 dropped instead of adjudicated. The held-task folder is renamed. Nomic late cost uses the measured 0.92× and 54.3 s | §1, §2.6, §2.9, §3.1 |
| sentinel 1146Z | item 3 | FIX | **Fixed.** The exact P10 wording is used in Result 1 and D-2. "Reach signal, not completeness lift" | Result 1 |
| sentinel 1146Z | item 4 | FIX | **Fixed.** (a) Hs/Hd is sentinel-confirmed. (b) Background collapse is labelled a hypothesis. (c) D-2's kill-clause result is recorded: prefix +1/+2 fail, Nomic late +4 pass, BGE late +2 fail | §1.1, §1.5, §1.6 |
| sentinel 1146Z | item 5 | FIX | **Adopted.** The reader bar is max(flat including Nomic late) + 3 = 45/72 | §1.1, D-7 |
| peers 12:13–12:45Z | abstention | — | **Adopted.** Withdrawal never reselects. The latent shadow implements abstention. Restoration is a new pin. Rollback is explicit | §2.3.5, §2.6 |
| peers | encoder/map pairing | — | **Adopted.** One Nomic snapshot, prefixes and query vectors across both banks. A source-only rank-128 map per bank. No cross-application and no Qwen map | §2.1.3, §3.2 |
| peers | PCA query centering | — | **Adopted.** Raw, full-rank centered, rank-128 centered and rank-128 projected-native rows per bank. No compression claim if the gain disappears under the full-dimensional control | §3.2, D-2 |

---

## Plain-words summary

- **Verdict.** This revision answers every FATAL and MAJOR issue from the three round-1 reviews.
  - **Main structural change:** the system that serves answers now stores only latent state. That state is:
    - two Nomic vector banks, isolated and late-chunked;
    - contextual occurrence vectors with no stored keys;
    - a relation residual that only query-blind maintenance writes.
  - **What stays outside the serving path:**
    - exact keys and the typed authority register become comparators;
    - custody data stays as declared scaffolding.
  - **Revision** follows the peer single-history publication with an expected-head check, and withdrawing a current authority produces an abstention.
  - **Build status:** nothing is built before D5.
- **Key numbers.**
  - Flat Nomic dense: 38/72. BGE: 37/72. Zero-SGD reader: 28/72. Region oracle: 54/72. Adjudicable ceiling: 62/72.
  - P10 late chunking: zero-overlap 6→18/24 and authority 4→11/16. Complete sets 38→42/72, not significant (+7/−3, p=.17), and reversing at U=20 and 2,048 tokens.
  - Identity: exact 56/80, latent occurrence states 55/80, off 29/80. Rebuilt same-key 54/80.
  - RFC bounds: 8/12 and 10/12.
  - E2E-0: 32 feasibility episodes, the RFC canary over 6 generations, and 672 SMOKE episodes.
  - GPU training spent: 0.0 h.
- **File written.** `experiments/atlas_lane/design/DESIGN.md` (this file), and nothing else.
- **Suggested next step.** Run D4 round 2 on this revision. In the meantime, the sentinel should spot-check the reader round-2 root-cause figures quoted in §1.1. Build E2E-0 only after D5.
