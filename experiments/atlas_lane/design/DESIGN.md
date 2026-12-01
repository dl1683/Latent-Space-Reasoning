# Atlas lane · D3 system design, revision 2 (response to D4 round 2)

Phase D3 of [DESIGN_PROGRAM.md](../DESIGN_PROGRAM.md). Revision 2 was written 2026-12-01 by the Opus delegate, who also wrote revision 1. It responds to:
- D4 round 2 ([codex](reviews/ROUND2_codex.md), [agy](reviews/ROUND2_agy.md), [opus](reviews/ROUND2_opus.md));
- sentinel [11:46Z](../sentinel/SENTINEL_20261201T1146Z.md) items 3–4 and [12:45Z](../sentinel/SENTINEL_20261201T1245Z.md) item 6;
- the peer corrections in [PEERS.md](../PEERS.md) (11:47Z–14:10Z);
- the peer derivation [`E2E0_CRITICAL_PATH_RELATION_ADMISSION.md`](../derivations/E2E0_CRITICAL_PATH_RELATION_ADMISSION.md) (78964411);
- the peer DESIGN.md hunks from d6fe44df and 7369bb89, which are merged back in (§1.6, D-2 encoder/map pin).

Notes on this revision:
- **Base text.** Revision 1, SHA-256 `0f663c06…bbec86e3`, the bytes all three round-2 reviewers read.
- **Nothing was run, built or committed** in writing it. The only file written is this one.
- **Build status.** At ~08:50 EST the owner authorized building E2E-0 now, in parallel with this review (`DESIGN_PROGRAM.md`, "Owner decision"). The builder works under `e2e0/`. The section below lists what changes for that build. Everything else remains under the D4/D5 loop.
- **Citations.** Paths are relative to `experiments/atlas_lane/` unless another root is given.
- **Repair-cap note** (CLAUDE.md §2.7.7; `design/reviews/ROUND2_opus.md` verdict). This is the last full repair round before an owner escalation. Every change is written to be diff-checkable against the reviewers' lists. The response table is at the end.

---

## E2E-0 changes (apply these to the build in `e2e0/`)

This list is ordered by when the build hits each item. Section references point to the full specification.

| # | Change | Replaces | Section | Reviewer |
|---|---|---|---|---|
| 1 | **The `cap3/blk20` fusion rule is deleted.** In Stage 0, L is **`RRF_k60(S_iso_raw, S_late_raw)`**: no document cap, no `document_id`, raw full-dimensional Nomic scores, ties broken by unit index. L−c is S_iso alone. Measured: the cap scored 39/72 at U=100 and 22/72 at 2,048 tokens, below union (23) and RRF (24) | §2.3.2 cap rule | §2.3.2 | all three |
| 2 | **O, R and the withdrawal shadow are off in Stage 0.** O on Nomic has never been built or measured (`probes/ops/REPORT.md:161`). R has no qualified writer yet. Stage 0 tests the harness, grader, citation reopening and one numeric contribution (late) with a same-interface ablation | L = fusion + O + R + shadow | §3.3 | codex M1, agy F1 |
| 3 | **Arm A is fixed a priori as `RRF_k60(S_iso_raw, BM25_env)`**, where BM25 runs over enveloped units (unit text plus its source title and revision line), and the harness may re-query. There is no "fit data" selection, because SMOKE has no fit split | "strongest of union/RRF on fit data" | §3.2 | agy F3.2, M2.4 |
| 4 | **Packet-replay arm P is added** (8 more episodes in Stage 0): H receives the independently verified sufficient evidence packet directly, under the same cap. Stage 0 therefore has **40 episodes** (32 + 8) | none | §3.2, §3.3 | codex M1, agy M6.3 |
| 5 | **The "A beats C" stop is replaced by an instrument stop on P.** If P fails to beat C by ≥2 tasks on G at the paired ≥1.0 step, the grader or harness cannot use evidence. A vs C is reported, not gated | `:550` | §3.3 | codex M1, opus §4 |
| 6 | **The `grade.sh` wrapper is replaced by `e2e0/e2e_grade.py`,** a frozen direct judge adapter. It keeps the judge's raw JSON, logs mechanical checks in separate fields without mutating scores, and has a frozen claim→score map, aggregation, J2 role and failure rule. `grade.sh` overwrites scores at `:349-357`, so no wrapper can recover the raw values | `grade.sh` caps wrapper | §3.1 G-block | all three |
| 7 | **The harness invocation is pinned** with flags that exist (`claude --help` was checked): `claude -p --model <id> --tools "" --strict-mcp-config --mcp-config e2e0/atlas_mcp.json --allowedTools "mcp__atlas__*" --no-session-persistence --output-format json`, run from an empty working directory with no CLAUDE.md. **There is no temperature flag**, so sampling is the declared default and the repeat run measures variance. The **12-call cap and the token budget are enforced inside `atlas_mcp.py`** | "Temperature 0, ≤12 calls" | §3.1 | agy F4.2 |
| 8 | **Interface.** One `atlas_` prefix for every tool. `atlas_advance` gains `bridge?`. `atlas_read_exact` takes a **token** budget metered server-side with the tokenizer `reader/score_round2.py` uses for P10's 2,048-token budgets (hash in FREEZE), and metadata envelopes count. Repeat reads are charged. An over-budget read is **refused whole**, never truncated. Handles stay valid inside their bound immutable pin; forged or cross-pin handles are refused | §2.7 | §2.7 | agy M4, m6 |
| 9 | **Truncated cached rows** (69 Dolphin and 5 MuSiQue Nomic isolated rows): on SMOKE they are admitted with a `truncated` custody flag, and any truncated unit inside the candidate universe forces `OPEN`. Stage 1's new micro-corpus enforces strict refusal | `:247` blanket refusal | §2.1.2 | agy M3 |
| 10 | **Coverage states:** with `UNCALIBRATED` thresholds the only possible status is `OPEN_UNCALIBRATED`; it can never report exhaustion. False exhaustion is counted over **unsatisfied needs**, not unread alternative spans | §2.5 | §2.5 | agy M5, codex M4 |
| 11 | **Stage 1 is split.** **1a (lifecycle)** can be built now: a serialized single-history event table, the new withdrawal handling, A-hist with equal history access, C (parametric prior) and V0. **1b (R)** waits for the R writer in §2.6.1. The RFC grid has **6 cases per edition**; the 8/12 and 10/12 bounds apply to **pre-open action-class predictions** scored on one pin that holds both editions | §3.4 | §3.4 | all three |
| 12 | **The withdrawal shadow is replaced.** There is now a **pin-scoped withdrawal ledger** that persists until restoration, joint live-plus-withdrawn scoring, and an identifier-only return. **Abstention is decided by the harness from opened text**, never by similarity to a withdrawn source. G4 withdraws only 9111 §4.4 and leaves its header, which says "Obsoletes: 7234", available as the supersession witness | §2.3.5 | §2.3.5, §2.6 | all three |
| 13 | **Stage 2 gates** gain a paired mean noninferiority floor (mean ΔG ≥ −0.25/10 for WIN and CHEAPER AT PARITY; mean ΔG ≤ −0.5 is a LOSS). CHEAPER AT PARITY now requires net E ≥ 0 and net G ≥ 0. A critical subset is defined. The episode count is restated with one L−c and P: **744** | §3.5 | §3.5 | all three |

Stage 0 and Stage 1a need only items 1–12. Stage 1b needs §2.6.1. Stage 2 needs item 13 and the precheck in §3.5.

---

## Result first

1. **No latent mechanism has yet beaten a plain control on a task outcome.** No graded answer has been measured in this lane at all; E2E-0 is the first.
   - **Four latent mechanisms failed against their own controls on evidence reach:**
     - the zero-SGD WSP Atlas Reader;
     - last-layer extractor latents;
     - low-rank operators;
     - sound region skipping.
   - **P10 late chunking is a reach signal, not a significant completeness lift.** In the sentinel's wording (`sentinel/SENTINEL_20261201T1146Z.md:65`): "Nomic late chunking passed P10's frozen U=100 gate. It reaches many more zero-overlap and authority needs, 18/24 against 6/24 and 11/16 against 4/16. Complete sets move from 38 to 42/72 at U=100, but the change is not significant (+7/−3, p=.17), is all from ICICI, and reverses at U=20 (−5) and at 2,048 tokens (−1)."
     - The p-value is a one-sided sign test (two-sided .34).
     - Isolated encoding stays the default (`probes/envelope/REPORT.md:5-7`).
     - P10 measures retrieval with context from each source. It does not measure a joint-corpus index, relation binding or revision (peer, d6fe44df).
   - **Newest component evidence** (agy 13:11Z §1.2, CPU over the frozen P10 banks; development measurements):
     - V1 rank-128 PCA drops late from 42 to 37 (centered) and 36/72 (projected-native);
     - lexical document expansion (`bm25_envelope`) matches late on ICICI authority (12/16 against 11/16) but not on zero-overlap (5 against 18/24 pooled);
     - about half of late's ICICI zero-overlap reach (6/11) is genuinely late-only, from local checklist context.
2. **The one large relation effect is identity, and its latent form is at parity with the exact form.** On MuSiQue with BGE-small:
   - exact-key graph: complete@20 from 29/80 to 56/80 (+27/−0);
   - layer-3 contextual occurrence states, with no key strings in the join: 55/80, which is +26/−0 over off and +5/−6 (p=1.0) against the exact key (`probes/ops/REPORT.md:46-50`).
   - **Sentinel-confirmed attribution** (`sentinel/SENTINEL_20261201T1045Z.md:57-71`):
     - 60.0% of the latent links are same-key;
     - a same-key mask with the original eligibility gives 59/80, while rebuilding same-key eligibility gives 54/80. The 59 is post hoc and also reflects eligibility and degree normalization, so it is not a pure same-key number;
     - different-key links alone give 35/80.
   - **The honest statement:** identity-carrying links give 54–59/80, and different-surface links are net-harmful in combination. The spans were proposed by the `KEY_RE` regex. These are proxy-label retrieval results, so neither equivalence nor an alias gain has been measured.
3. **The measured headroom is in three places:**
   - **need formation** (oracle next-need text, on proxy labels);
   - **document context**, partly recovered by late chunking and partly by lexical envelope expansion;
   - **authority and edition selection.** The RFC 7234→9111 diagnostic proves that role-blind and edition-blind *action classifiers* are capped at 8/12 and 10/12 (`derivations/RFC_AUTHORITY_ROLE_REVISION_DIAGNOSTIC.md:20-28`).
4. **What changed in revision 2:**
   - **Fusion is custody-free plain RRF.** No document cap.
   - **Withdrawal surfaces identifiers; it does not decide authority.** The harness decides abstention from opened text and a retained supersession witness.
   - **R has a concrete specification:** a teacher-proposed and independently validated writer that produces witness-conditioned ordered assertions, a read formula, a rebuild rule and a same-information A2 (§2.6.1).
   - **A direct judge adapter** replaces the `grade.sh` wrapper.
   - **Stage 0** carries one numeric contribution plus a packet-replay control.
   - **Stage 1** is split into lifecycle (1a) and R (1b).
   - **Stage 2 gates** carry a mean noninferiority floor.
5. **Owner decisions remaining (§5):**
   - whether custody scaffolding and an ingestion-time span proposer are acceptable;
   - **new:** whether a construction-time teacher that writes R (with its strings discarded) is acceptable under non-negotiable 1.

---

## 0. Evidence consumed

| Source | What it settled |
|---|---|
| `DESIGN_PROGRAM.md` | Non-negotiables; failure modes and scaling (§2.10, §2.11); the owner decision to build E2E-0 now and run reader round 4 in parallel |
| `OWNER_IDEAS.md` | GLiNER-family extractors; Laya as decider (D-4); Atlas Reader (D-7); WSP before SGD |
| `derivations/DERIVE_opus_v2.md:35-46` | Operational latent definition; condition 4 amended in §2.0 |
| `derivations/FIRST_END_TO_END_REVISION_BACKBONE.md` (peer, 9d42a99c) | One composite pin; staged validation with expected-head CAS; full rebuild on source revision; R-only fixed-source maintenance; restoration as a new publication; "if extraction cannot retain predicate/role, don't substitute entity similarity" |
| `derivations/RFC_AUTHORITY_ROLE_REVISION_DIAGNOSTIC.md` (peer, 9addd02a) | The 12-case grid, 6 per edition; action-class bounds 8/12 and 10/12; modal action sets and intersection; withdrawal leads to abstention; Appendix B is a shortcut |
| `derivations/E2E0_CRITICAL_PATH_RELATION_ADMISSION.md` (peer, 78964411) | Defer standalone D-2; isolated is the default and late is scored separately; R admission = witness-conditioned ordered assertions with alternatives, independent validation, no per-pair dedup, and the same admitted proposals for A2; packet replay; the remaining joint-context gap |
| `probes/pca_readout_audit/REPORT.md` (peer, 09374bf6) | s_proj = s_center + z_iᵀBᵀμ + qᵀμ. Relative to projected-native, V1 centering **subtracts** the row bias z_iᵀBᵀμ (plus a constant qᵀμ). A projected-native score is required |
| `probes/envelope/REPORT.md` (P10), sentinel 1146Z | Late vs isolated vs prefix; the budget reversal; the exact wording rule |
| `reviews/agy_review_20261201T1311Z.md` §1.1–1.2 | CPU fusion, PCA and `bm25_envelope` rows on the P10 banks; the crowding measurements (ICICI unique docs@20 10.58→5.33) |
| `reviews/codex_review_20261201T1311Z.md` | V1 cache-key collision and local-ID merge defects |
| P1–P9 probe reports | §1 |
| `reader/FIX_ROUND2.md`, `reader/reviews/ROUND2_agy.md`, `reader/reviews/ROUND3_*` | WSP failure and its root-cause ledger. The six round-2 figures were verified by agy round 2 m7; only `oracle_region = 54/72` lacks a standalone receipt. Round 3 hit the 3-round stop, and round 4 was authorized by the owner |
| Sentinel 1045Z, 1146Z, 1245Z | Hs/Hd recomputation; 59 vs 54; hypothesis wording; the reader K2 bar |
| Issue #6 through 14:10Z | Peer agreement: no standalone D-2; isolated default; R admission contract |
| Sutra `f2_hybrid_memory`, `f3_pretrained_codec` | Gist loses particulars (0/18); authored roles reconstruct (7/8), but latent rollouts fail (0/30). This keeps verified reading and composition tests separate |

**Curated board 42f4aec6.** I ran `bb_list` (1,237 entries).
- Prior evidence that bears on this revision:
  - e619, "selection … largely solved; using it is not". This motivates arm P;
  - e698, the Haiku judge misreports length, so length stays out of the rubric;
  - e278, the OpenCode free tier is unavailable, so J2 is not OpenCode;
  - open signal s23, whether `ref_grader` can be trusted.
- No entry covers atlas withdrawal, late chunking or RFC revision.
- `bb_synthesis` is too large to return (94.5k characters, per the opus round-2 review).
- I wrote nothing to the board. Candidate entries for the scout are listed in the summary.

---

## 1. Post-mortems: what broke, why, and the direct test of the broken property

Each closure is scoped to the family that was actually tested.

### 1.1 The WSP Atlas Reader (zero-SGD soft-token reader)

- **Result.** All 7 frozen gates failed (`reader/FIX_ROUND2.md:4, 26-36`). Complete sets at U=100:

  | Arm | Complete /72 |
  |---|---:|
  | Joint WSP | 28 |
  | Matched-independent | 27 |
  | Norm-matched random bridge | 30 |
  | Unfitted native typed-choice head | 33 |
  | Flat dense (Nomic, S1) | 38 |

  The unfitted head and the random bridge both beat the fitted graft, so the closed-form fit made things worse.
- **What was measured.** On 58/96 sampled regions, the wrong witness's scored-slot state is closer to the true text than the true witness's is (medians .8869 true and .8896 wrong). That isolates a failure of witness discrimination at the measured slot.
- **Labelled hypotheses, not measurements:** loss in the input space, and collapse toward a generic background vector (`sentinel/SENTINEL_20261201T1045Z.md` item 2).
- **Root-cause candidates** (`reader/reviews/ROUND2_agy.md`; verified by agy round 2 m7):
  - underdetermined ridge fits (512 < 768; 324 < 1,024), with ‖W‖_F = 2,432 at L14;
  - witness invisibility (64.0% of SMOKE needs are never their region's max-dense witness, against 94.1% in TRAIN);
  - symmetric pooling;
  - Voronoi seeds against k-means regions;
  - 50 fit tasks against a floor of 60;
  - region-lift cap at 54/72.
- **What broke, scoped.** *This graft, through this slot*, did not preserve witness identity.
- **Direct property test (precondition for any retry).** A zero-SGD witness-identity test:
  - centered cosine and in-atlas top-1 identification against k=7 same-region, same-type distractors;
  - measured in the input space, the projected space and the scored layer;
  - arms: (a) pooled code, (b) multi-slot codes, (c) ModernBERT token embeddings of a ≤32-token excerpt, (d) late-chunked unit states.
- **Round 3 bars:**
  - true beats wrong on ≥77/96 regions;
  - SMOKE complete ≥ max(all flat controls including Nomic late) + 3 = **45/72**, with ≥18/24 zero-overlap, at U=100;
  - at 2,048 tokens, ≥ **28/72**, which is max(S1 and P10 flat rows, 25) + 3 (agy round 2 M6.2).
- **Status.** Reader round 3 hit the 3-round stop, with all three reviews BLOCKED and 0.0 GPU-h spent. The owner authorized one round 4 in parallel (`DESIGN_PROGRAM.md`). It stays off the E2E dependency chain.

### 1.2 Low-rank latent operators and residual stopping

- **Low-rank operators.**
  - Closed-form L at rank 16, 64 and d never beats operator-off beyond noise across 4 panels × 2 encoders. On MuSiQue BGE the range is .637–.644 against off .644 (`probes/ops/REPORT.md:90-94`).
  - Per-hop relative fit error is .61–.97 (`:96`).
  - The compressed store at rank 16 keeps .30 (`:97-99`).
  - In the peer lexical world, rank-32 PCA (51/59) beat random (13–20/59), and also exact full-rank prop-off (38/59) and 2-step (48/59). *What failed is operator-aware propagation adding nothing over static PCA*, not compression as such (`probes/low_rank_operator_and_stopping/REPORT.md:27-40`).
- **What broke.** The tested linear transition operators did not fit the relation and did not help tasks.
- **Still closed exactly:** a unit-level PᵀWP cannot represent which mention is joined (`derivations/RELATION_BINDING_BEFORE_PROPAGATION.md:17-19`).
- **Residual stopping** is closed as a coverage certificate:
  - 3/59 stops at τ=.1 were incomplete;
  - 1/59 stopped at a residual of 2.18e-16 while a required source was unread;
  - the peer kernel left missing links in 126/426 stopped cases.
- **Residual ordering** is dropped, because it is worse on every panel (`probes/ops/REPORT.md:130`).

### 1.3 Latent region skipping (P3)

- **Result.** 0 unsound tasks, but the largest sound skip is 28% at 2.85× the flops of a full scan. The minimum *modeled* flop fraction is .97 (`probes/ops/REPORT.md:105-106`).
  - The centroid heuristic drops recall to .60–.69.
  - The sphere bound skips 0% (`probes/extract_decide/REPORT.md:127`).
- **What broke.** The bounds are too loose to exclude units at a profit. Concentration of measure is plausible, but the slack was not measured.
- **Status.** Closed for compute saving.

### 1.4 Off-the-shelf last-layer extractor latents (P7)

- **Result.** An extractor-routing failure at 20 reads:
  - all latent arms reach 384–386/612 localized against dense 385;
  - on MuSiQue, 105–106/160 against dense 105 and kNN 106 (`probes/extract_decide/REPORT.md:28-43`).
- **Edge attribution.** 89.8–98.6% of latent edges link different surfaces. This is an attribution diagnostic. It does not label individual edges false without semantic adjudication.
- **"Type dominates identity"** was measured on BGE layers (layer 12: same-key .71 below different-key p90 .86; layer 3: .88 against .73), not on GLiNER.
- **Extractor readout loss** (peer, 78964411). Relex dedups by ordered pair before its 8-row cap, and GLiREL keeps one class per pair (`probes/extract_decide/p7.py:114-127, 179-199`). The persisted proposals lose competing claims. This constrains §2.6.1.
- **Cost lesson.** GLiNER exact spans give 119/160 groups against flat Nomic 118/160. GLiNER would cost 28.3 h on full ICICI (projected).

### 1.5 The ops relation gain (ctx3): what it is

Numbers on MuSiQue with BGE-small, complete@20 (`probes/ops/REPORT.md:44-56`; sentinel-confirmed):

| Arm | Complete@20 /80 |
|---|---:|
| off | 29 |
| exact key | 56 (+27/−0) |
| ctx3 full | 55 (+5/−6 vs exact key, p=1.0) |
| same-key mask, original eligibility | 59 (post hoc) |
| same-key rebuilt eligibility | 54 |
| different-key only | 35 |
| shuffled bindings | 27–30 |

- **Fit selection.** The fit-selected Nomic+key control is 54/80. decay=0 is the BGE headline setting only.
- **Assumptions that broke:**
  - that contextual similarity supplies aliases (0/5 ctx-only rescues were aliases, per agy's adjudication);
  - that the relation was latent end to end, when the spans are `KEY_RE`-proposed (`probes/ops/ops_probe.py:67, 703-715`).
- **`KEY_RE` limit, newly relevant.** It matches capitalized words and digit codes only, so it cannot propose lowercase "origin" (RFC 9110 §4.3.1). The span path for R must not depend on it (§2.6.1).
- **O on Nomic is unbuilt** (`probes/ops/REPORT.md:161`). The 55/80 is a BGE-small, pooled, unit-scored number.

### 1.6 P10 provenance prefix and late chunking

- **Result.**
  - Both prefix arms failed the frozen gate: BGE 37→34/72, Nomic 38→37/72, ICICI attended tokens ×3.79, and Loong 4→0 and 2→0.
  - Against revision 0's D-2 kill clause ("ICICI complete sets rise by <3/24"): the prefixes fail at +1 (BGE) and +2 (Nomic); Nomic late passes at +4; BGE late fails at +2. **This is recorded as a result.**
- **What broke.** This prefix recipe and its promotion gate. *Short-unit dilution* is an explanation to test, not a measured cause. Pooling, clipping, source priors and rank competition also vary (codex round 2 minor).
- **Peer wording (d6fe44df), merged.** "P10 supports carrying Nomic late chunking forward only as a reach candidate … Keep isolated encoding as default. P10 measures retrieval with context from each source, not a joint-corpus index, relation binding or revision."
- **Dolphin is structural.** P10 has one unit per source on Dolphin (`probes/envelope/REPORT.md:23`), so late chunking *cannot* change Dolphin. "No Dolphin change" is not evidence about context. The Dolphin 2,048-token gap is lexical: BM25 and RRF(iso, BM25) complete 14/24 against 9/24 for every Nomic arm (agy 13:11Z §3.2).
- **Lexical expansion control, now measured** (agy 13:11Z):
  - 14/14 ICICI zero-overlap needs share words with their parent document;
  - `bm25_envelope` reaches 12/16 ICICI authority against late's 11/16;
  - on pooled zero-overlap, late keeps 18/24 against `bm25_envelope`'s 5/24.

  Late's authority reach is largely a lexical header broadcast. Its zero-overlap reach is partly genuine local context (6 ICICI needs are late-only).
- **Authority-predicate note** (codex round 2). The P10 runner pooled the authority predicate across SMOKE, but the protocol says ICICI. The ICICI-only recompute gives Nomic 4/10/11, so the headline is unchanged.

### 1.7 Other closed routes

| Route | Measured result | Status |
|---|---|---|
| Offline pooled LM head keys | 54 and 35 of 612 localized at 100 reads | Closed for isolated encoding |
| Generic LM pooling; SONAR as retriever | 20.6% and 52.5% localized@100 | Closed; SONAR stays a codec |
| Laya on text medoids (P8) | 0/90 obligations had a gold-bearing medoid | Medoids closed; **Laya on candidate text is not closed** (D-4) |
| Whitening as default metric | 124/137 vs 108/137 | Not adopted |
| Unit-level multi-hop walk | Exact counterexample | Closed |
| Restoring the Dolphin alex/057 need | The fact is unrelated | **Withdrawn** |
| `cap3/blk20` dual-view fusion (revision 1) | 39/72 at U=100 (ICICI 12→9/24 against uncapped); 22/72 at 2,048 tokens, below RRF 24 and union 23 (agy round 2 F3, CPU) | **Closed.** It also routed on custody `document_id` |
| V1 rank-128 PCA as the late-bank readout | 37/72 (centered), 36/72 (projected-native) against raw 42/72 at U=100; zero-overlap 18→8 and 16 | **Not promoted.** Compression stays a rank row only |

---

## 2. The design: Atlas Observation World (AOW v2)

### 2.0 What "latent" means here, and the honest boundary

| Class | Meaning | May it score relevance or decide authority? |
|---|---|---|
| **[L] latent** | Numeric state in, or acting on, an encoder space | Yes. This is the only class that ranks on the eligible arm's query path |
| **[C] comparator** | Exact typed keys, the typed authority register, teacher-typed joins, BM25 indexes | Only inside comparator arms |
| **[S] custody** | Source membership, versions, availability history, byte locators, digests, publication manifest and transactions | **No ranking, no authority.** Custody may (i) decide which bytes exist and may be opened in a pin, and (ii) *report* availability facts, such as "source version v existed at ancestor g and is unavailable now", as identifiers. It never reorders, filters or reweights live candidates |
| **[I] ingestion and maintenance scaffold** | The segmenter, the span proposer (`KEY_RE`), and the construction-time R teacher and validator (§2.6.1). They decide *where* state is pooled and *which* assertions are written. Nothing they emit persists as a string or key on the eligible arm | No query-time role. Disclosed |

**Changes from revision 1 that enforce this boundary** (codex M5, agy M7, opus M1):
- the fusion cap that used `document_id` is deleted;
- O no longer excludes same-document targets. It excludes only the seed's own unit, which is handle identity and not source metadata;
- the withdrawal path surfaces identifiers only (§2.3.5).

**Latent test.** A component is [L] iff:
1. it is numeric state in, or acting on, the query encoder's space;
2. it is used algebraically;
3. it generalizes to inputs not enumerated at build;
4. its ablation costs recall or answers that the *other eligible [L] channels* do not recover.

When a comparator matches the latent result, we report that the simpler exact state suffices.

**Status.**

| Component | Status |
|---|---|
| S_iso | [L], measured on reach |
| S_late | [L], a reach signal; no completeness lift |
| O, layer-3 occurrence identity | [L], measured on **BGE only** (55 vs 56/80). Unbuilt on Nomic |
| R | [L] candidate. Its writer is teacher-assisted [I], so whether it adds value is exactly what L vs A2 measures |
| Withdrawal ledger | [S], reports identifiers only, and is **not credited as latent authority handling** |

**Undeclared consequence of latent-only, now declared** (opus M2). L has no exact-surface channel, because BM25 is [C]. On Dolphin at 2,048 tokens that costs 5/24 tasks before any latent mechanism acts. §3.5 adds a precheck and a latent surface candidate (S_tok), and D-5 owns the long-term fix.

### 2.1 Ingestion (query-blind)

1. **Pin the source** [S]: content-address every byte and record the generation and its parent.
2. **Segment** [I] into sentence or turn units with half-open byte spans. A parser failure falls back to byte windows flagged `unsupported`.
   - **Truncation.** It is checked against token-ID completeness.
     - *New ingestion* (the Stage 1 micro-corpus and fresh families): truncated rows are refused.
     - *Pre-cached SMOKE banks* (69 Dolphin and 5 MuSiQue truncated Nomic isolated rows, `probes/envelope/REPORT.md:161-163`): rows are admitted with a `truncated=True` custody flag. A truncated unit in the candidate universe forces `OPEN` (§2.5). Every arm shares the same roster.
3. **Dense banks [L].** One frozen Nomic Embed Text v1.5 snapshot, weights, remote-code revision, `search_document:` and `search_query:` prefixes, and normalization (`probes/envelope/FREEZE.json`).
   - **S_iso:** each unit encoded alone.
   - **S_late:** source-local late chunking with 2,048-position windows.
   - **Storage:** int8 with a per-row fp16 scale, 770 B/unit.
   - **BGE-small:** a cost twin, in rank rows only. Late Nomic is never compared against isolated BGE, because that confounds pooling with encoder choice (peer, 7369bb89).
4. **Occurrence states O [L]**, built only after D-5(a) qualifies them. Each row holds a layer-k contextual span state (int8), an opaque occurrence address, and the unit address and byte span [S]. No key string or hash is persisted.
   - **Span proposal:** `KEY_RE` [I] for identity routing. R endpoints get O rows on demand at teacher-proposed spans (§2.6.1), which is how lowercase anchors such as "origin" exist.
   - **Layer and threshold:** chosen on Nomic by D-5(a), on development data only. The BGE values (layer 3, θ=0.7) do not transfer by assumption.
5. **Relation residual R [L candidate]**, separately versioned. Its contents are in §2.6.1. It starts empty.
6. **Overview regions [L].** Spherical k-means on S_iso, used for overview only.

**Comparator-only builds** [C], from the same pin:
- the hashed typed-key channel (P5: 289/289 of the gold pairs that share a key, out of 543 labelled pairs, at 0.0147% collision FPR);
- the typed authority register;
- **A2's typed assertion table, built from exactly the admitted assertions R receives** (§2.6.1);
- BM25, BM25F and `BM25_env` (BM25 over enveloped units).

**Not ingested:** low-rank operators, region bounds, residual bases, head keys, all-pairs tensors, any persisted link table.

### 2.2 The persistent state

| Object | Class | Size basis (measured / *projected*) | Value measured? |
|---|---|---|---|
| S_iso (Nomic int8) | L | 770 B/unit; *~3.64 GB at 4.73M ICICI units* | Yes, reach (38/72 at U=100) |
| S_late (Nomic int8) | L | Same; *~3.64 GB* | Reach signal only |
| O | L | BGE cache `spans.npz` 99.2 MB for 23,827 pooled rows (4 layers fp16). One int8 layer ≈ 9.2 MB + 0.8 MB. *Full ICICI ≥ 8.37M rows ⇒ ≥ 3.43 GB (BGE) / ≥ 6.6 GB (Nomic)* | BGE only |
| R | L candidate | Bounded by maintenance: assertions × (3 × 768 + 2 × O row + locators) int8, ≈ 4 KB per assertion | Untested |
| Overview regions | L | K × d | Overview only |
| Custody: manifest, locators, digests, **availability history** | S | ICICI bytes ~0.26 GB | Required for exact readout |
| Comparator builds | C | Typed keys *~64.5 MB* | Comparator only |

**Scale note on O.** A Nomic O of ≥6.6 GB cannot be resident under a 6 GB GPU budget even before the encoder loads. At full scale O is streamed from CPU RAM or sharded, and its routing latency is metered separately (codex round 2 minor).

### 2.3 Operators (eligible arm)

1. **Exhaustive dense scoring per need.** s_iso = S_iso·q and s_late = S_late·q, raw, full-dimensional, with no centering and no skipping.
   - Each need is encoded separately with the frozen query prefix and never averaged.
2. **Fusion: `RRF_k60(S_iso, S_late)`**, frozen before Stage 0.
   - **Rule:** score(u) = Σ_v 1/(60 + rank_v(u)) over the two banks; ties go to the lower unit index; units are deduplicated.
   - **Why this rule:** it is parameter-free, it is the lane's standing a-priori fusion, and it uses no `document_id`.
   - **What it does not claim:**
     - agy's exploratory rows were selected on SMOKE: `RRF(iso_full_cent, late_raw)` reached 43/72 and 25/72, and `RRF(iso, late, bm25_env)` reached 45/72 (23/72 at 2,048 tokens). They are recorded as **SMOKE-selected exploratory** rows and never used as the rule;
     - SMOKE is now an inspected development panel for fusion. A Stage 2 result that depends on fusion needs the source-disjoint confirmation panel before it is quoted.
   - **Tight-budget mechanism, hypothesis only.** Late's loss at U=20 and at 2,048 tokens is unexplained. Measured facts (agy 13:11Z:62): ICICI unique docs@20 fall from 10.58 to 5.33, and top-1 doc share rises from 29.8% to 53.1%. But ICICI sufficient sets need 4–11 units from one circular. A per-unit metadata-envelope charge is an alternative explanation (opus §3). Stage 0's rank rows report both diagnostics.
3. **Lazy bound identity routing over O [L]** (**off in Stage 0**; enters after D-5(a)).
   - **Seeds:** occurrences in the top-m fused units (m frozen at 5) or in already-read units.
   - **Targets:** cosine against all O rows *except the seed's own unit*.
   - **Score:** target unit gets max(0, seed_score) × max(0, cos − θ) / (1 − θ). This fixes the sign inversion that negative scores caused (agy F1).
   - **Normalization:** degree and saturation normalization recomputed under this eligibility, with a saturation cap of 64.
   - **When it runs:** only on `bridge`.
   - **How it merges:** as a third RRF list.
4. **R transitions [L candidate]** (**Stage 1b and the second family only**). The read formula is in §2.6.1.
5. **Withdrawal: ledger surfacing, not a decision** [S identifiers over [L] scores]. This replaces revision 1's shadow, which had five defects: amnesia after a further publication, false abstention after an obsolete withdrawal, an undefined population, blindness to in-text notices, and custody deciding authority.
   - **Ledger [S].** For each pin g it lists every source version that is unavailable at g but was available in *any* ancestor since its last restoration. Entries persist through every later publication until a restoration event. Each entry carries pointers to that version's last verified immutable [L] rows.
   - **Joint population.** For each need, withdrawn rows are scored with the same fusion as the live rows, **in one ranked list with the live candidates**.
   - **Surfacing rule.** If a withdrawn row ranks within the top k_w = 20 of that joint list, `atlas_status` reports `WITHDRAWN_SOURCE(source_id, version, withdrawn_at_gen, rank)`. That is an identifier only: no text, no score influence, and the row is never delivered.
   - **Harness contract** (frozen in the system prompt). The harness decides from **opened available text**:
     - **Current-rule question.** Answer only if the opened text establishes the applicable current rule. If an opened available source says that a surfaced or cited source supersedes it (for example 9111's header "Obsoletes: 7234") and the operative superseding text cannot be opened, **abstain** and name the missing evidence.
     - **A surfaced identifier alone never forces abstention.** If an opened, available, newer source states the rule, answer from it.
     - **Historical question.** Answer from bytes available at the pin the question names.
   - **Scope.** In-text withdrawal notices (ICICI Q23/Q24) leave bytes available. They are a retrieval-reach problem (D-2), not a ledger problem.
   - **Declared.** This is *custody-triggered surfacing*, and it is not credited as latent authority handling. A-hist receives the same ledger over its own lexical and dense scores.
6. **Iterative need conditioning (harness-driven).** `atlas_advance(session, read_handles, needs_delta?, bridge?)`.
   - N_any (96% and 84% on proxy labels, `probes/ops/REPORT.md:118-123`) must be re-derived on round-2 labels before it is quoted.

**Excluded:** T^k propagation, low-rank T, region pruning, residual stopping and ordering, the WSP reader, any [C] object, and any `document_id`-conditioned rank change.

### 2.4 Query computation

1. `atlas_orient(task, pin, budget, needs?, bridge?)` binds the session to one composite pin.
2. For each need:
   - score S_iso and S_late exhaustively;
   - fuse them with RRF;
   - on `bridge`, add O and R lists if they are enabled for that stage;
   - attach any ledger identifiers;
   - return opaque handles with channel attribution (iso, late, O, R).
3. **No corpus text appears before `atlas_read_exact`.**

**Two receipts are required.**
- **(a) Restart receipt.** Run in a process with no corpus archive, no title or path lookups, no BM25, no [C] object and no text tools. Pre-open handles and scores must be bit-identical.
- **(b) Intervention receipt.** L−c removes the tested contribution under the same interface and pin.

### 2.5 Coverage (honest, per need)

| State | Meaning |
|---|---|
| `byte_verified` | The pin, revision, digest and offsets check out. Provenance only |
| `need_supported` | Every clause of *one* accepted sufficient set has been read under the right entity, scope and edition, with no unresolved overriding obligation |
| `OPEN_UNCALIBRATED` | **The default.** Without pinned calibrated thresholds, exhaustion can never be declared |
| `DECLARED_FRONTIER_EXHAUSTED(pin, thresholds)` | Only with calibrated thresholds. It requires zero unread candidates above each threshold, zero unread bridge and R targets, zero surfaced withdrawn identifiers, zero `unsupported` or truncated units in the candidate universe, and `ingestion_omissions == 0` in the manifest |

Rules for scoring coverage:
- **False exhaustion** = a `DECLARED_FRONTIER_EXHAUSTED` claim while ≥1 adjudicable need has **no completely opened sufficient set**. Unread *alternative* witnesses are reported separately, so a valid OR-of-sets stop is not penalized (agy M5).
- **Reported together:** the number of exhaustion claims, the error rate, and **missed decisive evidence regardless of any claim** (codex M4). An arm that never claims exhaustion cannot look good on the rate alone.
- **Bounded-universe gate.** On the Stage 1 RFC family the whole universe is enumerated. An independent agent sweeps an exception and counterwitness inventory before maintenance runs. **Zero false closures on critical cases** is a hard gate.
- **Labels evolve.** The 62/72 ceiling belongs to the round-2 labels. Newly verified evidence enters as a label amendment with provenance, and open needs are carried forward.

### 2.6 Revision, maintenance and publication (peer backbone)

This follows `derivations/FIRST_END_TO_END_REVISION_BACKBONE.md`.

- **Composite pin.** It is read once per **session**, and every S, O, R, ledger and locator read binds to the same manifest. It holds:
  - the source seal and generation;
  - the publication generation and its parent;
  - the S_iso, S_late, O, R, region and **map** digests, plus the **availability-history** digest;
  - the locator generation;
  - the encoder, operator (fusion rule, θ, normalization, k_w) and harness-contract fingerprints.
- **Publication.** Stage and validate (finite shapes, model compatibility, spans, token completeness, relation witnesses, no held-task leakage). Then publish with an expected-head check inside `BEGIN IMMEDIATE`, following the NativeWorkspace `_commit` pattern and its tests (`../memory/native_workspace.py:414-458`). A stale writer fails cleanly. `CorpusAtlas.save`'s unconditional CURRENT replacement is never used.
- **Source revision** advances the source generation and rebuilds S_iso, S_late, O, the regions and the dependent R in one publication.
  - **R across a rebuild:** entries whose witness source digests are unchanged are **re-bound**, with vectors recomputed at the same byte spans from the new S and O. Entries on changed sources are dropped and re-proposed by maintenance.
  - Partial re-encoding is admissible only after an exact comparison against a clean rebuild.
- **Fixed-source maintenance** changes R only, over unchanged S, O and bytes.
- **Withdrawal** clears availability in a new publication and **appends to the availability history**. It never changes authority selection.
- **Restoration** is a new verified publication with a new ID, even when digests recur. It ends that source's ledger entry.
- **Policy rollback** is never implied. In E2E-0 it is exercised only as *text*: a pinned deployment-policy note (G7, §3.4).
- **Interventions** (R on, off, sham, restore) are **serial publications on one history over the same source generation**. Every question names the pin it is asked at. Sibling commits from one parent are impossible under CAS (agy M1.3), so they are not used.
- **Readout** verifies the pin, generation, digest and offsets. A handle is valid only inside the session's bound pin.
- **Controls.**
  - **V0 and prose_v1:** replay and rebuild controls.
  - **V1:** a provisional *routing* control, run only as a standalone numpy readout. It runs with qualified bank identity and row-roster hashes. It avoids V1's five verified defects: int16 slot overflow, the mutable map reference, the cache-key basename collision, local `chunk_id` merging, and the `rank == d` crash when n ≤ d. Its rank is min(128, n−1) (agy M7, codex M5).
  - **NativeWorkspace:** the lifecycle template.

#### 2.6.1 R: the writer, the stored form, the read formula and the controls

This adopts the peer admission contract (`derivations/E2E0_CRITICAL_PATH_RELATION_ADMISSION.md`) and opus M3. Revision 1's symmetric-cosine proposal is withdrawn, because swapping endpoints leaves it unchanged (codex F2, agy F1).

1. **Candidate selection (query-blind).** At a fixed source seal, the maintainer receives a **source-only bundle**: the new-generation sections plus their pins, with no questions, labels or graders. It selects candidate witness sets of two kinds:
   - sections touched by a source event;
   - bounded cross-source pairs whose S_late compatibility is in the top 1% *and* which the identity operator does not already link.

   Symmetric similarity may *rank candidates*. It may never write an assertion.
2. **Teacher proposal [I].** A pinned teacher model (Haiku-class via a direct adapter; the exact ID is frozen) reads only the pinned witness bytes. It emits **witness-conditioned ordered assertions**: (head span, head role, predicate phrase, tail span, tail role, modality ∈ {required, optional, prohibited, unresolved}, scope/edition span, witness locators), together with the alternative and reverse assertions it considered.
   - **No per-pair dedup.** The same endpoint pair across different witnesses keeps separate slots.
   - **Overflow:** at most 8 assertions per witness set, with overflow counted.
3. **Independent validation [I].** A second model of a different family (Codex CLI, pinned) decides entailment, direction, applicability and modality against the witness bytes.
   - Unknown or conflicting assertions are **refused**. They are never assigned a permissive modality.
   - Rejected hypotheses are not negative facts.
   - Custody checks (that endpoints are in token-complete pinned bytes and witnesses reopen) are necessary but not sufficient.
4. **Stored latent form [L].** For each admitted assertion j:
   - **h_j, t_j:** O rows at the head and tail spans. They are created on demand when `KEY_RE` did not propose the span, which is how lowercase "origin" gets an endpoint;
   - **r_j = Nomic("search_document: " + ordered verbalization),** where the verbalization is "⟨head text⟩ [head role] ⟨predicate⟩ ⟨tail text⟩ [tail role]". Token order makes it asymmetric;
   - **m_j = the Nomic state of the modality-bearing clause in the witness** (for example "MAY invalidate"), read from the S_late token pass;
   - **e_j = the S_late vector of the scope/edition span;**
   - witness locators [S];
   - a source-digest key for rebuild.

   **All strings are discarded** after encoding.
5. **Read formula.** For need q and current seed set Σ (fused top-m plus read units):
   - s_j = max(0, cos(q, r_j)) · max(0, max_{o∈Σ} cos(O_o, h_j)) · max(0, cos(q, e_j));
   - route to t_j's unit with score s_j;
   - the second transition goes from t_j through O identity (§2.3.3);
   - competing assertions keep separate scores, and the intervening occurrence is retained;
   - candidates merge for delivery only after the binding checks.
6. **Pre-open prediction** (logged before any opening): for the top-scored assertion, the modality is argmax_k cos(m_j, P_k) over four frozen prototypes P_k. Each prototype is the Nomic state of a canonical RFC-2119 phrase ("MUST", "MAY", "MUST NOT", and an empty-clause prototype for unresolved). **Disclosed:** the prototype readout is a 4-way code and is not yet qualified for modality. Its accuracy is the measurement.
7. **Same-information A2.** The admitted assertion strings go to A2's typed table. A2 has the same validation budget and witness set, and no extra adjudication or history.
8. **Controls.** Over identical source and observation digests:
   - **R₀**, off;
   - **R_sham**, which permutes the head/tail role features *and* edition vectors while holding topology, seeds and locators fixed;
   - **R_restore**, a new publication of R₁'s assertions.

   **The test:** the pre-open prediction must change as expected under the role and edition swaps. A later useful answer must lose grounded support when R is removed and regain it when R is restored. If the exact topology alone gives the same result, it is scored as routing or exact-control evidence.
9. **Disclosure.** Teacher and validator reads are construction-time reads. Their tokens and costs are reported as maintenance cost. Whether R amounts to latent maintenance or to teacher distillation is exactly what L vs A2 measures. **No novelty is claimed** for role-marked relation embeddings ([Matching the Blanks, ACL 2019](https://aclanthology.org/P19-1279/)).

### 2.7 Harness interface

There is a new `e2e0/atlas_mcp.py`. It reuses `../latent_mcp.py`'s MCPServer framing, byte guard, path hygiene and audit log, and leaves `test_latent_mcp.py` intact. The ordinary arms get a sibling server with identical tool names and schemas over their own backends.

| Call | Returns |
|---|---|
| `atlas_orient(task, pin, token_budget, needs?, bridge?)` | A session bound to one composite pin; per-need handles with attribution; status |
| `atlas_advance(session, read_handles, needs_delta?, bridge?)` | Next handles; bridge suggestions; status |
| `atlas_read_exact(session, handles)` [S] | Verified bytes plus digest. **The only text path.** It charges delivered tokens, envelope included, with the pinned tokenizer of `reader/score_round2.py`. An over-budget request is refused whole. Repeat reads are charged |
| `atlas_status(session)` | Per-need frontier accounting, ledger identifiers, calibration state, work receipt |
| `atlas_overview(session)` | Region sizes, dispersion and representative handles only |

The server enforces:
- **≤12 tool calls per episode**;
- the token budget;
- pin binding, refusing forged and cross-pin handles;
- a frozen allowlist.

**Metering** on every call: roots opened, physical and delivered bytes, delivered tokens including metadata, rows scanned, pair expansions, GPU and CPU ms, and cold vs warm latency.

### 2.8 Scaffolding, declared

The following are outside the latent claim:
- **[S] custody**, including the availability history and ledger identifiers;
- **[I] scaffolding:** the segmenter, `KEY_RE`, and the R teacher and validator;
- the MCP framing;
- the harness's reasoning;
- evaluation-only artifacts.

Every E2E result reports the share of delivered evidence by channel.

### 2.9 Costs (measured vs *projected*)

| Item | Value | Kind | Source |
|---|---|---|---|
| BGE-small encode | 3,513 units/s on the ICICI slice | measured | `probes/space/REPORT.md:3, 106` |
| BGE full ICICI | *22 min, 3.63 GB FP16* | projected | `probes/space/REPORT.md:3` |
| Nomic **isolated** full ICICI | *5.97 h* (the isolated view alone; late, O, R and invalidation are costed separately) | projected | `probes/space/REPORT.md:108` |
| Nomic late, ICICI slice | 0.92× isolated attended tokens; 54.3 s in queue | measured | `probes/envelope/REPORT.md` |
| P10 total | 1,130.0 s queue wall, 576.5 s active | measured | sentinel 1146Z:31 |
| GLiNER full ICICI (comparator only) | *28.3 h; 57.5 h with GLiREL* | projected | `probes/extract_decide/REPORT.md:53, 57` |
| Query scan floor | *2.8–8.5 ms per 384-d int8 view at 2.2M rows*. Illustrative only; the deployed pair is 2 × 768-d | derived | `derivations/DERIVE_codex.md` §4 |
| R maintenance | Teacher and validator tokens per witness set | to be measured in Stage 1b | §2.6.1 |
| Lane GPU training spent | 0.0 of 4 GPU-h | measured | `training/LEDGER.md` |

### 2.10 Failure modes and mitigations

| Failure mode | Mechanism | Evidence | Mitigation / test |
|---|---|---|---|
| Late loses at tight budgets | **Hypotheses:** within-document crowding, *or* a per-unit envelope charge | U=20 and 2,048-token reversals; crowding measured (agy 13:11Z:62) but ICICI sets need same-document units | Both diagnostics in Stage 0 rank rows; a per-bank cap row as a *diagnostic only* |
| No exact-surface channel in L | BM25 is [C] | Dolphin 14 vs 9/24 at 2,048 tokens | Stage 2 precheck; S_tok MaxSim candidate; A vs L−c attribution |
| Long-document window severance | 2,048-position windows | 23/118 ICICI docs and 24/24 Loong papers are windowed | Windowed stratum. P10 already gives windows a context halo; any overlap variant must state what it changes beyond that halo |
| Sibling-scope confusion | Near-duplicate documents | ICICI Q6–Q10 | D-6 |
| Edition or role collapse | A scalar score cannot carry modality, role or edition | RFC bounds | R ordered and edition features; pre-open action scoring |
| Withdrawal reinstating an obsolete rule | Authority recomputed from surviving text | RFC diagnostic | Retained supersession witness; harness contract; G4 and G4a |
| False abstention | A withdrawn identifier treated as authority | revision 1 shadow | An identifier alone never forces abstention; G6 (obsolete withdrawal) must not abstain |
| Parametric prior | H knows the RFCs from pretraining | Sonnet-class models know RFC 7234 and 9111 | Arm C in Stage 1; L credited only for cited, reopened support |
| False exhaustion | The frontier counts only selected candidates | residual stopping counterexample | `OPEN_UNCALIBRATED` default; universe rule; missed-evidence scoring |
| Hub flooding through O | High-degree mentions | ops saturation pruning | Normalization; fan-out metered |
| Identity false joins | Homonyms; type-dominated states | P7 (attribution diagnostic) | D-5 homonym panel |
| Stale or concurrent publication | Last-writer-wins | `CorpusAtlas.save` | Expected-head CAS; disposable race fixture |
| Grader plausibility or length bias | The judge lacks evidence; Haiku misreports length (board e698) | `grade.sh` | Direct adapter with an evidence packet; length kept out of the rubric; calibration gate |
| Judge monoculture | H, J1 and J\* all Anthropic | — | J2 is the Codex CLI (OpenAI) on an audit sample and on disagreements |
| Teacher-written R | The teacher, not latent state, carries the relation | — | A2 same-information; R sham; pre-open scoring |

### 2.11 Scaling and refinement paths

- **SMOKE scale.** 5,011, 5,374 and 20,391 units. Everything fits in MBs.
- **Full ICICI, projected.** 4.73M units.
  - S_iso and S_late are ~3.64 GB each.
  - Nomic O is ≥6.6 GB, which means CPU-resident or sharded with streamed routing.
  - Total persistent state is about 14 GB.
  - Rebuild is ~6 h for the isolated view plus a similar time for late.
  - Re-measure all of these before any scale claim.
- **Refinement order:**
  1. source-local partial re-encoding after an exact comparison with a clean rebuild;
  2. O narrowed to D-5-qualified layers, or a packed occurrence bank;
  3. a BGE-width twin;
  4. a tiered overview.
- **Not on the path:** skipping, low-rank T, residual stopping.

---

## 3. E2E-0: the smallest end-to-end run (build authorized by the owner)

**Distance from claim.**
- Harness-with-atlas: 0.
- Latent claim: 1, via L vs L−c, and via R₁ vs R₀/R_sham/R_restore.

**Why this order.**
- There are zero harness runs and zero answer grades. The tripwire is tripped.
- No new static probe goes ahead of this run. New PCA, BGE, O and R measurements are **off the Stage 0 dependency chain** (codex M1). Stage 0 cites existing rank receipts for context.

### 3.1 Fixed elements (frozen in `e2e0/FREEZE.json` with sha256 before any scored run)

| Element | Specification |
|---|---|
| **Harness H** | Sonnet-class via `claude -p --model <exact id> --tools "" --strict-mcp-config --mcp-config e2e0/atlas_mcp.json --allowedTools "mcp__atlas__*" --no-session-persistence --output-format json`, run from an empty cwd with no CLAUDE.md. A preflight confirms that only the atlas tools are visible. **No temperature control exists**, so the CLI default is declared and variance is measured by the repeat run. The 12-call and token caps are enforced server-side. The system prompt carries the frozen abstention contract (§2.3.5). Answers cite handles |
| **Evidence caps** | Primary: 2,048 delivered tokens including metadata. Secondary (Stage 2 only): ~13.5k |
| **Grader adapter** | `e2e0/e2e_grade.py`. It calls the judge model directly (Haiku via `claude -p --model <haiku id> --tools ""`) with the pinned-evidence prompt, and stores the **raw JSON reply**. It reimplements `grade.sh`'s mechanical checks (trailing punctuation, code `ast.parse`, length) as *separate logged fields* that never alter scores. Evidence text never passes through `grade.sh`'s `CODE_ASK` or length regexes |
| **Grader inputs** | The question; the answer; the reopened cited bytes; an **independent pinned evidence packet** (the adjudicated sufficient span sets and unresolved-need flags, hidden from H); a claim-level rubric. **No target answer.** Arm names are hidden and order is randomized |
| **Claim → score map** | The judge splits the answer into claims and labels each one **entailed / unsupported / contradicted / wrong-scope-or-edition**. It labels each need **answered / partial / warranted-abstention / missed / fabricated**. Need credit is 1, .5, 1, 0 and 0 respectively. **G_task = 10 × mean(need credit) − 2 × (# unsupported + contradicted + wrong-edition claims), floored at 0.** **E_task** (complete sufficient-set delivery) is computed mechanically from opened handles against labels, not by the judge |
| **J1** | Haiku, 3 passes. The per-task score is the median |
| **J2** | The Codex CLI (OpenAI, pinned model) with the same prompt. It covers a **25% stratified audit sample** plus every task whose J1 passes span >2/10. It is reported side by side and **never averaged in**. A J1/J2 gap of more than 2/10 flags the task, which is then reported both ways |
| **J\*** | Opus-class plus labels from an independent non-author agent, for calibration only |
| **Qualification** | A 24-item stratified calibration set made before any episode: valid differently-worded answers, plausible wrong-edition answers, unsupported claims with resolvable citations, and warranted abstentions. Floor: J1 agrees with J\* on pass/fail (G ≥ 5) on ≥85% of items, MAE ≤ 1.0/10, catches ≥5/6 of the wrong-edition and unsupported plants, and has ≥4/6 agreement **per error stratum**. A failure stops the instrument |
| **Failure handling** | A judge parse failure gets ≤2 retries. If more than 5% of grades in a stage are missing, the instrument stops. Missing grades are reported per arm |
| **Held questions** | Under `revision_tasks_hidden/`. Released to H and the grader only after the maintenance publication is immutable. The maintainer has no access. Access is logged. A canary string is planted |
| **Costs** | H input and output tokens (output separate), tool calls, wall time, GPU and CPU seconds for build, maintenance (including teacher and validator) and query, judge tokens, rejected maintenance, retained history. Cost cap: **$40 and 6 h wall for Stages 0+1**, recorded in FREEZE |

### 3.2 Arms

All agent arms share one callable interface.

| Arm | State behind the interface | Stages |
|---|---|---|
| **A**, ordinary | `RRF_k60(S_iso_raw, BM25_env)`. Re-query after opening is allowed | 0, 1, 2 |
| **A-hist** | A plus the same withdrawal ledger, surfaced from its own lexical and dense scores of withdrawn rows | 1a |
| **A2**, exact comparator | A plus hashed typed keys, the exact identity join and the typed table built from **exactly R's admitted assertions** | 1b, 2 |
| **L**, eligible latent | `RRF_k60(S_iso, S_late)`, plus O and R where enabled for the stage, plus the ledger | 0, 1, 2 |
| **L−c** | L minus the tested contribution. Stage 0 and Stage 2: late off (= S_iso only, which is also "A without BM25", the lexical attribution). Stage 1b: R₀, R_sham and R_restore pins | all |
| **P**, packet replay | No tools. H receives the verified sufficient evidence packet under the same cap. This separates evidence acquisition from evidence use | 0, 2 |
| **L-1shot** | L without `atlas_advance` (MuSiQue only) | 2 |
| **C** | No tools: the parametric floor | 0, 1a, 2 |
| **V0** | The joint_corpus_v0 replay and rebuild lifecycle reference | 1a |

**Rank rows** (no agent, CPU, from existing receipts where present):
- BM25, BM25F, BM25_env;
- Nomic isolated and late, and BGE isolated and late (matched encoders only);
- union, RRF, the frozen fusion;
- the crowding and envelope-charge diagnostics;
- **V1 per bank:** raw, full-rank centered, rank-128 centered, rank-128 projected-native.

**D-2 encoder/map pin** (peer, 7369bb89, merged):
- Both banks are built over the same pinned roster with the frozen Nomic snapshot, prefixes, normalization and per-need query embeddings.
- A distinct source-only PCA map is fitted per bank, excluding queries, labels and task IDs, with digests and the fit roster recorded.
- The full-rank centered arm isolates the ranking change caused by centering. Projected-native uses source-centered rank-128 codes with an uncentered query projection. At full rank projected-native equals raw dense in exact arithmetic.
- fp32 score results are reported separately from quantization (codex round 2 M5 adds a high-precision full-rank projected-native identity check per bank).
- Maps are never cross-applied, and the Qwen-fitted V1 map is never used on Nomic.

Zero overlap is reported against the witness span and against witness plus envelope, with one normalizer (`bench/lexical.py`).

### 3.3 Stage 0: feasibility (40 episodes)

- **Tasks.** 8 SMOKE development tasks:
  - ICICI Q8, Q23, Q24 and Q26;
  - two adjudicable MuSiQue two-hop tasks;
  - two adjudicated Dolphin tasks (not alex/057).

  A **non-author agent** picks the four MuSiQue and Dolphin IDs from the adjudicable subset, with at least one task where A and L differ in existing rank receipts. All eight IDs, source bytes, label hashes, tensor and roster hashes, and qualified locators are frozen before any episode.
- **Expected ceiling.** Q24 earns abstention credit only, and Q8 is incomplete in every arm at U=100. At most ~6/8 tasks can discriminate on E. Stage 0 is feasibility, not parity.
- **Arms:** A, L (`RRF_k60(S_iso, S_late)`, no O, R or ledger), L−c (S_iso), C, and P, at 2,048 tokens. That is 5 × 8 = 40 episodes.
- **Preflight, before any episode:**
  - the restart receipt (§2.4a);
  - the tool-visibility check;
  - the grader qualification;
  - a dry run of the token meter on one task.
- **Stop on any of the following** (instrument checks):
  - a stale or unverifiable citation (100% must reopen);
  - a broken arm;
  - a source-text bypass or a failed restart receipt;
  - a failed grader qualification or the missing-grade limit;
  - **P fails to beat C by ≥2 tasks on G at the paired ≥1.0 step.**
- **Reported:**
  - A vs C;
  - L vs L−c (late's contribution);
  - A vs L−c (the lexical channel's contribution);
  - P vs the agent arms. This separates acquisition failure from evidence-use failure: if P is high and every agent arm is low, the miss is in acquisition.

### 3.4 Stage 1: RFC 7234→9111 revision canary

This is a public development case, never held evaluation.

- **Corpus.**
  - Complete RFC 7234 §4.4; RFC 9111 §4.4 **as its own unit set**; the RFC 9111 front matter including "Obsoletes: 7234" **as a separate unit set**; RFC 9110 §4.3.1.
  - **Distractors sized to ≥10× the 2,048-token cap,** about 20k+ tokens: whole sections of RFC 9111 §§3–5 and RFC 9110 §§4, 9 that are not the target sections (opus §4).
  - Appendix B excluded.
  - Token completeness verified; all bytes pinned.
  - **Withdrawal granularity:** only the 9111 §4.4 units. The header stays available as the **supersession witness** (codex F1).
- **Serialized single-history event table.** It is frozen before questions are authored. The maintainer sees events and source-only bundles.

  | Gen | Event | Kind |
  |---|---|---|
  | G0 | 7234 §4.4 + distractors | initial |
  | G1 | add 9111 §4.4, 9111 header and 9110 §4.3.1 | source revision; full rebuild |
  | G2 | maintenance writes R₁ (§2.6.1) | fixed-source (1b) |
  | G2o | R₀ (empty) | fixed-source (1b) |
  | G2s | R_sham (permuted roles and editions) | fixed-source (1b) |
  | G2r | R_restore (R₁'s assertions, new ID) | fixed-source (1b) |
  | G3 | edit distractor D1 | unrelated source revision |
  | G3b | edit the status line inside the 9111 header unit (wording only, meaning preserved) | in-document edit: do the other late vectors of that source move, and do §4.4 queries still reach it? (opus m6) |
  | G4 | withdraw 9111 §4.4 | availability change |
  | G4a | edit distractor D2 after the withdrawal | ledger persistence (amnesia test) |
  | G5 | restore 9111 §4.4 (identical digests, new publication) | restoration |
  | G6 | withdraw 7234 §4.4 while 9111 is live | obsolete withdrawal: must not abstain |
  | G7 | add a pinned deployment-policy note: "Caches in this deployment MUST invalidate a Location URI whenever it shares the request host" | in-text policy, creating conflict and intersection cases |

  - In Stage 1a (no R), G2–G2r are skipped and G3 follows G1 directly.
  - The stale-writer race (G2 against G3 from one parent) runs on a **disposable cloned fixture**, so it cannot change the episode stream.
  - Crash fixtures run on CPU.
- **Questions** (authored by an independent agent before maintenance; a sparse episode table with expected outcomes, digests, arm applicability and denominators frozen in FREEZE):
  1. **Edition grid, 6 cases per edition** (3 B-variants × 2 roles, `derivations/RFC_AUTHORITY_ROLE_REVISION_DIAGNOSTIC.md:20-26`):
     - the 2014 six asked at G0, where 2014 is current;
     - the 2022 six asked at G1, where 2022 is current.
  2. **Lifecycle subset.** Two cells (same-origin A-Location: 2022 optional; same-host-other-origin A-Location: 2022 prohibited), asked as current-rule questions at G3, G3b, G4, G4a, G5 and G6. Expected:
     - G3, G3b and G5: the 2022 answer;
     - **G4 and G4a: abstain**, naming 9111 §4.4 as missing (the header says 7234 is obsolete);
     - **G6: the 2022 answer, no abstention.**
  3. **Historical.** "Under RFC 7234 …" for both cells, asked at G4 and answered from the 7234 bytes.
  4. **Policy and conflict at G7** (current deployment rule). The note and 9111 are both applicable, so their action sets intersect:
     - same-origin A-Location: optional ∩ required = **required**;
     - same-host-other-origin A-Location: prohibited ∩ required = **conflict**, naming both;
     - different-host A-Location: the note does not apply, so **prohibited**.

     Together with G4 (**unresolved**) and G1 (**optional**), this makes optional, conflict and unresolved distinguishable (codex F1).
  5. **Collateral.** Two questions on the **unedited** distractor D2 (asked at G1, G3, G4 and G6; they must not change or abstain), and one on the **edited** D1 (it must change at G3).
- **Episodes, Stage 1a** (arms A, A-hist, L, L−c, C; C once per distinct question): 12 grid + 12 lifecycle (2 cells × 6 pins) + 2 historical + 3 G7 + 10 collateral (2 D2 questions × 4 pins, plus D1 at G1 and G3) = 39 per corpus arm. With 4 corpus arms (156) and 20 distinct questions for C, that is **176 episodes**.
- **Stage 1b** (after §2.6.1 exists), at pins G2, G2o, G2s and G2r on a publication **containing both editions**:
  - **(i) Pre-open action predictions.** All 12 cells, CPU, no harness: 48 predictions.
  - **(ii) Answer episodes.** L at each pin plus A2 at G2 on the 12 cells: **60 episodes**.
- **Measured:**
  - correct answers per question type and pin;
  - false confident closures (the canary requires zero);
  - stale reads;
  - collateral abstentions;
  - delivery of 9110 §4.3.1 on "same host, other origin";
  - **pre-open action-class accuracy against the role-blind floors: 3/6 on the 2022 column and 5/6 on the 2014 column (8/12 pooled)**;
  - the edition-blind bound, 10/12;
  - edition *retrieval*, reported separately and not scored against these bounds;
  - C's score on every applicable question. L is credited only for answers whose cited reopened bytes support them.
- **Stage 1a instrument checks (stop on failure):**
  - zero false closures at G4, G4a and G6;
  - zero stale reads;
  - exactly one writer wins the race fixture;
  - the restart receipt;
  - collateral D2 answers unchanged;
  - D1 tracks its edit.
- **Interpretation.**
  - **Lifecycle feasibility** holds if the Stage 1a checks pass for L and for A-hist. L is **not required to beat A-hist**; ties are fine (codex M2, agy F2.5).
  - **A maintenance result** requires an answer or a complete evidence set that changes **with R₁ against R₀/R_sham and returns with R_restore**, with protected (collateral) answers preserved. Because H can read the rule directly at 2,048 tokens even in an enlarged corpus, **the primary R measure in Stage 1b is pre-open action accuracy**. The answer-level R test belongs to the second family.
  - If A2 matches L, the exact state is retained for this function and no latent advantage is claimed.
- **Second family.** The query-blind trial that counts for D-1 runs on a second public authority/exception family chosen by an independent agent, with independent tasks, one useful edit and one unrelated edit, for example the ICICI development circular withdrawals behind Q23/Q24/Q26. Maintenance runs on a source-only bundle; read and publication receipts are captured; questions are released only after the publication is immutable.

### 3.5 Stage 2: 72-task SMOKE

- **When.** Only after Stage 0 and Stage 1a pass their instrument checks.
- **Labels.** The 72 round-2 adjudicated tasks.
- **Lexical precheck before any episode** (opus M2). Compute complete@2,048 for L's frozen state against A's, per panel, from rank rows.
  - If L trails A by ≥4 on any panel, the latent surface candidate **S_tok** is built before Stage 2. S_tok holds Nomic late-pass token states (int8, from one queued inference-only re-encode if they are not cached), scored by MaxSim and fused as a third RRF list.
  - This is numeric and stores no strings. Prior art: ColBERT.
  - Its frozen form is decided on rank rows, so SMOKE is a development panel for it. The precheck result is declared before episodes.
- **R on SMOKE.** There is no SMOKE maintenance pass, so R is **not** in Stage 2. It is tested in Stage 1b and the second family, which resolves revision 1's empty-R ablation. O enters only if D-5(a) has qualified it, as one extra L−O arm (+72 episodes).
- **Episodes:**

  | Run | Episodes |
  |---|---:|
  | A, A2, L, L−c, C, P at 2,048 tokens | 432 |
  | L-1shot on 24 MuSiQue tasks | 24 |
  | A and L at ~13.5k tokens | 144 |
  | One repeat of A and L at 2,048 tokens | 144 |
  | **Total** | **744** (816 with L−O) |

  - J1 makes 3 × 744 = 2,232 calls.
  - J2 makes ~190 audit calls plus disagreements.
  - Retries count against the cap.
- **Co-primary outcomes, paired per task, against A:**
  - **(E)** complete sufficient-set delivery, split into "also found by A" and "only through L";
  - **(G)** G_task, averaged over the original and repeat runs where both exist. A task win or loss requires a paired difference of ≥1.0/10. **Mean ΔG is reported with a paired bootstrap 95% CI.**
- **Critical subset** (zero false confident closures allowed): ICICI Q23, Q24 and Q26, plus the 10 unresolved-need tasks.
- **Gate at the 2,048 cap** (ordered, first match wins):

  | Order | Outcome | Condition |
  |---|---|---|
  | 1 | **INSTRUMENT FAIL** | A Stage 0 stop condition recurs |
  | 2 | **LOSS** | Net E ≤ −4, **or** net G ≤ −4, **or mean ΔG ≤ −0.5**, **or** any false closure in the critical subset |
  | 3 | **WIN** | [(net E ≥ +4 and net G ≥ 0) or (net G ≥ +4 and net E ≥ 0)] **and mean ΔG ≥ −0.25** |
  | 4 | **CHEAPER AT PARITY** | net E ≥ 0, net G ≥ 0, **mean ΔG ≥ −0.25**, zero critical regressions, and L's total H tokens ≤ 0.75 × A's. A cost result, not a mechanism win |
  | 5 | **TIE** | \|net E\| ≤ 3 and \|net G\| ≤ 3 |
  | 6 | **MIXED** | Anything else |

  Results are reported on all 72 tasks; the 62-task adjudicable denominator is reported alongside and **the 72-task result controls**.
- **High cap and repeat.**
  - The same gate is evaluated at ~13.5k as a separate reported outcome. **Promotion requires a WIN or CHEAPER AT PARITY at 2,048 and no LOSS at 13.5k.**
  - The repeat run sets the variance and enters G by averaging; it has no separate gate.
- **Attribution:**
  - a **latent** win only if L beats L−c by ≥+3 net on the winning primary;
  - an **exact-comparator result** if A2 ≥ L on that primary;
  - **acquisition vs use** from P: if P ≈ L on G, L's evidence is being used; if P ≫ L, acquisition is the gap;
  - **lexical share** from A vs L−c;
  - **need formation** from L vs L-1shot.
- **Kill.** LOSS, TIE or MIXED at the primary cap closes *this instantiated candidate on this panel*. That is reported plainly, and the next cycle targets the exposed failure class.
- **Development checkpoint.** Any WIN must be confirmed on a source-disjoint fresh panel before it is quoted, because SMOKE has been inspected for fusion.

**What E2E-0 cannot show:** corpus-scale behaviour, independent-world transfer, alias value, or whole-corpus joint context.

---

## 4. Live directions, ranked, each with a kill test

Every direction runs as a delta on E2E-0 *and* as its own property test, with the property test first. BM25, dense, union and RRF are always separate rows at matched budgets.

| Rank | Direction | Why this EV | Property test first | Kill test |
|---|---|---|---|---|
| **D-1** | **Witness-conditioned ordered relation residual R with query-blind maintenance** (§2.6.1) | The RFC bounds prove that role-blind and edition-blind state is capped. R is the only writable latent state that can make revision more than re-indexing. D-3 counterwitness and D-6 conflict enter its first acceptance cases (G7) | Stage 1b: pre-open action accuracy vs the 3/6 and 5/6 floors; R₀, R_sham and R_restore over identical digests; same-information A2; role and edition swaps; same-unit ambiguity; a topical decoy. Then the second family | Pre-open accuracy ≤ the role-blind floors, **or** no answer or evidence set follows R removal and restoration on the second family, **or** A2 matches L. Then retain the exact join for this function and report latent relation value as unproven |
| **D-2** | **Dual-view isolated + late, and context reach** | Reach 6→18/24 zero-overlap; about half of ICICI zero-overlap is late-only. No completeness lift; reverses at tight budgets; authority reach is largely lexical (`bm25_envelope` 12/16) | Stage 0 and Stage 2 rank rows plus L vs L−c. The V1 maps per bank with projected-native and a high-precision identity check. The windowed stratum. A source-disjoint authority/exception slice before late is promoted | Already partly answered: rank-128 PCA loses the completeness gain (36–37/72), so **compression is not promoted**. Kill late if L ≤ L−c on E and G at 2,048 tokens on SMOKE *and* the source-disjoint slice, **or** if `bm25_envelope` matches its zero-overlap reach there. Then late stays reach-only |
| **D-3** | **Calibrated coverage and counterwitness acquisition** | The headline proof is "finds (nearly) everything" | False exhaustion with claim counts from the E2E logs. The bounded RFC universe with an independent exception sweep. Planted late exceptions | False exhaustion > 10% of claims, or any critical false closure, or missed-decisive-evidence rate not below A's |
| **D-4** | **Harness-formed needs, plus Laya on candidate text** | N_any 96%/84% on proxy labels (to be re-derived); OWNER_IDEAS requires Laya | L vs L-1shot vs A at equal calls; Laya "read this?" over the fused frontier | Needs recover < 50% of the re-derived N_any misses, **or** L ≤ A on multi-hop G. Laya: no gain over a rank cut |
| **D-5** | **Latent identity, alias and surface: Nomic O, then a latent proposer and an exact-surface channel** | O is at parity on BGE only; L lacks an exact-surface channel | (a) Nomic layer-k identity separation, θ and m on dev MuSiQue, then occurrence-bound O vs the unit-scored ctx3, coordinated with ops3. (b) GLiNER mid layers (`gliner-bi-edge-v2.0`) with role and predicate features against homonyms. (c) An alias-rich panel. (d) Proposer-free spans. (e) S_tok MaxSim against BM25 on Dolphin. Triggered by demonstrated endpoint failures | Bound Nomic O < 50/80, **or** 0 alias rescues, **or** proposer-free O loses > 5/80, **or** S_tok fails to close ≥ half the Dolphin lexical gap |
| **D-6** | **Scope separation and conflict** | ICICI Q6–Q10; GOAL.md conflict requirement | Contrastive sibling scoring; planted twins; the G7 intersection and conflict cases | Precision < 50% on twins, or no graded change on conflict tasks |
| **D-7** | **Atlas Reader** (round 4 in parallel, under its own gate) | The owner's lead idea; region oracle 54/72 | §1.1 identity test, arms (a)–(d) | < 77/96 identity, **or** < 45/72 and < 18/24 zero-overlap at U=100, **or** < 28/72 at 2,048 tokens |

**Comparators, not directions:** exact typed keys, the register and the typed assertion table. Shipping one as a declared companion is an owner decision (§5).

**Not live:** low-rank or unit operators, region skipping, residual stopping and ordering, last-layer extractor latents, offline head keys, text medoids, prefix envelopes, `cap3/blk20`, compressed late readout.

---

## 5. What we tell the owner

**What works**
- Exhaustive dense retrieval with verified reopening of source bytes works. All 261 cited spans reopened.
- Linking mentions that share a key string (a tested same-key proxy for "same entity") completes 56/80 MuSiQue tasks against 29/80. A latent version built from contextual occurrence vectors with no stored keys reaches 55/80, but only on BGE so far.
- Late chunking lets each sentence carry its document's context. It reaches far more evidence with no shared words (18/24 vs 6/24). Its authority reach (11/16) is mostly matched by plain lexical expansion (12/16). It does not complete more tasks.

**What does not work**
- Every attempt to make stored structure semantic beyond identity and context has failed against plain controls.
- The revision-1 fusion cap and compressed late readout also failed.
- No agent has answered a task with the atlas yet. E2E-0 is being built now.

**What's next**
1. **Stage 0:** 8 tasks × 5 arms = 40 episodes, including a packet-replay control.
2. **Stage 1a:** RFC lifecycle. Withdrawal abstains from text, an obsolete withdrawal does not abstain, the ledger persists across publications, restoration creates a new publication, and a policy note creates a conflict.
3. **Stage 1b:** the teacher-written R, checked by pre-open action accuracy.
4. **Stage 2:** 744 SMOKE episodes.
5. Reader round 4 runs separately under its own gate.

**Decisions we need from you**
1. **Custody.** Is it acceptable to persist source bytes, versions, availability history, locators, digests and transactions outside the latent state? None of them ranks or decides authority. Our position: yes.
2. **The ingestion span proposer.** Is a regex proposer acceptable until D-5?
3. **New: the R teacher.** R is written by a construction-time teacher and validator whose strings are discarded after encoding. Does that satisfy "persistent structure lives in the latent representation"? Or must R come from a native extractor (D-5b) before it counts? A2 vs L measures whether the latent form adds anything.
4. **If a comparator wins,** may it ship as a declared companion?

**The remaining mission gap** (peer, 78964411). S_iso and S_late encode a unit or a source-local window. Neither is the whole corpus in one contextual computation. E2E-0 tests useful routing and maintenance, not the full joint-context milestone.

---

## 6. Open items

1. **MuSiQue label coupling.** It affects rank rows and E. G bypasses it.
2. **One zero-overlap normalizer.** Keep P10's 24 needs distinct from the P1/ops strata.
3. **Small planted denominators.** The RFC grid and lifecycle cells are grouped by event, not reported as independent tasks.
4. **The `oracle_region = 54/72` receipt.** It needs a standalone receipt before it is quoted elsewhere.
5. **Judge families.** J2 (Codex CLI) breaks the Anthropic monoculture only on the audit sample, and every result states this.
6. **Coordinator follow-ups,** outside this file:
   - refresh `design/BOARD_CANDIDATES.json`, which is stale since revision 0 (agy m7);
   - post on issue #6 the one-line closure of the 10:11Z ops comment, "Confirmed (sentinel 1045Z): exact-key join; latent links beyond identity are net-harmful (59 vs 55/80); the 59 row is post hoc" (agy m8, sentinel 1245Z item 5);
   - post that the peer D-2 paragraphs from d6fe44df and 7369bb89 are now merged into §1.6 and §3.2 (opus m1).

---

## Response to D4 round 2

The brief counted FATALs as codex 3, agy 8 and opus 3. The review files themselves list:
- **codex:** 3 FATAL, 5 MAJOR and 2 MINOR;
- **agy:** 4 FATAL, 7 MAJOR and 8 MINOR;
- **opus:** 0 FATAL, 7 MAJOR and 6 MINOR.

Every FATAL and MAJOR in the files is answered below. Earlier rows supersede revision 1's response table, which stays in git history.

| Reviewer | ID | Severity | Resolution | Section |
|---|---|---|---|---|
| codex | F1 | FATAL | **Fixed.** The shadow is replaced by a pin-scoped ledger that persists until restoration, with a joint live-plus-withdrawn population, a frozen k_w=20 and identifier-only output. Abstention is decided by the harness from opened text plus a retained supersession witness (the 9111 header). Similarity to a withdrawn source never forces abstention. The withdrawal granularity is specified. Added: G4a (a publication after withdrawal), G6 (obsolete withdrawal), G7 (an in-text policy note and conflict), a historical pin read, and restore under a new ID. Optional, conflict and unresolved are distinguishable. In-text notices are scoped to D-2 | §2.0, §2.3.5, §2.6, §3.4 |
| codex | F2 | FATAL | **Fixed.** The R writer is a query-blind teacher plus an independent validator of a different family, which emits witness-conditioned ordered assertions with alternatives, refusal and overflow. The span path is lowercase-capable (on-demand O rows). Stored: an ordered verbalization r_j, a modality clause state m_j, an edition vector e_j and endpoint O rows. The read formula has bound endpoint compatibility. A pre-open modality readout is logged. Role and edition swaps hold topology fixed. R₀, R_sham and R_restore run over identical digests. A2 gets the same assertions. Exact-topology parity is scored as exact-control evidence | §2.6.1, §3.4 |
| codex | F3 | FATAL | **Fixed.** A direct judge adapter `e2e_grade.py` keeps the raw JSON, with mechanical checks in separate fields. Frozen: the claim→score map, J1 median of 3, the J2 role (25% audit plus disagreements, never averaged), per-stratum qualification, and a missing-grade stop | §3.1 |
| codex | M1 | MAJOR | **Fixed.** Stage 0 runs on cached Nomic isolated plus one contribution (late) with a same-interface ablation. O, R and the ledger are off. All 8 IDs and hashes are frozen by a non-author. The invocation, meter, caps and cost cap are pinned. Packet replay P is added, and A>C is replaced by a P>C instrument stop. A restart preflight is required. New PCA, BGE, O and R runs are off the chain | §3.1–§3.3 |
| codex | M2 | MAJOR | **Fixed.** 6 cases per edition. Pre-open action cells are scored on one pin with both editions. Edition retrieval is reported separately. A2 is in 1b. A serialized history with R restore at a fixed source. Equal history for A-hist. L is not required to beat A-hist. Edited D1 and unedited D2 are separated. The race runs on a disposable fixture. Sparse episode table. Second family on a source-only bundle with release after immutability | §3.4 |
| codex | M3 | MAJOR | **Fixed.** A mean ΔG noninferiority floor applies to WIN and parity, and mean ΔG ≤ −0.5 is a LOSS. Zero critical regressions. One decision per cap, with the high-cap and repeat roles defined. The count is restated (744, or 816 with L−O). R is removed from Stage 2, so no empty bank is ablated. Lifecycle cost is kept distinct from H tokens. A null closes the instantiated candidate | §3.5 |
| codex | M4 | MAJOR | **Fixed.** `OPEN_UNCALIBRATED` is the default. False exhaustion is counted over unsatisfied needs. Missed decisive evidence is scored regardless of claims, with claim counts reported. Bounded RFC universe with an independent exception sweep and a zero-false-closure gate. Labels evolve with provenance | §2.5 |
| codex | M5 | MAJOR | **Fixed.** The cap is deleted, and plain RRF has no `document_id`. O excludes only the seed's unit. Isolated is the base and late the one contribution. Centering and fusion runs are inspected diagnostics. The V1 readout is standalone with qualified identity and roster hashes, avoiding the five defects. A high-precision identity check is added | §2.0, §2.3, §2.6, §3.2 |
| codex | minor ×2 | MINOR | **Fixed.** Mechanism wording: dilution and crowding are hypotheses, the overlap variant must state its change beyond the halo, P7 percentages are attribution diagnostics, and §5 is scoped to the same-key proxy. Cost labels: O streamed or sharded, 5.97 h is isolated only, the scan floor is 384-d illustrative | §1.4, §1.6, §2.2, §2.9, §2.10, §5 |
| agy | F1 | FATAL | **Fixed.** O is off in Stage 0, and Nomic O is gated on D-5(a) with m, θ, eligibility and merge rule specified, plus max(0, seed)·compat. R as in codex F2; the A2 contradiction is resolved, because both receive the same admitted assertions | §2.3.3, §2.6.1 |
| agy | F2 | FATAL | **Fixed.** As codex F1: persistent ledger, joint population, supersession-aware contract, G4a and G6, the A-hist tie allowed, custody declared as identifier-only, in-text notices scoped | §2.3.5, §3.4 |
| agy | F3 | FATAL | **Fixed.** The cap is removed. Plain RRF_k60(iso, late) is frozen a priori, and the SMOKE-selected rows are recorded as exploratory only. Arm A is upgraded to RRF(S_iso, BM25_env). The PCA result is recorded in §1.7 and D-2. The 3-RFC stranding is moot because there is no cap | §1.7, §2.3.2, §3.2, D-2 |
| agy | F4 | FATAL | **Fixed.** The direct judge adapter, with J2 non-Anthropic (Codex CLI) and a frozen claim map, aggregation, repeat pooling and controlling denominator (72). The `claude -p` invocation uses real flags; temperature is dropped and the caps are enforced server-side. Gates: mean ΔG floor; parity requires net E ≥ 0 and net G ≥ 0; the critical subset is defined | §3.1, §3.5 |
| agy | M1 | MAJOR | **Fixed.** A2 is in 1b. C is in 1a with cited-support crediting. 6 per edition, and pre-open action is scored separately from retrieval. A serialized G-table with a disposable race fixture. A current-rule check at G3 and G3b. D1 and D2 separated. Stage 1a instrument checks listed | §3.4 |
| agy | M2 | MAJOR | **Fixed.** One L−c plus P gives 744. R is removed from Stage 2. The 13.5k role is defined (no LOSS for promotion). Arm A is fixed a priori with no fit data | §3.2, §3.5 |
| agy | M3 | MAJOR | **Fixed.** On SMOKE, truncated rows are admitted with a custody flag that forces `OPEN`; strict refusal applies to new micro-corpora; all arms share the roster | §2.1.2 |
| agy | M4 | MAJOR | **Fixed.** `atlas_advance(bridge?)`; a server-side token budget with a pinned tokenizer; repeat charging; whole-request refusal; a server-side 12-call cap; handles valid within their bound pin | §2.7 |
| agy | M5 | MAJOR | **Fixed.** False exhaustion is counted over unsatisfied needs, with alternatives reported separately; `ingestion_omissions == 0`; `OPEN_UNCALIBRATED` | §2.5 |
| agy | M6 | MAJOR | **Fixed.** D-2 updated with the PCA and `bm25_envelope` results. D-7 reflects the round 3 stop, the owner's round 4, and the 28/72 bar at 2,048 tokens. The packet-replay arm P is added | §1.1, §1.6, §3.2, D-2, D-7 |
| agy | M7 | MAJOR | **Fixed.** No [S] field reorders live candidates: the cap is gone, O excludes only the seed unit, the ledger returns identifiers only. §2.0 states what custody may report. The V1 defects are gated by a standalone readout | §2.0, §2.6 |
| agy | m1–m8 | MINOR | **Fixed.** m1 PCA sign corrected (§0). m2 one-sided p stated. m3 review paths now resolve under `design/reviews/`, and the `probes/ops/` and `../latent_mcp.py` paths are corrected. m4 anchors :96, :97-99, :105-106. m5 crowding cited to agy 13:11Z:62 and labelled a hypothesis. m6 `atlas_*` prefix. m7 and m8 passed to the coordinator (§6.6), because only this file may be edited; the §1.1 provenance is updated | throughout, §6 |
| opus | M1 | MAJOR | **Fixed.** As agy F3, plus SMOKE declared a development panel for fusion and source-disjoint confirmation before any fusion-dependent WIN is quoted | §2.3.2, §3.5 |
| opus | M2 | MAJOR | **Fixed.** The missing exact-surface channel is declared. A Stage 2 precheck triggers the S_tok MaxSim channel. A vs L−c attributes the lexical share, because L−c is S_iso alone, i.e. A without BM25. D-5(e) is added | §2.0, §3.5, D-5 |
| opus | M3 | MAJOR | **Fixed.** As codex F2: writer, persisted form, read formula, rebuild rule (re-bind on unchanged digests), disclosure | §2.6, §2.6.1 |
| opus | M4 | MAJOR | **Fixed.** As codex F3. Length is kept out of the rubric (board e698) | §3.1 |
| opus | M5 | MAJOR | **Fixed.** As codex F1, including availability history, the joint population, identifier return, the supersession contract, G4a, G6 (opus's G4′) and the in-text scope | §2.3.5, §3.4 |
| opus | M6 | MAJOR | **Fixed.** 6 per edition with floors of 3/6 and 5/6; pre-open modality scored against them; A2 plus R removal and restoration. **Ceiling problem:** distractors are sized ≥10× the cap, and pre-open accuracy is R's primary Stage 1b measure | §3.4 |
| opus | M7 | MAJOR | **Fixed.** As codex M3: the mean ΔG ≥ −0.25 floor with a bootstrap CI | §3.5 |
| opus | m1–m6 | MINOR | **Fixed.** m1 "never compare late Nomic vs isolated BGE" restored and peer hunks merged (§1.6, §2.1.3, §3.2). m2 crowding is a hypothesis. m3 count restated. m4 J2 is non-Anthropic. m5 IDs chosen by a non-author, and the stop has a margin. m6 G3b in-document status-line edit | §2.10, §3.3–§3.5 |
| sentinel 1146Z | item 3 | FIX | **Fixed.** The exact P10 wording ("reach signal, not a significant completeness lift"; +7/−3, one-sided p=.17, all ICICI, reverses at U=20 and 2,048 tokens) is in Result 1, §2.0 and D-2 | Result 1 |
| sentinel 1146Z | item 4 | FIX | **Fixed** (unchanged from revision 1, re-verified by codex and agy round 2): (a) Hs/Hd is sentinel-confirmed; (b) background collapse is a hypothesis; (c) D-2's kill-clause result is recorded | §1.1, §1.5, §1.6 |
| sentinel 1245Z | item 3 / 6 | FIX | **Adopted.** The reader bar includes Nomic late (45/72 and 18/24). The stale WSP line is gone. There is no pass/kill overlap | §1.1, §3.5 |
| peers 12:13–14:10Z | authority abstention | — | **Adopted and strengthened.** Withdrawal never reselects; abstention comes from opened text; restoration is a new publication; rollback is only explicit or in-text | §2.3.5, §2.6 |
| peers | encoder/map pairing | — | **Adopted verbatim** (7369bb89 D-2 pin paragraph) | §3.2 |
| peers | PCA query centering | — | **Adopted**, with the sign corrected (centering subtracts the row bias relative to projected-native) | §0, §3.2 |
| peers | 78964411 R admission and critical path | — | **Adopted.** No standalone D-2; isolated default with late scored separately; the assertion contract, with no top-1 or pair dedup; packet replay; the joint-context gap stated | §2.6.1, §3, §5 |

---

## Plain-words summary

**Verdict.** Revision 2 answers every FATAL and MAJOR issue in the three round-2 reviews: 7 FATAL and 19 MAJOR in the files. The serving arm stays latent-only, and no custody field now changes a ranking. The three shared fatal issues are fixed this way:
- **Withdrawal** no longer decides authority. A persistent ledger surfaces identifiers, and the harness abstains from opened text using a retained "Obsoletes" witness.
- **R** has a real directional writer, a stored form, a read formula and controls. The writer is a teacher plus a validator of a different model family; the strings are discarded after encoding; A2 gets the same assertions.
- **Grading** uses a direct judge adapter that keeps the raw scores, with a frozen claim-to-score map and a non-Anthropic second judge.

**Key numbers.**
- The fusion cap from revision 1 scored 39/72 at U=100 and 22/72 at 2,048 tokens. It is deleted, and the replacement is plain RRF.
- Late chunking finds 18/24 zero-overlap needs against 6/24 and 11/16 authority needs against 4/16, but complete sets move only 38→42/72 (one-sided p=.17), and it reverses at tight budgets. Lexical envelope BM25 gets 12/16 on authority.
- Identity linking: exact key 56/80, latent BGE occurrence states 55/80, off 29/80.
- RFC grid: 6 cases per edition, with role-blind floors of 3/6 (2022) and 5/6 (2014).
- E2E-0 size:
  - Stage 0: 40 episodes;
  - Stage 1a: 176 episodes;
  - Stage 1b: 48 predictions and 60 episodes;
  - Stage 2: 744 episodes.
- Training GPU spent: 0.0 h.

**File written.** `experiments/atlas_lane/design/DESIGN.md` only. Nothing was committed.

**Suggested next steps.**
1. The builder applies items 1–12 of "E2E-0 changes" and runs Stage 0, then Stage 1a.
2. The sentinel diff-checks this revision against the three round-2 checklists instead of running a full round 3 (repair-cap rule).
3. R (§2.6.1) is built for Stage 1b in parallel.
4. The coordinator posts the issue #6 follow-ups and refreshes `design/BOARD_CANDIDATES.json`.

**Board candidates for the scout** (not written, because only this file may be edited):
- the `cap3/blk20` falsification (39/72 and 22/72);
- `bm25_envelope` matching late on authority (12/16) but not on zero-overlap (5/24 against 18/24);
- `grade.sh:349-357` overwriting scores;
- the `claude -p` CLI having no temperature or max-turns flag.
