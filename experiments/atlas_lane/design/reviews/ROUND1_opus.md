# D4 design review, round 1 — reviewer opus

Target: `design/DESIGN.md` (D3, 2026-12-01). The review is goal-aligned: it attacks the design so the lane reaches the owner's non-negotiables, and it never declares the program dead. I ran no experiment. Paths are relative to `experiments/atlas_lane/` unless another root is given. I read: DESIGN_PROGRAM, OWNER_IDEAS, PLAN, PEERS, GOAL.md:40-52, the cited probe and reader reports, the agy and codex 10:11Z reviews, SENTINEL_20261201T1045Z, the MID_LAYER attribution review, `probes/envelope/REPORT.md` (P10), the peers' `FIRST_END_TO_END_REVISION_BACKBONE.md` (9d42a99c) and `RFC_AUTHORITY_ROLE_REVISION_DIAGNOSTIC.md` (9addd02a), both from `origin/research-review`, and the last comments on issue #6. On curated board 42f4aec6 I ran `bb_list` and `bb_search` ("late chunk"). That search returned 0 entries, so nothing on the board covers P10 yet.

## Verdict first

**VERDICT: REVISE. There are 0 FATAL, 10 MAJOR and 9 MINOR issues.**

The skeleton holds up and I endorse it: honest post-mortems, exhaustive scoring, union with attribution, exact-read-only closure and an end-to-end loop as the next build. Five things prevent a CLEAN verdict:

1. **The newest evidence changes the design, and the design predates it.**
   - P10 shows that the text-prefix envelope the design specifies (§2.1.3, D-2) **failed** its gate.
   - A genuinely latent mechanism, Nomic late chunking, **passed** at U=100: 38→42/72 complete, zero-overlap 6→18/24, ICICI authority 4→11/16.
   - Late chunking **loses** at U=20 and at 2,048 tokens. That makes the read budget a first-order design variable.
2. **E2E-0 as specified cannot test the lane's central claim.**
   - Arm A already holds the same dense field as arm B. B's only additions are the [X] channels and the tool interface.
   - Its revision checkpoint can be passed by plain re-indexing.
3. **The headline proof is demoted.** The owner's headline is "finds (nearly) everything relevant", and E2E-0 makes evidence delivery a "secondary diagnostic only".
4. **The persistent state carries undeclared symbolic structure on the query path.** The authority register, the successor lookup and the regex span proposals are all on it. §2.0 says the opposite.
5. **The owner decision in §2.0/§5 is framed toward the [X] answer.** It does so even though a latent identity route is at measured parity.

---

## 1. Number spot-checks

| Design claim | Source checked | Result |
|---|---|---|
| WSP 28/72, indep 27, dense 38, random 30, 0/7 gates (§1.1) | `reader/FIX_ROUND2.md:4, 26-36` | ✔ |
| Flat dense 38/72 used as the BGE-era baseline throughout | agy `:110` labels it **`flat_dense` (Nomic, S1)**. P10 reproduces S1 Nomic exactly and gives **BGE isolated = 37/72** | ✘ encoder mislabel (m1) |
| Within 2,048: RRF 24, dense 21; U=100 union 33 (§2.3.2) | `FIX_ROUND2.md:12-21` | ✔ |
| 50 fit tasks against the 60 floor | `FIX_ROUND2.md:80` | ✔ |
| 58/96 wrong witness closer (24/32 ICICI) | agy `:133-139` gives ICICI `scored > wrong` in **8/32**, i.e. 24/32 wrong-closer | ✔ |
| Region oracle 54/72; ICICI 15/24; flat ICICI 6/24 | agy `:122, 127, 111` | ✔ |
| Key 29→56/80, +27/−0, p=1.5e-8; ctx3 55/80 | `probes/ops/REPORT.md:20-22` | ✔ |
| ICICI/Loong +0/−0; Dolphin −4 | `ops/REPORT.md:57-61` | ✔ |
| Layer-3 .88 vs .73; layer-12 .71 vs .86 | `ops/REPORT.md:41-53` | ✔ |
| P3: 28% sound skip at 2.85×, min flop fraction .97 | `ops/REPORT.md:75-83` | ✔ |
| N_any 96% / 84% | `ops/REPORT.md:93-94`, 239/249 and 53/63 | ✔. These are v3/v4 proxy-label miss sets, **not** round-2 adjudicated ones (m4) |
| BGE 486/612, Nomic 507/612; ICICI withdrawal ranks 1,575/3,713 | `probes/space/REPORT.md:3, 10` | ✔ |
| BGE 3,513 units/s | `space/REPORT.md:106` | ✔. I did not find the "22 min / 3.63 GB" projection at `:3`. Line 3 is the summary paragraph. Cite the exact projection line |
| 289/289 hashed, 0.0147% FPR, 64.5 MB, 103 s | `space/REPORT.md:126-130` | ✔ |
| 60% same-key (42,594/70,942); Hs_edge 59/80 | agy `:31-41` | ✔ numbers. ✘ **status**: SENTINEL_1045Z item 3 **CONFIRMED exactly**, but the design still says "not yet sentinel-recomputed" (§1.5, §6.1, D-4a) (m2) |
| "Deleting different-key edges raises it to 59/80" (Result-first 2) | agy `:40`; peer backbone ¶2; MID_LAYER review ¶3 | ⚠ incomplete. The rebuilt same-key-only arm is **54/80**. agy itself attributes 59 partly to saturation pruning (2,153 vs 526 pruned spans), and the peer says 59 "cannot be attributed to same-key scoring alone" (M8) |
| joint_corpus_v0 24 revisions; joint_prose_v1 53 | `PEERS.md:10-20` | ✔. Both are hand-parsed or calibrated-coordinate worlds, and joint_prose_v1 also passes with a random full-rank control. They are templates for lifecycle mechanics, not evidence of latent revision value |
| Paths `experiments/latent_mcp.py`, `atlas_transport_kernel/README.md`, `memory/native_workspace.py` | filesystem | ✔ all exist |

The numbers are accurate except for one encoder mislabel, one stale verification status and one omitted counter-number. Everything else I checked matched.

---

## 2. Is every persistent structure genuinely latent?

The owner's rule (DESIGN_PROGRAM non-negotiable 1; PLAN "HARD REQUIREMENT") says the world is latent state plus latent operators, that "queries are latent computations" and that "revisions are latent updates". §2.0 claims that "there is no symbolic graph or text table on the query path". That claim is false as written:

| Persistent object | On the query path? | Actually | Design's label |
|---|---|---|---|
| Dense unit field Z | yes | latent | latent ✔ |
| Hashed typed keys X | yes | inverted index in numeric form | [X] ✔ honest |
| Occurrence bank: key hash and occurrence→unit IDs | yes, bridge routing | symbolic join table | [X] ✔ |
| Occurrence spans | yes | **proposed by `KEY_RE` regex**. ctx3 spans are also regex-proposed (`MID_LAYER_RELATION_ATTRIBUTION_REVIEW.md` ¶"key_spans", ops_probe.py:703-715) | not stated ✘ |
| Authority register: status enum, effective interval, **successor handle** | yes. §2.3.5 "adds its successor … regardless of similarity" | a **symbolic table with pointer-following** | "[X] dates and status + latent status-line vectors" — understated ✘ |
| IDF weights on keys | yes | corpus statistic over strings | not stated |
| Live bit per pin | yes | symbolic mask | not stated |
| Overview regions | overview only | latent | ✔ |

On the query path, the one latent element beyond Z is a status-line vector that nothing reads algebraically. Revision, meanwhile, is symbolic: append rows and flip a bit. As written, v1 sits closer to "a dense index plus a symbolic authority table" than the owner's rule allows. P10 is what makes this fixable rather than a concession. Late chunking puts document context, including withdrawal and edition lines, **into each unit's latent vector**. It recovered 11/16 ICICI authority needs with no register at all, and it moved the Q23/Q24 notices to ranks 2 and 3. That is the latent candidate for the authority function, and the register should be its *control*, not the reverse (M7).

---

## 3. Is the post-mortem right about which assumption broke?

- **§1.1 WSP reader: mostly right.**
  - The witness-identity collapse is the measured root, and the confounds are correctly kept separate.
  - Add an information argument. The reader's input is a lossy function of Z (½ centroid + ½ witness), so it can beat Z·q only through task-conditional *joint* reasoning. The test must therefore include an arm whose input carries information Z·q lacks.
  - Late-chunked unit states are such an arm: they carry document context. Add them as arm (d) of the identity test.
  - Cite the already-announced Round 3 bar (≥77/96 true-beats-wrong and ≥41/72 at U=100; issue #6, the latest atlas comment) instead of restating an 80% gate (m5).
- **§1.2 operators and stopping: right.** The exact counterexamples close these routes.
- **§1.3 skipping: right.**
- **§1.4 extractors: right in direction, with an extrapolation flagged.**
  - "Type dominates identity at the last layer" was measured on BGE layers. It was not measured on GLiNER.
  - The design already asks for the GLiNER mid-layer diagnostic. Keep the claim scoped to BGE until that runs.
- **§1.5 ctx3: the conclusion is right, but two attributions are off.**
  1. **59/80 is not a clean identity number.** The same-key-only *rebuilt* arm gives 54/80. agy and the peer both say eligibility and saturation effects explain part of 59. The defensible statement is: "identity-carrying links give 54–59/80; different-surface links are net-harmful."
  2. **The broken assumption is two assumptions.** One is that contextual similarity supplies aliases; it is false on this panel. The other is that the relation was latent at all. It was not: candidate spans were **regex-proposed**, so the gain is "regex-proposed spans, linked through mid-layer vectors" (SENTINEL_1045Z:73). That matters for D-4. A latent identity channel must also propose its own spans, or it is still keyed on `KEY_RE`.
- **Missing post-mortem: P10's prefix envelope.** It failed. The likely broken assumption is that more document words in the *input text* would help, when in fact they drown short units: MuSiQue BGE 14→10. Late chunking works because it *conditions* each unit on its document without diluting the unit's own content pooling. The design should state this, because it is the first positive latent mechanism the lane has produced.

---

## 4. Is E2E-0 concrete, cheap and decisive?

It is cheap: about 300 agent runs, minutes to build and zero training. It is mostly concrete. **It is not decisive on the claims that matter**, for five reasons.

1. **It does not isolate the latent contribution (M3).**
   - Arm A has dense search over the same BGE/Nomic isolated field.
   - B−X is the same dense field reached through different tools.
   - So B vs A measures the [X] channels plus the interface, and B−X vs A measures the interface alone.
   - No arm compares a latent representation that A does not have. The design concedes this ("cannot show latent-specific value beyond arm B−X") but still labels the run "distance 0". For the *latent* claim it is distance ≥1.
2. **The headline metric is wrong (M4).** Non-negotiable 3 makes "finds (nearly) everything relevant" the headline proof, and PLAN's grading asks for recall "split into found by strong search too vs found only through the map". E2E-0 makes that diagnostic secondary and gates on graded correctness.
3. **The budget is mismatched (M5).**
   - Every comparison number the design cites is at U=100, which is about **13.2–13.9k delivered tokens** on average (P10 equal-token table).
   - E2E-0 caps opened evidence at **6,000 tokens**, and P10 shows rankings invert between U=100 and 2,048 tokens.
   - The 6,000 cap was chosen without evidence and may decide the result by itself.
4. **The revision test does not discriminate (M6).** Arm A's search index rebuilt on the revised corpus also answers withdrawal and supersession tasks whose text contains the new fact. "≥10/12" is passable by BM25. The peer backbone says the same: "no-op updates … do not qualify as useful maintenance".
5. **The smoke gate is statistically weak and under-specified (M9).** "B ≥ A on mean graded correctness" on 72 tasks, with one run per arm and an unqualified judge, is close to a coin flip when the arms are close. The harness model is also unnamed. If it is the OpenCode model, the judge grades its own outputs.

The reference-free grading is present in E2E-0 (`grade.sh`). The tool's own comment says to "check a sample against a stronger judge before relying on it" (`astra/tools/grade.sh:10`). That is listed as open item 6.4, but it belongs in the *feasibility checkpoint*.

The query-blind revision is present: the tasks are written before maintenance and hidden from the maintainer. One operational trap follows. If the held revision tasks live under a path containing `sealed` or `holdout`, the lane's own off-limits rule forbids every agent, including the grader runner, from opening them. Name the folder something like `revision_tasks_hidden/`, with an access log (m8).

---

## 5. Ranked directions: are they right, and what is missing?

Re-ranked against P10, the peer derivations and the owner's non-negotiables.

| New rank | Direction | Change from DESIGN.md |
|---|---|---|
| **1** | **Late-chunked contextual unit field** (Nomic late as the primary candidate, BGE late as a cheap twin) | **New, replaces D-2.** It is the only latent mechanism that beat its matched control: ICICI late-vs-mean +7/−3 complete and +9/−2 authority at U=100; zero-overlap 6→18/24. It is cheap: 0.92× the attended tokens of isolated and 54 s on the ICICI slice. Property tests: (a) a lexical document-expansion control (M2); (b) budget dependence, tested as a union of the late and isolated banks at 2,048 tokens. The U=20 loss suggests late chunking is a better *second* channel than a replacement; (c) the sentinel leakage check announced on issue #6 |
| **2** | **Calibrated coverage / false-exhaustion** | **New and missing.** "Finds everything" needs the harness to know when it is done. Residual and region stopping are dead (§1.2–1.3), and `DECLARED_FRONTIER_EXHAUSTED` is uncalibrated by default. Measure the **false-exhaustion rate**: the share of `status=exhausted` claims with gold still unread. Measure it on SMOKE per arm, then on a source-disjoint calibration split. This is the headline's own metric |
| 3 | D-1 multi-step need formation | Keep. Note that N_any is an oracle upper bound measured on proxy labels. Re-measure the miss sets on round-2 labels before quoting 96/84% |
| 4 | **Role- and edition-bound relation slots** (peer RFC option A) | **New.** The RFC 7234→9111 diagnostic proves that an edition-blind or role-blind representation is capped at 8/12 or 10/12 on a real revision. The design has no role or modality representation at all: its identity join is role-blind, and its register has no modality. Use the public RFC micro-corpus as a *development sanity panel* in E2E-0's revision stream. Compare a same-information typed exact join first, as the peer asks |
| 5 | D-3 authority register | **Demote to the control** of rank 1. Ask whether a query-blind symbolic register adds anything to late chunking. Keep the withdrawal-must-not-reinstate rule (M6) |
| 6 | D-4 binding-aware relation | Keep, and add a latent *span-proposal* requirement (§3). Step (a) is done. Its live part is the alias-rich panel |
| 7 | D-5 SGD reader | Keep gated on Round 3. Add arm (d), late-chunked states |
| 8 | D-6 conflicts | Merge into rank 4. RFC modality ("required" ∩ "prohibited" = conflict) is the concrete case |
| — | D-7 encoder upgrade | Fold into rank 1. P10 already shows that Nomic, not BGE, is where context pays: BGE late +6/−5 is noise, Nomic late +7/−3 on ICICI is not. The "16× cost" argument for defaulting to BGE also needs re-measuring under late chunking |

Also missing:

- **The publication backbone.** Adopt the peer's single history with expected-head CAS (`experiments/memory/native_workspace.py` pattern and tests). Distinguish source revision from fixed-source relation maintenance. §2.6 has no concurrency or history semantics, and `CorpusAtlas.save`'s last-writer-wins race is exactly the hazard the peer found.
- **The owner's Laya decider idea, on text.** Laya applied to candidate text, not soft tokens, could act as the per-unit "evaluate this?" decider over the union frontier. P8 closed medoids only. One cheap property test would answer it, and OWNER_IDEAS says every design must consider it.

---

## 6. Issues

### FATAL
None.

### MAJOR

**M1 · P10 is not incorporated. The specified envelope mechanism failed, and the winning latent one is absent.**
- **Problem.**
  - §2.1.3 and D-2 specify the text-prefix envelope, which failed the frozen gate (BGE 37→34, Nomic 38→37).
  - Late chunking passed (Nomic 38→42; ICICI 6→10/24; authority 4→11/16).
  - Result-first item 1 ("nothing latent has beaten a plain control") and §2.0 ("only the dense unit field is latent") are now stale at the evidence-reach level.
- **Fix.**
  1. Rewrite §2.1.3 as per-source late chunking. Keep each unit's own byte span, and declare the windowing: 512 positions for BGE, 2,048 for Nomic.
  2. Make the late field the primary latent candidate in E2E-0, with the isolated field as its matched control.
  3. Record the budget dependence (U=20 and 2,048 tokens: late < isolated) as a design constraint. Carry a late∪isolated union arm.
  4. Update Result-first and §5.

**M2 · There is no lexical document-expansion control for late chunking, and the zero-overlap gain is partly definitional.**
- **Problem.**
  - P10's own limits note that "the enrichment can supply words from the source that are absent from a small witness".
  - Classic BM25F with title, ID, date and status fields, or BM25 over enveloped units, is the obvious ordinary explanation, and no such arm exists.
  - Until it runs, 6→18/24 zero-overlap is not evidence for latent-only finding (non-negotiable 2).
- **Fix.** Add BM25-over-enveloped-units and BM25F arms at U=20, U=100 and 2,048 tokens on the same round-2 labels, before E2E-0 freezes. Report zero-overlap both against the witness span and against witness plus envelope text.

**M3 · E2E-0 does not isolate the latent contribution.**
- **Problem.** Arms A and B share the same dense field, so the run measures [X] channels plus interface. It is distance 0 for "agent with tools", not for the latent claim.
- **Fix.**
  - **Arm A:** BM25 plus *isolated* dense plus `read_exact`, the strong text agent.
  - **Arm B:** the atlas with the *late-chunked* field and latent occurrence-state routing, with no key strings persisted.
  - **Arm B-iso:** the same atlas tools with the isolated field, as the latent ablation of rank-1.
  - **Arm B−X:** B with the [X] channels removed.
  - **Arm C:** no corpus.
  - Per GOAL.md:47-49, also give the incremental exact evaluator equivalent evidence.

**M4 · The owner's headline proof is demoted to a secondary diagnostic.**
- **Fix.**
  - Make complete sufficient-set delivery into the harness's opened context **co-primary** with graded answers.
  - Split it into "also found by arm A" and "found only through the atlas", per PLAN's grading.
  - Report the zero-overlap and authority strata with one frozen normalizer (open item 6.3).
  - Add the false-exhaustion rate (direction rank 2).

**M5 · The 6,000-token cap is arbitrary and may decide the outcome.**
- **Fix.** Freeze two caps that match the evidence base: 2,048 tokens and about 13.5k tokens (the U=100 equivalent). Alternatively, give a single generous cap and report delivered tokens as cost. Either way, report every arm at both caps, because P10 shows sign changes between them.

**M6 · The revision test is passable by re-indexing, and the withdrawal semantics are unsafe.**
- **Problem.** §2.6 says "Authority successors are recomputed from surviving sources". Withdrawing the current edition can then silently reinstate the superseded one. The RFC diagnostic forbids this: missing current evidence means abstain, not roll back.
- **Fix.**
  1. Build the revision stream from edits whose effect must reach evidence that does **not** contain the edit text:
     - a withdrawal notice that must surface for queries lexically matching the operative body (the late-chunking propagation test: does a unit's vector move when only its document's status line changes?);
     - a cross-document supersession linked by circular ID;
     - withdraw-current → abstain;
     - a historical-pin request answered from old bytes;
     - restore as a *new* publication;
     - a stale pin;
     - competing writers (CAS).
  2. Include the RFC 7234/9111 public sanity rows.
  3. Run arm A on the revision tasks too. The checkpoint becomes "B beats A on revision tasks, and removal flips B as predicted", not an absolute ≥10/12.
  4. Adopt the peer's single publication backbone (expected-head CAS, staged verification, immutable history), and separate source revision from fixed-source relation maintenance.

**M7 · The query path carries undeclared symbolic structure (§2 table).**
- **Problem.** The authority register's successor pointer-following, the regex span proposals, the key IDF weights and the live bit are all on the query path. §2.0's "no symbolic graph or text table on the query path" is false.
- **Fix.**
  1. Correct §2.0 and §2.8 so that every one of these items is labelled.
  2. Make the latent route (late-chunked status context) the candidate for authority, and the register its control.
  3. Report every E2E-0 result with the share carried by [X] or symbolic items. The design already promises this for [X] channels; extend it to the register and the span proposer.

**M8 · The owner decision is framed toward the [X] answer.**
- **Problem.**
  - Condition 4 of the strict definition ("ablation costs recall the other channels do not recover") means that any latent channel *equal* to an exact one can never qualify. That is a definitional choice, not evidence.
  - The owner's rule is about where persistent state *lives*, not about incremental value over a symbolic twin.
  - A latent identity route (layer-3 occurrence states, with key strings dropped from the persisted artifact) is at paired parity with the exact join: 55 vs 56/80, +5/−6, p=1.0.
- **Fix.**
  1. Offer the owner a third option: **latent-first identity**. Layer-3 occurrence states carry the join, the exact join is a comparator or oracle and is not on the production path, and the parity gap is reported.
  2. Correct the 59/80 statement to "54–59/80 for identity-carrying links; different-surface links are net-harmful".
  3. Disclose that the spans were regex-proposed. The full D-4 then requires latent span proposal.

**M9 · The smoke gate is under-powered and the harness is unspecified.**
- **Fix.**
  1. Name the harness model, and make it different from both judges.
  2. Run 3 repeats per arm, since temperature 0 is not deterministic across providers.
  3. Gate on paired per-task wins and losses with a sign test and a predeclared margin, for example ≥+4 net paired tasks, *or* ≥25% fewer agent tokens with paired losses ≤ wins.
  4. Freeze the abstention-scoring rule for the 10 unresolved needs and for Q24's unresolved operative text.
  5. Move the 20-item strong-judge agreement check (open item 6.4) into the feasibility checkpoint, with a stated agreement floor.

**M10 · There is no direction for calibrated coverage, the metric the headline depends on.**
- **Fix.** Add direction rank 2 (§5). E2E-0 logs every `atlas_status` exhaustion claim with the gold-unread count, so the false-exhaustion rate is measured for free from the first run.

### MINOR

- **m1.** The flat-dense 38/72 baseline is Nomic S1; BGE isolated is 37/72 (P10). Label every baseline by encoder. The "default encoder BGE" in §2.1.4 is not the encoder behind the cited baseline.
- **m2.** Hs/Hd is confirmed exactly by SENTINEL_1045Z item 3. Update §1.5, §6.1 and D-4(a). Also note the sentinel's finding that the "Nomic + key 59/80" control is test-selected; the fit-selected value is 54/80.
- **m3.** §2.6 says "re-encode only that document … no index rebuild". That is valid for per-source late chunking, where the dependency lineage is the source. It is not valid for corpus statistics: key IDF, region centroids and k-means. Declare which statistics are recomputed on each revision, and cite the peer's rule that dependent rows must be rebuilt unless compatibility is proven.
- **m4.** D-1's N_any comes from v3/v4 proxy-label miss sets at U=20. Re-derive it on round-2 labels before quoting it as headroom.
- **m5.** In §1.1, cite the announced Round 3 bars (≥77/96, ≥41/72), and add late-chunked states as identity-test arm (d).
- **m6.** Cite the exact line for the BGE "22 min / 3.63 GB" full-ICICI projection. `space/REPORT.md:3` does not contain it.
- **m7.** The alex/057 label restoration must be adjudicated by a reader other than the design author and frozen before any arm runs. Write it as a label amendment with its own hash.
- **m8.** Do not put held revision tasks under any path containing `sealed`, `holdout` or `confirm`. Lane rules would bar every agent, including the grading runner, from opening them.
- **m9.** In D-7 and §2.9, re-measure Nomic's cost under late chunking. On ICICI it attended 0.92× the isolated tokens and ran in 54 s, against 257 s for the envelope. The 5.97 h isolated projection is the wrong comparator for the recommended arm.

---

## 7. What would make this CLEAN

1. Rewrite §2.1.3 and D-2 around P10's late-chunking result, its budget dependence and a lexical document-expansion control (M1, M2).
2. Rebuild E2E-0's arms so that a latent-only difference exists (M3).
3. Make evidence delivery and false-exhaustion co-primary with answers (M4, M10).
4. Use two frozen budgets (M5).
5. Use a revision stream that plain re-indexing cannot pass, with the abstain-not-rollback rule and the CAS publication backbone (M6).
6. Label every symbolic query-path item honestly (M7).
7. Give the owner a three-option decision that includes latent-first identity (M8).
8. Use a paired, repeated, qualified-judge gate (M9).

None of these needs new mechanisms or training. Only M2 needs a small CPU probe, which can run before E2E-0 freezes.

**VERDICT: REVISE**

---

## Plain-words summary

- **Verdict: REVISE.** No fatal flaws, 10 major issues, 9 minor ones. The design's structure is sound and its numbers are almost all right.
- **The biggest finding.** The design was written before the newest evidence and needs to catch up with it:
  - P10 shows that the document-envelope prefix it plans to adopt **failed**.
  - Nomic late chunking, a genuinely latent mechanism, **passed**: 38→42/72, zero-overlap 6→18/24, ICICI authority 4→11/16.
  - Late chunking loses at small read budgets, so the planned 6,000-token cap matters.
- **The end-to-end run is cheap but not yet decisive.**
  - Its two main arms share the same dense field, so the latent part is never isolated.
  - It demotes "finds everything relevant", the owner's headline proof.
  - Its revision tasks can be passed by plain re-indexing.
  - It allows a withdrawal to silently reinstate an obsolete rule, which the peers' RFC diagnostic forbids.
- **The latent requirement.** The query path contains an undeclared symbolic authority table and regex-proposed spans. The owner decision should include a latent-first identity option, since the latent route is at parity: 55 vs 56/80.
- **Stale or mislabelled numbers.** The 38/72 baseline is Nomic, not BGE. The Hs/Hd table is already sentinel-confirmed. The "59/80" should read "54–59/80".
- **File written:** `experiments/atlas_lane/design/reviews/ROUND1_opus.md`. Nothing else was edited.
- **Suggested next step:** revise DESIGN.md per §7, and run the small M2 lexical-expansion control on CPU before E2E-0 is frozen.
