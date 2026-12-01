# D4 design review, round 2 · opus

Target: `design/DESIGN.md` Revision 1, committed in `470f1147`, SHA-256 `0f663c06…bbec86e3`. This is the same bytes the codex and agy 13:11Z reviews read. Reviewed 2026-12-01 ~13:50Z. This is a read-only review: nothing was run, built or committed, and the only file written is this one.

**Process note.** While this review was being read, the working copy of DESIGN.md briefly contained unresolved merge markers (`<<<<<<< HEAD` / `>>>>>>> 68d7bb9a`) in Result-first, §2.1 and §4. The committed file is clean and keeps the Revision 1 side. That resolution **dropped the peer's HEAD-side text** from `d6fe44df`, `7369bb89` and `3b752bd4`: the "next discriminating test: qualify the joint corpus index" item and the D-2 encoder/map-pin paragraph. Most of the content survives in §3.2's rank rows (one Nomic snapshot, per-bank source-only maps, raw / full-rank centered / rank-128 centered / projected-native, no Qwen map). The coordinator should still tell the peers on issue #6 that their paragraphs were folded in rather than kept verbatim (m1).

## Verdict first

**VERDICT: REVISE. There are 0 FATAL, 7 MAJOR and 6 MINOR issues.**

- Revision 1 is a real step forward. The eligible arm is now latent-only by construction. The peer single-history backbone is adopted. Withdrawal is designed to abstain instead of reinstating the old rule. Gates are mutually exclusive. All 10 of my round-1 MAJORs are resolved or validly answered, apart from the residual issues noted below.
- **What is buildable now:** Stage 0, plus the lifecycle half of Stage 1 (pins, publication, withdrawal, restoration, stale writers), once three small fixes land: drop the cap3 fusion rule, replace the `grade.sh` wrapper, and decide the lexical channel (M1, M2, M4).
- **What is not buildable yet:** the R half of Stage 1, together with the withdrawal shadow. R has no write rule that can produce direction or role, no read formula, and no rule for surviving a rebuild (M3). The shadow has the multi-generation and authority-blind failures that agy and codex found (M5).
- **Repair-cap warning (CLAUDE.md §2.7.7).** A full D4 round 3 would be the third consecutive repair-only round. I recommend that the coordinator apply the fixes below and have the sentinel diff-check them against this list. On a clean diff check, Stage 0 and Stage 1a are authorized. That avoids a fourth full review round, and the lane still has **zero harness runs and zero graded answers**.

## 1. Number spot-checks (all against the cited files)

| Claim in DESIGN.md | Check | Result |
|---|---|---|
| P10: Nomic late 42 vs 38/72, zero-overlap 18 vs 6/24, ICICI authority 11 vs 4/16 | `probes/envelope/REPORT.md:5, 9-18` | ✓ |
| Late reverses at U=20 (23 vs 28) and at 2,048 tokens (ICICI 4 vs 6/24) | `envelope/REPORT.md:7` | ✓ |
| ops: off 29, exact key 56 (+27/−0), ctx3 55 (+26/−0; +5/−6, p=1.0) | `probes/ops/REPORT.md:44-50` | ✓ |
| Layer 3 separates identity best: .88 vs .73; layer 12: .71 vs .86 | `ops/REPORT.md:72-76` | ✓ |
| N_any 96% of 249 and 84% of 63 | `ops/REPORT.md:116-121` (239/249, 53/63) | ✓ |
| BGE 22 min / 3.63 GB full ICICI at `space/REPORT.md:3` | Line 3 contains it | ✓. **My round-1 m6 was wrong**, and the rebuttal is valid |
| Nomic 507 vs BGE 486/612 localized@100 | `space/REPORT.md:3` | ✓ |
| RFC bounds 8/12 and 10/12 | `derivations/RFC_AUTHORITY_ROLE_REVISION_DIAGNOSTIC.md:20-28` | ✓, but see M6 on how the design uses them |
| Stage 2 total 672 episodes | Recomputed: §3.2 lists L−c as three separate removals in Stage 2 (`DESIGN.md:523`), so the table should be 7×72 + 24 + 144 + 144 = **816** | ✗ (agy and codex agree; m3) |
| `grade.sh` raw fields recoverable through a wrapper (`:508`) | `astra/tools/grade.sh:349-357`: `gate()` overwrites `score[k]=4` in place before `print(json.dumps(score))`, and `reason` records only the key names | ✗ (M4) |
| Sentinel 1245Z item 6, stale line | `:93` now labels background collapse as a hypothesis | ✓ Fixed |
| Sentinel 1245Z item 6, contradictory pass and kill | Revision 0's `:338/:339` rows are replaced by the ordered gate at `:620-629`. The cheaper-tie and kill-on-cheaper contradiction is gone. A residual hole remains (M7) | Mostly fixed |

## 2. Are the persistent structures latent?

- **Serving state (S_iso, S_late, O, R, regions): yes.** It is numeric state in, or acting on, the Nomic or BGE layer-3 space. Exact keys, the register, the teacher join and BM25 are [C], kept off the eligible arm. Custody is [S].
- **The construction violates its own rule in two places:**
  1. **The fusion cap ranks by `document_id`** (`:300`, "cap each document at 3 units"). That is [S] custody entering relevance scoring, which §2.0 forbids (`:218`). It is also measured harmful (M1).
  2. **The shadow uses the [S] availability bit to decide the answer's authority state** (abstain or answer, `:315-322`). That is defensible as "custody says these bytes no longer exist". But the abstention decision is then authority-blind (M5). If it is kept, declare it as "custody-triggered abstention" and do not count it as latent authority handling.
- **An undeclared consequence of latent-only.** L has **no exact-surface channel**, because BM25 is [C]. This is the right reading of non-negotiable 1, but it has a measured cost that the design never states (M2).

## 3. Is the post-mortem right about which assumption broke?

- Yes, for §1.1–§1.6. Each closure is now scoped to the family actually tested, the hypotheses are labelled, and the P10 prefix post-mortem is correct: dilution of short units' own token pools.
- **One addition for §1.6.** On Dolphin, P10 has one unit per source (`envelope/REPORT.md:23`), so late chunking *cannot* help there. That makes "no Dolphin change" structural, not evidence that context does not matter. The Dolphin 2,048-token gap is lexical (M2).
- **One correction for §2.10, "within-document crowding".** This is still asserted as the mechanism behind late's tight-budget loss, and codex (1311Z #2) rightly calls it a hypothesis. agy's direct computation (1311Z §3) points the other way: ICICI sufficient sets need 4–11 units *from one circular* (Q1 7, Q6 8, Q28 11). What hurts at 2,048 tokens is more likely that each late unit's opened text is short relative to its envelope and metadata charge, not crowding. Label it a hypothesis, and add the per-bank cap test that codex asked for.

## 4. Is E2E-0 concrete, cheap and decisive? Can it be BUILT now?

- **Stage 0 (8 tasks, 32 episodes): concrete and cheap, but not decisive. It is not meant to be.**
  - It is buildable once M1, M2 and M4 are fixed and a non-author picks the four unnamed MuSiQue and Dolphin task IDs.
  - **Expected ceiling.** Of the four ICICI tasks, Q24 is unresolvable (abstention credit only) and Q8 is incomplete in every arm at U=100. At most ~6/8 tasks can discriminate on E.
  - The stop condition "A fails to beat C" (`:550`) needs a margin. I suggest A ≥ C + 2 tasks on G at the paired ≥1.0 step. On 8 tasks a 1-task difference is noise.
- **Stage 1a (lifecycle): buildable now.**
  - The G0→G5 events, the stale-writer race, restart and crash fixtures, and the A / A-hist / V0 arms need only S, O, custody and the NativeWorkspace pattern.
  - Add G4a (an unrelated edit *after* withdrawal) and G4′ (withdraw 7234 while 9111 stays available) to the event table (M5).
- **Stage 1b (R): not buildable.** See M3.
  - **There is also a ceiling problem.** The RFC micro-corpus is three sections plus distractors. At 2,048 tokens, A and L can probably both deliver 9111 §4.4 and 9110 §4.3.1 outright. The harness then reads the rule, so R₁ vs R₀ can change nothing in the answer *by construction*.
  - **Fix:** size the distractor set so the corpus exceeds the evidence cap by ≥10× (whole RFC 9110/9111 sections, still excluding Appendix B), *or* make R's own pre-open action-class prediction the primary R measure in Stage 1. The answer-level R test then moves to the second family, as §3.4 "Independence" already plans.
- **Reference-free grading:** the design is right (pinned evidence packet, claim rubric, no target answer, calibration gate), but the implementation path is impossible as written (M4).
- **Query-blind revision:** right in shape (events frozen before questions, maintainer sees only events and pins), but it rests on R and the shadow (M3, M5).

## 5. Are the ranked directions right? What is missing?

- **The order is defensible.** D-1 R is the only writable latent state, D-2 dual view, D-3 coverage, D-4 needs and Laya. I agree with folding agy's R-0 backbone into E2E-0.
- **Two things are missing:**
  1. **A latent exact-surface channel** (M2). This should be a direction, or part of D-5. Without it, "latent-only" may lose to BM25 on lexical tasks for a reason that has nothing to do with latent structure.
  2. **The newest evidence is not ingested.** agy's 1311Z SMOKE recomputation:
     - V1 rank-128 PCA drops Nomic late 42→37 (centered) and →36 (projected-native), with zero-overlap 18→8 and 16;
     - parameter-free `RRF(iso_full_cent, late_raw)` reaches 43/72 at U=100 and 25/72 at 2,048 tokens;
     - `RRF(iso, late, bm25_env)` reaches 45/72.

     These change D-2: its third kill clause, "gains vanish under projected-native", is already half-fired on SMOKE for the rank-128 map. But all of these were **selected on SMOKE**, the Stage 2 panel. They must not become the frozen rule (M1).
- **D-1's kill is fine.** Its property-test column should name the R read formula once M3 defines it.

## 6. Status of my round-1 MAJORs

| ID | Status |
|---|---|
| M1 P10 late not incorporated | **Resolved.** Late is the second view in L |
| M2 lexical expansion control | **Resolved.** BM25F and enveloped-BM25 rank rows, plus a two-way zero-overlap normalizer. They are computed inside Stage 0, which is acceptable because they are CPU-only and run before any episode |
| M3 latent contribution isolated | **Resolved** by L vs L−c, with A2 as the exact comparator. A new confound replaces it (M2 below) |
| M4 headline proof co-primary | **Resolved** (E co-primary, split by A/L, false exhaustion) |
| M5 arbitrary cap | **Resolved** (2,048 and ~13.5k tokens) |
| M6 revision passable by re-indexing; unsafe withdrawal | **Partly resolved.** Abstention replaces rollback; A and A-hist run on revision; CAS is adopted. Still open: shadow defects (M5 below), R cannot produce a re-index-proof effect (M3), and my "status-line edit inside a document moves its units' late vectors" event is still absent from G0–G5 (add it as G3b) |
| M7 undeclared symbolic structure | **Resolved**, except that the fusion cap reintroduces `doc_id` (M1) |
| M8 owner framing | **Resolved** (condition 4 amended; latent-first identity) |
| M9 harness and power | **Resolved.** One repeat instead of three is acceptable. The judge family is all-Anthropic (m4) |
| M10 coverage direction | **Resolved** (D-3) |

## 7. Issues

### FATAL
None. Nothing here makes the program unsound. Every issue below has a concrete fix of hours, not days.

### MAJOR

**M1 · The a-priori fusion rule (cap3/blk20) uses custody in ranking, is measured harmful, and SMOKE is now contaminated for any replacement.**
- **Problem.**
  - `:300` caps each document at 3 units per 20-handle block, which feeds `doc_id` [S] into [L] scoring.
  - ICICI sufficient sets need 4–11 units from one document, so the cap evicts them. agy measured 39/72 at U=100 and 22/72 at 2,048 tokens, below RRF 24/72 and union 23/72. The rule fails D-2's own kill.
  - There is no refill rule when a block has ≤6 documents.
  - agy's better rules were found on SMOKE, so adopting any of them as "a priori" would be test selection.
- **Fix.**
  1. Delete the cap.
  2. Freeze the L fusion as **plain RRF(S_iso, S_late) with k=60, raw scores, no `doc_id`**. It is parameter-free, it was the lane's standing a-priori fusion before agy's run, and it needs no SMOKE selection.
  3. Record agy's 43/72, 25/72 and 45/72 as **SMOKE-selected exploratory** rows, never as the rule.
  4. Any further fusion choice must be fitted on the round-3 TRAIN/DEV worlds, which sentinel 1245Z item 2 confirms are leak-free against SMOKE.
  5. State in §3.5 that SMOKE is now a development panel for fusion. A Stage 2 WIN that depends on the fusion rule needs the source-disjoint confirmation panel before it is quoted.

**M2 · The latent-only arm has no exact-surface channel, and the measured lexical gap may decide Stage 2 by itself.**
- **Problem.**
  - A includes BM25 and L does not.
  - At 2,048 tokens on Dolphin, BM25 and RRF(iso, BM25) complete 14/24, while Nomic iso, Nomic late and the fusion all complete 9/24 (agy 1311Z §3.2).
  - That is −5 tasks on one third of SMOKE before any latent mechanism acts, which already meets the LOSS threshold (net E ≤ −4).
  - L−c cannot detect this, because L−c lacks BM25 too.
  - The result would be read as "the atlas adds nothing" when it actually means "latent-only lacks exact surface match".
- **Fix.**
  1. Add a **latent exact-surface channel** that satisfies §2.0. The cheapest option is already built: encode the need's own `KEY_RE`-proposed spans at layer 3 and match them against O by cosine. That is *query-side* O routing, used as a first-hop channel and not only on `bridge`. Fuse it into L's RRF.
  2. Alternative: Nomic per-token states with late-interaction MaxSim, which is numeric and needs no index strings.
  3. In Stage 0, compute the **rank-row precheck before any episode**: complete@2,048 for L's frozen state vs A's. If L trails A by ≥4 tasks on any panel, Stage 2 is predetermined. Stop and fix the channel instead of spending 816 episodes.
  4. Add an **A-lat** row to Stage 2 (A without BM25) so that the lexical share of any A vs L gap is attributed.

**M3 · R is not specified well enough to build, and as written it cannot carry direction or role.**
- **Problem.**
  - **The write rule cannot produce direction.** R is proposed "by O compatibility and late-context compatibility" (`:397`). Both are symmetric cosines, so they cannot separate a→b from b→a, or the target role from the Location role. They cannot carry modality either.
  - **The proposals contradict the peers' backbone,** which says "if extraction cannot retain predicate/role, don't substitute entity similarity".
  - **The role code is undefined.** "Pair of role-position contextual states" (`:263`) does not say what a role position is.
  - **There is no read formula.** No equation says how a need vector q interacts with R's role and edition codes (`:310-314`).
  - **A2 has nothing to share.** `:276` gives A2 "the same teacher observations as R", but no teacher exists in R's writer.
  - **R cannot survive a source revision.** G3 fully rebuilds O, so R's occurrence addresses dangle, and nothing says how R is re-bound.
  - **`KEY_RE` misses the decisive link.** It is capitalized-only, so it cannot propose lowercase "origin" in 9110 §4.3.1.
- **Fix: one concrete R.**
  1. **Writer.** A query-blind teacher (a cheap LLM, pinned, which sees only the new-generation sections) emits directional claims. Each claim is `(head span, tail span, relation phrase, modality ∈ {required, optional, prohibited, unresolved}, edition span)`, with byte locators.
  2. **Persisted latent form.** For each claim, store:
     - head and tail as O rows at those spans (create O rows on demand when `KEY_RE` did not propose the span, which fixes "origin");
     - `r = Nomic("search_document: " + relation phrase)`;
     - a modality vector, taken from four frozen Nomic prototype embeddings;
     - the edition vector, taken from S_late of the edition span;
     - the witness locators.

     **The strings are discarded.** The same strings go to A2 as its typed table, which is exactly same-information.
  3. **Read.** `score(q, claim) = cos(q, r) · max(cos(O_q, head), seed)`. Route to the tail. The pre-open prediction is the nearest modality prototype, logged before any opening.
  4. **Rebuild.** Entries are keyed by (source digest, span). On rebuild, the vectors are recomputed from the new O and S_late at the same spans when the digest is unchanged. Entries on changed sources are dropped and re-proposed by maintenance (the peers' "rebuild dependent R").
  5. **Disclosure.** Teacher reads are construction-time reads, like the backbone's "disclose teacher text reads during construction".

  Whether this counts as latent maintenance or teacher distillation is exactly what A2 versus L then measures.

**M4 · The grading path is unimplementable as written.**
- **Problem.** `grade.sh:349-357` mutates `correctness` and `usefulness` to 4 before printing, so no wrapper can recover raw fields (`:508`). The judge prompt also has no slot for the evidence packet except the rubric file. J2's weight, its disagreement rule and its budget are undefined when J2 *is* present.
- **Fix.**
  1. Write one frozen `e2e_grade.py` that calls the pinned Haiku backend directly with the evidence-packet prompt. Log `grade.sh`'s mechanical checks as separate fields, without mutating scores.
  2. Freeze aggregation: the mean over J1 passes, J2 reported side by side, never averaged in. A J1/J2 disagreement of more than 2/10 on a task is flagged and that task is reported both ways.
  3. Note the board's evidence that the Haiku judge misreports length (curated board e698). Keep length out of the rubric.

**M5 · The withdrawal shadow forgets after a second publication, and it fires on obsolete withdrawals.**
- **Problem.** Confirmed with agy P0 and codex #3.
  - It scores only the *parent* publication, so G4 followed by an unrelated G4a loses the withdrawal.
  - It is authority-blind: withdrawing obsolete 7234 while 9111 is live makes every current-rule question abstain.
  - The rank population is undefined: ranked among themselves, withdrawn rows are always rank 1.
  - In-text withdrawal notices (ICICI Q23/Q24) are out of scope, but this is unstated.
- **Fix.**
  1. The manifest keeps an **availability history**. The shadow scores every row unavailable at pin g that was available in any ancestor publication since that source's last restoration.
  2. Withdrawn rows are ranked **jointly** with active rows in one population, and the shadow fires only if a withdrawn row ranks within the need's frozen frontier (top-k_shadow, frozen).
  3. The shadow returns the withdrawn source's **pinned citation identifier** from custody, never its text.
  4. The harness contract becomes: *abstain on a current-rule question unless an opened available source explicitly supersedes that identifier* (for example, 9111's "Obsoletes: 7234"). The authority judgement stays with the harness reading text, and the custody trigger is declared as custody.
  5. Add events **G4a** (unrelated edit after withdrawal; the answer must still abstain) and **G4′** (withdraw 7234 with 9111 live; the answer must not abstain) to Stage 1.
  6. State that in-text notices are a retrieval problem (D-2 reach), not a shadow problem.

**M6 · The Stage 1 question grid and the attribution arms are mis-specified.**
- **Problem.**
  - **The grid cannot be asked at one edition.** The RFC grid is 3 B-variants × 2 editions × 2 roles. At a fixed current edition there are **6** cases, not 12 (`:574`).
  - **The bounds are pinned to the wrong measurement.** Scoring "which edition section is surfaced" against the 8/12 role bound is invalid (`:585`): a role-blind edition router gets edition retrieval right. The bounds apply only to a pre-open **action-class** prediction.
    - For reference, a role-blind predictor gets 3/6 on the 2022 column and 5/6 on the 2014 column (8/12 pooled).
  - **A2 is missing.** The Stage 1 arms omit A2, yet the interpretation at `:593` relies on it.
- **Fix.**
  1. Ask 6 cases per edition, and report the role-blind floors 3/6 (2022) and 5/6 (2014).
  2. Score M3's pre-open modality prediction against those floors.
  3. Add A2 to Stage 1, plus one R removal and restoration over identical source bytes (codex #4).

**M7 · The WIN gate admits a uniform answer-quality drop.**
- **Problem.** G counts a task only at |Δ| ≥ 1.0/10. L losing 0.9/10 on every task gives net G = 0, so E ≥ +4 declares a WIN (`:613, :627`).
- **Fix.** Add a paired mean noninferiority floor to WIN and CHEAPER AT PARITY: mean ΔG ≥ −0.25/10, with a bootstrap CI reported. Any mean ΔG ≤ −0.5 is a LOSS.

### MINOR
- **m1.** Post on issue #6 that the merge kept Revision 1, and say where the D-2 peer text lives now (§3.2 rank rows). The current D-2 row has lost the explicit "never compare late Nomic against isolated BGE" sentence, so restore it.
- **m2.** In §2.10, label "within-document crowding" a hypothesis and add the per-bank cap test (§3 above).
- **m3.** Stage 2 has 816 episodes and 2,448 judge calls. Alternatively, freeze one composite L−c and explain why per-component attribution is deferred.
- **m4.** H, J1 and J\* are all Anthropic. Make J2 or J\* non-Anthropic where available, for example the GPU-lane `ref_grader` once board signal s23, "is ref_grader trustworthy", is resolved. Otherwise state the monoculture limit with every result.
- **m5.** In Stage 0, name the four MuSiQue and Dolphin task IDs before the freeze (by a non-author), and give the A-beats-C stop a margin (§4).
- **m6.** Add a status-line edit inside one document as G3b: do that document's other late vectors move, and does the edit reach queries about its operative body? This is my round-1 M6 item 1, still not included.

## 8. What would make this CLEAN (diff-checkable)

1. Fusion = RRF(S_iso, S_late, query-side O), with no `doc_id`. agy's rows are marked SMOKE-selected.
2. Stage 0 runs the rank-row precheck before any episode. A-lat is added.
3. R writer, read formula and rebuild rule as in M3. A2 is fed the same claim strings.
4. `e2e_grade.py` replaces the `grade.sh` wrapper, and the aggregation is frozen.
5. Shadow: availability history, joint population, an identifier-only return, a supersession-aware contract, and the G4a, G4′ and G3b events.
6. RFC grid at 6 per edition with 3/6 and 5/6 floors. A2 and an R removal/restoration are in Stage 1.
7. Mean-ΔG noninferiority in the gates, and an episode count of 816.

Items 1, 2 and 4 unblock Stage 0. Items 5 and 6 (the lifecycle part) unblock Stage 1a. Item 3 unblocks Stage 1b. I recommend building Stage 0 and Stage 1a as soon as items 1, 2, 4 and the lifecycle half of 5 and 6 pass the sentinel's diff check, without a full round 3.

## Blackboard
- `bb_list` found the curated board `42f4aec6`, with 1,237 entries.
- `bb_search` for "abstain" and "grader" found no atlas entries. Relevant hits: e278 (OpenCode free tier unavailable, which supports recording J2 as absent) and e698 (the Haiku judge misreports length).
- `bb_synthesis` was too large to return (94.5k characters). I read only the lines matching atlas, withdraw, late chunk, judge, abstention and revision, not the whole output; that grep found open signal s23 (ref_grader trust).
- Nothing was written to the board, and no BOARD_CANDIDATES file was written, because the task allows only this one file. The candidate observations are the M1/M2/M4 measurements cited from agy 1311Z and the `grade.sh` mutation at `:349-357`.

## Plain-words summary
- **Verdict: REVISE**, with 0 FATAL, 7 MAJOR and 6 MINOR issues. Revision 1 fixed all ten of my round-1 MAJORs, and the serving arm is now genuinely latent-only.
- **What still blocks it:**
  - a fusion rule that ranks by document ID and loses to plain RRF;
  - no exact-surface channel in L, which measures −5/24 on Dolphin at 2,048 tokens and could alone produce a LOSS;
  - an R that cannot represent direction or role and has no read formula;
  - a grader wrapper that cannot work, because `grade.sh` overwrites the scores;
  - a withdrawal shadow that forgets after one publication and fires on obsolete withdrawals;
  - an RFC grid mis-sized at a fixed edition (6 cases, not 12);
  - a WIN gate that allows a uniform −0.9/10 drop in answer quality.
- **Numbers checked:** P10, ops, the layer table, N_any and the BGE projection line are all correct. My round-1 m6 was wrong. The Stage 2 episode count is 816, not 672.
- **File written:** `experiments/atlas_lane/design/reviews/ROUND2_opus.md` only.
- **Next step:** apply checklist items 1, 2, 4 and the lifecycle half of 5 and 6, have the sentinel diff-check them, then build E2E-0 Stage 0 and Stage 1a immediately. R (item 3) follows in parallel. Skip a full round 3, because of the repair-round cap.
