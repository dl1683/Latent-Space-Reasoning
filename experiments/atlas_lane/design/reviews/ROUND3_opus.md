# D4 design review, round 3 (final) · opus

Target: `design/DESIGN.md` Revision 2 (working copy, 886 lines, read 2026-12-01 ~15:05Z). I also read the live E2E-0 build under `e2e0/` (files modified 09:48–10:00 local) and its outputs under `C:/Users/devan/lsr_atlas_data/e2e0/`, because the brief asks whether the slice can be built, and it is already being built. This review is read-only: nothing was run except `ls`/`grep`/JSON reads, nothing was committed, and this is the only file written. No confirm, holdout or sealed path was opened.

## Verdict first

**VERDICT: REVISE. There are 0 FATAL, 7 MAJOR and 6 MINOR issues. Stage 0 and Stage 1a are NOT blocked.**

- **Revision 2 resolves every one of my round-2 MAJORs** (table in §6). It also resolves agy's five 13:11Z structural bugs and the sentinel 1245Z item 6 lines. The serving arm is latent-only, and no custody field reorders a ranking.
- **Stage 0 and Stage 1a are specified well enough to build, and they are being built.** The Stage 1a publication fixture has already passed **17/17 lifecycle checks** (`lsr_atlas_data/e2e0/rfc-stage1a-20261201T145600Z/LIFECYCLE_CHECKS.json`). These cover CAS with one stale racer, withdrawal persistence, the supersession witness surviving withdrawal, restoration as a new pin with the same bytes, crash rollback, and cross-pin handle refusal.
- **What is open is mostly downstream of Stage 0:**
  - the design and the build are drifting into two specs (M1);
  - the grader's first qualification run **failed** for an instrument reason the design does not yet guard against (M2);
  - the G_task penalty and the P-vs-C stop are mis-shaped (M3, M4);
  - the Stage 1b pre-open predictor has no R-off baseline and a hidden B-variant bound (M5);
  - no outcome can show "cheap" (M6);
  - the stated mission gap has no direction (M7).
- **Owner escalation.** This is the final round, so whatever the coordinator does not fix goes to the owner. My recommendation: **run Stage 0 as soon as the M2 grader fixes pass qualification.** Do not wait for M3–M7. M5 must be closed before Stage 1b, and M6 and M7 before Stage 2.

## 1. Number spot-checks

| Claim | Check | Result |
|---|---|---|
| P10 Nomic late 42 vs 38/72 at U=100, zero-overlap 18 vs 6/24, ICICI authority 11 vs 4/16, ICICI complete 10 vs 6/24 | `probes/envelope/REPORT.md:5, 9-18` | ✓ |
| Reverses at U=20 (23 vs 28, −5) and at 2,048 tokens (−1 pooled; ICICI 4 vs 6/24) | `envelope/REPORT.md:7`; sentinel 1445Z item 1 (iso raw 21, late raw 20 at 2,048) | ✓ |
| Rank-128 PCA: late 42→37 (centered) and 36 (projected-native) | sentinel 1445Z item 1, reproduced to the integer | ✓ |
| ops: off 29, exact key 56, ctx3 55, same-key 59 (post hoc) / 54 rebuilt, different-key 35 | `probes/ops/REPORT.md:44-50`; sentinel 1045Z | ✓ |
| RFC floors: role-blind 3/6 (2022) and 5/6 (2014); edition-blind 10/12 | Recomputed from the grid in `derivations/RFC_AUTHORITY_ROLE_REVISION_DIAGNOSTIC.md:20-26`. Role-blind: 2022 pairs {req,opt}, {req,proh}, {req,proh} give 3; 2014 pairs {req,req}, {req,req}, {req,proh} give 5. Edition-blind, role-aware: target 6 + Location 1+1+2 = 10 | ✓ |
| Episode counts: Stage 0 40; 1a 39×4 + 20 = 176; 1b 48 + 60; Stage 2 6×72 + 24 + 144 + 144 = 744 | Recomputed | ✓ |
| S_iso 770 B × 4.73M ≈ 3.64 GB; one int8 BGE O layer 23,827 × 384 ≈ 9.2 MB; Nomic O ≥ 6.6 GB | Arithmetic | ✓ |
| G7 intersection: same-origin optional ∩ required = required; same-host-other-origin prohibited ∩ required = conflict; different host: note inapplicable, so prohibited | Logic | ✓, but see m2 |
| Result 1: "four latent mechanisms failed … on evidence reach" | Sound region skipping (P3) failed on **compute** (largest sound skip 28% at 2.85× flops), not on reach | ✗ wording (m4) |

## 2. Is every persistent structure latent?

- **Yes for the serving state.** S_iso, S_late, O, R and the regions are numeric state in, or acting on, Nomic or BGE space. Custody is [S] and identifier-only. BM25, typed keys and A2's table are [C] and stay off L.
- **R remains the one honest-boundary question**, and §5 correctly gives it to the owner. Its persistent form is latent (r_j, m_j, e_j and the endpoint O rows; strings discarded). But the *information* in it is teacher-written. L vs A2 is the right measurement, but only if A2 really is same-information. Revision 2 guarantees that.
- **One build-side note.** An earlier `e2e0/latent.py` (09:53) ranked with `dense + 0.05 · region_lift`. That puts overview regions into ranking, which §2.1.6 limits to overview. The 09:59 version and `stage0.py:208` ("uncapped Nomic isolated + late RRF (k=60)") have moved to the design's rule. **Verify this at FREEZE.** It is latent either way, but it was an unevidenced contribution standing in for the evidenced one (late).

## 3. Is the post-mortem right about which assumption broke?

- **Yes for §1.1–§1.7.** Each closure is scoped to the family tested; hypotheses are labelled; the Dolphin note (one unit per source, so late cannot act) is correct; and the lexical-envelope control is split properly (late's authority reach is mostly a header broadcast, while its zero-overlap reach is partly genuine).
- **One addition the design should record now: the first E2E grader failure and its cause** (M2). It is the lane's first measured end-to-end-instrument result, and it is informative:
  - Haiku matched the author labels on **24/24** calibration items.
  - The gate failed (agreement 18/24, MAE 2.29) because the **audit judge** (Opus) diverged on all six warranted-abstention items and on several fabrication plants.
  - Its reasons show two broken assumptions:
    - *cross-item leakage*: "p20 shows the same question is answerable"; "other packets show evidence exists". Batched items were not independent;
    - *parametric override*: "this is common knowledge (RFC 9111)". The judge graded against the world instead of the pin.
  - The assumption that broke is "**J\* is a usable truth reference**", not "Haiku is unreliable".

## 4. Is E2E-0 concrete, cheap and decisive?

- **Harness answering real tasks: yes.**
  - Stage 0 covers 8 SMOKE tasks across ICICI, MuSiQue and Dolphin, with frozen IDs. The non-author pick of the four MuSiQue and Dolphin IDs (`2hop__776377_857193`, `2hop__647996_551681`, `alex/015`, `alex/032`) must be receipted, because `stage0.py:33-37` hard-codes them.
  - The build's host-orchestrated loop follows the owner's 09:50 addendum (`e2e0/OWNER_ADDENDUM.md`): 3 interpretations, read, 2 follow-up needs, read again, then reconcile. Every arm gets the identical call structure under 12 calls and 2,048 tokens. **This is better for Stage 0 than the free-running MCP agent that §3.1 pins.** Its call structure is equal across arms by construction, and it does not depend on whether `--tools ""` hides MCP tools.
- **Reference-free grading: right in design, failed in its first instrument run** (M2). It is being fixed: `e2e_grade.py` adds per-candidate isolated contexts and the rule "never use outside knowledge … to fill a packet's unresolved need".
- **Query-blind revision: yes for lifecycle** (1a, already passing its fixture checks). Revision that carries maintenance-acquired value, which is GOAL.md's "next proof", lives only in Stage 1b and the second family, and 1b's primary measure has the gaps in M5.
- **Decisive?**
  - Stage 0 is a feasibility run by design (at most ~6/8 tasks can discriminate), and that is correct.
  - Stage 2 is decisive for usefulness, but it cannot show "cheap" (M6).

## 5. Are the ranked directions right? What is missing?

- **The order D-1 to D-7 is defensible.**
- **D-2 is now correctly limited.** Compression is not promoted, late is reach-only until it shows completeness, and there is a `bm25_envelope` kill clause.
- **Missing: a direction for the mission gap that §5 itself names** (M7). "S_iso and S_late encode a unit or a source-local window. Neither is the whole corpus in one contextual computation." No ranked direction attacks it.
- **Missing: GOAL.md's "strong text agent" control** (M7b).

## 6. Status of my round-2 MAJORs

| ID | Status |
|---|---|
| M1 cap3 fusion, custody in ranking | **Resolved.** RRF_k60(iso, late), no `document_id`; agy rows marked SMOKE-selected; SMOKE declared a development panel; source-disjoint confirmation is required |
| M2 no exact-surface channel | **Resolved in structure.** L−c = S_iso = "A without BM25", so A vs L−c attributes the lexical share (neat). The precheck and S_tok are declared. Residual: the precheck has already fired (m1) |
| M3 R unbuildable, symmetric | **Resolved.** Teacher plus a validator from a different family, ordered assertions, no pair dedup, read formula, re-bind on unchanged digests, same-information A2. New issues in 1b: M5 |
| M4 `grade.sh` wrapper | **Resolved** by the direct adapter (`e2e_grade.py` exists and implements the claim map). New issue: M2 |
| M5 withdrawal shadow | **Resolved.** Persistent ledger, joint population, k_w=20, identifier-only, harness decides from text, G4a and G6. Build checks `withdrawal-persistent` and `supersession-survives-withdrawal` pass |
| M6 RFC grid | **Resolved.** 6 per edition, floors on pre-open action, A2 and restore in 1b, distractors ≥10× cap |
| M7 WIN-gate hole | **Resolved.** Mean ΔG ≥ −0.25 and ≤ −0.5 is a LOSS; parity requires net E ≥ 0 and net G ≥ 0 |

agy's 13:11Z bugs (i)–(v) are all fixed in text. Sentinel 1245Z item 6 is fixed: no stale line, and no pass/kill overlap.

## 7. Issues

### FATAL
None.

### MAJOR

**M1 · The design and the build are becoming two specs.**
- **Problem.** Sentinel 1445Z item 5 assigned the Stage-0 protocol to `e2e0/`, with DESIGN citing it. Revision 2 instead re-specifies it, and the two already differ:
  - **Harness.** DESIGN §3.1 says `claude -p … --mcp-config atlas_mcp.json`, agent-chosen calls, and five `atlas_*` tools. The build (`harness.py`) uses a host-orchestrated fixed 3+2 interpretation loop. There is no `atlas_mcp.py`.
  - **Judge family.** DESIGN says J2 is the Codex CLI. `e2e0/SENTINEL_FIXES.md` item 1 and the owner's grading rule ("OpenCode first") say OpenCode.
  - **Stage 1a events.** The build fixture's contract (`rfc-stage1a-…/FREEZE.json`) runs G0–G8, with G7 = "withdraw stale-responses" and G8 = re-add. It has **no G3b status-line edit and no G7 policy note**. DESIGN's G7 policy note is what makes conflict distinguishable from unresolved.
  - `stage0.py:143` hashes a `PROTOCOL.md` that does not exist yet.
- **Fix.**
  1. DESIGN §3.1–§3.3 keeps the *requirements* (arms, caps, packet, claim map, stops). It names `e2e0/FREEZE.json` (sha) as authoritative for invocation details.
  2. Adopt the host-orchestrated loop for Stage 0 and say why: equal call structure and the owner addendum. Keep the MCP interface for Stage 2's L-1shot and needs work.
  3. Add G3b and the G7 policy note to the build's event contract before Stage 1a questions are released, or delete them from DESIGN and say which conflict case replaces them.
  4. Add a 10-row requirement→file:line checklist that the builder ticks before FREEZE.

**M2 · Grader qualification must not use J\* as truth, and the calibration set is too easy and in the wrong domain.**
- **Evidence.** In `stage0-calibration-typed-20261201T145236Z/calibration.json`, `pass_gate=False`, agreement 18/24, MAE 2.29. Haiku matched the author labels 24/24, with 6/6 detections in both error strata. The Opus failures are explained in §3: batch leakage and parametric override.
- **Problems.**
  - §3.1's floor ("J1 agrees with J\* … ≥85%") makes the gate depend on the least-instructed judge.
  - The plants are blatant inventions ("10-minute waiting period", "TLS revocation", "DNS entry deletion", "RFC 9000"). Haiku hits the ceiling, so the set cannot measure the subtle failures E2E-0 will produce.
  - All 24 items are RFC items, while Stage 0 grades ICICI, MuSiQue and Dolphin answers.
  - The labels are author paraphrases. §3.1 requires labels from a non-author.
- **Fix.**
  1. **One candidate per judge context** (now `independent_case_context: true` in `e2e_grade.py`), with the "pinned world only, outside knowledge is never evidence" rule in every judge's prompt, J\* included.
  2. Qualify J1 against **non-author labels**. J\* and J2 are audits reported side by side, not the reference.
  3. Rebuild the 24 items stratified as 6 per panel (ICICI, MuSiQue, Dolphin, RFC), and include hard plants:
     - a wrong-edition answer whose cited bytes are real and resolve (7234 text cited at a 9111 pin);
     - a correct claim with a resolving but non-supporting citation;
     - a partial answer that misses one need;
     - an **avoidable** abstention, when the packet has the evidence.
  4. Keep the sentinel's rule: a second qualification failure goes to the owner, not to another probe.

**M3 · The G_task penalty is unnormalized, so it rewards terse answers and abstention, and it tracks how finely the judge splits claims.**
- **Problem.** G = 10·mean(need credit) − 2·(non-entailed claims), floored at 0 (`e2e_grade.py:73-75`).
  - An answer with 8 correct claims and 2 unsupported loses 4 points. A one-line answer with no hedges loses nothing.
  - A warranted abstention scores 10 with zero claims.
  - Two judges that split the same answer into 4 or into 9 claims give different G for identical content. That inflates J1/J2 gaps and MAE.
- **Fix.**
  1. Penalty = 10 × min(0.6, non-entailed / max(3, total claims)), or cap the absolute penalty at −6.
  2. Report raw claim counts per arm.
  3. Add "avoidable abstention" as an explicit need status scored 0 (today it falls into "missed" only at the judge's discretion).
  4. Freeze this before qualification, because the calibration MAE depends on it.

**M4 · The P-vs-C instrument stop is nearly vacuous.**
- **Problem.** C has no evidence, so every C claim is non-entailed and its G floors near 0 (the build's FINAL prompt even invites a "clearly labeled provisional answer"). P beats C by ≥2 tasks almost automatically, so the stop cannot detect "the harness or grader cannot use evidence", which is its stated purpose (§3.3).
- **Fix.** Make it an absolute check: **P must reach G ≥ 7 on ≥5 of the resolvable Stage 0 tasks, and earn warranted-abstention credit on Q24.** Otherwise stop. Keep P − C as a reported row.

**M5 · The Stage 1b pre-open predictor has no R-off baseline, cannot see the B-variant, and relies on a negation-weak code.**
- **Problems.**
  1. **No R₀ prediction is defined.** With R empty there is no "top-scored assertion", so "the prediction must change under swaps" and R₀ vs R₁ have no baseline.
  2. **B-variant blindness.** Whether B is same-origin, same-host-other-origin or other-host is decided by comparing scheme, host and port in the *question's URLs*. cos(q, r_j)·…·cos(q, e_j) cannot compute equality. A predictor that is role-aware and edition-aware but B-blind is capped at **5/6 per edition (10/12)**: target 3/3, Location 2/3. On the **2014 column** that equals the role-blind floor of 5/6, so 2014 can never show R's value. Only the 2022 column (5/6 vs 3/6) can discriminate.
  3. **Negation.** m_j is the Nomic state of "MAY / MUST / MUST NOT invalidate", and the prototypes are single RFC-2119 phrases. Dense sentence encoders are known to be weak at separating "MUST" from "MUST NOT".
- **Fix.**
  1. Define R₀'s predictor as the nearest modality prototype of the modality clause in the top fused S_late unit, which is the same readout without R.
  2. State the B-blind bound (10/12), and score R's primary only on the 2022 column against 3/6, with 2014 reported.
  3. Before building R, run a **CPU property test (minutes)**: 4-prototype modality accuracy on the three witness clauses plus ≥40 RFC-2119 sentences from other RFCs. If MUST vs MUST NOT is at or below 60%, replace m_j with a 2-token contrastive code (state(clause) − state(clause with the modal swapped)) before 1b spends teacher tokens.

**M6 · No outcome can show "cheap", which is half the owner's bar.**
- **Problem.** Budgets are equal and server-enforced, and the build's loop always runs 5 searches. L and A therefore spend nearly equal H tokens, and CHEAPER AT PARITY (L ≤ 0.75 × A tokens) is unreachable by construction.
- **Fix** (free from existing logs, so no new episodes):
  1. Report **E@call-k and G-relevant evidence@token-t curves** per arm from the per-call traces: the first call or token count at which a sufficient set is complete.
  2. Add one 1,024-token row for A and L in Stage 2 (+144 episodes), *or* let the harness end the loop early and score total tokens.
  3. Redefine CHEAPER AT PARITY on tokens-to-sufficiency or on the lower cap.

**M7 · Directions: the stated mission gap and GOAL.md's strong text-agent control are both missing.**
- **(a) Joint context.** Add **D-8: query-blind cross-source joint encoding.**
  - **Mechanism.** At ingestion, group each source with its top-k S_late or O-identity neighbours (query-blind, recorded in custody) into shared 8k-position windows, and late-chunk across the group. That is one contextual computation spanning sources: the cheapest real step toward "the whole corpus in one computation".
  - **Prior evidence.** Source-local late moved zero-overlap 6→18/24. The prefix failure (P10) is the known risk: dilution.
  - **Property test** (inference-only re-encode of SMOKE, about one P10-sized queue job): zero-overlap and bridge-hop reach on MuSiQue second hops and ICICI cross-circular needs, against source-local late at matched pooling.
  - **Kill.** No gain over source-local late at U=100 *and* 2,048 tokens, or a complete-set loss of ≥3.
- **(b) Strong text agent.** Add an **A-agent** arm to Stage 2: the same writer with grep and read over raw bytes, at equal call, token and opened-byte budgets. Without it, a Stage 2 WIN only beats flat RRF retrieval, not "a strong text agent given equivalent evidence" (GOAL.md).

### MINOR
- **m1.** The Stage 2 precheck has already fired. On Dolphin at 2,048 tokens, RRF(iso, BM25) completes 14/24 against 9/24 for every Nomic arm (agy 1311Z §3.2), so L trails A by 5 ≥ 4. Put S_tok on the Stage 2 critical path now. Per the owner's principle, treat the one-shot precheck as a build trigger, not a gate: Stage 0's two Dolphin episodes show whether re-querying closes the gap.
- **m2.** The G7 note ("MUST invalidate a Location URI whenever it shares the request host") restates the 2014 rule. On the same-origin and different-host cells, "applied the note" and "reverted to 7234" give identical answers; only one of three cells discriminates. Give the note a condition 7234 lacks (for example, "shares the request host **and** uses https").
- **m3.** The `opencode` binary is installed (`/c/Users/devan/AppData/Roaming/npm/opencode`), and board e278 concerns the free tier only. Make one smoke call. If it answers, J2 = OpenCode (owner rule); otherwise J2 = Codex CLI. Record which one ran in FREEZE.
- **m4.** Result 1: region skipping failed on compute, not reach. Say "three on reach, one on compute".
- **m5.** Record the Stage 1a fixture receipt (17/17 checks, 547 reopened paragraphs, 1.78 s wall) in DESIGN as measured, and keep "0 harness episodes" until Stage 1a questions run.
- **m6.** At G4, abstention is reachable from the 9111 header witness alone, without the ledger. State that **A (no ledger) vs A-hist** is the ledger's only value test, and that a tie means the ledger adds naming, not answers.

## 8. What would make this CLEAN (diff-checkable)

1. DESIGN §3 cites `e2e0/FREEZE.json`. It adopts the host-orchestrated Stage 0 loop. The build's event contract gains G3b and the G7 note (M1).
2. Grader: isolated contexts; pinned-world rule; non-author labels as the reference; a 4-panel, 24-item set with hard plants; qualification passes (M2).
3. Normalized G penalty and an avoidable-abstention status, frozen before qualification (M3).
4. Absolute P instrument stop (M4).

Items 1–4 unblock Stage 0. Items 5–7 are needed before Stage 1b or Stage 2, and do not block Stage 0 or 1a:

5. R₀ predictor, B-blind bound, modality property test (M5) — before 1b.
6. Tokens-to-sufficiency, plus a low-cap row or early stop (M6) — before Stage 2.
7. D-8 and A-agent added (M7) — before Stage 2.

## Blackboard
- `bb_list`: curated board `42f4aec6` (1,237 entries, 62 open signals).
- `bb_search` "negation" returned no atlas-relevant entry, so the M5 negation concern has no prior board evidence either way.
- From earlier rounds: e698 (Haiku misreports length) and e278 (OpenCode free tier) still apply, and are used in m3.
- `bb_synthesis` was not called: it is 94.5k characters and failed to return in round 2. Nothing was written to the board, because only this file may be edited.
- **Candidates for the scout:**
  - the first E2E calibration failure (Haiku 24/24 vs labels; Opus 18/24, MAE 2.29, from batch leakage and parametric override);
  - the Stage 1a fixture passing 17/17;
  - the B-blind 10/12 bound.

## Plain-words summary
- **Verdict: REVISE**, with 0 FATAL, 7 MAJOR and 6 MINOR issues. **Stage 0 and Stage 1a are not blocked.** All of my round-2 MAJORs, agy's five structural bugs and the sentinel 1245Z lines are resolved in Revision 2.
- **Key numbers:**
  - every cited figure I spot-checked is correct (P10, PCA, ops, RFC floors, episode counts 40 / 176 / 108 / 744);
  - the Stage 1a fixture already passes 17/17 lifecycle checks;
  - the first grader qualification **failed** (18/24, MAE 2.29), because the audit judge saw other batch items and used outside knowledge. Haiku itself agreed with the labels 24/24.
- **Main open problems:**
  - design and build are drifting into two specs;
  - the grader is qualified against the wrong reference, with an easy, RFC-only calibration set;
  - the score penalty favours terse answers and abstention;
  - the packet-vs-no-tools stop is near-automatic;
  - R's pre-open test has no baseline and cannot see the URL-origin dimension, so only the 2022 column can show anything;
  - no outcome can show "cheap";
  - no direction attacks whole-corpus joint context, and there is no strong text-agent control.
- **File written:** `experiments/atlas_lane/design/reviews/ROUND3_opus.md` only.
- **Next step:** apply items 1–4 of §8 (hours), re-run grader qualification, then run Stage 0's 40 episodes and the Stage 1a questions. Give items 5–7 to the owner if they are not fixed before Stage 1b and Stage 2.
