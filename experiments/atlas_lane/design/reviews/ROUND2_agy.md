# D4 Design Review — Round 2 (`agy`) of `design/DESIGN.md` (Revision 1)

**Reviewer:** Antigravity (`agy`, goal-aligned adversarial review + independent CPU recomputation + read-only Codex CLI blind-spot verification)  
**Target:** `experiments/atlas_lane/design/DESIGN.md` Revision 1 (committed at `470f11471088a3c29088dcc05a32c6f93bfc1e45`, SHA-256 `0f663c06a3a2d6a24061e309c65ca8bd2e6c941fe8f1af2470673737bbec86e3`)  
**Evidence & peers consumed:** `origin/research-review` through `470f1147` (including peer commits `09374bf6` PCA centering audit, `3b752bd4`, `cc31c77c`, `7369bb89`, `d6fe44df`, `9d42a99c`, `9addd02a`); GitHub issue #6 latest 15 comments through the Round 3 Reader escalation and D-2 execution-availability handoff; `DESIGN_PROGRAM.md`, `PLAN.md`, `OWNER_IDEAS.md`, `PEERS.md`, `GOAL.md`, `docs/{LATENT_WORLD_SYSTEM_DESIGN,LATENT_COVERAGE_CERTIFICATES,RESULTS,FAILURES}.md`; all derivations in `derivations/`; all probe reports and key code/receipts (`probes/space`, `probes/ops`, `probes/low_rank_operator_and_stopping`, `probes/extract_decide`, `probes/gliner_native_cache`, `probes/packed_native_span_bank`, `probes/envelope` P10, `probes/pca_readout_audit`); `sentinel/SENTINEL_20261201T{1045Z,1146Z,1245Z}.md`; 13:11Z adversarial reviews (`reviews/{agy,codex}_review_20261201T1311Z.md`); Round 1 design reviews (`design/reviews/ROUND1_{agy,codex,opus}.md`); Round 2 & Round 3 Reader reviews (`reader/FIX_ROUND2.md`, `reader/PROGRESS.md`, `reader/reviews/ROUND2_agy.md`, `ROUND3_{agy,codex,opus}.md`); `training/LEDGER.md`; peer slices (`joint_corpus_v0`, `joint_prose_v1`, `joint_corpus_v1`, `memory/native_workspace.py`, `latent_mcp.py`); Sutra `f2_hybrid_memory/REPORT.md`, `f3_pretrained_codec/REPORT.md`, and `astra/tools/grade.sh`; curated Sutra blackboard `42f4aec6` (`bb_list`, `bb_search`, `bb_synthesis`, strictly read-only, zero writes).  
**Scope & custody:** Strictly read-only audit + CPU-only verification over cached frozen Nomic banks (`24.97 / 68.10 GB` RAM). Only this file (`experiments/atlas_lane/design/reviews/ROUND2_agy.md`) was written. Zero other files edited, zero commits, zero GPU jobs, zero `confirm`/`holdout`/`sealed` paths opened.

---

## 0. Executive Verdict & Key Question (Result First)

**`VERDICT: REVISE` — 4 FATAL, 7 MAJOR, and 8 MINOR issues block D5 approval.**

**Answer to Key Question (*Is E2E-0 Stage 0 [8 tasks, 32 episodes] and Stage 1 [RFC 7234→9111] specified well enough to BUILD now?*):**
- **NO — neither Stage 0 nor Stage 1 can be built cleanly from Revision 1 as written.**
- **The program is NOT dead, and Revision 1 made huge real progress:** it cleanly retired the symbolic tables (`X`, typed authority register, `dominant document types`) into `[C]` comparators, adopted the peer single-history `NativeWorkspace` CAS backbone, withdrew the `alex/057` label corruption, fixed all Round 1 `agy` post-mortem/sentinel staleness items (including Sentinel 1245Z's WSP hypothesis line), removed the D5-bypassing parallel build instruction, and added the missing Failure Modes (§2.10) and Scaling (§2.11) sections.
- **Why Revision 1 still blocks build:** Four concrete, directly verified defects break execution or invalidate results before Episode 1:
  1. **`O` on Nomic & symmetric `R` maintenance are unbuildable (`F1`):** Revision 1 switched the serving encoder to Nomic, yet layer-3 `O` and `θ=0.7` have **never been built or measured on Nomic** (`probes/ops/REPORT.md:161`), with `m/β/decay`/combination unspecified and `seed_score × compatibility` sign-inverting on negative scores. Meanwhile `R` proposes directional `(a → b)` edges via **symmetric** cosines (`:397`), contradicts `:276` (*"same teacher observations as R"*), leaves role extraction and query readout completely undefined, and relies on `KEY_RE` (`ops_probe.py:67`), which **drops lowercase `"origin"`** required for Stage 1's flagship RFC 9111 §4.4 → RFC 9110 §4.3.1 link!
  2. **Withdrawal shadow is broken in five ways (`F2`):** Immediate-parent diff suffers **multi-generation amnesia** after any post-withdrawal edit (`G4a`), poisons current-rule queries with permanent false abstention when an *obsolete* doc is withdrawn, leaves the ranking population and frontier cutoff undefined (risking 100% collateral false abstention), ignores ICICI in-text withdrawal notices, violates `:218` (`[S]` custody in authority), and requires beating `A-hist` even on a clean 100% tie (`:590`).
  3. **`§2.3.2` `cap3/blk20` fusion is ALREADY empirically falsified on SMOKE and strands on Stage 1's 3-RFC fixture (`F3`):** Independent CPU recomputation on the exact frozen P10 Nomic banks (`8675c302…`) confirms `agy_review_20261201T1311Z.md` to the exact integer: `rr_cap3_blk20` drops uncapped `RR(iso, late)` from **`42 → 39/72`** (`U=100`, ICICI **`12 → 9/24`**) and scores **`22/72`** at `2,048` tokens — **already failing D-2's own kill clause (`:650`, `< RRF 24/72`, `< union 23/72`)**! On 3 RFCs (`G0 = 1`, `G1 = 3`), `cap3/blk20` caps a 20-handle block at `3` or `9` handles with no refill rule, and leaks `[S]` `document_id` into `[L]` scoring (`:218`). Simultaneously, our CPU audit proves V1 rank-128 PCA destroys `late` (`37/72` centered, `36/72` projected-native) and 0-GPU `bm25_envelope` beats `nomic_late` on ICICI authority (`12/16` vs `11/16`, pooled `27/31` vs `24/31`).
  4. **E2E-0's grader, `claude -p` harness flags, and Stage 2 WIN/parity gates are broken (`F4`):** Wrapping unchanged `astra/tools/grade.sh` (`:508`) **cannot** extract uncapped raw JSON because `grade.sh:349-357` overwrites `correctness/usefulness = 4` in-place before stdout (and evidence in `<rubric_file>` triggers `CODE_ASK`/`length_rule` regexes); `claude -p` (`:500`) has **no `--temperature` or `--max-turns` CLI flag** (directly verified via `claude --help`) and lacks mandatory isolation flags (`--tools "" --strict-mcp-config --safe-mode --no-session-persistence`); and Stage 2's `WIN` gate (`:613, :627`) passes even if **every single one of 72 answers drops `−0.9/10`** (`net G == 0`), while `CHEAPER AT PARITY` (`:628`) unlocks wider development spending at `net E = −3, net G = −3`!
- **Fast path to `CLEAN` in Revision 2:** None of these requires a new GPU probe or architecture restart. One focused, surgical Revision 2 repairing `F1–F4` and `M1–M7` will clear D4 cleanly and unlock **Stage 0 + Stage 1 immediately** (note: under `DESIGN_PROGRAM.md:31`, clearing every remaining issue cleanly in Revision 2 avoids a 3-round stop!).

---

## 1. Disposition of Round 1 `agy` Issues & Sentinel 1245Z Item 6

| Source ID | Round 1 / Sentinel Issue | Revision 1 Status | Direct Verification Notes |
|---|---|---|---|
| **Sentinel 1245Z #6a** | Stale `:89` states WSP background collapse as fact | **RESOLVED** | `:93` now explicitly labels background collapse a *hypothesis, not measured*. |
| **Sentinel 1245Z #6b** | Contradictory E2E pass/kill rows & inverted cost sign | **PARTIAL → NEW BUG (`F4`)** | Mutually exclusive ordered table (`:621-630`) fixes tie overlap and cost sign (`<= 0.75 * A`), **but** `:613`+`:627` lets `−0.9/10` on all 72 tasks pass `WIN`, `:628` lets `net E = −3, net G = −3` pass `CHEAPER AT PARITY`, and `:626` cites undefined Stage 2 `"critical-canary false closure"`. |
| **agy F1** | Symbolic query path, latent-washed register, P10 omission | **MOSTLY RESOLVED → RESIDUAL LEAKS (`F2`, `F3`, `M7`)** | `[C]` tables quarantined cleanly; unused register vectors and `dominant document types` removed; exact sentinel P10 wording adopted (`:20`). **Remaining `[S]` leaks in `[L]` scoring:** `doc_id` in `cap3/blk20` (`:300`), cross-doc `doc_id` filter in `O` (`:305`), availability bit in withdrawal shadow (`:315`). |
| **agy F2** | E2E-0 self-contradictory revision & no writable `R` | **PARTIAL → REOPENED (`F1`, `M1`, `M2`)** | Added writable `R` (`:262-268`) and separate source-revision vs fixed-source maintenance (`:379-389`). **Still broken:** `R` maintenance uses symmetric cosines (`:397`), contradicts `:276` (`A2`), has no algebraic readout (`F1`), Stage 1 lacks an `R` remove→restore cycle (`M1`), and Stage 2 ablates an empty `R` (`M2`). |
| **agy F3** | Broken E2E-0 gates, grader, controls, harness, `alex/057` | **PARTIAL → REOPENED (`F4`, `M1`, `M2`)** | `alex/057` restoration withdrawn (`:204, :599`) ✔; pinned evidence packet added (`:506`) ✔; explicit Haiku & 24-item calibration floor added (`:503, :509`) ✔; `A2` comparator added (`:521`) ✔. **Still broken:** impossible `grade.sh` wrapper (`:508`), missing `claude -p` isolation / non-existent `--temperature 0` (`:500`), broken `WIN`/`PARITY` gates (`:613, :627-628`), `J2`/repeat/rubric ambiguity, `L−c` episode undercount (`816` vs `672`), Arm `A` missing `bm25_envelope` and referencing nonexistent SMOKE fit data. |
| **agy F4** | Availability ≠ authority, no CAS, no role/modality | **PARTIAL → REOPENED (`F1`, `F2`, `M1`)** | Adopted `NativeWorkspace` CAS (`:376`), immutable per-pin snapshots, full rebuild on source revision (`:379`), restoration as new pin (`:387`), RFC canary (`:552`). **Still broken:** withdrawal shadow fails on multi-gen/obsolete-doc/rank-population (`F2`), `R` has no working role/modality encoding or readout (`F1`), and Stage 1's sibling G2s violate CAS on a single history (`M1`). |
| **agy F5** | Parallel build instruction bypassing D5 (`:426`) | **RESOLVED** | Removed; `:7, :493, :765, :774` explicitly gate all builds on D5. |
| **agy M1** | P10 omitted; prefix failed; late reversed at 2,048 tok | **PARTIAL → NEW FALSIFICATION (`F3`, `M6`)** | Prefix retired (`:185-193`); dual-view moved to 2,048 tokens (`:299-303`). **New failure:** chosen `cap3/blk20` rule is already empirically falsified (`39/72` U100, `22/72` eq2k < RRF `24/72`), and V1 rank-128 PCA destroys `late` (`36–37/72`). |
| **agy M2** | Stale `ctx3` status, missing `54/80` rebuilt, `decay=0` scope | **RESOLVED** | `:24-28, :161-181` mark `Hs/Hd` sentinel-confirmed, include `54/80` rebuilt with eligibility mechanism, scope `decay=0` to BGE, disclose `KEY_RE`. *(Note: `design/BOARD_CANDIDATES.json` still stale -> `m7`.)* |
| **agy M3** | WSP post-mortem root causes, `33/72` native, R3 bars | **RESOLVED (needs R3 escalation update → `M6`)** | `:80-114` reports `33/72`, labels background collapse hypothesis, lists all 6 R2 root causes (verified below), adopts `77/96` & `45/72`. Needs update for unanimous R3 Reader BLOCK / 3-round escalation and explicit `28/72` (`2,048`-tok) bar. |
| **agy M4** | `spans.npz` FP32 error & missing ICICI `3.4–6.6 GB` O scale | **RESOLVED** | `:287, :293, :472` correctly report 4-layer fp16 pooled rows (`99.2 MB`), `~9.2 MB + 0.8 MB` single-layer int8, and full ICICI `>= 8.37M` rows (`>= 3.43 GB` BGE / `>= 6.6 GB` Nomic), gating full-scale persistence on D-5. |
| **agy M5** | Coverage false closure & residual ordering contradiction | **PARTIAL → NEW BUG (`M5`)** | Separated `byte_verified`, `need_supported`, `DECLARED_FRONTIER_EXHAUSTED` (`:354-358`), and dropped residual ordering (`:131`). **Remaining bugs:** false-exhaustion counts unread alternative gold spans under OR-of-sets (`:362`), misses ingestion-omitted rows, and leaves `UNCALIBRATED` thresholds undefined (`M5`). |
| **agy M6** | `latent_mcp.py` incompatible; undefined overview types | **PARTIAL → INTERFACE GAPS (`M4`)** | Switched to new `atlas_mcp.py` (`:407`) and removed `dominant document types` (`:270`). **Remaining gaps:** `advance` lacks `bridge?`, `read_exact` takes `byte_budget` vs `2,048`-token cap with no tokenizer/repeat rule, server-side `<=12` call cap omitted, tool names inconsistent (`m6`). |
| **agy M7** | Bound-join contradiction; missing Failure Modes & Scaling | **RESOLVED** | `:309` cleanly marks bound `O` unmeasured; §2.10 (`:451-466`) and §2.11 (`:468-482`) added. *(Still ships unmeasured Nomic `O` into E2E-0 -> `F1`.)* |
| **agy M8** | Ranked directions mis-prioritized / missing controls | **PARTIAL (`M6`)** | Valid rebuttal folding backbone into §2.6/E2E-0 (`:732`); upgraded D-1 (role/edition `R`), D-2 (dual view), D-3 (calibrated coverage), D-4 (attributed against iterative A + Laya on text), D-6 (scope separation). **Still needs update** for CPU-falsified D-2 PCA/`cap3` + `bm25_envelope` dominance, Round 3 Reader escalation, and equal-evidence packet-replay diagnostic (`M6`). |
| **agy m1–m7** | 7 minor factual/citation items | **RESOLVED** | All 7 fixed (`105–106/160`, design-limit `pairs_exact` + checkpoints, matched encoder triples, `770 B/unit`, re-anchored ops refs [3 off-by-1 remain -> `m4`], PCA clarification, `alex/057` withdrawn). |

---

## 2. Six-Point Review Checklist Summary

| Required Check | Verdict | Summary |
|---|---|---|
| **1. Are all numbers & citations correct?** | **MOSTLY YES (`M2`, `m1–m5`)** | Nearly all probe/receipt counts match primary files (including §1.1's R2 WSP root-cause numbers, directly verified against `ROUND2_agy.md`). **Errors caught:** Stage 2 `L−c` episode math (`816` actual vs `672` stated, `M2`); RFC current-edition denominator (`6` cases/edition, not `12`, `M1`); PCA bias sign flipped at `:62` (`m1`); `p=.17` missing *one-sided* label (`m2`); 19 `reviews/ROUND1_*.md` paths missing `design/` + `:179` & `:407` path errors (`m3`); 3 off-by-1 `ops/REPORT.md` line anchors (`m4`); crowding claim at `:302, :455` not in cited P10 lines (`m5`). |
| **2. Is every persistent structure genuinely LATENT?** | **PARTIAL FAIL (`F2`, `F3`, `M7`)** | Major step forward: `[C]` exact keys, authority register, and teacher joins are cleanly quarantined into comparator `A2`. **However**, three `[S]` custody fields still leak into `[L]` scoring/authority in violation of `:218`: `document_id` in `cap3/blk20` (`:300`), cross-doc `document_id` exclusion in `O` (`:305`), and availability bits + parent history in `withdrawal shadow` (`:315`). |
| **3. Are the post-mortems right about which assumptions broke?** | **PASS (minor updates in `M6`, `m5`)** | §1.1–§1.7 are now disciplined, properly scoped, and sentinel-aligned (`33/72` native head, hypothesis qualification, `54/80` rebuilt same-key, `KEY_RE` disclosed, P10 prefix post-mortem added, `alex/057` withdrawn). Only updates needed: §1.6 should record our `bm25_envelope` finding (`14/14` ICICI zero-overlap share words with parent doc; `bm25_envelope` beats `nomic_late` `12/16` vs `11/16` on ICICI authority), and §1.1 should note Round 3 Reader hit its 3-round stop. |
| **4. Is E2E-0 concrete, cheap, and decisive (ready to build now)?** | **FAIL (`F1–F4`, `M1–M5`)** | **Not yet buildable.** Concrete blockers in both Stage 0 (`O` unmeasured on Nomic, `cap3/blk20` falsified, cached SMOKE truncation contradicts `:247`, `grade.sh` wrapper impossible, `claude -p` lacks `--temperature`/`--max-turns`/isolation flags, `advance` lacks `bridge?`, byte vs token cap mismatch, Arm `A` missing `bm25_envelope` & fit data) and Stage 1 (symmetric `R`, missing `KEY_RE` `"origin"`, broken withdrawal shadow, missing `A2` & `C` parametric control, CAS-impossible sibling G2s, 6-vs-12 grid & edition-retrieval category error, G3 collateral/current-rule gaps). |
| **5. Are ranked directions right? What is missing?** | **PARTIAL (`M6`)** | Ranking order (`D-1` role/edition `R` → `D-2` dual view → `D-3` coverage → `D-4` iterative needs + Laya on text → `D-5` bound `O` + latent proposer → `D-6` scope/conflict → `D-7` Reader) is sound in spirit, **but** D-2 must drop already-falsified V1 rank-128 PCA & `cap3/blk20` and reflect `bm25_envelope`; D-7 must reflect the unanimous Round 3 block & `28/72` eq2k bar; and an **equal-evidence packet-replay control** (`codex_review_1311Z`, board `e619`) is missing from E2E-0 attribution. |
| **6. Is newest evidence integrated?** | **PARTIAL (`F3`, `M6`, `M7`)** | Revision 1 integrated P10, `FIRST_END_TO_END_REVISION_BACKBONE.md`, `RFC_AUTHORITY_ROLE_REVISION_DIAGNOSTIC.md`, `pca_readout_audit`, and Sentinel 1045Z/1146Z. It predates and must now absorb: **13:11Z reviews** (all 5 `agy` structural bugs, `codex` G4→G4a amnesia / `A2` / `V1` cache & chunk-ID bugs, and the direct CPU falsification of `cap3/blk20`, V1 PCA on late Nomic, and `bm25_envelope`), **Sentinel 1245Z**, and **Round 3 Reader's unanimous block** (`470f1147`, issue #6). |

---

## 3. Detailed Issue Inventory (FATAL · MAJOR · MINOR)

### FATAL Issues (Block D5 Approval & E2E-0 Build)

#### F1 · FATAL · `O` has no reproducible Nomic specification, and `R` has neither a working directional write rule nor an algebraic readout
- **Where:** `DESIGN.md:248-268, 276, 304-314, 396-403, 522, 584-585` vs `probes/ops/REPORT.md:43-57, 156-162`, `probes/ops/ops_probe.py:67, 825-860`.
- **Evidence:**
  1. **Unmeasured & underspecified `O` on Nomic (`:248-260, :304-309`):** Revision 1 switched the serving encoder from BGE-small (`384-d` BERT, absolute pos, GELU) to **Nomic Embed Text v1.5** (`768-d` NomicBERT, RoPE, SwiGLU, `search_document:` prefix). Directly verified in `probes/ops/REPORT.md:161`: ***"One encoder for the latent arm. Spans were built for bge-small only. The nomic latent arm is not run."*** Neither layer-3 identity separation nor `θ=0.7` has ever been measured on Nomic (nor in `int8`, nor on unpooled occurrences, where `:309` already admits performance is unmeasured). Worse, §2.3.3 omits `top-m`, `β`, `decay`, saturation cap (`64`), and how `O` merges with `S_iso ⊕ S_late`; restricts the scan to *other* documents (silently changing the saturation/DF eligibility that `ops_probe.py:825-860` computed *including* same-document matches); and scores targets by `seed_score × compatibility` (`:306`), which **reverses preference when `seed_score < 0`** (e.g., under centered dot products)!
  2. **Symmetric, non-functional `R` maintenance contradicting `A2` (`:262-268, :276, :310-314, :396-403`):**
     - `:397` ranks candidate directional pairs `(a → b)` by **`O` compatibility and `S_late` compatibility** — both are **100% symmetric** (`f(a,b) = f(b,a)`). They cannot determine direction (`a → b` vs `b → a`), role (`target` vs `Location`), edition precedence (`9111` obsoletes `7234`), or normative modality (`required` / `optional` / `prohibited` / `unresolved`).
     - `:276` declares comparator `A2` is built *"from the same teacher observations and validation reads as R"*, directly contradicting `:397` (which has zero teacher observations and custody-only byte validation!).
     - `:263-264` stores *"the pair of role-position contextual states"* and *"the two documents' late-bank context vectors"*, yet §2.1 has **no role-position extractor** (`KEY_RE` extracts only mention spans) and **no unit-to-document pooling rule** for `S_late`; `:310-314` gives **zero algebraic formula** combining query `q`, `O`, role codes, edition codes, and confidence into ranked handles or a pre-open prediction (`:313, :585`); and custody-only validation (`:398-401`) admits wrong predicates whenever witnesses reopen!
     - **`KEY_RE` breaks Stage 1's flagship `"origin"` link (`:584`):** Direct inspection of `probes/ops/ops_probe.py:67` confirms `KEY_RE = r"\b(?:[A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)?|[A-Za-z]*\d[\w./-]*\d\w*|\d{2,})\b"` — it matches **only capitalized words or alphanumeric/multi-digit codes**, completely dropping lowercase `"origin"` in RFC 9111 §4.4 (`"same origin"`) so no `O` occurrence exists to link to RFC 9110 §4.3.1!
- **Fix:**
  1. **For Stage 0 (`O`):** Either (a) keep `O` off in Stage 0 (testing `S_iso ⊕ S_late` plumbing first while D-5 qualifies Nomic layer-k separation and occurrence-bound `O`), OR (b) run a 5-minute zero-SGD Nomic layer-identity + `θ/m/β` check on dev MuSiQue before freezing Stage 0, pinning exact `m`, `β`, eligibility (explicitly handling same-doc DF/saturation), combination with `S_iso ⊕ S_late`, and non-negative `max(seed_score, 0) × compatibility`.
  2. **For Stage 1 (`R`):** Reconcile `:276` and `:397`. Define a concrete, query-blind, asymmetric maintenance writer over pinned source bytes (e.g., frozen teacher/extractor reading new/changed source spans at ingest/maintenance time — disclosed identically for both `R` and `A2` — proposing directional `(head_occ, role_h, tail_occ, role_t, edition_vec, modality_class, witness)` assertions, without relying on capitalized-only `KEY_RE` so `"origin"` is addressable). Specify the exact algebraic query-to-`R` scoring formula, competitor cap, and pre-open prediction readout, and require source-grounded directional verification (not byte reopening alone).

---

#### F2 · FATAL · `§2.3.5` "Withdrawal shadow" breaks across five failure cases and contradicts `§2.0` and Stage 1's own pass rule
- **Where:** `DESIGN.md:218, 315-322, 383-385, 520, 569-578, 590` vs `derivations/RFC_AUTHORITY_ROLE_REVISION_DIAGNOSTIC.md:72`, `reviews/agy_review_20261201T1311Z.md` §4A, `reviews/codex_review_20261201T1311Z.md` #3.
- **Evidence:**
  1. **Multi-generation amnesia:** `:315` scores each need against *"the parent publication's rows for the now-unavailable sources."* After `G4` withdraws RFC 9111, any subsequent publication `G4a` (e.g., an unrelated distractor edit or `R` update) has parent `G4` with **zero newly-unavailable 9111 rows** — silently erasing the shadow and **reinstating RFC 7234**! Stage 1 (`G3 → G4 → G5`) never puts an event after `G4`, hiding the bug.
  2. **Permanent false-abstention poisoning on obsolete-doc withdrawal:** If an obsolete standard (RFC 7234) is withdrawn while current RFC 9111 stays live, RFC 7234's rows closely match every HTTP cache query and fire `WITHDRAWN_EVIDENCE_SHADOW` forever, forcing abstention even when current authority is fully available.
  3. **Undefined ranking population & frontier cutoff:** `:316` (*"ranks within the need's declared frontier"*) never specifies whether withdrawn rows are ranked in the joint pool `S_active ∪ S_withdrawn` (and against `S_iso`, `S_late`, or fused scores, at what cutoff). Ranking withdrawn rows among themselves makes every withdrawn row rank 1, triggering false abstention on unrelated collateral queries.
  4. **Blind to in-text withdrawal notices (ICICI Q23/Q24):** On ICICI (`:594`'s second family), withdrawn circulars keep `availability=1` while carrying a text withdrawal line; the shadow never fires.
  5. **Custody contradiction & Stage 1 tie rejection:** Using `[S]` custody availability bits + parent-generation lookups to decide authority abstention violates `:218` (*"May it score relevance or decide authority? No."*). Simultaneously, `:590` requires *"the shadow beats A-hist on G4 abstention"* for feasibility — even though `A-hist` (`:520`) also scores parent withdrawn rows and should likewise abstain 100% on G4!
- **Fix:**
  1. Replace immediate-parent diff with a **generation-persistent withdrawn-source tombstone bank `S_withdrawn`** (retaining immutable vectors + withdrawal generation for every withdrawn source until explicit restoration), scored jointly inside `S_active ∪ S_withdrawn` with a frozen score/rank threshold.
  2. Suppress abstention when an active newer edition explicitly supersedes the withdrawn source (recording authority/supersession state explicitly in `R` — or as declared policy custody, honestly amending `:218`).
  3. Add two mandatory Stage 1 cases: **`G4a`** (unrelated distractor edit *after* G4 withdrawal — must still abstain on current rule) and **obsolete-doc withdrawal** (withdrawing 7234 while 9111 is live — must NOT abstain).
  4. Change `:590` from *"beats A-hist"* to *"achieves 0 false closures on G4/G4a and no extra collateral abstentions (≥ A-hist)"*, and explicitly separate physical byte withdrawal (RFC G4) from in-text withdrawal notices (ICICI Q23/Q24).

---

#### F3 · FATAL · `§2.3.2` dual-view fusion (`cap3/blk20`) is ALREADY empirically falsified on SMOKE, strands on 3 RFCs, and violates `[S]` custody
- **Where:** `DESIGN.md:218, 299-303, 528-532, 556-567, 650` vs direct CPU recomputation over frozen P10 Nomic banks (`8675c302…`) & `score_round2.py`.
- **Evidence (independently verified on CPU, reproducing `agy_review_20261201T1311Z.md` to the exact integer):**

  | Nomic Arm on 72 Adjudicated SMOKE Tasks (`score_round2.py`) | `U=20` comp | `U=100` comp (`h / z / a`) | `2,048` tok comp (`h / z / a`) | ICICI `U=100` (`h / z / a`) | ICICI `2,048` tok (`h / z / a`) |
  |---|---:|---:|---:|---:|---:|
  | `iso_raw` (S1 `flat_dense`) | **28** | 38 (115 / 6 / 18) | 21 (75 / 4 / 9) | 6 (32 / 0 / 4) | 6 (17 / 0 / 1) |
  | `late_raw` (P10 headline) | 23 | 42 (137 / **18** / 24) | 20 (95 / **7** / **17**) | 10 (54 / **11** / 11) | 4 (**35** / **3** / **9**) |
  | `bm25_envelope` (0-GPU lexical expansion!) | 23 | 36 (127 / 5 / **27**) | 21 (79 / 0 / 12) | 9 (48 / 5 / **12**) | 4 (17 / 0 / 1) |
  | `iso_full_cent` (subtract `μ_iso`) | 27 | 38 (111 / 6 / 16) | **25** (83 / 3 / 12) | 6 (29 / 0 / 3) | 6 (18 / 0 / 1) |
  | `late_full_cent` (V1 full-rank centered) | 25 | 38 (123 / 7 / 24) | 22 (69 / 4 / 13) | 7 (41 / 2 / 11) | 5 (9 / 2 / 4) |
  | `late_r128_cent` (V1 rank-128 centered) | 23 | **37** (114 / 8 / 21) | 20 (65 / 4 / 12) | 7 (34 / 2 / 9) | 4 (7 / 2 / 4) |
  | `late_r128_proj` (V1 rank-128 projected-native) | 20 | **36** (129 / 16 / 24) | **18** (91 / 6 / 17) | 8 (51 / 10 / 11) | 5 (37 / 3 / 10) |
  | `RR(iso_raw, late_raw)` (uncapped) | **28** | 42 (**139** / 13 / 26) | 22 (94 / **7** / 15) | **12** (**57** / 7 / **12**) | 6 (**35** / **3** / 7) |
  | **`DESIGN.md §2.3.2` `RR + cap3/blk20`** | **28** | **39** (134 / 9 / 24) | **22** (82 / 4 / 11) | **9** (52 / 3 / 10) | 6 (**23** / **0** / **3**) |
  | *Exploratory:* `RRF(iso_full_cent, late_raw)` *(pure latent)* | 26 | **43** (138 / 12 / 24) | **25** (92 / 4 / 15) | 11 (55 / 5 / 12) | 6 (26 / 1 / 4) |

  1. **`cap3/blk20` already fails D-2's own kill clause (`:650`):** At `2,048` tokens it scores **`22/72`**, losing to BOTH `RRF 24/72` and `union 23/72`. On multi-clause ICICI circulars needing `4–11` clauses from one document (`Q1: 7`, `Q6: 8`, `Q7: 6`, `Q27: 5`, `Q28: 11`, `Q30: 4`), `cap3/blk20` evicts clauses 4–11 into deep blocks, slashing uncapped `RR` on ICICI from **`12/24 → 9/24`** (`U=100`) and `2,048`-token hits from **`35 → 23` (`3 → 0z, 7 → 3a`)**!
  2. **Strands on Stage 1's 3-RFC fixture & leaks `[S]` custody:** Filling a 20-handle block at `<= 3/doc` requires `>= 7` documents. On Stage 1 (`G0 = 1` RFC, `G1 = 3` RFCs), a block caps at `3` or `9` handles with no overflow/refill rule, no reset policy across needs/`advance`, and no statement of whether `L−c (late off)` keeps the cap. Using `document_id` inside `[L]` fusion directly violates `:218`.
  3. **Direct CPU answer to D-2 PCA & `bm25_envelope` (0 GPU!):** Mean subtraction (`late_full_cent`) wipes out `11` zero-overlap hits (`18→7`) and `4` complete tasks (`42→38`); V1 rank-128 PCA falls to **`37/72` centered** and **`36/72` (`18/72` eq2k) projected-native**. Meanwhile, **`14/14` (100%)** of ICICI's zero-overlap needs share exact query words with their parent document (`13/14` with their P10 envelope), and 0-GPU **`bm25_envelope`** achieves **`12/16` ICICI authority (`27/31` pooled — beating `nomic_late`'s `11/16` and `24/31`!)** and `9/24` ICICI complete.
- **Fix:**
  1. **Remove `cap3/blk20` from §2.3.2.** Replace with custody-free, parameter-free pure-latent **`RRF(S_iso_centered, S_late_raw)`** (or uncapped `RR(S_iso, S_late)`), clearly marked as exploratory on inspected SMOKE and requiring validation on a source-disjoint fresh authority/exception panel before promotion.
  2. **Upgrade Arm `A`** (`:519`) to include lexical document expansion (`bm25_envelope` or `BM25F` fused with `S_iso`) so E2E-0 compares document-contextual `L` against document-contextual ordinary search rather than a document-blind strawman.
  3. **Record the CPU D-2 PCA falsification in §2.3/§4 (D-2)** so no wasted standalone V1 PCA rescue run is launched.

---

#### F4 · FATAL · E2E-0's `grade.sh` wrapper is impossible, `claude -p` flags do not exist / omit isolation, and Stage 2 WIN/parity gates allow universal degradation
- **Where:** `DESIGN.md:500-510, 610-637` vs `astra/tools/grade.sh:220-249, 349-360` and live `claude --help`.
- **Evidence:**
  1. **Impossible `grade.sh` wrapper (`:503, :508`):** Directly verified in `astra/tools/grade.sh:349-357`:
     ```python
     if why:
         changed = [k for k in ("usefulness", "correctness") if score[k] > 4]
         if score["complete"] or changed:
             score["complete"] = False
             for k in changed:
                 score[k] = 4
     ```
     `grade.sh` overwrites `correctness`, `usefulness`, and `complete` **in-place before stdout**. A wrapper around unchanged `grade.sh` **cannot recover** the raw uncapped scores! Worse, feeding the pinned evidence packet (`:506`) through `<rubric_file>` runs `grade.sh:220-249`'s `CODE_ASK` (`code|program|script|implement|def`) and `length_rule` regexes across the corpus evidence itself (guaranteed misfires on ICICI banking circulars and RFC HTTP specs!).
  2. **Non-existent `claude -p` flags & missing sandbox isolation (`:500-501`):** Direct inspection of `claude --help` confirms headless `claude -p` has **no `--temperature` flag** (`Temperature 0` cannot be passed!) and **no `--max-turns` / `--max-tool-calls` flag**. Moreover, `:500-501` omits `--tools "" --strict-mcp-config --safe-mode --no-session-persistence`, without which `claude -p` loads `CLAUDE.md`, local skills, and built-in file/bash tools!
  3. **Broken Stage 2 `WIN` & `CHEAPER AT PARITY` gates (`:613, :626-630, :637`):**
     - Because `:613` counts a `G` task win/loss only at `|Δ| >= 1.0/10`, if Arm `L` drops **`−0.9/10` on all 72 tasks**, `net G == 0` — and `4` evidence-only gains declare a **`WIN`** (`:627`)!
     - `:628` declares **`CHEAPER AT PARITY`** when `|net E| <= 3 and |net G| <= 3 and tokens <= 0.75 * A` — allowing `L` to lose **`−3` complete evidence sets AND `−3` grounded answers** while unlocking wider development spending (`:637`), violating non-negotiable 3!
     - `:626` triggers `LOSS` on `"any critical-canary false closure"`, which is **undefined** on the 72-task SMOKE panel.
  4. **Undefined `J2`, rubric-to-score mapping, monoculture, and repeat/denominator rules (`:504-509, :607, :610-635`):** Never defines `J2`'s pass count, weight, disagreement rule, or calibration floor when `J2` is present; puts Anthropic Claude in all three roles (`H` Sonnet, `J1` Haiku, `J*` Opus); gives no formula mapping claim-level credit to 0–10 integers or pass/fail; and leaves unstated how the 2 repeats of `A`/`L` combine into binary `E` or `G`, and whether the 72-task or 62-task denominator controls the gate.
- **Fix:**
  1. Write a small frozen E2E-0 direct-JSON judge driver (bypassing `grade.sh`'s mutating `gate()`, logging mechanical checks separately without overwriting scores), include at least one non-Anthropic judge in `J2` or `J*` calibration (e.g., Codex/OpenAI, Gemini CLI, or validated local `ref_grader`), and freeze the exact claim-to-0–10 rubric, `J1`/`J2` aggregation, repeat pooling (e.g., per-task mean `G`, majority/mean `E` with sensitivity check), and controlling denominator (`72` overall + `62` adjudicable floor).
  2. For Harness `H`, either pin exact `claude -p --model <id> --tools "" --strict-mcp-config --safe-mode --no-session-persistence --output-format json` (dropping the unpassable `Temperature 0` claim and enforcing `<= 12` tool calls **server-side** in `atlas_mcp.py`), OR call the pinned model API directly with `temperature=0` and strict tool schema.
  3. Repair the Stage 2 gates: add a paired mean noninferiority floor (`mean ΔG >= −0.1/10`) to `WIN`; tighten `CHEAPER AT PARITY` to `net E >= 0, net G >= 0, mean ΔG >= −0.1/10, 0 critical misses` (with `|net E| <= 3, |net G| <= 3` only for `TIE`); and explicitly define Stage 2's critical-canary subset (ICICI Q23, Q24, Q26 + all 10 unresolved-need tasks).

---

### MAJOR Issues (Must Be Resolved Before D5)

#### M1 · MAJOR · Stage 1 (RFC 7234→9111) has six execution and attribution flaws
- **Where:** `DESIGN.md:520-523, 561-595` vs `derivations/RFC_AUTHORITY_ROLE_REVISION_DIAGNOSTIC.md:20-28, 72-80`, `derivations/FIRST_END_TO_END_REVISION_BACKBONE.md:23-28`.
- **Evidence:**
  1. **Missing `A2` and `C` (no-tools) arms (`:579` vs `:593`):** `:579` omits `A2` (listed as Stage 2 only at `:521`), yet `:593` gates Stage 1 interpretation on whether `A2` matches `L`! Worse, `:579` omits Arm **`C` (no tools)**: Sonnet (`claude -p`) almost certainly knows RFC 7234 §4.4 and RFC 9111 §4.4 from pretraining! Without `C` (and a parametric-prior audit / counterfactual check), H can answer 6/6 on 2022 and 6/6 on 2014 from memorized IETF knowledge even if retrieval fails.
  2. **6-vs-12 denominator error & edition-retrieval category error (`:574-575, :585`):** The RFC table (`RFC_AUTHORITY_ROLE_REVISION_DIAGNOSTIC.md:22-26`) has **6 cases per edition** (`3` URI pairs × `2` role swaps; `12` only when pooling `2014 + 2022`). Scoring *"which edition section is surfaced"* (`:585`) against the `8/12` role-swap bound is invalid: a role-blind edition router scores `6/6` on edition retrieval! The `8/12` and `10/12` bounds apply to pre-open **normative action class** (`required` / `optional` / `prohibited`) predictions.
  3. **CAS-impossible sibling G2s & destructive G2/G3 race (`:376, :567-572`):** Under `NativeWorkspace` expected-head CAS on a single history, `G2`, `G2-off`, and `G2-sham` cannot all commit as siblings from parent `G1` — only one wins CAS! Likewise, racing `G2` against `G3` from `G1` means if `G3` wins, `G2` never publishes! And Stage 1 lacks an actual `R` **remove-and-restore** sequence (`R1 → R0 → R1_restored`) at fixed `S1`.
  4. **G3 blind spots (`:568, :574, :578`):** `:574` asks current-rule questions only at `G1, G2, G5` (skipping `G3`, so a broken G3 rebuild goes undetected!). `:578` requires collateral questions *"about the distractor content"* not to change across `G2→G3` even though `G3` edits a distractor — conflating edited distractor `D1` with unedited collateral distractor `D2`!
  5. **Undefined Stage 1 "instrument checks" (`:598`):** Stage 2 is gated on *"only if Stages 0 and 1 pass their instrument checks"*, yet Stage 1 defines no stop/pass checklist.
- **Fix:** Add `A2` (with `A2-hist`) and `C` (no-tools parametric check) to Stage 1; fix denominators to `6` cases/edition (`12` pooled across `G0` + current) and score pre-open **action/role predictions** against `8/12` and `10/12` separately from edition retrieval; serialize `G1 → G2(R1) → G2_off(R0) → G2_sham → G2_restored(R1) → G3 → G4 → G4a → G5` (running the CAS race in an isolated cloned workspace fixture); test current-rule at `G3`, unedited distractor `D2` for unchanged collateral, and edited `D1` for edit tracking; and freeze Stage 1's explicit instrument-check stop rules.

---

#### M2 · MAJOR · Stage 2 undercounts `L−c` by 144 episodes, ablates an empty `R`, omits high-cap attribution, and lacks fit data for Arm `A`
- **Where:** `DESIGN.md:268, 519, 523, 596-610, 632-635`.
- **Evidence:**
  1. `:523` mandates **3 separate `L−c` arms** in Stage 2 (`late`, `O`, `R` in turn = `216` episodes), whereas `:604` budgets only 1 `L−c` (`5 × 72 = 360`), undercounting Stage 2 by **`144` episodes** (`816` episodes / `2,448` judge calls, not `672` / `2,016`).
  2. `:268` states `R` *"starts empty"* and is written only by query-blind maintenance, yet Stage 2 schedules **no maintenance pass over SMOKE** — making `L−c (R off)` a guaranteed no-op!
  3. At the `~13.5k` cap (`:606`), only `A` and `L` run (no `L−c`, no `A2`), making `:632-635`'s attribution rules inapplicable at `~13.5k`.
  4. `:519` selects Arm `A`'s fusion (dedup union vs RRF) *"on fit data"*, yet SMOKE has **no fit split** (all 72 tasks are evaluated!).
- **Fix:** Drop `R` from Stage 2's `L−c` ablations (since Stage 1 + its independent second family isolate `R`) or specify a real query-blind maintenance pass on SMOKE; update the episode/judge table to match the exact `L−c` arm count (`744` for 2 `L−c` arms or `672` for 1 composite `L−c`); either add `L−c`/`A2` at `~13.5k` or scope `~13.5k` explicitly as a budget-sensitivity diagnostic; and freeze Arm `A`'s fusion rule a priori (`RRF(bm25_env, S_iso)`) without referencing nonexistent SMOKE fit data.

---

#### M3 · MAJOR · Stage 0 cache reuse directly conflicts with `§2.1.2`'s truncation refusal
- **Where:** `DESIGN.md:247, 470, 538-544` vs `probes/envelope/REPORT.md:161, 163`.
- **Evidence:** `:247` enforces: *"Encoder truncation is checked against token-ID completeness, and truncated rows are refused."* `:470` states Stage 0 *"reuses cached Nomic encodings."* Directly verified in `probes/envelope/REPORT.md:161, 163`: the cached Nomic isolated banks contain **`69` truncated rows on Dolphin** and **`5` on MuSiQue**. Reusing the cache either crashes Stage 0 ingestion validation or drops 74 units, silently altering the frozen SMOKE roster and invalidating comparisons against S1/P10.
- **Fix:** Pin a shared admission rule across `A`, `A2`, `L`, and `L−c`: for pre-cached SMOKE development panels, admit all frozen units with an explicit `truncated=True` custody flag (forcing `status=OPEN` whenever a truncated unit lies in the candidate universe, consistent with `:358`), while enforcing strict zero-truncation refusal on newly ingested micro-corpora (Stage 1 RFC and fresh development families) — OR re-encode the 74 clipped units at `max_length=2048` into one shared pinned bank for all arms.

---

#### M4 · MAJOR · `atlas_mcp.py` omits `advance(bridge?)`, mismatches byte vs token caps, and leaves repeat-read & historical-session rules undefined
- **Where:** `DESIGN.md:304-311, 337, 368, 390, 414-425, 502`.
- **Evidence:**
  1. `orient(task, pin, budget, needs?, bridge?)` accepts `bridge?` *before* any read, whereas `advance(session, read_handles, needs_delta?)` (`:417`) has **no `bridge?` parameter**, preventing the harness from requesting `O`/`R` bridging on hop-2 needs formed after reading hop 1 (`:308`).
  2. `read_exact(session, handles, byte_budget)` (`:418`) takes a **byte** budget while E2E-0 gates on **2,048 cumulative delivered evidence tokens including metadata** (`:502`), with no pinned tokenizer (Laya vs Claude), no repeat-read charging policy, and no over-budget behavior (partial delivery vs refusal).
  3. `:337` binds a session to one pin at `orient`, `:368` reads the pin once per request, and `:390` refuses stale handles — leaving ambiguous whether a historical `G2` session's handles remain readable after `G3` publishes.
- **Fix:** Add `bridge?: bool` to `advance`; replace `byte_budget` with `token_budget` metered server-side using one pinned tokenizer (matching `score_round2.py:134`'s Laya tokenizer or pinned tiktoken/Anthropic counter) with explicit repeat-read and over-budget refusal semantics; enforce `<= 12` tool calls per episode inside `atlas_mcp.py`; and state explicitly that handles remain valid inside their bound immutable pin session while forged or cross-pin handles refuse.

---

#### M5 · MAJOR · `§2.5` coverage & false-exhaustion definitions mis-score valid OR-of-sets stops and omit `UNCALIBRATED` thresholds
- **Where:** `DESIGN.md:247, 350-362, 599`.
- **Evidence:**
  1. `:362` defines false exhaustion via *"the count of unread adjudicated evidence."* Under round-2 OR-of-sufficient-sets labels (`:599`, e.g., ICICI Q1 where 3 distinct documents each satisfy the same clause), opening **one** complete sufficient set intentionally leaves alternative gold spans unread — counting unread spans instead of **unsatisfied needs** falsely penalizes a 100%-complete stop!
  2. `:358` checks `unsupported`/truncated units only *"in the scored universe"* (missing rows refused at ingestion `:247`), and requires zero unread candidates *"above each channel's declared threshold"* even though `:360` defaults thresholds to `UNCALIBRATED` with no fallback values specified!
- **Fix:** Define false exhaustion strictly as `status == DECLARED_FRONTIER_EXHAUSTED` with **`>= 1` adjudicable need having zero completely opened sufficient span sets** (reporting unread alternative witnesses separately); require `ingestion_omissions == 0` in the pin manifest for exhaustion; and declare that `UNCALIBRATED` mode returns `OPEN_UNCALIBRATED` (never `DECLARED_FRONTIER_EXHAUSTED`) until calibrated thresholds are pinned.

---

#### M6 · MAJOR · Ranked directions (§4) and Reader status need updating for CPU-falsified D-2 PCA/`cap3`, `bm25_envelope`, Round 3 Reader escalation, and equal-evidence packet replay
- **Where:** `DESIGN.md:110-114, 494, 647-656, 685` vs `reader/reviews/ROUND3_{agy,codex,opus}.md`, `reviews/{agy,codex}_review_20261201T1311Z.md`, issue #6.
- **Evidence:**
  1. **D-2 (`:650`):** Our CPU audit (`§3 F3`) already falsified both V1 rank-128 PCA on late Nomic (`36–37/72`) and `cap3/blk20` (`39/72` U100, `22/72` eq2k), and showed 0-GPU `bm25_envelope` beats `nomic_late` on ICICI authority (`12/16` vs `11/16`, pooled `27/31` vs `24/31`) while `nomic_late`'s genuine niche is `6/14` local-context checklist bullets + `Q26`. D-2 should stop proposing V1 PCA / `cap3/blk20` and pivot directly to validating custody-free `RRF(S_iso_centered, S_late_raw)` vs `bm25_envelope`/`BM25F` on a source-disjoint fresh panel after E2E-0 Stage 0+1.
  2. **D-7 / Round 3 Reader (`:110-114, :494, :655, :685`):** Still says *"The reader Round 3 fast track continues separately."* All three reviewers (`ROUND3_{agy,codex,opus}.md`) unanimously **BLOCKED** Round 3 (3-round stop -> escalated to owner, `0.0 GPU-h` spent). Also `:113` omits the concrete `2,048`-token bar (`28/72 = max S1+P10 25 + 3`, or `27/72` flat-only).
  3. **Missing equal-evidence packet-replay diagnostic:** As flagged by `codex_review_20261201T1311Z.md:43` and Sutra blackboard `e619` (*"selection … largely solved; using it is not"*), Stage 0/1 should include a cheap packet-replay control feeding identical verified evidence spans to `H` across arms so evidence acquisition is cleanly separated from evidence consumption.
- **Fix:** Update D-2, D-7 (`:110-114, :494, :655, :685`), and §5 with the CPU D-2 findings and Round 3 Reader escalation (`0.0 GPU-h` spent; recommend keeping Reader paused while E2E-0 Stage 0+1 runs), and add the equal-evidence packet-replay diagnostic to Stage 1 / Stage 2 attribution.

---

#### M7 · MAJOR · Residual `[S]` custody leaks inside `[L]` operators and unflagged `joint_corpus_v1` control bugs
- **Where:** `DESIGN.md:218, 300, 305, 315, 393, 532` vs `experiments/joint_corpus_v1/{atlas.py,atlas_cli.py,train_eval.py}`, `probes/pca_readout_audit/projection_audit.py:22`.
- **Evidence:**
  1. `:218` states custody `[S]` **never** scores relevance or decides authority, yet `:300` (`doc_id` in `cap3/blk20`), `:305` (cross-doc `doc_id` exclusion in `O`), and `:315` (availability bit + parent history in withdrawal shadow) all read `[S]` on the `[L]` query path.
  2. `:393, :532` adopt `joint_corpus_v1` as a routing control without gating on 5 verified bugs from the 13:11Z reviews (`agy_review` §4D, `codex_review` #5): signed `int16` slot overflow at `>= 32,768` slots (`atlas.py:231, 337`), mutable map reference & unchecked required checksum keys (`atlas.py:288, 727`), `_embedding_cache_key` basename collision across distinct bank paths (`train_eval.py:233-273`), duplicate local `chunk_id` dedup collision across sources (`atlas.py:38-62, 613-635`), and `rank == d` crash when `n <= d` (`atlas.py:87`, `projection_audit.py:22` — triggers on small micro-corpora like RFC!).
- **Fix:** Remove `doc_id` from fusion (`F3`), handle withdrawal authority explicitly (`F2`), and declare cross-source scoping (`source_a != source_b` in `O`) transparently in §2.0/§2.8. Add a pre-use hygiene prerequisite requiring those 5 `joint_corpus_v1` defects to be fixed (or bypassing V1's helper classes via clean standalone numpy readouts) before running V1 rank rows.

---

### MINOR Issues (Numbers, Signs, Citations, Hygiene)

| ID | Where (`DESIGN.md`) | Verified Defect | Exact Fix |
|---|---|---|---|
| **m1** | `:62, :532` | Says V1 centering *"adds the row bias `z_i^T B^T μ`."* Per `probes/pca_readout_audit/REPORT.md:18`, `s_proj = s_center + z_i^T B^T μ + q^T μ`, so V1 centering **subtracts** `z_i^T B^T μ` relative to projected-native (`s_center = s_proj − z_i^T B^T μ − q^T μ`). Also `:532` omits the exact formula. | Fix the sign to *"subtracts `z_i^T B^T μ` (plus constant `q^T μ`) relative to projected-native"* and cite `s_proj = z_i^T B^T q + q^T μ` at `:532`. |
| **m2** | `:20, :768` | Cites P10 `+7/−3, p=.17` without specifying **one-sided** (`SENTINEL_20261201T1146Z.md:60`: one-sided `p = 0.1719`, two-sided `p = 0.3438`). | Write `one-sided sign test p=.17 (two-sided .34)`. |
| **m3** | `:47, 65, 76, 94, 109, 179, 204, 227, 252, 270, 287, 313, 346, 352, 362, 389, 407, 409, 412, 528, 651, 697` | Line 8 sets base path `experiments/atlas_lane/`, yet 19 refs write `reviews/ROUND1_*.md` (missing `design/`, colliding with `atlas_lane/reviews/`), `:179` writes `ops_probe.py:703-715` (missing `probes/ops/`), and `:407` writes `experiments/latent_mcp.py` (repo-root path). | Normalize to `design/reviews/ROUND1_*.md`, `probes/ops/ops_probe.py:703-715`, and `../latent_mcp.py`. |
| **m4** | `:120, :121, :136` | Three off-by-1 line refs in `probes/ops/REPORT.md`: `:120` cites `:95` (actual `:96`), `:121` cites `:96-98` (actual `:97-99`), `:136` cites `:105` for `.97` min flop fraction (actual `:106`). | Update to `:96`, `:97-99`, and `:105-106`. |
| **m5** | `:302, :455` | Cites `probes/envelope/REPORT.md:7, 138-152` as proving within-document crowding caused late's tight-budget loss; those lines report aggregate counts only (actual crowding — ICICI `mean_unique_docs@20` `10.58 → 5.33`, top-1 doc share `29.8% → 53.1%` — was measured in `reviews/agy_review_20261201T1311Z.md:62`). | Cite `reviews/agy_review_20261201T1311Z.md:62` for measured crowding and keep `REPORT.md:7, 138-152` for aggregate tight-budget reversal. |
| **m6** | `:337, :344` vs `:416-420` | Tool names drift between `atlas_orient`/`atlas_read_exact` (§2.4) and `orient`/`advance`/`read_exact`/`status`/`overview` (§2.7). | Standardize on one canonical prefix (`atlas_*`) everywhere. |
| **m7** | `design/BOARD_CANDIDATES.json` & `:699` | `design/BOARD_CANDIDATES.json` still carries Revision 0's stale claims (`"not yet sentinel-recomputed"`, Rev 0 E2E-0/D-1..D-3). Separately, §6.4 (`:699`) flags §1.1's WSP root causes as unverified; all 6 figures match `reader/reviews/ROUND2_agy.md:18-19, 60-65, 84-94, 116` (computed from saved `wsp-coefficients-52d8dbb7…npz`; only `oracle_region = 54/72` lacks a standalone JSON receipt). | Refresh `design/BOARD_CANDIDATES.json` in Revision 2 and update §6.4 to note the verified `ROUND2_agy.md` provenance while flagging `oracle_region = 54/72` as needing a receipt if promoted. |
| **m8** | `:67` / `SENTINEL_20261201T1245Z.md:63` | Coordinator's one-line issue #6 confirmation closing the 10:11Z `ops` comment (`59/80` masked / `54/80` rebuilt / `55/80` full) is still pending. | Note pending closure in §0 so the coordinator posts it cleanly. |

---

## 4. Spot-Check Verification Ledger

Every key number and code claim checked directly against primary artifacts:
- **Verified exact against primary files:**
  - `spans.npz` sizes/dtypes (`v4-musique_eval80`: `99.20 MB`, `ctx (4, 23827, 384) fp16 73.20 MB`, `umean 16.51 MB`, `iso 9.28 MB`; `v4-icici_rehearsal`: `178.00 MB`, `36,076` rows; `v4-dolphin_alex`: `122.03 MB`, `33,812` rows; `v4-loong_paper`: `143.97 MB`, `31,903` rows) -> `DESIGN.md:287` ✔.
  - `probes/space/REPORT.md:3, 9, 23-24, 106, 108, 126, 130` (`3,513 units/s`, `22 min / 3.63 GB FP16`, `5.97 h`, `54/35 of 612`, `20.6%` Qwen3-0.6B, `52.5%` SONAR, `289/289` of `543`, `0.0147% = 296/2,013,299`, `64.5 MB`) ✔.
  - `probes/ops/REPORT.md:40, 44-56, 70-76, 90-99, 105-106, 118-123, 130, 161` (`29/56/55/59/54/35` of 80, `42,594/70,942 = 60.0%`, `L3 .88/.73`, `L12 .71/.86`, `28% / 2.85× / .97`, `N_any 96%/84%`, residual ordering worse everywhere) ✔ (3 off-by-1 line refs -> `m4`).
  - `probes/extract_decide/REPORT.md:28-43, 53, 57, 96, 127` (`384–386/612`, `105–106/160`, `28.3 h / 57.5 h`, `0/90` medoids, `0%` sphere skip) ✔.
  - `probes/envelope/REPORT.md:5-7, 20, 138-169` (`38→42/72`, `6→18/24`, `4→11/16`, `0.92×`, `54.3 s`, `1,130.0 s / 576.5 s`, `69` Dolphin + `5` MuSiQue truncated Nomic isolated rows) ✔.
  - `reader/FIX_ROUND2.md`, `reader/PROGRESS.md:47`, `reader/reviews/ROUND2_agy.md`, `training/LEDGER.md` (`28/27/30/33/38/62` of 72, `58/96`, `.8869/.8896`, `124/137 vs 108/137`, `0.0 GPU-h`, all 6 R2 root-cause figures) ✔.
  - `memory/native_workspace.py:414-458`, `joint_corpus_v1/atlas.py:657-699`, `atlas_cli.py:38-62`, `latent_mcp.py:125-357`, `moonshot-sutra/AGENTS.md:15` ✔.
  - **Independently reproduced on CPU (`score_round2.py` + P10 `8675c302…`):** `iso_raw 38/21`, `late_raw 42/20`, `iso_full_cent 38/25`, `late_full_cent 38/22`, `late_r128_cent 37/20`, `late_r128_proj 36/18`, `rr_uncapped 42/22` (ICICI `12/24`), `rr_cap3_blk20 39/22` (ICICI `9/24`, `23h/0z/3a` at 2,048 tok), `rrf(iso_full_cent, late_raw) 43/25`, `bm25_envelope 36/21` (`12/16` ICICI authority, `27/31` pooled; `13/14` ICICI zero-overlap share envelope words, `14/14` share parent-doc words) ✔.
- **Directly verified failures:** `astra/tools/grade.sh:349-357` in-place score overwrite (`F4`); `claude --help` missing `--temperature`/`--max-turns` (`F4`); `probes/ops/ops_probe.py:67` capitalized-only `KEY_RE` dropping `"origin"` (`F1`); `probes/ops/REPORT.md:161` confirming zero Nomic span experiments (`F1`); `DESIGN.md` `cap3/blk20`, `withdrawal shadow`, `R`, Stage 1/2 matrix & gate defects (`F1–F4`, `M1–M7`, `m1–m8`).

---

## 5. Curated Blackboard (`42f4aec6`) & Peer/Sutra Evidence Note

Queried curated board `42f4aec6` strictly read-only (`bb_list`, `bb_search` for `"atlas"`, `"withdrawal"`, `"late chunk"`, and `bb_synthesis`; zero writes). Confirmed no board entries yet cover atlas late chunking or RFC revision; relevant prior findings remain `e618` (exact per-position K/V custody), `e619` (*"Selection of the right evidence is largely solved; using it is not"* — directly motivating E2E-0 + equal-evidence packet replay), `e620` (cosine/measurement pitfalls), `e217` (closed-form bridge fidelity vs task utility), `e1212`/`e1237` (Sutra F2 gist collapse `0/18` facts, opposite-stance erasure, `exact_s1e_strat` winning `10/12` cells), and `e1214` (SONAR crossed-role preservation vs ridge rollout collapse `0/30`). Peer commits through `470f1147` and issue #6 confirm: Round 3 Reader hit its 3-round stop (`0.0 GPU-h` spent) and escalated to the owner; our CPU D-2 audit directly answers the peer's D-2 execution question (V1 PCA loses on late Nomic, `cap3/blk20` loses on ICICI, and `bm25_envelope` is a mandatory Arm `A` upgrade — all settled at `0` GPU seconds so E2E-0 does not wait on a standalone D-2 GPU run).

---

## 6. Minimal Patch Checklist to Reach `VERDICT: CLEAN` in Revision 2

To clear D4 Round 3 cleanly (avoiding any 3-round stop under `DESIGN_PROGRAM.md:31`) and unlock **Stage 0 + Stage 1 immediately after D5**, Revision 2 needs only these focused edits:
1. **Fix `O` & `R` (`F1`):** Either defer `O` out of Stage 0 pending a 5-min Nomic layer-identity/threshold qualification (or freeze exact Nomic `O` equations with `max(seed_score, 0)` and explicit eligibility); replace `:397`'s symmetric-cosine `R` proposal with an asymmetric query-blind teacher/extractor write rule identical in inputs to `A2`, a concrete query-to-`R` algebraic readout & pre-open action/role classifier, and a lowercase-capable span proposer for `"origin"`.
2. **Fix Withdrawal Shadow (`F2`):** Switch to a cumulative persistent tombstone bank `S_withdrawn` scored jointly with `S_active`, suppress abstention when superseded by an active edition, add `G4a` (post-withdrawal edit) + obsolete-doc withdrawal to Stage 1, fix `:590` to allow clean `A-hist` ties, and reconcile `:218`.
3. **Fix Fusion & Arm `A` (`F3`):** Drop `cap3/blk20`; adopt custody-free `RRF(S_iso_centered, S_late_raw)` (exploratory on SMOKE, gated on a fresh source-disjoint panel); upgrade Arm `A` to `RRF(bm25_env, S_iso)` (dropping nonexistent SMOKE fit data); record our CPU V1-PCA falsification in D-2.
4. **Fix Grader, Harness, Interface & Gates (`F4`, `M3`, `M4`, `M5`):** Replace the `grade.sh` wrapper with a frozen direct-JSON grader + non-Anthropic `J2`/`J*` + exact claim-to-0–10/repeat/aggregation rules; pin exact `claude -p` isolation flags (or direct API `temperature=0`) + server-side `<= 12` call cap and `token_budget` with pinned tokenizer + `advance(bridge?)`; add `mean ΔG >= −0.1/10` to `WIN`, tighten `CHEAPER AT PARITY` to `net E >= 0, net G >= 0`, define Stage 2 critical canaries, fix truncated-cache admission on SMOKE (`M3`), and fix OR-of-sets false-exhaustion + `OPEN_UNCALIBRATED` (`M5`).
5. **Fix Stage 1 & Stage 2 Matrices + Hygiene (`M1`, `M2`, `M6`, `M7`, `m1–m8`):** Add `A2`, `C` (parametric check), and packet-replay control to Stage 1; fix `6`-case/edition grid & pre-open action-class grading; serialize `G1 → G2(R1) → G2_off → G2_sham → G2_restored → G3 → G4 → G4a → G5` (isolated CAS race fixture); test current-rule at `G3` and separate `D1` vs `D2` distractors; fix Stage 2 `L−c` episode math (`744`/`816`) & empty-`R` ablation; update Reader R3 escalation, V1 bug guardrails, and `m1–m8`.

**VERDICT: REVISE**

---

## Plain-Words Summary

- **Verdict:** **REVISE** (`4` FATAL, `7` MAJOR, `8` MINOR). Revision 1 resolved the core Round 1 architecture problems (latent-only serving arm, `NativeWorkspace` CAS backbone, P10 reporting, `alex/057` withdrawal, Failure Modes/Scaling), **but E2E-0 Stage 0 and Stage 1 are NOT ready to build yet** due to concrete, verified execution and design bugs.
- **Key numbers (independently verified on CPU):**
  - `DESIGN.md §2.3.2` `cap3/blk20` fusion scores **`39/72`** (`U=100`, ICICI `9/24` vs uncapped `RR 12/24`) and **`22/72`** (`2,048` tokens — **failing D-2's own kill bar** `< RRF 24/72`).
  - V1 rank-128 PCA on real cached Nomic late banks drops `42/72` to **`37/72` centered** and **`36/72` (`18/72` eq2k) projected-native**; pure-latent exploratory `RRF(iso_full_cent, late_raw)` reaches **`43/72` (`U=100`) / `25/72` (`2,048` tok)**.
  - 0-GPU `bm25_envelope` reaches **`12/16` ICICI authority (`27/31` pooled)** vs `nomic_late`'s `11/16` (`24/31`), with **`14/14` (100%)** of ICICI zero-overlap needs sharing words with their parent document (`13/14` with their envelope).
  - Stage 2 `L−c` actual run count is **`816` episodes (`2,448` judge calls)** vs `672` (`2,016`) stated; `69` Dolphin + `5` MuSiQue cached Nomic rows are truncated; training budget remains **`0.0 GPU-h`**.
- **File written:** `experiments/atlas_lane/design/reviews/ROUND2_agy.md` (nothing else edited, no commits).
- **Suggested next step:** Apply the 5-point surgical patch checklist (§6) in `DESIGN.md` Revision 2, clear D4 Round 3 → D5, and build/execute E2E-0 Stage 0 + Stage 1 immediately ahead of any further static probes or Reader SGD.
