# Atlas Reader adversarial training review, round 3 (final): Opus

**Verdict: BLOCKED, by one issue that is cheap to fix.** K2 leaves out the zero-SGD Nomic late-chunked bank as a flat control (sentinel 1146Z item 5). The fix is a CPU-only protocol v3 freeze. It needs no re-encode, no retraining and no new GPU time. Everything else in the staged identity-repair design is sound enough to run. Every round-2 Opus blocker that applies is closed. K1 directly tests the 58/96 identity failure. The budget fits inside 1 GPU-h.

## What I verified myself

**Code and receipts I read:**
- `r3_run.py`, `r3_model.py`, `r3_train.py` and `test_round3.py`, plus the S1 receipt `s1-6b57d7ad…` and the WSP receipt `wsp-44e4f72a…`.
- P10's scored output, `lsr_atlas_data/probes/envelope/8675c302…/SCORES.json` (sha256 `4b8ef3dc977e5a60723e8bc0b622b97a84f3cfab3b2451d25931e557014ae615`).

**Numbers I recomputed:**

| Bank or control | U=100 | 2,048 tokens | Zero-overlap /24 | Authority (pooled) |
|---|---:|---:|---:|---:|
| Nomic late (P10) | **42** | 20 | **18** | **24** |
| Nomic isolated (P10) | 38 | 21 | 6 | 18 |
| S1 `flat_dense` | 38 | 21 | 6 | — |
| S1 `dense_bm25_rrf` | 37 | 24 | — | — |
| S1 `unit_max_witness` | 36 | **25** | — | — |
| S1 `unit_centroid_cosine` | 37 | **25** | — | — |

The P10 isolated row matches S1 `flat_dense` exactly.

**Board:**
- I called `bb_list`. The curated board `42f4aec6` has no late-chunking entries; a `bb_search` for "late chunk" returned 0, consistent with the sentinel.
- I called `bb_synthesis`. The output was 94 KB, too large to read in full. I keyword-searched it for reader, identity and witness entries; I did not read all of it. The relevant prior evidence is e217 (Gate 1b, closed-form reader) and e422 (Write-Once Reader): fidelity survives a linear map but utility does not. That is exactly the gap that K1 → K2 separates.

**Not verified:**
- The `verify()` claim of zero cross-world near-duplicates. I did not re-run the data rebuild, so I am trusting the receipt.
- Antigravity's oracle ceiling of 54/72 at α = 0.05. It is still unreceipted.

---

## (a) Round-2 Opus blockers

| R2 | Status | Evidence |
|---|---|---|
| NB-1: freeze CLIs crash | **Closed.** The r3 freezes write new versioned files through `c.freeze`. Two have run. `r2_cohort.py` refuses to run. | `r3_run.py:78-88`; freeze hashes in FIX_ROUND3 |
| NB-2: SGD gates never require beating flat retrieval | **Closed for the eight S1 controls, reopened by P10.** See B1. `test_round3.py:190` asserts that a 42/72 arm *passes* K2, and 42 is exactly what a free re-encode scores. | `r3_run.py:52-55`, `:541-562` |
| NB-3: first-match near-duplicate screen | **Closed.** `AllNearIndex.matches` returns every candidate, there is a reproducer test, and `verify()` rebuilds the indexes. | `r3_data.py:47-77`; `test_round3.py:46` |
| NB-4: partner rank moves under a zero-logit edit | **Closed (now diagnostic only).** The rank is computed with z frozen at the clean pass, and there is a test. | `r3_run.py:491-525`; `test_round3.py:154` |
| NB-5: TRAIN lacks the SMOKE burial structure | **Closed, with the honest v2 amendment.** TRAIN uses the SMOKE unitizer and `build_one`'s exact K-means. The TRAIN burial rate is 0.361 against in-domain SMOKE MuSiQue at 0.366. The v1 bar of 50% was my own mis-specification: it pooled three unit structures. Dolphin and ICICI structure is a named limit and is checked by K1's per-corpus bar. | `R3_AMENDMENT_1.md` |
| N1: feasibility deadline past the reservation | **Closed.** `min(end, start + 360)`, with a test. | `r3_train.py:54-59` |
| N2: 50 tasks below the floor | **Moot.** Stage A is label-free. The head uses 192 tasks (64 per scale). | |
| N3: anisotropy | **Closed for top-1** (centred). The raw metric is kept for comparability, but see NB-A. | `r3_model.py:89-131` |
| N4: NaN passes the checks | **Closed.** | `r3_model.py:103, 190, 209, 249` |
| N6: watchdog strands artifacts | **Closed.** A failure stub is written before `os._exit`. | `r3_run.py:62-74` |
| N7: incomplete closure | **Mostly closed.** One small residual remains (NB-D). | `r3_run.py:44-45` |
| N8: α cap ceiling | **Open**, as FIX_ROUND3 §6 states. Non-blocking. | |

---

## BLOCKING

### B1. K2 omits the zero-SGD Nomic late-chunked bank (sentinel 1146Z item 5)

**Where:**
- `r3_run.py:50-51`: `CONTROLS` lists only the eight S1 controls.
- `r3_run.py:539-540`: `best` and `best_eq` are maxima over `CONTROLS`, which is read only from `S1_RECEIPT` (`:566`).
- `R3_PROTOCOL.md` §4 K2 says "best of all eight S1 controls … currently 38".
- FIX_ROUND3 §5 defers late chunking deliberately, as an input-bank confound.

**Failure:**
- Nomic late chunking is a free re-encode with no SGD. It scores **42/72** at U=100.
- Under the frozen bar, a joint reader built on the isolated bank passes K2 at **41–44/72** (`test_round3.py:190` passes exactly 42) while it finds no more complete evidence than flat scoring of a better bank.
- It would also show far less reach: zero-overlap 6–18 against 18, and pooled authority against 24.
- That answers "does joint reading find what flat scoring misses" with **yes** when the honest answer is **no**.
- FIX_ROUND3's confound argument is correct for *inputs*: keep the reader on the isolated bank. It does not justify leaving a stronger flat *control* out of the bar. Controls do not feed the reader, so including one creates no confound.

**Exact fix (CPU only, about 1 h):**
1. Add `P10_SCORES = lsr_atlas_data/probes/envelope/8675c302…/SCORES.json` to the `freeze_protocol` file list (`r3_run.py:79`), so it is hash-pinned at `4b8ef3dc…`.
2. In `decide` (`r3_run.py:566`), load the control rows with `controls[n]["nomic_late"] = p10["by_panel"][n]["nomic"]["late"]` for each `n` in `smoke.PANELS`.
   - Assert that the task-id order equals S1's order for each panel, because `zip(strict=True)` needs this.
   - Assert that P10 `nomic/isolated` equals S1 `flat_dense`, both in summary and per task. This is the same-roster receipt.
3. Add `"nomic_late"` to `CONTROLS`.
   - The U=100 bar becomes **max(all flat controls) + 3 = 45/72**, and the absolute floor `K2["complete"]` rises to **45**.
   - The 2,048-token row becomes `max(25, best_eq over all nine)`, which is still 25: late scores 20 there. Include it anyway, so the rule is "all flat controls" in code, not only in the arithmetic.
4. Update `test_round3.py:190` so that a 42/72 arm **fails** and 45 passes. Add a test asserting that `nomic_late` is in `CONTROLS`.
5. Re-freeze as **protocol v3**. Then rebind data v3 and study v3 on CPU through the existing rebind pattern (split bytes, arrays and init are unchanged), and add a one-paragraph `R3_AMENDMENT_2.md` citing sentinel 1146Z item 5.
   - The data freeze (`3a071f69…`) and study freeze (`aab746f6…`) both point back to protocol v2, so none of the three v2 freezes can stay live once the protocol changes.
   - **No re-encode is needed and no GPU is spent.** The draft Stage A manifest must be regenerated against study v3.

**Recommended, same freeze (non-blocking strata):** keep the family, authority and zero-overlap gates against `flat_dense`. These protect against losses on the reader's own input bank. Also *report* zero-overlap and authority against `nomic_late` (18/24, 24) beside them. If the reader passes 45 but trails late on zero-overlap, the write-up must say "complete-set gain without reach gain", not "finds what flat misses".

---

## NON-BLOCKING

### NB-A. K1's raw median margin bar (+0.03) is uncalibrated and can produce a false "representation ceiling" kill
- **Where:** `r3_run.py:54` (`median_margin=0.03`); `k1_verdict` (`:527-537`).
- **Evidence:**
  - In the round-2 receipt, raw true−wrong margins have a 5th–95th percentile range of **−0.024 to +0.0095**, with a median of −0.0024.
  - +0.03 is about 3× the old 95th percentile. Raw cosines sit at 0.82–0.95 because of anisotropy (my own round-2 N3), so the raw margin is compressed by construction.
- **Risk:** a projector that wins true > wrong ≥ 77/96 *and* centred top-1 ≥ 48/96 could still fail K1 on the raw margin alone. §4 would then "close the reader as a representation ceiling". That overstates the evidence.
- **Fix** (a predeclared interpretation rule; no bar is lowered):
  - Add one line to the v3 amendment: "If K1 fails only on `median_margin`, the outcome is recorded as *identity repaired, margin bar not met*. Stage B is not run, and the result is not cited as a representation ceiling."
  - Also report the centred-cosine median margin beside the raw one.

### NB-B. The identity objective pulls against joint reading. This is predictable and should be named in advance
- **Mechanism:** the InfoNCE target is each region's *standalone* witness state (`r3_model.py:99-105`). The cheapest solution is for the slot state to become a re-encoding of its own witness and to *ignore* the other 1,274 regions. Stage A can therefore repair identity and suppress the cross-region information that joint reading exists to add.
- **Consequence:** the probable outcome after a K1 pass is joint ≈ independent, which fails the +2 margin. Stage B, trained on the same objective, would show this cleanly, so attribution stays valid.
- **Fix:** add one sentence to §2 "Confounds": "A K1 pass with joint − independent < 2 is the expected signature of the identity objective making slots context-blind. It argues for a hop-conditioned or relation objective, not against joint reading in general." Make no design change.

### NB-C. The step-0 comparator is not the round-2 bridge
- K1 reports the same metrics at step 0. Step 0 is the *new* ordered-code Layer-0 projector, not the round-2 `normalize(0.5c+0.5w)` + L14 bridge that produced 58/96.
- "Training repaired identity" therefore needs selected > step 0, not selected > 38/96.
- **Fix:** in the decision record, state K1 as selected against step 0. FIX_ROUND3 §4 already suggests step 0 has almost no identity: 0.8% in-atlas, loss 8.09 > ln 1275.

### NB-D. The code closure omits `r3_qualify.py`
- **Where:** `r3_run.py:44-45`. FIX_ROUND3 says "all r3 code" is pinned.
- `r3_qualify.py` produced a receipt that the study cites, but it is not on the train or eval path.
- **Fix:** add it to `CODE` in the v3 freeze you have to do for B1 anyway.

### NB-E. K1 runs in BF16 even when K2 switches to FP32
- **Where:** `r3_run.py:418-452`. K1 is computed before the precision check.
- With no L14 residual this is low risk.
- **Fix:** if `scored_path == "fp32"`, record that K1 was BF16. Optionally recompute K1 in FP32: 96 regions, under a minute.

### NB-F. SMOKE has been read many times
- WSP, S1, P10 and envelope all scored on SMOKE, and the K2 numbers were set after those scores were seen.
- A K2 pass is a SMOKE (development) result, not a confirmation.
- **Fix:** label it so in the decision record.

---

## Checked and sound

- **Leakage:**
  - The trainer never reads SMOKE. Selection uses fresh-DEV centred top-1 only (`r3_train.py:225-227`).
  - DEV excludes everything fitted or inspected in round 2.
  - The head is fitted on TRAIN only (`head_rows`, split == "train").
  - The K1 roster is read as text only; labels are unused.
  - Witness choice uses the query, which is legitimate at inference.
- **Labels:**
  - Head positives are answer-unit regions. Negatives are pure distractor regions, with support and positive regions removed and mixed regions excluded (`r3_run.py:363-366`).
  - Official support flags train the head only and never grade.
- **Masks and positions:**
  - The canary hooks every layer's mask (all `None`) and the RoPE position ids (shared option position) on the full atlas.
  - It checks exact independent isolation (0.0), permutation equivariance and witness derangement > 0.
  - Qualification passed at 1,275 regions in both scopes (`r3_model.py:213-255`).
- **Learning rate:** per-element Adam movement of about 0.01 × RMS per step gives up to about 1.28 × RMS over 128 steps. Both tensors can really move, so the round-2 "≤ 1.4% movable" trap is gone.
- **Budget:**
  - Spent so far: 340.6 s active. Stage A is about 128 × 0.36 s plus DEV checks. Stage B is about 550 s active.
  - `launch-manifest` refuses any launch where spent plus projected exceeds 3,600 s.
  - Each run is ≤ 900 s wall, and the total stays within 1 GPU-h of the 4 GPU-h cap.
  - The Stage B thermal-overrun risk is named, and its handling is correct: K3 stops the arm, and nothing is raised in advance.
- **Kill bars:**
  - K1's count bars (≥ 77/96, ≥ 23/32 per corpus) and its top-1 bar (≥ 48/96) are sharp.
  - K3 is sharp.
  - The K2 structure is sharp once B1 is fixed.
  - Stage B is gated on the K1 pass plus the absolute K2 parts (`r3_train.py:247-252`).

## (b) Sentinel 1146Z item 5

**Missing. This is BLOCKING (B1).** With the fix, the U=100 bar is 45/72 (late 42 + 3). The 2,048-token bar is max(25, 20) = 25, with late included explicitly.

## (c) Does K1 directly test the identity failure?

**Yes.**
- `in_frame_fidelity` (`r3_model.py:145-171`) reproduces the frozen round-2 definition exactly: an in-frame text target at the focal option, and "wrong" set to the next region's witness. It runs on the same 96 frozen rows, and the code checks that each row still selects its witness (`r3_run.py:421-423`).
- Round 2 was 38/96 true > wrong, i.e. 58/96 wrong > true. K1 needs 77/96, with a per-corpus floor that exposes the ICICI 8/32 failure.
- The centred top-1 over 32 candidates adds the identification test that I asked for in round 2 (N3).
- Caveats are NB-A (the margin bar) and NB-C (the comparator).

## (d) New blockers

**None beyond B1.**

## Value

**With B1 fixed, these runs answer two questions:**
- K1: does a trainable Layer-0 code in frozen Laya carry witness identity among 300–1,275 neighbours?
- K2: does joint reading of the whole latent atlas beat the *best* free flat scoring, including a better re-encode?

**Without B1,** a pass could be a 4-task gain over a bank that context-aware encoding beats for free.

**The likely outcome** is a K1 pass with no K2 gain (NB-B). That is still informative. It moves the lane toward relation- or hop-conditioned objectives, with late chunking as their observation bank.

VERDICT: BLOCKED
