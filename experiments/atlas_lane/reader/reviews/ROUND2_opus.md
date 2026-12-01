# Atlas Reader adversarial training review, round 2: Opus

**Verdict: BLOCKED.** Five issues block any optimizer step. The proposed four-arm SGD comparison, as frozen in TRAIN_PLAN, is **not** the right next experiment.

The zero-SGD bridge failed for a measurable reason: on 58 of 96 sampled regions, a wrong witness gives the scored slot a higher final-state cosine to the true text than the true witness does. Two things prevent the four-arm plan from testing whether training repairs that:
- Its training worlds do not contain the SMOKE failure mode.
- Its SMOKE kill bar never requires beating flat dense.

A cheaper single-arm experiment of at most 1 GPU-h, targeted at identity, can answer the question (section (b)).

**What I verified myself, in code and in the receipts:**
- 58/96 wrong > true in `wsp-44e4f72a…json["fidelity"]`.
- `alex/101`: the independent arm moves rank 77 → 60 with partner and unrelated logit delta 0.0.
- The r2_cohort CLI crash.
- The TRAIN atlas seeding.
- The NearIndex first-match logic.
- The SGD SMOKE gate wording.

**What I did not verify:**
- Antigravity's `oracle_region @ α=0.05 = 54/72` diagnostic. It is not in any receipt.

**Board:**
- The curated board 42f4aec6 was listed and keyword-searched ("ridge", "closed-form", "Gate 1b").
- e210 and e217 record earlier closed-form bridge and reader failures of the same kind: fidelity survives in a linear map but task utility does not.
- Full bb_synthesis was not read (a multi-hundred-entry dump).

---

## (a) Round 1 Opus blockers

| R1 | Status | Evidence |
|---|---|---|
| B1: no SGD executable, no precondition receipts | **Closed for the executable; precondition correctly absent.** `train.py` exists and refuses unreserved entry (`train.py:43-90`). The WSP precondition failed, so training is rightly gated. New: the cohort freeze chain that feeds it cannot run (NB-1). | `train.py:192-305`, `r2_cohort.py:284-288` |
| B2: gate cannot isolate joint reading | **Closed.** The roster now has matched independent, centroid-only, witness-only, norm-matched random and wrong-witness arms, plus a routing gate against the flat and unit-lift union (`wsp_round2.py`). The data answered it: joint 28 versus independent 27, random 30, witness-only 27. Residual: the causal sub-gate has a rank artifact (NB-4). | `FIX_ROUND2.md` tables |
| B3: no matched SGD independent arm | **Closed in design.** It has `random_independent`/`wsp_independent` with the same six FP32 tensors, the same schedule and seed, and exposure reported (`TRAIN_PLAN.md:6-12`, `train.py:212-217`). Unrun. | |
| B4: kill criteria not sharp | **Partly closed.** WSP gates are numeric and fired correctly (0/7). **The SGD SMOKE and dev gates are mis-anchored** (NB-2). | `TRAIN_PLAN.md:20-21` |
| B5: near-duplicate audit missing | **Closed for SMOKE, open for TRAIN↔DEV** (NB-3). | `round2_data.py:61-76, 177-185` |
| B6: TRAIN atlases smaller than SMOKE | **Closed in letter, reopened in substance.** Region counts now match exactly (314/336/1,275), but the region *structure* does not (NB-5). | `r2_model.py:58-65` |

---

## BLOCKING

### NB-1. The cohort freeze commands cannot run
- **Where.** `r2_cohort.py:284-288` calls `checked(path)` on `args.manifest`. `checked` resolves with `strict=True` (`bench/schema.py:35`). For `freeze-dev`, `freeze-train` and `freeze-comparison`, `--manifest` is the *output* file, which does not exist yet.
- **Failure.** All three raise `FileNotFoundError` before doing anything, so no study can be pinned and `train.py` can never receive a valid `--manifest`.
- **Fix.** For the three freeze stages, check `args.manifest.parent` and require that `args.manifest` does not exist. Keep strict `checked` for `--parent` and `--input`. Add a CLI test for each stage on a temp path.

### NB-2. The SGD SMOKE and promotion gates never require beating flat retrieval
- **Where.** `TRAIN_PLAN.md:20` requires the WSP-init joint arm to gain **+3 over zero-SGD joint (28), +2 over independent SGD and +2 over random-init joint SGD**. `TRAIN_PLAN.md:21` (dev promotion) compares only against the matched independent arm.
- **Failure.** An arm at **31/72** passes SMOKE while losing **7 tasks to flat dense (38/72)** and 6 to RRF. The lane's question is "does joint reading find evidence that flat scoring misses". These gates can promote a model that finds *less*, and they contradict the WSP routing gate in `ROUND2_PROTOCOL.md` (≥ +3 over each flat control).
- **Fix.** Add to the SMOKE gate at U=100:
  - ≥ +3 complete tasks over the **best single flat control** (flat dense, 38);
  - ≥ +3 net need hits over the best single control;
  - no family more than one task below it;
  - authority and zero-overlap counts at least matching it.

  Keep the +2 independent margin as the separate joint-attribution gate.

### NB-3. TRAIN↔DEV near-duplicate screening only checks the first match
- **Where.** `NearIndex.match` returns the first candidate in sorted-digest order (`round2_data.py:70-75`). The cross-owner check at `:179` (`fragments_by_digest[match[1]] != owner`) and `:186-187` (`represented[prior[1]] != owner`) tests only that one candidate.
- **Failure.** Suppose a text has near-duplicates in both its own split and the other split, and the same-split one sorts first. The cross-split duplicate is never seen. SMOKE screening is unaffected, because any `eval_*` match is a conflict. TRAIN↔DEV leakage would bias the dev-loss checkpoint selector and the dev promotion step.
- **Fix.** Add `NearIndex.matches(text)`, which returns every candidate passing the Jaccard test, and flag a conflict if any of them has a different owner. Add a three-text test that reproduces the miss. Rerun `round2_data.py verify` and regenerate the dev candidate digest.

### NB-4. The causal partner gate scores ranks that move under a zero-logit edit
- **Where.** `wsp_round2.py:226-228` ranks with `unit_order`, which z-scores *all* region logits (`score_round2.py:61-68`). Editing any region shifts the global mean and standard deviation, and with them every unit's combined score.
- **Evidence.** In the WSP receipt, `alex/101` independent has `partner_delta = 0.0` and `unrelated_delta = 0.0`, yet `clean_rank 77 → wrong_rank 60`. Antigravity found 7/12 such cases. The joint-minus-independent sign difference can therefore credit or debit a mechanism that did nothing. The same helper is reused in `r2_cohort.py` compare, so the bug would carry into the SGD stage.
- **Fix.** Gate on the focal *region logit* change, both raw and relative to the median of the other regions. Alternatively, recompute the rank with z-statistics frozen from the clean pass. Report rank changes only as a diagnostic. Re-score the existing WSP receipt once to confirm the gate verdict is unchanged; it failed on other gates anyway.

### NB-5. TRAIN regions do not contain the SMOKE failure mode, so SGD cannot learn it
- **Where.** `r2_model.atlas()` (`r2_model.py:58-65`) makes the first `slots` units in insertion order the region seeds, assigning the rest by one nearest-seed step. `round2_data.py` inserts the labeled tasks' paragraphs first.
- **Failure.**
  - Every positive and distractor paragraph becomes its own seed in a region of about 3 units, and its witness is trivially itself.
  - SMOKE regions are 16-unit K-means clusters (maxima of 81, 114 and 342 units) of short sentences.
  - The SMOKE miss is "the positive is buried in a large cluster and is not its max-dense witness". It never occurs in TRAIN.
  - The objective (`weighted_loss`, `r2_model.py:85-90`) supervises about 8 labeled region logits per task out of 314–1,275. SMOKE ranking, however, z-scores *all* regions (`score_round2.py:66`), so the untrained bulk sets the scale.
  - Fifty tasks give about 400 labeled targets for about 1.58M trainable coefficients (two 768×1024 affines plus the head).
- **Fix.** Build TRAIN and DEV atlases with the *same* SMOKE atlas procedure (`smoke.py`): ceil(units/16) MiniBatchKMeans, seed 371, over a TRAIN unit bank split into sentence units with the same splitter. Then:
  - re-derive positives as the regions that contain adjudicated sentence spans;
  - add a ranking term over all regions (listwise softmax or pairwise hinge of positives against all unlabeled regions, with unknowns down-weighted, not ignored);
  - report the fraction of TRAIN positives that are *not* their region's witness, and require ≥ 50%, matching SMOKE.

  Without this, an SGD result says nothing about the SMOKE question.

---

## NON-BLOCKING

| # | Where | Issue | Fix |
|---|---|---|---|
| N1 | `train.py:88, 256` | With a reservation shorter than 360 s, `feasibility = end − seconds + 360` falls after `end`, and the first eight updates check only `feasibility`. | `feasibility = min(end, start + 360)`. |
| N2 | `train.py:97`, `READY_FOR_REVIEW` | 50 admitted tasks is below the self-imposed 60 / 16-per-scale floor, so `data_package` refuses. That is correct and means SGD *cannot* launch on the current data even after NB-1–5. | Either admit ≥ 10 more MuSiQue TRAIN tasks under the same audit, or (recommended) use the label-free identity run in (b), which needs no QA labels. |
| N3 | Fidelity metric (`wsp_round2.py` fidelity block) | Raw cosine of ModernBERT final states is dominated by the shared anisotropic mean (any input scores about 0.82–0.93). Wrong-versus-true is still a fair paired test, but the absolute cosines are uninformative. | Also report centered cosine (subtract the atlas-mean slot state) and **top-1 identification**: among the slot state's text-path targets for K = 32 in-atlas regions, is the true one nearest? |
| N4 | `r2_contract.py:215-228` | `paired_error > tol` and `witness_delta <= tol` pass a NaN. | Add `np.isfinite` checks. |
| N5 | `r2_contract.py:24` | `SLOTS_AT_SMOKE = (314, 386, 1275)`: 386 should be 336. | Fix the constant and assert it against the SMOKE receipts. |
| N6 | `wsp_round2.py:87`, retry `:59` | The watchdog's `os._exit` skips the `finally` receipt write after `"xb"` artifacts, so replay under the same digest is impossible. | Write a stub receipt before the `"xb"` writes, or raise from the watchdog thread into main. |
| N7 | `r2_cohort.py` closure | `closure()` omits `wsp_round2.py` and `wsp_round2_retry.py`, which r2_cohort imports, and the cohort hash omits `dev["bank_sha256"]`. | Add all three to the pinned closure. |
| N8 | Alpha cap | Unit score = dense + 0.05·clip(z, ±3), so any reader can move a unit by at most ±0.15 cosine. This is fine as an equal-reads routing lift. Per Antigravity's unverified diagnostic, though, it bounds even an oracle region reader (54/72 against the 62/72 unit oracle; 15/24 on ICICI). | Precompute and receipt the `oracle_region` row at α=0.05 (CPU, minutes). It is the honest ceiling for every reader arm. Treat α as a frozen protocol constant for the comparison, not a knob tuned on SMOKE. |

**Checked and sound.**
- Arms open equal U=100 unique verified units.
- Alpha-zero replay and stable hashed ties work.
- BM25 is positive-only in fusion.
- SMOKE screening against TRAIN is exact and near-match at the `eval_*` indexes.
- WSP construction stopped at the first failed gate and reported every diagnostic.
- The training ledger shows 0 attempts and 0 GPU-h.
- `train.py` checks for gradients and first-step deltas on all six tensors and for an unchanged backbone.
- The random-init arms share identical coefficients across both scopes.

---

## (b) Is SGD still the right next experiment?

**Not the frozen four-arm comparison.** It would spend up to 2 of the 4 GPU-h on an arm set whose two halves already tie at zero-SGD (28 versus 27; random 30). Because of NB-5 it would train on a task with no SMOKE structure, and because of NB-2 it would be judged by a bar below flat dense. And under N2 it cannot launch at all.

**The real question is narrower: is identity loss an optimization deficit or a representation ceiling?** The bridge is:

```
normalize(mean(centroid, witness)) → affine → one soft token in a frozen encoder
```

Two explanations compete:
1. **The ridge map is a bad fit.** Training the carrier would fix it.
2. **A single 768-d Nomic vector entering ModernBERT's input space carries too little witness identity** for the encoder to preserve against 300–1,275 neighbouring soft tokens. Training cannot fix this.

The 58/96 metric discriminates these directly, and it needs no QA labels.

**Recommended single arm, at most 1 GPU-h total. One reservation of at most 1,800 s, plus scoring.**

1. **Arm: `wsp_joint`-init, identity objective.**
   - Train `carrier` and `mid` only, with the head frozen at its WSP value.
   - Objective: InfoNCE between each region's final slot state (centered) and the text-path final state of its witness unit, against the other regions' text targets in the same joint atlas.
   - Data: TRAIN/DEV passages only, built with the SMOKE atlas procedure (NB-5) at the three exact sizes.
   - Label-free: the 512 fit passages plus additional screened official MuSiQue TRAIN paragraphs. N2 does not apply.
   - Schedule: same AdamW settings and 128-update cap, dev identification checked at 32/64/96/128.
2. **Matched control: the same objective in `independent` scope.** Run it only if step 1 clears its first kill, inside the same 1 GPU-h.
3. **Evaluation, label-free and frozen beforehand.** Use the already-frozen 96 SMOKE fidelity regions, reading only text, not labels:
   - (i) true > wrong-witness cosine rate;
   - (ii) centered top-1 identification among 32 in-atlas regions;
   - (iii) the same metrics on a DEV atlas.
4. **Kill bars, sharp:**
   - **K1 (training cannot fix identity):** true > wrong on fewer than **77/96 (80%)**, *or* centered top-1 identification below **50%**, at the dev-selected step. If so, kill the soft-token bridge as a representation ceiling and move to multi-slot region codes or hop-conditioned reading. Do not spend more SGD on it.
   - **K2 (identity fixed, no task value):** pass K1, refit the closed-form ridge head on the trained carrier (zero-SGD head), and score SMOKE once at U=100. Kill joint reading unless it beats **flat dense 38/72 by ≥ 3**, beats the matched independent arm by **≥ 2**, and loses no family by more than one task (the NB-2 bar).
   - **K3 (feasibility):** the first eight updates must finish within 360 s, and the total must stay within the 1,800 s reservation, or the arm stops.

This answers "can training fix identity loss" with one arm (K1), and "does fixed identity buy joint-reading value" with one SMOKE read (K2). It stays inside 1 GPU-h of the 4 GPU-h cap. It still requires NB-1, NB-3, NB-4 and N1 fixed, plus a clean re-review of the new identity protocol, before reservation. NB-2 and NB-5 are absorbed into its design.

## (c) New blockers

NB-1 through NB-5 above are new or reopened in round 2. Most important are NB-2 (a mis-anchored kill bar) and NB-5 (TRAIN lacks the SMOKE failure mode). NB-1, NB-4 and NB-5 independently corroborate Antigravity's 10:11Z review.

## Value

As frozen, a pass would show at most "SGD fit a reranker on paragraph-seed worlds". It cannot answer "does reading the whole latent atlas jointly find evidence that flat scoring misses". With NB-2 and NB-5 fixed, and gated by the identity run's K1, it can: K1 determines whether the latent atlas carries enough identity for any joint reader, and K2 against flat dense answers the lane's question directly.

VERDICT: BLOCKED
