# Ops probe (P2, P3, P4 and P6): repaired and rescored on D2-v3 and D2-v4

Design instrument, not a baseline or a claim. Development splits only. Protocol: `FREEZE.json` amendments 8 and 9 were frozen before any scored run of the new arms. Receipts from before the amendments are preserved, byte for byte, in `results/receipts_pre_amend8_20261201T0750Z/`.

## Result first

> **Corrected headline (amendment 10, 2026-12-01; sentinel `SENTINEL_20261201T1045Z.md` item 3, agy review 10:11Z item 1).**
>
> **On MuSiQue, the gain is an exact-key corpus join, not latent semantic linking.** Spans are proposed by the string regex `KEY_RE` (`ops_probe.py:703-715`), and the key strings are persisted (`keys.json`, `ops_probe.py:782`). Only the *linking* step uses vectors. The latent similarity beyond exact key identity is net-harmful.
>
> I masked the ctx3@0.7 graph by key ID: bge-small, raw space, β=3, a=0, the fit-selected setting. I reran the sentinel's script (`lsr_atlas_data/sentinel_scratch/hs_edge_1045.py`) on CPU at `ops_probe.py` sha `b9fa8d64…`, and it reproduced every number below exactly.
>
> | Operator (80 MuSiQue test tasks) | Hits@20 /160 | Complete@20 /80 |
> |---|---:|---:|
> | off | 103 | 29 |
> | explicit key graph | 130 | 56 |
> | ctx3@0.7, full (the old headline row) | 129 | 55 |
> | ctx3@0.7, **same-key edges only** | **133** | **59** |
> | ctx3@0.7, different-key edges only | 108 | 35 |
> | ctx3@0.7, rebuilt from same-key neighbours only | 127 | 54 |
>
> - **Most links are same-key.** Of the 70,942 pair links in the full ctx3 graph, 42,594 (60.0%) join spans with the identical normalized key string.
> - **Removing the different-key links helps.** It raises ctx3 from 55 to 59/80.
> - **The different-key links hurt in combination.** On their own they add +6 over off (29→35). Combined with the same-key links, they cost −4 (59→55).
>
> **Read it as:** "an exact-key corpus join, proposed by regex and linked through vectors, beats flat retrieval on MuSiQue; the latent similarity beyond identity is net-harmful."
>
> - **The mid-layer finding still stands, with a narrower meaning.** Layer-3 span vectors preserve entity *identity* better than pooled last-layer vectors (point 2). Point 2 is therefore evidence about where key identity survives in the encoder. It is not evidence of a useful latent relation beyond identity.
> - **The 59/80 same-key-only row is post-hoc.** It was chosen on test, so it is not a fit-selected arm. It is not admissible as a result over the explicit key graph (56/80) until it is frozen and selected on fit.
> - **Pending, for the coordinator.** The issue #6 correction under the 10:11Z comment ("first matched-budget result where a stored corpus relation beats flat") has not been posted yet.
>
> The original headline and all its numbers are kept below unchanged, as history.

**1. (Superseded headline, kept as history; see amendment 10 above.)** ~~On MuSiQue multi-hop only, a latent encoding of the key relation keeps the gain of the explicit key graph.~~

~~The relation is stored as entity-span vectors and linked by cosine. No strings are kept.~~ *Correction: span proposal is a string regex and the key strings are persisted. 60% of the links are exact same-key links.*

**Scope.**
- The claim is limited to MuSiQue hop-answer literal-proxy labels, because `KEY_RE` aligns with the label rule.
- Elsewhere the relation gives +0/−0 on ICICI and Loong and −4 tasks on Dolphin Alex (point 3).
- ctx3 is **the best of six fit-selected latent families**. Across the families' fit-tied picks the median is 52.5/80 complete@20, with a range of 35–56.

Setup: MuSiQue, bge-small, raw space, the 80 test tasks. "Complete@20" means every localized group is found within 20 units. D2-v3 and D2-v4 give identical numbers.

| Operator T | Complete@20 | R@20 | Tasks vs T off (gained/lost, exact sign p) | Tasks vs explicit key |
|---|---:|---:|---|---|
| off | 29/80 | 0.644 | n/a | 0/27 |
| explicit key graph (strings) | 56/80 | 0.812 | +27/−0, p=1.5e-8 | n/a |
| key graph, unit↔key binding shuffled | 29/80 | 0.644 | +0/−0 | n/a |
| **latent: layer-3 contextual span states, θ=0.7** (fit-selected in family) | **55/80** | **0.806** | **+26/−0, p=3e-8** | **+5/−6, p=1.0** |
| same, unit binding shuffled | 30/80 | 0.650 | +1/−0 | n/a |
| latent: layer-6 span states, θ=0.7 / 0.8 (fit tie) | 54 / 52 | 0.800 / 0.794 | +25/−0 / +23/−0 | +5/−7 / +1/−5 |
| latent: span string encoded alone (iso), θ=0.9 | 54/80 | 0.800 | +25/−0 | +2/−4 |
| latent: last-layer span states, θ=0.8 (fit-selected) / 0.7 | 35 / 46 | 0.656 / 0.750 | +10/−4 / +17/−0 | n/a |
| latent: last layer, context-residual and whitened, θ=0.5 | 49/80 | 0.769 | +20/−0 | +3/−10 |

- **Gain retention.** The layer-3 latent relation keeps 96% of the explicit graph's R@20 gain: (0.806 − 0.644) / (0.812 − 0.644).
- **Shuffle controls.** All 14 shuffled latent controls and the shuffled exact key graph stay within 27–30/80. The gain needs the unit↔entity binding; graph density alone does not produce it.
- **Zero-overlap stratum.** It uses the shared `bench/lexical.py` `zero_overlap` (`results/zero_overlap_shared_def_musique_bge-small.json`).
  - It covers 40 of the test groups (45 over all 88 tasks). P1 reports 47 obligations; the difference comes from the panel scope and localized groups, and is unresolved.
  - R@20 is: off 12/40; explicit key 24/40; ctx3@0.7 22/40; both shuffled controls 12/40.
  - R@100 is: off 27; key 34; ctx3 37.
  - The probe's own older tokenizer gives n=36 with the same direction (0.333 → 0.583 key, 0.500 ctx3).
- **Parity check.** The iso latent graph at θ=0.999 reproduces the exact key graph edge for edge (36,882 edges, overlap 1.0 in both directions), and its results equal T=key.

**2. Why the layer matters, and the mechanism.**

The label-free identity diagnostic on MuSiQue spans:

| Span vector | Median cosine to same-key neighbours | 90th percentile cosine to different-key neighbours |
|---|---:|---:|
| iso | 1.00 | 0.85 |
| layer 1 | 0.93 | 0.73 |
| layer 3 | 0.88 | 0.73 |
| layer 6 | 0.88 | 0.75 |
| layer 12 | **0.71** | **0.86** |

- At the last layer, the one that pooling exposes, a span is closer to other entities in similar contexts than to the same entity elsewhere.
- Entity identity survives in the mid-layer token states of the encoder pass the unit already gets. The pooled unit vector washes it out.
- So the latent relation must be read from the mid layers, or the last layer must be de-contextualized. The residual-plus-whitening fix recovers 74% of the gain.

**3. Where the latent or explicit relation does nothing, or hurts.**

- **ICICI and Loong:** every operator, explicit or latent, gives +0/−0. Fit selection picks a setting that changes no task.
- **Dolphin Alex** (91 test tasks):
  - v4, deduplicated to 245 groups: explicit key goes 33→29 complete@20 and latent ctx3@0.7 also goes 33→29 (both −4), with key-shuf flat.
  - v3: key −3, ctx3@0.7 −4.
- The relation is a multi-hop bridge operator. On direct-lookup persona tasks it is a mild negative.

**4. Low-rank vector operators are still dead, now with per-hop errors and controls in every space.**

- **Raw-space bug fixed.** Raw-space runs now execute too (the old gate skipped them).
- **No gain.** Across 4 panels × 2 encoders, closed-form L at rank 16/64/d, the PCA restrictions and 3 random-orthonormal seeds never beat T off by more than noise:
  - MuSiQue bge-small: L range 0.637–0.644 against T off 0.644, and random 0.644.
  - Dolphin: 0.41–0.49 against 0.45; random 0.41–0.45.
- **Per-hop fit error** of the full-rank L is 0.61–0.97. Error grows with hop for key graphs (MuSiQue bge-small: 0.65/0.61/0.64; ICICI: 0.82/0.90/0.95).
- **Compressed store (T off)** loses recall at both ranks:
  - rank 16: PCA 0.30 and random 0.10, against full 0.644 (MuSiQue bge-small);
  - rank 64: PCA 0.57 and random 0.41.
  - PCA beats random almost everywhere. The exceptions are the whitened ICICI spaces, where PCA is degenerate: bge-small center ICICI at rank 64 gives PCA 0.167 against random 0.213, and nomic whitened ICICI gives 0.0.

**5. P3 now really skips, and sound skipping does not pay.**

- **Soundness.** Best-first branch and bound with a sparse propagated term and no full scan has 0 unsound tasks in every configuration: 4 panels × 2 encoders × 3 leaf sizes × 3 targets, on v3 and on v4.
- **Skip fraction.** At the fit-calibrated 100% target, the largest sound skip is 28% (v4 ICICI, rank-32 subspace bound, 16-unit leaves). That configuration costs **2.85×** the flops of a full scan, because the bound evaluations cost more than the dot products they save.
- **Flops.** No sound configuration saves meaningful flops: the minimum flop fraction is 0.97 (ICICI). MuSiQue and Dolphin skip 0–13% and 0–0.2% at 1.03–3.2× the flops.
- **Centroid heuristic.** It skips 12–97%, but is not sound and loses recall:
  - nomic Loong: 0.60 against 1.00;
  - bge-small MuSiQue, 256-unit leaves: 0.69.
- **Fit margins do not transfer.** With only 8 MuSiQue fit tasks, the "100%" fit margin keeps 82.5% of test groups (bge-small), not 100%.

**6. P4 miss anatomy, with bound caches and the source-grouped split.**

- **Inputs.** The ops-native panels were re-checked with `bind`: a CPU re-encode of 32 rows per array gives minimum cosine 1.000 between cached rows and their inputs, against 0.39–0.65 for row-shifted controls. The arrays are aligned.

At 20 plain reads (bge-small, test split):

| Corpus | Missed groups | N_any (oracle need text finds it in top-20; diagnostic upper bound) | C1: in the 1-hop graph neighbourhood of the 20 reads | 1-hop neighbourhood as a share of the corpus |
|---|---:|---:|---:|---:|
| musique-dev500 | 249 | 239 (96%) | 179 (72%) | 6.7% |
| dolphin-alex | 63 | 53 (84%) | 45 (71%) | 5.0% |
| dolphin-morgan | 62 | 49 (79%) | 28 (45%) | 7.0% |
| dolphin-riley | 84 | 48 (57%) | 47 (56%) | 4.5% |

- **The 2-hop "C" bucket is still vacuous:** it reaches 42–62% of the corpus.
- **The 1-hop neighbourhood is enriched about 10×,** yet reading it costs about 210–290 extra units.
- **Post-hoc P4x, matched budget.** Expanding to it finds no more than the next m plain-ranked units:
  - MuSiQue: 26 against 27 (bge-small), 39 against 31 (nomic).
  - The exception is Dolphin bge-small, where the top-100 of the expansion by score finds 65 against 42 for plain ranks 21–120 (post-hoc, one panel).
- **Orderings.** Residual-projection and MMR orderings are worse than plain ranking on every panel. The residual-norm stopping arm stays stopped.

**7. P6.** The covariance update and the real downdate (sufficient statistics, O(batch·d²)) were checked on 192,065 real ICICI bge-small vectors. Relative error against a from-scratch covariance is 7.6e-9 for both (`results/a8_p6/p6_cov_correctness_only.txt`). The timing run is **not done**: it waits on the shared CPU lock, which refuses while GPU jobs run (log `logs/a8_p6.log`). It will write to `results/a8_p6/`.

## What was repaired (review item → change)

| Review item | Fix |
|---|---|
| agy `ops_probe.py:660/688/701`: the raw-metric skip of compressed_store and lowrank | Already fixed by amendment 7. Now raw is also iterated once rather than twice, and the low-rank/PCA/random controls run in every selected space. |
| agy `:885`: `assign` is not remapped before indexing `cs` | P3 uses a compact unit→region map (`reg_of`) for both bounds and the centroid heuristic. |
| agy `:1125/:1156`: the `* 0` full matmul and the missing C3 downdate | P6 uses running sums for the update and the downdate, and reports `cov_downdate_rel_err`. kNN insert repairs reverse-neighbour lists and reports exactness. Removal reports the lists that touch tombstoned units. |
| codex blocker 4: cache binding | D2 panels pick the cache whose `input_ids` (ordered unit texts and questions) match, and check the array sha256, the model identity and the row counts. ops-native caches need a `bind` receipt (input digests, array digests, model snapshot revision, encode settings and the spot re-encode); `load_enc` refuses without one. |
| codex blocker 4: the `fit or test` fallback | Removed. A panel with no fit tasks is recorded as skipped. |
| codex blocker 4: grouped split | The split is now source-grouped: tasks sharing a gold document form one component. Gold documents on both sides = 0 on every panel. MuSiQue keeps the panel's `notes.fit` (8 tasks; 0 leakage). |
| codex blocker 5: P3 filters rather than skips | Rewritten as best-first branch and bound with sparse propagation. The exact scan is used only as ground truth. |
| codex blocker 5: per-rank and per-hop fit error | Each variant reports its own `rel_fit_error` and `rel_fit_error_per_hop` (k=1..3). |
| agy `:586`: `id(ZM)` as the graph cache key | Keyed by metric tag. |
| sentinel item 10: the residual-norm stopping arm | Stays stopped. |
| sentinel item 11: random/PCA controls and the D2 panels | Present. All four D2 panels are scored from the shared cache, on v3 and on v4. |

**D2-v4.**
- The fix_round1 panels were scored with no re-encode.
- MuSiQue and Loong v4 are byte-identical in units and questions, and their results equal v3.
- Dolphin v4 deduplicates groups (393→245).
- ICICI v4 shuffles document order. It binds to the v3 vectors by unit id, with a per-unit identical-text check, and was verified row for row (amendment 9).

## Limits

- **The latent span proposer is still the surface regex `KEY_RE`** (capitalised words and numbers). The relation is latent, but *where* entities are comes from a text rule at ingest. The span-free or learned-span version (for example the GLiNER native-span seam on issue #6) is untested.
- **Selection noise.** MuSiQue has only 8 fit tasks, so θ, β and decay selection is noisy. The table reports fit-selected values with ties, plus all settings in the JSON. On fit, the last-layer family selects its worse θ.
- **MuSiQue labels are hop-answer literal proxies.** They are not assertion-level adjudication (codex blocker 1 still applies).
- **One encoder for the latent arm.** Spans were built for bge-small only. The nomic latent arm is not run; nomic explicit key on MuSiQue raw gives 0.738→0.812, +15/−3.
- **nomic's fit picked `center` on MuSiQue,** and that suppresses the key gain in that space.
- **P3 and P4x are CPU Python.** Flop counts are the cost measure; no wall-clock claim. P4x is post-hoc.
- **N_any uses oracle need texts.** It is an upper bound, never a task-time score.
- **P6 timing is pending** on the CPU lock.
  - **Ignore `p6_icici_bge-small.json`.** A stale pre-amendment P6 process (PID 21612, from this task's earlier attempt) got the lock at 04:46 local and wrote it with the old code: the `* 0` full product and no covariance downdate. The file now sits in `results/receipts_pre_amend8_20261201T0750Z/`.
  - **The fixed timing run was stopped while still waiting for the lock.** The coordinator put the binding comparison ahead of P6. Rerun it with `OPS_RES=results/a8_p6 python ops_probe.py p6 --encoders bge-small`; ICICI is bound, so it will run.
  - **The first fixed attempt refused to run** because the ops-native ICICI cache had no binding receipt; this is the new guard working as intended. ICICI is now bound (`results/binding_icici_bge-small.json`: spot re-encode min cosine 0.99999, shifted control 0.52–0.64).
  - **The fixed run** (`logs/a8_p6_retry.log`) is waiting on the lock again and writes to `results/a8_p6/`.
- **Freeze impact on extract_decide.** `ops_probe.py` changed (sha `b9fa8d64…`). `kmeans` and `region_bounds` are byte-identical, but `extract_decide/FREEZE_P8.json` still pins an old file hash.

## Predictions (amendment 8) against outcomes

| Prediction | Outcome |
|---|---|
| iso@0.999 = key | Held exactly. |
| iso@0.9–0.95 within 0.03 of key | Held: 0.800 and 0.806 against 0.812. |
| ctx1/3/6 keep ≥ 2/3 of the gain | Held for ctx3 and ctx6 (93–96%). ctx1 kept 70% at its best fit-tie, and 37% at the other tie. |
| ctx12 keeps < 1/3 | **Wrong at θ=0.7** (63%). Held at the fit-selected θ=0.8 (7%). |
| shuffles within +0.02 of off | Held. |
| ICICI/Loong no gain | Held. |
| P3: 0 unsound and skip < 25% at 100% | 0 unsound held. Skip < 25% held except v4 ICICI (28%, at 2.85× flops). |
| cov rel err < 1e-6 | Held: 7.6e-9. |

## Next step

**Routed by the coordinator** (sentinel 0946Z item 4, `SENTINEL_0946_FIXES.md`), ahead of P6:
- Run the **binding comparison** from the peer derivation `RELATION_BINDING_BEFORE_PROPAGATION.md`: directed endpoint compatibility against the canonical-key join, with role swaps and restoration, including the same-unit counterexample.
- Queue nothing on the GPU ahead of the re-frozen reader S0.

This task did not run the binding comparison; it is open for the next ops owner.

*Amendment 10:* the next sentence originally read "the latent relation works when it is read from mid-layer span states". It should now read "the exact-key join survives in mid-layer span states, and latent links beyond identity hurt (55 against 59/80)." Any successor relation must beat the **same-key-only join** row, not just T off. It also needs a fit-selected rerun of that row. Two things should be tested next:
- a span-free latent relation, for example tokens selected by latent rarity, or GLiNER spans in place of `KEY_RE`;
- reading the relation inside the reader rather than as a ranking propagator.

Sound geometric skipping should be dropped from the design: it is sound but it never saves compute in 384–768 dimensions.

## Files

- `ops_probe.py` (sha `b9fa8d64e31ecceee92331fd3b7c2314f10f9846d31894cebbfdde5a9f3a0ede`): new subcommands `bind` and `spans`.
- `FREEZE.json`: amendments 8 and 9.
- Results:
  - `results/p2_*`, `p3_*`, `p4_*` and `p4x_*` for `v3-*`, `v4-*` and the ops-native corpora;
  - `results/paired_a8_*` (task-level exact sign tests);
  - `results/binding_*`;
  - `results/a8_p6/`.
- Paired-analysis script: `C:/Users/devan/lsr_atlas_data/ops/_paired_a8.py`, with its sha recorded in each output.
- Span caches: `C:/Users/devan/lsr_atlas_data/ops/spans/`.
- Logs: `logs/a8_*` and `logs/a9_*`.
