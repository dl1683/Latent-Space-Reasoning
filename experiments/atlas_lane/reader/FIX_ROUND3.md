# Atlas Reader fix round 3: redesign of the SGD plan

**What changed.** All three round-2 reviews rejected the four-arm WSP-vs-random SGD plan. Round 3 replaces it with the staged identity-repair experiment they converged on: Opus §(b), Antigravity §3.2, and the projector-only recovery arm in Codex §(b).

- **Stage A:** one joint arm, label-free InfoNCE identity alignment, with a Layer-0 projector and no L14 residual.
- **Stage B:** a matched independent arm, run only if Stage A passes K1.

The total bound is ≤ 1 GPU-h, including the zero-SGD encode and both evaluations. The frozen protocol is [R3_PROTOCOL.md](R3_PROTOCOL.md).

**Status:**

- **Training run:** none. No optimizer step, 0 GPU-s charged to the training ledger.
- **CPU tests:** 14/14 round-3 tests pass (`test_round3.py`), and the 10 round-2 tests still pass.
- **Zero-SGD preparation:** the full chain ran: data, encode, atlas, init, study freeze, and a no-update GPU qualification.
- **Draft Stage A manifest:** passes the shape that the budget verifier checks.
- **Round-3 GPU use so far:** **340.6 s active** of the 3,600 s cap (encode 295.0 s, qualification 45.6 s).

**v1 → v2.** The v1 chain stopped at its own frozen structure gate (36.1% < 50%) before any model touched SMOKE. The reference was mis-specified: in-domain SMOKE MuSiQue is 36.6% by identical code. [R3_AMENDMENT_1.md](R3_AMENDMENT_1.md) records this failure and the four-item v2 amendment. No kill bar changed.

| Freeze | SHA-256 | State |
|---|---|---|
| `R3_PROTOCOL_FREEZE_v1.json` | `daa331dcb9f5cac952d1680b164cf7be4fe8e4e09f6a56f4b83b1c48c97b63ad` | superseded (historical; the gate fired) |
| `R3_DATA_FREEZE_v1.json` | `e096712a8daa01962e97cac5bbad7f38aaf945c0e5bc0dad4c45c0194644a8df` | superseded |
| `R3_PROTOCOL_FREEZE_v2.json` (protocol + amendment + all r3 code + WSP/S1 receipts) | `5414f6849169f606f87a99f2c5641bd8a304a95183ef56bf6fc9d5b723ac5c14` | **live** |
| `R3_DATA_FREEZE_v2.json` (split + audit, re-verified, parent: protocol v2) | `3a071f69a14a7e87a65823bd62a89379df1d07148e1931c88cbd5e514af1a983` | **live** |
| `R3_STUDY_FREEZE_v2.json` (split, atlas, vectors, targets, init, receipts, schedule) | `aab746f6cb79b06f2cb7a87d5a916ae9b29bfe040d9eed6230c9e2c88319ee7f` | **live**, the input to `r3_train.py` |

Round-2 files are byte-frozen by the S0/S1/WSP manifests and were not edited. Round 3 lives in new files:

| File | Role |
|---|---|
| `r3_model.py` | projector, ordered codes, slot states, InfoNCE, identification, in-frame fidelity, canary |
| `r3_data.py` | SMOKE-procedure split, all-match screening, rebuild-on-verify, K-means atlas, structure stats |
| `r3_train.py` | queue-reserved trainer (Stage A/B) |
| `r3_run.py` | the canonical runner for every zero-SGD stage, plus launch manifest and decision |
| `test_round3.py` | CPU tests |

The retired entry points `train.py` and `r2_cohort.py` now exit with "superseded by round 3" (`train.py:4`, `r2_cohort.py:4`).

## 1. Blocker map

The IDs are the reviewers' own: Opus NB/N, Codex R2-n, Antigravity B/NB.

| Blocker | Disposition | Where |
|---|---|---|
| **Plan:** four-arm WSP-vs-random SGD is the wrong experiment (all three reviews) | **Replaced.** Stage A identity arm, Stage B matched independent arm, kill bars K1–K3 frozen in advance. | `R3_PROTOCOL.md` §3–5 |
| **agy B1:** norm-2432 L14 residual; Adam can move it ≤1.4%; BF16 frontier drift | **Removed by construction.** One Layer-0 affine; the soft token passes through ModernBERT's embedding LayerNorm. No `mid` tensor exists. Per-tensor learning rate = 0.01 × reference RMS, so both tensors can move. | `r3_model.py:29-48`, `:72-86`; `r3_train.py:175-182` |
| **agy B1:** WSP biases copied into random arms | **Moot.** There are no random arms. The WSP initialization is an intercept-free ridge with zero bias, fitted on 8,192 rows (≥ 4·1,536; the round-2 fit was 512 rows for 768 dimensions). | `r3_model.py:58-69`, `r3_run.py:214-243` |
| **Codex §(b):** the symmetric `normalize(0.5c+0.5w)` code can erase distinctions | **Fixed.** The code is now the ordered `[centroid, witness]` ∈ R^1536. A test asserts that swapping the roles changes the code. | `r3_model.py:51-55`; `test_round3.py` `test_codes_are_ordered…` |
| **opus NB-5, agy B2, codex R2-5:** TRAIN regions are Voronoi paragraph seeds; positives are trivially witnesses | **Fixed.** TRAIN/DEV use the SMOKE unitizer and 16 units/region at exactly 314/336/1,275, clustered with `smoke.build_one`'s exact K-means call. The structure gate requires ≥ 50% of TRAIN positive regions to have a non-positive witness before any training. | `r3_data.py:43-45`, `:140-156`, `:348-387`; `r3_run.py:164-211` (v2 gate: `R3_AMENDMENT_1.md`) |
| **opus N2, agy B2:** 50 usable tasks against the 60 floor | **Fixed.** Stage A is label-free, so the queries need no adjudication. The K2 closed-form head uses official-support regions: 809 head-eligible TRAIN tasks (98/113/598 by scale). Mixed regions are unknown and excluded (codex R2-5). | `r3_data.py:247-249`; `r3_run.py:344-375` |
| **codex R2-3, agy B6, opus NB-3:** `NearIndex.match` returns the first hit only; verify does not rebuild the near audit | **Fixed.** `AllNearIndex.matches` returns every exact or ≥ 0.8 candidate and `other_owner` checks every owner. This covers paragraphs, ≥ 8-word fragments, title families and prompts. `verify()` rebuilds all four indexes from the output, rebinds every paragraph to its official row and index, and rechecks the evaluation and prior-split screens. The round-2 reproducer is a test. | `r3_data.py:47-77`, `:275-345`; `test_round3.py` `test_cross_owner…` |
| **codex R2-3:** fresh DEV is a candidate from previously inspected data | **Fixed.** DEV excludes all round-2 fitted, inspected and legacy units, prompts and task families. DEV is used only for label-free identity selection, so no adjudication is needed. | `r3_data.py:84-96`, `:111-124` |
| **opus NB-1, codex R2-1, agy B3:** freeze commands raise FileNotFoundError; `wsp_round2.unit_order` NameError | **Fixed and retired.** The r3 freezes write new versioned outputs through `c.freeze` (exclusive create). Two of them have already run (hashes above). No r3 code imports `wsp_round2`, and `r2_cohort.py` refuses to run. | `r3_run.py:36-39`, `:78-88` |
| **codex R2-2, agy B7.1, opus N7:** custody holes, including the closure that omits imports, the cohort that omits the dev bank, and association by string | **Fixed.** One recursive chain: protocol → data → study. The study pins the split, atlas, vectors, targets, init, the three stage receipts and the schedule hash. The protocol pins all r3 code plus every imported round-2 module. Checkpoints bind arm, study hash, backbone hash and schedule hash. | `r3_run.py:58-60`, `:251-267`; `r3_train.py:278-286` |
| **agy B7.2:** Windows resume-path key | **Removed.** Resume takes `--resume PATH --resume-sha HEX`, both bound in that attempt's manifest argv, and is checked against arm, study, backbone and schedule. A CPU test proves an interrupted-and-resumed run equals the uninterrupted one bit for bit. | `r3_train.py:274-286`; `test_round3.py` `test_update…resume_is_exact` |
| **opus N1, codex R2-8, agy B7.3:** the feasibility deadline can fall past the reservation | **Fixed.** `feasibility = min(end, queue_start + 360)`, and the start must lie inside the reservation. Tested with a 200 s reservation, the round-2 failure case. | `r3_train.py:54-59`; `test_round3.py` `test_deadline…` |
| **agy B7.4:** the canary runs with autograd and is truncated to 256 slots | **Fixed.** `canary` is `@torch.no_grad()` and runs on the full atlas. | `r3_model.py:213-255`; `r3_train.py:300-303` |
| **Codex R2-8, opus value:** budget enforcement; full-scale backward and VRAM unmeasured | **Fixed and measured.** `launch-manifest` refuses any launch whose spent active GPU (summed from the queue's own receipts) plus the projected cost exceeds 3,600 s (`r3_run.py:280-298`). The no-update qualification measured full-scale backward at 1,275 regions in both scopes, with 2.3 GB peak (§4). | `r3_run.py:280-298`; `r3_qualify.py` |
| **agy B7.5, codex R2-8:** hardcoded `c.EPOCH`; launch adapter unqualified | **Fixed.** The batch epoch is bound in the reviewed manifest and must equal the live authorised header of the claimed queue line. The manifest built by `build_spec` passes the real `training_budget._run_manifest` in a temporary-repo CPU fixture, which also covers the exact `list2cmdline` command match. | `r3_train.py:88-97`; `r3_run.py:270-334`; `test_round3.py` `test_manifest_passes…` |
| **opus N4, agy NB2:** NaN passes the canary comparisons | **Fixed.** `finite()` and `isfinite` checks cover every canary statistic, the loss, the gradients, the parameters after each step, the dev metric and the identity targets. | `r3_model.py:103`, `:190`, `:209-210`, `:249-252`; `r3_train.py:192`, `:202`, `:218` |
| **opus NB-4, codex R2-4, agy B5:** the partner statistic ranks with global z, so it moves under a zero-logit edit | **Fixed (diagnostic).** It reports the raw focal logit deltas, and the rank with all non-focal logits and z statistics frozen at the clean pass. A test shows a zero focal delta gives identical ranks. It is a diagnostic, not a gate, because no adjudicated dependency pairs exist. | `r3_run.py:491-525`; `test_round3.py` `test_partner…` |
| **opus NB-2, codex R2-7, agy B4:** SGD gates never require beating flat retrieval, so 31/72 could promote | **Fixed.** K2 requires ≥ 41/72 and ≥ best of all eight S1 controls + 3, plus: no family more than 1 below flat dense, zero authority losses against flat dense, zero-overlap ≥ flat dense, equal-token ≥ max(25, best control), and joint ≥ trained independent + 2. A test checks that 31/72 fails. | `r3_run.py:52-55`, `:541-562`; `test_round3.py` `test_k1_bar…` |
| **agy B4.3:** a four-arm mean-loss checkpoint selector | **Fixed.** Per-arm selection on fresh DEV identification, steps {0, 32, 64, 96, 128}, earliest tie. Step 0 can win. | `r3_train.py:225-227` |
| **codex R2-6:** BF16 failed the frontier | **Predeclared fallback.** BF16 and FP32 top-100 overlap is checked per corpus at evaluation. Below 95, the whole SMOKE read uses FP32 with the head refit on FP32 features, and the cost is reported. Without the L14 residual the original cause (165-magnitude residuals) is gone, but this is still measured, not assumed. | `r3_run.py:440-466` |
| **opus N6, agy NB5:** `os._exit` strands exclusive artifacts without a receipt | **Fixed.** The watchdog writes a failure stub before exiting. Artifacts and receipts are published by atomic rename, and the trainer rewrites `result.json` atomically after every checkpoint. | `r3_run.py:62-74`; `r3_train.py:107-125` |
| **opus N3:** raw cosine is dominated by anisotropy | **Fixed.** The objective and the top-1 metric use centred cosine. The raw true-versus-wrong metric is kept exactly as frozen, for comparability with the round-2 58/96 result. | `r3_model.py:89-131` |
| **opus N5:** `SLOTS_AT_SMOKE` 386 typo | **Not edited.** `r2_contract.py` is pinned by the round-2 manifests. Round 3 uses `round2_data.WORLD_SLOTS = (314, 336, 1275)` and asserts the K-means count against it. | `r3_data.py:37`, `:357-358` |
| **opus N8, agy B4.4:** α = 0.05 caps every reader | **Kept frozen** as a protocol constant, not tuned on SMOKE. The oracle-region ceiling at α = 0.05 (agy: 54/72) is still unreceipted and is listed as open. | `score_round2.py:25` |
| **agy NB1:** Dolphin standing-rule fact 299 dropped | **Open, out of scope.** The K2 SMOKE labels are frozen. Codex disputed whether fact 299 is in scope for alex/057. | — |
| **agy NB7:** no end-to-end harness | **Out of scope** for the identity test. Tracked by the D3 design. | — |

## 2. Why identity first, and what each outcome means

- **The bridge result.** The round-2 bridge `normalize(0.5c+0.5w) → carrier + L14 residual → one soft token` lost witness identity on 58 of 96 regions, 24 of 32 on ICICI.
- **Two causes compete:** a bad fit (an optimization deficit) or too little identity in one soft token among hundreds (a representation ceiling).
- **Stage A separates them cheaply.** It trains only the projector, on the objective that measures identity, on atlases shaped like SMOKE. It is judged on the frozen 96 regions.
- **K1 pass:** identity was an optimization deficit. Only then does SMOKE task value (K2) mean anything.
- **K1 fail:** under the best-specified repair, one code at Layer 0 into frozen Laya cannot keep identity. Close that reader. The two next options, multi-slot region codes and hop-conditioned reading, attack the ceiling directly.

**Confounds named in advance:**

- **Objective mismatch.** The training target is the standalone text state, while K1's raw metric uses the in-frame text target. K1 passes only if the repair transfers across that change. The centred top-1 uses standalone targets.
- **Domain transfer.** TRAIN is MuSiQue-only. Dolphin and ICICI are out of domain for the projector, and the per-corpus bar (≥ 23/32) makes any such failure visible.
- **K2 head.** Official support flags are weaker than adjudicated spans. They train the head only and never grade.

## 3. Data (built and verified)

| World | Regions | Units | Paragraphs | Queries | Head-eligible | Median words/unit |
|---|---:|---:|---:|---:|---:|---:|
| r3-dev-0 | 314 | 5,014 | 1,387 | 94 | 88 | 20 |
| r3-dev-1 | 336 | 5,370 | 1,487 | 110 | 105 | 20 |
| r3-dev-2 | 1,275 | 20,389 | 6,123 | 529 | 516 | 19 |
| r3-train-0 | 314 | 5,015 | 1,553 | 100 | 98 | 18 |
| r3-train-1 | 336 | 5,364 | 1,618 | 115 | 113 | 18 |
| r3-train-2 | 1,275 | 20,385 | 6,251 | 623 | 598 | 18 |

**How this compares with SMOKE.** The SMOKE MuSiQue panel has 5,374 units, 336 regions and a median of 19 words per unit. Round-2 TRAIN had about 3 whole paragraphs per region (58–61 words).

**Verification.** The `verify()` rebuild found **0** cross-world paragraph, fragment, title or prompt near-duplicates. Every paragraph rebound to its official row.

**Exclusions** (passages / prompts):

| World | Passages | Prompts |
|---|---:|---:|
| dev-2 | 45,244 | 4,726 |
| train-2 | 7,051 | 915 |

The large DEV counts are the prior-split and cross-world screens working.

**First build attempt.** It was stopped by the verifier: repeated sentences inside one paragraph, such as "Gen.", escaped de-duplication. The fix is `r3_data.py:140-156`. The failed outputs are kept in `lsr_atlas_data/reader/round3/failed_attempt1/`.

**Paths.** Split: `C:/Users/devan/lsr_atlas_data/reader/round3/r3_split.json`. Audit: `r3_split_audit.json`. Log: `prepare.log`.

## 4. Zero-SGD preparation, measured

All jobs ran on main under `aof (2026-11-30)`, with zero training tokens.

| Stage | Result | Receipt (`lsr_atlas_data/reader/round3/`) |
|---|---|---|
| Encode: Nomic units and queries, Laya identity targets, lexical init targets | Passed. 562.8 s wall, **295.0 s active**, 267.8 s thermal pause, 2.67 GB peak. Vectors `7758e0e1…`, targets `6d811082…` | `r3-encode-e096712a….json`, rebound to v2 as `r3-encode-3a071f69….json` |
| Atlas v1 | **Failed the frozen gate** (0.361 < 0.50). Kept as the record. | `r3-atlas-7758e0e1….json` |
| Atlas v2 | Byte-identical arrays (`22e9f4ab…`, so K-means is deterministic). Gate 0.361 ≥ 0.316 (SMOKE MuSiQue 0.366 − 0.05): **pass** | `r3-atlas-3a071f69….json` |
| Init (closed form, CPU) | 8,192 rows. R² 0.404. Output RMS 0.0235 against a mean-embedding target of 0.0267 (token RMS 0.066). Zero bias. | `r3-init-22e9f4ab….json` |
| No-update qualification (`r3_qualify.py`, GPU, no optimizer) | 45.6 s active. Full 1,275-region canary passes: perm 0.0, independent isolation 0.0, remote 3.13, derangement 17.8, 28/28 layers. **Joint forward + backward 0.36 s, independent 3.28 s, peak reserved 2.3 GB.** Gradients finite and nonzero on both tensors. Parameters and backbone byte-unchanged. | `r3-qualify-aab746f6cb79b06f.json` |
| Draft Stage A manifest | Target exposure 134,365 positions. Closure: trainer 9, data 8, eval 2, export 1 files. Epoch `aof (2026-11-30)`. Not queued. | `DRAFT-atlas-r3-joint-1.manifest.json` (sha `4224eee3…`) |

**K3 projection.** Eight joint updates take about 3 s; eight independent updates take about 26 s, plus about 20 s of loading. Both fit far inside 360 s.

**Risk, stated now.** The full independent arm (Stage B) is about 128 × 3.3 s plus DEV checks, roughly 550 s active. With the observed ~50% thermal pause, its wall time could exceed the 900 s reservation. If Stage B is reached and K3 stops it, the fix is a new protocol version with a larger Stage B reservation. The cap is not raised in advance.

**Baseline fact for interpreting K1.** At the WSP initialization, on one 1,275-region TRAIN atlas, centred identification among *all* 1,275 regions is 0.8% (chance is 0.08%), with a median margin of −0.20. The joint InfoNCE loss is 8.09, above ln 1275 = 7.15. So the closed-form bridge starts with almost no in-atlas identity. Stage A has to create identity, not merely sharpen it. K1's 32-candidate top-1 bar (≥ 48/96) is the frozen test.

## 5. Late chunking (P10) after the identity test, as a separate step

**What P10 found.** Nomic late chunking lifted SMOKE from 38 to **42/72** complete and zero-overlap needs from 6 to **18/24** at U = 100, with ICICI authority rising from 4 to 11 of 16 ([REPORT](../probes/envelope/REPORT.md)). It lost at U = 20 and at 2,048 tokens.

**Why it is not in the identity test.** It changes the numeric inputs, the witness ranks and the flat dense control together. Inside Stage A, any K1 or K2 change could then be the bank, not the bridge. Round 3 therefore stays on the isolated Nomic bank that SMOKE, S1 and the round-2 receipts use.

**Proposal, run only after the K1 decision:**

1. **If K1 passes,** re-score with late-chunked units, swapping one factor at a time with the trained projector frozen:
   - (a) Late-chunked vectors as the witness and centroid inputs only. This tests whether the bridge carries context it was not trained on, against the late-chunked flat dense control (42/72), which becomes the new bar to beat by 3.
   - (b) A fresh Stage A arm on a late-chunked TRAIN bank. This needs a new protocol version and its own ≤ 900 s reservation.
2. **If K1 fails,** late chunking moves to the multi-slot or hop-conditioned successors as their default observation bank.

In both cases, the units are bound to one generation and source pin, following the peer revision backbone (`9d42a99c`), so an edited source invalidates its late-chunked rows.

## 6. Open, not blocking the identity test

- The oracle-region ceiling at α = 0.05 is unreceipted (agy reports 54/72).
- No adjudicated dependency pairs exist, so the partner intervention is a diagnostic only.
- Answer quality and revision are untested.
- The coordinator must write the plan decision and review files that the budget gate requires before any launch. `r3_run.py launch-manifest` prints the exact queue line.

## 7. Peer and board inputs

- **Issue #6 (latest):** the peer agrees on V1 as routing control and V0 as revision control. It warns that the first end-to-end relation task should not depend on WSP, and gives no training approval. Round 3 respects this: it is a bounded design probe with a hard close.
- **Peer RFC diagnostic** (`9addd02a`): "withdrawal must not reinstate a superseded policy" is relevant to the P10 follow-up in §5.
- **Curated board `42f4aec6`:** it has no reader-specific entries. Searches for "soft token", "InfoNCE" and "projector" returned nothing relevant. The entries e210 and e217 that Opus cites record closed-form bridge failures in which fidelity survives in a linear map but utility does not. That is exactly the gap K1 → K2 separates.
