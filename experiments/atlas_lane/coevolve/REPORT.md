# WSP co-evolution SMOKE result

**Failed the complete-evidence checkpoint.** At 100 unique opens the local WSP map completed 37/72 evidence sets versus 38/72 for flat dense. At 2,048 delivered tokens it completed 20/72 versus 24/72 for RRF. At 100 opens, it tied the best flat result on zero-overlap evidence (6 hits) and ICICI authority evidence (4 hits). It added one obligation missed by all four flat controls and missed 16 reached by their union. The first failed checkpoint stopped progression to harness answer grading and joint training.

| Arm | 20 opens | 50 opens | 100 opens | 250 opens | 500 opens | 2,048 tokens |
|---|---:|---:|---:|---:|---:|---:|
| Flat Nomic dense | 28 | 30 | 38 | 40 | 45 | 21 |
| BM25 | 23 | 27 | 33 | 36 | 36 | 21 |
| Dense/BM25 interleaved union | 26 | 32 | 33 | 43 | 46 | 23 |
| Dense/BM25 RRF | 25 | 32 | 37 | 43 | 47 | 24 |
| Plain adjacency in the same reader | 25 | 29 | 37 | 40 | 41 | 21 |
| Wrong-document latent binding | 25 | 30 | 38 | 41 | 44 | 20 |
| Local WSP | 25 | 29 | 37 | 40 | 41 | 20 |

Complete means that every evidence obligation was satisfied by one exact adjudicated alternative set. The same 72 tasks had 182 obligations, including 10 unresolved obligations retained in the denominator. BM25, dense, interleaved union and RRF are separate controls. Against flat dense at 100 opens, WSP had 1 win, 69 ties and 2 losses. Its corpus counts were 19/24 Dolphin, 11/24 MuSiQue and 7/24 ICICI, versus 19, 13 and 6 for dense. The ICICI gain does not offset lost MuSiQue completions. Wrong-document binding matched or exceeded WSP on every complete-set cap. The tested neighbor relation and masked reconstruction objective failed to deliver a useful binding effect on this panel.

The WSP map changed a median of 1, 30.5 and 23.5 of the top 100 admissions in Dolphin, MuSiQue and ICICI. At the 2,048-token frontier, it also found one obligation missed by all flat arms and missed 28 reached by their union. Admission is active, but most reshuffling did not expand the evidence frontier. All 72 maps returned corpus candidate terms and the fixed authority abstention. Term precision, authority calibration and answer quality were unscored.

## Cost and provenance

- Fit from local Nomic coordinates of 12,120 Loong paper spans across 24 source objects. Used 4,096 masked relevance contrasts. Fit took 5.61 s of a 117.25 s run. RAM in use at admission was 28.66 GB and the process peaked at 1.38 GB working set. Zero GPU seconds, optimizer updates and SGD tokens for this run. Existing cached donor encodings have prior construction cost.
- Numeric state size was 30,787,584 / 33,017,856 / 125,282,304 bytes on Dolphin / MuSiQue / ICICI before term registry, source, indexes and reader weights. Cached-query map medians were 4.76 / 3.98 / 14.90 ms. These timings exclude query encoding and source verification and were collected on four CPU threads while GPU work was allowed to coexist.
- The fit/eval screen found zero exact source and origin digest matches, case-folded whitespace prompt and long-unit matches, and shared 12-word windows for each of the three families. It cannot rule out semantic overlap or pretraining exposure. SMOKE has been inspected by the lane before.
- Git input base 896ea83a3b310ad795abe9f81e11c6bd727059f5. Read issue #6 and peer commits 809409ce, afda11d3 and 1a1f39e4. The scored input manifest was frozen before running and verified again before publishing. Only the third freeze was scored. The earlier draft and exclusive lock attempt are retained in the external coevolve folder.

| Artifact | SHA-256 |
|---|---|
| [Scored freeze](FREEZE.json) | 0f3d52c7068ab2d41bb9f1b603c1a95b8ed22c139d9a6941b8c5c52d5b368f06 |
| Per-task receipt, external smoke file | ab7a34223c8b19d06b2c2ac523a9825702c0cdd400ba292ad3ab3b9397e71cd7 |
| External WSP weights | 45bccea792b1b2d2a05b74c182346744f7420ad7903d74d11755743dd4ef6ea0 |

The output files live in C:/Users/devan/lsr_atlas_data/coevolve as smoke-<freeze SHA-256>.json and wsp-<freeze SHA-256>.npz. The receipt records per-task ranks, evidence costs, maps and outcomes. The runner refuses to overwrite this receipt. Reproduce from W with the same pinned inputs and redirect the output directory:

```powershell
$py = 'C:/Users/devan/Projects/AI Moonshots/moonshot-sutra/astra/tools/venv_triton/Scripts/python.exe'
& $py -c "from pathlib import Path; from experiments.atlas_lane.coevolve import run_wsp; run_wsp.DATA = Path('C:/Users/devan/lsr_atlas_data/coevolve/replay-01'); run_wsp.run('0f3d52c7068ab2d41bb9f1b603c1a95b8ed22c139d9a6941b8c5c52d5b368f06')"
```

## Review decision

Send the failed run and implementation for review. The two focused software checks verify NumPy/Torch score parity, a reader-only gradient through the latent projection, and the Atlas pin/open/term path with a deterministic test encoder. They establish no measured advantage from training or serving on a production corpus. Before proposing SGD, qualify a small, family-disjoint slate with exact successor/citation endpoints and matched hard negatives. Use a fixed-focal wrong-endpoint and restoration test, and carry it forward only if the latent reader exposes evidence unreachable with equal-width direct or exact-key routing. This avoids using reviews or GPU budget to rescue an unqualified adjacency objective.

## Amendment 1 (2026-12-01): Root-cause correction from Round 1 adversarial audit (NB2)

This section is appended. Everything above it, including every frozen number and SHA-256 receipt (`0f3d52c7...`), is unchanged.

Independent forensic verification in `reviews/ROUND1_agy.md` (B1, B2, B6, B8) and `reviews/ROUND1_codex.md` (#1, #2) corrected the mechanistic interpretation in lines 15 and 22 above:

1. **Pooled `hits@100` regression:** `local_wsp` fell from `115/182` (`flat_dense`) to `108/182` (`-7`; `plain_adjacency` fell to `105/182`, `wrong_binding` reached `113/182`).
2. **Inverted-sign hard-negative bug (B1):** In `model.py:124-143`, `argmax_{other doc}(units[anchor] @ units.T)` negatives beat same-document adjacent positives on `76.2%–93.8%` of the 4,096 contrasts, causing `fit_within_task_ridge` to learn strictly negative weights on all three rank features (`weights.rank = [-0.03054, -0.07304, -0.20291]`). Omitting `clip(-5, 5)` on isolated single-unit documents (`related == 0`) gave isolated units a `+1.007` boost (`5.09×` surge in MuSiQue top-100: `148 -> 753`), directly causing both MuSiQue losses and allowing `wrong_binding` to beat `local_wsp`.
3. **100% dead channel on Dolphin and identity collapse on ICICI (B6, B8):** On `dolphin_alex`, `5,011/5,011` (`100.0%`) of units are single-unit documents (`state.related == 0` identically, `15.39 MB` of zeros), making `wrong_binding` a no-op there. On `icici_rehearsal`, uncentered neighbor averaging collapsed `state.related` toward the corpus mean (`med cos = 0.8610 > self = 0.6846`, `self > wrong = 66.0% < 80%`), failing `A/reader/FIX_ROUND2.md`'s identity bar.
4. **Successor:** See `DESIGN_V2.md`, `PROTOCOL_V2.md`, `REPORT_V2.md`, and `FIX_ROUND1.md`.
