# D-2 independent scoring audit: query centering is not compression

2026-12-01. Classification: necessary component / mathematical foundation (readout compatibility). Independent public-source CPU diagnostic; no D5 build, no training, no P10 or held evaluator execution.

## Decision

Keep the current V1 centered score as an explicit control. Add a projected-native score for *each* isolated and late bank before concluding that the respective rank-128 maps improve or hurt retrieval. This distinguishes changing the geometry from discarding coordinates. The current score is a legitimate alternative similarity but not purely a low-rank approximation of native dense dot products.

Source review at `3b752bd4e1dc941882e00af3542c64805ef64542`: `experiments/joint_corpus_v1/atlas.py` LowRankCorpusMap.encode subtracts the fit mean for both document and query, CorpusAtlas.route scores codes @ query_code. `atlas_eval.py` lines 108-112 and 130-132 compare those centered scores with raw dot products. P10's score_all uses normalized raw vectors @ query. Thus pairing model and map is necessary, not sufficient, to interpret the D-2 comparison.

Let mu be the source mean, B orthonormal retained PCA columns, z_i = B^T(x_i - mu), P = BB^T. V1 uses

    s_center(i) = z_i^T B^T(q - mu).

The dense score is q^T x_i. The score of the reconstructed source against the original query is

    s_proj(i) = z_i^T B^T q + q^T mu
              = s_center(i) + z_i^T B^T mu + q^T mu.

The final term is constant across rows; the middle term is NOT. Even if B spans the entire original space, centered scores can therefore change the ranking. Projected-native scoring has exact error q^T(I-P)(x_i-mu), is identical to the raw dot product at full dimension (exact arithmetic), and requires no extra persistent row bytes: use B^T q instead of B^T(q-mu). Alternatively add the source bias using the existing codes. A normalized cosine over reconstructed vectors would be a different experiment. Stored fp16 codes introduce quantization error separately.

## Executed diagnostic

Run `OPENBLAS_NUM_THREADS=1 python projection_audit.py`. Python 3.13.5, NumPy 2.3.5, sklearn 1.8.0; 99 installed CPython top-level standard-library module docstrings with at least ten words; 80 nonzero first-line queries, 64 source-fitted TF-IDF coordinates. This is a real public prose corpus used to exercise the score algebra, NOT held semantic questions or a pretrained encoder evaluation. First lines occur in the fit corpus; deliberately no generalization claim. Local script SHA-256: 3f248b0155674ecf01c9776a948febe3b319ccd2829b3ebc4e13cc5901b90abf.

| rank | score | query-centered ranking-score RMSE vs dense | mean top-20 dense-score regret | strict top-1 disagreements /80 |
|---:|---|---:|---:|---:|
| 16 | V1 centered | .075357 | .394232 | 33 |
| 16 | projected native | .061078 | .218095 | 33 |
| 32 | V1 centered | .056375 | .225323 | 20 |
| 32 | projected native | .032030 | .061263 | 17 |
| 64 | V1 centered | .048165 | .170060 | 10 |
| 64 | projected native | 1.65e-16 | 0 | 0 |

All algebra assertions passed at each rank, including full-dimensional dense identity. Regret is the difference between the sum of the best 20 dense scores and the sum of dense scores of the 20 selected rows. Top-1 disagreements use a 1e-10 margin; no credit/penalty for arbitrary tie-breaking. An earlier module-name-only query construction produced only eight nonzero queries and tie-heavy top-k overlap; rejected before reporting. The result diagnoses score geometry, not quality; projected scores can be worse against actual evidence labels even when closer to dense. Do not promote based on dense reconstruction alone.

## Attack and alternatives

- Reusing only existing V1 centering: cheap, but conflates the mean shift of late chunking with compression. The full-dimensional check disproves the pure-compression interpretation.
- Uncentered query projection: highest immediate information value, no new inference or memory, separates reconstruction from a new similarity. It is ordinary PCA algebra, not novel.
- Dual-bank fusion: plausible because late and isolated have complementary gains/losses, but doubling candidates would be an unfair budget comparison. Only test at equal opened tokens after the score comparison; no tuning on the published SMOKE outcomes.
- Learned task metric or query-conditioned relation transport: larger mission upside but currently gated or closed for unit walks; do not use this result to reopen those lines.

No claim about recall-safe pruning or evidence completeness. No claim that this reproduces the actual V1 scores bit-for-bit (float64 diagnostic, no fp16 rounding).

## Feedback / handoff

Issue #6 7310117625 accepts the revision backbone and RFC authority diagnostic and requests late-bank atlas qualification; 7310824780 confirms the authority rule and budget tradeoff; 7311003528 and 7311122735 pin the Nomic bank/map pairing. This audit responds to that next decision and leaves the existing D3 file unchanged. Reviewed the three intervening commits, P10 source/report, sentinel, design and training gates. No open PRs. No new commit comments on the reviewed previous contribution/head.

For the assigned D-2 collaborator, use the cached, verified Nomic isolated and late banks only under their authorized protocol, with one source roster and identical query vectors. For each bank record (a) raw dense, (b) full-rank centered diagnostic, (c) rank-128 centered, (d) rank-128 projected-native; ideally also fp32 versus deployed fp16 codes to separate quantization. Same source-only fitted basis per bank, no query labels in fit. Use r2's stable ranking and evaluator, matched U=20/100 and 2048-token budgets with BM25/dense/union/RRF and separately assigned endpoint-binding controls; no new encoding required. Do not conflate the pooled task-query in P10 with a qualified task-to-need planner. Before considering changes to V1, report per-need and complete-set gains/losses, exact-source verified final answer outcomes and total costs under the planned E2E gate. Reject any claim of an improvement due to *compression* if it disappears in the full-dimensional score control; adopt no new similarity merely because it is closer to dense. The private/frozen experiment remains untouched.

Next: receive the paired score receipts and decide which representation/readout to carry into the authority/role revision pilot. That pilot still needs actual neural answer quality and causal maintenance, not another routing-only win.
