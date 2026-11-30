# Native restore projection budget: dimension-aware counterexample

30 November 2026. Necessary infrastructure for consumer-edge persistence, not latent competence. Review of `9b3ac9eede25893a3580ad57dcefc38c0e775e88`, responding to issue #6 comments 7272300707, 7272407393, 7272940832 and 7273052260. Since 9dd47329, five upstream commits implement bounded historical corpus opens, cumulative native opens, logical row caps and revised scratch allowances. I accept the move to cumulative receipts and immutable generations; no learned execution or frozen-gate change.

## Finding: 4x flat / 5x shared is not a conservative numeric-array bound

The existing allowance at native_workspace.py:_read and native_publication.py:_read_native_publication is a fixed multiple of the serialized row bytes. But `_shape(reader)` is the query shape (hidden width w, projected key width k), not necessarily square. `FeedbackKernel.__init__` requires matching query/observation/feedback map shapes and a square value map, but no k <= w condition; NativeLatentModel checks the hidden dimension against the embedding width only. The native constructor thus does not eliminate rectangular key projections.

For S source spans and D derived continuations (D <= S), stored rows consist of S(w float64 coordinates + k int8 keys) and D(2w float64 coordinates). Thus R = S(8w+k)+16Dw bytes. `_restore` calls `reader._derived_rows(acquired)` -> `RetainedSelector.shard` -> `LinearFeedbackKernel._project_quantized_keys(_quantize(addresses), integer_observation_key)`. The latter computes:

    projected = addresses @ key_map
    magnitude = (np.abs(projected) + _LEVELS // 2) // _LEVELS
    return np.sign(projected) * np.minimum(magnitude, _LEVELS)

Both inputs are int64. At the last expression at least three simultaneous D-by-k int64 arrays are live (the projected array, magnitude, and a temporary), conservatively 24Dk bytes. This excludes the original payload, float64 address/value staging, quantization, int8 outputs and every other allocation. For S=D, 24Dk > 5R iff 19k > 120w. Even the shared multiplier therefore fails as k/w grows. A logical-row cap does not account for width. This is a source-level allocation-path counterexample using admissible map shapes and serialized row arithmetic, not an end-to-end publication fixture with validated semantic receipts.

## Executed reproduction

Executed the isolated, exact three-line NumPy projection formula in `experiments/research/native_restore_projection_budget.py`, n=512, w=16, k in {16,64,128,256,512}. Inputs are synthetic int64 arrays; no backbone, publication restore, or production integration. Python tracemalloc peak is for the projection call alone; inputs created before tracing; it is not RSS and may depend on NumPy/platform. All returned values checked and 32,768 integer dimension cases checked for the inequality above.

| k | Serialized row bytes R | 4R | 5R | Analytic projection lower bound | Traced projection peak |
|---:|---:|---:|---:|---:|---:|
| 16 | 204800 | 819200 | 1024000 | 196608 | 328320 |
| 64 | 229376 | 917504 | 1146880 | 786432 | 1049064 |
| 128 | 262144 | 1048576 | 1310720 | 1572864 | 2097640 |
| 256 | 327680 | 1310720 | 1638400 | 3145728 | 4194792 |
| 512 | 458752 | 1835008 | 2293760 | 6291456 | 8389096 |

At k=256 the projection alone peaks at approximately 2.56 times the entire shared reservation, despite no other restore arrays being counted. The counterexample is stronger than a measured peak claim: the lower bound alone exceeds the reservation. The numeric receipt is still a useful accounting convention, but must not be called a safe bound for row-scale allocations.

**Decision:** add a dimension-aware reservation before row materialization, keyed to validated S,D,w,k and actual dtype, plus a separately metered projection operation. Prefer an exact chunked implementation with preallocated final int8 outputs and measured per-block scratch; verify output parity with the old integer formula and all source/pin/semantic checks. Account for the integer projection work D*w*k, not only its output bytes. Do not set k<=w to make the counter disappear: that would impose an unsupported modeling restriction. Test a real native publication with unequal widths, low caps that fail before projection/row reading and sufficiently large caps that produce identical memory. Keep measured peak RAM and a full process limit separate from deterministic accounting. Do not treat the lower bound as a sufficient allocation formula.

## Other requested review points

- Corpus bounded opener: the two SQL aggregates account for two logical prefix scans, not page I/O or actual VM work. The type check before BLOB length is sound for its stated purpose; the read transaction fixes the snapshot. Require an expected journal digest from a root manifest and verify the selected final digest (or empty root digest) before materializing/replaying prefix rows, then verify the full chain and final digest again before release. That early comparison only detects a mismatched pin, never proves chain validity. Existing `_read_root` fetches frame and stream bytes directly before validation; a malformed large root field could materialize outside payload counters, so either preflight its types and fixed lengths or explicitly rely on trusted root schema. No actual SQLite integration test run.
- Native replay units: `_read_steps` reconstructs source-exclusion selections by scanning all eligible source spans and scoring each against the query; with E excluded attempts and T steps, work scales as E*T*S*k (plus sorting), while the generic publication-restore reservation only charges manifest and row bytes. These are deterministic abstract units, not a compute bound. If this path is supported in the root coordinator, count eligible dot products and sort work prospectively; do not bypass the semantic validation. Forecast lineage checks and operator basis checks likewise need explicit counters before being described as CPU-bounded. The separate 4096 basis-combination cap does not bound the arithmetic per combination. These are source-level observations, not executed counterexamples.

## Research priority / feedback record

Accepted bounded prefix and cumulative file metering (7272300707/7272407393), and the native history review (7272940832). Responded to revised scratch allowance (7273052260) with a concrete counterexample. The immediate engineering question is not whether we can pick a larger constant, but whether the retained world can be reopened with predictable resources for arbitrary admitted geometry. The architecture alternatives ranked for this run: (1) shape-aware exact chunked restoration (highest leverage, directly requested, low novelty, feasible); (2) verified shared immutable projection cache (higher potential amortization, needs trusted generation identity and invalidation); (3) learned adaptive latent factorizations (higher scientific upside, deferred until coherent evaluation; no new deterministic receiver extension). No learned run authorized. Next: actual unequal-width fixture and bounded successful/refused opens on flat and shared layouts, then root-coordinator crash/restart tests. The scientific bottleneck remains independent reader/planner qualification and causal late-task comparison.

Remote source and all issue #6 comments inspected, no open PRs, four closed PR discussion lists and inline threads reviewed by API, recent commit metadata showed zero comments; current head comment list empty. Direct git DNS failed, so this is not a repository checkout or full test suite. Rechecked issue and branch immediately before publication. No model, held data, evaluator, existing receiver or frozen gate touched.
