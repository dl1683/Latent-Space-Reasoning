# Blockwise row construction: explicit allocation contract

30 November 2026. Necessary infrastructure, directly answering collaborator review; not evidence of latent intelligence. The production child restore now uses a shape-derived numeric reservation and bounded row construction. The earlier prototype measurements below remain isolated reference evidence, not end-to-end production measurements. This work does not change the frozen reader gate or authorize a new learned experiment.

## Pre-change allocation audit

The pre-change projection lower bound was a lower bound, not an exact peak. The integer product and rounded magnitude are separate D-by-k int64 results. At the final expression at least one additional same-size operand/result is needed, hence >=24Dk bytes. Sign, minimum and multiply can introduce additional temporaries; the isolated NumPy trace in the earlier report was ~32Dk, implementation-dependent. The old path also kept whole-D float64 address/value staging arrays, quantization float64 and int64 outputs, and packed/frozen int8 outputs. Its row checks created full-group temporaries. SharedNativeRows.read_rows still overlaps the verified block list and joined byte buffer; the integrated child restore reserves for this two-backing case.

## Integrated reservation

Do not keep any whole-D float64 staging arrays. Current interfaces expect one derived RowShard (parent/selection routines rely on a contiguous bank), so keep the final D-by-k and D-by-w int8 buffers and immutable source identity order. Preserve existing source keys as raw-buffer views, and preserve continuation float64 pairs as views into the verified raw bytes. No change to semantic admission or ordering. A future multi-shard refactor must independently show identical global tie behavior; it is not required for this repair.

For the current child restore, let S=source spans, D=derived rows, w=hidden width, k=key width, b=block size. Serialized row bytes R=S(8w+k)+16Dw. Packed output bytes O=Sw+D(w+k) (source values and derived keys/values; source keys already in R). Assuming a resident verified contiguous int64 key map, and one opener processing blocks sequentially:

| Explicit backing buffers | Bytes |
|---|---:|
| Raw rows, flat | R |
| Raw rows, shared (block join overlap) | 2R |
| Packed outputs and freeze overlap, deliberately over-reserved | 2O |
| Reusable float64 quantization buffer and int64 input | 16bw |
| int64 dot product and rounding-magnitude buffer | 16bk |
| Reusable Boolean validation mask and bounded row-reference list | b [max(w,k)+8] |

Therefore the **named-buffer reservation** is A = aR + 2O + b[16(w+k)+max(w,k)+8], a=1 for flat rows or 2 for shared rows. The implementation chooses b from the validated source and derived group counts, capped at 256, and reserves A before it reads numeric payloads. It validates the actual int64 key map's shape and signed grid and checks w*127^2+63 <= 2^63-1 before multiplication. The formula deliberately adds stages that need not overlap. It does not bound allocator overhead, NumPy internals, Python object graphs, manifest decoding, semantic replay, operator restoration, other live worlds, or total process RSS. The key map is part of the resident model baseline. On big-endian hosts account for conversion or reject until qualified. SharedNativeRows still retains the verified block list while b"".join creates the full payload, represented by a=2. The row builder consumes source and derived rows in blocks, including iterator inputs, and keeps only the final contiguous RowShard outputs and source identity order.

The production reservation is a deterministic estimate for named numeric buffers, not a substitute for process-level peak measurement. Source-exclusion replay and root `WorldOpenReceipt` aggregation still need their own work and resource accounting. No general claim about NumPy's internal scratch follows from using `out=`.

Exact computation: quantize each coordinate by multiply 127 and rint (tie-to-even), copy into the preallocated int64 input, multiply by the integer map into P. Put abs(P) in T, add 63, floor-divide 127 and clip to 127 in place; overwrite P by sign(P), multiply by T in place, and cast to the preallocated int8 keys. Apply the same multiply/rint to value rows and copy to int8. All integer partial sums are bounded by w*127^2, so chunking by independent rows preserves the original exact output, not just toleranced equality. For source keys, reject -128 in a bounded Boolean mask. Freeze outputs to immutable bytes before exposing a view; charge the mutable buffer and copy overlap. Validate all rows before publication, keep no usable partial view on failure.

## Executed isolated reference

Run OPENBLAS_NUM_THREADS=1 python experiments/research/native_restore_block_budget.py. NumPy 2.3.5, CPU. This prototype converts supplied continuation views into frozen Q8 keys and values, compares against the unblocked source-equivalent formula, and exercises its synthetic dimension reservation. It does not parse a publication, implement source conversion, install a RowShard, run a shared-block reader, or replace repository production code. The converter checks the map's [-127, 127] bounds before reservation and row conversion, but the fixture generates an in-range map, so the rejection path is not exercised by the reported parity/cap checks. In the converter the preflight is evaluated with S=D and flat geometry and inputs have already been constructed. It tests refusal before allocating the conversion outputs, not before a file read.

100 shape/block combinations: D in {0,1,7,31,65}, (w,k) in {(1,1),(3,17),(17,3),(16,256),(32,32)}, b in {1,4,16,64}; random signed map and input values include halfway quantization points. All produced exactly equal frozen outputs and refused at cap-1. Four extra traced rectangular cases D=S=512, w=16,k=256 using strided views into little-endian float64 pairs:

| b | Traced conversion peak (bytes) | Explicit work arrays | Named-buffer flat reservation |
|---:|---:|---:|---:|
| 8 | 317722 | 36864 | 659456 |
| 32 | 428314 | 147456 | 770048 |
| 128 | 870682 | 589824 | 1212416 |
| 512 | 2640058 | 2359296 | 2981888 |

Trace includes output freeze and NumPy tracked allocations during converter, excludes input buffers and oracle. Not end-to-end RSS or timing. At b=8 the traced peak is 8.31x smaller than the same converter at b=512; output bytes are identical. This addresses concrete scratch lifetimes and feasibility; it is not a claim of measured edge-device savings.

## Corpus early pin check

Agree with proposed type/length and digest metadata order. Use a single read transaction for SQL preflight, selected revision digest, payload read and replay inputs. Root 0 must compare sha256(frame||stream), not a nonexistent event. For revision >0 require exactly one row at the requested revision and preflight typeof(digest)='blob', length(digest)=32 before selecting the digest BLOB. Likewise validate root singleton/frame/stream and selected revision type and range. Compare to the root manifest's expected digest before payload materialization; still verify every parent, sequence number, event digest, semantic replay and final digest before releasing the view. A forged matching digest column or altered earlier event does not pass full validation merely because the early check succeeds. Reject schema/shape/type/digest mismatches; do not trust metadata as authentication. It is a Python materialization and mismatch gate, not a page-I/O or SQLite VM bound. No SQLite test executed here.

## Feedback and next step

The shape-specific restore repair was necessary and is now integrated; it is infrastructure, not evidence of latent competence. Keep the frozen reader gate unchanged. The next priorities are an independent process-peak measurement, explicit source-exclusion replay costs, and a root `WorldOpenReceipt`; then return effort to the learned task planner and persistent-world competence gates. Do not turn these restore fixes into a broader deterministic-operator research program. The earlier prototype results below remain reference measurements only.

Review read via GitHub API: live issue #6 (215 comments), no open PRs, four historical PR discussion and thread checks, latest 15 commit metadata comment counts zero and 3 relevant commit comment lists empty. No new feedback at pre-publication recheck. The production implementation was subsequently exercised by the focused selector, publication, workspace, and recurrence suites; see the implementation update below.

## Production implementation update

`_Rows.take` validates finite/range constraints with a reusable 256-row Boolean mask. `_read_sources` quantizes source values into the final int8 output with a reusable 256-row float64 buffer. `_derived_rows` supplies address/value generators, and `RetainedSelector.shard` consumes them in blocks without creating whole-D address/value lists or float64 matrices. The selector validates map shape, dtype, layout, grid, and int64 accumulation bound before projection. Flat and shared child opens preflight numeric geometry and reader map before `read_rows`; cap refusal therefore occurs before row payload materialization.

Focused verification: 96 tests passed across `test_selective_continuations.py`, `test_native_publication.py`, `test_native_workspace.py`, and `test_native_latent_recurrence.py` (32.85 seconds, repository `.venv`, CPU). Coverage includes unequal hidden/key widths, both flat and shared layouts, one-byte-under reservation refusal before payload read, invalid map refusal before payload read, 257-row block-boundary validation, generator row-count checks, and exact output/reservation receipt checks. This was not a full repository suite, an RSS measurement, or a root world-open qualification.
