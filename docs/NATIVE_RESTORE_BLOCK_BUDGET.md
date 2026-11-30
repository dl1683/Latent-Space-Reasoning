# Blockwise row construction: explicit allocation contract

30 November 2026. Necessary infrastructure, directly answering collaborator review; not evidence of latent intelligence. Base e547a1b. Six upstream changes after b0cb77bd modify only the system design and world-open boundary docs. Agree with all four substantive requests (7273492344, 7273710363, 7273793594, 7274019864) and the persistence-boundary clarification (7273626118). No new learned experiment authorized. The frozen reader gate is unchanged.

## Decision: bound allocations by a specified algorithm, not by a multiplier

The old projection lower bound is a lower bound, not an exact peak. The integer product and rounded magnitude are separate D-by-k int64 results. At the final expression at least one additional same-size operand/result is needed, hence >=24Dk bytes. Sign, minimum and multiply can introduce additional temporaries; the isolated NumPy trace in the previous report was ~32Dk, implementation-dependent. Also live: raw float64 continuation backing (views, not a second full copy), two whole-D float64 staging arrays from the address/value lists, quantization float64 and int64 outputs, and packed/frozen int8 outputs. _Rows.take range checking allocates abs plus Boolean masks; _real_array and _bounded_rows separately check finite/range. SharedNativeRows.read_rows overlaps the verified block list and the joined byte buffer. These source paths match your audit.

Do not keep any whole-D float64 staging arrays. Current interfaces expect one derived RowShard (parent/selection routines rely on a contiguous bank), so keep the final D-by-k and D-by-w int8 buffers and immutable source identity order. Preserve existing source keys as raw-buffer views, and preserve continuation float64 pairs as views into the verified raw bytes. No change to semantic admission or ordering. A future multi-shard refactor must independently show identical global tie behavior; it is not required for this repair.

For a *replacement* algorithm, not the current restore path, let S=source spans, D=derived rows, w=hidden width, k=key width, b=block size. Input row bytes R=S(8w+k)+16Dw. New packed output bytes O=Sw+D(w+k) (source values and derived keys/values; source keys already in R). Assuming a resident verified contiguous int64 key map, and one opener processing blocks sequentially:

| Explicit backing buffers | Bytes |
|---|---:|
| Raw rows, flat | R |
| Raw rows, shared (block join overlap) | 2R |
| Packed outputs and freeze overlap, deliberately over-reserved | 2O |
| Reusable float64 quantization buffer and int64 input | 16bw |
| int64 dot product and rounding-magnitude buffer | 16bk |
| Reusable Boolean validation mask | b max(w,k) |

Therefore a simple conservative **named-buffer reservation** is A = aR + 2O + b[16(w+k)+max(w,k)], a=1 flat or 2 shared. Reserve separately resident key map 8wk bytes if it is not already charged in the model baseline, and all metadata/replay/semantic checks. The formula deliberately adds stages that need not overlap. This is not a bound on allocator overhead, NumPy iterator/casting/matmul internals, Python objects, manifest decoding, I/O buffers beyond the specified row join, other live worlds, operator restoration, or total process RSS. No general claim about a library's internal scratch follows from using out=. On big-endian hosts account for conversion or reject until qualified. Guard shape, int64 grid [-127,127] of the map, and w*127^2+63 <= 2^63-1 before multiplication (the reference assumes a valid already-quantized map). For b=1, if A exceeds the row allocation budget, refuse before any payload reads. Choose the largest b within both the cap and the authorized work allowance, or choose a smaller b based on measured cache/latency. The source conversion and validation paths can reuse the same buffers; process the serialized ranges in b-row chunks and copy directly into the canonical packed arrays without staging row lists as two float matrices. No need to reserve projection arrays again for every source concurrently. Do not use this formula to qualify the unmodified production path.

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

Accepted vector limits/reserved/spent/observed receipts and durable/runtime boundary distinction. Priority ranking: (1) shape-specific bounded construction because collaborator directly requests it and it gates integration; low novelty, high uncertainty reduction, executable now; (2) content-addressed immutable bank plus verified cached projection, potentially better amortization but needs pin/invalidation/recovery tests; (3) learned adaptive factorization, highest mission upside but currently unqualified and not an appropriate way to repair this exact restore contract. The previous fixed-factor reservation cannot be rescued by blocking only the dot product. Do not change the frozen gate or grow deterministic operator science. Next integrate one blockwise row path, reserve before materialization on real valid unequal-width flat/shared publications, test exact keys/values/source receipts and all existing rejection semantics, and independently instrument peak/process limits. Treat NumPy internal scratch separately. Then return attention to learned planner/world competence rather than spending successive cycles only on infrastructure. Local cgroup cap is 4 GiB, below registered 12 GiB floor. No model run, held data access, or production test claim.

Review read via GitHub API: live issue #6 (215 comments), no open PRs, four historical PR discussion and thread checks, latest 15 commit metadata comment counts zero and 3 relevant commit comment lists empty. No new feedback at pre-publication recheck. Full local checkout/suite not attempted. 
