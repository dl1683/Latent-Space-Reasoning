# M1 Additive-Moment Primitive: CPU Control

Run with:

```powershell
python -m atlas.benchmarks.benchmark_moments --units 100000
```

The runner compares root summaries with a direct positive-kernel weighted
average, then applies a 1% source replacement through incremental delete/insert
and compares the resulting moments with a complete rebuild using the same
fixed map and hierarchy.

## Protocol

- 100,000 deterministic synthetic unit vectors, input/value dimension 128.
- 48 query-blind RBF anchor features; unit values are normalized mixtures of
  their key vectors and independent noise.
- Root, 16-way parent groups, and leaves of 128 units; 832 active blocks.
- 16 late query vectors and 1,000 delete/insert updates per run.
- Three final-version runs with seed `20261202` on Python 3.13.14, NumPy 2.5.4, Windows 11;
  24 logical CPUs reported. The implementation is Python/NumPy and did not use
  a GPU.

## Results

| Measure | Three-run result |
|---|---:|
| Initial 100k-unit moment build | 2.42-2.72 s |
| Incremental delete/insert for 1,000 units | 52.1-62.8 ms |
| Full rebuild after the same update | 2.443-2.747 s |
| Full-rebuild / incremental-update time ratio | 42.9-46.9x; median 43.8x |
| Maximum query-summary error vs direct weighted average, before update | 1.9e-17 |
| Maximum query-summary error vs direct weighted average, after update | 1.5e-17 |
| Maximum incremental-vs-rebuild accumulator error | 2.12e-10 |
| fp64 moment accumulator storage | 41.2 MB total; 412 bytes per active unit |

The timing comparison includes feature-map evaluation for changed units and
moment accumulation, but excludes corpus encoding, graph construction, source
storage, pointer verification, serialization, and search. The storage figure
counts only `T` and `u`; it excludes unit vectors, block paths, IDs, per-unit
contribution fingerprints, and all other index state. The synthetic data tests
numerical/update behavior, not semantic retrieval or corpus bridge recall.

At the measured 412 bytes/unit, a naive linear extrapolation is about 2.06 GB
of fp64 moment arrays for 5 million units, or about 1.03 GB if those arrays are
stored as fp32. This is only an extrapolation for this exact hierarchy and
feature/value shape; it excludes all other index state and is not a target
memory estimate. It flags that accumulation precision and hierarchy shape
need an explicit scale budget before a multi-million-unit deployment.

## Interpretation

This supports one narrow claim: for this hierarchy and fixed positive map,
query-conditioned additive summaries match direct evaluation, and a 1% update
can be applied much faster than rebuilding the moment accumulators. It does not
show that the representation organizes useful corpus information, that the
graph router improves candidate recall, or that an end-to-end Atlas is faster
than a matched search system. Those require the shared pinned corpus,
encoder/row provider, verified `open()`, and matched search controls in the M1
gate.

## Joint-corpus retrieval and diffusion pilots

Two pinned single-hop retrieval studies use one joint ArguAna/NFCorpus/SciFact
index and verified source opens:

- [Positive-moment router pilot](JOINT_MTEB_ROUTER_PILOT.md): the 128d positive
  RBF moment route was slightly below the matched centroid route and about 14×
  slower. It remains an ablation.
- [Bounded diffusion and hybrid-control pilot](JOINT_MTEB_DIFFUSION_PILOT.md):
  sparse kNN diffusion recovered useful candidates beyond the centroid route,
  but was slower than flat projected search and did not demonstrate a final
  recall advantage over iterative dense/BM25 hybrid retrieval. The experiment
  also adds row-degree, total-edge, partial-result, and peak-reach accounting
  to `atlas.transport.diffuse`.

Both are limited single-hop router controls with precomputed Qwen vectors. They
do not establish Gate 1, learned joint embeddings, or end-to-end harness gains.

## Test record

Command:

```powershell
python -m unittest -v atlas.tests.test_transport atlas.tests.test_transport_budget atlas.tests.test_moments
```

Result: 14 tests passed. The moment test initially exposed a mistaken test
expectation: it expected an empty leaf after removing one of two members. The
test was corrected to remove both members, and the implementation now removes
empty block accumulators rather than retaining zero-valued tombstones. Removal
also checks a compact contribution fingerprint, so a caller that supplies
vectors from the wrong epoch is rejected before accumulator mutation.

## 2026-12-02: M1 gate readout and native-KV decision

Independent receipt/code audit at `5426e4a` (no new model run).
The executable M1 engine is a useful deliverable. Its navigation pilot does
**not** yet pass the registered Gate 4a in DESIGN.md.

| Matched six-open MuSiQue pilot (48 questions) | Atlas one-shot | Iterative hybrid |
|---|---:|---:|
| Complete evidence sets | 20/48 | 18/48 |
| Zero-overlap evidence | 5/10 | 6/10 |
| Short-answer F1 | .2620 | .2743 |

Complete-set delta = +4.17 pp, paired 95% CI [-6.25, +16.67] pp;
zero-overlap delta = -10 pp. The +5 pp margin and positive lower bound
are not met. F1 delta = -.0123 (CI [-.1022, .0761]); this is not a
noninferiority demonstration. Gate 1 q6 similarly beats hybrid by +4 pp
(CI [-6, +14] pp), while the real graph beats shuffled by +30 pp
(CI [+21, +39] pp). This is evidence of useful topology, not superiority
over the strongest search control. Sources: [M1 receipt](results/gate1_gate2_receipt.json),
[paired harness receipt](results/gate4a_harness_receipt.json).

For the next authorized M1 run, fix the corpus independently of the
question panel (the present runner unions all offered paragraphs for the
selected questions before adding distractors). Report actual unique opens
and bytes for every arm; hash failures must reject a span, not merely increment
a counter. The current runner verifies one-shot Atlas pointers but then scores
all selected IDs, and the two-step arm lacks that same check. The writer sees
at most 900 characters per unit, so document-support recall and support
actually visible to the writer are separate metrics. Preserve the historical
runner/receipt; do not tune on this panel. Add the registered equal-full-search
comparison and blinded grounded-answer audit, not just matched open counts.
At audited code commit `5426e4a`, the engine still permitted a head change when returned IDs survived and could return its second stale attempt. A hidden bridge or enrichment could change the answer without changing those IDs; the subsequent immutable-pin integration is documented below.

### Native reader: retain the promising result, qualify its scope

The [native pre-RoPE KV receipt](results/wsp1_kv_graft_ladder_receipt.json)
is a meaningful directional result: 10-slot simulated-int8 grafting yields
6/6 single-unit and 2/2 two-unit strict answer-choice flips, versus 0/6
without memory, 6/6 and 1/2 with the raw-text comparator. Six slots retain
6/6 single-unit but only 1/2 multi-unit. It is stronger evidence of a
model-compatible pathway than the learned cross-model layer-0 bridge
(1/6 after WSP+adapters in [that pilot](results/gate3_wsp_reader_receipt.json)).
It does not establish free-form correctness: e.g. the 10-slot second
two-hop generation does not name the required city even though the
forced-choice margin flips. Withdrawal needs an explicit UNKNOWN/unsupported
test with no forced choice. The current raw comparator also uses a different
prefix from the graft; match the exact token sequence, separator, and
position policy for the next equivalence test.

Storage: 2 x 36 layers x 8 KV heads x 128 coordinates = 73,728 int8
bytes per slot before scales. Ten slots/unit = 737,280 bytes/unit,
6.040 GB for 8,192 units, 3.686 TB for 5M units (decimal; payload only).
With fp16 per-head-token scales add 1,152 bytes/slot. The current
quantizer returns dequantized BF16 tensors, so this is projected packed
storage, not measured RAM/disk savings. No need to optimize compression
before a small working corpus.

Decision: prioritize native same-model memory over more cross-model ridge
fits, contingent on the existing stage authorization. For the first small
reader panel, compare (i) ordinary full-text/prefix-cache, (ii) exactly
matched independent native KV bank, (iii) jointly encoded native corpus
state with writable slots. All reuse one query-blind saved pin across
distinct late questions, same reader, byte/compute accounting, no source
replay in the latent arms; add two continuous-state updates versus equal
compute fixed/pause control. Track order-swap, content-swap, memory-off,
withdrawal/UNKNOWN, and a query-blind proposed revision with rollback.
Keep the raw pointers separate. First obtain a competent raw oracle.
Do not infer joint encoding from independent KV concatenation: inverse
RoPE removes the explicit key rotation but not contextual dependence of
the underlying hidden states, and dropping/reindexing slots changes
relative positions. [CacheBlend](https://arxiv.org/abs/2405.16444) identifies
missing cross-chunk attention as the central cache-fusion defect;
[KVzip](https://arxiv.org/abs/2505.23416) supplies a strong prior-art
query-agnostic pruning comparator to value-energy selection if storage
later becomes limiting. Neither demonstrates writable persistent reasoning.

Audit checks: recomputed the deltas and byte counts directly from the
three JSON receipts; inspected the matching runners and DESIGN gate.
No held-out run, training, or new model qualification performed.

## Public multi-hop router pilot

[MuSiQue full-dev pilot](MUSIQUE_GATE1_ROUTER_PILOT.md) evaluates 2,417
questions against a shared 21,100-paragraph corpus, with complete support
sets, content-word zero-overlap diagnostics, equal ten-pointer budgets, an
iterative dense/BM25 control, and eight degree-matched graph shuffles. The true
graph improves over centroid-only routing, but loses to iterative dense/BM25
on overall support recall and has no zero-overlap advantage over shuffled
topology. Its capped frontier contains 62.5% of zero-overlap supports, while
the final direct-MaxSim top 10 retains 7.6%. This is one prose-domain retrieval
receipt, not a Gate 1 pass or evidence of persistent `orient()`/`maintain()`.

Full local verification on 2026-12-02:

```powershell
python -m unittest -v atlas.tests.test_custody atlas.tests.test_engine_and_custody atlas.tests.test_joint_mteb_diffusion atlas.tests.test_joint_mteb_router atlas.tests.test_moments atlas.tests.test_transport atlas.tests.test_transport_budget atlas.tests.test_wsp
```

Result: 47 tests passed, including transport, diffusion, router, moment, custody,
engine publication, and WSP. The run used the local CUDA virtual environment's
Python because the base interpreter does not have the PyTorch dependency
required by the WSP tests. The shared worktree also has a separate 9-test
NanoHotpotQA prototype module; those uncommitted files are excluded from this
tracked-suite record.

## Immutable Atlas pin and custody pilot

[Engine custody microbenchmark](ENGINE_CUSTODY_PIN_MICROBENCH.md) documents the
whole-pin integration with `Publication.read()`, hidden-bridge invalidation,
second-churn abstention, and a synthetic 2,900-unit CPU cost measurement. The
result JSON is
[`atlas_custody_pin_microbench.json`](results/atlas_custody_pin_microbench.json).
This is a custody/update microbenchmark, not a retrieval-quality or scale gate.

## 2026-12-02: native corpus mechanism pilot audit (pre-result)

The packed Qwen3-1.7B free-generation receipt reports 6/6 single-unit and
2/2 two-unit successes on constructed cases. This justifies the current
native-KV path, not real-document parity. The new corpus pilot at
`df16fd9` is a useful independent-graft vs exact-prefix vs cross-chunk
refresh comparison. Its 10 constructed counterfactual pairs are a
mechanism screen; no pilot result is claimed here.

The existing free-generation judge accepts any occurrence of the target,
including "Not Lisbon" and "Python or Rust". Forced-choice paired accuracy
does not establish paired free-generation accuracy. A separate read-only
diagnostic (`python -m atlas.benchmarks.native_kv_audit RECEIPT.json`)
reports strict normalized short-answer correctness and both-variant
correctness, listing disagreements with the original substring judge for
manual review. It does not replace semantic grading or change existing
receipts. Six CPU tests pass (`python -m unittest
atlas.tests.test_native_kv_audit`), covering negation/ambiguity, invariant
predictions, normalization and malformed/incomplete panels.

Interpretation and next decision: variant-specific shuffling changes order
as well as content, and both variants are stored in one manifest; neither
constitutes a withdrawal or a pure content intervention. In a separately
authorized public real-document pilot, use the same unit order and token
position policy across variants, publish one active world per variant, and
evaluate a source edit or withdrawal after reuse. Keep query-blind refreshed
banks resident and validate/publish or reject their derived state as a whole;
a cross-chunk refreshed block inherits dependencies on prior chunks, not
only its own source digest. At serve time keep inference inside the accepted
generation read boundary; a loaded tensor cannot be revoked by a later disk
manifest change alone. Compare exact-prefix, independent and refreshed
memory plus memory-off, and score free answers before any optimization.
The present pilot computes query-blind refresh once per corpus/arm/variant
and reuses it within that loop, but does not persist that derived bank
across restart or implement a validated shared-world write. Do not conflate
refresh with task-conditioned iterative latent reasoning.

The 173-task untouched BGE code split has 110/173 complete sets for graph-free
Atlas vs 90/173 iterative hybrid, while forced graph quota loses seven
complete sets relative to the seed-only arm. Preserve this result and do
not tune the split. The final independently frozen train-only MuSiQue panel
([receipt and analysis](MUSIQUE_TRAIN_CORPUS_PANEL.md)) has a verified
support-occurrence ceiling of 2,061/6,404 (32.18%), correcting the preliminary
2,062 estimate, and a complete-set ceiling of 164/2,417 (6.79%). True graph
transport beats seed-only and degree-matched topology, but loses to dense+BM25
RRF on full support recall. The report includes unconditional and
support-present metrics; BM25 ranking is in-memory index work, while iterative
feedback passages are reopened and verified through OpenLedger. Neither panel
establishes the blinded full-search Gate 4a. No reader training or answer-
quality evaluation here.
