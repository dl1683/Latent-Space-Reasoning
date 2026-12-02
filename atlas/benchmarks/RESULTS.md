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

## Test record

Command:

```powershell
python -m unittest -v test_atlas_transport atlas.tests.test_moments
```

Result: 14 tests passed. The moment test initially exposed a mistaken test
expectation: it expected an empty leaf after removing one of two members. The
test was corrected to remove both members, and the implementation now removes
empty block accumulators rather than retaining zero-valued tombstones. Removal
also checks a compact contribution fingerprint, so a caller that supplies
vectors from the wrong epoch is rejected before accumulator mutation.
