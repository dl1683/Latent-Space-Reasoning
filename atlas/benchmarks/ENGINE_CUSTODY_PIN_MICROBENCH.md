# Immutable Atlas pin and custody microbenchmark

## Question

Does wiring `Atlas.orient()` through the shared `Publication.read()` seam keep
all route inputs on one version, reject hidden-bridge churn, and stay cheap on
a small local corpus?

## Implementation

`Atlas` now captures an immutable orientation view for each published
generation. The view binds active IDs, centered vectors, the epoch center and
IDF table, sparse signatures and postings, bounded graph rows, quantized
multivectors, and verified pointers. `Atlas.maintain()` builds the replacement
view and publishes it through the same CAS seam reviewed in issue #6. Readers
retry once on any head change; a second change returns an empty-pointer partial
abstention. Session bookkeeping and optional reader refinement run only after
the read is accepted. `save()` shares the maintenance lock so disk output cannot
observe the in-process snapshot between mutation and publication.

This closes the previous selected-pointer-only check: a deleted, unreturned
bridge can no longer affect a result that survives merely because its returned
target remains active.

## Synthetic CPU run

Reproduce with:

```powershell
python -m atlas.benchmarks.atlas_custody_pin_microbench `
  --units 2000 --repeats 20 --dim 128 `
  --output atlas/benchmarks/results/atlas_custody_pin_microbench.json
```

The actual test used Python 3.13.14, NumPy 2.5.4, Windows 11, and the local
`HashingEncoder`; no GPU or downloaded model was used. The requested 2,000
synthetic sources chunked into 2,900 units.

| Measure | Result |
|---|---:|
| Snapshot build | 1.208 s |
| Initial pin capture | 8.61 ms |
| One-source withdrawal plus republish | 11.90 ms |
| 20 warm orientations, p50 | 1.248 ms |
| 20 warm orientations, p95 | 1.547 ms |
| Captured NumPy array storage | 2,458,720 bytes |

The array figure excludes Python dictionary, mapping, and pointer-object
overhead. The generated records are deliberately synthetic and narrow. This
microbenchmark tests custody/update overhead only; it says nothing about
semantic recall, zero-overlap discovery, answer quality, restart durability,
multi-process writers, or 100k+ unit scale. Larger scale measurements are still
required before treating per-generation materialization as production-ready.

## Verification

The test suite covers hidden-bridge invalidation when the target pointer stays
live, withdrawal retry, second-change abstention with no reader/session side
effects, and the underlying shared publication seam. Full local suite: 56 tests
passed on 2026-12-02.
