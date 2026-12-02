# Joint MTEB Diffusion and Hybrid Control Pilot

This experiment tests the reviewed bounded-transport primitive on the same
single joint index as the positive-moment pilot. It adds a semantic kNN graph,
BM25, reciprocal-rank fusion (RRF), and a fixed two-pass pseudo-relevance
feedback control. It is a single-hop retrieval ablation, not Gate 1.

## Pinned protocol

- Pin `c5c518c7bce83f821c899656`: 17,490 documents and 2,024 evaluable held-out
  queries from ArguAna, NFCorpus, and SciFact. Corpus, query, qrel, embedding,
  and per-record hashes are in the result JSON.
- Document and query vectors are cached `Qwen/Qwen3-Embedding-0.6B` at revision
  `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`. A seeded random orthogonal map
  produces 128d vectors for the hierarchy and final MaxSim controls. No
  qrels select parameters.
- Two exact query-blind directed kNN graphs have 16 outgoing edges per node:
  one over the original 1,024d vectors, one over the 128d random projection.
  Row weights are `exp((cosine - row_max_cosine) / 0.10)`. Diffusion uses 32
  seeds, three steps, `alpha=0.45`, a 512-node frontier, maximum row degree 16,
  and a 24,576-edge total budget. If either work limit is exceeded, the
  primitive returns the last complete frontier with a partial signal; it never
  truncates a row and renormalizes the incomplete edges.
- RRF uses the top 64 dense and BM25 results with `k=60`. The PRF control uses
  the top five initial RRF results, adds three highest-IDF feedback terms, mixes
  their mean vector into the query at weight 0.25, and fuses the two original
  and two expanded rankings. These fixed settings are not tuned on test qrels.
- All ten arms returned ten pointers per query. The harness verified exactly
  20,240 opens per arm (202,400 total) against pinned JSONL record digests and
  rechecked complete corpus-file hashes.
- The run used Python 3.13.14, NumPy 2.5.4, and 24 requested OpenBLAS threads
  on Windows 11. GPU compute was unavailable to these Python environments, so
  the graph construction used CPU BLAS.

## Results

| Arm | Recall@10 | nDCG@10 | Candidate pool/query | Vector score work/query | Edges/query | Route ms/query |
|---|---:|---:|---:|---:|---:|---:|
| Joint dense, Qwen 1,024d | 0.7647 | 0.4725 | 17,490 | 17,490 × 1,024d | — | 1.00 |
| Flat random projection, 128d | 0.6984 | 0.4158 | 17,490 | 17,490 × 128d | — | 0.39 |
| Hierarchical centroid, 128d | 0.6258 | 0.3680 | 301 | 301 × 128d | — | 0.18 |
| Qwen kNN diffusion, centroid seeds | 0.6775 | 0.4013 | 509 | 811 × 128d, including seed search | 11,573 | 4.59 |
| Projected kNN diffusion, centroid seeds | 0.6776 | 0.4015 | 511 | 812 × 128d, including seed search | 11,790 | 4.92 |
| BM25, dense backfill on 3.0% of queries | 0.6244 | 0.3711 | 62 | 527 × 1,024d amortized + 229,835 BM25 postings | — | 3.41 |
| Dense + BM25 RRF | 0.7250 | 0.4415 | 64 | 17,490 × 1,024d + 229,835 BM25 postings | — | 4.42 |
| Two-pass iterative hybrid PRF | 0.7320 | 0.4453 | 111 | 34,980 × 1,024d + 460,185 BM25 postings | — | 9.12 |
| Qwen kNN diffusion, RRF seeds | 0.7327 | 0.4500 | 509 | 17,490 × 1,024d + BM25 postings | 11,513 | 8.60 |

The transport route seeded by the hierarchy gained **5.17 recall points** over
the centroid route (paired, query-stratified 95% CI `[+4.15, +6.19]`) and
3.33 nDCG points (CI `[+2.62, +4.04]`). Its final frontier raised candidate
pool recall by 10.87 points (CI `[+9.62, +12.14]`). This shows useful candidate
expansion for this panel.

The gain has a material cost. That route is about 25× slower than the centroid
route and 12× slower than flat 128d search, while remaining 2.08 recall points
below flat 128d (CI `[-2.78, -1.38]` points). The two graph constructions are
not meaningfully different here: their mean directed-neighbor overlap is
63.7%, and projected-graph minus Qwen-graph recall is 0.005 points (CI
`[-0.35, +0.37]` points). The smaller projected graph appears sufficient for
this task if diffusion is used.

The hybrid comparison does not establish an advantage over strong retrieval
controls. Graph diffusion after RRF increases recall by 0.77 points over RRF,
but the 95% CI crosses zero (`[-0.003, +1.54]` points). Against two-pass PRF,
the recall difference is 0.07 points (CI `[-0.67, +0.84]` points) and the
nDCG difference is 0.47 points (CI `[-0.09, +1.08]` points). Graph RRF raises
candidate-pool recall by 5.51 points over RRF (CI `[+4.90, +6.16]`), but that
larger pool does not yield a clear top-10 recall gain. Reserving two final
positions for non-seed transport candidates reduced recall by 2.00 points
(CI `[-2.97, -1.06]` points) on this single-hop panel.

Across the 2,024 graph queries, every route completed all three steps with no
partial results. The Qwen graph examined 11,573 edges/query on average (p95
14,352), with a 24,576 hard budget and peak retained reach of 3,363 nodes.
The graph contains 279,840 edges; packed uint32 IDs and float32 weights would
use about 2.38 MB. Exact graph construction took 1.48 seconds for 305.9 million
pairwise cosine scores; this build cost is reported separately from query
latency. The in-memory Python dictionary representation is larger than the
packed estimate and was not used for the byte estimate.

## Interpretation and limits

The evidence supports one narrow claim: sparse diffusion recovers useful
single-hop candidates beyond this low-rank centroid route. On this corpus it
does not beat flat projected search in quality or latency, and adding it after
RRF does not beat the two-pass hybrid control on recall. The projected graph
matches the full-vector graph within uncertainty, and the fixed transport quota
hurts this single-hop endpoint task. Keep diffusion as a candidate-expansion
ablation, not a promoted M1 router, until a bridge task demonstrates a benefit
against matched iterative search.

This panel does not test multi-hop complete-support recall, zero-overlap
bridges, learned joint embeddings, query-blind lexical/window graph edges,
source revisions, restart, atomic publication, a local reader, or end-to-end
harness quality. The cached Qwen vectors were produced separately. The result
does not pass Gate 1.

Reproduce with the pinned local caches using:

```powershell
$env:OPENBLAS_NUM_THREADS = '24'
$env:OMP_NUM_THREADS = '24'
python -m atlas.benchmarks.joint_mteb_diffusion --output atlas/benchmarks/results/joint_mteb_diffusion_pilot.json
```

The transport, pointer, graph, BM25, RRF, and moment suite passed 25 tests:

```powershell
python -m unittest -v atlas.tests.test_transport atlas.tests.test_transport_budget atlas.tests.test_joint_mteb_router atlas.tests.test_joint_mteb_diffusion atlas.tests.test_moments
```
