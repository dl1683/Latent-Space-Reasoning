# Joint MTEB Router Pilot

This experiment tests whether query-conditioned positive additive moments add
value over a conventional centroid hierarchy when all three corpora share one
index. It is a router ablation, not a general reasoning result or a Gate 1
pass.

## Pinned inputs and protocol

- One source pin: `c5c518c7bce83f821c899656`; 17,490 documents and 2,024
  evaluable held-out queries across ArguAna, NFCorpus, and SciFact.
- Document and query vectors: cached `Qwen/Qwen3-Embedding-0.6B`, revision
  `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`, dimension 1,024. The query
  instruction and SHA-256 digests of each vector cache are in the result JSON.
  This runner consumes those cached vectors; it does not run the encoder.
- Dataset revisions: ArguAna `c22ab2a51041ffd869aaddef7af8d8215647e41a`,
  NFCorpus `ec0fa4fe99da2ff19ca1214b7966684033a58814`, and SciFact
  `d56462d0e63a25450459c4f213e49ffdb866f7f9`. File digests are recorded in the
  result JSON. Five positive ArguAna qrel rows reference documents absent from
  its pinned corpus and were excluded; no NFCorpus or SciFact positive qrel rows
  were missing.
- The 128-dimensional values use one seeded random orthogonal projection.
  Spherical k-means builds a query-blind hierarchy with 274 leaves and 18
  parents. The moment arm uses 32 fixed positive RBF features. No queries or
  qrels affect the projection, layout, anchors, or moments.
- Each router selects four parents, then four leaves. Routed arms scan about
  301-302 projected unit vectors on average and return the same 10 pointers.
  The harness resolves those pointers to JSONL byte offsets, checks each record
  digest, and checks the full pinned corpus-file hashes before and after the
  reads. Each method verified 20,240 opens.
- Scores are macro-averaged by query. Paired 95% intervals use 2,000
  query-stratified bootstrap samples, preserving the ArguAna/NFCorpus/SciFact
  query counts.

## Results

| Arm | Recall@10 | MRR@10 | nDCG@10 | Candidate rows scanned | Route ms/query |
|---|---:|---:|---:|---:|---:|
| Dense, oracle partition by query's MTEB dataset, 1,024d | 0.7729 | 0.4159 | 0.4850 | 7,352 | 0.300-0.317 |
| Dense, joint three-domain corpus, 1,024d | 0.7647 | 0.4025 | 0.4725 | 17,490 | 0.670-0.688 |
| Flat random-basis projection, 128d | 0.6984 | 0.3520 | 0.4158 | 17,490 | 0.230-0.240 |
| Hierarchical centroid, 128d | 0.6258 | 0.3067 | 0.3680 | 301 | 0.077-0.079 |
| Hierarchical positive moments, 128d | 0.6190 | 0.3012 | 0.3618 | 302 | 1.077-1.106 |

All arms opened 10 source records per query. Routed candidate-pool recall was
0.7583 for centroids and 0.7508 for moments. The centroid arm reduced the
number of unit vectors scanned by about 58x versus flat dense search, at a
substantial recall cost. The positive-moment route was slightly worse and
roughly 14x slower than the centroid route on the query path.

The paired moment-minus-centroid differences were negative on this panel:

- Recall@10: `-0.0068`, 95% CI `[-0.0112, -0.0030]`.
- nDCG@10: `-0.0062`, 95% CI `[-0.0095, -0.0031]`.
- Candidate-pool recall: `-0.0075`, 95% CI `[-0.0122, -0.0031]`.

Joint-corpus dense retrieval also fell below the dense search run separately
within each query's known MTEB dataset. This is an oracle partition control, not
a domain classifier. The Recall@10 delta was `-0.0082` (95% CI
`[-0.0117, -0.0048]`), MRR@10 delta `-0.0134` (95% CI
`[-0.0172, -0.0099]`), and nDCG@10 delta `-0.0125` (95% CI
`[-0.0155, -0.0096]`). NFCorpus shows the largest practical loss; see the
per-dataset rows in the result JSON.

Three repeated runs produced the timing ranges in the table. Index construction
took 0.22-0.24 s for projection and clustering, 0.068-0.069 s for the RBF map,
and 0.70-0.77 s for additive moments. The timing run used Python 3.13.14 and
NumPy 2.5.4 on a 24-logical-CPU Windows 11 machine; it did not use the available
GPU.

## Interpretation and limits

This test does not support using this RBF moment summary as the M1 candidate
router: under the same hierarchy and open count, the centroid control has
slightly higher held-out recall and much lower routing time. The result argues
for keeping this moment path as an ablation until a different contribution
shows an advantage. The cross-domain comparison also shows that a shared corpus
index needs a way to control irrelevant-domain competition.

The result is limited to a three-domain single-hop retrieval panel. It does not
test graph diffusion, BM25, iterative hybrid reseeding, multi-hop complete-set
recall, zero-overlap bridges, process restart, atomic publication, or a reader.
The cached Qwen vectors were independently produced; this experiment tests a
joint index over them, not a jointly trained corpus encoder. The vector caches
are not committed; their hashes and the pinned public corpus hashes are in
`results/joint_mteb_router_pilot.json`.

Run with the same local caches using:

```powershell
python -m atlas.benchmarks.joint_mteb_router --repeats 3 --output atlas/benchmarks/results/joint_mteb_router_pilot.json
```

The combined unit suite command is:

```powershell
python -m unittest -v atlas.tests.test_transport atlas.tests.test_transport_budget atlas.tests.test_moments atlas.tests.test_joint_mteb_router
```

Result: 19 tests passed.
