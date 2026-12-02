# MuSiQue full-dev joint-router pilot

**Result:** a corpus graph improves on a centroid-only route, but this run does
not support promoting graph transport as the default M1 route. It loses to
iterative dense/BM25 retrieval on overall support recall, and its zero-overlap
gain over that baseline is also present in degree-matched shuffled graphs.
The largest failure occurs after the graph has already placed supports in its
frontier: the final top-10 MaxSim selection discards most of them.

This is one public prose-domain receipt. It is not a three-domain Gate 1 pass,
an answer-quality result, or evidence that the in-process custody seam is a
persistent `orient()`/`maintain()` implementation.

## Question and data

The test asks whether query-blind dense-plus-rare-IDF graph transport can
recover complete multi-hop support sets with the same ten verified pointers as
exact dense search, iterative dense/BM25 reseeding, centroid seeds, and
degree-matched shuffled graphs.

The input is `musique_ans_v1.0_dev.jsonl`, pinned by SHA-256
`15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b` (30,439,728
bytes). The official MuSiQue repository identifies the data as CC BY 4.0 and
provides `musique_v1.0.zip` through its [download script](https://github.com/StonyBrookNLP/musique/blob/main/download_data.sh).
The local input used here was pinned byte-for-byte; the archive itself was not
re-downloaded during this run.

| Count | Value |
|---|---:|
| Questions | 2,417 |
| Deduplicated title-plus-paragraph documents | 21,100 |
| Complete positive support records | 6,404 |
| Questions with 2 / 3 / 4 supports | 1,252 / 760 / 405 |
| Candidate paragraph rows before corpus deduplication | 48,315 |

The zero-overlap diagnostic uses Unicode `\w+` tokens, case folding, and the
pinned 318-word scikit-learn 1.9.1 English stopword list; the passage title is
included. Under this declared content-word definition, 683 positive supports
across 627 questions have no query-token overlap. This is a diagnostic subset,
not a new gold label. Keeping stopwords produces only 12 strict raw-token zero-
overlap supports across 12 questions, so the reported low-overlap result uses
the predeclared content-word definition; the strict subset is too small for a
useful separate comparison here.

## Frozen representation and route

The corpus and query vectors were independently encoded with
`Qwen/Qwen3-Embedding-0.6B`, revision
`97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`. The official [model card](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B)
lists a 0.6B parameter text embedder with up to 1,024 dimensions and
instruction-aware inputs. Queries used the fixed instruction
`Given a multi-hop question, retrieve all passages needed to answer it.`
Documents had no added instruction. Last-token pooling and L2 normalization
were used; the cache contains 1,024-dimensional BF16-generated vectors stored
as float32. No input was truncated.

The cache was generated on the NVIDIA GeForce RTX 5070 Laptop GPU using
PyTorch 2.15.0+cu132 and Transformers 4.55.4. Document encoding took 288.71 s,
query encoding 6.88 s, and peak allocated CUDA memory was 4,459,915,776 bytes.
The cache SHA-256 is
`0838a4542824f031dc6c22a6ba01fc640659fd8eaf2f02b322949fd25583ed82`.

The retrieval code then:

1. Subtracts the corpus-wide document mean from query and document vectors,
   then L2-normalizes them.
2. Builds 64 spherical centroids, routes to the four highest-scoring clusters,
   and takes the top 32 documents as transport seeds.
3. Builds each graph row from the union of 32 dense neighbors and up to 32
   rare-IDF lexical neighbors. Terms with document frequency above 64 are
   excluded from the sparse signatures. The final row has exactly 16 outgoing
   edges, scored by `0.5 * centered cosine + 0.5 * normalized rare-TF-IDF
   cosine`, then exponentiated with temperature 0.10.
4. Runs `atlas.transport.diffuse` with restart alpha 0.45, three steps, frontier
   cap 512, degree limit 16, and edge budget 24,576. Final selection uses the
   existing zero-quota direct MaxSim policy and returns ten pointers.
5. Creates eight directed double-edge-swap controls. Each accepts 675,200
   swaps while preserving every node's in-degree and out-degree and each
   source row's edge-weight multiset.

Qrels are used for reporting only, not vector, centroid, or graph construction.
Every arm returns ten distinct document IDs per question. Each pointer is
checked against the pinned in-memory source table and the SHA-256 of its UTF-8
title-plus-paragraph text. This verifies identity and the equal 10-open budget;
it does not measure disk or network source-open latency.

The run used Python 3.13.14, NumPy 2.5.4, Windows 11, and requested 24 BLAS/OMP
threads. The full seven-arm plus eight-shuffle evaluation took 561.14 s,
excluding embedding. It verified 362,550 returned pointers total, with
24,170 for each arm or shuffle replicate. No transport result was partial.

## Retrieval results

Support recall is reported both as macro-average per question and micro-average
over all annotated support passages. The zero-overlap column is micro recall
over the 683 declared content-word-zero supports. Complete-support rate is the
fraction of questions for which top 10 contains every annotated support.

| Arm | Macro support recall@10 | Micro support recall@10 | Complete-support rate@10 | Zero-overlap support recall@10 |
|---|---:|---:|---:|---:|
| Centered dense, all 21,100 docs | 60.45% | 57.48% | 25.98% | 7.76% |
| Iterative dense/BM25 reseeding | 58.47% | 55.67% | 22.59% | 2.49% |
| Centroid route / top 10 of its 32 seeds | 48.09% | 45.50% | 18.45% | 8.35% |
| True centroid-seeded graph | 54.82% | 51.59% | 23.50% | 7.61% |
| Degree-matched shuffled graph mean | 48.52% | 45.90% | 18.64% | 8.09% |

The centroid-only rows are identical by construction: the route takes the top
10 from its scored cluster candidates, and its 32 transport seeds are already
the top 32 of those same candidates. The explicit seed arm confirms the
comparison contract but is not an independent retrieval baseline.

Paired 20,000-replicate query bootstrap contrasts:

| True graph minus | Delta | 95% query-bootstrap interval | Reading |
|---|---:|---:|---|
| Iterative hybrid, macro support recall | -3.65 pp | [-4.69, -2.61] pp | Graph is worse |
| Iterative hybrid, micro support recall | -4.08 pp | [-5.13, -3.02] pp | Graph is worse |
| Iterative hybrid, complete-support rate | +0.91 pp | [-0.54, +2.40] pp | No clear difference |
| Iterative hybrid, zero-overlap support recall | +5.12 pp | [+3.47, +6.89] pp | Graph arm is higher |
| Shuffled topology, macro support recall | +6.30 pp | [+5.63, +7.00] pp | True topology helps vs shuffle |
| Shuffled topology, complete-support rate | +4.86 pp | [+3.98, +5.77] pp | True topology helps vs shuffle |
| Shuffled topology, zero-overlap support recall | -0.48 pp | [-1.78, +0.81] pp | No topology advantage |

The zero-overlap uplift over iterative hybrid is not evidence that the true
graph topology found those supports: the degree-matched shuffled graphs have
slightly higher mean zero-overlap recall (8.09%) than the true graph (7.61%),
with an interval spanning zero. The centroid-only route is also higher at
8.35%. The graph's topology does help general support retrieval over the
centroid and shuffle controls, but that improvement does not beat the stronger
iterative dense/BM25 baseline.

## Where support is lost

The true graph's funnel makes the current limit visible:

| Funnel stage | Micro support recall | Zero-overlap support recall |
|---|---:|---:|
| Seed plus candidate union | 84.74% | 66.76% |
| Seeds plus their selected outgoing edges | 77.01% | 52.27% |
| Multi-step reached set | 88.77% | 80.38% |
| Capped final frontier (mean size 512) | 80.57% | 62.52% |
| Final direct-MaxSim top 10 | 51.59% | 7.61% |

Transport reaches many low-query-overlap supports, but direct MaxSim top-10
selection discards almost all of that zero-overlap frontier. The frontier-to-
top-10 transition is therefore the largest observed loss. This is a useful
next diagnostic for an explicitly predeclared transport reservation policy;
any same-dev quota sweep must stay exploratory and cannot select the deployed
setting.

The index has 21,100 nodes and 337,600 directed edges. A packed CSR estimate
using 32-bit IDs, 32-bit weights, and 64-bit offsets is 2,869,608 bytes; the
benchmark stores Python mappings, so this is not measured resident memory.
True-graph transport examined 13,295 edges/query on average (p95 15,472), had
mean frontier size 512, and took 12.27 ms/query on average. Iterative hybrid
retrieval took 8.46 ms/query; exact dense scoring took 1.08 ms/query. Index
construction took 10.56 s across BM25, rare signatures, dense candidate rows,
edge selection, and centroids. These figures are machine- and implementation-
specific; at 21k documents, exact dense scanning is still inexpensive.

## Interpretation and next work

- Keep this graph as an optional frontier/orientation diagnostic, not the
  primary M1 final-pointer route. It beats centroid-only routing, but exact
  dense and iterative dense/BM25 are stronger on overall support recall.
- Do not train an M2 reader to compensate for this result. First test any
  alternate frontier-to-pointer policy on a separately pinned holdout, with
  the same downstream search budget and complete-support scoring.
- The graph gives no measurable zero-overlap advantage over degree-matched
  shuffle. Its low-overlap result appears to come from the centroid seed
  distribution, not semantic multi-hop topology.
- This is one prose dataset with 10 directly selected pointers. It does not
  test code or private logs, a harness's downstream search after `orient()`,
  `Publication.read` under concurrent maintenance, persistent restart, or
  atomic `maintain()` publication. Those remain separate M1 requirements.

## Reproduction and hashes

From the repository root, after obtaining the official JSONL and rebuilding
the cache with the CUDA-capable environment:

```powershell
$env:OPENBLAS_NUM_THREADS = '24'
$env:OMP_NUM_THREADS = '24'
python -m atlas.benchmarks.musique_gate1_pilot `
  --input <musique_ans_v1.0_dev.jsonl> `
  --embeddings <musique_ans_dev_qwen3_gpu_v1.npz> `
  --output atlas/benchmarks/results/musique_ans_dev_joint_router_pilot.json
```

Result pin ID: `ca55c960141acd66ea61a611`
Result JSON SHA-256: `9dd7caa6ad57e411b0f3f8de94df08a1c8e5c3a990a945a8bb41cb5abd75d43d`

The pin covers source and qrel bytes, embedding-cache bytes, model revision,
query instruction, and query/document ordering. The following code hashes
identify the executed implementation files:

| File | SHA-256 |
|---|---|
| `atlas/benchmarks/musique_gate1_pilot.py` | `9d91561ece19f4cb952fda921ec71777947c2be794ac5931cb921db766d031b6` |
| `atlas/benchmarks/nano_hotpotqa_multihop.py` | `d51cbdf3cf96465569e1151dc9094e2330835100942c4fdaf527e71a982accbd` |
| `atlas/benchmarks/joint_mteb_diffusion.py` | `11f4e953c19055b00dfcd59c04266c826a13771dc25fa5bf3fdaa37f07fd1aad` |
| `atlas/benchmarks/joint_mteb_router.py` | `9534f593d07879fae2934493d99f9aa79934fd9369018054e99802cc37078f59` |
| `atlas/transport.py` | `03f0dae3127c459e20bcd13b6269da29c9cbdf5af2967bd0f3ac1cc229a09a9a` |
| `atlas/benchmarks/embed_musique.py` | `a04d422ee343f2533c460069f4332fb562714838425528afed255d6afbed5b24` |
| `atlas/benchmarks/embed_nano_hotpotqa.py` | `1f696f395108ccfaa9082f77c26abb900c84e1917c50668ec1210972ca791635` |

Targeted verification run after the router fixes:

```powershell
python -m unittest -v atlas.tests.test_nano_hotpotqa_multihop atlas.tests.test_custody
```

Result: 15 tests passed. The tests cover deterministic graph construction,
degree-preserving shuffles, seed-score alignment, centroid dimensions,
support-weighted bootstrap behavior, and the fetched custody seam's concurrent
publication cases.
