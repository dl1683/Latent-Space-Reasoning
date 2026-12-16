# A small directory for a larger 8B vector bank

The directory chooses which full vectors to fetch before opening any
source. It uses 64 bytes per document plus shared codebooks and title
edges. **Keep the backing vector bank.** The directory is an additional
index and the retrieval callback must use the same pinned source order.
The query path requires NumPy. Only the build imports the repository's
spherical clustering routine.

```python
from atlas.benchmarks.portable_directory import build, Directory

blob, digest = build(rows, links, bank_digest=bank_digest)
directory = Directory(blob, digest=digest, bank_digest=bank_digest)
ranking = directory.route(query, lambda ids: rows[ids])
positions = directory.plan(ranking, sizes, limit=8, max_bytes=4096)
```

Pin the SHA-256 of the ordered manifest and its vector bank independently,
including the encoder contract in the manifest for deployment. The
directory checks the provided digest strings against the snapshot. The
caller must authenticate the backing store, gather the requested rows
in order and verify each suggested source against the manifest. The
callback can use a memory-mapped matrix. It receives 96 positions, then
at most 32 more. No request needs a full dense similarity scan.

## Mixed-corpus replay

Use the six 2Wiki TRAIN groups from embedding_anchor_navigation.pooled
as two banks (first five together, sixth separately) and the MuSiQue
development TRAIN bank used in [the portable replay](portable_route_replay.md).
These are previously examined questions. Run
`portable_directory_replay.replay(dict(fit400=first, sixth=last, mu80=mu))`.
All 6,094 bodies are distinct. Sort globally by body SHA-256, rebuild
heading mentions over the union, and use the original Qwen3-VL-Embedding-8B
NF4 pooled rows and 560 question vectors. No panel IDs, follow-up vectors,
question labels or answer strings enter the builder or router.

Normalize source rows, subtract the corpus mean, then split each residual
into 64 blocks of width 64. In each block reuse the spherical k-means
implementation in joint_mteb_router with 64 clusters, seed 27 plus block
index and 12 iterations. Store the mean residual vector for each group
and one byte per assignment. The shared mean contributes the same score
to every source and cancels in ranking. The snapshot took 1,473,880
bytes and about 3.8 seconds to build on one CPU thread. The separate
float32 bank occupies 99,844,096 bytes. Reading 128 rows transfers
2,097,152 vector bytes before any storage overhead. This experiment
measures rows accessed, not end-to-end latency.

For plain routing, take the first 128 approximate positions and rerank
by exact cosine. Linked routing reranks 96 first and uses the top eight
to prioritize title neighbors in approximate order for the final 32,
filling leftover positions by approximate rank. Shuffled routing permutes
these destinations with seed 27. The codes arm skips exact rescoring.
The full scan retains the full ranking for reads. All arms protect the
first affordable source, try one of its title neighbors, then one
[multi-title vote](embedding_phrase_route.md) and resume their ranking.
Each uses a fresh eight-call, 4,096-byte ledger with verified whole reads.

| Arm | Full vectors scored | Same top as full | All supports in top 128 | Complete verified sets | Calls | Bytes |
|---|---:|---:|---:|---:|---:|---:|
| Full scan | 6094 | 560 | 463 | 434 | 4387 | 1663894 |
| Codes only | 0 | 218 | 352 | 123 | 4381 | 1567221 |
| Plain | 128 | 539 | 352 | 308 | 4383 | 1614417 |
| Shuffled | 128 | 539 | 348 | 306 | 4380 | 1615289 |
| Linked | 128 | 541 | 421 | 349 | 4369 | 1641946 |

Linked recovered 42 verified sets and lost one against plain. Against
full scan it gained two and lost 87. **Every one of those 87 losses
omitted evidence from the candidate pool**, including 71 with the same
first choice. On 2Wiki the linked arm completed 305/480 versus 381/480
full scan. MuSiQue gave 44/80 versus 53/80. The directory can suggest a
starting point, but using it as a hard search boundary loses too much
evidence. A better final ranker alone cannot fix those 87 losses.

[Paired outcomes](portable_directory_replay.csv) use zero-based panel
ordinals. The same column compares first ranked positions before budget
checks. Lead measures whether that position is a support. Eight and pool
measure all-support inclusion before planning. Full requires verified
reads. Off counts bytes outside annotated supports.

## Let the harness bring its search results

The directory now accepts an external ranking. Map search hits to the
same pinned source positions and pass the best first. The caller owns
the search service, manifest alignment and actual source verification.

```python
ranking = directory.route(query, gather, search=search_positions)
positions = directory.plan(ranking, sizes, limit=8, max_bytes=4096)
```

The router alternates directory and external positions, directory first,
keeping the first occurrence of each. It consumes at most 128 search
hits. It gathers 96 vectors in that order, then prioritizes title
neighbors from the best eight for the remaining 32 positions as before.
For an independent comparison, directory.rerank(query, gather, order)
accepts a complete source permutation without consulting the codes.

### Replay with the existing BM25 implementation

Use the banks above and supply `questions=questions` to replay, mapping
each panel to the original question texts in bank order. The run checked
source bytes and support positions against the public panels. Build
joint_mteb_diffusion.BM25Index once over the same globally sorted,
complete sources. Score original question tokens without expansion.
The hybrid takes only positive hits. The BM25 proposal control ranks
the whole inventory by BM25 with stable source-order ties, then uses
the same exact 8B reranking and title routing. All restricted arms score
128 distinct full vectors. All policies use the same final title-aware
read planner. Hybrid plain skips title expansion during candidate
generation only. BM25 touches 7,344,025 postings over 560 questions.
Its separate index and compute are additional costs outside the 1.47 MB
directory and vector budget. This experiment makes no speed claim.

| Proposals | Same first as scan | All supports in 128 | Verified 2Wiki /480 | Verified MuSiQue /80 | Total /560 | Calls | Bytes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full scan | 560 | 463 | 381 | 53 | 434 | 4387 | 1663894 |
| Directory + links | 541 | 421 | 305 | 44 | 349 | 4369 | 1641946 |
| BM25 + links | 554 | 513 | 388 | 51 | 439 | 4351 | 1684160 |
| Hybrid plain | 558 | 451 | 339 | 51 | 390 | 4363 | 1636112 |
| Hybrid + links | 558 | 533 | 383 | 52 | 435 | 4348 | 1660039 |

Hybrid + links recovered 86 of the 87 original losses against a full
scan. Compared directly with the scan it gained three and lost two.
Compared with the directory + links it gained 88 and lost two.

**Candidate coverage and verified coverage favor different policies.**
Against the BM25 proposal control the hybrid gained 21 complete pools
and lost one. At read time it gained ten complete sets and lost 14.
Thirteen of those 14 losses still had every required source in the
hybrid pool. Those cases require a better choice of reads within the
budget. The BM25 proposal control remains the stronger aggregate
verified result here. These are familiar TRAIN questions. The hybrid
experiment followed inspection of the initial misses.

Join [search results](portable_directory_search.csv) to the original
outcomes by panel and ordinal. The lexical columns are the BM25 proposal
control with 8B reranking. Hybrid uses title expansion. Postings counts
the BM25 work per query. Pool always evaluates the first 128, even
though the full scan can plan reads beyond that cutoff.
