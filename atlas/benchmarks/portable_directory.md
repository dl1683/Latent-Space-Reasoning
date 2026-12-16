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
