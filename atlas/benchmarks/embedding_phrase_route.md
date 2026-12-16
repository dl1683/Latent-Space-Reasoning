# Which sources should send the harness to another source?

The [8B frontier](embedding_verified_frontier.md) used title mentions
from the first verified source. A second plausible source may point to a
different part of the corpus even before the harness spends a read on it.
Use the same question plus verified follow-up cosine sum. Take the first
eight sources by that score, including any already opened, as seeds.
Seed at rank r contributes 1/r divided evenly among its title neighbors.
Sum contributions at each destination. Break ties by fused score, then
source order. This uses only precomputed links and source scores.

For a harness with an aligned symmetric CSR title graph and frozen source
positions, keep the original lead and any initial title promotion. Before
resuming fused order, try one more verified read if a call remains.

```python
from atlas.benchmarks.embedding_phrase_route import title_order

ranking = title_order(question_cosines + followup_cosines, graph)
candidate = next((int(i) for i in ranking
                  if i not in opened and sizes[i] <= remaining_bytes), None)
```

The caller still owns source binding, verification and budgeting.
The title function does not require constructing the phrase index.

## Paired verified reads

Replay the same 209 2Wiki and 71 MuSiQue TRAIN questions at the original
per-question text call and byte caps. Count complete annotated source
sets, with gains/losses relative to the lead-title policy. The phrase
arm propagates the same reciprocal rank weights over the existing
PhraseGraph built on whole sources. Lead-only uses just its lead row.
Permuted substitutes fixed random seed identities. Masked removes
seed-to-title edges from the phrase weights without renormalizing.
Multi-title and masked were added after seeing the phrase results.

| Policy | 2Wiki full (gain/loss) | MuSiQue full (gain/loss) | Total calls | Total bytes |
|---|---:|---:|---:|---:|
| Lead title + fused | 156 | 58 | 2176 | 806401 |
| Direct projection | 161 (6/1) | 58 (3/3) | 2132 | 799388 |
| Multi-title | 165 (14/5) | 59 (1/0) | 2136 | 793783 |
| Phrase | 161 (11/6) | 57 (0/1) | 2140 | 793650 |
| Masked phrase | 150 (1/7) | 57 (0/1) | 2148 | 790995 |
| Lead-only phrase | 150 (0/6) | 56 (0/2) | 2142 | 785193 |
| Permuted phrase | 145 (1/12) | 54 (0/4) | 2093 | 776314 |

Multi-title beats direct projection on 19 questions and loses 14.
Only two phrase successes were missed by all three of lead title,
direct projection and multi-title. Both were on 2Wiki. This is a
stronger explicit graph control for future joint embeddings. The data
are familiar and cache-selected. Neither transfer nor improved answer
accuracy has been established.

## Did any new evidence enter the proposal pool?

Start with the 41 and 13 affordable misses lacking a direct title edge
from the lead to missing evidence. Exclude the entire lead-title read set.
Take the union of the first eight remaining fused and first eight remaining
direct proposals, each individually affordable after the lead. Assess the
union by actual source identity, allowing different lists to cover different
supports. Still incomplete on 26 and 5 questions, missing 27 and 5 sources.
Each method can add eight different proposals outside that union. This
diagnostic uses labels after ranking and assumes replacement in hindsight.
No additional bytes were opened for it.

| Extension | 2Wiki completed /26 | MuSiQue completed /5 |
|---|---:|---:|
| Phrase | 24 | 0 |
| Multi-title | 22 | 1 |
| Masked phrase | 3 | 0 |
| Lead-only phrase | 0 | 0 |
| Permuted phrase | 0 | 0 |
| Deeper fused | 0 | 1 |
| Deeper direct | 2 | 1 |

In 22 of 26 2Wiki cases and zero of five MuSiQue cases at least one
missing support in the original lead-title plan was linked from a top
eight seed. Thus a lead-only shortcut exclusion leaves many explicit
connections. Zero-mass destinations fall back to fused order, including
the MuSiQue multi-title extension when no missing target has an edge.
Use the stronger control before attributing a recovery to latent structure.

## Reproduce

Use the [frontier inputs](embedding_verified_frontier.md#replay) and
join [route outcomes](embedding_phrase_route.csv) to
[baseline outcomes](embedding_verified_frontier.csv) by panel and ordinal.
The original baseline columns reproduced exactly on all 280 rows.

```python
from atlas.benchmarks.embedding_phrase_route import PhraseRoute, audit_routes

route = PhraseRoute(bank[0])
records = list(replay(bank, [q for q, _ in cases], lookup, residual=True, route=route))
rows = list(audit_routes(panel, records))
```

Expansion fields are blank outside affordable lead-title misses. Filter
on baseline missing_link = 0 and outside > 0 for the second table.
pool_size counts distinct independent proposals. outside counts missing
sources beyond that pool. Each left column counts those still missing
after expansion. title_reachable counts missing sources from the original
lead-title plan connected to any seed, including sources in the pool.
