# Bounded fusion on the mixed 8B corpus

The [engine replay](embedding_engine_fusion.py) calls Atlas.orient
at cec60550 with the same 6,606 public TRAIN documents as the
[compressed index comparison](portable_subspace.md). Use the three
prose banks in fit400, sixth and mu80 order plus the cosqa bank.
Supply original question strings in bank order. Check source bytes
and target positions against the original panels before scoring.

```python
rows = list(replay({**banks, "cosqa": code}, questions,
                   {data[k] for k in changed}))
```

Here data and changed come from code_panel. Columns refer to zero-based
ordinals. A hit requires verified whole reads of every labeled source.
The two altered code targets count as misses. All questions have been
examined previously. The comparison does not use the repository
behavioral tasks.

Build a tokenization-v3 snapshot with one unit per document, body SHA-256
as source ID and no source context prefix. Use the cached unit-normalized
Qwen3-VL-Embedding-8B NF4 pooled vectors as both routing and single
multivector rows. Each question uses its one frozen embedding. Strip
outer whitespace for lookup and lexical search. Supply that same text
as an explicit subquery to suppress automatic splitting. Set k=16,
hybrid_bm25 and evidence_set true and diversify_cad21 false for both
fusion modes. No additional model calls or text generation.

Read the first eight affordable proposals within 4,096 bytes. For each
linked arm keep the first four proposals and add up to two unique heading
destinations by strongest mention weight. Resume the original order
without duplicates. Cap both calls and bytes at that mode's actual
unlinked spend **per question**. Pool counts all 16 proposals plus
any new destinations before cost checks. The two fusion modes share
nominal caps but can spend different amounts.

| [Mode](embedding_engine_fusion.csv) | Complete pool | 2Wiki /480 | MuSiQue /80 | CoSQA /160 | Verified /720 | Calls | Bytes |
|---|---:|---:|---:|---:|---:|---:|---:|
| rrf | 501 | 227 | 28 | 104 | 359 | 5,739 | 1,643,710 |
| bounded_rrf | 560 | 299 | 43 | 149 | 491 | 5,722 | 1,801,516 |
| rrf with links | 564 | 257 | 32 | 104 | 393 | 5,652 | 1,621,440 |
| bounded_rrf with links | 657 | 364 | 48 | 149 | 561 | 5,622 | 1,770,138 |

Bounded gained 151 and lost 19 vs rrf. Of those gains 54 required
evidence outside the rrf pool, while 97 had a complete rrf pool.
Bounded spent 157,806 additional bytes overall. Adding heading links
to bounded gained 74 and lost four. Of the 74 gains, 61 required
evidence outside the bounded top 16 and 13 were already in the pool.
The paired link changes were +67/−2 on 2Wiki, +7/−2 on MuSiQue and
zero on code. The engine comparison illustrates different failure modes
for candidate selection and ordering. Heading links are explicit corpus
structure. Their success here cannot establish native attention gains,
answer quality or transfer to unanchored repository questions.

## Match every method to the original rrf spend

Pass `matched=True` to the same replay. Each arm gets a fresh ledger
capped at the calls and bytes actually spent by rrf on that question.
The [comparison](embedding_engine_matched.py) preserves the two engine
rankings and the heading expansion above. Reorder uses Directory.plan
on just the 16 bounded proposals. Index uses the fixed sign directory
and block4 store on the same frozen document rows. Hybrid interleaves
the 16 bounded positions with the index proposals before linked
refinement. Index and hybrid each fetch 128 distinct compressed rows,
then use Directory.plan. The hybrid additionally runs the engine.
These are source-read comparisons. Vector traffic, CPU time and index
sizes differ. A deployment would supply its own read caps.

| [Matched replay](embedding_engine_matched.csv) | Complete pool | 2Wiki /480 | MuSiQue /80 | CoSQA /160 | Verified /720 | Calls | Bytes |
|---|---:|---:|---:|---:|---:|---:|---:|
| rrf | 501 | 227 | 28 | 104 | 359 | 5,739 | 1,643,710 |
| rrf with links | 564 | 257 | 32 | 104 | 393 | 5,652 | 1,621,440 |
| Bounded | 560 | 280 | 39 | 148 | 467 | 5,268 | 1,551,025 |
| Bounded with links | 657 | 334 | 44 | 148 | 526 | 5,231 | 1,557,023 |
| Reorder | 560 | 287 | 42 | 148 | 477 | 5,170 | 1,558,547 |
| Index | 684 | 323 | 47 | 153 | 523 | 4,936 | 1,571,362 |
| Hybrid | 690 | 325 | 47 | 154 | 526 | 4,948 | 1,571,562 |

Relative to rrf, bounded gained 127 and lost 19. The net gain shrank
from 132 to 108 at matched caps. Adding heading links to bounded gained
62 and lost three. Fifty of those 62 gains needed a source outside the
bounded top 16. Adding engine proposals to the index gained five and
lost two against the index alone.

Hybrid and bounded with links tied in aggregate. Each won 53 cases
against the other. On all 53 hybrid losses its pool already contained
all labeled evidence. On 51 of the 53 losses by bounded with links its
pool was also complete. These 104 cases had a feasible set under the
common caps because the other method actually opened it. The union
of 579 successes uses hindsight. It is an opportunity for testing
selection policies on fixed candidates, not an executable result.
