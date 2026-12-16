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
