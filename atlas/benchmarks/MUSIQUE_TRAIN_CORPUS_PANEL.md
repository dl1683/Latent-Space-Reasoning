# MuSiQue train-corpus joint-router panel

**Result:** a graph built over a query-blind train-split corpus improves over
its centroid seed-only route and eight degree-matched shuffled graphs. It is
not the strongest retrieval method: dense+BM25 reciprocal-rank fusion (RRF)
has higher support recall with the same ten final source opens, and iterative
PRF is also higher while making five additional verified feedback reads.
True-graph transport finds no extra content-word zero-overlap supports beyond
the shuffled controls. This is useful evidence about a corpus index, not a
learned joint encoder, reader result, or Gate 4a pass.

## Frozen corpus and late query panel

The source universe is every distinct title-plus-paragraph record found in the
complete official MuSiQue-Ans train split from the [official MuSiQue release](https://github.com/StonyBrookNLP/musique/blob/main/download_data.sh) (CC BY 4.0). The train file was processed and its
source manifest frozen before the dev query/qrel file was opened. The dev
candidate paragraphs and their vectors were not added to the index. The
separate dev embedding cache contains vectors for those paragraphs, but this
panel reads only its 2,417 query vectors.

| Item | Value |
|---|---:|
| Train questions / candidate rows | 19,938 / 398,724 |
| Deduplicated train corpus records | 84,559 |
| Corpus JSONL bytes | 47,031,319 |
| Dev queries / positive support occurrences | 2,417 / 6,404 |
| Support occurrences present in train corpus | 2,061 / 6,404 (32.18%) |
| Queries with any support present | 1,485 / 2,417 |
| Queries with every support present | 164 / 2,417 (6.79%) |
| Fully covered 2 / 3 / 4-hop queries | 131 / 31 / 2 |

The final file audit reproduces **2,061** reachable support occurrences from
the exact pinned train and dev files. This corrects the preliminary 2,062
estimate in the in-progress protocol note. Support-present recall uses the
2,061 in-corpus support occurrences as its micro denominator; its macro view
averages only the 1,485 queries with at least one support in the corpus. The
full-dev metrics count every absent support as a miss. Complete-set results
are also shown for the pre-outcome 164-query fully covered subset.

The corpus is pinned by train SHA-256
`83a75b1e11e4e9bb8f8308e72ac40ca617ae4431b3a0d955b61cab259248490a`.
The late dev query/qrel file is pinned by SHA-256
`15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b`.
The source manifest is SHA-256
`b2bff1e7de4a645dcb746e8c514619a143c287b8d39baac320e6b54b4d062458`;
the query-panel manifest is SHA-256
`07a71be7130fe226124ef008a333ae5fedbdf6c24d27f2e78d42c4fb19f3edbb`.

## Representation and protocol

Train documents and dev queries use the pinned
[`Qwen/Qwen3-Embedding-0.6B` model](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B), revision
`97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`, with the instruction
`Given a multi-hop question, retrieve all passages needed to answer it.`
Vectors are 1,024-dimensional, BF16-encoded, last-non-padding-token pooled,
and L2-normalized. No paragraph was truncated. The train corpus encoding took
1,118.33 seconds on an NVIDIA GeForce RTX 5070 Laptop GPU and peaked at
4,567,331,840 CUDA bytes. Dev query encoding took 7.14 seconds and peaked at
4,459,915,776 CUDA bytes. The train embedding run predates the branch's
fail-closed thermal guard; the GPU temperature was manually sampled at
83–86 C, but no complete automated temperature trace was recorded.

The routes are exact centered dense ranking, BM25, dense/BM25 RRF, iterative
dense/BM25 PRF, centroid route, centroid seed top 10, and centroid-seeded true
graph transport. Eight controls use directed degree-preserving double-edge
swaps; each preserves per-node in/out degree and the edge-weight multiset in
each source row. Their random seeds and accepted swap counts are in the JSON
receipt. Qrels do not affect corpus selection, vector encoding, centroid
construction, or graph construction.

Every route returns ten final pointers per query. Each of the 15 arms has its
own copy of the frozen corpus file and a separate `OpenLedger` per query. Each
returned record is reopened from disk and checked by record SHA-256, document
ID, and text SHA-256 before it reaches qrel scoring. The iterative arm also
reopens up to five BM25-selected feedback passages through its ledger; only
verified returned bytes reach PRF. BM25 ranking itself is in-memory index
work. Thus the final-pointer budget is matched, while total opens and bytes
are not: iterative PRF uses 36,255 reads versus 24,170 in each other arm. The
receipt reports this cost separately rather than calling total opens matched.

All attempted opens were verified; there were no rejected reads or budget
denials. The audit time is included in the 944.83-second panel runtime. Across
all arms, the runner attempted 374,635 opens. The OpenLedger's byte count is
the actual bytes returned by file reads; OS page-cache state is not measured.

## Retrieval results

Recall columns use top 10 final pointers. “Full micro” counts all 6,404 support
occurrences, including the 4,343 absent from the train corpus. “Present
micro” conditions on the 2,061 reachable support occurrences. Complete-set
counts are out of the 164 queries whose every support was already in the
corpus before retrieval.

| Arm | Full macro recall | Full micro recall | Present micro recall | Complete, covered queries | Verified opens / bytes |
|---|---:|---:|---:|---:|---:|
| Centered dense | 17.35% | 16.22% | 50.41% | 54/164 (32.93%) | 24,170 / 16.60 MB |
| BM25 | 13.74% | 12.80% | 39.79% | 32/164 (19.51%) | 24,170 / 15.36 MB |
| Dense+BM25 RRF | **17.77%** | **16.80%** | **52.21%** | 49/164 (29.88%) | 24,170 / 16.27 MB |
| Iterative dense/BM25 PRF | 17.55% | 16.58% | 51.53% | 49/164 (29.88%) | 36,255 / 24.49 MB |
| Centroid seed top 10 | 14.19% | 13.23% | 41.10% | 35/164 (21.34%) | 24,170 / 16.69 MB |
| True centroid-seeded graph | 15.79% | 14.69% | 45.66% | 47/164 (28.66%) | 24,170 / 16.71 MB |
| Degree-matched shuffled graph mean | 14.24% | 13.28% | 41.25% | 35.6/164 (21.72%) | 24,170 / 16.70 MB |

On the full panel, true-graph transport finds 941/6,404 supports and completes
47/2,417 support sets. On the covered subset it completes 47/164. The eight
shuffles average 7/683 content-word zero-overlap supports, exactly the true
graph's count; the true graph therefore has no observed zero-overlap advantage
over shuffled topology in this split.

Paired 20,000-replicate query bootstrap contrasts:

| True graph minus | Delta | 95% query-bootstrap interval | Reading |
|---|---:|---:|---|
| Centroid seed, full macro support recall | +1.60 pp | [+1.25, +1.97] pp | Graph transport helps over seeds |
| Mean shuffled topology, full macro support recall | +1.55 pp | [+1.20, +1.90] pp | Real topology helps over degree controls |
| Centroid seed, complete-support rate | +0.50 pp | [+0.25, +0.79] pp | More complete sets than seed-only |
| Mean shuffled topology, complete-support rate | +0.47 pp | [+0.22, +0.76] pp | More complete sets than shuffled graphs |
| Iterative hybrid, full macro support recall | −1.76 pp | [−2.38, −1.15] pp | Graph is lower |
| Iterative hybrid, support-present macro recall | −5.62 pp | [−7.59, −3.65] pp | Graph is lower; PRF also spends five more reads |

RRF is the strongest route in the equal ten-final-pointer comparison by both
full macro and micro recall. Its point estimates exceed the true graph by
1.98 and 2.11 percentage points, respectively; a paired CI against RRF was
not registered in this run. The graph's useful result is narrower: its
topology adds measurable retrieval value over centroid seeds and degree-
matched shuffles. That does not make graph transport the best general index
route, nor show that it discovers missing information in a shared latent
space.

## Scope and next experiment

This is a query-blind source-selection and retrieval experiment using a
pre-existing text embedder. It does not train a joint corpus encoder or a
reader, demonstrate answer quality, test corpus revision/withdrawal, or
establish a maintained latent world. The official split prevents this panel
from selecting its corpus using dev queries or qrels, but cannot rule out
overlap between public evaluation text and the embedder's pretraining data.
The previous 21,100-document dev-corpus receipt remains unchanged and should
not be pooled with this train-only result.

The next corpus-index experiment should keep the train-only split and compare
RRF, exact dense retrieval, graph seeds/transport, and an iterative route under
the same **total** OpenLedger-call budget, with the feedback passages counted
inside that budget. It should also preserve per-query source identities so all
primary contrasts, including graph versus RRF, have paired query-bootstrap
intervals. Run the same protocol on a second domain before making a
cross-corpus claim. Gate 4a remains open pending equal-budget downstream search
and blinded grounded-answer evaluation.

## Receipt and reproduction

Result pin: `892619ec34c134c09508822f`

Result JSON SHA-256:
`dca30c0f8b7fe716294317b7ba18df911a117905694bb7e99d7dad63c2633990`

Combined embedding-cache pin:
`541b573cd506d439052d79ddc8ff2b3daf7335890eef414c8f93d8af78f67435`

The JSON receipt is
[`results/musique_train_corpus_dev_joint_router_panel.json`](results/musique_train_corpus_dev_joint_router_panel.json).
The source JSONLs and generated NPZ caches remain in the local temporary
directory; they are not committed to the repository. Rebuild the train cache
and run the panel with the same source bytes and model pin:

```powershell
python -m atlas.benchmarks.embed_musique_train_corpus `
  --input <musique_ans_v1.0_train.jsonl> `
  --output <train_embeddings.npz> `
  --device cuda

python -m atlas.benchmarks.musique_train_corpus_panel `
  --train <musique_ans_v1.0_train.jsonl> `
  --dev <musique_ans_v1.0_dev.jsonl> `
  --train-embeddings <train_embeddings.npz> `
  --dev-query-embeddings <dev_query_embeddings.npz> `
  --source-store <temporary_source_store> `
  --output atlas/benchmarks/results/musique_train_corpus_dev_joint_router_panel.json
```
