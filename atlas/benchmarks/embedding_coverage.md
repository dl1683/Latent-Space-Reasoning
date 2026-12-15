# Does a joint corpus snapshot help choose what to read?

This is a harness component. Each question gets a single embedding. The
selector compares complete affordable plans before opening any source.
It does not require a decoder, labels or a second query. It cannot find
a source that no plan proposes.

```python
from atlas.benchmarks.embedding_coverage import CoverageSelector
from atlas.benchmarks.verified_opens import OpenLedger

# Bind rank once using native_session.bind_embeddings with
# mode="joint_then_centered", or use a paired full-width ContextRanker.
selector = CoverageSelector(rank)
# Each value is an ordered iterable of pointers from the same snapshot.
proposals = {"base": base, "bridge": bridge}
ledger = OpenLedger(paths, 3, 3072)
name, verified = selector.read(ledger, question, vector, proposals)
```

Supply a fresh ledger and the vector for that question. Only the chosen
plan is read. Duplicates and spans too long for the remaining budget are
skipped. Use `plan(vector, proposals, max_opens=3, max_bytes=3072)` for
just the name and pointers. The score is the ridge reconstruction gain
bᵀ(I + XXᵀ)⁻¹b for normalized packed rows X and b = Xq. Negative directions
also count. This measures geometric coverage and can reward redundant rows.
It does not establish that the text supports an answer.

## Matched comparison

Use the pinned TRAIN files, chat prompts and Qwen3-VL-Embedding-8B NF4
recipe in [embedding_2wiki](embedding_2wiki.py). With document and query
callbacks returning float32 vectors in input order, call
`embedding_search_seeds.replay(*panel, docs, query, coverage=True)`.
Use these three panels separately.

* `embedding_search_seeds.pooled_train(wiki, musique_train)` (320)
* `native_musique_navigation._panel(musique_train, 0, development=True)` (80)
* `embedding_2wiki.coverage_panel(wiki, musique_train)` (80 new)

The first two were previously examined. The [frozen transfer](https://github.com/dl1683/Latent-Space-Reasoning/issues/6#issuecomment-7735539218)
extends the hash-ordered candidate prefix from 2048 to 4096 while retaining
the exclusions through the first 320 eligible questions. No overlap with
those four groups by source ID, normalized title, body or question. The
800 sources yield 863 spans. There are 67 two-source and 13 four-source
questions. No spans were truncated. The transfer used at most eight inputs
and 850 padded tokens per batch.

The actual call and byte counts of lexical two-pass search cap every arm
on each question. Base is two-pass search seeded by centered + lexical
fusion, replanned separately at each k. In tie order compare base, its
lead plus one phrase neighbor, its lead plus a two-edge walk, and at eight
calls also four protected leads plus weighted proposals. Resume the base
order and then the fused pool. Only the selector's scoring rows change
between centered and joint (shared rank 512, int8). This tests joint
processing of independently encoded rows. It does not use native joint KV.

Counts require complete verified bytes of every unchanged supporting
source. Offline scoring reads each alternative on its own ledger.
Shuffle is the expected count when reassigning the joint choices randomly
within each panel while retaining their frequencies. Oracle counts questions
where at least one proposal works and uses labels only for evaluation.

| Questions | Cap | Base | One | Walk | Weighted | Center | Joint | Shuffle | Oracle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Previous 400 | 3 | 168 | 116 | 65 | — | 176 | 177 | 152.28 | 187 |
| Previous 400 | 8 | 255 | 260 | 246 | 267 | 264 | 265 | 258.51 | 280 |
| Fresh 80 | 3 | 38 | 28 | 18 | — | 39 | 39 | 35.50 | 39 |
| Fresh 80 | 8 | 54 | 52 | 52 | 55 | 55 | 55 | 53.84 | 57 |

| Questions | Cap | Joint wins/losses vs base | vs center | vs weighted | Joint opens/bytes | Base opens/bytes |
|---|---:|---:|---:|---:|---:|---:|
| Previous 400 | 3 | 12/3 | 2/1 | — | 1188 / 437816 | 1190 / 452418 |
| Previous 400 | 8 | 19/9 | 2/1 | 6/8 | 3072 / 1110731 | 3070 / 1114198 |
| Fresh 80 | 3 | 1/0 | 0/0 | — | 240 / 92205 | 240 / 95626 |
| Fresh 80 | 8 | 2/1 | 0/0 | 1/1 | 626 / 220196 | 623 / 221495 |

On the fresh group the joint selector chose base/one/walk 68/4/8 times
at three calls and base/one/walk/weighted 27/9/13/31 times at eight.
Both selectors completed the same questions at both budgets. At eight,
weighted alone recovered seven of the thirteen four-source sets, joint
six and base five. At three, neither selector can improve on these
proposals even with labels. Improving the proposal pool has more room
than fitting this selector. Keep the default unchanged. This comparison
excludes encoding and ranking costs and measures no generated answers.
