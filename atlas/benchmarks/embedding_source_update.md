# Updating the resident source map

Use [SourceMapUpdater](embedding_source_update.py) to avoid sending unchanged
documents through the encoder after additions. Construct it **before** the
first change. It retains a private copy of the binary codes, center and
rotation, plus a digest layout for the current and center-setting sources.
It does not keep the dense vectors.

```python
from atlas.benchmarks.embedding_source_update import SourceMapUpdater

writer = SourceMapUpdater(bank, encode_documents)
atlas.maintain(add_or_edit_sources=new_items, persist_dir=directory)
bank, work = writer.refresh(atlas, all_current_sources)
pairs = bank.read(fresh_ledger, question, encode_query(question))
```

Use the same authorization and encoder as the [initial build](embedding_source_map.py).
The full corpus is verified and scanned for heading links at each refresh.
An added or edited source is encoded in full. Editing or removing an original
contributor forces a full refit. Pass `refit=True` to reset the center
explicitly. Export and restore the returned bank as usual. After restart a
new updater conservatively considers all restored sources contributors.
The caller must retire old private artifacts and replace the writer on any
authorization or encoder change. A failed refresh does not roll back Atlas.

## Measured additions

On the existing public TRAIN replay, start with the pooled 3,200 sources,
append the fifth 800 and then the 1,294 MuSiQue sources. The two updates
requested 863 and 1,342 span encodings, reusing 3,200 and 4,000 source rows.
The callbacks loaded cached Qwen3-VL-Embedding-8B outputs. They did not run
a fresh model. A second run took 4.72 and 7.03 s for refresh alone,
excluding Atlas maintenance. Peak Windows process working set through
building, updating and verifying was 1,176,981,504 bytes, including the
Python runtime, dataset loading, writer, Atlas and transient buffers. This
excludes the encoder. Serving vectors, center, rotation and sparse links
alone cost 2,772,644 bytes. The two sizes answer different questions.

For the same final generation a fresh fit changed 1.44% of code bits.
Link arrays matched. The incremental bank changed verified interval sets
on 102/400 2Wiki and 17/80 MuSiQue cases vs refit, with no change to
which questions had complete evidence. This is one growth order and
two additions. Edit and withdrawal behavior was tested on fixtures.

## Matched discovery audit

Use the 5,294-source replay, input order and labels in
[embedding_source_map](embedding_source_map.py). Collect the per-question
intervals from the incremental reader under `fixed` and a new fit under
`refit`. Call `embedding_map_audit.controls(data, cases)` on the same
merged corpus and `compare(labels, changed, baseline, maps, updates)` on
each dataset slice, with maps from the original replay. Every arm is
capped at eight verified opens and 3,072 bytes. The ordinary lexical
two-pass baseline and additional lexical + heading control were
[fixed before the control run](https://github.com/dl1683/Latent-Space-Reasoning/issues/6#issuecomment-7737201822).
Earlier aggregate scores were known. These are exploratory data.

[Reviewer audit](discovery_audit.py) counts a novel pair when even combining
both lexical arms' verified bytes cannot cover that question's labeled
intervals for the source. This union is retrospective. Retained counts
the same question-source identities as the full-precision discoveries.
All map arms include heading expansion. W/L is vs ordinary search.

| Data | Map | Complete | W/L | Novel pairs | Retained from float | Off-support bytes |
|---|---|---:|---:|---:|---:|---:|
| 2Wiki | Float | 320/400 | 75/32 | 61 | 61/61 | 652778 |
| 2Wiki | Rank 512 | 307/400 | 72/42 | 58 | 58/61 | 663655 |
| 2Wiki | Binary refit | 317/400 | 74/34 | 61 | 61/61 | 659875 |
| 2Wiki | Binary incremental | 317/400 | 74/34 | 61 | 61/61 | 661010 |
| MuSiQue | Float | 50/80 | 16/4 | 25 | 25/25 | 167846 |
| MuSiQue | Rank 512 | 48/80 | 15/5 | 23 | 23/25 | 168613 |
| MuSiQue | Binary refit | 52/80 | 18/4 | 26 | 24/25 | 167147 |
| MuSiQue | Binary incremental | 52/80 | 18/4 | 26 | 24/25 | 167326 |

Ordinary search completed 277 sentence sets on 2Wiki and 38 paragraph
sets on MuSiQue. Where it already covered one support but missed another,
the incremental map completed 70/115 and 16/33. It recovered 109 and 30
previously unopened supports, finished 4 and 0 partial ones, and lost
48 and 6 previously covered supports. Of its novel pairs, 57 and 26 were
untouched by both lexical controls. It spent 3,008 calls / 1,042,578 bytes
and 548 calls / 228,699 bytes respectively. Ordinary off-support byte
counts were 681,220 and 171,687. These controls do not isolate implicit
reasoning from dense matching or explicit links. No answer generation
was graded.
