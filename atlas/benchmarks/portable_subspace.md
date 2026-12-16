# A shared low-rank index for code and prose

The [NumPy reader](portable_subspace.py) can rank the whole snapshot
without retrieving the original vectors. The optional second pass
requires a backing store in the same order.

```python
from atlas.benchmarks.portable_subspace import Subspace, build

blob, digest = build(rows, bank_digest=pin)
reader = Subspace(blob, digest=digest, bank_digest=pin)
shortlist = reader.order(query)[:128]
refined = reader.rerank(query, gather, count=32, keep_tail=True)[:128]
```

Pin the ordered source manifest, bank and encoder identity at the host.
Keep the blob digest independently. The callback returns the requested
full-width rows in order. Rebuild on corpus changes. Both rankings
return positions. Verify source bytes before using them as evidence.

Start with unit 4,096-dimensional Qwen3-VL-Embedding-8B vectors. From a
seed-27 Gaussian matrix, apply two iterations of Xᵀ(XA) and reduced QR
on centered source rows X. Quantize each of 256 basis directions to
signed bytes with a float32 scale. Project all unit sources with that
decoded basis, subtract the common projected mean, then quantize each
source with its own scale. The omitted mean adds the same score to every
source. The reader projects a unit query and ranks by approximate inner
product. No query or label is used to fit the basis.

For 6,606 sources the snapshot occupies 2,768,652 bytes, including the
shared basis, scales and bank identifier. Full float32 source rows alone
occupy 108,232,704 bytes. These are serialized sizes. Matrix operations
can allocate additional temporary memory. The replay also uses the
existing 460,898-byte directory for heading links and read planning,
plus the source manifest. A 32-row gather transfers 524,288 float32
payload bytes per query before any protocol overhead.

## Mixed development replay

Use [the existing transfer inputs](portable_directory.md#mixed-corpus-replay)
and call `portable_subspace_replay.replay(banks, code, changed_bodies)`.
The three prose panels have 560 questions over 6,094 sources. CoSQA
TRAIN adds 160 questions over 512 code bodies. Two sanitized targets
count as misses with costs retained. Code is treated as text. Queries
have previously been examined. Every arm uses the same Directory.plan
policy and its own verified ledger capped at eight reads and 4,096 bytes.

| [Arm](portable_subspace.csv) | Same first as exhaustive /720 | Complete in pool | Prose verified /560 | Code verified /160 | Total verified |
|---|---:|---:|---:|---:|---:|
| Exhaustive | 720 | 620 | 434 | 155 | 589 |
| Fixed sign codes | 580 | 591 | 341 | 154 | 495 |
| Random orthogonal | 564 | 586 | 318 | 150 | 468 |
| Prose basis | 489 | 528 | 334 | 37 | 371 |
| Mixed basis | 601 | 608 | 329 | 148 | 477 |
| Mixed uncentered fit | 596 | 609 | 322 | 145 | 467 |
| Mixed, rerank 32 only | 719 | 546 | 359 | 153 | 512 |
| Mixed, rerank 32 and keep tail | 719 | 608 | 379 | 153 | 532 |
| Fixed, rerank 32 and keep tail | 718 | 591 | 384 | 154 | 538 |

Pool means the first 128 except for the 32-only arm. The exhaustive
planner may use its full ordering. Other planners see only their pool.
Random uses the same projection dimensions and byte encoding, without
covariance iterations. Prose learns the basis only on prose but encodes
the entire mixed inventory. The uncentered fit and both tail controls
were added after observing the first replay.

The mixed basis recovers 111 code cases lost by the prose basis without
losing any code hits. Random already recovers 150. Fitting on the wrong
collection is costly here, and the mixed fit does not establish a code
advantage over random. With 32 gathers, keeping the mixed tail gains
23 and loses three against truncation. Against fixed with the same
gathers, mixed gains 28 and loses 11 complete pools but gains only 18
and loses 24 verified sets. In 59 of its 60 losses against exhaustive
it still matched the first choice. Keep the existing default. The
result concerns compression of independent embeddings and does not
demonstrate native cross-document reasoning or answer quality.
