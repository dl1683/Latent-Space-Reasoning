# A shared low-rank index for code and prose

The [NumPy reader](https://github.com/dl1683/Latent-Space-Reasoning/blob/e95dc374/atlas/benchmarks/portable_subspace.py) can rank the whole snapshot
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

Use [the existing transfer inputs](https://github.com/dl1683/Latent-Space-Reasoning/blob/46d8d678/atlas/benchmarks/portable_directory.md#mixed-corpus-replay)
and call `portable_subspace_replay.replay(banks, code, changed_bodies)`.
The three prose panels have 560 questions over 6,094 sources. CoSQA
TRAIN adds 160 questions over 512 code bodies. Two sanitized targets
count as misses with costs retained. Code is treated as text. Queries
have previously been examined. Every arm uses the same Directory.plan
policy and its own verified ledger capped at eight reads and 4,096 bytes.

| [Arm](https://github.com/dl1683/Latent-Space-Reasoning/blob/46d8d678/atlas/benchmarks/portable_subspace.csv) | Same first as exhaustive /720 | Complete in pool | Prose verified /560 | Code verified /160 | Total verified |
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

## Use the vector budget for broader evidence coverage

In 46 of the 60 losses above the mixed top 128 omitted required
evidence. Reranking all 128 in float32 fixes 13 of the remaining 14.
Instead ranking 96, then using heading links from the best eight to
prioritize the next 32, fixes 57 of the 60 overall, including 43 of
those 46 omissions. This uses the existing Directory.rerank policy.

The [four-bit refinement store](https://github.com/dl1683/Latent-Space-Reasoning/blob/e95dc374/atlas/benchmarks/portable_residual.py) supports both
the fixed directory alone and a shared subspace. Use independently
trusted bank and artifact pins, and the same source order throughout.

```python
from atlas.benchmarks.portable_residual import Refinement, export

# Build once with a pinned Directory and 4096-wide source embeddings.
blob, digest = export(directory, rows, bank_digest=pin, residual=False)
store = Refinement(directory, blob, digest=digest)
ranking = directory.route(query, store.gather)
plan = directory.plan(ranking, sizes)
```

The fixed path needs no shared projection or original vectors at query
time. For the mixed residual arm, fit the subspace above and use

```python
blob, digest = export(reader, rows, bank_digest=pin, residual=True)
store = Refinement(reader, blob, digest=digest)
ranking = directory.rerank(query, store.gather, reader.order(query))
plan = directory.plan(ranking, sizes)
```

The block arm uses the existing symmetric block4 quantizer on normalized
vectors. Residual subtracts the corpus mean and the reconstruction from
the quantized basis and coefficients before applying the same quantizer.
Restore both terms before normalizing the gathered rows. The residual
artifact requires the exact subspace digest. Plain block rows are
portable across projections of the same pinned vector bank. Plans are
proposals. Verify every selected source against the trusted manifest.

Run `portable_residual_replay.replay(banks, code, changed_bodies)` with
the same inputs as above. Each arm gathers 128 unique positions and
uses its own eight-call, 4,096-byte ledger. Plain keeps the original
mixed top 128 fixed. Linked arms select the second batch adaptively.
All arms retain the same heading-aware read planner. Same first compares
each compressed arm with float32 for that router and candidate policy.

| [720 questions](https://github.com/dl1683/Latent-Space-Reasoning/blob/46d8d678/atlas/benchmarks/portable_residual.csv) | Same first | Complete pool | Verified prose | Verified code | Total verified |
|---|---:|---:|---:|---:|---:|
| Plain float | 720 | 608 | 392 | 154 | 546 |
| Plain block | 712 | 608 | 390 | 154 | 544 |
| Plain residual | 717 | 608 | 390 | 154 | 544 |
| Mixed linked float | 720 | 687 | 433 | 154 | 587 |
| Mixed linked block | 712 | 687 | 429 | 154 | 583 |
| Mixed linked residual | 717 | 687 | 431 | 154 | 585 |
| Fixed linked float | 720 | 684 | 435 | 154 | 589 |
| Fixed linked block | 712 | 684 | 431 | 154 | 585 |

Mixed residual gains 44 and loses three against plain residual.
Against fixed linked block it gains five and loses five. The latter
uses only the 460,898-byte directory and 15,238,377-byte block store
plus the host manifest. Mixed residual adds the 2,768,652-byte
subspace. Each four-bit row costs 2,048 code bytes and 256 scale bytes.
Gathering 128 rows accesses 294,912 payload bytes versus 524,288 for
32 float32 rows. This excludes index scans, reconstruction work,
metadata and source text. The replay uses in-memory arrays and measures
neither network traffic nor latency. The gains here support broader
linked proposals on this development set. They do not isolate a benefit
from residual coding or learned joint reasoning.

## Revise the fixed directory and block4 store together

The plain block4 path accepts new vectors and copies surviving compressed
rows directly. Use distinct immutable version keys for replacements.
Supply the refreshed heading graph in the final row order and a new
trusted bank digest. No old full-width embeddings are required.

```python
from atlas.benchmarks.portable_directory import Directory
from atlas.benchmarks.portable_residual import Refinement

(db, dp), (blocks, bp) = store.revise(
    added_vectors_by_key, refreshed_links, removed=retired_keys,
    prior_keys=old_keys, row_keys=new_keys, bank_digest=new_pin)
new_directory = Directory(db, digest=dp, bank_digest=new_pin)
new_store = Refinement(new_directory, blocks, digest=bp)
ranking = new_directory.route(query, new_store.gather)
```

Keep both receipts and any optional phrase table bound to the same
snapshot. Publish them together after rebuilding affected links. The
caller owns snapshot publication and authentication. This operation
rewrites both artifacts, so copying is linear in retained rows. Update
the optional phrase graph separately as described below. The learned
subspace and residual codec still require a separate rebuild.

### When vectors change but the links stay stale

Append the default synthetic `embedding_switch.panel` to the mixed
inventory in prose, code, switch order. Materialize both versions in
the same logical source order using the cached 8B document and query
embeddings as in `portable_pointer_expansion.switches`. Call
`portable_revision_replay.replay({**banks, "cosqa": code}, before, after)`.
Only the 96 switch queries are evaluated. The real prose and code
records are distractors. Of 7,182 sources, 64 dispatch records change
version and 7,118 keep their packed rows. For validation only, a full
rebuild supplies the comparison arrays and the replay's bank pins.
The revised block artifact matches all 16,565,481 bytes. The revised
500,066-byte directory matches the rebuilt codes, tables, graph and
ordered key digest.

Both versions contain the old and new trip notices. Route using the
current directory and block store. Baseline uses Directory.plan.
Current follows the first proposed source's phrase links for up to
three more reads and resumes the affordable tail. Stale uses exactly
the same current vectors, pointers and verified bytes, but transfers
the old graph by logical identity into the new order. This is a
deliberate offline intervention. All arms are capped at the baseline's
actual calls and bytes per question. Success requires both the dispatch
and its assigned trip. Other counts opening the alternate trip.

| [64 changed assignments](https://github.com/dl1683/Latent-Space-Reasoning/blob/46d8d678/atlas/benchmarks/portable_revision.csv) | Before | After | Both | Other after | After calls | After bytes |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 0 | 0 | 0 | 0 | 512 | 38,327 |
| Current | 54 | 58 | 51 | 0 | 510 | 37,900 |
| Stale | 54 | 0 | 0 | 58 | 507 | 37,773 |

All 58 current successes had a correct first source after the edit.
Forty required evidence outside the initial 128 candidates. In exactly
those 58 successful cases the stale arm opened the previous trip.
Among 32 unchanged assignments, both graph arms completed the same
31 in both versions. The synthetic records repeat distinctive names,
favoring explicit phrase links. These counts demonstrate a dependency
on refreshing relationships. They do not establish general semantic
binding, native joint reasoning or generated answer correctness.

### Refresh phrase links from the edited bytes

The [private builder](https://github.com/dl1683/Latent-Space-Reasoning/blob/e95dc374/atlas/benchmarks/portable_phrase_revision.py) can update a
whole-source PhraseRoute using only new source bytes and prior builder
state. Use unique SHA-256 content digests in vector-bank order. Keep
the builder in a trusted process. It retains sensitive token sequences
and the complete sparse phrase matrix, including rare phrases omitted
from the serving table. Drop superseded states after publication and
rebuild after a tokenizer or scoring change.

```python
from atlas.benchmarks.portable_phrase_revision import PhraseState
from atlas.benchmarks.portable_pointers import Pointers, build

state = PhraseState(old_hashes, old_bytes_by_hash)
updated = PhraseState(new_hashes, added_bytes_by_hash, prior=state)
payload, receipt = build(updated, bank_digest=new_pin, source_digests=new_hashes)
routes = Pointers(payload, digest=receipt, bank_digest=new_pin, count=len(new_hashes))
```

Supply exactly the new digests as keys of added_bytes_by_hash. At fixed
source count and stable relative order of surviving rows, rescore every
new row and every surviving row that might share a relevant phrase with
a retired or new source. Inspect both versions before frequency filtering.
A phrase in more than the cutoff plus the number of replacements cannot
become eligible in one update. A singleton in the edited source cannot
link to a survivor in that version. Remap the remaining rows by digest.
If source count changes, global weights change. If survivors reorder,
stable tie breaks may change. Either condition triggers full scoring
while preserving token reuse.

The 7,182-source replay above tokenized 64 new bodies and rescored
977 rows, including 913 surviving rows. It reused 6,205 outgoing rows.
Both snapshots matched clean builds on every sparse index and weight
and all 459,692 packed pointer bytes. The 192 per-question results and
costs matched the earlier replay. This still rebuilds the global phrase
matrix from cached tokens, recomputes frequencies and serializes the
full table. Row counts measure avoided scoring, not elapsed time or
peak memory. Heading links remain a separate input to the directory.

### Update the three artifacts together

```python
from atlas.benchmarks.portable_maintenance import Builder

state = Builder(keys, bodies_by_hash, vectors_by_hash, bank_digest=pin)
updated = Builder(new_keys, added_bytes_by_hash, added_vectors_by_hash,
                  bank_digest=new_pin, prior=state)
directory, block4, pointers = updated.artifacts  # each is (bytes, sha256)
```

Supply a complete ordered manifest of distinct SHA-256 hashes of whole
UTF-8 sources. Omission retires a source. For a revision with additions
or retirements, provide bytes and 4096-wide vectors only for newly
appearing hashes. The host authenticates the bank pin, order and
encoder identity. A surviving digest must always mean the same vector.
Rebuild after changing the embedding recipe. Publish all three receipts
together. Keep the builder private because tokens reveal source content.
It caches heading and body tokens but checks heading uniqueness and
matches across the entire new manifest, including unchanged documents.

On the mixed 7,182-source development bank above with 64 synthetic
replacements, single-thread CPU timings in seconds were

| Trial | Build | Phrase graph and packing | Heading links | Directory and block4 | Total |
|---|---|---:|---:|---:|---:|
| 1 | Update | .964 | .076 | .052 | 1.092 |
| 1 | Full | 7.528 | 6.101 | .788 | 14.417 |
| 2 | Full | 7.919 | 6.004 | .715 | 14.639 |
| 2 | Update | .959 | .063 | .059 | 1.081 |
| 3 | Update | .973 | .083 | .068 | 1.124 |
| 3 | Full | 7.785 | 5.652 | .651 | 14.087 |

All six builds produced identical directory, block4 and pointer bytes
and receipts. Median elapsed time fell from 14.417 to 1.092 seconds
(13.2x). Global phrase work dominates the remaining update cost.
Use `portable_maintenance.compare(before, after)` with each snapshot
given as (sorted hashes, bytes map, vector map, pin). Each update starts
from the same original state. Times exclude preparing inputs, computing
the host pin, 8B inference, disk I/O and serving. This measures repeated
in-memory builds on one machine and one edit pattern.

The original builder retained roughly 68.6 MB (decimal), including
29.9 MB of phrase state, 3.1 MB extra heading state, 17.5 MB serialized
artifacts and 18.1 MB loaded reader state. Estimate from unique Python
objects via sys.getsizeof and array payloads via nbytes including CSR
buffers. Array views can share storage. This excludes host inputs,
temporary workspace and the next version held during publication.
Only the three artifacts (17,525,239 bytes after editing) travel to
the reader. Source storage and the host manifest are separate.

## Get the evidence earlier in the same plan

For a harness consuming the fixed block4 route incrementally, try
`directory.promote_second(ranking, sizes)`. This first constructs the
ordinary plan with its heading neighbors and votes. It keeps the lead
and moves the best remaining vector-ranked member of that plan to
position two. All other members keep their relative order. This preserves
the read set and total bytes for a completed plan. A prefix can cost more
or less. Construct the full plan before consuming its prefix.

Run `portable_prefix.replay(banks, code, {data[k] for k in changed})`
with data, cases and changed from code_panel and the same mixed inputs
as above. The [receipts](https://github.com/dl1683/Latent-Space-Reasoning/blob/46d8d678/atlas/benchmarks/portable_prefix.csv) record the first verified
prefix containing every required source (zero for failure), its byte cost,
and full execution costs. Labels are used only to grade. Every arm
gathers 128 distinct block4 vectors and executes up to eight verified
reads within 4,096 bytes. Plain selects the initial 128. Linked uses the
96+32 heading expansion. Dense reads in vector order subject to fit.

| 560 multi-source development questions | Complete in pool | By read 2 | 3 | 4 | 8 | Within first 1,024 bytes |
|---|---:|---:|---:|---:|---:|---:|
| Plain, dense | 436 | 225 | 284 | 313 | 361 | 192 |
| Linked, dense | 529 | 225 | 284 | 313 | 363 | 193 |
| Plain, heading plan | 436 | 162 | 282 | 336 | 389 | 165 |
| Linked, heading plan | 529 | 131 | 283 | 375 | 431 | 162 |
| Linked, promote second | 529 | 226 | 310 | 375 | 431 | 198 |

The larger evidence pool alone translated into just two additional
complete dense plans. Heading planning used more of those candidates,
but frequently delayed an obvious second source. Promotion gained 151
and lost 56 against the linked plan by read two, then gained 29 and
lost two by read three. Both spent 4,365 reads and 1,654,445 bytes in
full. The eight-read advantage over plain dense came entirely from
2Wiki (378 vs 308). MuSiQue tied at 53/80. On the separate 160 code
queries all arms completed 154, counting two sanitized targets as misses.

Promotion was designed after inspecting the original prefix results.
It remains opt-in. The first complete prefix is known only to the
evaluator. This replay cannot establish that a harness will recognize
when to stop, save actual calls, or answer correctly.

## Can the index decide when to stop?

Use [portable_checkpoint.replay](https://github.com/dl1683/Latent-Space-Reasoning/blob/e95dc374/atlas/benchmarks/portable_checkpoint.py) with the same
inputs as the prefix replay. It chooses between the first four reads
of the promoted plan and the full plan before opening sources. Each
arm executes only its chosen reads. This simulates a harness using
index signals alone. The decision sees neither questions in text form
nor evidence text, panel IDs or labels. The score calculation reuses
the 128 compressed rows already gathered by the linked route.

* Gap stops if all candidates above the largest adjacent cosine drop
  among the first eight ranked candidates appear in the first four reads.
* Links stops if all outgoing heading destinations of reads one and two
  appear in the first four reads. No destinations also passes.
* Both requires gap and links. Pair requires a heading edge between
  reads one and two in either direction. Strict requires all three.
  Pair and strict were added after examining the first results.

| [Multi-source development replay](https://github.com/dl1683/Latent-Space-Reasoning/blob/46d8d678/atlas/benchmarks/portable_checkpoint.csv) | Shortened | Reads | Bytes | Complete /560 | Lost vs full | Expected random losses |
|---|---:|---:|---:|---:|---:|---:|
| Full | 0 | 4,365 | 1,654,445 | 431 | 0 | 0 |
| Four | 553 | 2,237 | 977,342 | 375 | 56 | 56 |
| Gap | 490 | 2,461 | 1,051,871 | 385 | 46 | 50.20 |
| Links | 459 | 2,588 | 1,100,991 | 387 | 44 | 46.97 |
| Both | 413 | 2,755 | 1,155,792 | 396 | 35 | 42.60 |
| Pair | 51 | 4,176 | 1,597,687 | 426 | 5 | 4.86 |
| Strict | 32 | 4,245 | 1,621,198 | 428 | 3 | 3.26 |

For each panel and original plan length, randomly choose the same
number of plans to shorten. The exact expected loss is that group's
fraction shortened times its count of full successes requiring more
than four reads. Sum across groups with `expected_losses(rows, arm)`.
This matches calls exactly. Byte costs can differ.

Both saved 1,610 calls but 97 of its 413 early stops lacked required
sources. In 35 cases continuing would have recovered them. On the 80
MuSiQue cases it shortened 61 plans, missing evidence on 23 of those
and sacrificing five full successes. On the separate code queries it
shortened 155 of 160 plans and lost six of 154 full hits (5.81 expected
random losses). Pair never fired on code.

Keep the full plan available. The difference against matched random
stopping is small in this exploratory comparison. A closed heading
neighborhood gives no guarantee that the question is resolved. A
future harness can compare its own decisions after reading the text
against these receipts at equal read cost.

## What does the index add to external search?

Use [portable_search_value.replay](https://github.com/dl1683/Latent-Space-Reasoning/blob/e95dc374/atlas/benchmarks/portable_search_value.py) with the
same mixed inputs as portable_prefix plus a questions mapping from
panel name to original question strings in bank order. Verify each
bank's source bytes and target positions against the TRAIN panels.
Fit BM25Index on the same globally ordered 6,606 whole documents.
Use the original question tokens and stable row order for score ties.
The search control needs no embeddings to rank or plan. It runs
Directory.plan on the first 128 BM25 results with the same heading
graph as every other arm. Give each alternative only the calls and
bytes actually used by that control on that question (at most eight
verified whole reads and 4,096 bytes). Each alternative gathers 128
distinct block4 rows. Use the standard plan without promotion.

| [Development replay](https://github.com/dl1683/Latent-Space-Reasoning/blob/46d8d678/atlas/benchmarks/portable_search_value.csv) | 2Wiki /480 | MuSiQue /80 | CoSQA /160 | Total /720 | Gains / losses vs search | Calls | Bytes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Search + heading plan | 301 | 18 | 100 | 419 | — | 5,633 | 2,089,940 |
| Rerank same search pool | 315 | 46 | 131 | 492 | 92 / 19 | 5,380 | 1,848,028 |
| Expand search pool | 368 | 52 | 131 | 551 | 154 / 22 | 5,339 | 1,848,198 |
| Index | 362 | 54 | 154 | 570 | 183 / 32 | 5,323 | 1,822,547 |
| Hybrid | 362 | 54 | 155 | 571 | 182 / 30 | 5,329 | 1,826,006 |

Rerank uses 8B cosine on the unchanged 128. Expand uses BM25 for the
initial 96 and prioritizes heading destinations from the top eight
reranked seeds for the final 32. Index applies this same rule starting
from the sign codes without using search results. Hybrid interleaves
sign codes with positive search results before expansion. Search still
defines the experimental caps for Index. They would be unknown to a
standalone client. Two changed code targets always count as misses.

Expanding the search pool gained 65 and lost six against reranking,
all on prose. Replacing search proposals with the index then gained
11 and lost 15 on prose, gained 24 and lost one on code. On 27 code
questions with fewer than 128 positive BM25 hits, the remaining search
positions were zero-score ties. Even on the other 133 code questions,
Index completed 128 vs 108 for Expand. These domains and support counts
differ, so this does not identify a general routing rule.

Hybrid changed only three final outcomes against Index (two wins and
one loss). The search pass touched 8,390,315 postings across the panel.
The table matches source-read caps only. Embedding, storage, postings
and latency costs differ. The result supports testing the compressed
route as an independent proposal source. It does not establish that
search is redundant or isolate learned cross-document reasoning.
