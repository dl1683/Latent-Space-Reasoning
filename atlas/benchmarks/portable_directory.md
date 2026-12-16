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

## Reversible sign codes

For a directory that matches a clean build after withdrawal, try the
fixed decoder. The query API stays the same.

```python
from atlas.benchmarks.portable_directory import Directory, build_additive

blob, digest = build_additive(rows, links, row_keys=keys, bank_digest=pin, fixed=True)
directory = Directory(blob, digest=digest, bank_digest=pin)
updated, receipt = directory.revise(
    new_vectors_by_key, updated_links, removed=retired_keys,
    prior_keys=keys, row_keys=updated_keys, bank_digest=updated_pin)
```

Unit-normalize each 4,096-wide vector, round coordinates scaled by
32,767 and split into 64 blocks. Six seeded sign projections per block
give a six-bit address stored in one byte. Positive is one, zero is zero.
The fixed reader reconstructs each address as the sum of its six signed
projection vectors. It verifies the regenerated projection digest and
materializes 1 MiB of float32 lookup tables in RAM. The snapshot contains
codes, graph and pins, with no corpus-trained centers or document text.

For a corpus-dependent comparison use `fixed=False`. Decode the same
addresses by averaging assigned document blocks. Store int64 sums and
a 32-byte contribution digest per row. For withdrawal pass
`removed={key: original_vector, ...}` to verify and subtract contributions.
Preserve the exact build inputs. Reusing already normalized backing
vectors changed three of 6,094 quantized contributions in this run.
That would trigger a mismatch. Fixed reconstruction needs only retired
keys. Both require the new graph and backing pin.

### Paired results without external search

Run `portable_directory_replay.replay(banks, codec="fixed")` and repeat
with `"additive"` and `"fitted"` on the 6,094-source inventory below.
Keep identical queries, 128 full vectors for reranking, title graph,
planner and eight verified reads within 4,096 bytes. Codes only skips
exact rescoring. Plain omits link expansion during candidate selection.
All columns except pool count complete sets out of 560.

| Reconstruction | Codes only | Plain | Shuffled links | Linked pool contains all | Linked complete |
|---|---:|---:|---:|---:|---:|
| Fitted spherical clusters | 123 | 308 | 306 | 421 | 349 |
| Sign codes, corpus averages | 188 | 355 | 354 | 480 | 398 |
| Sign codes, fixed | 341 | 390 | 388 | 529 | 435 |

Fixed linked routing preserved the first choice of the full 6,094-row
scan on all 560 questions. It gained two complete sets and lost one
against that scan (434). It gained 89 and lost three against fitted
linked routing, and gained 39 and lost two against corpus averages.
It completed 382/480 2Wiki and 53/80 MuSiQue sets with 4,358 opens,
1,656,805 bytes and 1,080,159 off-target bytes. The fixed control was
added after seeing the average results. These are exploratory findings
on familiar TRAIN questions. The fixed code uses no learned cross-source
state, and explicit title links still contribute.

### Withdrawal and search checks

Repeat the 4,000-source withdrawal below. With the same ordering,
inputs, graph and pins, each updated snapshot matched its own clean
2,094-source build byte for byte. Reinsertion restored each original
snapshot exactly. These checks cover the directory only. The host
still owns deletion from old snapshots, search indexes and backing stores.
The fixed snapshot took 426,082 bytes, versus 2,718,224 for sums and
fingerprints, excluding the 99,844,096-byte full vector matrix.

For the single-search directory follow policy all three methods recovered
435/560. On the reduced inventory fixed recovered 128/160 and averages
127/160, against 127/160 for a fresh spherical fit. Graph follow with
BM25 still leads on the full bank at 439. [Paired rows](portable_additive.csv)
use additive and reduced for corpus averages with search, fixed_search
and fixed_reduced for the fixed counterpart, and initial and fresh for
the fitted controls from portable_retire.csv. Codes, plain, links and
shuffled fields use no external search.

### Can the harness tell when the evidence is missing?

Use the fixed directory to suggest where to look. A high score can persist
even when the labeled source is excluded. On 37 of 160 questions the top
score stayed identical after exclusion.

Append 512 CoSQA TRAIN sources to the 6,094 prose sources above. Use
`embedding_code_transfer.code_panel` at CoIR-Retrieval/cosqa revision
`bc5efb7e9d437246ce393ed19d772e08e4a79535` and prepare the code bank
with `embedding_anchor_navigation.prepare_corpus` using the same cached
Qwen3-VL-Embedding-8B NF4 pipeline. Pass the three prose banks in
fit400, sixth, mu80 order to `portable_directory_replay.transfer` with
the prepared code bank and `{data[k] for k in changed}` from code_panel.
Four sources changed during sanitization. Charge both changed code
positives as misses and retain their costs. Prose uses the existing
served-source convention. These are previously used development questions.

The [mixed replay](portable_transfer.csv) has a 460,898-byte directory
plus 108,232,704 bytes of vectors. Reranking 128 vectors matched the
exhaustive first choice on all 720 questions. On prose, linked routing
preserved all 560 prior completion outcomes (435 complete). On code,
only 121 first choices received label credit. Within eight verified
opens and 4,096 bytes, linked routing recovered 154 code targets
versus 155 for exhaustive ranking. Plain and shuffled also recovered
154. This comparison provides no evidence of a benefit from links on code.

Run `collection_shift(banks, code)` on the same 160 code queries. Compare
the linked winner with a separate exhaustive float64 cosine scan.
Exclude each query's labeled row from both rankings before scoring
the remaining candidates in the last arm. No source reads are needed.

| Inventory | Routed to code | Matches scan | Median routed cosine | Median scan lead over runner-up |
| --- | ---: | ---: | ---: | ---: |
| All sources | 159 | 160 | .708 | .092 |
| Prose only | 0 | 88 | .405 | .008 |
| Labeled row excluded | 157 | 154 | .609 | .025 |

In the [paired audit](portable_transfer_agreement.csv), the scan winner's
worst approximate rank grew from 33 intact to 2,158 on prose alone.
Using routed cosine to distinguish intact from prose only gives AUROC
.998, falling to .789 against labeled-row exclusion (all cross-arm pairs,
half credit for ties). Other sources may also answer the question.
These controls measure collection and label availability. They cannot
establish answerability or justify a universal stopping threshold.

### Choose a complementary second source

For multi-source questions, try the following optional proposal before
opening any text. Keep the fixed directory and the 128 gathered vectors.
The query and candidate vectors are unit normalized. For lead similarity
a, candidate similarity b, and lead-candidate cosine c, the additional
squared query projection is (b - ca)² / (1 - c²). Choose the largest
gain with positive coefficients for both sources, positive lead score
and denominator above 1e-6. Fall back to rank two when none qualify.
This is a query-time computation on independently embedded documents.

```python
from atlas.benchmarks.portable_pair_audit import orient, partner_first

ranking, scores = orient(directory, query, gather)
plan = partner_first(directory, ranking, sizes, scores["partner_rank"])
```

Verify the proposed reads against the manifest. The plan promotes the
partner after the lead if both fit, then resumes the original plan within
eight opens and 4,096 bytes. Dense promotes rank two the same way.
Base uses the directory's usual link and vote policy. For matched two-read
results, use the joint prefix only if it costs no more calls or bytes than
the dense prefix on that question. Otherwise take the dense prefix.

Run `portable_pair_audit.audit(banks)` on fit400, sixth and mu80 in that
order. [Paired results](portable_pair_audit.csv) score all labeled sources
within verified prefixes on the existing 6,094-source 8B development bank.
Use missing=0 for the table. These counts include questions that require
more than two sources and use the served-source convention.

| Panel | Base 2 | Dense 2 | Joint 2 | Matched 2 | Base 4 | Joint 4 | Base 8 | Joint 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2Wiki first 400 | 97 | 169 | 224 | 184 | 277 | 308 | 316 | 326 |
| 2Wiki next 80 | 22 | 36 | 42 | 38 | 58 | 62 | 66 | 66 |
| MuSiQue 80 | 14 | 24 | 26 | 24 | 44 | 44 | 53 | 53 |
| All 560 | 133 | 229 | 292 | 246 | 379 | 414 | 435 | 445 |

Joint gained 82 and lost 19 versus dense at two reads, spending 494,502
versus 480,805 bytes. Matching costs reduced this to 27 gains and 10
losses at 440,119 bytes. On the last 160 the matched difference was
only 6 gains and 4 losses. The eight-read improvement came entirely
from the first 400. Keep this experimental.

For missing=1, mask the least query-similar labeled row before routing.
Use the existing graph with that position excluded from gathers and
opens. This simulates unavailable evidence in a fixed index. Labels
select the intervention and grade the results only. Lead cosine never
changed. Projection gain fell on 304 questions and tied on 256.
Across all intact versus masked pairs with half credit for ties, gain
AUROC was .704, .697 and .571 by panel. A low score is insufficient
grounds to stop searching. No answer generation or training was involved.

### Follow both members of the pair

An optional harness policy keeps the complementary pair and takes one
affordable outgoing heading neighbor per member, in pool rank order.
Skip duplicates, stay inside the same 128 positions and resume the
previous plan. All decisions precede source opens. The harness must
still verify the returned positions against its pinned manifest.

```python
from atlas.benchmarks.portable_pair_audit import orient
from atlas.benchmarks.portable_corpus_basis import follow_pair

order, scores = orient(directory, query, gather)
plan = follow_pair(directory, order, sizes, scores["partner_rank"], match_at=8)
```

Omit match_at for the common eight-open, 4,096-byte cap. Setting it
to four or eight compares that prefix with the original partner-first
prefix, falling back if either calls or bytes would increase. Request
each prefix separately. A matched four-read plan can differ from the
first four reads of a matched eight-read plan.

Run `portable_corpus_basis.audit(banks, follow=True)` on the same three
development panels above. [Verified prefixes](portable_follow_pair.csv)
include the original partner-first plan, the proposed linked plan and a
control permuting follow-up destinations only (seed 27). All three use
the original linked candidate pool. Matched results select the verified
prefix using the recorded call and byte costs without labels.

| Panel | Original 4 | Linked 4 | Matched 4 | Original 8 | Linked 8 | Matched 8 |
|---|---:|---:|---:|---:|---:|---:|
| 2Wiki first 400 | 308 | 318 | 312 | 326 | 337 | 330 |
| 2Wiki next 80 | 62 | 64 | 63 | 66 | 67 | 66 |
| MuSiQue 80 | 44 | 43 | 44 | 53 | 53 | 53 |
| All 560 | 414 | 425 | 419 | 445 | 457 | 449 |
| Subset requiring 3–4 sources (103) | 26 | 36 | 30 | 35 | 46 | 39 |

At eight reads linked gained 12 and lost zero, spending 1,660,749
versus 1,655,330 bytes. Permuted recovered 445. All four matched gains
came from the first 400. The follow-up was designed after inspecting
the projection failures below. This is an exploratory heading-specific
result, with no evidence of a matched gain on the last 160.

### Does shared corpus geometry improve the pair?

Run `portable_corpus_basis.audit(banks)` for the [projection controls](portable_corpus_basis.csv).
Hold the lead and pool fixed. Fit a 64-direction basis to centered unit
source rows only, using two covariance iterations from a seed-27 Gaussian
matrix. Shrink each projected coordinate by sqrt(ridge/(ridge+energy))
where ridge is average centered energy per embedding dimension. Apply
the same transform to the query and candidates and renormalize. Shuffled
permutes the coordinates of the basis with the same scales. Local
subtracts the candidate mean and centered subtracts the corpus mean.

After the first pair, try up to two more sources greedily by additional
squared projection, requiring all fitted coefficients to stay positive.
Stop on a poorly conditioned Gram matrix or no positive extension, then
resume the old plan. Unsuffixed fields measure two reads.

| Geometry | Complete at 2 | At 4 | At 8 |
|---|---:|---:|---:|
| Independent | 292 | 327 | 427 |
| Centered | 294 | 326 | 431 |
| Local | 295 | 334 | 433 |
| Shuffled | 294 | 326 | 429 |
| Shrunk | 286 | 329 | 435 |

The independent pair reproduced all 560 prior partner ranks, prefix
costs and two-read outcomes. Shrinkage changed 120 partner ranks for
9 gains and 15 losses. Greedy independent projection completed zero of
103 longer questions at four reads. Keep the original two-source
projection and test explicit relations for further reads. These tests
measure evidence coverage on cached 8B vectors, without answer grading.

### Reach evidence outside the vector pool

Use the existing PhraseRoute graph on the same authorized, immutable
source order as the directory. Its weighted edges come from uncommon
shared token sequences. A pointer can propose a source whose vector
was never fetched. Verify all actual reads against that snapshot.
Rebuild the graph when the inventory changes. The graph and backing
vectors are additional to the sign directory.

```python
from atlas.benchmarks.portable_pointer_expansion import expand

# Start with the unrestricted follow_pair plan and its actual costs.
plan = follow_pair(directory, order, sizes, scores["partner_rank"])
proposal = expand(plan, sizes, graph.links, policy="delayed", matched=True)
```

Keep four reads. From each of the first two sources, try the strongest
affordable unselected outgoing phrase pointer. Resume the rest of the
original plan in order while it fits. Matched caps both bytes and calls
at that question's original plan cost, without a label or extra vector
gather. All proposals are computed before opening text. Delaying was
chosen after inspecting the early losses below.

Run `portable_pointer_expansion.audit(banks)` in the same order as the
previous 560-question test. [Verified results](portable_pointer_prose.csv)
use the same 128 candidates and natural lead. Inside limits phrase
destinations to those candidates. Outside allows arbitrary graph
destinations. Random permutes destinations with seed 27. Lead tries
three neighbors from the first source alone before resuming the plan.

| Policy | Four reads | Eight reads | Last 160 at eight | 3–4 required at eight /103 |
|---|---:|---:|---:|---:|
| Base two-anchor links | 425 | 457 | 120 | 46 |
| Inside after two | 420 | 470 | 126 | 57 |
| Outside after two | 417 | 476 | 131 | 61 |
| Random after two | 292 | 431 | 116 | 41 |
| Lead alone first | 94 | 460 | 123 | 52 |
| Delayed | 425 | 489 | 131 | 70 |
| Delayed matched | 425 | 482 | 130 | 68 |

**Full-budget discovery audit.** Following [the independent review](native_nf4_fit.md),
pass the prose CSV and portable_pair_audit.csv as DictReader rows to
`discoveries`. At eight reads matched gained 32 and lost seven versus
base, including 12 gains and two losses on the last 160. It used 4,069
calls and 1,567,086 bytes versus 4,312 and 1,660,749. Twelve gains had
at least one required source outside the vector pool. All 32 gains were
missed by each of the prior dense, directory, complementary pair and
two-anchor policies at eight. The union of those controls also recovered
ten cases missed by matched. This union is a retrospective diagnostic.
The new lead-only phrase control recovered 15 of the 32. With an
unlabeled first read (43 cases), matched completed 24, gaining one and
losing one against base. No evidence of early acceleration is claimed
for a policy preserving the first four reads.

**Separate synthetic edit check.** Run `switches(load)` with the cached
8B document and query loader (roles d and q) on embedding_switch.panel
for default assignments and seeds 17, 43, 91. Rebuild before and after
each edit. Both competing notices remain searchable. The [768 rows](portable_pointer_switch.csv)
reuse 96 questions. On 256 changed assignment pairs, both versions
completed at eight reads on 0 base, 17 inside, 164 outside, 200 lead
and 201 delayed matched. At four reads lead alone already completed
648/768 individual rows versus zero base. The generated format rewards
phrase matching. It supplies no convincing advantage over a single
anchor there. These are development comparisons on existing 8B vectors.
They measure verified source coverage and do not establish a learned
joint-state contribution or answer accuracy.

### Portable phrase pointers and the second source

Build once alongside the directory. Use the host's authenticated
ordered manifest for source hashes and bank digest. Keep the artifact
private because its positions reveal relationships. Renew both pins
and rebuild on edits, withdrawals, authorization or order changes.

```python
from atlas.benchmarks.embedding_phrase_route import PhraseRoute
from atlas.benchmarks.portable_pointers import build, Pointers

blob, receipt = build(PhraseRoute(bodies), bank_digest=bank_digest,
                      source_digests=ordered_sha256)
# The harness pins receipt independently before loading.
reader = Pointers(blob, digest=receipt, bank_digest=bank_digest, count=len(sizes))
proposal = reader.extend(plan, sizes)
```

Here plan is the original unrestricted follow_pair plan. Pass positive
source lengths in bank order. Only the last two lines are needed for
expansion. The reader in portable_pointers.py runs standalone with the
Python standard library. It returns proposed integer positions. The
host still verifies the current source version and bytes for every read.
The 44-byte header pins the bank and count. Each row stores 32 ordered
positions, padded with the count, using 16 bits each through 65,535
sources and 32 bits beyond. The 6,094-source file takes 390,060 bytes,
additional to the vector bank, manifest and sign directory. No phrase
weights, raw text or model are required by this step.

Run audit(banks, anchor_controls=True) and switches(load, anchor_controls=True)
in portable_pointer_expansion. Both check exact packed versus graph read
order for the matched delayed policy. All 1,328 rows agreed. Controls
preserve the first four positions and cap both calls and bytes at each
original plan's actual costs. A means follow the first source and B
the second. Repeating an anchor tries its next eligible destination.

| [Prose](portable_pointer_prose_anchors.csv) | No expansion | A | B | AA | AB | BA | BB | AB in pool | AB shuffled |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Complete by eight /560 | 457 | 469 | 464 | 466 | 482 | 478 | 467 | 472 | 444 |
| Last 160 | 120 | 126 | 123 | 123 | 130 | 128 | 121 | 123 | 117 |
| Three or four required /103 | 46 | 53 | 57 | 53 | 68 | 66 | 60 | 59 | 45 |
| Wrong lead /43 | 24 | 25 | 23 | 25 | 24 | 23 | 23 | 25 | 20 |

AB gained 20 and lost four versus AA, including 17 gains and two losses
on longer questions. Only four AB completions were missed by both AA
and BB, all on longer questions. AB used 4,069 calls and 1,567,086 bytes
versus 4,090 and 1,570,067 for AA. These are shared upper bounds per
case. Actual costs can differ. On [synthetic edits](portable_pointer_switch_anchors.csv)
AA completed 648/768 individual rows versus 634 for AB. Both revisions
completed on 200/256 changed assignment pairs for AA and 201 for AB.
The advantage depends on the corpus. These controls isolate which
already-selected source supplies a pointer. They do not test how the
second source was selected or establish a learned joint representation.

### How much does one open per chunk cost?

The core preset changed from 2,048 to 1,024 bytes at affdd8db. To
isolate read costs, freeze the 560 cached 8B prose rankings, source
lengths and matched delayed plans above. Keep the same 4,096-byte
ceiling. Repartition each planned source using chunk_bytes with
min_bytes=300 and zero overlap. Verify every returned byte range.
Serial finishes each source before the next. Breadth opens the first
chunk of each source, then the second of each, and so on. Whole uses
one verified open per planned source, regardless of index boundaries.

| Read units | Evidence by 4 | Evidence by 8 | Whole supports by 8 | Calls | Bytes |
|---|---:|---:|---:|---:|---:|
| Whole | 424 | 481 | 482 | 4,069 | 1,567,086 |
| 2,048 serial | 423 | 481 | 482 | 4,098 | 1,565,617 |
| 1,024 serial | 407 | 481 | 482 | 4,232 | 1,545,520 |
| 1,024 breadth | 414 | 479 | 445 | 4,232 | 1,541,623 |

Evidence requires the complete annotated 2Wiki sentence intervals or
whole MuSiQue supports. Four questions with altered supports count as
misses. Whole supports uses the prior served-source convention for
comparability. Costs are at eight reads. Each prefix uses the same
byte cap. The final read may spend less when the call cap binds.

At 1,024 bytes, 327 of 6,094 sources split. Of 129 questions with a
split support, only 12 had an annotation crossing a boundary (six
2Wiki and six MuSiQue). Earlier non-support chunks can still delay
later evidence. Of 481 cases complete under both serial policies,
430 needed the same number of opens, 47 needed one more and four
needed two more at 1,024 bytes. Of the 16 that lost four-read coverage,
15 recovered at five and one at six. These are observed prefixes,
not an oracle reordering.

For a host that permits whole-source reads, keep the indexing limit
independent of the read unit. Verify the authorized source range and
version and charge the full bytes. For a chunk-only API report calls
to completion as well as final recall. This test does not re-embed
chunks or measure changes in ranking, token truncation or CLI latency.

Reproduce [paired rows](portable_read_boundaries.csv) using
`portable_read_boundaries.audit(banks, evidence(wiki, musique))` with
the three prose banks in fit400, sixth and mu80 order. The old columns
use 2,048 bytes. Needed is the earliest sequential completion count,
or −1 for an absent or changed support. Every whole plan matches the
published matched8 source coverage, calls and bytes.

### Resume a partially opened source

The [standard-library helper](portable_read_session.py) tracks one serial
session across partial and overlapping spans. Give it a host-pinned snapshot,
a range callback and the spans currently offered by the trusted manifest. It
accepts span metadata with source_id, source_version, byte_start, byte_end and
sha256; later calls may add more spans for the same source pin. The host must
authorize each range and enforce the snapshot and version during I/O. The
helper does not open arbitrary paths or refresh permissions. Discard the
session on a generation or permission change.

```python
from atlas.benchmarks.portable_read_session import ReadSession

session = ReadSession(snapshot_pin, fetch, calls=8, max_bytes=4096)
# candidate comes from Reader.orient. fetch takes snapshot, id, version,
# start and exclusive end, and returns exactly that byte range.
parts = manifest[candidate["id"]]
first = session.read(candidate, parts, max_range=1024)
continuation = session.read(candidate, parts, max_range=2048)
completed = session.opened
```

Each read returns (start, bytes) or None when there is no affordable
unseen run at that position. The default starts at the earliest unseen
span. Use start for an explicit span boundary. Touching or overlapping
spans can share one fetch; a gap or previously verified span ends the run.
A failed digest check charges the attempted call and returned bytes, and
commits none of that fetch. The helper keeps verified bytes privately so it
can check the assembled whole digest once they cover the entire source,
including after out-of-order reads. Only fully covered sources appear in
opened. Resume a partial candidate or add newly offered spans in the same
session; the call and byte budgets remain cumulative.
Inspect `remaining_calls` and `remaining_bytes` before allocating the next
retrieval step so each comparison arm receives the same downstream budget.

For core receipts, construct with `core_pin=(epoch_id, data_version)` and
pass spans carrying those generation fields. `core_opened` then emits one
exact receipt per verified pointer span, even when neighboring spans overlap.
The helper rejects spans from another generation and does not promote a
partial source range to a whole-source receipt.

Run the previous audit with ranges=True. All [560 fixed plans](portable_range_reads.csv)
use the same 1,024-byte index units. Only the maximum physical range changes.

| Maximum range | Evidence by 4 | Evidence by 8 | Calls | Bytes |
|---|---:|---:|---:|---:|
| 1,024 | 407 | 481 | 4,232 | 1,545,520 |
| 2,048 | 423 | 481 | 4,098 | 1,565,617 |
| First fetch 1,024 then remaining budget | 424 | 481 | 4,084 | 1,565,293 |
| Remaining budget throughout | 424 | 481 | 4,069 | 1,567,086 |

The 2,048 cap saved 134 calls overall while reading 20,097 more bytes
than the 1,024 cap. Only 20 plans had different call or byte costs when
the first fetch was capped versus leaving it unrestricted. The single
and unrestricted policies reproduced the previous serial and whole
outcomes and costs on every question. This replay covers physical reads
only. A host that charges per indexed unit must keep charging each unit.

### Can incoming context find a missing source?

Keep the matched delayed phrase plan as the reference. For each destination,
sum the unit 8B rows of sources pointing to it, weighted by their outgoing
PhraseRoute scores. Normalize that sum or retain the destination row if
empty. Encode the result with the same fixed sign planes in a separate
416,682-byte directory with no stored edges. Shuffle permutes the source
rows before propagation (seed 27). Independent reuses the original codes.
No additional full vectors are gathered at query time.

Run [audit](portable_incoming.py) with protect=2 or 6 on the same three
development banks. Keep the prefix, offer one affordable alternative
from the full code ranking and resume the remaining plan, subject to
its actual call and byte costs. Explicit ranks destinations by summed
outgoing phrase weights from the prefix. Far excludes all direct phrase
neighbors of the prefix in either direction for the new proposal only.
Full means all served support sources verified, as in portable_pointer_prose.

| Policy | [Keep two](portable_incoming_pair.csv) | Gains/losses | [Keep six](portable_incoming.csv) | Gains/losses |
|---|---:|---:|---:|---:|
| Original | 482 | 0/0 | 482 | 0/0 |
| Explicit | 477 | 2/7 | 482 | 1/1 |
| Independent | 472 | 4/14 | 481 | 1/2 |
| Incoming | 479 | 8/11 | 481 | 4/5 |
| Shuffled | 459 | 0/23 | 477 | 0/5 |
| Independent far | 454 | 0/28 | 478 | 0/4 |
| Incoming far | 454 | 1/29 | 476 | 0/6 |
| Shuffled far | 459 | 0/23 | 477 | 0/5 |

Keep this diagnostic out of the default reader. The one incoming far
gain (fit400 ordinal 258) was outside the 128 gathered rows. The target
had no direct edge to the first two reads, but one of its 28 incoming
sources was the other labeled support, already planned at position
three or four. That source contributed 21.96% of the incoming weight.
In a post-hoc check, replace only the target's row before rebuilding
the fixed codes, keeping all other rows and the eligible set fixed.
Ranks below are one-based among affordable non-neighbors outside the
prefix. Exact uses full cosine for every row as an offline check.

| Target row | Code rank | Exact rank |
|---|---:|---:|
| All incoming sources | 1 | 1 |
| Only the planned contributor | 14 | 1 |
| Other 27 contributors | 230 | 20 |
| Own embedding | 3,474 | 2,885 |

This example exposes a route through an existing explicit relationship.
It cannot establish transfer to genuinely unlinked evidence.

#### Where does the read budget rule out recovery?

The p0 through p6 fields measure hindsight feasibility. Keep the
indicated number of original reads, then charge exactly one open and
all bytes of each missing support with perfect knowledge. Ignore ranking
and pool membership. These upper bounds permit replacing the entire
suffix, whereas the experiment above proposes just one alternative.

| Prefix | Already complete /560 | Recoverable original misses /78, actual spend | Recoverable misses, 8 calls and 4,096 bytes |
|---|---:|---:|---:|
| 0 | 0 | 62 | 70 |
| 1 | 0 | 61 | 69 |
| 2 | 292 | 56 | 67 |
| 3 | 376 | 50 | 64 |
| 4 | 425 | 42 | 61 |
| 5 | 449 | 26 | 51 |
| 6 | 472 | 15 | 44 |

After six reads, 32 misses exceeded the original byte spend alone
and 31 exceeded both original costs. Only two of the 15 feasible misses
needed any target beyond the prefix's direct phrase neighborhood. An
evaluation of implicit relations needs earlier decisions and separate
reporting of the common budget and actual spend.

### Can parallel relationships select the next two reads?

Keep the first two sources A and B from the matched delayed phrase
plan. For each source take up to 32 outgoing phrase neighbors, excluding
both anchors. Consider every distinct affordable pair C and D, one from
each list. Preserve the original plan when no pair fits. Otherwise open
C and D next and resume the original remaining order, skipping duplicates
and unaffordable sources. Every read is verified. The matched condition
caps costs at the original plan's actual calls and bytes per question.
The common cap is eight opens and 4,096 bytes. Both columns for four
reads are prefixes of the corresponding eight-read plan.

Use [audit](portable_parallel.py) on the three existing prose banks.
Rank uses the reciprocal square root of the product of the two one-based
link ranks. The relation score measures the cosine between C−A and D−B
after normalizing each document vector. Destination compares C to D
directly. Weighted scores multiply rank by one plus cosine. The sketch
randomly permutes and signs 4,096 coordinates, sums groups of 16 and
quantizes each row to 256 signed bytes (1,560,064 bytes total). Shuffled
permutes which document receives each sketch. Both use seed 27. The
wide controls fetch the full 8B rows for all candidate endpoints offline,
potentially beyond the original 128 gathered rows.

| [Verified results](portable_parallel.csv) /560 | Matched 4 | Matched 8 | Common 4 | Common 8 |
|---|---:|---:|---:|---:|
| Original plan | 425 | 482 | 425 | 482 |
| Link rank | 413 | 474 | 414 | 479 |
| Weighted destination | 413 | 474 | 412 | 477 |
| Weighted relation | 409 | 472 | 408 | 476 |
| Weighted shuffled relation | 413 | 474 | 413 | 478 |
| Destination alone | 314 | 436 | 312 | 462 |
| Relation alone | 300 | 420 | 300 | 453 |
| Shuffled relation alone | 299 | 426 | 297 | 457 |
| Full-width destination alone | 315 | 433 | 313 | 460 |
| Full-width relation alone | 295 | 425 | 292 | 454 |

The weighted relation changed only 11 matched pairs versus rank.
The unweighted and full-width controls were added after observing
that limited movement. Hindsight feasibility checks use labels only
after forming the proposals. An affordable pair or the fallback could
complete 507 questions by four reads matched, or 514 at the common cap.
For 292 questions the first two already sufficed.

Filter to supports=4 and lead_hits=2 for 79 questions where both early
reads were labeled sources. Under either budget 77 had a complete pair
available. Within four reads the original plan got 34, rank 37,
unweighted sketch relation two and full-width relation zero. These
are conditional counts on reused development questions. The membership
of this slice is unavailable to the reader. Preserving the candidate
lists offers a test of question-conditioned selection. Neither simple
vector differences nor destination similarity justify changing the
default plan. No answer quality assessment or new model execution.

### Does the question identify the missing pair?

Run `audit(banks, conditioned=True)` with the same ordered fit400, sixth
and mu80 banks. Freeze the first two sources, outgoing edges and costs
above. Gather the union of candidate endpoints once per question. This
touches a median of 51 distinct positions outside the 128-row pool
(95th percentile 60, maximum 63). Source budgets exclude this vector
traffic. The replay uses cached 4,096-dimensional 8B embeddings.

For unit vectors, sum scores q·C + q·D. Composition divides that sum by
the length of C+D. Fusion ranks each branch by question similarity, then
uses the inverse square root of the product of both question ranks and
both link ranks. Shifted controls substitute the previous question
within each panel, wrapping at the start, only for this scoring step.

| [Complete evidence sets](portable_conditioned.csv) /560 | Matched 4 | Matched 8 | Common 4 | Common 8 |
|---|---:|---:|---:|---:|
| Original plan | 425 | 482 | 425 | 482 |
| Link ranks | 413 | 474 | 414 | 479 |
| Sum | 353 | 467 | 353 | 482 |
| Composition | 350 | 465 | 351 | 482 |
| Fusion | 380 | 476 | 376 | 478 |
| Shifted sum | 299 | 435 | 296 | 456 |
| Shifted composition | 297 | 431 | 294 | 457 |
| Shifted fusion | 350 | 457 | 349 | 477 |

With matched budgets, fusion gains five questions and loses eleven
relative to the original plan at eight reads. The aggregate masks
variation. Sum gets 336 vs 352 on fit400, 75 vs 74 on sixth and 56 vs
56 on mu80. These are reused development panels. The metric measures
source coverage and says nothing about generated answers.

Among the 79 four-source cases with two correct anchors, 77 admit a
complete pair under matched costs. By read four, sum and composition
both recover zero complete sets, fusion 19, link ranks 37 and the
original plan 34. This slice uses labels only for diagnosis. Keep the
existing reader. A useful joint representation needs to distinguish
which additional sources complete the evidence even when those sources
score poorly against the question in isolation.

### How much can reordering the stored pointers fix?

Run `portable_pointer_expansion.audit(banks, competition=True)` on the
same three development panels. [Build-time scoring](portable_competition.py)
leaves the existing sparse edges intact. Local multiplies each phrase
weight by one plus the cosine of its centered unit 8B endpoints (factor
floored at 1e-6). Joint then divides by the geometric mean of total
outgoing weight at the origin and total incoming weight at the destination.
Graph applies that division to phrase weights alone. Shuffled uses a fixed
permutation of source embeddings before joint scoring.

Each variant packs only the resulting order into the same 32-slot
pointer format. No additional vector fetches at query time. Keep four
reads, insert at most one pointer from each of the first two anchors,
then resume the original follow_pair tail. Limit each variant to the
actual calls and bytes of the delayed phrase plan on that question.
Repacking unmodified edges and applying these limits reproduces the
original coverage and costs on every row.

| [Verified replay](portable_competition.csv) | Complete /560 | Gains | Losses | Opens | Bytes |
|---|---:|---:|---:|---:|---:|
| Original | 482 | 0 | 0 | 4,069 | 1,567,086 |
| Local | 481 | 0 | 1 | 4,028 | 1,551,184 |
| Graph | 481 | 1 | 2 | 3,995 | 1,529,523 |
| Joint | 482 | 1 | 1 | 3,982 | 1,530,641 |
| Shuffled | 481 | 1 | 2 | 4,001 | 1,531,860 |

Joint changes 249 ordered plans. Its one gain and one loss both occur
on mu80. Every variant completes 12 of the 31 cases missing evidence
from the original 128-vector pool. Keep the default unchanged.

The hindsight bound enumerates one choice per anchor, including
abstention, at the same costs and with the same tail. It admits 509
complete sets (368 fit400, 76 sixth, 65 mu80), including 18 of the 31
outside-pool cases. Even perfect selection here leaves 51 of 78 failures.
This bound is specific to the protected prefix, candidate edges, tail
order and budgets. It does not bound a reader that changes those choices.

### Can joint embeddings add missing destinations at equal storage?

Call `portable_pointer_expansion.audit(banks, neighbors=True)` with the
same ordered development banks. [The compiler](portable_neighbors.py)
centers normalized 8B source embeddings across all 6,094 sources and
renormalizes. Dense picks the 32 closest other sources by cosine. Joint
adds the unit direction of the phrase-weighted sum of outgoing neighbors
to each centered unit vector and renormalizes before finding neighbors.
Shuffled moves those messages between sources with seed 27. Mixed tables
alternate phrase and vector lists, phrase first, skipping duplicates.
The exact all-pairs build scores 128 rows at a time and scales quadratically.
Each arm serves only one 390,060-byte pointer table (44-byte header and
32 two-byte slots per source) alongside the same directory and vector
bank. No extra vector gathers or question-dependent graph construction.

As above, freeze the first four reads and match actual per-question costs.
Available means the original follow_pair list and both anchor neighborhoods
jointly contain every required source. Reachable also requires a feasible
choice of pointers under the branch, tail and budget rules. Both columns
use labels in hindsight. Complete counts actual verified plans.

| [560 questions](portable_neighbors.csv) | Available | Reachable | Complete | Complete outside pool /31 |
|---|---:|---:|---:|---:|
| Phrase | 535 | 509 | 482 | 12 |
| Dense | 521 | 496 | 450 | 2 |
| Joint | 531 | 501 | 464 | 8 |
| Shuffled | 473 | 461 | 434 | 0 |
| Mixed dense | 540 | 510 | 482 | 12 |
| Mixed joint | 543 | 512 | 481 | 12 |
| Mixed shuffled | 531 | 507 | 471 | 9 |

Joint alone gains 17 and loses three against dense alone. Mixed joint
adds three reachable cases over phrase without losing any (zero-based
fit400 #211, mu80 #1 and #69). Mixed dense misses all three and adds
one different case. The reader converts none of the three and loses one
previously complete case. Keep the existing default.

Pass CSV dictionary readers for this replay and [the prefix cost
audit](portable_incoming.csv) to `diagnose(results, costs, "mix_joint")`.
Of 79 mixed joint misses, 36 cannot fit the required whole sources after
four protected reads even with unrestricted destinations. Of the remaining
43, twelve lack a required candidate. All 31 others admit a legal plan.
Reordering or relaxing the one-per-anchor rule alone cannot address the
first 48. These are source coverage counts on reused development data.

#### Change the anchors independently of the index

Following [the reviewer's suggestion](https://github.com/dl1683/Latent-Space-Reasoning/issues/7#issuecomment-7758284705),
keep the four protected reads and original per-question caps. Seed switch
is the union of the deterministic plans from all twelve ordered pairs
of distinct protected sources. Seed bound also grants any affordable
pointer choice or abstention on each branch. For this latter bound the
six unordered pairs suffice because reversing two feasible choices
preserves their cost, covered set and remaining tail. Both measures
use hindsight and neither is a deployed reader.

| Index | Fixed complete | Seed switch | Fixed reachable | Seed bound |
|---|---:|---:|---:|---:|
| Phrase | 482 | 492 | 509 | 517 |
| Mixed dense | 482 | 493 | 510 | 517 |
| Mixed joint | 481 | 492 | 512 | 519 |

Among the 59 phrase failures with a correct lead, changing seeds raises
phrase reachability from 25 to 29. Among the other 19, it rises from
two to six. Deterministic seed switching covers five failures in each
group. Of the three added mixed joint opportunities, fit400 #211 is
already reachable by changing phrase anchors. Only mu80 #1 and #69
remain unique to mixed joint against both other seed bounds. The
strongest immediate test is selecting useful seeds without labels.

#### Can the reader actually choose a useful anchor pair?

Run `portable_pointer_expansion.audit(banks, seed_policy=True)` on the
same ordered development panels. The [selector](portable_seed_policy.py)
uses only the existing 128-source ranking, follow_pair plan, source
sizes and pinned phrase table. It compares all twelve ordered pairs
from the first four reads. Every proposal has the original delayed
plan's actual per-question call and byte limits. Score the entire
suffix after the protected reads. Break ties by prefix position, with
the original pair first. No labels enter selection.

Dense gives each destination reciprocal rank in the 8B pool, zero
outside. Flow sums 1/(source rank × pointer rank) for incoming votes
from that pool. Prefix limits voters to the first four reads in read
order. Fused adds dense and flow. Reversed reverses the pool for votes
only. These votes inspect up to 128 packed pointer lists in memory
without gathering extra vectors or opening extra texts.

| [560 questions](portable_seed_policy.csv) | Complete | Gains | Losses | Changed sets | Opens | Bytes |
|---|---:|---:|---:|---:|---:|---:|
| Original | 482 | 0 | 0 | 0 | 4,069 | 1,567,086 |
| Dense | 478 | 6 | 10 | 261 | 4,057 | 1,526,292 |
| Prefix | 478 | 0 | 4 | 168 | 4,035 | 1,540,384 |
| Flow | 482 | 3 | 3 | 225 | 4,024 | 1,531,910 |
| Fused | 483 | 3 | 2 | 203 | 4,044 | 1,534,709 |
| Reversed | 472 | 5 | 15 | 362 | 4,050 | 1,508,769 |
| Protected fused | 482 | 0 | 0 | 72 | 4,063 | 1,554,227 |
| Protected dense | 475 | 0 | 7 | 101 | 4,065 | 1,553,097 |

The selector is optional. Call `select(order, plan, sizes, table,
preserve=False)` for fused. After observing a loss on mu80 #14,
we also tested requiring every originally selected out-of-pool source
to remain in the proposal (`preserve=True`). This removed both losses
and all gains for fused. The pair field is the first zero-based
permutation index producing the chosen order. Switch reproduces the
prior 492-case union on every row.

All three fused gains (fit400 #137 and #353, mu80 #11) have a wrong
lead in hindsight. Dense also recovers all three. Among the 31 cases
missing evidence from the pool, original gets 12, dense six and fused
eleven. The observed improvement over dense is mostly in avoiding
losses. The one net gain over the original reader comes from fit400
and does not establish better performance on unseen questions. Leave
the default reader unchanged.

## Add sources without refitting the directory

Supply ordered immutable row keys at initial build to retain the original
mean and an order digest. This adds 17,132 bytes to the serialized
directory here. Keep the key list in the backing manifest. Each key
must identify a specific source version and embedding recipe. The replay
uses SHA-256 of source bytes under one fixed recipe. A host that changes
the recipe must rebuild.

```python
blob, digest = build(rows, links, bank_digest=pin, row_keys=keys)
old = Directory(blob, digest=digest, bank_digest=pin)
updated, receipt = old.extend(
    new_vectors_by_key, updated_links, prior_keys=keys,
    row_keys=updated_keys, bank_digest=updated_pin)
current = Directory(updated, digest=receipt, bank_digest=updated_pin)
```

The new key order may interleave old and new sources. Supply the entire
updated link matrix in that order, including changes among old sources.
A duplicate title can make an old link ambiguous. The host owns backing
bank verification and must publish matching versions together. A key
digest alone cannot detect a silently replaced vector under the same key.

The append operation reads old codes and shared tables, with no old
full vectors or document text. Normalize new vectors, subtract the
original mean and choose the nearest stored reconstruction in each
64-coordinate block by squared Euclidean distance. Only previously
occupied codes compete. The original spherical fit and these assignments
are different procedures. Rewriting the directory still costs work
proportional to its size. Extend supports additions only.
Older snapshots remain readable and require a keyed build before growing.

### Replace or retire a version

Call `revise` with an explicit list of keys to remove. For an edit,
retire the old immutable version key and add a fresh one. The display ID
in the host may stay the same. Supply the complete new graph and bank
digest, including on a pure removal. A prior receipt for the same ID
with changed bytes is stale. An unchanged receipt can still guide reads.

```python
blob, pin = build(rows, links, bank_digest=bank_pin, row_keys=keys, replayable=True)
directory = Directory(blob, digest=pin, bank_digest=bank_pin)
new_blob, new_pin = directory.revise(
    {new_version: new_vector}, current_links, removed=[old_version],
    prior_keys=keys, row_keys=current_keys, bank_digest=current_bank_pin)
```

This withdraws sources from routing. **The original mean and learned
tables still reflect the initial fit.** Rebuild from retained vectors
when their contents must exclude retired data. Hosts must separately
retire old versions of files, banks and snapshots. Revision requires
at least one live source.

Initial spherical assignments can differ from the nearest reconstruction
used by extension. For reproducible reinsertion, choose `replayable=True`
when building. This fits the same tables, then assigns every initial
row with the update rule. The snapshot preserves the original count
of valid centroids per block even after their last occupant disappears.
This option concerns repeated use of the same fitted tables, identical
vectors and numerical environment. A new fit can still change codes.

### Withdrawal and reinsertion on cached 8B vectors

Start with the 6,094-source sorted union below. Run the ordinary keyed
build and replayable build separately. Withdraw all 4,000 fit400 keys
with an empty additions dictionary. Recompile mentions from the remaining
2,094 bodies and export a new bank. Compare with a new ordinary keyed
fit on exactly these bodies. Run the same single-search directory follow
policy as the growth replay. Only the sixth and mu80 questions retain
their inventories in this phase. All 4,000 old candidate receipts from
the ordinary full bank were rejected by the reduced reader. Surviving
codes matched by key and the new graph matched the fresh build.

Reinsert the original 4,000 vectors with extend, restoring the initial
key order, links and bank. In the ordinary build 9,053 code bytes changed
across 3,300 reintroduced sources. In the replayable build all codes,
tables, means, centroid counts and graph arrays matched its own initial
snapshot. Its initial assignments differed from the ordinary build in
14,200 bytes. The new fixed-order distance calculation also reproduced
all previous growth assignments on the 800 and 1,294 added rows.

| State | Complete sets | Support hits | Off-target bytes |
|---|---:|---:|---:|
| Withdrawn, ordinary | 126/160 | 316 | 354,061 |
| Withdrawn, replayable | 126/160 | 316 | 353,590 |
| Retained sources refitted | 127/160 | 317 | 352,569 |
| Initial ordinary fit | 435/560 | 1,172 | 1,079,687 |
| Reinserted, ordinary | 434/560 | 1,170 | 1,085,384 |
| Reinserted, replayable | 434/560 | 1,169 | 1,084,858 |

The [paired rows](portable_retire.csv) reuse the original refit outcomes
from portable_growth.csv for initial. Canonical denotes replayable.
Blank withdrawn columns mark retired inventories. Both reduced indexes
lost one complete set and gained zero against the fresh reduced fit.
Reproducibility comes with a small observed coverage cost on these
familiar TRAIN cases. The default build remains unchanged.

### Paired growth replay

Run `portable_directory_replay.growth(banks, questions)` with the same
three banks below in fit400, sixth, mu80 order. Start with 4,000 sources,
add 800 more 2Wiki passages and then 1,294 MuSiQue passages. Build the
heading graph independently at each size. Verify that each old code
survives by key. Adding 2,094 vectors in one call produced the same codes
as the two stages in this run.

Use the [single-search lead policy](portable_search_session.md) with
the same exact-vector and verified read budgets. Every final refit
case reproduced the earlier directory ignore arm on complete sets,
support hits, calls, bytes and off-target bytes. Blank original fields
in the [paired results](portable_growth.csv) are questions introduced
after the first build.

| Questions | Initial / 4,000 sources | Extended / 6,094 | Refit / 6,094 |
|---|---:|---:|---:|
| First 400 | 317 | 316 | 317 |
| Next 80 | — | 66 | 66 |
| MuSiQue 80 | — | 52 | 52 |
| All 560 | — | 434 | 435 |

Of the 317 initial successes, extension retained 315 and refitting
retained 313. Against refitting, extension gained three complete sets
and lost four across the full 560. Both spent 4,349 reads. Extension
used 1,085,416 off-target bytes versus 1,079,687 for refitting.
The [graph control](portable_search_session.md) still leads at 439.

One CPU run timed directory creation including serialization at
0.038 and 0.051 seconds for the two increments, 0.086 seconds combined
in a single call and 3.668 seconds for the final fresh fit. Both final
directories occupied 1,491,012 bytes. These are observations on cached
8B vectors. The harness separately rebuilt the backing bank, graph and
search index. Those costs, model inference and disk publication are
excluded. This tests maintenance of the compressed index on familiar
TRAIN questions. It gives no evidence for end-to-end incremental neural
encoding or long-term stability under repeated distribution shifts.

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

## Multi-turn orientation from an external harness

The [portable reader](portable_remaining.py) accepts a pinned directory
alongside a pinned vector map. Build both against the same ordered
manifest. Use the digest of the actual portable map as bank_digest.

```python
from pathlib import Path
from atlas.benchmarks.portable_remaining import export
from atlas.benchmarks.portable_directory import build

bank, pin = export(ids, bodies, rows, links, runtime=runtime)
directory, directory_pin = build(rows, links, bank_digest=pin)
Path("bank.npz").write_bytes(bank)
Path("directory.npz").write_bytes(directory)
```

Keep both files private and retain both digests independently. Run the
reader with its sibling portable_directory.py present and NumPy installed.

```sh
python -I atlas/benchmarks/portable_remaining.py bank.npz --digest "$PIN" --runtime "$RUNTIME" --directory directory.npz --directory-digest "$DIRECTORY_PIN"
```

In directory mode send one JSON object per line. Each request contains
the current 4096-wide query vector and optionally ranked search **IDs**
from this snapshot, prior whole-source receipts, limit and max_bytes.
The two limits apply to **new** reads. The host tracks the overall
budget. Example host logic using a JSON-lines send function and a
verified_open function that validates the ID, byte count and SHA-256.

```python
opened = []
for vector, hits, remaining_calls, remaining_bytes in turns:
    if remaining_calls <= 0 or remaining_bytes <= 0:
        break
    reply = send(dict(vector=vector.tolist(), search=hits, opened=opened,
                      limit=remaining_calls, max_bytes=remaining_bytes))
    for receipt in reply["candidates"]:
        body = verified_open(receipt)
        opened.append(receipt)
```

The reader excludes validated receipts before gathering up to 128 rows.
For a continuation of the same question, optionally pass
`follow_last=True` alongside a nonempty ordered receipt list. The
[two-search replay](portable_search_session.md) explains when to use it.
It stores no conversation state. It cannot prove that the caller performed
an open. Packed maps decode selected rows only. Their approximate scores
can differ from float32. Without the directory flags the original two-stage
protocol remains available.

The isolated float32 CLI reproduced the hybrid full-hit decisions, call
counts and verified byte counts on all 560 rows. Reissuing the same query
and search hits with the verified receipts and a separate two-call,
1,024-byte allowance produced 1,117 verified reads with no source repeated
from the first request. This tests continuation mechanics only.

## Read choice on frozen pools

Run the search replay with compare_reads=True to reuse the exact 128
positions for each policy. Keep the original lead, neighbor and seed vote.
Paired gives each selected source in order one additional chance to
propose its highest-ranked affordable unseen neighbor. Resume dense order
when caught up. Fusion orders the remaining positions by summed reciprocal
ranks (offset eight) from the dense shortlist and first 128 positive BM25
hits. Each missing external hit contributes zero. The default remains dense.

| Pool | Tail | Fixed full | Matched full | Matched gains/losses | Matched bytes |
|---|---|---:|---:|---:|---:|
| Hybrid | Dense | 435 | 435 | — | 1660039 |
| Hybrid | Paired | 436 | 433 | 14/16 | 1633762 |
| Hybrid | Fusion | 430 | 425 | 10/20 | 1564702 |
| BM25 | Dense | 439 | 439 | — | 1684160 |
| BM25 | Paired | 443 | 443 | 16/12 | 1657854 |
| BM25 | Fusion | 429 | 421 | 6/24 | 1581815 |

Fixed allows eight calls and 4,096 bytes. Matched further caps calls and
bytes at each pool's actual dense plan cost per question. The small gain
on BM25 did not transfer to the hybrid. [Paired rows](portable_directory_reads.csv)
use the same panel and ordinal keys. Changed means a different set of
verified sources. The earlier candidate and read metrics reproduced on
every row. These are development comparisons, without answer grading.
