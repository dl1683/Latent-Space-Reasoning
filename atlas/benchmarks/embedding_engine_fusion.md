# Bounded fusion on the mixed 8B corpus

The [engine replay](https://github.com/dl1683/Latent-Space-Reasoning/blob/e95dc374/atlas/benchmarks/embedding_engine_fusion.py) calls Atlas.orient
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

| [Mode](https://github.com/dl1683/Latent-Space-Reasoning/blob/46d8d678/atlas/benchmarks/embedding_engine_fusion.csv) | Complete pool | 2Wiki /480 | MuSiQue /80 | CoSQA /160 | Verified /720 | Calls | Bytes |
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
The [comparison](https://github.com/dl1683/Latent-Space-Reasoning/blob/e95dc374/atlas/benchmarks/embedding_engine_matched.py) preserves the two engine
rankings and the heading expansion above. Reorder uses Directory.plan
on just the 16 bounded proposals. Index uses the fixed sign directory
and block4 store on the same frozen document rows. Hybrid interleaves
the 16 bounded positions with the index proposals before linked
refinement. Index and hybrid each fetch 128 distinct compressed rows,
then use Directory.plan. The hybrid additionally runs the engine.
These are source-read comparisons. Vector traffic, CPU time and index
sizes differ. A deployment would supply its own read caps.

| [Matched replay](https://github.com/dl1683/Latent-Space-Reasoning/blob/46d8d678/atlas/benchmarks/embedding_engine_matched.csv) | Complete pool | 2Wiki /480 | MuSiQue /80 | CoSQA /160 | Verified /720 | Calls | Bytes |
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

## Choose reads on the same 128 candidates

Run `replay(..., matched=True, selection=True)` and retain the five
[selection arms](https://github.com/dl1683/Latent-Space-Reasoning/blob/46d8d678/atlas/benchmarks/embedding_engine_selection.csv). The replay checks
every verified read against the same rrf caps as above. It reproduced
the matched replay's seven earlier arms on all 720 questions.

A harness can also call [select](https://github.com/dl1683/Latent-Space-Reasoning/blob/e95dc374/atlas/benchmarks/embedding_engine_selection.py) with
two ranked lists of source positions and a shared array of byte sizes.
Pass compare=True to return all five plans, or omit it for Steep alone.
The first list defines the candidate pool. The second contributes
ordering information only. Remove positions outside the first list
before assigning ranks. No query text, vectors or labels enter select.

```python
from atlas.benchmarks.embedding_engine_selection import select

plan = select(primary, secondary, sizes, calls=8, budget=4096)
```

Here primary is the complete hybrid ordering after heading planning,
before applying byte and call caps. Secondary is the linked bounded
order. Weave alternates lists, primary first, skipping duplicates.
Fusion sums reciprocal ranks with offset eight. Steep sums inverse
squared ranks starting at rank one, with zero for a missing position.
All three greedily skip unaffordable reads. Packed maximizes the same
steep utility over subsets satisfying both caps. Single uses the same
optimizer on the primary order alone. Optimization uses dynamic
programming over calls and bytes. It optimizes the ranking proxy only.

| [Same hybrid pool](https://github.com/dl1683/Latent-Space-Reasoning/blob/46d8d678/atlas/benchmarks/embedding_engine_selection.csv) | 2Wiki /480 | MuSiQue /80 | CoSQA /160 | Verified /720 | Calls | Bytes |
|---|---:|---:|---:|---:|---:|---:|
| Original hybrid | 325 | 47 | 154 | 526 | 4,948 | 1,571,562 |
| Weave | 345 | 49 | 153 | 547 | 5,111 | 1,571,570 |
| Fusion | 338 | 51 | 155 | 544 | 5,168 | 1,576,998 |
| Steep | 347 | 49 | 153 | 549 | 5,146 | 1,577,676 |
| Packed | 338 | 49 | 153 | 540 | 5,326 | 1,572,247 |
| Single | 318 | 46 | 154 | 518 | 5,115 | 1,563,422 |

Steep gained 36 and lost 13 against hybrid, and gained 42 and lost 19
against bounded with links. It retained all 473 shared successes,
recovered 74 of the 106 disagreements and added two cases neither
earlier plan solved. The common caps still allowed 198 more calls and
6,114 more bytes than hybrid in aggregate. CoSQA lost one net case.
Packed gained three and lost 12 vs Steep. Optimizing rank utility
did not improve evidence recovery. Steep was selected after examining
these familiar panels and only led Weave by two. Keep this optional
until tested on independent questions. No engine defaults changed.

## Replace an unexecuted plan within its own costs

```python
from atlas.benchmarks.embedding_engine_selection import replan

replacement = replan(primary, secondary, sizes, baseline)
```

Use positions from one pinned inventory. Pass the complete primary
priority list before budget filtering, the linked bounded order, positive
source byte lengths and the intended hybrid read plan. The replacement
uses at most the baseline's number of reads and sum of source lengths.
The original need never be executed. Verify the returned positions
through the host ledger. These limits concern whole-source payloads.
They exclude the cost of producing either ranking.

Run the same replay with `matched=True, selection="costs"`. Every
variant uses the same 128-position pool. Nominal repeats Steep under
the previous rrf caps. Count and Bytes tighten just one cap to actual
hybrid spend. Strict tightens both. Membership also tightens both but
replaces secondary order with primary order among secondary members.
Primary drops the second ranking entirely and consumes the full heading
priority list greedily. This can differ from the original hybrid, which
checks affordability while constructing its heading priorities.

| [Budget replay](https://github.com/dl1683/Latent-Space-Reasoning/blob/46d8d678/atlas/benchmarks/embedding_engine_costs.csv) | 2Wiki /480 | MuSiQue /80 | CoSQA /160 | Complete /720 | Calls | Bytes |
|---|---:|---:|---:|---:|---:|---:|
| Original hybrid | 325 | 47 | 154 | 526 | 4,948 | 1,571,562 |
| Nominal | 347 | 49 | 153 | 549 | 5,146 | 1,577,676 |
| Count | 346 | 49 | 153 | 548 | 4,887 | 1,541,647 |
| Bytes | 350 | 49 | 153 | 552 | 5,098 | 1,545,156 |
| Strict | 349 | 49 | 153 | 551 | 4,855 | 1,510,807 |
| Membership | 332 | 47 | 155 | 534 | 4,893 | 1,553,694 |
| Primary | 326 | 47 | 154 | 527 | 4,941 | 1,569,689 |

Strict gained 36 and lost 11 against the original hybrid. It retained
all 473 cases previously solved by both hybrid and linked bounded,
completed 76 of their 106 disagreements and solved two additional
cases. Its 25 net gains break down as +19 fit400, +5 sixth, +2 MuSiQue
and −1 code. Relative to Membership it gained 30 and lost 13, so the
secondary order helped on this panel. Tightening a byte cap can change
which document fits next. Strict gained four and lost two vs Nominal.
The replay reproduced the nominal receipts and all previous matched
controls. The selected ranking rule and these caps have been examined
on the same development questions. Independent transfer remains open.

## Use the joint reader from a harness

The opt-in [JointReader](https://github.com/dl1683/Latent-Space-Reasoning/blob/e95dc374/atlas/benchmarks/joint_reader.py) accepts whole UTF-8 sources, one
versioned pointer per source and trusted 4,096-dimensional 8B vectors keyed
by source ID. Use the same encoder space for queries. Preserve the active
pointer order for reproducibility. The builder verifies source bytes and
constructs the heading graph, sign directory and packed refinement store.
It does not retain the source bodies or full input vectors.

```python
from atlas.benchmarks.joint_reader import JointReader

reader = JointReader(snapshot_id, pointers, bodies_by_id, vectors_by_id)
# Optional. A host without search can omit proposals.
proposals = engine.orient(
    question, k=16, evidence_set=True, hybrid_bm25=True,
    subqueries=[question], fusion_mode="bounded_rrf", diversify_cad21=False,
).pointers
plan = reader.plan(snapshot_id, query_vector, proposals, calls=8, max_bytes=4096)
# Or plan and fetch in one call. No need to run plan first.
pairs = reader.read(snapshot_id, query_vector, fetch, proposals)
```

The host supplies `fetch(snapshot_id, source_id, source_version, start, end)`
and enforces the pinned snapshot and version. Return exactly the requested
bytes. The reader verifies each digest before returning pointer/bytes pairs.
Rebuild after changes. A mismatched proposal, duplicate source or failed
verification raises an exception. The host owns any retries and their costs.
This prototype covers one whole-source read per selected item. Documents
larger than the available budget are skipped. Without proposals it uses the
directory plan alone.

### Direct reader replay

On the same mixed bank, use the active pointers and map each source ID to
its cached document vector. For each query call read with the cached query
vector and a pinned in-memory slice callback. With the bounded proposals
above and base_calls/base_bytes from embedding_engine_matched.csv, every
question reproduced the strict coverage flag, call count and byte count in
embedding_engine_costs.csv. Then use fixed caps of 8 calls and 4,096 bytes
for both arms, independent of any prior plan or receipt. Count complete
source sets with the same changed-target exclusion as replay.

| Fixed caps | fit400 | sixth | MuSiQue | CoSQA | Total | Calls | Bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Directory alone | 312 | 66 | 53 | 154 | 585 | 5,645 | 2,007,333 |
| With bounded proposals | 324 | 65 | 52 | 153 | 594 | 5,592 | 1,881,608 |

The nine net gains come entirely from fit400, with one loss on each
other panel. These totals use different budgets from the strict replay.
They exclude search, encoding and index costs. No independent validation,
answer quality or latency claim.

### Optional cross-source phrase links

Construct JointReader with `phrase_links=True` and pass `follow=True` to
plan or read. This adds a private table of up to 32 destinations per source
ranked by shared uncommon token sequences (459,692 bytes for 7,182 sources,
excluding builder memory). The reader keeps the first four planned sources,
tries one affordable neighbor of each of the first two, then fills remaining
slots from the original plan. Both original costs are upper bounds. This
can reach beyond the 128 refined vectors without another vector lookup.
Plans of four or fewer reads cannot benefit. Rebuild on every snapshot.

Run [joint_reader_switch.replay](https://github.com/dl1683/Latent-Space-Reasoning/blob/e95dc374/atlas/benchmarks/joint_reader_switch.py) with the same
6,606 distractors and frozen 8B document and query lookup for the 576
synthetic sources in embedding_switch. Use no host proposals. Rebuild for
each assignment and phase. Only 64 dispatches change per assignment. Both
possible trips remain searchable. Count success only if both the dispatch
and correct trip are read. Outside counts edited successes whose trip was
absent from the original refinement pool.

| Assignment | Before /64 | Edited /64 | Outside | Unchanged after /32 |
| --- | ---: | ---: | ---: | ---: |
| Original | 61 | 63 | 43 | 31 |
| 17 | 60 | 60 | 44 | 32 |
| 43 | 61 | 60 | 47 | 30 |
| 91 | 59 | 60 | 45 | 30 |

With follow off there were zero complete pairs in either phase, despite
reading every changed dispatch. With follow on, 179 of 243 edited successes
needed a destination outside the shortlist. Neither mode opened an obsolete
trip after the edit. These are repeated synthetic question templates with
explicit phrase overlap. The result measures a lexical graph added to the
8B index. It cannot establish that the embeddings learned these relations.

On the original assignment's edited corpus, also run the same two modes on
the 720 public development questions, counting altered code targets as
misses. Coverage changed from 585 to 583 (20 gained, 22 lost). By panel,
fit400 moved 312 to 311, sixth 66 to 68, MuSiQue 53 to 50 and CoSQA
remained 154. Keep this switch optional.

### Does recovery require going beyond shared wording?

Run [joint_reader_overlap.replay](https://github.com/dl1683/Latent-Space-Reasoning/blob/e95dc374/atlas/benchmarks/joint_reader_overlap.py) on the same
6,606-source bank, supplying aligned question text for fit400, sixth and
MuSiQue only. Count each required source once per question. Atlas generic
tokens present in at most 330 sources qualify as uncommon. Shared means
at least one such token also occurs in another required source. Direct
means at least one occurs in the question. These indicators measure possible
lexical cues, including incidental ones. Neither tells us which cue was used.

| Shared | Direct | Sources at 5% | In default plan at 5% | Sources at 1% |
| --- | --- | ---: | ---: | ---: |
| No | No | 0 | 0 | 7 |
| No | Yes | 257 | 247 | 490 |
| Yes | No | 155 | 97 | 237 |
| Yes | Yes | 903 | 822 | 581 |

At 1% (66 sources) the reader recovered four of seven with neither cue.
This is too little coverage to establish performance without lexical cues.
Select independent questions with neither cue before comparing systems.

For diagnosis, take the actual first planned source, then retain cases
where it was required and score each other required source. Center unit
8B vectors on the corpus mean and normalize again. Rank the entire bank
excluding the lead. Count a hit in the top seven. Sum adds the lead to
the query, the control substitutes the previous question's lead in the
same panel with wraparound, and residual projects out the actual lead.

| Shared at 5% | Direct at 5% | Targets | Query | Lead | Sum | Control | Residual |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| No | Yes | 126 | 117 | 0 | 32 | 74 | 126 |
| Yes | No | 143 | 21 | 49 | 35 | 9 | 9 |
| Yes | Yes | 432 | 332 | 75 | 223 | 207 | 308 |

The residual recovered all 126 targets in one group but lost ground on
the other groups. Labels define these groups after ranking and cannot
select a policy at query time. These full-bank diagnostics ignore byte
limits and cost more than the reader. They do not warrant a default change.

### Disjoint TRAIN screen before scoring

Use [joint_reader_screen.panel](https://github.com/dl1683/Latent-Space-Reasoning/blob/e95dc374/atlas/benchmarks/joint_reader_screen.py) with the pinned
2Wiki train-00000 shard, MuSiQue-Ans TRAIN JSONL and CoSQA snapshot root
from embedding_code_transfer. It returns screening counts, additions keyed
by source digest and (dataset, question, support IDs, overlap scores).
Use the entire 6,606-source reference corpus plus all 1,630 additions in
one index. Keep case metadata outside the reader.

Exclude normalized question matches and any normalized title or body
overlap with the original replay, including distractors. Require distinct
nonempty titles and bodies, at least two supports and unchanged supporting
text after sanitization. For each support compute the minimum document
frequency among tokens also in the question or any other support, using
the corpus size if there are none. Higher scores mean weaker lexical cues.
Screen for at least one score above 66 on the reference bank. Resolve
overlaps between candidates in SHA-256 order of question ID, then recompute
scores on the full 8,236 documents. No retrieval results enter selection.

| TRAIN | Rows | Passed disjointness and structure | Eligible | Selected | Above 82 | Above 411 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2Wiki | 83,727 | 10,696 | 108 | 87 | 83 | 1 |
| MuSiQue | 19,938 | 7,725 | 153 | 38 | 38 | 6 |

Each qualifying question has exactly one support above the respective
threshold. Four cases dropped below the 1% cutoff after pooling and stay
in the 125-question complete-set denominator. The 286 supports fit within
eight calls and 4,096 bytes per question. No held split was opened.
Disjointness is relative to the 720-question replay. Other TRAIN studies
may have used these records. Common words, paraphrases, distractor links
and pretraining can all still help.

For the first evaluation, report verified recovery of the 121 low-overlap
sources as primary, all 125 complete sets and the seven stricter cases
separately. Compare default JointReader, follow, centered dense retrieval
and BM25 under the same fixed caps. Report calls and bytes. Keep the
original 8B encoder and prompts fixed and report each dataset separately.
This is a proposed evaluation. The screen did not encode the new inputs.

### Four-way comparison and development rehearsal

Use [joint_reader_comparison](https://github.com/dl1683/Latent-Space-Reasoning/blob/e95dc374/atlas/benchmarks/joint_reader_comparison.py) with the
screened additions and trusted span-pooled 8B rows. Mapping keys are
whole-source SHA-256 hex digests and exact question strings. Use the same
encoder and pooling as embedding_source_map.prepare. The screened additions
have 1,733 distinct spans under the existing Atlas snapshot builder and
125 questions. The largest support set needs four calls and the maximum
total support size is 3,211 bytes.

```python
from atlas.benchmarks import joint_reader_screen, joint_reader_comparison

_, additions, cases = joint_reader_screen.panel(wiki, mu, code_root)
bank = {**reference_by_digest, **additions}
joint_reader_comparison.check_panel(additions, cases, bank)
results = list(joint_reader_comparison.replay(bank, document_rows, query_rows, cases))
```

Before scoring, check_panel authenticates the additions and expected
support labels, checks all actual source bytes against their keys, verifies
the reference digest set and recomputes document frequencies for every
support on the merged bank. The SHA-256 of concatenated sorted lowercase
source digest strings (no separators) from the cached 6,606 sources was
`a1fa8fdf98e23c461d5290a00517b2f0c8dd6e3b025cfe148146963c474db7ad`.
The TRAIN rebuild matched it. The 8,236-source bank produced
`b8ee0b17253fd841afcc1459820040fc366d1a6c96a27f0ada21bee6017e5694`.
All 286 support scores matched. This check covers the source and label
inventory. Vector provenance is a separate responsibility.

This comparison uses independently encoded sources. It tests index
behavior, including links between documents. It cannot measure gains
from joint contextual encoding. The weak group permits shared common
tokens, combinations of common terms and paths through distractors.

For each arm sum its weak and strict hit columns against the corresponding
weak and strict source counts. Sum full against the number of questions.
Each plan gets a fresh OpenLedger with eight calls and 4,096 bytes. Only
whole files passing SHA-256 verification count. BM25 uses joint_mteb_diffusion
word tokens with k1=1.2 and b=0.75. Dense centers normalized rows and query
on the mean document vector and renormalizes before exact cosine scoring.
Both controls use stable digest order to break ties and skip unaffordable
sources. Reader and follow have no external proposals. Search and index
costs are excluded.

Rehearsal only on the original 6,606 sources and 560 prose questions.
Recompute frequencies with joint_reader_screen.overlap for each question.
Only seven source occurrences qualify at 1% and none at 5%.

| Arm | fit400 | sixth | MuSiQue | Complete /560 | Weak /7 | Calls | Bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 | 232 | 44 | 16 | 292 | 3 | 4,413 | 1,663,423 |
| Dense | 264 | 50 | 55 | 369 | 4 | 4,399 | 1,684,405 |
| Reader | 312 | 66 | 53 | 431 | 4 | 4,365 | 1,654,445 |
| Follow | 311 | 68 | 51 | 430 | 6 | 4,119 | 1,556,665 |

The reader's aggregate gain over dense is confined to 2Wiki. It uses a
heading graph as well as compressed vectors, so this comparison alone
cannot identify the cause. The disjoint 125 questions remain unscored.

### Isolate heading links from vector compression

Pass `controls=True` to the same replay. The default four arms are unchanged.
These exploratory results use only the previous 560 prose questions.
Every cell counts complete verified source sets at eight calls and 4,096
bytes. All variants use a 128-source pool. Exact rows score all 6,606
vectors first. Directory rows scan sign codes and refine up to 128 vectors.
The uncentered variants use cosine similarity on unit rows.

* Candidate links keep the first 96 proposals and prioritize neighbors
  of the eight best refined leads for the last 32 positions.
* Planning links use the directory's neighbor and seed votes to prioritize
  reads within the pool. With planning off, take affordable reads in score order.
* Both steps use the same symmetric heading graph. No phrase follow or
  external search proposals are used in these controls.

| Ranking | Neither | Candidate only | Planning only | Both |
| --- | ---: | ---: | ---: | ---: |
| Exact centered | 369 | 369 | 401 | 433 |
| Exact uncentered | 363 | 363 | 394 | 434 |
| Directory with float refinement | 362 | 364 | 390 | 435 |
| Directory with four-bit refinement | 361 | 363 | 389 | 431 |

The final cell reproduced every default reader plan in order. Among the
four four-bit variants, 47 questions succeeded only with both link steps.
Ten failed with both but succeeded under at least one alternative.
Holding both steps fixed, the four-bit reader gained one and lost five
against float refinement, and gained 11 and lost 13 against exact centered
retrieval. The latter completed 381/480 on 2Wiki and 52/80 on MuSiQue,
using 4,328 calls and 1,710,091 bytes.

Heading links suffice to reproduce the aggregate advantage over the
original dense control. The compressed reader retains similar coverage
with fewer full-width comparisons. This does not establish lower latency,
statistical equivalence, or learned cross-source inference. Include an
exact dense arm with the same links when assessing compression.
