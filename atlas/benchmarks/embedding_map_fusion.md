# Use the corpus map with a harness search ranking

For an authorized snapshot, supply a finite sequence of current Atlas pointers
from search. Include the tail beyond the read budget. The harness can inspect
the plan without reading any evidence, or let the map execute it directly.

```python
vector = encode_query(question)
order = bank.hybrid_plan(vector, search_order)
# Or execute with verification and one shared budget
ledger = OpenLedger(paths, 8, 3072)
pairs = bank.read(ledger, question, vector, search_order=search_order)
```

Use a fresh iterator or a reusable tuple for each invocation. Build or restore
the bank as in [embedding_source_map.py](embedding_source_map.py). Both
orders must refer to the same question and revision. All supplied pointers
must be active and match the snapshot. The caller remains responsible for
authorization, query identity, and independently verifying any plan it executes.
The plan alone supplies no evidence.

The first 16 distinct search spans and first 16 map proposals each contribute
1/(4 + one-based rank) per pointer. Ties use first occurrence with map first.
Different spans of one source can both be useful. No scores, calibration,
additional model, or preliminary reads are needed. With search_order omitted,
read keeps the original map behavior. With expand=False only the map's heading
expansion is disabled.

## Inspect a plan before opening sources

```python
plan = bank.preview(vector, max_calls=8, max_bytes=3072,
                    search_order=search_order, rerank_links=True)
report = plan.describe()
next_reads = [row for row in report["candidates"] if row["read"] is not None]
# When ready, execute the original plan once without ranking again.
pairs = plan.read(OpenLedger(paths, 8, 3072), question)
```

The JSON-ready report contains private pointer metadata and a snapshot
digest. Keep it inside the authorized harness. It contains no passage text.
The plan object remains local. Editing the report cannot change execution.
Use the same question, snapshot, and limits with a fresh ledger.
For the map alone omit both search_order and rerank_links.

* Ranks are one-based. A missing rank means absent from that shortlist.
  raw_rank precedes heading expansion. map_rank and search_rank are the
  ranks supplied to fusion. expanded_from names the strongest source
  unit IDs responsible for a heading proposal, including ties.
* fusion_score is the sum of reciprocal rank contributions. link_votes
  lists contributing unit IDs and individual bonuses. final_score adds
  those bonuses. Map-only plans omit scoring by returning null scores.
  Scores are ranking weights, with no probability interpretation.
* read gives the predicted open number. skip explains a byte or call
  limit. planned_calls and planned_bytes assume all selected spans verify
  and the caller consumes the plan. Execution supports stream and stop.

All 480 linked hybrid previews predicted the exact ordered spans, calls
and bytes of the verified replay. On 172 questions a later span fit after
a byte-limit skip. Both shortlists below include heading expansion.

| Read present in | 2Wiki opens | MuSiQue opens | 2Wiki sets needing it | MuSiQue sets needing it |
|---|---:|---:|---:|---:|
| Both lists | 2203 | 361 | 350 | 51 |
| Map only | 421 | 103 | 8 | 8 |
| Search only | 403 | 107 | 14 | 0 |

For each column of complete sets, remove all verified intervals in the
given category without refilling, then count lost completions. Categories
can overlap at question level. This measures dependence on actual reads.
It does not show what a differently ranked plan could recover. Among the
1,034 single-list reads, 987 were outside annotated sources. Dropping
all of them would also lose evidence that mattered for some questions.

## Development replay

Use the combined 5,294-source TRAIN snapshot and cached 8B vectors described
in [the update study](embedding_source_update.md). Use centered bits.
Use the exact `ranked` tuple in [controls](embedding_map_audit.py) before
budget filtering as search_order. This combines four two-pass leads, their
heading proposals, remaining two-pass results and BM25 tail. Plain search
is the separate two-pass baseline. Each policy can open eight spans up to
3,072 bytes total per question. Every returned interval was verified.
The map and heading-only intervals matched the earlier controls on all 480
questions. Count all required sentence intervals on 2Wiki and all required
paragraphs on MuSiQue. Changed supports remain misses.

| Plan | 2Wiki /400 | MuSiQue /80 |
|---|---:|---:|
| Search | 277 | 38 |
| Search plus headings | 307 | 41 |
| Map plus headings | 317 | 52 |
| Reciprocal rank fusion of both expanded plans | 336 | 51 |
| Alternate the same plans, map first, skip duplicates | 315 | 51 |
| Fusion without map heading expansion | 280 | 49 |
| Substitute BM25 for the map in fusion | 238 | 27 |
| Substitute the preceding question's expanded map, wrapping at zero | 184 | 11 |

| Panel and plan | Opens | Bytes | Bytes outside annotated sources |
|---|---:|---:|---:|
| 2Wiki map | 3006 | 1040424 | 659875 |
| 2Wiki fusion | 3031 | 1025181 | 624389 |
| MuSiQue map | 551 | 228520 | 167147 |
| MuSiQue fusion | 572 | 227950 | 168868 |

Fusion wins/loses 29/10 and 3/4 against the map, 71/12 and 14/1 against
plain search. It spends more calls than the map and fewer than plain search
(3094 and 603). The caps match, actual spend differs. Index construction,
search, and encoder costs are excluded. Unannotated sources can still be useful.

The [discovery audit](discovery_audit.py) finds 54 and 20 required
question/source pairs covered by fusion beyond the union of both lexical
controls, down from 61 and 26 for the map. Adding the standalone map to
the control union leaves just 6 and 0. Most benefit is selecting a better
combination of existing proposals. Explicit heading relationships matter.
This does not establish implicit reasoning, answer accuracy or generalization
to new corpora. Keep fusion optional.

## What could a better reader recover?

On a second replay, every fused plan reproduced its saved verified intervals.
Keep ordered triples `(p.source_id, p.byte_start, p.byte_end)` from
`hybrid_plan` privately. After reads, pass aligned lists of labels, plans,
verified interval dictionaries and the changed source set to
[`diagnose`](embedding_plan_audit.py). Use one invocation per panel.
It checks greedy skip-to-fit receipt agreement. The caller must verify
source identity and revision at read time. Use only fixed rankings.

| Outcome, mutually exclusive | 2Wiki | MuSiQue |
|---|---:|---:|
| Complete as read | 336 | 51 |
| Different selection could fit all evidence | 45 | 12 |
| At least one required source absent | 10 | 12 |
| All sources proposed, required bytes absent | 6 | 5 |
| All bytes proposed, no subset fits | 0 | 0 |
| Changed support | 3 | 0 |

For a fixed pool, a label-aware reader could reach at most 381 and 63.
The calculation charges each whole proposed span, including any overlap.
It minimizes bytes by trying every span covering the first missing byte,
recursing with one fewer call. The reader never gets these labels.

For the 16 and 17 missing-source or missing-span cases, repeat the feasibility
test with extra proposals at unchanged read caps. Adding every sibling span
from already proposed documents makes 6 and 5 additional cases feasible.
Separately, adding the first 128 unexpanded binary map hits makes 4 and 7
feasible. Adding 128 BM25 hits instead makes 4 and 6 feasible. Adding both
makes 8 and 10 feasible, versus 2 and 5 when adding only 32 from each.
These are overlapping hindsight ceilings. No such expansion was used in
the reported reads. Selection has the most headroom on 2Wiki. On MuSiQue
the pool itself excludes the answer evidence more often than selection fails.

## Optional link reranking

Pass `rerank_links=True` with `search_order` to either `bank.read` or
`bank.hybrid_plan`. The default stays off. This can also be used with
`expand=False` to disable the initial heading expansion while retaining
one final reordering. It uses the same compiled heading graph, no further
encoder calls and no preliminary document reads.

Start with the fused scores above. Of the first eight proposals, only the
first occurrence of each source votes. For each outgoing heading link,
add the original score of the voter times the stored edge weight to the
target opening span if present. The weight is the inverse square root
of the one-based token position of the first matching heading in the body.
Sum bonuses once and sort stably. No new candidates enter the plan.
An in-memory source ID lookup is additional Python metadata. The serialized
map and matrix sizes are unchanged.

On the same TRAIN replay, compare using the strongest incoming vote alone,
also crediting reverse edges, rotating bonus destinations seven slots
within the plan, and widening the pool. For widening, append unseen pointers
from the first 128 unexpanded map and first 128 BM25 results, in that order
with zero starting score. Keep the same eight voters.

| Ranking | 2Wiki /400 | MuSiQue /80 |
|---|---:|---:|
| Fusion | 336 | 51 |
| Sum of votes | 350 | 51 |
| Strongest vote | 349 | 51 |
| Forward and reverse | 341 | 52 |
| Rotated destinations | 326 | 51 |
| Wider pool with sum | 350 | 51 |

Against fusion alone the sum wins 17 and loses 3 on 2Wiki, with no
MuSiQue outcome changes. All 480 API orders matched the independent
calculation, and all baseline intervals reproduced. Verified reads with
the sum used 3,027 calls and 1,029,162 bytes on 2Wiki (618,695 outside
annotated sources) and 571 calls and 227,783 bytes on MuSiQue (168,783
outside). The 2Wiki gains cost 3,981 more bytes in aggregate.

The discovery audit counts 64 and 20 required question/source pairs
beyond pooled lexical controls. Also pooling the standalone map and original
fusion leaves 4 and 0. This recovers some selection misses through explicit
links. The strongest-vote result leaves little evidence that combining
multiple votes is essential. This is exploratory reuse of the same questions.
The MuSiQue result gives no reason to expect a universal improvement.

## Pause and resume a plan

The harness can decide when it has enough evidence. Ranking runs once
at the start. Each request for another pair opens at most one more span.
Keep the ledger exclusive to this iterator, including while paused.

```python
from itertools import islice

ledger = OpenLedger(paths, 8, 3072)
pending = bank.read(ledger, question, vector, search_order=search_order,
                    rerank_links=True, stream=True)
first = tuple(islice(pending, 6))
if needs_more_evidence(first):
    first += tuple(pending)
pending.close()
```

The caller supplies the stopping decision. Six is an example checkpoint.
Resuming checks the snapshot and ledger again. Start a new plan after edits.
Without `stream=True` the call returns the original eager tuple.

| Panel | Call cap | Complete | Actual opens | Bytes | Outside annotated sources |
|---|---:|---:|---:|---:|---:|
| 2Wiki | 6 | 339/400 | 2369 | 863346 | 461224 |
| 2Wiki | 8 | 350/400 | 3027 | 1029162 | 618695 |
| MuSiQue | 6 | 50/80 | 469 | 196399 | 137582 |
| MuSiQue | 8 | 51/80 | 571 | 227783 | 168783 |

Same plans and byte caps as the sum of votes above. The six-call prefix
saved 760 opens and 197,200 bytes. Of those bytes 188,672 came from sources
outside the annotations. Continuing completed 12 more evidence sets,
including seven four-source 2Wiki cases and one three-source MuSiQue case.
This shows the cost of a fixed cutoff. We have no validated adaptive
stopping rule. See [the query bridge test](embedding_query_bridges.py)
for the impact of spending the fifth and sixth reads on indirect links.

### Caller-supplied stopping decisions

Pass `stop=your_callback` to `bank.read` for eager or streaming use.
The callback receives a tuple of all verified (pointer, bytes) pairs so
far after each successful open. Return a Python boolean. True includes
the latest pair and ends the plan permanently. Use streaming without a
stop callback for a reversible pause. The default still reads to budget.

We tested [a term coverage control](embedding_map_checkpoint.py) on
the same linked hybrid plans. Pass `stop=term_checkpoint(question, 6)`.
It checks once whether every distinct query token from tokenize_generic
occurs in the verified text so far. It abstains on empty token sets.
Use only on these UTF-8 spans. A term match cannot certify an answer.

| Panel | Check after | Stops saving calls | Calls saved | Bytes saved | Complete sets lost | Random expected losses |
|---|---:|---:|---:|---:|---:|---:|
| 2Wiki | 2 | 9 | 54 | 14526 | 3 | 3.80 |
| 2Wiki | 4 | 32 | 117 | 31867 | 1 | 3.42 |
| 2Wiki | 6 | 48 | 90 | 22507 | 0 | 1.50 |
| MuSiQue | 2 | 1 | 3 | 1888 | 0 | 0.14 |
| MuSiQue | 4 | 1 | 1 | 622 | 0 | 0.00 |
| MuSiQue | 6 | 3 | 4 | 1810 | 0 | 0.02 |

Each checkpoint is a separate policy. Two and four use verified prefixes.
At six the callback also ran live for all 480 cases and reproduced the
chosen intervals. It saved 94 of 3598 calls. All 24317 skipped bytes
were outside annotated sources. The losses at earlier checkpoints were
on two-source questions. This is exploratory reuse of TRAIN questions.

For each panel and checkpoint, use matched_stop_control with one event
per question. Count remaining affordable opens on the full plan, whether
truncating would lose a complete set and whether the term rule stopped.
Uniform random stops within each remaining-call count match actual call
savings exactly. Their probability of zero losses at six is 0.194 on
2Wiki and 0.976 on MuSiQue, about 0.19 jointly. Keep this control offline.

## Use agreement to choose a checkpoint

The preview can guide how far to read before asking the harness whether
to continue. This experimental policy keeps the existing order. Count the
first two affordable proposals and every other affordable proposal that
appears on both expanded shortlists or has a heading expansion or link vote.
Use the count as a prefix length. The actual prefix can include other spans.

```python
from itertools import islice
from atlas.benchmarks.embedding_map_agreement import selections

plan = bank.preview(vector, max_calls=8, max_bytes=3072,
                    search_order=search_order, rerank_links=True)
checkpoint = len(selections(plan.describe())["links"])
pending = plan.read(OpenLedger(paths, 8, 3072), question, stream=True)
first = tuple(islice(pending, checkpoint))
# Continue with the same iterator if the evidence is insufficient.
```

On the same merged TRAIN replay this prefix used 2,691 of 3,598 calls
and 996,526 of 1,256,945 bytes. It retained 390 of 401 complete sets.
Four of the eleven lost sets needed more than two sources. Resuming every
iterator recovered the original results on all 480 questions. Savings
apply only if stopping at the checkpoint. No default cutoff changed.

| Panel and policy | Calls | Selected | Prefix | Shuffled prefix mean (SD) |
|---|---:|---:|---:|---:|
| 2Wiki full | 3027 | 350 | 350 | 350 (0) |
| Both lists | 2210 | 330 | 334 | 321.09 (3.83) |
| Both or links | 2306 | 341 | 343 | 327.01 (3.51) |
| Both or top four | 2691 | 336 | 343 | 344.68 (1.86) |
| Any of the three | 2767 | 347 | 347 | 346.58 (1.54) |
| Links or top four | 2306 | 342 | 343 | 335.91 (2.42) |
| MuSiQue full | 571 | 51 | 51 | 51 (0) |
| Both lists | 365 | 44 | 47 | 45.18 (1.52) |
| Both or links | 385 | 44 | 47 | 46.17 (1.41) |
| Both or top four | 508 | 50 | 50 | 50.21 (0.57) |
| Any of the three | 522 | 50 | 50 | 50.43 (0.54) |
| Links or top four | 454 | 49 | 49 | 49.64 (0.67) |

Every rule protects the first two reads. Top four means on either input
list. Selected keeps matching verified opens without refill. Prefix takes
the same number per question from the front. Bytes can differ. Use
[matched_prefix_control](embedding_map_agreement.py) on triples of full
read count, checkpoint count and earliest complete prefix length (None
when incomplete). It computes exact moments for permuting checkpoint
counts within panel and full read count. This keeps total calls fixed.

A more even allocation at the same call total gives every 2Wiki question
up to five reads and a uniformly chosen 316 of 379 eligible questions a
sixth. Expected completions are 330 + 9 × 316/379 = 337.50. MuSiQue gets
four reads plus a fifth for 65 of 78, yielding 45 + 3 × 65/78 = 47.50.
Thus the 343/47 result shows an advantage on 2Wiki alone. Links or top
four also reaches 343 with the same 2Wiki calls. The evidence does not
isolate agreement as the cause. These policies were compared on previously
examined questions.

## Measure a change of plan after verified reads

Use the [reviewer's recorder](adaptive_discovery.py) through Preview.record
on one authorized revision. The callback gets verified pairs plus the full
initial pointer order. Return None to defer, an empty iterable to finish,
or a finite replacement order once. The wrapper checks every replacement
pointer against the active snapshot. The same ledger charges both stages.
Keep the trace private. Only the separate grader sees labels.

```python
from atlas.benchmarks.embedding_adaptive_control import continuation
from atlas.benchmarks.adaptive_discovery import diagnose
from atlas.benchmarks.native_session import _embedding_pointers

# Once per bound map, using all active spans, including non-opening spans
follow = continuation(_embedding_pointers(bank._binding), 2, mode="next")
# Per question, using the original linked hybrid preview
pairs, trace = plan.record(OpenLedger(paths, 8, 3072), question, replan=follow)
# Offline only
result = diagnose(gold, trace, changed)
```

The controls resume the initial ranking or prepend immediate continuations
of verified spans in read order before resuming. The unfinished variant
omits continuations after a period, exclamation mark or question mark.
Same 480 TRAIN questions. No new encoder calls for the replacement.

| Panel | After | Policy | Complete | W/L vs resume | Feasible | New spans | Calls | Bytes |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| 2Wiki | 2 | resume | 350 | — | 379 | 0 | 3027 | 1029162 |
| 2Wiki | 2 | next | 346 | 3/7 | 380 | 1 | 3019 | 1031575 |
| 2Wiki | 6 | resume | 350 | — | 362 | 0 | 3027 | 1029162 |
| 2Wiki | 6 | next | 351 | 2/1 | 362 | 0 | 3029 | 1032758 |
| MuSiQue | 2 | resume | 51 | — | 62 | 0 | 571 | 227783 |
| MuSiQue | 2 | next | 52 | 1/0 | 64 | 2 | 573 | 227643 |
| MuSiQue | 6 | resume | 51 | — | 54 | 0 | 571 | 227783 |
| MuSiQue | 6 | next | 51 | 0/0 | 54 | 1 | 573 | 227759 |

Feasible is hindsight after charging the prefix, using actual completion
when the callback never fired. Initially 381 and 63 were feasible. At
two reads every question reached the callback. At six only 378 and 71
did. Changed supports stay misses. New spans counts required source pairs
completed despite incomplete coverage in the original proposals. No arm
found a new source. Unfinished matched next on counts, using 11 and 15
fewer bytes on 2Wiki at two and six. Both resume controls reproduced every
original read. The early decision leaves more room to recover evidence.
The continuation policy itself costs four net 2Wiki completions at two.
Keep it as a control. This measures no native reader capability.
