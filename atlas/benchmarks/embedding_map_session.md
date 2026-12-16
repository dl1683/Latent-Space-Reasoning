# Plan verified reads from a local 8B corpus map

A harness can inspect the map before spending its source budget. The default map combines a corpus-wide center, compressed source vectors and explicit links from body mentions to unique multi-token headings. The optional search companion supplies lexical and two-pass candidates. The plan explains how those signals affected the order. A high rank cannot establish that the collection contains all the evidence.

## Connect an encoder and a trusted file manifest

Use a fresh index directory separate from the corpus. Supply a mapping of source IDs to trusted Path objects for the complete authorized collection of nonempty UTF-8 files. With a newline, the first line counts as a heading. Without one, the entire source counts as body text. This heuristic can misinterpret code or untitled prose.

Use paired document and query callbacks from the same Qwen3-VL-Embedding-8B runtime. Batch internally in encode_documents and return a float32 NumPy array of shape (len(texts), 4096) in input order. Return a single (4096,) vector from encode_query. The session does not choose a model or call a hosted service.

```python
from atlas.engine import Atlas
from atlas.benchmarks.embedding_source_map import SourceMap, prepare
from atlas.benchmarks.embedding_map_session import LocalSearch, MapSession
from atlas.benchmarks.verified_opens import OpenLedger


def build(paths, index_dir, encode_documents, encode_query):
    data = {key: path.read_bytes() for key, path in paths.items()}
    atlas = Atlas()
    atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=index_dir)
    bank = SourceMap(prepare(atlas, index_dir, data, encode_documents))
    search = LocalSearch(bank, data)
    session = MapSession(bank, encode_query, search=search)
    return atlas, bank, search, session


def investigate(session, paths, question, enough):
    request = session.plan(question, max_calls=8, max_bytes=3072)
    plan = request.describe()  # JSON-ready, includes skipped candidates
    ledger = OpenLedger(paths, 8, 3072)
    pairs = request.read(ledger, stop=enough)
    return plan, pairs
```

The stop callback receives the accumulated verified (pointer, bytes) pairs after each read and returns a boolean. For interactive use, iterate `request.read(ledger, stream=True)` instead. Pause after one pair and resume the same iterator as needed. For a discovery trace, use `pairs, trace = request.record(ledger)` on a fresh matching ledger. Treat only verified bytes as evidence.

Omit search for map-only planning. To use an existing search backend, supply `search(question)` returning a finite ranking of current Atlas Pointer objects. Fusion takes up to 16 distinct search results and validates every supplied pointer. The ledger covers execution only. Account separately for any reads or calls inside your callbacks.

## Compare with search alone

Use the same verification loop, question and limits in separate runs.
Supply a search callback independent of the dense map. The control
preserves the full distinct search order, including candidates beyond
the 16 used by fusion. It validates all pointers and skips query encoding,
dense ranking, map expansion and link votes. LocalSearch itself includes
heading expansion. Empty search results stay empty in the control.

```python
request = session.plan(question, search_only=True, max_calls=8, max_bytes=3072)
pairs, trace = request.record(OpenLedger(paths, 8, 3072))
```

Give each run a fresh ledger and independent harness history. Do not expose
the other plan to the harness. Charge external search, model and setup
costs separately. This switch isolates planning with an existing index.
It does not remove the setup cost of constructing the session.

## Surface connections before planning reads

A harness can request terms absent from its question with two local span
pointers per term. This uses the compressed 8B map and the corpus term
index without invoking search or opening files. No source pairs are
materialized at build time. All sources can contribute, even when only
two contain a term. Pass the question's original query vector.

```python
from atlas.benchmarks.embedding_associations import Associations
from atlas.benchmarks.embedding_pair_terms import PairIndex

index = PairIndex(bank, Associations(bank, search))
report = index.suggest(question, encode_query(question), limit=8)
if report["terms"]:
    reads = index.read(OpenLedger(paths, 2, 1536), report, rank=1)
```

Keep reports private. The optional read checks both original spans
against current pointers and verifies the term in both. If the budget
cannot fit both, neither is opened. A shared term can be ambiguous and
does not prove a factual relationship.

Let w be reciprocal rank among all source codes. For each term let M
be the sum of w over distinct sources containing it and S the sum of
their squared weights. The pairs score uses sqrt(M² − S) times source
IDF, computed with two sparse products. This removes all self-products.
Sum uses M, self uses sqrt(S), average divides the pair signal by
sqrt(n(n−1)) for n sources, and best uses the geometric mean of the two
highest weights. Each uses the same IDF and excludes question terms and
single-source terms. For all of these controls return the first matching
span from each of the two highest-weight sources. Uniform gives every
source one vote for term scoring while keeping the same example choice.
Wrong shifts the weights by half the source table before both steps.

### Do both proposed spans contain the term in labeled evidence?

Use the same 6606-source TRAIN bank and the first 560 prose questions.
Only 404 have an unasked term shared by annotated bytes of at least two
unchanged support sources. Include all 560 in the denominator.

```python
from atlas.benchmarks.embedding_pair_terms import grade

reports = [index.compare(q, v) for q, v in zip(questions[:560], vectors[:560], strict=True)]
totals, results = grade(data, questions[:560], labels[:560], changed, reports)
```

Vocabulary counts a top-eight term present in two required sources'
annotated bytes anywhere. Paired requires it in the overlap between each
proposed span and its own annotated bytes. First uses only the top term.
No direct uses the 380 questions without heading links between required
sources. The last column is median source frequency across suggestions.

| Mode | Vocabulary | Paired first | Paired top 8 | No direct top 8 | Median sources |
| --- | ---: | ---: | ---: | ---: | ---: |
| pairs | 354 | 165 | 239 | 150 | 154 |
| sum | 352 | 153 | 261 | 152 | 35 |
| self | 208 | 71 | 159 | 58 | 6 |
| average | 147 | 47 | 119 | 31 | 3 |
| best | 293 | 71 | 210 | 131 | 37 |
| uniform | 203 | 24 | 146 | 78 | 836 |
| wrong | 115 | 0 | 0 | 0 | 418 |

The default pairs mode prioritizes the first suggestion. For a list use
`mode="sum"`, which won 35 and lost 13 top-eight cases against pairs.
On the 80 MuSiQue questions pairs trailed sum both first (21 vs 24) and
top eight (34 vs 40). The earlier proposal-restricted
`Associations.suggest(request, weighting="map")` gave 83 first and 220
top-eight paired hits under the same grader. Its outside-occurrence
filter and smaller candidate pool differ. Only the table above holds
the candidate vocabulary fixed.

These are retrospective pointer checks against annotations. The replay
did not execute 560 live ledger sessions or test downstream answers.
The method combines independently encoded sources using corpus-wide
postings. It does not require a joint transformer forward.

### Do the suggestions improve verified reads?

Use [the pair replay](embedding_pair_reads.py) on the same 560 TRAIN
questions and map. Each policy receives three calls and 1536 bytes in
a fresh ledger. Report complete support after two reads and at the cap.
Retain failures. Do not count mere overlap with an annotated term.

```python
from atlas.benchmarks.embedding_pair_reads import compare
from atlas.benchmarks.embedding_hybrid_controls import assess

rows = [compare(index, session.plan(q, max_calls=3, max_bytes=1536), v, paths)
        for q, v in zip(questions[:560], vectors[:560], strict=True)]
for k in (2, 3):
    print(assess(labels[:560], rows, changed, prefix=k))
```

Base runs the hybrid plan. Linked keeps the original second if either
of the first two sources mentions the other's heading and otherwise
chooses by residual query alignment within the scheduled set. Follow
policies use that same protection. When there are at least two scheduled
reads and no protected link, follow the first of eight suggestions
containing the exact verified lead span and an affordable partner.
Otherwise fall back to linked. Uniform ranks terms by source frequency
times IDF, choosing example spans by the same query weights. First
policies promote the highest-ranked affordable pair ahead of the original
plan, without protecting links. New spans cost calls and bytes. Previously
opened spans are skipped when resuming the plan.

| Policy | Complete at 2 /560 | At 3 /560 | No direct at 3 /380 | Bytes at 3 | Unlabeled bytes at 3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base | 224 | 303 | 246 | 598383 | 193702 |
| Linked | 243 | 303 | 246 | 598383 | 193702 |
| Follow pairs | 155 | 284 | 229 | 602537 | 211987 |
| Follow sum | 154 | 284 | 228 | 606637 | 214152 |
| Follow uniform | 166 | 281 | 226 | 604349 | 211805 |
| First pairs | 130 | 252 | 216 | 598233 | 241516 |
| First sum | 128 | 253 | 215 | 603837 | 244463 |

Against linked, following pairs won 10 and lost 98 after two calls,
then won 7 and lost 26 at the cap. First pairs won 16 and lost 67 at
the cap. Even on questions without direct heading links, following
pairs lost 17 net completions at the cap. Reject automatic promotion
under these policies. An unasked term in both supporting spans can
still miss other required sources or sentences. Keep pair inspection
separate from the default reader.

## Find a third source after two leads

Use `Associations(bank, search).connections(left_id, right_id, question=q)`
for a local explanation of possible lexical paths. Every middle source
has one indexed term exclusive to each endpoint relative to the other.
Both terms must be absent from the question. Rank by the weaker side's
sum of squared source IDFs. The strongest term on each side comes with
two span pointers to verify. A middle source may need two different
reads. Shared vocabulary alone is a weak signal of a useful connection.

To replicate the [two-lead diagnostic](embedding_two_leads.py), reuse the
6606-source TRAIN map, the first 560 prose cases from
`embedding_hybrid_controls.training_inputs`, their original query vectors
and each `row["base"]` from [the reach replay](embedding_map_reach.py).

```python
from atlas.benchmarks.embedding_associations import Associations
from atlas.benchmarks.embedding_two_leads import assess

terms = Associations(bank, search)
for mode in ("live", "outside", "oracle"):
    counts = assess(bank, terms, questions[:560], vectors[:560], traces[:560],
                    labels[:560], changed, mode)
    print(mode, counts["trials"], counts["question", 8], counts["contrast", 8])
```

Live replays the first two distinct opened source IDs. Outside also
excludes every initially proposed destination. Oracle supplies each
unordered pair of required sources, so trials repeat questions. Skip
changed supports and trials with no remaining target. A hit means any
additional required source ID in the first eight suggestions. There is
no new file read, evidence check or answer generation in this diagnostic.

Use unit sign codes in the rotated 8B basis. Either, mean and both score
each destination by maximum, average and minimum similarity to the two
leads. Neighbors adds the mean of the question's eight nearest non-lead
codes to the centered unit query. Discount subtracts the mean lead code
from the query. Contrast makes both updates. Donors can include proposed
destinations, including the scored candidate itself. These are transductive
ranking probes on reused data.

| Ranking | Live first /312 | Live top 8 /312 | Outside top 8 /24 | Oracle top 8 /579 |
| --- | ---: | ---: | ---: | ---: |
| Question | 160 | 243 | 4 | 503 |
| Either | 43 | 117 | 2 | 247 |
| Mean | 41 | 104 | 3 | 215 |
| Both | 20 | 59 | 2 | 63 |
| Term path | 4 | 25 | 0 | 69 |
| Neighbors | 129 | 224 | 4 | 497 |
| Discount | 184 | 226 | 1 | 474 |
| Contrast | 166 | 240 | 1 | 495 |

Paths existed in 301 of 312 live cases. Only six top-eight hits were
unique relative to the question, with 224 losses. Inspect the terms
when explaining a proposed relationship. Do not use their presence as
a reason to spend the next read. Discount gained 24 net first choices
but lost 17 net top-eight hits (15 wins, 32 losses). This motivated
a separate test of promoting only one candidate.

### Does the next suggestion help under a real read budget?

Run on all 560 prose questions, including changed supports as misses.
Keep the hybrid plan until two distinct sources have been verified.
Promote one opening span from a different source and resume the plan,
skipping previously opened or unaffordable spans. Wrong replaces both
lead codes with codes halfway around the table while excluding the
actual leads. Each policy gets a fresh eight-call, 3072-byte ledger.
Score complete annotated byte coverage after three, four and eight
calls. The first two distinct sources can require more than two reads.

```python
from atlas.benchmarks.embedding_two_leads import compare_reads
from atlas.benchmarks.embedding_hybrid_controls import assess as grade_reads

rows = [compare_reads(bank, session.plan(q), v, paths)
        for q, v in zip(questions[:560], vectors[:560], strict=True)]
for k in (3, 4, 8):
    print(grade_reads(labels[:560], rows, changed, prefix=k))
```

All 560 original verified interval sequences matched the previous replay.
With 3072 bytes throughout, the base completed 336, 402 and 466 cases
at prefixes 3, 4 and 8. Discount completed 340, 409 and 469. At the full
budget it won 11 and lost 8 against base, spending 1469141 bytes against
1465330. Question completed 466 and wrong completed 468. Discount won
9 and lost 8 against wrong. This gives little evidence of a reliable
full-budget advantage from the identities of the two leads.

### Tighter read limits

Rerun each plan with `session.plan(q, max_calls=k, max_bytes=512*k)`
for k in (3, 4) and grade at k. The replay reused the same ordered
preview details with those limits attached before execution. This lets
the ledger skip spans that no longer fit. Count all failures. The
no-direct subset uses [heading groups](embedding_support_groups.py)
external and none. Bytes include all verified reads through the cap,
even after complete support. Irrelevant bytes come from sources without
a support label.

| Calls / bytes | Policy | Complete /560 | First complete at 2 / 3 / 4 | Total bytes | Irrelevant | No direct /380 | Direct /180 |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| 3 / 1536 | Base | 303 | 224 / 79 / – | 598383 | 193702 | 246 | 57 |
| | Question | 297 | 224 / 73 / – | 598724 | 201385 | 245 | 52 |
| | Discount | 311 | 224 / 87 / – | 602365 | 198671 | 260 | 51 |
| | Wrong | 292 | 224 / 68 / – | 592441 | 199616 | 239 | 53 |
| 4 / 2048 | Base | 381 | 237 / 94 / 50 | 819130 | 342641 | 286 | 95 |
| | Question | 381 | 237 / 83 / 61 | 813750 | 341532 | 294 | 87 |
| | Discount | 385 | 237 / 99 / 49 | 816036 | 346397 | 305 | 80 |
| | Wrong | 381 | 237 / 79 / 65 | 812654 | 341443 | 294 | 87 |

At three calls discount won/lost 32/24 against base and 32/13 against
wrong. Without direct links these were 31/17 and 30/9. At four calls
it won/lost 30/26 against base and 20/16 against wrong. Without direct
links these were 29/10 and 19/8. Thus at four calls the 19 net gains
without direct links came with 15 net losses on linked cases. Irrelevant
bytes increased overall at both tight caps.

Keep the default unchanged. The split uses required sources known only
after grading. A deployable policy would need an observable signal, such
as whether the proposed next span is a heading target of an opened lead.
Test that protection against unconditional discount and base on fresh
data. These results test numerical updates to a query over compressed
source codes. They do not measure jointly encoded token states, prove
implicit reasoning or establish answer quality.

### Try a protected update from the harness

```python
ledger = OpenLedger(paths, 4, 2048)
pairs, trace = session.record_after_two(question, ledger, stop=enough)
```

This experimental binary-map path uses the same search and single query
encoding as `plan`. The callback waits for verified reads from two
distinct sources. It finds the first unopened span in the original plan
that fits the remaining bytes. If either source mentions that destination's
unique multi-token heading, keep the original plan. The edge reflects
the full indexed source and need not occur in the opened span.

Otherwise subtract the mean of the two source sign codes (each scaled
to unit length) from the centered, rotated unit query. Promote the top
opening from a different source and resume the original ranking. The
ledger skips duplicates and spans that no longer fit. There is one
opportunity to update. Early stopping takes precedence. Use a fresh
ledger for each question and keep traces private.

To repeat the comparison, use `compare_reads` as above with
`policies=("base", "discount", "protected", "protected_wrong")` and
a separate request budget for each cap. Protected wrong keeps the
same heading check but discounts codes halfway around the table.
Only the offline scorer sees support labels. This experiment reuses
the TRAIN cases that motivated the protection rule.

| Calls / bytes | Base | Discount | Protected | Protected wrong | Protected wins/losses vs base | vs discount | vs protected wrong |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 / 1536 | 303 | 311 | 317 | 299 | 31/17 | 7/1 | 30/12 |
| 4 / 2048 | 381 | 385 | 394 | 386 | 28/15 | 11/2 | 19/11 |
| 8 / 3072 | 466 | 469 | 472 | 469 | 10/4 | 4/1 | 8/5 |

Each count requires complete verified support out of 560. All 560
full-budget base sequences matched the prior traces. At every cap
the protected trace matched either base or discount for every question.

| Calls | Protected first complete by read, starting at 2 | Protected total bytes | Protected irrelevant bytes | No direct, base → protected /380 | Direct, base → protected /180 |
| --- | --- | ---: | ---: | --- | --- |
| 3 | 224, 93 | 605621 | 193597 | 246 → 262 | 57 → 55 |
| 4 | 237, 108, 49 | 818909 | 340389 | 286 → 303 | 95 → 91 |
| 8 | 237, 117, 65, 24, 13, 12, 4 | 1468850 | 919749 | 328 → 336 | 138 → 136 |

At four calls protection restored 11 linked cases relative to discount
and lost two unlinked cases. The remaining linked deficit versus base
is four. The strongest separation from protected wrong was at three
calls. Total bytes rose vs base at three and eight calls. This supports
trying the opt-in path under tight budgets. Keep the standard planner
as the default pending replication on fresh questions. The update uses
the identities of verified sources, without re-encoding their contents.

### Combine linked second choice with the protected update

Use `session.record_after_two(question, ledger, linked_second=True)`.
The linked residual score needs only the originally scheduled source IDs
and query, so the second choice can be moved ahead before reading. The
initial trace reflects this revised order. The next update still waits
for two distinct verified sources. The same query vector serves both.

Repeat the protected comparison with
`policies=("base", "linked", "protected", "combined", "combined_wrong")`.
Wrong shifts only the codes discounted after two reads. Across all three
caps, linked preserved the original verified set and combined preserved
the first two linked reads on every question. All 560 full-budget base
interval sequences matched the earlier replay.

| Calls / bytes | Base | Protected | Combined | Combined wrong | Combined wins/losses vs protected | Combined total bytes | Combined unlabeled bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 / 1536 | 303 | 317 | 322 | 307 | 8/3 | 605998 | 193968 |
| 4 / 2048 | 381 | 394 | 393 | 389 | 5/6 | 818210 | 341367 |
| 8 / 3072 | 466 | 472 | 469 | 468 | 1/4 | 1467835 | 920959 |

After two reads combined completed 243, 260 and 273 vs protected's
224, 237 and 237. At three calls the combined gain over base came
entirely from the no-direct group (246 to 265 of 380, 32 wins and
13 losses). At the larger caps the early advantage disappeared against
protected by the last read. Treat this as an early stopping option
to validate on fresh questions. No change to the default.

### Which source should supply a fourth read?

Use [the fourth-read replay](embedding_fourth.py) with the same 6606-source
TRAIN bank, matching 8B vectors, bound session, and trusted source paths.
Give each policy its own four-call, 2048-byte ledger. The earlier
combined policy determines the first three reads.

```python
from atlas.benchmarks.embedding_fourth import compare
from atlas.benchmarks.embedding_hybrid_controls import assess

rows = [compare(bank, session.plan(q, max_calls=4, max_bytes=2048), v, paths)
        for q, v in zip(questions[:560], vectors[:560], strict=True)]
totals, scores = assess(labels[:560], rows, changed, prefix=4)
```

Repeat recomputes the protected query discount after the third read.
For the graph policies require three distinct sources and consider only
outgoing links to affordable opening spans in other sources. Any selects
the largest link weight. Unpaired requires exactly two of the three
sources to be connected by a heading mention in either direction. It
takes the strongest candidate from the remaining source. Paired uses
the same trigger but follows a link from the connected two. When there
is no qualifying target keep the original order. Links reflect full
indexed content, possibly beyond the spans read. The decision has no
access to labels, support counts or the desired number of hops.

For the opt-in unpaired policy use
`pairs = session.read_fourth(question, OpenLedger(paths, 4, 2048), stop=enough)`.
This uses one query callback and returns verified pointer/byte pairs.
The first three reads matched across policies. The combined baseline
reproduced the prior implementation's full read sequence in all 560 cases.

| Policy | Changed sequences | Complete /560 | Wins/losses vs combined | Four sources /92 | No direct /380 | Total bytes | Unlabeled bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Combined | 0 | 393 | 0/0 | 20 | 301 | 818210 | 341367 |
| Repeat | 317 | 383 | 3/13 | 20 | 292 | 826823 | 354997 |
| Any | 65 | 405 | 15/3 | 31 | 300 | 823945 | 337591 |
| Paired | 13 | 389 | 0/4 | 17 | 301 | 819587 | 342276 |
| Unpaired | 20 | 405 | 12/0 | 31 | 302 | 820047 | 336828 |

Unpaired tied Any with three wins and three losses head to head. Its
advantage here is fewer changes. Eleven of its twelve gains over combined
came from questions requiring four sources. No MuSiQue order changed
under Unpaired. Only one no-direct order changed. Direct is defined by
links among required sources, while the policy can use any opened source
including a distractor. This is evidence for using explicit structure in
this panel. It does not establish implicit discovery or robustness on
fresh inputs. Retain Any as a comparator and leave default planning alone.

## Allocate the remaining budget with a local reader

Use this opt-in step when the reader can assign a utility to each proposed
span. This example uses the hybrid ranking's own scores. Replace the
callback with a local model to test a different estimate.

```python
request = session.plan(question, max_calls=8, max_bytes=3072)


def score(question, candidates):
    return [row["final_score"] for row in candidates]


plan = request.allocate(score)
selected = sorted((r for r in plan.describe()["candidates"] if r["read"]),
                  key=lambda r: r["read"])
pairs, trace = plan.record(OpenLedger(paths, 8, 3072))
```

The first affordable read stays fixed. The callback runs once before
opening sources if a lead exists. It sees a copy of candidate metadata
in the original ranking order. Supply one finite nonnegative number per
candidate, including skipped spans and the fixed lead. Zero excludes
an optional span. Map-only rankings need your own scorer since their
final scores are null. Any work performed by the scorer is separate
from the ledger.

The planner maximizes summed utility within the remaining byte and call
limits, then orders its selections by utility. This assumes additive
values and does not model interactions between future reads. Use short
lists like the default hybrid pool. Each call count retains a frontier
of possible byte costs. The preview keeps the original rank order for
comparison and adds original_read, original_skip and utility. Sort by
read for execution order. For lazy verification use plan.read with
stream=True and a fresh matching ledger. The trace from plan.record
retains the original pool and applies the chosen tail after the lead.
See [budget comparison](embedding_budget_plan.py) for measured limits.

## Estimate the value of a set of reads

The optional `request.allocate_joint(bank)` method uses the compressed
source vectors and hybrid scores to update candidate values after each
planned read. You can also pass `request.allocate_joint(bank, score)`
with the callback above. This works for map-only requests with custom
scores. Use the same binary bank as the session.

```python
plan = request.allocate_joint(bank)
info = plan.describe()
ordered = sorted((c for c in info["candidates"] if c["read"]),
                 key=lambda c: c["read"])
pending = plan.read(OpenLedger(paths, 8, 3072), stream=True)
```

The first affordable passage remains fixed. The planner greedily takes
the highest marginal value that fits, excluding optional zero-score
passages. Each selected candidate's utility reports its gain at selection.
Unselected entries report zero. Candidates stay in their original order
in the report. The planner compares source vectors, so different spans
of one source share a representation. The choice is made before opening
files. The method cannot discover new candidates or adapt to their bytes.
It uses a square matrix over the shortlist. See the
[joint planning experiment](embedding_set_plan.py) for assumptions and results.

## Choose again after a verified read

Use `request.navigate` with a trusted local reader when the next choice
depends on the actual evidence. The reader receives the question, all
verified (pointer, bytes) pairs so far, and the remaining scheduled
pointers in original order. Return one of those pointers or None to
keep the next scheduled read. The first read is fixed and the last
remaining pointer needs no selection. Use a separate reader state per
request. A stateful reader can consume just the latest pair each time.

```python
from atlas.benchmarks.embedding_verified_navigation import selector

# search is the same LocalSearch used to build the session.
choose = selector(search, request, "repeat")
ledger = OpenLedger(paths, 8, 3072)
pending = request.navigate(ledger, choose, stream=True)
first = next(pending, None)
# Selection waits until the harness asks for another read.
rest = tuple(pending)
```

Use a fresh ledger with the original limits. Keep it exclusive to the
reader loop. The optional stop callback sees the updated verified prefix
before another selection can run. Close the stream early to save the
remaining reads. Completing the stream preserves the original set and
byte cost. Selector compute and external calls must be accounted for
separately. To reach sources outside the original set use request.record
with replan instead. The example selector is a lexical control tested
on UTF-8 text. It makes no model calls.

### Check cross-record visibility during the four facet captures

For a separately admitted, exclusively owned eager Qwen3-VL-Embedding-8B
text donor, use the following with a public development corpus that fits
the existing resource cap. Keep each record bound to its exact snapshot
pointer in canonical order. Include an extra boolean matrix of L² bytes
and temporary float32 head vectors in the memory budget. The audit
synchronizes device operations. Measure serving time separately.

```python
from atlas.benchmarks.native_facet_framing import frame
from atlas.benchmarks.native_facet_sdpa import checked_capture
from atlas.benchmarks.native_facet_capture import paired_facets

records, positions = zip(*(frame(tokenizer, text) for text in documents))
views, errors = checked_capture(language, records, positions, before=guard,
                                max_tokens=cap, tolerance=declared_tolerance)
scores = paired_facets(query_rows, views)
```

Use the same content-only query rows for all four arms. The error tuple
follows joint forward, isolated forward, joint reverse, isolated reverse.
The wrapper supplies identical absolute positions and disables caching.
It checks the complete boolean visibility mask at each observed PyTorch
attention call against a copy taken before the donor ran. It requires 36
calls per pass. In head zero it recomputes the first framing token and
first content token of the second record from the actual query, key and
value tensors. Each error is the maximum relative L2 difference against
the masked float32 reference, flooring the denominator at 1e-6.
Any mismatch above the caller's predeclared tolerance aborts capture.
An unobserved or fused path bypassing the expected call count also fails.

The CPU operator test used Transformers 5.12.1 and PyTorch 2.12.0+cu130,
32 query heads, 8 KV heads and width 128. With nonuniform synthetic
inputs at four lengths and four query scales, the largest sampled
error across joint and isolated masks was 1.83e-6 or less for float32
and 0.00261 or less for bfloat16. A separate known-value test checked
both record orders through the installed SDPA integration. These are
operator checks only. The developer must validate the admitted backend
and evaluate evidence quality separately. Passing sampled rows cannot
establish correctness at every token or head.

### Ask several questions against one joint corpus state

[JointSession](native_facet_session.py) keeps both orders of the joint
content rows in memory beside the pooled map and local search. Fit once
per live Atlas generation. The fit also computes the two isolated orders
for the boundary audit, then releases those controls and the independent
token rows. Source changes require rebuilding. No disk restore or training.

For an already admitted 8B text donor, pass its guarded callbacks and
predeclared boundary limit. Use the exact revision and settings below.
The caller supplies a maintained Atlas, its directory, complete source
bytes and separately trusted paths. Keep reports and traces private.

```python
from functools import partial
from atlas.benchmarks.native_facet_sdpa import checked_capture, checked_independent
from atlas.benchmarks.native_facet_session import JointSession
from atlas.benchmarks.verified_opens import OpenLedger

independent = partial(checked_independent, language, before=before)
capture = partial(checked_capture, language, before=before, max_tokens=2900, tolerance=0.05)
reader = JointSession(atlas, directory, data, tokenizer, independent, capture,
                      boundary_limit=boundary_limit)
for question in questions:
    request = reader.plan(question)
    guide = request.describe()
    suggestions = guide["joint_alternatives"]  # advisory only, no source reads
    pairs, trace = request.record(OpenLedger(paths, 4, 2048))
    # Use only verified pairs to ground the answer.
```

Each plan encodes the question once and scores every retained span.
The guide reports mean affinity before any reads. A high affinity can
reflect context borrowed from a different source. `joint_alternatives`
ranks spans by their mean positive improvement over the best scheduled
score for each query token. Each alternative is compared independently
to the same plan. Overlapping suggestions can duplicate one another.
`outside_plan` now includes ranked spans skipped for call or byte limits.
Check `skip` and `planned_read` before deciding what to investigate.
These hints establish neither factual support nor affordability.

**Behavior change.** By default `request.record` executes the linked
plan unchanged. To replay the original single promotion after two
verified opens, pass `experimental_promotion=True` with a fresh ledger.
The comparison uses the same question encoding and budget.
`reader.row_bytes` counts only the two retained float32 token tables.
The donor, pooled map, search, pointer metadata and temporaries cost extra.
Tests with the pinned tokenizer and explicit arrays check reuse, replay
parity, stale-state rejection and controlled choice changes. The
[live comparison](#live-joint-versus-isolated-8b-results) rejected
automatic promotion for this reader.

### Fresh development comparison for independent review

[Panel construction](native_facet_panel.py) uses the pinned public TRAIN
files in embedding_2wiki. Continue the same normalized title, body and
question exclusions after 480 2Wiki cases. Select by size, unchanged
sources and support structure before scoring. Use separate indexes per
20-source corpus. Each corpus has two questions. The 16 corpora have
320 distinct source IDs and 1452 to 2628 framed tokens each. Serialize
one full chat record per active span, in source ID and byte order.
An isolated record cannot see other spans of the same source either.

The four-source stratum has 16 questions, all with direct heading links.
The two-source stratum has 16 without direct heading links, including
six with external incoming links. The two factors are confounded.
Report the strata separately and retain all failures. Checking the
shortest set of active spans covering all labeled sentences showed
11/16 and 16/16 could fit the four-call 2048-byte cap respectively.
Three calls cannot cover four distinct sources. These are hindsight
ceilings, with no neural or retrieval quality measurement.

For a separately admitted run use the exact 8B NF4 recipe and the
guarded capture above. The independent callback must use the same
donor, tokenizer, instructions and guard before every forward. Encode
records individually with positions starting at zero. Return the
normalized final token and content-only rows as CPU float32 NumPy
arrays, preserving input order. Use the same precision for retained
joint and isolated rows. Do not provide labels to either callback.

```python
from atlas.benchmarks.native_facet_panel import panels
from atlas.benchmarks.native_facet_pilot import preflight, run_bank
from atlas.benchmarks.native_facet_opportunity import paired_report
from atlas.benchmarks.embedding_sentence_audit import annotations

# Tokenizer only. Preserve the pinned order.
banks = [b for flag in (False, True) for b in panels(wiki, musique, tokenizer, unlinked=flag)]
sizes = [preflight(data, [q for q, _ in batch], tokenizer, digest)
         for data, batch, digest in banks]

# Only in a separately admitted runtime with an active guard and lease.
completed = []
for data, batch, digest in banks:
    completed.append(run_bank(data, [q for q, _ in batch], tokenizer, digest,
                              model, before=before, boundary_limit=boundary_limit))

# Grade after all verified reads. Keep pairs together within each stratum.
labels = annotations(wiki, [case for _, batch, _ in banks for case in batch])
reports = [paired_report(labels[2*i:2*i+2], rows, audit)
           for i, (rows, audit, stats) in enumerate(completed)]
linked_four_source, unlinked_two_source = reports[:8], reports[8:]
stats_by_bank = [stats for _, _, stats in completed]
```

Preflight with the pinned tokenizer counted 334 active spans in 16 banks
and 33046 framed corpus tokens across banks. Each bank needs 20 to 22
independent span forwards, two independent question forwards and four
audited whole-bank forwards. That totals 430 guarded forwards. The longest
question used 58 tokens. At float32 the two joint content tables together
would occupy 35127296 to 72417280 bytes per bank. This excludes isolated
controls, independent rows, model weights, temporary buffers and indexes.
These are input-derived sizes. See the live results below for GPU peaks.
The driver checks the loaded model's declared snapshot path and quantization
settings. The caller loads trusted files and enforces resource limits.

The [adaptive replay](native_facet_reads.py) freezes the first two
verified reads from linked residual. Each facet arm promotes at most
one affordable span from the entire active corpus by marginal query
token coverage, then resumes the linked plan with displacement charged.
Once conditions on the first read. Repeat conditions on both. Wrong
shifts the joint table by half its rows. The joint and separate arms
average forward and reverse order scores before selection. Inspect
each order and independent encoding separately. The two questions
reuse all four capture tables, with no query access to other questions.

Primary endpoint is complete verified sentence support at 4/2048.
At 3/1536 report sentence coverage, bytes and complete support when
possible. Report paired wins and losses, unlabeled bytes, actual storage,
time and all four sampled attention errors. Stop pursuing this rule if
joint fails to beat isolated or repeated coverage fails to beat once
and linked on the primary endpoint. A tie on saturated cases is
inconclusive. These are small development panels, with two correlated
questions per corpus. This protocol does not authorize a model launch.

### Live joint versus isolated 8B results

**Reject automatic MaxSim promotion.** The pinned public TRAIN run
at 06fb6465 completed all 16 banks on December 15, 2026. The four-source
group had two opportunities to improve over the linked plan. Joint
recovered neither and lost four completed sets across four different
banks. The two-source group had no room to improve at four calls after
the shared first two reads. Retain global search and linked candidates.

Each group has eight banks of two questions. Columns give supporting
sentences at 3 calls / 1536 bytes, complete questions at 4 calls / 2048
bytes, then sentences and bytes at four calls. Other bytes are outside
annotated sources. All intervals were opened and hash verified.

| Four sources, direct links | Sent /65 | Complete /16 | Sent /65 | Bytes | Other |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original and linked | 37 | 6 | 52 | 25742 | 2837 |
| Unpaired heading | 38 | 6 | 52 | 25479 | 2768 |
| Independent repeat | 33 | 1 | 47 | 25568 | 5009 |
| Isolated static | 31 | 0 | 46 | 25647 | 5541 |
| Isolated once | 33 | 1 | 47 | 25015 | 4456 |
| Isolated repeat | 33 | 1 | 47 | 25568 | 5009 |
| Joint static | 32 | 1 | 46 | 24650 | 4889 |
| Joint once | 33 | 1 | 48 | 24930 | 4382 |
| Joint repeat | 34 | 2 | 49 | 25414 | 4762 |
| Joint forward | 32 | 1 | 47 | 25201 | 4817 |
| Joint reverse | 31 | 0 | 45 | 25033 | 5565 |
| Shifted joint | 28 | 1 | 43 | 24527 | 5093 |
| Free suffix joint | 34 | 0 | 39 | 24801 | 6453 |
| Free suffix isolated | 33 | 0 | 40 | 25266 | 6384 |

| Two sources, no direct links | Sent /32 | Complete /16 | Sent /32 | Bytes | Other |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original and linked | 29 | 15 | 31 | 20672 | 8788 |
| Unpaired heading | 28 | 15 | 31 | 21659 | 9775 |
| Independent repeat | 30 | 15 | 31 | 22672 | 10788 |
| Isolated static | 29 | 15 | 31 | 21908 | 10024 |
| Isolated once | 30 | 15 | 31 | 22699 | 10815 |
| Isolated repeat | 30 | 15 | 31 | 22672 | 10788 |
| Joint static | 28 | 15 | 31 | 21907 | 10023 |
| Joint once | 30 | 15 | 31 | 22310 | 10093 |
| Joint repeat | 30 | 15 | 31 | 22346 | 10462 |
| Joint forward | 30 | 15 | 31 | 21405 | 9521 |
| Joint reverse | 28 | 15 | 31 | 21269 | 9385 |
| Shifted joint | 26 | 14 | 30 | 21801 | 10392 |
| Free suffix joint | 30 | 15 | 31 | 20992 | 8775 |
| Free suffix isolated | 30 | 15 | 31 | 22344 | 10460 |

Both isolated orders matched the isolated repeat totals in each group.
Joint repeat versus isolated repeat at four calls won one and lost zero
in the first group, all tied in the second. The first group's only
repeat over once interaction was +1 in bank 3. Neither individual
order beat its matched isolated control. Joint forward and reverse
traces differed on 10/16 and 13/16 questions respectively. At three
calls the two-source gain over linked was also achieved independently.
With eight banks per group, one-bank differences are weak evidence.

The [reviewer's coverage concern](https://github.com/dl1683/Latent-Space-Reasoning/issues/6#issuecomment-7747578456)
remains possible. A contextual score can come from another source.
However, static joint already lost five sets net against linked on
four-source questions. Updating coverage gained one over static with
no losses. The aggregate failure precedes that update. The run retained
traces and diagnostics only, so an isolated-anchor counterfactual would
require new captures. Do not retune on these banks.

[Per-bank measurements](native_facet_measurements.csv) repeat resource
fields at both read caps. Count each bank once. Banks 1–8 are four-source.
Paired deltas use sentences at three calls and complete sets at four.
Across accepted runs, 430 forwards took 1500.67 seconds including pacing
and evaluation, excluding load, retries, preflight and between-bank waits.
Peak PyTorch allocation was 5522939392 bytes, reservation 5693767680
bytes and peak sampled device use 5606 MiB. Both boundary drifts were
zero throughout (limit 0.001). Worst sampled SDPA error was 0.003951
(limit 0.05). The sampled checks cannot prove absence of all leakage.

An initial attempt tripped the 70 C cutoff on bank 1. Pauses every
three layers on long passes allowed banks 1 and 2 to finish. Bank 3
then exceeded the 120-second burst deadline during cooling. Discarded
both incomplete attempts. For banks 3–16, paused after every layer on
long passes and split the work into three separately guarded bursts
with cooling and readmission between them. Kept the same thresholds,
weights, masks, positions, inputs and scoring. Accepted peaks were
59–68 C. These times measure the guarded pilot, not serving latency.

### Does the third read follow serialization order?

Reexamining the frozen Qwen3-VL-Embedding-8B traces above reveals a
preference for earlier spans under joint visibility. Many changed reads
occurred after the evidence was already complete. No tuning, new donor
calls or changed selection rules were used.

The third read is the first decision that the facet policy can change.
The two orders share the first two reads within each budget. Number
the active spans in canonical order from zero. If forward chooses index
f and reverse chooses index r, positive (r − f)/(N − 1) indicates a
shift toward the beginning of the respective serialized inventories.
The denominator counts span intervals, not tokens. Reversal changes
both preceding context and absolute position. The isolated comparison
keeps those positions while blocking cross-record attention.

| Budget and subset | Eligible | Earlier | Later | Same | Mean shift | Different sentence gain at third | Different final completion |
|---|---:|---:|---:|---:|---:|---:|---:|
| Four calls, 2,048 bytes | 31 | 21 | 2 | 8 | .388 | 6 | 1 |
| Four, incomplete after two | 20 | 10 | 2 | 8 | .219 | 6 | 1 |
| Three calls, 1,536 bytes | 32 | 20 | 2 | 10 | .354 | 5 | 2 |
| Three, incomplete after two | 22 | 11 | 1 | 10 | .252 | 5 | 2 |

At four calls, one question had no affordable third read. In 14 of 16
banks the sum of paired shifts favored earlier spans. The comparison
with isolated visibility changed zero third choices at either budget.
The two budgets reuse the same 32 questions and may have different
prefixes. Each bank contributes two correlated questions. These are
descriptive results from a post-hoc diagnostic.

Among the 23 changes at four calls, 11 occurred on already complete
prefixes. Of the other 12, six changed the number of new supporting
sentences at the third read. Forward recovered more in five and reverse
in one. Final complete sets were 16/32 forward, 15/32 reverse, 17/32
with the existing averaged scores, and 21/32 linked. The trace records
the chosen spans, so it cannot identify the underlying attention or
score mechanism. In future comparisons report order sensitivity on
incomplete prefixes separately from all changed decisions.

Run [audit](native_facet_order.py) with the pinned wiki shard, MuSiQue
TRAIN file, cached tokenizer and private trace directory from the
original run. Use summarize(rows, 4) or summarize(rows, 3), optionally
filtering to prefix_full=0. The [numeric rows](native_facet_order.csv)
omit source IDs. Position −1 means no third read. The saved joint
average, isolated average and linked totals for both full sets and
sentences match every bank and cap in native_facet_measurements.csv.

### Can one promotion change the result?

Use [opportunity](native_facet_opportunity.py) only after freezing reads.
It checks that the baseline was fully executed with skip-to-fit semantics.
For one promotion, keep the first two verified spans, try every affordable
active span in third place, resume the initial ranking and also allow
no change. For a free suffix, keep the same prefix but let an oracle
choose every remaining span. On the disjoint Atlas partition all spans
intersecting annotated bytes are required. At risk counts baseline successes
that at least one promotion could lose. These are hindsight possibilities,
not measured improvements or estimated loss rates.

```python
from atlas.benchmarks.native_facet_opportunity import opportunity
from atlas.benchmarks.native_session import _embedding_pointers

active = [(p.source_id, p.byte_start, p.byte_end) for p in _embedding_pointers(binding)]
counts = opportunity(label, active, trace, prefix=2)
```

For the new panel use `adaptive_discovery.record` with LocalSearch,
the question, binding validator and a fresh OpenLedger. Score sentence
ranges from `annotations`. This is a search-only diagnostic. The fresh
8B reader may choose different anchors. On the older 560-question panel
use `linked_order(bank, request, vector).record(ledger)` and count the
four changed-support cases as misses for every column.

| Baseline and question set | Calls / bytes | Complete | One promotion ceiling | Free suffix ceiling | At risk |
| --- | --- | ---: | ---: | ---: | ---: |
| Search, fresh four-source /16 | 4 / 2048 | 0 | 0 | 7 | 0 |
| Search, fresh two-source /16 | 4 / 2048 | 13 | 16 | 16 | 1 |
| Search, fresh two-source /16 | 3 / 1536 | 13 | 13 | 13 | 3 |
| Linked 8B, prior prose /560 | 3 / 1536 | 303 | 372 | 372 | 60 |
| Linked 8B, prior prose /560 | 4 / 2048 | 381 | 460 | 482 | 89 |
| Linked 8B, prior no direct /380 | 4 / 2048 | 286 | 347 | 351 | 53 |

Of the 79 recoverable prior four-call misses with one promotion, 64
could use a span already proposed and 19 could insert an outside span.
Four admit either solution. Releasing the fourth choice adds another
22 feasible cases, 18 in the direct-link subset.

Keep the original one-promotion comparison as specified. As a separate
exploratory arm pass `include_suffix=True` to `evaluate`. The additional
`suffix_*` traces share all score tables and the first three verified
reads with their corresponding arms. At four calls choose again among
all affordable unseen spans after updating coverage with the third read.
The once control still conditions only on the lead. With no positive
gain resume the original linked ranking. Each arm has its own ledger.
No additional model calls. Do not infer a reader failure from a tie
where the realized prefix and action space leave zero opportunity.

### Compare readers after the same two verified reads

Pass the same deterministic second-read callback to every facet reader.
Retain the original query vector from planning. Bind content-token rows
to exact pointers for this generation. Pooled 8B vectors cannot supply
these rows. Use a fresh selector and ledger per run.

```python
from atlas.benchmarks.embedding_hybrid_second import selector as linked
from atlas.benchmarks.native_facet_navigation import facets, selector

second = linked(bank, query_vector, request, policy="linked_residual")
scores = facets(query_rows, [span_rows[p] for p in pointers])
choose = selector(request, pointers, scores, mode="repeat", second=second)
pairs = request.navigate(OpenLedger(paths, 8, 3072), choose)
trace = [(p.source_id, p.byte_start, p.byte_end) for p, _ in pairs]
```

From choice three, static scores ignore the prefix, once uses only the
lead and repeat updates from every verified span. Omitting `second` lets
facets choose read two as before. The callback integration was tested
with synthetic token values. Token-level retrieval quality is untested.

### How much can reordering still recover?

Use the 720 TRAIN requests and verified traces from
[compare_second](embedding_support_groups.py). Take the linked_residual
order as the reference, preserving its first two reads. Run offline
after collecting all traces, with the same labels and changed set from
training_inputs. Supply a challenger's ordered intervals for paired
wins and losses, or omit the challenger for the ceiling alone.

```python
from atlas.benchmarks.embedding_tail_ceiling import audit

report = audit(labels, linked_traces, changed, challenger=facet_traces, fixed=2)
```

The audit checks the same prefix and full interval set for each pair.
At each cap it counts first complete prefixes under both limits and
enumerates every subset of remaining support intervals for an exact
hindsight ceiling. Positive byte costs let us omit distractors after
the fixed prefix. Changed and missing supports remain in the denominator.
Each ceiling can use a different optimal order. This is offline analysis
of full-plan prefixes, with no replanning under the smaller cap.

| Calls / bytes | Prose /560 actual → ceiling | No direct link /380 | Direct link /180 | Code /160 |
|---|---:|---:|---:|---:|
| 3 / 1536 | 318 → 353 | 261 → 291 | 57 → 62 | 139 → 151 |
| 4 / 2048 | 390 → 433 | 297 → 320 | 93 → 113 | 142 → 151 |
| 4 / 3072 | 413 → 459 | 305 → 328 | 108 → 131 | 142 → 151 |
| 8 / 3072 | 466 → 466 | 328 → 328 | 138 → 138 | 151 → 151 |

The no-direct group excludes cases with a heading link between required
sources. At three reads and 1536 bytes it accounts for 30 of 35 possible
additional completions. At full budget the 94 prose misses require a
change beyond reordering.

As a separate paired check, use the once and repeat traces from
[lexical navigation](embedding_verified_navigation.py), which share their
own first two reads. At four calls and 2048 bytes repeat gained 40 and
lost 24 on prose (338 → 354). At four calls and 1536 bytes it gained
and lost 25 (293 → 293). Report byte limits alongside read counts.

## Discover vocabulary for a follow-up search

Build the optional local association index once per snapshot from the
existing map and LocalSearch. A harness can ask for terms that were absent
from its question but recur across distinct proposed sources and also
occur outside the plan. This is a way to choose follow-up vocabulary.
It never opens files or adds an encoder call at query time.

```python
from atlas.benchmarks.embedding_associations import Associations

associations = Associations(bank, search)
request = session.plan(question)
report = associations.suggest(request, terms=8, limit=8)
for item in report["terms"]:
    print(item["term"], item["witnesses"], item["outside"])
```

Each term includes two example span pointers from different supporting
sources. These can be other spans of the proposed sources. The suggestions
list contains distinct outside sources, each with its strongest matching
span, score and matching terms. Use `associations.rank(request)` for
Pointer objects compatible with Request.record's replan callback. Keep
terms and pointers private. Verify original bytes before relying on them.
An association can reflect a common word or an ambiguous name. The
suggestions never automatically displace scheduled evidence.

The index pools lexical postings into binary source-by-term incidence.
Each proposed source votes once with its best reciprocal raw map rank
(`weighting="map"`), reciprocal lexical rank (`"search"`) or unit
weight (`"uniform"`). Missing ranks get zero. Require two positive
sources and an occurrence beyond all proposals, including skipped ones.
Exclude tokenized question terms. Multiply summed votes by
`log((sources + 1) / (document_frequency + 1))`. Keep positive scores,
breaking ties alphabetically. Apply these weights to the existing span
BM25 columns to suggest further reads. All controls use the same hybrid
proposal pool, so the search weighting here is not a blind-search run.

### Vocabulary overlap and outside candidates

Use the same 6606-source mixed TRAIN bank and LocalSearch as
[the reach test](embedding_map_reach.py). All 720 initial proposal
orders matched its saved traces. The extra source incidence, owner,
frequency and IDF arrays occupied 3007488 bytes, excluding Python
objects, working buffers and the existing search index.

```python
from atlas.benchmarks.embedding_associations import assess_terms

reports = []
for question in questions:
    request = session.plan(question)
    reports.append({mode: associations.suggest(request, weighting=mode, terms=8, limit=32)
                    for mode in ("map", "search", "uniform")})
totals, scores = assess_terms(data, questions[:560], labels[:560], changed, reports[:560])
```

Count a hit if a suggestion absent from the question occurs in annotated
bytes from at least two distinct required sources. Use annotated sentences
on 2Wiki and entire support sources on MuSiQue. Of 560 questions, 404
have any such term. Keep all others and changed supports as misses.
Split groups using [support_groups](embedding_support_groups.py).

| Weighting | First term /560 | Any of eight /560 | Direct /180 | No direct /380 | Distinct question-term hits /1602 |
|---|---:|---:|---:|---:|---:|
| Map | 137 | 318 | 124 | 194 | 664 |
| Search | 122 | 300 | 130 | 170 | 666 |
| Uniform | 154 | 300 | 116 | 184 | 612 |

At eight terms map won/lost 47/29 against search and 50/32 against
uniform. Against search it won/lost 33/9 without direct heading links
and 14/20 with them. Uniform led on the first term. The term metric
was added after the outside candidate check. It can reward incidental
overlap and does not establish a relationship or better answers.

Separately, compare the outside suggestion source IDs with required IDs
absent from the entire initial proposal list. Of 24 missing prose sources
across questions, map/search/uniform surfaced 2/2/1 in eight suggestions
and 4/5/3 in 32. None surfaced either missing CosQA source. No method
found any missing source on the first suggestion. These are proposal
counts before verifying bytes or charging displacement. Keep this
optional for orientation. No automatic search expansion.

### Can the map help through vocabulary alone?

A planner can call `associations.hints(request)` to get only the suggested
terms as a tuple of strings. This skips outside span ranking and returns
no pointers. Keep hints local and treat them as untrusted search input.
To generate hints before any search, make the donor request with the
map alone. The following example uses its first 16 raw dense results.

```python
from atlas.benchmarks.embedding_map_session import Request

donor = Request(question, bank.preview(encode_query(question), max_calls=8,
                                       max_bytes=3072, expand=False))
hints = associations.hints(donor, terms=8)
```

For an offline control, append all returned terms unchanged. Compare
against the original question and against hints drawn from the same 16
sources with equal weights. All three issue one LocalSearch request,
including its usual two-pass ranking and heading expansion. No dense
candidate is passed to search. Each arm executes on its own eight-call,
3072-byte ledger. Only the two hint arms need the original query vector.
This matches search and read limits, not end-to-end compute.

```python
from atlas.benchmarks.embedding_associations import compare_search, grade_search

traces = [compare_search(bank, search, associations, q, encode_query(q), paths)
          for q in questions]
prose = grade_search(labels[:560], traces[:560], changed)
code = grade_search(labels[560:], traces[560:], changed)
```

Use the same training_inputs, trusted files and cached 8B vectors as the
vocabulary test. New sources count question/source pairs with all required
bytes verified despite absence from the entire original blind search
ranking, including its skipped results. New completions require the whole
question to be covered and at least one such source. Changed supports
remain misses. These are scripted retrieval outcomes, with no answer model.

| Task and terms | Complete | Wins / losses vs blind | New sources | New completions | Calls | Bytes |
|---|---:|---:|---:|---:|---:|---:|
| Prose /560 blind | 403 | — | 0 | 0 | 4210 | 1455353 |
| Prose map | 341 | 40 / 102 | 18 | 14 | 4147 | 1473333 |
| Prose uniform | 243 | 24 / 184 | 10 | 9 | 4126 | 1466649 |
| Code /160 blind | 101 | — | 0 | 0 | 1273 | 365403 |
| Code map | 131 | 41 / 11 | 26 | 26 | 1278 | 365810 |
| Code uniform | 81 | 20 / 40 | 10 | 10 | 1277 | 364159 |

The rank weights mattered. Map terms beat uniform 117/19 on prose and
53/3 on code. Against blind search, however, 58 of the 62 net prose
losses came from questions without direct heading links between required
sources (291 → 233, 20 wins and 78 losses). The preceding vocabulary
overlap metric used hybrid donors and failed to establish downstream
utility. Here we used dense donors alone to keep one search per arm.
Only 14 of the 40 prose wins required a source absent from the original
search proposals. Additional vocabulary can also push useful evidence
out of budget.

Code has a single labeled target per question. A code hit does not
establish program correctness. The earlier [linked hybrid replay](embedding_hybrid_controls.py)
completed 466 prose and 151 code questions on these panels. Keep the
original question available and treat hints as optional planner input.
The experiment does not support automatic expansion or a domain switch.

## Inspect the corpus without supplying topics

Build [Regions](embedding_regions.py) once after creating or restoring
the binary source map and its LocalSearch companion. No question, labels,
file categories or predefined topic prompts enter the fit.

```python
from atlas.benchmarks.embedding_associations import Associations
from atlas.benchmarks.embedding_regions import Regions

regions = Regions(bank, Associations(bank, search), depth=5)
overview = regions.describe(examples=2)
vector = encode_query(question)
focus = regions.describe(vector, limit=4, examples=1)
if focus["regions"]:
    region = focus["regions"][0]["region"]
    nearby = regions.members(region)
    examples = regions.read(region, OpenLedger(paths, 2, 1536))
shortlist = regions.rank(vector, visit=8, limit=16)
```

Each balanced split starts from the code least aligned with the mean
and its least similar peer. Six iterations bisect at the median projection
on the difference of group means. At depth five each source belongs to
one of 32 leaves. Each leaf stores its normalized mean sign vector and
source indices ordered by centrality. Its six cues rank shared terms by
(observed sources − expected sources) / sqrt(1 + expected sources), with
expectation from the global source frequency. Cues need two sources.
They are descriptive and can mix unrelated subjects. The eight-leaf fit
included music (album, single, band, song) and programming (def, return,
refer, self). Balance can split one topic across multiple regions.

The overview and query focus are private JSON-ready objects. Examples
represent the region, even when a query selected it. Only the optional
read verifies source bytes. Region IDs are local to this fit. Rebuild
after edits. Query routing scores leaf centers only, using the same
rotated unit query as the map. Full ties give an empty focus. The
optional shortlist scans just the selected code rows, falling back to
all rows on full ties. It uses stable source order for equal scores.
It does not apply heading links or lexical fusion.

### What a regional scan misses

Use [evaluate](embedding_region_audit.py) on the mixed 6606-source TRAIN
snapshot with cached Qwen3-VL-Embedding-8B vectors. Pass each question
group separately with aligned vectors and labels, `visit=4` or `visit=8`
and `limit=16`. Changed supports count as misses. Wrong rotates question
orders halfway within each group. Any and all measure whether selected
regions contain at least one or all required source IDs. The last two
columns require all source IDs among the highest-scoring 16 openings.
These are membership checks before any source reads.

| Group | Regions /32 | Any | All | All, wrong | Routed top 16 | Full top 16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Prose /560 | 4 | 544 | 369 | 31 | 290 | 403 |
| Prose /560 | 8 | 555 | 483 | 114 | 361 | 403 |
| No direct links /380 | 8 | 379 | 334 | 65 | 315 | 354 |
| MuSiQue /80 | 8 | 79 | 65 | 14 | 54 | 64 |
| CosQA /160 | 4 | 158 | 158 | 158 | 156 | 156 |

For prose, eight regions scored 1652 sources on average and retained
8400 of 8960 full top-16 slots. First choice matched for 545 questions.
Routed won one and lost 43 complete shortlists versus full. Four regions
won two and lost 115. Even a wrong code question finds the programming
regions, so membership alone gives no evidence of code-specific relevance.

In one local CPU replay with cached vectors, median prose ranking time
was 8.15 ms for eight regions vs 17.54 ms full. This excludes encoding
and file reads. The 32-region fit took 1.40 seconds with the term index
already built. Extra numeric storage was 550712 bytes, excluding Python
objects, cues, existing indexes and transient unpacked rows. Prefer
the overview for planning. Hard filtering can hide required sources,
especially when the question spans multiple regions.

### Where do query terms occur across the map?

```python
from atlas.benchmarks.embedding_region_terms import RegionTerms

view = RegionTerms(regions, associations)  # same snapshot as Regions
report = view.describe(question, vector, limit=8)
rows = report["regions"]
if len(rows) >= 2:
    cues = view.connections(rows[0]["region"], rows[1]["region"], question=question)
```

Each region gets one vote per distinct indexed query term present. Add
the standardized vote count to standardized center cosine. Constant
signals cast no vote. The local report includes matching source counts
and how many regions contain each term. Shared cues exclude query terms
and must occur more often than expected from size in both regions.
These are candidate search terms. They may refer to different entities.
Verify claims by opening the original intervals. Keep terms and counts
private. The sparse table and sizes add 843584 bytes on this snapshot,
excluding shared vocabulary, IDF, region map and Python objects.

Development comparison on the same reused TRAIN snapshot above. For
each question take the first eight IDs of each order returned by
`view.controls(question, vector)`. Count all labeled sources inside
those regions, then filter the full dense ranking to those regions and
check all labels in its first 16. Changed supports count as misses.

| Order | Prose /560 | No direct links /380 | MuSiQue /80 | Prose filtered top 16 |
| --- | ---: | ---: | ---: | ---: |
| dense | 483 | 334 | 65 | 361 |
| presence | 407 | 296 | 46 | 324 |
| lexical (positive excess weighted by IDF) | 453 | 310 | 57 | 336 |
| mixed (dense + lexical) | 494 | 342 | 62 | 370 |
| union (dense + presence, selected for describe) | 517 | 364 | 69 | 391 |
| wrong_presence (shift presence by 16 regions) | 320 | 244 | 56 | 264 |

Union gained 39 and lost 5 vs dense on region membership. Filtering
still gained one and lost 13 vs the unrestricted top 16 (403/560).
CosQA membership was 158/160 for dense, union and wrong_presence.
The controls influenced the choice of default. This measures source
availability. The 8B vectors were encoded independently.

### Inspect gaps without narrowing search

```python
request, guide = session.plan_with_overview(question, view, limit=8,
                                            max_calls=4, max_bytes=2048)
plan = request.describe()
unrepresented = [r for r in guide["regions"] if not r["planned_reads"]]
outside = [r for r in plan["candidates"] if r["read"] in guide["outside_reads"]]
```

Reuse a fitted RegionTerms view from the same bank across questions.
The guide and normal request share a single query encoding. Read numbers
refer to scheduled calls before early stopping or replanning. Each example
is a pointer near its region center, possibly unrelated to the question.
Opening it consumes budget. Neither list implies that evidence is missing.

### Should shared terms override the fourth read?

The [offline replay](embedding_region_reads.py) compares the unpaired
heading rule above with two alternatives on the same 560 TRAIN questions.
All use fresh four-call, 2048-byte ledgers with identical first three reads.
Take the top two regions and up to six shared non-query terms. Sum IDF
once per matching term in each candidate span using the resident index.
Consider the heading choice first, then affordable openings from unseen
sources in the dense top 16. Keep the heading choice on ties or no signal.
Shifted moves the second region 16 places modulo 32, skipping the first
region on collision. This control changes how often the rule fires.

```python
from atlas.benchmarks.embedding_region_reads import RegionReplay
from atlas.benchmarks.embedding_hybrid_controls import assess

replay = RegionReplay(view, associations)
rows = [replay.compare(session.plan(q, max_calls=4, max_bytes=2048), v, paths)
        for q, v in zip(questions[:560], vectors[:560], strict=True)]
totals, scores = assess(labels[:560], rows, changed, prefix=4)
```

| Fourth choice | Changes | Complete | Wins/losses vs heading | No direct /380 | Bytes | Bytes outside labeled sources |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Heading | 0 | 405 | 0/0 | 302 | 820047 | 336828 |
| Shared | 392 | 359 | 2/48 | 288 | 863987 | 405355 |
| Shifted | 254 | 376 | 2/31 | 290 | 855176 | 387191 |

Reject this override. It lost 46 complete sets net and spent 68527
additional bytes on unrelated sources. Shared also lost 23 and gained
six against shifted. The overview remains advisory. This result concerns
one lexical promotion rule and leaves joint token-state effects open.

### Should a harness continue past four reads?

One [allocation diagnostic](embedding_region_budget.py) on the same 560
prose TRAIN questions. Keep each hybrid plan intact. Within each group
of equal planned call count above four, extend a quarter or half of the
questions (round down). All others stop after four. The table averages
uniform tie breaks analytically, so complete sets can be fractional.
This requires a batch of questions. It is not an online stopping rule.

```python
from atlas.benchmarks.embedding_region_budget import assess_extensions, span_signal

plans, traces, flags = [], [], []
for q in questions[:560]:
    req, guide = session.plan_with_overview(q, view, max_calls=8, max_bytes=3072)
    plans.append((req.describe(), guide))
    flags.append(span_signal(req, associations))
    _, trace = req.record(OpenLedger(paths, 8, 3072))
    traces.append(trace.opened)
for fraction in (.25, .5):
    print(assess_extensions(plans, traces, labels[:560], changed,
                            fraction=fraction, span_flags=flags))
```

Links counts later reads with heading expansion or link votes. Region
gap sums inverse region frequencies of distinct query terms seen in
top-eight regions first scheduled after four and absent from the
top-eight regions scheduled earlier. Span gap flags a new query term
in the actual indexed later spans. The two tie breaks were added after
seeing the first comparison. They rank by links first.

| Continue by | Complete at 2725 calls | Bytes | Complete at 3216 calls | Bytes |
| --- | ---: | ---: | ---: | ---: |
| Random | 417.93 | 1034608 | 433.99 | 1178173 |
| Map and search agreement | 419.47 | 1028852 | 442.74 | 1171505 |
| Fifth / first score | 426.00 | 1037712 | 442.00 | 1177976 |
| Highest new region score | 425.00 | 1038980 | 442.14 | 1184191 |
| Region gap | 429.22 | 1034917 | 441.51 | 1178380 |
| Span gap | 428.65 | 1051703 | 450.98 | 1203302 |
| Links | 433.71 | 1051665 | 444.84 | 1189822 |
| Links then region gap | 440.62 | 1053745 | 453.69 | 1192041 |
| Links then span gap | 434.80 | 1055483 | 456.37 | 1209854 |

Four reads alone completed 402 sets in 2238 calls. Full plans completed
466 in 4197 calls. At the smaller allocation, breaking link ties with
the region gap gained 6.91 expected sets over links alone. On questions
without direct links between supports, the corresponding incremental
completions over four reads were 12.05 vs 5.10 under the global quota.
At the larger allocation the simpler span tie break won. This exploratory
comparison uses independently encoded 8B vectors. Server defaults stay
unchanged. It does not establish any joint encoding benefit.

## Survey the whole collection before choosing a search

Give the session two or more free-form topic prompts. It embeds each
prompt once and compares every source with every prompt using only the
binary map. No search callback or raw source reads are needed. The view
stores one float32 value per topic and source plus the assignments. Keep
the results private and discard the view on edits.

```python
topics = ["Python source code", "Science, research and technology",
          "Music, singers, bands and albums", "Geography, cities and countries"]
view = session.survey(topics)
overview = view.describe(examples=2)
code_pointers = view.members(topics[0])
joint_pointers = view.between(topics[0], topics[1])
verified = view.read(OpenLedger(paths, 3, 3072), topics[0], also=topics[1])
```

Each source goes to the highest scoring prompt. Exact ties are counted
separately. The counts are relative preferences among the supplied topics.
A source can be a weak match to every topic and still have a winner.
Changing the alternatives can change the counts substantially. The
summary includes opening pointers with SHA-256 digests for examples. Members
are ordered by alignment within a topic. Between ranks **all** sources by
their weaker score for a pair. This suggests places to look even when
neither topic won the assignment. It cannot establish a relationship.
Only read opens files, verifies the requested bytes and charges the
ledger. Omit also to inspect assigned examples for just one topic.

### Public development check

Using the 8B encoder settings in embedding_2wiki, we encoded 20 new
English topic prompts as queries in a single length-sorted pool. For the
mixed snapshot from embedding_code_transfer and a fresh rebuild without
its 512 CosQA sources, we exported and restored both binary modes and ran
each group below independently. Raw compares the same normalized query
vectors with the original independent unit source rows. Each entry lists
the number of CosQA sources assigned to the first prompt, the number of
other sources also assigned there, and the number assigned there on the
separate 6094-source prose-only rebuild.

| Topic group | Raw | Uncentered signs (live) | Centered signs (bits) |
|---|---:|---:|---:|
| A | 467 / 258 / 258 | 459 / 311 / 311 | 511 / 2377 / 2959 |
| B | 506 / 502 / 502 | 506 / 568 / 568 | 511 / 2296 / 3125 |
| C | 510 / 0 / 0 | 509 / 0 / 0 | 512 / 27 / 85 |
| D | 492 / 1 / 1 | 487 / 2 / 2 | 512 / 346 / 702 |

The exact prompt groups in order are

```json
{
  "A": [
    "Source code implementing a computer program",
    "Encyclopedia articles about people, places, or events"
  ],
  "B": [
    "Functions, methods, and programming syntax",
    "Factual descriptions written in ordinary prose"
  ],
  "C": [
    "Python source code",
    "Sports teams, athletes and competitions",
    "Films, actors and television series",
    "Music, singers, bands and albums",
    "Books, authors, literature and poetry",
    "Political leaders, elections and government",
    "History, wars and military service",
    "Geography, cities and countries",
    "Science, research and technology",
    "Schools, education and universities",
    "Art, architecture and museums",
    "Companies, products and business"
  ],
  "D": [
    "How do I implement this in a programming language?",
    "Who was this person and what did they do?",
    "Which places are described here?",
    "What is the story of this event?"
  ]
}
```

These are caller inputs for reproduction. The session has no built-in
taxonomy. This is a format contrast using collection membership as a
proxy. It does not grade the other topics, mixed-topic pointers, or
answer quality. Centering changes the meaning of comparisons across
prompts. In particular, the default centered mode assigned 2959 prose
sources to programming in group A on a corpus with no CosQA. Do not use
this as an inventory, absence detector or automatic search filter.

### Check whether assignments change with the prompts

Encode all prompts together in one survey. Supply alternate descriptions
of the topic of interest and separate lists of competing topics. This
crosses every description with every list. It reuses the scores with no
more model calls, search or raw reads. Using the JSON object above as
`groups`:

```python
view = session.survey([t for group in groups.values() for t in group])
check = view.sensitivity([group[0] for group in groups.values()],
                         [group[1:] for group in groups.values()], examples=2)
```

Each cell of `assigned` counts the sources where that row's prompt
strictly beats every prompt in the column's list. Ties do not win.
`always`, `sometimes` and `never` partition the corpus across cells.
`phrasing_changes` counts sources that switch when only the focal
description changes. `menu_changes` varies only the rivals. The two
counts overlap by `both_changes`. Consistent examples have the largest
worst-case winning margin. Disputed examples rank by the smaller of the
strongest winning and losing margins. All are opening pointers. Verify
source bytes before using any as evidence.

On the same restored snapshots and 20 cached 8B query vectors, crossing
the four programming prompts with the four rival lists gave 16 comparisons.
We checked each count against direct source-wise comparisons. The raw
control used independent unit vectors. Counts below use collection
membership, not a manual judgment of content.

| Map | Code always assigned to programming /512 | Prose always assigned /6094 | Prose sometimes assigned /6094 | Always assigned on prose-only rebuild /6094 |
|---|---:|---:|---:|---:|
| Independent float | 188 | 0 | 3995 | 0 |
| Uncentered signs | 186 | 0 | 3821 | 0 |
| Centered signs | 499 | 2 | 4364 | 3 |

For the centered mixed map, 3649 prose assignments changed under a
different focal description, 4362 under a different rival list and 3647
under both. The same 6094 prose sources produced 5006 disputed cases
after removing the code collection and refitting the center. A change
in the surrounding corpus can alter the overview of unchanged documents.

This diagnostic is exploratory. The prompts vary in scope as well as
wording, including Python specifically versus programming generally.
The single 12-way comparison in group C recovered more code sources for
the uncentered map than requiring all 16 wins. Agreement here measures
sensitivity to the supplied comparisons. It cannot establish a topic's
presence or absence and should not exclude sources from search.

## Does the surrounding corpus change what a harness finds?

We held the same 6094 prose candidates in the same order and changed only
the reference mean from all 6606 sources to prose alone. Both source and
query vectors use the new mean. The binary map recomputes signs using the
same rotation. Code was ineligible for ranking in both conditions. This
isolates the effect of corpus composition through centering.

On the binary map 1853 distinct prose sources switched winners in at
least one of groups A through D (588, 835, 226 and 446 respectively).
In A, 585 moved toward the programming prompt and 3 moved away. Across
the broader 16 crossed comparisons, 3945 sources changed at least one
strict win. These are paired changes across means, separate from the
within-map disagreements above. Float32 also showed 1872 group switches
counting each source once and 4065 sources with a changed strict win.

For the 480 2Wiki and 80 MuSiQue training questions, count a success
when all labeled source IDs appear in the first eight, with altered
supports scored as misses. Changes in membership ignore reorderings.

| Representation and comparison | First changed | Membership changed | All sources before → after | Wins / losses |
|---|---:|---:|---:|---:|
| Float32, mixed mean → prose mean | 1 | 62 | 379 → 379 | 0 / 0 |
| Binary, mixed mean → prose mean | 12 | 191 | 377 → 376 | 0 / 1 |
| Float32, independent → mixed mean | 40 | 422 | 370 → 379 | 10 / 1 |
| Binary, independent → mixed mean | 58 | 482 | 366 → 377 | 15 / 4 |

Centering helped shortlist coverage here, even as relative topic labels
shifted substantially. Keep the search path open when the overview
suggests a topic is scarce. This exploratory comparison uses cached
Qwen3-VL-Embedding-8B NF4 outputs. It excludes links, lexical search,
verified reads and answer generation. It does not test unseen queries.

To reproduce, build `prepared` on the complete mixed `data` returned by
`training_inputs(wiki, musique, coir)` in embedding_hybrid_controls.
Use the same cached document and query encoders and the JSON groups above.

```python
from atlas.benchmarks.embedding_code_transfer import code_panel
from atlas.benchmarks.embedding_corpus_refit import compare

code, _, _ = code_panel(coir)
topics = [t for key in "ABCD" for t in groups[key]]
report = compare(prepared, code, topics, questions[:560], labels[:560],
                 changed, encode_query, k=8)
```

### Does the gain survive verified reads?

The same 560 questions can be replayed with a fresh ledger for each
condition. Use the same mixed snapshot and a trusted local path manifest
for the retained sources. The search index and heading graph remain
fixed on all 6606 sources. Exclude code from the dense ranking before
selecting 16 leads, from the search results before taking 16 distinct
pointers and from graph expansion before fusion. Excluded documents can
still affect search statistics and occupy graph proposal slots. This
simulates changing the mean in isolation, not a withdrawal operation.

```python
from atlas.benchmarks.embedding_corpus_refit import verified_replay
from atlas.benchmarks.embedding_hybrid_controls import assess
from atlas.benchmarks.embedding_map_session import LocalSearch
from atlas.benchmarks.embedding_source_map import SourceMap

search = LocalSearch(SourceMap(prepared), data)
traces = verified_replay(prepared, code, questions[:560], encode_query, search, paths)
for prefix in (2, 4, 8):
    totals, scores = assess(labels[:560], traces, changed, prefix=prefix)
```

Bare reads follow the first 16 dense proposals. Hybrid adds heading
expansion, fusion with two-pass search and one hop of link votes.
Each plan skips unaffordable spans and stops at eight calls or 3072
bytes. Completion requires all annotated 2Wiki sentence bytes or all
MuSiQue support bytes, with altered supports scored as misses. Prefixes
count the first successful reads of the same plan. Keep traces private.

| Ranking | Mean | Two | Four | Eight | Eight-read wins / losses vs independent | Bytes at cap |
|---|---|---:|---:|---:|---:|---:|
| Binary bare | None | 216 | 307 | 340 | — | 1429714 |
| Binary bare | Mixed | 225 | 313 | 346 | 13 / 7 | 1466442 |
| Binary bare | Prose | 225 | 314 | 347 | 13 / 6 | 1463571 |
| Binary hybrid | None | 243 | 396 | 469 | — | 1453777 |
| Binary hybrid | Mixed | 237 | 403 | 466 | 7 / 10 | 1465683 |
| Binary hybrid | Prose | 237 | 402 | 467 | 8 / 10 | 1468069 |
| Float32 bare | None | 222 | 306 | 342 | — | 1424636 |
| Float32 bare | Mixed | 230 | 316 | 351 | 11 / 2 | 1461828 |
| Float32 bare | Prose | 229 | 315 | 350 | 11 / 3 | 1459554 |
| Float32 hybrid | None | 241 | 401 | 470 | — | 1455015 |
| Float32 hybrid | Mixed | 238 | 401 | 469 | 5 / 6 | 1465559 |
| Float32 hybrid | Prose | 238 | 399 | 469 | 5 / 6 | 1464061 |

The binary mixed mean gained 11 complete shortlists, six complete bare
reads and lost three complete hybrid cases versus independent signs.
The hybrid difference changed direction at four reads. At the cap the
mixed hybrid spent 923322 bytes on unlabeled sources versus 909382 for
independent signs. Neither centering nor the presence of code in the
mean showed a consistent advantage in the hybrid. These results provide
no basis for a serving default change or a claim about answer quality.

## Restart and refresh

For a hybrid session, export both objects during the initial build. Keep
the two receipts and runtime SHA-256 independently trusted. Include the
model revision, tokenizer, prompts, pooling, precision, lexical tokenizer
version and compilation settings in the runtime identity.

```python
from atlas.benchmarks.embedding_associations import Associations

blob, receipt = bank.export(runtime_sha256=runtime)
search_blob, search_receipt = search.export(runtime_sha256=runtime)

# Later, load the Atlas index and the two private artifacts.
loaded = Atlas.load(index_dir, atlas.encoder)
restored = SourceMap.restore(loaded, index_dir, blob, receipt=receipt,
                             runtime_sha256=runtime)
companion = LocalSearch.restore(restored, search_blob, receipt=search_receipt,
                                runtime_sha256=runtime)
session = MapSession(restored, encode_query, search=companion)
associations = Associations(restored, companion)
```

Use the same Atlas encoder configuration when loading in a new process.
For map-only use, omit the search checkpoint, pass no search callback
and skip association construction. The hybrid path restores span postings,
term weights, early occurrence weights, destinations and heading links.
It rebuilds derived features and associations from those tables. It does
not need original source files or document embeddings for planning.
Verified reads still need the authorized source paths and exact bytes.

**Keep both artifacts private.** The search archive includes vocabulary,
term membership and position information. These can disclose substantial
source content. Compression provides no confidentiality. The receipt
checks the artifact against the pinned manifest and runtime. Protect the
receipt separately from the artifact. Discard stale requests and refresh
both artifacts after edits or withdrawals. An old file on disk is not
erased by invalidation.

### Refresh hybrid plans from changed files

For frequent updates, retain a [centered writer cache](embedding_source_update.md#recenter-from-retained-source-vectors)
and opt into search statistics at ingestion. These two private writer
artifacts let a harness rebuild its hybrid session after a change without
supplying unchanged documents to either updater.

```python
from atlas.benchmarks.embedding_source_update import SourceMapUpdater

prepared = prepare(atlas, index_dir, data, encode_documents)
bank, writer = SourceMapUpdater.centered(prepared, encode_documents, index_sources=data)
search = LocalSearch(bank, data, retain_stats=True)
cache, proof = writer.export_cache(runtime_sha256=runtime)
archive, token = search.export(runtime_sha256=runtime, include_stats=True)
```

On restart restore both against the same saved generation **before**
applying any maintenance. In an uninterrupted process start at
`atlas.maintain`. Supply complete bytes for added or edited sources,
and the IDs of withdrawn sources separately.

```python
atlas = Atlas.load(index_dir, atlas_encoder)
bank, writer = SourceMapUpdater.restore_cache(
    atlas, index_dir, encode_documents, cache, receipt=proof, runtime_sha256=runtime)
search = LocalSearch.restore(bank, archive, receipt=token, runtime_sha256=runtime)

atlas.maintain(add_or_edit_sources=list(changes.items()),
               withdraw_sources=withdrawals, persist_dir=index_dir)
bank, work = writer.refresh_delta(atlas, changes)
search = search.refresh_delta(bank, changes)
session = MapSession(bank, encode_query, search=search)
associations = Associations(bank, search)
```

The search updater recomputes term frequencies, span weights and navigation
from per-span counts, first positions and adjacent-term counts. It takes
heading links from the refreshed map. A withdrawal alone takes an empty
`changes` dictionary. The calculation still scales with corpus size.
The stats can reveal word order and source content. Keep them in the
private writer environment. The default search export omits them even
if the in-memory search can refresh.

Hold publication until both refreshes succeed. Keep the prior search object
to retry a failed search refresh against the new bank. Atlas maintenance
is separate and does not roll back automatically. Publish new receipts and
checkpoints together and retire obsolete copies. After a crash, mismatched
generations require recovery from a consistent checkpoint or a fresh build.

### Recover when Atlas committed before the hybrid writers

While the current generation is healthy, capture both writers from the
same binding. This replaces separate writer exports for recovery purposes.
The search companion must have been built with `retain_stats=True`.

```python
from atlas.benchmarks.embedding_hybrid_recovery import HybridCheckpoint

checkpoint, receipt = HybridCheckpoint.capture(writer, search, runtime_sha256=runtime)
```

Save the three byte fields `cache`, `search` and `layout` as one private
generation. The first two are the existing centered and search writer
archives. The third binds source IDs, whole-file hashes and ordered span
hashes to the saved manifest. Protect the returned receipt independently.
Finish saving and verifying the generation before starting maintenance.

If Atlas commits and the process exits before the new writers are ready,
load the current authorized Atlas and pin its intended manifest SHA-256.
Recover from the last complete trusted checkpoint using the net changes
since that checkpoint. Pass only current bytes of new or edited sources.
Omit withdrawn files. The old serving map is never loaded.

```python
checkpoint = HybridCheckpoint(cache=cache_bytes, search=search_bytes, layout=layout_bytes)
atlas = Atlas.load(index_dir, atlas_encoder)
bank, writer, search, work = checkpoint.recover(
    atlas, index_dir, encode_documents, changes, target_sha256=target_digest,
    receipt=receipt, runtime_sha256=runtime)
session = MapSession(bank, encode_query, search=search)
```

The target digest is the bare SHA-256 hex of the intended current
`manifest.json` bytes. A mismatched target, mixed checkpoint parts or a
different runtime fail before encoding. The updater checks unchanged
layouts and source digests and verifies replacement bytes. Retry a failed
recovery against a still-current target. After success capture the new
generation and retire superseded private state. This API does not manage
disk publication, encrypt archives or retain the change log. Use it only
within the same authorized corpus and recipe. Rebuild if the trusted
checkpoint or required changes are unavailable.

The centered representation needs at least two distinct source vectors
and every centered row must have nonzero norm. If a withdrawal leaves
only one source, recovery rejects the degenerate map. Keep the old
generation unavailable and rebuild in uncentered mode if appropriate.

For the recovery replay, capture the 6606-source mixed TRAIN generation.
Commit one Atlas maintenance operation withdrawing the 512 CosQA sources,
replacing the first prose source in sorted ID order with the second's
bytes and adding the first 32 sorted CosQA sources under IDs prefixed
with `added-`. Discard the live writers and reload Atlas and the three
saved byte fields from disk. This simulates interruption after commit.
It does not simulate a power failure inside the filesystem.

Recovery reused 6093 source rows and requested 34 span rows. A fresh build
requested 6540. Both serving exports and the complete new writer checkpoint
including its receipt matched byte for byte. The original layout occupied
1465915 bytes beyond the two writer archives. Recovery took 4.72 seconds
and a clean build of both writers took 34.34 seconds in one local replay.
These times use cached 8B vectors and exclude Atlas maintenance, reading
the checkpoint from disk and publishing the replacement generation.

### Hybrid update replay

Repeat the [three centered updates](embedding_source_update.md#refit-replay-after-restart)
with cached 8B vectors. Restore both writers before each change. Compare
the refreshed map and search exports, including receipts, with a full
rebuild on the same active generation. Compare the serving search archive
again using FollowIndex and NavigationIndex from commit `24aa2f3a`.
All three operations matched byte for byte, including the optional
statistics when comparing against the current full build.

| Operation | Span rows requested | Map refresh seconds | Search refresh seconds | Full search build seconds |
|---|---:|---:|---:|---:|
| Withdraw 512 | 0 | 1.24 | 1.90 | 12.94 |
| Replace one | 2 | 1.19 | 1.85 | 12.54 |
| Add 32 | 32 | 1.28 | 2.05 | 13.34 |

The original 6606-source search archive grew from 3287670 to 4616125
bytes with writer statistics. The separate centered writer used 112521305
bytes. Times are local observations. They exclude Atlas maintenance,
checkpoint operations, rebuilding Associations and live model inference.

## Replay check

On the 6606-source mixed TRAIN snapshot, restoring both artifacts
reproduced all 720 full plan descriptions and association reports from
the in-memory session, including the example pointers. Proposal orders
and planned read intervals also matched the previous verified traces
from [the reach check](embedding_map_reach.py). This comparison used
cached query vectors. It did not repeat the file reads. A separate
synthetic restart check produced identical plans and suggestions in
two independent Python processes.

The map used 3451593 bytes and the compressed search companion 3287670
bytes, totaling 6739263 bytes before the Atlas index, encoder, receipts
and original files. Search export took 0.20 seconds and search restore
0.31 seconds in one local run with a resident map. These times exclude
file I/O for the checkpoint itself, association construction, encoder
loading and map restore. They are observations on one machine.

With cached 8B vectors on 6,606 mixed training sources, the restored hybrid session reproduced the baseline ordered source IDs and byte intervals from the [second-read experiment](embedding_hybrid_second.py) on all 480 2Wiki, 80 MuSiQue and 160 CosQA questions. Each plan used one query callback and spent no ledger calls before iteration. Predicted calls and bytes matched verified reads. The 3,451,593-byte map export excludes the Atlas snapshot, search companion, encoder and source files. This checks integration on existing data. Live answer quality and the incremental benefit over independent embeddings remain open.

### Global competition across whole code files

Can we group related sources before joint encoding without handing the
reader the right group? This public CPU preflight used the pinned 8B
tokenizer only. It does not measure an embedding gain. It leaves the
23 four-file pilot banks unchanged.

Use the [code bank](native_code_banks.py) source selection at 502db813.
Keep **all 35** individually fitting module/test pairs, including the 16
that cannot share a bank with a second pair. This selects a deliberately
pair-rich corpus by filename. The grouping algorithm sees only content
and costs. Rebuild Atlas once over all 70 files. Check that 343 spans
contain all 262,438 bytes and frame to 73,494 tokens. Sort pointers by
file content SHA-256 and then byte offset.

For each file take the set of `atlas.chunk.tokenize_generic` terms.
Give each term squared weight `log(71 / (1 + document_frequency)) ** 2`.
Score each file pair by the sum of these weights on the intersection
divided by the geometric mean of the two total weights. Use sorted
terms for summation. In descending positive score order, break ties by
digest order and take both files if unused and together at most 2,900
framed tokens. Keep unused files individually. No AST, task or filename
features enter this step. Original imports remain visible.

The result was 34 doubletons and two singletons, at most 2,891 tokens
each. **25/35** true file pairs shared a group, including **11/17**
eligible questions. Compare that structural result with actual reads.

Use the same 17 supported TASKS once each in insertion order. Each
question competes over all 343 spans. Keep `follow` with identifiers,
two verified opens and 2,048 bytes. Grade both intervals of one edge.
Off-pair bytes come from files outside the two labeled sources. This
underestimates waste if a read is irrelevant within a target file.

| Initial ranking | Caller | Definition | Both | Bytes | Off-pair bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25 | 1 | 3 | 1 | 27,567 | 22,190 |
| Test-name trigrams | 2 | 2 | 2 | 27,085 | 22,960 |
| Group BM25 then test-name | 2 | 3 | 2 | 27,254 | 20,903 |
| Test-name with group tiebreak | 2 | 3 | 2 | 27,214 | 22,068 |
| BM25 with group tiebreak | 3 | 3 | 2 | 28,757 | 23,136 |
| Rotated question, test-name with group tiebreak | 0 | 0 | 0 | 27,214 | 27,214 |

Group BM25 uses `_rank` on space-joined files in greedy group order,
then stable-sorts `test_names` by group rank. It gained sentence_audit
and lost edit_probe. The tiebreak leaves the first choice fixed and
stably moves the lead file's partner ahead in the tail. Verified symbol
overlap still takes precedence. Rotation uses the previous eligible
question, wrapping around. BM25 with the tiebreak gained checkpoint
but spent another 1,190 bytes overall.

Do not force the reader into a group. For a future joint comparison,
encode the same grouping with and without cross-file visibility, retain
the singletons in both arms and rank the entire union for every question.
Report the six separated cases too. Break out the group BM25 control
to distinguish co-location from a benefit of contextual token states.
This preflight tests neither an unseen corpus nor answer quality.

#### What limits global retrieval?

Both BM25 and test-name retrieval started in either relevant file on
only 3/17 questions each. Just two first reads per method actually
covered a graded endpoint. Since the two endpoints occupy distinct
files, even perfect second reads could yield at most two complete
answers per method. Exhaustively preferring each fitting partner as
a tiebreak after that fixed first read reached those two in hindsight.
Uniformly averaging all feasible partners per first file yielded 1.014
expected complete answers for BM25 and 1.985 for test-name retrieval.
These are individual choices, not jointly feasible corpus partitions.

Instead keep the true-query test-name order and identifier follow-up,
and vary **only the first proposal** with `lead`. A hindsight lead
anywhere recovered 10/17, compared with 6/17 for test-declaration
spans only. Every success was reachable caller-first and two were
also reachable definition-first. For the ceiling it suffices to try
every span fully covering either endpoint because each has to fit in
one of the two reads.

The pinned 8B tokenizer gives the 17 unique questions 453 content
tokens. The last 14 IDs are identical, starting with the question
mark and ending with "Find a call in that test and its implementation
in another file." Those positions receive 238/453 of the total token
count. Their contextual vectors can still vary by question.

Exploratory lexical check after seeing the global baseline. Compare
the full question against TASKS text alone for the first proposal.
Keep the same full-question follow-up in both. Use distinct lowercase
ASCII alphanumeric words or their within-word character n-grams.
Sum log(344 / (1 + span frequency)) over shared features and divide
by the square root of the number of distinct span features, floored
at one. Break ties by canonical order.

| First proposal | Relevant file first, full / short | Both, full / short |
| --- | ---: | ---: |
| Test-name | 3 / 4 | 2 / 2 |
| BM25 | 3 / 4 | 1 / 1 |
| Weighted words | 2 / 5 | 1 / 2 |
| Weighted 3-grams | 6 / 7 | 2 / 2 |
| Weighted 4-grams | 7 / 8 | 2 / 3 |
| Weighted 5-grams | 0 / 8 | 0 / 3 |

With full questions, 5-grams proposed just three distinct leads.
Nine first reads went to native_facet_pilot.py at byte 2112. Its
only shared 5-grams with the instruction came from "implementation".
All three short 4-gram wins were also short 5-gram wins. These are
development comparisons on the same questions.

For a future donor diagnostic, keep every query forward unchanged.
Check the content token suffix against the tokenizer, retain the
question mark, then average the MaxSim columns again without the last
13 instruction positions. Apply identically to joint, isolated and
swapped scores. This tests the contribution of those positions in
the readout. It cannot establish how an independently reframed query
would behave. No 8B inference here and no change to the proposed
23-bank comparison.

### Live 8B cross-file code result

**Hold the hybrid. Pure latent ranking failed to join the evidence.**
The two-order joint hybrid led both individual baselines on this
development panel. Neither order by itself beat file isolation on paired
success. No question or solved bank was unique to the full joint hybrid
relative to the union of the two baselines. That union uses hindsight.
It is not an available routing policy.

[Per-question measurements](native_code_measurements.csv) and
[per-bank runtime](native_code_runtime.csv) cover the
[approved comparison](https://github.com/dl1683/Latent-Space-Reasoning/issues/6#issuecomment-7748711829).
Use [banks](native_code_banks.py) in yield order, numbered from one,
and [run](native_code_joint.py) at 02966d91 with `isolation="file"`.
Manifest d0407b401202abd405f6fb59078c4c3245a106a103797edeff6d8feae02974d0.
The text donor was Qwen3-VL-Embedding-8B at 2c4565515e0f265c6511776e7193b22c0968ddc7,
double-quantized NF4, BF16 compute, SDPA, with float32 retained rows.
Both arms shared tokens, positions and within-file context. Only
visibility across files varied. Each question had two verified opens
and 2,048 bytes. A hit requires the entire call and its corresponding
definition in distinct files. No answer correctness was graded.

| Readout | Both questions / 20 | Hits / 43 | Mean over 17 tasks | Mean excluding checkpoint | Hits in four dual banks without checkpoint / 8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Test-name + symbols | 4 | 23 | 36.9% | 33.3% | 1 |
| File-isolated hybrid | 6 | 25 | 39.2% | 35.4% | 1 |
| Joint hybrid | 7 | 27 | 47.1% | 43.8% | 2 |
| Swapped joint hybrid | 0 | 5 | 4.9% | 4.2% | 2 |
| Swapped isolated hybrid | 0 | 6 | 3.6% | 2.1% | 1 |
| Short joint hybrid | 8 | 24 | 50.0% | 47.9% | 1 |
| Short isolated hybrid | 6 | 22 | 36.6% | 33.3% | 0 |
| Pure latent, either arm | 0 | 0 | 0% | 0% | 0 |

The three unsupported placements stay excluded. The other questions
in those banks still count in the 43. `dual` marks 40 placements.
`without_checkpoint` marks the eight in the four dual banks that never
contain checkpoint. In contrast, removing just the checkpoint question
leaves 25 placements. The 17 tasks have unequal exposure and the banks
share files. Do not assign independent-trial confidence to these counts.

* Versus isolation the full joint hybrid gained banks 15 and 21 and lost
  bank 6. Versus lexical it gained 4, 5, 12 and 13 and lost 18.
  Swapping model scores while retaining the true lexical tail lost all
  seven paired successes. All four fixed file preferences scored zero
  paired hits. Only 11/20 were reachable via the restricted lead, all
  containing checkpoint. On the eight other placements even swapped
  joint matched joint. There is little evidence of transfer there.
* With no test filter, lexical ranking or symbol follow-up, each full
  latent arm found a definition on 32/43 but a call on **0/43**.
  All 43 were feasible given perfect choices. The separate four-open
  unrestricted-lead hybrid (`all_*`) recovered 20 versus 19 placements,
  two paired banks each.
* The short diagnostic dropped the final 13 shared instruction columns
  before averaging MaxSim, retaining the question mark. Same query
  forwards, lexical order and bank. Joint gained bank 6 but lost four
  individual hits while gaining one. Short pure latent remained at zero.
  No variant was selected from these results.
* Total bytes across 43 questions were 74,484 joint, 75,552 isolated and
  72,518 lexical. Bytes outside the labeled file pair were 17,600,
  20,248 and 20,701 respectively. Off-pair counts miss irrelevant reads
  inside a target file.

**Order matters.** Joint forward and reverse solved 5 and 3 paired
banks (24 and 18 placements), versus 6 and 6 for isolation (25 each).
Averaging scores before ranking differs from averaging hit rates.
For each question, align both orders by whether the implementation
precedes its caller. Visible joint solved 12/43 (22.2% task mean),
hidden joint 30/43 (64.7%). Isolation solved 25/43 (39.2%) in each.
The per-task visible and hidden columns record first-call and matched
success. Checkpoint alone went from 8/18 visible to 18/18 hidden.
Across 86 order-specific decisions joint chose the earlier test file
65 times versus 43 for isolation. The correct test was earlier in
35/43 hidden layouts but only 8/43 visible ones. This confounds
visibility with order. These results cannot show that the model
inferred a call edge from its implementation.

Runtime was 138 forwards over 23 banks, 59,605 framed corpus tokens
counted once. The 1,600.5 s sum includes pacing and verified replay
inside banks, excluding load and inter-bank pauses. Three guarded
two-forward phases per bank, 70 C cutoff, peak sampled 67 C and
5,682 MiB device memory. Maximum same-context drift zero in both
orders, maximum sampled SDPA relative error 0.003999 or less
(limit 0.05). GPU released. Only traces and metrics retained.
Keep search enabled and suggestions advisory. Prioritize a matched
native multimodal comparison before further text readout work.

### Multimodal input preflight

[prepare](native_multimodal.py) ran on CPU in both orders on 12
[MultiModalQA TRAIN](https://github.com/allenai/multimodalqa/tree/4dd14328c6d02a4daa357cc6032915a0b14602e3/dataset)
banks. No model weights loaded, no inference and no admission for a
larger GPU run. Use the 8B revision above with Transformers 5.12.1,
tokenizers 0.22.2, torch 2.12.0+cu130, torchvision 0.27.0+cu130 and
Pillow 12.3.0. The processor appends an attended terminal ID 151643
to each record. Counting it reduces the preliminary 33 eligible
question pairs to 31 and changes one selected inventory.

* Group 23,817 questions by table ID and sorted sets of image and
  text IDs. None of 23,815 exact inventories contain two questions
  with disjoint required image/text pairs. Instead enumerate unions
  of two distinct inventories sharing a table, with at least two
  images and texts each in the union. Do not crop around evidence.
* Frame each complete text as title, newline and body. For tables use
  title, table name, header and every row on consecutive lines with
  tabs between cells. Use displayed text only. Each image is EXIF
  oriented, RGB and aspect-preserving padded to 256 square with
  white. Append the title immediately after the vision block. Image
  offsets index the 64 visual slots only. All arms see the same title.
* Of 41,418 unions, 24,576 fit 4,096 tokens by length accounting.
  After this filter require one supporting image and text per question
  with all four IDs distinct. Retain the smallest SHA-256 per table
  over compact JSON of [table ID, sorted image IDs, sorted text IDs].
  Only the 12 selected banks were checked against actual image bytes.
  Each has exactly one qualifying question pair.
* Sort records by SHA-256 of UTF-8 body, zero byte and raw image
  bytes if present, breaking ties by ID. Reverse whole records.
  Verify per-record ID equality and reversal of pixel blocks, then
  recompute native positions on each complete unmasked order.
  Both passes reproduced the same input checksums on a second run.

In digest order the bank prefixes and expanded lengths were
03073b 3835, 034d00 3764, 0bc745 3966, 139edb 4029, 187d2d 4019,
608f27 4051, 7223c9 3949, 7298b9 3438, 838e2e 3874, 8cc16e 3949,
8e320b 3153 and 95e3e2 3456. Total 45,483 tokens in one order,
142 image placements across 121 image IDs. Only 41 distinct evidence
digests occur in 48 support slots, hashing image bytes or framed text
body without chat markers. Excluding 03073b and 95e3e2 gives the unique
largest subset with no repeated support digests. Report that subset
beside all 12. Distractors and topics can still overlap.

This checks inputs only. Before interpreting joint vs isolated
results, verify identical merged vision features, DeepStack inputs
and three-axis positions across both masks. Scope the SDPA audit
to the language decoder. Measure source recovery separately from
answer correctness and compare with a title-only image control.

#### Matched native capture for review

[Input pins](native_multimodal_inputs.csv) cover the original records
and both complete orders. Pass the last three columns as `expected`
to [capture_orders](native_multimodal.py). The caller must supply an
admitted donor, watchdog callback and predeclared numerical limits.
This does not grant admission. The processor is pinned as above.

Each original image gets one vision call per bank. Keep its 64 merged
rows and all three DeepStack arrays together. Reorder these blocks
without reversing patches. For each order use native placeholder
scatter, modality masks and three-axis positions, cloning the same
decoder inputs independently for joint and isolated forwards. Compare
the first record's content and terminal state across masks. The decoder
audit checks every observed mask and samples head zero at the second
record boundary, a later text and image position, and the final token
in each layer. It does not check vision attention.

The two returned sets of TokenViews contain content rows and terminal
rows respectively, always in original record order. Normalize terminal
rows before cosine comparison. File-isolated terminal states still use
the packed absolute positions. They are not a measured standalone
embedding baseline. Record vision, decoder and query costs separately.
The panel needs 142 image calls and 48 decoder passes before queries
or independent controls. This is an accounting estimate.

CPU checks used the actual processor and explicit 4096-wide fixture
arrays for scatter, DeepStack handoff, SDPA and reversal. They establish
neither live numerical parity nor retrieval performance.

#### Title-only image retrieval control

The [two-open control](native_multimodal_reads.py) recovered **16/24**
complete source pairs and both questions in **6/12** banks without
using pixels for ranking. It followed image titles mentioned in the
first verified text. This exploratory comparator was chosen after
inspecting support titles, before any model scores. Keep it alongside
the native pooled and isolated controls. It tests source retrieval,
not the ability to answer visual questions.

[Per-question results](native_multimodal_controls.csv) use the input
digest prefix and SHA-256 of each unmodified TRAIN question in UTF-8.
For each question start a fresh OpenLedger capped at two full sources
and the sum of the two largest payload sizes in its bank. Check the
digest of each payload. Charge original image bytes or the UTF-8 text
or table body, including its title. Report the corresponding expanded
input tokens separately, including the image title and terminal token.
No byte limit rules out a two-source choice. Each arm gets 48 opens.

| Method | First relevant | Text hits | Image hits | Both | Paired banks | Irrelevant opens | Bytes | Tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Global BM25 | 16 | 20 | 0 | 0 | 0 | 28 | 23,102 | 6,547 |
| Split BM25 | 16 | 16 | 2 | 2 | 0 | 30 | 1,005,541 | 5,408 |
| Follow title | 16 | 16 | 16 | 16 | 6 | 16 | 1,203,084 | 5,401 |
| Follow swapped question | 0 | 0 | 0 | 0 | 0 | 48 | 1,203,084 | 5,401 |
| Linked title | 22 | 22 | 21 | 21 | 10 | 5 | 1,254,313 | 5,614 |
| Linked swapped question | 0 | 0 | 0 | 0 | 0 | 48 | 1,254,313 | 5,614 |
| Fixed first of each modality | 0 | 0 | 2 | 0 | 0 | 46 | 1,209,214 | 5,576 |
| Known text, diagnostic | 24 | 24 | 23 | 23 | 11 | 1 | 1,208,351 | 5,698 |

Rank the canonical records using BM25 on text, tables and image titles.
Global takes the top two. Split and follow use the known modality
constraint, starting at the highest non-image result, including tables.
Split takes the highest-ranked image. Follow prioritizes the longest
contiguous image title by word count in the verified first read, then
uses BM25 order for ties or no match. Swapped uses the other question
throughout and reproduces its exact reads. Fixed uses the first
non-image and first image in digest order. Known text supplies the
labeled text for read one and is excluded from blind comparisons.

On the 10-bank subset without repeated support digests, follow recovered
12/20 pairs and 4/10 banks. Direct split BM25 recovered 1/20 and no
banks. A joint reader must improve the first read or change the routing
policy to increase full hits here. All 16 correct first reads already
led to the required image. Report gains and losses against follow on
the same questions, including the eight first-read failures.

**Exploratory linked-title comparison.** All 24 support texts mention
the target image title, 22 mention no competing title and zero questions
mention the target title. After inspecting those links we added one flag
per non-image source at ingestion. Does it contain any image title as
a contiguous sequence of lowercase ASCII alphanumeric words? Choose the
highest BM25 flagged source if available, then run the same title follow.
This recovers six of the eight failed first reads and five full pairs
without losing any. By annotated intermediate modality, full hits move
from 14 to 15 of 15 for text and from 2 to 6 of 9 for image. Both first
read failures are in 838e2e. Question 2 in 8e320b misses the image even
given the correct text. On the 10-bank subset linked gets 17/20 and
8/10 banks. Report paired wins and losses against both policies.
Title links alone leave only three possible extra hits. Retrieval here
cannot establish reliance on pixels without a separate intervention.

#### Replay the frozen panel offline

Use [the pinned dataset directory](https://github.com/allenai/multimodalqa/tree/4dd14328c6d02a4daa357cc6032915a0b14602e3/dataset)
containing the original train, images, texts and tables gzip files.
Supply the [original image archive](https://github.com/allenai/multimodalqa/blob/4dd14328c6d02a4daa357cc6032915a0b14602e3/README.md)
or a ZIP subset retaining original filenames and bytes. The last argument
is the local processor snapshot directory named for the 8B revision above.

```sh
python -m atlas.benchmarks.native_multimodal_panel DATASET_DIR IMAGES_ZIP PROCESSOR_DIR
```

The [replay](native_multimodal_panel.py) reconstructs the 12 frozen
unions from the inventory hashes, checks source bytes, matches both
processor orders and recomputes the eight controls. It reads the committed
question hashes and verifies the supporting source sets against TRAIN.
It checks that the marked 10-bank subset contains 40 distinct support
digests. It does not repeat the original search for eligible banks.
No model weights or network calls are needed. The expected total is
384 verified source opens, including the known-text diagnostic.

Append `--transfer` for a metadata-only TRAIN check. Use individual
inventories with exactly one text and one image as labeled support.
Exclude any inventory sharing any source ID (including table) with
the frozen questions. Use all candidates without a token cap, breaking
BM25 ties by SHA-256 of visible body or title then source ID. Follow
gets 147/542 and linked gets 211/542 (67 gains, 3 losses). These
questions cover 367 tables and can share sources with each other.
This checks routing only, without verified opens or pixel access on
the additional inventories. It is exploratory training data.

#### One-bank 8B technical check

At `834a9048`, bank `7298b9` matched all three pinned digests (31 sources,
10 images, 3,438 tokens). Qwen3-VL-Embedding-8B used NF4 double
quantization and BF16 compute. Ten single-image passes supplied the
same visual features and three DeepStack levels to both attention
masks. Each row below covers 36 decoder layers. The attention column
is maximum sampled relative L2 error against the float32 reference.
Drift compares the first record's retained rows and pooled terminal
across masks, where causal attention has no earlier record to use.

| Order | Joint attention error | Isolated attention error | Maximum drift |
| --- | ---: | ---: | ---: |
| Forward | 0.002695 | 0.002933 | 0 |
| Reverse | 0.002854 | 0.003146 | 0 |

Both orders passed the 0.05 sampled error and 0.001 drift limits.
Capture took 127.8 seconds including pacing and readmission, excluding
model load. Peak sampled GPU use was 5,762 MiB at a peak temperature
of 65 °C across six bursts. The GPU lease returned to idle.
No query was encoded. This checks the capture path only. A quality
test still needs identical queries and read budgets across masks.

#### Reusable terminal maps and image-title control

The [map builder](native_multimodal_map.py) accepts an admitted donor,
processor, canonical IDs and records, the chosen bank pin and the same
guards as `capture_orders`. For `hidden=True` supply the matching
[hidden pin](native_multimodal_hidden.csv). This replaces every image
title with "Image" before tokenization and keeps text, tables and record
order intact. The offline replay above checks both conditions in both
orders, including exact equality of processed pixels. The hidden banks
span 3,144 to 4,030 tokens. Title removal can change absolute positions.
Compare joint and isolated within each condition. Text and tables can
still name entities, so hiding titles alone cannot establish pixel use.

One capture returns six maps. For each mask normalize each source's
4096-dimensional terminal vector separately in each order, sum the
aligned vectors and normalize again. Retain both individual orders for
diagnosis. The combined FP32 matrix costs 16 KiB per source per mask,
excluding metadata. No question enters the build.

```python
# Reuse a single CPU query terminal across every map.
ranking = maps["joint"].rank(query)  # all (source ID, cosine) pairs
reads = maps["joint"].read(sources, ledger, query)
```

The general ranking needs only the map and query. The paired benchmark
uses `Sources.bind(ids, records)` with original records for verification
and a fresh two-call ledger per arm. Select the highest-ranked non-image
and image before opening either, with canonical ties. No title follow
or lexical reranking. Score both supports together and count paired
wins and losses against isolated on the same questions. Report the
12-bank and 10-bank subsets separately, including order disagreement
and the eight failed Follow leads. This is a proposed quality protocol.
The technical check above produced no question scores.

#### Running the matched comparison after GPU admission

The [evaluation driver](native_multimodal_eval.py) takes one canonical
bank from `panel` and its matching row from `_csv("hidden")`. Complete
the offline replay first. The caller owns GPU admission, pacing, the
per-forward guard and teardown. Supply only question strings to the run.

```python
questions = [q for q, _, _ in cases]
result = run_bank(model, processor, pin, hidden, ids, records, questions, before=guard)
# Grade saved results after collection with the original panel.
rows = grade_bank(result, pin, ids, records, cases)
```

Before inference the driver checks both orders of both title conditions
and verifies identical vision inputs. It encodes each image once per
bank and reuses the merged and DeepStack rows across eight decoder
passes, hidden first. Each question gets one independent forward after
map construction, using the same attended terminal as the sources.
The fixed instruction is “Given a question, retrieve relevant sources
that help answer the question.” The processor replay covers 1,268
query tokens total (43–67 each). Across 12 banks the planned budget
is 142 image calls, 96 bank decoder calls and 24 question calls.

Each question gets two verified opens per map across two conditions
and six maps per condition (576 total opens). Keep source IDs private
in the JSON traces. Publish graded rows with the question hashes.
Positive delta means joint alone found both required sources, negative
means isolated alone succeeded. Compare against visible title baselines
as operational references since they have access to extra metadata.
The offline replay and CPU tests supply no 8B retrieval outcomes.

#### Resuming between banks

Use [Collection](native_multimodal_run.py) with a private directory
on a filesystem supporting hard links. Use one writer, a fresh directory
per approved pass and a stable run ID including the exact code revision
and model settings. Keep unrelated files and logs outside the directory.

```python
collection = Collection(folder, dataset, images, run_id=run_id)
i = collection.next_index()
if i < len(collection.jobs):
    # Only after resource admission for this bank
    args = collection.begin(i)
    result = run_bank(model, processor, *args, before=guard)
    collection.finish(i, result, telemetry)
```

Reopening verifies the contiguous prefix and returns the next bank.
Each checkpoint binds both input pins, source order, questions, prompt,
run ID and donor revision. Checksums detect accidental changes. An
interruption inside a bank, partial publication or a gap stops automatic
continuation. Inspect those files before deciding whether any work can
be repeated. The caller must still release resources on every exit.
Only call `collection.grade()` after all banks have finished.

An offline plumbing check replayed Linked and Follow through the two
trace slots, reopened after bank five, and verified all 48 graded rows
against the prior controls over 576 opens. This used temporary fixture
metadata and measured no model quality.

#### Using a map from another harness

[portable_joint_map.py](portable_joint_map.py) is a single-file JSON
lines client. A producer can export a terminal map from `build_maps`
once and share it privately with a harness. Record the exact encoder
revision, quantization, framing and query instruction in the runtime
identifier. The producer supplies the view label and runtime identity.

```python
from pathlib import Path
from atlas.benchmarks.portable_joint_map import export

blob, digest = export(maps["joint"], runtime=runtime_id, view="hidden/joint")
Path("bank.map").write_bytes(blob)
```

Keep the expected digest independently pinned to the active corpus
generation and view. Rebuild after edits. The file contains opaque IDs,
source sizes and digests, image flags, title hashes and normalized
embeddings. Treat it as private. It omits raw text, titles and pixels.
The format is one UTF-8 JSON header line followed by one 4,096-element
little-endian float32 vector per record in header order.

```sh
python -I -S atlas/benchmarks/portable_joint_map.py bank.map --digest "$DIGEST" --runtime "$RUNTIME"
```

Send one JSON object per line. For example, after search finds an
interesting text source, ask for nearby images without any encoder.

```json
{"anchor":"source-17","kind":"image","limit":3,"max_bytes":200000}
```

For a new question send `vector` instead of `anchor`, containing the
4,096 numeric coordinates of its matching query terminal. The client
returns candidates with IDs, scores, byte counts and SHA-256 digests.
It excludes the anchor and skips oversized results in score order.
Pass selected candidates to the harness's verified reader. Scores
are affinities and do not establish a factual connection. Search
remains available. The standalone reader scans every row per request.

CPU parity check on the public 2Wiki TRAIN NF4 8B cache, sorted by
cache filename, with the first 960 vectors as rows and the remaining
50 as numeric probes. All 50 ordered top eights agreed with the PyTorch
ranker. Maximum returned score difference was 3.11e-7 or less.
The isolated Python process took 10.62 seconds including startup and
JSON transport. This checks storage and ranking arithmetic only.

For repeated requests with NumPy installed, drop `-S` and add `--fast`
or pass `fast=True` to `Reader`. This uses a read-only view of the same
file bytes and double-precision dot products. The client recomputes
scores for returned rows and groups separated by at most 1e-10 using
the standard-library summation. Equal scores use original source order.

On one CPU thread, concatenate the six public 2Wiki TRAIN NF4 caches,
deduplicate by filename stem, sort by stem and normalize each vector.
Use the last 50 vectors as numeric probes against the first 5,844
(96,858,553 bytes including metadata). In one local run, time each
`plan(vector=...)` call excluding import, map loading and JSON transport.

| Scan | Median ms | 95th percentile ms | Load ms |
| --- | ---: | ---: | ---: |
| Standard library | 1,309.7 | 1,404.2 | 362.7 |
| NumPy | 22.7 | 39.0 | 64.7 |

Both clients returned identical plans on all 50 probes. All ordered
top eights matched PyTorch. This measures a warm full scan of cached
vectors on this machine. It excludes encoding, opening and answer quality.

#### Describing where paired hits change

After the entire run, pass the CSV from `collection.grade()` on standard
input to `python atlas/benchmarks/multimodal_attribution.py`. It checks
the 48 rows against the frozen questions and reports each title condition
separately for all banks, unique supports and failed Follow leads.

Following [independent review](https://github.com/dl1683/Latent-Space-Reasoning/issues/6#issuecomment-7750827951),
let jt and ji be joint text and image hits, it and ii the isolated hits.
Average the marginal change over the two possible replacement orders.
The text contribution is `(jt-it)*(ii+ji)/2`, the image contribution
is `(ji-ii)*(it+jt)/2`. Their sum is the change in full-hit rate after
averaging over questions. Opposing changes count cases where one
modality improves and the other worsens, leaving both arms incomplete.

These are descriptive shares of the observed outcome. For example,
substituting the existing Linked and Follow controls as a test fixture
splits the five added pairs equally between text and image, even though
only the first-read rule changed and neither policy scores pixels.
The report cannot establish visual reasoning or causal mechanisms.

#### Does navigating from one source recover missing evidence?

[Offline replay](embedding_anchor_navigation.py) on public 2Wiki TRAIN
pools six previously studied panels into one corpus of 4,800 passages
and 480 questions. Use the training paths and pinned 8B document and
question encoders from [embedding_2wiki](embedding_2wiki.py). Call
`rows, totals = replay(wiki, musique, docs, queries)` where docs returns
one vector per span and queries returns one vector per question. This
run reused cached independent NF4 8B vectors. Normalize spans, sum per
source and renormalize. Rebuild mentions across the entire pooled corpus.

All policies spend the first proposal on the highest question cosine.
Question continues that ranking. Anchor fills remaining slots by cosine
to the lead alone. Mentions prioritizes sources connected to the lead
in either direction by unambiguous multi-token title mentions, retaining
question order within both groups. Selection never sees support labels.
Success requires every supporting passage in the shortlist.

| Slots including lead | Policy | Complete / 480 | Gains vs question | Losses vs question | Any support beyond lead |
| ---: | --- | ---: | ---: | ---: | ---: |
| 2 | Question | 208 | 0 | 0 | 298 |
| 2 | Anchor | 22 | 8 | 194 | 57 |
| 2 | Mentions | 218 | 47 | 37 | 309 |
| 8 | Question | 315 | 0 | 0 | 412 |
| 8 | Anchor | 63 | 22 | 274 | 137 |
| 8 | Mentions | 364 | 51 | 2 | 452 |

The lead was relevant in 453 cases. At eight slots, Question, Anchor
and Mentions completed 299, 60 and 348 of those respectively. Among
the 27 wrong leads the counts were 16, 3 and 16. Anchor alone uniquely
completed just two cases beyond the union of the other two policies.
For 229 leads with links, Mentions raised full coverage from 96 to 145.
Across the six groups of 80, changes were +7, +11, +4, +8, +9, +10
at eight slots and +1, +6, −7, +2, +4, +4 at two.

As a post-hoc diagnostic, apply one shared random permutation of
destination IDs per trial to the symmetrized graph, preserving each
lead's edge count before removing self matches. Keep the question
ranking, lead and fallback unchanged. Over 100 draws with NumPy seed 27
the shuffled totals ranged from 156–157 at two and 308–309 at eight.

Keep the question active during navigation. Explicit connections merit
a comparison at eight slots. Nearest neighbors alone are a poor default
here. These counts concern shortlist coverage on reused training data.
They measure neither verified opens nor an advantage from joint encoding.
The frozen multimodal comparison uses separate data and policies.

#### Can compact pair embeddings improve verified retrieval?

[PairRows](embedding_pair_rows.py) builds a virtual row for each linked
pair of unit passage embeddings u and v. Its score is
`(q·u + q·v) / ||u+v||`. Store only the endpoint indices and reciprocal
norm. The 1,011 pairs in the pooled 2Wiki corpus add 12,132 array bytes
on top of the original dense map. The 101 MuSiQue pairs add 1,212.
No query or label enters that build.

Use the preceding public TRAIN inputs with `replay(wiki, musique, docs,
queries, matched=True)` and `transfer(musique, docs, queries)`. MuSiQue
uses the previously studied 80-question development slice of TRAIN
with 1,294 passages. Read whole redacted sources on disk and verify each
SHA-256. Question ranks by cosine with limits of 2 calls and 1,024 bytes
or 8 calls and 4,096 bytes. For every other policy additionally cap bytes
at what Question actually spent on that question. Skip oversized records.
Charge the same first affordable question lead to each arm.

Mentions prefers links incident to that lead. Pairs raises each
passage score to the maximum of its own and all incident pair scores.
Endpoint uses the higher individual question score on each edge instead.
Both consider the entire graph and break ties by question order.
Shuffled permutes the second endpoint of the upper triangle once
(seed 27) before computing pair scores. This preserves endpoint counts
but can produce self links or duplicate edges.

| Corpus | Arm | Complete at 2 | Complete at 8 | Wins/losses vs Question at 8 | Verified opens at 8 | Bytes at 8 | Irrelevant at 8 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2Wiki (480) | Question | 151 | 308 | — | 3,789 | 1,350,891 | 2,892 |
| | Mentions | 146 | 351 | 49/6 | 3,747 | 1,324,539 | 2,754 |
| | Pairs | 148 | 378 | 84/14 | 3,678 | 1,300,918 | 2,647 |
| | Endpoint | 146 | 388 | 90/10 | 3,701 | 1,305,607 | 2,663 |
| | Shuffled | 145 | 285 | 3/26 | 3,663 | 1,289,524 | 2,804 |
| MuSiQue (80) | Question | 22 | 57 | — | 619 | 268,007 | 477 |
| | Mentions | 24 | 60 | 3/0 | 618 | 267,167 | 473 |
| | Pairs | 24 | 55 | 4/6 | 603 | 260,736 | 463 |
| | Endpoint | 24 | 56 | 3/4 | 613 | 262,408 | 472 |
| | Shuffled | 22 | 52 | 0/5 | 599 | 261,107 | 467 |

These comparisons are exploratory. After seeing 393 complete sets for
Pairs vs 308 for Question on 2Wiki at the common eight-call cap, we
added Endpoint and imposed the tighter per-question byte control.
Pairs had spent 1,456,877 bytes in that initial run. At matched budgets
Pairs wins 8 and loses 18 against Endpoint on 2Wiki at eight. The gain
over Question fails to transfer to MuSiQue. At two calls the full
support sets fit the original caps for just 235/480 and 50/80 cases.
Keep the explicit link baselines in future comparisons. These results
do not justify replacing ordinary search or establish an advantage
from contextualizing the encoder.

#### Which misses can one-hop links reach?

Call `diagnose(list(map(len, bodies)), rows, links, questions, targets)`
on the inputs to `embedding_pair_rows.evaluate`. This post-hoc analysis
simulates whole-source costs from lengths. Question and Endpoint
completion indicators match all 560 earlier eight-call receipts.
No further payloads are opened. A linked miss means every missing
support has a direct title link in either direction to a passage
selected by Question. A feasible set fits with the same first lead
under eight calls and that question's actual byte spend.

| Corpus | Question misses | Feasible misses | Linked misses | Both | Endpoint recoveries | Endpoint losses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2Wiki | 172 | 150 | 123 | 106 | 90 | 10 |
| MuSiQue | 23 | 23 | 4 | 4 | 3 | 4 |

Every recovery fell in the feasible linked group. The fraction recovered
there looks similar, though MuSiQue has only four such cases. The chance
to recover through links differs sharply. Across all questions, the new
sources selected by Endpoint include 157 relevant and 507 irrelevant
passages in 2Wiki, displacing 16 relevant passages. On MuSiQue the
counts are 3, 57 and 4. Allowing the full 4,096 bytes brings Endpoint
to 402 and 57 complete sets. Removing the byte cap while retaining
the same lead and eight calls brings it to 424 and 60.

For misses outside that one-hop neighborhood, pool the eight closest
passages by 8B cosine from each selected source, excluding all already
selected or linked IDs. Compare with the same number of distinct new
IDs from the question ranking after identical exclusions. Measure
whether the new pool plus existing links covers all missing supports.

| Corpus | Misses outside links | New candidates in total | Neighbor coverage | Question coverage | Neighbor only |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2Wiki | 49 | 2,018 | 23 | 29 | 6 |
| MuSiQue | 19 | 539 | 9 | 12 | 1 |

These are candidate pools, often much larger than the remaining read
budget. All seven neighbor-only cases were feasible, but identifying
the right passages without labels remains open. Keep the question
ranking as a control for any learned expansion policy.

#### Learning question directions from linked sources

[Projection](embedding_question_projection.py) tests whether a reusable
source vector can learn to anticipate the questions its passage supports.
Call `replay(wiki, musique, wiki_docs, wiki_query, mu_docs, mu_query)`
with the same pinned public TRAIN paths and cached 8B span and question
encoders as the pair comparison. This fits a projection over frozen
embeddings. No encoder parameters change.

Fit on the first five 2Wiki groups (400 questions, 4,000 passages and
958 support assignments). Subtract the training passage mean from unit
source and question vectors and normalize again. Each support x supplies
one training target q−x. Plain uses x as its key. Joint concatenates x
and the normalized sum of its neighbors under the bidirectional heading
graph, using zeros for isolated sources. For training key matrix K and
target matrix Y solve `W = (K Kᵀ + I)⁻¹ Y`. At ingestion a new key k
and source x produce `unit(x + (k Kᵀ) W)`. Only a 4,096-wide row per
source is needed at query time. Permuted applies the same joint fit
after consistently relabeling test graph nodes with seed 27.

Freeze both fits and independently build two maps, the sixth 2Wiki group
(800 passages) and MuSiQue TRAIN development (1,294 passages). Exact
passage payloads and questions are disjoint across the three corpora.
Both evaluation groups have been examined in earlier experiments.
These results are exploratory. This smaller 2Wiki retrieval corpus
differs from the preceding 4,800-passage pooled experiment.

Keep the first affordable original question result. Each policy has
eight verified whole-passage opens and at most the original question
ranking's actual byte spend, capped at 4,096. Report complete sets out
of 80 on each corpus. Centered uses the training mean without fitting a
projection. Endpoint uses the original uncentered question scores.

| Arm | 2Wiki complete | Opens | Bytes | MuSiQue complete | Opens | Bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Question | 55 | 626 | 233,853 | 57 | 619 | 268,007 |
| Endpoint | 67 | 605 | 226,261 | 56 | 613 | 262,408 |
| Centered | 54 | 625 | 219,272 | 57 | 597 | 264,678 |
| Plain | 53 | 607 | 227,614 | 58 | 590 | 260,867 |
| Joint | 56 | 610 | 228,342 | 55 | 595 | 260,626 |
| Permuted | 55 | 618 | 221,811 | 57 | 596 | 261,080 |

Three fit questions and one sixth-group question had altered support
text after redaction. Counting the altered evaluation support as a miss
lowers every 2Wiki score by one. MuSiQue has no altered support.
Against Plain, Joint gains three and loses zero on 2Wiki, then gains
zero and loses three on MuSiQue. Against Permuted the corresponding
counts are 1/0 and 0/2. This fit provides no reliable case for adding
neighbor context. The objective rewards predicting a question from each
individual passage. It never penalizes selecting several passages that
cover the same part of a question. A future training comparison should
directly measure the value of an additional passage given prior reads.

#### Predicting remaining evidence after one verified read

[Remaining evidence replay](embedding_remaining.py) takes the same
arguments and disjoint fit and evaluation corpora as Projection. The
8B encoder stays frozen. The learned readout receives the question q
and the embedding a of its first affordable verified source. No oracle
lead or second encoder call. The first read is charged. Its identity
is predictable from the index, so this experiment does not establish
that a model can reason over newly read text.

For each unit source row x store n, the normalized sum of adjacent
unit rows on the bidirectional title graph, zero when isolated. With
four learned 4,096-coordinate weight vectors, score by
`x·(w0*q + w1*a) + n·(w2*q + w3*a)`, where * multiplies elementwise.
This is equivalent to a query-independent map with two rows per
source, `w0*x + w2*n` and `w1*x + w3*n`. The evaluated implementation
stores x and n so all arms can share them. Ranking can use the entire
bank without re-encoding any document.

On each of 400 fit questions remove the actual lead from the labeled
supports. Place equal target mass on all remaining supports. Fill a
64-source training pool with the highest question-ranked non-supports
excluding the lead. Use cross entropy with scores scaled by 30 plus
0.25 times mean squared deviation from initial weights (w0 ones, others
zero). Fit the four channel masks in parallel with Adam, learning rate
0.03, four epochs, batches of 16, NumPy seed 27. No evaluation selection.
Question fit uses w0, Lead adds w1, Graph adds w2 to w0, Joint uses all
four. Endpoint retains the preceding explicit higher-score control.

Test with all candidates, one frozen fit on both corpora, the preceding
eight-call cap and per-question byte limits. Each learned arm ranks
after opening the lead and excludes it from subsequent reads. The two
mismatch checks permute either the lead vector lookup or neighbor rows
with seed 27 while retaining the correct first open. Channel mean is a
post-hoc diagnostic replacing each learned Joint vector by its mean
without refitting. It does not evaluate a separately trained scalar model.

| Arm | 2Wiki complete / 80 | Opens | Bytes | MuSiQue complete / 80 | Opens | Bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Question | 55 | 626 | 233,853 | 57 | 619 | 268,007 |
| Endpoint | 67 | 605 | 226,261 | 56 | 613 | 262,408 |
| Question fit | 55 | 609 | 226,944 | 58 | 583 | 262,946 |
| Lead | 55 | 601 | 226,602 | 53 | 545 | 260,770 |
| Graph | 65 | 610 | 222,380 | 58 | 581 | 261,007 |
| Joint | 68 | 594 | 223,219 | 55 | 568 | 260,305 |
| Mismatched lead | 62 | 605 | 224,897 | 51 | 566 | 261,993 |
| Mismatched neighbors | 51 | 594 | 220,545 | 48 | 575 | 256,889 |
| Channel mean | 43 | 569 | 223,103 | 18 | 554 | 254,310 |

The replay used 10,617 verified opens. Scoring altered support as a
miss subtracts one from each 2Wiki count. Joint vs Endpoint wins/loses
4/3 on 2Wiki and 10/11 on MuSiQue. Joint, Graph and Endpoint each
complete 123/160 overall. Joint succeeds on nine cases outside the union
of Question and Endpoint, one on 2Wiki and eight on MuSiQue. Only three
remain unique when the other learned masks are included. This overlap
analysis is label-assisted. It does not supply a policy for choosing the
winner. Keep these exploratory TRAIN results separate from the native
joint encoder experiment and retain the explicit link control.

#### Portable conditional reader

[portable_remaining.py](portable_remaining.py) serves the trained text
readout with NumPy. Build once in the producer environment. Use the
matrix and graph from `embedding_anchor_navigation.prepare_corpus`
with canonical IDs aligned to the returned whole passage bodies.

```python
from pathlib import Path
from atlas.benchmarks.embedding_remaining import fit
from atlas.benchmarks.portable_remaining import export

weights = fit(train_bank)[-1]
blob, digest = export(ids, bodies, rows, links, weights, runtime=runtime_id)
Path("bank.npz").write_bytes(blob)
```

Pin the digest independently and bind the runtime ID to the query
encoder revision, configuration and framing. Keep the map private.
It includes opaque IDs, receipts, vectors, adjacency and learned
weights. Rebuild after corpus edits. A new question still requires a
matching 4,096-dimensional query vector.

```sh
python -I atlas/benchmarks/portable_remaining.py bank.npz --digest "$DIGEST" --runtime "$RUNTIME"
```

Send a JSON object per line with `vector`, `max_bytes`, `limit` and
`policy`. The reply's `candidates` list contains the first affordable
source or is empty. Open it from the harness manifest and verify its
length and SHA-256. Repeat the same request with `verified` set to an
object containing the source's `id`, `bytes` and `sha256`. The next
reply excludes that source and charges it against both limits.
The client checks receipt equality. It cannot verify an external read
or prevent repeated requests. The harness owns the ledger.

The default `endpoint` uses explicit links. Other options are `question`,
`joint`, `fused` and `question_fused`. Fused sums reciprocal ranks
`1/(8 + one_based_rank)` from Endpoint and Joint, breaking ties by
question order. Question fused substitutes the original question
ranking for Joint. Compute both complete rankings before excluding
the verified lead. No query-specific policy selection.

[Replay](embedding_remaining_replay.py) accepts the same six arguments
as the preceding experiment. The restored maps (26,505,994 and
42,833,562 bytes with numeric string IDs) reproduced every prior
Question, Endpoint and Joint completion, open count, byte count and
irrelevant count. The five policies used 6,067 verified opens in total.

| Arm | 2Wiki complete / 80 | Opens | Bytes | MuSiQue complete / 80 | Opens | Bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Endpoint | 67 | 605 | 226,261 | 56 | 613 | 262,408 |
| Joint | 68 | 594 | 223,219 | 55 | 568 | 260,305 |
| Fused | 69 | 606 | 224,475 | 59 | 592 | 260,565 |
| Question fused | 59 | 626 | 231,647 | 59 | 618 | 267,131 |

Fused gains 10 and loses 5 against Endpoint, gains 11 and loses 6
against Joint. Just one success falls outside the union of Question,
Joint and Endpoint. The post-hoc Question fused control ties Fused on
MuSiQue with five changes each way. This small pooled gain on reused
TRAIN panels does not justify a default change. Treating the single
altered evaluation support as a miss lowers all 2Wiki counts by one.

#### Sensitivity to the 2Wiki group held out of training

Run [the six-fold replay](embedding_remaining_folds.py) with
`replay(wiki, musique, docs, queries)`, using the pinned TRAIN files
and cached 8B 2Wiki encoders above. Each fold fits on 400 questions and
4,000 passages and serves a separate 800-passage map for 80 questions.
Rebuild heading links independently on each side. Reuse only per-source
encodings. Keep the readout, rank fusion rule, seeds, eight-open limit
and per-question byte caps unchanged. Fit sets overlap. All groups were
studied earlier, so this tests sensitivity to the split, not independent
generalization. The sixth fold reproduces the prior 80 per-question
outcomes, costs and alteration flags exactly.

For an additional control, the [existing BM25 index](joint_mteb_diffusion.py)
ranks the original question over all passages, with its own first lead.
Fill up to eight affordable sources using stable source order for ties.
Each method verifies complete payloads against SHA-256. [Fold results](embedding_remaining_folds.csv)
report Fused wins and losses against the named policy. Across 22,093
verified opens no arm exceeded the actual Question byte spend on any task.

| Policy | Complete / 480 | Opens | Bytes | Irrelevant opens | Fused wins / losses |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25 | 282 | 3,649 | 1,222,756 | 2,784 | 132 / 5 |
| Question | 329 | 3,786 | 1,327,741 | 2,847 | 85 / 5 |
| Endpoint | 404 | 3,698 | 1,299,398 | 2,638 | 17 / 12 |
| Joint | 389 | 3,531 | 1,265,379 | 2,496 | 26 / 6 |
| Fused | 409 | 3,655 | 1,277,226 | 2,588 | — |
| Question fused | 352 | 3,774 | 1,315,378 | 2,801 | 62 / 5 |

Fused minus Endpoint by group was −1, 0, +1, +1, +2, +2. Excluding the
original sixth group leaves 340 vs 337 with 13 gains and 10 losses.
Treating altered support as a miss subtracts one from every pooled
score. Just two Fused successes fell outside the union of Endpoint and
Joint. Only three questions had a support sharing zero case-folded word
tokens with the question under the BM25 tokenizer. Fused, Endpoint,
Question and Joint each completed two of those three. The small margin
over explicit links and sparse zero-overlap coverage leave the default
unchanged. This checks source navigation, not end-to-end answers.

#### Zero word overlap can still leave an explicit path

The six prior 2Wiki groups contained three questions with a whole
support sharing no word tokens with the query. Using
`embedding_sentence_audit.annotations` on the 476 unchanged questions
gives 30 with a zero-overlap annotated sentence. Requiring its title
to be disjoint too leaves 18. Words elsewhere in the same passage can
still make it retrievable.

The [stress panel](embedding_gap_panel.py) selects public TRAIN cases
by whole support, title included. Run `data, cases = panel(wiki, musique)`
then `evaluate(data, cases)` with the preceding dataset paths. Use
the existing BM25 tokenizer, case-folded Unicode word runs with no
stopword removal. Across 83,727 records in the pinned shard, 78,983
have distinct context titles and at least two distinct support titles
present in context. Of these, 740 have a zero-overlap support.

After excluding overlap with the prior six 2Wiki groups and MuSiQue
TRAIN development, 54 candidate questions retain an entirely new
inventory, including distractors. In ascending SHA-256 record ID order
take the first 40 passing the existing mutual exclusion checks. Keep
all ten original passages per case and pool them into a single bank.
The panel pins the question order, source hashes and support IDs.
All 40 matched the original sentence annotations. No passage needed
redaction. This is a label-selected stress test, not a prevalence
estimate for natural queries.

Build BM25 and the bidirectional heading graph on all 400 passages.
The two rankers see only the question and indexes. The linked arm
keeps the first BM25 lead and promotes each other passage to the
higher of its own score and its best neighbor's original score.
Break ties by BM25 order. Both get eight verified whole-source opens
and 4,096 bytes. Only 39 of the 40 evidence sets fit these limits.

| Method | Complete / 40 | Zero-overlap passages / 40 | Opens | Bytes | Irrelevant opens |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25 | 0 | 0 | 315 | 131,845 | 241 |
| BM25 with one-hop links | 32 | 37 | 318 | 128,640 | 189 |

Of 142 required passages, exactly 40 share no query words. In 38
cases that passage has a direct heading connection to another support.
The linked policy misses both unconnected passages. This panel can
check recovery through explicit links, but cannot resolve whether a
learned map discovers implicit connections. No encoder was run here.

## 2026-12-15 | Frozen 8B multimodal comparison

**Close zero-shot terminal cosine on Qwen3-VL-Embedding-8B.**
The [locked primary](https://github.com/dl1683/Latent-Space-Reasoning/issues/6#issuecomment-7751846982)
was whether joint encoding beats isolated encoding at retrieving both
required sources with titles hidden. Joint won three questions and lost
six. It recovered none of the three questions missed by the title-aware
Linked reference, even with titles visible. This small fixed development
panel measures source choice, not answer quality or all joint encoders.

Each of 12 banks supplied the same map for two questions. Each selection
opened one text and one image with verification. Paired counts banks where
both questions succeeded. Lexical controls have access to titles and are
context for the hidden comparison. Forward and reverse are individual
orders. Changed counts questions where the selected pair differed across
orders, even if both missed. The main scores use the two-order map.

| Condition | Full /24 | Paired /12 | Text | Image | Forward | Reverse | Changed | Irrelevant opens /48 | Bytes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Hidden joint | 8 | 0 | 17 | 9 | 6 | 4 | 24 | 22 | 1,074,161 |
| Hidden isolated | 11 | 2 | 18 | 14 | 11 | 11 | 0 | 16 | 1,146,665 |
| Visible joint | 8 | 1 | 17 | 12 | 5 | 8 | 22 | 19 | 1,129,362 |
| Visible isolated | 11 | 2 | 18 | 14 | 11 | 11 | 1 | 16 | 1,194,765 |
| Follow | 16 | 6 | 16 | 16 | — | — | — | 16 | 1,203,084 |
| Linked | 21 | 10 | 22 | 21 | — | — | — | 5 | 1,254,313 |

From private pair traces, reversing order changed 14 text and 21 image
choices for hidden joint versus zero of either for hidden isolated.
Visible joint changed 15 text and 19 image choices versus one text and
zero images for visible isolated. This instability matters for a reusable
corpus index. Same totals across conditions can mask different successes.

| Condition | Unique full /20 | Paired /10 | Unique text / image | Failed Follow leads full /8 | Failed leads text / image |
|---|---:|---:|---:|---:|---:|
| Hidden joint | 7 | 0 | 14 / 8 | 1 | 3 / 2 |
| Hidden isolated | 9 | 1 | 15 / 11 | 3 | 4 / 5 |
| Visible joint | 7 | 1 | 14 / 10 | 1 | 3 / 4 |
| Visible isolated | 9 | 2 | 15 / 11 | 2 | 4 / 4 |
| Follow | 12 | 4 | 12 / 12 | 0 | 0 / 0 |
| Linked | 17 | 8 | 18 / 17 | 5 | 6 / 5 |

Both conditions had three gains and six losses. Averaging the two ways
of replacing isolated selections with joint ones assigns −2.08 percentage
points to text and −10.42 to images in each condition. One visible case
changed correctness in opposite directions across modalities. This
accounting cannot establish pixel use. On unique supports the hidden
gain/loss counts were 3/5 and visible 2/4. On failed leads they were
0/2 and 1/2 respectively.

Run 9c1912dc20ffe60c24181dca241647d8c733be87-NF4-double-BF16-SDPA-MMQA-1
used the unchanged driver on ad68e037. All 12 checkpoints validated before
grading. 262 forwards (142 images, 96 decoder passes, 24 questions),
576 verified opens including order controls, 3,459.8 seconds summed bank
time including pacing, 151 monitored bursts on AC, peak 69 C and 6,048
MiB device usage. Maximum first-record drift 0, sampled SDPA error
0.004045. GPU released. No pixel follow-up triggered.

[Graded rows](native_multimodal_paired.csv) omit source IDs and payloads.
Reproduce the decomposition on PowerShell with
`Get-Content atlas/benchmarks/native_multimodal_paired.csv | python -m atlas.benchmarks.multimodal_attribution`.
