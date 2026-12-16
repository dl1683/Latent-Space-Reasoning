# Carry a verified lead across two searches

The [portable directory](portable_directory.md) normally removes opened
sources before choosing routing seeds. That also drops the first source's
title links. When continuing the same question, use the last receipt as
one of the eight routing seeds and the starting point for read planning.
The reader still excludes every prior receipt from the vector gathers
and returned candidates. The host remains responsible for verifying
opens, retaining the ordered receipts and enforcing the total budget.

```python
lead, = send(dict(vector=q, search=first_hits, limit=1, max_bytes=4096))["candidates"]
body = verified_open(lead)
next_hits = search_again(question, body)
rest = send(dict(vector=q, search=next_hits, opened=[lead], follow_last=True,
                 limit=7, max_bytes=4096-len(body)))["candidates"]
```

This example assumes an affordable first result. Check for an empty
response or error before proceeding. The flag defaults to false because
the most recent source might be unrelated to a new question.

## Controlled replay

Same 560 familiar TRAIN questions over 6,094 sources as the directory
experiment. Each condition runs its own two BM25 searches and one
eight-call, 4,096-byte ledger per question. On turn one open one source
and verify it against the snapshot. Add up to three highest-IDF distinct
tokens from the returned bytes absent from the question, breaking ties
alphabetically, each with weight 0.5. Search again and spend only the
remaining budget. No model-generated answers. The original 8B question
vector stays fixed. Each search returns up to 128 positive matches.

* BM25 follows lexical order. Dense reranks those hits by 8B cosine.
* Graph uses the BM25 order with remaining positions in canonical order,
  scores 96 rows then 32 more with title expansion, and plans title-aware
  reads. It never scores the compressed codes.
* Directory interleaves the same type of search hits with the compressed
  code ranking before the same 96 + 32 reranking and read planner.
* Follow means the last receipt anchors both title expansion and planning
  on turn two. Without it, that source only enters the exclusion set.

These policies share search and read caps. Exact vector work differs
from BM25 alone, and different first reads can change second-search
posting counts. Compare graph with directory to isolate the additional
code ranking. The graph control still uses the map's explicit links.

| Policy | Full 2Wiki /480 | Full MuSiQue /80 | Total /560 | Supports /1315 | Zero overlap /6 | Calls | Bytes |
|---|---:|---:|---:|---:|---:|---:|---:|
| BM25 | 280 | 19 | 299 | 944 | 0 | 4381 | 1670679 |
| Dense | 317 | 44 | 361 | 1040 | 0 | 4390 | 1637941 |
| Graph | 329 | 48 | 377 | 1096 | 3 | 4380 | 1684171 |
| Directory | 323 | 50 | 373 | 1089 | 4 | 4376 | 1661351 |
| Graph + follow | 389 | 51 | 440 | 1179 | 5 | 4351 | 1685135 |
| Directory + follow | 383 | 52 | 435 | 1172 | 5 | 4348 | 1660140 |

Directory + follow gained 72 complete sets and lost ten versus directory
without the anchor. Its full-set decisions matched the earlier one-search
hybrid on every question. The second search provided no demonstrated
full-set advantage here. Against graph + follow, directory + follow gained
ten and lost 15. Eight of those wins were also missed by dense and BM25.
The strongest aggregate result came from explicit links and search.

Zero overlap uses disjoint sets of case-folded Unicode word tokens in the
original question and entire annotated source, including its heading.
Only six question-source pairs qualify. Both follow policies recovered
the same five. This is too little evidence to establish generalization.

## Reproduction

Use the mixed inventory, original questions and source order in
[portable_directory_replay](portable_directory_replay.py). Call
portable_search_session.replay with the ordered SHA-256 IDs, corresponding
bodies, pooled rows, globally compiled title graph and cases of
(panel, ordinal, question, query vector, set of global target positions).
The runtime string used here was `cached-vl8`. Cases are graded after
all six plans have executed. [Paired outcomes](portable_search_session.csv)
contain only public panel ordinals and metrics. Off counts bytes outside
annotated sources. New zero counts zero-overlap supports absent from
dense. Unique zero excludes those found by BM25, dense or graph + follow.

## Verified passage search as a second query

After the [31-case audit](embedding_unlinked_panel.md), run the same
560 questions with `bridge=True`. The second search uses all distinct
terms from the verified first read absent from the question with postings
in another document. From the top 128 results open the highest positive
affordable new match, if any, within the existing budget. Resume first
search hits for the remaining plan. Follow uses the **most recent**
receipt, so taking that extra result changes the routing anchor too.
This compares two complete policies, without isolating either effect.

| Policy | Prior full | Passage full | Gains/losses | Passage postings |
|---|---:|---:|---:|---:|
| BM25 | 299 | 320 | 33/12 | 20708635 |
| Dense | 361 | 381 | 32/12 | 20802851 |
| Graph | 377 | 403 | 47/21 | 20819945 |
| Directory | 373 | 397 | 46/22 | 20816774 |
| Graph + follow | 440 | 403 | 10/47 | 20819945 |
| Directory + follow | 435 | 395 | 15/55 | 20816774 |

The stronger lexical comparison increases search work at unchanged
search-call and read caps. BM25 and dense now each find two of the six
zero-overlap sources. The four graph-based variants find five each.
Keep the original follow policy as the reference. An unconditional
passage read hurt both anchored variants. These are cached 8B development
results, without answer grading. Join the [passage rows](portable_search_bridge.csv)
to the earlier rows on panel and ordinal.

## Choosing the lead independently of read order

Keep the original search hits and ask the map for another plan after
opening a lead. A host that later opens a side result can keep following
the lead through Python or JSON lines with the same request fields.

```python
rest = send(dict(vector=q, search=first_hits, opened=[lead, side],
                 follow_id=lead["id"], limit=6,
                 max_bytes=4096-lead["bytes"]-side["bytes"]))["candidates"]
```

Use either `follow_id` or `follow_last=True`. The reader requires a
matching snapshot receipt for the chosen ID. Only the host can establish
that the bytes were actually read. Both sources stay excluded.

Run `replay(..., anchor_study=True)` for the [paired rows](portable_search_anchors.csv).
Expanded and latest reproduced both prior files on all seven shared
metrics per question. The remaining three rows after expanded all score
the same passage query and reuse the original question ranking. Ignore
discards the proposal, first opens it if possible and retains the lead,
and latest changes the lead to the newest receipt. Wins and losses compare
full support recovery with the preceding row in each column.

| Mode | Graph /560 | Wins/losses | Directory /560 | Wins/losses |
|---|---:|---:|---:|---:|
| Expanded | 440 | – | 435 | – |
| Ignore | 439 | 0/1 | 435 | 0/0 |
| First | 427 | 9/21 | 420 | 11/26 |
| Latest | 403 | 6/30 | 395 | 6/31 |

On this path the extra read costs the directory 15 net completions,
then switching leads costs 25 more. All eight conditions recover five
of six zero-overlap supports. The compressed ranking still trails the
graph control overall.

For a lower-cost reference, call `session(..., bridge=True, bridge_mode="reuse")`
with either follow arm. Skipping passage search reproduced the ignore
source sets, calls and bytes for every question in both arms. Each used
7,344,025 BM25 posting visits versus 14,695,278 for expanded directory
and 14,695,238 for expanded graph. This measures lexical work only.
Both routing passes still run. These familiar TRAIN questions cannot
establish blind answer quality or generalization to unlinked evidence.

## Should the lead spend a read on a corpus-adjusted neighbor?

Rejected for automatic use. The experiment began before review b1282383
on the existing 560 cached development cases only. No new forward pass.
Run `replay(..., association_study=True)` for the [paired outcomes](portable_association.csv).
Base reproduces every graph ignore row on full sets, support hits,
zero hits, calls, bytes and off-target bytes, with the second search removed.

Fit one positive partner per source, excluding itself and title links
in both directions. Compare cosine on unit rows, cosine after centering
and renormalizing (X), and cosine in the metric inverse(I + XᵀX).
The latter discounts directions common across the corpus. Its CSV
prefix is joint, meaning a corpus statistic on independent vectors.
It does not encode the sources together in the donor model. The offline
diagnostic materializes a quadratic matrix and stores one int32 per
source per arm for lookup. No query or label enters partner fitting.

Keep the verified lead and first graph continuation, offer the lead's
partner third only if absent from the plan, then fit the original tail
in the remaining budget. If the proposal is unaffordable, skip it.

| Rule | 2Wiki /480 | MuSiQue /80 | Full /560 | Wins/losses vs base | Off-target bytes |
|---|---:|---:|---:|---:|---:|
| Base | 388 | 51 | 439 | – | 1,097,922 |
| Cosine | 382 | 54 | 436 | 5/8 | 1,089,030 |
| Centered | 381 | 53 | 434 | 3/8 | 1,096,074 |
| Corpus-adjusted | 379 | 53 | 432 | 4/11 | 1,086,127 |

All find five of six zero-overlap supports. Changing 3,129 of 6,094
partner choices relative to cosine did not improve coverage. Lower
off-target bytes accompanied fewer reads. Keep the graph control.
