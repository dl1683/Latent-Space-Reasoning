# Evidence without shared question tokens or direct title mentions

The [two-search comparison](portable_search_session.md) had only six
zero-overlap supports. The previous 40-question 2Wiki stress panel had
38 direct title shortcuts. This new public TRAIN diagnostic tests a
more specific question. Can the harness find a required passage when
neither the question nor another support names it in an obvious way?

## Frozen selection

Use the pinned first 2Wiki TRAIN shard and MuSiQue-Ans TRAIN JSONL from
embedding_2wiki and native_musique_navigation. Select questions with at
least two supports and one whole support, heading included, sharing no
case-folded Unicode word tokens with the question. No stopword removal.

Exclude normalized questions and support titles or bodies seen in the
six previous 2Wiki groups, the 40-case gap panel, the first 512 MuSiQue
records by ID hash and the first 336 eligible MuSiQue records disjoint
from those 512. Interleave both datasets in SHA-256 record-ID order.
Earlier accepted supports and questions also enter the exclusion set.
Match titles against titles and bodies against bodies using case folding
and collapsed whitespace. This does not detect all paraphrases.

For each zero-overlap support reject direct title-in-body mentions
in either direction with any other support. Test contiguous tokens under
both Atlas and BM25 tokenization, including one-word names and the prefix
before an opening parenthesis. Check unchanged support bytes and require
that all gold passages fit eight calls and 4,096 bytes. The labels enter
selection and grading only. Keep remaining unchanged distractors after
excluding titles and bodies used by prior inventories and accepted
supports. Deduplicate identical sources and pool across questions.
This alters the distractor distribution. The resulting small bank is
for diagnosis, with no estimate of natural prevalence or transfer.

| TRAIN source | Gap candidates | Excluded by reuse checks | Direct mentions | Accepted |
|---|---:|---:|---:|---:|
| 2Wiki | 740 | 156 | 563 | 21 |
| MuSiQue | 94 | 80 | 4 | 10 |

229 sources, 95,463 bytes, 70 distinct supports, one zero-overlap
support per question. The SHA-256 of sorted source IDs, question and
support order, and dataset tags is pinned in embedding_unlinked_panel.
Only one gap has a compiled heading edge to any source in this bank.
That edge connects to a source outside the question's gold set.
Undetected aliases, indirect links and information in distractors remain
possible. Do not interpret a hit as proof of latent reasoning.

## Blind controls

Each policy gets a fresh eight-call, 4,096-byte ledger. Full coverage
requires verified reads of all supporting passages. BM25 uses stable
canonical order even for tied zero scores. Linked propagates BM25 scores
one hop across the existing bidirectional title graph, keeping the lead.
Feedback reads the first affordable BM25 source, verifies it, then adds
up to three highest-IDF non-query terms from its bytes to a second BM25
search at half weight. Both searches share the read ledger.

| Method | Complete /31 | Gap hits /31 | Opens | Bytes |
|---|---:|---:|---:|---:|
| BM25 | 0 | 0 | 239 | 102361 |
| Linked | 1 | 1 | 238 | 103113 |
| Feedback | 0 | 0 | 239 | 102405 |

The linked hit was the sole gap with any compiled edge. Feedback gave
three gap sources positive scores but selected none within budget.
These controls establish a lexical baseline only. No model outcome
has been measured here. An independent 8B retriever remains necessary
to isolate any additional contribution from a joint corpus representation.

Tokenizer-only preflight with the pinned Qwen3-VL-Embedding-8B processor
and native_text_control's document and question templates counted 29,129
document tokens and 1,204 question tokens. Longest frames were 619 and
50 tokens. The existing eight-input, 1,200-padded-token batch rule gives
36 document and four question batches, 31,099 padded tokens combined.
No truncation, model forward, GPU reservation or training was needed to
obtain these counts.

```python
from atlas.benchmarks.embedding_unlinked_panel import select
from atlas.benchmarks.embedding_gap_panel import evaluate

data, cases, panels, counts, pin = select(wiki, musique)
rows = evaluate(data, cases, feedback=True)
```

The [paired rows](embedding_unlinked_panel.csv) contain global zero-based
ordinals and aggregate read and coverage fields. Connected counts gap
sources linked to another support. Any heading counts gap sources linked
anywhere in the pool. Irrelevant counts reads outside the labeled set.

## A stronger lexical control at two scales

The three rarest terms from the first verified passage were all confined
to that passage on 25/31 questions. Only 12 of 93 expansion terms had a
posting elsewhere. A zero score for that feedback arm understates what a
harness can do with ordinary search.

Call `evaluate(data, cases, feedback=True, audit=True)` for the small bank
and repeat after adding the 6,094 earlier directory sources, keyed by
SHA-256 of served bytes plus .txt. Sort all IDs together, rebuild the
indexes and keep the same 31 questions and targets. The SHA-256 of the
concatenated sorted mixed keys is
`51f832effdd42677aec8f41e883145a516c1d9faff8bc791a12f0ceac2480fa6`.
All earlier small-bank fields reproduced. On the larger bank 39/93
expansion terms occurred elsewhere. Twelve leads had none.

The shared control restricts the original three expansion terms to
those with postings outside the lead. Passage instead issues the second
search with **all distinct lead words absent from the question and
present in another source**, without the original question. Spend one
read on its highest positive affordable new result, then resume the
original BM25 ranking. All reads share the original ledger. The methods
were proposed after observing the initial feedback failure.

| Bank | BM25 | Linked | Feedback | Shared | Passage | Passage calls / bytes |
|---|---:|---:|---:|---:|---:|---:|
| 229 sources | 0 | 1 | 0 | 2 | 12 | 230 / 104063 |
| 6,323 sources | 0 | 1 | 0 | 1 | 8 | 240 / 102956 |

Counts are verified complete sets out of 31. The eight larger-bank
passage hits were a subset of the original twelve. All twelve had a
correct first read and no compiled heading edge to the missing source.
The large-bank hits split six 2Wiki and two MuSiQue. Explicit token
overlap between passages remains a viable bridge even when a question
shares no words with a target. Include this control in any comparison
against latent routing. [Paired audit](embedding_unlinked_feedback.csv)
records positive scores separately from verified hits.

## Independent review: distinguish lead failure from bridge failure

Recomputed all 62 published rows in [the paired audit](embedding_unlinked_feedback.csv)
at `8234a1d0`, retaining both banks and all 31 questions. The existing
passage and linked controls have disjoint complete-set successes.

| Bank | Natural BM25 lead is gold | Passage score positive for gap | Passage completes | Either linked or passage completes | Neither completes, gold lead |
|---|---:|---:|---:|---:|---:|
| 229 | 26/31 | 31/31 | 12/31 | 13/31 | 13/31 |
| 6,323 | 23/31 | 30/31 | 8/31 | 9/31 | 14/31 |

All passage completions occur with a gold natural lead; 12/26 and 8/23
are conditional descriptive rates. In the larger inventory, 21 of the
22 questions missed by both controls still have a positive lexical
passage score for the gap. Positive is not top rank and is not proof of
sufficient evidence. Five and eight questions respectively start with a
non-gold lead; a wrong lead is not necessarily irrecoverable within the
budget. The union is an oracle diagnostic, not a policy or parity
threshold. The aggregate CSV does not identify exact lead sizes, target
ranks or all candidate identities.

Selection review: `select` checks title/body reuse, direct mentions and
unchanged support receipts before pinning; `evaluate` runs lexical
plans before mapping labels to target indices. The selection is
label-conditioned and modifies the distractor distribution; do not call
it a blind population estimate. For the enlarged inventory independently
check normalized title/body collisions and cross-inventory near-duplicates
(see H1-lite's containment rule), and report possible alternate valid
witnesses without dropping failures or changing the pinned panel.
No direct title mention does not exclude aliases, paraphrases or lexical
bridges. The above positive scores are a direct example.

Decision for the next separately admitted comparison: keep the natural
first read, its actual verified receipt and the remaining ledger fixed
for a bridge-only diagnostic; also report natural end-to-end results for
all 31 questions. Use the passage-only search, explicit-link control and
the same 8B question+verified-passage re-encoder
(`native_text_control.FOLLOW`) as strong comparators. Freeze the actual
read policy and preserve the first lead ID, not the most recent read
(see the `follow_id` result in [portable_search_session](portable_search_session.md)).
Record gap rank, all-support inclusion in the common shortlist, actual
verified opens, bytes outside labeled support, paired gains/losses and
answer quality separately. Do not choose a policy per case from labels.

A compressed directory trained over independently encoded rows is a
useful orientation component, not a jointly contextualized neural
world. The proposed 40 independent encoding batches qualify that
control only. To credit genuine joint-state value, use a separately
authorized retained joint representation with the same donor, source
inventory and fixed reader, compare against matched isolated state and
memory/transition-off arms, and test useful answer/evidence changes
under targeted interventions. The 29,129 independently framed document
tokens are not an exact joint-frame resource preflight. Do not reopen
the closed zero-shot cosine/MaxSim lines or launch a longer forward
under this panel's existing tokenizer-only receipt.

No new model inference, source corpus replay, training, or frozen
evaluation was performed for this review. The full-context qualification
on the earlier fit cases remains a separate prerequisite, not a new
requirement to expand that closed evaluation.

## Cross-inventory audit and frozen follow-up control

Following the review at b1282383, checked every source key against the
served bytes, verified the mixed key pin, and ran
`list(collisions(data, previous))` on 229 × 6,094 cross-bank pairs.
Zero normalized title matches, zero normalized body matches and zero
near matches, including all 70 supports. Split on the first newline,
case-fold and collapse whitespace. For H1-lite style containment use
BM25 word tokens and the intersection of distinct body word 5-grams
divided by the smaller set size, threshold 0.85 inclusive. Below five
tokens require equal token sequences. This screen cannot detect every
alternative witness or paraphrase. No exclusions or relabeling.

For the fixed-lead comparison, pin both sets of verified receipts and
actual follow-up strings in panel order. The ledger is live during
iteration only. Replay the generator afresh for each policy.

```python
groups = [[[r, prompt] for r, _, prompt in verified_leads(bank, [q for q, _ in cases])]
          for bank in (data, {**previous, **data})]
assert sha256(json.dumps([REVISION, FOLLOW, groups]).encode()).hexdigest() == (
    "81c6be8da15b4fde788c6a9e564bfd499ad769a3d830b08b5424b7aa6425dc51")
```

Use REVISION and FOLLOW from native_text_control, the same pinned
Qwen3-VL-Embedding-8B template and its untruncated batch rule. Only
26/31 leads agree across banks. A paired comparison must fix the lead
**within** each bank. No embeddings were generated in this preflight.

| Sources | Verified lead bytes | Gold leads | FOLLOW tokens | Longest | Batches | Padded tokens |
|---|---:|---:|---:|---:|---:|---:|
| 229 | 15,777 | 26 | 5,712 | 647 | 7 | 6,272 |
| 6,323 | 13,350 | 23 | 5,053 | 647 | 6 | 5,662 |

For a separately authorized run, freeze the following before looking
at outcomes. Encode every document with the same DOCUMENT template,
including the older distractors. Do not mix span sums and whole passages.

* Bridge only. Start every arm from the same natural BM25 receipt and
  ledger. Rank all remaining sources by original question BM25,
  one-hop linked scores, passage BM25, independent QUESTION cosine or
  FOLLOW cosine. Break ties in sorted key order. Record the one-based
  gap rank and coverage of remaining supports in each top 128. Take
  the first affordable candidate in the full order (positive only
  for passage), then resume original BM25, skipping prior reads.
* End to end. Keep existing passage and linked policies. For independent
  dense retrieval use QUESTION cosine for the first affordable read,
  then either the same order or FOLLOW cosine from that actual receipt
  for all remaining reads. Separately compare graph and directory via
  the one-search reuse policy, each with its own first read. Keep the
  original lead fixed via follow_id. Different leads require new prompts.
* Keep all 31 cases and 8 calls / 4,096 bytes including the lead. Report
  gap and full hits, paired changes, verified calls, total and off-target
  bytes. Keep answer grading separate. No tuning, joint-state attribution
  or model launch follows from this preflight.

## Fixed first read and competition from new sources

Following the independent review, replayed the frozen bridge-only
controls. Call `bridge_audit(bank, cases, reference=data)` from
embedding_gap_panel with the original 229 documents as data, first
on that bank and then on the mixed inventory. Join the [186 rows](embedding_unlinked_bridge.csv)
by bank, ordinal and method. Each control independently verifies the
first source and spends at most one proposal before resuming question
order. The original BM25 and passage controls reproduce all earlier
opens, bytes, gap hits and complete sets per case. Linked here gets
one proposal with canonical key ties. The earlier end-to-end linked
policy reranked the entire tail and retained BM25 order within ties.
Its one complete set in each bank does not survive the one-proposal rule.

| Sources | Proposal | Positive gap score | Gap in top 3 with positive score | All remaining supports in top 128 | Full /31 | Off-target bytes |
|---|---|---:|---:|---:|---:|---:|
| 229 | Question | 0 | 0 | 5 | 0 | 80,896 |
| 229 | Linked | 1 | 1 | 4 | 0 | 80,896 |
| 229 | Passage | 31 | 20 | 27 | 12 | 77,850 |
| 6,323 | Question | 0 | 0 | 0 | 0 | 83,668 |
| 6,323 | Linked | 1 | 1 | 1 | 0 | 82,644 |
| 6,323 | Passage | 30 | 9 | 18 | 8 | 81,601 |

Top 128 includes zero scores in key order. The five small-bank
question inclusions illustrate the risk of counting tie placement as
retrieval. Rank excludes the verified lead. Top three is a diagnostic,
with no extra opens. The proposal policy and questions remain fixed.

For each mixed-bank passage ranking, count new sources ahead of the
gap. Subtracting that count from rank keeps the mixed-bank statistics
and removes new competitors from the ordering. This retrospective
comparison never enters the reader.

| Lost completion ordinal | Same lead | Mixed rank | Added sources ahead | Rank among original candidates |
|---|---|---:|---:|---:|
| 3 | Yes | 6 | 5 | 1 |
| 12 | Yes | 5 | 4 | 1 |
| 23 | No | 5,293 | 5,098 | 195 |
| 25 | Yes | 2 | 1 | 1 |

All four previously ranked first. Across all eleven losses from the
top three, eight kept the same lead and remained in the top three
among original candidates. Three changed leads. For ordinal 23 the
new query and corpus statistics both changed, so their individual
effects are unresolved. The practical target is to distinguish the
right continuation among similar candidates while preserving existing
successes. No case-specific routing or rank cutoff was fitted.

For matched future scores, pass a `scorers` dictionary of callbacks.
Each receives sorted source IDs, the question, the natural lead ID
and its verified bytes and must return aligned finite scores. Each
uses a fresh ledger and the same original tail. No embedding model
ran in this replay.
