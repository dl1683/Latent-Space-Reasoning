# An optional decision index for evidence routing

A harness supplies a known lead. At build time each span is treated
as a possible origin. A local causal model scores option letters for
its neighbors twice, reversing their order the second time. Average
the corresponding logits and keep only the ordered destination IDs.
Serving follows the first unvisited link. The index does not retain
questions, model weights, scores, or text. Any edit requires a rebuild.

## Example

Use an authorized current Atlas snapshot, verified source bytes, a
trusted left-padding tokenizer, an admitted eval model and an existing
embedding ranker on the same generation. The harness enforces resource
limits before each model call. This example accepts up to 154 tokens
per sequence, the maximum used in the ordinal experiment.

```python
from atlas.benchmarks.embedding_decision import option_scores
from atlas.benchmarks.embedding_decision_index import DecisionIndex
from atlas.benchmarks.verified_opens import OpenLedger

def score(pair, letters):
    return option_scores(model, tokenizer, pair, letters, device=device, max_tokens=154)

routes = DecisionIndex.build(
    atlas, directory, sources, tokenizer, score, max_tokens=154,
    candidates=lambda pointer, k: rank.neighbors(pointer, k=k),
)
blob, proof = routes.export(runtime_sha256=runtime)
# Store proof separately. On restart, restore against the same authorized manifest.
routes = DecisionIndex.restore(loaded, directory, blob, receipt=proof, runtime_sha256=runtime)
order = routes.plan(lead, steps=2)
pairs = routes.read(OpenLedger(paths, 3, 3072), question, lead, steps=2)
```

The returned order includes the lead. The ledger may skip unaffordable
spans. Only use the verified pairs as evidence. Runtime identity must
cover the model, tokenizer, prompt, candidate selection, and inference
settings. Keep derived data private. The receipt checks integrity against
a separately trusted value. It does not grant access.

For at most five spans, omit the candidate callback to score all other
sources. For larger collections supply at most four cross-source
pointers per origin. This bounds the option list, but a relevant span
missing from that shortlist cannot be selected. Dense neighbor search
can itself require quadratic build work. The table has four 16-bit
slots per span up to 65535 spans, then four 32-bit slots. This excludes
Atlas, the pointer lookup, candidate index and model costs. A singleton
choice is kept automatically. There is no learned abstention.

## Frozen ordinal experiment

[Input freeze](https://github.com/dl1683/Latent-Space-Reasoning/commit/d9f0dcde68b3b3d143ad47c8e189c7fcfe2564dd).
Use embedding_decision.panel with Qwen3-8B revision
b968826d9c46dd6066d109eabc6255188de91218 in NF4 double quantization,
BF16 SDPA, thinking disabled. Check DIGEST before scoring the 640
prompts in batches of four, using option_scores with the returned
letter IDs. Supply the resulting array and the 8B native endpoint
rows from embedding_reference.capture to embedding_decision_replay.evaluate.
The evaluator verifies all prompt IDs when rebuilding each saved table.

The 64 previously examined synthetic snapshots are eight templates,
two subjects, two values and two assignments per template. Each
snapshot contains five records. Every record is scored against all
four alternatives, without a question, candidate role labels or a
comparison snapshot. Evaluation starts at a known edited record and
requires the exact ordered path. Reversal success requires correctness
on both assignments for the same template, subject and value. These
are correlated observations. This does not measure initial retrieval,
generalization, or an equal-compute comparison with embedding similarity.

## Results

| Method | First / 64 | Full path / 64 | First both ways / 32 | Full both ways / 32 |
|---|---:|---:|---:|---:|
| Native endpoint cosine | 33 | 0 | 7 | 0 |
| Stable option order | 26 | 16 | 0 | 0 |
| Reverse option order | 32 | 14 | 4 | 0 |
| Mean logits | 34 | 17 | 4 | 0 |

The two option orders disagree on the first decision 28/64 times.
Mean logits win 16 and lose 15 first decisions against native cosine.
The selected first record was always one of the two direct records.
Only 31/64 walks reached a second record of the right type. Across
32 paired comparisons per factor, the first choice changed six times
with assignment, six with subject, and zero with the unrelated value.
The right answer changes in all 32 assignment comparisons. **Do not
use this rule as the default.** Completing 17 walks does not establish
that the index follows the changed relation.

All 64 tables were serialized, restored against a reloaded Atlas, and
checked against the original scored paths. The restored reader verified
192 opens totaling 11071 bytes, including each starting record. The
table payloads totaled 2560 bytes. Model scoring used 96560 unpadded
tokens and 55.13 seconds summed over batches including tensor transfers,
excluding loading, prompt creation, thermal checks and cooldown. Peak
PyTorch allocation was 5989 MiB. No inference at read time.

## Incoming links

Set `incoming=True` at build time to rank sources that point *to*
each record. First merge the two option orders, then apply log softmax
within each origin. Keep up to four highest incoming scores per
destination. Empty rows abstain. An origin with only one candidate
does not cast a vote. The stored arrays and serving code are unchanged.
Include direction in the attested runtime identity. A local preference
over a weak shortlist may appear stronger than one over a strong list.

This is an exploratory readout selected after examining the ordinal
scores. We also checked the product, maximum and arithmetic mean of
the forward and backward probabilities (23, 21 and 22 complete paths
respectively). Using incoming links alone gave 38/64 correct first
decisions and 26/64 complete paths. Both orientations were correct on
13/32 first decisions and 5/32 paths. Against forward mean logits this
gained 16 paths and lost seven. The first choice changed for 22/32
assignment reversals, 8/32 subject changes and 3/32 value changes.
The last effect is undesirable. Restoring the incoming tables reproduced
the independent transpose calculation over 192 opens and 10597 bytes.
Use `embedding_decision_replay.evaluate(..., incoming=True)` to repeat.

## Sparse shipping networks

The [shipping networks](embedding_shipping.md) have 24 records each.
Using embedding_incoming.panel, fuse the top 16 by TF-IDF and by
centered independent embedding cosine. Retain four candidates per
record. The [prompt freeze](https://github.com/dl1683/Latent-Space-Reasoning/commit/35029ee2)
uses the same decision model as above. Check DIGEST before scoring
192 prompts in batches of four with a limit of 167 tokens each.
The inputs use 30976 tokens and the active batch time was 17.35 s
(5994 MiB peak allocated). Use the four shipping capture dicts keyed
by seed and the [192, 4] option logits for evaluate and query_replay.

Given the correct lead, forward routing completed 25/32 ordered chains,
incoming 15/32 and walking the raw shortlist zero. Both required edges
were in the outgoing candidate graph in 32 cases and in its transpose
in 16, before pruning incoming lists to four. Thus the candidate graph
alone ruled out half the incoming paths. These are the same networks
used in development, not a held-out evaluation.

In an exploratory end-to-end replay, take the first centered fusion
result for each question. Follow up to two links from that result,
then resume the original ranking, skipping duplicates. All methods
verify the same number of opens. The phrase control uses PhraseGraph
in descending edge order. The restricted control allows only edges
also present in the exact four choices supplied to the decision model.

| Method | Complete at 3 opens | Bytes | Complete at 8 opens | Bytes |
|---|---:|---:|---:|---:|
| Centered fusion | 1/64 | 9918 | 32/64 | 26126 |
| Forward decisions | 57/64 | 9678 | 57/64 | 26057 |
| Incoming decisions | 30/64 | 9817 | 47/64 | 26084 |
| Phrase walk | 64/64 | 9712 | 64/64 | 26080 |
| Restricted phrase walk | 64/64 | 9712 | 64/64 | 26080 |

The phrase walk needs no additional model after the initial search.
The synthetic data repeat unique ship and depot names across adjacent
records. This favors lexical links. The result supports keeping a
multi-step phrase walk as a control in future experiments. It gives
no reason to deploy a decision model for these networks. The numbers
measure verified evidence coverage only, not generated answers.
