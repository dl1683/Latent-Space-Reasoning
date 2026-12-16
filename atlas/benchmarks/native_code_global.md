# Global first choices for cross-file navigation

[Code](native_code_global.py) implements the earlier
[global competition design](embedding_map_session.md#global-competition-across-whole-code-files).
The [restricted trace replay](native_code_reverse.md) has no scores for
files outside each four-file bank. It cannot supply the global ranking.

## Reproduced without inference

Use a local fast tokenizer for Qwen3-VL-Embedding-8B at
2c4565515e0f265c6511776e7193b22c0968ddc7.

```python
from atlas.benchmarks.native_code_global import prepare, evaluate, batches

panel = prepare(tokenizer)
assert sorted(i for ids, *_ in batches(panel) for i in ids) == list(range(343))
control = evaluate(panel, {})
```

Start from 118 files at 502db813. Exclude the native_facet_framing
test fixture containing a control token and its module. Keep complete
module/test pairs whose framed spans fit together in 2,900 tokens.
This selection deliberately favors paired files. The retrieval
algorithm gets no pair labels. The resulting 70 files have 262,438
bytes across 343 spans, 73,494 framed tokens and 66,977 content tokens.
Pair files by content overlap following the earlier design. There are
34 two-file groups and two singleton files. The longest group has
2,891 tokens. Eleven of the 17 graded tasks have their endpoints
in the same group. Six cross groups.

The [lexical control](native_code_global_control.csv) uses the same
global test-name ranking for every symbol policy. Forward follow-up
matched 2/17 at 27,085 bytes total, reproducing the prior measurement.
Both directions also recovered two, reverse alone zero. Each question
gets two verified opens within 2,048 bytes. Both successes were in the
eleven grouped cases. This measures code navigation on familiar public
development prompts. It supplies no evidence of an 8B improvement.

## Pending comparison

Inside a separately reviewed 8B runtime, call
`results, audit = run(tokenizer, model, before=watchdog)`. The host
owns resource admission, model loading, pacing and the per-forward guard.
There is no automatic launch. Budget 155 forwards for 17 independent
questions, 34 groups in two orders with and without cross-file visibility,
and two independent singletons shared by both conditions. Retain only one
group's content rows at once. The four float32 views at 2,900 tokens
occupy at most 190,054,400 payload bytes before temporary allocations.
This excludes donor memory, attention workspace and query states.

Each group's two records are whole files. Reverse files while preserving
span order inside each file. Joint and isolated passes use identical
positions and tokens. Check sampled attention error and boundary drift
with the pilot tolerances. Score each span against every question by
mean token MaxSim. Scatter scores back into global digest and offset
order before selecting any lead. No group shortlist or test-only filter.
Report both orders and their score average. Rotate questions only for
the first choice in the negative control. Keep actual question text for
tie breaking on the second read. Grade a complete caller and its matching
definition after verified reads. Report all tasks once, grouped and
separated results, and endpoint coverage on the first read.

Use bidirectional follow-up as the main comparison with forward-only
and reverse-only diagnostics. Compare joint to file isolation on the
same fixed groups. The two singletons have no cross-file context in
either arm. Group selection is lexical and may help both arms. A global
8B lead still requires new inference because the old traces are partial.

## Which files should share context?

The [packing comparison](native_code_packing.py) asks how many labeled
file pairs could exchange information in a joint forward. It uses only
the tokenizer and public source text. Run `compare(prepare(tokenizer))`
with NetworkX 3.6.1. The stand-alone `pack(files, costs, pairs=34,
method="combined")` takes digest-ordered byte strings and their exact
framed token costs. It returns file index tuples. No paths, question
text, task IDs or AST labels enter matching.

Build an edge for every fitting file pair. Maximize total affinity
with integer weights rounded at 1e-9 precision. Two dummy vertices
absorb the unpaired files in a perfect matching. Every layout has
34 pairs and two singletons. Fixed variants require the original
singletons. Dense matching is intended for bounded inventories.

Terms uses the original squared-IDF cosine. Identifiers uses the same
cosine on case-sensitive ASCII identifier spellings. Symbols counts
shared function definition and call spellings in opposite files,
weighting each name by the reciprocal number of defining files. Combined
adds terms and symbols. It was tried after seeing their separate results.
The symbol heuristic also matches strings and comments and can miss
aliases. The task construction favors direct named calls.

| [Layout](native_code_packing.csv) | Module/test pairs together /35 | Graded pairs together /17 | Corpus token passes | Sum of squared lengths across passes |
|---|---:|---:|---:|---:|
| Original greedy | 25 | 11 | 281,301 | 611,344,949 |
| Terms or identifiers | 25 | 12 | 282,759 | 615,265,041 |
| Terms or identifiers, fixed | 23 | 11 | 281,301 | 611,141,133 |
| Symbols | 30 | 14 | 290,985 | 647,586,933 |
| Symbols or combined, fixed | 28 | 13 | 281,301 | 607,483,261 |
| Combined | 31 | 16 | 286,443 | 625,815,617 |

All layouts cover 73,494 framed tokens once and peak at 2,891 per
group. The last two columns count four passes per pair and one per
singleton for the planned comparison, excluding questions. Squared
length is a proxy for attention work. Neither column measures runtime.
Rows sharing a result above had identical group memberships.

At equal token passes, symbol matching brings four previously separated
tasks together and separates two previously grouped tasks. Letting
combined matching choose its singletons leaves only native_second apart.
This exploratory result does not change the original comparison or
show better retrieval. Hold layouts identical between joint and isolated
encoding to separate the effect of group selection from attention.

## Do the groups help a harness find the evidence?

Run [native_code_group_route.replay](native_code_group_route.py) on
`prepare(tokenizer)`. This is a lexical control using the pinned 8B
tokenizer for file packing. It has no model scores. For each distinct
within-word lowercase ASCII question 4-gram, give each containing span
log(344 / (1 + span frequency)) credit. Take the maximum per feature
across spans within a file or group, then sum. Break ties by earliest
span. Pick the best global test-name match within the winning set.
The second read can follow symbols in either direction across all 70
files. Only verified coverage of both matching intervals earns credit.
Every arm uses two reads and at most 2,048 bytes per question.

The normalized control divides the pooled score by the square root
of distinct group 4-grams, floored at one. It was added after examining
the raw scores. Short drops the shared instruction during group
selection. Rotation uses the preceding short question, wrapping around.
Test-name ranking always sees the real full query. Symbols keeps the
original singleton files. Combined can change them.

| [Selection](native_code_group_route.csv) | At least one right file /17 | Both files in winner | Endpoint on first read | Verified pair | Total bytes |
|---|---:|---:|---:|---:|---:|
| Full, single | 4 | 0 | 0 | 0 | 28,550 |
| Full, greedy | 5 | 2 | 2 | 2 | 27,560 |
| Full, symbols | 5 | 4 | 3 | 3 | 29,204 |
| Full, combined | 5 | 4 | 3 | 3 | 30,076 |
| Short normalized, single | 9 | 0 | 5 | 4 | 28,529 |
| Short normalized, greedy | 10 | 6 | 4 | 4 | 28,355 |
| Short normalized, symbols | 9 | 7 | 5 | 4 | 29,503 |
| Short normalized, combined | 9 | 8 | 5 | 4 | 29,588 |

All rotated arms matched zero pairs. Short normalized combined had
16 pairs available in the layout, selected eight correct groups and
verified four pairs. Against single it gained code_controls and
reference but lost edit_probe and fourth. The ability to put two files
together did not translate into a reliable end-to-end gain here.

For a future 8B comparison, `run(..., compare_groups=True)` optionally
retains the two order-averaged span-by-query-token MaxSim tables during
scoring. It applies the same unnormalized maximum pooling and test-name
choice within individual files and the original greedy groups. It adds
verified diagnostic reads with independent ledgers but no extra model
forwards. The original direct span arms stay unchanged. The optional
path reproduced all 68 full-query lexical control comparisons when both
table inputs were populated with the lexical features above (17 queries,
two scopes and two copies). Live hidden-state results remain pending.

## Propose two connected spans before reading

The [pair comparison](native_code_pair_route.py) uses the original
70-file panel. Run `replay(prepare(tokenizer))`. Index every directed
cross-file span pair sharing a call and definition spelling. Keep all
ambiguous destinations. The 635 distinct pairs all fit two reads and
2,048 bytes. After freezing the rankings, grading confirmed that every
task has at least one valid pair. Only the first pair is opened and
verified. Later ranks measure opportunity for a harness with a reranker.

Use the preceding lexical features. First and second score just the
caller or definition respectively. Sum adds both scores. Joint sums
the per-feature maxima, counting shared evidence once. Divide by the
square root of distinct 4-grams in the scored span or span union,
floored at one. Context was added after the first comparison. It
prioritizes the normalized maximum-pooled score over both entire files,
then uses Sum within ties. Final ties follow ordered span indices.

| [Full questions](native_code_pair_route.csv) | Verified pairs /17 | In top 4 | In top 16 | In top 64 | Verified bytes |
|---|---:|---:|---:|---:|---:|
| First | 3 | 4 | 6 | 10 | 28,487 |
| Second | 3 | 6 | 8 | 13 | 28,087 |
| Sum | 4 | 6 | 9 | 14 | 25,636 |
| Joint | 3 | 7 | 7 | 12 | 26,252 |
| Context | 3 | 3 | 5 | 10 | 25,439 |

With short questions Sum still verified four pairs and placed 11 in
the first 16. Rotated short questions verified zero across all arms.
No policy exceeded the previous four verified pairs. The small familiar
panel and the exploratory comparisons limit interpretation.

Following the [review](https://github.com/dl1683/Latent-Space-Reasoning/issues/7#issuecomment-7759683423),
the original layout remains fixed for the planned 8B run. With group
comparison enabled, files_hit counts relevant files in the actual
proposal scope and layout_files_hit counts them in the first span's
encoding group. Neither implies a verified endpoint. An optional
`pair_report(edge_count, rows)` callback enables separate two-read
diagnostics on the retained joint and isolated query-token scores.
Those scores use no lexical length normalization. The callback receives
metrics only. This adds read ledgers and no model passes. A pair score
computed before either read cannot demonstrate branch-conditioned
reasoning.
