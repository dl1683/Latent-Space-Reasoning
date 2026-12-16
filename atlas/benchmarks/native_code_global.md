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
