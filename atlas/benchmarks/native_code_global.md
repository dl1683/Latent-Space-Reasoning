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
