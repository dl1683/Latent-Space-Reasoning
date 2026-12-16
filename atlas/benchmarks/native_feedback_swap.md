# Does the second feedback input carry useful evidence?

For a fitted 8B recurrent NativeSession use one frozen public development
bank, two distinct questions with equal prompt lengths and different
required spans. Keep targets out of collection. Freeze the pair, corpus
order, candidate table, budgets and checkpoint before reading any scores.
Repeat with reversed source order as a separate bank. Check that required
spans still refer to the same bytes. Do not fit on these pairs.

With a freshly loaded ranked session and an authorized runtime guard:

```python
from atlas.benchmarks.native_feedback_swap import compare, grade

traces = compare(session, questions, version=version, paths=paths,
                 max_calls=8, max_bytes=4096, before=admit_rank)
rows = grade(traces, required_pointer_sets)
```

Use the same caps as the other arms of the study. The example caps are
illustrative. Each call to compare requires 16 rankings, 48 donor forwards
and 12 independent verified read budgets. Include the replay overhead
in compute accounting. The caller owns device admission and per-layer
limits. Keep traces private because they contain opened bytes.

1. Run both questions normally. Reinsert each question's own two inputs
   and require exact ranking, score and recomputed transition parity.
2. Swap the first feedback input between questions. Each recipient keeps
   its own prompt and recomputes the second input. This changes both the
   first cached position and the input to the next position.
3. Repeat the same swap but restore the original recipient's second input.
   Check the first ranking and recomputed transitions match the free swap.
   The two swapped runs now differ only in what enters position two.
4. Repeat the whole comparison with global slots withheld. The same
   indexed corpus remains available. Open only step-two choices, never
   the pooled union. Report positive and negative full-set changes,
   changed selections and irrelevant bytes separately by condition.

Following [review](https://github.com/dl1683/Latent-Space-Reasoning/issues/6#issuecomment-7753701624),
`rescue` is clamped minus swapped full hits, conditional on the changed
first-position cache. `residual` is clamped minus original full hits,
holding the second input fixed. `rescue_over_off` on each matched row
subtracts the corresponding slots-off rescue. Preserve negative changes.
None measures the second-input effect under the original first-position
cache. That would require injecting the free swap's second input alone.

The [8B fit](native_nf4_fit.md) supervises the pooled ranking. Replacing
the two private rows with v1+d and v2−d preserves their mean while
potentially reversing the second ranking. Always qualify the pooled
reader first. The intervention remains a diagnostic.
The same recovery with slots off can reflect question processing alone.
Neither observation establishes a better harness. Also compare a strong
question plus verified text re-encoder, a fixed-position pause, matched
foreign memory and grounded answers under the same read budgets.
This diagnostic does not train weights or run those external controls.

## MuSiQue shared first passages

Use [native_shared_lead.py](native_shared_lead.py) with the pinned
MuSiQue-Ans TRAIN JSONL and the Qwen3-8B tokenizer at
`b968826d9c46dd6066d109eabc6255188de91218`. The 39 development banks
hold 1,333 unchanged passages, 23–39 per bank. Each pair shares an
annotated first passage but requires different second passages. Neither
second title appears as a normalized substring of its question. All
original distractors remain. The fit and validation inventories of
native_musique_navigation's development split are excluded by normalized
question, title and body. Against the older 512 replay records, 12
questions and 563 passage bodies overlap. Use only for development.

The supplied first passage is an oracle intervention. We measure
continuation conditional on a correct lead. Each arm pays for that lead
and one more verified open within 4,096 total bytes. The second choice
cannot repeat the lead. With the a707b3c3 Atlas overrides each original
passage has one pointer. Both orders passed token-to-pointer alignment
for all 2,666 occurrences. Framed banks are 2,008–6,783 tokens and paired
follow-up prompts are 76–344 tokens. A session must allow room for two
additional feedback positions. Guard writer prefills and query forwards.

| BM25 input | Complete /78 | Both questions /39 | Bytes | Bytes outside required passages |
|---|---:|---:|---:|---:|
| Question | 11 | 1 | 83,540 | 35,982 |
| Verified lead | 6 | 0 | 91,452 | 46,070 |
| Question plus verified lead | 9 | 0 | 94,103 | 46,600 |

Only three targets have a direct multi-token heading link to the lead
under compile_mentions. Every target shares at least one word with its
question. These [controls](native_shared_lead.csv) leave room for a
strong text re-encoder. They do not measure a learned reader.

```python
from atlas.benchmarks.native_shared_lead import panel, controls, collect
from atlas.benchmarks.native_feedback_swap import grade

banks = panel(path, tokenizer)
lexical = controls(banks)

# Only for an independently admitted fitted reader. Use separate empty
# sessions for reverse=False and reverse=True. Keep targets offline.
data, lead, questions, targets = banks[index]
traces, pointers = collect(session, data, lead, questions,
                           reverse=reverse, before=admit_rank)
rows = grade(traces, [{pointers[lead], pointers[t]} for t in targets])
```
