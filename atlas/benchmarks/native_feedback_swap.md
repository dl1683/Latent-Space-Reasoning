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

If the free swap hurts and restoring the second input rescues the lost
evidence, that is evidence for a content effect through this input.
The same recovery with slots off can reflect question processing alone.
Neither observation establishes a better harness. Also compare a strong
question plus verified text re-encoder, a fixed-position pause, matched
foreign memory and grounded answers under the same read budgets.
This diagnostic does not train weights or run those external controls.
