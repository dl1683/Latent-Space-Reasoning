# Comparing two native Qwen3-8B updates on the same plans

[Reviewer proposal](https://github.com/dl1683/Latent-Space-Reasoning/issues/7#issuecomment-7758422241)
and [offline implementation](native_plan_menu.py). This is a comparator
for a future discovery experiment. The current exact rank qualification
has one remaining read after the lead. Leave it unchanged.

## Common candidate set

Use one full-source pointer per position. Freeze the original follow_pair
order, delayed FOLLOW baseline, four protected reads and the baseline's
actual call and byte costs. Supply neighbors in frozen phrase order.
Consider all ordered pairs of distinct protected sources and every
choice of one destination per branch, including abstention on either
or both. Resume affordable original reads in order after the insertions.
Deduplicate identical orders. Plan zero is the original delayed baseline.
When no read remains after the prefix, only plan zero is offered.

```python
from atlas.benchmarks.native_plan_menu import build_menu, score_menu

menu = build_menu(pointers, original, baseline, table.neighbors)
compact = menu.representatives()
scores = score_menu(compact, value_index, private_values)
plans = {arm: compact.plans[int(s.argmax())] for arm, s in scores.items()}
```

Freeze one menu for every comparison arm before looking at labels. Check
the same verified prefix and prompt identity upstream. An ordered pointer
inventory mismatch rejects scoring. The returned positions are proposals.
Open selected continuations through the harness's verified ledger. Record
source calls, bytes, vector transfers, latent compute and answer grading
separately. These functions perform no source opens or model forwards.

## Three scoring controls

Use a native ValueIndex with centered normalized passage rows and the
two private value projections in [1, 8, 2, 128] layout before generation.
For each candidate sum scores for the first two unread destinations.
Unused slots contribute zero, which can favor shorter plans over negative
matches. Keep the first plan on ties. The resumed tail is charged and
graded but receives no score.

- Pooled averages the private rows before centering and normalizing,
  following ValueIndex. Sum its cosines to the two destinations.
- Reuse centers and normalizes each private row separately. Each destination
  takes its best cosine, allowing both to select the same private row.
- Assigned uses the better of the two one-to-one matchings. Swapping
  the private rows cannot change the score. This tests whether distinct
  assignment helps, without attributing separate subgoals to the rows.

All three scores ignore destination order. Keeping the first continuation
per unordered pair preserves their tie behavior. An order-sensitive text
or learned scorer may distinguish these plans. Either use the same compact
menu for every arm or compare all arms on the full menu.

## Inventory check only

Replay `list(audit(banks))` with the existing ordered fit400, sixth and
mu80 cached embedding banks. [All 560 rows](native_plan_menu.csv) match
the earlier phrase seed bound, baseline costs and coverage. Of 560 cases,
550 have more than one plan. There are 3,449,537 distinct ordered plans
across cases, reduced to 1,735,001 representatives. Median counts per
question are 6,614 plans, 3,314.5 representatives and 99 unique proposed
destination vectors (maximum 126). The latter is a count of positions,
not measured transfer traffic. Exhaustive enumeration is scoped to four
anchors and at most 32 outgoing links per anchor.

Baseline completion is 482. Full and compact hindsight coverage both
reach 517, with identical flags per case. This equality is empirical
for these panels. No native scoring result is claimed. Tests use controlled
values for shapes, centering conventions, assignment and ties. A discovery
claim still requires fresh data, matched text and isolated controls, paused
feedback, slots off, and verified gains and losses at the full budget.
