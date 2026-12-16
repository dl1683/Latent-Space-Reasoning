# How many candidate-specific updates does the menu need?

Following the [review](native_plan_branch_review.md), keep full packet
depth and ordered plans. Cap the number of **different first reads**
after the protected prefix. Preserve baseline and empty-action first
positions, then interleave the four lists by neighbor rank. Retain every
legal second and original tail for each retained first position. Keep
the original menu order for ties. Positions mean actual read order,
including resumed tail reads. They can differ from the explicit insertions
in a packet action.

```python
from atlas.benchmarks.native_plan_schedule import schedule

menu = packet.expand(pointers)
sub = schedule(packet, menu, limit=8)
for first, donor, seconds in sub.transitions():
    pass  # Compute one hypothetical state for donor and reuse it for seconds.
```

Use the trusted menu expanded from the same packet. Omit limit for full
coverage. A first position with no second needs no update. For a
within-question negative control, `transitions(swap=True)` rotates
state donors by one eligible position and preserves the original first
scores and legal seconds. Fewer than two active first positions make
this swap undefined. Never submit hypothetical reads to the ledger.

## Exact coverage on cached 8B development routes

Run `native_plan_menu.audit(banks, schedules=True)` with the three
prose banks from [the menu replay](native_plan_menu.md). Join by panel
and ordinal with native_plan_session.csv. The three previous executed
arms covered 488 questions in union. The full menu can reach another
29. The remaining 43 cannot be solved by selecting another plan here.

| [First limit](native_plan_schedule.csv) | Plans | States | Questions with swaps | Reachable /560 | Additional reachable /29 |
|---|---:|---:|---:|---:|---:|
| 2 | 66,521 | 1,049 | 521 | 507 | 19 |
| 4 | 138,744 | 2,084 | 527 | 514 | 26 |
| 8 | 283,259 | 4,155 | 528 | 516 | 28 |
| 16 | 568,148 | 8,284 | 528 | 516 | 28 |
| 32 | 1,128,000 | 16,559 | 528 | 516 | 28 |
| 64 | 2,220,420 | 32,867 | 528 | 517 | 29 |
| Full | 3,449,537 | 50,158 | 528 | 517 | 29 |

All full plan counts and completion bounds reproduced the existing
menu. At full depth there are 51,762 distinct first positions summed
over questions, 50,158 with a second and 3,446,420 ordered transitions.
The eight-first limit preserves a possible completion for every question
in the prior union. It saves 91.7% of first-state computations under
one update per active position. Menu construction still expands all
plans. State counts alone do not measure elapsed time.

## Executed residual control

After inspecting the coverage curve, run
`native_plan_menu.audit(banks, residual=True)` at limit eight. Use
cached unit Qwen3-VL-Embedding-8B rows. For first x and second y score
q dot x plus h dot y. Fixed uses h = q. Residual uses
h = q - (q dot x)x without renormalization. Swap uses the residual
from a different legal first read in that question. When a swap is
undefined use the unchanged state. Missing slots contribute zero.
Score before opening sources and resolve only the winner per arm
through a fresh PlanSession. Each host verifies its prefix and suffix.

| [Arm](native_plan_residual.csv) | fit400 | sixth | mu80 | Complete /560 | Opens | Bytes | Recovered /29 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fixed | 330 | 67 | 54 | 451 | 3,760 | 1,466,566 | 0 |
| Residual | 334 | 68 | 58 | 460 | 3,858 | 1,485,471 | 1 |
| Swap | 335 | 66 | 54 | 455 | 3,795 | 1,474,096 | 3 |

Residual gained 12 and lost three against fixed. It gained nine and lost
four against swap despite changing 462 plans. Actual read costs varied
under identical caps. The scorer gathered 49,621 question-position rows,
40,215 outside the original 128-vector pools. This traffic is extra.
All arms trail the prior 482 baseline and 483 adaptive results.
Keep the baseline available. This is a geometric control on independent
embeddings, with no native donor update or evidence of joint reasoning.
Retain the same candidate schedule in each future matched comparison.
A larger or smaller limit changes the decision problem.

## Can a harness reuse its original 128 source rows?

```python
from atlas.benchmarks.native_plan_budget import select

sub, extra, choices = select(packet, schedule(packet, menu, limit=8),
                             cached, query, gather, cap=2)
action = packet.action_for(choices["residual"])
```

Use the 128 position-to-vector entries cached during orientation, tied
to the same manifest and encoder. The host supplies a gather callback
returning requested rows in order. The helper requests only the missing
positions in extra, in one batch if needed. Preserve the two scored
positions for both baseline and empty before filling spare capacity by
interleaved neighbor rank. Reject insufficient fallback capacity. Keep
the original order of all plans whose first two post-prefix positions
can be scored. Later tail reads do not need vector scores.

Run `native_plan_menu.audit(banks, budgets=True)` on the same cached 8B
inputs. Each alternative starts with the same orientation cache. The
[receipts](native_plan_budget.csv) give measured row requests, possible
completions and actual verified completions. Source calls and bytes
below refer to the residual arm.

| Extra cap per question | Extra rows | States | Reachable | Fixed | Residual | Swap | Calls | Bytes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 1,098 | 2,877 | 512 | 452 | 460 | 458 | 3,852 | 1,487,846 |
| 4 | 2,185 | 3,658 | 514 | 451 | 459 | 454 | 3,853 | 1,487,234 |
| 8 | 4,325 | 4,134 | 515 | 451 | 459 | 455 | 3,852 | 1,485,173 |
| 16 | 8,533 | 4,141 | 515 | 451 | 459 | 455 | 3,854 | 1,485,675 |
| 32 | 16,763 | 4,145 | 515 | 451 | 459 | 455 | 3,856 | 1,485,776 |
| 64 | 31,308 | 4,152 | 516 | 451 | 459 | 455 | 3,856 | 1,485,576 |
| Uncapped | 40,215 | 4,155 | 516 | 451 | 460 | 455 | 3,858 | 1,485,471 |

At cap two, residual gained fit400 ordinal 217 and lost sixth ordinal
35 against uncapped. It preserved only 24 of the 29 additional reachable
cases vs 28 uncapped. Swaps were possible on 527 vs 528 questions.
Total vector requests including orientation fell from 111,895 to
72,778 (35.0%). This measures rows requested from a local cache-backed
callback. No network timing, native state transfer or live inference was
measured. The limited schedule is useful as a cheap control. Keep the
uncapped comparison for candidate reach and retain the stronger
482-completion baseline for serving.
