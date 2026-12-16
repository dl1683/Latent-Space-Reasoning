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

## Sending a menu to an external harness

The [standard-library packet](native_plan_packet.py) sends the branches,
source sizes, original order and delayed baseline once. The first four
original positions are protected. The baseline determines the call and
byte limits. A branch contains ordered destination IDs for one protected
position, excluding the protected positions themselves. IDs are positions
in one pinned inventory. The packet contains no text or latent values.

```python
from atlas.benchmarks.native_plan_packet import Packet

host = Packet.build(original, baseline, sizes, table.neighbors)
payload = host.encode()
# The harness receives payload and returns an action.
preview = Packet.decode(payload)
assert preview.resolve("base") == tuple(baseline)
assert preview.resolve([]) == host.resolve([])
# Resolve the returned action against the original host object.
selected = host.resolve(action)
remaining_reads = selected[len(host.prefix):]
```

Return the JSON string `"base"` to keep the delayed baseline or an array
of zero, one or two ordered destination IDs. An empty array skips both
insertions and resumes the original tail within the delayed caps.
Two distinct IDs must be backed by distinct branches. The host rejects
ineligible, repeated or unaffordable requests, then fills unused room from
the original tail. This operation does not materialize a list of plans.
Use the host's pinned snapshot and verified ledger for the remaining
reads. Keep the packet associated with the request and snapshot on the
host. Canonical decoding checks structure only and cannot authenticate
the sender or distinguish snapshots with equal costs.

For a native comparison, use `preview.expand(pointers)` on the same
trusted packet to reconstruct the ordered menu. The audit round-trips
every depth and checks equality of every ordered plan against the full
reference at depth 32. Depth counts retained links per branch after
excluding the prefix. Every depth keeps baseline and abstention.

| [Depth replay](native_plan_packet.csv) | Median packet bytes | Median plans | Reachable /560 | Reachable in review slice /23 |
|---|---:|---:|---:|---:|
| 0 | 245 | 2 | 485 | 2 |
| 1 | 275 | 10 | 490 | 2 |
| 2 | 327.5 | 33 | 501 | 9 |
| 4 | 436 | 117 | 513 | 19 |
| 8 | 663 | 455 | 515 | 21 |
| 16 | 1,120 | 1,781.5 | 516 | 22 |
| 32 | 1,971.5 | 6,614 | 517 | 23 |

Reproduce with `list(audit(banks, packets=True))`. Join panel and ordinal
to portable_neighbors.csv and portable_conditioned.csv. The [review
slice](https://github.com/dl1683/Latent-Space-Reasoning/issues/7#issuecomment-7758422241)
requires raw_seed_bound=1 and base8_full=raw_seed_switch=matched_fused_full=0.
These are post-hoc availability checks. There is no learned choice here.
The baseline alone covers 482. Even with zero links the optional original
tail makes three more cases possible, so report this control separately.

Across all 560 questions the full packet totals 1,083,404 bytes compared
with 59,100,358 for compact JSON arrays of all ordered suffixes after
the prefix, about 54.6 times smaller in aggregate. Flat suffixes are
smaller on 35 questions. These are uncompressed ASCII byte counts only.
The comparison excludes any shared snapshot, descriptions, instructions,
model tokens and vector transfers. A harness still needs a signal for
choosing among opaque IDs. Keep the full packet for parity comparisons.
