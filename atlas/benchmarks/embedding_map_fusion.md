# Use the corpus map with a harness search ranking

For an authorized snapshot, supply a finite sequence of current Atlas pointers
from search. Include the tail beyond the read budget. The harness can inspect
the plan without reading any evidence, or let the map execute it directly.

```python
vector = encode_query(question)
order = bank.hybrid_plan(vector, search_order)
# Or execute with verification and one shared budget
ledger = OpenLedger(paths, 8, 3072)
pairs = bank.read(ledger, question, vector, search_order=search_order)
```

Use a fresh iterator or a reusable tuple for each invocation. Build or restore
the bank as in [embedding_source_map.py](embedding_source_map.py). Both
orders must refer to the same question and revision. All supplied pointers
must be active and match the snapshot. The caller remains responsible for
authorization, query identity, and independently verifying any plan it executes.
The plan alone supplies no evidence.

The first 16 distinct search spans and first 16 map proposals each contribute
1/(4 + one-based rank) per pointer. Ties use first occurrence with map first.
Different spans of one source can both be useful. No scores, calibration,
additional model, or preliminary reads are needed. With search_order omitted,
read keeps the original map behavior. With expand=False only the map's heading
expansion is disabled.

## Development replay

Use the combined 5,294-source TRAIN snapshot and cached 8B vectors described
in [the update study](embedding_source_update.md). Use centered bits.
Use the exact `ranked` tuple in [controls](embedding_map_audit.py) before
budget filtering as search_order. This combines four two-pass leads, their
heading proposals, remaining two-pass results and BM25 tail. Plain search
is the separate two-pass baseline. Each policy can open eight spans up to
3,072 bytes total per question. Every returned interval was verified.
The map and heading-only intervals matched the earlier controls on all 480
questions. Count all required sentence intervals on 2Wiki and all required
paragraphs on MuSiQue. Changed supports remain misses.

| Plan | 2Wiki /400 | MuSiQue /80 |
|---|---:|---:|
| Search | 277 | 38 |
| Search plus headings | 307 | 41 |
| Map plus headings | 317 | 52 |
| Reciprocal rank fusion of both expanded plans | 336 | 51 |
| Alternate the same plans, map first, skip duplicates | 315 | 51 |
| Fusion without map heading expansion | 280 | 49 |
| Substitute BM25 for the map in fusion | 238 | 27 |
| Substitute the preceding question's expanded map, wrapping at zero | 184 | 11 |

| Panel and plan | Opens | Bytes | Bytes outside annotated sources |
|---|---:|---:|---:|
| 2Wiki map | 3006 | 1040424 | 659875 |
| 2Wiki fusion | 3031 | 1025181 | 624389 |
| MuSiQue map | 551 | 228520 | 167147 |
| MuSiQue fusion | 572 | 227950 | 168868 |

Fusion wins/loses 29/10 and 3/4 against the map, 71/12 and 14/1 against
plain search. It spends more calls than the map and fewer than plain search
(3094 and 603). The caps match, actual spend differs. Index construction,
search, and encoder costs are excluded. Unannotated sources can still be useful.

The [discovery audit](discovery_audit.py) finds 54 and 20 required
question/source pairs covered by fusion beyond the union of both lexical
controls, down from 61 and 26 for the map. Adding the standalone map to
the control union leaves just 6 and 0. Most benefit is selecting a better
combination of existing proposals. Explicit heading relationships matter.
This does not establish implicit reasoning, answer accuracy or generalization
to new corpora. Keep fusion optional.
