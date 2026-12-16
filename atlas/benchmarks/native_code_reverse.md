# From a verified definition back to a caller

The [8B pilot](embedding_map_session.md#live-8b-cross-file-code-result)
often opened implementations first. Can a harness use that lead? Reuse
only its first span, verify it against the public Git blob and choose
the second from **all 716 spans across 118 files** at 502db813. Only
the second selection faces this global competition. The first proposal
still has the substantial advantage of a four-file bank containing
the correct pair. No 8B scores or live model are required for replay.

```python
import csv
from atlas.benchmarks.native_code_reverse import inventory, replay

with open("atlas/benchmarks/native_code_leads.csv") as f:
    results = replay(*inventory(), csv.DictReader(f))
```

[Lead positions](native_code_leads.csv) come from manifest d0407b401202abd4
with file isolation, full questions and two-order averaging. Take the
first interval of each two-open latent_joint and latent_separate trace
without identifier routing, their swapped equivalents, and the test
control with identifiers. Match path and both offsets to zero-based
positions sorted by file content SHA-256 then byte start. The inventory
uses all module/test pairs under the original 18,000-byte combined cap,
including pairs outside the tokenizer limit. Total 556,921 bytes.
Global uses test-name ranking on that entire inventory from the start.

Use a prebuilt index of definition and call spellings per span. Follow
calls seen in verified bytes to definitions (forward), definitions to
calls (reverse), or add both overlap counts. Choose the highest count
in another file that fits the remaining bytes. Break ties, including
zero scores, by global test-name ranking on the correct question even
when the first proposal is swapped. This heuristic ignores scope and
aliases. AST grading runs after selection. Credit requires full coverage
of a call and its matching definition within two opens and 2,048 bytes.

| [First proposal](native_code_reverse.csv) | Endpoint first /43 | Forward | Both directions | Reverse | Reverse task mean |
|---|---:|---:|---:|---:|---:|
| Joint 8B | 27 | 2 | 20 | 21 | 23.5% |
| File-isolated 8B | 29 | 2 | 20 | 21 | 29.1% |
| Swapped joint | 6 | 0 | 4 | 4 | 1.3% |
| Swapped isolated | 5 | 0 | 3 | 3 | 1.0% |
| Bank test names | 23 | 20 | 20 | 0 | 0% |
| Global test names | 2 | 2 | 2 | 0 | 0% |

Average placements within each of 17 eligible tasks before averaging
tasks. Three unsupported placements are excluded after replay. The
checkpoint task accounts for 18 of 21 joint reverse successes and 17
of 21 isolated successes. Removing it leaves 3/25 and 4/25 respectively.
Joint reverse spent 71,642 bytes vs 64,120 forward under identical caps.
The reverse-only arm was added after the two-direction replay.

A definition can be useful as a starting point even when the second
latent suggestion misses the caller. These traces give no advantage to
joint over isolated visibility. The experiment cannot tell us whether
an 8B proposal would find the right file across the entire repository.
That comparison requires global first proposals in both conditions.
