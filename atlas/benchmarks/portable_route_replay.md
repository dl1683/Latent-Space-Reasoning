# Two-stage 8B navigation for a JSON-lines harness

The [standalone reader](portable_remaining.py) needs Python and NumPy.
The caller owns its encoder, authorized source manifest, verified reads
and answer model. The reader never opens sources. A snapshot built with
no learned weights stores one 4096-wide float32 row per source, sparse
title links and receipt metadata. It omits the second dense neighbor bank
and cannot run the learned joint or fused policies.
For space-constrained harnesses, [4-bit storage](portable_codec_replay.md)
is available with the same request format and higher CPU scan cost.

## Build and call

Use stable IDs and complete UTF-8 source bodies in the same order as the
pooled 8B source vectors and title graph. Build in the repository environment.
Keep the snapshot private and pin its digest separately. Runtime should
identify encoder revision, preprocessing, document and query instructions.

```python
from pathlib import Path
from atlas.benchmarks.portable_remaining import export

blob, digest = export(ids, bodies, rows, links, runtime=runtime)
Path("map.npz").write_bytes(blob)
```

Run the file directly with the pinned values.

```sh
python -I atlas/benchmarks/portable_remaining.py map.npz --digest "$DIGEST" --runtime "$RUNTIME"
```

Send one JSON object per line. The following Python illustrates the host
contract. The host supplies send, encode_question, encode_followup and
verified_open. Each call to send writes one serialized request and reads
one response. Reject any error response. verified_open resolves an ID
against the authorized manifest and checks byte count and SHA-256 before
returning the entire body. Charge each attempted read to the host ledger.

```python
from atlas.benchmarks.verified_opens import follow_prompt

request = dict(policy="multi_title", vector=encode_question(question).tolist(),
               limit=8, max_bytes=4096)
first = send(request)["candidates"]
if first:
    lead, = first
    body = verified_open(lead)
    followup = encode_followup(follow_prompt(question, body)).tolist()
    rest = send(dict(request, verified=lead, followup=followup))["candidates"]
    evidence = [body] + [verified_open(item) for item in rest]
```

Both vectors must be finite, nonzero and 4096-wide. The limits include
the first read. The continuation checks the receipt against the expected
lead under the supplied query and budget. A receipt match cannot prove
an actual open or how the follow-up vector was obtained. Keep the same
request fields for both stages. The text policy uses the same two calls,
ranking the remaining sources by the sum of query and follow-up cosines.
Multi-title protects one affordable lead neighbor, promotes one destination
from the [eight-seed vote](embedding_phrase_route.md) and resumes text.

## Isolated reader replay

Two public TRAIN panels, previously examined, with exact cached 8B
follow-ups for 209/400 2Wiki and 71/80 MuSiQue leads. Each arm had a
fresh OpenLedger. No new model inference. The isolated subprocess
reproduced the earlier text and matched multi-title full-hit decisions,
calls, bytes and off-support bytes on every eligible row. These fields
do not certify identical source order. Fixed means the harness can spend
up to eight calls and 4,096 bytes without running a reference plan.
Matched further caps each request at the original text plan's actual cost.

| Policy | 2Wiki full | MuSiQue full | Calls | Verified bytes | Gain/loss vs text |
|---|---:|---:|---:|---:|---:|
| Text | 151 | 55 | 2195 | 811369 | — |
| Multi-title matched | 165 | 59 | 2136 | 793783 | 23/5 |
| Multi-title fixed | 170 | 58 | 2189 | 834320 | 26/4 |

The fixed budget changes which sources fit. Five 2Wiki gains and one
MuSiQue loss relative to matched show why the extra four completions
cannot be attributed to a better ranker. These results measure source
coverage, not answer correctness or generalization.

Of 56 matched misses, the lead plus all annotated supports fit in
hindsight on 36 and 12. Among those, 17 and 11 had no missing target
directly connected to any fused top-eight seed. Also excluding direct
edges from every actually opened source leaves **16 and 11**. Of those,
only 6 and 8 also failed text, direct projection and lead-title retrieval.
The other 13 are cases where choosing a different existing policy could
already help. No alias or indirect-path exclusion is implied.

To reproduce, use the [frontier inputs](embedding_verified_frontier.md#replay).
Index the earlier frontier and phrase CSVs by integer ordinal within each
panel. Pass caps mapping each eligible ordinal to its text_calls and
text_spent integers to portable_route_replay.replay(bank, questions,
lookup, caps, runtime=runtime). Fully consume audit_rows(panel, results,
baseline, routed) to verify coverage and parity. The [paired CSV](portable_route_replay.csv)
uses the same public ordinals. Unprefixed metrics are for fixed multi-title.
Matched diagnostics are blank on successes. Unlinked columns count missing
targets without an edge from seeds, then from seeds or opened sources.
