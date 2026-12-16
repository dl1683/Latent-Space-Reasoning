# Four-bit storage for the portable 8B corpus index

The [JSON-lines harness](portable_route_replay.md) can use
`export(ids, bodies, rows, links, runtime=runtime, codec="corpus4")`
or `codec="block4"` without changing the request protocol. Keep the
default float32 for latency-sensitive scans. Both options compress only
the stored document vectors. They retain the 4096-wide query and the
same sparse graph. Neither supports the optional learned neighbor bank.

* **corpus4** fits 16 representative values per coordinate on normalized
  document rows. Initialize evenly between observed extrema and run eight
  scalar Lloyd iterations, preserving empty centers. The shared float32
  table costs 262,144 bytes. Rebuild on a changed corpus.
* **block4** independently rounds each row in blocks of 64 with symmetric
  range −7 through 7 and a float32 scale per block, 256 bytes per row.
  This control needs no other documents to encode a row.

Both pack two coordinates per byte, even position first in the low four
bits, for 2,048 bytes per source plus tables. The reader decodes up to
32 rows per batch, normalizes and scores them, retaining no dense bank.

## Faster packed scans

For corpus4, pass `--pair-table` to the standalone reader or
`pair_table=True` to Reader to spend an additional 4 MiB plus 8 KiB of
offsets per process. The table maps a coordinate pair and one packed byte
to two float32 values. On small corpora the table can be larger than the
snapshot itself. It is off by default. Block4 always uses a 2 KiB lookup
because its unscaled values are shared across coordinates. The file format,
digest and request protocol are unchanged. Both packed readers score the
original query and follow-up together during continuation, using independent
dot products over the same decoded rows. No request state is cached.

Same-run first-call medians in milliseconds under concurrent load, using
the procedure below. The final column times a separate continuation call
across all available verified prompts with the pair table enabled. Its
workload and timing window differ from the first-call sample.

| Panel | Format | Previous | Current default | With pair table | Continuation |
|---|---|---:|---:|---:|---:|
| 2Wiki | block4 | 83.74 | 37.86 | 37.09 | 39.76 |
| 2Wiki | corpus4 | 104.65 | 76.74 | 49.68 | 40.45 |
| MuSiQue | block4 | 29.67 | 6.58 | 6.65 | 7.20 |
| MuSiQue | corpus4 | 35.23 | 23.36 | 15.90 | 10.49 |

Compared with the reader in f74b757e using identical blobs, both current
decoders reproduced every normalized float32 row exactly. With the table
enabled, all 960 first proposals (480 per codec) and all 559 available
ordered continuation lists matched the previous reader, including IDs,
sizes and digests. The replay used fresh eight-call, 4,096-byte ledgers.
Only the old reference reader memoized decoded blocks during parity checks,
after timing. Exact agreement here is specific to these inputs and runtime.

## Original size and first-call latency at f74b757e

Complete NPZ sizes include graph, IDs, digests, sizes and runtime. IDs
here are decimal row positions. Actual metadata costs vary. Timings are
local observations under concurrent load, with one CPU thread and GPU
hidden. Median of 25 first-stage multi_title plan calls on consecutive
queries after two warm-ups, excluding encoder, loading, IPC and I/O.
The original continuation performed two scans. Timings are illustrative.

| Storage | 4,000 sources, bytes | First call, ms | 1,294 sources, bytes | First call, ms |
|---|---:|---:|---:|---:|
| float32 | 66,670,558 | 2.76 | 21,566,574 | 0.54 |
| block4 | 10,351,072 | 91.14 | 3,347,568 | 29.89 |
| corpus4 | 9,589,222 | 114.43 | 3,278,454 | 36.30 |

## Coverage with natural first reads

Replay all 400 2Wiki and 80 MuSiQue TRAIN queries from the previous
panels. Each map chooses its own first read before looking up the exact
verified follow-up prompt. No substitutions for absent embeddings.
With eight calls and 4,096 bytes per policy, measure complete source sets
on the intersection of available follow-ups. The byte limit is common,
actual spend can differ.

| Storage | Same lead as float /480 | Lead is support /480 | Follow-ups 2Wiki + MuSiQue | Full 2Wiki /208 | Full MuSiQue /70 | Paired gains/losses vs float | Verified bytes on 278 |
|---|---:|---:|---:|---:|---:|---:|---:|
| float32 | 480 | 442 | 209 + 71 | 169 | 57 | — | 830,095 |
| block4 | 475 | 443 | 208 + 72 | 170 | 56 | 1/1 | 830,168 |
| corpus4 | 477 | 443 | 209 + 70 | 168 | 56 | 1/3 | 828,840 |

On the original 280 float-eligible cases, one follow-up per compressed
method is unavailable. Counting the unknown as a miss or a hit yields
227–228 complete sets for block4 and 225–226 for corpus4, versus 228
float. The shared table reduces storage but gives no demonstrated recall
advantage over independent quantization. The familiar cache-selected
panels cannot establish equivalence, answer quality or transfer.

## Replay

Use the [frontier inputs](embedding_verified_frontier.md#replay), runtime
`cached-vl8` for the reported sizes, and the earlier fixed-budget
[reference rows](portable_route_replay.csv) by panel and integer ordinal.
Run portable_codec_replay.replay(bank, questions, lookup, runtime=runtime)
to get snapshot lengths and records. Fully consume audit_rows(panel,
records, baseline) to check the float coverage and four outcome fields.
The [paired rows](portable_codec_replay.csv) retain every first decision
and blank completion fields when the exact follow-up was unavailable.
The panel replay used the NumPy Reader in process. Separate smoke tests
exercise the standalone subprocess and receipts for both formats.
