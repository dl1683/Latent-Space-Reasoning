"""Do heading links explain gains in early evidence coverage?

Use training_inputs and replay from embedding_hybrid_controls with the same
6606-source TRAIN snapshot. Run incoming_links on the entire collection,
including code and distractors. This uses the same unique multi-token
heading matcher over whole bodies as the map. Group only after ranking.
A direct case has at least one edge in either direction between distinct
required sources. External means a required source has an incoming edge
but only from outside the required set. None means no required source is
a heading target. A missing edge does not exclude textual overlap, aliases,
single-token names or other lexical clues.

    groups = support_groups(incoming_links(data), labels)
    full = breakdown(groups, labels, rows, changed)
    early = breakdown(groups, labels, rows, changed, second=second, prefix=2)

At eight opens and 3072 bytes, independent 8B plus search vs the same
with map-side expansion and votes (raw vs raw_linked) on 560 prose cases:

                            Raw   Linked   Wins/losses for linked
    Direct      /180         51      140       89/0
    External     /78         67       67        0/0
    None        /302        265      263        0/2

Four changed-support misses are in Direct. Code has a single required
source per query and is scored separately. For the 380 without a direct
link, raw beat search alone 332 to 291. Correct map links gave zero new
full completions there. This is evidence for independent semantic
retrieval alongside search. It leaves implicit joint reasoning unproven.

For the second-read comparison, use the restored bits map and LocalSearch
as in embedding_map_session.md. Retain the vector returned by the original
encode_query call. For each question freeze one request, then run:

    row, seconds = compare_second(bank, vector, request, paths)
    second.append(row)

The helper times callback bodies only. It excludes query encoding, search,
planning, reading and verification. No callback runs with fewer than two
scheduled reads.

Base keeps the scheduled order. Query promotes by query alignment.
Residual discounts the component explained by the lead. Rotated shifts
lead similarities. Linked residual keeps base when either of the first
two scheduled sources mentions the other's heading and otherwise uses
residual. It never sees gold labels or lead text. The proposed pair may
differ from the required pair. In particular it can protect distractors.

Complete evidence after the first two verified opens:

                      Base  Query  Residual  Rotated  Linked residual
    Direct /180         54     23        19       23          55
    No direct /380     183    188       239      150         218
    Prose /560         237    211       258      173         273
    CosQA /160         123    138       132      135         132

Linked residual vs base on prose won 43 and lost 7, using 465677 vs
468045 prefix bytes. All 36 net gains came from 2Wiki (37/1 vs 6/6 on
MuSiQue). Against residual it won 36 and lost 21. By four opens ordinary
residual led 417 to 413. Query alone led on code at two opens. At full
budget all five preserved the 466 prose and 151 code completions.

This rule was designed after examining the two subgroups on these same
questions. It is an exploratory ordering control, with no new candidate
reach, held-out validation or native model inference. Keep it opt-in.

Real-file replay through native_second.read at daf6c6d8 used the restored
map, cached 8B vectors and one frozen request per question. All 3600
traces matched the expected ordered intervals, including the offline
linked residual choice between base and residual. Selector median/p95
wall milliseconds across 720 calls each on a shared laptop, including
binding checks, in observed execution order: base 2.04/2.98, residual
4.58/6.24, linked residual 4.49/6.46, query 4.54/6.17, rotated 4.58/6.28.
The scoring helper computes all three vector orders together. Timings
are indicative and exclude construction and external model work.
"""
from hashlib import sha256
from time import perf_counter
from types import SimpleNamespace

from atlas.benchmarks.embedding_hybrid_controls import assess
from atlas.benchmarks.embedding_hybrid_second import selector
from atlas.benchmarks.embedding_mentions import compile_mentions
from atlas.benchmarks.native_second import read
from atlas.benchmarks.verified_opens import OpenLedger


def compare_second(bank, vector, request, paths):
    """Return private intervals and wall seconds spent inside each callback."""
    plan = request.describe()
    initial = [c["pointer"] for c in plan["candidates"] if c["read"] is not None]
    base = tuple((p["source_id"], p["byte_start"], p["byte_end"]) for p in initial)
    row, seconds = {}, {}
    for policy in ("base", "query", "residual", "rotated", "linked_residual"):
        choose = selector(bank, vector, request, policy=policy)

        def timed(question, lead, choices):
            start = perf_counter()
            result = choose(question, lead, choices)
            seconds[policy] = perf_counter() - start
            return result

        ledger = OpenLedger(paths, plan["max_calls"], plan["max_bytes"])
        _, trace = read(request, ledger, timed)
        opened = trace.opened
        if (ledger.verified != len(base) or ledger.bytes_read != plan["planned_bytes"]
                or opened[:1] != base[:1] or sorted(opened) != sorted(base)
                or (policy == "base" and opened != base)
                or (len(base) > 1 and opened[2:] != tuple(p for p in base[1:] if p != opened[1]))):
            raise RuntimeError("fixed-lead replay changed the plan beyond a second promotion")
        row[policy] = opened
    return row, seconds


def incoming_links(data):
    """Offline only. Label groups never enter retrieval or planning."""
    keys = tuple(data)
    pointers = [SimpleNamespace(source_id=s, byte_start=0, byte_end=len(raw),
                                sha256=sha256(raw).hexdigest()) for s, raw in data.items()]
    links = compile_mentions(pointers, data).tocsc()
    return {s: {keys[i] for i in links.indices[links.indptr[j]:links.indptr[j+1]]}
            for j, s in enumerate(keys)}


def support_groups(incoming, labels):
    """Offline only. Label groups never enter retrieval or planning."""
    groups = []
    for spans in labels:
        support = set(spans)
        if not support or not support.issubset(incoming):
            raise ValueError("expected known support sources")
        if len(support) == 1:
            groups.append("single")
        elif any(incoming[s] & support for s in support):
            groups.append("direct")
        elif any(incoming[s] for s in support):
            groups.append("external")
        else:
            groups.append("none")
    return groups


def breakdown(groups, labels, rows, changed, *, second=None, prefix=8):
    """Score disjoint groups and the union of both no-direct groups."""
    buckets = {}
    if second is None:
        second = [None] * len(rows)
    for group, label, row, alt in zip(groups, labels, rows, second, strict=True):
        if group not in {"single", "direct", "external", "none"}:
            raise ValueError("unknown group")
        if alt is not None:
            if tuple(map(tuple, row["bits_linked"])) != tuple(map(tuple, alt["base"])) or row.keys() & alt.keys():
                raise ValueError("expected matching baseline and distinct arm names")
            row = {**row, **alt}
        buckets.setdefault(group, []).append((label, row))
        if group in {"external", "none"}:
            buckets.setdefault("no_direct", []).append((label, row))
    return {name: assess(*zip(*pairs), changed, prefix=prefix) for name, pairs in buckets.items()}
