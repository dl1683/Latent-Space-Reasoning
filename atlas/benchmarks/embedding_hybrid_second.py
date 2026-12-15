"""Choose the second passage without changing the affordable set.

    plan = bank.preview(vector, max_calls=8, max_bytes=3072,
                        search_order=linked, rerank_links=True)
    pending = read(bank, vector, plan, OpenLedger(paths, 8, 3072),
                   question, stream=True)
    first_two = tuple(islice(pending, 2))
    # Continue the same iterator if needed.

Import islice from itertools and OpenLedger from verified_opens. Supply
the same binary map and query vector used in the preview. The original
preview describes the original order. This opt-in reader can promote one
later span to second. Only scheduled reads participate. Use the full
intended budget when constructing the preview. A two-call plan has no
room to reorder. No extra embedding or source read is needed.

For the first scheduled span of each distinct source, unpack its map row
to a unit sign vector x. With the rotated, centered unit query q and
first source vector a, choose the highest q·x - (q·a)(a·x) among other
sources. Source scores cover the entire document, including when a
search result points to a later span. Keep the remaining order stable.
The fixed set fits both budgets in every order. Stop or pause decisions
can change actual spend. Per-question prefix bytes need not be identical.

Replay on the 6606-source centered binary snapshot from embedding_code_controls.
Use the linked hybrid preview in embedding_map_transfer. For each order
from _orders use a fresh eight-call 3072-byte ledger and read_ranked with
the same generation validator. Check against plan.read and read above.
Grade verified prefixes on the same 560 prose questions as embedding_lead_control
and all 160 CosQA cases, including changed targets as misses. Code requires
all labeled bytes. Query promotes by q·x alone. Rotated shifts affinities
by half the number of non-lead candidates, rounded down.

                         After two reads                   Base to residual
                   Base   Query   Residual   Rotated    Four     Six    Eight
    2Wiki /400      180    158      197        130     302/312 336/338   349
    2Wiki /80        31     28       35         21      59/61   66/66     68
    MuSiQue /80      26     25       26         22      41/44   46/46     49
    CosQA /160      123    138      132        135     142/142 148/148   151

On prose two-read paired wins/losses are 64/43 vs base. On code 15/6
vs base but 1/7 vs query. Across the 720 cases two reads used 557976
bytes for base and 543566 for residual. All arms preserved the exact
first pointer and full verified pointer set. These previously analyzed
TRAIN questions test ordering only. The mixed code and prose results
do not justify a universal default or an implicit discovery claim.
"""
import numpy as np

from atlas.benchmarks.embedding_implicit import unit
from atlas.benchmarks.embedding_source_map import BinaryRows, rotate
from atlas.benchmarks.verified_opens import read_ranked


def _orders(bank, vector, plan):
    if bank._binding is not plan._binding or not isinstance(bank.table, BinaryRows):
        raise ValueError("expected a preview from this binary bank")
    report = plan.describe()
    base = tuple(row[0] for row, meta in zip(plan._details, report["candidates"], strict=True)
                 if meta["read"] is not None)
    return _scheduled_orders(bank, vector, base)


def _scheduled_orders(bank, vector, base):
    if len(base) <= 2:
        return dict.fromkeys(("base", "query", "residual", "rotated"), base)
    # A source may appear in multiple spans. Only promote its first
    # scheduled span and never promote another span of the lead source.
    first = {}
    for p in base:
        first.setdefault(p.source_id, p)
    if len(first) < 2:
        return dict.fromkeys(("base", "query", "residual", "rotated"), base)
    ids = [bank._source_pos[s] for s in first]
    codes = bank.table.codes[ids]
    x = np.unpackbits(codes, axis=1).astype(np.float32) * 2 - 1
    x /= np.sqrt(x.shape[1])
    q = rotate(unit(unit(vector) - bank.center), bank.table.signs)
    scores = x @ q
    similarity = x[1:] @ x[0]
    choices = tuple(first.values())[1:]

    def promote(values):
        winner = choices[int(np.argmax(values))]
        return (base[0], winner, *(p for p in base[1:] if p != winner))

    bank._binding.validate()
    return dict(base=base, query=promote(scores[1:]),
                residual=promote(scores[1:] - scores[0] * similarity),
                rotated=promote(scores[1:] - scores[0] * np.roll(similarity, len(similarity) // 2)))


def selector(bank, vector, request, *, policy="linked_residual"):
    """Build a native_second callback using the original 8B query vector.

    No lead text or labels are consulted. The linked_residual policy keeps
    the proposed second read when either source names the other, otherwise
    using residual selection. See embedding_support_groups for limitations.
    """
    if bank._binding is not request.preview._binding or not isinstance(bank.table, BinaryRows):
        raise ValueError("expected a request from this binary bank")
    if policy not in ("base", "query", "residual", "rotated", "linked_residual"):
        raise ValueError("unknown second-read policy")

    def select(question, lead, choices):
        bank._binding.validate()
        if question != request.question:
            raise ValueError("question differs from request")
        if policy == "base" or len(choices) < 2:
            return None
        if policy == "linked_residual":
            a = bank._source_pos[lead[0].source_id]
            b = bank._source_pos[choices[0].source_id]
            links = bank.mentions.links
            if links[a, b] or links[b, a]:
                return None
        orders = _scheduled_orders(bank, vector, (lead[0], *choices))
        return orders["residual" if policy == "linked_residual" else policy][1]

    return select


def read(bank, vector, plan, ledger, question, *, stream=False, stop=None):
    """Pass the original query vector, preview and a fresh ledger matching its limits."""
    validate = plan._validator(ledger)
    order = _orders(bank, vector, plan)["residual"]
    return read_ranked(ledger, question, lambda _: order, validate=validate, stream=stream, stop=stop)
