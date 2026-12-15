"""Adaptive fourth read from the verified prefix and resident 8B heading graph."""
from atlas.benchmarks.embedding_two_leads import after_two, linked_order
from atlas.benchmarks.verified_opens import OpenLedger, read_ranked


def _next(bank, opened, remaining, mode):
    """Prefer following an opened source still disconnected from other reads."""
    links = bank.mentions.links
    ids = list(dict.fromkeys(bank._source_pos[p.source_id] for p, _ in opened))
    if len(ids) != 3:
        return None
    paired = set()
    edges = []
    for src in ids:
        for j in range(links.indptr[src], links.indptr[src + 1]):
            dst = int(links.indices[j])
            if dst in ids:
                paired.update((src, dst))
                continue
            pointer = bank.pointers[dst]
            if pointer.byte_end - pointer.byte_start <= remaining:
                edges.append((src, dst, links.data[j]))
    if mode != "any":
        if len(paired) != 2:
            return None
        edges = [e for e in edges if (e[0] in paired) == (mode == "paired")]
    if not edges:
        return None
    _, dest, _ = max(edges, key=lambda edge: (edge[2], -edge[1]))
    return bank.pointers[dest]


def read(bank, request, vector, ledger, *, mode="unpaired", stop=None):
    """Keep the combined first three reads, optionally change the fourth.

    Returns verified pairs. Source-level links can reflect unread portions.
    The heading rule never uses the question's support labels or answer.
    """
    if mode not in ("combined", "repeat", "any", "unpaired", "paired"):
        raise ValueError("unknown fourth-read policy")
    plan = linked_order(bank, request, vector)
    promote = after_two(bank, plan, vector)
    validate = plan.preview._validator(ledger)
    original = tuple(row[0] for row in plan.preview._details)
    opened = ()

    def observe(pairs):
        nonlocal opened
        opened = pairs
        if stop is None:
            return False
        before = (ledger.calls, ledger.verified, ledger.bytes_read)
        done = stop(pairs)
        if before != (ledger.calls, ledger.verified, ledger.bytes_read):
            raise RuntimeError("stopping rule changed ledger")
        return done

    def rank(_):
        order = original
        updated = False
        while ledger.calls < ledger.max_calls and ledger.bytes_read < ledger.max_bytes:
            room = ledger.max_bytes - ledger.bytes_read
            seen = {p for p, _ in opened}
            if not updated and len(opened) >= 2:
                proposed = promote(opened, original)
                if proposed is not None:
                    order = proposed
                    updated = True
            elif len(opened) == 3 and mode != "combined":
                if mode == "repeat":
                    order = promote(opened, original)
                else:
                    extra = _next(bank, opened, room, mode)
                    if extra is not None:
                        order = (extra, *original)
            choice = next((p for p in order if p not in seen
                           and p.byte_end - p.byte_start <= room), None)
            if choice is None:
                return
            yield choice

    return read_ranked(ledger, request.question, rank, validate=validate, stop=observe)


def compare(bank, request, vector, paths):
    rows = {}
    for mode in ("combined", "repeat", "any", "paired", "unpaired"):
        ledger = OpenLedger(paths, request.preview.max_calls, request.preview.max_bytes)
        pairs = read(bank, request, vector, ledger, mode=mode)
        row = [(p.source_id, p.byte_start, p.byte_end) for p, _ in pairs]
        if ledger.verified != ledger.calls or ledger.calls != len(row):
            raise RuntimeError("unverified read")
        if rows and row[:3] != rows["combined"][:3]:
            raise RuntimeError("unexpected earlier change")
        rows[mode] = row
    return rows
