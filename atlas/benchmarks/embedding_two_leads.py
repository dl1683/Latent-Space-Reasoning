"""Offline discovery of missing source IDs after two leads. See embedding_map_session.md."""
from collections import Counter
from itertools import combinations

import numpy as np

from atlas.benchmarks.embedding_implicit import unit
from atlas.benchmarks.embedding_source_map import BinaryRows, rotate


def orders(bank, associations, question, vector, leads, exclude=()):
    """Return private rankings. Does not take support labels or open any files."""
    if bank._binding is not associations._binding or not isinstance(bank.table, BinaryRows):
        raise ValueError("expected a shared binary map")
    if len(bank.pointers) < 3 or len(leads) != 2 or isinstance(exclude, str):
        raise ValueError("expected two leads, a collection of exclusions and a third source")
    blocked = set(exclude) | set(leads)
    paths = associations.connections(*leads, question=question, exclude=blocked, limit=16)
    table = bank.table
    ids = [bank._source_pos[s] for s in leads]

    def rows(indices):
        bits = np.unpackbits(table.codes[indices], axis=1)
        return (bits.astype(np.float32) * 2 - 1) / np.float32(bits.shape[1] ** .5)

    def rank(scores):
        order = np.argsort(-scores, kind="stable")[:len(blocked) + 16]
        return [bank.pointers[j].source_id for j in order
                if bank.pointers[j].source_id not in blocked][:16]

    q = rotate(unit(unit(vector) - bank.center), table.signs)
    base = table.scores_rotated(q)
    left, right = rows(ids)
    a, b = map(table.scores_rotated, (left, right))
    # Donors may be in the original proposal list even when destinations cannot.
    top = np.argsort(-base, kind="stable")[:10]
    donors = [j for j in top if j not in ids][:8]
    center = rows(donors).mean(axis=0)
    contrast = center - (left + right) / 2
    result = dict(path=[p["source_id"] for p in paths["paths"]],
                  mean=rank(a + b), either=rank(np.maximum(a, b)), both=rank(np.minimum(a, b)),
                  question=rank(base), neighbors=rank(table.scores_rotated(q + center)),
                  discount=rank(table.scores_rotated(q - (left + right) / 2)),
                  contrast=rank(table.scores_rotated(q + contrast)))
    bank._binding.validate()
    return result


def assess(bank, associations, questions, vectors, traces, labels, changed, mode):
    """Count trials finding any additional required source. Oracle repeats questions."""
    if mode not in ("oracle", "live", "outside"):
        raise ValueError("unknown lead protocol")
    stats = Counter()
    for question, vector, trace, label in zip(questions, vectors, traces, labels, strict=True):
        if changed.intersection(label):
            continue
        opened = list(dict.fromkeys(s for s, *_ in trace["opened"]))
        exclude = {s for s, *_ in trace["initial"]} if mode == "outside" else set()
        pairs = combinations(sorted(label), 2) if mode == "oracle" else [opened[:2]]
        for leads in pairs:
            target = set(label) - set(leads) - exclude
            if not target or len(leads) < 2:
                continue
            result = orders(bank, associations, question, vector, leads, exclude)
            stats["trials"] += 1
            stats["paths"] += bool(result["path"])
            base = bool(target.intersection(result["question"][:8]))
            for name, order in result.items():
                for k in (1, 4, 8, 16):
                    hit = bool(target.intersection(order[:k]))
                    stats[name, k] += hit
                    if k == 8 and hit != base:
                        stats[name, "win" if hit else "loss"] += 1
    return stats


def compare_reads(bank, request, vector, paths):
    """Promote one opening after two distinct sources. Keep the rest of the plan."""
    from atlas.benchmarks.verified_opens import OpenLedger

    if bank._binding is not request.preview._binding or not isinstance(bank.table, BinaryRows):
        raise ValueError("expected request from this binary map")
    result = {}
    for policy in ("base", "question", "discount", "wrong"):
        def replan(opened, initial):
            leads = list(dict.fromkeys(p.source_id for p, _ in opened))
            if len(leads) < 2:
                return None
            q = rotate(unit(unit(vector) - bank.center), bank.table.signs)
            if policy != "question":
                ids = np.array([bank._source_pos[s] for s in leads])
                if policy == "wrong":
                    ids = (ids + len(bank.pointers) // 2) % len(bank.pointers)
                codes = np.unpackbits(bank.table.codes[ids], axis=1).astype(np.float32)
                q -= ((codes * 2 - 1) / np.float32(len(q) ** .5)).mean(axis=0)
            scores = bank.table.scores_rotated(q)
            for i in np.argsort(-scores, kind="stable"):
                pointer = bank.pointers[i]
                if pointer.source_id not in leads:
                    return (pointer, *initial)
            return initial

        ledger = OpenLedger(paths, request.preview.max_calls, request.preview.max_bytes)
        pairs, _ = request.record(ledger, replan=None if policy == "base" else replan)
        if ledger.verified != len(pairs) or ledger.calls != len(pairs):
            raise RuntimeError("unverified read")
        result[policy] = [(p.source_id, p.byte_start, p.byte_end) for p, _ in pairs]
    return result
