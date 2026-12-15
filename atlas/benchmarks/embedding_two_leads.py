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


def after_two(bank, request, vector, *, policy="protected"):
    """Build a Request.record callback. Bind to the original query and budget.

    Protect the next affordable source when an opened source mentions its
    heading. Otherwise promote a new opening using a discounted query.
    """
    if bank._binding is not request.preview._binding or not isinstance(bank.table, BinaryRows):
        raise ValueError("expected request from this binary map")
    if policy not in ("question", "discount", "wrong", "protected", "protected_wrong"):
        raise ValueError("unknown lead policy")
    if np.shape(vector) != bank.center.shape:
        raise ValueError("expected one query vector")
    bank._binding.validate()
    query = rotate(unit(unit(vector) - bank.center), bank.table.signs)

    def replan(opened, initial):
        leads = list(dict.fromkeys(p.source_id for p, _ in opened))
        if len(leads) < 2:
            return None
        bank._binding.validate()
        ids = np.array([bank._source_pos[s] for s in leads])
        if policy in ("protected", "protected_wrong"):
            seen = {p for p, _ in opened}
            remaining = request.preview.max_bytes - sum(len(raw) for _, raw in opened)
            following = next((p for p in initial if p not in seen
                              and p.byte_end - p.byte_start <= remaining), None)
            if following is not None:
                target = bank._source_pos[following.source_id]
                if any(bank.mentions.links[i, target] for i in ids):
                    return initial
        q = query.copy()
        if policy != "question":
            if policy in ("wrong", "protected_wrong"):
                ids = (ids + len(bank.pointers) // 2) % len(bank.pointers)
            codes = np.unpackbits(bank.table.codes[ids], axis=1).astype(np.float32)
            q -= ((codes * 2 - 1) / np.float32(len(q) ** .5)).mean(axis=0)
        scores = bank.table.scores_rotated(q)
        for i in np.argsort(-scores, kind="stable"):
            pointer = bank.pointers[i]
            if pointer.source_id not in leads:
                return (pointer, *initial)
        return initial

    return replan


def linked_order(bank, request, vector):
    """Move the linked-residual second scheduled pointer before adaptive reads.

    This policy depends only on the map, query and scheduled IDs. Preserve
    all skipped proposals for the subsequent budget-aware replan.
    """
    from dataclasses import replace
    from atlas.benchmarks.embedding_hybrid_second import _orders

    orders = _orders(bank, vector, request.preview)
    order = orders["base"]
    if len(order) < 3 or order[1] == orders["residual"][1]:
        return request
    a, b = (bank._source_pos[p.source_id] for p in order[:2])
    links = bank.mentions.links
    if links[a, b] or links[b, a]:
        return request
    rows = list(request.preview._details)
    pointers = [row[0] for row in rows]
    rows.insert(pointers.index(order[1]), rows.pop(pointers.index(orders["residual"][1])))
    return replace(request, preview=replace(request.preview, _details=tuple(rows)))


def compare_reads(bank, request, vector, paths, *, policies=("base", "question", "discount", "wrong")):
    """Promote one opening after two distinct sources. Keep the rest of the plan."""
    from atlas.benchmarks.verified_opens import OpenLedger

    if bank._binding is not request.preview._binding or not isinstance(bank.table, BinaryRows):
        raise ValueError("expected request from this binary map")
    result = {}
    for policy in policies:
        active = request
        if policy in ("linked", "combined", "combined_wrong"):
            active = linked_order(bank, request, vector)
            policy_name = {"linked": "base", "combined": "protected",
                           "combined_wrong": "protected_wrong"}[policy]
        else:
            policy_name = policy
        replan = None if policy_name == "base" else after_two(bank, active, vector, policy=policy_name)
        ledger = OpenLedger(paths, request.preview.max_calls, request.preview.max_bytes)
        pairs, _ = active.record(ledger, replan=replan)
        if ledger.verified != len(pairs) or ledger.calls != len(pairs):
            raise RuntimeError("unverified read")
        result[policy] = [(p.source_id, p.byte_start, p.byte_end) for p, _ in pairs]
    return result
