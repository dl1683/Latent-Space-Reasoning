"""Development audit of two-source orientation before opening evidence."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from atlas.benchmarks.portable_directory import _unit
from atlas.benchmarks.portable_directory_replay import _inventory
from atlas.benchmarks.verified_opens import OpenLedger


def orient(directory, query, gather, *, exclude=()):
    """Return the original ranking and descriptive scores from the same vector fetches."""
    cache = {}

    def collect(ids):
        vectors = gather(ids)
        cache.update(zip(ids, vectors, strict=True))
        return vectors

    ranking = directory.route(query, collect, exclude=exclude)
    if len(ranking) < 2:
        raise ValueError("need two candidates")
    vectors = _unit(np.stack([cache[i] for i in ranking]))
    partner, scores, gain = complement(vectors, _unit(query))
    neighbors = directory.indices[directory.indptr[ranking[0]]:directory.indptr[ranking[0]+1]]
    linked = np.flatnonzero(np.isin(ranking[1:], neighbors))
    return ranking, dict(lead=float(scores[0]), second=float(scores[1]), gain=gain,
                         pair=float(max(0., scores[0])**2 + gain),
                         linked=float(scores[linked[0]+1]) if linked.size else -1.,
                         partner_rank=partner+1)


def complement(vectors, query):
    """Choose a zero-based partner position given unit vectors with the lead first."""
    scores = vectors @ query
    # Improvement in explained query energy from adding one source to the lead.
    # Only interior projections with both coefficients positive can add value.
    corr = np.clip(vectors[1:] @ vectors[0], -1., 1.)
    a, b = scores[0], scores[1:]
    residual = b - corr*a
    denom = 1. - corr*corr
    valid = (a > 0) & (a > corr*b) & (residual > 0) & (denom > 1e-6)
    gains = np.divide(residual**2, denom, out=np.zeros_like(residual), where=valid)
    partner = int(np.argmax(gains)) + 1 if gains.max() > 0 else 1
    return partner, scores, float(gains.max())


def partner_first(directory, ranking, sizes, partner_rank):
    """Prioritize the partner after an affordable lead, then resume the original plan."""
    plan = directory.plan(ranking, sizes)
    partner = int(ranking[partner_rank-1])
    if not plan or plan[0] != ranking[0] or sizes[partner] + sizes[plan[0]] > 4096:
        return plan
    result = [plan[0], partner]
    remaining = 4096 - sum(sizes[i] for i in result)
    for i in plan[1:]:
        if i != partner and len(result) < 8 and sizes[i] <= remaining:
            result.append(i)
            remaining -= sizes[i]
    return result


def audit(banks):
    directory, rows, positions, pointers, data, _ = _inventory(banks, "fixed")
    sizes = [p.byte_end for p in pointers]
    results = []
    with TemporaryDirectory() as tmp:
        paths = {i: Path(tmp)/str(i) for i in range(len(rows))}
        for i, p in enumerate(pointers):
            paths[i].write_bytes(data[p.source_id])
        offset = 0
        for panel, (sources, _, _, queries, targets) in banks.items():
            for ordinal, (q, gold) in enumerate(zip(queries, targets, strict=True)):
                target = sorted(int(positions[offset+i]) for i in gold)
                if len(target) < 2:
                    raise ValueError("expected multi-source questions")
                weakest = target[int(np.argmin(_unit(rows[target]) @ _unit(q)))]
                for excluded in ([], [weakest]):
                    calls = []

                    def gather(ids):
                        calls.extend(ids)
                        return rows[ids]

                    ranking, scores = orient(directory, q, gather, exclude=excluded)
                    if (len(calls) != min(128, len(rows)-len(excluded))
                            or len(set(calls)) != len(calls) or set(calls).intersection(excluded)):
                        raise RuntimeError("invalid vector fetch")
                    selected = directory.plan(ranking, sizes)
                    dense = partner_first(directory, ranking, sizes, 2)
                    joint = partner_first(directory, ranking, sizes, scores["partner_rank"])
                    for name, plan in [
                        ("base", selected), ("dense", dense), ("joint", joint),
                    ]:
                        ledger = OpenLedger(paths, 8, 4096)
                        opened = set()
                        for i in plan:
                            if ledger.open(i, 0, sizes[i], pointers[i].sha256) is None:
                                raise RuntimeError("unverified open")
                            opened.add(i)
                            if ledger.calls in (2, 4):
                                scores[f"{name}_{ledger.calls}"] = int(set(target) <= opened)
                        for n in (2, 4, 8):
                            scores.setdefault(f"{name}_{n}", int(set(target) <= opened))
                        scores[name+"_calls"] = ledger.calls
                        scores[name+"_bytes"] = ledger.bytes_read
                    # Both two-read options are verified prefixes. Fall back to
                    # dense if the proposed second read exceeds its actual cost.
                    for name, plan in (("dense", dense), ("joint", joint)):
                        scores[name+"_prefix_bytes"] = sum(sizes[i] for i in plan[:2])
                    fits = (len(joint[:2]) <= len(dense[:2])
                            and scores["joint_prefix_bytes"] <= scores["dense_prefix_bytes"])
                    scores["matched_2"] = scores["joint_2" if fits else "dense_2"]
                    scores["fits"] = int(fits)
                    partner = ranking[scores["partner_rank"]-1]
                    results.append(dict(panel=panel, ordinal=ordinal, missing=int(bool(excluded)),
                                        supports=len(target), **scores,
                                        lead_hit=int(ranking[0] in target),
                                        second_hit=int(ranking[1] in target),
                                        partner_hit=int(partner in target)))
            offset += len(sources)
    return results
