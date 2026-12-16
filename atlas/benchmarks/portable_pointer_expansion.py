"""Test out-of-pool pointers against the same two 8B anchors and read budget."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from atlas.benchmarks.embedding_phrase_route import PhraseRoute
from atlas.benchmarks.portable_corpus_basis import follow_pair
from atlas.benchmarks.portable_directory_replay import _inventory
from atlas.benchmarks.portable_pair_audit import orient
from atlas.benchmarks.portable_pointers import Pointers, _extend, build
from atlas.benchmarks.verified_opens import OpenLedger


def expand(plan, sizes, links, *, pool=None, permutation=None, policy="pair", matched=False,
           anchors=None):
    """Extend a follow_pair plan with phrase pointers, then resume affordable reads."""
    if links.shape != (len(sizes), len(sizes)):
        raise ValueError("misaligned phrase index")
    if policy not in ("pair", "delayed", "lead"):
        raise ValueError("unknown expansion policy")
    if anchors is not None and (policy != "delayed" or len(anchors) > 2
                                or any(type(i) is not int or i not in (0, 1) for i in anchors)):
        raise ValueError("expected at most two delayed anchor positions")
    keep = {"pair": 2, "delayed": 4, "lead": 1}[policy]
    budget = sum(sizes[i] for i in plan) if matched else 4096
    limit = len(plan) if matched else 8
    seeds = (plan[:1 if policy == "lead" else 2] if anchors is None
             else [plan[i] for i in anchors if i < len(plan)])

    def neighbors(seed):
        start, end = links.indptr[seed:seed+2]
        ids = links.indices[start:end]
        for pos in np.argsort(-links.data[start:end], kind="stable"):
            yield int(ids[pos] if permutation is None else permutation[ids[pos]])

    return _extend(plan, sizes, neighbors, seeds, keep, budget, limit,
                   lead=policy == "lead", pool=pool)


def _anchor_controls(plan, sizes, graph, pool):
    def delayed(anchors, **kwargs):
        return expand(plan, sizes, graph.links, policy="delayed", matched=True,
                      anchors=anchors, **kwargs)

    plans = dict(base=plan, first=delayed((0,)), second=delayed((1,)),
                 aa=delayed((0, 0)), ab=delayed((0, 1)), ba=delayed((1, 0)),
                 bb=delayed((1, 1)), inside=delayed((0, 1), pool=pool),
                 shuffled=delayed((0, 1), permutation=graph.permutation))
    cap = sum(sizes[i] for i in plan)
    for selected in plans.values():
        if (selected[:4] != plan[:4] or len(selected) > len(plan)
                or len(set(selected)) != len(selected) or sum(sizes[i] for i in selected) > cap):
            raise RuntimeError("changed prefix or exceeded original plan")
    return plans


def audit(banks, *, anchor_controls=False, competition=False, neighbors=False, seed_policy=False):
    if sum((anchor_controls, competition, neighbors, seed_policy)) > 1:
        raise ValueError("choose one replay")
    directory, rows, positions, pointers, data, _ = _inventory(banks, "fixed")
    sizes = [p.byte_end for p in pointers]
    graph = PhraseRoute([data[p.source_id] for p in pointers])
    if competition or neighbors:
        from atlas.benchmarks.portable_competition import ceiling, compile_controls, propose
        from atlas.benchmarks.portable_neighbors import compile_neighbors, seed_bounds
        compiler = compile_neighbors if neighbors else compile_controls
        controls = compiler(graph, rows, directory, pointers)
    if anchor_controls or seed_policy:
        from atlas.benchmarks.portable_seed_policy import policies
        blob, pin = build(graph, bank_digest=directory.bank_digest,
                          source_digests=[p.sha256 for p in pointers])
        compact = Pointers(blob, digest=pin, bank_digest=directory.bank_digest, count=len(rows))
    results = []
    with TemporaryDirectory() as tmp:
        paths = {i: Path(tmp)/str(i) for i in range(len(rows))}
        for i, p in enumerate(pointers):
            paths[i].write_bytes(data[p.source_id])
        offset = 0
        for panel, (sources, _, _, queries, targets) in banks.items():
            for ordinal, (query, gold) in enumerate(zip(queries, targets, strict=True)):
                calls = []

                def gather(ids):
                    calls.extend(ids)
                    return rows[ids]

                order, scores = orient(directory, query, gather)
                pool = set(order)
                if len(calls) != min(128, len(rows)) or len(pool) != len(calls) or set(calls) != pool:
                    raise RuntimeError("wrong vector budget")
                plan = follow_pair(directory, order, sizes, scores["partner_rank"])
                if seed_policy:
                    plans, options = policies(order, plan, sizes, compact)
                elif competition or neighbors:
                    plans = propose(plan, sizes, controls)
                elif anchor_controls:
                    plans = _anchor_controls(plan, sizes, graph, pool)
                    if compact.extend(plan, sizes) != plans["ab"]:
                        raise RuntimeError("packed pointers changed read order")
                else:
                    plans = dict(base=plan, inside=expand(plan, sizes, graph.links, pool=pool),
                                 outside=expand(plan, sizes, graph.links),
                                 lead=expand(plan, sizes, graph.links, policy="lead"),
                                 delayed=expand(plan, sizes, graph.links, policy="delayed"),
                                 matched=expand(plan, sizes, graph.links, policy="delayed", matched=True),
                                 random=expand(plan, sizes, graph.links, permutation=graph.permutation))
                target = {int(positions[offset+i]) for i in gold}
                result = dict(panel=panel, ordinal=ordinal, supports=len(target),
                              lead_hit=int(plan[0] in target) if plan else 0,
                              in_pool=int(target <= pool))
                if seed_policy:
                    result["switch"] = int(any(target.issubset(p) for p in options))
                    for name, selected in plans.items():
                        result[name+"_changed"] = int(set(selected) != set(plans["base"]))
                        result[name+"_pair"] = options.index(selected)
                if competition:
                    result["reachable"] = int(ceiling(plan, sizes, controls["raw"], plans["base"], target))
                    result["changed"] = int(plans["base"] != plans["joint"])
                if neighbors:
                    for name, table in controls.items():
                        result[name+"_reachable"] = int(ceiling(plan, sizes, table, plans["base"], target))
                        result[name+"_changed"] = int(plans["base"] != plans[name])
                        result[name+"_available"] = int(target.issubset(
                            set(plan).union(*(table.neighbors(i) for i in plan[:2]))))
                        if name in ("raw", "mix_dense", "mix_joint"):
                            switch, bound = seed_bounds(plan, sizes, table, plans["base"], target)
                            result[name+"_seed_switch"] = switch
                            result[name+"_seed_bound"] = bound
                for name, selected in plans.items():
                    ledger = OpenLedger(paths, 8, 4096)
                    for i in selected:
                        if ledger.open(i, 0, sizes[i], pointers[i].sha256) is None:
                            raise RuntimeError("unverified open")
                    for count in ((8,) if anchor_controls else (4, 8)):
                        key = name + str(count)
                        prefix = selected[:count]
                        result[key+"_full"] = int(target <= set(prefix))
                        result[key+"_calls"] = len(prefix)
                        result[key+"_bytes"] = sum(sizes[i] for i in prefix)
                        result[key+"_new_hits"] = len(target.intersection(prefix) - pool)
                results.append(result)
            offset += len(sources)
    return results


def switches(load, seeds=(None, 17, 43, 91), *, anchor_controls=False):
    """Use cached document and question vectors. Rebuild the graph on every revision."""
    from atlas.benchmarks.embedding_switch import panel

    results = []
    for seed in seeds:
        for edited in (False, True):
            data, cases = panel(edited, seed=seed)
            positions = {k: i for i, k in enumerate(data)}
            rows = np.stack([load(body.decode(), "d") for body in data.values()])
            queries = np.stack([load(case[0], "q") for case in cases])
            targets = [{positions[a], positions[b]} for _, a, b, _, _ in cases]
            bank = list(data.values()), rows, None, queries, targets
            rows = audit({"switch": bank}, anchor_controls=anchor_controls)
            for row, case in zip(rows, cases, strict=True):
                row.update(seed=str(seed), edited=int(edited), changed=int(case[-1]))
                results.append(row)
    return results


def discoveries(rows, pairs):
    """Separate full-budget gains from changes in read order. Accept CSV dictionaries."""
    prior = {(p["panel"], int(p["ordinal"])): p for p in pairs if not int(p["missing"])}
    if len(prior) != len(rows):
        raise ValueError("different question sets")
    for row in rows:
        key = row["panel"], int(row["ordinal"])
        p = prior.pop(key, None)
        if p is None or int(p["supports"]) != int(row["supports"]):
            raise ValueError("unaligned questions")
        if any(int(row["matched4_"+k]) != int(row["base4_"+k]) for k in ("calls", "bytes", "full")):
            raise ValueError("changed early prefix outcome")
        if any(int(row["matched8_"+k]) > int(row["base8_"+k]) for k in ("calls", "bytes")):
            raise ValueError("budget exceeded")
        full = int(row["matched8_full"])
        base = int(row["base8_full"])
        prior_hit = any(int(p[k]) for k in ("dense_8", "joint_8", "base_8")) or base
        yield dict(panel=key[0], ordinal=key[1], wrong_lead=1-int(row["lead_hit"]),
                   gain=int(full > base), loss=int(full < base),
                   outside_gain=int(full > base and not int(row["in_pool"])),
                   new_vs_union=int(full and not prior_hit),
                   lost_vs_union=int(not full and prior_hit))
