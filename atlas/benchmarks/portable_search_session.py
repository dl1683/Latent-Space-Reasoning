"""Up to two search calls sharing one verified read budget on the portable 8B map."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from atlas.benchmarks.joint_mteb_diffusion import BM25Index, PRF_EXPANSION_TERMS, _tokens
from atlas.benchmarks.portable_directory import Directory, build
from atlas.benchmarks.portable_remaining import Reader, export
from atlas.benchmarks.verified_opens import OpenLedger


ARMS = ("bm25", "dense", "graph", "directory", "graph_follow", "directory_follow")


def passage_search(lex, tokens, raw):
    """Use distinct new terms from a verified source with postings in other documents."""
    terms = set(_tokens(raw.decode())) - set(tokens)
    shared = sorted((t for t in terms if len(lex.postings[t][0]) > 1),
                    key=lambda t: (-lex.idf[t], t))
    return lex.score(shared)


def session(index, directory, lex, paths, question, vector, arm, *, bridge=False,
            bridge_mode="latest", association=None):
    """Feedback comes only from the first successful ledger open.

    With bridge enabled, reuse skips the second search, ignore runs it
    without opening the proposal, and first/latest open the proposal if
    affordable and select the respective lead for follow arms.
    """
    if arm not in ARMS:
        raise ValueError("unknown session arm")
    if association is not None and (bridge_mode != "reuse" or arm != "graph_follow"):
        raise ValueError("association requires graph follow with one search")
    if bridge_mode not in ("reuse", "ignore", "first", "latest") or (not bridge and bridge_mode != "latest"):
        raise ValueError("invalid passage mode")
    ledger = OpenLedger(paths, 8, 4096)
    tokens = _tokens(question)
    extra = []
    opened = []
    selected = set()
    postings = 0
    for turn in range(2):
        if bridge and turn:
            # Resume the initial search order after one fresh passage proposal.
            if bridge_mode != "reuse":
                related, touched = passage_search(lex, tokens, raw)
                postings += touched
        else:
            scores, touched = lex.score(tokens, extra_terms=extra)
            postings += touched
        order = np.argsort(-scores, kind="stable")
        hits = [int(i) for i in order[:128] if scores[i] > 0]
        remaining = ledger.max_bytes - ledger.bytes_read
        limit = ledger.max_calls - ledger.calls if turn else 1
        if remaining == 0 or not limit:
            break
        if bridge and turn and bridge_mode in ("first", "latest"):
            for candidate in np.argsort(-related, kind="stable")[:128]:
                if related[candidate] <= 0:
                    break
                if candidate not in selected and index.sizes[candidate] <= remaining:
                    receipt = index._candidate(candidate)
                    if ledger.open(receipt["id"], 0, receipt["bytes"], receipt["sha256"]) is None:
                        raise ValueError("unverified passage proposal")
                    selected.add(int(candidate))
                    opened.append(receipt)
                    remaining -= receipt["bytes"]
                    limit -= 1
                    break
            if not remaining or not limit:
                break
        follow = None
        if opened and arm.endswith("_follow"):
            follow = opened[0 if bridge_mode == "first" else -1]["id"]
        anchor = index.positions[follow] if follow is not None else None
        if arm.startswith("directory"):
            plan = index.orient(directory, vector=vector, search=[str(index.ids[i]) for i in hits],
                                opened=opened, limit=limit, max_bytes=remaining,
                                follow_id=follow)
        elif arm.startswith("graph"):
            # Only the returned search hits carry rank information. All
            # remaining source positions are in canonical order.
            tail = np.ones(len(scores), bool)
            tail[hits] = False
            ranking = directory.rerank(vector, index.gather,
                                        np.r_[np.asarray(hits, dtype=int), np.flatnonzero(tail)],
                                        exclude=selected, follow=anchor)
            if anchor is None:
                picked = directory.plan(ranking, index.sizes, limit=limit, max_bytes=remaining)
            else:
                picked = directory.plan(np.r_[anchor, ranking], index.sizes, limit=limit+1,
                                        max_bytes=remaining+int(index.sizes[anchor]))[1:]
            plan = [index._candidate(i) for i in picked]
        else:
            candidates = [i for i in hits if i not in selected]
            if arm == "dense" and candidates:
                values = index.gather(candidates) @ vector
                candidates = [candidates[i] for i in np.argsort(-values, kind="stable")]
            plan = []
            for i in candidates:
                if len(plan) == limit:
                    break
                if index.sizes[i] <= remaining:
                    plan.append(index._candidate(i))
                    remaining -= int(index.sizes[i])
        if turn and association is not None:
            from atlas.benchmarks.portable_association import promote
            plan = promote(index, plan, int(association[anchor]), limit, remaining)
        if not plan:
            break
        for receipt in plan:
            key = receipt["id"]
            raw = ledger.open(key, 0, receipt["bytes"], receipt["sha256"])
            i = index.positions[key]
            if raw is None or i in selected:
                raise ValueError("invalid verified session read")
            selected.add(i)
            opened.append(receipt)
            if not turn and not bridge:
                terms = set(_tokens(raw.decode())) - set(tokens)
                extra = sorted(terms, key=lambda t: (-lex.idf[t], t))[:PRF_EXPANSION_TERMS]
    return selected, ledger.calls, ledger.bytes_read, postings


def replay(ids, bodies, rows, graph, cases, *, runtime, bridge=False, anchor_study=False,
           association_study=False):
    if association_study and (anchor_study or bridge):
        raise ValueError("run association study separately")
    if anchor_study and bridge:
        raise ValueError("anchor study already includes passage search")
    jobs = [(arm, arm, bridge, "latest") for arm in ARMS]
    partners = {}
    if association_study:
        from atlas.benchmarks.portable_association import associations
        partners = associations(rows, graph)
        jobs = [(name, "graph_follow", True, "reuse") for name in ("base", *partners)]
    if anchor_study:
        jobs = [(arm + "_" + mode, arm, mode != "expanded",
                 "latest" if mode == "expanded" else mode)
                for arm in ("graph_follow", "directory_follow")
                for mode in ("expanded", "ignore", "first", "latest")]
    blob, digest = export(ids, bodies, rows, graph, runtime=runtime)
    index = Reader(blob, digest=digest, runtime=runtime)
    snapshot, pin = build(rows, graph, bank_digest=digest)
    directory = Directory(snapshot, digest=pin, bank_digest=digest)
    lex = BM25Index.build([b.decode() for b in bodies])
    with TemporaryDirectory() as tmp:
        paths = {key: Path(tmp)/str(i) for i, key in enumerate(ids)}
        for key, body in zip(ids, bodies, strict=True):
            paths[key].write_bytes(body)
        for panel, ordinal, question, vector, target in cases:
            plans = {name: session(index, directory, lex, paths, question, vector, arm,
                                   bridge=use_bridge, bridge_mode=mode, association=partners.get(name))
                     for name, arm, use_bridge, mode in jobs}
            words = set(_tokens(question))
            zero = {i for i in target if words.isdisjoint(lex.tokens_by_document[i])}
            result = dict(panel=panel, ordinal=ordinal, supports=len(target), zero=len(zero))
            for arm, (chosen, calls, spent, postings) in plans.items():
                result[arm+"_full"] = int(target <= chosen)
                result[arm+"_hits"] = len(target & chosen)
                result[arm+"_zero"] = len(zero & chosen)
                result[arm+"_calls"] = calls
                result[arm+"_spent"] = spent
                result[arm+"_off"] = sum(len(bodies[i]) for i in chosen - target)
                result[arm+"_postings"] = postings
                if anchor_study or association_study:
                    continue
                result[arm+"_new_zero"] = len((zero & chosen) - plans["dense"][0])
                result[arm+"_unique_zero"] = len((zero & chosen) - plans["graph_follow"][0]
                                                 - plans["dense"][0] - plans["bm25"][0])
            yield result
