"""Question-only orientation on a single mixed public development inventory."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from atlas.benchmarks.embedding_mentions import compile_mentions
from atlas.benchmarks.portable_directory import Directory, build, _unit
from atlas.benchmarks.verified_opens import OpenLedger
from atlas.snapshot import Pointer


def replay(banks, *, questions=None, compare_reads=False):
    if compare_reads and questions is None:
        raise ValueError("read comparison needs the external search ranking")
    bodies = [body for bank in banks.values() for body in bank[0]]
    ids = [sha256(body).hexdigest() for body in bodies]
    if len(set(ids)) != len(ids):
        raise ValueError("expected disjoint inventories")
    order = np.argsort(ids)
    positions = np.argsort(order)
    data = dict(zip(ids, bodies))
    pointers = [Pointer(j, ids[i], "1", 0, len(bodies[i]), ids[i], 1, 1)
                for j, i in enumerate(order)]
    links = compile_mentions(pointers, data)
    rows = np.concatenate([bank[1] for bank in banks.values()])[order]
    digest = sha256("".join(sorted(ids)).encode())
    digest.update(rows.tobytes())
    start = perf_counter()
    blob, receipt = build(rows, links, bank_digest=digest.hexdigest())
    directory = Directory(blob, digest=receipt, bank_digest=digest.hexdigest())
    stats = dict(sources=len(rows), directory_bytes=len(blob), row_bytes=rows.nbytes,
                 edges=links.nnz, build_seconds=perf_counter()-start)
    with TemporaryDirectory() as tmp:
        paths = {i: Path(tmp)/str(i) for i in range(len(rows))}
        for i, p in enumerate(pointers):
            paths[i].write_bytes(data[p.source_id])
        search = None
        if questions is not None:
            from atlas.benchmarks.joint_mteb_diffusion import BM25Index
            search = BM25Index.build([data[p.source_id].decode() for p in pointers])
        results = _evaluate(banks, directory, rows, positions, paths, pointers, questions, search,
                            compare_reads)
    return stats, results


def _evaluate(banks, directory, rows, positions, paths, pointers, questions, search, compare_reads):
    results = []
    sizes = [p.byte_end for p in pointers]
    offset = 0
    full = _unit(rows)
    for panel, (sources, _, _, queries, targets) in banks.items():
        if search is not None and len(questions[panel]) != len(queries):
            raise ValueError("misaligned questions")
        for ordinal, (query, gold) in enumerate(zip(queries, targets, strict=True)):
            target = {int(positions[offset+i]) for i in gold}
            exact = np.argsort(-(full @ _unit(query)), kind="stable")
            plans = {"exact": exact[:128], "codes": directory.order(query)[:128]}
            arms = ["plain", "links", "shuffled"]
            if search is not None:
                from atlas.benchmarks.joint_mteb_diffusion import _tokens
                scores, touched = search.score(_tokens(questions[panel][ordinal]))
                lexical = np.argsort(-scores, kind="stable")
                positive = lexical[scores[lexical] > 0]
                arms.extend(["lexical", "hybrid", "hybrid_plain"])
            for policy in arms:
                calls = []

                def gather(indices):
                    calls.extend(indices)
                    return rows[indices]

                if policy == "lexical":
                    plans[policy] = directory.rerank(query, gather, lexical)
                elif policy in ("hybrid", "hybrid_plain"):
                    mode = "links" if policy == "hybrid" else "plain"
                    plans[policy] = directory.route(query, gather, policy=mode, search=positive)
                else:
                    plans[policy] = directory.route(query, gather, policy=policy)
                if len(calls) != len(set(calls)) or len(calls) != min(128, len(rows)):
                    raise RuntimeError("wrong vector budget")
            result = dict(panel=panel, ordinal=ordinal, supports=len(target))
            if search is not None:
                result["postings"] = touched
            for name, ranking in plans.items():
                result[name + "_same"] = int(ranking[0] == exact[0])
                result[name + "_lead"] = int(ranking[0] in target)
                result[name + "_eight"] = int(target.issubset(ranking[:8]))
                result[name + "_pool"] = int(target.issubset(ranking))
                ledger = OpenLedger(paths, 8, 4096)
                selected = directory.plan(exact if name == "exact" else ranking, sizes)
                for i in selected:
                    if ledger.open(i, 0, sizes[i], pointers[i].sha256) is None:
                        raise ValueError("unverified source")
                result[name + "_full"] = int(target.issubset(selected))
                result[name + "_calls"] = ledger.calls
                result[name + "_bytes"] = ledger.bytes_read
                result[name + "_off"] = sum(sizes[i] for i in set(selected) - target)
                if compare_reads and name in ("lexical", "hybrid"):
                    _compare_reads(result, name, directory, ranking, positive, sizes, paths,
                                   pointers, target, selected)
            results.append(result)
        offset += len(sources)
    return results


def _compare_reads(result, name, directory, ranking, positive, sizes, paths, pointers, target, base):
    """Each variant sees the same 128 positions and the original first choices."""
    for policy in ("paired", "fusion"):
        for matched in (False, True):
            calls = len(base) if matched else 8
            budget = sum(sizes[i] for i in base) if matched else 4096
            ledger = OpenLedger(paths, calls, budget)
            selected = directory.plan(ranking, sizes, limit=calls, max_bytes=budget,
                                      tail_policy=policy, search=positive) if calls else []
            if not set(selected).issubset(ranking) or len(selected) != len(set(selected)):
                raise ValueError("invalid shortlist read")
            if selected[:1] != base[:1]:
                raise ValueError("first source changed")
            for i in selected:
                if ledger.open(i, 0, sizes[i], pointers[i].sha256) is None:
                    raise ValueError("unverified tail")
            key = name + "_" + policy + ("_matched" if matched else "")
            result[key + "_full"] = int(target.issubset(selected))
            result[key + "_calls"] = ledger.calls
            result[key + "_bytes"] = ledger.bytes_read
            result[key + "_off"] = sum(sizes[i] for i in set(selected) - target)
            result[key + "_changed"] = int(set(selected) != set(base))
