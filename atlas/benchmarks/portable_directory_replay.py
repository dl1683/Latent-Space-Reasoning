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


def growth(banks, questions):
    """Compare two append batches to one append and a fresh fit on identical sources."""
    from atlas.benchmarks.joint_mteb_diffusion import BM25Index
    from atlas.benchmarks.portable_remaining import Reader, export
    from atlas.benchmarks.portable_search_session import session

    if len(banks) != 3:
        raise ValueError("expected initial bank and two increments")
    vectors, data, cases, stats = {}, {}, [], []
    previous = None
    for step, (panel, (sources, matrix, _, queries, targets)) in enumerate(banks.items()):
        names = [sha256(b).hexdigest() for b in sources]
        if len(set(names)) != len(names) or data.keys() & set(names):
            raise ValueError("expected disjoint sources")
        data.update(zip(names, sources, strict=True))
        added = dict(zip(names, matrix, strict=True))
        vectors.update(added)
        for i, (text, vector, gold) in enumerate(zip(questions[panel], queries, targets, strict=True)):
            cases.append((panel, i, text, vector, {names[j] for j in gold}))
        keys = sorted(data)
        bodies = [data[k] for k in keys]
        rows = np.stack([vectors[k] for k in keys])
        pointers = [Pointer(i, k, "1", 0, len(data[k]), k, 1, 1) for i, k in enumerate(keys)]
        graph = compile_mentions(pointers, data)
        blob, pin = export(keys, bodies, rows, graph, runtime="cached-vl8")

        def make(label, parent=None):
            if parent is not None:
                directory, prior = parent
                batch = {k: vectors[k] for k in vectors.keys() - set(prior)}
            start = perf_counter()
            if parent is None:
                snapshot, digest = build(rows, graph, bank_digest=pin, row_keys=keys)
            else:
                snapshot, digest = directory.extend(batch, graph, bank_digest=pin,
                                                    prior_keys=prior, row_keys=keys)
            stats.append((label, len(keys), len(snapshot), perf_counter()-start))
            result = Directory(snapshot, digest=digest, bank_digest=pin)
            if parent is not None:
                dest = np.searchsorted(keys, prior)
                if not np.array_equal(result.codes[:, dest], directory.codes):
                    raise RuntimeError("prior code changed")
            return result

        current = make("original" if not step else "append", previous)
        previous = current, keys
        if step == 0:
            initial = previous
            original = {}
            arms = {"original": current}
        elif step == 1:
            continue
        else:
            if not np.array_equal(make("single", initial).codes, current.codes):
                raise RuntimeError("batch-dependent assignments")
            arms = {"extended": current, "refit": make("refit")}
        reader = Reader(blob, digest=pin, runtime="cached-vl8")
        lex = BM25Index.build([b.decode() for b in bodies])
        results = []
        with TemporaryDirectory() as tmp:
            paths = {k: Path(tmp)/str(i) for i, k in enumerate(keys)}
            for key in keys:
                paths[key].write_bytes(data[key])
            for name, i, text, vector, gold in cases:
                target = {reader.positions[k] for k in gold}
                row = dict(panel=name, ordinal=i)
                for arm, directory in arms.items():
                    chosen, calls, spent, _ = session(reader, directory, lex, paths, text, vector,
                                                      "directory_follow", bridge=True, bridge_mode="reuse")
                    row.update({arm+"_full": int(target <= chosen), arm+"_hits": len(target & chosen),
                                arm+"_off": sum(len(bodies[k]) for k in chosen - target),
                                arm+"_calls": calls, arm+"_spent": spent})
                if not step:
                    original[name, i] = row
                else:
                    row.update(original.get((name, i), {}))
                    results.append(row)
    return stats, results


def _inventory(banks, codec):
    if codec not in ("fitted", "additive", "fixed"):
        raise ValueError("unknown directory codec")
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
    if codec == "fitted":
        blob, receipt = build(rows, links, bank_digest=digest.hexdigest())
    else:
        from atlas.benchmarks.portable_directory import build_additive
        blob, receipt = build_additive(rows, links, bank_digest=digest.hexdigest(),
                                       row_keys=sorted(ids), fixed=codec == "fixed")
    directory = Directory(blob, digest=receipt, bank_digest=digest.hexdigest())
    stats = dict(sources=len(rows), directory_bytes=len(blob), row_bytes=rows.nbytes,
                 edges=links.nnz, build_seconds=perf_counter()-start)
    return directory, rows, positions, pointers, data, stats


def transfer(banks, code, changed_bodies):
    """Count changed CoSQA positives as misses, retaining all read costs."""
    if "cosqa" in banks:
        raise ValueError("code collection already present")
    changed = {i for i, body in enumerate(code[0]) if body in changed_bodies}
    if len(changed) != len(changed_bodies):
        raise ValueError("expected changed source bytes from this collection")
    stats, results = replay({**banks, "cosqa": code}, codec="fixed")
    for row in results:
        altered = row["panel"] == "cosqa" and bool(code[4][row["ordinal"]] & changed)
        row["changed_target"] = int(altered)
        if altered:
            for arm in ("exact", "codes", "plain", "links", "shuffled"):
                for field in ("full", "pool", "lead", "eight"):
                    row[arm + "_" + field] = 0
                row[arm + "_off"] = row[arm + "_bytes"]
    return stats, results


def collection_shift(banks, code):
    """Compare intact routing, whole collection removal and labeled row exclusion."""
    if "cosqa" in banks or not banks:
        raise ValueError("expected prose inventories only")
    results = []
    questions = code[3].astype(np.float64)
    questions /= np.linalg.norm(questions, axis=1, keepdims=True)
    for condition in ("no_code", "intact", "exclude_targets"):
        present = condition != "no_code"
        inventory = {**banks, "cosqa": code} if present else banks
        directory, rows, positions, _, _, _ = _inventory(inventory, "fixed")
        is_code = np.zeros(len(rows), dtype=bool)
        if present:
            is_code[positions[-len(code[0]):]] = True
        reference = rows.astype(np.float64)
        reference /= np.linalg.norm(reference, axis=1, keepdims=True)
        scores = questions @ reference.T
        del reference
        for i, (query, gold) in enumerate(zip(code[3], code[4], strict=True)):
            excluded = []
            if condition == "exclude_targets":
                excluded = positions[-len(code[0]):][list(gold)].tolist()
                scores[i, excluded] = -np.inf
            first, second = np.argsort(-scores[i], kind="stable")[:2]
            order = directory.order(query)
            order = order[~np.isin(order, excluded)]
            rank = int(np.flatnonzero(order == first)[0]) + 1
            gathered = []

            def gather(indices):
                gathered.extend(indices)
                return rows[indices]

            winner = directory.route(query, gather, exclude=excluded)[0]
            if (set(gathered).intersection(excluded) or len(gathered) != len(set(gathered))
                    or len(gathered) != min(len(rows) - len(excluded), 128)):
                raise RuntimeError("wrong vector budget")
            results.append(dict(ordinal=i, condition=condition, approx_rank=rank,
                                exact_cosine=scores[i, first], routed_cosine=scores[i, winner],
                                margin=scores[i, first] - scores[i, second],
                                same=int(winner == first), routed_code=int(is_code[winner])))
    return results


def replay(banks, *, questions=None, compare_reads=False, codec="fitted"):
    if compare_reads and questions is None:
        raise ValueError("read comparison needs the external search ranking")
    directory, rows, positions, pointers, data, stats = _inventory(banks, codec)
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
