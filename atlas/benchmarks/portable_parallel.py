"""Look for parallel relations after two 8B source proposals."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from atlas.benchmarks.embedding_phrase_route import PhraseRoute
from atlas.benchmarks.portable_corpus_basis import follow_pair
from atlas.benchmarks.portable_directory import _unit
from atlas.benchmarks.portable_directory_replay import _inventory
from atlas.benchmarks.portable_pair_audit import orient
from atlas.benchmarks.portable_pointer_expansion import expand
from atlas.benchmarks.verified_opens import OpenLedger


def sketch(rows):
    """One signed 256-dimensional sketch per 4096-wide source, without a learned projection."""
    x = _unit(rows)
    if x.ndim != 2 or x.shape[1] != 4096:
        raise ValueError("expected 8B rows")
    rng = np.random.default_rng(27)
    order = rng.permutation(4096)
    signs = rng.integers(0, 2, size=4096, dtype=np.int8)*2-1
    y = (x[:, order]*signs).reshape(len(x), 256, 16).sum(axis=2)
    return np.rint(127*y / np.maximum(abs(y).max(axis=1, keepdims=True), 1e-12)).astype(np.int8)


def _normalized(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def _neighbors(links, i, exclude):
    start, end = links.indptr[i:i+2]
    dest = links.indices[start:end]
    return [int(j) for j in dest[np.argsort(-links.data[start:end], kind="stable")] if j not in exclude]


def options(plan, sizes, links, codes, permutation, *, reference=None):
    """Offer pairs only when distinct and affordable. Compare the same candidates in every arm."""
    if len(plan) < 2:
        return None
    a, b = plan[:2]
    left, right = [_neighbors(links, s, (a, b)) for s in (a, b)]
    if not left or not right:
        return None
    x, y = np.array(left), np.array(right)
    price = np.asarray(sizes)
    cost = price[x, None] + price[y]
    rank = (np.arange(1, len(x)+1)[:, None]*np.arange(1, len(y)+1)[None, :]) ** -.5

    def similarities(ids, bank=codes):
        u = _normalized(bank[ids].astype(np.float32))
        p = u[2:2+len(x)]
        q = u[2+len(x):]
        return p @ q.T, _normalized(p-u[0]) @ _normalized(q-u[1]).T

    ids = np.r_[a, b, x, y]
    same, delta = similarities(ids)
    _, wrong = similarities(permutation[ids])
    scores = dict(rank=rank, destination=rank*(1+same), relation=rank*(1+delta),
                  shuffled=rank*(1+wrong), cosine=same, displacement=delta, permuted=wrong)
    if reference is not None:
        scores["wide_cosine"], scores["wide_displacement"] = similarities(ids, reference)
    return x, y, cost, scores


def choose(plan, sizes, choices, *, full):
    """Keep the original plan if no pair fits. Fill the tail in prior order."""
    calls = 8 if full else len(plan)
    budget = 4096 if full else sum(sizes[i] for i in plan)
    room = budget - sum(sizes[i] for i in plan[:2])
    if choices is None or calls < 4:
        return {}
    x, y, cost, scores = choices
    valid = (cost <= room) & (x[:, None] != y)
    if not valid.any():
        return {}
    result = {}
    for name, score in scores.items():
        usable = valid & np.isfinite(score)
        if not usable.any():
            result[name] = list(plan)
            continue
        i, j = np.unravel_index(np.argmax(np.where(usable, score, -np.inf)), valid.shape)
        arm = [*plan[:2], int(x[i]), int(y[j])]
        available = room - int(cost[i, j])
        for k in plan[2:]:
            if len(arm) < calls and k not in arm and sizes[k] <= available:
                arm.append(k)
                available -= sizes[k]
        result[name] = arm
    return result


def reachable(plan, target, sizes, choices, *, full):
    """Hindsight ceiling for a complete first four reads, after freezing all proposals."""
    if target <= set(plan[:2]):
        return True
    if choices is None or (not full and len(plan) < 4):
        return target <= set(plan[:4])
    x, y, cost, _ = choices
    room = (4096 if full else sum(sizes[i] for i in plan)) - sum(sizes[i] for i in plan[:2])
    valid = (cost <= room) & (x[:, None] != y)
    if not valid.any():
        return target <= set(plan[:4])
    for missing in target.difference(plan[:2]):
        valid &= (x[:, None] == missing) | (y == missing)
    return bool(valid.any())


def question_scores(query, left, right):
    """Compare independent query alignment, pair composition and link-rank fusion."""
    q = _normalized(np.asarray(query, dtype=np.float32)[None])[0]
    x, y = _normalized(left), _normalized(right)
    if (q.shape != (4096,) or x.shape[1:] != q.shape or y.shape[1:] != q.shape
            or not np.isfinite(q).all() or not q.any()):
        raise ValueError("expected a finite nonzero 8B question and aligned vectors")
    a, b = x @ q, y @ q
    total = a[:, None] + b
    norm = np.sqrt(np.clip(2 + 2*(x @ y.T), 0, 4))
    pair = np.divide(total, norm, out=np.full_like(total, -np.inf), where=norm > 1e-5)

    def product(scores):
        # Input rows are already ordered by outgoing phrase weight.
        order = np.argsort(-scores, kind="stable")
        return (1 + np.arange(len(scores))) * (1 + np.argsort(order))

    fused = (product(a)[:, None]*product(b)[None, :]) ** -.5
    return dict(query=total, composed=pair, fused=fused)


def question_options(plan, sizes, links, gather, query, wrong):
    """Gather only the union of both branches. The wrong question never changes the prefix."""
    if len(plan) < 2:
        return None
    a, b = plan[:2]
    x, y = [np.asarray(_neighbors(links, i, (a, b)), dtype=np.intp) for i in (a, b)]
    if not len(x) or not len(y):
        return None
    ids, inverse = np.unique(np.r_[x, y], return_inverse=True)
    vectors = gather(ids)
    left, right = vectors[inverse[:len(x)]], vectors[inverse[len(x):]]
    price = np.asarray(sizes)
    rank = (np.arange(1, len(x)+1)[:, None]*np.arange(1, len(y)+1)[None, :]) ** -.5
    scores = dict(rank=rank, **question_scores(query, left, right))
    scores.update({"wrong_"+k: v for k, v in question_scores(wrong, left, right).items()})
    return x, y, price[x, None] + price[y], scores


def audit(banks, *, conditioned=False):
    directory, rows, positions, pointers, data, _ = _inventory(banks, "fixed")
    sizes = [p.byte_end for p in pointers]
    links = PhraseRoute([data[p.source_id] for p in pointers]).links
    codes = None if conditioned else sketch(rows)
    permutation = np.random.default_rng(27).permutation(len(rows))
    results = []
    with TemporaryDirectory() as tmp:
        paths = {i: Path(tmp)/str(i) for i in range(len(rows))}
        for i, p in enumerate(pointers):
            paths[i].write_bytes(data[p.source_id])
        offset = 0
        for panel, (sources, _, _, queries, targets) in banks.items():
            for ordinal, (q, gold) in enumerate(zip(queries, targets, strict=True)):
                order, scores = orient(directory, q, lambda idx: rows[idx])
                initial = follow_pair(directory, order, sizes, scores["partner_rank"])
                plan = expand(initial, sizes, links, policy="delayed", matched=True)
                extra = set()
                if conditioned:
                    def gather(ids):
                        extra.update(set(ids).difference(order))
                        return rows[ids]

                    choices = question_options(plan, sizes, links, gather, q, queries[ordinal-1])
                    arms = ("base", "rank", "query", "composed", "fused",
                            "wrong_query", "wrong_composed", "wrong_fused")
                else:
                    choices = options(plan, sizes, links, codes, permutation, reference=rows)
                    arms = ("base", "rank", "destination", "relation", "shuffled",
                            "cosine", "displacement", "permuted", "wide_cosine", "wide_displacement")
                target = {int(positions[offset+j]) for j in gold}
                row = dict(panel=panel, ordinal=ordinal, supports=len(target),
                           lead_hits=len(set(plan[:2]) & target))
                if conditioned:
                    row["additional_positions"] = len(extra)
                for full in (False, True):
                    proposals = choose(plan, sizes, choices, full=full)
                    tag = "cap" if full else "matched"
                    row[tag+"_eligible"] = int(bool(proposals))
                    row[tag+"_reachable"] = int(reachable(plan, target, sizes, choices, full=full))
                    for name in arms:
                        if full and name == "base":
                            continue
                        selected = proposals.get(name, plan)
                        ledger = OpenLedger(paths, 8 if full else len(plan),
                                            4096 if full else sum(sizes[i] for i in plan))
                        for i in selected:
                            if ledger.open(i, 0, sizes[i], pointers[i].sha256) is None:
                                raise RuntimeError("invalid source read")
                        key = name if name == "base" else tag+"_"+name
                        row[key+"_early"] = int(target <= set(selected[:4]))
                        row[key+"_full"] = int(target <= set(selected))
                        row[key+"_calls"] = ledger.calls
                        row[key+"_bytes"] = ledger.bytes_read
                        row[key+"_pair_change"] = int(set(selected[2:4]) != set(proposals.get("rank", plan)[2:4]))
                results.append(row)
            offset += len(sources)
    return results
