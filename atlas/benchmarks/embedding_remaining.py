"""Full-width readout on frozen 8B vectors, trained on evidence left after one read."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from atlas.benchmarks.embedding_implicit import unit
from atlas.benchmarks.embedding_pair_rows import PairRows, read
from atlas.benchmarks.embedding_question_projection import context, corpora
from atlas.benchmarks.verified_opens import OpenLedger


ARMS = ("question_fit", "lead", "graph", "joint")
CHANNELS = ((1, 0, 0, 0), (1, 1, 0, 0), (1, 0, 1, 0), (1, 1, 1, 1))


def _bank(bank):
    bodies, rows, links, questions, targets = bank
    if rows.shape != (len(bodies), 4096) or questions.shape != (len(targets), 4096):
        raise ValueError("expected aligned 8B embeddings")
    rows = unit(rows)
    return rows, context(rows, links), unit(questions), np.array(list(map(len, bodies)))


def _order(rows, query, sizes):
    scores = rows @ query
    order = np.argsort(-scores, kind="stable")
    first = next(i for i in order if sizes[i] <= 4096)
    return scores, order, first


def examples(bank):
    """Choose a real retrieval lead without labels. Use labels only to construct the loss."""
    rows, neighbors, questions, sizes = _bank(bank)
    leads, candidates, labels = [], [], []
    for query, target in zip(questions, bank[-1], strict=True):
        _, order, lead = _order(rows, query, sizes)
        remaining = target - {lead}
        if not remaining or len(remaining) >= 64:
            raise ValueError("expected 1 to 63 remaining supports")
        pool = [i for i in order if i != lead and i not in remaining][:64-len(remaining)]
        if len(pool) + len(remaining) != 64:
            raise ValueError("insufficient negatives")
        leads.append(lead)
        candidates.append([*sorted(remaining), *pool])
        labels.append([1/len(remaining)]*len(remaining) + [0.]*len(pool))
    return tuple(torch.as_tensor(x) for x in (
        rows, neighbors, questions, rows[leads], candidates, labels))


def fit(bank):
    """Fit four matched diagonal bilinear scores in parallel. No validation selection."""
    rows, neighbors, queries, leads, candidates, labels = examples(bank)
    mask = torch.tensor(CHANNELS, dtype=torch.float32)[..., None]
    initial = torch.zeros(len(ARMS), 4, 4096)
    initial[:, 0] = 1
    weights = initial.clone().requires_grad_()
    optimizer = torch.optim.Adam([weights], lr=.03)
    rng = np.random.default_rng(27)
    for _ in range(4):
        order = rng.permutation(len(queries))
        for start in range(0, len(order), 16):
            idx = order[start:start+16]
            q, lead = queries[idx, None], leads[idx, None]
            w = weights * mask
            docs = q*w[:, 0] + lead*w[:, 1]
            graph = q*w[:, 2] + lead*w[:, 3]
            choices = candidates[idx]
            logits = (docs @ rows[choices].transpose(1, 2)
                      + graph @ neighbors[choices].transpose(1, 2)) * 30
            loss = -(labels[idx, None] * logits.log_softmax(-1)).sum(-1).mean(0)
            loss = loss + .25*(weights-initial).square().mean((1, 2))
            optimizer.zero_grad()
            loss.sum().backward()
            optimizer.step()
    return (weights.detach()*mask).numpy()


def rank(rows, neighbors, query, lead, weights):
    """Reusable ranking after verification of the lead. No labels, source text or refit."""
    q = query * weights[0] + rows[lead] * weights[1]
    g = query * weights[2] + rows[lead] * weights[3]
    return np.argsort(-(rows @ q + neighbors @ g), kind="stable")


def evaluate(weights, bank):
    bodies, _, links, _, targets = bank
    rows, neighbors, questions, sizes = _bank(bank)
    pairs = PairRows(rows, links)
    receipts = [(len(b), sha256(b).hexdigest()) for b in bodies]
    shuffled = np.random.default_rng(27).permutation(len(rows))
    results = []
    with TemporaryDirectory() as tmp:
        paths = {i: Path(tmp)/str(i) for i in range(len(rows))}
        for i, path in paths.items():
            path.write_bytes(bodies[i])
        for query, target in zip(questions, targets, strict=True):
            scores, order, lead = _order(rows, query, sizes)
            result = {}
            for arm in ("question", "endpoint", *ARMS, "wrong_lead", "wrong_graph", "channel_mean"):
                ledger = OpenLedger(paths, 8, result.get("question_bytes", 4096))
                if ledger.open(int(lead), 0, *receipts[lead]) is None:
                    raise RuntimeError("unverified lead")
                if arm == "question":
                    plan = order
                elif arm == "endpoint":
                    plan = pairs.rank(scores, order, endpoint=True)
                else:
                    w = weights[ARMS.index(arm)] if arm in ARMS else weights[-1]
                    if arm == "channel_mean":
                        w = w.mean(axis=1, keepdims=True)
                    plan = rank(rows, neighbors[shuffled] if arm == "wrong_graph" else neighbors,
                                query, shuffled[lead] if arm == "wrong_lead" else lead, w)
                selected = {lead} | read(ledger, receipts, plan[plan != lead])
                result[arm] = int(target <= selected)
                result[arm+"_opens"] = ledger.verified
                result[arm+"_bytes"] = ledger.bytes_read
                result[arm+"_irrelevant"] = len(selected - target)
            results.append(result)
    return results


def replay(wiki, musique, wiki_docs, wiki_query, mu_docs, mu_query):
    banks = corpora(wiki, musique, wiki_docs, wiki_query, mu_docs, mu_query)
    _, train, _ = next(banks)
    weights = fit(train)
    results = {}
    for name, test, altered in banks:
        results[name] = evaluate(weights, test)
        for row, flag in zip(results[name], altered, strict=True):
            row["altered"] = flag
    return results
