"""Public 2Wiki TRAIN stress panel. Selection uses labels, routing never receives them."""
from hashlib import file_digest, sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from atlas.benchmarks.embedding_2wiki import TRAIN, _select, _training_panels
from atlas.benchmarks.embedding_mentions import compile_mentions
from atlas.benchmarks.embedding_pair_rows import read
from atlas.benchmarks.joint_mteb_diffusion import BM25Index, _tokens
from atlas.benchmarks.native_musique_navigation import _panel
from atlas.benchmarks.verified_opens import OpenLedger


PIN = "5a821aaa21b5e059bea3b00b1a833139d11695a362b7090d93eb283b806428f1"


def _gap(record):
    titles = record["context"]["title"]
    support = set(record["supporting_facts"]["title"])
    if (len(support) < 2 or len(set(titles)) != len(titles)
            or not support.issubset(titles)):
        return False
    docs = dict(zip(titles, record["context"]["sentences"], strict=True))
    terms = set(_tokens(record["question"]))
    return bool(terms) and any(terms.isdisjoint(_tokens(t + " " + " ".join(docs[t])))
                               for t in support)


def panel(wiki, musique):
    """Keep original ten-passage inventories. Exclude the previous six groups and MuSiQue."""
    import pyarrow.parquet as pq

    prior = _training_panels(wiki, musique, tuple(range(0, 480, 80)), candidate_count=4096)
    prior.append(_panel(musique, 0, development=True))
    previous = {k: v for group, _, _ in prior for k, v in group.items()}
    questions = [case for _, group, _ in prior for case in group]
    with wiki.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != TRAIN:
            raise ValueError("expected pinned TRAIN file")
        stream.seek(0)
        batches = pq.ParquetFile(stream).iter_batches(
            batch_size=512, use_threads=False,
            columns=["id", "question", "context", "supporting_facts.title"])
        records = [r for batch in batches for r in batch.to_pylist() if _gap(r)]
    records.sort(key=lambda r: sha256(r["id"].encode()).digest())
    data, cases, changed = _select(records, previous, questions, 40)
    identity = json.dumps([sorted(data), [(q, sorted(g)) for q, g in cases]]).encode()
    if (sha256(identity).hexdigest() != PIN
            or changed or len(data) != 400 or len(set(data.values())) != 400
            or set(previous.values()).intersection(data.values())):
        raise ValueError("unexpected changed or repeated passage")
    return data, cases


def plans(index, graph, question):
    """Blind BM25 and one hop. Legacy linked ties retain the original BM25 order."""
    scores, _ = index.score(_tokens(question))
    order = np.argsort(-scores, kind="stable")
    expanded = scores.copy()
    a, b = graph.nonzero()
    np.maximum.at(expanded, a, scores[b])
    tail = order[1:]
    return dict(bm25=order, linked=np.r_[order[0], tail[np.argsort(-expanded[tail], kind="stable")]])


def bridge_audit(data, cases, *, scorers=None, reference=None):
    """One verified proposal after the natural lead. Labels enter only after all opens.

    Optional callbacks take (sorted IDs, question, lead ID, verified bytes)
    and return one finite score per ID in that order. No extra source text.
    """
    from atlas.benchmarks.portable_search_session import passage_search

    keys = tuple(sorted(data))
    positions = {k: i for i, k in enumerate(keys)}
    reference = data if reference is None else reference
    if not reference or any(data.get(k) != raw for k, raw in reference.items()):
        raise ValueError("reference must be an unchanged subset")
    original_keys = tuple(sorted(reference))
    old = np.array([k in reference for k in keys])
    index = BM25Index.build([data[k].decode() for k in keys])
    prior = index if len(original_keys) == len(keys) else BM25Index.build(
        [data[k].decode() for k in original_keys])
    receipts = [(len(data[k]), sha256(data[k]).hexdigest()) for k in keys]
    pointers = [SimpleNamespace(source_id=k, byte_start=0, byte_end=n, sha256=d)
                for k, (n, d) in zip(keys, receipts, strict=True)]
    links = compile_mentions(pointers, data)
    a, b = links.maximum(links.T).nonzero()
    scorers = {} if scorers is None else scorers
    methods = ("bm25", "linked", "passage")
    if scorers.keys() & set(methods):
        raise ValueError("cannot replace frozen controls")
    with TemporaryDirectory() as tmp:
        paths = {i: Path(tmp)/str(i) for i in range(len(keys))}
        for i, path in paths.items():
            path.write_bytes(data[keys[i]])
        for ordinal, (question, support) in enumerate(cases):
            tokens = _tokens(question)
            original, _ = index.score(tokens)
            order = np.argsort(-original, kind="stable")
            lead = next(int(i) for i in order if receipts[i][0] <= 4096)
            tail = order[order != lead]
            traces = {}
            for method in (*methods, *scorers):
                ledger = OpenLedger(paths, 8, 4096)
                raw = ledger.open(lead, 0, *receipts[lead])
                if raw is None:
                    raise ValueError("lead verification failed")
                if method == "bm25":
                    scores = original
                elif method == "linked":
                    scores = original.copy()
                    np.maximum.at(scores, a, original[b])
                elif method == "passage":
                    scores, _ = passage_search(index, tokens, raw)
                else:
                    scores = np.array(scorers[method](keys, question, keys[lead], raw), dtype=float)
                    if scores.shape != original.shape or not np.isfinite(scores).all():
                        raise ValueError("invalid bridge scores")
                ranked = np.argsort(-scores, kind="stable")
                ranked = ranked[ranked != lead]
                candidate = next((int(i) for i in ranked if (method != "passage" or scores[i] > 0)
                                  and receipts[i][0] <= 4096 - len(raw)), None)
                plan = tail if candidate is None else np.r_[candidate, tail]
                selected = {lead} | read(ledger, receipts, plan)
                traces[method] = ranked, scores, selected, ledger.bytes_read

            target = {positions[k] for k in support}
            gap, = (i for i in target if set(tokens).isdisjoint(index.tokens_by_document[i]))
            if gap == lead or not old[gap]:
                raise ValueError("expected an unopened reference gap")
            prior_order = np.argsort(-prior.score(tokens)[0], kind="stable")
            prior_lead = next(original_keys[i] for i in prior_order if len(data[original_keys[i]]) <= 4096)
            for method, (ranked, scores, selected, spent) in traces.items():
                # A zero score can rank in the top 128 by key alone.
                shortlist = set(ranked[:128])
                ahead = ranked[:int(np.flatnonzero(ranked == gap)[0])]
                yield dict(ordinal=ordinal, method=method, lead_gold=int(lead in target), lead_bytes=receipts[lead][0],
                           same_lead=int(keys[lead] == prior_lead), gap_rank=len(ahead)+1,
                           added_ahead=int((~old[ahead]).sum()),
                           gap_positive=int(scores[gap] > 0),
                           tied=int((scores[ranked] == scores[gap]).sum()),
                           all128=int(target - {lead} <= shortlist), gap_hit=int(gap in selected),
                           full=int(target <= selected), opens=len(selected), spent=spent,
                           off=sum(receipts[i][0] for i in selected - target))


def _feedback(index, tokens, raw, *, audit):
    """Three searches from verified bytes, with no access to relevance labels."""
    from atlas.benchmarks.joint_mteb_diffusion import PRF_EXPANSION_TERMS

    extra = set(_tokens(raw.decode())) - set(tokens)
    ranked = sorted(extra, key=lambda t: (-index.idf[t], t))
    original = ranked[:PRF_EXPANSION_TERMS]
    scores = dict(feedback=index.score(tokens, extra_terms=original)[0])
    shared = [t for t in ranked if len(index.postings[t][0]) > 1]
    if audit:
        scores["shared"] = index.score(tokens, extra_terms=shared[:PRF_EXPANSION_TERMS])[0]
        scores["passage"] = index.score(shared)[0]
    return scores, len(original), len(set(original) & set(shared))


def evaluate(data, cases, *, feedback=False, audit=False):
    if audit and not feedback:
        raise ValueError("audit requires feedback")
    ids = sorted(data)
    index = BM25Index.build([data[k].decode() for k in ids])
    receipts = [(len(data[k]), sha256(data[k]).hexdigest()) for k in ids]
    pointers = [SimpleNamespace(source_id=k, byte_start=0, byte_end=n, sha256=d)
                for k, (n, d) in zip(ids, receipts, strict=True)]
    links = compile_mentions(pointers, data)
    graph = links.maximum(links.T).tocsr()
    results = []
    with TemporaryDirectory() as tmp:
        paths = {i: Path(tmp)/str(i) for i in range(len(ids))}
        for i, path in paths.items():
            path.write_bytes(data[ids[i]])
        for question, support in cases:
            chosen = {}
            row = {}
            orders = plans(index, graph, question)
            for name, order in orders.items():
                ledger = OpenLedger(paths, 8, 4096)
                chosen[name] = read(ledger, receipts, order)
                row[name+"_opens"] = ledger.verified
                row[name+"_bytes"] = ledger.bytes_read
            if feedback:
                lead = next(int(i) for i in orders["bm25"] if receipts[i][0] <= 4096)
                for name in (("feedback", "shared", "passage") if audit else ("feedback",)):
                    ledger = OpenLedger(paths, 8, 4096)
                    raw = ledger.open(lead, 0, *receipts[lead])
                    if raw is None:
                        raise ValueError("lead verification failed")
                    if name == "feedback":
                        first_raw = raw
                        scores, count, shared = _feedback(index, _tokens(question), raw, audit=audit)
                    elif raw != first_raw:
                        raise ValueError("verified leads differ")
                    ranked = np.argsort(-scores[name], kind="stable")
                    if name == "passage":
                        # Reserve one positive bridge, resume original question order.
                        bridge = [i for i in ranked if i != lead and scores[name][i] > 0
                                  and receipts[i][0] <= 4096 - len(raw)]
                        ranked = np.r_[np.asarray(bridge[:1], dtype=int), orders["bm25"]]
                    chosen[name] = {lead} | read(ledger, receipts, ranked[ranked != lead])
                    row[name+"_opens"] = ledger.verified
                    row[name+"_bytes"] = ledger.bytes_read
            target = {ids.index(k) for k in support}
            terms = set(_tokens(question))
            gap = {i for i in target if terms.isdisjoint(index.tokens_by_document[i])}
            if not gap:
                raise ValueError("no zero-overlap support")
            if feedback:
                row["any_heading"] = sum(bool(graph.getrow(i).nnz) for i in gap)
                row["feedback_positive"] = sum(int(scores["feedback"][i] > 0) for i in gap)
                if audit:
                    row.update(extra=count, shared_extra=shared, lead_gold=int(lead in target),
                               shared_positive=sum(int(scores["shared"][i] > 0) for i in gap),
                               passage_positive=sum(int(scores["passage"][i] > 0) for i in gap))
            row.update(supports=len(target), gaps=len(gap),
                       affordable=int(len(target) <= 8 and sum(receipts[i][0] for i in target) <= 4096),
                       connected=sum(bool(target.intersection(graph.getrow(i).indices)) for i in gap))
            for name, selected in chosen.items():
                row[name] = int(target <= selected)
                row[name+"_gaps"] = len(gap & selected)
                row[name+"_irrelevant"] = len(selected - target)
            results.append(row)
    return results
