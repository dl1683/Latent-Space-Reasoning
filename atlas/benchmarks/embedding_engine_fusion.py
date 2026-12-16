"""Run Atlas fusion modes on the same whole-source public 8B inventory."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from atlas.benchmarks.embedding_mentions import compile_mentions
from atlas.benchmarks.portable_directory import _unit
from atlas.benchmarks.verified_opens import OpenLedger
from atlas.engine import Atlas
from atlas.snapshot import AtlasSnapshot


class Cached:
    dim = 4096
    model_id = "offline-qwen3-vl-embedding-8b-nf4-pooled"

    def __init__(self, docs, queries):
        self.docs, self.queries = docs, queries

    def encode_units(self, texts, *, max_subspans=1):
        x = _unit([self.docs[t] for t in texts])
        return x, [v[None] for v in x]

    def encode_queries(self, queries):
        if len(queries) != 1:
            raise ValueError("expected a single frozen query")
        return _unit([self.queries[queries[0]]])


def _read(order, pointers, paths, calls, budget):
    ledger = OpenLedger(paths, calls, budget)
    opened = []
    for i in order:
        p = pointers[i]
        if len(opened) >= calls:
            break
        if i in opened or p.byte_end > budget-ledger.bytes_read:
            continue
        if ledger.open(p.source_id, 0, p.byte_end, p.sha256) is None:
            raise RuntimeError("unverified read")
        opened.append(i)
    return opened, ledger.calls, ledger.bytes_read


def expand(order, links):
    """Protect four leads, then add up to two unambiguous heading destinations."""
    votes = {}
    for i in order[:4]:
        start, end = links.indptr[i:i+2]
        for j, weight in zip(links.indices[start:end], links.data[start:end], strict=True):
            if j not in order[:4]:
                votes[int(j)] = max(votes.get(j, 0.), float(weight))
    return list(dict.fromkeys(order[:4]+sorted(votes, key=votes.get, reverse=True)[:2]+order[4:]))


def replay(banks, questions, changed_bodies, *, matched=False, selection=False):
    if selection and not matched:
        raise ValueError("selection requires matched caps")
    if any(not isinstance(b, bytes) for b in changed_bodies):
        raise ValueError("expected changed code bytes")
    docs, queries = {}, {}
    for panel, (sources, rows, _, vectors, _) in banks.items():
        for raw, vector in zip(sources, rows, strict=True):
            text = raw.decode()
            if text in docs:
                raise ValueError("duplicate source")
            docs[text] = vector
        for q, vector in zip(questions[panel], vectors, strict=True):
            if q.strip() in queries:
                raise ValueError("duplicate question")
            queries[q.strip()] = vector
    data = {sha256(t.encode()).hexdigest(): t.encode() for t in docs}
    encoder = Cached(docs, queries)
    width = max(map(len, data.values()))
    snap = AtlasSnapshot.build_from_sources(sorted(data.items()), encoder, max_subspans=1,
                                            include_source_context=False, min_bytes=width,
                                            max_bytes=width, tokenizer_version=3)
    engine = Atlas(snap, encoder)
    pointers = tuple(snap.pointers[int(i)] for i in snap.active_ids)
    positions = {p.source_id: i for i, p in enumerate(pointers)}
    if len(pointers) != len(data) or any(p.byte_start or p.sha256 != p.source_id for p in pointers):
        raise ValueError("expected whole-source pointers")
    links = compile_mentions(pointers, data)
    if matched:
        from atlas.benchmarks.embedding_engine_matched import comparison
        compare = comparison(pointers, data, docs, links, selection=selection)
    with TemporaryDirectory() as tmp:
        paths = {k: Path(tmp)/str(i) for i, k in enumerate(data)}
        for k, raw in data.items():
            paths[k].write_bytes(raw)
        for panel, (sources, _, _, _, targets) in banks.items():
            for j, (q, gold) in enumerate(zip(questions[panel], targets, strict=True)):
                target = {positions[sha256(sources[i]).hexdigest()] for i in gold}
                altered = panel == "cosqa" and any(sources[i] in changed_bodies for i in gold)
                row = dict(panel=panel, ordinal=j, changed_target=int(altered))
                orders = {}
                for mode in ("rrf", "bounded_rrf"):
                    result = engine.orient(q.strip(), k=16, evidence_set=True, hybrid_bm25=True,
                                           subqueries=[q.strip()], fusion_mode=mode, diversify_cad21=False)
                    order = [positions[p.source_id] for p in result.pointers]
                    if len(order) != 16 or len(set(order)) != 16:
                        raise RuntimeError("unexpected proposal count")
                    orders[mode] = order
                    if matched:
                        continue
                    calls, cost = 8, 4096
                    for arm, plan in ((mode, order), (mode+"_links", expand(order, links))):
                        reads, calls, cost = _read(plan, pointers, paths, calls, cost)
                        row[arm+"_pool"] = int(not altered and target.issubset(plan))
                        row[arm+"_full"] = int(not altered and target.issubset(reads))
                        row[arm+"_calls"], row[arm+"_bytes"] = calls, cost
                if matched:
                    row.update(compare(queries[q.strip()], orders, paths, target, altered))
                yield row
