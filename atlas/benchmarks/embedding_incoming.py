"""Question-free sparse decision graph control on four synthetic shipping networks."""
from hashlib import sha256
import json

import numpy as np

from atlas.benchmarks.embedding_decision import requests
from atlas.benchmarks.embedding_search_seeds import fuse
from atlas.benchmarks.embedding_shipping import FROZEN, world
from atlas.chunk import tokenize_generic


def shortlist(data, vectors):
    """Fuse independent cosine with TF-IDF cosine, excluding self."""
    keys = tuple(sorted(data))
    terms = [tokenize_generic(data[key].decode()) for key in keys]
    vocab = sorted(set().union(*terms))
    x = np.array([[row.count(w) for w in vocab] for row in terms], dtype=float)
    x *= np.log((len(keys) + 1) / ((x > 0).sum(axis=0) + .5))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    c = np.asarray(vectors, dtype=np.float64)
    if c.shape != (len(keys), 4096) or not np.isfinite(c).all():
        raise ValueError("expected one independent 8B embedding per source")
    c = c - c.mean(0)
    c /= np.linalg.norm(c, axis=1, keepdims=True)

    def orders(rows):
        return [tuple(keys[j] for j in order if j != i)[:16]
                for i, order in enumerate(np.argsort(-(rows @ rows.T), kind="stable"))]

    return {key: fuse(a, b)[:4] for key, a, b in zip(keys, orders(x), orders(c), strict=True)}


def panel(tokenizer, captures):
    letters = [tokenizer(chr(65 + i), add_special_tokens=False)["input_ids"] for i in range(4)]
    if any(len(ids) != 1 for ids in letters) or len({ids[0] for ids in letters}) != 4:
        raise ValueError("expected four distinct single-token options")
    prompts = []
    for seed, digest in FROZEN.items():
        data, _ = world(seed)
        if str(captures[seed]["digest"]) != digest:
            raise ValueError("wrong source snapshot")
        for key, neighbors in shortlist(data, captures[seed]["docs"]).items():
            local = {k: data[k].decode() for k in (key, *neighbors)}
            prompts.extend(ids for _, _, ids in requests(local, tokenizer, origins=(key,)))
    digest = sha256(json.dumps([letters, prompts], separators=(",", ":")).encode()).hexdigest()
    return [ids[0] for ids in letters], prompts, digest


DIGEST = "d298c78d85b9e560e6aeec1bb1eb44f03cdbe766b09ea71f0b4c842cb0e13569"


def _snapshots(tokenizer, captures, scores):
    from pathlib import Path
    from tempfile import TemporaryDirectory

    from atlas.benchmarks.embedding_decision_index import DecisionIndex
    from atlas.engine import Atlas

    letters, prompts, digest = panel(tokenizer, captures)
    if digest != DIGEST or scores.shape != (192, 4) or not np.isfinite(scores).all():
        raise ValueError("expected frozen sparse panel and finite scores")
    for i, seed in enumerate(FROZEN):
        data, cases = world(seed)
        options = shortlist(data, captures[seed]["docs"])
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = root / "index"
            files = {name: root / name for name in data}
            for name, path in files.items():
                path.write_bytes(data[name])
            atlas = Atlas()
            atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=directory)
            pointers = {p.source_id: p for p in atlas.snapshot.pointers}
            if len(pointers) != len(data) or len(atlas.snapshot.pointers) != len(data):
                raise ValueError("expected one pointer per record")

            def candidates(p, k):
                return [pointers[key] for key in options[p.source_id][:k]]

            def score(pair, ids):
                nonlocal offset
                if list(pair) != prompts[offset:offset + 2] or list(ids) != letters:
                    raise ValueError("decision input mismatch")
                offset += 2
                return scores[offset - 2:offset]

            tables = {}
            for arm in ("forward", "incoming"):
                offset = i * 48
                table = DecisionIndex.build(atlas, directory, data, tokenizer, score, max_tokens=167,
                                            candidates=candidates, incoming=arm == "incoming")
                if offset != (i + 1) * 48:
                    raise ValueError("incomplete decisions")
                runtime = sha256(("qwen3-8b-b968826d-nf4-bf16-sdpa/" + digest + arm).encode()).hexdigest()
                blob, proof = table.export(runtime_sha256=runtime)
                loaded = Atlas.load(directory, atlas.encoder)
                tables[arm] = DecisionIndex.restore(loaded, directory, blob, receipt=proof,
                                                    runtime_sha256=runtime)
            yield atlas, directory, files, captures[seed], data, cases, pointers, options, tables


def evaluate(tokenizer, captures, scores):
    """Restore each arm, then verify at most three opens including a supplied lead.

    Evaluate all eight full chains in each world. No query encoding is
    used. The two-source case is the prefix of the same chain.
    """
    from collections import Counter
    from atlas.benchmarks.embedding_decision import walk
    from atlas.benchmarks.verified_opens import OpenLedger

    result = {name: Counter() for name in ("shortlist", "forward", "incoming")}
    for snapshot in _snapshots(tokenizer, captures, scores):
        _, _, files, _, data, cases, pointers, options, tables = snapshot
        for _, gold, _ in cases[1::2]:
            lead, middle, end = [next(k for k in gold if data[k].startswith(role))
                                 for role in (b"Manifest", b"Berthing", b"Dispatch")]
            reference = (lead, middle, end)
            paths = {"shortlist": (lead, *walk(options, lead, 2))}
            for arm, table in tables.items():
                paths[arm] = tuple(p.source_id for p in table.plan(pointers[lead]))
            for name, path in paths.items():
                ledger = OpenLedger(files, 3, 3072)
                for k in path:
                    p = pointers[k]
                    if ledger.open(k, p.byte_start, p.byte_end, p.sha256) != data[k]:
                        raise RuntimeError("unverified path")
                row = result[name]
                row.update(first=int(path[:2] == reference[:2]), full=int(path == reference),
                           opens=ledger.verified, size=ledger.bytes_read,
                           wins=int(path == reference and paths["forward"] != reference),
                           losses=int(path != reference and paths["forward"] == reference))
                a, b, c = reference if name != "incoming" else reference[::-1]
                row["eligible"] += b in options[a] and c in options[b]
    return result


def query_replay(tokenizer, captures, scores):
    """Rerun the shipping harness from its own centered fusion lead.

    Check the first three reads alone and the same prefix followed by
    the rest of the centered ranking up to eight opens. Never request
    or encode another query. No grade influences lead or path selection.
    """
    from collections import Counter
    from atlas.benchmarks.embedding_decision import walk
    from atlas.benchmarks.embedding_context_rows import bind_context_rows
    from atlas.benchmarks.embedding_shipping_replay import _plans
    from atlas.benchmarks.native_follow import FollowIndex, NavigationIndex, PhraseGraph
    from atlas.benchmarks.verified_opens import OpenLedger, read_ranked

    result = {}
    for snapshot in _snapshots(tokenizer, captures, scores):
        atlas, directory, files, capture, data, cases, pointers, options, tables = snapshot
        index = NavigationIndex(FollowIndex(atlas.snapshot.pointers, data))
        # Query-independent lexical control. No model, document types
        # or known lead. Reuse the existing directed phrase graph.
        graph = PhraseGraph(index, data)
        links = {}
        for origin in index.pointers:
            j = index.positions[origin.unit_id]
            a, b = graph.links.indptr[j:j + 2]
            links[origin] = tuple(index.pointers[t] for t in graph.links.indices[a:b])
        restricted = {p: tuple(q for q in targets if q.source_id in options[p.source_id])
                      for p, targets in links.items()}

        def independent(spans):
            if spans != tuple(v.decode() for v in data.values()):
                raise ValueError("unexpected order")
            return capture["docs"]

        rank = bind_context_rows(atlas, directory, data, independent, lambda _: capture["merged"])
        for (q, gold, _), vector in zip(cases, capture["q"], strict=True):
            plans, _ = _plans(index, {"merged": rank}, {}, q, vector)
            base = plans["center"]
            orders = {"center": base}
            for name, edges in (("phrase", links), ("restricted", restricted)):
                orders[name] = tuple(dict.fromkeys((base[0], *walk(edges, base[0], 2), *base)))
            for name, table in tables.items():
                orders[name] = tuple(dict.fromkeys((*table.plan(base[0]), *base)))
            for cap in (3, 8):
                for name, order in orders.items():
                    ledger = OpenLedger(files, cap, cap * 1024)
                    pairs = read_ranked(ledger, q, lambda _: order, validate=rank._binding.validate)
                    if len(pairs) != cap or any(raw != data[p.source_id] for p, raw in pairs):
                        raise ValueError("expected complete verified sources")
                    complete = gold.issubset(p.source_id for p, _ in pairs)
                    counts = result.setdefault((name, cap), Counter())
                    if name == "center":
                        ref = complete
                    elif name == "phrase":
                        lexical = complete
                    else:
                        counts["wins_phrase"] += complete and not lexical
                        counts["losses_phrase"] += lexical and not complete
                    counts.update(full=int(complete), three=int(complete and len(gold) == 3),
                                  size=ledger.bytes_read, wins=int(complete and not ref),
                                  losses=int(ref and not complete))
    return result
