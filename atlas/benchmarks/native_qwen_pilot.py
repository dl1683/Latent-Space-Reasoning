"""Public TRAIN reader experiment for issue 6, comment 7735785009.

Use the pinned files and 8B document/question chat recipe in embedding_2wiki.
encode returns unpadded token IDs, embed accepts a batch of formatted prompts
and returns normalized independent float32 embeddings. Supply the eval-mode
model.language_model and a per-forward resource guard. No model launch here.
"""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from atlas.benchmarks.embedding_2wiki import _training_panels, _normalize
from atlas.benchmarks.embedding_context_rows import bind_context_rows
from atlas.benchmarks.embedding_routes import RouteTable
from atlas.benchmarks.embedding_search_seeds import fuse
from atlas.benchmarks.native_follow import FollowIndex, NavigationIndex, PhraseGraph
from atlas.benchmarks.native_musique_navigation import _read, _complete
from atlas.benchmarks.native_qwen_bank import TextBank
from atlas.engine import Atlas


def panels(wiki, path, encode):
    groups = _training_panels(wiki, path, (400,), candidate_count=4096, grouped=True)[0]
    eligible = []
    for data, (q, gold), changed in groups:
        if changed or len(gold) != 2 or len(data) != 10:
            continue
        if all(_normalize(data[s].decode().split("\n")[0]) in _normalize(q) for s in gold):
            continue
        if sum(len(encode(t.decode())) for t in data.values()) > 1450 or len(encode(q, True)) > 128:
            continue
        with TemporaryDirectory() as tmp:
            a = Atlas()
            a.maintain(add_or_edit_sources=list(data.items()), persist_dir=Path(tmp) / "index")
            if len(a.snapshot.pointers) == 10:
                eligible.append((data, (q, gold)))
        if len(eligible) == 8:
            break
    pins = ["cbcdca7b9f97981e932d6985617bd7e2fa7363c196228a39868cb7154d6e2361",
            "eff75e9cc98533a7fedb0a049e547ff0641a1b698e8273a487489000ffa7fa45",
            "0c8b32961442ad6efe0f264247a88ffca254dc826e2015d0a4400ad83d5abc90",
            "590027b1705e49e95703508db7fa2ee0e4d0faa54a1629c49826b5b473a6de7b"]
    for (d, q), (e, r), pin in zip(eligible[::2], eligible[1::2], pins, strict=True):
        sources = dict(sorted((d | e).items()))
        if sha256(repr((sources, [q[0], r[0]])).encode()).hexdigest() != pin:
            raise ValueError("panel identity mismatch")
        yield sources, [q, r]


def evaluate(data, cases, language, encode, independent, before):
    """Independent callback takes (texts, is_query). Times include guard waits."""
    texts = [t.decode() for t in data.values()]
    records = [encode(t) for t in texts]
    questions = [encode(q, True) for q, _ in cases]
    doc_rows = dict(zip(texts, independent(texts, False), strict=True))
    vectors = independent([q for q, _ in cases], True)
    stats, scores = {}, [{} for _ in questions]
    perm = np.random.default_rng(27).permutation(len(records))
    for separate, name in ((False, "joint"), (True, "separate")):
        start = perf_counter()
        bank = TextBank(language, records, separate=separate, limit=3100, before=before)
        torch.cuda.synchronize()
        stats[name] = [bank.length, bank.nbytes, perf_counter() - start]
        for row, ids in zip(scores, questions, strict=True):
            start = perf_counter()
            change, mass, error, residual = bank.score(ids)
            stats[name].append([perf_counter() - start, error, residual])
            row[name] = change
            row[name + "_mass"] = mass
            if not separate:
                row["shuffle"] = change[perm]
        del bank
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        paths = {key: root / key for key in data}
        for key, p in paths.items():
            p.write_bytes(data[key])
        a = Atlas()
        a.maintain(add_or_edit_sources=list(data.items()), persist_dir=root / "index")
        index = NavigationIndex(FollowIndex(a.snapshot.pointers, data))

        def local(rows):
            return torch.tensor(np.stack([doc_rows[t] for t in rows]))

        # Both callbacks supply the same rows. Only the centered control is queried.
        rank = bind_context_rows(a, root / "index", data, local, local)
        table = RouteTable.__new__(RouteTable)
        table._compile(rank, PhraseGraph(index, data), "weighted")
        pointers = {p.source_id: p for p in rank._pointers}
        if len(pointers) != len(rank._pointers) or pointers.keys() != data.keys():
            raise ValueError("expected exactly one pointer per source")
        order = [pointers[key] for key in data]
        report = []
        for (q, gold), vector, row in zip(cases, vectors, scores, strict=True):
            lexical = index.shortlist(q, 16384, "bm25", False, max_opens=16)
            pool = fuse(lexical, rank._follow(vector, k=16))
            search = index.shortlist(q, 8192, "two_pass", False, max_opens=8)
            _, size, calls = _read(paths, search, 8192)
            base = index.shortlist(q, 8192, "two_pass", False, max_opens=8, ranked=pool)
            keep = base[:4]
            plans = {"base": base, "weighted": (*keep, *table.propose(vector, keep), *base[4:])}
            out = {}
            for name, values in row.items():
                ranked = [order[i] for i in np.argsort(-values, kind="stable")]
                extra = [p for p in ranked if p not in keep][:2]
                plans[name] = (*keep, *extra, *base[4:])
                out[name + "_top2"] = len(gold.intersection(p.source_id for p in ranked[:2]))
            for name, plan in plans.items():
                ranked = tuple(dict.fromkeys((*plan, *pool)))
                selected = index.shortlist(None, size, None, False, max_opens=calls, ranked=ranked)
                intervals, used, opens = _read(paths, selected, size)
                hits = {s for s in gold.intersection(intervals) if _complete(intervals[s], len(data[s]))}
                out[name] = [len(hits), opens, used, len(hits.difference(p.source_id for p in pool)),
                             sorted(list(data).index(s) for s in hits)]
            report.append(out)
    return stats, report
