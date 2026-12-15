"""Verify the standalone conditional map against the original 8B transfer protocol."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from atlas.benchmarks.embedding_question_projection import corpora
from atlas.benchmarks.embedding_remaining import fit
from atlas.benchmarks.portable_remaining import Reader, export
from atlas.benchmarks.verified_opens import OpenLedger


def evaluate(weights, bank):
    bodies, rows, links, questions, targets = bank
    ids = [str(i) for i in range(len(bodies))]
    runtime = "2wiki-8b-nf4-remaining-v1"
    blob, digest = export(ids, bodies, rows, links, weights, runtime=runtime)
    reader = Reader(blob, digest=digest, runtime=runtime)
    results = []
    with TemporaryDirectory() as tmp:
        paths = {s: Path(tmp)/s for s in ids}
        for s, body in zip(ids, bodies, strict=True):
            paths[s].write_bytes(body)
        for query, target in zip(questions, targets, strict=True):
            result = {}
            for policy in ("question", "endpoint", "joint", "fused", "question_fused"):
                budget = result.get("question_bytes", 4096)
                ledger = OpenLedger(paths, 8, budget)
                request = dict(vector=query.tolist(), max_bytes=budget, policy=policy)
                lead, = reader.plan(**request)
                raw = ledger.open(lead["id"], 0, lead["bytes"], lead["sha256"])
                if raw is None:
                    raise RuntimeError("first read failed")
                verified = dict(id=lead["id"], bytes=len(raw), sha256=sha256(raw).hexdigest())
                chosen = {int(lead["id"])}
                for candidate in reader.plan(**request, verified=verified):
                    key = candidate["id"]
                    if ledger.open(key, 0, candidate["bytes"], candidate["sha256"]) is None:
                        raise RuntimeError("additional read failed")
                    chosen.add(int(key))
                if len(chosen) != ledger.verified:
                    raise RuntimeError("duplicate source")
                result[policy] = int(target <= chosen)
                result[policy+"_opens"] = ledger.verified
                result[policy+"_bytes"] = ledger.bytes_read
                result[policy+"_irrelevant"] = len(chosen-target)
            results.append(result)
    return results, len(blob)


def replay(wiki, musique, wiki_docs, wiki_query, mu_docs, mu_query):
    banks = corpora(wiki, musique, wiki_docs, wiki_query, mu_docs, mu_query)
    _, train, _ = next(banks)
    weights = fit(train)[-1]
    results = {}
    for name, test, altered in banks:
        rows, size = evaluate(weights, test)
        for row, flag in zip(rows, altered, strict=True):
            row["altered"] = flag
        results[name] = rows, size
    return results
