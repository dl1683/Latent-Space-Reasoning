"""Screen public TRAIN only for support sources with weak surface cues."""
from collections import Counter
from functools import lru_cache
from hashlib import file_digest, sha256
import json

from atlas.benchmarks.embedding_2wiki import TRAIN as WIKI, _training_panels
from atlas.benchmarks.embedding_code_transfer import code_panel
from atlas.benchmarks.native_musique_navigation import TRAIN as MU, _normalize, _panel, _source
from atlas.chunk import tokenize_generic


def records(wiki, mu):
    import pyarrow.parquet as pq

    for path, pin in ((wiki, WIKI), (mu, MU)):
        with path.open("rb") as f:
            if file_digest(f, "sha256").hexdigest() != pin:
                raise ValueError("expected pinned TRAIN files")
    columns = ["id", "question", "context", "supporting_facts.title"]
    for batch in pq.ParquetFile(wiki).iter_batches(batch_size=512, columns=columns, use_threads=False):
        for r in batch.to_pylist():
            c = r["context"]
            gold = set(r["supporting_facts"]["title"])
            if gold.issubset(c["title"]):
                yield "wiki", r["id"], r["question"], [
                    (k, " ".join(parts), k in gold)
                    for k, parts in zip(c["title"], c["sentences"], strict=True)]
    with mu.open("rb") as f:
        for line in f:
            r = json.loads(line)
            yield "mu", r["id"], r["question"], [
                (p["title"], p["paragraph_text"], p["is_supporting"]) for p in r["paragraphs"]]


def overlap(question, docs, supports, df, count):
    """Minimum document frequency of any shared token per required source."""
    tokens = {i: set(tokenize_generic(docs[i].decode())) for i in supports}
    q = set(tokenize_generic(question))
    return {i: min((df[t] for t in ts & q.union(*(other for j, other in tokens.items() if i != j))),
                   default=count) for i, ts in tokens.items()}


def screen(reference, questions, stream):
    """Return a disjoint panel plus screening counts. No embeddings or retrieval scores."""
    @lru_cache(32768)
    def terms(text):
        return set(tokenize_generic(text))

    df = Counter(t for b in reference for t in terms(b.decode()))
    n = len(reference)
    seen = {_normalize(q) for q in questions}
    titles = {_normalize(b.decode().partition("\n")[0]) for b in reference}
    bodies = {_normalize(b.decode().partition("\n")[2]) for b in reference}
    counts, candidates = Counter(), []
    for name, key, q, context in stream:
        counts[name, "rows"] += 1
        names = {_normalize(t) for t, _, _ in context}
        supports = [i for i, (_, _, required) in enumerate(context) if required]
        if (_normalize(q) in seen or len(supports) < 2 or len(names) != len(context)
                or names & titles or "" in names):
            continue
        texts = {_normalize(b) for _, b, _ in context}
        if texts & bodies or len(texts) != len(context) or "" in texts:
            continue
        counts[name, "disjoint"] += 1
        # Reject obvious direct matches before sanitizing all distractors.
        query = terms(q)
        if all(any(df[t] <= n//100 for t in terms(context[i][0]) & query) for i in supports):
            continue
        docs = {}
        for i in supports:
            title, body, _ = context[i]
            _, docs[i], changed = _source(dict(title=title, paragraph_text=body), False)
            if changed:
                break
        else:
            scores = overlap(q, docs, supports, df, n)
            if max(scores.values()) <= n//100:
                continue
            counts[name, "eligible"] += 1
            for i, (title, body, _) in enumerate(context):
                if i not in docs:
                    docs[i] = _source(dict(title=title, paragraph_text=body), False)[1]
            candidates.append((sha256(key.encode()).digest(), name, q, names, texts, docs, supports))

    selected = []
    freq = df.copy()
    size = n
    for _, name, q, names, texts, docs, supports in sorted(candidates, key=lambda c: c[0]):
        if names & titles or texts & bodies or _normalize(q) in seen:
            continue
        seen.add(_normalize(q))
        titles.update(names)
        bodies.update(texts)
        freq.update(t for b in docs.values() for t in terms(b.decode()))
        size += len(docs)
        selected.append((name, q, docs, supports))
    data, cases = {}, []
    for name, q, docs, supports in selected:
        scores = overlap(q, docs, supports, freq, size)
        ids = {i: sha256(b).hexdigest() for i, b in docs.items()}
        data.update({ids[i]: b for i, b in docs.items()})
        cases.append((name, q, {ids[i] for i in supports}, {ids[i]: v for i, v in scores.items()}))
    if len(data) != size-n or set(data) & {sha256(b).hexdigest() for b in reference}:
        raise ValueError("duplicate sanitized documents")
    return counts, data, cases


def panel(wiki, mu, code_root):
    parts = [*_training_panels(wiki, mu, tuple(range(0, 480, 80)), candidate_count=4096),
             _panel(mu, 0, development=True), code_panel(code_root)]
    reference = [b for data, _, _ in parts for b in data.values()]
    questions = [q for _, cases, _ in parts for q, _ in cases]
    if len(set(reference)) != 6606 or len(questions) != 720:
        raise ValueError("unexpected reference bank")
    return screen(reference, questions, records(wiki, mu))
