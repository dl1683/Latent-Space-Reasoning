"""Select public TRAIN evidence with no query tokens or direct support-title shortcut."""
from collections import Counter
from hashlib import file_digest, sha256
from heapq import nsmallest
import json

from atlas.benchmarks.embedding_2wiki import TRAIN as WIKI, _training_panels
from atlas.benchmarks.embedding_gap_panel import _gap, panel as prior_gap
from atlas.benchmarks.joint_mteb_diffusion import _tokens
from atlas.benchmarks.native_musique_navigation import TRAIN, _normalize, _separate_records, _source
from atlas.chunk import tokenize_generic


PIN = "10e5cd1d1ecc2a4d151c11eadfbe76d28e943e3928e2c256c83f519fd59c7529"


def _order(record):
    return sha256(record["id"].encode()).digest()


def _mentions(title, body):
    """Screen single tokens and parenthesis-stripped names as well as full headings."""
    for tokenize in (_tokens, tokenize_generic):
        text = tuple(tokenize(body))
        for version in (title, title.partition("(")[0]):
            name = tuple(tokenize(version))
            if name and any(text[i:i+len(name)] == name for i in range(len(text))):
                return True
    return False


def _reason(question, supports):
    terms = set(_tokens(question))
    if not terms or len(supports) < 2:
        return "invalid"
    gaps = [p for p in supports if terms.isdisjoint(_tokens(p[0] + " " + p[1]))]
    if not gaps:
        return "overlap"
    for title, body in gaps:
        for other, text in supports:
            if (title, body) != (other, text) and (_mentions(title, text) or _mentions(other, body)):
                return "mention"
    return "eligible"


def _candidates(wiki, musique):
    import pyarrow.parquet as pq

    with musique.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != TRAIN:
            raise ValueError("expected pinned MuSiQue TRAIN")
        stream.seek(0)
        reserved = nsmallest(512, map(json.loads, stream), key=_order)
        stream.seek(0)
        guarded = reserved + nsmallest(336, _separate_records(map(json.loads, stream), reserved),
                                         key=_order)
        stream.seek(0)
        candidates = []
        for record in map(json.loads, stream):
            q = record["question"]
            terms = set(_tokens(q))
            items = [(p["title"], p["paragraph_text"], p["is_supporting"]) for p in record["paragraphs"]]
            if any(gold and terms.isdisjoint(_tokens(t+" "+b)) for t, b, gold in items):
                candidates.append((_order(record), "mu", q, items))
    with wiki.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != WIKI:
            raise ValueError("expected pinned 2Wiki TRAIN")
        stream.seek(0)
        for batch in pq.ParquetFile(stream).iter_batches(
                batch_size=512, use_threads=False,
                columns=["id", "question", "context", "supporting_facts.title"]):
            for record in batch.to_pylist():
                if _gap(record):
                    ctx = record["context"]
                    targets = set(record["supporting_facts"]["title"])
                    items = [(t, " ".join(s), t in targets)
                             for t, s in zip(ctx["title"], ctx["sentences"], strict=True)]
                    candidates.append((_order(record), "wiki", record["question"], items))
    return guarded, sorted(candidates)


def select(wiki, musique):
    """Prioritize novel supports. Remove overlapping distractors before pooling."""
    guarded, candidates = _candidates(wiki, musique)
    questions = {_normalize(r["question"]) for r in guarded}
    titles = {_normalize(p["title"]) for r in guarded for p in r["paragraphs"]}
    bodies = {_normalize(p["paragraph_text"]) for r in guarded for p in r["paragraphs"]}
    previous = _training_panels(wiki, musique, tuple(range(0, 480, 80)), candidate_count=4096)
    previous.append((*prior_gap(wiki, musique), set()))
    for data, cases, _ in previous:
        questions.update(_normalize(q) for q, _ in cases)
        for raw in data.values():
            title, _, body = raw.decode().partition("\n")
            titles.add(_normalize(title))
            bodies.add(_normalize(body))

    def available(t, b):
        return _normalize(t) not in titles and _normalize(b) not in bodies

    counts, accepted = Counter(), []
    for _, source, question, items in candidates:
        support = [(t, b) for t, b, gold in items if gold]
        if _normalize(question) in questions or not all(available(t, b) for t, b in support):
            reason = "used"
        elif len(set(support)) != len(support):
            reason = "duplicate"
        else:
            reason = _reason(question, support)
        if reason == "eligible":
            receipts = [_source(dict(title=t, paragraph_text=b), False) for t, b in support]
            if any(changed for _, _, changed in receipts):
                reason = "redacted"
            elif len(support) > 8 or sum(len(raw) for _, raw, _ in receipts) > 4096:
                reason = "budget"
            else:
                accepted.append((source, question, items, receipts))
                questions.add(_normalize(question))
                titles.update(_normalize(t) for t, _ in support)
                bodies.update(_normalize(b) for _, b in support)
        counts[source+"_"+reason] += 1
    data, cases, panels = {}, [], []
    for source, question, items, receipts in accepted:
        gold = {k for k, _, _ in receipts}
        data.update((k, raw) for k, raw, _ in receipts)
        for title, body, target in items:
            if not target and available(title, body):
                key, raw, changed = _source(dict(title=title, paragraph_text=body), False)
                if not changed:
                    data[key] = raw
        cases.append((question, gold))
        panels.append(source)
    identity = json.dumps([sorted(data), [(q, sorted(g)) for q, g in cases], panels]).encode()
    if sha256(identity).hexdigest() != PIN or any(
            key != sha256(raw).hexdigest() + ".txt" for key, raw in data.items()):
        raise ValueError("unexpected stress inventory")
    return data, cases, panels, counts, PIN
