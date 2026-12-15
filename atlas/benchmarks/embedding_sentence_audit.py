"""Offline sentence audit for the pinned 2Wiki TRAIN shard.

Run audit(wiki, panel, docs, query) separately on pooled_train and
coverage_panel from embedding_coverage.md, with the same cached Qwen3-VL
8B vectors. Annotations are loaded only after verified reads. The first
control replaces each span in the ranking with its source's first span
and removes duplicates. This can reach siblings outside the original pool.

Exploratory results on 320 + 80 previously examined questions. No MuSiQue.
Full requires every byte of every support. Facts requires every labeled
sentence in every support. Sent counts individual sentences of 959. Other
bytes are verified reads outside annotated sources, not necessarily useless.
All arms use the actual lexical call and byte ceilings per question.

                    Full   Facts    Sent   Calls    Bytes   Other bytes
    base             265     316     861    3088   1073283     679353
    weighted         270     327     878    3050   1066237     660853
    plain            273     327     876    3046   1065892     666121
    plain_first      259     327     876    3034   1063087     677134
    plain_whole      320     320     868    3069   1045311     632394
    center           243     291     823    3050   1056315     678185
    joint            242     290     821    3050   1059227     681410

Of 49 whole-paragraph wins for plain_whole over plain, 41 already had
all labeled sentences. Sentence coverage gained eight cases and lost
15 (including both whole-paragraph regressions). The first-span control
traded three wins for three losses. 801/959 labels refer to sentence zero.
Three questions with changed supports remain in the denominator as failures.
These checks isolate a grading effect. They do not score answer generation
or prove that the annotated sentences alone suffice to answer a question.
"""
from collections import Counter, defaultdict
from hashlib import file_digest, sha256

from atlas.benchmarks.embedding_2wiki import TRAIN


def sentence_ranges(record):
    """Rebuild exact UTF-8 intervals for the title-newline-space-joined panel format."""
    context = record["context"]
    parts = dict(zip(context["title"], context["sentences"], strict=True))
    facts = record["supporting_facts"]
    ranges = defaultdict(set)
    for title, i in zip(facts["title"], facts["sent_id"], strict=True):
        if title not in parts:
            return None
        sentences = parts[title]
        if type(i) is not int or not 0 <= i < len(sentences) or not sentences[i].strip():
            raise ValueError("invalid annotated sentence")
        prefix = (title + "\n").encode()
        chunks = [s.encode() for s in sentences]
        key = sha256(prefix + b" ".join(chunks)).hexdigest() + ".txt"
        start = len(prefix) + sum(len(c) + 1 for c in chunks[:i])
        ranges[key].add((start, start + len(chunks[i])))
    return dict(ranges)


def annotations(wiki, cases):
    import pyarrow.parquet as pq

    expected = dict(cases)
    if len(expected) != len(cases):
        raise ValueError("ambiguous question")
    matches = {}
    with wiki.open("rb") as f:
        if file_digest(f, "sha256").hexdigest() != TRAIN:
            raise ValueError("expected pinned 2Wiki TRAIN shard")
        f.seek(0)
        for batch in pq.ParquetFile(f).iter_batches(
                batch_size=1024, columns=["question", "context", "supporting_facts"], use_threads=False):
            for i, q in enumerate(batch.column("question").to_pylist()):
                if q not in expected:
                    continue
                spans = sentence_ranges(batch.slice(i, 1).to_pylist()[0])
                if spans is None or spans.keys() != expected[q]:
                    continue
                if matches.setdefault(q, spans) != spans:
                    raise ValueError("ambiguous sentence labels")
    if matches.keys() != expected.keys():
        raise ValueError("missing sentence labels")
    return [matches[q] for q, _ in cases]


def covered(intervals, start, end):
    """Require the union of verified reads to cover the complete sentence."""
    for left, right in sorted(intervals):
        if left > start:
            return False
        start = max(start, right)
        if start >= end:
            return True
    return False


def grade(labels, receipts, changed):
    results = defaultdict(Counter)
    totals = Counter()
    for ranges, arms in zip(labels, receipts, strict=True):
        if not ranges or not arms:
            raise ValueError("empty assessment")
        totals["questions"] += 1
        totals["changed"] += bool(changed.intersection(ranges))
        totals["sentences"] += sum(map(len, ranges.values()))
        totals["sources"] += len(ranges)
        outcomes = {}
        for name, reads in arms.items():
            hits = {s: sum(covered(reads.get(s, ()), a, b) for a, b in spans)
                    for s, spans in ranges.items() if s not in changed}
            outcomes[name] = all(hits.get(s, 0) == len(v) for s, v in ranges.items())
            results[name].update(full=int(outcomes[name]), sentences=sum(hits.values()),
                                 irrelevant=sum(b - a for s, spans in reads.items() if s not in ranges
                                                for a, b in spans))
        for name, success in outcomes.items():
            for ref, other in outcomes.items():
                results[name]["win_" + ref] += success and not other
                results[name]["loss_" + ref] += other and not success
    return totals, dict(results)


def audit(wiki, panel, docs, query):
    """Return routing costs and whole scores, sentence totals and paired results."""
    from atlas.benchmarks.embedding_search_seeds import replay

    receipts = []
    routes = replay(*panel, docs, query, conditional=True, sentence_receipts=receipts)
    _, cases, changed = panel
    labels = annotations(wiki, cases)
    totals, scores = grade(labels, receipts, changed)
    return routes, totals, scores
