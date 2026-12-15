"""Mixed prose and code transfer check. Public TRAIN only, issue 6 comment 7739355780.

Use CoIR-Retrieval/cosqa snapshot bc5efb7e9d437246ce393ed19d772e08e4a79535.
No validation or test judgments. Use positive training pairs ordered by
SHA256(query-id), taking the first 512 distinct title-newline-code sources
and scoring the first 160. The titles are empty. Hash and sanitize before
serving as for the prose panel. Two changed targets count as misses.

    from atlas.benchmarks.embedding_map_transfer import panel, replay
    data, _, _ = panel(wiki, musique)
    code, cases, changed = code_panel(root)
    assert not code.keys() & data.keys()
    data.update(code)
    results = replay(data, cases, docs, query)
    totals, scores = assess(data, cases, changed, results, code_ids=code)

Use the frozen Qwen3-VL-Embedding-8B NF4 recipe in embedding_map_transfer
including unchanged prompts. Encode the 513 new spans and 160 questions
in a single length-sorted pool and reuse the 6094 prose documents' vectors.
Refit one map on all 6606 documents. The harness sees no domain labels.
The benchmark only reads code as text. Keep all source material local.

Eight opens and 3072 bytes per question. Hit requires a verified read of
the labeled source. Every hit also covered its entire byte range here.
First counts labeled hits on read one. Code counts first reads in the
512-document collection. Beyond counts hits missed by all three lexical
controls. The last two policies take prefixes of the linked hybrid.

                       Hit   First   Code   Beyond   Calls    Bytes
    BM25               103      52    151       0     1274   389822
    Two-pass           101      52    151       0     1277   364254
    Search + headings  101      52    151       0     1273   365403
    Linked map         155     118    159      43     1272   347488
    Fusion             151      92    160      39     1276   361876
    Linked hybrid      151      91    159      39     1276   362088
    Six                148      91    159      36      960   271085
    Checkpoint         137      91    159      26      686   193429

Frozen primary hybrid vs search + headings wins 50 and loses zero.
The standalone map gains four hits over hybrid and loses zero. No labeled
source contains its full case-folded question literally. Nine share no
lowercase alphanumeric word with the question (regex [a-z0-9]+).
This check does not rule out comments, identifiers or pretraining overlap.

The code subset is small relative to the prose collection. All queries ask
for code, with one positive per distinct body. Other code can be relevant.
This tests finding labeled sources, not code correctness or multi-hop
reasoning. With empty titles the map cannot propose code by a heading
match. Results do not isolate any benefit from joint corpus construction.
"""
from hashlib import file_digest, sha256

from atlas.benchmarks.native_musique_navigation import _source


FILES = {
    "train": "0565c6779ce3fe10c4f66a8fd258b5ca6b4124c511081a611331884624c3f475",
    "corpus": "ae1ad54bfe4fdb73f203b9b85b400be8dbc5d84db2ca1bfa8fd9866f8d13980b",
    "queries": "052b54069b0553ea89e61a15bdce26f35265adeec337c0d9b7e30c2d4d1e1d30",
}


def _read(root, name):
    import pyarrow.parquet as pq

    folder = "data" if name == "train" else name
    path = root / folder / (name + "-00000-of-00001.parquet")
    with path.open("rb") as f:
        if file_digest(f, "sha256").hexdigest() != FILES[name]:
            raise ValueError("expected pinned CosQA " + name)
        f.seek(0)
        table = pq.read_table(f, use_threads=False, filters=None if name == "train" else
                              [("partition", "=", "train")])
        return table.to_pylist()


def code_panel(root):
    positives = [r for r in _read(root, "train") if r["score"] == 1]
    queries = {r["_id"]: r["text"] for r in _read(root, "queries")}
    docs = {r["_id"]: r for r in _read(root, "corpus")}
    data, cases, changed = {}, [], set()
    for rel in sorted(positives, key=lambda r: sha256(r["query-id"].encode()).digest()):
        q, doc = queries[rel["query-id"]], docs[rel["corpus-id"]]
        if not q.strip():
            continue
        if doc["title"]:
            raise ValueError("expected titleless code")
        key, safe, altered = _source(dict(title="", paragraph_text=doc["text"]), False)
        if key in data:
            continue
        data[key] = safe
        if altered:
            changed.add(key)
        if len(cases) < 160:
            cases.append((q, {key}))
        if len(data) == 512:
            return dict(sorted(data.items())), cases, changed
    raise ValueError("insufficient distinct training documents")


def assess(data, cases, changed, results, *, code_ids=()):
    """At least one verified span vs the full labeled source. No code execution."""
    from collections import Counter
    from atlas.benchmarks.embedding_sentence_audit import grade

    code_ids = set(code_ids)
    rows = [row for row, _ in results]
    labels = [{s: {(0, len(data[s]))} for s in gold} for _, gold in cases]
    totals, complete = grade(labels, rows, changed)
    stats = {name: Counter(whole=counts["full"], outside=counts["irrelevant"])
             for name, counts in complete.items()}
    for gold, row in zip(labels, rows, strict=True):
        if len(gold) != 1:
            raise ValueError("expected one labeled source")
        key = next(iter(gold))
        hits = {name: key not in changed and bool(reads.get(key)) for name, reads in row.items()}
        for name, reads in row.items():
            # intervals() preserves source insertion order from verified pairs.
            first = next(iter(reads), None)
            if code_ids:
                stats[name].update(code_first=first in code_ids)
            stats[name].update(hit=hits[name], win=hits[name] and not hits["heading"],
                               label_first=first == key and hits[name],
                               loss=hits["heading"] and not hits[name],
                               win_map=hits[name] and not hits["map"],
                               loss_map=hits["map"] and not hits[name],
                               beyond_lexical=hits[name] and not any(
                                   hits[k] for k in ("bm25", "search", "heading")),
                               calls=sum(map(len, reads.values())),
                               size=sum(b-a for spans in reads.values() for a, b in spans))
    return totals, stats
