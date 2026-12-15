"""Frozen public TRAIN transfer comparison, issue 6 comment 7739059141.

Run data, cases, changed = panel(wiki, musique) on the pinned files in
embedding_2wiki. Call replay(data, cases, docs, query), then pass its
results to assess(wiki, cases, changed, results). Keep pointers and
receipts private. The sixth group extends the same hash order to 8192
candidate IDs and skips the first 400 eligible questions while retaining
their exclusions. Only these next 80 questions are scored. The 800 new
paragraphs join all 5294 earlier documents in one refitted index.

Reuse prior vectors. For new spans in source and byte order followed by
new queries, use the Qwen3-VL-Embedding-8B recipe in embedding_2wiki.
Stable sort the combined inputs by formatted token count, at most eight
inputs and 1200 padded tokens per batch. The monitored GPU run stopped
at 77 C after 841 saved vectors. It resumed on the remaining 94 with
longer pauses. No model or ranking changes. No sealed data.

All arms had eight calls and 3072 bytes. Six and checkpoint are prefixes
of the linked hybrid. Checkpoint uses len(selections(report)["links"])
as in embedding_map_fusion.md. Complete means verified coverage of every
annotated sentence byte range. One changed support remains a miss.
Outside counts bytes from sources without annotations for the question.

                            Complete  Sentences   Calls     Bytes   Outside
    Two-pass search             53      149        614     206494   144286
    Search plus headings        60      159        604     206808   138709
    Linked binary map           62      166        593     203722   135731
    Fusion                      67      173        613     203151   128172
    Hybrid with link votes      68      172        610     204380   128589
    Six                         67      171        474     166112    91336
    Checkpoint                  68      171        459     164056    89098

The frozen primary comparison against search plus headings wins 10,
loses 2 and ties 68. Of 186 required question/source pairs, the hybrid
verified 18 that neither lexical arm opened and lost six vs headings.
Fusion alone was one complete set behind and covered one more sentence.
The small difference leaves the specific value of link votes uncertain.

The checkpoint preserved all 68 completions. The even allocation at 459
calls expects 64 + 3 * (459 - 398) / (474 - 398) = 66.41 completions.
This difference is small. The checkpoint lost evidence in the earlier
panels, so no automatic stopping change. These are new questions within
the same TRAIN family. This measures retrieval, not generated answers,
independent-domain transfer or native latent reader reasoning.
"""
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from atlas.benchmarks.embedding_2wiki import _training_panels
from atlas.benchmarks.embedding_map_agreement import selections
from atlas.benchmarks.embedding_mentions import MentionIndex
from atlas.benchmarks.embedding_search_seeds import pooled_train
from atlas.benchmarks.embedding_sentence_audit import annotations, grade
from atlas.benchmarks.embedding_source_map import SourceMap, prepare
from atlas.benchmarks.native_follow import FollowIndex, NavigationIndex
from atlas.benchmarks.native_musique_navigation import _panel
from atlas.benchmarks.verified_opens import OpenLedger, read_ranked
from atlas.engine import Atlas


def panel(wiki, musique):
    previous = pooled_train(wiki, musique), _panel(musique, 0, development=True)
    fifth, sixth = _training_panels(wiki, musique, (320, 400), candidate_count=8192)
    parts = (*previous, fifth, sixth)
    data = {s: raw for group, _, _ in parts for s, raw in group.items()}
    if len(data) != 6094 or len(data) != sum(len(p[0]) for p in parts):
        raise ValueError("unexpected merged snapshot")
    return data, sixth[1], sixth[2]


def intervals(pairs):
    reads = defaultdict(list)
    for p, _ in pairs:
        reads[p.source_id].append((p.byte_start, p.byte_end))
    return dict(reads)


def replay(data, cases, docs, query):
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        paths = {s: root / s for s in data}
        for s, raw in data.items():
            paths[s].write_bytes(raw)
        atlas = Atlas()
        atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=root / "index")
        bank = SourceMap(prepare(atlas, root / "index", data, docs))
        index = NavigationIndex(FollowIndex(atlas.snapshot.pointers, data))
        mentions = MentionIndex(SimpleNamespace(
            pointers=index.pointers, pos={p: i for i, p in enumerate(index.pointers)},
            rank=SimpleNamespace(_binding=bank._binding)), data)
        rows = []
        for q, _ in cases:
            v = query(q)
            search = index.shortlist(q, 3072, "two_pass", False, max_opens=8)
            lexical = index.shortlist(q, 16384, "bm25", False, max_opens=16)
            order = index.shortlist(q, 8192, "two_pass", False, max_opens=8, ranked=lexical)
            extra = mentions.propose(order[:4]) if len(order) >= 4 else ()
            linked = tuple(dict.fromkeys((*order[:4], *extra, *order[4:], *lexical)))
            row = {}
            for name, plan in (("bm25", lexical), ("search", search), ("heading", linked),
                               ("map", bank.expand(bank.rank(v))), ("fusion", bank.hybrid_plan(v, linked))):
                pairs = read_ranked(OpenLedger(paths, 8, 3072), q, lambda _: plan,
                                    validate=bank._binding.validate)
                row[name] = intervals(pairs)
            preview = bank.preview(v, max_calls=8, max_bytes=3072, search_order=linked, rerank_links=True)
            checkpoint = len(selections(preview.describe())["links"])
            pairs = preview.read(OpenLedger(paths, 8, 3072), q)
            row["hybrid"] = intervals(pairs)
            row["six"] = intervals(pairs[:6])
            row["checkpoint"] = intervals(pairs[:checkpoint])
            rows.append((row, tuple(p for p, _ in pairs)))
        return rows


def assess(wiki, cases, changed, results):
    """Score only after all rankings have been read. Match expected call count."""
    from atlas.benchmarks.discovery_audit import audit_discovery

    labels = annotations(wiki, cases)
    rows = [row for row, _ in results]
    totals, scores = grade(labels, rows, changed)
    for name, counts in scores.items():
        counts["calls"] = sum(len(v) for row in rows for v in row[name].values())
        counts["bytes"] = sum(b - a for row in rows for v in row[name].values() for a, b in v)
    curve = []
    for k in range(9):
        prefixes = [dict(prefix=intervals((p, None) for p in order[:k])) for _, order in results]
        _, values = grade(labels, prefixes, changed)
        curve.append((sum(min(k, len(order)) for _, order in results), values["prefix"]["full"]))
    spend = scores["checkpoint"]["calls"]
    even = next(low + (high - low) * (spend - a) / (b - a)
                for (a, low), (b, high) in zip(curve, curve[1:]) if a <= spend <= b and b > a)
    discovery = audit_discovery(labels, rows, changed, candidate="hybrid", baseline="heading",
                                controls=("search",))
    return totals, scores, curve, even, discovery
