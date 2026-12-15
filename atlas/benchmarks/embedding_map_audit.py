"""Matched controls for the merged 8B source map comparison."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from atlas.benchmarks.embedding_mentions import MentionIndex
from atlas.benchmarks.native_session import _embedding_binding
from atlas.benchmarks.native_follow import NavigationIndex, FollowIndex
from atlas.benchmarks.native_musique_navigation import _read
from atlas.engine import Atlas


def controls(data, cases):
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        paths = {s: root / s for s in data}
        for key, file in paths.items():
            file.write_bytes(data[key])
        atlas = Atlas()
        atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=root / "index")
        index = NavigationIndex(FollowIndex(atlas.snapshot.pointers, data))
        bank = SimpleNamespace(pointers=index.pointers, pos={p: i for i, p in enumerate(index.pointers)},
                               rank=SimpleNamespace(_binding=_embedding_binding(atlas, root / "index")))
        mentions = MentionIndex(bank, data)
        results = []
        for q, _ in cases:
            base = index.shortlist(q, 3072, "two_pass", False, max_opens=8)
            lexical = index.shortlist(q, 16384, "bm25", False, max_opens=16)
            order = index.shortlist(q, 8192, "two_pass", False, max_opens=8, ranked=lexical)
            extra = mentions.propose(order[:4])
            ranked = tuple(dict.fromkeys((*order[:4], *extra, *order[4:], *lexical)))
            linked = index.shortlist(None, 3072, None, False, max_opens=8, ranked=ranked)
            results.append({name: _read(paths, plan, 3072)[0]
                            for name, plan in (("search", base), ("heading", linked))})
        return results


def compare(labels, changed, baseline, maps, updates):
    """Measure strict source-pair retention across storage formats on matching cases."""
    from atlas.benchmarks.discovery_audit import audit_discovery, _covers

    rows = []
    for ordinary, full, update in zip(baseline, maps, updates, strict=True):
        if full["bits_links"] != update["refit"]:
            raise ValueError("mismatched refit receipts")
        row = dict(ordinary, **full, fixed=update["fixed"])
        for reads in row.values():
            intervals = [span for spans in reads.values() for span in spans]
            if len(intervals) > 8 or sum(b - a for a, b in intervals) > 3072:
                raise ValueError("read budget mismatch")
        rows.append(row)
    report, pairs = {}, {}
    for name in ("float_links", "bits_links", "fixed", "rank512_links", "int8_links"):
        scores = audit_discovery(labels, rows, changed, candidate=name, baseline="search",
                                 controls=("heading",))
        scores["calls"] = sum(len(spans) for row in rows for spans in row[name].values())
        scores["bytes"] = sum(b - a for row in rows for spans in row[name].values() for a, b in spans)
        pairs[name] = set()
        for i, (target, row) in enumerate(zip(labels, rows, strict=True)):
            for key in target.keys() - set(changed):
                union = sorted(span for ref in ("search", "heading") for span in row[ref].get(key, ()))
                if (not _covers(union, target[key])
                        and _covers(sorted(row[name].get(key, ())), target[key])):
                    pairs[name].add((i, key))
        if len(pairs[name]) != scores["novel_pairs"]:
            raise ValueError("discovery count mismatch")
        scores["retained_float"] = len(pairs[name] & pairs["float_links"])
        report[name] = scores
    return report
