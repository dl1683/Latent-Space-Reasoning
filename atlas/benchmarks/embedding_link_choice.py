"""Single-link choice on the existing public TRAIN development panels.

For each panel call replay(*panel(...), encode_documents, encode_query)
with embedding_2wiki.panel or native_musique_navigation._panel(path, 0,
development=True) and the frozen Qwen3-VL-Embedding-8B conventions of
embedding_2wiki. Compare only within these fixed 2048-byte caps. Grading
allows multiple verified ranges to cover a complete unchanged paragraph.
"""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from atlas.benchmarks.embedding_link_hints import LinkHints
from atlas.benchmarks.native_musique_navigation import _complete
from atlas.benchmarks.native_session import bind_embeddings
from atlas.benchmarks.verified_opens import OpenLedger
from atlas.engine import Atlas


def replay(data, cases, changed, encode_documents, encode_query, *, projection_rank=512):
    """Compare verified coverage and paired changes relative to the joint plan."""
    atlas = Atlas()
    results = {}
    with TemporaryDirectory() as tmp:
        directory = Path(tmp) / "index"
        paths = {name: Path(tmp) / name for name in data}
        for name, path in paths.items():
            path.write_bytes(data[name])
        atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=directory)
        rank = bind_embeddings(atlas, directory, data, encode_documents, mode="joint_then_centered",
                               int8=True, projection_rank=projection_rank)
        hints = LinkHints(rank, data)
        for question, gold in cases:
            vector = encode_query(question)

            def cached(text):
                if text != question:
                    raise ValueError("unexpected follow-up query")
                return vector

            for k in (2, 4):
                for policy in ("plan", "first", "query", "gate", "plain", "global"):
                    ledger = OpenLedger(paths, k, 2048)
                    pairs = hints.read_choice(question, ledger, cached, policy=policy)
                    intervals = {}
                    for p, _ in pairs:
                        intervals.setdefault(p.source_id, []).append((p.byte_start, p.byte_end))
                    hits = {n for n in gold.intersection(intervals) - changed if _complete(intervals[n], len(data[n]))}
                    complete = hits == gold
                    if policy == "plan":
                        baseline, prior = pairs, complete
                    if pairs[:k - 1] != baseline[:k - 1]:
                        raise ValueError("changed an earlier read")
                    row = results.setdefault((k, policy), Counter())
                    row.update(questions=1, paragraphs=len(hits), complete=complete, calls=ledger.calls,
                               bytes=ledger.bytes_read, differences=pairs != baseline,
                               wins=complete and not prior, losses=prior and not complete)
    return results
