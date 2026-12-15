"""Cross initial corpus view with lead subtraction in a two-read harness.

Predeclared in issue 6 comment 7731734737. For the new public TRAIN replication
use embedding_2wiki.panel(path, musique_train, replication=True). Use its 8B
conventions, batching questions then all pointer texts in one stable length
sort. Separately batch unique follow_prompt strings in centered then joint
question order. Reuse only identical prompts within a frozen runtime.

2026-12-15 replication, 800 sources, 877 spans, 80 questions. All arms
made 160 verified calls. Complete unchanged support sets at two reads:

    initial view      plan     plain     corrected
    centered            32        32            45
    joint               30        32            45

Both corrected arms gained 13 and lost zero against their plain arm.
Eight questions changed first read between views. Corrected completion
agreed on all 80. Only 47 questions could fit all unchanged evidence in
two reads. This tests evidence coverage in the same dataset family.
"""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from atlas.benchmarks.embedding_link_hints import LinkHints
from atlas.benchmarks.native_musique_navigation import _complete
from atlas.benchmarks.native_session import bind_embeddings
from atlas.benchmarks.verified_opens import OpenLedger
from atlas.engine import Atlas


def replay(data, cases, changed, encode_documents, encode_query, encode_followup):
    """Return counts for every arm and paired changes, including failed questions."""
    policies = {"plan": "plan", "plain": "conditional_global_plain", "corrected": "conditional_global"}
    arms = {(view, name): Counter() for view in ("centered", "joint") for name in policies}
    pairs = {("joint", "centered", name): Counter() for name in policies}
    pairs.update({("corrected", "plain", view): Counter() for view in ("centered", "joint")})
    atlas = Atlas()
    with TemporaryDirectory() as tmp:
        directory = Path(tmp) / "index"
        paths = {name: Path(tmp) / name for name in data}
        for name, path in paths.items():
            path.write_bytes(data[name])
        atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=directory)
        rank = bind_embeddings(atlas, directory, data, encode_documents, mode="joint_then_centered",
                               int8=True, projection_rank=512)
        reader = LinkHints(rank)
        for question, gold in cases:
            query = encode_query(question)
            cache = {}
            successes, leads, orders = {}, {}, {}

            def follow(text):
                if text not in cache:
                    cache[text] = encode_followup(text)
                return cache[text]

            for (view, name), counts in arms.items():
                ledger = OpenLedger(paths, 2, 2048)
                opened = reader.read_choice(question, ledger, lambda _: query, policy=policies[name],
                                            centered_plan=view == "centered", encode_followup=follow)
                order = tuple(p for p, _ in opened)
                if leads.setdefault(view, order[:1]) != order[:1]:
                    raise ValueError("follow-up changed the first read")
                intervals = {}
                for p in order:
                    intervals.setdefault(p.source_id, []).append((p.byte_start, p.byte_end))
                verified = {s for s in gold.intersection(intervals) - changed if _complete(intervals[s], len(data[s]))}
                successes[view, name] = verified == gold
                orders[view, name] = order
                counts.update(questions=1, calls=ledger.calls, bytes=ledger.bytes_read,
                              complete=int(verified == gold), supports=len(verified))
            for (left, right, fixed), counts in pairs.items():
                a, b = ((left, fixed), (right, fixed)) if fixed in policies else ((fixed, left), (fixed, right))
                counts.update(wins=int(successes[a] and not successes[b]),
                              losses=int(successes[b] and not successes[a]),
                              lead_changes=int(orders[a][:1] != orders[b][:1]),
                              read_changes=int(orders[a] != orders[b]))
    return arms, pairs
