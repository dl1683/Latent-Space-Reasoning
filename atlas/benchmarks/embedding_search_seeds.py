"""Test whether the joint corpus improves the starting points for two-pass search.

Use the pinned TRAIN data and Qwen3-VL-Embedding-8B recipe in embedding_2wiki.
Call replay(*pooled_train(wiki, musique_train), docs, query) for one corpus
of 3200 paragraphs. Separately use *_panel(musique_train, 0, development=True)
from native_musique_navigation. Both use previously examined questions.
The centered control shares the joint snapshot's projection. One question
vector per case, no follow-up encoder. Each arm still runs two-pass search.
Only grading sees the required source set and whether text was modified.

Whole verified evidence sets. Pair and multi mean 2 and >=3 required
sources respectively. The default caps each arm at the calls and bytes
actually spent by search on that question. W/L compare against search.

                    2Wiki         MuSiQue      Total    W/L   Opens     Bytes
                   254   66       69   11        400
    search         176   26       40    0        242      -    3200   1182857
    center         190   13       49    3        255  40/27    2942   1090614
    joint          186   14       49    3        252  42/32    2958   1089858
    center_fusion  188   23       44    0        255  25/12    3070   1114198
    joint_fusion   187   24       45    0        256  24/10    3068   1118241
    center_keep    186   14       49    2        251  28/19    3038   1125359
    joint_keep     184   15       50    2        251  28/19    3040   1127784

With match_spend=False every arm gets eight opens and 8192 bytes.
Joint fusion reaches 267 (27 wins, 2 losses) on 1214605 bytes and
center fusion reaches 270 on 1213009. On the 66 multi-source 2Wiki
cases joint fusion goes from 24 to 31, center fusion from 23 to 32.
Search stays at 26. Under matched spend joint fusion beats center
fusion on five questions and loses four. No clear joint-specific gain.
These are exploratory coverage comparisons. They exclude encoder,
index and ranking costs and do not measure answer accuracy.
"""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from atlas.benchmarks.native_follow import FollowIndex, NavigationIndex
from atlas.benchmarks.native_musique_navigation import _complete, _read
from atlas.benchmarks.native_session import bind_embeddings
from atlas.engine import Atlas


def fusion_scores(lexical, latent):
    """Reciprocal ranks in first-occurrence order for stable tie breaking."""
    scores = Counter()
    for ranking in (lexical, latent):
        for position, pointer in enumerate(ranking, 1):
            scores[pointer] += 1 / (4 + position)
    return scores


def fuse(lexical, latent):
    """Reciprocal rank fusion with a four-seed search horizon."""
    scores = fusion_scores(lexical, latent)
    return tuple(sorted(scores, key=scores.get, reverse=True))


def preserve(lexical, latent):
    """Keep the two seeds expanded twice by two_pass, then use latent suggestions."""
    return tuple(dict.fromkeys((*lexical[:2], *latent, *lexical[2:])))


def pooled_train(wiki, musique_train):
    """Combine all four disjoint 2Wiki groups into a single retrieval corpus."""
    from atlas.benchmarks.embedding_2wiki import _training_panels

    groups = _training_panels(wiki, musique_train, (0, 80, 160, 240))
    data = dict(sorted((k, v) for d, _, _ in groups for k, v in d.items()))
    if len(data) != sum(len(d) for d, _, _ in groups):
        raise ValueError("training groups share sources")
    cases = [case for _, group, _ in groups for case in group]
    return data, cases, set.union(*(changed for _, _, changed in groups))


def replay(data, cases, changed, encode_documents, encode_query, *, match_spend=True,
           attribution=False, routes=False, capacity=False, sequential=False, coverage=False,
           conditional=False, sentence_receipts=None, incoming_receipts=None, mentions=False):
    """Use trusted TRAIN panels only. Each arm reads from its own fresh ledger."""

    atlas = Atlas()
    with TemporaryDirectory() as directory:
        root = Path(directory)
        paths = {name: root / name for name in data}
        for name, path in paths.items():
            path.write_bytes(data[name])
        atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=root / "index")
        index = NavigationIndex(FollowIndex(atlas.snapshot.pointers, data))
        rank = bind_embeddings(atlas, root / "index", data, encode_documents,
                               mode="joint_then_centered", int8=True, projection_rank=512)
        if mentions and incoming_receipts is None:
            raise ValueError("mentions require incoming receipts")
        if incoming_receipts is not None:
            from atlas.benchmarks.embedding_corpus_votes import diagnose

            if (any((attribution, routes, capacity, sequential, coverage, conditional))
                    or sentence_receipts is not None or not match_spend):
                raise ValueError("incoming votes require a separate matched-spend run")
            return diagnose(index, rank, paths, data, cases, encode_query, incoming_receipts,
                            mentions=mentions)
        if sentence_receipts is not None and not conditional:
            raise ValueError("sentence receipts require conditional routing")
        if conditional:
            from atlas.benchmarks.embedding_conditional_routes import diagnose

            if any((attribution, routes, capacity, sequential, coverage)) or not match_spend:
                raise ValueError("conditional routing requires a separate matched-spend run")
            return diagnose(index, rank, paths, data, cases, changed, encode_query,
                            sentence_receipts=sentence_receipts)
        if coverage:
            from atlas.benchmarks.embedding_coverage import diagnose

            if any((attribution, routes, capacity, sequential)) or not match_spend:
                raise ValueError("coverage requires a separate matched-spend run")
            return diagnose(index, rank, paths, data, cases, changed, encode_query)
        if sequential:
            from atlas.benchmarks.embedding_sequential import diagnose

            if attribution or routes or capacity or not match_spend:
                raise ValueError("sequential comparison requires a separate matched-spend run")
            return diagnose(index, rank, paths, data, cases, changed, encode_query)
        if capacity:
            from atlas.benchmarks.embedding_route_capacity import diagnose

            if attribution or routes or not match_spend:
                raise ValueError("capacity requires a separate matched-spend run")
            return diagnose(index, rank, paths, data, cases, changed, encode_query)
        if routes:
            from atlas.benchmarks.embedding_routes import compare

            if attribution or not match_spend:
                raise ValueError("routes requires matched spend without attribution")
            return compare(index, rank, paths, data, cases, changed, encode_query)
        if attribution:
            from atlas.benchmarks.embedding_seed_audit import diagnose

            if not match_spend:
                raise ValueError("attribution requires matched spend")
            return diagnose(index, rank, paths, data, cases, changed, encode_query)
        results = {}
        for question, gold in cases:
            vector = encode_query(question)
            lexical = index.shortlist(question, 16384, "bm25", False, max_opens=16)
            baseline = index.shortlist(question, 8192, "two_pass", False, max_opens=8)
            receipts = {"search": _read(paths, baseline, 8192)}
            _, budget, calls = receipts["search"]
            if not match_spend:
                budget, calls = 8192, 8
            for name, view in (("center", rank._follow), ("joint", rank)):
                seeds = view(vector, k=16)
                for arm, ranked in ((name, seeds), (name + "_fusion", fuse(lexical, seeds)),
                                    (name + "_keep", preserve(lexical, seeds))):
                    order = ()
                    if calls:
                        order = index.shortlist(question, budget, "two_pass", False,
                                                max_opens=calls, ranked=ranked)
                    receipts[arm] = _read(paths, order, budget)
            complete = {}
            for name, (intervals, size, opens) in receipts.items():
                hits = {n for n in gold.intersection(intervals) - changed
                        if _complete(intervals[n], len(data[n]))}
                complete[name] = hits == gold
                group = "multi" if len(gold) >= 3 else "pair"
                counts = results.setdefault(group, {}).setdefault(name, Counter())
                counts.update(questions=1, complete=int(complete[name]), hits=len(hits),
                              opens=opens, bytes=size)
                refs = ["search"] if name != "search" else []
                if name.startswith("joint"):
                    refs.append(name.replace("joint", "center"))
                if name.endswith("_keep"):
                    refs.append(name.removesuffix("_keep"))
                for ref in refs:
                    counts["wins_" + ref] += int(complete[name] and not complete[ref])
                    counts["losses_" + ref] += int(complete[ref] and not complete[name])
        return results
