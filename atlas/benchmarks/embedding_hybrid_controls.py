"""How much does the map add when the harness already searches with headings?

Use the pinned TRAIN paths and 8B callbacks from embedding_code_transfer.

    data, questions, labels, changed = training_inputs(wiki, musique, coir)
    rows = replay(data, questions, docs, query)
    prose = assess(labels[:560], rows[:560], changed)
    code = assess(labels[560:], rows[560:], changed)

Use prefix=2 for early coverage. Keep intervals private. The first 480
2Wiki questions require all annotated sentence bytes. The next 80
MuSiQue and final 160 CosQA require all bytes of every labeled source.
Changed supports count as misses. No new questions or encoder training.

Search uses the same first 16 distinct two-pass plus heading candidates
in every arm. Raw uses independent unit source vectors, float centers
them, live uses independent sign codes and bits centers before signing.
All four fuse their top 16 with search. Linked also expands the map's
top four via heading mentions and applies one hop of votes after fusion.
Wrong redirects the map's target columns in one fixed cycle, preserving
outgoing weights and leaving search untouched. A source with multiple
targets can still point to some correct neighbors. The no-link arm is
the primary control since wrong can actively introduce distractors.
Each arm gets a fresh ledger capped at eight calls and 3072 bytes.

Counts below require all evidence after two reads and at the full cap.
Outside counts prose bytes spent on sources without a support label.

                     Prose /560    Outside     Code /160
    search            181   403     965018      64   101
    raw               231   383     957006     119   148
    raw_linked        241   470     909344     119   148
    raw_wrong         200   369    1008765     119   148
    float             225   386     964341     123   151
    float_linked      238   469     921185     123   151
    float_wrong       196   372    1018662     123   151
    live              235   384     953045     119   150
    live_linked       243   469     908870     119   150
    live_wrong        204   371    1006341     119   150
    bits              227   382     970212     123   151
    bits_linked       237   466     922969     123   151
    bits_wrong        198   370    1017411     123   151

Bits linked reproduced all 720 prior session interval sequences. On prose
it won/lost 88/4 against bits and 5/9 against raw linked. Raw linked won
89/2 against raw and 81/14 against search, spending 1,454,448 bytes vs
1,441,853 and 1,453,166 respectively. Of its net 87 gains over raw,
85 came from 2Wiki (334 to 419) and two from MuSiQue (49 to 51).
Fusing raw alone actually lost 20 net vs search at the full cap despite
a better first two reads. The effect of links is domain-specific and
includes both expansion and reordering. On code all three graph arms
within each representation had identical complete-support counts.

This supports retaining explicit links as a control for latent methods.
The map has yet to demonstrate a consistent gain from centering or an
ability to infer implicit relationships. These are reused TRAIN panels
and verified retrieval results only. There was no live answer generation.
"""
from collections import defaultdict
from copy import copy
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from atlas.benchmarks.embedding_implicit import unit
from atlas.benchmarks.embedding_map_session import LocalSearch
from atlas.benchmarks.embedding_search_seeds import fusion_scores
from atlas.benchmarks.embedding_sentence_audit import grade
from atlas.benchmarks.embedding_source_map import SourceMap, prepare
from atlas.benchmarks.verified_opens import OpenLedger, read_ranked
from atlas.engine import Atlas


def training_inputs(wiki, musique, coir):
    """Reconstruct the prior mixed snapshot, question order and scoring labels."""
    from atlas.benchmarks.embedding_2wiki import _training_panels
    from atlas.benchmarks.embedding_code_transfer import code_panel
    from atlas.benchmarks.embedding_map_transfer import panel
    from atlas.benchmarks.embedding_sentence_audit import annotations
    from atlas.benchmarks.native_musique_navigation import _panel

    data, sixth, changed = panel(wiki, musique)
    code, cases, altered = code_panel(coir)
    if data.keys() & code.keys():
        raise ValueError("overlapping corpora")
    data.update(code)
    parts = _training_panels(wiki, musique, (0, 80, 160, 240, 320), candidate_count=8192)
    prose = [case for _, batch, _ in parts for case in batch] + sixth
    _, mu, edited = _panel(musique, 0, development=True)
    changed = changed.union(edited, altered, *(p[2] for p in parts))
    labels = annotations(wiki, prose)
    labels.extend({s: {(0, len(data[s]))} for s in gold} for _, gold in mu + cases)
    return data, [q for q, _ in prose + mu + cases], labels, changed


def wrong_targets(bank):
    """Cycle only actual target columns, keeping each origin and edge weight."""
    links = bank.mentions.links
    targets = np.unique(links.indices)
    if len(targets) < 2:
        raise ValueError("need at least two heading targets")
    shuffled = np.random.default_rng(27).permutation(targets)
    columns = np.arange(links.shape[1])
    columns[shuffled] = np.roll(shuffled, 1)
    control = copy(bank)
    control._attach(links[:, columns].tocsr())
    return control


def plans(banks, raw_rows, vector, search, wrong):
    bank = banks["bits"]
    bank._binding.validate()
    search = tuple(dict.fromkeys(search))[:16]
    yield "search", search
    ids = np.argsort(-(raw_rows @ unit(vector)), kind="stable")[:16]
    raw = tuple(bank.pointers[i] for i in ids)
    for name in ("raw", "float", "live", "bits"):
        ranked = raw if name == "raw" else banks[name].rank(vector)
        for suffix, graph in (("", None), ("_linked", bank), ("_wrong", wrong)):
            seeds = ranked if graph is None else graph.expand(ranked)
            scores = fusion_scores(seeds[:16], search)
            order = tuple(sorted(scores, key=scores.get, reverse=True))
            if graph is not None:
                order = graph._rerank_links(order, scores)
            yield name + suffix, order
    bank._binding.validate()


def replay(data, questions, docs, query):
    """Return private ordered verified intervals. Questions contain no labels."""
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        paths = {key: root / str(i) for i, key in enumerate(data)}
        for key, path in paths.items():
            path.write_bytes(data[key])
        atlas = Atlas()
        atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=root / "index")
        prepared = prepare(atlas, root / "index", data, docs)
        banks = {mode: SourceMap(prepared, mode) for mode in ("bits", "float", "live")}
        wrong = wrong_targets(banks["bits"])
        search = LocalSearch(banks["bits"], data)
        results = []
        for question in questions:
            row = {}
            for name, order in plans(banks, prepared[2], query(question), search(question), wrong):
                ledger = OpenLedger(paths, 8, 3072)
                pairs = read_ranked(ledger, question, lambda _: order, validate=prepared[0].validate)
                if len(pairs) != ledger.calls or ledger.verified != ledger.calls:
                    raise RuntimeError("unverified read")
                row[name] = [(p.source_id, p.byte_start, p.byte_end) for p, _ in pairs]
            results.append(row)
        return results


def assess(labels, results, changed, *, prefix=8):
    """Grade complete support and paired differences after ranking is finished."""
    if type(prefix) is not int or not 1 <= prefix <= 8:
        raise ValueError("expected a prefix from one to eight")
    receipts = []
    spend = defaultdict(int)
    for row in results:
        if receipts and row.keys() != receipts[0].keys():
            raise ValueError("inconsistent arms")
        groups = {}
        for name, intervals in row.items():
            reads = defaultdict(list)
            for key, a, b in intervals[:prefix]:
                reads[key].append((a, b))
                spend[name] += b - a
            groups[name] = reads
        receipts.append(groups)
    totals, scores = grade(labels, receipts, changed)
    for name, values in scores.items():
        values["bytes"] = spend[name]
    return totals, scores
