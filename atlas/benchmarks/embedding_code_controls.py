"""Factor corpus centering, sign compression and heading expansion on fixed 8B rows.

Follow embedding_code_transfer for the mixed data, callbacks and cases.
Keep the prior 80 questions returned by embedding_map_transfer.panel.
Use the same codes, queries and exact read caps as the previous comparison.

    isolated = replay(code, cases, docs, query)
    mixed = replay(data, cases + prior, docs, query)
    for block in (isolated, mixed[:160]):
        stats = score_code(cases, changed, block)

Grade the remaining mixed[160:] with embedding_sentence_audit.grade on
annotations(wiki, prior) and the changed set for those 80 prose questions.
These are already measured public TRAIN questions. No further encoder calls.

Raw ranks independent unit source rows (normalized sum of unit span vectors)
by cosine with a unit query. Float centers both on the current corpus mean.
Live uses independent sign codes. Bits centers before sign compression.
The same computed heading links are either enabled or disabled for each.
Read opening spans only with eight calls and 3072 bytes per question.

               Code only /160    Mixed code /160                Mixed prose /80
               first    any      first    any   calls   bytes    bare   linked
    raw          121    156       121     155    1273  343075     49       65
    float        120    156       118     156    1272  345665     50       64
    live         119    156       118     156    1273  342834     49       64
    bits         122    156       118     155    1272  347488     50       63

First and any count labeled code source hits on read one and within the
budget. Two changed targets remain misses. Prose requires all annotated
sentence intervals. One changed support remains a miss. Heading expansion
changed zero verified code interval dictionaries in either corpus.
In the mixed corpus, bits vs raw wins/loses 3/6 on first hit and 1/1 on
any hit. Comparing code-only and mixed results, adding prose changed the
verified interval sets on 126 of 160 questions for bits vs 17 for raw.
This includes changed distractors. It does not measure index update cost.

On prose, raw plus headings gains 16 complete sets and loses none vs raw.
Bits plus headings wins one and loses three vs raw plus headings. The
earlier code result is explained by independent embeddings to within one
hit. The clear cross-source contribution on prose comes from explicit
links. No demonstrated gain from mean centering here. Evaluate a proposed
latent reader against both raw and raw plus links, with the same openings
and corpus. Compression still reduces 4096-dimensional document payload
from 16384 bytes to 512 per source, excluding shared tables and metadata.
"""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from atlas.benchmarks.embedding_implicit import unit
from atlas.benchmarks.embedding_map_transfer import intervals
from atlas.benchmarks.embedding_source_map import SourceMap, prepare
from atlas.benchmarks.verified_opens import OpenLedger, read_ranked
from atlas.engine import Atlas


def orders(prepared, banks, vector):
    binding, pointers, rows, _ = prepared
    binding.validate()
    scores = rows @ unit(vector)
    ids = np.argsort(-scores, kind="stable")[:16]
    raw = tuple(pointers[i] for i in ids)
    for name in ("raw", "float", "live", "bits"):
        order = raw if name == "raw" else banks[name].rank(vector)
        yield name, order
        yield name + "_links", banks["bits"].expand(order)
    binding.validate()


def replay(data, cases, docs, query):
    """Repeat per corpus. Keep all labels outside ranking and all receipts private."""
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        paths = {s: root / s for s in data}
        for s, raw in data.items():
            paths[s].write_bytes(raw)
        atlas = Atlas()
        atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=root / "index")
        prepared = prepare(atlas, root / "index", data, docs)
        banks = {name: SourceMap(prepared, name) for name in ("bits", "live", "float")}
        results = []
        for q, _ in cases:
            row = {}
            for name, plan in orders(prepared, banks, query(q)):
                ledger = OpenLedger(paths, 8, 3072)
                pairs = read_ranked(ledger, q, lambda _: plan, validate=prepared[0].validate)
                if len(pairs) != ledger.calls or ledger.verified != ledger.calls:
                    raise RuntimeError("expected successful verified reads")
                row[name] = intervals(pairs)
            results.append(row)
        return results


def score_code(cases, changed, results):
    """First and any verified target hits. Paired comparisons use independent float."""
    stats = {}
    for (_, gold), row in zip(cases, results, strict=True):
        if len(gold) != 1:
            raise ValueError("expected a single code target")
        key = next(iter(gold))
        hit = {k: key not in changed and bool(v.get(key)) for k, v in row.items()}
        first = {k: hit[k] and next(iter(v)) == key for k, v in row.items()}
        for name, reads in row.items():
            stats.setdefault(name, Counter()).update(
                first=int(first[name]), hit=int(hit[name]),
                first_win=int(first[name] and not first["raw"]),
                first_loss=int(first["raw"] and not first[name]),
                win=int(hit[name] and not hit["raw"]), loss=int(hit["raw"] and not hit[name]),
                calls=sum(len(v) for v in reads.values()),
                size=sum(b - a for v in reads.values() for a, b in v))
    return stats
