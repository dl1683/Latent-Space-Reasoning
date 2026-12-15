"""Can a harness recognize missing evidence before reading? Public TRAIN diagnostic.

Use the 6606-source mixed data and cached vectors in embedding_code_controls.
Call replay(data, cases + prior, docs, query). Each question gets one score
record with all labeled sources and one with a required source withdrawn.
Build two equally sized 6486-source worlds using real Atlas withdrawals and
live map updates. Alternate which questions lose their lexicographically
first opaque support ID. Each world drops 80 code and 40 prose sources.
Other questions' targets also change, so this is not a single-edit effect.
Require exact active source census and unchanged surviving codes. Compare
full-precision independent unit source cosine to the live sign map. No
source reads for scoring, heading expansion or stale vectors in ranking.

Discard questions with changed supports from calibration and analysis
(one per block). Use compare(first, second, mode, feature) on the first
and second 80 CosQA questions. Then compare(first, prose, mode, feature)
on the 80 sixth-group 2Wiki questions. All three blocks retain 79 pairs.
Use the fourth-lowest present calibration value as a strict lower cutoff.
No absent score enters the cutoff. These are previously studied questions.
A missing labeled source need not mean the question is unanswerable.

Each group reports missing cases flagged / false alarms on present cases,
then AUC (probability a present score outranks a separately drawn missing
score with half credit for ties). Local is gap divided by rank 2 minus
rank 16 score. Global z uses all active document scores.

                       Code                Prose
    raw peak         12 / 0    .800       0 / 0    .644
    raw second        6 / 3    .639       0 / 0    .682
    raw gap          13 / 8    .741       5 / 6    .469
    raw local         7 / 7    .662       4 / 7    .405
    raw global z      9 / 0    .775      78 / 78   .606
    live peak        11 / 0    .799       0 / 0    .647
    live second       2 / 1    .637       0 / 0    .677
    live gap          7 / 2    .741       3 / 5    .488
    live local        3 / 3    .647       2 / 4    .425
    live global z     9 / 1    .778      77 / 76   .609

On 45 of 79 prose pairs the live peak was identical in both worlds.
Even giving the cutoff access to each evaluation block's present scores
(compare(block, block, ...), hindsight only), live peak detects 26 code
and 17 prose withdrawals at three false alarms per block. Live second
detects 6 and 24 respectively. A high score for one plausible document
cannot certify a complete evidence set. Do not gate reads on these scores.
"""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from atlas.benchmarks.embedding_implicit import unit
from atlas.benchmarks.embedding_source_map import SourceMap, prepare
from atlas.benchmarks.embedding_source_update import SourceMapUpdater
from atlas.engine import Atlas


def signals(scores):
    """Larger means stronger apparent support. No question or target identifiers."""
    x = np.asarray(scores, dtype=np.float64)
    if x.ndim != 1 or len(x) < 16 or not np.isfinite(x).all():
        raise ValueError("expected at least 16 finite scores")
    top = np.sort(np.partition(x, -16)[-16:])[::-1]
    gap = top[0] - top[1]
    return dict(peak=top[0], second=top[1], gap=gap,
                local=gap / max(top[1] - top[-1], 1e-9),
                global_z=(top[0] - x.mean()) / max(x.std(), 1e-9))


def assignment(cases):
    """Withdraw one support from alternating cases, balancing document counts."""
    targets = [min(gold) for _, gold in cases]
    if not cases or len(cases) % 2 or len(set(targets)) != len(cases):
        raise ValueError("expected an even panel with distinct targets")
    for key, (_, gold) in zip(targets, cases, strict=True):
        if gold.intersection(targets) != {key}:
            raise ValueError("overlapping targets")
    return set(targets[::2]), set(targets[1::2])


def replay(data, cases, docs, query):
    """Compute pre-read scores on two active snapshots. Use only cached embeddings."""
    splits = assignment(cases)
    vectors = [unit(query(q)) for q, _ in cases]
    observations = []
    with TemporaryDirectory() as tmp:
        directory = Path(tmp) / "index"
        atlas = Atlas()
        atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=directory)
        prepared = prepare(atlas, directory, data, docs)
        initial = SourceMap(prepared, "live")
        writer = SourceMapUpdater(initial, docs, index_sources=data)
        original = {p.source_id: i for i, p in enumerate(initial.pointers)}
        previous = set()
        for removed in splits:
            restored = {s: data[s] for s in sorted(previous)}
            atlas.maintain(add_or_edit_sources=list(restored.items()), withdraw_sources=sorted(removed),
                           persist_dir=directory)
            bank, work = writer.refresh_delta(atlas, restored)
            ids = [p.source_id for p in bank.pointers]
            if work.refit or set(ids) != set(data) - removed or len(ids) != len(set(ids)):
                raise RuntimeError("wrong active census")
            positions = [original[s] for s in ids]
            if not np.array_equal(initial.table.codes[positions], bank.table.codes):
                raise RuntimeError("active rows changed")
            rows = prepared[2][positions]
            bank._binding.validate()
            observations.append([dict(raw=signals(rows @ v),
                                      live=signals(bank.table.scores(v) / np.sqrt(v.size)))
                                 for v in vectors])
            bank._binding.validate()
            previous = removed
    return [(observations[1-i%2][i], observations[i%2][i]) for i in range(len(cases))]


def compare(calibration, evaluation, mode, feature):
    """Fit on present-only scores. Report marginal and paired discrimination."""
    def value(item):
        return item[mode][feature]
    if not calibration or not evaluation:
        raise ValueError("empty calibration or evaluation")
    known = sorted(value(present) for present, _ in calibration)
    threshold = known[len(known) // 20]
    positive = np.array([value(present) for present, _ in evaluation])
    negative = np.array([value(absent) for _, absent in evaluation])
    diffs = positive[:, None] - negative[None, :]
    return dict(count=len(evaluation), threshold=float(threshold),
                false_alarm=int((positive < threshold).sum()),
                detected=int((negative < threshold).sum()),
                auc=float((diffs > 0).mean() + .5 * (diffs == 0).mean()),
                paired=int((positive > negative).sum()), ties=int((positive == negative).sum()))
