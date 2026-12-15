"""Offline single-row suppression with an unchanged top source on both sides.

Use the same merged 6606-source TRAIN snapshot and cached 8B callbacks as
embedding_code_controls. Questions in order are the first five 2Wiki
groups, sixth 2Wiki group, then 80 MuSiQue development questions. Pass
the union of their changed source sets to replay. Ignore None results.
Only unchanged cases whose highest uncentered sign score is a required
source qualify. The mask never hides that lead.

Compare two equal-sized views. In the missing view suppress the next
highest-scoring required source. In the present view suppress the
unannotated source closest in score to that target. Use stable pointer
order for ties. Scores and existing heading edges between remaining
documents stay frozen. This intervention is a diagnostic, not a serving
withdrawal or a full recomputation of links after a title disappears.

For the 16 surviving candidates following the lead, compare second score,
max direct heading weight to or from lead and max sign cosine to lead
(both weighted by 5/(5 + zero-based tail rank)), and max residual score
q·x - (q·lead)(lead·x) on unit sign codes and rotated float query.
Use embedding_absence.compare on records of the form
({"view": present}, {"view": missing}). Calibrate strict low-score alarm
thresholds on present views from the first 400 cases only. There were
373 eligible calibration pairs. Both later groups were studied before.

                      2Wiki 76 pairs                 MuSiQue 64 pairs
                   AUC   better/tied   TP/FP       AUC   better/tied   TP/FP
    second        .678      47/22      15/1       .590      24/32       8/2
    linked        .513       4/69       0/0       .500       3/56       0/0
    related       .346       4/34       1/4       .423       9/34       3/1
    residual      .770      55/19       9/2       .595      30/33      10/6

Better counts within-question pairs scoring higher in the present view.
AUC compares all present vs all missing scores with half credit for ties.
TP/FP are missing views flagged vs present views flagged. The score match
is imperfect. Median absolute differences were .01551 and .00285. On an
exploratory subset within .005 (25 and 35 pairs), residual AUC fell to
.634 and .545 vs second score .498 on both. No automatic gate.

Separate executable check with no masking or eligibility filter. On
the same live map call read_orders(bank, query(q)). Use read_ranked with
bank._binding.validate and a fresh OpenLedger(paths, 8, 3072) per arm.
Grade the first two and all verified reads with embedding_sentence_audit
as in embedding_map_fusion.md. Base is top 16 with heading expansion.
Residual promotes the best residual among ranks 2 through 17 into slot
two then resumes base order, skipping duplicates. Rotated shifts the
16 lead similarities by eight positions before that choice.

                        Two opens                 Eight opens
                    400     80     Mu80         400     80     Mu80
    base            160     35      21          315     64      48
    residual        215     43      26          320     64      49
    rotated         116     30      11          313     64      46

Two-read paired wins/losses vs base are 66/11, 11/3, 11/6. Both used
1120 calls, 452269 bytes residual vs 441308 base. At eight, 12/6 pooled
wins/losses, 4201 calls and 1446349 bytes vs 4212 and 1444275. The gain
is mainly earlier access. This is the standalone live map, not the
linked hybrid. The previous pair planner also used residual scoring.
This check tests its usefulness with the compact codes in a larger pool.
"""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from atlas.benchmarks.embedding_implicit import unit
from atlas.benchmarks.embedding_source_map import SourceMap, prepare
from atlas.engine import Atlas


def intervention(scores, required):
    """Pick the highest non-lead support and score-nearest unannotated rival."""
    order = np.argsort(-scores, kind="stable")
    lead = int(order[0])
    if lead not in required or len(required) < 2:
        return None
    target = next(int(i) for i in order[1:] if i in required)
    distance = np.abs(scores - scores[target])
    distance[list(required)] = np.inf
    rival = int(distance.argmin())
    if not np.isfinite(distance[rival]):
        raise ValueError("no non-support control")
    return lead, target, rival


def features(scores, affinity, edges, drop):
    """Only remaining candidates can contribute. Always exclude the fixed lead."""
    active = np.argsort(-scores, kind="stable")
    tail = active[active != drop][1:17]
    values = scores[tail]
    weights = 5. / (5 + np.arange(len(tail)))
    return dict(second=float(values[0]), linked=float(max(edges[tail] * weights)),
                related=float(max(affinity[tail] * weights)),
                residual=float(max(values - scores[active[0]] * affinity[tail])))


def replay(data, cases, changed, docs, query):
    """One frozen snapshot. Labels select interventions, never score a masked ranking."""
    with TemporaryDirectory() as tmp:
        directory = Path(tmp) / "index"
        atlas = Atlas()
        atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=directory)
        bank = SourceMap(prepare(atlas, directory, data, docs), "live")
        links = bank.mentions.links
        incoming = links.T.tocsr()
        codes = bank.table.codes
        scale = np.sqrt(bank.table.signs.size)
        bitcount = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(1)
        rows = []
        for q, gold in cases:
            if changed.intersection(gold):
                rows.append(None)
                continue
            scores = bank.table.scores(unit(query(q))) / scale
            choice = intervention(scores, {bank._source_pos[s] for s in gold})
            if choice is None:
                rows.append(None)
                continue
            lead, target, rival = choice
            edges = links.getrow(lead).maximum(incoming.getrow(lead)).toarray()[0]
            affinity = 1. - 2. * bitcount[codes ^ codes[lead]].sum(1) / bank.table.signs.size
            present = features(scores, affinity, edges, rival)
            missing = features(scores, affinity, edges, target)
            rows.append((present, missing, float(scores[target] - scores[rival]),
                         bool(edges[target]), bool(edges[rival])))
        bank._binding.validate()
        return rows


def read_orders(bank, vector):
    """Unmasked check. Promote one of ranks 2 through 17, then resume linked order."""
    bank._binding.validate()
    codes = bank.table.codes
    scores = bank.table.scores(unit(vector)) / np.sqrt(bank.table.signs.size)
    ids = np.argsort(-scores, kind="stable")[:17]
    lead, tail = ids[0], ids[1:]
    base = bank.expand(tuple(bank.pointers[i] for i in ids[:16]))
    affinity = 1. - 2. * np.unpackbits(codes[tail] ^ codes[lead], axis=1).mean(1)

    def promote(similarity):
        winner = tail[np.argmax(scores[tail] - scores[lead] * similarity)]
        return tuple(dict.fromkeys((base[0], bank.pointers[winner], *base[1:])))

    bank._binding.validate()
    return dict(base=base, residual=promote(affinity), rotated=promote(np.roll(affinity, 8)))
