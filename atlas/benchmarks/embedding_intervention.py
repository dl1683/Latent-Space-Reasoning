"""Matched causal context intervention. Synthetic, no retrieval labels in capture.

Frozen at 0b744206. Run capture_intervention with the same tokenizer
and eval model as embedding_shipping_capture. The callback maps one
flat sequence of IDs to final hidden states [length, 4096] as a CPU
float32 array. All-ones attention mask, no KV cache. Pass outputs to
assess. Shape is [world, hop, match, metric]. Match 0 is unrelated,
1 related. Metric 0 is L2 change, 1 signed projection. Each subject's
value change is projected on the other subject's upstream contrast.

Observed on Qwen3-VL-Embedding-8B 2c4565515e, NF4 double, BF16 SDPA.
The 48 forwards took 7.71 s including device transfers, excluding
cooldown. Peak allocated GPU memory 5056 MiB. Minimum first endpoint
cosine 0.999669 and minimum repeat cosine 0.9999998.

    Mean over eight worlds    unrelated  related   difference   positive
    Direct L2                  .19975    .26442      .06468        8/8
    Direct projection          .17715    .24361      .06647        8/8
    Indirect L2                .18503    .19397      .00894        5/8
    Indirect projection        .16623    .17447      .00824        5/8

There is a substantial shift even for unrelated records. The additional
direct effect is consistent across these templates, with a repeated
subject token. The indirect effect varies in sign. These results cannot
establish semantic reasoning, reliable fact decoding, or retrieval gains.
"""
from hashlib import sha256
from itertools import product
import json

import numpy as np

from atlas.benchmarks.embedding_shipping import tokens


# Two subjects, two possible values, two intermediate references, two later dependents.
WORLDS = (
    ("The {s} team wears {v} badges.", ("north", "south"), ("red", "blue"),
     "The {s} team will lead the {m} workshop.", ("art", "music"), "Room {n} hosts the {m} workshop."),
    ("The {s} line closes on {v}.", ("green", "yellow"), ("Monday", "Friday"),
     "The {m} station is on the {s} line.", ("park", "lake"), "The {m} station serves district {n}."),
    ("The {s} office opens in {v}.", ("west", "east"), ("April", "June"),
     "The {s} office manages the {m} account.", ("water", "power"), "The {m} account has reference {n}."),
    ("The {s} department chose {v} as its editor.", ("history", "science"), ("Alice", "David"),
     "The {s} department publishes the {m} review.", ("city", "state"), "Issue {n} begins the {m} review."),
    ("The {s} route now delivers on {v}.", ("river", "forest"), ("Tuesday", "Thursday"),
     "The {m} store is on the {s} route.", ("book", "shoe"), "Order {n} ships from the {m} store."),
    ("The {s} group will visit {v}.", ("gold", "silver"), ("Paris", "London"),
     "The {m} class belongs to the {s} group.", ("dance", "drama"), "Student {n} joined the {m} class."),
    ("The {s} desk uses {v} tickets.", ("front", "back"), ("black", "white"),
     "The {s} desk handles {m} inquiries.", ("legal", "sales"), "Case {n} is listed under {m} inquiries."),
    ("The {s} shift starts at {v}.", ("day", "night"), ("six", "eight"),
     "The {m} crew works the {s} shift.", ("cleaning", "security"), "Employee {n} is on the {m} crew."),
)


def records(i, subject, value):
    head, subjects, values, middle, links, tail = WORLDS[i]
    direct = [middle.format(s=s, m=m) for s, m in zip(subjects, links, strict=True)]
    indirect = [tail.format(m=m, n=n) for n, m in enumerate(links, 1)]
    if i % 2:
        direct.reverse()
    if i % 4 >= 2:
        indirect.reverse()
    return [head.format(s=subjects[subject], v=values[value]), *direct, *indirect]


def freeze_intervention(tok, *, make_records=records):
    grids = []
    for i in range(len(WORLDS)):
        grid = [[tokens(tok, t) for t in make_records(i, s, v)] for s, v in product(range(2), repeat=2)]
        for row in grid:
            if row[1:] != grid[0][1:] or len(row[0]) != len(grid[0][0]) or sum(map(len, row)) > 900:
                raise ValueError(f"unaligned intervention {i}")
        for a, b in ((0, 1), (2, 3), (0, 2), (1, 3)):
            if sum(t != u for t, u in zip(grid[a][0], grid[b][0], strict=True)) != 1:
                raise ValueError(f"expected one token change in world {i}")
        grids.append(grid)
    return grids, sha256(json.dumps(grids, separators=(",", ":")).encode()).hexdigest()


DIGEST = "7ca1a9e0badb77ed85a75aa57f7f40f7569c35e8def6fd8d0309a3f0e4d7618c"


def capture_intervention(tok, forward):
    """forward receives a flat ID list, returns one hidden state per token."""
    grids, digest = freeze_intervention(tok)
    if digest != DIGEST:
        raise ValueError("unexpected intervention token IDs")
    return _capture(grids, forward)


def _capture(grids, forward):

    def run(row):
        ids = [t for record in row for t in record]
        states = np.asarray(forward(ids))
        if states.shape != (len(ids), 4096):
            raise ValueError("expected all 8B token states")
        pooled = states[np.cumsum(list(map(len, row))) - 1].astype(np.float32)
        norms = np.linalg.norm(pooled, axis=1, keepdims=True)
        if not np.isfinite(norms).all() or (norms <= 0).any():
            raise ValueError("invalid endpoint")
        return pooled / norms

    outputs = []
    checks = []
    for grid in grids:
        rows = np.stack([run(row) for row in grid])
        independent = run(grid[0][:1])
        repeat = run(grid[0])
        first = float(independent[0] @ rows[0, 0])
        same = float((repeat * rows[0]).sum(axis=1).min())
        if first < .995 or same < .99999:
            raise ValueError("causal endpoint or repeatability failure")
        outputs.append(rows)
        checks.append((first, same))
    return np.stack(outputs), np.asarray(checks)


def assess(rows):
    """Per world and hop, compare matched and unmatched effects.

    Use the other subject's upstream value contrast as an independent
    direction for the projection. For each downstream record its position
    and bytes are identical across all four conditions. Subtract the
    effect of the same value edit under the other subject and average
    over both subject assignments. No choice depends on observed effects.
    """
    if rows.shape[:3] != (len(WORLDS), 4, 5) or rows.ndim != 4 or not np.isfinite(rows).all():
        raise ValueError("expected four interventions and five records per world")
    effects = rows[:, ::2] - rows[:, 1::2]
    result = np.empty((len(rows), 2, 2, 2), dtype=np.float64)
    for i, world_effects in enumerate(effects):
        for hop, flip in enumerate((i % 2, (i // 2) % 2)):
            for match in (0, 1):
                pairs = []
                for subject in (0, 1):
                    pos = 1 + 2 * hop + (subject ^ flip ^ (1 - match))
                    effect = world_effects[subject, pos]
                    direction = world_effects[1 - subject, 0]
                    norm = np.linalg.norm(direction)
                    if norm == 0:
                        raise ValueError("no upstream contrast")
                    pairs.append((np.linalg.norm(effect), effect @ direction / norm))
                result[i, hop, match] = np.mean(pairs, axis=0)
    return result
