"""Cross subject reference with a one-token value edit, holding names fixed.

Frozen at 4d8189c3. Use the same Qwen3-VL-Embedding-8B runtime and
forward callback as embedding_intervention. Both direct records list
both subjects in the same order. The second orientation flips only the
two ordinal tokens. No token position changes. The 96 forwards took
14.11 seconds excluding cooldown, with 5059 MiB peak allocated. Minimum
first endpoint and repeat cosines were 0.999669 and 0.99999976.

Mean matched minus unmatched change over eight synthetic worlds
(L2 / projection onto the other subject's upstream value contrast).

    Hop       original order       swapped               paired mean
    Direct    .006243 / .006953   -.001569 / -.002013   .002337 / .002470
    Indirect  .004063 / .003694    .002128 /  .002864   .003095 / .003279

Both paired means were positive for 6/8 worlds directly and 8/8
indirectly. The direct L2 gap in the earlier single-name experiment
was .064675. Adding the lists also changes length and phrasing, so
that comparison alone cannot identify a causal role for repetition.

Single-edit check (edit_choices). Among two known destinations, larger
L2 shift picked the correct direct record for 13/16 original single-name
edits and the indirect one for 9/16. Here it picked 8/16 for each hop
in each orientation, with no ties. It was correct under both assignments
for 0/16 direct and 1/16 indirect edits. The paired mean cancels fixed
position preferences that can dominate individual changes. Do not use
the aggregate sign as evidence of a reliable routing decision.
"""
from functools import partial

import numpy as np

from atlas.benchmarks.embedding_intervention import WORLDS, _capture, assess, freeze_intervention, records


def paired_records(i, subject, value, *, swapped):
    head, _, _, *tail = records(i, subject, value)
    _, names, _, template, links, _ = WORLDS[i]
    noun = template.split("{s} ")[1].split()[0].rstrip(".")
    listing = names[::-1] if i // 2 % 2 else names
    prefix = f"Two {noun}s in order: {listing[0]} and {listing[1]}. "
    direct = []
    for k, link in enumerate(links):
        position = listing.index(names[k ^ swapped])
        direct.append(prefix + template.format(s=("first", "second")[position], m=link))
    return [head, *(direct[::-1] if i % 2 else direct), *tail]


def grids(tok):
    return [freeze_intervention(tok, make_records=partial(paired_records, swapped=s)) for s in (0, 1)]


DIGESTS = (
    "0551d1f784e19ddae020952207519a93011aa767c018ae25eb30716c76d51c18",
    "b0a82b7d5c80c9365bc856aa2ff9cb61799822d9db195348f5e56b5083897dce",
)


def capture(tok, forward):
    pairs = grids(tok)
    if tuple(digest for _, digest in pairs) != DIGESTS:
        raise ValueError("unexpected reference token IDs")
    for a, b in zip(pairs[0][0], pairs[1][0], strict=True):
        for left, right in zip(a, b, strict=True):
            changes = [sum(x != y for x, y in zip(l, r, strict=True))
                       for l, r in zip(left, right, strict=True)]
            if changes != [0, 1, 1, 0, 0]:
                raise ValueError("only the two ordinal tokens may change")
    runs = [_capture(grid, forward) for grid, _ in pairs]
    return np.stack([r for r, _ in runs]), np.stack([c for _, c in runs])


def contrasts(rows):
    """Return per-world, per-hop matched minus unmatched L2 and projection.

    Ordinal reversal flips the subjects assigned to both direct and indirect
    records. Report each orientation separately and their paired mean.
    Fixed document-position effects cancel in this mean. Use the world as
    the unit of analysis, not each of the sixteen orientations.
    """
    original, swapped = rows
    first, second = assess(original), assess(swapped)
    a = first[:, :, 1] - first[:, :, 0]
    b = second[:, :, 0] - second[:, :, 1]
    return a, b, (a + b) / 2


def edit_choices(rows, *, swapped=False):
    """Compare the two candidate shifts for each single edit, without a threshold.

    Return signed L2 margins by world, subject and hop. Positive means
    the assigned destination moved more. Zero means a tie. The supplied
    pair of candidates is known, so this is not whole-corpus retrieval.
    """
    if rows.ndim != 4 or rows.shape[:3] != (len(WORLDS), 4, 5) or not np.isfinite(rows).all():
        raise ValueError("expected one orientation of the intervention rows")
    effects = np.linalg.norm(rows[:, ::2] - rows[:, 1::2], axis=-1)
    result = np.empty((len(WORLDS), 2, 2))
    for i in range(len(WORLDS)):
        for subject in range(2):
            for hop, flip in enumerate((i % 2, (i // 2) % 2)):
                left = 1 + 2 * hop
                pick = subject ^ flip ^ int(swapped)
                result[i, subject, hop] = (effects[i, subject, left + pick]
                                           - effects[i, subject, left + 1 - pick])
    return result
