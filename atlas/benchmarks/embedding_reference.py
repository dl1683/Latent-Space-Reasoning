"""Cross subject reference with a one-token value edit, holding names fixed."""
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
