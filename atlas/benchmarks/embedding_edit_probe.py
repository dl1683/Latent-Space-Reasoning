"""Private development probe for neighborhood changes across Atlas generations.

Capture both views of a joint_then_centered ranker BEFORE an authorized edit,
then repeat with the same unchanged anchor locators after EmbeddingWriter.bind.
No encoder calls, raw opens, or stale Pointer reuse in this probe. The caller
must keep receipts private and discard them on an authorization change.
"""
from dataclasses import dataclass


def locator(pointer):
    """Version-independent exact byte identity; moved ranges count as changes."""
    return (pointer.source_id, pointer.byte_start, pointer.byte_end, pointer.sha256)


@dataclass(frozen=True)
class Neighborhoods:
    k: int
    census: frozenset
    # (anchor locator, primary neighbors, centered neighbors), all in rank order
    rows: tuple


def capture_neighbors(rank, anchors, *, k=8):
    """Capture explicit unchanged anchors using current-generation pointers only.

    Select anchors before inspecting either view's results. A missing anchor
    fails rather than silently dropping a difficult case. Receipts contain
    exact locators, not reusable pointers, text, vectors, or authorization.
    """
    if type(k) is not int or k < 1:
        raise ValueError("expected a positive integer k")
    rank._binding.validate()
    if rank._follow is None:
        raise ValueError("expected a joint_then_centered snapshot")
    pointers = {locator(p): p for p in rank._pointers}
    if len(pointers) != len(rank._pointers):
        raise ValueError("duplicate exact locator")
    anchors = tuple(anchors)
    if not anchors or len(set(anchors)) != len(anchors) or not set(anchors) <= pointers.keys():
        raise ValueError("expected distinct current anchor locators")
    rows = tuple((a, tuple(map(locator, rank.neighbors(pointers[a], k=k))),
                  tuple(map(locator, rank._follow.neighbors(pointers[a], k=k)))) for a in anchors)
    rank._binding.validate()
    return Neighborhoods(k, frozenset(pointers), rows)


def compare_neighbors(before, after, *, edited_sources):
    """Compare actual top-k proposals, separating edited-source and collateral churn.

    Only sources declared edited may change their exact locator census. Anchors
    must be unchanged and outside those sources. Both receipts must be from the
    same frozen encoder and rank policy; the caller attests this. Returned ranks
    are one-based, None means absent from the captured top k, not from the world.
    This is a localization diagnostic, not a semantic relevance or deletion test.
    """
    edited = frozenset(edited_sources)
    if not edited or before.k != after.k or tuple(r[0] for r in before.rows) != tuple(r[0] for r in after.rows):
        raise ValueError("expected the same anchors, k and a declared edit")
    changed = before.census ^ after.census
    if any(p[0] not in edited for p in changed) or any(r[0][0] in edited for r in before.rows):
        raise ValueError("undeclared census change or edited anchor")
    result = []
    for old, new in zip(before.rows, after.rows, strict=True):
        for view, prior, current in zip(("joint", "centered"), old[1:], new[1:], strict=True):
            a = {p: i for i, p in enumerate(prior, 1)}
            b = {p: i for i, p in enumerate(current, 1)}
            if len(a) != len(prior) or len(b) != len(current) or not a.keys() <= before.census or not b.keys() <= after.census:
                raise ValueError("invalid captured neighbor list")
            shifts = tuple((p, a.get(p), b.get(p)) for p in sorted(a.keys() | b.keys()) if a.get(p) != b.get(p))
            result.append(dict(anchor=old[0], view=view, before=prior, after=current,
                               edited_shifts=tuple(s for s in shifts if s[0][0] in edited),
                               collateral_shifts=tuple(s for s in shifts if s[0][0] not in edited),
                               retired=tuple(p for p in prior if p not in after.census),
                               introduced=tuple(p for p in current if p not in before.census)))
    return tuple(result)
