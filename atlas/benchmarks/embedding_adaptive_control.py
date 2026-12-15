"""Development controls for charging a verified prefix before changing plans."""


def continuation(pointers, after, *, mode="next"):
    """Build once per snapshot. Return a callback for Preview.record."""
    if type(after) is not int or after < 1 or mode not in ("resume", "next", "unfinished"):
        raise ValueError("invalid checkpoint or mode")
    by_start = {(p.source_id, p.byte_start): p for p in pointers}

    def replan(opened, initial):
        if len(opened) != after:
            return None
        if mode == "resume":
            return initial
        extra = []
        for p, raw in opened:
            if mode == "unfinished" and raw.rstrip().endswith((b".", b"!", b"?")):
                continue
            sibling = by_start.get((p.source_id, p.byte_end))
            if sibling is not None:
                extra.append(sibling)
        return tuple(dict.fromkeys((*extra, *initial)))

    return replan
