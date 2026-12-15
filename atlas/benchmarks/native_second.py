"""Opt-in fixed-lead native reader integration for a bound MapSession request.

This isolates second-pointer selection, not candidate discovery. The selector
can use a retained model state, the question and the verified lead. No model
is launched by this module. Keep the same request and snapshot across arms.
For a reach test, use Request.record with unrestricted active proposals instead.
"""


def read(request, ledger, select, *, stop=None):
    """Promote one affordable pointer after the first verified open.

    select(question, lead, choices) returns a member of choices or None.
    lead is the verified (pointer, bytes) pair. choices excludes the lead and
    contains only pointers scheduled under the original full budget. A selector
    that uses latent state alone can ignore lead[1]. None keeps the original
    order. A selector cannot silently introduce a new candidate or extra open.
    Use a fresh matching ledger per arm; actual prefix bytes may differ even
    though the full affordable set is fixed. Account for selector compute and
    any external I/O separately. With stop=None all arms open the same set.
    """
    if not callable(select):
        raise TypeError("expected a callable selector")
    plan = request.preview
    report = request.describe()
    scheduled = tuple(row[0] for row, meta in zip(plan._details, report["candidates"], strict=True)
                      if meta["read"] is not None)
    if len(set(scheduled)) != len(scheduled):
        raise ValueError("duplicate scheduled pointers")

    def replan(opened, initial):
        if len(opened) != 1 or len(scheduled) < 2:
            return None
        if opened[0][0] != scheduled[0]:
            raise RuntimeError("verified lead disagrees with planned lead")
        choices = scheduled[1:]
        winner = select(request.question, opened[0], choices)
        if winner is None:
            return choices
        if winner not in choices:
            raise ValueError("selector returned a pointer outside the affordable pool")
        return (winner, *(p for p in choices if p != winner))

    return request.record(ledger, replan=replan, stop=stop)
