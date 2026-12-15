"""Offline stopping control. Query term coverage does not certify evidence."""
from atlas.chunk import tokenize_generic


def term_checkpoint(question, after):
    """Check once, using only verified reads. Abstain on an empty token set."""
    if type(after) is not int or after < 1:
        raise ValueError("expected a positive checkpoint")
    terms = frozenset(tokenize_generic(question))

    def stop(opened):
        if len(opened) != after or not terms:
            return False
        missing = set(terms)
        for _, raw in opened:
            missing.difference_update(tokenize_generic(raw.decode("utf-8")))
        return not missing

    return stop


def matched_stop_control(events):
    """Randomly choose as many stops in each remaining-call stratum.

    One panel per call. Events are (calls_left, would_lose_complete, stopped).
    Returns expected losses and exact probability of zero losses, conditional
    on these fixed plans. Use for retrospective grading only.
    """
    from collections import Counter, defaultdict
    from math import comb

    groups = defaultdict(Counter)
    for left, loss, stopped in events:
        if type(left) is not int or left < 0 or type(loss) is not bool or type(stopped) is not bool:
            raise ValueError("invalid stopping event")
        if not left and loss:
            raise ValueError("no loss possible with no calls left")
        groups[left].update(n=1, risk=loss, stops=stopped)
    expected = 0.
    zero = 1.
    for group in groups.values():
        n, risk, stops = group["n"], group["risk"], group["stops"]
        expected += risk * stops / n
        zero *= comb(n - risk, stops) / comb(n, stops)
    return expected, zero
