"""Single-question follow-up request using the gap between second-span scores.

The example cutoffs are medians of unlabeled initial score gaps on 2Wiki
TRAIN group four (embedding_selective, shared int8 rank 512, frozen 8B).
They are calibration examples, not budget guarantees. Different encoders,
corpora, packing, and byte caps can change the request rate.
"""
from math import isfinite

from atlas.benchmarks.embedding_pair_reader import read_pair

PAIR_MEDIAN = 0.12342018634080887
RESIDUAL_MEDIAN = 0.12305854260921478


def score_gap(scores):
    if len(scores) < 2:
        return float("inf")
    top = scores.topk(2).values
    return float(top[0] - top[1])


class _Request:
    """Keep the decision local to a single ledger, even on overlapping reads."""

    def __init__(self, planner, threshold, centered):
        self.rank = planner.rank
        self.planner = planner
        self.threshold = threshold
        self.centered = centered
        self.requested = False

    def plan(self, vector, *, max_bytes):
        base, parts = self.planner._parts(vector, max_bytes)
        if parts is None:
            return base
        standalone, context, _, allowed = parts
        scores = standalone if self.centered else standalone + context
        self.requested = score_gap(scores[allowed]) <= self.threshold
        if self.centered and self.requested:
            # Match the centered_always fallback in embedding_selective.
            return base
        return self.planner._select(base, scores, allowed)


def read_adaptive(planner, question, ledger, encode_query, encode_followup, *,
                  threshold, centered=False, stop=None):
    """Plan from one query, spending a second encoding only after a verified lead.

    Pass PairPlanner(rank), a fresh OpenLedger with at most two opens, and
    local encoders with the embedding_2wiki role conventions. Count actual
    calls in the callbacks. For residual-only scoring pass centered=True.
    The first read is centered in either mode. The ledger controls reads,
    while threshold controls whether a follow-up can be requested.
    """
    if type(threshold) not in (int, float) or not isfinite(threshold) or threshold < 0:
        raise ValueError("expected a finite nonnegative score gap threshold")
    route = _Request(planner, threshold, centered)
    return read_pair(route, question, ledger, encode_query, encode_followup=encode_followup,
                     request_followup=lambda *_: route.requested, stop=stop)
