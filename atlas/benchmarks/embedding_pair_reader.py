"""Harness-side two-open pair plan with optional verified-lead correction.

No new model, persistent state or default serving policy. The caller decides
whether a second local query encoding is worth spending after the first
verified read. Default: use the existing one-query PairPlanner unchanged.
"""
import torch

from atlas.benchmarks.verified_opens import follow_prompt, read_ranked


def read_pair(planner, question, ledger, encode_query, *, request_followup=None,
              encode_followup=None, stop=None):
    """Return verified (pointer, bytes) pairs using a fresh <=2-open ledger.

    planner is the existing PairPlanner on a current joint/centered snapshot.
    request_followup(question, opened, proposed_second) must return bool;
    proposed_second is a pointer or None, not unverified source content.
    It is called at most once, only if another affordable read can change
    the plan. If True, encode_followup receives the shared verified-lead
    prompt. Compare centered residual scores against the *same* pair plan's
    fallback; only replace it with a strictly better positive candidate.
    The caller may stop after either read, before any follow-up encoding.
    Wrap encoder callbacks to account for actual inference costs. No
    answer-quality or optimal stopping claim is made by this interface.
    """
    if type(ledger.max_calls) is not int or not 0 <= ledger.max_calls <= 2:
        raise ValueError("pair reader requires a zero-, one- or two-open ledger")
    if not callable(encode_query):
        raise TypeError("expected a query encoder")
    if ((request_followup is None) != (encode_followup is None)
            or (request_followup is not None and not
                (callable(request_followup) and callable(encode_followup)))):
        raise TypeError("provide both follow-up callbacks or neither")
    rank = planner.rank
    validate = rank._binding.validate
    validate()
    plan = ()

    def initial(text):
        nonlocal plan
        validate()
        vector = encode_query(text)
        validate()
        plan = planner.plan(vector, max_bytes=ledger.max_bytes)
        return plan

    def choose(opened):
        if len(opened) != 1:
            return None
        lead = opened[0][0]
        fallback = plan[1] if len(plan) > 1 else None
        pointers = rank._pointers
        room = ledger.max_bytes - ledger.bytes_read
        eligible = [i for i, p in enumerate(pointers)
                    if p != lead and 0 < p.byte_end - p.byte_start <= room]
        if not any(pointers[i] != fallback for i in eligible):
            return None
        decision = request_followup(question, opened, fallback)
        validate()
        if type(decision) is not bool:
            raise TypeError("follow-up decision must be boolean")
        if not decision:
            return None
        vector = encode_followup(follow_prompt(question, opened[0][1]))
        validate()
        q = rank._query(vector)
        rows = rank._follow._rows.documents
        direction = torch.nn.functional.normalize(rows.codes[pointers.index(lead)].float(), dim=0)
        scores = rows.project(q - torch.dot(q, direction) * direction)
        if not torch.isfinite(scores).all():
            raise ValueError("nonfinite follow-up scores")
        best = max(eligible, key=lambda i: float(scores[i]))
        floor = max(0., float(scores[pointers.index(fallback)])) if fallback is not None else 0.
        if float(scores[best]) <= floor:
            return None
        return (pointers[best],)

    pairs = read_ranked(ledger, question, initial, validate=validate, stop=stop,
                        replan=choose if request_followup is not None else None)
    validate()
    return pairs
