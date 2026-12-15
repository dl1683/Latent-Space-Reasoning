"""Replay the online reader against the two fixed branches it can choose.

Use embedding_2wiki.panel (both groups) or native_musique_navigation._panel
(development=True) and the local 8B embedding conventions in embedding_2wiki.
Only the evaluation code sees reference labels. Pass a private answer callback
as in embedding_selective and one iterable of accepted strings per question
in case order. For 2Wiki use singletons from answer_targets. For MuSiQue use
the canonical answer and aliases matched by question and support identities.

2026-12-15 replay, previously explored TRAIN development panels, 80 each.
At the fourth group's fixed median cutoffs both online policies matched
their always-corrected branches question by question on all three metrics.

    panel           joint calls  centered calls  complete  exact  both
    2Wiki first              41              40        37     40    27
    2Wiki next               44              42        45     39    27
    MuSiQue dev              70              66        36     15    12

Calls above are additional query encodings. The 345 distinct answer inputs
used embedding_selective.answer_messages. A thermal stop after 248 answers
required resuming the other 97 with smaller batches (3 inputs/1050 padded
tokens). All policies share the exact same answer for identical inputs.
This is a fixed-threshold transfer diagnostic, not independent validation.
"""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from atlas.benchmarks.embedding_online import PAIR_MEDIAN, RESIDUAL_MEDIAN, read_adaptive
from atlas.benchmarks.embedding_pair import PairPlanner
from atlas.benchmarks.embedding_pair_reader import read_pair
from atlas.benchmarks.embedding_selective import _Control, normalize
from atlas.benchmarks.native_session import bind_embeddings
from atlas.benchmarks.verified_opens import OpenLedger
from atlas.engine import Atlas


def compare(outcomes, requests):
    """One row per question: never, always, online. Randomize at matched cost."""
    if len(outcomes) != len(requests) or not len(requests):
        raise ValueError("expected a request record per question")
    never, always, online = np.asarray(outcomes, dtype=int).T
    if not np.array_equal(np.where(requests, always, never), online):
        raise ValueError("branch replay mismatch")
    n = int(sum(requests))
    rng = np.random.default_rng(42)
    ids = np.stack([rng.choice(len(never), n, replace=False) for _ in range(1000)])
    random = never.sum() + (always - never)[ids].sum(axis=1)
    return dict(never=int(never.sum()), always=int(always.sum()), online=int(online.sum()),
                wins=int(sum(online > always)), losses=int(sum(online < always)),
                random_mean=float(random.mean()), at_least_online=int(sum(random >= online.sum())))


def replay(data, cases, changed, encode_documents, encode_query, encode_followup, *,
           answer=None, targets=None):
    """Return per-view matched comparisons. All decisions run independently."""
    if (answer is None) != (targets is None):
        raise ValueError("provide both an answer callback and targets or neither")
    atlas = Atlas()
    results = {}
    with TemporaryDirectory() as tmp:
        paths = {n: Path(tmp) / n for n in data}
        for n, path in paths.items():
            path.write_bytes(data[n])
        directory = Path(tmp) / "index"
        atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=directory)
        rank = bind_embeddings(atlas, directory, data, encode_documents, mode="joint_then_centered",
                               int8=True, projection_rank=512)
        planner = PairPlanner(rank)
        for centered, threshold in ((False, PAIR_MEDIAN), (True, RESIDUAL_MEDIAN)):
            no = _Control(planner, False) if centered else planner
            yes = _Control(planner, True) if centered else planner
            requests, complete, exact, grounded = [], [], [], []
            costs = Counter()
            for i, (question, gold) in enumerate(cases):
                if len(gold) < 2:
                    raise ValueError("requires multi-source evidence")
                vector = encode_query(question)

                def query(_):
                    return vector

                requested = False

                def request(text):
                    nonlocal requested
                    if requested:
                        raise ValueError("multiple follow-up calls")
                    requested = True
                    return encode_followup(text)

                never = read_pair(no, question, OpenLedger(paths, 2, 2048), query)
                always = read_pair(yes, question, OpenLedger(paths, 2, 2048), query,
                                   request_followup=lambda *_: True, encode_followup=encode_followup)
                ledger = OpenLedger(paths, 2, 2048)
                online = read_adaptive(planner, question, ledger, query, request,
                                       threshold=threshold, centered=centered)
                requests.append(requested)
                if online != (always if requested else never):
                    raise ValueError("online read did not reproduce its branch")
                costs.update(reads=ledger.verified, bytes=ledger.bytes_read, requests=int(requested))
                choices = never, always, online
                hits = [not gold.intersection(changed) and
                        gold <= {p.source_id for p, raw in pairs if raw == data[p.source_id]}
                        for pairs in choices]
                complete.append(hits)
                if answer is not None:
                    accepted = {normalize(t) for t in targets[i]}
                    correct = [normalize(answer(question, tuple(raw for _, raw in pairs))) in accepted
                               for pairs in choices]
                    exact.append(correct)
                    grounded.append([ok and hit for ok, hit in zip(correct, hits, strict=True)])
            result = dict(costs=costs, complete=compare(complete, requests))
            if answer is not None:
                result.update(exact=compare(exact, requests), grounded=compare(grounded, requests))
            results["centered" if centered else "joint"] = result
    return results
