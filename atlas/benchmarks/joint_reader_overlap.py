"""Separate direct question matches from evidence-to-evidence lexical overlap."""
from collections import Counter
from hashlib import sha256

import numpy as np

from atlas.benchmarks.joint_reader import JointReader, Source
from atlas.benchmarks.portable_directory import _unit
from atlas.chunk import tokenize_generic


def uncommon(texts, *, divisor=20):
    tokens = [set(tokenize_generic(t)) for t in texts]
    df = Counter(t for row in tokens for t in row)
    limit = max(4, len(tokens)//divisor)
    return [set(t for t in row if df[t] <= limit) for row in tokens]


def rankings(matrix, query, lead, control):
    """Full-bank diagnostics. Exclude the actual first read from every ranking."""
    q = _unit(query)
    anchor = matrix[lead]
    residual = q - (q @ anchor)*anchor
    scores = matrix @ np.stack([q, anchor, q+anchor, q+matrix[control], residual]).T
    scores[lead] = -np.inf
    return {name: np.argsort(-s, kind="stable")[:7].tolist()
            for name, s in zip(("query", "lead", "sum", "shuffled", "residual"), scores.T)}


def replay(banks, questions):
    """Use all panels as distractors, evaluate only multi-source questions."""
    vectors, data = {}, {}
    for bodies, rows, *_ in banks.values():
        for body, vector in zip(bodies, rows, strict=True):
            key = sha256(body).hexdigest()
            if key in data:
                raise ValueError("duplicate body")
            vectors[key], data[key] = vector, body
    keys = sorted(data)
    positions = {k: i for i, k in enumerate(keys)}
    pointers = [Source(k, k, 0, len(data[k]), k) for k in keys]
    reader = JointReader("frozen", pointers, data, vectors)
    texts = [data[k].decode() for k in keys]
    terms = uncommon(texts)
    rare = uncommon(texts, divisor=100)
    x = _unit(np.stack([vectors[k] for k in keys]))
    mean = x.mean(axis=0)
    matrix = _unit(x-mean)
    for panel, (bodies, _, _, queries, targets) in banks.items():
        if panel not in questions:
            continue
        cases = list(zip(questions[panel], queries, targets, strict=True))
        plans = [[positions[p.source_id] for p in reader.plan("frozen", q)]
                 for _, q, _ in cases]
        for ordinal, ((text, q, gold), plan) in enumerate(zip(cases, plans, strict=True)):
            if not plan or len(gold) < 2:
                raise ValueError("expected a lead and multi-source tasks")
            lead = plan[0]
            control = plans[ordinal-1][0]
            orders = rankings(matrix, _unit(q)-mean, lead, control)
            required = {positions[sha256(bodies[i]).hexdigest()] for i in gold}
            words = set(tokenize_generic(text))
            for target in sorted(required):
                shared = any(terms[target] & terms[j] for j in required-{target})
                rare_shared = any(rare[target] & rare[j] for j in required-{target})
                row = dict(panel=panel, ordinal=ordinal, shared=int(shared),
                           rare_shared=int(rare_shared), rare_direct=int(bool(rare[target] & words)),
                           direct=int(bool(terms[target] & words)), first=int(target == lead),
                           good_lead=int(lead in required), planned=int(target in plan))
                yield {**row, **{k: int(target in ids) for k, ids in orders.items()}}
