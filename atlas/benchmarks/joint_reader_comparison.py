"""Four frozen read policies on one content-addressed 8B bank."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from atlas.benchmarks.joint_mteb_diffusion import BM25Index, _tokens
from atlas.benchmarks.joint_reader import JointReader, Source
from atlas.benchmarks.joint_reader_screen import overlap
from atlas.benchmarks.portable_directory import _unit
from atlas.benchmarks.verified_opens import OpenLedger
from atlas.chunk import tokenize_generic


PANEL = "40da4d4245f3cc2630baea39a04213b2f6b4781da3aee47e99959b0f83090fa6"
REFERENCE = "a1fa8fdf98e23c461d5290a00517b2f0c8dd6e3b025cfe148146963c474db7ad"


def check_panel(additions, cases, bank):
    """Bind selection, actual source bytes and every support frequency before scoring."""
    cases = tuple(cases)
    receipt = sorted((panel, sha256(q.encode()).hexdigest(), sorted(freq.items()))
                     for panel, q, gold, freq in cases)
    raw = json.dumps([sorted(additions), receipt], separators=(",", ":")).encode()
    if (sha256(raw).hexdigest() != PANEL
            or any(gold != set(freq) or not gold <= additions.keys() for _, _, gold, freq in cases)
            or any(sha256(body).hexdigest() != key for key, body in additions.items())):
        raise ValueError("different screened panel")
    _check_bank(additions, cases, bank, REFERENCE)


def _check_bank(additions, cases, bank, reference):
    prior = sorted(bank.keys() - additions.keys())
    if (not additions.keys() <= bank.keys()
            or sha256("".join(prior).encode()).hexdigest() != reference
            or any(sha256(b).hexdigest() != k for k, b in bank.items())):
        raise ValueError("different reference inventory or source bytes")
    df = Counter(t for b in bank.values() for t in set(tokenize_generic(b.decode())))
    for _, question, gold, freq in cases:
        if overlap(question, bank, gold, df, len(bank)) != freq:
            raise ValueError("support frequencies differ from final bank")


def _pack(order, pointers):
    plan, room = [], 4096
    for i in order:
        p = pointers[i]
        if p.byte_end <= room:
            plan.append(p)
            room -= p.byte_end
            if len(plan) == 8:
                break
    return tuple(plan)


def _verify(paths, plan):
    ledger = OpenLedger(paths, 8, 4096)
    opened = set()
    for p in plan:
        if p.source_id in opened or ledger.open(p.source_id, 0, p.byte_end, p.sha256) is None:
            raise ValueError("duplicate or unverified source")
        opened.add(p.source_id)
    return opened, ledger.calls, ledger.bytes_read


def _controls(reader, q, raw, centered):
    """Cross shortlist construction, vector precision and use of heading links."""
    directory, pointers = reader._directory, reader._sources
    proposal = directory.order(q)

    def pair(label, order):
        yield label, _pack(order, pointers)
        linked = directory.plan(order, reader._sizes)
        yield label+"_plan", tuple(pointers[i] for i in linked)

    for label, scores in (("center", centered), ("raw", raw @ _unit(q))):
        exact = np.argsort(-scores, kind="stable")
        yield from pair(label+"128", exact[:128])
        # Exact scores already rank the first 96, so the top eight seed the tail.
        near = set()
        for i in exact[:8]:
            near.update(directory.indices[directory.indptr[i]:directory.indptr[i+1]])
        tail = exact[96:]
        linked = np.isin(tail, list(near))
        pool = np.r_[exact[:96], np.r_[tail[linked], tail[~linked]][:32]]
        yield from pair(label+"_links", pool[np.lexsort((pool, -scores[pool]))])
    for codec, gather in (("float", lambda ids: raw[ids]), ("block", reader._store.gather)):
        for policy in ("plain", "links"):
            order = directory.rerank(q, gather, proposal, policy=policy)
            yield from pair(codec+"_"+policy, order)


def replay(data, vectors, queries, cases, *, controls=False):
    """Use source SHA-256 keys and exact question strings for precomputed vectors.

    Cases are (panel, question, support IDs, minimum shared token frequencies)
    from joint_reader_screen. Supply the entire reference plus additions.
    Only the scorer sees support IDs and frequencies.
    """
    keys = sorted(data)
    if not keys or any(sha256(data[k]).hexdigest() != k for k in keys):
        raise ValueError("expected content-addressed source bytes")
    pin = sha256("".join(keys).encode()).hexdigest()
    pointers = [Source(k, k, 0, len(data[k]), k) for k in keys]
    reader = JointReader(pin, pointers, data, vectors, phrase_links=True)
    lexical = BM25Index.build([data[k].decode() for k in keys])
    raw = _unit(np.stack([vectors[k] for k in keys]))
    mean = raw.mean(axis=0)
    x = _unit(raw-mean)

    def plans(question):
        q = queries[question]
        scores, _ = lexical.score(_tokens(question))
        yield "bm25", _pack(np.argsort(-scores, kind="stable"), pointers)
        dense = x @ _unit(_unit(q)-mean)
        yield "dense", _pack(np.argsort(-dense, kind="stable"), pointers)
        baseline = reader.plan(pin, q)
        yield "reader", baseline
        yield "follow", reader.plan(pin, q, follow=True)
        if controls:
            for arm, plan in _controls(reader, q, raw, dense):
                if arm == "block_links_plan" and plan != baseline:
                    raise RuntimeError("reconstructed reader plan differs")
                yield arm, plan

    with TemporaryDirectory() as tmp:
        paths = {k: Path(tmp)/str(i) for i, k in enumerate(keys)}
        for k in keys:
            paths[k].write_bytes(data[k])
        for ordinal, (panel, question, gold, freq) in enumerate(cases):
            if (not gold or not gold <= data.keys() or set(freq) != gold
                    or any(not 0 <= n <= len(keys) for n in freq.values())):
                raise ValueError("invalid support labels")
            weak = {k for k in gold if freq[k] > len(keys)//100}
            strict = {k for k in gold if freq[k] > len(keys)//20}
            row = dict(panel=panel, ordinal=ordinal, weak=len(weak), strict=len(strict))
            for arm, plan in plans(question):
                opened, calls, spent = _verify(paths, plan)
                row[arm+"_weak"] = len(opened & weak)
                row[arm+"_strict"] = len(opened & strict)
                row[arm+"_full"] = int(gold <= opened)
                row[arm+"_calls"], row[arm+"_bytes"] = calls, spent
            yield row
