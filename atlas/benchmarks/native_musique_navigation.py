"""Public MuSiQue-Ans train-only development replay, no donor or held split.

Run python -m atlas.benchmarks.native_musique_navigation TRAIN_JSONL.
Source: StonyBrookNLP/MuSiQue v1.0 (CC BY 4.0). Select 128 records by
lowest SHA256 of question ID, deduplicate every candidate title + paragraph
by content, sanitize, then sort by opaque digest. No query-specific pool at
search time. Labels describe whole paragraphs, not minimal evidence spans.
All panels are exploratory training data. Each uses 128 consecutive
IDs by hash and can share paragraphs with other panels. Count a support only
if unchanged and every byte was read. Redactions remain in the denominator.
paired_capped uses the strict prefix fitting the actual BM25 read length.
"""
import argparse
from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
import heapq
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from atlas.benchmarks.native_follow import FollowIndex, NavigationIndex
from atlas.benchmarks.verified_opens import OpenLedger
from atlas.chunk import redact_source_bytes_v3, tokenize_generic
from atlas.engine import Atlas

TRAIN = "83a75b1e11e4e9bb8f8308e72ac40ca617ae4431b3a0d955b61cab259248490a"


def _panel(path, panel, title_last=False, *, training=False):
    if panel not in range(4):
        raise ValueError("expected train panel 0 through 3")
    digest = sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
        if digest.hexdigest() != TRAIN:
            raise ValueError("expected pinned MuSiQue-Ans train file")
        source.seek(0)
        records = heapq.nsmallest(128 * (panel + 1), map(json.loads, source),
                                  key=lambda r: sha256(r["id"].encode()).digest())[-128:]
    if len({r["id"] for r in records}) != 128:
        raise ValueError("duplicate case IDs")
    data, cases, changed = {}, [], set()
    supervision = []
    for record in records:
        support, distractors = set(), set()
        for p in record["paragraphs"]:
            raw = (p["title"] + "\n" + p["paragraph_text"]).encode()
            key = sha256(raw).hexdigest() + ".txt"
            if title_last:
                raw = (p["paragraph_text"] + "\n" + p["title"]).encode()
            safe, _ = redact_source_bytes_v3(raw)
            if safe != raw:
                changed.add(key)
            data[key] = safe
            if p["is_supporting"]:
                support.add(key)
            else:
                distractors.add(key)
        if not support:
            raise ValueError("missing paragraph labels")
        cases.append((record["question"], support))
        if training:
            supervision.append((record["answer"], distractors - support))
    if training:
        return dict(sorted(data.items())), cases, changed, supervision
    return dict(sorted(data.items())), cases, changed


def training_panel(path, panel, *, temperature, weight, title_last=False):
    """Return documents, examples and evidence for recurrent_gradients.

    Use only for exploratory training. Labels are paragraph-level proxies.
    Require every chunk of a support, use only that question's supplied
    distractors as negatives, and never negative-sample from other questions.
    Keep all sanitized documents in the writer. Skip changed supports and
    changed distractors for supervision. No answer enters the source list.
    """
    from atlas.benchmarks.native_value_index import EvidencePlan

    data, cases, changed, supervision = _panel(path, panel, title_last, training=True)
    atlas = Atlas()
    atlas.maintain(add_or_edit_sources=list(data.items()))
    pointers = tuple(atlas.snapshot.pointers)
    grouped = {name: [] for name in data}
    for p in pointers:
        grouped[p.source_id].append(p)

    def spans(names):
        return tuple(p for name in sorted(names) for p in grouped[name])

    labels, examples = {}, []
    for (question, support), (answer, distractors) in zip(cases, supervision, strict=True):
        if support & changed:
            continue
        if question in labels:
            raise ValueError("ambiguous duplicate question")
        for name in support:
            if not _complete([(p.byte_start, p.byte_end) for p in grouped[name]], len(data[name])):
                raise ValueError("incomplete support coverage")
        labels[question] = spans(support), spans(distractors - changed)
        examples.append((question, answer))
    return ([doc.decode() for doc in data.values()], examples,
            EvidencePlan(tuple(data), pointers, labels, temperature, weight))


def _complete(intervals, size):
    end = 0
    for left, right in sorted(intervals):
        if left > end:
            return False
        end = max(end, right)
    return end == size


def _read(paths, row, budget=16384):
    ledger = OpenLedger(paths, 16, budget)
    intervals = {}
    for p in row:
        if ledger.bytes_read + p.byte_end - p.byte_start > budget:
            break
        if ledger.open(p.source_id, p.byte_start, p.byte_end, p.sha256) is None:
            raise RuntimeError("unverified or over-budget read")
        intervals.setdefault(p.source_id, []).append((p.byte_start, p.byte_end))
    if ledger.verified != len({p.unit_id for p in row[:ledger.verified]}):
        raise RuntimeError("duplicate read")
    return intervals, ledger.bytes_read, ledger.verified


def _grade(results, data, cases, changed):
    def terms(text):
        return {part for word in tokenize_generic(text) for part in word.casefold().split("_") if part}

    vocab = {name: terms(data[name].decode()) for _, support in cases for name in support}
    disjoint = []
    for question, support in cases:
        words = terms(question)
        disjoint.append({name for name in support if vocab[name].isdisjoint(words)})
    stats, successes = {}, {}
    for arm, rows in results.items():
        counts, full = Counter(), []
        for (intervals, size, calls), (_, support), zero in zip(rows, cases, disjoint, strict=True):
            touched = support.intersection(intervals)
            complete = {n for n in touched - changed if _complete(intervals[n], len(data[n]))}
            full.append(complete == support)
            counts.update(opens=calls, bytes=size, abstentions=int(not calls),
                          all_touched=int(touched == support), all_complete=int(complete == support),
                          any_complete=int(bool(complete)), complete=len(complete),
                          disjoint_complete=len(complete & zero))
        stats[arm] = dict(counts)
        successes[arm] = np.array(full)
    for arm, full in successes.items():
        for ref in ("bm25", "local", "local_linked", "paired", "two_pass", "atlas",
                    "off", "off_two_pass", "matched"):
            if ref not in successes:
                continue
            base = successes[ref]
            stats[arm][ref + "_wins_losses"] = [int((full & ~base).sum()), int((base & ~full).sum())]
    return dict(questions=len(cases), supports=sum(len(s) for _, s in cases),
                changed_supports=sum(len(s & changed) for _, s in cases),
                disjoint=sum(map(len, disjoint)), arms=stats)


def run(path, panel=0, title_last=False, *, session=None):
    """Optionally pass a dedicated, admitted NativeSession without prefix reuse.

    Its corpus is replaced once and invalidated on exit. Each question gets
    two private rankings, holding the value index and any exact prefix fixed.
    Score each ranking directly and after two-pass expansion. No decoding,
    no foreign slots, and no hidden fallback on empty rankings. Supplying a
    session runs the donor. The command-line replay remains donor-free.
    """
    data, cases, changed = _panel(path, panel, title_last)
    atlas = Atlas()
    with TemporaryDirectory() as folder, ExitStack() as cleanup:
        paths = {name: Path(folder) / name for name in data}
        for name, f in paths.items():
            f.write_bytes(data[name])
        directory = Path(folder) / "index" if session is not None else None
        atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=directory)
        pointers = atlas.snapshot.pointers
        index = NavigationIndex(FollowIndex(pointers, data))
        shuffled = np.random.default_rng(42).permutation(index.dest)
        if session is not None:
            cleanup.callback(session.invalidate)
            version = session.load_atlas(atlas, directory, data, enable_ranking=True)
        results = {}
        for q, _ in cases:
            paired = index.shortlist(q, 16384, "paired", False, max_opens=16)
            results.setdefault("paired", []).append(_read(paths, paired))
            two_pass = index.shortlist(q, 16384, "two_pass", False, max_opens=16)
            results.setdefault("two_pass", []).append(_read(paths, two_pass))
            for name in ("novel", "residual", "permuted"):
                order = index._pair_order(q, 16, control=name)
                row = index.shortlist(None, 16384, None, False, max_opens=16,
                                      ranked=(index.pointers[i] for i in order))
                results.setdefault(name, []).append(_read(paths, row))
            seeds = atlas.orient(q, k=16).pointers
            external = {"atlas": seeds}
            if session is not None:
                for arm, use_slots in (("off", False), ("matched", True)):
                    ranked = session.rank(q, version=version, k=16, use_slots=use_slots)
                    if ranked is None:
                        raise RuntimeError("expected a pointer sequence, including for abstentions")
                    external[arm] = tuple(ranked)
                    row = index.shortlist(None, 16384, None, False, ranked=external[arm], max_opens=16)
                    results.setdefault(arm, []).append(_read(paths, row))
            for arm, ranked in external.items():
                row = index.shortlist(q, 16384, "two_pass", False, ranked=ranked, max_opens=16)
                results.setdefault(arm + "_two_pass", []).append(_read(paths, row))
            for method in ("atlas", "bm25", "local"):
                question, scorer, ranked = (None, None, seeds) if method == "atlas" else (q, method, None)
                for kind in ("", "_linked", "_shuffled"):
                    row = index.shortlist(question, 16384, scorer, bool(kind), ranked=ranked, max_opens=16,
                                          _control=shuffled if kind == "_shuffled" else None)
                    results.setdefault(method + kind, []).append(_read(paths, row))
            budget = results["bm25"][-1][1]
            results.setdefault("paired_capped", []).append(_read(paths, paired, budget))
            results.setdefault("two_pass_capped", []).append(_read(paths, two_pass, budget))
    return dict(train_sha256=TRAIN, panel=panel, title_last=title_last, sources=len(data), spans=len(pointers),
                source_bytes=sum(map(len, data.values())), **_grade(results, data, cases, changed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--panel", type=int, choices=range(4), default=0,
                        help="128 IDs per panel by hash. Paragraphs may overlap.")
    parser.add_argument("--title-last", action="store_true", help="Move paragraph titles to the end.")
    print(json.dumps(run(**vars(parser.parse_args()))))
