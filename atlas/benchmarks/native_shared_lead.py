"""MuSiQue TRAIN shared first hops for the Qwen3-8B recurrent reader.

The offline selector sees annotations. Keep the complete union of both
original inventories. No score, ranking or model output selects pairs.
"""
from collections import defaultdict
from hashlib import file_digest, sha256
from itertools import combinations
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from atlas.benchmarks.native_answer_loss import _question_suffix
from atlas.benchmarks.native_musique_navigation import TRAIN, _development_split, _normalize, _separate_records, _source
from atlas.benchmarks.verified_opens import OpenLedger, follow_prompt, read_ranked
from atlas.kv_reader import CHAT_SINK_PREFIX


def _hops(record):
    steps = record["question_decomposition"]
    if len(steps) != 2:
        return
    support = {p["idx"]: p for p in record["paragraphs"] if p["is_supporting"]}
    indices = [s["paragraph_support_idx"] for s in steps]
    if len(support) != 2 or set(indices) != support.keys():
        return
    a, b = (support[i] for i in indices)
    if _normalize(b["title"]) in _normalize(record["question"]):
        return
    return a, b


def _candidates(records, tokenizer):
    groups = defaultdict(list)
    for r in records:
        hops = _hops(r)
        if hops:
            a, b = hops
            groups[a["title"], a["paragraph_text"]].append((r, b))
    for group in groups.values():
        if len(group) < 2:
            continue
        tokens = tokenizer([CHAT_SINK_PREFIX + _question_suffix(r["question"]) for r, _ in group],
                           add_special_tokens=True, truncation=False)["input_ids"]
        for (i, (r, b)), (j, (s, c)) in combinations(enumerate(group), 2):
            if (len(tokens[i]) == len(tokens[j]) and tokens[i] != tokens[j]
                    and _normalize(b["title"]) != _normalize(c["title"])
                    and _normalize(b["paragraph_text"]) != _normalize(c["paragraph_text"])):
                yield r, s


def panel(path, tokenizer):
    """Exclude fit and validation inventories from the existing development split."""
    def order(r):
        return sha256(r["id"].encode()).digest()

    with path.open("rb") as f:
        if file_digest(f, "sha256").hexdigest() != TRAIN:
            raise ValueError("expected pinned MuSiQue TRAIN")
        f.seek(0)
        records = sorted(map(json.loads, f), key=order)
    eligible = list(_separate_records(records[512:], records[:512]))
    fit, validation = _development_split(eligible)
    candidates = _separate_records(records, fit + validation)
    titles, bodies, seen = set(), set(), set()
    banks = []
    for pair in _candidates(candidates, tokenizer):
        questions = tuple(r["question"] for r in pair)
        normalized = set(map(_normalize, questions))
        parts = [p for r in pair for p in r["paragraphs"]]
        names = {_normalize(p["title"]) for p in parts}
        texts = {_normalize(p["paragraph_text"]) for p in parts}
        if len(normalized) != 2 or normalized & seen or names & titles or texts & bodies:
            continue
        items = [_source(p, False) for p in parts]
        if any(changed or len(raw) > 4096 for _, raw, changed in items):
            continue
        data = dict(sorted((k, raw) for k, raw, _ in items))
        lead = _source(_hops(pair[0])[0], False)[0]
        targets = tuple(_source(_hops(r)[1], False)[0] for r in pair)
        if any(len(data[lead]) + len(data[t]) > 4096 for t in targets):
            continue
        prompts = [CHAT_SINK_PREFIX + _question_suffix(follow_prompt(q, data[lead])) for q in questions]
        a, b = tokenizer(prompts, add_special_tokens=True, truncation=False)["input_ids"]
        if len(a) != len(b) or a == b:
            continue
        banks.append((data, lead, questions, targets))
        titles.update(names)
        bodies.update(texts)
        seen.update(normalized)
    if digest(banks) != "c94bc6016f4e74de110907426e8cf666ef153f23b0652e38fbe197c7668c1480":
        raise ValueError("unexpected shared-lead panel")
    return banks


def digest(banks):
    return sha256(json.dumps([(sorted(data), lead, qs, targets)
                              for data, lead, qs, targets in banks]).encode()).hexdigest()


def build_bank(data, folder):
    """Build one verified pointer per original passage, including distractors."""
    from atlas.engine import Atlas

    paths = {key: Path(folder) / key for key in data}
    for key, raw in data.items():
        if sha256(raw).hexdigest() + ".txt" != key:
            raise ValueError("invalid source identity")
        with paths[key].open("xb") as f:
            f.write(raw)
    atlas = Atlas()
    directory = Path(folder) / "index"
    atlas.maintain(add_or_edit_sources=sorted(data.items()), persist_dir=directory,
                   min_bytes=4096, max_bytes=4096, overlap_bytes=0)
    pointers = {p.source_id: p for p in atlas.snapshot.pointers}
    if (len(pointers) != len(atlas.snapshot.pointers) or pointers.keys() != data.keys()
            or any(p.byte_start or p.byte_end != len(data[k]) or p.sha256 + ".txt" != k
                   for k, p in pointers.items())):
        raise ValueError("expected one unchanged pointer per source")
    return atlas, directory, paths, pointers


def collect(session, data, lead, questions, *, reverse, before):
    """Use a dedicated empty session. Return private traces and exact pointers, without labels.

    The caller must guard the writer build independently of rank admission.
    Reversing dict insertion order alone would be undone by load_atlas.
    """
    from atlas.benchmarks.native_feedback_swap import compare
    from atlas.benchmarks.native_session import _ranking_sources

    if (type(reverse) is not bool or session._worlds.head().payload is not None
            or session._slot_only_limit is None):
        raise ValueError("expected empty recurrent session and explicit order")
    with TemporaryDirectory() as folder:
        atlas, directory, paths, pointers = build_bank(data, folder)
        binding, checked, _ = _ranking_sources(atlas, directory, data, False, False)
        names = tuple(sorted(checked, reverse=reverse))
        try:
            version = session._load([checked[n].decode() for n in names], binding, ranking_names=names)
            table = session._worlds.head().payload.binding.value_index
            if set(table.pointers) != set(pointers.values()):
                raise ValueError("incomplete native candidate table")
            traces = compare(session, questions, version=version, paths=paths, max_calls=2, max_bytes=4096,
                             before=before, lead=pointers[lead], k=len(names))
            return traces, pointers
        finally:
            session.invalidate()


def controls(banks):
    """Give every policy the same first open. Grade only after the second."""
    import numpy as np

    from atlas.benchmarks.embedding_mentions import compile_mentions
    from atlas.benchmarks.joint_mteb_diffusion import BM25Index, _tokens

    rows = []
    for n, (data, lead, questions, targets) in enumerate(banks):
        with TemporaryDirectory() as folder:
            _, _, paths, pointers = build_bank(data, folder)
            keys = sorted(data)
            graph = compile_mentions([pointers[k] for k in keys], data)
            index = BM25Index.build([data[k].decode() for k in keys])

            def order(text):
                scores, _ = index.score(_tokens(text))
                return tuple(pointers[keys[j]] for j in np.argsort(-scores, kind="stable"))

            for i, question in enumerate(questions):
                row = dict(bank=n, question=i, sources=len(keys))
                for name, rank in (("question", lambda _: order(question)),
                                   ("lead", lambda text: order(text.removeprefix(follow_prompt(question, b"")))),
                                   ("both", order)):
                    ledger = OpenLedger(paths, 2, 4096)
                    reads = read_ranked(ledger, question, lambda _: (pointers[lead],), follow=rank)
                    if len(reads) != 2 or ledger.verified != 2:
                        raise ValueError("expected two verified reads")
                    row[name + "_hit"] = int(reads[1][0].source_id == targets[i])
                    row[name + "_bytes"] = ledger.bytes_read
                    row[name + "_irrelevant_bytes"] = (1 - row[name + "_hit"]) * len(reads[1][1])
                a, b = keys.index(lead), keys.index(targets[i])
                row["linked"] = int(bool(graph[a, b] or graph[b, a]))
                row["zero_overlap"] = int(set(_tokens(question)).isdisjoint(index.tokens_by_document[b]))
                rows.append(row)
    return rows
