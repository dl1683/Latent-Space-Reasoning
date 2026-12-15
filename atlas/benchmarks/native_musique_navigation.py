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
from time import perf_counter

import numpy as np

from atlas.benchmarks.native_follow import FollowIndex, NavigationIndex
from atlas.benchmarks.verified_opens import OpenLedger, follow_prompt, follow_verified, read_ranked, reserved_row
from atlas.chunk import redact_source_bytes_v3, tokenize_generic
from atlas.engine import Atlas

TRAIN = "83a75b1e11e4e9bb8f8308e72ac40ca617ae4431b3a0d955b61cab259248490a"


def _normalize(text):
    return " ".join(text.casefold().split())


def _separate_records(records, reserved):
    """Exclude entire records if even a distractor overlaps a replay source."""
    normalize = _normalize
    ids = {r["id"] for r in reserved}
    questions = {normalize(r["question"]) for r in reserved}
    titles = {normalize(p["title"]) for r in reserved for p in r["paragraphs"]}
    bodies = {normalize(p["paragraph_text"]) for r in reserved for p in r["paragraphs"]}
    for r in records:
        if r["id"] in ids or normalize(r["question"]) in questions:
            continue
        if all(normalize(p["title"]) not in titles and normalize(p["paragraph_text"]) not in bodies
               for p in r["paragraphs"]):
            yield r


def _development_split(eligible):
    """Hash-ordered TRAIN records already separated from the 512 replay questions."""
    development = eligible[256:336]
    fit = list(_separate_records(eligible[:256], development))
    if not fit or len(development) != 80:
        raise ValueError("insufficient source-disjoint development records")
    return fit, development


def _source(p, title_last):
    title, body = p["title"], p["paragraph_text"]
    raw = (title + "\n" + body).encode()
    key = sha256(raw).hexdigest() + ".txt"
    if title_last:
        raw = (body + "\n" + title).encode()
    safe = redact_source_bytes_v3(raw)[0]
    return key, safe, safe != raw


def _panel(path, panel, title_last=False, *, training=False, separate=False, first_hops=None,
           seed_distractors=None, development=False, foreign_pool=None):
    if panel not in range(4):
        raise ValueError("expected train panel 0 through 3")
    digest = sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
        if digest.hexdigest() != TRAIN:
            raise ValueError("expected pinned MuSiQue-Ans train file")
        source.seek(0)
        def order(r):
            return sha256(r["id"].encode()).digest()

        stream = map(json.loads, source)
        if development and (panel != 0 or separate):
            raise ValueError("development uses panel 0 without separate")
        if separate or development:
            if separate and (not training or panel not in (0, 1)):
                raise ValueError("separate training supports panels 0 and 1 only")
            reserved = heapq.nsmallest(512, stream, key=order)
            source.seek(0)
            stream = _separate_records(map(json.loads, source), reserved)
        if development:
            eligible = sorted(stream, key=order)
            fit, validation = _development_split(eligible)
            records = fit if training else validation
            if foreign_pool is not None:
                used = [p for r in fit + validation for p in r["paragraphs"]]
                titles = {_normalize(p["title"]) for p in used}
                bodies = {_normalize(p["paragraph_text"]) for p in used}
                for r in eligible:
                    for p in r["paragraphs"]:
                        if _normalize(p["title"]) not in titles and _normalize(p["paragraph_text"]) not in bodies:
                            key, safe, _ = _source(p, title_last)
                            foreign_pool[key] = safe
        else:
            records = heapq.nsmallest(128 * (panel + 1), stream, key=order)[128 * panel:]
    if len({r["id"] for r in records}) != ((120 if training else 80) if development else 128):
        raise ValueError("duplicate case IDs")
    data, cases, changed = {}, [], set()
    supervision = []
    for record in records:
        support, distractors = set(), set()
        by_index = {}
        for p in record["paragraphs"]:
            key, safe, redacted = _source(p, title_last)
            if redacted:
                changed.add(key)
            data[key] = safe
            if p["is_supporting"]:
                support.add(key)
                by_index[p["idx"]] = key
            else:
                distractors.add(key)
        if not support:
            raise ValueError("missing paragraph labels")
        cases.append((record["question"], support))
        if seed_distractors is not None:
            seed_distractors.append(distractors - support)
        if first_hops is not None:
            first_hops.append(by_index[record["question_decomposition"][0]["paragraph_support_idx"]])
        if training:
            supervision.append((record["answer"], distractors - support))
    if training:
        return dict(sorted(data.items())), cases, changed, supervision
    return dict(sorted(data.items())), cases, changed


def _completing_leads(index, data, question, support, candidates):
    """Simulate the fixed BM25 continuation over the verified immutable training bytes."""
    successful = []
    for seed in candidates:
        raw = data[seed.source_id][seed.byte_start:seed.byte_end]
        if len(raw) > 16384:
            continue
        ranked = _lexical(index, follow_prompt(question, raw))
        row = index.shortlist(None, 16384, None, False, ranked=(seed, *ranked), max_opens=16)
        spans = {}
        for p in row:
            spans.setdefault(p.source_id, []).append((p.byte_start, p.byte_end))
        if all(_complete(spans.get(name, ()), len(data[name])) for name in support):
            successful.append(seed)
    return successful


def _preferred_leads(index, data, question, support, positives, reverse):
    successful = _completing_leads(index, data, question, support, positives)
    if not successful or len(successful) == len(positives):
        return ()
    return tuple(p for p in positives if (p in successful) != reverse)


def _initial_negatives(index, data, question, support, negatives, mode):
    """Neutralize potential leads only where the question alone misses evidence."""
    spans = {}
    for p in _lexical(index, question):
        spans.setdefault(p.source_id, []).append((p.byte_start, p.byte_end))
    if all(_complete(spans.get(n, ()), len(data[n])) for n in support):
        return negatives
    rescued = _completing_leads(index, data, question, support, negatives)
    if not rescued or len(rescued) == len(negatives):
        return negatives
    if mode == "random":
        # Same number per question, independent of each candidate's outcome.
        def key(p):
            return sha256((question + "\0" + p.binding_sha256).encode()).digest()
        rescued = sorted(negatives, key=key)[:len(rescued)]
    return tuple(p for p in negatives if p not in rescued)


def training_panel(path, panel, *, temperature, weight, title_last=False, separate=False, follow=False,
                   development=False, reserved_targets=None, lead_preference=None, mask_leads=None,
                   budget_loss=False):
    """Return documents, examples and evidence for recurrent_gradients.

    Use only for exploratory training. Labels are paragraph-level proxies.
    Require every chunk of a support, use only that question's supplied
    distractors as negatives, and never negative-sample from other questions.
    Keep all sanitized documents in the writer. Skip changed supports and
    changed distractors for supervision. No answer enters the source list.

    For transfer experiments use separate=True with panel 0 or 1. This
    excludes the four replay panels' questions, titles and paragraph bodies
    before selecting any records. The two training panels can overlap each
    other in sources. Filtering selects less common topics and does not
    guarantee semantic independence. All data remains exploratory train.
    The default intentionally reuses replay inputs for in-sample diagnostics.

    For a fresh fit and validation pair use development=True, panel=0 on
    both training_panel and run. Use only this fit for that comparison.
    The other training options overlap these inputs. Both sides exclude
    replay records and share no normalized questions, titles or bodies.

    follow=True retains the original cases and adds a private second query
    after one blind BM25 read when available. The second loss targets the
    same answer and only unread evidence. Each query has equal weight. No
    follow-up text is written into the corpus or shared between queries.

    For a paired pointer fit with follow=True, compare reserved_targets
    "all_unread" and "outside_prefix". Both retain all initial questions
    and the same follow-ups with a replaceable tail and required evidence
    beyond the protected twelve. Only the second removes protected positive
    pointers from the follow-up loss. Neither changes the negatives, excludes
    the original tail targets or sends extra passage text to the reader.
    Leave unset for the full follow-up population.

    On the development fit only, lead_preference="complete" adds a mean
    pairwise logistic term for initial questions where only some required
    spans lead to complete evidence via conditioned BM25 (16 opens, 16 KiB).
    "reverse" flips those preferences on exactly the same pairs. The ordinary
    loss, negatives and follow prompts are unchanged. Evaluate adaptive_bm25
    and direct coverage on the separate development replay.

    Independently, mask_leads="rescue" omits a judged distractor from
    initial negatives if it leads to complete evidence after question-only
    BM25 misses. It never becomes a positive. "random" omits a deterministic
    count-matched sample instead. Keep all negatives if none would remain.
    Both options leave follow-up supervision and the corpus untouched.

    budget_loss=True adds a hinge on the weakest required span against
    the detached full-corpus top-k boundary. Allow 16 direct reads or 15
    unread spans after the verified seed. This targets unrestricted ranking
    only. Score actual verified reads separately, including ties and abstentions.
    """
    from atlas.benchmarks.native_value_index import EvidencePlan

    if type(budget_loss) is not bool or (budget_loss and (not development or reserved_targets is not None)):
        raise ValueError("budget loss requires unrestricted development ranking")
    if lead_preference is not None and (not development or lead_preference not in ("complete", "reverse")):
        raise ValueError("lead preference requires development and complete or reverse")
    if mask_leads is not None and (not development or mask_leads not in ("rescue", "random")):
        raise ValueError("lead masking requires development and rescue or random")
    if reserved_targets is not None and (not follow or reserved_targets not in ("all_unread", "outside_prefix")):
        raise ValueError("reserved targets require follow=True and all_unread or outside_prefix")
    data, cases, changed, supervision = _panel(path, panel, title_last, training=True, separate=separate,
                                               development=development)
    atlas = Atlas()
    atlas.maintain(add_or_edit_sources=list(data.items()))
    pointers = tuple(atlas.snapshot.pointers)
    limits = {}
    if budget_loss and any(p.byte_end - p.byte_start > 1024 for p in pointers):
        raise ValueError("budget loss requires 16 spans to fit 16 KiB")
    preferred = {}
    if follow or lead_preference is not None or mask_leads is not None:
        index = NavigationIndex(FollowIndex(pointers, data))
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
        positives, negatives = spans(support), spans(distractors - changed)
        initial = negatives if mask_leads is None else _initial_negatives(
            index, data, question, support, negatives, mask_leads)
        labels[question] = positives, initial
        if budget_loss:
            limits[question] = (16, None)
        if lead_preference is not None:
            leads = _preferred_leads(index, data, question, support, positives, lead_preference == "reverse")
            if leads:
                preferred[question] = leads
        examples.append((question, answer))
        if follow:
            seed = next(iter(_lexical(index, question)), None)
            if seed is None:
                continue
            # FollowIndex verified these immutable bytes at construction.
            # Keep other spans from the same source eligible for completion.
            raw = data[seed.source_id][seed.byte_start:seed.byte_end]
            prompt = follow_prompt(question, raw)
            if prompt in labels:
                raise ValueError("ambiguous duplicate follow-up")
            remaining = tuple(p for p in positives if p != seed)
            rivals = tuple(p for p in negatives if p != seed)
            if reserved_targets is not None:
                baseline = index.shortlist(question, 16384, "two_pass", False, max_opens=16)
                if len(baseline) <= 12:
                    continue
                if baseline[0] != seed:
                    raise ValueError("follow-up seed differs from reserved navigation")
                outside = tuple(p for p in remaining if p not in baseline[:12])
                if not outside:
                    continue
                if reserved_targets == "outside_prefix":
                    remaining = outside
            if not remaining or not rivals:
                raise ValueError("expected unread positive and negative evidence")
            labels[prompt] = remaining, rivals
            if budget_loss:
                limits[prompt] = (15, seed)
            examples.append((prompt, answer))
    return ([doc.decode() for doc in data.values()], examples,
            EvidencePlan(tuple(data), pointers, labels, temperature, weight, preferred or None, limits or None))


def _match_lengths(lengths, count, total):
    """Deterministic swaps among whole documents, fail closed on a residual."""
    if len(lengths) < count:
        raise ValueError("insufficient foreign documents")
    selected = set(sorted(lengths)[:count])
    delta = total - sum(lengths[n] for n in selected)
    while delta:
        inside, outside = {}, {}
        for name, length in sorted(lengths.items()):
            (inside if name in selected else outside).setdefault(length, name)
        direction = 1 if delta > 0 else -1
        for step in range(min(abs(delta), max(lengths.values())), 0, -1):
            change = step * direction
            donor = next((n for n in inside if n + change in outside), None)
            if donor is not None:
                selected.remove(inside[donor])
                selected.add(outside[donor + change])
                delta -= change
                break
        else:
            raise ValueError("could not match whole-document token budget")
    return sorted(selected)


def _foreign_documents(reader, data, pool, limit, title_last, *, capacity=None):
    """Match writer length without consulting questions, answers or supports."""
    from atlas.kv_reader import serialize_exact_prefix_units

    def body(raw):
        return raw.rsplit(b"\n", 1)[0] if title_last else raw.split(b"\n", 1)[-1]

    blocked = {body(raw) for raw in data.values()}
    candidates = {name: raw.decode() for name, raw in pool.items()
                  if name not in data and body(raw) not in blocked}
    target_docs = [raw.decode() for raw in data.values()]
    ids = reader._framed_cpu_ids(target_docs, max_total_tokens=limit)
    target = ids.shape[1]
    lengths = {name: len(reader.tokenizer(serialize_exact_prefix_units([doc]),
                                          add_special_tokens=False)["input_ids"])
               for name, doc in candidates.items()}
    if capacity is None:
        names = _match_lengths(lengths, len(data), target - reader.sink_len)
    else:
        from atlas.benchmarks.native_answer_loss import _document_groups, _document_lengths

        room = capacity - reader.sink_len
        groups = list(_document_groups(_document_lengths(reader, target_docs, ids), room))
        # Assign the most constrained (usually final) groups first, then
        # restore the original group order. No source can be spent twice.
        assigned = {}
        for i in sorted(range(len(groups)), key=lambda j: groups[j][0]):
            count, total = groups[i]
            slack = room - groups[i - 1][1] if i else 0
            group = _match_lengths(lengths, count, total)
            # The first frame must overflow the preceding group. Otherwise
            # greedy packing would move it into the previous window.
            first = next((n for n in group if lengths[n] > slack), None)
            if first is None:
                raise ValueError("cannot match packed window boundary")
            group.remove(first)
            assigned[i] = [first, *group]
            for name in assigned[i]:
                del lengths[name]
        names = [name for i in range(len(groups)) for name in assigned[i]]
    documents = [candidates[name] for name in names]
    foreign_ids = reader._framed_cpu_ids(documents, max_total_tokens=limit)
    if foreign_ids.shape[1] != target:
        raise ValueError("foreign corpus tokenization mismatch")
    if capacity is not None:
        actual = _document_lengths(reader, documents, foreign_ids)
        if list(_document_groups(actual, room)) != groups:
            raise ValueError("foreign corpus packing mismatch")
    return documents, dict(tokens=target, sources=len(names),
                           source_ids_sha256=sha256("\n".join(names).encode()).hexdigest())


def _complete(intervals, size):
    end = 0
    for left, right in sorted(intervals):
        if left > end:
            return False
        end = max(end, right)
    return end == size


class _ReadReceipt(tuple):
    """Preserve the existing three-field result and attach ordered verified spans."""
    def __new__(cls, intervals, size, calls, trace):
        result = super().__new__(cls, (intervals, size, calls))
        result.trace = tuple(trace)
        return result


def _completion_cost(row, support, data, changed):
    """First verified prefix covering every unchanged annotated paragraph."""
    if not support or support & changed:
        return None
    intervals, covered, size = {}, set(), 0
    for calls, (name, start, end) in enumerate(row.trace, 1):
        size += end - start
        if name not in support or name in covered:
            continue
        spans = intervals.setdefault(name, [])
        spans.append((start, end))
        if _complete(spans, len(data[name])):
            covered.add(name)
            if covered == support:
                return calls, size
    return None


def _paired_costs(left, right):
    """Compare first complete prefixes on the same questions, keeping misses separate."""
    counts = Counter(left_only=0, right_only=0, neither=0, both=0,
                     cheaper=0, costlier=0, equal=0, tradeoff=0)
    for a, b in zip(left, right, strict=True):
        if a is None or b is None:
            counts["neither" if a is b else "left_only" if b is None else "right_only"] += 1
            continue
        counts["both"] += 1
        if a == b:
            counts["equal"] += 1
        elif a[0] <= b[0] and a[1] <= b[1]:
            counts["cheaper"] += 1
        elif a[0] >= b[0] and a[1] >= b[1]:
            counts["costlier"] += 1
        else:
            counts["tradeoff"] += 1
    return dict(counts)


def _support_components(cases):
    """Group questions transitively by shared annotated source, offline only."""
    members = {}
    for i, (_, support) in enumerate(cases):
        for source in support:
            members.setdefault(source, []).append(i)
    unseen = set(range(len(cases)))
    components = []
    while unseen:
        group = [unseen.pop()]
        for i in group:
            for source in cases[i][1]:
                for j in members.pop(source, ()):
                    if j in unseen:
                        unseen.remove(j)
                        group.append(j)
        components.append(group)
    return components


def _support_sensitivity(groups, left, right):
    """Net completed questions after dropping each source group in turn."""
    deltas = [sum(int(left[i]) - int(right[i]) for i in group) for group in groups]
    net = sum(deltas)
    return dict(positive=sum(d > 0 for d in deltas), negative=sum(d < 0 for d in deltas),
                leave_one_out_net=[net - max(deltas), net - min(deltas)] if len(groups) > 1 else None)


def _prefix_completion(results, data, cases, changed):
    """Offline prefix frontiers, not a smaller-budget rerun or a stopping policy."""
    caps = ((1, 512), (4, 2048), (8, 8192), (12, 16384), (16, 16384))
    costs = {arm: [_completion_cost(row, support, data, changed)
                   for row, (_, support) in zip(rows, cases, strict=True)]
             for arm, rows in results.items()}
    # Compare identical read policies across states. In particular, a direct
    # off ranking does not control for a verified follow-up or paired expansion.
    refs = {}
    for arm in costs:
        controls = ["two_pass"]
        if arm.startswith("joint_"):
            controls.extend((arm.removeprefix("joint_"), "phrase_reserved"))
        if arm.startswith(("adaptive_", "shared_")):
            controls.append(arm.split("_", 1)[1])
            controls.extend(_neighbor_refs(arm))
            if arm.startswith("adaptive_"):
                controls.append(arm.replace("adaptive_", "shared_", 1))
        if "matched" in arm:
            controls.extend(arm.replace("matched", state)
                            for state in ("off", "foreign", "trained_off", "matched_pause"))
        refs[arm] = [ref for ref in controls if ref in costs and ref != arm]
    report = {}
    groups = _support_components(cases)
    sensitivity = {}
    for opens, size in caps:
        flags = {arm: [c is not None and c[0] <= opens and c[1] <= size for c in values]
                 for arm, values in costs.items()}
        sensitivity[f"{opens}/{size}"] = {
            arm: {ref: _support_sensitivity(groups, values, flags[ref]) for ref in refs[arm]}
            for arm, values in flags.items() if refs[arm]}
        report[f"{opens}/{size}"] = {
            arm: dict(complete=sum(values), paired={
                ref: [sum(a and not b for a, b in zip(values, flags[ref], strict=True)),
                      sum(b and not a for a, b in zip(values, flags[ref], strict=True))]
                # Retain the original cross-policy comparisons for callers.
                for ref in dict.fromkeys((*refs[arm], "off", "foreign", "trained_off",
                                          "read_off_reserved", "read_foreign_reserved",
                                          "read_trained_off_reserved"))
                if ref in flags and ref != arm})
            for arm, values in flags.items()}
    return dict(questions=len(cases), caps=report,
                support_components=dict(sizes=sorted(map(len, groups), reverse=True), caps=sensitivity),
                first_complete={arm: {ref: _paired_costs(values, costs[ref]) for ref in refs[arm]}
                                for arm, values in costs.items() if refs[arm]})


def _read(paths, row, budget=16384):
    ledger = OpenLedger(paths, 16, budget)
    intervals, trace = {}, []
    for p in row:
        if ledger.bytes_read + p.byte_end - p.byte_start > budget:
            break
        if ledger.open(p.source_id, p.byte_start, p.byte_end, p.sha256) is None:
            raise RuntimeError("unverified or over-budget read")
        intervals.setdefault(p.source_id, []).append((p.byte_start, p.byte_end))
        trace.append((p.source_id, p.byte_start, p.byte_end))
    if ledger.verified != len({p.unit_id for p in row[:ledger.verified]}):
        raise RuntimeError("duplicate read")
    return _ReadReceipt(intervals, ledger.bytes_read, ledger.verified, trace)


def _short_budget_rows(paths, index, question, external):
    """Rerun the selection policy at eight opens, not a prefix of sixteen."""
    options = dict(max_bytes=8192, max_opens=8, linked=False)
    rows = {method: index.shortlist(question, method=method, **options)
            for method in ("bm25", "two_pass")}
    for arm, ranked in external.items():
        rows[arm] = index.shortlist(None, method=None, ranked=ranked, **options)
        rows[arm + "_two_pass"] = index.shortlist(question, method="two_pass", ranked=ranked, **options)
    if any(len(row) > 8 for row in rows.values()):
        raise RuntimeError("short-budget selection exceeded open cap")
    return {arm: _read(paths, row, budget=8192) for arm, row in rows.items()}


def _latent_read(paths, index, question, first, follow):
    """Replay the harness with a previously validated, affordable first pointer."""
    ledger = OpenLedger(paths, 16, 16384)

    def checked(prompt):
        ranked = follow(prompt)
        if ranked is None:
            raise RuntimeError("expected a pointer sequence, including for abstentions")
        ranked = tuple(ranked)
        # Validate even the unused tail, without selecting or reordering it.
        index.shortlist(None, 16384, None, False, ranked=ranked, max_opens=1)
        return ranked

    opened = read_ranked(ledger, question, lambda _: first, follow=checked)
    intervals, trace = {}, []
    for p, _ in opened:
        intervals.setdefault(p.source_id, []).append((p.byte_start, p.byte_end))
        trace.append((p.source_id, p.byte_start, p.byte_end))
    return _ReadReceipt(intervals, ledger.bytes_read, ledger.verified, trace)


def _seed_controls(paths, index, neighbors, session, version, question, first, prefix, results, costs, reuse):
    """Same charged seed, four follow-ups without another donor invocation."""
    for method in ("value", "lexical", "bm25", "query_only"):
        label = prefix + method

        def expand(prompt):
            start = perf_counter()
            if method == "value":
                hits = session.follow(first[0], version=version, method="value", k=16)
            elif method == "lexical":
                hits = neighbors.rank(first[0], None, method, 16)
            else:
                hits = _lexical(index, question if method == "query_only" else prompt)
            if costs is not None:
                meter = costs.setdefault("neighbors", {}).setdefault(label, Counter())
                meter.update(calls=1, wall_ms=(perf_counter() - start) * 1000, abstentions=int(not hits))
            return hits

        row = results["shared_" + method][-1] if reuse else _latent_read(paths, index, question, first, expand)
        results.setdefault(label, []).append(row)


def _lexical(index, prompt):
    scores = index._scores(prompt, "bm25")
    return [index.pointers[i] for i in np.argsort(-scores, kind="stable")[:16] if scores[i] > 0]


def _reserved_follow_row(index, baseline, ranked):
    """Keep the first twelve blind reads; let one rank replace the tail.

    Cap at the blind row's actual opens and bytes, not the larger nominal
    budget. Fill unused tail capacity from the original row explicitly.
    No proposed pointers means exact baseline replay.
    """
    return reserved_row(lambda **kwargs: index.shortlist(None, method=None, **kwargs), baseline, ranked)


def _follow(paths, index, seed, question, rank, *, condition, capture=None):
    if seed is None:
        return _ReadReceipt({}, 0, 0, ())
    ledger = OpenLedger(paths, 16, 16384)

    def navigate(**kwargs):
        return index.shortlist(None, method=None, **kwargs)

    def recorded_rank(prompt):
        ranked = rank(prompt)
        if ranked is None:
            return None
        ranked = tuple(ranked)
        if capture is not None:
            capture.extend(ranked)
        return ranked

    opened = follow_verified(ledger, seed, question, recorded_rank, navigate, condition=condition)
    intervals = {}
    for p, _ in opened:
        intervals.setdefault(p.source_id, []).append((p.byte_start, p.byte_end))
    return _ReadReceipt(intervals, ledger.bytes_read, ledger.verified,
                        [(p.source_id, p.byte_start, p.byte_end) for p, _ in opened])


def _tail_headroom(paths, index, data, cases, changed, baselines, entire_order, *, repairable=None):
    """Offline only. Which blind misses could a perfect reserved tail repair?

    Require a partition of each support so that all missing pointers are
    necessary. Count complete sets only, since order matters for partial hits.
    """
    def size(ps):
        return sum(p.byte_end - p.byte_start for p in ps)

    grouped = {}
    for p in index.pointers:
        grouped.setdefault(p.source_id, []).append(p)
    counts = Counter()
    for i, ((_, support), row, (eligible, _, _)) in enumerate(zip(cases, baselines, entire_order, strict=True)):
        if support & changed:
            counts["changed"] += 1
            continue
        gold = []
        for name in sorted(support):
            end = 0
            for p in sorted(grouped[name], key=lambda p: p.byte_start):
                if p.byte_start != end or p.byte_end <= end:
                    raise ValueError("expected a partition of each support")
                end = p.byte_end
                gold.append(p)
            if end != len(data[name]):
                raise ValueError("expected a partition of each support")
        if len(gold) > 16:
            raise ValueError("too many pointers for a perfect top 16")
        missing = set(gold) - set(row[:12])
        tail = row[12:]
        over_opens = len(missing) > len(tail)
        over_bytes = size(missing) > size(tail)
        if not missing:
            outcome = "protected"
        elif missing.issubset(tail):
            outcome = "at_risk"
        elif over_opens or over_bytes:
            outcome = "both_caps" if over_opens and over_bytes else "open_cap" if over_opens else "byte_cap"
        else:
            outcome = "repairable"
            if repairable is not None:
                repairable[i] = set(gold) - set(row)
            counts["needs_" + str(len(missing))] += 1
            if any(not _complete(eligible.get(n, []), len(data[n])) for n in support):
                counts["repairable_beyond_order"] += 1
        ideal = _reserved_follow_row(index, row, gold)
        intervals, spent, opens = _read(paths, ideal)
        complete = all(_complete(intervals.get(n, []), len(data[n])) for n in support)
        if (complete != (outcome in {"protected", "at_risk", "repairable"})
                or spent > size(row) or opens > len(row)):
            raise RuntimeError("verified tail replay disagrees with capacity")
        counts[outcome] += 1
    return dict(counts)


def _feedback_coverage(rankings, repairable):
    """Three separate top-16 memberships per missing pointer and per required set.

    Bits denote first, second, pooled in that order. For example, 100
    means only the first list contained the item. Two complementary partial
    lists do not count as a complete proposal. No selection or opening here.
    """
    report = {}
    for label, by_case in rankings.items():
        pointers, sets = Counter(), Counter()
        for i, lists in by_case.items():
            if len(lists) != 3 or any(len(row) > 16 for row in lists):
                raise ValueError("expected three individually capped feedback rankings")
            if i not in repairable:
                continue
            required = repairable[i]
            sets["".join("1" if required <= row else "0" for row in lists)] += 1
            for p in required:
                pointers["".join("1" if p in row else "0" for row in lists)] += 1
        report[label] = dict(calls=len(by_case), missing_pointers=pointers, required_sets=sets,
                             skipped_repairable=len(repairable) - sum(sets.values()))
    return report


def _paired_feedback(rankings, repairable):
    """Compare matched evidence with controls on the same question and prompt.

    Classify a split only when neither step covers the whole missing set.
    The union diagnoses complementarity, never a successful top-16. Check
    each control list separately before checking the union of controls.
    """
    report = {}
    for prefix in ("", "read_"):
        matched = rankings.get(prefix + "matched")
        controls = [prefix + arm for arm in ("off", "foreign", "trained_off")
                    if prefix + arm in rankings]
        if matched is None or not controls:
            continue
        common = repairable.keys() & matched.keys()
        for label in controls:
            common.intersection_update(rankings[label])
        counts = {}
        for i in sorted(common):
            required = repairable[i]
            first, second, pooled = matched[i]
            one = required <= first or required <= second
            if required <= pooled:
                kind = "pooled_and_step" if one else "pooled_only"
            elif one:
                kind = "lost_by_pooling"
            elif required <= first | second:
                kind = "split_across_steps"
            else:
                kind = "incomplete"
            rows = [row for label in controls for row in rankings[label][i]]
            if any(required <= row for row in rows):
                overlap = "single_control_list"
            elif required <= set().union(*rows):
                overlap = "across_control_lists"
            else:
                overlap = "absent_from_control_union"
            counts.setdefault(kind, Counter())[overlap] += 1
        report[prefix + "matched"] = dict(controls=controls, paired=len(common),
                                           skipped=len(repairable) - len(common), counts=counts)
    return report


def _proposal_drift(index, data, cases, changed, seeds, distractors, repairable, proposed, results):
    """Grade existing proposals before tail selection, with no new reads.

    Count whole supports by pointer identity. For repairable blind misses
    distinguish a necessary pointer absent from the proposal plus baseline
    from a complete proposal that did not survive actual tail selection.
    """
    grouped = {}
    for p in index.pointers:
        grouped.setdefault(p.source_id, set()).add(p)
    report = {}
    for i, ((_, support), seed, negatives) in enumerate(zip(cases, seeds, distractors, strict=True)):
        group = ("no_seed" if seed is None else "changed_seed" if seed in changed else
                 "support" if seed in support else "distractor" if seed in negatives else "unjudged")
        bucket = report.setdefault(group, {"questions": 0, "repairable": 0, "arms": {}})
        bucket["questions"] += 1
        bucket["repairable"] += int(i in repairable)
        coverage = {}
        for arm in ("bm25", "off", "matched", "foreign", "trained_off"):
            label = "read_" + arm + "_reserved"
            if label not in proposed:
                continue
            before = proposed["seed_" + arm + "_reserved"][i]
            after = proposed[label][i]
            left, right = ({n for n in support - changed if grouped[n] <= row} for row in (before, after))
            coverage[arm] = left, right
            counts = bucket["arms"].setdefault(arm, Counter(
                before_possible=0, missing_from_pool=0, lost_in_selection=0, verified_rescue=0))
            counts.update(before=len(left), after=len(right), gained=len(right - left), lost=len(left - right))
            if i in repairable:
                required = repairable[i]
                intervals = results[label][i][0]
                complete = all(_complete(intervals.get(n, []), len(data[n])) for n in support)
                if complete and not required <= after:
                    raise RuntimeError("verified rescue missing from candidate pool")
                counts.update(before_possible=int(required <= before),
                              missing_from_pool=int(not required <= after),
                              lost_in_selection=int(required <= after and not complete),
                              verified_rescue=int(complete))
        if {"off", "matched", "foreign"} <= coverage.keys():
            (m0, m), (o0, o), (f0, f) = (coverage[a] for a in ("matched", "off", "foreign"))
            shared = m0 & o0 & f0
            bucket.setdefault("shared_before", Counter()).update(
                supports=len(shared), kept_only_matched=len((shared & m) - (o | f)),
                lost_only_matched=len((shared & o & f) - m), lost_all=len(shared - (m | o | f)))
    return report


def _reach(paths, index, cases):
    """Offline selection ceilings. Hold the original 16-open expansion fixed.

    Promote only annotated spans from each candidate pool, never opening
    the entire tail. Require that even the full gold union fits the budget.
    """
    pools = {"first64": [], "entire_order": [], "all_indexed": []}
    grouped = {}
    for p in index.pointers:
        grouped.setdefault(p.source_id, []).append(p)
    for question, support in cases:
        gold = [p for n in sorted(support) for p in grouped[n]]
        if len(gold) > 16 or sum(p.byte_end - p.byte_start for p in gold) > 16384:
            raise ValueError("selection ceiling requires all annotated spans to fit")
        order = dict.fromkeys(index._pair_order(question, 16, two_pass=True))
        eligible = {index.pointers[j]: rank for rank, j in enumerate(order)}
        pools["first64"].append(_read(paths, [p for p in gold if eligible.get(p, 64) < 64]))
        pools["entire_order"].append(_read(paths, [p for p in gold if p in eligible]))
        pools["all_indexed"].append(_read(paths, gold))
    return pools


def _neighbor_refs(arm):
    if arm.startswith("shared_"):
        return ("shared_value", "shared_lexical", "shared_bm25", "shared_query_only")
    if arm in ("adaptive_matched", "adaptive_bm25"):
        return ("adaptive_value", "adaptive_lexical", "adaptive_bm25", "adaptive_query_only")
    return ()


def _follow_refs(arm):
    if arm.startswith(("adaptive_", "shared_")):
        policy, state = arm.split("_", 1)
        return (state, "shared_" + state, *_neighbor_refs(arm), *(policy + "_" + ref for ref in
                ("off", "foreign", "trained_off", "matched_pause")))
    suffix = "_reserved" if arm.endswith("_reserved") else ""
    return {
        "read_uniform": ("read_matched" + suffix,),
        "read_weighted": ("read_matched" + suffix, "read_uniform" + suffix),
    }.get(arm.removesuffix("_reserved"), ())


def _seed_comparisons(groups, successes, disjoint_hits, disjoint):
    """Pair questions within the common seed strata, and passages by source within question."""
    reports = {}
    baseline = "oracle_expanded" if "oracle_expanded" in successes else "two_pass"
    for arm in ("read_bm25_reserved", "read_matched_reserved", "read_uniform_reserved", "read_weighted_reserved"):
        if arm not in successes:
            continue
        refs = [baseline, *(_follow_refs(arm) or (arm.replace("read_", "seed_"),))]
        if arm == "read_matched_reserved":
            refs.extend(("read_bm25_reserved", "read_off_reserved", "read_foreign_reserved",
                         "read_trained_off_reserved"))
        for ref in refs:
            if ref not in successes:
                continue
            strata = {}
            for i, group in enumerate(groups):
                a, b = bool(successes[arm][i]), bool(successes[ref][i])
                left, right = disjoint_hits[arm][i], disjoint_hits[ref][i]
                strata.setdefault(group, Counter()).update(
                    questions=1, wins=int(a and not b), losses=int(b and not a),
                    both=int(a and b), neither=int(not a and not b),
                    disjoint=len(disjoint[i]), gained=len(left - right),
                    lost=len(right - left), retained=len(left & right))
            reports.setdefault(arm, {})[ref] = strata
    return reports


def _state_specific_follow(groups, successes, verified_hits):
    """Joint attribution after verified opens, not a serving-time policy.

    A matched win over each control can occur on different questions. Count
    cases and individual support sources that beat both controls on the same
    question. Seed-to-read changes identify drift from a shared passage.
    Partition unique conditioned rescues by whether any complete support
    was absent from both controls on that very question. Their union is a
    diagnostic over two runs, never an equal-budget serving baseline.
    """
    baseline = "oracle_expanded" if "oracle_expanded" in successes else "two_pass"
    arms = [baseline, "seed_matched_reserved", "read_matched_reserved",
            "read_off_reserved", "read_foreign_reserved"]
    if not all(arm in successes for arm in arms):
        return {}
    reports = {}
    for group, b, s, m, o, f, mh, oh, fh in zip(
            groups, *(successes[arm] for arm in arms),
            *(verified_hits[arm] for arm in arms[2:]), strict=True):
        row = reports.setdefault(group, Counter())
        rescue = m and not s and not o and not f and not b
        unique = mh - (oh | fh)
        row.update(questions=1,
                   matched_only=int(m and not o and not f),
                   controls_only=int(not m and o and f),
                   matched_only_beyond_blind=int(m and not o and not f and not b),
                   conditioned_matched_only_rescue=int(rescue),
                   rescue_beyond_control_union=int(rescue and bool(unique)),
                   rescue_within_control_union=int(rescue and not unique),
                   conditioned_matched_regression=int(s and not m),
                   conditioned_regression_both_controls_complete=int(s and not m and o and f),
                   blind_regression=int(b and not m),
                   supports_only_matched=len(unique),
                   supports_both_controls_not_matched=len((oh & fh) - mh))
    return reports


def _exclusive_reads(results, successes, cases, data):
    """Compare the blind row and every available reserved replacement on the same question.

    A sole winner may combine pieces already seen by different alternatives.
    Merge verified byte intervals per source before crediting unseen bytes.
    The union is an offline diagnostic across multiple budgets.
    """
    arms = ["two_pass", *sorted(a for a in results if a.endswith("_reserved"))]
    if len(arms) < 2 or "two_pass" not in results:
        return {}
    report = {arm: Counter(sole_complete=0, unseen_source=0, unseen_bytes_only=0,
                           covered_by_union=0, sole_miss=0) for arm in arms}
    for i, (_, support) in enumerate(cases):
        winners = [a for a in arms if successes[a][i]]
        if len(winners) == len(arms) - 1:
            report[next(a for a in arms if a not in winners)]["sole_miss"] += 1
        if len(winners) != 1:
            continue
        winner = winners[0]
        row = report[winner]
        row["sole_complete"] += 1
        union = {n: [span for a in arms if a != winner for span in results[a][i][0].get(n, ())]
                 for n in support}
        if any(not spans for spans in union.values()):
            row["unseen_source"] += 1
        elif any(not _complete(spans, len(data[n])) for n, spans in union.items()):
            row["unseen_bytes_only"] += 1
        else:
            row["covered_by_union"] += 1
    return report


def _disjoint_supports(data, cases):
    """Identify annotated sources sharing no question terms for offline grading."""
    def terms(text):
        return {part for word in tokenize_generic(text) for part in word.casefold().split("_") if part}

    vocab = {name: terms(data[name].decode()) for _, support in cases for name in support}
    disjoint = []
    for question, support in cases:
        words = terms(question)
        disjoint.append({name for name in support if vocab[name].isdisjoint(words)})
    return disjoint


def _grade(results, data, cases, changed, first_hops=None, seed_sources=None, pools=None):
    disjoint = _disjoint_supports(data, cases)
    # Stratify only after all rankings and opens. Unlabeled sources are
    # not necessarily irrelevant. Missing seeds remain in the overall rate.
    strata = Counter()
    if seed_sources is not None:
        groups = ["no_seed" if source is None else
                  "support_seed" if source in support - changed else "other_seed"
                  for source, (_, support) in zip(seed_sources, cases, strict=True)]
        strata.update(groups)
    def verified(intervals, support):
        return {n for n in support.intersection(intervals) - changed if _complete(intervals[n], len(data[n]))}

    ceilings, reachable = {}, {}
    for name, rows in (pools or {}).items():
        hits = [verified(row[0], s) for row, (_, s) in zip(rows, cases, strict=True)]
        reachable[name] = hits
        ceilings[name] = dict(all_complete=sum(h == s for h, (_, s) in zip(hits, cases)),
                              complete=sum(map(len, hits)),
                              disjoint_complete=sum(len(h & z) for h, z in zip(hits, disjoint)))
    stats, successes, disjoint_hits, verified_hits = {}, {}, {}, {}
    # A successful keyword seed elsewhere does not imply that every
    # required source shares words with the question. Exclude altered
    # supports from this diagnostic only, never from the main scores.
    gap = np.array([bool(zero) and not (support & changed)
                    for zero, (_, support) in zip(disjoint, cases, strict=True)], dtype=bool)
    gap_results = {}
    for arm, rows in results.items():
        counts, full = Counter(), []
        missing_only = 0
        for i, ((intervals, size, calls), (_, support), zero) in enumerate(zip(rows, cases, disjoint, strict=True)):
            touched = support.intersection(intervals)
            complete = verified(intervals, support)
            full.append(complete == support)
            if gap[i] and support != complete and support - complete <= zero:
                missing_only += 1
            if pools is not None:
                outside = complete - reachable["entire_order"][i]
                counts.update(beyond_order=len(outside), disjoint_beyond_order=len(outside & zero),
                              sets_beyond_order=int(full[-1] and bool(outside)),
                              sets_beyond_64=int(full[-1] and bool(complete - reachable["first64"][i])))
            if seed_sources is not None:
                counts[groups[i] + "_all_complete"] += int(full[-1])
                if arm.endswith("_reserved") or arm in ("two_pass", "oracle_expanded"):
                    disjoint_hits.setdefault(arm, []).append(complete & zero)
                    if arm in ("read_matched_reserved", "read_off_reserved", "read_foreign_reserved"):
                        verified_hits.setdefault(arm, []).append(complete)
            if first_hops is not None:
                first = first_hops[i]
                remaining = support - {first}
                if first not in support or not remaining:
                    raise ValueError("expected an annotated first hop and another support")
                counts.update(first_complete=int(first in complete),
                              remaining_complete=int(remaining <= complete),
                              remaining_disjoint_complete=len(complete & zero & remaining))
            counts.update(opens=calls, bytes=size, abstentions=int(not calls),
                          all_touched=int(touched == support), all_complete=int(complete == support),
                          any_complete=int(bool(complete)), complete=len(complete),
                          disjoint_complete=len(complete & zero))
        stats[arm] = dict(counts)
        successes[arm] = np.array(full)
        gap_results[arm] = dict(complete=int((successes[arm] & gap).sum()),
                                missing_only_disjoint=missing_only)
    for arm, full in successes.items():
        joint_refs = (arm.removeprefix("joint_"), arm.replace("matched", "off"),
                      arm.replace("matched", "foreign")) if arm.startswith("joint_") else ()
        for ref in (*joint_refs, *_follow_refs(arm), "phrase_reserved", "bm25", "local", "local_linked", "paired", "two_pass", "atlas",
                    "off", "off_two_pass", "matched", "foreign", "foreign_two_pass", "oracle_fixed",
                    "oracle_expanded", "seed_bm25", "seed_off", "seed_foreign", "seed_matched",
                    "read_bm25", "read_off", "read_foreign",
                    "seed_bm25_reserved", "seed_off_reserved", "seed_foreign_reserved", "seed_matched_reserved",
                    "read_bm25_reserved", "read_off_reserved", "read_foreign_reserved",
                    "trained_off", "trained_off_two_pass", "seed_trained_off", "read_trained_off",
                    "seed_trained_off_reserved", "read_trained_off_reserved"):
            if ref not in successes:
                continue
            base = successes[ref]
            stats[arm][ref + "_wins_losses"] = [int((full & ~base).sum()), int((base & ~full).sum())]
    extra = {} if first_hops is None else dict(remaining_disjoint=sum(
        len(zero - {first}) for zero, first in zip(disjoint, first_hops, strict=True)))
    if "two_pass" in successes and first_hops is None:
        blind = successes["two_pass"]
        for arm, full in successes.items():
            gap_results[arm].update(wins=int((gap & full & ~blind).sum()),
                                    losses=int((gap & blind & ~full).sum()))
        extra["disjoint_questions"] = dict(
            questions=int(gap.sum()), changed_excluded=sum(bool(s & changed) for _, s in cases),
            with_bm25_read=(sum(bool(in_gap and row[2]) for in_gap, row in zip(gap, results["bm25"], strict=True))
                            if "bm25" in results else None),
            arms=gap_results)
    if "matched_pause" in successes:
        # Intersect outcomes on each question. A feedback gain in both
        # slot-on and slot-off may simply be better generic query encoding.
        pairs = {}
        for before, after in (("", ""), ("", "_two_pass"), ("read_", ""), ("read_", "_reserved"),
                              ("adaptive_", ""), ("shared_", "")):
            key = before + "matched" + after
            if key not in successes:
                continue
            counts = {}
            for arm in ("matched", "off", "foreign"):
                pause = before + arm + "_pause" + after
                if pause not in successes:
                    continue
                active, paused = successes[before + arm + after], successes[pause]
                counts[arm] = dict(wins=int((active & ~paused).sum()), losses=int((paused & ~active).sum()))
            matched = successes[key]
            paused = successes[before + "matched_pause" + after]
            controls = [successes[before + arm + suffix + after] for arm in ("off", "foreign", "trained_off")
                        for suffix in ("", "_pause") if before + arm + suffix + after in successes]
            neither = ~np.logical_or.reduce(controls)
            pairs[key] = dict(feedback_vs_pause=counts,
                              feedback_only=int((matched & ~paused & neither).sum()),
                              pause_only=int((paused & ~matched & neither).sum()))
        extra["pause_comparison"] = pairs
    if seed_sources is not None:
        extra["seed_counts"] = dict(strata)
        if first_hops is None:
            exclusive = _exclusive_reads(results, successes, cases, data)
            if exclusive:
                extra["exclusive_reads"] = exclusive
        extra["reserved_by_seed"] = _seed_comparisons(groups, successes, disjoint_hits, disjoint)
        joint = _state_specific_follow(groups, successes, verified_hits)
        if joint:
            extra["state_specific_follow"] = joint
    if pools is not None:
        extra["selection_ceilings"] = ceilings
    return dict(questions=len(cases), supports=sum(len(s) for _, s in cases), **extra,
                changed_supports=sum(len(s & changed) for _, s in cases),
                disjoint=sum(map(len, disjoint)), arms=stats)


def _first_hop_rows(index, question, first, blind):
    """Offline oracle. Spend one open on the best BM25 span of the first support.

    Compare replacing one read in the blind list with rerunning the same
    expansion from the promoted seed. Never expose later support labels.
    """
    scores = index._scores(question, "bm25")
    choices = np.flatnonzero(index.sources == first)
    if not len(choices):
        raise ValueError("missing first support in index")
    seed = index.pointers[choices[scores[choices].argmax()]]
    direct = [index.pointers[i] for i in np.argsort(-scores, kind="stable") if scores[i] > 0]
    fixed = index.shortlist(None, 16384, None, False, ranked=(seed, *blind), max_opens=16)
    expanded = index.shortlist(question, 16384, "two_pass", False, ranked=(seed, *direct), max_opens=16)
    return fixed, expanded


def _measure_load(session, load):
    """Time one resident compilation. Keep only scalar costs after the call."""
    import torch

    def sync():
        device = torch.device(session._reader.device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    sync()
    start = perf_counter()
    version = load()
    sync()
    elapsed = (perf_counter() - start) * 1000
    world = session._worlds.head().payload
    if world is None or world.version != version:
        raise RuntimeError("corpus retired during measured compilation")
    index = world.binding.value_index if world.binding is not None else None
    return version, dict(world.cost._asdict(), wall_ms=elapsed, corpus_tokens=world.corpus_tokens,
                         writer_passes=world.writes,
                         resident_prefix_bytes=sum(t.nbytes for t in world.bank[:2]) if world.bank else 0,
                         value_index_bytes=index.rows.nbytes + index.center.nbytes if index else 0)


def _refractory_pair(session, version, question, gamma, initial, ordinary, paths, index, seed,
                     costs, results, record_reserved, baseline):
    """Replay each strategy independently. Reject any first-pass drift."""
    fork = costs["loads"]["target"]["resident_prefix_bytes"]

    def charge(meter, start, row):
        meter.update(calls=1, wall_ms=(perf_counter() - start) * 1000, abstentions=int(not row),
                     prefix_fork_bytes=fork)

    for name in ("uniform", "weighted"):
        label = "read_" + name
        first = costs["ranks"].setdefault(name, Counter())
        second = costs["ranks"].setdefault(label, Counter(calls=0))
        start = perf_counter()
        hits, again = session._rank_with_followup(question, version, gamma, 16, name == "weighted", first, second)
        charge(first, start, hits)
        if tuple(hits) != initial:
            raise RuntimeError("refractory capture changed initial ranking")

        def follow_rank(prompt):
            start = perf_counter()
            row = again(prompt)
            charge(second, start, row)
            return row

        captured = []
        results.setdefault(label, []).append(
            _follow(paths, index, seed, question, follow_rank, condition=True, capture=captured))
        if gamma == 0 and captured != ordinary:
            raise RuntimeError("zero bias changed follow-up ranking")
        record_reserved(label + "_reserved", baseline, captured)


def run(path, panel=0, title_last=False, *, session=None, foreign=False, oracle=False, follow=False, reach=False,
        trained_off=None, development=False, step_diagnostics=False, refractory_gamma=None, include_pause=False,
        prefix_diagnostics=False, latent_follow=False, phrase_graph=False, short_budget_replay=False,
        joint_values=False):
    """Optionally pass a dedicated, admitted NativeSession without prefix reuse.

    Its corpus is replaced once and invalidated on exit. Each question gets
    two private rankings, holding the value index and any exact prefix fixed.
    Score each ranking directly and after two-pass expansion. No decoding,
    no hidden fallback on empty rankings. With foreign=True, a third ranking
    substitutes recurrent slots from equal-length training text. Only the
    target index can return pointers. The control excludes exact paragraph
    duplicates, though entities and near-duplicates may overlap. Supplying a
    session runs the donor. follow=True adds one conditioned query per arm
    after the same verified BM25 open (annotated first hop with oracle=True),
    compared with the original ranking after charging the same seed. No
    initial hit means all pure follow arms abstain. Reserved-tail diagnostics
    reuse those same ranks (no extra reader calls), protect the first twelve
    baseline opens and cap at the baseline's actual open and byte spend.
    In reserved_by_seed, wins and losses count whole questions against
    each reference. Gained, lost and retained count individual verified
    supports sharing no terms with the question. Seed groups use source
    membership only after replay and are unavailable for online decisions.
    They explicitly retain baseline candidates on abstention. reach=True
    grades verified discoveries beyond two_pass after all searches. Its
    label-assisted ceilings are diagnostics only. two_pass_tail_headroom
    always uses the blind row, even with oracle=True. Protected and at_risk
    partition blind successes. needs_N subdivides repairable misses by the
    required number of tail pointers including any to retain. The subset
    repairable_beyond_order requires introducing evidence absent from the
    entire blind candidate order. With follow and reach together, blind
    replay also reports proposal_drift by first source. These are candidate
    counts before selection except verified_rescue, which requires actual
    complete reads. No extra ranking or opening. The CLI remains donor-free.

    For a separate trained reader baseline pass trained_off=fit.control
    from MatchedWorldFit.recurrent_step on the same donor. This adds one
    ranking per prompt on the identical target table without memory slots.
    The existing off arm and three-way state_specific_follow stay unchanged.
    Blind follow also reports exclusive_reads across two_pass and all
    reserved arms present. Compare counts only for identical sets of arms.
    With reach=True and a native reader, step_diagnostics=True reports
    feedback_coverage on repairable blind misses. Each key is a three-bit
    string for first, second and pooled top-16 presence. Only pooled
    candidates drive reads. paired_feedback compares those same questions
    against all available controls, separating split evidence from complete
    lists. Additional scoring time is charged to each rank.
    With blind follow=True, refractory_gamma adds independent uniform and
    gate-weighted attention replays against ordinary matched follow-up.
    Each repeats the first ranking and the verified seed at the same caps.
    Gamma zero requires exact follow-up parity. Step diagnostics still
    describe only the original arms.
    include_pause=True repeats matched, off and any foreign ranking with
    two copies of the last prompt embedding. This holds the donor positions
    and corpus table fixed but skips the learned transition projection.
    pause_comparison counts verified complete evidence on the same questions.
    latent_follow=True (blind development only) reuses each direct ranking.
    adaptive_* conditions on its own first affordable hit. shared_* holds
    that hit fixed to the off arm, including off abstentions. Identical
    seeds within an arm reuse the adaptive receipt and incur no shared
    rank call. Otherwise each nonempty seed costs a separate private rank
    if bytes remain. Both policies charge the seed within 16 opens/16 KiB.
    shared_value and shared_lexical use that same off seed for cross-source
    neighbors. adaptive_value and adaptive_lexical use the matched seed.
    These controls ignore question text after seed selection, exclude all
    spans from the seed source and need no further donor calls. The reader
    can revisit another span of that source. shared_bm25 and adaptive_bm25
    use the same full conditioned prompt and can revisit it too. Compare
    each to its query_only counterpart which charges the very same seed
    and runs BM25 on the question alone to isolate passage conditioning.
    Compare whole policies here,
    use shared_off and shared_foreign for causal memory comparisons.
    prefix_diagnostics=True (development only) scores complete annotated
    evidence in strict prefixes of actual verified read traces, at five
    paired open/byte caps. first_complete compares exact costs when both
    finish. Cheaper means fewer opens or bytes with neither increased.
    Left is the named arm and right its reference. Misses stay separate.
    support_components groups questions linked by shared support IDs.
    Positive/negative count groups by net completions. leave_one_out_net
    gives the range of net question wins after removing one group, or
    null without a second group. This is sensitivity, not a confidence interval.
    It does not rerank at a smaller budget or infer
    that unlabeled passages were irrelevant. No extra reads or forwards.
    short_budget_replay=True separately reruns direct and two-pass selection
    at eight opens / 8192 bytes on blind development. Two-pass reallocates
    seeds to follow-ups; the eight-read prefix of a sixteen-read policy does
    not measure this intervention. Reuse the initial rank for all external
    arms, charge fresh verified opens, and report them separately. This does
    not rerun conditioned readers or the twelve-open phrase reservation.
    joint_values=True with phrase_graph=True scores the same private queries
    against both the original and phrase-linked span vectors. Reuse paired
    rankings for direct, two-pass and reserved reads without another forward.
    Native reader costs count actual ranking calls, including abstentions.
    The original rank feeds direct, two-pass and seed arms. One verified
    follow-up feeds both read arms. Rank wall time includes tokenization and
    materializing the host result. Compilation excludes building the Atlas
    and selecting control documents. Tensor sizes exclude allocator and
    temporary overhead. These timings do not cover end-to-end harness work.
    """
    if type(latent_follow) is not bool or (latent_follow and (session is None or not development or oracle)):
        raise ValueError("latent follow requires a reader and blind source-disjoint development")
    if type(prefix_diagnostics) is not bool or (prefix_diagnostics and (not development or oracle)):
        raise ValueError("prefix diagnostics require blind source-disjoint development")
    if type(short_budget_replay) is not bool or (short_budget_replay and (not development or oracle)):
        raise ValueError("short budget replay requires blind source-disjoint development")
    if type(joint_values) is not bool:
        raise ValueError("expected boolean joint_values")
    if joint_values:
        from atlas.benchmarks.native_session import NativeSession
        if not (phrase_graph and isinstance(session, NativeSession)):
            raise ValueError("joint values require a native session and the phrase graph")
    if type(phrase_graph) is not bool or (phrase_graph and (not development or oracle)):
        raise ValueError("phrase graph requires blind source-disjoint development")
    if foreign and (session is None or session._slot_only_limit is None or session._reuse):
        raise ValueError("foreign control requires a dedicated recurrent session without reuse")
    arms = ["off", "matched"] + (["foreign"] if foreign else [])
    if step_diagnostics or trained_off is not None or refractory_gamma is not None or include_pause:
        from atlas.benchmarks.native_session import NativeSession

    if type(include_pause) is not bool or (include_pause and not isinstance(session, NativeSession)):
        raise ValueError("pause comparison requires a native session")
    if include_pause:
        arms += [arm + "_pause" for arm in arms]
    if refractory_gamma is not None and (
            not follow or oracle or not isinstance(session, NativeSession) or
            type(refractory_gamma) not in (int, float) or not np.isfinite(refractory_gamma) or refractory_gamma < 0):
        raise ValueError("expected finite nonnegative refractory gamma and blind native follow-up")
    if type(step_diagnostics) is not bool or (step_diagnostics and (
            not reach or oracle or not isinstance(session, NativeSession))):
        raise ValueError("step diagnostics require blind reach with a native reader")
    if trained_off is not None:
        if (not isinstance(session, NativeSession) or session._slot_only_limit is None
                or trained_off is session._params.transition or trained_off.training):
            raise ValueError("expected a recurrent session and an independent eval transition")
        arms.append("trained_off")
    first_hops = [] if oracle else None
    options = dict(first_hops=first_hops) if oracle else {}
    if development:
        options.update(development=True, foreign_pool={} if foreign else None)
    proposed = {}
    if follow and reach and not oracle:
        options["seed_distractors"] = []
    data, cases, changed = _panel(path, panel, title_last, **options)
    metadata = {"split": "source_disjoint_development"} if development else {}
    if refractory_gamma is not None:
        metadata["refractory_gamma"] = refractory_gamma
    atlas = Atlas()
    with TemporaryDirectory() as folder, ExitStack() as cleanup:
        paths = {name: Path(folder) / name for name in data}
        for name, f in paths.items():
            f.write_bytes(data[name])
        directory = Path(folder) / "index" if session is not None else None
        atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=directory)
        pointers = atlas.snapshot.pointers
        neighbors = FollowIndex(pointers, data)
        index = NavigationIndex(neighbors)
        if phrase_graph:
            from atlas.benchmarks.native_follow import PhraseGraph
            graph = PhraseGraph(index, data)
            unigram = PhraseGraph(index, data, unigrams=True)
        if not latent_follow:
            del neighbors
        shuffled = np.random.default_rng(42).permutation(index.dest)
        if session is not None:
            from atlas.benchmarks.native_session import NativeSession

            cleanup.callback(session.invalidate)
            measured = isinstance(session, NativeSession)
            if measured:
                costs = metadata["reader_cost"] = {"loads": {}, "ranks": {}}
            if foreign:
                if not measured:
                    raise ValueError("foreign controls require a NativeSession")
                pool = options.get("foreign_pool", {})
                if not development:
                    for other in range(4):
                        if other != panel:
                            pool.update(_panel(path, other, title_last)[0])
                capacity = session._limit - session._params.seeds.shape[1] if session._pack_documents else None
                documents, metadata["foreign_control"] = _foreign_documents(
                    session._reader, data, pool, session._slot_only_limit, title_last, capacity=capacity)
                control = NativeSession(session._reader, session._gated, session._params,
                                        max_total_tokens=session._limit,
                                        slot_only_max_corpus_tokens=session._slot_only_limit,
                                        pack_documents=session._pack_documents)
                control._device = session._device
                cleanup.callback(control.invalidate)
                _, costs["loads"]["foreign"] = _measure_load(control, lambda: control.load(documents))
                del pool, documents
            def load_target():
                if joint_values:
                    return session.load_atlas(atlas, directory, data, enable_ranking=True, enable_joint=True)
                return session.load_atlas(atlas, directory, data, enable_ranking=True)

            if measured:
                version, costs["loads"]["target"] = _measure_load(session, load_target)
            else:
                version = load_target()
        results = {}
        short_results = {}
        feedback = {}
        comparisons = {}
        reserved_counts = {}

        def record_reserved(label, baseline, ranked):
            row = _reserved_follow_row(index, baseline, ranked)
            if "seed_distractors" in options:
                proposed.setdefault(label, []).append(set(ranked))
            old, new = set(baseline), set(row)
            counts = reserved_counts.setdefault(label, Counter())
            counts.update(questions=1, eligible=int(len(baseline) > 12),
                          proposed=int(bool(ranked)), changed=int(tuple(baseline) != row),
                          added_pointers=len(new - old), dropped_pointers=len(old - new))
            results.setdefault(label, []).append(_read(paths, row))

        blind_rows = []
        seed_sources = [] if follow else None
        for case, (q, _) in enumerate(cases):
            paired = index.shortlist(q, 16384, "paired", False, max_opens=16)
            results.setdefault("paired", []).append(_read(paths, paired))
            two_pass = index.shortlist(q, 16384, "two_pass", False, max_opens=16)
            if reach:
                blind_rows.append(two_pass)
            results.setdefault("two_pass", []).append(_read(paths, two_pass))
            if phrase_graph:
                record_reserved("phrase_reserved", two_pass, graph.rank(q))
                record_reserved("unigram_reserved", two_pass, unigram.rank(q))
                record_reserved("shuffled_phrase_reserved", two_pass, graph.rank(q, shuffled=True))
            if oracle:
                fixed, expanded = _first_hop_rows(index, q, first_hops[case], two_pass)
                results.setdefault("oracle_fixed", []).append(_read(paths, fixed))
                results.setdefault("oracle_expanded", []).append(_read(paths, expanded))
            if follow:
                seed = fixed[0] if oracle else next(iter(_lexical(index, q)), None)
                seed_sources.append(seed.source_id if seed is not None else None)
                reserve_base = expanded if oracle else two_pass
                for label, condition in (("seed_bm25", False), ("read_bm25", True)):
                    captured = []
                    results.setdefault(label, []).append(
                        _follow(paths, index, seed, q, lambda t: _lexical(index, t),
                                condition=condition, capture=captured))
                    record_reserved(label + "_reserved", reserve_base, captured)
            for name in ("novel", "residual", "permuted"):
                order = index._pair_order(q, 16, control=name)
                row = index.shortlist(None, 16384, None, False, max_opens=16,
                                      ranked=(index.pointers[i] for i in order))
                results.setdefault(name, []).append(_read(paths, row))
            seeds = atlas.orient(q, k=16).pointers
            external = {"atlas": seeds}
            if session is not None:
                common = None
                for arm in arms:
                    def rank(prompt, *, after_read=False, arm=arm, policy=""):
                        if not measured:
                            return session.rank(prompt, version=version, k=16, use_slots=arm == "matched")
                        label = ("read_" if after_read else policy) + arm
                        meter = costs["ranks"].setdefault(label, Counter())
                        start = perf_counter()
                        state = arm.removesuffix("_pause")
                        paired_joint = joint_values and not after_read and not policy
                        ranked = session._rank(prompt, version=version, k=16, use_slots=state in ("matched", "foreign"),
                                               control=control if state == "foreign" else None, cost=meter,
                                               pause=arm.endswith("_pause"),
                                               trained_off=trained_off if arm == "trained_off" else None,
                                               details=step_diagnostics or paired_joint, step_diagnostics=step_diagnostics,
                                               joint=paired_joint)
                        pointers = ranked["pointers"] if step_diagnostics or paired_joint else ranked
                        if step_diagnostics:
                            first, second = ranked["feedback_step_rankings"]
                            feedback.setdefault(label, {})[case] = (
                                set(first["pointers"]), set(second["pointers"]), set(pointers))
                        meter.update(calls=1, wall_ms=(perf_counter() - start) * 1000,
                                     abstentions=int(not pointers),
                                     prefix_fork_bytes=costs["loads"]["target"]["resident_prefix_bytes"])
                        if paired_joint:
                            other = ranked["joint"]["pointers"]
                            external["joint_" + arm] = other
                            metadata["joint_table_bytes"] = ranked["joint"]["table_bytes"]
                            direct = index.shortlist(None, 16384, None, False, ranked=other, max_opens=16)
                            results.setdefault("joint_" + arm, []).append(_read(paths, direct))
                            record_reserved("direct_" + arm + "_reserved", two_pass, pointers)
                            record_reserved("joint_direct_" + arm + "_reserved", two_pass, other)
                        return pointers

                    ranked = rank(q)
                    if ranked is None:
                        raise RuntimeError("expected a pointer sequence, including for abstentions")
                    external[arm] = tuple(ranked)
                    row = index.shortlist(None, 16384, None, False, ranked=external[arm], max_opens=16)
                    results.setdefault(arm, []).append(_read(paths, row))
                    if latent_follow:
                        if arm == "off":
                            common = row[:1]
                        if common is None:
                            raise RuntimeError("shared latent replay requires the off ranking first")
                        if arm in ("off", "matched"):
                            prefix = "shared_" if arm == "off" else "adaptive_"
                            _seed_controls(paths, index, neighbors, session, version, q, row[:1], prefix, results,
                                           costs if measured else None, arm == "matched" and common == row[:1])
                        adaptive = _latent_read(paths, index, q, row[:1],
                                                lambda text: rank(text, policy="adaptive_"))
                        shared = adaptive if row[:1] == common else _latent_read(
                            paths, index, q, common, lambda text: rank(text, policy="shared_"))
                        results.setdefault("adaptive_" + arm, []).append(adaptive)
                        results.setdefault("shared_" + arm, []).append(shared)
                    if follow:
                        results.setdefault("seed_" + arm, []).append(
                            _follow(paths, index, seed, q, lambda _: external[arm], condition=False))
                        captured = []
                        results.setdefault("read_" + arm, []).append(
                            _follow(paths, index, seed, q, lambda t: rank(t, after_read=True),
                                    condition=True, capture=captured))
                        record_reserved("seed_" + arm + "_reserved", reserve_base,
                                        external[arm] if seed is not None else ())
                        record_reserved("read_" + arm + "_reserved", reserve_base, captured)
                        if arm == "matched" and refractory_gamma is not None:
                            _refractory_pair(session, version, q, refractory_gamma, external[arm], captured,
                                             paths, index, seed, costs, results, record_reserved, reserve_base)
                for baseline in arms:
                    if baseline == "matched":
                        continue
                    left, right = external["matched"], external[baseline]
                    counts = comparisons.setdefault("matched_vs_" + baseline, Counter())
                    counts.update(questions=1, both_empty=int(not left and not right),
                                  changed_order_or_set=int(left != right),
                                  changed_set=int(set(left) != set(right)),
                                  changed_first=int(left[:1] != right[:1]),
                                  shared_pointers=len(set(left) & set(right)))
            if short_budget_replay:
                for arm, row in _short_budget_rows(paths, index, q, external).items():
                    short_results.setdefault(arm, []).append(row)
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
        pools = _reach(paths, index, cases) if reach else None
        if reach:
            repairable = {}
            metadata["two_pass_tail_headroom"] = _tail_headroom(
                paths, index, data, cases, changed, blind_rows, pools["entire_order"], repairable=repairable)
            if step_diagnostics:
                metadata["feedback_coverage"] = _feedback_coverage(feedback, repairable)
                metadata["paired_feedback"] = _paired_feedback(feedback, repairable)
            if proposed:
                metadata["proposal_drift"] = _proposal_drift(
                    index, data, cases, changed, seed_sources, options["seed_distractors"],
                    repairable, proposed, results)
    if short_budget_replay:
        metadata["short_budget_replay"] = dict(max_opens=8, max_bytes=8192,
                                               **_grade(short_results, data, cases, changed))
    if prefix_diagnostics:
        metadata["prefix_completion"] = _prefix_completion(results, data, cases, changed)
    if comparisons:
        metadata["raw_ranking_counts"] = comparisons
    if reserved_counts:
        metadata["reserved_rank_counts"] = reserved_counts
        metadata["reserved_baseline"] = "oracle_expanded" if oracle else "two_pass"
    return dict(train_sha256=TRAIN, panel=panel, title_last=title_last, sources=len(data), spans=len(pointers),
                source_bytes=sum(map(len, data.values())), **metadata,
                **_grade(results, data, cases, changed, first_hops, seed_sources, pools))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--panel", type=int, choices=range(4), default=0,
                        help="128 IDs per panel by hash. Paragraphs may overlap.")
    parser.add_argument("--title-last", action="store_true", help="Move paragraph titles to the end.")
    parser.add_argument("--development", action="store_true", help="Use the separate 80-question TRAIN validation set.")
    parser.add_argument("--oracle", action="store_true", help="Charge one annotated first-hop seed per question.")
    parser.add_argument("--follow", action="store_true", help="Condition ranking on one verified passage.")
    parser.add_argument("--reach", action="store_true", help="Measure verified coverage beyond two_pass candidates.")
    parser.add_argument("--prefix-diagnostics", action="store_true", help="Score verified read prefixes (development only).")
    parser.add_argument("--phrase-graph", action="store_true", help="Replay phrase routing and controls on development.")
    parser.add_argument("--short-budget-replay", action="store_true",
                        help="Rerun direct and two-pass selection at eight opens on development.")
    print(json.dumps(run(**vars(parser.parse_args()))))
