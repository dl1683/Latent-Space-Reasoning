"""Whole-file development banks for blind call and definition navigation.

The file list comes from tokenizing module/test pairs at REV before AST
labeling. Include every combination of two pairs fitting 2900 framed
tokens. No filenames are added to model inputs. Repeated files make
these dependent probes. Questions paraphrase the first test's name.

Selection before labeling: scan atlas/*.py and atlas/benchmarks/*.py
with matching test_<stem>.py at the public revision, under an 18000-byte
combined source cap. Split into the original contiguous Atlas spans.
35 pairs fit individually with the pinned 8B tokenizer and exact chat
framing. Control tokens fail closed. TASKS lists the 19 that also fit
beside another pair. No labels, filenames or added headings in ranking.
Original docstrings and import names remain visible.

    selected = list(banks(tokenizer))
    runs = [replay(data, names) for data, names, _ in selected]
    for (data, names, _), run in zip(selected, runs, strict=True):
        for name in names:
            edges = targets(data, name)
            if edges:
                print(name, {k: grade(trace, edges) for k, trace in run[name].items()})

CPU controls on all 23 banks (59605 total framed tokens). Of 46 placements,
the region_reads class and facet_pilot module-qualified calls fall outside
the direct named function rule (three placements, two tasks). Score the
remaining 43 placements and average within each of 17 distinct tasks
before averaging across tasks. One task (map_checkpoint) occurs 18 times
and supplies 17 of the 23 correct test-name + symbol results. Never treat
placements as independent samples. Test-name matching and swapped prompts
were added after observing weak keyword results. Development use only.

At 4 opens / 2048 bytes. Caller and definition each require a full
identifier interval. Both requires a matched pair. Macro averages both.

    Control                  Caller   Definition   Both   Macro    Bytes
    BM25                          4           28      0    0.0%    80725
    BM25 + symbols                4           29      1    5.9%    80385
    Test-name trigrams           30            1      0    0.0%    80452
    Test-name + symbols          24           24     23   36.9%    79214
    Swapped question + symbols   15            9      8    8.2%    79465

At 2 opens / 1024 bytes zero placements were feasible even in hindsight.
At 2 opens / 2048 bytes all 43 were feasible. Test-name + symbols still
got 23 pairs, covering both ends whenever it opened a labeled call.
The useful intervention is finding the caller from the blind question.
Do not give a model the target filename, test name, known call or label.
Use extra(texts, queries) to compare caller rankings while holding the
same verified symbol follow-up fixed. For live code results see
embedding_map_session.md, "Live 8B cross-file code result".
"""
import ast
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import subprocess
import re
from tempfile import TemporaryDirectory

import numpy as np

from atlas.benchmarks.native_facet_framing import frame
from atlas.benchmarks.native_facet_panel import QUERY
from atlas.benchmarks.embedding_sentence_audit import covered
from atlas.benchmarks.verified_opens import OpenLedger, read_ranked
from atlas.engine import Atlas


REV = "502db8139f2a46949fc9e27e9cb7be52973aab57"
TASKS = {
    "adaptive_discovery": (1944, "Which check charges earlier opens but drops proposals left behind after replanning?"),
    "embedding_absence": (2182, "Where is it checked that withholding one fact preserves the other required documents?"),
    "embedding_code_controls": (1958, "Which check keeps equal scores in order when the corpus mean is disabled?"),
    "embedding_edit_probe": (1838, "Where is movement in the candidate list distinguished from stale references after a change?"),
    "embedding_fourth": (1831, "Which check follows a remaining isolated document after two others are connected?"),
    "embedding_link_audit": (2056, "Which check separates the cost ceiling from the number of initial seeds?"),
    "embedding_map_agreement": (1264, "Where are the first two reads kept while unaffordable entries are skipped?"),
    "embedding_map_checkpoint": (694, "Which check evaluates stopping just once and declines when there are no words?"),
    "embedding_neighborhood": (2134, "Which check compares bitwise proximity with the number of differing positions and omits itself?"),
    "embedding_plan_audit": (1380, "Where are groups of evidence checked against the corresponding records of what was opened?"),
    "embedding_query_bridges": (1613, "Which check varies the strength of a connection while holding other values fixed?"),
    "embedding_reference": (2206, "Where do names stay put when the ordering of references changes?"),
    "embedding_region_reads": (1609, "Where does a shared word missing from the question influence later reads after earlier opens are verified?"),
    "embedding_sentence_audit": (2082, "Which check handles a sentence split across several ranges of bytes?"),
    "embedding_shipping": (1793, "Where are alternate public delivery scenarios exercised?"),
    "embedding_tail_ceiling": (1917, "Where is the best possible outcome compared with trying all orders under both limits?"),
    "native_facet_pilot": (2082, "Which check blocks an unexpected corpus before model execution?"),
    "native_qwen_bank": (1992, "Which check tests attention visibility across a block boundary and isolates a later question?"),
    "native_second": (1398, "Where is the first selected document preserved in an actual request?"),
}


def question(name):
    return TASKS[name][1] + " Find a call in that test and its implementation in another file."


def source_pair(name):
    """Load only the two exact public Git blobs for a known task."""
    if name not in TASKS:
        raise ValueError("unknown code task")
    root = Path(__file__).resolve().parents[2]
    return {p: subprocess.check_output(["git", "show", REV + ":" + p], cwd=root)
            for p in ("atlas/benchmarks/" + name + ".py", "atlas/tests/test_" + name + ".py")}


def banks(tokenizer):
    """Read only immutable public Git blobs. No parsing during selection."""
    files = {name: source_pair(name) for name in TASKS}
    for left, right in combinations(TASKS, 2):
        expected = TASKS[left][0] + TASKS[right][0]
        if expected > 2900:
            continue
        data = files[left] | files[right]
        # Order by opaque content digest, independent of module/test roles.
        data = dict(sorted(data.items(), key=lambda item: sha256(item[1]).digest()))
        atlas = Atlas()
        atlas.maintain(add_or_edit_sources=list(data.items()))
        snap = atlas.snapshot
        pointers = [snap.pointers[int(i)] for i in snap.active_ids]
        tokens = 0
        for path, raw in data.items():
            spans = sorted((p.byte_start, p.byte_end) for p in pointers if p.source_id == path)
            cursor = 0
            for a, b in spans:
                if a != cursor or b <= a:
                    raise ValueError("code partition mismatch")
                tokens += len(frame(tokenizer, raw[a:b].decode())[0])
                cursor = b
            if cursor != len(raw):
                raise ValueError("incomplete file")
        if tokens != expected or any(len(frame(tokenizer, question(k), system=QUERY)[0]) > 128
                                     for k in (left, right)):
            raise ValueError("framing changed")
        yield data, (left, right), tokens


def targets(data, name):
    """First top-level test, any direct call to a named import from its sibling.

    Static references only. Require a matching pair of identifier intervals
    including the opening parenthesis and the definition's def keyword.
    """
    caller = "atlas/tests/test_" + name + ".py"
    module = "atlas/benchmarks/" + name + ".py"
    tree = ast.parse(data[caller])
    test = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name.startswith("test_"))
    exports = {n.name: n for n in ast.parse(data[module]).body if isinstance(n, ast.FunctionDef)}
    imports = {a.asname or a.name: a.name for n in tree.body
               if isinstance(n, ast.ImportFrom) and n.module == "atlas.benchmarks." + name
               for a in n.names if a.name in exports}

    def interval(path, node, text):
        raw = data[path]
        start = sum(map(len, raw.splitlines(keepends=True)[:node.lineno-1])) + node.col_offset
        if not raw.startswith(text.encode(), start):
            raise ValueError("incorrect label offset")
        return path, start, start + len(text.encode())

    pairs = []
    for node in ast.walk(test):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in imports:
            key = imports[node.func.id]
            pairs.append((interval(caller, node.func, node.func.id+"("),
                          interval(module, exports[key], "def "+key+"(")))
    return pairs


def grade(trace, pairs):
    """Caller, any definition, and both ends of the *same* edge."""
    if not pairs:
        raise ValueError("no supported direct import")
    reads = defaultdict(list)
    for source, a, b in trace:
        reads[source].append((a, b))
    hits = [(covered(reads[src], a, b), covered(reads[dst], c, d))
            for (src, a, b), (dst, c, d) in pairs]
    return (any(x for x, _ in hits), any(y for _, y in hits), any(x and y for x, y in hits))


def feasible(data, pairs, cap, budget=2048):
    """Hindsight cost of the cheapest complete edge on the disjoint partition."""
    atlas = Atlas()
    atlas.maintain(add_or_edit_sources=list(data.items()))
    snap = atlas.snapshot
    pointers = [snap.pointers[int(i)] for i in snap.active_ids]
    for pair in pairs:
        spans = [(p.source_id, p.byte_start, p.byte_end) for p in pointers
                 if any(p.source_id == src and p.byte_start < b and a < p.byte_end
                        for src, a, b in pair)]
        if len(spans) <= cap and sum(b-a for _, a, b in spans) <= budget and grade(spans, [pair])[2]:
            return True
    return False


def _words(raw):
    return Counter(re.findall(rb"[a-z0-9]+", raw.lower()))


def _rank(texts, query):
    """BM25 over identifier parts. Ties follow the canonical pointer order."""
    rows = [_words(raw) for raw in texts]
    df = Counter(term for row in rows for term in row)
    avg = sum(map(lambda r: sum(r.values()), rows))/len(rows)
    terms = _words(query.encode())
    scores = []
    for row in rows:
        norm = 1.2*(.25 + .75*sum(row.values())/max(avg, 1))
        scores.append(sum(np.log((len(rows)+1)/(df[t]+.5))*2.2*row[t]/(row[t]+norm)
                          for t in terms if t in row))
    return tuple(np.argsort(-np.asarray(scores), kind="stable").tolist())


def test_names(texts, query):
    """Code-aware control. Prioritize test declarations by character trigram overlap."""
    def grams(raw):
        return {word[i:i+3] for word in _words(raw) for i in range(len(word)-2)}

    q = grams(query.encode())
    scores = []
    for raw in texts:
        names = re.findall(rb"\bdef\s+test_(\w+)", raw)
        scores.append(max((len(grams(name) & q)/max(1, len(grams(name) | q))
                           for name in names), default=-1.))
    return tuple(sorted(_rank(texts, query), key=lambda i: -scores[i]))


def follow(pointers, texts, order, ledger, query, *, identifiers):
    """Follow calls only from verified bytes into an indexed definition.

    Symbol routing is an explicit code baseline. No gold entry or AST.
    """
    if sorted(order) != list(range(len(pointers))) or len(texts) != len(pointers):
        raise ValueError("expected a complete ranking")
    if not identifiers:
        # Static rankings need only pointer metadata until an actual verified open.
        pairs = read_ranked(ledger, query, lambda _: (pointers[i] for i in order))
        return tuple((p.source_id, p.byte_start, p.byte_end) for p, _ in pairs)

    definitions = [set(re.findall(rb"\bdef\s+(\w+)\s*\(", x)) for x in texts]
    seen = set()
    calls = set()

    def observe(opened):
        p, raw = opened[-1]
        seen.add(p)
        calls.update(re.findall(rb"\b(\w+)\s*\(", raw))
        calls.difference_update(re.findall(rb"\bdef\s+(\w+)\s*\(", raw))
        return False

    def rank(_):
        while ledger.calls < ledger.max_calls:
            room = ledger.max_bytes - ledger.bytes_read
            options = [i for i in order if pointers[i] not in seen
                       and pointers[i].byte_end-pointers[i].byte_start <= room]
            if not options:
                return
            i = max(options, key=lambda j: len(calls & definitions[j]))
            yield pointers[i]

    pairs = read_ranked(ledger, query, rank, stop=observe)
    if len(pairs) != ledger.calls or ledger.calls != ledger.verified:
        raise RuntimeError("unverified code read")
    return tuple((p.source_id, p.byte_start, p.byte_end) for p, _ in pairs)


def candidates(texts):
    return tuple(i for i, raw in enumerate(texts) if re.search(rb"\bdef\s+test_\w+", raw))


def lead(order, first):
    """Hold all subsequent priorities fixed, including identifier tie breaks."""
    return (first, *(i for i in order if i != first))


def blind_orders(pointers, texts):
    """Choose a file without the query. Use digest order for all later ties."""
    first = {}
    sizes = Counter()
    eligible = set(candidates(texts))
    for i, (pointer, raw) in enumerate(zip(pointers, texts, strict=True)):
        sizes[pointer.source_id] += len(raw)
        if i in eligible:
            first.setdefault(pointer.source_id, i)
    choices = [(sizes[key], i) for key, i in first.items()]
    if len(choices) != 2:
        raise ValueError("expected two files with test declarations")
    order = range(len(texts))
    return {key: lead(order, choice[1]) for key, choice in (
        ("longest", max(choices)), ("shortest", min(choices)),
        ("canonical", choices[0]), ("next", choices[1]))}


def replay(data, names, *, extra=None):
    """Freeze blind reads before extracting labels. extra receives no paths or labels.

    extra(texts, questions) returns one dict of complete span rankings per
    question. The same corpus rows can be reused by both questions.
    """
    with TemporaryDirectory() as directory:
        paths = {}
        for i, (key, raw) in enumerate(data.items()):
            paths[key] = Path(directory)/str(i)
            paths[key].write_bytes(raw)
        atlas = Atlas()
        atlas.maintain(add_or_edit_sources=list(data.items()))
        snap = atlas.snapshot
        pointers = tuple(sorted((snap.pointers[int(i)] for i in snap.active_ids),
                                key=lambda p: (sha256(data[p.source_id]).digest(), p.byte_start)))
        texts = tuple(data[p.source_id][p.byte_start:p.byte_end] for p in pointers)
        queries = tuple(question(n) for n in names)
        blind = blind_orders(pointers, texts)
        rankings = extra(texts, queries) if extra else [{} for _ in queries]
        traces = {}
        if len(queries) != 2:
            raise ValueError("expected a question pair")
        for name, q, wrong, orders in zip(names, queries, reversed(queries), rankings, strict=True):
            traces[name] = {}
            methods = {**orders, **blind, "bm25": _rank(texts, q), "test": test_names(texts, q),
                       "swapped": test_names(texts, wrong)}
            for key, order in methods.items():
                for cap in (2, 4):
                    for symbols in (False, True):
                        ledger = OpenLedger(paths, cap, 2048)
                        traces[name][key, cap, symbols] = follow(
                            pointers, texts, order, ledger, q, identifiers=symbols)
        return traces


def paired_report(selected, runs, arm, reference="test", *, identifiers=True):
    """Grade two opens per question. A (method, symbols) pair overrides the shared flag."""
    by_task = defaultdict(list)
    pairs = []
    for (data, names, _), run in zip(selected, runs, strict=True):
        if len(set(names)) != 2 or set(names) != set(run):
            raise ValueError("expected both questions from this bank")
        hits = []
        for name in names:
            edges = targets(data, name)
            if not edges:
                continue
            row = []
            for method in (arm, reference):
                key, symbols = method if isinstance(method, tuple) else (method, identifiers)
                trace = run[name][key, 2, symbols]
                if (len(trace) > 2 or sum(b-a for _, a, b in trace) > 2048
                        or any(not 0 <= a < b <= len(data[src]) for src, a, b in trace)):
                    raise ValueError("invalid two-open trace")
                row.append(grade(trace, edges)[2])
            by_task[name].append(row[0])
            hits.append(row)
        if len(hits) == 2:
            pairs.append(tuple(map(all, zip(*hits))))
    if not pairs:
        raise ValueError("no eligible question pairs")
    return dict(placements=sum(map(len, by_task.values())), matched=sum(map(sum, by_task.values())),
                tasks=len(by_task), task_mean=float(np.mean([np.mean(v) for v in by_task.values()])),
                banks=len(pairs), solved=sum(a for a, b in pairs),
                reference_solved=sum(b for a, b in pairs),
                wins=sum(a and not b for a, b in pairs), losses=sum(b and not a for a, b in pairs))
