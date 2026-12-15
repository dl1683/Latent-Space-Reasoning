"""Public cross-file diagnostic, python -m atlas.benchmarks.native_code_navigation.

Use the first docstring line as a known entry point. Find a call and the
definition of its imported helper within eight verified opens. Static labels
only (no runtime resolution). Queries overlap source text, cases share helpers,
and this is exploratory development data, not an independent quality gate.
Use --mask-docstrings to remove all function docstrings before building the
index or opening evidence. Use --paraphrase to keep the original corpus and
change only query wording. These questions were written from the docstrings
after seeing aggregate results, not independently sampled user questions.
AST is used for the fixture and grading only.
No donor, trained reader or sealed data. Dense Gram matrix is for this fixed
corpus only. Compare rank256_first_other to tfidf_first_other to isolate
projection under identical adaptive search. Storage counts cover the numeric
arrays for the first ranking only, excluding shared IDF, vocabulary, metadata,
second-stage BM25 and the separately evaluated graph.
entry_at_4 counts callers before follow-up. files_at_4 measures source coverage,
not opens. profile pools split words by file, span takes four distinct files
by best trigram match. scoped and size restrict only initial trigram search to
profile and largest files respectively. joint adds the score of the strongest
directional destination to each span before search. placebo shuffles these
destinations. All _multi arms then use identical unrestricted follow-up.
Oracle rows spend one open on the labeled caller span and are diagnostics
only. They cannot be used as blind retrieval results.
--prose tests only this second step on Markdown citations after stripping
the link table. Focused controls additionally get the marked citation's
offset within the opened span. They never receive its destination URL.
"""
import argparse
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np
from scipy import sparse

from atlas.benchmarks.native_follow import _destinations
from atlas.benchmarks.verified_opens import OpenLedger
from atlas.chunk import tokenize_generic
from atlas.engine import Atlas

REV = "950f50fc6ee0b79f4de7dcae9d9a36893556601a"


def _public_files(*, prose=False):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=Path(__file__).resolve().parents[2])

    paths = git("ls-tree", "-r", "--name-only", REV).decode().splitlines()
    if prose:
        return {f: git("show", REV + ":" + f) for f in paths if f.endswith(".md")}
    paths = [f for f in paths if f.startswith("atlas/")]
    return {f: git("show", REV + ":" + f) for f in paths if f.endswith(".py")
            and (f.count("/") == 1 or f.startswith("atlas/benchmarks/native_"))}


def _citations(data):
    """Grade first citation per distinct link. Do not index the link table."""
    source, target = "LESSONS.md", "experiments/EXPERIMENTS.md"
    refs = list(re.finditer(rb"^\[([^\]]+)\]: experiments/EXPERIMENTS\.md#(\S+)", data[source], re.M))
    headings = {}
    for match in re.finditer(rb"^## (.+)$", data[target], re.M):
        slug = re.sub(r"[^\w -]", "", match[1].decode().casefold()).replace(" ", "-")
        if slug in headings:
            raise ValueError("ambiguous experiment heading")
        headings[slug] = (target, *match.span(1))
    body = data[source][:refs[0].start()]
    cases = []
    for ref in refs:
        tag = b"[" + ref[1] + b"]"
        start = body.index(tag)
        cases.append(("", (source, start, start + len(tag)), headings[ref[2].decode()]))
    if len({d for _, _, d in cases}) != 17:
        raise ValueError("unexpected citation coverage")
    corpus = {**data, source: body}
    # Other documents can independently repeat a citation URL. Remove those
    # slugs as well, preserving every marked byte offset.
    for ref in refs:
        for path, raw in corpus.items():
            corpus[path] = raw.replace(ref[2], b" " * len(ref[2]))
    for _, call, heading in cases:
        for path, start, end in (call, heading):
            if corpus[path][start:end] != data[path][start:end]:
                raise ValueError("URL masking altered a graded span")
    return corpus, cases


def _cases(data, *, all_calls=False):
    trees = {f: ast.parse(b) for f, b in data.items()}
    lines = {f: b.splitlines(keepends=True) for f, b in data.items()}

    def span(path, node, label):
        start = sum(map(len, lines[path][:node.lineno - 1])) + node.col_offset
        if not data[path].startswith(label.encode(), start):
            raise ValueError("source label offset mismatch")
        return path, start, start + len(label.encode())

    exports = {(f, n.name): span(f, n, "def " + n.name) for f, t in trees.items()
               for n in t.body if isinstance(n, ast.FunctionDef)}
    for f, tree in trees.items():
        imports = {}
        for node in tree.body:
            if isinstance(node, ast.ImportFrom) and node.module:
                src = ("atlas/" if node.level else "") + node.module.replace(".", "/") + ".py"
                for alias in node.names:
                    if (src, alias.name) in exports and src != f:
                        imports[alias.asname or alias.name] = (src, alias.name)
        for fn in ast.walk(tree):
            if not isinstance(fn, ast.FunctionDef) or not (all_calls or ast.get_docstring(fn)):
                continue
            query = "" if all_calls else ast.get_docstring(fn).splitlines()[0]
            calls = {}
            for call in ast.walk(fn):
                if isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id in imports:
                    calls.setdefault(imports[call.func.id], call.func)
            if all_calls:
                for key, symbol in calls.items():
                    yield query, span(f, symbol, symbol.id), exports[key]
                continue
            if len(calls) != 1 or len(query.split()) < 5:
                continue
            key, symbol = next(iter(calls.items()))
            if key[1].lower() not in query.lower():
                yield query, span(f, symbol, symbol.id), exports[key]


def _mask_docstrings(raw):
    """Replace complete function docstring expressions without moving any byte labels."""
    result = bytearray(raw)
    offsets = np.cumsum([0, *map(len, raw.splitlines(keepends=True))])
    for fn in ast.walk(ast.parse(raw)):
        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) and ast.get_docstring(fn) is not None:
            node = fn.body[0]
            start = offsets[node.lineno - 1] + node.col_offset
            end = offsets[node.end_lineno - 1] + node.end_col_offset
            result[start:end] = bytes(c if c in (10, 13) else 32 for c in raw[start:end])
    return bytes(result)


def _paraphrase(cases):
    digest = hashlib.sha256(json.dumps(cases, ensure_ascii=False).encode()).hexdigest()
    if digest != "9188851e2d3304e79aaf4e1485997a49e298f8777543be67c3a49178274d12fb":
        raise ValueError("source cases or label order changed")
    queries = Path(__file__).with_name("native_code_questions.txt").read_text(encoding="utf-8").splitlines()
    if len(set(queries)) != len(cases) or any(not q.strip() for q in queries):
        raise ValueError("expected one distinct question per original case")
    return [(q, call, definition) for q, (_, call, definition) in zip(queries, cases, strict=True)]


def _features(x, vocab, *, grams):
    """Build a sparse entry representation from the scrubbed vocabulary."""
    def parts(word):
        for part in word.casefold().split("_"):
            if not part:
                continue
            if grams:
                padded = "^" + part + "$"
                yield from (padded[i:i + 3] for i in range(len(part)))
            else:
                yield part

    features, rows, cols = {}, [], []
    for word, j in vocab.items():
        for item in parts(word):
            rows.append(j)
            cols.append(features.setdefault(item, len(features)))
    transform = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)),
                                  shape=(len(vocab), len(features)))
    counts = x @ transform
    weights = np.log((x.shape[0] + 1) / (counts.getnnz(axis=0) + .5))
    counts.data = (1 + np.log(counts.data)) * weights[counts.indices]
    lengths = np.sqrt(counts.multiply(counts).sum(1).A1)
    matrix = sparse.diags(1 / np.maximum(lengths, 1e-9)) @ counts

    def score(query):
        q = np.zeros(len(features))
        for word in tokenize_generic(query):
            for item in parts(word):
                if item in features:
                    q[features[item]] = 1
        return matrix @ (q * weights)

    return score


def run(directory, *, mask_docstrings=False, paraphrase=False, prose=False):
    data = _public_files(prose=prose)
    if prose:
        if mask_docstrings or paraphrase:
            raise ValueError("prose mode takes no code query options")
        data, cases = _citations(data)
    else:
        cases = list(_cases(data))
    targets = {d for _, _, d in cases}
    extra = {}
    for _, caller, target in (() if prose else _cases(data, all_calls=True)):
        if target not in targets:
            extra.setdefault(target, caller)
    if paraphrase:
        cases = _paraphrase(cases)
    if mask_docstrings:
        masked = {path: _mask_docstrings(raw) for path, raw in data.items()}
        if any(len(raw) != len(masked[path]) for path, raw in data.items()):
            raise ValueError("masking moved source offsets")
        for _, call, definition in cases:
            for path, start, end in (call, definition):
                if masked[path][start:end] != data[path][start:end]:
                    raise ValueError("masking altered a target")
        data = masked
    normalized = [" ".join(raw.decode().casefold().split()) for raw in data.values()]
    verbatim = sum(any(" ".join(q.casefold().split()) in doc for doc in normalized) for q, _, _ in cases)
    paths = {f: directory / f for f in data}
    for f, path in paths.items():
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(data[f])
    atlas = Atlas()
    atlas.maintain(add_or_edit_sources=list(data.items()))
    pointers = list(atlas.snapshot.pointers)
    index = {p.unit_id: i for i, p in enumerate(pointers)}
    sources = np.array([p.source_id for p in pointers])
    vocab, rows, cols, counts, streams = {}, [], [], [], []
    for i, p in enumerate(pointers):
        chunk = data[p.source_id][p.byte_start:p.byte_end]
        if hashlib.sha256(chunk).hexdigest() != p.sha256:
            raise ValueError("source span mismatch")
        sequence = tokenize_generic(chunk.decode())
        streams.append([vocab.setdefault(w, len(vocab)) for w in sequence])
        for word, count in Counter(sequence).items():
            rows.append(i)
            cols.append(vocab[word])
            counts.append(float(count))
    n = len(pointers)
    x = sparse.csr_matrix((counts, (rows, cols)), shape=(n, len(vocab)))
    df = x.getnnz(axis=0)
    idf = np.log((n + 1) / (df + .5))
    length = x.sum(axis=1).A1
    bm = x.copy()
    norm = np.repeat(.25 + .75 * length / length.mean(), np.diff(x.indptr))
    bm.data = idf[x.indices] * 2.2 * x.data / (x.data + 1.2 * norm)
    if not prose:
        tf = x.copy()
        tf.data = (1 + np.log(x.data)) * idf[x.indices]
        tf = sparse.diags(1 / np.maximum(np.sqrt(tf.multiply(tf).sum(1).A1), 1e-9)) @ tf
        _, u = np.linalg.eigh((tf @ tf.T).toarray())
        # Compile query and span factors before seeing any query. No full-corpus
        # score vector is needed as input to the rank-256 route at serving time.
        basis = u[:, -256:].copy()
        terms = tf.T @ basis
        del u
    # Sparse bridge via terms occurring in multiple files, downweight broad terms.
    incidence = x.sign()
    files = sparse.csr_matrix((np.ones(n), (np.unique(sources, return_inverse=True)[1], np.arange(n))))
    cross = (files @ incidence).getnnz(axis=0) > 1
    links = (incidence @ sparse.diags(cross * idf**2 / np.maximum(df - 1, 1)) @ incidence.T).toarray()
    links[sources[:, None] == sources[None, :]] = 0
    shuffled = links[:, np.random.default_rng(42).permutation(n)]
    routes, top = _destinations(streams, cross, idf, controls=True)
    rng = np.random.default_rng(42)
    routes["permuted"] = _destinations([rng.permutation(s) for s in streams], cross, idf)

    if not prose:
        file_names, file_ids = np.unique(sources, return_inverse=True)
        profile = _features(files @ x, vocab, grams=False)
        grams = _features(x, vocab, grams=True)
        entries = Counter()
        large = np.argsort([-len(data[f]) for f in file_names], kind="stable")[:4]
        groups = {"profile": [], "largest": [], "span": []}

        # Predict one destination per span without consulting any question.
        edges = (incidence @ routes["roles"].T).tocsr()
        edges.sort_indices()
        dest = np.full(n, n)
        for i in range(n):
            row = edges.getrow(i)
            valid = sources[row.indices] != sources[i]
            if valid.any():
                dest[i] = row.indices[valid][np.argmax(row.data[valid])]
        random_dest = np.random.default_rng(42).permutation(dest)

    def vector(text):
        v = np.zeros(len(vocab))
        for w in set(tokenize_generic(text)):
            if w in vocab:
                v[vocab[w]] = 1
        return v

    def rank(scores):
        return np.argsort(-scores, kind="stable")

    def take(ledger, opened, order, k):
        for i in order:
            if i in opened:
                continue
            p = pointers[i]
            raw = ledger.open(p.source_id, p.byte_start, p.byte_end, p.sha256)
            if raw is None:
                raise RuntimeError("unverified span")
            opened[i] = raw.decode()
            if len(opened) == k:
                break

    def contains(i, target):
        f, start, end = target
        p = pointers[i]
        return p.source_id == f and p.byte_start <= start and end <= p.byte_end

    def follow(caller, definition, words, totals, *, marked=None):
        modes = ("other", "all_terms", "links", *routes)
        if marked is not None:
            modes += ("mark_bm25", "mark_roles", "local_bm25", "local_roles")
        for mode in modes:
            ledger = OpenLedger(paths, 8, 8 * 65536)
            opened = {}
            take(ledger, opened, [caller], 1)
            if mode.startswith(("mark_", "local_")):
                raw = opened[caller].encode()
                _, start, end = marked
                base = pointers[caller].byte_start
                left, right = start - base, end - base
                cue = vector(raw[left:right].decode())
                if mode.startswith("local_"):
                    # One extra vote for words inside the selected reference.
                    cue += vector(raw[max(0, left - 96):right + 96].decode(errors="ignore"))
                scores = (bm if mode.endswith("bm25") else routes["roles"]) @ cue
            elif mode in routes:
                scores = routes[mode] @ vector(opened[caller])
            elif mode == "other":
                scores = bm @ (vector(opened[caller]) * (1 - words))
            elif mode == "all_terms":
                scores = bm @ vector(opened[caller])
            else:
                scores = links[caller].copy()
            scores[sources == sources[caller]] = -np.inf
            take(ledger, opened, rank(scores), 8)
            if ledger.verified != 8:
                raise RuntimeError("unequal oracle budget")
            for k in (1, 4, 7):
                totals[f"{mode}_at_{k}"] += int(any(scores[i] > 0 and contains(i, definition)
                                                   for i in list(opened)[1:k + 1]))

    results = []
    unreachable = 0
    oracle = Counter()
    callers = set()
    for q, call, definition in cases:
        caller = next((i for i in range(n) if contains(i, call)), None)
        if caller is None or not any(contains(i, definition) for i in range(n)):
            unreachable += 1
        words = vector(q)
        if prose:
            if caller is not None:
                callers.add(caller)
                follow(caller, definition, words, oracle, marked=call)
            continue
        first = rank(bm @ words)
        seeded = [index[p.unit_id] for p in atlas.orient(q, k=8).pointers]
        weighted = idf * words
        full = rank(tf @ weighted)
        latent = rank(basis @ (terms.T @ weighted))
        direct = {"bm25": first, "atlas": seeded, "rank256": latent, "tfidf": full}
        selected = rank(profile(q))[:4]
        score = grams(q)
        local = rank(score)
        groups["profile"].append(file_names[selected])
        groups["largest"].append(file_names[large])
        groups["span"].append(list(dict.fromkeys(sources[local]))[:4])
        padded = np.append(score, 0)
        direct.update(grams=local, scoped=local[np.isin(file_ids[local], selected)],
                      size=local[np.isin(file_ids[local], large)],
                      joint=rank(score + padded[dest]), placebo=rank(score + padded[random_dest]))
        for name, order in direct.items():
            entries[name] += int(any(contains(i, call) for i in order[:4]))
        row = {}
        for arm in ("bm25", "atlas", "rank256", "iter", "iter_other", "atlas_other",
                    "atlas_first_other", "links", "first_link", "shuffled", "rank256_link", "bm25_link",
                    "rank256_other", "rank256_first_other", "rank256_shuffled", "bm25_first_other",
                    "tfidf", "tfidf_first_other", "tfidf_link", "rank256_roles", "atlas_roles",
                    "bm25_roles", "tfidf_roles", "rank256_permuted", "rank256_drop_top", "rank256_top_only",
                    "rank256_multi", "atlas_multi", "bm25_multi", "tfidf_multi",
                    "scoped_multi", "grams_multi", "size_multi", "joint_multi", "placebo_multi"):
            ledger = OpenLedger(paths, 8, 8 * 65536)
            opened = {}

            if arm in direct:
                take(ledger, opened, direct[arm], 8)
            else:
                initial = direct.get(arm.split("_")[0], first if arm.startswith("iter") else seeded)
                take(ledger, opened, initial, 4)
                single = arm.endswith(("_link", "_first_other")) or arm == "rank256_shuffled"
                anchors = list(opened)[:1 if single else 4]
                mode = arm.partition("_")[2]
                if mode == "multi":
                    # Allocate one follow-up to each of the four entry points.
                    for i in anchors:
                        scores = routes["roles"] @ vector(opened[i])
                        scores[sources == sources[i]] = -np.inf
                        take(ledger, opened, rank(scores), len(opened) + 1)
                elif mode in routes:
                    scores = routes[mode] @ vector(opened[anchors[0]])
                    scores[sources == sources[anchors[0]]] = -np.inf
                elif arm == "links" or arm.endswith(("_link", "shuffled")):
                    scores = (shuffled if arm.endswith("shuffled") else links)[anchors].sum(axis=0)
                else:
                    scores = bm @ (vector("\n".join(opened[i] for i in anchors)) * (1 - words))
                    if arm.endswith("other"):
                        scores[np.isin(sources, sources[anchors])] = -np.inf
                if mode != "multi":
                    take(ledger, opened, rank(scores), 8)
            if ledger.verified != 8:
                raise RuntimeError("unequal verified open count")

            a, b = (any(contains(i, target) for i in opened) for target in (call, definition))
            row[arm] = [int(a), int(b), int(a and b), ledger.bytes_read]
        results.append(row)
        # Labels enter only after every blind arm finishes. No helper name
        # or definition location is supplied to the follow-up scorer.
        if caller is not None:
            follow(caller, definition, words, oracle)

    if prose:
        return dict(revision=REV, sources=len(data), spans=n, citations=len(cases),
                    distinct_start_spans=len(callers), unreachable=unreachable,
                    top_context=list(vocab)[top], oracle_citation_then_heading=dict(oracle))

    # One first observed caller per additional distinct helper. Same codebase,
    # no natural language query and no overlap with the original definitions.
    transfer = Counter()
    for definition, call in extra.items():
        caller = next((i for i in range(n) if contains(i, call)), None)
        if caller is None or not any(contains(i, definition) for i in range(n)):
            raise ValueError("unreachable additional helper")
        follow(caller, definition, vector(""), transfer)

    def coverage(shortlists):
        # Every off-diagonal assignment uses another question's shortlist.
        if any(len(set(group)) != 4 for group in shortlists):
            raise ValueError("expected four distinct files")
        hits = np.array([[(c[0] in group, d[0] in group) for _, c, d in cases]
                         for group in shortlists])
        both = hits.all(axis=2)
        callers = hits[:, :, 0]
        size = sum(map(len, data.values()))

        def mismatched(matrix):
            return float(matrix.sum() - matrix.trace()) / (len(cases) - 1)

        return dict(caller=int(callers.trace()), both=int(both.trace()),
                    mismatched_caller=mismatched(callers), mismatched_both=mismatched(both),
                    mean_byte_fraction=float(np.mean([sum(len(data[f]) for f in group) / size
                                                      for group in shortlists])))

    def paired(left, right):
        diffs = Counter(r[left][2] - r[right][2] for r in results)
        return {"wins": diffs[1], "losses": diffs[-1], "ties": diffs[0]}

    return dict(revision=REV, spans=n, cases=len(results), definitions=len({d for _, _, d in cases}),
                mask_docstrings=mask_docstrings, paraphrase=paraphrase, verbatim_queries=verbatim,
                unreachable=unreachable, entry_at_4=dict(entries),
                files_at_4={name: coverage(rows) for name, rows in groups.items()},
                joint_vs={arm: paired("joint_multi", arm) for arm in
                          ("grams_multi", "placebo_multi", "atlas_multi")},
                oracle_call_then_definition=dict(oracle),
                top_context=list(vocab)[top], extra_definitions=len(extra), extra_oracle=dict(transfer),
                caller_files=len({c[0] for _, c, _ in cases}),
                factor_bytes=basis.nbytes + terms.nbytes,
                tfidf_bytes=tf.data.nbytes + tf.indices.nbytes + tf.indptr.nbytes,
                projection_vs_full={suffix or "direct": paired("rank256" + suffix, "tfidf" + suffix)
                                    for suffix in ("", "_first_other", "_link")},
                rank256_first_other_vs={arm: paired("rank256_first_other", arm)
                                        for arm in ("bm25_first_other", "atlas_first_other", "rank256")},
                first_link_vs={arm: paired("first_link", arm) for arm in ("atlas", "atlas_other", "rank256_link")},
                rank256_link_vs={arm: paired("rank256_link", arm) for arm in
                                 ("rank256", "bm25_link", "rank256_other", "rank256_first_other", "rank256_shuffled")},
                columns=["call", "definition", "both", "bytes"],
                totals={arm: np.sum([r[arm] for r in results], axis=0).tolist() for arm in results[0]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mask-docstrings", action="store_true")
    parser.add_argument("--paraphrase", action="store_true")
    parser.add_argument("--prose", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        print(json.dumps(run(Path(temp), **vars(args)), indent=2))
