"""Public cross-file diagnostic, python -m atlas.benchmarks.native_code_navigation.

Use the first docstring line as a known entry point. Find a call and the
definition of its imported helper within eight verified opens. Static labels
only (no runtime resolution). Queries overlap source text, cases share helpers,
and this is exploratory development data, not an independent quality gate.
AST is only for grading and case selection. No donor, trained reader or sealed
data. Dense Gram matrix is for this fixed corpus only.
"""
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from scipy import sparse

from atlas.benchmarks.verified_opens import OpenLedger
from atlas.chunk import tokenize_generic
from atlas.engine import Atlas

REV = "950f50fc6ee0b79f4de7dcae9d9a36893556601a"


def _public_files():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=Path(__file__).resolve().parents[2])

    paths = git("ls-tree", "-r", "--name-only", REV, "atlas").decode().splitlines()
    return {f: git("show", REV + ":" + f) for f in paths if f.endswith(".py")
            and (f.count("/") == 1 or f.startswith("atlas/benchmarks/native_"))}


def _cases(data):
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
            if not isinstance(fn, ast.FunctionDef) or not ast.get_docstring(fn):
                continue
            query = ast.get_docstring(fn).splitlines()[0]
            calls = {}
            for call in ast.walk(fn):
                if isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id in imports:
                    calls.setdefault(imports[call.func.id], call.func)
            if len(calls) != 1 or len(query.split()) < 5:
                continue
            key, symbol = next(iter(calls.items()))
            if key[1].lower() not in query.lower():
                yield query, span(f, symbol, symbol.id), exports[key]


def run(directory):
    data = _public_files()
    paths = {f: directory / f for f in data}
    for f, path in paths.items():
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(data[f])
    atlas = Atlas()
    atlas.maintain(add_or_edit_sources=list(data.items()))
    pointers = list(atlas.snapshot.pointers)
    index = {p.unit_id: i for i, p in enumerate(pointers)}
    sources = np.array([p.source_id for p in pointers])
    vocab, rows, cols, counts = {}, [], [], []
    for i, p in enumerate(pointers):
        chunk = data[p.source_id][p.byte_start:p.byte_end]
        if hashlib.sha256(chunk).hexdigest() != p.sha256:
            raise ValueError("source span mismatch")
        for word, count in Counter(tokenize_generic(chunk.decode())).items():
            rows.append(i)
            cols.append(vocab.setdefault(word, len(vocab)))
            counts.append(float(count))
    n = len(pointers)
    x = sparse.csr_matrix((counts, (rows, cols)), shape=(n, len(vocab)))
    df = x.getnnz(axis=0)
    idf = np.log((n + 1) / (df + .5))
    length = x.sum(axis=1).A1
    bm = x.copy()
    norm = np.repeat(.25 + .75 * length / length.mean(), np.diff(x.indptr))
    bm.data = idf[x.indices] * 2.2 * x.data / (x.data + 1.2 * norm)
    tf = x.copy()
    tf.data = (1 + np.log(x.data)) * idf[x.indices]
    tf = sparse.diags(1 / np.maximum(np.sqrt(tf.multiply(tf).sum(1).A1), 1e-9)) @ tf
    _, u = np.linalg.eigh((tf @ tf.T).toarray())
    basis = u[:, -256:]
    # Sparse bridge via terms occurring in multiple files, downweight broad terms.
    incidence = x.sign()
    files = sparse.csr_matrix((np.ones(n), (np.unique(sources, return_inverse=True)[1], np.arange(n))))
    cross = (files @ incidence).getnnz(axis=0) > 1
    links = (incidence @ sparse.diags(cross * idf**2 / np.maximum(df - 1, 1)) @ incidence.T).toarray()
    links[sources[:, None] == sources[None, :]] = 0
    shuffled = links[:, np.random.default_rng(42).permutation(n)]

    def vector(text):
        v = np.zeros(len(vocab))
        for w in set(tokenize_generic(text)):
            if w in vocab:
                v[vocab[w]] = 1
        return v

    def rank(scores):
        return np.argsort(-scores, kind="stable")

    results = []
    cases = list(_cases(data))
    for q, call, definition in cases:
        words = vector(q)
        first = rank(bm @ words)
        seeded = [index[p.unit_id] for p in atlas.orient(q, k=8).pointers]
        latent = rank(basis @ (basis.T @ (tf @ (idf * words))))
        row = {}
        for arm in ("bm25", "atlas", "rank256", "iter", "iter_other", "atlas_other",
                    "atlas_first_other", "links", "first_link", "shuffled", "rank256_link", "bm25_link",
                    "rank256_other", "rank256_first_other", "rank256_shuffled", "bm25_first_other"):
            ledger = OpenLedger(paths, 8, 8 * 65536)
            opened = {}

            def take(order, k):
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

            if arm in ("bm25", "atlas", "rank256"):
                take({"bm25": first, "atlas": seeded, "rank256": latent}[arm], 8)
            else:
                initial = first if arm.startswith(("iter", "bm25_")) else seeded
                take(latent if arm.startswith("rank256_") else initial, 4)
                single = arm.endswith(("_link", "_first_other")) or arm == "rank256_shuffled"
                anchors = list(opened)[:1 if single else 4]
                if arm == "links" or arm.endswith(("_link", "shuffled")):
                    scores = (shuffled if arm.endswith("shuffled") else links)[anchors].sum(axis=0)
                else:
                    scores = bm @ (vector("\n".join(opened[i] for i in anchors)) * (1 - words))
                    if arm.endswith("other"):
                        scores[np.isin(sources, sources[anchors])] = -np.inf
                take(rank(scores), 8)
            if ledger.verified != 8:
                raise RuntimeError("unequal verified open count")

            def hit(target):
                f, start, end = target
                return any(p.source_id == f and p.byte_start <= start and end <= p.byte_end
                           for p in (pointers[i] for i in opened))

            a, b = hit(call), hit(definition)
            row[arm] = [int(a), int(b), int(a and b), ledger.bytes_read]
        results.append(row)
    def paired(left, right):
        diffs = Counter(r[left][2] - r[right][2] for r in results)
        return {"wins": diffs[1], "losses": diffs[-1], "ties": diffs[0]}

    return dict(revision=REV, spans=n, cases=len(results), definitions=len({d for _, _, d in cases}),
                rank256_first_other_vs={arm: paired("rank256_first_other", arm)
                                        for arm in ("bm25_first_other", "atlas_first_other", "rank256")},
                first_link_vs={arm: paired("first_link", arm) for arm in ("atlas", "atlas_other", "rank256_link")},
                rank256_link_vs={arm: paired("rank256_link", arm) for arm in
                                 ("rank256", "bm25_link", "rank256_other", "rank256_first_other", "rank256_shuffled")},
                columns=["call", "definition", "both", "bytes"],
                totals={arm: np.sum([r[arm] for r in results], axis=0).tolist() for arm in results[0]})


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp:
        print(json.dumps(run(Path(temp)), indent=2))
