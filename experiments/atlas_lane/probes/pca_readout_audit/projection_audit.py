"""Independent PCA readout audit; not an evaluation or system build.

Run: python projection_audit.py
Requires NumPy, scikit-learn for the local standard-library document diagnostic.
The scoring routine accepts any finite source and query vectors in one coordinate space.
"""
import ast
import json
import sysconfig
from pathlib import Path

import numpy as np


def score_banks(X, Q, rank):
    """Source-only PCA. Q is never used to fit the basis. Rows are pre-normalized."""
    X, Q = np.asarray(X, dtype=np.float64), np.asarray(Q, dtype=np.float64)
    if X.ndim != 2 or Q.ndim != 2 or X.shape[1] != Q.shape[1]:
        raise ValueError('incompatible bank shapes')
    if not np.isfinite(X).all() or not np.isfinite(Q).all():
        raise ValueError('nonfinite input')
    if not 1 <= rank <= min(X.shape[0]-1, X.shape[1]):
        raise ValueError('invalid rank')
    mu = X.mean(axis=0)
    C = X - mu
    _, U = np.linalg.eigh(C.T @ C)
    B = U[:, -rank:]
    Z = C @ B
    # Existing Atlas.route: centering BOTH arguments changes the ordering.
    centered = (Q - mu) @ B @ Z.T
    # Score of the reconstructed source vector against the original query.
    projected = (Q @ B) @ Z.T + (Q @ mu)[:, None]
    dense = Q @ X.T
    expected = Q @ (Z @ B.T + mu).T
    np.testing.assert_allclose(projected, expected, atol=1e-12)
    # Centered -> projected: add one source bias and a query-only constant.
    np.testing.assert_allclose(projected, centered + (Z @ (B.T @ mu))[None, :]
                               + (Q @ mu)[:, None], atol=1e-12)
    return dense, centered, projected


def diagnostic():
    from sklearn.feature_extraction.text import TfidfVectorizer

    # Public CPython module docstrings; not P10 data and not a semantic benchmark.
    docs, names = [], []
    for path in sorted(Path(sysconfig.get_path('stdlib')).glob('*.py')):
        try:
            doc = ast.get_docstring(ast.parse(path.read_text(encoding='utf-8')))
        except (SyntaxError, UnicodeError, OSError):
            continue
        if doc and len(doc.split()) >= 10:
            docs.append(doc)
            names.append(doc.splitlines()[0])
    vec = TfidfVectorizer(max_features=64, stop_words='english', norm='l2')
    X = vec.fit_transform(docs).toarray()
    Q = vec.transform(names).toarray()
    Q = Q[np.linalg.norm(Q, axis=1) > 0]
    assert len(X) > X.shape[1] and len(Q) > 0
    def ranks(S):
        return np.argsort(-S, axis=1, kind='stable')
    out = {'documents': len(X), 'nonzero_first_line_queries': len(Q), 'features': X.shape[1], 'rows': []}
    for r in (16, 32, X.shape[1]):
        D, C, P = score_banks(X, Q, r)
        if r == X.shape[1]:
            np.testing.assert_allclose(D, P, atol=1e-12)
        # Score errors remove query-wise constants (irrelevant to rank).
        center = lambda a: a - a.mean(axis=1, keepdims=True)
        d = ranks(D)
        for label, S in [('centered', C), ('projected', P)]:
            s = ranks(S)
            out['rows'].append({'rank': r, 'mode': label,
                'ranking_score_rmse': float(np.sqrt(np.mean((center(D)-center(S))**2))),
                'top20_dense_score_regret': float(np.mean(np.take_along_axis(D,d[:,:20],axis=1).sum(axis=1)-np.take_along_axis(D,s[:,:20],axis=1).sum(axis=1))),
                'strict_top1_disagreements': int(np.sum(D[np.arange(len(D)),s[:,0]] < D.max(axis=1)-1e-10))})
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    diagnostic()
