"""Closed-form initialization and the local numeric reader shared with joint fitting."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import re

import numpy as np

from ..atlas.learn.wsp import fit_residual_ridge_matrix, fit_within_task_ridge

TERM_DIM = 256
TERM_COUNT = 8
STOP_WORDS = frozenset(
    "about after again also among another before being between both could during each from have here "
    "into itself many more most much only other over same some such than that their them then there "
    "these they this those through under upon used using very were what when where which while "
    "will with within would your able been does made might must near once should since".split()
)
TOKEN = re.compile(r"[a-z0-9][a-z0-9_-]{2,47}", re.ASCII | re.I)


def unit_norm(values):
    values = np.asarray(values, dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite donor or latent state")
    return values / np.maximum(np.linalg.norm(values, axis=-1, keepdims=True), 1e-8)


def neighbors(documents, starts, keys):
    """Keep every occurrence distinct, including equal-text spans in different sources."""
    order = np.lexsort((keys, starts, documents))
    adjacent = np.full((len(order), 2), -1, dtype=np.int64)
    left, right = order[:-1], order[1:]
    same = documents[left] == documents[right]
    adjacent[left[same], 1] = right[same]
    adjacent[right[same], 0] = left[same]
    return adjacent


def contextual_inputs(rows, adjacent):
    mask = adjacent >= 0
    return (rows[np.maximum(adjacent, 0)] * mask[..., None]).sum(axis=1) / np.maximum(
        mask.sum(axis=1, keepdims=True), 1
    ).astype(np.float32)


def terms_for_spans(texts):
    tokens = [
        {match.group().lower() for match in TOKEN.finditer(text)
         if match.group().lower() not in STOP_WORDS}
        for text in texts
    ]
    frequencies = Counter(term for bag in tokens for term in bag)
    return [tuple(sorted(bag, key=lambda term: (frequencies[term], term))[:TERM_COUNT])
            for bag in tokens]


def term_bucket(term):
    return int.from_bytes(sha256(term.encode()).digest()[:4], "little") % TERM_DIM


@dataclass(frozen=True)
class Weights:
    state: np.ndarray
    query: np.ndarray
    rank: np.ndarray
    mean: np.ndarray
    scale: np.ndarray
    term: np.ndarray
    authority: np.ndarray


@dataclass(frozen=True)
class State:
    units: np.ndarray
    related: np.ndarray
    keys: np.ndarray


def encode(context, weights):
    return unit_norm(context @ weights.state)


def rank_features(q, projected, units, related):
    return np.stack((related @ q, related @ projected, units @ projected), axis=-1)


def score(query, state, weights):
    projected = unit_norm(query @ weights.query)
    features = rank_features(query, projected, state.units, state.related)
    extra = ((features - weights.mean) / weights.scale) @ weights.rank
    return state.units @ query + 0.15 * np.tanh(extra)


def search_terms(query, state, weights, registry, order, cap=8):
    """Read exact corpus spellings attached to selected source occurrences."""
    projected = unit_norm(query @ weights.query)
    result = {}
    for rank, row in enumerate(order):
        term_logits = (projected + state.units[row] + state.related[row]) @ weights.term
        for term in registry[row]:
            priority = (float(term_logits[term_bucket(term)]) + 1 / (rank + 1), -rank)
            if term not in result or priority > result[term]:
                result[term] = priority
    return sorted(result, key=lambda term: (-result[term][0], -result[term][1], term))[:cap]


def fit_wsp(units, documents, adjacent, keys, registry):
    """Fit donor-space maps with no optimizer state or task/teacher supervision."""
    context = contextual_inputs(units, adjacent)
    anchors = np.flatnonzero((adjacent >= 0).any(axis=1))
    if len(anchors) < 16 or len(np.unique(documents)) < 2:
        raise ValueError("Masked fitting requires sufficient distinct source documents")
    anchors = anchors[np.argsort(keys[anchors])[:4096]]
    prior = fit_residual_ridge_matrix(context[anchors], units[anchors], lam=64)
    projector = fit_residual_ridge_matrix(units[anchors], unit_norm(context[anchors]), lam=64)
    relation = unit_norm(context @ prior)

    # Blockwise exact donor similarity. Contrast with same-topic rows from other documents.
    rows, labels, weight = [], [], []
    for block in np.array_split(anchors, max(1, (len(anchors) + 127) // 128)):
        similarity = units[block] @ units.T
        similarity[documents[block, None] == documents] = -np.inf
        other = similarity.argmax(axis=1)
        for anchor, negative in zip(block, other, strict=True):
            positive = adjacent[anchor][adjacent[anchor] >= 0]
            candidates = np.r_[positive, negative]
            # The candidate context has to exclude the pseudo-query itself during fitting.
            peer = adjacent[candidates].copy()
            peer[peer == anchor] = -1
            eligible = (peer >= 0).any(axis=1)
            if not eligible[-1] or not eligible[:-1].any():
                continue
            local = unit_norm(contextual_inputs(units, peer[eligible]) @ prior)
            projected = unit_norm(units[anchor] @ projector)
            rows.append(rank_features(units[anchor], projected, units[candidates[eligible]], local))
            labels.append(np.r_[np.ones(int(eligible[:-1].sum())), 0])
            weight.append(np.ones(len(rows[-1])))
    if not rows or not np.isfinite(relation).all():
        raise ValueError("No nontrivial masked relevance contrasts")
    rank, mean, scale = fit_within_task_ridge(rows, labels, weight, lam=1.0)
    term_targets = np.zeros((len(anchors), TERM_DIM), dtype=np.float32)
    for i, anchor in enumerate(anchors):
        for term in registry[anchor]:
            term_targets[i, term_bucket(term)] = 1
    x = units[anchors]
    gram = x.T @ x + 8.0 * np.eye(x.shape[1], dtype=np.float32)
    term = np.linalg.solve(gram, x.T @ term_targets)
    return Weights(prior, projector, rank.astype(np.float32), mean.astype(np.float32),
                   scale.astype(np.float32), term, np.zeros((3, 3), dtype=np.float32)), len(rows)
