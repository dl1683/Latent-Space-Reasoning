"""Factor the reference task into subject position, ordinal and pair matching."""
from itertools import combinations
import re

import numpy as np

from atlas.benchmarks.embedding_binding_probe import checked_rows, labels
from atlas.benchmarks.embedding_decision import world_keys
from atlas.benchmarks.embedding_reference import paired_records


def overlap(words, left, right):
    """Positions in the candidate pair that repeat any word from the lead."""
    head = set(words[0])
    return np.array([sum(pos < len(words[i]) and words[i][pos] in head for i in (left, right))
                     for pos in range(32)], dtype=float)


def direction(features, signs, held):
    training = np.arange(8) != held
    contrasts = (features[:, training]*signs[:, training, :, None]).mean(axis=(0, 2))
    lengths = np.linalg.norm(contrasts, axis=1, keepdims=True)
    return np.divide(contrasts, lengths, out=np.zeros_like(contrasts), where=lengths > 1e-12).mean(0)


def choose_pair(rows, order):
    return max(combinations(order, 2), key=lambda ab: rows[ab[0]] @ rows[ab[1]])


def audit(capture):
    """Use known roles only in training and the explicitly supplied-pair comparison."""
    x = checked_rows(capture)
    labels_direct = labels("direct")
    labels_tail = labels("indirect")
    texts = {}
    for s, i, k in np.ndindex(2, 8, 4):
        records = paired_records(i, k//2, k%2, swapped=s)
        texts[s, i, k] = [re.findall(r"\w+", r.lower()) for r in records]
    vocab = sorted({t for docs in texts.values() for words in docs for t in words})
    bow = np.zeros((*x.shape[:-1], len(vocab)))
    pos = np.zeros((*x.shape[:3], 32))
    for key, words in texts.items():
        bow[key] = [[int(t in doc) for t in vocab] for doc in words]
        pos[key] = overlap(words, 1, 2)
    for i in range(8):
        # Stable opaque ID ordering prevents using writer offsets as candidate roles.
        order = sorted(range(1, 5), key=world_keys(i).__getitem__)
        where = direction(pos, labels_direct["subject"], i)
        count = direction(pos.sum(-1, keepdims=True), labels_direct["subject"], i)
        for mode in ("native", "hybrid", "lexical", "lexical_pair", "shifted", "count"):
            bank = x if mode in ("native", "hybrid", "lexical_pair") else bow
            ordinal = direction(bank[..., 1, :] - bank[..., 2, :], labels_direct["ordinal"], i)
            pooled = direction(bank[..., 1, :] + bank[..., 2, :], labels_direct["subject"], i)
            for known in (True, False):
                hits = np.zeros((2, 4, 5), dtype=bool)
                for s, k in np.ndindex(2, 4):
                    key = (s, i, k)
                    rows = bank[key]
                    nomination = bow[key] if mode == "lexical_pair" else rows
                    a, b = (1, 2) if known else choose_pair(nomination, order)
                    c, d = [j for j in order if j not in (a, b)]
                    if mode == "native":
                        subject = (rows[a]+rows[b]) @ pooled
                    else:
                        features = overlap(texts[key], a, b)
                        if mode == "shifted":
                            features = np.r_[0., features[:-1]]
                        subject = features.sum()*count[0] if mode == "count" else features @ where
                    first = (rows[a]-rows[b]) @ ordinal
                    match = (rows[a]-rows[b]) @ (rows[c]-rows[d])
                    lead = a if subject*first > 0 else b
                    tail = c if subject*first*match > 0 else d
                    expected = 1 if labels_direct["binding"][key] > 0 else 2
                    final = 3 if labels_tail["binding"][key] > 0 else 4
                    valid = abs(subject) > 1e-12 and abs(first) > 1e-12
                    hits[s, k] = (set((a, b)) == {1, 2}, subject*labels_direct["subject"][key] > 1e-12,
                                  valid and lead == expected, valid and abs(match) > 1e-12 and lead == expected
                                  and tail == final, abs(subject) <= 1e-12)
                path = hits[..., 3]
                yield dict(world=i, mode=mode, supplied=int(known), pair=int(hits[..., 0].sum()),
                           subject=int(hits[..., 1].sum()), direct=int(hits[..., 2].sum()),
                           path=int(path.sum()), both=int(path.all(axis=0).sum()),
                           all_eight=int(path.all()), ties=int(hits[..., 4].sum()))
