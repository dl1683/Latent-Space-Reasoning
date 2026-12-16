"""Private whole-source builder for three artifacts of a fixed 8B bank."""
from time import perf_counter

import numpy as np

from atlas.benchmarks.embedding_mentions import match_mentions, mention_tokens
from atlas.benchmarks.portable_directory import Directory, build_additive
from atlas.benchmarks.portable_phrase_revision import PhraseState
from atlas.benchmarks.portable_pointers import build
from atlas.benchmarks.portable_residual import Refinement, export


class Builder:
    """Host supplies an authenticated manifest and immutable embedding per digest."""

    def __init__(self, keys, bodies, vectors, *, bank_digest, prior=None):
        start = perf_counter()
        keys = tuple(keys)
        if set(bodies) != set(vectors):
            raise ValueError("expected matching changed bytes and vectors")
        self.phrases = PhraseState(keys, bodies, prior=None if prior is None else prior.phrases)
        pointers = build(self.phrases, bank_digest=bank_digest, source_digests=keys)
        phrases_done = perf_counter()
        self.parts = {}
        for key in keys:
            if key not in bodies:
                self.parts[key] = prior.parts[key]
                continue
            title, body = mention_tokens(bodies[key])
            # Share strings only after verifying the independent tokenizations agree.
            tokens = self.phrases._tokens[key]
            if title + body == tokens:
                title, body = tokens[:len(title)], tokens[len(title):]
            self.parts[key] = title, body
        starts = {k: i for i, k in enumerate(keys)}
        links = match_mentions(keys, {k: (i,) for k, i in starts.items()}, starts, self.parts)
        mentions_done = perf_counter()
        if prior is None:
            rows = np.stack([vectors[k] for k in keys])
            directory = build_additive(rows, links, row_keys=keys, bank_digest=bank_digest, fixed=True)
            index = Directory(directory[0], digest=directory[1], bank_digest=bank_digest)
            block = export(index, rows, bank_digest=bank_digest, residual=False)
        else:
            old = prior.phrases.digests
            directory, block = prior.store.revise(
                vectors, links, removed=set(old).difference(keys), prior_keys=old,
                row_keys=keys, bank_digest=bank_digest)
            index = Directory(directory[0], digest=directory[1], bank_digest=bank_digest)
        self.store = Refinement(index, block[0], digest=block[1])
        self.artifacts = directory, block, pointers
        self.seconds = (phrases_done-start, mentions_done-phrases_done, perf_counter()-mentions_done)


def compare(before, after):
    """Time three paired trials on (ordered keys, bodies, vectors, pin) snapshots."""
    old_keys, old_data, old_rows, old_pin = before
    keys, data, rows, pin = after
    prior = Builder(old_keys, old_data, old_rows, bank_digest=old_pin)
    added = set(keys).difference(old_keys)
    delta = ({k: data[k] for k in added}, {k: rows[k] for k in added})
    reference = None
    trials = []
    for incremental in (True, False, False, True, True, False):
        result = (Builder(keys, *delta, bank_digest=pin, prior=prior) if incremental else
                  Builder(keys, data, rows, bank_digest=pin))
        if reference is not None and reference != result.artifacts:
            raise RuntimeError("fixed bank artifacts differ")
        reference = result.artifacts
        trials.append((incremental, *result.seconds, sum(result.seconds)))
        del result
    return trials
