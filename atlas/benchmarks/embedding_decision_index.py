"""Private generation-bound routing index for a harness with a known lead.

Use DecisionIndex.build with a trusted tokenizer and a callback that
returns last-token logits for the requested single-token option IDs.
For more than five spans, supply candidates(pointer, k), for example
a bound embedding ranker's neighbors wrapped with k=k. No question or
answer is needed to compile the table. No model is needed to walk it.
Rebuild on edits. Keep the receipt independently trusted and include
model, tokenizer, prompts and candidate strategy in the runtime digest.
"""
from hashlib import sha256
import re

import numpy as np

from atlas.benchmarks.embedding_decision import requests
from atlas.benchmarks.native_session import _embedding_binding, _embedding_pointers, _ranking_sources
from atlas.benchmarks.verified_opens import read_ranked


def _proof(binding, runtime, blob):
    if not isinstance(runtime, str) or not re.fullmatch("[0-9a-f]{64}", runtime):
        raise ValueError("expected runtime SHA256")
    h = sha256(b"atlas-decision-index-v1\0" + bytes.fromhex(binding.digest) + bytes.fromhex(runtime))
    h.update(blob)
    return h.hexdigest()


class DecisionIndex:
    def __init__(self, binding, pointers, table):
        self._binding = binding
        self.pointers = pointers
        self._positions = {p: i for i, p in enumerate(pointers)}
        self._table = table
        table.flags.writeable = False
        binding.validate()

    @classmethod
    def build(cls, atlas, directory, sources, tokenizer, score, *, max_tokens, candidates=None,
              incoming=False):
        """Score each local neighborhood twice. Empty neighborhoods abstain.

        score receives (two lists of unpadded IDs, tuple of option token IDs)
        and returns a [2, number of options] matrix. A single available
        destination is retained without a model call. Reject long prompts
        before passing them to the callback, with no silent truncation.
        With incoming=True, retain up to four origins per destination
        ranked by the origin's log probability for that destination.
        These probabilities are local to each candidate list. A singleton
        gives no preference evidence and is omitted in incoming mode.
        """
        if type(max_tokens) is not int or max_tokens < 1:
            raise ValueError("expected positive token cap")
        binding, checked, _ = _ranking_sources(atlas, directory, sources, False, False)
        pointers = _embedding_pointers(binding)
        n = len(pointers)
        if n > 5 and candidates is None:
            raise ValueError("supply a candidate index for more than five spans")
        pos = {p: i for i, p in enumerate(pointers)}
        table = np.full((n, 4), n, dtype="<u2" if n <= 65535 else "<u4")
        votes = [[] for _ in pointers] if incoming else None
        letters = [tokenizer(chr(65 + i), add_special_tokens=False)["input_ids"] for i in range(4)]
        if any(len(ids) != 1 for ids in letters) or len({ids[0] for ids in letters}) != 4:
            raise ValueError("expected four distinct single-token options")
        for i, p in enumerate(pointers):
            binding.validate()
            choices = (tuple(q for q in pointers if q.source_id != p.source_id) if candidates is None
                       else tuple(candidates(p, 4)))
            if (len(choices) > 4 or len(set(choices)) != len(choices)
                    or any(q not in pos or q.source_id == p.source_id for q in choices)):
                raise ValueError("expected distinct cross-source candidates in this snapshot")
            if len(choices) < 2:
                if choices and not incoming:
                    table[i, 0] = pos[choices[0]]
                continue
            keys = {f"{pos[q]:010d}": q for q in (p, *choices)}
            records = {k: checked[q.source_id][q.byte_start:q.byte_end].decode() for k, q in keys.items()}
            origin = f"{i:010d}"
            first, second = requests(records, tokenizer, origins=(origin,))
            pair = (first[2], second[2])
            if max(map(len, pair)) > max_tokens:
                raise ValueError("decision prompt exceeds token cap")
            binding.validate()
            logits = np.asarray(score(pair, tuple(t[0] for t in letters[:len(choices)])), dtype=np.float32)
            if logits.shape != (2, len(choices)) or not np.isfinite(logits).all():
                raise ValueError("invalid option logits")
            fused = .5 * logits[0] + .5 * logits[1, ::-1]
            destinations = [pos[keys[k]] for k in first[1]]
            if incoming:
                relative = fused.astype(np.float64) - float(fused.max())
                relative -= np.log(np.exp(relative).sum())
                for j, value in zip(destinations, relative, strict=True):
                    votes[j].append((-float(value), i))
            else:
                table[i, :len(choices)] = [destinations[j] for j in np.argsort(-fused, kind="stable")]
        if incoming:
            for j, edges in enumerate(votes):
                best = sorted(edges)[:4]
                table[j, :len(best)] = [i for _, i in best]
        return cls(binding, pointers, table)

    def plan(self, origin, *, steps=2):
        """Return the lead and up to steps new proposals, without opening any source."""
        self._binding.validate()
        if type(steps) is not int or steps < 0 or origin not in self._positions:
            raise ValueError("expected an active pointer and nonnegative step count")
        picked = {self._positions[origin]: origin}
        i = self._positions[origin]
        for _ in range(steps):
            i = next((int(j) for j in self._table[i] if j < len(self.pointers) and j not in picked), None)
            if i is None:
                break
            picked[i] = self.pointers[i]
        self._binding.validate()
        return tuple(picked.values())

    def read(self, ledger, question, origin, *, steps=2):
        """Use a fresh ledger. Its byte and open limits apply to the lead too."""
        return read_ranked(ledger, question, lambda _: self.plan(origin, steps=steps),
                           validate=self._binding.validate)

    def export(self, *, runtime_sha256):
        self._binding.validate()
        blob = self._table.tobytes()
        proof = _proof(self._binding, runtime_sha256, blob)
        self._binding.validate()
        return blob, proof

    @classmethod
    def restore(cls, atlas, directory, blob, *, receipt, runtime_sha256):
        binding = _embedding_binding(atlas, directory)
        if type(blob) is not bytes or _proof(binding, runtime_sha256, blob) != receipt:
            raise ValueError("decision index does not match trusted receipt")
        pointers = _embedding_pointers(binding)
        n = len(pointers)
        dtype = np.dtype("<u2" if n <= 65535 else "<u4")
        if len(blob) != 4 * n * dtype.itemsize:
            raise ValueError("invalid decision table layout")
        table = np.frombuffer(blob, dtype).reshape(n, 4)
        for p, row in zip(pointers, table, strict=True):
            active = [int(j) for j in row if j != n]
            if (len(set(active)) != len(active) or any(
                    j >= n or pointers[j].source_id == p.source_id for j in active)):
                raise ValueError("invalid destinations")
        return cls(binding, pointers, table)
