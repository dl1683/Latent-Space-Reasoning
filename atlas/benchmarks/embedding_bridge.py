"""Experimental evidence routing from two verified passages.

Compile once from authorized sources alongside a packed embedding ranker.
The private in-memory phrase index is additional to the embedding snapshot.
Rebuild it on edits. The reader accepts no gold labels or source text beyond
what it verifies through its ledger.
"""
from array import array
from bisect import bisect_left
from collections import defaultdict
from hashlib import sha256
from itertools import zip_longest

import numpy as np

from atlas.benchmarks.native_value_index import PackedEmbeddings
from atlas.benchmarks.verified_opens import follow_prompt, read_ranked
from atlas.chunk import tokenize_generic


def _phrases(text):
    words = tokenize_generic(text)
    return {tuple(words[i:i + width]) for width in (1, 2, 3)
            for i in range(len(words) - width + 1)}


def _key(phrase):
    # 0xff cannot occur inside a UTF-8 token, including one containing NUL.
    return b"\xff".join(word.encode() for word in phrase)


class _Postings:
    """Exact sorted keys and contiguous posting lists, without per-key arrays."""

    def __init__(self, postings, count):
        entries = sorted((key, ids) for key, ids in postings.items() if len(ids) > 1)
        self.keys = b"".join(key for key, _ in entries)
        self.starts = array("Q", [0])
        self.offsets = array("Q", [0])
        for key, ids in entries:
            self.starts.append(self.starts[-1] + len(key))
            self.offsets.append(self.offsets[-1] + len(ids))
        dtype = np.uint16 if count <= 65536 else np.intp
        self.ids = np.fromiter((i for _, ids in entries for i in ids), dtype=dtype, count=self.offsets[-1])

    def _at(self, i):
        return self.keys[self.starts[i]:self.starts[i + 1]]

    def get(self, phrase):
        key = _key(phrase)
        n = len(self.starts) - 1
        i = bisect_left(range(n), key, key=self._at)
        if i == n or self._at(i) != key:
            return None
        return self.ids[self.offsets[i]:self.offsets[i + 1]]


class BridgeIndex:
    """Try one passage related to both leads before resuming interleaved reads."""

    policies = ("probe", "dense_bridge", "phrase_bridge", "mixed_bridge")

    def __init__(self, rank, sources):
        rank._binding.validate()
        if not isinstance(rank._rows, PackedEmbeddings):
            raise ValueError("expected a packed embedding ranker")
        self._rank = rank
        self._positions = {p: i for i, p in enumerate(rank._pointers)}
        postings = defaultdict(list)
        for p, i in self._positions.items():
            raw = sources[p.source_id][p.byte_start:p.byte_end]
            if sha256(raw).hexdigest() != p.sha256:
                raise ValueError("bridge source changed")
            for phrase in _phrases(raw.decode()):
                postings[_key(phrase)].append(i)
        # Singletons cannot connect a verified lead to an unopened span.
        self._postings = _Postings(postings, len(self._positions))
        rank._binding.validate()

    def _candidate(self, question, opened, policy, *, centered=False):
        docs = (self._rank._follow if centered else self._rank)._rows.documents
        n = len(self._positions)
        scores = np.ones(n)
        blocked = _phrases(question)
        for pointer, raw in opened:
            i = self._positions[pointer]
            if policy != "phrase_bridge":
                scores *= docs.project(docs.codes[i].float() * docs.scales[i]).numpy().clip(min=0)
            if policy != "dense_bridge":
                best = np.zeros(n)
                for phrase in _phrases(raw.decode()) - blocked:
                    ids = self._postings.get(phrase)
                    if ids is not None:
                        best[ids] = np.maximum(best[ids], len(phrase) * np.log(n / len(ids)))
                scores *= best
            scores[i] = 0
        j = int(scores.argmax())
        return (self._rank._pointers[j],) if scores[j] > 0 else ()

    def read(self, question, ledger, encode_query, encode_followup, *, policy="mixed_bridge",
             stream=False, stop=None):
        """Keep the first lead, remove its direction for just the second choice.

        The probe control then resumes the ordinary plan interleaved with a
        follow-up from the first passage. The other arms prepend one proposal
        using the product across both leads of positive embedding similarity,
        strongest shared non-question phrase weight, or both signals.
        """
        if policy not in self.policies:
            raise ValueError("unknown bridge policy")
        return self._read(question, ledger, encode_query, encode_followup, policy, stream, stop)

    def _read(self, question, ledger, encode_query, encode_followup, policy, stream, stop,
              *, views="JJJ"):
        """Offline controls can swap the lead, bridge and original tail independently.

        C uses the centered rows of the same snapshot. J uses primary rows.
        The follow-up plan always uses the snapshot's ordinary refinement view.
        """
        rank = self._rank
        if len(views) != 3 or set(views) - {"C", "J"} or ("C" in views and rank._follow is None):
            raise ValueError("expected three supported bridge views")
        lead_rank = rank._follow if views[0] == "C" else rank
        tail_rank = rank._follow if views[2] == "C" else rank
        tail = []

        def initial(text):
            vector = encode_query(text)
            order = tail_rank.plan(vector, max_opens=ledger.max_calls, max_bytes=ledger.max_bytes,
                                   candidate_limit=128)
            if ledger.max_calls < 2 or not order:
                return order
            pair = lead_rank.plan(vector, max_opens=2, max_bytes=ledger.max_bytes,
                                  candidate_limit=128, discount=1.)
            if len(pair) < 2:
                tail.extend(order[2:])
                return order
            tail.extend(p for p in order if p not in pair)
            return pair + tuple(tail)

        def replan(opened):
            if len(opened) < 2:
                return None
            vector = encode_followup(follow_prompt(question, opened[0][1]))
            updated = (rank._follow or rank).plan(
                vector, max_opens=ledger.max_calls - ledger.calls, max_bytes=ledger.max_bytes - ledger.bytes_read,
                candidate_limit=128, exclude=tuple(p for p, _ in opened))
            lead = () if policy == "probe" else self._candidate(question, opened, policy, centered=views[1] == "C")
            return lead + tuple(p for pair in zip_longest(updated, tail) for p in pair if p is not None)

        rank._binding.validate()
        return read_ranked(ledger, question, initial, validate=rank._binding.validate,
                           replan=replan, stop=stop, stream=stream)
