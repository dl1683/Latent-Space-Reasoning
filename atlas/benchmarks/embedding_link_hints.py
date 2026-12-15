"""Optional snapshot-local routing hints from the same links used for joint embeddings.

Keep this private with the ranker. Compile from the current authorized sources,
then discard the construction graph. Recompile after every change. A hint is
only a proposed pointer. The harness must verify bytes through its own ledger.
"""
import numpy as np


def _top_three(matrix):
    """Keep positive links in score order, breaking ties by ranker position."""
    n = matrix.shape[0]
    dtype = np.uint16 if n <= 65535 else np.uint32
    table = np.full((n, 3), n, dtype=dtype)
    for i in range(n):
        start, stop = matrix.indptr[i:i + 2]
        ids = matrix.indices[start:stop]
        weights = matrix.data[start:stop]
        keep = np.lexsort((ids, -weights))
        best = ids[keep[weights[keep] > 0][:3]]
        table[i, :len(best)] = best
    table.flags.writeable = False
    return table


class LinkHints:
    """Three position IDs per span. The ranker supplies generation checks and pointers."""

    def __init__(self, rank, sources=None):
        """Omit sources for unrestricted policies on an existing packed ranker."""
        from atlas.benchmarks.native_follow import FollowIndex, NavigationIndex, PhraseGraph

        rank._binding.validate()
        self._rank = rank
        self._ids = None
        if sources is None:
            return
        graph = PhraseGraph(NavigationIndex(FollowIndex(rank._pointers, sources)), sources)
        order = {p: i for i, p in enumerate(graph.index.pointers)}
        indices = [order[p] for p in rank._pointers]
        self._ids = _top_three(graph.links[indices][:, indices].tocsr())
        rank._binding.validate()

    @property
    def table_bytes(self):
        return 0 if self._ids is None else self._ids.nbytes

    def neighbors(self, lead):
        self._rank._binding.validate()
        if self._ids is None:
            raise ValueError("link policies require a compiled table")
        pointers = self._rank._pointers
        i = pointers.index(lead)
        return tuple(pointers[j] for j in self._ids[i] if j < len(pointers))

    def read(self, question, ledger, encode_query, *, stop=None):
        """Verify the first latent lead and then up to three cross-source hints.

        Use only for a single connected hop. This intentionally stops at the
        end of the hints even when budget remains. Pass a fresh OpenLedger.
        """
        from atlas.benchmarks.verified_opens import read_ranked

        rank = self._rank
        rank._binding.validate()

        def initial(text):
            return rank.plan(encode_query(text), max_opens=1, max_bytes=ledger.max_bytes,
                             candidate_limit=128)

        return read_ranked(ledger, question, initial, validate=rank._binding.validate,
                           replan=lambda opened: self.neighbors(opened[0][0]), stop=stop)

    def read_choice(self, question, ledger, encode_query, *, policy="gate", stop=None,
                    encode_followup=None, centered_plan=False):
        """Consider one link from the verified lead for the final read.

        Keep the ordinary joint plan until the last slot. Set centered_plan
        to switch both the first lead and the fallback to the centered view.
        Compare the first
        three cross-source hints against the plan using the centered query
        component orthogonal to the lead. 'gate' keeps the ordinary choice
        on ties or if the best link scores below zero. 'query' always takes
        the highest scoring eligible link. 'first' uses graph order alone.
        'plan' is the original query-only control. Use a fresh OpenLedger.
        'plain' keeps the gate but drops lead subtraction. 'global' uses
        the residual against the full affordable centered table instead
        of just the hints. 'conditional' scores the same hints and fallback
        with an additional local encoding of the question and first verified
        passage. 'conditional_residual' additionally subtracts the lead
        direction from that encoding. 'conditional_global' compares all
        affordable spans using that same direction correction, without
        the link restriction. 'conditional_global_plain' omits that
        correction on the same unrestricted pool. These are offline controls.
        """
        import torch
        from atlas.benchmarks.verified_opens import follow_prompt, read_ranked

        rank = self._rank
        rank._binding.validate()
        conditional = policy in ("conditional", "conditional_residual", "conditional_global",
                                 "conditional_global_plain")
        unrestricted = policy in ("global", "conditional_global", "conditional_global_plain")
        if not conditional and policy not in ("plan", "first", "query", "gate", "global", "plain"):
            raise ValueError("unknown link policy")
        if conditional and not callable(encode_followup):
            raise ValueError("expected a local follow-up encoder")
        if rank._follow is None:
            raise ValueError("expected a joint_then_centered ranker")
        planner = rank._follow if centered_plan else rank
        plan = ()
        vector = None

        def initial(text):
            nonlocal plan, vector
            vector = encode_query(text)
            plan = planner.plan(vector, max_opens=ledger.max_calls, max_bytes=ledger.max_bytes,
                                candidate_limit=128)
            return plan

        def choose(opened):
            if ledger.calls != ledger.max_calls - 1:
                return None
            lead = opened[0][0]
            seen = {p for p, _ in opened}
            room = ledger.max_bytes - ledger.bytes_read
            hints = [] if unrestricted else [
                p for p in self.neighbors(lead) if p not in seen and p.byte_end - p.byte_start <= room
            ]
            if not hints and not unrestricted:
                return None
            if policy == "first":
                return hints[:1]
            rows = rank._follow._rows.documents
            pos = rank._pointers.index
            q = rank._query(encode_followup(follow_prompt(question, opened[0][1])) if conditional else vector)
            residual = q
            if policy not in ("plain", "conditional", "conditional_global_plain"):
                direction = torch.nn.functional.normalize(rows.codes[pos(lead)].float(), dim=0)
                residual = q - torch.dot(q, direction) * direction

            def score(p):
                i = pos(p)
                return float(torch.dot(rows.codes[i].float(), residual) * rows.scales[i])

            if unrestricted:
                scores = rows.project(residual)
                order = rank._select(scores, len(rank._pointers))
                candidate = next((p for p in order if p not in seen and p.byte_end - p.byte_start <= room), None)
                if candidate is None:
                    return None if conditional else ()
            else:
                candidate = max(hints, key=score)
            if conditional or policy in ("plain", "gate"):
                fallback = next((p for p in plan if p not in seen), None)
                if score(candidate) <= max(0., score(fallback) if fallback else 0.):
                    return None
            return (candidate,)

        return read_ranked(ledger, question, initial, validate=rank._binding.validate,
                           replan=None if policy == "plan" else choose, stop=stop)
