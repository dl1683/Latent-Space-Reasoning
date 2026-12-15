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

    def __init__(self, rank, sources):
        from atlas.benchmarks.native_follow import FollowIndex, NavigationIndex, PhraseGraph

        rank._binding.validate()
        graph = PhraseGraph(NavigationIndex(FollowIndex(rank._pointers, sources)), sources)
        order = {p: i for i, p in enumerate(graph.index.pointers)}
        indices = [order[p] for p in rank._pointers]
        self._ids = _top_three(graph.links[indices][:, indices].tocsr())
        self._rank = rank
        rank._binding.validate()

    @property
    def table_bytes(self):
        return self._ids.nbytes

    def neighbors(self, lead):
        self._rank._binding.validate()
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
