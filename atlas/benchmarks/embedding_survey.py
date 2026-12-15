"""Local, read-free comparisons across an entire binary 8B source map."""
import numpy as np

from atlas.benchmarks.embedding_implicit import unit
from atlas.benchmarks.embedding_source_map import BinaryRows
from atlas.benchmarks.verified_opens import read_ranked


class Survey:
    """Relative topic assignments and paired probes, scoped to one map generation."""

    def __init__(self, bank, encode_query, topics):
        if not isinstance(bank.table, BinaryRows):
            raise ValueError("expected a binary source map")
        if isinstance(topics, str):
            raise ValueError("supply a sequence of topics")
        topics = tuple(topics)
        if (len(topics) < 2 or any(not isinstance(t, str) or not t.strip() for t in topics)
                or len({t.strip() for t in topics}) != len(topics)):
            raise ValueError("expected distinct nonempty topics")
        self._bank = bank
        self._topics = topics
        self._scores = np.empty((len(topics), len(bank.pointers)), dtype=np.float32)
        bank._binding.validate()
        for i, topic in enumerate(topics):
            vector = encode_query(topic)
            bank._binding.validate()
            if np.shape(vector) != bank.center.shape:
                raise ValueError("expected one query vector per topic")
            q = unit(unit(vector) - bank.center)
            self._scores[i] = bank.table.scores(q) / np.sqrt(len(q))
        if not np.isfinite(self._scores).all():
            raise ValueError("nonfinite survey scores")
        self._winner = np.argmax(self._scores, axis=0)
        best = self._scores.max(axis=0)
        self._winner[(self._scores == best).sum(axis=0) > 1] = -1
        bank._binding.validate()

    def _rank(self, scores, ids):
        bank = self._bank
        bank._binding.validate()
        order = ids[np.argsort(-scores[ids], kind="stable")]
        result = tuple(bank.pointers[i] for i in order)
        bank._binding.validate()
        return result

    def members(self, topic):
        """Opening pointers assigned to this topic, strongest alignment first."""
        i = self._topics.index(topic)
        return self._rank(self._scores[i], np.flatnonzero(self._winner == i))

    def between(self, first, second):
        """Rank all pointers by weaker alignment to the two supplied topics."""
        a, b = self._topics.index(first), self._topics.index(second)
        if a == b:
            raise ValueError("expected different topics")
        return self._rank(np.minimum(self._scores[a], self._scores[b]), np.arange(len(self._winner)))

    def read(self, ledger, topic, *, also=None, stream=False, stop=None):
        """Open assigned examples or inspect joint matches under a fresh capped ledger."""
        order = self.members(topic) if also is None else self.between(topic, also)
        return read_ranked(ledger, topic, lambda _: order, validate=self._bank._binding.validate,
                           stream=stream, stop=stop)

    def sensitivity(self, focus, menus, *, examples=2):
        """Cross focal phrasings with rival lists. Only a strict win counts."""
        if type(examples) is not int or examples < 0:
            raise ValueError("expected a nonnegative example count")
        binding = self._bank._binding
        binding.validate()

        def indices(names):
            if isinstance(names, str):
                raise ValueError("expected a sequence of topics")
            ids = tuple(self._topics.index(t) for t in names)
            if not ids or len(set(ids)) != len(ids):
                raise ValueError("expected distinct nonempty topic choices")
            return ids

        selected = indices(focus)
        rivals = tuple(indices(menu) for menu in menus)
        if not rivals or any(set(selected).intersection(menu) for menu in rivals):
            raise ValueError("expected rival menus disjoint from the focal prompts")
        if len({frozenset(menu) for menu in rivals}) != len(rivals):
            raise ValueError("duplicate rival menus")
        focal = self._scores[list(selected)]
        cuts = np.stack([self._scores[list(menu)].max(axis=0) for menu in rivals])
        low, high = focal.min(axis=0), focal.max(axis=0)
        easy, hard = cuts.min(axis=0), cuts.max(axis=0)
        always = low > hard
        ever = high > easy
        split = ever & ~always
        phrasing = ((low <= cuts) & (high > cuts)).any(axis=0)
        menu = ((focal <= hard) & (focal > easy)).any(axis=0)
        counts = [[int((row > cut).sum()) for cut in cuts] for row in focal]

        def sample(mask, strength):
            ids = np.flatnonzero(mask)
            chosen = ids[np.argsort(-strength[ids], kind="stable")[:examples]]
            return [self._bank.pointers[i].to_dict() for i in chosen]

        result = dict(snapshot=binding.digest, relative_only=True, sources=len(always),
                      focus=[self._topics[i] for i in selected],
                      menus=[[self._topics[i] for i in group] for group in rivals],
                      assigned=counts, always=int(always.sum()), sometimes=int(split.sum()),
                      never=int((~ever).sum()), phrasing_changes=int(phrasing.sum()),
                      menu_changes=int(menu.sum()), both_changes=int((phrasing & menu).sum()),
                      consistent_examples=sample(always, low - hard),
                      disputed_examples=sample(split, np.minimum(high - easy, hard - low)))
        binding.validate()
        return result

    def describe(self, *, examples=2):
        """Counts partition sources by relative preference. They cannot certify presence."""
        if type(examples) is not int or examples < 0:
            raise ValueError("expected a nonnegative example count")
        binding = self._bank._binding
        binding.validate()
        topics = []
        for topic in self._topics:
            pointers = self.members(topic)
            topics.append(dict(topic=topic, assigned=len(pointers),
                               examples=[p.to_dict() for p in pointers[:examples]]))
        binding.validate()
        return dict(snapshot=binding.digest, sources=len(self._winner),
                    tied=int((self._winner < 0).sum()), relative_only=True, topics=topics)
