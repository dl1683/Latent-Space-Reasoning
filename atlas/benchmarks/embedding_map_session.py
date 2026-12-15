"""Local harness entry point for a bound 8B corpus map. See embedding_map_session.md."""
from dataclasses import dataclass, field
from types import SimpleNamespace

from atlas.benchmarks.embedding_map_preview import Preview
from atlas.benchmarks.embedding_mentions import MentionIndex
from atlas.benchmarks.native_follow import FollowIndex, NavigationIndex


class LocalSearch:
    """Build the two-pass and heading companion once, using only active spans."""

    def __init__(self, bank, sources):
        binding = bank._binding
        binding.validate()
        if set(sources) != set(binding.pin.payload.source_obs):
            raise ValueError("expected complete active source census")
        snapshot = binding.pin.payload
        active = (snapshot.pointers[int(uid)] for uid in snapshot.active_ids)
        index = NavigationIndex(FollowIndex(active, sources))
        self._mentions = MentionIndex(SimpleNamespace(
            pointers=index.pointers, pos={p: i for i, p in enumerate(index.pointers)},
            rank=SimpleNamespace(_binding=binding)), sources)
        self._binding = binding
        self._index = index
        binding.validate()

    def two_pass(self, question, *, max_calls=8, max_bytes=3072):
        self._binding.validate()
        order = self._index.shortlist(question, max_bytes, "two_pass", False, max_opens=max_calls)
        self._binding.validate()
        return order

    def rankings(self, question):
        self._binding.validate()
        index = self._index
        lexical = index.shortlist(question, 16384, "bm25", False, max_opens=16)
        order = index.shortlist(question, 8192, "two_pass", False, max_opens=8, ranked=lexical)
        extra = self._mentions.propose(order[:4]) if len(order) >= 4 else ()
        linked = tuple(dict.fromkeys((*order[:4], *extra, *order[4:], *lexical)))
        self._binding.validate()
        return lexical, linked

    def __call__(self, question):
        return self.rankings(question)[1]


@dataclass(frozen=True)
class Request:
    """Keep the original question attached to its immutable read plan."""
    question: str = field(repr=False)
    preview: Preview = field(repr=False)

    def describe(self):
        return self.preview.describe()

    def allocate(self, score):
        """Keep the first read and allocate the remaining budget using local reader scores."""
        from atlas.benchmarks.embedding_budget_plan import allocate

        return allocate(self, score)

    def allocate_joint(self, bank, score=None):
        """Condition span values on previously planned reads using the binary source map."""
        from atlas.benchmarks.embedding_set_plan import plan

        values = None
        if score is not None:
            report = self.describe()
            if report["planned_calls"]:
                values = tuple(score(self.question, tuple(report["candidates"])))
            else:
                values = (0.,) * len(report["candidates"])
        return plan(bank, self, values=values)

    def read(self, ledger, *, stream=False, stop=None):
        return self.preview.read(ledger, self.question, stream=stream, stop=stop)

    def navigate(self, ledger, select, *, stream=False, stop=None):
        """Select the next scheduled pointer after each verified read, keeping the lead."""
        from atlas.benchmarks.verified_opens import read_ranked

        if not callable(select) or (stop is not None and not callable(stop)):
            raise TypeError("expected a selector and optional stopping rule")
        validate = self.preview._validator(ledger)
        report = self.describe()
        scheduled = tuple(row[0] for row, meta in zip(self.preview._details, report["candidates"], strict=True)
                          if meta["read"] is not None)
        opened = ()

        def usage():
            return ledger.calls, ledger.verified, ledger.bytes_read, ledger.max_calls, ledger.max_bytes

        def observe(pairs):
            nonlocal opened
            opened = pairs
            if stop is None:
                return False
            before = usage()
            done = stop(pairs)
            if usage() != before:
                raise RuntimeError("stopping rule changed the ledger")
            return done

        def rank(question):
            pending = list(scheduled)
            while pending:
                index = 0
                if opened and len(pending) > 1:
                    before = usage()
                    selected = select(question, opened, tuple(pending))
                    validate()
                    if before != usage():
                        raise RuntimeError("selector changed the ledger")
                    if selected is not None:
                        if selected not in pending:
                            raise ValueError("selector must choose a remaining scheduled pointer")
                        index = pending.index(selected)
                yield pending.pop(index)

        return read_ranked(ledger, self.question, rank, stop=observe, stream=stream, validate=validate)

    def record(self, ledger, *, replan=None, stop=None):
        return self.preview.record(ledger, self.question, replan=replan, stop=stop)


class MapSession:
    """Supply local encode_query(text) and optionally search(text) returning Atlas pointers."""

    def __init__(self, bank, encode_query, *, search=None):
        if not callable(encode_query) or (search is not None and not callable(search)):
            raise TypeError("expected callable encoder and optional search")
        if isinstance(search, LocalSearch) and search._binding is not bank._binding:
            raise ValueError("build local search against this map")
        bank._binding.validate()
        self._bank = bank
        self._encode_query = encode_query
        self._search = search

    def survey(self, topics):
        """Compare free-form topics across the whole map without search or verified reads."""
        from atlas.benchmarks.embedding_survey import Survey

        return Survey(self._bank, self._encode_query, topics)

    def plan(self, question, *, max_calls=8, max_bytes=3072, search_only=False):
        """With search_only, preserve the search order and bypass all dense scoring."""
        if type(search_only) is not bool:
            raise TypeError("expected boolean search_only")
        if search_only and self._search is None:
            raise ValueError("search_only requires a search callback")
        if not isinstance(question, str) or not question.strip():
            raise ValueError("expected a nonempty question")
        if any(type(n) is not int or n < 0 for n in (max_calls, max_bytes)):
            raise ValueError("expected nonnegative integer limits")
        self._bank._binding.validate()
        order = None if self._search is None else tuple(self._search(question))
        self._bank._binding.validate()
        if search_only:
            pointers = self._bank._search_pointers(order)
            details = tuple((p, None, None, i, (), None, ()) for i, p in enumerate(pointers, 1))
            return Request(question, Preview(max_calls, max_bytes, self._bank._binding, details))
        vector = self._encode_query(question)
        plan = self._bank.preview(vector, max_calls=max_calls, max_bytes=max_bytes,
                                  search_order=order, rerank_links=order is not None)
        return Request(question, plan)
