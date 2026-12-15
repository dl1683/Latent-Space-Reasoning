"""Do shared non-query terms between 8B regions improve verified reads?"""
from atlas.benchmarks.embedding_fourth import read
from atlas.benchmarks.verified_opens import OpenLedger, read_ranked


class RegionReplay:
    """Compare fourth choices with a shared verified heading-policy prefix."""

    def __init__(self, view, associations):
        self.bank = view._regions._bank
        if self.bank._binding is not associations._binding:
            raise ValueError("expected a shared map")
        self.bank._binding.validate()
        self.view = view
        self.terms = associations
        self.index = {p: i for i, p in enumerate(associations._pointers)}

    def _choices(self, question, vector, prefix, remaining, fallback):
        report = self.view.describe(question, vector, limit=2)["regions"]
        n = len(self.view._sizes)
        if len(report) < 2 or n < 4:
            return fallback, fallback
        a, b = (row["region"] for row in report)
        wrong = (b + n // 2) % n
        if wrong == a:
            wrong = (wrong + 1) % n
        seen = {p.source_id for p in prefix}
        candidates = [p for p in self.bank.rank(vector, k=16)
                      if p.source_id not in seen and p.byte_end - p.byte_start <= remaining]
        if fallback is not None:
            candidates = [fallback] + [p for p in candidates if p != fallback]
        if not candidates:
            return None, None
        spans = self.terms._spans[[self.index[p] for p in candidates]]

        def pick(other):
            cues = self.view.connections(a, other, question=question)["shared"]
            ids = [self.terms._vocab[c["term"]] for c in cues]
            if not ids:
                return fallback
            votes = spans[:, ids].sign() @ self.terms._idf[ids]
            return candidates[votes.argmax()] if votes.max() > 0 else fallback

        return pick(b), pick(wrong)

    def compare(self, request, vector, paths):
        """Replay all arms from disk. No label or fourth-read bytes enter ranking."""
        cap = request.preview.max_bytes
        if request.preview.max_calls != 4:
            raise ValueError("expected four calls")
        ledger = OpenLedger(paths, 4, cap)
        baseline = tuple(p for p, _ in read(self.bank, request, vector, ledger))
        prefix = baseline[:3]
        choices = [None, None]
        if len(prefix) == 3:
            remaining = cap - sum(p.byte_end - p.byte_start for p in prefix)
            choices = self._choices(request.question, vector, prefix, remaining,
                                    baseline[3] if len(baseline) == 4 else None)

        def intervals(order):
            return [(p.source_id, p.byte_start, p.byte_end) for p in order]

        result = {"heading": intervals(baseline)}
        for name, choice in zip(("shared", "shifted"), choices, strict=True):
            order = prefix if choice is None else (*prefix, choice)
            ledger = OpenLedger(paths, 4, cap)
            pairs = read_ranked(ledger, request.question, lambda _: order,
                                validate=request.preview._validator(ledger))
            if ledger.calls != ledger.verified or tuple(p for p, _ in pairs) != order:
                raise RuntimeError("unmatched verified replay")
            result[name] = intervals(order)
        return result
