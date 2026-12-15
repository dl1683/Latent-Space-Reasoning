from types import SimpleNamespace

from atlas.benchmarks import embedding_map_transfer as transfer


def test_balanced_reference_uses_actual_affordable_calls(monkeypatch):
    def pointer(s):
        return SimpleNamespace(source_id=s, byte_start=0, byte_end=3)
    a, b, c, d = map(pointer, "abcd")
    labels = [{"b": [(0, 3)]}, {"d": [(0, 3)]}, {"a": [(0, 3)]}]
    monkeypatch.setattr(transfer, "annotations", lambda wiki, cases: labels)
    results = []
    for plan, k in [((a, b), 2), ((c, d), 1), ((a,), 1)]:
        row = {}
        for name, order in (("hybrid", plan), ("checkpoint", plan[:k]),
                            ("heading", plan[:1]), ("search", plan[:1])):
            row[name] = transfer.intervals((p, None) for p in order)
        results.append((row, plan))
    _, stats, curve, even, audit = transfer.assess(None, (), set(), results)
    assert curve[:3] == [(0, 0), (3, 1), (5, 3)]
    assert even == 2
    assert stats["checkpoint"]["calls"] == 4 and stats["hybrid"]["bytes"] == 15
    assert audit["novel_pairs"] == 2
