import pytest

from atlas.benchmarks.embedding_selective import choose, compare, encoding_cost, grade


def test_cost_counts_each_initial_query_and_only_requested_followups():
    rows = [("a", {}, False, "long"), ("b", {}, True, "short")]
    costs = encoding_cost(rows, lambda role, text: (len(text), 1 if role == "q" else 2))
    assert costs["initial"].tolist() == [2, 2]
    assert costs["all_extra"].tolist() == [9, 4]
    assert costs["selected_extra"].tolist() == [5, 2]


def test_request_budget_is_fixed_before_grading():
    assert choose([3, 1, 2, 2], 2) == {1, 2}
    with pytest.raises(ValueError, match="insufficient"):
        choose([float("inf"), 0.1], 2)


def test_random_control_replays_the_exact_request_count():
    arms = {name: [int(name in ("pair_always", "centered_always"))] * 80
            for name in ("pair", "residual", "centered_always", "pair_always")}
    arms["selective"] = [1] * 40 + [0] * 40
    paired, random = compare(arms)
    assert paired["selective", "pair_always"] == (0, 40)
    assert paired["selective", "pair"] == (40, 0)
    assert len(random) == 1000 and (random == 40).all()


def test_answer_requires_both_unchanged_sources_for_grounded_credit():
    data = {"a": b"alpha", "b": b"beta"}
    cases = [(str(i), set(data)) for i in range(80)]
    targets = {q: "Paris" for q, _ in cases}
    arms = {name: tuple(data.items()) for name in
            ("residual", "pair", "pair_always", "centered_always", "selective")}
    rows = [(q, arms, i < 40, "") for i, (q, _) in enumerate(cases)]

    def answer(q, raws):
        assert raws == (b"alpha", b"beta")
        return "Paris." if q != "0" else "Elsewhere"

    for changed, expected in [(set(), 79), ({"b"}, 0)]:
        counts, _ = grade(data, cases, changed, rows, answer=answer, targets=targets)
        assert counts["selective"]["grounded"] == expected
        assert counts["selective"]["exact"] == 79
        assert counts["selective"]["followups"] == 40
