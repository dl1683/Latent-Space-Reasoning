from types import SimpleNamespace

import numpy as np

from atlas.benchmarks.embedding_code_controls import orders, score_code


def test_independent_ranking_excludes_center_and_preserves_ties():
    prepared = (SimpleNamespace(validate=lambda: None), ("a", "b", "c"),
                np.array([[0., 1.], [1., 0.], [1., 0.]], dtype=np.float32), None)
    bank = SimpleNamespace(rank=lambda v: ("a", "c", "b"), expand=lambda plan: plan[:1])
    plans = dict(orders(prepared, dict.fromkeys(("float", "live", "bits"), bank),
                        np.array([5., 1.], dtype=np.float32)))
    assert plans["raw"] == ("b", "c", "a")
    assert plans["raw_links"] == ("b",)
    assert plans["float"] == plans["bits"] == plans["live"] == ("a", "c", "b")


def test_compare_first_read_and_any_hit_with_changed_support():
    cases = [("question", {key}) for key in "abcd"]
    span = [(0, 1)]
    results = [dict(raw={"z": span, "a": span}, bits={"a": span}),
               dict(raw={"b": span}, bits={"z": span}),
               dict(raw={}, bits={"c": span}),
               dict(raw={"d": span}, bits={"d": span})]
    report = score_code(cases, {"d"}, results)
    assert report["raw"]["first"] == 1
    assert report["bits"] == dict(first=2, hit=2, first_win=2, first_loss=1,
                                   win=1, loss=1, calls=4, size=4)
