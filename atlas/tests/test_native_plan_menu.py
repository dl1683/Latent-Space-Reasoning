import csv
from pathlib import Path

import pytest
import torch

from atlas.benchmarks.native_plan_menu import build_menu, score_menu
from atlas.benchmarks.native_value_index import ValueIndex
from atlas.snapshot import Pointer


def fixture():
    pointers = tuple(Pointer(i, str(i), "1", 0, 10 if i < 8 else 21, "a"*64, 1, 1) for i in range(9))
    original = list(range(6))
    baseline = [0, 1, 2, 3, 6, 7]
    graph = [[6, 8], [7], [], []]
    return pointers, original, baseline, graph.__getitem__


def test_same_budget_and_no_expansion():
    ptr, plan, base, links = fixture()
    menu = build_menu(ptr, plan, base, links)
    assert menu.plans[0] == tuple(base)
    assert tuple(plan) in menu.plans
    assert all(8 not in p and p[:4] == tuple(plan[:4]) and len(p) == 6 for p in menu.plans)
    assert build_menu(ptr, plan[:3], plan[:3], links).plans == ((0, 1, 2),)
    with pytest.raises(ValueError):
        build_menu(ptr, plan, list(reversed(base)), links)


def test_private_row_assignment_matches_native_value_layout():
    menu = build_menu(*fixture())
    rows = torch.eye(9, 1024)
    rows[6:8] = 0
    rows[6:8, 100] = 1
    rows[4:6] = 0
    rows[4, 100] = 1
    rows[5, 900] = 1
    table = ValueIndex.from_centered(menu.pointers, rows, torch.zeros(1024))
    private = torch.stack([rows[4], rows[5]]).view(1, 2, 8, 128).transpose(1, 2).bfloat16()
    scores = score_menu(menu, table, private)
    shifted = ValueIndex.from_centered(menu.pointers, rows, torch.ones(1024))
    for name, score in score_menu(menu, shifted, private + 1).items():
        torch.testing.assert_close(score, scores[name])
    assert scores["reuse"][0] == 2 and scores["assigned"][0] == 1
    assert scores["assigned"].max() == 2
    assert scores["pooled"][0].item() == pytest.approx(2**.5)
    assert scores["pooled"].argmax().item() == 0
    compact = menu.representatives()
    assert len(compact.plans) < len(menu.plans)
    for name, score in score_menu(compact, table, private).items():
        assert compact.plans[score.argmax()] == menu.plans[scores[name].argmax()]
    baseline = build_menu(menu.pointers, [0, 1, 2], [0, 1, 2], lambda _: ())
    assert all(s.tolist() == [0.] for s in score_menu(baseline, table, private).values())
    for name, score in score_menu(menu, table, private.flip(2)).items():
        torch.testing.assert_close(score, scores[name])
    wrong = ValueIndex.from_centered(menu.pointers[::-1], rows, table.center)
    with pytest.raises(ValueError):
        score_menu(menu, wrong, private)
    with pytest.raises(ValueError):
        score_menu(menu, table, private.flatten())


def test_plan_menu_reconciles_prior_oracle():
    root = Path(__file__).resolve().parents[1]/"benchmarks"
    with (root/"native_plan_menu.csv").open() as new, (root/"portable_neighbors.csv").open() as old:
        for row, ref in zip(csv.DictReader(new), csv.DictReader(old), strict=True):
            assert (row["panel"], row["ordinal"]) == (ref["panel"], ref["ordinal"])
            for metric in ("calls", "bytes", "full"):
                assert row["base_"+metric] == ref["base8_"+metric]
            assert row["reachable"] == ref["raw_seed_bound"]
            assert int(row["base_full"]) <= int(row["pair_bound"]) <= int(row["reachable"])
            assert int(row["pairs"]) <= int(row["plans"])
