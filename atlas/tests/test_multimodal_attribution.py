import csv
from itertools import product
from pathlib import Path

import pytest

from atlas.benchmarks import multimodal_attribution as attribution


def test_all_binary_outcomes_match_both_replacement_paths():
    for jt, ji, it, ii in product((0, 1), repeat=4):
        row = dict(joint_text=jt, joint_image=ji, isolated_text=it, isolated_image=ii,
                   joint=jt*ji, isolated=it*ii, delta=jt*ji-it*ii)
        text, image = attribution.contributions(row)
        assert text == ((jt*ii - it*ii) + (jt*ji - it*ji))/2
        assert image == ((jt*ji - jt*ii) + (it*ji - it*ii))/2
        assert text+image == row["delta"]
        with pytest.raises(ValueError, match="inconsistent"):
            attribution.contributions(dict(row, joint=1-row["joint"]))


def test_completed_panel_fixture_from_lexical_controls():
    path = Path(attribution.__file__).with_name("native_multimodal_controls.csv")
    with path.open(encoding="utf-8") as stream:
        controls = list(csv.DictReader(stream))
    rows = [dict(r, condition=c, joint=r["linked"], isolated=r["follow"],
                 joint_text=r["linked_text"], joint_image=r["linked_image"],
                 isolated_text=r["follow_text"], isolated_image=r["follow_image"],
                 delta=str(int(r["linked"])-int(r["follow"])))
            for r in controls for c in ("hidden", "visible")]
    result = attribution.report(rows)
    assert result["hidden"] == result["visible"]
    all_rows = result["hidden"]["all_banks"]
    assert (all_rows["gains"], all_rows["losses"]) == (5, 0)
    assert all_rows["text_contribution"] == all_rows["image_contribution"] == 2.5/24
    assert result["visible"]["unique_support"]["questions"] == 20
    assert result["hidden"]["failed_follow_leads"]["questions"] == 8
    for bad in (rows[:-1], rows+[rows[0]], [dict(rows[0], question_sha256="wrong"), *rows[1:]]):
        with pytest.raises(ValueError):
            attribution.report(bad)
