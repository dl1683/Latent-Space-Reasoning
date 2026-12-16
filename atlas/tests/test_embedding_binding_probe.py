import csv
from pathlib import Path

import numpy as np
import pytest

from atlas.benchmarks.embedding_binding_probe import audit, labels, probe
from atlas.benchmarks.embedding_reference import DIGESTS, WORLDS, paired_records


def test_labels_match_frozen_text_and_reversed_references():
    for hop in ("direct", "indirect"):
        y = labels(hop)
        for swap, i, k in np.ndindex(2, 8, 4):
            text = paired_records(i, k//2, k%2, swapped=swap)
            direct = text[1]
            if hop == "indirect":
                link = next(w for w in WORLDS[i][4] if f" {w} " in text[3])
                direct = next(t for t in text[1:3] if f" {link}" in t)
            first = " first " in direct
            listed = direct.split(": ")[1].split(".")[0].split(" and ")
            subject = WORLDS[i][1][k//2]
            assert (y["subject"][swap, i, k] > 0) == (listed[0] == subject)
            assert (y["ordinal"][swap, i, k] > 0) == first
            assert (y["binding"][swap, i, k] > 0) == (listed[int(not first)] == subject)


def test_held_out_world_has_no_effect_on_its_direction():
    y = labels("indirect")["binding"]
    x = np.zeros((*y.shape, 4))
    x[..., 0] = y
    scores, cosine, tail, _ = probe(x, y)
    assert np.array_equal(scores, y) and cosine == 1 and tail == 2
    x[:, 4] *= -1
    changed, *_ = probe(x, y)
    np.testing.assert_array_equal(changed[:, 4], -scores[:, 4])


def test_unmoved_rows_are_not_positive_and_heads_must_match():
    rows = np.zeros((2, 8, 4, 5, 4096))
    rows[..., 0] = 1
    capture = dict(rows=rows, checks=np.ones((2, 8, 2)), digest=DIGESTS)
    assert all(r["correct"] == 0 and not r["delta"] for r in audit(capture))
    rows[1, 0, 0, 0, 0] = -1
    with pytest.raises(ValueError, match="prefix"):
        list(audit(capture))


def test_published_paired_counts():
    path = Path(__file__).resolve().parents[1]/"benchmarks"/"embedding_binding_probe.csv"
    with path.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 48
    for r in rows:
        assert 0 <= int(r["both"])*2 <= int(r["correct"]) <= 8
        if r["task"] != "subject":
            assert int(r["opposed"]) <= min(int(r[k]) for k in ("left", "right", "delta"))
            assert int(r["both"]) <= int(r["delta"]) <= 4
