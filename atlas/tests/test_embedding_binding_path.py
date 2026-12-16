import csv
from pathlib import Path
import re

import numpy as np

from atlas.benchmarks.embedding_binding_path import choose_pair, direction, overlap
from atlas.benchmarks.embedding_binding_probe import labels
from atlas.benchmarks.embedding_reference import paired_records


def test_training_direction_excludes_all_versions_of_one_template():
    features = np.zeros((2, 8, 4, 32))
    for s, i, k in np.ndindex(2, 8, 4):
        texts = paired_records(i, k//2, k%2, swapped=s)
        words = [re.findall(r"\w+", text.lower()) for text in texts]
        features[s, i, k] = overlap(words, 1, 2)
        np.testing.assert_array_equal(features[s, i, k], overlap(words, 2, 1))
    signs = labels("direct")["subject"]
    for i in range(8):
        axis = direction(features, signs, i)
        np.testing.assert_array_equal(np.flatnonzero(axis), [4, 6])
        assert (axis[4] > 0 and axis[6] < 0)
        changed = signs.copy()
        changed[:, i] *= -1
        np.testing.assert_array_equal(direction(features, changed, i), axis)
        assert np.all(features[:, i] @ axis * signs[:, i] > 0)
        assert not direction(features.sum(-1, keepdims=True), signs, i).any()


def test_pair_nomination_has_no_access_to_writer_offsets():
    vectors = np.eye(5)
    vectors[4] = vectors[2]
    assert choose_pair(vectors, [4, 1, 3, 2]) == (4, 2)
    assert choose_pair(vectors, [2, 3, 1, 4]) == (2, 4)


def test_path_receipts():
    path = Path(__file__).resolve().parents[1]/"benchmarks"/"embedding_binding_path.csv"
    with path.open() as f:
        rows = list(csv.DictReader(f))
    assert len({(r["mode"], r["supplied"], r["world"]) for r in rows}) == 96
    for row in rows:
        assert 0 <= 2*int(row["both"]) <= int(row["path"]) <= int(row["direct"]) <= 8-int(row["ties"])
        if row["supplied"] == "1":
            assert row["pair"] == "8"
