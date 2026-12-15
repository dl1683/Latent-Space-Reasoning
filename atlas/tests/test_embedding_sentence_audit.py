from hashlib import sha256

import pytest

from atlas.benchmarks.embedding_sentence_audit import covered, grade, sentence_ranges


def test_byte_positions_and_partial_reads():
    record = {"context": {"title": ["Café"], "sentences": [["A.", "猫.", "C."]]},
              "supporting_facts": {"title": ["Café"] * 3, "sent_id": [1, 1, 2]}}
    raw = "Café\nA. 猫. C.".encode()
    key = sha256(raw).hexdigest() + ".txt"
    ranges = sentence_ranges(record)
    assert ranges == {key: {(9, 13), (14, 16)}}
    assert covered([(11, 16), (8, 11)], 9, 13)
    assert not covered([(8, 10), (11, 16)], 9, 13)
    arms = {"both": {key: [(9, 13), (14, 16)]}, "one": {key: [(9, 14)], "other": [(0, 8)]}}
    totals, scores = grade([ranges], [arms], set())
    assert totals["sentences"] == 2
    assert scores["both"]["win_one"] == 1
    assert scores["one"]["sentences"] == 1 and scores["one"]["irrelevant"] == 8
    assert grade([ranges], [arms], {key})[1]["both"]["full"] == 0
    record["supporting_facts"]["sent_id"][0] = -1
    with pytest.raises(ValueError, match="invalid annotated sentence"):
        sentence_ranges(record)
