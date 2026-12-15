import numpy as np
import pytest

from atlas.benchmarks.embedding_corpus_refit import _compare, compare
from atlas.benchmarks.embedding_implicit import unit
from atlas.benchmarks.embedding_source_map import SourceMap, prepare
from atlas.engine import Atlas


def test_paired_changes_count_swaps_ties_and_complete_sets():
    before = np.zeros((23, 4))
    before[0, 0] = before[1, 1] = 1
    before[20:] = [4, 3, 2, 1]
    after = before.copy()
    after[:2] = before[:2][::-1]
    after[0, 2] = 1
    after[20:] = [[2, 3, 4, 1], [4, 2, 3, 1], [3, 4, 2, 1]]
    result = _compare(before, after, [{1, 2}, {0, 1}, set()], 2)
    assert result["group_changes"] == [3, 0, 0, 0]
    assert result["any_cross"] == result["any_group"] == 3
    assert result["lost"][0][0] == 1 and result["gained"][0][0] == 2
    assert result["first"] == result["set_changes"] == 2
    assert result["before"] == result["after"] == result["wins"] == result["losses"] == 1


def test_fixed_candidates_match_filtered_whole_map_ranks(tmp_path):
    data = {str(i): f"Source {i}".encode() for i in range(12)}
    rng = np.random.default_rng(700)
    vectors = unit(rng.normal(size=(12, 4096)))
    prompts = [str(i) for i in range(20)]
    questions = ["one", "two", "three"]
    queries = dict(zip(prompts + questions, rng.normal(size=(23, 4096))))
    removed = {"1", "6", "9"}
    retained = {s: v for s, v in data.items() if s not in removed}

    def build(group, path):
        atlas = Atlas()
        atlas.maintain(add_or_edit_sources=list(group.items()), persist_dir=path)
        return prepare(atlas, path, group, lambda texts: np.stack(
            [vectors[int(t.split()[-1])] for t in texts]))

    full = build(data, tmp_path / "all")
    part = build(retained, tmp_path / "part")
    result = compare(full, removed, prompts, questions, [{"0"}, {"2"}, {"3"}],
                     {"3"}, queries.__getitem__, k=3)
    for mode in ("float", "bits"):
        banks = [SourceMap(p, mode) for p in (full, part)]
        pairs = [[[p.source_id for p in bank.rank(queries[q]) if p.source_id in retained][:3]
                  for bank in banks] for q in questions]
        counts = result[mode]["refit"]
        assert counts["first"] == sum(a[0] != b[0] for a, b in pairs)
        assert counts["set_changes"] == sum(set(a) != set(b) for a, b in pairs)
        for i, name in enumerate(("before", "after")):
            assert counts[name] == sum(s in pair[i] for s, pair in zip(["0", "2"], pairs))
    with pytest.raises(ValueError, match="support"):
        compare(full, removed, prompts, ["one"], [{"1"}], set(), queries.__getitem__)
