import json

import numpy as np
import pytest

from atlas.benchmarks.embedding_map_session import MapSession
from atlas.benchmarks.embedding_source_map import SourceMap, prepare
from atlas.benchmarks.verified_opens import OpenLedger
from atlas.engine import Atlas


def test_whole_corpus_survey_after_restore_without_search_or_files(tmp_path):
    data = {str(i): f"Title {i}\nA passage".encode() for i in range(12)}
    atlas = Atlas()
    atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=tmp_path)
    vectors = np.random.default_rng(17).normal(size=(12, 4096)).astype(np.float32)
    prepared = prepare(atlas, tmp_path, data, lambda _: vectors)
    runtime = "9" * 64
    blob, receipt = SourceMap(prepared).export(runtime_sha256=runtime)
    loaded = Atlas.load(tmp_path, atlas.encoder)
    bank = SourceMap.restore(loaded, tmp_path, blob, receipt=receipt, runtime_sha256=runtime)
    calls = []

    def encode(topic):
        calls.append(topic)
        return vectors[0 if topic == "alpha" else 1]

    session = MapSession(bank, encode, search=lambda _: pytest.fail("used search"))
    for bad in ("one", [], [" "], ["x", " x"]):
        with pytest.raises(ValueError):
            session.survey(bad)
    view = session.survey(["alpha", "beta"])
    meta = json.loads(json.dumps(view.describe(examples=1)))
    assert meta["sources"] == 12 and meta["relative_only"]
    assert sum(t["assigned"] for t in meta["topics"]) + meta["tied"] == 12
    a, b = view.members("alpha"), view.members("beta")
    assert a[0] == bank.rank(vectors[0])[0] and b[0] == bank.rank(vectors[1])[0]
    assert not set(a).intersection(b)
    assert set(a + b) == set(bank.pointers)
    assert view.between("alpha", "beta") == view.between("beta", "alpha")
    assert set(view.between("alpha", "beta")) == set(bank.pointers)
    assert calls == ["alpha", "beta"]
    meta["topics"][0]["examples"][0].clear()
    assert view.describe()["topics"][0]["examples"][0] == a[0].to_dict()
    assert session.survey(["beta", "same"]).describe()["tied"] == 12
    paths = {s: tmp_path / ("source" + s) for s in data}
    for s, path in paths.items():
        path.write_bytes(data[s])
    assert view.read(OpenLedger(paths, 1, 512), "alpha")[0][0] == a[0]
    ledger = OpenLedger(paths, 2, 512)
    pending = view.read(ledger, "alpha", also="beta", stream=True)
    assert ledger.calls == 0 and next(pending)[0] == view.between("alpha", "beta")[0]
    loaded.maintain(withdraw_sources=["0"], persist_dir=tmp_path)
    with pytest.raises(RuntimeError, match="generation"):
        next(pending)
    assert ledger.calls == 1
    for op in (view.describe, lambda: view.members("alpha"), lambda: view.between("alpha", "beta")):
        with pytest.raises(RuntimeError, match="generation"):
            op()


def test_sensitivity_matches_separate_surveys_and_reuses_scores(tmp_path):
    data = {str(i): f"Source {i}".encode() for i in range(16)}
    atlas = Atlas()
    atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=tmp_path)
    rows = np.random.default_rng(22).normal(size=(16, 4096)).astype(np.float32)
    bank = SourceMap(prepare(atlas, tmp_path, data, lambda _: rows))
    calls = []

    def query(t):
        calls.append(t)
        return rows[0 if t == "alias" else int(t)]

    session = MapSession(bank, query)
    focus = ["0", "1", "2"]
    rivals = [["3", "4"], ["5"], ["alias"]]
    topics = focus + sum(rivals, [])
    survey = session.survey(topics)
    result = json.loads(json.dumps(survey.sensitivity(focus, rivals, examples=3)))
    assert calls == topics
    assert survey.sensitivity(["0"], [["alias"]])["never"] == len(data)
    assert survey.sensitivity(focus, rivals, examples=0)["disputed_examples"] == []
    assert calls == topics
    sets = [[set(session.survey([t, *r]).members(t)) for r in rivals] for t in focus]
    assert result["assigned"] == [[len(s) for s in row] for row in sets]
    all_sets = sum(sets, [])
    always = set.intersection(*all_sets)
    sometimes = set.union(*all_sets) - always
    assert result["always"] == len(always)
    assert result["sometimes"] == len(sometimes)
    assert result["never"] == len(data) - len(always) - len(sometimes)
    assert result["phrasing_changes"] + result["menu_changes"] - result["both_changes"] == len(sometimes)
    for key, pool in [("consistent_examples", always), ("disputed_examples", sometimes)]:
        assert len(result[key]) == min(len(pool), 3)
        assert all(p in [item.to_dict() for item in pool] for p in result[key])
    for f, m in [([], rivals), ("0", rivals), (focus, []), (focus, [["1"]]),
                 (focus, [["3", "4"], ["4", "3"]]), (focus, ["3"]), (focus, [["x"]])]:
        with pytest.raises(ValueError):
            survey.sensitivity(f, m)
    atlas.maintain(withdraw_sources=["0"], persist_dir=tmp_path)
    with pytest.raises(RuntimeError, match="generation"):
        survey.sensitivity(focus, rivals)
