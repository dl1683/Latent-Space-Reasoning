import numpy as np
import pytest

from atlas.benchmarks.embedding_fourth import _next, compare, read
from atlas.benchmarks.embedding_map_session import MapSession
from atlas.benchmarks.embedding_source_map import SourceMap, prepare
from atlas.benchmarks.embedding_two_leads import compare_reads
from atlas.benchmarks.verified_opens import OpenLedger
from atlas.engine import Atlas


def test_fourth_read_distinguishes_connected_and_unpaired_sources(tmp_path):
    data = {"a": b"Early Destination and First Link", "b": b"First Link\ncontent",
            "c": b"the remaining title is Second Link", "d": b"Early Destination\ncontent",
            "e": b"Second Link\nmore content here"}
    paths = {s: tmp_path / s for s in data}
    for s, path in paths.items():
        path.write_bytes(data[s])
    directory = tmp_path / "index"
    atlas = Atlas()
    atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=directory)
    rows = np.random.default_rng(628).normal(size=(5, 4096)).astype(np.float32)
    bank = SourceMap(prepare(atlas, directory, data, lambda _: rows))
    a, b, c, d, e = bank.pointers
    session = MapSession(bank, lambda _: rows[2], search=lambda _: [a, b, c, d])
    request = session.plan("probe", search_only=True, max_calls=4, max_bytes=512)
    result = compare(bank, request, rows[2], paths)
    prior = compare_reads(bank, request, rows[2], paths, policies=("combined",))
    assert result["combined"] == prior["combined"]
    assert [s for s, *_ in result["unpaired"]] == list("abce")
    assert result["any"] == result["paired"] == result["combined"]
    opened = [(p, data[p.source_id]) for p in (a, b, c)]
    assert _next(bank, opened, len(data["e"]) - 1, "unpaired") is None
    assert _next(bank, opened, len(data["e"]), "unpaired") == e
    assert _next(bank, [opened[0]] * 3, 512, "unpaired") is None
    ledger = OpenLedger(paths, 4, 512)
    early = read(bank, request, rows[2], ledger, stop=lambda prefix: len(prefix) == 3)
    assert len(early) == ledger.verified == 3
    with pytest.raises(ValueError, match="limits"):
        read(bank, request, rows[2], OpenLedger(paths, 4, 511))
    calls = []
    live = MapSession(bank, lambda q: calls.append(q) or rows[2], search=lambda _: [a, b, c, d])
    actual = live.read_fourth("probe", OpenLedger(paths, 4, 512))
    assert calls == ["probe"]
    expected = read(bank, live.plan("probe", max_calls=4, max_bytes=512),
                    rows[2], OpenLedger(paths, 4, 512))
    assert actual == expected
    paths["e"].write_bytes(b"invalid")
    with pytest.raises(RuntimeError, match="unverified"):
        read(bank, request, rows[2], OpenLedger(paths, 4, 512))
