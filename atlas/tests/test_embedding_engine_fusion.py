import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from atlas.benchmarks.embedding_engine_fusion import Cached, _read, expand


def test_heading_votes_preserve_prefix_and_skip_seen_sources():
    graph = csr_matrix(([.8, .5, .95, .7, 1.], ([0, 0, 1, 2, 3], [5, 6, 6, 7, 1])), shape=(8, 8))
    assert expand(list(range(6)), graph) == [0, 1, 2, 3, 6, 5, 4]


def test_cached_query_has_no_inference_fallback():
    cache = Cached({}, {"query": np.ones(4096, dtype=np.float32)})
    assert cache.encode_queries(["query"]).shape == (1, 4096)
    with pytest.raises(ValueError):
        cache.encode_queries(["query", "automatic extra facet"])
    with pytest.raises(KeyError):
        cache.encode_queries(["unknown"])


def test_ledger_rejects_changed_bytes(tmp_path):
    p = SimpleNamespace(source_id="a", byte_end=4, sha256="0"*64)
    path = tmp_path/"a"
    path.write_bytes(b"data")
    with pytest.raises(RuntimeError, match="unverified"):
        _read([0], [p], {"a": path}, 1, 4)


def test_engine_receipts_match_panel_and_costs():
    folder = Path(__file__).resolve().parents[1]/"benchmarks"

    def load(name):
        with (folder/name).open() as f:
            return list(csv.DictReader(f))

    rows = load("embedding_engine_fusion.csv")
    assert len(rows) == 720
    for r, old in zip(rows, load("portable_search_value.csv"), strict=True):
        for key in ("panel", "ordinal", "changed_target"):
            assert r[key] == old[key]
        for mode in ("rrf", "bounded_rrf"):
            for field, cap in (("calls", 8), ("bytes", 4096)):
                assert 0 < int(r[mode+"_links_"+field]) <= int(r[mode+"_"+field]) <= cap
            assert int(r[mode+"_pool"]) <= int(r[mode+"_links_pool"])
            for arm in (mode, mode+"_links"):
                assert int(r[arm+"_full"]) <= int(r[arm+"_pool"]) <= 1-int(r["changed_target"])
