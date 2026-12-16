import csv
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from atlas.benchmarks.embedding_engine_matched import comparison
from atlas.snapshot import Pointer


def test_control_budget_applies_even_when_other_sources_are_longer(tmp_path):
    raw = [str(i).encode()+b" "*20*(i >= 16) for i in range(150)]
    data = {sha256(body).hexdigest(): body for body in raw}
    rng = np.random.default_rng(442)
    docs = {body.decode(): rng.standard_normal(4096, dtype=np.float32) for body in raw}
    pointers = [Pointer(i, k, "1", 0, len(data[k]), k, 1, 1) for i, k in enumerate(data)]
    paths = {k: tmp_path/str(i) for i, k in enumerate(data)}
    for k, path in paths.items():
        path.write_bytes(data[k])
    compare = comparison(pointers, data, docs, csr_matrix((len(raw), len(raw))))
    orders = dict(rrf=list(range(16)), bounded_rrf=list(range(16, 32)))
    r = compare(docs[raw[20].decode()], orders, paths, {20}, False)
    assert r["base_bytes"] == 8
    assert r["bounded_pool"] == 1 and r["bounded_full"] == 0
    for arm in ("bounded", "reorder", "index", "hybrid"):
        assert r[arm+"_bytes"] <= 8


def test_replayed_controls_and_per_query_caps():
    def load(name):
        path = Path(__file__).resolve().parents[1]/"benchmarks"/f"embedding_engine_{name}.csv"
        with path.open() as f:
            return list(csv.DictReader(f))

    rows = load("matched")
    assert len(rows) == 720
    for r, ref in zip(rows, load("fusion"), strict=True):
        for k in ("panel", "ordinal", "changed_target"):
            assert r[k] == ref[k]
        for field in ("pool", "full", "calls", "bytes"):
            assert r["base_"+field] == ref["rrf_"+field]
            assert r["base_links_"+field] == ref["rrf_links_"+field]
        assert r["reorder_pool"] == r["bounded_pool"] == ref["bounded_rrf_pool"]
        assert r["bounded_links_pool"] == ref["bounded_rrf_links_pool"]
        for arm in ("base_links", "bounded", "bounded_links", "reorder", "index", "hybrid"):
            assert int(r[arm+"_full"]) <= int(r[arm+"_pool"]) <= 1-int(r["changed_target"])
            for cost in ("calls", "bytes"):
                assert int(r[arm+"_"+cost]) <= int(r["base_"+cost])
