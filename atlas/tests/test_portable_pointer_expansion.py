import numpy as np
import pytest
from scipy.sparse import csr_matrix

from atlas.benchmarks.portable_pointer_expansion import discoveries, expand


def test_pointer_artifact_standalone_and_pinned(tmp_path):
    import subprocess
    import sys
    from pathlib import Path
    from types import SimpleNamespace
    from atlas.benchmarks import portable_pointers as pp

    links = csr_matrix(([.3, .9, .2], ([0, 0, 1], [7, 8, 9])), shape=(10, 10))
    keys = tuple(map(str, range(10)))
    graph = SimpleNamespace(links=links, digests=keys)
    bank = "a"*64
    blob, pin = pp.build(graph, bank_digest=bank, source_digests=keys)
    with pytest.raises(ValueError):
        pp.build(graph, bank_digest=bank, source_digests=keys[::-1])
    with pytest.raises(ValueError):
        pp.Pointers(blob, digest=pin, bank_digest="b"*64, count=10)
    with pytest.raises(ValueError):
        pp.Pointers(blob[:-1], digest=pin, bank_digest=bank, count=10)
    reader = pp.Pointers(blob, digest=pin, bank_digest=bank, count=10)
    assert len(blob) == 44 + 10*64
    assert list(reader.neighbors(0)) == [8, 7]
    with pytest.raises(ValueError):
        reader.extend([0, 0], [1]*10)
    path = tmp_path / "pointers.bin"
    path.write_bytes(blob)
    script = f"""
import runpy
from pathlib import Path
reader = runpy.run_path({str(Path(pp.__file__).resolve())!r})["Pointers"]
ptr = reader(Path({str(path)!r}).read_bytes(), digest={pin!r}, bank_digest={bank!r}, count=10)
assert ptr.extend(range(8), [1]*10) == [0, 1, 2, 3, 8, 9, 4, 5]
"""
    subprocess.run([sys.executable, "-I", "-S", "-c", script], check=True)


def test_outside_pointers_and_prefix_protection():
    graph = csr_matrix(([.3, .7, .2, .6], ([0, 0, 1, 1], [3, 8, 8, 9])), shape=(10, 10))
    plan = list(range(8))
    sizes = [1]*8 + [4, 2]
    assert expand(plan, sizes, graph) == [0, 1, 8, 9, 2, 3, 4, 5]
    assert expand(plan, sizes, graph, pool=set(plan)) == [0, 1, 3, 2, 4, 5, 6, 7]
    assert expand(plan, sizes, graph, policy="lead") == [0, 8, 3, 1, 2, 4, 5, 6]
    assert expand(plan, sizes, graph, policy="delayed") == [0, 1, 2, 3, 8, 9, 4, 5]
    assert expand(plan, sizes, graph, policy="delayed", matched=True) == [0, 1, 2, 3, 8]
    assert expand(plan[:2], sizes, graph, matched=True) == plan[:2]
    assert expand([], sizes, graph) == []
    with pytest.raises(ValueError):
        expand(plan, sizes[:-1], graph)
    with pytest.raises(ValueError):
        expand(plan, sizes, graph, policy="other")


def test_matched_budget_skips_oversized_and_duplicate_destinations():
    graph = csr_matrix(([.2, .9, .8], ([0, 0, 1], [8, 9, 8])), shape=(10, 10))
    sizes = [1]*9 + [4096]
    plan = list(range(8))
    assert expand(plan, sizes, graph, matched=True) == [0, 1, 8, 2, 3, 4, 5, 6]
    assert expand(plan, sizes, graph, permutation=np.arange(10)) == expand(plan, sizes, graph)


def test_anchor_controls_keep_prefix_and_skip_previous_proposal():
    from types import SimpleNamespace
    from atlas.benchmarks.portable_pointer_expansion import _anchor_controls

    links = csr_matrix(([.8, .3, .6, .1], ([0, 0, 1, 1], [8, 9, 10, 11])), shape=(12, 12))
    graph = SimpleNamespace(links=links, permutation=np.arange(12)[::-1])
    plan = list(range(8))
    arms = _anchor_controls(plan, [1]*12, graph, set(plan))
    assert all(p[:4] == plan[:4] and len(p) == 8 for p in arms.values())
    assert arms["inside"] == arms["shuffled"] == plan
    assert arms["first"][4:6] == [8, 4]
    assert arms["second"][4:6] == [10, 4]
    assert arms["aa"][4:6] == [8, 9]
    assert arms["bb"][4:6] == [10, 11]
    assert arms["ab"][4:6] == [8, 10]
    assert arms["ba"][4:6] == [10, 8]
    for bad in ((2,), (-1,), (0, 1, 0)):
        with pytest.raises(ValueError):
            expand(plan, [1]*12, links, policy="delayed", anchors=bad)


def test_credit_only_full_budget_discoveries():
    row = dict(panel="p", ordinal=0, supports=2, lead_hit=1, in_pool=1,
               base4_full=0, matched4_full=0, base4_calls=4, matched4_calls=4,
               base4_bytes=12, matched4_bytes=12, base8_calls=8, matched8_calls=7,
               base8_bytes=24, matched8_bytes=22, base8_full=0, matched8_full=1)
    prior = dict(panel="p", ordinal="0", supports=2, missing="0", dense_8=1, joint_8=0, base_8=0)
    result, = discoveries([row], [prior])
    assert result["gain"] == 1 and result["new_vs_union"] == 0
    prior["dense_8"] = 0
    result, = discoveries([row], [prior])
    assert result["new_vs_union"] == 1
    with pytest.raises(ValueError):
        list(discoveries([dict(row, matched8_calls=9)], [prior]))
