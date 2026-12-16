import numpy as np
import pytest

from atlas.benchmarks.portable_corpus_basis import CorpusBasis, audit, propose
from atlas.benchmarks.portable_directory import _unit


def test_follow_both_sources_and_match_the_prefix_cost():
    from types import SimpleNamespace
    from atlas.benchmarks.portable_corpus_basis import follow_pair

    directory = SimpleNamespace(plan=lambda order, sizes: list(order),
                                indptr=np.array([0, 1, 3, 3, 3, 3, 3]),
                                indices=np.array([5, 5, 4]))
    order = np.arange(6)
    sizes = [1, 1, 1, 1, 1, 2]
    assert follow_pair(directory, order, sizes, 2) == [0, 1, 5, 4, 2, 3]
    assert follow_pair(directory, order, sizes, 2, match_at=4) == [0, 1, 2, 3]
    assert follow_pair(directory, order, [1]*6, 2, match_at=4) == [0, 1, 5, 4]
    with pytest.raises(ValueError):
        follow_pair(directory, order, sizes, 2, match_at=9)


def test_projection_finds_four_positive_components_and_skips_duplicates():
    a, b, c, d = np.eye(4, 4096, dtype=np.float32)
    x = _unit(np.stack([4*a+3*b+2*c+d, a, a, -b, d, b, c]))
    assert propose(x) == [0, 4, 5, 3]
    assert propose(x[:4]) == [0, 1]
    with pytest.raises(ValueError):
        propose(x[:2])


def test_shared_basis_and_verified_prefixes():
    rng = np.random.default_rng(10)
    rows = rng.normal(size=(130, 4096)).astype(np.float32)
    basis = CorpusBasis.fit(rows)
    assert basis.axes.shape == (4096, 64)
    assert np.all((basis.scale > 0) & (basis.scale <= 1))
    np.testing.assert_allclose(np.linalg.norm(basis.transform(rows), axis=1), 1, atol=1e-5)
    with pytest.raises(ValueError):
        CorpusBasis.fit(np.ones_like(rows))
    with pytest.raises(ValueError):
        CorpusBasis.fit(rows[:64])
    data = [str(i).encode() for i in range(len(rows))]
    q = 4*rows[0]+3*rows[1]+2*rows[2]+rows[3]
    result, = audit({"test": (data, rows, None, q[None], [{0, 1, 2, 3}])})
    assert result["independent_hits"] == 2
    assert result["independent4_full"] == 1
    for name in ("independent", "local", "centered", "shuffled", "shrunk"):
        assert result[name+"8_calls"] <= 8
        assert result[name+"_bytes"] <= result[name+"4_bytes"] <= result[name+"8_bytes"] <= 4096
