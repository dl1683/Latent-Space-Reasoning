import numpy as np
import pytest
from scipy.sparse import csr_matrix

from atlas.benchmarks.embedding_question_projection import Projection, context, evaluate


def test_fixed_fit_uses_graph_only_in_joint_maps():
    rng = np.random.default_rng(27)
    rows = rng.normal(size=(12, 4096))
    q = rng.normal(size=(4, 4096))
    links = csr_matrix(([1, 2, 1], ([0, 2, 3], [1, 3, 4])), shape=(12, 12))
    targets = [{0, 1}, {3, 4}, {6, 7}, {8, 9}]
    plain, joint = [Projection.fit(rows, links, q, targets, joint=j) for j in (False, True)]
    assert plain.keys.shape == (8, 4096)
    assert joint.keys.shape == (8, 8192)
    blank = csr_matrix(links.shape)
    assert np.array_equal(plain.build(rows, links), plain.build(rows, blank))
    active = joint.build(rows, links)
    assert not np.allclose(active[:5], joint.build(rows, blank)[:5])
    assert np.allclose(active[5:], joint.build(rows, blank)[5:])
    assert np.allclose(np.linalg.norm(active, axis=1), 1)
    perm = rng.permutation(12)
    restored = joint.build(rows[perm], links[perm][:, perm])[np.argsort(perm)]
    assert np.allclose(restored, active, atol=1e-6)
    assert np.isfinite(context(rows, blank)).all()
    with pytest.raises(ValueError, match="outside"):
        Projection.fit(rows, links, q[:1], [{-1}], joint=True)


def test_read_budget_and_held_out_labels_do_not_change_proposals():
    rng = np.random.default_rng(12)
    rows = rng.normal(size=(12, 4096))
    q = rng.normal(size=(2, 4096))
    links = csr_matrix(([1], ([0], [1])), shape=(12, 12))
    models = [Projection.fit(rows, links, q, [{1, 2}, {3, 4}], joint=j) for j in (False, True)]
    other = rng.normal(size=(12, 4096))
    data = [b"x"*(120+i*72) for i in range(len(other))]
    test = (data, other, links, rng.normal(size=(1, 4096)))
    a, = evaluate(models, (*test, [set(range(12))]))
    b, = evaluate(models, (*test, [set()]))
    for arm in ("question", "endpoint", "centered", "plain", "joint", "permuted"):
        assert a[arm] == 0 and b[arm] == 1
        assert a[arm+"_opens"] == b[arm+"_opens"] <= 8
        assert a[arm+"_bytes"] == b[arm+"_bytes"] <= a["question_bytes"] <= 4096
