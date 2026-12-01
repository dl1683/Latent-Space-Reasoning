from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from packed_bank import PackedBank


def fixture():
    rng = np.random.default_rng(371)
    grid = rng.normal(size=(22, 12, 384)).astype(np.float32)
    mask = np.zeros(264, dtype=bool)
    mask[rng.choice(264, 102, replace=False)] = True
    return grid, mask.reshape(22, 12), rng.normal(size=(5, 384)).astype(np.float32)


def test_valid_logits_and_schema_order():
    grid, mask, labels = fixture()
    pins = dict(world_pin="world-a", model_pin="model-a")
    bank = PackedBank.pack(grid, mask, **pins)
    expected = (grid.reshape(-1, 384) @ labels.T)[mask.ravel()]
    np.testing.assert_allclose(bank.score(labels, **pins), expected, rtol=1e-5, atol=1e-5)
    perm = [4, 2, 0, 3, 1]
    np.testing.assert_allclose(bank.score(labels[perm], **pins), expected[:, perm],
                               rtol=1e-5, atol=1e-5)
    assert bank.vectors.shape == (102, 384)
    np.testing.assert_array_equal(bank.positions, np.flatnonzero(mask))
    assert bank.vectors.nbytes + bank.positions.nbytes == 157488
    assert not bank.vectors.flags.writeable


def test_source_free_restart_and_pins(tmp_path):
    grid, mask, labels = fixture()
    pins = dict(world_pin="world-a", model_pin="model-a")
    bank = PackedBank.pack(grid, mask, **pins)
    path = tmp_path / "bank.npz"
    digest = bank.save(path)
    np.save(tmp_path / "labels.npy", labels)
    np.save(tmp_path / "expected.npy", bank.score(labels, **pins))
    script = """import numpy as np, sys
from packed_bank import PackedBank
b = PackedBank.load(sys.argv[1], artifact_sha256=sys.argv[2], world_pin='world-a', model_pin='model-a')
p = np.load(sys.argv[3], allow_pickle=False)
np.testing.assert_array_equal(b.score(p, world_pin='world-a', model_pin='model-a'), np.load(sys.argv[4], allow_pickle=False))
"""
    subprocess.run([sys.executable, "-c", script, str(path), digest,
                    str(tmp_path / "labels.npy"), str(tmp_path / "expected.npy")],
                   cwd=Path(__file__).parent, check=True)
    with pytest.raises(ValueError, match="Stale"):
        PackedBank.load(path, artifact_sha256=digest, world_pin="world-b", model_pin="model-a")
    with pytest.raises(ValueError, match="Stale"):
        bank.score(labels, world_pin="world-a", model_pin="model-b")
    with pytest.raises(FileExistsError):
        bank.save(path)
    path.write_bytes(path.read_bytes() + b"tampered")
    with pytest.raises(ValueError, match="hash mismatch"):
        PackedBank.load(path, artifact_sha256=digest, **pins)


def test_invalid_inputs_refuse():
    grid, mask, labels = fixture()
    pins = dict(world_pin="world-a", model_pin="model-a")
    bank = PackedBank.pack(grid, mask, **pins)
    with pytest.raises(ValueError):
        PackedBank.pack(grid, mask.astype(np.int8), **pins)
    with pytest.raises(ValueError):
        PackedBank.pack(grid, np.zeros_like(mask), **pins)
    with pytest.raises(ValueError):
        bank.score(labels[:, :-1], **pins)
    with pytest.raises(ValueError):
        bank.score(np.full_like(labels, np.nan), **pins)
