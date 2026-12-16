import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from atlas.benchmarks.portable_residual import Refinement, export
from atlas.benchmarks.portable_subspace import Subspace, build


def test_refinement_reconstructs_ordered_gathers_and_checks_parent():
    rng = np.random.default_rng(7)
    rows = rng.standard_normal((280, 4096), dtype=np.float32)
    rows /= np.linalg.norm(rows, axis=1, keepdims=True)
    pin = "ab"*32
    blob, digest = build(rows, bank_digest=pin)
    index = Subspace(blob, digest=digest, bank_digest=pin)
    other, receipt = build(rows, bank_digest=pin, random=True)
    wrong = Subspace(other, digest=receipt, bank_digest=pin)
    ids = [12, 1, 279, 12]
    for residual in (False, True):
        raw, sha = export(index, rows, bank_digest=pin, residual=residual)
        reader = Refinement(index, raw, digest=sha)
        assert reader.packed.nbytes + reader.scales.nbytes == len(rows)*2304
        x = reader.gather(ids)
        assert np.all((x*rows[ids]).sum(1) > .98)
        np.testing.assert_allclose(x, reader.gather(np.arange(len(rows)))[ids], atol=1e-6)
        with pytest.raises(ValueError):
            reader.gather([-1])
        if residual:
            with pytest.raises(ValueError):
                Refinement(wrong, raw, digest=sha)
        else:
            np.testing.assert_array_equal(Refinement(wrong, raw, digest=sha).gather(ids), x)
        with pytest.raises(ValueError):
            Refinement(SimpleNamespace(bank_digest="cd"*32, count=len(rows)), raw, digest=sha)
        with pytest.raises(ValueError):
            Refinement(index, raw[:-1], digest=sha)
    with pytest.raises(ValueError):
        export(index, rows, bank_digest="ff"*32)


def test_refinement_replay_matches_references():
    root = Path(__file__).resolve().parents[1]/"benchmarks"
    with (root/"portable_residual.csv").open() as f, (root/"portable_subspace.csv").open() as g, (
            root/"portable_transfer.csv").open() as h:
        for row, prior, transfer in zip(*map(csv.DictReader, (f, g, h)), strict=True):
            for key in ("panel", "ordinal", "changed_target"):
                assert row[key] == prior[key] == transfer[key]
            for key in ("pool", "full", "calls", "bytes"):
                assert row["fixed_float_"+key] == transfer["links_"+key]
            for name in ("float", "block", "residual"):
                assert row["plain_"+name+"_pool"] == prior["resume_pool"]
            for key in row:
                if key.endswith("_full"):
                    arm = key[:-5]
                    assert int(row[arm+"_calls"]) <= 8
                    assert int(row[arm+"_bytes"]) <= 4096
                    assert int(row[key]) <= int(row[arm+"_pool"]) <= 1-int(row["changed_target"])
