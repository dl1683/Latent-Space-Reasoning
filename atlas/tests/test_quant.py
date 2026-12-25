"""Unit-norm INT8 storage and the INT8 cosine kernel (ONNX MatMulInteger with a NumPy fallback)."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from atlas import quant
from atlas.quant import dequantize_unit_int8, int8_cosine_scores, quantize_unit_int8, validate_unit_int8_chunk


def test_roundtrip_is_unit_norm_and_idempotent():
    X = np.random.default_rng(1).standard_normal((50, 33)).astype(np.float32)
    X[7] = 0.0
    Q, inv = quantize_unit_int8(X)
    assert (Q.dtype, inv.dtype, float(inv[7]), bool(Q[7].any())) == (np.int8, np.float32, 0.0, False)
    Xh = dequantize_unit_int8(Q, inv)
    np.testing.assert_allclose(np.delete(np.linalg.norm(Xh.astype(np.float64), axis=1), 7), 1.0, atol=1e-6)
    cos = np.sum(Xh * X, axis=1) / np.maximum(np.linalg.norm(X, axis=1), 1e-30)
    assert np.delete(cos, 7).min() > 0.999
    q2, i2 = quantize_unit_int8(Xh[3])
    np.testing.assert_array_equal(q2, Q[3])
    assert np.float32(i2) == inv[3]


def test_tampered_or_non_finite_codes_are_rejected():
    Q, inv = quantize_unit_int8(np.random.default_rng(3).standard_normal((6, 8)))
    validate_unit_int8_chunk(Q, inv)
    low = Q.copy()
    low[0, 0] = -128
    row = np.array([[127, 0]], np.int8)
    for codes, scale in ((low, inv), (row, np.array([1.0], np.float32)), (row, np.array([np.nan], np.float32)),
                         (np.zeros((1, 2), np.int8), np.array([0.5], np.float32)), (Q.astype(np.int16), inv)):
        with pytest.raises(ValueError):
            validate_unit_int8_chunk(codes, scale)
    with pytest.raises(ValueError):
        quantize_unit_int8(np.array([1.0, np.nan]))


def test_onnx_and_numpy_kernels_match_float64():
    rng = np.random.default_rng(4)
    Q, inv = quantize_unit_int8(rng.standard_normal((3000, 384)).astype(np.float32))
    q = rng.standard_normal(384).astype(np.float32)
    ref = (Q.astype(np.float64) @ q.astype(np.float64)) * inv
    atol = 1e-5 * float(np.linalg.norm(q))
    assert quant._ort_session() is not None
    np.testing.assert_allclose(int8_cosine_scores(Q, inv, q), ref, rtol=0, atol=atol)
    np.testing.assert_allclose(int8_cosine_scores(Q, inv, q, force_numpy=True), ref, rtol=0, atol=atol)
    rows = np.array([17, 3, 3, 2999, 0], dtype=np.int64)
    np.testing.assert_allclose(int8_cosine_scores(Q, inv, q, row_ids=rows), ref[rows], rtol=0, atol=atol)


def test_serving_imports_stay_light():
    code = ("import sys, atlas, atlas.cli, atlas.mcp_orient\n"
            "print([m for m in ('onnxruntime', 'onnx', 'torch', 'transformers') if m in sys.modules])")
    out = subprocess.run([sys.executable, "-B", "-c", code], cwd=Path(quant.__file__).parents[1],
                         capture_output=True, text=True)
    assert (out.returncode, out.stdout.strip()) == (0, "[]"), out.stderr
