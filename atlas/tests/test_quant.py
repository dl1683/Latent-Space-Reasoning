"""Unit-norm INT8 storage and the INT8 cosine kernel (ONNX MatMulInteger + NumPy fallback)."""
import subprocess
import sys
import tempfile
import threading
import unittest
import unittest.mock
from pathlib import Path

import numpy as np

from atlas import quant
from atlas.quant import (
    INT8_ORT_MAX_DIM,
    Int8UnitRows,
    dequantize_unit_int8,
    int8_cosine_scores,
    quantize_unit_int8,
    validate_unit_int8_chunk,
)


def _ref(Q, inv, q):
    return (Q.astype(np.float64) @ np.asarray(q, dtype=np.float64)) * inv.astype(np.float64)


class QuantizeTests(unittest.TestCase):
    def test_roundtrip_unit_norm_and_shapes(self):
        rng = np.random.default_rng(1)
        X = rng.standard_normal((50, 33)).astype(np.float32)
        X[7] = 0.0
        Q, inv = quantize_unit_int8(X)
        self.assertEqual((Q.dtype, inv.dtype, Q.shape, inv.shape), (np.int8, np.float32, (50, 33), (50,)))
        self.assertTrue(Q.flags.c_contiguous)
        self.assertGreaterEqual(int(Q.min()), -127)
        self.assertEqual(float(inv[7]), 0.0)
        self.assertFalse(Q[7].any())
        Xh = dequantize_unit_int8(Q, inv)
        norms = np.linalg.norm(Xh.astype(np.float64), axis=1)
        np.testing.assert_allclose(np.delete(norms, 7), 1.0, atol=1e-6)
        cos = np.sum(Xh * X, axis=1) / np.maximum(np.linalg.norm(X, axis=1), 1e-30)
        self.assertGreater(float(np.delete(cos, 7).min()), 0.999)
        validate_unit_int8_chunk(Q, inv)
        q1, i1 = quantize_unit_int8(X[3])
        np.testing.assert_array_equal(q1, Q[3])
        self.assertEqual(np.float32(i1), inv[3])
        # Re-quantizing a decoded row reproduces the identical codes and scale (idempotent).
        q2, i2 = quantize_unit_int8(Xh[3])
        np.testing.assert_array_equal(q2, Q[3])
        self.assertEqual(np.float32(i2), inv[3])

    def test_float64_decode_is_exact_canonical_form(self):
        Q, inv = quantize_unit_int8(np.random.default_rng(2).standard_normal((4, 9)))
        d64 = dequantize_unit_int8(Q, inv, dtype=np.float64)
        for i in range(4):
            np.testing.assert_array_equal(d64[i], Q[i].astype(np.float64) * float(inv[i]))

    def test_rejects_non_finite(self):
        with self.assertRaises(ValueError):
            quantize_unit_int8(np.array([1.0, np.nan]))
        with self.assertRaises(ValueError):
            quantize_unit_int8(np.array([[1.0, np.inf]]))

    def test_validate_rejects_tampering(self):
        Q, inv = quantize_unit_int8(np.random.default_rng(3).standard_normal((6, 8)))
        bad = Q.copy()
        bad[0, 0] = -128
        with self.assertRaises(ValueError):
            validate_unit_int8_chunk(bad, inv)
        with self.assertRaises(ValueError):  # [127, 0] carries 1/127, never 1.0
            validate_unit_int8_chunk(np.array([[127, 0]], np.int8), np.array([1.0], np.float32))
        validate_unit_int8_chunk(np.array([[127, 0]], np.int8), np.array([1 / 127], np.float32))
        with self.assertRaises(ValueError):  # a zero row must carry inv_norm 0
            validate_unit_int8_chunk(np.zeros((1, 2), np.int8), np.array([0.5], np.float32))
        for v in (np.nan, np.inf, -0.1):
            with self.assertRaises(ValueError):
                validate_unit_int8_chunk(np.array([[127, 0]], np.int8), np.array([v], np.float32))
        with self.assertRaises(ValueError):
            validate_unit_int8_chunk(Q.astype(np.int16), inv)
        with self.assertRaises(ValueError):
            validate_unit_int8_chunk(Q, inv.astype(np.float64))
        with self.assertRaises(ValueError):
            dequantize_unit_int8(bad, inv, validate=True)


class CosineKernelTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(4)
        self.Q, self.inv = quantize_unit_int8(rng.standard_normal((3000, 384)).astype(np.float32))
        self.q = rng.standard_normal(384).astype(np.float32)
        self.q /= np.linalg.norm(self.q)

    def test_ort_and_numpy_parity(self):
        self.assertIsNotNone(quant._ort_session(), "onnxruntime MatMulInteger session must be available")
        ref = _ref(self.Q, self.inv, self.q)
        fast = int8_cosine_scores(self.Q, self.inv, self.q)
        slow = int8_cosine_scores(self.Q, self.inv, self.q, force_numpy=True)
        for out in (fast, slow):
            self.assertEqual((out.dtype, out.shape), (np.float32, (3000,)))
            self.assertLess(float(np.abs(out - ref).max()), 1e-5)
        self.assertLess(float(np.abs(slow - (self.Q.astype(np.float32) @ self.q) * self.inv).max()), 1e-5)

    def test_raw_query_scales_by_norm(self):
        q = self.q * np.float32(3.5)
        out = int8_cosine_scores(self.Q, self.inv, q)
        self.assertLess(float(np.abs(out - _ref(self.Q, self.inv, q)).max()), 3.5e-5)

    def test_edge_cases(self):
        Q, inv, q = self.Q, self.inv, self.q
        self.assertEqual(int8_cosine_scores(Q[:0], inv[:0], q).shape, (0,))
        self.assertEqual(int8_cosine_scores(Q, inv, q, row_ids=np.zeros(0, np.int64)).shape, (0,))
        one = int8_cosine_scores(Q[:1].copy(), inv[:1].copy(), q)
        self.assertLess(abs(float(one[0]) - float(_ref(Q[:1], inv[:1], q)[0])), 1e-5)
        z = int8_cosine_scores(Q, inv, np.zeros(384, np.float32))
        self.assertEqual((z.dtype, float(np.abs(z).max())), (np.float32, 0.0))
        # A query exactly representable by its first INT8 column: zero residual (s2 = 0).
        e = np.zeros(384, np.float32)
        e[5] = 1.0
        np.testing.assert_allclose(int8_cosine_scores(Q, inv, e), (Q[:, 5] * inv), atol=1e-7)
        # Subnormal-scale and huge finite queries normalize safely in float64.
        tiny = int8_cosine_scores(Q, inv, (q * 1e-35).astype(np.float32))
        np.testing.assert_allclose(tiny / np.float32(1e-35), _ref(Q, inv, q), atol=2e-5)
        huge = int8_cosine_scores(Q, inv, (q * 1e30).astype(np.float32))
        np.testing.assert_allclose(huge / 1e30, _ref(Q, inv, q), atol=2e-5)
        with self.assertRaises(OverflowError):
            int8_cosine_scores(Q, inv, np.full(384, 3e38, np.float32))

    def test_row_ids_keep_order_and_duplicates(self):
        rid = np.array([17, 3, 3, 2999, 0, 17], dtype=np.int64)
        out = int8_cosine_scores(self.Q, self.inv, self.q, row_ids=rid)
        self.assertLess(float(np.abs(out - _ref(self.Q, self.inv, self.q)[rid]).max()), 1e-5)
        self.assertEqual(out[1], out[2])
        with self.assertRaises(ValueError):
            int8_cosine_scores(self.Q, self.inv, self.q, row_ids=np.array([3000]))
        with self.assertRaises(ValueError):
            int8_cosine_scores(self.Q, self.inv, self.q, row_ids=np.array([-1]))
        with self.assertRaises(ValueError):
            int8_cosine_scores(self.Q, self.inv, self.q, row_ids=np.array([0.0]))

    def test_strict_input_validation(self):
        Q, inv, q = self.Q, self.inv, self.q
        bad_calls = [
            (Q.astype(np.int16), inv, q), (Q[0], inv, q), (Q[:, :0], inv, q[:0]),
            (Q, inv.astype(np.float64), q), (Q, inv[:-1], q), (Q, inv[:, None], q),
            (Q, np.where(np.arange(3000) == 0, np.float32(np.nan), inv).astype(np.float32), q),
            (Q, -inv, q), (Q, inv, q[:-1]), (Q, inv, q[None, :]),
            (Q, inv, np.where(np.arange(384) == 0, np.inf, q)),
        ]
        for args in bad_calls:
            with self.assertRaises(ValueError):
                int8_cosine_scores(*args)

    def test_orthogonal_row_against_near_max_query_is_zero(self):
        # ||q|| = 2.4e308 overflows float64, but the scaled norm never does: an orthogonal row is
        # exactly 0 on both backends, while a non-orthogonal row overflows float32 and fails closed.
        Q = np.array([[0, 0, 127], [127, 0, 0]], np.int8)
        inv = np.full(2, np.float32(1 / 127))
        q = np.array([1.7e308, 1.7e308, 0.0])
        for force in (False, True):
            with self.subTest(force_numpy=force):
                out = int8_cosine_scores(Q[:1].copy(), inv[:1].copy(), q, force_numpy=force)
                self.assertEqual((out.dtype, out.tolist()), (np.float32, [0.0]))
                with self.assertRaises(OverflowError):
                    int8_cosine_scores(Q, inv, q, force_numpy=force)

    def test_subnormal_output_rounds_once(self):
        # q = 1.6 * min_subnormal per axis: ||q|| rounds to 2 subnormals in float32 and the old
        # double rounding gave 0.707 * 2 -> 1; the float64 reference (and the kernel) give 2.
        m = float(np.finfo(np.float32).smallest_subnormal)
        Q = np.array([[127, 0, 0, 0], [0, 127, 0, 0], [0, 0, 127, 0]], np.int8)
        inv = np.full(3, np.float32(1 / 127))
        q = np.array([1.6 * m, 1.6 * m, 0.0, 0.0])
        ref = _ref(Q, inv, q).astype(np.float32)
        self.assertEqual((ref / np.float32(m)).tolist(), [2.0, 2.0, 0.0])
        for force in (False, True):
            with self.subTest(force_numpy=force):
                np.testing.assert_array_equal(int8_cosine_scores(Q, inv, q, force_numpy=force), ref)

    def test_rejects_complex_and_non_numeric(self):
        with self.assertRaises(ValueError):
            quantize_unit_int8(np.array([1 + 2j, 0]))
        with self.assertRaises(ValueError):
            quantize_unit_int8(np.array([[True, False]]))
        cq = np.zeros(384, np.complex128)
        cq[0] = 1 + 2j
        for bad in (cq, np.ones(384, np.bool_), np.array(["a"] * 384)):
            for force in (False, True):
                with self.subTest(dtype=str(bad.dtype), force_numpy=force), self.assertRaises(ValueError):
                    int8_cosine_scores(self.Q, self.inv, bad, force_numpy=force)
        # Integer queries remain valid real input.
        qi = np.arange(384, dtype=np.int64) - 192
        self.assertLess(float(np.abs(int8_cosine_scores(self.Q, self.inv, qi) - _ref(self.Q, self.inv, qi)).max()),
                        1e-5 * float(np.linalg.norm(qi)))

    def test_any_ort_session_failure_caches_numpy_fallback(self):
        class NotImplementedLike(Exception):  # ORT's NotImplemented derives from Exception only
            pass

        import onnxruntime as ort

        calls = []

        def boom(*_a, **_k):
            calls.append(1)
            raise NotImplementedLike("MatMulInteger kernel unavailable")

        saved = (quant._ORT_SESSION, quant._ORT_UNAVAILABLE)
        quant._ORT_SESSION, quant._ORT_UNAVAILABLE = None, False
        try:
            with unittest.mock.patch.object(ort, "InferenceSession", side_effect=boom):
                want = int8_cosine_scores(self.Q, self.inv, self.q, force_numpy=True)
                for _ in range(2):
                    np.testing.assert_array_equal(int8_cosine_scores(self.Q, self.inv, self.q), want)
            self.assertEqual(len(calls), 1)
            self.assertTrue(quant._ORT_UNAVAILABLE)
        finally:
            quant._ORT_SESSION, quant._ORT_UNAVAILABLE = saved

    def test_wide_rows_use_numpy_fallback(self):
        D = INT8_ORT_MAX_DIM + 1
        rng = np.random.default_rng(5)
        Q, inv = quantize_unit_int8(rng.standard_normal((3, D)).astype(np.float32))
        q = rng.standard_normal(D).astype(np.float32)
        q /= np.linalg.norm(q)
        self.assertLess(float(np.abs(int8_cosine_scores(Q, inv, q) - _ref(Q, inv, q)).max()), 1e-5)

    def test_non_contiguous_codes_use_fallback(self):
        Qf = np.asfortranarray(self.Q[:100])
        out = int8_cosine_scores(Qf, self.inv[:100].copy(), self.q)
        self.assertLess(float(np.abs(out - _ref(self.Q[:100], self.inv[:100], self.q)).max()), 1e-5)

    def test_concurrent_calls_on_read_only_mmap(self):
        with tempfile.TemporaryDirectory() as d:
            np.save(Path(d) / "q.npy", self.Q)
            np.save(Path(d) / "i.npy", self.inv)
            Qm = np.load(Path(d) / "q.npy", mmap_mode="r")
            Im = np.load(Path(d) / "i.npy", mmap_mode="r")
            self.assertFalse(Qm.flags.writeable)
            rng = np.random.default_rng(6)
            queries = [rng.standard_normal(384).astype(np.float32) for _ in range(16)]
            want = [int8_cosine_scores(self.Q, self.inv, qq) for qq in queries]
            got: list = [None] * 16
            errors: list = []

            def work(i):
                try:
                    got[i] = int8_cosine_scores(Qm, np.asarray(Im), queries[i])
                except Exception as exc:  # pragma: no cover - surfaced below
                    errors.append(exc)

            threads = [threading.Thread(target=work, args=(i,)) for i in range(16)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            self.assertEqual(errors, [])
            for a, b in zip(got, want):
                np.testing.assert_array_equal(a, b)
            del Qm, Im

    def test_row_view_decodes_on_demand(self):
        view = Int8UnitRows(self.Q, self.inv)
        self.assertEqual((view.shape, len(view)), ((3000, 384), 3000))
        np.testing.assert_array_equal(view[4], dequantize_unit_int8(self.Q[4], self.inv[4]))
        np.testing.assert_array_equal(view[2:5], dequantize_unit_int8(self.Q[2:5], self.inv[2:5]))
        np.testing.assert_array_equal(view @ self.q, int8_cosine_scores(self.Q, self.inv, self.q))


class ImportHygieneTests(unittest.TestCase):
    def test_no_heavy_top_level_imports(self):
        code = (
            "import sys, atlas, atlas.quant, atlas.cli, atlas.mcp_orient\n"
            "bad = [m for m in ('onnxruntime', 'onnx', 'torch', 'transformers') if m in sys.modules]\n"
            "print(','.join(bad))\n"
        )
        root = Path(__file__).resolve().parents[2]
        out = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True, timeout=300)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(out.stdout.strip(), "")

    def test_matmul_integer_model_bytes(self):
        import onnx

        m = onnx.load_from_string(quant._MATMUL_INT8_ONNX)
        onnx.checker.check_model(m)
        self.assertEqual((m.ir_version, m.opset_import[0].version), (9, 13))
        self.assertEqual([n.op_type for n in m.graph.node], ["MatMulInteger"])
        sig = {
            v.name: (v.type.tensor_type.elem_type, [dm.dim_param for dm in v.type.tensor_type.shape.dim])
            for v in (*m.graph.input, *m.graph.output)
        }
        self.assertEqual(sig, {"A": (3, ["N", "D"]), "B": (3, ["D", "K"]), "Y": (6, ["N", "K"])})


if __name__ == "__main__":
    unittest.main()
