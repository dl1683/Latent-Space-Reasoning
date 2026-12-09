"""Unit-norm INT8 row storage and a CPU INT8 cosine kernel (FORMAT_V4 dense columns).

Each stored row is a symmetric per-row INT8 code vector `Q[i]` in [-127, 127] plus
`inv_norm[i] = 1 / ||Q[i]||_2` (float32), so `Q[i] * inv_norm[i]` is the unit-norm
reconstruction and a cosine is one integer dot product times one scale. Zero rows carry
`inv_norm == 0`.

`int8_cosine_scores` runs one ONNX `MatMulInteger` (int8 x int8 -> int32) over the whole code
matrix against a 2-column (14-bit) residual INT8 decomposition of the unit query, falling back
to a byte-budgeted, L2-tiled NumPy GEMV. `onnxruntime` is imported lazily on first use only:
importing this module never loads it (nor onnx / torch / transformers).
"""
from __future__ import annotations

import os
import threading
from typing import Any

import numpy as np

# 65536 * 127 * 127 = 1.057e9 < 2**31 - 1: an int32 accumulator can never overflow, and one
# FP32 row (256 KiB) still fits the 768 KiB NumPy tile budget.
INT8_ORT_MAX_DIM = 65_536
_TILE_BUDGET_BYTES = 768 * 1024
_VALIDATE_CHUNK_ROWS = 4096

# MatMulInteger(A: int8['N','D'], B: int8['D','K']) -> Y: int32['N','K'], IR version 9, opset 13.
_MATMUL_INT8_ONNX = bytes.fromhex(
    "08093a620a180a01410a0142120159220d4d61744d756c496e746567657212016d5a150a014112100a0e0803"
    "120a0a0312014e0a031201445a150a014212100a0e0803120a0a031201440a0312014b62150a015912100a0e"
    "0806120a0a0312014e0a0312014b42040a00100d"
)

_ORT_LOCK = threading.Lock()
_ORT_SESSION: Any = None
_ORT_UNAVAILABLE = False


def _ort_session() -> Any:
    """Process-wide MatMulInteger session (None when onnxruntime is unavailable; cached)."""
    global _ORT_SESSION, _ORT_UNAVAILABLE
    sess = _ORT_SESSION
    if sess is not None or _ORT_UNAVAILABLE:
        return sess
    with _ORT_LOCK:
        if _ORT_SESSION is not None or _ORT_UNAVAILABLE:
            return _ORT_SESSION
        try:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = min(4, max(1, os.cpu_count() or 1))
            opts.inter_op_num_threads = 1
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
            opts.add_session_config_entry("session.inter_op.allow_spinning", "0")
            _ORT_SESSION = ort.InferenceSession(
                _MATMUL_INT8_ONNX, sess_options=opts, providers=["CPUExecutionProvider"],
            )
        except Exception:  # noqa: BLE001 - any ORT failure (e.g. its NotImplemented) means "use NumPy"
            _ORT_UNAVAILABLE = True
            return None
        return _ORT_SESSION


def _require_real(arr: np.ndarray, what: str) -> None:
    """Fail closed on complex / bool / timedelta / datetime / object / string inputs."""
    if arr.dtype.kind not in ("i", "u", "f"):
        raise ValueError(f"{what} must be a real numeric array (got dtype {arr.dtype})")


def _exact_extreme_scores(
    Q: np.ndarray, inv_norm: np.ndarray, q: np.ndarray, rid: np.ndarray | None
) -> np.ndarray:
    """Arbitrary-precision fallback for extreme-magnitude queries (avoids overflow on exact zeros
    and prevents 14-bit/FP32 normalization from masking smaller overflowing coordinates)."""
    from fractions import Fraction

    is_int = q.dtype.kind in ("i", "u")
    nz_q = [
        (j, Fraction(int(v)) if is_int else Fraction(float(v)))
        for j, v in enumerate(q.tolist())
        if v != 0
    ]
    rows = range(Q.shape[0]) if rid is None else rid.tolist()
    f32_max = Fraction(float(np.finfo(np.float32).max))
    out = np.empty(len(rows), dtype=np.float32)
    for out_i, r_idx in enumerate(rows):
        inv_i = float(inv_norm[r_idx])
        if inv_i == 0.0:
            out[out_i] = 0.0
            continue
        row = Q[r_idx].tolist()
        acc = Fraction(0)
        for j, qv in nz_q:
            c = row[j]
            if c:
                acc += c * qv
        if acc == 0:
            out[out_i] = 0.0
            continue
        scaled = acc * Fraction(inv_i)
        if abs(scaled) > f32_max:
            raise OverflowError("int8_cosine_scores overflowed float32 output range")
        val = np.float32(float(scaled))
        if not np.isfinite(val):
            raise OverflowError("int8_cosine_scores overflowed float32 output range")
        out[out_i] = val
    return out


def quantize_unit_int8(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-row symmetric INT8 codes and `1 / ||Q||_2` (float32) for a finite 1D or 2D array.

    Zero rows (and rows whose codes all round to zero) get `Q = 0`, `inv_norm = 0.0`."""
    arr = np.asarray(X)
    if arr.ndim not in (1, 2):
        raise ValueError(f"quantize_unit_int8 expects a 1D or 2D array (got ndim={arr.ndim})")
    _require_real(arr, "quantize_unit_int8 input")
    single = arr.ndim == 1
    A = np.asarray(arr[None, :] if single else arr, dtype=np.float64)
    if not np.all(np.isfinite(A)):
        raise ValueError("quantize_unit_int8: input must be finite")
    n, d = A.shape
    Q = np.zeros((n, d), dtype=np.int8)
    inv = np.zeros(n, dtype=np.float32)
    for a in range(0, n, _VALIDATE_CHUNK_ROWS):
        b = min(a + _VALIDATE_CHUNK_ROWS, n)
        blk = A[a:b]
        amax = np.max(np.abs(blk), axis=1) if d else np.zeros(b - a)
        ok = amax > 0.0
        if not ok.any():
            continue
        scale = amax[ok] / 127.0
        q = np.clip(np.rint(blk[ok] / scale[:, None]), -127, 127).astype(np.int8)
        nrm = np.linalg.norm(q.astype(np.float64), axis=1)
        good = nrm > 0.0
        rows = np.flatnonzero(ok)[good] + a
        Q[rows] = q[good]
        inv[rows] = (1.0 / nrm[good]).astype(np.float32)
    if single:
        return Q[0], np.float32(inv[0])
    return Q, inv


def validate_unit_int8_chunk(Q: np.ndarray, inv_norm: np.ndarray, *, tol: float = 1e-5) -> None:
    """Fail closed (ValueError) unless `(Q, inv_norm)` is canonical unit-norm INT8 storage."""
    Q = np.asarray(Q)
    inv = np.asarray(inv_norm)
    if Q.dtype != np.int8:
        raise ValueError(f"int8 codes must be int8 (got {Q.dtype})")
    if inv.dtype != np.float32:
        raise ValueError(f"inv_norm must be float32 (got {inv.dtype})")
    if Q.ndim == 1:
        Q, inv = Q[None, :], inv.reshape(1)
    if Q.ndim != 2 or inv.ndim != 1 or inv.shape[0] != Q.shape[0]:
        raise ValueError(f"int8 codes {Q.shape} and inv_norm {inv.shape} are misaligned")
    for a in range(0, Q.shape[0], _VALIDATE_CHUNK_ROWS):
        b = min(a + _VALIDATE_CHUNK_ROWS, Q.shape[0])
        q = np.asarray(Q[a:b])
        iv = np.asarray(inv[a:b], dtype=np.float64)
        if q.size and int(q.min()) < -127:
            raise ValueError("int8 codes contain -128 (outside the symmetric [-127, 127] range)")
        if not np.all(np.isfinite(iv)) or np.any(iv < 0.0):
            raise ValueError("inv_norm must be finite and >= 0")
        nrm = np.linalg.norm(q.astype(np.float64), axis=1)
        zero = nrm == 0.0
        if np.any(iv[zero] != 0.0):
            raise ValueError("zero int8 rows must carry inv_norm == 0")
        want = 1.0 / nrm[~zero]
        if np.any(np.abs(iv[~zero] - want) > tol * want):
            raise ValueError("inv_norm does not match 1/||Q||_2 (tampered or non-canonical scale)")


def dequantize_unit_int8(
    Q: np.ndarray, inv_norm: np.ndarray, *, dtype: Any = np.float32, validate: bool = False,
) -> np.ndarray:
    """`Q * inv_norm` row-wise (1D single row or 2D batch). float64 output is computed exactly as
    `Q.astype(float64) * float(inv)` (the canonical reconstruction for additive sums)."""
    if validate:
        validate_unit_int8_chunk(Q, inv_norm)
    Q = np.asarray(Q)
    dt = np.dtype(dtype)
    inv = np.asarray(inv_norm, dtype=np.float32).astype(dt)
    if Q.ndim == 1:
        return Q.astype(dt) * inv.reshape(())
    return Q.astype(dt) * inv[:, None]


class Int8UnitRows:
    """Read-only decoded row view over paired `(codes int8 [N, D], inv_norm float32 [N])` columns.

    Indexing decodes only the requested rows (an int -> 1D, a slice / index array -> 2D float32);
    `view @ q` scores every row with `int8_cosine_scores`; `np.asarray(view)` is an explicit, full
    FP32 decode (compatibility only, never used on serving paths)."""

    __slots__ = ("codes", "inv")

    def __init__(self, codes: np.ndarray, inv: np.ndarray) -> None:
        self.codes, self.inv = codes, inv

    @property
    def shape(self) -> tuple[int, int]:
        return (int(self.codes.shape[0]), int(self.codes.shape[1]))

    @property
    def dtype(self) -> np.dtype:
        return np.dtype(np.float32)

    @property
    def ndim(self) -> int:
        return 2

    def __len__(self) -> int:
        return int(self.codes.shape[0])

    def __getitem__(self, key: Any) -> np.ndarray:
        if isinstance(key, (int, np.integer)):
            return dequantize_unit_int8(self.codes[int(key)], self.inv[int(key)])
        if isinstance(key, slice):
            return dequantize_unit_int8(self.codes[key], self.inv[key])
        idx = np.asarray(key)
        if idx.dtype == np.bool_:
            idx = np.flatnonzero(idx)
        return dequantize_unit_int8(self.codes[idx], self.inv[idx])

    def __matmul__(self, q: np.ndarray) -> np.ndarray:
        return int8_cosine_scores(self.codes, self.inv, q)

    def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray:
        out = dequantize_unit_int8(self.codes, self.inv)
        return out if dtype is None else out.astype(dtype)

    @property
    def nbytes(self) -> int:
        return int(self.codes.nbytes + self.inv.nbytes)


def int8_cosine_scores(
    Q: np.ndarray,
    inv_norm: np.ndarray,
    query: np.ndarray,
    *,
    row_ids: np.ndarray | None = None,
    force_numpy: bool = False,
    _skip_inv_check: bool = False,
) -> np.ndarray:
    """`(Q[i] * inv_norm[i]) . query` for every row (or `row_ids`, in caller order) as float32 [N].

    Equals the dot of each unit-norm stored row with the raw query: the query is unit-normalized
    in float64 (safe for subnormal and huge finite queries), scored, then rescaled by its norm.
    Raises ValueError on malformed inputs and OverflowError if the float32 output overflows.

    `_skip_inv_check` (private) skips only the O(N) finite / `>= 0` scan of `inv_norm`; it is for a
    caller holding an already-validated, read-only column (an engine pin). Shapes and dtypes are
    always checked."""
    if not isinstance(Q, np.ndarray) or Q.ndim != 2 or Q.dtype != np.int8 or Q.shape[1] < 1:
        raise ValueError("Q must be a 2D int8 array with at least one column")
    if (not isinstance(inv_norm, np.ndarray) or inv_norm.ndim != 1 or inv_norm.dtype != np.float32
            or inv_norm.shape[0] != Q.shape[0]):
        raise ValueError("inv_norm must be a 1D float32 array aligned with Q's rows")
    if not _skip_inv_check and (not np.all(np.isfinite(inv_norm)) or not np.all(inv_norm >= 0)):
        raise ValueError("inv_norm must be finite and >= 0")
    q = np.asarray(query)
    D = int(Q.shape[1])
    if q.ndim != 1 or q.shape[0] != D:
        raise ValueError(f"query must be 1D of length {D}")
    _require_real(q, "query")
    if not np.all(np.isfinite(q)):
        raise ValueError("query must be finite")
    rid: np.ndarray | None = None
    if row_ids is not None:
        rid = np.asarray(row_ids)
        if rid.ndim != 1 or rid.dtype.kind not in ("i", "u"):
            raise ValueError("row_ids must be a 1D integer array")
        if rid.size and (int(rid.min()) < 0 or int(rid.max()) >= Q.shape[0]):
            raise ValueError("row_ids out of range")
        rid = rid.astype(np.int64, copy=False)
    eff_n = int(Q.shape[0]) if rid is None else int(rid.shape[0])
    if eff_n == 0:
        return np.zeros((0,), dtype=np.float32)
    q64 = np.asarray(q, dtype=np.float64)
    amax = float(np.max(np.abs(q64)))
    if amax == 0.0:
        return np.zeros((eff_n,), dtype=np.float32)
    if amax > 1e20:
        return _exact_extreme_scores(Q, inv_norm, q, rid)
    # Pre-scale by the max magnitude: `q_scaled` has max |.| == 1, so its norm lies in
    # [1, sqrt(D)] and never under- or overflows (the raw norm of a huge query can).
    q_scaled = q64 / amax
    q_norm_scaled = float(np.linalg.norm(q_scaled))
    q_u = q_scaled / q_norm_scaled

    sess = None
    if not force_numpy and rid is None and Q.flags.c_contiguous and D <= INT8_ORT_MAX_DIM:
        sess = _ort_session()
    if sess is not None:
        s1 = float(np.max(np.abs(q_u))) / 127.0
        q1 = np.clip(np.rint(q_u / s1), -127, 127).astype(np.int8)
        rem = q_u - q1.astype(np.float64) * s1
        rem_max = float(np.max(np.abs(rem)))
        if rem_max == 0.0:
            s2 = 0.0
            q2 = np.zeros(D, dtype=np.int8)
        else:
            s2 = rem_max / 127.0
            q2 = np.clip(np.rint(rem / s2), -127, 127).astype(np.int8)
        Bmat = np.ascontiguousarray(np.stack((q1, q2), axis=1))  # private per-call buffer
        Y = sess.run(None, {"A": Q, "B": Bmat})[0]
        u64 = (Y[:, 0].astype(np.float64) * s1 + Y[:, 1].astype(np.float64) * s2) * inv_norm.astype(np.float64)
    else:
        # The unit query is never subnormal, so an FP32 tile GEMV loses nothing that matters; the
        # norm rescale below happens once, in float64.
        tile_rows = max(1, min(512, _TILE_BUDGET_BYTES // max(1, D * 4)))
        buf = np.empty((min(tile_rows, eff_n), D), dtype=np.float32)
        qf = q_u.astype(np.float32)
        u = np.empty(eff_n, dtype=np.float32)
        for a in range(0, eff_n, tile_rows):
            b = min(a + tile_rows, eff_n)
            m = b - a
            np.copyto(buf[:m], Q[a:b] if rid is None else Q[rid[a:b]], casting="unsafe")
            np.matmul(buf[:m], qf, out=u[a:b])
        u64 = u.astype(np.float64) * (inv_norm if rid is None else inv_norm[rid]).astype(np.float64)

    # Rescale by ||q|| = q_norm_scaled * amax in float64 (two overflow-safe products: an orthogonal
    # row stays exactly 0 even for a ~1e308 query) and round to float32 exactly ONCE.
    with np.errstate(over="ignore"):
        out = ((u64 * q_norm_scaled) * amax).astype(np.float32)
    if not np.all(np.isfinite(out)):
        raise OverflowError("int8_cosine_scores overflowed float32 output range")
    return np.ascontiguousarray(out, dtype=np.float32)
