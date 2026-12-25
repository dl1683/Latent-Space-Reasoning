"""Contracts of the consumer-CPU unlock: artifact-bound ONNX reuse, persisted chunk config, single-pass v3
redaction, immutable caller sources, and the `maintain --fast-cpu` / `orient --tail-lift` CLI matrices.
CPU-only, hermetic: a tiny 384-wide sum-pooled ONNX export (every token moves the vector, `[PAD]` adds
nothing) stands in for BGE; variants stand in for exports whose vectors depend on the batch (a mean-pooled
one with a nonzero `[PAD]` row, as dynamic INT8 quantization does; the independent-review `If(B > 2)` counterexample), a
non-deterministic one and a corrupt file. ONNX reuse is `singleton_bs1` only. Redaction expectations come
from an independent oracle over the unrefactored `chunk.redact_source_bytes_v3` primitive."""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import base64
from collections import Counter
import contextlib
from dataclasses import replace as _dc_replace
import gc
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest import mock

import numpy as np

from atlas import cli
from atlas import snapshot as snap_mod
from atlas.chunk import TOKENIZER_VERSION_V2, TOKENIZER_VERSION_V3, chunk_bytes
from atlas.chunk import redact_source_bytes_v3 as _redact_v3  # bound here: never the patched snapshot name
from atlas.embed import (
    HashingEncoder, OnnxCpuEncoder, _encoder_fingerprint, _onnx_fingerprint_fields, make_bge_onnx_encoder,
)
from atlas.engine import Atlas
from atlas.snapshot import AtlasSnapshot

WORDS = ("[PAD]", "[UNK]", "alpha", "beta", "gamma", "delta", "epsilon", "zeta", "ledger", "refund", "vault",
         "quota", "drift", "token", "rotation", "policy", "gateway", "payment", "retry", "escalate", "audit",
         "cache", "shard", "replica", "kernel", "thread", "socket", "buffer", "schema", "index")
SECRET_A = b"ghp_a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8"
SECRET_B = b"ghp_Z9y8X7w6V5u4T3s2R1q0P9o8N7m6L5k4J3i2H1g0"
WITHHELD = "ghp_x/notes.txt"


def _para(rng: random.Random, n: int = 60) -> str:
    return " ".join(rng.choice(WORDS[2:]) for _ in range(n))


def _doc(seed: int, n_paras: int = 6) -> bytes:
    rng = random.Random(seed)
    return "\n\n".join(_para(rng) for _ in range(n_paras)).encode() + b"\n"


def _edit_last(data: bytes, tail: str) -> bytes:
    return data.rstrip(b"\n") + f" {tail}\n".encode()


def _pem_doc(seed: int) -> tuple[bytes, tuple[int, int]]:
    """A PEM private-key block whose word-like payload only the whole-source PEM rule catches, sized so
    a `chunk_bytes` cut falls strictly inside it; returns (data, raw byte span of the block)."""
    rng = random.Random(seed)
    body = b"\n".join(" ".join(rng.choice(WORDS[2:]) for _ in range(8)).encode() for _ in range(40))
    pem = b"-----BEGIN PRIVATE KEY-----\n" + body + b"\n-----END PRIVATE KEY-----"
    head, tail = _para(rng).encode(), _para(rng).encode()
    data = head + b"\n\n" + pem + b"\n\n" + tail + b"\n"
    return data, (len(head) + 2, len(head) + 2 + len(pem))


def _units(sid: str, data: bytes, max_bytes: int = 1024) -> list:
    """Independent oracle: raw chunks with each text re-sliced from ONE whole-source v3 redaction at the
    unit's raw byte coordinates (no shared snapshot helper)."""
    units = chunk_bytes(sid, data, max_bytes=max_bytes)
    redacted, intervals = _redact_v3(data) if data else (data, ())
    if not intervals:
        return units
    return [_dc_replace(u, text=redacted[u.byte_start:u.byte_end].decode("utf-8", errors="replace")) for u in units]


def _line_hashes(raw: bytes) -> tuple[bytes, ...]:
    """Independent oracle of version-2 redacted line digests: a per-byte drop mask, every NUL run touching
    it absorbed, each maximal masked run -> one `\\x00R` sentinel, literal NUL doubled, LF-split lines
    (a trailing LF ends its line), blake2b per line."""
    if not raw:
        return ()
    redacted, intervals = _redact_v3(raw)
    n = len(raw)
    mask = bytearray(n)
    for a, b in intervals:
        mask[a:b] = b"\x01" * (b - a)
    for i in range(1, n):  # absorb NUL runs touching a dropped run: rightward ...
        if not mask[i] and redacted[i] == 0 and mask[i - 1]:
            mask[i] = 1
    for i in range(n - 2, -1, -1):  # ... and leftward
        if not mask[i] and redacted[i] == 0 and mask[i + 1]:
            mask[i] = 1
    out, i = bytearray(), 0
    while i < n:
        if mask[i]:
            while i < n and mask[i]:
                i += 1
            out += b"\x00R"
        else:
            out += b"\x00\x00" if redacted[i] == 0 else redacted[i:i + 1]
            i += 1
    parts = bytes(out).split(b"\n")
    lines = [p + b"\n" for p in parts[:-1]] + ([parts[-1]] if parts[-1] else [])
    return tuple(hashlib.blake2b(line, digest_size=snap_mod._LINE_DIGEST_BYTES).digest() for line in lines)


def _hits(sid: str, old: bytes, new: bytes, max_bytes: int = 1024) -> int:
    """Independent oracle: new units whose (raw sha, sanitized text) an old unit of the file already had."""
    seen = {(u.sha256, u.text) for u in _units(sid, old, max_bytes)}
    return sum((u.sha256, u.text) in seen for u in _units(sid, new, max_bytes))


@contextlib.contextmanager
def _count_instance(enc):
    """Count texts per encode_units call on ONE instance (no subclass: type(enc) stays exact)."""
    calls: list[tuple[int, int]] = []
    real = enc.encode_units

    def counted(texts, *, max_subspans=4):
        calls.append((len(texts), max_subspans))
        return real(texts, max_subspans=max_subspans)

    enc.encode_units = counted
    try:
        yield calls
    finally:
        del enc.encode_units


@contextlib.contextmanager
def _count_onnx_class():
    """Count every OnnxCpuEncoder.encode_units call (incl. CLI-built encoders) with its batch size."""
    calls: list[tuple[int, int, int]] = []
    real = OnnxCpuEncoder.encode_units

    def counted(self, texts, *, max_subspans=4):
        calls.append((len(texts), max_subspans, self._batch_size))
        return real(self, texts, max_subspans=max_subspans)

    with mock.patch.object(OnnxCpuEncoder, "encode_units", counted):
        yield calls


@contextlib.contextmanager
def _count_redactions():
    calls: Counter[str] = Counter()
    real = snap_mod.redact_source_bytes_v3

    def counted(raw):
        calls[hashlib.sha256(bytes(raw)).hexdigest()] += 1
        return real(raw)

    with mock.patch.object(snap_mod, "redact_source_bytes_v3", counted):
        yield calls


class _Case(unittest.TestCase):
    def setUp(self) -> None:
        missing = [m for m in ("onnx", "onnxruntime", "tokenizers") if importlib.util.find_spec(m) is None]
        if missing:
            self.skipTest(f"optional ONNX test dependencies absent: {missing}")
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.onnx = self._tiny_bge()

    def tearDown(self) -> None:
        gc.collect()
        self._tmp.cleanup()

    def _tiny_bge(self, name: str = "model", *, variant: str = "sum") -> Path:
        """`sum`: sum pool, zero `[PAD]` row; `mean_pad`: mean pool with a nonzero `[PAD]` row (padding in a
        batch moves a vector); `if_b_gt_2`: sum pool plus a bias row only when the batch has > 2 rows
        (exact at B <= 2); `random`: unseeded RandomNormalLike noise on the output (non-deterministic)."""
        import onnx
        from onnx import TensorProto, helper, numpy_helper
        from tokenizers import Tokenizer, models, pre_tokenizers

        vocab = {w: i for i, w in enumerate(WORDS)}
        emb = np.random.default_rng(3).standard_normal((len(vocab), 384)).astype(np.float32)
        init = [numpy_helper.from_array(emb, "emb")]
        nodes = [helper.make_node("Gather", ["emb", "input_ids"], ["h"], axis=0)]
        if variant == "mean_pad":
            nodes.append(helper.make_node("ReduceMean", ["h"], ["pooled"], axes=[1], keepdims=0))
        else:
            emb[0] = 0.0  # [PAD] adds nothing to a sum
            init = [numpy_helper.from_array(emb, "emb"), numpy_helper.from_array(np.array([1], np.int64), "axes")]
            nodes.append(helper.make_node("ReduceSum", ["h", "axes"], ["pooled"], keepdims=0))
        if variant == "if_b_gt_2":
            init += [numpy_helper.from_array(np.array(0, np.int64), "zero_idx"),
                     numpy_helper.from_array(np.array(2, np.int64), "two"),
                     numpy_helper.from_array(np.full(384, 0.447, np.float32), "bump")]
            branch = lambda nm, node: helper.make_graph(  # noqa: E731
                [node], nm, [], [helper.make_tensor_value_info("out", TensorProto.FLOAT, ["b", 384])])
            nodes += [
                helper.make_node("Shape", ["input_ids"], ["shp"]),
                helper.make_node("Gather", ["shp", "zero_idx"], ["bsz"], axis=0),
                helper.make_node("Greater", ["bsz", "two"], ["cond"]),
                helper.make_node("If", ["cond"], ["out"],
                                 then_branch=branch("then", helper.make_node("Add", ["pooled", "bump"], ["out"])),
                                 else_branch=branch("else", helper.make_node("Identity", ["pooled"], ["out"]))),
            ]
        elif variant == "random":
            nodes += [helper.make_node("RandomNormalLike", ["pooled"], ["noise"], scale=0.5),
                      helper.make_node("Add", ["pooled", "noise"], ["out"])]
        else:
            nodes.append(helper.make_node("Identity", ["pooled"], ["out"]))
        graph = helper.make_graph(
            nodes, "tiny_bge", [helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["b", "s"])],
            [helper.make_tensor_value_info("out", TensorProto.FLOAT, ["b", 384])], initializer=init,
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
        model.ir_version = 8
        d = self.root / name
        d.mkdir()
        onnx.save(model, str(d / "bge_tiny.onnx"))
        tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
        tok.pre_tokenizer = pre_tokenizers.Whitespace()
        tok.save(str(d / "tokenizer.json"))
        return d / "bge_tiny.onnx"

    def _enc(self, onnx_path: Path | None = None) -> OnnxCpuEncoder:
        enc = make_bge_onnx_encoder(self.onnx if onnx_path is None else onnx_path, batch_size=1)  # reuse-capable
        self.assertIs(type(enc), OnnxCpuEncoder)
        return enc


class OnnxReuseTests(_Case):
    SOURCES = (("src/a.txt", _doc(1)), ("src/b.txt", _doc(2)))

    def _assert_equivalent(self, on: Atlas, off: Atlas, *, exact: bool = False) -> None:
        a, b = on.snapshot, off.snapshot
        ua, ub = sorted(a.active_ids), sorted(b.active_ids)
        pa = [(p.source_id, p.byte_start, p.byte_end, p.sha256) for p in map(a._pointer_at, ua)]
        self.assertEqual(pa, [(p.source_id, p.byte_start, p.byte_end, p.sha256) for p in map(b._pointer_at, ub)])
        if exact:
            self.assertEqual(float(np.abs(a._X[ua] - b._X[ub]).max()), 0.0)
        else:
            np.testing.assert_allclose(a._X[ua], b._X[ub], atol=1e-5)
        np.testing.assert_array_equal(a._reuse_keys, b._reuse_keys)
        for i, j in zip(ua, ub):  # stored sub-span multivectors: same row count, INT8 codes and scales
            ra, rb = slice(int(a._mv_off[i]), int(a._mv_off[i + 1])), slice(int(b._mv_off[j]), int(b._mv_off[j + 1]))
            self.assertEqual(ra.stop - ra.start, rb.stop - rb.start)
            np.testing.assert_array_equal(a._mvq[ra], b._mvq[rb])
            np.testing.assert_array_equal(a._mvs[ra], b._mvs[rb])
        for q in ("vault quota ledger", "refund gateway retry"):
            ra, rb = on.orient(q, k=5), off.orient(q, k=5)
            self.assertEqual([(p.source_id, p.byte_start) for p in ra.pointers],
                             [(p.source_id, p.byte_start) for p in rb.pointers])
            np.testing.assert_allclose(ra.pointer_scores, rb.pointer_scores, atol=1e-4)

    def _step(self, on: Atlas, off: Atlas, enc, sid: str, old: bytes, new: bytes, *, exact: bool = False) -> None:
        total, hits = len(_units(sid, new)), _hits(sid, old, new)
        self.assertTrue(0 < hits < total, (hits, total))  # premise: a real in-file partial edit
        with _count_instance(enc) as calls:
            on.maintain(add_or_edit_sources=[(sid, new)])
        self.assertEqual(sum(n for n, _ in calls), total - hits)  # in-file reuse, not file-level skipping
        with _count_instance(enc) as calls, mock.patch.object(snap_mod, "_REUSE_LOOKUP", False):
            off.maintain(add_or_edit_sources=[(sid, new)])
        self.assertEqual(sum(n for n, _ in calls), total)
        self._assert_equivalent(on, off, exact=exact)

    def test_in_file_reuse_matches_lookup_off_before_and_after_reload(self) -> None:
        enc = self._enc()
        on, off = (Atlas(AtlasSnapshot.build_from_sources(self.SOURCES, enc), enc) for _ in range(2))
        self.assertEqual(on.snapshot._reuse_keys.shape, (on.snapshot._n_active, 32))
        sid, v0 = self.SOURCES[0]
        v1 = _edit_last(v0, "vault quota ledger")
        self._step(on, off, enc, sid, v0, v1)
        on.save(self.root / "on")
        off.save(self.root / "off")
        enc2 = self._enc()  # a fresh encoder object on the same artifacts: same fingerprint
        on, off = Atlas.load(self.root / "on", enc2), Atlas.load(self.root / "off", enc2)
        self.assertIsNotNone(on.snapshot._reuse_keys)
        self._step(on, off, enc2, sid, v1, _edit_last(v1, "refund drift audit"))

    def test_reuse_only_at_batch_size_one_even_for_batch_dependent_models(self) -> None:
        for variant in ("sum", "mean_pad", "if_b_gt_2"):
            with self.subTest(variant=variant):
                enc = make_bge_onnx_encoder(self._tiny_bge(f"m_{variant}", variant=variant), batch_size=16)
                self.assertIs(type(enc), OnnxCpuEncoder)
                self.assertIsNone(_encoder_fingerprint(enc))  # batch size 16: reuse off for ANY artifact
                self.assertIsNone(AtlasSnapshot.build_from_sources(self.SOURCES, enc)._reuse_keys)
                self.assertTrue(enc.supports_singleton_reuse())
                enc.set_batch_size(1)
                self.assertEqual(_onnx_fingerprint_fields(enc)["reuse_mode"], "singleton_bs1")
                on, off = (Atlas(AtlasSnapshot.build_from_sources(self.SOURCES, enc), enc) for _ in range(2))
                self.assertIsNotNone(on.snapshot._reuse_keys)
                sid, v0 = self.SOURCES[0]
                v1 = _edit_last(v0, "vault quota ledger")
                self._step(on, off, enc, sid, v0, v1, exact=True)  # reused rows are bitwise the re-encoded ones
                enc.set_batch_size(16)
                self.assertIsNone(_encoder_fingerprint(enc))  # flipping the batch size disables reuse again
                v2 = _edit_last(v1, "refund drift audit")
                with _count_instance(enc) as calls:
                    on.maintain(add_or_edit_sources=[(sid, v2)])
                self.assertEqual(sum(n for n, _ in calls), len(_units(sid, v2)))
                self.assertIsNone(on.snapshot._reuse_keys)  # never manufactured for unkeyed vectors

    def test_keyless_corrupt_and_int8_snapshots_never_reuse(self) -> None:
        enc = self._enc()
        sid, v0 = self.SOURCES[0]
        v1 = _edit_last(v0, "vault quota")
        total = len(_units(sid, v1))
        mutations = {
            "keyless": lambda d, m: m.pop("reuse_keys"),
            "corrupt": lambda d, m: (d / m["arrays_dir"] / "reuse_keys.npy").write_bytes(b""),
        }
        for name, mutate in mutations.items():
            with self.subTest(name):
                d = self.root / name
                AtlasSnapshot.build_from_sources(self.SOURCES, enc).save(d)
                m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
                mutate(d, m)
                (d / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
                snap = AtlasSnapshot.load(d)
                self.assertIsNone(snap._reuse_keys)
                with _count_instance(enc) as calls:
                    snap.maintain(add_or_edit_sources=[(sid, v1)], encoder=enc)
                self.assertEqual(sum(n for n, _ in calls), total)
                self.assertIsNone(snap._reuse_keys)  # never manufactured for historical vectors
        with self.subTest("int8"):
            snap = AtlasSnapshot.build_from_sources(self.SOURCES, enc, dense_storage="int8")
            self.assertIsNone(snap._reuse_keys)
            with _count_instance(enc) as calls:
                snap.maintain(add_or_edit_sources=[(sid, v1)], encoder=enc)
            self.assertEqual(sum(n for n, _ in calls), total)
            snap.save(self.root / "int8")
            self.assertIsNone(AtlasSnapshot.load(self.root / "int8")._reuse_keys)


class AbaTransactionTests(_Case):
    """Independent review P1 #1b: a concurrent `1 -> 16 -> 1` `set_batch_size` flip while encoding leaves the fingerprint
    identical before and after, yet the vectors were encoded at 16; the runtime generation aborts it."""

    SOURCES = OnnxReuseTests.SOURCES

    @contextlib.contextmanager
    def _aba(self, enc):
        real, flips = enc.encode_units, []

        def flipped(texts, *, max_subspans=4):
            enc.set_batch_size(16)
            try:
                return real(texts, max_subspans=max_subspans)
            finally:
                enc.set_batch_size(1)
                flips.append(len(texts))

        enc.encode_units = flipped
        try:
            yield flips
        finally:
            del enc.encode_units

    def setUp(self) -> None:
        super().setUp()
        self.enc = self._enc(self._tiny_bge("dep", variant="mean_pad"))
        texts = [t for _, d in self.SOURCES for t in (d.decode()[:900], d.decode()[:150])]
        ref = self.enc.encode(texts)
        self.enc.set_batch_size(16)
        self.assertGreater(float(np.abs(self.enc.encode(texts) - ref).max()), 1e-3)  # premise: 16 != 1 here
        self.enc.set_batch_size(1)

    def _without_generation(self):  # the pre-fix bracket: fingerprint only
        return mock.patch.object(snap_mod, "_encoder_tx_state", lambda e, f: (f(e), None))

    def test_build_from_sources_aborts(self) -> None:
        fp = _encoder_fingerprint(self.enc)
        with self._aba(self.enc) as flips, self.assertRaisesRegex(ValueError, "ambient precision drift"):
            AtlasSnapshot.build_from_sources(self.SOURCES, self.enc)
        self.assertTrue(flips)
        self.assertEqual(_encoder_fingerprint(self.enc), fp)  # the fingerprint alone cannot see the flip
        with self._aba(self.enc), self._without_generation():  # premise: the old bracket lets it escape
            self.assertIsNotNone(AtlasSnapshot.build_from_sources(self.SOURCES, self.enc)._reuse_keys)

    def test_maintain_aborts_and_leaves_memory_and_disk_intact(self) -> None:
        atlas = Atlas(AtlasSnapshot.build_from_sources(self.SOURCES, self.enc), self.enc)
        d = self.root / "idx"
        atlas.save(d)
        atlas = Atlas.load(d, self.enc)
        sid, v0 = self.SOURCES[0]
        v1 = _edit_last(v0, "vault quota ledger")
        self.assertTrue(0 < _hits(sid, v0, v1) < len(_units(sid, v1)))  # misses get encoded, keys are valid

        def state():
            s = atlas.snapshot
            return (s._X.copy(), s._reuse_keys.copy(), sorted(s.active_ids), s.data_version, s.epoch_id,
                    (d / "manifest.json").read_bytes())

        before = state()
        for kw in ({}, {"persist_dir": d}):
            with self.subTest(**{k: str(v) for k, v in kw.items()}):
                with self._aba(self.enc) as flips, self.assertRaisesRegex(ValueError, "ambient precision drift"):
                    atlas.maintain(add_or_edit_sources=[(sid, v1)], **kw)
                self.assertTrue(flips)
                after = state()
                for x, y in zip(before, after):
                    if isinstance(x, np.ndarray):
                        np.testing.assert_array_equal(x, y)
                    else:
                        self.assertEqual(x, y)
        snap = AtlasSnapshot.load(d)
        with self._aba(self.enc), self.assertRaisesRegex(ValueError, "ambient precision drift"):
            snap.maintain(add_or_edit_sources=[(sid, v1)], encoder=self.enc)
        # Without the flip the same encoder maintains with in-file reuse.
        with _count_instance(self.enc) as calls:
            atlas.maintain(add_or_edit_sources=[(sid, v1)], persist_dir=d)
        self.assertEqual(sum(n for n, _ in calls), len(_units(sid, v1)) - _hits(sid, v0, v1))
        self.assertIsNotNone(atlas.snapshot._reuse_keys)

    def test_int8_build_aborts(self) -> None:
        with self._aba(self.enc) as flips, self.assertRaisesRegex(ValueError, "ambient precision drift"):
            AtlasSnapshot.build_from_sources(self.SOURCES, self.enc, dense_storage="int8")
        self.assertTrue(flips)
        AtlasSnapshot.build_from_sources(self.SOURCES, self.enc, dense_storage="int8")  # control: no flip builds

    def _maintain_aborts_without_advancing(self, snap: AtlasSnapshot) -> None:
        sid, v0 = self.SOURCES[0]
        v1 = _edit_last(v0, "vault quota ledger")
        before = (snap._X.copy(), sorted(snap.active_ids), snap.data_version, snap.epoch_id)
        with self._aba(self.enc) as flips, self.assertRaisesRegex(ValueError, "ambient precision drift"):
            snap.maintain(add_or_edit_sources=[(sid, v1)], encoder=self.enc)
        self.assertTrue(flips)
        after = (snap._X, sorted(snap.active_ids), snap.data_version, snap.epoch_id)
        np.testing.assert_array_equal(before[0], after[0])
        self.assertEqual(before[1:], after[1:])
        snap.maintain(add_or_edit_sources=[(sid, v1)], encoder=self.enc)  # control: no flip advances
        self.assertNotEqual(snap.data_version, before[2])

    def test_int8_maintain_aborts_without_advancing(self) -> None:
        snap = AtlasSnapshot.build_from_sources(self.SOURCES, self.enc, dense_storage="int8")
        self.assertTrue(snap._is_q8)
        self._maintain_aborts_without_advancing(snap)

    def test_keyless_fp32_maintain_aborts_without_advancing(self) -> None:
        snap = AtlasSnapshot.build_from_sources(self.SOURCES, self.enc)
        snap._reuse_keys = None  # keyless (e.g. a legacy snapshot): no fingerprint bracket at all
        self.assertFalse(snap._is_q8)
        self._maintain_aborts_without_advancing(snap)

    def test_unstable_initial_capture_fails_closed(self) -> None:
        real = snap_mod._encoder_fingerprint
        flips = []

        def racing(e):  # the batch size moves while the opening fingerprint is computed
            if not flips:
                e.set_batch_size(16)
                e.set_batch_size(1)
                flips.append(1)
            return real(e)

        with mock.patch.object(snap_mod, "_encoder_fingerprint", racing), \
                self.assertRaisesRegex(ValueError, "batch_size changed concurrently"):
            AtlasSnapshot.build_from_sources(self.SOURCES, self.enc)
        self.assertEqual(flips, [1])


class ChunkConfigTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.enc = HashingEncoder(dim=64)
        self.srcs = [("src/a.txt", _doc(1, 12)), ("src/b.txt", _doc(2, 12))]

    def tearDown(self) -> None:
        gc.collect()
        self._tmp.cleanup()

    def test_fresh_settings_persist_and_are_inherited_after_reload(self) -> None:
        snap = AtlasSnapshot(dim=64, encoder_id=self.enc.model_id, max_subspans=1, max_bytes=2048, enable_moments=False)
        atlas = Atlas(snap, self.enc)
        with _count_instance(self.enc) as calls:
            atlas.maintain(add_or_edit_sources=self.srcs, rotate_epoch=True)
        self.assertEqual({ms for _, ms in calls}, {1})
        s = atlas.snapshot
        self.assertGreater(max(int(s._p_b1[u] - s._p_b0[u]) for u in s.active_ids), 1024)  # 2 KiB chunks
        atlas.save(self.root / "a")
        meta = json.loads((self.root / "a" / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual([meta[k] for k in ("max_subspans", "min_bytes", "max_bytes", "overlap_bytes", "enable_moments")],
                         [1, 300, 2048, 0, False])
        atlas = Atlas.load(self.root / "a", self.enc)
        s = atlas.snapshot
        self.assertEqual((s.max_subspans, s.min_bytes, s.max_bytes, s.overlap_bytes, s.enable_moments),
                         (1, 300, 2048, 0, False))
        self.assertIsNone(s.moments)
        with _count_instance(self.enc) as calls:
            atlas.maintain(add_or_edit_sources=[("src/a.txt", _edit_last(self.srcs[0][1], "vault"))])
        self.assertEqual({ms for _, ms in calls}, {1})

    def test_explicit_override_is_call_local_and_invalidates_reuse(self) -> None:
        sid, v0 = self.srcs[0]
        v1, v2 = _edit_last(v0, "vault"), _edit_last(_edit_last(v0, "vault"), "quota")
        total2 = len(snap_mod._sanitized_units(chunk_bytes(sid, v2), v2, TOKENIZER_VERSION_V3))
        for first_override in (1, None):
            with self.subTest(first_override=first_override):
                d = self.root / f"o{first_override}"
                snap = AtlasSnapshot.build_from_sources(self.srcs, self.enc)  # persisted default 4
                with _count_instance(self.enc) as calls:
                    snap.maintain(add_or_edit_sources=[(sid, v1)], encoder=self.enc, max_subspans=first_override)
                self.assertEqual({ms for _, ms in calls}, {first_override or 4})
                self.assertEqual(snap.max_subspans, 4)  # never changed by an explicit override
                snap.save(d)
                self.assertEqual(json.loads((d / "manifest.json").read_text(encoding="utf-8"))["max_subspans"], 4)
                snap = AtlasSnapshot.load(d)
                with _count_instance(self.enc) as calls:
                    snap.maintain(add_or_edit_sources=[(sid, v2)], encoder=self.enc)  # omitted: inherits 4
                self.assertEqual({ms for _, ms in calls}, {4})
                encoded = sum(n for n, _ in calls)
                if first_override == 1:
                    self.assertEqual(encoded, total2)  # rows keyed under max_subspans=1 never serve 4
                else:
                    self.assertLess(encoded, total2)  # control: same history under 4 reuses

    def test_invalid_config_fails_closed_and_legacy_manifests_default(self) -> None:
        for bad in ({"max_subspans": 0}, {"max_subspans": True}, {"min_bytes": 0}, {"max_bytes": 299},
                    {"overlap_bytes": 300}, {"overlap_bytes": -1}, {"max_bytes": 1024.0}):
            with self.subTest(ctor=bad), self.assertRaises(ValueError):
                AtlasSnapshot(dim=8, **bad)
        snap = AtlasSnapshot.build_from_sources(self.srcs, self.enc)
        before = (snap.data_version, snap._n_active)
        with self.assertRaises(ValueError):
            snap.maintain(add_or_edit_sources=[("src/a.txt", b"x" * 400)], encoder=self.enc, overlap_bytes=300)
        self.assertEqual((snap.data_version, snap._n_active), before)
        d = self.root / "s"
        snap.save(d)
        raw = json.loads((d / "manifest.json").read_text(encoding="utf-8"))

        def load_with(**patch) -> AtlasSnapshot:
            m = {k: v for k, v in raw.items() if k not in patch or patch[k] is not ...}
            m.update({k: v for k, v in patch.items() if v is not ...})
            (d / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
            return AtlasSnapshot.load(d)

        for bad in ({"overlap_bytes": 300}, {"max_subspans": True}, {"max_subspans": "4"}, {"max_bytes": None}):
            with self.subTest(manifest=bad), self.assertRaises(ValueError):
                load_with(**bad)
        legacy = load_with(max_subspans=..., min_bytes=..., max_bytes=..., overlap_bytes=...)
        self.assertEqual((legacy.max_subspans, legacy.min_bytes, legacy.max_bytes, legacy.overlap_bytes),
                         (4, 300, 1024, 0))


class SinglePassRedactionTests(unittest.TestCase):
    def setUp(self) -> None:
        rng = random.Random(7)
        head = "\n\n".join(_para(rng) for _ in range(4)).encode()
        self.sources = [
            ("src/plain.txt", _doc(3)),
            ("src/secret.txt", head + b"\ntoken = " + SECRET_A + b"\n\n" + head[::-1]),
            ("src/nul.txt", head + b"\nk=" + SECRET_A[:20] + b"\x00" + SECRET_A[20:] + b"\x00\x00 tail\n" + head),
            ("src/pem.txt", _pem_doc(5)[0]),
            (WITHHELD, _doc(4)),
        ]
        self.empties = ["src/empty.txt"]
        self.enc = HashingEncoder(dim=64)

    def _reference(self, sources):
        """Independent oracle (`_units` / `_line_hashes`), never the refactored snapshot helpers."""
        units = [u for sid, data in sources for u in _units(sid, data)]
        lines = {sid: _line_hashes(data) for sid, data in sources if not snap_mod.is_withheld_path(sid)}
        return snap_mod._encoder_texts(units, True, TOKENIZER_VERSION_V3), units, lines

    def test_cross_chunk_boundary_secret_premise_and_oracle_agreement(self) -> None:
        data, (s0, s1) = _pem_doc(5)
        units = chunk_bytes("src/pem.txt", data)
        cuts = sorted({u.byte_end for u in units[:-1]} | {u.byte_start for u in units[1:]})
        self.assertTrue([c for c in cuts if s0 < c < s1], (cuts, s0, s1))  # a cut falls INSIDE the secret
        redacted, _ = _redact_v3(data)
        self.assertLessEqual(set(redacted[s0:s1]), {ord(" "), ord("\n")})  # whole-source: fully dropped
        straddle = [u for u in units if u.byte_start < s1 and u.byte_end > s0]
        local = [_redact_v3(data[u.byte_start:u.byte_end])[0] for u in straddle]
        # Chunk-local redaction would leak payload lines of a chunk that lacks the BEGIN header.
        self.assertTrue(any(lo != redacted[u.byte_start:u.byte_end] for lo, u in zip(local, straddle)))
        for sid, src in self.sources + [("src/empty.txt", b"")]:
            with self.subTest(sid=sid):
                self.assertEqual(snap_mod._sanitized_units(chunk_bytes(sid, src), src, TOKENIZER_VERSION_V3),
                                 _units(sid, src))
                self.assertEqual(snap_mod._redacted_line_hashes(src), _line_hashes(src))
        pem_units = [u for u in snap_mod._sanitized_units(units, data, TOKENIZER_VERSION_V3)
                     if u.byte_start < s1 and u.byte_end > s0]
        self.assertGreaterEqual(len(pem_units), 2)  # the secret spans a cut
        for u in pem_units:  # no PEM payload byte survives in any stored unit text
            lo, hi = max(u.byte_start, s0), min(u.byte_end, s1)
            self.assertLessEqual(set(u.text.encode()[lo - u.byte_start:hi - u.byte_start]), {32, 10})

    def _assert_single_pass(self, calls: Counter, sources) -> None:
        digests = {hashlib.sha256(d).hexdigest() for _, d in sources}
        self.assertTrue(calls)
        self.assertLessEqual(max(calls.values()), 1, calls)
        self.assertLessEqual(set(calls), digests)

    def _assert_same(self, snap: AtlasSnapshot, texts_seen, sources) -> None:
        texts, units, lines = self._reference(sources)
        self.assertEqual(texts_seen, texts)  # bitwise-identical sanitized unit texts reach the encoder
        live = [snap._pointer_at(u) for u in sorted(snap.active_ids) if snap._pointer_at(u).source_id in dict(sources)]
        self.assertEqual([(p.source_id, p.byte_start, p.byte_end, p.sha256, p.line_start, p.line_end) for p in live],
                         [(u.source_id, u.byte_start, u.byte_end, u.sha256, u.line_start, u.line_end) for u in units])
        for sid, want in lines.items():
            self.assertEqual(snap._active_line_hashes[sid], want)
        self.assertNotIn(WITHHELD, snap._active_line_hashes)

    def _texts(self):
        seen: list[str] = []
        real = self.enc.encode_units

        def spy(texts, *, max_subspans=4):
            seen.extend(texts)
            return real(texts, max_subspans=max_subspans)

        return seen, spy

    def test_pure_consumers_match_the_wrappers_bitwise(self) -> None:
        for tv in (TOKENIZER_VERSION_V2, TOKENIZER_VERSION_V3):
            for sid, data in self.sources + [("src/empty.txt", b"")]:
                with self.subTest(tv=tv, sid=sid):
                    units = chunk_bytes(sid, data)
                    want = (snap_mod._sanitized_units(units, data, tv),
                            None if snap_mod.is_withheld_path(sid) else snap_mod._redacted_line_hashes(data))
                    with _count_redactions() as calls:
                        got = snap_mod._redact_units_and_lines(sid, data, units, tv)
                    self.assertEqual(got, want)
                    expected_calls = int(bool(data) and (not snap_mod.is_withheld_path(sid) or tv >= TOKENIZER_VERSION_V3))
                    self.assertEqual(sum(calls.values()), expected_calls)
        self.assertNotEqual(snap_mod._redacted_line_hashes(self.sources[1][1]),
                            snap_mod._line_hashes_lf(self.sources[1][1]))  # premise: the secret is redacted

    def test_build_from_sources_redacts_each_source_once(self) -> None:
        seen, spy = self._texts()
        self.enc.encode_units = spy
        with _count_redactions() as calls:
            snap = AtlasSnapshot.build_from_sources(self.sources, self.enc, empty_sources=self.empties)
        self._assert_single_pass(calls, self.sources)
        self._assert_same(snap, seen, self.sources)
        self.assertEqual(snap._active_line_hashes["src/empty.txt"], ())

    def test_maintain_bootstrap_and_incremental_redact_each_source_once(self) -> None:
        seen, spy = self._texts()
        self.enc.encode_units = spy
        snap = AtlasSnapshot(dim=64, encoder_id=self.enc.model_id)
        with _count_redactions() as calls:
            snap.maintain(add_or_edit_sources=self.sources, empty_sources=self.empties, encoder=self.enc,
                          rotate_epoch=True)
        self._assert_single_pass(calls, self.sources)
        self._assert_same(snap, seen, self.sources)
        self.assertEqual(snap._active_line_hashes["src/empty.txt"], ())
        edited = [("src/secret.txt", self.sources[1][1].replace(SECRET_A, SECRET_B) + b"\nmore vault text\n"),
                  (WITHHELD, _edit_last(self.sources[3][1], "quota"))]
        seen.clear()
        # Lookup off: the encoder sees every staged unit text (with reuse on it would see only misses).
        with _count_redactions() as calls, mock.patch.object(snap_mod, "_REUSE_LOOKUP", False):
            snap.maintain(add_or_edit_sources=edited, encoder=self.enc)
        self._assert_single_pass(calls, edited)
        self._assert_same(snap, seen, edited)


class ImmutableSourcesTests(unittest.TestCase):
    """The caller's sequence and buffers are read exactly once: mutating either while the encoder runs
    can never reach the census, pointers or line digests."""

    def setUp(self) -> None:
        self.enc = HashingEncoder(dim=64)
        self.init = {"src/a.txt": _doc(21), "src/secret.txt": b"key = " + SECRET_A + b"\n" + _doc(22)}

    def _mutating_encoder(self, caller: list, bufs: list) -> list[int]:
        fired: list[int] = []
        real = self.enc.encode_units

        def mutate(texts, *, max_subspans=4):
            fired.append(len(texts))
            for _, buf in bufs:
                buf[:] = b"MUTATED " + bytes(buf[:40])  # in-place buffer mutation
            caller[:] = [("src/a.txt", b"evil text\n"), ("src/zzz.txt", b"injected\n")]  # sequence mutation
            return real(texts, max_subspans=max_subspans)

        self.enc.encode_units = mutate
        return fired

    def _assert_initial_bytes(self, snap: AtlasSnapshot) -> None:
        self.assertEqual(snap.active_source_ids(), set(self.init))
        for sid, data in self.init.items():
            sha = hashlib.sha256(data).hexdigest()
            self.assertEqual((snap.source_census[sid]["content_sha256"], snap.source_census[sid]["byte_len"]),
                             (sha, len(data)))
            ptrs = [snap._pointer_at(u) for u in sorted(snap.source_to_units[sid])]
            self.assertEqual([(p.byte_start, p.byte_end, p.sha256, p.source_version) for p in ptrs],
                             [(u.byte_start, u.byte_end, u.sha256, sha[:16]) for u in _units(sid, data)])
            self.assertEqual(snap._active_line_hashes[sid], _line_hashes(data))

    def test_atlas_maintain_freezes_caller_sources_before_encoding(self) -> None:
        bufs = [(sid, bytearray(d)) for sid, d in self.init.items()]
        caller = list(bufs)
        fired = self._mutating_encoder(caller, bufs)
        atlas = Atlas(AtlasSnapshot(dim=64, encoder_id=self.enc.model_id), self.enc)
        atlas.maintain(add_or_edit_sources=caller, rotate_epoch=True)
        self.assertTrue(fired)  # the mutation really ran mid-transaction
        self.assertEqual(caller[0][0], "src/a.txt")
        self.assertEqual(caller[0][1], b"evil text\n")
        self._assert_initial_bytes(atlas.snapshot)

    def test_build_from_sources_freezes_caller_buffers_before_encoding(self) -> None:
        bufs = [(sid, bytearray(d)) for sid, d in self.init.items()]
        caller = list(bufs)
        fired = self._mutating_encoder(caller, bufs)
        snap = AtlasSnapshot.build_from_sources(caller, self.enc)
        self.assertTrue(fired)
        self._assert_initial_bytes(snap)

    def test_non_bytes_payload_and_missing_staged_line_hashes_fail_closed(self) -> None:
        snap = AtlasSnapshot.build_from_sources([("src/a.txt", _doc(1))], self.enc)
        before = (snap.data_version, snap._n_active)
        for bad in (7, "text", None):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                snap.maintain(add_or_edit_sources=[("src/b.txt", bad)], encoder=self.enc)
        self.assertEqual((snap.data_version, snap._n_active), before)
        nxt = snap.data_version + 1
        with self.assertRaisesRegex(RuntimeError, "missing pre-staged line hashes"):
            snap._plan_provenance((("src/b.txt", b"new text\n"),), (), set(), {}, nxt, line_hashes={})
        # A withheld path keeps no digests and an empty source has none: neither needs a staged entry.
        _, lines, _, _, _ = snap._plan_provenance(
            ((WITHHELD, b"x\n"), ("src/e.txt", b"")), ("src/e2.txt",), set(), {}, nxt, line_hashes={},
        )
        self.assertEqual(lines, {"src/e.txt": (), "src/e2.txt": ()})


class CliMatrixTests(_Case):
    def setUp(self) -> None:
        super().setUp()
        self.corpus = self.root / "corpus"
        self.corpus.mkdir()
        self.files = {"a.txt": _doc(11, 14), "b.txt": _doc(12, 14), "notes/c.txt": _doc(13, 6)}
        for name, data in self.files.items():
            (self.corpus / name).parent.mkdir(parents=True, exist_ok=True)
            (self.corpus / name).write_bytes(data)

    def _run(self, *argv) -> dict | str:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(cli.main([str(a) for a in argv]), 0)
        out = buf.getvalue()
        return json.loads(out) if out.lstrip().startswith("{") else out

    def _maintain(self, idx: Path, *extra) -> dict:
        return self._run("maintain", self.corpus, "--index", idx, *extra)

    def _meta(self, idx: Path) -> dict:
        return json.loads((idx / "manifest.json").read_text(encoding="utf-8"))

    def _edit(self, name: str, tail: str) -> tuple[bytes, bytes]:
        old = (self.corpus / name).read_bytes()
        new = _edit_last(old, tail)
        (self.corpus / name).write_bytes(new)
        return old, new

    def _rejects(self, *argv, scan_ok: bool = False) -> str:
        guard = (contextlib.nullcontext() if scan_ok
                 else mock.patch.object(cli, "_scan_corpus", side_effect=AssertionError("scanned before rejecting")))
        with guard, self.assertRaises(SystemExit) as cm, contextlib.redirect_stderr(io.StringIO()):
            cli.main([str(a) for a in argv])
        return str(cm.exception.code)

    def test_former_fast_cpu_requires_nonpreset_maintenance(self) -> None:
        idx = self.root / "former_fast"
        onnx = ("--onnx-model", self.onnx)
        self._maintain(idx, *onnx, "--max-subspans", "1", "--max-bytes", "2048",
                       "--no-moments", "--dense-storage", "fp32", "--batch-size", "1")
        msg = self._rejects("maintain", self.corpus, "--index", idx, *onnx, "--fast-cpu")
        for needle in ("--fast-cpu", "1024", "rebuild", "fail-closed"):
            self.assertIn(needle, msg)
        _, new = self._edit("a.txt", "vault quota ledger")
        self.assertEqual(self._maintain(idx, *onnx)["sources_added_or_edited"], 1)
        meta = self._meta(idx)
        self.assertEqual([meta[k] for k in ("max_subspans", "min_bytes", "max_bytes", "overlap_bytes", "enable_moments")],
                         [1, 300, 2048, 0, False])
        self.assertEqual(cli.manifest_dense_storage(meta), "fp32")
        snap = AtlasSnapshot.load(idx)
        got_spans = [(snap._pointer_at(u).byte_start, snap._pointer_at(u).byte_end)
                     for u in sorted(snap.source_to_units["a.txt"])]
        self.assertEqual(got_spans, [(u.byte_start, u.byte_end) for u in _units("a.txt", new, 2048)])

    def test_fast_cpu_build_reuse_inheritance_and_rejections(self) -> None:
        onnx = ("--onnx-model", self.onnx)
        fast = self.root / "fast"
        with _count_onnx_class() as calls:
            self._maintain(fast, *onnx, "--fast-cpu")
        self.assertEqual({(ms, bs) for _, ms, bs in calls}, {(1, 1)})
        meta = self._meta(fast)
        self.assertEqual([meta[k] for k in ("max_subspans", "min_bytes", "max_bytes", "overlap_bytes", "enable_moments")],
                         [1, 300, 1024, 0, False])
        self.assertEqual(cli.manifest_dense_storage(meta), "fp32")
        self.assertNotEqual(meta["format"], snap_mod.FORMAT_V4)
        self.assertIn("reuse_keys", meta)
        # Incremental edit inside one file: positive in-file reuse under the fast preset.
        old, new = self._edit("a.txt", "vault quota ledger")
        total, hits = len(_units("a.txt", new, 1024)), _hits("a.txt", old, new, 1024)
        self.assertTrue(0 < hits < total, (hits, total))
        with _count_onnx_class() as calls:
            out = self._maintain(fast, *onnx, "--fast-cpu")
        self.assertEqual(out["sources_added_or_edited"], 1)
        self.assertEqual(sum(n for n, _, _ in calls), total - hits)
        self.assertEqual({(ms, bs) for _, ms, bs in calls}, {(1, 1)})
        # Explicit values matching the preset are accepted on both fresh and existing fast indexes.
        self._maintain(self.root / "fast2", *onnx, "--fast-cpu", "--max-subspans", "1", "--max-bytes", "1024",
                       "--no-moments", "--batch-size", "1", "--dense-storage", "fp32")
        self._maintain(fast, *onnx, "--fast-cpu", "--max-subspans", "1", "--max-bytes", "1024",
                       "--no-moments", "--batch-size", "1", "--dense-storage", "fp32")
        # Fresh-index rejections fail before the index directory even exists.
        fresh = self.root / "never"
        msg_no_onnx = self._rejects("maintain", self.corpus, "--index", fresh, "--fast-cpu")
        self.assertIn("--onnx-model", msg_no_onnx)
        self.assertIn("fail-closed", msg_no_onnx)
        self.assertFalse(fresh.exists())
        msg_2048 = self._rejects("maintain", self.corpus, "--index", fresh, *onnx, "--fast-cpu", "--max-bytes", "2048")
        self.assertIn("1024", msg_2048)
        self.assertIn("fail-closed", msg_2048)
        self.assertFalse(fresh.exists())
        for argv in (("--fast-cpu",), ("--batch-size", "8"), (*onnx, "--fast-cpu", "--max-subspans", "4"),
                     (*onnx, "--fast-cpu", "--max-bytes", "2048"), (*onnx, "--fast-cpu", "--batch-size", "16"),
                     (*onnx, "--fast-cpu", "--batch-size", "32"), (*onnx, "--fast-cpu", "--batch-size", "2"),
                     (*onnx, "--fast-cpu", "--dense-storage", "int8"), (*onnx, "--batch-size", "0"),
                     (*onnx, "--batch-size", "33"), ("--max-subspans", "0"), ("--max-bytes", "299"),
                     (*onnx, "--salient"), (*onnx, "--fast-cpu", "--moments"), ("--moments", "--no-moments"),
                     (*onnx, "--fast-cpu", "--moments", "--no-moments")):
            with self.subTest(fresh=argv):
                self._rejects("maintain", self.corpus, "--index", fresh, *argv)
                self.assertFalse(fresh.exists())
        # Existing-index rejections (before any scan).
        std = self.root / "std"
        self._maintain(std, *onnx, "--max-subspans", "4", "--moments")  # the legacy ONNX structure, opted into
        self.assertEqual([self._meta(std)[k] for k in ("max_subspans", "max_bytes", "enable_moments")], [4, 1024, True])
        for idx, argv in ((fast, ()), (fast, ("--encoder", "hashing")), (std, ()), (std, (*onnx, "--fast-cpu")),
                          (std, (*onnx, "--max-subspans", "1")), (std, (*onnx, "--max-bytes", "2048")),
                          (std, (*onnx, "--no-moments")), (fast, (*onnx, "--max-subspans", "4")),
                          (fast, (*onnx, "--max-bytes", "2048")), (fast, (*onnx, "--moments")),
                          (fast, (*onnx, "--fast-cpu", "--moments")), (std, (*onnx, "--moments", "--no-moments"))):
            with self.subTest(existing=idx.name, argv=argv):
                self._rejects("maintain", self.corpus, "--index", idx, *argv)
        self.assertIn("enable_moments=False", self._rejects("maintain", self.corpus, "--index", fast, *onnx,
                                                            "--moments"))
        # Matching explicit values are accepted; an omitted moments flag inherits the persisted True.
        self._maintain(std, *onnx, "--max-subspans", "4", "--max-bytes", "1024", "--moments")
        self._maintain(std, *onnx)
        self.assertEqual([self._meta(std)[k] for k in ("max_subspans", "max_bytes", "enable_moments")], [4, 1024, True])
        self.assertIn("fail-closed", self._rejects("maintain", self.corpus, "--index", fast, *onnx, "--fast-cpu",
                                                   "--batch-size", "32"))
        # Omitted structure inherits the persisted fast settings; a runtime batch size above 1 runs, but
        # re-encodes every unit and drops the reuse table (never manufactured for unkeyed vectors).
        old, new = self._edit("a.txt", "refund drift")
        with _count_onnx_class() as calls:
            self._maintain(fast, *onnx, "--batch-size", "8")
        self.assertEqual({(ms, bs) for _, ms, bs in calls}, {(1, 8)})
        self.assertEqual(sum(n for n, _, _ in calls), len(_units("a.txt", new, 1024)))
        meta = self._meta(fast)
        self.assertEqual([meta[k] for k in ("max_subspans", "max_bytes", "enable_moments")], [1, 1024, False])
        self.assertNotIn("reuse_keys", meta)
        (fast / cli.SALIENT_FILE).write_bytes(b"")
        self.assertIn("salient", self._rejects("maintain", self.corpus, "--index", fast, *onnx))
        with self.assertRaises(SystemExit):
            cli._check_salient_encoder_supported(self._enc())

    def test_fast_cpu_is_batch_size_one_and_exact_on_the_if_b_gt_2_counterexample(self) -> None:
        model = self._tiny_bge("if_b", variant="if_b_gt_2")
        flag = ("--onnx-model", model)
        idx = self.root / "ifb"
        for bs in ("32", "16"):  # rejected in the pre-lock pin: no index dir, no lockfile, no model load
            with self.subTest(bs=bs), mock.patch.object(OnnxCpuEncoder, "_ensure_loaded_locked",
                                                        side_effect=AssertionError("model loaded")):
                self.assertIn("fail-closed", self._rejects("maintain", self.corpus, "--index", idx, *flag,
                                                           "--fast-cpu", "--batch-size", bs))
                self.assertFalse(idx.exists())
        with _count_onnx_class() as calls:
            self._maintain(idx, *flag, "--fast-cpu")
        self.assertEqual({(ms, bs) for _, ms, bs in calls}, {(1, 1)})
        self.assertIn("reuse_keys", self._meta(idx))
        old, new = self._edit("a.txt", "vault quota ledger")
        total, hits = len(_units("a.txt", new, 1024)), _hits("a.txt", old, new, 1024)
        self.assertTrue(0 < hits < total, (hits, total))
        with _count_onnx_class() as calls:
            self._maintain(idx, *flag, "--fast-cpu")
        self.assertEqual(sum(n for n, _, _ in calls), total - hits)  # in-file reuse
        # Exact: every reused row equals a from-scratch --fast-cpu encode of the edited corpus, bitwise.
        self._maintain(self.root / "ifb_ref", *flag, "--fast-cpu")
        got, ref = AtlasSnapshot.load(idx), AtlasSnapshot.load(self.root / "ifb_ref")

        def rows(snap):
            return {(p.source_id, p.byte_start, p.byte_end, p.sha256): snap._X[u]
                    for u in sorted(snap.active_ids) for p in [snap._pointer_at(u)]}

        g, r = rows(got), rows(ref)
        self.assertEqual(set(g), set(r))
        self.assertEqual(max(float(np.abs(g[k] - r[k]).max()) for k in g), 0.0)
        self.assertIn("fail-closed", self._rejects("maintain", self.corpus, "--index", idx, *flag, "--fast-cpu",
                                                   "--batch-size", "32"))

    def test_fast_cpu_rejects_corrupt_or_nondeterministic_models_before_scanning(self) -> None:
        missing = self.root / "missing" / "bge_tiny.onnx"
        corrupt = self._tiny_bge("corrupt")
        corrupt.write_bytes(b"\x08\x07 definitely not a protobuf model")
        rnd = self._tiny_bge("rnd", variant="random")
        for model, needle in ((missing, "not found"), (corrupt, "failed to load"), (rnd, "determinism check")):
            with self.subTest(model=model.parent.name):
                msg = self._rejects("maintain", self.corpus, "--index", self.root / f"idx_{model.parent.name}",
                                    "--onnx-model", model, "--fast-cpu")
                self.assertIn(needle, msg)
                self.assertIn("fail-closed", msg)

    def test_malformed_persisted_settings_reject_before_scanning(self) -> None:
        idx = self.root / "std"
        self._maintain(idx, "--encoder", "hashing")
        pristine = json.loads((idx / "manifest.json").read_text(encoding="utf-8"))
        for patch, extra in (({"max_subspans": True}, ()), ({"max_subspans": True}, ("--max-subspans", "1")),
                             ({"overlap_bytes": 300}, ()), ({"overlap_bytes": -1}, ()), ({"min_bytes": 0}, ()),
                             ({"max_bytes": "1024"}, ()), ({"max_bytes": 299}, ()), ({"enable_moments": 1}, ()),
                             ({"enable_moments": "false"}, ("--no-moments",))):
            with self.subTest(patch=patch, extra=extra):
                (idx / "manifest.json").write_text(json.dumps({**pristine, **patch}), encoding="utf-8")
                msg = self._rejects("maintain", self.corpus, "--index", idx, "--encoder", "hashing", *extra)
                self.assertIn("Malformed atlas manifest", msg)
        (idx / "manifest.json").write_text(json.dumps(pristine), encoding="utf-8")
        self._maintain(idx, "--encoder", "hashing")  # the pristine manifest still maintains

    def test_orient_tail_lift_matrix(self) -> None:
        idx = self.root / "fast"
        self._maintain(idx, "--onnx-model", self.onnx, "--fast-cpu")
        base = ("orient", "vault quota ledger", "--index", idx, "--onnx-model", self.onnx, "--json")
        real = Atlas.orient

        def run(*extra) -> tuple[dict, dict]:
            with mock.patch.object(Atlas, "orient", autospec=True, side_effect=real) as spy:
                out = self._run(*base, *extra)
            (call,) = spy.call_args_list
            return out, call.kwargs

        _, kw = run("--k", "5")
        self.assertEqual(set(kw), {"k", "sig_2hop", "hop2_quota", "max_per_source"})  # legacy call unchanged
        for k in (1, 2, 3, 8, 11):
            for sig in ((), ("--sig-2hop",)):
                with self.subTest(k=k, sig=sig):
                    out, kw = run("--tail-lift", "--k", str(k), *sig)
                    self.assertTrue(out["pointers"])
                    self.assertEqual(
                        {n: kw[n] for n in ("evidence_set", "hybrid_bm25", "folder_diversity", "fusion_mode",
                                            "n_seeds", "hop2_quota", "sig_2hop", "k")},
                        {"evidence_set": True, "hybrid_bm25": True, "folder_diversity": True,
                         "fusion_mode": "tail_lift", "n_seeds": max(8, k), "hop2_quota": min(3, k),
                         "sig_2hop": bool(sig), "k": k},
                    )
        with mock.patch.object(Atlas, "orient", autospec=True, side_effect=real) as spy:  # human-readable
            text = self._run(*base[:-1], "--tail-lift", "--k", "11")
        (call,) = spy.call_args_list
        self.assertEqual((call.kwargs["n_seeds"], call.kwargs["hop2_quota"], call.kwargs["fusion_mode"]),
                         (11, 3, "tail_lift"))
        self.assertIsInstance(text, str)
        rows = text.strip().splitlines()[1:]
        self.assertTrue(rows)
        for row in rows:
            self.assertRegex(row, r"^\[\w[\w-]*\] -?\d+\.\d{3} (a|b|notes/c)\.txt:L\d+-L\d+ bytes=\[\d+:\d+\] sha=[0-9a-f]{12}$")
        _, kw = run("--evidence-set", "--hybrid-bm25", "--fusion-mode", "tail_lift", "--k", "4")
        self.assertEqual((kw["fusion_mode"], kw["n_seeds"], "folder_diversity" in kw), ("tail_lift", 8, False))
        _, kw = run("--hybrid-bm25", "--folder-diversity")
        self.assertEqual((kw["hybrid_bm25"], kw["folder_diversity"], "evidence_set" in kw, "n_seeds" in kw),
                         (True, True, False, False))
        bare = ("orient", "q", "--index", self.root / "missing")  # validation precedes any index access
        for argv in (("--tail-lift", "--salient"), ("--evidence-set", "--salient"), ("--hybrid-bm25", "--salient"),
                     ("--folder-diversity", "--salient"), ("--fusion-mode", "rrf", "--salient"),
                     ("--tail-lift", "--fusion-mode", "rrf"), ("--fusion-mode", "tail_lift"),
                     ("--fusion-mode", "tail_lift", "--evidence-set"), ("--fusion-mode", "tail_lift", "--hybrid-bm25")):
            with self.subTest(reject=argv):
                self.assertIn("fail-closed", self._rejects(*bare, *argv))


if __name__ == "__main__":
    unittest.main()
