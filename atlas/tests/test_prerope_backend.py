"""CPU checks for atlas.prerope_backend through the real MCP server, with the raw corpus deleted before serving."""
from __future__ import annotations

import contextlib
import dataclasses
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

import torch

from atlas import Atlas, HashingEncoder
from atlas.gpu_guard import WORKSTATION_RAM_GIB
from atlas.mcp_orient import OrientServer
from atlas.prerope_backend import (
    PreRopeBackend, SnapshotWithdrawn, _ModelPins, _build_identity, _close_all, _file_sha256, _fit_blocks_to_budget,
    _model_fingerprint, _open_pinned, make_backend,
)
from atlas.tests.test_block_compose import block_reader

FILES = {
    "alpha/policy.txt": b"Refund policy: customers may request a refund within thirty days of purchase.\n",
    "beta/notes.txt": b"Quarterly notes: the zephyrlink gateway was migrated to the new datacenter.\n",
}
SETTINGS = {"mean_keep": 6, "max_per_head": 9, "max_block_tokens": 1024, "max_units_per_block": 6}


def _call(server: OrientServer, rid: int, query: str, k: int) -> dict:
    reply = server.handle({"jsonrpc": "2.0", "id": rid, "method": "tools/call",
                           "params": {"name": "atlas_orient", "arguments": {"query": query, "k": k}}})
    return reply["result"]


class PreRopeBackendTests(unittest.TestCase):
    def setUp(self) -> None:
        self.enterContext(mock.patch("atlas.gpu_guard._host_ram_used_gib", return_value=8.0))  # host-independent
        self.enterContext(mock.patch("atlas.gpu_guard._host_ram_available_gib", return_value=32.0))
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        corpus = self.tmp / "corpus"
        for sid, raw in FILES.items():
            (corpus / sid).parent.mkdir(parents=True, exist_ok=True)
            (corpus / sid).write_bytes(raw)
        self.atlas = Atlas(encoder=HashingEncoder(dim=64))
        self.atlas.maintain(add_or_edit_sources=[(s, (corpus / s).read_bytes()) for s in sorted(FILES)],
                            withdraw_sources=[], rotate_epoch=True)
        snap = self.atlas.snapshot
        self.model_dir = self.tmp / "model"
        self.model_dir.mkdir()
        (self.model_dir / "config.json").write_text('{"fake": true}', encoding="utf-8")
        self.shard = self.model_dir / "model-00001-of-00001.safetensors"
        self.shard.write_bytes(bytes(range(256)) * 16)
        self._write_index(self.model_dir, self.shard.name)
        ident, self.sha = _build_identity(snap=snap, model_dir=self.model_dir, **SETTINGS)
        self.bank_dir = self.tmp / "bank"
        self.stage = self.bank_dir / f"build_{self.sha[:16]}"
        self.stage.mkdir(parents=True)
        r = self.reader = block_reader()
        specs = []
        for i, sid in enumerate(sorted(FILES)):
            uids = sorted(int(u) for u in snap.source_to_units[sid] if snap._is_active(int(u)))
            items = []
            for uid in uids:
                p = snap.pointers[uid]
                txt = FILES[sid][p.byte_start:p.byte_end].decode("utf-8").strip()
                items.append((uid, f"[{sid}:{p.line_start}-{p.line_end}]\n{txt}"))
            bank, ids, slots = r.exact_block_bank(items, max_total_tokens=512)
            scores = r.score_kvzip_attention(bank, corpus_ids=ids, repeat_chunk=32)
            packed = r.compress_block_prerope_int8(bank, scores, slots, mean_keep_slots=SETTINGS["mean_keep"],
                                                   max_per_head=SETTINGS["max_per_head"], int8=True)
            bid = f"blk_{i:04d}"
            packed.update(block_id=bid, source_id=sid, build_identity_sha256=self.sha, source_manifest_sha256="m" * 8)
            torch.save(packed, self.stage / f"{bid}.pt")
            specs.append({"block_id": bid, "source_id": sid, "source_unit_ids": uids, "est_tokens": 0})
        self.manifest = {"source_manifest_sha256": "m" * 8, "build_identity": ident, "build_identity_sha256": self.sha,
                         "stage_subdir": self.stage.name, "n_blocks": len(specs), "blocks": specs}
        (self.bank_dir / "block_manifest.json").write_text(json.dumps(self.manifest), encoding="utf-8")
        shutil.rmtree(corpus)  # serve-time proof: no raw corpus exists

    @staticmethod
    def _write_index(model_dir: Path, *shards: str, name: str = "model.safetensors.index.json") -> None:
        weight_map = {f"layer.{i}.weight": shard for i, shard in enumerate(shards)}
        (model_dir / name).write_text(json.dumps({"weight_map": weight_map}), encoding="utf-8")

    @staticmethod
    def _link_dir(target: Path, link: Path) -> None:
        """Real directory link on every host: a junction on Windows (needs no privilege), else a symlink."""
        if os.name == "nt":
            import _winapi

            _winapi.CreateJunction(str(target), str(link))
        else:
            os.symlink(target, link, target_is_directory=True)

    @staticmethod
    def _retarget_junction(link: Path, target: Path) -> None:
        """Rewrite a junction in place through an attribute-only handle, which no share mode refuses."""
        import _winapi
        import ctypes
        import struct

        substitute, shown = f"\\??\\{target}".encode("utf-16-le"), str(target).encode("utf-16-le")
        body = struct.pack("<4H", 0, len(substitute), len(substitute) + 2, len(shown)) + substitute + b"\0\0" + shown + b"\0\0"
        data = struct.pack("<IHH", 0xA0000003, len(body), 0) + body  # IO_REPARSE_TAG_MOUNT_POINT
        handle = _winapi.CreateFile(str(link), 0x100, 0x7, 0, _winapi.OPEN_EXISTING, 0x02200000, 0)
        try:
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            if not kernel32.DeviceIoControl(ctypes.c_void_p(handle), 0x000900A4, data, len(data), None, 0,
                                            ctypes.byref(ctypes.c_ulong()), None):  # FSCTL_SET_REPARSE_POINT
                raise ctypes.WinError(ctypes.get_last_error())
        finally:
            _winapi.CloseHandle(handle)

    def _rebind_bank(self, model_dir: Path) -> None:
        """Rebuild the bank's identity for another model directory."""
        ident, sha = _build_identity(snap=self.atlas.snapshot, model_dir=model_dir, **SETTINGS)
        for path in self.stage.glob("*.pt"):
            torch.save({**torch.load(path, map_location="cpu", weights_only=True), "build_identity_sha256": sha}, path)
        self.manifest.update(build_identity=ident, build_identity_sha256=sha)
        (self.bank_dir / "block_manifest.json").write_text(json.dumps(self.manifest), encoding="utf-8")

    def _hf_cache(self) -> tuple[Path, Path]:
        """(blobs, snapshot) of an empty Hugging Face cache repo."""
        repo = self.tmp / "hub" / "models--org--tiny"
        blobs, snapshot = repo / "blobs", repo / "snapshots" / "0123abcd"
        blobs.mkdir(parents=True)
        snapshot.mkdir(parents=True)
        return blobs, snapshot

    def _backend(self, **kw) -> PreRopeBackend:
        return PreRopeBackend(self.atlas, self.bank_dir, device=kw.pop("device", "cpu"), top_blocks=2, max_new_tokens=8,
                              _reader_factory=kw.pop("factory", lambda: self.reader), **kw)

    @staticmethod
    def _with_ordinal_provenance(base):
        n = len(base.pointers)
        return dataclasses.replace(
            base,
            pointer_terms=(("old-term",),) * n,
            pointer_dup_counts=(1,) * n,
            sibling_sources=(("old-sibling",),) * n,
            pointer_matched_terms=(("old-match",),) * n,
            pointer_other_spans=(((1, 2),),) * n,
            pointer_hot_bands=(((3, 4),),) * n,
            pointer_indexed_lines=(7,) * n,
            pointer_lanes=("dense",) * n,
            pointer_q_overlap=(1,) * n,
            pointer_obs=((1, 2),) * n,
            pointer_edited_lines=(((5, 6),),) * n,
            pointer_delta_status=("exact",) * n,
            pointer_adds=(("old-add",),) * n,
        )

    def test_merge_skips_bridge_without_quota_or_remaining_capacity(self) -> None:
        backend = self._backend()
        base = self.atlas.orient("refund", k=1)
        other_uid = next(int(u) for u in self.atlas.snapshot.active_ids if u != base.pointers[0].unit_id)
        notes = "BRIDGE_QUERY: zephyrlink gateway"
        full = dataclasses.replace(
            base, pointers=base.pointers * 2,
            pointer_roles=base.pointer_roles * 2, pointer_scores=base.pointer_scores * 2,
        )
        with mock.patch.object(self.atlas, "orient", wraps=self.atlas.orient) as extra:
            unchanged = backend._merge("refund", base, notes, {}, 2, 0, 2, 1, 10, 8)
            promoted = backend._merge("refund", full, notes, {other_uid: 1.0}, 2, 1, 2, 1, 10, 8)
            extra.assert_not_called()
        self.assertEqual(unchanged.pointers, base.pointers)
        self.assertEqual(promoted.pointers[-1].unit_id, other_uid)

    def test_merge_clears_ordinal_provenance_on_promotion_or_truncation(self) -> None:
        backend = self._backend()
        base = self._with_ordinal_provenance(self.atlas.orient("refund", k=1))
        other_uid = next(int(u) for u in self.atlas.snapshot.active_ids if u != base.pointers[0].unit_id)
        fields = (
            "pointer_terms", "pointer_dup_counts", "sibling_sources", "pointer_matched_terms",
            "pointer_other_spans", "pointer_hot_bands", "pointer_indexed_lines", "pointer_lanes",
            "pointer_q_overlap", "pointer_obs", "pointer_edited_lines", "pointer_delta_status", "pointer_adds",
        )
        promoted = backend._merge("refund", base, "", {other_uid: 1.0}, 2, 0, 2, 1, 10, 8)
        self.assertEqual(len(promoted.pointers), 2)
        for field in fields:
            self.assertEqual(getattr(promoted, field), (), field)
        unchanged = backend._merge("refund", base, "", {}, 2, 0, 2, 1, 10, 8)
        for field in fields:
            self.assertEqual(getattr(unchanged, field), getattr(base, field), field)
        two = self._with_ordinal_provenance(self.atlas.orient("refund", k=2))
        truncated = backend._merge("refund", two, "", {}, 1, 0, 2, 1, 10, 8)
        self.assertEqual(len(truncated.pointers), 1)
        for field in fields:
            self.assertEqual(getattr(truncated, field), (), field)

    def test_two_calls_zero_raw_reads_and_receipts(self) -> None:
        receipts = self.tmp / "receipts.jsonl"
        server = OrientServer(self.atlas, backend=self._backend(), receipt_path=receipts, run_id="q-test")
        k = 6
        for rid, query in enumerate(("refund within thirty days", "zephyrlink gateway datacenter"), 1):
            res = _call(server, rid, query, k)
            self.assertFalse(res["isError"])
            body = res["structuredContent"]
            self.assertLessEqual(len(body["pointers"]), k)
            self.assertEqual(body["tier1_memory_status"], "ok")
            for p in body["pointers"]:
                self.assertEqual(hashlib.sha256(FILES[p["source_id"]][p["byte_start"]:p["byte_end"]]).hexdigest(), p["sha256"])
        rows = [json.loads(line) for line in receipts.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(rows), 2)
        for row in rows:
            self.assertEqual((row["memory_status"], row["native_memory_success"], row["raw_source_reads"]), ("ok", True, 0))
            self.assertTrue(row["admitted_items"] and row["used_items"])
            self.assertGreater(row["memory_budget"]["pos_offset"], row["memory_budget"]["pad_len"])
        self.assertEqual(rows[-1]["run_totals"]["reader_invocations"], 2)

    def test_startup_fails_closed(self) -> None:
        with mock.patch.dict(os.environ, {"ATLAS_PREROPE_BANK_DIR": "", "ATLAS_PREROPE_DEVICE": "cpu"}):
            with self.assertRaises(ValueError):
                make_backend(atlas=self.atlas, index=self.tmp, encoder=None)
        with mock.patch.dict(os.environ, {"ATLAS_PREROPE_BANK_DIR": str(self.bank_dir), "ATLAS_PREROPE_DEVICE": "cpu"}):
            self.assertEqual(make_backend(atlas=self.atlas, index=self.tmp, encoder=None).name, "tier1_prerope_kvzip")
        path = self.bank_dir / "block_manifest.json"
        path.write_text(json.dumps({**self.manifest, "build_identity_sha256": "0" * 64}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "mismatch"):
            self._backend()
        path.write_text(json.dumps(self.manifest), encoding="utf-8")
        (self.stage / "blk_0001.pt").unlink()
        with self.assertRaises(FileNotFoundError):
            self._backend()

    def _mutate_shard_preserving_stat(self) -> None:
        before = self.shard.stat()
        with open(self.shard, "r+b") as fh:
            fh.seek(100)
            fh.write(b"\xff")
        os.utime(self.shard, ns=(before.st_atime_ns, before.st_mtime_ns))
        after = self.shard.stat()
        self.assertEqual((after.st_size, after.st_mtime_ns), (before.st_size, before.st_mtime_ns))

    def test_file_digest_streams_in_bounded_chunks(self) -> None:
        path, data = self.tmp / "big.bin", os.urandom((2 << 20) + 12345)  # two full chunks and a partial one
        path.write_bytes(data)
        with mock.patch.object(Path, "read_bytes", side_effect=AssertionError("full-file read")):
            self.assertEqual(_file_sha256(path), hashlib.sha256(data).hexdigest())
            _model_fingerprint(self.model_dir)

    def test_fingerprint_binds_weight_content_not_stat(self) -> None:
        original = _model_fingerprint(self.model_dir)
        os.utime(self.shard, ns=(1, 1))
        self.assertEqual(_model_fingerprint(self.model_dir), original)  # timestamps alone never invalidate a bank
        self._mutate_shard_preserving_stat()
        self.assertNotEqual(_model_fingerprint(self.model_dir), original)
        with self.assertRaisesRegex(ValueError, "build_identity_sha256 mismatch"):
            self._backend()

    def test_fingerprint_covers_nested_index_referenced_shards(self) -> None:
        for index in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
            with self.subTest(index=index):
                model = self.tmp / f"nested_{index.split('.')[0]}"
                (model / "weights" / "part").mkdir(parents=True)
                shard = model / "weights" / "part" / f"shard-1.{index.split('.')[1]}"  # found only through the index
                shard.write_bytes(b"a" * 64)
                self._write_index(model, f"weights/part/{shard.name}", name=index)
                original = _model_fingerprint(model)
                self.assertEqual(_model_fingerprint(model), original)
                shard.write_bytes(b"a" * 63 + b"b")
                self.assertNotEqual(_model_fingerprint(model), original)

    def test_indexed_shard_missing_or_unsafe_is_refused(self) -> None:
        backend = self._backend()
        moved = self.shard.rename(self.tmp / "moved.safetensors")
        with self.assertRaisesRegex(ValueError, "missing model file or broken link"):
            _model_fingerprint(self.model_dir)
        with self.assertRaisesRegex(ValueError, "missing model file or broken link"):
            self._backend()
        _, receipt = backend.orient("refund within thirty days", k=4, hop2_quota=1, max_per_source=2)
        self.assertEqual((receipt["status"], receipt["reader_invocations"]), ("fallback", 0))
        self.assertIn("missing model file", receipt["memory_budget"]["reason"])
        moved.rename(self.shard)
        for name in ("../moved.safetensors", "a/../../moved.safetensors", "a\\..\\x.safetensors", "", "a//b", "./a",
                     "/etc/x.safetensors", "C:/x.safetensors", "C:x.safetensors", str(self.shard.resolve()), 7):
            with self.subTest(name=name):
                self._write_index(self.model_dir, self.shard.name, name)
                with self.assertRaisesRegex(ValueError, "unsafe shard path"):
                    _model_fingerprint(self.model_dir)
        for raw in ("{", "[]", "{}", '{"weight_map": {}}', '{"weight_map": ["x"]}'):
            with self.subTest(raw=raw):
                (self.model_dir / "model.safetensors.index.json").write_text(raw, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "malformed weight index"):
                    _model_fingerprint(self.model_dir)

    def test_model_directory_without_a_loadable_weight_layout_is_refused(self) -> None:
        model = self.tmp / "bare"
        model.mkdir()
        # Empty, then config only, then weight-suffixed files no loader would accept as the model.
        for extra in (None, "config.json", "training_args.bin", "model-00001-of-00002.safetensors"):
            with self.subTest(extra=extra):
                if extra is not None:
                    (model / extra).write_bytes(b"{}")
                with self.assertRaisesRegex(ValueError, "no loadable model weights"):
                    _model_fingerprint(model)
        for single in ("model.safetensors", "pytorch_model.bin"):
            (model / single).write_bytes(b"w")
            self.assertRegex(_model_fingerprint(model), r"^[0-9a-f]{64}$")
            (model / single).unlink()
        self.shard.unlink()
        (self.model_dir / "model.safetensors.index.json").unlink()
        with self.assertRaisesRegex(ValueError, "no loadable model weights"):
            self._backend()

    def test_index_without_real_weights_or_empty_weight_file_is_refused(self) -> None:
        for index in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
            for shards in (("config.json",), ("weights.safetensors", "config.json"), (index,)):
                with self.subTest(index=index, shards=shards):
                    model = Path(tempfile.mkdtemp(dir=self.tmp))
                    (model / "config.json").write_text("{}", encoding="utf-8")
                    (model / "weights.safetensors").write_bytes(b"w")
                    self._write_index(model, *shards, name=index)
                    with self.assertRaisesRegex(ValueError, "references a non-weight file"):
                        _model_fingerprint(model)
        for name in ("model.safetensors", "pytorch_model.bin", "part/shard.safetensors"):
            with self.subTest(empty=name):
                model = Path(tempfile.mkdtemp(dir=self.tmp))
                (model / name).parent.mkdir(exist_ok=True)
                if "/" in name:
                    self._write_index(model, name)
                (model / name).write_bytes(b"")
                with self.assertRaisesRegex(ValueError, "empty model weight file"):
                    _model_fingerprint(model)
                (model / name).write_bytes(b"w")
                self.assertRegex(_model_fingerprint(model), r"^[0-9a-f]{64}$")
        content = self.shard.read_bytes()
        self.shard.write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "empty model weight file"):
            self._backend()
        self.shard.write_bytes(content)
        self._write_index(self.model_dir, "config.json")
        with self.assertRaisesRegex(ValueError, "references a non-weight file"):
            self._backend()

    def test_weight_name_aliasing_a_metadata_file_is_refused(self) -> None:
        real = Path.resolve

        def resolve(path, strict=False):  # a file symlink, which not every host lets a test create
            return real(path.with_name("config.json") if path.name == "part.bin" else path, strict=strict)

        for index in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
            for alias in ("hardlink", "symlink", "simulated"):
                with self.subTest(index=index, alias=alias):
                    model = Path(tempfile.mkdtemp(dir=self.tmp))
                    (model / "config.json").write_text("{}", encoding="utf-8")
                    self._write_index(model, "part.bin", name=index)
                    if alias == "symlink":
                        try:
                            os.symlink("config.json", model / "part.bin")
                        except OSError:
                            continue  # needs a privilege this host lacks; "simulated" covers the same path
                    else:
                        os.link(model / "config.json", model / "part.bin")
                    patched = mock.patch.object(Path, "resolve", resolve) if alias == "simulated" else mock.MagicMock()
                    with patched, self.assertRaisesRegex(ValueError, "resolves to a non-weight file"):
                        _model_fingerprint(model)
                    (model / "part.bin").unlink()
                    (model / "part.bin").write_bytes(b"w")
                    self.assertRegex(_model_fingerprint(model), r"^[0-9a-f]{64}$")

    def test_cache_blob_weights_are_told_from_metadata_blobs(self) -> None:
        blobs, snapshot = self._hf_cache()
        links: dict[str, str] = {}
        real = Path.resolve

        def resolve(path, strict=False):  # snapshot/<name> -> blobs/<blob>, as in a cache of file symlinks
            blob = links.get(path.name) if path.parent == snapshot else None
            return real(path if blob is None else blobs / blob, strict=strict)

        weight, config = "a" * 64, "b" * 40
        for name in (weight, config, "notes.txt", "LICENSE"):
            (blobs / name).write_bytes(b"content of " + name.encode())
        os.link(blobs / config, snapshot / "config.json")
        self._write_index(snapshot, "part.bin")
        with mock.patch.object(Path, "resolve", resolve):
            links["part.bin"] = weight
            self.assertRegex(_model_fingerprint(snapshot), r"^[0-9a-f]{64}$")
            for blob in (config, "notes.txt", "LICENSE"):
                with self.subTest(blob=blob), self.assertRaisesRegex(ValueError, "resolves to a non-weight file"):
                    links["part.bin"] = blob
                    _model_fingerprint(snapshot)

    def test_linked_shards_resolve_only_within_the_model_or_its_cache_blobs(self) -> None:
        blobs, snapshot = self._hf_cache()
        blob = blobs / "store" / "abc.safetensors"
        outside, foreign = self.tmp / "outside", self.tmp / "hub" / "models--org--other" / "blobs"
        gone = blobs / "gone"
        for directory in (blob.parent, outside, foreign, gone):
            directory.mkdir(parents=True)
            (directory / "abc.safetensors").write_bytes(b"weights")
        for name, target in (("ok", blob.parent), ("out", outside), ("other", foreign), ("dangling", gone)):
            self._link_dir(target, snapshot / name)
        shutil.rmtree(gone)
        self._write_index(snapshot, "ok/abc.safetensors")
        original = _model_fingerprint(snapshot)
        blob.write_bytes(b"weightz")
        self.assertNotEqual(_model_fingerprint(snapshot), original)  # the linked content is what is hashed
        for shard, message in (("out/abc.safetensors", "links outside"), ("other/abc.safetensors", "links outside"),
                               ("dangling/abc.safetensors", "broken link"), ("ok", "not a regular file")):
            with self.subTest(shard=shard):
                self._write_index(snapshot, shard)
                with self.assertRaisesRegex(ValueError, message):
                    _model_fingerprint(snapshot)
        plain = self.tmp / "plain"  # not a cache snapshot: a sibling `blobs` directory grants nothing
        plain.mkdir()
        self._link_dir(blob.parent, plain / "ok")
        self._write_index(plain, "ok/abc.safetensors")
        with self.assertRaisesRegex(ValueError, "links outside"):
            _model_fingerprint(plain)
        os.rename(snapshot / "model.safetensors.index.json", snapshot / "spare")
        self._link_dir(blob.parent, snapshot / "config.json")  # config files obey the same policy
        (snapshot / "model.safetensors").write_bytes(b"w")
        with self.assertRaisesRegex(ValueError, "not a regular file"):
            _model_fingerprint(snapshot)

    def test_file_symlinked_cache_shard(self) -> None:
        blobs, snapshot = self._hf_cache()
        blob = blobs / "abc"
        blob.write_bytes(b"weights")
        try:
            os.symlink(os.path.join("..", "..", "blobs", "abc"), snapshot / "model.safetensors")
        except OSError:
            self.skipTest("file symlinks need a privilege this host lacks (directory links are covered above)")
        original = _model_fingerprint(snapshot)
        blob.write_bytes(b"weightz")
        self.assertNotEqual(_model_fingerprint(snapshot), original)
        blob.unlink()  # now a broken link
        with self.assertRaisesRegex(ValueError, "broken link"):
            _model_fingerprint(snapshot)

    def _allow_writes_while_pinned(self) -> None:
        """Pin with every Win32 share mode, as on a host whose OS refuses no write: detection alone must hold."""
        self.enterContext(mock.patch("atlas.prerope_backend._PIN_SHARE_MODE", 0x7))

    def _assert_load_race_fallback(self, result, receipt, reason: str) -> None:
        tier0 = self.atlas.orient("refund within thirty days", k=4, sig_2hop=False, hop2_quota=0, max_per_source=2)
        self.assertEqual(result.pointers, tier0.pointers)
        self.assertEqual(result.orientation_text, tier0.orientation_text)
        self.assertEqual((receipt["status"], receipt["fallback"], receipt["reader_invocations"], receipt["used_items"]),
                         ("fallback", True, 0, []))
        self.assertIn("model content changed during reader load", receipt["memory_budget"]["reason"])
        self.assertIn(reason, receipt["memory_budget"]["reason"])

    def test_model_change_between_validation_and_reader_load_falls_back(self) -> None:
        self._allow_writes_while_pinned()
        config, original = self.model_dir / "config.json", self.shard.read_bytes()
        changes = {
            "shard": (self._mutate_shard_preserving_stat, "digest mismatch"),
            "config": (lambda: config.write_text('{"fake": 1}', encoding="utf-8"), "digest mismatch"),
            "removed": (self.shard.unlink, "missing model file"),
        }
        for device in ("cpu", "cuda:0"):
            for name, (change, reason) in changes.items():
                with self.subTest(device=device, change=name):
                    reader = mock.MagicMock()

                    def factory():
                        change()  # after the pre-load validation, before construction completes
                        return reader

                    with mock.patch.object(PreRopeBackend, "_generate") as generate:
                        if device == "cpu":
                            backend = self._backend(factory=factory)
                            result, receipt = backend.orient("refund within thirty days", k=4, hop2_quota=1,
                                                             max_per_source=2)
                            self.assertIsNone(backend._reader)  # an unverified reader is never cached
                        else:
                            receipt, _ = self._cuda_orient(factory)
                            result = self.cuda_result
                    self._assert_load_race_fallback(result, receipt, reason)
                    reader.close.assert_called_once()
                    reader.tokenizer.assert_not_called()
                    reader.compose_prerope_blocks.assert_not_called()
                    generate.assert_not_called()
                    self.shard.write_bytes(original)
                    config.write_text('{"fake": true}', encoding="utf-8")
        backend._reader_factory = lambda: self.reader  # not wedged: restored content loads, verifies and is cached
        _, receipt = backend.orient("refund within thirty days", k=4, hop2_quota=1, max_per_source=2)
        self.assertEqual(receipt["status"], "ok")
        self.assertIs(backend._reader, self.reader)

    def test_cuda_default_reader_load_race_aborts_before_sink_prefill(self) -> None:
        from atlas.kv_reader import NativeKvReader

        self._allow_writes_while_pinned()
        model, tokenizer = self._fake_model()

        def load(_reader):
            self._mutate_shard_preserving_stat()
            return model

        with mock.patch("transformers.AutoTokenizer.from_pretrained", return_value=tokenizer), \
                mock.patch.object(NativeKvReader, "_load_model", load), \
                mock.patch.object(NativeKvReader, "close", autospec=True, side_effect=NativeKvReader.close) as close, \
                mock.patch.object(PreRopeBackend, "_generate") as generate:
            receipt, calls = self._cuda_orient(None)
        self._assert_load_race_fallback(self.cuda_result, receipt, "digest mismatch")
        close.assert_called_once()
        self.assertIsNone(close.call_args.args[0].model)
        model.model.assert_not_called()  # not even the sink prefill ran on the changed weights
        tokenizer.assert_not_called()
        generate.assert_not_called()
        self.assertNotIn("after_model_load", calls)

    def _swap_in_place(self, content: bytes) -> None:
        self.shard.write_bytes(content)

    def _swap_file(self, content: bytes) -> None:
        """Same name, size and timestamps, but another file."""
        before = self.shard.stat()
        spare = self.shard.with_name("spare.tmp")
        spare.write_bytes(content)  # allocated while the old file exists, so never its recycled inode
        self.shard.unlink()
        spare.rename(self.shard)
        os.utime(self.shard, ns=(before.st_atime_ns, before.st_mtime_ns))

    def _swap_single_file(self, content: bytes) -> None:
        """An uncovered model.safetensors, which a loader prefers over the index, then none again."""
        single = self.model_dir / "model.safetensors"
        single.unlink() if single.exists() else single.write_bytes(content)

    def test_model_change_undone_before_the_load_ends_never_reaches_composition(self) -> None:
        from atlas.kv_reader import NativeKvReader

        original = self.shard.read_bytes()
        changed = original[:-1] + b"\x00"
        for locked in (True, False):
            if locked and os.name != "nt":
                continue  # only Windows refuses the swap itself; detection is what every other host relies on
            for swap in (self._swap_in_place, self._swap_file, self._swap_single_file):
                for path in ("cpu", "cuda", "cuda_default"):
                    if locked and swap == self._swap_single_file:
                        continue  # adding a file is never refused, only detected
                    with self.subTest(locked=locked, swap=swap.__name__, path=path):
                        self.assertEqual(self.shard.read_bytes(), original)
                        reader, seen = mock.MagicMock(), []
                        model, tokenizer = self._fake_model()

                        def load(*_a):
                            swap(changed)  # A -> B
                            seen.append(b"".join(p.read_bytes() for p in self.model_dir.glob("*.safetensors")))
                            swap(original)  # B -> A before the post-load validation
                            return model if path == "cuda_default" else reader

                        with mock.patch("atlas.prerope_backend._PIN_SHARE_MODE", 0x1 if locked else 0x7), \
                                mock.patch("transformers.AutoTokenizer.from_pretrained", return_value=tokenizer), \
                                mock.patch.object(NativeKvReader, "_load_model", load), \
                                mock.patch.object(PreRopeBackend, "_generate") as generate:
                            if path == "cpu":
                                backend = self._backend(factory=load)
                                result, receipt = backend.orient("refund within thirty days", k=4, hop2_quota=1,
                                                                 max_per_source=2)
                                self.assertIsNone(backend._reader)
                                self.assertIsNone(backend._reader_pins)
                            else:
                                receipt, _ = self._cuda_orient(None if path == "cuda_default" else load)
                                result = self.cuda_result
                        if locked:
                            self.assertEqual(seen, [])  # B never even existed
                            self.assertEqual((receipt["status"], receipt["reader_invocations"]), ("fallback", 0))
                            self.assertIn("PermissionError", receipt["memory_budget"]["reason"])
                            if (spare := self.model_dir / "spare.tmp").exists():
                                spare.unlink()
                        else:
                            self.assertIn(changed, seen[0])  # the loader did read B
                            self._assert_load_race_fallback(result, receipt, "modified or replaced while pinned")
                            if path != "cuda_default":
                                reader.close.assert_called_once()
                        reader.compose_prerope_blocks.assert_not_called()
                        model.model.assert_not_called()  # not even the sink prefill
                        generate.assert_not_called()
                        self.assertEqual(self.shard.read_bytes(), original)
                        self.shard.write_bytes(original)  # no handle outlives a refused load

    @unittest.skipUnless(os.name == "nt", "only Windows enforces share modes")
    def test_pinned_model_files_cannot_change_while_a_reader_needs_them(self) -> None:
        config, spare = self.model_dir / "config.json", self.tmp / "spare"
        spare.write_bytes(b"B")

        def assert_locked() -> None:
            for target in (self.shard, config, self.model_dir / "model.safetensors.index.json"):
                for name, change in {
                    "write": lambda: open(target, "r+b"), "truncate": lambda: os.truncate(target, 1),
                    "unlink": target.unlink, "rename": lambda: target.rename(self.tmp / "moved"),
                    "replace": lambda: os.replace(spare, target),
                    "swap_parent": lambda: self.model_dir.rename(self.tmp / "moved_dir"),
                }.items():
                    with self.subTest(target=target.name, change=name), self.assertRaises(PermissionError):
                        change()

        def factory():
            assert_locked()
            self.assertEqual(len(self.shard.read_bytes()), 4096)  # loaders still read it
            return self.reader

        backend = self._backend(factory=factory)
        self.shard.write_bytes(self.shard.read_bytes())  # startup validation alone pins nothing
        _, receipt = backend.orient("refund within thirty days", k=4, hop2_quota=1, max_per_source=2)
        self.assertEqual(receipt["status"], "ok")
        assert_locked()  # a cached CPU reader maps its weights lazily: locked for as long as it lives
        backend.close()
        backend.close()  # idempotent
        self.assertEqual((backend._reader, backend._reader_pins), (None, None))
        self.shard.write_bytes(self.shard.read_bytes())
        # A CUDA reader copies its weights: released with it.
        reader = mock.MagicMock()
        reader.tokenizer.side_effect = lambda *_a, **_k: assert_locked() or (_ for _ in ()).throw(RuntimeError("stop"))
        receipt, _ = self._cuda_orient(lambda: reader)
        self.assertIn("stop", receipt["memory_budget"]["reason"])
        self.shard.write_bytes(self.shard.read_bytes())
        # A writer that already has the file open could change it at any time: refused before the GPU lease.
        with open(self.shard, "r+b"), mock.patch("atlas.gpu_guard.cuda_admission") as admission:
            loads: list[int] = []
            _, receipt = self._backend(device="cuda:0", factory=lambda: loads.append(1)).orient(
                "refund within thirty days", k=4, hop2_quota=1, max_per_source=2)
        admission.assert_not_called()
        self.assertEqual((loads, receipt["status"]), ([], "fallback"))
        self.assertIn("cannot be pinned", receipt["memory_budget"]["reason"])
        config.write_bytes(config.read_bytes())  # the files pinned before the refusal were released

    def test_descriptor_is_closed_when_it_cannot_be_wrapped(self) -> None:
        if os.name != "nt":
            self.skipTest("only the Windows path wraps a descriptor itself")
        fds: list[int] = []

        def fdopen(fd, *_a, **_k):
            os.fstat(fd)  # open when handed over
            fds.append(fd)
            raise MemoryError("wrap failed")

        with mock.patch("atlas.prerope_backend.os.fdopen", fdopen), self.assertRaisesRegex(MemoryError, "wrap failed"):
            _open_pinned(self.shard)
        with self.assertRaises(OSError):
            os.fstat(fds[0])
        self.shard.write_bytes(self.shard.read_bytes())  # no share lock outlives it either

    def test_failed_call_releases_the_cached_reader_and_its_pins(self) -> None:
        def orient():
            return backend.orient("refund within thirty days", k=4, hop2_quota=1, max_per_source=2)[1]

        for cached in (False, True):
            for error in (RuntimeError, KeyboardInterrupt):
                for stage in ("compose_prerope_blocks", "tokenizer", "_generate"):
                    with self.subTest(cached=cached, error=error.__name__, stage=stage):
                        loads: list[int] = []
                        backend = self._backend(factory=lambda: loads.append(1) or self.reader)
                        if cached:
                            self.assertEqual(orient()["status"], "ok")
                        pinned: list = []

                        def fail(*_a, **_k):
                            self.assertIs(backend._reader, self.reader)
                            pinned.extend(fh for fh, _ in backend._reader_pins._targets)
                            raise error("boom")

                        owner = backend if stage == "_generate" else self.reader
                        with mock.patch.object(owner, stage, fail), mock.patch.object(self.reader, "close") as close:
                            if error is RuntimeError:
                                self.assertEqual(orient()["status"], "fallback")
                            else:
                                with self.assertRaises(KeyboardInterrupt):
                                    orient()
                        close.assert_called_once()
                        self.assertEqual((backend._reader, backend._reader_pins), (None, None))
                        self.assertTrue(pinned and all(fh.closed for fh in pinned))
                        self.shard.write_bytes(self.shard.read_bytes())
                        self.assertEqual((orient()["status"], len(loads)), ("ok", 2))  # not wedged: loads anew
                        with mock.patch.object(self.reader, "close"):
                            backend.close()

    def test_every_failed_orient_releases_the_cached_reader_and_its_pins(self) -> None:
        index, aside, block = self.tmp / "index", self.tmp / "aside", self.stage / "blk_0000.pt"
        self.atlas.save(index)
        packed = block.read_bytes()
        self.enterContext(mock.patch.object(self.reader, "close"))  # shared by all cases: must survive each teardown

        def withdraw(*_a, **_k):
            gc.collect()  # a mapped index cannot be moved on Windows
            os.rename(index, aside)
            return "", {}

        def restore() -> None:
            block.write_bytes(packed)
            if aside.exists():
                os.rename(aside, index)

        def patch(owner, name: str, effect):
            return lambda: mock.patch.object(owner, name, side_effect=effect)

        merge = RuntimeError("merge failed")
        for name, cached, arm, raised in (  # an uncached call reaches only the failures after the load
            ("missing_block", True, lambda: block.unlink() or contextlib.nullcontext(), None),
            ("initial_withdrawal", True, lambda: withdraw() and contextlib.nullcontext(), SnapshotWithdrawn),
            ("tier0", True, patch(self.atlas, "orient", TypeError("tier0 failed")), TypeError),
            ("final_withdrawal", False, patch(PreRopeBackend, "_generate", withdraw), SnapshotWithdrawn),
            ("final_withdrawal", True, patch(PreRopeBackend, "_generate", withdraw), SnapshotWithdrawn),
            ("merge", False, patch(PreRopeBackend, "_merge", merge), None),
            ("merge", True, patch(PreRopeBackend, "_merge", merge), None),
            ("merge_uncaught", True, patch(PreRopeBackend, "_merge", TypeError("merge failed")), TypeError),
        ):
            for close_error in (None, RuntimeError("close failed")):  # which must not hide the outcome of the call
                restore()
                with self.subTest(failure=name, cached=cached, close_error=close_error):
                    pins: list[_ModelPins] = []  # kept alive here: only an explicit release closes them
                    loads: list[int] = []
                    backend = self._backend(index=index, factory=lambda: loads.append(1) or self.reader)

                    def orient() -> dict:
                        return backend.orient("refund within thirty days", k=4, hop2_quota=1, max_per_source=2)[1]

                    with mock.patch("atlas.prerope_backend._ModelPins",
                                    side_effect=lambda root: pins.append(_ModelPins(root)) or pins[-1]):
                        if cached:
                            self.assertEqual(orient()["status"], "ok")
                            self.assertTrue(pins[0].close.alive)
                        with mock.patch.object(self.reader, "close", side_effect=close_error) as close, arm():
                            if raised is None:
                                self.assertEqual(orient()["status"], "fallback")
                            else:
                                with self.assertRaises(raised):
                                    orient()
                    close.assert_called_once()
                    self.assertEqual((backend._reader, backend._reader_pins), (None, None))
                    self.assertEqual([p.close.alive for p in pins], [False])
                    self.assertTrue(all(fh.closed for fh, _ in pins[0]._targets))
                    self.shard.write_bytes(self.shard.read_bytes())  # no share lock is left
                    restore()
                    self.assertEqual((orient()["status"], len(loads)), ("ok", 2))  # not wedged: loads anew
                    backend.close()

    def test_failing_reader_close_never_masks_the_failure_of_the_call(self) -> None:
        for device, cached in (("cpu", False), ("cpu", True), ("cuda:0", False)):  # a CUDA reader is never cached
            for error in (ValueError, SnapshotWithdrawn, TypeError, KeyboardInterrupt):
                with self.subTest(device=device, cached=cached, error=error.__name__):
                    pins: list[_ModelPins] = []  # kept alive here: only an explicit release closes them
                    backend = self._backend()

                    def orient() -> dict:
                        if device != "cpu":
                            return self._cuda_orient(lambda: self.reader)[0]
                        return backend.orient("refund within thirty days", k=4, hop2_quota=1, max_per_source=2)[1]

                    with mock.patch("atlas.prerope_backend._ModelPins",
                                    side_effect=lambda root: pins.append(_ModelPins(root)) or pins[-1]):
                        if cached:
                            self.assertEqual(orient()["status"], "ok")
                        with mock.patch.object(self.reader, "close", side_effect=RuntimeError("close failed")) as close, \
                                mock.patch.object(self.reader, "compose_prerope_blocks", side_effect=error("boom")):
                            if error is ValueError:
                                receipt = orient()
                                self.assertEqual(receipt["status"], "fallback")
                                self.assertEqual(receipt["memory_budget"]["reason"], "ValueError: boom")
                            else:
                                with self.assertRaises(error):
                                    orient()
                    close.assert_called_once()
                    self.assertEqual((backend._reader, backend._reader_pins), (None, None))
                    self.assertEqual([p.close.alive for p in pins], [False])
                    self.assertTrue(all(fh.closed for fh, _ in pins[0]._targets))
                    self.shard.write_bytes(self.shard.read_bytes())  # no share lock is left

    def test_failing_pin_release_neither_raises_nor_keeps_the_other_pins(self) -> None:
        for error in (OSError, RuntimeError):
            with self.subTest(error=error.__name__):
                released: list[int] = []
                _close_all([lambda: released.append(1), mock.Mock(side_effect=error("bad handle")),
                            lambda: released.append(2)])
                self.assertEqual(released, [2, 1])

    def test_failing_middle_pin_and_reader_close_never_mask_the_failure_of_the_call(self) -> None:
        for device, cached in (("cpu", False), ("cpu", True), ("cuda:0", False)):  # a CUDA reader is never cached
            for error in (ValueError, SnapshotWithdrawn, TypeError, KeyboardInterrupt):
                with self.subTest(device=device, cached=cached, error=error.__name__):
                    pins: list[_ModelPins] = []  # kept alive here: only an explicit release closes them
                    pin_failures: list[int] = []
                    backend = self._backend()

                    def pin(root: Path) -> _ModelPins:
                        pins.append(_ModelPins(root))
                        closers = pins[-1].close.peek()[2][0]  # the very list the finalizer will release
                        self.assertGreaterEqual(len(closers), 3)
                        middle = len(closers) // 2
                        release = closers[middle]

                        def fail() -> None:
                            release()
                            pin_failures.append(1)
                            raise RuntimeError("pin close failed")

                        closers[middle] = fail
                        return pins[-1]

                    def orient() -> dict:
                        if device != "cpu":
                            return self._cuda_orient(lambda: self.reader)[0]
                        return backend.orient("refund within thirty days", k=4, hop2_quota=1, max_per_source=2)[1]

                    with mock.patch("atlas.prerope_backend._ModelPins", side_effect=pin):
                        if cached:
                            self.assertEqual(orient()["status"], "ok")
                            self.assertEqual(pin_failures, [])  # still pinned with the cached reader
                        with mock.patch.object(self.reader, "close", side_effect=RuntimeError("close failed")) as close, \
                                mock.patch.object(self.reader, "compose_prerope_blocks", side_effect=error("boom")):
                            if error is ValueError:
                                receipt = orient()
                                self.assertEqual(receipt["status"], "fallback")
                                self.assertEqual(receipt["memory_budget"]["reason"], "ValueError: boom")
                            else:
                                with self.assertRaisesRegex(error, "refusing stale" if error is SnapshotWithdrawn else "boom"):
                                    orient()
                    close.assert_called_once()
                    self.assertEqual(pin_failures, [1])
                    self.assertEqual((backend._reader, backend._reader_pins), (None, None))
                    self.assertEqual([p.close.alive for p in pins], [False])
                    self.assertTrue(all(fh.closed for fh, _ in pins[0]._targets))
                    self.shard.write_bytes(self.shard.read_bytes())  # no share lock is left

    def _journaled_link(self) -> tuple[Path, dict]:
        """Bind the bank to a model whose shard is reached through a link; returns that shard and the switch for faults
        of the link's change journal: `mode` (ok, error, no_number), `once` (only the next read), `hits` (faults)."""
        import ctypes
        from types import SimpleNamespace

        blobs, snapshot = self._hf_cache()
        (blobs / "a").mkdir()
        shard = blobs / "a" / "abc.safetensors"
        shard.write_bytes(b"A" * 64)
        self._link_dir(blobs / "a", snapshot / "ok")
        self._write_index(snapshot, "ok/abc.safetensors")
        (snapshot / "config.json").write_text("{}", encoding="utf-8")
        self._rebind_bank(snapshot)
        real, journal = ctypes.WinDLL, {"mode": "ok", "once": False, "hits": 0}

        def win_dll(name, *a, **kw):
            lib = real(name, *a, **kw)
            if name != "kernel32":
                return lib

            def control(handle, code, *args):
                if code != 0x000900EB or journal["mode"] == "ok":
                    return lib.DeviceIoControl(handle, code, *args)
                journal["hits"] += 1
                mode = journal["mode"]
                if journal["once"]:  # the journal has recovered by the next read
                    journal["mode"] = "ok"
                if mode == "error":
                    return 0
                done = lib.DeviceIoControl(handle, code, *args)
                ctypes.memset(ctypes.addressof(args[2]) + 24, 0, 24)  # succeeds, but there is no change number
                return done

            return SimpleNamespace(GetFileInformationByHandleEx=lib.GetFileInformationByHandleEx, DeviceIoControl=control)

        self.enterContext(mock.patch("ctypes.WinDLL", win_dll))
        return shard, journal

    def test_unreadable_change_journal_of_a_link_fails_closed(self) -> None:
        if os.name != "nt":
            self.skipTest("only Windows links need the change journal")
        shard, journal = self._journaled_link()
        for mode in ("error", "no_number"):
            for when in ("always", "during_load", "once_cached"):
                with self.subTest(mode=mode, when=when):
                    journal.update(mode=mode if when == "always" else "ok", hits=0)
                    loads: list[int] = []

                    def factory():
                        loads.append(1)
                        if when == "during_load":
                            journal["mode"] = mode
                        return self.reader

                    backend = self._backend(factory=factory)
                    if when == "once_cached":
                        self.assertEqual(backend.orient("refund", k=4, hop2_quota=1, max_per_source=2)[1]["status"], "ok")
                        journal["mode"] = mode
                    with mock.patch.object(self.reader, "close"), \
                            mock.patch.object(self.reader, "compose_prerope_blocks") as compose:
                        for _ in range(2):  # two failed reads in a row never pass for an unchanged link
                            result, receipt = backend.orient("refund", k=4, hop2_quota=1, max_per_source=2)
                            self.assertEqual((receipt["status"], receipt["reader_invocations"]), ("fallback", 0))
                            self.assertIn("change journal has no evidence for link 'ok'", receipt["memory_budget"]["reason"])
                            tier0 = self.atlas.orient("refund", k=4, sig_2hop=False, hop2_quota=0, max_per_source=2)
                            self.assertEqual(result.pointers, tier0.pointers)
                            self.assertEqual((backend._reader, backend._reader_pins), (None, None))
                            shard.write_bytes(shard.read_bytes())  # nothing stays pinned
                    compose.assert_not_called()
                    self.assertGreaterEqual(journal["hits"], 2)
                    self.assertEqual(len(loads), 0 if when == "always" else 1)
                    journal["mode"] = "ok"

    def test_journal_fault_on_a_cached_reader_is_never_retried_within_the_call(self) -> None:
        if os.name != "nt":
            self.skipTest("only Windows links need the change journal")
        shard, journal = self._journaled_link()
        for mode in ("error", "no_number"):
            for close_error in (None, RuntimeError("close failed")):  # which must not replace the journal reason
                with self.subTest(mode=mode, close_error=close_error):
                    loads: list[int] = []
                    backend = self._backend(factory=lambda: loads.append(1) or self.reader)

                    def orient():
                        return backend.orient("refund", k=4, hop2_quota=1, max_per_source=2)

                    self.assertEqual(orient()[1]["status"], "ok")
                    pins = backend._reader_pins
                    journal.update(mode=mode, once=True, hits=0)
                    with mock.patch.object(self.reader, "close", side_effect=close_error) as close, \
                            mock.patch.object(self.reader, "compose_prerope_blocks") as compose:
                        result, receipt = orient()
                    self.assertEqual((journal["hits"], journal["mode"]), (1, "ok"))  # a retry would have succeeded
                    self.assertEqual((receipt["status"], receipt["reader_invocations"]), ("fallback", 0))
                    self.assertIn("change journal has no evidence for link 'ok'", receipt["memory_budget"]["reason"])
                    tier0 = self.atlas.orient("refund", k=4, sig_2hop=False, hop2_quota=0, max_per_source=2)
                    self.assertEqual((result.pointers, result.orientation_text), (tier0.pointers, tier0.orientation_text))
                    compose.assert_not_called()
                    close.assert_called_once()
                    self.assertEqual((backend._reader, backend._reader_pins, pins.close.alive), (None, None, False))
                    shard.write_bytes(shard.read_bytes())  # nothing stays pinned
                    self.assertEqual((orient()[1]["status"], len(loads)), ("ok", 2))  # the next call may recover
                    with mock.patch.object(self.reader, "close"):  # shared by all cases
                        backend.close()

    def test_close_releases_pins_even_if_the_reader_close_fails_and_runs_on_teardown(self) -> None:
        backend = self._backend()
        backend.close()  # nothing cached
        for explicit in (True, False):
            with self.subTest(explicit=explicit):
                self.assertEqual(
                    backend.orient("refund within thirty days", k=4, hop2_quota=1, max_per_source=2)[1]["status"], "ok")
                pinned = [fh for fh, _ in backend._reader_pins._targets]
                with mock.patch.object(self.reader, "close", side_effect=RuntimeError("close failed")) as close:
                    if explicit:
                        with self.assertRaisesRegex(RuntimeError, "close failed"):
                            backend.close()
                    else:
                        del backend
                        gc.collect()
                close.assert_called_once()
                self.assertTrue(pinned and all(fh.closed for fh in pinned))

    def test_intermediate_link_redirected_during_the_load_never_reaches_composition(self) -> None:
        # snapshot/ok -> blobs/hop -> blobs/a: `hop` is on neither the logical path nor the resolved one.
        blobs, snapshot = self._hf_cache()
        for name, content in (("a", b"A" * 64), ("b", b"B" * 64)):
            (blobs / name).mkdir()
            (blobs / name / "abc.safetensors").write_bytes(content)
        hop, spare, aside = blobs / "hop", blobs / "spare", blobs / "aside"
        self._link_dir(blobs / "a", hop)
        self._link_dir(blobs / "b", spare)
        self._link_dir(hop, snapshot / "ok")
        self._write_index(snapshot, "ok/abc.safetensors")
        (snapshot / "config.json").write_text("{}", encoding="utf-8")
        self._rebind_bank(snapshot)
        shard = snapshot / "ok" / "abc.safetensors"

        def unlink(link: Path) -> None:
            os.rmdir(link) if os.name == "nt" else os.unlink(link)

        def by_rename(back: bool) -> None:  # both links keep their own identity and timestamps
            os.rename(hop, spare if back else aside)
            os.rename(aside if back else spare, hop)

        def by_recreation(back: bool) -> None:
            unlink(hop)
            self._link_dir(blobs / ("a" if back else "b"), hop)

        def in_place(back: bool) -> None:
            self._retarget_junction(hop, blobs / ("a" if back else "b"))

        def in_place_forged(back: bool) -> None:  # and every timestamp of the link set back afterwards
            import _winapi
            import ctypes

            kernel32, info = ctypes.WinDLL("kernel32", use_last_error=True), (ctypes.c_int64 * 5)()
            handle = _winapi.CreateFile(str(hop), 0x180, 0x7, 0, _winapi.OPEN_EXISTING, 0x02200000, 0)
            try:
                self.assertTrue(kernel32.GetFileInformationByHandleEx(ctypes.c_void_p(handle), 0, info, 40))
                in_place(back)
                self.assertTrue(kernel32.SetFileInformationByHandle(ctypes.c_void_p(handle), 0, info, 40))
            finally:
                _winapi.CloseHandle(handle)

        swaps = [(by_rename, 0x7), (by_recreation, 0x7)]
        if os.name == "nt":
            swaps += [(by_rename, 0x1), (by_recreation, 0x1), (in_place, 0x1), (in_place_forged, 0x1)]
        for swap, share in swaps:
            refused = share == 0x1 and swap not in (in_place, in_place_forged)  # by the OS itself, so B never even appears
            for device in ("cpu", "cuda:0"):
                with self.subTest(swap=swap.__name__, share=share, device=device):
                    reader, seen = mock.MagicMock(), []

                    def factory():
                        swap(False)
                        seen.append(shard.read_bytes())
                        swap(True)
                        return reader

                    with mock.patch("atlas.prerope_backend._PIN_SHARE_MODE", share), \
                            mock.patch.object(PreRopeBackend, "_generate") as generate:
                        if device == "cpu":
                            backend = self._backend(factory=factory)
                            _, receipt = backend.orient("refund within thirty days", k=4, hop2_quota=1, max_per_source=2)
                            self.assertEqual((backend._reader, backend._reader_pins), (None, None))
                        else:
                            receipt, _ = self._cuda_orient(factory)
                    self.assertEqual(seen, [] if refused else [b"B" * 64])
                    self.assertEqual((receipt["status"], receipt["reader_invocations"]), ("fallback", 0))
                    self.assertIn("PermissionError" if refused else "modified or replaced while pinned",
                                  receipt["memory_budget"]["reason"])
                    reader.compose_prerope_blocks.assert_not_called()
                    generate.assert_not_called()
                    self.assertEqual(shard.read_bytes(), b"A" * 64)
        backend = self._backend()  # the chain itself is legitimate: untouched, it loads and is cached
        for _ in range(2):
            _, receipt = backend.orient("refund within thirty days", k=4, hop2_quota=1, max_per_source=2)
            self.assertEqual(receipt["status"], "ok")
        self.addCleanup(backend.close)

    def test_cached_reader_is_reloaded_when_its_mapped_files_were_touched(self) -> None:
        self._allow_writes_while_pinned()
        loads: list[int] = []
        backend = self._backend(factory=lambda: loads.append(1) or self.reader)
        original = self.shard.read_bytes()

        def orient() -> dict:
            return backend.orient("refund within thirty days", k=4, hop2_quota=1, max_per_source=2)[1]

        self.assertEqual([orient()["status"], orient()["status"], len(loads)], ["ok", "ok", 1])
        with mock.patch.object(self.reader, "close") as close:
            self.shard.write_bytes(original[::-1])
            receipt = orient()
            close.assert_called_once()
            self.assertEqual((receipt["status"], len(loads), backend._reader), ("fallback", 1, None))
            self.shard.write_bytes(original)
            self.assertEqual((orient()["status"], len(loads)), ("ok", 2))

    def test_weight_mutation_after_startup_refuses_reader_load(self) -> None:
        for device in ("cpu", "cuda:0"):
            with self.subTest(device=device):
                original = self.shard.read_bytes()
                loads: list[int] = []
                backend = self._backend(device=device, factory=lambda: loads.append(1) or self.reader)
                self._mutate_shard_preserving_stat()
                with mock.patch("atlas.gpu_guard.cuda_admission") as admission:
                    _, receipt = backend.orient("refund within thirty days", k=4, hop2_quota=1, max_per_source=2)
                admission.assert_not_called()  # refused before the GPU lease
                self.assertEqual(loads, [])
                self.assertIsNone(backend._reader)
                self.assertEqual((receipt["status"], receipt["reader_invocations"]), ("fallback", 0))
                self.assertIn("model content changed", receipt["memory_budget"]["reason"])
                self.shard.write_bytes(original)

    def test_projected_host_ram_refuses_block_deserialization(self) -> None:
        backend = self._backend()
        just_below = WORKSTATION_RAM_GIB["pace"] - 1e-9  # admits alone; the block's own bytes push it over
        with mock.patch("atlas.gpu_guard._host_ram_used_gib", return_value=just_below), \
                mock.patch("torch.load", side_effect=AssertionError("deserialized past the RAM guard")) as load:
            _, receipt = backend.orient("refund within thirty days", k=4, hop2_quota=1, max_per_source=2)
            with self.assertRaisesRegex(RuntimeError, "projected host RAM"):
                self._backend()  # startup validation is guarded too
        load.assert_not_called()
        self.assertEqual(receipt["status"], "fallback")
        self.assertIn("projected host RAM", receipt["memory_budget"]["reason"])

    def test_post_startup_block_loss_falls_back_to_tier0(self) -> None:
        receipts = self.tmp / "receipts.jsonl"
        server = OrientServer(self.atlas, backend=self._backend(), receipt_path=receipts, run_id="q-fb")
        for pt in self.stage.glob("*.pt"):
            pt.unlink()
        k, query = 4, "refund within thirty days"
        body = _call(server, 1, query, k)["structuredContent"]
        tier0 = self.atlas.orient(query, k=k, sig_2hop=False, hop2_quota=0, max_per_source=2).to_dict()["pointers"]
        self.assertEqual(body["pointers"], tier0)
        self.assertEqual(body["tier1_memory_status"], "fallback")
        row = json.loads(receipts.read_text(encoding="utf-8").splitlines()[-1])
        self.assertEqual((row["fallback"], row["memory_status"], row["native_memory_success"]), (True, "fallback", False))
        self.assertEqual((row["reader_invocations"], row["raw_source_reads"], row["admitted_items"], row["used_items"]),
                         (0, 0, [], []))

    def test_on_disk_withdrawal_fails_closed(self) -> None:
        index = self.tmp / "index"
        self.atlas.save(index)
        backend = self._backend(index=index)
        res, receipt = backend.orient("refund within thirty days", k=4, hop2_quota=1, max_per_source=2)
        self.assertEqual(receipt["status"], "ok")
        other = Atlas.load(index, HashingEncoder(dim=64))
        other.maintain(add_or_edit_sources=[], withdraw_sources=["alpha/policy.txt"], rotate_epoch=True)
        other.save(index)  # in-memory snapshot untouched; only the on-disk one withdrew the source
        with self.assertRaisesRegex(RuntimeError, "snapshot changed or withdrew; refusing stale output"):
            backend.orient("refund within thirty days", k=4, hop2_quota=1, max_per_source=2)

    def test_startup_rejects_corrupt_or_foreign_blocks(self) -> None:
        pt = self.stage / "blk_0000.pt"
        good = torch.load(pt, map_location="cpu", weights_only=True)
        torch.save({**good, "source_manifest_sha256": "x" * 8}, pt)
        with self.assertRaisesRegex(ValueError, "startup validation"):
            self._backend()
        pt.write_bytes(b"not a torch file")
        with self.assertRaisesRegex(ValueError, "startup validation"):
            self._backend()

    def test_post_generation_failure_keeps_actual_accounting(self) -> None:
        backend = self._backend()
        with mock.patch.object(PreRopeBackend, "_generate", side_effect=RuntimeError("boom")):
            _, receipt = backend.orient("refund within thirty days", k=4, hop2_quota=1, max_per_source=2)
        self.assertEqual((receipt["status"], receipt["fallback"], receipt["reader_invocations"]), ("fallback", True, 1))
        self.assertTrue(receipt["admitted_items"])
        self.assertEqual(receipt["used_items"], [])

    def test_cuda_zero_free_vram_refuses_before_model_load(self) -> None:
        import types

        loads: list[int] = []
        guard = mock.MagicMock()
        guard.checkpoint.return_value = types.SimpleNamespace(ac_online=True, temp_c=50.0)
        guard._read_ram.return_value = 8.0
        guard.pace_ram_gib = 52.0
        guard.__enter__.return_value = guard

        @contextlib.contextmanager
        def lock(_path):
            yield

        backend = self._backend(device="cuda:0", factory=lambda: loads.append(1) or self.reader)
        with mock.patch("atlas.gpu_guard._exclusive_gpu_lock", lock),                 mock.patch("atlas.gpu_guard.GpuThermalGuard", return_value=guard),                 mock.patch("atlas.gpu_guard.resolve_nvidia_smi_index", return_value=0),                 mock.patch("torch.cuda.mem_get_info", return_value=(0, 16 * 2**30)),                 mock.patch("torch.cuda.empty_cache"):
            _, receipt = backend.orient("refund within thirty days", k=4, hop2_quota=1, max_per_source=2)
        self.assertEqual(loads, [])
        self.assertIsNone(backend._reader)
        self.assertEqual((receipt["status"], receipt["reader_invocations"]), ("fallback", 0))
        self.assertIn("VRAM", receipt["memory_budget"]["reason"])
        self.assertEqual([c[0] for c in guard.method_calls[:2]], ["pace", "checkpoint"])  # paced before load

    def test_cuda_post_load_ram_latch_pauses_before_compute(self) -> None:
        import types

        latched: list[float] = []

        def checkpoint(label, *, force_poll=False):
            if label == "after_model_load":
                latched.append(53.0)  # the forced post-load sample reads 53 GiB host RAM
            return types.SimpleNamespace(ac_online=True, temp_c=50.0)

        def pace(**_kw):
            if latched:
                raise RuntimeError(f"cooldown timed out: host RAM {latched[-1]:.2f} GiB still >= resume")

        guard = mock.MagicMock()
        guard.checkpoint.side_effect, guard.pace.side_effect = checkpoint, pace
        guard._read_ram.return_value = 8.0
        guard.pace_ram_gib = 52.0
        guard.__enter__.return_value = guard
        reader = mock.MagicMock()

        @contextlib.contextmanager
        def lock(_path):
            yield

        backend = self._backend(device="cuda:0", factory=lambda: reader)
        with mock.patch("atlas.gpu_guard._exclusive_gpu_lock", lock), \
                mock.patch("atlas.gpu_guard.GpuThermalGuard", return_value=guard), \
                mock.patch("atlas.gpu_guard.resolve_nvidia_smi_index", return_value=0), \
                mock.patch("torch.cuda.mem_get_info", return_value=(16 * 2**30, 16 * 2**30)), \
                mock.patch("torch.cuda.empty_cache"):
            _, receipt = backend.orient("refund within thirty days", k=4, hop2_quota=1, max_per_source=2)
        calls = [(c[0], c[1][0] if c[0] == "checkpoint" else None) for c in guard.method_calls
                 if c[0] in ("checkpoint", "pace")]
        i = calls.index(("checkpoint", "after_model_load"))
        self.assertEqual(calls[i + 1], ("pace", None))  # paced right after the forced post-load poll
        reader.tokenizer.assert_not_called()
        reader.compose_prerope_blocks.assert_not_called()
        reader.close.assert_called_once()
        self.assertEqual((receipt["status"], receipt["reader_invocations"]), ("fallback", 0))
        self.assertIn("53.00 GiB", receipt["memory_budget"]["reason"])

    @staticmethod
    def _fake_model():
        model = mock.MagicMock()
        model.eval.return_value = model  # the reader keeps `_load_model().eval()`
        model.generation_config.eos_token_id = 2
        model.model.layers = [object(), object()]
        cfg = model.config
        cfg.num_key_value_heads, cfg.num_attention_heads, cfg.head_dim, cfg.hidden_size = 2, 4, 8, 32
        tokenizer = mock.MagicMock()
        tokenizer.eos_token_id = 2
        return model, tokenizer

    def _cuda_orient(self, factory, *, trip: str | None = None, watchdog: list[str] | None = None):
        """One CUDA-path orient() with every GPU touchpoint mocked; `trip` raises in the post-load gate, and a
        reason appended to `watchdog` is a sticky trip: every later checkpoint() or pace() raises it. The
        orientation itself is left in `self.cuda_result`."""
        import types

        loaded: list[bool] = []

        def checkpoint(label, *, force_poll=False):
            if watchdog:
                raise RuntimeError(f"Watchdog tripped before {label!r}: {watchdog[0]}")
            if label == "after_model_load":
                self.assertTrue(force_poll)
                loaded.append(True)
                if trip == "checkpoint":
                    raise RuntimeError("post-load checkpoint trip")
            return types.SimpleNamespace(ac_online=True, temp_c=50.0)

        def pace(**_kw):
            if watchdog:
                raise RuntimeError(f"Watchdog tripped before 'pace_check': {watchdog[0]}")
            if loaded and trip == "pace":
                raise RuntimeError("post-load pace trip")

        guard = mock.MagicMock()
        guard.checkpoint.side_effect, guard.pace.side_effect = checkpoint, pace
        guard._read_ram.return_value = 8.0
        guard.pace_ram_gib = 52.0
        guard.__enter__.return_value = guard

        @contextlib.contextmanager
        def lock(_path):
            yield

        backend = self._backend(device="cuda:0", factory=factory)
        with mock.patch("atlas.gpu_guard._exclusive_gpu_lock", lock), \
                mock.patch("atlas.gpu_guard.GpuThermalGuard", return_value=guard), \
                mock.patch("atlas.gpu_guard.resolve_nvidia_smi_index", return_value=0), \
                mock.patch("torch.cuda.mem_get_info", return_value=(16 * 2**30, 16 * 2**30)), \
                mock.patch("torch.cuda.empty_cache"):
            self.cuda_result, receipt = backend.orient("refund within thirty days", k=4, hop2_quota=1,
                                                       max_per_source=2)
        self.assertIsNone(backend._reader)
        calls = [c[1][0] if c[0] == "checkpoint" else "pace" for c in guard.method_calls
                 if c[0] in ("checkpoint", "pace")]
        return receipt, calls

    def test_reader_post_load_hook_trip_runs_zero_forwards(self) -> None:
        from atlas.kv_reader import NativeKvReader

        for exc in (RuntimeError, KeyboardInterrupt):
            with self.subTest(exc=exc.__name__):
                model, tokenizer = self._fake_model()
                reader = NativeKvReader.__new__(NativeKvReader)  # keep the instance to inspect after the abort

                def trip() -> None:
                    self.assertIs(reader.model, model)  # loaded, but nothing allocated or computed yet
                    self.assertIsNone(reader.sink_ids)
                    self.assertIsNone(reader._sink_k)
                    raise exc("trip")

                with mock.patch("transformers.AutoTokenizer.from_pretrained", return_value=tokenizer), \
                        mock.patch.object(NativeKvReader, "_load_model", return_value=model) as load, \
                        mock.patch.object(reader, "close", wraps=reader.close) as close, \
                        self.assertRaises(exc):
                    reader.__init__(self.model_dir, device="cpu", after_model_load=trip)
                load.assert_called_once()
                close.assert_called_once()
                model.model.assert_not_called()
                tokenizer.assert_not_called()
                for attr in ("_sink_k", "_sink_v", "sink_ids", "model", "tokenizer"):
                    self.assertIsNone(getattr(reader, attr), attr)

    def test_cuda_default_reader_post_load_trip_aborts_before_sink_prefill(self) -> None:
        from atlas.kv_reader import NativeKvReader

        for trip in ("checkpoint", "pace"):
            with self.subTest(trip=trip):
                model, tokenizer = self._fake_model()
                closed: list[object] = []
                real_close = NativeKvReader.close

                def close(reader) -> None:
                    self.assertIs(reader.model, model)
                    self.assertIsNone(reader._sink_k)  # never allocated, not merely released
                    real_close(reader)
                    closed.append(reader)

                with mock.patch("transformers.AutoTokenizer.from_pretrained", return_value=tokenizer), \
                        mock.patch.object(NativeKvReader, "_load_model", return_value=model) as load, \
                        mock.patch.object(NativeKvReader, "close", close):
                    receipt, calls = self._cuda_orient(None, trip=trip)
                load.assert_called_once()
                model.model.assert_not_called()
                tokenizer.assert_not_called()
                self.assertEqual(len(closed), 1)
                self.assertIsNone(closed[0].model)
                self.assertIsNone(closed[0]._sink_k)
                self.assertEqual(calls[calls.index("after_model_load"):],
                                 ["after_model_load"] + (["pace"] if trip == "pace" else []))
                self.assertEqual((receipt["status"], receipt["reader_invocations"]), ("fallback", 0))
                self.assertIn(f"post-load {trip} trip", receipt["memory_budget"]["reason"])

    def test_cuda_post_load_gate_runs_exactly_once_on_default_and_custom_paths(self) -> None:
        for default in (True, False):
            with self.subTest(default=default):
                reader = mock.MagicMock()
                reader.tokenizer.side_effect = RuntimeError("stop after the gate")

                def construct(*_a, after_model_load, **_kw):
                    after_model_load()
                    return reader

                with mock.patch("atlas.kv_reader.NativeKvReader", side_effect=construct) as ctor:
                    receipt, calls = self._cuda_orient(None if default else lambda: reader)
                self.assertEqual(ctor.call_count, int(default))
                self.assertEqual(calls[calls.index("after_model_load"):], ["after_model_load", "pace"])
                reader.close.assert_called_once()
                self.assertIn("stop after the gate", receipt["memory_budget"]["reason"])

    def test_cuda_trip_after_post_load_gate_refuses_composition(self) -> None:
        for stage in ("prefill", "fitting", None):  # None: untripped control that must reach composition
            with self.subTest(stage=stage):
                watchdog: list[str] = []
                reader = mock.MagicMock()
                reader.compose_prerope_blocks.side_effect = RuntimeError("composition reached")

                def construct(*_a, after_model_load, **_kw):
                    after_model_load()  # the post-load gate passes; the sink prefill follows it
                    if stage == "prefill":
                        watchdog.append("trip during prefill")
                    return reader

                def fit(*args, **kwargs):
                    fitted = _fit_blocks_to_budget(*args, **kwargs)
                    self.assertTrue(fitted[0])
                    if stage == "fitting":
                        watchdog.append("trip during fitting")
                    return fitted

                reader.tokenizer.return_value = {"input_ids": [1, 2, 3]}
                with mock.patch("atlas.kv_reader.NativeKvReader", side_effect=construct), \
                        mock.patch("atlas.prerope_backend._fit_blocks_to_budget", side_effect=fit) as fitting, \
                        mock.patch.object(PreRopeBackend, "_generate") as generate:
                    receipt, calls = self._cuda_orient(None, watchdog=watchdog)
                reader.tokenizer.assert_called_once()  # got past the post-load gate
                fitting.assert_called_once()
                self.assertEqual(calls[calls.index("after_model_load"):], ["after_model_load", "pace", "pace"])
                self.assertEqual(reader.compose_prerope_blocks.call_count, int(stage is None))
                generate.assert_not_called()
                reader.close.assert_called_once()
                self.assertEqual((receipt["status"], receipt["reader_invocations"], receipt["used_items"]),
                                 ("fallback", 0, []))
                self.assertIn(f"trip during {stage}" if stage else "composition reached",
                              receipt["memory_budget"]["reason"])

    def test_cuda_falsy_custom_factory_is_used_and_still_gated(self) -> None:
        reader = mock.MagicMock()
        reader.tokenizer.side_effect = RuntimeError("stop after the gate")
        built: list[object] = []

        class FalsyFactory:
            def __bool__(self) -> bool:
                return False

            def __call__(self):
                built.append(reader)
                return reader

        with mock.patch.object(PreRopeBackend, "_load_reader", side_effect=AssertionError("bypassed factory")) as load:
            receipt, calls = self._cuda_orient(FalsyFactory())
        load.assert_not_called()
        self.assertEqual(built, [reader])
        self.assertEqual(calls[calls.index("after_model_load"):], ["after_model_load", "pace"])
        reader.close.assert_called_once()
        self.assertIn("stop after the gate", receipt["memory_budget"]["reason"])

    def test_cpu_default_and_cuda_without_bridge_lease_fails_closed(self) -> None:
        import atlas.gpu_guard as gg
        import atlas.prerope_backend as prb

        guard_env = ("ATLAS_GPU_MAX_RAM_GIB", "ATLAS_GPU_PACE_RAM_GIB", "ATLAS_GPU_RESUME_RAM_GIB",
                     "ATLAS_GPU_BRIDGE_LEASES_DIR", "ATLAS_GPU_LEASE_NAME", "ATLAS_PREROPE_DEVICE")
        with mock.patch.dict(os.environ, {"ATLAS_PREROPE_BANK_DIR": str(self.bank_dir)}):
            for k in guard_env:
                os.environ.pop(k, None)
            with mock.patch("torch.cuda.is_available", return_value=True), \
                    mock.patch.object(prb, "PreRopeBackend") as cls:
                make_backend(atlas=self.atlas, index=None, encoder=None)
            self.assertEqual(cls.call_args.kwargs["device"], "cpu")  # CUDA present is never auto-selected
            g = gg.GpuThermalGuard()
            self.assertEqual((g.max_ram_gib, g.pace_ram_gib, g.resume_ram_gib), (56.0, 52.0, 50.0))
            loads: list[int] = []
            backend = self._backend(device="cuda:0", factory=lambda: loads.append(1) or self.reader)
            with mock.patch("atlas.gpu_guard.resolve_nvidia_smi_index") as smi:
                _, receipt = backend.orient("refund within thirty days", k=4, hop2_quota=1, max_per_source=2)
        self.assertEqual((loads, smi.call_count), ([], 0))  # refused before nvidia-smi or any model load
        self.assertEqual((receipt["status"], receipt["reader_invocations"]), ("fallback", 0))
        self.assertIn("bridge lease coordination required", receipt["memory_budget"]["reason"])


class OutputGuardTests(unittest.TestCase):
    def test_receipt_guard_rejects_existing_and_tracked_aliases(self) -> None:
        from atlas.benchmarks._output_guard import TRACKED_RESULTS_DIR, fresh_untracked_output_path, write_text_exclusive

        tmp = Path(tempfile.mkdtemp()).resolve()
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        tracked = tmp / "results"
        tracked.mkdir()
        (tmp / "existing.json").write_text("{}", encoding="utf-8")
        cwd = os.getcwd()
        os.chdir(tmp)
        self.addCleanup(os.chdir, cwd)
        rejects = ["", "   ", tmp / "existing.json", tracked, tracked / "x.json", tracked / "sub" / "x.json",
                   "results/x.json", "nope/../results/x.json", "results/sub/../x.json",
                   "sub/../results_local/x.json", tmp / "existing.json" / "x.json"]
        if os.name == "nt":
            rejects += [str(tracked).upper() + "\\x.json", "\\\\?\\" + str(tracked) + "\\x.json",
                        str(tmp) + "\\results \\x.json", str(tmp) + "\\results.\\x.json"]
            import _winapi  # junctions need no symlink privilege

            _winapi.CreateJunction(str(tracked), str(tmp / "junction"))
            (tmp / "other_dir").mkdir()
            _winapi.CreateJunction(str(tmp / "other_dir"), str(tmp / "other_junction"))
            (tmp / "gone").mkdir()
            _winapi.CreateJunction(str(tmp / "gone"), str(tmp / "dangling_junction"))
            (tmp / "gone").rmdir()
            rejects += [tmp / "junction" / "x.json", tmp / "other_junction" / "x.json",
                        tmp / "dangling_junction", tmp / "dangling_junction" / "x.json"]
        try:
            os.symlink(tracked, tmp / "link", target_is_directory=True)
            os.symlink(tmp / "missing.json", tmp / "dangling.json")
            rejects += [tmp / "link" / "x.json", tmp / "dangling.json"]
        except OSError:
            pass  # symlink privilege unavailable on this Windows host: symlink subcheck only is skipped
        for raw in rejects:
            with self.subTest(raw=str(raw)):
                with self.assertRaises(ValueError):
                    fresh_untracked_output_path(raw, tracked_dir=tracked)
                with self.assertRaises(ValueError):
                    write_text_exclusive(raw, "{}", tracked_dir=tracked)
        self.assertEqual(list(tracked.iterdir()), [])
        with self.assertRaises(ValueError):  # the real tracked dir via default arg (validation only, no write)
            fresh_untracked_output_path(TRACKED_RESULTS_DIR / "x.json")
        if os.name == "nt":
            with mock.patch.object(os.path, "isjunction", None, create=True):
                with self.assertRaises(ValueError):
                    fresh_untracked_output_path(tmp / "other_junction" / "x.json", tracked_dir=tracked)

        fresh = tmp / "results_local" / "run" / "x.json"  # a sibling prefix of `results` is NOT tracked
        self.assertEqual(write_text_exclusive(fresh, '{"ok": 1}', tracked_dir=tracked), fresh)
        self.assertEqual(json.loads(fresh.read_text(encoding="utf-8")), {"ok": 1})
        with self.assertRaises(ValueError):
            write_text_exclusive(fresh, "{}", tracked_dir=tracked)


if __name__ == "__main__":
    unittest.main()
