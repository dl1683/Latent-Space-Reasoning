"""Active-only FP32 dense-row persistence keeps UID and logical-custody contracts."""
from __future__ import annotations

import json
import io
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import zipfile

import numpy as np

from atlas import Atlas, AtlasSnapshot, HashingEncoder
from atlas import snapshot as snapshot_module


class ActiveDenseCompactionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.index = Path(self.tmp.name) / "index"
        self.encoder = HashingEncoder(dim=48, seed=501)
        self.sources = [
            ("docs/a.md", b"alpha quokka routing first source.\n"),
            ("docs/b.md", b"beta walrus manifest second source.\n"),
            ("docs/c.md", b"gamma ledger pointer third source.\n"),
            ("docs/d.md", b"delta source version fourth source.\n"),
        ]

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _build(self, *, dense_storage: str = "fp32") -> AtlasSnapshot:
        return AtlasSnapshot.build_from_sources(
            self.sources,
            self.encoder,
            min_bytes=1,
            max_bytes=128,
            max_subspans=1,
            overlap_bytes=0,
            include_source_context=False,
            max_degree=4,
            dense_storage=dense_storage,
        )

    @staticmethod
    def _manifest(index: Path) -> dict:
        return json.loads((index / "manifest.json").read_text(encoding="utf-8"))

    @staticmethod
    def _dense_dir(index: Path) -> Path:
        return index / ActiveDenseCompactionTests._manifest(index)["arrays_dir"]

    def test_roundtrip_preserves_active_rows_uids_and_future_compact_saves(self) -> None:
        snap = self._build()
        snap.save(self.index)
        snap.maintain(withdraw_sources=["docs/c.md"])
        snap.save(self.index)
        full_before = AtlasSnapshot.load(self.index)
        pinned_before = AtlasSnapshot.load(self.index)
        stale_before = AtlasSnapshot.load(self.index)
        prior_meta = self._manifest(self.index)
        prior_dir = prior_meta["arrays_dir"]
        active_before = np.flatnonzero(full_before._active)
        retired_before = np.flatnonzero(~full_before._active)
        self.assertEqual(retired_before.tolist(), [2])
        raw_before = full_before._X.copy()
        z_before = full_before._Zb.copy()
        pointers_before = [full_before._pointer_at(uid) for uid in range(full_before._n)]

        pinned_before.compact_retired_dense_rows(self.index)
        meta = self._manifest(self.index)
        self.assertEqual(meta["format"], snapshot_module.FORMAT_V6_ACTIVE_DENSE)
        self.assertEqual(meta["dense_layout"], "active-uid-ordered")
        self.assertEqual(meta["active_dense_rows"]["rows"], len(active_before))
        self.assertIn(prior_dir, meta["retained_arrays"])
        self.assertTrue((self.index / prior_dir).is_dir())
        arrays = self._dense_dir(self.index)
        np.testing.assert_array_equal(np.load(arrays / "dense_uid.npy"), active_before)
        self.assertEqual(np.load(arrays / "raw_x.npy").shape, (len(active_before), snap.dim))
        self.assertEqual(np.load(arrays / "z_epoch.npy").shape, (len(active_before), snap.dim))

        packed = AtlasSnapshot.load(self.index)
        self.assertTrue(packed._active_dense_only_persistence)
        self.assertEqual(packed._n, full_before._n)
        self.assertEqual(packed.active_ids, full_before.active_ids)
        for uid in active_before:
            np.testing.assert_array_equal(packed._X[uid], raw_before[uid])
            np.testing.assert_array_equal(packed._Zb[uid], z_before[uid])
        for uid in retired_before:
            np.testing.assert_array_equal(packed._X[uid], np.zeros(snap.dim, np.float32))
            np.testing.assert_array_equal(packed._Zb[uid], np.zeros(snap.dim, np.float32))
        self.assertEqual([packed._pointer_at(uid) for uid in range(packed._n)], pointers_before)

        full_result = Atlas(full_before, self.encoder).orient(
            "beta walrus manifest", k=3, n_seeds=8, steps=0,
        )
        packed_result = Atlas(packed, self.encoder).orient(
            "beta walrus manifest", k=3, n_seeds=8, steps=0,
        )
        self.assertEqual(packed_result.pointers, full_result.pointers)
        self.assertEqual(packed_result.pointer_scores, full_result.pointer_scores)

        with self.assertRaises(snapshot_module.SnapshotConflict):
            stale_before.save(self.index)

        previous_high_water = packed._n
        packed.maintain(add_or_edit_sources=[("docs/e.md", b"epsilon new appended source.\n")],
                        encoder=self.encoder)
        packed.save(self.index)
        after = AtlasSnapshot.load(self.index)
        self.assertEqual(self._manifest(self.index)["format"], snapshot_module.FORMAT_V6_ACTIVE_DENSE)
        self.assertEqual(after._n, previous_high_water + 1)
        self.assertTrue(after._is_active(previous_high_water))
        self.assertFalse(after._is_active(2))
        self.assertEqual(
            np.load(self._dense_dir(self.index) / "dense_uid.npy").tolist(),
            sorted(int(uid) for uid in after.active_ids),
        )

    def test_empty_active_set_has_a_valid_zero_row_packed_layout(self) -> None:
        snap = self._build()
        snap.maintain(withdraw_sources=[source_id for source_id, _ in self.sources])
        snap.save(self.index)
        snap.compact_retired_dense_rows(self.index)
        loaded = AtlasSnapshot.load(self.index)
        self.assertEqual(loaded._n_active, 0)
        self.assertEqual(loaded._n, len(self.sources))
        arrays = self._dense_dir(self.index)
        self.assertEqual(np.load(arrays / "dense_uid.npy").shape, (0,))
        self.assertEqual(np.load(arrays / "raw_x.npy").shape, (0, self.encoder.dim))
        self.assertEqual(np.load(arrays / "z_epoch.npy").shape, (0, self.encoder.dim))

    def test_loader_rejects_uid_map_and_payload_tampering(self) -> None:
        snap = self._build()
        snap.maintain(withdraw_sources=["docs/c.md"])
        snap.save(self.index)
        snap.compact_retired_dense_rows(self.index)
        arrays = self._dense_dir(self.index)
        uid_path = arrays / "dense_uid.npy"
        uid = np.load(uid_path, allow_pickle=False)
        uid[0], uid[1] = uid[1], uid[0]
        np.save(uid_path, uid, allow_pickle=False)
        with self.assertRaisesRegex(ValueError, "dense_uid.npy must exactly match"):
            AtlasSnapshot.load(self.index)

        original = np.load(arrays / "dense_uid.npy", allow_pickle=False)
        np.save(uid_path, np.sort(original), allow_pickle=False)
        raw_path = arrays / "raw_x.npy"
        raw = np.load(raw_path, allow_pickle=False)
        raw[0, 0] += np.float32(0.125)
        np.save(raw_path, raw, allow_pickle=False)
        with self.assertRaisesRegex(ValueError, "do not match their manifest digests"):
            AtlasSnapshot.load(self.index)

    def test_loader_rejects_trailing_bytes_after_dense_uid_array(self) -> None:
        snap = self._build()
        snap.save(self.index)
        snap.maintain(withdraw_sources=["docs/c.md"])
        snap.save(self.index)
        snap.compact_retired_dense_rows(self.index)
        uid_path = self._dense_dir(self.index) / "dense_uid.npy"
        with uid_path.open("ab") as fh:
            fh.write(b"unexpected trailing data")
        with self.assertRaisesRegex(ValueError, "dense_uid.npy has .*trailing bytes"):
            AtlasSnapshot.load(self.index)

    def test_dense_reload_admission_keeps_free_ram_reserve(self) -> None:
        with (mock.patch("atlas.gpu_guard._host_ram_used_gib", return_value=1.0),
              mock.patch("atlas.gpu_guard._host_ram_available_gib", return_value=2.0)):
            with self.assertRaisesRegex(MemoryError, "byte reserve"):
                snapshot_module._admit_dense_host_bytes(1, "test allocation")

        with (mock.patch("atlas.gpu_guard._host_ram_used_gib", return_value=1.0),
              mock.patch("atlas.gpu_guard._host_ram_available_gib", return_value=3.0)):
                snapshot_module._admit_dense_host_bytes(1, "test allocation")

    def test_dense_free_load_still_binds_active_uid_set_to_manifest(self) -> None:
        snap = self._build()
        snap.maintain(withdraw_sources=["docs/c.md"])
        snap.save(self.index)
        snap.compact_retired_dense_rows(self.index)
        arrays = self._dense_dir(self.index)
        active = np.load(arrays / "active.npy", allow_pickle=False)
        active_ids = np.flatnonzero(active)
        retired_ids = np.flatnonzero(~active)
        self.assertTrue(len(active_ids) and len(retired_ids))
        active[active_ids[0]] = False
        active[retired_ids[0]] = True
        np.save(arrays / "active.npy", active, allow_pickle=False)
        with self.assertRaisesRegex(ValueError, "active.npy IDs do not match"):
            AtlasSnapshot.load(self.index, load_dense=False)

    def test_nonfinite_active_dense_rows_abort_before_manifest_commit(self) -> None:
        snap = self._build()
        snap.save(self.index)
        before = (self.index / "manifest.json").read_bytes()
        snap._Zb[0, 0] = np.float32(np.nan)
        with self.assertRaisesRegex(ValueError, "requires finite active FP32 rows"):
            snap.compact_retired_dense_rows(self.index)
        self.assertEqual((self.index / "manifest.json").read_bytes(), before)

    def test_compaction_is_bound_to_owning_index_directory(self) -> None:
        snap = self._build()
        snap.save(self.index)
        other = Path(self.tmp.name) / "other"
        other.mkdir()
        sentinel = other / "manifest.json"
        sentinel.write_text('{"untouched":true}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "loaded or last-saved index directory"):
            snap.compact_retired_dense_rows(other)
        self.assertEqual(sentinel.read_text(encoding="utf-8"), '{"untouched":true}')

    def test_engine_wrapper_keeps_same_version_serving_digest_current(self) -> None:
        snap = self._build()
        snap.save(self.index)
        atlas = Atlas.load(self.index, self.encoder)
        before = atlas.head().payload
        original = before.loaded_manifest_sha256
        old_version = (before.epoch_id, before.data_version)
        atlas.compact_retired_dense_rows(self.index)
        after = atlas.head().payload
        self.assertEqual((after.epoch_id, after.data_version), old_version)
        self.assertNotEqual(after.loaded_manifest_sha256, original)
        self.assertEqual(after.loaded_manifest_sha256, atlas.snapshot._loaded_manifest_sha256)
        self.assertFalse(atlas.refresh(self.index))

    def test_active_only_format_rejects_new_derived_container_without_mutation(self) -> None:
        # Minimal DOCX accepted by the repository's bounded container extractor.
        document = (
            b'<?xml version="1.0" encoding="UTF-8"?>'
            b'<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            b'<w:body><w:p><w:r><w:t>derived container payload</w:t></w:r></w:p>'
            b'</w:body></w:document>'
        )
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("[Content_Types].xml", b"<Types/>")
            archive.writestr("word/document.xml", document)
        raw_docx = buffer.getvalue()
        snap = AtlasSnapshot.build_from_sources(
            [("docs/plain.txt", b"plain v3 source for the container policy.\n")],
            self.encoder,
            tokenizer_version=3,
            include_containers=True,
            min_bytes=1,
            max_bytes=128,
            max_subspans=1,
            overlap_bytes=0,
        )
        snap.save(self.index)
        snap.compact_retired_dense_rows(self.index)
        before_manifest = (self.index / "manifest.json").read_bytes()
        before_version = (snap.epoch_id, snap.data_version)
        before_active = snap.active_ids
        with self.assertRaisesRegex(ValueError, "does not support derived container units"):
            snap.maintain(
                add_or_edit_sources=[("docs/memo.docx", raw_docx)],
                encoder=self.encoder,
                include_containers=True,
            )
        self.assertEqual((snap.epoch_id, snap.data_version), before_version)
        np.testing.assert_array_equal(snap.active_ids, before_active)
        self.assertEqual((self.index / "manifest.json").read_bytes(), before_manifest)

    def test_compaction_rejects_int8_and_manifest_requires_digest_spec(self) -> None:
        quantized = self._build(dense_storage="int8")
        quantized.save(self.index)
        with self.assertRaisesRegex(ValueError, "requires FP32"):
            quantized.compact_retired_dense_rows(self.index)

        fp32_index = Path(self.tmp.name) / "fp32"
        fp32 = self._build()
        fp32.save(fp32_index)
        fp32.compact_retired_dense_rows(fp32_index)
        meta = self._manifest(fp32_index)
        meta.pop("active_dense_rows")
        (fp32_index / "manifest.json").write_text(json.dumps(meta), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "missing active_dense_rows"):
            AtlasSnapshot.load(fp32_index)

    def test_format_helper_rejects_derived_active_dense_layout(self) -> None:
        with self.assertRaisesRegex(ValueError, "does not support derived"):
            snapshot_module._manifest_format_fields(
                snapshot_module.TOKENIZER_VERSION_V3,
                "fp32",
                derived=True,
                active_dense=True,
            )

    def test_pre_v6_reader_rejects_the_packed_layout_before_columns(self) -> None:
        snap = self._build()
        snap.save(self.index)
        snap.compact_retired_dense_rows(self.index)
        legacy_formats = {
            key: values for key, values in snapshot_module._FORMAT_TOKENIZERS.items()
            if key != snapshot_module.FORMAT_V6_ACTIVE_DENSE
        }
        with mock.patch.dict(snapshot_module._FORMAT_TOKENIZERS, legacy_formats, clear=True):
            with self.assertRaisesRegex(ValueError, "unsupported manifest format"):
                AtlasSnapshot.load(self.index)

    def test_packed_reload_rejects_trailing_bytes_and_oversized_headers_and_admits_exact_peak(self) -> None:
        snap = self._build()
        snap.maintain(withdraw_sources=["docs/c.md"])
        snap.save(self.index)
        snap.compact_retired_dense_rows(self.index)
        arrays = self._dense_dir(self.index)
        admitted: list[int] = []
        with mock.patch.object(snapshot_module, "_admit_dense_host_bytes",
                               side_effect=lambda nbytes, label: admitted.append(nbytes)):
            loaded = AtlasSnapshot.load(self.index)
        n, n_active, dim = len(loaded._active), loaded._n_active, self.encoder.dim
        block = min(n_active, snapshot_module._DENSE_BLOCK_ROWS)
        self.assertIn(2 * n * dim * 4 + 2 * block * dim * 4 + block * 8 + 2 * dim * 8 + block * dim * 8
                      + snapshot_module._DENSE_RELOAD_OVERHEAD_BYTES, admitted)
        # The in-loop FP64 live-row sum is bitwise equal to the canonical post-load chunked sum.
        np.testing.assert_array_equal(
            loaded._live_x_sum, snapshot_module._sum_rows_f64(loaded._X, np.flatnonzero(loaded._active)))
        self.assertEqual(snapshot_module._DENSE_BLOCK_ROWS, 4096)  # == _sum_rows_f64's chunk_size (parity)
        uid_path = arrays / "dense_uid.npy"
        uid_original = uid_path.read_bytes()
        uid_path.write_bytes(b"\x93NUMPY\x02\x00" + (2**32 - 1).to_bytes(4, "little") + b"{}")
        with self.assertRaisesRegex(ValueError, f"dense_uid.npy declares a {2**32 - 1}-byte .npy header"):
            AtlasSnapshot.load(self.index)
        # A wrong-shape header with no array payload must fail on its shape, before any payload read/allocation.
        with uid_path.open("wb") as fh:
            np.lib.format.write_array_header_1_0(
                fh, {"descr": np.dtype(np.int64).str, "fortran_order": False,
                     "shape": (n_active + 1,)},
            )
        with self.assertRaisesRegex(ValueError, "dense_uid.npy must be int64 of shape"):
            AtlasSnapshot.load(self.index)
        uid_path.write_bytes(uid_original)
        for name in ("raw_x.npy", "z_epoch.npy"):
            path = arrays / name
            original = path.read_bytes()
            path.write_bytes(original + b"\x00\x00\x00\x00")
            with self.assertRaisesRegex(ValueError, f"{name} has unexpected trailing bytes"):
                AtlasSnapshot.load(self.index)
            # v2 magic declaring a 4 GiB header must fail before numpy reads (allocates) the header.
            path.write_bytes(b"\x93NUMPY\x02\x00" + (2**32 - 1).to_bytes(4, "little") + b"{}")
            with self.assertRaisesRegex(ValueError, f"{name} declares a {2**32 - 1}-byte .npy header"):
                AtlasSnapshot.load(self.index)
            path.write_bytes(original)


if __name__ == "__main__":
    unittest.main()
