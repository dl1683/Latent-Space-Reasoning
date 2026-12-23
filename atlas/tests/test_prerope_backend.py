"""CPU checks for atlas.prerope_backend through the real MCP server, with the raw corpus deleted before serving."""
from __future__ import annotations

import dataclasses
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
from atlas.prerope_backend import PreRopeBackend, _build_identity, _fit_blocks_to_budget, make_backend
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
        import contextlib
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
        import contextlib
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
        reason appended to `watchdog` is a sticky trip: every later checkpoint() or pace() raises it."""
        import contextlib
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
            _, receipt = backend.orient("refund within thirty days", k=4, hop2_quota=1, max_per_source=2)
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
