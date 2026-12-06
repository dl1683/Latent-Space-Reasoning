"""CPU custody tests for the content-addressed KV bank (no model, no GPU)."""
import gc
import hashlib
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest import mock

import torch

from atlas import kv_reader
from atlas.kv_reader import (
    BankConflict,
    BankIntegrityError,
    BankRevokedError,
    KvBankStore,
    ModelFingerprintMismatch,
    PackedUnitKV,
    model_fingerprint,
)

L, H, T, D, HID = 3, 2, 4, 8, 16


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _unit(tag: int, *, hidden_layers=(1,)) -> PackedUnitKV:
    g = torch.Generator().manual_seed(tag)
    return PackedUnitKV(
        unit_key=f"t{tag}",
        n_slots=T,
        k_q=torch.full((L, H, T, D), tag % 127, dtype=torch.int8),
        k_s=torch.full((L, H, T, 1), 0.01, dtype=torch.float16),
        v_q=torch.full((L, H, T, D), -(tag % 127), dtype=torch.int8),
        v_s=torch.full((L, H, T, 1), 0.02, dtype=torch.float16),
        salience=torch.arange(T, dtype=torch.float32),
        hidden={l: torch.randn(T, HID, generator=g).to(torch.bfloat16) for l in hidden_layers},
    )


def _tag(u: PackedUnitKV) -> int:
    return int(u.k_q[0, 0, 0, 0])


class _Bank(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        snap = self.tmp / "snap"
        snap.mkdir()
        (snap / "config.json").write_text('{"model_type": "qwen3"}', encoding="utf-8")
        (snap / "tokenizer.json").write_text('{"vocab": {}}', encoding="utf-8")
        self.snap = snap
        self.fp = model_fingerprint(snap, [1, 2, 3])
        self.dir = self.tmp / "bank"
        self.store = KvBankStore(self.dir, fingerprint=self.fp)

    def tearDown(self) -> None:
        self.store = None
        gc.collect()
        self._tmp.cleanup()

    def put(self, tag: int, src: str | None = None, store: KvBankStore | None = None):
        src = src or f"source-{tag}"
        return (store or self.store).put(_unit(tag), source_id=src, source_sha256=_sha(f"{src}:{tag}"))

    def commit(self, units: dict, store: KvBankStore | None = None, removals=()):
        s = store or self.store
        return s.publish(s.head(), upserts=units, removals=removals)


class KvBankCustodyTests(_Bank):
    def test_content_addressing_dedupes_and_roundtrips_bit_exact(self) -> None:
        a1, a2, b = self.put(7), self.put(7), self.put(8)
        self.assertEqual(a1, a2)
        self.assertNotEqual(a1.npz_sha256, b.npz_sha256)
        objs = sorted(p.name for p in (self.dir / "objects").iterdir())
        self.assertEqual(objs, sorted({f"{a1.npz_sha256}.npz", f"{b.npz_sha256}.npz"}))
        data = (self.dir / a1.npz_file).read_bytes()
        self.assertEqual(hashlib.sha256(data).hexdigest(), a1.npz_sha256)
        pin = self.commit({"a": a1})
        (u,) = pin.load(["a"])
        src = _unit(7)
        for name in ("k_q", "k_s", "v_q", "v_s", "salience"):
            self.assertTrue(torch.equal(getattr(u, name), getattr(src, name)), name)
        self.assertTrue(torch.equal(u.hidden[1], src.hidden[1]))
        self.assertEqual(u.hidden[1].dtype, torch.bfloat16)

    def test_model_fingerprint_binds_components_and_fails_closed(self) -> None:
        base = model_fingerprint(self.snap, [1, 2, 3])
        self.assertEqual(base, model_fingerprint(self.snap, [1, 2, 3]))
        self.assertNotEqual(base, model_fingerprint(self.snap, [1, 2, 4]))
        self.assertNotEqual(base, model_fingerprint(self.snap, [1, 2, 3], codec="other-codec"))
        for name in ("config.json", "tokenizer.json"):
            path = self.snap / name
            orig = path.read_bytes()
            path.write_bytes(orig + b" ")
            self.assertNotEqual(base, model_fingerprint(self.snap, [1, 2, 3]), name)
            path.write_bytes(orig)
        self.commit({"a": self.put(1)})
        other_fp = model_fingerprint(self.snap, [9])
        with self.assertRaises(ModelFingerprintMismatch):
            KvBankStore(self.dir, fingerprint=other_fp)
        # A foreign-model object copied into this bank is rejected at publish.
        foreign = KvBankStore(self.tmp / "foreign", fingerprint=other_fp)
        f_entry = self.put(2, store=foreign)
        (self.dir / f_entry.npz_file).write_bytes((self.tmp / "foreign" / f_entry.npz_file).read_bytes())
        with self.assertRaises(ModelFingerprintMismatch):
            self.commit({"x": f_entry})

    def test_object_tamper_detected_before_parse(self) -> None:
        entry = self.put(3)
        pin = self.commit({"a": entry})
        path = self.dir / entry.npz_file
        raw = bytearray(path.read_bytes())
        raw[-40] ^= 0x01
        path.write_bytes(bytes(raw))
        with mock.patch("numpy.load", side_effect=AssertionError("parsed unverified bytes")) as np_load:
            with self.assertRaises(BankIntegrityError):
                pin.load(["a"])
            np_load.assert_not_called()

    def test_bad_layout_rejected_on_cpu_before_device(self) -> None:
        arrays = kv_reader._unit_to_arrays(_unit(4), max_slots=None, fingerprint=self.fp, source_sha256=_sha("s"))
        arrays["k_s"] = arrays["k_s"][:, :, :-1]  # inconsistent scale shape
        data = kv_reader._serialize_npz(arrays)
        sha = hashlib.sha256(data).hexdigest()
        (self.dir / "objects" / f"{sha}.npz").write_bytes(data)
        bad = kv_reader.BankEntry("s", _sha("s"), f"objects/{sha}.npz", sha)
        with mock.patch("torch.from_numpy", side_effect=AssertionError("device transfer")) as from_np:
            with self.assertRaises(BankIntegrityError):
                self.commit({"bad": bad})
            from_np.assert_not_called()
        self.assertEqual(self.store.head().generation, 0)
        # Path traversal / non-content-addressed names are refused outright.
        with self.assertRaises(BankIntegrityError):
            kv_reader.BankEntry("s", _sha("s"), "../evil.npz", sha).validate()

    def test_manifest_and_head_tamper_detected_on_restart(self) -> None:
        pin = self.commit({"a": self.put(5)})
        mpath = self.dir / "manifests" / f"{pin.manifest.manifest_sha256}.json"
        body = json.loads(mpath.read_bytes())
        body["units"]["a"]["source_id"] = "forged"
        mpath.write_bytes(json.dumps(body).encode())
        with self.assertRaises(BankIntegrityError):
            KvBankStore(self.dir, fingerprint=self.fp)
        (self.dir / "HEAD").write_bytes(b'{"format": "atlas-kv-bank-he')
        with self.assertRaises(BankIntegrityError):
            KvBankStore(self.dir, fingerprint=self.fp)

    def test_crash_during_publish_keeps_previous_head(self) -> None:
        pin1 = self.commit({"a": self.put(10)})
        entry = self.put(11)
        real_replace = kv_reader.os.replace

        def crash_on_head(src, dst):
            if Path(dst).name == "HEAD":
                raise OSError("simulated power loss")
            return real_replace(src, dst)

        with mock.patch.object(kv_reader.os, "replace", side_effect=crash_on_head):
            with self.assertRaises(OSError):
                self.commit({"b": entry})
        self.assertIs(self.store.head().pin, pin1.pin)
        self.assertFalse(any(p.name.startswith(".tmp-") for p in self.dir.iterdir()))
        restarted = KvBankStore(self.dir, fingerprint=self.fp)
        self.assertEqual((restarted.head().generation, restarted.head().unit_ids), (1, ("a",)))
        restarted.gc()  # orphan successor manifest reclaimed; sibling staging still protects the object
        manifests = [p.stem for p in (self.dir / "manifests").iterdir()]
        self.assertEqual(manifests, [pin1.manifest.manifest_sha256])
        self.assertEqual(len(list((self.dir / "objects").iterdir())), 2)
        pin1 = None
        self.store = None
        gc.collect()
        self.assertEqual(restarted.gc()["objects"], 1)
        self.assertEqual(len(list((self.dir / "objects").iterdir())), 1)
        self.assertEqual([_tag(u) for u in restarted.head().load(["a"])], [10])

    def test_crash_during_object_write_leaves_no_partial_object(self) -> None:
        with mock.patch.object(kv_reader.os, "fsync", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                self.put(12)
        self.assertEqual(list((self.dir / "objects").iterdir()), [])
        stray = self.dir / "objects" / ".tmp-killed.npz"  # hard kill: tmp survives the process
        stray.write_bytes(b"partial")
        self.assertEqual(self.store.gc()["tmp"], 1)
        self.assertFalse(stray.exists())

    def test_concurrent_readers_never_mix_generations(self) -> None:
        ids = [f"u{i}" for i in range(4)]
        self.commit({uid: self.put(1, src=uid) for uid in ids})
        errors: list[str] = []
        clean_reads = [0]
        stop = threading.Event()
        lock = threading.Lock()

        def reader() -> None:
            while not stop.is_set():
                r = self.store.read(lambda bp: (bp.generation, [_tag(u) for u in bp.load(ids)]))
                if r.partial:
                    if r.value is not None:
                        errors.append("partial read leaked a value")
                    continue
                gen, tags = r.value
                if gen != r.version or tags != [gen % 127] * len(ids):
                    errors.append(f"gen={gen} version={r.version} tags={tags}")
                with lock:
                    clean_reads[0] += 1

        threads = [threading.Thread(target=reader) for _ in range(8)]
        for t in threads:
            t.start()
        try:
            for gen in range(2, 26):
                self.commit({uid: self.put(gen, src=uid) for uid in ids})
                self.store.gc()  # GC concurrently with pinned readers
        finally:
            stop.set()
            for t in threads:
                t.join(timeout=30)
        self.assertEqual(errors, [])
        self.assertGreater(clean_reads[0], 0)
        self.assertEqual(self.store.head().generation, 25)

    def test_mid_read_withdrawal_fails_whole_batch(self) -> None:
        pin = self.commit({"a": self.put(20), "b": self.put(21)})
        real = self.store._load_object_cpu
        calls = [0]

        def withdraw_after_first(entry):
            out = real(entry)
            calls[0] += 1
            if calls[0] == 1:
                self.store.withdraw(self.store.head(), ["b"], reason="takedown")
            return out

        with mock.patch.object(self.store, "_load_object_cpu", side_effect=withdraw_after_first):
            with mock.patch("torch.from_numpy", side_effect=AssertionError("partial batch")) as from_np:
                with self.assertRaises(BankRevokedError):
                    pin.load(["a", "b"])
                from_np.assert_not_called()
        self.assertEqual(self.store.head().unit_ids, ("a",))
        self.assertEqual([_tag(u) for u in pin.load(["a"])], [20])  # unrevoked units stay readable

    def test_revocation_persists_across_restart_and_blocks_rollback(self) -> None:
        a, b = self.put(30), self.put(31)
        self.commit({"a": a, "b": b})
        head_backup = (self.dir / "HEAD").read_bytes()
        self.store.withdraw(self.store.head(), ["a"], reason="poisoned")
        restarted = KvBankStore(self.dir, fingerprint=self.fp)
        self.assertIn(a.source_sha256, restarted.revoked())
        self.assertEqual(restarted.head().unit_ids, ("b",))
        (self.dir / "HEAD").write_bytes(head_backup)  # operator restores an old HEAD
        rolled = KvBankStore(self.dir, fingerprint=self.fp)
        self.assertEqual(set(rolled.head().unit_ids), {"a", "b"})
        with self.assertRaises(BankRevokedError):
            rolled.head().load(["b", "a"])
        self.assertEqual([_tag(u) for u in rolled.head().load(["b"])], [31])
        with self.assertRaises(BankRevokedError):  # re-ingesting the revoked source is refused
            rolled.put(_unit(30), source_id="source-30", source_sha256=a.source_sha256)
        with self.assertRaises(BankRevokedError):  # cannot republish over a revoked carried unit
            rolled.publish(rolled.head(), upserts={"c": self.put(32, store=rolled)})
        # A torn (unacknowledged) ledger tail is ignored and sealed by the next append.
        with open(self.dir / "revoked.jsonl", "ab") as f:
            f.write(b'{"source_sha256": "ab')
        rolled.revoke([_sha("late")], reason="late")
        fresh = KvBankStore(self.dir, fingerprint=self.fp)
        self.assertTrue({a.source_sha256, _sha("late")} <= fresh.revoked())

    def test_revision_keeps_held_pins_withdrawal_revokes_them(self) -> None:
        pin1 = self.commit({"u": self.put(40, src="doc")})
        pin2 = self.commit({"u": self.put(41, src="doc")})  # revision: new source bytes
        with self.assertRaises(BankConflict):  # stale writer must rebase
            self.store.publish(pin1, upserts={})
        self.assertEqual([_tag(u) for u in pin1.load(["u"])], [40])  # snapshot isolation
        self.assertEqual([_tag(u) for u in pin2.load(["u"])], [41])
        self.assertEqual(self.store.read(lambda bp: _tag(bp.load(["u"])[0])).value, 41)
        pin3 = self.store.withdraw(pin2, ["u"], reason="deleted")
        self.assertEqual((pin3.generation, pin3.unit_ids, pin3.data_version), (3, (), 3))
        self.assertEqual([_tag(u) for u in pin1.load(["u"])], [40])  # older revision not revoked
        with self.assertRaises(BankRevokedError):
            pin2.load(["u"])
        with self.assertRaises(KeyError):
            pin3.load(["u"])

    def test_gc_keeps_head_live_pins_and_staged_only(self) -> None:
        old = self.put(50)
        pin_old = self.commit({"u": old})
        new = self.put(51)
        self.commit({"u": new})
        staged = self.put(52)
        first = self.store.gc()
        self.assertEqual((first["objects"], first["manifests"]), (0, 1))  # only genesis is unpinned
        self.assertTrue((self.dir / old.npz_file).exists())
        self.assertEqual([_tag(u) for u in pin_old.load(["u"])], [50])
        del pin_old
        gc.collect()
        removed = self.store.gc()
        self.assertEqual(removed["objects"], 1)
        self.assertEqual(removed["manifests"], 1)  # the released generation
        self.assertFalse((self.dir / old.npz_file).exists())
        self.assertTrue((self.dir / new.npz_file).exists())
        self.assertTrue((self.dir / staged.npz_file).exists())
        restarted = KvBankStore(self.dir, fingerprint=self.fp)
        self.assertEqual([_tag(u) for u in restarted.head().load(["u"])], [51])
        self.assertEqual(restarted.gc()["objects"], 0)  # the sibling store still owns the staged claim
        self.store = None
        gc.collect()
        self.assertEqual(restarted.gc()["objects"], 1)
        self.assertFalse((self.dir / staged.npz_file).exists())

    def test_gc_shares_staged_protection_across_root_aliases(self) -> None:
        alias_store = KvBankStore(self.dir / "objects" / "..", fingerprint=self.fp)
        self.assertEqual(alias_store.root, self.store.root)
        self.assertIs(alias_store._lock, self.store._lock)
        staged = self.put(53, store=alias_store)
        self.assertEqual(self.store.gc()["objects"], 0)
        self.assertTrue((self.dir / staged.npz_file).exists())
        alias_store = None
        gc.collect()
        self.assertEqual(self.store.gc()["objects"], 1)
        self.assertFalse((self.dir / staged.npz_file).exists())

    def test_registry_evicts_root_after_stores_and_failed_constructor(self) -> None:
        root = (self.tmp / "weak-registry").resolve()
        key = os.path.normcase(str(root))
        store = KvBankStore(root, fingerprint=self.fp)
        sibling = KvBankStore(root, fingerprint=self.fp)
        self.assertIs(store._registry_entry, sibling._registry_entry)

        store = None
        sibling = None
        gc.collect()
        self.assertNotIn(key, kv_reader._KV_BANK_REGISTRY)

        other_fp = model_fingerprint(self.snap, [9])
        with self.assertRaises(ModelFingerprintMismatch):
            KvBankStore(root, fingerprint=other_fp)
        gc.collect()
        self.assertNotIn(key, kv_reader._KV_BANK_REGISTRY)

    @unittest.skipUnless(os.name == "nt", "Windows path case folding")
    def test_gc_shares_staged_and_pin_protection_across_case_aliases(self) -> None:
        upper = KvBankStore(Path(str(self.dir).upper()), fingerprint=self.fp)
        lower = KvBankStore(Path(str(self.dir).lower()), fingerprint=self.fp)
        self.assertIs(upper._registry_entry, self.store._registry_entry)
        self.assertIs(lower._registry_entry, self.store._registry_entry)

        staged = self.put(57, store=upper)
        self.assertEqual(lower.gc()["objects"], 0)  # lower alias protects upper's staged object
        old_pin = upper.publish(upper.head(), upserts={"u": staged})
        old_manifest = old_pin.manifest.manifest_sha256
        pending = self.put(58, store=lower)
        new = self.put(59)
        self.store.publish(self.store.refresh(), upserts={"u": new})
        upper.refresh()
        lower.refresh()

        self.assertEqual(self.store.gc()["objects"], 0)
        self.assertEqual([_tag(u) for u in old_pin.load(["u"])], [57])
        old_pin = None
        gc.collect()
        self.assertEqual(self.store.gc()["objects"], 1)
        self.assertFalse((self.dir / staged.npz_file).exists())
        self.assertFalse((self.dir / "manifests" / f"{old_manifest}.json").exists())
        self.assertTrue((self.dir / pending.npz_file).exists())  # lower stays alive and staged
        self.assertEqual([_tag(u) for u in self.store.head().load(["u"])], [59])

    def test_gc_preserves_sibling_store_old_pin_until_released(self) -> None:
        old = self.put(54)
        self.commit({"u": old})
        other = KvBankStore(self.dir, fingerprint=self.fp)
        pin_old = other.head()
        old_manifest = pin_old.manifest.manifest_sha256
        new = self.put(55)
        self.commit({"u": new})
        self.assertEqual(other.refresh().generation, 2)  # only pin_old still roots generation 1

        first = self.store.gc()
        self.assertEqual((first["objects"], first["manifests"]), (0, 1))  # only genesis is unpinned
        self.assertTrue((self.dir / old.npz_file).exists())
        self.assertTrue((self.dir / "manifests" / f"{old_manifest}.json").exists())
        self.assertEqual([_tag(u) for u in pin_old.load(["u"])], [54])

        pin_old = None  # keep the sibling store alive at generation 2
        gc.collect()
        second = self.store.gc()
        self.assertEqual((second["objects"], second["manifests"]), (1, 1))
        self.assertFalse((self.dir / old.npz_file).exists())
        self.assertFalse((self.dir / "manifests" / f"{old_manifest}.json").exists())
        self.assertEqual(other.head().generation, 2)
        self.assertEqual([_tag(u) for u in self.store.head().load(["u"])], [55])

    def test_gc_waits_for_concurrent_sibling_constructor(self) -> None:
        from atlas import kv_reader as _kr

        real_bank_pub = _kr._BankPublication
        real_read_disk_head = self.store._read_disk_head
        after_writer_lock = threading.Event()
        finish_constructor = threading.Event()
        gc_attempting_shared_lock = threading.Event()
        gc_observed_contention: list[bool] = []
        gc_entered = threading.Event()
        constructed: list[KvBankStore] = []
        failures: list[str] = []
        collector_tid: list[int] = []

        entry = self.store._registry_entry
        real_lock = entry.lock

        class _ObservingLock:
            def __enter__(self_l):
                if collector_tid and threading.get_ident() == collector_tid[0]:
                    acquired = real_lock.acquire(blocking=False)
                    if acquired:
                        real_lock.release()
                    gc_observed_contention.append(not acquired)
                    gc_attempting_shared_lock.set()
                return real_lock.__enter__()

            def __exit__(self_l, exc_type, exc, tb):
                return real_lock.__exit__(exc_type, exc, tb)

        observing_lock = _ObservingLock()

        def gated_bank_pub(*args, **kwargs):
            # Runs strictly AFTER `_writer_lock()` is released and BEFORE `entry.stores.add(self)`.
            after_writer_lock.set()
            if not finish_constructor.wait(timeout=30):
                raise TimeoutError("test did not release constructor")
            return real_bank_pub(*args, **kwargs)

        def observed_read_disk_head():
            gc_entered.set()
            siblings = [s for s in entry.stores if s is not self.store]
            if len(siblings) != 1 or not hasattr(siblings[0], "_pub"):
                failures.append("gc entered before sibling publication init and registration")
            return real_read_disk_head()

        def construct() -> None:
            try:
                constructed.append(KvBankStore(self.dir, fingerprint=self.fp))
            except Exception as exc:
                failures.append(f"constructor failed: {exc!r}")

        def collect() -> None:
            collector_tid.append(threading.get_ident())
            try:
                self.store.gc()
            except Exception as exc:
                failures.append(f"gc failed: {exc!r}")

        collector = None
        entry.lock = observing_lock  # type: ignore[assignment]
        self.store._lock = observing_lock  # type: ignore[assignment]
        try:
            with (
                mock.patch.object(_kr, "_BankPublication", side_effect=gated_bank_pub),
                mock.patch.object(self.store, "_read_disk_head", side_effect=observed_read_disk_head),
            ):
                constructor = threading.Thread(target=construct)
                constructor.start()
                try:
                    self.assertTrue(after_writer_lock.wait(timeout=5))
                    collector = threading.Thread(target=collect)
                    collector.start()
                    self.assertTrue(gc_attempting_shared_lock.wait(timeout=5))
                    self.assertEqual(gc_observed_contention, [True], "gc did not observe lock contention")
                    self.assertFalse(gc_entered.is_set(), "gc entered before constructor released shared lock")
                finally:
                    finish_constructor.set()
                    constructor.join(timeout=30)
                    if collector is not None:
                        collector.join(timeout=30)
        finally:
            entry.lock = real_lock
            self.store._lock = real_lock
            for store in constructed:
                store._lock = real_lock

        self.assertFalse(constructor.is_alive())
        self.assertIsNotNone(collector)
        self.assertFalse(collector.is_alive())
        self.assertTrue(gc_entered.is_set())
        self.assertEqual(len(constructed), 1)
        self.assertIn(constructed[0], entry.stores)
        self.assertEqual(failures, [])

    def test_gc_preserves_sibling_claim_when_both_stage_same_digest(self) -> None:
        entry_a = self.put(56)
        other = KvBankStore(self.dir, fingerprint=self.fp)
        entry_b = self.put(56, store=other)
        self.assertEqual(entry_a, entry_b)
        self.assertIn(entry_a.npz_sha256, self.store._staged)
        self.assertIn(entry_b.npz_sha256, other._staged)

        published = self.store.publish(self.store.head(), upserts={"u": entry_a})
        self.assertNotIn(entry_a.npz_sha256, self.store._staged)
        self.assertIn(entry_b.npz_sha256, other._staged)
        published = self.store.publish(published, removals=["u"])
        self.assertEqual(self.store.gc()["objects"], 0)
        self.assertTrue((self.dir / entry_b.npz_file).exists())

        other_pin = other.publish(other.refresh(), upserts={"u": entry_b})
        self.assertNotIn(entry_b.npz_sha256, other._staged)
        self.assertEqual([_tag(u) for u in other_pin.load(["u"])], [56])

    def test_fingerprint_changes_on_weight_edit(self) -> None:
        snap = self.dir / "fake_model"
        snap.mkdir()
        (snap / "config.json").write_text('{"model_type":"qwen3"}', encoding="utf-8")
        (snap / "tokenizer.json").write_text('{"version":"1.0"}', encoding="utf-8")
        wf = snap / "model.safetensors"
        wf.write_bytes(b"\x01\x02\x03\x04weight_bytes_v1")
        fp1 = model_fingerprint(snap, [1, 2])
        wf.write_bytes(b"\x01\x02\x03\x05weight_bytes_v1")
        fp2 = model_fingerprint(snap, [1, 2])
        self.assertNotEqual(fp1, fp2)

    def test_cross_store_pin_rejected(self) -> None:
        other_dir = self.dir / "other_store"
        other = KvBankStore(other_dir, fingerprint=self.fp)
        e1 = self.put(60)
        pin1 = self.commit({"u": e1})
        other.commit if hasattr(other, "commit") else None
        e2 = other.put(_unit(60), source_id=e1.source_id, source_sha256=e1.source_sha256)
        other.publish(other.head(), upserts={"u": e2})
        with self.assertRaises(ValueError):
            other.load(pin1, ["u"])

    def test_withdraw_shared_source_sha_removes_all_siblings(self) -> None:
        sha = _sha("shared-doc")
        e1 = self.store.put(_unit(70), source_id="doc_a", source_sha256=sha)
        e2 = self.store.put(_unit(71), source_id="doc_b", source_sha256=sha)
        e3 = self.put(72)
        pin = self.commit({"u1": e1, "u2": e2, "u3": e3})
        after = self.store.withdraw(pin, ["u1"], reason="shared-takedown")
        self.assertEqual(after.unit_ids, ("u3",))
        self.assertIn(sha, self.store.revoked())
        with self.assertRaises(BankRevokedError):
            pin.load(["u2"])

    def test_layer0_hidden_rejected_by_store(self) -> None:
        u = _unit(80, hidden_layers=(0,))
        with self.assertRaises(BankIntegrityError):
            self.store.put(u, source_id="emb_leak", source_sha256=_sha("emb_leak"))

    def test_p1_read_detects_concurrent_revoke_during_inference(self) -> None:
        e = self.put(90)
        self.commit({"u": e})
        calls = [0]

        def fn(bp) -> int:
            calls[0] += 1
            if calls[0] == 1:
                # Concurrent revoke() during in-flight inference without moving HEAD
                self.store.revoke([e.source_sha256], reason="mid-inference-takedown")
                return 1
            # Second retry must see the revocation when loading!
            bp.load(["u"])
            return 1

        with self.assertRaises(BankRevokedError):
            self.store.read(fn)
        self.assertEqual(calls[0], 2)


if __name__ == "__main__":
    unittest.main()
