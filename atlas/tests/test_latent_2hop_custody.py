"""CPU tests for the latent two-hop path and its custody (binding, Tier-1 revocation, save/load race).

Hermetic: the tiny seeded 4-layer Qwen3 from `test_kv_checkpoint_only` (real transformers modules,
no downloads), wired into `NativeKvReader` via `__new__` with the validated chat sink and a
byte-level tokenizer that also supports decode / encode / apply_chat_template. CUDA is hidden and
no real weights are loaded.
"""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import builtins
import contextlib
import gc
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

import torch

from atlas import __main__ as cli
from atlas.benchmarks import gate4b_latent_2hop_panel as g4b
from atlas.benchmarks.verified_opens import OpenLedger
from atlas.embed import HashingEncoder
from atlas.engine import (
    Atlas,
    hop2_query,
    latent_hop_clue,
    merge_two_hop,
    signature_clue,
    sync_tier1,
)
from atlas.chunk import tokenize_generic
from atlas.custody import Pin
from atlas import engine as engine_mod
from atlas import snapshot as snapshot_mod
from atlas.kv_reader import (
    CHAT_QUERY_TAIL,
    CHAT_SINK_PREFIX,
    BankConflict,
    BankIntegrityError,
    BankPin,
    BankRevokedError,
    KvBankStore,
    ModelFingerprintMismatch,
    NativeKvReader,
    hop_clue_suffix,
)
from atlas.native_generate import generate_from_bank
from atlas.snapshot import AtlasSnapshot, Pointer, SnapshotConflict, _save_lock

N_LAYERS, N_KV, N_Q, HEAD_DIM, HIDDEN = 4, 2, 4, 8, 32
L0 = 2
BOS = 256
VOCAB = 258
FP = hashlib.sha256(b"synthetic-qwen3-latent-2hop-tests").hexdigest()
ROOT = Path(__file__).resolve().parents[2]
READER: NativeKvReader | None = None

QUERY = "Which component receives charges from the payment gateway?"
BRIDGE = "ledger/zebra.py"
CORPUS = {
    "billing/gateway.py": (
        "# payment gateway\n"
        "def submit(charge):\n"
        "    # The payment gateway hands every charge to zebrafish_reconciler for settlement.\n"
        "    return zebrafish_reconciler.enqueue(charge, priority='payment')\n"
        "GATEWAY_COMPONENT = 'payment gateway that receives card charges from checkout'\n"
    ),
    BRIDGE: (
        "class zebrafish_reconciler:\n"
        "    '''Drains pending ledger entries nightly; failed batches back off exponentially.'''\n"
        "    def enqueue(self, item, priority):\n"
        "        self.pending.append((priority, item))\n"
        "    def drain(self):\n"
        "        for batch in self.pending: write_ledger(batch)\n"
    ),
    "billing/refunds.py": "Refund component: payment refunds are issued against original charges. " * 4,
    "billing/invoices.py": "Invoice component renders payment receipts for charges and taxes. " * 4,
    "ui/checkout.py": "Checkout component collects payment details and card charges from shoppers. " * 4,
    "ops/alerts.py": "Alerting component pages on-call when payment charges fail repeatedly. " * 4,
    "docs/glossary.md": "Glossary: gateway, component, charges, payment, settlement windows. " * 4,
    "misc/weather.txt": "Barometric pressure dropped sharply before the storm front arrived inland. " * 4,
    "misc/recipes.txt": "Knead the dough, rest it overnight, then bake at high heat until golden. " * 4,
    "misc/astronomy.txt": "Jupiter's moons trace resonant orbits that astronomers track each night. " * 4,
}


class _ByteTokenizer:
    """Byte-level ids (+ optional BOS), decode, and the Qwen3 no-think chat template string."""

    def __call__(self, text, *, add_special_tokens=True, truncation=False, max_length=None, return_tensors=None):
        ids = self.encode(text, add_special_tokens=add_special_tokens)
        if truncation and max_length is not None:
            ids = ids[:max_length]
        return {"input_ids": torch.tensor([ids], dtype=torch.long)}

    def encode(self, text, add_special_tokens=True):
        return ([BOS] if add_special_tokens else []) + list(text.encode("utf-8"))

    def decode(self, ids, skip_special_tokens=True):
        return bytes(int(i) for i in ids if int(i) < 256).decode("utf-8", errors="replace")

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking):
        assert not tokenize and add_generation_prompt and not enable_thinking and len(messages) == 1
        return f"{CHAT_SINK_PREFIX}{messages[0]['content']}{CHAT_QUERY_TAIL}"


def _build_reader() -> NativeKvReader:
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(0)
    cfg = Qwen3Config(
        vocab_size=VOCAB, hidden_size=HIDDEN, intermediate_size=64, num_hidden_layers=N_LAYERS,
        num_attention_heads=N_Q, num_key_value_heads=N_KV, head_dim=HEAD_DIM, max_position_embeddings=4096,
        use_sliding_window=False, tie_word_embeddings=False,
    )
    cfg._attn_implementation = "sdpa"
    model = Qwen3ForCausalLM(cfg)
    g = torch.Generator().manual_seed(1234)
    with torch.no_grad():
        for _name, p in model.named_parameters():
            if p.ndim == 1:
                p.copy_(1.0 + 0.1 * torch.randn(p.shape, generator=g))
            else:
                p.copy_(torch.randn(p.shape, generator=g) * (p.shape[1] ** -0.5 if p.shape[0] != VOCAB else 1.0))
    model = model.to(torch.bfloat16).eval()
    r = NativeKvReader.__new__(NativeKvReader)
    r.snapshot_path = Path("synthetic")
    r.device = "cpu"
    r.sink_prefix = CHAT_SINK_PREFIX
    r.dtype = torch.bfloat16
    r.tokenizer = _ByteTokenizer()
    r.model = model
    r.stop_ids = ()
    r._stop_ids_t = None
    r.n_layers, r.n_kv_heads, r.head_dim, r.hidden_size = N_LAYERS, N_KV, HEAD_DIM, HIDDEN
    r.bytes_per_slot_bf16 = N_LAYERS * N_KV * HEAD_DIM * 2 * 2
    r.bytes_per_slot_int8_packed = N_LAYERS * N_KV * (HEAD_DIM + 2) * 2
    r.sink_ids = r.tokenizer(CHAT_SINK_PREFIX)["input_ids"]
    r.sink_len = int(r.sink_ids.shape[1])
    r.__dict__["fingerprint"] = FP  # cached_property slots: no snapshot files to hash
    r.__dict__["newline_token_ids"] = frozenset({10})
    with torch.inference_mode():
        pkv = model.model(input_ids=r.sink_ids, use_cache=True).past_key_values
    r._sink_k, r._sink_v = (x.clone() for x in r._stack_cache(pkv))
    return r


def setUpModule() -> None:
    global READER
    READER = _build_reader()


def tearDownModule() -> None:
    global READER
    READER = None
    gc.collect()


def _sources(corpus=CORPUS) -> list[tuple[str, bytes]]:
    return [(k, v.encode("utf-8")) for k, v in sorted(corpus.items())]


def _atlas(**kw) -> Atlas:
    enc = HashingEncoder(dim=64, seed=7)
    return Atlas(AtlasSnapshot.build_from_sources(_sources(), enc, include_source_context=False), enc, **kw)


def _uids(atlas: Atlas, source_id: str) -> list[int]:
    return list(atlas.snapshot.source_to_units[source_id])


@contextlib.contextmanager
def _track_opens():
    """Record every path opened through builtins.open / io.open / os.open."""
    seen: list[str] = []
    real_open, real_io_open, real_os_open = builtins.open, io.open, os.open

    def _rec(f):
        if isinstance(f, (str, bytes, os.PathLike)):
            seen.append(os.path.normcase(os.path.abspath(os.fsdecode(f))))

    def b_open(file, *a, **kw):
        _rec(file)
        return real_open(file, *a, **kw)

    def i_open(file, *a, **kw):
        _rec(file)
        return real_io_open(file, *a, **kw)

    def o_open(path, *a, **kw):
        _rec(path)
        return real_os_open(path, *a, **kw)

    with mock.patch.object(builtins, "open", b_open), mock.patch.object(io, "open", i_open), \
            mock.patch.object(os, "open", o_open):
        yield seen


def _tier1(atlas: Atlas, root: Path, *, max_length: int = 96) -> tuple[KvBankStore, dict]:
    store = KvBankStore(root, fingerprint=FP)
    rep = sync_tier1(atlas.snapshot, store, READER, sources_text=dict(_sources()), checkpoint_l0=L0,
                     max_length=max_length)
    return store, rep


# --------------------------------------------------------------------------- 1. binding


class BindingTests(unittest.TestCase):
    def test_binding_stable_and_non_colliding_on_duplicate_content(self) -> None:
        text = ("identical bytes in two different files " * 10).encode("utf-8")
        enc = HashingEncoder(dim=32, seed=1)
        snap = AtlasSnapshot.build_from_sources([("a/dup.txt", text), ("b/dup.txt", text)], enc)
        pa, pb = snap._pointer_at(_first(snap, "a/dup.txt")), snap._pointer_at(_first(snap, "b/dup.txt"))
        self.assertEqual(pa.sha256, pb.sha256)  # same span content...
        self.assertNotEqual(pa.binding_sha256, pb.binding_sha256)  # ...distinct bindings
        self.assertRegex(pa.binding_sha256, r"^[0-9a-f]{64}$")
        self.assertEqual(pa.binding_sha256, Pointer(**pa.to_dict()).binding_sha256)  # stable
        # epoch/data_version do not enter the binding; every identity field does.
        moved = Pointer(**{**pa.to_dict(), "epoch_id": 9, "data_version": 99})
        self.assertEqual(moved.binding_sha256, pa.binding_sha256)
        for field, value in (("unit_id", pa.unit_id + 1), ("byte_start", pa.byte_start + 1),
                             ("byte_end", pa.byte_end + 1), ("source_version", "f" * 16)):
            self.assertNotEqual(Pointer(**{**pa.to_dict(), field: value}).binding_sha256, pa.binding_sha256)
        self.assertNotIn("binding_sha256", pa.to_dict())  # pointer wire format unchanged

    def test_readded_file_gets_a_new_binding(self) -> None:
        atlas = _atlas()
        old = [atlas.snapshot._pointer_at(u) for u in _uids(atlas, BRIDGE)]
        atlas.maintain(withdraw_sources=[BRIDGE])
        atlas.maintain(add_or_edit_sources=[(BRIDGE, CORPUS[BRIDGE].encode("utf-8"))])
        new = [atlas.snapshot._pointer_at(u) for u in _uids(atlas, BRIDGE)]
        self.assertEqual([p.sha256 for p in old], [p.sha256 for p in new])
        self.assertTrue({p.binding_sha256 for p in old}.isdisjoint({p.binding_sha256 for p in new}))


def _first(snap: AtlasSnapshot, source_id: str) -> int:
    return snap.source_to_units[source_id][0]


# --------------------------------------------------------------------------- 2. save/load race


class SnapshotRaceTests(unittest.TestCase):
    def setUp(self) -> None:
        enc = HashingEncoder(dim=32, seed=3)
        self.a = AtlasSnapshot.build_from_sources(_sources(), enc)
        self.b = AtlasSnapshot.build_from_sources(_sources(), enc)
        self.b.maintain(withdraw_sources=["misc/recipes.txt"])

    def test_load_recovers_when_arrays_rotate_mid_load(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            self.a.save(d)
            real = AtlasSnapshot._load_v2
            calls = {"n": 0}

            def rotating(snap_self, root, meta, *, mmap):
                calls["n"] += 1
                if calls["n"] == 1:  # two publications after the grace window prune a's set
                    self.b.save(d)
                    self.assertTrue((Path(d) / meta["arrays_dir"]).exists())  # predecessor kept
                    self.b.save(d)
                    self.assertFalse((Path(d) / meta["arrays_dir"]).exists())
                return real(snap_self, root, meta, mmap=mmap)

            with mock.patch.object(AtlasSnapshot, "_load_v2", rotating), \
                    mock.patch.object(snapshot_mod, "_ARRAYS_GRACE_S", 0.0):
                got = AtlasSnapshot.load(d)
            self.assertEqual(calls["n"], 2)
            self.assertEqual(got.data_version, self.b.data_version)
            self.assertEqual(sorted(got.active_ids), sorted(self.b.active_ids))

    def test_grace_window_keeps_a_pinned_set_through_many_saves(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            self.a.save(d)
            pinned = json.loads((Path(d) / "manifest.json").read_text(encoding="utf-8"))["arrays_dir"]
            for _ in range(3):
                self.b.save(d)
            self.assertTrue((Path(d) / pinned).is_dir())  # superseded < grace ago: still loadable
            with mock.patch.object(snapshot_mod, "_ARRAYS_GRACE_S", 0.0):
                self.b.save(d)
            self.assertFalse((Path(d) / pinned).exists())
            self.assertEqual(list(Path(d).glob(".trash_*")), [])

    def test_stale_instance_cannot_roll_back_a_withdrawal(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            self.a.save(d)
            first = AtlasSnapshot.load(d)
            second = AtlasSnapshot.load(d)
            first.maintain(withdraw_sources=["misc/weather.txt"])
            first.save(d)
            second.maintain(withdraw_sources=["misc/astronomy.txt"])
            with self.assertRaises(SnapshotConflict):
                second.save(d)  # would silently restore misc/weather.txt
            got = AtlasSnapshot.load(d)
            self.assertNotIn("misc/weather.txt", {got._pointer_at(int(u)).source_id for u in got.active_ids})
            first.save(d)  # the up-to-date instance keeps saving
            live = AtlasSnapshot.load(d)
            view = live.freeze()
            live.maintain(withdraw_sources=["docs/glossary.md"])
            live.save(d)
            with self.assertRaises(SnapshotConflict):  # a frozen view keeps its own lineage
                view.save(d)

    def test_unreadable_predecessor_skips_pruning(self) -> None:
        with tempfile.TemporaryDirectory() as d, mock.patch.object(snapshot_mod, "_ARRAYS_GRACE_S", 0.0):
            fresh = AtlasSnapshot.build_from_sources(_sources(), HashingEncoder(dim=32, seed=3))
            fresh.save(d)
            fresh.save(d)
            sets_before = {p.name for p in Path(d).glob("arrays_*")}
            (Path(d) / "manifest.json").write_text("{torn", encoding="utf-8")
            AtlasSnapshot.build_from_sources(_sources(), HashingEncoder(dim=32, seed=3)).save(d)
            self.assertTrue(sets_before <= {p.name for p in Path(d).glob("arrays_*")})

    def test_load_gives_up_after_one_retry(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            self.a.save(d)
            with mock.patch.object(AtlasSnapshot, "_load_v2", side_effect=FileNotFoundError("gone")) as m:
                with self.assertRaises(FileNotFoundError):
                    AtlasSnapshot.load(d)
            self.assertEqual(m.call_count, 2)

    def test_concurrent_savers_and_loaders(self) -> None:
        errors: list[BaseException] = []
        done = threading.Event()
        with tempfile.TemporaryDirectory() as d:
            self.a.save(d)

            def saver(snap):
                try:
                    for _ in range(8):
                        snap.save(d)
                        time.sleep(0.03)
                except BaseException as exc:  # noqa: BLE001
                    errors.append(exc)

            def loader():
                try:
                    while not done.is_set():
                        s = AtlasSnapshot.load(d)
                        self.assertIn(s.data_version, (self.a.data_version, self.b.data_version))
                except BaseException as exc:  # noqa: BLE001
                    errors.append(exc)

            # Two threads share one snapshot (its own lineage); a second instance would be a
            # SnapshotConflict by design (test_stale_instance_cannot_roll_back_a_withdrawal).
            savers = [threading.Thread(target=saver, args=(self.a,)) for _ in range(2)]
            loaders = [threading.Thread(target=loader) for _ in range(3)]
            for t in loaders + savers:
                t.start()
            for t in savers:
                t.join()
            done.set()
            for t in loaders:
                t.join()
            self.assertEqual(errors, [])
            final = json.loads((Path(d) / "manifest.json").read_text(encoding="utf-8"))
            self.assertTrue((Path(d) / final["arrays_dir"]).is_dir())
            self.assertEqual(list(Path(d).glob("*.tmp")), [])
            AtlasSnapshot.load(d)

    def test_save_lock_excludes_other_processes(self) -> None:
        code = ("import sys\nfrom atlas.snapshot import _save_lock\ntry:\n"
                "    with _save_lock(sys.argv[1], timeout_s=0.3):\n        sys.exit(0)\n"
                "except TimeoutError:\n    sys.exit(3)\n")
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
        with tempfile.TemporaryDirectory() as d:
            with _save_lock(d):
                held = subprocess.run([sys.executable, "-B", "-c", code, d], cwd=ROOT, env=env, timeout=120)
            free = subprocess.run([sys.executable, "-B", "-c", code, d], cwd=ROOT, env=env, timeout=120)
        self.assertEqual((held.returncode, free.returncode), (3, 0))


# --------------------------------------------------------------------------- 3. open_existing


class OpenExistingTests(unittest.TestCase):
    def test_roundtrip_and_fail_closed(self) -> None:
        atlas = _atlas()
        with tempfile.TemporaryDirectory() as d:
            store, _ = _tier1(atlas, Path(d) / "kv")
            reopened = KvBankStore.open_existing(Path(d) / "kv")
            self.assertEqual(reopened.fingerprint, FP)
            self.assertEqual(reopened.head().generation, store.head().generation)
            self.assertEqual(set(reopened.head().unit_ids), set(store.head().unit_ids))
            # Revoking through the weight-free handle blocks the original store's pin.
            pin = store.head()
            key = pin.unit_ids[0]
            reopened.revoke([pin.manifest.units[key].source_sha256], reason="test")
            with self.assertRaises(BankRevokedError):
                pin.load([key])

            with self.assertRaises(FileNotFoundError):
                KvBankStore.open_existing(Path(d) / "absent")
            self.assertFalse((Path(d) / "absent").exists())  # never creates a genesis bank
            # HEAD vanishing between open_existing's read and the constructor: still no genesis.
            with self.assertRaises(FileNotFoundError):
                KvBankStore(Path(d) / "absent2", fingerprint=FP, _create=False)
            self.assertFalse((Path(d) / "absent2").exists())
            head = Path(d) / "kv" / "HEAD"
            for bad in (b"not json", json.dumps({"format": "x"}).encode(),
                        json.dumps({"format": "atlas-kv-bank-head-v1", "fingerprint": "nope"}).encode()):
                head.write_bytes(bad)
                with self.assertRaises(BankIntegrityError):
                    KvBankStore.open_existing(Path(d) / "kv")

    def test_malformed_ledger_is_an_integrity_error(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            store = KvBankStore(d, fingerprint=FP)
            for bad in (b"{oops\n", b"[1, 2]\n"):
                (Path(d) / "revoked.jsonl").write_bytes(bad)
                fresh = KvBankStore.open_existing(d)
                with self.assertRaises(BankIntegrityError):
                    fresh.revoked()
            self.assertIsNotNone(store)

    def test_two_writers_never_lose_a_revocation_or_a_head(self) -> None:
        atlas = _atlas()
        with tempfile.TemporaryDirectory() as d:
            s1, _ = _tier1(atlas, Path(d), max_length=64)
            s2 = KvBankStore.open_existing(d)
            shas = [hashlib.sha256(f"r{i}".encode()).hexdigest() for i in range(40)]
            threads = [threading.Thread(target=s.revoke, args=(shas[i::2],), kwargs={"reason": "race"})
                       for i, s in enumerate((s1, s2))]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            self.assertEqual(set(shas), set(KvBankStore.open_existing(d).revoked()))  # all 40 durable
            # HEAD CAS is against disk: s1's in-process pin is stale once s2 publishes.
            key = s2.head().unit_ids[0]
            s2.publish(s2.head(), removals=[key])
            with self.assertRaises(BankConflict):
                s1.publish(s1.head(), removals=[s1.head().unit_ids[1]])
            self.assertNotIn(key, s1.refresh().unit_ids)
            s1.publish(s1.head(), removals=[s1.head().unit_ids[0]])  # after refresh it succeeds
            # Multi-generation jump: s2 is two generations behind and refresh adopts the jump.
            s1.publish(s1.head(), removals=[s1.head().unit_ids[0]])
            self.assertEqual(s2.refresh().generation, s1.head().generation)
            # A stale withdraw fails its CAS BEFORE revoking anything.
            s2.publish(s2.head(), removals=[s2.head().unit_ids[0]])
            victim = s1.head().unit_ids[-1]
            sha = s1.head().manifest.units[victim].source_sha256
            with self.assertRaises(BankConflict):
                s1.withdraw(s1.head(), [victim])
            self.assertNotIn(sha, KvBankStore.open_existing(d).revoked())

    def test_refresh_invalidates_inflight_read_in_place(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            s1 = KvBankStore(d, fingerprint=FP)
            s2 = KvBankStore.open_existing(d)
            pub = s1._pub
            seen: list[int] = []

            def fn(bp: BankPin) -> int:
                seen.append(bp.generation)
                if len(seen) == 1:  # another process jumps HEAD 2 generations / 2 epochs; we refresh mid-read
                    for _ in range(2):
                        s2.publish(s2.head(), epoch_id=s2.head().epoch_id + 1)
                    self.assertEqual(s1.refresh().generation, 2)
                return bp.generation

            res = s1.read(fn)
            self.assertIs(s1._pub, pub)  # ONE publication, advanced in place (never replaced)
            self.assertEqual(seen, [0, 2])  # the stale-pinned attempt was retried, not returned
            self.assertEqual((res.partial, res.value, res.version, res.epoch, res.attempts), (False, 2, 2, 2, 2))

            def churn(bp: BankPin) -> int:  # head changes during BOTH attempts -> fail closed
                s2.publish(s2.head())
                s1.refresh()
                return bp.generation

            res = s1.read(churn)
            self.assertEqual((res.partial, res.value, res.version), (True, None, 4))
            self.assertEqual(s1.refresh().generation, 4)  # same HEAD: no-op
            head = pub.head()
            with self.assertRaises(ValueError):  # adoption is monotone (version up, epoch never down)
                pub.adopt(head, Pin(head.epoch - 1, head.version + 1, head.payload))
            with self.assertRaises(ValueError):
                pub.adopt(head, Pin(head.epoch, head.version, head.payload))
            self.assertFalse(pub.adopt(Pin(head.epoch, head.version, head.payload),
                                       Pin(head.epoch, head.version + 1, head.payload)))  # stale expected: no CAS
            self.assertIs(pub.head(), head)

    def test_withdraw_keeps_writer_lock_through_revocation_and_head_publish(self) -> None:
        atlas = _atlas()
        with tempfile.TemporaryDirectory() as d:
            withdrawing, _ = _tier1(atlas, Path(d), max_length=64)
            competitor = KvBankStore.open_existing(d)
            withdraw_pin = withdrawing.head()
            competitor_pin = competitor.head()
            victim = withdraw_pin.unit_ids[0]
            victim_sha = withdraw_pin.manifest.units[victim].source_sha256
            self.assertGreater(len(withdraw_pin.unit_ids), 1)

            competitor_attempting = threading.Event()
            competitor_done = threading.Event()
            thread_result: list[BaseException | None] = []
            competitor_threads: list[threading.Thread] = []
            real_withdraw_lock = withdrawing._writer_lock
            real_competitor_lock = competitor._writer_lock
            real_read_disk_head = withdrawing._read_disk_head
            started = False

            def competitor_writer_lock():
                competitor_attempting.set()
                return real_competitor_lock()

            @contextlib.contextmanager
            def withdrawing_writer_lock():
                with real_withdraw_lock():
                    yield
                # On the old implementation, withdraw released this lock after its
                # stale check and reacquired it separately for revoke/publish. Let the
                # queued competing publication win exactly that gap. On the fixed
                # implementation, this exit follows the completed withdrawal instead.
                if competitor_attempting.is_set():
                    self.assertTrue(competitor_done.wait(5), "competing publisher stayed blocked")

            def publish_competing_generation() -> None:
                try:
                    competitor.publish(competitor_pin)
                except BaseException as exc:  # propagate worker failures to the test thread
                    thread_result.append(exc)
                else:
                    thread_result.append(None)
                finally:
                    competitor_done.set()

            def read_disk_head():
                nonlocal started
                result = real_read_disk_head()
                if not started:
                    started = True
                    thread = threading.Thread(target=publish_competing_generation)
                    competitor_threads.append(thread)
                    thread.start()
                    self.assertTrue(competitor_attempting.wait(5), "competitor did not reach writer lock")
                return result

            # Both stores live in this process, so they share the per-root registry RLock (`_lock`) and the
            # competitor would block on it before ever reaching `_writer_lock()`. Give the competitor its own
            # RLock so the two instances behave like two OS processes that share only the cross-process
            # writer lock, which is exactly the lock whose retention this test checks.
            with mock.patch.object(competitor, "_lock", threading.RLock()), \
                    mock.patch.object(withdrawing, "_writer_lock", side_effect=withdrawing_writer_lock), \
                    mock.patch.object(competitor, "_writer_lock", side_effect=competitor_writer_lock), \
                    mock.patch.object(withdrawing, "_read_disk_head", side_effect=read_disk_head):
                try:
                    withdrawing.withdraw(withdraw_pin, [victim], reason="cross-process race regression")
                finally:
                    for thread in competitor_threads:
                        thread.join(timeout=5)
                        self.assertFalse(thread.is_alive(), "competing publisher did not finish")

            self.assertEqual(len(thread_result), 1)
            self.assertIsInstance(thread_result[0], BankConflict)
            disk = KvBankStore.open_existing(d)
            self.assertNotIn(victim, disk.head().unit_ids)
            self.assertIn(victim_sha, disk.revoked())
            self.assertGreater(len(disk.head().unit_ids), 0)

    def test_encoding_policy_is_bound_per_bank(self) -> None:
        atlas = _atlas()
        with tempfile.TemporaryDirectory() as d:
            store, _ = _tier1(atlas, Path(d), max_length=64)
            self.assertEqual(store.policy(), {"checkpoint_l0": L0, "max_length": 64, "sink_prefix": CHAT_SINK_PREFIX})
            for kw in ({"checkpoint_l0": L0, "max_length": 96}, {"checkpoint_l0": None, "max_length": 64}):
                with self.assertRaises(BankIntegrityError):
                    sync_tier1(atlas.snapshot, store, READER, sources_text=dict(_sources()), **kw)
            (Path(d) / "policy.json").unlink()  # units present, policy unknown: refuse
            with self.assertRaises(BankIntegrityError):
                sync_tier1(atlas.snapshot, store, READER, sources_text=dict(_sources()), checkpoint_l0=L0,
                           max_length=64)


# --------------------------------------------------------------------------- 4. emit_hop_clue


class EmitHopClueTests(unittest.TestCase):
    TEXTS = ("Oren works in Lisbon.", "The ledger is kept by Oren.", "Nobody likes Mondays.")

    def _units(self, **kw):
        return [READER.encode_unit(t, unit_key=f"u{i}", max_length=64, **kw) for i, t in enumerate(self.TEXTS)]

    def _ref(self, bank, q, n):
        return generate_from_bank(READER, bank, hop_clue_suffix(q), max_new_tokens=n, stop_at_newline=True)["text"]

    def test_checkpoint_full_and_qonly_paths(self) -> None:
        q = "Where does the ledger keeper work?"
        ck = self._units(checkpoint_l0=L0)
        labels: list[str] = []
        info = READER.emit_hop_clue(ck, q, max_new_tokens=5, checkpoint_fn=labels.append)
        bank = READER.compose_bank_from_checkpoint(ck, block_local=False)[0]
        self.assertEqual(info["clue"], self._ref(bank, q, 5))
        self.assertEqual((info["mode"], info["units_used"], info["units_dropped"]), ("checkpoint", 3, 0))
        self.assertEqual(info["composed_tokens"], READER.sink_len + sum(u.n_slots for u in ck))
        self.assertEqual(info["unit_keys_used"], ["u0", "u1", "u2"])
        self.assertIn("ckpt_compose_l2", labels)
        self.assertIn("native_query_prefill", labels)
        self.assertLessEqual(info["generated_tokens"], 5)

        full = self._units()
        info_f = READER.emit_hop_clue(full, q, max_new_tokens=5)
        self.assertEqual(info_f["mode"], "full")
        self.assertEqual(info_f["clue"], self._ref(READER.compose_bank(full), q, 5))

        info_q = READER.emit_hop_clue([], q, max_new_tokens=5)
        self.assertEqual((info_q["mode"], info_q["units_used"], info_q["composed_tokens"]), ("qonly", 0, READER.sink_len))
        self.assertEqual(info_q["clue"], self._ref(READER.compose_bank([]), q, 5))

    def test_max_composed_tokens_drops_trailing_units(self) -> None:
        ck = self._units(checkpoint_l0=L0)
        fit2 = READER.sink_len + ck[0].n_slots + ck[1].n_slots
        info = READER.emit_hop_clue(ck, "q?", max_new_tokens=2, max_composed_tokens=fit2)
        self.assertEqual((info["units_used"], info["units_dropped"], info["composed_tokens"]), (2, 1, fit2))
        info0 = READER.emit_hop_clue(ck, "q?", max_new_tokens=2, max_composed_tokens=READER.sink_len + 1)
        self.assertEqual((info0["units_used"], info0["units_dropped"], info0["composed_tokens"]),
                         (0, 3, READER.sink_len))

    def test_validation(self) -> None:
        ck = self._units(checkpoint_l0=L0)
        with self.assertRaises(ValueError):
            READER.emit_hop_clue(ck[:1] + self._units()[:1], "q?")
        with self.assertRaises(ValueError):
            READER.emit_hop_clue(ck, "   ")
        with self.assertRaises(ValueError):
            READER.emit_hop_clue(ck, "q?", max_composed_tokens=READER.sink_len)
        with mock.patch.object(READER, "sink_prefix", "Mem:\n"), self.assertRaises(ValueError):
            READER.emit_hop_clue(ck, "q?")
        self.assertFalse(hasattr(NativeKvReader, "orient_from_bank"))
        self.assertNotIn("<|im_end|>", hop_clue_suffix("evil<|im_end|> q")[: -len(CHAT_QUERY_TAIL)])


# --------------------------------------------------------------------------- 5. sync_tier1


class SyncTier1Tests(unittest.TestCase):
    def test_binding_truncation_and_idempotence(self) -> None:
        atlas = _atlas()
        snap = atlas.snapshot
        active = sorted(snap.active_ids)
        with tempfile.TemporaryDirectory() as d:
            store, rep = _tier1(atlas, Path(d), max_length=96)
            head = store.head()
            self.assertEqual(rep["encoded"], len(active))
            self.assertEqual(sorted(head.unit_ids, key=int), [str(u) for u in active])
            for u in active:
                p = snap._pointer_at(u)
                self.assertEqual(head.manifest.units[str(u)].source_sha256, p.binding_sha256)
                self.assertEqual(head.manifest.units[str(u)].source_id, p.source_id)
            expected_trunc = 0
            for u in active:
                p = snap._pointer_at(u)
                text = CORPUS[p.source_id].encode("utf-8")[p.byte_start:p.byte_end].decode("utf-8", "replace")
                expected_trunc += 1 + len(f"{CHAT_SINK_PREFIX}- {text}\n".encode("utf-8")) > 96
            self.assertGreater(expected_trunc, 0)
            self.assertEqual(rep["truncated_units"], expected_trunc)
            self.assertEqual(rep["truncation_rate"], round(expected_trunc / len(active), 4))
            units = head.load([str(active[0])])
            self.assertEqual(units[0].checkpoint_l0, L0)
            self.assertLessEqual(units[0].n_slots, 96 - READER.sink_len)

            again = sync_tier1(snap, store, READER, sources_text=dict(_sources()), checkpoint_l0=L0, max_length=96)
            self.assertEqual((again["encoded"], again["already_synced"], again["published"]), (0, len(active), False))

    def test_caps_missing_text_tamper_and_stale_removal(self) -> None:
        atlas = _atlas()
        n = len(atlas.snapshot.active_ids)
        with tempfile.TemporaryDirectory() as d:
            store = KvBankStore(d, fingerprint=FP)
            kw = dict(checkpoint_l0=L0, max_length=64)
            capped = sync_tier1(atlas.snapshot, store, READER, sources_text=dict(_sources()), max_units=3, **kw)
            self.assertEqual((capped["encoded"], capped["remaining"]), (3, n - 3))
            tampered = dict(_sources())
            tampered[BRIDGE] = b"X" + tampered[BRIDGE][1:]
            partial = sync_tier1(atlas.snapshot, store, READER,
                                 sources_text={k: v for k, v in tampered.items() if k != "misc/weather.txt"}, **kw)
            self.assertEqual(partial["missing_text"], len(_uids(atlas, "misc/weather.txt")))
            self.assertEqual(partial["sha_mismatch"], len(_uids(atlas, BRIDGE)))
            # Withdraw from Tier 0 without Tier-1 revocation: sync revokes + removes the stale units.
            plain = Atlas(atlas.snapshot, atlas.encoder)
            gone = _uids(plain, "misc/recipes.txt")
            plain.maintain(withdraw_sources=["misc/recipes.txt"])
            rec = sync_tier1(plain.snapshot, store, None)
            self.assertEqual(rec["removed_stale"], len(gone))
            self.assertTrue({str(u) for u in gone}.isdisjoint(store.head().unit_ids))

    def test_miskeyed_live_binding_is_removed_not_revoked(self) -> None:
        atlas = _atlas()
        with tempfile.TemporaryDirectory() as d:
            store, _ = _tier1(atlas, Path(d), max_length=64)
            live = atlas.snapshot._pointer_at(_first(atlas.snapshot, "billing/gateway.py"))
            alias = store.head().manifest.units[str(live.unit_id)]
            store.publish(store.head(), upserts={"999999": alias})  # stale key, live binding
            rep = sync_tier1(atlas.snapshot, store, None)
            self.assertEqual(rep["removed_stale"], 1)
            self.assertNotIn(live.binding_sha256, store.revoked())
            self.assertNotIn("999999", store.head().unit_ids)
            meta = latent_hop_clue(store, READER, [live], QUERY, max_new_tokens=2)
            self.assertEqual((meta["status"], meta["units_loaded"]), ("ok", 1))

    def test_tier0_change_during_sync_publishes_nothing(self) -> None:
        atlas = _atlas()
        with tempfile.TemporaryDirectory() as d:
            store = KvBankStore(d, fingerprint=FP)
            fired: list[str] = []

            def pace(label: str) -> None:
                if not fired:
                    fired.append(label)
                    Atlas(atlas.snapshot, atlas.encoder).maintain(withdraw_sources=["misc/weather.txt"])

            gen0 = store.head().generation
            rep = sync_tier1(atlas.snapshot, store, READER, sources_text=dict(_sources()), checkpoint_l0=L0,
                             max_length=64, pace_fn=pace, max_units=4)
            self.assertTrue(rep["tier0_changed"])
            self.assertFalse(rep["published"])
            self.assertEqual(store.head().generation, gen0)
            self.assertEqual(store.revoked(), frozenset())
            again = sync_tier1(atlas.snapshot, store, READER, sources_text=dict(_sources()), checkpoint_l0=L0,
                               max_length=64)
            self.assertFalse(again["tier0_changed"])
            self.assertEqual(again["encoded"], len(atlas.snapshot.active_ids))


# --------------------------------------------------------------------------- 6. deep orient


class DeepOrientTests(unittest.TestCase):
    K, Q2 = 4, 2

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        cls.atlas = _atlas()
        cls.store, _ = _tier1(cls.atlas, Path(cls.tmp.name) / "kv")
        cls.atlas.kv_store, cls.atlas.kv_reader = cls.store, READER
        cls.corpus_dir = Path(cls.tmp.name) / "corpus"
        for sid, text in CORPUS.items():
            (cls.corpus_dir / sid).parent.mkdir(parents=True, exist_ok=True)
            (cls.corpus_dir / sid).write_text(text, encoding="utf-8")

    @classmethod
    def tearDownClass(cls) -> None:
        cls.store = None
        cls.atlas = None
        gc.collect()
        cls.tmp.cleanup()

    def _seed_only(self, q=QUERY):
        return self.atlas.orient(q, k=self.K, n_seeds=self.K, steps=0, transport_quota=0, empty_seed_floor=0.0)

    def _deep(self, **kw):
        args = dict(k=self.K, n_seeds=self.K, empty_seed_floor=0.0, deep=True, hop1_seeds=3, hop2_quota=self.Q2,
                    max_new_tokens=6)
        args.update(kw)
        return self.atlas.orient(QUERY, **args)

    def test_deep_false_output_unchanged(self) -> None:
        plain = Atlas(self.atlas.snapshot, self.atlas.encoder)
        for kw in ({}, {"steps": 0, "transport_quota": 0}, {"k": 3}):
            a = plain.orient(QUERY, **kw).to_dict()
            b = self.atlas.orient(QUERY, **kw).to_dict()
            for d in (a, b):
                d["funnel"].pop("route_ms")
            self.assertEqual(a, b)
            self.assertEqual(set(b["funnel"]), {
                "n_active_units", "n_seeds", "frontier_size", "edges_examined", "dropped_mass_total",
                "selected_total", "selected_direct_seeds", "selected_diffused_bridges", "route_ms"} - {"route_ms"})
        with self.assertRaises(ValueError):
            plain.orient(QUERY, deep=True)

    def test_end_to_end_zero_raw_opens_and_binding(self) -> None:
        corpus = os.path.normcase(str(self.corpus_dir.resolve()))
        with _track_opens() as opened:
            res = self._deep()
        self.assertFalse([p for p in opened if p.startswith(corpus)])
        meta = res.funnel.deep_meta
        self.assertEqual(meta["status"], "ok")
        self.assertEqual((meta["seed_units"], meta["units_loaded"], meta["mode"]), (3, 3, "checkpoint"))
        self.assertEqual(meta["binding_mismatch_units"], [])
        h1 = self._seed_only()
        self.assertEqual(meta["unit_keys_used"], [str(p.unit_id) for p in h1.pointers[:3]])
        self.assertEqual([p.unit_id for p in res.pointers[: self.K - self.Q2]],
                         [p.unit_id for p in h1.pointers[: self.K - self.Q2]])
        self.assertEqual(len(res.pointers), self.K)
        self.assertIsInstance(res.funnel.latent_clue, str)
        d = res.to_dict()
        self.assertIn("deep_meta", d["funnel"])
        json.dumps(d)

    def test_hop2_inserts_new_bridge_pointer(self) -> None:
        h1 = self._seed_only()
        bridge_ids = set(_uids(self.atlas, BRIDGE))
        self.assertTrue(bridge_ids.isdisjoint(p.unit_id for p in h1.pointers))  # precondition: hop-1 misses it
        fake = {"clue": "zebrafish_reconciler", "mode": "checkpoint", "units_used": 3, "units_dropped": 0,
                "unit_keys_used": [], "composed_tokens": 0, "prompt_tokens": 0, "generated_tokens": 3,
                "stop_reason": "newline", "compose_s": 0.0, "decode_s": 0.0, "paced_s": 0.0}
        with mock.patch.object(READER, "emit_hop_clue", return_value=fake) as emit:
            res = self._deep()
        self.assertEqual(emit.call_args.args[1], QUERY)
        hop2 = [p for p, r in zip(res.pointers, res.pointer_roles) if r == "hop2"]
        self.assertTrue(bridge_ids & {p.unit_id for p in hop2})
        self.assertGreaterEqual(res.funnel.hop2_added, 1)
        self.assertEqual(res.funnel.latent_clue, "zebrafish_reconciler")
        self.assertIn("zebrafish_reconciler", res.orientation_text)
        self.assertFalse(res.partial)
        self.assertEqual(len({p.unit_id for p in res.pointers}), len(res.pointers))
        # merge_two_hop is the shared K allocation
        h2 = self.atlas.orient(hop2_query(QUERY, "zebrafish_reconciler"), k=self.K + self.Q2,
                               n_seeds=self.K + self.Q2, steps=0, transport_quota=0, empty_seed_floor=0.0)
        ptrs, roles, _, added = merge_two_hop(h1, h2, k=self.K, hop2_quota=self.Q2)
        self.assertEqual([p.unit_id for p in ptrs], [p.unit_id for p in res.pointers])
        self.assertEqual(added, res.funnel.hop2_added)

    def test_binding_mismatch_and_revocation_fail_closed(self) -> None:
        h1 = self._seed_only()
        with tempfile.TemporaryDirectory() as d:
            store = KvBankStore(d, fingerprint=FP)
            sync_tier1(self.atlas.snapshot, store, READER, sources_text=dict(_sources()), checkpoint_l0=L0,
                       max_length=64)
            a, b = h1.pointers[0], h1.pointers[1]
            # Re-bind seed a's key to b's binding (a foreign/stale object under a's key).
            unit = READER.encode_unit("forged", unit_key=str(a.unit_id), checkpoint_l0=L0, max_length=64)
            entry = store.put(unit, source_id=a.source_id, source_sha256=hashlib.sha256(b"other").hexdigest())
            store.publish(store.head(), upserts={str(a.unit_id): entry})
            store.revoke([b.binding_sha256], reason="test")
            meta = latent_hop_clue(store, READER, h1.pointers[:3], QUERY, max_new_tokens=3)
            self.assertEqual(meta["status"], "partial_memory")
            self.assertEqual(meta["binding_mismatch_units"], [str(a.unit_id)])
            self.assertEqual(meta["revoked_units"], [str(b.unit_id)])
            self.assertEqual(meta["unit_keys_used"], [str(h1.pointers[2].unit_id)])
            atlas = Atlas(self.atlas.snapshot, self.atlas.encoder, kv_store=store, kv_reader=READER)
            res = atlas.orient(QUERY, k=self.K, n_seeds=self.K, empty_seed_floor=0.0, deep=True, hop1_seeds=2,
                               hop2_quota=self.Q2, max_new_tokens=3)
            self.assertTrue(res.partial)
            self.assertEqual(res.funnel.deep_meta["status"], "no_memory")
            self.assertEqual(res.funnel.latent_clue, "")
            self.assertEqual([p.unit_id for p in res.pointers], [p.unit_id for p in h1.pointers])
            with mock.patch.object(store, "read", side_effect=BankRevokedError("raced")):
                self.assertEqual(latent_hop_clue(store, READER, h1.pointers[2:3], QUERY)["status"], "revoked")

    def test_wrong_model_reader_is_refused(self) -> None:
        other = mock.Mock(fingerprint=hashlib.sha256(b"other-model").hexdigest())
        with self.assertRaises(ModelFingerprintMismatch):
            Atlas(self.atlas.snapshot, self.atlas.encoder, kv_store=self.store, kv_reader=other)
        meta = latent_hop_clue(self.store, other, self._seed_only().pointers[:2], QUERY)
        self.assertEqual(meta["status"], "fingerprint_mismatch")
        other.emit_hop_clue.assert_not_called()
        late = Atlas(self.atlas.snapshot, self.atlas.encoder, kv_store=self.store)
        late.kv_reader = other  # attached after construction: refused at the deep call
        with self.assertRaises(ModelFingerprintMismatch):
            late.orient(QUERY, k=self.K, deep=True)

    def _fresh_store(self, d: str) -> KvBankStore:
        store = KvBankStore(d, fingerprint=FP)
        sync_tier1(self.atlas.snapshot, store, READER, sources_text=dict(_sources()), checkpoint_l0=L0, max_length=64)
        return store

    def test_revocation_fences_admission_release_and_hop2(self) -> None:
        seeds = self._seed_only().pointers[:2]
        bindings = [p.binding_sha256 for p in seeds]
        fake = {"clue": "zebrafish_reconciler", "mode": "checkpoint", "units_used": 2, "units_dropped": 0,
                "unit_keys_used": [str(p.unit_id) for p in seeds], "composed_tokens": 0, "prompt_tokens": 0,
                "generated_tokens": 3, "stop_reason": "newline", "compose_s": 0.0, "decode_s": 0.0, "paced_s": 0.0}
        with tempfile.TemporaryDirectory() as d:  # admission: revoked after load, before composition
            store = self._fresh_store(d)
            real_load = store.load

            def load_then_revoke(*a, **kw):
                out = real_load(*a, **kw)
                store.revoke(bindings[:1], reason="race")
                return out

            with mock.patch.object(store, "load", load_then_revoke), \
                    mock.patch.object(store, "read", lambda fn: store._pub.read(lambda pin: fn(BankPin(pin, store)))), \
                    mock.patch.object(READER, "emit_hop_clue") as emit:
                meta = latent_hop_clue(store, READER, seeds, QUERY)
            self.assertEqual(meta["status"], "revoked")
            emit.assert_not_called()
        with tempfile.TemporaryDirectory() as d:  # release: revoked while the clue was decoding
            store = self._fresh_store(d)

            def emit_then_revoke(*a, **kw):
                store.revoke(bindings[1:], reason="race")
                return dict(fake)

            with mock.patch.object(READER, "emit_hop_clue", side_effect=emit_then_revoke):
                meta = latent_hop_clue(store, READER, seeds, QUERY)
            self.assertIn(meta["status"], ("revoked", "tier1_churn"))
            self.assertEqual(meta["clue"], "")
        with tempfile.TemporaryDirectory() as d:  # final: revoked while hop 2 ran
            store = self._fresh_store(d)
            atlas = Atlas(self.atlas.snapshot, self.atlas.encoder, kv_store=store, kv_reader=READER)
            real_encode = atlas.encoder.encode_queries

            def encode(texts):
                if any("\n" in t for t in texts):  # the hop-2 query
                    store.revoke(bindings, reason="race")
                return real_encode(texts)

            with mock.patch.object(READER, "emit_hop_clue", return_value=dict(fake)), \
                    mock.patch.object(atlas.encoder, "encode_queries", side_effect=encode):
                res = atlas.orient(QUERY, k=self.K, n_seeds=self.K, empty_seed_floor=0.0, deep=True,
                                   hop1_seeds=2, hop2_quota=self.Q2, max_new_tokens=3)
            self.assertEqual(res.funnel.deep_meta["status"], "revoked")
            self.assertEqual(res.funnel.latent_clue, "")
            self.assertTrue(res.partial)
            self.assertNotIn("hop2", res.pointer_roles)

    def test_qonly_is_hop1_seeds_zero(self) -> None:
        res = self._deep(hop1_seeds=0)
        meta = res.funnel.deep_meta
        self.assertEqual((meta["status"], meta["mode"], meta["units_loaded"], meta["seed_units"]), ("ok", "qonly", 0, 0))
        self.assertEqual(meta["composed_tokens"], READER.sink_len)

    def test_slot_budget_excluding_all_seeds_refuses_query_only_fallback(self) -> None:
        seed = self._seed_only().pointers[0]
        key = str(seed.unit_id)
        n_slots = int(self.store.head().load([key], device="cpu")[0].n_slots)
        self.assertGreater(n_slots, 0)
        max_composed_tokens = READER.sink_len + n_slots - 1

        with mock.patch.object(READER, "emit_hop_clue", return_value={"clue": "must_not_be_used"}) as emit:
            res = self.atlas.orient(
                QUERY, k=self.K, n_seeds=self.K, empty_seed_floor=0.0, deep=True,
                hop1_seeds=1, hop2_quota=self.Q2, max_new_tokens=3,
                max_composed_tokens=max_composed_tokens,
            )

        emit.assert_not_called()
        meta = res.funnel.deep_meta
        self.assertEqual((meta["status"], meta["units_loaded"], meta["budget_omitted_count"]), ("no_memory", 0, 1))
        self.assertEqual(meta["budget_omitted_units"], [key])
        self.assertEqual(res.funnel.latent_clue, "")
        self.assertNotIn("hop2", res.pointer_roles)
        self.assertIn("budget_omitted=1", res.orientation_text)

    def test_partial_slot_budget_is_reported_with_omitted_seed_count(self) -> None:
        seeds = self._seed_only().pointers[:2]
        keys = [str(pointer.unit_id) for pointer in seeds]
        pin = self.store.head()
        first_slots = int(pin.load([keys[0]], device="cpu")[0].n_slots)
        second_slots = int(pin.load([keys[1]], device="cpu")[0].n_slots)
        self.assertGreater(first_slots, 0)
        self.assertGreater(second_slots, 0)
        max_composed_tokens = READER.sink_len + first_slots
        fake = {
            "clue": "zebrafish_reconciler", "mode": "checkpoint", "units_used": 1,
            "units_dropped": 0, "unit_keys_used": [keys[0]],
            "composed_tokens": max_composed_tokens, "prompt_tokens": 0,
            "generated_tokens": 3, "stop_reason": "newline",
            "compose_s": 0.0, "decode_s": 0.0, "paced_s": 0.0,
        }
        observed_units: list[list[str]] = []

        def record_emit(units, *args, **kwargs):
            observed_units.append([unit.unit_key for unit in units])
            return fake

        with mock.patch.object(READER, "emit_hop_clue", side_effect=record_emit) as emit:
            meta = latent_hop_clue(
                self.store, READER, seeds, QUERY,
                max_composed_tokens=max_composed_tokens,
            )

        self.assertGreater(first_slots + second_slots, first_slots)
        emit.assert_called_once()
        self.assertEqual(observed_units, [[keys[0]]])
        self.assertEqual((meta["status"], meta["units_loaded"], meta["budget_omitted_count"]), ("partial_memory", 1, 1))
        self.assertEqual(meta["budget_omitted_units"], [keys[1]])

        display_meta = {
            **fake, "status": "partial_memory", "missing_units": [],
            "binding_mismatch_units": [], "revoked_units": [],
            "budget_omitted_count": 1,
        }
        with mock.patch("atlas.engine.latent_hop_clue", return_value=display_meta):
            res = self._deep(hop1_seeds=2)
        self.assertTrue(res.partial)
        self.assertIn("LATENT_MEMORY_PARTIAL", res.orientation_text)
        self.assertIn("budget_omitted=1", res.orientation_text)


# --------------------------------------------------------------------------- 7. maintain ordering


class MaintainRevocationTests(unittest.TestCase):
    def test_revocation_precedes_tier0_publication_and_readd_succeeds(self) -> None:
        atlas = _atlas()
        with tempfile.TemporaryDirectory() as d:
            store, _ = _tier1(atlas, Path(d) / "kv", max_length=64)
            atlas.kv_store, atlas.kv_reader = store, READER
            old_pin = store.head()
            old_ptrs = [atlas.snapshot._pointer_at(u) for u in _uids(atlas, BRIDGE)]
            keys = [str(p.unit_id) for p in old_ptrs]
            v0 = atlas.head().version
            seen_at_revoke: list[int] = []
            real_revoke = store.revoke

            def spy(shas, *, reason):
                seen_at_revoke.append(atlas.head().version)
                return real_revoke(shas, reason=reason)

            with mock.patch.object(store, "revoke", spy):
                atlas.maintain(withdraw_sources=[BRIDGE])
            self.assertEqual(seen_at_revoke, [v0])  # Tier 1 revoked while Tier 0 still at v0
            self.assertEqual(atlas.head().version, v0 + 1)
            self.assertEqual(atlas.last_tier1_revocation["revoked_bindings"], len(old_ptrs))
            with self.assertRaises(BankRevokedError):
                old_pin.load(keys)
            self.assertTrue(set(keys).isdisjoint(store.head().unit_ids))

            # Re-adding the same text gets new unit ids -> new bindings -> encodes cleanly.
            atlas.maintain(add_or_edit_sources=[(BRIDGE, CORPUS[BRIDGE].encode("utf-8"))])
            rep = sync_tier1(atlas.snapshot, store, READER, sources_text=dict(_sources()), checkpoint_l0=L0,
                             max_length=64)
            self.assertEqual(rep["encoded"], len(_uids(atlas, BRIDGE)))
            new = [atlas.snapshot._pointer_at(u) for u in _uids(atlas, BRIDGE)]
            meta = latent_hop_clue(store, READER, new, QUERY, max_new_tokens=2)
            self.assertEqual((meta["status"], meta["units_loaded"]), ("ok", len(new)))

    def test_crash_before_tier0_publish_fails_closed(self) -> None:
        atlas = _atlas()
        with tempfile.TemporaryDirectory() as d:
            store, _ = _tier1(atlas, Path(d) / "kv", max_length=64)
            ptrs = [atlas.snapshot._pointer_at(u) for u in _uids(atlas, BRIDGE)]
            # Weight-free path: Atlas only knows kv_dir; maintain reopens the bank from HEAD.
            a2 = Atlas(atlas.snapshot, atlas.encoder, kv_dir=Path(d) / "kv")
            v0 = a2.head().version
            with mock.patch.object(a2._publication, "publish", side_effect=RuntimeError("crash")):
                with self.assertRaises(RuntimeError):
                    a2.maintain(withdraw_sources=[BRIDGE])
            self.assertEqual(a2.head().version, v0)  # Tier 0 never moved...
            self.assertTrue(set(_uids(a2, BRIDGE)))
            self.assertTrue({p.binding_sha256 for p in ptrs} <= store.revoked())  # ...but Tier 1 is revoked
            meta = latent_hop_clue(KvBankStore.open_existing(Path(d) / "kv"), READER, ptrs, QUERY)
            self.assertEqual(meta["status"], "no_memory")


# --------------------------------------------------------------------------- 8. CLI


class CliTests(unittest.TestCase):
    def _run(self, argv):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(cli.main(argv), 0)
        return json.loads(buf.getvalue())

    def test_build_orient_maintain_info(self) -> None:
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(cli, "_make_kv_reader", return_value=READER), \
                mock.patch.object(cli, "_close_kv_reader"):
            corpus, atl = Path(d) / "corpus", Path(d) / "atl"
            for sid, text in CORPUS.items():
                (corpus / sid).parent.mkdir(parents=True, exist_ok=True)
                (corpus / sid).write_text(text, encoding="utf-8")
            built = self._run(["build", str(corpus), "--out", str(atl), "--deep", "--kv-model", "fake"])
            self.assertEqual(built["tier1"]["encoded"], built["active_units"])
            kv = Path(d) / "atl.kv"
            self.assertTrue((kv / "HEAD").exists())

            res = self._run(["orient", str(atl), QUERY, "--deep", "--kv-model", "fake", "--json", "--k", "8"])
            self.assertIn("latent_clue", res["funnel"])
            self.assertEqual(res["funnel"]["deep_meta"]["units_loaded"], 6)
            plain = self._run(["orient", str(atl), QUERY, "--json"])
            self.assertNotIn("deep_meta", plain["funnel"])

            old_pin = KvBankStore.open_existing(kv).head()
            gw = [k for k, e in old_pin.manifest.units.items() if e.source_id == "billing/gateway.py"]
            (corpus / "billing/gateway.py").write_text(CORPUS["billing/gateway.py"] + "# edited\n", encoding="utf-8")
            with mock.patch.object(cli, "_make_kv_reader", side_effect=AssertionError("no model in maintain")):
                rep = self._run(["maintain", str(atl), "--sync", str(corpus)])
            self.assertNotIn("tier1", rep)  # plain maintain keeps its JSON shape...
            with self.assertRaises(BankRevokedError):  # ...but revocation is automatic
                old_pin.load(gw)
            (corpus / "ops/alerts.py").write_text(CORPUS["ops/alerts.py"] + "# edited\n", encoding="utf-8")
            rep = self._run(["maintain", str(atl), "--sync", str(corpus), "--kv-dir", str(kv)])
            self.assertEqual(rep["tier1"]["revocation"]["revoked_bindings"],
                             sum(e.source_id == "ops/alerts.py" for e in old_pin.manifest.units.values()))
            self.assertNotIn("sync", rep["tier1"])
            gw += [k for k, e in old_pin.manifest.units.items() if e.source_id == "ops/alerts.py"]

            info = self._run(["info", str(atl), "--deep"])
            self.assertTrue(info["tier1"]["present"])
            self.assertEqual(info["tier1"]["revoked_bindings"], len(gw))
            self.assertNotIn("tier1", self._run(["info", str(atl)]))

            synced = self._run(["maintain", str(atl), "--kv-model", "fake"])
            self.assertEqual(synced["tier1"]["sync"]["missing_text"], len(gw))  # new units need source text
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                cli.main(["orient", str(atl), QUERY, "--deep"])

    def test_custom_bank_is_remembered_and_in_place_rebuild_revokes_first(self) -> None:
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(cli, "_make_kv_reader", return_value=READER), \
                mock.patch.object(cli, "_close_kv_reader"):
            corpus, atl, kv = Path(d) / "corpus", Path(d) / "atl", Path(d) / "banks" / "custom"
            for sid, text in CORPUS.items():
                (corpus / sid).parent.mkdir(parents=True, exist_ok=True)
                (corpus / sid).write_text(text, encoding="utf-8")
            self._run(["build", str(corpus), "--out", str(atl), "--kv-model", "fake", "--kv-dir", str(kv)])
            self.assertFalse((Path(d) / "atl.kv").exists())
            old_pin = KvBankStore.open_existing(kv).head()
            wx = [k for k, e in old_pin.manifest.units.items() if e.source_id == "misc/weather.txt"]
            (corpus / "misc/weather.txt").unlink()
            self._run(["maintain", str(atl), "--sync", str(corpus)])  # no --kv-dir: linked bank used
            with self.assertRaises(BankRevokedError):
                old_pin.load(wx)
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                cli.main(["maintain", str(atl), "--kv-dir", str(Path(d) / "elsewhere")])

            # In-place rebuild without Tier-1 flags: replaced bindings are revoked inside save()
            # under the Tier-0 writer lock before the manifest swap commits.
            pin2 = KvBankStore.open_existing(kv).head()
            rf = [k for k, e in pin2.manifest.units.items() if e.source_id == "misc/recipes.txt"]
            (corpus / "misc/recipes.txt").write_text("Entirely different recipe text. " * 8, encoding="utf-8")
            order: list[str] = []
            real_save, real_revoke = Atlas.save, cli.revoke_tier1

            def _tracked_save(s, p, **kw):
                order.append("save_enter")
                out = real_save(s, p, **kw)
                order.append("save_exit")
                return out

            with mock.patch.object(Atlas, "save", _tracked_save), \
                    mock.patch.object(cli, "revoke_tier1",
                                      lambda *a, **kw: (order.append("revoke"), real_revoke(*a, **kw))[1]):
                built = self._run(["build", str(corpus), "--out", str(atl)])
            self.assertEqual(order, ["save_enter", "revoke", "save_exit"])
            self.assertNotIn("tier1", built)
            with self.assertRaises(BankRevokedError):
                pin2.load(rf)
            unchanged = [k for k, e in pin2.manifest.units.items() if e.source_id == "billing/gateway.py"]
            self.assertTrue(unchanged)
            pin2.load(unchanged[:1])  # untouched content keeps its binding


# --------------------------------------------------------------------------- 9. gate4b panel


class _NullGuard:
    def admit(self):
        return None

    def stop(self, *, raise_on_trip=False):
        return None

    def pace(self, **_kw):
        return None

    def checkpoint(self, label="", *, force_poll=False):
        return None

    def burst_summary(self):
        return {"peak_temp_c": 40.0, "mean_power_w": 1.0, "est_gpu_joules": 2.0, "peak_vram_mib": 0.0,
                "cooldown_pauses": 0}


def _write_tasks_dir(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    files = {sid: {"text": text} for sid, text in CORPUS.items()}
    (root / "snapshot.json").write_text(json.dumps({"files": files}), encoding="utf-8")
    hashes = {sid: hashlib.sha256(t.encode("utf-8")).hexdigest() for sid, t in CORPUS.items()}
    (root / "MANIFEST.json").write_text(json.dumps({"file_sha256": hashes}), encoding="utf-8")
    tasks = [
        {"id": "t0", "split": "dev", "question": QUERY, "evidence_docs": ["billing/gateway.py", BRIDGE],
         "lexical_miss_docs": [BRIDGE]},
        {"id": "t1", "split": "dev", "question": "How are payment refunds issued?", "evidence_docs": ["billing/refunds.py"],
         "lexical_miss_docs": []},
        {"id": "t2", "split": "dev", "question": "When does the on-call get paged?", "evidence_docs": ["ops/alerts.py"],
         "lexical_miss_docs": []},
        {"id": "t3", "split": "train", "question": "What do astronomers track?", "evidence_docs": ["misc/astronomy.txt"],
         "lexical_miss_docs": []},
    ]
    (root / "tasks.jsonl").write_text("\n".join(json.dumps(t) for t in tasks) + "\n", encoding="utf-8")
    return root


class Gate4bPanelTests(unittest.TestCase):
    def test_help_and_parser(self) -> None:
        with contextlib.redirect_stdout(io.StringIO()) as out, self.assertRaises(SystemExit) as cm:
            g4b.build_parser().parse_args(["--help"])
        self.assertEqual(cm.exception.code, 0)
        self.assertIn("--hop1-seeds", out.getvalue())
        a = g4b.build_parser().parse_args([])
        self.assertEqual((a.model, a.l0, a.max_length, a.open_budget, a.hop1_seeds, a.q2, a.split),
                         ("qwen3_4b", 2, 320, 10, 6, 3, "dev"))
        self.assertEqual(len(g4b.ARMS), 11)
        self.assertIn("iter_hybrid_reseed", g4b.CPU_ARMS)
        self.assertIn("atlas_real_graph", g4b.CPU_ARMS)
        self.assertIn("raw_text_2hop", g4b.GPU_ARMS)
        self.assertEqual(set(g4b.CONTROLS) | {g4b.TARGET}, set(g4b.ARMS))
        self.assertNotIn(g4b.TARGET, g4b.CONTROLS)

    def test_helpers(self) -> None:
        atlas = _atlas()
        state = atlas.head().payload
        pool = [state.pointers[int(u)] for u in state.active_ids]
        seeds = pool[:2]
        excl = {p.source_id for p in seeds}
        s1 = g4b.swap_pointers(seeds, pool, exclude_sources=excl, seed=5)
        self.assertEqual(s1, g4b.swap_pointers(seeds, pool, exclude_sources=excl, seed=5))
        self.assertTrue(all(p.source_id not in excl for p in s1))
        self.assertEqual(len({p.unit_id for p in s1}), 2)
        # Slot-count matching: exact matches are preferred, in seed order.
        slots = {p.unit_id: 10 for p in pool}
        slots[seeds[0].unit_id], slots[seeds[1].unit_id] = 7, 3
        target = [p for p in pool if p.source_id not in excl]
        slots[target[-1].unit_id], slots[target[-2].unit_id] = 7, 3
        s2 = g4b.swap_pointers(seeds, pool, exclude_sources=excl, seed=5, slots=slots)
        self.assertEqual([slots[p.unit_id] for p in s2], [7, 3])
        reader_slots = g4b.unit_slot_count(READER, "abc", 96)
        self.assertEqual(reader_slots, len("- abc\n".encode("utf-8")))
        clue = g4b.signature_clue(state, seeds, QUERY)
        self.assertTrue(clue)
        self.assertTrue(set(clue.split()).isdisjoint(set(QUERY.lower().split())))
        out = g4b.task_outcome(["a", "a", "c"], {"evidence_docs": ["a", "b"], "lexical_miss_docs": ["b"]})
        self.assertEqual((out["recall"], out["complete"], out["lm"], out["lm_recall"]), (0.5, False, True, 0.0))
        self.assertEqual(g4b._vram_preflight(READER, 2048), {"device": "cpu", "checked": False})
        with tempfile.TemporaryDirectory() as d:
            p = pool[0]
            path = Path(d) / "f"
            raw = CORPUS[p.source_id].encode("utf-8")
            path.write_bytes(raw[:p.byte_start] + b"#" * (p.byte_end - p.byte_start) + raw[p.byte_end:])
            ledger = OpenLedger({p.source_id: path}, max_calls=3, max_bytes=1 << 16)
            docs, snips = g4b.open_pointers(ledger, [p, p], limit=3, seen=set())
            self.assertEqual((docs, snips, ledger.calls, ledger.rejected), ([], [], 1, 1))  # tampered + dedup

    def test_validation_before_any_gpu(self) -> None:
        with self.assertRaises(ValueError):
            g4b.run_panel(arms=["nope"])
        with self.assertRaises(ValueError):
            g4b.run_panel(open_budget=4, q2=4)
        with self.assertRaises(ValueError):  # H > K - Q2 would let latent memory see unopened seeds
            g4b.run_panel(open_budget=10, q2=3, hop1_seeds=8)
        with mock.patch("torch.cuda.is_available", return_value=False), self.assertRaises(RuntimeError):
            g4b.run_panel(arms=["atlas_latent_2hop"])

    def test_full_panel_dry_run_on_cpu(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            tasks_dir = _write_tasks_dir(Path(d) / "tasks_code")
            kw = dict(split="dev", encoder="hash", dim=64, tasks_dir=tasks_dir, kv_dir=Path(d) / "kv",
                      max_length=96, open_budget=4, q2=2, hop1_seeds=2, max_new_tokens=4, cooldown_s=0.0,
                      reader_factory=_build_reader, guard_factory=_NullGuard)
            res = g4b.run_panel(**kw)
            self.assertEqual(res["n_tasks"], 3)
            self.assertEqual(set(res["results"]), set(g4b.ARMS))
            for arm, r in res["results"].items():
                self.assertLessEqual(r["max_opens_per_task"], 4, arm)
                self.assertEqual(r["open_rejections"], 0, arm)
            self.assertEqual(set(res["paired_vs_atlas_latent_2hop"]), set(g4b.CONTROLS))
            st = res["paired_vs_atlas_latent_2hop"]["atlas_seed_only"]
            self.assertEqual((st["n"], st["lexmiss_n"]), (3, 1))
            self.assertIn("mcnemar_complete", st)
            lat = res["results"]["atlas_latent_2hop"]
            self.assertEqual(lat["hop1_prefix_match"], 3)
            self.assertEqual(lat["latent"]["mode_counts"], {"checkpoint": 3})
            self.assertEqual(res["results"]["atlas_qonly_2hop"]["latent"]["mode_counts"], {"qonly": 3})
            sw = res["results"]["atlas_latent_2hop_swapped"]
            self.assertEqual(sw["latent"]["status_counts"], {"ok": 3})
            self.assertIn("mean_swap_slot_delta", sw)
            t1 = res["tier1"]
            self.assertEqual(t1["active_units_bound"], res["n_atlas_units"])
            self.assertEqual(t1["encoded_this_run"], res["n_atlas_units"])
            self.assertEqual(t1["policy"], {"checkpoint_l0": 2, "max_length": 96, "sink_prefix": CHAT_SINK_PREFIX})
            self.assertTrue(res["launch_gates"]["chat_token_parity"]["passed"])
            self.assertEqual(res["launch_gates"]["vram_sdpa"]["checked"], False)
            self.assertIn("iter_hybrid_reseed", res["paired_vs_atlas_latent_2hop"])
            self.assertIn("blind_bm25", res["paired_vs_atlas_latent_2hop"])
            self.assertEqual(sum(b["burst"].startswith("atlas_latent_2hop_t") for b in res["bursts"]), 1)
            out = Path(d) / "receipt.json"
            self.assertLess(g4b._write_receipt(res, out), g4b.RECEIPT_LIMIT)
            json.loads(out.read_text(encoding="utf-8"))
            # The bank is built once and reused.
            again = g4b.run_panel(**{**kw, "arms": ["atlas_seed_only", "atlas_latent_2hop"], "max_tasks": 1})
            self.assertEqual((again["tier1"]["encoded_this_run"], again["n_tasks"]), (0, 1))
            self.assertEqual(set(again["paired_vs_atlas_latent_2hop"]), {"atlas_seed_only"})
            # A reused bank must match the run's encoding policy.
            with self.assertRaises(BankIntegrityError):
                g4b.run_panel(**{**kw, "arms": ["atlas_latent_2hop"], "max_tasks": 1, "max_length": 64})
            # Query-only alone never builds the bank.
            qonly = g4b.run_panel(**{**kw, "arms": ["atlas_qonly_2hop"], "max_tasks": 1, "kv_dir": Path(d) / "kv2"})
            self.assertEqual((qonly["tier1"]["synced"], qonly["tier1"]["units"]), (False, 0))
            self.assertEqual(qonly["results"]["atlas_qonly_2hop"]["latent"]["mode_counts"], {"qonly": 1})


# --------------------------------------------------------------------------- 10. signature two-hop


class SigTwoHopTests(unittest.TestCase):
    K, Q2 = 4, 2

    def _sig(self, atlas: Atlas, **kw):
        args = dict(k=self.K, n_seeds=self.K, empty_seed_floor=0.0, sig_2hop=True, hop1_seeds=2, hop2_quota=self.Q2)
        args.update(kw)
        return atlas.orient(QUERY, **args)

    def test_discovers_zero_overlap_bridge_in_one_pinned_read(self) -> None:
        atlas = _atlas()  # Tier-0 only: no kv_store / kv_reader, no LLM anywhere
        bridge_ids = set(_uids(atlas, BRIDGE))
        self.assertTrue(set(tokenize_generic(CORPUS[BRIDGE])).isdisjoint(tokenize_generic(QUERY)))
        h1 = atlas.orient(QUERY, k=self.K, n_seeds=self.K, steps=0, transport_quota=0, empty_seed_floor=0.0)
        self.assertTrue(bridge_ids.isdisjoint(p.unit_id for p in h1.pointers))  # precondition: hop-1 misses it
        real_read = atlas._publication.read
        with mock.patch.object(atlas._publication, "read", side_effect=real_read) as read, _track_opens() as opened:
            res = self._sig(atlas)
        self.assertEqual(read.call_count, 1)
        self.assertEqual(opened, [])
        clue = signature_clue(atlas.head().payload, h1.pointers[:2], QUERY, n_terms=12)
        self.assertIn("zebrafish_reconciler", clue.split())
        self.assertTrue(set(clue.split()).isdisjoint(tokenize_generic(QUERY)))
        self.assertEqual(res.funnel.latent_clue, clue)
        self.assertIsNone(res.funnel.deep_meta)
        hop2 = {p.unit_id for p, r in zip(res.pointers, res.pointer_roles) if r == "hop2"}
        self.assertTrue(bridge_ids & hop2)
        self.assertEqual(res.funnel.hop2_added, len(hop2))
        self.assertEqual([p.unit_id for p in res.pointers[: self.K - self.Q2]],
                         [p.unit_id for p in h1.pointers[: self.K - self.Q2]])
        self.assertIn("Signature 2-hop", res.orientation_text)
        self.assertFalse(res.partial)
        h2 = atlas.orient(hop2_query(QUERY, clue), k=self.K + self.Q2, n_seeds=self.K + self.Q2, steps=0,
                          transport_quota=0, empty_seed_floor=0.0)
        ptrs, _, _, added = merge_two_hop(h1, h2, k=self.K, hop2_quota=self.Q2)
        self.assertEqual([p.unit_id for p in ptrs], [p.unit_id for p in res.pointers])
        self.assertEqual(added, res.funnel.hop2_added)
        d = res.to_dict()
        self.assertEqual((d["funnel"]["latent_clue"], "deep_meta" in d["funnel"]), (clue, False))
        self.assertEqual(self._sig(atlas).to_dict()["pointers"], d["pointers"])  # deterministic

    def test_no_clue_is_hop1_only_and_validation_fails_closed(self) -> None:
        atlas = _atlas()
        h1 = atlas.orient(QUERY, k=self.K, n_seeds=self.K, steps=0, transport_quota=0, empty_seed_floor=0.0)
        for kw in ({"sig_terms": 0}, {"hop1_seeds": 0}):
            res = self._sig(atlas, **kw)
            self.assertEqual((res.funnel.latent_clue, res.funnel.hop2_added), ("", 0))
            self.assertEqual([p.unit_id for p in res.pointers], [p.unit_id for p in h1.pointers])
            self.assertIn("SIG_2HOP_NO_CLUE", res.orientation_text)
        for kw in ({"deep": True}, {"sig_terms": -1}, {"hop1_seeds": -1}, {"hop2_quota": self.K + 1},
                   {"hop2_quota": -1}):
            with self.assertRaises(ValueError, msg=kw):
                self._sig(atlas, **kw)

    def _ev(self, atlas: Atlas, **kw):
        args = dict(k=self.K, n_seeds=self.K, empty_seed_floor=0.0, evidence_set=True, sig_2hop=True, hop1_seeds=2)
        args.update(kw)
        return atlas.orient(QUERY, **args)

    @staticmethod
    @contextlib.contextmanager
    def _hop2_encodes(atlas: Atlas, on_hop2=None):
        """Record the hop-2 encode texts (they carry the `query\\nclue` newline); optional mid-call hook."""
        seen: list[str] = []
        real = atlas.encoder.encode_queries

        def enc(texts):
            for t in texts:
                if "\n" in t:
                    seen.append(t)
                    if on_hop2 is not None:
                        on_hop2(len(seen))
            return real(texts)

        with mock.patch.object(atlas.encoder, "encode_queries", side_effect=enc):
            yield seen

    def test_evidence_set_sig_2hop_is_a_bounded_supplemental_pass(self) -> None:
        atlas = _atlas()
        plain = atlas.orient(QUERY, k=self.K, n_seeds=self.K, empty_seed_floor=0.0, evidence_set=True)
        real_read = atlas._publication.read
        with mock.patch.object(atlas._publication, "read", side_effect=real_read) as read, _track_opens() as opened, \
                self._hop2_encodes(atlas) as hop2_texts:
            res = self._ev(atlas)
        self.assertEqual((read.call_count, opened), (1, []))  # one pin, zero raw file opens
        roles = dict(zip((p.unit_id for p in res.pointers), res.pointer_roles))
        hop1 = [p for p in res.pointers if roles[p.unit_id] != "hop2"]
        hop2 = [u for u, r in roles.items() if r == "hop2"]
        # facet slot + the single residual spare first; hop-2 fills at most min(hop2_quota, k - 1, spare) slots
        self.assertEqual((len(res.pointers), len(hop1), len(hop2), res.funnel.hop2_added), (self.K, 2, 2, 2))
        self.assertEqual(res.pointer_roles[-len(hop2):], ("hop2",) * len(hop2))
        self.assertEqual(len({p.sha256 for p in res.pointers}), len(res.pointers))  # exact-sha collapsed
        # the clue is the snapshot signature of the selected hop-1 units; ONE hop-2 encode on query\nclue
        clue = signature_clue(atlas.head().payload, hop1, QUERY, n_terms=12)
        self.assertTrue(clue)
        self.assertEqual(res.funnel.latent_clue, clue)
        self.assertEqual(hop2_texts, [hop2_query(QUERY, clue)])
        self.assertIsNone(res.funnel.deep_meta)
        # requested-facet scores never change: hop-1 picks score exactly as in the plain evidence set
        plain_score = {p.unit_id: s for p, s in zip(plain.pointers, plain.pointer_scores)}
        for p, s in zip(res.pointers, res.pointer_scores):
            if roles[p.unit_id] != "hop2" and p.unit_id in plain_score:
                self.assertEqual(s, plain_score[p.unit_id])
        self.assertIn("Signature 2-hop", res.orientation_text)
        self.assertFalse(res.partial)
        self.assertEqual(self._ev(atlas).to_dict()["pointers"], res.to_dict()["pointers"])  # deterministic
        big = self._ev(atlas, hop2_quota=10)  # quota above k is clamped to the spare slots, never an error
        self.assertEqual([p.unit_id for p in big.pointers], [p.unit_id for p in res.pointers])

    def test_evidence_set_sig_2hop_small_k_and_no_budget_skip_the_encode(self) -> None:
        atlas = _atlas()
        for k in (1, 2):  # default hop2_quota=3 > k: no ValueError; facet (+ residual) fill every slot
            with self._hop2_encodes(atlas) as texts, _track_opens() as opened:
                res = atlas.orient(QUERY, k=k, n_seeds=k, empty_seed_floor=0.0, evidence_set=True, sig_2hop=True)
            self.assertEqual((texts, opened), ([], []), k)
            self.assertEqual(len(res.pointers), k)
            self.assertNotIn("hop2", res.pointer_roles)
            self.assertIsNone(res.funnel.latent_clue)
        for kw in ({"hop2_quota": 0}, {"hop1_seeds": 0}, {"sig_terms": 0}):  # nothing to look up: no encode
            with self._hop2_encodes(atlas) as texts:
                res = self._ev(atlas, **kw)
            self.assertEqual(texts, [], kw)
            self.assertNotIn("hop2", res.pointer_roles)
        for kw in ({"deep": True}, {"hop2_quota": -1}, {"hop1_seeds": -1}, {"sig_terms": -1}):
            with self.assertRaises(ValueError, msg=kw):
                self._ev(atlas, **kw)

    def test_evidence_set_sig_2hop_retry_recomputes_clue_after_seed_withdrawal(self) -> None:
        atlas = _atlas()
        first = self._ev(atlas)
        seed_src = "billing/invoices.py"
        seeds = [p.source_id for p, r in zip(first.pointers, first.pointer_roles) if r != "hop2"]
        self.assertIn(seed_src, seeds)  # precondition: a hop-1 clue seed on the first pin
        target = next(p.source_id for p, r in zip(first.pointers, first.pointer_roles) if r == "hop2")
        reads: list = []
        real_read = atlas._publication.read

        def read(cb):
            out = real_read(cb)
            reads.append(out)
            return out

        def withdraw(n: int) -> None:  # mid-call, after the first pin's clue was computed and encoded
            if n == 1:
                atlas.maintain(withdraw_sources=[seed_src])

        with mock.patch.object(atlas._publication, "read", side_effect=read), _track_opens() as opened, \
                self._hop2_encodes(atlas, withdraw) as hop2_texts:
            res = self._ev(atlas)
        self.assertEqual(opened, [])
        (r,) = reads
        self.assertEqual((r.attempts, r.partial), (2, False))  # the stale pin was discarded and recomputed
        self.assertFalse(res.partial)
        self.assertEqual((res.epoch_id, res.data_version), (atlas.snapshot.epoch_id, atlas.snapshot.data_version))
        srcs = [p.source_id for p in res.pointers]
        self.assertNotIn(seed_src, srcs)
        self.assertIn(target, atlas.snapshot.source_to_units)  # the hop-2 target stayed live...
        self.assertIn(target, srcs)  # ...and is still surfaced
        # the clue was recomputed from the NEW pin's seeds, not reused from the first attempt
        fresh = self._ev(atlas)
        self.assertEqual(res.to_dict()["pointers"], fresh.to_dict()["pointers"])
        self.assertEqual(res.funnel.latent_clue, fresh.funnel.latent_clue)
        self.assertNotEqual(res.funnel.latent_clue, first.funnel.latent_clue)
        self.assertEqual(hop2_texts, [hop2_query(QUERY, first.funnel.latent_clue),
                                      hop2_query(QUERY, res.funnel.latent_clue)])

    def test_cli_sig_2hop_flag(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            corpus, atl = Path(d) / "corpus", Path(d) / "atl"
            for sid, text in CORPUS.items():
                (corpus / sid).parent.mkdir(parents=True, exist_ok=True)
                (corpus / sid).write_text(text, encoding="utf-8")
            CliTests._run(self, ["build", str(corpus), "--out", str(atl)])
            res = CliTests._run(self, ["orient", str(atl), QUERY, "--sig-2hop", "--json", "--k", "6"])
            self.assertIn("latent_clue", res["funnel"])
            self.assertIn("hop2_added", res["funnel"])
            self.assertNotIn("deep_meta", res["funnel"])
            small = CliTests._run(self, ["orient", str(atl), QUERY, "--sig-2hop", "--json", "--k", "1"])
            self.assertLessEqual(len(small["pointers"]), 1)
            plain = CliTests._run(self, ["orient", str(atl), QUERY, "--json"])
            self.assertNotIn("latent_clue", plain["funnel"])
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                cli.main(["orient", str(atl), QUERY, "--sig-2hop", "--deep", "--kv-model", "fake"])


class FrozenPostingsCapTests(unittest.TestCase):
    def test_oversized_posting_rejected_in_o1_without_materializing(self) -> None:
        from dataclasses import replace
        from types import SimpleNamespace

        state = engine_mod._capture_engine_pin(_atlas().snapshot)
        hot = {i: 1.0 for i in range(10_000)}
        fake = SimpleNamespace(postings={"hot": hot, "rare": {1: 0.5}})
        fp = engine_mod._FrozenPostings(fake, frozenset(range(10_000)))
        self.assertEqual((fp.posting_len("hot"), fp.posting_len("rare"), fp.posting_len("absent")), (10_000, 1, 0))
        capped = replace(state, postings=fp, posting_df_cap=64, idf_epoch={"hot": 5.0, "rare": 3.0})
        with mock.patch.object(engine_mod._FrozenPostings, "__getitem__",
                               side_effect=AssertionError("posting materialized")) as getitem:
            sig = capped.compute_sparse_sig(["hot", "rare", "absent", "hot"])
        getitem.assert_not_called()  # cap check never builds the 10,000-entry tuple
        self.assertEqual(sig, {"rare": 1.0})
        plain = replace(capped, postings={"hot": tuple(hot.items()), "rare": ((1, 0.5),)})  # custom-dict fallback
        self.assertEqual(plain.compute_sparse_sig(["hot", "rare"]), {"rare": 1.0})

    def test_orient_materializes_each_accepted_posting_once(self) -> None:
        atlas = _atlas()
        terms: list[str] = []
        real = engine_mod._FrozenPostings.__getitem__

        def spy(self, term):
            terms.append(term)
            return real(self, term)

        with mock.patch.object(engine_mod._FrozenPostings, "__getitem__", spy):
            res = atlas.orient(QUERY, k=4, n_seeds=4, steps=0, transport_quota=0, empty_seed_floor=0.0)
        self.assertTrue(res.pointers)
        self.assertTrue(terms)  # sparse matching ran
        self.assertEqual(len(terms), len(set(terms)))  # no posting materialized twice


# --------------------------------------------------------------------------- 11. reader refresh


class RefreshTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name) / "atl"
        self.writer = _atlas()
        self.writer.save(self.dir)
        self.enc = self.writer.encoder

    def tearDown(self) -> None:
        gc.collect()
        self.tmp.cleanup()

    def test_adopts_newer_generation_then_noops(self) -> None:
        reader = Atlas.load(self.dir, self.enc)
        self.assertFalse(reader.refresh(self.dir))  # same version: no-op
        reader.orient(QUERY, session_id="s")
        self.writer.maintain(withdraw_sources=["misc/weather.txt"])
        self.writer.save(self.dir)
        self.assertTrue(reader.refresh(self.dir))
        head = reader.head()
        self.assertEqual((head.version, head.payload.data_version), (1, self.writer.snapshot.data_version))
        self.assertNotIn("misc/weather.txt", {p.source_id for p in head.payload.pointers.values()})
        self.assertEqual(reader._sessions, {})
        self.assertEqual(reader.orient(QUERY).to_dict()["pointers"], self.writer.orient(QUERY).to_dict()["pointers"])
        with mock.patch.object(AtlasSnapshot, "load", side_effect=AssertionError("reloaded arrays")):
            self.assertFalse(reader.refresh(self.dir))
        reader.maintain(withdraw_sources=["misc/astronomy.txt"])  # adopted lineage keeps saving
        reader.save(self.dir)

    def test_refresh_reuses_load_mmap_mode(self) -> None:
        real_load = AtlasSnapshot.load
        for mmap_mode in (True, False):
            reader = Atlas.load(self.dir, self.enc, mmap=mmap_mode)
            self.writer.maintain(rotate_epoch=True)  # strictly newer generation on disk
            self.writer.save(self.dir)
            with mock.patch.object(AtlasSnapshot, "load", side_effect=real_load) as spy:
                self.assertTrue(reader.refresh(self.dir))
            spy.assert_called_once()
            self.assertIs(spy.call_args.kwargs.get("mmap"), mmap_mode)
            self.assertEqual(reader.head().payload.epoch_id, self.writer.snapshot.epoch_id)
            del reader
            gc.collect()  # drop mmapped handles before the next save (Windows)

    def test_rejects_encoder_mismatch_and_regression(self) -> None:
        enc8 = HashingEncoder(dim=64, seed=8)
        with self.assertRaisesRegex(ValueError, "encoder_id"):
            Atlas.load(self.dir, enc8)
        other_dir = Path(self.tmp.name) / "other_enc"
        AtlasSnapshot.build_from_sources(_sources(), enc8).save(other_dir)
        other = Atlas.load(other_dir, enc8)
        with self.assertRaisesRegex(ValueError, "encoder_id"):
            other.refresh(self.dir)
        old_dir = Path(self.tmp.name) / "old"
        _atlas().save(old_dir)  # e1.v1
        reader = Atlas.load(self.dir, self.enc)
        self.writer.maintain(withdraw_sources=["misc/weather.txt"])
        self.writer.save(self.dir)
        self.assertTrue(reader.refresh(self.dir))
        head, state = reader.head(), reader.snapshot.__dict__
        with self.assertRaisesRegex(ValueError, "older"):
            reader.refresh(old_dir)
        self.assertIs(reader.head(), head)
        self.assertIs(reader.snapshot.__dict__, state)

    def test_multi_epoch_jump_fails_closed_and_rolls_back(self) -> None:
        reader = Atlas.load(self.dir, self.enc)
        for _ in range(2):
            self.writer.maintain(rotate_epoch=True)
        self.writer.save(self.dir)
        head, state = reader.head(), reader.snapshot.__dict__
        with self.assertRaisesRegex(ValueError, "non-successor"):
            reader.refresh(self.dir)  # Publication admits only epoch +0/+1 successors
        self.assertIs(reader.head(), head)
        self.assertIs(reader.snapshot.__dict__, state)  # rolled back to the exact prior state
        self.assertEqual(reader.snapshot.epoch_id, head.payload.epoch_id)

    def test_inplace_rebuild_reusing_version_refreshes_and_blocks_stale_sync(self) -> None:
        reader = Atlas.load(self.dir, self.enc)
        old_res = reader.orient(QUERY, session_id="s")
        old_pv = reader.head().version
        rebuilt = _atlas()  # fresh build: same (e1, v1, encoder_id), brand-new arrays_dir lineage
        rebuilt.save(self.dir)
        self.assertTrue(reader.refresh(self.dir))
        self.assertEqual(reader._sessions, {})
        # A late finalization from the superseded pin must not pollute the refreshed session state.
        reader._finalize_result(old_res, session_id="s", pin_version=old_pv)
        self.assertEqual(reader._sessions, {})
        with tempfile.TemporaryDirectory() as kd:
            store = KvBankStore(Path(kd) / "kv", fingerprint=FP)
            stale_rep = sync_tier1(self.writer.snapshot, store, READER, sources_text=dict(_sources()),
                                   checkpoint_l0=L0, max_length=64, tier0_dir=self.dir)
            self.assertEqual((stale_rep["tier0_changed"], stale_rep["published"], stale_rep["encoded"]),
                             (True, False, 0))
            self.assertFalse((Path(kd) / "kv" / "policy.json").exists())  # aborted before policy bind
            # An in-flight same-version refresh on the SAME Atlas mid-sync must also abort commit.
            live_reader = Atlas.load(self.dir, self.enc)
            fired: list[str] = []

            def mid_rebuild_refresh(label: str) -> None:
                if not fired:
                    fired.append(label)
                    _atlas().save(self.dir)
                    self.assertTrue(live_reader.refresh(self.dir))

            gen0 = store.head().generation
            inflight = sync_tier1(live_reader.snapshot, store, READER, sources_text=dict(_sources()),
                                  checkpoint_l0=L0, max_length=64, max_units=1, pace_fn=mid_rebuild_refresh,
                                  tier0_dir=self.dir)
            self.assertTrue(fired)
            self.assertEqual((inflight["tier0_changed"], inflight["published"]), (True, False))
            self.assertEqual(store.head().generation, gen0)


# --------------------------------------------------------------------------- 12. disk Tier-0 fence


class SyncTier1DiskFenceTests(unittest.TestCase):
    def test_newer_disk_manifest_aborts_revoke_and_publish(self) -> None:
        atlas = _atlas()
        with tempfile.TemporaryDirectory() as d:
            atl = Path(d) / "atl"
            atlas.save(atl)
            store = KvBankStore(Path(d) / "kv", fingerprint=FP)
            kw = dict(sources_text=dict(_sources()), checkpoint_l0=L0, max_length=64, max_units=2, tier0_dir=atl)
            fired: list[str] = []

            def pace(label: str) -> None:
                if not fired:  # another process publishes a newer Tier-0 generation mid-sync
                    fired.append(label)
                    other = Atlas.load(atl, atlas.encoder)
                    other.maintain(withdraw_sources=["misc/weather.txt"])
                    other.save(atl)

            gen0 = store.head().generation
            rep = sync_tier1(atlas.snapshot, store, READER, pace_fn=pace, **kw)
            self.assertTrue(fired)
            self.assertEqual((rep["tier0_changed"], rep["published"]), (True, False))
            self.assertEqual(store.head().generation, gen0)
            self.assertEqual(store.revoked(), frozenset())
            missing = sync_tier1(atlas.snapshot, store, READER, **{**kw, "tier0_dir": Path(d) / "absent"})
            self.assertEqual((missing["tier0_changed"], missing["published"]), (True, False))
            fresh = Atlas.load(atl, atlas.encoder)
            ok = sync_tier1(fresh.snapshot, store, READER, **kw)  # matching disk view publishes
            self.assertEqual((ok["tier0_changed"], ok["published"], ok["encoded"]), (False, True, 2))

    def test_cli_passes_tier0_dir(self) -> None:
        seen: list[Path] = []
        real = cli.sync_tier1

        def spy(*a, **kw):
            seen.append(kw["tier0_dir"])
            return real(*a, **kw)

        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(cli, "_make_kv_reader", return_value=READER), \
                mock.patch.object(cli, "_close_kv_reader"), mock.patch.object(cli, "sync_tier1", spy):
            corpus, atl = Path(d) / "corpus", Path(d) / "atl"
            for sid, text in CORPUS.items():
                (corpus / sid).parent.mkdir(parents=True, exist_ok=True)
                (corpus / sid).write_text(text, encoding="utf-8")
            built = CliTests._run(self, ["build", str(corpus), "--out", str(atl), "--kv-model", "fake"])
            self.assertTrue(built["tier1"]["published"])
            synced = CliTests._run(self, ["maintain", str(atl), "--kv-model", "fake"])
            self.assertFalse(synced["tier1"]["sync"]["tier0_changed"])
        self.assertEqual(seen, [atl, atl])

    def test_bursts_split_by_time(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            tasks_dir = _write_tasks_dir(Path(d) / "tasks_code")
            real_sleep_task = g4b.open_pointers

            def slow(*a, **kw):
                time.sleep(0.05)
                return real_sleep_task(*a, **kw)

            with mock.patch.object(g4b, "open_pointers", slow):
                res = g4b.run_panel(split="dev", encoder="hash", dim=64, tasks_dir=tasks_dir, kv_dir=Path(d) / "kv",
                                    max_length=96, open_budget=4, q2=2, hop1_seeds=2, max_new_tokens=2,
                                    cooldown_s=0.0, max_burst_s=0.12, arms=["atlas_qonly_2hop"],
                                    reader_factory=_build_reader, guard_factory=_NullGuard)
            n = sum(b["burst"].startswith("atlas_qonly_2hop_t") for b in res["bursts"])
            self.assertGreater(n, 1)  # 3 tasks do not fit one 0.1 s planned burst
            self.assertEqual(res["results"]["atlas_qonly_2hop"]["n_tasks"], 3)


class SlotCapMemoryBoundaryTests(unittest.TestCase):
    def test_zero_and_partial_slot_budget_preserve_memory_boundary(self) -> None:
        atlas = _atlas()
        with tempfile.TemporaryDirectory() as d:
            store, _ = _tier1(atlas, Path(d) / "kv")
            snap = atlas.head().payload
            seeds = [snap.pointers[uid] for uid in list(snap.active_ids)[:2]]
            loaded = store.head().load([str(seeds[0].unit_id), str(seeds[1].unit_id)])
            n0 = int(loaded[0].n_slots)
            n1 = int(loaded[1].n_slots)

            # 1. Budget below first verified unit -> no_memory, empty clue, emit_hop_clue NOT called.
            with mock.patch.object(READER, "emit_hop_clue", wraps=READER.emit_hop_clue) as spy:
                m0 = latent_hop_clue(
                    store, READER, seeds, "who owns project?",
                    max_composed_tokens=int(READER.sink_len) + n0 - 1,
                )
            self.assertEqual(m0["status"], "no_memory")
            self.assertEqual(m0["clue"], "")
            self.assertEqual(m0["units_loaded"], 0)
            self.assertEqual(m0["budget_omitted_units"], [str(seeds[0].unit_id), str(seeds[1].unit_id)])
            self.assertEqual(spy.call_count, 0)

            # 2. Budget fits first unit only -> partial_memory + budget_omitted_units + units_dropped >= 1.
            m1 = latent_hop_clue(
                store, READER, seeds, "who owns project?",
                max_composed_tokens=int(READER.sink_len) + n0,
            )
            self.assertEqual(m1["status"], "partial_memory")
            self.assertEqual(m1["units_loaded"], 1)
            self.assertEqual(m1["budget_omitted_units"], [str(seeds[1].unit_id)])
            self.assertGreaterEqual(int(m1["units_dropped"]), 1)

            # 3. Budget fits both verified units -> ok, zero omitted.
            m2 = latent_hop_clue(
                store, READER, seeds, "who owns project?",
                max_composed_tokens=int(READER.sink_len) + n0 + n1,
            )
            self.assertEqual(m2["status"], "ok")
            self.assertEqual(m2["units_loaded"], 2)
            self.assertEqual(m2["budget_omitted_units"], [])

            # 4. Deliberate empty-seed qonly control stays ok and invokes emit_hop_clue once.
            with mock.patch.object(READER, "emit_hop_clue", wraps=READER.emit_hop_clue) as spy:
                mq = latent_hop_clue(
                    store, READER, [], "who owns project?",
                    max_composed_tokens=int(READER.sink_len) + n0,
                )
            self.assertEqual(mq["status"], "ok")
            self.assertEqual(mq["units_loaded"], 0)
            self.assertEqual(mq["budget_omitted_units"], [])
            self.assertEqual(spy.call_count, 1)


if __name__ == "__main__":
    unittest.main()
