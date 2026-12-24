"""CPU-only contract tests for atlas.gpu_guard (no nvidia-smi, no real waits, no GPU)."""
from __future__ import annotations

import contextlib
import gc
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
from time import perf_counter
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import weakref

import atlas.gpu_guard as gg

_GG_ENV = ("ATLAS_GPU_MAX_RAM_GIB", "ATLAS_GPU_PACE_RAM_GIB", "ATLAS_GPU_RESUME_RAM_GIB",
           "ATLAS_GPU_BRIDGE_LEASES_DIR", "ATLAS_GPU_LEASE_NAME")


class _FakeTensor:
    def to(self, device):
        return self

    def __getitem__(self, key):
        return self

    def float(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self

    def astype(self, *args, **kwargs):
        return self


class _FakeAttentionMask(_FakeTensor):
    def __init__(self, refs=None):
        self.refs = refs

    def unsqueeze(self, dim):
        return self

    def float(self):
        if self.refs is not None:
            self.refs.append(weakref.ref(self))
        return self


class _FakeBatch(dict):
    def to(self, device):
        return self


class _FakeTokenizer:
    pad_token_id = 0

    def __init__(self, mask_refs=None):
        self.mask_refs = mask_refs

    def __call__(self, batch, **kwargs):
        if kwargs.get("return_tensors") == "pt":
            return _FakeBatch(input_ids=_FakeTensor(), attention_mask=_FakeAttentionMask(self.mask_refs))
        return {"input_ids": [[1] for _ in batch]}


class _FakeProduct:
    def sum(self, dim):
        raise RuntimeError("mock pooling failure")


class _FakeGateHidden:
    def __mul__(self, other):
        return _FakeProduct()


class _FakeModel:
    def __init__(self, *, gate1=False, forward_refs=None):
        self.gate1 = gate1
        self.forward_refs = forward_refs
        self.calls = 0
        self.config = SimpleNamespace(_commit_hash=None)

    def to(self, device):
        return self

    def eval(self):
        return self

    def __call__(self, **encoded):
        self.calls += 1
        hidden = _FakeGateHidden() if self.gate1 else _FakeTensor()
        if self.forward_refs is not None:
            input_refs, hidden_refs = self.forward_refs
            input_refs.append(weakref.ref(encoded["input_ids"]))
            hidden_refs.append(weakref.ref(hidden))
            raise RuntimeError("mock forward failure")
        return SimpleNamespace(last_hidden_state=hidden)


class _FakeGuard:
    def __init__(self, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return None

    def checkpoint(self, *args, **kwargs):
        return None

    def pace(self):
        return None


def _fake_torch(*, normalize_fails=False):
    def normalize(pooled, **kwargs):
        if normalize_fails:
            raise RuntimeError("mock normalize failure")
        return pooled

    return SimpleNamespace(
        bfloat16=object(),
        float16=object(),
        inference_mode=contextlib.nullcontext,
        nn=SimpleNamespace(functional=SimpleNamespace(normalize=normalize)),
        cuda=SimpleNamespace(
            is_available=lambda: True,
            is_bf16_supported=lambda: False,
            reset_peak_memory_stats=lambda: None,
            empty_cache=lambda: None,
            get_device_name=lambda index: "mock",
            max_memory_allocated=lambda: 0,
        ),
        version=SimpleNamespace(cuda=None),
        __version__="mock",
    )


class _StandInWatchdog:
    """A watchdog thread that reports itself running until it is joined."""

    alive = True

    def is_alive(self) -> bool:
        return self.alive

    def join(self, timeout=None) -> None:
        self.alive = False


class GpuGuardContractTests(unittest.TestCase):
    """CPU-only contract for atlas.gpu_guard: poll floor, host-RAM protection, shared bridge lease."""

    def setUp(self) -> None:
        env = patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        for k in _GG_ENV:
            os.environ.pop(k, None)
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.tmp = Path(td.name).resolve()

    @staticmethod
    def _tel(temp: float = 60.0) -> "gg.GpuTelemetry":
        return gg.GpuTelemetry(timestamp=perf_counter(), gpu_index=0, name="mock", temp_c=temp, power_w=30.0,
                                vram_used_mib=100.0, vram_total_mib=8192.0, ac_online=True)

    def _guard(self, ram=8.0, *, supervised: bool = False, **kw) -> tuple["gg.GpuThermalGuard", Mock, Mock]:
        """Guard with mocked telemetry, RAM reader, and module clock sleep (no nvidia-smi, no real waits).
        `supervised` mocks an admitted burst without admission's poll or a real watchdog thread."""
        q = Mock(return_value=self._tel())
        r = Mock(side_effect=ram) if isinstance(ram, list) else Mock(return_value=ram)
        for p in (patch.object(gg, "query_gpu_telemetry", q), patch.object(gg, "_host_ram_used_gib", r),
                  patch.object(gg, "time", SimpleNamespace(perf_counter=perf_counter, monotonic=lambda: 0.0,
                                                            sleep=lambda s: None))):
            p.start()
            self.addCleanup(p.stop)
        g = gg.GpuThermalGuard(**kw)
        if supervised:
            self._supervise(g)
        return g, q, r

    @staticmethod
    def _supervise(g: "gg.GpuThermalGuard") -> None:
        g._watchdog = _StandInWatchdog()
        g._burst_active = g._active = True

    def _assert_refused(self, g: "gg.GpuThermalGuard", q: Mock, r: Mock) -> None:
        """Every supervised operation is refused before any poll, RAM read or sleep, and without a sticky trip."""
        calls = {
            "checkpoint": lambda: g.checkpoint("cp"),
            "forced": lambda: g.checkpoint("cp", force_poll=True),
            "pace": lambda: g.pace(duty_sleep_s=0.5),
            "latch_cooled": lambda: g.latch_cooled("cp"),
            "latch_cooled_expired": lambda: g.latch_cooled("cp", deadline=-1.0),
        }
        polls = (q.call_count, r.call_count)
        with patch.object(gg.time, "sleep", side_effect=AssertionError("slept while unsupervised")):
            for name, call in calls.items():
                with self.subTest(call=name), self.assertRaisesRegex(RuntimeError, "outside active supervision"):
                    call()
        self.assertEqual((q.call_count, r.call_count), polls)
        self.assertIsNone(g._trip_reason)

    # ---- poll cadence -------------------------------------------------------------------------
    def test_poll_floor_and_serialized_force_refresh(self) -> None:
        for bad in (float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                gg.GpuThermalGuard(poll_interval_s=bad)
        self.assertEqual([gg.GpuThermalGuard(poll_interval_s=v).poll_interval_s for v in (0.1, 1.0, 3.0)],
                         [1.0, 1.0, 3.0])
        self.assertEqual(gg.GpuThermalGuard().poll_interval_s, 1.0)
        self.assertEqual((gg.GpuThermalGuard.MAX_POLL_INTERVAL_S, gg.GpuThermalGuard.MAX_SAMPLE_AGE_S), (15.0, 30.0))
        self.assertEqual(gg.GpuThermalGuard(poll_interval_s=15.0).poll_interval_s, 15.0)
        for kw in ({"poll_interval_s": 1e30}, {"poll_interval_s": 3600.0}, {"poll_interval_s": 15.5}, {"resume_temp_c": float("nan")},
                   {"soft_temp_c": float("nan")}, {"soft_temp_c": float("inf")}, {"resume_temp_c": -float("inf")}):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                gg.GpuThermalGuard(**kw)
        g, q, _ = self._guard(supervised=True)
        clock, sleeps = iter([100.0, 100.3, 101.0, 102.5, 102.5]), []
        gg.time.monotonic, gg.time.sleep = lambda: next(clock), sleeps.append
        for _ in range(3):
            g.checkpoint("f", force_poll=True)
        self.assertEqual(q.call_count, 3)
        self.assertEqual(len(sleeps), 1)
        self.assertAlmostEqual(sleeps[0], 0.7)  # 2nd forced read 0.3s after the 1st waits out the 1.0s floor
        g._last_poll_mono, gg.time.monotonic = None, lambda: 0.0
        g._poll_lock.acquire()  # a concurrent physical poll (e.g. the watchdog) is in flight
        th = threading.Thread(target=g.checkpoint, args=("f",), kwargs={"force_poll": True})
        th.start()
        th.join(0.2)
        self.assertEqual(q.call_count, 3)  # forced refresh is serialized behind it
        g._poll_lock.release()
        th.join(5.0)
        self.assertEqual(q.call_count, 4)
        g._trip_reason = "synthetic trip"  # sticky trip is checked BEFORE any forced poll
        with self.assertRaisesRegex(RuntimeError, "synthetic trip"):
            g.checkpoint("f", force_poll=True)
        self.assertEqual(q.call_count, 4)

    def test_stop_latches_burst_deadline_when_watchdog_missed_final_tick(self) -> None:
        g, _, _ = self._guard(max_burst_seconds=1.0)
        g.t_start = perf_counter() - 2.0  # the watchdog did not observe this overrun before shutdown
        with self.assertRaisesRegex(RuntimeError, "burst deadline exceeded at shutdown"):
            g.stop(raise_on_trip=True)
        self.assertIn("burst deadline exceeded at shutdown", g._trip_reason)

    def test_cached_checkpoint_staleness_is_capped_at_max_sample_age(self) -> None:
        # (interval, limit): 4 polls with a 5 s floor, never beyond MAX_SAMPLE_AGE_S.
        for interval, limit in ((1.0, 5.0), (3.0, 12.0), (15.0, 30.0)):
            with self.subTest(interval=interval):
                g, _, _ = self._guard(supervised=True, poll_interval_s=interval)
                g._append_sample_locked(self._tel())
                stamp = g.samples[-1].timestamp
                gg.time.perf_counter = lambda: stamp + limit - 0.5
                g.checkpoint("fresh")
                gg.time.perf_counter = lambda: stamp + limit + 0.5
                with self.assertRaisesRegex(RuntimeError, "telemetry stale at 'old'"):
                    g.checkpoint("old")

    def test_stale_telemetry_is_a_sticky_trip(self) -> None:
        g, q, _ = self._guard(supervised=True)
        g._append_sample_locked(self._tel())
        stamp = g.samples[-1].timestamp
        gg.time.perf_counter = lambda: stamp + 60.0
        with self.assertRaisesRegex(RuntimeError, "telemetry stale at 'gap'"):
            g.checkpoint("gap")
        gg.time.perf_counter = lambda: stamp + 0.1  # the cached sample reads as fresh again
        for kw in ({}, {"force_poll": True}):
            with self.subTest(kw=kw), self.assertRaisesRegex(RuntimeError, "tripped before 'later'.*stale at 'gap'"):
                g.checkpoint("later", **kw)
        with self.assertRaisesRegex(RuntimeError, "stale at 'gap'"):
            g.pace()
        q.assert_not_called()  # a tripped guard never polls again
        with self.assertRaisesRegex(RuntimeError, "stale at 'gap'"):
            g.stop(raise_on_trip=True)

    def _assert_burst_closed(self, g: "gg.GpuThermalGuard") -> None:
        self.assertFalse(g._burst_active or g._active)
        self.assertEqual(g._burst_cooldown_final, 0)
        self.assertIsNone(g._life_agg["prev"])
        self.assertIsNone(g._watchdog)

    def test_shutdown_poll_fails_closed_without_masking_the_body_exception(self) -> None:
        # One excursion or telemetry failure that only the final shutdown poll can see.
        cases = {
            "thermal": ([self._tel(), self._tel(90.0)], 8.0, "thermal cutoff at 'shutdown'"),
            "ram": ([self._tel(), self._tel()], [8.0, 60.0], "Host RAM cutoff at 'shutdown'"),
            "smi": ([self._tel(), RuntimeError("smi gone")], 8.0, "poll failed at 'shutdown'.*smi gone"),
            "ram_read": ([self._tel(), self._tel()], [8.0, OSError("no meminfo")], "unavailable at 'shutdown'"),
        }
        for name, (tels, ram, message) in cases.items():
            for body_fails in (False, True):
                with self.subTest(case=name, body_fails=body_fails):
                    g, q, _ = self._guard(ram=list(ram) if isinstance(ram, list) else ram)
                    q.side_effect = list(tels)
                    expected = (KeyError, "body") if body_fails else (RuntimeError, message)
                    with self.assertRaisesRegex(*expected):
                        with g:
                            if body_fails:
                                raise KeyError("body")
                    self.assertEqual(q.call_count, 2)
                    self.assertRegex(g._trip_reason, message)  # latched either way
                    self._assert_burst_closed(g)
                    with self.assertRaisesRegex(RuntimeError, "Watchdog tripped"):
                        g.checkpoint("after")
                    g.stop()  # the burst is closed: a repeated stop never polls again
                    self.assertEqual(q.call_count, 2)

    def test_shutdown_never_repolls_a_tripped_or_overrun_burst(self) -> None:
        g, q, r = self._guard()
        g.admit()
        g._latch("synthetic trip")
        with self.assertRaisesRegex(RuntimeError, "synthetic trip"):
            g.stop(raise_on_trip=True)
        self.assertEqual((q.call_count, r.call_count), (1, 1))
        self._assert_burst_closed(g)
        g, q, _ = self._guard(max_burst_seconds=1.0)
        g.admit()
        g.t_start -= 2.0
        with self.assertRaisesRegex(RuntimeError, "burst deadline exceeded at shutdown"):
            g.stop(raise_on_trip=True)
        self.assertEqual(q.call_count, 1)
        self._assert_burst_closed(g)

    def test_shutdown_enforces_the_deadline_crossed_during_its_own_poll(self) -> None:
        g, q, _ = self._guard(max_burst_seconds=100.0)
        g.admit()

        def slow_poll(**_: object) -> "gg.GpuTelemetry":
            g.t_start -= 200.0
            return self._tel()

        q.side_effect = slow_poll
        with self.assertRaisesRegex(RuntimeError, "burst deadline exceeded"):
            g.stop(raise_on_trip=True)
        self._assert_burst_closed(g)

    def test_shutdown_skips_the_poll_when_the_watchdog_did_not_join(self) -> None:
        g, q, _ = self._guard()
        g.admit()
        g._stop_evt.set()
        g._watchdog.join(5.0)
        g._watchdog = SimpleNamespace(join=lambda timeout: None, is_alive=lambda: True)
        with self.assertRaisesRegex(RuntimeError, "still alive"):  # it may hold _poll_lock: polling could hang
            g.stop(raise_on_trip=True)
        self.assertEqual(q.call_count, 1)
        self.assertFalse(g._burst_active)

    def test_watchdog_join_timeout_is_a_sticky_trip(self) -> None:
        for body_fails in (False, True):
            with self.subTest(body_fails=body_fails):
                g, q, _ = self._guard()
                with self.assertRaisesRegex(*((KeyError, "body") if body_fails else (RuntimeError, "still alive"))):
                    with g:
                        g._stop_evt.set()
                        g._watchdog.join(5.0)
                        g._watchdog = SimpleNamespace(join=lambda timeout: None, is_alive=lambda: True)
                        if body_fails:
                            raise KeyError("body")
                self.assertRegex(g._trip_reason, "still alive after 5.0s shutdown join")
                self.assertFalse(g._burst_active)
                for force in (False, True):
                    with self.assertRaisesRegex(RuntimeError, "Watchdog tripped.*still alive"):
                        g.checkpoint("after", force_poll=force)
                self.assertEqual(q.call_count, 1)

    def test_shutdown_interrupt_never_replaces_the_body_exception(self) -> None:
        for body_fails in (False, True):
            with self.subTest(body_fails=body_fails):
                g, q, _ = self._guard()
                q.side_effect = [self._tel(), KeyboardInterrupt("ctrl-c")]
                # Unwinding keeps the body's exception; a clean exit still honors the interrupt.
                with self.assertRaises(KeyError if body_fails else KeyboardInterrupt):
                    with g:
                        if body_fails:
                            raise KeyError("body")
                self.assertEqual(q.call_count, 2)
                self.assertRegex(g._trip_reason, "poll failed at 'shutdown'.*KeyboardInterrupt")
                self._assert_burst_closed(g)
                with self.assertRaisesRegex(RuntimeError, "Watchdog tripped"):
                    g.checkpoint("after")

    def test_shutdown_ram_reader_interrupt_propagates_only_on_a_clean_exit(self) -> None:
        for body_fails in (False, True):
            with self.subTest(body_fails=body_fails):
                g, q, r = self._guard(ram=[8.0, KeyboardInterrupt("ctrl-c")])
                with self.assertRaises(KeyError if body_fails else KeyboardInterrupt):
                    with g:
                        if body_fails:
                            raise KeyError("body")
                self.assertEqual((q.call_count, r.call_count, len(g.samples)), (2, 2, 2))
                self.assertRegex(g._trip_reason, "RAM read interrupted at 'shutdown'.*KeyboardInterrupt")
                self._assert_burst_closed(g)
                with self.assertRaisesRegex(RuntimeError, "Watchdog tripped"):
                    g.checkpoint("after")

    def test_forced_poll_ram_reader_interrupt_latches_and_propagates(self) -> None:
        g, q, _ = self._guard(ram=[8.0, KeyboardInterrupt()])
        g.admit()
        with self.assertRaises(KeyboardInterrupt):
            g.checkpoint("force", force_poll=True)
        self.assertRegex(g._trip_reason, "RAM read interrupted at 'force'.*KeyboardInterrupt")
        g.stop()
        self.assertEqual(q.call_count, 2)
        self._assert_burst_closed(g)

    def test_shutdown_join_interrupt_latches_and_never_replaces_the_body_exception(self) -> None:
        for body_fails in (False, True):
            for alive in (False, True):
                with self.subTest(body_fails=body_fails, alive=alive):
                    g, q, _ = self._guard()
                    with self.assertRaises(KeyError if body_fails else KeyboardInterrupt):
                        with g:
                            g._stop_evt.set()
                            g._watchdog.join(5.0)
                            g._watchdog = wd = SimpleNamespace(
                                join=Mock(side_effect=KeyboardInterrupt("ctrl-c")), is_alive=lambda: alive)
                            if body_fails:
                                raise KeyError("body")
                    self.assertRegex(g._trip_reason, "shutdown failed.*KeyboardInterrupt")
                    self.assertFalse(g._burst_active)
                    self.assertEqual(g._burst_cooldown_final, 0)
                    self.assertIsNone(g._life_agg["prev"])
                    self.assertIs(g._watchdog, wd if alive else None)
                    self.assertEqual(q.call_count, 1)  # the unjoined watchdog may hold _poll_lock: never polled
                    with self.assertRaisesRegex(RuntimeError, "Watchdog tripped"):
                        g.checkpoint("after")

    # ---- lifecycle: one admitted burst at a time, checkpoints only inside it -------------------
    def test_nested_entry_is_refused_and_leaves_the_active_burst_intact(self) -> None:
        g, q, _ = self._guard()
        with g:
            wd, t_start = g._watchdog, g.t_start
            for nested in (g.admit, g.__enter__):
                with self.assertRaisesRegex(RuntimeError, "already active: nested admission refused"):
                    nested()
            self.assertEqual(q.call_count, 1)  # refused before any poll
            self.assertIs(g._watchdog, wd)
            self.assertTrue(wd.is_alive())
            self.assertEqual((g.t_start, g._burst_active, g._trip_reason), (t_start, True, None))
            g.checkpoint("still_supervised")
        self._assert_burst_closed(g)
        g, q, _ = self._guard()  # a tripped burst: nested entry must not clear the sticky trip
        with self.assertRaisesRegex(RuntimeError, "Watchdog tripped during burst shutdown: synthetic trip"):
            with g:
                g._latch("synthetic trip")
                with self.assertRaisesRegex(RuntimeError, "nested admission refused"):
                    g.admit()
                self.assertEqual(g._trip_reason, "synthetic trip")
        self.assertEqual(q.call_count, 1)

    def test_admission_is_refused_while_a_previous_watchdog_is_still_alive(self) -> None:
        g, q, _ = self._guard()
        g.admit()
        g._stop_evt.set()
        g._watchdog.join(5.0)
        g._watchdog = hung = SimpleNamespace(join=lambda timeout: None, is_alive=lambda: True)
        g.stop()
        with self.assertRaisesRegex(RuntimeError, "nested admission refused"):
            g.admit()
        self.assertIs(g._watchdog, hung)
        self.assertRegex(g._trip_reason, "still alive")
        self.assertEqual(q.call_count, 1)

    def test_concurrent_admissions_admit_exactly_one_burst(self) -> None:
        g, q, r = self._guard()
        entered, gate = threading.Event(), threading.Event()

        def ram() -> float:  # the first admission blocks mid-transaction, before it marks the burst active
            entered.set()
            gate.wait(5.0)
            return 8.0

        r.side_effect = ram
        errs: list[BaseException] = []

        def admit() -> None:
            try:
                g.admit()
            except BaseException as exc:
                errs.append(exc)

        first, second = threading.Thread(target=admit), threading.Thread(target=admit)
        first.start()
        self.assertTrue(entered.wait(5.0))
        second.start()
        second.join(0.2)
        self.assertTrue(second.is_alive())  # serialized behind the in-flight admission
        gate.set()
        first.join(5.0)
        second.join(5.0)
        self.assertEqual(q.call_count, 1)
        self.assertEqual(len(errs), 1)
        self.assertIn("nested admission refused", str(errs[0]))
        g.stop(raise_on_trip=True)
        self._assert_burst_closed(g)

    def test_checkpoints_outside_supervision_are_refused(self) -> None:
        g, q, r = self._guard()
        self._assert_refused(g, q, r)  # never admitted
        g.samples.append(self._tel())  # `samples` is public: a fresh injected sample is not supervision
        self._assert_refused(g, q, r)
        g._append_sample_locked(self._tel(), 8.0)
        self._assert_refused(g, q, r)
        with g:
            g.checkpoint("inside")
            g.pace()
            self.assertTrue(g.latch_cooled("inside"))
            self.assertFalse(g.latch_cooled("inside", deadline=-1.0))  # supervised: expiry is still just not-cooled
        self._assert_refused(g, q, r)  # cleanly stopped, although the cached shutdown sample is still fresh

    def test_startup_pending_admission_is_not_supervision(self) -> None:
        g, q, r = self._guard()
        real_start, probes = threading.Thread.start, []

        def start(thread) -> None:
            self._assert_refused(g, q, r)  # admission sample recorded, watchdog not started yet
            real_start(thread)
            self._assert_refused(g, q, r)  # thread running, but start() has not returned to admit()
            probes.append(thread)

        with patch.object(gg.threading.Thread, "start", start):
            g.admit()
        self.assertEqual(probes, [g._watchdog])
        g.checkpoint("admitted")
        g.stop(raise_on_trip=True)
        self._assert_burst_closed(g)

    def test_shutdown_pending_burst_is_not_supervision(self) -> None:
        g, q, r = self._guard()
        g.admit()
        g.checkpoint("admitted")
        wd, probes = g._watchdog, []
        real_join = wd.join

        def join(timeout=None) -> None:
            self.assertTrue(g._stop_evt.is_set())
            self._assert_refused(g, q, r)  # stop requested, watchdog not joined yet
            real_join(timeout)
            self.assertFalse(wd.is_alive())
            self._assert_refused(g, q, r)  # joined, shutdown still pending
            probes.append("join")

        def shutdown_poll(**_: object) -> "gg.GpuTelemetry":
            self._assert_refused(g, q, r)  # during the final shutdown poll
            probes.append("poll")
            return self._tel()

        wd.join, q.side_effect = join, shutdown_poll
        g.stop(raise_on_trip=True)
        self.assertEqual(probes, ["join", "poll"])
        self.assertEqual(g.burst_summary()["samples"], 2)  # the shutdown sample still counts towards the burst
        self._assert_burst_closed(g)

    def test_a_check_that_outlasts_supervision_never_succeeds(self) -> None:
        g, q, _ = self._guard(supervised=True)
        q.side_effect = lambda **_: (setattr(g, "_active", False), self._tel())[1]  # stop() begins mid-poll
        with self.assertRaisesRegex(RuntimeError, "outside active supervision"):
            g.checkpoint("forced", force_poll=True)
        for call in (lambda g: g.latch_cooled("cp"), lambda g: g.pace()):
            g, _, r = self._guard(supervised=True)
            g._append_sample_locked(self._tel())
            r.side_effect = lambda: (setattr(g, "_active", False), 8.0)[1]  # ... or mid RAM read
            with self.assertRaisesRegex(RuntimeError, "supervision ended during"):
                call(g)
        g, _, _ = self._guard(supervised=True)
        g._append_sample_locked(self._tel())
        g._watchdog.alive = False  # a watchdog that is gone supervises nothing, whatever the flag says
        with self.assertRaisesRegex(RuntimeError, "outside active supervision"):
            g.checkpoint("cp")

    def test_an_operation_never_survives_into_a_later_admission(self) -> None:
        # Each case trips, stops and re-admits the guard at one point inside an operation of the first burst.
        def after_poll(g, r, rearm):
            real = g._poll_and_record
            g._poll_and_record = lambda label, **kw: (real(label, **kw), rearm())[0]

        def while_queued(g, r, rearm):
            real = g._poll_and_record
            g._poll_and_record = lambda label, **kw: (rearm(), real(label, **kw))[1]

        def on_clock(g, r, rearm):
            gg.time.perf_counter = lambda: (rearm(), perf_counter())[1]

        def on_ram_read(g, r, rearm):
            r.side_effect = lambda: 53.0 if rearm() else 8.0  # the interrupted read itself is over the pace threshold

        def on_sleep(g, r, rearm):
            gg.time.sleep = lambda s: rearm()

        def on_sleep_past_bound(g, r, rearm):
            skew = [0.0]
            gg.time.perf_counter = lambda: perf_counter() + skew[0]
            gg.time.sleep = lambda s: skew.__setitem__(0, 1.0) if rearm() else None

        forced = lambda g: g.checkpoint("cp", force_poll=True)  # noqa: E731
        cached = lambda g: g.checkpoint("cp")  # noqa: E731
        cooled = lambda g: g.latch_cooled("cp")  # noqa: E731
        ended = "supervision ended during"
        cases = {  # name: (operation, injection point, latch the first burst hot, error)
            "forced/polled": (forced, after_poll, False, ended),
            "forced/queued": (forced, while_queued, False, ended),
            "cached/clock": (cached, on_clock, False, ended),
            "latch_cooled/ram": (cooled, on_ram_read, False, ended),
            "latch_cooled/checkpoint": (cooled, on_clock, False, ended),
            "pace/ram": (lambda g: g.pace(), on_ram_read, False, ended),
            "pace/duty_sleep": (lambda g: g.pace(duty_sleep_s=0.5), on_sleep, False, ended),
            "pace/cooldown_sleep": (lambda g: g.pace(), on_sleep, True, ended),
            "pace/cooldown_timeout": (lambda g: g.pace(max_wait_s=0.5), on_sleep_past_bound, True, "failed to cool"),
        }
        for name, (operation, inject, hot, error) in cases.items():
            with self.subTest(case=name), \
                    patch.object(gg.GpuThermalGuard, "_watchdog_loop", lambda self: self._stop_evt.wait()):
                g, q, r = self._guard()
                q.side_effect = lambda **_: self._tel()
                g.admit()
                first = (g._admission_gen, g._watchdog)
                if hot:
                    g._append_sample_locked(self._tel(73.0))
                armed = [True]

                def rearm() -> bool:
                    if not armed:
                        return False
                    armed.clear()  # before re-entering the mocked clock, sleep and RAM reader
                    g._latch("AC power lost")
                    g.stop()
                    g._latched_hot = False  # the new burst starts cool
                    g.admit()
                    return True

                inject(g, r, rearm)
                with self.assertRaisesRegex(RuntimeError, error):
                    operation(g)
                self.assertEqual(armed, [])
                self.assertEqual(g._admission_gen, first[0] + 1)
                self.assertIsNot(g._watchdog, first[1])
                self.assertEqual(q.call_count, 3 if name == "forced/polled" else 2)  # a stale operation never polls
                # The refusal belongs to the ended burst only: the new one is untripped, unlatched and usable.
                self.assertEqual((g._trip_reason, g._latched_hot, g._latched_full), (None, False, False))
                self.assertEqual(g.burst_summary()["cooldown_pauses"], 0)
                g.checkpoint("new", force_poll=True)
                self.assertTrue(g.latch_cooled("new"))
                g.pace()
                g.stop(raise_on_trip=True)
        g, _, _ = self._guard(supervised=True)  # the generation alone tells bursts apart, whatever the thread object
        g._append_sample_locked(self._tel())
        gg.time.perf_counter = lambda: (setattr(g, "_admission_gen", g._admission_gen + 1), perf_counter())[1]
        with self.assertRaisesRegex(RuntimeError, ended):
            g.checkpoint("cp")

    def test_a_stale_pace_never_counts_a_cooldown_into_a_later_admission(self) -> None:
        with patch.object(gg.GpuThermalGuard, "_watchdog_loop", lambda self: self._stop_evt.wait()):
            for readmitted in (True, False):
                with self.subTest(readmitted=readmitted):
                    g, q, _ = self._guard()
                    q.side_effect = lambda **_: self._tel()
                    g.admit()
                    g._append_sample_locked(self._tel(73.0))
                    real = g._cooled_check

                    def hot_then_ended(*args, **kw):
                        out = real(*args, **kw)
                        self.assertFalse(out[0])  # hot: pace() is about to count a cooldown pause
                        g.stop()
                        if readmitted:
                            g._latched_hot = False
                            g.admit()
                        gg.time.sleep = Mock(side_effect=AssertionError("slept while stale"))
                        return out

                    error = "supervision ended during" if readmitted else "outside active supervision"
                    with patch.object(g, "_cooled_check", hot_then_ended), self.assertRaisesRegex(RuntimeError, error):
                        g.pace()
                    gg.time.sleep = lambda s: None
                    self.assertEqual((g.cooldown_pauses, g.burst_summary()["cooldown_pauses"]), (0, 0))
                    self.assertIsNone(g._trip_reason)
                    if readmitted:
                        g.stop(raise_on_trip=True)

    def test_sequential_reentry_after_clean_exit(self) -> None:
        g, q, _ = self._guard()
        for burst in (1, 2, 3):
            q.side_effect = lambda **_: self._tel()
            with g:
                self.assertTrue(g._watchdog.is_alive())
                g.checkpoint("work")
                g.pace()
            self._assert_burst_closed(g)
            self.assertIsNone(g._trip_reason)
            self.assertEqual(q.call_count, 2 * burst)  # admission + shutdown poll per burst
        self.assertEqual((g.burst_summary()["samples"], g.summary()["samples"]), (2, 6))

    def test_failed_watchdog_start_never_leaves_an_unsupervised_burst(self) -> None:
        # Thread construction fails, or .start() itself does (the thread exists but never ran, so cannot be joined).
        for target, name in ((gg.threading, "Thread"), (gg.threading.Thread, "start")):
            with self.subTest(fails=name):
                g, q, _ = self._guard()
                with patch.object(target, name, side_effect=RuntimeError("can't start new thread")):
                    with self.assertRaisesRegex(RuntimeError, "can't start new thread"):
                        g.admit()
                self._assert_burst_closed(g)
                self.assertEqual(q.call_count, 1)  # admission only: a tripped burst takes no shutdown poll
                for call in (lambda: g.checkpoint("after"), g.pace, lambda: g.latch_cooled("after", deadline=-1.0)):
                    with self.assertRaisesRegex(RuntimeError, "Watchdog tripped.*failed to start"):
                        call()
                with g:  # not wedged: a later admission works
                    g.checkpoint("work")

    # ---- host RAM -----------------------------------------------------------------------------
    def test_ram_workstation_defaults_env_precedence_and_invalid_config(self) -> None:
        g, _, r = self._guard(ram=8.0)
        self.assertEqual((g.max_ram_gib, g.pace_ram_gib, g.resume_ram_gib), (56.0, 52.0, 50.0))  # unset != off
        g.admit()
        g.checkpoint("f", force_poll=True)
        g.pace(sleep_s=0.0, max_wait_s=0.0)
        g.stop(raise_on_trip=True)
        self.assertEqual(r.call_count, 4)  # admission + forced poll + pace + shutdown poll all read host RAM
        self.assertEqual(g.summary()["peak_ram_gib"], 8.0)
        g, _, _ = self._guard(ram=[OSError("no telemetry")])
        with self.assertRaisesRegex(RuntimeError, "RAM telemetry unavailable at 'admission'"):
            g.admit()  # missing telemetry fails closed under the defaults
        os.environ.update({"ATLAS_GPU_MAX_RAM_GIB": "16", "ATLAS_GPU_PACE_RAM_GIB": "12",
                            "ATLAS_GPU_RESUME_RAM_GIB": "10"})
        g = gg.GpuThermalGuard()
        self.assertEqual((g.max_ram_gib, g.pace_ram_gib, g.resume_ram_gib), (16.0, 12.0, 10.0))
        g = gg.GpuThermalGuard(max_ram_gib=20.0, pace_ram_gib=14.0)  # explicit args beat env vars
        self.assertEqual((g.max_ram_gib, g.pace_ram_gib, g.resume_ram_gib), (20.0, 14.0, 10.0))
        for k in _GG_ENV[:3]:
            os.environ.pop(k)
        self.assertEqual(gg.GpuThermalGuard(max_ram_gib=16.0).pace_ram_gib, None)  # hard cutoff alone is valid
        for env in ({"ATLAS_GPU_MAX_RAM_GIB": "  "}, {"ATLAS_GPU_MAX_RAM_GIB": "nan"},
                    {"ATLAS_GPU_MAX_RAM_GIB": "abc"}, {"ATLAS_GPU_PACE_RAM_GIB": ""}):
            with self.subTest(env=env), patch.dict(os.environ, env), self.assertRaises(ValueError):
                gg.GpuThermalGuard()
        for kw in ({"max_ram_gib": 0.0}, {"max_ram_gib": -1.0}, {"max_ram_gib": float("inf")},
                   {"max_ram_gib": 16.0, "pace_ram_gib": 12.0}, {"max_ram_gib": 16.0, "resume_ram_gib": 10.0},
                   {"pace_ram_gib": 12.0, "resume_ram_gib": 10.0},
                   {"max_ram_gib": 16.0, "pace_ram_gib": 10.0, "resume_ram_gib": 12.0},
                   {"max_ram_gib": 12.0, "pace_ram_gib": 12.0, "resume_ram_gib": 10.0}):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                gg.GpuThermalGuard(**kw)

    def test_ram_overrides_cannot_exceed_workstation_limits(self) -> None:
        for name, ceiling in gg.WORKSTATION_RAM_GIB.items():
            kw = {"max_ram_gib": 56.0, "pace_ram_gib": 52.0, "resume_ram_gib": 50.0}
            kw[f"{name}_ram_gib"] = ceiling + 0.1
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "workstation limit"):
                gg.GpuThermalGuard(**kw)

    def test_host_allocation_admission_keeps_the_physical_reserve(self) -> None:
        from atlas.snapshot import _DENSE_RAM_RESERVE_BYTES

        self.assertEqual(gg.HOST_RAM_RESERVE_BYTES, _DENSE_RAM_RESERVE_BYTES)  # one policy, two admission paths
        gib = 2**30
        with patch.object(gg, "_host_ram_used_gib", return_value=8.0), \
                patch.object(gg, "_host_ram_available_gib", return_value=3.0) as available:
            gg.admit_host_ram_allocation(gib, "exact fit")  # leaves exactly the reserve
            with self.assertRaisesRegex(RuntimeError, "reserve before one byte over.*fail-closed"):
                gg.admit_host_ram_allocation(gib + 1, "one byte over")
            with self.assertRaisesRegex(RuntimeError, "reserve"):  # a caller's ceiling never waives it
                gg.admit_host_ram_allocation(2 * gib, "custom ceiling", ceiling_gib=100.0)
            available.return_value = 1.0
            gg.admit_host_ram_allocation(0, "nothing to allocate")
            available.return_value = float("nan")
            with self.assertRaisesRegex(RuntimeError, "fail-closed"):
                gg.admit_host_ram_allocation(1, "invalid reading")
            available.side_effect = RuntimeError("no telemetry")
            with self.assertRaisesRegex(RuntimeError, "no telemetry"):
                gg.admit_host_ram_allocation(1, "unreadable")

    def test_ram_platform_readers_and_invalid_samples(self) -> None:
        def fake_status(ok: bool, total: int, avail: int):
            def call(ref):
                ref._obj.ullTotalPhys, ref._obj.ullAvailPhys = total, avail
                return int(ok)
            return SimpleNamespace(kernel32=SimpleNamespace(GlobalMemoryStatusEx=call))

        fake_os = SimpleNamespace(name="nt")
        with patch.object(gg, "os", fake_os), patch.object(gg, "_IS_DARWIN", False):
            with patch.object(gg.ctypes, "windll", fake_status(True, 16 * 2**30, 4 * 2**30), create=True):
                self.assertAlmostEqual(gg._host_ram_used_gib(), 12.0)
            for bad in (fake_status(False, 16 * 2**30, 4 * 2**30), fake_status(True, 4 * 2**30, 16 * 2**30)):
                with patch.object(gg.ctypes, "windll", bad, create=True), self.assertRaises(RuntimeError):
                    gg._host_ram_used_gib()
            fake_os.name = "posix"
            meminfo = self.tmp / "meminfo"
            with patch.object(gg, "_PROC_MEMINFO", str(meminfo)):
                meminfo.write_text("MemTotal: 16777216 kB\nMemFree: 1 kB\nMemAvailable: 4194304 kB\n")
                self.assertAlmostEqual(gg._host_ram_used_gib(), 12.0)
                for text in ("MemTotal: 16777216 kB\n", "MemTotal: 1 kB\nMemAvailable: 2 kB\n"):
                    meminfo.write_text(text)
                    with self.assertRaises(RuntimeError):
                        gg._host_ram_used_gib()
        for bad in (float("nan"), float("inf"), -1.0, "bad", OSError("no meminfo")):
            with self.subTest(bad=bad):
                g, _, _ = self._guard(ram=[bad], max_ram_gib=16.0)
                with self.assertRaisesRegex(RuntimeError, "RAM"):
                    g.admit()
                self.assertIsNone(g._watchdog)

    def test_darwin_ram_readers_count_reclaimable_pages_and_fail_closed(self) -> None:
        # (value, bytes the kernel returns). 65536 pages of 16 KiB = 1 GiB.
        good = {"hw.memsize": (16 * 2**30, 8), "vm.pagesize": (16384, 8), "vm.page_free_count": (16384, 4),
                "vm.page_purgeable_count": (16384, 4), "vm.page_pageable_external_count": (131072, 4),
                "vm.page_speculative_count": (65536, 4), "vm.page_pageable_internal_count": (600000, 4)}

        def fake_libc(values):
            def sysctlbyname(name, oldp, oldlenp, newp, newlen):
                if newp is not None or name.decode() not in values:
                    return -1
                oldp._obj.value, oldlenp._obj.value = values[name.decode()]
                return 0
            return SimpleNamespace(sysctlbyname=sysctlbyname)

        with patch.object(gg, "os", SimpleNamespace(name="posix")), patch.object(gg, "_IS_DARWIN", True), \
                patch.object(gg, "_PROC_MEMINFO", str(self.tmp / "absent-meminfo")):
            with patch.object(gg.ctypes, "CDLL", lambda *a, **k: fake_libc(good)):
                # free 0.25 + purgeable 0.25 + file-backed 2 GiB; speculative and anonymous pages do not count.
                self.assertAlmostEqual(gg._host_ram_available_gib(), 2.5)
                self.assertAlmostEqual(gg._host_ram_used_gib(), 13.5)
            broken = ({k: v for k, v in good.items() if k != "vm.page_free_count"},  # sysctl call fails
                      {**good, "vm.pagesize": (16384, 2)},  # unexpected value size
                      {**good, "hw.memsize": (2**30, 8)})  # more available than installed
            for case, values in enumerate(broken):
                with patch.object(gg.ctypes, "CDLL", lambda *a, v=values, **k: fake_libc(v)):
                    for reader in (gg._host_ram_used_gib, gg._host_ram_available_gib):
                        with self.subTest(case=case, reader=reader.__name__), self.assertRaises(RuntimeError):
                            reader()

    @unittest.skipUnless(sys.platform == "darwin", "reads this Mac's sysctl values")
    def test_darwin_ram_readers_on_this_mac(self) -> None:
        total_gib = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2**30
        available, used = gg._host_ram_available_gib(), gg._host_ram_used_gib()
        self.assertGreater(available, 0.0)
        self.assertLess(available, total_gib)
        self.assertAlmostEqual(used + available, total_gib, delta=1.0)  # two samples a moment apart

    def test_ram_admission_watchdog_and_sticky_trip(self) -> None:
        g, _, _ = self._guard(ram=16.0, max_ram_gib=16.0)
        with self.assertRaisesRegex(RuntimeError, "Host RAM cutoff at 'admission'"):
            g.admit()
        g, q, _ = self._guard(ram=[8.0, 8.5, 9.0, 17.0], max_ram_gib=16.0)
        g.admit()
        g.stop(raise_on_trip=True)  # real watchdog never polled (1s period), only the 8.5 GiB shutdown poll ran
        g._stop_evt = SimpleNamespace(wait=Mock(side_effect=[False, False, False]))
        g._watchdog_loop()  # 9.0 GiB ok, then 17.0 GiB trips and the loop exits
        self.assertEqual(q.call_count, 4)
        self.assertIn("Host RAM cutoff at 'watchdog'", g._trip_reason)
        with self.assertRaisesRegex(RuntimeError, "Watchdog tripped"):
            g.checkpoint("after")
        with self.assertRaisesRegex(RuntimeError, "Watchdog tripped"):
            g.checkpoint("after", force_poll=True)
        self.assertEqual(q.call_count, 4)  # sticky trip blocks fresh polls
        self.assertEqual(g.summary()["peak_ram_gib"], 17.0)
        g, q, _ = self._guard(ram=[20.0], supervised=True, max_ram_gib=16.0)
        with self.assertRaisesRegex(RuntimeError, "Host RAM cutoff at 'force'"):
            g.checkpoint("force", force_poll=True)
        with self.assertRaisesRegex(RuntimeError, "Host RAM cutoff"):
            g.checkpoint("cached")  # forced-checkpoint RAM failure latched the trip

    def test_ram_thermal_hysteresis_and_timeout(self) -> None:
        kw = {"max_ram_gib": 16.0, "pace_ram_gib": 12.0, "resume_ram_gib": 10.0}
        cases = [  # (temps, rams, expect_cooled, ram_reads): exit only once EVERY triggered resource has cooled
            ([72.0, 64.0, 64.0], [13.0, 11.0, 9.5], True, 3),  # both trigger; RAM cools last
            ([60.0, 71.0, 64.0], [12.5, 9.0, 9.0], True, 3),  # RAM triggers; heat joins mid-cooldown
            ([60.0] * 4, [11.0] * 4, True, 1),  # below both pace thresholds: no cooldown at all
            ([60.0] * 4, [12.0, 11.0, 11.0, 11.0], False, 4),  # RAM stuck above resume: bounded timeout
            ([72.0] * 4, [9.0] * 4, False, 4),  # thermal stuck above resume: bounded timeout
        ]
        for temps, rams, cooled, reads in cases:
            with self.subTest(temps=temps, rams=rams):
                g, _, r = self._guard(ram=rams, supervised=True, **kw)
                g.checkpoint = Mock(side_effect=[self._tel(t) for t in temps])
                if cooled:
                    g.pace(sleep_s=1.0, max_wait_s=2.0)
                else:
                    with self.assertRaisesRegex(RuntimeError, "failed to cool"):
                        g.pace(sleep_s=1.0, max_wait_s=2.0)
                self.assertEqual(r.call_count, reads)
                self.assertEqual(g.cooldown_pauses, int(reads > 1))
        g, _, r = self._guard(ram=[17.0], supervised=True, **kw)
        g.checkpoint = Mock(return_value=self._tel(60.0))
        with self.assertRaisesRegex(RuntimeError, "Host RAM cutoff at 'pace_check'"):
            g.pace()
        g, _, r = self._guard(ram=15.0, supervised=True, max_ram_gib=16.0)  # hard cutoff only: pace() never reads RAM
        g.checkpoint = Mock(return_value=self._tel(60.0))
        g.pace()
        self.assertEqual(r.call_count, 0)

    def test_pace_never_checks_or_succeeds_past_its_absolute_bound(self) -> None:
        # Slow telemetry on one fake clock: each cooldown check = checkpoint + host-RAM read. A 53 GiB sample
        # latches RAM; later reads are 51 (latched) or 49 (would clear). Cases: (checkpoint_s, ram_s, sleep_s,
        # rams). (a) 0.25 + 0.25 s, 1.5 s sleeps: a check at the bound would have cooled and returned at +3.55 s.
        # (b) 0.25 + 0.5 s, 1.0 s sleeps: the last check starts before the bound and cools only after it.
        # (c) as (b), never cooling: the timeout check would have started past the bound.
        # (d) 0.25 + 0.25 s, 1.25 s sleeps: the last check starts before the bound, its RAM read would not (+3.25 s).
        cases = [(0.25, 0.25, 1.5, [53.0, 51.0, 49.0]), (0.25, 0.5, 1.0, [53.0, 51.0, 49.0]),
                 (0.25, 0.5, 1.0, [53.0, 51.0]), (0.25, 0.25, 1.25, [53.0, 51.0])]
        for ck_s, ram_s, sleep_s, rams in cases:
            with self.subTest(ck_s=ck_s, ram_s=ram_s, sleep_s=sleep_s, rams=rams):
                g, _, r = self._guard(supervised=True)
                now = [0.0]
                tick = lambda s: now.__setitem__(0, now[0] + max(0.0, float(s)))
                p = patch.object(gg, "time", SimpleNamespace(perf_counter=lambda: now[0],
                                                             monotonic=lambda: now[0], sleep=tick))
                p.start()
                self.addCleanup(p.stop)
                ram_q, ram_starts = list(rams), []

                def ram() -> float:
                    ram_starts.append(now[0])
                    tick(ram_s)
                    return ram_q.pop(0) if len(ram_q) > 1 else ram_q[0]

                r.side_effect = ram
                g.checkpoint = lambda label="", **kw: (tick(ck_s), self._tel(60.0))[1]
                starts, check = [], g._cooled_check
                g._cooled_check = lambda label, soft, **kw: (starts.append(now[0]), check(label, soft, **kw))[1]
                with self.assertRaisesRegex(RuntimeError, "failed to cool"):
                    g.pace(sleep_s=sleep_s, max_wait_s=3.05)
                end = (ck_s + ram_s) + 3.05  # the wait starts after the initial (non-waiting) pace_check
                self.assertTrue(all(s < end for s in starts), (starts, end))  # no check starts past the bound
                self.assertTrue(all(s < end for s in ram_starts), (ram_starts, end))  # nor a fresh RAM read
                self.assertLessEqual(now[0], end + ck_s + ram_s + 1e-9)  # at most the one check in flight
                self.assertIsNotNone(g._trip_reason)

    def test_pace_rejects_nonfinite_or_negative_max_wait(self) -> None:
        g, _, r = self._guard(max_ram_gib=16.0, pace_ram_gib=12.0, resume_ram_gib=10.0)
        sleeps = []
        with patch.object(gg, "time", SimpleNamespace(perf_counter=perf_counter, sleep=sleeps.append)):
            for bad in (float("nan"), float("inf"), -1.0, True, "1"):
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    g.pace(max_wait_s=bad, duty_sleep_s=0.5)
        self.assertEqual((sleeps, r.call_count), ([], 0))

    def test_watchdog_excursions_latch_until_strictly_below_resume(self) -> None:
        kw = {"max_temp_c": 76.0, "soft_temp_c": 74.0, "resume_temp_c": 72.0}  # RAM: 56 / 52 / 50 GiB defaults
        mid_read = object()  # a watchdog sample lands while pace() is reading host RAM

        def guard(temps: list[float], rams: list, *, poll_on_sleep: bool):
            g, q, r = self._guard(supervised=True, **kw)
            temp_q, ram_q = list(temps), list(rams)
            q.side_effect = lambda **_: self._tel(temp_q.pop(0))

            def ram() -> float:
                v = ram_q.pop(0)
                if v is mid_read:
                    g._poll_and_record("watchdog")  # records (and latches) before this read returns
                    v = ram_q.pop(0)
                return v

            r.side_effect = ram
            clock = iter(range(100, 10_000, 10))  # every poll is past the 1 s floor: no floor sleeps
            gg.time.monotonic = lambda: float(next(clock))
            # Optionally the watchdog takes one sample during every cooldown wait.
            gg.time.sleep = (lambda s: g._poll_and_record("watchdog")) if poll_on_sleep else (lambda s: None)
            return g, temp_q, ram_q

        # RAM only: a 53 GiB watchdog sample, then fresh reads 51 (< pace) -> 50.0 (== resume) -> 49.9.
        g, temp_q, ram_q = guard([60.0], [53.0, 51.0, 50.0, 49.9, 51.0], poll_on_sleep=False)
        g._poll_and_record("watchdog")
        g.pace(sleep_s=2.0, max_wait_s=20.0)  # 51 alone would not pace: the latch forces the cooldown
        self.assertEqual((g.cooldown_pauses, ram_q), (1, [51.0]))  # 50.0 never resumed; 49.9 did
        self.assertEqual((g._latched_hot, g._latched_full), (False, False))
        g.pace(sleep_s=2.0, max_wait_s=20.0)  # cleared latch: a fresh 51 GiB below pace no longer pauses
        self.assertEqual((g.cooldown_pauses, temp_q, ram_q), (1, [], []))

        # Thermal + RAM latched together by one watchdog sample; a later watchdog sample re-latches RAM
        # while pace() is mid-read, so that check must not clear even though its own reads are cool.
        temps = [75.0, 73.0, 72.0, 71.9, 71.5, 71.0, 71.0]
        rams = [53.0,  # watchdog: both latch (75 C >= 74 C soft, 53 GiB >= 52 GiB pace)
                51.0, 51.0,  # pace_check 75 C / 51 GiB; watchdog 73 C / 51 GiB
                49.9, 49.0,  # wait 1: 73 C still hot; watchdog 72.0 C
                49.9, 49.0,  # wait 2: 72.0 C == resume, not cooled; watchdog 71.9 C
                50.0, 49.0,  # wait 3: 50.0 GiB == resume, not cooled; watchdog 71.5 C
                mid_read, 53.0, 49.5,  # wait 4: 71.5 C / 49.5 GiB, but a 71.0 C / 53 GiB sample landed mid-read
                49.0, 49.5]  # watchdog 71.0 C / 49 GiB; wait 5: confirmed strictly below both resumes
        g, temp_q, ram_q = guard(temps, rams, poll_on_sleep=True)
        g._poll_and_record("watchdog")
        self.assertEqual((g._latched_hot, g._latched_full), (True, True))
        g.pace(sleep_s=2.0, max_wait_s=20.0)
        self.assertEqual((g.cooldown_pauses, g._latched_hot, g._latched_full), (1, False, False))
        self.assertEqual((temp_q, ram_q), ([], []))  # cooled only at wait 5, after every scripted read
        self.assertIsNone(g._trip_reason)

        # RAM 53 -> fresh 49 -> recorded 51 (>= resume, < pace) before the final lock, in BOTH record orders:
        # mid_read records 51 before pace notes its 49; the cutoff hook records 51 just after that note.
        for rams, hook in (([53.0, mid_read, 51.0, 49.0, 49.0], False), ([53.0, 49.0, 51.0, 49.0], True)):
            g, temp_q, ram_q = guard([60.0, 60.0], rams, poll_on_sleep=False)
            if hook:
                fire, cutoff = [lambda: g._poll_and_record("watchdog")], g._ram_cutoff
                g._ram_cutoff = lambda v, label: (cutoff(v, label), label.startswith("pace") and fire and fire.pop()())
            g._poll_and_record("watchdog")
            g.pace(sleep_s=2.0, max_wait_s=20.0)  # pace_check must not clear; wait 1 (49.0) confirms
            self.assertEqual((g.cooldown_pauses, g._latched_full, temp_q, ram_q), (1, False, [], []))

        # A NaN-RAM watchdog trip that lands mid-cooldown (after pace's checkpoint) never lets pace() return.
        g, temp_q, ram_q = guard([60.0, 60.0], [53.0, 51.0, mid_read, float("nan"), 49.0], poll_on_sleep=False)
        g._poll_and_record("watchdog")
        with self.assertRaisesRegex(RuntimeError, "Watchdog tripped during 'pace_cool_wait'.*Invalid host RAM"):
            g.pace(sleep_s=2.0, max_wait_s=20.0)
        self.assertEqual((g._latched_full, temp_q, ram_q), (True, [], []))

    # ---- regression: serialized poll transaction + sticky failures ------------------------------
    def test_forced_poll_cannot_overtake_inflight_watchdog_trip(self) -> None:
        g, q, r = self._guard(supervised=True, max_ram_gib=16.0)
        q.side_effect = lambda **_: self._tel()  # fresh perf_counter timestamp per physical poll
        entered, gate = threading.Event(), threading.Event()

        def ram() -> float:  # the watchdog poll blocks between telemetry read and trip publication
            if not entered.is_set():
                entered.set()
                gate.wait(5.0)
                return 20.0
            return 8.0

        r.side_effect = ram
        errs: list[BaseException] = []

        def forced() -> None:
            try:
                g.checkpoint("forced", force_poll=True)
            except BaseException as exc:
                errs.append(exc)

        wd = threading.Thread(target=g._poll_and_record, args=("watchdog",), kwargs={"check_deadline": True})
        wd.start()
        self.assertTrue(entered.wait(5.0))
        fc = threading.Thread(target=forced)
        fc.start()
        fc.join(0.2)
        self.assertTrue(fc.is_alive())  # queued behind the in-flight transaction, not overtaking it
        self.assertEqual(q.call_count, 1)
        gate.set()
        wd.join(5.0)
        fc.join(5.0)
        self.assertEqual(len(errs), 1)
        self.assertIn("Host RAM cutoff at 'watchdog'", str(errs[0]))
        self.assertEqual((q.call_count, r.call_count, len(g.samples)), (1, 1, 1))  # no poll after the trip

    def test_forced_poll_and_pace_ram_failures_latch_sticky_trip(self) -> None:
        g, q, _ = self._guard(supervised=True)
        g.checkpoint("seed", force_poll=True)  # a fresh cached sample exists
        q.side_effect = RuntimeError("smi gone")
        with self.assertRaisesRegex(RuntimeError, "smi gone"):
            g.checkpoint("forced", force_poll=True)
        with self.assertRaisesRegex(RuntimeError, "Watchdog tripped before 'cached'.*smi gone"):
            g.checkpoint("cached")
        g, _, _ = self._guard(ram=[8.0, 17.0], supervised=True, max_ram_gib=16.0, pace_ram_gib=12.0, resume_ram_gib=10.0)
        g.checkpoint("seed", force_poll=True)
        with self.assertRaisesRegex(RuntimeError, "Host RAM cutoff at 'pace_check'"):
            g.pace()
        with self.assertRaisesRegex(RuntimeError, "Watchdog tripped before 'cached'.*Host RAM cutoff"):
            g.checkpoint("cached")
        g, _, _ = self._guard(ram=[8.0, OSError("no meminfo")], supervised=True, max_ram_gib=16.0,
                              pace_ram_gib=12.0, resume_ram_gib=10.0)
        g.checkpoint("seed", force_poll=True)
        with self.assertRaisesRegex(RuntimeError, "RAM telemetry unavailable at 'pace_check'"):
            g.pace()
        with self.assertRaisesRegex(RuntimeError, "Watchdog tripped"):
            g.checkpoint("cached")

    def test_watchdog_wait_exception_latches_trip(self) -> None:
        g, q, _ = self._guard(supervised=True)
        g.checkpoint("seed", force_poll=True)
        g._stop_evt = SimpleNamespace(wait=Mock(side_effect=OverflowError("timeout value is too large")))
        g._watchdog_loop()  # must not escape; latches instead
        self.assertIn("OverflowError", g._trip_reason)
        with self.assertRaisesRegex(RuntimeError, "Watchdog tripped"):
            g.checkpoint("cached")
        self.assertEqual(q.call_count, 1)

    # ---- shared bridge lease ------------------------------------------------------------------
    def _bridge(self) -> tuple[Path, Path, Path]:
        leases = self.tmp / "leases"
        leases.mkdir()
        own, peer = leases / "own_gpu.json", leases / "peer_gpu.json"
        own.write_text(json.dumps({"agent": "own-agent", "project": "Own", "state": "idle", "status": "idle",
                                   "owner_token": None, "task": "idle"}), encoding="utf-8")
        peer.write_text(json.dumps({"project": "Peer", "state": "idle", "status": "idle"}), encoding="utf-8")
        os.environ.update({"ATLAS_GPU_BRIDGE_LEASES_DIR": str(leases), "ATLAS_GPU_LEASE_NAME": own.name})
        apps = patch.object(gg, "_verify_no_foreign_compute_apps", Mock(return_value=None))
        self.compute_apps = apps.start()
        self.addCleanup(apps.stop)
        return leases, own, peer

    def _assert_idle(self, lease: Path) -> dict:
        rec = json.loads(lease.read_text(encoding="utf-8"))
        self.assertEqual((rec["state"], rec["status"], rec.get("owner_token")), ("idle", "idle", None))
        return rec

    def test_cuda_admission_requires_free_lease_and_resolves_requested_ordinal(self) -> None:
        lock = self.tmp / "local" / ".gpu_job.lock"
        resolve = Mock(return_value=3)
        current = Mock(return_value=1)  # torch's current CUDA device is NOT 0
        fake_torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True, current_device=current))
        with patch.object(gg, "GPU_LOCK", lock), patch.object(gg, "resolve_nvidia_smi_index", resolve), \
                patch.dict(sys.modules, {"torch": fake_torch}):
            with gg.cuda_admission("cpu") as idx:  # CPU never touches the lease, torch or nvidia-smi
                self.assertIsNone(idx)
            self.assertFalse(lock.exists())
            with self.assertRaisesRegex(RuntimeError, "bridge lease coordination required"):
                with gg.cuda_admission("cuda:1"):  # absent lease config
                    self.fail("body must not run")
            self._bridge()
            with gg._exclusive_gpu_lock(lock):
                with self.assertRaisesRegex(RuntimeError, "Another GPU job already holds"):
                    with gg.cuda_admission("cuda:1"):  # occupied lease
                        self.fail("body must not run")
            resolve.assert_not_called()  # no CUDA context before admission
            with gg.cuda_admission("cuda:1") as idx:
                self.assertEqual(idx, 3)
            resolve.assert_called_once_with(1)  # the requested ordinal, never a hardcoded 0
            with self.assertRaisesRegex(RuntimeError, "Another GPU job already holds"):
                with gg._exclusive_gpu_lock(lock), gg.cuda_admission("cuda"):
                    self.fail("body must not run")
            current.assert_not_called()  # bare "cuda" never queries torch before admission
            with gg.cuda_admission("cuda") as idx:
                self.assertEqual(idx, 3)
            resolve.assert_called_with(1)  # bare "cuda" follows torch.cuda.current_device(), not a hardcoded 0
            with gg.cuda_admission("cuda:0"):
                pass
            resolve.assert_called_with(0)  # an explicit cuda:0 stays 0
            with self.assertRaises(ValueError):
                with gg.cuda_admission("cuda:x"):
                    self.fail("body must not run")

    def test_bridge_disabled_and_invalid_configuration(self) -> None:
        lock = self.tmp / "local" / ".gpu_job.lock"
        with self.assertRaisesRegex(RuntimeError, "bridge lease coordination required.*fail-closed"):
            with gg._exclusive_gpu_lock(lock):  # missing bridge config never silently bypasses the lease
                self.fail("body must not run")
        self.assertEqual(list(self.tmp.rglob("*")), [])  # refused before touching the local lock
        for _ in range(2):  # explicit local-only mode: exclusive, then re-acquirable
            with gg._exclusive_gpu_lock(lock, require_bridge=False):
                with self.assertRaisesRegex(RuntimeError, "Another GPU job already holds"):
                    with gg._exclusive_gpu_lock(lock, require_bridge=False):
                        pass
        self.assertEqual(sorted(p.name for p in self.tmp.rglob("*")), [".gpu_job.lock", "local"])
        leases, own, _ = self._bridge()
        bad_envs = [
            {"ATLAS_GPU_LEASE_NAME": None}, {"ATLAS_GPU_BRIDGE_LEASES_DIR": None},
            {"ATLAS_GPU_BRIDGE_LEASES_DIR": "  "}, {"ATLAS_GPU_LEASE_NAME": ""},
            {"ATLAS_GPU_BRIDGE_LEASES_DIR": "relative/leases"},
            {"ATLAS_GPU_BRIDGE_LEASES_DIR": str(self.tmp / "missing")},
            {"ATLAS_GPU_BRIDGE_LEASES_DIR": str(own)},
            {"ATLAS_GPU_LEASE_NAME": "../own_gpu.json"}, {"ATLAS_GPU_LEASE_NAME": "sub/own_gpu.json"},
            {"ATLAS_GPU_LEASE_NAME": "own_gpu.txt"}, {"ATLAS_GPU_LEASE_NAME": "yield_request.json"},
            {"ATLAS_GPU_LEASE_NAME": "absent_gpu.json"},
        ]
        for env in bad_envs:
            with self.subTest(env=env), patch.dict(os.environ):
                for k, v in env.items():
                    os.environ.pop(k) if v is None else os.environ.__setitem__(k, v)
                with self.assertRaisesRegex(RuntimeError, "fail-closed"):
                    with gg._exclusive_gpu_lock(lock):
                        self.fail("body must not run")
        with gg._exclusive_gpu_lock(lock):  # nothing leaked: local lock + lease still usable
            pass
        self._assert_idle(own)

    def test_bridge_contention_peer_state_and_queue(self) -> None:
        leases, own, peer = self._bridge()
        lock = self.tmp / ".gpu_job.lock"
        with gg._os_file_lock(leases / "gpu_lease.lock"):
            with self.assertRaisesRegex(RuntimeError, "Another GPU job already holds .*gpu_lease.lock"):
                with gg._exclusive_gpu_lock(lock):
                    pass
        with gg._exclusive_gpu_lock(lock):  # contention released the local lock too
            pass
        queue = leases / "queue"
        queue.mkdir()
        yreq = leases / "yield_request.json"
        blocked = [
            (peer, {"project": "Peer", "state": "busy", "status": "busy"}),
            (peer, {"project": "Peer", "state": "idle", "status": "busy"}),
            (peer, {"project": "Peer", "state": "idle", "status": None}),
            (peer, {"project": "Peer"}),
            (peer, "{not json"), (peer, "[]"),
            (yreq, {"project": "Peer", "state": "active"}), (yreq, "{"),
            (queue / "a.json", {"project": "Peer", "enqueued_at": "2026-01-01T00:00:00Z"}),
        ]
        allowed = [
            (peer, {"project": "Peer", "state": "idle"}),
            (yreq, {"project": "Own", "state": "active"}), (yreq, {"project": "Peer", "state": "idle"}),
            (queue / "a.json", {"project": "Peer", "state": "done", "enqueued_at": "2026-01-01T00:00:00Z"}),
            (queue / "a.json", {"project": "Own", "enqueued_at": "2026-01-01T00:00:00Z"}),
        ]
        (queue / "b.json").write_text(json.dumps({"project": "Own", "enqueued_at": "2026-01-02T00:00:00Z"}))
        peer_idle = peer.read_text(encoding="utf-8")
        for path, body, ok in [(p, b, False) for p, b in blocked] + [(p, b, True) for p, b in allowed]:
            with self.subTest(path=path.name, body=body):
                path.write_text(body if isinstance(body, str) else json.dumps(body), encoding="utf-8")
                if ok:
                    with gg._exclusive_gpu_lock(lock):
                        self.assertEqual(json.loads(own.read_text(encoding="utf-8"))["state"], "busy")
                else:
                    with self.assertRaisesRegex(RuntimeError, "fail-closed"):
                        with gg._exclusive_gpu_lock(lock):
                            self.fail("body must not run")
                self._assert_idle(own)
                peer.write_text(peer_idle, encoding="utf-8")
                for extra in (yreq, queue / "a.json"):
                    extra.unlink(missing_ok=True)
        # Real-format records: display-name lease vs slug tickets/yield requests, integer enqueued_ns, no "lease" key.
        (queue / "b.json").unlink()
        own.write_text(json.dumps({"project": "Latent-Space-Reasoning", "state": "idle", "status": "idle"}),
                       encoding="utf-8")
        mine = {"project": "latent_space_reasoning", "enqueued_ns": 1000, "created_utc": "2026-12-17T00:00:00Z"}
        (queue / "a_own.json").write_text(json.dumps(mine), encoding="utf-8")
        ran = []
        for with_yield in (False, True):  # (a) own ticket at the head (queue alone, then + own yield request): admits
            if with_yield:
                yreq.write_text(json.dumps({"project": "latent_space_reasoning", "state": "active"}),
                                encoding="utf-8")
            with gg._exclusive_gpu_lock(lock):
                ran.append(json.loads(own.read_text(encoding="utf-8"))["state"])
            self._assert_idle(own)
        self.assertEqual(ran, ["busy", "busy"])
        yreq.unlink()
        (queue / "z_foreign.json").write_text(json.dumps({"project": "other_project", "enqueued_ns": 900}),
                                              encoding="utf-8")
        with self.assertRaisesRegex(RuntimeError, "z_foreign.json belongs to 'other_project'"):  # (b) older foreign
            with gg._exclusive_gpu_lock(lock):
                self.fail("body must not run")
        self._assert_idle(own)

    def test_bridge_malformed_queue_is_never_an_empty_queue(self) -> None:
        leases, own, _ = self._bridge()
        lock, queue = self.tmp / ".gpu_job.lock", leases / "queue"

        def refused(pattern: str) -> None:
            with self.assertRaisesRegex(RuntimeError, pattern):
                with gg._exclusive_gpu_lock(lock):
                    self.fail("body must not run")
            self._assert_idle(own)

        with gg._exclusive_gpu_lock(lock):  # no queue at all: nothing is waiting
            pass
        for body in ("{not json", "[]", ""):  # a regular file where the ticket directory belongs
            with self.subTest(queue_file=body):
                queue.write_text(body, encoding="utf-8")
                refused("queue is unreadable.*fail-closed")
        queue.unlink()
        queue.mkdir()
        with gg._exclusive_gpu_lock(lock):  # an empty, listable queue admits
            pass
        real_listdir, real_scandir = os.listdir, os.scandir

        def deny(real):
            def call(path="."):
                if Path(path) == queue:
                    raise PermissionError("denied")
                return real(path)
            return call

        with patch("os.listdir", deny(real_listdir)), patch("os.scandir", deny(real_scandir)):
            refused("queue is unreadable.*denied")
        ticket = queue / "t.json"
        for body in ("", "{not json", "[]", "null", '"done"'):
            with self.subTest(ticket=body):
                ticket.write_text(body, encoding="utf-8")
                refused("t.json .*fail-closed")
        ticket.unlink()
        with gg._exclusive_gpu_lock(lock):
            pass
        self._assert_idle(own)

    def test_bridge_atomic_claim_rollback_and_token_safe_release(self) -> None:
        leases, own, peer = self._bridge()
        lock = self.tmp / ".gpu_job.lock"
        with gg._exclusive_gpu_lock(lock):
            raw = own.read_bytes()
            rec = json.loads(raw.decode("utf-8"))
            self.assertFalse(raw.startswith(b"\xef\xbb\xbf"))
            self.assertEqual((rec["state"], rec["status"], rec["mode"], rec["pid"]), ("busy", "busy", "gpu", os.getpid()))
            self.assertTrue(rec["owner_token"])
            self.assertEqual((rec["project"], rec["agent"]), ("Own", "own-agent"))
        rec = self._assert_idle(own)
        self.assertEqual((rec["project"], rec["agent"], rec["pid"]), ("Own", "own-agent", None))
        with self.assertRaisesRegex(ValueError, "body boom"):  # body exception surfaces, lease still released
            with gg._exclusive_gpu_lock(lock):
                raise ValueError("body boom")
        self._assert_idle(own)
        foreign = {"project": "Own", "state": "busy", "status": "busy", "owner_token": "foreign"}
        for body_exc in (None, ValueError("body boom")):  # never overwrite a lease another owner took over
            with self.subTest(body_exc=body_exc):
                with self.assertRaisesRegex(type(body_exc) if body_exc else RuntimeError,
                                            "body boom" if body_exc else "foreign lease left untouched"):
                    with gg._exclusive_gpu_lock(lock):
                        own.write_text(json.dumps(foreign), encoding="utf-8")
                        if body_exc:
                            raise body_exc
                self.assertEqual(json.loads(own.read_text(encoding="utf-8"))["owner_token"], "foreign")
                own.write_text(json.dumps({"project": "Own", "state": "idle", "status": "idle"}), encoding="utf-8")
        real_write = gg._write_lease

        def racing_write(path: Path, rec: dict, token, **kw) -> None:  # a non-cooperating peer turns busy mid-claim
            real_write(path, rec, token, **kw)
            if token:
                peer.write_text(json.dumps({"project": "Peer", "state": "busy", "status": "busy"}), encoding="utf-8")

        with patch.object(gg, "_write_lease", racing_write):
            with self.assertRaisesRegex(RuntimeError, "peer_gpu.json is not idle"):
                with gg._exclusive_gpu_lock(lock):
                    self.fail("body must not run")
        self._assert_idle(own)  # token-safe rollback
        peer.write_text(json.dumps({"project": "Peer", "state": "idle", "status": "idle"}), encoding="utf-8")
        with patch.object(gg.os, "replace", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(RuntimeError, "Atomic write .* failed"):
                with gg._exclusive_gpu_lock(lock):
                    self.fail("body must not run")
        self._assert_idle(own)
        self.assertEqual(sorted(p.name for p in leases.iterdir()), ["gpu_lease.lock", "own_gpu.json", "peer_gpu.json"])
        with gg._exclusive_gpu_lock(lock):  # both OS locks were released on every path
            pass

    def test_bridge_claim_verify_release_recheck_and_compute_apps(self) -> None:
        leases, own, _ = self._bridge()
        base = json.loads(own.read_text(encoding="utf-8"))
        gg._write_lease(own, base, "tok")
        gg._bridge_verify(leases, own.name, "tok")  # busy + our token + our pid
        for bad in ({"state": "idle", "status": "idle"}, {"state": "idle"}, {"status": "idle"}, {"pid": os.getpid() + 1},
                    {"owner_token": "other"}):
            with self.subTest(bad=bad):
                busy = json.loads(own.read_text(encoding="utf-8"))
                own.write_text(json.dumps({**busy, **bad}), encoding="utf-8")
                with self.assertRaisesRegex(RuntimeError, "not busy under our owner_token/pid"):
                    gg._bridge_verify(leases, own.name, "tok")
                gg._write_lease(own, base, "tok")
        real_fsync, foreign = os.fsync, {"project": "Own", "state": "busy", "status": "busy", "owner_token": "foreign"}

        def takeover_fsync(fd: int) -> None:  # a foreign owner claims the lease between fsync and os.replace
            real_fsync(fd)
            own.write_text(json.dumps(foreign), encoding="utf-8")

        with patch.object(gg.os, "fsync", takeover_fsync):
            err = gg._bridge_release(leases, own.name, "tok")
        self.assertRegex(err, "foreign lease left untouched")
        self.assertEqual(json.loads(own.read_text(encoding="utf-8"))["owner_token"], "foreign")
        self.assertEqual(sorted(p.name for p in leases.iterdir()), ["own_gpu.json", "peer_gpu.json"])  # temp gone
        own.write_text(json.dumps(base), encoding="utf-8")
        # Foreign GPU compute process: claim refused under the bridge before the lease is ever published busy.
        lock = self.tmp / ".gpu_job.lock"
        self.compute_apps.side_effect = RuntimeError("Foreign GPU compute process pid=1 is running (fail-closed).")
        with self.assertRaisesRegex(RuntimeError, "Foreign GPU compute process"):
            with gg._exclusive_gpu_lock(lock):
                self.fail("body must not run")
        self._assert_idle(own)
        for k in _GG_ENV[3:]:
            os.environ.pop(k)
        with gg._exclusive_gpu_lock(lock, require_bridge=False):  # explicit local-only: never queries compute apps
            pass
        self.assertEqual(self.compute_apps.call_count, 1)

    def test_verify_no_foreign_compute_apps_parsing(self) -> None:
        me = os.getpid()
        for apps_out, gpu_out in (
            ("", "0, 0\n"),
            ("\n", "0, 0\n"),
            (f"{me}, 0\n", "0, 0\n"),
        ):
            with self.subTest(apps=apps_out, gpu=gpu_out), patch.object(
                gg.subprocess, "check_output", side_effect=[apps_out, gpu_out]
            ):
                gg._verify_no_foreign_compute_apps()
        # Windows WDDM [N/A] hook allowed ONLY on os.name == 'nt' when GPU is 0 MiB / 0%; rejected on POSIX!
        with patch.object(gg.os, "name", "nt"), patch.object(
            gg.subprocess, "check_output", side_effect=[f"{me + 1}, [N/A]\n", "0, 0\n"]
        ):
            gg._verify_no_foreign_compute_apps()
        with patch.object(gg.os, "name", "posix"), patch.object(
            gg.subprocess, "check_output", side_effect=[f"{me + 1}, [N/A]\n", "0, 0\n"]
        ):
            with self.assertRaisesRegex(RuntimeError, "Foreign GPU compute process"):
                gg._verify_no_foreign_compute_apps()
        for apps_out, gpu_out, msg in (
            (f"{me + 1}, 512\n", "0, 0\n", "Foreign GPU compute process"),
            (f"{me + 1}, [N/A]\n", "128, 0\n", "Foreign GPU compute process"),
            (f"{me + 1}, [N/A]\n", "0, 5\n", "Foreign GPU compute process"),
            ("", "512, 0\n", "GPU is not exclusive"),
            ("[N/A]\n", "0, 0\n", "Unparseable"),
            ("+5, 0\n", "0, 0\n", "Unparseable"),
            ("No running processes found\n", "0, 0\n", "Unparseable"),
            ("", "bad\n", "Unparseable"),
        ):
            with self.subTest(apps=apps_out, gpu=gpu_out), patch.object(
                gg.subprocess, "check_output", side_effect=[apps_out, gpu_out]
            ):
                with self.assertRaisesRegex(RuntimeError, msg):
                    gg._verify_no_foreign_compute_apps()
        with patch.object(gg.subprocess, "check_output", side_effect=FileNotFoundError("nvidia-smi")):
            with self.assertRaisesRegex(RuntimeError, "compute-apps query failed"):
                gg._verify_no_foreign_compute_apps()

    def test_ticket_order_iso_nanoseconds_and_malformed(self) -> None:
        head = lambda *ts: min(ts, key=gg._ticket_order)[1]  # noqa: E731
        self.assertEqual(head(({"created_utc": "2026-01-01T00:00:00.500Z"}, "a.json"),
                              ({"created_utc": "2026-01-01T00:00:00Z"}, "b.json")), "b.json")
        whole_s = 1_767_225_600 * 10**9  # 2026-01-01T00:00:00Z in epoch ns
        self.assertEqual(gg._ticket_order(({"enqueued_at": "2026-01-01T00:00:00Z"}, "x")), (1, whole_s, "x"))
        self.assertEqual(gg._ticket_order(({"created_at": "2026-01-01T00:00:00"}, "x")), (1, whole_s, "x"))  # naive=UTC
        self.assertEqual(gg._ticket_order(({"created_utc": "2026-01-01T01:00:00+01:00"}, "x")), (1, whole_s, "x"))
        self.assertEqual(head(({"enqueued_ns": whole_s + 1}, "a.json"),
                              ({"created_utc": "2026-01-01T00:00:00Z"}, "b.json")), "b.json")  # same ns scale
        self.assertEqual(head(({"enqueued_ns": whole_s - 1}, "a.json"),
                              ({"created_utc": "2026-01-01T00:00:00Z"}, "b.json")), "a.json")
        self.assertEqual(head(({"created_utc": "2026-01-01T00:00:00.000000200Z"}, "a.json"),
                              ({"created_utc": "2026-01-01T00:00:00.000000100Z"}, "b.json")), "b.json")
        self.assertEqual(head(({"created_utc": "2026-01-01T00:00:00,000000200Z"}, "a.json"),
                              ({"created_utc": "2026-01-01T00:00:00.000000100+00"}, "b.json")), "b.json")
        self.assertEqual(head(({"created_utc": "2026-01-01T00:00:00Z"}, "a.json"), ({}, "b.json")), "b.json")
        for bad_ns in (None, "bad", -1, True, 1.5):
            with self.subTest(bad_ns=bad_ns), self.assertRaisesRegex(RuntimeError, "malformed enqueued_ns"):
                gg._ticket_order(({"enqueued_ns": bad_ns}, "t.json"))
        for bad in ("not-a-time", "  ", 12345, "2026-13-01T00:00:00Z", "2026-01-01T00:00:00,9,000000100Z",
                    "2026-01-01,000000100", "2026-01-01T00:00:00Z,000000100", "2026-01-01T00:00:00+01:00,000000100",
                    "2026-01-01T00:00:00+00:60", "2026-01-01T00:00:00+0199", "2026-01-01T00:00:00+24:00",
                    "2026-01-01T00:00:00.00000010\u0660Z"):
            with self.subTest(bad=bad), self.assertRaisesRegex(RuntimeError, "malformed timestamp .*fail-closed"):
                gg._ticket_order(({"created_utc": bad}, "t.json"))

    def test_sticky_admission_pace_timeout_nonfinite_soft_and_claim_recheck(self) -> None:
        # Rejected admission latches _trip_reason (sticky against subsequent cached checkpoint).
        g = gg.GpuThermalGuard(gpu_index=0, max_temp_c=74.0)
        with patch.object(gg, "query_gpu_telemetry", return_value=self._tel(78.0)):
            with self.assertRaisesRegex(RuntimeError, "thermal cutoff"):
                g.admit()
        with self.assertRaisesRegex(RuntimeError, "Watchdog tripped"):
            g.checkpoint("after_failed_admit")
        # Non-finite soft_temp_c in pace() raises ValueError (cannot bypass cooldown).
        g2 = gg.GpuThermalGuard(gpu_index=0, max_temp_c=74.0, soft_temp_c=70.0, resume_temp_c=65.0)
        self._supervise(g2)
        g2._append_sample_locked(self._tel(72.0))
        for bad_soft in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValueError):
                g2.pace(soft_temp_c=bad_soft, sleep_s=0.01, max_wait_s=0.02)
        # Cooldown timeout latches _trip_reason (sticky against subsequent cached checkpoint).
        with patch.object(gg.time, "sleep"):
            with self.assertRaisesRegex(RuntimeError, "failed to cool"):
                g2.pace(sleep_s=0.01, max_wait_s=0.02)
        with self.assertRaisesRegex(RuntimeError, "Watchdog tripped"):
            g2.checkpoint("after_pace_timeout")
        # Claim re-check catches intervening foreign claim during fsync (does not overwrite foreign lease).
        leases, own, _ = self._bridge()
        base = json.loads(own.read_text(encoding="utf-8"))
        real_fsync, foreign = os.fsync, {"project": "Other", "state": "busy", "status": "busy", "owner_token": "ext"}

        def claim_race(fd: int) -> None:
            real_fsync(fd)
            own.write_text(json.dumps(foreign), encoding="utf-8")

        with patch.object(gg.os, "fsync", claim_race):
            with self.assertRaisesRegex(RuntimeError, "became non-idle before claim"):
                gg._write_lease(own, base, "our_tok", expect_idle=True)
        self.assertEqual(json.loads(own.read_text(encoding="utf-8"))["owner_token"], "ext")


    def test_qwen_embedding_watchdog_trip_stops_remaining_batches(self) -> None:
        from atlas.benchmarks.qwen_embedding import embed_texts

        model = _FakeModel()
        model_ref = weakref.ref(model)
        checks = []

        def on_batch():
            checks.append(model.calls)
            raise RuntimeError("mock watchdog trip")

        caught = None
        try:
            embed_texts(
                ["one", "two", "three"],
                tokenizer=_FakeTokenizer(),
                model=model,
                torch=_fake_torch(),
                device="cpu",
                batch_size=1,
                max_length=8,
                query_side=False,
                query_instruction="test",
                progress_label="mock",
                on_batch=on_batch,
            )
        except RuntimeError as exc:
            caught = exc
        self.assertIsNotNone(caught)
        self.assertEqual(str(caught), "mock watchdog trip")
        self.assertEqual((model.calls, checks), (1, [1]))  # batches two and three never execute

        del model
        gc.collect()
        self.assertIsNotNone(caught.__traceback__)
        self.assertIsNone(model_ref())  # the live embed_texts traceback holds no model

    def _fake_benchmark_modules(self, model_refs, mask_refs=None, *, gate1=False, forward_refs=None):
        def from_pretrained(*args, **kwargs):
            model = _FakeModel(gate1=gate1, forward_refs=forward_refs)
            model_refs.append(weakref.ref(model))
            return model

        transformers = SimpleNamespace(
            AutoModel=SimpleNamespace(from_pretrained=from_pretrained),
            AutoTokenizer=SimpleNamespace(
                from_pretrained=lambda *args, **kwargs: _FakeTokenizer(mask_refs)
            ),
            __version__="mock",
        )
        return _fake_torch(normalize_fails=not gate1), transformers

    def _asserting_admission(self, model_refs, mask_refs=(), input_refs=(), hidden_refs=()):
        @contextlib.contextmanager
        def admission(device):
            try:
                yield 0
            finally:
                gc.collect()
                self.assertTrue(model_refs)
                for ref in (*model_refs, *mask_refs, *input_refs, *hidden_refs):
                    self.assertIsNone(ref())  # checked before cuda_admission releases its lock

        return admission

    def test_musique_builders_release_model_before_cuda_unlock(self) -> None:
        from atlas.benchmarks import embed_musique, embed_musique_train_corpus

        input_path = self.tmp / "input.jsonl"
        input_path.write_text("", encoding="utf-8")
        cases = (
            (
                "dev",
                embed_musique,
                patch.object(
                    embed_musique,
                    "_prepare_records",
                    return_value=(["doc"], ["text"], ["query"], ["question"], {}),
                ),
            ),
            (
                "train",
                embed_musique_train_corpus,
                patch.object(
                    embed_musique_train_corpus,
                    "_prepare_train_corpus",
                    return_value=(["doc"], ["text"], {}),
                ),
            ),
        )
        for name, module, preparer in cases:
            with self.subTest(name=name):
                model_refs = []
                torch, transformers = self._fake_benchmark_modules(model_refs)
                with preparer, patch.object(gg, "GpuThermalGuard", _FakeGuard), \
                        patch.object(gg, "cuda_admission", self._asserting_admission(model_refs)), \
                        patch.dict(sys.modules, {"torch": torch, "transformers": transformers}):
                    with self.assertRaisesRegex(RuntimeError, "mock normalize failure"):
                        module.build_cache(
                            input_path,
                            self.tmp / f"{name}.npz",
                            device="cuda",
                            batch_size=1,
                        )

    def test_nested_forward_releases_model_and_tensors_before_cuda_unlock(self) -> None:
        from atlas.benchmarks import embed_musique, embed_musique_train_corpus, gate1_multidomain

        input_path = self.tmp / "forward-input.jsonl"
        input_path.write_text("", encoding="utf-8")
        cases = (
            (
                "dev",
                embed_musique,
                patch.object(
                    embed_musique,
                    "_prepare_records",
                    return_value=(["doc"], ["text"], ["query"], ["question"], {}),
                ),
                False,
            ),
            (
                "train",
                embed_musique_train_corpus,
                patch.object(
                    embed_musique_train_corpus,
                    "_prepare_train_corpus",
                    return_value=(["doc"], ["text"], {}),
                ),
                False,
            ),
            ("gate1", gate1_multidomain, contextlib.nullcontext(), True),
        )
        for name, module, preparer, gate1 in cases:
            with self.subTest(name=name):
                model_refs, input_refs, hidden_refs = [], [], []
                torch, transformers = self._fake_benchmark_modules(
                    model_refs, gate1=gate1, forward_refs=(input_refs, hidden_refs)
                )
                with preparer, patch.object(gg, "GpuThermalGuard", _FakeGuard), \
                        patch.object(
                            gg,
                            "cuda_admission",
                            self._asserting_admission(model_refs, input_refs=input_refs, hidden_refs=hidden_refs),
                        ), patch.dict(sys.modules, {"torch": torch, "transformers": transformers}):
                    with self.assertRaisesRegex(RuntimeError, "mock forward failure"):
                        if gate1:
                            module._encode_musique_queries(
                                [{"question": "mock"}], Path("unused"), 2, "cuda"
                            )
                        else:
                            module.build_cache(
                                input_path,
                                self.tmp / f"forward-{name}.npz",
                                device="cuda",
                                batch_size=1,
                            )
                self.assertEqual(
                    (len(model_refs), len(input_refs), len(hidden_refs)),
                    (1, 1, 1),
                )

    def test_benchmarks_pace_host_ram_before_model_allocation(self) -> None:
        from atlas.benchmarks import embed_musique, embed_musique_train_corpus, gate1_multidomain

        path = self.tmp / "pace-input.jsonl"
        path.write_text("", encoding="utf-8")
        out = self.tmp / "pace.npz"
        cases = (
            ("dev", patch.object(embed_musique, "_prepare_records", return_value=([], [], [], [], {})),
             lambda: embed_musique.build_cache(path, out, device="cuda")),
            ("train", patch.object(embed_musique_train_corpus, "_prepare_train_corpus", return_value=([], [], {})),
             lambda: embed_musique_train_corpus.build_cache(path, out, device="cuda")),
            ("gate1", contextlib.nullcontext(),
             lambda: gate1_multidomain._encode_musique_queries([], Path("unused"), 2, "cuda")),
        )
        # Host-RAM reads: admission, forced pre-load poll, then pace(). (rams, expected error, model loads)
        sequences = (([49.0, 53.0, 51.0, 49.0], "mock allocation", 1),  # 51 GiB is still >= the 50 GiB resume
                     ([49.0, 56.0], "Host RAM cutoff", 0), ([49.0, 53.0, 56.0], "Host RAM cutoff", 0))
        for name, preparer, run in cases:
            for rams, error, loads in sequences:
                with self.subTest(name=name, rams=rams):
                    _, _, ram = self._guard(ram=list(rams))
                    reads_at_load: list[int] = []

                    def load(*args, **kwargs):
                        reads_at_load.append(ram.call_count)
                        raise RuntimeError("mock allocation")

                    torch, transformers = self._fake_benchmark_modules([])
                    transformers.AutoModel.from_pretrained = load
                    with preparer, patch.object(gg.GpuThermalGuard, "_watchdog_loop", lambda self: self._stop_evt.wait()), \
                            patch.object(gg, "cuda_admission", lambda device: contextlib.nullcontext(0)), \
                            patch.dict(sys.modules, {"torch": torch, "transformers": transformers}), \
                            self.assertRaisesRegex(RuntimeError, error):
                        run()
                    self.assertEqual(reads_at_load, [len(rams)] * loads)

    def test_gate1_releases_model_and_mask_before_cuda_unlock(self) -> None:
        from atlas.benchmarks import gate1_multidomain

        model_refs, mask_refs = [], []
        torch, transformers = self._fake_benchmark_modules(model_refs, mask_refs, gate1=True)
        with patch.object(gg, "GpuThermalGuard", _FakeGuard), \
                patch.object(gg, "cuda_admission", self._asserting_admission(model_refs, mask_refs)), \
                patch.dict(sys.modules, {"torch": torch, "transformers": transformers}):
            with self.assertRaisesRegex(RuntimeError, "mock pooling failure"):
                gate1_multidomain._encode_musique_queries(
                    [{"question": "mock"}], Path("unused"), 2, "cuda"
                )
        self.assertEqual(len(mask_refs), 1)


if __name__ == "__main__":
    unittest.main()
