"""Hardware thermal, power, VRAM, and host-RAM safety supervisor for local GPU runs (fail-closed).

- Rejects invalid config (max_temp_c > 76.0, max_burst_seconds <= 0, non-finite temps, bad poll/RAM thresholds).
- Every physical poll (nvidia-smi + Win32 AC status + host RAM) is one serialized <= 1 Hz transaction that
  records its sample and publishes any trip atomically; every safety failure latches a sticky trip.
- Requires AC online and temp < max_temp_c at admission and every checkpoint; host-RAM cutoff and pacing
  hysteresis are always on: ctor args or ATLAS_GPU_*_RAM_GIB env vars, else the workstation defaults
  (56 GiB abort / 52 GiB pace / 50 GiB resume). Tracks power, peaks, and estimated joules.
- Owns the cross-process exclusive GPU job lock (`GPU_LOCK`, `_exclusive_gpu_lock`; launchers enter it via
  `cuda_admission(device)`, which also resolves the requested ordinal), coordinated by default
  with the shared lease directory (ATLAS_GPU_BRIDGE_LEASES_DIR + ATLAS_GPU_LEASE_NAME; missing config fails
  closed); bridge mode also refuses to start while any foreign process holds a GPU compute context.
"""
from __future__ import annotations

from collections import deque
import contextlib
import ctypes
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Iterator
import uuid

GPU_LOCK = Path(__file__).resolve().parents[1] / "data_local" / ".gpu_job.lock"
_PROC_MEMINFO = "/proc/meminfo"
_IS_DARWIN = sys.platform == "darwin"
_RAM_ENV = {"max": "ATLAS_GPU_MAX_RAM_GIB", "pace": "ATLAS_GPU_PACE_RAM_GIB", "resume": "ATLAS_GPU_RESUME_RAM_GIB"}
# Workstation host-RAM thresholds (GiB) used when no ctor arg or env var sets any of them.
WORKSTATION_RAM_GIB = {"max": 56.0, "pace": 52.0, "resume": 50.0}
HOST_RAM_RESERVE_BYTES = 2 * 2**30  # physical RAM every admitted host allocation must leave free
_BRIDGE_DIR_ENV = "ATLAS_GPU_BRIDGE_LEASES_DIR"
_LEASE_NAME_ENV = "ATLAS_GPU_LEASE_NAME"
_YIELD_FILE = "yield_request.json"
_INACTIVE_STATES = frozenset({"idle", "done", "cleared", "cancelled", "released", "expired"})


class _SYSTEM_POWER_STATUS(ctypes.Structure):
    _fields_ = [(f, ctypes.c_byte) for f in ("ACLineStatus", "BatteryFlag", "BatteryLifePercent", "SystemStatusFlag")] + [
        ("BatteryLifeTime", ctypes.c_ulong), ("BatteryFullLifeTime", ctypes.c_ulong)]


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + [
        (f, ctypes.c_ulonglong) for f in ("ullTotalPhys", "ullAvailPhys", "ullTotalPageFile", "ullAvailPageFile",
                                          "ullTotalVirtual", "ullAvailVirtual", "ullAvailExtendedVirtual")]


@dataclass(frozen=True)
class GpuTelemetry:
    timestamp: float
    gpu_index: int
    name: str
    temp_c: float
    power_w: float
    vram_used_mib: float
    vram_total_mib: float
    ac_online: bool | None
    power_missing: bool = False


def query_ac_online() -> bool | None:
    """Return True iff Windows reports AC power connected via Win32 GetSystemPowerStatus."""
    try:
        st = _SYSTEM_POWER_STATUS()
        if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(st)):
            return None
        return {1: True, 0: False}.get(st.ACLineStatus)
    except Exception:
        return None


def _darwin_ram_bytes() -> tuple[int, int]:
    """(total, available) host RAM bytes on macOS from sysctl (fail-closed). macOS keeps few pages free, so
    available counts free, purgeable and file-backed pages: memory it reclaims without compressing or swapping."""
    libc = ctypes.CDLL(None, use_errno=True)

    def read(name: str) -> int:
        # Zeroed 8-byte buffer: a 4-byte counter fills its low bytes (macOS is little-endian).
        value, size = ctypes.c_uint64(0), ctypes.c_size_t(8)
        rc = libc.sysctlbyname(name.encode("ascii"), ctypes.byref(value), ctypes.byref(size), None, ctypes.c_size_t(0))
        if rc != 0 or size.value not in (4, 8):
            raise RuntimeError(f"sysctl {name} unreadable (fail-closed).")
        return int(value.value)

    page, total = read("vm.pagesize"), read("hw.memsize")
    available = page * sum(read(f"vm.page_{k}_count") for k in ("free", "purgeable", "pageable_external"))
    if page <= 0 or total <= 0 or not 0 <= available <= total:
        raise RuntimeError(f"Invalid macOS RAM reading: total {total}, available {available} bytes (fail-closed).")
    return total, available


def _host_ram_used_gib() -> float:
    """Host physical RAM in use (GiB): Win32 GlobalMemoryStatusEx, macOS sysctl or /proc/meminfo (fail-closed)."""
    if os.name == "nt":
        st = _MEMORYSTATUSEX()
        st.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            raise RuntimeError("GlobalMemoryStatusEx failed (fail-closed).")
        used = (int(st.ullTotalPhys) - int(st.ullAvailPhys)) / 2**30
    elif _IS_DARWIN:
        total, available = _darwin_ram_bytes()
        used = (total - available) / 2**30
    else:
        kib: dict[str, int] = {}
        with open(_PROC_MEMINFO, encoding="ascii") as fh:
            for line in fh:
                key, _, rest = line.partition(":")
                if key in ("MemTotal", "MemAvailable"):
                    kib[key] = int(rest.split()[0])
        if len(kib) != 2:
            raise RuntimeError(f"{_PROC_MEMINFO} lacks MemTotal/MemAvailable (fail-closed).")
        used = (kib["MemTotal"] - kib["MemAvailable"]) / 2**20
    if not math.isfinite(used) or used < 0.0:
        raise RuntimeError(f"Invalid host RAM reading {used!r} GiB (fail-closed).")
    return used


def _host_ram_available_gib() -> float:
    """Host physical RAM available for a new allocation (GiB); unreadable telemetry fails closed."""
    if os.name == "nt":
        st = _MEMORYSTATUSEX()
        st.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            raise RuntimeError("GlobalMemoryStatusEx failed (fail-closed).")
        available = int(st.ullAvailPhys) / 2**30
    elif _IS_DARWIN:
        available = _darwin_ram_bytes()[1] / 2**30
    else:
        kib: dict[str, int] = {}
        with open(_PROC_MEMINFO, encoding="ascii") as fh:
            for line in fh:
                key, _, rest = line.partition(":")
                if key == "MemAvailable":
                    kib[key] = int(rest.split()[0])
        if "MemAvailable" not in kib:
            raise RuntimeError(f"{_PROC_MEMINFO} lacks MemAvailable (fail-closed).")
        available = kib["MemAvailable"] / 2**20
    if not math.isfinite(available) or available < 0.0:
        raise RuntimeError(f"Invalid available host RAM reading {available!r} GiB (fail-closed).")
    return available


def admit_host_ram_allocation(nbytes: int, label: str, *, ceiling_gib: float | None = None) -> None:
    """Fail closed before a host allocation that would cross the workstation RAM ceiling, or leave less than
    `HOST_RAM_RESERVE_BYTES` of physical RAM available (on any host size, whatever `ceiling_gib`).

    `used` is sampled at the call site, so already-resident generations and caches are included. This
    is deliberately an allocation admission check, not a guarantee against unrelated concurrent growth.
    """
    if isinstance(nbytes, bool) or not isinstance(nbytes, int) or nbytes < 0:
        raise ValueError("host allocation size must be a non-negative integer byte count")
    ceiling = WORKSTATION_RAM_GIB["pace"] if ceiling_gib is None else float(ceiling_gib)
    if not math.isfinite(ceiling) or ceiling <= 0:
        raise ValueError("host RAM ceiling must be a finite positive GiB value")
    projected = _host_ram_used_gib() + nbytes / 2**30
    if not projected < ceiling:
        raise RuntimeError(f"projected host RAM {projected:.2f} GiB >= {ceiling:.2f} GiB before {label}; refusing")
    if nbytes == 0:
        return
    free_after = _host_ram_available_gib() * 2**30 - nbytes
    if not free_after >= HOST_RAM_RESERVE_BYTES:  # NaN refuses too
        raise RuntimeError(f"projected free host RAM {free_after / 2**30:.2f} GiB < "
                           f"{HOST_RAM_RESERVE_BYTES / 2**30:.2f} GiB reserve before {label}; refusing (fail-closed)")


def resolve_nvidia_smi_index(cuda_device: int = 0) -> int:
    """Resolve PyTorch CUDA device ordinal to exact nvidia-smi GPU index via UUID (fail-closed)."""
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available (fail-closed).")
    props = torch.cuda.get_device_properties(int(cuda_device))
    raw_uuid = str(getattr(props, "uuid", None) or "").strip().lower().removeprefix("gpu-").replace("-", "")
    if not raw_uuid:
        raise RuntimeError(f"CUDA device {cuda_device} has no UUID (fail-closed).")
    out = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
                                  stderr=subprocess.DEVNULL, timeout=4, text=True).strip()
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2 and parts[1].lower().replace("gpu-", "").replace("-", "") == raw_uuid:
            return int(parts[0])
    raise RuntimeError(f"Could not match CUDA device {cuda_device} UUID {raw_uuid!r} in nvidia-smi.")


def query_gpu_telemetry(*, gpu_index: int = 0) -> GpuTelemetry:
    """Query live GPU temp, power, and VRAM for `gpu_index` via nvidia-smi (fail-closed)."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", f"--id={int(gpu_index)}", "--format=csv,noheader,nounits",
             "--query-gpu=name,temperature.gpu,power.draw,memory.used,memory.total"],
            stderr=subprocess.DEVNULL, timeout=4, text=True,
        ).strip()
    except Exception as exc:
        raise RuntimeError(f"GPU telemetry unavailable (fail-closed): {exc}") from exc
    if not out:
        raise RuntimeError("nvidia-smi returned empty telemetry (fail-closed)")
    parts = [p.strip() for p in out.splitlines()[0].split(",")]
    if len(parts) < 5:
        raise RuntimeError(f"Unexpected nvidia-smi output: {out!r}")
    temp_c = float(parts[1])
    if not math.isfinite(temp_c) or temp_c <= 0.0:
        raise RuntimeError(f"Invalid non-finite/non-positive GPU temp: {temp_c!r}")
    power_missing = parts[2] in ("", "[N/A]", "N/A")
    power_w = 0.0 if power_missing else float(parts[2])
    if not math.isfinite(power_w):
        power_w, power_missing = 0.0, True
    return GpuTelemetry(timestamp=time.perf_counter(), gpu_index=int(gpu_index), name=parts[0], temp_c=temp_c,
                        power_w=power_w, vram_used_mib=float(parts[3]), vram_total_mib=float(parts[4]),
                        ac_online=query_ac_online(), power_missing=power_missing)


def _resolve_gib(value: float | None, env: str) -> float | None:
    """Explicit non-None value wins; else the env var (blank/non-numeric -> ValueError); must be finite > 0."""
    if value is None:
        if env not in os.environ:
            return None
        raw = os.environ[env].strip()
        if not raw:
            raise ValueError(f"{env} is set but blank")
        try:
            value = float(raw)
        except ValueError as exc:
            raise ValueError(f"{env} must be a number, got {raw!r}") from exc
    value = float(value)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"RAM threshold {env} must be positive finite GiB, got {value!r}")
    return value


class GpuThermalGuard:
    """Fail-closed burst supervisor with <= 1 Hz watchdog: smooth cooldown at >=70C, hard abort at <=76C."""

    HARD_MAX_TEMP_C = 76.0
    MIN_POLL_INTERVAL_S = 1.0
    MAX_POLL_INTERVAL_S = 15.0
    MAX_SAMPLE_AGE_S = 30.0  # absolute staleness ceiling of a cached checkpoint, whatever the poll interval

    def __init__(
        self, *, gpu_index: int = 0, max_temp_c: float = 74.0, soft_temp_c: float = 70.0,
        resume_temp_c: float = 65.0, max_burst_seconds: float = 120.0, poll_interval_s: float = 1.0,
        require_ac: bool = True, max_ram_gib: float | None = None, pace_ram_gib: float | None = None,
        resume_ram_gib: float | None = None,
    ) -> None:
        if not math.isfinite(max_temp_c) or max_temp_c <= 30.0 or max_temp_c > self.HARD_MAX_TEMP_C:
            raise ValueError(f"max_temp_c must be in (30, {self.HARD_MAX_TEMP_C}], got {max_temp_c}")
        if not math.isfinite(max_burst_seconds) or max_burst_seconds <= 0.0:
            raise ValueError(f"max_burst_seconds must be positive finite, got {max_burst_seconds}")
        if not math.isfinite(poll_interval_s) or poll_interval_s > self.MAX_POLL_INTERVAL_S:
            raise ValueError(f"poll_interval_s must be finite and <= {self.MAX_POLL_INTERVAL_S}, got {poll_interval_s}")
        if not (math.isfinite(soft_temp_c) and math.isfinite(resume_temp_c)):
            raise ValueError(f"soft_temp_c/resume_temp_c must be finite, got {soft_temp_c}/{resume_temp_c}")
        self.max_ram_gib = _resolve_gib(max_ram_gib, _RAM_ENV["max"])
        self.pace_ram_gib = _resolve_gib(pace_ram_gib, _RAM_ENV["pace"])
        self.resume_ram_gib = _resolve_gib(resume_ram_gib, _RAM_ENV["resume"])
        for name, value in (("max", self.max_ram_gib), ("pace", self.pace_ram_gib),
                            ("resume", self.resume_ram_gib)):
            if value is not None and value > WORKSTATION_RAM_GIB[name]:
                raise ValueError(f"{name}_ram_gib exceeds the workstation limit of "
                                 f"{WORKSTATION_RAM_GIB[name]:.1f} GiB")
        if self.max_ram_gib is None and self.pace_ram_gib is None and self.resume_ram_gib is None:
            # Unset never disables RAM protection: fall back to the workstation thresholds.
            self.max_ram_gib, self.pace_ram_gib, self.resume_ram_gib = (
                WORKSTATION_RAM_GIB["max"], WORKSTATION_RAM_GIB["pace"], WORKSTATION_RAM_GIB["resume"])
        elif (self.pace_ram_gib is None and self.resume_ram_gib is None
              and self.max_ram_gib is not None and self.max_ram_gib > WORKSTATION_RAM_GIB["pace"]):
            # Setting a high hard cutoff (e.g. 56 GiB) alone must not silently disable 52/50 GiB pacing.
            self.pace_ram_gib = WORKSTATION_RAM_GIB["pace"]
            self.resume_ram_gib = WORKSTATION_RAM_GIB["resume"]
        if (self.pace_ram_gib is None) != (self.resume_ram_gib is None) or (
                self.pace_ram_gib is not None and self.max_ram_gib is None):
            raise ValueError("RAM pacing needs max, pace, and resume thresholds together (or max alone)")
        if self.pace_ram_gib is not None and not (self.resume_ram_gib < self.pace_ram_gib < self.max_ram_gib):
            raise ValueError("RAM thresholds must satisfy 0 < resume_ram_gib < pace_ram_gib < max_ram_gib")
        self.gpu_index = int(gpu_index)
        self.max_temp_c = float(max_temp_c)
        self.soft_temp_c = float(min(soft_temp_c, max_temp_c - 2.0))
        self.resume_temp_c = float(min(resume_temp_c, self.soft_temp_c - 2.0))
        self.max_burst_seconds = float(max_burst_seconds)
        self.poll_interval_s = max(self.MIN_POLL_INTERVAL_S, float(poll_interval_s))
        self.require_ac = bool(require_ac)
        self._max_samples: int = 4096
        self.samples: deque[GpuTelemetry] = deque(maxlen=self._max_samples)
        self.t_start: float | None = None
        self.cooldown_pauses: int = 0
        self._burst_cooldown_start: int = 0
        self._burst_cooldown_final: int | None = None
        self._burst_active: bool = False  # burst accounting: admission sample through the shutdown poll
        # Live supervision, a strict subset of _burst_active: set only once the watchdog thread has started, cleared
        # before it is asked to stop (both under _lifecycle_lock, published under _lock).
        self._active: bool = False
        self._life_agg, self._burst_agg = self._new_agg(), self._new_agg()
        self._lock = threading.Lock()
        self._poll_lock = threading.Lock()  # lock order: _poll_lock before _lock; never sleep under _lock
        # Serializes admit() / stop(), always taken before both locks above and never by checkpoints or the watchdog
        # (stop() joins it here). Reentrant: a failed watchdog start inside admit() closes the burst through stop().
        self._lifecycle_lock = threading.RLock()
        self._last_poll_mono: float | None = None
        self._stop_evt = threading.Event()
        self._trip_reason: str | None = None
        self._watchdog: threading.Thread | None = None
        # Monotonic admission count (guarded by _lock). With the watchdog identity it names one burst: an operation
        # captures both at entry, so it can never carry over a trip, stop() and re-admission.
        self._admission_gen: int = 0
        # Sticky soft-pause latches (guarded by _lock): EVERY recorded sample at/over the pause threshold
        # (soft_temp_c / pace_ram_gib; non-finite counts as over) sets one and bumps _latch_seq, so a later,
        # cooler read can never erase an excursion. Only a pace() cooldown that confirms every latched
        # resource strictly below resume, with no new excursion since that check began, clears them.
        self._latched_hot: bool = False
        self._latched_full: bool = False
        self._latch_seq: int = 0
        self._last_ram_gib: float | None = None  # newest recorded host-RAM sample (guarded by _lock)

    def _validate(self, t: GpuTelemetry, label: str, ram_gib: float | None = None) -> None:
        if self.require_ac and t.ac_online is not True:
            raise RuntimeError(f"GPU halted at {label!r}: AC power not confirmed online (ac_online={t.ac_online}).")
        if not math.isfinite(t.temp_c) or t.temp_c >= self.max_temp_c:
            raise RuntimeError(f"GPU thermal cutoff at {label!r}: {t.temp_c:.1f}C >= {self.max_temp_c:.1f}C.")
        self._ram_cutoff(ram_gib, label)

    def _ram_cutoff(self, ram_gib: float | None, label: str) -> None:
        if ram_gib is not None and ram_gib >= self.max_ram_gib:
            raise RuntimeError(f"Host RAM cutoff at {label!r}: {ram_gib:.2f} GiB >= {self.max_ram_gib:.2f} GiB.")

    def _read_ram(self, label: str) -> float:
        """Validated host-RAM sample (RAM protection is always on; missing telemetry fails closed)."""
        try:
            v = float(_host_ram_used_gib())
        except Exception as exc:
            raise RuntimeError(f"Host RAM telemetry unavailable at {label!r} (fail-closed): {exc}") from exc
        if not math.isfinite(v) or v < 0.0:
            raise RuntimeError(f"Invalid host RAM reading at {label!r}: {v!r} GiB (fail-closed).")
        return v

    def _latch(self, reason: str, token: tuple[int, Any] | None = None) -> None:
        """Publish `reason` as the sticky trip unless one is already latched. An operation passes its supervision
        `token`, so a failure it carries over from an earlier admission never trips the current one."""
        with self._lock:
            if self._trip_reason is None and (token is None or token[0] == self._admission_gen):
                self._trip_reason = reason

    def _poll_telemetry_locked(self) -> GpuTelemetry:
        """The only physical telemetry read (caller holds _poll_lock): spaced >= MIN_POLL_INTERVAL_S apart."""
        if self._last_poll_mono is not None:
            gap = self.MIN_POLL_INTERVAL_S - (time.monotonic() - self._last_poll_mono)
            if gap > 0.0:
                time.sleep(gap)
        try:
            return query_gpu_telemetry(gpu_index=self.gpu_index)
        finally:
            self._last_poll_mono = time.monotonic()

    def _deadline_error(self, where: str) -> str | None:
        if self.t_start is not None and (time.perf_counter() - self.t_start) > self.max_burst_seconds:
            return f"GPU burst deadline exceeded {where}: > {self.max_burst_seconds:.1f}s."
        return None

    def _poll_and_record(self, label: str, *, check_deadline: bool = False,
                         token: tuple[int, Any] | None = None) -> tuple[GpuTelemetry, str | None]:
        """One transaction under _poll_lock (then _lock): poll, RAM read, validate, append, publish trip.

        A forced poll queued behind the watchdog therefore sees its trip (and raises without polling) and samples
        stay chronological. A telemetry-read failure, or an interrupt of the RAM read / validation, latches the
        sticky trip before re-raising; any other failure is latched and returned. With a supervision `token`, an
        operation whose admission ended while it queued is refused before polling (no admission can complete later in
        the transaction: admit() needs _poll_lock too).
        """
        with self._poll_lock:
            if token is not None:
                self._require_supervised(label, token)
            with self._lock:
                trip = self._trip_reason
            if trip is not None:  # tripped while we queued for _poll_lock: no further physical poll
                raise RuntimeError(f"Watchdog tripped before {label!r}: {trip}")
            try:
                t = self._poll_telemetry_locked()
            except BaseException as exc:
                self._latch(f"GPU telemetry poll failed at {label!r} (fail-closed): {exc!r}")
                raise
            ram: float | None = None
            err: str | None = None
            interrupt: BaseException | None = None
            try:
                ram = self._read_ram(label)
                self._validate(t, label, ram)
                if check_deadline:
                    err = self._deadline_error("in watchdog")
            except Exception as exc:
                err = str(exc) or repr(exc)
            except BaseException as exc:
                interrupt, err = exc, f"Host RAM read interrupted at {label!r} (fail-closed): {exc!r}"
            with self._lock:
                self._append_sample_locked(t, ram)
                if err is not None and self._trip_reason is None:
                    self._trip_reason = err
                trip = self._trip_reason
            if interrupt is not None:  # never downgraded to a returned trip (a RuntimeError at the caller)
                raise interrupt
            return t, trip

    @staticmethod
    def _new_agg() -> dict[str, Any]:
        return {"count": 0, "gpu_name": "", "start_temp_c": None, "peak_temp_c": -math.inf, "end_temp_c": None,
                "valid_power_count": 0, "sum_power_w": 0.0, "peak_power_w": -math.inf, "missing_power": 0,
                "joules": 0.0, "peak_vram_mib": -math.inf, "peak_ram_gib": -math.inf, "ac_online": True, "prev": None}

    @staticmethod
    def _update_agg(agg: dict[str, Any], t: GpuTelemetry) -> None:
        if agg["count"] == 0:
            agg["gpu_name"], agg["start_temp_c"] = t.name, t.temp_c
        prev: GpuTelemetry | None = agg["prev"]
        if prev is not None and not prev.power_missing and not t.power_missing:
            agg["joules"] += 0.5 * (prev.power_w + t.power_w) * max(0.0, t.timestamp - prev.timestamp)
        agg["count"] += 1
        agg["peak_temp_c"] = max(agg["peak_temp_c"], t.temp_c)
        agg["end_temp_c"] = t.temp_c
        if t.power_missing:
            agg["missing_power"] += 1
        else:
            agg["valid_power_count"] += 1
            agg["sum_power_w"] += t.power_w
            agg["peak_power_w"] = max(agg["peak_power_w"], t.power_w)
        agg["peak_vram_mib"] = max(agg["peak_vram_mib"], t.vram_used_mib)
        agg["ac_online"] = agg["ac_online"] and t.ac_online is True
        agg["prev"] = t

    def _note_ram_locked(self, ram_gib: float | None) -> None:
        if ram_gib is not None:
            self._last_ram_gib = ram_gib
            for agg in (self._life_agg, self._burst_agg) if self._burst_active else (self._life_agg,):
                agg["peak_ram_gib"] = max(agg["peak_ram_gib"], ram_gib)
            if self.pace_ram_gib is not None and not (math.isfinite(ram_gib) and ram_gib < self.pace_ram_gib):
                self._latched_full = True
                self._latch_seq += 1
            elif self._latched_full and not (math.isfinite(ram_gib) and ram_gib < self.resume_ram_gib):
                # While latched, a sample at/over resume (e.g. 51 GiB) also invalidates any in-flight
                # cooldown check, whichever order it and that check's own (cooler) read were recorded in.
                self._latch_seq += 1

    def _append_sample_locked(self, t: GpuTelemetry, ram_gib: float | None = None) -> None:
        if not (math.isfinite(t.temp_c) and t.temp_c < self.soft_temp_c):
            self._latched_hot = True
            self._latch_seq += 1
        self._update_agg(self._life_agg, t)
        if self._burst_active:
            self._update_agg(self._burst_agg, t)
        self._note_ram_locked(ram_gib)
        if self.samples.maxlen != self._max_samples:
            self.samples = deque(self.samples, maxlen=self._max_samples)
        self.samples.append(t)

    def _watchdog_loop(self) -> None:
        """Poll until stopped or tripped; ANY exception (incl. from the stop-event wait) latches a trip."""
        try:
            while not self._stop_evt.wait(self.poll_interval_s):
                if self._poll_and_record("watchdog", check_deadline=True)[1] is not None:
                    return
        except BaseException as exc:
            self._latch(f"GPU watchdog failed (fail-closed): {exc!r}")

    def admit(self) -> GpuTelemetry:
        """Fail-closed admission check (thermal, AC, host RAM) + start the independent watchdog thread.

        Refuses (before any poll, leaving the running burst and its trip state untouched) while a burst is active or
        a previous watchdog thread is still alive; sequential re-admission after stop() is fine."""
        with self._lifecycle_lock:
            with self._lock:
                active = self._burst_active
            if active or (self._watchdog is not None and self._watchdog.is_alive()):
                raise RuntimeError("GPU guard is already active: nested admission refused (fail-closed).")
            return self._admit_serialized()

    def _admit_serialized(self) -> GpuTelemetry:
        """admit() body; the caller holds _lifecycle_lock and has ruled out an active burst."""
        with self._poll_lock:  # same _poll_lock -> _lock transaction as every other physical poll
            try:
                t = self._poll_telemetry_locked()
                ram = self._read_ram("admission")
                self._validate(t, "admission", ram)
                if self.pace_ram_gib is not None and ram >= self.pace_ram_gib:
                    raise RuntimeError(
                        f"Host RAM admission blocked: {ram:.2f} GiB >= {self.pace_ram_gib:.2f} GiB."
                    )
            except BaseException as exc:
                self._latch(str(exc) or repr(exc))
                raise
            with self._lock:
                self._burst_cooldown_start = self.cooldown_pauses
                self._burst_cooldown_final = None
                self._burst_active = True
                self._life_agg["prev"] = None
                self._burst_agg = self._new_agg()
                self._append_sample_locked(t, ram)
                self._admission_gen += 1  # with the trip reset: operations of any earlier admission are now stale
                self._trip_reason = None
        try:
            self.t_start = time.perf_counter()
            self._stop_evt.clear()
            self._watchdog = threading.Thread(target=self._watchdog_loop, name="gpu-thermal-watchdog", daemon=True)
            self._watchdog.start()
            with self._lock:
                self._active = True
        except BaseException as exc:  # never leave a burst marked active without its watchdog
            self._latch(f"GPU watchdog failed to start (fail-closed): {exc!r}")
            self.stop()
            raise
        return t

    def stop(self, *, raise_on_trip: bool = False) -> None:
        """Stop background watchdog cleanly; optionally raise if an in-flight trip occurred.

        An untripped active burst takes one final serialized poll once the watchdog has joined, so an excursion
        after its last tick still latches. A failed poll, an interrupted join or a watchdog that outlives its join
        latches too, and is raised only through `raise_on_trip` (never over a context-body exception, whatever the
        join or poll raised); burst cleanup always completes."""
        with self._lifecycle_lock:
            self._stop_serialized(raise_on_trip)

    def _stop_serialized(self, raise_on_trip: bool) -> None:
        """stop() body; the caller holds _lifecycle_lock. Supervision ends before the watchdog is asked to stop."""
        with self._lock:
            self._active = False
        self._stop_evt.set()
        wd = self._watchdog
        still_alive = False
        try:
            if wd is not None:
                wd.join(timeout=5.0)
                still_alive = wd.is_alive()
                if still_alive:
                    self._latch("GPU watchdog thread still alive after 5.0s shutdown join (fail-closed).")
            # The watchdog can be asleep when a short/late-ending burst exits. Check the absolute burst bound
            # after joining it so a successful context-manager exit cannot race past the last watchdog tick.
            deadline_trip = self._deadline_error("at shutdown")
            if deadline_trip is not None:
                self._latch(deadline_trip)
            with self._lock:
                final_poll = self._burst_active and self._trip_reason is None and not still_alive
            if final_poll:  # a hung watchdog may hold _poll_lock, so only after a clean join
                self._poll_and_record("shutdown", check_deadline=True)
        except BaseException as exc:
            self._latch(f"GPU burst shutdown failed (fail-closed): {exc!r}")  # no-op when the poll latched it
            if raise_on_trip and not isinstance(exc, Exception):
                raise  # a clean exit still honors an interrupt; unwinding keeps the body's own exception
        finally:
            if wd is not None and not wd.is_alive():
                self._watchdog = None
            with self._lock:
                self._burst_active = False
                if self._burst_cooldown_final is None:
                    self._burst_cooldown_final = self.cooldown_pauses - self._burst_cooldown_start
                self._life_agg["prev"] = None
                trip = self._trip_reason
        if raise_on_trip and still_alive:
            raise RuntimeError("GPU watchdog thread still alive after 5.0s shutdown join (fail-closed).")
        if raise_on_trip and trip is not None:
            raise RuntimeError(f"Watchdog tripped during burst shutdown: {trip}")

    def __enter__(self) -> "GpuThermalGuard":
        self.admit()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop(raise_on_trip=(exc_type is None))

    def _supervised_locked(self, token: tuple[int, Any] | None = None) -> bool:
        """True only while an admitted burst's watchdog thread is running and, with a `token`, only while that burst
        is the one the token was captured in (caller holds _lock)."""
        if not self._active or self._watchdog is None or not self._watchdog.is_alive():
            return False
        return token is None or (token[0] == self._admission_gen and token[1] is self._watchdog)

    def _require_supervised(
        self, label: str, token: tuple[int, Any] | None = None,
    ) -> tuple[GpuTelemetry | None, tuple[int, Any]]:
        """(newest recorded sample, supervision token); raises on a sticky trip, then outside live watchdog
        supervision (never admitted, startup or shutdown pending, stopped), whatever samples are recorded, then when
        `token` (captured here at the operation's entry) belongs to an earlier admission."""
        with self._lock:
            trip = self._trip_reason
            last = self.samples[-1] if self.samples else None
            supervised, bound = self._supervised_locked(), self._supervised_locked(token)
            current = (self._admission_gen, self._watchdog)
        if trip is not None:
            raise RuntimeError(f"Watchdog tripped before {label!r}: {trip}")
        if not supervised:
            raise RuntimeError(f"GPU checkpoint {label!r} outside active supervision (fail-closed): admit() first.")
        if not bound:
            raise RuntimeError(f"GPU supervision ended during {label!r}: its admission was replaced (fail-closed).")
        return last, current

    def checkpoint(self, label: str = "", *, force_poll: bool = False,
                   _token: tuple[int, Any] | None = None) -> GpuTelemetry:
        """Fail-closed in-memory watchdog check; only explicit force_poll=True reads fresh telemetry. Refused outside
        live supervision, including when the call outlasts the admission it began under (`_token`: that of an
        enclosing pace() / latch_cooled())."""
        last, token = self._require_supervised(label, _token)
        if force_poll:
            last, trip = self._poll_and_record(label, token=token)
            if trip is not None:
                raise RuntimeError(trip)
        deadline = self._deadline_error(f"at {label!r}")
        if deadline is not None:
            raise RuntimeError(deadline)
        if last is None:
            raise RuntimeError(f"GPU telemetry missing at {label!r} (fail-closed).")
        if not force_poll:
            age = time.perf_counter() - last.timestamp
            if age > min(max(self.poll_interval_s * 4.0, 5.0), self.MAX_SAMPLE_AGE_S):
                msg = f"GPU telemetry stale at {label!r}: age={age:.1f}s (fail-closed)."
                self._latch(msg, token)  # sticky: a later sample never hides an unsupervised gap
                raise RuntimeError(msg)
        self._require_supervised(label, token)  # a trip, stop() or re-admission may have landed since entry
        return last

    def _cooled_check(self, label: str, soft: float, deadline: float | None = None,
                      clock: Callable[[], float] | None = None,
                      token: tuple[int, Any] | None = None) -> tuple[bool, float, float | None, bool]:
        """One non-sleeping sticky-latch check -> (cooled, temp_c, ram_gib, ram_latched); clears the latches only
        when confirmed. Trips (and RAM read / hard-cutoff failures, latched first) raise RuntimeError. With a
        `deadline` in the domain of `clock` (default time.perf_counter), no GPU or RAM read starts at/after it: the
        check returns not-cooled (newest recorded values) so the caller fails closed. Live supervision is required
        first, expired deadline or not, and again in the final transaction, always under the admission of `token`
        (default: the one this check begins in)."""
        def expired(temp: float | None) -> tuple[bool, float, float | None, bool] | None:
            if deadline is None or (time.perf_counter if clock is None else clock)() < deadline:
                return None
            self._require_supervised(label, token)
            with self._lock:
                last = self.samples[-1].temp_c if self.samples else math.nan
                return False, last if temp is None else temp, self._last_ram_gib, self._latched_full
        _, token = self._require_supervised(label, token)
        with self._lock:
            seq0 = self._latch_seq
        if (out := expired(None)) is not None:
            return out
        t = self.checkpoint(label, _token=token)
        ram: float | None = None
        if self.pace_ram_gib is not None:
            if (out := expired(t.temp_c)) is not None:
                return out
            try:  # RAM read failure or hard cutoff latches the sticky trip before raising
                ram = self._read_ram(label)
                with self._lock:
                    if token[0] == self._admission_gen:  # never recorded into a newer burst (refused below)
                        self._note_ram_locked(ram)  # latches RAM at/over pace
                self._ram_cutoff(ram, label)
            except BaseException as exc:
                self._latch(str(exc) or repr(exc), token)
                raise
        with self._lock:  # one transaction: trip check, latch, decide on the newest reads, clear
            trip = self._trip_reason  # a watchdog trip (e.g. NaN) landed mid-check: never return
            supervised = self._supervised_locked(token)  # nor once stop() began, or a newer admission replaced it
            if trip is None and supervised:
                if not (math.isfinite(t.temp_c) and t.temp_c < soft):
                    self._latched_hot = True
                hot, full = self._latched_hot, self._latched_full
                # Fresh reads AND the newest recorded samples (a watchdog sample may have landed after
                # this check's own read without re-latching, e.g. RAM 53 -> fresh 49 -> recorded 51).
                last_temp_c = self.samples[-1].temp_c if self.samples else None
                temps = [t.temp_c] + ([last_temp_c] if last_temp_c is not None else [])
                rams = [ram, self._last_ram_gib]
                cooled = (
                    self._latch_seq == seq0  # a sample that landed mid-check re-latched: not confirmed
                    and (not hot or all(math.isfinite(x) and x < self.resume_temp_c for x in temps))
                    and (not full or all(x is not None and math.isfinite(x) and x < self.resume_ram_gib
                                         for x in rams))
                )
                if cooled:
                    self._latched_hot = self._latched_full = False
        if trip is not None:
            raise RuntimeError(f"Watchdog tripped during {label!r}: {trip}")
        if not supervised:
            raise RuntimeError(f"GPU supervision ended during {label!r} (fail-closed).")
        return cooled, t.temp_c, ram, full

    def latch_cooled(self, label: str = "latch_check", *, deadline: float | None = None,
                     clock: Callable[[], float] | None = None) -> bool:
        """Non-sleeping form of pace()'s cooldown check, for callers that run their own deadline-bounded wait
        loop: True only when no thermal / host-RAM latch is set (or every latched resource is confirmed strictly
        below resume, which clears it) and the fresh reads are below the pause thresholds. Never sleeps and
        never latches a timeout trip; a watchdog trip, a RAM cutoff or missing live supervision raises RuntimeError.
        With the caller's `deadline` (in the domain of `clock`, default time.perf_counter), no read starts at/after
        it: False."""
        return self._cooled_check(label, self.soft_temp_c, deadline=deadline, clock=clock)[0]

    def pace(self, *, soft_temp_c: float | None = None, sleep_s: float = 1.5, duty_sleep_s: float = 0.0,
             max_wait_s: float = 25.0) -> None:
        """Duty-cycle pacing: optional micro-breather + fail-closed cooldown when temp >= soft or RAM >= pace.

        Thermal and RAM triggers are tracked independently by the sticky latches, which any watchdog,
        forced, admission or pacing sample can set. Cooldown exits only once every latched resource is
        strictly below its resume threshold (never equal) in the newest reads, with no new excursion
        recorded since that check began; else it fails closed after `max_wait_s`, measured as elapsed
        wall time (perf_counter, so telemetry-read overhead counts against the budget) or, if larger, the
        requested sleep total. After the initial check, no check starts and no success returns once the
        elapsed wall time reaches `max_wait_s` (a check that straddles it fails closed). A per-call
        `soft_temp_c` applies to this call's own read only: recorded samples latch at the constructor's
        `soft_temp_c`, so an override can lower the pause threshold but never raise it past a latched
        excursion. The whole call belongs to the admission it began under: it raises, without touching the newer
        burst, once that admission ended, even if the guard was admitted again meanwhile.
        """
        if (not isinstance(max_wait_s, (int, float)) or isinstance(max_wait_s, bool) or not math.isfinite(max_wait_s)
                or max_wait_s < 0):
            raise ValueError(f"max_wait_s must be a finite number >= 0, got {max_wait_s!r}")
        _, token = self._require_supervised("pace_check")  # refuse before any duty sleep
        if duty_sleep_s > 0.0:
            time.sleep(float(duty_sleep_s))
        soft = self.soft_temp_c if soft_temp_c is None else float(soft_temp_c)
        if not math.isfinite(soft):
            raise ValueError(f"soft_temp_c must be finite, got {soft_temp_c}")
        cooled, temp, ram, full = self._cooled_check("pace_check", soft, token=token)
        if cooled:  # untriggered, or latched resources already below resume (max_wait_s == 0 included)
            return
        with self._lock:  # one transaction: a pause is never counted into a newer admission's burst
            if self._supervised_locked(token):
                self.cooldown_pauses += 1
        self._require_supervised("pace_check", token)
        t0 = time.perf_counter()
        end = t0 + max_wait_s  # absolute bound: after it, no further check runs and no success returns
        slept = 0.0
        while True:
            # Elapsed wall time bounds the wait; the requested-sleep total is a floor for frozen test clocks.
            step = min(float(sleep_s), max_wait_s - max(slept, time.perf_counter() - t0))
            if step <= 0.0:
                break
            time.sleep(step)
            slept += step
            if time.perf_counter() >= end:  # the sleep reached the bound: no check past it
                break
            cooled, temp, ram, full = self._cooled_check("pace_cool_wait", soft, deadline=end, token=token)
            if cooled:  # a check that straddled the bound never returns success (falls to the raise)
                break
        if not cooled and time.perf_counter() < end:  # loop left on the requested-sleep floor only
            cooled, temp, ram, full = self._cooled_check("pace_cool_timeout", soft, deadline=end, token=token)
        if not (cooled and time.perf_counter() < end):
            waited = max(slept, time.perf_counter() - t0)
            ram_note = f" / < {self.resume_ram_gib:.2f} GiB RAM (still {ram:.2f} GiB)" if full else ""
            msg = (f"GPU failed to cool to < {self.resume_temp_c:.1f}C{ram_note} after {waited:.1f}s "
                   f"(still {temp:.1f}C; fail-closed).")
            self._latch(msg, token)
            raise RuntimeError(msg)
        self._require_supervised("pace_cool_wait", token)

    def _summarize_agg(self, agg: dict[str, Any], cooldown_pauses: int) -> dict[str, Any]:
        n = int(agg["count"])
        if n == 0:
            return {"samples": 0}
        vc, mp = int(agg["valid_power_count"]), int(agg["missing_power"])
        out = {
            "gpu_index": self.gpu_index, "gpu_name": agg["gpu_name"], "samples": n,
            "start_temp_c": round(float(agg["start_temp_c"]), 1), "peak_temp_c": round(float(agg["peak_temp_c"]), 1),
            "end_temp_c": round(float(agg["end_temp_c"]), 1),
            "mean_power_w": round(float(agg["sum_power_w"]) / vc, 1) if vc else None,
            "peak_power_w": round(float(agg["peak_power_w"]), 1) if vc else None,
            "est_gpu_joules": round(float(agg["joules"]), 1) if n >= 2 and mp == 0 else None,
            "power_missing_samples": mp, "peak_vram_mib": round(float(agg["peak_vram_mib"]), 1),
            "cooldown_pauses": cooldown_pauses, "ac_online": bool(agg["ac_online"]),
        }
        if self.max_ram_gib is not None:
            peak = float(agg["peak_ram_gib"])
            out["peak_ram_gib"] = round(peak, 2) if math.isfinite(peak) else None
        return out

    def burst_summary(self) -> dict[str, Any]:
        """Telemetry summary strictly for the most recent admit()..stop() burst (O(1) lossless aggregates)."""
        with self._lock:
            agg = dict(self._burst_agg)
            pauses = self._burst_cooldown_final
            if pauses is None:
                pauses = self.cooldown_pauses - self._burst_cooldown_start
        return self._summarize_agg(agg, pauses)

    def summary(self) -> dict[str, Any]:
        """Lifetime telemetry summary across all samples (O(1) lossless aggregates, never loses evicted peaks)."""
        with self._lock:
            agg, pauses = dict(self._life_agg), self.cooldown_pauses
        return self._summarize_agg(agg, pauses)


@contextlib.contextmanager
def _os_file_lock(path: Path) -> Iterator[None]:
    """Cross-process, non-blocking exclusive OS lock on `path`; fails closed if another holder exists."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+b") as fh:
        fd = fh.fileno()
        try:
            if os.name == "nt":
                import msvcrt
                fh.seek(0)
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"Another GPU job already holds {path} (fail-closed)") from exc
        try:
            yield
        finally:
            if os.name == "nt":
                fh.seek(0)
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(fd, fcntl.LOCK_UN)


def _bridge_config() -> tuple[Path, str] | None:
    """None when both bridge env vars are absent; else a validated (leases_dir, lease_name) or RuntimeError."""
    if _BRIDGE_DIR_ENV not in os.environ and _LEASE_NAME_ENV not in os.environ:
        return None
    raw_dir = os.environ.get(_BRIDGE_DIR_ENV, "").strip()
    name = os.environ.get(_LEASE_NAME_ENV, "").strip()
    if not raw_dir or not name:
        raise RuntimeError(f"GPU bridge lease needs both {_BRIDGE_DIR_ENV} and {_LEASE_NAME_ENV} non-blank (fail-closed).")
    leases = Path(raw_dir)
    if not leases.is_absolute() or not leases.is_dir():
        raise RuntimeError(f"{_BRIDGE_DIR_ENV} must be an existing absolute directory, got {raw_dir!r} (fail-closed).")
    if (len(name) <= 5 or not name.endswith(".json") or name == _YIELD_FILE
            or any(c in name for c in "/\\:") or ".." in name):
        raise RuntimeError(f"{_LEASE_NAME_ENV} must be a simple lease .json filename, got {name!r} (fail-closed).")
    if not (leases / name).is_file():  # own lease present => the lease set is non-empty
        raise RuntimeError(f"GPU bridge lease {name} not found in {leases} (fail-closed).")
    return leases, name


def _read_json_object(path: Path) -> dict[str, Any]:
    try:
        rec = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"GPU bridge file {path.name} unreadable (fail-closed): {exc}") from exc
    if not isinstance(rec, dict):
        raise RuntimeError(f"GPU bridge file {path.name} is not a JSON object (fail-closed).")
    return rec


def _read_queue_tickets(queue: Path) -> list[tuple[dict[str, Any], str]]:
    """Every (ticket, filename) in `queue`. Only an absent directory means "no queue": a non-directory, an
    unlistable directory or a malformed ticket raises. Lists explicitly because `Path.glob` hides OS errors."""
    try:
        names = sorted(n for n in os.listdir(queue) if n.lower().endswith(".json"))
    except OSError as exc:
        if isinstance(exc, FileNotFoundError) and not os.path.lexists(queue):
            return []
        raise RuntimeError(f"GPU bridge queue is unreadable (fail-closed): {exc}") from exc
    return [(_read_json_object(queue / n), n) for n in names]


def _is_active(rec: dict[str, Any]) -> bool:
    """Yield requests / queue tickets are active unless every present state/status is an inactive word."""
    vals = [str(rec[k]).strip().lower() for k in ("state", "status") if k in rec]
    return not vals or any(v not in _INACTIVE_STATES for v in vals)


def _norm_project(value: Any) -> str:  # "Latent-Space-Reasoning" and "latent_space_reasoning" share one slug
    return re.sub(r"[^a-z0-9]+", "_", str(value or "").strip().lower()).strip("_")


_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


def _ticket_order(item: tuple[dict[str, Any], str]) -> tuple[int, int, str]:
    """Queue order on one UTC-epoch-nanosecond scale: integer `enqueued_ns`, else ISO `created_utc`/`enqueued_at`/
    `created_at` (full nanosecond precision, naive = UTC; malformed -> RuntimeError); then filename."""
    r, fname = item
    if "enqueued_ns" in r:
        ns = r["enqueued_ns"]
        if not isinstance(ns, int) or isinstance(ns, bool) or ns < 0:
            raise RuntimeError(f"GPU bridge queue ticket {fname} has malformed enqueued_ns {ns!r} (fail-closed).")
        return 1, ns, fname
    raw = next((r[k] for k in ("created_utc", "enqueued_at", "created_at") if r.get(k) not in (None, "")), None)
    if raw is None:
        return 0, 0, fname
    if not isinstance(raw, str):
        raise RuntimeError(f"GPU bridge queue ticket {fname} has malformed timestamp {raw!r} (fail-closed).")
    s = raw.strip()
    m = re.fullmatch(r"(\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2})(?:[.,](\d{1,9}))?"
                     r"(Z|z|[+-](?:[01]\d|2[0-3])(?::?[0-5]\d)?)?", s, re.ASCII)
    if not m:
        raise RuntimeError(f"GPU bridge queue ticket {fname} has malformed timestamp {raw!r} (fail-closed).")
    base_str, frac_digits, tz_str = m.group(1), m.group(2) or "", m.group(3) or ""
    if tz_str in ("Z", "z"):
        tz_str = "+00:00"
    elif len(tz_str) == 3:  # +HH -> +HH:00
        tz_str += ":00"
    try:
        dt = datetime.fromisoformat(base_str + tz_str)
    except ValueError as exc:
        raise RuntimeError(f"GPU bridge queue ticket {fname} has malformed timestamp {raw!r} (fail-closed).") from exc
    td = (dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)) - _EPOCH
    return 1, (td.days * 86_400 + td.seconds) * 10**9 + int(frac_digits.ljust(9, "0")), fname


def _write_lease(path: Path, rec: dict[str, Any], token: str | None, *, expect_token: str | None = None,
                 expect_idle: bool = False) -> None:
    """Publish busy (token) or idle (None) over `rec`, keeping its metadata: UTF-8 (no BOM) temp + fsync +
    os.replace under the held `gpu_lease.lock`. Re-checks ownership/idle immediately after fsync before os.replace."""
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    state = "busy" if token else "idle"
    rec = {**rec, "owner_token": token, "pid": os.getpid() if token else None, "mode": "gpu" if token else "idle",
           "state": state, "status": state, "updated_at": now, "updated_utc": now}
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(rec, indent=2) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        if expect_idle:
            cur = _read_json_object(path)
            if not (cur.get("state") == "idle" and cur.get("status") == "idle"):
                raise RuntimeError(f"GPU bridge lease {path.name} became non-idle before claim; foreign lease left "
                                   "untouched (fail-closed).")
        if expect_token is not None:
            cur = _read_json_object(path)
            if not (cur.get("owner_token") == expect_token and cur.get("state") == "busy"
                    and cur.get("status") == "busy" and cur.get("pid") == os.getpid()):
                raise RuntimeError(f"GPU bridge lease {path.name} owner_token changed; foreign lease left untouched "
                                   "(fail-closed).")
        os.replace(tmp, path)
    except OSError as exc:
        raise RuntimeError(f"Atomic write of GPU bridge lease {path.name} failed (fail-closed): {exc}") from exc
    finally:
        with contextlib.suppress(OSError):
            tmp.unlink()


def _bridge_verify(leases: Path, name: str, token: str | None) -> dict[str, Any]:
    """Every lease idle (own lease: idle, or busy under `token`), no foreign yield request, no foreign queue head."""
    own: dict[str, Any] | None = None
    for p in sorted(leases.glob("*.json")):
        if p.name == _YIELD_FILE:
            continue
        rec = _read_json_object(p)
        if p.name == name:
            own = rec
            if token is not None:
                if not (rec.get("owner_token") == token and rec.get("state") == "busy"
                        and rec.get("status") == "busy" and rec.get("pid") == os.getpid()):
                    raise RuntimeError(f"GPU bridge lease {name} is not busy under our owner_token/pid after claim "
                                       "(fail-closed).")
                continue
        states = [rec[k] for k in ("state", "status") if k in rec]
        if not states or any(v != "idle" for v in states):
            raise RuntimeError(f"GPU bridge lease {p.name} is not idle (state={rec.get('state')!r}, "
                               f"status={rec.get('status')!r}; fail-closed).")
    if own is None:
        raise RuntimeError(f"GPU bridge lease {name} vanished (fail-closed).")
    stem = Path(name).stem
    own_slugs = {s for v in (own.get("project"), own.get("agent"), stem, stem.removesuffix("_gpu"))
                 if (s := _norm_project(v))}
    yreq = leases / _YIELD_FILE
    if yreq.exists():
        rec = _read_json_object(yreq)
        if _is_active(rec) and _norm_project(rec.get("project")) not in own_slugs:
            raise RuntimeError(f"GPU bridge yield request active for {rec.get('project')!r} (fail-closed).")
    tickets = [(r, n) for r, n in _read_queue_tickets(leases / "queue") if _is_active(r)]
    if tickets:
        head, head_name = min(tickets, key=_ticket_order)
        if _norm_project(head.get("project")) not in own_slugs and head.get("lease") != name:
            raise RuntimeError(f"GPU bridge queue head {head_name} belongs to {head.get('project')!r} (fail-closed).")
    return own


def _bridge_release(leases: Path, name: str, token: str) -> str | None:
    """Publish idle only while our owner_token still holds the lease (re-checked right before os.replace);
    returns a cleanup error, never raises."""
    try:
        rec = _read_json_object(leases / name)
        if rec.get("owner_token") != token:
            return f"GPU bridge lease {name} owner_token changed; foreign lease left untouched (fail-closed)."
        _write_lease(leases / name, rec, None, expect_token=token)
    except Exception as exc:
        return f"GPU bridge lease {name} release failed: {exc}"
    return None


def _verify_no_foreign_compute_apps() -> None:
    """Fail closed unless the GPU is idle with no foreign active compute process (allows Windows WDDM [N/A] hooks
    strictly when every GPU reports 0 MiB used and 0% utilization)."""
    try:
        apps_out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL, timeout=4, text=True,
        )
        gpu_out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL, timeout=4, text=True,
        )
    except Exception as exc:
        raise RuntimeError(f"nvidia-smi compute-apps query failed (fail-closed): {exc}") from exc
    gpu_lines = [ln.strip() for ln in gpu_out.splitlines() if ln.strip()]
    if not gpu_lines:
        raise RuntimeError("Empty nvidia-smi GPU exclusivity output (fail-closed).")
    max_used, max_util = 0.0, 0.0
    for ln in gpu_lines:
        parts = [p.strip() for p in ln.split(",")]
        try:
            used_mb, util = (float(parts[0]), float(parts[1])) if len(parts) == 2 else (math.nan, math.nan)
        except ValueError as exc:
            raise RuntimeError(f"Unparseable nvidia-smi GPU exclusivity line {ln!r} (fail-closed).") from exc
        if not (math.isfinite(used_mb) and used_mb >= 0.0 and math.isfinite(util) and util >= 0.0):
            raise RuntimeError(f"Unparseable nvidia-smi GPU exclusivity line {ln!r} (fail-closed).")
        max_used, max_util = max(max_used, used_mb), max(max_util, util)
    for line in filter(None, (ln.strip() for ln in apps_out.splitlines())):
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 2 or not re.fullmatch(r"\d+", parts[0]):
            raise RuntimeError(f"Unparseable nvidia-smi compute-app line {line!r} (fail-closed).")
        mem_na = parts[1].upper() == "[N/A]"
        if not mem_na:
            try:
                mem_val = float(parts[1])
            except ValueError as exc:
                raise RuntimeError(f"Unparseable nvidia-smi compute-app line {line!r} (fail-closed).") from exc
            if not (math.isfinite(mem_val) and mem_val >= 0.0):
                raise RuntimeError(f"Unparseable nvidia-smi compute-app line {line!r} (fail-closed).")
        if int(parts[0]) != os.getpid() and not (os.name == "nt" and mem_na and max_used == 0.0 and max_util == 0.0):
            raise RuntimeError(f"Foreign GPU compute process pid={parts[0]} is running (fail-closed).")
    if max_used > 0.0 or max_util > 0.0:
        raise RuntimeError(f"GPU is not exclusive (used_mb={max_used}, util={max_util}; fail-closed).")


@contextlib.contextmanager
def _exclusive_gpu_lock(path: Path, *, require_bridge: bool = True) -> Iterator[None]:
    """Cross-process, non-blocking exclusive lock on `path`; fails closed if another job holds it.

    Also holds `<leases>/gpu_lease.lock` (ATLAS_GPU_BRIDGE_LEASES_DIR / ATLAS_GPU_LEASE_NAME) and a
    token-owned busy lease for the whole body (verify -> no foreign GPU compute process -> publish -> re-verify,
    token-safe idle on every exit). Missing bridge config fails closed unless the caller explicitly passes
    `require_bridge=False` (local-lock-only mode).
    Also fails closed on an active foreign `yield_request.json` or `queue/*.json` head. Projects match by slug
    (`_norm_project`) of the own lease's `project`/`agent`/file stem (`lease` == our filename also matches); queue
    head = smallest int `enqueued_ns`, else earliest `created_utc`/`enqueued_at`/`created_at`, then filename.
    """
    if type(require_bridge) is not bool:
        raise TypeError(f"require_bridge must be a bool, got {require_bridge!r}")
    bridge = _bridge_config()
    if bridge is None and require_bridge:
        raise RuntimeError(f"GPU bridge lease coordination required: set {_BRIDGE_DIR_ENV} and {_LEASE_NAME_ENV} "
                           "(fail-closed).")
    with _os_file_lock(path):
        if bridge is None:
            yield
            return
        leases, name = bridge
        with _os_file_lock(leases / "gpu_lease.lock"):
            own = _bridge_verify(leases, name, None)
            _verify_no_foreign_compute_apps()
            token = uuid.uuid4().hex
            _write_lease(leases / name, own, token, expect_idle=True)
            try:
                _bridge_verify(leases, name, token)
                yield
            except BaseException as exc:
                err = _bridge_release(leases, name, token)
                if err is not None:
                    exc.add_note(err)
                raise
            err = _bridge_release(leases, name, token)
            if err is not None:
                raise RuntimeError(err)


def _parse_cuda_device(device: Any) -> tuple[bool, int | None]:
    """Pure parse (no torch): (is_cuda, explicit ordinal or None for bare "cuda"); malformed CUDA fails closed."""
    s = str(device).strip().lower()
    m = re.fullmatch(r"cuda(?::(\d+))?", s)
    if m is None:
        if s.startswith("cuda"):
            raise ValueError(f"Malformed CUDA device {device!r} (fail-closed).")
        return False, None
    return True, None if m.group(1) is None else int(m.group(1))


def _current_cuda_ordinal() -> int:
    """PyTorch's current CUDA device for a bare "cuda"; 0 when torch is absent or CUDA is unavailable.
    May initialize CUDA, so `cuda_admission` calls it only once the exclusive lock is held."""
    try:
        import torch
    except ImportError:
        return 0
    if not torch.cuda.is_available():
        return 0
    return int(torch.cuda.current_device())


@contextlib.contextmanager
def cuda_admission(device: Any, *, lock_path: Path | None = None) -> Iterator[int | None]:
    """Canonical CUDA admission: hold `_exclusive_gpu_lock(GPU_LOCK)` for the whole body and yield the
    nvidia-smi index of the REQUESTED device ("cuda:N" -> N; bare "cuda" -> torch's current device), resolved
    only once the lock is held, so no CUDA context exists before admission. CPU devices yield None without
    touching the lock, torch or nvidia-smi."""
    is_cuda, ordinal = _parse_cuda_device(device)
    if not is_cuda:
        yield None
        return
    with _exclusive_gpu_lock(GPU_LOCK if lock_path is None else lock_path):
        yield resolve_nvidia_smi_index(_current_cuda_ordinal() if ordinal is None else ordinal)
