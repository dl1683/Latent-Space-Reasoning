"""Hardware thermal, power, and VRAM safety supervisor for local GPU runs.

Enforces the local RTX 5090 Laptop safety policy (fail-closed):
  - Rejects invalid config (max_temp_c > 76.0 or max_burst_seconds <= 0).
  - Reads Windows AC status directly via Win32 GetSystemPowerStatus (0.05 ms, no shell).
  - Queries nvidia-smi for the target GPU index and rejects non-finite or missing temp.
  - Requires AC online (True) and temp < max_temp_c at admission AND every checkpoint.
  - Tracks board power (W), peak temp (C), peak VRAM (MiB), and estimated GPU joules.
"""
from __future__ import annotations

from collections import deque
import ctypes
from dataclasses import dataclass
import math
import subprocess
import threading
import time
from typing import Any


class _SYSTEM_POWER_STATUS(ctypes.Structure):
    _fields_ = [
        ("ACLineStatus", ctypes.c_byte),
        ("BatteryFlag", ctypes.c_byte),
        ("BatteryLifePercent", ctypes.c_byte),
        ("SystemStatusFlag", ctypes.c_byte),
        ("BatteryLifeTime", ctypes.c_ulong),
        ("BatteryFullLifeTime", ctypes.c_ulong),
    ]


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
        ok = ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(st))
        if not ok:
            return None
        if st.ACLineStatus == 1:
            return True
        if st.ACLineStatus == 0:
            return False
        return None
    except Exception:
        return None


def resolve_nvidia_smi_index(cuda_device: int = 0) -> int:
    """Resolve PyTorch CUDA device ordinal to exact nvidia-smi GPU index via UUID (fail-closed)."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available (fail-closed).")
    props = torch.cuda.get_device_properties(int(cuda_device))
    raw_uuid = str(getattr(props, "uuid", None) or "").strip().lower().removeprefix("gpu-").replace("-", "")
    if not raw_uuid:
        raise RuntimeError(f"CUDA device {cuda_device} has no UUID (fail-closed).")
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
        stderr=subprocess.DEVNULL,
        timeout=4,
        text=True,
    ).strip()
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2:
            idx_s, uuid_s = parts[0], parts[1].lower().replace("gpu-", "").replace("-", "")
            if uuid_s == raw_uuid:
                return int(idx_s)
    raise RuntimeError(f"Could not match CUDA device {cuda_device} UUID {raw_uuid!r} in nvidia-smi.")


def query_gpu_telemetry(*, gpu_index: int = 0) -> GpuTelemetry:
    """Query live GPU temp, power, and VRAM for `gpu_index` via nvidia-smi (fail-closed)."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                f"--id={int(gpu_index)}",
                "--query-gpu=name,temperature.gpu,power.draw,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            timeout=4,
            text=True,
        ).strip()
    except Exception as exc:
        raise RuntimeError(f"GPU telemetry unavailable (fail-closed): {exc}") from exc

    if not out:
        raise RuntimeError("nvidia-smi returned empty telemetry (fail-closed)")
    parts = [p.strip() for p in out.splitlines()[0].split(",")]
    if len(parts) < 5:
        raise RuntimeError(f"Unexpected nvidia-smi output: {out!r}")
    name = parts[0]
    temp_c = float(parts[1])
    if not math.isfinite(temp_c) or temp_c <= 0.0:
        raise RuntimeError(f"Invalid non-finite/non-positive GPU temp: {temp_c!r}")
    power_missing = parts[2] in ("", "[N/A]", "N/A")
    power_w = 0.0 if power_missing else float(parts[2])
    if not math.isfinite(power_w):
        power_w = 0.0
        power_missing = True
    vram_used = float(parts[3])
    vram_total = float(parts[4])
    return GpuTelemetry(
        timestamp=time.perf_counter(),
        gpu_index=int(gpu_index),
        name=name,
        temp_c=temp_c,
        power_w=power_w,
        vram_used_mib=vram_used,
        vram_total_mib=vram_total,
        ac_online=query_ac_online(),
        power_missing=power_missing,
    )


class GpuThermalGuard:
    """Fail-closed burst supervisor with 0.5s watchdog: smooth cooldown at >=70C, hard abort at <=76C."""

    HARD_MAX_TEMP_C = 76.0

    def __init__(
        self,
        *,
        gpu_index: int = 0,
        max_temp_c: float = 74.0,
        soft_temp_c: float = 70.0,
        resume_temp_c: float = 65.0,
        max_burst_seconds: float = 120.0,
        poll_interval_s: float = 0.5,
        require_ac: bool = True,
    ) -> None:
        if not math.isfinite(max_temp_c) or max_temp_c <= 30.0 or max_temp_c > self.HARD_MAX_TEMP_C:
            raise ValueError(
                f"max_temp_c must be in (30, {self.HARD_MAX_TEMP_C}], got {max_temp_c}"
            )
        if not math.isfinite(max_burst_seconds) or max_burst_seconds <= 0.0:
            raise ValueError(f"max_burst_seconds must be positive finite, got {max_burst_seconds}")
        self.gpu_index = int(gpu_index)
        self.max_temp_c = float(max_temp_c)
        self.soft_temp_c = float(min(soft_temp_c, max_temp_c - 2.0))
        self.resume_temp_c = float(min(resume_temp_c, self.soft_temp_c - 2.0))
        self.max_burst_seconds = float(max_burst_seconds)
        self.poll_interval_s = max(0.25, float(poll_interval_s))
        self.require_ac = bool(require_ac)
        self._max_samples: int = 4096
        self.samples: deque[GpuTelemetry] = deque(maxlen=self._max_samples)
        self.t_start: float | None = None
        self.cooldown_pauses: int = 0
        self._burst_start_idx: int = 0
        self._burst_cooldown_start: int = 0
        self._burst_cooldown_final: int | None = None
        self._burst_active: bool = False
        self._life_agg: dict[str, Any] = self._new_agg()
        self._burst_agg: dict[str, Any] = self._new_agg()
        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._trip_reason: str | None = None
        self._watchdog: threading.Thread | None = None

    def _validate(self, t: GpuTelemetry, label: str) -> None:
        if self.require_ac and t.ac_online is not True:
            raise RuntimeError(
                f"GPU halted at {label!r}: AC power not confirmed online (ac_online={t.ac_online})."
            )
        if not math.isfinite(t.temp_c) or t.temp_c >= self.max_temp_c:
            raise RuntimeError(
                f"GPU thermal cutoff at {label!r}: {t.temp_c:.1f}C >= {self.max_temp_c:.1f}C."
            )

    @staticmethod
    def _new_agg() -> dict[str, Any]:
        return {
            "count": 0, "gpu_name": "", "start_temp_c": None, "peak_temp_c": -math.inf, "end_temp_c": None,
            "valid_power_count": 0, "sum_power_w": 0.0, "peak_power_w": -math.inf, "missing_power": 0,
            "joules": 0.0, "peak_vram_mib": -math.inf, "ac_online": True, "prev": None,
        }

    @staticmethod
    def _update_agg(agg: dict[str, Any], t: GpuTelemetry) -> None:
        if agg["count"] == 0:
            agg["gpu_name"] = t.name
            agg["start_temp_c"] = t.temp_c
        prev: GpuTelemetry | None = agg["prev"]
        if prev is not None and not prev.power_missing and not t.power_missing:
            dt = max(0.0, t.timestamp - prev.timestamp)
            agg["joules"] += 0.5 * (prev.power_w + t.power_w) * dt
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
        if t.ac_online is not True:
            agg["ac_online"] = False
        agg["prev"] = t

    def _append_sample_locked(self, t: GpuTelemetry) -> None:
        self._update_agg(self._life_agg, t)
        if self._burst_active:
            self._update_agg(self._burst_agg, t)
        if self.samples.maxlen != self._max_samples:
            self.samples = deque(self.samples, maxlen=self._max_samples)
        was_full = len(self.samples) == self._max_samples
        self.samples.append(t)
        if was_full:
            self._burst_start_idx = max(0, self._burst_start_idx - 1)

    def _watchdog_loop(self) -> None:
        while not self._stop_evt.wait(self.poll_interval_s):
            try:
                t = query_gpu_telemetry(gpu_index=self.gpu_index)
                err: str | None = None
                try:
                    self._validate(t, "watchdog")
                    if self.t_start is not None and (time.perf_counter() - self.t_start) > self.max_burst_seconds:
                        err = f"GPU burst deadline exceeded in watchdog: > {self.max_burst_seconds:.1f}s."
                except BaseException as exc:
                    err = str(exc)
                with self._lock:
                    self._append_sample_locked(t)
                    if err is not None and self._trip_reason is None:
                        self._trip_reason = err
                if err is not None:
                    return
            except BaseException as exc:
                with self._lock:
                    if self._trip_reason is None:
                        self._trip_reason = str(exc)
                return

    def admit(self) -> GpuTelemetry:
        """Fail-closed admission check + start independent 1s watchdog thread."""
        t = query_gpu_telemetry(gpu_index=self.gpu_index)
        self._validate(t, "admission")
        with self._lock:
            self._burst_start_idx = len(self.samples)
            self._burst_cooldown_start = self.cooldown_pauses
            self._burst_cooldown_final = None
            self._burst_active = True
            self._life_agg["prev"] = None
            self._burst_agg = self._new_agg()
            self._append_sample_locked(t)
            self._trip_reason = None
        self.t_start = time.perf_counter()
        self._stop_evt.clear()
        self._watchdog = threading.Thread(target=self._watchdog_loop, name="gpu-thermal-watchdog", daemon=True)
        self._watchdog.start()
        return t

    def stop(self, *, raise_on_trip: bool = False) -> None:
        """Stop background watchdog cleanly; optionally raise if an in-flight trip occurred."""
        self._stop_evt.set()
        wd = self._watchdog
        still_alive = False
        if wd is not None:
            wd.join(timeout=5.0)
            if not wd.is_alive():
                self._watchdog = None
            else:
                still_alive = True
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

    def checkpoint(self, label: str = "", *, force_poll: bool = False) -> GpuTelemetry:
        """Fail-closed in-memory watchdog check; only explicit force_poll=True calls nvidia-smi."""
        with self._lock:
            trip = self._trip_reason
            last = self.samples[-1] if self.samples else None
        if trip is not None:
            raise RuntimeError(f"Watchdog tripped before {label!r}: {trip}")
        if force_poll:
            t = query_gpu_telemetry(gpu_index=self.gpu_index)
            err: str | None = None
            try:
                self._validate(t, label)
            except BaseException as exc:
                err = str(exc)
            with self._lock:
                self._append_sample_locked(t)
                if err is not None and self._trip_reason is None:
                    self._trip_reason = err
                trip_after = self._trip_reason
            if trip_after is not None:
                raise RuntimeError(trip_after)
            if self.t_start is not None and (time.perf_counter() - self.t_start) > self.max_burst_seconds:
                raise RuntimeError(
                    f"GPU burst deadline exceeded at {label!r}: > {self.max_burst_seconds:.1f}s."
                )
            return t

        if self.t_start is not None and (time.perf_counter() - self.t_start) > self.max_burst_seconds:
            raise RuntimeError(
                f"GPU burst deadline exceeded at {label!r}: > {self.max_burst_seconds:.1f}s."
            )
        if last is None:
            raise RuntimeError(f"GPU telemetry missing at {label!r} (fail-closed).")
        age = time.perf_counter() - last.timestamp
        if age > max(self.poll_interval_s * 4.0, 5.0):
            raise RuntimeError(f"GPU telemetry stale at {label!r}: age={age:.1f}s (fail-closed).")
        return last

    def pace(
        self,
        *,
        soft_temp_c: float | None = None,
        sleep_s: float = 1.5,
        duty_sleep_s: float = 0.0,
        max_wait_s: float = 25.0,
    ) -> None:
        """True duty-cycle pacing: optional micro-breather + fail-closed cooldown when >= soft_temp_c."""
        if duty_sleep_s > 0.0:
            time.sleep(float(duty_sleep_s))
        soft = self.soft_temp_c if soft_temp_c is None else float(soft_temp_c)
        t = self.checkpoint("pace_check")
        if t.temp_c < soft:
            return
        self.cooldown_pauses += 1
        waited = 0.0
        while waited < max_wait_s:
            step = min(float(sleep_s), max_wait_s - waited)
            if step <= 0.0:
                break
            time.sleep(step)
            waited += step
            t = self.checkpoint("pace_cool_wait")
            if t.temp_c <= self.resume_temp_c:
                return
        t = self.checkpoint("pace_cool_timeout")
        if t.temp_c > self.resume_temp_c:
            raise RuntimeError(
                f"GPU failed to cool to <= {self.resume_temp_c:.1f}C after {waited:.1f}s (still {t.temp_c:.1f}C; fail-closed)."
            )

    def _summarize_samples(self, samples: list[GpuTelemetry], cooldown_pauses: int) -> dict[str, Any]:
        if not samples:
            return {"samples": 0}
        temps = [s.temp_c for s in samples]
        valid_watts = [s.power_w for s in samples if not s.power_missing]
        missing_power = len(samples) - len(valid_watts)
        vram = [s.vram_used_mib for s in samples]
        joules = 0.0
        for a, b in zip(samples, samples[1:]):
            if a.power_missing or b.power_missing:
                continue
            dt = max(0.0, b.timestamp - a.timestamp)
            joules += 0.5 * (a.power_w + b.power_w) * dt
        return {
            "gpu_index": self.gpu_index,
            "gpu_name": samples[0].name,
            "samples": len(samples),
            "start_temp_c": round(temps[0], 1),
            "peak_temp_c": round(max(temps), 1),
            "end_temp_c": round(temps[-1], 1),
            "mean_power_w": round(sum(valid_watts) / len(valid_watts), 1) if valid_watts else None,
            "peak_power_w": round(max(valid_watts), 1) if valid_watts else None,
            "est_gpu_joules": round(joules, 1) if len(samples) >= 2 and missing_power == 0 else None,
            "power_missing_samples": missing_power,
            "peak_vram_mib": round(max(vram), 1),
            "cooldown_pauses": cooldown_pauses,
            "ac_online": all(s.ac_online is True for s in samples),
        }

    def _summarize_agg(self, agg: dict[str, Any], cooldown_pauses: int) -> dict[str, Any]:
        n = int(agg["count"])
        if n == 0:
            return {"samples": 0}
        vc = int(agg["valid_power_count"])
        mp = int(agg["missing_power"])
        return {
            "gpu_index": self.gpu_index,
            "gpu_name": agg["gpu_name"],
            "samples": n,
            "start_temp_c": round(float(agg["start_temp_c"]), 1),
            "peak_temp_c": round(float(agg["peak_temp_c"]), 1),
            "end_temp_c": round(float(agg["end_temp_c"]), 1),
            "mean_power_w": round(float(agg["sum_power_w"]) / vc, 1) if vc else None,
            "peak_power_w": round(float(agg["peak_power_w"]), 1) if vc else None,
            "est_gpu_joules": round(float(agg["joules"]), 1) if n >= 2 and mp == 0 else None,
            "power_missing_samples": mp,
            "peak_vram_mib": round(float(agg["peak_vram_mib"]), 1),
            "cooldown_pauses": cooldown_pauses,
            "ac_online": bool(agg["ac_online"]),
        }

    def burst_summary(self) -> dict[str, Any]:
        """Telemetry summary strictly for the most recent admit()..stop() burst (O(1) lossless aggregates)."""
        with self._lock:
            agg = dict(self._burst_agg)
            pauses = (
                self._burst_cooldown_final
                if self._burst_cooldown_final is not None
                else (self.cooldown_pauses - self._burst_cooldown_start)
            )
        return self._summarize_agg(agg, pauses)

    def summary(self) -> dict[str, Any]:
        """Lifetime telemetry summary across all samples (O(1) lossless aggregates, never loses evicted peaks)."""
        with self._lock:
            agg = dict(self._life_agg)
            pauses = self.cooldown_pauses
        return self._summarize_agg(agg, pauses)
