"""Hardware thermal, power, and VRAM safety supervisor for local GPU runs.

Enforces the local RTX 5090 Laptop safety policy (fail-closed):
  - Rejects invalid config (max_temp_c > 76.0 or max_burst_seconds <= 0).
  - Reads Windows AC status directly via Win32 GetSystemPowerStatus (0.05 ms, no shell).
  - Queries nvidia-smi for the target GPU index and rejects non-finite or missing temp.
  - Requires AC online (True) and temp < max_temp_c at admission AND every checkpoint.
  - Tracks board power (W), peak temp (C), peak VRAM (MiB), and estimated GPU joules.
"""
from __future__ import annotations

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
    power_w = float(parts[2]) if parts[2] not in ("", "[N/A]", "N/A") else 0.0
    if not math.isfinite(power_w):
        power_w = 0.0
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
    )


class GpuThermalGuard:
    """Fail-closed burst supervisor with independent 1s watchdog thread (zero hot-path polling lag)."""

    HARD_MAX_TEMP_C = 76.0

    def __init__(
        self,
        *,
        gpu_index: int = 0,
        max_temp_c: float = 76.0,
        max_burst_seconds: float = 45.0,
        poll_interval_s: float = 1.0,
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
        self.max_burst_seconds = float(max_burst_seconds)
        self.poll_interval_s = max(0.25, float(poll_interval_s))
        self.require_ac = bool(require_ac)
        self.samples: list[GpuTelemetry] = []
        self.t_start: float | None = None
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

    def _watchdog_loop(self) -> None:
        while not self._stop_evt.wait(self.poll_interval_s):
            try:
                t = query_gpu_telemetry(gpu_index=self.gpu_index)
                with self._lock:
                    self.samples.append(t)
                self._validate(t, "watchdog")
                if self.t_start is not None and (time.perf_counter() - self.t_start) > self.max_burst_seconds:
                    raise RuntimeError(
                        f"GPU burst deadline exceeded in watchdog: > {self.max_burst_seconds:.1f}s."
                    )
            except BaseException as exc:
                with self._lock:
                    if self._trip_reason is None:
                        self._trip_reason = str(exc)
                return

    def admit(self) -> GpuTelemetry:
        """Fail-closed admission check + start independent 1s watchdog thread."""
        t = query_gpu_telemetry(gpu_index=self.gpu_index)
        with self._lock:
            self.samples.append(t)
        self._validate(t, "admission")
        self.t_start = time.perf_counter()
        self._stop_evt.clear()
        self._trip_reason = None
        self._watchdog = threading.Thread(target=self._watchdog_loop, name="gpu-thermal-watchdog", daemon=True)
        self._watchdog.start()
        return t

    def stop(self) -> None:
        """Stop background watchdog cleanly and capture one final telemetry sample."""
        self._stop_evt.set()
        if self._watchdog is not None:
            self._watchdog.join(timeout=3.0)
            self._watchdog = None
        try:
            t = query_gpu_telemetry(gpu_index=self.gpu_index)
            with self._lock:
                self.samples.append(t)
        except Exception:
            pass

    def __enter__(self) -> "GpuThermalGuard":
        self.admit()
        return self

    def __exit__(self, *_: Any) -> None:
        self.stop()

    def checkpoint(self, label: str = "", *, force_poll: bool = False) -> GpuTelemetry:
        """Instant in-memory watchdog + deadline check (zero hot-path subprocess stall)."""
        with self._lock:
            trip = self._trip_reason
            last = self.samples[-1] if self.samples else None
        if trip is not None:
            raise RuntimeError(f"Watchdog tripped before {label!r}: {trip}")
        if self.t_start is not None and (time.perf_counter() - self.t_start) > self.max_burst_seconds:
            raise RuntimeError(
                f"GPU burst deadline exceeded at {label!r}: > {self.max_burst_seconds:.1f}s."
            )
        if force_poll or last is None or (time.perf_counter() - last.timestamp) > (self.poll_interval_s * 3.0):
            t = query_gpu_telemetry(gpu_index=self.gpu_index)
            with self._lock:
                self.samples.append(t)
            self._validate(t, label)
            return t
        return last

    def summary(self) -> dict[str, Any]:
        with self._lock:
            samples = list(self.samples)
        if not samples:
            return {"samples": 0}
        temps = [s.temp_c for s in samples]
        watts = [s.power_w for s in samples]
        vram = [s.vram_used_mib for s in samples]
        joules = 0.0
        for a, b in zip(samples, samples[1:]):
            dt = max(0.0, b.timestamp - a.timestamp)
            joules += 0.5 * (a.power_w + b.power_w) * dt
        return {
            "gpu_index": self.gpu_index,
            "gpu_name": samples[0].name,
            "samples": len(samples),
            "start_temp_c": round(temps[0], 1),
            "peak_temp_c": round(max(temps), 1),
            "end_temp_c": round(temps[-1], 1),
            "mean_power_w": round(sum(watts) / len(watts), 1),
            "peak_power_w": round(max(watts), 1),
            "est_gpu_joules": round(joules, 1),
            "peak_vram_mib": round(max(vram), 1),
            "ac_online": all(s.ac_online is True for s in samples),
        }
