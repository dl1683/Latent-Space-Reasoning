"""Host-RAM admission for large allocations. Unreadable telemetry refuses the allocation (fail-closed)."""
from __future__ import annotations

import ctypes
import math
import os
import sys

_PROC_MEMINFO = "/proc/meminfo"
_IS_DARWIN = sys.platform == "darwin"
# Host-RAM thresholds (GiB). `pace` is the default admission ceiling.
WORKSTATION_RAM_GIB = {"max": 56.0, "pace": 52.0, "resume": 50.0}
HOST_RAM_RESERVE_BYTES = 2 * 2**30  # physical RAM every admitted host allocation must leave free


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + [
        (f, ctypes.c_ulonglong) for f in ("ullTotalPhys", "ullAvailPhys", "ullTotalPageFile", "ullAvailPageFile",
                                          "ullTotalVirtual", "ullAvailVirtual", "ullAvailExtendedVirtual")]


def _darwin_ram_bytes() -> tuple[int, int]:
    """(total, available) host RAM bytes on macOS from sysctl. macOS keeps few pages free, so available counts
    free, purgeable and file-backed pages: memory it reclaims without compressing or swapping."""
    libc = ctypes.CDLL(None, use_errno=True)

    def read(name: str) -> int:
        # Zeroed 8-byte buffer: a 4-byte counter fills its low bytes (macOS is little-endian).
        value, size = ctypes.c_uint64(0), ctypes.c_size_t(8)
        rc = libc.sysctlbyname(name.encode("ascii"), ctypes.byref(value), ctypes.byref(size), None, ctypes.c_size_t(0))
        if rc != 0 or size.value not in (4, 8):
            raise RuntimeError(f"sysctl {name} unreadable (fail-closed).")
        return int(value.value)

    page = read("vm.pagesize")
    return read("hw.memsize"), page * sum(read(f"vm.page_{k}_count") for k in ("free", "purgeable", "pageable_external"))


def _host_ram_bytes() -> tuple[int, int]:
    """(total, available) physical RAM bytes: Win32 GlobalMemoryStatusEx, macOS sysctl or /proc/meminfo."""
    if os.name == "nt":
        st = _MEMORYSTATUSEX(dwLength=ctypes.sizeof(_MEMORYSTATUSEX))
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            raise RuntimeError("GlobalMemoryStatusEx failed (fail-closed).")
        total, available = int(st.ullTotalPhys), int(st.ullAvailPhys)
    elif _IS_DARWIN:
        total, available = _darwin_ram_bytes()
    else:
        with open(_PROC_MEMINFO, encoding="ascii") as fh:
            kib = {key: int(rest.split()[0]) for key, _, rest in (line.partition(":") for line in fh)
                   if key in ("MemTotal", "MemAvailable")}
        if len(kib) != 2:
            raise RuntimeError(f"{_PROC_MEMINFO} lacks MemTotal/MemAvailable (fail-closed).")
        total, available = kib["MemTotal"] * 1024, kib["MemAvailable"] * 1024
    if total <= 0 or not 0 <= available <= total:
        raise RuntimeError(f"Invalid host RAM reading: total {total}, available {available} bytes (fail-closed).")
    return total, available


def _host_ram_used_gib() -> float:
    total, available = _host_ram_bytes()
    return (total - available) / 2**30


def _host_ram_available_gib() -> float:
    return _host_ram_bytes()[1] / 2**30


def admit_host_ram_allocation(nbytes: int, label: str, *, ceiling_gib: float | None = None) -> None:
    """Refuse a host allocation that would cross the RAM ceiling, or leave less than `HOST_RAM_RESERVE_BYTES` of
    physical RAM available (on any host size, whatever `ceiling_gib`).

    `used` is sampled at the call site, so resident generations and caches are included. This is an allocation
    admission check, not a guarantee against unrelated concurrent growth.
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
