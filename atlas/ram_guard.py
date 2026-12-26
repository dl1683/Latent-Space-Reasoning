"""Host-RAM admission for large allocations. Unreadable telemetry refuses the allocation (fail-closed)."""
from __future__ import annotations

import ctypes
import math
import os
import sys

_PROC_MEMINFO = "/proc/meminfo"
_IS_DARWIN = sys.platform == "darwin"
# Host-RAM thresholds (GiB) of a shared 64 GiB workstation. `pace` caps the RAM in use on every host up to that size.
WORKSTATION_RAM_GIB = {"max": 56.0, "pace": 52.0, "resume": 50.0}
WORKSTATION_MAX_TOTAL_BYTES = 68 * 2**30  # a larger host has only the reserve, unless it is given a ceiling
HOST_RAM_RESERVE_BYTES = 2 * 2**30  # physical RAM an allocation must leave free; smaller hosts keep a share instead
MIN_RAM_RESERVE_BYTES = 3 * 2**28  # 0.75 GiB
MAX_HOST_RAM_ENV = "ATLAS_MAX_HOST_RAM_GIB"  # the cap on the RAM in use on the whole host, instead of the default one
RAM_RESERVE_ENVS = ("ATLAS_RAM_RESERVE_GIB", "LSR_CPU_RAM_FLOOR_GIB")  # free RAM to keep; the first one set wins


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


def _gib(value: object, what: str) -> float:
    """A limit given by a caller or the environment; one that cannot be read is refused, never ignored."""
    try:
        gib = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        gib = math.nan
    if not 0 < gib < math.inf:
        raise ValueError(f"{what} must be a finite positive GiB value")
    return gib


def host_ram_reserve_bytes(total: int) -> int:
    """Free RAM to keep on a host with `total` bytes: what the environment says (`RAM_RESERVE_ENVS`), else an eighth of
    it, but at least 0.75 GiB and at most 2 GiB."""
    for name in RAM_RESERVE_ENVS:
        if given := os.environ.get(name):
            return int(_gib(given, f"host RAM reserve ({name})") * 2**30)
    return min(HOST_RAM_RESERVE_BYTES, max(MIN_RAM_RESERVE_BYTES, total // 8))


def host_ram_ceiling_gib(total: int, ceiling_gib: float | None = None) -> float | None:
    """The most RAM that may be in use on a host with `total` bytes: `ceiling_gib`, else `ATLAS_MAX_HOST_RAM_GIB`, else
    52 GiB up to workstation size. None on a larger host, where only the reserve applies."""
    given = ceiling_gib if ceiling_gib is not None else os.environ.get(MAX_HOST_RAM_ENV) or None
    if given is not None:
        return _gib(given, f"host RAM ceiling (ceiling_gib or {MAX_HOST_RAM_ENV})")
    return WORKSTATION_RAM_GIB["pace"] if total <= WORKSTATION_MAX_TOTAL_BYTES else None


def admit_host_ram_allocation(nbytes: int, label: str, *, ceiling_gib: float | None = None) -> None:
    """Refuse a host allocation that would leave less than `host_ram_reserve_bytes` of physical RAM available, or
    bring the RAM in use up to `host_ram_ceiling_gib`.

    `used` is sampled at the call site, so resident generations and caches are included. This is an allocation
    admission check, not a guarantee against unrelated concurrent growth.
    """
    if isinstance(nbytes, bool) or not isinstance(nbytes, int) or nbytes < 0:
        raise ValueError("host allocation size must be a non-negative integer byte count")
    total, available = _host_ram_bytes()
    ceiling = host_ram_ceiling_gib(total, ceiling_gib)
    projected = (total - available + nbytes) / 2**30
    if ceiling is not None and not projected < ceiling:
        raise RuntimeError(f"projected host RAM {projected:.2f} GiB >= {ceiling:.2f} GiB before {label}; refusing")
    if nbytes == 0:
        return
    free_after, reserve = available - nbytes, host_ram_reserve_bytes(total)
    if free_after < reserve:
        raise RuntimeError(f"projected free host RAM {free_after / 2**30:.2f} GiB < "
                           f"{reserve / 2**30:.2f} GiB reserve before {label}; refusing (fail-closed)")
