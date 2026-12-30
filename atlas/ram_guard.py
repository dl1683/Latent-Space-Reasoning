"""Host-RAM admission for large allocations. Unreadable telemetry refuses the allocation (fail-closed)."""
from __future__ import annotations

import contextlib
import ctypes
import errno
import json
import math
import os
import subprocess
import sys
import threading
import time
from typing import Iterable

_PROC_MEMINFO = "/proc/meminfo"
_IS_DARWIN = sys.platform == "darwin"
# Host-RAM thresholds (GiB) of a shared 64 GiB workstation. `pace` caps the RAM in use on every host up to that size.
WORKSTATION_RAM_GIB = {"max": 56.0, "pace": 52.0, "resume": 50.0}
WORKSTATION_MAX_TOTAL_BYTES = 68 * 2**30  # a larger host has only the reserve, unless it is given a ceiling
HOST_RAM_RESERVE_BYTES = 2 * 2**30  # physical RAM an allocation must leave free; smaller hosts keep a share instead
MIN_RAM_RESERVE_BYTES = 3 * 2**28  # 0.75 GiB
MAX_HOST_RAM_ENV = "ATLAS_MAX_HOST_RAM_GIB"  # the cap on the RAM in use on the whole host, instead of the default one
RAM_RESERVE_ENVS = ("ATLAS_RAM_RESERVE_GIB", "LSR_CPU_RAM_FLOOR_GIB")  # free RAM to keep; the first one set wins
MAX_TREE_RSS_ENV = "ATLAS_MAX_TREE_RSS_GIB"
TIMING_ENV = "ATLAS_TIMING_LOG"
_TIMING_STARTED = time.monotonic()
_TIMING_LOCK = threading.Lock()
_PEAK_TREE_RSS_BYTES: int | None = None


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [("cb", ctypes.c_uint32), ("PageFaultCount", ctypes.c_uint32)] + [
        (name, ctypes.c_size_t) for name in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                                             "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
                                             "PagefileUsage", "PeakPagefileUsage")]


class _PROCESSENTRY32W(ctypes.Structure):
    _fields_ = [("dwSize", ctypes.c_uint32), ("cntUsage", ctypes.c_uint32), ("th32ProcessID", ctypes.c_uint32),
                ("th32DefaultHeapID", ctypes.c_size_t), ("th32ModuleID", ctypes.c_uint32), ("cntThreads", ctypes.c_uint32),
                ("th32ParentProcessID", ctypes.c_uint32), ("pcPriClassBase", ctypes.c_int32), ("dwFlags", ctypes.c_uint32),
                ("szExeFile", ctypes.c_wchar * 260)]


def process_rss_bytes(pid: int | None = None) -> int | None:
    """Resident bytes of one process, or None when the operating system cannot provide them."""
    pid = os.getpid() if pid is None else pid
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0 or (os.name == "nt" and pid > 0xFFFFFFFF):
        return None
    try:
        if os.name == "nt":
            kernel = ctypes.WinDLL("kernel32", use_last_error=True)
            handle = ctypes.c_void_p
            kernel.OpenProcess.argtypes, kernel.OpenProcess.restype = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32], handle
            kernel.CloseHandle.argtypes, kernel.CloseHandle.restype = [handle], ctypes.c_int
            kernel.K32GetProcessMemoryInfo.argtypes = [handle, ctypes.c_void_p, ctypes.c_uint32]
            kernel.K32GetProcessMemoryInfo.restype = ctypes.c_int
            process = kernel.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
            if not process:
                return None
            try:
                counters = _PROCESS_MEMORY_COUNTERS(cb=ctypes.sizeof(_PROCESS_MEMORY_COUNTERS))
                return int(counters.WorkingSetSize) if kernel.K32GetProcessMemoryInfo(
                    process, ctypes.byref(counters), counters.cb) else None
            finally:
                kernel.CloseHandle(process)
        if _IS_DARWIN:
            shown = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True, timeout=2)
            return int(shown.stdout.strip()) * 1024 if shown.returncode == 0 and shown.stdout.strip() else None
        with open(f"/proc/{pid}/status", encoding="ascii") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return None


def _process_rows() -> tuple[list[tuple[int, int, int | None]], bool] | None:
    """(pid, parent pid, resident bytes) rows, and whether process enumeration was complete."""
    try:
        if os.name == "nt":
            kernel = ctypes.WinDLL("kernel32", use_last_error=True)
            handle = ctypes.c_void_p
            kernel.CreateToolhelp32Snapshot.argtypes, kernel.CreateToolhelp32Snapshot.restype = [ctypes.c_uint32, ctypes.c_uint32], handle
            kernel.Process32FirstW.argtypes, kernel.Process32FirstW.restype = [handle, ctypes.c_void_p], ctypes.c_int
            kernel.Process32NextW.argtypes, kernel.Process32NextW.restype = [handle, ctypes.c_void_p], ctypes.c_int
            kernel.CloseHandle.argtypes, kernel.CloseHandle.restype = [handle], ctypes.c_int
            snapshot = kernel.CreateToolhelp32Snapshot(0x2, 0)  # TH32CS_SNAPPROCESS
            if not snapshot or snapshot == ctypes.c_void_p(-1).value:
                return None
            try:
                rows, entry = [], _PROCESSENTRY32W(dwSize=ctypes.sizeof(_PROCESSENTRY32W))
                ctypes.set_last_error(0)
                more = kernel.Process32FirstW(snapshot, ctypes.byref(entry))
                while more:
                    rows.append((int(entry.th32ProcessID), int(entry.th32ParentProcessID), 0))
                    ctypes.set_last_error(0)
                    more = kernel.Process32NextW(snapshot, ctypes.byref(entry))
                if ctypes.get_last_error() != 18:  # ERROR_NO_MORE_FILES
                    return None
                return rows, True
            finally:
                kernel.CloseHandle(snapshot)
        if _IS_DARWIN:
            shown = subprocess.run(["ps", "-eo", "pid=,ppid=,rss="], capture_output=True, text=True, timeout=3)
            if shown.returncode:
                return None
            return [(int(pid), int(ppid), int(rss) * 1024) for pid, ppid, rss in
                    (line.split() for line in shown.stdout.splitlines() if line.strip())], True
        rows, complete = [], True
        with os.scandir("/proc") as entries:
            for entry in entries:
                if not entry.name.isdigit():
                    continue
                try:
                    fields = {}
                    with open(entry.path + "/status", encoding="ascii") as fh:
                        for line in fh:
                            key, _, rest = line.partition(":")
                            if key in ("PPid", "VmRSS") and rest.split():
                                fields[key] = rest.split()[0]
                    ppid = int(fields["PPid"])
                    try:
                        rss = int(fields["VmRSS"]) * 1024 if "VmRSS" in fields else None
                    except ValueError:
                        rss = None
                    rows.append((int(entry.name), ppid, rss))
                except OSError as exc:
                    if exc.errno not in (errno.ENOENT, errno.ESRCH):
                        complete = False
                except (KeyError, ValueError):
                    complete = False
        return rows, complete
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def _pid(value: object, name: str) -> int:
    """One OS process id, validated before a Windows call can truncate it."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1 or os.name == "nt" and value > 0xFFFFFFFF:
        raise ValueError(f"{name} must be a valid process id")
    return value


def process_tree_rss_bytes(root_pid: int | None = None, *, extra_pids: Iterable[int] = (),
                           strict: bool = False) -> dict[str, int] | None:
    """Resident bytes of a process and its descendants; strict refuses an incomplete requested tree."""
    root = _pid(os.getpid() if root_pid is None else root_pid, "root_pid")
    extras = {_pid(pid, "extra_pids entry") for pid in extra_pids}
    root_rss = process_rss_bytes(root)
    if root_rss is None or (found := _process_rows()) is None:
        return None
    rows, complete = found
    if strict and not complete:
        return None
    parents = {pid: ppid for pid, ppid, _ in rows}
    resident = {pid: rss for pid, _, rss in rows if rss is not None and rss > 0}
    descendants, frontier = {root}, [root]
    while frontier:
        parent = frontier.pop()
        for pid, ppid in parents.items():
            if ppid == parent and pid not in descendants:
                descendants.add(pid)
                frontier.append(pid)
    children, count = 0, 1
    for pid in (descendants | extras) - {root}:
        rss = resident[pid] if pid in resident else process_rss_bytes(pid)
        if rss is None:
            if strict:
                return None
            continue
        children += rss
        count += 1
    return {"self_rss_bytes": root_rss, "children_rss_bytes": children,
            "tree_rss_bytes": root_rss + children, "process_count": count}


def timing_enabled() -> bool:
    return bool(os.environ.get(TIMING_ENV))


def _write_timing(path: str, stage: str, elapsed_ms: float, cpu_ms: float, extra: dict) -> None:
    global _PEAK_TREE_RSS_BYTES
    try:
        measured = process_tree_rss_bytes() or {name: None for name in (
            "self_rss_bytes", "children_rss_bytes", "tree_rss_bytes")}
        with _TIMING_LOCK:
            if (tree := measured["tree_rss_bytes"]) is not None:
                _PEAK_TREE_RSS_BYTES = tree if _PEAK_TREE_RSS_BYTES is None else max(_PEAK_TREE_RSS_BYTES, tree)
            doc = {**extra, "stage": stage, "elapsed_ms": elapsed_ms, "cpu_ms": cpu_ms,
                   "since_start_ms": (time.monotonic() - _TIMING_STARTED) * 1000, "pid": os.getpid(), **measured,
                   "peak_tree_rss_bytes": _PEAK_TREE_RSS_BYTES}
            data = (json.dumps(doc, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")
            fd = os.open(path, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o600)
            try:
                os.write(fd, data)
            finally:
                os.close(fd)
    except Exception:
        pass


@contextlib.contextmanager
def timing_stage(stage: str, **extra):
    """Measure one stage only when explicitly requested; logging failures never affect the measured work."""
    path = os.environ.get(TIMING_ENV)
    if not path:
        yield
        return
    began, cpu = time.monotonic(), time.process_time()
    try:
        yield
    finally:
        _write_timing(path, stage, (time.monotonic() - began) * 1000,
                      (time.process_time() - cpu) * 1000, extra)


def timing_event(stage: str, **extra) -> None:
    if path := os.environ.get(TIMING_ENV):
        _write_timing(path, stage, 0.0, 0.0, extra)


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




def _gib(value: object, what: str) -> float:
    """A limit given by a caller or the environment; one that cannot be read is refused, never ignored."""
    try:
        gib = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        gib = math.nan
    if not 0 < gib < math.inf:
        raise ValueError(f"{what} must be a finite positive GiB value")
    return gib


def admit_process_tree_rss(extra_bytes: int, label: str, *, max_tree_bytes: int | None = None,
                           extra_pids: Iterable[int] = ()) -> dict[str, int] | None:
    """Admit growth against an optional process-tree ceiling; active ceilings fail closed without telemetry."""
    if isinstance(extra_bytes, bool) or not isinstance(extra_bytes, int) or extra_bytes < 0:
        raise ValueError("process-tree allocation size must be a non-negative integer byte count")
    if max_tree_bytes is not None and (isinstance(max_tree_bytes, bool) or not isinstance(max_tree_bytes, int)
                                      or max_tree_bytes < 0):
        raise ValueError("process-tree RSS ceiling must be a non-negative integer byte count")
    extras = tuple(extra_pids)
    for pid in extras:
        _pid(pid, "extra_pids entry")
    given = os.environ.get(MAX_TREE_RSS_ENV)
    ceiling = max_tree_bytes if max_tree_bytes is not None else (
        int(_gib(given, f"process-tree RSS ceiling ({MAX_TREE_RSS_ENV})") * 2**30) if given else None)
    if ceiling is None:
        return None
    measured = process_tree_rss_bytes(extra_pids=extras, strict=True)
    if measured is None:
        raise RuntimeError(f"process-tree RSS is unreadable before {label}; refusing (fail-closed)")
    projected = measured["tree_rss_bytes"] + extra_bytes
    if projected >= ceiling:
        raise RuntimeError(f"projected process-tree RSS {projected} bytes >= {ceiling} bytes before {label}; refusing")
    return measured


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
