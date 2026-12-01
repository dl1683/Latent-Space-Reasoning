"""Safety, pinning, hashing, and resource guards for Atlas Library v1."""
from __future__ import annotations

from datetime import datetime, timezone
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import re
import tempfile
import time
from typing import Any

import psutil

# Clamp numerical threads for fair, predictable laptop CPU execution unless caller already set them.
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "4")

# Mirror bench/schema.py exclusions strictly so no confirm/holdout/sealed/secret source is ever read.
FORBIDDEN_PATH_RE = re.compile(
    r"confirm|holdout|sealed|(?<![a-z])(?:secrets?|credentials?|id_rsa|id_ed25519)(?![a-z])",
    re.I,
)
# Title-level exclusion omits "credentials?" so legitimate banking "Credential Reissue" SOPs remain admissible
# while still blocking any confirm/holdout/sealed title (matches tasks/icici/README.md).
FORBIDDEN_TITLE_RE = re.compile(r"confirm|holdout|sealed", re.I)

PRIVATE_NAMES = {
    ".git",
    ".env",
    ".claude",
    ".irys",
    ".mcp.json",
    "__pycache__",
    "internal_agenda.md",
    "node_modules",
    ".venv",
}
FORBIDDEN_SUFFIXES = {".pem", ".pfx", ".key", ".kdbx"}

KEY_MATERIAL_RE = re.compile(
    r"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----|"
    r"\b(?:sk-(?:proj-|ant-)?[A-Za-z0-9_-]{24,}|AIza[A-Za-z0-9_-]{35}|"
    r"AKIA[A-Z0-9]{16}|gh[pousr]_[A-Za-z0-9]{32,}|github_pat_[A-Za-z0-9_]{30,})\b"
)

RAM_ADMISSION_BYTES = 50_000_000_000  # 50 GB admission ceiling
RAM_HARD_LIMIT_BYTES = 57_500_000_000  # 57.5 GB hard guard


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def is_link(path: Path) -> bool:
    if path.is_symlink() or getattr(path, "is_junction", lambda: False)():
        return True
    try:
        st = os.lstat(path)
        if getattr(st, "st_file_attributes", 0) & 0x400:  # Windows FILE_ATTRIBUTE_REPARSE_POINT
            return True
    except OSError:
        pass
    return False


def _has_link_component(path: Path, stop_at: Path | None = None) -> bool:
    cur = path
    stop_res = stop_at.resolve(strict=False) if stop_at is not None else None
    while True:
        if cur.exists() or cur.is_symlink():
            if is_link(cur):
                return True
        if stop_res is not None and cur.resolve(strict=False) == stop_res:
            break
        parent = cur.parent
        if parent == cur:
            break
        cur = parent
    return False


def allowed_path(path: Path) -> bool:
    for piece in path.parts:
        low = piece.casefold()
        if FORBIDDEN_PATH_RE.search(piece):
            return False
        if low in PRIVATE_NAMES or low.startswith(".env."):
            return False
        if Path(piece).suffix.casefold() in FORBIDDEN_SUFFIXES:
            return False
    return True


def allowed_title(title: str) -> bool:
    return not bool(FORBIDDEN_TITLE_RE.search(title or ""))


def checked_path(path: Path, root: Path | None = None, *, must_exist: bool = True) -> Path:
    path = Path(path)
    if not allowed_path(path):
        raise ValueError(f"Excluded path: {path.name}")
    if _has_link_component(path, root):
        raise ValueError(f"Symlink/junction/reparse-point refused: {path}")
    resolved = path.resolve(strict=must_exist)
    if not allowed_path(resolved):
        raise ValueError(f"Excluded resolved path: {resolved.name}")
    if root is not None:
        root_res = Path(root).resolve(strict=False)
        if not resolved.is_relative_to(root_res):
            raise ValueError(f"Path escapes root {root_res}: {resolved}")
    return resolved


def check_text_safe(text: str, *, label: str = "document") -> None:
    if KEY_MATERIAL_RE.search(text):
        raise ValueError(f"Secret key material detected in {label}")


def check_ram_guard(declared_additional_gb: float = 0.0, *, admission: bool = False) -> None:
    used = psutil.virtual_memory().used
    if used >= RAM_HARD_LIMIT_BYTES:
        raise MemoryError(
            f"Host RAM hard guard exceeded: {used / 1e9:.2f} GB >= {RAM_HARD_LIMIT_BYTES / 1e9:.1f} GB"
        )
    if admission and (used + declared_additional_gb * 1e9) > RAM_ADMISSION_BYTES:
        raise MemoryError(
            f"Host RAM admission exceeded: {used / 1e9:.2f} GB used + {declared_additional_gb:.2f} GB "
            f"> {RAM_ADMISSION_BYTES / 1e9:.1f} GB"
        )


def bytes_sha256(data: bytes) -> str:
    return sha256(data).hexdigest()


def file_sha256(path: Path) -> str:
    resolved = checked_path(path, must_exist=True)
    with resolved.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(
        obj,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def json_sha256(obj: Any) -> str:
    return bytes_sha256(canonical_json_bytes(obj))


def _replace_with_retry(tmp_path: Path, dst_path: Path) -> None:
    """Atomic replace with brief backoff on Windows AV transient WinError 32 locks."""
    for delay in (0.02, 0.05, 0.10, 0.20, 0.40):
        try:
            tmp_path.replace(dst_path)
            return
        except PermissionError:
            time.sleep(delay)
    tmp_path.replace(dst_path)


def _unlink_quiet(tmp_path: Path) -> None:
    for delay in (0.02, 0.05, 0.10):
        try:
            tmp_path.unlink(missing_ok=True)
            return
        except PermissionError:
            time.sleep(delay)
    try:
        tmp_path.unlink(missing_ok=True)
    except OSError:
        pass


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path = checked_path(path, must_exist=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=path.parent, prefix=".tmp_", suffix=".bin", delete=False
        ) as stream:
            tmp_path = Path(stream.name)
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        _replace_with_retry(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            _unlink_quiet(tmp_path)


def atomic_write_npy(path: Path, array: Any) -> None:
    """Persist a NumPy .npy array atomically with fsync."""
    import numpy as np

    path = checked_path(path, must_exist=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=path.parent, prefix=".tmp_", suffix=".npy", delete=False
        ) as stream:
            tmp_path = Path(stream.name)
            np.save(stream, array)
            stream.flush()
            os.fsync(stream.fileno())
        _replace_with_retry(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            _unlink_quiet(tmp_path)


def atomic_write_npz(path: Path, **arrays: Any) -> None:
    """Persist a NumPy .npz archive atomically with fsync."""
    import numpy as np

    path = checked_path(path, must_exist=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=path.parent, prefix=".tmp_", suffix=".npz", delete=False
        ) as stream:
            tmp_path = Path(stream.name)
            np.savez(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        _replace_with_retry(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            _unlink_quiet(tmp_path)


def read_verified_bytes(path: Path, expected_sha256: str | None = None) -> bytes:
    """Read file once into memory and optionally verify its SHA-256 on the exact returned bytes."""
    resolved = checked_path(path, must_exist=True)
    raw = resolved.read_bytes()
    if expected_sha256 is not None and bytes_sha256(raw) != expected_sha256:
        raise ValueError(f"SHA-256 mismatch for {resolved}")
    return raw


def atomic_write_json(path: Path, obj: Any, *, indent: int | None = 2) -> None:
    if indent is None:
        raw = canonical_json_bytes(obj) + b"\n"
    else:
        raw = (
            json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=indent, allow_nan=False)
            + "\n"
        ).encode("utf-8")
    atomic_write_bytes(path, raw)


def read_json(path: Path) -> Any:
    resolved = checked_path(path, must_exist=True)
    return json.loads(resolved.read_text(encoding="utf-8-sig"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    resolved = checked_path(path, must_exist=True)
    rows: list[dict[str, Any]] = []
    with resolved.open("r", encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip():
                rows.append(json.loads(line))
    return rows
