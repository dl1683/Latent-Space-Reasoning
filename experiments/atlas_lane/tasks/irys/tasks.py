"""E2E Stage-2 ant-irys task set loader, corpus pinner, and verifier.

Follows the exact dataclass and security interface of
``experiments/atlas_lane/bench/schema.py`` (``Document``, ``Evidence``, ``Task``,
``Corpus``, ``Unit``, ``evidence_units``).

Privacy, holdout, and integrity rules:
- Never opens any path matching ``schema.FORBIDDEN`` (including ``confirm``,
  ``holdout``, ``sealed``, secrets, credentials, key material, symlinks,
  Windows junctions, or Office ``~$`` temp locks).
- Excludes tasks requiring forbidden files (``latent-space/q7``,
  ``latent-space/q17``, ``latent-space/q24``) without copying forbidden
  basenames into public git manifests.
- Refuses staging inside the git repository checkout. All extracted text caches,
  OCR caches, and private ``animations`` file inventories live under
  ``C:/Users/devan/lsr_atlas_data/tasks/irys/``.
- Enforces strict separation between agent-facing inputs (``to_e2e_agent_spec``),
  grader-only data (``to_e2e_grader_spec``), and external transport policy
  (``assert_transport_allowed``).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import dataclass
from hashlib import sha256
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import re
import stat
import sys
import tempfile
import time
from typing import Any, Iterable, Iterator

HERE = Path(__file__).resolve().parent
ATLAS_ROOT = HERE.parents[1]
REPO_ROOT = ATLAS_ROOT.parents[1]
BENCH_DIR = ATLAS_ROOT / "bench"
BENCH_SCHEMA_PATH = (BENCH_DIR / "schema.py").resolve()


def _load_schema():
    # Reuse ANY already-loaded module pointing to the exact canonical bench/schema.py
    # so Corpus/Document/Evidence/Task/Unit class identity holds under `is` regardless
    # of whether callers imported `schema`, `bench.schema`, or a qualified package path.
    for mod in list(sys.modules.values()):
        mod_file = getattr(mod, "__file__", None)
        if not mod_file:
            continue
        try:
            if Path(mod_file).resolve() == BENCH_SCHEMA_PATH:
                return mod
        except OSError:
            continue
    spec = importlib.util.spec_from_file_location("bench.schema", BENCH_SCHEMA_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load benchmark schema at {BENCH_SCHEMA_PATH}")
    mod = importlib.util.module_from_spec(spec)
    # Register canonical module names so subsequent `import schema`, `import bench.schema`,
    # or `import experiments.atlas_lane.bench.schema` all return the exact same class objects.
    for alias in ("atlas_lane_bench_schema", "bench.schema", "experiments.atlas_lane.bench.schema"):
        sys.modules.setdefault(alias, mod)
    if "schema" not in sys.modules:
        sys.modules["schema"] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_rubrics():
    if __package__:
        from . import rubrics as _rubrics
        return _rubrics
    rubrics_path = (HERE / "rubrics.py").resolve()
    for mod in list(sys.modules.values()):
        mod_file = getattr(mod, "__file__", None)
        if not mod_file:
            continue
        try:
            if Path(mod_file).resolve() == rubrics_path:
                return mod
        except OSError:
            continue
    spec = importlib.util.spec_from_file_location("atlas_lane_irys_rubrics", rubrics_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load rubrics at {rubrics_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["atlas_lane_irys_rubrics"] = mod
    spec.loader.exec_module(mod)
    return mod


schema = _load_schema()
rubrics = _load_rubrics()

# Re-export exact A/bench/schema.py interface types and guards.
Corpus = schema.Corpus
Document = schema.Document
Evidence = schema.Evidence
FORBIDDEN = schema.FORBIDDEN
KEY_MATERIAL = schema.KEY_MATERIAL
PRIVATE_NAMES = schema.PRIVATE_NAMES
Task = schema.Task
Unit = schema.Unit
allowed = schema.allowed
checked = schema.checked
digest = schema.digest
evidence_units = schema.evidence_units
is_link = schema.is_link
read = schema.read

HYDROGEN_MODEL = rubrics.HYDROGEN_MODEL
RubricSpec = rubrics.RubricSpec
build_judge_payload = rubrics.build_judge_payload
enforce_claim_adjudication = rubrics.enforce_claim_adjudication
grade_hydrogen_guarded = rubrics.grade_hydrogen_guarded
hydrogen_batches = rubrics.hydrogen_batches
render_rubric = rubrics.render_rubric
score_claims_guarded = rubrics.score_claims_guarded
to_e2e_claim_case = rubrics.to_e2e_claim_case
to_hydrogen_item = rubrics.to_hydrogen_item
validate_hydrogen_grade = rubrics.validate_hydrogen_grade

SOURCES: tuple[str, ...] = (
    "datadog",
    "servicenow",
    "gemini-cli",
    "latent-space",
    "mapu",
    "animations",
)

REPO_EVAL_FOLDERS: dict[str, str] = {
    "gemini-cli": "gemini-cli-agent-tooling",
    "latent-space": "latent-space-reasoning-spend-gate",
    "mapu": "mapu-recall-fix-memory-control-plane",
}

# Keep defaults un-resolved at import time so every call checks ancestor link/reparse provenance.
DEFAULT_PROJECTS_ROOT = Path(os.environ.get("LSR_PROJECTS_ROOT", "C:/Users/devan/Projects"))
DEFAULT_STAGE_ROOT = Path(os.environ.get("LSR_ATLAS_DATA", "C:/Users/devan/lsr_atlas_data")) / "tasks" / "irys"
MANIFEST_PATH = HERE / "manifest.json"
OCR_DPI = 100

# Deterministic replacement for excluded latent-space/q24 in the 30-task balanced subset
# (q24 was gap-identification/expert; q12 is the lexicographically first non-manifest
# gap-identification task in latent-space).
BALANCED30_REPLACEMENTS: dict[str, str] = {
    "latent-space/q24": "latent-space/q12",
}


@dataclass(frozen=True)
class SourceConfig:
    source_key: str
    corpus_id: str
    domain_kind: str  # sec_ir_filings | software_repo | essay_archive
    license_name: str
    privacy_class: str
    external_judge_ok: bool
    publish_file_list_in_git: bool
    has_gold_standard: bool
    upstream_url: str
    privacy_note: str


SOURCE_CONFIGS: dict[str, SourceConfig] = {
    "datadog": SourceConfig(
        source_key="datadog",
        corpus_id="irys/datadog",
        domain_kind="sec_ir_filings",
        license_name="Public SEC EDGAR filings (U.S. public disclosures) & Datadog public IR press releases",
        privacy_class="public_corporate_filings",
        external_judge_ok=True,
        publish_file_list_in_git=True,
        has_gold_standard=False,
        upstream_url="https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK=0001561550",
        privacy_note=(
            "Public SEC EDGAR and Investor Relations PDFs only. Large binary PDFs and "
            "extracted text stay out of git in lsr_atlas_data; git holds paths and SHA-256 hashes only."
        ),
    ),
    "servicenow": SourceConfig(
        source_key="servicenow",
        corpus_id="irys/servicenow",
        domain_kind="sec_ir_filings",
        license_name="Public SEC EDGAR filings (U.S. public disclosures) & ServiceNow public IR documents",
        privacy_class="public_corporate_filings",
        external_judge_ok=True,
        publish_file_list_in_git=True,
        has_gold_standard=False,
        upstream_url="https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK=0001373715",
        privacy_note=(
            "Public SEC EDGAR and Investor Relations PDFs plus ir/documents/INDEX.md. "
            "Large PDFs and extracted text stay out of git in lsr_atlas_data; git holds paths and SHA-256 hashes only."
        ),
    ),
    "gemini-cli": SourceConfig(
        source_key="gemini-cli",
        corpus_id="irys/gemini-cli",
        domain_kind="software_repo",
        license_name="Apache-2.0 (google-gemini/gemini-cli)",
        privacy_class="public_open_source_repo_snapshot",
        external_judge_ok=False,
        publish_file_list_in_git=True,
        has_gold_standard=True,
        upstream_url="https://github.com/google-gemini/gemini-cli",
        privacy_note=(
            "Public Apache-2.0 repository snapshot curated by ant-irys. Code .txt wrappers "
            "contain a local SOURCE_PATH header line; matches A/bench/loaders.py conservative "
            "external_judge_ok=False default."
        ),
    ),
    "latent-space": SourceConfig(
        source_key="latent-space",
        corpus_id="irys/latent-space",
        domain_kind="software_repo",
        license_name="MIT (dl1683/Latent-Space-Reasoning)",
        privacy_class="public_owner_repo_snapshot",
        external_judge_ok=False,
        publish_file_list_in_git=True,
        has_gold_standard=True,
        upstream_url="https://github.com/dl1683/Latent-Space-Reasoning",
        privacy_note=(
            "Owner's public MIT repository snapshot curated by ant-irys. One forbidden-path "
            "source file and the 3 tasks requiring it (q7, q17, q24) are strictly excluded "
            "under the holdout path guard. Code .txt wrappers contain a local SOURCE_PATH header."
        ),
    ),
    "mapu": SourceConfig(
        source_key="mapu",
        corpus_id="irys/mapu",
        domain_kind="software_repo",
        license_name="AGPL-3.0-only (dl1683/MapU)",
        privacy_class="public_owner_repo_snapshot_copyleft",
        external_judge_ok=False,
        publish_file_list_in_git=True,
        has_gold_standard=True,
        upstream_url="https://github.com/dl1683/MapU",
        privacy_note=(
            "Owner's public AGPL-3.0-only repository snapshot curated by ant-irys. "
            "Referenced only by path and SHA-256 (never copied into this repository) to "
            "preserve clean license separation. Code .txt wrappers contain a local SOURCE_PATH header."
        ),
    ),
    "animations": SourceConfig(
        source_key="animations",
        corpus_id="irys/animations",
        domain_kind="essay_archive",
        license_name="All rights reserved / Owner-authored private archive",
        privacy_class="private_owner_archive",
        external_judge_ok=False,
        publish_file_list_in_git=False,
        has_gold_standard=False,
        upstream_url="local://private-owner-archive",
        privacy_note=(
            "PRIVATE owner-authored newsletter articles and unpublished drafts. "
            "external_judge_ok=False (local writer and local judge ONLY). Neither document "
            "text, question text, free-text angles, nor individual private PDF filenames are "
            "written into git; git pins only snapshot_sha256, file_manifest_sha256, and task hashes."
        ),
    ),
}

DATADOG_SEC_FORMS: frozenset[str] = frozenset(
    {"10-K", "10-Q", "8-K", "DEF 14A", "424B4", "S-1", "S-1/A", "ARS", "SC 13G/A", "SCHEDULE 13G/A"}
)
SERVICENOW_SEC_FORMS: frozenset[str] = frozenset(
    {"10-K", "10-K/A", "10-Q", "8-K", "DEF 14A", "424B4", "S-1", "S-1/A", "ARS"}
)


# ---------------------------------------------------------------------------
# Security, path-containment, and atomic I/O helpers
# ---------------------------------------------------------------------------

_WINDOWS_RESERVED_DEVICES = frozenset(
    {
        "con",
        "conin$",
        "conout$",
        "prn",
        "aux",
        "nul",
        *(f"com{i}" for i in range(1, 10)),
        *(f"lpt{i}" for i in range(1, 10)),
    }
)
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_FILE_ATTRIBUTE_REPARSE_POINT = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)


def _is_hex64(value: Any) -> bool:
    return isinstance(value, str) and bool(_HEX64_RE.fullmatch(value))


def _is_reparse_or_link(path: Path) -> bool:
    """Detect symlinks, Windows junctions, and any Windows reparse point without following it."""
    if is_link(path):
        return True
    try:
        st = os.lstat(path)
    except OSError:
        return False
    if stat.S_ISLNK(st.st_mode):
        return True
    attrs = getattr(st, "st_file_attributes", 0)
    return bool(attrs & _FILE_ATTRIBUTE_REPARSE_POINT)


def _is_safe_name(name: str) -> bool:
    if not isinstance(name, str) or not name or name.startswith("~$"):
        return False
    if any(ch in name for ch in ("\x00", "/", "\\", ":")):
        return False
    if name in {".", ".."} or name.endswith((".", " ")):
        return False
    if any(ord(ch) < 32 for ch in name):
        return False
    stem_before_dot = name.split(".", 1)[0].casefold()
    if stem_before_dot in _WINDOWS_RESERVED_DEVICES:
        return False
    # Reject COM/LPT with Unicode superscript/digit suffixes (e.g., COM¹, LPT²).
    if len(stem_before_dot) == 4 and stem_before_dot[:3] in {"com", "lpt"} and stem_before_dot[3].isdigit():
        return False
    return allowed(Path(name))


def _is_safe_requirement(source_key: str, req: str) -> bool:
    """Check safety of a task's ``requires_documents`` entry without opening any target file."""
    if not isinstance(req, str) or not req.strip():
        return False
    if any(ord(ch) < 32 for ch in req) or "~$" in req or KEY_MATERIAL.search(req):
        return False
    if source_key in {"datadog", "servicenow"}:
        # SEC/IR tasks use human-readable filing labels (e.g., "Q4/FY2025 earnings release", "2024 SC 13G/A filings");
        # resolved document IDs are separately validated against the pinned corpus inventory via _validate_relpath.
        return allowed(Path(req))
    # Repo and animations tasks reference exact corpus filenames.
    return _is_safe_name(req)


def _is_safe_entry(path: Path) -> bool:
    if not _is_safe_name(path.name):
        return False
    return allowed(path) and not _is_reparse_or_link(path)


def _validate_relpath(relpath: str) -> Path:
    """Strictly validate a canonical POSIX-style relative path BEFORE Path normalization."""
    if not isinstance(relpath, str) or not relpath:
        raise ValueError(f"Unsafe empty relative path: {relpath!r}")
    if "\\" in relpath or ":" in relpath or relpath.startswith("/") or relpath.endswith("/"):
        raise ValueError(f"Unsafe non-canonical relative path: {relpath!r}")
    raw_parts = relpath.split("/")
    for part in raw_parts:
        if not _is_safe_name(part):
            raise ValueError(f"Forbidden or non-canonical path component in relative path: {relpath!r}")
    rel = Path(*raw_parts)
    if rel.is_absolute() or list(rel.parts) != raw_parts:
        raise ValueError(f"Non-canonical relative path: {relpath!r}")
    return rel


def _assert_no_links_in_ancestors(path: Path, *, require_exists: bool = False) -> Path:
    """Walk every component of the unresolved absolute path to reject links/reparse points BEFORE resolve()."""
    raw_path = Path(path)
    if ".." in raw_path.parts:
        raise ValueError(f"Rejected parent-traversal component '..' in path: {raw_path.name}")
    abs_path = Path(os.path.abspath(os.fspath(raw_path)))
    if not allowed(abs_path):
        raise ValueError(f"Forbidden path segment: {abs_path.name}")
    parts = abs_path.parts
    if not parts:
        raise ValueError(f"Invalid path: {path!r}")
    cur = Path(parts[0])
    for part in parts[1:]:
        cur = cur / part
        if _is_reparse_or_link(cur):
            raise ValueError(f"Rejected symlink, junction, or reparse point in path: {cur.name}")
        if not cur.exists():
            if require_exists:
                raise FileNotFoundError(f"Path does not exist: {cur}")
            # Still validate remaining tail components lexically.
            continue
        if not allowed(cur):
            raise ValueError(f"Forbidden path segment: {cur.name}")
    return abs_path


def _safe_resolve_root(root: Path) -> Path:
    abs_root = _assert_no_links_in_ancestors(Path(root), require_exists=True)
    return checked(abs_root)


def _safe_resolve_under(relpath: str | Path, root: Path) -> Path:
    """Reject symlinks/Windows junctions across root AND relative components BEFORE resolving."""
    root_resolved = _safe_resolve_root(Path(root))
    raw_rel = relpath.as_posix() if isinstance(relpath, Path) else relpath
    rel = _validate_relpath(raw_rel)
    cur = root_resolved
    for part in rel.parts:
        cur = cur / part
        if not _is_safe_entry(cur):
            raise ValueError(f"Rejected symlink, junction, temp, or forbidden path: {cur.name}")
    return checked(cur, root_resolved)


def _open_regular_bytes(path: Path, root: Path | None = None) -> tuple[Path, bytes]:
    """Read a regular, link-free file safely with no-follow + inode parity checks."""
    if root is not None:
        if isinstance(path, Path) and not path.is_absolute():
            resolved = _safe_resolve_under(path.as_posix(), root)
        else:
            abs_p = _assert_no_links_in_ancestors(Path(path), require_exists=True)
            abs_r = _assert_no_links_in_ancestors(Path(root), require_exists=True)
            if abs_p.is_relative_to(abs_r):
                resolved = _safe_resolve_under(abs_p.relative_to(abs_r).as_posix(), abs_r)
            else:
                root_res = _safe_resolve_root(abs_r)
                if abs_p.is_relative_to(root_res):
                    resolved = _safe_resolve_under(abs_p.relative_to(root_res).as_posix(), root_res)
                else:
                    raise ValueError(f"Path outside root: {abs_p.name}")
    else:
        abs_p = _assert_no_links_in_ancestors(Path(path), require_exists=True)
        resolved = checked(abs_p)
    lst = os.lstat(resolved)
    if stat.S_ISLNK(lst.st_mode) or bool(getattr(lst, "st_file_attributes", 0) & _FILE_ATTRIBUTE_REPARSE_POINT):
        raise ValueError(f"Refused symlink or junction: {resolved.name}")
    if not stat.S_ISREG(lst.st_mode):
        raise ValueError(f"Expected regular file: {resolved.name}")
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(os.fspath(resolved), flags)
    try:
        fst = os.fstat(fd)
        if not stat.S_ISREG(fst.st_mode):
            raise ValueError(f"Expected regular file: {resolved.name}")
        if lst.st_ino and (fst.st_ino != lst.st_ino or fst.st_dev != lst.st_dev):
            raise ValueError(f"File identity changed between check and open: {resolved.name}")
        with os.fdopen(fd, "rb") as fh:
            fd = -1
            return resolved, fh.read()
    finally:
        if fd >= 0:
            os.close(fd)


def _assert_stage_root_outside_repo(stage_root: Path) -> Path:
    abs_stage = _assert_no_links_in_ancestors(Path(stage_root), require_exists=False)
    resolved = abs_stage.resolve()
    repo_resolved = REPO_ROOT.resolve()
    if resolved == repo_resolved or resolved.is_relative_to(repo_resolved):
        raise ValueError(
            f"Refusing to write staged corpus/OCR artifacts inside git checkout: {resolved}"
        )
    if not allowed(resolved) or _is_reparse_or_link(resolved):
        raise ValueError(f"Unsafe stage_root: {resolved}")
    return resolved


def _ensure_safe_dir_under(target_dir: Path, trusted_root: Path, *, forbid_repo: bool = False) -> Path:
    """Create intermediate directories under trusted_root one component at a time without crossing links."""
    root_abs = _assert_no_links_in_ancestors(trusted_root, require_exists=False)
    if forbid_repo:
        repo_res = REPO_ROOT.resolve()
        root_cand = root_abs.resolve()
        if root_cand == repo_res or root_cand.is_relative_to(repo_res):
            raise ValueError(f"Refusing to write staged artifact inside git checkout: {root_cand}")
    if not root_abs.exists():
        root_abs.mkdir(parents=True, exist_ok=True)
    root_resolved = _safe_resolve_root(root_abs)
    abs_target = _assert_no_links_in_ancestors(target_dir, require_exists=False)
    if not abs_target.is_relative_to(root_resolved):
        if not abs_target.is_relative_to(root_abs):
            raise ValueError(f"Output directory escapes trusted root: {abs_target.name}")
        rel_parts = abs_target.relative_to(root_abs).parts
    else:
        rel_parts = abs_target.relative_to(root_resolved).parts

    cur = root_resolved
    for part in rel_parts:
        if not _is_safe_name(part):
            raise ValueError(f"Unsafe output directory component: {part!r}")
        cur = cur / part
        if _is_reparse_or_link(cur):
            raise ValueError(f"Refused symlink/junction in output path: {cur.name}")
        if not cur.exists():
            cur.mkdir(exist_ok=True)
        elif not cur.is_dir():
            raise ValueError(f"Output parent is not a directory: {cur.name}")
        if _is_reparse_or_link(cur):
            raise ValueError(f"Refused symlink/junction in output path: {cur.name}")
    resolved_dir = checked(cur, root_resolved)
    if forbid_repo:
        repo_res = REPO_ROOT.resolve()
        if resolved_dir == repo_res or resolved_dir.is_relative_to(repo_res):
            raise ValueError(f"Refusing to write staged artifact inside git checkout: {resolved_dir}")
    return resolved_dir


class _ManifestCommitLock:
    """Exclusive lock file serializing manifest and public pin commits."""

    def __init__(self, directory: Path, name: str = ".irys_manifest.lock") -> None:
        self.directory = directory
        self.lock_path = directory / name
        self._acquired = False

    def __enter__(self) -> "_ManifestCommitLock":
        safe_dir = _safe_resolve_root(self.directory)
        self.lock_path = safe_dir / self.lock_path.name
        if _is_reparse_or_link(self.lock_path):
            raise ValueError(f"Refused symlink/junction commit lock: {self.lock_path.name}")
        flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
        try:
            fd = os.open(os.fspath(self.lock_path), flags)
        except FileExistsError:
            raise RuntimeError(
                f"Concurrent manifest publication lock active at {self.lock_path}; "
                "wait for the active stage run or clear a stale lock."
            ) from None
        try:
            os.write(fd, f"pid={os.getpid()}\ntime={time.time():.3f}\n".encode("ascii"))
        finally:
            os.close(fd)
        self._acquired = True
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._acquired:
            try:
                if not _is_reparse_or_link(self.lock_path):
                    self.lock_path.unlink(missing_ok=True)
            finally:
                self._acquired = False


def _atomic_write_bytes(
    path: Path,
    data: bytes,
    *,
    trusted_root: Path | None = None,
    forbid_repo: bool = False,
) -> None:
    if not _is_safe_name(path.name):
        raise ValueError(f"Unsafe output filename: {path.name!r}")
    if trusted_root is not None:
        parent_dir = _ensure_safe_dir_under(path.parent, trusted_root, forbid_repo=forbid_repo)
    else:
        abs_parent = _assert_no_links_in_ancestors(path.parent, require_exists=False)
        abs_parent.mkdir(parents=True, exist_ok=True)
        parent_dir = _safe_resolve_root(abs_parent)
        if forbid_repo:
            repo_res = REPO_ROOT.resolve()
            if parent_dir == repo_res or parent_dir.is_relative_to(repo_res):
                raise ValueError(f"Refusing to write staged artifact inside git checkout: {parent_dir}")
    target = parent_dir / path.name
    if _is_reparse_or_link(target):
        raise ValueError(f"Refused replacing symlink/junction target: {target.name}")
    fd, tmp_name = tempfile.mkstemp(dir=str(parent_dir), prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
        if _is_reparse_or_link(target):
            raise ValueError(f"Refused replacing symlink/junction target: {target.name}")
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _sha256_bytes(data: bytes) -> str:
    return sha256(data).hexdigest()


def _assert_no_key_material_in_obj(obj: Any, context: str) -> None:
    """Recursively verify no string key or value contains KEY_MATERIAL."""
    if isinstance(obj, str):
        if KEY_MATERIAL.search(obj):
            raise ValueError(f"KEY_MATERIAL detected in {context}")
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_no_key_material_in_obj(k, f"{context}.key")
            _assert_no_key_material_in_obj(v, f"{context}.{k}")
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            _assert_no_key_material_in_obj(item, f"{context}[{idx}]")


def _has_key_material_in_obj(obj: Any) -> bool:
    if isinstance(obj, str):
        return bool(KEY_MATERIAL.search(obj))
    if isinstance(obj, dict):
        return any(_has_key_material_in_obj(k) or _has_key_material_in_obj(v) for k, v in obj.items())
    if isinstance(obj, (list, tuple)):
        return any(_has_key_material_in_obj(item) for item in obj)
    return False


def _read_verified_bytes(path: Path, root: Path | None = None, expected_sha256: str | None = None) -> tuple[bytes, str]:
    resolved, raw = _open_regular_bytes(path, root=root)
    actual = _sha256_bytes(raw)
    if expected_sha256 is not None and actual != expected_sha256:
        raise ValueError(f"SHA-256 mismatch for {resolved.name}: expected {expected_sha256[:12]}, got {actual[:12]}")
    return raw, actual


def _read_verified_json(path: Path, root: Path | None = None, expected_sha256: str | None = None) -> tuple[Any, str]:
    raw, actual = _read_verified_bytes(path, root=root, expected_sha256=expected_sha256)
    return json.loads(raw.decode("utf-8-sig")), actual


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _default_animations_root(projects_root: Path) -> Path:
    env_val = os.environ.get("LSR_IRYS_ANIMATIONS_ROOT")
    if env_val:
        return _safe_resolve_root(Path(env_val))
    proj_resolved = _safe_resolve_root(projects_root)
    smoke_anim = proj_resolved / "ant-irys" / "results" / "smoke_v3" / "ad_hoc" / "tasks" / "animations"
    _assert_no_links_in_ancestors(smoke_anim, require_exists=False)
    if not _is_reparse_or_link(smoke_anim) and smoke_anim.is_dir():
        smoke_anim_resolved = _safe_resolve_root(smoke_anim)
        for td in sorted(smoke_anim_resolved.iterdir(), key=lambda p: p.name):
            if not _is_safe_entry(td) or not td.is_dir():
                continue
            tj = td / "task.json"
            if not _is_safe_entry(tj) or not tj.is_file():
                continue
            data, _ = _read_verified_json(Path(td.name) / "task.json", root=smoke_anim_resolved)
            docs_path = data.get("docs_path")
            if docs_path:
                return _safe_resolve_root(Path(docs_path))
    raise FileNotFoundError(
        "Animations corpus root not configured. Set LSR_IRYS_ANIMATIONS_ROOT or pass animations_root."
    )


def _resolve_source_paths(
    source_key: str,
    *,
    projects_root: Path = DEFAULT_PROJECTS_ROOT,
    animations_root: Path | None = None,
) -> dict[str, Path | None]:
    """Resolve source paths for ONE source_key only (never touches animations for other sources)."""
    if source_key not in SOURCE_CONFIGS:
        raise KeyError(f"Unknown source: {source_key!r}")
    proj = _safe_resolve_root(projects_root)
    irys_results = proj / "ant-irys" / "results"
    smoke_root = irys_results / "smoke_v3" / "ad_hoc"
    repo_eval_root = irys_results / "ad_hoc_repo_eval"

    if source_key == "datadog":
        return {
            "corpus_root": proj / "Data Dog",
            "smoke_tasks_dir": smoke_root / "tasks" / "datadog",
            "question_bank": proj / "Data Dog" / "questions.json",
            "gold_standard": None,
        }
    if source_key == "servicenow":
        return {
            "corpus_root": proj / "ServiceNow",
            "smoke_tasks_dir": smoke_root / "tasks" / "servicenow",
            "question_bank": proj / "ServiceNow" / "questions.json",
            "gold_standard": None,
        }
    if source_key in REPO_EVAL_FOLDERS:
        folder = REPO_EVAL_FOLDERS[source_key]
        return {
            "corpus_root": repo_eval_root / "tasks" / folder / "source_documents",
            "smoke_tasks_dir": smoke_root / "tasks" / source_key,
            "question_bank": repo_eval_root / "tasks" / folder / "questions.json",
            "gold_standard": repo_eval_root / "tasks" / folder / "gold_standard.md",
        }
    anim = _safe_resolve_root(animations_root) if animations_root is not None else _default_animations_root(proj)
    return {
        "corpus_root": anim,
        "smoke_tasks_dir": smoke_root / "tasks" / "animations",
        "question_bank": repo_eval_root / "questions.json",
        "gold_standard": None,
    }


def _gold_sections_from_bytes(raw: bytes) -> dict[int, str]:
    text = raw.decode("utf-8-sig")
    parts = re.split(r"(?m)^## (\d+)\. ", text)
    return {int(parts[i]): parts[i + 1].strip() for i in range(1, len(parts), 2)}


def _pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


# ---------------------------------------------------------------------------
# Deterministic PDF + per-page RapidOCR extraction (always on verified bytes)
# ---------------------------------------------------------------------------

def _ocr_page_chunk(args: tuple[bytes, list[int], int]) -> list[tuple[int, str]]:
    """Run strictly single-threaded RapidOCR inside one worker process on verified PDF bytes."""
    raw_bytes, page_indices, dpi = args
    import fitz
    import numpy as np
    import onnxruntime as ort
    import rapidocr_onnxruntime.utils as rapid_utils
    from rapidocr_onnxruntime import RapidOCR

    # rapidocr_onnxruntime's OrtInferSession ignores intra_op_num_threads kwargs and defaults
    # ONNX Runtime to all host cores, causing severe thread oversubscription across workers.
    orig_session_options = rapid_utils.SessionOptions

    def _single_thread_session_options() -> Any:
        opts = orig_session_options()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        return opts

    rapid_utils.SessionOptions = _single_thread_session_options
    try:
        ocr = RapidOCR(intra_op_num_threads=1, inter_op_num_threads=1)
    finally:
        rapid_utils.SessionOptions = orig_session_options

    out: list[tuple[int, str]] = []
    with fitz.open(stream=raw_bytes, filetype="pdf") as pdf:
        for idx in page_indices:
            pix = pdf[idx].get_pixmap(dpi=dpi, colorspace=fitz.csRGB)
            img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
            res, _ = ocr(img)
            lines = [item[1] for item in (res or []) if item and len(item) >= 2 and item[1]]
            out.append((idx, "\n".join(lines)))
    return out


def _rapidocr_fingerprint() -> str:
    """Bind OCR cache identity to RapidOCR's installed config and ONNX model files (fail-closed)."""
    import rapidocr_onnxruntime

    pkg_dir = Path(rapidocr_onnxruntime.__file__).resolve().parent
    entries: list[dict[str, Any]] = []
    for pat in ("*.yaml", "models/*.onnx"):
        for fp in sorted(pkg_dir.glob(pat)):
            if fp.is_file() and not _is_reparse_or_link(fp):
                entries.append({"rel": fp.relative_to(pkg_dir).as_posix(), "sha256": _sha256_bytes(fp.read_bytes())})
    if not entries:
        raise RuntimeError(f"Could not fingerprint RapidOCR config/model files under {pkg_dir}")
    return digest({"version": _pkg_version("rapidocr-onnxruntime"), "files": entries})


def _ocr_cache_key(raw_sha: str, page_indices: list[int], dpi: int) -> str:
    payload = {
        "raw_sha256": raw_sha,
        "pages": page_indices,
        "dpi": dpi,
        "rapidocr": _pkg_version("rapidocr-onnxruntime"),
        "rapidocr_fingerprint": _rapidocr_fingerprint(),
        "pymupdf": _pkg_version("PyMuPDF"),
        "policy": "per_page_ocr_v3",
    }
    return digest(payload)


def _assemble_ocr_body(page_texts: list[str], by_page: dict[int, str]) -> str:
    """Combine native page text with OCR output without dropping native headers or watermarks."""
    merged: list[str] = list(page_texts)
    for idx, ocr_text in by_page.items():
        if not ocr_text.strip():
            continue
        native = merged[idx]
        if native.strip():
            merged[idx] = f"{native.rstrip()}\n[Page {idx + 1} OCR]\n{ocr_text}"
        else:
            merged[idx] = f"[Page {idx + 1} OCR]\n{ocr_text}"
    return "\n\n".join(t for t in merged if t.strip())


def _run_per_page_ocr(
    raw_bytes: bytes,
    raw_sha: str,
    page_indices: list[int],
    *,
    ocr_cache_dir: Path | None = None,
    stage_root: Path | None = None,
    workers: int = 4,
    dpi: int = OCR_DPI,
    page_texts: list[str] | None = None,
    trusted_text_sha256: str | None = None,
) -> dict[int, str]:
    """Deterministically OCR specific PDF pages from verified bytes.

    Accepts a cached OCR result ONLY when a caller supplies ``trusted_text_sha256``
    (pinned from an already-verified file manifest) and assembling ``(page_texts, pages_map)``
    reproduces that exact extraction digest; otherwise rebuilds fresh from verified PDF bytes.
    """
    if not page_indices:
        return {}
    cache_key = _ocr_cache_key(raw_sha, page_indices, dpi)
    trusted_stage: Path | None = None
    safe_cache_dir: Path | None = None
    if ocr_cache_dir is not None:
        trusted_stage = _assert_stage_root_outside_repo(stage_root if stage_root is not None else ocr_cache_dir.parent)
        safe_cache_dir = _ensure_safe_dir_under(ocr_cache_dir, trusted_stage, forbid_repo=True)
    cache_file = (safe_cache_dir / f"{cache_key}.json") if safe_cache_dir is not None else None
    if (
        trusted_text_sha256 is not None
        and page_texts is not None
        and cache_file is not None
        and not _is_reparse_or_link(cache_file)
        and cache_file.exists()
    ):
        try:
            cached_raw, _ = _read_verified_bytes(Path(f"{cache_key}.json"), root=safe_cache_dir)
            cached_obj = json.loads(cached_raw.decode("utf-8"))
            pages_obj = cached_obj.get("pages")
            if (
                cached_obj.get("cache_key") == cache_key
                and cached_obj.get("raw_sha256") == raw_sha
                and cached_obj.get("dpi") == dpi
                and isinstance(pages_obj, dict)
                and cached_obj.get("pages_sha256") == digest(pages_obj)
            ):
                pages_map = {int(k): v for k, v in pages_obj.items() if isinstance(v, str)}
                if set(pages_map) == set(page_indices) and not any(KEY_MATERIAL.search(v) for v in pages_map.values()):
                    candidate_body = _assemble_ocr_body(page_texts, pages_map)
                    if candidate_body.strip() and _sha256_bytes(candidate_body.encode("utf-8")) == trusted_text_sha256:
                        return pages_map
        except Exception:
            pass

    if workers > 1 and len(page_indices) >= 8:
        n_workers = min(workers, len(page_indices))
        chunks = [page_indices[i::n_workers] for i in range(n_workers)]
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            chunk_results = list(pool.map(_ocr_page_chunk, [(raw_bytes, ch, dpi) for ch in chunks]))
        by_page = dict(item for chunk in chunk_results for item in chunk)
    else:
        by_page = dict(_ocr_page_chunk((raw_bytes, page_indices, dpi)))

    # Validate before persisting to cache so rejected text is never cached.
    if any(KEY_MATERIAL.search(v) for v in by_page.values()):
        return by_page
    if cache_file is not None and safe_cache_dir is not None and any(v.strip() for v in by_page.values()):
        pages_dict = {str(k): by_page[k] for k in sorted(by_page)}
        cache_payload = _canonical_json(
            {
                "cache_key": cache_key,
                "raw_sha256": raw_sha,
                "dpi": dpi,
                "pages_sha256": digest(pages_dict),
                "pages": pages_dict,
            }
        ).encode("utf-8")
        _atomic_write_bytes(cache_file, cache_payload, trusted_root=trusted_stage, forbid_repo=True)
    return by_page


def _page_needs_ocr(page: Any, txt: str) -> bool:
    """Detect scanned or image-heavy PDF pages individually (including short mixed & watermarked pages)."""
    import fitz

    imgs = page.get_images(full=False)
    if not imgs:
        return False
    stripped = txt.strip()
    if not stripped:
        return True
    if len(stripped) < 40:
        page_area = abs(page.rect.get_area()) or 1.0
        for info in page.get_image_info(xrefs=False):
            bbox = info.get("bbox")
            if bbox:
                clipped = fitz.Rect(bbox) & page.rect
                if abs(clipped.get_area()) / page_area >= 0.25:
                    return True
    return False


def _extract_from_verified_bytes(
    *,
    doc_id: str,
    rel_source: str,
    title: str,
    extra_meta: dict[str, Any],
    raw_bytes: bytes,
    raw_sha: str,
    suffix: str,
) -> dict[str, Any]:
    if _has_key_material_in_obj((doc_id, rel_source, title, extra_meta)):
        return {
            "id": doc_id,
            "status": "excluded_key_material",
            "relpath": rel_source,
            "sha256": raw_sha,
            "bytes": len(raw_bytes),
        }
    page_count: int | None = None
    extraction_method = "utf8_text"
    try:
        if suffix == ".pdf":
            import fitz

            with fitz.open(stream=raw_bytes, filetype="pdf") as pdf:
                page_count = len(pdf)
                page_texts: list[str] = []
                needs_ocr_pages: list[int] = []
                for idx, page in enumerate(pdf):
                    txt = page.get_text(sort=True)
                    page_texts.append(txt)
                    if _page_needs_ocr(page, txt):
                        needs_ocr_pages.append(idx)
            if any(KEY_MATERIAL.search(txt) for txt in page_texts):
                return {
                    "id": doc_id,
                    "status": "excluded_key_material",
                    "relpath": rel_source,
                    "sha256": raw_sha,
                    "bytes": len(raw_bytes),
                }
            if needs_ocr_pages:
                return {
                    "id": doc_id,
                    "status": "needs_ocr",
                    "relpath": rel_source,
                    "title": title,
                    "sha256": raw_sha,
                    "bytes": len(raw_bytes),
                    "page_count": page_count,
                    "page_texts": page_texts,
                    "ocr_pages": needs_ocr_pages,
                    "raw_bytes": raw_bytes,
                    "meta": extra_meta,
                }
            extraction_method = "pymupdf_text"
            body = "\n".join(page_texts)
        else:
            body = raw_bytes.decode("utf-8-sig")
    except Exception as exc:
        return {
            "id": doc_id,
            "status": "excluded_parse_error",
            "relpath": rel_source,
            "sha256": raw_sha,
            "bytes": len(raw_bytes),
            "error": f"{type(exc).__name__}: {exc}",
        }
    if not body.strip():
        return {
            "id": doc_id,
            "status": "excluded_empty",
            "relpath": rel_source,
            "sha256": raw_sha,
            "bytes": len(raw_bytes),
            "page_count": page_count,
        }
    if KEY_MATERIAL.search(body):
        return {
            "id": doc_id,
            "status": "excluded_key_material",
            "relpath": rel_source,
            "sha256": raw_sha,
            "bytes": len(raw_bytes),
        }
    text_sha = _sha256_bytes(body.encode("utf-8"))
    return {
        "id": doc_id,
        "status": "admitted",
        "relpath": rel_source,
        "title": title,
        "sha256": raw_sha,
        "bytes": len(raw_bytes),
        "extracted_text_sha256": text_sha,
        "extracted_chars": len(body),
        "extraction_method": extraction_method,
        "page_count": page_count,
        "meta": extra_meta,
        "text": body,
    }


def _extract_one_file(args: tuple[str, str, str, str, dict[str, Any]]) -> dict[str, Any]:
    """Worker-safe extractor and SHA-256 hasher: re-validates root containment & no-follow right before open."""
    doc_id, root_str, rel_source, title, extra_meta = args
    try:
        resolved, raw_bytes = _open_regular_bytes(Path(rel_source), root=Path(root_str))
    except ValueError:
        return {"id": doc_id, "status": "excluded_forbidden", "relpath": rel_source}
    raw_sha = _sha256_bytes(raw_bytes)
    return _extract_from_verified_bytes(
        doc_id=doc_id,
        rel_source=rel_source,
        title=title,
        extra_meta=extra_meta,
        raw_bytes=raw_bytes,
        raw_sha=raw_sha,
        suffix=resolved.suffix.casefold(),
    )


def _finalize_ocr_row(
    row: dict[str, Any],
    *,
    ocr_cache_dir: Path | None,
    stage_root: Path | None = None,
    workers: int,
    dpi: int = OCR_DPI,
    trusted_text_sha256: str | None = None,
) -> dict[str, Any]:
    """Complete extraction for a ``needs_ocr`` row using its already-verified bytes."""
    by_page = _run_per_page_ocr(
        row["raw_bytes"],
        row["sha256"],
        row["ocr_pages"],
        ocr_cache_dir=ocr_cache_dir,
        stage_root=stage_root,
        workers=workers,
        dpi=dpi,
        page_texts=row["page_texts"],
        trusted_text_sha256=trusted_text_sha256,
    )
    body = _assemble_ocr_body(row["page_texts"], by_page)
    if not body.strip():
        return {
            "id": row["id"],
            "status": "excluded_empty_after_ocr",
            "relpath": row["relpath"],
            "sha256": row["sha256"],
            "bytes": row["bytes"],
            "page_count": row["page_count"],
        }
    if KEY_MATERIAL.search(body):
        return {
            "id": row["id"],
            "status": "excluded_key_material",
            "relpath": row["relpath"],
            "sha256": row["sha256"],
            "bytes": row["bytes"],
        }
    all_ocr = len(row["ocr_pages"]) == int(row["page_count"]) and not any(t.strip() for t in row["page_texts"])
    method = f"rapidocr_dpi{dpi}" if all_ocr else f"pymupdf_plus_rapidocr_dpi{dpi}"
    return {
        "id": row["id"],
        "status": "admitted",
        "relpath": row["relpath"],
        "title": row["title"],
        "sha256": row["sha256"],
        "bytes": row["bytes"],
        "extracted_text_sha256": _sha256_bytes(body.encode("utf-8")),
        "extracted_chars": len(body),
        "extraction_method": method,
        "page_count": row["page_count"],
        "meta": row.get("meta", {}),
        "text": body,
    }


def _enumerate_corpus_candidates(
    source_key: str, corpus_root: Path
) -> tuple[list[tuple[str, str, str, str, dict[str, Any]]], list[dict[str, str]]]:
    """Return (admissible_work_items, pre_excluded_entries) without following links or touching forbidden paths."""
    root = _safe_resolve_root(corpus_root)
    work: list[tuple[str, str, str, str, dict[str, Any]]] = []
    excluded: list[dict[str, str]] = []

    if source_key in REPO_EVAL_FOLDERS:
        for entry in sorted(root.iterdir(), key=lambda p: p.name):
            if not _is_safe_entry(entry):
                excluded.append({"reason": "forbidden_or_temp_or_link"})
                continue
            if entry.is_dir():
                raise ValueError(f"{source_key}: unexpected nested directory in curated source_documents/: {entry.name}")
            if not entry.is_file():
                continue
            if entry.suffix.casefold() not in {".md", ".txt", ".json"}:
                continue
            _safe_resolve_under(entry.name, root)
            work.append((entry.name, str(root), entry.name, entry.stem, {}))
        return work, excluded

    if source_key == "animations":
        for entry in sorted(root.iterdir(), key=lambda p: p.name):
            if not _is_safe_entry(entry):
                excluded.append({"reason": "forbidden_or_temp_or_link"})
                continue
            if not entry.is_file() or entry.suffix.casefold() != ".pdf":
                continue
            _safe_resolve_under(entry.name, root)
            title = re.sub(r"^\d+-", "", entry.stem).replace("-", " ")
            work.append((entry.name, str(root), entry.name, title, {}))
        return work, excluded

    # SEC + IR filings (datadog, servicenow)
    forms = DATADOG_SEC_FORMS if source_key == "datadog" else SERVICENOW_SEC_FORMS
    filings_dir = _safe_resolve_under("filings", root)
    idx_bytes, _ = _read_verified_bytes(Path("filings/index.csv"), root=root)
    records = list(csv.DictReader(idx_bytes.decode("utf-8-sig").splitlines()))
    all_by_accession: dict[str, dict[str, str]] = {}
    for r in records:
        acc = r["accession"]
        if acc in all_by_accession and all_by_accession[acc] != r:
            raise ValueError(f"{source_key}: conflicting duplicate SEC accession in index.csv: {acc!r}")
        all_by_accession[acc] = r
    by_accession: dict[str, dict[str, str]] = {
        acc: r for acc, r in all_by_accession.items() if r["form"] in forms
    }

    for sub in ("sec", "ir"):
        sub_dir = _safe_resolve_under(f"filings/{sub}", root)
        for directory, dirs, names in os.walk(sub_dir, followlinks=False):
            parent = Path(directory)
            safe_dirs = []
            for d in sorted(dirs):
                if _is_safe_entry(parent / d):
                    safe_dirs.append(d)
                else:
                    excluded.append({"reason": "forbidden_or_temp_or_link"})
            dirs[:] = safe_dirs
            for name in sorted(names):
                candidate = parent / name
                if not _is_safe_entry(candidate):
                    excluded.append({"reason": "forbidden_or_temp_or_link"})
                    continue
                rel_from_filings = candidate.relative_to(filings_dir).as_posix()
                rel_from_root = candidate.relative_to(root).as_posix()
                suffix = candidate.suffix.casefold()
                if sub == "sec":
                    if suffix != ".pdf":
                        continue
                    if len(candidate.stem) <= 11 or candidate.stem[10] != "_":
                        continue
                    file_date, acc = candidate.stem[:10], candidate.stem[11:]
                    row = by_accession.get(acc)
                    if not row:
                        continue
                    expected_form_dir = row["form"].replace("/", "_").replace(" ", "_")
                    sec_rel_parts = candidate.relative_to(filings_dir).parts
                    if file_date != row["filingDate"] or sec_rel_parts != ("sec", expected_form_dir, name):
                        raise ValueError(
                            f"{source_key}: SEC PDF {rel_from_filings!r} disagrees with index.csv "
                            f"(form={row['form']!r}, filingDate={row['filingDate']!r})"
                        )
                    primary_doc = row.get("primaryDoc", "")
                    if primary_doc and not _is_safe_name(primary_doc):
                        excluded.append({"reason": "forbidden_metadata"})
                        continue
                    title = (
                        f"{row['form']} filed {row['filingDate']} "
                        f"report date {row['reportDate']} {primary_doc}"
                    ).strip()
                    _safe_resolve_under(rel_from_root, root)
                    meta = {
                        "form": row["form"],
                        "filingDate": row["filingDate"],
                        "reportDate": row["reportDate"],
                        "primaryDoc": primary_doc,
                        "accession": row["accession"],
                    }
                    work.append((rel_from_filings, str(root), rel_from_root, title, meta))
                else:
                    if suffix == ".pdf":
                        title = candidate.stem.replace("-", " ").replace("_", " ")
                        _safe_resolve_under(rel_from_root, root)
                        work.append(
                            (
                                rel_from_filings,
                                str(root),
                                rel_from_root,
                                title,
                                {"ir_section": rel_from_filings.split("/")[1]},
                            )
                        )
                    elif rel_from_filings == "ir/documents/INDEX.md":
                        _safe_resolve_under(rel_from_root, root)
                        work.append(
                            (
                                rel_from_filings,
                                str(root),
                                rel_from_root,
                                "IR documents INDEX.md",
                                {"ir_section": "documents"},
                            )
                        )
    return work, excluded


# ---------------------------------------------------------------------------
# Exact SEC + IR filing evidence resolvers (all 20 Datadog & 21 ServiceNow tasks)
# ---------------------------------------------------------------------------

def _quarter_month(q: str) -> str:
    return {"1": "-03-", "2": "-06-", "3": "-09-", "4": "-12-"}[q]


def _sec_match(
    meta_by_id: dict[str, dict[str, Any]],
    *,
    forms: set[str],
    filing_date: str | None = None,
    report_prefix: str | None = None,
    filing_prefix: str | None = None,
    primary_doc: str | None = None,
    primary_doc_regex: str | None = None,
    accession: str | None = None,
) -> list[str]:
    matches: list[str] = []
    for doc_id, row in sorted(meta_by_id.items()):
        if not doc_id.startswith("sec/"):
            continue
        if row.get("form") not in forms:
            continue
        if filing_date and row.get("filingDate") != filing_date:
            continue
        if report_prefix and not str(row.get("reportDate", "")).startswith(report_prefix):
            continue
        if filing_prefix and not str(row.get("filingDate", "")).startswith(filing_prefix):
            continue
        if primary_doc and row.get("primaryDoc") != primary_doc:
            continue
        if primary_doc_regex and not re.search(primary_doc_regex, str(row.get("primaryDoc", "")), re.I):
            continue
        if accession and row.get("accession") != accession:
            continue
        matches.append(doc_id)
    return matches


def _ir_match(doc_ids: Iterable[str], pattern: str, *, prefix: str = "ir/") -> list[str]:
    rx = re.compile(pattern, re.I)
    return sorted(doc_id for doc_id in doc_ids if doc_id.startswith(prefix) and rx.search(doc_id))


def resolve_datadog_evidence(
    label: str,
    doc_ids: set[str],
    meta_by_id: dict[str, dict[str, Any]],
    *,
    task_id: str | None = None,
) -> list[Evidence]:
    def grp(name: str, ids: list[str], mode: str = "any", *, exact_one: bool = False) -> Evidence:
        unique = tuple(sorted(dict.fromkeys(ids)))
        if not unique:
            raise ValueError(f"datadog: empty evidence match for {name!r} (from {label!r})")
        if exact_one and len(unique) != 1:
            raise ValueError(f"datadog: expected exactly 1 filing for {name!r}, got {len(unique)}: {unique}")
        return Evidence(name, unique, mode)

    m_10k = re.fullmatch(r"FY(20\d\d) Form 10-K", label)
    if m_10k:
        fy = m_10k.group(1)
        return [grp(label, _sec_match(meta_by_id, forms={"10-K"}, report_prefix=f"{fy}-12"), mode="all", exact_one=True)]

    m_10q = re.fullmatch(r"Q([1-3]) (20\d\d) Form 10-Q", label)
    if m_10q:
        q, yr = m_10q.groups()
        return [grp(label, _sec_match(meta_by_id, forms={"10-Q"}, report_prefix=f"{yr}{_quarter_month(q)}"), mode="all", exact_one=True)]

    if label == "2019 Form 424B4 IPO prospectus":
        return [grp(label, _sec_match(meta_by_id, forms={"424B4"}, filing_date="2019-09-19", primary_doc="d745413d424b4.htm"), mode="all", exact_one=True)]

    if label == "2025 DEF 14A proxy statement":
        return [grp(label, _sec_match(meta_by_id, forms={"DEF 14A"}, filing_date="2025-04-18", primary_doc="ddog-20250418.htm"), mode="all", exact_one=True)]

    if label == "2024 SC 13G/A filings":
        # Separate group per distinct 2024 reporting holder (BlackRock, Vanguard, Olivier Pomel, ICONIQ).
        sc13_forms = {"SC 13G/A", "SCHEDULE 13G/A"}
        return [
            grp(
                f"{label} — BlackRock, Inc.",
                _sec_match(meta_by_id, forms=sc13_forms, accession="0001086364-24-005124"),
                mode="all",
                exact_one=True,
            ),
            grp(
                f"{label} — The Vanguard Group",
                _sec_match(meta_by_id, forms=sc13_forms, accession="0001104659-24-020733"),
                mode="all",
                exact_one=True,
            ),
            grp(
                f"{label} — Olivier Pomel",
                _sec_match(meta_by_id, forms=sc13_forms, accession="0001193125-24-036262")
                + _sec_match(meta_by_id, forms=sc13_forms, accession="0001193125-24-254130"),
                mode="any",
            ),
            grp(
                f"{label} — ICONIQ Strategic Partners II, L.P.",
                _sec_match(meta_by_id, forms=sc13_forms, accession="0001193125-24-036563"),
                mode="all",
                exact_one=True,
            ),
        ]

    if label == "Q4/FY2025 earnings release":
        return [grp(label, _ir_match(doc_ids, r"(?:^|/)[^/]*fourth-quarter-and-fiscal-year-2025-financial\.pdf$"), mode="all", exact_one=True)]

    ir_rules: dict[str, dict[str, str]] = {
        "AWS partnership and competency IR press releases": {
            "partnership": r"strategic-partnership-aws|partners-aws-launch",
            "competencies": r"aws-(?:security-networking-and-retail|government|migration(?:-modernization)?|education|microsoft-workloads)-competenc",
        },
        "AWS Government Competency IR press release": {
            "government competency": r"aws-government-competency-status\.pdf$",
        },
        "Google Cloud partnership IR press releases": {
            "partnership": r"google-cloud-extend-strategic-partnership|expands-strategic-partnership-google-cloud",
        },
        "Microsoft Azure partnership IR press releases": {
            "partnership": r"microsoft-announce-strategic-partnership|partners-microsoft-azure-cloud",
        },
        "Oracle Cloud support IR press releases": {
            "support": r"expanded-support-oracle-cloud|availability-datadog-monitoring-oracle",
        },
        "Gartner and analyst-recognition IR press releases": {
            "recognition": r"gartner.*(?:magic-quadrant|peer-insights)",
        },
        "AI Security IR press releases": {
            "ai security": r"expands-ai-security-capabilities|bits-ai-security-analyst",
        },
        "Bits AI IR press releases": {
            "bits ai": r"bits-ai-|unveils-latest-ai-agents",
        },
        "LLM Observability IR press releases": {
            "llm observability": r"llm-observability",
        },
        "Datadog AI Research IR press releases": {
            "ai research": r"datadog-ai-research-launches",
        },
        "Cloud cost management IR press releases": {
            "cloud cost": r"cloud-cost-management|state-cloud-costs-2024",
        },
        "Observability Pipelines IR press releases": {
            "observability pipelines": r"observability-pipelines",
        },
        "IR acquisition press releases": {
            "Sqreen": r"acquire-sqreen",
            "Cloudcraft": r"acquires-cloudcraft",
            "Seekret": r"acquires-seekret",
            "Eppo": r"acquires-eppo",
            "Metaplane": r"acquiring-metaplane",
        },
        "FedRAMP and GovRAMP IR press releases": {
            "FedRAMP": r"fedramp",
            "GovRAMP": r"govramp",
        },
        "HIPAA, ISO, and IRAP IR press releases": {
            "HIPAA": r"hipaa",
            "ISO": r"iso-27001",
            "IRAP": r"irap-protected",
        },
    }
    if label not in ir_rules:
        raise ValueError(f"datadog: uncurated requires_documents label: {label!r}")
    submap = ir_rules[label]
    if len(submap) == 1:
        (_, pat), = submap.items()
        matches = _ir_match(doc_ids, pat)
        return [grp(label, matches, mode="all" if len(matches) == 1 else "any")]
    return [
        grp(f"{label} — {sub}", m, mode="all" if len(m) == 1 else "any")
        for sub, pat in submap.items()
        for m in (_ir_match(doc_ids, pat),)
    ]


def resolve_servicenow_evidence(
    label: str,
    doc_ids: set[str],
    meta_by_id: dict[str, dict[str, Any]],
    *,
    task_id: str | None = None,
) -> list[Evidence]:
    def grp(name: str, ids: list[str], mode: str = "any", *, exact_one: bool = False) -> Evidence:
        unique = tuple(sorted(dict.fromkeys(ids)))
        if not unique:
            raise ValueError(f"servicenow: empty evidence match for {name!r} (from {label!r})")
        if exact_one and len(unique) != 1:
            raise ValueError(f"servicenow: expected exactly 1 doc for {name!r}, got {len(unique)}: {unique}")
        return Evidence(name, unique, mode)

    # Explicit parenthesized IR filename, e.g. "(doc_downloads_...pdf)"
    m_ir_file = re.search(r"\((doc_[A-Za-z0-9_.-]+\.pdf)\)", label)
    if m_ir_file:
        fname = m_ir_file.group(1)
        return [grp(label, _ir_match(doc_ids, r"(?:^|/)" + re.escape(fname) + r"$"), mode="all", exact_one=True)]

    if label == "IR documents INDEX.md":
        if "ir/documents/INDEX.md" not in doc_ids:
            raise ValueError("servicenow: ir/documents/INDEX.md missing from corpus")
        return [grp(label, ["ir/documents/INDEX.md"], mode="all", exact_one=True)]

    # Explicit filing date + supported form + optional parenthesized primaryDoc filename (e.g. "(now-20251231.htm)")
    m_date = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", label)
    m_form = re.search(r"\b(10-K/A|10-K|10-Q|DEF 14A|424B4|S-1/A|S-1|8-K)\b(?!/A\b)", label)
    m_pdoc = re.search(r"\(([A-Za-z0-9_.-]+\.htm)\)", label)
    if m_date and (m_form or "IPO prospectus" in label):
        form_name = m_form.group(1) if m_form else "424B4"
        if form_name not in SERVICENOW_SEC_FORMS:
            raise ValueError(f"servicenow: unsupported SEC form {form_name!r} in requirement {label!r}")
        return [
            grp(
                label,
                _sec_match(
                    meta_by_id,
                    forms={form_name},
                    filing_date=m_date.group(1),
                    primary_doc=m_pdoc.group(1) if m_pdoc else None,
                ),
                mode="all",
                exact_one=True,
            )
        ]

    if label == "FY2021 through FY2025 Form 10-K risk-factor sections":
        return [
            grp(
                f"{label} — FY{fy}",
                _sec_match(meta_by_id, forms={"10-K"}, report_prefix=f"{fy}-12"),
                mode="all",
                exact_one=True,
            )
            for fy in ("2021", "2022", "2023", "2024", "2025")
        ]

    if label == "FY2022, FY2023, FY2024, and FY2025 Form 10-K filings":
        return [
            grp(
                f"{label} — FY{fy}",
                _sec_match(meta_by_id, forms={"10-K"}, report_prefix=f"{fy}-12"),
                mode="all",
                exact_one=True,
            )
            for fy in ("2022", "2023", "2024", "2025")
        ]

    if label == "2012 Form S-1/A amendments":
        return [grp(label, _sec_match(meta_by_id, forms={"S-1/A"}, filing_prefix="2012-", primary_doc_regex=r"^d301887"), mode="any")]

    if label == "2026 Form 8-K filings around acquisition or strategic events":
        # Separate groups by distinct material financing / Armis acquisition event.
        return [
            grp(
                f"{label} — 2026-04-01 Revolving Credit Facility",
                _sec_match(meta_by_id, forms={"8-K"}, filing_date="2026-04-01"),
                mode="all",
                exact_one=True,
            ),
            grp(
                f"{label} — 2026-04-22 Armis Acquisition Term Loan",
                _sec_match(meta_by_id, forms={"8-K"}, filing_date="2026-04-22"),
                mode="all",
                exact_one=True,
            ),
            grp(
                f"{label} — 2026-05-15 Senior Notes Underwriting",
                _sec_match(meta_by_id, forms={"8-K"}, filing_date="2026-05-15"),
                mode="all",
                exact_one=True,
            ),
        ]

    if label == "Q1 FY2023 through Q1 FY2026 Form 10-Q filings":
        # One exact group per quarterly 10-Q across Q1 FY2023 .. Q1 FY2026 (10 quarters).
        out: list[Evidence] = []
        for yr in ("2023", "2024", "2025"):
            for q in ("1", "2", "3"):
                out.append(
                    grp(
                        f"{label} — Q{q} FY{yr}",
                        _sec_match(meta_by_id, forms={"10-Q"}, report_prefix=f"{yr}{_quarter_month(q)}"),
                        mode="all",
                        exact_one=True,
                    )
                )
        out.append(
            grp(
                f"{label} — Q1 FY2026",
                _sec_match(meta_by_id, forms={"10-Q"}, report_prefix="2026-03"),
                mode="all",
                exact_one=True,
            )
        )
        return out

    if label == "Q1 FY2023 through Q1 FY2026 earnings releases and investor presentations":
        # q10 is strictly a Q1-to-Q1 comparison (Q1 FY2023, Q1 FY2024, Q1 FY2025, Q1 FY2026);
        # q21 spans every quarter from Q1 FY2023 through Q1 FY2026.
        if task_id == "servicenow/q10":
            out = []
            for yr in ("2023", "2024", "2025"):
                out.append(
                    grp(
                        f"{label} — Q1 FY{yr} release",
                        _ir_match(doc_ids, rf"doc_financials_{yr}_q1_Q1-{yr}-Earnings-Release\.pdf$"),
                        mode="all",
                        exact_one=True,
                    )
                )
                out.append(
                    grp(
                        f"{label} — Q1 FY{yr} presentation",
                        _ir_match(doc_ids, rf"doc_presentation_{yr}_servicenow-q1-{yr}-investor-presentation\.pdf$"),
                        mode="all",
                        exact_one=True,
                    )
                )
            out.append(
                grp(
                    f"{label} — Q1 FY2026 release",
                    _ir_match(doc_ids, r"doc_financials_2026_q1_ER-Q1-FY26\.pdf$|news-releases/2026_ServiceNow-Reports-First-Quarter-2026"),
                    mode="any",
                )
            )
            out.append(
                grp(
                    f"{label} — Q1 FY2026 presentation",
                    _ir_match(doc_ids, r"doc_financials_2026_q1_ServiceNow-1Q26-Investor-Presentation\.pdf$"),
                    mode="all",
                    exact_one=True,
                )
            )
            return out

        # All quarters Q1 FY2023 .. Q1 FY2026 (exact per-quarter groups; 'any' only for duplicate copies of same quarter).
        out = []
        for yr in ("2023", "2024", "2025"):
            for q in ("1", "2", "3", "4"):
                if yr == "2025" and q == "4":
                    rel_ids = _ir_match(
                        doc_ids,
                        r"doc_financials_2025_q4_ServiceNow-Reports-Fourth-Quarter-and-Full-Year-2025|news-releases/2026_ServiceNow-Reports-Fourth-Quarter-and-Full-Year-2025",
                    )
                    pres_ids = _ir_match(doc_ids, r"doc_financials_2025_q4_ServiceNow-4Q25-Investor-Presentation\.pdf$")
                else:
                    rel_ids = _ir_match(doc_ids, rf"doc_financials_{yr}_q{q}_Q{q}-{yr}-Earnings-Release\.pdf$")
                    pres_ids = _ir_match(doc_ids, rf"doc_presentation_{yr}_servicenow-q{q}-{yr}-investor-presentation\.pdf$")
                out.append(grp(f"{label} — Q{q} FY{yr} release", rel_ids, mode="all" if len(rel_ids) == 1 else "any"))
                out.append(grp(f"{label} — Q{q} FY{yr} presentation", pres_ids, mode="all" if len(pres_ids) == 1 else "any"))
        out.append(
            grp(
                f"{label} — Q1 FY2026 release",
                _ir_match(doc_ids, r"doc_financials_2026_q1_ER-Q1-FY26\.pdf$|news-releases/2026_ServiceNow-Reports-First-Quarter-2026"),
                mode="any",
            )
        )
        out.append(
            grp(
                f"{label} — Q1 FY2026 presentation",
                _ir_match(doc_ids, r"doc_financials_2026_q1_ServiceNow-1Q26-Investor-Presentation\.pdf$"),
                mode="all",
                exact_one=True,
            )
        )
        return out

    m_fad = re.fullmatch(r"(20\d\d) Financial Analyst Day presentation", label)
    if m_fad:
        yr = m_fad.group(1)
        return [
            grp(
                label,
                _ir_match(doc_ids, rf"financial-analyst-day.*{yr}\.pdf$|{yr}-financial-analyst-day\.pdf$"),
                mode="all",
                exact_one=True,
            )
        ]

    ir_rules: dict[str, dict[str, str]] = {
        "Q4 FY2020 earnings release": {
            "release": r"doc_financials_2020_q4_Q4-Fiscal-Year-2020-Earnings-Release\.pdf$",
        },
        "Q4 FY2020 investor presentation": {
            "presentation": r"doc_presentation_2020_servicenow-q4-full-year-2020-investor-presentation\.pdf$",
        },
        "Q4 FY2025 earnings release and investor presentation": {
            "release": r"doc_financials_2025_q4_ServiceNow-Reports-Fourth-Quarter-and-Full-Year-2025|news-releases/2026_ServiceNow-Reports-Fourth-Quarter-and-Full-Year-2025",
            "presentation": r"doc_financials_2025_q4_ServiceNow-4Q25-Investor-Presentation\.pdf$",
        },
        "Q1 FY2026 earnings release and investor presentation": {
            "release": r"doc_financials_2026_q1_ER-Q1-FY26\.pdf$|news-releases/2026_ServiceNow-Reports-First-Quarter-2026",
            "presentation": r"doc_financials_2026_q1_ServiceNow-1Q26-Investor-Presentation\.pdf$",
        },
        "2026 IR press release on AI Control Tower": {
            "launch": r"news-releases/2026_ServiceNow-expands-AI-Control-Tower",
        },
        "2026 IR press release on Autonomous Security and Risk": {
            "launch": r"news-releases/2026_ServiceNow-launches-Autonomous-Security--Risk",
        },
        "2026 IR press release on Moveworks and Autonomous Workforce": {
            "launch": r"news-releases/2026_ServiceNow-(?:launches|brings)-Autonomous-Workforce",
        },
        "2026 IR press release on Autonomous Workforce and Moveworks": {
            "launch": r"news-releases/2026_ServiceNow-(?:launches|brings)-Autonomous-Workforce",
        },
        "2026 IR press release on Moveworks FedRAMP Moderate authorization": {
            "fedramp": r"news-releases/2026_Moveworks-from-ServiceNow-achieves-FedRAMP-moderate",
        },
        "2026 IR press release on completing the Armis acquisition": {
            "armis": r"news-releases/2026_ServiceNow-completes-Armis-acquisition",
        },
        "2026 IR press release on government trusted AI": {
            "government": r"news-releases/2026_ServiceNow-powers-government-reinvention-with-trusted-AI",
        },
        "2026 IR press releases on AI partnerships and product launches": {
            "partnerships": r"news-releases/2026_ServiceNow-(?:and-OpenAI|and-Google-Cloud|and-Anthropic|expands-AI-agent-governance.*Microsoft|extends-agentic-AI-governance.*NVIDIA)",
            "product launches": r"news-releases/2026_ServiceNow-(?:expands-AI-Control-Tower|launches-Autonomous-Workforce|launches-Autonomous-Security--Risk|moves-beyond-the-sidecar|turns-enterprise-AI-chaos)",
        },
        "2026 IR press releases on AI product launches, partnerships, Moveworks, Armis, and AI Control Tower": {
            "product launches": r"news-releases/2026_ServiceNow-(?:launches-Autonomous-Workforce|launches-Autonomous-Security--Risk|moves-beyond-the-sidecar|turns-enterprise-AI-chaos|opens-its-full-system-of-action)",
            "partnerships": r"news-releases/2026_ServiceNow-(?:and-OpenAI|and-Google-Cloud|and-Anthropic|expands-AI-agent-governance.*Microsoft|extends-agentic-AI-governance.*NVIDIA)",
            "Moveworks": r"news-releases/2026_(?:ServiceNow-launches-Autonomous-Workforce.*Moveworks|Moveworks-from-ServiceNow)",
            "Armis": r"news-releases/2026_ServiceNow-(?:completes-Armis-acquisition|launches-Autonomous-Security--Risk)",
            "AI Control Tower": r"news-releases/2026_ServiceNow-expands-AI-Control-Tower",
        },
        "2026 IR press releases on OpenAI, Google Cloud, Microsoft, NVIDIA, and Anthropic partnerships": {
            "OpenAI": r"news-releases/2026_ServiceNow-and-OpenAI-collaborate",
            "Google Cloud": r"news-releases/2026_ServiceNow-and-Google-Cloud-unite",
            "Microsoft": r"news-releases/2026_ServiceNow-expands-AI-agent-governance.*Microsoft",
            "NVIDIA": r"news-releases/2026_ServiceNow-extends-agentic-AI-governance.*NVIDIA|news-releases/2026_NVIDIA-GTC-2026",
            "Anthropic": r"news-releases/2026_ServiceNow-and-Anthropic-partner",
        },
        "2026 IR press releases on Accenture, Google Cloud, OpenAI, NVIDIA, FedEx, Fiserv, and partner program expansion": {
            "Accenture": r"news-releases/2026_ServiceNow-and-Accenture",
            "Google Cloud": r"news-releases/2026_ServiceNow-and-Google-Cloud",
            "OpenAI": r"news-releases/2026_ServiceNow-and-OpenAI",
            "NVIDIA": r"news-releases/2026_ServiceNow-extends-agentic-AI-governance.*NVIDIA|news-releases/2026_NVIDIA-GTC-2026",
            "FedEx": r"news-releases/2026_FedEx-and-ServiceNow",
            "Fiserv": r"news-releases/2026_ServiceNow-and-Fiserv",
            "Partner Program": r"news-releases/2026_ServiceNow-enhances-global-Partner-Program",
        },
        "2026 IR press releases on NVIDIA, Microsoft, and Autonomous Security and Risk": {
            "NVIDIA": r"news-releases/2026_ServiceNow-extends-agentic-AI-governance.*NVIDIA|news-releases/2026_NVIDIA-GTC-2026",
            "Microsoft": r"news-releases/2026_ServiceNow-expands-AI-agent-governance.*Microsoft",
            "Autonomous Security and Risk": r"news-releases/2026_ServiceNow-launches-Autonomous-Security--Risk",
        },
    }
    if label not in ir_rules:
        raise ValueError(f"servicenow: uncurated requires_documents label: {label!r}")
    submap = ir_rules[label]
    if len(submap) == 1:
        (_, pat), = submap.items()
        matches = _ir_match(doc_ids, pat)
        return [grp(label, matches, mode="all" if len(matches) == 1 else "any")]
    return [
        grp(f"{label} — {sub}", m, mode="all" if len(m) == 1 else "any")
        for sub, pat in submap.items()
        for m in (_ir_match(doc_ids, pat),)
    ]


def _resolve_task_evidence(
    source_key: str,
    requires_documents: list[str],
    doc_ids: set[str],
    meta_by_id: dict[str, dict[str, Any]],
    *,
    task_id: str | None = None,
) -> list[Evidence]:
    by_casefold: dict[str, list[str]] = defaultdict(list)
    for did in sorted(doc_ids):
        by_casefold[Path(did).name.casefold()].append(did)

    groups: list[Evidence] = []
    for label in requires_documents:
        if source_key == "datadog":
            groups.extend(resolve_datadog_evidence(label, doc_ids, meta_by_id, task_id=task_id))
        elif source_key == "servicenow":
            groups.extend(resolve_servicenow_evidence(label, doc_ids, meta_by_id, task_id=task_id))
        else:
            if not _is_safe_name(label):
                raise ValueError(f"{source_key}: forbidden required document {label!r}")
            matches = tuple(by_casefold.get(label.casefold(), ()))
            if not matches:
                raise ValueError(f"{source_key}: unresolved required document {label!r}")
            groups.append(Evidence(label, matches, "all" if len(matches) == 1 else "any"))
    return groups


def _summarize_exclusions(excluded_files: list[dict[str, Any]]) -> dict[str, Any]:
    counts: dict[str, int] = defaultdict(int)
    for item in excluded_files:
        reason = str(item.get("status") or item.get("reason") or "excluded")
        counts[reason] += 1
    return {"total": len(excluded_files), "by_reason": dict(sorted(counts.items()))}


def _format_file_manifest(obj: dict[str, Any]) -> bytes:
    """Compact-per-entry JSON serialization so 400+ filing pins stay compact and diff-friendly."""
    header = {k: v for k, v in obj.items() if k != "files"}
    lines = ["{"]
    for key in sorted(header):
        lines.append(f"  {json.dumps(key)}: {json.dumps(header[key], ensure_ascii=False, sort_keys=True)},")
    lines.append('  "files": [')
    files = obj["files"]
    for idx, entry in enumerate(files):
        comma = "," if idx + 1 < len(files) else ""
        lines.append("    " + _canonical_json(entry) + comma)
    lines.append("  ]")
    lines.append("}")
    return ("\n".join(lines) + "\n").encode("utf-8")


_ALLOWED_CORPUS_KEYS: frozenset[str] = frozenset(
    {
        "source_key",
        "corpus_id",
        "domain_kind",
        "license",
        "privacy_class",
        "privacy_note",
        "upstream_url",
        "external_judge_ok",
        "publish_file_list_in_git",
        "question_bank_relpath",
        "question_bank_sha256",
        "question_bank_total_questions",
        "gold_standard_relpath",
        "gold_standard_sha256",
        "snapshot_sha256",
        "file_manifest_sha256",
        "git_pin_relpath",
        "staged_generation",
        "staged_relpath",
        "staged_documents_sha256",
        "staged_documents_bytes",
        "task_evidence_sha256",
        "doc_count",
        "ocr_doc_count",
        "excluded_files_summary",
        "total_source_bytes",
        "total_extracted_chars",
        "total_pages",
        "admitted_task_count",
        "reserve_question_ids",
        "scope_rule",
    }
)
_ALLOWED_TASK_KEYS: frozenset[str] = frozenset(
    {
        "id",
        "source",
        "corpus_id",
        "task_dir",
        "question_id",
        "task_json_relpath",
        "task_json_sha256",
        "type",
        "difficulty",
        "cross_domain_angle",
        "has_cross_domain_angle",
        "in_smoke_manifest",
        "in_balanced30",
        "external_judge_ok",
        "evidence_group_count",
        "evidence_sha256",
        "evidence",
        "gold_exemplar",
    }
)
_ALLOWED_EXCLUDED_TASK_KEYS: frozenset[str] = frozenset(
    {
        "id",
        "source",
        "question_id",
        "in_smoke_manifest",
        "reason",
        "forbidden_document_count",
        "forbidden_task_dir_count",
    }
)


def _compute_staged_generation(cmeta: dict[str, Any]) -> str:
    return digest(
        {
            "snapshot_sha256": cmeta["snapshot_sha256"],
            "file_manifest_sha256": cmeta["file_manifest_sha256"],
            "staged_documents_sha256": cmeta["staged_documents_sha256"],
            "task_evidence_sha256": cmeta.get("task_evidence_sha256"),
        }
    )


def _validate_manifest_structure(manifest: dict[str, Any]) -> None:
    """Validate merged manifest invariants, privacy policy, canonical paths, and zero KEY_MATERIAL."""
    _assert_no_key_material_in_obj(manifest, "manifest")
    corpora = manifest.get("corpora")
    tasks_list = manifest.get("tasks")
    if not isinstance(corpora, dict) or not corpora:
        raise ValueError("Manifest must contain at least one corpus")
    if not isinstance(tasks_list, list) or not tasks_list:
        raise ValueError("Manifest must contain at least one admitted task")
    if not _is_hex64(manifest.get("smoke_v3_manifest_sha256")):
        raise ValueError("Manifest missing valid smoke_v3_manifest_sha256")

    seen_tids: set[str] = set()
    for src, cmeta in corpora.items():
        if src not in SOURCE_CONFIGS:
            raise KeyError(f"Unknown source in manifest: {src!r}")
        if not isinstance(cmeta, dict) or not set(cmeta) <= _ALLOWED_CORPUS_KEYS:
            raise ValueError(f"{src}: manifest corpus contains disallowed keys")
        cfg = SOURCE_CONFIGS[src]
        if cmeta.get("source_key") != src or cmeta.get("corpus_id") != cfg.corpus_id:
            raise ValueError(f"{src}: manifest corpus_id/source_key disagrees with SOURCE_CONFIGS")
        if bool(cmeta.get("external_judge_ok")) != cfg.external_judge_ok:
            raise ValueError(f"{src}: manifest external_judge_ok disagrees with policy")
        if bool(cmeta.get("publish_file_list_in_git")) != cfg.publish_file_list_in_git:
            raise ValueError(f"{src}: manifest publish_file_list_in_git disagrees with policy")
        if int(cmeta.get("doc_count", 0)) <= 0 or int(cmeta.get("admitted_task_count", 0)) <= 0:
            raise ValueError(f"{src}: empty corpus or admitted task list")
        if "excluded_files" in cmeta:
            raise ValueError(f"{src}: raw excluded_files list is forbidden in manifest")
        excl_sum = cmeta.get("excluded_files_summary")
        if (
            not isinstance(excl_sum, dict)
            or set(excl_sum) != {"total", "by_reason"}
            or type(excl_sum["total"]) is not int
            or not isinstance(excl_sum["by_reason"], dict)
            or any(not isinstance(k, str) or type(v) is not int for k, v in excl_sum["by_reason"].items())
        ):
            raise ValueError(f"{src}: invalid excluded_files_summary shape")
        expected_pin = f"pins/{src}.json" if cfg.publish_file_list_in_git else None
        if cmeta.get("git_pin_relpath") != expected_pin:
            raise ValueError(f"{src}: unexpected git_pin_relpath {cmeta.get('git_pin_relpath')!r}")
        for hfield in ("snapshot_sha256", "file_manifest_sha256", "staged_documents_sha256", "question_bank_sha256"):
            if not _is_hex64(cmeta.get(hfield)):
                raise ValueError(f"{src}: invalid {hfield}")
        if not cfg.publish_file_list_in_git and not _is_hex64(cmeta.get("task_evidence_sha256")):
            raise ValueError(f"{src}: private corpus missing valid task_evidence_sha256")
        staged_gen = cmeta.get("staged_generation")
        if not _is_hex64(staged_gen) or staged_gen != _compute_staged_generation(cmeta):
            raise ValueError(f"{src}: missing, non-hex, or mismatched staged_generation")
        if cmeta.get("staged_relpath") != f"{src}/{staged_gen}":
            raise ValueError(f"{src}: unexpected staged_relpath {cmeta.get('staged_relpath')!r}")
        _validate_relpath(cmeta["staged_relpath"])

    excluded_tasks = manifest.get("excluded_tasks", [])
    if not isinstance(excluded_tasks, list):
        raise ValueError("Manifest excluded_tasks must be a list")
    for ex in excluded_tasks:
        if not isinstance(ex, dict) or not set(ex) <= _ALLOWED_EXCLUDED_TASK_KEYS:
            raise ValueError(f"Manifest excluded_tasks entry contains disallowed keys: {sorted(ex) if isinstance(ex, dict) else type(ex)}")
        if ex.get("source") not in SOURCE_CONFIGS:
            raise ValueError(f"Unknown source in excluded_tasks: {ex.get('source')!r}")

    for tentry in tasks_list:
        if not isinstance(tentry, dict) or not set(tentry) <= _ALLOWED_TASK_KEYS:
            raise ValueError(f"Manifest task entry contains disallowed keys: {tentry.get('id') if isinstance(tentry, dict) else type(tentry)}")
        tid = tentry["id"]
        src = tentry["source"]
        tdir_name = tentry.get("task_dir")
        if src not in corpora:
            raise ValueError(f"{tid}: task source {src!r} missing from manifest corpora")
        if tid in seen_tids:
            raise ValueError(f"Duplicate task id in manifest: {tid!r}")
        seen_tids.add(tid)
        cfg = SOURCE_CONFIGS[src]
        if not isinstance(tdir_name, str) or not _is_safe_name(tdir_name):
            raise ValueError(f"{tid}: unsafe or missing task_dir {tdir_name!r}")
        if tid != f"{src}/{tdir_name}" or tentry.get("corpus_id") != cfg.corpus_id:
            raise ValueError(f"{tid}: inconsistent task id or corpus_id")
        expected_tj_rel = f"{src}/{tdir_name}/task.json"
        if tentry.get("task_json_relpath") != expected_tj_rel:
            raise ValueError(f"{tid}: task_json_relpath {tentry.get('task_json_relpath')!r} != {expected_tj_rel!r}")
        _validate_relpath(tentry["task_json_relpath"])
        if not _is_hex64(tentry.get("task_json_sha256")) or not _is_hex64(tentry.get("evidence_sha256")):
            raise ValueError(f"{tid}: missing or invalid task_json_sha256 or evidence_sha256")
        if bool(tentry.get("external_judge_ok")) != cfg.external_judge_ok:
            raise ValueError(f"{tid}: task external_judge_ok disagrees with policy")
        if tentry.get("type") not in rubrics.TYPE_CRITERIA:
            raise ValueError(f"{tid}: unsupported task type {tentry.get('type')!r}")
        if tentry.get("difficulty") not in rubrics.DIFFICULTY_BARS:
            raise ValueError(f"{tid}: unsupported difficulty {tentry.get('difficulty')!r}")
        if int(tentry.get("evidence_group_count", 0)) <= 0:
            raise ValueError(f"{tid}: task must have at least one evidence group")
        if cfg.publish_file_list_in_git:
            evs = tentry.get("evidence")
            if not isinstance(evs, list) or not evs:
                raise ValueError(f"{tid}: missing public evidence groups")
            labels = [e["label"] for e in evs]
            if any(not isinstance(lbl, str) or not lbl.strip() for lbl in labels) or len(labels) != len(set(labels)):
                raise ValueError(f"{tid}: evidence labels must be non-empty and unique")
        else:
            if "evidence" in tentry or tentry.get("cross_domain_angle") is not None:
                raise ValueError(f"{tid}: private corpus must not publish evidence or cross_domain_angle in git manifest")
            if not re.fullmatch(r"\d+", str(tentry.get("question_id", ""))):
                raise ValueError(f"{tid}: private corpus question_id must be strictly numeric")


# ---------------------------------------------------------------------------
# Atomic staging & manifest generation
# ---------------------------------------------------------------------------

def stage_all(
    *,
    projects_root: Path = DEFAULT_PROJECTS_ROOT,
    animations_root: Path | None = None,
    stage_root: Path = DEFAULT_STAGE_ROOT,
    manifest_path: Path = MANIFEST_PATH,
    pins_dir: Path | None = None,
    workers: int = 4,
    sources: Iterable[str] = SOURCES,
    enable_ocr: bool = True,
    use_ocr_cache: bool = True,
) -> dict[str, Any]:
    """Extract, verify, SHA-256 pin, and atomically stage all Stage-2 corpora and tasks.

    Validates every corpus and task BEFORE publishing content-addressed staged
    generations, pins, or ``manifest.json`` so an interrupted or failed run never
    invalidates an existing snapshot. Refuses any ``stage_root`` inside the git
    repository checkout.
    """
    t0 = time.monotonic()
    proj = _safe_resolve_root(projects_root)
    st_root = _assert_stage_root_outside_repo(stage_root)
    man_abs = _assert_no_links_in_ancestors(Path(manifest_path), require_exists=False)
    man_parent = _ensure_safe_dir_under(man_abs.parent, man_abs.parent, forbid_repo=False)
    man_path = man_parent / man_abs.name
    p_dir_raw = Path(pins_dir) if pins_dir is not None else (man_parent / "pins")
    p_dir_abs = _assert_no_links_in_ancestors(p_dir_raw, require_exists=False)

    sources_list = list(sources)
    if not sources_list:
        raise ValueError("sources must not be empty")
    if len(sources_list) != len(set(sources_list)):
        raise ValueError(f"Duplicate sources requested: {sources_list!r}")
    for s in sources_list:
        if s not in SOURCE_CONFIGS:
            raise KeyError(f"Unknown source: {s!r}")

    smoke_root_dir = _safe_resolve_root(proj / "ant-irys" / "results" / "smoke_v3" / "ad_hoc")
    smoke_manifest_obj, smoke_manifest_sha = _read_verified_json(
        Path("manifest.json"), root=smoke_root_dir
    )
    smoke_manifest_ids = {row["task_id"] for row in smoke_manifest_obj["tasks"]}
    balanced30_ids = (smoke_manifest_ids - set(BALANCED30_REPLACEMENTS)) | set(BALANCED30_REPLACEMENTS.values())

    _ensure_safe_dir_under(st_root, st_root, forbid_repo=True)
    ocr_cache_dir = st_root / "_ocr_cache"

    # Build everything in memory / pending writes first; publish atomically only after full validation.
    prior_manifest: dict[str, Any] | None = None
    prior_manifest_sha: str | None = None
    if not _is_reparse_or_link(man_path) and man_path.exists():
        prior_manifest, prior_manifest_sha = _read_verified_json(man_path)

    # Collect trusted prior extracted_text_sha256 digests so warm OCR cache hits are verified
    # against a previously pinned manifest (unpinned/tampered OCR cache entries are rebuilt fresh).
    prior_ocr_digests: dict[tuple[str, str], str] = {}
    if use_ocr_cache and prior_manifest is not None:
        for src_k, prior_cmeta in prior_manifest.get("corpora", {}).items():
            if src_k not in sources_list:
                continue
            try:
                prior_fman = _load_file_manifest(
                    src_k,
                    prior_cmeta,
                    manifest_path=man_path,
                    pins_dir=p_dir_abs,
                    stage_root=st_root,
                    verify_hashes=True,
                )
                for fentry in prior_fman.get("files", []):
                    if "rapidocr" in str(fentry.get("extraction_method", "")):
                        prior_ocr_digests[(src_k, fentry["sha256"])] = fentry["extracted_text_sha256"]
            except Exception:
                # Ignore stale/incompatible prior pins; fresh OCR will run from verified PDF bytes.
                continue

    existing = prior_manifest if (prior_manifest is not None and set(sources_list) != set(SOURCES)) else None
    if existing is not None:
        _validate_manifest_structure(existing)
        for ret_src, ret_cmeta in existing["corpora"].items():
            if ret_src in set(sources_list):
                continue
            _load_file_manifest(
                ret_src,
                ret_cmeta,
                manifest_path=man_path,
                pins_dir=p_dir_abs,
                stage_root=st_root,
                verify_hashes=True,
                verify_both_copies=SOURCE_CONFIGS[ret_src].publish_file_list_in_git,
            )

    corpora_manifest: dict[str, Any] = dict(existing["corpora"]) if existing else {}
    all_tasks_manifest: list[dict[str, Any]] = (
        [dict(t) for t in existing["tasks"] if t["source"] not in set(sources_list)] if existing else []
    )
    excluded_tasks: list[dict[str, Any]] = (
        [dict(t) for t in existing["excluded_tasks"] if t.get("source") not in set(sources_list)] if existing else []
    )
    # Recompute subset membership for retained tasks if smoke manifest changed.
    for retained in all_tasks_manifest:
        retained["in_smoke_manifest"] = retained["id"] in smoke_manifest_ids
        retained["in_balanced30"] = retained["id"] in balanced30_ids

    # Pending writes: (dst_path, raw_bytes, trusted_root, forbid_repo)
    pending_staged_writes: list[tuple[Path, bytes, Path, bool]] = []
    pending_pin_writes: list[tuple[Path, bytes, Path, bool]] = []

    for source_key in sources_list:
        tsrc = time.monotonic()
        cfg = SOURCE_CONFIGS[source_key]
        paths = _resolve_source_paths(source_key, projects_root=proj, animations_root=animations_root)
        corpus_root = _safe_resolve_root(paths["corpus_root"])  # type: ignore[arg-type]
        smoke_tasks_dir = _safe_resolve_root(paths["smoke_tasks_dir"])  # type: ignore[arg-type]
        qbank_path = paths["question_bank"]
        assert qbank_path is not None
        qbank_rows, qbank_sha = _read_verified_json(qbank_path)
        qbank_by_id = {str(q["id"]): q for q in qbank_rows}

        gold_path = paths["gold_standard"]
        gold_sha: str | None = None
        gold_sections_map: dict[int, str] = {}
        if gold_path is not None:
            gold_raw, gold_sha = _read_verified_bytes(gold_path)
            gold_sections_map = _gold_sections_from_bytes(gold_raw)

        # 1. Enumerate and extract all corpus documents.
        work, pre_excluded = _enumerate_corpus_candidates(source_key, corpus_root)
        if workers > 1 and len(work) > 16:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                extracted_rows = list(pool.map(_extract_one_file, work, chunksize=8))
        else:
            extracted_rows = [_extract_one_file(item) for item in work]

        admitted_rows: list[dict[str, Any]] = []
        excluded_files = list(pre_excluded)
        ocr_count = 0
        for row in extracted_rows:
            if row["status"] == "admitted":
                admitted_rows.append(row)
            elif row["status"] == "needs_ocr":
                if enable_ocr:
                    print(
                        f"[{source_key}] Running RapidOCR fallback ({len(row['ocr_pages'])}/{row['page_count']} pages, "
                        f"dpi={OCR_DPI}, {row['bytes'] / 1e6:.1f} MB)...",
                        flush=True,
                    )
                    trusted_digest = prior_ocr_digests.get((source_key, row["sha256"])) if use_ocr_cache else None
                    done = _finalize_ocr_row(
                        row,
                        ocr_cache_dir=ocr_cache_dir,
                        stage_root=st_root,
                        workers=workers,
                        dpi=OCR_DPI,
                        trusted_text_sha256=trusted_digest,
                    )
                    if done["status"] == "admitted":
                        ocr_count += 1
                        admitted_rows.append(done)
                    else:
                        excluded_files.append({"status": done["status"]})
                else:
                    # Preserve native text of hybrid PDFs when OCR is disabled rather than dropping them.
                    native_body = "\n".join(row["page_texts"])
                    if native_body.strip() and not KEY_MATERIAL.search(native_body):
                        admitted_rows.append(
                            {
                                "id": row["id"],
                                "status": "admitted",
                                "relpath": row["relpath"],
                                "title": row["title"],
                                "sha256": row["sha256"],
                                "bytes": row["bytes"],
                                "extracted_text_sha256": _sha256_bytes(native_body.encode("utf-8")),
                                "extracted_chars": len(native_body),
                                "extraction_method": "pymupdf_text_no_ocr",
                                "page_count": row["page_count"],
                                "meta": row.get("meta", {}),
                                "text": native_body,
                            }
                        )
                    else:
                        excluded_files.append({"status": "excluded_ocr_disabled"})
            else:
                excluded_files.append({"status": row["status"]})

        if not admitted_rows:
            raise ValueError(f"{source_key}: no admissible documents extracted")

        admitted_rows.sort(key=lambda r: r["id"])
        doc_ids = {r["id"] for r in admitted_rows}
        if len(doc_ids) != len(admitted_rows):
            raise ValueError(f"{source_key}: duplicate document IDs")
        meta_by_id = {r["id"]: r["meta"] for r in admitted_rows}

        # 2. Validate & resolve ALL tasks BEFORE writing any pin or staged file!
        seen_qids: set[str] = set()
        source_tasks: list[dict[str, Any]] = []
        source_excluded: list[dict[str, Any]] = []
        priv_ev_map: dict[str, list[dict[str, Any]]] = {}

        file_inventory = [
            {
                "id": r["id"],
                "relpath": r["relpath"],
                "title": r["title"],
                "sha256": r["sha256"],
                "bytes": r["bytes"],
                "extracted_text_sha256": r["extracted_text_sha256"],
                "extracted_chars": r["extracted_chars"],
                "extraction_method": r["extraction_method"],
                **({"page_count": r["page_count"]} if r["page_count"] is not None else {}),
                **({"meta": r["meta"]} if r["meta"] else {}),
            }
            for r in admitted_rows
        ]
        _assert_no_key_material_in_obj(file_inventory, f"{source_key}.file_inventory")
        snapshot_sha = digest(
            [
                {"id": f["id"], "relpath": f["relpath"], "sha256": f["sha256"], "bytes": f["bytes"]}
                for f in file_inventory
            ]
        )

        forbidden_task_dir_count = 0
        for tdir in sorted(smoke_tasks_dir.iterdir(), key=lambda p: p.name):
            if not _is_safe_entry(tdir):
                forbidden_task_dir_count += 1
                continue
            if not tdir.is_dir():
                continue
            full_task_id = f"{source_key}/{tdir.name}"
            tdata, tjson_sha = _read_verified_json(Path(tdir.name) / "task.json", root=smoke_tasks_dir)
            if tdata.get("task_id") is not None and tdata.get("task_id") != full_task_id:
                raise ValueError(
                    f"{full_task_id}: task.json internal task_id {tdata.get('task_id')!r} disagrees with {full_task_id!r}"
                )
            question_text = tdata.get("instructions")
            if not isinstance(question_text, str) or not question_text.strip():
                raise ValueError(f"{full_task_id}: blank or missing instructions in task.json")
            _assert_no_key_material_in_obj(tdata, f"{full_task_id}.task_json")
            tmeta = tdata["metadata"]
            qid_str = str(tmeta["question_id"])
            seen_qids.add(qid_str)

            orig = qbank_by_id.get(qid_str)
            if orig is None:
                raise ValueError(f"{full_task_id}: question_id {qid_str!r} missing from {qbank_path}")
            _assert_no_key_material_in_obj(orig, f"{full_task_id}.qbank")
            if orig["question"] != question_text or orig["requires_documents"] != tmeta["requires_documents"]:
                raise ValueError(f"{full_task_id}: mismatch between smoke task.json and {qbank_path}")

            if source_key in REPO_EVAL_FOLDERS:
                task_sd = tdir / "source_documents"
                if not _is_safe_entry(task_sd) or not task_sd.is_dir():
                    raise ValueError(f"{full_task_id}: missing, linked, or unsafe task source_documents/")
                task_sd_resolved = _safe_resolve_under(f"{tdir.name}/source_documents", smoke_tasks_dir)
                expected_raw_by_name = {r["id"]: r["sha256"] for r in extracted_rows if "sha256" in r}
                task_sd_hashes = {}
                for p in sorted(task_sd_resolved.iterdir(), key=lambda x: x.name):
                    if not _is_safe_entry(p):
                        continue
                    if p.is_dir():
                        raise ValueError(f"{full_task_id}: unexpected nested directory in task source_documents/: {p.name}")
                    if p.is_file() and p.suffix.casefold() in {".md", ".txt", ".json"}:
                        _, h = _read_verified_bytes(Path(p.name), root=task_sd_resolved)
                        task_sd_hashes[p.name] = h
                if task_sd_hashes != expected_raw_by_name:
                    raise ValueError(f"{full_task_id}: task source_documents differs from pinned snapshot")

            reqs = list(tmeta["requires_documents"])
            forbidden_reqs = [r for r in reqs if not _is_safe_requirement(source_key, r)]
            if forbidden_reqs:
                source_excluded.append(
                    {
                        "id": full_task_id,
                        "source": source_key,
                        "question_id": tmeta["question_id"],
                        "in_smoke_manifest": full_task_id in smoke_manifest_ids,
                        "reason": "requires_forbidden_path",
                        "forbidden_document_count": len(forbidden_reqs),
                    }
                )
                continue

            ev_groups = _resolve_task_evidence(source_key, reqs, doc_ids, meta_by_id, task_id=full_task_id)
            if not ev_groups:
                raise ValueError(f"{full_task_id}: resolved zero evidence groups")
            ev_labels = [g.label for g in ev_groups]
            if any(not lbl.strip() for lbl in ev_labels) or len(ev_labels) != len(set(ev_labels)):
                raise ValueError(f"{full_task_id}: evidence group labels must be non-empty and unique")
            ev_serialized = [{"label": g.label, "ids": list(g.ids), "mode": g.mode} for g in ev_groups]
            ev_sha = digest(ev_serialized)

            gold_exemplar_meta: dict[str, Any] | None = None
            if cfg.has_gold_standard:
                sec_num = int(tmeta["question_id"])
                if sec_num not in gold_sections_map:
                    raise ValueError(f"{full_task_id}: missing section ## {sec_num}. in {gold_path}")
                sec_text = gold_sections_map[sec_num]
                gold_exemplar_meta = {
                    "mode": "exemplar_only",
                    "non_prescriptive": True,
                    "section": sec_num,
                    "sha256": _sha256_bytes(sec_text.encode("utf-8")),
                    "chars": len(sec_text),
                }

            task_entry: dict[str, Any] = {
                "id": full_task_id,
                "source": source_key,
                "corpus_id": cfg.corpus_id,
                "task_dir": tdir.name,
                "question_id": tmeta["question_id"],
                "task_json_relpath": f"{source_key}/{tdir.name}/task.json",
                "task_json_sha256": tjson_sha,
                "type": tmeta.get("type", "analysis"),
                "difficulty": tmeta.get("difficulty", "analytical"),
                "cross_domain_angle": tmeta.get("cross_domain_angle") if cfg.publish_file_list_in_git else None,
                "has_cross_domain_angle": bool(tmeta.get("cross_domain_angle")),
                "in_smoke_manifest": full_task_id in smoke_manifest_ids,
                "in_balanced30": full_task_id in balanced30_ids,
                "external_judge_ok": cfg.external_judge_ok,
                "evidence_group_count": len(ev_groups),
                "evidence_sha256": ev_sha,
                "gold_exemplar": gold_exemplar_meta,
            }
            if cfg.publish_file_list_in_git:
                task_entry["evidence"] = ev_serialized
            else:
                priv_ev_map[full_task_id] = ev_serialized
            source_tasks.append(task_entry)

        if forbidden_task_dir_count:
            source_excluded.append(
                {
                    "id": f"{source_key}/<excluded_task_dirs>",
                    "source": source_key,
                    "reason": "forbidden_task_dir",
                    "forbidden_task_dir_count": forbidden_task_dir_count,
                }
            )
        if not source_tasks:
            raise ValueError(f"{source_key}: zero admitted tasks")

        # 3. Prepare serialized staged artifacts in memory (content-addressed immutable generation).
        docs_lines = [
            _canonical_json(
                {
                    "id": r["id"],
                    "source": r["relpath"],
                    "title": r["title"],
                    "sha256": r["sha256"],
                    "extracted_text_sha256": r["extracted_text_sha256"],
                    "extraction_method": r["extraction_method"],
                    "text": r["text"],
                }
            )
            for r in admitted_rows
        ]
        docs_jsonl_bytes = ("\n".join(docs_lines) + "\n").encode("utf-8")
        staged_docs_sha = _sha256_bytes(docs_jsonl_bytes)
        staged_docs_bytes = len(docs_jsonl_bytes)

        excl_summary = _summarize_exclusions(excluded_files)
        file_manifest_obj = {
            "source_key": source_key,
            "corpus_id": cfg.corpus_id,
            "snapshot_sha256": snapshot_sha,
            "doc_count": len(file_inventory),
            "ocr_doc_count": ocr_count,
            "total_source_bytes": sum(f["bytes"] for f in file_inventory),
            "total_extracted_chars": sum(f["extracted_chars"] for f in file_inventory),
            "excluded_files_summary": excl_summary,
            "files": file_inventory,
        }
        _assert_no_key_material_in_obj(file_manifest_obj, f"{source_key}.file_manifest")
        file_manifest_bytes = _format_file_manifest(file_manifest_obj)
        file_manifest_sha = _sha256_bytes(file_manifest_bytes)

        priv_ev_bytes: bytes | None = None
        task_ev_sha: str | None = None
        if not cfg.publish_file_list_in_git:
            _assert_no_key_material_in_obj(priv_ev_map, f"{source_key}.task_evidence")
            priv_ev_bytes = (json.dumps(priv_ev_map, indent=2, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
            task_ev_sha = _sha256_bytes(priv_ev_bytes)

        # Immutable content-addressed staged generation so re-extractions never overwrite active generations.
        staged_generation = digest(
            {
                "snapshot_sha256": snapshot_sha,
                "file_manifest_sha256": file_manifest_sha,
                "staged_documents_sha256": staged_docs_sha,
                "task_evidence_sha256": task_ev_sha,
            }
        )
        corpus_stage_dir = st_root / source_key / staged_generation
        pending_staged_writes.append((corpus_stage_dir / "documents.jsonl", docs_jsonl_bytes, st_root, True))
        pending_staged_writes.append((corpus_stage_dir / "file_manifest.json", file_manifest_bytes, st_root, True))

        git_pin_relpath: str | None = None
        if cfg.publish_file_list_in_git:
            git_pin_relpath = f"pins/{source_key}.json"
            pending_pin_writes.append((p_dir_abs / f"{source_key}.json", file_manifest_bytes, p_dir_abs, False))
        else:
            assert priv_ev_bytes is not None
            pending_staged_writes.append((corpus_stage_dir / "task_evidence.json", priv_ev_bytes, st_root, True))

        reserve_ids = [str(q["id"]) for q in qbank_rows if str(q["id"]) not in seen_qids]
        qbank_resolved = _safe_resolve_root(qbank_path)
        gold_resolved = _safe_resolve_root(gold_path) if gold_path is not None else None
        corpora_manifest[source_key] = {
            "source_key": source_key,
            "corpus_id": cfg.corpus_id,
            "domain_kind": cfg.domain_kind,
            "license": cfg.license_name,
            "privacy_class": cfg.privacy_class,
            "privacy_note": cfg.privacy_note,
            "upstream_url": cfg.upstream_url,
            "external_judge_ok": cfg.external_judge_ok,
            "publish_file_list_in_git": cfg.publish_file_list_in_git,
            "question_bank_relpath": (
                qbank_resolved.relative_to(proj).as_posix()
                if qbank_resolved.is_relative_to(proj)
                else qbank_resolved.name
            ),
            "question_bank_sha256": qbank_sha,
            "question_bank_total_questions": len(qbank_rows),
            "gold_standard_relpath": (
                gold_resolved.relative_to(proj).as_posix()
                if gold_resolved is not None and gold_resolved.is_relative_to(proj)
                else None
            ),
            "gold_standard_sha256": gold_sha,
            "snapshot_sha256": snapshot_sha,
            "file_manifest_sha256": file_manifest_sha,
            "git_pin_relpath": git_pin_relpath,
            "staged_generation": staged_generation,
            "staged_relpath": f"{source_key}/{staged_generation}",
            "staged_documents_sha256": staged_docs_sha,
            "staged_documents_bytes": staged_docs_bytes,
            "task_evidence_sha256": task_ev_sha,
            "doc_count": len(file_inventory),
            "ocr_doc_count": ocr_count,
            "excluded_files_summary": excl_summary,
            "total_source_bytes": sum(f["bytes"] for f in file_inventory),
            "total_extracted_chars": sum(f["extracted_chars"] for f in file_inventory),
            "total_pages": sum(f["page_count"] for f in file_inventory if f.get("page_count") is not None) or None,
            "admitted_task_count": len(source_tasks),
            "reserve_question_ids": reserve_ids,
            "scope_rule": (
                f"SEC forms {sorted(DATADOG_SEC_FORMS)} + IR PDFs + ir/documents/INDEX.md"
                if source_key == "datadog"
                else f"SEC forms {sorted(SERVICENOW_SEC_FORMS)} + IR PDFs + ir/documents/INDEX.md"
                if source_key == "servicenow"
                else "curated ant-irys ad_hoc_repo_eval source_documents/ snapshot (non-forbidden .md/.txt/.json)"
                if source_key in REPO_EVAL_FOLDERS
                else "top-level PDFs in private animations PDF archive (non-forbidden)"
            ),
        }
        all_tasks_manifest.extend(source_tasks)
        excluded_tasks.extend(source_excluded)
        print(
            f"[{source_key}] validated: docs={len(file_inventory)} (ocr={ocr_count}), "
            f"tasks={len(source_tasks)}, snap={snapshot_sha[:12]} ({time.monotonic() - tsrc:.1f}s)",
            flush=True,
        )

    all_tasks_manifest.sort(key=lambda t: (SOURCES.index(t["source"]), t["id"]))
    excluded_tasks.sort(key=lambda t: (t.get("source", ""), t.get("id", "")))
    corpora_manifest = {k: corpora_manifest[k] for k in SOURCES if k in corpora_manifest}

    manifest = {
        "schema_version": "irys-stage2-v1",
        "grading_policy": "reference_free_v1",
        "smoke_v3_manifest_sha256": smoke_manifest_sha,
        "balanced30_replacements": BALANCED30_REPLACEMENTS,
        "counts": {
            "corpora": len(corpora_manifest),
            "admitted_tasks": len(all_tasks_manifest),
            "excluded_tasks": len(excluded_tasks),
            "smoke_manifest_admitted": sum(1 for t in all_tasks_manifest if t["in_smoke_manifest"]),
            "balanced30_admitted": sum(1 for t in all_tasks_manifest if t["in_balanced30"]),
            "total_documents": sum(c["doc_count"] for c in corpora_manifest.values()),
            "total_ocr_documents": sum(c["ocr_doc_count"] for c in corpora_manifest.values()),
            "total_source_bytes": sum(c["total_source_bytes"] for c in corpora_manifest.values()),
            "total_extracted_chars": sum(c["total_extracted_chars"] for c in corpora_manifest.values()),
        },
        "corpora": corpora_manifest,
        "excluded_tasks": excluded_tasks,
        "tasks": all_tasks_manifest,
    }
    _validate_manifest_structure(manifest)
    manifest_bytes = (json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")

    # 4. Serialized atomic publication: write immutable content-addressed staged artifacts first,
    #    then under an exclusive commit lock update public pins and publish manifest.json LAST
    #    with full pin rollback (restoring modified pins and removing newly created ones) on failure.
    for dst_path, raw_data, t_root, forbid_repo in pending_staged_writes:
        _atomic_write_bytes(dst_path, raw_data, trusted_root=t_root, forbid_repo=forbid_repo)

    with _ManifestCommitLock(man_parent):
        # CAS check: refuse committing if manifest.json changed or appeared concurrently.
        if prior_manifest_sha is not None:
            if _is_reparse_or_link(man_path) or not man_path.exists():
                raise RuntimeError("Prior manifest disappeared before commit")
            _, current_man_sha = _read_verified_bytes(man_path, root=man_parent)
            if current_man_sha != prior_manifest_sha:
                raise RuntimeError(
                    "Concurrent manifest modification detected during staging (CAS mismatch); re-run stage."
                )
        elif _is_reparse_or_link(man_path) or man_path.exists():
            raise RuntimeError(
                "Concurrent manifest appeared during initial staging (CAS mismatch); re-run stage."
            )
        if pending_pin_writes:
            _ensure_safe_dir_under(p_dir_abs, p_dir_abs, forbid_repo=False)

        prior_pins: dict[Path, tuple[bytes, Path, bool]] = {}
        for dst_path, _, t_root, forbid_repo in pending_pin_writes:
            _assert_no_links_in_ancestors(dst_path, require_exists=False)
            if not _is_reparse_or_link(dst_path) and dst_path.exists():
                prior_bytes, _ = _read_verified_bytes(dst_path, root=_safe_resolve_root(t_root))
                prior_pins[dst_path] = (prior_bytes, t_root, forbid_repo)

        written_pins: list[Path] = []
        try:
            for dst_path, raw_data, t_root, forbid_repo in pending_pin_writes:
                _atomic_write_bytes(dst_path, raw_data, trusted_root=t_root, forbid_repo=forbid_repo)
                written_pins.append(dst_path)
            _atomic_write_bytes(man_path, manifest_bytes, trusted_root=man_parent, forbid_repo=False)
        except Exception:
            for dst_path in written_pins:
                if dst_path in prior_pins:
                    prior_bytes, t_root, forbid_repo = prior_pins[dst_path]
                    try:
                        _atomic_write_bytes(dst_path, prior_bytes, trusted_root=t_root, forbid_repo=forbid_repo)
                    except Exception:
                        pass
                else:
                    try:
                        if not _is_reparse_or_link(dst_path):
                            dst_path.unlink(missing_ok=True)
                    except Exception:
                        pass
            raise

    elapsed = time.monotonic() - t0
    print(
        f"Published {manifest['counts']['corpora']} corpora, "
        f"{manifest['counts']['total_documents']} docs ({manifest['counts']['total_ocr_documents']} OCR), "
        f"{manifest['counts']['admitted_tasks']} admitted tasks "
        f"({manifest['counts']['excluded_tasks']} excluded) in {elapsed:.1f}s",
        flush=True,
    )
    return manifest


# ---------------------------------------------------------------------------
# Loading, verification, privacy enforcement, and E2E adapters
# ---------------------------------------------------------------------------

def assert_transport_allowed(source_or_task_id: str, *, external_transport: bool) -> None:
    """Hard privacy guard enforcing SOURCE_CONFIGS at external writer/judge boundaries."""
    source_key = source_or_task_id.split("/", 1)[0]
    if source_key not in SOURCE_CONFIGS:
        raise KeyError(f"Unknown source: {source_key!r}")
    cfg = SOURCE_CONFIGS[source_key]
    if external_transport and not cfg.external_judge_ok:
        raise PermissionError(
            f"External transport refused for {source_or_task_id!r} "
            f"(privacy_class={cfg.privacy_class!r}, external_judge_ok=False). "
            "Use local writer and local judge transports only."
        )


def load_manifest(manifest_path: Path = MANIFEST_PATH) -> dict[str, Any]:
    man_resolved = _safe_resolve_root(manifest_path)
    obj, _ = _read_verified_json(man_resolved)
    _validate_manifest_structure(obj)
    return obj


def _assert_corpus_meta_policy(source_key: str, cmeta: dict[str, Any]) -> SourceConfig:
    cfg = SOURCE_CONFIGS[source_key]
    if cmeta.get("source_key") != source_key or cmeta.get("corpus_id") != cfg.corpus_id:
        raise ValueError(
            f"{source_key}: manifest corpus identity ({cmeta.get('source_key')!r}, {cmeta.get('corpus_id')!r}) "
            f"disagrees with policy ({source_key!r}, {cfg.corpus_id!r})"
        )
    if bool(cmeta.get("external_judge_ok")) != cfg.external_judge_ok:
        raise ValueError(
            f"{source_key}: manifest external_judge_ok={cmeta.get('external_judge_ok')} "
            f"disagrees with policy {cfg.external_judge_ok}"
        )
    if bool(cmeta.get("publish_file_list_in_git")) != cfg.publish_file_list_in_git:
        raise ValueError(
            f"{source_key}: manifest publish_file_list_in_git={cmeta.get('publish_file_list_in_git')} "
            f"disagrees with policy {cfg.publish_file_list_in_git}"
        )
    expected_pin = f"pins/{source_key}.json" if cfg.publish_file_list_in_git else None
    if cmeta.get("git_pin_relpath") != expected_pin:
        raise ValueError(f"{source_key}: unexpected git_pin_relpath {cmeta.get('git_pin_relpath')!r}")
    staged_gen = cmeta.get("staged_generation")
    if not _is_hex64(staged_gen) or staged_gen != _compute_staged_generation(cmeta):
        raise ValueError(f"{source_key}: missing, non-hex, or mismatched staged_generation {staged_gen!r}")
    expected_staged = f"{source_key}/{staged_gen}"
    if cmeta.get("staged_relpath") != expected_staged:
        raise ValueError(f"{source_key}: invalid staged_relpath {cmeta.get('staged_relpath')!r}")
    _validate_relpath(cmeta["staged_relpath"])
    return cfg


def _load_file_manifest(
    source_key: str,
    corpus_meta: dict[str, Any],
    *,
    manifest_path: Path = MANIFEST_PATH,
    pins_dir: Path | None = None,
    stage_root: Path = DEFAULT_STAGE_ROOT,
    verify_hashes: bool = True,
    verify_both_copies: bool = False,
) -> dict[str, Any]:
    cfg = _assert_corpus_meta_policy(source_key, corpus_meta)
    man_resolved = _safe_resolve_root(manifest_path)
    man_dir = man_resolved.parent
    p_dir_path = _assert_no_links_in_ancestors(
        Path(pins_dir) if pins_dir is not None else (man_dir / "pins"),
        require_exists=False,
    )
    st_root_abs = _assert_no_links_in_ancestors(Path(stage_root), require_exists=False)

    candidates: list[tuple[Path, str]] = []
    if cfg.publish_file_list_in_git:
        candidates.append((p_dir_path, f"{source_key}.json"))
    candidates.append((st_root_abs, f"{corpus_meta['staged_relpath']}/file_manifest.json"))

    loaded_copies: list[tuple[bytes, dict[str, Any]]] = []
    for base_root, rel_str in candidates:
        if _is_reparse_or_link(base_root) or not base_root.exists():
            continue
        base_resolved = _safe_resolve_root(base_root)
        rel = _validate_relpath(rel_str)
        cur = base_resolved
        missing = False
        for part in rel.parts:
            cur = cur / part
            if not _is_safe_entry(cur):
                raise ValueError(f"Rejected symlink, junction, temp, or forbidden path: {cur.name}")
            if not cur.exists():
                missing = True
                break
        if missing:
            continue
        resolved = _safe_resolve_under(rel_str, base_resolved)
        raw, actual_sha = _read_verified_bytes(
            resolved,
            root=base_resolved,
            expected_sha256=corpus_meta["file_manifest_sha256"] if verify_hashes else None,
        )
        obj = json.loads(raw.decode("utf-8"))
        _assert_no_key_material_in_obj(obj, f"{source_key}.file_manifest")
        # Always validate file paths even when verify_hashes=False.
        for fentry in obj["files"]:
            _validate_relpath(fentry["relpath"])
            _validate_relpath(fentry["id"])
        if verify_hashes:
            recomputed = digest(
                [
                    {"id": f["id"], "relpath": f["relpath"], "sha256": f["sha256"], "bytes": f["bytes"]}
                    for f in obj["files"]
                ]
            )
            if recomputed != corpus_meta["snapshot_sha256"]:
                raise ValueError(f"{source_key}: snapshot_sha256 mismatch")
            if actual_sha != corpus_meta["file_manifest_sha256"]:
                raise ValueError(f"{source_key}: file_manifest_sha256 mismatch")
        loaded_copies.append((raw, obj))
        if not verify_both_copies:
            return obj

    if verify_both_copies:
        expected_copies = 2 if cfg.publish_file_list_in_git else 1
        if len(loaded_copies) != expected_copies:
            raise FileNotFoundError(
                f"{source_key}: expected {expected_copies} file_manifest copies (pin + staged), found {len(loaded_copies)}"
            )
        if len(loaded_copies) == 2 and loaded_copies[0][0] != loaded_copies[1][0]:
            raise ValueError(f"{source_key}: git pin and staged file_manifest.json bytes disagree")
        return loaded_copies[0][1]

    raise FileNotFoundError(
        f"{source_key}: file_manifest.json not found under {p_dir_path} or {st_root_abs}; run `tasks.py stage` first."
    )


def _verify_and_resolve_task_entry(
    source_key: str,
    tentry: dict[str, Any],
    *,
    smoke_tasks_root: Path,
    doc_ids: set[str],
    meta_by_id: dict[str, dict[str, Any]],
    verify_hashes: bool,
    recheck_resolver: bool = False,
) -> tuple[dict[str, Any], tuple[Evidence, ...]]:
    cfg = SOURCE_CONFIGS[source_key]
    tdir_name = tentry.get("task_dir")
    if not isinstance(tdir_name, str) or not _is_safe_name(tdir_name):
        raise ValueError(f"{tentry.get('id')!r}: missing or unsafe task_dir {tdir_name!r}")
    if tentry["id"] != f"{source_key}/{tdir_name}" or tentry.get("corpus_id") != cfg.corpus_id:
        raise ValueError(f"{tentry['id']}: manifest task identity disagrees with source {source_key!r}")
    expected_tj_rel = f"{source_key}/{tdir_name}/task.json"
    if tentry.get("task_json_relpath") != expected_tj_rel:
        raise ValueError(
            f"{tentry['id']}: task_json_relpath {tentry.get('task_json_relpath')!r} disagrees with {expected_tj_rel!r}"
        )
    if bool(tentry.get("external_judge_ok")) != cfg.external_judge_ok:
        raise ValueError(
            f"{tentry['id']}: manifest external_judge_ok={tentry.get('external_judge_ok')} "
            f"disagrees with policy {cfg.external_judge_ok}"
        )
    if verify_hashes and not _is_hex64(tentry.get("task_json_sha256")):
        raise ValueError(f"{tentry['id']}: missing or invalid task_json_sha256")
    tdata, _ = _read_verified_json(
        Path(expected_tj_rel),
        root=smoke_tasks_root,
        expected_sha256=tentry["task_json_sha256"] if verify_hashes else None,
    )
    if tdata.get("task_id") is not None and tdata.get("task_id") != tentry["id"]:
        raise ValueError(
            f"{tentry['id']}: task.json internal task_id {tdata.get('task_id')!r} disagrees with manifest id"
        )
    if not isinstance(tdata.get("instructions"), str) or not tdata["instructions"].strip():
        raise ValueError(f"{tentry['id']}: blank or missing instructions in task.json")
    _assert_no_key_material_in_obj(tdata, f"{tentry['id']}.task_json")
    reqs = list(tdata["metadata"]["requires_documents"])
    # Always reject forbidden task requirements even when verify_hashes=False.
    if any(not _is_safe_requirement(source_key, r) for r in reqs):
        raise ValueError(f"{tentry['id']}: task requires forbidden path")

    if "evidence" in tentry and not recheck_resolver:
        ev_serialized = tentry["evidence"]
        for g in ev_serialized:
            for did in g["ids"]:
                _validate_relpath(did)
        ev_groups = tuple(Evidence(e["label"], tuple(e["ids"]), e["mode"]) for e in ev_serialized)
    else:
        ev_groups = tuple(_resolve_task_evidence(source_key, reqs, doc_ids, meta_by_id, task_id=tentry["id"]))
        ev_serialized = [{"label": g.label, "ids": list(g.ids), "mode": g.mode} for g in ev_groups]
        if "evidence" in tentry and ev_serialized != tentry["evidence"]:
            raise ValueError(f"{tentry['id']}: resolved evidence disagrees with serialized manifest evidence")
    if not ev_groups:
        raise ValueError(f"{tentry['id']}: empty evidence group roster")
    ev_labels = [g.label for g in ev_groups]
    if any(not lbl.strip() for lbl in ev_labels) or len(ev_labels) != len(set(ev_labels)):
        raise ValueError(f"{tentry['id']}: evidence labels must be non-empty and unique")
    if verify_hashes and digest(ev_serialized) != tentry["evidence_sha256"]:
        raise ValueError(f"{tentry['id']}: evidence group SHA-256 mismatch")
    for g in ev_groups:
        if not set(g.ids) <= doc_ids:
            raise ValueError(f"{tentry['id']}: evidence group {g.label!r} references missing document")
    return tdata, ev_groups


def verify_corpus_pin(
    source_key: str,
    *,
    projects_root: Path = DEFAULT_PROJECTS_ROOT,
    animations_root: Path | None = None,
    stage_root: Path = DEFAULT_STAGE_ROOT,
    manifest_path: Path = MANIFEST_PATH,
    pins_dir: Path | None = None,
    check_live_files: bool = True,
    check_staged_cache: bool = True,
    check_gold: bool = True,
) -> dict[str, Any]:
    """Verify every SHA-256 hash and structural invariant for one corpus."""
    proj = _safe_resolve_root(projects_root)
    st_root = _assert_no_links_in_ancestors(Path(stage_root), require_exists=check_staged_cache)
    man_path = _safe_resolve_root(manifest_path)
    manifest = load_manifest(man_path)
    _validate_manifest_structure(manifest)
    if source_key not in manifest["corpora"]:
        raise KeyError(f"Unknown source: {source_key}")
    cmeta = manifest["corpora"][source_key]
    cfg = _assert_corpus_meta_policy(source_key, cmeta)
    paths = _resolve_source_paths(source_key, projects_root=proj, animations_root=animations_root)

    # Verify smoke_v3/ad_hoc/manifest.json hash
    smoke_ad_hoc = _safe_resolve_root(proj / "ant-irys" / "results" / "smoke_v3" / "ad_hoc")
    _read_verified_bytes(
        Path("manifest.json"),
        root=smoke_ad_hoc,
        expected_sha256=manifest["smoke_v3_manifest_sha256"],
    )

    fman = _load_file_manifest(
        source_key,
        cmeta,
        manifest_path=man_path,
        pins_dir=pins_dir,
        stage_root=st_root,
        verify_hashes=True,
        verify_both_copies=check_staged_cache,
    )
    doc_ids = {f["id"] for f in fman["files"]}
    meta_by_id = {f["id"]: f.get("meta", {}) for f in fman["files"]}

    # Verify question bank hash
    qbank_path = paths["question_bank"]
    assert qbank_path is not None
    _read_verified_bytes(qbank_path, expected_sha256=cmeta["question_bank_sha256"])

    # Optionally verify gold_standard.md (gated separately so blind loads never touch gold)
    gold_sections_map: dict[int, str] = {}
    if check_gold and cmeta["gold_standard_sha256"] is not None:
        gpath = paths["gold_standard"]
        assert gpath is not None
        graw, _ = _read_verified_bytes(gpath, expected_sha256=cmeta["gold_standard_sha256"])
        gold_sections_map = _gold_sections_from_bytes(graw)

    # Verify every admitted task.json, freshly resolved evidence, and (when check_gold=True) exemplar section hash
    smoke_tasks_root = _safe_resolve_under("tasks", smoke_ad_hoc)
    source_tasks = [t for t in manifest["tasks"] if t["source"] == source_key]
    if not source_tasks:
        raise ValueError(f"{source_key}: no admitted tasks in manifest")
    resolved_ev_map: dict[str, list[dict[str, Any]]] = {}
    for t in source_tasks:
        _, ev_groups = _verify_and_resolve_task_entry(
            source_key,
            t,
            smoke_tasks_root=smoke_tasks_root,
            doc_ids=doc_ids,
            meta_by_id=meta_by_id,
            verify_hashes=True,
            recheck_resolver=True,
        )
        resolved_ev_map[t["id"]] = [{"label": g.label, "ids": list(g.ids), "mode": g.mode} for g in ev_groups]
        if check_gold and t["gold_exemplar"] is not None:
            sec = t["gold_exemplar"]["section"]
            sec_sha = _sha256_bytes(gold_sections_map[sec].encode("utf-8"))
            if sec_sha != t["gold_exemplar"]["sha256"]:
                raise ValueError(f"{t['id']}: gold_standard section {sec} SHA-256 mismatch")

    live_checked = 0
    if check_live_files:
        croot = _safe_resolve_root(paths["corpus_root"])  # type: ignore[arg-type]
        expected_raw_by_name: dict[str, str] = {}
        for fentry in fman["files"]:
            raw, _ = _read_verified_bytes(Path(fentry["relpath"]), root=croot, expected_sha256=fentry["sha256"])
            if len(raw) != fentry["bytes"]:
                raise ValueError(f"{source_key}/{fentry['id']}: live source size mismatch")
            expected_raw_by_name[fentry["id"]] = fentry["sha256"]
            live_checked += 1
        if source_key in REPO_EVAL_FOLDERS:
            smoke_src_dir = _safe_resolve_under(source_key, smoke_tasks_root)
            for t in source_tasks:
                sd_rel = f"{t['task_dir']}/source_documents"
                task_sd = _safe_resolve_under(sd_rel, smoke_src_dir)
                task_sd_hashes: dict[str, str] = {}
                for p in sorted(task_sd.iterdir(), key=lambda x: x.name):
                    if not _is_safe_entry(p):
                        continue
                    if p.is_dir():
                        raise ValueError(f"{t['id']}: unexpected nested directory in task source_documents/: {p.name}")
                    if p.is_file() and p.suffix.casefold() in {".md", ".txt", ".json"}:
                        _, h = _read_verified_bytes(Path(p.name), root=task_sd)
                        task_sd_hashes[p.name] = h
                if task_sd_hashes != expected_raw_by_name:
                    raise ValueError(f"{t['id']}: live task source_documents differs from pinned snapshot")

    staged_ok = False
    if check_staged_cache:
        _load_documents_staged(source_key, cmeta, fman, stage_root=st_root, verify_hashes=True)
        if not cfg.publish_file_list_in_git:
            expected_te_sha = cmeta.get("task_evidence_sha256")
            if not expected_te_sha:
                raise ValueError(f"{source_key}: missing task_evidence_sha256 pin for private corpus")
            te_obj, _ = _read_verified_json(
                Path(f"{cmeta['staged_relpath']}/task_evidence.json"),
                root=_safe_resolve_root(st_root),
                expected_sha256=expected_te_sha,
            )
            if te_obj != resolved_ev_map:
                raise ValueError(f"{source_key}: staged task_evidence.json disagrees with resolved evidence")
        staged_ok = True

    return {
        "source": source_key,
        "corpus_id": cmeta["corpus_id"],
        "snapshot_sha256": cmeta["snapshot_sha256"],
        "staged_generation": cmeta["staged_generation"],
        "tasks_verified": len(source_tasks),
        "live_files_verified": live_checked,
        "staged_cache_verified": staged_ok,
        "gold_verified": bool(check_gold and cmeta["gold_standard_sha256"] is not None),
        "ok": True,
    }


def verify_all(
    *,
    projects_root: Path = DEFAULT_PROJECTS_ROOT,
    animations_root: Path | None = None,
    stage_root: Path = DEFAULT_STAGE_ROOT,
    manifest_path: Path = MANIFEST_PATH,
    pins_dir: Path | None = None,
    check_live_files: bool = True,
    check_staged_cache: bool = True,
    check_gold: bool = True,
) -> list[dict[str, Any]]:
    manifest = load_manifest(manifest_path)
    declared_sources = [src for src in SOURCES if src in manifest["corpora"]]
    return [
        verify_corpus_pin(
            src,
            projects_root=projects_root,
            animations_root=animations_root,
            stage_root=stage_root,
            manifest_path=manifest_path,
            pins_dir=pins_dir,
            check_live_files=check_live_files,
            check_staged_cache=check_staged_cache,
            check_gold=check_gold,
        )
        for src in declared_sources
    ]


def load_exemplar(
    task_id: str,
    *,
    projects_root: Path = DEFAULT_PROJECTS_ROOT,
    animations_root: Path | None = None,
    manifest_path: Path = MANIFEST_PATH,
    verify_hashes: bool = True,
) -> dict[str, Any] | None:
    """Load the verified non-prescriptive gold_standard.md exemplar bound to ``task_id``, or None."""
    proj = _safe_resolve_root(projects_root)
    manifest = load_manifest(manifest_path)
    tentry = next((t for t in manifest["tasks"] if t["id"] == task_id), None)
    if tentry is None:
        raise KeyError(f"Unknown or excluded task_id: {task_id}")
    ex_meta = tentry.get("gold_exemplar")
    if ex_meta is None:
        return None
    source_key = tentry["source"]
    cmeta = manifest["corpora"][source_key]
    _assert_corpus_meta_policy(source_key, cmeta)
    gpath = _resolve_source_paths(source_key, projects_root=proj, animations_root=animations_root)["gold_standard"]
    assert gpath is not None
    graw, _ = _read_verified_bytes(gpath, expected_sha256=cmeta["gold_standard_sha256"] if verify_hashes else None)
    sec_text = _gold_sections_from_bytes(graw)[ex_meta["section"]]
    sec_sha = _sha256_bytes(sec_text.encode("utf-8"))
    if verify_hashes and sec_sha != ex_meta["sha256"]:
        raise ValueError(f"{task_id}: gold_standard exemplar section SHA-256 mismatch")
    return {
        "mode": "exemplar_only",
        "non_prescriptive": True,
        "usage_rule": rubrics.EXEMPLAR_DISCLAIMER,
        "task_id": task_id,
        "corpus_snapshot_sha256": cmeta["snapshot_sha256"],
        "staged_generation": cmeta["staged_generation"],
        "source": cmeta["gold_standard_relpath"],
        "section": ex_meta["section"],
        "sha256": sec_sha,
        "text": sec_text,
    }


def _load_documents_staged(
    source_key: str,
    cmeta: dict[str, Any],
    fman: dict[str, Any],
    *,
    stage_root: Path,
    verify_hashes: bool,
) -> dict[str, Document]:
    st_root = _safe_resolve_root(stage_root)
    rel_str = f"{cmeta['staged_relpath']}/documents.jsonl"
    raw, _ = _read_verified_bytes(
        Path(rel_str),
        root=st_root,
        expected_sha256=cmeta["staged_documents_sha256"] if verify_hashes else None,
    )
    if verify_hashes and len(raw) != cmeta["staged_documents_bytes"]:
        raise ValueError(f"{source_key}: staged documents.jsonl size mismatch")

    expected_by_id = {f["id"]: f for f in fman["files"]}
    docs: dict[str, Document] = {}
    # Split strictly on LF so embedded Unicode line/paragraph separators (U+2028/U+2029/U+0085)
    # inside JSON string literals never break JSONL framing.
    for line in raw.decode("utf-8").split("\n"):
        if not line:
            continue
        row = json.loads(line)
        did = row["id"]
        _validate_relpath(did)
        _validate_relpath(row["source"])
        _assert_no_key_material_in_obj(row, f"{source_key}/{did}")
        body = row["text"]
        if not body.strip():
            raise ValueError(f"{source_key}/{did}: empty text in staged doc")
        exp = expected_by_id.get(did)
        if exp is None:
            raise ValueError(f"{source_key}/{did}: unexpected staged document outside pin")
        if row["source"] != exp["relpath"] or row["title"] != exp["title"]:
            raise ValueError(f"{source_key}/{did}: staged metadata disagrees with file pin")
        if verify_hashes:
            if row.get("sha256") != exp["sha256"]:
                raise ValueError(f"{source_key}/{did}: staged raw SHA-256 disagrees with file pin")
            actual = _sha256_bytes(body.encode("utf-8"))
            if actual != exp["extracted_text_sha256"] or row.get("extracted_text_sha256") != exp["extracted_text_sha256"]:
                raise ValueError(f"{source_key}/{did}: extracted text SHA-256 mismatch")
        if did in docs:
            raise ValueError(f"{source_key}/{did}: duplicate staged document")
        docs[did] = Document(did, body, row["source"], row["title"])
    if set(docs) != set(expected_by_id):
        raise ValueError(f"{source_key}: staged document roster mismatch")
    return docs


def _load_documents_live(
    source_key: str,
    fman: dict[str, Any],
    *,
    corpus_root: Path,
    stage_root: Path,
    verify_hashes: bool,
) -> dict[str, Document]:
    root = _safe_resolve_root(corpus_root)
    st_root = _assert_stage_root_outside_repo(stage_root)
    ocr_cache_dir = st_root / "_ocr_cache"
    docs: dict[str, Document] = {}
    for fentry in fman["files"]:
        # Verify raw bytes and SHA-256 BEFORE invoking the PDF parser!
        resolved, raw_bytes = _open_regular_bytes(Path(fentry["relpath"]), root=root)
        raw_sha = _sha256_bytes(raw_bytes)
        if verify_hashes and (raw_sha != fentry["sha256"] or len(raw_bytes) != fentry["bytes"]):
            raise ValueError(f"{source_key}/{fentry['id']}: live source SHA-256 mismatch ({resolved.name})")
        res = _extract_from_verified_bytes(
            doc_id=fentry["id"],
            rel_source=fentry["relpath"],
            title=fentry["title"],
            extra_meta=fentry.get("meta", {}),
            raw_bytes=raw_bytes,
            raw_sha=raw_sha,
            suffix=resolved.suffix.casefold(),
        )
        if res["status"] == "needs_ocr":
            if fentry.get("extraction_method") == "pymupdf_text_no_ocr":
                native_body = "\n".join(res["page_texts"])
                if not native_body.strip() or KEY_MATERIAL.search(native_body):
                    raise ValueError(f"{source_key}/{fentry['id']}: invalid native text in no-OCR live load")
                res = {
                    "id": res["id"],
                    "status": "admitted",
                    "relpath": res["relpath"],
                    "title": res["title"],
                    "sha256": res["sha256"],
                    "bytes": res["bytes"],
                    "extracted_text_sha256": _sha256_bytes(native_body.encode("utf-8")),
                    "extracted_chars": len(native_body),
                    "extraction_method": "pymupdf_text_no_ocr",
                    "page_count": res["page_count"],
                    "meta": res.get("meta", {}),
                    "text": native_body,
                }
            else:
                res = _finalize_ocr_row(
                    res,
                    ocr_cache_dir=ocr_cache_dir,
                    stage_root=st_root,
                    workers=1,
                    dpi=OCR_DPI,
                    trusted_text_sha256=fentry["extracted_text_sha256"] if verify_hashes else None,
                )
        if res["status"] != "admitted":
            raise ValueError(f"{source_key}/{fentry['id']}: live extraction failed ({res['status']})")
        if verify_hashes and res["extracted_text_sha256"] != fentry["extracted_text_sha256"]:
            raise ValueError(f"{source_key}/{fentry['id']}: live extracted text SHA-256 mismatch")
        docs[res["id"]] = Document(res["id"], res["text"], res["relpath"], res["title"])
    return docs


def load_corpus(
    source_key: str,
    *,
    subset: str = "all",
    task_ids: Iterable[str] | None = None,
    task_types: Iterable[str] | None = None,
    difficulties: Iterable[str] | None = None,
    source_mode: str = "staged",
    verify_hashes: bool = True,
    verify_live_sources: bool = False,
    include_exemplars: bool = False,
    projects_root: Path = DEFAULT_PROJECTS_ROOT,
    animations_root: Path | None = None,
    stage_root: Path = DEFAULT_STAGE_ROOT,
    manifest_path: Path = MANIFEST_PATH,
    pins_dir: Path | None = None,
    validate: bool = True,
) -> Corpus:
    """Load one pinned Stage-2 corpus and its tasks as an exact ``A/bench/schema.py`` Corpus."""
    if source_key not in SOURCE_CONFIGS:
        raise KeyError(f"Unknown source_key: {source_key!r}; expected one of {SOURCES}")
    if subset not in {"all", "smoke_manifest", "balanced30"}:
        raise ValueError(f"Unknown subset: {subset!r}")
    if source_mode not in {"staged", "live"}:
        raise ValueError(f"Unknown source_mode: {source_mode!r}")

    proj = _safe_resolve_root(projects_root)
    st_root = _assert_no_links_in_ancestors(Path(stage_root), require_exists=source_mode == "staged")
    man_path = _safe_resolve_root(manifest_path)
    manifest = load_manifest(man_path)
    cmeta = manifest["corpora"][source_key]
    cfg = _assert_corpus_meta_policy(source_key, cmeta)
    paths = _resolve_source_paths(source_key, projects_root=proj, animations_root=animations_root)
    fman = _load_file_manifest(
        source_key, cmeta, manifest_path=man_path, pins_dir=pins_dir, stage_root=st_root, verify_hashes=verify_hashes
    )

    if verify_live_sources and source_mode == "staged":
        # Gate gold verification strictly on include_exemplars so blind runs never read gold_standard.md.
        verify_corpus_pin(
            source_key,
            projects_root=proj,
            animations_root=animations_root,
            stage_root=st_root,
            manifest_path=man_path,
            pins_dir=pins_dir,
            check_live_files=True,
            check_staged_cache=True,
            check_gold=include_exemplars,
        )

    if source_mode == "staged":
        documents = _load_documents_staged(
            source_key, cmeta, fman, stage_root=st_root, verify_hashes=verify_hashes
        )
    else:
        documents = _load_documents_live(
            source_key,
            fman,
            corpus_root=paths["corpus_root"],  # type: ignore[arg-type]
            stage_root=st_root,
            verify_hashes=verify_hashes,
        )

    if verify_hashes:
        qbank_path = paths["question_bank"]
        assert qbank_path is not None
        _read_verified_bytes(qbank_path, expected_sha256=cmeta["question_bank_sha256"])

    gold_sections_map: dict[int, str] = {}
    if include_exemplars and cmeta["gold_standard_sha256"] is not None:
        gpath = paths["gold_standard"]
        assert gpath is not None
        graw, _ = _read_verified_bytes(gpath, expected_sha256=cmeta["gold_standard_sha256"] if verify_hashes else None)
        gold_sections_map = _gold_sections_from_bytes(graw)

    allowed_ids = set(task_ids) if task_ids is not None else None
    allowed_types = set(task_types) if task_types is not None else None
    allowed_diffs = set(difficulties) if difficulties is not None else None

    smoke_tasks_root = _safe_resolve_root(proj / "ant-irys" / "results" / "smoke_v3" / "ad_hoc" / "tasks")
    meta_by_id = {f["id"]: f.get("meta", {}) for f in fman["files"]}
    doc_ids = set(documents)

    tasks_out: list[Task] = []
    for tentry in manifest["tasks"]:
        if tentry["source"] != source_key:
            continue
        if subset == "smoke_manifest" and not tentry["in_smoke_manifest"]:
            continue
        if subset == "balanced30" and not tentry["in_balanced30"]:
            continue
        if allowed_ids is not None and tentry["id"] not in allowed_ids:
            continue
        if allowed_types is not None and tentry["type"] not in allowed_types:
            continue
        if allowed_diffs is not None and tentry["difficulty"] not in allowed_diffs:
            continue

        tdata, ev_groups = _verify_and_resolve_task_entry(
            source_key,
            tentry,
            smoke_tasks_root=smoke_tasks_root,
            doc_ids=doc_ids,
            meta_by_id=meta_by_id,
            verify_hashes=verify_hashes,
        )
        question = tdata["instructions"]
        angle = tdata["metadata"].get("cross_domain_angle")

        ex_meta = tentry.get("gold_exemplar")
        rspec = RubricSpec(
            task_type=tentry["type"],
            difficulty=tentry["difficulty"],
            domain_kind=cmeta["domain_kind"],
            cross_domain_angle=angle,
            required_evidence_labels=tuple(g.label for g in ev_groups),
            has_gold_exemplar=ex_meta is not None,
            exemplar_section=ex_meta["section"] if ex_meta is not None else None,
        )
        rubric_text = render_rubric(rspec, include_evidence_labels=True)

        gold_obj: object = None
        if ex_meta is not None:
            if include_exemplars:
                sec_text = gold_sections_map[ex_meta["section"]]
                sec_sha = _sha256_bytes(sec_text.encode("utf-8"))
                if verify_hashes and sec_sha != ex_meta["sha256"]:
                    raise ValueError(f"{tentry['id']}: gold_standard exemplar SHA-256 mismatch")
                gold_obj = {
                    "mode": "exemplar_only",
                    "non_prescriptive": True,
                    "usage_rule": rubrics.EXEMPLAR_DISCLAIMER,
                    "task_id": tentry["id"],
                    "corpus_snapshot_sha256": cmeta["snapshot_sha256"],
                    "staged_generation": cmeta["staged_generation"],
                    "source": cmeta["gold_standard_relpath"],
                    "section": ex_meta["section"],
                    "sha256": sec_sha,
                    "text": sec_text,
                }
            else:
                gold_obj = {
                    "mode": "exemplar_only",
                    "non_prescriptive": True,
                    "loaded": False,
                    "task_id": tentry["id"],
                    "corpus_snapshot_sha256": cmeta["snapshot_sha256"],
                    "staged_generation": cmeta["staged_generation"],
                    "section": ex_meta["section"],
                    "sha256": ex_meta["sha256"],
                }

        tags = [
            f"source:{source_key}",
            f"type:{tentry['type']}",
            f"difficulty:{tentry['difficulty']}",
            f"domain:{cmeta['domain_kind']}",
            f"privacy:{cfg.privacy_class}",
        ]
        if angle:
            tags.append(f"angle:{angle}")
        if tentry["in_smoke_manifest"]:
            tags.append("subset:smoke_manifest")
        if tentry["in_balanced30"]:
            tags.append("subset:balanced30")
        if ex_meta is not None:
            tags.append("has_gold_exemplar")

        tasks_out.append(
            Task(
                id=tentry["id"],
                question=question,
                evidence=ev_groups,
                rubric=rubric_text,
                gold=gold_obj,
                exact=None,
                external_judge_ok=cfg.external_judge_ok,
                tags=tuple(tags),
            )
        )

    corpus = Corpus(cfg.corpus_id, documents, tasks_out)
    if validate and tasks_out:
        corpus.validate()
    return corpus


def iter_corpora(sources: Iterable[str] = SOURCES, **kwargs: Any) -> Iterator[Corpus]:
    """Yield pinned Stage-2 ``Corpus`` objects (matching ``A/bench/loaders.py`` style)."""
    for source_key in sources:
        yield load_corpus(source_key, **kwargs)


def load_all(sources: Iterable[str] = SOURCES, **kwargs: Any) -> dict[str, Corpus]:
    """Load all requested Stage-2 corpora keyed by source name."""
    return {source_key: load_corpus(source_key, **kwargs) for source_key in sources}


def load_task(task_id: str, **kwargs: Any) -> tuple[Corpus, Task]:
    """Load the pinned corpus containing ``task_id`` and return ``(corpus, task)``."""
    source_key = task_id.split("/", 1)[0]
    corpus = load_corpus(source_key, task_ids=[task_id], **kwargs)
    if len(corpus.tasks) != 1:
        raise KeyError(f"Task not found or excluded: {task_id!r}")
    return corpus, corpus.tasks[0]


def iter_units(corpus: Corpus, *, turn: bool = False) -> Iterator[Unit]:
    """Stream deterministic ``schema.Unit`` spans over all documents in ``corpus``."""
    for doc_id in sorted(corpus.documents):
        yield from evidence_units(corpus.documents[doc_id], turn=turn)


def _source_key_from_corpus_id(corpus_id: str) -> str:
    if corpus_id.startswith("irys/"):
        key = corpus_id.split("/", 1)[1]
        if key in SOURCE_CONFIGS:
            return key
    raise ValueError(f"Unrecognized Stage-2 corpus_id: {corpus_id!r}")


def _verify_corpus_tasks_provenance(
    corpus: Corpus, *, external_transport: bool
) -> tuple[str, SourceConfig]:
    source_key = _source_key_from_corpus_id(corpus.id)
    cfg = SOURCE_CONFIGS[source_key]
    assert_transport_allowed(source_key, external_transport=external_transport)
    for t in corpus.tasks:
        if not t.id.startswith(f"{source_key}/"):
            raise ValueError(f"Task {t.id!r} does not belong to corpus {corpus.id!r}")
        for tag in t.tags:
            if tag.startswith("source:") and tag != f"source:{source_key}":
                raise ValueError(f"Task {t.id!r} source tag {tag!r} disagrees with corpus {corpus.id!r}")
            if tag.startswith("privacy:") and tag != f"privacy:{cfg.privacy_class}":
                raise ValueError(f"Task {t.id!r} privacy tag {tag!r} disagrees with policy {cfg.privacy_class!r}")
        if bool(t.external_judge_ok) != cfg.external_judge_ok:
            raise ValueError(
                f"Task {t.id!r} external_judge_ok={t.external_judge_ok} disagrees with policy {cfg.external_judge_ok}"
            )
        if external_transport and not t.external_judge_ok:
            raise PermissionError(f"External transport refused for task {t.id!r}")
    return source_key, cfg


def build_independent_packet(
    corpus: Corpus,
    task: Task,
    *,
    max_excerpt_chars: int = 1200,
    max_docs_per_need: int = 2,
    total_packet_chars: int = 12_000,
    unresolved_needs: Iterable[str] = (),
) -> list[dict[str, Any]]:
    """Build an independent judge evidence packet with reopened source excerpts and unresolved markers.

    Each entry corresponds to one evidence need in ``task.evidence``:
    - If ``need`` is listed in ``unresolved_needs``, OR (for ``mode='all'``) ANY required document
      in ``group.ids`` is missing from ``corpus``, OR (for ``mode='any'``) NO document in
      ``group.ids`` is present, emits an explicit ``{"need": ..., "unresolved": ...}`` marker so
      abstention rules apply cleanly.
    - Otherwise reopens verified excerpts from ``corpus.documents`` bounded by ``total_packet_chars``
      so multi-group tasks stay comfortably inside Hydrogen's Windows command budget.
    """
    unresolved_set = set(unresolved_needs)
    n_groups = max(1, len(task.evidence))
    per_group_cap = min(max_excerpt_chars, max(160, total_packet_chars // n_groups))
    packet: list[dict[str, Any]] = []
    for group in task.evidence:
        if group.label in unresolved_set:
            packet.append(
                {
                    "need": group.label,
                    "unresolved": group.label,
                    "mode": group.mode,
                    "document_ids": [],
                    "excerpts": [],
                }
            )
            continue
        present_ids = [did for did in group.ids if did in corpus.documents]
        missing_ids = [did for did in group.ids if did not in corpus.documents]
        group_incomplete = (group.mode == "all" and bool(missing_ids)) or (not present_ids)
        # Never silently drop required documents in an 'all' group; for 'any' groups expose omissions explicitly.
        selected_ids = present_ids if group.mode == "all" else present_ids[:max_docs_per_need]
        omitted_ids = [] if group.mode == "all" else present_ids[max_docs_per_need:]
        per_doc_cap = max(80, per_group_cap // max(1, len(selected_ids)))
        excerpts: list[dict[str, Any]] = []
        for did in selected_ids:
            doc = corpus.documents[did]
            snippet = doc.text[:per_doc_cap]
            excerpts.append(
                {
                    "document_id": doc.id,
                    "source": doc.source,
                    "title": doc.title,
                    "text_sha256": _sha256_bytes(doc.text.encode("utf-8")),
                    "excerpt": snippet,
                    "truncated": len(doc.text) > per_doc_cap,
                }
            )
        entry_dict: dict[str, Any] = {
            "need": group.label,
            "mode": group.mode,
            "document_ids": present_ids,
            "excerpts": excerpts,
        }
        if omitted_ids:
            entry_dict["omitted_document_ids"] = omitted_ids
        if group_incomplete:
            entry_dict["unresolved"] = group.label
            entry_dict["missing_document_ids"] = missing_ids
        packet.append(entry_dict)
    return packet


def to_e2e_agent_spec(corpus: Corpus, *, external_transport: bool = False) -> dict[str, Any]:
    """Export blind writer-facing inputs ONLY (no rubrics, curator evidence groups, or exemplars).

    Enforces ``SOURCE_CONFIGS`` and per-task ``external_judge_ok`` transport privacy and
    screens all exported metadata and task instructions for ``KEY_MATERIAL``.
    """
    source_key, cfg = _verify_corpus_tasks_provenance(corpus, external_transport=external_transport)
    spec = {
        "corpus_id": corpus.id,
        "source_key": source_key,
        "privacy_class": cfg.privacy_class,
        "external_transport_allowed": cfg.external_judge_ok,
        "document_count": len(corpus.documents),
        "documents": [
            {
                "id": doc.id,
                "source": doc.source,
                "title": doc.title,
                "chars": len(doc.text),
                "text_sha256": _sha256_bytes(doc.text.encode("utf-8")),
            }
            for doc in (corpus.documents[k] for k in sorted(corpus.documents))
        ],
        "tasks": [
            {
                "id": t.id,
                "question": t.question,
            }
            for t in corpus.tasks
        ],
    }
    _assert_no_key_material_in_obj(spec, f"{source_key}.agent_spec")
    return spec


def to_e2e_grader_spec(
    corpus: Corpus,
    *,
    corpus_snapshot_sha256: str | None = None,
    manifest_path: Path | None = None,
    external_transport: bool = False,
    include_reopened_excerpts: bool = True,
    max_excerpt_chars: int = 1200,
) -> dict[str, Any]:
    """Export grader-only task specifications (rubrics, evidence packets, optional verified exemplars).

    Enforces ``SOURCE_CONFIGS`` and per-task ``external_judge_ok`` transport privacy before
    returning any payload destined for an external judge transport. Always verifies
    ``corpus_snapshot_sha256``, ``staged_generation``, and every attached exemplar's section
    and SHA-256 against the pinned manifest, and screens all exported fields for ``KEY_MATERIAL``.
    """
    source_key, cfg = _verify_corpus_tasks_provenance(corpus, external_transport=external_transport)
    man = load_manifest(manifest_path if manifest_path is not None else MANIFEST_PATH)
    cmeta = man["corpora"][source_key]
    _assert_corpus_meta_policy(source_key, cmeta)
    pinned_snap = cmeta["snapshot_sha256"]
    pinned_gen = cmeta["staged_generation"]
    if corpus_snapshot_sha256 is not None and corpus_snapshot_sha256 != pinned_snap:
        raise ValueError(
            f"{source_key}: caller corpus_snapshot_sha256 {corpus_snapshot_sha256[:12]} "
            f"disagrees with manifest pin {pinned_snap[:12]}"
        )
    corpus_snapshot_sha256 = pinned_snap
    manifest_tasks_by_id = {t["id"]: t for t in man["tasks"] if t["source"] == source_key}

    tasks_spec = []
    for t in corpus.tasks:
        tentry = manifest_tasks_by_id.get(t.id)
        if tentry is None:
            raise ValueError(f"{t.id}: task not found in pinned manifest for {source_key!r}")
        if include_reopened_excerpts:
            packet = build_independent_packet(corpus, t, max_excerpt_chars=max_excerpt_chars)
        else:
            packet = [
                {
                    "need": e.label,
                    "mode": e.mode,
                    "document_ids": list(e.ids),
                }
                for e in t.evidence
            ]
        exemplar: dict[str, Any] | None = None
        if isinstance(t.gold, dict) and t.gold.get("mode") == "exemplar_only":
            pinned_ex = tentry.get("gold_exemplar")
            if pinned_ex is None:
                raise ValueError(f"{t.id}: unexpected exemplar attached to task with no pinned gold_exemplar")
            if t.gold.get("task_id") != t.id:
                raise ValueError(f"{t.id}: exemplar task_id mismatch")
            if t.gold.get("corpus_snapshot_sha256") != corpus_snapshot_sha256:
                raise ValueError(
                    f"{t.id}: exemplar corpus_snapshot_sha256 disagrees with grader spec snapshot"
                )
            if t.gold.get("staged_generation") != pinned_gen:
                raise ValueError(
                    f"{t.id}: exemplar staged_generation disagrees with pinned manifest generation"
                )
            if t.gold.get("section") != pinned_ex["section"] or t.gold.get("sha256") != pinned_ex["sha256"]:
                raise ValueError(f"{t.id}: exemplar section or SHA-256 disagrees with pinned manifest")
            if isinstance(t.gold.get("text"), str):
                actual_ex_sha = _sha256_bytes(t.gold["text"].encode("utf-8"))
                if actual_ex_sha != pinned_ex["sha256"]:
                    raise ValueError(f"{t.id}: exemplar text SHA-256 mismatch against manifest pin")
                exemplar = t.gold
        tasks_spec.append(
            {
                "id": t.id,
                "corpus_snapshot_sha256": corpus_snapshot_sha256,
                "staged_generation": pinned_gen,
                "question": t.question,
                "rubric": t.rubric,
                "judge_model_default": HYDROGEN_MODEL,
                "external_judge_ok": cfg.external_judge_ok,
                "packet": packet,
                "exemplar": exemplar,
            }
        )
    spec = {
        "corpus_id": corpus.id,
        "source_key": source_key,
        "corpus_snapshot_sha256": corpus_snapshot_sha256,
        "staged_generation": pinned_gen,
        "privacy_class": cfg.privacy_class,
        "external_judge_ok": cfg.external_judge_ok,
        "judge_model_default": HYDROGEN_MODEL,
        "tasks": tasks_spec,
    }
    _assert_no_key_material_in_obj(spec, f"{source_key}.grader_spec")
    return spec


def _cli() -> int:
    parser = argparse.ArgumentParser(description="E2E Stage-2 ant-irys task set tool.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_stage = sub.add_parser("stage", help="Extract, verify, hash, and stage all corpora.")
    p_stage.add_argument("--workers", type=int, default=4)
    p_stage.add_argument("--sources", nargs="+", default=list(SOURCES))
    p_stage.add_argument("--no-ocr-cache", action="store_true", help="Force fresh RapidOCR even when prior pins match.")

    p_verify = sub.add_parser("verify", help="Verify all pinned SHA-256 hashes.")
    p_verify.add_argument("--no-live", action="store_true", help="Skip re-hashing raw source files.")
    p_verify.add_argument("--no-staged", action="store_true", help="Skip checking staged JSONL caches.")
    p_verify.add_argument("--no-gold", action="store_true", help="Skip verifying gold_standard.md files.")

    sub.add_parser("summary", help="Print manifest summary.")

    args = parser.parse_args()
    if args.cmd == "stage":
        stage_all(workers=args.workers, sources=args.sources, use_ocr_cache=not args.no_ocr_cache)
        return 0
    if args.cmd == "verify":
        reports = verify_all(
            check_live_files=not args.no_live,
            check_staged_cache=not args.no_staged,
            check_gold=not args.no_gold,
        )
        print(json.dumps(reports, indent=2))
        return 0
    if args.cmd == "summary":
        manifest = load_manifest()
        print(json.dumps(manifest["counts"], indent=2))
        for src, cmeta in manifest["corpora"].items():
            print(
                f"  {src:14s} docs={cmeta['doc_count']:4d} (ocr={cmeta['ocr_doc_count']}) "
                f"src_MB={cmeta['total_source_bytes']/1e6:6.1f} "
                f"chars={cmeta['total_extracted_chars']/1e6:6.2f}M "
                f"tasks={cmeta['admitted_task_count']:2d} "
                f"snap={cmeta['snapshot_sha256'][:12]}"
            )
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(_cli())
