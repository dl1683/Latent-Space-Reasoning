"""DolphinBench end-to-end task adapter, app sandbox, and official checker bridge.

Provides a clean, self-contained Python interface under
``experiments/atlas_lane/tasks/dolphin/`` that E2E-0 (or any atlas/flat-search
harness) can import without modifying DolphinBench, ``A/e2e0/``, ``A/reader/``,
or ``A/design/DESIGN.md``.

Source benchmark:
    DolphinBench (Apache License 2.0), local checkout at
    ``C:/Users/devan/Projects/benchmarks/dolphinbench`` (600 tool-using tests
    across 3 personas, ~500k tokens of dated history per persona).

Split discipline:
    - Development split (``split="dev"``, default): ``morgan`` (200 tests,
      3,400 sessions) and ``riley`` (200 tests, 5,128 sessions) = 400 dev tests.
    - Held-out evaluation split (``split="heldout"``): ``alex`` (200 tests,
      5,011 sessions). Refused by default unless ``allow_heldout=True`` is
      explicitly passed for frozen final evaluation.

CLI:
    python tasks.py verify [--persona morgan riley]
    python tasks.py stats  [--persona morgan riley]
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
import copy
from hashlib import sha256
import inspect
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
import types
from typing import Any, Callable, Iterable, Literal, Union, get_args, get_origin, get_type_hints

import yaml

HERE = Path(__file__).resolve().parent
ATLAS_ROOT = HERE.parents[1]
BENCH_DIR = ATLAS_ROOT / "bench"

DEFAULT_ROOT = Path(
    os.environ.get("DOLPHINBENCH_ROOT", "C:/Users/devan/Projects/benchmarks/dolphinbench")
)
DATA_DIR = Path("C:/Users/devan/lsr_atlas_data/tasks/dolphin")
ENC_FULL_ROOT = Path("C:/Users/devan/lsr_atlas_data/enc_full")
ENC_LEGACY_ROOT = Path("C:/Users/devan/lsr_atlas_data/enc")

DEV_PERSONAS: tuple[str, ...] = ("morgan", "riley")
HELDOUT_PERSONAS: tuple[str, ...] = ("alex",)
ALL_PERSONAS: tuple[str, ...] = ("morgan", "riley", "alex")
LICENSE_SPDX = "Apache-2.0"

# Official DolphinBench Azure judge identity (from harness/runner.py).
OFFICIAL_JUDGE_SETTINGS = {"model": "gpt-5.6-sol", "reasoning_effort": "medium"}

_SANDBOX_BUILD_LOCK = threading.Lock()
_DOLPHIN_IMPORT_LOCK = threading.Lock()


def _load_bench_module(name: str):
    target = (BENCH_DIR / f"{name}.py").resolve()
    existing = sys.modules.get(name)
    if existing is not None and getattr(existing, "__file__", None):
        if Path(existing.__file__).resolve() == target:
            return existing
    if str(BENCH_DIR) not in sys.path:
        sys.path.insert(0, str(BENCH_DIR))
    return __import__(name)


_schema = _load_bench_module("schema")
_lexical = _load_bench_module("lexical")

# Re-export exact A/bench/schema.py types and safety guards.
Corpus = _schema.Corpus
Document = _schema.Document
Evidence = _schema.Evidence
Task = _schema.Task
Unit = _schema.Unit
FORBIDDEN = _schema.FORBIDDEN
KEY_MATERIAL = _schema.KEY_MATERIAL
PRIVATE_NAMES = _schema.PRIVATE_NAMES
allowed = _schema.allowed
checked = _schema.checked
digest = _schema.digest
evidence_units = _schema.evidence_units
words = _lexical.words
TOKEN = _lexical.TOKEN


def _ensure_dolphin_importable(root: Path = DEFAULT_ROOT) -> Path:
    resolved = checked(Path(root))
    text = str(resolved)
    with _DOLPHIN_IMPORT_LOCK:
        if text not in sys.path:
            sys.path.insert(0, text)
    return resolved


def _ensure_fastmcp_shim() -> None:
    """Allow importing mock_mcp.repair_server on mcp>=2.x or minimal installs.

    DolphinBench's mock_mcp/repair_server.py imports ``FastMCP`` from
    ``mcp.server.fastmcp``, which was removed in ``mcp`` 2.x. All seven
    ``mock_mcp/repair_*.py`` tool modules are pure Python with no MCP runtime
    dependency; ``AppSandbox`` replaces ``repair_server.FastMCP`` with a local
    tool collector during ``build_server`` without modifying DolphinBench.
    """
    try:
        import mcp.server.fastmcp  # noqa: F401
        return
    except ModuleNotFoundError as exc:
        if exc.name not in {"mcp", "mcp.server", "mcp.server.fastmcp"}:
            raise
    if "mcp" not in sys.modules:
        mcp_pkg = types.ModuleType("mcp")
        mcp_pkg.__path__ = []  # type: ignore[attr-defined]
        sys.modules["mcp"] = mcp_pkg
    if "mcp.server" not in sys.modules:
        srv_pkg = types.ModuleType("mcp.server")
        srv_pkg.__path__ = []  # type: ignore[attr-defined]
        sys.modules["mcp.server"] = srv_pkg
    if "mcp.server.fastmcp" not in sys.modules:
        shim = types.ModuleType("mcp.server.fastmcp")

        class _FastMCPPlaceholder:
            def __init__(self, name: str = "dolphinbench-apps"):
                self.name = name
                self.tools: dict[str, Callable[..., Any]] = {}

            def add_tool(self, fn: Callable[..., Any], name: str | None = None) -> None:
                self.tools[name or fn.__name__] = fn

            def tool(self, *args: Any, **kwargs: Any):
                def decorator(fn: Callable[..., Any]):
                    self.add_tool(fn, name=kwargs.get("name"))
                    return fn

                return decorator

        shim.FastMCP = _FastMCPPlaceholder  # type: ignore[attr-defined]
        sys.modules["mcp.server.fastmcp"] = shim


# ---------------------------------------------------------------------------
# Split enforcement & manifest verification
# ---------------------------------------------------------------------------


def resolve_personas(
    personas: str | Iterable[str] | None = None,
    *,
    split: str = "dev",
    allow_heldout: bool = False,
) -> tuple[str, ...]:
    """Resolve requested personas while enforcing the Alex held-out barrier."""
    if personas is not None:
        raw = (personas,) if isinstance(personas, str) else tuple(personas)
        if not raw:
            raise ValueError("personas must not be empty")
        normalized = tuple(dict.fromkeys(p.strip().casefold() for p in raw))
        unknown = [p for p in normalized if p not in ALL_PERSONAS]
        if unknown:
            raise ValueError(f"Unknown DolphinBench persona(s): {unknown}")
    else:
        split_norm = split.strip().casefold()
        if split_norm == "dev":
            normalized = DEV_PERSONAS
        elif split_norm == "heldout":
            normalized = HELDOUT_PERSONAS
        elif split_norm == "all":
            normalized = ALL_PERSONAS
        else:
            raise ValueError(f"Unknown split {split!r}; expected 'dev', 'heldout', or 'all'")

    if any(p in HELDOUT_PERSONAS for p in normalized) and not allow_heldout:
        raise PermissionError(
            "Persona 'alex' is reserved for held-out evaluation. "
            "Use split='dev' (morgan, riley) for development, or pass "
            "allow_heldout=True explicitly for a frozen final evaluation."
        )
    return normalized


def verify_license(root: Path = DEFAULT_ROOT) -> dict[str, Any]:
    """Verify DolphinBench's Apache-2.0 LICENSE file and check for NOTICE."""
    root = checked(Path(root))
    lic_path = checked(root / "LICENSE", root)
    raw = lic_path.read_bytes()
    text = raw.decode("utf-8")
    is_apache_2 = "Apache License" in text and "Version 2.0, January 2004" in text
    if not is_apache_2:
        raise ValueError(f"Unexpected license content in {lic_path}")
    notice_files = [
        p.relative_to(root).as_posix()
        for p in sorted(root.iterdir())
        if p.is_file() and p.name.upper().startswith("NOTICE")
    ]
    return {
        "spdx": LICENSE_SPDX,
        "license_path": str(lic_path),
        "license_sha256_lf": sha256(raw.replace(b"\r\n", b"\n")).hexdigest(),
        "notice_files": notice_files,
        "commercial_use_permitted": True,
    }


def _authenticated_bytes(
    path: Path,
    root: Path,
    manifest_files: dict[str, str],
    crlf_counter: list[int],
) -> bytes:
    resolved = checked(path, root)
    rel = resolved.relative_to(root.resolve()).as_posix()
    expected = manifest_files.get(rel)
    if expected is None:
        raise ValueError(f"Released file unlisted in manifest.json: {rel}")
    raw = resolved.read_bytes()
    if sha256(raw).hexdigest() == expected:
        return raw
    lf = raw.replace(b"\r\n", b"\n")
    if sha256(lf).hexdigest() == expected:
        crlf_counter[0] += 1
        return lf
    raise ValueError(f"Released file SHA-256 mismatch: {rel}")


def verify_manifest(
    root: Path = DEFAULT_ROOT,
    personas: str | Iterable[str] | None = None,
    *,
    split: str = "dev",
    allow_heldout: bool = False,
) -> dict[str, Any]:
    """Verify DolphinBench manifest.json hashes for the selected personas.

    Checks exact raw SHA-256 first; on Windows git checkouts with autocrlf,
    accepts exact LF-normalized SHA-256 and reports the count transparently.
    Never touches held-out persona files unless ``allow_heldout=True``.
    """
    root = checked(Path(root))
    selected = resolve_personas(personas, split=split, allow_heldout=allow_heldout)
    manifest_path = checked(root / "manifest.json", root)
    manifest_raw = manifest_path.read_bytes()
    manifest = json.loads(manifest_raw.decode("utf-8"))
    if manifest.get("format") != "single_message_release":
        raise ValueError(f"Unexpected DolphinBench manifest format: {manifest.get('format')!r}")

    files_map: dict[str, str] = manifest["files"]
    checked_count = 0
    crlf_counter = [0]
    per_persona: dict[str, dict[str, Any]] = {}

    for persona in selected:
        persona_files: list[str] = [
            f"registry/personas/{persona}/life_sim.yaml",
            f"registry/personas/{persona}/facts.yaml",
            f"mock_mcp/runtime/{persona}.json",
            *(f"tests/{persona}/{i:03d}.yaml" for i in range(1, 201)),
        ]
        state_rel = f"tests/{persona}/state.json"
        if state_rel in files_map:
            persona_files.append(state_rel)

        before_crlf = crlf_counter[0]
        for rel in persona_files:
            _authenticated_bytes(root / rel, root, files_map, crlf_counter)
            checked_count += 1
        per_persona[persona] = {
            "files_verified": len(persona_files),
            "crlf_normalized_files": crlf_counter[0] - before_crlf,
            "release_sha256": manifest["sources"][persona]["release_sha256"],
            "sessions": manifest["sources"][persona]["sessions"],
            "tests": manifest["sources"][persona]["tests"],
            "user_message_tokens": manifest["sources"][persona]["user_message_tokens"],
        }

    return {
        "root": str(root),
        "format": manifest["format"],
        "manifest_sha256_lf": sha256(manifest_raw.replace(b"\r\n", b"\n")).hexdigest(),
        "personas_verified": list(selected),
        "total_files_verified": checked_count,
        "crlf_normalized_files": crlf_counter[0],
        "license": verify_license(root),
        "per_persona": per_persona,
    }


# ---------------------------------------------------------------------------
# Data models (strict separation between agent-visible & evaluator-only fields)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FactRecord:
    id: int
    statement: str
    source_session_ids: tuple[str, ...]
    related_history_session_ids: tuple[str, ...] = ()
    applies_when: str | None = None


@dataclass(frozen=True)
class SessionRecord:
    id: str
    narrative_date: str
    text: str
    source: str
    sha256: str
    unit_sha256: str
    byte_length: int


@dataclass(frozen=True)
class DolphinTask:
    """One DolphinBench test task with explicit agent/evaluator boundary.

    Call ``task.agent_request()`` when constructing model inputs; it excludes
    ``load_bearing_facts``, ``facts``, ``source_session_ids``,
    ``expected_tool_calls``, ``grade``, ``mock_state``, and ``workspace``.
    """

    id: str
    persona: str
    split: str
    test_id: str
    narrative_anchor_date: str
    prompt: str
    active_tools: tuple[str, ...]
    # Evaluator-only fields below — never pass to the agent directly.
    load_bearing_facts: tuple[int, ...]
    facts: tuple[FactRecord, ...]
    source_session_ids: tuple[str, ...]
    expected_tool_calls: tuple[str, ...]
    grade: dict[str, Any]
    mock_state: dict[str, Any] | None
    workspace: dict[str, Any]
    manifest: dict[str, Any]
    spec_sha256: str
    is_mechanical_only: bool
    assertion_types: tuple[str, ...]
    semantic_judge_version: int
    zero_overlap_session_ids: tuple[str, ...]
    shared_word_session_ids: tuple[str, ...]

    @property
    def dated_prompt(self) -> str:
        return f"[{self.narrative_anchor_date}] {self.prompt}"

    def agent_request(self) -> dict[str, Any]:
        """Return ONLY the fields legally visible to the agent."""
        return {
            "task_id": self.id,
            "persona": self.persona,
            "test_id": self.test_id,
            "narrative_anchor_date": self.narrative_anchor_date,
            "prompt": self.prompt,
            "dated_prompt": self.dated_prompt,
        }


@dataclass
class DolphinPersona:
    """Whole-history corpus and task suite for one DolphinBench persona."""

    persona: str
    split: str
    root: Path
    sessions: dict[str, SessionRecord]
    session_order: tuple[str, ...]
    facts: dict[int, FactRecord]
    tasks: list[DolphinTask]
    release_sha256: str
    user_message_tokens: int
    manifest_verification: dict[str, Any]
    baseline_state_path: Path

    def get_task(self, test_id: str | int) -> DolphinTask:
        raw = str(test_id).strip()
        if "/" in raw:
            p, tid = raw.split("/", 1)
            if p.casefold() != self.persona:
                raise KeyError(f"Task {test_id!r} does not belong to persona {self.persona!r}")
            raw = tid
        key = raw.zfill(3)
        for task in self.tasks:
            if task.test_id == key:
                return task
        raise KeyError(f"Task {self.persona}/{key} not found")

    def open_sandbox(self, task: DolphinTask | str | int) -> "AppSandbox":
        resolved = self.get_task(task) if not isinstance(task, DolphinTask) else task
        if resolved.persona != self.persona:
            raise ValueError(f"Task {resolved.id} does not belong to persona {self.persona}")
        return AppSandbox(
            task=resolved,
            dolphin_root=self.root,
            baseline_state_path=self.baseline_state_path,
        )

    def to_bench_corpus(self) -> Corpus:
        """Convert to a validated ``experiments/atlas_lane/bench/schema.py`` Corpus."""
        docs: dict[str, Document] = {}
        for sid in self.session_order:
            s = self.sessions[sid]
            docs[sid] = Document(
                id=sid,
                text=s.text,
                source=s.source,
                title=s.narrative_date,
                turn_spans=((0, len(s.text)),),
            )
        bench_tasks: list[Task] = []
        for t in self.tasks:
            groups = tuple(
                Evidence(f"fact {f.id}", f.source_session_ids, mode="all")
                for f in t.facts
            )
            assertions = t.grade.get("config", {}).get("assertions", [])
            criteria = [a["criterion"] for a in assertions if a.get("criterion")]
            rubric = (
                "Official DolphinBench tool_trace task graded by mechanical assertions "
                "plus semantic field_llm_judge checks.\n"
                + "\n".join(criteria + [f.statement for f in t.facts])
            )
            bench_tasks.append(
                Task(
                    id=t.id,
                    question=t.prompt,
                    evidence=groups,
                    rubric=rubric,
                    gold={
                        "load_bearing_facts": list(t.load_bearing_facts),
                        "source_session_ids": list(t.source_session_ids),
                        "expected_tool_calls": list(t.expected_tool_calls),
                    },
                    external_judge_ok=True,
                    tags=tuple(
                        [
                            t.split,
                            "mechanical_only" if t.is_mechanical_only else "with_llm_judge",
                            *t.expected_tool_calls,
                        ]
                    ),
                )
            )
        corpus = Corpus(f"dolphin/{self.persona}", docs, bench_tasks)
        corpus.validate()
        return corpus


# ---------------------------------------------------------------------------
# Simulated App Sandbox (backed directly by DolphinBench mock_mcp/repair_server)
# ---------------------------------------------------------------------------


def _python_type_to_json_schema(annotation: Any) -> dict[str, Any]:
    """Convert Python type annotations on DolphinBench repair tools to JSON Schema."""
    if annotation is inspect._empty or annotation is Any:
        return {}
    if annotation is str:
        return {"type": "string"}
    if annotation is int:
        return {"type": "integer"}
    if annotation is float:
        return {"type": "number"}
    if annotation is bool:
        return {"type": "boolean"}
    if annotation is type(None):
        return {"type": "null"}

    origin = get_origin(annotation)
    args = get_args(annotation)

    if origin is Literal:
        values = list(args)
        types_present = {type(v) for v in values}
        schema: dict[str, Any] = {"enum": values}
        if types_present == {str}:
            schema["type"] = "string"
        elif types_present == {int}:
            schema["type"] = "integer"
        return schema

    if origin in (list, tuple, set, frozenset):
        item_schema = _python_type_to_json_schema(args[0]) if args else {}
        return {"type": "array", "items": item_schema}

    if origin is dict:
        val_schema = _python_type_to_json_schema(args[1]) if len(args) > 1 else {}
        out: dict[str, Any] = {"type": "object"}
        if val_schema:
            out["additionalProperties"] = val_schema
        return out

    if origin in (Union, types.UnionType):
        non_none = [a for a in args if a is not type(None)]
        nullable = len(non_none) < len(args)
        if len(non_none) == 1:
            base = _python_type_to_json_schema(non_none[0])
            if nullable and "type" in base and isinstance(base["type"], str):
                return {**base, "type": [base["type"], "null"]}
            if nullable:
                return {"anyOf": [base, {"type": "null"}]}
            return base
        variants = [_python_type_to_json_schema(a) for a in non_none]
        if nullable:
            variants.append({"type": "null"})
        return {"anyOf": variants}

    return {}


def _callable_tool_schema(name: str, fn: Callable[..., Any]) -> dict[str, Any]:
    sig = inspect.signature(fn)
    try:
        hints = get_type_hints(fn)
    except Exception:
        hints = {}
    properties: dict[str, Any] = {}
    required: list[str] = []
    for pname, param in sig.parameters.items():
        ann = hints.get(pname, param.annotation)
        pschema = _python_type_to_json_schema(ann)
        if param.default is inspect._empty:
            required.append(pname)
        else:
            if param.default is not None or "null" not in str(pschema):
                pschema = {**pschema, "default": param.default}
        properties[pname] = pschema
    return {
        "name": name,
        "description": inspect.getdoc(fn) or "",
        "parameters": {
            "type": "object",
            "properties": properties,
            "required": required,
            "additionalProperties": False,
        },
    }


class _SandboxBackend:
    """In-memory backend implementing the exact 6-member contract of repair_*.py."""

    def __init__(
        self,
        *,
        manifest_tools: Iterable[str],
        active_tools: Iterable[str],
        initial_state: dict[str, Any],
        narrative_now_iso: str,
    ):
        self._MANIFEST_TOOLS: set[str] = set(manifest_tools)
        self._ACTIVE_TOOLS: set[str] | None = set(active_tools)
        self._state: dict[str, Any] = copy.deepcopy(initial_state)
        self._narrative_now_iso = narrative_now_iso
        self.app_calls: list[dict[str, Any]] = []

    def _load_state(self) -> dict[str, Any]:
        return copy.deepcopy(self._state)

    def _save_state(self, state: dict[str, Any]) -> None:
        self._state = copy.deepcopy(state)

    def _now_iso(self) -> str:
        return self._narrative_now_iso

    def _log_call(self, tool: str, args: dict[str, Any], result: Any) -> None:
        self.app_calls.append(
            {
                "tool": tool,
                "args": copy.deepcopy(args),
                "result": copy.deepcopy(result),
            }
        )


class _ToolCollector:
    """Drop-in FastMCP collector capturing DolphinBench's registered tool callables."""

    def __init__(self, name: str = "dolphinbench-apps"):
        self.name = name
        self.tools: dict[str, Callable[..., Any]] = {}

    def add_tool(self, fn: Callable[..., Any], name: str | None = None) -> None:
        self.tools[name or fn.__name__] = fn


class AppSandbox:
    """Isolated per-test DolphinBench simulated app runtime.

    Wraps DolphinBench's official ``mock_mcp/repair_server.py:build_server``
    in-process so each test gets:
      - an isolated deep copy of its ``mock_state`` (or persona baseline);
      - the exact ``active_tools`` plus DolphinBench's auto-registered lookup tools;
      - deterministic narrative clock anchored to ``task.narrative_anchor_date``;
      - exact call log in the shape required by ``graders.mechanical.grade_tool_trace``.
    """

    def __init__(
        self,
        task: DolphinTask,
        *,
        dolphin_root: Path = DEFAULT_ROOT,
        baseline_state_path: Path | None = None,
    ):
        self.task = task
        self.dolphin_root = _ensure_dolphin_importable(dolphin_root)
        _ensure_fastmcp_shim()

        if task.mock_state is not None:
            initial_state = copy.deepcopy(task.mock_state)
        else:
            bpath = baseline_state_path or (
                self.dolphin_root / "mock_mcp" / "state" / f"{task.persona}_baseline.json"
            )
            initial_state = json.loads(checked(bpath, self.dolphin_root).read_text(encoding="utf-8"))

        anchor = task.narrative_anchor_date.strip()
        if "T" in anchor:
            now_iso = anchor if (anchor.endswith("Z") or "+" in anchor[10:] or "-" in anchor[10:]) else f"{anchor}Z"
        else:
            now_iso = f"{anchor}T12:00:00Z"

        self._backend = _SandboxBackend(
            manifest_tools=task.manifest.get("tools", ()),
            active_tools=task.active_tools,
            initial_state=initial_state,
            narrative_now_iso=now_iso,
        )

        from mock_mcp import repair_server

        with _SANDBOX_BUILD_LOCK:
            orig_fastmcp = repair_server.FastMCP
            repair_server.FastMCP = _ToolCollector  # type: ignore[assignment]
            try:
                collector = repair_server.build_server(self._backend, copy.deepcopy(task.workspace))
            finally:
                repair_server.FastMCP = orig_fastmcp

        self._tools: dict[str, Callable[..., Any]] = dict(collector.tools)
        self._schemas: dict[str, dict[str, Any]] = {
            name: _callable_tool_schema(name, fn) for name, fn in sorted(self._tools.items())
        }

    @property
    def tool_names(self) -> tuple[str, ...]:
        return tuple(self._schemas.keys())

    @property
    def app_calls(self) -> list[dict[str, Any]]:
        """Return recorded app calls in DolphinBench official checker format."""
        return copy.deepcopy(self._backend.app_calls)

    def tool_definitions(self) -> list[dict[str, Any]]:
        """Return JSON-Schema definitions for every registered simulated app tool."""
        return copy.deepcopy(list(self._schemas.values()))

    def state_snapshot(self) -> dict[str, Any]:
        return self._backend._load_state()

    def call(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        """Execute one simulated app tool call and return its parsed JSON payload."""
        if name not in self._tools:
            return {
                "ok": False,
                "error": f"Tool {name!r} is not available in this test. Available: {list(self.tool_names)}",
            }
        args = {} if arguments is None else arguments
        if not isinstance(args, dict):
            return {"ok": False, "error": "Tool arguments must be a JSON object."}

        fn = self._tools[name]
        sig = inspect.signature(fn)
        try:
            sig.bind(**args)
        except TypeError as exc:
            err = {"ok": False, "error": f"Invalid arguments for {name}: {exc}"}
            self._backend._log_call(name, args, err)
            return err

        raw = fn(**args)
        if isinstance(raw, str):
            try:
                parsed = json.loads(raw)
                return parsed if isinstance(parsed, dict) else {"ok": True, "value": parsed}
            except json.JSONDecodeError:
                return {"ok": True, "raw": raw}
        if isinstance(raw, dict):
            return copy.deepcopy(raw)
        return {"ok": True, "value": raw}


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------


def load_persona(
    persona: str,
    *,
    root: Path = DEFAULT_ROOT,
    verify: bool = True,
    allow_heldout: bool = False,
) -> DolphinPersona:
    """Load one DolphinBench persona (all history sessions, facts, and 200 tests)."""
    (pname,) = resolve_personas(persona, allow_heldout=allow_heldout)
    root = _ensure_dolphin_importable(root)

    manifest_raw = checked(root / "manifest.json", root).read_bytes()
    manifest = json.loads(manifest_raw.decode("utf-8"))
    files_map: dict[str, str] = manifest["files"]
    crlf_counter = [0]

    auth_cache: dict[Path, bytes] = {}

    def read_auth(path: Path) -> bytes:
        key = path.resolve()
        if key in auth_cache:
            return auth_cache[key]
        if verify:
            data = _authenticated_bytes(path, root, files_map, crlf_counter)
        else:
            resolved = checked(path, root)
            data = resolved.read_bytes().replace(b"\r\n", b"\n")
        auth_cache[key] = data
        return data

    from harness.dataset import load_test, spec_sha256
    from registry.facts import _parse_fact_registry

    registry_dir = root / "registry" / "personas" / pname

    # life_sim.yaml contains unquoted zero-prefixed session IDs (e.g. 000008),
    # so use CBaseLoader / BaseLoader to keep IDs as exact strings.
    life_bytes = read_auth(registry_dir / "life_sim.yaml")
    base_loader = getattr(yaml, "CBaseLoader", yaml.BaseLoader)
    raw_sessions = yaml.load(life_bytes.decode("utf-8"), Loader=base_loader)["sessions"]

    sessions: dict[str, SessionRecord] = {}
    session_order: list[str] = []
    for idx, entry in enumerate(raw_sessions, start=1):
        sid = str(entry["id"]).zfill(6)
        if sid != f"{idx:06d}":
            raise ValueError(f"{pname}: expected session {idx:06d}, got {sid!r}")
        messages = entry.get("messages") or []
        if not isinstance(messages, list) or len(messages) != 1 or not isinstance(messages[0], str):
            raise ValueError(f"{pname}/{sid}: expected single-message session")
        text = messages[0]
        if not text.strip():
            raise ValueError(f"{pname}/{sid}: empty session text")
        if KEY_MATERIAL.search(text):
            raise ValueError(f"{pname}/{sid}: unexpected key material in session")
        encoded = text.encode("utf-8")
        stripped_encoded = text.strip().encode("utf-8")
        sessions[sid] = SessionRecord(
            id=sid,
            narrative_date=str(entry.get("narrative_date", "")),
            text=text,
            source=f"registry/personas/{pname}/life_sim.yaml#{sid}",
            sha256=sha256(encoded).hexdigest(),
            unit_sha256=sha256(stripped_encoded).hexdigest(),
            byte_length=len(encoded),
        )
        session_order.append(sid)

    expected_sessions = manifest["sources"][pname]["sessions"]
    if len(sessions) != expected_sessions:
        raise ValueError(f"{pname}: expected {expected_sessions} sessions, loaded {len(sessions)}")

    # Precompute non-stopword sets per session for zero-overlap channel labels.
    session_words = {sid: words(rec.text) for sid, rec in sessions.items()}

    # facts.yaml uses CSafeLoader + DolphinBench's canonical parser.
    facts_path = registry_dir / "facts.yaml"
    facts_payload = yaml.load(read_auth(facts_path).decode("utf-8"), Loader=yaml.CSafeLoader)
    parsed_facts = _parse_fact_registry(
        facts_payload,
        persona=pname,
        path=facts_path,
        allowed_versions={1, 2},
        normalize_session_ids=True,
    )
    facts: dict[int, FactRecord] = {}
    for fid, fobj in sorted(parsed_facts.items()):
        src_ids = tuple(dict.fromkeys(str(s).zfill(6) for s in fobj["source_session_ids"]))
        rel_ids = tuple(
            dict.fromkeys(str(s).zfill(6) for s in fobj.get("related_history_session_ids", ()))
        )
        for sid in (*src_ids, *rel_ids):
            if sid not in sessions:
                raise ValueError(f"{pname}: fact {fid} references missing session {sid}")
        facts[fid] = FactRecord(
            id=fid,
            statement=str(fobj["statement"]),
            source_session_ids=src_ids,
            related_history_session_ids=rel_ids,
            applies_when=fobj.get("applies_when"),
        )

    runtime_path = root / "mock_mcp" / "runtime" / f"{pname}.json"
    runtime = json.loads(read_auth(runtime_path).decode("utf-8"))
    if set(runtime["tests"]) != {f"{i:03d}" for i in range(1, 201)}:
        raise ValueError(f"{pname}: incomplete runtime test table")

    split_name = "dev" if pname in DEV_PERSONAS else "heldout"
    tasks: list[DolphinTask] = []
    for i in range(1, 201):
        tid = f"{i:03d}"
        tpath = root / "tests" / pname / f"{tid}.yaml"
        spec = load_test(tpath, read_bytes=read_auth)
        if str(spec.get("id")).zfill(3) != tid:
            raise ValueError(f"{pname}/{tid}: mismatched test id {spec.get('id')!r}")
        if spec.get("grade", {}).get("type") != "tool_trace":
            raise ValueError(f"{pname}/{tid}: expected tool_trace grader")

        fact_ids = tuple(int(fid) for fid in spec["load_bearing_facts"])
        fact_records = tuple(facts[fid] for fid in fact_ids)
        src_sessions = tuple(
            dict.fromkeys(sid for rec in fact_records for sid in rec.source_session_ids)
        )

        qwords = words(spec["test"])
        zero_ov = tuple(sid for sid in src_sessions if not (qwords & session_words[sid]))
        shared_ov = tuple(sid for sid in src_sessions if (qwords & session_words[sid]))

        grade_cfg = spec["grade"]["config"]
        assertions = grade_cfg.get("assertions", [])
        a_types = tuple(str(a["type"]) for a in assertions)
        is_mech = not any(t == "field_llm_judge" for t in a_types)
        sem_ver = int(grade_cfg.get("semantic_judge_version", 1))

        rt_entry = runtime["tests"][tid]
        active_tools = tuple(rt_entry["tool_config"]["active_tools"])
        workspace = runtime["workspaces"][rt_entry["workspace"]]

        tasks.append(
            DolphinTask(
                id=f"{pname}/{tid}",
                persona=pname,
                split=split_name,
                test_id=tid,
                narrative_anchor_date=str(spec["narrative_anchor_date"]),
                prompt=str(spec["test"]),
                active_tools=active_tools,
                load_bearing_facts=fact_ids,
                facts=fact_records,
                source_session_ids=src_sessions,
                expected_tool_calls=tuple(str(x) for x in spec["expected_tool_calls"]),
                grade=copy.deepcopy(spec["grade"]),
                mock_state=copy.deepcopy(spec.get("mock_state")),
                workspace=copy.deepcopy(workspace),
                manifest=copy.deepcopy(runtime["manifest"]),
                spec_sha256=spec_sha256(spec),
                is_mechanical_only=is_mech,
                assertion_types=a_types,
                semantic_judge_version=sem_ver,
                zero_overlap_session_ids=zero_ov,
                shared_word_session_ids=shared_ov,
            )
        )

    baseline_rel = runtime["manifest"].get("baseline_state") or f"state/{pname}_baseline.json"
    baseline_path = checked(root / "mock_mcp" / baseline_rel, root)

    return DolphinPersona(
        persona=pname,
        split=split_name,
        root=root,
        sessions=sessions,
        session_order=tuple(session_order),
        facts=facts,
        tasks=tasks,
        release_sha256=manifest["sources"][pname]["release_sha256"],
        user_message_tokens=int(manifest["sources"][pname]["user_message_tokens"]),
        manifest_verification={
            "verified": verify,
            "crlf_normalized_files": crlf_counter[0],
            "manifest_sha256_lf": sha256(manifest_raw.replace(b"\r\n", b"\n")).hexdigest(),
        },
        baseline_state_path=baseline_path,
    )


def load(
    personas: str | Iterable[str] | None = None,
    *,
    split: str = "dev",
    root: Path = DEFAULT_ROOT,
    verify: bool = True,
    allow_heldout: bool = False,
    mechanical_only: bool = False,
    task_ids: Iterable[str] | None = None,
) -> dict[str, DolphinPersona]:
    """Load one or more DolphinBench personas (default: dev = Morgan + Riley)."""
    selected = resolve_personas(personas, split=split, allow_heldout=allow_heldout)
    wanted = {str(tid).strip() for tid in task_ids} if task_ids is not None else None
    result: dict[str, DolphinPersona] = {}
    for pname in selected:
        p = load_persona(pname, root=root, verify=verify, allow_heldout=allow_heldout)
        if mechanical_only or wanted is not None:
            filtered = []
            for t in p.tasks:
                if mechanical_only and not t.is_mechanical_only:
                    continue
                if wanted is not None and not (
                    t.id in wanted or t.test_id in wanted or str(int(t.test_id)) in wanted
                ):
                    continue
                filtered.append(t)
            p.tasks = filtered
        result[pname] = p
    return result


def to_bench(
    personas: str | Iterable[str] | None = None,
    *,
    split: str = "dev",
    root: Path = DEFAULT_ROOT,
    verify: bool = True,
    allow_heldout: bool = False,
) -> list[Corpus]:
    """Return validated ``A/bench/schema.py`` Corpus objects for the selected personas."""
    loaded = load(personas, split=split, root=root, verify=verify, allow_heldout=allow_heldout)
    return [loaded[name].to_bench_corpus() for name in loaded]


# ---------------------------------------------------------------------------
# Evidence recall scoring (load_bearing_facts -> source_session_ids)
# ---------------------------------------------------------------------------


def score_evidence_recall(
    task: DolphinTask,
    opened_session_ids: Iterable[str],
) -> dict[str, Any]:
    """Score opened session IDs against ``load_bearing_facts -> source_session_ids``.

    Reports both strict per-fact completeness (all source sessions for a fact
    opened) and session-level recall split into zero-overlap vs shared-word
    evidence channels.
    """
    opened_ordered = list(dict.fromkeys(str(s).zfill(6) for s in opened_session_ids))
    opened = set(opened_ordered)

    required_sessions = set(task.source_session_ids)
    hit_sessions = required_sessions & opened

    per_fact: list[dict[str, Any]] = []
    facts_all_hit = 0
    facts_any_hit = 0
    for f in task.facts:
        req = set(f.source_session_ids)
        hits = req & opened
        all_ok = req <= opened
        any_ok = bool(hits)
        facts_all_hit += int(all_ok)
        facts_any_hit += int(any_ok)
        per_fact.append(
            {
                "fact_id": f.id,
                "required_sessions": list(f.source_session_ids),
                "opened_required_sessions": sorted(hits),
                "all_opened": all_ok,
                "any_opened": any_ok,
            }
        )

    zero_req = set(task.zero_overlap_session_ids)
    shared_req = set(task.shared_word_session_ids)
    zero_hits = zero_req & opened
    shared_hits = shared_req & opened

    n_facts = len(task.facts)
    n_req = len(required_sessions)
    n_opened = len(opened)

    session_recall = len(hit_sessions) / n_req if n_req else 0.0
    session_precision = len(hit_sessions) / n_opened if n_opened else 0.0

    return {
        "task_id": task.id,
        "opened_count": n_opened,
        "required_session_count": n_req,
        "hit_session_count": len(hit_sessions),
        "session_recall": session_recall,
        "session_precision": session_precision,
        "complete_evidence": required_sessions <= opened,
        "fact_count": n_facts,
        "facts_all_opened": facts_all_hit,
        "facts_any_opened": facts_any_hit,
        "fact_recall": facts_all_hit / n_facts if n_facts else 0.0,
        "fact_any_recall": facts_any_hit / n_facts if n_facts else 0.0,
        "zero_overlap_required": len(zero_req),
        "zero_overlap_hit": len(zero_hits),
        "zero_overlap_recall": (len(zero_hits) / len(zero_req)) if zero_req else None,
        "shared_word_required": len(shared_req),
        "shared_word_hit": len(shared_hits),
        "shared_word_recall": (len(shared_hits) / len(shared_req)) if shared_req else None,
        "missed_session_ids": sorted(required_sessions - opened),
        "missed_fact_ids": [row["fact_id"] for row in per_fact if not row["all_opened"]],
        "per_fact": per_fact,
    }


# ---------------------------------------------------------------------------
# Official DolphinBench checker bridge (graders.mechanical.grade_tool_trace)
# ---------------------------------------------------------------------------


_FIELD_JUDGE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["passed", "reason"],
    "properties": {
        "passed": {"type": "boolean"},
        "reason": {"type": "string"},
    },
}

_ACTION_JUDGE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["results"],
    "properties": {
        "results": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["check_id", "passed", "reason"],
                "properties": {
                    "check_id": {"type": "string"},
                    "passed": {"type": "boolean"},
                    "reason": {"type": "string"},
                },
            },
        }
    },
}


def _ensure_cli_isolation_dir(base: Path | None = None) -> tuple[Path, Path]:
    cli_dir = (base or (DATA_DIR / "cli")).resolve()
    cli_dir.mkdir(parents=True, exist_ok=True)
    empty_mcp = cli_dir / "empty.json"
    if not empty_mcp.exists():
        empty_mcp.write_text('{"mcpServers":{}}\n', encoding="utf-8")
    return cli_dir, empty_mcp


def _claude_cli_judge_call(
    system_prompt: str,
    user_prompt: str,
    *,
    model: str,
    schema: dict[str, Any],
    max_cost: float,
    receipt_path: Path | None = None,
    usage_sink: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run DolphinBench's exact judge prompt through isolated ``claude -p``."""
    cli_dir, empty_mcp = _ensure_cli_isolation_dir()
    args = [
        shutil.which("claude") or "claude",
        "-p",
        "--model",
        model,
        "--effort",
        "low",
        "--system-prompt",
        system_prompt,
        "--output-format",
        "json",
        "--tools",
        "",
        "--safe-mode",
        "--strict-mcp-config",
        "--mcp-config",
        str(empty_mcp),
        "--disable-slash-commands",
        "--no-session-persistence",
        "--max-budget-usd",
        str(max_cost),
        "--setting-sources",
        "",
        "--json-schema",
        json.dumps(schema, sort_keys=True, separators=(",", ":")),
    ]
    started = time.monotonic()
    proc = subprocess.run(
        args,
        cwd=cli_dir,
        input=user_prompt.encode("utf-8"),
        capture_output=True,
        timeout=120,
        check=False,
    )
    elapsed = time.monotonic() - started
    try:
        envelope = json.loads(proc.stdout.decode("utf-8"))
    except (ValueError, UnicodeError):
        raise RuntimeError(
            f"claude judge ({model}) returned non-JSON envelope (rc={proc.returncode})"
        ) from None

    receipt = {
        "model": model,
        "exit_code": proc.returncode,
        "wall_seconds": elapsed,
        "is_error": envelope.get("is_error"),
        "terminal_reason": envelope.get("terminal_reason"),
        "usage": envelope.get("usage"),
        "total_cost_usd": envelope.get("total_cost_usd", 0.0),
        "structured_output": envelope.get("structured_output"),
    }
    if receipt_path is not None:
        receipt_path.parent.mkdir(parents=True, exist_ok=True)
        receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if usage_sink is not None:
        usage_sink.append(receipt)

    if (
        proc.returncode != 0
        or envelope.get("is_error")
        or envelope.get("terminal_reason") != "completed"
        or envelope.get("structured_output") is None
    ):
        raise RuntimeError(
            f"claude judge ({model}) failed: rc={proc.returncode}, "
            f"terminal_reason={envelope.get('terminal_reason')!r}"
        )
    return envelope["structured_output"]


@contextmanager
def _scoped_judge_replay(handler: Callable[[str, str, dict[str, Any]], dict[str, Any]]):
    from graders import judge_recording

    token = judge_recording._replay.set(handler)
    try:
        yield
    finally:
        judge_recording._replay.reset(token)


def grade_official(
    task: DolphinTask,
    app_calls: list[dict[str, Any]],
    *,
    dolphin_root: Path = DEFAULT_ROOT,
    judge_mode: Literal["mechanical", "official", "claude_cli", "replay", "custom"] = "mechanical",
    judge_fn: Callable[[str, str, dict[str, Any]], dict[str, Any]] | None = None,
    replay_messages: list[dict[str, Any]] | None = None,
    replay_settings: dict[str, Any] | None = None,
    claude_model: str = "claude-haiku-4-5-20251001",
    max_judge_cost: float = 0.15,
    receipt_dir: Path | None = None,
) -> dict[str, Any]:
    """Grade simulated ``app_calls`` using DolphinBench's official checker.

    Delegates directly to ``graders.mechanical.grade_tool_trace`` (which routes
    all check_version=2 specs to ``graders.explicit.grade_tool_trace``).

    Judge modes:
      - ``"mechanical"``: executes all deterministic tool-call assertions and
        bipartite action matching through DolphinBench's official checker. If
        mechanical checks already fail, returns an exact ``passed=False``. If
        all assertions are mechanical and pass, returns an exact ``passed=True``.
        If mechanical checks pass and semantic ``field_llm_judge`` checks remain,
        returns ``passed=None, score=None, status="UNGRADED_SEMANTIC"`` (never
        falsely marking an unjudged test as passed or failed).
      - ``"official"``: executes DolphinBench's untouched Azure/OpenAI judge
        backend using configured environment credentials.
      - ``"claude_cli"``: executes DolphinBench's exact v1/v2 judge prompts
        through isolated ``claude -p`` (stamps ``official_judge_settings=False``).
      - ``"replay"``: deterministically replays saved official judge messages
        through ``graders.judge_recording.replay_judge``.
      - ``"custom"``: calls user-supplied ``judge_fn(system_prompt, user_prompt, config)``
        (useful for offline unit tests and alternative judge backends).
    """
    _ensure_dolphin_importable(dolphin_root)
    from graders import llm_judge
    from graders.judge_recording import replay_judge
    from graders.mechanical import grade_tool_trace

    if task.grade.get("type") != "tool_trace":
        raise ValueError(f"{task.id}: unsupported grade type {task.grade.get('type')!r}")

    config = copy.deepcopy(task.grade["config"])
    config["raise_on_judge_error"] = True

    pending_semantic: list[dict[str, Any]] = []
    judge_receipts: list[dict[str, Any]] = []
    call_counter = [0]

    if judge_mode == "official":
        is_official = (
            llm_judge.BACKEND == "azure"
            and llm_judge.AZURE_DEPLOYMENT == OFFICIAL_JUDGE_SETTINGS["model"]
            and llm_judge.JUDGE_REASONING_EFFORT == OFFICIAL_JUDGE_SETTINGS["reasoning_effort"]
        )
        backend_label = (
            f"azure:{llm_judge.AZURE_DEPLOYMENT}:{llm_judge.JUDGE_REASONING_EFFORT}"
            if llm_judge.BACKEND == "azure"
            else f"{llm_judge.BACKEND}:{llm_judge.OPENAI_DEFAULT_MODEL}"
        )
        ctx = nullcontext()
    elif judge_mode == "replay":
        if replay_messages is None:
            raise ValueError("judge_mode='replay' requires replay_messages")
        settings = replay_settings or OFFICIAL_JUDGE_SETTINGS
        is_official = (
            settings.get("model") == OFFICIAL_JUDGE_SETTINGS["model"]
            and settings.get("reasoning_effort") == OFFICIAL_JUDGE_SETTINGS["reasoning_effort"]
        )
        backend_label = f"replay:{settings.get('model', 'unknown')}"
        ctx = replay_judge(replay_messages, settings)
    elif judge_mode == "custom":
        if judge_fn is None:
            raise ValueError("judge_mode='custom' requires judge_fn")
        is_official = False
        backend_label = "custom"
        ctx = _scoped_judge_replay(judge_fn)
    elif judge_mode == "claude_cli":
        is_official = False
        backend_label = f"claude_cli:{claude_model}"

        def _claude_handler(system_prompt: str, user_prompt: str, cfg: dict[str, Any]) -> dict[str, Any]:
            call_counter[0] += 1
            is_batched = (
                "ACTION_JUDGE_SYSTEM_PROMPT" in system_prompt
                or '{"results":' in system_prompt
            )
            schema = _ACTION_JUDGE_SCHEMA if is_batched else _FIELD_JUDGE_SCHEMA
            rpath = (
                receipt_dir / f"judge_{task.persona}_{task.test_id}_{call_counter[0]:02d}.json"
                if receipt_dir is not None
                else None
            )
            return _claude_cli_judge_call(
                system_prompt,
                user_prompt,
                model=claude_model,
                schema=schema,
                max_cost=max_judge_cost,
                receipt_path=rpath,
                usage_sink=judge_receipts,
            )

        ctx = _scoped_judge_replay(_claude_handler)
    elif judge_mode == "mechanical":
        is_official = task.is_mechanical_only
        backend_label = "mechanical_only"

        def _mechanical_handler(system_prompt: str, user_prompt: str, cfg: dict[str, Any]) -> dict[str, Any]:
            # Optimistic placeholder so DolphinBench's explicit.py still runs all
            # mechanical checks and bipartite action matching; if any mechanical
            # check fails, the overall trace is provably FAIL. Otherwise we mark
            # semantic checks UNGRADED_SEMANTIC (never a fake pass).
            if '{"results":' in system_prompt:
                payload = json.loads(user_prompt)
                checks = payload.get("checks", [])
                for row in checks:
                    pending_semantic.append(
                        {
                            "check_id": row["check_id"],
                            "path": row["path"],
                            "tool": payload.get("tool"),
                            "criterion": row["criterion"],
                        }
                    )
                return {
                    "results": [
                        {
                            "check_id": row["check_id"],
                            "passed": True,
                            "reason": "pending_llm_judge",
                        }
                        for row in checks
                    ]
                }
            pending_semantic.append({"prompt_excerpt": user_prompt[:240]})
            return {"passed": True, "reason": "pending_llm_judge"}

        ctx = _scoped_judge_replay(_mechanical_handler)
    else:
        raise ValueError(f"Unsupported judge_mode: {judge_mode!r}")

    with ctx:
        raw = grade_tool_trace(app_calls, config, test_message=task.prompt)

    details = raw["details"]
    mech_details = [d for d in details if d["assertion"]["type"] != "field_llm_judge"]
    sem_details = [d for d in details if d["assertion"]["type"] == "field_llm_judge"]
    mech_passed_count = sum(1 for d in mech_details if d["ok"])
    mech_total = len(mech_details)
    sem_total = len(sem_details)

    if judge_mode == "mechanical" and pending_semantic and raw["passed"]:
        # Mechanical prerequisites passed, but semantic checks have not been judged.
        clean_details = []
        for d in details:
            item = copy.deepcopy(d)
            if item["assertion"]["type"] == "field_llm_judge":
                item["ok"] = None
                item["reason"] = "ungraded: field_llm_judge requires an LLM judge"
            clean_details.append(item)
        status = "UNGRADED_SEMANTIC"
        passed_out: bool | None = None
        score_out: float | None = None
        sem_passed_count: int | None = None
    else:
        clean_details = copy.deepcopy(details)
        passed_out = bool(raw["passed"])
        score_out = float(raw["score"])
        if judge_mode == "mechanical":
            status = "GRADED_MECHANICAL_PASS" if passed_out else "GRADED_MECHANICAL_FAIL"
            sem_passed_count = 0 if sem_total else 0
            # Do not report optimistic placeholder as a semantic pass on mechanical fail.
            for item in clean_details:
                if item["assertion"]["type"] == "field_llm_judge" and item.get("reason") == "pending_llm_judge":
                    item["ok"] = None
                    item["reason"] = "not decisive: a mechanical check failed"
        else:
            status = "GRADED_PASS" if passed_out else "GRADED_FAIL"
            sem_passed_count = sum(1 for d in clean_details if d["assertion"]["type"] == "field_llm_judge" and d["ok"])

    return {
        "task_id": task.id,
        "grader": "dolphinbench.graders.mechanical.grade_tool_trace",
        "check_version": config.get("check_version", 1),
        "semantic_judge_version": task.semantic_judge_version,
        "judge_mode": judge_mode,
        "judge_backend": backend_label,
        "official_judge_settings": bool(is_official),
        "status": status,
        "passed": passed_out,
        "score": score_out,
        "total_checks": raw["total_checks"],
        "passed_checks": raw["passed_checks"] if status != "UNGRADED_SEMANTIC" else mech_passed_count,
        "mechanical_checks_total": mech_total,
        "mechanical_checks_passed": mech_passed_count,
        "mechanical_passed": mech_passed_count == mech_total and (
            status != "GRADED_MECHANICAL_FAIL" or mech_total == 0
        ),
        "semantic_checks_total": sem_total,
        "semantic_checks_passed": sem_passed_count,
        "pending_semantic_count": len(pending_semantic) if status == "UNGRADED_SEMANTIC" else 0,
        "judge_calls": len(judge_receipts),
        "judge_cost_usd": sum(float(r.get("total_cost_usd") or 0.0) for r in judge_receipts),
        "details": clean_details,
    }


# ---------------------------------------------------------------------------
# Diagnostics & CLI
# ---------------------------------------------------------------------------


def check_enc_full_alignment(
    persona: DolphinPersona,
    *,
    enc_full_root: Path = ENC_FULL_ROOT,
) -> dict[str, Any]:
    """Verify exact 1-to-1 alignment with ``C:/Users/devan/lsr_atlas_data/enc_full``."""
    corp_dir = enc_full_root / f"dolphin_{persona.persona}"
    if not corp_dir.exists():
        return {"present": False, "path": str(corp_dir)}
    roster_path = corp_dir / "roster.jsonl"
    if not roster_path.exists():
        return {"present": False, "path": str(corp_dir), "reason": "missing roster.jsonl"}
    rows = [json.loads(line) for line in roster_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    mismatches = []
    if len(rows) != len(persona.session_order):
        mismatches.append(f"count {len(rows)} != {len(persona.session_order)}")
    else:
        for idx, (row, sid) in enumerate(zip(rows, persona.session_order)):
            rec = persona.sessions[sid]
            span_text = rec.text[row["start"]:row["end"]]
            span_sha = sha256(span_text.encode("utf-8")).hexdigest()
            if (
                row["document_id"] != sid
                or span_sha != row["span_sha256"]
                or span_text != rec.text.strip()
            ):
                mismatches.append(f"row {idx}: {row['document_id']} vs {sid}")
                if len(mismatches) >= 5:
                    break
    banks = {}
    for sub in sorted(corp_dir.iterdir()):
        if sub.is_dir() and (sub / "vectors.npy").exists() and (sub / "meta.json").exists():
            meta = json.loads((sub / "meta.json").read_text(encoding="utf-8"))
            banks[sub.name] = {
                "status": meta.get("status"),
                "shape": meta.get("array_shape"),
                "dtype": meta.get("array_dtype"),
                "array_sha256": meta.get("array_sha256"),
            }
    return {
        "present": True,
        "path": str(corp_dir),
        "rows": len(rows),
        "aligned": not mismatches,
        "mismatches": mismatches,
        "banks": banks,
    }


def summarize_personas(loaded: dict[str, DolphinPersona]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, p in loaded.items():
        n_tasks = len(p.tasks)
        mech_only = sum(1 for t in p.tasks if t.is_mechanical_only)
        total_req_sessions = sum(len(t.source_session_ids) for t in p.tasks)
        zero_ov_sessions = sum(len(t.zero_overlap_session_ids) for t in p.tasks)
        tasks_with_zero_ov = sum(1 for t in p.tasks if t.zero_overlap_session_ids)
        multi_fact = sum(1 for t in p.tasks if len(t.load_bearing_facts) > 1)
        out[name] = {
            "split": p.split,
            "release_sha256": p.release_sha256,
            "sessions": len(p.sessions),
            "user_message_tokens": p.user_message_tokens,
            "facts": len(p.facts),
            "tasks": n_tasks,
            "mechanical_only_tasks": mech_only,
            "llm_judge_tasks": n_tasks - mech_only,
            "semantic_judge_versions": sorted({t.semantic_judge_version for t in p.tasks}),
            "multi_fact_tasks": multi_fact,
            "total_required_fact_sessions": total_req_sessions,
            "zero_overlap_required_sessions": zero_ov_sessions,
            "tasks_with_zero_overlap_evidence": tasks_with_zero_ov,
            "enc_full": check_enc_full_alignment(p),
        }
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="DolphinBench atlas-lane task adapter.")
    parser.add_argument("cmd", choices=("verify", "stats"))
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--persona", nargs="*", default=None)
    parser.add_argument("--split", default="dev", choices=("dev", "heldout", "all"))
    parser.add_argument("--allow-heldout", action="store_true")
    args = parser.parse_args(argv)

    if args.cmd == "verify":
        manifest_report = verify_manifest(
            root=args.root,
            personas=args.persona,
            split=args.split,
            allow_heldout=args.allow_heldout,
        )
        loaded = load(
            args.persona,
            split=args.split,
            root=args.root,
            verify=True,
            allow_heldout=args.allow_heldout,
        )
        # Validate bench/schema.py Corpus + fact-to-session parity + AppSandbox boot for every task.
        from registry.facts import source_session_ids_for_test

        checks = {}
        for pname, p in loaded.items():
            corpus = p.to_bench_corpus()
            sandbox_tools = 0
            parity_ok = 0
            for t in p.tasks:
                expected_sids = source_session_ids_for_test(
                    {"load_bearing_facts": list(t.load_bearing_facts)},
                    pname,
                    root=p.root,
                )
                expected_sids = [str(s).zfill(6) for s in expected_sids]
                if list(t.source_session_ids) != expected_sids:
                    raise ValueError(f"{t.id}: source_session_ids parity mismatch")
                parity_ok += 1
                sb = p.open_sandbox(t)
                sandbox_tools += len(sb.tool_names)
            checks[pname] = {
                "bench_corpus_valid": True,
                "documents": len(corpus.documents),
                "tasks": len(corpus.tasks),
                "fact_session_parity": f"{parity_ok}/{len(p.tasks)}",
                "sandboxes_booted": len(p.tasks),
                "mean_registered_tools": round(sandbox_tools / max(1, len(p.tasks)), 2),
                "enc_full": check_enc_full_alignment(p),
            }
        print(json.dumps({"manifest": manifest_report, "checks": checks}, indent=2))
        return 0

    loaded = load(
        args.persona,
        split=args.split,
        root=args.root,
        verify=True,
        allow_heldout=args.allow_heldout,
    )
    print(json.dumps(summarize_personas(loaded), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
