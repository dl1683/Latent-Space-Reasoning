"""Shared training infrastructure, leakage guards, and budget enforcement for Arm 2 (`A/atlas/learn/`).

PLAN AND CODE ONLY — NEVER launches GPU training autonomously. All Arm 2 GPU runs require:
  1. Approval receipt JSON tying `approved_by`, `plan_sha256` (`TRAIN_PLAN.md`), and `dataset_sha256`,
  2. Explicit `--confirm-approved-by-review` CLI flag,
  3. Execution inside `gpu_queue` (`ASTRA_GPU_QUEUE_ACTIVE=1` or `GPU_QUEUE_JOB_ID`),
  4. Host RAM <= 50 GB admission + CUDA <= 8 GiB VRAM cap + fail-closed GPU thermal telemetry.

Hardened against every Codex adversarial review finding (#1, #2, #4, #15, #26):
  - Atomic lockfile-backed budget reservation (`reserve_run` / `finalize_attempt`) with unique
    per-attempt IDs so concurrent runs cannot race and aborted/crashed runs ALWAYS record spend.
  - Fail-closed GPU thermal polling on the assigned physical GPU index (never proceeds on missing telemetry).
  - Single-read in-memory SHA-256 verified checkpoint loading (zero TOCTOU, `weights_only=True`).
  - Strict finite `< atol` step-0 WSP parity assertion.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import random
import re
import subprocess
import time
from typing import Any, Iterable, Iterator, Mapping, Sequence

import numpy as np

from ..safety import check_ram_guard
from .dataset import (
    DEFAULT_LEARN_DATA as DEFAULT_DATA_ROOT,
    allowed_path,
    atomic_write_json,
    file_sha256,
    question_signature,
    read_json,
    utc_now,
)

HERE = Path(__file__).resolve().parent
TRAIN_PLAN_PATH = HERE / "TRAIN_PLAN.md"
FORBIDDEN_PATH_TOKENS = ("confirm", "holdout", "sealed")
MAX_RUN_GPU_SECONDS = 3600.0  # Hard <= 1.0 GPU-h cap per Arm 2 run.
MAX_ARM2_TOTAL_GPU_SECONDS = 10800.0  # <= 3.0 GPU-h across all 3 Arm 2 runs combined.
_WORD_SPAN_RE = re.compile(r"[a-z0-9]+")


class LeakageError(RuntimeError):
    """Raised when a training example overlaps held-out evaluation tasks, docs, or spans."""


class BudgetExceededError(RuntimeError):
    """Raised when a training run would exceed its 1.0 GPU-h cap or study ledger cap."""


class UnapprovedTrainingError(RuntimeError):
    """Raised when GPU training is invoked without verified approval receipt, review flag, and gpu_queue."""


def set_deterministic_seed(seed: int = 20261201) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:
            pass
    except ImportError:
        pass


def configure_cpu_threads(n_threads: int = 4) -> None:
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = str(int(n_threads))
    try:
        import torch

        torch.set_num_threads(int(n_threads))
    except ImportError:
        pass


def _word_ngrams(text: str, n: int = 8) -> set[str]:
    toks = _WORD_SPAN_RE.findall((text or "").casefold())
    if len(toks) < n:
        return set()
    return {" ".join(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def _norm_title_alias(title: str) -> str:
    toks = _WORD_SPAN_RE.findall((title or "").casefold())
    return " ".join(toks[:12]) if len(toks) >= 3 else ""


@dataclass
class PriorScreen:
    """Zero-leakage screen blocking held-out questions, doc_ids, titles, 8-word spans, and sealed paths."""

    forbidden_qsigs: set[str] = field(default_factory=set)
    forbidden_doc_ids: set[str] = field(default_factory=set)
    forbidden_title_aliases: set[str] = field(default_factory=set)
    forbidden_8grams: set[str] = field(default_factory=set)
    span_len: int = 8

    @classmethod
    def from_heldout_tasks(
        cls,
        heldout_tasks: Sequence[Mapping[str, Any]],
        *,
        extra_forbidden_docs: Iterable[str] = (),
        extra_forbidden_titles: Iterable[str] = (),
        span_len: int = 8,
        require_nonempty_docs_if_present: bool = True,
    ) -> "PriorScreen":
        qsigs: set[str] = set()
        dids: set[str] = {str(d).strip() for d in extra_forbidden_docs if str(d).strip()}
        aliases: set[str] = {
            a for a in (_norm_title_alias(t) for t in extra_forbidden_titles) if a
        }
        ngrams: set[str] = set()
        any_supervised_heldout = False
        for t in heldout_tasks:
            if t.get("has_supervision", True):
                any_supervised_heldout = True
            q = str(t.get("question") or "")
            qsig = str(t.get("question_sig") or question_signature(q))
            if qsig:
                qsigs.add(qsig)
            ngrams.update(_word_ngrams(q, n=span_len))
            for ph in t.get("phrasings") or ():
                ngrams.update(_word_ngrams(str(ph), n=span_len))
            for did in t.get("pos_doc_ids") or ():
                s = str(did).strip()
                if s:
                    dids.add(s)
        if require_nonempty_docs_if_present and any_supervised_heldout and heldout_tasks and not dids:
            raise LeakageError(
                "PriorScreen received supervised held-out tasks with zero `pos_doc_ids`; "
                "build PriorScreen directly from immutable dataset_tasks.json records before hydration."
            )
        return cls(
            forbidden_qsigs=qsigs,
            forbidden_doc_ids=dids,
            forbidden_title_aliases=aliases,
            forbidden_8grams=ngrams,
            span_len=span_len,
        )

    def add_atlas_title_aliases(self, envelopes: Iterable[Any]) -> None:
        """Enrich forbidden title aliases from Atlas envelopes matching `forbidden_doc_ids`."""
        for env in envelopes:
            did = str(getattr(env, "doc_id", "") or "").strip()
            if did in self.forbidden_doc_ids:
                al = _norm_title_alias(str(getattr(env, "title", "") or ""))
                if al:
                    self.forbidden_title_aliases.add(al)

    def check_path(self, path: Path | str) -> None:
        p = Path(path)
        if not allowed_path(p):
            raise LeakageError(f"Refusing forbidden path containing {FORBIDDEN_PATH_TOKENS}: {p}")

    def check_training_task(self, task: Mapping[str, Any], *, label: str = "train_task") -> None:
        q = str(task.get("question") or "")
        qsig = str(task.get("question_sig") or question_signature(q))
        if qsig and qsig in self.forbidden_qsigs:
            raise LeakageError(f"{label}: question_sig overlaps held-out eval set ({qsig[:32]})")
        for did in task.get("pos_doc_ids") or ():
            if str(did).strip() in self.forbidden_doc_ids:
                raise LeakageError(f"{label}: cited doc_id '{did}' overlaps held-out eval set")
        if self.forbidden_8grams:
            overlap = _word_ngrams(q, n=self.span_len) & self.forbidden_8grams
            if overlap:
                sample = next(iter(overlap))
                raise LeakageError(f"{label}: {self.span_len}-word span overlap with held-out eval ('{sample}')")

    def check_corpus_pair(
        self,
        *,
        doc_ids: Sequence[str] = (),
        titles: Sequence[str] = (),
        texts: Sequence[str] = (),
        label: str = "corpus_pair",
    ) -> None:
        for did in doc_ids:
            if str(did).strip() in self.forbidden_doc_ids:
                raise LeakageError(f"{label}: doc_id '{did}' is in held-out eval documents")
        for title in titles:
            al = _norm_title_alias(title)
            if al and al in self.forbidden_title_aliases:
                raise LeakageError(f"{label}: title alias '{al}' overlaps held-out eval documents")
        if self.forbidden_8grams:
            for txt in texts:
                overlap = _word_ngrams(txt, n=self.span_len) & self.forbidden_8grams
                if overlap:
                    sample = next(iter(overlap))
                    raise LeakageError(f"{label}: {self.span_len}-word span overlap ('{sample}')")

    def is_doc_allowed(self, doc_id: str, title: str = "") -> bool:
        if str(doc_id).strip() in self.forbidden_doc_ids:
            return False
        al = _norm_title_alias(title)
        if al and al in self.forbidden_title_aliases:
            return False
        if self.forbidden_8grams and title:
            if _word_ngrams(title, n=self.span_len) & self.forbidden_8grams:
                return False
        return True


@dataclass
class StudyBudgetLedger:
    """Lockfile-backed ledger enforcing <= 1.0 GPU-h per run and append-only attempt spend accounting."""

    ledger_path: Path = DEFAULT_DATA_ROOT / "arm2_study_ledger.json"
    max_run_gpu_seconds: float = MAX_RUN_GPU_SECONDS
    max_total_gpu_seconds: float = MAX_ARM2_TOTAL_GPU_SECONDS

    @contextmanager
    def _locked(self, timeout_s: float = 15.0) -> Iterator[None]:
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        lock_path = self.ledger_path.with_suffix(".lock")
        deadline = time.monotonic() + timeout_s
        fd: int | None = None
        while True:
            try:
                fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, f"{os.getpid()}|{utc_now()}\n".encode("utf-8"))
                os.close(fd)
                fd = None
                break
            except FileExistsError:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Could not acquire study ledger lock: {lock_path}")
                time.sleep(0.05)
        try:
            yield
        finally:
            lock_path.unlink(missing_ok=True)

    def _load_unlocked(self) -> dict[str, Any]:
        if not self.ledger_path.is_file():
            return {"attempts": {}, "reservations": {}, "total_gpu_seconds": 0.0}
        state = read_json(self.ledger_path)
        state.setdefault("attempts", {})
        state.setdefault("reservations", {})
        return state

    def reserve_run(self, run_id: str, planned_gpu_seconds: float, *, arm: str = "arm2") -> str:
        """Atomically reserve GPU budget BEFORE CUDA initialization; returns unique `attempt_id`."""
        planned = float(planned_gpu_seconds)
        if planned <= 0.0 or not np.isfinite(planned):
            raise BudgetExceededError(f"Invalid planned_gpu_seconds={planned_gpu_seconds}")
        if planned > float(self.max_run_gpu_seconds) + 1e-6:
            raise BudgetExceededError(
                f"Run '{run_id}' planned budget {planned:.1f}s exceeds hard 1.0 GPU-h cap "
                f"({self.max_run_gpu_seconds:.1f}s)"
            )
        with self._locked():
            state = self._load_unlocked()
            committed_s = sum(float(a.get("active_gpu_seconds", 0.0)) for a in state["attempts"].values())
            reserved_s = sum(float(r.get("planned_gpu_seconds", 0.0)) for r in state["reservations"].values())
            if committed_s + reserved_s + planned > float(self.max_total_gpu_seconds) + 1e-6:
                raise BudgetExceededError(
                    f"Run '{run_id}' reservation ({planned:.1f}s) exceeds Arm 2 total cap: "
                    f"committed={committed_s:.1f}s + active_reserved={reserved_s:.1f}s + planned={planned:.1f}s "
                    f"> {self.max_total_gpu_seconds:.1f}s"
                )
            ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            attempt_id = f"{run_id}__{ts}_{os.getpid()}"
            state["reservations"][attempt_id] = {
                "run_id": run_id,
                "arm": arm,
                "pid": os.getpid(),
                "reserved_utc": utc_now(),
                "planned_gpu_seconds": round(planned, 2),
            }
            state["updated_utc"] = utc_now()
            atomic_write_json(self.ledger_path, state)
            return attempt_id

    def check_can_start(self, run_id: str, planned_gpu_seconds: float) -> None:
        """Read-only preflight check (use `reserve_run` before starting actual GPU work)."""
        planned = float(planned_gpu_seconds)
        if planned > float(self.max_run_gpu_seconds) + 1e-6:
            raise BudgetExceededError(
                f"Run '{run_id}' planned budget {planned:.1f}s exceeds hard 1.0 GPU-h cap ({self.max_run_gpu_seconds:.1f}s)"
            )
        with self._locked():
            state = self._load_unlocked()
            committed_s = sum(float(a.get("active_gpu_seconds", 0.0)) for a in state["attempts"].values())
            reserved_s = sum(float(r.get("planned_gpu_seconds", 0.0)) for r in state["reservations"].values())
            if committed_s + reserved_s + planned > float(self.max_total_gpu_seconds) + 1e-6:
                raise BudgetExceededError(
                    f"Run '{run_id}' would exceed cumulative Arm 2 budget "
                    f"({committed_s + reserved_s + planned:.1f}s > {self.max_total_gpu_seconds:.1f}s)"
                )

    def check_step_budget(self, attempt_id: str, elapsed_gpu_seconds: float, max_seconds: float | None = None) -> None:
        cap = min(
            float(self.max_run_gpu_seconds),
            float(max_seconds) if max_seconds is not None else float(self.max_run_gpu_seconds),
        )
        if float(elapsed_gpu_seconds) >= cap:
            raise BudgetExceededError(
                f"Attempt '{attempt_id}' reached active GPU budget cap ({elapsed_gpu_seconds:.1f}s >= {cap:.1f}s)"
            )

    def finalize_attempt(
        self,
        attempt_id: str,
        *,
        run_id: str,
        arm: str,
        active_gpu_seconds: float,
        wall_seconds: float,
        training_tokens: int,
        status: str,
        checkpoint_path: str = "",
        checkpoint_sha256: str = "",
        notes: str = "",
    ) -> dict[str, Any]:
        """Release reservation and append immutable attempt record (ALWAYS call inside `finally`)."""
        with self._locked():
            state = self._load_unlocked()
            state["reservations"].pop(attempt_id, None)
            state["attempts"][attempt_id] = {
                "run_id": run_id,
                "arm": arm,
                "finished_utc": utc_now(),
                "active_gpu_seconds": round(max(0.0, float(active_gpu_seconds)), 2),
                "active_gpu_hours": round(max(0.0, float(active_gpu_seconds)) / 3600.0, 5),
                "wall_seconds": round(max(0.0, float(wall_seconds)), 2),
                "training_tokens": int(training_tokens),
                "status": status,
                "checkpoint_path": checkpoint_path,
                "checkpoint_sha256": checkpoint_sha256,
                "notes": notes,
            }
            total_gpu_s = sum(float(a.get("active_gpu_seconds", 0.0)) for a in state["attempts"].values())
            state["updated_utc"] = utc_now()
            state["total_gpu_seconds"] = round(total_gpu_s, 2)
            state["total_gpu_hours"] = round(total_gpu_s / 3600.0, 5)
            atomic_write_json(self.ledger_path, state)
            return state


def require_gpu_approval(
    *,
    device: str,
    confirm_approved: bool,
    approval_receipt_path: Path | str | None = None,
    run_id: str = "",
    expected_dataset_sha256: str = "",
    allow_cpu_synthetic: bool = False,
    max_vram_gib: float = 8.0,
) -> dict[str, Any]:
    """Fail-closed GPU gate: verifies review flag, signed approval receipt, gpu_queue env, RAM & VRAM limits."""
    dev = str(device).casefold()
    if dev == "cpu" and allow_cpu_synthetic:
        return {"approved": True, "mode": "cpu_synthetic"}

    if not confirm_approved:
        raise UnapprovedTrainingError(
            "GPU training is GATED. Pass --confirm-approved-by-review AND --approval-receipt <json> "
            "ONLY after Antigravity decision-maker sign-off, clean Codex review, and gpu_queue submission."
        )
    if not approval_receipt_path:
        raise UnapprovedTrainingError(
            "Missing mandatory --approval-receipt <json> binding approved_by, plan_sha256, and dataset_sha256."
        )
    rec_p = Path(approval_receipt_path)
    if not rec_p.is_file():
        raise UnapprovedTrainingError(f"Approval receipt not found: {rec_p}")
    rec = read_json(rec_p)
    if not str(rec.get("approved_by") or "").strip():
        raise UnapprovedTrainingError("Approval receipt missing non-empty `approved_by`")
    if not TRAIN_PLAN_PATH.is_file():
        raise UnapprovedTrainingError(f"TRAIN_PLAN.md missing at {TRAIN_PLAN_PATH}")
    actual_plan_sha = file_sha256(TRAIN_PLAN_PATH)
    if str(rec.get("plan_sha256") or "") != actual_plan_sha:
        raise UnapprovedTrainingError(
            f"Approval receipt plan_sha256 mismatch ({str(rec.get('plan_sha256'))[:12]} != {actual_plan_sha[:12]})"
        )
    if expected_dataset_sha256 and str(rec.get("dataset_sha256") or "") != expected_dataset_sha256:
        raise UnapprovedTrainingError("Approval receipt dataset_sha256 does not match target dataset")
    if run_id and rec.get("run_id") and str(rec["run_id"]) != run_id:
        raise UnapprovedTrainingError(f"Approval receipt run_id {rec['run_id']!r} != {run_id!r}")
    if not (os.environ.get("ASTRA_GPU_QUEUE_ACTIVE") == "1" or os.environ.get("GPU_QUEUE_JOB_ID")):
        raise UnapprovedTrainingError(
            "Refusing direct GPU launch outside gpu_queue (ASTRA_GPU_QUEUE_ACTIVE=1 / GPU_QUEUE_JOB_ID not set)."
        )

    # Enforce host RAM admission (<= 50 GB) and VRAM cap (<= 8 GiB) before CUDA work.
    check_ram_guard(declared_additional_gb=4.0, admission=True)
    if dev.startswith("cuda"):
        try:
            import torch

            if torch.cuda.is_available():
                dev_idx = 0
                if ":" in dev:
                    dev_idx = int(dev.split(":", 1)[1])
                total_gib = torch.cuda.get_device_properties(dev_idx).total_memory / (1024.0**3)
                frac = min(0.95, max(0.05, float(max_vram_gib) / max(total_gib, 1.0)))
                torch.cuda.set_per_process_memory_fraction(frac, device=dev_idx)
        except Exception as exc:
            raise RuntimeError(f"Failed to enforce {max_vram_gib} GiB CUDA memory cap: {exc}") from exc
    return rec


def _resolve_physical_gpu_id(device: str = "cuda:0") -> str:
    logical = 0
    if ":" in str(device):
        try:
            logical = int(str(device).split(":", 1)[1])
        except ValueError:
            logical = 0
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if vis:
        parts = [p.strip() for p in vis.split(",") if p.strip()]
        if 0 <= logical < len(parts):
            return parts[logical]
    return str(logical)


def query_gpu_temp_c(device: str = "cuda:0") -> float | None:
    gpu_id = _resolve_physical_gpu_id(device)
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "-i", gpu_id, "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            timeout=3,
            text=True,
        ).strip()
        if not out:
            return None
        val = float(out.splitlines()[0].strip())
        return val if np.isfinite(val) else None
    except Exception:
        return None


def thermal_pace(
    *,
    device: str = "cuda:0",
    pause_c: float = 88.0,
    resume_c: float = 83.0,
    kill_c: float = 95.0,
    poll_s: float = 5.0,
    fail_closed: bool = True,
    temp_fn=None,
) -> float:
    """Enforce mandatory thermal guard (pause 88 C, resume 83 C, abort 95 C) — FAILS CLOSED on missing telemetry."""
    reader = temp_fn if temp_fn is not None else (lambda: query_gpu_temp_c(device))
    temp = reader()
    if temp is None or not np.isfinite(temp):
        if fail_closed:
            raise RuntimeError(f"Thermal fail-closed abort: GPU telemetry unavailable for {device}")
        return -1.0
    if temp >= kill_c:
        raise RuntimeError(f"Thermal abort: GPU temperature {temp:.1f} C >= {kill_c:.1f} C")
    if temp >= pause_c:
        while temp > resume_c:
            if temp >= kill_c:
                raise RuntimeError(f"Thermal abort while cooling: {temp:.1f} C >= {kill_c:.1f} C")
            time.sleep(poll_s)
            temp = reader()
            if temp is None or not np.isfinite(temp):
                raise RuntimeError(f"Thermal fail-closed abort during cooldown: telemetry lost for {device}")
    return float(temp)


def atomic_save_torch_checkpoint(
    path: Path | str,
    payload: Mapping[str, Any],
    *,
    metadata: Mapping[str, Any] | None = None,
) -> str:
    """Atomically write a PyTorch checkpoint + sidecar `.sha256` & `.meta.json`."""
    import torch

    ckpt_path = Path(path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = ckpt_path.with_name(f".{ckpt_path.name}.{os.getpid()}.tmp")
    try:
        torch.save(dict(payload), tmp_path)
        os.replace(tmp_path, ckpt_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    digest = file_sha256(ckpt_path)
    sha_tmp = ckpt_path.with_name(f".{ckpt_path.name}.{os.getpid()}.sha.tmp")
    sha_path = ckpt_path.with_suffix(ckpt_path.suffix + ".sha256")
    try:
        sha_tmp.write_text(f"{digest}  {ckpt_path.name}\n", encoding="utf-8")
        os.replace(sha_tmp, sha_path)
    finally:
        if sha_tmp.exists():
            sha_tmp.unlink(missing_ok=True)

    if metadata is not None:
        meta_obj = dict(metadata)
        meta_obj["checkpoint_sha256"] = digest
        meta_obj["checkpoint_path"] = str(ckpt_path.resolve())
        atomic_write_json(ckpt_path.with_suffix(".meta.json"), meta_obj)
    return digest


def verified_load_torch_checkpoint(
    path: Path | str,
    *,
    expected_sha256: str,
    map_location: str = "cpu",
) -> dict[str, Any]:
    """Single-read SHA-256 verification BEFORE `torch.load(BytesIO, weights_only=True)` (zero TOCTOU)."""
    import torch

    exp = str(expected_sha256 or "").strip().split()[0] if str(expected_sha256 or "").strip() else ""
    if not exp:
        raise ValueError("Refusing to load checkpoint without explicit non-empty expected_sha256")
    ckpt_path = Path(path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint missing: {ckpt_path}")
    raw = ckpt_path.read_bytes()
    actual = sha256(raw).hexdigest()
    if actual != exp:
        raise ValueError(f"Checkpoint SHA-256 mismatch for {ckpt_path}: {actual[:16]} != {exp[:16]}")
    return dict(torch.load(io.BytesIO(raw), map_location=map_location, weights_only=True))


def verify_wsp_parity(
    model_proj_fn,
    wsp_W: np.ndarray,
    *,
    test_queries: np.ndarray | None = None,
    n_samples: int = 16,
    seed: int = 20261201,
    atol: float = 1e-5,
) -> float:
    """Assert step-0 Arm 2(c) model matches closed-form Arm 1(a) WSP projection strictly (`< atol`, finite)."""
    import torch

    if test_queries is not None and test_queries.size > 0:
        q_np = np.asarray(test_queries, dtype=np.float32)
    else:
        rng = np.random.default_rng(seed)
        d = int(wsp_W.shape[0])
        q_np = rng.standard_normal((n_samples, d)).astype(np.float32)
    q_np = q_np / np.maximum(np.linalg.norm(q_np, axis=1, keepdims=True), 1e-8)
    if not bool(np.all(np.isfinite(q_np))) or not bool(np.all(np.isfinite(wsp_W))):
        raise AssertionError("Non-finite input in verify_wsp_parity")

    wsp_out = q_np @ wsp_W.astype(np.float32)
    wsp_out /= np.maximum(np.linalg.norm(wsp_out, axis=1, keepdims=True), 1e-8)

    with torch.no_grad():
        mod_out = model_proj_fn(torch.from_numpy(q_np)).detach().cpu().numpy()
    if not bool(np.all(np.isfinite(mod_out))) or not bool(np.all(np.isfinite(wsp_out))):
        raise AssertionError("Non-finite output in step-0 Arm 2(c) WSP parity check")
    max_diff = float(np.max(np.abs(mod_out - wsp_out)))
    if not np.isfinite(max_diff) or max_diff >= atol:
        raise AssertionError(f"Step-0 Arm 2(c) WSP parity check FAILED: max_abs_diff={max_diff:.3e} >= {atol:.1e}")
    return max_diff
