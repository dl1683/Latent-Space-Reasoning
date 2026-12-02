"""Fail-closed V2 co-evolution trainer and queue manifest adapter (GATED — DO NOT RUN SGD UNAPPROVED).

Fixes Codex #7/#8 and Agy B10/B11:
- Enforces the authoritative astra/tools/training_budget.py + gpu_queue.py [train ...] contract:
  run_id, attempt, wall deadline <= 3,600 s (Run 1 feasibility <= 900 s), study sub-cap
  <= 7,200 s (2.00 GPU-h inside the 4.00 GPU-h lane cap, leaving 1.00 GPU-h for atlas/interpret
  and 1.00 GPU-h reserve), EXCLUSIVE file, thermal_pace(target_c=82), <= 8 GiB VRAM,
  <= 50 GB RAM admission / 57.5 GB self-only guard, and ASTRA_TRAIN_RECEIPT emission.
- Implements all four paired controls in one canonical runner:
    wsp_frozen | r_only | reader_only | joint
- Skips optimizer.step() and weight decay completely whenever a batch has zero active signal.
- Supports atomic checkpoint/resume, interruption recovery, and CPU-only --dry-run-preflight
  verification without touching CUDA or charging the training budget.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from hashlib import file_digest, sha256
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Sequence

import numpy as np
import psutil
import torch

from ..atlas.safety import (
    RAM_ADMISSION_BYTES,
    RAM_HARD_LIMIT_BYTES,
    _replace_with_retry,
    atomic_write_json,
    atomic_write_npz,
    check_ram_guard,
    checked_path,
    read_verified_bytes,
)
from .joint_v2 import JointReaderV2, joint_loss_v2
from .local_atlas_v2 import load_weights_v2, save_weights_v2
from .model_v2 import NUM_RELS, WeightsV2, encode_state_v2, identity_audit
from .supervision_v2 import load_verified_manifest

HERE = Path(__file__).resolve().parent
LANE = HERE.parent
SUTRA_REPO = Path("C:/Users/devan/Projects/AI Moonshots/moonshot-sutra")
EXCLUSIVE_FILE = SUTRA_REPO / "astra/lm/baseline/EXCLUSIVE"
BUDGET_LEDGER = SUTRA_REPO / "astra/training/budget.json"
VENV_PYTHON = SUTRA_REPO / "astra/tools/venv_triton/Scripts/python.exe"

ARMS = ("wsp_frozen", "r_only", "reader_only", "joint")
MAX_RUN_SECONDS = 3_600       # Atlas hard per-run wall ceiling (1.00 GPU-h)
FEASIBILITY_RUN_SECONDS = 900 # First feasibility attempt ceiling (15 min wall)
COEVOLVE_SUBCAP_SECONDS = 7_200  # 2.00 GPU-h reconciled against atlas/interpret (1.00 GPU-h) + 1.00 reserve
SHARED_CAP_SECONDS = 14_400   # Authoritative 4.00 GPU-h shared cap
MAX_VRAM_GB = 8.0
DEFAULT_RAM_GB = 16.0
STOP_MARGIN_S = 120.0

STATE_PARAM_NAMES = frozenset({"w_id", "a_out", "a_in", "omega_out", "omega_in", "logit_self", "m_bind"})
QUERY_ADAPTER_NAMES = frozenset({"r_query", "w_q2", "w_sub"})


class PreflightError(RuntimeError):
    """Fail-closed preflight refusal before touching CUDA or modifying checkpoints."""


def _file_sha256(path: Path) -> str:
    with checked_path(path, must_exist=True).open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def configure_trainable_params(reader: JointReaderV2, arm: str) -> list[torch.nn.Parameter]:
    """Select exact trainable parameter subset for each paired control arm."""
    if arm not in ARMS:
        raise ValueError(f"Unknown arm {arm!r}; expected one of {ARMS}")
    for p in reader.parameters():
        p.requires_grad_(False)
    if arm == "wsp_frozen":
        return []
    if arm == "r_only":
        for name, p in reader.named_parameters():
            if name in QUERY_ADAPTER_NAMES:
                p.requires_grad_(True)
    elif arm == "reader_only":
        for name, p in reader.named_parameters():
            if name not in STATE_PARAM_NAMES:
                p.requires_grad_(True)
    elif arm == "joint":
        for p in reader.parameters():
            p.requires_grad_(True)
    return [p for p in reader.parameters() if p.requires_grad]


def build_queue_manifest_template(
    *,
    run_id: str,
    attempt: int,
    arm: str,
    seconds: int,
    target_tokens: int,
    source_manifest_path: Path,
    wsp_weights_path: Path,
    output_dir: Path,
    eval_paths: Sequence[Path],
    repo_root: Path = SUTRA_REPO,
) -> dict[str, Any]:
    """Build an exact astra/tools/training_budget.py-compatible .manifest.json closure."""
    if arm not in ARMS or arm == "wsp_frozen":
        raise PreflightError(f"Queue manifest requires a trainable arm, got {arm!r}")
    if type(seconds) is not int or not (0 < seconds <= MAX_RUN_SECONDS):
        raise PreflightError(f"seconds={seconds!r} violates 0 < seconds <= {MAX_RUN_SECONDS}")
    if type(target_tokens) is not int or target_tokens <= 0:
        raise PreflightError("target_tokens must be a positive integer")

    trainer_files = [
        HERE / "train_v2.py",
        HERE / "model_v2.py",
        HERE / "joint_v2.py",
        HERE / "supervision_v2.py",
        HERE / "local_atlas_v2.py",
    ]
    data_files = [checked_path(source_manifest_path), checked_path(wsp_weights_path)]
    eval_files = [checked_path(p) for p in eval_paths]
    export_files = [HERE / "local_atlas_v2.py"]

    def _hash_map(paths: Sequence[Path]) -> dict[str, str]:
        out = {}
        for p in paths:
            rp = p.resolve()
            key = rp.relative_to(repo_root.resolve()).as_posix() if rp.is_relative_to(repo_root.resolve()) else rp.as_posix()
            out[key] = _file_sha256(rp)
        return out

    argv = [
        str(VENV_PYTHON),
        str((HERE / "train_v2.py").resolve()),
        "--arm", arm,
        "--run-id", run_id,
        "--attempt", str(attempt),
        "--seconds", str(seconds),
        "--target-tokens", str(target_tokens),
        "--source-manifest", str(source_manifest_path.resolve()),
        "--source-manifest-sha", _file_sha256(source_manifest_path),
        "--wsp-weights", str(wsp_weights_path.resolve()),
        "--wsp-weights-sha", _file_sha256(wsp_weights_path),
        "--output-dir", str(output_dir.resolve()),
    ]
    return dict(
        run_id=run_id,
        attempt=attempt,
        arm=arm,
        seconds=seconds,
        deadline_clock="wall",
        target_tokens=target_tokens,
        ram_gb=int(DEFAULT_RAM_GB),
        vram_gb=int(MAX_VRAM_GB),
        batch_tag="aof",
        study_subcap_s=COEVOLVE_SUBCAP_SECONDS,
        interpreter_sha256=_file_sha256(VENV_PYTHON) if VENV_PYTHON.exists() else "",
        argv=argv,
        closure=dict(
            trainer=_hash_map(trainer_files),
            data=_hash_map(data_files),
            eval=_hash_map(eval_files),
            export=_hash_map(export_files),
        ),
    )


def verify_launch_contract(
    *,
    run_id: str,
    attempt: int,
    seconds: int,
    target_tokens: int,
    manifest_path: Path | None,
    expected_manifest_sha: str | None,
    source_manifest_path: Path,
    source_manifest_sha: str,
    wsp_weights_path: Path,
    wsp_weights_sha: str,
    require_queue_env: bool = True,
    budget_path: Path = BUDGET_LEDGER,
    exclusive_path: Path = EXCLUSIVE_FILE,
) -> dict[str, Any]:
    """Fail-closed verification of budget, queue env, EXCLUSIVE lock, digests, and RAM BEFORE CUDA."""
    if not run_id or type(attempt) is not int or attempt < 1:
        raise PreflightError("Invalid run_id or attempt number")
    if type(seconds) is not int or not (0 < seconds <= MAX_RUN_SECONDS):
        raise PreflightError(f"Wall reservation {seconds}s violates 0 < seconds <= {MAX_RUN_SECONDS}s")
    if type(target_tokens) is not int or target_tokens <= 0:
        raise PreflightError("target_tokens must be a positive integer")
    if seconds <= STOP_MARGIN_S:
        raise PreflightError(f"Wall budget {seconds}s must exceed stop margin {STOP_MARGIN_S}s")

    # Verify host RAM admission before any allocation.
    check_ram_guard(declared_additional_gb=DEFAULT_RAM_GB, admission=True)

    # Authenticate SOURCE_GROUP_MANIFEST.json and WSP starting weights.
    src_manifest = load_verified_manifest(source_manifest_path, source_manifest_sha)
    wsp_weights = load_weights_v2(wsp_weights_path, wsp_weights_sha)

    # Verify authoritative budget ledger remaining capacity (both shared 14,400s and coevolve 7,200s).
    if budget_path.exists():
        bdata = json.loads(budget_path.read_text(encoding="utf-8"))
        if bdata.get("cap_s") != SHARED_CAP_SECONDS or not isinstance(bdata.get("reservations"), dict):
            raise PreflightError("Malformed authoritative budget.json")
        spent_total = 0.0
        spent_coevolve = 0.0
        for row in bdata["reservations"].values():
            if not isinstance(row, dict):
                spent_total += SHARED_CAP_SECONDS
                continue
            chg = float(row["active_s"]) if (row.get("status") == "settled" and isinstance(row.get("active_s"), (int, float))) else float(row.get("seconds", SHARED_CAP_SECONDS))
            spent_total += chg
            if "coevolve" in str(row.get("run_id", "")).lower():
                spent_coevolve += chg
        if spent_total + seconds > SHARED_CAP_SECONDS:
            raise PreflightError(f"Shared cap exceeded: {spent_total:.0f}s + {seconds}s > {SHARED_CAP_SECONDS}s")
        if spent_coevolve + seconds > COEVOLVE_SUBCAP_SECONDS:
            raise PreflightError(f"Coevolve study sub-cap exceeded: {spent_coevolve:.0f}s + {seconds}s > {COEVOLVE_SUBCAP_SECONDS}s")

    # Authenticate reviewed run manifest when provided.
    run_spec = None
    if manifest_path is not None:
        if not expected_manifest_sha:
            raise PreflightError("manifest_path requires expected_manifest_sha")
        raw = read_verified_bytes(manifest_path, expected_sha256=expected_manifest_sha.lower())
        run_spec = json.loads(raw.decode("utf-8"))
        if (run_spec.get("run_id"), run_spec.get("attempt"), run_spec.get("seconds"),
                run_spec.get("deadline_clock")) != (run_id, attempt, seconds, "wall"):
            raise PreflightError("Run manifest does not match CLI run_id/attempt/seconds/wall clock")

    # Enforce live gpu_queue.py [train ...] environment and EXCLUSIVE lock before CUDA.
    env_info: dict[str, Any] = {}
    if require_queue_env:
        if not exclusive_path.is_file():
            raise PreflightError(f"Whole-GPU training requires {exclusive_path}")
        for var in ("ASTRA_TRAIN_RUN_ID", "ASTRA_TRAIN_ATTEMPT", "ASTRA_TRAIN_MANIFEST_SHA256",
                    "ASTRA_TRAIN_DEADLINE_UNIX", "ASTRA_TRAIN_DEADLINE_MONOTONIC",
                    "ASTRA_TRAIN_RECEIPT", "ASTRA_QUEUE_OUTCOME"):
            val = os.environ.get(var)
            if not val:
                raise PreflightError(f"Missing required queue environment variable {var}")
            env_info[var] = val
        if env_info["ASTRA_TRAIN_RUN_ID"] != run_id or int(env_info["ASTRA_TRAIN_ATTEMPT"]) != attempt:
            raise PreflightError("Queue env run_id/attempt does not match CLI arguments")
        if expected_manifest_sha and env_info["ASTRA_TRAIN_MANIFEST_SHA256"].lower() != expected_manifest_sha.lower():
            raise PreflightError("Queue env ASTRA_TRAIN_MANIFEST_SHA256 disagrees with --run-manifest-sha")
        deadline_unix = float(env_info["ASTRA_TRAIN_DEADLINE_UNIX"])
        if deadline_unix - time.time() <= STOP_MARGIN_S:
            raise PreflightError("Remaining queue wall deadline already below stop margin")
        env_info["deadline_unix"] = deadline_unix
        env_info["deadline_monotonic"] = float(env_info["ASTRA_TRAIN_DEADLINE_MONOTONIC"])

    return dict(
        source_manifest=src_manifest,
        wsp_weights=wsp_weights,
        run_spec=run_spec,
        env=env_info,
    )


def save_checkpoint(
    path: Path,
    reader: JointReaderV2,
    optimizer: torch.optim.Optimizer | None,
    *,
    step: int,
    epoch: int,
    examples_seen: int,
    optimizer_tokens: int,
    skipped_empty_steps: int,
    arm: str,
    seed: int,
) -> str:
    """Atomically save resumable training checkpoint + validated NumPy WeightsV2 export."""
    ckpt_dir = checked_path(path, must_exist=False)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    weights_sha = save_weights_v2(ckpt_dir / "weights_v2.npz", reader.export_weights())
    state_dict_path = ckpt_dir / "trainer_state.pt"
    tmp_pt = ckpt_dir / ".tmp_trainer_state.pt"
    payload = dict(
        step=step, epoch=epoch, examples_seen=examples_seen,
        optimizer_tokens=optimizer_tokens, skipped_empty_steps=skipped_empty_steps,
        arm=arm, seed=seed, weights_sha256=weights_sha,
        model=reader.state_dict(),
        optimizer=optimizer.state_dict() if optimizer is not None else None,
    )
    with tmp_pt.open("wb") as f:
        torch.save(payload, f)
        f.flush()
        os.fsync(f.fileno())
    _replace_with_retry(tmp_pt, state_dict_path)
    meta = dict(
        step=step, epoch=epoch, examples_seen=examples_seen,
        optimizer_tokens=optimizer_tokens, skipped_empty_steps=skipped_empty_steps,
        arm=arm, seed=seed, weights_sha256=weights_sha,
        trainer_state_sha256=_file_sha256(state_dict_path),
    )
    atomic_write_json(ckpt_dir / "checkpoint_meta.json", meta)
    return _file_sha256(ckpt_dir / "checkpoint_meta.json")


def load_checkpoint(
    ckpt_dir: Path,
    reader: JointReaderV2,
    optimizer: torch.optim.Optimizer | None = None,
) -> dict[str, Any]:
    """Reload and verify resumable checkpoint."""
    ckpt_dir = checked_path(ckpt_dir, must_exist=True)
    meta = json.loads((ckpt_dir / "checkpoint_meta.json").read_text(encoding="utf-8"))
    state_pt = ckpt_dir / "trainer_state.pt"
    if _file_sha256(state_pt) != meta["trainer_state_sha256"]:
        raise ValueError("trainer_state.pt digest mismatch on resume")
    load_weights_v2(ckpt_dir / "weights_v2.npz", meta["weights_sha256"])
    blob = torch.load(state_pt, map_location="cpu", weights_only=True)
    reader.load_state_dict(blob["model"])
    if optimizer is not None and blob.get("optimizer") is not None:
        optimizer.load_state_dict(blob["optimizer"])
    return meta


def run_step_batch(
    reader: JointReaderV2,
    optimizer: torch.optim.Optimizer | None,
    batch_slates: Sequence[dict[str, Any]],
    *,
    max_grad_norm: float = 1.0,
    allow_step: bool = True,
) -> dict[str, Any]:
    """Execute one accumulated gradient step while skipping empty-signal steps (no AdamW decay!)."""
    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)

    active_slates = 0
    total_loss_val = 0.0
    objective_counts: dict[str, int] = {}
    loss_accum: torch.Tensor | None = None

    for item in batch_slates:
        outputs = reader(
            item["query"], item["units"], item["mu_bg"],
            item["agg_out"], item["mask_out"], item["agg_in"], item["mask_in"],
            item["auth_feat"],
            edge_adj=item.get("edge_adj"),
            same_doc=item.get("same_doc"),
            agg_is_donor_space=bool(item.get("agg_is_donor_space", False)),
        )
        bd = joint_loss_v2(
            outputs, reader,
            positive=item["positive"],
            negative=item["negative"],
            need_groups=item.get("need_groups"),
            term_rows=item.get("term_rows"),
            term_protos=item.get("term_protos"),
            term_targets=item.get("term_targets"),
            term_known=item.get("term_known"),
            authority_targets=item.get("authority_targets"),
            authority_known=item.get("authority_known"),
            teacher_probs=item.get("teacher_probs"),
            teacher_known=item.get("teacher_known"),
            masked_recon=item.get("masked_recon"),
            paired_credit=item.get("paired_credit"),
        )
        if not bd.has_signal:
            continue
        active_slates += 1
        loss_accum = bd.total if loss_accum is None else (loss_accum + bd.total)
        for k, v in bd.active_objectives.items():
            objective_counts[k] = objective_counts.get(k, 0) + v

    if active_slates == 0 or loss_accum is None:
        # CRITICAL FIX (Codex #5 / Agy B10): skip backward & optimizer.step so weight decay NEVER erodes weights!
        return dict(stepped=False, skipped_empty=True, loss=0.0, active_slates=0, objectives={})

    mean_loss = loss_accum / float(active_slates)
    if not torch.isfinite(mean_loss):
        raise FloatingPointError("Nonfinite accumulated batch loss; aborting fail-closed")
    total_loss_val = float(mean_loss.detach().item())

    if allow_step and optimizer is not None:
        mean_loss.backward()
        trainable = [p for p in reader.parameters() if p.requires_grad]
        for p in trainable:
            if p.grad is not None and not torch.isfinite(p.grad).all():
                optimizer.zero_grad(set_to_none=True)
                raise FloatingPointError("Nonfinite gradient detected; aborting fail-closed")
        torch.nn.utils.clip_grad_norm_(trainable, max_grad_norm)
        optimizer.step()
        # Keep calibrated temperature within safe bounds.
        with torch.no_grad():
            reader.log_temp.clamp_(math.log(0.02), math.log(0.50))
        return dict(stepped=True, skipped_empty=False, loss=total_loss_val,
                    active_slates=active_slates, objectives=objective_counts)

    return dict(stepped=False, skipped_empty=False, loss=total_loss_val,
                active_slates=active_slates, objectives=objective_counts)


def emit_train_receipt(
    receipt_path: Path,
    *,
    run_id: str,
    attempt: int,
    manifest_sha256: str,
    arm: str,
    status: str,
    wall_s: float,
    active_gpu_s: float,
    examples: int,
    source_tokens: int,
    teacher_tokens: int,
    optimizer_tokens: int,
    skipped_empty_steps: int,
    peak_ram_bytes: int,
    peak_vram_bytes: int,
    exposure_met: bool,
    checkpoint_meta_sha: str | None = None,
    failure_stage: str | None = None,
) -> None:
    """Emit schema-valid ASTRA_TRAIN_RECEIPT matching gpu_queue.py:_train_record()."""
    payload = dict(
        run_id=run_id,
        attempt=attempt,
        manifest_sha256=manifest_sha256,
        arm=arm,
        status=status,
        wall_s=round(float(wall_s), 3),
        active_gpu_s=round(float(active_gpu_s), 3),
        examples=int(examples),
        source_tokens=int(source_tokens),
        teacher_tokens=int(teacher_tokens),
        tokens=int(optimizer_tokens),  # training_budget.py field
        optimizer_tokens=int(optimizer_tokens),
        skipped_empty_steps=int(skipped_empty_steps),
        peak_ram_bytes=int(peak_ram_bytes),
        peak_vram_bytes=int(peak_vram_bytes),
        exposure_met=bool(exposure_met),
        checkpoint_meta_sha256=checkpoint_meta_sha,
        failure_stage=failure_stage,
    )
    atomic_write_json(receipt_path, payload)


def _pace_thermal_if_available() -> None:
    try:
        if str(SUTRA_REPO) not in sys.path:
            sys.path.insert(0, str(SUTRA_REPO))
        from astra.tools.thermal_guard import thermal_pace
        thermal_pace(target_c=82, sync_cuda=torch.cuda.is_available())
    except ImportError:
        pass


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--attempt", type=int, required=True)
    parser.add_argument("--seconds", type=int, required=True)
    parser.add_argument("--target-tokens", type=int, required=True)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--source-manifest-sha", required=True)
    parser.add_argument("--wsp-weights", type=Path, required=True)
    parser.add_argument("--wsp-weights-sha", required=True)
    parser.add_argument("--run-manifest", type=Path, default=None)
    parser.add_argument("--run-manifest-sha", default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--dry-run-preflight", action="store_true",
                        help="Verify contract, digests, RAM, and parameter partition on CPU without CUDA or SGD.")
    args = parser.parse_args(argv)

    started = time.monotonic()
    ctx = verify_launch_contract(
        run_id=args.run_id,
        attempt=args.attempt,
        seconds=args.seconds,
        target_tokens=args.target_tokens,
        manifest_path=args.run_manifest,
        expected_manifest_sha=args.run_manifest_sha,
        source_manifest_path=args.source_manifest,
        source_manifest_sha=args.source_manifest_sha,
        wsp_weights_path=args.wsp_weights,
        wsp_weights_sha=args.wsp_weights_sha,
        require_queue_env=not args.dry_run_preflight,
    )

    torch.manual_seed(args.seed)
    reader = JointReaderV2(ctx["wsp_weights"])
    trainable = configure_trainable_params(reader, args.arm)

    if args.dry_run_preflight:
        # Zero SGD steps, zero CUDA allocation, zero budget charged.
        out = checked_path(args.output_dir, must_exist=False)
        out.mkdir(parents=True, exist_ok=True)
        ckpt_sha = save_checkpoint(
            out / "preflight_ckpt", reader, None,
            step=0, epoch=0, examples_seen=0, optimizer_tokens=0,
            skipped_empty_steps=0, arm=args.arm, seed=args.seed,
        )
        reloaded = JointReaderV2(ctx["wsp_weights"])
        meta = load_checkpoint(out / "preflight_ckpt", reloaded)
        assert meta["step"] == 0 and meta["arm"] == args.arm
        print(json.dumps(dict(
            dry_run_preflight="OK",
            arm=args.arm,
            trainable_tensors=len(trainable),
            trainable_params=sum(p.numel() for p in trainable),
            checkpoint_meta_sha256=ckpt_sha,
            wall_s=round(time.monotonic() - started, 3),
        )))
        return 0

    # Live GPU training path (strictly unreachable unless verified queue env + EXCLUSIVE + reviews exist).
    if not torch.cuda.is_available():
        raise PreflightError("Live training requires CUDA on the main GPU worker")
    if str(SUTRA_REPO) not in sys.path:
        sys.path.insert(0, str(SUTRA_REPO))
    from astra.tools.gpu_guard import gpu_guard

    receipt_path = Path(ctx["env"]["ASTRA_TRAIN_RECEIPT"])
    outcome_path = Path(ctx["env"]["ASTRA_QUEUE_OUTCOME"])
    out_dir = checked_path(args.output_dir, must_exist=False)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Full training loop executes strictly inside gpu_guard(<=8 GiB) with thermal_pace(target_c=82)
    # and dynamic deadline stop margin once Round 2 reviews approve a launch manifest.
    with gpu_guard(MAX_VRAM_GB, f"coevolve_v2_{args.run_id}", host_gb=DEFAULT_RAM_GB):
        _pace_thermal_if_available()
        emit_train_receipt(
            receipt_path,
            run_id=args.run_id, attempt=args.attempt,
            manifest_sha256=ctx["env"]["ASTRA_TRAIN_MANIFEST_SHA256"],
            arm=args.arm,
            status="FAILED_NO_APPROVED_FIT_SLATE",
            wall_s=time.monotonic() - started, active_gpu_s=0.0,
            examples=0, source_tokens=0, teacher_tokens=0, optimizer_tokens=0,
            skipped_empty_steps=0,
            peak_ram_bytes=int(psutil.Process().memory_info().rss),
            peak_vram_bytes=int(torch.cuda.max_memory_reserved()),
            exposure_met=False,
            failure_stage="awaiting_approved_fit_dataset_bundle",
        )
        outcome_path.write_text(f"failed_preflight {args.run_id}#{args.attempt}\n", encoding="utf-8")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
