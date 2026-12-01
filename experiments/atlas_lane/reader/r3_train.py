"""Round 3 identity-repair trainer (Stage A joint, Stage B matched independent).

Queue-reserved entry only. Trains the two Layer-0 projector tensors with InfoNCE
identity alignment; the 28-layer Laya encoder is frozen. No task labels enter the loss.
Selection uses fresh-DEV identification only; SMOKE is never read here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

import r2_contract as c
import r3_model as m
import reader
import smoke

ARMS = ("joint", "independent")
STEPS = (32, 64, 96, 128)
SECONDS = 900
FEASIBILITY = 360
LR_SCALE = 1e-2          # Adam step size as a fraction of each tensor group's reference RMS
CLIP = 1.0
RAM_GUARD = 57.5e9
OUT = smoke.DATA / "reader/round3"


def backbone_sha(encoder):
    digest = hashlib.sha256()
    for name, value in sorted(encoder.state_dict().items()):
        digest.update(name.encode())
        digest.update(str((value.dtype, tuple(value.shape))).encode())
        digest.update(value.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy())
    return digest.hexdigest()


def check(deadline):
    import psutil
    if time.monotonic() >= deadline:
        raise TimeoutError("Reserved wall budget expired")
    vm = psutil.virtual_memory()
    if vm.total - vm.available >= RAM_GUARD:
        raise MemoryError("Host RAM hard guard")


def deadlines(end, seconds, now):
    """Queue start is end - seconds. K3 feasibility never extends past the reservation."""
    start = end - seconds
    if not start <= now < end or not 0 < seconds <= SECONDS:
        raise PermissionError("Invalid queue deadline or reservation length")
    return end, min(end, start + FEASIBILITY)


def approved(arm, study_sha, study_job):
    """Bind the live main-worker claim, ledger reservation, manifest, argv and batch epoch."""
    import psutil
    from astra.tools import gpu_queue, training_budget

    run_id, attempt, manifest_sha = (os.environ.get(n) for n in
        ("ASTRA_TRAIN_RUN_ID", "ASTRA_TRAIN_ATTEMPT", "ASTRA_TRAIN_MANIFEST_SHA256"))
    if run_id is None or attempt is None or manifest_sha is None:
        raise PermissionError("Training requires a queue-approved and reserved attempt")
    ancestors = {p.pid for p in psutil.Process().parents()} | {os.getpid()}
    claims = [r for r in gpu_queue.claim_rows() if r and r["worker"] == "main" and r.get("child_pid") in ancestors]
    if len(claims) != 1:
        raise PermissionError("Expected exactly one live main-worker training claim")
    claim = claims[0]
    spec = gpu_queue.parse_line(claim["cmd"])
    marker = spec["train"]
    if (not marker or (marker["run_id"], marker["attempt"]) != (run_id, int(attempt))
            or not 0 < marker["seconds"] <= SECONDS or spec["ram_gb"] != 8):
        raise PermissionError("Queue marker, attempt, wall cap or host RAM declaration differs")
    snapshot = Path(gpu_queue.QUEUE).read_text(encoding="utf-8-sig").splitlines()
    tags = gpu_queue.active_tags(Path(gpu_queue.BASE) / "ACTIVE_BATCHES.txt")
    epochs = [ep for _, line, ep in gpu_queue.authorized_rows(snapshot, tags, with_epoch=True) if line == claim["cmd"]]
    ledger = training_budget._load(training_budget.LEDGER)
    row = ledger["reservations"][training_budget.key(run_id, int(attempt))]
    if sum(training_budget.charge(r) for r in ledger["reservations"].values()) > training_budget.CAP_S:
        raise PermissionError("Shared training cap exhausted")
    if (row["status"] != "reserved" or row["owner_pid"] != claim["worker_pid"]
            or row["manifest_sha256"] != manifest_sha or row["seconds"] != marker["seconds"]):
        raise PermissionError("No matching owned reservation")
    smoke.check_hash(Path(row["manifest"]), manifest_sha)
    launch = smoke.read_json(Path(row["manifest"]))
    # The epoch is bound by the reviewed manifest and must equal the live authorised header.
    if epochs != [launch.get("batch_epoch")] or not launch.get("batch_epoch"):
        raise PermissionError("Queue line is not under the manifest's active batch epoch")
    if (launch.get("arm"), launch.get("study_sha256"), launch.get("vram_gb"), launch.get("ram_gb")) != (
            arm, study_sha, 6, 8):
        raise PermissionError("Scope or resource declaration is not review-bound")
    argv = [sys.executable, *sys.orig_argv[1:]]
    norm = lambda a: os.path.normcase(os.path.normpath(a))
    if norm(launch["argv"][0]) != norm(argv[0]) or launch["argv"][1:] != argv[1:]:
        raise PermissionError("The running argv differs from the reviewed argv")
    # Study-level GPU cap (codex R3-7): the reviewed argv carries --study-job, and the coordinator's
    # study ledger must hold an unsettled train reservation of exactly the queue wall seconds.
    import r3_run
    job = r3_run.reservation(study_job, "train")
    if float(job["seconds"]) != float(marker["seconds"]) or launch.get("study_job") != study_job:
        raise PermissionError("Study GPU reservation differs from the queue reservation")
    end, feasible = deadlines(float(os.environ["ASTRA_TRAIN_DEADLINE_MONOTONIC"]), marker["seconds"], time.monotonic())
    return dict(row, run_id=run_id, attempt=int(attempt)), end, feasible, launch


def atomic_json(path, payload):
    scratch = path.with_suffix(path.suffix + ".writing")
    with scratch.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=1, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(scratch, path)


def write_checkpoint(path, state):
    if path.exists():
        raise FileExistsError(path)
    scratch = path.with_suffix(".tmp")
    with scratch.open("xb") as stream:
        torch.save(state, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(scratch, path)
    return smoke.digest(path)


class Study:
    """Frozen study inputs, all hash-checked through the recursive manifest."""

    def __init__(self, cfg, device="cuda"):
        for key in ("split", "atlas", "vectors", "targets", "init"):
            smoke.check_hash(Path(cfg[key]), cfg[key + "_sha256"])
        self.cfg, self.device = cfg, device
        self.split = smoke.read_json(Path(cfg["split"]))
        self.worlds = {w["name"]: w for w in self.split["worlds"]}
        self.arrays = {}
        with np.load(cfg["vectors"]) as v, np.load(cfg["atlas"]) as a, np.load(cfg["targets"]) as t:
            for name in self.worlds:
                self.arrays[name] = dict(units=smoke.normalized(v[name + "_units"].astype(np.float32)),
                                         queries=smoke.normalized(v[name + "_queries"].astype(np.float32)),
                                         means=smoke.normalized(a[name + "_means"].astype(np.float32)),
                                         assign=a[name + "_assign"].astype(np.int64),
                                         targets=t[name + "_targets"].astype(np.float32))
        from score_round2 import unit_keys
        self.keys = {name: unit_keys(w) for name, w in self.worlds.items()}

    def atlas(self, name, task_index):
        from score_round2 import witnesses
        a = self.arrays[name]
        selected = witnesses(a["units"] @ a["queries"][task_index], a["assign"], self.keys[name], len(a["means"]))
        to = lambda x: torch.as_tensor(x, device=self.device)
        return to(a["means"]), to(a["units"][selected]), to(a["targets"][selected]), selected


def schedule(split):
    """Scale-balanced deterministic schedule (agy NB2): 43/43/42 updates for the
    314/336/1,275-region TRAIN worlds, round-robin interleaved; no atlas repeats.
    (v2 drew 15/18/95 from one pooled permutation, so the singleton-heavy 1,275 world
    received 74% of updates.)"""
    worlds = sorted((w for w in split["worlds"] if w["split"] == "train"), key=lambda w: w["regions"])
    if len(worlds) != 3:
        raise ValueError("Expected three TRAIN worlds")
    rng = np.random.default_rng(c.SEED)
    quota = [STEPS[-1] // 3 + (k < STEPS[-1] % 3) for k in range(3)]
    lanes = []
    for w, q in zip(worlds, quota, strict=True):
        if len(w["tasks"]) < q:
            raise ValueError("Fewer TRAIN atlases than updates")
        lanes.append([(w["name"], int(i)) for i in rng.permutation(len(w["tasks"]))[:q]])
    order = [lane[j] for j in range(max(quota)) for lane in lanes if j < len(lane)]
    if len(order) != STEPS[-1] or len(set(order)) != len(order):
        raise AssertionError("Schedule arithmetic")
    return order


def dev_roster(split, per_world):
    rows = []
    for w in split["worlds"]:
        if w["split"] != "dev":
            continue
        order = sorted(range(len(w["tasks"])), key=lambda i: smoke.identity(["r3-dev", w["name"], w["tasks"][i]["id"]]))
        rows.extend((w["name"], i) for i in order[:per_world])
    return rows


def learning_rates(init_weight, embedding_rms):
    return dict(weight=LR_SCALE * float(np.sqrt(np.mean(np.square(init_weight)))), bias=LR_SCALE * embedding_rms)


def make_optimizer(projector, rates):
    return torch.optim.AdamW([dict(params=[projector.proj.weight], lr=rates["weight"]),
                              dict(params=[projector.proj.bias], lr=rates["bias"])],
                             weight_decay=0.0, foreach=False)


def update(projector, optimizer, encoder, frame, numeric, target, *, independent, first=False):
    optimizer.zero_grad(set_to_none=True)
    slots = m.slot_states(encoder, frame, numeric, projector, independent=independent, recompute=True)
    loss = m.identity_loss(slots, target)
    loss.backward()
    grads = {}
    for name, p in projector.named_parameters():
        if p.grad is None or not bool(torch.isfinite(p.grad).all()):
            raise FloatingPointError(f"No usable gradient for {name}")
        grads[name] = float(p.grad.norm())
    if any(p.grad is not None for p in encoder.parameters()):
        raise ValueError("Frozen encoder received a gradient")
    if first and min(grads.values()) <= 1e-12:
        raise ValueError("A trainable gradient is numerically zero")
    before = {n: p.detach().clone() for n, p in projector.named_parameters()} if first else None
    torch.nn.utils.clip_grad_norm_(projector.parameters(), CLIP, error_if_nonfinite=True)
    optimizer.step()
    if not all(bool(torch.isfinite(p).all()) for p in projector.parameters()):
        raise FloatingPointError("Nonfinite projector after update")
    delta = None
    if first:
        delta = {n: float((p.detach() - before[n]).norm()) for n, p in projector.named_parameters()}
        if min(delta.values()) <= 0:
            raise ValueError("An FP32 projector tensor did not update")
    return float(loss.detach()), grads, delta


@torch.inference_mode()
def dev_identity(projector, encoder, frames, batches, *, independent):
    top, margins = [], []
    for frame, numeric, target in zip(frames, *zip(*batches), strict=True):
        slots = m.slot_states(encoder, frame, numeric, projector, independent=independent)
        result = m.identification(slots, target)
        if not m.finite(result["top1"], result["median_margin"]):
            raise FloatingPointError("Nonfinite dev identity")
        top.append(result["top1"])
        margins.append(result["median_margin"])
    return dict(top1=float(np.mean(top)), median_margin=float(np.median(margins)), atlases=len(top))


def select(checkpoints):
    """Highest fresh-DEV centered top-1; ties go to the earliest step (step 0 = frozen start)."""
    return max(checkpoints, key=lambda row: (row["dev"]["top1"], -row["step"]))


def resume_state(args, pin, schedule_sha):
    """Verify BEFORE loading, then restore the full checkpoint history INCLUDING the resumed
    step (agy B2: v2 dropped it from selection)."""
    path = Path(args.resume)
    if smoke.digest(path) != args.resume_sha:
        raise ValueError("Resume checkpoint hash mismatch")
    previous = torch.load(path, weights_only=True, map_location="cpu")
    if (previous["arm"], previous["study"], previous["encoder"], previous["schedule"]) != (
            args.arm, args.freeze_sha, pin, schedule_sha) or previous["step"] not in STEPS[:-1]:
        raise ValueError("Cannot resume a different study, arm, backbone or cadence")
    history = list(previous["checkpoints"]) + [dict(step=previous["step"], path=str(path.resolve()),
                                                    sha256=args.resume_sha, dev=previous["dev"])]
    steps = [row["step"] for row in history]
    if steps != sorted(set(steps)) or steps[0] != 0 or steps[-1] != previous["step"]:
        raise ValueError("Resume history is not a contiguous cadence ending at the resumed step")
    for row in history:
        smoke.check_hash(Path(row["path"]), row["sha256"])
    return previous["step"], history, previous


def train(args):
    reservation, deadline, feasibility, launch = approved(args.arm, args.freeze_sha, args.study_job)
    cfg = c.verify(args.manifest, args.freeze_sha)
    if cfg["stage"] != "r3_study" or cfg["steps"] != list(STEPS) or cfg["lr_scale"] != LR_SCALE:
        raise ValueError("Wrong round-3 study")
    if args.arm == "independent":
        # The reviewed Stage B manifest pins the Stage A decision receipt.
        smoke.check_hash(Path(launch["stage_b_decision"]), launch["stage_b_decision_sha256"])
        decision = smoke.read_json(Path(launch["stage_b_decision"]))
        if not decision.get("stage_b_authorised") or decision.get("study_sha256") != args.freeze_sha:
            raise PermissionError("Stage B runs only after Stage A passes K1 on this study")
    independent = args.arm == "independent"
    out = OUT / f"train-{args.arm}-{reservation['run_id']}-{reservation['attempt']}"
    out.mkdir(parents=True, exist_ok=False)
    result_path = out / "result.json"
    started = time.monotonic()
    report = dict(passed=False, arm=args.arm, study_sha256=args.freeze_sha, checkpoints=[],
                  run_id=reservation["run_id"], attempt=reservation["attempt"], study_job=args.study_job,
                  manifest_sha256=reservation["manifest_sha256"], k3_passed=False)
    observed = updates = 0
    atomic_json(result_path, report)
    try:
        with c.gpu_environment(f"atlas_r3_{args.arm}"):
            from threadpoolctl import threadpool_limits
            with threadpool_limits(limits=4):
                study = Study(cfg)
                tok, encoder = reader.load_laya()
                encoder.eval().requires_grad_(False)
                pin = backbone_sha(encoder)
                report["backbone_sha256"] = pin
                order = schedule(study.split)
                if smoke.identity(order) != cfg["schedule_sha256"]:
                    raise ValueError("Schedule differs from the frozen study")
                with np.load(cfg["init"]) as init:
                    weight = init["weight"]
                projector = m.Projector(encoder.config.hidden_size, "cuda").load_init(weight)
                rates = learning_rates(weight, cfg["embedding_rms"])
                optimizer = make_optimizer(projector, rates)
                first = 0
                if args.resume:
                    first, report["checkpoints"], previous = resume_state(args, pin, cfg["schedule_sha256"])
                    projector.load_state_dict(previous["model"], strict=True)
                    optimizer.load_state_dict(previous["optimizer"])
                    report["resumed_from"] = dict(path=str(Path(args.resume).resolve()), sha256=args.resume_sha,
                                                  step=first, run_id=previous.get("run_id"),
                                                  attempt=previous.get("attempt"), study_job=previous.get("study_job"))
                qtokens = {(n, i): len(tok.encode(study.worlds[n]["tasks"][i]["question"], add_special_tokens=True))
                           for n, i in order}
                exposure = [m.exposure(qtokens[k], len(study.arrays[k[0]]["means"]), independent) for k in order]
                if sum(exposure[first:]) != launch["target_tokens"]:
                    raise ValueError("Queue target differs from the deterministic schedule exposure")
                dev = dev_roster(study.split, cfg["dev_per_world"])
                dev_frames, dev_batches = [], []
                for name, i in dev:
                    ct, wi, target, _ = study.atlas(name, i)
                    dev_frames.append(c.frame(tok, encoder, study.worlds[name]["tasks"][i]["question"]))
                    dev_batches.append((m.codes(ct, wi), target))

                def save(step):
                    value = dev_identity(projector, encoder, dev_frames, dev_batches, independent=independent)
                    state = dict(arm=args.arm, study=args.freeze_sha, encoder=pin, schedule=cfg["schedule_sha256"],
                                 step=step, model=projector.state_dict(), optimizer=optimizer.state_dict(),
                                 dev=value, checkpoints=list(report["checkpoints"]), run_id=reservation["run_id"],
                                 attempt=reservation["attempt"], study_job=args.study_job)
                    path = out / f"step-{step:03d}.pt"
                    report["checkpoints"].append(dict(step=step, path=str(path), sha256=write_checkpoint(path, state), dev=value))
                    atomic_json(result_path, report)

                name, i = order[first]
                ct, wi, _, _ = study.atlas(name, i)
                canary_frame = c.frame(tok, encoder, study.worlds[name]["tasks"][i]["question"])
                report["canary"] = m.canary(encoder, canary_frame, projector, ct, wi)
                if first == 0:
                    save(0)
                for step in range(first + 1, STEPS[-1] + 1):
                    check(feasibility if updates < 8 else deadline)
                    name, i = order[step - 1]
                    ct, wi, target, _ = study.atlas(name, i)
                    frame = c.frame(tok, encoder, study.worlds[name]["tasks"][i]["question"])
                    loss, grads, delta = update(projector, optimizer, encoder, frame, m.codes(ct, wi), target,
                                                independent=independent, first=updates == 0)
                    if delta is not None:
                        report.update(first_grad_norms=grads, first_parameter_delta=delta)
                    report.setdefault("losses", []).append(loss)
                    observed += exposure[step - 1]
                    updates += 1
                    atomic_json(Path(os.environ["ASTRA_TRAIN_RECEIPT"]),
                                dict(run_id=reservation["run_id"], attempt=reservation["attempt"],
                                     manifest_sha256=reservation["manifest_sha256"], tokens=observed,
                                     optimizer_steps=updates))
                    if updates == 8:
                        check(feasibility)
                        report.update(first_eight_s=time.monotonic() - started, k3_passed=True)
                    if step in STEPS:
                        save(step)
                    if step < STEPS[-1]:      # cooling after the last update cannot strand the receipt (agy NB3)
                        from astra.tools.thermal_guard import thermal_pace
                        thermal_pace(target_c=82)
                if backbone_sha(encoder) != pin or observed != launch["target_tokens"]:
                    raise ValueError("Post-run backbone or exposure integrity failed")
                if updates < 8:             # a resumed tail shorter than 8 updates is checked against its deadline only
                    report["k3_passed"] = True
                report["selected"] = select(report["checkpoints"])
                report.update(passed=True, peak_reserved_bytes=torch.cuda.max_memory_reserved(), learning_rates=rates)
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        report.update(optimizer_steps=updates, training_tokens=observed, wall_s=time.monotonic() - started)
        atomic_json(result_path, report)
    c.announce(result_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--freeze-sha", required=True)
    ap.add_argument("--arm", required=True, choices=ARMS)
    ap.add_argument("--resume", type=Path)
    ap.add_argument("--resume-sha")
    ap.add_argument("--study-job", required=True)
    args = ap.parse_args()
    if bool(args.resume) != bool(args.resume_sha):
        ap.error("--resume and --resume-sha go together")
    train(args)


if __name__ == "__main__":
    main()
