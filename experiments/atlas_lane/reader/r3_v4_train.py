"""Queue-approved trainer for the v4 reader closure."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import time

import numpy as np
import torch

import r2_contract as c
import r3_model as m
import r3_v4_jobs as jobs
import r3_v4_run as run
import reader
import smoke
from r3_train import (ARMS, LR_SCALE, STEPS, Study, atomic_json, backbone_sha, check,
                      dev_identity, dev_roster, learning_rates, make_optimizer, schedule,
                      select, update, write_checkpoint)

OUT = run.OUT


def approved_v4(args):
    """Bind the live main-worker claim, ledger reservation, manifest, argv and batch epoch."""
    from r3_train import SECONDS, deadlines
    from astra.tools import gpu_queue, training_budget

    run_id, attempt, manifest_sha = (os.environ.get(n) for n in
        ("ASTRA_TRAIN_RUN_ID", "ASTRA_TRAIN_ATTEMPT", "ASTRA_TRAIN_MANIFEST_SHA256"))
    if run_id is None or attempt is None or manifest_sha is None:
        raise PermissionError("Training requires a queue-approved and reserved attempt")
    claim = jobs.main_claim()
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
            args.arm, args.freeze_sha, 6, 8):
        raise PermissionError("Scope or resource declaration is not review-bound")
    argv = [sys.executable, *sys.orig_argv[1:]]
    norm = lambda a: os.path.normcase(os.path.normpath(a))
    if norm(launch["argv"][0]) != norm(argv[0]) or launch["argv"][1:] != argv[1:]:
        raise PermissionError("The running argv differs from the reviewed argv")
    if launch.get("study_job") != args.study_job:
        raise PermissionError("Reviewed manifest study job differs")
    end, feasible = deadlines(float(os.environ["ASTRA_TRAIN_DEADLINE_MONOTONIC"]), marker["seconds"], time.monotonic())
    return dict(row, run_id=run_id, attempt=int(attempt)), end, feasible, launch


def train(args):
    # Study admission also requires the one-use reservation below.
    reservation, deadline, feasibility, launch = approved_v4(args)
    jobs.claim_job(args.study_job, "train", jobs.main_claim(),
                   run.train_inputs(dict(launch, manifest_sha256=reservation["manifest_sha256"])))
    cfg = c.verify(args.manifest, args.freeze_sha)
    if cfg["stage"] != "r3_study" or cfg["steps"] != list(STEPS) or cfg["lr_scale"] != LR_SCALE:
        raise ValueError("Wrong round-3 study")
    if args.arm == "independent":
        authorization = run.verify_stage_b(launch["stage_b_decision"], launch["stage_b_decision_sha256"],
                                           args.freeze_sha, cfg)
        if any(launch.get(k) != v for k, v in authorization.items()):
            raise PermissionError("Stage B manifest does not match the exact joint evaluation")
    independent = args.arm == "independent"
    out = OUT / f"v4-train-{args.arm}-{reservation['run_id']}-{reservation['attempt']}"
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
                    prior = run.manifest_resume(launch)
                    history, states = run.verify_resume(prior, args.arm, args.freeze_sha, cfg, pin)
                    first, report["checkpoints"] = prior["step"], list(history["checkpoints"])
                    previous = states[first]
                    projector.load_state_dict(previous["model"], strict=True)
                    optimizer.load_state_dict(previous["optimizer"])
                    report["resumed_from"] = prior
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
                    report.update(optimizer_steps=updates, training_tokens=observed)
                    atomic_json(result_path, report)
                    jobs.announce(result_path)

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
        # Keep the exact committed checkpoint exposure on a failed attempt.
        # The shared queue independently records all updates, including uncheckpointed ones.
        report["wall_s"] = time.monotonic() - started
        atomic_json(result_path, report)
        jobs.announce(result_path)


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
    with jobs.self_ram_guard():
        train(args)


if __name__ == "__main__":
    main()
