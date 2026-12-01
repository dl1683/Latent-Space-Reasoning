"""Reviewed entry point for the four SGD amendments to the WSP experiment."""
from __future__ import annotations

if __name__ == "__main__":
    raise SystemExit("Retired: superseded by round 3 (r3_train.py, r3_run.py). See FIX_ROUND3.md.")

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

import r2_contract as c
from r2_model import Affines, weighted_loss
import reader
import round2_data as data
import smoke
import wsp_round2 as w

from astra.tools import gpu_queue, training_budget
from astra.tools.thermal_guard import thermal_pace
from threadpoolctl import threadpool_limits

ARMS = ("random_joint", "random_independent", "wsp_joint", "wsp_independent")
STEPS = (32, 64, 96, 128)
SECONDS = 1800
FEASIBILITY = 360
DEV_PER_WORLD = 4
DEV_PROMOTION_PER_WORLD = 8


def backbone_sha(encoder):
    digest = hashlib.sha256()
    for name, value in sorted(encoder.state_dict().items()):
        digest.update(name.encode())
        digest.update(str((value.dtype, tuple(value.shape))).encode())
        digest.update(value.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy())
    return digest.hexdigest()


def approved(arm, freeze_digest):
    """Use the exact authoritative queue reservation. Fail before CUDA on direct invocation."""
    import psutil

    key, attempt, manifest = (os.environ.get(name) for name in
        ("ASTRA_TRAIN_RUN_ID", "ASTRA_TRAIN_ATTEMPT", "ASTRA_TRAIN_MANIFEST_SHA256"))
    if key is None or attempt is None or manifest is None:
        raise PermissionError("Training requires a queue-approved and reserved attempt")
    ancestors = {p.pid for p in psutil.Process().parents()} | {os.getpid()}
    claims = [r for r in gpu_queue.claim_rows() if r and r["worker"] == "main"
              and r.get("child_pid") in ancestors]
    if len(claims) != 1:
        raise PermissionError("Expected exactly one live main-worker training claim")
    claim = claims[0]
    spec = gpu_queue.parse_line(claim["cmd"])
    marker = spec["train"]
    if (not marker or (marker["run_id"], marker["attempt"]) != (key, int(attempt))
            or not 0 < marker["seconds"] <= SECONDS or spec["ram_gb"] != 8):
        raise PermissionError("Queue marker, attempt, wall cap or host RAM declaration differs")
    queue = Path(gpu_queue.QUEUE)
    snapshot = queue.read_text(encoding="utf-8-sig").splitlines()
    tags = gpu_queue.active_tags(Path(gpu_queue.BASE) / "ACTIVE_BATCHES.txt")
    epoch = [ep for _, line, ep in gpu_queue.authorized_rows(snapshot, tags, with_epoch=True)
             if line == claim["cmd"]]
    if epoch != [c.EPOCH]:
        raise PermissionError("Expected the unique active Atlas batch epoch")
    ledger = training_budget._load(training_budget.LEDGER)
    row = ledger["reservations"][training_budget.key(key, int(attempt))]
    if sum(training_budget.charge(r) for r in ledger["reservations"].values()) > 14400:
        raise PermissionError("Shared training cap exhausted")
    if (row["status"] != "reserved" or row["owner_pid"] != claim["worker_pid"]
            or row["manifest_sha256"] != manifest or row["seconds"] != marker["seconds"]):
        raise PermissionError("No matching owned reservation")
    smoke.check_hash(Path(row["manifest"]), manifest)
    spec = smoke.read_json(Path(row["manifest"]))
    if (spec.get("arm"), spec.get("study_sha256"), spec.get("vram_gb"), spec.get("batch_epoch"),
        spec.get("ram_gb")) != (arm, freeze_digest, 6, c.EPOCH, 8):
        raise PermissionError("Scope or resource declaration is not review-bound")
    cmd_argv = [sys.executable, *sys.orig_argv[1:]]
    if [os.path.normcase(os.path.normpath(a)) for a in spec["argv"][:1]] != [
            os.path.normcase(os.path.normpath(cmd_argv[0]))] or spec["argv"][1:] != cmd_argv[1:]:
        raise PermissionError("The running argv differs from the reviewed argv")
    end = float(os.environ["ASTRA_TRAIN_DEADLINE_MONOTONIC"])
    if not time.monotonic() < end <= time.monotonic() + SECONDS:
        raise PermissionError("Invalid queue deadline")
    return row, end, end - marker["seconds"] + FEASIBILITY


def data_package(cfg):
    """Materialize the exact admitted fit and adjudicated-dev task examples."""
    wsp = c.require_result("wsp", cfg["wsp_manifest"], cfg["wsp_hash"])
    data.verify_train(data.TRAIN, data.DEV, data.AUDIT)
    from collections import Counter
    roster_counts = Counter(row["regions"] for row in wsp["fit_roster"])
    if sum(roster_counts.values()) < 60 or any(roster_counts[size] < 16 for size in data.WORLD_SLOTS):
        raise ValueError("WSP sample is too small to authorize any SGD comparison")
    dev_record = smoke.read_json(Path(cfg["dev_adjudication"]))
    if (dev_record["candidate_sha256"] != smoke.digest(data.DEV)
            or not dev_record.get("reviewers") or len(set(dev_record["reviewers"])) < 2):
        raise ValueError("Dev requires two independent reviewers on the pinned candidate split")
    train, _ = data.admitted_training()
    fresh = smoke.read_json(data.DEV)
    choices = dev_record["tasks"]
    if set(choices) - {t["id"] for world in fresh["worlds"] for t in world["tasks"]}:
        raise ValueError("Dev review contains an unknown task")
    for world in fresh["worlds"]:
        known = {p["id"] for p in world["units"]}
        for task in world["tasks"]:
            audited = choices.get(task["id"])
            if audited is None:
                continue
            positives = {n["unit_id"] for n in audited["needs"]}
            negatives = set(audited["explicit_distractors"])
            if not positives or not negatives or positives & negatives or not positives | negatives <= known:
                raise ValueError("Invalid dev adjudication")
            task.update(needs=audited["needs"], explicit_distractors=audited["explicit_distractors"])
    return wsp, train, fresh, choices


def build_examples(blob, bank_path):
    with np.load(bank_path, allow_pickle=False) as bank:
        return list(w.examples(blob, bank))


def schedule(examples):
    sequence = []
    rng = np.random.default_rng(c.SEED)
    while len(sequence) < STEPS[-1]:
        sequence.extend(int(idx) for idx in rng.permutation(len(examples)))
    return sequence[:STEPS[-1]]


def dev_examples(fresh, choices, bank):
    admitted = defaultdict_by_regions(build_examples(fresh, bank), choices)
    if set(admitted) != set(data.WORLD_SLOTS) or any(
            len(group) < DEV_PER_WORLD + DEV_PROMOTION_PER_WORLD for group in admitted.values()):
        raise ValueError("Fresh dev audit has too few usable cases per scale")
    return [example for _, group in sorted(admitted.items())
            for example in sorted(group, key=lambda x: data.key("dev-selection", x[0]["id"]))[:DEV_PER_WORLD]]


def defaultdict_by_regions(examples, choices):
    result = {}
    for example in examples:
        if example[0]["id"] in choices:
            result.setdefault(len(example[1]), []).append(example)
    return result


def dev_loss(model, encoder, tok, examples, independent, deadline):
    losses = []
    with torch.inference_mode():
        for task, ct, wi, target in examples:
            w.check_time(deadline)
            fr = c.frame(tok, encoder, task["question"])
            logit = model.score(encoder, fr, c.bind(ct, wi), independent=independent)
            losses.append(float(weighted_loss(logit, *target)))
    return float(np.mean(losses))


def write_checkpoint(path, state):
    scratch = path.with_suffix(".tmp")
    if path.exists():
        raise FileExistsError(path)
    with scratch.open("xb") as stream:
        torch.save(state, stream)
        stream.flush()
        os.fsync(stream.fileno())
    scratch.rename(path)
    return smoke.digest(path)


def write_queue_receipt(reservation, observed_tokens, numeric, updates):
    output = Path(os.environ["ASTRA_TRAIN_RECEIPT"])
    scratch = output.with_suffix(".writing")
    with scratch.open("w", encoding="utf-8") as stream:
        json.dump(dict(run_id=reservation["run_id"], attempt=reservation["attempt"],
                       manifest_sha256=reservation["manifest_sha256"], tokens=observed_tokens,
                       numeric_positions=numeric, optimizer_steps=updates), stream)
        stream.flush()
        os.fsync(stream.fileno())
    scratch.replace(output)


def exposed(tok, task, regions, independent):
    length = len(tok.encode(task["question"], add_special_tokens=True)) + 1
    return regions + (regions*length if independent else length)


def train(args):
    reservation, deadline, feasibility = approved(args.arm, args.freeze_sha)
    cfg = c.verify(args.manifest, args.freeze_sha)
    if cfg["stage"] != "sgd" or cfg.get("steps") != list(STEPS):
        raise ValueError("Wrong trainer protocol")
    wsp, train_blob, fresh, review = data_package(cfg)
    for path, pin in ((wsp["bank"], wsp["bank_sha256"]),
                      (wsp["coefficients"], wsp["coefficients_sha256"]), (cfg["dev_bank"], cfg["dev_bank_sha256"])):
        smoke.check_hash(Path(path), pin)
    independent = args.arm.endswith("_independent")
    scope = "independent" if independent else "joint"
    out = c.OUT / f"sgd-{reservation['run_id']}-{reservation['attempt']}-{args.freeze_sha}"
    out.mkdir(exist_ok=False)
    started = time.monotonic()
    observed = numeric_positions = updates = 0
    report = {"passed": False, "arm": args.arm, "study_sha256": args.freeze_sha, "checkpoints": []}
    try:
        with c.gpu_environment("atlas_sgd_r2"), threadpool_limits(limits=4):
            encoder_tokenizer, encoder = reader.load_laya()
            encoder.eval().requires_grad_(False)
            encoder_pin = backbone_sha(encoder)
            report["backbone_sha256"] = encoder_pin
            examples = build_examples(train_blob, wsp["bank"])
            if [e[0]["id"] for e in examples] != [r["task"] for r in wsp["fit_roster"]]:
                raise ValueError("SGD and WSP example rosters are different")
            validation = dev_examples(fresh, review, cfg["dev_bank"])
            order = schedule(examples)
            with np.load(wsp["coefficients"], allow_pickle=False) as arrays:
                model = Affines(encoder.config.hidden_size, "cuda").use(arrays, scope)
                if args.arm.startswith("random"):
                    # Same random coefficients in both matched scopes.
                    model = w.norm_matched(Affines(encoder.config.hidden_size, "cpu").use(arrays, "joint"), 2).to("cuda")
            optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01, foreach=False)
            roster = set(model.state_dict())
            if len(roster) != 6 or any(x.dtype != torch.float32 for x in model.parameters()):
                raise ValueError("Unexpected trainable affine roster")
            first = 0
            if args.resume:
                expected = cfg["resume_checkpoints"][args.arm][str(args.resume.resolve())]
                smoke.check_hash(args.resume, expected)
                previous = torch.load(args.resume, weights_only=True, map_location="cpu")
                if (previous["arm"], previous["cohort"], previous["encoder"], previous["schedule"]) != (
                        args.arm, cfg["cohort"], encoder_pin, order):
                    raise ValueError("Cannot resume a different study, scope, schedule or backbone")
                model.load_state_dict(previous["model"], strict=True)
                optimizer.load_state_dict(previous["optimizer"])
                first = previous["step"]
                if first not in STEPS[:-1]:
                    raise ValueError("Resume needs an incomplete reviewed cadence checkpoint")
                report["checkpoints"] = previous["prior_checkpoints"]
                report["checkpoints"].append(dict(step=first, path=str(args.resume), sha256=expected,
                                                  dev_loss=previous["dev_loss"]))
            exposure = []
            for i in order:
                task, ct, _, _ = examples[i]
                exposure.append(exposed(encoder_tokenizer, task, len(ct), independent))
            if sum(exposure[first:]) != reservation["target_tokens"]:
                raise ValueError("Queue target does not equal the deterministic schedule exposure")
            canary_task, ct, wi, _ = examples[order[first]]
            fr = c.frame(encoder_tokenizer, encoder, canary_task["question"])
            def canary(a, b, ind):
                return model.score(encoder, fr, c.bind(a,b), independent=ind, recompute=True)
            report["canary"] = c.canary(encoder, *fr, canary, ct[:256], wi[:256])
            for step in range(first+1, STEPS[-1]+1):
                w.check_time(feasibility if updates < 8 else deadline)
                task, ct, wi, target = examples[order[step-1]]
                fr = c.frame(encoder_tokenizer, encoder, task["question"])
                state = c.bind(ct, wi)
                optimizer.zero_grad(set_to_none=True)
                logits = model.score(encoder, fr, state, independent=independent, recompute=True)
                loss = weighted_loss(logits, *target)
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite training loss")
                loss.backward()
                grads = {}
                for name, param in model.named_parameters():
                    if param.grad is None or not bool(torch.isfinite(param.grad).all()):
                        raise ValueError(f"No usable gradient for {name}")
                    grads[name] = float(param.grad.norm())
                if any(p.grad is not None for p in encoder.parameters()):
                    raise ValueError("Frozen encoder received a gradient")
                if updates == 0:
                    if min(grads.values()) <= 1e-12:
                        raise ValueError("At least one trainable gradient is numerically zero")
                    before = {name: p.detach().clone() for name, p in model.named_parameters()}
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
                if updates == 0:
                    deltas = {name: float((param.detach()-before[name]).norm()) for name, param in model.named_parameters()}
                    if min(deltas.values()) <= 0:
                        raise ValueError("An enabled FP32 affine did not update")
                    report.update(first_grad_norms=grads, first_parameter_delta=deltas)
                observed += exposure[step-1]
                numeric_positions += len(ct)
                updates += 1
                write_queue_receipt(reservation, observed, numeric_positions, updates)
                if updates == 8:
                    w.check_time(feasibility)
                if step in STEPS:
                    value = dev_loss(model, encoder, encoder_tokenizer, validation, independent, deadline)
                    path = out / f"step-{step}.pt"
                    state = dict(arm=args.arm, encoder=encoder_pin, step=step, cohort=cfg["cohort"], schedule=order,
                                 model=model.state_dict(), optimizer=optimizer.state_dict(), dev_loss=value,
                                 prior_checkpoints=report["checkpoints"])
                    pin = write_checkpoint(path, state)
                    report["checkpoints"].append(dict(step=step, path=str(path), sha256=pin, dev_loss=value))
                thermal_pace(target_c=82)
            if backbone_sha(encoder) != encoder_pin or observed != reservation["target_tokens"]:
                raise ValueError("Post-run backbone or scheduled exposure integrity failed")
            report["passed"] = True
            report["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        result = out / "result.json"
        report.update(optimizer_steps=updates, training_tokens=observed, numeric_positions=numeric_positions,
                      wall_s=time.monotonic()-started)
        smoke.write_json(result, report)
    c.announce(result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--freeze-sha", required=True)
    parser.add_argument("--arm", required=True, choices=ARMS)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()

