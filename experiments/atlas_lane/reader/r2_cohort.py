"""Prepare and freeze an approved cohort, and evaluate its dev-selected checkpoints."""
from __future__ import annotations

if __name__ == "__main__":
    raise SystemExit("Retired: superseded by round 3 (r3_train.py, r3_run.py). See FIX_ROUND3.md.")

import argparse
from collections import defaultdict
from pathlib import Path
import time

import numpy as np
import torch

import r2_contract as c
from r2_model import Affines, atlas, task_inputs
import reader
import round2_data as data
import score_round2 as ev
import smoke
import train
from wsp_round2_retry import core as w
from astra.tools.thermal_guard import thermal_pace
from threadpoolctl import threadpool_limits
from schema import checked


def closure():
    return (Path(__file__), c.ROOT / "train.py", c.ROOT / "TRAIN_PLAN.md", c.ROOT / "r2_model.py",
            c.ROOT / "round2_data.py", c.ROOT / "score_round2.py")


def freeze_dev(path, wsp_path, wsp_hash, adjudication):
    wsp = c.require_result("wsp", wsp_path, wsp_hash)
    if len(wsp["fit_roster"]) < 60:
        raise ValueError("Pass the audited training sample adequacy gate first")
    audit = smoke.read_json(adjudication)
    candidate = smoke.read_json(data.DEV)
    dev_required = train.DEV_PER_WORLD + train.DEV_PROMOTION_PER_WORLD
    counts = [sum(task["id"] in audit["tasks"] for task in world["tasks"]) for world in candidate["worlds"]]
    if (audit["candidate_sha256"] != smoke.digest(data.DEV)
            or len(set(audit["reviewers"])) < 2 or min(counts) < dev_required):
        raise ValueError("A paired independent audit of at least 36 fresh dev tasks is required")
    c.freeze(path, (*closure(), adjudication, data.DEV, data.AUDIT, c.attempt_result("wsp", wsp_hash)),
             parents=(wsp_path,), stage="dev-bank", wsp_manifest=str(wsp_path.resolve()),
             wsp_hash=wsp_hash, dev_adjudication=str(adjudication.resolve()))


def encode_dev(path, pin):
    cfg = c.verify(path, pin)
    if cfg["stage"] != "dev-bank":
        raise ValueError("Wrong dev-bank freeze")
    _, _, fresh, _ = train.data_package(cfg)
    start = time.monotonic()
    with c.gpu_environment("atlas_r2_dev_bank"), torch.inference_mode(), threadpool_limits(limits=4):
        tok, nomic = w.load_nomic("nomic")
        bank, receipt = w.encode_worlds(fresh, tok, nomic, c.OUT / f"fresh-dev-vectors-{pin}.npz")
    output = c.attempt_result("dev-bank", pin)
    smoke.write_json(output, dict(passed=True, freeze_sha256=pin, bank=str(bank), bank_sha256=smoke.digest(bank),
                                  construction=receipt, training_tokens=0, wall_s=time.monotonic()-start))
    c.announce(output)


def freeze_train(path, dev_manifest, dev_pin, resumes):
    info = c.verify(dev_manifest, dev_pin)
    dev = c.require_result("dev-bank", dev_manifest, dev_pin)
    wsp, _, _, _ = train.data_package(info)
    resume_checkpoints = smoke.read_json(resumes) if resumes else {}
    resume_paths = []
    for arm, files in resume_checkpoints.items():
        if arm not in train.ARMS:
            raise ValueError("Unknown resume arm")
        for file, digest in files.items():
            smoke.check_hash(Path(file), digest)
            resume_paths.append(Path(file))
    cohort = smoke.identity([dev_pin, info["wsp_hash"], *[smoke.digest(p) for p in closure()]])
    c.freeze(path, (*closure(), c.attempt_result("dev-bank", dev_pin), Path(dev["bank"]),
                    Path(wsp["bank"]), Path(wsp["coefficients"]), *resume_paths),
             parents=(dev_manifest,), stage="sgd", steps=train.STEPS, cohort=cohort,
             wsp_manifest=info["wsp_manifest"], wsp_hash=info["wsp_hash"],
             dev_adjudication=info["dev_adjudication"], dev_bank=dev["bank"],
             dev_bank_sha256=dev["bank_sha256"], resume_checkpoints=resume_checkpoints)
    roster = wsp["fit_roster"]
    order = train.schedule(roster)
    for scope in ("joint", "independent"):
        counts = [roster[i]["regions"] + roster[i]["task_tokens"] *
                  (roster[i]["regions"] if scope == "independent" else 1) for i in order]
        print(scope, "required target_tokens after checkpoint",
              {step: sum(counts[step:]) for step in (0, *train.STEPS[:-1])})


def choose_checkpoints(reports):
    if set(reports) != set(train.ARMS):
        raise ValueError("Cohort requires the four matched SGD arms")
    for arm, report in reports.items():
        if report["arm"] != arm or not report["passed"] or [r["step"] for r in report["checkpoints"]] != list(train.STEPS):
            raise ValueError("All arms must finish the complete update horizon and dev schedule")
    checkpoints = {step: {arm: next(r for r in report["checkpoints"] if r["step"] == step)
                          for arm, report in reports.items()} for step in train.STEPS}
    if any(not np.isfinite(row["dev_loss"]) for per_arm in checkpoints.values() for row in per_arm.values()):
        raise ValueError("Nonfinite dev selection score")
    chosen = min(checkpoints, key=lambda s: (np.mean([r["dev_loss"] for r in checkpoints[s].values()]), s))
    return chosen, checkpoints[chosen]


def freeze_comparison(path, trainer_manifest, trainer_pin, receipts):
    cfg = c.verify(trainer_manifest, trainer_pin)
    references = smoke.read_json(receipts)
    reports = {}
    for arm, row in references.items():
        smoke.check_hash(Path(row["path"]), row["sha256"])
        report = smoke.read_json(Path(row["path"]))
        prior_manifest = Path(row["manifest"])
        prior_cfg = c.verify(prior_manifest, report["study_sha256"])
        if prior_cfg["stage"] != "sgd" or prior_cfg["cohort"] != cfg["cohort"]:
            raise ValueError("Joint and independent receipts must share one exact study")
        reports[arm] = report
    step, chosen = choose_checkpoints(reports)
    for row in chosen.values():
        smoke.check_hash(Path(row["path"]), row["sha256"])
    c.freeze(path, (*closure(), receipts, *(Path(r["path"]) for r in references.values()),
                    *(Path(r["path"]) for r in chosen.values())),
             parents=(trainer_manifest, *(Path(r["manifest"]) for r in references.values())),
             stage="comparison", step=step, chosen=chosen, trainer_manifest=str(trainer_manifest.resolve()),
             trainer_pin=trainer_pin, cap_seconds=1800)


def selected_model(encoder, cfg, arm, row):
    ckpt = torch.load(row["path"], weights_only=True, map_location="cpu")
    if (ckpt["encoder"] != cfg["encoder_sha256"] or ckpt["arm"] != arm
            or ckpt["step"] != row["step"] or ckpt["cohort"] != cfg["cohort"]):
        raise ValueError("Comparison loaded a different checkpoint")
    model = Affines(encoder.config.hidden_size, "cuda")
    model.load_state_dict(ckpt["model"], strict=True)
    return model


def evaluate_smoke(tok, encoder, models, deadline):
    scores = {}
    for name in smoke.PANELS:
        panel, vectors, queries, means, assign, entries, keys = ev.load_panel(name)
        evaluator = ev.EvidenceEvaluator(panel, tok)
        rows = defaultdict(list)
        for entry in entries:
            w.check_time(deadline)
            dense = vectors @ queries[entry["index"]]
            fr = c.frame(tok, encoder, panel["tasks"][entry["index"]]["question"])
            ct, wi, _ = task_inputs(means, vectors, assign, dense, keys)
            for arm, model in models.items():
                logit = model.score(encoder, fr, c.bind(ct, wi), independent=arm.endswith("_independent"))
                rows[arm].append(evaluator.rank_cases(ev.unit_order(logit.cpu().numpy(), assign, dense, keys), entry))
            thermal_pace(target_c=82)
        scores[name] = dict(rows)
    return scores


def smoke_decision(scores, wsp):
    paired = {}
    for init in ("random", "wsp"):
        joint, ind = init + "_joint", init + "_independent"
        comparisons = {}
        for world, arms in scores.items():
            comparisons[world] = ev.paired(arms[joint], arms[ind])
        paired[init] = comparisons
    improvements = {name: ev.paired(arms["wsp_joint"], wsp["by_corpus"][name]["joint"]["per_task"])
                    for name, arms in scores.items()}
    init_effect = {name: ev.paired(arms["wsp_joint"], arms["random_joint"])
                   for name, arms in scores.items()}
    lost_authority = []
    for name, arms in scores.items():
        for after, before in zip(arms["wsp_joint"], wsp["by_corpus"][name]["joint"]["per_task"], strict=True):
            authority = {n["label"] for n in after["needs"] if n["authority"]}
            lost_authority.extend((name, after["id"], label) for label in
                                  sorted(authority & (ev.outcome(before, "100") - ev.outcome(after, "100"))))
    passed = (sum(r["delta"] for r in paired["wsp"].values()) >= 2
              and sum(r["delta"] for r in improvements.values()) >= 3
              and sum(r["delta"] for r in init_effect.values()) >= 2
              and min(r["delta"] for r in improvements.values()) >= -1 and not lost_authority)
    return dict(passed=passed, joint_independent=paired, closed_form_gain=improvements, initialization_gain=init_effect,
                authority_losses=lost_authority)


def dev_decision(encoder, tok, fresh, choices, bank_path, models, selection, deadline):
    """Evaluation-only ranking of separate dev tasks, with identical latent and read inputs."""
    results, probes = [], []
    with np.load(bank_path, allow_pickle=False) as bank:
        for world in fresh["worlds"]:
            name = world["name"]
            vectors = smoke.normalized(bank[name+"_units"].astype(np.float32))
            queries = smoke.normalized(bank[name+"_queries"].astype(np.float32))
            means, assign = atlas(vectors, world["regions"])
            idx = {u["id"]: i for i, u in enumerate(world["units"])}
            keys = np.array(list(idx))
            allowed = [(i, t) for i, t in enumerate(world["tasks"]) if t["id"] in choices and t["id"] not in selection]
            picked = sorted(allowed, key=lambda it: data.key("dev-promotion", it[1]["id"]))[:train.DEV_PROMOTION_PER_WORLD]
            if len(picked) != train.DEV_PROMOTION_PER_WORLD:
                raise ValueError("Eight separately audited promotion examples required per scale")
            for i, task in picked:
                w.check_time(deadline)
                fr = c.frame(tok, encoder, task["question"])
                dense = vectors @ queries[i]
                ct, wi, selected = task_inputs(means, vectors, assign, dense, keys)
                positive = {idx[n["unit_id"]] for n in task["needs"]}
                rows = {}
                for arm, model in models.items():
                    logit = model.score(encoder, fr, c.bind(ct, wi), independent=arm.endswith("_independent"))
                    order = ev.unit_order(logit.cpu().numpy(), assign, dense, keys)
                    delivered, visited = 0, set()
                    for raw_index in order[:100]:
                        index = int(raw_index)
                        paragraph = world["units"][index]
                        text = paragraph["text"]
                        from hashlib import sha256
                        if sha256(text.encode()).hexdigest() != paragraph["byte_sha256"]:
                            raise ValueError("Dev source evidence drift")
                        envelope = f"{paragraph['title']} | {paragraph['origin']} | {paragraph['byte_sha256']}\n"
                        amount = len(tok.encode(envelope + text, add_special_tokens=False, verbose=False))
                        if delivered + amount > ev.TOKEN_CAP:
                            break
                        visited.add(index)
                        delivered += amount
                    rows[arm] = dict(complete=positive <= visited, units=len(visited), delivered_tokens=delivered)
                paired_models = {"joint": models["wsp_joint"], "independent": models["wsp_independent"]}
                entry = dict(id=task["id"], needs=[dict(alternatives=[[idx[need["unit_id"]]]])
                                                   for need in task["needs"]])
                probe = w.partner_probe(encoder, fr, paired_models, ct, wi, selected, entry, assign, dense, keys)
                if probe:
                    probes.append(probe)
                results.append(dict(task=task["id"], world=name, arms=rows))
                thermal_pace(target_c=82)
    joint, independent = ("wsp_joint", "wsp_independent")
    delta = sum(int(r["arms"][joint]["complete"])-int(r["arms"][independent]["complete"]) for r in results)
    costs = {arm: sum(r["arms"][arm]["delivered_tokens"] for r in results) for arm in models}
    def effect(row, kind):
        arm, baseline = row["joint"], row["independent"]
        return int(np.sign(arm[kind+"_rank"]-arm["clean_rank"]) -
                   np.sign(baseline[kind+"_rank"]-baseline["clean_rank"]))
    partner = sum(effect(row, "wrong") for row in probes)
    unrelated = sum(effect(row, "unrelated") for row in probes)
    return dict(passed=delta >= 2 and costs[joint] <= 1.05*costs[independent] and partner > abs(unrelated),
                delta=delta, costs=costs, tasks=results, partner_net=partner, unrelated_net=unrelated,
                interventions=probes)


def compare(path, pin):
    spec = c.verify(path, pin)
    if spec["stage"] != "comparison":
        raise ValueError("Wrong comparison freeze")
    cfg = c.verify(spec["trainer_manifest"], spec["trainer_pin"])
    wsp, _, fresh, choices = train.data_package(cfg)
    result_path = c.attempt_result("comparison", pin)
    if result_path.exists():
        raise FileExistsError(result_path)
    began = time.monotonic()
    deadline = began+spec["cap_seconds"]
    output = dict(passed=False, stage="comparison", freeze_sha256=pin, selected_on="fresh-dev",
                  selected_step=spec["step"], training_tokens=0)
    try:
        with c.gpu_environment("atlas_r2_compare"), torch.inference_mode(), threadpool_limits(limits=4):
            tok, encoder = reader.load_laya()
            cfg["encoder_sha256"] = train.backbone_sha(encoder)
            models = {arm: selected_model(encoder, cfg, arm, r) for arm, r in spec["chosen"].items()}
            scores = evaluate_smoke(tok, encoder, models, deadline)
            gate = smoke_decision(scores, wsp)
            output.update(smoke=gate, by_corpus=scores)
            if gate["passed"]:
                selector = train.dev_examples(fresh, choices, cfg["dev_bank"])
                scope = {row[0]["id"] for row in selector}
                outcome = dev_decision(encoder, tok, fresh, choices, cfg["dev_bank"], models, scope, deadline)
                output.update(dev=outcome, passed=outcome["passed"])
    except Exception as exc:
        output["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        output["wall_s"] = time.monotonic()-began
        smoke.write_json(result_path, output)
    c.announce(result_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("freeze-dev", "encode-dev", "freeze-train", "freeze-comparison", "compare"))
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--freeze-sha")
    parser.add_argument("--parent", type=Path)
    parser.add_argument("--parent-sha")
    parser.add_argument("--input", type=Path)
    args = parser.parse_args()
    for path in (args.manifest, args.parent, args.input):
        if path is not None:
            checked(path)
    if args.stage == "freeze-dev":
        freeze_dev(args.manifest, args.parent, args.parent_sha, args.input)
    elif args.stage == "encode-dev":
        encode_dev(args.manifest, args.freeze_sha)
    elif args.stage == "freeze-train":
        freeze_train(args.manifest, args.parent, args.parent_sha, args.input)
    elif args.stage == "freeze-comparison":
        freeze_comparison(args.manifest, args.parent, args.parent_sha, args.input)
    else:
        compare(args.manifest, args.freeze_sha)


if __name__ == "__main__":
    main()

