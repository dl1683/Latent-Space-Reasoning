"""Round 3 canonical runner for every zero-SGD stage. Training itself is r3_train.py.

Stages, in order (see R3_PROTOCOL.md):
  freeze-protocol  CPU  hash the protocol and code before any scored step
  freeze-data      CPU  rebuild the r3_data audit and pin the split
  encode           GPU  Nomic unit/query vectors, Laya identity targets, lexical init targets
  atlas            CPU  smoke.build_one clustering at 314/336/1,275 plus structure receipts
  init             CPU  intercept-free closed-form projector init (WSP arm of the projector)
  freeze-study     CPU  pin every Stage A/B input and the deterministic schedule
  launch-manifest  CPU  write the training_budget run manifest and the exact queue line
  evaluate         GPU  K1 identity on the frozen 96 SMOKE regions, closed-form head, K2 SMOKE
  decide           CPU  apply the frozen K1/K2 bars; authorise Stage B or close the reader
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

import numpy as np

import r2_contract as c
import r3_data as data
import smoke

HERE = c.ROOT
OUT = data.OUT
PROTOCOL = HERE / "R3_PROTOCOL.md"
AMENDMENT = HERE / "R3_AMENDMENT_1.md"     # v2: structure-gate reference, GPU-h accounting, head cap, encode rebind
FREEZE_VERSION = 2      # any change after a freeze gets a new version and new files; frozen files are never edited
PROTOCOL_FREEZE = HERE / f"R3_PROTOCOL_FREEZE_v{FREEZE_VERSION}.json"
DATA_FREEZE = HERE / f"R3_DATA_FREEZE_v{FREEZE_VERSION}.json"
STUDY_FREEZE = HERE / f"R3_STUDY_FREEZE_v{FREEZE_VERSION}.json"
WSP_RECEIPT = c.OUT / "wsp-44e4f72a62b63247216c358b0e2d5ef14ca218abb2791be643df29780726674d.json"
S1_RECEIPT = c.OUT / "s1-6b57d7ad3b24ab8867936415d55b2bc763f518337a983f740d323fcc130a013b.json"
SUTRA = smoke.SUTRA
INTERPRETER = SUTRA / "astra/tools/venv_triton/Scripts/python.exe"
CODE = ("r3_model.py", "r3_data.py", "r3_train.py", "r3_run.py", "r2_contract.py", "reader.py",
        "smoke.py", "score_round2.py", "round2_data.py")
INIT_ROWS = 8192
DEV_PER_WORLD = 8
ENCODE_SECONDS, EVAL_SECONDS = 600, 900
GPU_ACTIVE_CAP = 3600   # whole experiment: queue active_gpu_s (thermal-adjusted), encode + both arms + both evals
HEAD_PER_SCALE = 64     # hash-chosen head-eligible TRAIN tasks per scale for the closed-form K2 head
BURIAL_TOLERANCE = 0.05
CONTROLS = ("flat_dense", "bm25", "dense_bm25_union", "dense_bm25_rrf", "region_centroid_cosine",
            "region_max_witness", "unit_max_witness", "unit_centroid_cosine")
K1 = dict(true_over_wrong=77, per_corpus=23, median_margin=0.03, top1=48)
K2 = dict(complete=41, over_best_control=3, over_independent=2, family_floor=-1, equal_tokens=25)


def code_files():
    return tuple(HERE / name for name in CODE)


def watchdog(seconds, receipt, payload):
    """Write a failure stub BEFORE the hard exit, so a stopped stage is always recorded."""
    def fire():
        try:
            from r3_train import atomic_json
            atomic_json(receipt, dict(payload, passed=False, error=f"watchdog after {seconds} s"))
        finally:
            os._exit(86)
    timer = threading.Timer(seconds, fire)
    timer.daemon = True
    timer.start()
    return timer


# ---------------------------------------------------------------- freezes

def freeze_protocol(_args):
    c.freeze(PROTOCOL_FREEZE, (PROTOCOL, AMENDMENT, *code_files(), WSP_RECEIPT, S1_RECEIPT),
             stage="r3_protocol", k1=K1, k2=K2, controls=CONTROLS, version=FREEZE_VERSION)


def freeze_data(args):
    c.verify(PROTOCOL_FREEZE, args.protocol_sha)
    receipt = data.verify()
    c.freeze(DATA_FREEZE, (data.SPLIT, data.AUDIT), parents=(PROTOCOL_FREEZE,), stage="r3_data",
             worlds=receipt["worlds"], verified_conflicts=receipt["verified_conflicts"])


def split_blob():
    return smoke.read_json(data.SPLIT)


# ---------------------------------------------------------------- encode (GPU, zero SGD)

def encode(args):
    import torch
    cfg = c.verify(DATA_FREEZE, args.data_sha)
    paths = {k: OUT / f"r3-{k}-{args.data_sha}.npz" for k in ("vectors", "targets", "lexical")}
    receipt = OUT / f"r3-encode-{args.data_sha}.json"
    if receipt.exists() or any(p.exists() for p in paths.values()):
        raise FileExistsError("Encode outputs already exist")
    timer = watchdog(ENCODE_SECONDS, receipt, dict(stage="encode"))
    sys.path.insert(0, str(smoke.SPACE))
    from encode import encode as nomic_encode, load as load_nomic
    import r3_model as m
    import reader
    started = time.monotonic()
    blob = split_blob()
    with c.gpu_environment("atlas_r3_encode"), torch.inference_mode():
        tok, nomic = load_nomic("nomic")
        vectors, cost = {}, {}
        for w in blob["worlds"]:
            units, a = nomic_encode("nomic", tok, nomic, [u["text"] for u in w["units"]])
            queries, b = nomic_encode("nomic", tok, nomic, [t["question"] for t in w["tasks"]], query=True)
            vectors[w["name"] + "_units"], vectors[w["name"] + "_queries"] = units["mean"], queries["mean"]
            cost[w["name"]] = dict(units=a, queries=b)
        del nomic
        torch.cuda.empty_cache()
        ltok, laya = reader.load_laya()
        targets, lexical = {}, {}
        for w in blob["worlds"]:
            texts = [u["text"] for u in w["units"]]
            targets[w["name"] + "_targets"] = m.text_states(laya, ltok, texts).astype(np.float16)
            lexical[w["name"] + "_lexical"] = m.lexical_means(laya, ltok, texts)
        table = laya.get_input_embeddings().weight.float()
        embedding_rms = float(table.square().mean().sqrt())
        for key, arrays in (("vectors", vectors), ("targets", targets), ("lexical", lexical)):
            scratch = paths[key].with_suffix(".tmp")
            with scratch.open("xb") as f:
                np.savez(f, **arrays)
            os.replace(scratch, paths[key])
        peak = torch.cuda.max_memory_reserved()
    timer.cancel()
    from r3_train import atomic_json
    atomic_json(receipt, dict(passed=True, stage="encode", data_sha256=args.data_sha, nomic=cost,
                              embedding_rms=embedding_rms, peak_reserved_bytes=peak, wall_s=time.monotonic() - started,
                              **{k: str(p) for k, p in paths.items()},
                              **{k + "_sha256": smoke.digest(p) for k, p in paths.items()}, training_tokens=0))
    c.announce(receipt)


# ---------------------------------------------------------------- atlas + init (CPU)

def rebind_encode(args):
    """v2: bind the v1 zero-SGD encode arrays to the v2 data freeze when the split bytes are identical."""
    c.verify(DATA_FREEZE, args.data_sha)
    prior = smoke.read_json(Path(args.encode_receipt))
    old_freeze = HERE / f"R3_DATA_FREEZE_v{args.prior_version}.json"
    smoke.check_hash(old_freeze, prior["data_sha256"])
    old_pins, new_pins = (smoke.read_json(p)["sha256"] for p in (old_freeze, DATA_FREEZE))
    split_key = data.SPLIT.resolve().as_posix()
    current = smoke.digest(data.SPLIT)
    if not prior["passed"] or not old_pins.get(split_key) == new_pins.get(split_key) == current:
        raise ValueError("Split bytes differ: re-encode instead of rebinding")
    for key in ("vectors", "targets", "lexical"):
        smoke.check_hash(Path(prior[key]), prior[key + "_sha256"])
    receipt = OUT / f"r3-encode-{args.data_sha}.json"
    smoke.write_json(receipt, dict(prior, data_sha256=args.data_sha, rebound_from=str(Path(args.encode_receipt)),
                                   rebound_from_sha256=smoke.digest(Path(args.encode_receipt))))
    print(receipt)


def smoke_burial():
    """The same witness-burial statistic on the SMOKE panels (labels used only for this structure count)."""
    import score_round2 as ev
    out = {}
    for name in smoke.PANELS:
        panel, vectors, queries, means, assign, entries, keys = ev.load_panel(name)
        hidden = total = 0
        for e in entries:
            sel = ev.witnesses(vectors @ queries[e["index"]], assign, keys, len(means))
            pos = {i for n in e["needs"] for alt in n["alternatives"] for i in alt}
            for r in {int(assign[i]) for i in pos}:
                total += 1
                hidden += int(sel[r]) not in pos
        sizes = np.bincount(assign)
        out[name] = dict(positive_regions=total, positive_not_witness=hidden, rate=hidden / total,
                         size_median=float(np.median(sizes)), singleton_fraction=float((sizes == 1).mean()))
    return out


def atlas(args):
    enc = smoke.read_json(Path(args.encode_receipt))
    smoke.check_hash(Path(enc["vectors"]), enc["vectors_sha256"])
    c.verify(DATA_FREEZE, enc["data_sha256"])
    blob = split_blob()
    out = OUT / f"r3-atlas-{enc['data_sha256']}.npz"
    arrays, stats = {}, {}
    with np.load(enc["vectors"]) as v:
        for w in blob["worlds"]:
            units = smoke.normalized(v[w["name"] + "_units"].astype(np.float32))
            queries = smoke.normalized(v[w["name"] + "_queries"].astype(np.float32))
            means, assign = data.kmeans_atlas(units, w["regions"])
            arrays[w["name"] + "_means"], arrays[w["name"] + "_assign"] = means, assign
            stats[w["name"]] = data.atlas_stats(w, units, queries, assign)
    for w in blob["worlds"]:
        stats[w["name"]]["singleton_fraction"] = float((np.bincount(arrays[w["name"] + "_assign"]) == 1).mean())
    train = [s for n, s in stats.items() if "-train-" in n]
    pooled = sum(s["positive_not_witness"] for s in train) / max(sum(s["positive_regions"] for s in train), 1)
    reference = smoke_burial()
    # v2 (R3_AMENDMENT_1.md): MuSiQue-only TRAIN is compared with the in-domain SMOKE MuSiQue panel by identical code.
    bar = reference["musique_eval80"]["rate"] - BURIAL_TOLERANCE
    with out.open("xb") as f:
        np.savez(f, **arrays)
    report = dict(atlas=str(out), atlas_sha256=smoke.digest(out), stats=stats, smoke_reference=reference,
                  train_positive_not_witness_rate=pooled, structure_bar=bar, structure_gate=pooled >= bar)
    smoke.write_json(OUT / f"r3-atlas-{enc['data_sha256']}.json", report)
    print(json.dumps(report, indent=1))
    if not report["structure_gate"]:
        raise SystemExit("TRAIN atlases do not reproduce the in-domain SMOKE witness-burial structure")


def init(args):
    import r3_model as m
    enc = smoke.read_json(Path(args.encode_receipt))
    at = smoke.read_json(Path(args.atlas_receipt))
    smoke.check_hash(Path(at["atlas"]), at["atlas_sha256"])
    smoke.check_hash(Path(enc["lexical"]), enc["lexical_sha256"])
    blob = split_blob()
    rows = []
    for w in blob["worlds"]:
        if w["split"] == "train":
            rows.extend((data.r2.key("r3-init", w["name"], u["id"]), w["name"], i) for i, u in enumerate(w["units"]))
    rows = sorted(rows)[:INIT_ROWS]
    x, y = [], []
    with np.load(enc["vectors"]) as v, np.load(at["atlas"]) as a, np.load(enc["lexical"]) as lx:
        cache = {}
        for _, name, i in rows:
            if name not in cache:
                cache[name] = (smoke.normalized(v[name + "_units"].astype(np.float32)),
                               smoke.normalized(a[name + "_means"].astype(np.float32)),
                               a[name + "_assign"], lx[name + "_lexical"])
            units, means, assign, lexical = cache[name]
            x.append(np.r_[means[assign[i]], units[i]])
            y.append(lexical[i])
    weight, stats = m.ridge_init(np.array(x), np.array(y))
    out = OUT / f"r3-init-{at['atlas_sha256']}.npz"
    with out.open("xb") as f:
        np.savez(f, weight=weight)
    smoke.write_json(out.with_suffix(".json"), dict(init=str(out), init_sha256=smoke.digest(out),
                                                    embedding_rms=enc["embedding_rms"], **stats))
    print(stats)


def schedule_and_dev(blob):
    from r3_train import schedule, dev_roster
    return schedule(blob), dev_roster(blob, DEV_PER_WORLD)


def freeze_study(args):
    import r3_train as t
    enc = smoke.read_json(Path(args.encode_receipt))
    at = smoke.read_json(Path(args.atlas_receipt))
    ini = smoke.read_json(Path(args.init_receipt))
    if not at["structure_gate"]:
        raise ValueError("Atlas structure gate failed")
    order, dev = schedule_and_dev(split_blob())
    fields = dict(stage="r3_study", split=str(data.SPLIT), split_sha256=smoke.digest(data.SPLIT),
                  atlas=at["atlas"], atlas_sha256=at["atlas_sha256"], vectors=enc["vectors"],
                  vectors_sha256=enc["vectors_sha256"], targets=enc["targets"], targets_sha256=enc["targets_sha256"],
                  init=ini["init"], init_sha256=ini["init_sha256"], embedding_rms=enc["embedding_rms"],
                  steps=list(t.STEPS), lr_scale=t.LR_SCALE, tau=__import__("r3_model").TAU,
                  dev_per_world=DEV_PER_WORLD, schedule_sha256=smoke.identity(order), dev_sha256=smoke.identity(dev))
    files = (data.SPLIT, Path(at["atlas"]), Path(enc["vectors"]), Path(enc["targets"]), Path(ini["init"]),
             Path(args.encode_receipt), Path(args.atlas_receipt), Path(args.init_receipt))
    c.freeze(STUDY_FREEZE, files, parents=(DATA_FREEZE,), **fields)


def build_spec(run_id, attempt, seconds, argv, target_tokens, closure_files, arm, study_sha, batch_epoch, interpreter):
    if not batch_epoch:
        raise ValueError("The live dated batch epoch must be bound in the manifest")
    return dict(run_id=run_id, attempt=attempt, seconds=seconds, deadline_clock="wall", argv=[str(a) for a in argv],
                target_tokens=target_tokens, interpreter_sha256=smoke.digest(Path(interpreter)),
                closure={role: {str(Path(p).resolve()): smoke.digest(Path(p)) for p in files}
                         for role, files in closure_files.items()},
                arm=arm, study_sha256=study_sha, vram_gb=6, ram_gb=8, batch_epoch=batch_epoch)


def spent_active(done=SUTRA / "astra/lm/baseline/queue.done"):
    """Thermal-adjusted active GPU seconds of every settled round-3 queue job (wall when active is unknown)."""
    total = 0.0
    for line in done.read_text(encoding="utf-8-sig").splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if any(name in row.get("cmd", "") for name in ("reader\\r3_run.py", "reader\\r3_train.py",
                                                         "reader/r3_run.py", "reader/r3_train.py")):
            total += row["active_gpu_s"] if row.get("active_gpu_s") is not None else row["s"]
    return total


def launch_manifest(args):
    """Manifest shaped for astra/tools/training_budget._run_manifest; nothing is queued here."""
    projected = spent_active() + args.seconds + EVAL_SECONDS
    if projected > GPU_ACTIVE_CAP:
        raise ValueError(f"Projected round-3 GPU time {projected:.0f} s exceeds {GPU_ACTIVE_CAP} s")
    import r3_model as m
    import r3_train as t
    import reader
    cfg = c.verify(STUDY_FREEZE, args.study_sha)
    blob = split_blob()
    order, _ = schedule_and_dev(blob)
    tok = reader.load_tokenizer()
    worlds = {w["name"]: w for w in blob["worlds"]}
    exposure = [m.exposure(len(tok.encode(worlds[n]["tasks"][i]["question"], add_special_tokens=True)),
                           worlds[n]["regions"], args.arm == "independent") for n, i in order]
    first = 0
    argv = [str(INTERPRETER), "-B", str(HERE / "r3_train.py"), "--manifest", str(STUDY_FREEZE),
            "--freeze-sha", args.study_sha, "--arm", args.arm]
    if args.resume:
        state = __import__("torch").load(args.resume, weights_only=True, map_location="cpu")
        first = state["step"]
        argv += ["--resume", str(Path(args.resume).resolve()), "--resume-sha", smoke.digest(Path(args.resume))]
    closure_files = dict(trainer=code_files(), data=(STUDY_FREEZE, DATA_FREEZE, PROTOCOL_FREEZE, data.SPLIT,
                         *(Path(cfg[k]) for k in ("atlas", "vectors", "targets", "init"))),
                         eval=(PROTOCOL, HERE / "r3_run.py"), export=(HERE / "r3_train.py",))
    if args.seconds > t.SECONDS:
        raise ValueError("Reservation exceeds the frozen per-arm cap")
    spec = build_spec(args.run_id, args.attempt, args.seconds, argv, int(sum(exposure[first:])), closure_files,
                      args.arm, args.study_sha, args.batch_epoch, INTERPRETER)
    if args.arm == "independent":
        decision = smoke.read_json(Path(args.stage_b_decision))
        if not decision.get("stage_b_authorised"):
            raise ValueError("Stage B is not authorised by the Stage A decision")
        spec.update(stage_b_decision=str(Path(args.stage_b_decision).resolve()),
                    stage_b_decision_sha256=smoke.digest(Path(args.stage_b_decision)))
    smoke.write_json(Path(args.out), spec)
    line = (f"[ram_gb=8] [train run_id={args.run_id} attempt={args.attempt} seconds={args.seconds} "
            f"plan=PLAN review=REVIEW sha256=REVIEW_SHA256] {subprocess.list2cmdline(argv)}")
    print(json.dumps(dict(manifest=args.out, manifest_sha256=smoke.digest(Path(args.out)), queue_line=line), indent=1))


# ---------------------------------------------------------------- evaluate (GPU, zero SGD)

def k1_rows():
    rows = smoke.read_json(WSP_RECEIPT)["fidelity"]
    if len(rows) != 96 or {r["corpus"] for r in rows} != set(smoke.PANELS):
        raise ValueError("Frozen 96-region fidelity roster drift")
    return [(r["corpus"], r["task"], r["unit"]) for r in rows]


def head_rows(study, encoder, tok, projector, independent):
    """Closed-form K2 head data: official-support regions vs pure same-task distractor regions."""
    import torch
    import r3_model as m
    feats, labels, weights, per_scale = [], [], [], {}
    for w in study.split["worlds"]:
        if w["split"] != "train":
            continue
        index = {u["id"]: i for i, u in enumerate(w["units"])}
        assign = study.arrays[w["name"]]["assign"]
        eligible = sorted((i for i, task in enumerate(w["tasks"]) if data.head_eligible(task)),
                          key=lambda i: smoke.identity(["r3-head", w["name"], w["tasks"][i]["id"]]))[:HEAD_PER_SCALE]
        for ti in eligible:
            task = w["tasks"][ti]
            ct, wi, _, _ = study.atlas(w["name"], ti)
            fr = c.frame(tok, encoder, task["question"])
            slots = m.slot_states(encoder, fr, m.codes(ct, wi), projector,
                                  independent=independent)
            pos = {int(assign[index[u]]) for n in task["needs"] for u in n["answer_units"]}
            support = {int(assign[index[u]]) for n in task["needs"] for u in n["units"]}
            neg = {int(assign[index[u]]) for u in task["distractor_units"]} - support - pos
            if not pos or not neg:
                continue
            idx = sorted(pos) + sorted(neg)
            per_scale[w["regions"]] = per_scale.get(w["regions"], 0) + 1
            feats.append(slots[idx].float().cpu().numpy())
            labels.append(np.r_[np.ones(len(pos)), np.zeros(len(neg))])
            weights.append(np.r_[np.full(len(pos), .5 / len(pos)), np.full(len(neg), .5 / len(neg))])
    counts = len(feats)
    if counts < data.HEAD_FLOOR or min(per_scale.get(s, 0) for s in data.WORLD_SLOTS) < data.HEAD_FLOOR_PER_SCALE:
        raise ValueError(f"Only {counts} usable head tasks")
    return np.concatenate(feats), np.concatenate(labels), np.concatenate(weights), counts


def ridge_head(x, y, w, ridge=0.1):
    """Weighted closed-form ridge with intercept (same estimator as the round-2 head)."""
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    mx, my = np.average(x, axis=0, weights=w), np.average(y, weights=w)
    xc, yc = (x - mx) * np.sqrt(w)[:, None], (y - my) * np.sqrt(w)
    gram = xc.T @ xc
    gram.flat[::len(gram) + 1] += ridge * gram.trace() / len(gram)
    coef = np.linalg.solve(gram, xc.T @ yc)
    return coef.astype(np.float32), np.float32(my - mx @ coef)


def evaluate(args):
    import torch
    import r3_model as m
    import r3_train as t
    import reader
    import score_round2 as ev
    cfg = c.verify(STUDY_FREEZE, args.study_sha)
    trained = smoke.read_json(Path(args.train_result))
    if not trained.get("passed") or trained["study_sha256"] != args.study_sha or trained["arm"] != args.arm:
        raise ValueError("Evaluation needs a passed training result on this study and arm")
    chosen = trained["selected"]
    smoke.check_hash(Path(chosen["path"]), chosen["sha256"])
    receipt = OUT / f"r3-eval-{args.arm}-{chosen['sha256'][:16]}.json"
    if receipt.exists():
        raise FileExistsError(receipt)
    timer = watchdog(EVAL_SECONDS, receipt, dict(stage="evaluate", arm=args.arm))
    independent = args.arm == "independent"
    result = dict(stage="evaluate", arm=args.arm, study_sha256=args.study_sha, selected=chosen, training_tokens=0)
    started = time.monotonic()
    with c.gpu_environment("atlas_r3_eval"), torch.inference_mode():
        study = t.Study(cfg)
        tok, encoder = reader.load_laya()
        def load(step_path):
            proj = m.Projector(encoder.config.hidden_size, "cuda")
            proj.load_state_dict(torch.load(step_path, weights_only=True, map_location="cuda")["model"])
            return proj.eval()
        start_ckpt = next(r for r in trained["checkpoints"] if r["step"] == 0)
        projectors = dict(selected=load(chosen["path"]), start=load(start_ckpt["path"]))
        # K1: frozen 96 SMOKE regions, identity only (labels unused).
        panels = {name: ev.load_panel(name) for name in smoke.PANELS}
        k1 = defaultdict(list)
        for corpus, task_id, unit_id in k1_rows():
            panel, vectors, queries, means, assign, entries, keys = panels[corpus]
            ti = next(i for i, x in enumerate(panel["tasks"]) if x["id"] == task_id)
            u = next(i for i, x in enumerate(panel["units"]) if x["id"] == unit_id)
            selected = ev.witnesses(vectors @ queries[ti], assign, keys, len(means))
            region = int(assign[u])
            if int(selected[region]) != u:
                raise ValueError("Frozen fidelity row no longer selects its witness")
            ct, wi = torch.as_tensor(means, device="cuda"), torch.as_tensor(vectors[selected], device="cuda")
            fr = c.frame(tok, encoder, panel["tasks"][ti]["question"])
            cand = m.candidate_regions(len(means), region, lambda r: data.r2.key("r3-cand", corpus, task_id, r))
            cand_targets = torch.as_tensor(m.text_states(encoder, tok, [panel["units"][int(selected[r])]["text"] for r in cand]),
                                           device="cuda")
            for label, proj in projectors.items():
                clean, row = m.in_frame_fidelity(encoder, tok, fr, proj, ct, wi, region, panel["units"][u]["text"])
                hit, margin = m.top1_hit(clean, region, cand, cand_targets)
                k1[label].append(dict(corpus=corpus, task=task_id, unit=unit_id, top1=hit, top1_margin=margin, **row))
            t.check(started + EVAL_SECONDS)
        result["k1_rows"] = dict(k1)
        # Closed-form head on TRAIN (zero SGD), then BF16/FP32 frontier check on SMOKE.
        proj = projectors["selected"]
        x, y, w, used = head_rows(study, encoder, tok, proj, independent)
        coef, bias = ridge_head(x, y, w)
        result["head"] = dict(tasks=used, rows=len(y))
        def logits(fr, ct, wi):
            s = m.slot_states(encoder, fr, m.codes(ct, wi), proj, independent=independent)
            return (s.float().cpu().numpy() @ coef + bias).astype(np.float64)
        precision = {}
        for name, (panel, vectors, queries, means, assign, entries, keys) in panels.items():
            e = entries[0]
            d = vectors @ queries[e["index"]]
            sel = ev.witnesses(d, assign, keys, len(means))
            ct, wi = torch.as_tensor(means, device="cuda"), torch.as_tensor(vectors[sel], device="cuda")
            q = panel["tasks"][e["index"]]["question"]
            bf = logits(c.frame(tok, encoder, q), ct, wi)
            encoder.float()
            fp = logits(c.frame(tok, encoder, q), ct, wi)
            encoder.bfloat16()
            a, b = (ev.unit_order(s, assign, d, keys)[:100] for s in (bf, fp))
            precision[name] = dict(top100_overlap=len(set(a) & set(b)), max_logit_delta=float(abs(bf - fp).max()))
        fp32 = any(r["top100_overlap"] < 95 for r in precision.values())
        result["precision"] = dict(by_corpus=precision, scored_path="fp32" if fp32 else "bf16")
        if fp32:   # predeclared: the FP32 path becomes the scored path, head refit on FP32 features
            encoder.float()
            x, y, w, used = head_rows(study, encoder, tok, proj, independent)
            coef, bias = ridge_head(x, y, w)
        rows, partner = {}, []
        for name, (panel, vectors, queries, means, assign, entries, keys) in panels.items():
            evaluator = ev.EvidenceEvaluator(panel, tok)
            per = []
            for e in entries:
                t.check(started + EVAL_SECONDS)
                d = vectors @ queries[e["index"]]
                sel = ev.witnesses(d, assign, keys, len(means))
                ct, wi = torch.as_tensor(means, device="cuda"), torch.as_tensor(vectors[sel], device="cuda")
                fr = c.frame(tok, encoder, panel["tasks"][e["index"]]["question"])
                clean = logits(fr, ct, wi)
                per.append(evaluator.rank_cases(ev.unit_order(clean, assign, d, keys), e))
                if sum(p["corpus"] == name for p in partner) < 6:
                    probe = partner_probe(lambda extra: logits(fr, ct, extra), wi, sel, e, assign, d, keys)
                    if probe is not None:
                        partner.append(dict(corpus=name, task=e["id"], **probe))
            rows[name] = dict(per_task=per, summary=ev.summarize(per))
        result.update(by_corpus=rows, partner_diagnostic=partner, cost=dict(fp32=fp32),
                      peak_reserved_bytes=torch.cuda.max_memory_reserved())
    timer.cancel()
    result.update(passed=True, wall_s=time.monotonic() - started)
    t.atomic_json(receipt, result)
    c.announce(receipt)


def partner_probe(score, wi, witness, entry, assign, dense, keys):
    """Fixed-focal diagnostic (fixes round-2 NB-4/R2-4/B5): raw focal logit and frozen-z rank."""
    import score_round2 as ev
    pairs = [(a, b) for i, need in enumerate(entry["needs"]) for other in entry["needs"][i+1:]
             for a in {j for alt in need["alternatives"] for j in alt}
             for b in {j for alt in other["alternatives"] for j in alt}
             if assign[a] != assign[b] and witness[assign[b]] == b]
    if not pairs:
        return None
    focal, partner_unit = min(pairs, key=lambda p: (keys[p[0]], keys[p[1]]))
    region, partner = int(assign[focal]), int(assign[partner_unit])
    positive = {i for n in entry["needs"] for alt in n["alternatives"] for i in alt}
    foreign = sorted((r for r in range(int(assign.max()) + 1) if not any(assign[i] == r for i in positive)),
                     key=lambda r: (dense[witness[r]], keys[witness[r]]))
    if len(foreign) < 2:
        return None
    unrelated, replacement = foreign[:2]
    clean = score(wi)
    wrong_wi, unrelated_wi = wi.clone(), wi.clone()
    wrong_wi[partner] = wi[replacement]
    unrelated_wi[unrelated] = wi[replacement]
    wrong, edited = score(wrong_wi), score(unrelated_wi)
    mu, sd = clean.mean(), clean.std()

    def frozen_rank(x):
        # Only the focal logit moves; all other regions and the z statistics stay at the clean pass.
        fixed = clean.copy()
        fixed[region] = x[region]
        z = np.clip((fixed - mu) / sd, -3, 3)
        return int(ev.stable_rank(dense + ev.ALPHA * z[assign], keys).argsort()[focal]) + 1

    return dict(partner_delta=float(wrong[region] - clean[region]), unrelated_delta=float(edited[region] - clean[region]),
                clean_rank=frozen_rank(clean), wrong_rank=frozen_rank(wrong), unrelated_rank=frozen_rank(edited))


# ---------------------------------------------------------------- decide (CPU)

def k1_verdict(rows):
    import numpy as np
    by = defaultdict(int)
    wins = [r["scored_slot_cos"] > r["wrong_slot_cos"] for r in rows]
    for r, win in zip(rows, wins):
        by[r["corpus"]] += win
    margin = float(np.median([r["scored_slot_cos"] - r["wrong_slot_cos"] for r in rows]))
    top1 = sum(r["top1"] for r in rows)
    passed = (sum(wins) >= K1["true_over_wrong"] and min(by[p] for p in smoke.PANELS) >= K1["per_corpus"]
              and margin >= K1["median_margin"] and top1 >= K1["top1"])
    return dict(passed=passed, true_over_wrong=sum(wins), per_corpus=dict(by), median_margin=margin, top1=top1)


def k2_absolute(arm, controls):
    import score_round2 as ev
    total = lambda rows, cap="100": sum(rows[n]["summary"][cap]["complete"] for n in smoke.PANELS)
    best = max(sum(controls[n][k]["summary"]["100"]["complete"] for n in smoke.PANELS) for k in CONTROLS)
    best_eq = max(sum(controls[n][k]["summary"]["equal_tokens"]["complete"] for n in smoke.PANELS) for k in CONTROLS)
    complete = total(arm)
    family = {n: arm[n]["summary"]["100"]["complete"] - controls[n]["flat_dense"]["summary"]["100"]["complete"]
              for n in smoke.PANELS}
    authority_losses = []
    for n in smoke.PANELS:
        for a, b in zip(arm[n]["per_task"], controls[n]["flat_dense"]["per_task"], strict=True):
            labels = {x["label"] for x in a["needs"] if x["authority"]}
            authority_losses += [(n, a["id"], l) for l in sorted(labels & (ev.outcome(b, "100") - ev.outcome(a, "100")))]
    zero = sum(arm[n]["summary"]["100"]["zero_overlap"] for n in smoke.PANELS)
    zero_flat = sum(controls[n]["flat_dense"]["summary"]["100"]["zero_overlap"] for n in smoke.PANELS)
    eq = total(arm, "equal_tokens")
    gates = dict(complete=complete >= K2["complete"], over_best_control=complete >= best + K2["over_best_control"],
                 family=min(family.values()) >= K2["family_floor"], authority=not authority_losses,
                 zero_overlap=zero >= zero_flat, equal_tokens=eq >= max(K2["equal_tokens"], best_eq))
    return dict(passed=all(gates.values()), gates=gates, complete=complete, best_control=best,
                equal_tokens=eq, best_control_equal_tokens=best_eq, family_vs_flat_dense=family,
                authority_losses=authority_losses, zero_overlap=zero, zero_overlap_flat_dense=zero_flat)


def decide(args):
    controls = smoke.read_json(S1_RECEIPT)["by_corpus"]
    joint = smoke.read_json(Path(args.joint_eval))
    if joint["arm"] != "joint" or not joint["passed"]:
        raise ValueError("Decision needs a passed joint evaluation")
    k1 = k1_verdict(joint["k1_rows"]["selected"])
    k1_start = k1_verdict(joint["k1_rows"]["start"])
    k2 = k2_absolute(joint["by_corpus"], controls)
    decision = dict(study_sha256=joint["study_sha256"], k1=k1, k1_frozen_start=k1_start, k2_absolute=k2,
                    stage_b_authorised=k1["passed"] and k2["passed"],
                    reader_closed=not k1["passed"],
                    next_if_closed=None if k1["passed"] else
                    "frozen-Laya single-soft-token reader closed as a representation ceiling; "
                    "next options: multi-slot region codes, hop-conditioned reading")
    if args.independent_eval:
        ind = smoke.read_json(Path(args.independent_eval))
        if ind["arm"] != "independent" or ind["study_sha256"] != joint["study_sha256"]:
            raise ValueError("Independent evaluation is not matched")
        diff = sum(joint["by_corpus"][n]["summary"]["100"]["complete"] - ind["by_corpus"][n]["summary"]["100"]["complete"]
                   for n in smoke.PANELS)
        decision.update(joint_minus_independent=diff,
                        k2_passed=k2["passed"] and diff >= K2["over_independent"])
    smoke.write_json(Path(args.out), decision)
    print(json.dumps(decision, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("freeze-protocol", "freeze-data", "encode", "rebind-encode", "atlas", "init", "freeze-study",
                                      "launch-manifest", "evaluate", "decide"))
    for flag in ("--protocol-sha", "--data-sha", "--study-sha", "--encode-receipt", "--atlas-receipt",
                 "--init-receipt", "--run-id", "--batch-epoch", "--out", "--resume", "--stage-b-decision",
                 "--train-result", "--joint-eval", "--independent-eval"):
        ap.add_argument(flag)
    ap.add_argument("--arm", choices=("joint", "independent"))
    ap.add_argument("--attempt", type=int)
    ap.add_argument("--prior-version", type=int, default=1)
    ap.add_argument("--seconds", type=int, default=900)
    args = ap.parse_args()
    stage = args.stage.replace("-", "_")
    action = dict(freeze_protocol=freeze_protocol, freeze_data=freeze_data, encode=encode, rebind_encode=rebind_encode, atlas=atlas, init=init,
                  freeze_study=freeze_study, launch_manifest=launch_manifest, evaluate=evaluate, decide=decide)[stage]
    if stage in ("encode", "evaluate"):
        import reader
        reader.claim_ok()           # GPU stages run only under a live main-worker queue claim
        action(args)
    else:
        smoke.cpu_guard(lambda: action(args), allow_gpu_overlap=True)


if __name__ == "__main__":
    main()
