"""Reader Round 5 runner. Historical v3 files remain available for receipt audit."""
from __future__ import annotations

import argparse
import base64
from collections import defaultdict
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np

import r2_contract as c
import r3_v4_data as data
import r3_v4_jobs as jobs
import smoke
from r3_run import (BURIAL_TOLERANCE, CONTROLS, DEV_PER_WORLD, HEAD_PER_SCALE, INIT_ROWS,
                    INTERPRETER, K1, K2, P10_FREEZE, P10_SCORES, PRECISION_PER_SCALE,
                    PRECISION_SUBSET, PROTOCOL, S1_FREEZE, S1_RECEIPT, V2_ENCODE,
                    WSP_RECEIPT, build_spec, by_id, k2_absolute, load_controls, partner_probe,
                    publish_npz, ridge_head, smoke_burial, tally, train_found, joined)

HERE, OUT = c.ROOT, data.OUT
AMENDMENTS = tuple(HERE / f"R3_AMENDMENT_{n}.md" for n in (1, 2, 3))
PROTOCOL_FREEZE = HERE / "R3_PROTOCOL_FREEZE_v4.json"
DATA_FREEZE = HERE / "R3_DATA_FREEZE_v4.json"
STUDY_FREEZE = HERE / "R3_STUDY_FREEZE_v4.json"
CODE = tuple(HERE / n for n in ("r3_v4_run.py", "r3_v4_data.py", "r3_v4_jobs.py", "r3_v4_train.py",
                                "r3_v4_qualify.py", "r3_v4_queue_worker.py", "r3_run.py", "r3_data.py", "r3_model.py", "r3_train.py",
                                "r2_contract.py", "reader.py", "smoke.py", "score_round2.py",
                                "round2_data.py", "s0_round2.py"))
TRANSITIVE = (smoke.BENCH / "loaders.py", smoke.BENCH / "schema.py", smoke.BENCH / "lexical.py",
              smoke.SPACE / "encode.py", smoke.SPACE / "build_panels.py", smoke.SPACE / "score.py",
              HERE.parents[2] / "experiments/memory/verified_source_tool.py")
INFRASTRUCTURE = tuple(smoke.SUTRA / f"astra/tools/{n}.py" for n in
                       ("gpu_queue", "training_budget", "thermal_guard", "gpu_guard", "cpu_lock"))
BASE_ENCODE_SHA = "1d2bf622cdfff3d9e53cd4b55ce3e422e008456c8fd93ed53a5086f36022bb9b"
S1_FREEZE_SHA = "6b57d7ad3b24ab8867936415d55b2bc763f518337a983f740d323fcc130a013b"
NOMIC_FILES = tuple(data.NOMIC / n for n in ("config.json", "model.safetensors", "tokenizer.json",
                                           "tokenizer_config.json", "special_tokens_map.json", "vocab.txt"))


class Stopped(Exception):
    """A protocol-defined checkpoint stopped evaluation."""


def freeze_protocol(_args=None):
    smoke.check_hash(V2_ENCODE, BASE_ENCODE_SHA)
    smoke.check_hash(S1_FREEZE, S1_FREEZE_SHA)
    c.freeze(PROTOCOL_FREEZE, (PROTOCOL, *AMENDMENTS, *CODE, *TRANSITIVE, WSP_RECEIPT, S1_RECEIPT,
                              P10_FREEZE, P10_SCORES, V2_ENCODE, *NOMIC_FILES),
             parents=(S1_FREEZE,), stage="r3_protocol", k1=K1, k2=K2, controls=CONTROLS, version=4,
             cap_s=jobs.CAP, infrastructure={p.name: smoke.digest(p) for p in INFRASTRUCTURE})


def freeze_data(args):
    c.verify(PROTOCOL_FREEZE, args.protocol_sha)
    write_data_freeze(data.verify(), args.protocol_sha)


def write_data_freeze(receipt, protocol_sha):
    """Publish exactly the bytes covered by the completed source audit."""
    smoke.check_hash(PROTOCOL_FREEZE, protocol_sha)
    smoke.check_hash(data.SPLIT, receipt["split_sha256"])
    for path, digest in receipt["raw_sha256"].items():
        smoke.check_hash(path, digest)
    blob = split_blob()
    from r3_train import dev_roster
    roster = [[n, i, next(w for w in blob["worlds"] if w["name"] == n)["tasks"][i]["id"]]
              for n, i in dev_roster(blob, DEV_PER_WORLD)]
    c.freeze(DATA_FREEZE, (data.SPLIT, data.AUDIT, data.SOURCE_LEDGER, data.SPLIT_V2,
                           *(Path(p) for p in receipt["raw_sha256"])),
             parents=(PROTOCOL_FREEZE,), stage="r3_data", dev_roster=roster, worlds=receipt["worlds"],
             legacy_ids=receipt["legacy_ids"], legacy_dev_family_overlap=receipt["legacy_dev_family_overlap"],
             verified_conflicts=receipt["verified_conflicts"], short_exact_repeats=receipt["short_exact_repeats"])


def split_blob():
    return smoke.read_json(data.SPLIT)


def base_encode(path):
    if Path(path).resolve() != V2_ENCODE.resolve():
        raise ValueError("Use the v2 encode pinned by the historical study")
    smoke.check_hash(V2_ENCODE, BASE_ENCODE_SHA)
    return V2_ENCODE


def encode_paths(job, data_sha):
    root = OUT / f"r3-v4-encode-{job}"
    return root / "result.json", {k: root / f"{k}-{data_sha}.npz" for k in ("vectors", "targets", "lexical")}


def job_output(kind, job, inputs):
    if kind == "encode":
        return encode_paths(job, inputs["data_sha256"])[0]
    if kind == "evaluate":
        return OUT / f"r3-v4-eval-{inputs['arm']}-{job}.json"
    if kind == "qualify":
        return OUT / f"r3-v4-qualify-{job}.json"
    raise ValueError(kind)


def encode_inputs(data_sha, base=V2_ENCODE):
    base = base_encode(base)
    return dict(data_sha256=data_sha, base_encode=str(base.resolve()), base_encode_sha256=BASE_ENCODE_SHA)


def eval_inputs(study_sha, arm, train_result, train_sha):
    if arm not in ("joint", "independent") or not train_sha:
        raise ValueError("Evaluation needs an arm and a training receipt SHA")
    return dict(study_sha256=study_sha, arm=arm, train_result=str(Path(train_result).resolve()),
                train_result_sha256=train_sha)


def reused_train_arrays(blob, path):
    from r3_run import reused_train_arrays as reuse
    return reuse(blob, base_encode(path))


def reserve(args):
    if not args.study_job:
        raise ValueError("An explicit study job ID is required")
    if args.kind == "encode":
        c.verify(DATA_FREEZE, args.data_sha)
        inputs = encode_inputs(args.data_sha, args.base_encode)
    elif args.kind == "evaluate":
        cfg = c.verify(STUDY_FREEZE, args.study_sha)
        inputs = eval_inputs(args.study_sha, args.arm, args.train_result, args.train_result_sha)
        verified_training(args.train_result, args.train_result_sha, args.arm, args.study_sha, cfg)
    elif args.kind == "qualify":
        c.verify(STUDY_FREEZE, args.study_sha)
        inputs = dict(study_sha256=args.study_sha)
    else:
        raise ValueError("Train reservations are created by launch-manifest")
    payload = base64.urlsafe_b64encode(json.dumps(inputs, separators=(",", ":")).encode()).decode()
    argv = [str(INTERPRETER), "-B", str(HERE / "r3_v4_jobs.py"), "--study-job", args.study_job, args.kind, payload]
    command = "[ram_gb=8] " + subprocess.list2cmdline(argv)
    path = job_output(args.kind, args.study_job, inputs)
    jobs.record_reservation(args.study_job, args.kind, args.seconds, command, path, inputs,
                            batch_epoch=args.batch_epoch)
    print(command)


def execute_job(job, kind, inputs):
    deadline = jobs.worker_deadline(job, kind, inputs)
    args = SimpleNamespace(study_job=job, data_sha=inputs.get("data_sha256"), study_sha=inputs.get("study_sha256"),
                           arm=inputs.get("arm"), train_result=inputs.get("train_result"),
                           train_result_sha=inputs.get("train_result_sha256"), base_encode=inputs.get("base_encode"))
    path = job_output(kind, job, inputs)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    try:
        if kind == "encode":
            encode(args, path)
        elif kind == "evaluate":
            evaluate(args, path, deadline)
        else:
            from r3_v4_qualify import qualify
            qualify(args, path, deadline)
    finally:
        if path.exists():
            jobs.announce(path)
    return 0


def encode(args, receipt):
    import torch
    c.verify(DATA_FREEZE, args.data_sha)
    _, paths = encode_paths(args.study_job, args.data_sha)
    started = time.monotonic()
    try:
        sys.path.insert(0, str(smoke.SPACE))
        from encode import encode as nomic_encode, load as load_nomic
        from astra.tools.thermal_guard import thermal_pace
        import r3_model as m
        import reader
        blob = split_blob()
        base = reused_train_arrays(blob, Path(args.base_encode))
        fresh = [w for w in blob["worlds"] if w["split"] == "dev"]
        vectors, targets, lexical, cost = {}, {}, {}, {}
        with np.load(base["vectors"]) as v, np.load(base["targets"]) as tg, np.load(base["lexical"]) as lx:
            for w in blob["worlds"]:
                if w["split"] == "train":
                    for k in ("_units", "_queries"):
                        vectors[w["name"] + k] = v[w["name"] + k]
                    targets[w["name"] + "_targets"] = tg[w["name"] + "_targets"]
                    lexical[w["name"] + "_lexical"] = lx[w["name"] + "_lexical"]
        with c.gpu_environment("atlas_r3_encode"), torch.inference_mode():
            tok, nomic = load_nomic("nomic")
            for w in fresh:
                units, a = nomic_encode("nomic", tok, nomic, [u["text"] for u in w["units"]])
                queries, b = nomic_encode("nomic", tok, nomic, [t["question"] for t in w["tasks"]], query=True)
                vectors[w["name"] + "_units"], vectors[w["name"] + "_queries"] = units["mean"], queries["mean"]
                cost[w["name"]] = dict(units=a, queries=b)
                thermal_pace(target_c=82)
            del nomic
            torch.cuda.empty_cache()
            ltok, laya = reader.load_laya()
            for w in fresh:
                texts = [u["text"] for u in w["units"]]
                targets[w["name"] + "_targets"] = m.text_states(laya, ltok, texts).astype(np.float16)
                lexical[w["name"] + "_lexical"] = m.lexical_means(laya, ltok, texts)
                thermal_pace(target_c=82)
            embedding_rms = float(laya.get_input_embeddings().weight.float().square().mean().sqrt())
            if abs(embedding_rms - base["embedding_rms"]) > 1e-6:
                raise ValueError("Laya embedding table differs from the v2 encode")
            for key, arrays in (("vectors", vectors), ("targets", targets), ("lexical", lexical)):
                publish_npz(paths[key], arrays)
            peak = torch.cuda.max_memory_reserved()
        from r3_v4_jobs import atomic_json
        atomic_json(receipt, dict(passed=True, stage="encode", data_sha256=args.data_sha, nomic=cost,
                                  study_job=args.study_job, reused_train_from=str(Path(args.base_encode)),
                                  reused_train_from_sha256=smoke.digest(Path(args.base_encode)),
                                  embedding_rms=embedding_rms, peak_reserved_bytes=peak,
                                  wall_s=time.monotonic() - started,
                                  **{k: str(p) for k, p in paths.items()},
                                  **{k + "_sha256": smoke.digest(p) for k, p in paths.items()}, training_tokens=0))
    except Exception as error:
        from r3_v4_jobs import atomic_json
        if not receipt.exists():
            atomic_json(receipt, dict(stage="encode", passed=False, study_job=args.study_job,
                                      error=f"{type(error).__name__}: {error}"))
        raise


def encode_receipt(path):
    path = Path(path)
    enc = smoke.read_json(path)
    if enc.get("stage") != "encode" or not enc["passed"] or enc.get("training_tokens") != 0:
        raise ValueError("Encode receipt did not pass")
    job, sha = enc["study_job"], enc["data_sha256"]
    inputs = encode_inputs(sha, enc["reused_train_from"])
    if enc["reused_train_from_sha256"] != inputs["base_encode_sha256"]:
        raise ValueError("Reused TRAIN encode SHA differs from the frozen v2 receipt")
    jobs.settled_job(job, "encode", path, smoke.digest(path), inputs)
    c.verify(DATA_FREEZE, sha)
    expected, arrays = encode_paths(job, sha)
    if path.resolve() != expected.resolve():
        raise ValueError("Encode receipt belongs to a different attempt")
    for key, p in arrays.items():
        if Path(enc[key]).resolve() != p.resolve():
            raise ValueError("Encode array belongs to a different attempt")
        smoke.check_hash(p, enc[key + "_sha256"])
    return enc


def atlas(args):
    enc = encode_receipt(args.encode_receipt)
    blob = split_blob()
    out = OUT / f"r3-v4-atlas-{enc['study_job']}.npz"
    arrays, stats = {}, {}
    with np.load(enc["vectors"]) as v:
        for w in blob["worlds"]:
            units = smoke.normalized(v[w["name"] + "_units"].astype(np.float32))
            queries = smoke.normalized(v[w["name"] + "_queries"].astype(np.float32))
            means, assign = data.kmeans_atlas(units, w["regions"])
            arrays[w["name"] + "_means"], arrays[w["name"] + "_assign"] = means, assign
            stats[w["name"]] = data.atlas_stats(w, units, queries, assign)
            stats[w["name"]]["singleton_fraction"] = float((np.bincount(assign) == 1).mean())
    train = [s for n, s in stats.items() if "-train-" in n]
    pooled = sum(s["positive_not_witness"] for s in train) / max(sum(s["positive_regions"] for s in train), 1)
    reference = smoke_burial()
    bar = reference["musique_eval80"]["rate"] - BURIAL_TOLERANCE   # v2 rule (R3_AMENDMENT_1.md)
    publish_npz(out, arrays)
    report = dict(atlas=str(out), atlas_sha256=smoke.digest(out), stats=stats, smoke_reference=reference,
                  encode_receipt=str(Path(args.encode_receipt)), encode_receipt_sha256=smoke.digest(Path(args.encode_receipt)),
                  train_positive_not_witness_rate=pooled, structure_bar=bar, structure_gate=pooled >= bar)
    smoke.write_json(OUT / f"r3-v4-atlas-{enc['study_job']}.json", report)
    print(json.dumps(report, indent=1))
    if not report["structure_gate"]:
        raise SystemExit("TRAIN atlases do not reproduce the in-domain SMOKE witness-burial structure")


def atlas_receipt(path, enc_path):
    at = smoke.read_json(Path(path))
    smoke.check_hash(Path(at["atlas"]), at["atlas_sha256"])
    if at["encode_receipt_sha256"] != smoke.digest(Path(enc_path)) or not at["structure_gate"]:
        raise ValueError("Atlas receipt is not bound to this encode or failed its gate")
    return at


def init(args):
    import r3_model as m
    enc = encode_receipt(args.encode_receipt)
    at = atlas_receipt(args.atlas_receipt, args.encode_receipt)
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
    out = OUT / f"r3-v4-init-{at['atlas_sha256']}.npz"
    publish_npz(out, dict(weight=weight))
    smoke.write_json(out.with_suffix(".json"), dict(init=str(out), init_sha256=smoke.digest(out),
                                                    atlas_sha256=at["atlas_sha256"],
                                                    embedding_rms=enc["embedding_rms"], **stats))
    print(stats)


def head_roster(split, arrays):
    """Frozen K2 head roster: per scale, the first HEAD_PER_SCALE hash-ordered TRAIN tasks whose
    alias-aware labels have >= 1 positive and >= 1 negative region (codex R3-3)."""
    roster, counts = [], {}
    rows = data.official_rows({t["id"] for w in split["worlds"] if w["split"] == "train" for t in w["tasks"]})
    for w in split["worlds"]:
        if w["split"] != "train":
            continue
        assign = arrays[w["name"]]
        labels = data.HeadLabels(w, rows)
        order = sorted((i for i, task in enumerate(w["tasks"]) if data.head_eligible(task)),
                       key=lambda i: smoke.identity(["r3-head", w["name"], w["tasks"][i]["id"]]))
        taken = 0
        usable = unknown = 0
        for ti in order:
            pos, neg, unk = labels.labels(w["tasks"][ti], assign)
            if not pos or not neg:
                continue
            usable += 1
            unknown += len(unk)
            if taken < HEAD_PER_SCALE:
                roster.append(dict(world=w["name"], task=ti, id=w["tasks"][ti]["id"], pos=sorted(pos), neg=sorted(neg)))
                taken += 1
        counts[w["regions"]] = dict(eligible=len(order), usable=usable, roster=taken, unknown_regions=unknown)
    return roster, counts


def precision_roster(split, roster):
    used = {(r["world"], r["task"]) for r in roster}
    rows = []
    for w in split["worlds"]:
        if w["split"] != "train":
            continue
        order = sorted((i for i, task in enumerate(w["tasks"]) if data.head_eligible(task) and (w["name"], i) not in used),
                       key=lambda i: smoke.identity(["r3-precision", w["name"], w["tasks"][i]["id"]]))
        rows.extend(dict(world=w["name"], task=i, id=w["tasks"][i]["id"]) for i in order[:PRECISION_PER_SCALE])
    return rows


def head_audit(args):
    at = atlas_receipt(args.atlas_receipt, args.encode_receipt)
    blob = split_blob()
    with np.load(at["atlas"]) as a:
        arrays = {w["name"]: a[w["name"] + "_assign"].astype(np.int64) for w in blob["worlds"]}
    roster, counts = head_roster(blob, arrays)
    if len(roster) < data.HEAD_FLOOR or min(counts[s]["roster"] for s in data.WORLD_SLOTS) < data.HEAD_FLOOR_PER_SCALE:
        raise ValueError(f"Head floor not met after alias handling: {counts}")
    out = OUT / f"r3-v4-head-{at['atlas_sha256']}.json"
    smoke.write_json(out, dict(atlas_sha256=at["atlas_sha256"], policy="positive-over-distractor; alias-aware with official task membership; "
                               "answer mentions outside support are unknown (R3_AMENDMENT_3.md)",
                               counts=counts, roster=roster, precision_roster=precision_roster(blob, roster),
                               positive_rows=sum(len(r["pos"]) for r in roster),
                               negative_rows=sum(len(r["neg"]) for r in roster)))
    print(out, counts)


def freeze_study(args):
    import r3_model
    import r3_v4_train as t
    enc = encode_receipt(args.encode_receipt)
    at = atlas_receipt(args.atlas_receipt, args.encode_receipt)
    ini = smoke.read_json(Path(args.init_receipt))
    head = smoke.read_json(Path(args.head_receipt))
    smoke.check_hash(Path(ini["init"]), ini["init_sha256"])
    frozen = c.verify(DATA_FREEZE, enc["data_sha256"])
    data_pins = frozen["sha256"]
    if (enc["data_sha256"] != smoke.digest(DATA_FREEZE) or data_pins[data.SPLIT.resolve().as_posix()] != smoke.digest(data.SPLIT)
            or ini["atlas_sha256"] != at["atlas_sha256"] or head["atlas_sha256"] != at["atlas_sha256"]):
        raise ValueError("Receipt lineage: encode, atlas, init and head audit are not one chain on this data freeze")
    blob = split_blob()
    order, dev = t.schedule(blob), t.dev_roster(blob, DEV_PER_WORLD)
    worlds = {w["name"]: w for w in blob["worlds"]}
    if frozen["dev_roster"] != [[n, i, worlds[n]["tasks"][i]["id"]] for n, i in dev]:
        raise ValueError("DEV selection roster differs from the data freeze")
    with np.load(at["atlas"]) as arr:
        assignments = {w["name"]: arr[w["name"] + "_assign"] for w in blob["worlds"] if w["split"] == "train"}
    expected_head, expected_counts = head_roster(blob, assignments)
    if (head["roster"] != expected_head or head["precision_roster"] != precision_roster(blob, expected_head)
            or head["counts"] != {str(k): v for k, v in expected_counts.items()}):
        raise ValueError("Head or precision roster differs from the frozen data and atlas")
    fields = dict(stage="r3_study", split=str(data.SPLIT), split_sha256=smoke.digest(data.SPLIT),
                  atlas=at["atlas"], atlas_sha256=at["atlas_sha256"], vectors=enc["vectors"],
                  vectors_sha256=enc["vectors_sha256"], targets=enc["targets"], targets_sha256=enc["targets_sha256"],
                  init=ini["init"], init_sha256=ini["init_sha256"], embedding_rms=enc["embedding_rms"],
                  head=str(Path(args.head_receipt)), head_sha256=smoke.digest(Path(args.head_receipt)),
                  steps=list(t.STEPS), lr_scale=t.LR_SCALE, tau=r3_model.TAU, scored_precision="bf16",
                  dev_per_world=DEV_PER_WORLD, schedule_sha256=smoke.identity(order), dev_sha256=smoke.identity(dev),
                  dev_roster=[[n, i, worlds[n]["tasks"][i]["id"]] for n, i in dev])
    files = (data.SPLIT, Path(at["atlas"]), Path(enc["vectors"]), Path(enc["targets"]), Path(ini["init"]),
             Path(enc["lexical"]), Path(args.encode_receipt), Path(args.atlas_receipt), Path(args.init_receipt), Path(args.head_receipt))
    c.freeze(STUDY_FREEZE, files, parents=(DATA_FREEZE,), **fields)


def k1_rows():
    rows = smoke.read_json(WSP_RECEIPT)["fidelity"]
    keys = [(r["corpus"], r["task"], r["unit"]) for r in rows]
    per = defaultdict(int)
    for corpus, _, _ in keys:
        per[corpus] += 1
    if len(keys) != 96 or len(set(keys)) != 96 or dict(per) != {p: 32 for p in smoke.PANELS}:
        raise ValueError("Frozen 96-region fidelity roster drift")
    return keys


def head_rows(study, encoder, tok, projector, independent, roster, deadline):
    """Closed-form K2 head data from the frozen alias-aware roster; labels recomputed and checked at use."""
    import r3_model as m
    import r3_v4_train as t
    feats, labels, weights = [], [], []
    if not hasattr(study, "head_labels"):
        rows = data.official_rows({task["id"] for w in study.worlds.values() if w["split"] == "train"
                                   for task in w["tasks"]})
        study.head_labels = {name: data.HeadLabels(w, rows) for name, w in study.worlds.items()
                             if w["split"] == "train"}
    for r in roster:
        t.check(deadline)
        w = study.worlds[r["world"]]
        pos, neg, _ = study.head_labels[r["world"]].labels(w["tasks"][r["task"]], study.arrays[r["world"]]["assign"])
        if sorted(pos) != r["pos"] or sorted(neg) != r["neg"]:
            raise ValueError("Head labels differ from the frozen head audit")
        ct, wi, _, _ = study.atlas(r["world"], r["task"])
        fr = c.frame(tok, encoder, w["tasks"][r["task"]]["question"])
        slots = m.slot_states(encoder, fr, m.codes(ct, wi), projector, independent=independent)
        idx = r["pos"] + r["neg"]
        feats.append(slots[idx].float().cpu().numpy())
        labels.append(np.r_[np.ones(len(r["pos"])), np.zeros(len(r["neg"]))])
        weights.append(np.r_[np.full(len(r["pos"]), .5 / len(r["pos"])), np.full(len(r["neg"]), .5 / len(r["neg"]))])
    return np.concatenate(feats), np.concatenate(labels), np.concatenate(weights)


def precision_qualification(study, tok, encoder, projector, independent, head, coef, bias, deadline):
    """Freeze BF16 as the ONE scored path for both arms; qualify it against FP32 arithmetic on weights
    loaded directly from the FP16 checkpoint, with the scored head AND with a precision-specific refit
    head, on a TRAIN engineering roster at all three scales (codex R3-6, agy B3.5). No SMOKE is read."""
    import torch
    import r3_model as m
    import score_round2 as ev
    from score_round2 import unit_keys
    fp32 = m.load_laya_fp32()
    sub = [r for s in data.WORLD_SLOTS for r in [x for x in head["roster"]
           if study.worlds[x["world"]]["regions"] == s][:PRECISION_SUBSET]]
    xb, yb, wb = head_rows(study, encoder, tok, projector, independent, sub, deadline)
    xf, yf, wf = head_rows(study, fp32, tok, projector, independent, sub, deadline)
    heads = dict(scored=((coef, bias), (coef, bias)), refit=(ridge_head(xb, yb, wb), ridge_head(xf, yf, wf)))
    rows, stable = [], True
    for r in head["precision_roster"]:
        w = study.worlds[r["world"]]
        a = study.arrays[r["world"]]
        ct, wi, _, _ = study.atlas(r["world"], r["task"])
        dense = a["units"] @ a["queries"][r["task"]]
        keys = unit_keys(w)
        q = w["tasks"][r["task"]]["question"]
        feats = [m.slot_states(enc, c.frame(tok, enc, q), m.codes(ct, wi), projector, independent=independent)
                 .float().cpu().numpy() for enc in (encoder, fp32)]
        for label, ((cb, bb), (cf, bf)) in heads.items():
            ob = ev.unit_order((feats[0] @ cb + bb).astype(np.float64), a["assign"], dense, keys)
            of = ev.unit_order((feats[1] @ cf + bf).astype(np.float64), a["assign"], dense, keys)
            overlap = len(set(ob[:100].tolist()) & set(of[:100].tolist()))
            same = train_found(ob, w, w["tasks"][r["task"]], tok) == train_found(of, w, w["tasks"][r["task"]], tok)
            stable &= overlap >= 95 and same
            rows.append(dict(id=r["id"], regions=w["regions"], head=label, top100_overlap=overlap, needs_stable=same))
    peak = torch.cuda.max_memory_reserved()
    del fp32
    torch.cuda.empty_cache()
    return dict(scored_path="bf16", qualified=bool(stable), rows=rows, peak_reserved_bytes=peak)


def k1_measure(encoder, tok, projectors, deadline):
    import torch
    import r3_model as m
    import r3_v4_train as t
    import score_round2 as ev
    panels = {name: load_unlabelled_panel(name) for name in smoke.PANELS}
    out = defaultdict(list)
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
            out[label].append(dict(corpus=corpus, task=task_id, unit=unit_id, top1=hit, top1_margin=margin, **row))
        t.check(deadline)
    return dict(out)


def smoke_read(panels, tok, encoder, projector, independent, coef, bias, deadline, partner=None):
    import torch
    import r3_model as m
    import r3_v4_train as t
    import score_round2 as ev
    from astra.tools.thermal_guard import thermal_pace

    def logits(fr, ct, wi):
        s = m.slot_states(encoder, fr, m.codes(ct, wi), projector, independent=independent)
        return (s.float().cpu().numpy() @ coef + bias).astype(np.float64)
    rows = {}
    for name, (panel, vectors, queries, means, assign, entries, keys) in panels.items():
        evaluator = ev.EvidenceEvaluator(panel, tok)
        per, orders = [], {}
        for e in entries:
            t.check(deadline)
            d = vectors @ queries[e["index"]]
            sel = ev.witnesses(d, assign, keys, len(means))
            ct, wi = torch.as_tensor(means, device="cuda"), torch.as_tensor(vectors[sel], device="cuda")
            fr = c.frame(tok, encoder, panel["tasks"][e["index"]]["question"])
            clean = logits(fr, ct, wi)
            order = ev.unit_order(clean, assign, d, keys)
            orders[e["id"]] = order.tolist()
            per.append(evaluator.rank_cases(order, e))
            if partner is not None and sum(p["corpus"] == name for p in partner) < 6:
                probe = partner_probe(lambda extra: logits(fr, ct, extra), wi, sel, e, assign, d, keys)
                if probe is not None:
                    partner.append(dict(corpus=name, task=e["id"], **probe))
        rows[name] = dict(per_task=per, summary=ev.summarize(per), orders=orders)
        thermal_pace(target_c=82)
    return rows


def evaluate(args, receipt, deadline):
    import torch
    import r3_model as m
    import r3_v4_train as t
    import reader
    from astra.tools.thermal_guard import thermal_pace
    cfg = c.verify(STUDY_FREEZE, args.study_sha)
    started = time.monotonic()
    independent = args.arm == "independent"
    result = dict(stage="evaluate", arm=args.arm, study_sha256=args.study_sha, study_job=args.study_job,
                  train_result=str(Path(args.train_result).resolve()), train_result_sha256=args.train_result_sha,
                  training_tokens=0, passed=False, smoke_read=False)
    try:
        with c.gpu_environment("atlas_r3_eval"), torch.inference_mode():
            study = t.Study(cfg)
            smoke.check_hash(Path(cfg["head"]), cfg["head_sha256"])
            head = smoke.read_json(Path(cfg["head"]))
            tok, encoder = reader.load_laya()
            pin = t.backbone_sha(encoder)
            report, states = verified_training(args.train_result, args.train_result_sha, args.arm, args.study_sha, cfg, pin)
            result.update(backbone_sha256=pin, selected=report["selected"])

            def projector(step):
                p = m.Projector(encoder.config.hidden_size, "cuda")
                p.load_state_dict({k: v.to("cuda") for k, v in states[step]["model"].items()})
                return p.eval()
            chosen = projector(report["selected"]["step"])
            if not independent:
                # K1 FIRST (codex R3-5, agy B3.1): no head fit and no labelled SMOKE read unless it passes.
                k1 = k1_measure(encoder, tok, dict(selected=chosen, start=projector(0)), deadline)
                result["k1_rows"] = k1
                result["k1"] = k1_verdict(k1["selected"])
                if not result["k1"]["passed"]:
                    result.update(passed=True, stopped="K1 failed: head fit and SMOKE K2 read skipped")
                    raise Stopped
            else:
                result["k1"] = None        # Stage B is not a K1 test; the joint-only routine is not run (codex R3-6)
            thermal_pace(target_c=82)
            x, y, w = head_rows(study, encoder, tok, chosen, independent, head["roster"], deadline)
            coef, bias = ridge_head(x, y, w)
            result["head"] = dict(tasks=len(head["roster"]), rows=len(y), positives=int(y.sum()))
            thermal_pace(target_c=82)
            result["precision"] = precision_qualification(study, tok, encoder, chosen, independent, head, coef, bias, deadline)
            if not result["precision"]["qualified"]:
                result.update(passed=True, stopped="BF16 precision qualification failed: SMOKE K2 read skipped")
                raise Stopped
            thermal_pace(target_c=82)
            import score_round2 as ev
            panels = {name: ev.load_panel(name) for name in smoke.PANELS}
            partner = []
            result["by_corpus"] = smoke_read(panels, tok, encoder, chosen, independent, coef, bias, deadline, partner)
            result.update(smoke_read=True, partner_diagnostic=partner)
            if not independent:
                # R3-8: the zero-SGD step-0 pipeline with the same closed-form head recipe, scored on the same panel.
                start = projector(0)
                xs, ys, ws = head_rows(study, encoder, tok, start, False, head["roster"], deadline)
                cs, bs = ridge_head(xs, ys, ws)
                result["by_corpus_start"] = smoke_read(panels, tok, encoder, start, False, cs, bs, deadline)
            result.update(passed=True, peak_reserved_bytes=torch.cuda.max_memory_reserved())
    except Stopped:
        pass
    except Exception as error:
        result["error"] = f"{type(error).__name__}: {error}"
        t.atomic_json(receipt, dict(result, passed=False, wall_s=time.monotonic() - started))
        raise
    result["wall_s"] = time.monotonic() - started
    t.atomic_json(receipt, result)


def k1_verdict(rows):
    validate_k1_rows(rows)
    by = defaultdict(int)
    wins = [r["scored_slot_cos"] > r["wrong_slot_cos"] for r in rows]
    ties = sum(r["scored_slot_cos"] == r["wrong_slot_cos"] for r in rows)
    for r, win in zip(rows, wins):
        by[r["corpus"]] += win
    margin = float(np.median([r["scored_slot_cos"] - r["wrong_slot_cos"] for r in rows]))
    top1 = sum(bool(r["top1"]) and r["top1_margin"] > 0 for r in rows)
    gates = dict(true_over_wrong=sum(wins) >= K1["true_over_wrong"],
                 per_corpus=min(by[p] for p in smoke.PANELS) >= K1["per_corpus"],
                 median_margin=margin >= K1["median_margin"], top1=top1 >= K1["top1"])
    return dict(passed=all(gates.values()), gates=gates, true_over_wrong=sum(wins), ties=ties,
                losses=len(rows) - sum(wins) - ties, per_corpus=dict(by), median_margin=margin, top1=top1,
                top1_median_margin=float(np.median([r["top1_margin"] for r in rows])))


def k1_attribution(selected_rows, start_rows, selected_step):
    """SGD repair needs a material PAIRED gain over the new step 0 (codex R3-4, opus NB-C)."""
    validate_k1_rows(selected_rows)
    validate_k1_rows(start_rows)
    key = lambda r: (r["corpus"], r["task"], r["unit"])
    a, b = {key(r): r for r in selected_rows}, {key(r): r for r in start_rows}
    if set(a) != set(b) or len(a) != 96:
        raise ValueError("K1 selected and step-0 rows are not paired on the frozen roster")
    win = lambda r: r["scored_slot_cos"] > r["wrong_slot_cos"]
    top = lambda r: bool(r["top1"]) and r["top1_margin"] > 0
    gain_tw = sum(win(a[k]) for k in a) - sum(win(b[k]) for k in a)
    gain_top = sum(top(a[k]) for k in a) - sum(top(b[k]) for k in a)
    start_pass = k1_verdict(start_rows)["passed"]
    if not k1_verdict(selected_rows)["passed"]:
        label = "not_applicable_k1_failed"
    elif selected_step == 0 or start_pass:
        label = "zero_sgd_bridge"
    elif gain_tw >= K1["sgd_repair_gain"] and gain_top >= K1["sgd_repair_gain"]:
        label = "sgd_repair"
    else:
        label = "pass_without_material_sgd_gain"
    return dict(label=label, paired_true_over_wrong_gain=gain_tw, paired_top1_gain=gain_top,
                start_passes_k1=start_pass, selected_step=selected_step)


def load_unlabelled_panel(name):
    import score_round2 as ev

    panel, vectors, queries = smoke.input_panel(name)
    with np.load(smoke.RUN / f"{name}.npz", allow_pickle=False) as atlas:
        means, assign = smoke.normalized(atlas["means"]), atlas["assignments"]
    return panel, vectors, queries, means, assign, [], ev.unit_keys(panel)


def validate_k1_rows(rows):
    keys = [(r["corpus"], r["task"], r["unit"]) for r in rows]
    if keys != k1_rows():
        raise ValueError("K1 rows differ from the frozen 96-key WSP roster")
    for row in rows:
        metrics = (row["scored_slot_cos"], row["wrong_slot_cos"], row["top1_margin"])
        if (any(type(v) not in (float, int) or not math.isfinite(v) for v in metrics)
                or type(row["top1"]) is not bool or row["top1"] != (row["top1_margin"] > 0)):
            raise ValueError("Nonfinite or inconsistent K1 metric")


def validate_precision(precision, expected, regions):
    if precision.get("scored_path") != "bf16":
        raise ValueError("Scored path differs from the frozen precision")
    rows = precision["rows"]
    keys = [(r["id"], r["regions"], r["head"]) for r in rows]
    wanted = [(r["id"], regions[r["world"]], head) for r in expected for head in ("scored", "refit")]
    if keys != wanted or not wanted:
        raise ValueError("Precision engineering roster differs from the frozen study")
    if any(type(r["top100_overlap"]) is not int or not 0 <= r["top100_overlap"] <= 100
           or type(r["needs_stable"]) is not bool for r in rows):
        raise ValueError("Invalid precision row")
    passed = all(r["top100_overlap"] >= 95 and r["needs_stable"] for r in rows)
    if precision.get("qualified") is not passed:
        raise ValueError("Precision result does not replay its engineering rows")
    return passed


def unwrap_smoke(blocks, panels, tokenizer):
    """Reopen frozen sufficient sets and replay ranks and envelope costs from the emitted order."""
    import score_round2 as ev

    if set(blocks) != set(smoke.PANELS):
        raise ValueError("Scored receipt is missing a SMOKE corpus")
    out = {}
    for name in smoke.PANELS:
        panel, _, _, _, _, entries, _ = panels[name]
        block = blocks[name]
        expected = {e["id"]: e for e in entries}
        table = by_id(block["per_task"])
        if table.keys() != expected.keys() or block["orders"].keys() != expected.keys():
            raise ValueError(f"{name}: scored task roster differs from SMOKE")
        evaluator = ev.EvidenceEvaluator(panel, tokenizer)
        replay = []
        for task in block["per_task"]:
            tid = task["id"]
            order = block["orders"][tid]
            if (len(order) != len(panel["units"]) or any(type(i) is not int for i in order)
                    or set(order) != set(range(len(panel["units"])))):
                raise ValueError(f"{name}/{tid}: unit order is not a complete permutation")
            actual = evaluator.rank_cases(np.asarray(order, dtype=np.int64), expected[tid])
            if actual != task:
                raise ValueError(f"{name}/{tid}: ranks, need labels or budgets differ from frozen replay")
            replay.append(actual)
        if ev.summarize(replay) != block["summary"]:
            raise ValueError(f"{name}: stored summary differs from replayed rows")
        out[name] = replay
    return out


def train_inputs(manifest):
    return dict(study_sha256=manifest["study_sha256"], arm=manifest["arm"],
                run_id=manifest["run_id"], attempt=manifest["attempt"],
                manifest_sha256=manifest["manifest_sha256"])


def schedule_exposure(cfg, arm):
    import reader
    import r3_model as m
    from r3_train import schedule

    blob = split_blob()
    order = schedule(blob)
    if smoke.identity(order) != cfg["schedule_sha256"]:
        raise ValueError("Schedule differs from frozen study")
    worlds = {w["name"]: w for w in blob["worlds"]}
    tok = reader.load_tokenizer()
    return [m.exposure(len(tok.encode(worlds[n]["tasks"][i]["question"], add_special_tokens=True)),
                       worlds[n]["regions"], arm == "independent") for n, i in order]


def manifest_resume(manifest):
    argv = manifest["argv"]
    if "--resume" not in argv:
        if manifest.get("resume_from") is not None:
            raise ValueError("Resume metadata has no corresponding argument")
        return None
    prior = manifest["resume_from"]
    path, digest = (argv[argv.index(k) + 1] for k in ("--resume", "--resume-sha"))
    if (path, digest) != (prior["path"], prior["sha256"]):
        raise ValueError("Resume arguments differ from the reviewed checkpoint")
    return prior


def verify_resume(prior, arm, study_sha, cfg, pin=None, *, ancestors=()):
    report, states, _ = verified_training(prior["result"], prior["result_sha256"], arm, study_sha, cfg, pin,
                                         final=False, ancestors=ancestors)
    membership = (prior["step"], prior["path"], prior["sha256"])
    checkpoints = report["checkpoints"]
    committed = checkpoints[-1]
    if (membership != (committed["step"], committed["path"], committed["sha256"])
            or prior["step"] not in cfg["steps"][:-1]
            or (prior["run_id"], prior["attempt"], prior["study_job"]) !=
               (report["run_id"], report["attempt"], report["study_job"])):
        raise ValueError("Resume is different from the prior settled checkpoint")
    return report, states


def verified_training(result_path, result_sha, arm, study_sha, cfg, pin=None, *, final=True, ancestors=()):
    """Verify the queue output, reviewed attempt, exposure and entire checkpoint prefix."""
    import torch
    from astra.tools import training_budget as tb
    from r3_train import STEPS, select

    path = Path(result_path).resolve()
    if path in ancestors:
        raise ValueError("Training resume ancestry is cyclic")
    smoke.check_hash(path, result_sha)
    report = smoke.read_json(path)
    backbone = report["backbone_sha256"]
    if (report["arm"], report["study_sha256"]) != (arm, study_sha) or (pin is not None and backbone != pin):
        raise ValueError("Training result belongs to a different arm, study or backbone")
    run_id, attempt = report["run_id"], report["attempt"]
    if path != (OUT / f"v4-train-{arm}-{run_id}-{attempt}" / "result.json").resolve():
        raise ValueError("Training result path differs from the attempt's canonical artifact")
    shared = tb._load(tb.LEDGER)["reservations"][tb.key(run_id, attempt)]
    sha = report["manifest_sha256"]
    if shared["status"] != "settled" or shared["manifest_sha256"] != sha:
        raise ValueError("Training did not settle under this reviewed manifest")
    smoke.check_hash(Path(shared["manifest"]), sha)
    manifest = smoke.read_json(Path(shared["manifest"]))
    if (manifest["arm"], manifest["study_sha256"], manifest["study_job"], manifest["run_id"], manifest["attempt"]) != (
            arm, study_sha, report["study_job"], run_id, attempt):
        raise ValueError("Manifest scope differs from the training result")
    row = jobs.settled_job(report["study_job"], "train", path, result_sha,
                           train_inputs(dict(manifest, manifest_sha256=sha)), success=final)
    if (row.get("train") != tb.key(run_id, attempt) or row.get("manifest_sha256") != sha
            or row.get("tokens") != shared.get("tokens")):
        raise ValueError("Queue and training ledger disagree on attempt or exposure")
    prior = manifest_resume(manifest)
    if report.get("resumed_from") != prior:
        raise ValueError("Training report resume differs from the reviewed attempt")
    first = prior["step"] if prior else 0
    exposure = schedule_exposure(cfg, arm)
    if manifest["target_tokens"] != sum(exposure[first:]):
        raise ValueError("Reviewed target does not replay frozen exposure")
    rows = report["checkpoints"]
    steps = [r["step"] for r in rows]
    if not steps or steps != [0, *STEPS][:len(steps)] or steps[-1] < first:
        raise ValueError("Checkpoint history is not a contiguous frozen cadence")
    prefix_tokens = sum(exposure[first:steps[-1]])
    committed_updates = steps[-1] - first
    observed = row["tokens"]
    if (type(observed) is not int or not prefix_tokens <= observed <= manifest["target_tokens"]
            or report["training_tokens"] != prefix_tokens or report["optimizer_steps"] != committed_updates):
        raise ValueError("Checkpoint exposure does not match the frozen schedule and worker accounting")
    if prior:
        previous, _ = verify_resume(prior, arm, study_sha, cfg, backbone, ancestors=(*ancestors, path))
        if rows[:len(previous["checkpoints"])] != previous["checkpoints"]:
            raise ValueError("Resumed attempt changed the verified checkpoint prefix")
        if arm == "independent":
            previous_manifest = smoke.read_json(Path(tb._load(tb.LEDGER)["reservations"][
                tb.key(prior["run_id"], prior["attempt"])]["manifest"]))
            if previous_manifest["joint_eval_sha256"] != manifest["joint_eval_sha256"]:
                raise ValueError("Stage B resume changed the authorizing joint evaluation")
    if final and (steps[-1] != STEPS[-1] or not report["passed"] or not report.get("k3_passed")
                  or not shared.get("exposure_met") or shared.get("rc") != 0 or shared.get("hard_stopped")
                  or not row.get("exposure_met") or observed != manifest["target_tokens"]
                  or report.get("selected") != select(rows)):
        raise ValueError("Training attempt failed exposure, K3 or final checkpoint selection")
    states = {}
    for i, r in enumerate(rows):
        smoke.check_hash(Path(r["path"]), r["sha256"])
        state = torch.load(r["path"], weights_only=True, map_location="cpu")
        if (state["arm"], state["study"], state["encoder"], state["schedule"], state["step"], state["dev"]) != (
                arm, study_sha, backbone, cfg["schedule_sha256"], r["step"], r["dev"]):
            raise ValueError("Checkpoint metadata differs from its receipt")
        if (state["checkpoints"] != rows[:i] or
                (r["step"] > first or prior is None) and
                (state["run_id"], state["attempt"], state["study_job"]) != (run_id, attempt, report["study_job"])):
            raise ValueError("Checkpoint belongs to a different attempt or history prefix")
        states[r["step"]] = state
    return report, states, manifest


def verified_eval(path, sha, arm, study_sha, cfg):
    import reader
    import score_round2 as ev

    path = Path(path)
    smoke.check_hash(path, sha)
    rec = smoke.read_json(path)
    if (rec.get("stage") != "evaluate" or rec["arm"] != arm or rec["study_sha256"] != study_sha
            or not rec["passed"] or rec.get("error") or rec.get("training_tokens") != 0):
        raise ValueError("Evaluation is not a passed zero-SGD receipt on this study")
    inputs = eval_inputs(study_sha, arm, rec["train_result"], rec["train_result_sha256"])
    jobs.settled_job(rec["study_job"], "evaluate", path, sha, inputs)
    report, _, manifest = verified_training(rec["train_result"], rec["train_result_sha256"],
                                            arm, study_sha, cfg, rec["backbone_sha256"])
    if rec["selected"] != report["selected"]:
        raise ValueError("Evaluation did not use the selected settled checkpoint")
    if arm == "joint":
        validate_k1_rows(rec["k1_rows"]["start"])
        k1 = k1_verdict(rec["k1_rows"]["selected"])
        if k1 != rec["k1"]:
            raise ValueError("Stored K1 verdict differs from the frozen rows")
        if not k1["passed"] and ("precision" in rec or rec["smoke_read"]):
            raise ValueError("Evaluation continued after the frozen K1 stop")
    elif rec.get("k1") is not None or "k1_rows" in rec:
        raise ValueError("Independent arm must not run joint K1")

    if "precision" in rec:
        smoke.check_hash(Path(cfg["head"]), cfg["head_sha256"])
        roster = smoke.read_json(Path(cfg["head"]))["precision_roster"]
        regions = {w["name"]: w["regions"] for w in split_blob()["worlds"]}
        passed = validate_precision(rec["precision"], roster, regions)
        if passed is not rec["smoke_read"]:
            raise ValueError("SMOKE execution disagrees with precision stop")
    elif rec["smoke_read"] or arm == "independent" or rec["k1"]["passed"]:
        raise ValueError("Missing precision qualification")
    if rec["smoke_read"]:
        panels = {name: ev.load_panel(name) for name in smoke.PANELS}
        tok = reader.load_tokenizer()
        keys = ("by_corpus", "by_corpus_start") if arm == "joint" else ("by_corpus",)
        for key in keys:
            rec[key] = unwrap_smoke(rec[key], panels, tok)
    elif "by_corpus" in rec or "by_corpus_start" in rec:
        raise ValueError("Stopped evaluation includes scored rows")
    return rec, manifest


def verify_stage_b(path, sha, study_sha, cfg, *, joint_path=None, joint_sha=None):
    smoke.check_hash(Path(path), sha)
    decision = smoke.read_json(Path(path))
    if (decision.get("study_sha256") != study_sha or decision.get("stage_b_authorised") is not True
            or decision.get("independent_eval") or
            decision.get("stage_b_pinned_to") != decision.get("joint_eval_sha256")):
        raise ValueError("Stage B requires a Stage A authorization on this study")
    chosen, chosen_sha = Path(decision["joint_eval"]).resolve(), decision["joint_eval_sha256"]
    if joint_path is not None and (chosen, chosen_sha) != (Path(joint_path).resolve(), joint_sha):
        raise ValueError("Stage B authorization belongs to a different joint evaluation")
    joint, _ = verified_eval(chosen, chosen_sha, "joint", study_sha, cfg)
    if not (joint["k1"]["passed"] and joint["smoke_read"] and joint["precision"]["qualified"]
            and k2_absolute(joint["by_corpus"], load_controls())["passed"]):
        raise ValueError("Stage B authorization does not replay Stage A")
    return dict(stage_b_decision=str(Path(path).resolve()), stage_b_decision_sha256=sha,
                joint_eval=str(chosen), joint_eval_sha256=chosen_sha)


def launch_manifest(args):
    from astra.tools import training_budget as tb
    from r3_train import SECONDS

    out = Path(args.out)
    if out.exists():
        raise FileExistsError(out)
    if (not args.batch_epoch or not args.run_id or not args.attempt or args.attempt < 1
            or not 0 < args.seconds <= SECONDS or args.arm not in ("joint", "independent")):
        raise ValueError("Invalid training manifest arguments")
    tb.key(args.run_id, args.attempt)
    cfg = c.verify(STUDY_FREEZE, args.study_sha)
    exposure = schedule_exposure(cfg, args.arm)
    job = f"{args.run_id}-{args.attempt}"
    argv = [str(INTERPRETER), "-B", str(HERE / "r3_v4_train.py"), "--manifest", str(STUDY_FREEZE),
            "--freeze-sha", args.study_sha, "--arm", args.arm, "--study-job", job]
    data_files = [STUDY_FREEZE, DATA_FREEZE, PROTOCOL_FREEZE, data.SPLIT,
                  *(Path(cfg[k]) for k in ("atlas", "vectors", "targets", "init", "head"))]
    stage_b = {}
    if args.arm == "independent":
        if not args.stage_b_decision:
            raise ValueError("Stage B decision required")
        stage_b = verify_stage_b(args.stage_b_decision, smoke.digest(Path(args.stage_b_decision)),
                                 args.study_sha, cfg)
        data_files.extend(Path(stage_b[k]) for k in ("stage_b_decision", "joint_eval"))
    first, extras = 0, {}
    if args.resume:
        if not args.resume_result or not args.resume_result_sha:
            raise ValueError("Resume requires the prior settled training result and its SHA")
        report, _, prior_manifest = verified_training(args.resume_result, args.resume_result_sha,
                                                       args.arm, args.study_sha, cfg, final=False)
        if stage_b and prior_manifest["joint_eval_sha256"] != stage_b["joint_eval_sha256"]:
            raise ValueError("Stage B resume must preserve its joint evaluation")
        last = report["checkpoints"][-1]
        first = last["step"]
        if first not in cfg["steps"][:-1] or Path(args.resume).resolve() != Path(last["path"]).resolve():
            raise ValueError("Resume must use the prior settled attempt's last resumable checkpoint")
        extras["resume_from"] = dict(step=first, path=last["path"], sha256=last["sha256"],
                                     result=str(Path(args.resume_result).resolve()), result_sha256=args.resume_result_sha,
                                     run_id=report["run_id"], attempt=report["attempt"], study_job=report["study_job"])
        argv += ["--resume", last["path"], "--resume-sha", last["sha256"]]
        data_files.extend((Path(last["path"]), Path(args.resume_result)))
    closure = dict(trainer=CODE, data=data_files, eval=(PROTOCOL, *AMENDMENTS, HERE / "r3_v4_run.py"),
                   export=(HERE / "r3_v4_train.py",))
    spec = build_spec(args.run_id, args.attempt, args.seconds, argv, sum(exposure[first:]), closure,
                      args.arm, args.study_sha, args.batch_epoch, INTERPRETER, study_job=job)
    spec.update(stage_b, **extras)
    line = (f"[ram_gb=8] [train run_id={args.run_id} attempt={args.attempt} seconds={args.seconds} "
            f"plan=PLAN review=REVIEW sha256=REVIEW_SHA256] {subprocess.list2cmdline(argv)}")
    receipt = OUT / f"v4-train-{args.arm}-{args.run_id}-{args.attempt}" / "result.json"
    # Digest the exact write_json representation before creating the single reservation.
    import hashlib
    manifest_sha = hashlib.sha256((json.dumps(spec, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()).hexdigest()
    jobs.record_reservation(job, "train", args.seconds, line, receipt,
                            train_inputs(dict(spec, manifest_sha256=manifest_sha)),
                            batch_epoch=args.batch_epoch, manifest=(out, spec))
    smoke.check_hash(out, manifest_sha)
    print(json.dumps(dict(manifest=str(out), manifest_sha256=manifest_sha, queue_line=line), indent=1))


def decide(args):
    cfg = c.verify(STUDY_FREEZE, args.study_sha)
    controls = load_controls()
    joint, _ = verified_eval(args.joint_eval, args.joint_eval_sha, "joint", args.study_sha, cfg)
    decision = dict(study_sha256=args.study_sha, joint_eval=str(Path(args.joint_eval).resolve()), joint_eval_sha256=args.joint_eval_sha,
                    k1=joint["k1"], stage_b_authorised=False, k2_passed=False, reader_closed=False)
    k1 = k1_verdict(joint["k1_rows"]["selected"])
    if k1 != joint["k1"]:
        raise ValueError("Stored K1 verdict differs from its rows")
    decision.update(k1=k1, k1_frozen_start=k1_verdict(joint["k1_rows"]["start"]),
                    k1_attribution=k1_attribution(joint["k1_rows"]["selected"], joint["k1_rows"]["start"],
                                                  joint["selected"]["step"]))
    if not k1["passed"]:
        failed = sorted(g for g, ok in k1["gates"].items() if not ok)
        decision.update(reader_closed=True, closed_scope=(
            "Recipe closed: one Layer-0 affine [centroid, witness] -> soft token into frozen BF16 Laya, MuSiQue-only "
            f"TRAIN, {cfg['steps'][-1]} InfoNCE updates at lr_scale {cfg['lr_scale']}. Failed K1 gates: {failed}. "
            + ("Identity repaired, margin bar not met; NOT a representation ceiling." if failed == ["median_margin"] else
               "This closes the tested recipe only; it is not evidence of a general representation ceiling.")),
            next_if_closed="multi-slot region codes; hop-conditioned reading; late-chunked observation bank")
    elif not joint.get("smoke_read"):
        decision.update(k2_absolute=dict(passed=False, reason=joint.get("stopped")))
    else:
        k2 = k2_absolute(joint["by_corpus"], controls)
        start = k2_absolute(joint["by_corpus_start"], load_controls())
        sgd = k2["complete"] - start["complete"]
        decision.update(k2_absolute=k2, k2_step0=dict(complete=start["complete"], equal_tokens=start["equal_tokens"],
                                                      passed=start["passed"]),
                        k2_attribution=dict(selected_minus_step0=sgd,
                                            label="training_attributable" if sgd >= K2["sgd_attribution_gain"]
                                            else "pipeline_only_not_attributable_to_sgd"),
                        stage_b_authorised=bool(k1["passed"] and k2["passed"] and joint["precision"]["qualified"]),
                        stage_b_pinned_to=args.joint_eval_sha)
    if joint["smoke_read"]:
        decision["harness_candidate"] = ("repaired_reader" if decision["k1_attribution"]["label"] == "sgd_repair"
                                          else "step0_reader")
        decision["harness_action"] = "Offer the candidate to the paired orientation-slot test after zero-SGD E2E qualification"
    else:
        decision.update(harness_candidate=None, harness_action="Keep the zero-SGD orientation route in the harness",
                        stage_b_status="unevaluated: stopped at Stage A")
    if args.independent_eval:
        if not decision["stage_b_authorised"]:
            raise ValueError("An independent evaluation exists without a Stage B authorisation")
        ind, manifest = verified_eval(args.independent_eval, args.independent_eval_sha,
                                      "independent", args.study_sha, cfg)
        auth = verify_stage_b(manifest["stage_b_decision"], manifest["stage_b_decision_sha256"],
                              args.study_sha, cfg, joint_path=args.joint_eval, joint_sha=args.joint_eval_sha)
        if any(manifest.get(k) != v for k, v in auth.items()):
            raise ValueError("Independent manifest authorization has drifted")
        if (not ind.get("smoke_read") or not ind["precision"]["qualified"]
                or ind["precision"]["scored_path"] != joint["precision"]["scored_path"]):
            raise ValueError("Independent arm is unevaluated or not precision-matched")
        a = joined(joint["by_corpus"], load_controls())
        b = joined(ind["by_corpus"], load_controls())
        diff = {cap: sum(tally(a[n], cap)["complete"] - tally(b[n], cap)["complete"] for n in smoke.PANELS)
                for cap in ("100", "equal_tokens")}
        k2_final = bool(k1["passed"] and decision["k2_absolute"]["passed"] and diff["100"] >= K2["over_independent"])
        decision.update(independent_eval=str(Path(args.independent_eval)), independent_eval_sha256=args.independent_eval_sha,
                        stage_b_status="evaluated", joint_minus_independent=diff, k2_passed=k2_final,
                        claim_both_budgets=k2_final and diff["equal_tokens"] >= K2["over_independent"])
    elif joint["smoke_read"]:
        decision["stage_b_status"] = ("unevaluated: awaiting independent attempt (subject to cap)"
                                       if decision["stage_b_authorised"] else "unevaluated: K2 absolute gate")
    if decision["reader_closed"] and (decision["stage_b_authorised"] or decision["k2_passed"]):
        raise AssertionError("Contradictory decision")
    if decision["k2_passed"] and not (k1["passed"] and decision["stage_b_authorised"]):
        raise AssertionError("Contradictory decision")
    smoke.write_json(Path(args.out), decision)
    print(json.dumps({k: v for k, v in decision.items() if k not in ("k2_absolute",)}, indent=1, default=str))


def main():
    ap = argparse.ArgumentParser()
    actions = dict(freeze_protocol=freeze_protocol, freeze_data=freeze_data, reserve=reserve,
                   cancel=lambda a: jobs.cancel(a.study_job), atlas=atlas, init=init, head_audit=head_audit,
                   freeze_study=freeze_study, launch_manifest=launch_manifest, decide=decide)
    ap.add_argument("stage", choices=[k.replace("_", "-") for k in actions])
    for flag in ("--protocol-sha", "--data-sha", "--study-sha", "--encode-receipt", "--atlas-receipt",
                 "--init-receipt", "--head-receipt", "--run-id", "--batch-epoch", "--out", "--resume",
                 "--resume-result", "--resume-result-sha", "--stage-b-decision", "--train-result",
                 "--train-result-sha", "--joint-eval", "--joint-eval-sha", "--independent-eval",
                 "--independent-eval-sha", "--study-job", "--kind"):
        ap.add_argument(flag)
    ap.add_argument("--base-encode", default=str(V2_ENCODE))
    ap.add_argument("--arm", choices=("joint", "independent"))
    ap.add_argument("--attempt", type=int)
    ap.add_argument("--seconds", type=int, default=900)
    args = ap.parse_args()
    jobs.cpu_guard(lambda: actions[args.stage.replace("-", "_")](args))


if __name__ == "__main__":
    main()
