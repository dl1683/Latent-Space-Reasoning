"""Round 3 canonical runner for every zero-SGD stage. Training itself is r3_train.py.

Stages, in order (R3_PROTOCOL.md as amended by R3_AMENDMENT_1.md and R3_AMENDMENT_2.md):
  freeze-protocol  CPU  hash protocol, amendments, code, transitive modules, controls (parent: S1 freeze)
  freeze-data      CPU  rebuild the r3_data audit (v3: DEV rebuilt under the prior-family screen) and pin it
  reserve          CPU  study GPU ledger: reserve seconds for ONE GPU job before it is queued
  encode           GPU  v3: DEV vectors/targets encoded; TRAIN arrays reused from the v2 encode, hash-checked
  atlas            CPU  smoke.build_one clustering at 314/336/1,275 plus structure receipts
  init             CPU  intercept-free closed-form projector init
  head-audit       CPU  alias-aware K2 head labels and the frozen 192-task head roster
  freeze-study     CPU  pin every Stage A/B input, with receipt lineage checks
  launch-manifest  CPU  reserve the train job and write the training_budget run manifest
  evaluate         GPU  custody -> K1 (stop on fail) -> precision qualification -> head -> K2 SMOKE
  decide           CPU  verify everything, apply the frozen K1/K2 bars, authorise Stage B or close the recipe
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import re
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
AMENDMENTS = (HERE / "R3_AMENDMENT_1.md", HERE / "R3_AMENDMENT_2.md")
FREEZE_VERSION = 3      # any change after a freeze gets a new version and new files; frozen files are never edited
PROTOCOL_FREEZE = HERE / f"R3_PROTOCOL_FREEZE_v{FREEZE_VERSION}.json"
DATA_FREEZE = HERE / f"R3_DATA_FREEZE_v{FREEZE_VERSION}.json"
STUDY_FREEZE = HERE / f"R3_STUDY_FREEZE_v{FREEZE_VERSION}.json"
WSP_RECEIPT = c.OUT / "wsp-44e4f72a62b63247216c358b0e2d5ef14ca218abb2791be643df29780726674d.json"
S1_RECEIPT = c.OUT / "s1-6b57d7ad3b24ab8867936415d55b2bc763f518337a983f740d323fcc130a013b.json"
S1_FREEZE = HERE / "S1_D2_V4_R2_FREEZE.json"     # transitively pins S0, SMOKE, labels, panels, banks, Laya, runtime
P10_FREEZE = HERE.parent / "probes/envelope/FREEZE.json"
P10_FREEZE_SHA = "8675c302de0f7f25b0a0b4fd881082364e9a9b7a982b3e20bfc75b7f1644260a"
P10_SCORES = smoke.DATA / f"probes/envelope/{P10_FREEZE_SHA}/SCORES.json"
P10_SCORES_SHA = "4b8ef3dc977e5a60723e8bc0b622b97a84f3cfab3b2451d25931e557014ae615"
V2_ENCODE = OUT / "r3-encode-3a071f69a14a7e87a65823bd62a89379df1d07148e1931c88cbd5e514af1a983.json"
SUTRA = smoke.SUTRA
INTERPRETER = SUTRA / "astra/tools/venv_triton/Scripts/python.exe"
QUEUE_DONE = SUTRA / "astra/lm/baseline/queue.done"
CODE = ("r3_model.py", "r3_data.py", "r3_train.py", "r3_run.py", "r3_qualify.py", "r2_contract.py", "reader.py",
        "smoke.py", "score_round2.py", "round2_data.py", "s0_round2.py")
TRANSITIVE = (smoke.BENCH / "loaders.py", smoke.BENCH / "schema.py", smoke.BENCH / "lexical.py",
              smoke.SPACE / "encode.py", smoke.SPACE / "build_panels.py", smoke.SPACE / "score.py",
              HERE.parents[2] / "experiments/memory/verified_source_tool.py",
              *(SUTRA / f"astra/tools/{n}.py" for n in ("gpu_queue", "training_budget", "thermal_guard", "gpu_guard")))
INIT_ROWS = 8192
DEV_PER_WORLD = 8
ENCODE_SECONDS, EVAL_SECONDS = 600, 900   # hard ceilings; the study reservation can only lower them
GPU_ACTIVE_CAP = 3600   # whole round-3 study: every encode, qualification, training and evaluation job
HEAD_PER_SCALE = 64     # hash-ordered USABLE head-eligible TRAIN tasks per scale for the closed-form K2 head
PRECISION_PER_SCALE = 4     # engineering roster for the precision qualification (TRAIN, outside the head roster)
PRECISION_SUBSET = 16       # head tasks per scale refit in each precision for the precision-specific head check
BURIAL_TOLERANCE = 0.05
S1_CONTROLS = ("flat_dense", "bm25", "dense_bm25_union", "dense_bm25_rrf", "region_centroid_cosine",
               "region_max_witness", "unit_max_witness", "unit_centroid_cosine")
P10_ROWS = ("isolated", "envelope", "late", "isolated_span_mean", "bm25", "dense_bm25_union", "dense_bm25_rrf")
P10_CONTROLS = tuple(f"p10_{enc}_{row}" for enc in ("nomic", "bge") for row in P10_ROWS)
CONTROLS = S1_CONTROLS + P10_CONTROLS      # every zero-SGD non-oracle row on this panel (opus B1, codex R3-1)
K1 = dict(true_over_wrong=77, per_corpus=23, median_margin=0.03, top1=48, sgd_repair_gain=10)
K2 = dict(complete=45, over_best_control=3, equal_tokens_over_best_control=3, over_independent=2,
          family_floor=-1, sgd_attribution_gain=3)
TOKEN_CAP = 2048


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


def publish_npz(path, arrays):
    """Exclusive, atomic .npz publication (agy B4.3)."""
    if path.exists():
        raise FileExistsError(path)
    scratch = path.with_suffix(".tmp")
    with scratch.open("xb") as f:
        np.savez(f, **arrays)
        f.flush()
        os.fsync(f.fileno())
    os.replace(scratch, path)


# ---------------------------------------------------------------- study GPU ledger (codex R3-7, agy B4.3)

LEDGER = OUT / "r3_study_gpu_ledger.json"
LOCK = OUT / "r3_study_gpu_ledger.lockfile"
JOB_KINDS = ("encode", "qualify", "train", "evaluate")
R3_CMD = re.compile(r"reader[\\/]+r3_\w+\.py")
JOB_FLAG = re.compile(r"--study-job\s+\"?([A-Za-z0-9_.-]+)")


class Stopped(Exception):
    """A frozen stop rule fired inside evaluate (K1 or precision); the receipt records it."""


class Infeasible(RuntimeError):
    """The study cap cannot cover the requested GPU job: the result is unevaluated, not raised."""


def _lock(timeout=60.0):
    deadline = time.monotonic() + timeout
    while True:
        try:
            fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode())
            os.close(fd)
            return
        except FileExistsError:
            if time.monotonic() > deadline:
                raise TimeoutError(f"Study ledger lock held: {LOCK}")
            time.sleep(0.2)


def queue_rows(done):
    rows = []
    for line in Path(done).read_text(encoding="utf-8-sig").splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if R3_CMD.search(row.get("cmd", "")):
            rows.append(row)
    return rows


def ledger_state(ledger=LEDGER, done=QUEUE_DONE, cap=GPU_ACTIVE_CAP):
    """Conservative spend: every settled r3 queue row (active GPU s, or wall when active is unknown),
    plus the full reserved seconds of every job with no settled queue row yet."""
    jobs = smoke.read_json(ledger)["jobs"] if Path(ledger).exists() else {}
    settled, legacy = {}, []
    for row in queue_rows(done):
        charge = row["active_gpu_s"] if row.get("active_gpu_s") is not None else row["s"]
        match = JOB_FLAG.search(row["cmd"])
        if match is None:
            legacy.append(dict(cmd=row["cmd"][:200], charge=float(charge), rc=row.get("rc"), utc=row.get("utc")))
        elif match.group(1) in settled:
            raise ValueError(f"Two settled queue rows for study job {match.group(1)}")
        else:
            settled[match.group(1)] = dict(charge=float(charge), rc=row.get("rc"), outcome=row.get("outcome"),
                                           wall_s=row.get("s"), active_gpu_s=row.get("active_gpu_s"))
    outstanding = {j: float(r["seconds"]) for j, r in jobs.items() if j not in settled}
    spent = sum(r["charge"] for r in legacy) + sum(r["charge"] for r in settled.values()) + sum(outstanding.values())
    return dict(cap=cap, spent=spent, remaining=cap - spent, jobs=jobs, settled=settled,
                outstanding=outstanding, legacy=legacy)


def reserve_job(job, kind, seconds, ledger=LEDGER, done=QUEUE_DONE, cap=GPU_ACTIVE_CAP):
    if kind not in JOB_KINDS or not re.fullmatch(r"[A-Za-z0-9_.-]+", job) or not 0 < seconds:
        raise ValueError("Invalid study job reservation")
    _lock()
    try:
        state = ledger_state(ledger, done, cap)
        if job in state["jobs"] or job in state["settled"]:
            raise ValueError(f"Study job {job} already exists; a retry needs a new job id")
        if state["spent"] + seconds > cap:
            raise Infeasible(f"Study cap: spent {state['spent']:.1f} s + {seconds} s > {cap} s")
        jobs = dict(state["jobs"])
        jobs[job] = dict(kind=kind, seconds=float(seconds), reserved_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        scratch = Path(str(ledger) + ".writing")
        scratch.write_text(json.dumps(dict(cap=cap, jobs=jobs), indent=1), encoding="utf-8")
        os.replace(scratch, ledger)
        return jobs[job]
    finally:
        os.remove(LOCK)


def reservation(job, kind, ledger=LEDGER, done=QUEUE_DONE):
    """The running GPU stage must own an unsettled reservation of its kind; its seconds cap the stage."""
    state = ledger_state(ledger, done)
    row = state["jobs"].get(job)
    if row is None or row["kind"] != kind or job in state["settled"]:
        raise PermissionError(f"No open {kind} reservation for study job {job}")
    return row


def settled_job(job, kind, ledger=LEDGER, done=QUEUE_DONE, success=True):
    state = ledger_state(ledger, done)
    row = state["jobs"].get(job)
    if (row is None or row["kind"] != kind or job not in state["settled"]
            or (success and state["settled"][job]["rc"] != 0)):
        raise ValueError(f"Study job {job} is not a settled successful {kind} job")
    return dict(row, **state["settled"][job])


def reserve(args):
    print(json.dumps(reserve_job(args.study_job, args.kind, args.seconds), indent=1))
    print(json.dumps({k: v for k, v in ledger_state().items() if k != "jobs"}, indent=1, default=str))


# ---------------------------------------------------------------- freezes

def freeze_protocol(_args):
    c.freeze(PROTOCOL_FREEZE, (PROTOCOL, *AMENDMENTS, *code_files(), *TRANSITIVE, WSP_RECEIPT, S1_RECEIPT,
                               P10_FREEZE, P10_SCORES), parents=(S1_FREEZE,),
             stage="r3_protocol", k1=K1, k2=K2, controls=CONTROLS, version=FREEZE_VERSION, cap_s=GPU_ACTIVE_CAP)


def freeze_data(args):
    c.verify(PROTOCOL_FREEZE, args.protocol_sha)
    receipt = data.verify()
    c.freeze(DATA_FREEZE, (data.SPLIT, data.AUDIT, data.SPLIT_V2), parents=(PROTOCOL_FREEZE,), stage="r3_data",
             worlds=receipt["worlds"], verified_conflicts=receipt["verified_conflicts"],
             short_exact_repeats=receipt["short_exact_repeats"])


def split_blob():
    return smoke.read_json(data.SPLIT)


# ---------------------------------------------------------------- encode (GPU, zero SGD)

def reused_train_arrays(blob, base_receipt):
    """v3 keeps TRAIN byte-identical: reuse its v2 arrays after proving the worlds and arrays are unchanged."""
    base = smoke.read_json(base_receipt)
    old = smoke.read_json(data.SPLIT_V2)
    if not base["passed"] or blob.get("train_from_sha256") != smoke.digest(data.SPLIT_V2):
        raise ValueError("Base encode or base split is not the v2 record")
    if [w for w in blob["worlds"] if w["split"] == "train"] != [w for w in old["worlds"] if w["split"] == "train"]:
        raise ValueError("TRAIN worlds differ from v2: re-encode everything")
    for key in ("vectors", "targets", "lexical"):
        smoke.check_hash(Path(base[key]), base[key + "_sha256"])
    return base


def encode(args):
    import torch
    c.verify(DATA_FREEZE, args.data_sha)
    job = reservation(args.study_job, "encode")
    paths = {k: OUT / f"r3-{k}-{args.data_sha}.npz" for k in ("vectors", "targets", "lexical")}
    receipt = OUT / f"r3-encode-{args.data_sha}.json"
    if receipt.exists() or any(p.exists() for p in paths.values()):
        raise FileExistsError("Encode outputs already exist")
    seconds = min(ENCODE_SECONDS, job["seconds"])
    timer = watchdog(seconds, receipt, dict(stage="encode", study_job=args.study_job))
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
        timer.cancel()
        from r3_train import atomic_json
        atomic_json(receipt, dict(passed=True, stage="encode", data_sha256=args.data_sha, nomic=cost,
                                  study_job=args.study_job, reused_train_from=str(Path(args.base_encode)),
                                  reused_train_from_sha256=smoke.digest(Path(args.base_encode)),
                                  embedding_rms=embedding_rms, peak_reserved_bytes=peak,
                                  wall_s=time.monotonic() - started,
                                  **{k: str(p) for k, p in paths.items()},
                                  **{k + "_sha256": smoke.digest(p) for k, p in paths.items()}, training_tokens=0))
        c.announce(receipt)
    except Exception as error:
        timer.cancel()
        from r3_train import atomic_json
        if not receipt.exists():
            atomic_json(receipt, dict(stage="encode", passed=False, study_job=args.study_job,
                                      error=f"{type(error).__name__}: {error}"))
        raise


def rebind_encode(args):
    """Bind a prior zero-SGD encode to a new data freeze when the split bytes are identical (protocol-only change)."""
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


# ---------------------------------------------------------------- atlas + init + head audit (CPU)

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


def encode_receipt(path):
    enc = smoke.read_json(Path(path))
    if not enc["passed"]:
        raise ValueError("Encode receipt did not pass")
    c.verify(DATA_FREEZE, enc["data_sha256"])
    for key in ("vectors", "targets", "lexical"):
        smoke.check_hash(Path(enc[key]), enc[key + "_sha256"])
    return enc


def atlas(args):
    enc = encode_receipt(args.encode_receipt)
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
            stats[w["name"]]["singleton_fraction"] = float((np.bincount(assign) == 1).mean())
    train = [s for n, s in stats.items() if "-train-" in n]
    pooled = sum(s["positive_not_witness"] for s in train) / max(sum(s["positive_regions"] for s in train), 1)
    reference = smoke_burial()
    bar = reference["musique_eval80"]["rate"] - BURIAL_TOLERANCE   # v2 rule (R3_AMENDMENT_1.md)
    publish_npz(out, arrays)
    report = dict(atlas=str(out), atlas_sha256=smoke.digest(out), stats=stats, smoke_reference=reference,
                  encode_receipt=str(Path(args.encode_receipt)), encode_receipt_sha256=smoke.digest(Path(args.encode_receipt)),
                  train_positive_not_witness_rate=pooled, structure_bar=bar, structure_gate=pooled >= bar)
    smoke.write_json(OUT / f"r3-atlas-{enc['data_sha256']}.json", report)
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
    out = OUT / f"r3-init-{at['atlas_sha256']}.npz"
    publish_npz(out, dict(weight=weight))
    smoke.write_json(out.with_suffix(".json"), dict(init=str(out), init_sha256=smoke.digest(out),
                                                    atlas_sha256=at["atlas_sha256"],
                                                    embedding_rms=enc["embedding_rms"], **stats))
    print(stats)


def head_roster(split, arrays):
    """Frozen K2 head roster: per scale, the first HEAD_PER_SCALE hash-ordered TRAIN tasks whose
    alias-aware labels have >= 1 positive and >= 1 negative region (codex R3-3)."""
    roster, counts = [], {}
    for w in split["worlds"]:
        if w["split"] != "train":
            continue
        assign = arrays[w["name"]]
        order = sorted((i for i, task in enumerate(w["tasks"]) if data.head_eligible(task)),
                       key=lambda i: smoke.identity(["r3-head", w["name"], w["tasks"][i]["id"]]))
        taken = 0
        usable = unknown = mixed_positive = 0
        for ti in order:
            pos, neg, unk = data.head_labels(w, w["tasks"][ti], assign)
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
    out = OUT / f"r3-head-{at['atlas_sha256']}.json"
    smoke.write_json(out, dict(atlas_sha256=at["atlas_sha256"], policy="positive-over-distractor; alias-aware; "
                               "answer mentions outside support are unknown (R3_AMENDMENT_2.md)",
                               counts=counts, roster=roster, precision_roster=precision_roster(blob, roster),
                               positive_rows=sum(len(r["pos"]) for r in roster),
                               negative_rows=sum(len(r["neg"]) for r in roster)))
    print(out, counts)


def freeze_study(args):
    import r3_model
    import r3_train as t
    enc = encode_receipt(args.encode_receipt)
    at = atlas_receipt(args.atlas_receipt, args.encode_receipt)
    ini = smoke.read_json(Path(args.init_receipt))
    head = smoke.read_json(Path(args.head_receipt))
    smoke.check_hash(Path(ini["init"]), ini["init_sha256"])
    data_pins = smoke.read_json(DATA_FREEZE)["sha256"]
    if (enc["data_sha256"] != smoke.digest(DATA_FREEZE) or data_pins[data.SPLIT.resolve().as_posix()] != smoke.digest(data.SPLIT)
            or ini["atlas_sha256"] != at["atlas_sha256"] or head["atlas_sha256"] != at["atlas_sha256"]):
        raise ValueError("Receipt lineage: encode, atlas, init and head audit are not one chain on this data freeze")
    blob = split_blob()
    order, dev = t.schedule(blob), t.dev_roster(blob, DEV_PER_WORLD)
    worlds = {w["name"]: w for w in blob["worlds"]}
    fields = dict(stage="r3_study", split=str(data.SPLIT), split_sha256=smoke.digest(data.SPLIT),
                  atlas=at["atlas"], atlas_sha256=at["atlas_sha256"], vectors=enc["vectors"],
                  vectors_sha256=enc["vectors_sha256"], targets=enc["targets"], targets_sha256=enc["targets_sha256"],
                  init=ini["init"], init_sha256=ini["init_sha256"], embedding_rms=enc["embedding_rms"],
                  head=str(Path(args.head_receipt)), head_sha256=smoke.digest(Path(args.head_receipt)),
                  steps=list(t.STEPS), lr_scale=t.LR_SCALE, tau=r3_model.TAU, scored_precision="bf16",
                  dev_per_world=DEV_PER_WORLD, schedule_sha256=smoke.identity(order), dev_sha256=smoke.identity(dev),
                  dev_roster=[[n, i, worlds[n]["tasks"][i]["id"]] for n, i in dev])
    files = (data.SPLIT, Path(at["atlas"]), Path(enc["vectors"]), Path(enc["targets"]), Path(ini["init"]),
             Path(args.encode_receipt), Path(args.atlas_receipt), Path(args.init_receipt), Path(args.head_receipt))
    c.freeze(STUDY_FREEZE, files, parents=(DATA_FREEZE,), **fields)


# ---------------------------------------------------------------- launch

def build_spec(run_id, attempt, seconds, argv, target_tokens, closure_files, arm, study_sha, batch_epoch, interpreter,
               study_job=None):
    if not batch_epoch:
        raise ValueError("The live dated batch epoch must be bound in the manifest")
    return dict(run_id=run_id, attempt=attempt, seconds=seconds, deadline_clock="wall", argv=[str(a) for a in argv],
                target_tokens=target_tokens, interpreter_sha256=smoke.digest(Path(interpreter)),
                closure={role: {str(Path(p).resolve()): smoke.digest(Path(p)) for p in files}
                         for role, files in closure_files.items()},
                arm=arm, study_sha256=study_sha, vram_gb=6, ram_gb=8, batch_epoch=batch_epoch, study_job=study_job)


def launch_manifest(args):
    """Reserve the study GPU seconds, then write the training_budget manifest; nothing is queued here."""
    import torch
    import r3_model as m
    import r3_train as t
    import reader
    if args.seconds > t.SECONDS:
        raise ValueError("Reservation exceeds the frozen per-arm cap")
    cfg = c.verify(STUDY_FREEZE, args.study_sha)
    blob = split_blob()
    order = t.schedule(blob)
    tok = reader.load_tokenizer()
    worlds = {w["name"]: w for w in blob["worlds"]}
    exposure = [m.exposure(len(tok.encode(worlds[n]["tasks"][i]["question"], add_special_tokens=True)),
                           worlds[n]["regions"], args.arm == "independent") for n, i in order]
    job = f"{args.run_id}-{args.attempt}"
    argv = [str(INTERPRETER), "-B", str(HERE / "r3_train.py"), "--manifest", str(STUDY_FREEZE),
            "--freeze-sha", args.study_sha, "--arm", args.arm, "--study-job", job]
    first, data_files = 0, [STUDY_FREEZE, DATA_FREEZE, PROTOCOL_FREEZE, data.SPLIT,
                            *(Path(cfg[k]) for k in ("atlas", "vectors", "targets", "init"))]
    if args.resume:
        resume = Path(args.resume)
        state = torch.load(resume, weights_only=True, map_location="cpu")
        if state["arm"] != args.arm or state["study"] != args.study_sha or state["step"] not in t.STEPS[:-1]:
            raise ValueError("Resume checkpoint belongs to a different arm, study or cadence")
        first = state["step"]
        argv += ["--resume", str(resume.resolve()), "--resume-sha", smoke.digest(resume)]
        data_files.append(resume)
    closure_files = dict(trainer=code_files(), data=tuple(data_files),
                         eval=(PROTOCOL, *AMENDMENTS, HERE / "r3_run.py"), export=(HERE / "r3_train.py",))
    if args.arm == "independent":
        decision = smoke.read_json(Path(args.stage_b_decision))
        if not decision.get("stage_b_authorised") or decision.get("study_sha256") != args.study_sha:
            raise ValueError("Stage B is not authorised by the Stage A decision on this study")
    reserve_job(job, "train", args.seconds)          # atomic study-cap reservation BEFORE the manifest exists
    spec = build_spec(args.run_id, args.attempt, args.seconds, argv, int(sum(exposure[first:])), closure_files,
                      args.arm, args.study_sha, args.batch_epoch, INTERPRETER, study_job=job)
    if args.arm == "independent":
        spec.update(stage_b_decision=str(Path(args.stage_b_decision).resolve()),
                    stage_b_decision_sha256=smoke.digest(Path(args.stage_b_decision)))
    smoke.write_json(Path(args.out), spec)
    line = (f"[ram_gb=8] [train run_id={args.run_id} attempt={args.attempt} seconds={args.seconds} "
            f"plan=PLAN review=REVIEW sha256=REVIEW_SHA256] {subprocess.list2cmdline(argv)}")
    print(json.dumps(dict(manifest=args.out, manifest_sha256=smoke.digest(Path(args.out)), queue_line=line), indent=1))


# ---------------------------------------------------------------- training custody (codex R3-5, agy B4.2)

def verified_training(result_path, result_sha, arm, study_sha, cfg, pin, *, final=True):
    """Admit only a settled, successful, exposure-matched attempt whose every checkpoint verifies."""
    import torch
    import r3_train as t
    from astra.tools import training_budget as tb
    smoke.check_hash(Path(result_path), result_sha)
    report = smoke.read_json(Path(result_path))
    if report["arm"] != arm or report["study_sha256"] != study_sha or report.get("backbone_sha256") != pin:
        raise ValueError("Training result belongs to a different arm, study or backbone")
    row = tb._load(tb.LEDGER)["reservations"][tb.key(report["run_id"], report["attempt"])]
    if row["status"] != "settled" or row["manifest_sha256"] != report["manifest_sha256"]:
        raise ValueError("Training attempt is not settled under its reviewed manifest")
    smoke.check_hash(Path(row["manifest"]), row["manifest_sha256"])
    manifest = smoke.read_json(Path(row["manifest"]))
    if (manifest["arm"], manifest["study_sha256"], manifest["study_job"]) != (arm, study_sha, report["study_job"]):
        raise ValueError("Manifest scope differs from the training result")
    settled_job(report["study_job"], "train", success=final)
    first = report.get("resumed_from", {}).get("step", 0)
    if final:
        if (not report["passed"] or row.get("rc") != 0 or not row.get("exposure_met") or row.get("hard_stopped")
                or report["training_tokens"] != manifest["target_tokens"] or row.get("tokens") != manifest["target_tokens"]
                or report["optimizer_steps"] != t.STEPS[-1] - first or not report.get("k3_passed")):
            raise ValueError("Training attempt failed exposure, K3 or settlement")
    if "resumed_from" in report:
        prior = report["resumed_from"]
        previous = OUT / f"train-{arm}-{prior['run_id']}-{prior['attempt']}" / "result.json"
        verified_training(previous, smoke.digest(previous), arm, study_sha, cfg, pin, final=False)
    rows = report["checkpoints"]
    if final and [r["step"] for r in rows] != [0, *t.STEPS]:
        raise ValueError("Checkpoint history is incomplete")
    states = {}
    for r in rows:
        smoke.check_hash(Path(r["path"]), r["sha256"])
        state = torch.load(r["path"], weights_only=True, map_location="cpu")
        if (state["arm"], state["study"], state["encoder"], state["schedule"], state["step"]) != (
                arm, study_sha, pin, cfg["schedule_sha256"], r["step"]) or state["dev"] != r["dev"]:
            raise ValueError(f"Checkpoint {r['path']} metadata differs from its receipt")
        states[r["step"]] = state
    if final and t.select(rows) != report["selected"]:
        raise ValueError("Selected checkpoint does not replay the frozen selection rule")
    return report, states


# ---------------------------------------------------------------- evaluate (GPU, zero SGD)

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
    import r3_train as t
    feats, labels, weights = [], [], []
    for r in roster:
        t.check(deadline)
        w = study.worlds[r["world"]]
        pos, neg, _ = data.head_labels(w, w["tasks"][r["task"]], study.arrays[r["world"]]["assign"])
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


def ridge_head(x, y, w, ridge=0.1):
    """Weighted closed-form ridge with intercept (same estimator as the round-2 head)."""
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    mx, my = np.average(x, axis=0, weights=w), np.average(y, weights=w)
    xc, yc = (x - mx) * np.sqrt(w)[:, None], (y - my) * np.sqrt(w)
    gram = xc.T @ xc
    gram.flat[::len(gram) + 1] += ridge * gram.trace() / len(gram)
    coef = np.linalg.solve(gram, xc.T @ yc)
    return coef.astype(np.float32), np.float32(my - mx @ coef)


def train_found(order, world, task, tok):
    """Official-support needs found at U=100 and inside the 2,048-token prefix (engineering roster only)."""
    index = {u["id"]: i for i, u in enumerate(world["units"])}
    titles = {p["id"]: p["title"] for p in world["paragraphs"]}
    rank = np.empty(len(order), dtype=np.int64)
    rank[order] = np.arange(1, len(order) + 1)
    total, cap = 0, 0
    for i in order:
        u = world["units"][int(i)]
        total += len(tok.encode(f"Source {u['paragraph'][:16]} | {titles[u['paragraph']]}\n{u['text']}",
                                add_special_tokens=False))
        if total > TOKEN_CAP:
            break
        cap += 1
    out = {}
    for k, n in enumerate(task["needs"]):
        best = min(int(rank[index[u]]) for u in n["answer_units"])
        out[k] = (best <= 100, best <= cap)
    return out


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
    import r3_train as t
    import score_round2 as ev
    panels = {name: ev.load_panel(name) for name in smoke.PANELS}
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
    return dict(out), panels


def smoke_read(panels, tok, encoder, projector, independent, coef, bias, deadline, partner=None):
    import torch
    import r3_model as m
    import r3_train as t
    import score_round2 as ev
    from astra.tools.thermal_guard import thermal_pace

    def logits(fr, ct, wi):
        s = m.slot_states(encoder, fr, m.codes(ct, wi), projector, independent=independent)
        return (s.float().cpu().numpy() @ coef + bias).astype(np.float64)
    rows = {}
    for name, (panel, vectors, queries, means, assign, entries, keys) in panels.items():
        evaluator = ev.EvidenceEvaluator(panel, tok)
        per = []
        for e in entries:
            t.check(deadline)
            d = vectors @ queries[e["index"]]
            sel = ev.witnesses(d, assign, keys, len(means))
            ct, wi = torch.as_tensor(means, device="cuda"), torch.as_tensor(vectors[sel], device="cuda")
            fr = c.frame(tok, encoder, panel["tasks"][e["index"]]["question"])
            clean = logits(fr, ct, wi)
            per.append(evaluator.rank_cases(ev.unit_order(clean, assign, d, keys), e))
            if partner is not None and sum(p["corpus"] == name for p in partner) < 6:
                probe = partner_probe(lambda extra: logits(fr, ct, extra), wi, sel, e, assign, d, keys)
                if probe is not None:
                    partner.append(dict(corpus=name, task=e["id"], **probe))
        rows[name] = dict(per_task=per, summary=ev.summarize(per))
        thermal_pace(target_c=82)
    return rows


def evaluate(args):
    import torch
    import r3_model as m
    import r3_train as t
    import reader
    from astra.tools.thermal_guard import thermal_pace
    cfg = c.verify(STUDY_FREEZE, args.study_sha)
    job = reservation(args.study_job, "evaluate")
    receipt = OUT / f"r3-eval-{args.arm}-{args.study_job}.json"     # recoverable by attempt id (codex R3-7)
    if receipt.exists():
        raise FileExistsError(receipt)
    seconds = min(EVAL_SECONDS, job["seconds"])
    timer = watchdog(seconds, receipt, dict(stage="evaluate", arm=args.arm, study_job=args.study_job))
    started = time.monotonic()
    deadline = started + seconds - 30
    independent = args.arm == "independent"
    result = dict(stage="evaluate", arm=args.arm, study_sha256=args.study_sha, study_job=args.study_job,
                  train_result=str(Path(args.train_result)), train_result_sha256=args.train_result_sha,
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
                k1, panels = k1_measure(encoder, tok, dict(selected=chosen, start=projector(0)), deadline)
                result["k1_rows"] = k1
                result["k1"] = k1_verdict(k1["selected"])
                if not result["k1"]["passed"]:
                    result.update(passed=True, stopped="K1 failed: head fit and SMOKE K2 read skipped")
                    raise Stopped
            else:
                import score_round2 as ev
                panels = {name: ev.load_panel(name) for name in smoke.PANELS}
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
        timer.cancel()
        t.atomic_json(receipt, dict(result, passed=False, wall_s=time.monotonic() - started))
        raise
    timer.cancel()
    result["wall_s"] = time.monotonic() - started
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
        if not sd > 0:          # codex N1, agy B3.6: same fallback as the scorer (flat order)
            return int(ev.stable_rank(dense, keys).argsort()[focal]) + 1
        z = np.clip((fixed - mu) / sd, -3, 3)
        return int(ev.stable_rank(dense + ev.ALPHA * z[assign], keys).argsort()[focal]) + 1

    return dict(partner_delta=float(wrong[region] - clean[region]), unrelated_delta=float(edited[region] - clean[region]),
                clean_rank=frozen_rank(clean), wrong_rank=frozen_rank(wrong), unrelated_rank=frozen_rank(edited),
                degenerate=not sd > 0)


# ---------------------------------------------------------------- controls (CPU)

def row_signature(r):
    return (r["id"], tuple((n["label"], n["rank"], n["authority"], n["zero_overlap"]) for n in r["needs"]),
            tuple((k, r["budgets"][k]["opened_units"], r["budgets"][k]["delivered_tokens"]) for k in ("100", "equal_tokens")))


def load_controls():
    """Every zero-SGD flat control: the eight S1 rows plus all fourteen P10 rows (codex R3-1, opus B1).

    Joined by panel and task id; P10's freeze must pin the same SMOKE manifest, adjudicated labels,
    evaluator, envelope tokenizer path and budget convention, and its isolated Nomic rows must equal
    S1's flat rows task for task (the same-roster receipt)."""
    s1 = smoke.read_json(S1_RECEIPT)["by_corpus"]   # hash-pinned by the protocol freeze that decide() verifies
    smoke.check_hash(P10_FREEZE, P10_FREEZE_SHA)
    smoke.check_hash(P10_SCORES, P10_SCORES_SHA)
    p10 = smoke.read_json(P10_SCORES)
    pins = smoke.read_json(P10_FREEZE)["sha256"]
    if p10["freeze_sha256"] != P10_FREEZE_SHA or p10["training_tokens"] != 0:
        raise ValueError("P10 scores are not bound to their freeze")
    for name in ("SMOKE_D2_V4.json", "round2_dolphin_labels.json", "round2_musique_labels.json",
                 "round2_icici_labels.json", "score_round2.py", "smoke.py", "reader.py", "r2_contract.py"):
        if pins[name] != smoke.digest(HERE / name):
            raise ValueError(f"P10 used a different {name}")
    out = {}
    for n in smoke.PANELS:
        out[n] = {k: s1[n][k]["per_task"] for k in S1_CONTROLS}
        for enc in ("nomic", "bge"):
            for row in P10_ROWS:
                out[n][f"p10_{enc}_{row}"] = p10["by_panel"][n][enc][row]["per_task"]
        for p10_row, s1_row in (("isolated", "flat_dense"), ("bm25", "bm25"), ("dense_bm25_union", "dense_bm25_union"),
                                ("dense_bm25_rrf", "dense_bm25_rrf")):
            if list(map(row_signature, out[n][f"p10_nomic_{p10_row}"])) != list(map(row_signature, out[n][s1_row])):
                raise ValueError(f"P10 {p10_row} differs from S1 {s1_row} on {n}: different roster or convention")
    if set(out[smoke.PANELS[0]]) != set(CONTROLS):
        raise AssertionError("Control set differs from the frozen CONTROLS")
    return out


def by_id(rows):
    table = {r["id"]: r for r in rows}
    if len(table) != len(rows):
        raise ValueError("Repeated task id")
    return table


def tally(rows, cap):
    import score_round2 as ev
    hits = [ev.outcome(r, cap) for r in rows]
    return dict(complete=sum(len(h) == len(r["needs"]) for r, h in zip(rows, hits)),
                zero_overlap=sum(n["zero_overlap"] and n["label"] in h for r, h in zip(rows, hits) for n in r["needs"]),
                authority=sum(n["authority"] and n["label"] in h for r, h in zip(rows, hits) for n in r["needs"]))


def joined(arm, controls):
    """Align arm rows to the control roster by task id (codex R3-5: never zip by position)."""
    out = {}
    for n in smoke.PANELS:
        ids = [r["id"] for r in controls[n]["flat_dense"]]
        table = by_id(arm[n])
        if set(table) != set(ids):
            raise ValueError(f"{n}: arm task roster differs from the control roster")
        out[n] = [table[i] for i in ids]
        for k in CONTROLS:
            ctable = by_id(controls[n][k])
            if set(ctable) != set(ids):
                raise ValueError(f"{n}/{k}: control roster drift")
            controls[n][k] = [ctable[i] for i in ids]
    return out


def k1_verdict(rows):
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


def pooled_paired(arm, controls, k, cap):
    import score_round2 as ev
    out = dict(delta=0, wins=0, losses=0, gained=[], lost=[])
    for n in smoke.PANELS:
        p = ev.paired(arm[n], controls[n][k], cap)
        out["delta"] += p["delta"]
        out["wins"] += p["wins"]
        out["losses"] += p["losses"]
        out["gained"] += [f"{n}/{t['id']}" for t in p["tasks"] if t["complete"] > 0]
        out["lost"] += [f"{n}/{t['id']}" for t in p["tasks"] if t["complete"] < 0]
    return out


def k2_absolute(arm, controls):
    """K2 against EVERY flat control at both budgets, joined by task id."""
    import score_round2 as ev
    arm = joined(arm, controls)
    pooled = lambda rows_by, cap: {f: sum(tally(rows_by[n], cap)[f] for n in smoke.PANELS)
                                   for f in ("complete", "zero_overlap", "authority")}
    ctl = {k: dict(u100=pooled({n: controls[n][k] for n in smoke.PANELS}, "100"),
                   eq=pooled({n: controls[n][k] for n in smoke.PANELS}, "equal_tokens")) for k in CONTROLS}
    a100, aeq = pooled(arm, "100"), pooled(arm, "equal_tokens")
    best = max(v["u100"]["complete"] for v in ctl.values())
    best_eq = max(v["eq"]["complete"] for v in ctl.values())
    family = {n: tally(arm[n], "100")["complete"] - tally(controls[n]["flat_dense"], "100")["complete"]
              for n in smoke.PANELS}
    authority_losses = []
    for n in smoke.PANELS:
        for a, b in zip(arm[n], controls[n]["flat_dense"], strict=True):
            labels = {x["label"] for x in a["needs"] if x["authority"]}
            authority_losses += [(n, a["id"], l) for l in sorted(labels & (ev.outcome(b, "100") - ev.outcome(a, "100")))]
    gates = dict(complete=a100["complete"] >= max(K2["complete"], best + K2["over_best_control"]),
                 equal_tokens=aeq["complete"] >= best_eq + K2["equal_tokens_over_best_control"],
                 family=min(family.values()) >= K2["family_floor"], authority=not authority_losses,
                 zero_overlap=a100["zero_overlap"] >= ctl["flat_dense"]["u100"]["zero_overlap"])
    paired = {k: {cap: pooled_paired(arm, controls, k, cap) for cap in ("100", "equal_tokens")} for k in CONTROLS}
    rescues = 0
    for n in smoke.PANELS:
        for i, a in enumerate(arm[n]):
            flat = set().union(*(ev.outcome(controls[n][k][i], "100") for k in CONTROLS))
            rescues += len(ev.outcome(a, "100") - flat)
    return dict(passed=all(gates.values()), gates=gates, complete=a100["complete"], equal_tokens=aeq["complete"],
                bar_u100=max(K2["complete"], best + K2["over_best_control"]),
                bar_equal_tokens=best_eq + K2["equal_tokens_over_best_control"],
                best_control=best, best_control_equal_tokens=best_eq,
                best_control_name=max(ctl, key=lambda k: ctl[k]["u100"]["complete"]),
                family_vs_flat_dense=family, authority_losses=authority_losses,
                zero_overlap=a100["zero_overlap"], authority=a100["authority"],
                reach_vs_late=dict(zero_overlap=ctl["p10_nomic_late"]["u100"]["zero_overlap"],
                                   authority=ctl["p10_nomic_late"]["u100"]["authority"]),
                controls=ctl, paired=paired, rescues_over_union_of_flat_hits=rescues)


def verified_eval(path, sha, arm, study_sha):
    """Hash-bound evaluation receipt from a settled job; summaries are RECOMPUTED from per-task rows."""
    import score_round2 as ev
    smoke.check_hash(Path(path), sha)
    rec = smoke.read_json(Path(path))
    if rec["arm"] != arm or rec["study_sha256"] != study_sha or not rec["passed"] or rec.get("error"):
        raise ValueError(f"{arm} evaluation is not a passed receipt on this study")
    settled_job(rec["study_job"], "evaluate")
    for key in ("by_corpus", "by_corpus_start"):
        for n, block in rec.get(key, {}).items():
            if ev.summarize(block["per_task"]) != block["summary"]:
                raise ValueError(f"{arm}/{key}/{n}: stored summary differs from its rows")
    if rec.get("smoke_read") and rec["precision"]["scored_path"] != "bf16":
        raise ValueError("Scored path differs from the frozen BF16 path")
    return rec


def decide(args):
    cfg = c.verify(STUDY_FREEZE, args.study_sha)
    controls = load_controls()
    joint = verified_eval(args.joint_eval, args.joint_eval_sha, "joint", args.study_sha)
    decision = dict(study_sha256=args.study_sha, joint_eval=str(Path(args.joint_eval)), joint_eval_sha256=args.joint_eval_sha,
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
    if args.independent_eval:
        if not decision["stage_b_authorised"]:
            raise ValueError("An independent evaluation exists without a Stage B authorisation")
        ind = verified_eval(args.independent_eval, args.independent_eval_sha, "independent", args.study_sha)
        if (not ind.get("smoke_read") or not ind["precision"]["qualified"]
                or ind["precision"]["scored_path"] != joint["precision"]["scored_path"]):
            raise ValueError("Independent arm is unevaluated or not precision-matched")
        a = joined(joint["by_corpus"], load_controls())
        b = joined(ind["by_corpus"], load_controls())
        diff = {cap: sum(tally(a[n], cap)["complete"] - tally(b[n], cap)["complete"] for n in smoke.PANELS)
                for cap in ("100", "equal_tokens")}
        k2_final = bool(k1["passed"] and decision["k2_absolute"]["passed"] and diff["100"] >= K2["over_independent"])
        decision.update(independent_eval=str(Path(args.independent_eval)), independent_eval_sha256=args.independent_eval_sha,
                        joint_minus_independent=diff, k2_passed=k2_final,
                        claim_both_budgets=k2_final and diff["equal_tokens"] >= K2["over_independent"])
    if decision["reader_closed"] and (decision["stage_b_authorised"] or decision["k2_passed"]):
        raise AssertionError("Contradictory decision")
    if decision["k2_passed"] and not (k1["passed"] and decision["stage_b_authorised"]):
        raise AssertionError("Contradictory decision")
    smoke.write_json(Path(args.out), decision)
    print(json.dumps({k: v for k, v in decision.items() if k not in ("k2_absolute",)}, indent=1, default=str))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("freeze-protocol", "freeze-data", "reserve", "encode", "rebind-encode", "atlas",
                                      "init", "head-audit", "freeze-study", "launch-manifest", "evaluate", "decide"))
    for flag in ("--protocol-sha", "--data-sha", "--study-sha", "--encode-receipt", "--atlas-receipt",
                 "--init-receipt", "--head-receipt", "--run-id", "--batch-epoch", "--out", "--resume",
                 "--stage-b-decision", "--train-result", "--train-result-sha", "--joint-eval", "--joint-eval-sha",
                 "--independent-eval", "--independent-eval-sha", "--study-job", "--kind"):
        ap.add_argument(flag)
    ap.add_argument("--base-encode", default=str(V2_ENCODE))
    ap.add_argument("--arm", choices=("joint", "independent"))
    ap.add_argument("--attempt", type=int)
    ap.add_argument("--prior-version", type=int, default=2)
    ap.add_argument("--seconds", type=int, default=900)
    args = ap.parse_args()
    stage = args.stage.replace("-", "_")
    action = dict(freeze_protocol=freeze_protocol, freeze_data=freeze_data, reserve=reserve, encode=encode,
                  rebind_encode=rebind_encode, atlas=atlas, init=init, head_audit=head_audit, freeze_study=freeze_study,
                  launch_manifest=launch_manifest, evaluate=evaluate, decide=decide)[stage]
    if stage in ("encode", "evaluate"):
        import reader
        reader.claim_ok()           # GPU stages run only under a live main-worker queue claim
        action(args)
    else:
        smoke.cpu_guard(lambda: action(args), allow_gpu_overlap=True)


if __name__ == "__main__":
    main()
