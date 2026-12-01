"""D2-v4 round 2 zero-SGD closed-form fit and fixed-control comparison."""
from __future__ import annotations

import argparse
import os
import threading
from collections import Counter, defaultdict
from pathlib import Path
import sys
import time

import numpy as np
import torch

import r2_contract as c
from r2_model import Affines, make_world_examples, targets, task_inputs
import reader
import round2_data as data
import score_round2 as ev
import smoke
from astra.tools.thermal_guard import thermal_pace

sys.path.insert(0, str(c.ROOT / "wsp"))
import wsp_arm as legacy
from encode import encode as encode_vectors, load as load_nomic, local_path

DEFAULT = c.ROOT / "WSP_D2_V4_R2_FREEZE.json"
AMENDMENT = c.ROOT / "WSP_ROUND2_AMENDMENT.md"
METHODS = ("joint", "independent", "centroid", "witness_only", "random")
CONTROLS = (*ev.FLAT, "unit_max_witness", "unit_centroid_cosine", "independent",
            "centroid", "witness_only", "random", "wrong_witness")
legacy.np, legacy.torch, legacy.thermal_pace = np, torch, thermal_pace


def set_affine(module, pair):
    weight, bias = pair
    module.weight.copy_(torch.from_numpy(weight.T).to(module.weight.device))
    module.bias.copy_(torch.from_numpy(np.asarray(bias)).to(module.bias.device))


def norm_matched(initial, name):
    generator = torch.Generator(device="cpu").manual_seed(c.SEED + name)
    result = Affines(initial.head.in_features, "cpu")
    for layer in ("carrier", "mid", "head"):
        old, new = getattr(initial, layer), getattr(result, layer)
        w = torch.randn(new.weight.shape, generator=generator, dtype=torch.float32)
        with torch.no_grad():
            new.weight.copy_(w * (old.weight.float().norm().cpu() / w.norm()))
            new.bias.copy_(old.bias.detach().cpu())
    return result


def numeric(centroids, witnesses, method):
    if method == "centroid":
        return centroids
    if method == "witness_only":
        return witnesses
    if method == "wrong_witness":
        witnesses = witnesses.roll(1, dims=0)
    return c.bind(centroids, witnesses)


def text_projection(encoder, tok, pair_vectors, pair_text):
    lexical, contextual = legacy.capture_targets(encoder, tok, pair_text)
    carrier = legacy.fit_ridge(pair_vectors, lexical)
    emb = encoder.get_input_embeddings()
    cls = emb.weight.new_tensor([tok.cls_token_id], dtype=torch.long)
    sep = cls.new_tensor([tok.sep_token_id])
    prefix, suffix = emb(cls), emb(sep)
    vectors = torch.from_numpy(legacy.apply(carrier, pair_vectors)).to(device="cuda", dtype=prefix.dtype)
    baseline = torch.cat([c.encoder_read(encoder, prefix, chunk, suffix, independent=True, capture_at_l14=True)
                          for chunk in vectors.split(32)])
    mid = legacy.fit_ridge(pair_vectors, contextual - baseline.cpu().numpy())
    return carrier, mid


def encode_worlds(blob, nomic_tok, nomic, output):
    """Cache the exact numeric candidates separately from the fitting labels."""
    arrays, receipts = {}, {}
    for world in blob["worlds"]:
        name = world["name"]
        arrays[name + "_units"], docs = encode_vectors("nomic", nomic_tok, nomic,
                                                      [u["text"] for u in world["units"]])
        arrays[name + "_queries"], queries = encode_vectors("nomic", nomic_tok, nomic,
            [t["question"] for t in world["tasks"]], query=True)
        receipts[name] = dict(units=docs, queries=queries)
    with output.open("xb") as handle:
        np.savez(handle, **{key: value["mean"] for key, value in arrays.items()})
    return output, receipts


def examples(blob, arrays):
    for world in blob["worlds"]:
        key = world["name"]
        units, queries = (smoke.normalized(arrays[key + suffix].astype(np.float32))
                          for suffix in ("_units", "_queries"))
        yield from make_world_examples(world, units, queries)


def fit_heads(encoder, tok, models, train_blob, bank, deadline):
    rows = defaultdict(list)
    labels, weights, roster = [], [], []
    for task, ct, wi, (pos, neg) in examples(train_blob, bank):
        check_time(deadline)
        fr = c.frame(tok, encoder, task["question"])
        idx, y, w = targets(pos, neg)
        for arm, model in models.items():
            h = model.features(encoder, fr, numeric(ct, wi, arm), independent=arm == "independent")
            rows[arm].append(h[idx].cpu().numpy())
        labels.append(y)
        weights.append(w)
        roster.append(dict(task=task["id"], regions=len(ct), positives=len(pos), negatives=len(neg),
                           task_tokens=len(fr[0])+len(fr[1])))
        if len(roster) % 8 == 0:
            thermal_pace(target_c=82)
            print(f"WSP TRAIN feature tasks {len(roster)}", flush=True)
    count = Counter(r["regions"] for r in roster)
    if len(roster) < 30 or any(count[span] < 6 for span in data.WORLD_SLOTS):
        raise ValueError(f"Insufficient labeled train examples at SMOKE scale: {len(roster)}")
    for arm, model in models.items():
        pair = legacy.fit_ridge(np.concatenate(rows[arm]), np.concatenate(labels), np.concatenate(weights))
        set_affine(model.head, (pair[0][:, None], pair[1].reshape(1)))
    return roster


def expanded_text_frame(prefix, text, background, suffix):
    """Keep focal text positions disjoint from background options and the trailing SEP."""
    if len(text) == 0 or len(suffix) != 1:
        raise ValueError("Invalid text fidelity frame")
    end = len(prefix) + len(text)
    positions = torch.cat((torch.arange(end, device=prefix.device),
                           torch.full((len(background),), end, device=prefix.device),
                           torch.tensor([end + 1], device=prefix.device)))[None]
    return torch.cat((prefix, text, background, suffix))[None], positions, end


def text_match(encoder, tok, fr, model, ct, wi, witness, focal, body):
    prefix, suffix = fr
    codes = c.bind(ct, wi)
    projected = model.carrier(codes).to(prefix.dtype)
    residual = model.mid(codes).to(prefix.dtype)
    true_ids = tok(body, add_special_tokens=False, truncation=True, max_length=254,
                   return_tensors="pt")["input_ids"][0].to(prefix.device)
    if not len(true_ids):
        raise ValueError("Fidelity target is empty")
    text = encoder.get_input_embeddings()(true_ids)
    count = len(ct)
    keep = torch.arange(count, device=ct.device) != focal
    order = reader.canonical_order(codes[keep])
    remaining = projected[keep][order]
    correction = residual[keep][order]
    length = len(prefix)
    mixed, position, end = expanded_text_frame(prefix, text, remaining, suffix)

    def inject(_m, _a, state):
        return torch.cat((state[:, :end], state[:, end:-1] + correction[None], state[:, -1:]), dim=1)

    hook = encoder.layers[c.LAYER-1].register_forward_hook(inject)
    try:
        text_hidden = encoder(inputs_embeds=mixed, attention_mask=c.MASKS, position_ids=position).last_hidden_state
    finally:
        hook.remove()
    target = text_hidden[0, length:end].float().mean(0)
    actual = model.features(encoder, fr, codes, independent=False)[focal]
    swapped = wi.clone()
    swapped[focal] = wi[(focal+1) % len(wi)]
    wrong = model.features(encoder, fr, c.bind(ct, swapped), independent=False)[focal]
    lexical, contextual = legacy.capture_targets(encoder, tok, [body])
    # Standalone 256-token targets measure bridge fidelity separately from scored-slot fidelity.
    emb = encoder.get_input_embeddings()
    ids = true_ids.new_tensor([tok.cls_token_id, tok.sep_token_id])
    vector = witness[None]
    soft_input = model.carrier(vector)
    soft_mid = c.encoder_read(encoder, emb(ids[:1]), soft_input.to(prefix.dtype), emb(ids[1:]),
                              correction=model.mid(vector), independent=True, capture_at_l14=True)
    # The capture is pre-correction by definition.
    cosine = torch.nn.functional.cosine_similarity
    def agree(x, y):
        y = torch.as_tensor(y, device=ct.device)
        return dict(cosine=float(cosine(x.float(), y)[0]), relative_l2=float((x-y).norm()/y.norm()))
    return dict(lexical_target=agree(soft_input, lexical), layer14_target=agree(soft_mid+model.mid(vector), contextual),
                scored_slot_cos=float(cosine(actual, target, dim=0)), wrong_slot_cos=float(cosine(wrong, target, dim=0)),
                scoring_atlas_regions=count, text_tokens=len(text))


def check_time(deadline):
    import psutil
    if time.monotonic() >= deadline:
        raise TimeoutError("WSP wall budget expired")
    vm = psutil.virtual_memory()
    if vm.total - vm.available >= 57.5e9:
        raise MemoryError("Host RAM hard guard")


def partner_probe(encoder, fr, models, ct, wi, witness, entry, assign, dense, keys):
    supports = [s for need in entry["needs"] for s in need["alternatives"]]
    if len(supports) < 2:
        return None
    positive = {i for suff in supports for i in suff}
    pairs = [(a, b) for i, need in enumerate(entry["needs"]) for other in entry["needs"][i+1:]
             for a in {j for alt in need["alternatives"] for j in alt}
             for b in {j for alt in other["alternatives"] for j in alt}
             if assign[a] != assign[b] and witness[assign[b]] == b]
    if not pairs:
        return None
    focal, partner_unit = min(pairs, key=lambda p: (keys[p[0]], keys[p[1]]))
    region, partner = int(assign[focal]), int(assign[partner_unit])
    foreign = [r for r in range(len(ct)) if not any(assign[i] == r for i in positive)]
    if len(foreign) < 2:
        return None
    unrelated, replacement = sorted(foreign, key=lambda r: (dense[witness[r]], keys[witness[r]]))[:2]
    measurements = {}
    for arm in ("joint", "independent"):
        model = models[arm]
        def score(extra):
            return model.score(encoder, fr, c.bind(ct, extra), independent=arm == "independent")
        clean = score(wi)
        wrong_wi, unrelated_wi = wi.clone(), wi.clone()
        wrong_wi[partner] = wi[replacement]
        unrelated_wi[unrelated] = wi[replacement]
        wrong, edited = score(wrong_wi), score(unrelated_wi)
        if not torch.equal(clean, score(wi)):
            raise ValueError("Atlas restoration did not replay")
        if arm == "independent" and (clean[region] != wrong[region] or clean[region] != edited[region]):
            raise ValueError("Independent focal score sees a foreign edit")
        def rank(x):
            return int(unit_order(x.cpu().numpy(), assign, dense, keys).argsort()[focal])+1
        measurements[arm] = dict(clean_rank=rank(clean), wrong_rank=rank(wrong), unrelated_rank=rank(edited),
                                 partner_delta=float((wrong-clean)[region]), unrelated_delta=float((edited-clean)[region]))
    return dict(task=entry["id"], focal_key=keys[focal], partner_key=keys[partner_unit], **measurements)


def score_gate(rows, controls, probes, precision):
    totals = {}
    families = {}
    matched_controls = [name for name in CONTROLS if all(name in world for world in controls.values())]
    internal = [name for name in CONTROLS if name not in matched_controls]
    for name, arms in rows.items():
        baseline = {**controls[name], **arms}
        main = arms["joint"]["per_task"]
        comparisons = {key: ev.paired(main, baseline[key]["per_task"]) for key in (*matched_controls, *internal)}
        for key, comparison in comparisons.items():
            totals[key] = totals.get(key, 0) + comparison["delta"]
        families[name] = comparisons
    routing_controls = (*ev.FLAT, "unit_max_witness", "unit_centroid_cosine")
    other_controls = ("centroid", "witness_only", "random", "wrong_witness")
    rescues, lost_to_union = 0, 0
    for name, arms in rows.items():
        for i, task in enumerate(arms["joint"]["per_task"]):
            actual = ev.outcome(task, "100")
            found = set().union(*(ev.outcome(controls[name][arm]["per_task"][i], "100")
                                  for arm in routing_controls))
            rescues += len(actual-found)
            lost_to_union += len(found-actual)
    routing_gate = (min(totals[k] for k in ev.FLAT) >= 3 and min(totals[k] for k in routing_controls) > 0
                    and rescues-lost_to_union >= 5)
    joint_gate = totals["independent"] >= 2 and min(totals[k] for k in other_controls) > 0
    family_gate = all(min(pairs[k]["delta"] for k in ev.FLAT) >= -1 for pairs in families.values())
    authority_losses = []
    no_overlap = 0
    base_overlap = defaultdict(int)
    for name, arms in rows.items():
        main = arms["joint"]["per_task"]
        for method in ev.FLAT:
            flat = controls[name][method]["per_task"]
            for a, b in zip(main, flat, strict=True):
                authority = {n["label"] for n in a["needs"] if n["authority"]}
                misses = authority & (ev.outcome(b, "100")-ev.outcome(a, "100"))
                authority_losses.extend((name, a["id"], method, label) for label in sorted(misses))
            base_overlap[method] += controls[name][method]["summary"]["100"]["zero_overlap"]
        no_overlap += arms["joint"]["summary"]["100"]["zero_overlap"]
    effects = []
    for p in probes:
        joint, ind = p["joint"], p["independent"]
        effects.append((np.sign(joint["wrong_rank"]-joint["clean_rank"])-np.sign(ind["wrong_rank"]-ind["clean_rank"]),
                        np.sign(joint["unrelated_rank"]-joint["clean_rank"])-np.sign(ind["unrelated_rank"]-ind["clean_rank"])))
    partner = sum(int(a) for a, _ in effects)
    unrelated = sum(int(b) for _, b in effects)
    authority_hits = sum(world["joint"]["summary"]["100"]["authority"] for world in rows.values())
    gates = dict(routing=routing_gate, joint=joint_gate, per_family=family_gate,
                 authority=authority_hits > 0 and not authority_losses,
                 zero_overlap=no_overlap > 0 and no_overlap >= max(base_overlap.values()),
                 causal=partner >= 2 and abs(unrelated) < partner,
                 precision=all(row["top100_overlap"] >= 95 for row in precision.values()))
    return dict(passed=all(gates.values()), gates=gates, totals=totals, pairs=families, authority_losses=authority_losses,
                zero_overlap=no_overlap, zero_overlap_controls=dict(base_overlap), partner_net=partner, unrelated_net=unrelated,
                new_need_hits=rescues, control_union_losses=lost_to_union, authority_hits=authority_hits)


def evaluate(encoder, tok, models, native, controls, deadline, result):
    rows, probes, fidelity, precision = {}, [], [], {}
    for name in smoke.PANELS:
        panel, vectors, queries, mean, assign, entries, keys = ev.load_panel(name)
        evaluator = ev.EvidenceEvaluator(panel, tok)
        arms, timing = defaultdict(list), defaultdict(list)
        candidates, required = [], []
        ready_for_probes = 0
        scan_seconds = []
        for entry in entries:
            check_time(deadline)
            scan_start = time.monotonic()
            d = vectors @ queries[entry["index"]]
            ct, wi, selected = task_inputs(mean, vectors, assign, d, keys)
            torch.cuda.synchronize()
            scan_seconds.append(time.monotonic()-scan_start)
            q = panel["tasks"][entry["index"]]["question"]
            fr = c.frame(tok, encoder, q)
            if not candidates:
                for kind in ("centroid", "joint"):
                    def call(a, b, independent):
                        return models["joint"].score(encoder, fr, c.bind(a,b), independent=independent)
                    result.setdefault("fitted_canaries", {})[name + "/" + kind] = c.canary(
                        encoder, *fr, call, ct[:256], wi[:256] if kind == "joint" else None)
                bf = models["joint"].score(encoder, fr, c.bind(ct,wi), independent=False).cpu().numpy()
                encoder.float()
                fr32 = c.frame(tok, encoder, q)
                fp = models["joint"].score(encoder, fr32, c.bind(ct,wi), independent=False).cpu().numpy()
                encoder.bfloat16()
                fr = c.frame(tok, encoder, q)
                a, b = (ev.unit_order(score, assign, d, keys)[:100] for score in (bf, fp))
                precision[name] = dict(top100_overlap=len(set(a)&set(b)), max_logit_delta=float(abs(bf-fp).max()))
            for method in (*METHODS, "wrong_witness"):
                model = models["joint" if method == "wrong_witness" else method]
                start = time.monotonic()
                code = numeric(ct, wi, method)
                states = model.features(encoder, fr, code, independent=method == "independent")
                logits = model.head(states).squeeze(-1)
                reader.verify_scores(logits, len(code))
                logits = logits.cpu().numpy()
                timing[method].append(time.monotonic()-start)
                arms[method].append(evaluator.rank_cases(ev.unit_order(logits, assign, d, keys), entry))
                if method == "joint":
                    start = time.monotonic()
                    order = reader.canonical_order(code)
                    typed = native["head"]((states[order] + native["type_emb"].weight[0])[None])
                    choices = native["scorer"](typed)[0, :, 0][order.argsort()]
                    reader.verify_scores(choices, len(code))
                    chosen_order = ev.unit_order(choices.cpu().numpy(), assign, d, keys)
                    timing["native_choice_report_only"].append(timing["joint"][-1]+time.monotonic()-start)
                    arms["native_choice_report_only"].append(evaluator.rank_cases(chosen_order, entry))
            if ready_for_probes < 6:
                probe = partner_probe(encoder, fr, models, ct, wi, selected, entry, assign, d, keys)
                if probe is not None:
                    probes.append(dict(corpus=name, **probe))
                    ready_for_probes += 1
            for region, unit in enumerate(selected):
                key = data.key("fidelity", name, entry["id"], panel["units"][unit]["id"])
                candidates.append((key, entry["index"], region))
            for region in {int(assign[i]) for need in entry["needs"] for alt in need["alternatives"] for i in alt}:
                required.append((data.key("positive", name, entry["id"], region), entry["index"], region))
            thermal_pace(target_c=82)
        selected_cases = [(idx, region, True) for _, idx, region in sorted(required)[:16]]
        used = {(idx, region) for idx, region, _ in selected_cases}
        selected_cases.extend([(idx, region, False) for _, idx, region in sorted(candidates)
                               if (idx, region) not in used][:32-len(selected_cases)])
        for task_idx, region, positive in selected_cases:
            check_time(deadline)
            d = vectors @ queries[task_idx]
            ct, wi, selected = task_inputs(mean, vectors, assign, d, keys)
            q = panel["tasks"][task_idx]
            u = panel["units"][selected[region]]
            fr = c.frame(tok, encoder, q["question"])
            measurement = text_match(encoder, tok, fr, models["joint"], ct, wi, wi[region], region, u["text"])
            fidelity.append(dict(corpus=name, unit=u["id"], task=q["id"], positive_region=positive, **measurement))
            thermal_pace(target_c=82)
        result.setdefault("full_unit_scan_and_witness_transfer_s", {})[name] = scan_seconds
        rows[name] = {arm: dict(per_task=task_rows, summary=ev.summarize(task_rows), scoring_s=timing[arm])
                      for arm, task_rows in arms.items()}
        print(name, {arm: stats["summary"]["100"]["complete"] for arm, stats in rows[name].items()}, flush=True)
    result.update(by_corpus=rows, fidelity=fidelity, precision=precision, partner_interventions=probes)
    return score_gate(rows, controls, probes, precision)


def run(manifest, digest):
    cfg = c.verify(manifest, digest)
    if cfg["stage"] != "wsp":
        raise ValueError("WSP stage mismatch")
    s1 = c.require_result("s1", cfg["s1_manifest"], cfg["s1_hash"])
    data.verify_train(data.TRAIN, data.DEV, data.AUDIT)
    output = c.attempt_result("wsp", digest)
    if output.exists():
        raise FileExistsError(output)
    begin = time.monotonic()
    deadline = begin + cfg["wall_seconds"]
    result = dict(passed=False, freeze_sha256=digest, training_tokens=0, optimizer_steps=0,
                  s1_hash=cfg["s1_hash"])
    watchdog = threading.Timer(cfg["wall_seconds"], lambda: os._exit(86))
    watchdog.daemon = True
    watchdog.start()
    try:
        from threadpoolctl import threadpool_limits
        with c.gpu_environment("atlas_wsp_r2"), torch.inference_mode(), threadpool_limits(limits=4):
            train, result["adjudicated_fit"] = data.admitted_training()
            nomic_tok, nomic = load_nomic("nomic")
            bank, cost = encode_worlds(train, nomic_tok, nomic, c.OUT / f"train-vectors-{digest}.npz")
            pair_text = [r["text"] for r in train["fit"]]
            pair_values, pairs_cost = encode_vectors("nomic", nomic_tok, nomic, pair_text)
            pair_vectors = smoke.normalized(pair_values["mean"].astype(np.float32))
            result.update(encoding=cost, fit_pair_encoding=pairs_cost, bank=str(bank), bank_sha256=smoke.digest(bank))
            del nomic
            torch.cuda.empty_cache()
            tok, encoder = reader.load_laya()
            carrier, residual = text_projection(encoder, tok, pair_vectors, pair_text)
            models = {arm: Affines(encoder.config.hidden_size, "cuda") for arm in METHODS}
            for model in models.values():
                set_affine(model.carrier, carrier)
                set_affine(model.mid, residual)
            models["random"] = norm_matched(models["joint"], 1).to("cuda")
            with np.load(bank, allow_pickle=False) as arrays:
                result["fit_roster"] = fit_heads(encoder, tok, models, train, arrays, deadline)
            coefficients = c.OUT / f"wsp-coefficients-{digest}.npz"
            with coefficients.open("xb") as file:
                np.savez(file, **{k: v for arm, model in models.items() for k, v in model.export(arm).items()})
            result.update(coefficients=str(coefficients), coefficients_sha256=smoke.digest(coefficients),
                          construction_wall_s=time.monotonic()-begin)
            native = legacy.native_head(encoder.config.hidden_size)
            gate = evaluate(encoder, tok, models, native, s1["by_corpus"], deadline, result)
            result.update(gate=gate, passed=gate["passed"], peak_reserved_bytes=torch.cuda.max_memory_reserved())
    except Exception as error:
        result["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        watchdog.cancel()
        result["wall_s"] = time.monotonic()-begin
        smoke.write_json(output, result)
    c.announce(output)


def freeze(path, s1_path, s1_hash):
    c.require_result("s1", s1_path, s1_hash)
    receipt = data.verify_train(data.TRAIN, data.DEV, data.AUDIT)
    nomic = local_path("nomic")
    modules = data.HUB.parent / "modules/transformers_modules"
    code_dirs = (modules / "nomic-ai/nomic-bert-2048",
                 modules / "nomic_hyphen_ai/nomic_hyphen_bert_hyphen_2048")
    model_assets = tuple(nomic / n for n in ("model.safetensors", "config.json", "tokenizer.json",
                                           "tokenizer_config.json", "special_tokens_map.json", "vocab.txt"))
    modeling = tuple(p for root in code_dirs for p in
                     (root / "7710840340a098cfb869c4f65e87cf2b1b70caca").glob("*.py"))
    if not modeling:
        raise FileNotFoundError(f"Missing pinned Nomic model runtime: {modules}")
    files = (Path(__file__), c.ROOT / "r2_model.py", c.ROOT / "round2_data.py", c.ROOT / "wsp/wsp_arm.py",
             c.ROOT / "score_round2.py", AMENDMENT, data.TRAIN, data.DEV, data.AUDIT,
             c.attempt_result("s1", s1_hash), smoke.SPACE / "encode.py", smoke.SPACE / "build_panels.py",
             smoke.BENCH / "loaders.py", *map(Path, receipt["raw_sha256"]), *model_assets, *modeling,
             *data.POSITIVE_AUDITS)
    c.freeze(path, files, parents=(s1_path,), stage="wsp", s1_manifest=str(s1_path),
             s1_hash=s1_hash, wall_seconds=3600)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("freeze", "verify", "run"))
    ap.add_argument("--manifest", type=Path, default=DEFAULT)
    ap.add_argument("--freeze-sha")
    ap.add_argument("--s1-manifest", type=Path, default=ev.DEFAULT)
    ap.add_argument("--s1-hash")
    args = ap.parse_args()
    if args.stage == "freeze":
        freeze(args.manifest, args.s1_manifest, args.s1_hash)
    elif args.stage == "verify":
        c.verify(args.manifest, args.freeze_sha)
    else:
        run(args.manifest, args.freeze_sha)


if __name__ == "__main__":
    main()

