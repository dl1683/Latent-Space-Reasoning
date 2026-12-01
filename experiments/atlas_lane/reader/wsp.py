"""Closed-form atlas projector and region head, fitted only on MuSiQue train."""
from __future__ import annotations

import argparse
from collections import defaultdict
import gc
from hashlib import sha256
from itertools import islice
import math
import os
from pathlib import Path
import statistics
import time
import unicodedata

import reader
import smoke
from smoke import DATA, D2, HERE, PANELS, RUN, SPACE, check_hash, digest, read_json, verify_freeze, write_freeze, write_json
from loaders import json_lines
from schema import Document, KEY_MATERIAL, evidence_units

SNAPSHOT = Path("C:/Users/devan/.cache/huggingface/hub/datasets--voidful--MuSiQue/snapshots/a7d9f9adf6191604fc67cde318ee1a86fcf7babc")
TRAIN = SNAPSHOT / "musique_ans_v1.0_train.jsonl"
DEV = SNAPSHOT / "musique_ans_v1.0_dev.jsonl"
NOMIC = Path("C:/Users/devan/.cache/huggingface/hub/models--nomic-ai--nomic-embed-text-v1.5/snapshots/e9b6763023c676ca8431644204f50c2b100d9aab")


NOMIC_CODE = NOMIC.parents[2] / "models--nomic-ai--nomic-bert-2048/snapshots/7710840340a098cfb869c4f65e87cf2b1b70caca"


def freeze():
    results = read_json(HERE / "s1_results.json")
    s0 = read_json(HERE / "s0_results.json")
    fallback = s0["model"] == "answerdotai/ModernBERT-large"
    files = [HERE / "WSP_PROTOCOL.md", HERE / "wsp.py", HERE / "FREEZE.json",
             reader.freeze_path(fallback), HERE / "s0_results.json", HERE / "s1_results.json",
             HERE / "WSP_ADDENDUM.md", SPACE / "encode.py", TRAIN, DEV]
    files.extend(NOMIC / name for name in ("config.json", "model.safetensors", "tokenizer.json",
                                           "tokenizer_config.json", "special_tokens_map.json", "vocab.txt"))
    files.extend(NOMIC_CODE / name for name in
                 ("modeling_hf_nomic_bert.py", "configuration_hf_nomic_bert.py"))
    write_freeze(HERE / "WSP_FREEZE.json", files, stage="S1 WSP zero SGD",
                 smoke_sha=results["freeze_sha256"], s0_sha=s0["freeze_sha256"],
                 fallback=fallback, seed=371, projector_ridge=0.01, head_ridge=0.01)


def signature(text):
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return sha256(" ".join(normalized.split()).encode()).digest()


def fingerprint(names):
    return sha256(b"".join(sorted(names))).hexdigest()


def train_worlds():
    dev_titles, dev_paragraphs, eval_questions, eval_units = set(), set(), set(), set()
    for row in json_lines(DEV):
        eval_questions.add(signature(row["question"]))
        for passage in row["paragraphs"]:
            dev_titles.add(signature(passage["title"]))
            dev_paragraphs.add(signature(passage["paragraph_text"]))
    for name in PANELS:
        panel = read_json(D2 / (name+".json"))
        eval_questions.update(signature(t["question"]) for t in panel["tasks"])
        eval_units.update(signature(u["text"]) for u in panel["units"])
    by_hash = sorted((sha256(("atlas-reader-wsp-v1:" + row["id"]).encode()).digest(), row["id"])
                     for row in json_lines(TRAIN) if row["id"].startswith("2hop"))
    candidate_ids = {key for _, key in islice(by_hash, 1024)}
    ordered = []
    dropped_tasks = dropped_paragraphs = 0
    for row in json_lines(TRAIN):
        if row["id"] not in candidate_ids:
            continue
        if signature(row["question"]) in eval_questions or KEY_MATERIAL.search(row["question"]):
            dropped_tasks += 1
            continue
        context = {}
        supports = set()
        for p in row["paragraphs"]:
            title, text = signature(p["title"]), signature(p["paragraph_text"])
            doc_id = sha256((p["title"] + "\n" + p["paragraph_text"]).encode()).hexdigest()
            doc = Document(doc_id, p["paragraph_text"], doc_id)
            pieces = list(dict.fromkeys(u.text for u in evidence_units(doc)))
            blocked = (title in dev_titles or text in dev_paragraphs or not pieces or
                       any(signature(u) in eval_units or KEY_MATERIAL.search(u) for u in pieces))
            if blocked:
                dropped_paragraphs += 1
                if p["is_supporting"]:
                    break
                continue
            if p["is_supporting"]:
                supports.add(doc_id)
            context[doc_id] = pieces
        else:
            if len(supports) == 2 and len(context) >= 5:
                ordered.append((row["id"], row["question"], context, supports))
                continue
        dropped_tasks += 1
    ordered.sort(key=lambda row: sha256(("atlas-reader-wsp-v1:" + row[0]).encode()).digest())
    rows = ordered[:128]
    if len(rows) != 128:
        raise ValueError("Too few train questions survived the source exclusion")
    worlds = []
    assert not any(signature(row[1]) in eval_questions for row in rows)
    for i in range(0, len(rows), 32):
        section = rows[i:i+32]
        by_doc = {}
        for _, _, documents, _ in section:
            by_doc.update(documents)
        units, positions = [], {}
        for doc_id, texts in by_doc.items():
            positions[doc_id] = list(range(len(units), len(units)+len(texts)))
            units.extend(texts)
        if any(signature(unit) in eval_units for unit in units):
            raise ValueError("Train/evaluation unit overlap after exclusion")
        worlds.append((units, [(key, question, [j for d in sorted(supports) for j in positions[d]])
                               for key, question, _, supports in section]))
    return worlds, dict(sampled_candidates=len(candidate_ids), dropped_candidate_tasks=dropped_tasks,
                        dropped_candidate_paragraphs=dropped_paragraphs,
                        eval_title_count=len(dev_titles), eval_unit_count=len(eval_units),
                        eval_query_count=len(eval_questions),
                        eval_title_sha256=fingerprint(dev_titles), eval_unit_sha256=fingerprint(eval_units),
                        eval_query_sha256=fingerprint(eval_questions), measured_train_eval_overlap=0)


def ridge(features, targets, strength, weights=None):
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64)
    center = np.average(x, axis=0, weights=weights)
    anchor = np.average(y, axis=0, weights=weights)
    x = x - center
    y = y - anchor
    if weights is not None:
        scale = np.sqrt(weights)[:, None]
        x = x * scale
        y = y * scale
    gram = x.T @ x
    penalty = strength * np.trace(gram) / len(gram)
    gram.flat[::len(gram) + 1] += penalty
    matrix = np.linalg.solve(gram, x.T @ y)
    if not np.isfinite(matrix).all():
        raise ValueError("Non-finite ridge coefficients")
    return matrix.astype(np.float32), (anchor - center @ matrix).astype(np.float32)


def token_means(tokenizer, encoder, units):
    emb = encoder.get_input_embeddings()
    result = []
    from astra.tools.thermal_guard import thermal_pace

    for start in range(0, len(units), 32):
        toks = tokenizer(units[start:start+32], padding=True, truncation=True, max_length=254,
                         add_special_tokens=False, return_tensors="pt").to("cuda")
        mask = toks["attention_mask"].unsqueeze(-1)
        if not bool((mask.sum(1) > 0).all()):
            raise ValueError("Empty tokenized fit passage")
        means = (emb(toks["input_ids"]).float() * mask).sum(dim=1) / mask.sum(dim=1)
        result.append(means.cpu().numpy())
        thermal_pace(target_c=82, sync_cuda=False)
    return np.concatenate(result)


def partition(vectors):
    from sklearn.cluster import MiniBatchKMeans

    fit = MiniBatchKMeans(n_clusters=math.ceil(len(vectors)/16), random_state=371, n_init=1,
                          batch_size=1024, max_iter=5, max_no_improvement=None, reassignment_ratio=0)
    _, assignments = np.unique(fit.fit_predict(vectors), return_inverse=True)
    sizes = np.bincount(assignments)
    sums = np.zeros((len(sizes), vectors.shape[1]), dtype=np.float32)
    np.add.at(sums, assignments, vectors)
    return smoke.normalized(sums / sizes[:, None]), assignments


def projected(codes, bridge):
    matrix, bias = bridge
    return ((codes.astype(np.float32) @ matrix) + bias).astype(np.float32)


def contextual_hidden(model, ids, soft_tokens, *, full=False):
    embeddings = model.get_input_embeddings()(ids)
    mixed = torch.cat((embeddings, soft_tokens.to(embeddings.dtype).unsqueeze(0)), dim=1)
    if mixed.shape[1] > model.config.max_position_embeddings:
        raise ValueError("Atlas exceeds encoder positions")
    hidden = model(inputs_embeds=mixed).last_hidden_state
    return hidden if full else hidden[0, ids.shape[1]:].float()


def native_head(engine):
    """Copy the Laya refinement and option scorer, using atlas locations as options."""
    from safetensors import safe_open

    nn = torch.nn
    width = engine.encoder.config.hidden_size
    layer = nn.TransformerEncoderLayer(width, width // 64, 4 * width, 0.1,
                                       batch_first=True, norm_first=True)
    native = nn.ModuleDict({
        "head": nn.TransformerEncoder(layer, 2, enable_nested_tensor=False),
        "type_emb": nn.Embedding(3, width),
        "scorer": nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width),
                                nn.GELU(), nn.Linear(width, 1)),
    })
    with safe_open(reader.LAYA / "model.safetensors", framework="pt", device="cpu") as weights:
        state = {key: weights.get_tensor(key) for key in native.state_dict()}
        native.load_state_dict(state, strict=True, assign=True)
    return native.eval().to(device="cuda", dtype=torch.bfloat16)


def fit_heads(engine, worlds, vectors, bridges, strength):
    from astra.tools.thermal_guard import thermal_pace

    features = defaultdict(list)
    labels, weights, sizes = [], [], []
    for (units, tasks), codes in zip(worlds, vectors, strict=True):
        regions, assignment = partition(codes)
        inputs = {arm: torch.from_numpy(projected(regions, bridge)).to("cuda")
                  for arm, bridge in bridges.items()}
        for _, query, positives in tasks:
            label = np.zeros((len(regions), 1), dtype=np.float32)
            label[assignment[positives]] = 1
            count = int(label.sum())
            if not 0 < count < len(label):
                raise ValueError("Degenerate train target")
            labels.append(label)
            weights.append(np.where(label[:, 0] > 0, 0.5/count, 0.5/(len(label)-count)))
            ids = engine.task_ids(query)
            for arm, atlas in inputs.items():
                features[arm].append(contextual_hidden(engine.encoder, ids, atlas).cpu().numpy())
                thermal_pace(target_c=82, sync_cuda=False)
        sizes.append(dict(regions=len(regions), units=len(units), tasks=len(tasks)))
        print("WSP fit world", sizes[-1], flush=True)
    y, balance = np.concatenate(labels), np.concatenate(weights)
    heads = {arm: ridge(np.concatenate(values), y, strength, balance)
             for arm, values in features.items()}
    return heads, sizes


def fidelity(engine, panel, vectors, bridges):
    from astra.tools.thermal_guard import thermal_pace

    chosen = sorted(range(len(vectors)), key=lambda j: sha256(
        ("atlas-reader-wsp-fidelity:" + panel["units"][j]["id"]).encode()).digest())[:32]
    enc, tok = engine.encoder, engine.tokenizer
    text_hidden = []
    soft_hidden, input_cos, input_rel_l2 = (defaultdict(list) for _ in range(3))
    for j in chosen:
        unit = panel["units"][j]
        ids = tok(unit["text"], truncation=True, max_length=256,
                  add_special_tokens=True, return_tensors="pt")["input_ids"].to("cuda")
        word = enc.get_input_embeddings()(ids)
        oracle = word[:, 1:-1].float().mean(dim=1)[0]
        if not torch.isfinite(oracle).all():
            raise ValueError("Missing content in a teacher text")
        text_hidden.append(enc(input_ids=ids).last_hidden_state[0, 1:-1].float().mean(dim=0))
        alternatives = {arm: torch.from_numpy(projected(vectors[j], bridge)).to("cuda")
                        for arm, bridge in bridges.items()}
        alternatives["oracle_mean"] = oracle
        for arm, vec in alternatives.items():
            mixed = torch.cat((word[:, :1], vec.to(word.dtype)[None, None, :], word[:, -1:]), dim=1)
            soft_hidden[arm].append(enc(inputs_embeds=mixed).last_hidden_state[0, 1].float())
            input_cos[arm].append(float(torch.nn.functional.cosine_similarity(vec, oracle, dim=0)))
            input_rel_l2[arm].append(float((vec-oracle).norm()/oracle.norm().clamp_min(1e-12)))
        thermal_pace(target_c=82)
    targets = torch.stack(text_hidden)
    values = {}
    for arm, states in soft_hidden.items():
        predicted = torch.stack(states)
        cosine = torch.nn.functional.cosine_similarity
        matched = cosine(predicted, targets).cpu().tolist()
        swapped = cosine(predicted, targets.roll(1, dims=0)).cpu().tolist()
        values[arm] = dict(input_mean_cos=float(np.mean(input_cos[arm])),
                           input_mean_relative_l2=float(np.mean(input_rel_l2[arm])),
                           native_hidden_mean_cos=float(np.mean(matched)),
                           swapped_hidden_mean_cos=float(np.mean(swapped)),
                           hidden_identity_gap=float(np.mean(matched)-np.mean(swapped)),
                           matched=matched, swapped=swapped, input_cos=input_cos[arm])
    return dict(units=[panel["units"][i]["id"] for i in chosen], arms=values)


def evaluate(engine, bridges, heads, native):
    from astra.tools.thermal_guard import thermal_pace

    results = {}
    manifest = read_json(HERE / "SMOKE.json")
    for name in PANELS:
        panel, vectors, _ = smoke.input_panel(name)
        with np.load(RUN / (name+".npz"), allow_pickle=False) as atlas:
            means, assignments = smoke.normalized(atlas["means"]), atlas["assignments"]
        trials = manifest[name]["tasks"]
        results[name] = {"fidelity": fidelity(engine, panel, vectors, bridges), "recall": {}}
        readout_arms = dict(bridges)
        if native is not None:
            readout_arms["laya_native_head"] = bridges["ridge_bridge"]
        for arm, bridge in readout_arms.items():
            soft_tokens = torch.from_numpy(projected(means, bridge)).to("cuda")
            if arm in heads:
                matrix, bias = (torch.from_numpy(x).to("cuda") for x in heads[arm])
            rows, times = [], []
            for trial in trials:
                ids = engine.task_ids(panel["tasks"][trial["index"]]["question"])
                thermal_pace(target_c=82)
                started = time.perf_counter()
                if arm == "laya_native_head":
                    hidden = contextual_hidden(engine.encoder, ids, soft_tokens, full=True)
                    refined = native["head"](hidden + native["type_emb"].weight[2])
                    logits = native["scorer"](refined[0, ids.shape[1]:]).float()
                else:
                    hidden = contextual_hidden(engine.encoder, ids, soft_tokens)
                    logits = hidden @ matrix + bias
                scores = logits[:, 0].cpu().numpy()
                times.append(time.perf_counter()-started)
                if not np.isfinite(scores).all():
                    raise ValueError("Invalid WSP region score")
                rows.append(smoke.rank_cases(scores, trial, assignments))
            results[name]["recall"][arm] = dict(
                summary=smoke.summarize(rows, len(means), len(vectors)),
                per_task=rows, warm_median_ms=1000*statistics.median(times[1:]))
        print("WSP scored", name, flush=True)
    return results


def run(expected):
    reader.claim_ok()
    freeze_data = verify_freeze(HERE / "WSP_FREEZE.json", expected)
    verify_freeze(HERE / "FREEZE.json", freeze_data["smoke_sha"])
    verify_freeze(reader.freeze_path(freeze_data["fallback"]), freeze_data["s0_sha"])
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "4"

    global np, torch
    import numpy as np
    import torch
    from astra.tools.gpu_guard import gpu_guard
    from threadpoolctl import threadpool_limits
    import encode

    reader.torch, smoke.np = torch, np
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    started = time.monotonic()
    with gpu_guard(max_gb=6, name="atlas_reader_wsp", host_gb=8, apply_torch=False), \
            threadpool_limits(limits=4), torch.inference_mode():
        torch.cuda.set_per_process_memory_fraction(5.4e9/torch.cuda.get_device_properties(0).total_memory)
        worlds, split_receipt = train_worlds()
        print("WSP train split", split_receipt, flush=True)
        tok, nomic = encode.load("nomic")
        outputs = [encode.encode("nomic", tok, nomic, units) for units, _ in worlds]
        vectors = [smoke.normalized(result["mean"].astype(np.float32)) for result, _ in outputs]
        del nomic, tok
        gc.collect()
        torch.cuda.empty_cache()
        tokenizer, model = reader.load_modernbert() if freeze_data["fallback"] else reader.load_laya()
        engine = reader.AtlasReader(tokenizer, model, freeze_data["seed"])
        targets = [token_means(tokenizer, model, units) for units, _ in worlds]
        bridges = {"ridge_bridge": ridge(np.concatenate(vectors), np.concatenate(targets),
                                         freeze_data["projector_ridge"]),
                   "random_bridge": (engine.projector.weight.float().T.cpu().numpy(),
                                     np.zeros(model.config.hidden_size, np.float32))}
        heads, sizes = fit_heads(engine, worlds, vectors, bridges, freeze_data["head_ridge"])
        native = None if freeze_data["fallback"] else native_head(engine)
        results = evaluate(engine, bridges, heads, native)
        with (RUN / "wsp-weights.npz").open("xb") as stream:
            np.savez(stream, **{f"{kind}_{arm}_{name}": value for kind, fitted in
                      (("projector", bridges), ("head", heads)) for arm, pair in fitted.items()
                      for name, value in zip(("matrix", "bias"), pair, strict=True)})
        receipt = dict(freeze_sha256=expected, wall_s=time.monotonic()-started, training_tokens=0,
                       weights_sha256=digest(RUN / "wsp-weights.npz"), fit_overlap=split_receipt,
                       fit_worlds=sizes, fit_task_ids=[[x[0] for x in tasks] for _, tasks in worlds],
                       fit_nomic_cost=[cost for _, cost in outputs], by_corpus=results)
        write_json(HERE / "wsp_results.json", receipt)
    Path(os.environ["ASTRA_QUEUE_OUTCOME"]).write_text("ran " + str(HERE / "wsp_results.json"), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("freeze", "run"))
    parser.add_argument("--freeze-sha")
    options = parser.parse_args()
    if options.stage == "freeze":
        freeze()
    elif not options.freeze_sha:
        parser.error("run needs --freeze-sha")
    else:
        run(options.freeze_sha)


if __name__ == "__main__":
    main()
