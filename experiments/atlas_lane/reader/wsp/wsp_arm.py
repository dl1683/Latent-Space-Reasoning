"""Canonical D2-v4 Atlas Reader closed-form construction and staged scoring."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import os
from pathlib import Path
import re
import sys
import time
import unicodedata

WSP = Path(__file__).resolve().parent
sys.path.insert(0, str(WSP.parent))
import smoke
import reader
from build_panels import HUB, PROJECTS
from lexical import words
from loaders import dolphin, json_lines, yaml_file
from schema import Document, KEY_MATERIAL, evidence_units

OUT = smoke.DATA / "reader/wsp-d2-v4"
TRAIN = OUT / "train.json"
FREEZE = WSP / "FREEZE_D2_V4.json"
RESULT = WSP / "wsp_d2_v4_results.json"
TRAIN_RECEIPT = WSP / "TRAIN_D2_V4_RECEIPT.json"
MU = HUB / ("datasets--voidful--MuSiQue/snapshots/"
           "a7d9f9adf6191604fc67cde318ee1a86fcf7babc/musique_ans_v1.0_train.jsonl")
DOLPHIN = PROJECTS / "benchmarks/dolphinbench"
NOMIC = HUB / ("models--nomic-ai--nomic-embed-text-v1.5/snapshots/"
               "e9b6763023c676ca8431644204f50c2b100d9aab")
LAYER = 14
SEED = 371
RIDGE = 0.1
TASKS_PER_WORLD = 32
FIT_PER_WORLD = 512
PRIMARY = "wsp_witness"
FIT_METHODS = ("wsp_centroid", PRIMARY, "wsp_independent", "random_witness")
METHODS = (*FIT_METHODS, "wsp_passthrough", "wsp_shuffle")


def sig(text):
    normalized = " ".join(unicodedata.normalize("NFKC", text).casefold().split())
    return sha256(normalized.encode()).hexdigest()


def hkey(tag, value):
    return sha256(f"d2-v4-wsp:{tag}:{value}".encode()).digest()


def eval_signatures():
    units, questions, docs, titles, origins = (set() for _ in range(5))
    for name in smoke.PANELS:
        panel = smoke.read_json(smoke.D2 / (name + ".json"))
        units.update(sig(u["text"]) for u in panel["units"])
        questions.update(sig(t["question"]) for t in panel["tasks"])
        for source in panel["sources"].values():
            path = smoke.D2 / "sources/leaves" / (source["version"] + ".txt")
            smoke.check_hash(path, source["version"])
            docs.add(sig(path.read_text(encoding="utf8", newline="")))
            origins.add(source["origin"])
            if name == "musique_eval80":
                titles.add(sig(source["title"]))
    return units, questions, docs, titles, origins


def add_doc(doc, world, forbidden_units, *, turn=False):
    indices = []
    for unit in evidence_units(doc, turn=turn):
        if sig(unit.text) in forbidden_units or KEY_MATERIAL.search(unit.text):
            continue
        indices.append(len(world["units"]))
        world["units"].append(unit.text)
        world["docs"].append(doc.id)
    return indices


def dolphin_world(persona, eval_sets, seen, audit):
    forbidden_units, eval_questions, eval_docs, _, eval_origins = eval_sets
    corpus = next(dolphin(DOLPHIN, (persona,)))
    corpus.validate()
    facts = {str(f["id"]): f for f in yaml_file(DOLPHIN / f"registry/personas/{persona}/facts.yaml")["facts"]}
    world = dict(name=f"dolphin_{persona}", units=[], docs=[], tasks=[])
    by_doc, buckets = {}, {}
    admitted = defaultdict(set)
    for key, doc in corpus.documents.items():
        if (sig(doc.text) in eval_docs | seen["docs"] or doc.source in eval_origins | seen["origins"]
                or KEY_MATERIAL.search(doc.text)):
            audit[f"{persona}_excluded_source"] += 1
            continue
        indices = add_doc(doc, world, forbidden_units | seen["units"], turn=True)
        if indices:
            by_doc[key] = indices
            buckets[key] = {i: words(world["units"][i]) for i in indices}
            admitted["docs"].add(sig(doc.text))
            admitted["origins"].add(doc.source)
    gold_seen = set()
    for task in sorted(corpus.tasks, key=lambda row: hkey(persona, row.id)):
        qsig = sig(task.question)
        gold = tuple(sorted({doc for group in task.evidence for doc in group.ids}))
        if qsig in eval_questions | seen["questions"] or gold in gold_seen or not gold:
            audit[f"{persona}_excluded_question"] += 1
            continue
        groups = []
        for group in task.evidence:
            terms = words(facts[group.label.split()[-1]]["statement"])
            for doc in group.ids:
                ranks = {i: len(terms & bag) for i, bag in buckets.get(doc, {}).items()}
                peak = max(ranks.values(), default=0)
                groups.append(tuple(i for i, value in ranks.items() if value == peak) if peak >= 2 else ())
        if not groups or not all(groups):
            audit[f"{persona}_excluded_localization"] += 1
            continue
        gold_seen.add(gold)
        seen["questions"].add(qsig)
        world["tasks"].append(dict(id=task.id, question=task.question, positives=sorted(set().union(*groups))))
        if len(world["tasks"]) == TASKS_PER_WORLD:
            break
    for key, values in admitted.items():
        seen[key].update(values)
    seen["units"].update(map(sig, world["units"]))
    return world


def musique_world(eval_sets, seen, audit):
    forbidden_units, eval_questions, eval_docs, eval_titles, eval_origins = eval_sets
    world = dict(name="musique_train", units=[], docs=[], tasks=[])
    by_doc = {}
    keys_seen = set()
    admitted = defaultdict(set)
    clean_units = forbidden_units | seen["units"]
    rows = sorted((r for r in json_lines(MU) if r["id"].startswith("2hop")),
                  key=lambda row: hkey("musique", row["id"]))
    for row in rows:
        question = row["question"]
        qsig = sig(question)
        if qsig in eval_questions | seen["questions"] or KEY_MATERIAL.search(question):
            audit["musique_excluded_question"] += 1
            continue
        supports = {}
        paragraphs = {}
        for p in row["paragraphs"]:
            body, title, idx = p["paragraph_text"], p["title"], p["idx"]
            if idx in paragraphs:
                raise ValueError("Repeated MuSiQue paragraph ID")
            key = sig(title + "\n" + body)
            origin = f"{MU.name}#{row['id']}/paragraphs/{idx}/paragraph_text"
            if (sig(title) in eval_titles or sig(body) in eval_docs | seen["docs"]
                    or origin in eval_origins | seen["origins"] or KEY_MATERIAL.search(body)):
                audit["musique_excluded_paragraph"] += 1
                paragraphs[idx] = None
                continue
            paragraphs[idx] = Document(key, body, origin, title)
            if p["is_supporting"]:
                supports[idx] = key
        if len(supports) != 2 or tuple(sorted(supports.values())) in keys_seen:
            continue
        answers = {h["paragraph_support_idx"]: h["answer"] for h in row["question_decomposition"]}
        local = {}
        for idx, key in supports.items():
            answer = answers.get(idx)
            if not answer:
                continue
            pattern = r"(?<!\w)" + re.escape(answer) + r"(?!\w)"
            local[idx] = {u.text for u in evidence_units(paragraphs[idx])
                          if sig(u.text) not in clean_units and re.search(pattern, u.text, re.I)}
        if len(local) != 2 or not all(local.values()):
            audit["musique_excluded_localization"] += 1
            continue
        for doc in paragraphs.values():
            if doc is not None and doc.id not in by_doc:
                by_doc[doc.id] = add_doc(doc, world, clean_units)
                if by_doc[doc.id]:
                    admitted["docs"].add(sig(doc.text))
                    admitted["origins"].add(doc.source)
                    admitted["titles"].add(sig(doc.title))
        positives = sorted({i for idx, texts in local.items() for i in by_doc[supports[idx]]
                            if world["units"][i] in texts})
        if not positives:
            raise ValueError("Localized MuSiQue targets disappeared")
        world["tasks"].append(dict(id=row["id"], question=question, positives=positives))
        keys_seen.add(tuple(sorted(supports.values())))
        seen["questions"].add(qsig)
        if len(world["tasks"]) == TASKS_PER_WORLD:
            break
    for key, values in admitted.items():
        seen[key].update(values)
    seen["units"].update(map(sig, world["units"]))
    return world


def check_cross_worlds(worlds):
    by_world = [{sig(text) for text in w["units"]} for w in worlds]
    overlap = {f"{left['name']} / {right['name']}": len(by_world[i] & by_world[j])
               for i, left in enumerate(worlds) for j, right in enumerate(worlds[:i])}
    if any(overlap.values()):
        raise ValueError(f"Exact cross-world text sharing: {overlap}")
    return overlap


def prepare():
    start = time.monotonic()
    audit = defaultdict(int)
    eval_sets = eval_signatures()
    seen = defaultdict(set)
    worlds = [dolphin_world(persona, eval_sets, seen, audit) for persona in ("morgan", "riley")]
    worlds.append(musique_world(eval_sets, seen, audit))
    for world in worlds:
        if len(world["tasks"]) != TASKS_PER_WORLD:
            raise ValueError(f"Insufficient source-disjoint localized tasks: {world['name']}")
    check_cross_worlds(worlds)
    intersections = {k: len(seen[k] & eval_set) for k, eval_set in zip(
        ("units", "questions", "docs", "titles", "origins"), eval_sets, strict=True)}
    if any(intersections.values()):
        raise ValueError(f"Train/SMOKE overlap: {intersections}")
    fit = []
    for world in worlds:
        rows = list(zip(world["docs"], world["units"], strict=True))
        order = sorted(set(rows), key=lambda row: hkey("bridge", world["name"] + row[0] + row[1]))
        fit.extend(t for _, t in order[:FIT_PER_WORLD])
    origins = [MU, *(DOLPHIN / f"registry/personas/{persona}/{file}"
                     for persona in ("morgan", "riley") for file in ("facts.yaml", "life_sim.yaml"))]
    receipt = dict(train_sha256={str(path): smoke.digest(path) for path in origins},
                   train_worlds={w["name"]: {"tasks": len(w["tasks"]), "units": len(w["units"]),
                                             "sources": len(set(w["docs"]))} for w in worlds},
                   bridge_pairs=len(fit), intersections=intersections,
                   exclusions=dict(audit), training_tokens=0)
    receipt["prepare_cpu_wall_s"] = time.monotonic() - start
    smoke.write_json(TRAIN, dict(worlds=worlds, fit=fit, receipt=receipt))
    smoke.write_json(TRAIN_RECEIPT, receipt)
    print(receipt, flush=True)


def freeze():
    from importlib.metadata import version

    train_audit = smoke.read_json(TRAIN_RECEIPT)
    origins = tuple(Path(path) for path in train_audit["train_sha256"])
    for path in origins:
        smoke.check_hash(path, train_audit["train_sha256"][str(path)])
    nomic_files = tuple(NOMIC / name for name in
                        ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"))
    smoke.write_freeze(FREEZE,
        (Path(__file__), WSP / "PROTOCOL_D2_V4.md", smoke.FREEZE, smoke.S1_RESULT,
         smoke.S0_RESULT, reader.S0_FREEZE, TRAIN, TRAIN_RECEIPT, *origins, *nomic_files,
         smoke.SPACE / "encode.py", reader.LAYA / "model.safetensors",
         reader.LAYA / "encoder/config.json", reader.LAYA / "tokenizer/tokenizer.json",
         reader.LAYA / "tokenizer/tokenizer_config.json"),
        stage="WSP zero SGD", arm=PRIMARY, seed=SEED, layer=LAYER, ridge=RIDGE,
        torch=version("torch"), transformers=version("transformers"))


def fit_ridge(x, y, weights=None):
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    mx, my = np.average(x, axis=0, weights=weights), np.average(y, axis=0, weights=weights)
    xc, yc = x - mx, y - my
    if weights is not None:
        scale = np.sqrt(weights)
        xc *= scale[:, None]
        yc *= scale.reshape((-1,) + (1,) * (y.ndim - 1))
    gram = xc.T @ xc
    gram.flat[::len(gram) + 1] += RIDGE * gram.trace() / len(gram)
    matrix = np.linalg.solve(gram, xc.T @ yc)
    return matrix.astype(np.float32), (my - mx @ matrix).astype(np.float32)


def apply(pair, vectors):
    return vectors @ pair[0] + pair[1]


def random_map(x, y, salt):
    x_mean, y_mean = x.mean(0), y.mean(0)
    matrix = np.random.default_rng(SEED + salt).standard_normal((x.shape[1], y.shape[1])).astype(np.float32)
    matrix *= np.linalg.norm(y - y_mean) / np.linalg.norm((x - x_mean) @ matrix)
    return matrix, y_mean - x_mean @ matrix


def capture_targets(encoder, tok, texts):
    """Fit L14 entry states from real contextual text, with lexical carrier as a control."""
    width = encoder.config.hidden_size
    lexical, contextual = (np.empty((len(texts), width), dtype=np.float32) for _ in range(2))
    captured = []
    hook = encoder.layers[LAYER - 1].register_forward_hook(lambda _m, _a, h: captured.append(h))
    try:
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        for start in range(0, len(texts), 24):
            indices = order[start:start + 24]
            batch = tok([texts[i] for i in indices], padding=True, truncation=True, max_length=256,
                        return_special_tokens_mask=True, return_tensors="pt").to("cuda")
            content = (batch.attention_mask & ~batch.special_tokens_mask.bool()).float()[..., None]
            if not content.sum(1).min():
                raise ValueError("Empty contextual target")
            encoder(input_ids=batch.input_ids, attention_mask=batch.attention_mask)
            lexical[indices] = ((encoder.get_input_embeddings()(batch.input_ids).float()
                                  * content).sum(1) / content.sum(1)).cpu().numpy()
            contextual[indices] = ((captured.pop().float() * content).sum(1) / content.sum(1)).cpu().numpy()
            thermal_pace(target_c=82, sync_cuda=False)
    finally:
        hook.remove()
    return lexical, contextual


def native_head(width):
    from safetensors import safe_open

    nn = torch.nn
    block = nn.TransformerEncoderLayer(width, width // 64, 4 * width, 0.1,
                                      batch_first=True, norm_first=True)
    native = nn.ModuleDict(dict(head=nn.TransformerEncoder(block, 2, enable_nested_tensor=False),
        type_emb=nn.Embedding(3, width),
        scorer=nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(), nn.Linear(width, 1))))
    with safe_open(reader.LAYA / "model.safetensors", framework="pt", device="cpu") as weights:
        native.load_state_dict({k: weights.get_tensor(k) for k in native.state_dict()}, strict=True, assign=True)
    return native.eval().to(device="cuda", dtype=torch.float32)


def contextual_hidden(encoder, prefix, options, suffix, replacement, *, independent, slot=0):
    if replacement is None:
        states = reader.contextualize(encoder, prefix, options, suffix, independent=independent)
    else:
        def inject(_module, _args, output):
            revised = output.clone()
            if independent:
                revised[:, len(prefix):-1] = replacement.to(output.dtype)
            else:
                revised[0, len(prefix):-1] = replacement.reshape(-1, replacement.shape[-1]).to(output.dtype)
            return revised
        handle = encoder.layers[LAYER - 1].register_forward_hook(inject)
        try:
            states = reader.contextualize(encoder, prefix, options, suffix, independent=independent)
        finally:
            handle.remove()
    return (states[:, len(prefix) + slot] if independent
            else states[0, len(prefix) + slot:-1:options.shape[1]]).float()


def frame(tok, encoder, question):
    ids = tok(question, add_special_tokens=True, return_tensors="pt").input_ids.to("cuda")[0]
    if len(ids) > reader.TASK_BUDGET:
        raise ValueError("Task exceeds WSP task budget")
    emb = encoder.get_input_embeddings()
    return emb(ids), emb(ids.new_tensor([tok.sep_token_id]))


def options_for(method, means, vectors, witnesses, bridges, dtype):
    codes = means[:, None] if method == "wsp_centroid" else np.stack((means, vectors[witnesses]), axis=1)
    codes = smoke.normalized(codes)
    fit_input, fit_context, random_input, random_context = bridges
    carrier, contextual = (random_input, random_context) if method == "random_witness" else (fit_input, fit_context)
    def tensor(pair, bank):
        return torch.from_numpy(apply(pair, bank)).to(device="cuda", dtype=dtype)
    replacement = None if method == "wsp_passthrough" else tensor(contextual, codes)
    return tensor(carrier, codes), replacement


def features(tok, encoder, method, question, means, vectors, witnesses, bridges):
    prefix, suffix = frame(tok, encoder, question)
    options, replacement = options_for(method, means, vectors, witnesses, bridges, prefix.dtype)
    if method != "wsp_independent":
        order = reader.canonical_order(options)
        options = options[order]
        if replacement is not None:
            replacement = replacement[order]
        if method == "wsp_shuffle":
            magnitudes = replacement.float().norm(dim=-1, keepdim=True)
            replacement = (torch.nn.functional.normalize(replacement.roll(1, 0).float(), dim=-1)
                           * magnitudes).to(prefix.dtype)
        return contextual_hidden(encoder, prefix, options, suffix, replacement,
                                 independent=False)[order.argsort()]
    return torch.cat([contextual_hidden(encoder, prefix, options[i:i + 64], suffix,
                                       replacement[i:i + 64], independent=True)
                      for i in range(0, len(means), 64)])


def cluster(vectors):
    from sklearn.cluster import MiniBatchKMeans

    km = MiniBatchKMeans(n_clusters=int(np.ceil(len(vectors) / 16)), random_state=SEED, n_init=1,
                         batch_size=1024, max_iter=5, max_no_improvement=None, reassignment_ratio=0)
    _, assignments = np.unique(km.fit_predict(vectors), return_inverse=True)
    sizes = np.bincount(assignments)
    sums = np.zeros((len(sizes), vectors.shape[1]), np.float32)
    np.add.at(sums, assignments, vectors)
    return (sums / sizes[:, None]).astype(np.float32), assignments


def fit_heads(tok, encoder, encode, train, bridges):
    rows = defaultdict(list)
    labels, weights, worlds = [], [], []
    for world in train["worlds"]:
        vectors = encode(world["units"])
        queries = encode([t["question"] for t in world["tasks"]], query=True)
        means, assign = cluster(vectors)
        for task, query in zip(world["tasks"], queries, strict=True):
            witnesses = reader.witness_indices(query @ vectors.T, assign, len(means))
            y = np.zeros(len(means), dtype=np.float32)
            y[np.unique(assign[task["positives"]])] = 1
            if not 0 < y.sum() < len(y):
                raise ValueError("Head fit requires both classes per task")
            for method in FIT_METHODS:
                h = features(tok, encoder, method, task["question"], means, vectors, witnesses, bridges)
                rows[method].append(h.cpu().numpy())
            labels.append(y)
            weights.append(np.where(y > 0, .5 / y.sum(), .5 / (len(y) - y.sum())))
            worlds.append(world["name"])
            thermal_pace(target_c=82)
        print("WSP fitted features", world["name"], len(means), flush=True)
    y, w = np.concatenate(labels), np.concatenate(weights)
    heads = {key: fit_ridge(np.concatenate(value), y, w) for key, value in rows.items()}
    return heads, dict(tasks=len(labels), worlds=dict(Counter(worlds)), region_rows=len(y))


def fidelity(tok, encoder, name, panel, task, vectors, means, witnesses, bridges):
    prefix, suffix = frame(tok, encoder, task)
    index = int(witnesses[0])
    body = panel["units"][index]["text"]
    token_ids = tok(body, add_special_tokens=False, truncation=True, max_length=128,
                    return_tensors="pt").input_ids[0].to("cuda")
    emb = encoder.get_input_embeddings()
    method = PRIMARY
    options, replacement = options_for(method, means[:4], vectors, witnesses[:4], bridges, prefix.dtype)
    soft = contextual_hidden(encoder, prefix, options, suffix, replacement, independent=False, slot=1)[0]
    length = len(prefix)
    text_start, text_end = length + 1, length + 1 + len(token_ids)
    # Expand only the focal witness. Keep the focal centroid, the other
    # numeric options and final SEP identical to the inference frame.
    actual = torch.cat((prefix, options[0, :1], emb(token_ids), options[1:].flatten(0, 1), suffix))[None]
    pos = torch.cat((torch.arange(text_end, device=actual.device),
                     (length + torch.arange(2, device=actual.device)).repeat(3),
                     actual.new_tensor([length + 2], dtype=torch.long)))[None]

    def hold_background(_module, _args, output):
        revised = output.clone()
        revised[0, length] = replacement[0, 0]
        revised[0, text_end:-1] = replacement[1:].flatten(0, 1)
        return revised

    masks = {"full_attention": None, "sliding_attention": None}
    handle = encoder.layers[LAYER - 1].register_forward_hook(hold_background)
    try:
        text = encoder(inputs_embeds=actual, attention_mask=masks, position_ids=pos).last_hidden_state
    finally:
        handle.remove()
    target = text[0, text_start:text_end].float().mean(0)
    wrong_options, wrong_replacement = options.clone(), replacement.clone()
    wrong_options[0, 1] = options[1, 1]
    wrong_replacement[0, 1] = replacement[1, 1]
    wrong = contextual_hidden(encoder, prefix, wrong_options, suffix, wrong_replacement,
                              independent=False, slot=1)[0]
    lexical, contextual = capture_targets(encoder, tok, [body])
    code = vectors[index:index + 1]

    def target_agreement(pair, truth):
        projected = apply(pair, code)
        magnitude = np.linalg.norm(truth)
        return dict(cosine=float((projected * truth).sum() / (np.linalg.norm(projected) * magnitude)),
                    relative_l2=float(np.linalg.norm(projected - truth) / magnitude))

    cosine = torch.nn.functional.cosine_similarity
    return dict(panel=name, unit=panel["units"][index]["id"], trailing_sep=True,
                lexical_target=target_agreement(bridges[0], lexical),
                layer14_target=target_agreement(bridges[1], contextual),
                soft_text_final_cos=float(cosine(soft, target, dim=0)),
                wrong_identity_final_cos=float(cosine(wrong, target, dim=0)))


def score_gate(results, s1):
    cap = str(smoke.GATE_U)
    methods = smoke.CONTROL_ROWS
    axes = (("localized", "complete"), ("zero_overlap", "hits"), ("authority", "hits"))
    def pool(table, method, kind, field):
        return sum(x[method]["summary"][cap]["metrics"][kind][field] for x in table.values())
    rows = {}
    for kind, field in axes:
        actual = pool(results, PRIMARY, kind, field)
        controls = {m: pool(s1, m, kind, field) for m in methods}
        best = max(controls.values())
        rows[kind] = dict(wsp=actual, controls=controls, passed=actual > best if kind == "localized" else actual >= best)
    return dict(passed=all(x["passed"] for x in rows.values()), budget=smoke.GATE_U, axes=rows)


def run(expected):
    from astra.tools.gpu_guard import gpu_guard
    from astra.tools.thermal_guard import thermal_pace as pace
    from threadpoolctl import threadpool_limits
    global torch, np, thermal_pace
    import torch
    import numpy as np
    thermal_pace = pace
    smoke.np = np
    reader.torch = torch
    reader.claim_ok()
    frozen = smoke.verify_freeze(FREEZE, expected)
    smoke_sha = frozen["sha256"][smoke.FREEZE.name]
    smoke.verify_freeze(smoke.FREEZE, smoke_sha)
    s1 = smoke.read_json(smoke.S1_RESULT)
    if (not s1["passed"] or s1["freeze_sha256"] != smoke_sha
            or s1["s0_sha256"] != frozen["sha256"][smoke.S0_RESULT.name]):
        raise ValueError("WSP requires S1 on the same pinned S0 and SMOKE receipts")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    started = time.monotonic()
    result = dict(freeze=expected, training_tokens=0, stage="construction", passed=False)
    try:
        with gpu_guard(max_gb=6, name="atlas_wsp_d2_v4", host_gb=8, apply_torch=False), \
                torch.inference_mode(), threadpool_limits(limits=4):
            torch.cuda.set_per_process_memory_fraction(5.4e9 / torch.cuda.get_device_properties(0).total_memory)
            from encode import load as load_nomic, encode as encode_nomic
            train = smoke.read_json(TRAIN)
            result["cross_world_exact_unit_overlap"] = check_cross_worlds(train["worlds"])
            tok, encoder = reader.load_laya()
            nomic_tok, nomic = load_nomic("nomic")
            encoding_cost = []
            def encode_many(texts, query=False):
                values, cost = encode_nomic("nomic", nomic_tok, nomic, texts, query=query)
                encoding_cost.append(cost)
                return smoke.normalized(values["mean"].astype(np.float32))
            x = encode_many(train["fit"])
            lexical, contextual = capture_targets(encoder, tok, train["fit"])
            bridges = (fit_ridge(x, lexical), fit_ridge(x, contextual),
                       random_map(x, lexical, 0), random_map(x, contextual, 1))
            heads, fitted = fit_heads(tok, encoder, encode_many, train, bridges)
            coefficients = OUT / f"coefficients-{expected[:12]}.npz"
            pairs = dict(input=bridges[0], contextual=bridges[1], **heads)
            with coefficients.open("xb") as handle:
                np.savez(handle, **{f"{name}_{kind}": values[i] for name, values in pairs.items()
                                    for i, kind in enumerate(("weight", "bias"))})
            result.update(fit=fitted, coefficients=dict(path=str(coefficients), sha256=smoke.digest(coefficients)), fit_data=train["receipt"], encoding_cost=encoding_cost,
                          construction_wall_s=time.monotonic() - started)
            del nomic
            torch.cuda.empty_cache()
            native = native_head(encoder.config.hidden_size)
            result["stage"] = "smoke"
            result["by_corpus"], result["fidelity"] = {}, []
            manifest = smoke.read_json(smoke.SMOKE)
            for name in smoke.PANELS:
                panel, vectors, queries = smoke.input_panel(name)
                with np.load(smoke.RUN / (name + ".npz"), allow_pickle=False) as atlas:
                    means, assign = atlas["means"], atlas["assignments"]
                arms, timing = defaultdict(list), defaultdict(list)
                tasks = manifest[name]["tasks"]
                for j, task in enumerate(tasks):
                    question = panel["tasks"][task["index"]]["question"]
                    dense_start = time.perf_counter()
                    dense = queries[task["index"]] @ vectors.T
                    witnesses = reader.witness_indices(dense, assign, len(means))
                    timing["full_unit_scan_and_witness_s"].append(time.perf_counter() - dense_start)
                    for method in METHODS:
                        thermal_pace(target_c=82)
                        begin = time.perf_counter()
                        h = features(tok, encoder, method, question, means, vectors, witnesses, bridges)
                        score = apply(heads.get(method, heads[PRIMARY]), h.cpu().numpy())
                        timing[method].append(time.perf_counter() - begin)
                        order = smoke.region_order(score, assign, dense)
                        arms[method].append(smoke.rank_cases(order, task, panel, tok))
                        if method == PRIMARY:
                            # The fixed choice type is the only graft. Region states
                            # serve as option summaries, outside the released text layout.
                            native_start = time.perf_counter()
                            typed = native["head"]((h + native["type_emb"].weight[0])[None])
                            score = native["scorer"](typed)[0, :, 0].cpu().numpy()
                            timing["native_choice"].append(timing[PRIMARY][-1] + time.perf_counter() - native_start)
                            arms["native_choice"].append(smoke.rank_cases(smoke.region_order(score, assign, dense),
                                                                          task, panel, tok))
                    if j < 4:
                        result["fidelity"].append(fidelity(tok, encoder, name, panel, question, vectors,
                                                           means, witnesses, bridges))
                controls = {m: s1["by_corpus"][name][m]["per_task"] for m in smoke.CONTROL_ROWS}
                result["by_corpus"][name] = {key: dict(summary=smoke.summarize(rows), per_task=rows,
                    paired=smoke.paired(rows, controls), scoring_s=timing[key]) for key, rows in arms.items()}
                result.setdefault("scan_s", {})[name] = timing["full_unit_scan_and_witness_s"]
                print("WSP evaluated", name, flush=True)
            result["gate"] = score_gate(result["by_corpus"], s1["by_corpus"])
            result["passed"] = result["gate"]["passed"]
            result["torch_peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        result["wall_s"] = time.monotonic() - started
        smoke.write_json(RESULT, result)
    Path(os.environ["ASTRA_QUEUE_OUTCOME"]).write_text("ran " + str(RESULT), encoding="utf8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("prepare", "freeze", "run"))
    ap.add_argument("--freeze-sha")
    args = ap.parse_args()
    if args.stage == "prepare":
        smoke.cpu_guard(prepare, allow_gpu_overlap=True)
    elif args.stage == "freeze":
        freeze()
    elif args.freeze_sha:
        run(args.freeze_sha)
    else:
        ap.error("run needs --freeze-sha")


if __name__ == "__main__":
    main()
