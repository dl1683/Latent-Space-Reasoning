"""Zero-SGD WSP arm of the Atlas Reader: closed-form bridges into Laya + closed-form heads.

Stages: prepare (CPU, builds the source-disjoint TRAIN split), freeze, run (GPU queue).
See PROTOCOL.md in this folder.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from hashlib import sha256
import math
import os
from pathlib import Path
import re
import statistics
import sys
import time
import unicodedata

WSP = Path(__file__).resolve().parent
sys.path.insert(0, str(WSP.parent))
import smoke  # noqa: E402  (sets bench/space/sutra paths)
import reader  # noqa: E402
from smoke import DATA, D2, HERE, PANELS, RUN, SPACE, digest, read_json, verify_freeze, write_freeze, write_json  # noqa: E402
from loaders import dolphin, icici_rehearsal, json_lines, yaml_file, MUSIQUE_DEV_SHA256  # noqa: E402
from schema import Document, KEY_MATERIAL, allowed, evidence_units  # noqa: E402
from build_panels import ICICI, PROJECTS, HUB, words  # noqa: E402

OUT = DATA / "reader/wsp"
TRAIN_JSON = OUT / "train.json"
P8 = DATA / "probes/extract_decide/run1"
P8_JSON = WSP.parent.parent / "probes/extract_decide"
ALL_D2 = ("dolphin_alex", "musique_eval80", "icici_rehearsal", "loong_paper")
LAYERS = (7, 14, 21)
SEED = 371
TASK_TOKENS = 128
PCTS = (1, 3, 5, 10)
SKIPS = tuple(round(0.05 * i, 2) for i in range(1, 20))
LAMBDAS = (1e-3, 1e-2, 1e-1, 1.0)
FROZEN = {}


def sig(text):
    return sha256(" ".join(unicodedata.normalize("NFKC", text).casefold().split()).encode()).hexdigest()


def hkey(tag, value):
    return sha256(f"atlas-wsp-arm-v1:{tag}:{value}".encode()).digest()


# ---------------------------------------------------------------- prepare (CPU)

def eval_signatures():
    units, questions = set(), set()
    for name in ALL_D2:
        panel = read_json(D2 / (name + ".json"))
        units.update(sig(u["text"]) for u in panel["units"])
        questions.update(sig(t["question"]) for t in panel["tasks"])
    return units, questions


def dolphin_world(persona, eval_units, eval_questions, receipt):
    root = PROJECTS / "benchmarks/dolphinbench"
    corpus = next(dolphin(root, (persona,)))
    facts = {str(f["id"]): f for f in yaml_file(root / f"registry/personas/{persona}/facts.yaml")["facts"]}
    texts, docs, pos, by_doc = [], [], {}, defaultdict(list)
    dropped = 0
    for doc_id, doc in corpus.documents.items():
        for u in evidence_units(doc, turn=True):
            if sig(u.text) in eval_units or KEY_MATERIAL.search(u.text):
                dropped += 1
                continue
            pos[u.id] = len(texts)
            by_doc[doc_id].append((u.id, words(u.text)))
            texts.append(u.text)
            docs.append(doc_id)
    tasks, seen_gold = [], set()
    for t in sorted(corpus.tasks, key=lambda t: hkey(persona, t.id)):
        if sig(t.question) in eval_questions:
            receipt["dropped_question_overlap"] += 1
            continue
        groups = []
        for g in t.evidence:
            terms = words(facts[g.label.split()[-1]]["statement"])
            for doc in g.ids:
                scored = [(len(terms & w), uid) for uid, w in by_doc.get(doc, [])]
                peak = max((s for s, _ in scored), default=0)
                local = [pos[uid] for s, uid in scored if s == peak] if peak >= 2 else []
                source = [pos[uid] for uid, _ in by_doc.get(doc, [])]
                if source:
                    groups.append(dict(source=source, localized=local))
        gold = tuple(sorted({docs[g["source"][0]] for g in groups}))
        if not any(g["localized"] for g in groups) or gold in seen_gold:
            receipt["dropped_unlabelled_or_duplicate_gold"] += 1
            continue
        seen_gold.add(gold)
        tasks.append(dict(id=t.id, question=t.question, groups=groups))
        if len(tasks) == 96:
            break
    receipt[f"dolphin_{persona}_units_dropped_eval_overlap"] = dropped
    return dict(name=f"dolphin_{persona}", units=texts, docs=docs, tasks=tasks)


def musique_worlds(eval_units, eval_questions, receipt):
    path, = (HUB / "datasets--voidful--MuSiQue/snapshots").glob("*/musique_ans_v1.0_dev.jsonl")
    if digest(path) != MUSIQUE_DEV_SHA256:
        raise ValueError("Unexpected MuSiQue dev snapshot")
    rows = [r for r in json_lines(path) if r["id"].startswith("2hop")]
    pool_titles = {sig(p["title"]) for r in rows[:100] for p in r["paragraphs"]}
    pool_texts = {sig(p["paragraph_text"]) for r in rows[:100] for p in r["paragraphs"]}
    kept = []
    for r in rows[100:]:
        if (sig(r["question"]) in eval_questions or KEY_MATERIAL.search(r["question"]) or
                any(sig(p["title"]) in pool_titles or sig(p["paragraph_text"]) in pool_texts
                    for p in r["paragraphs"])):
            receipt["musique_rows_dropped_pool_overlap"] += 1
            continue
        kept.append(r)
    receipt["musique_rows_after_100_eligible"] = len(kept)
    kept.sort(key=lambda r: hkey("musique", r["id"]))
    chosen, gold_seen = [], set()
    for r in kept:
        gold = tuple(sorted(sig(p["title"] + "\n" + p["paragraph_text"]) for p in r["paragraphs"] if p["is_supporting"]))
        if gold in gold_seen or len(gold) != 2:
            continue
        gold_seen.add(gold)
        chosen.append(r)
        if len(chosen) == 128:
            break
    worlds = []
    for w in range(4):
        texts, docs, by_doc = [], [], {}
        tasks = []
        for r in chosen[32 * w:32 * w + 32]:
            ids = {}
            for p in r["paragraphs"]:
                key = sha256((p["title"] + "\n" + p["paragraph_text"]).encode()).hexdigest()
                ids[p["idx"]] = key
                if key not in by_doc:
                    by_doc[key] = []
                    for u in evidence_units(Document(key, p["paragraph_text"], key)):
                        if sig(u.text) in eval_units or KEY_MATERIAL.search(u.text):
                            receipt["musique_units_dropped_eval_overlap"] += 1
                            continue
                        by_doc[key].append(len(texts))
                        texts.append(u.text)
                        docs.append(key)
            answers = {ids[h["paragraph_support_idx"]]: h["answer"] for h in r["question_decomposition"]}
            groups = []
            for p in r["paragraphs"]:
                if not p["is_supporting"]:
                    continue
                key = ids[p["idx"]]
                source = by_doc[key]
                target = answers.get(key)
                pattern = r"(?<!\w)" + re.escape(target) + r"(?!\w)" if target else None
                local = [i for i in source if pattern and re.search(pattern, texts[i], re.I)]
                if source:
                    groups.append(dict(source=source, localized=local or list(source)))
            if len(groups) == 2:
                tasks.append(dict(id=r["id"], question=r["question"], groups=groups))
        worlds.append(dict(name=f"musique_train{w}", units=texts, docs=docs, tasks=tasks))
    return worlds


def icici_fit_units(eval_units, receipt, limit=2500):
    _, manifest = icici_rehearsal(ICICI, PROJECTS / "icici-demo-corpus/research/DEMO_QUESTIONS.md")
    rehearsal = {u["document_id"] for u in read_json(D2 / "icici_rehearsal.json")["units"]}
    rows = sorted((r for r in manifest.values() if r.get("text_path") and r["doc_id"] not in rehearsal
                   and allowed(ICICI / r["text_path"])), key=lambda r: hkey("icici", r["doc_id"]))
    out = []
    for r in rows:
        try:
            text = (ICICI / r["text_path"]).read_bytes().decode("utf-8-sig")
        except (FileNotFoundError, UnicodeError):
            continue
        if KEY_MATERIAL.search(text):
            continue
        for u in evidence_units(Document(r["doc_id"], text, r["doc_id"])):
            if sig(u.text) not in eval_units and not KEY_MATERIAL.search(u.text):
                out.append(dict(text=u.text, doc="icici:" + r["doc_id"], family="icici_nonrehearsal"))
        if len(out) >= limit:
            break
    receipt["icici_fit_docs_outside_rehearsal"] = len({u["doc"] for u in out[:limit]})
    return out[:limit]


def prepare(path=TRAIN_JSON):
    receipt = defaultdict(int)
    eval_units, eval_questions = eval_signatures()
    worlds = [dolphin_world(p, eval_units, eval_questions, receipt) for p in ("morgan", "riley")]
    worlds += musique_worlds(eval_units, eval_questions, receipt)
    fit = []
    for w in worlds:
        family = "dolphin" if w["name"].startswith("dolphin") else "musique"
        rows = [dict(text=t, doc=w["name"] + ":" + d, family=family) for t, d in zip(w["units"], w["docs"])]
        rows.sort(key=lambda r: hkey("fit", r["doc"] + r["text"]))
        fit.extend(rows[:1250 if family == "dolphin" else 625])
    fit += icici_fit_units(eval_units, receipt)
    for row in fit:
        row["split"] = "val" if hkey("val", row["doc"])[0] < 26 else "fit"  # ~10% of documents
    receipt.update(icici_train_tasks=0, icici_note="rule bank covers exactly the rehearsal 28; 3 others unlabelled",
                   worlds={w["name"]: dict(units=len(w["units"]), tasks=len(w["tasks"])) for w in worlds},
                   fit_units=sum(r["split"] == "fit" for r in fit), val_units=sum(r["split"] == "val" for r in fit),
                   measured_train_eval_unit_overlap=sum(sig(t) in eval_units for w in worlds for t in w["units"]),
                   measured_train_eval_question_overlap=sum(sig(t["question"]) in eval_questions
                                                            for w in worlds for t in w["tasks"]))
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(path, dict(worlds=worlds, fit_units=fit, receipt=receipt))
    print({k: v for k, v in receipt.items()}, flush=True)


def freeze():
    files = [WSP / "wsp_arm.py", WSP / "PROTOCOL.md", HERE / "FREEZE.json", HERE / "SMOKE.json",
             HERE / "smoke.py", HERE / "reader.py", reader.LAYA / "model.safetensors",
             reader.LAYA / "encoder/config.json", reader.LAYA / "tokenizer/tokenizer.json", SPACE / "encode.py"]
    files += sorted(P8.glob("p8_*.npz")) + sorted(P8_JSON.glob("p8_*.json"))
    write_freeze(WSP / "FREEZE.json", files, stage="WSP arm zero SGD", seed=SEED, layers=list(LAYERS),
                 lambdas=list(LAMBDAS), task_tokens=TASK_TOKENS)


# ---------------------------------------------------------------- closed-form maps

def ridge_fit(x, y, lam, w=None):
    x = np.asarray(x, np.float64)
    y = np.asarray(y, np.float64)
    mx, my = np.average(x, 0, w), np.average(y, 0, w)
    xc, yc = x - mx, y - my
    if w is not None:
        s = np.sqrt(w)[:, None]
        xc, yc = xc * s, yc * s
    g = xc.T @ xc
    g.flat[::len(g) + 1] += lam * np.trace(g) / len(g)
    m = np.linalg.solve(g, xc.T @ yc)
    return m.astype(np.float32), (my - mx @ m).astype(np.float32)


def procrustes_fit(x, y):
    """Whitened orthogonal Procrustes with optimal isotropic scale."""
    x = np.asarray(x, np.float64)
    y = np.asarray(y, np.float64)
    mx, my = x.mean(0), y.mean(0)
    xc, yc = x - mx, y - my
    ev, basis = np.linalg.eigh(xc.T @ xc / len(xc))
    white = basis / np.sqrt(np.maximum(ev, 0) + 0.1 * ev.mean())
    z = xc @ white @ basis.T
    u, s, vt = np.linalg.svd(z.T @ yc, full_matrices=False)
    scale = s.sum() / (z ** 2).sum()
    m = white @ basis.T @ (scale * u @ vt)
    return m.astype(np.float32), (my - mx @ m).astype(np.float32)


def random_fit(x, y, seed):
    x = np.asarray(x, np.float64)
    y = np.asarray(y, np.float64)
    mx, my = x.mean(0), y.mean(0)
    g = np.random.default_rng(seed).standard_normal((x.shape[1], y.shape[1]))
    scale = np.sqrt(((y - my) ** 2).sum() / (((x - mx) @ g) ** 2).sum())
    m = g * scale
    return m.astype(np.float32), (my - mx @ m).astype(np.float32)


def apply(pair, codes):
    return (np.asarray(codes, np.float32) @ pair[0] + pair[1]).astype(np.float32)


def rowcos(a, b):
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    return (a * b).sum(1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-12)


# ---------------------------------------------------------------- Laya graph

class Inject:
    """Overwrite the residual stream entering layer L at the soft positions."""

    def __init__(self, model, layer, start, values):
        self.model, self.layer, self.start, self.values = model, layer, start, values

    def __enter__(self):
        if self.layer is None:
            self.handle = None
            return self

        def hook(_m, _a, out):
            out[:, self.start:self.start + len(self.values)] = self.values.to(out.dtype)
            return out
        self.handle = self.model.layers[self.layer - 1].register_forward_hook(hook)
        return self

    def __exit__(self, *_):
        if self.handle is not None:
            self.handle.remove()


def graph(model, pre, soft_in, post=None, layer=None, inject=None):
    """pre/post: (1,t,d) embeddings; soft_in/inject: (R,d) tensors. Returns (T,d) final hidden."""
    parts = [pre, soft_in.to(pre.dtype)[None]] + ([post] if post is not None else [])
    mixed = torch.cat(parts, 1)
    if mixed.shape[1] > model.config.max_position_embeddings:
        raise ValueError("Atlas exceeds encoder positions")
    with Inject(model, layer, pre.shape[1], inject):
        return model(inputs_embeds=mixed).last_hidden_state[0].float()


def text_states(model, tok, texts, max_length=256):
    """Mean over content tokens of raw input embeddings, layer-L residuals and final hidden."""
    emb = model.get_input_embeddings()
    out = {k: np.zeros((len(texts), model.config.hidden_size), np.float32)
           for k in ("in", *[f"L{l}" for l in LAYERS], "final")}
    captured = {}
    handles = [model.layers[l - 1].register_forward_hook(
        lambda _m, _a, o, l=l: captured.__setitem__(l, o)) for l in LAYERS]
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    tok.padding_side = "right"
    try:
        for s in range(0, len(order), 32):
            idx = order[s:s + 32]
            batch = tok([texts[i] for i in idx], padding=True, truncation=True, max_length=max_length,
                        add_special_tokens=True, return_tensors="pt").to("cuda")
            mask = batch["attention_mask"].clone()
            mask[:, 0] = 0
            mask[torch.arange(len(idx)), batch["attention_mask"].sum(1) - 1] = 0
            if not bool((mask.sum(1) > 0).all()):
                raise ValueError("Empty content span")
            m = mask.unsqueeze(-1).float()
            final = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).last_hidden_state

            def pool(t):
                return ((t.float() * m).sum(1) / m.sum(1)).cpu().numpy()
            out["in"][idx] = pool(emb(batch["input_ids"]))
            out["final"][idx] = pool(final)
            for l in LAYERS:
                out[f"L{l}"][idx] = pool(captured[l])
            thermal_pace(target_c=82, sync_cuda=False)
    finally:
        for h in handles:
            h.remove()
    return out


def kmeans_regions(vectors):
    from sklearn.cluster import MiniBatchKMeans

    km = MiniBatchKMeans(n_clusters=math.ceil(len(vectors) / 16), random_state=SEED, n_init=1, batch_size=1024,
                         max_iter=5, max_no_improvement=None, reassignment_ratio=0)
    _, assign = np.unique(km.fit_predict(vectors), return_inverse=True)
    sizes = np.bincount(assign)
    sums = np.zeros((len(sizes), vectors.shape[1]), np.float32)
    np.add.at(sums, assign, vectors)
    return smoke.normalized(sums / sizes[:, None]), assign


def native_head(width):
    from safetensors import safe_open

    nn = torch.nn
    layer = nn.TransformerEncoderLayer(width, width // 64, 4 * width, 0.1, batch_first=True, norm_first=True)
    native = nn.ModuleDict({
        "head": nn.TransformerEncoder(layer, 2, enable_nested_tensor=False),
        "type_emb": nn.Embedding(3, width),
        "scorer": nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(), nn.Linear(width, 1)),
    })
    with safe_open(reader.LAYA / "model.safetensors", framework="pt", device="cpu") as weights:
        state = {k: weights.get_tensor(k) for k in native.state_dict()}
    native.load_state_dict(state, strict=True, assign=True)
    return native.eval().to(device="cuda", dtype=torch.float32)


class Engine:
    def __init__(self, tok, model, arms, native):
        self.tok, self.model, self.arms, self.native = tok, model, arms, native
        self.emb = model.get_input_embeddings()
        self.truncated = 0

    def task_ids(self, question):
        ids = self.tok(question, add_special_tokens=True, return_tensors="pt")["input_ids"]
        if ids.shape[1] > TASK_TOKENS:
            self.truncated += 1
            ids = torch.cat((ids[:, :TASK_TOKENS - 1], ids[:, -1:]), 1)
        return ids.to("cuda")

    def soft(self, arm, codes):
        spec = self.arms[arm]
        soft_in = torch.from_numpy(apply(spec["input"], codes)).to("cuda")
        inject = None if spec["layer"] is None else torch.from_numpy(apply(spec["inject"], codes)).to("cuda")
        return soft_in, inject

    def atlas_hidden(self, arm, ids, soft):
        soft_in, inject = soft
        return graph(self.model, self.emb(ids), soft_in, layer=self.arms[arm]["layer"], inject=inject)

    def native_scores(self, hidden, t):
        h = hidden[None] + self.native["type_emb"].weight[2].float()
        h = self.native["head"](h)
        return self.native["scorer"](h[0, t:]).float()[:, 0]


def head_scores(hidden, t, head):
    region = hidden[t:]
    task = hidden[1:t - 1].mean(0) if t > 2 else hidden[0]
    out = {"zerofit_cos": torch.nn.functional.cosine_similarity(region, task[None], dim=1)}
    if head is not None:
        w, b = head
        out["ridge_head"] = region @ torch.from_numpy(w).to("cuda") + float(b)
    return out


# ---------------------------------------------------------------- heads (TRAIN only)

def collect_train(engine, worlds, world_vecs):
    feats = {arm: [] for arm in engine.arms}
    meta = []
    for wi, (world, vecs) in enumerate(zip(worlds, world_vecs, strict=True)):
        regions, assign = kmeans_regions(vecs)
        softs = {arm: engine.soft(arm, regions) for arm in engine.arms}
        for task in world["tasks"]:
            pos = sorted({int(assign[i]) for g in task["groups"] for i in g["localized"]})
            label = np.zeros(len(regions), np.float32)
            label[pos] = 1
            if not 0 < label.sum() < len(label):
                continue
            ids = engine.task_ids(task["question"])
            for arm in engine.arms:
                hidden = engine.atlas_hidden(arm, ids, softs[arm])
                feats[arm].append(hidden[ids.shape[1]:].to(torch.float16).cpu().numpy())
            meta.append((wi, label))
            thermal_pace(target_c=82, sync_cuda=False)
        print("train world", world["name"], len(regions), "regions", flush=True)
    return feats, meta


def head_stats(x, y, w):
    x = x.astype(np.float64)
    return dict(sw=w.sum(), sx=w @ x, sy=w @ y, sxx=(x * w[:, None]).T @ x, sxy=(x * w[:, None]).T @ y)


def head_solve(stats, lam):
    sw = sum(s["sw"] for s in stats)
    sx = sum(s["sx"] for s in stats)
    sy = sum(s["sy"] for s in stats)
    g = sum(s["sxx"] for s in stats) - np.outer(sx, sx) / sw
    c = sum(s["sxy"] for s in stats) - sx * sy / sw
    g.flat[::len(g) + 1] += lam * np.trace(g) / len(g)
    w = np.linalg.solve(g, c)
    return w.astype(np.float32), float(sy / sw - (sx / sw) @ w)


def fit_head(feats, meta):
    worlds = sorted({wi for wi, _ in meta})
    folded = {}
    for x, (wi, y) in zip(feats, meta, strict=True):
        n = y.sum()
        s = head_stats(x, y, np.where(y > 0, 0.5 / n, 0.5 / (len(y) - n)))
        folded[wi] = s if wi not in folded else {k: folded[wi][k] + s[k] for k in s}
    selection = {}
    for lam in LAMBDAS:
        per_world = []
        for k in worlds:
            wvec, b = head_solve([folded[j] for j in worlds if j != k], lam)
            rec = []
            for x, (wi, y) in zip(feats, meta):
                if wi != k:
                    continue
                s = x.astype(np.float32) @ wvec + b
                top = np.argsort(-s, kind="stable")[:math.ceil(0.05 * len(s))]
                rec.append(y[top].sum() / y.sum())
            per_world.append(float(np.mean(rec)))
        selection[str(lam)] = per_world
    best = max(LAMBDAS, key=lambda lam: np.mean(selection[str(lam)]))
    return head_solve(list(folded.values()), best), dict(lambda_selected=best, lowo_recall_at_5pct=selection,
                                                          rows=sum(len(y) for _, y in meta), tasks=len(meta))


# ---------------------------------------------------------------- evaluation

def p8_measure(scores, groups, n_regions, sizes, n_units):
    res = {}
    order = np.argsort(-scores, axis=1, kind="stable")
    for skip in SKIPS:
        n = max(1, int(np.ceil((1 - skip) * n_regions)))
        keep = np.zeros_like(scores, dtype=bool)
        np.put_along_axis(keep, order[:, :n], True, axis=1)
        hits = [sum(bool(keep[i, r].any()) for r in g) for i, g in enumerate(groups)]
        res[f"{skip:.2f}"] = dict(hits=int(sum(hits)), labels=sum(len(g) for g in groups),
                                  complete=sum(h == len(g) for h, g in zip(hits, groups)), tasks=len(groups),
                                  regions_skipped=float(1 - keep.mean()),
                                  units_skipped=float(1 - (keep @ sizes).mean() / n_units))
    full = [float(k) for k, v in res.items() if v["hits"] == v["labels"]]
    return dict(max_fixed_skip_at_full_localized_recall=max(full, default=0.0), grid=res)


def evaluate(engine, heads):
    manifest = read_json(HERE / "SMOKE.json")
    out = {}
    for name in PANELS:
        panel, vectors, queries = smoke.input_panel(name)
        with np.load(RUN / (name + ".npz"), allow_pickle=False) as atlas:
            means, assign = smoke.normalized(atlas["means"]), atlas["assignments"]
        trials = manifest[name]["tasks"]
        query = queries[[t["index"] for t in trials]]
        wq, wm = smoke.whiten(vectors, query, means)
        rows = defaultdict(list)
        for method, (l, r) in {"control_cosine": (query, means), "control_white_cosine": (wq, wm)}.items():
            rows[method] = [smoke.rank_cases(s, t, assign) for s, t in zip(l @ r.T, trials)]
        times = defaultdict(list)
        for arm in engine.arms:
            soft = engine.soft(arm, means)
            for trial in trials:
                ids = engine.task_ids(panel["tasks"][trial["index"]]["question"])
                thermal_pace(target_c=82)
                t0 = time.perf_counter()
                hidden = engine.atlas_hidden(arm, ids, soft)
                scores = head_scores(hidden, ids.shape[1], heads[arm][0])
                scores["native_head"] = engine.native_scores(hidden, ids.shape[1])
                torch.cuda.synchronize()
                times[arm].append(time.perf_counter() - t0)
                for head, s in scores.items():
                    s = s.cpu().numpy().astype(np.float64)
                    if not np.isfinite(s).all():
                        raise ValueError(f"Nonfinite {arm}/{head}")
                    rows[f"{arm}|{head}"].append(smoke.rank_cases(s, trial, assign))
        out[name] = dict(regions=len(means), units=len(vectors),
                         warm_median_ms={a: 1000 * statistics.median(v[1:]) for a, v in times.items()},
                         summary={k: smoke.summarize(v, len(means), len(vectors)) for k, v in rows.items()},
                         per_task=rows)
        print("SMOKE scored", name, flush=True)
    return out


def evaluate_p8(engine, heads):
    out = {}
    for name in ("musique_eval80", "icici_rehearsal", "dolphin_alex"):
        path = P8 / f"p8_{name}.npz"
        if path.as_posix() not in FROZEN:
            out[name] = "P8 Laya npz absent from the WSP freeze"
            continue
        with np.load(path) as z:
            laya, member = z["laya"], z["membership"]
        panel, vectors, queries = smoke.input_panel(name)
        n_regions = int(member.max()) + 1
        sizes = np.bincount(member, minlength=n_regions)
        sums = np.zeros((n_regions, 768), np.float32)
        np.add.at(sums, member, vectors)
        codes = smoke.normalized(sums / sizes[:, None])
        uid = {u["id"]: i for i, u in enumerate(panel["units"])}
        test, groups = [], []
        for i, t in enumerate(panel["tasks"]):
            if int(sha256(t["id"].encode()).hexdigest()[:8], 16) % 2 != 1:
                continue
            g = [np.unique(member[[uid[x] for x in gr["units"]]]) for gr in t["groups"] if gr["units"]]
            if g:
                test.append(i)
                groups.append(g)
        arms = {"p8_laya_text_medoid": laya[test], "control_cosine": queries[test] @ codes.T}
        for arm in engine.arms:
            soft = engine.soft(arm, codes)
            mats = defaultdict(list)
            for i in test:
                ids = engine.task_ids(panel["tasks"][i]["question"])
                hidden = engine.atlas_hidden(arm, ids, soft)
                s = head_scores(hidden, ids.shape[1], heads[arm][0])
                s["native_head"] = engine.native_scores(hidden, ids.shape[1])
                for k, v in s.items():
                    mats[k].append(v.cpu().numpy())
                thermal_pace(target_c=82, sync_cuda=False)
            for k, v in mats.items():
                arms[f"{arm}|{k}"] = np.stack(v)
        p8 = read_json(P8_JSON / f"p8_{name}.json") if (P8_JSON / f"p8_{name}.json").exists() else \
            read_json(P8_JSON / f"p8_dense_{name}.json")
        out[name] = dict(regions=n_regions, eval_tasks=len(test), labels=sum(len(g) for g in groups),
                         p8_sphere_reported={k: p8["arms"]["sphere"][k] for k in ("rank_skip_0.25", "rank_skip_0.50")},
                         arms={k: p8_measure(v, groups, n_regions, sizes, len(member)) for k, v in arms.items()})
        print("P8 frame scored", name, flush=True)
    return out


def fidelity(engine, bridges):
    manifest = read_json(HERE / "SMOKE.json")
    tok, model, emb = engine.tok, engine.model, engine.emb
    res = {}
    for name in PANELS:
        panel, vectors, _ = smoke.input_panel(name)
        chosen = sorted(range(len(vectors)), key=lambda j: hkey("fid", panel["units"][j]["id"]))[:32]
        texts = [panel["units"][j]["text"] for j in chosen]
        truth = text_states(model, tok, texts)
        codes = vectors[chosen]
        arm_rows = {}
        oracle = {"oracle_in": (truth["in"], None, None), "oracle_L14": (truth["in"], 14, truth["L14"])}
        candidates = {a: (apply(s["input"], codes), s["layer"], None if s["layer"] is None else apply(s["inject"], codes))
                      for a, s in engine.arms.items()}
        for arm, (soft_in, layer, inject) in {**candidates, **oracle}.items():
            finals = []
            for k, text in enumerate(texts):
                ids = tok(text, truncation=True, max_length=256, return_tensors="pt")["input_ids"].to("cuda")
                e = emb(ids)
                h = graph(model, e[:, :1], torch.from_numpy(soft_in[k:k + 1]).to("cuda"), e[:, -1:], layer,
                          None if inject is None else torch.from_numpy(inject[k:k + 1]).to("cuda"))
                finals.append(h[1].cpu().numpy())
            finals = np.stack(finals)
            matched = rowcos(finals, truth["final"])
            swapped = rowcos(finals, np.roll(truth["final"], 1, 0))
            row = dict(final_hidden_cos=float(matched.mean()), swapped_cos=float(swapped.mean()),
                       identity_gap=float(matched.mean() - swapped.mean()),
                       input_target_cos=float(rowcos(soft_in, truth["in"]).mean()))
            if layer is not None:
                row[f"L{layer}_target_cos"] = float(rowcos(inject, truth[f"L{layer}"]).mean())
                row[f"L{layer}_target_swapped_cos"] = float(rowcos(inject, np.roll(truth[f"L{layer}"], 1, 0)).mean())
            arm_rows[arm] = row
            thermal_pace(target_c=82, sync_cuda=False)
        res[name] = dict(units=[panel["units"][j]["id"] for j in chosen], arms=arm_rows)
        print("fidelity", name, flush=True)
    return res


def decision_fidelity(engine, heads):
    from scipy.stats import pearsonr, spearmanr

    manifest = read_json(HERE / "SMOKE.json")
    out = {}
    pooled = defaultdict(lambda: ([], [], []))
    for name in PANELS:
        panel, vectors, _ = smoke.input_panel(name)
        with np.load(RUN / (name + ".npz"), allow_pickle=False) as atlas:
            means, assign = smoke.normalized(atlas["means"]), atlas["assignments"]
        members = defaultdict(list)
        for i, r in enumerate(assign):
            members[int(r)].append(i)
        per = {}
        for arm in engine.arms:
            w, b = heads[arm][0]
            wt = torch.from_numpy(w).to("cuda")
            text_s, soft_s, cos = [], [], []
            for trial in manifest[name]["tasks"][:4]:
                ids = engine.task_ids(panel["tasks"][trial["index"]]["question"])
                regs = sorted(range(len(means)), key=lambda r: hkey("dfid", f"{name}:{trial['id']}:{r}"))[:16]
                for r in regs:
                    body = "\n".join(panel["units"][i]["text"] for i in members[r])
                    rid = engine.tok(body, add_special_tokens=False, truncation=True,
                                     max_length=1024 - ids.shape[1], return_tensors="pt")["input_ids"].to("cuda")
                    ht = engine.model(inputs_embeds=torch.cat((engine.emb(ids), engine.emb(rid)), 1)).last_hidden_state[0].float()
                    pt = ht[ids.shape[1]:].mean(0)
                    hs = engine.atlas_hidden(arm, ids, engine.soft(arm, means[r:r + 1]))[ids.shape[1]]
                    text_s.append(float(pt @ wt + b))
                    soft_s.append(float(hs @ wt + b))
                    cos.append(float(torch.nn.functional.cosine_similarity(pt, hs, dim=0)))
                thermal_pace(target_c=82, sync_cuda=False)
            per[arm] = dict(pairs=len(cos), hidden_cos=float(np.mean(cos)),
                            head_pearson=float(pearsonr(text_s, soft_s)[0]),
                            head_spearman=float(spearmanr(text_s, soft_s)[0]))
            for lst, v in zip(pooled[arm], (text_s, soft_s, cos)):
                lst.extend(v)
        out[name] = per
        print("decision fidelity", name, flush=True)
    out["pooled"] = {a: dict(pairs=len(c), hidden_cos=float(np.mean(c)), head_pearson=float(pearsonr(t, s)[0]),
                             head_spearman=float(spearmanr(t, s)[0])) for a, (t, s, c) in pooled.items()}
    return out


# ---------------------------------------------------------------- run

def run(expected):
    reader.claim_ok()
    FROZEN.update(verify_freeze(WSP / "FREEZE.json", expected)["sha256"])
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = "4"
    global np, torch, thermal_pace
    import numpy as np
    import torch
    from threadpoolctl import threadpool_limits
    from astra.tools.gpu_guard import gpu_guard
    from astra.tools.thermal_guard import thermal_pace
    import encode

    reader.torch, smoke.np = torch, np
    torch.set_num_threads(4)
    started = time.monotonic()
    cost = {}
    with gpu_guard(max_gb=6, name="atlas_reader_wsp_arm", host_gb=10, apply_torch=False), \
            threadpool_limits(limits=4), torch.inference_mode():
        torch.cuda.set_per_process_memory_fraction(5.4e9 / torch.cuda.get_device_properties(0).total_memory)
        t0 = time.monotonic()
        if not TRAIN_JSON.exists():
            prepare()
        cost["split_build_s"] = time.monotonic() - t0
        train = read_json(TRAIN_JSON)
        worlds, fit_rows = train["worlds"], train["fit_units"]
        t0 = time.monotonic()
        tok_n, nomic = encode.load("nomic")
        world_vecs = [smoke.normalized(encode.encode("nomic", tok_n, nomic, w["units"])[0]["mean"].astype(np.float32))
                      for w in worlds]
        fit_vecs = smoke.normalized(encode.encode("nomic", tok_n, nomic, [r["text"] for r in fit_rows])[0]["mean"].astype(np.float32))
        del nomic
        torch.cuda.empty_cache()
        cost["nomic_train_encode_s"] = time.monotonic() - t0

        t0 = time.monotonic()
        tok, model = reader.load_laya()
        targets = text_states(model, tok, [r["text"] for r in fit_rows])
        cost["laya_target_pass_s"] = time.monotonic() - t0
        fit = np.array([r["split"] == "fit" for r in fit_rows])
        val = ~fit
        t0 = time.monotonic()
        maps, map_receipt = {}, {}
        for key in ("in", *[f"L{l}" for l in LAYERS]):
            y = targets[key]
            scores = {}
            for lam in LAMBDAS:
                pair = ridge_fit(fit_vecs[fit], y[fit], lam)
                scores[str(lam)] = float(rowcos(apply(pair, fit_vecs[val]), y[val]).mean())
            lam = max(LAMBDAS, key=lambda l: scores[str(l)])
            maps["ridge", key] = ridge_fit(fit_vecs[fit], y[fit], lam)
            maps["proc", key] = procrustes_fit(fit_vecs[fit], y[fit])
            maps["rand", key] = random_fit(fit_vecs[fit], y[fit], SEED)
            mean_only = float(rowcos(np.repeat(y[fit].mean(0, keepdims=True), val.sum(), 0), y[val]).mean())
            map_receipt[key] = dict(ridge_val_cos=scores, ridge_lambda=lam, mean_vector_val_cos=mean_only,
                                    proc_val_cos=float(rowcos(apply(maps["proc", key], fit_vecs[val]), y[val]).mean()),
                                    rand_val_cos=float(rowcos(apply(maps["rand", key], fit_vecs[val]), y[val]).mean()))
        cost["bridge_fit_cpu_s"] = time.monotonic() - t0
        print("bridges", map_receipt, flush=True)
        arms = {"ridge_in": dict(input=maps["ridge", "in"], layer=None, inject=None),
                "proc_in": dict(input=maps["proc", "in"], layer=None, inject=None),
                "rand_in": dict(input=maps["rand", "in"], layer=None, inject=None),
                "rand_L14": dict(input=maps["ridge", "in"], layer=14, inject=maps["rand", "L14"])}
        for l in LAYERS:
            arms[f"ridge_L{l}"] = dict(input=maps["ridge", "in"], layer=l, inject=maps["ridge", f"L{l}"])
            arms[f"proc_L{l}"] = dict(input=maps["proc", "in"], layer=l, inject=maps["proc", f"L{l}"])
        engine = Engine(tok, model, arms, native_head(model.config.hidden_size))

        t0 = time.monotonic()
        feats, meta = collect_train(engine, worlds, world_vecs)
        heads = {}
        for arm in arms:
            heads[arm] = fit_head(feats[arm], meta)
            print("head", arm, heads[arm][1], flush=True)
        del feats
        cost["head_fit_s"] = time.monotonic() - t0
        torch.cuda.reset_peak_memory_stats()
        t0 = time.monotonic()
        smoke_res = evaluate(engine, heads)
        cost["smoke_eval_s"] = time.monotonic() - t0
        t0 = time.monotonic()
        p8_res = evaluate_p8(engine, heads)
        cost["p8_eval_s"] = time.monotonic() - t0
        t0 = time.monotonic()
        fid = fidelity(engine, arms)
        dfid = decision_fidelity(engine, heads)
        cost["fidelity_s"] = time.monotonic() - t0
        cost.update(peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved(),
                    task_truncations=engine.truncated, wall_s=time.monotonic() - started, training_tokens=0, sgd_steps=0)
        weights = OUT / "weights.npz"
        np.savez(weights, **{f"{kind}_{k[0]}_{k[1]}_{p}": v for kind, d in (("bridge", maps),)
                             for k, pair in d.items() for p, v in zip("mb", pair)},
                 **{f"head_{a}_{p}": np.asarray(v) for a, (pair, _) in heads.items() for p, v in zip("wb", pair)})
        per_task = {n: r.pop("per_task") for n, r in smoke_res.items()}
        write_json(OUT / "per_task.json", per_task)
        write_json(WSP / "wsp_results.json", dict(
            freeze_sha256=expected, train_receipt=train["receipt"], bridge_receipt=map_receipt,
            head_receipt={a: h[1] for a, h in heads.items()}, smoke=smoke_res, p8_frame=p8_res,
            fidelity=fid, decision_fidelity=dfid, cost=cost, weights_sha256=digest(weights),
            train_split_sha256=digest(TRAIN_JSON),
            per_task_sha256=digest(OUT / "per_task.json")))
    Path(os.environ["ASTRA_QUEUE_OUTCOME"]).write_text("ran " + str(WSP / "wsp_results.json"), encoding="utf-8")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("prepare", "freeze", "run"))
    p.add_argument("--freeze-sha")
    o = p.parse_args()
    if o.stage == "prepare":
        prepare(OUT / "train_dryrun.json")  # single-thread dry build; the queued run rebuilds TRAIN_JSON
    elif o.stage == "freeze":
        freeze()
    else:
        run(o.freeze_sha)


if __name__ == "__main__":
    main()
